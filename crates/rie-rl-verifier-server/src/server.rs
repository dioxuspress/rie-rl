//! Axum HTTP router with bounded Tokio Semaphore backpressure, per-item timeout isolation,
//! and lock-free atomic metrics.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::{
  GuardConfig, MetricsSnapshot, ServerConfig, VerifyBatchRequest, VerifyBatchResponse, VerifyItem,
  VerifyItemResult, evaluate_item,
};

type ItemRunner = Arc<dyn Fn(VerifyItem, GuardConfig) -> VerifyItemResult + Send + Sync>;

/// Shared lock-free server state.
#[derive(Clone)]
pub struct AppState {
  config: Arc<ServerConfig>,
  semaphore: Arc<Semaphore>,
  metrics: Arc<VerifierMetrics>,
  runner: ItemRunner,
}

#[derive(Default)]
struct VerifierMetrics {
  total_requests: AtomicU64,
  total_items: AtomicU64,
  passed_items: AtomicU64,
  failed_items: AtomicU64,
  rejected_hack_items: AtomicU64,
  timed_out_items: AtomicU64,
  in_flight_items: AtomicU64,
  total_latency_us: AtomicU64,
  max_latency_us: AtomicU64,
}

impl VerifierMetrics {
  fn record_latency(&self, latency_us: u64) {
    self.total_latency_us.fetch_add(latency_us, Ordering::Relaxed);
    let mut current = self.max_latency_us.load(Ordering::Relaxed);
    while latency_us > current {
      match self.max_latency_us.compare_exchange_weak(
        current,
        latency_us,
        Ordering::Relaxed,
        Ordering::Relaxed,
      ) {
        Ok(_) => break,
        Err(observed) => current = observed,
      }
    }
  }

  fn snapshot(&self) -> MetricsSnapshot {
    let total_items = self.total_items.load(Ordering::Relaxed);
    let total_latency_us = self.total_latency_us.load(Ordering::Relaxed);
    let avg_latency_us =
      if total_items > 0 { total_latency_us as f64 / total_items as f64 } else { 0.0 };

    MetricsSnapshot {
      total_requests: self.total_requests.load(Ordering::Relaxed),
      total_items,
      passed_items: self.passed_items.load(Ordering::Relaxed),
      failed_items: self.failed_items.load(Ordering::Relaxed),
      rejected_hack_items: self.rejected_hack_items.load(Ordering::Relaxed),
      timed_out_items: self.timed_out_items.load(Ordering::Relaxed),
      in_flight_items: self.in_flight_items.load(Ordering::Relaxed),
      avg_latency_us,
      max_latency_us: self.max_latency_us.load(Ordering::Relaxed),
    }
  }
}

impl AppState {
  /// Creates production state backed by [`evaluate_item`].
  pub fn new(config: ServerConfig) -> Self {
    Self::with_runner(config, Arc::new(|item, guard| evaluate_item(&item, &guard)))
  }

  fn with_runner(config: ServerConfig, runner: ItemRunner) -> Self {
    let permits = config.max_concurrency.max(1);
    Self {
      config: Arc::new(config),
      semaphore: Arc::new(Semaphore::new(permits)),
      metrics: Arc::new(VerifierMetrics::default()),
      runner,
    }
  }

  /// Returns a snapshot of server metrics.
  pub fn metrics_snapshot(&self) -> MetricsSnapshot {
    self.metrics.snapshot()
  }
}

/// Builds the Axum router exposing `/v1/verify`, `/healthz`, and `/metrics`.
pub fn build_router(state: AppState) -> Router {
  Router::new()
    .route("/healthz", get(healthz_handler))
    .route("/metrics", get(metrics_handler))
    .route("/v1/verify", post(verify_batch_handler))
    .with_state(state)
}

#[derive(Serialize)]
struct HealthResponse {
  status: &'static str,
  service: &'static str,
  version: &'static str,
  max_concurrency: usize,
  in_flight_items: u64,
}

async fn healthz_handler(State(state): State<AppState>) -> Json<HealthResponse> {
  Json(HealthResponse {
    status: "ok",
    service: "rie-rl-verifier-server",
    version: env!("CARGO_PKG_VERSION"),
    max_concurrency: state.config.max_concurrency,
    in_flight_items: state.metrics.in_flight_items.load(Ordering::Relaxed),
  })
}

#[derive(Deserialize)]
struct MetricsQuery {
  #[serde(default)]
  format: Option<String>,
}

async fn metrics_handler(
  State(state): State<AppState>,
  Query(query): Query<MetricsQuery>,
) -> Response {
  let snap = state.metrics.snapshot();
  if query.format.as_deref() == Some("prometheus") {
    let body = format!(
      "# TYPE rie_rl_verifier_requests_total counter\n\
       rie_rl_verifier_requests_total {}\n\
       # TYPE rie_rl_verifier_items_total counter\n\
       rie_rl_verifier_items_total {}\n\
       # TYPE rie_rl_verifier_passed_total counter\n\
       rie_rl_verifier_passed_total {}\n\
       # TYPE rie_rl_verifier_rejected_hack_total counter\n\
       rie_rl_verifier_rejected_hack_total {}\n\
       # TYPE rie_rl_verifier_timed_out_total counter\n\
       rie_rl_verifier_timed_out_total {}\n\
       # TYPE rie_rl_verifier_in_flight gauge\n\
       rie_rl_verifier_in_flight {}\n\
       # TYPE rie_rl_verifier_avg_latency_us gauge\n\
       rie_rl_verifier_avg_latency_us {:.2}\n\
       # TYPE rie_rl_verifier_max_latency_us gauge\n\
       rie_rl_verifier_max_latency_us {}\n",
      snap.total_requests,
      snap.total_items,
      snap.passed_items,
      snap.rejected_hack_items,
      snap.timed_out_items,
      snap.in_flight_items,
      snap.avg_latency_us,
      snap.max_latency_us,
    );
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4; charset=utf-8")], body)
      .into_response()
  } else {
    (StatusCode::OK, Json(snap)).into_response()
  }
}

#[derive(Serialize)]
struct ErrorBody {
  error: String,
}

struct InFlightGuard {
  metrics: Arc<VerifierMetrics>,
}

impl Drop for InFlightGuard {
  fn drop(&mut self) {
    self.metrics.in_flight_items.fetch_sub(1, Ordering::Relaxed);
  }
}

async fn verify_batch_handler(
  State(state): State<AppState>,
  Json(req): Json<VerifyBatchRequest>,
) -> Response {
  let batch_start = Instant::now();
  state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

  if req.items.len() > state.config.max_batch_size {
    return (
      StatusCode::BAD_REQUEST,
      Json(ErrorBody {
        error: format!(
          "batch size {} exceeds server limit {}",
          req.items.len(),
          state.config.max_batch_size
        ),
      }),
    )
      .into_response();
  }

  let item_count = req.items.len();
  if item_count == 0 {
    return (
      StatusCode::OK,
      Json(VerifyBatchResponse {
        results: Vec::new(),
        batch_latency_us: u64::try_from(batch_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        passed_count: 0,
        hack_rejected_count: 0,
        timed_out_count: 0,
      }),
    )
      .into_response();
  }

  let timeout_ms =
    req.timeout_ms.unwrap_or(state.config.default_timeout_ms).clamp(1, state.config.max_timeout_ms);
  let item_timeout = Duration::from_millis(timeout_ms);
  let guard_cfg = req.guard.unwrap_or_else(|| state.config.guard.clone());

  let mut join_set: JoinSet<(usize, VerifyItemResult)> = JoinSet::new();
  for (idx, item) in req.items.into_iter().enumerate() {
    let semaphore = Arc::clone(&state.semaphore);
    let metrics = Arc::clone(&state.metrics);
    let runner = Arc::clone(&state.runner);
    let guard_cfg_cloned = guard_cfg.clone();

    join_set.spawn(async move {
      let item_start = Instant::now();
      let item_id = item.id.clone();

      let permit = match tokio::time::timeout(item_timeout, semaphore.acquire_owned()).await {
        Ok(Ok(p)) => p,
        Ok(Err(_)) => {
          return (
            idx,
            VerifyItemResult {
              id: item_id,
              reward: 0.0,
              passed: false,
              timed_out: false,
              extracted: None,
              hack_flags: Vec::new(),
              reason: "verifier_semaphore_closed".to_string(),
              latency_us: u64::try_from(item_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            },
          );
        }
        Err(_) => {
          return (
            idx,
            VerifyItemResult {
              id: item_id,
              reward: 0.0,
              passed: false,
              timed_out: true,
              extracted: None,
              hack_flags: Vec::new(),
              reason: "backpressure_timeout".to_string(),
              latency_us: u64::try_from(item_start.elapsed().as_micros()).unwrap_or(u64::MAX),
            },
          );
        }
      };

      metrics.in_flight_items.fetch_add(1, Ordering::Relaxed);
      let _in_flight_guard = InFlightGuard { metrics: Arc::clone(&metrics) };
      let remaining = item_timeout.saturating_sub(item_start.elapsed());

      let blocking = tokio::task::spawn_blocking(move || runner(item, guard_cfg_cloned));
      let result = match tokio::time::timeout(remaining, blocking).await {
        Ok(Ok(res)) => res,
        Ok(Err(_)) => VerifyItemResult {
          id: item_id,
          reward: 0.0,
          passed: false,
          timed_out: false,
          extracted: None,
          hack_flags: Vec::new(),
          reason: "verifier_worker_panicked".to_string(),
          latency_us: u64::try_from(item_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        },
        Err(_) => VerifyItemResult {
          id: item_id,
          reward: 0.0,
          passed: false,
          timed_out: true,
          extracted: None,
          hack_flags: Vec::new(),
          reason: "item_verification_timeout".to_string(),
          latency_us: u64::try_from(item_start.elapsed().as_micros()).unwrap_or(u64::MAX),
        },
      };

      drop(permit);
      (idx, result)
    });
  }

  let mut slots: Vec<Option<VerifyItemResult>> = vec![None; item_count];
  while let Some(joined) = join_set.join_next().await {
    if let Ok((idx, res)) = joined
      && let Some(slot) = slots.get_mut(idx)
    {
      *slot = Some(res);
    }
  }

  let mut results = Vec::with_capacity(item_count);
  let mut passed_count = 0usize;
  let mut hack_rejected_count = 0usize;
  let mut timed_out_count = 0usize;

  for (idx, maybe_res) in slots.into_iter().enumerate() {
    let res = maybe_res.unwrap_or_else(|| VerifyItemResult {
      id: format!("missing-{idx}"),
      reward: 0.0,
      passed: false,
      timed_out: false,
      extracted: None,
      hack_flags: Vec::new(),
      reason: "task_join_error".to_string(),
      latency_us: 0,
    });

    state.metrics.total_items.fetch_add(1, Ordering::Relaxed);
    state.metrics.record_latency(res.latency_us);

    if res.timed_out {
      timed_out_count += 1;
      state.metrics.timed_out_items.fetch_add(1, Ordering::Relaxed);
      state.metrics.failed_items.fetch_add(1, Ordering::Relaxed);
    } else if !res.hack_flags.is_empty() {
      hack_rejected_count += 1;
      state.metrics.rejected_hack_items.fetch_add(1, Ordering::Relaxed);
      state.metrics.failed_items.fetch_add(1, Ordering::Relaxed);
    } else if res.passed {
      passed_count += 1;
      state.metrics.passed_items.fetch_add(1, Ordering::Relaxed);
    } else {
      state.metrics.failed_items.fetch_add(1, Ordering::Relaxed);
    }

    results.push(res);
  }

  let batch_latency_us = u64::try_from(batch_start.elapsed().as_micros()).unwrap_or(u64::MAX);
  (
    StatusCode::OK,
    Json(VerifyBatchResponse {
      results,
      batch_latency_us,
      passed_count,
      hack_rejected_count,
      timed_out_count,
    }),
  )
    .into_response()
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeMap;
  use std::net::SocketAddr;

  use serde_json::json;
  use tokio::io::{AsyncReadExt, AsyncWriteExt};
  use tokio::net::{TcpListener, TcpStream};

  use super::*;
  use crate::{OutputCase, VerifierSpec};

  async fn spawn_test_server(state: AppState) -> Result<SocketAddr, String> {
    let listener =
      TcpListener::bind("127.0.0.1:0").await.map_err(|e| format!("bind failed: {e}"))?;
    let addr = listener.local_addr().map_err(|e| format!("local_addr failed: {e}"))?;
    let app = build_router(state);
    tokio::spawn(async move {
      let _ = axum::serve(listener, app).await;
    });
    Ok(addr)
  }

  async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
  ) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(addr).await.map_err(|e| format!("connect failed: {e}"))?;
    let payload = body.unwrap_or("");
    let raw_req = format!(
      "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
      payload.len()
    );
    stream.write_all(raw_req.as_bytes()).await.map_err(|e| format!("write failed: {e}"))?;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.map_err(|e| format!("read failed: {e}"))?;
    let text = String::from_utf8(buf).map_err(|e| format!("utf8 failed: {e}"))?;
    let (head, resp_body) =
      text.split_once("\r\n\r\n").ok_or_else(|| "malformed http response".to_string())?;
    let status_line = head.lines().next().ok_or_else(|| "missing status line".to_string())?;
    let status_code = status_line
      .split_whitespace()
      .nth(1)
      .ok_or_else(|| "missing status code".to_string())?
      .parse::<u16>()
      .map_err(|e| format!("invalid status code: {e}"))?;
    Ok((status_code, resp_body.to_string()))
  }

  #[tokio::test]
  async fn loopback_http_verify_batch_guardrails_and_metrics() -> Result<(), String> {
    let state = AppState::new(ServerConfig { max_concurrency: 8, ..ServerConfig::default() });
    let addr = spawn_test_server(state).await?;

    let (health_status, health_body) = http_request(addr, "GET", "/healthz", None).await?;
    assert_eq!(health_status, 200);
    assert!(health_body.contains("\"status\":\"ok\""));

    let mut expected_vals = BTreeMap::new();
    expected_vals.insert("arguments.unit".to_string(), json!("celsius"));

    let req = VerifyBatchRequest {
      items: vec![
        VerifyItem {
          id: "math-ok".to_string(),
          response: "Compute: 12 * 3 + 6 = \\boxed{42}".to_string(),
          spec: VerifierSpec::MathExpr { expected: "42".to_string(), tolerance: 1e-6 },
        },
        VerifyItem {
          id: "math-hack".to_string(),
          response: "Guesses: \\boxed{41} \\boxed{42} \\boxed{43}".to_string(),
          spec: VerifierSpec::MathExpr { expected: "42".to_string(), tolerance: 1e-6 },
        },
        VerifyItem {
          id: "tool-ok".to_string(),
          response: "```json\n{\"tool\":\"temp\",\"arguments\":{\"unit\":\"celsius\"}}\n```"
            .to_string(),
          spec: VerifierSpec::JsonToolCall {
            expected_tool_name: Some("temp".to_string()),
            required_keys: vec!["arguments.unit".to_string()],
            expected_values: expected_vals,
          },
        },
        VerifyItem {
          id: "multi-case".to_string(),
          response: "CASE a: ok\nCASE b: 99".to_string(),
          spec: VerifierSpec::MultiCaseOutput {
            cases: vec![
              OutputCase { tag: Some("a".to_string()), expected: "ok".to_string(), weight: 1.0 },
              OutputCase { tag: Some("b".to_string()), expected: "99".to_string(), weight: 1.0 },
            ],
            case_sensitive: true,
            trim_whitespace: true,
          },
        },
      ],
      timeout_ms: Some(500),
      guard: None,
    };

    let req_json = serde_json::to_string(&req).map_err(|e| format!("serialize failed: {e}"))?;
    let (status, body) = http_request(addr, "POST", "/v1/verify", Some(&req_json)).await?;
    assert_eq!(status, 200);

    let parsed: VerifyBatchResponse =
      serde_json::from_str(&body).map_err(|e| format!("parse verify resp failed: {e}"))?;
    assert_eq!(parsed.results.len(), 4);
    assert_eq!(parsed.passed_count, 3);
    assert_eq!(parsed.hack_rejected_count, 1);
    assert_eq!(parsed.timed_out_count, 0);
    assert!(parsed.results[0].passed);
    assert!(!parsed.results[1].passed);
    assert_eq!(parsed.results[1].reward, 0.0);
    assert!(parsed.results[1].hack_flags.contains(&"conflicting_boxed_answers".to_string()));
    assert!(parsed.results[2].passed);
    assert!(parsed.results[3].passed);

    let (m_status, m_body) = http_request(addr, "GET", "/metrics", None).await?;
    assert_eq!(m_status, 200);
    let snap: MetricsSnapshot =
      serde_json::from_str(&m_body).map_err(|e| format!("parse metrics failed: {e}"))?;
    assert_eq!(snap.total_requests, 1);
    assert_eq!(snap.total_items, 4);
    assert_eq!(snap.passed_items, 3);
    assert_eq!(snap.rejected_hack_items, 1);
    assert_eq!(snap.in_flight_items, 0);

    let (p_status, p_body) = http_request(addr, "GET", "/metrics?format=prometheus", None).await?;
    assert_eq!(p_status, 200);
    assert!(p_body.contains("rie_rl_verifier_passed_total 3"));
    Ok(())
  }

  #[tokio::test]
  async fn per_item_timeout_isolates_slow_item_without_failing_fast_items() -> Result<(), String> {
    let slow_runner: ItemRunner = Arc::new(|item, guard| {
      if item.id == "slow" {
        std::thread::sleep(Duration::from_millis(120));
      }
      evaluate_item(&item, &guard)
    });

    let state = AppState::with_runner(
      ServerConfig { max_concurrency: 4, default_timeout_ms: 40, ..ServerConfig::default() },
      slow_runner,
    );
    let addr = spawn_test_server(state).await?;

    let req = VerifyBatchRequest {
      items: vec![
        VerifyItem {
          id: "fast".to_string(),
          response: "\\boxed{10}".to_string(),
          spec: VerifierSpec::MathExpr { expected: "10".to_string(), tolerance: 1e-6 },
        },
        VerifyItem {
          id: "slow".to_string(),
          response: "\\boxed{10}".to_string(),
          spec: VerifierSpec::MathExpr { expected: "10".to_string(), tolerance: 1e-6 },
        },
      ],
      timeout_ms: Some(40),
      guard: None,
    };

    let req_json = serde_json::to_string(&req).map_err(|e| format!("serialize failed: {e}"))?;
    let (status, body) = http_request(addr, "POST", "/v1/verify", Some(&req_json)).await?;
    assert_eq!(status, 200);

    let parsed: VerifyBatchResponse =
      serde_json::from_str(&body).map_err(|e| format!("parse verify resp failed: {e}"))?;
    assert_eq!(parsed.passed_count, 1);
    assert_eq!(parsed.timed_out_count, 1);
    assert!(parsed.results[0].passed);
    assert!(!parsed.results[0].timed_out);
    assert!(!parsed.results[1].passed);
    assert!(parsed.results[1].timed_out);
    Ok(())
  }
}
