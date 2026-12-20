//! High-concurrency Rust RLVR (Reinforcement Learning with Verifiable Rewards) microservice.
//!
//! Designed for hybrid Rust x Python RL training pipelines (`verl`, HuggingFace `TRL GRPOTrainer`),
//! offloading CPU-bound deterministic verification and anti-reward-hacking guardrails out of the
//! Python GIL into a bounded-concurrency Tokio + Axum service.

pub mod guard;
pub mod server;
pub mod verifier;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Top-level verification specification for a single rollout response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VerifierSpec {
  /// Deterministic arithmetic / LaTeX expression verifier (no `eval()`).
  MathExpr {
    /// Expected answer expression (e.g., `"42"`, `"3/4"`, `"-12.5"`).
    expected: String,
    /// Absolute/relative numerical tolerance (default `1e-6`).
    #[serde(default = "default_math_tolerance")]
    tolerance: f64,
  },
  /// Strict JSON object / tool-call payload verifier.
  JsonToolCall {
    /// Optional expected tool name matched against `tool`, `name`, or `function`.
    #[serde(default)]
    expected_tool_name: Option<String>,
    /// Dot-separated keys that must exist and be non-null (e.g. `["tool", "arguments.city"]`).
    #[serde(default)]
    required_keys: Vec<String>,
    /// Dot-separated keys whose values must match expected JSON values.
    #[serde(default)]
    expected_values: BTreeMap<String, Value>,
  },
  /// Multi-case deterministic stdout / structured output verifier.
  MultiCaseOutput {
    /// Ordered test cases with optional section tags and reward weights.
    cases: Vec<OutputCase>,
    /// Whether string matching is case-sensitive (default `true`).
    #[serde(default = "default_true")]
    case_sensitive: bool,
    /// Whether to trim leading/trailing whitespace on each output (default `true`).
    #[serde(default = "default_true")]
    trim_whitespace: bool,
  },
}

/// Single test case for [`VerifierSpec::MultiCaseOutput`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OutputCase {
  /// Optional tag matched against `CASE <tag>:` sections in the response.
  #[serde(default)]
  pub tag: Option<String>,
  /// Expected deterministic output text.
  pub expected: String,
  /// Reward weight (defaults to `1.0`).
  #[serde(default = "default_case_weight")]
  pub weight: f64,
}

fn default_math_tolerance() -> f64 {
  1e-6
}

fn default_true() -> bool {
  true
}

fn default_case_weight() -> f64 {
  1.0
}

/// Configuration for anti-reward-hacking guardrails.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GuardConfig {
  /// Maximum allowed response length in Unicode scalar values.
  #[serde(default = "default_max_response_chars")]
  pub max_response_chars: usize,
  /// Word n-gram window size for repetition loop detection.
  #[serde(default = "default_ngram_size")]
  pub ngram_size: usize,
  /// Maximum allowed occurrences of any single n-gram before flagging a repetition loop.
  #[serde(default = "default_max_ngram_repeats")]
  pub max_ngram_repeats: usize,
  /// Maximum allowed `\boxed{...}` occurrences even when numerically equivalent.
  #[serde(default = "default_max_boxed_occurrences")]
  pub max_boxed_occurrences: usize,
  /// Reward assigned when a hard reward-hacking flag triggers (default `0.0`).
  #[serde(default)]
  pub hack_penalty: f64,
}

impl Default for GuardConfig {
  fn default() -> Self {
    Self {
      max_response_chars: default_max_response_chars(),
      ngram_size: default_ngram_size(),
      max_ngram_repeats: default_max_ngram_repeats(),
      max_boxed_occurrences: default_max_boxed_occurrences(),
      hack_penalty: 0.0,
    }
  }
}

fn default_max_response_chars() -> usize {
  16_384
}

fn default_ngram_size() -> usize {
  6
}

fn default_max_ngram_repeats() -> usize {
  6
}

fn default_max_boxed_occurrences() -> usize {
  4
}

/// One rollout item inside a batch verification request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyItem {
  /// Caller-supplied identifier echoed back in the response.
  pub id: String,
  /// Model rollout completion text.
  pub response: String,
  /// Ground-truth verification rule.
  pub spec: VerifierSpec,
}

/// Request payload for `POST /v1/verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyBatchRequest {
  /// Rollout items to verify in parallel under server backpressure.
  pub items: Vec<VerifyItem>,
  /// Optional per-item timeout override in milliseconds (clamped by server cap).
  #[serde(default)]
  pub timeout_ms: Option<u64>,
  /// Optional request-level guardrail override.
  #[serde(default)]
  pub guard: Option<GuardConfig>,
}

/// Verification result for a single rollout item.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifyItemResult {
  /// Echoed caller item identifier.
  pub id: String,
  /// Scalar reward after applying guardrails (typically `0.0`..`1.0`, or `hack_penalty`).
  pub reward: f64,
  /// Whether the item passed verification without triggering hard hack rejection.
  pub passed: bool,
  /// Whether this item exceeded its per-item timeout budget.
  pub timed_out: bool,
  /// Extracted answer / normalized artifact for debugging and audit logs.
  #[serde(skip_serializing_if = "Option::is_none")]
  pub extracted: Option<String>,
  /// Triggered anti-reward-hacking flags (empty when clean).
  pub hack_flags: Vec<String>,
  /// Concise machine-readable explanation of the verdict.
  pub reason: String,
  /// End-to-end verification latency for this item in microseconds.
  pub latency_us: u64,
}

/// Response payload for `POST /v1/verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyBatchResponse {
  /// Ordered results corresponding 1:1 with `request.items`.
  pub results: Vec<VerifyItemResult>,
  /// Wall-clock batch duration in microseconds.
  pub batch_latency_us: u64,
  /// Number of items that passed cleanly.
  pub passed_count: usize,
  /// Number of items flagged by anti-reward-hacking guardrails.
  pub hack_rejected_count: usize,
  /// Number of items aborted due to per-item timeout.
  pub timed_out_count: usize,
}

/// Runtime server configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
  /// Maximum concurrent in-flight verification tasks enforced via Tokio semaphore.
  pub max_concurrency: usize,
  /// Default per-item timeout in milliseconds.
  pub default_timeout_ms: u64,
  /// Hard ceiling on per-item timeout override in milliseconds.
  pub max_timeout_ms: u64,
  /// Maximum number of items accepted in a single batch HTTP request.
  pub max_batch_size: usize,
  /// Default guardrail policy.
  pub guard: GuardConfig,
}

impl Default for ServerConfig {
  fn default() -> Self {
    let cpus = std::thread::available_parallelism().map(usize::from).unwrap_or(4);
    Self {
      max_concurrency: (cpus * 2).clamp(4, 128),
      default_timeout_ms: 200,
      max_timeout_ms: 5_000,
      max_batch_size: 4_096,
      guard: GuardConfig::default(),
    }
  }
}

/// Point-in-time atomic metrics snapshot served by `GET /metrics`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricsSnapshot {
  pub total_requests: u64,
  pub total_items: u64,
  pub passed_items: u64,
  pub failed_items: u64,
  pub rejected_hack_items: u64,
  pub timed_out_items: u64,
  pub in_flight_items: u64,
  pub avg_latency_us: f64,
  pub max_latency_us: u64,
}

/// Runs deterministic verification + anti-reward-hacking guardrails synchronously on one item.
pub fn evaluate_item(item: &VerifyItem, guard_cfg: &GuardConfig) -> VerifyItemResult {
  let start = std::time::Instant::now();
  let guard_report = guard::analyze_guards(&item.response, &item.spec, guard_cfg);
  let verdict = verifier::verify_response(&item.response, &item.spec);
  let latency_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);

  if guard_report.penalized {
    VerifyItemResult {
      id: item.id.clone(),
      reward: guard_cfg.hack_penalty,
      passed: false,
      timed_out: false,
      extracted: verdict.extracted,
      hack_flags: guard_report.hack_flags,
      reason: "rejected_by_guard".to_string(),
      latency_us,
    }
  } else {
    VerifyItemResult {
      id: item.id.clone(),
      reward: verdict.reward,
      passed: verdict.passed,
      timed_out: false,
      extracted: verdict.extracted,
      hack_flags: guard_report.hack_flags,
      reason: verdict.reason,
      latency_us,
    }
  }
}
