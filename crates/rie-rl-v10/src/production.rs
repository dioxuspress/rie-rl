use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write as _;

use burn::module::Module;
use burn::tensor::{Device, Tensor, TensorData};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::{SafeTensors, serialize};
use serde::Serialize;

use crate::impala::{ActorCriticNet, PlainPolicyWeights};

/// Atomic Safetensors checkpointing (`write temp -> sync_all -> atomic rename`) + roundtrip check.
#[derive(Debug, Clone, Serialize)]
pub struct AtomicCheckpointReport {
  pub ckpt_path: String,
  pub bytes: usize,
  pub roundtrip_max_diff: f32,
  pub wasm_parity_max_diff: f32,
}

fn f32_to_le(vals: &[f32]) -> Vec<u8> {
  let mut out = Vec::with_capacity(vals.len() * 4);
  for &v in vals {
    out.extend_from_slice(&v.to_le_bytes());
  }
  out
}

pub fn save_atomic_safetensors(
  weights: &PlainPolicyWeights,
  ckpt_path: &str,
) -> Result<(usize, f32), String> {
  let tensors = [
    ("fc1.weight", vec![weights.obs_dim, weights.hidden], f32_to_le(&weights.fc1_w)),
    ("fc1.bias", vec![weights.hidden], f32_to_le(&weights.fc1_b)),
    ("fc2.weight", vec![weights.hidden, weights.hidden], f32_to_le(&weights.fc2_w)),
    ("fc2.bias", vec![weights.hidden], f32_to_le(&weights.fc2_b)),
    ("policy_head.weight", vec![weights.hidden, weights.act_dim], f32_to_le(&weights.head_w)),
    ("policy_head.bias", vec![weights.act_dim], f32_to_le(&weights.head_b)),
  ];
  let mut views = BTreeMap::new();
  for (name, shape, bytes) in &tensors {
    let v =
      TensorView::new(Dtype::F32, shape.clone(), bytes).map_err(|e| format!("view {name}: {e}"))?;
    views.insert((*name).to_string(), v);
  }
  let serialized = serialize(views, None).map_err(|e| format!("serialize: {e}"))?;

  let tmp_path = format!("{ckpt_path}.tmp");
  {
    let mut f = File::create(&tmp_path).map_err(|e| format!("create tmp: {e}"))?;
    f.write_all(&serialized).map_err(|e| format!("write tmp: {e}"))?;
    f.sync_all().map_err(|e| format!("fsync tmp: {e}"))?;
  }
  fs::rename(&tmp_path, ckpt_path).map_err(|e| format!("atomic rename: {e}"))?;

  let loaded = fs::read(ckpt_path).map_err(|e| format!("reload ckpt: {e}"))?;
  let parsed = SafeTensors::deserialize(&loaded).map_err(|e| format!("parse ckpt: {e}"))?;
  let tv = parsed.tensor("fc1.weight").map_err(|e| format!("fc1.weight: {e}"))?;
  let reloaded: Vec<f32> =
    tv.data().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
  let max_diff =
    weights.fc1_w.iter().zip(reloaded.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
  Ok((serialized.len(), max_diff))
}

/// Verifies that the zero-dependency `PlainPolicyWeights` (identical to `wasm_policy` crate)
/// matches Burn `0.22.1` `ActorCriticNet` forward logits to `<= 1e-6`.
pub fn verify_wasm_policy_parity(
  net: &ActorCriticNet,
  weights: &PlainPolicyWeights,
) -> Result<f32, String> {
  let dev = Device::flex();
  let test_obs = [
    [0.12f32, -0.45, 0.08, 0.22],
    [-1.10, 0.73, -0.15, -0.61],
    [0.01, 0.02, -0.03, 0.04],
    [0.85, -1.20, 0.18, 0.95],
  ];
  let flat: Vec<f32> = test_obs.iter().flat_map(|r| r.iter().copied()).collect();
  let x = Tensor::<2>::from_data(TensorData::new(flat, [4, 4]), &dev);
  let (burn_logits, _) = net.valid().forward(x);
  let burn_vec =
    burn_logits.into_data().try_to_vec::<f32>().map_err(|e| format!("burn logits: {e:?}"))?;

  let mut max_diff = 0.0f32;
  for (i, obs) in test_obs.iter().enumerate() {
    let wasm_logits = weights.forward_logits(obs);
    for a in 0..2 {
      max_diff = max_diff.max((burn_vec[i * 2 + a] - wasm_logits[a]).abs());
    }
  }
  Ok(max_diff)
}

/// KL-Spike & NaN Auto-Rollback Watchdog for unattended production RL training.
#[derive(Debug, Clone, Serialize)]
pub struct WatchdogEvent {
  pub step: usize,
  pub status: String,
  pub loss: f32,
  pub kl: f32,
  pub lr_after: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct WatchdogReport {
  pub kl_limit: f32,
  pub rollbacks_triggered: usize,
  pub final_lr: f64,
  pub events: Vec<WatchdogEvent>,
}

pub struct SafetyWatchdog {
  pub kl_limit: f32,
  pub lr: f64,
  pub last_healthy_weights: PlainPolicyWeights,
  pub rollbacks: usize,
}

impl SafetyWatchdog {
  pub fn new(kl_limit: f32, lr: f64, initial: PlainPolicyWeights) -> Self {
    Self { kl_limit, lr, last_healthy_weights: initial, rollbacks: 0 }
  }

  /// Evaluates a candidate update step; rolls back to `last_healthy_weights` and halves LR on NaN/KL spike.
  pub fn guard_step(
    &mut self,
    step: usize,
    loss: f32,
    kl: f32,
    candidate: PlainPolicyWeights,
  ) -> (PlainPolicyWeights, WatchdogEvent) {
    if !loss.is_finite() || !kl.is_finite() || kl > self.kl_limit {
      self.rollbacks += 1;
      self.lr *= 0.5;
      let ev = WatchdogEvent {
        step,
        status: if !loss.is_finite() {
          "rollback_nan".to_string()
        } else {
          "rollback_kl_spike".to_string()
        },
        loss: if loss.is_finite() { loss } else { -1.0 },
        kl: if kl.is_finite() { kl } else { -1.0 },
        lr_after: self.lr,
      };
      return (self.last_healthy_weights.clone(), ev);
    }
    self.last_healthy_weights = candidate.clone();
    let ev = WatchdogEvent { step, status: "accepted".to_string(), loss, kl, lr_after: self.lr };
    (candidate, ev)
  }
}

pub fn run_watchdog_drill(healthy: &PlainPolicyWeights) -> Result<WatchdogReport, String> {
  let mut wd = SafetyWatchdog::new(0.05, 3e-3, healthy.clone());
  let mut events = Vec::new();
  let probes =
    [(1usize, 0.42f32, 0.012f32), (2, f32::NAN, 0.010), (3, 0.39, 0.095), (4, 0.35, 0.008)];
  for (step, loss, kl) in probes {
    let (_, ev) = wd.guard_step(step, loss, kl, healthy.clone());
    events.push(ev);
  }
  let mut jsonl = String::new();
  for ev in &events {
    let line = serde_json::to_string(ev).map_err(|e| format!("telemetry json: {e}"))?;
    jsonl.push_str(&line);
    jsonl.push('\n');
  }
  fs::write("telemetry.jsonl", jsonl).map_err(|e| format!("write telemetry.jsonl: {e}"))?;
  Ok(WatchdogReport {
    kl_limit: wd.kl_limit,
    rollbacks_triggered: wd.rollbacks,
    final_lr: wd.lr,
    events,
  })
}
