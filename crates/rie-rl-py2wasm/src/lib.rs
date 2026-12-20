//! Zero-runtime PyTorch `.safetensors` -> Rust `#![no_std]` / `wasm32-unknown-unknown` policy compiler.
//!
//! Directly parses PyTorch `nn.Linear` `[out_features, in_features]` row-major weights without
//! depending on Burn or LibTorch, verifies numerical parity (`<= 1e-6`) against Python/PyTorch
//! golden probes, benchmarks zero-allocation inference latency, and emits self-contained
//! `#![no_std]` Rust source compilable directly to WebAssembly.

pub mod codegen;
pub mod loader;
pub mod runtime;

use serde::{Deserialize, Serialize};

/// Single golden input/output probe generated from Python/PyTorch for numerical parity gating.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenProbe {
  pub obs: Vec<f32>,
  pub logits: Vec<f32>,
  pub action: usize,
}

/// Collection of golden probes exported alongside a `.safetensors` checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenProbeFile {
  pub backend: String,
  pub activation: String,
  pub obs_dim: usize,
  pub act_dim: usize,
  pub probes: Vec<GoldenProbe>,
}

/// Verification summary returned by [`verify_probes`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
  pub backend: String,
  pub num_probes: usize,
  pub max_abs_diff: f32,
  pub mean_abs_diff: f32,
  pub action_matches: usize,
  pub passed: bool,
  pub tolerance: f32,
}

/// Verifies a loaded [`loader::PolicyModel`] against Python/PyTorch golden probes.
pub fn verify_probes(
  model: &loader::PolicyModel,
  probe_file: &GoldenProbeFile,
  tolerance: f32,
) -> Result<VerifyReport, String> {
  if probe_file.probes.is_empty() {
    return Err("golden probe file contains zero probes".to_string());
  }
  if probe_file.obs_dim != model.input_dim() {
    return Err(format!(
      "probe obs_dim {} does not match model input_dim {}",
      probe_file.obs_dim,
      model.input_dim()
    ));
  }
  if probe_file.act_dim != model.output_dim() {
    return Err(format!(
      "probe act_dim {} does not match model output_dim {}",
      probe_file.act_dim,
      model.output_dim()
    ));
  }

  let mut max_abs_diff = 0.0f32;
  let mut sum_abs_diff = 0.0f64;
  let mut total_elems = 0usize;
  let mut action_matches = 0usize;

  let mut out = vec![0.0f32; model.output_dim()];
  let max_w = model.max_layer_width();
  let mut buf_a = vec![0.0f32; max_w];
  let mut buf_b = vec![0.0f32; max_w];

  for (idx, probe) in probe_file.probes.iter().enumerate() {
    if probe.logits.len() != model.output_dim() {
      return Err(format!(
        "probe[{idx}] logits len {} != output_dim {}",
        probe.logits.len(),
        model.output_dim()
      ));
    }
    model
      .forward_into(&probe.obs, &mut out, &mut buf_a, &mut buf_b)
      .map_err(|e| format!("probe[{idx}] forward failed: {e}"))?;

    for (&got, &expected) in out.iter().zip(probe.logits.iter()) {
      let diff = (got - expected).abs();
      if diff > max_abs_diff {
        max_abs_diff = diff;
      }
      sum_abs_diff += f64::from(diff);
      total_elems += 1;
    }

    if runtime::argmax(&out) == Some(probe.action) {
      action_matches += 1;
    }
  }

  let mean_abs_diff =
    if total_elems > 0 { (sum_abs_diff / total_elems as f64) as f32 } else { 0.0 };
  let passed = max_abs_diff <= tolerance && action_matches == probe_file.probes.len();

  Ok(VerifyReport {
    backend: probe_file.backend.clone(),
    num_probes: probe_file.probes.len(),
    max_abs_diff,
    mean_abs_diff,
    action_matches,
    passed,
    tolerance,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::loader::{Activation, LinearLayer, PolicyModel};

  #[test]
  fn verify_probes_passes_exact_and_rejects_perturbed_golden_probes() -> Result<(), String> {
    let model = PolicyModel {
      layers: vec![LinearLayer {
        in_dim: 2,
        out_dim: 2,
        weight: vec![1.0, 2.0, -0.5, 0.25],
        bias: vec![0.1, -0.2],
      }],
      activation: Activation::Tanh,
      obs_norm: None,
    };

    let obs = vec![0.4f32, -0.6f32];
    let exact = model.forward(&obs).map_err(|e| e.to_string())?;
    let act = runtime::argmax(&exact).ok_or_else(|| "missing argmax".to_string())?;

    let good = GoldenProbeFile {
      backend: "unit".to_string(),
      activation: "tanh".to_string(),
      obs_dim: 2,
      act_dim: 2,
      probes: vec![GoldenProbe { obs: obs.clone(), logits: exact.clone(), action: act }],
    };
    let ok_rep = verify_probes(&model, &good, 1e-6)?;
    assert!(ok_rep.passed);
    assert!(ok_rep.max_abs_diff <= 1e-6);

    let mut bad_logits = exact;
    bad_logits[0] += 1e-4;
    let bad = GoldenProbeFile {
      backend: "unit".to_string(),
      activation: "tanh".to_string(),
      obs_dim: 2,
      act_dim: 2,
      probes: vec![GoldenProbe { obs, logits: bad_logits, action: act }],
    };
    let bad_rep = verify_probes(&model, &bad, 1e-6)?;
    assert!(!bad_rep.passed);
    assert!(bad_rep.max_abs_diff > 1e-6);
    Ok(())
  }
}
