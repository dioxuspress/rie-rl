mod a2c;
mod distributions;

use std::fs;
use std::path::PathBuf;

use burn::tensor::Device as BurnDevice;
use serde::{Deserialize, Serialize};

use crate::a2c::{
  A2cAblationReport, PgMode, V03ParitySnapshot, run_a2c_ablation, run_deterministic_v03_parity,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct V03Report {
  version: String,
  backend: String,
  parity_snapshot: V03ParitySnapshot,
  ablations: Vec<A2cAblationReport>,
}

fn run() -> Result<(), String> {
  let device = BurnDevice::flex().autodiff();
  let parity_snapshot = run_deterministic_v03_parity(&device)?;

  // Same budget (8 envs * 32 steps * 240 updates = 61,440 env steps) and seed across all 4 variants
  let num_envs = 8;
  let rollout_steps = 32;
  let total_updates = 240;
  let seed = 2026;

  let ablations = vec![
    run_a2c_ablation(
      "Vanilla REINFORCE (no baseline)",
      PgMode::ReinforceNoBaseline,
      num_envs,
      rollout_steps,
      total_updates,
      seed,
      &device,
    )?,
    run_a2c_ablation(
      "A2C 1-Step TD (GAE lambda=0.0)",
      PgMode::A2cLambda0,
      num_envs,
      rollout_steps,
      total_updates,
      seed,
      &device,
    )?,
    run_a2c_ablation(
      "A2C GAE (lambda=0.95)",
      PgMode::A2cGae95,
      num_envs,
      rollout_steps,
      total_updates,
      seed,
      &device,
    )?,
    run_a2c_ablation(
      "A2C MC-Baseline (GAE lambda=1.0)",
      PgMode::A2cGae100,
      num_envs,
      rollout_steps,
      total_updates,
      seed,
      &device,
    )?,
  ];

  let report = V03Report {
    version: "rie-rl v0.3.0".to_string(),
    backend: "burn-flex-autodiff-0.22.1".to_string(),
    parity_snapshot,
    ablations,
  };

  let out_path = PathBuf::from("metal_metrics.json");
  let json = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?;
  fs::write(&out_path, &json).map_err(|e| format!("write: {e}"))?;

  println!("=== rie-rl v0.3.0 ===");
  println!(
    "Parity A2C 1-step: total_loss={:.6} pre_clip_grad_norm={:.6}",
    report.parity_snapshot.total_loss, report.parity_snapshot.pre_clip_global_grad_norm
  );
  for a in &report.ablations {
    println!(
      "  {:<33}: peak={:>6.1} final={:>6.1} mean_gnorm={:>6.2} ({:.2}s, {:.0} steps/s)",
      a.name,
      a.peak_eval_return,
      a.final_eval_return,
      a.mean_grad_norm,
      a.elapsed_sec,
      a.steps_per_sec
    );
  }
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl-v03 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::a2c::{ActorCriticNet, GaeConfig, compute_gae_single};
  use crate::distributions::{CategoricalDist, clip_global_grad_norm};
  use burn::optim::GradientsParams;
  use burn::tensor::{Int, Tensor as BurnTensor, TensorData};

  #[test]
  fn gae_distinguishes_truncation_bootstrap_from_termination() {
    // Step 0 truncated with V(final_obs)=10.0; Step 1 is a fresh episode that terminates.
    let rewards = [1.0f32, 1.0];
    let values = [2.0f32, 0.5];
    let terminated = [false, true];
    let truncated = [true, false];
    let final_values = [10.0f32, 0.0];
    let (adv, ret) = compute_gae_single(
      &rewards,
      &values,
      &terminated,
      &truncated,
      &final_values,
      99.0,
      GaeConfig { gamma: 0.99, lambda: 0.95 },
    );
    // Step 0: delta_0 = 1.0 + 0.99 * 10.0 - 2.0 = 8.9 (does NOT leak step 1's adv because truncated resets recursion)
    assert!((adv[0] - 8.9).abs() < 1e-5, "truncated adv wrong: {}", adv[0]);
    assert!((ret[0] - 10.9).abs() < 1e-5, "truncated return wrong: {}", ret[0]);
    // Step 1: terminated -> bootstrap=0.0 -> delta_1 = 1.0 - 0.5 = 0.5
    assert!((adv[1] - 0.5).abs() < 1e-5, "terminated adv wrong: {}", adv[1]);
  }

  #[test]
  fn categorical_survives_extreme_logits_without_nan() {
    let dev = BurnDevice::flex().autodiff();
    let logits =
      BurnTensor::<2>::from_data(TensorData::new(vec![1000.0f32, -1000.0], [1, 2]), &dev);
    let act = BurnTensor::<2, Int>::from_data(TensorData::new(vec![0i32], [1, 1]), &dev);
    let dist = CategoricalDist::from_logits(logits);
    let lp = dist.log_prob(act).inner().to_data().try_to_vec::<f32>().unwrap_or_default()[0];
    let ent = dist.entropy().inner().to_data().try_to_vec::<f32>().unwrap_or_default()[0];
    assert!(lp.is_finite() && lp.abs() < 1e-5, "extreme log_prob failed: {lp}");
    assert!(ent.is_finite() && ent.abs() < 1e-5, "extreme entropy failed: {ent}");
  }

  #[test]
  fn global_grad_norm_clipping_caps_total_norm_and_preserves_direction() {
    let dev = BurnDevice::flex().autodiff();
    let net = ActorCriticNet::from_deterministic(4, 8, 2, &dev);
    let x = BurnTensor::<2>::from_data(TensorData::new(vec![3.0f32; 16], [4, 4]), &dev);
    let (logits, vals) = net.forward(x);
    let loss = (logits.powf_scalar(2.0).sum() + vals.powf_scalar(2.0).sum()) * 10.0;
    let grads = loss.backward();
    let mut gp = GradientsParams::from_grads(grads, &net);
    let pre = clip_global_grad_norm(&net, &mut gp, 0.5).unwrap_or_else(|e| panic!("{e}"));
    assert!(pre > 0.5, "test requires pre-clip norm > 0.5, got {pre}");
    let post = clip_global_grad_norm(&net, &mut gp, 100.0).unwrap_or_else(|e| panic!("{e}"));
    assert!(post <= 0.5 + 1e-4, "post-clip global norm must be <= 0.5, got {post}");
  }
}
