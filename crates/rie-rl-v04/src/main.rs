mod envs;
mod ppo;

use std::fs;
use std::path::PathBuf;

use burn::tensor::Device as BurnDevice;
use serde::{Deserialize, Serialize};

use crate::envs::{CartPole, LunarLander};
use crate::ppo::{
  PpoConfig, PpoRunReport, V04ParitySnapshot, run_deterministic_v04_parity, train_ppo_discrete,
  train_ppo_pendulum,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct V04Report {
  version: String,
  backend: String,
  parity_snapshot: V04ParitySnapshot,
  cartpole_naive_ppo: PpoRunReport,
  cartpole_full_12detail_ppo: PpoRunReport,
  lunar_lander_ppo: PpoRunReport,
  pendulum_continuous_ppo: PpoRunReport,
}

fn run() -> Result<(), String> {
  let device = BurnDevice::flex().autodiff();
  let parity_snapshot = run_deterministic_v04_parity(&device)?;

  // 1. CartPole-v1 ablation: Naive PPO (no ortho init, no adv norm, no vclip, no LR anneal)
  //    vs Full 12-Detail PPO (solves to 500.0 and stays locked at 500.0!)
  let naive_cp_cfg = PpoConfig {
    num_envs: 8,
    rollout_steps: 64,
    total_updates: 120, // 61,440 steps (same budget as Ch03 A2C!)
    update_epochs: 4,
    num_minibatches: 4,
    gamma: 0.99,
    gae_lambda: 0.95,
    clip_eps: 0.2,
    vf_coef: 0.5,
    ent_coef: 0.01,
    lr: 1e-3,
    max_grad_norm: 0.5,
    target_kl: None,
    hidden: 64,
    ortho_init: false,
    norm_adv: false,
    clip_vloss: false,
    anneal_lr: false,
    norm_obs: false,
    norm_reward: false,
  };
  let cartpole_naive_ppo = train_ppo_discrete(
    "Naive PPO (no 12 details)",
    "CartPole-v1",
    naive_cp_cfg,
    42,
    &device,
    CartPole::new,
  )?;

  let full_cp_cfg = PpoConfig {
    ortho_init: true,
    norm_adv: true,
    clip_vloss: true,
    anneal_lr: true,
    target_kl: Some(0.03),
    ..naive_cp_cfg
  };
  let cartpole_full_12detail_ppo = train_ppo_discrete(
    "Full 12-Detail PPO",
    "CartPole-v1",
    full_cp_cfg,
    42,
    &device,
    CartPole::new,
  )?;

  // 2. Discrete LunarLander-2D PPO
  let lunar_cfg = PpoConfig {
    num_envs: 8,
    rollout_steps: 128,
    total_updates: 150, // 153,600 steps
    update_epochs: 4,
    num_minibatches: 4,
    gamma: 0.99,
    gae_lambda: 0.95,
    clip_eps: 0.2,
    vf_coef: 0.5,
    ent_coef: 0.01,
    lr: 7e-4,
    max_grad_norm: 0.5,
    target_kl: Some(0.03),
    hidden: 64,
    ortho_init: true,
    norm_adv: true,
    clip_vloss: true,
    anneal_lr: true,
    norm_obs: true,
    norm_reward: false,
  };
  let lunar_lander_ppo = train_ppo_discrete(
    "Full 12-Detail PPO",
    "LunarLander-2D",
    lunar_cfg,
    77,
    &device,
    LunarLander::new,
  )?;

  // 3. Continuous Pendulum-v1 PPO (DiagGaussian + obs/reward Welford normalization)
  let pend_cfg = PpoConfig {
    num_envs: 8,
    rollout_steps: 128,
    total_updates: 180, // 184,320 steps
    update_epochs: 10,
    num_minibatches: 8,
    gamma: 0.99,
    gae_lambda: 0.95,
    clip_eps: 0.2,
    vf_coef: 0.5,
    ent_coef: 0.0,
    lr: 1e-3,
    max_grad_norm: 0.5,
    target_kl: Some(0.03),
    hidden: 64,
    ortho_init: true,
    norm_adv: true,
    clip_vloss: true,
    anneal_lr: true,
    norm_obs: true,
    norm_reward: true,
  };
  let pendulum_continuous_ppo =
    train_ppo_pendulum("Continuous PPO (12 Details)", pend_cfg, 123, &device)?;

  let report = V04Report {
    version: "rie-rl v0.4.0".to_string(),
    backend: "burn-flex-autodiff-0.22.1".to_string(),
    parity_snapshot,
    cartpole_naive_ppo,
    cartpole_full_12detail_ppo,
    lunar_lander_ppo,
    pendulum_continuous_ppo,
  };

  let out_path = PathBuf::from("metal_metrics.json");
  let json = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?;
  fs::write(&out_path, &json).map_err(|e| format!("write: {e}"))?;

  println!("=== rie-rl v0.4.0 ===");
  println!(
    "Parity 1-step PPO: total_loss={:.6} approx_kl={:.6} clip_frac={:.3} gnorm={:.6}",
    report.parity_snapshot.total_loss,
    report.parity_snapshot.approx_kl,
    report.parity_snapshot.clip_fraction,
    report.parity_snapshot.pre_clip_grad_norm,
  );
  for r in [
    &report.cartpole_naive_ppo,
    &report.cartpole_full_12detail_ppo,
    &report.lunar_lander_ppo,
    &report.pendulum_continuous_ppo,
  ] {
    println!(
      "  {:<28} [{:<14}]: peak={:>7.1} final={:>7.1} tail3={:>7.1} ev={:.3} kl_stops={} ({:.1}s, {:.0} steps/s)",
      r.name,
      r.env_name,
      r.peak_eval_return,
      r.final_eval_return,
      r.tail_mean_eval_return,
      r.final_explained_variance,
      r.early_kl_stops,
      r.elapsed_sec,
      r.steps_per_sec,
    );
  }
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl-v04 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use crate::envs::{Rng, RunningMeanStd};
  use crate::ppo::{compute_explained_variance, orthogonal_matrix};

  #[test]
  fn orthogonal_init_satisfies_qtq_equals_gain_squared_identity() {
    let mut rng = Rng::from_seed(42);
    let gain = 2.0f64.sqrt();
    let rows = 16;
    let cols = 8;
    let w = orthogonal_matrix(rows, cols, gain, &mut rng);
    for i in 0..cols {
      for j in 0..cols {
        let mut dot = 0.0f64;
        for r in 0..rows {
          dot += (w[r * cols + i] as f64) * (w[r * cols + j] as f64);
        }
        let expect = if i == j { gain * gain } else { 0.0 };
        assert!((dot - expect).abs() < 1e-4, "Q^T Q[{i},{j}] = {dot} != {expect}");
      }
    }
  }

  #[test]
  fn welford_running_mean_std_tracks_stream_and_clips() {
    let mut rms = RunningMeanStd::new(2);
    for i in 0..1000 {
      let x = (i % 10) as f32;
      rms.update_single(&[x, x * 2.0]);
    }
    let norm = rms.normalize_clipped(&[1000.0, -1000.0], 10.0);
    assert_eq!(norm, vec![10.0, -10.0]);
  }

  #[test]
  fn explained_variance_is_one_for_perfect_predictor() {
    let y = [1.0f32, 2.0, 3.0, 4.0, 5.0];
    let ev = compute_explained_variance(&y, &y);
    assert!((ev - 1.0).abs() < 1e-6);
  }
}
