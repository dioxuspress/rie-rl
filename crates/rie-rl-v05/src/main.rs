mod envs;
mod td3_sac;

use std::fs;
use std::path::PathBuf;

use burn::tensor::Device as BurnDevice;
use serde::{Deserialize, Serialize};

use crate::envs::{ContinuousEnv, Pendulum, Reacher2D, Rng};
use crate::td3_sac::{
  ArenaRunReport, V05ParitySnapshot, run_deterministic_v05_parity, train_sac, train_td3,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct V05Report {
  version: String,
  backend: String,
  parity_snapshot: V05ParitySnapshot,
  pendulum_random_baseline: f32,
  reacher_random_baseline: f32,
  pendulum_td3: ArenaRunReport,
  pendulum_sac: ArenaRunReport,
  reacher_td3: ArenaRunReport,
  reacher_sac: ArenaRunReport,
}

fn eval_random_baseline<E: ContinuousEnv>(mut env: E, episodes: usize, seed: u64) -> f32 {
  let mut rng = Rng::from_seed(seed);
  let scale = env.act_scale() as f64;
  let adim = env.act_dim();
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let _ = env.reset_vec();
    loop {
      let a: Vec<f32> = (0..adim).map(|_| rng.uniform_f64(-scale, scale) as f32).collect();
      let (_, r, t, tr) = env.step_vec(&a);
      sum += r;
      if t || tr {
        break;
      }
    }
  }
  sum / episodes.max(1) as f32
}

fn run() -> Result<(), String> {
  let device = BurnDevice::flex().autodiff();
  let parity_snapshot = run_deterministic_v05_parity(&device)?;

  let pendulum_random_baseline = eval_random_baseline(Pendulum::new(9999), 20, 1);
  let reacher_random_baseline = eval_random_baseline(Reacher2D::new(9999), 20, 2);

  // 1. Pendulum-v1 (16,000 steps — 11x fewer env steps than On-Policy PPO!)
  let pendulum_td3 = train_td3("Pendulum-v1", 16_000, 1_000, 96, 42, &device, Pendulum::new)?;
  let pendulum_sac = train_sac("Pendulum-v1", 16_000, 1_000, 96, 42, &device, Pendulum::new)?;

  // 2. Pure-Rust 2-Link Reacher2D (20,000 steps)
  let reacher_td3 = train_td3("Reacher2D", 20_000, 1_000, 96, 77, &device, Reacher2D::new)?;
  let reacher_sac = train_sac("Reacher2D", 20_000, 1_000, 96, 77, &device, Reacher2D::new)?;

  let report = V05Report {
    version: "rie-rl v0.5.0".to_string(),
    backend: "burn-flex-autodiff-0.22.1".to_string(),
    parity_snapshot,
    pendulum_random_baseline,
    reacher_random_baseline,
    pendulum_td3,
    pendulum_sac,
    reacher_td3,
    reacher_sac,
  };

  let out_path = PathBuf::from("metal_metrics.json");
  let json = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?;
  fs::write(&out_path, &json).map_err(|e| format!("write: {e}"))?;

  println!("=== rie-rl v0.5.0 ===");
  println!(
    "Parity SAC: c_loss={:.6} a_loss={:.6} alpha_loss={:.6} post_alpha={:.6} | TD3: c_loss={:.6} a_loss={:.6}",
    report.parity_snapshot.sac_critic_loss,
    report.parity_snapshot.sac_actor_loss,
    report.parity_snapshot.sac_alpha_loss,
    report.parity_snapshot.sac_post_alpha,
    report.parity_snapshot.td3_critic_loss,
    report.parity_snapshot.td3_actor_loss,
  );
  println!(
    "Random baselines: Pendulum={:.1} | Reacher2D={:.1}",
    report.pendulum_random_baseline, report.reacher_random_baseline
  );
  for r in [&report.pendulum_td3, &report.pendulum_sac, &report.reacher_td3, &report.reacher_sac] {
    println!(
      "  {:<4} [{:<11}] ({:>5} steps): peak={:>7.1} final={:>7.1} alpha={:?} ({:.1}s, {:.0} steps/s)",
      r.algorithm,
      r.env_name,
      r.total_steps,
      r.peak_eval_return,
      r.final_eval_return,
      r.final_alpha,
      r.elapsed_sec,
      r.steps_per_sec,
    );
  }
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl-v05 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use burn::module::Module;
  use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData};

  use crate::td3_sac::{SacActor, TwinQCritic, squashed_gaussian_log_prob};

  #[test]
  fn squashed_gaussian_jacobian_stays_finite_at_extreme_u() {
    let dev = BurnDevice::flex().autodiff();
    let u = BurnTensor::<2>::from_data(TensorData::new(vec![20.0f32, -20.0], [1, 2]), &dev);
    let m = BurnTensor::<2>::from_data(TensorData::new(vec![0.0f32, 0.0], [1, 2]), &dev);
    let ls = BurnTensor::<2>::from_data(TensorData::new(vec![0.0f32, 0.0], [1, 2]), &dev);
    let lp = squashed_gaussian_log_prob(u, m, ls, 2.0)
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .unwrap_or_default()[0];
    assert!(lp.is_finite(), "squashed log_prob produced non-finite value at |u|=20: {lp}");
  }

  #[test]
  fn no_grad_critic_still_propagates_input_gradients_to_sac_actor() {
    let dev = BurnDevice::flex().autodiff();
    let actor = SacActor::from_deterministic(3, 1, 8, 2.0, 0.0, &dev);
    let critic = TwinQCritic::from_deterministic(3, 1, 8, 10.0, &dev);
    let frozen_c = critic.clone().no_grad();
    let obs = BurnTensor::<2>::from_data(TensorData::new(vec![0.5f32, -0.3, 0.2], [1, 3]), &dev);
    let eps = BurnTensor::<2>::from_data(TensorData::new(vec![0.4f32], [1, 1]), &dev);
    let (act, _) = actor.sample_with_eps(obs.clone(), eps);
    let (q1, q2) = frozen_c.forward_both(obs, act);
    let loss = -q1.min_pair(q2).mean();
    let grads = loss.backward();
    let actor_gp = burn::optim::GradientsParams::from_grads(grads, &actor);
    assert!(!actor_gp.is_empty(), "actor must receive non-empty gradients through frozen critic");
  }
}
