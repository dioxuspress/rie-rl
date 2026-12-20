mod dqn;
mod replay;

use std::fs;
use std::path::PathBuf;

use burn::tensor::Device as BurnDevice;
#[cfg(feature = "metal")]
use burn::tensor::DeviceKind;
use serde::{Deserialize, Serialize};

use crate::dqn::{
  DqnHyperparams, DqnRunReport, ParitySnapshot, QNetwork, run_deterministic_dqn_parity,
  select_greedy_action, train_dqn_generic,
};
use crate::replay::{CartPole, LunarLander};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BackendStepLatency {
  batch_size: usize,
  hidden: usize,
  flex_ms_per_step: f64,
  gpu_ms_per_step: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct V02Report {
  version: String,
  backend: String,
  parity_snapshot: ParitySnapshot,
  backend_crossover: Vec<BackendStepLatency>,
  cartpole_vanilla_dqn: DqnRunReport,
  cartpole_rainbow_lite: DqnRunReport,
  lunar_lander_rainbow_lite: DqnRunReport,
}

fn bench_dqn_step_ms(batch_size: usize, hidden: usize, device: &BurnDevice) -> Result<f64, String> {
  use crate::dqn::{dqn_train_step, polyak_update};
  use crate::replay::{ReplayBatch, Rng};
  use burn::optim::AdamConfig;

  let obs_dim = 8;
  let num_actions = 4;
  let mut rng = Rng::from_seed(555);
  let mut online = QNetwork::new(obs_dim, hidden, num_actions, true, device);
  let mut target =
    polyak_update(&online, QNetwork::new(obs_dim, hidden, num_actions, true, device), 1.0)?;
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let batch = ReplayBatch {
    indices: (0..batch_size).collect(),
    obs: (0..batch_size * obs_dim).map(|_| rng.uniform_f64(-1.0, 1.0) as f32).collect(),
    next_obs: (0..batch_size * obs_dim).map(|_| rng.uniform_f64(-1.0, 1.0) as f32).collect(),
    actions: (0..batch_size).map(|i| (i % num_actions) as i32).collect(),
    rewards: vec![1.0f32; batch_size],
    terminated: vec![0.0f32; batch_size],
    is_weights: vec![1.0f32; batch_size],
  };
  let hp = DqnHyperparams {
    double_dqn: true,
    dueling: true,
    prioritized: true,
    gamma: 0.99,
    lr: 1e-3,
    tau: 0.005,
    batch_size,
    hidden,
  };
  // Warmup
  for _ in 0..3 {
    let (next_on, _, _, _) =
      dqn_train_step(online, &target, &mut opt, &batch, obs_dim, hp, device)?;
    online = next_on;
    target = polyak_update(&online, target, hp.tau)?;
  }
  let iters = 15;
  let t0 = std::time::Instant::now();
  for _ in 0..iters {
    let (next_on, _, _, _) =
      dqn_train_step(online, &target, &mut opt, &batch, obs_dim, hp, device)?;
    online = next_on;
    target = polyak_update(&online, target, hp.tau)?;
  }
  Ok(t0.elapsed().as_secs_f64() * 1000.0 / iters as f64)
}

fn select_gpu_device() -> (Option<BurnDevice>, &'static str) {
  #[cfg(feature = "metal")]
  {
    (Some(BurnDevice::metal(DeviceKind::DefaultDevice).autodiff()), "burn-flex+metal-0.22.1")
  }
  #[cfg(all(not(feature = "metal"), feature = "cuda"))]
  {
    (Some(BurnDevice::cuda(0).autodiff()), "burn-flex+cuda-0.22.1")
  }
  #[cfg(all(not(feature = "metal"), not(feature = "cuda")))]
  {
    (None, "burn-flex-autodiff-0.22.1")
  }
}

fn eval_cartpole(
  net: &QNetwork,
  episodes: usize,
  seed: u64,
  device: &BurnDevice,
) -> Result<f32, String> {
  let mut env = CartPole::new(seed);
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let mut obs = env.reset();
    loop {
      let (act, _) = select_greedy_action(net, &obs, device)?;
      let (next, r, term, trunc) = env.step(act);
      sum += r;
      obs = next;
      if term || trunc {
        break;
      }
    }
  }
  Ok(sum / episodes.max(1) as f32)
}

fn eval_lunar_lander(
  net: &QNetwork,
  episodes: usize,
  seed: u64,
  device: &BurnDevice,
) -> Result<f32, String> {
  let mut env = LunarLander::new(seed);
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let mut obs = env.reset();
    loop {
      let (act, _) = select_greedy_action(net, &obs, device)?;
      let (next, r, term, trunc) = env.step(act);
      sum += r;
      obs = next;
      if term || trunc {
        break;
      }
    }
  }
  Ok(sum / episodes.max(1) as f32)
}

fn run() -> Result<(), String> {
  let (gpu_device, backend_label) = select_gpu_device();
  let device = BurnDevice::flex().autodiff();
  let parity_snapshot = run_deterministic_dqn_parity(&device)?;

  // Measure Flex CPU vs Metal/CUDA crossover across MLP widths (64 -> 512)
  let mut backend_crossover = Vec::new();
  for &(bs, h) in &[(64usize, 64usize), (256, 256), (512, 512)] {
    let flex_ms = bench_dqn_step_ms(bs, h, &device)?;
    let gpu_ms = match &gpu_device {
      Some(gdev) => Some(bench_dqn_step_ms(bs, h, gdev)?),
      None => None,
    };
    backend_crossover.push(BackendStepLatency {
      batch_size: bs,
      hidden: h,
      flex_ms_per_step: flex_ms,
      gpu_ms_per_step: gpu_ms,
    });
  }

  // 1. CartPole-v1: Vanilla DQN vs Double + Dueling + PER DQN
  let vanilla_hp = DqnHyperparams {
    double_dqn: false,
    dueling: false,
    prioritized: false,
    gamma: 0.99,
    lr: 7e-4,
    tau: 0.005,
    batch_size: 64,
    hidden: 64,
  };
  let mut cp_env_v = CartPole::new(1001);
  let cartpole_vanilla_dqn = train_dqn_generic(
    "Vanilla DQN",
    "CartPole-v1",
    CartPole::OBS_DIM,
    CartPole::NUM_ACTIONS,
    vanilla_hp,
    28_000,
    800,
    4,
    4_000,
    42,
    &device,
    &mut cp_env_v,
    |net| eval_cartpole(net, 10, 9001, &device),
  )?;

  let rainbow_cp_hp = DqnHyperparams {
    double_dqn: true,
    dueling: true,
    prioritized: true,
    gamma: 0.99,
    lr: 7e-4,
    tau: 0.005,
    batch_size: 64,
    hidden: 64,
  };
  let mut cp_env_r = CartPole::new(1001);
  let cartpole_rainbow_lite = train_dqn_generic(
    "Double+Dueling+PER DQN",
    "CartPole-v1",
    CartPole::OBS_DIM,
    CartPole::NUM_ACTIONS,
    rainbow_cp_hp,
    28_000,
    800,
    4,
    4_000,
    42,
    &device,
    &mut cp_env_r,
    |net| eval_cartpole(net, 10, 9001, &device),
  )?;

  // 2. Pure-Rust 2D LunarLander: Double + Dueling + PER DQN
  let lunar_hp = DqnHyperparams {
    double_dqn: true,
    dueling: true,
    prioritized: true,
    gamma: 0.99,
    lr: 6e-4,
    tau: 0.005,
    batch_size: 64,
    hidden: 96,
  };
  let mut ll_env = LunarLander::new(2026);
  let lunar_lander_rainbow_lite = train_dqn_generic(
    "Double+Dueling+PER DQN",
    "LunarLander-2D",
    LunarLander::OBS_DIM,
    LunarLander::NUM_ACTIONS,
    lunar_hp,
    36_000,
    1_000,
    4,
    6_000,
    77,
    &device,
    &mut ll_env,
    |net| eval_lunar_lander(net, 10, 8008, &device),
  )?;

  let report = V02Report {
    version: "rie-rl v0.2.0".to_string(),
    backend: backend_label.to_string(),
    parity_snapshot,
    backend_crossover,
    cartpole_vanilla_dqn,
    cartpole_rainbow_lite,
    lunar_lander_rainbow_lite,
  };

  let out_path = PathBuf::from("metal_metrics.json");
  let json = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize: {e}"))?;
  fs::write(&out_path, &json).map_err(|e| format!("write: {e}"))?;

  println!("=== rie-rl v0.2.0 ({backend_label}) ===");
  println!(
    "Parity 1-step Double+Dueling+PER: loss={:.6} mean_q={:.6}",
    report.parity_snapshot.loss, report.parity_snapshot.mean_q_pred
  );
  for c in &report.backend_crossover {
    println!(
      "  Crossover B={:<3} H={:<3}: Flex={:.3} ms/step | GPU={:?} ms/step",
      c.batch_size, c.hidden, c.flex_ms_per_step, c.gpu_ms_per_step
    );
  }
  for run in
    [&report.cartpole_vanilla_dqn, &report.cartpole_rainbow_lite, &report.lunar_lander_rainbow_lite]
  {
    println!(
      "  {:<24} [{:<14}]: peak={:>7.1} final={:>7.1} mean_q={:>6.2} ({:.1}s, {:.0} steps/s)",
      run.name,
      run.env_name,
      run.peak_eval_return,
      run.final_eval_return,
      run.final_mean_q,
      run.elapsed_sec,
      run.steps_per_sec,
    );
  }
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl-v02 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::dqn::polyak_update;
  use crate::replay::{Rng, SoaReplayBuffer, SumTree};

  #[test]
  fn sum_tree_proportional_sampling_matches_weights() {
    let mut tree = SumTree::new(4);
    tree.update(0, 1.0);
    tree.update(1, 3.0);
    tree.update(2, 6.0);
    tree.update(3, 10.0);
    assert!((tree.total() - 20.0).abs() < 1e-12);
    assert_eq!(tree.sample_idx(0.5, 4), 0);
    assert_eq!(tree.sample_idx(2.5, 4), 1);
    assert_eq!(tree.sample_idx(8.0, 4), 2);
    assert_eq!(tree.sample_idx(15.0, 4), 3);
  }

  #[test]
  fn per_replay_buffer_updates_priorities_and_normalizes_is_weights() {
    let mut buf = SoaReplayBuffer::new(16, 4, true, 0.6);
    for i in 0..10 {
      let s = [i as f32; 4];
      buf.push(&s, i % 2, 1.0, &s, false);
    }
    buf.update_priorities(&[0, 1], &[10.0, 0.01]);
    let mut rng = Rng::from_seed(99);
    let batch = buf.sample(8, 0.5, &mut rng).unwrap_or_else(|e| panic!("sample: {e}"));
    let max_w = batch.is_weights.iter().copied().fold(0.0f32, f32::max);
    assert!((max_w - 1.0).abs() < 1e-5, "max IS weight must be normalized to 1.0, got {max_w}");
  }

  #[test]
  fn polyak_soft_update_blends_exact_ratio_on_device() {
    let dev = BurnDevice::flex().autodiff();
    let online = QNetwork::from_deterministic(4, 8, 2, true, 0.0, &dev);
    let target = QNetwork::from_deterministic(4, 8, 2, true, 5.0, &dev);
    let w_on = online.export_pytorch_weights().unwrap_or_else(|e| panic!("{e}"));
    let w_tg = target.export_pytorch_weights().unwrap_or_else(|e| panic!("{e}"));
    let tau = 0.25f32;
    let blended = polyak_update(&online, target, tau).unwrap_or_else(|e| panic!("{e}"));
    let w_bl = blended.export_pytorch_weights().unwrap_or_else(|e| panic!("{e}"));
    for (k, v_bl) in &w_bl {
      for ((&o, &t), &b) in w_on[k].iter().zip(w_tg[k].iter()).zip(v_bl.iter()) {
        let expect = (1.0 - tau) * t + tau * o;
        assert!((b - expect).abs() < 1e-6, "polyak mismatch in {k}: {b} vs {expect}");
      }
    }
  }
}
