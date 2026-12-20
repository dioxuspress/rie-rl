mod envs;
mod tabular;

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::Device as BurnDevice;
#[cfg(feature = "metal")]
use burn::tensor::DeviceKind;
use serde::{Deserialize, Serialize};

use crate::envs::{
  CartPole, FrozenLake4x4, Pendulum, PhysicsParityReport, RayonVecEnv,
  run_deterministic_physics_probe,
};
use crate::tabular::{
  CliffWalkingComparison, DpResult, TabularFrozenLakeRow, benchmark_cliff_walking,
  benchmark_frozen_lake_tabular, policy_iteration, value_iteration,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VecEnvBenchRow {
  env_name: String,
  num_envs: usize,
  mode: String,
  total_steps: usize,
  elapsed_ms: f64,
  steps_per_sec: f64,
  episodes_completed: usize,
  burn_pack_steps_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct V01Report {
  version: String,
  backend: String,
  dp_value_iteration: DpResult,
  dp_policy_iteration: DpResult,
  dp_vi_vs_pi_max_diff: f64,
  frozen_lake_tabular: Vec<TabularFrozenLakeRow>,
  cliff_walking: CliffWalkingComparison,
  physics_parity: PhysicsParityReport,
  vec_env_benchmarks: Vec<VecEnvBenchRow>,
  burn_obs_tensor_checksum: f32,
}

fn bench_cartpole_vecenv(
  num_envs: usize,
  total_steps: usize,
  parallel: bool,
  device: &BurnDevice,
) -> Result<(VecEnvBenchRow, f32), String> {
  let envs: Vec<CartPole> = (0..num_envs).map(|i| CartPole::new(10_000 + i as u64)).collect();
  let threshold = if parallel { 1 } else { usize::MAX };
  let mut vec_env = RayonVecEnv::new(envs, threshold);
  let _ = vec_env.reset_all(42);
  let iters = (total_steps / num_envs).max(1);
  let actual_steps = iters * vec_env.num_envs();
  let actions: Vec<usize> = (0..num_envs).map(|i| i & 1).collect();

  // Warmup
  for _ in 0..8 {
    let _ = vec_env.step_batch(&actions)?;
  }

  // 1. Pure env stepping throughput (no tensor copy)
  let t0 = Instant::now();
  let mut episodes = 0usize;
  let mut reward_acc = 0.0f64;
  for step in 0..iters {
    let step_actions: Vec<usize> = (0..num_envs).map(|i| (i + step) & 1).collect();
    let batch = vec_env.step_batch(&step_actions)?;
    reward_acc += batch.rewards.iter().map(|&r| r as f64).sum::<f64>();
    episodes +=
      batch.terminated.iter().zip(batch.truncated.iter()).filter(|&(&t, &tr)| t || tr).count();
  }
  let elapsed = t0.elapsed().as_secs_f64();
  let steps_per_sec = actual_steps as f64 / elapsed.max(1e-9);
  let _ = reward_acc;

  // 2. End-to-end stepping + Burn 0.22 Tensor<2> packing throughput
  let pack_iters = (iters / 4).max(32).min(iters);
  let pack_steps = pack_iters * num_envs;
  let t1 = Instant::now();
  let mut checksum = 0.0f32;
  for _ in 0..pack_iters {
    let batch = vec_env.step_batch(&actions)?;
    let obs_t = batch.obs_tensor(device);
    let mean_v = obs_t
      .mean()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("burn obs tensor read: {e:?}"))?;
    checksum += mean_v.first().copied().unwrap_or(0.0);
  }
  let pack_elapsed = t1.elapsed().as_secs_f64();
  let burn_pack_steps_per_sec = pack_steps as f64 / pack_elapsed.max(1e-9);

  Ok((
    VecEnvBenchRow {
      env_name: "CartPole-v1".to_string(),
      num_envs,
      mode: if parallel { "rayon".to_string() } else { "sequential".to_string() },
      total_steps: actual_steps,
      elapsed_ms: elapsed * 1000.0,
      steps_per_sec,
      episodes_completed: episodes,
      burn_pack_steps_per_sec,
    },
    checksum / pack_iters as f32,
  ))
}

fn bench_pendulum_vecenv(
  num_envs: usize,
  total_steps: usize,
  parallel: bool,
  device: &BurnDevice,
) -> Result<VecEnvBenchRow, String> {
  let envs: Vec<Pendulum> = (0..num_envs).map(|i| Pendulum::new(20_000 + i as u64)).collect();
  let threshold = if parallel { 1 } else { usize::MAX };
  let mut vec_env = RayonVecEnv::new(envs, threshold);
  let _ = vec_env.reset_all(99);
  let iters = (total_steps / num_envs).max(1);
  let actual_steps = iters * num_envs;
  let actions: Vec<f32> = (0..num_envs).map(|i| (((i % 9) as f32) - 4.0) * 0.45).collect();

  for _ in 0..8 {
    let _ = vec_env.step_batch(&actions)?;
  }

  let t0 = Instant::now();
  let mut episodes = 0usize;
  for _ in 0..iters {
    let batch = vec_env.step_batch(&actions)?;
    episodes += batch.final_obs.iter().filter(|f| f.is_some()).count();
  }
  let elapsed = t0.elapsed().as_secs_f64();

  let pack_iters = (iters / 4).max(32).min(iters);
  let pack_steps = pack_iters * num_envs;
  let t1 = Instant::now();
  for _ in 0..pack_iters {
    let batch = vec_env.step_batch(&actions)?;
    let obs_t = batch.obs_tensor(device);
    let _ = obs_t
      .mean()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("burn pendulum read: {e:?}"))?;
  }
  let pack_elapsed = t1.elapsed().as_secs_f64();

  Ok(VecEnvBenchRow {
    env_name: "Pendulum-v1".to_string(),
    num_envs,
    mode: if parallel { "rayon".to_string() } else { "sequential".to_string() },
    total_steps: actual_steps,
    elapsed_ms: elapsed * 1000.0,
    steps_per_sec: actual_steps as f64 / elapsed.max(1e-9),
    episodes_completed: episodes,
    burn_pack_steps_per_sec: pack_steps as f64 / pack_elapsed.max(1e-9),
  })
}

fn select_device() -> (BurnDevice, &'static str) {
  #[cfg(feature = "metal")]
  {
    (BurnDevice::metal(DeviceKind::DefaultDevice), "burn-metal-0.22.1")
  }
  #[cfg(all(not(feature = "metal"), feature = "cuda"))]
  {
    (BurnDevice::cuda(0), "burn-cuda-0.22.1")
  }
  #[cfg(all(not(feature = "metal"), not(feature = "cuda")))]
  {
    (BurnDevice::flex(), "burn-flex-cpu-0.22.1")
  }
}

fn run() -> Result<(), String> {
  let (device, backend_label) = select_device();
  let gamma = 0.99;

  // 1. Exact DP on FrozenLake4x4 (slippery)
  let lake = FrozenLake4x4::new(true, 42);
  let (vi, q_star) = value_iteration(&lake, gamma, 1e-12, 10_000);
  let pi = policy_iteration(&lake, gamma, 1e-12);
  let vi_vs_pi_diff =
    vi.v_star.iter().zip(pi.v_star.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);

  // 2. Model-free tabular algorithms on FrozenLake4x4 + CliffWalking
  let fl_rows = benchmark_frozen_lake_tabular(&q_star, &vi.v_star, gamma, 25_000);
  let cliff = benchmark_cliff_walking(2_500);

  // 3. Deterministic physics parity probe
  let physics_parity = run_deterministic_physics_probe();

  // 4. VecEnv throughput benchmarks (1, 16, 64, 256 envs)
  let mut vec_rows = Vec::new();
  let mut last_checksum = 0.0f32;
  for &(num_envs, parallel, steps) in &[
    (1usize, false, 200_000usize),
    (16, false, 400_000),
    (64, false, 640_000),
    (64, true, 640_000),
    (256, false, 1_024_000),
    (256, true, 1_024_000),
  ] {
    let (row, csum) = bench_cartpole_vecenv(num_envs, steps, parallel, &device)?;
    last_checksum = csum;
    vec_rows.push(row);
  }
  vec_rows.push(bench_pendulum_vecenv(256, 1_024_000, false, &device)?);
  vec_rows.push(bench_pendulum_vecenv(256, 1_024_000, true, &device)?);

  let report = V01Report {
    version: "rie-rl v0.1.0".to_string(),
    backend: backend_label.to_string(),
    dp_value_iteration: vi,
    dp_policy_iteration: pi,
    dp_vi_vs_pi_max_diff: vi_vs_pi_diff,
    frozen_lake_tabular: fl_rows,
    cliff_walking: cliff,
    physics_parity,
    vec_env_benchmarks: vec_rows,
    burn_obs_tensor_checksum: last_checksum,
  };

  let out_path = PathBuf::from("metal_metrics.json");
  let json = serde_json::to_string_pretty(&report).map_err(|e| format!("serialize report: {e}"))?;
  fs::write(&out_path, &json).map_err(|e| format!("write {}: {e}", out_path.display()))?;

  println!("=== rie-rl v0.1.0 ({backend_label}) ===");
  println!(
    "DP FrozenLake(slippery, gamma=0.99): VI iters={} V*(0)={:.6} eval={:.1}% | PI iters={} V*(0)={:.6} | |VI-PI|={:.2e} | max_contraction={:.4}",
    report.dp_value_iteration.iterations,
    report.dp_value_iteration.start_value,
    report.dp_value_iteration.eval_success_rate * 100.0,
    report.dp_policy_iteration.iterations,
    report.dp_policy_iteration.start_value,
    report.dp_vi_vs_pi_max_diff,
    report.dp_value_iteration.max_contraction_ratio,
  );
  for r in &report.frozen_lake_tabular {
    println!(
      "  Tabular {:<15}: max|Q-Q*|={:.4} mean|V-V*|={:.4} greedy_win={:.1}%",
      r.algorithm,
      r.max_q_err_vs_dp,
      r.mean_v_err_vs_dp,
      r.greedy_success_rate * 100.0,
    );
  }
  println!(
    "CliffWalking (eps=0.1, 2500 eps): SARSA online={:.1} greedy={:.1} falls={} | Q-Learning online={:.1} greedy={:.1} falls={} | ExpectedSARSA online={:.1} greedy={:.1} falls={}",
    report.cliff_walking.sarsa_last_500_mean_return,
    report.cliff_walking.sarsa_greedy_return,
    report.cliff_walking.sarsa_cliff_falls,
    report.cliff_walking.q_learning_last_500_mean_return,
    report.cliff_walking.q_learning_greedy_return,
    report.cliff_walking.q_learning_cliff_falls,
    report.cliff_walking.expected_sarsa_last_500_mean_return,
    report.cliff_walking.expected_sarsa_greedy_return,
    report.cliff_walking.expected_sarsa_cliff_falls,
  );
  for b in &report.vec_env_benchmarks {
    println!(
      "  VecEnv {:<11} N={:<3} {:<10}: {:>10.0} steps/s (Burn pack: {:>9.0} steps/s, episodes={})",
      b.env_name,
      b.num_envs,
      b.mode,
      b.steps_per_sec,
      b.burn_pack_steps_per_sec,
      b.episodes_completed
    );
  }
  println!("Wrote {}", out_path.display());
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl-v01 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn dp_vi_matches_pi_and_respects_contraction_bound() {
    let lake = FrozenLake4x4::new(true, 7);
    let gamma = 0.99;
    let (vi, _) = value_iteration(&lake, gamma, 1e-12, 10_000);
    let pi = policy_iteration(&lake, gamma, 1e-12);
    let max_diff =
      vi.v_star.iter().zip(pi.v_star.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    assert!(max_diff < 1e-9, "VI vs PI max diff too large: {max_diff}");
    assert!(
      vi.max_contraction_ratio <= gamma + 1e-9,
      "Bellman contraction ratio {} exceeded gamma {}",
      vi.max_contraction_ratio,
      gamma
    );
    assert!(
      vi.eval_success_rate > 0.70,
      "optimal policy win rate too low: {}",
      vi.eval_success_rate
    );
  }

  #[test]
  fn cliff_walking_separates_sarsa_safety_from_q_learning_optimal_greedy() {
    let cmp = benchmark_cliff_walking(2_000);
    assert!(
      cmp.sarsa_last_500_mean_return > cmp.q_learning_last_500_mean_return,
      "Expected SARSA online return ({}) > Q-Learning ({})",
      cmp.sarsa_last_500_mean_return,
      cmp.q_learning_last_500_mean_return
    );
    assert!(
      (cmp.q_learning_greedy_return - (-13.0)).abs() < 1e-6,
      "Expected Q-Learning greedy cliff-edge path return -13.0, got {}",
      cmp.q_learning_greedy_return
    );
  }

  #[test]
  fn vecenv_preserves_final_obs_on_truncation_auto_reset() {
    let mut cp = CartPole::new(1);
    cp.max_steps = 3;
    let mut vec = RayonVecEnv::new(vec![cp], 4);
    let _ = vec.reset_all(123);
    let mut saw_truncation = false;
    for _ in 0..5 {
      let batch = vec.step_batch(&[1]).unwrap_or_else(|e| panic!("step failed: {e}"));
      if batch.truncated[0] {
        saw_truncation = true;
        assert!(!batch.terminated[0], "truncation must not set terminated=true");
        let fobs = batch.final_obs[0].as_ref().unwrap_or_else(|| panic!("missing final_obs"));
        assert_eq!(fobs.len(), 4);
        // Auto-reset puts new initial obs (within [-0.05, 0.05]) in obs_flat,
        // distinct from the evolved pre-reset state stored in final_obs.
        assert!(batch.obs_flat.iter().all(|v| v.abs() <= 0.0501));
        assert_ne!(fobs.as_slice(), batch.obs_flat.as_slice());
      }
    }
    assert!(saw_truncation, "expected CartPole with max_steps=3 to trigger truncation");
  }

  #[test]
  fn burn_tensor_packing_preserves_shape_and_values() {
    let envs = vec![CartPole::new(1), CartPole::new(2), CartPole::new(3), CartPole::new(4)];
    let mut vec = RayonVecEnv::new(envs, 8);
    let _ = vec.reset_all(77);
    let batch = vec.step_batch(&[0, 1, 0, 1]).unwrap_or_else(|e| panic!("step failed: {e}"));
    let dev = BurnDevice::flex();
    let t = batch.obs_tensor(&dev);
    assert_eq!(t.dims(), [4, 4]);
    let raw = t.to_data().try_to_vec::<f32>().unwrap_or_else(|e| panic!("read: {e:?}"));
    assert_eq!(raw, batch.obs_flat);
  }
}
