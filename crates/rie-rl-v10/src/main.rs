mod cubecl_kernel;
mod impala;
mod production;

use std::fs;

use serde::Serialize;

use crate::cubecl_kernel::{CubeclBenchRow, run_cubecl_fused_ppo_benchmark};
use crate::impala::{
  ImpalaRunReport, PlainPolicyWeights, VTraceInput, compute_vtrace, train_impala,
};
use crate::production::{
  AtomicCheckpointReport, WatchdogReport, run_watchdog_drill, save_atomic_safetensors,
  verify_wasm_policy_parity,
};

#[derive(Debug, Serialize)]
struct VTraceParityProbe {
  target_logp: Vec<f32>,
  behavior_logp: Vec<f32>,
  rewards: Vec<f32>,
  terminated: Vec<bool>,
  values: Vec<f32>,
  bootstrap_value: f32,
  gamma: f32,
  rho_bar: f32,
  c_bar: f32,
  vs: Vec<f32>,
  pg_advantages: Vec<f32>,
  cubecl_fused_ppo_first16: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct MetricsOutput {
  engine: String,
  burn_version: String,
  vtrace_parity_probe: VTraceParityProbe,
  cubecl_bench: Vec<CubeclBenchRow>,
  impala_vtrace_lag0: ImpalaRunReport,
  impala_vtrace_lag4: ImpalaRunReport,
  uncorrected_a2c_lag4: ImpalaRunReport,
  checkpoint_and_wasm: AtomicCheckpointReport,
  watchdog_drill: WatchdogReport,
}

fn run() -> Result<(), String> {
  println!("==> [1/5] Launching custom CubeCL 0.11 Fused PPO-Clip GPU Kernel & parity benchmark");
  let (cubecl_bench, cubecl_first16) = run_cubecl_fused_ppo_benchmark()?;
  for row in &cubecl_bench {
    println!(
      "    [{}] N={:<7} cpu={:.3}ms gpu={:.3}ms speedup={:.2}x max_diff={:.2e}",
      row.backend, row.num_elements, row.cpu_ms, row.cubecl_gpu_ms, row.speedup, row.max_abs_diff
    );
  }

  println!("==> [2/5] Running deterministic V-Trace parity probe");
  let target_logp = vec![-0.4f32, -0.9, -0.2, -1.5, -0.6, -0.3];
  let behavior_logp = vec![-0.8f32, -0.5, -0.7, -0.9, -0.4, -1.1];
  let rewards = vec![1.0f32, 1.0, 1.0, 0.0, 1.0, 1.0];
  let terminated = vec![false, false, false, true, false, false];
  let values = vec![12.0f32, 11.5, 10.2, 8.4, 15.0, 14.2];
  let bootstrap_value = 13.8f32;
  let vt = compute_vtrace(&VTraceInput {
    target_logp: &target_logp,
    behavior_logp: &behavior_logp,
    rewards: &rewards,
    terminated: &terminated,
    values: &values,
    bootstrap_value,
    gamma: 0.99,
    rho_bar: 1.0,
    c_bar: 1.0,
  });
  let vtrace_parity_probe = VTraceParityProbe {
    target_logp,
    behavior_logp,
    rewards,
    terminated,
    values,
    bootstrap_value,
    gamma: 0.99,
    rho_bar: 1.0,
    c_bar: 1.0,
    vs: vt.vs,
    pg_advantages: vt.pg_advantages,
    cubecl_fused_ppo_first16: cubecl_first16,
  };

  println!(
    "==> [3/5] Running IMPALA Multi-Thread Actor-Learner & Off-Policy Lag Ablation (CartPole-v1)"
  );
  let (trained_net, impala_vtrace_lag0) = train_impala(true, 0, 4, 480, 32, 20261001)?;
  let (_, impala_vtrace_lag4) = train_impala(true, 4, 4, 480, 32, 20261001)?;
  let (_, uncorrected_a2c_lag4) = train_impala(false, 4, 4, 480, 32, 20261001)?;
  for rep in [&impala_vtrace_lag0, &impala_vtrace_lag4, &uncorrected_a2c_lag4] {
    println!(
      "    {:<24} steps={} ({:.0} steps/s) peak={:.1} final={:.1} mean_rho={:.3}",
      rep.mode,
      rep.total_env_steps,
      rep.steps_per_sec,
      rep.peak_eval_return,
      rep.final_eval_return,
      rep.mean_rho
    );
  }

  println!("==> [4/5] Atomic Safetensors Checkpoint & Zero-Backend WASM Policy Parity Check");
  let weights = PlainPolicyWeights::from_module(&trained_net)?;
  let ckpt_path = "rie_rl_v10_cartpole.safetensors";
  let (bytes, roundtrip_max_diff) = save_atomic_safetensors(&weights, ckpt_path)?;
  let wasm_parity_max_diff = verify_wasm_policy_parity(&trained_net, &weights)?;
  let wasm_json = serde_json::to_string(&weights).map_err(|e| format!("wasm json: {e}"))?;
  fs::write("wasm_policy_weights.json", wasm_json).map_err(|e| format!("write wasm json: {e}"))?;
  println!(
    "    atomic ckpt={} bytes, roundtrip_diff={:.2e}, wasm_vs_burn_diff={:.2e}",
    bytes, roundtrip_max_diff, wasm_parity_max_diff
  );
  let checkpoint_and_wasm = AtomicCheckpointReport {
    ckpt_path: ckpt_path.to_string(),
    bytes,
    roundtrip_max_diff,
    wasm_parity_max_diff,
  };

  println!("==> [5/5] Running KL-Spike / NaN Auto-Rollback Watchdog & Structured Telemetry Drill");
  let watchdog_drill = run_watchdog_drill(&weights)?;
  println!(
    "    rollbacks_triggered={}, final_lr={:.6}, telemetry=telemetry.jsonl",
    watchdog_drill.rollbacks_triggered, watchdog_drill.final_lr
  );

  let output = MetricsOutput {
    engine: "rie-rl v1.0.0".to_string(),
    burn_version: "0.22.1".to_string(),
    vtrace_parity_probe,
    cubecl_bench,
    impala_vtrace_lag0,
    impala_vtrace_lag4,
    uncorrected_a2c_lag4,
    checkpoint_and_wasm,
    watchdog_drill,
  };
  let json = serde_json::to_string_pretty(&output).map_err(|e| format!("serialize: {e}"))?;
  fs::write("metal_metrics.json", json).map_err(|e| format!("write metal_metrics.json: {e}"))?;
  println!("==> Saved metal_metrics.json");
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl v1.0.0 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use crate::cubecl_kernel::ppo_clip_cpu_reference;
  use crate::impala::{PlainPolicyWeights, VTraceInput, compute_vtrace};
  use crate::production::SafetyWatchdog;

  #[test]
  fn vtrace_reduces_to_td_return_when_on_policy_and_clips_off_policy() {
    let lp = [-0.5f32, -0.5, -0.5];
    let r = [1.0f32, 1.0, 1.0];
    let term = [false, false, true];
    let v = [2.0f32, 1.5, 1.0];
    let on = compute_vtrace(&VTraceInput {
      target_logp: &lp,
      behavior_logp: &lp,
      rewards: &r,
      terminated: &term,
      values: &v,
      bootstrap_value: 0.0,
      gamma: 0.99,
      rho_bar: 1.0,
      c_bar: 1.0,
    });
    assert!((on.mean_rho - 1.0).abs() < 1e-6);
    assert!((on.vs[2] - 1.0).abs() < 1e-6);

    // Huge off-policy ratio must be truncated cleanly at rho_bar = 1.0
    let stale = [-10.0f32, -10.0, -10.0];
    let off = compute_vtrace(&VTraceInput {
      target_logp: &lp,
      behavior_logp: &stale,
      rewards: &r,
      terminated: &term,
      values: &v,
      bootstrap_value: 0.0,
      gamma: 0.99,
      rho_bar: 1.0,
      c_bar: 1.0,
    });
    assert!((off.mean_rho - 1.0).abs() < 1e-6);
  }

  #[test]
  fn watchdog_rolls_back_and_halves_lr_on_nan_and_kl_spike() {
    let dummy = PlainPolicyWeights {
      obs_dim: 4,
      hidden: 2,
      act_dim: 2,
      fc1_w: vec![0.1; 8],
      fc1_b: vec![0.0; 2],
      fc2_w: vec![0.1; 4],
      fc2_b: vec![0.0; 2],
      head_w: vec![0.1; 4],
      head_b: vec![0.0; 2],
    };
    let mut wd = SafetyWatchdog::new(0.05, 1e-3, dummy.clone());
    let (_, ev_nan) = wd.guard_step(1, f32::NAN, 0.01, dummy.clone());
    assert_eq!(ev_nan.status, "rollback_nan");
    assert!((wd.lr - 5e-4).abs() < 1e-9);
    let (_, ev_kl) = wd.guard_step(2, 0.5, 0.12, dummy);
    assert_eq!(ev_kl.status, "rollback_kl_spike");
    assert_eq!(wd.rollbacks, 2);

    let out = ppo_clip_cpu_reference(&[-0.5], &[-0.9], &[1.0], 0.2, 0.28);
    assert!((out[0] - (-1.28)).abs() < 1e-5);
  }
}
