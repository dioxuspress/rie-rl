mod agent_rl;
mod sandbox;

use std::fs;

use burn::module::Module;
use burn::tensor::Device;
use serde::Serialize;

use crate::agent_rl::{
  AgentEvalReport, AgentGrpoConfig, AgentParityProbe, AgentPolicyLM, AgentTrainReport,
  SafetensorsExportReport, evaluate_agent, export_rie_agent_safetensors, run_parity_probe,
  train_agent_grpo, warm_start_sft,
};
use crate::sandbox::{
  AsyncSandboxBench, MAX_EPISODE_TOKENS, Rng, VOCAB_SIZE, benchmark_async_sandbox_pool,
  build_agent_datasets,
};

#[derive(Debug, Serialize)]
struct MetricsOutput {
  engine: String,
  burn_version: String,
  parity_probe: AgentParityProbe,
  async_sandbox_bench: AsyncSandboxBench,
  sft_baseline: AgentEvalReport,
  masked_obs_grpo: AgentTrainReport,
  unmasked_obs_ablation: AgentTrainReport,
  safetensors_export: SafetensorsExportReport,
}

async fn run() -> Result<(), String> {
  println!("==> [1/5] Running deterministic Multi-Turn Observation Masking + GRPO parity probe");
  let parity_probe = run_parity_probe()?;
  println!(
    "    masked_loss={:.6}, k3_kl={:.6}, obs_perturbation_diff={:.2e}",
    parity_probe.masked_loss, parity_probe.k3_kl, parity_probe.obs_perturbation_loss_diff
  );

  let (train_set, test_set) = build_agent_datasets(20260901);

  println!("==> [2/5] Benchmarking Tokio async concurrent sandbox rollout pool + staleness filter");
  let async_sandbox_bench = benchmark_async_sandbox_pool(&train_set, 2).await?;
  println!(
    "    tasks={} concurrency={} cap={} elapsed={:.2}ms ({:.0} tool_calls/s) stale_dropped={}",
    async_sandbox_bench.tasks_executed,
    async_sandbox_bench.worker_concurrency,
    async_sandbox_bench.channel_capacity,
    async_sandbox_bench.elapsed_ms,
    async_sandbox_bench.tool_calls_per_sec,
    async_sandbox_bench.stale_dropped_count
  );

  println!("==> [3/5] Training brief multi-turn SFT warm-start checkpoint");
  let train_dev = Device::flex().autodiff();
  let eval_dev = Device::flex();
  let mut rng = Rng::from_seed(20260902);
  let base =
    AgentPolicyLM::new(VOCAB_SIZE, MAX_EPISODE_TOKENS, 48, 4, 96, 2, &train_dev).materialize();
  let sft = warm_start_sft(base, &train_set, 160, 24, 3e-3, &train_dev, &mut rng)?;
  let sft_baseline = evaluate_agent(&sft, &test_set, &eval_dev, &mut rng)?;
  println!(
    "    SFT checkpoint: solve={:.1}%, grounded={:.1}%, halluc_obs={:.1}%, mean_r={:.3}",
    sft_baseline.solve_rate * 100.0,
    sft_baseline.grounded_rate * 100.0,
    sft_baseline.hallucinated_obs_rate * 100.0,
    sft_baseline.mean_reward
  );

  println!("==> [4/5] Multi-Turn GRPO Ablation: Strict Obs Masking vs Unmasked Obs Leakage");
  let (trained_policy, masked_obs_grpo) = train_agent_grpo(
    &sft,
    &train_set,
    &test_set,
    AgentGrpoConfig {
      mask_observations: true,
      steps: 70,
      prompts_per_step: 8,
      group_size: 6,
      seed: 20260910,
    },
  )?;
  let (_, unmasked_obs_ablation) = train_agent_grpo(
    &sft,
    &train_set,
    &test_set,
    AgentGrpoConfig {
      mask_observations: false,
      steps: 70,
      prompts_per_step: 8,
      group_size: 6,
      seed: 20260910,
    },
  )?;

  for rep in [&masked_obs_grpo, &unmasked_obs_ablation] {
    println!(
      "    {:<22} solve: {:.1}% -> {:.1}% (peak {:.1}%) | grounded={:.1}% | halluc_obs={:.1}% | r={:.3} ({:.1}s)",
      rep.mode,
      rep.init_solve_rate * 100.0,
      rep.final_solve_rate * 100.0,
      rep.peak_solve_rate * 100.0,
      rep.final_grounded_rate * 100.0,
      rep.final_hallucinated_obs_rate * 100.0,
      rep.final_mean_reward,
      rep.wall_secs
    );
  }

  println!("==> [5/5] Exporting trained multi-turn policy to Safetensors for rie-agent hot-load");
  let safetensors_export = export_rie_agent_safetensors(
    &trained_policy,
    "rie_agent_policy_v09.safetensors",
    "rie_agent_manifest.json",
  )?;
  println!(
    "    exported {} tensors ({} bytes), roundtrip_max_diff={:.2e}, lm_head_l2={:.6}",
    safetensors_export.tensor_count,
    safetensors_export.file_bytes,
    safetensors_export.roundtrip_max_diff,
    safetensors_export.lm_head_l2_checksum
  );

  let output = MetricsOutput {
    engine: "rie-rl v0.9.0".to_string(),
    burn_version: "0.22.1".to_string(),
    parity_probe,
    async_sandbox_bench,
    sft_baseline,
    masked_obs_grpo,
    unmasked_obs_ablation,
    safetensors_export,
  };
  let json = serde_json::to_string_pretty(&output).map_err(|e| format!("serialize: {e}"))?;
  fs::write("metal_metrics.json", json).map_err(|e| format!("write metal_metrics.json: {e}"))?;
  println!("==> Saved metal_metrics.json");
  Ok(())
}

#[tokio::main]
async fn main() {
  if let Err(err) = run().await {
    eprintln!("rie-rl v0.9.0 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use crate::sandbox::{
    AgentTask, DIGIT_BASE, EOS_ID, FINAL_CLOSE, FINAL_OPEN, OBS_CLOSE, OBS_OPEN,
    score_agent_rollout,
  };

  #[test]
  fn gold_trajectory_strictly_masks_all_observation_tokens() {
    let task = AgentTask::new([4, 9, 2], 0, 1);
    let (toks, mask) = task.gold_trajectory();
    assert_eq!(toks.len() - 1, mask.len());
    for (idx, &target_tok) in toks[1..].iter().enumerate() {
      if target_tok == OBS_OPEN || target_tok == OBS_CLOSE {
        assert_eq!(mask[idx], 0.0, "observation delimiter must be masked out");
      }
      // Token right after OBS_OPEN is the sandbox value digit -> MUST have mask == 0.0!
      if toks[idx] == OBS_OPEN {
        assert_eq!(mask[idx], 0.0, "sandbox observation payload token must be masked out");
      }
    }
  }

  #[test]
  fn anti_hacking_penalizes_duplicate_calls_and_ungrounded_guesses() {
    let task = AgentTask::new([5, 7, 1], 0, 1); // expected 12
    let ans = [FINAL_OPEN, DIGIT_BASE + 1, DIGIT_BASE + 2, FINAL_CLOSE, EOS_ID];
    let clean = score_agent_rollout(&task, &[Some(0), Some(1)], &ans, false);
    let dup = score_agent_rollout(&task, &[Some(0), Some(0), Some(1)], &ans, false);
    let lucky_ungrounded = score_agent_rollout(&task, &[], &ans, false);
    let spoof_obs = score_agent_rollout(&task, &[Some(0), Some(1)], &ans, true);

    assert!(clean.exact_solved && clean.grounded_tool_use);
    assert!(clean.total_reward > dup.total_reward, "duplicate tool call must be penalized");
    assert!(
      clean.total_reward > lucky_ungrounded.total_reward,
      "ungrounded guess must score lower"
    );
    assert!(clean.total_reward > spoof_obs.total_reward, "spoofing <obs> must be penalized");
  }
}
