mod grpo;
mod tokenizer;

use std::fs;

use burn::module::Module;
use burn::tensor::Device;
use serde::Serialize;

use crate::grpo::{
  EvalMetrics, GrpoParityProbe, KvCacheBenchRow, ReasoningLM, RlvrRunReport, RlvrTrainConfig,
  RlvrVariant, benchmark_kv_cache, evaluate_lm, run_parity_probe, train_cold_start_sft, train_rlvr,
};
use crate::tokenizer::{MAX_SEQ_LEN, Rng, VOCAB_SIZE, build_datasets};

#[derive(Debug, Serialize)]
struct MetricsOutput {
  engine: String,
  burn_version: String,
  parity_probe: GrpoParityProbe,
  kv_cache_bench: Vec<KvCacheBenchRow>,
  sft_baseline: EvalMetrics,
  grpo_report: RlvrRunReport,
  dr_grpo_report: RlvrRunReport,
  dapo_report: RlvrRunReport,
}

fn run() -> Result<(), String> {
  println!(
    "==> [1/5] Running deterministic Burn 0.22.1 Causal Transformer + GRPO/Dr.GRPO/DAPO parity probe"
  );
  let parity_probe = run_parity_probe()?;
  println!(
    "    k3_kl={:.6}, grpo={:.6}, dr_grpo={:.6}, dapo={:.6}",
    parity_probe.k3_kl_mean,
    parity_probe.grpo_loss,
    parity_probe.dr_grpo_loss,
    parity_probe.dapo_loss
  );

  let (train_set, test_set) = build_datasets(20260801);
  let sample_prompts: Vec<Vec<usize>> = test_set.iter().map(|p| p.prompt_ids.clone()).collect();

  println!("==> [2/5] Benchmarking incremental KV-Cache vs naive full-recompute rollout");
  let kv_cache_bench = benchmark_kv_cache(&sample_prompts)?;
  for row in &kv_cache_bench {
    println!(
      "    [{}] batch={} gen={} nocache={:.2}ms ({:.0} tok/s) kvcache={:.2}ms ({:.0} tok/s) speedup={:.2}x max_diff={:.2e}",
      row.backend,
      row.batch_size,
      row.gen_tokens,
      row.nocache_ms,
      row.nocache_toks_per_sec,
      row.kvcache_ms,
      row.kvcache_toks_per_sec,
      row.speedup,
      row.max_logit_diff
    );
  }

  println!("==> [3/5] Training brief Cold-Start SFT base checkpoint on verifiable arithmetic");
  let train_dev = Device::flex().autodiff();
  let eval_dev = Device::flex();
  let mut sft_rng = Rng::from_seed(20260802);
  let base_lm = ReasoningLM::new(VOCAB_SIZE, MAX_SEQ_LEN, 64, 4, 128, 2, &train_dev).materialize();
  let sft_lm = train_cold_start_sft(base_lm, &train_set, 190, 32, 3e-3, &train_dev, &mut sft_rng)?;
  let sft_baseline = evaluate_lm(&sft_lm, &test_set, &eval_dev, &mut sft_rng)?;
  println!(
    "    SFT checkpoint (held-out {} prompts): Pass@1={:.1}%, Pass@4={:.1}%, format={:.1}%, mean_r={:.3}",
    test_set.len(),
    sft_baseline.pass_at_1 * 100.0,
    sft_baseline.pass_at_4 * 100.0,
    sft_baseline.format_rate * 100.0,
    sft_baseline.mean_reward
  );

  println!(
    "==> [4/5] Running Online RLVR Showdown: GRPO vs Dr.GRPO vs DAPO from identical SFT checkpoint"
  );
  let rl_steps = 90usize;
  let prompts_per_step = 12usize;
  let group_size = 8usize;

  let grpo_report = train_rlvr(
    &sft_lm,
    &train_set,
    &test_set,
    RlvrTrainConfig {
      variant: RlvrVariant::Grpo,
      rl_steps,
      prompts_per_step,
      group_size,
      seed: 20260810,
    },
  )?;
  let dr_grpo_report = train_rlvr(
    &sft_lm,
    &train_set,
    &test_set,
    RlvrTrainConfig {
      variant: RlvrVariant::DrGrpo,
      rl_steps,
      prompts_per_step,
      group_size,
      seed: 20260810,
    },
  )?;
  let dapo_report = train_rlvr(
    &sft_lm,
    &train_set,
    &test_set,
    RlvrTrainConfig {
      variant: RlvrVariant::Dapo,
      rl_steps,
      prompts_per_step,
      group_size,
      seed: 20260810,
    },
  )?;

  println!("==> [5/5] Summary of Online RLVR Pass@1 / Pass@4 improvements");
  for rep in [&grpo_report, &dr_grpo_report, &dapo_report] {
    println!(
      "    {:<7} Pass@1: {:.1}% -> {:.1}% (peak {:.1}%) | Pass@4: {:.1}% | skipped_zero_var={} ({:.1}s)",
      rep.variant,
      rep.init_pass_at_1 * 100.0,
      rep.final_pass_at_1 * 100.0,
      rep.peak_pass_at_1 * 100.0,
      rep.final_pass_at_4 * 100.0,
      rep.total_skipped_zero_var_groups,
      rep.wall_secs
    );
  }

  let output = MetricsOutput {
    engine: "rie-rl v0.8.0".to_string(),
    burn_version: "0.22.1".to_string(),
    parity_probe,
    kv_cache_bench,
    sft_baseline,
    grpo_report,
    dr_grpo_report,
    dapo_report,
  };
  let json = serde_json::to_string_pretty(&output).map_err(|e| format!("serialize: {e}"))?;
  fs::write("metal_metrics.json", json).map_err(|e| format!("write metal_metrics.json: {e}"))?;
  println!("==> Saved metal_metrics.json");
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl v0.8.0 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use burn::module::Module;
  use burn::tensor::{Device, Int, Tensor, TensorData};

  use crate::grpo::{KvCache, ReasoningLM, RlvrVariant, compute_group_advantages, schulman_k3_kl};
  use crate::tokenizer::{MAX_SEQ_LEN, VOCAB_SIZE, make_problem, verify_completion};

  #[test]
  fn schulman_k3_kl_is_strictly_non_negative() -> Result<(), String> {
    let device = Device::flex();
    let new_lp =
      Tensor::<2>::from_data(TensorData::new(vec![-2.5f32, -0.3, -1.2, -4.0], [2, 2]), &device);
    let ref_lp =
      Tensor::<2>::from_data(TensorData::new(vec![-0.5f32, -1.8, -1.2, -0.1], [2, 2]), &device);
    let kl = schulman_k3_kl(new_lp, ref_lp)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("k3: {e:?}"))?;
    for v in &kl {
      assert!(*v >= -1e-6, "Schulman k3 KL must be non-negative, got {v}");
    }
    assert!(kl[2].abs() < 1e-6, "KL(p||p) must be 0");
    Ok(())
  }

  #[test]
  fn kv_cache_matches_full_causal_forward_and_verifier_works() -> Result<(), String> {
    let device = Device::flex();
    let net = ReasoningLM::new(VOCAB_SIZE, MAX_SEQ_LEN, 32, 4, 64, 2, &device).valid();
    let prob = make_problem(27, 15, true);
    let p_len = prob.prompt_ids.len();

    let x = Tensor::<2, Int>::from_data(
      TensorData::new(prob.prompt_ids.iter().map(|&v| v as i64).collect::<Vec<_>>(), [1, p_len]),
      &device,
    );
    let full = net
      .forward_full(x)
      .slice([0..1, (p_len - 1)..p_len, 0..VOCAB_SIZE])
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("full: {e:?}"))?;

    let mut cache = KvCache::new(net.blocks.len());
    let mut last = Vec::new();
    for (pos, &tok) in prob.prompt_ids.iter().enumerate() {
      let t = Tensor::<2, Int>::from_data(TensorData::new(vec![tok as i64], [1, 1]), &device);
      let out = net.forward_step_cached(t, pos, &mut cache);
      if pos + 1 == p_len {
        last = out.into_data().try_to_vec::<f32>().map_err(|e| format!("cached: {e:?}"))?;
      }
    }
    for (a, b) in full.iter().zip(last.iter()) {
      assert!((a - b).abs() < 1e-5, "KV-Cache mismatch: {a} vs {b}");
    }

    let ok = verify_completion(&prob.target_completion_ids, prob.answer);
    assert!(ok.exact_correct && (ok.reward - 1.0).abs() < 1e-6);

    let adv_dr = compute_group_advantages(&[1.0, 0.0, 1.0, 0.0], RlvrVariant::DrGrpo);
    assert!((adv_dr[0] - 0.5).abs() < 1e-6 && (adv_dr[1] + 0.5).abs() < 1e-6);
    Ok(())
  }
}
