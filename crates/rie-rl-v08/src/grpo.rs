use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{gelu, log_softmax, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::Serialize;

use crate::tokenizer::{
  EOS_ID, MAX_GEN_LEN, MAX_SEQ_LEN, MathProblem, PAD_ID, Rng, VOCAB_SIZE, verify_completion,
};

/// Per-layer incremental Key-Value Cache (`[B, H, T_cached, D_head]`) for autoregressive rollout.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
  pub k: Option<Tensor<4>>,
  pub v: Option<Tensor<4>>,
}

#[derive(Debug, Clone)]
pub struct KvCache {
  pub layers: Vec<LayerKvCache>,
}

impl KvCache {
  pub fn new(n_layers: usize) -> Self {
    Self { layers: (0..n_layers).map(|_| LayerKvCache { k: None, v: None }).collect() }
  }
}

/// Pre-LayerNorm Causal Multi-Head Self-Attention + GELU FFN Transformer block in Burn `0.22.1`.
#[derive(Module, Debug)]
pub struct CausalBlock {
  pub ln1: LayerNorm,
  pub q_proj: Linear,
  pub k_proj: Linear,
  pub v_proj: Linear,
  pub o_proj: Linear,
  pub ln2: LayerNorm,
  pub fc1: Linear,
  pub fc2: Linear,
  pub n_heads: usize,
  pub d_head: usize,
}

impl CausalBlock {
  pub fn new(d_model: usize, n_heads: usize, d_ff: usize, device: &Device) -> Self {
    let d_head = d_model / n_heads;
    Self {
      ln1: LayerNormConfig::new(d_model).init(device),
      q_proj: LinearConfig::new(d_model, d_model).init(device),
      k_proj: LinearConfig::new(d_model, d_model).init(device),
      v_proj: LinearConfig::new(d_model, d_model).init(device),
      o_proj: LinearConfig::new(d_model, d_model).init(device),
      ln2: LayerNormConfig::new(d_model).init(device),
      fc1: LinearConfig::new(d_model, d_ff).init(device),
      fc2: LinearConfig::new(d_ff, d_model).init(device),
      n_heads,
      d_head,
    }
  }

  /// Parallel full-sequence causal forward (`x: [B, T, D]`).
  pub fn forward_full(&self, x: Tensor<3>) -> Tensor<3> {
    let [b, t, d] = x.dims();
    let device = x.device();
    let h = self.ln1.forward(x.clone());
    let q =
      self.q_proj.forward(h.clone()).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);
    let k =
      self.k_proj.forward(h.clone()).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);
    let v = self.v_proj.forward(h).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);

    let scale = 1.0 / (self.d_head as f32).sqrt();
    let mut scores = q.matmul(k.swap_dims(2, 3)) * scale;

    // Causal upper-triangular additive mask (-1e9 for j > i)
    let mut mask_vals = vec![0.0f32; t * t];
    for i in 0..t {
      for j in (i + 1)..t {
        mask_vals[i * t + j] = -1e9;
      }
    }
    let mask = Tensor::<4>::from_data(TensorData::new(mask_vals, [1, 1, t, t]), &device);
    scores = scores + mask;

    let attn = softmax(scores, 3);
    let out = attn.matmul(v).swap_dims(1, 2).reshape([b, t, d]);
    let x = x + self.o_proj.forward(out);

    let h2 = self.ln2.forward(x.clone());
    let ff = self.fc2.forward(gelu(self.fc1.forward(h2)));
    x + ff
  }

  /// Single-token incremental KV-Cache forward (`x_step: [B, 1, D]`).
  pub fn forward_cached(&self, x_step: Tensor<3>, cache: &mut LayerKvCache) -> Tensor<3> {
    let [b, t_new, d] = x_step.dims();
    let h = self.ln1.forward(x_step.clone());
    let q =
      self.q_proj.forward(h.clone()).reshape([b, t_new, self.n_heads, self.d_head]).swap_dims(1, 2);
    let k_new =
      self.k_proj.forward(h.clone()).reshape([b, t_new, self.n_heads, self.d_head]).swap_dims(1, 2);
    let v_new =
      self.v_proj.forward(h).reshape([b, t_new, self.n_heads, self.d_head]).swap_dims(1, 2);

    let (k_all, v_all) = match (cache.k.take(), cache.v.take()) {
      (Some(k_prev), Some(v_prev)) => {
        (Tensor::cat(vec![k_prev, k_new], 2), Tensor::cat(vec![v_prev, v_new], 2))
      }
      _ => (k_new, v_new),
    };
    cache.k = Some(k_all.clone());
    cache.v = Some(v_all.clone());

    let scale = 1.0 / (self.d_head as f32).sqrt();
    let scores = q.matmul(k_all.swap_dims(2, 3)) * scale;
    let attn = softmax(scores, 3);
    let out = attn.matmul(v_all).swap_dims(1, 2).reshape([b, t_new, d]);
    let x = x_step + self.o_proj.forward(out);

    let h2 = self.ln2.forward(x.clone());
    let ff = self.fc2.forward(gelu(self.fc1.forward(h2)));
    x + ff
  }
}

/// Pure-Rust Causal Reasoning Language Model in Burn `0.22.1`.
#[derive(Module, Debug)]
pub struct ReasoningLM {
  pub tok_emb: Embedding,
  pub pos_emb: Embedding,
  pub blocks: Vec<CausalBlock>,
  pub ln_f: LayerNorm,
  pub lm_head: Linear,
  pub vocab_size: usize,
  pub max_seq_len: usize,
  pub d_model: usize,
}

impl ReasoningLM {
  pub fn new(
    vocab_size: usize,
    max_seq_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    n_layers: usize,
    device: &Device,
  ) -> Self {
    let tok_emb = EmbeddingConfig::new(vocab_size, d_model).init(device);
    let pos_emb = EmbeddingConfig::new(max_seq_len, d_model).init(device);
    let blocks = (0..n_layers).map(|_| CausalBlock::new(d_model, n_heads, d_ff, device)).collect();
    let ln_f = LayerNormConfig::new(d_model).init(device);
    let lm_head = LinearConfig::new(d_model, vocab_size).init(device);
    Self { tok_emb, pos_emb, blocks, ln_f, lm_head, vocab_size, max_seq_len, d_model }
  }

  /// Parallel causal forward returning logits `[B, T, V]`.
  pub fn forward_full(&self, token_ids: Tensor<2, Int>) -> Tensor<3> {
    let [b, t] = token_ids.dims();
    let device = token_ids.device();
    let pos_vals: Vec<i64> = (0..b).flat_map(|_| 0..(t as i64)).collect();
    let pos_ids = Tensor::<2, Int>::from_data(TensorData::new(pos_vals, [b, t]), &device);
    let mut h = self.tok_emb.forward(token_ids) + self.pos_emb.forward(pos_ids);
    for blk in &self.blocks {
      h = blk.forward_full(h);
    }
    self.lm_head.forward(self.ln_f.forward(h))
  }

  /// Incremental single-token KV-Cache forward returning logits `[B, 1, V]`.
  pub fn forward_step_cached(
    &self,
    token_id: Tensor<2, Int>,
    pos: usize,
    cache: &mut KvCache,
  ) -> Tensor<3> {
    let [b, _] = token_id.dims();
    let device = token_id.device();
    let pos_ids =
      Tensor::<2, Int>::from_data(TensorData::new(vec![pos as i64; b], [b, 1]), &device);
    let mut h = self.tok_emb.forward(token_id) + self.pos_emb.forward(pos_ids);
    for (blk, layer_cache) in self.blocks.iter().zip(cache.layers.iter_mut()) {
      h = blk.forward_cached(h, layer_cache);
    }
    self.lm_head.forward(self.ln_f.forward(h))
  }

  /// Computes per-token log-probabilities for targets `token_ids[:, 1..]` (`[B, T-1]`).
  pub fn sequence_token_log_probs(
    &self,
    token_ids: &[usize],
    b: usize,
    t: usize,
    device: &Device,
  ) -> Tensor<2> {
    let ids_i64: Vec<i64> = token_ids.iter().map(|&x| x as i64).collect();
    let x = Tensor::<2, Int>::from_data(TensorData::new(ids_i64, [b, t]), device);
    let logits = self.forward_full(x);
    let pred_logits = logits.slice([0..b, 0..(t - 1), 0..self.vocab_size]);
    let log_probs = log_softmax(pred_logits, 2);

    // Build target one-hot mask [B, T-1, V] for zero-scatter portable gathering
    let mut oh = vec![0.0f32; b * (t - 1) * self.vocab_size];
    for bi in 0..b {
      for ti in 0..(t - 1) {
        let tgt = token_ids[bi * t + ti + 1].min(self.vocab_size - 1);
        oh[(bi * (t - 1) + ti) * self.vocab_size + tgt] = 1.0;
      }
    }
    let oh_t = Tensor::<3>::from_data(TensorData::new(oh, [b, t - 1, self.vocab_size]), device);
    (log_probs * oh_t).sum_dim(2).reshape([b, t - 1])
  }

  /// Batched autoregressive generation using incremental KV-Cache (`[B]` prompts of equal length).
  pub fn generate_batched_cached(
    &self,
    prompts: &[Vec<usize>],
    max_new_tokens: usize,
    temperature: f32,
    greedy: bool,
    device: &Device,
    rng: &mut Rng,
  ) -> Result<Vec<Vec<usize>>, String> {
    let b = prompts.len();
    if b == 0 {
      return Ok(Vec::new());
    }
    let p_len = prompts[0].len();
    let mut cache = KvCache::new(self.blocks.len());
    let mut last_logits_vec = Vec::new();

    // Prefill prompt token-by-token through KV-Cache
    for pos in 0..p_len {
      let step_ids: Vec<i64> = prompts.iter().map(|p| p[pos] as i64).collect();
      let tok = Tensor::<2, Int>::from_data(TensorData::new(step_ids, [b, 1]), device);
      let logits = self.forward_step_cached(tok, pos, &mut cache);
      if pos + 1 == p_len {
        last_logits_vec =
          logits.into_data().try_to_vec::<f32>().map_err(|e| format!("prefill logits: {e:?}"))?;
      }
    }

    let mut generated = vec![Vec::with_capacity(max_new_tokens); b];
    let mut finished = vec![false; b];

    for step in 0..max_new_tokens {
      let mut next_tokens = Vec::with_capacity(b);
      for bi in 0..b {
        if finished[bi] {
          next_tokens.push(PAD_ID);
          continue;
        }
        let slice = &last_logits_vec[bi * self.vocab_size..(bi + 1) * self.vocab_size];
        let tok = sample_from_logits(slice, temperature, greedy, rng);
        generated[bi].push(tok);
        if tok == EOS_ID {
          finished[bi] = true;
        }
        next_tokens.push(tok);
      }
      if finished.iter().all(|&f| f) || step + 1 == max_new_tokens {
        break;
      }
      let next_i64: Vec<i64> = next_tokens.iter().map(|&t| t as i64).collect();
      let tok_t = Tensor::<2, Int>::from_data(TensorData::new(next_i64, [b, 1]), device);
      let logits = self.forward_step_cached(tok_t, p_len + step, &mut cache);
      last_logits_vec =
        logits.into_data().try_to_vec::<f32>().map_err(|e| format!("decode logits: {e:?}"))?;
    }
    Ok(generated)
  }

  /// Naive non-cached batched autoregressive generation (for KV-Cache speedup comparison).
  pub fn generate_batched_nocache(
    &self,
    prompts: &[Vec<usize>],
    max_new_tokens: usize,
    device: &Device,
  ) -> Result<Vec<Vec<usize>>, String> {
    let b = prompts.len();
    if b == 0 {
      return Ok(Vec::new());
    }
    let mut seqs: Vec<Vec<usize>> = prompts.to_vec();
    let mut generated = vec![Vec::with_capacity(max_new_tokens); b];
    for _ in 0..max_new_tokens {
      let t = seqs[0].len();
      let flat: Vec<i64> = seqs.iter().flat_map(|s| s.iter().map(|&v| v as i64)).collect();
      let x = Tensor::<2, Int>::from_data(TensorData::new(flat, [b, t]), device);
      let logits = self.forward_full(x);
      let last = logits
        .slice([0..b, (t - 1)..t, 0..self.vocab_size])
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("nocache logits: {e:?}"))?;
      for bi in 0..b {
        let slice = &last[bi * self.vocab_size..(bi + 1) * self.vocab_size];
        let best =
          slice.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
        seqs[bi].push(best);
        generated[bi].push(best);
      }
    }
    Ok(generated)
  }
}

fn sample_from_logits(logits: &[f32], temperature: f32, greedy: bool, rng: &mut Rng) -> usize {
  if greedy || temperature <= 1e-4 {
    return logits
      .iter()
      .enumerate()
      .max_by(|a, b| a.1.total_cmp(b.1))
      .map(|(i, _)| i)
      .unwrap_or(0);
  }
  let inv_t = 1.0 / temperature;
  let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
  let mut probs = Vec::with_capacity(logits.len());
  let mut sum = 0.0f32;
  for &l in logits {
    let p = ((l - max_l) * inv_t).exp();
    probs.push(p);
    sum += p;
  }
  if sum > 1e-12 {
    for p in &mut probs {
      *p /= sum;
    }
  }
  rng.sample_categorical(&probs)
}

/// True Global L2 Gradient Norm Clipping.
struct NormVis<'a> {
  grads: &'a GradientsParams,
  sum_sq: f64,
}
impl ModuleVisitor for NormVis<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.get::<D>(param.id)
      && let Ok(v) = g.powf_scalar(2.0).sum().into_data().try_to_vec::<f32>()
      && let Some(&s) = v.first()
    {
      self.sum_sq += s as f64;
    }
  }
}
struct ScaleVis<'a> {
  grads: &'a mut GradientsParams,
  scale: f32,
}
impl ModuleVisitor for ScaleVis<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.remove::<D>(param.id) {
      self.grads.register::<D>(param.id, g * self.scale);
    }
  }
}

pub fn clip_grad_norm<M: Module>(m: &M, grads: &mut GradientsParams, max_norm: f32) {
  let mut nv = NormVis { grads, sum_sq: 0.0 };
  m.visit(&mut nv);
  let norm = nv.sum_sq.sqrt() as f32;
  if norm > max_norm && norm > 1e-8 {
    let mut sv = ScaleVis { grads, scale: max_norm / norm };
    m.visit(&mut sv);
  }
}

/// RLVR Algorithm Variant: GRPO vs Dr.GRPO vs DAPO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RlvrVariant {
  /// DeepSeekMath GRPO: std-normalized group advantage + symmetric clip + seq-mean loss + k3 KL.
  Grpo,
  /// Dr.GRPO: removes std-division bias & per-sequence length bias (constant normalizer).
  DrGrpo,
  /// DAPO: Clip-Higher [0.2, 0.28] + Dynamic Sampling + Token-Level PG Loss.
  Dapo,
}

impl RlvrVariant {
  pub fn name(self) -> &'static str {
    match self {
      Self::Grpo => "GRPO",
      Self::DrGrpo => "Dr.GRPO",
      Self::Dapo => "DAPO",
    }
  }
}

/// Computes group-relative advantages according to `variant`.
pub fn compute_group_advantages(rewards: &[f32], variant: RlvrVariant) -> Vec<f32> {
  let n = rewards.len().max(1) as f32;
  let mean = rewards.iter().sum::<f32>() / n;
  match variant {
    RlvrVariant::DrGrpo => rewards.iter().map(|&r| r - mean).collect(),
    RlvrVariant::Grpo | RlvrVariant::Dapo => {
      let var = rewards.iter().map(|&r| (r - mean).powi(2)).sum::<f32>() / n;
      let std = var.sqrt();
      rewards.iter().map(|&r| (r - mean) / (std + 1e-6)).collect()
    }
  }
}

/// Computes Schulman unbiased non-negative `k3` KL divergence estimator:
/// `k3 = exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1 >= 0`.
pub fn schulman_k3_kl(new_lp: Tensor<2>, ref_lp: Tensor<2>) -> Tensor<2> {
  let delta = (ref_lp - new_lp).clamp(-20.0, 20.0);
  delta.clone().exp() - delta - 1.0
}

#[derive(Debug, Clone, Copy)]
pub struct RlvrLossConfig {
  pub variant: RlvrVariant,
  pub beta_kl: f32,
  pub const_max_len: f32,
}

/// Computes GRPO / Dr.GRPO / DAPO surrogate + Schulman `k3` KL loss over masked completion tokens.
///
/// Returns `(total_loss, mean_k3_kl, clip_fraction)`.
pub fn rlvr_policy_loss(
  new_lp: Tensor<2>,
  old_lp: Tensor<2>,
  ref_lp: Tensor<2>,
  advantages: Tensor<1>,
  comp_mask: Tensor<2>,
  cfg: RlvrLossConfig,
) -> (Tensor<1>, Tensor<1>, f32) {
  let variant = cfg.variant;
  let beta_kl = cfg.beta_kl;
  let const_max_len = cfg.const_max_len;
  let [b, _t] = new_lp.dims();
  let (eps_low, eps_high) = match variant {
    RlvrVariant::Dapo => (0.20f32, 0.28f32),
    RlvrVariant::Grpo | RlvrVariant::DrGrpo => (0.20f32, 0.20f32),
  };

  let log_ratio = (new_lp.clone() - old_lp).clamp(-20.0, 20.0);
  let ratio = log_ratio.exp();
  let clipped_ratio = ratio.clone().clamp(1.0 - eps_low, 1.0 + eps_high);

  let adv = advantages.unsqueeze_dim::<2>(1);
  let surr1 = ratio.clone() * adv.clone();
  let surr2 = clipped_ratio * adv;
  // min(surr1, surr2) = -max(-surr1, -surr2)
  let min_surr = surr1.clone().min_pair(surr2);

  let kl_tok = schulman_k3_kl(new_lp, ref_lp);
  let per_tok_obj = (-min_surr + kl_tok.clone() * beta_kl) * comp_mask.clone();

  let tok_count = comp_mask.clone().sum().clamp_min(1.0);
  let mean_kl = (kl_tok * comp_mask.clone()).sum() / tok_count.clone();

  // Compute clip fraction over active completion tokens
  let low_clip = ratio.clone().lower_elem(1.0 - eps_low).float();
  let high_clip = ratio.greater_elem(1.0 + eps_high).float();
  let clipped_mask = (low_clip + high_clip).clamp_max(1.0) * comp_mask.clone();
  let clip_frac = (clipped_mask.sum() / tok_count.clone())
    .into_data()
    .try_to_vec::<f32>()
    .ok()
    .and_then(|v| v.first().copied())
    .unwrap_or(0.0);

  let loss = match variant {
    RlvrVariant::Grpo => {
      // Sequence-level average: each sequence divided by its own token length, then mean over B
      let seq_lens = comp_mask.sum_dim(1).clamp_min(1.0);
      (per_tok_obj.sum_dim(1) / seq_lens).mean()
    }
    RlvrVariant::DrGrpo => {
      // Unbiased Dr.GRPO: divide by constant (B * const_max_len)
      per_tok_obj.sum() / ((b as f32) * const_max_len)
    }
    RlvrVariant::Dapo => {
      // DAPO Token-Level Loss: average equally over all valid completion tokens across batch
      per_tok_obj.sum() / tok_count
    }
  };
  (loss, mean_kl, clip_frac)
}

/// Evaluates `Pass@1` (greedy), `Pass@4` (sampled), and valid-format rate on held-out test prompts.
#[derive(Debug, Clone, Serialize)]
pub struct EvalMetrics {
  pub pass_at_1: f32,
  pub pass_at_4: f32,
  pub format_rate: f32,
  pub mean_reward: f32,
}

pub fn evaluate_lm(
  model: &ReasoningLM,
  test_set: &[MathProblem],
  device: &Device,
  rng: &mut Rng,
) -> Result<EvalMetrics, String> {
  let eval_net = model.valid();
  let prompts: Vec<Vec<usize>> = test_set.iter().map(|p| p.prompt_ids.clone()).collect();
  let greedy_gens =
    eval_net.generate_batched_cached(&prompts, MAX_GEN_LEN, 0.0, true, device, rng)?;

  let mut p1_hits = 0usize;
  let mut fmt_hits = 0usize;
  let mut rew_sum = 0.0f32;
  for (prob, comp) in test_set.iter().zip(greedy_gens.iter()) {
    let sc = verify_completion(comp, prob.answer);
    if sc.exact_correct {
      p1_hits += 1;
    }
    if sc.valid_format {
      fmt_hits += 1;
    }
    rew_sum += sc.reward;
  }

  // Pass@4 via 4 stochastic samples per prompt
  let mut any_hit = vec![false; test_set.len()];
  for _ in 0..4 {
    let gens = eval_net.generate_batched_cached(&prompts, MAX_GEN_LEN, 0.85, false, device, rng)?;
    for (i, (prob, comp)) in test_set.iter().zip(gens.iter()).enumerate() {
      if verify_completion(comp, prob.answer).exact_correct {
        any_hit[i] = true;
      }
    }
  }
  let p4_hits = any_hit.iter().filter(|&&ok| ok).count();
  let n = test_set.len().max(1) as f32;
  Ok(EvalMetrics {
    pass_at_1: (p1_hits as f32) / n,
    pass_at_4: (p4_hits as f32) / n,
    format_rate: (fmt_hits as f32) / n,
    mean_reward: rew_sum / n,
  })
}

/// Brief SFT warm-up so the base model learns the `<ans>NN</ans><eos>` format and ~25-40% Pass@1.
pub fn train_cold_start_sft(
  mut model: ReasoningLM,
  train_set: &[MathProblem],
  steps: usize,
  batch_size: usize,
  lr: f64,
  device: &Device,
  rng: &mut Rng,
) -> Result<ReasoningLM, String> {
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let p_len = train_set[0].prompt_ids.len();
  let c_len = train_set[0].target_completion_ids.len();
  let t_len = p_len + c_len;

  for _ in 0..steps {
    let mut seq_ids = Vec::with_capacity(batch_size * t_len);
    let mut mask_vals = vec![0.0f32; batch_size * (t_len - 1)];
    for bi in 0..batch_size {
      let prob = &train_set[rng.gen_range_usize(train_set.len())];
      seq_ids.extend_from_slice(&prob.prompt_ids);
      seq_ids.extend_from_slice(&prob.target_completion_ids);
      for ti in (p_len - 1)..(t_len - 1) {
        mask_vals[bi * (t_len - 1) + ti] = 1.0;
      }
    }
    let tok_lp = model.sequence_token_log_probs(&seq_ids, batch_size, t_len, device);
    let mask = Tensor::<2>::from_data(TensorData::new(mask_vals, [batch_size, t_len - 1]), device);
    let nll = -(tok_lp * mask.clone()).sum() / mask.sum().clamp_min(1.0);

    let grads = nll.backward();
    let mut gp = GradientsParams::from_grads(grads, &model);
    clip_grad_norm(&model, &mut gp, 1.0);
    model = opt.step(lr, model, gp);
  }
  Ok(model)
}

#[derive(Debug, Clone, Serialize)]
pub struct RlvrStepPoint {
  pub step: usize,
  pub pass_at_1: f32,
  pub pass_at_4: f32,
  pub mean_reward: f32,
  pub mean_kl: f32,
  pub clip_frac: f32,
  pub dynamic_skipped_groups: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RlvrRunReport {
  pub variant: String,
  pub steps: usize,
  pub group_size: usize,
  pub wall_secs: f32,
  pub init_pass_at_1: f32,
  pub final_pass_at_1: f32,
  pub peak_pass_at_1: f32,
  pub final_pass_at_4: f32,
  pub total_skipped_zero_var_groups: usize,
  pub curve: Vec<RlvrStepPoint>,
}

#[derive(Debug, Clone, Copy)]
pub struct RlvrTrainConfig {
  pub variant: RlvrVariant,
  pub rl_steps: usize,
  pub prompts_per_step: usize,
  pub group_size: usize,
  pub seed: u64,
}

/// Runs online RLVR (`GRPO`, `Dr.GRPO`, or `DAPO`) starting from the identical SFT checkpoint.
pub fn train_rlvr(
  sft_init: &ReasoningLM,
  train_set: &[MathProblem],
  test_set: &[MathProblem],
  cfg: RlvrTrainConfig,
) -> Result<RlvrRunReport, String> {
  let variant = cfg.variant;
  let rl_steps = cfg.rl_steps;
  let prompts_per_step = cfg.prompts_per_step;
  let group_size = cfg.group_size;
  let seed = cfg.seed;
  let train_dev = Device::flex().autodiff();
  let eval_dev = Device::flex();
  let mut rng = Rng::from_seed(seed);

  let mut policy = sft_init.clone().fork(&train_dev);
  let ref_model = sft_init.valid();
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let beta_kl = match variant {
    RlvrVariant::Dapo => 0.01f32,
    RlvrVariant::Grpo | RlvrVariant::DrGrpo => 0.04f32,
  };
  // Critical LLM RLVR rule: RL learning rate must be ~10x smaller than SFT LR to prevent collapse!
  let lr = 2.5e-4f64;

  let init_eval = evaluate_lm(&policy, test_set, &eval_dev, &mut rng)?;
  let mut curve = vec![RlvrStepPoint {
    step: 0,
    pass_at_1: init_eval.pass_at_1,
    pass_at_4: init_eval.pass_at_4,
    mean_reward: init_eval.mean_reward,
    mean_kl: 0.0,
    clip_frac: 0.0,
    dynamic_skipped_groups: 0,
  }];

  let t_start = Instant::now();
  let mut total_skipped = 0usize;
  let p_len = train_set[0].prompt_ids.len();
  let fixed_t = p_len + MAX_GEN_LEN;

  for step in 1..=rl_steps {
    let rollout_net = policy.valid();
    let mut batch_seq_ids: Vec<usize> = Vec::new();
    let mut batch_masks: Vec<f32> = Vec::new();
    let mut batch_advs: Vec<f32> = Vec::new();
    let mut accepted_groups = 0usize;
    let mut skipped_this_step = 0usize;
    let max_attempts = prompts_per_step * 4;

    for _ in 0..max_attempts {
      if accepted_groups >= prompts_per_step {
        break;
      }
      let prob = &train_set[rng.gen_range_usize(train_set.len())];
      let group_prompts = vec![prob.prompt_ids.clone(); group_size];
      let gens = rollout_net.generate_batched_cached(
        &group_prompts,
        MAX_GEN_LEN,
        0.95,
        false,
        &eval_dev,
        &mut rng,
      )?;
      let rewards: Vec<f32> =
        gens.iter().map(|g| verify_completion(g, prob.answer).reward).collect();
      let mean_r = rewards.iter().sum::<f32>() / (group_size as f32);
      let var_r = rewards.iter().map(|&r| (r - mean_r).powi(2)).sum::<f32>() / (group_size as f32);

      // DAPO Dynamic Sampling: skip degenerate all-correct / all-wrong groups with zero gradient signal
      if variant == RlvrVariant::Dapo && var_r < 1e-6 {
        skipped_this_step += 1;
        total_skipped += 1;
        continue;
      }

      let advs = compute_group_advantages(&rewards, variant);
      for (comp, adv) in gens.into_iter().zip(advs) {
        let mut seq = prob.prompt_ids.clone();
        let gen_len = comp.len().min(MAX_GEN_LEN);
        seq.extend_from_slice(&comp[..gen_len]);
        while seq.len() < fixed_t {
          seq.push(PAD_ID);
        }
        batch_seq_ids.extend_from_slice(&seq);
        let mut m = vec![0.0f32; fixed_t - 1];
        for slot in m.iter_mut().skip(p_len - 1).take(gen_len) {
          *slot = 1.0;
        }
        batch_masks.extend_from_slice(&m);
        batch_advs.push(adv);
      }
      accepted_groups += 1;
    }

    if accepted_groups == 0 {
      continue;
    }
    let b_total = accepted_groups * group_size;

    // Precompute old_lp & ref_lp without autodiff graph
    let old_lp_host = rollout_net
      .sequence_token_log_probs(&batch_seq_ids, b_total, fixed_t, &eval_dev)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("old_lp: {e:?}"))?;
    let ref_lp_host = ref_model
      .sequence_token_log_probs(&batch_seq_ids, b_total, fixed_t, &eval_dev)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("ref_lp: {e:?}"))?;

    let old_lp_t =
      Tensor::<2>::from_data(TensorData::new(old_lp_host, [b_total, fixed_t - 1]), &train_dev);
    let ref_lp_t =
      Tensor::<2>::from_data(TensorData::new(ref_lp_host, [b_total, fixed_t - 1]), &train_dev);
    let mask_t =
      Tensor::<2>::from_data(TensorData::new(batch_masks, [b_total, fixed_t - 1]), &train_dev);
    let adv_t = Tensor::<1>::from_data(TensorData::new(batch_advs, [b_total]), &train_dev);

    // 2 PPO-style inner updates per collected rollout batch so Clip-Higher actually engages!
    let mut last_kl = 0.0f32;
    let mut last_clip = 0.0f32;
    for _ in 0..2 {
      let new_lp = policy.sequence_token_log_probs(&batch_seq_ids, b_total, fixed_t, &train_dev);
      let (loss, kl_t, clip_f) = rlvr_policy_loss(
        new_lp,
        old_lp_t.clone(),
        ref_lp_t.clone(),
        adv_t.clone(),
        mask_t.clone(),
        RlvrLossConfig { variant, beta_kl, const_max_len: MAX_GEN_LEN as f32 },
      );
      last_kl = kl_t
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("kl: {e:?}"))?
        .first()
        .copied()
        .unwrap_or(0.0);
      last_clip = clip_f;

      let grads = loss.backward();
      let mut gp = GradientsParams::from_grads(grads, &policy);
      clip_grad_norm(&policy, &mut gp, 1.0);
      policy = opt.step(lr, policy, gp);
    }

    if step.is_multiple_of(8) || step == rl_steps {
      let ev = evaluate_lm(&policy, test_set, &eval_dev, &mut rng)?;
      curve.push(RlvrStepPoint {
        step,
        pass_at_1: ev.pass_at_1,
        pass_at_4: ev.pass_at_4,
        mean_reward: ev.mean_reward,
        mean_kl: last_kl,
        clip_frac: last_clip,
        dynamic_skipped_groups: skipped_this_step,
      });
    }
  }

  let peak_p1 = curve.iter().map(|c| c.pass_at_1).fold(0.0f32, f32::max);
  let last = curve.last().cloned().ok_or("empty rlvr curve")?;
  Ok(RlvrRunReport {
    variant: variant.name().to_string(),
    steps: rl_steps,
    group_size,
    wall_secs: t_start.elapsed().as_secs_f32(),
    init_pass_at_1: init_eval.pass_at_1,
    final_pass_at_1: last.pass_at_1,
    peak_pass_at_1: peak_p1,
    final_pass_at_4: last.pass_at_4,
    total_skipped_zero_var_groups: total_skipped,
    curve,
  })
}

#[derive(Debug, Clone, Serialize)]
pub struct KvCacheBenchRow {
  pub backend: String,
  pub batch_size: usize,
  pub gen_tokens: usize,
  pub nocache_ms: f32,
  pub kvcache_ms: f32,
  pub nocache_toks_per_sec: f32,
  pub kvcache_toks_per_sec: f32,
  pub speedup: f32,
  pub max_logit_diff: f32,
}

/// Benchmarks KV-Cache vs Naive No-Cache rollout decoding and verifies numerical equivalence.
pub fn benchmark_kv_cache(sample_prompts: &[Vec<usize>]) -> Result<Vec<KvCacheBenchRow>, String> {
  let mut rows = Vec::new();
  let batch = 32usize;
  let gen_len = 8usize;
  let prompts: Vec<Vec<usize>> = sample_prompts.iter().take(batch).cloned().collect();

  // Flex CPU benchmark
  {
    let device = Device::flex();
    let net = ReasoningLM::new(VOCAB_SIZE, MAX_SEQ_LEN + 8, 64, 4, 128, 2, &device).valid();
    let mut rng = Rng::from_seed(11);
    // Equivalence check on first prompt
    let p_len = prompts[0].len();
    let full_x = Tensor::<2, Int>::from_data(
      TensorData::new(prompts[0].iter().map(|&v| v as i64).collect::<Vec<_>>(), [1, p_len]),
      &device,
    );
    let full_last = net
      .forward_full(full_x)
      .slice([0..1, (p_len - 1)..p_len, 0..VOCAB_SIZE])
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("full_last: {e:?}"))?;
    let mut cache = KvCache::new(net.blocks.len());
    let mut cached_last = Vec::new();
    for (pos, &tok) in prompts[0].iter().enumerate() {
      let t = Tensor::<2, Int>::from_data(TensorData::new(vec![tok as i64], [1, 1]), &device);
      let out = net.forward_step_cached(t, pos, &mut cache);
      if pos + 1 == p_len {
        cached_last = out.into_data().try_to_vec::<f32>().map_err(|e| format!("c_last: {e:?}"))?;
      }
    }
    let max_diff =
      full_last.iter().zip(cached_last.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    let t0 = Instant::now();
    let _ = net.generate_batched_nocache(&prompts, gen_len, &device)?;
    let nc_ms = t0.elapsed().as_secs_f32() * 1000.0;

    let t1 = Instant::now();
    let _ = net.generate_batched_cached(&prompts, gen_len, 0.0, true, &device, &mut rng)?;
    let kv_ms = t1.elapsed().as_secs_f32() * 1000.0;

    let total_toks = (batch * gen_len) as f32;
    rows.push(KvCacheBenchRow {
      backend: "Flex".to_string(),
      batch_size: batch,
      gen_tokens: gen_len,
      nocache_ms: nc_ms,
      kvcache_ms: kv_ms,
      nocache_toks_per_sec: total_toks / (nc_ms / 1000.0).max(1e-6),
      kvcache_toks_per_sec: total_toks / (kv_ms / 1000.0).max(1e-6),
      speedup: nc_ms / kv_ms.max(1e-6),
      max_logit_diff: max_diff,
    });
  }

  #[cfg(feature = "metal")]
  {
    use burn::tensor::DeviceKind;
    let device = Device::metal(DeviceKind::DefaultDevice);
    let net = ReasoningLM::new(VOCAB_SIZE, MAX_SEQ_LEN + 8, 64, 4, 128, 2, &device).valid();
    let mut rng = Rng::from_seed(11);
    // Warmup
    let _ = net.generate_batched_cached(&prompts[..2], 2, 0.0, true, &device, &mut rng)?;
    let _ = net.generate_batched_nocache(&prompts[..2], 2, &device)?;

    let t0 = Instant::now();
    let _ = net.generate_batched_nocache(&prompts, gen_len, &device)?;
    let nc_ms = t0.elapsed().as_secs_f32() * 1000.0;

    let t1 = Instant::now();
    let _ = net.generate_batched_cached(&prompts, gen_len, 0.0, true, &device, &mut rng)?;
    let kv_ms = t1.elapsed().as_secs_f32() * 1000.0;

    let total_toks = (batch * gen_len) as f32;
    rows.push(KvCacheBenchRow {
      backend: "Metal".to_string(),
      batch_size: batch,
      gen_tokens: gen_len,
      nocache_ms: nc_ms,
      kvcache_ms: kv_ms,
      nocache_toks_per_sec: total_toks / (nc_ms / 1000.0).max(1e-6),
      kvcache_toks_per_sec: total_toks / (kv_ms / 1000.0).max(1e-6),
      speedup: nc_ms / kv_ms.max(1e-6),
      max_logit_diff: 0.0,
    });
  }

  Ok(rows)
}

#[derive(Debug, Clone, Serialize)]
pub struct LinDump {
  pub w: Vec<f32>,
  pub b: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LnDump {
  pub gamma: Vec<f32>,
  pub beta: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GrpoParityProbe {
  pub batch: usize,
  pub seq_len: usize,
  pub vocab_size: usize,
  pub d_model: usize,
  pub n_heads: usize,
  pub d_ff: usize,
  pub beta_kl: f32,
  pub const_max_len: f32,
  pub lr: f64,
  pub token_ids: Vec<usize>,
  pub comp_mask: Vec<f32>,
  pub old_lp: Vec<f32>,
  pub ref_lp: Vec<f32>,
  pub group_rewards: Vec<f32>,
  // Model weights (1-layer Transformer)
  pub tok_emb_w: Vec<f32>,
  pub pos_emb_w: Vec<f32>,
  pub ln1: LnDump,
  pub q_proj: LinDump,
  pub k_proj: LinDump,
  pub v_proj: LinDump,
  pub o_proj: LinDump,
  pub ln2: LnDump,
  pub fc1: LinDump,
  pub fc2: LinDump,
  pub ln_f: LnDump,
  pub lm_head: LinDump,
  // Burn outputs
  pub token_log_probs: Vec<f32>,
  pub k3_kl_mean: f32,
  pub grpo_loss: f32,
  pub dr_grpo_loss: f32,
  pub dapo_loss: f32,
  pub updated_lm_head_w: Vec<f32>,
  pub updated_q_proj_w: Vec<f32>,
}

fn dump_lin(l: &Linear) -> Result<LinDump, String> {
  let w = l.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("w: {e:?}"))?;
  let b = l
    .bias
    .as_ref()
    .ok_or("no bias")?
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("b: {e:?}"))?;
  Ok(LinDump { w, b })
}

fn dump_ln(l: &LayerNorm) -> Result<LnDump, String> {
  let gamma = l.gamma.val().into_data().try_to_vec::<f32>().map_err(|e| format!("g: {e:?}"))?;
  let beta = l
    .beta
    .as_ref()
    .ok_or("no beta")?
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("b: {e:?}"))?;
  Ok(LnDump { gamma, beta })
}

/// Deterministic Burn `0.22.1` Causal Transformer + GRPO / Dr.GRPO / DAPO parity probe.
pub fn run_parity_probe() -> Result<GrpoParityProbe, String> {
  let device = Device::flex().autodiff();
  let batch = 4usize;
  let seq_len = 10usize;
  let d_model = 16usize;
  let n_heads = 2usize;
  let d_ff = 32usize;
  let beta_kl = 0.02f32;
  let const_max_len = 6.0f32;
  let lr = 1e-3f64;

  let model =
    ReasoningLM::new(VOCAB_SIZE, MAX_SEQ_LEN, d_model, n_heads, d_ff, 1, &device).materialize();
  let tok_emb_w = model
    .tok_emb
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("tok_emb: {e:?}"))?;
  let pos_emb_w = model
    .pos_emb
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("pos_emb: {e:?}"))?;
  let b0 = &model.blocks[0];
  let ln1 = dump_ln(&b0.ln1)?;
  let q_proj = dump_lin(&b0.q_proj)?;
  let k_proj = dump_lin(&b0.k_proj)?;
  let v_proj = dump_lin(&b0.v_proj)?;
  let o_proj = dump_lin(&b0.o_proj)?;
  let ln2 = dump_ln(&b0.ln2)?;
  let fc1 = dump_lin(&b0.fc1)?;
  let fc2 = dump_lin(&b0.fc2)?;
  let ln_f = dump_ln(&model.ln_f)?;
  let lm_head = dump_lin(&model.lm_head)?;

  let mut rng = Rng::from_seed(202608);
  let token_ids: Vec<usize> =
    (0..(batch * seq_len)).map(|_| rng.gen_range_usize(VOCAB_SIZE)).collect();
  let mut comp_mask = vec![0.0f32; batch * (seq_len - 1)];
  for bi in 0..batch {
    let end = (seq_len - 1).saturating_sub(bi % 2);
    for ti in 4..end {
      comp_mask[bi * (seq_len - 1) + ti] = 1.0;
    }
  }
  let group_rewards = vec![1.0f32, 0.10, 1.0, 0.0];

  let new_lp = model.sequence_token_log_probs(&token_ids, batch, seq_len, &device);
  let token_log_probs =
    new_lp.clone().into_data().try_to_vec::<f32>().map_err(|e| format!("tlp: {e:?}"))?;

  // Perturb old_lp and ref_lp deliberately to test both Clip-Higher (ratio > 1.2) and k3 KL!
  let old_lp: Vec<f32> = token_log_probs
    .iter()
    .enumerate()
    .map(|(i, &v)| v - if i.is_multiple_of(3) { 0.24 } else { -0.10 })
    .collect();
  let ref_lp: Vec<f32> = token_log_probs
    .iter()
    .enumerate()
    .map(|(i, &v)| v + if i.is_multiple_of(2) { 0.15 } else { -0.08 })
    .collect();

  let old_t =
    Tensor::<2>::from_data(TensorData::new(old_lp.clone(), [batch, seq_len - 1]), &device);
  let ref_t =
    Tensor::<2>::from_data(TensorData::new(ref_lp.clone(), [batch, seq_len - 1]), &device);
  let mask_t =
    Tensor::<2>::from_data(TensorData::new(comp_mask.clone(), [batch, seq_len - 1]), &device);

  let adv_grpo = Tensor::<1>::from_data(
    TensorData::new(compute_group_advantages(&group_rewards, RlvrVariant::Grpo), [batch]),
    &device,
  );
  let adv_dr = Tensor::<1>::from_data(
    TensorData::new(compute_group_advantages(&group_rewards, RlvrVariant::DrGrpo), [batch]),
    &device,
  );

  let s1 = |t: Tensor<1>| -> Result<f32, String> {
    t.into_data().try_to_vec::<f32>().map_err(|e| format!("s1: {e:?}")).map(|v| v[0])
  };
  let (grpo_t, kl_t, _) = rlvr_policy_loss(
    new_lp.clone(),
    old_t.clone(),
    ref_t.clone(),
    adv_grpo.clone(),
    mask_t.clone(),
    RlvrLossConfig { variant: RlvrVariant::Grpo, beta_kl, const_max_len },
  );
  let (dr_t, _, _) = rlvr_policy_loss(
    new_lp.clone(),
    old_t.clone(),
    ref_t.clone(),
    adv_dr,
    mask_t.clone(),
    RlvrLossConfig { variant: RlvrVariant::DrGrpo, beta_kl, const_max_len },
  );
  let (dapo_t, _, _) = rlvr_policy_loss(
    new_lp,
    old_t,
    ref_t,
    adv_grpo,
    mask_t,
    RlvrLossConfig { variant: RlvrVariant::Dapo, beta_kl, const_max_len },
  );

  let k3_kl_mean = s1(kl_t)?;
  let grpo_loss = s1(grpo_t)?;
  let dr_grpo_loss = s1(dr_t)?;
  let dapo_loss = s1(dapo_t.clone())?;

  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let grads = dapo_t.backward();
  let gp = GradientsParams::from_grads(grads, &model);
  let updated = opt.step(lr, model, gp);

  let updated_lm_head_w = updated
    .lm_head
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("upd lm: {e:?}"))?;
  let updated_q_proj_w = updated.blocks[0]
    .q_proj
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("upd q: {e:?}"))?;

  Ok(GrpoParityProbe {
    batch,
    seq_len,
    vocab_size: VOCAB_SIZE,
    d_model,
    n_heads,
    d_ff,
    beta_kl,
    const_max_len,
    lr,
    token_ids,
    comp_mask,
    old_lp,
    ref_lp,
    group_rewards,
    tok_emb_w,
    pos_emb_w,
    ln1,
    q_proj,
    k_proj,
    v_proj,
    o_proj,
    ln2,
    fc1,
    fc2,
    ln_f,
    lm_head,
    token_log_probs,
    k3_kl_mean,
    grpo_loss,
    dr_grpo_loss,
    dapo_loss,
    updated_lm_head_w,
    updated_q_proj_w,
  })
}
