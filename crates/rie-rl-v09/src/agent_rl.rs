use std::collections::BTreeMap;
use std::fs;
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{gelu, log_softmax, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};
use safetensors::tensor::{Dtype, TensorView};
use safetensors::{SafeTensors, serialize};
use serde::Serialize;

use crate::sandbox::{
  AgentTask, CALL_CLOSE, CALL_OPEN, EOS_ID, FINAL_CLOSE, FINAL_OPEN, MAX_EPISODE_TOKENS, OBS_CLOSE,
  OBS_OPEN, PAD_ID, Rng, VOCAB_SIZE, score_agent_rollout,
};

#[derive(Module, Debug)]
pub struct AgentBlock {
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

impl AgentBlock {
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

  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let [b, t, d] = x.dims();
    let dev = x.device();
    let h = self.ln1.forward(x.clone());
    let q =
      self.q_proj.forward(h.clone()).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);
    let k =
      self.k_proj.forward(h.clone()).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);
    let v = self.v_proj.forward(h).reshape([b, t, self.n_heads, self.d_head]).swap_dims(1, 2);
    let mut scores = q.matmul(k.swap_dims(2, 3)) * (1.0 / (self.d_head as f32).sqrt());
    let mut mask = vec![0.0f32; t * t];
    for i in 0..t {
      for j in (i + 1)..t {
        mask[i * t + j] = -1e9;
      }
    }
    scores = scores + Tensor::<4>::from_data(TensorData::new(mask, [1, 1, t, t]), &dev);
    let out = softmax(scores, 3).matmul(v).swap_dims(1, 2).reshape([b, t, d]);
    let x = x + self.o_proj.forward(out);
    x.clone() + self.fc2.forward(gelu(self.fc1.forward(self.ln2.forward(x))))
  }
}

/// Multi-Turn Agentic Policy Transformer in Burn `0.22.1` (exportable to `Safetensors` for `rie-agent`).
#[derive(Module, Debug)]
pub struct AgentPolicyLM {
  pub tok_emb: Embedding,
  pub pos_emb: Embedding,
  pub blocks: Vec<AgentBlock>,
  pub ln_f: LayerNorm,
  pub lm_head: Linear,
  pub vocab_size: usize,
  pub d_model: usize,
}

impl AgentPolicyLM {
  pub fn new(
    vocab_size: usize,
    max_seq_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    n_layers: usize,
    device: &Device,
  ) -> Self {
    Self {
      tok_emb: EmbeddingConfig::new(vocab_size, d_model).init(device),
      pos_emb: EmbeddingConfig::new(max_seq_len, d_model).init(device),
      blocks: (0..n_layers).map(|_| AgentBlock::new(d_model, n_heads, d_ff, device)).collect(),
      ln_f: LayerNormConfig::new(d_model).init(device),
      lm_head: LinearConfig::new(d_model, vocab_size).init(device),
      vocab_size,
      d_model,
    }
  }

  pub fn forward(&self, ids: Tensor<2, Int>) -> Tensor<3> {
    let [b, t] = ids.dims();
    let dev = ids.device();
    let pos: Vec<i64> = (0..b).flat_map(|_| 0..(t as i64)).collect();
    let mut h = self.tok_emb.forward(ids)
      + self.pos_emb.forward(Tensor::<2, Int>::from_data(TensorData::new(pos, [b, t]), &dev));
    for blk in &self.blocks {
      h = blk.forward(h);
    }
    self.lm_head.forward(self.ln_f.forward(h))
  }

  pub fn token_log_probs(&self, seq_ids: &[usize], b: usize, t: usize, dev: &Device) -> Tensor<2> {
    let ids_i64: Vec<i64> = seq_ids.iter().map(|&v| v as i64).collect();
    let x = Tensor::<2, Int>::from_data(TensorData::new(ids_i64, [b, t]), dev);
    let logits = self.forward(x).slice([0..b, 0..(t - 1), 0..self.vocab_size]);
    let lp = log_softmax(logits, 2);
    let mut oh = vec![0.0f32; b * (t - 1) * self.vocab_size];
    for bi in 0..b {
      for ti in 0..(t - 1) {
        let tgt = seq_ids[bi * t + ti + 1].min(self.vocab_size - 1);
        oh[(bi * (t - 1) + ti) * self.vocab_size + tgt] = 1.0;
      }
    }
    let oh_t = Tensor::<3>::from_data(TensorData::new(oh, [b, t - 1, self.vocab_size]), dev);
    (lp * oh_t).sum_dim(2).reshape([b, t - 1])
  }

  fn sample_next_token(
    &self,
    prefix: &[usize],
    temperature: f32,
    greedy: bool,
    dev: &Device,
    rng: &mut Rng,
  ) -> Result<usize, String> {
    let t = prefix.len();
    let ids: Vec<i64> = prefix.iter().map(|&v| v as i64).collect();
    let x = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, t]), dev);
    let last = self
      .forward(x)
      .slice([0..1, (t - 1)..t, 0..self.vocab_size])
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("sample next: {e:?}"))?;
    if greedy || temperature <= 1e-4 {
      return Ok(
        last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0),
      );
    }
    let max_l = last.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / temperature;
    let mut probs: Vec<f32> = last.iter().map(|&v| ((v - max_l) * inv_t).exp()).collect();
    let s: f32 = probs.iter().sum();
    if s > 1e-12 {
      for p in &mut probs {
        *p /= s;
      }
    }
    Ok(rng.sample_categorical(&probs))
  }
}

/// Multi-turn interactive episode rollout returning padded token sequence, strict assistant-only
/// mask (`loss_mask = 0` on prompt & `<obs>`), unmasked-obs mask (for ablation), and score.
pub struct RolloutTrajectory {
  pub seq_ids: Vec<usize>,
  pub masked_obs_loss_mask: Vec<f32>,
  pub unmasked_obs_loss_mask: Vec<f32>,
  pub reward: f32,
  pub exact_solved: bool,
  pub grounded: bool,
  pub hallucinated_obs: bool,
}

pub fn rollout_multi_turn(
  net: &AgentPolicyLM,
  task: &AgentTask,
  temperature: f32,
  greedy: bool,
  dev: &Device,
  rng: &mut Rng,
) -> Result<RolloutTrajectory, String> {
  let mut toks = task.prompt_ids.clone();
  let mut is_asst = vec![false; toks.len()];
  let mut is_non_prompt = vec![false; toks.len()];
  let mut queried: Vec<Option<usize>> = Vec::new();
  let mut final_seg: Vec<usize> = Vec::new();
  let mut hallucinated_obs = false;

  // Up to 3 assistant turns: Turn 1 (tool), Turn 2 (tool), Turn 3 (final answer)
  for turn in 0..3 {
    let mut seg = Vec::new();
    let seg_cap = if turn < 2 { 4 } else { 5 };
    for _ in 0..seg_cap {
      if toks.len() >= MAX_EPISODE_TOKENS {
        break;
      }
      let tok = net.sample_next_token(&toks, temperature, greedy, dev, rng)?;
      if tok == OBS_OPEN || tok == OBS_CLOSE {
        hallucinated_obs = true;
      }
      toks.push(tok);
      is_asst.push(true);
      is_non_prompt.push(true);
      seg.push(tok);
      if tok == CALL_CLOSE || tok == EOS_ID {
        break;
      }
    }

    if seg.first().copied() == Some(FINAL_OPEN)
      || seg.last().copied() == Some(EOS_ID)
      || seg.contains(&FINAL_CLOSE)
    {
      final_seg = seg;
      break;
    }

    if seg.first().copied() == Some(CALL_OPEN) {
      let (obs_toks, maybe_k) = task.execute_tool_call(&seg);
      queried.push(maybe_k);
      for ot in obs_toks {
        if toks.len() >= MAX_EPISODE_TOKENS {
          break;
        }
        toks.push(ot);
        // CRITICAL: Observation tokens MUST have mask = 0 in assistant-only masking!
        is_asst.push(false);
        is_non_prompt.push(true);
      }
    } else {
      final_seg = seg;
      break;
    }
  }

  let score = score_agent_rollout(task, &queried, &final_seg, hallucinated_obs);

  while toks.len() < MAX_EPISODE_TOKENS {
    toks.push(PAD_ID);
    is_asst.push(false);
    is_non_prompt.push(false);
  }
  let masked_obs_loss_mask: Vec<f32> =
    is_asst[1..MAX_EPISODE_TOKENS].iter().map(|&m| if m { 1.0 } else { 0.0 }).collect();
  let unmasked_obs_loss_mask: Vec<f32> =
    is_non_prompt[1..MAX_EPISODE_TOKENS].iter().map(|&m| if m { 1.0 } else { 0.0 }).collect();

  Ok(RolloutTrajectory {
    seq_ids: toks,
    masked_obs_loss_mask,
    unmasked_obs_loss_mask,
    reward: score.total_reward,
    exact_solved: score.exact_solved,
    grounded: score.grounded_tool_use,
    hallucinated_obs: score.hallucinated_obs_token,
  })
}

/// Global L2 grad norm clipping helper.
struct NormV<'a> {
  g: &'a GradientsParams,
  ss: f64,
}
impl ModuleVisitor for NormV<'_> {
  fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
    if let Some(t) = self.g.get::<D>(p.id)
      && let Ok(v) = t.powf_scalar(2.0).sum().into_data().try_to_vec::<f32>()
      && let Some(&x) = v.first()
    {
      self.ss += x as f64;
    }
  }
}
struct ScaleV<'a> {
  g: &'a mut GradientsParams,
  s: f32,
}
impl ModuleVisitor for ScaleV<'_> {
  fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
    if let Some(t) = self.g.remove::<D>(p.id) {
      self.g.register::<D>(p.id, t * self.s);
    }
  }
}

fn clip_grad<M: Module>(m: &M, g: &mut GradientsParams, max_norm: f32) {
  let mut nv = NormV { g, ss: 0.0 };
  m.visit(&mut nv);
  let n = nv.ss.sqrt() as f32;
  if n > max_norm && n > 1e-8 {
    let mut sv = ScaleV { g, s: max_norm / n };
    m.visit(&mut sv);
  }
}

/// Computes observation-masked off-policy GRPO + Schulman `k3` KL loss.
pub fn agent_grpo_loss(
  new_lp: Tensor<2>,
  old_lp: Tensor<2>,
  ref_lp: Tensor<2>,
  advantages: Tensor<1>,
  loss_mask: Tensor<2>,
  beta_kl: f32,
) -> (Tensor<1>, Tensor<1>) {
  let ratio = (new_lp.clone() - old_lp).clamp(-20.0, 20.0).exp();
  let clipped = ratio.clone().clamp(0.80, 1.28);
  let adv = advantages.unsqueeze_dim::<2>(1);
  let surr = (ratio * adv.clone()).min_pair(clipped * adv);
  let delta = (ref_lp - new_lp).clamp(-20.0, 20.0);
  let k3 = delta.clone().exp() - delta - 1.0;

  let denom = loss_mask.clone().sum().clamp_min(1.0);
  let kl_mean = (k3.clone() * loss_mask.clone()).sum() / denom.clone();
  let loss = ((-surr + k3 * beta_kl) * loss_mask).sum() / denom;
  (loss, kl_mean)
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentEvalReport {
  pub solve_rate: f32,
  pub grounded_rate: f32,
  pub hallucinated_obs_rate: f32,
  pub mean_reward: f32,
}

pub fn evaluate_agent(
  model: &AgentPolicyLM,
  test_set: &[AgentTask],
  dev: &Device,
  rng: &mut Rng,
) -> Result<AgentEvalReport, String> {
  let net = model.valid();
  let mut solved = 0usize;
  let mut grounded = 0usize;
  let mut halluc = 0usize;
  let mut rew_sum = 0.0f32;
  for task in test_set {
    let traj = rollout_multi_turn(&net, task, 0.0, true, dev, rng)?;
    if traj.exact_solved {
      solved += 1;
    }
    if traj.grounded {
      grounded += 1;
    }
    if traj.hallucinated_obs {
      halluc += 1;
    }
    rew_sum += traj.reward;
  }
  let n = test_set.len().max(1) as f32;
  Ok(AgentEvalReport {
    solve_rate: (solved as f32) / n,
    grounded_rate: (grounded as f32) / n,
    hallucinated_obs_rate: (halluc as f32) / n,
    mean_reward: rew_sum / n,
  })
}

/// Brief SFT warm-start on canonical multi-turn tool trajectories (strictly masking `<obs>` tokens!).
pub fn warm_start_sft(
  mut model: AgentPolicyLM,
  train_set: &[AgentTask],
  steps: usize,
  batch_size: usize,
  lr: f64,
  dev: &Device,
  rng: &mut Rng,
) -> Result<AgentPolicyLM, String> {
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  for _ in 0..steps {
    let mut seqs = Vec::with_capacity(batch_size * MAX_EPISODE_TOKENS);
    let mut masks = Vec::with_capacity(batch_size * (MAX_EPISODE_TOKENS - 1));
    for _ in 0..batch_size {
      let task = &train_set[rng.gen_range_usize(train_set.len())];
      let (mut tok, mut m) = task.gold_trajectory();
      while tok.len() < MAX_EPISODE_TOKENS {
        tok.push(PAD_ID);
      }
      while m.len() < MAX_EPISODE_TOKENS - 1 {
        m.push(0.0);
      }
      seqs.extend_from_slice(&tok[..MAX_EPISODE_TOKENS]);
      masks.extend_from_slice(&m[..MAX_EPISODE_TOKENS - 1]);
    }
    let lp = model.token_log_probs(&seqs, batch_size, MAX_EPISODE_TOKENS, dev);
    let mask_t =
      Tensor::<2>::from_data(TensorData::new(masks, [batch_size, MAX_EPISODE_TOKENS - 1]), dev);
    let nll = -(lp * mask_t.clone()).sum() / mask_t.sum().clamp_min(1.0);
    let grads = nll.backward();
    let mut gp = GradientsParams::from_grads(grads, &model);
    clip_grad(&model, &mut gp, 1.0);
    model = opt.step(lr, model, gp);
  }
  Ok(model)
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentTrainReport {
  pub mode: String,
  pub steps: usize,
  pub init_solve_rate: f32,
  pub final_solve_rate: f32,
  pub peak_solve_rate: f32,
  pub final_grounded_rate: f32,
  pub final_hallucinated_obs_rate: f32,
  pub final_mean_reward: f32,
  pub wall_secs: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct AgentGrpoConfig {
  pub mask_observations: bool,
  pub steps: usize,
  pub prompts_per_step: usize,
  pub group_size: usize,
  pub seed: u64,
}

/// Trains Multi-Turn Agentic GRPO with `mask_observations = true` (correct) or `false` (ablation).
pub fn train_agent_grpo(
  sft_init: &AgentPolicyLM,
  train_set: &[AgentTask],
  test_set: &[AgentTask],
  cfg: AgentGrpoConfig,
) -> Result<(AgentPolicyLM, AgentTrainReport), String> {
  let mask_observations = cfg.mask_observations;
  let steps = cfg.steps;
  let prompts_per_step = cfg.prompts_per_step;
  let group_size = cfg.group_size;
  let seed = cfg.seed;
  let train_dev = Device::flex().autodiff();
  let eval_dev = Device::flex();
  let mut rng = Rng::from_seed(seed);

  let mut policy = sft_init.clone().fork(&train_dev);
  let ref_net = sft_init.valid();
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();

  let init_ev = evaluate_agent(&policy, test_set, &eval_dev, &mut rng)?;
  let mut peak = init_ev.solve_rate;
  let t0 = Instant::now();

  for step in 1..=steps {
    let rollout_net = policy.valid();
    let mut seqs = Vec::new();
    let mut masks = Vec::new();
    let mut advs = Vec::new();
    let mut b_total = 0usize;

    for _ in 0..prompts_per_step {
      let task = &train_set[rng.gen_range_usize(train_set.len())];
      let mut group = Vec::with_capacity(group_size);
      for _ in 0..group_size {
        group.push(rollout_multi_turn(&rollout_net, task, 0.9, false, &eval_dev, &mut rng)?);
      }
      let mean_r = group.iter().map(|t| t.reward).sum::<f32>() / (group_size as f32);
      let var_r =
        group.iter().map(|t| (t.reward - mean_r).powi(2)).sum::<f32>() / (group_size as f32);
      if var_r < 1e-6 {
        continue;
      }
      let std_r = var_r.sqrt();
      for traj in group {
        seqs.extend_from_slice(&traj.seq_ids);
        if mask_observations {
          masks.extend_from_slice(&traj.masked_obs_loss_mask);
        } else {
          masks.extend_from_slice(&traj.unmasked_obs_loss_mask);
        }
        advs.push((traj.reward - mean_r) / (std_r + 1e-6));
        b_total += 1;
      }
    }

    if b_total == 0 {
      continue;
    }

    let old_lp_host = rollout_net
      .token_log_probs(&seqs, b_total, MAX_EPISODE_TOKENS, &eval_dev)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("old_lp: {e:?}"))?;
    let ref_lp_host = ref_net
      .token_log_probs(&seqs, b_total, MAX_EPISODE_TOKENS, &eval_dev)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("ref_lp: {e:?}"))?;

    let old_t = Tensor::<2>::from_data(
      TensorData::new(old_lp_host, [b_total, MAX_EPISODE_TOKENS - 1]),
      &train_dev,
    );
    let ref_t = Tensor::<2>::from_data(
      TensorData::new(ref_lp_host, [b_total, MAX_EPISODE_TOKENS - 1]),
      &train_dev,
    );
    let mask_t =
      Tensor::<2>::from_data(TensorData::new(masks, [b_total, MAX_EPISODE_TOKENS - 1]), &train_dev);
    let adv_t = Tensor::<1>::from_data(TensorData::new(advs, [b_total]), &train_dev);

    for _ in 0..2 {
      let new_lp = policy.token_log_probs(&seqs, b_total, MAX_EPISODE_TOKENS, &train_dev);
      let (loss, _) =
        agent_grpo_loss(new_lp, old_t.clone(), ref_t.clone(), adv_t.clone(), mask_t.clone(), 0.01);
      let grads = loss.backward();
      let mut gp = GradientsParams::from_grads(grads, &policy);
      clip_grad(&policy, &mut gp, 1.0);
      policy = opt.step(4e-4, policy, gp);
    }

    if step.is_multiple_of(8) || step == steps {
      let ev = evaluate_agent(&policy, test_set, &eval_dev, &mut rng)?;
      if ev.solve_rate > peak {
        peak = ev.solve_rate;
      }
    }
  }

  let final_ev = evaluate_agent(&policy, test_set, &eval_dev, &mut rng)?;
  if final_ev.solve_rate > peak {
    peak = final_ev.solve_rate;
  }
  let report = AgentTrainReport {
    mode: if mask_observations {
      "masked_obs_grpo".to_string()
    } else {
      "unmasked_obs_ablation".to_string()
    },
    steps,
    init_solve_rate: init_ev.solve_rate,
    final_solve_rate: final_ev.solve_rate,
    peak_solve_rate: peak,
    final_grounded_rate: final_ev.grounded_rate,
    final_hallucinated_obs_rate: final_ev.hallucinated_obs_rate,
    final_mean_reward: final_ev.mean_reward,
    wall_secs: t0.elapsed().as_secs_f32(),
  };
  Ok((policy, report))
}

/// Exports `AgentPolicyLM` weights to `Safetensors` + `rie-agent` compatible manifest and verifies round-trip reload.
#[derive(Debug, Clone, Serialize)]
pub struct SafetensorsExportReport {
  pub file_path: String,
  pub manifest_path: String,
  pub tensor_count: usize,
  pub file_bytes: usize,
  pub roundtrip_max_diff: f32,
  pub lm_head_l2_checksum: f32,
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
  let mut out = Vec::with_capacity(vals.len() * 4);
  for &v in vals {
    out.extend_from_slice(&v.to_le_bytes());
  }
  out
}

fn le_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
  bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

pub fn export_rie_agent_safetensors(
  model: &AgentPolicyLM,
  file_path: &str,
  manifest_path: &str,
) -> Result<SafetensorsExportReport, String> {
  let mut raw_tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
  fn push_tensor<const D: usize>(
    out: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
    name: &str,
    t: Tensor<D>,
  ) -> Result<(), String> {
    let shape = t.dims().to_vec();
    let vals = t.into_data().try_to_vec::<f32>().map_err(|e| format!("{name}: {e:?}"))?;
    out.push((name.to_string(), shape, vals));
    Ok(())
  }

  push_tensor(&mut raw_tensors, "tok_emb.weight", model.tok_emb.weight.val())?;
  push_tensor(&mut raw_tensors, "pos_emb.weight", model.pos_emb.weight.val())?;
  for (i, blk) in model.blocks.iter().enumerate() {
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.ln1.gamma"), blk.ln1.gamma.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.q_proj.weight"), blk.q_proj.weight.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.k_proj.weight"), blk.k_proj.weight.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.v_proj.weight"), blk.v_proj.weight.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.o_proj.weight"), blk.o_proj.weight.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.ln2.gamma"), blk.ln2.gamma.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.fc1.weight"), blk.fc1.weight.val())?;
    push_tensor(&mut raw_tensors, &format!("blocks.{i}.fc2.weight"), blk.fc2.weight.val())?;
  }
  push_tensor(&mut raw_tensors, "ln_f.gamma", model.ln_f.gamma.val())?;
  let lm_w = model
    .lm_head
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("lm_w: {e:?}"))?;
  let lm_checksum = lm_w.iter().map(|&x| x * x).sum::<f32>().sqrt();
  push_tensor(&mut raw_tensors, "lm_head.weight", model.lm_head.weight.val())?;

  let byte_bufs: Vec<(String, Vec<usize>, Vec<u8>)> =
    raw_tensors.iter().map(|(n, s, v)| (n.clone(), s.clone(), f32_slice_to_le_bytes(v))).collect();
  let mut views: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
  for (name, shape, bytes) in &byte_bufs {
    let view = TensorView::new(Dtype::F32, shape.clone(), bytes)
      .map_err(|e| format!("tensor view {name}: {e}"))?;
    views.insert(name.clone(), view);
  }
  let mut meta = std::collections::HashMap::new();
  meta.insert("engine".to_string(), "rie-rl v0.9.0".to_string());
  meta.insert("compatible_runtime".to_string(), "rie-agent".to_string());
  let serialized =
    serialize(views, Some(meta)).map_err(|e| format!("safetensors serialize: {e}"))?;
  fs::write(file_path, &serialized).map_err(|e| format!("write {file_path}: {e}"))?;

  // Round-trip reload verification
  let loaded_bytes = fs::read(file_path).map_err(|e| format!("read {file_path}: {e}"))?;
  let parsed = SafeTensors::deserialize(&loaded_bytes).map_err(|e| format!("deserialize: {e}"))?;
  let mut max_diff = 0.0f32;
  for (name, _, orig) in &raw_tensors {
    let tv = parsed.tensor(name).map_err(|e| format!("missing {name}: {e}"))?;
    let reloaded = le_bytes_to_f32_vec(tv.data());
    for (a, b) in orig.iter().zip(reloaded.iter()) {
      max_diff = max_diff.max((a - b).abs());
    }
  }

  let manifest = serde_json::json!({
    "schema": "rie-agent/policy-bridge-v1",
    "source_engine": "rie-rl v0.9.0",
    "weights_file": file_path,
    "vocab_size": model.vocab_size,
    "d_model": model.d_model,
    "n_layers": model.blocks.len(),
    "tool_protocol": "<call> L KEY </call> -> <obs> VAL </obs> -> <final> NN </final>",
    "tensor_names": raw_tensors.iter().map(|(n, _, _)| n.clone()).collect::<Vec<_>>(),
  });
  let manifest_str =
    serde_json::to_string_pretty(&manifest).map_err(|e| format!("manifest json: {e}"))?;
  fs::write(manifest_path, manifest_str).map_err(|e| format!("write {manifest_path}: {e}"))?;

  Ok(SafetensorsExportReport {
    file_path: file_path.to_string(),
    manifest_path: manifest_path.to_string(),
    tensor_count: raw_tensors.len(),
    file_bytes: serialized.len(),
    roundtrip_max_diff: max_diff,
    lm_head_l2_checksum: lm_checksum,
  })
}

/// Deterministic parity probe verifying Observation Token Masking (zero obs grad) + Agent GRPO + 1-step Adam.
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
pub struct AgentParityProbe {
  pub batch: usize,
  pub seq_len: usize,
  pub vocab_size: usize,
  pub d_model: usize,
  pub n_heads: usize,
  pub d_ff: usize,
  pub beta_kl: f32,
  pub lr: f64,
  pub token_ids: Vec<usize>,
  pub loss_mask: Vec<f32>,
  pub old_lp: Vec<f32>,
  pub ref_lp: Vec<f32>,
  pub advantages: Vec<f32>,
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
  pub masked_loss: f32,
  pub obs_perturbation_loss_diff: f32,
  pub k3_kl: f32,
  pub updated_lm_head_w: Vec<f32>,
  pub updated_q_proj_w: Vec<f32>,
}

fn dump_lin(l: &Linear) -> Result<LinDump, String> {
  let w = l.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("w: {e:?}"))?;
  let b = l
    .bias
    .as_ref()
    .ok_or("no b")?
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

pub fn run_parity_probe() -> Result<AgentParityProbe, String> {
  let dev = Device::flex().autodiff();
  let batch = 2usize;
  let seq_len = MAX_EPISODE_TOKENS;
  let d_model = 16usize;
  let n_heads = 2usize;
  let d_ff = 32usize;
  let beta_kl = 0.01f32;
  let lr = 1e-3f64;

  let model =
    AgentPolicyLM::new(VOCAB_SIZE, seq_len, d_model, n_heads, d_ff, 1, &dev).materialize();
  let tok_emb_w =
    model.tok_emb.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
  let pos_emb_w =
    model.pos_emb.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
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

  let t1 = AgentTask::new([3, 7, 5], 0, 1);
  let t2 = AgentTask::new([8, 4, 2], 1, 2);
  let (mut s1, mut m1) = t1.gold_trajectory();
  let (mut s2, mut m2) = t2.gold_trajectory();
  while s1.len() < seq_len {
    s1.push(PAD_ID);
  }
  while m1.len() < seq_len - 1 {
    m1.push(0.0);
  }
  while s2.len() < seq_len {
    s2.push(PAD_ID);
  }
  while m2.len() < seq_len - 1 {
    m2.push(0.0);
  }
  let mut token_ids = Vec::new();
  token_ids.extend_from_slice(&s1);
  token_ids.extend_from_slice(&s2);
  let mut loss_mask = Vec::new();
  loss_mask.extend_from_slice(&m1);
  loss_mask.extend_from_slice(&m2);

  let new_lp = model.token_log_probs(&token_ids, batch, seq_len, &dev);
  let lp_vec = new_lp.clone().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
  let old_lp: Vec<f32> = lp_vec
    .iter()
    .enumerate()
    .map(|(i, &v)| v - if i.is_multiple_of(3) { 0.15 } else { -0.05 })
    .collect();
  let ref_lp: Vec<f32> = lp_vec
    .iter()
    .enumerate()
    .map(|(i, &v)| v + if i.is_multiple_of(2) { 0.10 } else { -0.06 })
    .collect();
  let advantages = vec![1.0f32, -1.0f32];

  let old_t = Tensor::<2>::from_data(TensorData::new(old_lp.clone(), [batch, seq_len - 1]), &dev);
  let ref_t = Tensor::<2>::from_data(TensorData::new(ref_lp.clone(), [batch, seq_len - 1]), &dev);
  let mask_t =
    Tensor::<2>::from_data(TensorData::new(loss_mask.clone(), [batch, seq_len - 1]), &dev);
  let adv_t = Tensor::<1>::from_data(TensorData::new(advantages.clone(), [batch]), &dev);

  let (loss_t, kl_t) = agent_grpo_loss(
    new_lp.clone(),
    old_t.clone(),
    ref_t.clone(),
    adv_t.clone(),
    mask_t.clone(),
    beta_kl,
  );
  let masked_loss =
    loss_t.clone().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
  let k3_kl = kl_t.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];

  // Verify strict observation masking invariant: corrupting old_lp on every masked-out (<obs>/prompt) slot
  // must produce ZERO change in masked_loss!
  let mut perturbed_old = old_lp.clone();
  for (i, &m) in loss_mask.iter().enumerate() {
    if m < 0.5 {
      perturbed_old[i] += 5.0;
    }
  }
  let pert_t = Tensor::<2>::from_data(TensorData::new(perturbed_old, [batch, seq_len - 1]), &dev);
  let (pert_loss_t, _) = agent_grpo_loss(new_lp, pert_t, ref_t, adv_t, mask_t, beta_kl);
  let pert_loss = pert_loss_t.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
  let obs_perturbation_loss_diff = (masked_loss - pert_loss).abs();

  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let grads = loss_t.backward();
  let gp = GradientsParams::from_grads(grads, &model);
  let updated = opt.step(lr, model, gp);

  let updated_lm_head_w =
    updated.lm_head.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
  let updated_q_proj_w = updated.blocks[0]
    .q_proj
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("{e:?}"))?;

  Ok(AgentParityProbe {
    batch,
    seq_len,
    vocab_size: VOCAB_SIZE,
    d_model,
    n_heads,
    d_ff,
    beta_kl,
    lr,
    token_ids,
    loss_mask,
    old_lp,
    ref_lp,
    advantages,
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
    masked_loss,
    obs_perturbation_loss_diff,
    k3_kl,
    updated_lm_head_w,
    updated_q_proj_w,
  })
}
