use std::any::Any;
use std::collections::HashMap;
use std::time::Instant;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::{log_softmax, sigmoid, silu, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use serde::Serialize;

use crate::envs::{ActionKind, EpisodeSequenceBuffer, Rng, SeqBatch, SeqStep, WorldEnv};

pub const NUM_BINS: usize = 41;
pub const BIN_MIN: f32 = -10.0;
pub const BIN_MAX: f32 = 10.0;

/// DreamerV3 symmetric logarithm: `symlog(x) = sign(x) * ln(1 + |x|)`.
pub fn symlog<const D: usize>(x: Tensor<D>) -> Tensor<D> {
  x.clone().sign() * (x.abs() + 1.0).log()
}

/// Inverse of `symlog`: `symexp(x) = sign(x) * (exp(|x|) - 1)`.
pub fn symexp<const D: usize>(x: Tensor<D>) -> Tensor<D> {
  x.clone().sign() * (x.abs().exp() - 1.0)
}

/// Creates uniformly spaced Two-Hot support bins in `symlog` space `[BIN_MIN, BIN_MAX]`.
pub fn make_twohot_bins(device: &Device) -> Tensor<1> {
  let step = (BIN_MAX - BIN_MIN) / ((NUM_BINS - 1) as f32);
  let vals: Vec<f32> = (0..NUM_BINS).map(|i| BIN_MIN + step * (i as f32)).collect();
  Tensor::<1>::from_data(TensorData::new(vals, [NUM_BINS]), device)
}

/// On-device Two-Hot encoding in `symlog` space (`[N]` -> `[N, NUM_BINS]`).
pub fn twohot_encode(y_raw: Tensor<1>) -> Tensor<2> {
  let device = y_raw.device();
  let step = (BIN_MAX - BIN_MIN) / ((NUM_BINS - 1) as f32);
  let y_s = symlog(y_raw).clamp(BIN_MIN, BIN_MAX);
  let pos = (y_s - BIN_MIN) / step;
  let lo = pos.clone().floor().clamp(0.0, (NUM_BINS - 2) as f32);
  let hi = lo.clone() + 1.0;
  let w_hi = (pos - lo.clone()).clamp(0.0, 1.0);
  let w_lo = (w_hi.clone() * -1.0) + 1.0;

  let grid_vals: Vec<f32> = (0..NUM_BINS).map(|i| i as f32).collect();
  let grid = Tensor::<2>::from_data(TensorData::new(grid_vals, [1, NUM_BINS]), &device);

  let m_lo = (grid.clone() - lo.unsqueeze_dim::<2>(1)).abs().lower_elem(0.5).float();
  let m_hi = (grid - hi.unsqueeze_dim::<2>(1)).abs().lower_elem(0.5).float();
  m_lo * w_lo.unsqueeze_dim::<2>(1) + m_hi * w_hi.unsqueeze_dim::<2>(1)
}

/// Two-Hot discrete cross-entropy loss on raw target scalars (`logits: [N, NUM_BINS]`, `y_raw: [N]`).
pub fn twohot_loss(logits: Tensor<2>, y_raw: Tensor<1>) -> Tensor<1> {
  let target = twohot_encode(y_raw).detach();
  let log_p = log_softmax(logits, 1);
  -(target * log_p).sum_dim(1).mean()
}

/// Decodes Two-Hot distribution logits back into raw scalar expectation via `symexp(sum(p * bins))`.
pub fn twohot_decode(logits: Tensor<2>, bins: &Tensor<1>) -> Tensor<1> {
  let b = logits.dims()[0];
  let probs = softmax(logits, 1);
  let expected_symlog = (probs * bins.clone().unsqueeze_dim::<2>(0)).sum_dim(1).reshape([b]);
  symexp(expected_symlog)
}

/// Stable binary cross-entropy with logits: `softplus(x) - x * target`.
pub fn bce_with_logits(logits: Tensor<1>, targets: Tensor<1>) -> Tensor<1> {
  let pos = logits.clone().clamp_min(0.0);
  let softplus = pos + (-logits.clone().abs()).exp().add_scalar(1.0).log();
  (softplus - logits * targets).mean()
}

/// Applies DreamerV3 `1%` Unimix regularization to categorical logits `[B, C, K]`.
pub fn unimix_probs(logits: Tensor<3>, unimix: f32) -> Tensor<3> {
  let k = logits.dims()[2] as f32;
  let probs = softmax(logits, 2);
  probs * (1.0 - unimix) + (unimix / k)
}

/// Samples hard one-hot categorical indices from `probs: [B, C, K]` and applies Straight-Through
/// gradient (`z_st = one_hot + probs - probs.detach()`).
pub fn sample_st_categorical(
  probs: Tensor<3>,
  rng: &mut Rng,
  override_indices: Option<&[usize]>,
) -> Result<(Tensor<3>, Vec<usize>), String> {
  let [b, c, k] = probs.dims();
  let device = probs.device();
  let p_host = probs
    .clone()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("read categorical probs: {e:?}"))?;

  let mut indices = Vec::with_capacity(b * c);
  let mut one_hot = vec![0.0f32; b * c * k];
  for slot in 0..(b * c) {
    let base = slot * k;
    let picked = if let Some(ov) = override_indices {
      ov.get(slot).copied().unwrap_or(0).min(k - 1)
    } else {
      rng.sample_categorical(&p_host[base..base + k])
    };
    indices.push(picked);
    one_hot[base + picked] = 1.0;
  }
  let hard = Tensor::<3>::from_data(TensorData::new(one_hot, [b, c, k]), &device);
  let st = hard + probs.clone() - probs.detach();
  Ok((st, indices))
}

/// DreamerV3 KL Balancing with Free Bits (`free_nats = 1.0`).
///
/// Returns `(kl_dyn, kl_rep)` where:
/// - `kl_dyn = max(free_nats, KL(sg(post) || prior))` trains the dynamics prior
/// - `kl_rep = max(free_nats, KL(post || sg(prior)))` regularizes the encoder posterior
pub fn kl_balancing_loss(
  post_probs: Tensor<3>,
  prior_probs: Tensor<3>,
  free_nats: f32,
) -> (Tensor<1>, Tensor<1>) {
  let b = post_probs.dims()[0];
  let eps = 1e-8f32;
  let post_sg = post_probs.clone().detach();
  let prior_sg = prior_probs.clone().detach();

  let kl_dyn_per = (post_sg.clone() * ((post_sg + eps).log() - (prior_probs + eps).log()))
    .sum_dim(2)
    .sum_dim(1)
    .reshape([b]);
  let kl_rep_per = (post_probs.clone() * ((post_probs + eps).log() - (prior_sg + eps).log()))
    .sum_dim(2)
    .sum_dim(1)
    .reshape([b]);

  (kl_dyn_per.clamp_min(free_nats).mean(), kl_rep_per.clamp_min(free_nats).mean())
}

/// True Global L2 Gradient Norm Clipping across all module parameters (Burn `0.22.1`).
struct GradNormVisitor<'a> {
  grads: &'a GradientsParams,
  sum_sq: f64,
}

impl ModuleVisitor for GradNormVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.get::<D>(param.id)
      && let Ok(vals) = g.powf_scalar(2.0).sum().into_data().try_to_vec::<f32>()
      && let Some(&s) = vals.first()
    {
      self.sum_sq += s as f64;
    }
  }
}

struct GradScaleVisitor<'a> {
  grads: &'a mut GradientsParams,
  scale: f32,
}

impl ModuleVisitor for GradScaleVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.remove::<D>(param.id) {
      self.grads.register::<D>(param.id, g * self.scale);
    }
  }
}

pub fn clip_grad_norm_global<M: Module>(
  module: &M,
  grads: &mut GradientsParams,
  max_norm: f32,
) -> f32 {
  let mut norm_v = GradNormVisitor { grads, sum_sq: 0.0 };
  module.visit(&mut norm_v);
  let total_norm = norm_v.sum_sq.sqrt() as f32;
  if total_norm > max_norm && total_norm > 1e-8 {
    let scale = max_norm / total_norm;
    let mut scale_v = GradScaleVisitor { grads, scale };
    module.visit(&mut scale_v);
  }
  total_norm
}

/// On-device Polyak EMA soft update via `ModuleVisitor` + `ModuleMapper` (zero host round-trip).
struct ParamSnapshot {
  tensors: HashMap<ParamId, Box<dyn Any>>,
}

impl ModuleVisitor for ParamSnapshot {
  fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
    self.tensors.insert(param.id, Box::new(param.val().detach()));
  }
}

struct PolyakMapper {
  source: HashMap<ParamId, Box<dyn Any>>,
  tau: f32,
}

impl ModuleMapper for PolyakMapper {
  fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
    let id = param.id;
    let tau = self.tau;
    if let Some(src_any) = self.source.get(&id)
      && let Some(src) = src_any.downcast_ref::<Tensor<D>>()
    {
      return param.map(|dst| dst.detach() * (1.0 - tau) + src.clone() * tau);
    }
    param
  }
}

pub fn polyak_update<M: Module>(source: &M, target: M, tau: f32) -> M {
  let mut snap = ParamSnapshot { tensors: HashMap::new() };
  source.visit(&mut snap);
  let mut mapper = PolyakMapper { source: snap.tensors, tau };
  target.map(&mut mapper)
}

/// DreamerV3 World Model: Symlog Encoder + LayerNorm-GRU RSSM + Symlog Decoder + Two-Hot Reward + Continue.
#[derive(Module, Debug)]
pub struct WorldModel {
  pub enc_fc1: Linear,
  pub enc_ln1: LayerNorm,
  pub enc_fc2: Linear,
  pub enc_ln2: LayerNorm,
  // LayerNorm-GRU recurrent cell: Linear(d_h + d_z + d_a -> 3 * d_h) + LayerNorm
  pub gru_fc: Linear,
  pub gru_ln: LayerNorm,
  // Prior head: h_t -> [C * K]
  pub prior_fc1: Linear,
  pub prior_ln1: LayerNorm,
  pub prior_fc2: Linear,
  // Posterior head: [h_t, enc_t] -> [C * K]
  pub post_fc1: Linear,
  pub post_ln1: LayerNorm,
  pub post_fc2: Linear,
  // Symlog Observation Decoder: [h_t, z_t] -> obs_dim
  pub dec_fc1: Linear,
  pub dec_ln1: LayerNorm,
  pub dec_fc2: Linear,
  // Two-Hot Reward Predictor: [h_t, z_t] -> NUM_BINS
  pub rew_fc1: Linear,
  pub rew_ln1: LayerNorm,
  pub rew_fc2: Linear,
  // Continue Predictor: [h_t, z_t] -> 1 logit
  pub cont_fc1: Linear,
  pub cont_ln1: LayerNorm,
  pub cont_fc2: Linear,
  // Structural constants
  pub d_h: usize,
  pub num_cats: usize,
  pub num_classes: usize,
  pub d_z: usize,
  pub d_feat: usize,
  pub unimix: f32,
}

impl WorldModel {
  pub fn new(
    obs_dim: usize,
    act_dim: usize,
    d_h: usize,
    num_cats: usize,
    num_classes: usize,
    hidden: usize,
    device: &Device,
  ) -> Self {
    let d_z = num_cats * num_classes;
    let d_feat = d_h + d_z;
    Self {
      enc_fc1: LinearConfig::new(obs_dim, hidden).init(device),
      enc_ln1: LayerNormConfig::new(hidden).init(device),
      enc_fc2: LinearConfig::new(hidden, hidden).init(device),
      enc_ln2: LayerNormConfig::new(hidden).init(device),
      gru_fc: LinearConfig::new(d_h + d_z + act_dim, 3 * d_h).init(device),
      gru_ln: LayerNormConfig::new(3 * d_h).init(device),
      prior_fc1: LinearConfig::new(d_h, hidden).init(device),
      prior_ln1: LayerNormConfig::new(hidden).init(device),
      prior_fc2: LinearConfig::new(hidden, d_z).init(device),
      post_fc1: LinearConfig::new(d_h + hidden, hidden).init(device),
      post_ln1: LayerNormConfig::new(hidden).init(device),
      post_fc2: LinearConfig::new(hidden, d_z).init(device),
      dec_fc1: LinearConfig::new(d_feat, hidden).init(device),
      dec_ln1: LayerNormConfig::new(hidden).init(device),
      dec_fc2: LinearConfig::new(hidden, obs_dim).init(device),
      rew_fc1: LinearConfig::new(d_feat, hidden).init(device),
      rew_ln1: LayerNormConfig::new(hidden).init(device),
      rew_fc2: LinearConfig::new(hidden, NUM_BINS).init(device),
      cont_fc1: LinearConfig::new(d_feat, hidden).init(device),
      cont_ln1: LayerNormConfig::new(hidden).init(device),
      cont_fc2: LinearConfig::new(hidden, 1).init(device),
      d_h,
      num_cats,
      num_classes,
      d_z,
      d_feat,
      unimix: 0.01,
    }
  }

  pub fn encode(&self, obs: Tensor<2>) -> Tensor<2> {
    let x = symlog(obs);
    let h = silu(self.enc_ln1.forward(self.enc_fc1.forward(x)));
    silu(self.enc_ln2.forward(self.enc_fc2.forward(h)))
  }

  /// DreamerV3 LayerNorm-GRU recurrent step with update-gate `-1.0` bias.
  pub fn det_step(&self, h: Tensor<2>, z_flat: Tensor<2>, action: Tensor<2>) -> Tensor<2> {
    let b = h.dims()[0];
    let inp = Tensor::cat(vec![h.clone(), z_flat, action], 1);
    let gates = self.gru_ln.forward(self.gru_fc.forward(inp));
    let reset = gates.clone().slice([0..b, 0..self.d_h]);
    let cand = gates.clone().slice([0..b, self.d_h..(2 * self.d_h)]);
    let update = gates.slice([0..b, (2 * self.d_h)..(3 * self.d_h)]);

    let r = sigmoid(reset);
    let c = (r * cand).tanh();
    let u = sigmoid(update - 1.0);
    u.clone() * c + (u * -1.0 + 1.0) * h
  }

  pub fn prior_probs(&self, h: Tensor<2>) -> Tensor<3> {
    let b = h.dims()[0];
    let x = silu(self.prior_ln1.forward(self.prior_fc1.forward(h)));
    let logits = self.prior_fc2.forward(x).reshape([b, self.num_cats, self.num_classes]);
    unimix_probs(logits, self.unimix)
  }

  pub fn post_probs(&self, h: Tensor<2>, enc: Tensor<2>) -> Tensor<3> {
    let b = h.dims()[0];
    let inp = Tensor::cat(vec![h, enc], 1);
    let x = silu(self.post_ln1.forward(self.post_fc1.forward(inp)));
    let logits = self.post_fc2.forward(x).reshape([b, self.num_cats, self.num_classes]);
    unimix_probs(logits, self.unimix)
  }

  pub fn decode_obs_symlog(&self, feat: Tensor<2>) -> Tensor<2> {
    let x = silu(self.dec_ln1.forward(self.dec_fc1.forward(feat)));
    self.dec_fc2.forward(x)
  }

  pub fn reward_logits(&self, feat: Tensor<2>) -> Tensor<2> {
    let x = silu(self.rew_ln1.forward(self.rew_fc1.forward(feat)));
    self.rew_fc2.forward(x)
  }

  pub fn continue_logit(&self, feat: Tensor<2>) -> Tensor<1> {
    let b = feat.dims()[0];
    let x = silu(self.cont_ln1.forward(self.cont_fc1.forward(feat)));
    self.cont_fc2.forward(x).reshape([b])
  }
}

/// DreamerV3 Latent Actor operating directly on RSSM features `[h_t, z_t]`.
#[derive(Module, Debug)]
pub struct DreamerActor {
  pub fc1: Linear,
  pub ln1: LayerNorm,
  pub fc2: Linear,
  pub ln2: LayerNorm,
  pub out_head: Linear,
  pub act_dim: usize,
  pub is_discrete: bool,
  pub act_scale: f32,
}

impl DreamerActor {
  pub fn new(
    d_feat: usize,
    hidden: usize,
    action_kind: ActionKind,
    act_scale: f32,
    device: &Device,
  ) -> Self {
    let (act_dim, is_discrete, out_dim) = match action_kind {
      ActionKind::Discrete(n) => (n, true, n),
      ActionKind::Continuous(n) => (n, false, 2 * n),
    };
    Self {
      fc1: LinearConfig::new(d_feat, hidden).init(device),
      ln1: LayerNormConfig::new(hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      ln2: LayerNormConfig::new(hidden).init(device),
      out_head: LinearConfig::new(hidden, out_dim).init(device),
      act_dim,
      is_discrete,
      act_scale,
    }
  }

  pub fn raw_output(&self, feat: Tensor<2>) -> Tensor<2> {
    let h = silu(self.ln1.forward(self.fc1.forward(feat)));
    let h = silu(self.ln2.forward(self.fc2.forward(h)));
    self.out_head.forward(h)
  }

  /// Samples a discrete action (ST one-hot for RSSM input, log_prob & entropy for Reinforce).
  pub fn sample_discrete(
    &self,
    feat: Tensor<2>,
    rng: &mut Rng,
    override_idx: Option<&[usize]>,
  ) -> Result<(Tensor<2>, Tensor<1>, Tensor<1>), String> {
    let b = feat.dims()[0];
    let device = feat.device();
    let logits = self.raw_output(feat);
    let probs = softmax(logits, 1) * 0.99 + (0.01 / (self.act_dim as f32));
    let log_p_all = (probs.clone() + 1e-8).log();
    let entropy = -(probs.clone() * log_p_all.clone()).sum_dim(1).reshape([b]);

    let p_host = probs
      .clone()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("read actor probs: {e:?}"))?;
    let mut oh = vec![0.0f32; b * self.act_dim];
    for i in 0..b {
      let s = i * self.act_dim;
      let idx = if let Some(ov) = override_idx {
        ov.get(i).copied().unwrap_or(0).min(self.act_dim - 1)
      } else {
        rng.sample_categorical(&p_host[s..s + self.act_dim])
      };
      oh[s + idx] = 1.0;
    }
    let hard = Tensor::<2>::from_data(TensorData::new(oh, [b, self.act_dim]), &device);
    let log_prob = (hard.clone() * log_p_all).sum_dim(1).reshape([b]);
    Ok((hard, log_prob, entropy))
  }

  /// Reparameterized continuous action (`a = act_scale * tanh(mu + std * eps)`) for dynamics backprop.
  pub fn sample_continuous(
    &self,
    feat: Tensor<2>,
    rng: &mut Rng,
    override_eps: Option<&[f32]>,
  ) -> Result<(Tensor<2>, Tensor<1>), String> {
    let b = feat.dims()[0];
    let device = feat.device();
    let raw = self.raw_output(feat);
    let mu = raw.clone().slice([0..b, 0..self.act_dim]);
    let raw_std = raw.slice([0..b, self.act_dim..(2 * self.act_dim)]);
    let std = sigmoid(raw_std) * 0.7 + 0.1;

    let eps_vec: Vec<f32> = if let Some(ov) = override_eps {
      ov.to_vec()
    } else {
      (0..(b * self.act_dim)).map(|_| rng.next_normal_f64() as f32).collect()
    };
    let eps = Tensor::<2>::from_data(TensorData::new(eps_vec, [b, self.act_dim]), &device);
    let u = mu + std.clone() * eps;
    let action = u.tanh() * self.act_scale;
    // Gaussian entropy proxy `0.5 * ln(2*pi*e*std^2)` summed over action dims
    let entropy = (std.log() + 0.5 * (2.0 * std::f32::consts::PI * std::f32::consts::E).ln())
      .sum_dim(1)
      .reshape([b]);
    Ok((action, entropy))
  }

  /// Deterministic evaluation action from RSSM feature `[1, d_feat]`.
  pub fn eval_action(&self, feat: Tensor<2>) -> Result<Vec<f32>, String> {
    let raw = self.raw_output(feat);
    let vals =
      raw.into_data().try_to_vec::<f32>().map_err(|e| format!("read eval action: {e:?}"))?;
    if self.is_discrete {
      let best =
        vals.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
      let mut oh = vec![0.0f32; self.act_dim];
      oh[best] = 1.0;
      Ok(oh)
    } else {
      Ok(vals[..self.act_dim].iter().map(|&m| m.tanh() * self.act_scale).collect())
    }
  }
}

/// DreamerV3 Two-Hot Value Critic (`feat -> [B, NUM_BINS]` logits).
#[derive(Module, Debug)]
pub struct DreamerCritic {
  pub fc1: Linear,
  pub ln1: LayerNorm,
  pub fc2: Linear,
  pub ln2: LayerNorm,
  pub out_head: Linear,
}

impl DreamerCritic {
  pub fn new(d_feat: usize, hidden: usize, device: &Device) -> Self {
    Self {
      fc1: LinearConfig::new(d_feat, hidden).init(device),
      ln1: LayerNormConfig::new(hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      ln2: LayerNormConfig::new(hidden).init(device),
      out_head: LinearConfig::new(hidden, NUM_BINS).init(device),
    }
  }

  pub fn forward_logits(&self, feat: Tensor<2>) -> Tensor<2> {
    let h = silu(self.ln1.forward(self.fc1.forward(feat)));
    let h = silu(self.ln2.forward(self.fc2.forward(h)));
    self.out_head.forward(h)
  }
}

/// DreamerV3 EMA Percentile Return Scale (`S = max(1.0, EMA(P_95 - P_5))`).
#[derive(Debug, Clone)]
pub struct ReturnNormalizer {
  pub decay: f32,
  pub lo: f32,
  pub hi: f32,
  initialized: bool,
}

impl ReturnNormalizer {
  pub fn new(decay: f32) -> Self {
    Self { decay, lo: 0.0, hi: 1.0, initialized: false }
  }

  pub fn update(&mut self, values: &[f32]) -> f32 {
    if values.is_empty() {
      return 1.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    let p05 = sorted[((n - 1) as f32 * 0.05).round() as usize];
    let p95 = sorted[((n - 1) as f32 * 0.95).round() as usize];
    if !self.initialized {
      self.lo = p05;
      self.hi = p95;
      self.initialized = true;
    } else {
      self.lo = self.decay * self.lo + (1.0 - self.decay) * p05;
      self.hi = self.decay * self.hi + (1.0 - self.decay) * p95;
    }
    (self.hi - self.lo).max(1.0)
  }

  pub fn scale(&self) -> f32 {
    (self.hi - self.lo).max(1.0)
  }
}

/// Computes DreamerV3 $\lambda$-Returns backwards across horizon $H$:
/// `G_t = r_t + gamma * c_t * ((1 - lambda) * V_{t+1} + lambda * G_{t+1})`.
pub fn compute_lambda_returns(
  rewards: &[Tensor<1>],
  values: &[Tensor<1>],
  conts: &[Tensor<1>],
  gamma: f32,
  lambda: f32,
) -> Vec<Tensor<1>> {
  let h = rewards.len();
  let mut returns: Vec<Option<Tensor<1>>> = vec![None; h];
  let mut next_ret = values[h].clone();
  for t in (0..h).rev() {
    let blend = values[t + 1].clone() * (1.0 - lambda) + next_ret * lambda;
    let ret_t = rewards[t].clone() + conts[t].clone() * gamma * blend;
    next_ret = ret_t.clone();
    returns[t] = Some(ret_t);
  }
  returns.into_iter().flatten().collect()
}

/// World Model optimization hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct WmLossConfig {
  pub lr: f64,
  pub beta_dyn: f32,
  pub beta_rep: f32,
  pub cont_weight: f32,
  pub free_nats: f32,
}

/// Phase 1 output: scalar metrics + detached starting latent states `(start_h, start_z)`.
pub struct WmStepOutput {
  pub wm: WorldModel,
  pub recon_loss: f32,
  pub reward_loss: f32,
  pub kl_dyn: f32,
  pub start_h: Tensor<2>,
  pub start_z: Tensor<2>,
}

/// Phase 1: Sequence-chunk RSSM unroll + World Model ELBO update (KL Balancing + Free Bits).
pub fn train_world_model_step(
  mut wm: WorldModel,
  wm_opt: &mut ModuleOptimizer,
  batch: &SeqBatch,
  cfg: WmLossConfig,
  device: &Device,
  rng: &mut Rng,
) -> Result<WmStepOutput, String> {
  let b = batch.batch_size;
  let t_len = batch.seq_len;
  let obs_dim = batch.obs_dim;
  let act_dim = batch.act_dim;

  let mut h = Tensor::<2>::zeros([b, wm.d_h], device);
  let mut z_flat = Tensor::<2>::zeros([b, wm.d_z], device);

  let mut recon_acc: Option<Tensor<1>> = None;
  let mut rew_acc: Option<Tensor<1>> = None;
  let mut cont_acc: Option<Tensor<1>> = None;
  let mut kl_dyn_acc: Option<Tensor<1>> = None;
  let mut kl_rep_acc: Option<Tensor<1>> = None;

  let mut start_hs = Vec::with_capacity(t_len);
  let mut start_zs = Vec::with_capacity(t_len);

  for t in 0..t_len {
    let mut obs_t_vec = Vec::with_capacity(b * obs_dim);
    let mut act_t_vec = Vec::with_capacity(b * act_dim);
    let mut rew_t_vec = Vec::with_capacity(b);
    let mut cont_t_vec = Vec::with_capacity(b);
    let mut keep_vec = Vec::with_capacity(b);

    for bi in 0..b {
      let step_idx = bi * t_len + t;
      let o_s = step_idx * obs_dim;
      let a_s = step_idx * act_dim;
      obs_t_vec.extend_from_slice(&batch.obs[o_s..o_s + obs_dim]);
      act_t_vec.extend_from_slice(&batch.prev_actions[a_s..a_s + act_dim]);
      rew_t_vec.push(batch.rewards[step_idx]);
      cont_t_vec.push(batch.conts[step_idx]);
      keep_vec.push(if batch.is_first[step_idx] { 0.0f32 } else { 1.0f32 });
    }

    let keep = Tensor::<2>::from_data(TensorData::new(keep_vec, [b, 1]), device);
    h = h * keep.clone();
    z_flat = z_flat * keep.clone();
    let act_t = Tensor::<2>::from_data(TensorData::new(act_t_vec, [b, act_dim]), device) * keep;
    let obs_t = Tensor::<2>::from_data(TensorData::new(obs_t_vec, [b, obs_dim]), device);
    let rew_t = Tensor::<1>::from_data(TensorData::new(rew_t_vec, [b]), device);
    let cont_t = Tensor::<1>::from_data(TensorData::new(cont_t_vec, [b]), device);

    h = wm.det_step(h, z_flat, act_t);
    let prior_p = wm.prior_probs(h.clone());
    let enc_t = wm.encode(obs_t.clone());
    let post_p = wm.post_probs(h.clone(), enc_t);
    let (z_st, _) = sample_st_categorical(post_p.clone(), rng, None)?;
    z_flat = z_st.reshape([b, wm.d_z]);

    let feat = Tensor::cat(vec![h.clone(), z_flat.clone()], 1);
    let obs_pred = wm.decode_obs_symlog(feat.clone());
    let recon_t = (obs_pred - symlog(obs_t)).powf_scalar(2.0).sum_dim(1).mean();
    let rew_t_loss = twohot_loss(wm.reward_logits(feat.clone()), rew_t);
    let cont_t_loss = bce_with_logits(wm.continue_logit(feat), cont_t);
    let (kl_d_t, kl_r_t) = kl_balancing_loss(post_p, prior_p, cfg.free_nats);

    recon_acc = Some(match recon_acc {
      Some(a) => a + recon_t,
      None => recon_t,
    });
    rew_acc = Some(match rew_acc {
      Some(a) => a + rew_t_loss,
      None => rew_t_loss,
    });
    cont_acc = Some(match cont_acc {
      Some(a) => a + cont_t_loss,
      None => cont_t_loss,
    });
    kl_dyn_acc = Some(match kl_dyn_acc {
      Some(a) => a + kl_d_t,
      None => kl_d_t,
    });
    kl_rep_acc = Some(match kl_rep_acc {
      Some(a) => a + kl_r_t,
      None => kl_r_t,
    });

    start_hs.push(h.clone().detach());
    start_zs.push(z_flat.clone().detach());
  }

  let inv_t = 1.0 / (t_len as f32);
  let recon = recon_acc.ok_or("empty recon")? * inv_t;
  let rew = rew_acc.ok_or("empty rew")? * inv_t;
  let cont = cont_acc.ok_or("empty cont")? * inv_t;
  let kl_dyn = kl_dyn_acc.ok_or("empty kl_dyn")? * inv_t;
  let kl_rep = kl_rep_acc.ok_or("empty kl_rep")? * inv_t;

  let total = recon.clone()
    + rew.clone()
    + cont * cfg.cont_weight
    + kl_dyn.clone() * cfg.beta_dyn
    + kl_rep * cfg.beta_rep;

  let read_s = |t: Tensor<1>| -> Result<f32, String> {
    t.into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("read scalar: {e:?}"))
      .map(|v| v.first().copied().unwrap_or(0.0))
  };
  let recon_val = read_s(recon)?;
  let rew_val = read_s(rew)?;
  let kld_val = read_s(kl_dyn)?;

  let grads = total.backward();
  let mut grads_params = GradientsParams::from_grads(grads, &wm);
  let _ = clip_grad_norm_global(&wm, &mut grads_params, 100.0);
  wm = wm_opt.step(cfg.lr, wm, grads_params);

  // Keep the second half of each sequence chunk so imagination starts from warmed-up RSSM states
  // (after GRU `h_t` has inferred latent velocity from multiple real observations).
  let warm_idx = t_len / 2;
  let start_h = Tensor::cat(start_hs.split_off(warm_idx), 0);
  let start_z = Tensor::cat(start_zs.split_off(warm_idx), 0);
  Ok(WmStepOutput {
    wm,
    recon_loss: recon_val,
    reward_loss: rew_val,
    kl_dyn: kld_val,
    start_h,
    start_z,
  })
}

/// Phase 2: Latent Imagination Actor-Critic update with frozen `wm.clone().no_grad()`.
#[derive(Debug, Clone)]
pub struct ImaginationConfig {
  pub horizon: usize,
  pub gamma: f32,
  pub lambda: f32,
  pub entropy_coef: f32,
  pub actor_lr: f64,
  pub critic_lr: f64,
  pub slow_critic_tau: f32,
}

/// Mutable Actor-Critic module + optimizer bundle for latent imagination updates.
pub struct AcBundle {
  pub actor: DreamerActor,
  pub critic: DreamerCritic,
  pub slow_critic: DreamerCritic,
  pub actor_opt: ModuleOptimizer,
  pub critic_opt: ModuleOptimizer,
  pub ret_norm: ReturnNormalizer,
}

pub fn train_imagination_ac_step(
  wm: &WorldModel,
  ac: &mut AcBundle,
  start_h: Tensor<2>,
  start_z: Tensor<2>,
  cfg: &ImaginationConfig,
  bins: &Tensor<1>,
  rng: &mut Rng,
) -> Result<(), String> {
  // Freeze World Model parameters via `fork` + `no_grad` so lazy Params are never shared with
  // the trainable module while still preserving differentiability w.r.t. action inputs!
  let dev = start_h.device();
  let frozen_wm = wm.clone().fork(&dev).no_grad();
  let frozen_critic = ac.critic.clone().fork(&dev).no_grad();
  let b_img = start_h.dims()[0];
  let horizon = cfg.horizon;

  let mut h = start_h.detach();
  let mut z = start_z.detach();

  let mut feats = Vec::with_capacity(horizon + 1);
  let mut log_probs = Vec::with_capacity(horizon);
  let mut entropies = Vec::with_capacity(horizon);
  let mut imag_rewards = Vec::with_capacity(horizon);
  let mut imag_conts = Vec::with_capacity(horizon);

  for _ in 0..horizon {
    let feat = Tensor::cat(vec![h.clone(), z.clone()], 1);
    feats.push(feat.clone());
    let (action, maybe_lp, ent) = if ac.actor.is_discrete {
      let (a, lp, e) = ac.actor.sample_discrete(feat.detach(), rng, None)?;
      (a, Some(lp), e)
    } else {
      let (a, e) = ac.actor.sample_continuous(feat, rng, None)?;
      (a, None, e)
    };
    if let Some(lp) = maybe_lp {
      log_probs.push(lp);
    }
    entropies.push(ent);

    h = frozen_wm.det_step(h, z, action);
    let prior_p = frozen_wm.prior_probs(h.clone());
    let (z_st, _) = sample_st_categorical(prior_p, rng, None)?;
    z = z_st.reshape([b_img, frozen_wm.d_z]);

    let next_feat = Tensor::cat(vec![h.clone(), z.clone()], 1);
    let rew = twohot_decode(frozen_wm.reward_logits(next_feat.clone()), bins);
    let cont = sigmoid(frozen_wm.continue_logit(next_feat));
    imag_rewards.push(rew);
    imag_conts.push(cont);
  }
  feats.push(Tensor::cat(vec![h, z], 1));

  // Predict critic values along the imagined trajectory using frozen critic for actor step
  let mut frozen_vals = Vec::with_capacity(horizon + 1);
  for f in &feats {
    frozen_vals.push(twohot_decode(frozen_critic.forward_logits(f.clone()), bins));
  }

  let lambda_rets =
    compute_lambda_returns(&imag_rewards, &frozen_vals, &imag_conts, cfg.gamma, cfg.lambda);

  // Update EMA percentile return scale from detached lambda returns
  let mut flat_rets = Vec::with_capacity(horizon * b_img);
  for r in &lambda_rets {
    let v = r
      .clone()
      .detach()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("read lambda ret: {e:?}"))?;
    flat_rets.extend_from_slice(&v);
  }
  let scale = ac.ret_norm.update(&flat_rets);

  // Compute cumulative discount weights along imagined horizon: w_0 = 1, w_{t+1} = w_t * gamma * c_t
  let device = feats[0].device();
  let mut weights = Vec::with_capacity(horizon);
  let mut w = Tensor::<1>::ones([b_img], &device);
  for c in &imag_conts {
    weights.push(w.clone().detach());
    w = w * c.clone().detach() * cfg.gamma;
  }

  // --- Actor Update ---
  let mut actor_loss_acc: Option<Tensor<1>> = None;
  for t in 0..horizon {
    let step_loss = if ac.actor.is_discrete {
      let adv = (lambda_rets[t].clone() - frozen_vals[t].clone()).detach() / scale;
      let pg = -(log_probs[t].clone() * adv);
      (weights[t].clone() * (pg - entropies[t].clone() * cfg.entropy_coef)).mean()
    } else {
      let obj = -(lambda_rets[t].clone() / scale) - entropies[t].clone() * cfg.entropy_coef;
      (weights[t].clone() * obj).mean()
    };
    actor_loss_acc = Some(match actor_loss_acc {
      Some(a) => a + step_loss,
      None => step_loss,
    });
  }
  let actor_loss_t = actor_loss_acc.ok_or("empty actor loss")? * (1.0 / (horizon as f32));
  let a_grads = actor_loss_t.backward();
  let mut a_gp = GradientsParams::from_grads(a_grads, &ac.actor);
  let _ = clip_grad_norm_global(&ac.actor, &mut a_gp, 100.0);
  ac.actor = ac.actor_opt.step(cfg.actor_lr, ac.actor.clone(), a_gp);

  // --- Critic Update (Two-Hot distribution regression onto detached lambda-returns + slow EMA reg) ---
  let mut critic_loss_acc: Option<Tensor<1>> = None;
  for t in 0..horizon {
    let f_det = feats[t].clone().detach();
    let logits = ac.critic.forward_logits(f_det.clone());
    let target_ret = lambda_rets[t].clone().detach();
    let l_ret = twohot_loss(logits.clone(), target_ret);
    let slow_val = twohot_decode(ac.slow_critic.forward_logits(f_det).detach(), bins);
    let l_slow = twohot_loss(logits, slow_val);
    let step_c = l_ret + l_slow * 0.2;
    critic_loss_acc = Some(match critic_loss_acc {
      Some(a) => a + step_c,
      None => step_c,
    });
  }
  let critic_loss_t = critic_loss_acc.ok_or("empty critic loss")? * (1.0 / (horizon as f32));
  let c_grads = critic_loss_t.backward();
  let mut c_gp = GradientsParams::from_grads(c_grads, &ac.critic);
  let _ = clip_grad_norm_global(&ac.critic, &mut c_gp, 100.0);
  ac.critic = ac.critic_opt.step(cfg.critic_lr, ac.critic.clone(), c_gp);
  ac.slow_critic = polyak_update(&ac.critic, ac.slow_critic.clone(), cfg.slow_critic_tau);
  Ok(())
}

/// Evaluates DreamerV3 agent inside `env` using recurrent RSSM online filtering `(h_t, z_t)`.
pub fn evaluate_dreamer<E: WorldEnv>(
  env: &mut E,
  wm: &WorldModel,
  actor: &DreamerActor,
  episodes: usize,
  device: &Device,
  rng: &mut Rng,
) -> Result<f32, String> {
  let eval_wm = wm.valid();
  let eval_actor = actor.valid();
  let act_dim = env.action_kind().dim();
  let obs_dim = env.obs_dim();
  let mut total_ret = 0.0f32;

  for _ in 0..episodes {
    let mut obs = env.reset_vec();
    let mut h = Tensor::<2>::zeros([1, eval_wm.d_h], device);
    let mut z = Tensor::<2>::zeros([1, eval_wm.d_z], device);
    let mut prev_act = vec![0.0f32; act_dim];
    let mut ep_ret = 0.0f32;

    loop {
      let obs_t = Tensor::<2>::from_data(TensorData::new(obs.clone(), [1, obs_dim]), device);
      let act_t = Tensor::<2>::from_data(TensorData::new(prev_act.clone(), [1, act_dim]), device);
      h = eval_wm.det_step(h, z, act_t);
      let enc = eval_wm.encode(obs_t);
      let post_p = eval_wm.post_probs(h.clone(), enc);
      // Use deterministic mode (argmax per categorical) during evaluation
      let p_host =
        post_p.into_data().try_to_vec::<f32>().map_err(|e| format!("eval post_p: {e:?}"))?;
      let mut oh = vec![0.0f32; eval_wm.d_z];
      for c in 0..eval_wm.num_cats {
        let s = c * eval_wm.num_classes;
        let best = p_host[s..s + eval_wm.num_classes]
          .iter()
          .enumerate()
          .max_by(|a, b| a.1.total_cmp(b.1))
          .map(|(i, _)| i)
          .unwrap_or(0);
        oh[s + best] = 1.0;
      }
      z = Tensor::<2>::from_data(TensorData::new(oh, [1, eval_wm.d_z]), device);
      let feat = Tensor::cat(vec![h.clone(), z.clone()], 1);
      let action = eval_actor.eval_action(feat)?;
      let _ = rng; // kept for API symmetry

      let (next_obs, reward, term, trunc) = env.step_vec(&action);
      ep_ret += reward;
      obs = next_obs;
      prev_act = action;
      if term || trunc {
        break;
      }
    }
    total_ret += ep_ret;
  }
  Ok(total_ret / (episodes.max(1) as f32))
}

/// Configuration for training DreamerV3 on a `WorldEnv`.
#[derive(Debug, Clone)]
pub struct DreamerTrainConfig {
  pub d_h: usize,
  pub num_cats: usize,
  pub num_classes: usize,
  pub hidden: usize,
  pub total_env_steps: usize,
  pub prefill_steps: usize,
  pub wm_warmup_updates: usize,
  pub train_every_steps: usize,
  pub train_updates_per_round: usize,
  pub batch_size: usize,
  pub seq_len: usize,
  pub horizon: usize,
  pub gamma: f32,
  pub lambda: f32,
  pub wm_lr: f64,
  pub actor_lr: f64,
  pub critic_lr: f64,
  pub entropy_coef: f32,
  pub cont_weight: f32,
  pub eval_every_steps: usize,
  pub eval_episodes: usize,
  pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalPoint {
  pub env_steps: usize,
  pub eval_return: f32,
  pub recon_loss: f32,
  pub reward_loss: f32,
  pub kl_dyn: f32,
  pub return_scale: f32,
  pub elapsed_secs: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DreamerEnvReport {
  pub env_name: String,
  pub random_baseline: f32,
  pub total_env_steps: usize,
  pub peak_return: f32,
  pub final_return: f32,
  pub wall_secs: f32,
  pub curve: Vec<EvalPoint>,
}

/// Collects one complete episode under random or RSSM-filtered DreamerV3 policy.
fn collect_episode<E: WorldEnv>(
  env: &mut E,
  wm: Option<&WorldModel>,
  actor: Option<&DreamerActor>,
  device: &Device,
  rng: &mut Rng,
) -> Result<(Vec<SeqStep>, usize), String> {
  let obs_dim = env.obs_dim();
  let act_kind = env.action_kind();
  let act_dim = act_kind.dim();
  let act_scale = env.act_scale();

  let mut obs = env.reset_vec();
  let mut steps = Vec::new();
  let mut prev_act = vec![0.0f32; act_dim];
  steps.push(SeqStep {
    obs: obs.clone(),
    prev_action: prev_act.clone(),
    reward: 0.0,
    cont: 1.0,
    is_first: true,
  });

  let mut h_opt = wm.map(|m| Tensor::<2>::zeros([1, m.d_h], device));
  let mut z_opt = wm.map(|m| Tensor::<2>::zeros([1, m.d_z], device));
  let mut env_steps = 0usize;

  loop {
    let action =
      if let (Some(w), Some(a), Some(h), Some(z)) = (wm, actor, h_opt.take(), z_opt.take()) {
        let obs_t = Tensor::<2>::from_data(TensorData::new(obs.clone(), [1, obs_dim]), device);
        let act_t = Tensor::<2>::from_data(TensorData::new(prev_act.clone(), [1, act_dim]), device);
        let h_next = w.det_step(h, z, act_t);
        let enc = w.encode(obs_t);
        let post_p = w.post_probs(h_next.clone(), enc);
        let (z_st, _) = sample_st_categorical(post_p, rng, None)?;
        let z_next = z_st.reshape([1, w.d_z]);
        let feat = Tensor::cat(vec![h_next.clone(), z_next.clone()], 1);
        h_opt = Some(h_next);
        z_opt = Some(z_next);
        match act_kind {
          ActionKind::Discrete(_) => {
            let (act_t, _, _) = a.sample_discrete(feat, rng, None)?;
            act_t.into_data().try_to_vec::<f32>().map_err(|e| format!("act vec: {e:?}"))?
          }
          ActionKind::Continuous(_) => {
            let (act_t, _) = a.sample_continuous(feat, rng, None)?;
            act_t.into_data().try_to_vec::<f32>().map_err(|e| format!("act vec: {e:?}"))?
          }
        }
      } else {
        match act_kind {
          ActionKind::Discrete(n) => {
            let mut oh = vec![0.0f32; n];
            oh[rng.gen_range_usize(n)] = 1.0;
            oh
          }
          ActionKind::Continuous(n) => {
            (0..n).map(|_| rng.uniform_f64(-act_scale as f64, act_scale as f64) as f32).collect()
          }
        }
      };

    let (next_obs, reward, term, trunc) = env.step_vec(&action);
    env_steps += 1;
    steps.push(SeqStep {
      obs: next_obs.clone(),
      prev_action: action.clone(),
      reward,
      cont: if term { 0.0 } else { 1.0 },
      is_first: false,
    });
    obs = next_obs;
    prev_act = action;
    if term || trunc {
      break;
    }
  }
  Ok((steps, env_steps))
}

/// Trains DreamerV3 end-to-end on `env` and returns structured evaluation curve & summary.
pub fn train_dreamerv3<E: WorldEnv + Clone>(
  train_env: &mut E,
  eval_env: &mut E,
  cfg: &DreamerTrainConfig,
) -> Result<DreamerEnvReport, String> {
  let train_device = Device::flex().autodiff();
  let eval_device = Device::flex();
  let mut rng = Rng::from_seed(cfg.seed);

  let obs_dim = train_env.obs_dim();
  let act_kind = train_env.action_kind();
  let act_dim = act_kind.dim();

  // Measure random baseline on eval_env
  let mut rand_sum = 0.0f32;
  for _ in 0..cfg.eval_episodes {
    let _ = eval_env.reset_vec();
    let mut ep_r = 0.0f32;
    loop {
      let a = match act_kind {
        ActionKind::Discrete(n) => {
          let mut oh = vec![0.0f32; n];
          oh[rng.gen_range_usize(n)] = 1.0;
          oh
        }
        ActionKind::Continuous(n) => {
          let s = eval_env.act_scale() as f64;
          (0..n).map(|_| rng.uniform_f64(-s, s) as f32).collect()
        }
      };
      let (_, r, term, trunc) = eval_env.step_vec(&a);
      ep_r += r;
      if term || trunc {
        break;
      }
    }
    rand_sum += ep_r;
  }
  let random_baseline = rand_sum / (cfg.eval_episodes.max(1) as f32);

  let mut wm = WorldModel::new(
    obs_dim,
    act_dim,
    cfg.d_h,
    cfg.num_cats,
    cfg.num_classes,
    cfg.hidden,
    &train_device,
  );
  let critic = DreamerCritic::new(wm.d_feat, cfg.hidden, &train_device).materialize();
  let mut ac = AcBundle {
    actor: DreamerActor::new(wm.d_feat, cfg.hidden, act_kind, train_env.act_scale(), &train_device)
      .materialize(),
    slow_critic: critic.clone().fork(&train_device).no_grad(),
    critic,
    actor_opt: AdamConfig::new().with_epsilon(1e-8).init(),
    critic_opt: AdamConfig::new().with_epsilon(1e-8).init(),
    ret_norm: ReturnNormalizer::new(0.99),
  };
  let mut wm_opt = AdamConfig::new().with_epsilon(1e-8).init();
  let bins = make_twohot_bins(&train_device);
  let wm_loss_cfg = WmLossConfig {
    lr: cfg.wm_lr,
    beta_dyn: 0.5,
    beta_rep: 0.1,
    cont_weight: cfg.cont_weight,
    free_nats: 1.0,
  };

  let mut buffer = EpisodeSequenceBuffer::new(cfg.total_env_steps * 2 + 1000, obs_dim, act_dim);
  let start_time = Instant::now();
  let mut env_steps = 0usize;
  let mut next_train_step = cfg.prefill_steps;
  let mut next_eval_step = cfg.eval_every_steps;
  let mut wm_warmed = false;

  let mut last_recon = 0.0f32;
  let mut last_rew = 0.0f32;
  let mut last_kl = 0.0f32;

  let mut curve = vec![EvalPoint {
    env_steps: 0,
    eval_return: random_baseline,
    recon_loss: 0.0,
    reward_loss: 0.0,
    kl_dyn: 0.0,
    return_scale: 1.0,
    elapsed_secs: 0.0,
  }];

  let imag_cfg = ImaginationConfig {
    horizon: cfg.horizon,
    gamma: cfg.gamma,
    lambda: cfg.lambda,
    entropy_coef: cfg.entropy_coef,
    actor_lr: cfg.actor_lr,
    critic_lr: cfg.critic_lr,
    slow_critic_tau: 0.05,
  };

  while env_steps < cfg.total_env_steps {
    let (ep, steps_n) = if env_steps < cfg.prefill_steps {
      collect_episode(train_env, None, None, &eval_device, &mut rng)?
    } else {
      let w_eval = wm.valid();
      let a_eval = ac.actor.valid();
      collect_episode(train_env, Some(&w_eval), Some(&a_eval), &eval_device, &mut rng)?
    };
    buffer.push_episode(ep);
    env_steps += steps_n;

    if env_steps >= next_train_step && buffer.total_steps() >= cfg.seq_len {
      if !wm_warmed {
        for _ in 0..cfg.wm_warmup_updates {
          let chunk = buffer.sample_chunks(cfg.batch_size, cfg.seq_len, &mut rng)?;
          let wm_out =
            train_world_model_step(wm, &mut wm_opt, &chunk, wm_loss_cfg, &train_device, &mut rng)?;
          wm = wm_out.wm;
          last_recon = wm_out.recon_loss;
          last_rew = wm_out.reward_loss;
          last_kl = wm_out.kl_dyn;
        }
        wm_warmed = true;
      }
      for _ in 0..cfg.train_updates_per_round {
        let chunk = buffer.sample_chunks(cfg.batch_size, cfg.seq_len, &mut rng)?;
        let wm_out =
          train_world_model_step(wm, &mut wm_opt, &chunk, wm_loss_cfg, &train_device, &mut rng)?;
        wm = wm_out.wm;
        last_recon = wm_out.recon_loss;
        last_rew = wm_out.reward_loss;
        last_kl = wm_out.kl_dyn;

        let total_starts = wm_out.start_h.dims()[0];
        let imag_b = total_starts.min(64);
        let sh = wm_out.start_h.slice([0..imag_b, 0..wm.d_h]);
        let sz = wm_out.start_z.slice([0..imag_b, 0..wm.d_z]);

        train_imagination_ac_step(&wm, &mut ac, sh, sz, &imag_cfg, &bins, &mut rng)?;
      }
      next_train_step = env_steps + cfg.train_every_steps;
    }

    if env_steps >= next_eval_step || env_steps >= cfg.total_env_steps {
      let eval_ret =
        evaluate_dreamer(eval_env, &wm, &ac.actor, cfg.eval_episodes, &eval_device, &mut rng)?;
      curve.push(EvalPoint {
        env_steps,
        eval_return: eval_ret,
        recon_loss: last_recon,
        reward_loss: last_rew,
        kl_dyn: last_kl,
        return_scale: ac.ret_norm.scale(),
        elapsed_secs: start_time.elapsed().as_secs_f32(),
      });
      next_eval_step = env_steps + cfg.eval_every_steps;
    }
  }

  let peak_return = curve.iter().map(|p| p.eval_return).fold(f32::NEG_INFINITY, f32::max);
  let final_return = curve.last().map(|p| p.eval_return).unwrap_or(random_baseline);
  Ok(DreamerEnvReport {
    env_name: train_env.name().to_string(),
    random_baseline,
    total_env_steps: env_steps,
    peak_return,
    final_return,
    wall_secs: start_time.elapsed().as_secs_f32(),
    curve,
  })
}

/// Memoryless feed-forward REINFORCE/A2C baseline on `VelocityBlindCartPole-POMDP`
/// to quantitatively demonstrate why recurrent RSSM state `h_t` is essential under partial observability.
#[derive(Module, Debug)]
struct MemorylessPolicy {
  fc1: Linear,
  fc2: Linear,
}

#[derive(Debug, Clone, Serialize)]
pub struct PomdpMemorylessBaseline {
  pub env_name: String,
  pub total_env_steps: usize,
  pub peak_return: f32,
  pub final_return: f32,
}

pub fn run_memoryless_pomdp_baseline<E: WorldEnv>(
  env: &mut E,
  eval_env: &mut E,
  total_steps: usize,
  seed: u64,
) -> Result<PomdpMemorylessBaseline, String> {
  let device = Device::flex().autodiff();
  let mut rng = Rng::from_seed(seed);
  let mut net = MemorylessPolicy {
    fc1: LinearConfig::new(env.obs_dim(), 32).init(&device),
    fc2: LinearConfig::new(32, 2).init(&device),
  };
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();

  let mut steps = 0usize;
  let mut peak = 0.0f32;
  let mut last_eval = 0.0f32;

  while steps < total_steps {
    let mut obs = env.reset_vec();
    let mut ep_obs = Vec::new();
    let mut ep_acts = Vec::new();
    let mut ep_rews = Vec::new();
    loop {
      let x = Tensor::<2>::from_data(TensorData::new(obs.clone(), [1, env.obs_dim()]), &device);
      let logits = net.fc2.forward(silu(net.fc1.forward(x)));
      let probs = softmax(logits, 1)
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("memless probs: {e:?}"))?;
      let a = rng.sample_categorical(&probs);
      let mut oh = [0.0f32; 2];
      oh[a] = 1.0;
      let (next_obs, r, term, trunc) = env.step_vec(&oh);
      ep_obs.extend_from_slice(&obs);
      ep_acts.push(a);
      ep_rews.push(r);
      obs = next_obs;
      steps += 1;
      if term || trunc {
        break;
      }
    }
    let t_len = ep_rews.len();
    let mut rets = vec![0.0f32; t_len];
    let mut g = 0.0f32;
    for t in (0..t_len).rev() {
      g = ep_rews[t] + 0.99 * g;
      rets[t] = g;
    }
    let mean = rets.iter().sum::<f32>() / (t_len as f32);
    let std =
      (rets.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / (t_len as f32)).sqrt().max(1e-4);
    let advs: Vec<f32> = rets.iter().map(|&v| (v - mean) / std).collect();

    let mut act_oh = vec![0.0f32; t_len * 2];
    for (t, &a) in ep_acts.iter().enumerate() {
      act_oh[t * 2 + a] = 1.0;
    }
    let x = Tensor::<2>::from_data(TensorData::new(ep_obs, [t_len, env.obs_dim()]), &device);
    let log_p = log_softmax(net.fc2.forward(silu(net.fc1.forward(x))), 1);
    let a_t = Tensor::<2>::from_data(TensorData::new(act_oh, [t_len, 2]), &device);
    let adv_t = Tensor::<1>::from_data(TensorData::new(advs, [t_len]), &device);
    let sel_lp = (log_p * a_t).sum_dim(1).reshape([t_len]);
    let loss = -(sel_lp * adv_t).mean();
    let grads = loss.backward();
    let gp = GradientsParams::from_grads(grads, &net);
    net = opt.step(3e-3, net, gp);

    // Periodic greedy eval
    if steps >= total_steps || (steps % 1000) < 25 {
      let mut eval_sum = 0.0f32;
      for _ in 0..10 {
        let mut o = eval_env.reset_vec();
        let mut er = 0.0f32;
        loop {
          let x =
            Tensor::<2>::from_data(TensorData::new(o.clone(), [1, eval_env.obs_dim()]), &device);
          let logits = net
            .fc2
            .forward(silu(net.fc1.forward(x)))
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("memless eval: {e:?}"))?;
          let oh = if logits[1] > logits[0] { [0.0f32, 1.0] } else { [1.0f32, 0.0] };
          let (no, r, term, trunc) = eval_env.step_vec(&oh);
          er += r;
          o = no;
          if term || trunc {
            break;
          }
        }
        eval_sum += er;
      }
      last_eval = eval_sum / 10.0;
      if last_eval > peak {
        peak = last_eval;
      }
    }
  }

  Ok(PomdpMemorylessBaseline {
    env_name: env.name().to_string(),
    total_env_steps: steps,
    peak_return: peak,
    final_return: last_eval,
  })
}

/// Complete deterministic parity probe exported to `metal_metrics.json` for PyTorch `<= 1e-5` verification.
#[derive(Debug, Clone, Serialize)]
pub struct LinearDump {
  pub w: Vec<f32>,
  pub b: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerNormDump {
  pub gamma: Vec<f32>,
  pub beta: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DreamerParityProbe {
  pub batch: usize,
  pub seq_len: usize,
  pub horizon: usize,
  pub obs_dim: usize,
  pub act_dim: usize,
  pub d_h: usize,
  pub num_cats: usize,
  pub num_classes: usize,
  pub hidden: usize,
  pub num_bins: usize,
  pub bin_min: f32,
  pub bin_max: f32,
  pub unimix: f32,
  pub beta_dyn: f32,
  pub beta_rep: f32,
  pub free_nats: f32,
  pub gamma: f32,
  pub lambda: f32,
  pub entropy_coef: f32,
  pub lr: f64,
  // Inputs
  pub obs: Vec<f32>,
  pub prev_actions: Vec<f32>,
  pub rewards: Vec<f32>,
  pub conts: Vec<f32>,
  pub is_first: Vec<bool>,
  pub post_indices: Vec<usize>,
  pub imag_prior_indices: Vec<usize>,
  pub imag_actor_eps: Vec<f32>,
  // World Model weights
  pub enc_fc1: LinearDump,
  pub enc_ln1: LayerNormDump,
  pub enc_fc2: LinearDump,
  pub enc_ln2: LayerNormDump,
  pub gru_fc: LinearDump,
  pub gru_ln: LayerNormDump,
  pub prior_fc1: LinearDump,
  pub prior_ln1: LayerNormDump,
  pub prior_fc2: LinearDump,
  pub post_fc1: LinearDump,
  pub post_ln1: LayerNormDump,
  pub post_fc2: LinearDump,
  pub dec_fc1: LinearDump,
  pub dec_ln1: LayerNormDump,
  pub dec_fc2: LinearDump,
  pub rew_fc1: LinearDump,
  pub rew_ln1: LayerNormDump,
  pub rew_fc2: LinearDump,
  pub cont_fc1: LinearDump,
  pub cont_ln1: LayerNormDump,
  pub cont_fc2: LinearDump,
  // Actor & Critic weights
  pub actor_fc1: LinearDump,
  pub actor_ln1: LayerNormDump,
  pub actor_fc2: LinearDump,
  pub actor_ln2: LayerNormDump,
  pub actor_out: LinearDump,
  pub critic_fc1: LinearDump,
  pub critic_ln1: LayerNormDump,
  pub critic_fc2: LinearDump,
  pub critic_ln2: LayerNormDump,
  pub critic_out: LinearDump,
  // Burn golden outputs
  pub recon_loss: f32,
  pub reward_loss: f32,
  pub cont_loss: f32,
  pub kl_dyn: f32,
  pub kl_rep: f32,
  pub wm_total_loss: f32,
  pub updated_gru_fc_w: Vec<f32>,
  pub imag_lambda_returns_t0: Vec<f32>,
  pub actor_loss: f32,
  pub critic_loss: f32,
  pub updated_actor_fc1_w: Vec<f32>,
  pub updated_critic_out_w: Vec<f32>,
}

fn dump_linear(l: &Linear) -> Result<LinearDump, String> {
  let w = l.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("lin w: {e:?}"))?;
  let b = l
    .bias
    .as_ref()
    .ok_or("missing bias")?
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("lin b: {e:?}"))?;
  Ok(LinearDump { w, b })
}

fn dump_ln(l: &LayerNorm) -> Result<LayerNormDump, String> {
  let gamma = l.gamma.val().into_data().try_to_vec::<f32>().map_err(|e| format!("ln g: {e:?}"))?;
  let beta = l
    .beta
    .as_ref()
    .ok_or("missing ln beta")?
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("ln b: {e:?}"))?;
  Ok(LayerNormDump { gamma, beta })
}

/// Runs deterministic Phase 1 (RSSM ELBO + 1-step Adam) and Phase 2 (Frozen-RSSM Imagination
/// $\lambda$-Return + Actor/Critic 1-step Adam) for PyTorch `<= 1e-5` parity verification.
pub fn run_parity_probe() -> Result<DreamerParityProbe, String> {
  let device = Device::flex().autodiff();
  let batch = 2usize;
  let seq_len = 4usize;
  let horizon = 3usize;
  let obs_dim = 3usize;
  let act_dim = 1usize;
  let d_h = 16usize;
  let num_cats = 4usize;
  let num_classes = 4usize;
  let hidden = 16usize;
  let beta_dyn = 0.5f32;
  let beta_rep = 0.1f32;
  let free_nats = 1.0f32;
  let gamma = 0.99f32;
  let lambda = 0.95f32;
  let entropy_coef = 3e-4f32;
  let lr = 1e-3f64;

  let wm = WorldModel::new(obs_dim, act_dim, d_h, num_cats, num_classes, hidden, &device);
  let actor = DreamerActor::new(wm.d_feat, hidden, ActionKind::Continuous(act_dim), 2.0, &device);
  let critic = DreamerCritic::new(wm.d_feat, hidden, &device);

  let enc_fc1 = dump_linear(&wm.enc_fc1)?;
  let enc_ln1 = dump_ln(&wm.enc_ln1)?;
  let enc_fc2 = dump_linear(&wm.enc_fc2)?;
  let enc_ln2 = dump_ln(&wm.enc_ln2)?;
  let gru_fc = dump_linear(&wm.gru_fc)?;
  let gru_ln = dump_ln(&wm.gru_ln)?;
  let prior_fc1 = dump_linear(&wm.prior_fc1)?;
  let prior_ln1 = dump_ln(&wm.prior_ln1)?;
  let prior_fc2 = dump_linear(&wm.prior_fc2)?;
  let post_fc1 = dump_linear(&wm.post_fc1)?;
  let post_ln1 = dump_ln(&wm.post_ln1)?;
  let post_fc2 = dump_linear(&wm.post_fc2)?;
  let dec_fc1 = dump_linear(&wm.dec_fc1)?;
  let dec_ln1 = dump_ln(&wm.dec_ln1)?;
  let dec_fc2 = dump_linear(&wm.dec_fc2)?;
  let rew_fc1 = dump_linear(&wm.rew_fc1)?;
  let rew_ln1 = dump_ln(&wm.rew_ln1)?;
  let rew_fc2 = dump_linear(&wm.rew_fc2)?;
  let cont_fc1 = dump_linear(&wm.cont_fc1)?;
  let cont_ln1 = dump_ln(&wm.cont_ln1)?;
  let cont_fc2 = dump_linear(&wm.cont_fc2)?;

  let actor_fc1 = dump_linear(&actor.fc1)?;
  let actor_ln1 = dump_ln(&actor.ln1)?;
  let actor_fc2 = dump_linear(&actor.fc2)?;
  let actor_ln2 = dump_ln(&actor.ln2)?;
  let actor_out = dump_linear(&actor.out_head)?;
  let critic_fc1 = dump_linear(&critic.fc1)?;
  let critic_ln1 = dump_ln(&critic.ln1)?;
  let critic_fc2 = dump_linear(&critic.fc2)?;
  let critic_ln2 = dump_ln(&critic.ln2)?;
  let critic_out = dump_linear(&critic.out_head)?;

  let mut rng = Rng::from_seed(202607);
  let obs: Vec<f32> =
    (0..(batch * seq_len * obs_dim)).map(|_| rng.uniform_f64(-2.0, 2.0) as f32).collect();
  let prev_actions: Vec<f32> =
    (0..(batch * seq_len * act_dim)).map(|_| rng.uniform_f64(-2.0, 2.0) as f32).collect();
  let rewards: Vec<f32> = vec![0.0, -5.2, -1.8, -0.3, 0.0, -12.4, -3.5, 2.1];
  let conts: Vec<f32> = vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
  let is_first: Vec<bool> = vec![true, false, false, false, true, false, false, false];
  let post_indices: Vec<usize> =
    (0..(seq_len * batch * num_cats)).map(|_| rng.gen_range_usize(num_classes)).collect();

  // --- Phase 1: Deterministic RSSM Unroll ---
  let mut h = Tensor::<2>::zeros([batch, d_h], &device);
  let mut z_flat = Tensor::<2>::zeros([batch, wm.d_z], &device);
  let mut recon_acc: Option<Tensor<1>> = None;
  let mut rew_acc: Option<Tensor<1>> = None;
  let mut cont_acc: Option<Tensor<1>> = None;
  let mut kld_acc: Option<Tensor<1>> = None;
  let mut klr_acc: Option<Tensor<1>> = None;
  let mut last_h = h.clone();
  let mut last_z = z_flat.clone();

  for t in 0..seq_len {
    let mut o_v = Vec::with_capacity(batch * obs_dim);
    let mut a_v = Vec::with_capacity(batch * act_dim);
    let mut r_v = Vec::with_capacity(batch);
    let mut c_v = Vec::with_capacity(batch);
    let mut k_v = Vec::with_capacity(batch);
    for bi in 0..batch {
      let si = bi * seq_len + t;
      o_v.extend_from_slice(&obs[si * obs_dim..(si + 1) * obs_dim]);
      a_v.extend_from_slice(&prev_actions[si * act_dim..(si + 1) * act_dim]);
      r_v.push(rewards[si]);
      c_v.push(conts[si]);
      k_v.push(if is_first[si] { 0.0f32 } else { 1.0f32 });
    }
    let keep = Tensor::<2>::from_data(TensorData::new(k_v, [batch, 1]), &device);
    h = h * keep.clone();
    z_flat = z_flat * keep.clone();
    let act_t = Tensor::<2>::from_data(TensorData::new(a_v, [batch, act_dim]), &device) * keep;
    let obs_t = Tensor::<2>::from_data(TensorData::new(o_v, [batch, obs_dim]), &device);
    let rew_t = Tensor::<1>::from_data(TensorData::new(r_v, [batch]), &device);
    let cont_t = Tensor::<1>::from_data(TensorData::new(c_v, [batch]), &device);

    h = wm.det_step(h, z_flat, act_t);
    let prior_p = wm.prior_probs(h.clone());
    let enc_t = wm.encode(obs_t.clone());
    let post_p = wm.post_probs(h.clone(), enc_t);
    let slice_start = t * batch * num_cats;
    let (z_st, _) = sample_st_categorical(
      post_p.clone(),
      &mut rng,
      Some(&post_indices[slice_start..slice_start + batch * num_cats]),
    )?;
    z_flat = z_st.reshape([batch, wm.d_z]);

    let feat = Tensor::cat(vec![h.clone(), z_flat.clone()], 1);
    let recon_t =
      (wm.decode_obs_symlog(feat.clone()) - symlog(obs_t)).powf_scalar(2.0).sum_dim(1).mean();
    let rew_t_loss = twohot_loss(wm.reward_logits(feat.clone()), rew_t);
    let cont_t_loss = bce_with_logits(wm.continue_logit(feat), cont_t);
    let (kld_t, klr_t) = kl_balancing_loss(post_p, prior_p, free_nats);

    recon_acc = Some(match recon_acc {
      Some(a) => a + recon_t,
      None => recon_t,
    });
    rew_acc = Some(match rew_acc {
      Some(a) => a + rew_t_loss,
      None => rew_t_loss,
    });
    cont_acc = Some(match cont_acc {
      Some(a) => a + cont_t_loss,
      None => cont_t_loss,
    });
    kld_acc = Some(match kld_acc {
      Some(a) => a + kld_t,
      None => kld_t,
    });
    klr_acc = Some(match klr_acc {
      Some(a) => a + klr_t,
      None => klr_t,
    });

    last_h = h.clone().detach();
    last_z = z_flat.clone().detach();
  }

  let inv_t = 1.0 / (seq_len as f32);
  let recon_t = recon_acc.ok_or("no recon")? * inv_t;
  let rew_t = rew_acc.ok_or("no rew")? * inv_t;
  let cont_t = cont_acc.ok_or("no cont")? * inv_t;
  let kld_t = kld_acc.ok_or("no kld")? * inv_t;
  let klr_t = klr_acc.ok_or("no klr")? * inv_t;
  let wm_total_t = recon_t.clone()
    + rew_t.clone()
    + cont_t.clone()
    + kld_t.clone() * beta_dyn
    + klr_t.clone() * beta_rep;

  let s1 = |t: Tensor<1>| -> Result<f32, String> {
    t.into_data().try_to_vec::<f32>().map_err(|e| format!("read s1: {e:?}")).map(|v| v[0])
  };
  let recon_loss = s1(recon_t)?;
  let reward_loss = s1(rew_t)?;
  let cont_loss = s1(cont_t)?;
  let kl_dyn = s1(kld_t)?;
  let kl_rep = s1(klr_t)?;
  let wm_total_loss = s1(wm_total_t.clone())?;

  let mut wm_opt = AdamConfig::new().with_epsilon(1e-8).init();
  let wm_grads = wm_total_t.backward();
  let wm_gp = GradientsParams::from_grads(wm_grads, &wm);
  let updated_wm = wm_opt.step(lr, wm, wm_gp);
  let updated_gru_fc_w = updated_wm
    .gru_fc
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("gru w: {e:?}"))?;

  // --- Phase 2: Frozen-RSSM Latent Imagination (from last_h, last_z) ---
  let frozen_wm = updated_wm.clone().no_grad();
  let frozen_critic = critic.clone().no_grad();
  let bins = make_twohot_bins(&device);

  let imag_prior_indices: Vec<usize> =
    (0..(horizon * batch * num_cats)).map(|_| rng.gen_range_usize(num_classes)).collect();
  let imag_actor_eps: Vec<f32> =
    (0..(horizon * batch * act_dim)).map(|_| rng.next_normal_f64() as f32).collect();

  let mut ih = last_h;
  let mut iz = last_z;
  let mut feats = Vec::with_capacity(horizon + 1);
  let mut ents = Vec::with_capacity(horizon);
  let mut irews = Vec::with_capacity(horizon);
  let mut iconts = Vec::with_capacity(horizon);

  for k in 0..horizon {
    let f = Tensor::cat(vec![ih.clone(), iz.clone()], 1);
    feats.push(f.clone());
    let eps_slice = &imag_actor_eps[k * batch * act_dim..(k + 1) * batch * act_dim];
    let (act, ent) = actor.sample_continuous(f, &mut rng, Some(eps_slice))?;
    ents.push(ent);
    ih = frozen_wm.det_step(ih, iz, act);
    let pp = frozen_wm.prior_probs(ih.clone());
    let idx_s = k * batch * num_cats;
    let (z_st, _) = sample_st_categorical(
      pp,
      &mut rng,
      Some(&imag_prior_indices[idx_s..idx_s + batch * num_cats]),
    )?;
    iz = z_st.reshape([batch, frozen_wm.d_z]);
    let nf = Tensor::cat(vec![ih.clone(), iz.clone()], 1);
    irews.push(twohot_decode(frozen_wm.reward_logits(nf.clone()), &bins));
    iconts.push(sigmoid(frozen_wm.continue_logit(nf)));
  }
  feats.push(Tensor::cat(vec![ih, iz], 1));

  let mut fvals = Vec::with_capacity(horizon + 1);
  for f in &feats {
    fvals.push(twohot_decode(frozen_critic.forward_logits(f.clone()), &bins));
  }
  let lrets = compute_lambda_returns(&irews, &fvals, &iconts, gamma, lambda);
  let imag_lambda_returns_t0 =
    lrets[0].clone().into_data().try_to_vec::<f32>().map_err(|e| format!("lrets0: {e:?}"))?;

  let mut weights = Vec::with_capacity(horizon);
  let mut w = Tensor::<1>::ones([batch], &device);
  for c in &iconts {
    weights.push(w.clone().detach());
    w = w * c.clone().detach() * gamma;
  }

  // Actor step (scale = 1.0 fixed for parity clarity)
  let mut al_acc: Option<Tensor<1>> = None;
  for k in 0..horizon {
    let step_l = (weights[k].clone() * (-lrets[k].clone() - ents[k].clone() * entropy_coef)).mean();
    al_acc = Some(match al_acc {
      Some(a) => a + step_l,
      None => step_l,
    });
  }
  let al_t = al_acc.ok_or("no al")? * (1.0 / (horizon as f32));
  let actor_loss = s1(al_t.clone())?;
  let mut a_opt = AdamConfig::new().with_epsilon(1e-8).init();
  let a_grads = al_t.backward();
  let a_gp = GradientsParams::from_grads(a_grads, &actor);
  let updated_actor = a_opt.step(lr, actor, a_gp);
  let updated_actor_fc1_w = updated_actor
    .fc1
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("a fc1: {e:?}"))?;

  // Critic step
  let mut cl_acc: Option<Tensor<1>> = None;
  for k in 0..horizon {
    let logits = critic.forward_logits(feats[k].clone().detach());
    let step_c = twohot_loss(logits, lrets[k].clone().detach());
    cl_acc = Some(match cl_acc {
      Some(a) => a + step_c,
      None => step_c,
    });
  }
  let cl_t = cl_acc.ok_or("no cl")? * (1.0 / (horizon as f32));
  let critic_loss = s1(cl_t.clone())?;
  let mut c_opt = AdamConfig::new().with_epsilon(1e-8).init();
  let c_grads = cl_t.backward();
  let c_gp = GradientsParams::from_grads(c_grads, &critic);
  let updated_critic = c_opt.step(lr, critic, c_gp);
  let updated_critic_out_w = updated_critic
    .out_head
    .weight
    .val()
    .into_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("c out: {e:?}"))?;

  Ok(DreamerParityProbe {
    batch,
    seq_len,
    horizon,
    obs_dim,
    act_dim,
    d_h,
    num_cats,
    num_classes,
    hidden,
    num_bins: NUM_BINS,
    bin_min: BIN_MIN,
    bin_max: BIN_MAX,
    unimix: 0.01,
    beta_dyn,
    beta_rep,
    free_nats,
    gamma,
    lambda,
    entropy_coef,
    lr,
    obs,
    prev_actions,
    rewards,
    conts,
    is_first,
    post_indices,
    imag_prior_indices,
    imag_actor_eps,
    enc_fc1,
    enc_ln1,
    enc_fc2,
    enc_ln2,
    gru_fc,
    gru_ln,
    prior_fc1,
    prior_ln1,
    prior_fc2,
    post_fc1,
    post_ln1,
    post_fc2,
    dec_fc1,
    dec_ln1,
    dec_fc2,
    rew_fc1,
    rew_ln1,
    rew_fc2,
    cont_fc1,
    cont_ln1,
    cont_fc2,
    actor_fc1,
    actor_ln1,
    actor_fc2,
    actor_ln2,
    actor_out,
    critic_fc1,
    critic_ln1,
    critic_fc2,
    critic_ln2,
    critic_out,
    recon_loss,
    reward_loss,
    cont_loss,
    kl_dyn,
    kl_rep,
    wm_total_loss,
    updated_gru_fc_w,
    imag_lambda_returns_t0,
    actor_loss,
    critic_loss,
    updated_actor_fc1_w,
    updated_critic_out_w,
  })
}
