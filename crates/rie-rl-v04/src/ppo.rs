use std::collections::HashMap;
use std::f32::consts::PI;

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{log_softmax, tanh};
use burn::tensor::{Device as BurnDevice, Int, Tensor as BurnTensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::envs::{DiscreteEnv, Pendulum, Rng, RunningMeanStd};

/// Generates an orthogonal matrix of shape `[rows, cols]` scaled by `gain` via
/// Modified Gram-Schmidt QR decomposition (CleanRL PPO Detail #2).
pub fn orthogonal_matrix(rows: usize, cols: usize, gain: f64, rng: &mut Rng) -> Vec<f32> {
  let m = rows.max(cols);
  let n = rows.min(cols);
  // Build `n` columns, each of length `m`, orthonormalized via Modified Gram-Schmidt.
  let mut cols_data: Vec<Vec<f64>> =
    (0..n).map(|_| (0..m).map(|_| rng.next_normal_f64()).collect()).collect();

  for j in 0..n {
    // Re-orthogonalize twice for numerical precision
    for _ in 0..2 {
      for k in 0..j {
        let dot: f64 = cols_data[j].iter().zip(cols_data[k].iter()).map(|(a, b)| a * b).sum();
        let prev = cols_data[k].clone();
        for (slot, &pk) in cols_data[j].iter_mut().zip(prev.iter()) {
          *slot -= dot * pk;
        }
      }
    }
    let norm = cols_data[j].iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
    for v in &mut cols_data[j] {
      *v /= norm;
    }
  }

  let mut out = vec![0.0f32; rows * cols];
  if rows >= cols {
    for r in 0..rows {
      for c in 0..cols {
        out[r * cols + c] = (cols_data[c][r] * gain) as f32;
      }
    }
  } else {
    for r in 0..rows {
      for c in 0..cols {
        out[r * cols + c] = (cols_data[r][c] * gain) as f32;
      }
    }
  }
  out
}

fn init_linear_ortho(
  mut layer: Linear,
  in_f: usize,
  out_f: usize,
  gain: f64,
  rng: &mut Rng,
  device: &BurnDevice,
) -> Linear {
  // Burn Linear stores weight as [in_f, out_f]
  let w = orthogonal_matrix(in_f, out_f, gain, rng);
  layer.weight = Param::initialized(
    layer.weight.id,
    BurnTensor::<2>::from_data(TensorData::new(w, [in_f, out_f]), device).require_grad(),
  );
  if let Some(bias) = layer.bias.take() {
    layer.bias = Some(Param::initialized(
      bias.id,
      BurnTensor::<1>::from_data(TensorData::new(vec![0.0f32; out_f], [out_f]), device)
        .require_grad(),
    ));
  }
  layer
}

fn det_vec(len: usize, scale: f64, freq: f64, phase: f64) -> Vec<f32> {
  (0..len).map(|k| (scale * (phase + (k + 1) as f64 * freq).sin()) as f32).collect()
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
  if src.len() != rows * cols {
    return Err(format!("transpose_2d len {} != {}*{}", src.len(), rows, cols));
  }
  let mut dst = vec![0.0f32; rows * cols];
  for r in 0..rows {
    for c in 0..cols {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
  Ok(dst)
}

fn set_linear_det(
  mut layer: Linear,
  in_f: usize,
  out_f: usize,
  scale: f64,
  phase: f64,
  device: &BurnDevice,
) -> Linear {
  let w_pt = det_vec(out_f * in_f, scale, 0.137, phase);
  let w_burn = transpose_2d(&w_pt, out_f, in_f).unwrap_or_default();
  let b = det_vec(out_f, scale * 0.25, 0.271, phase + 0.5);
  layer.weight = Param::initialized(
    layer.weight.id,
    BurnTensor::<2>::from_data(TensorData::new(w_burn, [in_f, out_f]), device).require_grad(),
  );
  if let Some(bias) = layer.bias.take() {
    layer.bias = Some(Param::initialized(
      bias.id,
      BurnTensor::<1>::from_data(TensorData::new(b, [out_f]), device).require_grad(),
    ));
  }
  layer
}

fn export_linear(
  layer: &Linear,
  prefix: &str,
  out: &mut HashMap<String, Vec<f32>>,
) -> Result<(), String> {
  let dims = layer.weight.val().dims();
  let raw_w = layer
    .weight
    .val()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("{prefix}.weight: {e:?}"))?;
  out.insert(format!("{prefix}.weight"), transpose_2d(&raw_w, dims[0], dims[1])?);
  if let Some(bias) = &layer.bias {
    let raw_b = bias
      .val()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("{prefix}.bias: {e:?}"))?;
    out.insert(format!("{prefix}.bias"), raw_b);
  }
  Ok(())
}

/// Separate-trunk PPO Actor-Critic network supporting discrete logits or continuous Gaussian mean + learnable `log_std`.
#[derive(Module, Debug)]
pub struct PpoActorCritic {
  actor_fc1: Linear,
  actor_fc2: Linear,
  actor_out: Linear,
  actor_logstd: Param<BurnTensor<1>>,
  critic_fc1: Linear,
  critic_fc2: Linear,
  critic_out: Linear,
}

impl PpoActorCritic {
  pub fn new(
    obs_dim: usize,
    hidden: usize,
    act_out_dim: usize,
    use_ortho_init: bool,
    rng: &mut Rng,
    device: &BurnDevice,
  ) -> Self {
    let mut actor_fc1 = LinearConfig::new(obs_dim, hidden).init(device);
    let mut actor_fc2 = LinearConfig::new(hidden, hidden).init(device);
    let mut actor_out = LinearConfig::new(hidden, act_out_dim).init(device);
    let mut critic_fc1 = LinearConfig::new(obs_dim, hidden).init(device);
    let mut critic_fc2 = LinearConfig::new(hidden, hidden).init(device);
    let mut critic_out = LinearConfig::new(hidden, 1).init(device);

    if use_ortho_init {
      let sqrt2 = 2.0f64.sqrt();
      actor_fc1 = init_linear_ortho(actor_fc1, obs_dim, hidden, sqrt2, rng, device);
      actor_fc2 = init_linear_ortho(actor_fc2, hidden, hidden, sqrt2, rng, device);
      actor_out = init_linear_ortho(actor_out, hidden, act_out_dim, 0.01, rng, device);
      critic_fc1 = init_linear_ortho(critic_fc1, obs_dim, hidden, sqrt2, rng, device);
      critic_fc2 = init_linear_ortho(critic_fc2, hidden, hidden, sqrt2, rng, device);
      critic_out = init_linear_ortho(critic_out, hidden, 1, 1.0, rng, device);
    }

    let logstd = BurnTensor::<1>::zeros([act_out_dim], device).require_grad();
    Self {
      actor_fc1,
      actor_fc2,
      actor_out,
      actor_logstd: Param::from_tensor(logstd),
      critic_fc1,
      critic_fc2,
      critic_out,
    }
  }

  pub fn from_deterministic(
    obs_dim: usize,
    hidden: usize,
    act_out_dim: usize,
    device: &BurnDevice,
  ) -> Self {
    let mut rng = Rng::from_seed(1);
    let mut net = Self::new(obs_dim, hidden, act_out_dim, false, &mut rng, device);
    net.actor_fc1 = set_linear_det(net.actor_fc1, obs_dim, hidden, 0.25, 0.1, device);
    net.actor_fc2 = set_linear_det(net.actor_fc2, hidden, hidden, 0.20, 1.1, device);
    net.actor_out = set_linear_det(net.actor_out, hidden, act_out_dim, 0.15, 2.1, device);
    net.critic_fc1 = set_linear_det(net.critic_fc1, obs_dim, hidden, 0.25, 3.1, device);
    net.critic_fc2 = set_linear_det(net.critic_fc2, hidden, hidden, 0.20, 4.1, device);
    net.critic_out = set_linear_det(net.critic_out, hidden, 1, 0.15, 5.1, device);
    net.actor_logstd = Param::initialized(
      net.actor_logstd.id,
      BurnTensor::<1>::from_data(
        TensorData::new(vec![-0.2f32; act_out_dim], [act_out_dim]),
        device,
      )
      .require_grad(),
    );
    net
  }

  pub fn forward(&self, x: BurnTensor<2>) -> (BurnTensor<2>, BurnTensor<2>) {
    let a = tanh(self.actor_fc1.forward(x.clone()));
    let a = tanh(self.actor_fc2.forward(a));
    let actor_out = self.actor_out.forward(a);

    let c = tanh(self.critic_fc1.forward(x));
    let c = tanh(self.critic_fc2.forward(c));
    let value = self.critic_out.forward(c);
    (actor_out, value)
  }

  pub fn log_std_broadcast(
    &self,
    batch: usize,
    act_dim: usize,
    device: &BurnDevice,
  ) -> BurnTensor<2> {
    let clamped = self.actor_logstd.val().clamp(-4.0, 1.5);
    BurnTensor::<2>::zeros([batch, act_dim], device) + clamped.unsqueeze::<2>()
  }

  pub fn export_pytorch_weights(&self) -> Result<HashMap<String, Vec<f32>>, String> {
    let mut out = HashMap::new();
    export_linear(&self.actor_fc1, "actor_fc1", &mut out)?;
    export_linear(&self.actor_fc2, "actor_fc2", &mut out)?;
    export_linear(&self.actor_out, "actor_out", &mut out)?;
    export_linear(&self.critic_fc1, "critic_fc1", &mut out)?;
    export_linear(&self.critic_fc2, "critic_fc2", &mut out)?;
    export_linear(&self.critic_out, "critic_out", &mut out)?;
    let ls = self
      .actor_logstd
      .val()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("actor_logstd: {e:?}"))?;
    out.insert("actor_logstd".to_string(), ls);
    Ok(out)
  }
}

struct GlobalNormVisitor<'a> {
  grads: &'a GradientsParams,
  sum_sq: f64,
  err: Option<String>,
}

impl ModuleVisitor for GlobalNormVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    if self.err.is_some() {
      return;
    }
    if let Some(g) = self.grads.get::<D>(param.id) {
      match g.powf_scalar(2.0).sum().to_data().try_to_vec::<f32>() {
        Ok(v) => {
          if let Some(&sq) = v.first() {
            self.sum_sq += sq as f64;
          }
        }
        Err(e) => self.err = Some(format!("grad norm read: {e:?}")),
      }
    }
  }
}

struct GradScaleVisitor<'a> {
  grads: &'a mut GradientsParams,
  scale: f32,
}

impl ModuleVisitor for GradScaleVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    if let Some(g) = self.grads.remove::<D>(param.id) {
      self.grads.register::<D>(param.id, g * self.scale);
    }
  }
}

pub fn clip_global_grad_norm<M: Module>(
  module: &M,
  grads: &mut GradientsParams,
  max_norm: f32,
) -> Result<f32, String> {
  let mut norm_visitor = GlobalNormVisitor { grads, sum_sq: 0.0, err: None };
  module.visit(&mut norm_visitor);
  if let Some(e) = norm_visitor.err {
    return Err(e);
  }
  let total_norm = (norm_visitor.sum_sq as f32).sqrt();
  let clip_coef = max_norm / (total_norm + 1e-6);
  if clip_coef < 1.0 {
    let mut scaler = GradScaleVisitor { grads, scale: clip_coef };
    module.visit(&mut scaler);
  }
  Ok(total_norm)
}

#[derive(Debug, Clone, Copy)]
pub struct PpoConfig {
  pub num_envs: usize,
  pub rollout_steps: usize,
  pub total_updates: usize,
  pub update_epochs: usize,
  pub num_minibatches: usize,
  pub gamma: f32,
  pub gae_lambda: f32,
  pub clip_eps: f32,
  pub vf_coef: f32,
  pub ent_coef: f32,
  pub lr: f64,
  pub max_grad_norm: f32,
  pub target_kl: Option<f32>,
  pub hidden: usize,
  pub ortho_init: bool,
  pub norm_adv: bool,
  pub clip_vloss: bool,
  pub anneal_lr: bool,
  pub norm_obs: bool,
  pub norm_reward: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpoCurvePoint {
  pub env_steps: usize,
  pub eval_mean_return: f32,
  pub approx_kl: f32,
  pub clip_fraction: f32,
  pub explained_variance: f32,
  pub entropy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpoRunReport {
  pub name: String,
  pub env_name: String,
  pub total_env_steps: usize,
  pub elapsed_sec: f64,
  pub steps_per_sec: f64,
  pub peak_eval_return: f32,
  pub final_eval_return: f32,
  pub tail_mean_eval_return: f32,
  pub final_explained_variance: f32,
  pub early_kl_stops: usize,
  pub curve: Vec<PpoCurvePoint>,
}

pub fn compute_explained_variance(y_pred: &[f32], y_true: &[f32]) -> f32 {
  let n = y_true.len().max(1) as f64;
  let mean_y: f64 = y_true.iter().map(|&v| v as f64).sum::<f64>() / n;
  let var_y: f64 = y_true.iter().map(|&v| (v as f64 - mean_y).powi(2)).sum::<f64>() / n;
  if var_y < 1e-8 {
    return 0.0;
  }
  let diff_mean: f64 =
    y_true.iter().zip(y_pred.iter()).map(|(&t, &p)| (t - p) as f64).sum::<f64>() / n;
  let var_diff: f64 = y_true
    .iter()
    .zip(y_pred.iter())
    .map(|(&t, &p)| ((t - p) as f64 - diff_mean).powi(2))
    .sum::<f64>()
    / n;
  (1.0 - var_diff / var_y) as f32
}

#[allow(clippy::too_many_arguments)]
fn compute_gae(
  rewards: &[f32],
  values: &[f32],
  terminated: &[bool],
  truncated: &[bool],
  final_values: &[f32],
  last_value: f32,
  gamma: f32,
  lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
  let h = rewards.len();
  let mut adv = vec![0.0f32; h];
  let mut ret = vec![0.0f32; h];
  let mut gae = 0.0f32;
  for t in (0..h).rev() {
    let bv = if terminated[t] {
      0.0
    } else if truncated[t] {
      final_values[t]
    } else if t + 1 < h {
      values[t + 1]
    } else {
      last_value
    };
    let delta = rewards[t] + gamma * bv - values[t];
    let mask = if terminated[t] || truncated[t] { 0.0 } else { 1.0 };
    gae = delta + gamma * lambda * mask * gae;
    adv[t] = gae;
    ret[t] = gae + values[t];
  }
  (adv, ret)
}

fn read_scalar(t: BurnTensor<1>, tag: &str) -> Result<f32, String> {
  Ok(t.inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{tag}: {e:?}"))?[0])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V04ParitySnapshot {
  pub policy_loss: f32,
  pub value_loss: f32,
  pub entropy_mean: f32,
  pub total_loss: f32,
  pub approx_kl: f32,
  pub clip_fraction: f32,
  pub pre_clip_grad_norm: f32,
  pub post_adam_actor_fc1_first8: Vec<f32>,
  pub post_adam_critic_out_first4: Vec<f32>,
  pub cont_log_probs: Vec<f32>,
  pub cont_entropies: Vec<f32>,
}

/// Deterministic 1-step PPO minibatch parity check (discrete clipped surrogate + value clipping +
/// Schulman approx_kl + Adam eps=1e-5 + continuous Gaussian check) compared against `verify_pytorch.py`.
pub fn run_deterministic_v04_parity(device: &BurnDevice) -> Result<V04ParitySnapshot, String> {
  let obs_dim = 4;
  let hidden = 16;
  let num_actions = 2;
  let b = 8;
  let clip_eps = 0.2f32;

  let net = PpoActorCritic::from_deterministic(obs_dim, hidden, num_actions, device);
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-5).init();

  let obs = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * obs_dim, 0.9, 0.27, 0.3), [b, obs_dim]),
    device,
  );
  let actions = BurnTensor::<2, Int>::from_data(
    TensorData::new((0..b).map(|i| (i % 2) as i32).collect(), [b, 1]),
    device,
  );
  let old_lp = BurnTensor::<2>::from_data(
    TensorData::new(vec![-0.75f32, -0.55, -0.95, -0.45, -0.82, -0.60, -0.50, -0.88], [b, 1]),
    device,
  );
  let old_val = BurnTensor::<2>::from_data(
    TensorData::new(vec![0.10f32, -0.20, 0.35, 0.05, -0.15, 0.22, -0.08, 0.18], [b, 1]),
    device,
  );
  let raw_adv = [1.2f32, -0.8, 0.5, -1.4, 0.9, -0.3, 0.4, -0.5];
  let adv_mean = raw_adv.iter().sum::<f32>() / b as f32;
  let adv_std =
    (raw_adv.iter().map(|&a| (a - adv_mean).powi(2)).sum::<f32>() / b as f32 + 1e-8).sqrt();
  let norm_adv: Vec<f32> = raw_adv.iter().map(|&a| (a - adv_mean) / adv_std).collect();
  let adv_t = BurnTensor::<2>::from_data(TensorData::new(norm_adv, [b, 1]), device);
  let ret_t = BurnTensor::<2>::from_data(
    TensorData::new(vec![1.5f32, -0.5, 1.1, -0.9, 0.8, 0.2, 0.6, -0.2], [b, 1]),
    device,
  );

  let (logits, new_val) = net.forward(obs);
  let log_probs = log_softmax(logits, 1);
  let probs = log_probs.clone().exp();
  let new_lp = log_probs.clone().gather(1, actions);
  let entropy = (-(probs * log_probs).sum_dim(1)).mean();

  let log_ratio = new_lp - old_lp;
  let ratio = log_ratio.clone().exp();
  let approx_kl_t = ((ratio.clone() - 1.0) - log_ratio).mean();
  let ratio_vec = ratio
    .clone()
    .detach()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("ratio read: {e:?}"))?;
  let clip_fraction =
    ratio_vec.iter().filter(|&&r| (r - 1.0).abs() > clip_eps).count() as f32 / b as f32;

  let surr1 = adv_t.clone() * ratio.clone();
  let surr2 = adv_t * ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps);
  let policy_loss = -surr1.min_pair(surr2).mean();

  let v_unclipped = (new_val.clone() - ret_t.clone()).powf_scalar(2.0);
  let v_clipped_val = old_val.clone() + (new_val - old_val).clamp(-clip_eps, clip_eps);
  let v_clipped = (v_clipped_val - ret_t).powf_scalar(2.0);
  let value_loss = v_unclipped.max_pair(v_clipped).mean() * 0.5;

  let total_loss = policy_loss.clone() + value_loss.clone() * 0.5 - entropy.clone() * 0.01;

  let p_val = read_scalar(policy_loss, "policy_loss")?;
  let v_val = read_scalar(value_loss, "value_loss")?;
  let e_val = read_scalar(entropy, "entropy")?;
  let tot_val = read_scalar(total_loss.clone(), "total_loss")?;
  let kl_val = read_scalar(approx_kl_t, "approx_kl")?;

  let grads = total_loss.backward();
  let mut gp = GradientsParams::from_grads(grads, &net);
  let gnorm = clip_global_grad_norm(&net, &mut gp, 0.5)?;
  let updated = opt.step(2.5e-4, net, gp);

  let w = updated.export_pytorch_weights()?;
  let actor_first8 =
    w.get("actor_fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default();
  let critic_first4 =
    w.get("critic_out.weight").map(|v| v.iter().take(4).copied().collect()).unwrap_or_default();

  // Continuous DiagGaussian log_prob & entropy check
  let cnet = PpoActorCritic::from_deterministic(3, 8, 1, device);
  let cobs = BurnTensor::<2>::from_data(
    TensorData::new(vec![0.5f32, -0.2, 0.8, -0.4, 0.9, -0.1], [2, 3]),
    device,
  );
  let (cmean, _) = cnet.forward(cobs);
  let clogstd = cnet.log_std_broadcast(2, 1, device);
  let cstd = clogstd.clone().exp();
  let cact = BurnTensor::<2>::from_data(TensorData::new(vec![0.3f32, -0.7], [2, 1]), device);
  let z = (cact - cmean) / cstd;
  let log_2pi = (2.0 * PI).ln();
  let cont_lp = ((z.clone() * z + clogstd.clone() * 2.0 + log_2pi) * (-0.5))
    .sum_dim(1)
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("cont lp: {e:?}"))?;
  let cont_ent = (clogstd + (0.5 + 0.5 * log_2pi))
    .sum_dim(1)
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("cont ent: {e:?}"))?;

  Ok(V04ParitySnapshot {
    policy_loss: p_val,
    value_loss: v_val,
    entropy_mean: e_val,
    total_loss: tot_val,
    approx_kl: kl_val,
    clip_fraction,
    pre_clip_grad_norm: gnorm,
    post_adam_actor_fc1_first8: actor_first8,
    post_adam_critic_out_first4: critic_first4,
    cont_log_probs: cont_lp,
    cont_entropies: cont_ent,
  })
}

fn eval_discrete<E: DiscreteEnv>(
  net: &PpoActorCritic,
  obs_rms: Option<&RunningMeanStd>,
  mut make_env: impl FnMut(u64) -> E,
  episodes: usize,
  seed: u64,
  device: &BurnDevice,
) -> Result<f32, String> {
  let mut env = make_env(seed);
  let obs_dim = env.obs_dim();
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let mut obs = env.reset_vec();
    loop {
      let inp = match obs_rms {
        Some(rms) => rms.normalize_clipped(&obs, 10.0),
        None => obs.clone(),
      };
      let x = BurnTensor::<2>::from_data(TensorData::new(inp, [1, obs_dim]), device);
      let (logits, _) = net.forward(x);
      let vals = logits
        .detach()
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("eval discrete: {e:?}"))?;
      let mut best_a = 0usize;
      let mut best_v = f32::NEG_INFINITY;
      for (a, &v) in vals.iter().enumerate() {
        if v > best_v {
          best_v = v;
          best_a = a;
        }
      }
      let (next, r, term, trunc) = env.step_vec(best_a);
      sum += r;
      obs = next;
      if term || trunc {
        break;
      }
    }
  }
  Ok(sum / episodes.max(1) as f32)
}

/// Trains Discrete PPO with configurable CleanRL 12 implementation details.
pub fn train_ppo_discrete<E: DiscreteEnv>(
  name: &str,
  env_name: &str,
  cfg: PpoConfig,
  seed: u64,
  device: &BurnDevice,
  mut make_env: impl FnMut(u64) -> E,
) -> Result<PpoRunReport, String> {
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let mut envs: Vec<E> = (0..cfg.num_envs).map(|i| make_env(seed + 100 + i as u64)).collect();
  let obs_dim = envs[0].obs_dim();
  let num_actions = envs[0].num_actions();

  let mut obs_rms = RunningMeanStd::new(obs_dim);
  let mut cur_obs: Vec<Vec<f32>> = envs.iter_mut().map(DiscreteEnv::reset_vec).collect();
  if cfg.norm_obs {
    for o in &cur_obs {
      obs_rms.update_single(o);
    }
  }

  let mut net =
    PpoActorCritic::new(obs_dim, cfg.hidden, num_actions, cfg.ortho_init, &mut rng, device);
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-5).init();

  let batch_size = cfg.num_envs * cfg.rollout_steps;
  let mb_size = (batch_size / cfg.num_minibatches).max(1);
  let eval_every = (cfg.total_updates / 6).max(1);

  let mut curve = Vec::new();
  let mut peak_eval = f32::NEG_INFINITY;
  let mut early_kl_stops = 0usize;
  let mut last_ev = 0.0f32;

  for update in 1..=cfg.total_updates {
    let cur_lr = if cfg.anneal_lr {
      let frac = 1.0 - ((update - 1) as f64 / cfg.total_updates as f64);
      cfg.lr * frac.max(0.05)
    } else {
      cfg.lr
    };

    let mut obs_store = Vec::with_capacity(batch_size * obs_dim);
    let mut act_store = Vec::with_capacity(batch_size);
    let mut old_lp_store = Vec::with_capacity(batch_size);
    let mut old_val_store = Vec::with_capacity(batch_size);

    let mut rew_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];
    let mut val_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];
    let mut term_buf = vec![vec![false; cfg.rollout_steps]; cfg.num_envs];
    let mut trunc_buf = vec![vec![false; cfg.rollout_steps]; cfg.num_envs];
    let mut final_val_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];

    // 1. Collect rollout batch (detached no-grad inference)
    for t in 0..cfg.rollout_steps {
      let mut step_obs = Vec::with_capacity(cfg.num_envs * obs_dim);
      for o in &cur_obs {
        if cfg.norm_obs {
          step_obs.extend_from_slice(&obs_rms.normalize_clipped(o, 10.0));
        } else {
          step_obs.extend_from_slice(o);
        }
      }
      obs_store.extend_from_slice(&step_obs);

      let obs_t =
        BurnTensor::<2>::from_data(TensorData::new(step_obs, [cfg.num_envs, obs_dim]), device);
      let (logits, vals) = net.forward(obs_t);
      let lps = log_softmax(logits.detach(), 1);
      let probs =
        lps.clone().exp().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
      let lps_vec = lps.inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
      let vals_vec =
        vals.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;

      for e in 0..cfg.num_envs {
        let act = rng.sample_categorical(&probs[e * num_actions..(e + 1) * num_actions]);
        act_store.push(act as i32);
        old_lp_store.push(lps_vec[e * num_actions + act]);
        old_val_store.push(vals_vec[e]);
        val_buf[e][t] = vals_vec[e];

        let (next_obs, r, term, trunc) = envs[e].step_vec(act);
        rew_buf[e][t] = r;
        term_buf[e][t] = term;
        trunc_buf[e][t] = trunc;
        if trunc {
          let f_inp = if cfg.norm_obs {
            obs_rms.normalize_clipped(&next_obs, 10.0)
          } else {
            next_obs.clone()
          };
          let ft = BurnTensor::<2>::from_data(TensorData::new(f_inp, [1, obs_dim]), device);
          let (_, fv) = net.forward(ft);
          final_val_buf[e][t] =
            fv.detach().inner().to_data().try_to_vec::<f32>().map_err(|er| format!("{er:?}"))?[0];
        }
        cur_obs[e] = if term || trunc { envs[e].reset_vec() } else { next_obs };
        if cfg.norm_obs {
          obs_rms.update_single(&cur_obs[e]);
        }
      }
    }

    // 2. Bootstrap final horizon values + compute GAE
    let mut last_flat = Vec::with_capacity(cfg.num_envs * obs_dim);
    for o in &cur_obs {
      if cfg.norm_obs {
        last_flat.extend_from_slice(&obs_rms.normalize_clipped(o, 10.0));
      } else {
        last_flat.extend_from_slice(o);
      }
    }
    let last_t =
      BurnTensor::<2>::from_data(TensorData::new(last_flat, [cfg.num_envs, obs_dim]), device);
    let (_, lv_t) = net.forward(last_t);
    let last_vals =
      lv_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;

    let mut adv_per_env = Vec::with_capacity(cfg.num_envs);
    let mut ret_per_env = Vec::with_capacity(cfg.num_envs);
    for e in 0..cfg.num_envs {
      let (adv, ret) = compute_gae(
        &rew_buf[e],
        &val_buf[e],
        &term_buf[e],
        &trunc_buf[e],
        &final_val_buf[e],
        last_vals[e],
        cfg.gamma,
        cfg.gae_lambda,
      );
      adv_per_env.push(adv);
      ret_per_env.push(ret);
    }

    let mut adv_flat = Vec::with_capacity(batch_size);
    let mut ret_flat = Vec::with_capacity(batch_size);
    for t in 0..cfg.rollout_steps {
      for e in 0..cfg.num_envs {
        adv_flat.push(adv_per_env[e][t]);
        ret_flat.push(ret_per_env[e][t]);
      }
    }
    last_ev = compute_explained_variance(&old_val_store, &ret_flat);

    // 3. Multi-epoch shuffled minibatch PPO updates
    let mut indices: Vec<usize> = (0..batch_size).collect();
    let mut ep_kl = 0.0f32;
    let mut ep_clip = 0.0f32;
    let mut ep_ent = 0.0f32;
    let mut mb_cnt = 0usize;

    'epochs: for _ in 0..cfg.update_epochs {
      rng.shuffle(&mut indices);
      for chunk in indices.chunks_exact(mb_size) {
        let mut mb_obs = Vec::with_capacity(mb_size * obs_dim);
        let mut mb_act = Vec::with_capacity(mb_size);
        let mut mb_old_lp = Vec::with_capacity(mb_size);
        let mut mb_old_val = Vec::with_capacity(mb_size);
        let mut mb_adv = Vec::with_capacity(mb_size);
        let mut mb_ret = Vec::with_capacity(mb_size);

        for &idx in chunk {
          let s = idx * obs_dim;
          mb_obs.extend_from_slice(&obs_store[s..s + obs_dim]);
          mb_act.push(act_store[idx]);
          mb_old_lp.push(old_lp_store[idx]);
          mb_old_val.push(old_val_store[idx]);
          mb_adv.push(adv_flat[idx]);
          mb_ret.push(ret_flat[idx]);
        }

        if cfg.norm_adv {
          let m = mb_adv.iter().sum::<f32>() / mb_size as f32;
          let sd =
            (mb_adv.iter().map(|&a| (a - m).powi(2)).sum::<f32>() / mb_size as f32 + 1e-8).sqrt();
          for a in &mut mb_adv {
            *a = (*a - m) / sd;
          }
        }

        let obs_t = BurnTensor::<2>::from_data(TensorData::new(mb_obs, [mb_size, obs_dim]), device);
        let act_t = BurnTensor::<2, Int>::from_data(TensorData::new(mb_act, [mb_size, 1]), device);
        let old_lp_t = BurnTensor::<2>::from_data(TensorData::new(mb_old_lp, [mb_size, 1]), device);
        let old_val_t =
          BurnTensor::<2>::from_data(TensorData::new(mb_old_val, [mb_size, 1]), device);
        let adv_t = BurnTensor::<2>::from_data(TensorData::new(mb_adv, [mb_size, 1]), device);
        let ret_t = BurnTensor::<2>::from_data(TensorData::new(mb_ret, [mb_size, 1]), device);

        let (logits, new_val) = net.forward(obs_t);
        let lps = log_softmax(logits, 1);
        let probs = lps.clone().exp();
        let new_lp = lps.clone().gather(1, act_t);
        let entropy = (-(probs * lps).sum_dim(1)).mean();

        let log_ratio = new_lp - old_lp_t;
        let ratio = log_ratio.clone().exp();
        let kl = read_scalar(((ratio.clone() - 1.0) - log_ratio).mean(), "kl")?;
        let r_vec = ratio
          .clone()
          .detach()
          .inner()
          .to_data()
          .try_to_vec::<f32>()
          .map_err(|e| format!("{e:?}"))?;
        let cfrac =
          r_vec.iter().filter(|&&r| (r - 1.0).abs() > cfg.clip_eps).count() as f32 / mb_size as f32;

        let surr1 = adv_t.clone() * ratio.clone();
        let surr2 = adv_t * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps);
        let pg_loss = -surr1.min_pair(surr2).mean();

        let v_loss = if cfg.clip_vloss {
          let v_unclipped = (new_val.clone() - ret_t.clone()).powf_scalar(2.0);
          let v_clipped =
            (old_val_t.clone() + (new_val - old_val_t).clamp(-cfg.clip_eps, cfg.clip_eps) - ret_t)
              .powf_scalar(2.0);
          v_unclipped.max_pair(v_clipped).mean() * 0.5
        } else {
          (new_val - ret_t).powf_scalar(2.0).mean() * 0.5
        };

        let ent_val = read_scalar(entropy.clone(), "ent")?;
        let total_loss = pg_loss + v_loss * cfg.vf_coef - entropy * cfg.ent_coef;
        let grads = total_loss.backward();
        let mut gp = GradientsParams::from_grads(grads, &net);
        let _ = clip_global_grad_norm(&net, &mut gp, cfg.max_grad_norm)?;
        net = opt.step(cur_lr, net, gp);

        ep_kl += kl;
        ep_clip += cfrac;
        ep_ent += ent_val;
        mb_cnt += 1;

        if let Some(tkl) = cfg.target_kl
          && kl > tkl
        {
          early_kl_stops += 1;
          break 'epochs;
        }
      }
    }

    if update % eval_every == 0 || update == cfg.total_updates {
      let eval_ret = eval_discrete(
        &net,
        if cfg.norm_obs { Some(&obs_rms) } else { None },
        &mut make_env,
        10,
        8888,
        device,
      )?;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      curve.push(PpoCurvePoint {
        env_steps: update * batch_size,
        eval_mean_return: eval_ret,
        approx_kl: ep_kl / mb_cnt.max(1) as f32,
        clip_fraction: ep_clip / mb_cnt.max(1) as f32,
        explained_variance: last_ev,
        entropy: ep_ent / mb_cnt.max(1) as f32,
      });
    }
  }

  let total_env_steps = cfg.total_updates * batch_size;
  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);
  let tail_k = curve.len().clamp(1, 3);
  let tail_mean =
    curve[curve.len() - tail_k..].iter().map(|c| c.eval_mean_return).sum::<f32>() / tail_k as f32;

  Ok(PpoRunReport {
    name: name.to_string(),
    env_name: env_name.to_string(),
    total_env_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_env_steps as f64 / elapsed.max(1e-9),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    tail_mean_eval_return: tail_mean,
    final_explained_variance: last_ev,
    early_kl_stops,
    curve,
  })
}

/// Trains Continuous DiagGaussian PPO on `Pendulum-v1` with observation & reward scaling.
pub fn train_ppo_pendulum(
  name: &str,
  cfg: PpoConfig,
  seed: u64,
  device: &BurnDevice,
) -> Result<PpoRunReport, String> {
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let obs_dim = Pendulum::OBS_DIM;
  let act_dim = Pendulum::ACT_DIM;
  let mut envs: Vec<Pendulum> =
    (0..cfg.num_envs).map(|i| Pendulum::new(seed + 200 + i as u64)).collect();
  let mut cur_obs: Vec<Vec<f32>> = envs.iter_mut().map(Pendulum::reset_vec).collect();
  let mut obs_rms = RunningMeanStd::new(obs_dim);
  let mut ret_rms = RunningMeanStd::new(1);
  let mut disc_ret = vec![0.0f32; cfg.num_envs];

  let mut net = PpoActorCritic::new(obs_dim, cfg.hidden, act_dim, cfg.ortho_init, &mut rng, device);
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-5).init();

  let batch_size = cfg.num_envs * cfg.rollout_steps;
  let mb_size = (batch_size / cfg.num_minibatches).max(1);
  let eval_every = (cfg.total_updates / 6).max(1);
  let log_2pi = (2.0 * PI).ln();

  let mut curve = Vec::new();
  let mut peak_eval = f32::NEG_INFINITY;
  let mut early_kl_stops = 0usize;
  let mut last_ev = 0.0f32;

  for update in 1..=cfg.total_updates {
    let cur_lr = if cfg.anneal_lr {
      cfg.lr * (1.0 - (update - 1) as f64 / cfg.total_updates as f64).max(0.05)
    } else {
      cfg.lr
    };

    let mut obs_store = Vec::with_capacity(batch_size * obs_dim);
    let mut act_store = Vec::with_capacity(batch_size);
    let mut old_lp_store = Vec::with_capacity(batch_size);
    let mut old_val_store = Vec::with_capacity(batch_size);

    let mut rew_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];
    let mut val_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];
    let mut term_buf = vec![vec![false; cfg.rollout_steps]; cfg.num_envs];
    let mut trunc_buf = vec![vec![false; cfg.rollout_steps]; cfg.num_envs];
    let mut final_val_buf = vec![vec![0.0f32; cfg.rollout_steps]; cfg.num_envs];

    for t in 0..cfg.rollout_steps {
      let mut step_obs = Vec::with_capacity(cfg.num_envs * obs_dim);
      for o in &cur_obs {
        if cfg.norm_obs {
          obs_rms.update_single(o);
          step_obs.extend_from_slice(&obs_rms.normalize_clipped(o, 10.0));
        } else {
          step_obs.extend_from_slice(o);
        }
      }
      obs_store.extend_from_slice(&step_obs);

      let obs_t =
        BurnTensor::<2>::from_data(TensorData::new(step_obs, [cfg.num_envs, obs_dim]), device);
      let (mean_t, vals_t) = net.forward(obs_t);
      let means =
        mean_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
      let lstd = net
        .actor_logstd
        .val()
        .clamp(-4.0, 1.5)
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?[0];
      let std = lstd.exp();
      let vals =
        vals_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;

      for e in 0..cfg.num_envs {
        let eps = rng.next_normal_f64() as f32;
        let act = means[e] + std * eps;
        let z = (act - means[e]) / std;
        let lp = -0.5 * (z * z + 2.0 * lstd + log_2pi);
        act_store.push(act);
        old_lp_store.push(lp);
        old_val_store.push(vals[e]);
        val_buf[e][t] = vals[e];

        let (next_obs, raw_r, term, trunc) = envs[e].step_vec(act);
        let scaled_r = if cfg.norm_reward {
          disc_ret[e] = disc_ret[e] * cfg.gamma + raw_r;
          ret_rms.update_single(&[disc_ret[e]]);
          if term || trunc {
            disc_ret[e] = 0.0;
          }
          (raw_r / ret_rms.std_scalar().max(1e-4)).clamp(-10.0, 10.0)
        } else {
          raw_r
        };
        rew_buf[e][t] = scaled_r;
        term_buf[e][t] = term;
        trunc_buf[e][t] = trunc;
        if trunc {
          let f_inp = if cfg.norm_obs {
            obs_rms.normalize_clipped(&next_obs, 10.0)
          } else {
            next_obs.clone()
          };
          let ft = BurnTensor::<2>::from_data(TensorData::new(f_inp, [1, obs_dim]), device);
          let (_, fv) = net.forward(ft);
          final_val_buf[e][t] =
            fv.detach().inner().to_data().try_to_vec::<f32>().map_err(|er| format!("{er:?}"))?[0];
        }
        cur_obs[e] = if term || trunc { envs[e].reset_vec() } else { next_obs };
      }
    }

    let mut last_flat = Vec::with_capacity(cfg.num_envs * obs_dim);
    for o in &cur_obs {
      if cfg.norm_obs {
        last_flat.extend_from_slice(&obs_rms.normalize_clipped(o, 10.0));
      } else {
        last_flat.extend_from_slice(o);
      }
    }
    let last_t =
      BurnTensor::<2>::from_data(TensorData::new(last_flat, [cfg.num_envs, obs_dim]), device);
    let (_, lv_t) = net.forward(last_t);
    let last_vals =
      lv_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;

    let mut adv_per_env = Vec::with_capacity(cfg.num_envs);
    let mut ret_per_env = Vec::with_capacity(cfg.num_envs);
    for e in 0..cfg.num_envs {
      let (adv, ret) = compute_gae(
        &rew_buf[e],
        &val_buf[e],
        &term_buf[e],
        &trunc_buf[e],
        &final_val_buf[e],
        last_vals[e],
        cfg.gamma,
        cfg.gae_lambda,
      );
      adv_per_env.push(adv);
      ret_per_env.push(ret);
    }

    let mut adv_flat = Vec::with_capacity(batch_size);
    let mut ret_flat = Vec::with_capacity(batch_size);
    for t in 0..cfg.rollout_steps {
      for e in 0..cfg.num_envs {
        adv_flat.push(adv_per_env[e][t]);
        ret_flat.push(ret_per_env[e][t]);
      }
    }
    last_ev = compute_explained_variance(&old_val_store, &ret_flat);

    let mut indices: Vec<usize> = (0..batch_size).collect();
    let mut ep_kl = 0.0f32;
    let mut ep_clip = 0.0f32;
    let mut ep_ent = 0.0f32;
    let mut mb_cnt = 0usize;

    'epochs: for _ in 0..cfg.update_epochs {
      rng.shuffle(&mut indices);
      for chunk in indices.chunks_exact(mb_size) {
        let mut mb_obs = Vec::with_capacity(mb_size * obs_dim);
        let mut mb_act = Vec::with_capacity(mb_size);
        let mut mb_old_lp = Vec::with_capacity(mb_size);
        let mut mb_old_val = Vec::with_capacity(mb_size);
        let mut mb_adv = Vec::with_capacity(mb_size);
        let mut mb_ret = Vec::with_capacity(mb_size);

        for &idx in chunk {
          let s = idx * obs_dim;
          mb_obs.extend_from_slice(&obs_store[s..s + obs_dim]);
          mb_act.push(act_store[idx]);
          mb_old_lp.push(old_lp_store[idx]);
          mb_old_val.push(old_val_store[idx]);
          mb_adv.push(adv_flat[idx]);
          mb_ret.push(ret_flat[idx]);
        }

        if cfg.norm_adv {
          let m = mb_adv.iter().sum::<f32>() / mb_size as f32;
          let sd =
            (mb_adv.iter().map(|&a| (a - m).powi(2)).sum::<f32>() / mb_size as f32 + 1e-8).sqrt();
          for a in &mut mb_adv {
            *a = (*a - m) / sd;
          }
        }

        let obs_t = BurnTensor::<2>::from_data(TensorData::new(mb_obs, [mb_size, obs_dim]), device);
        let act_t = BurnTensor::<2>::from_data(TensorData::new(mb_act, [mb_size, 1]), device);
        let old_lp_t = BurnTensor::<2>::from_data(TensorData::new(mb_old_lp, [mb_size, 1]), device);
        let old_val_t =
          BurnTensor::<2>::from_data(TensorData::new(mb_old_val, [mb_size, 1]), device);
        let adv_t = BurnTensor::<2>::from_data(TensorData::new(mb_adv, [mb_size, 1]), device);
        let ret_t = BurnTensor::<2>::from_data(TensorData::new(mb_ret, [mb_size, 1]), device);

        let (mean_t, new_val) = net.forward(obs_t);
        let logstd_t = net.log_std_broadcast(mb_size, act_dim, device);
        let std_t = logstd_t.clone().exp();
        let z = (act_t - mean_t) / std_t;
        let new_lp = ((z.clone() * z + logstd_t.clone() * 2.0 + log_2pi) * (-0.5)).sum_dim(1);
        let entropy = (logstd_t + (0.5 + 0.5 * log_2pi)).sum_dim(1).mean();

        let log_ratio = new_lp - old_lp_t;
        let ratio = log_ratio.clone().exp();
        let kl = read_scalar(((ratio.clone() - 1.0) - log_ratio).mean(), "kl")?;
        let r_vec = ratio
          .clone()
          .detach()
          .inner()
          .to_data()
          .try_to_vec::<f32>()
          .map_err(|e| format!("{e:?}"))?;
        let cfrac =
          r_vec.iter().filter(|&&r| (r - 1.0).abs() > cfg.clip_eps).count() as f32 / mb_size as f32;

        let surr1 = adv_t.clone() * ratio.clone();
        let surr2 = adv_t * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps);
        let pg_loss = -surr1.min_pair(surr2).mean();

        let v_unclipped = (new_val.clone() - ret_t.clone()).powf_scalar(2.0);
        let v_clipped =
          (old_val_t.clone() + (new_val - old_val_t).clamp(-cfg.clip_eps, cfg.clip_eps) - ret_t)
            .powf_scalar(2.0);
        let v_loss = v_unclipped.max_pair(v_clipped).mean() * 0.5;

        let ent_val = read_scalar(entropy.clone(), "ent")?;
        let total_loss = pg_loss + v_loss * cfg.vf_coef - entropy * cfg.ent_coef;
        let grads = total_loss.backward();
        let mut gp = GradientsParams::from_grads(grads, &net);
        let _ = clip_global_grad_norm(&net, &mut gp, cfg.max_grad_norm)?;
        net = opt.step(cur_lr, net, gp);

        ep_kl += kl;
        ep_clip += cfrac;
        ep_ent += ent_val;
        mb_cnt += 1;
        if let Some(tkl) = cfg.target_kl
          && kl > tkl
        {
          early_kl_stops += 1;
          break 'epochs;
        }
      }
    }

    if update % eval_every == 0 || update == cfg.total_updates {
      // Deterministic evaluation using mean action
      let mut eval_env = Pendulum::new(9090);
      let mut sum = 0.0f32;
      for _ in 0..10 {
        let mut obs = eval_env.reset_vec();
        loop {
          let inp = if cfg.norm_obs { obs_rms.normalize_clipped(&obs, 10.0) } else { obs.clone() };
          let x = BurnTensor::<2>::from_data(TensorData::new(inp, [1, obs_dim]), device);
          let (m_t, _) = net.forward(x);
          let u =
            m_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
          let (next, r, term, trunc) = eval_env.step_vec(u);
          sum += r;
          obs = next;
          if term || trunc {
            break;
          }
        }
      }
      let eval_ret = sum / 10.0;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      curve.push(PpoCurvePoint {
        env_steps: update * batch_size,
        eval_mean_return: eval_ret,
        approx_kl: ep_kl / mb_cnt.max(1) as f32,
        clip_fraction: ep_clip / mb_cnt.max(1) as f32,
        explained_variance: last_ev,
        entropy: ep_ent / mb_cnt.max(1) as f32,
      });
    }
  }

  let total_env_steps = cfg.total_updates * batch_size;
  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);
  let tail_k = curve.len().clamp(1, 3);
  let tail_mean =
    curve[curve.len() - tail_k..].iter().map(|c| c.eval_mean_return).sum::<f32>() / tail_k as f32;

  Ok(PpoRunReport {
    name: name.to_string(),
    env_name: "Pendulum-v1".to_string(),
    total_env_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_env_steps as f64 / elapsed.max(1e-9),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    tail_mean_eval_return: tail_mean,
    final_explained_variance: last_ev,
    early_kl_stops,
    curve,
  })
}
