use std::any::Any;
use std::collections::HashMap;
use std::f32::consts::PI;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{relu, softplus, tanh};
use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::envs::{ContBatch, ContinuousEnv, ContinuousReplayBuffer, Rng};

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

/// On-device Polyak soft target update via `ModuleVisitor` + `ModuleMapper`.
struct DetachedCollector {
  tensors: Vec<Box<dyn Any>>,
}

impl ModuleVisitor for DetachedCollector {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    self.tensors.push(Box::new(param.val().detach()));
  }
}

struct PolyakMapper {
  online: Vec<Box<dyn Any>>,
  cursor: usize,
  tau: f32,
  mismatches: usize,
}

impl ModuleMapper for PolyakMapper {
  fn map_float<const D: usize>(&mut self, param: Param<BurnTensor<D>>) -> Param<BurnTensor<D>> {
    let Some(boxed) = self.online.get(self.cursor) else {
      self.mismatches += 1;
      return param;
    };
    self.cursor += 1;
    let Some(on_t) = boxed.downcast_ref::<BurnTensor<D>>() else {
      self.mismatches += 1;
      return param;
    };
    let blended = if (self.tau - 1.0).abs() < 1e-7 {
      on_t.clone()
    } else {
      param.val().detach() * (1.0 - self.tau) + on_t.clone() * self.tau
    };
    Param::initialized(param.id, blended)
  }
}

pub fn polyak_update<M: Module>(online: &M, target: M, tau: f32) -> Result<M, String> {
  let mut col = DetachedCollector { tensors: Vec::new() };
  online.visit(&mut col);
  let expected = col.tensors.len();
  let mut mapper = PolyakMapper { online: col.tensors, cursor: 0, tau, mismatches: 0 };
  let updated = target.map(&mut mapper);
  if mapper.mismatches > 0 || mapper.cursor != expected {
    return Err(format!("polyak mismatch: cursor={} expected={}", mapper.cursor, expected));
  }
  Ok(updated)
}

/// Twin Q-Critic (`Q1(s, a)`, `Q2(s, a)`) shared by both TD3 and SAC (Clipped Double-Q).
#[derive(Module, Debug)]
pub struct TwinQCritic {
  q1_fc1: Linear,
  q1_fc2: Linear,
  q1_out: Linear,
  q2_fc1: Linear,
  q2_fc2: Linear,
  q2_out: Linear,
}

impl TwinQCritic {
  pub fn new(obs_dim: usize, act_dim: usize, hidden: usize, device: &BurnDevice) -> Self {
    let in_dim = obs_dim + act_dim;
    Self {
      q1_fc1: LinearConfig::new(in_dim, hidden).init(device),
      q1_fc2: LinearConfig::new(hidden, hidden).init(device),
      q1_out: LinearConfig::new(hidden, 1).init(device),
      q2_fc1: LinearConfig::new(in_dim, hidden).init(device),
      q2_fc2: LinearConfig::new(hidden, hidden).init(device),
      q2_out: LinearConfig::new(hidden, 1).init(device),
    }
  }

  pub fn from_deterministic(
    obs_dim: usize,
    act_dim: usize,
    hidden: usize,
    phase: f64,
    device: &BurnDevice,
  ) -> Self {
    let in_dim = obs_dim + act_dim;
    let mut c = Self::new(obs_dim, act_dim, hidden, device);
    c.q1_fc1 = set_linear_det(c.q1_fc1, in_dim, hidden, 0.22, phase + 0.1, device);
    c.q1_fc2 = set_linear_det(c.q1_fc2, hidden, hidden, 0.18, phase + 1.1, device);
    c.q1_out = set_linear_det(c.q1_out, hidden, 1, 0.14, phase + 2.1, device);
    c.q2_fc1 = set_linear_det(c.q2_fc1, in_dim, hidden, 0.22, phase + 3.1, device);
    c.q2_fc2 = set_linear_det(c.q2_fc2, hidden, hidden, 0.18, phase + 4.1, device);
    c.q2_out = set_linear_det(c.q2_out, hidden, 1, 0.14, phase + 5.1, device);
    c
  }

  pub fn forward_q1(&self, obs: BurnTensor<2>, act: BurnTensor<2>) -> BurnTensor<2> {
    let x = BurnTensor::cat(vec![obs, act], 1);
    let h = relu(self.q1_fc1.forward(x));
    let h = relu(self.q1_fc2.forward(h));
    self.q1_out.forward(h)
  }

  pub fn forward_both(
    &self,
    obs: BurnTensor<2>,
    act: BurnTensor<2>,
  ) -> (BurnTensor<2>, BurnTensor<2>) {
    let x = BurnTensor::cat(vec![obs, act], 1);
    let h1 = relu(self.q1_fc2.forward(relu(self.q1_fc1.forward(x.clone()))));
    let h2 = relu(self.q2_fc2.forward(relu(self.q2_fc1.forward(x))));
    (self.q1_out.forward(h1), self.q2_out.forward(h2))
  }

  pub fn export_q1_fc1_first8(&self) -> Result<Vec<f32>, String> {
    let mut m = HashMap::new();
    export_linear(&self.q1_fc1, "q1_fc1", &mut m)?;
    Ok(m.get("q1_fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default())
  }
}

/// Deterministic actor `mu_theta(s) = act_scale * tanh(MLP(s))` for TD3.
#[derive(Module, Debug)]
pub struct Td3Actor {
  fc1: Linear,
  fc2: Linear,
  out: Linear,
  act_scale: f32,
}

impl Td3Actor {
  pub fn new(
    obs_dim: usize,
    act_dim: usize,
    hidden: usize,
    act_scale: f32,
    device: &BurnDevice,
  ) -> Self {
    Self {
      fc1: LinearConfig::new(obs_dim, hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      out: LinearConfig::new(hidden, act_dim).init(device),
      act_scale,
    }
  }

  pub fn from_deterministic(
    obs_dim: usize,
    act_dim: usize,
    hidden: usize,
    act_scale: f32,
    phase: f64,
    device: &BurnDevice,
  ) -> Self {
    let mut a = Self::new(obs_dim, act_dim, hidden, act_scale, device);
    a.fc1 = set_linear_det(a.fc1, obs_dim, hidden, 0.22, phase + 0.2, device);
    a.fc2 = set_linear_det(a.fc2, hidden, hidden, 0.18, phase + 1.2, device);
    a.out = set_linear_det(a.out, hidden, act_dim, 0.14, phase + 2.2, device);
    a
  }

  pub fn forward(&self, obs: BurnTensor<2>) -> BurnTensor<2> {
    let h = relu(self.fc1.forward(obs));
    let h = relu(self.fc2.forward(h));
    tanh(self.out.forward(h)) * self.act_scale
  }

  pub fn export_fc1_first8(&self) -> Result<Vec<f32>, String> {
    let mut m = HashMap::new();
    export_linear(&self.fc1, "fc1", &mut m)?;
    Ok(m.get("fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default())
  }
}

/// Stochastic Tanh-Squashed Gaussian Actor for SAC.
#[derive(Module, Debug)]
pub struct SacActor {
  fc1: Linear,
  fc2: Linear,
  mean_head: Linear,
  log_std_head: Linear,
  act_scale: f32,
}

impl SacActor {
  const LOG_STD_MIN: f32 = -5.0;
  const LOG_STD_MAX: f32 = 2.0;

  pub fn new(
    obs_dim: usize,
    act_dim: usize,
    hidden: usize,
    act_scale: f32,
    device: &BurnDevice,
  ) -> Self {
    Self {
      fc1: LinearConfig::new(obs_dim, hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      mean_head: LinearConfig::new(hidden, act_dim).init(device),
      log_std_head: LinearConfig::new(hidden, act_dim).init(device),
      act_scale,
    }
  }

  pub fn from_deterministic(
    obs_dim: usize,
    act_dim: usize,
    hidden: usize,
    act_scale: f32,
    phase: f64,
    device: &BurnDevice,
  ) -> Self {
    let mut a = Self::new(obs_dim, act_dim, hidden, act_scale, device);
    a.fc1 = set_linear_det(a.fc1, obs_dim, hidden, 0.22, phase + 0.3, device);
    a.fc2 = set_linear_det(a.fc2, hidden, hidden, 0.18, phase + 1.3, device);
    a.mean_head = set_linear_det(a.mean_head, hidden, act_dim, 0.14, phase + 2.3, device);
    a.log_std_head = set_linear_det(a.log_std_head, hidden, act_dim, 0.10, phase + 3.3, device);
    a
  }

  pub fn forward_params(&self, obs: BurnTensor<2>) -> (BurnTensor<2>, BurnTensor<2>) {
    let h = relu(self.fc1.forward(obs));
    let h = relu(self.fc2.forward(h));
    let mean = self.mean_head.forward(h.clone());
    // Smooth tanh-bounded log_std in [LOG_STD_MIN, LOG_STD_MAX] (CleanRL SAC convention)
    let raw_ls = tanh(self.log_std_head.forward(h));
    let log_std = raw_ls * (0.5 * (Self::LOG_STD_MAX - Self::LOG_STD_MIN))
      + 0.5 * (Self::LOG_STD_MAX + Self::LOG_STD_MIN);
    (mean, log_std)
  }

  /// Reparameterized sample `(action, log_prob)` given externally drawn standard normal `eps`.
  ///
  /// Uses the exact overflow/NaN-safe Jacobian formula:
  /// `log(1 - tanh(u)^2) = 2 * (ln(2) - u - softplus(-2 * u))`
  /// plus action-scale Jacobian term `-log(act_scale)` per dimension.
  pub fn sample_with_eps(
    &self,
    obs: BurnTensor<2>,
    eps: BurnTensor<2>,
  ) -> (BurnTensor<2>, BurnTensor<2>) {
    let (mean, log_std) = self.forward_params(obs);
    let std = log_std.clone().exp();
    let u = mean.clone() + std.clone() * eps;
    let squashed = tanh(u.clone());
    let action = squashed * self.act_scale;
    let log_prob = squashed_gaussian_log_prob(u, mean, log_std, self.act_scale);
    (action, log_prob)
  }

  pub fn deterministic_action(&self, obs: BurnTensor<2>) -> BurnTensor<2> {
    let (mean, _) = self.forward_params(obs);
    tanh(mean) * self.act_scale
  }

  pub fn export_fc1_first8(&self) -> Result<Vec<f32>, String> {
    let mut m = HashMap::new();
    export_linear(&self.fc1, "fc1", &mut m)?;
    Ok(m.get("fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default())
  }
}

/// Numerically stable Tanh-Squashed Gaussian log probability (zero `NaN` even at `|u| = 20`).
pub fn squashed_gaussian_log_prob(
  u: BurnTensor<2>,
  mean: BurnTensor<2>,
  log_std: BurnTensor<2>,
  act_scale: f32,
) -> BurnTensor<2> {
  let std = log_std.clone().exp();
  let z = (u.clone() - mean) / std;
  let log_2pi = (2.0 * PI).ln();
  let base_lp = ((z.clone() * z + log_std * 2.0 + log_2pi) * (-0.5)).sum_dim(1);
  // log(1 - tanh(u)^2) = 2 * (ln(2) - u - softplus(-2*u))
  let ln2 = 2.0f32.ln();
  let log_det_tanh = ((u.clone() * (-1.0) + ln2) - softplus(u * (-2.0), 1.0)) * 2.0;
  let log_scale = act_scale.ln();
  let correction = (log_det_tanh + log_scale).sum_dim(1);
  base_lp - correction
}

/// Standalone learnable log-temperature `log(alpha)` module for SAC dual optimization.
#[derive(Module, Debug)]
pub struct AlphaModule {
  pub log_alpha: Param<BurnTensor<1>>,
}

impl AlphaModule {
  pub fn new(init_log_alpha: f32, device: &BurnDevice) -> Self {
    let t =
      BurnTensor::<1>::from_data(TensorData::new(vec![init_log_alpha], [1]), device).require_grad();
    Self { log_alpha: Param::from_tensor(t) }
  }

  pub fn alpha_scalar(&self) -> Result<f32, String> {
    Ok(
      self
        .log_alpha
        .val()
        .exp()
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("read alpha: {e:?}"))?[0],
    )
  }
}

fn read_scalar(t: BurnTensor<1>, tag: &str) -> Result<f32, String> {
  Ok(t.inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{tag}: {e:?}"))?[0])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V05ParitySnapshot {
  pub extreme_u_log_probs: Vec<f32>,
  pub sac_critic_loss: f32,
  pub sac_actor_loss: f32,
  pub sac_alpha_loss: f32,
  pub sac_post_alpha: f32,
  pub sac_post_critic_q1_fc1_first8: Vec<f32>,
  pub sac_post_actor_fc1_first8: Vec<f32>,
  pub sac_post_polyak_target_q1_fc1_first8: Vec<f32>,
  pub td3_critic_loss: f32,
  pub td3_actor_loss: f32,
  pub td3_post_actor_fc1_first8: Vec<f32>,
}

/// Deterministic 1-step parity check covering:
/// 1. Extreme `u = +-15.0` Tanh-Gaussian Jacobian stability
/// 2. Full SAC 1-step (Twin Critic + Isolated Actor + Alpha dual + Polyak target)
/// 3. Full TD3 1-step (Clipped Double-Q Critic + Delayed Actor)
pub fn run_deterministic_v05_parity(device: &BurnDevice) -> Result<V05ParitySnapshot, String> {
  // 1. Extreme u = +-15.0 Jacobian stability check
  let ext_u =
    BurnTensor::<2>::from_data(TensorData::new(vec![15.0f32, -15.0, 0.5, -2.5], [2, 2]), device);
  let ext_m =
    BurnTensor::<2>::from_data(TensorData::new(vec![0.1f32, -0.2, 0.0, 0.3], [2, 2]), device);
  let ext_ls =
    BurnTensor::<2>::from_data(TensorData::new(vec![-0.5f32, 0.1, -0.3, -0.1], [2, 2]), device);
  let ext_lp = squashed_gaussian_log_prob(ext_u, ext_m, ext_ls, 2.0)
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("ext lp: {e:?}"))?;

  let obs_dim = 3;
  let act_dim = 1;
  let hidden = 16;
  let b = 8;
  let act_scale = 2.0f32;
  let gamma = 0.99f32;
  let tau = 0.05f32;

  let obs = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * obs_dim, 0.8, 0.31, 0.2), [b, obs_dim]),
    device,
  );
  let next_obs = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * obs_dim, 0.8, 0.37, 1.1), [b, obs_dim]),
    device,
  );
  let act = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * act_dim, 1.4, 0.41, 0.7), [b, act_dim]),
    device,
  );
  let rew = BurnTensor::<2>::from_data(
    TensorData::new((0..b).map(|i| -0.5 - 0.1 * i as f32).collect(), [b, 1]),
    device,
  );
  let term = BurnTensor::<2>::from_data(
    TensorData::new((0..b).map(|i| if i == 6 { 1.0 } else { 0.0 }).collect(), [b, 1]),
    device,
  );
  let eps_next = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * act_dim, 0.9, 0.53, 0.4), [b, act_dim]),
    device,
  );
  let eps_cur = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * act_dim, 0.9, 0.61, 0.9), [b, act_dim]),
    device,
  );

  // 2. Full SAC 1-step parity
  let sac_actor = SacActor::from_deterministic(obs_dim, act_dim, hidden, act_scale, 0.0, device);
  let sac_critic = TwinQCritic::from_deterministic(obs_dim, act_dim, hidden, 10.0, device);
  let sac_target = TwinQCritic::from_deterministic(obs_dim, act_dim, hidden, 20.0, device);
  let alpha_mod = AlphaModule::new(-0.7, device);

  let mut opt_c = AdamConfig::new().with_epsilon(1e-8).init();
  let mut opt_a = AdamConfig::new().with_epsilon(1e-8).init();
  let mut opt_al = AdamConfig::new().with_epsilon(1e-8).init();

  let alpha_val = alpha_mod.alpha_scalar()?;
  let (next_a, next_lp) = sac_actor.sample_with_eps(next_obs.clone(), eps_next);
  let (tq1, tq2) = sac_target.forward_both(next_obs.clone(), next_a.detach());
  let min_tq = tq1.min_pair(tq2).detach() - next_lp.detach() * alpha_val;
  let not_done = BurnTensor::<2>::ones([b, 1], device) - term.clone();
  let y_sac = (rew.clone() + not_done.clone() * min_tq * gamma).detach();

  let (q1, q2) = sac_critic.forward_both(obs.clone(), act.clone());
  let c_loss = (q1 - y_sac.clone()).powf_scalar(2.0).mean() + (q2 - y_sac).powf_scalar(2.0).mean();
  let sac_c_loss_val = read_scalar(c_loss.clone(), "sac_c_loss")?;
  let c_grads = c_loss.backward();
  let c_gp = GradientsParams::from_grads(c_grads, &sac_critic);
  let sac_critic = opt_c.step(1e-3, sac_critic, c_gp);

  // Actor loss with critic parameters isolated via `.no_grad()`
  let critic_frozen = sac_critic.clone().no_grad();
  let (pi_a, pi_lp) = sac_actor.sample_with_eps(obs.clone(), eps_cur);
  let (aq1, aq2) = critic_frozen.forward_both(obs.clone(), pi_a);
  let min_aq = aq1.min_pair(aq2);
  let a_loss = (pi_lp.clone() * alpha_val - min_aq).mean();
  let sac_a_loss_val = read_scalar(a_loss.clone(), "sac_a_loss")?;
  let a_grads = a_loss.backward();
  let a_gp = GradientsParams::from_grads(a_grads, &sac_actor);
  let sac_actor = opt_a.step(1e-3, sac_actor, a_gp);

  // Alpha dual update: -log_alpha * (log_pi + target_entropy).detach()
  let target_entropy = -(act_dim as f32);
  let al_loss =
    (-(alpha_mod.log_alpha.val().unsqueeze::<2>()) * (pi_lp.detach() + target_entropy)).mean();
  let sac_al_loss_val = read_scalar(al_loss.clone(), "sac_al_loss")?;
  let al_grads = al_loss.backward();
  let al_gp = GradientsParams::from_grads(al_grads, &alpha_mod);
  let alpha_mod = opt_al.step(1e-3, alpha_mod, al_gp);
  let sac_post_alpha = alpha_mod.alpha_scalar()?;

  let sac_target = polyak_update(&sac_critic, sac_target, tau)?;

  // 3. Full TD3 1-step parity
  let td3_actor = Td3Actor::from_deterministic(obs_dim, act_dim, hidden, act_scale, 30.0, device);
  let td3_target_actor =
    Td3Actor::from_deterministic(obs_dim, act_dim, hidden, act_scale, 40.0, device);
  let td3_critic = TwinQCritic::from_deterministic(obs_dim, act_dim, hidden, 50.0, device);
  let td3_target_critic = TwinQCritic::from_deterministic(obs_dim, act_dim, hidden, 60.0, device);
  let mut td3_opt_c = AdamConfig::new().with_epsilon(1e-8).init();
  let mut td3_opt_a = AdamConfig::new().with_epsilon(1e-8).init();

  let smooth_noise = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(b * act_dim, 0.3, 0.71, 0.5), [b, act_dim]),
    device,
  )
  .clamp(-0.5, 0.5);
  let td3_next_a = (td3_target_actor.forward(next_obs.clone()).detach() + smooth_noise)
    .clamp(-act_scale, act_scale);
  let (ttq1, ttq2) = td3_target_critic.forward_both(next_obs, td3_next_a);
  let y_td3 = (rew + not_done * ttq1.min_pair(ttq2).detach() * gamma).detach();

  let (tq1_cur, tq2_cur) = td3_critic.forward_both(obs.clone(), act);
  let td3_c_loss =
    (tq1_cur - y_td3.clone()).powf_scalar(2.0).mean() + (tq2_cur - y_td3).powf_scalar(2.0).mean();
  let td3_c_val = read_scalar(td3_c_loss.clone(), "td3_c_loss")?;
  let tc_grads = td3_c_loss.backward();
  let tc_gp = GradientsParams::from_grads(tc_grads, &td3_critic);
  let td3_critic = td3_opt_c.step(1e-3, td3_critic, tc_gp);

  let td3_frozen_c = td3_critic.clone().no_grad();
  let td3_a_loss = -td3_frozen_c
    .forward_q1(
      obs,
      td3_actor.forward(BurnTensor::<2>::from_data(
        TensorData::new(det_vec(b * obs_dim, 0.8, 0.31, 0.2), [b, obs_dim]),
        device,
      )),
    )
    .mean();
  let td3_a_val = read_scalar(td3_a_loss.clone(), "td3_a_loss")?;
  let ta_grads = td3_a_loss.backward();
  let ta_gp = GradientsParams::from_grads(ta_grads, &td3_actor);
  let td3_actor = td3_opt_a.step(1e-3, td3_actor, ta_gp);

  Ok(V05ParitySnapshot {
    extreme_u_log_probs: ext_lp,
    sac_critic_loss: sac_c_loss_val,
    sac_actor_loss: sac_a_loss_val,
    sac_alpha_loss: sac_al_loss_val,
    sac_post_alpha,
    sac_post_critic_q1_fc1_first8: sac_critic.export_q1_fc1_first8()?,
    sac_post_actor_fc1_first8: sac_actor.export_fc1_first8()?,
    sac_post_polyak_target_q1_fc1_first8: sac_target.export_q1_fc1_first8()?,
    td3_critic_loss: td3_c_val,
    td3_actor_loss: td3_a_val,
    td3_post_actor_fc1_first8: td3_actor.export_fc1_first8()?,
  })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaCurvePoint {
  pub step: usize,
  pub eval_mean_return: f32,
  pub alpha: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaRunReport {
  pub algorithm: String,
  pub env_name: String,
  pub total_steps: usize,
  pub elapsed_sec: f64,
  pub steps_per_sec: f64,
  pub peak_eval_return: f32,
  pub final_eval_return: f32,
  pub final_alpha: Option<f32>,
  pub curve: Vec<ArenaCurvePoint>,
}

fn batch_to_tensors(
  batch: &ContBatch,
  obs_dim: usize,
  act_dim: usize,
  device: &BurnDevice,
) -> (BurnTensor<2>, BurnTensor<2>, BurnTensor<2>, BurnTensor<2>, BurnTensor<2>) {
  let b = batch.rewards.len();
  (
    BurnTensor::<2>::from_data(TensorData::new(batch.obs.clone(), [b, obs_dim]), device),
    BurnTensor::<2>::from_data(TensorData::new(batch.next_obs.clone(), [b, obs_dim]), device),
    BurnTensor::<2>::from_data(TensorData::new(batch.actions.clone(), [b, act_dim]), device),
    BurnTensor::<2>::from_data(TensorData::new(batch.rewards.clone(), [b, 1]), device),
    BurnTensor::<2>::from_data(TensorData::new(batch.terminated.clone(), [b, 1]), device),
  )
}

fn sample_normal_tensor(
  rows: usize,
  cols: usize,
  rng: &mut Rng,
  device: &BurnDevice,
) -> BurnTensor<2> {
  let vals: Vec<f32> = (0..rows * cols).map(|_| rng.next_normal_f64() as f32).collect();
  BurnTensor::<2>::from_data(TensorData::new(vals, [rows, cols]), device)
}

/// Trains TD3 (Twin Delayed DDPG) on any `ContinuousEnv`.
pub fn train_td3<E: ContinuousEnv>(
  env_name: &str,
  total_steps: usize,
  warmup_steps: usize,
  hidden: usize,
  seed: u64,
  device: &BurnDevice,
  mut make_env: impl FnMut(u64) -> E,
) -> Result<ArenaRunReport, String> {
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let mut env = make_env(seed + 10);
  let obs_dim = env.obs_dim();
  let act_dim = env.act_dim();
  let act_scale = env.act_scale();

  let mut actor = Td3Actor::new(obs_dim, act_dim, hidden, act_scale, device);
  let mut target_actor =
    polyak_update(&actor, Td3Actor::new(obs_dim, act_dim, hidden, act_scale, device), 1.0)?;
  let mut critic = TwinQCritic::new(obs_dim, act_dim, hidden, device);
  let mut target_critic =
    polyak_update(&critic, TwinQCritic::new(obs_dim, act_dim, hidden, device), 1.0)?;

  let mut opt_a = AdamConfig::new().with_epsilon(1e-8).init();
  let mut opt_c = AdamConfig::new().with_epsilon(1e-8).init();
  let mut buf = ContinuousReplayBuffer::new(40_000, obs_dim, act_dim);

  let batch_size = 64usize;
  let gamma = 0.99f32;
  let tau = 0.005f32;
  let policy_delay = 2usize;
  let eval_every = (total_steps / 5).max(1);

  let mut obs = env.reset_vec();
  let mut curve = Vec::new();
  let mut peak_eval = f32::NEG_INFINITY;
  let mut grad_steps = 0usize;

  for step in 1..=total_steps {
    let act: Vec<f32> = if step <= warmup_steps {
      (0..act_dim).map(|_| rng.uniform_f64(-act_scale as f64, act_scale as f64) as f32).collect()
    } else {
      let x = BurnTensor::<2>::from_data(TensorData::new(obs.clone(), [1, obs_dim]), device);
      let raw = actor
        .forward(x)
        .detach()
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
      raw
        .into_iter()
        .map(|a| {
          (a + (0.15 * act_scale) * rng.next_normal_f64() as f32).clamp(-act_scale, act_scale)
        })
        .collect()
    };

    let (next_obs, r, term, trunc) = env.step_vec(&act);
    buf.push(&obs, &act, r, &next_obs, term);
    obs = if term || trunc { env.reset_vec() } else { next_obs };

    if step > warmup_steps && step % 2 == 0 && buf.len() >= batch_size {
      grad_steps += 1;
      let batch = buf.sample(batch_size, &mut rng)?;
      let (o_t, no_t, a_t, r_t, term_t) = batch_to_tensors(&batch, obs_dim, act_dim, device);

      let noise = (sample_normal_tensor(batch_size, act_dim, &mut rng, device) * (0.2 * act_scale))
        .clamp(-0.5 * act_scale, 0.5 * act_scale);
      let next_a =
        (target_actor.forward(no_t.clone()).detach() + noise).clamp(-act_scale, act_scale);
      let (tq1, tq2) = target_critic.forward_both(no_t, next_a);
      let not_done = BurnTensor::<2>::ones([batch_size, 1], device) - term_t;
      let y = (r_t + not_done * tq1.min_pair(tq2).detach() * gamma).detach();

      let (q1, q2) = critic.forward_both(o_t.clone(), a_t);
      let c_loss = (q1 - y.clone()).powf_scalar(2.0).mean() + (q2 - y).powf_scalar(2.0).mean();
      let cg = c_loss.backward();
      let cgp = GradientsParams::from_grads(cg, &critic);
      critic = opt_c.step(1e-3, critic, cgp);

      if grad_steps.is_multiple_of(policy_delay) {
        let frozen_c = critic.clone().no_grad();
        let a_loss = -frozen_c.forward_q1(o_t.clone(), actor.forward(o_t)).mean();
        let ag = a_loss.backward();
        let agp = GradientsParams::from_grads(ag, &actor);
        actor = opt_a.step(1e-3, actor, agp);
        target_actor = polyak_update(&actor, target_actor, tau)?;
        target_critic = polyak_update(&critic, target_critic, tau)?;
      }
    }

    if step % eval_every == 0 || step == total_steps {
      let mut eval_env = make_env(9999);
      let mut sum = 0.0f32;
      for _ in 0..10 {
        let mut eo = eval_env.reset_vec();
        loop {
          let x = BurnTensor::<2>::from_data(TensorData::new(eo, [1, obs_dim]), device);
          let act_v = actor
            .forward(x)
            .detach()
            .inner()
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))?;
          let (nx, er, et, etr) = eval_env.step_vec(&act_v);
          sum += er;
          eo = nx;
          if et || etr {
            break;
          }
        }
      }
      let eval_ret = sum / 10.0;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      curve.push(ArenaCurvePoint { step, eval_mean_return: eval_ret, alpha: None });
    }
  }

  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);
  Ok(ArenaRunReport {
    algorithm: "TD3".to_string(),
    env_name: env_name.to_string(),
    total_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_steps as f64 / elapsed.max(1e-9),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    final_alpha: None,
    curve,
  })
}

/// Trains SAC (Soft Actor-Critic with automatic entropy temperature tuning) on any `ContinuousEnv`.
pub fn train_sac<E: ContinuousEnv>(
  env_name: &str,
  total_steps: usize,
  warmup_steps: usize,
  hidden: usize,
  seed: u64,
  device: &BurnDevice,
  mut make_env: impl FnMut(u64) -> E,
) -> Result<ArenaRunReport, String> {
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let mut env = make_env(seed + 10);
  let obs_dim = env.obs_dim();
  let act_dim = env.act_dim();
  let act_scale = env.act_scale();

  let mut actor = SacActor::new(obs_dim, act_dim, hidden, act_scale, device);
  let mut critic = TwinQCritic::new(obs_dim, act_dim, hidden, device);
  let mut target_critic =
    polyak_update(&critic, TwinQCritic::new(obs_dim, act_dim, hidden, device), 1.0)?;
  let mut alpha_mod = AlphaModule::new(-1.0, device);

  let mut opt_a = AdamConfig::new().with_epsilon(1e-8).init();
  let mut opt_c = AdamConfig::new().with_epsilon(1e-8).init();
  let mut opt_al = AdamConfig::new().with_epsilon(1e-8).init();
  let mut buf = ContinuousReplayBuffer::new(40_000, obs_dim, act_dim);

  let batch_size = 64usize;
  let gamma = 0.99f32;
  let tau = 0.005f32;
  let target_entropy = -(act_dim as f32);
  let eval_every = (total_steps / 5).max(1);

  let mut obs = env.reset_vec();
  let mut curve = Vec::new();
  let mut peak_eval = f32::NEG_INFINITY;

  for step in 1..=total_steps {
    let act: Vec<f32> = if step <= warmup_steps {
      (0..act_dim).map(|_| rng.uniform_f64(-act_scale as f64, act_scale as f64) as f32).collect()
    } else {
      let x = BurnTensor::<2>::from_data(TensorData::new(obs.clone(), [1, obs_dim]), device);
      let eps = sample_normal_tensor(1, act_dim, &mut rng, device);
      let (a_t, _) = actor.sample_with_eps(x, eps);
      a_t.detach().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?
    };

    let (next_obs, r, term, trunc) = env.step_vec(&act);
    buf.push(&obs, &act, r, &next_obs, term);
    obs = if term || trunc { env.reset_vec() } else { next_obs };

    if step > warmup_steps && step % 2 == 0 && buf.len() >= batch_size {
      let batch = buf.sample(batch_size, &mut rng)?;
      let (o_t, no_t, a_t, r_t, term_t) = batch_to_tensors(&batch, obs_dim, act_dim, device);
      let alpha_val = alpha_mod.alpha_scalar()?;

      // 1. Twin Critic update
      let eps_next = sample_normal_tensor(batch_size, act_dim, &mut rng, device);
      let (next_a, next_lp) = actor.sample_with_eps(no_t.clone(), eps_next);
      let (tq1, tq2) = target_critic.forward_both(no_t, next_a.detach());
      let not_done = BurnTensor::<2>::ones([batch_size, 1], device) - term_t;
      let y = (r_t
        + not_done * (tq1.min_pair(tq2).detach() - next_lp.detach() * alpha_val) * gamma)
        .detach();

      let (q1, q2) = critic.forward_both(o_t.clone(), a_t);
      let c_loss = (q1 - y.clone()).powf_scalar(2.0).mean() + (q2 - y).powf_scalar(2.0).mean();
      let cg = c_loss.backward();
      let cgp = GradientsParams::from_grads(cg, &critic);
      critic = opt_c.step(1e-3, critic, cgp);

      // 2. Isolated Actor update (critic frozen via `.no_grad()`)
      let frozen_c = critic.clone().no_grad();
      let eps_cur = sample_normal_tensor(batch_size, act_dim, &mut rng, device);
      let (pi_a, pi_lp) = actor.sample_with_eps(o_t.clone(), eps_cur);
      let (aq1, aq2) = frozen_c.forward_both(o_t, pi_a);
      let a_loss = (pi_lp.clone() * alpha_val - aq1.min_pair(aq2)).mean();
      let ag = a_loss.backward();
      let agp = GradientsParams::from_grads(ag, &actor);
      actor = opt_a.step(1e-3, actor, agp);

      // 3. Automatic entropy temperature dual update
      let al_loss =
        (-(alpha_mod.log_alpha.val().unsqueeze::<2>()) * (pi_lp.detach() + target_entropy)).mean();
      let alg = al_loss.backward();
      let algp = GradientsParams::from_grads(alg, &alpha_mod);
      alpha_mod = opt_al.step(1e-3, alpha_mod, algp);

      // 4. Polyak soft target critic update
      target_critic = polyak_update(&critic, target_critic, tau)?;
    }

    if step % eval_every == 0 || step == total_steps {
      let mut eval_env = make_env(9999);
      let mut sum = 0.0f32;
      for _ in 0..10 {
        let mut eo = eval_env.reset_vec();
        loop {
          let x = BurnTensor::<2>::from_data(TensorData::new(eo, [1, obs_dim]), device);
          let act_v = actor
            .deterministic_action(x)
            .detach()
            .inner()
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|e| format!("{e:?}"))?;
          let (nx, er, et, etr) = eval_env.step_vec(&act_v);
          sum += er;
          eo = nx;
          if et || etr {
            break;
          }
        }
      }
      let eval_ret = sum / 10.0;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      let cur_alpha = alpha_mod.alpha_scalar()?;
      curve.push(ArenaCurvePoint { step, eval_mean_return: eval_ret, alpha: Some(cur_alpha) });
    }
  }

  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);
  let final_alpha = alpha_mod.alpha_scalar()?;
  Ok(ArenaRunReport {
    algorithm: "SAC".to_string(),
    env_name: env_name.to_string(),
    total_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_steps as f64 / elapsed.max(1e-9),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    final_alpha: Some(final_alpha),
    curve,
  })
}
