use std::collections::HashMap;
use std::f64::consts::PI;

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::tanh;
use burn::tensor::{Device as BurnDevice, Int, Tensor as BurnTensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::distributions::{CategoricalDist, DiagGaussianDist, Rng, clip_global_grad_norm};

/// Exact Gymnasium `CartPole-v1` physics with deterministic per-env PRNG.
#[derive(Debug, Clone)]
pub struct CartPole {
  pub max_steps: usize,
  state: [f64; 4],
  steps: usize,
  rng: Rng,
}

impl CartPole {
  pub const OBS_DIM: usize = 4;
  pub const NUM_ACTIONS: usize = 2;
  const GRAVITY: f64 = 9.8;
  const MASSCART: f64 = 1.0;
  const MASSPOLE: f64 = 0.1;
  const TOTAL_MASS: f64 = Self::MASSCART + Self::MASSPOLE;
  const LENGTH: f64 = 0.5;
  const POLEMASS_LENGTH: f64 = Self::MASSPOLE * Self::LENGTH;
  const FORCE_MAG: f64 = 10.0;
  const TAU: f64 = 0.02;
  const THETA_THRESHOLD_RAD: f64 = 12.0 * 2.0 * PI / 360.0;
  const X_THRESHOLD: f64 = 2.4;

  pub fn new(seed: u64) -> Self {
    let mut env = Self { max_steps: 500, state: [0.0; 4], steps: 0, rng: Rng::from_seed(seed) };
    let _ = env.reset();
    env
  }

  pub fn reset(&mut self) -> [f32; 4] {
    for slot in &mut self.state {
      *slot = self.rng.uniform_f64(-0.05, 0.05);
    }
    self.steps = 0;
    self.obs()
  }

  #[inline]
  fn obs(&self) -> [f32; 4] {
    [self.state[0] as f32, self.state[1] as f32, self.state[2] as f32, self.state[3] as f32]
  }

  pub fn step(&mut self, action: usize) -> ([f32; 4], f32, bool, bool) {
    let [mut x, mut x_dot, mut theta, mut theta_dot] = self.state;
    let force = if action == 1 { Self::FORCE_MAG } else { -Self::FORCE_MAG };
    let costheta = theta.cos();
    let sintheta = theta.sin();

    let temp =
      (force + Self::POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / Self::TOTAL_MASS;
    let thetaacc = (Self::GRAVITY * sintheta - costheta * temp)
      / (Self::LENGTH * (4.0 / 3.0 - Self::MASSPOLE * costheta * costheta / Self::TOTAL_MASS));
    let xacc = temp - Self::POLEMASS_LENGTH * thetaacc * costheta / Self::TOTAL_MASS;

    x += Self::TAU * x_dot;
    x_dot += Self::TAU * xacc;
    theta += Self::TAU * theta_dot;
    theta_dot += Self::TAU * thetaacc;

    self.state = [x, x_dot, theta, theta_dot];
    self.steps += 1;

    let terminated = x < -Self::X_THRESHOLD
      || x > Self::X_THRESHOLD
      || theta < -Self::THETA_THRESHOLD_RAD
      || theta > Self::THETA_THRESHOLD_RAD;
    let truncated = !terminated && self.steps >= self.max_steps;
    let reward = if terminated { 0.0 } else { 1.0 };
    (self.obs(), reward, terminated, truncated)
  }
}

/// Separate-trunk Actor-Critic network (prevents noisy value gradients from destabilizing policy).
#[derive(Module, Debug)]
pub struct ActorCriticNet {
  actor_fc1: Linear,
  actor_fc2: Linear,
  actor_out: Linear,
  critic_fc1: Linear,
  critic_fc2: Linear,
  critic_out: Linear,
}

impl ActorCriticNet {
  pub fn new(obs_dim: usize, hidden: usize, num_actions: usize, device: &BurnDevice) -> Self {
    Self {
      actor_fc1: LinearConfig::new(obs_dim, hidden).init(device),
      actor_fc2: LinearConfig::new(hidden, hidden).init(device),
      actor_out: LinearConfig::new(hidden, num_actions).init(device),
      critic_fc1: LinearConfig::new(obs_dim, hidden).init(device),
      critic_fc2: LinearConfig::new(hidden, hidden).init(device),
      critic_out: LinearConfig::new(hidden, 1).init(device),
    }
  }

  pub fn from_deterministic(
    obs_dim: usize,
    hidden: usize,
    num_actions: usize,
    device: &BurnDevice,
  ) -> Self {
    let mut net = Self::new(obs_dim, hidden, num_actions, device);
    net.actor_fc1 = set_linear_det(net.actor_fc1, obs_dim, hidden, 0.25, 0.1, device);
    net.actor_fc2 = set_linear_det(net.actor_fc2, hidden, hidden, 0.20, 1.1, device);
    net.actor_out = set_linear_det(net.actor_out, hidden, num_actions, 0.15, 2.1, device);
    net.critic_fc1 = set_linear_det(net.critic_fc1, obs_dim, hidden, 0.25, 3.1, device);
    net.critic_fc2 = set_linear_det(net.critic_fc2, hidden, hidden, 0.20, 4.1, device);
    net.critic_out = set_linear_det(net.critic_out, hidden, 1, 0.15, 5.1, device);
    net
  }

  pub fn forward(&self, x: BurnTensor<2>) -> (BurnTensor<2>, BurnTensor<2>) {
    let a = tanh(self.actor_fc1.forward(x.clone()));
    let a = tanh(self.actor_fc2.forward(a));
    let logits = self.actor_out.forward(a);

    let c = tanh(self.critic_fc1.forward(x));
    let c = tanh(self.critic_fc2.forward(c));
    let value = self.critic_out.forward(c);
    (logits, value)
  }

  pub fn export_pytorch_weights(&self) -> Result<HashMap<String, Vec<f32>>, String> {
    let mut out = HashMap::new();
    export_linear(&self.actor_fc1, "actor_fc1", &mut out)?;
    export_linear(&self.actor_fc2, "actor_fc2", &mut out)?;
    export_linear(&self.actor_out, "actor_out", &mut out)?;
    export_linear(&self.critic_fc1, "critic_fc1", &mut out)?;
    export_linear(&self.critic_fc2, "critic_fc2", &mut out)?;
    export_linear(&self.critic_out, "critic_out", &mut out)?;
    Ok(out)
  }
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
    .map_err(|e| format!("{prefix}.weight to_vec: {e:?}"))?;
  out.insert(format!("{prefix}.weight"), transpose_2d(&raw_w, dims[0], dims[1])?);
  if let Some(bias) = &layer.bias {
    let raw_b = bias
      .val()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("{prefix}.bias to_vec: {e:?}"))?;
    out.insert(format!("{prefix}.bias"), raw_b);
  }
  Ok(())
}

/// Hyperparameters for Generalized Advantage Estimation (`GAE(gamma, lambda)`).
#[derive(Debug, Clone, Copy)]
pub struct GaeConfig {
  pub gamma: f32,
  pub lambda: f32,
}

/// Computes Generalized Advantage Estimation (`GAE(lambda)`) on a single trajectory slice,
/// strictly respecting the dual-mask rule:
/// - `terminated[t] == true`: bootstrap value is `0.0` AND GAE recursion resets.
/// - `truncated[t] == true`: bootstrap value uses `final_values[t]` (`V(final_obs)`), AND GAE recursion resets.
pub fn compute_gae_single(
  rewards: &[f32],
  values: &[f32],
  terminated: &[bool],
  truncated: &[bool],
  final_values: &[f32],
  last_value: f32,
  cfg: GaeConfig,
) -> (Vec<f32>, Vec<f32>) {
  let horizon = rewards.len();
  let mut advantages = vec![0.0f32; horizon];
  let mut returns = vec![0.0f32; horizon];
  let mut gae = 0.0f32;

  for t in (0..horizon).rev() {
    let bootstrap_v = if terminated[t] {
      0.0
    } else if truncated[t] {
      final_values[t]
    } else if t + 1 < horizon {
      values[t + 1]
    } else {
      last_value
    };
    let delta = rewards[t] + cfg.gamma * bootstrap_v - values[t];
    let gae_mask = if terminated[t] || truncated[t] { 0.0 } else { 1.0 };
    gae = delta + cfg.gamma * cfg.lambda * gae_mask * gae;
    advantages[t] = gae;
    returns[t] = gae + values[t];
  }
  (advantages, returns)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V03ParitySnapshot {
  pub cat_log_probs: Vec<f32>,
  pub cat_entropies: Vec<f32>,
  pub gauss_log_probs: Vec<f32>,
  pub gauss_entropies: Vec<f32>,
  pub gae_advantages: Vec<f32>,
  pub gae_returns: Vec<f32>,
  pub policy_loss: f32,
  pub value_loss: f32,
  pub entropy_mean: f32,
  pub total_loss: f32,
  pub pre_clip_global_grad_norm: f32,
  pub post_adam_actor_fc1_first8: Vec<f32>,
  pub post_adam_critic_out_first4: Vec<f32>,
}

/// Runs deterministic parity checks across Categorical, DiagGaussian, GAE (with truncation),
/// and 1 full A2C update with true Global L2 Grad Norm Clipping (`max_norm = 0.5`).
pub fn run_deterministic_v03_parity(device: &BurnDevice) -> Result<V03ParitySnapshot, String> {
  // 1. Categorical parity
  let cat_logits = BurnTensor::<2>::from_data(
    TensorData::new(vec![1.2f32, -0.5, 0.3, -2.0, 4.0, 0.1, 0.0, 0.0, 0.0], [3, 3]),
    device,
  );
  let cat_acts = BurnTensor::<2, Int>::from_data(TensorData::new(vec![0i32, 1, 2], [3, 1]), device);
  let cat = CategoricalDist::from_logits(cat_logits);
  let cat_lp = cat
    .log_prob(cat_acts)
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("cat lp: {e:?}"))?;
  let cat_ent =
    cat.entropy().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("cat ent: {e:?}"))?;

  // 2. DiagGaussian parity
  let g_mean =
    BurnTensor::<2>::from_data(TensorData::new(vec![0.5f32, -0.3, -1.0, 0.8], [2, 2]), device);
  let g_lstd =
    BurnTensor::<2>::from_data(TensorData::new(vec![-0.4f32, 0.2, 0.0, -1.2], [2, 2]), device);
  let g_act =
    BurnTensor::<2>::from_data(TensorData::new(vec![0.7f32, -0.1, -0.5, 0.4], [2, 2]), device);
  let gauss = DiagGaussianDist::new(g_mean, g_lstd);
  let gauss_lp = gauss
    .log_prob(g_act)
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("gauss lp: {e:?}"))?;
  let gauss_ent = gauss
    .entropy()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("gauss ent: {e:?}"))?;

  // 3. GAE parity with mixed normal, truncated (t=2), and terminated (t=4) steps
  let rewards = vec![1.0f32, 1.0, 1.0, 0.5, 0.0, 1.0];
  let values = vec![5.0f32, 4.8, 4.9, 2.0, 1.2, 3.0];
  let terminated = vec![false, false, false, false, true, false];
  let truncated = vec![false, false, true, false, false, false];
  let final_values = vec![0.0f32, 0.0, 6.5, 0.0, 0.0, 0.0];
  let (gae_adv, gae_ret) = compute_gae_single(
    &rewards,
    &values,
    &terminated,
    &truncated,
    &final_values,
    3.2,
    GaeConfig { gamma: 0.99, lambda: 0.95 },
  );

  // 4. Full A2C step + global L2 grad norm clip (max_norm = 0.5) + Adam(eps=1e-8)
  let obs_dim = 4;
  let hidden = 16;
  let num_actions = 2;
  let batch = 6;
  let net = ActorCriticNet::from_deterministic(obs_dim, hidden, num_actions, device);
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-8).init();

  let obs = BurnTensor::<2>::from_data(
    TensorData::new(det_vec(batch * obs_dim, 0.9, 0.29, 0.4), [batch, obs_dim]),
    device,
  );
  let actions = BurnTensor::<2, Int>::from_data(
    TensorData::new((0..batch).map(|i| (i % 2) as i32).collect(), [batch, 1]),
    device,
  );
  let adv_t = BurnTensor::<2>::from_data(TensorData::new(gae_adv.clone(), [batch, 1]), device);
  let ret_t = BurnTensor::<2>::from_data(TensorData::new(gae_ret.clone(), [batch, 1]), device);

  let (logits, vals) = net.forward(obs);
  let dist = CategoricalDist::from_logits(logits);
  let log_probs = dist.log_prob(actions);
  let entropy = dist.entropy().mean();
  let policy_loss = -(log_probs * adv_t).mean();
  let diff = vals - ret_t;
  let value_loss = (diff.clone() * diff).mean() * 0.5;
  let total_loss = policy_loss.clone() + value_loss.clone() * 0.5 - entropy.clone() * 0.01;

  let read_scalar = |t: &BurnTensor<1>, tag: &str| -> Result<f32, String> {
    Ok(t.clone().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("{tag}: {e:?}"))?[0])
  };
  let p_val = read_scalar(&policy_loss, "policy_loss")?;
  let v_val = read_scalar(&value_loss, "value_loss")?;
  let e_val = read_scalar(&entropy, "entropy")?;
  let tot_val = read_scalar(&total_loss, "total_loss")?;

  let grads = total_loss.backward();
  let mut grads_params = GradientsParams::from_grads(grads, &net);
  let pre_clip_norm = clip_global_grad_norm(&net, &mut grads_params, 0.5)?;
  let updated = opt.step(1e-3, net, grads_params);

  let w = updated.export_pytorch_weights()?;
  let actor_first8 =
    w.get("actor_fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default();
  let critic_first4 =
    w.get("critic_out.weight").map(|v| v.iter().take(4).copied().collect()).unwrap_or_default();

  Ok(V03ParitySnapshot {
    cat_log_probs: cat_lp,
    cat_entropies: cat_ent,
    gauss_log_probs: gauss_lp,
    gauss_entropies: gauss_ent,
    gae_advantages: gae_adv,
    gae_returns: gae_ret,
    policy_loss: p_val,
    value_loss: v_val,
    entropy_mean: e_val,
    total_loss: tot_val,
    pre_clip_global_grad_norm: pre_clip_norm,
    post_adam_actor_fc1_first8: actor_first8,
    post_adam_critic_out_first4: critic_first4,
  })
}

#[derive(Debug, Clone, Copy)]
pub enum PgMode {
  ReinforceNoBaseline,
  A2cLambda0,
  A2cGae95,
  A2cGae100,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2cCurvePoint {
  pub env_steps: usize,
  pub eval_mean_return: f32,
  pub mean_grad_norm: f32,
  pub mean_entropy: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A2cAblationReport {
  pub name: String,
  pub total_env_steps: usize,
  pub elapsed_sec: f64,
  pub steps_per_sec: f64,
  pub peak_eval_return: f32,
  pub final_eval_return: f32,
  pub mean_grad_norm: f32,
  pub curve: Vec<A2cCurvePoint>,
}

fn eval_actor_greedy(
  net: &ActorCriticNet,
  episodes: usize,
  seed: u64,
  device: &BurnDevice,
) -> Result<f32, String> {
  let mut env = CartPole::new(seed);
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let mut obs = env.reset();
    loop {
      let x = BurnTensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, 4]), device);
      let (logits, _) = net.forward(x);
      let vals = logits
        .detach()
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("eval logits: {e:?}"))?;
      let act = if vals[1] > vals[0] { 1 } else { 0 };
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

/// Runs synchronous vectorized A2C / REINFORCE ablation on `CartPole-v1` with identical seed & budget.
pub fn run_a2c_ablation(
  name: &str,
  mode: PgMode,
  num_envs: usize,
  rollout_steps: usize,
  total_updates: usize,
  seed: u64,
  device: &BurnDevice,
) -> Result<A2cAblationReport, String> {
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let mut envs: Vec<CartPole> =
    (0..num_envs).map(|i| CartPole::new(seed + 100 + i as u64)).collect();
  let mut cur_obs: Vec<[f32; 4]> = envs.iter_mut().map(CartPole::reset).collect();

  let mut net = ActorCriticNet::new(CartPole::OBS_DIM, 64, CartPole::NUM_ACTIONS, device);
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-8).init();

  let gamma = 0.99f32;
  let lr = 2.5e-3f64;
  let vf_coef = match mode {
    PgMode::ReinforceNoBaseline => 0.0f32,
    _ => 0.5f32,
  };
  let ent_coef = 0.01f32;
  let max_grad_norm = 0.5f32;

  let mut curve = Vec::new();
  let mut peak_eval = f32::NEG_INFINITY;
  let mut grad_norm_sum = 0.0f64;
  let mut window_grad_sum = 0.0f64;
  let mut window_ent_sum = 0.0f64;
  let mut window_cnt = 0usize;
  let eval_every = (total_updates / 6).max(1);

  for update in 1..=total_updates {
    // Storage indexed [t][env_idx]
    let mut obs_buf = Vec::with_capacity(rollout_steps * num_envs * 4);
    let mut act_buf = Vec::with_capacity(rollout_steps * num_envs);
    let mut rew_buf = vec![vec![0.0f32; rollout_steps]; num_envs];
    let mut val_buf = vec![vec![0.0f32; rollout_steps]; num_envs];
    let mut term_buf = vec![vec![false; rollout_steps]; num_envs];
    let mut trunc_buf = vec![vec![false; rollout_steps]; num_envs];
    let mut final_val_buf = vec![vec![0.0f32; rollout_steps]; num_envs];

    for t in 0..rollout_steps {
      let mut step_obs_flat = Vec::with_capacity(num_envs * 4);
      for o in &cur_obs {
        step_obs_flat.extend_from_slice(o);
      }
      obs_buf.extend_from_slice(&step_obs_flat);

      let obs_t = BurnTensor::<2>::from_data(TensorData::new(step_obs_flat, [num_envs, 4]), device);
      let (logits, vals) = net.forward(obs_t);
      let dist = CategoricalDist::from_logits(logits.detach());
      let probs = dist.probs_vec()?;
      let vals_vec = vals
        .detach()
        .inner()
        .to_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("rollout vals: {e:?}"))?;

      for e in 0..num_envs {
        let act = rng.sample_categorical(&probs[e * 2..(e + 1) * 2]);
        act_buf.push(act as i32);
        val_buf[e][t] = vals_vec[e];
        let (next_obs, r, term, trunc) = envs[e].step(act);
        rew_buf[e][t] = r;
        term_buf[e][t] = term;
        trunc_buf[e][t] = trunc;
        if trunc {
          // Preserve pre-reset final_obs for exact truncation bootstrapping!
          let f_t = BurnTensor::<2>::from_data(TensorData::new(next_obs.to_vec(), [1, 4]), device);
          let (_, fv) = net.forward(f_t);
          final_val_buf[e][t] = fv
            .detach()
            .inner()
            .to_data()
            .try_to_vec::<f32>()
            .map_err(|err| format!("final_val: {err:?}"))?[0];
        }
        cur_obs[e] = if term || trunc { envs[e].reset() } else { next_obs };
      }
    }

    // Bootstrap values V(s_T) for unfinished environments at rollout horizon
    let mut last_obs_flat = Vec::with_capacity(num_envs * 4);
    for o in &cur_obs {
      last_obs_flat.extend_from_slice(o);
    }
    let last_t = BurnTensor::<2>::from_data(TensorData::new(last_obs_flat, [num_envs, 4]), device);
    let (_, last_v_t) = net.forward(last_t);
    let last_vals = last_v_t
      .detach()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("last_vals: {e:?}"))?;

    // Compute per-env advantages & returns, then flatten in [t][e] order to match obs_buf
    let mut adv_per_env = Vec::with_capacity(num_envs);
    let mut ret_per_env = Vec::with_capacity(num_envs);
    for e in 0..num_envs {
      let (adv, ret) = match mode {
        PgMode::ReinforceNoBaseline => {
          // Discounted returns G_t without subtracting V(s_t)
          let mut g = last_vals[e] * 0.0;
          let mut gs = vec![0.0f32; rollout_steps];
          for t in (0..rollout_steps).rev() {
            if term_buf[e][t] || trunc_buf[e][t] {
              g = 0.0;
            }
            g = rew_buf[e][t] + gamma * g;
            gs[t] = g;
          }
          (gs.clone(), gs)
        }
        PgMode::A2cLambda0 => compute_gae_single(
          &rew_buf[e],
          &val_buf[e],
          &term_buf[e],
          &trunc_buf[e],
          &final_val_buf[e],
          last_vals[e],
          GaeConfig { gamma, lambda: 0.0 },
        ),
        PgMode::A2cGae95 => compute_gae_single(
          &rew_buf[e],
          &val_buf[e],
          &term_buf[e],
          &trunc_buf[e],
          &final_val_buf[e],
          last_vals[e],
          GaeConfig { gamma, lambda: 0.95 },
        ),
        PgMode::A2cGae100 => compute_gae_single(
          &rew_buf[e],
          &val_buf[e],
          &term_buf[e],
          &trunc_buf[e],
          &final_val_buf[e],
          last_vals[e],
          GaeConfig { gamma, lambda: 1.0 },
        ),
      };
      adv_per_env.push(adv);
      ret_per_env.push(ret);
    }

    let batch_n = rollout_steps * num_envs;
    let mut adv_flat = Vec::with_capacity(batch_n);
    let mut ret_flat = Vec::with_capacity(batch_n);
    for t in 0..rollout_steps {
      for e in 0..num_envs {
        adv_flat.push(adv_per_env[e][t]);
        ret_flat.push(ret_per_env[e][t]);
      }
    }

    // Normalize advantages for A2C variants (keep raw G_t for vanilla REINFORCE to expose variance)
    if !matches!(mode, PgMode::ReinforceNoBaseline) {
      let mean = adv_flat.iter().sum::<f32>() / batch_n as f32;
      let var = adv_flat.iter().map(|&a| (a - mean) * (a - mean)).sum::<f32>() / batch_n as f32;
      let std = (var + 1e-8).sqrt();
      for a in &mut adv_flat {
        *a = (*a - mean) / std;
      }
    }

    let obs_t = BurnTensor::<2>::from_data(TensorData::new(obs_buf, [batch_n, 4]), device);
    let act_t = BurnTensor::<2, Int>::from_data(TensorData::new(act_buf, [batch_n, 1]), device);
    let adv_t = BurnTensor::<2>::from_data(TensorData::new(adv_flat, [batch_n, 1]), device);
    let ret_t = BurnTensor::<2>::from_data(TensorData::new(ret_flat, [batch_n, 1]), device);

    let (logits, vals) = net.forward(obs_t);
    let dist = CategoricalDist::from_logits(logits);
    let log_probs = dist.log_prob(act_t);
    let entropy = dist.entropy().mean();
    let policy_loss = -(log_probs * adv_t).mean();
    let v_diff = vals - ret_t;
    let value_loss = (v_diff.clone() * v_diff).mean() * 0.5;
    let total_loss = policy_loss + value_loss * vf_coef - entropy.clone() * ent_coef;

    let ent_val =
      entropy.inner().to_data().try_to_vec::<f32>().map_err(|e| format!("ent read: {e:?}"))?[0];

    let grads = total_loss.backward();
    let mut grads_params = GradientsParams::from_grads(grads, &net);
    let gnorm = clip_global_grad_norm(&net, &mut grads_params, max_grad_norm)?;
    net = opt.step(lr, net, grads_params);

    grad_norm_sum += gnorm as f64;
    window_grad_sum += gnorm as f64;
    window_ent_sum += ent_val as f64;
    window_cnt += 1;

    if update % eval_every == 0 || update == total_updates {
      let eval_ret = eval_actor_greedy(&net, 10, 7007, device)?;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      curve.push(A2cCurvePoint {
        env_steps: update * batch_n,
        eval_mean_return: eval_ret,
        mean_grad_norm: (window_grad_sum / window_cnt.max(1) as f64) as f32,
        mean_entropy: (window_ent_sum / window_cnt.max(1) as f64) as f32,
      });
      window_grad_sum = 0.0;
      window_ent_sum = 0.0;
      window_cnt = 0;
    }
  }

  let total_env_steps = total_updates * rollout_steps * num_envs;
  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);

  Ok(A2cAblationReport {
    name: name.to_string(),
    total_env_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_env_steps as f64 / elapsed.max(1e-9),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    mean_grad_norm: (grad_norm_sum / total_updates.max(1) as f64) as f32,
    curve,
  })
}
