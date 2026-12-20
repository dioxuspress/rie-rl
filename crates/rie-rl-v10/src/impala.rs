use std::f64::consts::PI;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::activation::{log_softmax, softmax, tanh};
use burn::tensor::{Device, Tensor, TensorData};
use serde::Serialize;

/// Deterministic `Xoshiro256++` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone)]
pub struct Rng {
  state: [u64; 4],
}

impl Rng {
  pub fn from_seed(mut seed: u64) -> Self {
    let mut state = [0u64; 4];
    for slot in &mut state {
      seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
      let mut z = seed;
      z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
      *slot = z ^ (z >> 31);
    }
    Self { state }
  }

  #[inline]
  pub fn next_u64(&mut self) -> u64 {
    let result =
      self.state[0].wrapping_add(self.state[3]).rotate_left(23).wrapping_add(self.state[0]);
    let t = self.state[1] << 17;
    self.state[2] ^= self.state[0];
    self.state[3] ^= self.state[1];
    self.state[1] ^= self.state[2];
    self.state[0] ^= self.state[3];
    self.state[2] ^= t;
    self.state[3] = self.state[3].rotate_left(45);
    result
  }

  #[inline]
  pub fn next_f64(&mut self) -> f64 {
    ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
  }

  #[inline]
  pub fn uniform_f64(&mut self, low: f64, high: f64) -> f64 {
    low + (high - low) * self.next_f64()
  }

  #[inline]
  pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
    let total: f64 = probs.iter().map(|&p| (p as f64).max(0.0)).sum();
    if total <= 1e-12 {
      return 0;
    }
    let target = self.next_f64() * total;
    let mut acc = 0.0;
    for (idx, &p) in probs.iter().enumerate() {
      acc += (p as f64).max(0.0);
      if acc >= target {
        return idx;
      }
    }
    probs.len().saturating_sub(1)
  }
}

/// Pure-Rust Gymnasium `CartPole-v1` (4D obs, 2 discrete actions, max 500 steps).
#[derive(Debug, Clone)]
pub struct CartPole {
  pub max_steps: usize,
  x: f64,
  x_dot: f64,
  theta: f64,
  theta_dot: f64,
  steps: usize,
  rng: Rng,
}

impl CartPole {
  const GRAVITY: f64 = 9.8;
  const MASS_CART: f64 = 1.0;
  const MASS_POLE: f64 = 0.1;
  const TOTAL_MASS: f64 = Self::MASS_CART + Self::MASS_POLE;
  const LENGTH: f64 = 0.5;
  const POLEMASS_LENGTH: f64 = Self::MASS_POLE * Self::LENGTH;
  const FORCE_MAG: f64 = 10.0;
  const TAU: f64 = 0.02;
  const X_THRESH: f64 = 2.4;
  const THETA_THRESH: f64 = 12.0 * 2.0 * PI / 360.0;

  pub fn new(seed: u64) -> Self {
    let mut env = Self {
      max_steps: 500,
      x: 0.0,
      x_dot: 0.0,
      theta: 0.0,
      theta_dot: 0.0,
      steps: 0,
      rng: Rng::from_seed(seed),
    };
    let _ = env.reset();
    env
  }

  pub fn reset(&mut self) -> [f32; 4] {
    self.x = self.rng.uniform_f64(-0.05, 0.05);
    self.x_dot = self.rng.uniform_f64(-0.05, 0.05);
    self.theta = self.rng.uniform_f64(-0.05, 0.05);
    self.theta_dot = self.rng.uniform_f64(-0.05, 0.05);
    self.steps = 0;
    self.obs()
  }

  fn obs(&self) -> [f32; 4] {
    [self.x as f32, self.x_dot as f32, self.theta as f32, self.theta_dot as f32]
  }

  pub fn step(&mut self, action: usize) -> ([f32; 4], f32, bool, bool) {
    let force = if action == 1 { Self::FORCE_MAG } else { -Self::FORCE_MAG };
    let ct = self.theta.cos();
    let st = self.theta.sin();
    let temp =
      (force + Self::POLEMASS_LENGTH * self.theta_dot * self.theta_dot * st) / Self::TOTAL_MASS;
    let thetaacc = (Self::GRAVITY * st - ct * temp)
      / (Self::LENGTH * (4.0 / 3.0 - Self::MASS_POLE * ct * ct / Self::TOTAL_MASS));
    let xacc = temp - Self::POLEMASS_LENGTH * thetaacc * ct / Self::TOTAL_MASS;

    self.x += Self::TAU * self.x_dot;
    self.x_dot += Self::TAU * xacc;
    self.theta += Self::TAU * self.theta_dot;
    self.theta_dot += Self::TAU * thetaacc;
    self.steps += 1;

    let terminated = self.x.abs() > Self::X_THRESH || self.theta.abs() > Self::THETA_THRESH;
    let truncated = !terminated && self.steps >= self.max_steps;
    let reward = if terminated { 0.0 } else { 1.0 };
    (self.obs(), reward, terminated, truncated)
  }
}

/// Compact Actor-Critic MLP (`4 -> 64 -> 64 -> (2 logits, 1 value)`), also exportable to `wasm32`.
#[derive(Module, Debug)]
pub struct ActorCriticNet {
  pub fc1: Linear,
  pub fc2: Linear,
  pub policy_head: Linear,
  pub value_head: Linear,
}

impl ActorCriticNet {
  pub fn new(obs_dim: usize, hidden: usize, act_dim: usize, device: &Device) -> Self {
    Self {
      fc1: LinearConfig::new(obs_dim, hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      policy_head: LinearConfig::new(hidden, act_dim).init(device),
      value_head: LinearConfig::new(hidden, 1).init(device),
    }
  }

  pub fn forward(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    let b = x.dims()[0];
    let h = tanh(self.fc1.forward(x));
    let h = tanh(self.fc2.forward(h));
    let logits = self.policy_head.forward(h.clone());
    let values = self.value_head.forward(h).reshape([b]);
    (logits, values)
  }
}

/// Plain-data snapshot of Actor weights for lock-free / zero-mutex thread-safe Actor rollouts
/// and `wasm32-unknown-unknown` zero-backend policy export.
#[derive(Debug, Clone, Serialize)]
pub struct PlainPolicyWeights {
  pub obs_dim: usize,
  pub hidden: usize,
  pub act_dim: usize,
  /// Stored in row-major `[in, out]` matching Burn `Linear` layout.
  pub fc1_w: Vec<f32>,
  pub fc1_b: Vec<f32>,
  pub fc2_w: Vec<f32>,
  pub fc2_b: Vec<f32>,
  pub head_w: Vec<f32>,
  pub head_b: Vec<f32>,
}

impl PlainPolicyWeights {
  pub fn from_module(net: &ActorCriticNet) -> Result<Self, String> {
    let get2 = |l: &Linear| -> Result<(Vec<f32>, Vec<f32>), String> {
      let w = l.weight.val().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
      let b = l
        .bias
        .as_ref()
        .ok_or("missing bias")?
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("{e:?}"))?;
      Ok((w, b))
    };
    let (fc1_w, fc1_b) = get2(&net.fc1)?;
    let (fc2_w, fc2_b) = get2(&net.fc2)?;
    let (head_w, head_b) = get2(&net.policy_head)?;
    let obs_dim = net.fc1.weight.dims()[0];
    let hidden = net.fc1.weight.dims()[1];
    let act_dim = net.policy_head.weight.dims()[1];
    Ok(Self { obs_dim, hidden, act_dim, fc1_w, fc1_b, fc2_w, fc2_b, head_w, head_b })
  }

  /// Pure-Rust zero-dependency forward pass (identical math to `wasm_policy` crate).
  pub fn forward_logits(&self, obs: &[f32]) -> Vec<f32> {
    let mut h1 = vec![0.0f32; self.hidden];
    for (o, slot) in h1.iter_mut().enumerate() {
      let mut acc = self.fc1_b[o];
      for (i, &x) in obs.iter().enumerate() {
        acc += x * self.fc1_w[i * self.hidden + o];
      }
      *slot = acc.tanh();
    }
    let mut h2 = vec![0.0f32; self.hidden];
    for (o, slot) in h2.iter_mut().enumerate() {
      let mut acc = self.fc2_b[o];
      for (i, &x) in h1.iter().enumerate() {
        acc += x * self.fc2_w[i * self.hidden + o];
      }
      *slot = acc.tanh();
    }
    let mut logits = vec![0.0f32; self.act_dim];
    for (o, slot) in logits.iter_mut().enumerate() {
      let mut acc = self.head_b[o];
      for (i, &x) in h2.iter().enumerate() {
        acc += x * self.head_w[i * self.act_dim + o];
      }
      *slot = acc;
    }
    logits
  }

  pub fn action_probs_and_logp(&self, obs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let logits = self.forward_logits(obs);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let log_sum = sum.ln();
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
    let logp: Vec<f32> = logits.iter().map(|&l| (l - max_l) - log_sum).collect();
    (probs, logp)
  }
}

/// Trajectory unroll chunk sent from concurrent Actors to Learner over a bounded ring channel.
#[derive(Debug, Clone)]
pub struct TrajectoryChunk {
  pub obs: Vec<[f32; 4]>,
  pub last_obs: [f32; 4],
  pub actions: Vec<usize>,
  pub rewards: Vec<f32>,
  pub terminated: Vec<bool>,
  pub behavior_logp: Vec<f32>,
}

/// Exact IMPALA V-Trace target & policy gradient advantage computation (Espeholt et al., 2018).
///
/// Given length-$T$ trajectory with behavior log-probs $\log \mu$, target log-probs $\log \pi$,
/// critic values $V(x_0..x_{T-1})$ and bootstrap value $V(x_T)$:
/// - $\rho_t = \min(\bar{\rho}, \exp(\log \pi_t - \log \mu_t))$
/// - $c_t = \min(\bar{c}, \exp(\log \pi_t - \log \mu_t))$
/// - $\delta_t V = \rho_t (r_t + \gamma (1 - \text{term}_t) V_{t+1} - V_t)$
/// - $v_s = V_s + \delta_s V + \gamma (1 - \text{term}_s) c_s (v_{s+1} - V_{s+1})$
/// - $\text{pg\_adv}_s = \rho_s (r_s + \gamma (1 - \text{term}_s) v_{s+1} - V_s)$
pub struct VTraceResult {
  pub vs: Vec<f32>,
  pub pg_advantages: Vec<f32>,
  pub mean_rho: f32,
}

pub struct VTraceInput<'a> {
  pub target_logp: &'a [f32],
  pub behavior_logp: &'a [f32],
  pub rewards: &'a [f32],
  pub terminated: &'a [bool],
  pub values: &'a [f32],
  pub bootstrap_value: f32,
  pub gamma: f32,
  pub rho_bar: f32,
  pub c_bar: f32,
}

pub fn compute_vtrace(inp: &VTraceInput<'_>) -> VTraceResult {
  let t_len = inp.rewards.len();
  let mut vs = vec![0.0f32; t_len];
  let mut pg_advantages = vec![0.0f32; t_len];
  let mut rhos = vec![0.0f32; t_len];
  let mut cs = vec![0.0f32; t_len];

  let mut rho_sum = 0.0f32;
  for t in 0..t_len {
    let ratio = (inp.target_logp[t] - inp.behavior_logp[t]).clamp(-20.0, 20.0).exp();
    rhos[t] = ratio.min(inp.rho_bar);
    cs[t] = ratio.min(inp.c_bar);
    rho_sum += rhos[t];
  }

  let mut next_v = inp.bootstrap_value;
  let mut next_vs = inp.bootstrap_value;
  for t in (0..t_len).rev() {
    let cont = if inp.terminated[t] { 0.0f32 } else { 1.0f32 };
    let delta = rhos[t] * (inp.rewards[t] + inp.gamma * cont * next_v - inp.values[t]);
    let v_s = inp.values[t] + delta + inp.gamma * cont * cs[t] * (next_vs - next_v);
    vs[t] = v_s;
    pg_advantages[t] = rhos[t] * (inp.rewards[t] + inp.gamma * cont * next_vs - inp.values[t]);
    next_v = inp.values[t];
    next_vs = v_s;
  }

  VTraceResult { vs, pg_advantages, mean_rho: rho_sum / (t_len.max(1) as f32) }
}

/// Global L2 grad clipping helper.
struct NormVis<'a> {
  grads: &'a GradientsParams,
  ss: f64,
}
impl ModuleVisitor for NormVis<'_> {
  fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.get::<D>(p.id)
      && let Ok(v) = g.powf_scalar(2.0).sum().into_data().try_to_vec::<f32>()
      && let Some(&x) = v.first()
    {
      self.ss += x as f64;
    }
  }
}
struct ScaleVis<'a> {
  grads: &'a mut GradientsParams,
  scale: f32,
}
impl ModuleVisitor for ScaleVis<'_> {
  fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
    if let Some(g) = self.grads.remove::<D>(p.id) {
      self.grads.register::<D>(p.id, g * self.scale);
    }
  }
}

fn clip_grad_norm<M: Module>(m: &M, grads: &mut GradientsParams, max_norm: f32) {
  let mut nv = NormVis { grads, ss: 0.0 };
  m.visit(&mut nv);
  let n = nv.ss.sqrt() as f32;
  if n > max_norm && n > 1e-8 {
    let mut sv = ScaleVis { grads, scale: max_norm / n };
    m.visit(&mut sv);
  }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImpalaRunReport {
  pub mode: String,
  pub num_actors: usize,
  pub policy_lag: usize,
  pub total_env_steps: usize,
  pub wall_secs: f32,
  pub steps_per_sec: f32,
  pub peak_eval_return: f32,
  pub final_eval_return: f32,
  pub mean_rho: f32,
}

fn evaluate_policy(weights: &PlainPolicyWeights, episodes: usize, seed: u64) -> f32 {
  let mut env = CartPole::new(seed);
  let mut sum = 0.0f32;
  for _ in 0..episodes {
    let mut obs = env.reset();
    let mut ret = 0.0f32;
    loop {
      let logits = weights.forward_logits(&obs);
      let act = if logits[1] > logits[0] { 1 } else { 0 };
      let (next, r, term, trunc) = env.step(act);
      ret += r;
      obs = next;
      if term || trunc {
        break;
      }
    }
    sum += ret;
  }
  sum / (episodes.max(1) as f32)
}

/// Runs IMPALA Actor-Learner decoupled training with `num_actors` parallel threads and explicit
/// `policy_lag` staleness (`use_vtrace = true` vs uncorrected on-policy ablation).
pub fn train_impala(
  use_vtrace: bool,
  policy_lag: usize,
  num_actors: usize,
  learner_updates: usize,
  unroll_len: usize,
  seed: u64,
) -> Result<(ActorCriticNet, ImpalaRunReport), String> {
  let device = Device::flex().autodiff();
  let mut net = ActorCriticNet::new(4, 64, 2, &device).materialize();
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();

  // Ring history of past policy snapshots so actors simulate realistic distributed lag
  let mut weight_ring: Vec<PlainPolicyWeights> = vec![PlainPolicyWeights::from_module(&net)?];
  let mut peak_eval = 0.0f32;
  let mut rho_sum = 0.0f32;
  let mut rho_cnt = 0usize;
  let t0 = Instant::now();

  let mut actor_envs: Vec<CartPole> =
    (0..num_actors).map(|i| CartPole::new(seed + 100 + i as u64)).collect();
  let mut actor_obs: Vec<[f32; 4]> = actor_envs.iter_mut().map(CartPole::reset).collect();
  let mut actor_rngs: Vec<Rng> =
    (0..num_actors).map(|i| Rng::from_seed(seed + 1000 + i as u64)).collect();

  for upd in 0..learner_updates {
    let lag_idx = weight_ring.len().saturating_sub(1 + policy_lag);
    let actor_weights = weight_ring[lag_idx].clone();

    // Concurrent multi-thread Actor rollout feeding bounded sync_channel trajectory ring
    let (tx, rx) = mpsc::sync_channel::<TrajectoryChunk>(num_actors);
    thread::scope(|s| {
      for ((env, obs_slot), rng) in
        actor_envs.iter_mut().zip(actor_obs.iter_mut()).zip(actor_rngs.iter_mut())
      {
        let tx_c = tx.clone();
        let w_ref = &actor_weights;
        s.spawn(move || {
          let mut obs_buf = Vec::with_capacity(unroll_len);
          let mut act_buf = Vec::with_capacity(unroll_len);
          let mut rew_buf = Vec::with_capacity(unroll_len);
          let mut term_buf = Vec::with_capacity(unroll_len);
          let mut beh_lp = Vec::with_capacity(unroll_len);
          for _ in 0..unroll_len {
            let cur = *obs_slot;
            let (probs, logp) = w_ref.action_probs_and_logp(&cur);
            let act = rng.sample_categorical(&probs);
            let (next_o, r, term, trunc) = env.step(act);
            obs_buf.push(cur);
            act_buf.push(act);
            rew_buf.push(r);
            term_buf.push(term);
            beh_lp.push(logp[act]);
            *obs_slot = if term || trunc { env.reset() } else { next_o };
          }
          let _ = tx_c.send(TrajectoryChunk {
            obs: obs_buf,
            last_obs: *obs_slot,
            actions: act_buf,
            rewards: rew_buf,
            terminated: term_buf,
            behavior_logp: beh_lp,
          });
        });
      }
    });
    drop(tx);
    let chunks: Vec<TrajectoryChunk> = rx.into_iter().collect();

    // Learner: pack all actor trajectories into ONE batched Burn forward pass
    let b_total = chunks.len() * unroll_len;
    let mut flat_obs = Vec::with_capacity(b_total * 4);
    let mut flat_last = Vec::with_capacity(chunks.len() * 4);
    let mut flat_act_oh = vec![0.0f32; b_total * 2];
    for (ci, ch) in chunks.iter().enumerate() {
      for (ti, o) in ch.obs.iter().enumerate() {
        flat_obs.extend_from_slice(o);
        flat_act_oh[(ci * unroll_len + ti) * 2 + ch.actions[ti]] = 1.0;
      }
      flat_last.extend_from_slice(&ch.last_obs);
    }

    let obs_t = Tensor::<2>::from_data(TensorData::new(flat_obs, [b_total, 4]), &device);
    let last_t = Tensor::<2>::from_data(TensorData::new(flat_last, [chunks.len(), 4]), &device);
    let (logits, values) = net.forward(obs_t);
    let (_, boot_vals_t) = net.clone().valid().forward(last_t.detach());

    let log_probs = log_softmax(logits.clone(), 1);
    let probs = softmax(logits, 1);
    let entropy = -(probs * log_probs.clone()).sum_dim(1).mean();
    let act_oh_t = Tensor::<2>::from_data(TensorData::new(flat_act_oh, [b_total, 2]), &device);
    let sel_logp = (log_probs * act_oh_t).sum_dim(1).reshape([b_total]);

    let target_lp_host = sel_logp
      .clone()
      .detach()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("tlp: {e:?}"))?;
    let vals_host = values
      .clone()
      .detach()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("vals: {e:?}"))?;
    let boot_host =
      boot_vals_t.into_data().try_to_vec::<f32>().map_err(|e| format!("boot: {e:?}"))?;

    let mut all_vs = Vec::with_capacity(b_total);
    let mut all_adv = Vec::with_capacity(b_total);
    for (ci, ch) in chunks.iter().enumerate() {
      let s = ci * unroll_len;
      let e = s + unroll_len;
      let (rho_bar, c_bar) = if use_vtrace { (1.0f32, 1.0f32) } else { (1e6f32, 1e6f32) };
      let beh = if use_vtrace { &ch.behavior_logp[..] } else { &target_lp_host[s..e] };
      let vt = compute_vtrace(&VTraceInput {
        target_logp: &target_lp_host[s..e],
        behavior_logp: beh,
        rewards: &ch.rewards,
        terminated: &ch.terminated,
        values: &vals_host[s..e],
        bootstrap_value: boot_host[ci],
        gamma: 0.99,
        rho_bar,
        c_bar,
      });
      all_vs.extend_from_slice(&vt.vs);
      all_adv.extend_from_slice(&vt.pg_advantages);
      rho_sum += vt.mean_rho;
      rho_cnt += 1;
    }

    let vs_t = Tensor::<1>::from_data(TensorData::new(all_vs, [b_total]), &device);
    let adv_t = Tensor::<1>::from_data(TensorData::new(all_adv, [b_total]), &device);

    let pg_loss = -(sel_logp * adv_t).mean();
    let v_loss = (values - vs_t).powf_scalar(2.0).mean();
    let total_loss = pg_loss + v_loss * 0.5 - entropy * 0.01;

    let grads = total_loss.backward();
    let mut gp = GradientsParams::from_grads(grads, &net);
    clip_grad_norm(&net, &mut gp, 0.5);
    let lr = 2e-3 * (1.0 - 0.7 * (upd as f64) / (learner_updates.max(1) as f64));
    net = opt.step(lr, net, gp);

    let latest_w = PlainPolicyWeights::from_module(&net)?;
    weight_ring.push(latest_w.clone());
    if weight_ring.len() > policy_lag + 4 {
      weight_ring.remove(0);
    }

    if (upd + 1).is_multiple_of(40) || upd + 1 == learner_updates {
      let ev = evaluate_policy(&latest_w, 10, seed + 5000 + upd as u64);
      if ev > peak_eval {
        peak_eval = ev;
      }
    }
  }

  let final_w = PlainPolicyWeights::from_module(&net)?;
  let final_eval = evaluate_policy(&final_w, 20, seed + 9999);
  if final_eval > peak_eval {
    peak_eval = final_eval;
  }
  let wall_secs = t0.elapsed().as_secs_f32();
  let total_env_steps = learner_updates * num_actors * unroll_len;
  let report = ImpalaRunReport {
    mode: if use_vtrace {
      format!("impala_vtrace_lag{policy_lag}")
    } else {
      format!("uncorrected_a2c_lag{policy_lag}")
    },
    num_actors,
    policy_lag,
    total_env_steps,
    wall_secs,
    steps_per_sec: (total_env_steps as f32) / wall_secs.max(1e-6),
    peak_eval_return: peak_eval,
    final_eval_return: final_eval,
    mean_rho: rho_sum / (rho_cnt.max(1) as f32),
  };
  Ok((net, report))
}
