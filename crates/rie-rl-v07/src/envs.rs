use std::f64::consts::PI;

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
  pub fn next_normal_f64(&mut self) -> f64 {
    let u1 = self.next_f64().max(1e-12);
    let u2 = self.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
  }

  #[inline]
  pub fn gen_range_usize(&mut self, upper: usize) -> usize {
    if upper <= 1 {
      return 0;
    }
    (self.next_u64() as usize) % upper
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

/// Action space abstraction supporting both discrete one-hot and bounded continuous control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionKind {
  Discrete(usize),
  Continuous(usize),
}

impl ActionKind {
  pub fn dim(self) -> usize {
    match self {
      Self::Discrete(n) | Self::Continuous(n) => n,
    }
  }
}

/// Unified pure-Rust RL environment trait for World Model training (POMDP & continuous control).
pub trait WorldEnv {
  fn name(&self) -> &'static str;
  fn obs_dim(&self) -> usize;
  fn action_kind(&self) -> ActionKind;
  fn act_scale(&self) -> f32;
  fn reset_vec(&mut self) -> Vec<f32>;
  /// Steps using a unified action vector:
  /// - Discrete: one-hot vector of length `num_actions`
  /// - Continuous: scaled action vector in `[-act_scale, +act_scale]`
  fn step_vec(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool);
}

/// Partially Observable `VelocityBlindCartPole` (POMDP).
///
/// Exact CartPole-v1 rigid-body physics, but observations ONLY expose `[x / 2.4, theta / 0.21]`,
/// hiding both cart velocity `x_dot` and angular velocity `theta_dot`. A memoryless feed-forward
/// agent cannot distinguish whether the pole is falling left or right from a single frame; the
/// DreamerV3 RSSM must infer latent velocity inside its recurrent deterministic state `h_t`.
#[derive(Debug, Clone)]
pub struct VelocityBlindCartPole {
  pub max_steps: usize,
  x: f64,
  x_dot: f64,
  theta: f64,
  theta_dot: f64,
  steps: usize,
  rng: Rng,
}

impl VelocityBlindCartPole {
  const GRAVITY: f64 = 9.8;
  const MASS_CART: f64 = 1.0;
  const MASS_POLE: f64 = 0.1;
  const TOTAL_MASS: f64 = Self::MASS_CART + Self::MASS_POLE;
  const LENGTH: f64 = 0.5;
  const POLEMASS_LENGTH: f64 = Self::MASS_POLE * Self::LENGTH;
  const FORCE_MAG: f64 = 10.0;
  const TAU: f64 = 0.02;
  const X_THRESHOLD: f64 = 2.4;
  const THETA_THRESHOLD: f64 = 12.0 * 2.0 * PI / 360.0;

  pub fn new(seed: u64) -> Self {
    let mut env = Self {
      max_steps: 200,
      x: 0.0,
      x_dot: 0.0,
      theta: 0.0,
      theta_dot: 0.0,
      steps: 0,
      rng: Rng::from_seed(seed),
    };
    let _ = env.reset_vec();
    env
  }

  fn obs(&self) -> Vec<f32> {
    // Deliberately masks x_dot and theta_dot -> genuine POMDP!
    vec![(self.x / Self::X_THRESHOLD) as f32, (self.theta / Self::THETA_THRESHOLD) as f32]
  }
}

impl WorldEnv for VelocityBlindCartPole {
  fn name(&self) -> &'static str {
    "VelocityBlindCartPole-POMDP"
  }

  fn obs_dim(&self) -> usize {
    2
  }

  fn action_kind(&self) -> ActionKind {
    ActionKind::Discrete(2)
  }

  fn act_scale(&self) -> f32 {
    1.0
  }

  fn reset_vec(&mut self) -> Vec<f32> {
    self.x = self.rng.uniform_f64(-0.05, 0.05);
    self.x_dot = self.rng.uniform_f64(-0.05, 0.05);
    self.theta = self.rng.uniform_f64(-0.05, 0.05);
    self.theta_dot = self.rng.uniform_f64(-0.05, 0.05);
    self.steps = 0;
    self.obs()
  }

  fn step_vec(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
    let push_right = action.get(1).copied().unwrap_or(0.0) > action.first().copied().unwrap_or(0.0);
    let force = if push_right { Self::FORCE_MAG } else { -Self::FORCE_MAG };
    let costheta = self.theta.cos();
    let sintheta = self.theta.sin();
    let temp = (force + Self::POLEMASS_LENGTH * self.theta_dot * self.theta_dot * sintheta)
      / Self::TOTAL_MASS;
    let thetaacc = (Self::GRAVITY * sintheta - costheta * temp)
      / (Self::LENGTH * (4.0 / 3.0 - Self::MASS_POLE * costheta * costheta / Self::TOTAL_MASS));
    let xacc = temp - Self::POLEMASS_LENGTH * thetaacc * costheta / Self::TOTAL_MASS;

    self.x += Self::TAU * self.x_dot;
    self.x_dot += Self::TAU * xacc;
    self.theta += Self::TAU * self.theta_dot;
    self.theta_dot += Self::TAU * thetaacc;
    self.steps += 1;

    let terminated = self.x.abs() > Self::X_THRESHOLD || self.theta.abs() > Self::THETA_THRESHOLD;
    let truncated = !terminated && self.steps >= self.max_steps;
    let reward = if terminated { 0.0 } else { 1.0 };
    (self.obs(), reward, terminated, truncated)
  }
}

/// Exact Gymnasium `Pendulum-v1` (3D obs, 1D torque in `[-2.0, 2.0]`, 200 steps).
#[derive(Debug, Clone)]
pub struct Pendulum {
  pub max_steps: usize,
  theta: f64,
  theta_dot: f64,
  steps: usize,
  rng: Rng,
}

impl Pendulum {
  const G: f64 = 10.0;
  const M: f64 = 1.0;
  const L: f64 = 1.0;
  const DT: f64 = 0.05;
  const MAX_SPEED: f64 = 8.0;
  const MAX_TORQUE: f64 = 2.0;

  pub fn new(seed: u64) -> Self {
    let mut env =
      Self { max_steps: 200, theta: 0.0, theta_dot: 0.0, steps: 0, rng: Rng::from_seed(seed) };
    let _ = env.reset_vec();
    env
  }

  fn angle_normalize(x: f64) -> f64 {
    ((x + PI).rem_euclid(2.0 * PI)) - PI
  }

  fn obs(&self) -> Vec<f32> {
    vec![
      self.theta.cos() as f32,
      self.theta.sin() as f32,
      (self.theta_dot / Self::MAX_SPEED) as f32,
    ]
  }
}

impl WorldEnv for Pendulum {
  fn name(&self) -> &'static str {
    "Pendulum-v1"
  }

  fn obs_dim(&self) -> usize {
    3
  }

  fn action_kind(&self) -> ActionKind {
    ActionKind::Continuous(1)
  }

  fn act_scale(&self) -> f32 {
    2.0
  }

  fn reset_vec(&mut self) -> Vec<f32> {
    self.theta = self.rng.uniform_f64(-PI, PI);
    self.theta_dot = self.rng.uniform_f64(-1.0, 1.0);
    self.steps = 0;
    self.obs()
  }

  fn step_vec(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
    let u =
      (action.first().copied().unwrap_or(0.0) as f64).clamp(-Self::MAX_TORQUE, Self::MAX_TORQUE);
    let norm_th = Self::angle_normalize(self.theta);
    let costs = norm_th * norm_th + 0.1 * self.theta_dot * self.theta_dot + 0.001 * u * u;
    let mut new_thdot = self.theta_dot
      + (3.0 * Self::G / (2.0 * Self::L) * self.theta.sin()
        + 3.0 / (Self::M * Self::L * Self::L) * u)
        * Self::DT;
    new_thdot = new_thdot.clamp(-Self::MAX_SPEED, Self::MAX_SPEED);
    self.theta += new_thdot * Self::DT;
    self.theta_dot = new_thdot;
    self.steps += 1;
    let truncated = self.steps >= self.max_steps;
    (self.obs(), -(costs as f32), false, truncated)
  }
}

/// Pure-Rust 2-link planar robotic arm `Reacher2D` (8D obs, 2D torque in `[-1.0, 1.0]^2`, 100 steps).
#[derive(Debug, Clone)]
pub struct Reacher2D {
  pub max_steps: usize,
  q1: f64,
  q2: f64,
  w1: f64,
  w2: f64,
  target_x: f64,
  target_y: f64,
  steps: usize,
  rng: Rng,
}

impl Reacher2D {
  const L1: f64 = 1.0;
  const L2: f64 = 0.8;
  const DT: f64 = 0.05;
  const DAMPING: f64 = 0.25;
  const TORQUE_GAIN: f64 = 6.0;
  const MAX_W: f64 = 4.0;

  pub fn new(seed: u64) -> Self {
    let mut env = Self {
      max_steps: 100,
      q1: 0.0,
      q2: 0.0,
      w1: 0.0,
      w2: 0.0,
      target_x: 1.0,
      target_y: 0.0,
      steps: 0,
      rng: Rng::from_seed(seed),
    };
    let _ = env.reset_vec();
    env
  }

  fn tip_pos(&self) -> (f64, f64) {
    let x = Self::L1 * self.q1.cos() + Self::L2 * (self.q1 + self.q2).cos();
    let y = Self::L1 * self.q1.sin() + Self::L2 * (self.q1 + self.q2).sin();
    (x, y)
  }

  fn obs(&self) -> Vec<f32> {
    let (tx, ty) = self.tip_pos();
    vec![
      self.q1.cos() as f32,
      self.q1.sin() as f32,
      self.q2.cos() as f32,
      self.q2.sin() as f32,
      (self.w1 / Self::MAX_W) as f32,
      (self.w2 / Self::MAX_W) as f32,
      (tx - self.target_x) as f32,
      (ty - self.target_y) as f32,
    ]
  }
}

impl WorldEnv for Reacher2D {
  fn name(&self) -> &'static str {
    "Reacher2D"
  }

  fn obs_dim(&self) -> usize {
    8
  }

  fn action_kind(&self) -> ActionKind {
    ActionKind::Continuous(2)
  }

  fn act_scale(&self) -> f32 {
    1.0
  }

  fn reset_vec(&mut self) -> Vec<f32> {
    self.q1 = self.rng.uniform_f64(-PI, PI);
    self.q2 = self.rng.uniform_f64(-1.5, 1.5);
    self.w1 = self.rng.uniform_f64(-0.1, 0.1);
    self.w2 = self.rng.uniform_f64(-0.1, 0.1);
    let r = self.rng.uniform_f64(0.45, 1.55);
    let ang = self.rng.uniform_f64(-PI, PI);
    self.target_x = r * ang.cos();
    self.target_y = r * ang.sin();
    self.steps = 0;
    self.obs()
  }

  fn step_vec(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool) {
    let u1 = (action.first().copied().unwrap_or(0.0) as f64).clamp(-1.0, 1.0);
    let u2 = (action.get(1).copied().unwrap_or(0.0) as f64).clamp(-1.0, 1.0);
    let a1 = Self::TORQUE_GAIN * u1 - Self::DAMPING * self.w1 - 0.15 * self.w2 * self.q2.sin();
    let a2 =
      Self::TORQUE_GAIN * 1.2 * u2 - Self::DAMPING * self.w2 + 0.15 * self.w1 * self.q2.sin();
    self.w1 = (self.w1 + a1 * Self::DT).clamp(-Self::MAX_W, Self::MAX_W);
    self.w2 = (self.w2 + a2 * Self::DT).clamp(-Self::MAX_W, Self::MAX_W);
    self.q1 += self.w1 * Self::DT;
    self.q2 = (self.q2 + self.w2 * Self::DT).clamp(-2.8, 2.8);
    self.steps += 1;

    let (tx, ty) = self.tip_pos();
    let dist = ((tx - self.target_x).powi(2) + (ty - self.target_y).powi(2)).sqrt();
    let ctrl_cost = 0.05 * (u1 * u1 + u2 * u2);
    let reward = -(dist + ctrl_cost) as f32;
    let truncated = self.steps >= self.max_steps;
    (self.obs(), reward, false, truncated)
  }
}

/// One transition step aligned with DreamerV3 RSSM convention:
/// `(obs_t, prev_action_{t-1}, reward_t, cont_t, is_first_t)`.
///
/// Specifically, `is_first_t == true` marks an episode start where `prev_action = 0`, `reward = 0`,
/// and the RSSM resets `(h_t, z_t)` to zero before incorporating `obs_t`.
#[derive(Debug, Clone)]
pub struct SeqStep {
  pub obs: Vec<f32>,
  pub prev_action: Vec<f32>,
  pub reward: f32,
  pub cont: f32,
  pub is_first: bool,
}

/// Packed `[B, T, ...]` sequence chunk sampled for RSSM unroll training.
#[derive(Debug, Clone)]
pub struct SeqBatch {
  pub batch_size: usize,
  pub seq_len: usize,
  pub obs_dim: usize,
  pub act_dim: usize,
  /// Flat `[B * T * obs_dim]` in `(b, t, d)` order.
  pub obs: Vec<f32>,
  /// Flat `[B * T * act_dim]` in `(b, t, a)` order.
  pub prev_actions: Vec<f32>,
  /// Flat `[B * T]` in `(b, t)` order.
  pub rewards: Vec<f32>,
  /// Flat `[B * T]` in `(b, t)` order (`1.0` if non-terminal, `0.0` if terminated).
  pub conts: Vec<f32>,
  /// Flat `[B * T]` in `(b, t)` order (`true` resets RSSM state at step `t`).
  pub is_first: Vec<bool>,
}

/// Contiguous episode-aware sequence replay buffer for DreamerV3 chunk sampling.
pub struct EpisodeSequenceBuffer {
  capacity_steps: usize,
  obs_dim: usize,
  act_dim: usize,
  episodes: Vec<Vec<SeqStep>>,
  total_steps: usize,
}

impl EpisodeSequenceBuffer {
  pub fn new(capacity_steps: usize, obs_dim: usize, act_dim: usize) -> Self {
    Self {
      capacity_steps: capacity_steps.max(64),
      obs_dim,
      act_dim,
      episodes: Vec::new(),
      total_steps: 0,
    }
  }

  pub fn total_steps(&self) -> usize {
    self.total_steps
  }

  pub fn push_episode(&mut self, ep: Vec<SeqStep>) {
    if ep.len() < 2 {
      return;
    }
    self.total_steps += ep.len();
    self.episodes.push(ep);
    while self.total_steps > self.capacity_steps && self.episodes.len() > 1 {
      let removed = self.episodes.remove(0);
      self.total_steps = self.total_steps.saturating_sub(removed.len());
    }
  }

  /// Samples `batch_size` contiguous chunks of length `seq_len` (padding/wrapping cleanly
  /// across episodes with `is_first = true` preserved at episode boundaries).
  pub fn sample_chunks(
    &self,
    batch_size: usize,
    seq_len: usize,
    rng: &mut Rng,
  ) -> Result<SeqBatch, String> {
    if self.episodes.is_empty() {
      return Err("empty episode sequence buffer".to_string());
    }
    let mut obs = Vec::with_capacity(batch_size * seq_len * self.obs_dim);
    let mut prev_actions = Vec::with_capacity(batch_size * seq_len * self.act_dim);
    let mut rewards = Vec::with_capacity(batch_size * seq_len);
    let mut conts = Vec::with_capacity(batch_size * seq_len);
    let mut is_first = Vec::with_capacity(batch_size * seq_len);

    // Flatten eligibility: prefer episodes with length >= seq_len, fallback to chaining episodes.
    let long_eps: Vec<usize> = self
      .episodes
      .iter()
      .enumerate()
      .filter_map(|(i, ep)| if ep.len() >= seq_len { Some(i) } else { None })
      .collect();

    for _ in 0..batch_size {
      if !long_eps.is_empty() {
        let ep_idx = long_eps[rng.gen_range_usize(long_eps.len())];
        let ep = &self.episodes[ep_idx];
        let max_start = ep.len() - seq_len;
        let start = rng.gen_range_usize(max_start + 1);
        for (offset, step) in ep[start..start + seq_len].iter().enumerate() {
          obs.extend_from_slice(&step.obs);
          prev_actions.extend_from_slice(&step.prev_action);
          rewards.push(step.reward);
          conts.push(step.cont);
          is_first.push(offset == 0 || step.is_first);
        }
      } else {
        let mut collected = 0usize;
        while collected < seq_len {
          let ep_idx = rng.gen_range_usize(self.episodes.len());
          let ep = &self.episodes[ep_idx];
          for step in ep {
            if collected >= seq_len {
              break;
            }
            obs.extend_from_slice(&step.obs);
            prev_actions.extend_from_slice(&step.prev_action);
            rewards.push(step.reward);
            conts.push(step.cont);
            is_first.push(collected == 0 || step.is_first);
            collected += 1;
          }
        }
      }
    }

    Ok(SeqBatch {
      batch_size,
      seq_len,
      obs_dim: self.obs_dim,
      act_dim: self.act_dim,
      obs,
      prev_actions,
      rewards,
      conts,
      is_first,
    })
  }
}
