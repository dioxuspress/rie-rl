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
}

/// Continuous-action environment contract (`action[d] in [-act_scale, +act_scale]`).
pub trait ContinuousEnv {
  fn obs_dim(&self) -> usize;
  fn act_dim(&self) -> usize;
  fn act_scale(&self) -> f32;
  fn reset_vec(&mut self) -> Vec<f32>;
  fn step_vec(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool, bool);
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
    vec![self.theta.cos() as f32, self.theta.sin() as f32, self.theta_dot as f32]
  }
}

impl ContinuousEnv for Pendulum {
  fn obs_dim(&self) -> usize {
    3
  }

  fn act_dim(&self) -> usize {
    1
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

/// Pure-Rust 2-link planar robotic arm `Reacher2D` (zero MuJoCo/C++ dependency).
///
/// Observation (8D): `[cos(q1), sin(q1), cos(q2), sin(q2), w1/4, w2/4, tip_x - tx, tip_y - ty]`.
/// Action (2D): joint torques `[u1, u2]` in `[-1.0, 1.0]^2`.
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

impl ContinuousEnv for Reacher2D {
  fn obs_dim(&self) -> usize {
    8
  }

  fn act_dim(&self) -> usize {
    2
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

    // Coupled 2-link angular inertia approximation with viscous damping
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

/// Flat Structure-of-Arrays (SoA) Replay Buffer for continuous actions.
#[derive(Debug, Clone)]
pub struct ContinuousReplayBuffer {
  capacity: usize,
  obs_dim: usize,
  act_dim: usize,
  write_pos: usize,
  len: usize,
  obs: Vec<f32>,
  next_obs: Vec<f32>,
  actions: Vec<f32>,
  rewards: Vec<f32>,
  terminated: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ContBatch {
  pub obs: Vec<f32>,
  pub next_obs: Vec<f32>,
  pub actions: Vec<f32>,
  pub rewards: Vec<f32>,
  pub terminated: Vec<f32>,
}

impl ContinuousReplayBuffer {
  pub fn new(capacity: usize, obs_dim: usize, act_dim: usize) -> Self {
    let cap = capacity.max(1);
    Self {
      capacity: cap,
      obs_dim,
      act_dim,
      write_pos: 0,
      len: 0,
      obs: vec![0.0; cap * obs_dim],
      next_obs: vec![0.0; cap * obs_dim],
      actions: vec![0.0; cap * act_dim],
      rewards: vec![0.0; cap],
      terminated: vec![0.0; cap],
    }
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.len
  }

  pub fn push(
    &mut self,
    obs: &[f32],
    act: &[f32],
    reward: f32,
    next_obs: &[f32],
    terminated: bool,
  ) {
    let idx = self.write_pos;
    let o_s = idx * self.obs_dim;
    let a_s = idx * self.act_dim;
    self.obs[o_s..o_s + self.obs_dim].copy_from_slice(obs);
    self.next_obs[o_s..o_s + self.obs_dim].copy_from_slice(next_obs);
    self.actions[a_s..a_s + self.act_dim].copy_from_slice(act);
    self.rewards[idx] = reward;
    self.terminated[idx] = if terminated { 1.0 } else { 0.0 };
    self.write_pos = (self.write_pos + 1) % self.capacity;
    if self.len < self.capacity {
      self.len += 1;
    }
  }

  pub fn sample(&self, batch_size: usize, rng: &mut Rng) -> Result<ContBatch, String> {
    if self.len == 0 {
      return Err("empty continuous replay buffer".to_string());
    }
    let mut obs = Vec::with_capacity(batch_size * self.obs_dim);
    let mut next_obs = Vec::with_capacity(batch_size * self.obs_dim);
    let mut actions = Vec::with_capacity(batch_size * self.act_dim);
    let mut rewards = Vec::with_capacity(batch_size);
    let mut terminated = Vec::with_capacity(batch_size);

    for _ in 0..batch_size {
      let idx = rng.gen_range_usize(self.len);
      let o_s = idx * self.obs_dim;
      let a_s = idx * self.act_dim;
      obs.extend_from_slice(&self.obs[o_s..o_s + self.obs_dim]);
      next_obs.extend_from_slice(&self.next_obs[o_s..o_s + self.obs_dim]);
      actions.extend_from_slice(&self.actions[a_s..a_s + self.act_dim]);
      rewards.push(self.rewards[idx]);
      terminated.push(self.terminated[idx]);
    }
    Ok(ContBatch { obs, next_obs, actions, rewards, terminated })
  }
}
