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
  pub fn gen_range_usize(&mut self, upper: usize) -> usize {
    if upper <= 1 {
      return 0;
    }
    (self.next_u64() as usize) % upper
  }
}

/// Exact Gymnasium `CartPole-v1` physics.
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

  /// Returns `(next_obs, reward, terminated, truncated)`.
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

/// Pure-Rust 2D rigid-body LunarLander environment (zero Box2D/C++ dependencies).
///
/// Observation (8D): `[x, y, vx, vy, angle, angular_vel, left_contact, right_contact]`.
/// Actions (4): `0 = noop`, `1 = left thruster`, `2 = main thruster`, `3 = right thruster`.
#[derive(Debug, Clone)]
pub struct LunarLander {
  pub max_steps: usize,
  x: f64,
  y: f64,
  vx: f64,
  vy: f64,
  angle: f64,
  ang_vel: f64,
  prev_shaping: f64,
  steps: usize,
  rng: Rng,
}

impl LunarLander {
  pub const OBS_DIM: usize = 8;
  pub const NUM_ACTIONS: usize = 4;
  const DT: f64 = 0.05;
  const GRAVITY: f64 = 1.62;
  const MAIN_THRUST: f64 = 4.2;
  const SIDE_THRUST: f64 = 1.1;
  const SIDE_TORQUE: f64 = 2.6;

  pub fn new(seed: u64) -> Self {
    let mut env = Self {
      max_steps: 250,
      x: 0.0,
      y: 1.0,
      vx: 0.0,
      vy: 0.0,
      angle: 0.0,
      ang_vel: 0.0,
      prev_shaping: 0.0,
      steps: 0,
      rng: Rng::from_seed(seed),
    };
    let _ = env.reset();
    env
  }

  fn shaping(&self, left_leg: f64, right_leg: f64) -> f64 {
    let dist = (self.x * self.x + self.y * self.y).sqrt();
    let speed = (self.vx * self.vx + self.vy * self.vy).sqrt();
    -100.0 * dist - 100.0 * speed - 100.0 * self.angle.abs() + 10.0 * left_leg + 10.0 * right_leg
  }

  fn leg_contacts(&self) -> (f64, f64) {
    let half_w = 0.08;
    let left_y = self.y - half_w * self.angle.sin();
    let right_y = self.y + half_w * self.angle.sin();
    (if left_y <= 0.02 { 1.0 } else { 0.0 }, if right_y <= 0.02 { 1.0 } else { 0.0 })
  }

  fn obs(&self) -> [f32; 8] {
    let (l, r) = self.leg_contacts();
    [
      self.x as f32,
      self.y as f32,
      self.vx as f32,
      self.vy as f32,
      self.angle as f32,
      self.ang_vel as f32,
      l as f32,
      r as f32,
    ]
  }

  pub fn reset(&mut self) -> [f32; 8] {
    self.x = self.rng.uniform_f64(-0.25, 0.25);
    self.y = self.rng.uniform_f64(0.95, 1.15);
    self.vx = self.rng.uniform_f64(-0.15, 0.15);
    self.vy = self.rng.uniform_f64(-0.15, 0.05);
    self.angle = self.rng.uniform_f64(-0.15, 0.15);
    self.ang_vel = self.rng.uniform_f64(-0.1, 0.1);
    self.steps = 0;
    let (l, r) = self.leg_contacts();
    self.prev_shaping = self.shaping(l, r);
    self.obs()
  }

  pub fn step(&mut self, action: usize) -> ([f32; 8], f32, bool, bool) {
    let mut ax = 0.0;
    let mut ay = -Self::GRAVITY;
    let mut alpha = -0.35 * self.ang_vel;
    let mut fuel_cost = 0.0;

    match action {
      1 => {
        // Left thruster pushes right (+x) and rotates clockwise (-angle)
        ax += Self::SIDE_THRUST * self.angle.cos();
        ay += Self::SIDE_THRUST * self.angle.sin();
        alpha -= Self::SIDE_TORQUE;
        fuel_cost = 0.03;
      }
      2 => {
        // Main engine pushes along body up axis (-sin(angle), cos(angle))
        ax -= Self::MAIN_THRUST * self.angle.sin();
        ay += Self::MAIN_THRUST * self.angle.cos();
        fuel_cost = 0.15;
      }
      3 => {
        // Right thruster pushes left (-x) and rotates counter-clockwise (+angle)
        ax -= Self::SIDE_THRUST * self.angle.cos();
        ay -= Self::SIDE_THRUST * self.angle.sin();
        alpha += Self::SIDE_TORQUE;
        fuel_cost = 0.03;
      }
      _ => {}
    }

    self.vx += ax * Self::DT;
    self.vy += ay * Self::DT;
    self.x += self.vx * Self::DT;
    self.y += self.vy * Self::DT;
    self.ang_vel += alpha * Self::DT;
    self.angle += self.ang_vel * Self::DT;
    self.steps += 1;

    let (l, r) = self.leg_contacts();
    let new_shaping = self.shaping(l, r);
    let mut reward = (new_shaping - self.prev_shaping) - fuel_cost;
    self.prev_shaping = new_shaping;

    let out_of_bounds = self.x.abs() > 1.3 || self.y > 1.8 || self.angle.abs() > 1.2;
    let touched_ground = self.y <= 0.0;

    let mut terminated = false;
    if out_of_bounds {
      reward -= 100.0;
      terminated = true;
    } else if touched_ground {
      self.y = 0.0;
      let soft_landing = self.x.abs() <= 0.25
        && self.vy.abs() <= 0.55
        && self.vx.abs() <= 0.45
        && self.angle.abs() <= 0.25;
      reward += if soft_landing { 100.0 } else { -100.0 };
      terminated = true;
    }

    let truncated = !terminated && self.steps >= self.max_steps;
    (self.obs(), reward as f32, terminated, truncated)
  }
}

/// Minimal discrete-action environment interface for `rie-rl v0.2.0` DQN trainers.
pub trait DiscreteEnv {
  fn reset_vec(&mut self) -> Vec<f32>;
  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool);
}

impl DiscreteEnv for CartPole {
  fn reset_vec(&mut self) -> Vec<f32> {
    self.reset().to_vec()
  }

  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool) {
    let (obs, r, term, trunc) = self.step(action);
    (obs.to_vec(), r, term, trunc)
  }
}

impl DiscreteEnv for LunarLander {
  fn reset_vec(&mut self) -> Vec<f32> {
    self.reset().to_vec()
  }

  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool) {
    let (obs, r, term, trunc) = self.step(action);
    (obs.to_vec(), r, term, trunc)
  }
}

/// Complete binary `SumTree` supporting `O(log N)` proportional sampling and priority updates.
#[derive(Debug, Clone)]
pub struct SumTree {
  capacity: usize,
  tree: Vec<f64>,
}

impl SumTree {
  pub fn new(capacity: usize) -> Self {
    let cap = capacity.max(1).next_power_of_two();
    Self { capacity: cap, tree: vec![0.0; 2 * cap] }
  }

  #[inline]
  pub fn total(&self) -> f64 {
    self.tree[1]
  }

  #[inline]
  pub fn get_leaf(&self, data_idx: usize) -> f64 {
    self.tree[self.capacity + data_idx]
  }

  pub fn update(&mut self, data_idx: usize, priority: f64) {
    let mut pos = self.capacity + data_idx;
    let clamped = priority.max(1e-12);
    self.tree[pos] = clamped;
    pos >>= 1;
    while pos >= 1 {
      self.tree[pos] = self.tree[pos << 1] + self.tree[(pos << 1) | 1];
      pos >>= 1;
    }
  }

  /// Descends the tree in `O(log N)` to find the leaf corresponding to cumulative mass `value`.
  pub fn sample_idx(&self, mut value: f64, len: usize) -> usize {
    let mut pos = 1usize;
    while pos < self.capacity {
      let left = pos << 1;
      let left_sum = self.tree[left];
      if value <= left_sum || left_sum <= 0.0 {
        pos = left;
      } else {
        value -= left_sum;
        pos = left | 1;
      }
    }
    let idx = pos - self.capacity;
    if len == 0 { 0 } else { idx.min(len - 1) }
  }
}

/// Contiguous Structure-of-Arrays (SoA) Replay Buffer supporting both Uniform and
/// Prioritized Experience Replay (PER, Schaul et al. 2016) with zero per-transition heap allocations.
#[derive(Debug, Clone)]
pub struct SoaReplayBuffer {
  capacity: usize,
  obs_dim: usize,
  prioritized: bool,
  alpha: f64,
  eps: f64,
  max_priority: f64,
  write_pos: usize,
  len: usize,
  obs: Vec<f32>,
  next_obs: Vec<f32>,
  actions: Vec<i32>,
  rewards: Vec<f32>,
  terminated: Vec<f32>,
  tree: SumTree,
}

#[derive(Debug, Clone)]
pub struct ReplayBatch {
  pub indices: Vec<usize>,
  pub obs: Vec<f32>,
  pub next_obs: Vec<f32>,
  pub actions: Vec<i32>,
  pub rewards: Vec<f32>,
  pub terminated: Vec<f32>,
  pub is_weights: Vec<f32>,
}

impl SoaReplayBuffer {
  pub fn new(capacity: usize, obs_dim: usize, prioritized: bool, alpha: f64) -> Self {
    let cap = capacity.max(1);
    Self {
      capacity: cap,
      obs_dim,
      prioritized,
      alpha,
      eps: 1e-5,
      max_priority: 1.0,
      write_pos: 0,
      len: 0,
      obs: vec![0.0; cap * obs_dim],
      next_obs: vec![0.0; cap * obs_dim],
      actions: vec![0; cap],
      rewards: vec![0.0; cap],
      terminated: vec![0.0; cap],
      tree: SumTree::new(cap),
    }
  }

  #[inline]
  pub fn len(&self) -> usize {
    self.len
  }

  pub fn push(
    &mut self,
    obs: &[f32],
    action: usize,
    reward: f32,
    next_obs: &[f32],
    terminated: bool,
  ) {
    let idx = self.write_pos;
    let start = idx * self.obs_dim;
    self.obs[start..start + self.obs_dim].copy_from_slice(obs);
    self.next_obs[start..start + self.obs_dim].copy_from_slice(next_obs);
    self.actions[idx] = action as i32;
    self.rewards[idx] = reward;
    self.terminated[idx] = if terminated { 1.0 } else { 0.0 };
    if self.prioritized {
      self.tree.update(idx, self.max_priority.powf(self.alpha));
    }
    self.write_pos = (self.write_pos + 1) % self.capacity;
    if self.len < self.capacity {
      self.len += 1;
    }
  }

  /// Stratified PER sampling (or uniform sampling when `prioritized == false`).
  pub fn sample(&self, batch_size: usize, beta: f64, rng: &mut Rng) -> Result<ReplayBatch, String> {
    if self.len == 0 {
      return Err("cannot sample from empty replay buffer".to_string());
    }
    let mut indices = Vec::with_capacity(batch_size);
    let mut obs = Vec::with_capacity(batch_size * self.obs_dim);
    let mut next_obs = Vec::with_capacity(batch_size * self.obs_dim);
    let mut actions = Vec::with_capacity(batch_size);
    let mut rewards = Vec::with_capacity(batch_size);
    let mut terminated = Vec::with_capacity(batch_size);
    let mut raw_weights = Vec::with_capacity(batch_size);

    let total_p = self.tree.total().max(1e-12);
    let segment = total_p / batch_size.max(1) as f64;
    let mut max_w = 0.0f64;

    for i in 0..batch_size {
      let idx = if self.prioritized {
        let low = segment * i as f64;
        let query = low + rng.next_f64() * segment;
        self.tree.sample_idx(query, self.len)
      } else {
        rng.gen_range_usize(self.len)
      };

      let w = if self.prioritized {
        let prob = (self.tree.get_leaf(idx) / total_p).max(1e-12);
        ((self.len as f64) * prob).powf(-beta)
      } else {
        1.0
      };
      if w > max_w {
        max_w = w;
      }

      indices.push(idx);
      let start = idx * self.obs_dim;
      obs.extend_from_slice(&self.obs[start..start + self.obs_dim]);
      next_obs.extend_from_slice(&self.next_obs[start..start + self.obs_dim]);
      actions.push(self.actions[idx]);
      rewards.push(self.rewards[idx]);
      terminated.push(self.terminated[idx]);
      raw_weights.push(w);
    }

    let inv_max = if max_w > 0.0 { 1.0 / max_w } else { 1.0 };
    let is_weights = raw_weights.into_iter().map(|w| (w * inv_max) as f32).collect();

    Ok(ReplayBatch { indices, obs, next_obs, actions, rewards, terminated, is_weights })
  }

  pub fn update_priorities(&mut self, indices: &[usize], abs_td_errors: &[f32]) {
    if !self.prioritized {
      return;
    }
    for (&idx, &err) in indices.iter().zip(abs_td_errors.iter()) {
      let p = (err.abs() as f64) + self.eps;
      if p > self.max_priority {
        self.max_priority = p;
      }
      self.tree.update(idx, p.powf(self.alpha));
    }
  }
}
