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

  /// Standard normal `N(0, 1)` sample via Box-Muller transform.
  #[inline]
  pub fn next_normal_f64(&mut self) -> f64 {
    let u1 = self.next_f64().max(1e-12);
    let u2 = self.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
  }

  pub fn shuffle<T>(&mut self, slice: &mut [T]) {
    let n = slice.len();
    for i in (1..n).rev() {
      let j = (self.next_u64() as usize) % (i + 1);
      slice.swap(i, j);
    }
  }

  pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
    let u = self.next_f64() as f32;
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
      acc += p;
      if u < acc {
        return idx;
      }
    }
    probs.len().saturating_sub(1)
  }
}

/// Online Welford running mean and variance tracker (CleanRL Details #10/#11).
#[derive(Debug, Clone)]
pub struct RunningMeanStd {
  mean: Vec<f64>,
  var: Vec<f64>,
  count: f64,
}

impl RunningMeanStd {
  pub fn new(dim: usize) -> Self {
    Self { mean: vec![0.0; dim], var: vec![1.0; dim], count: 1e-4 }
  }

  pub fn update_single(&mut self, x: &[f32]) {
    let new_count = self.count + 1.0;
    for (i, &val) in x.iter().enumerate() {
      let v = val as f64;
      let delta = v - self.mean[i];
      let new_mean = self.mean[i] + delta / new_count;
      let m2 = self.var[i] * self.count + delta * (v - new_mean);
      self.mean[i] = new_mean;
      self.var[i] = (m2 / new_count).max(1e-8);
    }
    self.count = new_count;
  }

  pub fn normalize_clipped(&self, x: &[f32], clip: f32) -> Vec<f32> {
    x.iter()
      .enumerate()
      .map(|(i, &val)| {
        let z = ((val as f64 - self.mean[i]) / (self.var[i] + 1e-8).sqrt()) as f32;
        z.clamp(-clip, clip)
      })
      .collect()
  }

  pub fn std_scalar(&self) -> f32 {
    (self.var.first().copied().unwrap_or(1.0) + 1e-8).sqrt() as f32
  }
}

/// Discrete-action environment contract.
pub trait DiscreteEnv {
  fn obs_dim(&self) -> usize;
  fn num_actions(&self) -> usize;
  fn reset_vec(&mut self) -> Vec<f32>;
  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool);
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
    let _ = env.reset_vec();
    env
  }

  fn obs(&self) -> Vec<f32> {
    vec![self.state[0] as f32, self.state[1] as f32, self.state[2] as f32, self.state[3] as f32]
  }
}

impl DiscreteEnv for CartPole {
  fn obs_dim(&self) -> usize {
    4
  }

  fn num_actions(&self) -> usize {
    2
  }

  fn reset_vec(&mut self) -> Vec<f32> {
    for slot in &mut self.state {
      *slot = self.rng.uniform_f64(-0.05, 0.05);
    }
    self.steps = 0;
    self.obs()
  }

  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool) {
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

/// Pure-Rust 2D rigid-body LunarLander environment (8D obs, 4 discrete actions).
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
    let _ = env.reset_vec();
    env
  }

  fn leg_contacts(&self) -> (f64, f64) {
    let half_w = 0.08;
    let left_y = self.y - half_w * self.angle.sin();
    let right_y = self.y + half_w * self.angle.sin();
    (if left_y <= 0.02 { 1.0 } else { 0.0 }, if right_y <= 0.02 { 1.0 } else { 0.0 })
  }

  fn shaping(&self, l: f64, r: f64) -> f64 {
    let dist = (self.x * self.x + self.y * self.y).sqrt();
    let speed = (self.vx * self.vx + self.vy * self.vy).sqrt();
    -100.0 * dist - 100.0 * speed - 100.0 * self.angle.abs() + 10.0 * l + 10.0 * r
  }

  fn obs(&self) -> Vec<f32> {
    let (l, r) = self.leg_contacts();
    vec![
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
}

impl DiscreteEnv for LunarLander {
  fn obs_dim(&self) -> usize {
    8
  }

  fn num_actions(&self) -> usize {
    4
  }

  fn reset_vec(&mut self) -> Vec<f32> {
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

  fn step_vec(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool) {
    let mut ax = 0.0;
    let mut ay = -Self::GRAVITY;
    let mut alpha = -0.35 * self.ang_vel;
    let mut fuel_cost = 0.0;
    match action {
      1 => {
        ax += Self::SIDE_THRUST * self.angle.cos();
        ay += Self::SIDE_THRUST * self.angle.sin();
        alpha -= Self::SIDE_TORQUE;
        fuel_cost = 0.03;
      }
      2 => {
        ax -= Self::MAIN_THRUST * self.angle.sin();
        ay += Self::MAIN_THRUST * self.angle.cos();
        fuel_cost = 0.15;
      }
      3 => {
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

/// Exact Gymnasium `Pendulum-v1` continuous-control environment (3D obs, 1D torque in `[-2, 2]`).
#[derive(Debug, Clone)]
pub struct Pendulum {
  pub max_steps: usize,
  theta: f64,
  theta_dot: f64,
  steps: usize,
  rng: Rng,
}

impl Pendulum {
  pub const OBS_DIM: usize = 3;
  pub const ACT_DIM: usize = 1;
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

  pub fn reset_vec(&mut self) -> Vec<f32> {
    self.theta = self.rng.uniform_f64(-PI, PI);
    self.theta_dot = self.rng.uniform_f64(-1.0, 1.0);
    self.steps = 0;
    self.obs()
  }

  pub fn step_vec(&mut self, torque: f32) -> (Vec<f32>, f32, bool, bool) {
    let u = (torque as f64).clamp(-Self::MAX_TORQUE, Self::MAX_TORQUE);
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
