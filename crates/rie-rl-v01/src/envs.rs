use std::f64::consts::PI;

use burn::tensor::{Device as BurnDevice, Tensor as BurnTensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Fast, deterministic, zero-dependency PRNG (`Xoshiro256++` seeded via `SplitMix64`).
///
/// Implementing our own small PRNG guarantees bit-identical trajectories across
/// Rust and Python parity scripts without coupling to external crate upgrades.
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

  /// Uniform `f64` in `[0.0, 1.0)`.
  #[inline]
  pub fn next_f64(&mut self) -> f64 {
    ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
  }

  /// Uniform `f64` in `[low, high)`.
  #[inline]
  pub fn uniform_f64(&mut self, low: f64, high: f64) -> f64 {
    low + (high - low) * self.next_f64()
  }

  /// Uniform `usize` in `[0, upper)`. Returns `0` if `upper == 0`.
  #[inline]
  pub fn gen_range_usize(&mut self, upper: usize) -> usize {
    if upper <= 1 {
      return 0;
    }
    (self.next_u64() as usize) % upper
  }
}

/// Result of a single environment step, explicitly separating true MDP termination
/// (`terminated`) from artificial time-limit truncation (`truncated`).
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutcome<O> {
  pub obs: O,
  pub reward: f32,
  pub terminated: bool,
  pub truncated: bool,
}

impl<O> StepOutcome<O> {
  #[inline]
  pub fn done(&self) -> bool {
    self.terminated || self.truncated
  }
}

/// Core single-environment contract for `rie-rl`.
pub trait Env: Send {
  type Obs: Clone + Send;
  type Action: Copy + Send + Sync;

  fn reset(&mut self, seed: Option<u64>) -> Self::Obs;
  fn step(&mut self, action: Self::Action) -> StepOutcome<Self::Obs>;
}

/// Trait for environments whose observations serialize into fixed-length `f32` slices,
/// enabling flat contiguous packing into Burn 0.22 `Tensor<2>`.
pub trait FlatObsEnv: Env {
  const OBS_DIM: usize;
  fn write_obs(obs: &Self::Obs, dst: &mut [f32]);
}

/// Transition tuple `(prob, next_state, reward, terminated)` for exact tabular DP.
#[derive(Debug, Clone, Copy)]
pub struct Transition {
  pub prob: f64,
  pub next_state: usize,
  pub reward: f64,
  pub terminated: bool,
}

/// Classic 4x4 FrozenLake grid:
/// ```text
/// S F F F
/// F H F H
/// F F F H
/// H F F G
/// ```
/// Actions: `0 = Left`, `1 = Down`, `2 = Right`, `3 = Up`.
#[derive(Debug, Clone)]
pub struct FrozenLake4x4 {
  pub slippery: bool,
  pub max_steps: usize,
  state: usize,
  steps: usize,
  rng: Rng,
}

impl FrozenLake4x4 {
  pub const NUM_STATES: usize = 16;
  pub const NUM_ACTIONS: usize = 4;
  const GRID: [u8; 16] = [
    b'S', b'F', b'F', b'F', // row 0
    b'F', b'H', b'F', b'H', // row 1
    b'F', b'F', b'F', b'H', // row 2
    b'H', b'F', b'F', b'G', // row 3
  ];

  pub fn new(slippery: bool, seed: u64) -> Self {
    Self { slippery, max_steps: 100, state: 0, steps: 0, rng: Rng::from_seed(seed) }
  }

  pub fn is_terminal_state(state: usize) -> bool {
    matches!(Self::GRID.get(state).copied(), Some(b'H' | b'G'))
  }

  fn move_one(state: usize, action: usize) -> usize {
    let row = state / 4;
    let col = state % 4;
    let (nr, nc) = match action {
      0 => (row, col.saturating_sub(1)),
      1 => ((row + 1).min(3), col),
      2 => (row, (col + 1).min(3)),
      _ => (row.saturating_sub(1), col),
    };
    nr * 4 + nc
  }

  /// Exact transition model `P(s', r | s, a)` used by DP Policy/Value Iteration.
  pub fn transitions(&self, state: usize, action: usize) -> Vec<Transition> {
    if Self::is_terminal_state(state) {
      return vec![Transition { prob: 1.0, next_state: state, reward: 0.0, terminated: true }];
    }
    let candidate_actions: &[(usize, f64)] = if self.slippery {
      match action {
        0 => &[(3, 1.0 / 3.0), (0, 1.0 / 3.0), (1, 1.0 / 3.0)],
        1 => &[(0, 1.0 / 3.0), (1, 1.0 / 3.0), (2, 1.0 / 3.0)],
        2 => &[(1, 1.0 / 3.0), (2, 1.0 / 3.0), (3, 1.0 / 3.0)],
        _ => &[(2, 1.0 / 3.0), (3, 1.0 / 3.0), (0, 1.0 / 3.0)],
      }
    } else {
      match action {
        0 => &[(0, 1.0)],
        1 => &[(1, 1.0)],
        2 => &[(2, 1.0)],
        _ => &[(3, 1.0)],
      }
    };

    candidate_actions
      .iter()
      .map(|&(act, prob)| {
        let next = Self::move_one(state, act);
        let tile = Self::GRID.get(next).copied().unwrap_or(b'H');
        let reward = if tile == b'G' { 1.0 } else { 0.0 };
        let terminated = matches!(tile, b'H' | b'G');
        Transition { prob, next_state: next, reward, terminated }
      })
      .collect()
  }
}

impl Env for FrozenLake4x4 {
  type Obs = usize;
  type Action = usize;

  fn reset(&mut self, seed: Option<u64>) -> Self::Obs {
    if let Some(s) = seed {
      self.rng = Rng::from_seed(s);
    }
    self.state = 0;
    self.steps = 0;
    self.state
  }

  fn step(&mut self, action: Self::Action) -> StepOutcome<Self::Obs> {
    let trans = self.transitions(self.state, action % Self::NUM_ACTIONS);
    let u = self.rng.next_f64();
    let mut acc = 0.0;
    let mut chosen = trans[0];
    for t in &trans {
      acc += t.prob;
      if u < acc {
        chosen = *t;
        break;
      }
    }
    self.state = chosen.next_state;
    self.steps += 1;
    let truncated = !chosen.terminated && self.steps >= self.max_steps;
    StepOutcome {
      obs: self.state,
      reward: chosen.reward as f32,
      terminated: chosen.terminated,
      truncated,
    }
  }
}

/// Sutton & Barto 4x12 CliffWalking environment.
/// Start = `(3, 0)` (state 36), Goal = `(3, 11)` (state 47), Cliff = `(3, 1..=10)`.
/// Actions: `0 = Up`, `1 = Right`, `2 = Down`, `3 = Left`.
#[derive(Debug, Clone)]
pub struct CliffWalking {
  pub max_steps: usize,
  state: usize,
  steps: usize,
}

impl CliffWalking {
  pub const ROWS: usize = 4;
  pub const COLS: usize = 12;
  pub const NUM_STATES: usize = 48;
  pub const NUM_ACTIONS: usize = 4;
  pub const START: usize = 36;
  pub const GOAL: usize = 47;

  pub fn new() -> Self {
    Self { max_steps: 200, state: Self::START, steps: 0 }
  }

  fn is_cliff(row: usize, col: usize) -> bool {
    row == 3 && (1..=10).contains(&col)
  }
}

impl Default for CliffWalking {
  fn default() -> Self {
    Self::new()
  }
}

impl Env for CliffWalking {
  type Obs = usize;
  type Action = usize;

  fn reset(&mut self, _seed: Option<u64>) -> Self::Obs {
    self.state = Self::START;
    self.steps = 0;
    self.state
  }

  fn step(&mut self, action: Self::Action) -> StepOutcome<Self::Obs> {
    let row = self.state / Self::COLS;
    let col = self.state % Self::COLS;
    let (nr, nc) = match action % Self::NUM_ACTIONS {
      0 => (row.saturating_sub(1), col),
      1 => (row, (col + 1).min(Self::COLS - 1)),
      2 => ((row + 1).min(Self::ROWS - 1), col),
      _ => (row, col.saturating_sub(1)),
    };
    self.steps += 1;
    if Self::is_cliff(nr, nc) {
      self.state = Self::START;
      let truncated = self.steps >= self.max_steps;
      return StepOutcome { obs: self.state, reward: -100.0, terminated: false, truncated };
    }
    self.state = nr * Self::COLS + nc;
    let terminated = self.state == Self::GOAL;
    let truncated = !terminated && self.steps >= self.max_steps;
    StepOutcome { obs: self.state, reward: -1.0, terminated, truncated }
  }
}

/// Exact Gymnasium `CartPole-v1` continuous physics (semi-implicit Euler).
/// Observation: `[x, x_dot, theta, theta_dot]`. Action: `0` (left) or `1` (right).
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
    env.reset(None);
    env
  }

  /// Sets exact initial state (used for deterministic cross-language physics parity).
  pub fn reset_exact(&mut self, state: [f64; 4]) -> [f32; 4] {
    self.state = state;
    self.steps = 0;
    self.obs_f32()
  }

  #[inline]
  fn obs_f32(&self) -> [f32; 4] {
    [self.state[0] as f32, self.state[1] as f32, self.state[2] as f32, self.state[3] as f32]
  }
}

impl Env for CartPole {
  type Obs = [f32; 4];
  type Action = usize;

  fn reset(&mut self, seed: Option<u64>) -> Self::Obs {
    if let Some(s) = seed {
      self.rng = Rng::from_seed(s);
    }
    for slot in &mut self.state {
      *slot = self.rng.uniform_f64(-0.05, 0.05);
    }
    self.steps = 0;
    self.obs_f32()
  }

  fn step(&mut self, action: Self::Action) -> StepOutcome<Self::Obs> {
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

    StepOutcome { obs: self.obs_f32(), reward, terminated, truncated }
  }
}

impl FlatObsEnv for CartPole {
  const OBS_DIM: usize = 4;

  #[inline]
  fn write_obs(obs: &Self::Obs, dst: &mut [f32]) {
    dst.copy_from_slice(obs);
  }
}

/// Exact Gymnasium `Pendulum-v1` continuous-control environment.
/// Observation: `[cos(theta), sin(theta), theta_dot]`. Action: torque `f32` clamped to `[-2.0, 2.0]`.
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
    env.reset(None);
    env
  }

  pub fn reset_exact(&mut self, theta: f64, theta_dot: f64) -> [f32; 3] {
    self.theta = theta;
    self.theta_dot = theta_dot;
    self.steps = 0;
    self.obs_f32()
  }

  #[inline]
  fn angle_normalize(x: f64) -> f64 {
    ((x + PI).rem_euclid(2.0 * PI)) - PI
  }

  #[inline]
  fn obs_f32(&self) -> [f32; 3] {
    [self.theta.cos() as f32, self.theta.sin() as f32, self.theta_dot as f32]
  }
}

impl Env for Pendulum {
  type Obs = [f32; 3];
  type Action = f32;

  fn reset(&mut self, seed: Option<u64>) -> Self::Obs {
    if let Some(s) = seed {
      self.rng = Rng::from_seed(s);
    }
    self.theta = self.rng.uniform_f64(-PI, PI);
    self.theta_dot = self.rng.uniform_f64(-1.0, 1.0);
    self.steps = 0;
    self.obs_f32()
  }

  fn step(&mut self, action: Self::Action) -> StepOutcome<Self::Obs> {
    let u = (action as f64).clamp(-Self::MAX_TORQUE, Self::MAX_TORQUE);
    let norm_th = Self::angle_normalize(self.theta);
    let costs = norm_th * norm_th + 0.1 * self.theta_dot * self.theta_dot + 0.001 * u * u;

    let mut new_thdot = self.theta_dot
      + (3.0 * Self::G / (2.0 * Self::L) * self.theta.sin()
        + 3.0 / (Self::M * Self::L * Self::L) * u)
        * Self::DT;
    new_thdot = new_thdot.clamp(-Self::MAX_SPEED, Self::MAX_SPEED);
    let new_th = self.theta + new_thdot * Self::DT;

    self.theta = new_th;
    self.theta_dot = new_thdot;
    self.steps += 1;

    let truncated = self.steps >= self.max_steps;
    StepOutcome { obs: self.obs_f32(), reward: -(costs as f32), terminated: false, truncated }
  }
}

impl FlatObsEnv for Pendulum {
  const OBS_DIM: usize = 3;

  #[inline]
  fn write_obs(obs: &Self::Obs, dst: &mut [f32]) {
    dst.copy_from_slice(obs);
  }
}

/// Output of one vectorized batch step across `N` environments.
///
/// Notice `final_obs`: when environment `i` finishes (`terminated || truncated`),
/// `VecEnv` automatically resets env `i` and places the *new* episode's initial
/// observation in `obs[i]`, while preserving the *pre-reset terminal/truncated*
/// observation in `final_obs[i]` so TD/GAE bootstrapping never reads the wrong state!
#[derive(Debug, Clone)]
pub struct VecStepBatch {
  pub num_envs: usize,
  pub obs_dim: usize,
  pub obs_flat: Vec<f32>,
  pub rewards: Vec<f32>,
  pub terminated: Vec<bool>,
  pub truncated: Vec<bool>,
  pub final_obs: Vec<Option<Vec<f32>>>,
}

impl VecStepBatch {
  /// Packs the contiguous `[num_envs, obs_dim]` observation buffer into a Burn 0.22 `Tensor<2>`.
  pub fn obs_tensor(&self, device: &BurnDevice) -> BurnTensor<2> {
    BurnTensor::<2>::from_data(
      TensorData::new(self.obs_flat.clone(), [self.num_envs, self.obs_dim]),
      device,
    )
  }
}

/// Zero-GIL vectorized environment runner supporting both sequential and Rayon parallel stepping.
pub struct RayonVecEnv<E: FlatObsEnv> {
  envs: Vec<E>,
  parallel_threshold: usize,
}

impl<E: FlatObsEnv> RayonVecEnv<E> {
  pub fn new(envs: Vec<E>, parallel_threshold: usize) -> Self {
    Self { envs, parallel_threshold }
  }

  pub fn num_envs(&self) -> usize {
    self.envs.len()
  }

  pub fn reset_all(&mut self, base_seed: u64) -> Vec<f32> {
    let n = self.envs.len();
    let mut flat = vec![0.0f32; n * E::OBS_DIM];
    for (idx, env) in self.envs.iter_mut().enumerate() {
      let obs = env.reset(Some(base_seed.wrapping_add(idx as u64)));
      let start = idx * E::OBS_DIM;
      E::write_obs(&obs, &mut flat[start..start + E::OBS_DIM]);
    }
    flat
  }

  /// Steps all environments with automatic reset and `final_obs` preservation.
  pub fn step_batch(&mut self, actions: &[E::Action]) -> Result<VecStepBatch, String> {
    let n = self.envs.len();
    if actions.len() != n {
      return Err(format!("actions len {} != num_envs {}", actions.len(), n));
    }
    let dim = E::OBS_DIM;
    let mut obs_flat = vec![0.0f32; n * dim];
    let mut rewards = vec![0.0f32; n];
    let mut terminated = vec![false; n];
    let mut truncated = vec![false; n];
    let mut final_obs: Vec<Option<Vec<f32>>> = vec![None; n];

    let step_one = |env: &mut E,
                    act: E::Action,
                    obs_slot: &mut [f32],
                    rew_slot: &mut f32,
                    term_slot: &mut bool,
                    trunc_slot: &mut bool,
                    final_slot: &mut Option<Vec<f32>>| {
      let outcome = env.step(act);
      *rew_slot = outcome.reward;
      *term_slot = outcome.terminated;
      *trunc_slot = outcome.truncated;
      if outcome.done() {
        let mut terminal_vec = vec![0.0f32; dim];
        E::write_obs(&outcome.obs, &mut terminal_vec);
        *final_slot = Some(terminal_vec);
        let reset_obs = env.reset(None);
        E::write_obs(&reset_obs, obs_slot);
      } else {
        E::write_obs(&outcome.obs, obs_slot);
      }
    };

    if n >= self.parallel_threshold {
      self
        .envs
        .par_iter_mut()
        .zip(actions.par_iter().copied())
        .zip(obs_flat.par_chunks_mut(dim))
        .zip(rewards.par_iter_mut())
        .zip(terminated.par_iter_mut())
        .zip(truncated.par_iter_mut())
        .zip(final_obs.par_iter_mut())
        .for_each(|((((((env, act), obs_slot), r), term), trunc), fobs)| {
          step_one(env, act, obs_slot, r, term, trunc, fobs);
        });
    } else {
      for idx in 0..n {
        let start = idx * dim;
        step_one(
          &mut self.envs[idx],
          actions[idx],
          &mut obs_flat[start..start + dim],
          &mut rewards[idx],
          &mut terminated[idx],
          &mut truncated[idx],
          &mut final_obs[idx],
        );
      }
    }

    Ok(VecStepBatch {
      num_envs: n,
      obs_dim: dim,
      obs_flat,
      rewards,
      terminated,
      truncated,
      final_obs,
    })
  }
}

/// Deterministic physics trajectory snapshot for cross-language parity with `verify_pytorch.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsParityReport {
  pub cartpole_final_obs: [f32; 4],
  pub cartpole_total_reward: f32,
  pub cartpole_steps: usize,
  pub pendulum_final_obs: [f32; 3],
  pub pendulum_total_reward: f32,
  pub pendulum_steps: usize,
}

pub fn run_deterministic_physics_probe() -> PhysicsParityReport {
  let mut cp = CartPole::new(0);
  let _ = cp.reset_exact([0.01, -0.02, 0.03, -0.01]);
  let mut cp_reward = 0.0f32;
  let mut cp_obs = [0.0f32; 4];
  let mut cp_steps = 0usize;
  for t in 0..50 {
    let act = usize::from(t % 2 == 0);
    let out = cp.step(act);
    cp_reward += out.reward;
    cp_obs = out.obs;
    cp_steps += 1;
    if out.done() {
      break;
    }
  }

  let mut pend = Pendulum::new(0);
  let _ = pend.reset_exact(0.5, -0.25);
  let mut pend_reward = 0.0f32;
  let mut pend_obs = [0.0f32; 3];
  let mut pend_steps = 0usize;
  for t in 0..50 {
    let torque = (2.0 * ((t as f64) * 0.17).sin()) as f32;
    let out = pend.step(torque);
    pend_reward += out.reward;
    pend_obs = out.obs;
    pend_steps += 1;
    if out.done() {
      break;
    }
  }

  PhysicsParityReport {
    cartpole_final_obs: cp_obs,
    cartpole_total_reward: cp_reward,
    cartpole_steps: cp_steps,
    pendulum_final_obs: pend_obs,
    pendulum_total_reward: pend_reward,
    pendulum_steps: pend_steps,
  }
}
