use serde::{Deserialize, Serialize};

use crate::envs::{CliffWalking, Env, FrozenLake4x4, Rng};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpResult {
  pub iterations: usize,
  pub final_bellman_residual: f64,
  pub max_contraction_ratio: f64,
  pub start_value: f64,
  pub v_star: Vec<f64>,
  pub policy: Vec<usize>,
  pub eval_success_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TabularFrozenLakeRow {
  pub algorithm: String,
  pub episodes: usize,
  pub max_q_err_vs_dp: f64,
  pub mean_v_err_vs_dp: f64,
  pub greedy_success_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CliffWalkingComparison {
  pub episodes: usize,
  pub sarsa_last_500_mean_return: f64,
  pub q_learning_last_500_mean_return: f64,
  pub expected_sarsa_last_500_mean_return: f64,
  pub sarsa_greedy_return: f64,
  pub q_learning_greedy_return: f64,
  pub expected_sarsa_greedy_return: f64,
  pub sarsa_cliff_falls: usize,
  pub q_learning_cliff_falls: usize,
  pub expected_sarsa_cliff_falls: usize,
}

fn q_from_v(env: &FrozenLake4x4, v: &[f64], state: usize, action: usize, gamma: f64) -> f64 {
  env
    .transitions(state, action)
    .iter()
    .map(|t| {
      let next_v = if t.terminated { 0.0 } else { v[t.next_state] };
      t.prob * (t.reward + gamma * next_v)
    })
    .sum()
}

fn greedy_action_from_slice(row: &[f64]) -> usize {
  let mut best_a = 0usize;
  let mut best_q = f64::NEG_INFINITY;
  for (a, &val) in row.iter().enumerate() {
    if val > best_q {
      best_q = val;
      best_a = a;
    }
  }
  best_a
}

fn epsilon_greedy(q_row: &[f64], epsilon: f64, rng: &mut Rng) -> usize {
  if rng.next_f64() < epsilon {
    rng.gen_range_usize(q_row.len())
  } else {
    greedy_action_from_slice(q_row)
  }
}

pub fn evaluate_frozen_lake_policy(
  policy: &[usize],
  slippery: bool,
  episodes: usize,
  seed: u64,
) -> f64 {
  let mut env = FrozenLake4x4::new(slippery, seed);
  let mut successes = 0usize;
  for _ in 0..episodes {
    let mut s = env.reset(None);
    loop {
      let act = policy.get(s).copied().unwrap_or(0);
      let out = env.step(act);
      s = out.obs;
      if out.reward > 0.5 {
        successes += 1;
      }
      if out.done() {
        break;
      }
    }
  }
  successes as f64 / episodes.max(1) as f64
}

/// Exact Value Iteration with contraction-ratio instrumentation.
pub fn value_iteration(
  env: &FrozenLake4x4,
  gamma: f64,
  tol: f64,
  max_iters: usize,
) -> (DpResult, Vec<[f64; FrozenLake4x4::NUM_ACTIONS]>) {
  let n_s = FrozenLake4x4::NUM_STATES;
  let n_a = FrozenLake4x4::NUM_ACTIONS;
  let mut v = vec![0.0f64; n_s];
  let mut prev_delta: Option<f64> = None;
  let mut max_ratio = 0.0f64;
  let mut final_delta = 0.0f64;
  let mut iters = 0usize;

  for iter in 1..=max_iters {
    iters = iter;
    let mut next_v = vec![0.0f64; n_s];
    let mut delta = 0.0f64;
    for s in 0..n_s {
      if FrozenLake4x4::is_terminal_state(s) {
        continue;
      }
      let mut best = f64::NEG_INFINITY;
      for a in 0..n_a {
        let q = q_from_v(env, &v, s, a, gamma);
        if q > best {
          best = q;
        }
      }
      next_v[s] = best;
      let diff = (best - v[s]).abs();
      if diff > delta {
        delta = diff;
      }
    }
    if let Some(prev) = prev_delta
      && prev > 1e-12
    {
      let ratio = delta / prev;
      if ratio > max_ratio {
        max_ratio = ratio;
      }
    }
    prev_delta = Some(delta);
    final_delta = delta;
    v = next_v;
    if delta < tol {
      break;
    }
  }

  let mut q_star = vec![[0.0f64; FrozenLake4x4::NUM_ACTIONS]; n_s];
  let mut policy = vec![0usize; n_s];
  for s in 0..n_s {
    for (a, slot) in q_star[s].iter_mut().enumerate().take(n_a) {
      *slot = q_from_v(env, &v, s, a, gamma);
    }
    policy[s] = greedy_action_from_slice(&q_star[s]);
  }
  let eval_success_rate = evaluate_frozen_lake_policy(&policy, env.slippery, 2_000, 4242);
  let res = DpResult {
    iterations: iters,
    final_bellman_residual: final_delta,
    max_contraction_ratio: max_ratio,
    start_value: v[0],
    v_star: v,
    policy,
    eval_success_rate,
  };
  (res, q_star)
}

/// Exact Policy Iteration (iterative policy evaluation + greedy policy improvement).
pub fn policy_iteration(env: &FrozenLake4x4, gamma: f64, tol: f64) -> DpResult {
  let n_s = FrozenLake4x4::NUM_STATES;
  let n_a = FrozenLake4x4::NUM_ACTIONS;
  let mut policy = vec![0usize; n_s];
  let mut v = vec![0.0f64; n_s];
  let mut outer_iters = 0usize;

  for iter in 1..=200 {
    outer_iters = iter;
    loop {
      let mut delta = 0.0f64;
      for s in 0..n_s {
        if FrozenLake4x4::is_terminal_state(s) {
          continue;
        }
        let old = v[s];
        v[s] = q_from_v(env, &v, s, policy[s], gamma);
        delta = delta.max((v[s] - old).abs());
      }
      if delta < tol {
        break;
      }
    }

    let mut stable = true;
    for (s, pol_slot) in policy.iter_mut().enumerate().take(n_s) {
      if FrozenLake4x4::is_terminal_state(s) {
        continue;
      }
      let old_a = *pol_slot;
      let mut best_a = 0usize;
      let mut best_q = f64::NEG_INFINITY;
      for a in 0..n_a {
        let q = q_from_v(env, &v, s, a, gamma);
        if q > best_q {
          best_q = q;
          best_a = a;
        }
      }
      *pol_slot = best_a;
      if best_a != old_a {
        stable = false;
      }
    }
    if stable {
      break;
    }
  }

  let mut residual = 0.0f64;
  for s in 0..n_s {
    if FrozenLake4x4::is_terminal_state(s) {
      continue;
    }
    let mut best_q = f64::NEG_INFINITY;
    for a in 0..n_a {
      best_q = best_q.max(q_from_v(env, &v, s, a, gamma));
    }
    residual = residual.max((best_q - v[s]).abs());
  }

  let eval_success_rate = evaluate_frozen_lake_policy(&policy, env.slippery, 2_000, 4242);
  DpResult {
    iterations: outer_iters,
    final_bellman_residual: residual,
    max_contraction_ratio: gamma,
    start_value: v[0],
    v_star: v,
    policy,
    eval_success_rate,
  }
}

fn summarize_frozen_lake_q(
  algorithm: &str,
  episodes: usize,
  q: &[[f64; FrozenLake4x4::NUM_ACTIONS]],
  q_star: &[[f64; FrozenLake4x4::NUM_ACTIONS]],
  v_star: &[f64],
  slippery: bool,
) -> TabularFrozenLakeRow {
  let mut max_q_err = 0.0f64;
  let mut sum_v_err = 0.0f64;
  let mut non_terminal = 0usize;
  let mut policy = vec![0usize; FrozenLake4x4::NUM_STATES];
  for s in 0..FrozenLake4x4::NUM_STATES {
    policy[s] = greedy_action_from_slice(&q[s]);
    if FrozenLake4x4::is_terminal_state(s) {
      continue;
    }
    non_terminal += 1;
    let v_est = q[s][policy[s]];
    sum_v_err += (v_est - v_star[s]).abs();
    for a in 0..FrozenLake4x4::NUM_ACTIONS {
      max_q_err = max_q_err.max((q[s][a] - q_star[s][a]).abs());
    }
  }
  let greedy_success_rate = evaluate_frozen_lake_policy(&policy, slippery, 2_000, 4242);
  TabularFrozenLakeRow {
    algorithm: algorithm.to_string(),
    episodes,
    max_q_err_vs_dp: max_q_err,
    mean_v_err_vs_dp: sum_v_err / non_terminal.max(1) as f64,
    greedy_success_rate,
  }
}

/// Model-free tabular comparison on stochastic `FrozenLake4x4` against exact DP `Q*`.
pub fn benchmark_frozen_lake_tabular(
  q_star: &[[f64; FrozenLake4x4::NUM_ACTIONS]],
  v_star: &[f64],
  gamma: f64,
  episodes: usize,
) -> Vec<TabularFrozenLakeRow> {
  let mut rows = Vec::with_capacity(4);

  // 1. First-Visit Monte Carlo Control (GLIE epsilon decay)
  {
    let mut env = FrozenLake4x4::new(true, 101);
    let mut rng = Rng::from_seed(201);
    let mut q = vec![[0.0f64; 4]; 16];
    let mut counts = vec![[0u64; 4]; 16];
    let mut traj: Vec<(usize, usize, f64)> = Vec::with_capacity(128);
    for ep in 0..episodes {
      let eps = (1.0 - (ep as f64 / episodes as f64)).max(0.05);
      let mut s = env.reset(None);
      traj.clear();
      loop {
        let a = epsilon_greedy(&q[s], eps, &mut rng);
        let out = env.step(a);
        traj.push((s, a, out.reward as f64));
        s = out.obs;
        if out.done() {
          break;
        }
      }
      let mut g = 0.0f64;
      let mut visited = [[false; 4]; 16];
      let mut first_idx = [[usize::MAX; 4]; 16];
      for (idx, &(st, ac, _)) in traj.iter().enumerate() {
        if first_idx[st][ac] == usize::MAX {
          first_idx[st][ac] = idx;
        }
      }
      for (idx, &(st, ac, r)) in traj.iter().enumerate().rev() {
        g = r + gamma * g;
        if first_idx[st][ac] == idx && !visited[st][ac] {
          visited[st][ac] = true;
          counts[st][ac] += 1;
          let alpha = 1.0 / counts[st][ac] as f64;
          q[st][ac] += alpha * (g - q[st][ac]);
        }
      }
    }
    rows.push(summarize_frozen_lake_q("First-Visit MC", episodes, &q, q_star, v_star, true));
  }

  // 2. SARSA (On-Policy TD(0))
  {
    let mut env = FrozenLake4x4::new(true, 102);
    let mut rng = Rng::from_seed(202);
    let mut q = vec![[0.0f64; 4]; 16];
    for ep in 0..episodes {
      let eps = (1.0 - (ep as f64 / episodes as f64)).max(0.02);
      let alpha = 0.15 * (1.0 - 0.85 * (ep as f64 / episodes as f64));
      let mut s = env.reset(None);
      let mut a = epsilon_greedy(&q[s], eps, &mut rng);
      loop {
        let out = env.step(a);
        let next_a = epsilon_greedy(&q[out.obs], eps, &mut rng);
        let target =
          out.reward as f64 + if out.terminated { 0.0 } else { gamma * q[out.obs][next_a] };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        a = next_a;
        if out.done() {
          break;
        }
      }
    }
    rows.push(summarize_frozen_lake_q("SARSA", episodes, &q, q_star, v_star, true));
  }

  // 3. Q-Learning (Off-Policy TD(0))
  {
    let mut env = FrozenLake4x4::new(true, 103);
    let mut rng = Rng::from_seed(203);
    let mut q = vec![[0.0f64; 4]; 16];
    for ep in 0..episodes {
      let eps = (1.0 - (ep as f64 / episodes as f64)).max(0.05);
      let alpha = 0.15 * (1.0 - 0.85 * (ep as f64 / episodes as f64));
      let mut s = env.reset(None);
      loop {
        let a = epsilon_greedy(&q[s], eps, &mut rng);
        let out = env.step(a);
        let max_next = q[out.obs].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let target = out.reward as f64 + if out.terminated { 0.0 } else { gamma * max_next };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        if out.done() {
          break;
        }
      }
    }
    rows.push(summarize_frozen_lake_q("Q-Learning", episodes, &q, q_star, v_star, true));
  }

  // 4. Expected SARSA (Lower-variance TD(0))
  {
    let mut env = FrozenLake4x4::new(true, 104);
    let mut rng = Rng::from_seed(204);
    let mut q = vec![[0.0f64; 4]; 16];
    for ep in 0..episodes {
      let eps = (1.0 - (ep as f64 / episodes as f64)).max(0.02);
      let alpha = 0.15 * (1.0 - 0.85 * (ep as f64 / episodes as f64));
      let mut s = env.reset(None);
      loop {
        let a = epsilon_greedy(&q[s], eps, &mut rng);
        let out = env.step(a);
        let next_best = greedy_action_from_slice(&q[out.obs]);
        let mut expected_next = 0.0f64;
        for (na, &val) in q[out.obs].iter().enumerate() {
          let prob = if na == next_best { 1.0 - eps + eps / 4.0 } else { eps / 4.0 };
          expected_next += prob * val;
        }
        let target = out.reward as f64 + if out.terminated { 0.0 } else { gamma * expected_next };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        if out.done() {
          break;
        }
      }
    }
    rows.push(summarize_frozen_lake_q("Expected SARSA", episodes, &q, q_star, v_star, true));
  }

  rows
}

fn eval_cliff_greedy(q: &[[f64; CliffWalking::NUM_ACTIONS]]) -> f64 {
  let mut env = CliffWalking::new();
  let mut s = env.reset(None);
  let mut total = 0.0f64;
  loop {
    let a = greedy_action_from_slice(&q[s]);
    let out = env.step(a);
    total += out.reward as f64;
    s = out.obs;
    if out.done() {
      break;
    }
  }
  total
}

/// Reproduces the classic Sutton & Barto Fig. 6.4 CliffWalking experiment (`eps = 0.1`):
/// SARSA learns the safe upper detour (higher online return), while Q-Learning learns
/// the risky cliff-edge optimal path (shorter greedy path `-13`, worse online falls).
pub fn benchmark_cliff_walking(episodes: usize) -> CliffWalkingComparison {
  let eps = 0.1;
  let alpha = 0.5;
  let gamma = 1.0;
  let tail_window = 500.min(episodes);

  // 1. SARSA
  let (sarsa_tail, sarsa_greedy, sarsa_falls) = {
    let mut env = CliffWalking::new();
    let mut rng = Rng::from_seed(301);
    let mut q = vec![[0.0f64; 4]; CliffWalking::NUM_STATES];
    let mut returns = Vec::with_capacity(episodes);
    let mut falls = 0usize;
    for _ in 0..episodes {
      let mut s = env.reset(None);
      let mut a = epsilon_greedy(&q[s], eps, &mut rng);
      let mut ep_ret = 0.0f64;
      loop {
        let out = env.step(a);
        if out.reward <= -99.0 {
          falls += 1;
        }
        ep_ret += out.reward as f64;
        let next_a = epsilon_greedy(&q[out.obs], eps, &mut rng);
        let target =
          out.reward as f64 + if out.terminated { 0.0 } else { gamma * q[out.obs][next_a] };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        a = next_a;
        if out.done() {
          break;
        }
      }
      returns.push(ep_ret);
    }
    let tail_mean: f64 = returns[episodes - tail_window..].iter().sum::<f64>() / tail_window as f64;
    (tail_mean, eval_cliff_greedy(&q), falls)
  };

  // 2. Q-Learning
  let (ql_tail, ql_greedy, ql_falls) = {
    let mut env = CliffWalking::new();
    let mut rng = Rng::from_seed(302);
    let mut q = vec![[0.0f64; 4]; CliffWalking::NUM_STATES];
    let mut returns = Vec::with_capacity(episodes);
    let mut falls = 0usize;
    for _ in 0..episodes {
      let mut s = env.reset(None);
      let mut ep_ret = 0.0f64;
      loop {
        let a = epsilon_greedy(&q[s], eps, &mut rng);
        let out = env.step(a);
        if out.reward <= -99.0 {
          falls += 1;
        }
        ep_ret += out.reward as f64;
        let max_next = q[out.obs].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let target = out.reward as f64 + if out.terminated { 0.0 } else { gamma * max_next };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        if out.done() {
          break;
        }
      }
      returns.push(ep_ret);
    }
    let tail_mean: f64 = returns[episodes - tail_window..].iter().sum::<f64>() / tail_window as f64;
    (tail_mean, eval_cliff_greedy(&q), falls)
  };

  // 3. Expected SARSA
  let (es_tail, es_greedy, es_falls) = {
    let mut env = CliffWalking::new();
    let mut rng = Rng::from_seed(303);
    let mut q = vec![[0.0f64; 4]; CliffWalking::NUM_STATES];
    let mut returns = Vec::with_capacity(episodes);
    let mut falls = 0usize;
    for _ in 0..episodes {
      let mut s = env.reset(None);
      let mut ep_ret = 0.0f64;
      loop {
        let a = epsilon_greedy(&q[s], eps, &mut rng);
        let out = env.step(a);
        if out.reward <= -99.0 {
          falls += 1;
        }
        ep_ret += out.reward as f64;
        let next_best = greedy_action_from_slice(&q[out.obs]);
        let mut expected_next = 0.0f64;
        for (na, &val) in q[out.obs].iter().enumerate() {
          let prob = if na == next_best { 1.0 - eps + eps / 4.0 } else { eps / 4.0 };
          expected_next += prob * val;
        }
        let target = out.reward as f64 + if out.terminated { 0.0 } else { gamma * expected_next };
        q[s][a] += alpha * (target - q[s][a]);
        s = out.obs;
        if out.done() {
          break;
        }
      }
      returns.push(ep_ret);
    }
    let tail_mean: f64 = returns[episodes - tail_window..].iter().sum::<f64>() / tail_window as f64;
    (tail_mean, eval_cliff_greedy(&q), falls)
  };

  CliffWalkingComparison {
    episodes,
    sarsa_last_500_mean_return: sarsa_tail,
    q_learning_last_500_mean_return: ql_tail,
    expected_sarsa_last_500_mean_return: es_tail,
    sarsa_greedy_return: sarsa_greedy,
    q_learning_greedy_return: ql_greedy,
    expected_sarsa_greedy_return: es_greedy,
    sarsa_cliff_falls: sarsa_falls,
    q_learning_cliff_falls: ql_falls,
    expected_sarsa_cliff_falls: es_falls,
  }
}
