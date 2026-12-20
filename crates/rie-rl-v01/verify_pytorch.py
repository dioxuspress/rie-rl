#!/usr/bin/env python3
"""PyTorch / Python parity & throughput baseline for rie-rl v0.1.0.

Verifies:
1. Exact FrozenLake 4x4 (slippery, gamma=0.99) DP Value Iteration parity (<= 1e-10)
2. Exact CartPole-v1 & Pendulum-v1 50-step deterministic trajectory parity (<= 1e-6)
3. Pure-Python CartPole-v1 environment stepping throughput baseline (steps/sec)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

GRID = "SFFFFHFHFFFHHFFG"


def frozen_lake_transitions(state: int, action: int, slippery: bool = True):
  if GRID[state] in ("H", "G"):
    return [(1.0, state, 0.0, True)]
  acts = (
    [(action - 1) % 4, action, (action + 1) % 4]
    if slippery
    else [action]
  )
  # Match Rust move order: 0=Left, 1=Down, 2=Right, 3=Up
  prob = 1.0 / len(acts)
  out = []
  for a in acts:
    r, c = divmod(state, 4)
    if a == 0:
      c = max(0, c - 1)
    elif a == 1:
      r = min(3, r + 1)
    elif a == 2:
      c = min(3, c + 1)
    else:
      r = max(0, r - 1)
    ns = r * 4 + c
    tile = GRID[ns]
    out.append((prob, ns, 1.0 if tile == "G" else 0.0, tile in ("H", "G")))
  return out


def value_iteration_torch(gamma: float = 0.99, tol: float = 1e-12) -> list[float]:
  v = torch.zeros(16, dtype=torch.float64)
  for _ in range(10_000):
    next_v = torch.zeros_like(v)
    delta = 0.0
    for s in range(16):
      if GRID[s] in ("H", "G"):
        continue
      q_vals = []
      for a in range(4):
        q = 0.0
        for p, ns, r, term in frozen_lake_transitions(s, a, True):
          q += p * (r + (0.0 if term else gamma * float(v[ns])))
        q_vals.append(q)
      best = max(q_vals)
      next_v[s] = best
      delta = max(delta, abs(best - float(v[s])))
    v = next_v
    if delta < tol:
      break
  return [float(x) for x in v.tolist()]


def cartpole_step(state: list[float], action: int) -> tuple[list[float], float, bool]:
  x, x_dot, theta, theta_dot = state
  gravity = 9.8
  masscart = 1.0
  masspole = 0.1
  total_mass = masscart + masspole
  length = 0.5
  polemass_length = masspole * length
  force = 10.0 if action == 1 else -10.0
  tau = 0.02
  theta_thresh = 12.0 * 2.0 * math.pi / 360.0
  x_thresh = 2.4

  costheta = math.cos(theta)
  sintheta = math.sin(theta)
  temp = (force + polemass_length * theta_dot * theta_dot * sintheta) / total_mass
  thetaacc = (gravity * sintheta - costheta * temp) / (
    length * (4.0 / 3.0 - masspole * costheta * costheta / total_mass)
  )
  xacc = temp - polemass_length * thetaacc * costheta / total_mass
  x += tau * x_dot
  x_dot += tau * xacc
  theta += tau * theta_dot
  theta_dot += tau * thetaacc
  terminated = abs(x) > x_thresh or abs(theta) > theta_thresh
  return [x, x_dot, theta, theta_dot], (0.0 if terminated else 1.0), terminated


def pendulum_step(theta: float, theta_dot: float, u: float):
  u = max(-2.0, min(2.0, u))
  norm_th = ((theta + math.pi) % (2.0 * math.pi)) - math.pi
  costs = norm_th * norm_th + 0.1 * theta_dot * theta_dot + 0.001 * u * u
  new_thdot = theta_dot + (3.0 * 10.0 / 2.0 * math.sin(theta) + 3.0 * u) * 0.05
  new_thdot = max(-8.0, min(8.0, new_thdot))
  new_th = theta + new_thdot * 0.05
  return new_th, new_thdot, -costs


def main() -> None:
  metrics_path = Path(__file__).parent / "metal_metrics.json"
  rust = json.loads(metrics_path.read_text())

  # 1. DP Value Iteration parity
  v_py = value_iteration_torch(0.99, 1e-12)
  v_rs = rust["dp_value_iteration"]["v_star"]
  dp_err = max(abs(a - b) for a, b in zip(v_py, v_rs))
  assert dp_err <= 1e-10, f"DP V* mismatch: {dp_err}"

  # 2. CartPole 50-step trajectory parity
  cp_state = [0.01, -0.02, 0.03, -0.01]
  cp_rew = 0.0
  for t in range(50):
    cp_state, r, term = cartpole_step(cp_state, 1 if t % 2 == 0 else 0)
    cp_rew += r
    if term:
      break
  cp_rs = rust["physics_parity"]["cartpole_final_obs"]
  cp_err = max(abs(float(a) - float(b)) for a, b in zip(cp_state, cp_rs))
  assert cp_err <= 1e-6, f"CartPole obs mismatch: {cp_err}"

  # 3. Pendulum 50-step trajectory parity
  th, thdot = 0.5, -0.25
  pend_rew = 0.0
  for t in range(50):
    torque = float(torch.tensor(2.0 * math.sin(t * 0.17), dtype=torch.float32).item())
    th, thdot, r = pendulum_step(th, thdot, torque)
    pend_rew += float(torch.tensor(r, dtype=torch.float32).item())
  pend_py = [math.cos(th), math.sin(th), thdot]
  pend_rs = rust["physics_parity"]["pendulum_final_obs"]
  pend_err = max(abs(a - b) for a, b in zip(pend_py, pend_rs))
  assert pend_err <= 1e-6, f"Pendulum obs mismatch: {pend_err}"

  # 4. Pure Python CartPole throughput baseline (1 env & 64-env sync loop)
  n_steps = 200_000
  st = [0.01, -0.02, 0.03, -0.01]
  t0 = time.perf_counter()
  for i in range(n_steps):
    st, _, term = cartpole_step(st, i & 1)
    if term:
      st = [0.01, -0.02, 0.03, -0.01]
  py_1env_sps = n_steps / (time.perf_counter() - t0)

  num_envs = 64
  iters = 3_125
  states = [[0.01, -0.02, 0.03, -0.01] for _ in range(num_envs)]
  t1 = time.perf_counter()
  for it in range(iters):
    for e in range(num_envs):
      s, _, term = cartpole_step(states[e], (e + it) & 1)
      states[e] = [0.01, -0.02, 0.03, -0.01] if term else s
  py_64env_sps = (num_envs * iters) / (time.perf_counter() - t1)

  summary = {
    "torch_version": torch.__version__,
    "dp_v_star_max_abs_err": dp_err,
    "cartpole_50step_max_abs_err": cp_err,
    "pendulum_50step_max_abs_err": pend_err,
    "python_cartpole_1env_sps": round(py_1env_sps, 1),
    "python_cartpole_64env_sync_sps": round(py_64env_sps, 1),
  }
  out_path = Path(__file__).parent / "parity_summary.json"
  out_path.write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
