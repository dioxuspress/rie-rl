#!/usr/bin/env python3
"""PyTorch golden parity verifier for rie-rl v0.5.0 (Tanh-Gaussian Jacobian, SAC, TD3)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def det_tensor(shape: tuple[int, ...], scale: float, freq: float, phase: float) -> torch.Tensor:
  n = 1
  for d in shape:
    n *= d
  vals = [float(scale * math.sin(phase + (k + 1) * freq)) for k in range(n)]
  return torch.tensor(vals, dtype=torch.float32).reshape(shape)


def init_linear(layer: nn.Linear, scale: float, phase: float) -> None:
  with torch.no_grad():
    layer.weight.copy_(det_tensor(tuple(layer.weight.shape), scale, 0.137, phase))
    layer.bias.copy_(det_tensor(tuple(layer.bias.shape), scale * 0.25, 0.271, phase + 0.5))


def squashed_log_prob(u: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor, act_scale: float) -> torch.Tensor:
  std = log_std.exp()
  base = torch.distributions.Normal(mean, std).log_prob(u).sum(-1, keepdim=True)
  log_det = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u)) + math.log(act_scale)).sum(-1, keepdim=True)
  return base - log_det


class TwinQCritic(nn.Module):
  def __init__(self, obs_dim: int, act_dim: int, hidden: int, phase: float) -> None:
    super().__init__()
    in_dim = obs_dim + act_dim
    self.q1_fc1 = nn.Linear(in_dim, hidden)
    self.q1_fc2 = nn.Linear(hidden, hidden)
    self.q1_out = nn.Linear(hidden, 1)
    self.q2_fc1 = nn.Linear(in_dim, hidden)
    self.q2_fc2 = nn.Linear(hidden, hidden)
    self.q2_out = nn.Linear(hidden, 1)
    init_linear(self.q1_fc1, 0.22, phase + 0.1)
    init_linear(self.q1_fc2, 0.18, phase + 1.1)
    init_linear(self.q1_out, 0.14, phase + 2.1)
    init_linear(self.q2_fc1, 0.22, phase + 3.1)
    init_linear(self.q2_fc2, 0.18, phase + 4.1)
    init_linear(self.q2_out, 0.14, phase + 5.1)

  def forward_q1(self, o: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    x = torch.cat([o, a], dim=1)
    return self.q1_out(F.relu(self.q1_fc2(F.relu(self.q1_fc1(x)))))

  def forward_both(self, o: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.cat([o, a], dim=1)
    q1 = self.q1_out(F.relu(self.q1_fc2(F.relu(self.q1_fc1(x)))))
    q2 = self.q2_out(F.relu(self.q2_fc2(F.relu(self.q2_fc1(x)))))
    return q1, q2


class SacActor(nn.Module):
  def __init__(self, obs_dim: int, act_dim: int, hidden: int, act_scale: float, phase: float) -> None:
    super().__init__()
    self.fc1 = nn.Linear(obs_dim, hidden)
    self.fc2 = nn.Linear(hidden, hidden)
    self.mean_head = nn.Linear(hidden, act_dim)
    self.log_std_head = nn.Linear(hidden, act_dim)
    self.act_scale = act_scale
    init_linear(self.fc1, 0.22, phase + 0.3)
    init_linear(self.fc2, 0.18, phase + 1.3)
    init_linear(self.mean_head, 0.14, phase + 2.3)
    init_linear(self.log_std_head, 0.10, phase + 3.3)

  def sample_with_eps(self, obs: torch.Tensor, eps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h = F.relu(self.fc2(F.relu(self.fc1(obs))))
    mean = self.mean_head(h)
    log_std = torch.tanh(self.log_std_head(h)) * 3.5 - 1.5
    u = mean + log_std.exp() * eps
    act = torch.tanh(u) * self.act_scale
    lp = squashed_log_prob(u, mean, log_std, self.act_scale)
    return act, lp


class Td3Actor(nn.Module):
  def __init__(self, obs_dim: int, act_dim: int, hidden: int, act_scale: float, phase: float) -> None:
    super().__init__()
    self.fc1 = nn.Linear(obs_dim, hidden)
    self.fc2 = nn.Linear(hidden, hidden)
    self.out = nn.Linear(hidden, act_dim)
    self.act_scale = act_scale
    init_linear(self.fc1, 0.22, phase + 0.2)
    init_linear(self.fc2, 0.18, phase + 1.2)
    init_linear(self.out, 0.14, phase + 2.2)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return torch.tanh(self.out(F.relu(self.fc2(F.relu(self.fc1(obs)))))) * self.act_scale


def main() -> None:
  rust = json.loads((Path(__file__).parent / "metal_metrics.json").read_text())["parity_snapshot"]

  # 1. Extreme u = +-15.0 Jacobian check
  ext_u = torch.tensor([[15.0, -15.0], [0.5, -2.5]], dtype=torch.float32)
  ext_m = torch.tensor([[0.1, -0.2], [0.0, 0.3]], dtype=torch.float32)
  ext_ls = torch.tensor([[-0.5, 0.1], [-0.3, -0.1]], dtype=torch.float32)
  ext_lp = squashed_log_prob(ext_u, ext_m, ext_ls, 2.0).reshape(-1).tolist()

  b, obs_dim, act_dim, hidden, act_scale = 8, 3, 1, 16, 2.0
  obs = det_tensor((b, obs_dim), 0.8, 0.31, 0.2)
  next_obs = det_tensor((b, obs_dim), 0.8, 0.37, 1.1)
  act = det_tensor((b, act_dim), 1.4, 0.41, 0.7)
  rew = torch.tensor([[-0.5 - 0.1 * i] for i in range(b)], dtype=torch.float32)
  term = torch.tensor([[1.0 if i == 6 else 0.0] for i in range(b)], dtype=torch.float32)
  eps_next = det_tensor((b, act_dim), 0.9, 0.53, 0.4)
  eps_cur = det_tensor((b, act_dim), 0.9, 0.61, 0.9)

  # 2. SAC 1-step
  sac_actor = SacActor(obs_dim, act_dim, hidden, act_scale, 0.0)
  sac_critic = TwinQCritic(obs_dim, act_dim, hidden, 10.0)
  sac_target = TwinQCritic(obs_dim, act_dim, hidden, 20.0)
  log_alpha = nn.Parameter(torch.tensor([-0.7], dtype=torch.float32))
  opt_c = torch.optim.Adam(sac_critic.parameters(), lr=1e-3, eps=1e-8)
  opt_a = torch.optim.Adam(sac_actor.parameters(), lr=1e-3, eps=1e-8)
  opt_al = torch.optim.Adam([log_alpha], lr=1e-3, eps=1e-8)

  alpha_val = float(log_alpha.exp().item())
  with torch.no_grad():
    na, nlp = sac_actor.sample_with_eps(next_obs, eps_next)
    tq1, tq2 = sac_target.forward_both(next_obs, na)
    y_sac = rew + (1.0 - term) * 0.99 * (torch.min(tq1, tq2) - alpha_val * nlp)

  q1, q2 = sac_critic.forward_both(obs, act)
  c_loss = ((q1 - y_sac) ** 2).mean() + ((q2 - y_sac) ** 2).mean()
  opt_c.zero_grad()
  c_loss.backward()
  opt_c.step()

  for p in sac_critic.parameters():
    p.requires_grad_(False)
  pi_a, pi_lp = sac_actor.sample_with_eps(obs, eps_cur)
  aq1, aq2 = sac_critic.forward_both(obs, pi_a)
  a_loss = (alpha_val * pi_lp - torch.min(aq1, aq2)).mean()
  opt_a.zero_grad()
  a_loss.backward()
  opt_a.step()
  for p in sac_critic.parameters():
    p.requires_grad_(True)

  al_loss = (-log_alpha * (pi_lp.detach() + (-1.0))).mean()
  opt_al.zero_grad()
  al_loss.backward()
  opt_al.step()

  with torch.no_grad():
    for po, pt in zip(sac_critic.parameters(), sac_target.parameters()):
      pt.mul_(0.95).add_(po, alpha=0.05)

  # 3. TD3 1-step
  td3_actor = Td3Actor(obs_dim, act_dim, hidden, act_scale, 30.0)
  td3_target_actor = Td3Actor(obs_dim, act_dim, hidden, act_scale, 40.0)
  td3_critic = TwinQCritic(obs_dim, act_dim, hidden, 50.0)
  td3_target_critic = TwinQCritic(obs_dim, act_dim, hidden, 60.0)
  td3_opt_c = torch.optim.Adam(td3_critic.parameters(), lr=1e-3, eps=1e-8)
  td3_opt_a = torch.optim.Adam(td3_actor.parameters(), lr=1e-3, eps=1e-8)

  with torch.no_grad():
    noise = torch.clamp(det_tensor((b, act_dim), 0.3, 0.71, 0.5), -0.5, 0.5)
    tna = torch.clamp(td3_target_actor(next_obs) + noise, -act_scale, act_scale)
    ttq1, ttq2 = td3_target_critic.forward_both(next_obs, tna)
    y_td3 = rew + (1.0 - term) * 0.99 * torch.min(ttq1, ttq2)

  tq1, tq2 = td3_critic.forward_both(obs, act)
  td3_c_loss = ((tq1 - y_td3) ** 2).mean() + ((tq2 - y_td3) ** 2).mean()
  td3_opt_c.zero_grad()
  td3_c_loss.backward()
  td3_opt_c.step()

  for p in td3_critic.parameters():
    p.requires_grad_(False)
  td3_a_loss = -td3_critic.forward_q1(obs, td3_actor(obs)).mean()
  td3_opt_a.zero_grad()
  td3_a_loss.backward()
  td3_opt_a.step()

  ext_rel_err = max(
    abs(a - b_) / max(abs(a), 1.0) for a, b_ in zip(ext_lp, rust["extreme_u_log_probs"])
  )
  checks = {
    "extreme_u_log_prob_rel_err": ext_rel_err,
    "extreme_u_log_prob_abs_err": max(abs(a - b_) for a, b_ in zip(ext_lp, rust["extreme_u_log_probs"])),
    "sac_critic_loss_err": abs(float(c_loss.item()) - float(rust["sac_critic_loss"])),
    "sac_actor_loss_err": abs(float(a_loss.item()) - float(rust["sac_actor_loss"])),
    "sac_alpha_loss_err": abs(float(al_loss.item()) - float(rust["sac_alpha_loss"])),
    "sac_post_alpha_err": abs(float(log_alpha.exp().item()) - float(rust["sac_post_alpha"])),
    "sac_post_critic_q1_fc1_err": max(
      abs(a - b_) for a, b_ in zip(sac_critic.q1_fc1.weight.detach().reshape(-1).tolist()[:8], rust["sac_post_critic_q1_fc1_first8"])
    ),
    "sac_post_actor_fc1_err": max(
      abs(a - b_) for a, b_ in zip(sac_actor.fc1.weight.detach().reshape(-1).tolist()[:8], rust["sac_post_actor_fc1_first8"])
    ),
    "sac_post_polyak_target_err": max(
      abs(a - b_) for a, b_ in zip(sac_target.q1_fc1.weight.detach().reshape(-1).tolist()[:8], rust["sac_post_polyak_target_q1_fc1_first8"])
    ),
    "td3_critic_loss_err": abs(float(td3_c_loss.item()) - float(rust["td3_critic_loss"])),
    "td3_actor_loss_err": abs(float(td3_a_loss.item()) - float(rust["td3_actor_loss"])),
    "td3_post_actor_fc1_err": max(
      abs(a - b_) for a, b_ in zip(td3_actor.fc1.weight.detach().reshape(-1).tolist()[:8], rust["td3_post_actor_fc1_first8"])
    ),
  }
  for k, v in checks.items():
    limit = 1e-4 if k == "extreme_u_log_prob_abs_err" else 1e-5
    assert v <= limit, f"{k} failed: {v} > {limit}"

  summary = {"torch_version": torch.__version__, **checks}
  (Path(__file__).parent / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
