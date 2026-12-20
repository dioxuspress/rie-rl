#!/usr/bin/env python3
"""PyTorch golden parity verifier for rie-rl v0.3.0 (Distributions, GAE, A2C, Global Grad Clip)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn


def det_tensor(shape: tuple[int, ...], scale: float, freq: float, phase: float) -> torch.Tensor:
  n = 1
  for d in shape:
    n *= d
  vals = [float(scale * math.sin(phase + (k + 1) * freq)) for k in range(n)]
  return torch.tensor(vals, dtype=torch.float32).reshape(shape)


class ActorCriticNet(nn.Module):
  def __init__(self, obs_dim: int, hidden: int, num_actions: int) -> None:
    super().__init__()
    self.actor_fc1 = nn.Linear(obs_dim, hidden)
    self.actor_fc2 = nn.Linear(hidden, hidden)
    self.actor_out = nn.Linear(hidden, num_actions)
    self.critic_fc1 = nn.Linear(obs_dim, hidden)
    self.critic_fc2 = nn.Linear(hidden, hidden)
    self.critic_out = nn.Linear(hidden, 1)
    with torch.no_grad():
      self._init(self.actor_fc1, 0.25, 0.1)
      self._init(self.actor_fc2, 0.20, 1.1)
      self._init(self.actor_out, 0.15, 2.1)
      self._init(self.critic_fc1, 0.25, 3.1)
      self._init(self.critic_fc2, 0.20, 4.1)
      self._init(self.critic_out, 0.15, 5.1)

  @staticmethod
  def _init(layer: nn.Linear, scale: float, phase: float) -> None:
    layer.weight.copy_(det_tensor(tuple(layer.weight.shape), scale, 0.137, phase))
    layer.bias.copy_(det_tensor(tuple(layer.bias.shape), scale * 0.25, 0.271, phase + 0.5))

  def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.tanh(self.actor_fc2(torch.tanh(self.actor_fc1(x))))
    c = torch.tanh(self.critic_fc2(torch.tanh(self.critic_fc1(x))))
    return self.actor_out(a), self.critic_out(c)


def main() -> None:
  rust = json.loads((Path(__file__).parent / "metal_metrics.json").read_text())["parity_snapshot"]

  # 1. Categorical
  cat_logits = torch.tensor([[1.2, -0.5, 0.3], [-2.0, 4.0, 0.1], [0.0, 0.0, 0.0]], dtype=torch.float32)
  cat_acts = torch.tensor([0, 1, 2], dtype=torch.int64)
  cat = torch.distributions.Categorical(logits=cat_logits)
  cat_lp_err = max(abs(a - b) for a, b in zip(cat.log_prob(cat_acts).tolist(), rust["cat_log_probs"]))
  cat_ent_err = max(abs(a - b) for a, b in zip(cat.entropy().tolist(), rust["cat_entropies"]))

  # 2. DiagGaussian
  g_mean = torch.tensor([[0.5, -0.3], [-1.0, 0.8]], dtype=torch.float32)
  g_lstd = torch.tensor([[-0.4, 0.2], [0.0, -1.2]], dtype=torch.float32)
  g_act = torch.tensor([[0.7, -0.1], [-0.5, 0.4]], dtype=torch.float32)
  gauss = torch.distributions.Normal(g_mean, g_lstd.exp())
  g_lp_err = max(abs(a - b) for a, b in zip(gauss.log_prob(g_act).sum(-1).tolist(), rust["gauss_log_probs"]))
  g_ent_err = max(abs(a - b) for a, b in zip(gauss.entropy().sum(-1).tolist(), rust["gauss_entropies"]))

  # 3. GAE with truncation + termination
  rewards = [1.0, 1.0, 1.0, 0.5, 0.0, 1.0]
  values = [5.0, 4.8, 4.9, 2.0, 1.2, 3.0]
  terminated = [False, False, False, False, True, False]
  truncated = [False, False, True, False, False, False]
  final_vals = [0.0, 0.0, 6.5, 0.0, 0.0, 0.0]
  gae_adv = [0.0] * 6
  gae_ret = [0.0] * 6
  gae = 0.0
  for t in reversed(range(6)):
    bv = 0.0 if terminated[t] else (final_vals[t] if truncated[t] else (values[t + 1] if t + 1 < 6 else 3.2))
    delta = rewards[t] + 0.99 * bv - values[t]
    mask = 0.0 if (terminated[t] or truncated[t]) else 1.0
    gae = delta + 0.99 * 0.95 * mask * gae
    gae_adv[t] = gae
    gae_ret[t] = gae + values[t]
  gae_err = max(abs(a - b) for a, b in zip(gae_adv, rust["gae_advantages"]))

  # 4. Full A2C step + PyTorch clip_grad_norm_(0.5) + Adam(1e-3, eps=1e-8)
  net = ActorCriticNet(4, 16, 2)
  opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
  obs = det_tensor((6, 4), 0.9, 0.29, 0.4)
  actions = torch.tensor([i % 2 for i in range(6)], dtype=torch.int64)
  adv_t = torch.tensor(gae_adv, dtype=torch.float32)
  ret_t = torch.tensor(gae_ret, dtype=torch.float32).unsqueeze(-1)

  logits, vals = net(obs)
  dist = torch.distributions.Categorical(logits=logits)
  policy_loss = -(dist.log_prob(actions) * adv_t).mean()
  value_loss = 0.5 * ((vals - ret_t) ** 2).mean()
  entropy = dist.entropy().mean()
  total_loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

  opt.zero_grad()
  total_loss.backward()
  pre_clip = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5).item())
  opt.step()

  loss_err = abs(float(total_loss.item()) - float(rust["total_loss"]))
  gnorm_err = abs(pre_clip - float(rust["pre_clip_global_grad_norm"]))
  actor_err = max(
    abs(a - b)
    for a, b in zip(net.actor_fc1.weight.detach().reshape(-1).tolist()[:8], rust["post_adam_actor_fc1_first8"])
  )
  critic_err = max(
    abs(a - b)
    for a, b in zip(net.critic_out.weight.detach().reshape(-1).tolist()[:4], rust["post_adam_critic_out_first4"])
  )

  for name, val, limit in [
    ("cat_lp", cat_lp_err, 1e-6),
    ("cat_ent", cat_ent_err, 1e-6),
    ("gauss_lp", g_lp_err, 1e-6),
    ("gauss_ent", g_ent_err, 1e-6),
    ("gae", gae_err, 1e-5),
    ("loss", loss_err, 1e-5),
    ("gnorm", gnorm_err, 1e-5),
    ("actor_w", actor_err, 1e-5),
    ("critic_w", critic_err, 1e-5),
  ]:
    assert val <= limit, f"{name} mismatch: {val} > {limit}"

  summary = {
    "torch_version": torch.__version__,
    "cat_log_prob_max_err": cat_lp_err,
    "cat_entropy_max_err": cat_ent_err,
    "gauss_log_prob_max_err": g_lp_err,
    "gauss_entropy_max_err": g_ent_err,
    "gae_max_err": gae_err,
    "a2c_total_loss_err": loss_err,
    "pre_clip_global_grad_norm_err": gnorm_err,
    "post_adam_actor_fc1_max_err": actor_err,
    "post_adam_critic_out_max_err": critic_err,
  }
  (Path(__file__).parent / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
