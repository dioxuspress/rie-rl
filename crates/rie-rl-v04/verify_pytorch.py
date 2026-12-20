#!/usr/bin/env python3
"""PyTorch golden parity verifier for rie-rl v0.4.0 (PPO 12 details, discrete + continuous)."""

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


class PpoNet(nn.Module):
  def __init__(self, obs_dim: int, hidden: int, act_out: int) -> None:
    super().__init__()
    self.actor_fc1 = nn.Linear(obs_dim, hidden)
    self.actor_fc2 = nn.Linear(hidden, hidden)
    self.actor_out = nn.Linear(hidden, act_out)
    self.actor_logstd = nn.Parameter(torch.full((act_out,), -0.2, dtype=torch.float32))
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

  b, obs_dim, hidden, num_actions, clip_eps = 8, 4, 16, 2, 0.2
  net = PpoNet(obs_dim, hidden, num_actions)
  opt = torch.optim.Adam(net.parameters(), lr=2.5e-4, betas=(0.9, 0.999), eps=1e-5)

  obs = det_tensor((b, obs_dim), 0.9, 0.27, 0.3)
  actions = torch.tensor([i % 2 for i in range(b)], dtype=torch.int64)
  old_lp = torch.tensor([-0.75, -0.55, -0.95, -0.45, -0.82, -0.60, -0.50, -0.88], dtype=torch.float32)
  old_val = torch.tensor([0.10, -0.20, 0.35, 0.05, -0.15, 0.22, -0.08, 0.18], dtype=torch.float32)
  raw_adv = torch.tensor([1.2, -0.8, 0.5, -1.4, 0.9, -0.3, 0.4, -0.5], dtype=torch.float32)
  adv = (raw_adv - raw_adv.mean()) / torch.sqrt(((raw_adv - raw_adv.mean()) ** 2).mean() + 1e-8)
  ret = torch.tensor([1.5, -0.5, 1.1, -0.9, 0.8, 0.2, 0.6, -0.2], dtype=torch.float32)

  logits, new_val = net(obs)
  new_val = new_val.squeeze(-1)
  dist = torch.distributions.Categorical(logits=logits)
  new_lp = dist.log_prob(actions)
  entropy = dist.entropy().mean()

  log_ratio = new_lp - old_lp
  ratio = log_ratio.exp()
  approx_kl = ((ratio - 1.0) - log_ratio).mean()
  clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())

  surr1 = adv * ratio
  surr2 = adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
  pg_loss = -torch.min(surr1, surr2).mean()

  v_unclipped = (new_val - ret) ** 2
  v_clipped = (old_val + torch.clamp(new_val - old_val, -clip_eps, clip_eps) - ret) ** 2
  v_loss = 0.5 * torch.max(v_unclipped, v_clipped).mean()

  total_loss = pg_loss + 0.5 * v_loss - 0.01 * entropy
  opt.zero_grad()
  total_loss.backward()
  gnorm = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5).item())
  opt.step()

  # Continuous check
  cnet = PpoNet(3, 8, 1)
  cobs = torch.tensor([[0.5, -0.2, 0.8], [-0.4, 0.9, -0.1]], dtype=torch.float32)
  cmean, _ = cnet(cobs)
  cstd = torch.clamp(cnet.actor_logstd, -4.0, 1.5).exp().expand_as(cmean)
  cdist = torch.distributions.Normal(cmean, cstd)
  cact = torch.tensor([[0.3], [-0.7]], dtype=torch.float32)
  clp = cdist.log_prob(cact).sum(-1).tolist()
  cent = cdist.entropy().sum(-1).tolist()

  checks = {
    "policy_loss_err": abs(float(pg_loss.item()) - float(rust["policy_loss"])),
    "value_loss_err": abs(float(v_loss.item()) - float(rust["value_loss"])),
    "entropy_err": abs(float(entropy.item()) - float(rust["entropy_mean"])),
    "total_loss_err": abs(float(total_loss.item()) - float(rust["total_loss"])),
    "approx_kl_err": abs(float(approx_kl.item()) - float(rust["approx_kl"])),
    "clip_fraction_err": abs(clip_frac - float(rust["clip_fraction"])),
    "pre_clip_grad_norm_err": abs(gnorm - float(rust["pre_clip_grad_norm"])),
    "post_adam_actor_fc1_err": max(
      abs(a - b_) for a, b_ in zip(net.actor_fc1.weight.detach().reshape(-1).tolist()[:8], rust["post_adam_actor_fc1_first8"])
    ),
    "post_adam_critic_out_err": max(
      abs(a - b_) for a, b_ in zip(net.critic_out.weight.detach().reshape(-1).tolist()[:4], rust["post_adam_critic_out_first4"])
    ),
    "cont_log_prob_err": max(abs(a - b_) for a, b_ in zip(clp, rust["cont_log_probs"])),
    "cont_entropy_err": max(abs(a - b_) for a, b_ in zip(cent, rust["cont_entropies"])),
  }
  for k, v in checks.items():
    assert v <= 1e-5, f"{k} failed: {v}"

  summary = {"torch_version": torch.__version__, **checks}
  (Path(__file__).parent / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
