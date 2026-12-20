#!/usr/bin/env python3
"""PyTorch golden parity verifier for rie-rl v0.2.0 (Double + Dueling + PER DQN).

Verifies bit-tight agreement (<= 1e-5) across:
1. Dueling Q-network forward pass (`V(s) + A(s,a) - mean(A)`)
2. Double DQN detached TD target + IS-weighted Smooth-L1 (Huber, beta=1.0) loss
3. Full backward pass + 1 Adam(lr=1e-3, eps=1e-8) parameter step
4. Polyak soft target update (tau=0.05)
"""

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


class DuelingQNet(nn.Module):
  def __init__(self, obs_dim: int, hidden: int, num_actions: int, phase: float) -> None:
    super().__init__()
    self.fc1 = nn.Linear(obs_dim, hidden)
    self.fc2 = nn.Linear(hidden, hidden)
    self.val_head = nn.Linear(hidden, 1)
    self.adv_head = nn.Linear(hidden, num_actions)
    with torch.no_grad():
      self._init_layer(self.fc1, 0.25, phase + 0.1)
      self._init_layer(self.fc2, 0.20, phase + 1.3)
      self._init_layer(self.val_head, 0.15, phase + 2.7)
      self._init_layer(self.adv_head, 0.15, phase + 3.9)

  @staticmethod
  def _init_layer(layer: nn.Linear, scale: float, phase: float) -> None:
    layer.weight.copy_(det_tensor(tuple(layer.weight.shape), scale, 0.137, phase))
    layer.bias.copy_(det_tensor(tuple(layer.bias.shape), scale * 0.25, 0.271, phase + 0.5))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = F.relu(self.fc1(x))
    h = F.relu(self.fc2(h))
    v = self.val_head(h)
    a = self.adv_head(h)
    return v + (a - a.mean(dim=1, keepdim=True))


def checksum_map(model: nn.Module) -> dict[str, float]:
  out: dict[str, float] = {}
  for name, p in model.named_parameters():
    flat = p.detach().cpu().reshape(-1).tolist()
    out[name] = sum(float(v) * float((i % 7) + 1) for i, v in enumerate(flat))
  return out


def main() -> None:
  rust_path = Path(__file__).parent / "metal_metrics.json"
  rust = json.loads(rust_path.read_text())["parity_snapshot"]

  obs_dim, hidden, num_actions, batch_size = 4, 16, 2, 8
  online = DuelingQNet(obs_dim, hidden, num_actions, phase=0.0)
  target = DuelingQNet(obs_dim, hidden, num_actions, phase=10.0)
  opt = torch.optim.Adam(online.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)

  obs = det_tensor((batch_size, obs_dim), 0.8, 0.31, 0.2)
  next_obs = det_tensor((batch_size, obs_dim), 0.8, 0.37, 1.1)
  actions = torch.tensor([[i % num_actions] for i in range(batch_size)], dtype=torch.int64)
  rewards = torch.tensor([[0.5 + 0.1 * i] for i in range(batch_size)], dtype=torch.float32)
  terminated = torch.tensor([[1.0 if i == 5 else 0.0] for i in range(batch_size)], dtype=torch.float32)
  is_weights = torch.tensor([[0.65 + 0.05 * i] for i in range(batch_size)], dtype=torch.float32)

  q_pred = online(obs).gather(1, actions)
  with torch.no_grad():
    next_actions = online(next_obs).argmax(dim=1, keepdim=True)
    next_q = target(next_obs).gather(1, next_actions)
    td_target = rewards + (1.0 - terminated) * 0.99 * next_q

  abs_td = (q_pred - td_target).abs()
  huber = F.smooth_l1_loss(q_pred, td_target, reduction="none", beta=1.0)
  loss = (huber * is_weights).mean()

  opt.zero_grad()
  loss.backward()
  opt.step()

  tau = 0.05
  with torch.no_grad():
    for po, pt in zip(online.parameters(), target.parameters()):
      pt.mul_(1.0 - tau).add_(po, alpha=tau)

  loss_err = abs(float(loss.item()) - float(rust["loss"]))
  mean_q_err = abs(float(q_pred.mean().item()) - float(rust["mean_q_pred"]))
  td_err = max(abs(a - b) for a, b in zip(abs_td.reshape(-1).tolist(), rust["abs_td_errors"]))

  py_online_cs = checksum_map(online)
  py_target_cs = checksum_map(target)
  online_cs_err = max(abs(py_online_cs[k] - rust["post_adam_online_checksums"][k]) for k in py_online_cs)
  target_cs_err = max(abs(py_target_cs[k] - rust["post_polyak_target_checksums"][k]) for k in py_target_cs)

  fc1_on_err = max(
    abs(a - b)
    for a, b in zip(online.fc1.weight.detach().reshape(-1).tolist()[:8], rust["post_adam_fc1_weight_first8"])
  )
  fc1_tg_err = max(
    abs(a - b)
    for a, b in zip(target.fc1.weight.detach().reshape(-1).tolist()[:8], rust["post_polyak_fc1_weight_first8"])
  )

  assert loss_err <= 1e-6, f"loss mismatch: {loss_err}"
  assert td_err <= 1e-5, f"abs_td mismatch: {td_err}"
  assert fc1_on_err <= 1e-5, f"post-Adam weight mismatch: {fc1_on_err}"
  assert fc1_tg_err <= 1e-5, f"post-Polyak target mismatch: {fc1_tg_err}"

  summary = {
    "torch_version": torch.__version__,
    "loss_abs_err": loss_err,
    "mean_q_abs_err": mean_q_err,
    "abs_td_max_err": td_err,
    "post_adam_fc1_max_err": fc1_on_err,
    "post_polyak_fc1_max_err": fc1_tg_err,
    "post_adam_checksum_max_err": online_cs_err,
    "post_polyak_checksum_max_err": target_cs_err,
  }
  (Path(__file__).parent / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
