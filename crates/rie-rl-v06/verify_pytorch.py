#!/usr/bin/env python3
"""PyTorch 2.8.0 golden parity verifier for rie-rl v0.6.0 (AlphaZero ResNet + PUCT MCTS)."""

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
  def __init__(self, channels: int):
    super().__init__()
    self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = F.relu(self.conv1(x))
    h = self.conv2(h)
    return F.relu(h + x)


class PolicyValueNet(nn.Module):
  def __init__(self, planes: int, rows: int, cols: int, action_space: int, channels: int):
    super().__init__()
    self.rows = rows
    self.cols = cols
    self.stem = nn.Conv2d(planes, channels, kernel_size=3, padding=1)
    self.block0 = ResBlock(channels)
    self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
    self.policy_fc = nn.Linear(2 * rows * cols, action_space)
    self.value_conv = nn.Conv2d(channels, 1, kernel_size=1)
    self.value_fc1 = nn.Linear(rows * cols, 64)
    self.value_fc2 = nn.Linear(64, 1)

  def forward(self, x: torch.Tensor):
    b = x.shape[0]
    h = F.relu(self.stem(x))
    h = self.block0(h)
    p = F.relu(self.policy_conv(h)).reshape(b, 2 * self.rows * self.cols)
    logits = self.policy_fc(p)
    v = F.relu(self.value_conv(h)).reshape(b, self.rows * self.cols)
    v = F.relu(self.value_fc1(v))
    val = torch.tanh(self.value_fc2(v))
    return logits, val


def load_linear_from_burn(layer: nn.Linear, burn_w, burn_b):
  # Burn Linear stores [in_features, out_features]; PyTorch stores [out_features, in_features]
  in_f, out_f = layer.in_features, layer.out_features
  w = torch.tensor(burn_w, dtype=torch.float32).reshape(in_f, out_f).t().contiguous()
  b = torch.tensor(burn_b, dtype=torch.float32).reshape(out_f)
  with torch.no_grad():
    layer.weight.copy_(w)
    layer.bias.copy_(b)


def load_conv_from_burn(layer: nn.Conv2d, burn_w, burn_b):
  with torch.no_grad():
    layer.weight.copy_(torch.tensor(burn_w, dtype=torch.float32).reshape(layer.weight.shape))
    layer.bias.copy_(torch.tensor(burn_b, dtype=torch.float32).reshape(layer.bias.shape))


def run_reference_puct_connect4(priors, c_puct: float, simulations: int):
  """Independent Python Connect4 + PUCT MCTS reproducing the exact deterministic probe."""
  rows, cols = 6, 7

  class C4:
    def __init__(self, board=None, heights=None, current=1, moves=0, winner=0):
      self.board = list(board) if board is not None else [0] * 42
      self.heights = list(heights) if heights is not None else [0] * 7
      self.current = current
      self.moves = moves
      self.winner = winner

    def clone(self):
      return C4(self.board, self.heights, self.current, self.moves, self.winner)

    def legal_mask(self):
      if self.winner != 0 or self.moves >= 42:
        return [False] * 7
      return [h < 6 for h in self.heights]

    def apply(self, col):
      r = 5 - self.heights[col]
      p = self.current
      self.board[r * 7 + col] = p
      self.heights[col] += 1
      self.moves += 1
      for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        cnt = 1
        for s in (-1, 1):
          nr, nc = r + dr * s, col + dc * s
          while 0 <= nr < 6 and 0 <= nc < 7 and self.board[nr * 7 + nc] == p:
            cnt += 1
            nr += dr * s
            nc += dc * s
        if cnt >= 4:
          self.winner = p
          break
      self.current = -p

    def terminal(self):
      if self.winner != 0:
        return 1.0 if self.winner == self.current else -1.0
      if self.moves >= 42:
        return 0.0
      return None

    def encode_val(self):
      s = 0.0
      for r in range(6):
        c3 = self.board[r * 7 + 3]
        c2 = self.board[r * 7 + 2]
        if c3 == self.current:
          s += 0.15
        elif c3 == -self.current:
          s -= 0.15
        if c2 == self.current:
          s += 0.08
        elif c2 == -self.current:
          s -= 0.08
      return math.tanh(s)

  root_game = C4()
  for col in [3, 3, 2, 4]:
    root_game.apply(col)

  class Node:
    def __init__(self, action, prior):
      self.action = action
      self.prior = prior
      self.visits = 0
      self.value_sum = 0.0
      self.children = []
      self.expanded = False

  def expand(node, legal):
    legal_acts = [(a, priors[a]) for a, ok in enumerate(legal) if ok]
    s = sum(p for _, p in legal_acts)
    for a, p in legal_acts:
      node.children.append(Node(a, p / s if s > 1e-8 else 1.0 / len(legal_acts)))
    node.expanded = True

  root = Node(-1, 1.0)
  expand(root, root_game.legal_mask())
  root.visits = 1
  root.value_sum = root_game.encode_val()

  for _ in range(simulations):
    g = root_game.clone()
    node = root
    path = [root]
    while node.expanded and node.children and g.terminal() is None:
      total_v = max(1, sum(c.visits for c in node.children))
      sqrt_t = math.sqrt(total_v)
      best_c = None
      best_s = -1e18
      for c in node.children:
        q = (-c.value_sum / c.visits) if c.visits > 0 else 0.0
        u = c_puct * c.prior * sqrt_t / (1.0 + c.visits)
        sc = q + u
        if sc > best_s:
          best_s = sc
          best_c = c
      g.apply(best_c.action)
      node = best_c
      path.append(node)

    term = g.terminal()
    if term is not None:
      val = term
    else:
      expand(node, g.legal_mask())
      val = g.encode_val()

    for n in reversed(path):
      n.visits += 1
      n.value_sum += val
      val = -val

  visits = [0] * 7
  for c in root.children:
    visits[c.action] = c.visits
  return visits, root.value_sum / root.visits


def main():
  code_dir = Path(__file__).resolve().parent
  metrics = json.loads((code_dir / "metal_metrics.json").read_text())
  p = metrics["parity_probe"]

  net = PolicyValueNet(p["planes"], p["rows"], p["cols"], p["action_space"], p["channels"])
  load_conv_from_burn(net.stem, p["stem_w"], p["stem_b"])
  load_conv_from_burn(net.block0.conv1, p["b0_c1_w"], p["b0_c1_b"])
  load_conv_from_burn(net.block0.conv2, p["b0_c2_w"], p["b0_c2_b"])
  load_conv_from_burn(net.policy_conv, p["p_conv_w"], p["p_conv_b"])
  load_linear_from_burn(net.policy_fc, p["p_fc_w"], p["p_fc_b"])
  load_conv_from_burn(net.value_conv, p["v_conv_w"], p["v_conv_b"])
  load_linear_from_burn(net.value_fc1, p["v_fc1_w"], p["v_fc1_b"])
  load_linear_from_burn(net.value_fc2, p["v_fc2_w"], p["v_fc2_b"])

  x = torch.tensor(p["x_flat"], dtype=torch.float32).reshape(
    p["batch"], p["planes"], p["rows"], p["cols"]
  )
  tp = torch.tensor(p["target_policy"], dtype=torch.float32).reshape(p["batch"], p["action_space"])
  tv = torch.tensor(p["target_value"], dtype=torch.float32).reshape(p["batch"], 1)

  logits, values = net(x)
  value_loss = ((values - tv) ** 2).mean()
  log_probs = F.log_softmax(logits, dim=1)
  policy_loss = -(tp * log_probs).sum(dim=1).mean()
  total_loss = value_loss + policy_loss

  opt = torch.optim.Adam(net.parameters(), lr=p["lr"], eps=p["eps"])
  opt.zero_grad()
  total_loss.backward()
  opt.step()

  burn_logits = torch.tensor(p["init_logits"], dtype=torch.float32).reshape_as(logits)
  burn_values = torch.tensor(p["init_values"], dtype=torch.float32).reshape_as(values)
  burn_stem_w = torch.tensor(p["updated_stem_w"], dtype=torch.float32).reshape_as(net.stem.weight)
  burn_p_fc_w = (
    torch.tensor(p["updated_p_fc_w"], dtype=torch.float32)
    .reshape(net.policy_fc.in_features, net.policy_fc.out_features)
    .t()
  )
  burn_v_fc2_w = (
    torch.tensor(p["updated_v_fc2_w"], dtype=torch.float32)
    .reshape(net.value_fc2.in_features, net.value_fc2.out_features)
    .t()
  )

  ref_visits, ref_root_val = run_reference_puct_connect4(
    p["mcts_root_priors"], p["mcts_c_puct"], p["mcts_simulations"]
  )
  visits_max_diff = max(abs(a - b) for a, b in zip(ref_visits, p["mcts_visits"]))

  summary = {
    "torch_version": torch.__version__,
    "forward_logits_max_err": float((logits - burn_logits).abs().max().item()),
    "forward_values_max_err": float((values - burn_values).abs().max().item()),
    "policy_loss_err": float(abs(policy_loss.item() - p["policy_loss"])),
    "value_loss_err": float(abs(value_loss.item() - p["value_loss"])),
    "total_loss_err": float(abs(total_loss.item() - p["total_loss"])),
    "updated_stem_conv_max_err": float((net.stem.weight - burn_stem_w).abs().max().item()),
    "updated_policy_fc_max_err": float((net.policy_fc.weight - burn_p_fc_w).abs().max().item()),
    "updated_value_fc2_max_err": float((net.value_fc2.weight - burn_v_fc2_w).abs().max().item()),
    "mcts_puct_visits_max_diff": int(visits_max_diff),
    "mcts_puct_root_value_err": float(abs(ref_root_val - p["mcts_root_value"])),
    "tol": 1e-5,
  }

  for k, v in summary.items():
    if k in ("torch_version", "tol"):
      continue
    if k == "mcts_puct_visits_max_diff":
      assert v == 0, f"MCTS PUCT visit mismatch: ref={ref_visits}, burn={p['mcts_visits']}"
    else:
      assert v <= 1e-5, f"Parity check failed for {k}: {v} > 1e-5"

  summary["passed"] = True
  (code_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
