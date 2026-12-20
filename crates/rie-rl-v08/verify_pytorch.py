#!/usr/bin/env python3
"""PyTorch 2.8.0 golden parity verifier for rie-rl v0.8.0 (Causal LM + GRPO / Dr.GRPO / DAPO)."""

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_lin(layer: nn.Linear, dump: dict):
  w = torch.tensor(dump["w"], dtype=torch.float32).reshape(layer.in_features, layer.out_features).t().contiguous()
  b = torch.tensor(dump["b"], dtype=torch.float32).reshape(layer.out_features)
  with torch.no_grad():
    layer.weight.copy_(w)
    layer.bias.copy_(b)


def load_ln(layer: nn.LayerNorm, dump: dict):
  with torch.no_grad():
    layer.weight.copy_(torch.tensor(dump["gamma"], dtype=torch.float32))
    layer.bias.copy_(torch.tensor(dump["beta"], dtype=torch.float32))


class CausalLM(nn.Module):
  def __init__(self, p: dict):
    super().__init__()
    v, d, nh, dff = p["vocab_size"], p["d_model"], p["n_heads"], p["d_ff"]
    self.nh = nh
    self.dh = d // nh
    self.tok_emb = nn.Embedding(v, d)
    self.pos_emb = nn.Embedding(len(p["pos_emb_w"]) // d, d)
    self.ln1 = nn.LayerNorm(d)
    self.q_proj = nn.Linear(d, d)
    self.k_proj = nn.Linear(d, d)
    self.v_proj = nn.Linear(d, d)
    self.o_proj = nn.Linear(d, d)
    self.ln2 = nn.LayerNorm(d)
    self.fc1 = nn.Linear(d, dff)
    self.fc2 = nn.Linear(dff, d)
    self.ln_f = nn.LayerNorm(d)
    self.lm_head = nn.Linear(d, v)

    with torch.no_grad():
      self.tok_emb.weight.copy_(torch.tensor(p["tok_emb_w"], dtype=torch.float32).reshape(v, d))
      self.pos_emb.weight.copy_(torch.tensor(p["pos_emb_w"], dtype=torch.float32).reshape(-1, d))
    load_ln(self.ln1, p["ln1"])
    load_lin(self.q_proj, p["q_proj"])
    load_lin(self.k_proj, p["k_proj"])
    load_lin(self.v_proj, p["v_proj"])
    load_lin(self.o_proj, p["o_proj"])
    load_ln(self.ln2, p["ln2"])
    load_lin(self.fc1, p["fc1"])
    load_lin(self.fc2, p["fc2"])
    load_ln(self.ln_f, p["ln_f"])
    load_lin(self.lm_head, p["lm_head"])

  def forward(self, ids: torch.Tensor) -> torch.Tensor:
    b, t = ids.shape
    d = self.nh * self.dh
    pos = torch.arange(t, dtype=torch.long).unsqueeze(0).expand(b, t)
    x = self.tok_emb(ids) + self.pos_emb(pos)
    h = self.ln1(x)
    q = self.q_proj(h).reshape(b, t, self.nh, self.dh).transpose(1, 2)
    k = self.k_proj(h).reshape(b, t, self.nh, self.dh).transpose(1, 2)
    v = self.v_proj(h).reshape(b, t, self.nh, self.dh).transpose(1, 2)
    scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.dh)
    mask = torch.triu(torch.full((t, t), -1e9), diagonal=1)
    scores = scores + mask.unsqueeze(0).unsqueeze(0)
    out = torch.matmul(F.softmax(scores, dim=-1), v).transpose(1, 2).reshape(b, t, d)
    x = x + self.o_proj(out)
    x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
    return self.lm_head(self.ln_f(x))


def rlvr_loss(new_lp, old_lp, ref_lp, adv, mask, variant: str, beta_kl: float, const_max_len: float):
  eps_lo, eps_hi = (0.20, 0.28) if variant == "dapo" else (0.20, 0.20)
  ratio = torch.exp(torch.clamp(new_lp - old_lp, -20.0, 20.0))
  clipped = torch.clamp(ratio, 1.0 - eps_lo, 1.0 + eps_hi)
  surr = torch.minimum(ratio * adv.unsqueeze(1), clipped * adv.unsqueeze(1))
  delta = torch.clamp(ref_lp - new_lp, -20.0, 20.0)
  k3 = torch.exp(delta) - delta - 1.0
  obj = (-surr + beta_kl * k3) * mask
  tok_cnt = torch.clamp(mask.sum(), min=1.0)
  kl_mean = (k3 * mask).sum() / tok_cnt
  if variant == "grpo":
    seq_lens = torch.clamp(mask.sum(dim=1), min=1.0)
    return (obj.sum(dim=1) / seq_lens).mean(), kl_mean
  if variant == "dr_grpo":
    return obj.sum() / (new_lp.shape[0] * const_max_len), kl_mean
  return obj.sum() / tok_cnt, kl_mean


def main():
  code_dir = Path(__file__).resolve().parent
  metrics = json.loads((code_dir / "metal_metrics.json").read_text())
  p = metrics["parity_probe"]

  model = CausalLM(p)
  b, t = p["batch"], p["seq_len"]
  ids = torch.tensor(p["token_ids"], dtype=torch.long).reshape(b, t)
  logits = model(ids)[:, :-1, :]
  log_probs = F.log_softmax(logits, dim=-1)
  new_lp = log_probs.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

  old_lp = torch.tensor(p["old_lp"], dtype=torch.float32).reshape(b, t - 1)
  ref_lp = torch.tensor(p["ref_lp"], dtype=torch.float32).reshape(b, t - 1)
  mask = torch.tensor(p["comp_mask"], dtype=torch.float32).reshape(b, t - 1)

  rews = torch.tensor(p["group_rewards"], dtype=torch.float32)
  mean_r = rews.mean()
  std_r = torch.sqrt(((rews - mean_r) ** 2).mean())
  adv_grpo = (rews - mean_r) / (std_r + 1e-6)
  adv_dr = rews - mean_r

  grpo_l, kl_mean = rlvr_loss(new_lp, old_lp, ref_lp, adv_grpo, mask, "grpo", p["beta_kl"], p["const_max_len"])
  dr_l, _ = rlvr_loss(new_lp, old_lp, ref_lp, adv_dr, mask, "dr_grpo", p["beta_kl"], p["const_max_len"])
  dapo_l, _ = rlvr_loss(new_lp, old_lp, ref_lp, adv_grpo, mask, "dapo", p["beta_kl"], p["const_max_len"])

  opt = torch.optim.Adam(model.parameters(), lr=p["lr"], eps=1e-8)
  opt.zero_grad()
  dapo_l.backward()
  opt.step()

  def burn_w(vals, layer: nn.Linear):
    return torch.tensor(vals, dtype=torch.float32).reshape(layer.in_features, layer.out_features).t()

  burn_tlp = torch.tensor(p["token_log_probs"], dtype=torch.float32).reshape(b, t - 1)
  summary = {
    "torch_version": torch.__version__,
    "token_log_probs_max_err": float((new_lp - burn_tlp).abs().max().item()),
    "schulman_k3_kl_err": float(abs(kl_mean.item() - p["k3_kl_mean"])),
    "grpo_loss_err": float(abs(grpo_l.item() - p["grpo_loss"])),
    "dr_grpo_loss_err": float(abs(dr_l.item() - p["dr_grpo_loss"])),
    "dapo_loss_err": float(abs(dapo_l.item() - p["dapo_loss"])),
    "updated_lm_head_w_max_err": float((model.lm_head.weight - burn_w(p["updated_lm_head_w"], model.lm_head)).abs().max().item()),
    "updated_q_proj_w_max_err": float((model.q_proj.weight - burn_w(p["updated_q_proj_w"], model.q_proj)).abs().max().item()),
    "tol": 1e-5,
  }
  for k, v in summary.items():
    if k in ("torch_version", "tol"):
      continue
    assert v <= 1e-5, f"GRPO/DAPO parity failed for {k}: {v} > 1e-5"

  summary["passed"] = True
  (code_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
