#!/usr/bin/env python3
"""PyTorch 2.8.0 golden parity verifier for rie-rl v0.7.0 (DreamerV3 RSSM + Two-Hot + Imagination)."""

import json
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
  return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
  return torch.sign(x) * torch.expm1(torch.abs(x))


def twohot_encode(y_raw: torch.Tensor, num_bins: int, bin_min: float, bin_max: float) -> torch.Tensor:
  step = (bin_max - bin_min) / (num_bins - 1)
  y_s = torch.clamp(symlog(y_raw), bin_min, bin_max)
  pos = (y_s - bin_min) / step
  lo = torch.clamp(torch.floor(pos), 0.0, float(num_bins - 2))
  hi = lo + 1.0
  w_hi = torch.clamp(pos - lo, 0.0, 1.0)
  w_lo = 1.0 - w_hi
  grid = torch.arange(num_bins, dtype=torch.float32).unsqueeze(0)
  m_lo = (torch.abs(grid - lo.unsqueeze(1)) < 0.5).float()
  m_hi = (torch.abs(grid - hi.unsqueeze(1)) < 0.5).float()
  return m_lo * w_lo.unsqueeze(1) + m_hi * w_hi.unsqueeze(1)


def twohot_loss(logits: torch.Tensor, y_raw: torch.Tensor, num_bins: int, bmin: float, bmax: float) -> torch.Tensor:
  target = twohot_encode(y_raw, num_bins, bmin, bmax).detach()
  log_p = F.log_softmax(logits, dim=1)
  return -(target * log_p).sum(dim=1).mean()


def twohot_decode(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
  probs = F.softmax(logits, dim=1)
  return symexp((probs * bins.unsqueeze(0)).sum(dim=1))


def bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
  pos = torch.clamp(logits, min=0.0)
  sp = pos + torch.log1p(torch.exp(-torch.abs(logits)))
  return (sp - logits * targets).mean()


def load_linear(layer: nn.Linear, dump: dict):
  w = torch.tensor(dump["w"], dtype=torch.float32).reshape(layer.in_features, layer.out_features).t().contiguous()
  b = torch.tensor(dump["b"], dtype=torch.float32).reshape(layer.out_features)
  with torch.no_grad():
    layer.weight.copy_(w)
    layer.bias.copy_(b)


def load_ln(layer: nn.LayerNorm, dump: dict):
  with torch.no_grad():
    layer.weight.copy_(torch.tensor(dump["gamma"], dtype=torch.float32))
    layer.bias.copy_(torch.tensor(dump["beta"], dtype=torch.float32))


class WorldModelPy(nn.Module):
  def __init__(self, p: dict):
    super().__init__()
    self.d_h = p["d_h"]
    self.num_cats = p["num_cats"]
    self.num_classes = p["num_classes"]
    self.d_z = self.num_cats * self.num_classes
    self.d_feat = self.d_h + self.d_z
    self.unimix = p["unimix"]
    h = p["hidden"]

    self.enc_fc1 = nn.Linear(p["obs_dim"], h)
    self.enc_ln1 = nn.LayerNorm(h)
    self.enc_fc2 = nn.Linear(h, h)
    self.enc_ln2 = nn.LayerNorm(h)
    self.gru_fc = nn.Linear(self.d_h + self.d_z + p["act_dim"], 3 * self.d_h)
    self.gru_ln = nn.LayerNorm(3 * self.d_h)
    self.prior_fc1 = nn.Linear(self.d_h, h)
    self.prior_ln1 = nn.LayerNorm(h)
    self.prior_fc2 = nn.Linear(h, self.d_z)
    self.post_fc1 = nn.Linear(self.d_h + h, h)
    self.post_ln1 = nn.LayerNorm(h)
    self.post_fc2 = nn.Linear(h, self.d_z)
    self.dec_fc1 = nn.Linear(self.d_feat, h)
    self.dec_ln1 = nn.LayerNorm(h)
    self.dec_fc2 = nn.Linear(h, p["obs_dim"])
    self.rew_fc1 = nn.Linear(self.d_feat, h)
    self.rew_ln1 = nn.LayerNorm(h)
    self.rew_fc2 = nn.Linear(h, p["num_bins"])
    self.cont_fc1 = nn.Linear(self.d_feat, h)
    self.cont_ln1 = nn.LayerNorm(h)
    self.cont_fc2 = nn.Linear(h, 1)

    for name in [
      "enc_fc1", "enc_fc2", "gru_fc", "prior_fc1", "prior_fc2",
      "post_fc1", "post_fc2", "dec_fc1", "dec_fc2", "rew_fc1", "rew_fc2", "cont_fc1", "cont_fc2",
    ]:
      load_linear(getattr(self, name), p[name])
    for name in [
      "enc_ln1", "enc_ln2", "gru_ln", "prior_ln1", "post_ln1", "dec_ln1", "rew_ln1", "cont_ln1",
    ]:
      load_ln(getattr(self, name), p[name])

  def encode(self, obs):
    x = F.silu(self.enc_ln1(self.enc_fc1(symlog(obs))))
    return F.silu(self.enc_ln2(self.enc_fc2(x)))

  def det_step(self, h, z_flat, act):
    gates = self.gru_ln(self.gru_fc(torch.cat([h, z_flat, act], dim=1)))
    reset, cand, update = torch.split(gates, self.d_h, dim=1)
    r = torch.sigmoid(reset)
    c = torch.tanh(r * cand)
    u = torch.sigmoid(update - 1.0)
    return u * c + (1.0 - u) * h

  def prior_probs(self, h):
    x = F.silu(self.prior_ln1(self.prior_fc1(h)))
    logits = self.prior_fc2(x).reshape(h.shape[0], self.num_cats, self.num_classes)
    return F.softmax(logits, dim=2) * (1.0 - self.unimix) + self.unimix / self.num_classes

  def post_probs(self, h, enc):
    x = F.silu(self.post_ln1(self.post_fc1(torch.cat([h, enc], dim=1))))
    logits = self.post_fc2(x).reshape(h.shape[0], self.num_cats, self.num_classes)
    return F.softmax(logits, dim=2) * (1.0 - self.unimix) + self.unimix / self.num_classes

  def decode_obs_symlog(self, feat):
    return self.dec_fc2(F.silu(self.dec_ln1(self.dec_fc1(feat))))

  def reward_logits(self, feat):
    return self.rew_fc2(F.silu(self.rew_ln1(self.rew_fc1(feat))))

  def continue_logit(self, feat):
    return self.cont_fc2(F.silu(self.cont_ln1(self.cont_fc1(feat)))).squeeze(-1)


class ActorPy(nn.Module):
  def __init__(self, p: dict, d_feat: int):
    super().__init__()
    h = p["hidden"]
    self.act_dim = p["act_dim"]
    self.fc1 = nn.Linear(d_feat, h)
    self.ln1 = nn.LayerNorm(h)
    self.fc2 = nn.Linear(h, h)
    self.ln2 = nn.LayerNorm(h)
    self.out_head = nn.Linear(h, 2 * self.act_dim)
    load_linear(self.fc1, p["actor_fc1"])
    load_ln(self.ln1, p["actor_ln1"])
    load_linear(self.fc2, p["actor_fc2"])
    load_ln(self.ln2, p["actor_ln2"])
    load_linear(self.out_head, p["actor_out"])

  def sample(self, feat, eps):
    h = F.silu(self.ln1(self.fc1(feat)))
    h = F.silu(self.ln2(self.fc2(h)))
    raw = self.out_head(h)
    mu = raw[:, : self.act_dim]
    std = torch.sigmoid(raw[:, self.act_dim :]) * 0.7 + 0.1
    act = torch.tanh(mu + std * eps) * 2.0
    ent = (torch.log(std) + 0.5 * math.log(2.0 * math.pi * math.e)).sum(dim=1)
    return act, ent


class CriticPy(nn.Module):
  def __init__(self, p: dict, d_feat: int):
    super().__init__()
    h = p["hidden"]
    self.fc1 = nn.Linear(d_feat, h)
    self.ln1 = nn.LayerNorm(h)
    self.fc2 = nn.Linear(h, h)
    self.ln2 = nn.LayerNorm(h)
    self.out_head = nn.Linear(h, p["num_bins"])
    load_linear(self.fc1, p["critic_fc1"])
    load_ln(self.ln1, p["critic_ln1"])
    load_linear(self.fc2, p["critic_fc2"])
    load_ln(self.ln2, p["critic_ln2"])
    load_linear(self.out_head, p["critic_out"])

  def forward(self, feat):
    h = F.silu(self.ln1(self.fc1(feat)))
    h = F.silu(self.ln2(self.fc2(h)))
    return self.out_head(h)


def st_from_indices(probs: torch.Tensor, indices: list[int]) -> torch.Tensor:
  b, c, k = probs.shape
  idx = torch.tensor(indices, dtype=torch.long).reshape(b, c)
  hard = F.one_hot(idx, num_classes=k).float()
  return hard + probs - probs.detach()


def main():
  code_dir = Path(__file__).resolve().parent
  metrics = json.loads((code_dir / "metal_metrics.json").read_text())
  p = metrics["parity_probe"]

  wm = WorldModelPy(p)
  actor = ActorPy(p, wm.d_feat)
  critic = CriticPy(p, wm.d_feat)

  b, t_len, h_len = p["batch"], p["seq_len"], p["horizon"]
  obs_t_all = torch.tensor(p["obs"], dtype=torch.float32).reshape(b, t_len, p["obs_dim"])
  act_t_all = torch.tensor(p["prev_actions"], dtype=torch.float32).reshape(b, t_len, p["act_dim"])
  rew_t_all = torch.tensor(p["rewards"], dtype=torch.float32).reshape(b, t_len)
  cont_t_all = torch.tensor(p["conts"], dtype=torch.float32).reshape(b, t_len)
  first_all = torch.tensor(p["is_first"], dtype=torch.bool).reshape(b, t_len)

  # Phase 1: World Model RSSM Unroll
  h = torch.zeros(b, wm.d_h)
  z_flat = torch.zeros(b, wm.d_z)
  recons, rews, conts, klds, klrs = [], [], [], [], []
  for t in range(t_len):
    keep = (~first_all[:, t]).float().unsqueeze(1)
    h = h * keep
    z_flat = z_flat * keep
    act = act_t_all[:, t, :] * keep
    obs = obs_t_all[:, t, :]
    h = wm.det_step(h, z_flat, act)
    prior_p = wm.prior_probs(h)
    post_p = wm.post_probs(h, wm.encode(obs))
    s = t * b * wm.num_cats
    z_st = st_from_indices(post_p, p["post_indices"][s : s + b * wm.num_cats])
    z_flat = z_st.reshape(b, wm.d_z)

    feat = torch.cat([h, z_flat], dim=1)
    recons.append(((wm.decode_obs_symlog(feat) - symlog(obs)) ** 2).sum(dim=1).mean())
    rews.append(twohot_loss(wm.reward_logits(feat), rew_t_all[:, t], p["num_bins"], p["bin_min"], p["bin_max"]))
    conts.append(bce_with_logits(wm.continue_logit(feat), cont_t_all[:, t]))
    kl_d = (post_p.detach() * (torch.log(post_p.detach() + 1e-8) - torch.log(prior_p + 1e-8))).sum(dim=(1, 2))
    kl_r = (post_p * (torch.log(post_p + 1e-8) - torch.log(prior_p.detach() + 1e-8))).sum(dim=(1, 2))
    klds.append(torch.clamp(kl_d, min=p["free_nats"]).mean())
    klrs.append(torch.clamp(kl_r, min=p["free_nats"]).mean())
    last_h, last_z = h.detach(), z_flat.detach()

  recon_loss = sum(recons) / t_len
  reward_loss = sum(rews) / t_len
  cont_loss = sum(conts) / t_len
  kl_dyn = sum(klds) / t_len
  kl_rep = sum(klrs) / t_len
  wm_total = recon_loss + reward_loss + cont_loss + p["beta_dyn"] * kl_dyn + p["beta_rep"] * kl_rep

  wm_opt = torch.optim.Adam(wm.parameters(), lr=p["lr"], eps=1e-8)
  wm_opt.zero_grad()
  wm_total.backward()
  wm_opt.step()

  # Phase 2: Frozen-WM Imagination
  for param in wm.parameters():
    param.requires_grad_(False)
  for param in critic.parameters():
    param.requires_grad_(False)

  bins = torch.linspace(p["bin_min"], p["bin_max"], p["num_bins"])
  ih, iz = last_h, last_z
  feats, ents, irews, iconts = [], [], [], []
  for k in range(h_len):
    f = torch.cat([ih, iz], dim=1)
    feats.append(f)
    es = k * b * p["act_dim"]
    eps_t = torch.tensor(p["imag_actor_eps"][es : es + b * p["act_dim"]], dtype=torch.float32).reshape(b, p["act_dim"])
    act, ent = actor.sample(f, eps_t)
    ents.append(ent)
    ih = wm.det_step(ih, iz, act)
    pp = wm.prior_probs(ih)
    idx_s = k * b * wm.num_cats
    z_st = st_from_indices(pp, p["imag_prior_indices"][idx_s : idx_s + b * wm.num_cats])
    iz = z_st.reshape(b, wm.d_z)
    nf = torch.cat([ih, iz], dim=1)
    irews.append(twohot_decode(wm.reward_logits(nf), bins))
    iconts.append(torch.sigmoid(wm.continue_logit(nf)))
  feats.append(torch.cat([ih, iz], dim=1))

  fvals = [twohot_decode(critic(f), bins) for f in feats]
  lrets = [None] * h_len
  nxt = fvals[h_len]
  for k in reversed(range(h_len)):
    blend = (1.0 - p["lambda"]) * fvals[k + 1] + p["lambda"] * nxt
    lrets[k] = irews[k] + p["gamma"] * iconts[k] * blend
    nxt = lrets[k]

  weights = []
  w = torch.ones(b)
  for c in iconts:
    weights.append(w.detach())
    w = w * c.detach() * p["gamma"]

  actor_loss = sum((weights[k] * (-lrets[k] - p["entropy_coef"] * ents[k])).mean() for k in range(h_len)) / h_len
  a_opt = torch.optim.Adam(actor.parameters(), lr=p["lr"], eps=1e-8)
  a_opt.zero_grad()
  actor_loss.backward()
  a_opt.step()

  for param in critic.parameters():
    param.requires_grad_(True)
  critic_loss = (
    sum(twohot_loss(critic(feats[k].detach()), lrets[k].detach(), p["num_bins"], p["bin_min"], p["bin_max"]) for k in range(h_len))
    / h_len
  )
  c_opt = torch.optim.Adam(critic.parameters(), lr=p["lr"], eps=1e-8)
  c_opt.zero_grad()
  critic_loss.backward()
  c_opt.step()

  def burn_lin_w(vals, layer: nn.Linear):
    return torch.tensor(vals, dtype=torch.float32).reshape(layer.in_features, layer.out_features).t()

  summary = {
    "torch_version": torch.__version__,
    "recon_loss_err": float(abs(recon_loss.item() - p["recon_loss"])),
    "reward_twohot_loss_err": float(abs(reward_loss.item() - p["reward_loss"])),
    "cont_bce_loss_err": float(abs(cont_loss.item() - p["cont_loss"])),
    "kl_dyn_freebits_err": float(abs(kl_dyn.item() - p["kl_dyn"])),
    "kl_rep_freebits_err": float(abs(kl_rep.item() - p["kl_rep"])),
    "wm_total_loss_err": float(abs(wm_total.item() - p["wm_total_loss"])),
    "updated_gru_fc_w_max_err": float((wm.gru_fc.weight - burn_lin_w(p["updated_gru_fc_w"], wm.gru_fc)).abs().max().item()),
    "imag_lambda_returns_t0_max_err": float((lrets[0] - torch.tensor(p["imag_lambda_returns_t0"])).abs().max().item()),
    "actor_loss_err": float(abs(actor_loss.item() - p["actor_loss"])),
    "critic_twohot_loss_err": float(abs(critic_loss.item() - p["critic_loss"])),
    "updated_actor_fc1_w_max_err": float((actor.fc1.weight - burn_lin_w(p["updated_actor_fc1_w"], actor.fc1)).abs().max().item()),
    "updated_critic_out_w_max_err": float((critic.out_head.weight - burn_lin_w(p["updated_critic_out_w"], critic.out_head)).abs().max().item()),
    "tol": 1e-5,
  }
  for k, v in summary.items():
    if k in ("torch_version", "tol"):
      continue
    assert v <= 1e-5, f"DreamerV3 parity check failed for {k}: {v} > 1e-5"

  summary["passed"] = True
  (code_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
