#!/usr/bin/env python3
"""PyTorch 2.8.0 golden parity verifier for rie-rl v1.0.0 (IMPALA V-Trace + CubeCL Fused PPO)."""

import json
from pathlib import Path
import torch


def main():
  code_dir = Path(__file__).resolve().parent
  metrics = json.loads((code_dir / "metal_metrics.json").read_text())
  p = metrics["vtrace_parity_probe"]

  # 1. Exact V-Trace verification in PyTorch
  tlp = torch.tensor(p["target_logp"], dtype=torch.float32)
  blp = torch.tensor(p["behavior_logp"], dtype=torch.float32)
  rews = torch.tensor(p["rewards"], dtype=torch.float32)
  term = torch.tensor(p["terminated"], dtype=torch.bool)
  vals = torch.tensor(p["values"], dtype=torch.float32)
  boot = float(p["bootstrap_value"])
  gamma = float(p["gamma"])
  rho_bar = float(p["rho_bar"])
  c_bar = float(p["c_bar"])

  ratios = torch.exp(torch.clamp(tlp - blp, -20.0, 20.0))
  rhos = torch.clamp(ratios, max=rho_bar)
  cs = torch.clamp(ratios, max=c_bar)

  t_len = len(rews)
  vs = [0.0] * t_len
  adv = [0.0] * t_len
  next_v = boot
  next_vs = boot
  for t in reversed(range(t_len)):
    cont = 0.0 if term[t].item() else 1.0
    delta = rhos[t].item() * (rews[t].item() + gamma * cont * next_v - vals[t].item())
    v_s = vals[t].item() + delta + gamma * cont * cs[t].item() * (next_vs - next_v)
    vs[t] = v_s
    adv[t] = rhos[t].item() * (rews[t].item() + gamma * cont * next_vs - vals[t].item())
    next_v = vals[t].item()
    next_vs = v_s

  vs_err = float((torch.tensor(vs) - torch.tensor(p["vs"])).abs().max().item())
  adv_err = float((torch.tensor(adv) - torch.tensor(p["pg_advantages"])).abs().max().item())

  # 2. Verify CubeCL 0.11 Fused PPO-Clip GPU kernel first 16 outputs against PyTorch
  n_probe = 16
  new_lp = torch.tensor([-1.5 + (i % 97) * 0.01 for i in range(n_probe)], dtype=torch.float32)
  old_lp = torch.tensor([-1.55 + (i % 89) * 0.01 for i in range(n_probe)], dtype=torch.float32)
  a = torch.tensor([1.25 if i % 2 == 0 else -0.85 for i in range(n_probe)], dtype=torch.float32)
  ratio = torch.exp(new_lp - old_lp)
  clipped = torch.clamp(ratio, 0.80, 1.28)
  py_ppo = -torch.minimum(ratio * a, clipped * a)
  gpu_ppo = torch.tensor(p["cubecl_fused_ppo_first16"], dtype=torch.float32)
  cubecl_err = float((py_ppo - gpu_ppo).abs().max().item())

  summary = {
    "torch_version": torch.__version__,
    "vtrace_vs_max_err": vs_err,
    "vtrace_pg_adv_max_err": adv_err,
    "cubecl_fused_ppo_gpu_max_err": cubecl_err,
    "wasm_vs_burn_max_err": float(metrics["checkpoint_and_wasm"]["wasm_parity_max_diff"]),
    "atomic_ckpt_roundtrip_err": float(metrics["checkpoint_and_wasm"]["roundtrip_max_diff"]),
    "tol": 1e-5,
  }
  for k, v in summary.items():
    if k in ("torch_version", "tol"):
      continue
    assert v <= 1e-5, f"v1.0 parity check failed for {k}: {v} > 1e-5"

  summary["passed"] = True
  (code_dir / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
