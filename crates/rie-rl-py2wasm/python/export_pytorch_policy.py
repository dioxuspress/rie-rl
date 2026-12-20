#!/usr/bin/env python3
"""Exports a PyTorch-layout MLP RL policy (`.safetensors`) + `golden_probes.json`.

If PyTorch (`torch`) and `safetensors` are installed, runs a genuine `torch.nn.Sequential`
model and saves weights via `safetensors.torch.save_file`.
Otherwise (e.g. minimal CI containers without PyTorch wheels), falls back to a pure-stdlib
writer producing byte-identical PyTorch `[out_features, in_features]` F32 Safetensors files
and reference `math.tanh` / `relu` golden probes.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any


def _write_safetensors_stdlib(
  path: Path,
  tensors: dict[str, tuple[list[int], list[float]]],
  metadata: dict[str, str],
) -> None:
  header: dict[str, Any] = {"__metadata__": metadata}
  body = bytearray()
  offset = 0
  for name, (shape, flat_vals) in tensors.items():
    raw = struct.pack(f"<{len(flat_vals)}f", *flat_vals)
    end = offset + len(raw)
    header[name] = {
      "dtype": "F32",
      "shape": shape,
      "data_offsets": [offset, end],
    }
    body.extend(raw)
    offset = end

  header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    f.write(body)


def _export_with_pytorch(
  out_dir: Path,
  dims: list[int],
  activation: str,
  with_obs_norm: bool,
  obs_clip: float | None,
  num_probes: int,
  seed: int,
) -> dict[str, Any]:
  import torch
  import torch.nn as nn
  from safetensors.torch import save_file

  torch.manual_seed(seed)
  act_cls = nn.Tanh if activation == "tanh" else nn.ReLU
  modules: list[nn.Module] = []
  linear_layers: list[nn.Linear] = []
  for idx in range(len(dims) - 1):
    lin = nn.Linear(dims[idx], dims[idx + 1], dtype=torch.float32)
    linear_layers.append(lin)
    modules.append(lin)
    if idx + 1 < len(dims) - 1:
      modules.append(act_cls())
  model = nn.Sequential(*modules).eval()

  tensors: dict[str, torch.Tensor] = {}
  for idx, lin in enumerate(linear_layers):
    tensors[f"layers.{idx}.weight"] = lin.weight.detach().to(torch.float32).contiguous()
    tensors[f"layers.{idx}.bias"] = lin.bias.detach().to(torch.float32).contiguous()

  obs_mean = None
  obs_std = None
  if with_obs_norm:
    obs_mean = torch.linspace(-0.3, 0.3, dims[0], dtype=torch.float32)
    obs_std = torch.linspace(0.75, 1.5, dims[0], dtype=torch.float32)
    tensors["obs_mean"] = obs_mean
    tensors["obs_std"] = obs_std

  metadata = {"activation": activation, "format": "pt"}
  if with_obs_norm and obs_clip is not None:
    metadata["obs_clip"] = f"{obs_clip}"

  model_path = out_dir / "policy.safetensors"
  save_file(tensors, str(model_path), metadata=metadata)

  probes: list[dict[str, Any]] = []
  with torch.no_grad():
    xs = torch.randn((num_probes, dims[0]), dtype=torch.float32) * 1.5
    for row in xs:
      x_in = row
      if obs_mean is not None and obs_std is not None:
        x_in = (x_in - obs_mean) / obs_std
        if obs_clip is not None:
          x_in = torch.clamp(x_in, -obs_clip, obs_clip)
      logits = model(x_in)
      action = int(torch.argmax(logits).item())
      probes.append(
        {
          "obs": [float(v) for v in row.tolist()],
          "logits": [float(v) for v in logits.tolist()],
          "action": action,
        }
      )

  probe_doc = {
    "backend": f"pytorch-{torch.__version__}",
    "activation": activation,
    "obs_dim": dims[0],
    "act_dim": dims[-1],
    "probes": probes,
  }
  probes_path = out_dir / "golden_probes.json"
  probes_path.write_text(json.dumps(probe_doc, indent=2), encoding="utf-8")
  return {
    "backend": probe_doc["backend"],
    "model_path": str(model_path),
    "probes_path": str(probes_path),
    "dims": dims,
    "num_probes": num_probes,
  }


def _f32(x: float) -> float:
  return struct.unpack("<f", struct.pack("<f", x))[0]


def _export_with_stdlib(
  out_dir: Path,
  dims: list[int],
  activation: str,
  with_obs_norm: bool,
  obs_clip: float | None,
  num_probes: int,
  seed: int,
) -> dict[str, Any]:
  rng = random.Random(seed)
  layers: list[tuple[int, int, list[float], list[float]]] = []
  tensors: dict[str, tuple[list[int], list[float]]] = {}

  for idx in range(len(dims) - 1):
    in_d, out_d = dims[idx], dims[idx + 1]
    bound = 1.0 / math.sqrt(in_d)
    # PyTorch nn.Linear native row-major layout: [out_features, in_features]
    weight = [_f32(rng.uniform(-bound, bound)) for _ in range(out_d * in_d)]
    bias = [_f32(rng.uniform(-bound, bound)) for _ in range(out_d)]
    layers.append((in_d, out_d, weight, bias))
    tensors[f"layers.{idx}.weight"] = ([out_d, in_d], weight)
    tensors[f"layers.{idx}.bias"] = ([out_d], bias)

  obs_mean: list[float] | None = None
  obs_std: list[float] | None = None
  if with_obs_norm:
    n = dims[0]
    obs_mean = [_f32(-0.3 + (0.6 * i / max(1, n - 1))) for i in range(n)]
    obs_std = [_f32(0.75 + (0.75 * i / max(1, n - 1))) for i in range(n)]
    tensors["obs_mean"] = ([n], obs_mean)
    tensors["obs_std"] = ([n], obs_std)

  metadata = {"activation": activation, "format": "pt"}
  if with_obs_norm and obs_clip is not None:
    metadata["obs_clip"] = f"{obs_clip}"

  model_path = out_dir / "policy.safetensors"
  _write_safetensors_stdlib(model_path, tensors, metadata)

  probes: list[dict[str, Any]] = []
  for _ in range(num_probes):
    raw_obs = [_f32(rng.gauss(0.0, 1.5)) for _ in range(dims[0])]
    vec = list(raw_obs)
    if obs_mean is not None and obs_std is not None:
      normed = []
      for x, m, s in zip(vec, obs_mean, obs_std):
        v = (x - m) / s
        if obs_clip is not None:
          v = max(-obs_clip, min(obs_clip, v))
        normed.append(v)
      vec = normed

    for layer_idx, (in_d, out_d, weight, bias) in enumerate(layers):
      is_last = layer_idx == len(layers) - 1
      nxt: list[float] = []
      for o in range(out_d):
        row_off = o * in_d
        acc = bias[o]
        for i in range(in_d):
          acc += weight[row_off + i] * vec[i]
        if not is_last:
          acc = math.tanh(acc) if activation == "tanh" else max(0.0, acc)
        nxt.append(acc)
      vec = nxt

    logits = [_f32(v) for v in vec]
    best_action = max(range(len(logits)), key=lambda i: logits[i])
    probes.append({"obs": raw_obs, "logits": logits, "action": best_action})

  probe_doc = {
    "backend": "python-stdlib-reference",
    "activation": activation,
    "obs_dim": dims[0],
    "act_dim": dims[-1],
    "probes": probes,
  }
  probes_path = out_dir / "golden_probes.json"
  probes_path.write_text(json.dumps(probe_doc, indent=2), encoding="utf-8")
  return {
    "backend": probe_doc["backend"],
    "model_path": str(model_path),
    "probes_path": str(probes_path),
    "dims": dims,
    "num_probes": num_probes,
  }


def main() -> int:
  parser = argparse.ArgumentParser(description="Export PyTorch-layout MLP Safetensors + golden probes")
  parser.add_argument("--out-dir", required=True, help="Output directory for policy.safetensors and golden_probes.json")
  parser.add_argument("--obs-dim", type=int, default=4, help="Input observation dimension")
  parser.add_argument("--hidden-dims", default="32,32", help="Comma-separated hidden layer sizes")
  parser.add_argument("--act-dim", type=int, default=2, help="Output action dimension")
  parser.add_argument("--activation", choices=["tanh", "relu"], default="tanh", help="Hidden activation")
  parser.add_argument("--with-obs-norm", action="store_true", help="Include VecNormalize obs_mean/obs_std tensors")
  parser.add_argument("--obs-clip", type=float, default=10.0, help="Observation normalization clip bound")
  parser.add_argument("--num-probes", type=int, default=32, help="Number of golden probes to export")
  parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
  parser.add_argument("--force-stdlib", action="store_true", help="Force stdlib writer even if torch is installed")
  args = parser.parse_args()

  hidden = [int(x) for x in args.hidden_dims.split(",") if x.strip()]
  dims = [args.obs_dim, *hidden, args.act_dim]
  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  use_torch = False
  if not args.force_stdlib:
    try:
      import torch  # noqa: F401
      import safetensors.torch  # noqa: F401

      use_torch = True
    except ImportError:
      use_torch = False

  if use_torch:
    info = _export_with_pytorch(
      out_dir, dims, args.activation, args.with_obs_norm, args.obs_clip, args.num_probes, args.seed
    )
  else:
    info = _export_with_stdlib(
      out_dir, dims, args.activation, args.with_obs_norm, args.obs_clip, args.num_probes, args.seed
    )

  print(json.dumps(info, indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
