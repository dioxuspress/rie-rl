#!/usr/bin/env python3
"""End-to-end verification pipeline for `rie-rl-py2wasm`:

1. Export PyTorch-layout `.safetensors` + `golden_probes.json`
2. Verify Rust native runtime parity against Python/PyTorch (`<= 1e-6`)
3. Benchmark zero-allocation Rust native inference (`ns/step`)
4. Emit standalone `#![no_std]` Rust source and compile to `wasm32-unknown-unknown`
5. Check `.wasm` magic header (`\\0asm`) and binary size budget
6. If Node.js is available, instantiate and execute the compiled `.wasm` binary directly
   against all golden probes (`<= 1e-6` 3-way parity: Python <-> Rust Native <-> Live WASM)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


NODE_WASM_VERIFY_JS = r"""
const fs = require('fs');
const wasmPath = process.argv[1];
const probesPath = process.argv[2];
const maxTol = Number(process.argv[3]);

(async () => {
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const { memory, policy_input_dim, policy_output_dim, policy_input_ptr, policy_output_ptr, policy_infer } = instance.exports;
  const inDim = policy_input_dim();
  const outDim = policy_output_dim();
  const inPtr = policy_input_ptr();
  const outPtr = policy_output_ptr();

  const probeDoc = JSON.parse(fs.readFileSync(probesPath, 'utf8'));
  if (inDim !== probeDoc.obs_dim || outDim !== probeDoc.act_dim) {
    throw new Error(`WASM dim mismatch: (${inDim},${outDim}) vs (${probeDoc.obs_dim},${probeDoc.act_dim})`);
  }

  const inView = new Float32Array(memory.buffer, inPtr, inDim);
  const outView = new Float32Array(memory.buffer, outPtr, outDim);

  let maxDiff = 0.0;
  let actionMatches = 0;
  for (const probe of probeDoc.probes) {
    inView.set(probe.obs);
    const act = policy_infer();
    if (act === probe.action) actionMatches += 1;
    for (let i = 0; i < outDim; i += 1) {
      const diff = Math.abs(outView[i] - probe.logits[i]);
      if (diff > maxDiff) maxDiff = diff;
    }
  }

  // Warmup + quick V8 WASM throughput check
  inView.set(probeDoc.probes[0].obs);
  for (let i = 0; i < 2000; i += 1) policy_infer();
  const benchIters = 200000;
  const t0 = process.hrtime.bigint();
  let sink = 0;
  for (let i = 0; i < benchIters; i += 1) sink ^= policy_infer();
  const dtNs = Number(process.hrtime.bigint() - t0);

  const report = {
    num_probes: probeDoc.probes.length,
    action_matches: actionMatches,
    max_abs_diff: maxDiff,
    tolerance: maxTol,
    passed: maxDiff <= maxTol && actionMatches === probeDoc.probes.length,
    wasm_ns_per_step: Number((dtNs / benchIters).toFixed(2)),
    wasm_inferences_per_sec: Math.round((benchIters * 1e9) / dtNs),
    sink,
  };
  console.log(JSON.stringify(report, null, 2));
  if (!report.passed) process.exit(1);
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""


def _run_json(cmd: list[str]) -> dict:
  proc = subprocess.run(cmd, capture_output=True, text=True)
  if proc.returncode != 0:
    raise RuntimeError(
      f"command failed (exit {proc.returncode}): {' '.join(cmd[:3])}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
  return json.loads(proc.stdout)


def main() -> int:
  parser = argparse.ArgumentParser(description="End-to-end 3-way verification for rie-rl-py2wasm")
  parser.add_argument("--bin", required=True, help="Path to rie-rl-py2wasm binary")
  parser.add_argument("--obs-dim", type=int, default=4)
  parser.add_argument("--hidden-dims", default="32,32")
  parser.add_argument("--act-dim", type=int, default=2)
  parser.add_argument("--activation", choices=["tanh", "relu"], default="tanh")
  parser.add_argument("--num-probes", type=int, default=64)
  parser.add_argument("--max-diff", type=float, default=1e-6)
  parser.add_argument("--max-wasm-bytes", type=int, default=16384)
  parser.add_argument("--bench-iters", type=int, default=500000)
  parser.add_argument("--skip-node", action="store_true")
  args = parser.parse_args()

  exporter = Path(__file__).resolve().parent / "export_pytorch_policy.py"
  with tempfile.TemporaryDirectory(prefix="rie_rl_py2wasm_") as tmp:
    tmp_dir = Path(tmp)
    export_info = _run_json(
      [
        sys.executable,
        str(exporter),
        "--out-dir",
        str(tmp_dir),
        "--obs-dim",
        str(args.obs_dim),
        "--hidden-dims",
        args.hidden_dims,
        "--act-dim",
        str(args.act_dim),
        "--activation",
        args.activation,
        "--with-obs-norm",
        "--num-probes",
        str(args.num_probes),
      ]
    )

    model_path = Path(export_info["model_path"])
    probes_path = Path(export_info["probes_path"])
    generated_rs = tmp_dir / "policy_wasm.rs"
    wasm_out = tmp_dir / "policy.wasm"

    rust_verify = _run_json(
      [
        args.bin,
        "verify",
        "--input",
        str(model_path),
        "--probes",
        str(probes_path),
        "--max-diff",
        str(args.max_diff),
      ]
    )
    rust_bench = _run_json(
      [
        args.bin,
        "bench",
        "--input",
        str(model_path),
        "--iters",
        str(args.bench_iters),
      ]
    )
    emit_info = _run_json(
      [
        args.bin,
        "emit",
        "--input",
        str(model_path),
        "--output",
        str(generated_rs),
      ]
    )

    subprocess.run(
      [
        "rustc",
        "--edition",
        "2024",
        "--crate-type",
        "cdylib",
        "--target",
        "wasm32-unknown-unknown",
        "-C",
        "opt-level=z",
        "-C",
        "lto=fat",
        "-C",
        "panic=abort",
        "-C",
        "strip=symbols",
        "-D",
        "warnings",
        str(generated_rs),
        "-o",
        str(wasm_out),
      ],
      check=True,
    )

    wasm_bytes = wasm_out.read_bytes()
    assert wasm_bytes[:4] == b"\x00asm", f"invalid wasm magic header: {wasm_bytes[:4]!r}"
    assert len(wasm_bytes) <= args.max_wasm_bytes, (
      f"wasm artifact {len(wasm_bytes)} B exceeds budget {args.max_wasm_bytes} B"
    )

    live_wasm: dict | None = None
    node_bin = None if args.skip_node else shutil.which("node")
    if node_bin is not None:
      live_wasm = _run_json(
        [node_bin, "-e", NODE_WASM_VERIFY_JS, str(wasm_out), str(probes_path), str(args.max_diff)]
      )

    summary = {
      "export": export_info,
      "rust_native_verify": rust_verify,
      "rust_native_bench": rust_bench,
      "codegen_emit": emit_info,
      "wasm_artifact": {
        "magic": "\\0asm",
        "size_bytes": len(wasm_bytes),
        "budget_bytes": args.max_wasm_bytes,
      },
      "live_wasm_verify": live_wasm,
    }
    print(json.dumps(summary, indent=2))
  return 0


if __name__ == "__main__":
  sys.exit(main())
