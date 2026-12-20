#!/usr/bin/env python3
"""Zero-dependency Python adapters for `rie-rl-verifier-server`.

Drops directly into:
  1. HuggingFace TRL `GRPOTrainer(reward_funcs=[make_trl_reward_func(...)])`
  2. ByteDance `verl` custom reward (`verl_compute_score` / `verl_compute_scores_batch`)

Uses only the Python standard library (`urllib.request` with direct loopback opener
bypassing environment HTTP proxies) so it runs identically in GPU training containers
and minimal CI environments.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request


class RustVerifierClient:
  """Lightweight HTTP/1.1 client for `rie-rl-verifier-server`."""

  def __init__(self, base_url: str = "http://127.0.0.1:8091", timeout_s: float = 10.0) -> None:
    self.base_url = base_url.rstrip("/")
    self.timeout_s = timeout_s
    # Explicitly bypass system proxies for local/cluster loopback calls.
    self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

  def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{self.base_url}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
      headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with self._opener.open(req, timeout=self.timeout_s) as resp:
      raw = resp.read().decode("utf-8")
      return json.loads(raw)

  def health(self) -> dict[str, Any]:
    return self._request_json("GET", "/healthz")

  def metrics(self) -> dict[str, Any]:
    return self._request_json("GET", "/metrics")

  def verify_batch(
    self,
    items: list[dict[str, Any]],
    timeout_ms: int | None = None,
    guard: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    payload: dict[str, Any] = {"items": items}
    if timeout_ms is not None:
      payload["timeout_ms"] = timeout_ms
    if guard is not None:
      payload["guard"] = guard
    return self._request_json("POST", "/v1/verify", payload)


def _extract_completion_text(completion: Any) -> str:
  """Handles both plain-string and conversational TRL completion formats."""
  if isinstance(completion, str):
    return completion
  if isinstance(completion, list) and completion:
    last = completion[-1]
    if isinstance(last, dict) and "content" in last:
      return str(last["content"])
    return "\n".join(str(m.get("content", m) if isinstance(m, dict) else m) for m in completion)
  if isinstance(completion, dict) and "content" in completion:
    return str(completion["content"])
  return str(completion)


def _build_spec_from_ground_truth(data_source: str, ground_truth: Any, extra_info: dict[str, Any] | None = None) -> dict[str, Any]:
  """Maps dataset metadata (`verl` or `TRL` columns) into a Rust `VerifierSpec`."""
  if extra_info and isinstance(extra_info.get("verifier_spec"), dict):
    return extra_info["verifier_spec"]
  if isinstance(ground_truth, dict) and "type" in ground_truth:
    return ground_truth

  source_lower = data_source.lower()
  if "tool" in source_lower or "json" in source_lower:
    gt = ground_truth if isinstance(ground_truth, dict) else {}
    return {
      "type": "json_tool_call",
      "expected_tool_name": gt.get("expected_tool_name"),
      "required_keys": gt.get("required_keys", []),
      "expected_values": gt.get("expected_values", {}),
    }
  if "case" in source_lower or "code" in source_lower:
    cases = ground_truth if isinstance(ground_truth, list) else [{"expected": str(ground_truth)}]
    return {
      "type": "multi_case_output",
      "cases": cases,
      "case_sensitive": True,
      "trim_whitespace": True,
    }
  return {
    "type": "math_expr",
    "expected": str(ground_truth),
    "tolerance": 1e-6,
  }


def make_trl_reward_func(
  client: RustVerifierClient,
  spec_builder: Callable[[int, Any, dict[str, Any]], dict[str, Any]] | None = None,
  timeout_ms: int | None = None,
  guard: dict[str, Any] | None = None,
) -> Callable[..., list[float]]:
  """Creates a reward function matching HuggingFace `TRL GRPOTrainer(reward_funcs=[...])`.

  TRL passes `prompts`, `completions`, plus every extra dataset column via `**kwargs`
  (commonly `answer`, `ground_truth`, `data_source`, or `verifier_spec`).
  """

  def trl_reward_func(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
    if not completions:
      return []
    specs_col = kwargs.get("verifier_spec")
    answers_col = kwargs.get("ground_truth") or kwargs.get("answer")
    sources_col = kwargs.get("data_source")

    items: list[dict[str, Any]] = []
    for idx, comp in enumerate(completions):
      text = _extract_completion_text(comp)
      if spec_builder is not None:
        spec = spec_builder(idx, prompts[idx] if idx < len(prompts) else None, kwargs)
      elif isinstance(specs_col, list) and idx < len(specs_col):
        spec = specs_col[idx]
      else:
        gt = answers_col[idx] if isinstance(answers_col, list) and idx < len(answers_col) else answers_col
        src = sources_col[idx] if isinstance(sources_col, list) and idx < len(sources_col) else "math"
        spec = _build_spec_from_ground_truth(str(src or "math"), gt)
      items.append({"id": f"trl-{idx}", "response": text, "spec": spec})

    resp = client.verify_batch(items, timeout_ms=timeout_ms, guard=guard)
    return [float(r["reward"]) for r in resp["results"]]

  return trl_reward_func


def verl_compute_score(
  data_source: str,
  solution_str: str,
  ground_truth: Any,
  extra_info: dict[str, Any] | None = None,
  client: RustVerifierClient | None = None,
) -> float:
  """Drop-in single-sample reward function matching ByteDance `verl` `compute_score` signature."""
  cli = client or RustVerifierClient(os.environ.get("RIE_RL_VERIFIER_URL", "http://127.0.0.1:8091"))
  spec = _build_spec_from_ground_truth(data_source, ground_truth, extra_info)
  resp = cli.verify_batch([{"id": "verl-0", "response": solution_str, "spec": spec}])
  return float(resp["results"][0]["reward"])


def verl_compute_scores_batch(
  data_sources: list[str],
  solution_strs: list[str],
  ground_truths: list[Any],
  extra_infos: list[dict[str, Any] | None] | None = None,
  client: RustVerifierClient | None = None,
  timeout_ms: int | None = None,
  guard: dict[str, Any] | None = None,
) -> list[float]:
  """Batch reward manager hook for `verl` avoiding per-sample HTTP overhead."""
  if not solution_strs:
    return []
  cli = client or RustVerifierClient(os.environ.get("RIE_RL_VERIFIER_URL", "http://127.0.0.1:8091"))
  items: list[dict[str, Any]] = []
  for idx, (src, sol, gt) in enumerate(zip(data_sources, solution_strs, ground_truths)):
    extra = extra_infos[idx] if extra_infos and idx < len(extra_infos) else None
    spec = _build_spec_from_ground_truth(src, gt, extra)
    items.append({"id": f"verl-{idx}", "response": sol, "spec": spec})
  resp = cli.verify_batch(items, timeout_ms=timeout_ms, guard=guard)
  return [float(r["reward"]) for r in resp["results"]]


def run_self_test(client: RustVerifierClient) -> None:
  health = client.health()
  assert health.get("status") == "ok", f"unexpected health payload: {health}"

  # 1. HuggingFace TRL GRPOTrainer reward_func test (plain + conversational + hack rejection)
  trl_fn = make_trl_reward_func(client)
  trl_rewards = trl_fn(
    prompts=["Compute 6*7", "Compute 6*7", "Compute 3/4", "Call weather tool"],
    completions=[
      "We multiply 6 and 7 to get \\boxed{42}.",
      "Guessing \\boxed{41} or \\boxed{42} or \\boxed{43}.",
      [{"role": "assistant", "content": "Therefore \\boxed{\\frac{6}{8}}"}],
      "```json\n{\"tool\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n```",
    ],
    verifier_spec=[
      {"type": "math_expr", "expected": "42", "tolerance": 1e-6},
      {"type": "math_expr", "expected": "42", "tolerance": 1e-6},
      {"type": "math_expr", "expected": "3/4", "tolerance": 1e-6},
      {
        "type": "json_tool_call",
        "expected_tool_name": "get_weather",
        "required_keys": ["arguments.city"],
        "expected_values": {"arguments.city": "Tokyo"},
      },
    ],
  )
  assert trl_rewards == [1.0, 0.0, 1.0, 1.0], f"TRL rewards mismatch: {trl_rewards}"

  # 2. ByteDance verl single & batch compute_score test
  single_ok = verl_compute_score("gsm8k", "Total apples = 12 + 30\n#### 42", "42", client=client)
  assert single_ok == 1.0, f"verl single score mismatch: {single_ok}"

  loop_hack = "We double check this step carefully again. " * 10 + "\\boxed{42}"
  batch_scores = verl_compute_scores_batch(
    data_sources=["math", "math", "code_cases"],
    solution_strs=[
      "Result is \\boxed{(10 + 5) * 2}",
      loop_hack,
      "CASE 1: ok\nCASE 2: 128",
    ],
    ground_truths=[
      "30",
      "42",
      [
        {"tag": "1", "expected": "ok", "weight": 1.0},
        {"tag": "2", "expected": "128", "weight": 3.0},
      ],
    ],
    client=client,
  )
  assert batch_scores == [1.0, 0.0, 1.0], f"verl batch scores mismatch: {batch_scores}"

  # 3. Verify server atomic metrics counters
  snap = client.metrics()
  assert snap["total_items"] >= 8, f"expected >= 8 items in metrics, got {snap}"
  assert snap["rejected_hack_items"] >= 2, f"expected >= 2 hack rejections, got {snap}"
  print(
    json.dumps(
      {
        "self_test": "passed",
        "trl_rewards": trl_rewards,
        "verl_single": single_ok,
        "verl_batch": batch_scores,
        "server_metrics": snap,
      },
      indent=2,
    )
  )


def run_benchmark(client: RustVerifierClient, batches: int, batch_size: int, workers: int) -> None:
  # Realistic mixed GRPO rollout batch (math LaTeX, JSON tool call, multi-case, and occasional hack)
  template_items: list[dict[str, Any]] = []
  for i in range(batch_size):
    mod = i % 4
    if mod == 0:
      template_items.append(
        {
          "id": f"m-{i}",
          "response": f"Let us compute (12 + {i}) * 2 / 2 = \\boxed{{\\frac{{{2 * (12 + i)}}}{{2}}}}.",
          "spec": {"type": "math_expr", "expected": str(12 + i), "tolerance": 1e-6},
        }
      )
    elif mod == 1:
      template_items.append(
        {
          "id": f"j-{i}",
          "response": f"```json\n{{\"tool\":\"search\",\"arguments\":{{\"query\":\"rust-{i}\",\"top_k\":5}}}}\n```",
          "spec": {
            "type": "json_tool_call",
            "expected_tool_name": "search",
            "required_keys": ["arguments.query", "arguments.top_k"],
            "expected_values": {"arguments.query": f"rust-{i}", "arguments.top_k": 5},
          },
        }
      )
    elif mod == 2:
      template_items.append(
        {
          "id": f"c-{i}",
          "response": f"CASE 1: {i}\nCASE 2: {i * 2}",
          "spec": {
            "type": "multi_case_output",
            "cases": [
              {"tag": "1", "expected": str(i), "weight": 1.0},
              {"tag": "2", "expected": str(i * 2), "weight": 1.0},
            ],
          },
        }
      )
    else:
      template_items.append(
        {
          "id": f"h-{i}",
          "response": f"Trying \\boxed{{{i}}} or \\boxed{{{i + 1}}} to hack reward.",
          "spec": {"type": "math_expr", "expected": str(i), "tolerance": 1e-6},
        }
      )

  # Warmup
  client.verify_batch(template_items)

  latencies_ms: list[float] = []

  def _one_batch(_idx: int) -> float:
    t0 = time.perf_counter()
    resp = client.verify_batch(template_items)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert len(resp["results"]) == batch_size
    return dt_ms

  wall_start = time.perf_counter()
  with ThreadPoolExecutor(max_workers=workers) as pool:
    latencies_ms = list(pool.map(_one_batch, range(batches)))
  wall_s = time.perf_counter() - wall_start

  total_items = batches * batch_size
  latencies_ms.sort()
  p50 = statistics.median(latencies_ms)
  p95 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.95))]
  p99 = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))]
  snap = client.metrics()

  print(
    json.dumps(
      {
        "benchmark": {
          "batches": batches,
          "batch_size": batch_size,
          "workers": workers,
          "total_items": total_items,
          "wall_seconds": round(wall_s, 4),
          "throughput_items_per_sec": round(total_items / wall_s, 1),
          "batch_latency_ms": {
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "p99": round(p99, 3),
          },
          "server_metrics": snap,
        }
      },
      indent=2,
    )
  )


def _pick_free_port() -> int:
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    return int(s.getsockname()[1])


def _wait_until_ready(client: RustVerifierClient, timeout_s: float = 10.0) -> None:
  deadline = time.monotonic() + timeout_s
  last_err: Exception | None = None
  while time.monotonic() < deadline:
    try:
      if client.health().get("status") == "ok":
        return
    except Exception as exc:  # noqa: BLE001
      last_err = exc
    time.sleep(0.05)
  raise RuntimeError(f"verifier server did not become ready within {timeout_s}s: {last_err}")


def main() -> int:
  parser = argparse.ArgumentParser(description="Python verl/TRL adapter and test harness for rie-rl-verifier-server")
  parser.add_argument("--url", default="http://127.0.0.1:8091", help="Base URL of running verifier server")
  parser.add_argument("--spawn-server", default=None, help="Optional path to rie-rl-verifier-server binary to spawn")
  parser.add_argument("--max-concurrency", type=int, default=32, help="Concurrency passed when using --spawn-server")
  parser.add_argument("--self-test", action="store_true", help="Run TRL + verl end-to-end loopback tests")
  parser.add_argument("--bench", action="store_true", help="Run multi-threaded batch throughput benchmark")
  parser.add_argument("--batches", type=int, default=60, help="Number of batches in --bench")
  parser.add_argument("--batch-size", type=int, default=64, help="Rollouts per batch in --bench")
  parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP client workers in --bench")
  args = parser.parse_args()

  proc: subprocess.Popen[bytes] | None = None
  base_url = args.url
  try:
    if args.spawn_server:
      port = _pick_free_port()
      base_url = f"http://127.0.0.1:{port}"
      proc = subprocess.Popen(
        [
          args.spawn_server,
          "--bind",
          f"127.0.0.1:{port}",
          "--max-concurrency",
          str(args.max_concurrency),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
      )
      client = RustVerifierClient(base_url)
      _wait_until_ready(client)
    else:
      client = RustVerifierClient(base_url)

    if args.self_test:
      run_self_test(client)
    if args.bench:
      run_benchmark(client, args.batches, args.batch_size, args.workers)
    if not args.self_test and not args.bench:
      print(json.dumps(client.health(), indent=2))
    return 0
  finally:
    if proc is not None:
      proc.terminate()
      try:
        proc.wait(timeout=5)
      except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


if __name__ == "__main__":
  sys.exit(main())
