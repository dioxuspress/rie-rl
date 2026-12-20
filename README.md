# rie-rl

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-rl/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Burn 0.22.1](https://img.shields.io/badge/Burn-0.22.1-red.svg)](https://burn.dev/)

**Zero-Python, single-binary, zero-`unwrap()` Reinforcement Learning engine in pure Rust**, built on **Burn `0.22.1`** and **CubeCL `0.11`**.

`rie-rl` evolves cleanly across **10 progressive crates (`v0.1.0` -> `v1.0.0`)** plus a **zero-dependency `wasm32-unknown-unknown` policy runtime (`rie-rl-wasm-policy`)**—spanning zero-GIL Rayon vectorized environments, Double+Dueling+PER DQN, dual-mask GAE/A2C, 12-detail PPO, TD3/SAC, cache-friendly Arena MCTS + AlphaZero, DreamerV3 RSSM world models, LLM RLVR (`GRPO` / `Dr.GRPO` / `DAPO`), multi-turn Agentic RL with Tokio bounded sandbox pools & Safetensors hot-reload, asynchronous IMPALA V-Trace, a single-pass CubeCL `#[cube(launch)]` fused PPO-Clip GPU kernel, and `SafetyWatchdog` auto-rollback.

Every chapter crate is numerically cross-checked against **PyTorch `2.8.0`** golden references to **`<= 1e-5`** (`verify_pytorch.py` + `parity_summary.json`) and enforces `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, and `clippy::undocumented_unsafe_blocks = "deny"` workspace-wide.

- **Companion 40-Part Column (Chinese)**: [Rust / Burn Reinforcement Learning Engine from Scratch](https://rustineverything.app/course/rust-rl-burn)
- **Interactive WASM RL Atlas (Bilingual, 9 algorithms / 13 live labs)**: [rustineverything.app/ai/rl](https://rustineverything.app/ai/rl?lang=en)
- **Engineering Case Study**: [rustineverything.app/case/rie-rl](https://rustineverything.app/case/rie-rl)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-rl v1.0.0 Pure-Rust Reinforcement Learning Engine Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map & Verified PyTorch `2.8.0` Parity Ledger

All crates live in a single Cargo Workspace (`edition = "2024"`, `burn = "=0.22.1"`). Benchmarks below were measured on Apple Silicon (CPU Flex / Metal) and verified against PyTorch `2.8.0` (`<= 1e-5` tolerance):

| Crate | Version | Core Algorithms & Systems | Key Measured Results | PyTorch `2.8.0` Max Error |
| :--- | :---: | :--- | :--- | :---: |
| [`rie-rl-v01`](crates/rie-rl-v01) | `0.1.0` | MDP Bellman contraction, DP/MC/TD, `RayonVecEnv` | `CartPole` `62.6M steps/s` (**`50.8x`** vs Python); Metal batch pack **`226x`** | `0.0` – `3.67e-8` |
| [`rie-rl-v02`](crates/rie-rl-v02) | `0.2.0` | Double + Dueling + PER (`SumTree`) DQN, SoA Replay, Polyak | `LunarLander-2D` reaches `204.0` in `3.89 s`; Metal large-batch **`4.29x`** | `4.30e-9` – `1.49e-7` |
| [`rie-rl-v03`](crates/rie-rl-v03) | `0.3.0` | Policy Gradient, Dual-Mask `GAE(λ)`, Categorical/Gaussian, A2C | `GAE 0.95` hits `500.0` max score (`30.7k steps/s`) | `4.11e-9` – `3.66e-7` |
| [`rie-rl-v04`](crates/rie-rl-v04) | `0.4.0` | PPO 12 implementation details & 4-gauge diagnostics | `CartPole 500.0`, `LunarLander 209.1`, `Pendulum -143.1` (`EV=0.992`) | `0.0` – `8.91e-8` |
| [`rie-rl-v05`](crates/rie-rl-v05) | `0.5.0` | TD3 & Maximum-Entropy SAC (squashed Gaussian Jacobian, auto-α) | `Pendulum` 16k steps `-145.6` (**`11.5x`** sample efficiency); `Reacher2D -59.9` | `1.63e-9` – `2.12e-7` |
| [`rie-rl-v06`](crates/rie-rl-v06) | `0.6.0` | Flat Arena MCTS + PUCT/Virtual Loss + AlphaZero self-play | Metal batched MCTS **`4.43x`**; `Connect4` Elo `624 -> 1300` (`100%` vs random) | `0.0` – `3.43e-8` |
| [`rie-rl-v07`](crates/rie-rl-v07) | `0.7.0` | DreamerV3 RSSM world model (symlog twohot, KL free-bits, imagination) | `POMDP` hidden-velocity `200.0` max; `Pendulum` 5k steps `-155.9` (**`36.9x`** vs PPO) | `0.0` – `4.47e-7` |
| [`rie-rl-v08`](crates/rie-rl-v08) | `0.8.0` | LLM RLVR (`GRPO` / `Dr.GRPO` / `DAPO` Clip-Higher & Dynamic Sampling) | KV-Cache **`5.14x`** (`93.5k tok/s`); unseen `Pass@1` doubled to `16.2%` | `6.83e-11` – `4.77e-7` |
| [`rie-rl-v09`](crates/rie-rl-v09) | `0.9.0` | Multi-turn Agentic RL (`<obs>` mask), Tokio sandbox pool, Safetensors | `<obs>` mask leakage **`0.0`**; solve rate `41.2% -> 63.8%`; Tokio **`1.80M calls/s`** | `0.0` – `3.96e-7` |
| [`rie-rl-v10`](crates/rie-rl-v10) | `1.0.0` | IMPALA V-Trace, CubeCL `0.11` fused PPO-Clip GPU kernel, `SafetyWatchdog` | CubeCL GPU **`17.38x`**; V-Trace `lag=4` **`+197.9`** over A2C; atomic ckpt | `0.0` – `9.54e-7` |
| [`rie-rl-wasm-policy`](crates/rie-rl-wasm-policy) | `1.0.0` | Zero-dependency `wasm32-unknown-unknown` policy runtime (`[7/6]` Padé `tanh`) | **`402 B`** `.wasm` (`--release`) / **`112 B`** (`wasm-release`), `<= 1.79e-7` vs Burn `0.22.1` | `1.79e-7` |

---

## Quick Start

### 1. Format, Lint & Offline Unit Tests (All 11 Crates)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. Run Any Chapter Engine & Re-Verify Against PyTorch

Each binary writes `metal_metrics.json` (plus Safetensors / telemetry artifacts for `v09`/`v10`) into its working directory so the adjacent `verify_pytorch.py` script can immediately audit numerical parity:

```bash
# Example: Chapter 01 (CPU Flex + RayonVecEnv)
(cd crates/rie-rl-v01 && cargo run --release -p rie-rl-v01)
python3 crates/rie-rl-v01/verify_pytorch.py

# Example: Chapter 04 PPO on Apple Silicon Metal
(cd crates/rie-rl-v04 && cargo run --release -p rie-rl-v04 --features metal)
python3 crates/rie-rl-v04/verify_pytorch.py

# Example: Chapter 10 IMPALA V-Trace + CubeCL Fused PPO-Clip GPU Kernel + Watchdog
(cd crates/rie-rl-v10 && cargo run --release -p rie-rl-v10)
python3 crates/rie-rl-v10/verify_pytorch.py
```

Hardware acceleration feature flags available on `rie-rl-v01` through `rie-rl-v10`:
- Default (`flex`): portable pure-Rust CPU backend, runs anywhere without external drivers.
- `--features metal`: Apple Silicon Metal + Burn Fusion (`rie-rl-v10` also enables `cubecl/metal`).
- `--features cuda`: NVIDIA CUDA + Burn Fusion (`rie-rl-v10` also enables `cubecl/cuda`).

### 3. Build the Zero-Dependency `wasm32` Policy Runtime

```bash
rustup target add wasm32-unknown-unknown
cargo build -p rie-rl-wasm-policy --profile wasm-release --target wasm32-unknown-unknown
```

---

## Honest Ecosystem Boundary: Pure Rust vs. Rust x Python Hybrid

`rie-rl` does **not** advocate rewriting multi-node 70B+ FSDP LLM clusters (`verl` / `OpenRLHF` / `TRL`) or GPU rigid-body physics suites (`Isaac Lab` / `MuJoCo MJX`) in pure Rust. Where Rust & Burn deliver decisive engineering ROI is clear:

| Workload | Recommended Stack | Why |
| :--- | :--- | :--- |
| CPU-bound vectorized environments, Arena MCTS, high-concurrency Tokio Agent tool sandboxes | **Pure Rust (`rie-rl`)** | Zero GIL, deterministic per-slot PRNG, flat arena layout, bounded backpressure |
| Online control, board planning, lightweight policy updates sharing one binary with Rust Agents | **Pure Rust (`rie-rl` + Burn)** | Single binary, zero Python runtime drift, atomic Safetensors hot-reload |
| Multi-node 7B–70B+ LLM RLVR cluster training | **Hybrid: Python `verl`/`TRL` Learner + Rust Verifier/Rollout Sandbox** | Keep mature Python FSDP/vLLM clusters while offloading verifiable tool execution & anti-hacking guards to Rust |
| Browser WebAssembly / embedded edge policy execution | **Pure Rust (`rie-rl-wasm-policy`)** | Sub-kilobyte zero-dependency `.wasm` artifact verified to `<= 1e-6` against training weights |

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
