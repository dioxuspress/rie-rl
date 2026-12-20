# rie-rl

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-rl/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Burn 0.22.1](https://img.shields.io/badge/Burn-0.22.1-red.svg)](https://burn.dev/)

**零 Python、单二进制、全仓零 `unwrap()` 的纯 Rust 强化学习引擎与工业混合 Rust × Python 生产桥接套件**，基于 **Burn `0.22.1`** 与 **CubeCL `0.11`** 从零构建。

`rie-rl` 在单个 Cargo Workspace 中收敛 **13 个 crate**：**10 个渐进式纯 Rust 强化学习引擎 crate（`v0.1.0` -> `v1.0.0`）**、**1 个零依赖 `wasm32-unknown-unknown` 端侧策略运行时（`rie-rl-wasm-policy`）**，以及 **2 个可直接落地的工业混合架构桥接组件**——面向 Python `verl` / HuggingFace `TRL` 的高并发 RLVR Verifier 微服务（`rie-rl-verifier-server`），以及零运行时的 PyTorch `.safetensors` → Rust `#![no_std]` / `wasm32` 边缘部署编译器（`rie-rl-py2wasm`）。

全部核心引擎章均提供确定性 **PyTorch `2.8.0` `<= 1e-5` 黄金张量对账脚本**（`verify_pytorch.py` 与落盘基线 `parity_summary.json`），并在 Workspace 级强制 `clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"` 与 `clippy::undocumented_unsafe_blocks = "deny"`。

- **配套十一章 42 讲实战专栏**：[《Rust / Burn 从零构建强化学习引擎实战》](https://rustineverything.app/course/rust-rl-burn)
- **纯 Rust WASM 强化学习交互图鉴（中英双语，9 大算法 / 13 种动态实验）**：[rustineverything.app/ai/rl](https://rustineverything.app/ai/rl)
- **工程案例全景剖析**：[rustineverything.app/case/rie-rl](https://rustineverything.app/case/rie-rl)

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-rl 纯 Rust 强化学习引擎与 Rust × Python 工业混合桥接架构图" src="docs/images/arch.light.svg">
</picture>

---

## Workspace 演进总表（13 Crates）与数值对账实测

全部 13 个 crate 收敛在同一 Cargo Workspace（`edition = "2024"`，统一锁定 `burn = "=0.22.1"`）。下表数据全部来自真机实测与 PyTorch / Python 黄金探针自动对账：

| Crate | 版本 | 核心算法与系统模块 | 关键实测战绩 | 数值对账最大误差 |
| :--- | :---: | :--- | :--- | :---: |
| [`rie-rl-v01`](crates/rie-rl-v01) | `0.1.0` | MDP Bellman 压缩、表格 DP/MC/TD、`RayonVecEnv` | `CartPole` `62.6M steps/s`（**`50.8×`** vs Python）；Metal 批打包 **`226×`** | `0.0` – `3.67e-8` |
| [`rie-rl-v02`](crates/rie-rl-v02) | `0.2.0` | Double+Dueling+PER（`SumTree`）DQN、SoA Replay、Polyak | `LunarLander-2D` `3.89 s` 达 `204.0`；Metal 大批拐点 **`4.29×`** | `4.30e-9` – `1.49e-7` |
| [`rie-rl-v03`](crates/rie-rl-v03) | `0.3.0` | 策略梯度、双掩码 `GAE(λ)`、离散/高斯分布、同步 A2C | `GAE 0.95` 命中 `500.0` 满分（`30.7k steps/s`） | `4.11e-9` – `3.66e-7` |
| [`rie-rl-v04`](crates/rie-rl-v04) | `0.4.0` | PPO 12 个魔鬼细节与四仪表在线诊断 | `CartPole 500.0`、`LunarLander 209.1`、`Pendulum -143.1`（`EV=0.992`） | `0.0` – `8.91e-8` |
| [`rie-rl-v05`](crates/rie-rl-v05) | `0.5.0` | TD3 / SAC 最大熵连续控制（压缩高斯雅可比、自动温度 α） | `Pendulum` 16k 步 `-145.6`（**`11.5×`** 样本效率）、`Reacher2D -59.9` | `1.63e-9` – `2.12e-7` |
| [`rie-rl-v06`](crates/rie-rl-v06) | `0.6.0` | 扁平 Arena MCTS + Virtual Loss + AlphaZero 自我博弈 | Metal 批搜索 **`4.43×`**；`Connect4` Elo `624 -> 1300`（`100%` 胜随机） | `0.0` – `3.43e-8` |
| [`rie-rl-v07`](crates/rie-rl-v07) | `0.7.0` | DreamerV3 RSSM 世界模型（symlog twohot、KL free-bits、潜空间想象） | `POMDP` 隐藏速度 `200.0` 满分；`Pendulum` 5k 步 `-155.9`（**`36.9×`** vs PPO） | `0.0` – `4.47e-7` |
| [`rie-rl-v08`](crates/rie-rl-v08) | `0.8.0` | LLM RLVR（`GRPO` / `Dr.GRPO` / `DAPO` Clip-Higher 与动态采样） | KV-Cache **`5.14×`**（`93.5k tok/s`）；未见题 `Pass@1` 翻倍至 `16.2%` | `6.83e-11` – `4.77e-7` |
| [`rie-rl-v09`](crates/rie-rl-v09) | `0.9.0` | Agentic 多轮工具 RL（`<obs>` 掩码）、Tokio 沙箱池、Safetensors 导出 | `<obs>` 掩码泄漏 **`0.0`**；解谜率 `41.2% -> 63.8%`；Tokio **`1.80M calls/s`** | `0.0` – `3.96e-7` |
| [`rie-rl-v10`](crates/rie-rl-v10) | `1.0.0` | IMPALA V-Trace、CubeCL `0.11` 融合 PPO-Clip GPU 内核、`SafetyWatchdog` | CubeCL GPU **`17.38×`**；V-Trace `lag=4` 净胜 **`+197.9`**；原子快照 | `0.0` – `9.54e-7` |
| [`rie-rl-wasm-policy`](crates/rie-rl-wasm-policy) | `1.0.0` | 零依赖 `wasm32-unknown-unknown` 策略推理运行时（`[7/6]` 阶 Padé `tanh`） | **`402 B`** `.wasm`（`--release`）/ **`112 B`**（`wasm-release`），对比 Burn `0.22.1` | `1.79e-7` |
| [`rie-rl-verifier-server`](crates/rie-rl-verifier-server) | `0.1.0` | Axum + Tokio 高并发 RLVR Verifier（零 `eval` 数学/JSON 核验、反作弊护栏、`verl`/`TRL` 适配） | 8 线程 Python HTTP 实测 **`88,686 items/s`**（单项 `8.01 µs`、`p99=10.68 ms`），作弊 100% 拦截 | 精确匹配 |
| [`rie-rl-py2wasm`](crates/rie-rl-py2wasm) | `0.1.0` | 零运行时 PyTorch `.safetensors` `[out, in]` → Rust `#![no_std]` / `wasm32` 边缘编译器 | `4->32->32->2`（`tanh`+`ObsNorm`）：`.wasm` **`6,383 B`**，Rust **`722 ns/步`**，真机 V8 WASM **`1,134 ns/步`** | `1.79e-7`（三端） |

---

## 快速上手

### 1. 全仓格式、零 `unwrap()` Lint 与离线单测（覆盖全部 13 个 Crate）

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. 运行任意章节引擎并复核 PyTorch 黄金对账

各章节二进制会将 `metal_metrics.json`（及 `v09`/`v10` 的 Safetensors 与遥测文件）写入当前工作目录，在对应 crate 目录下运行后即可直接执行 `verify_pytorch.py`：

```bash
# 示例：第 01 章（CPU Flex + RayonVecEnv）
(cd crates/rie-rl-v01 && cargo run --release -p rie-rl-v01)
python3 crates/rie-rl-v01/verify_pytorch.py

# 示例：第 04 章 PPO（Apple Silicon Metal 加速）
(cd crates/rie-rl-v04 && cargo run --release -p rie-rl-v04 --features metal)
python3 crates/rie-rl-v04/verify_pytorch.py

# 示例：第 10 章 IMPALA V-Trace + CubeCL 融合 PPO-Clip GPU 内核 + Watchdog
(cd crates/rie-rl-v10 && cargo run --release -p rie-rl-v10)
python3 crates/rie-rl-v10/verify_pytorch.py
```

`rie-rl-v01` 至 `rie-rl-v10` 统一提供三档硬件特性：
- 默认（`flex`）：纯 Rust 跨平台 CPU 后端，零外部驱动依赖。
- `--features metal`：Apple Silicon Metal + Burn Fusion（`rie-rl-v10` 同步启用 `cubecl/metal`）。
- `--features cuda`：NVIDIA CUDA + Burn Fusion（`rie-rl-v10` 同步启用 `cubecl/cuda`）。

### 3. 编译零依赖 `wasm32` 端侧策略模块

```bash
rustup target add wasm32-unknown-unknown
cargo build -p rie-rl-wasm-policy --profile wasm-release --target wasm32-unknown-unknown
```

### 4. 工业混合桥接 A：Rust RLVR Verifier 微服务 ↔ Python `verl` / HuggingFace `TRL`

```bash
cargo build --release -p rie-rl-verifier-server

# 一键启动服务端并执行 TRL/verl 回环自检 + 8 线程并发压测：
python3 crates/rie-rl-verifier-server/python/verl_trl_adapter.py \
  --spawn-server target/release/rie-rl-verifier-server \
  --self-test --bench --batches 80 --batch-size 64 --workers 8
```

也可常驻启动服务（暴露 `POST /v1/verify`、`GET /healthz`、`GET /metrics`、`GET /metrics?format=prometheus`），在 Python 训练侧直接将 `make_trl_reward_func(client)` 传入 `TRL GRPOTrainer(reward_funcs=[...])` 或将 `verl_compute_scores_batch` 接入 `verl` Reward Manager。

### 5. 工业混合桥接 B：PyTorch `.safetensors` → Rust `#![no_std]` / `wasm32` 边缘编译

```bash
cargo build --release -p rie-rl-py2wasm

# 一键走通 Python 导出 -> Rust 原生 <= 1e-6 对账 -> 纳秒级压测 ->
# #![no_std] 代码生成 -> rustc wasm32 编译 -> Node.js V8 真机 WASM 推理三端对账：
python3 crates/rie-rl-py2wasm/python/verify_pipeline.py \
  --bin target/release/rie-rl-py2wasm --activation tanh
```

---

## 诚实的生态边界：何时纯 Rust，何时 Rust × Python 混合？

`rie-rl` **不鼓吹**用纯 Rust 重写百卡 70B+ FSDP 大模型训练集群（`verl` / `OpenRLHF` / `TRL`）或现成 GPU 大规模刚体仿真套件（`Isaac Lab` / `MuJoCo MJX`）。在真实工程中，Rust 与 Burn 的高性价比主场非常清晰：

| 工程场景 | 推荐技术栈 | 核心原因 |
| :--- | :--- | :--- |
| CPU 密集向量化环境、Arena MCTS 搜索、高并发 Tokio Agent 工具沙箱 | **纯 Rust（`rie-rl-v01..v10`）** | 零 GIL、每槽确定性 PRNG、扁平缓存友好布局与有界背压 |
| 中小规模在线控制、棋盘规划、与线上 Rust Agent 共享单二进制的轻量化更新 | **纯 Rust（`rie-rl` + Burn）** | 零 Python 运行时撕裂、POSIX 原子 Safetensors 热加载 |
| 多机多卡 7B–70B+ LLM RLVR 大规模集群训练 | **混合架构：Python `verl`/`TRL` 训练端 + [`rie-rl-verifier-server`](crates/rie-rl-verifier-server)** | 复用成熟 Python FSDP/vLLM 生态，将高并发数学/JSON 核验与反作弊护栏移出 GIL（实测 `88k+ items/s`） |
| 浏览器 WebAssembly 或无 Python 工业边缘节点部署 PyTorch 策略 | **混合架构：PyTorch 训练 + [`rie-rl-py2wasm`](crates/rie-rl-py2wasm) / [`rie-rl-wasm-policy`](crates/rie-rl-wasm-policy)** | 直接编译 PyTorch 原生 `[out, in]` `.safetensors` 为 `~6 KB` 零依赖 `#![no_std]` `.wasm`，三端实测误差 `<= 1.79e-7` |

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源。
