use std::io::{self, Write as _};
use std::time::Instant;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig2d};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::{log_softmax, relu, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use serde::Serialize;

use crate::games::{BoardGame, Connect4, Rng};
use crate::mcts::{ArenaMcts, MctsConfig, search_multi_game_batched};

/// Residual 3x3 convolutional block (`Conv -> ReLU -> Conv + Skip -> ReLU`).
#[derive(Module, Debug)]
pub struct ResBlock {
  pub conv1: Conv2d,
  pub conv2: Conv2d,
}

impl ResBlock {
  pub fn new(channels: usize, device: &Device) -> Self {
    let cfg = Conv2dConfig::new([channels, channels], [3, 3])
      .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1));
    Self { conv1: cfg.init(device), conv2: cfg.init(device) }
  }

  pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
    let h = relu(self.conv1.forward(x.clone()));
    let h = self.conv2.forward(h);
    relu(h + x)
  }
}

/// AlphaZero Dual-Head Policy-Value ResNet in Burn `0.22.1`.
///
/// - Stem: `Conv2d(3 -> C, 3x3, pad=1)` + `ReLU`
/// - Trunk: `num_blocks` residual 3x3 blocks
/// - Policy head: `Conv2d(C -> 2, 1x1)` + `ReLU` + `Linear(2*H*W -> action_space)`
/// - Value head: `Conv2d(C -> 1, 1x1)` + `ReLU` + `Linear(H*W -> 64)` + `ReLU` + `Linear(64 -> 1)` + `tanh`
#[derive(Module, Debug)]
pub struct PolicyValueNet {
  pub stem: Conv2d,
  pub blocks: Vec<ResBlock>,
  pub policy_conv: Conv2d,
  pub policy_fc: Linear,
  pub value_conv: Conv2d,
  pub value_fc1: Linear,
  pub value_fc2: Linear,
  pub rows: usize,
  pub cols: usize,
  pub action_space: usize,
}

impl PolicyValueNet {
  pub fn new(
    in_planes: usize,
    rows: usize,
    cols: usize,
    action_space: usize,
    channels: usize,
    num_blocks: usize,
    device: &Device,
  ) -> Self {
    let stem = Conv2dConfig::new([in_planes, channels], [3, 3])
      .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
      .init(device);
    let blocks = (0..num_blocks).map(|_| ResBlock::new(channels, device)).collect();
    let policy_conv = Conv2dConfig::new([channels, 2], [1, 1]).init(device);
    let policy_fc = LinearConfig::new(2 * rows * cols, action_space).init(device);
    let value_conv = Conv2dConfig::new([channels, 1], [1, 1]).init(device);
    let value_fc1 = LinearConfig::new(rows * cols, 64).init(device);
    let value_fc2 = LinearConfig::new(64, 1).init(device);
    Self {
      stem,
      blocks,
      policy_conv,
      policy_fc,
      value_conv,
      value_fc1,
      value_fc2,
      rows,
      cols,
      action_space,
    }
  }

  /// Forward pass returning `(policy_logits: [B, A], value: [B, 1])`.
  pub fn forward(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<2>, Tensor<2>) {
    let batch = x.dims()[0];
    let mut h = relu(self.stem.forward(x));
    for block in &self.blocks {
      h = block.forward(h);
    }
    let p = relu(self.policy_conv.forward(h.clone())).reshape([batch, 2 * self.rows * self.cols]);
    let policy_logits = self.policy_fc.forward(p);

    let v = relu(self.value_conv.forward(h.clone())).reshape([batch, self.rows * self.cols]);
    let v = relu(self.value_fc1.forward(v));
    let value = self.value_fc2.forward(v).tanh();
    (h, policy_logits, value)
  }

  /// Inference-only batched evaluator returning `(policy_probs, values)` on host.
  pub fn eval_boards(
    &self,
    boards: &[Vec<f32>],
    planes: usize,
    device: &Device,
  ) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
    let batch = boards.len();
    if batch == 0 {
      return Ok((Vec::new(), Vec::new()));
    }
    let board_len = planes * self.rows * self.cols;
    let mut flat = Vec::with_capacity(batch * board_len);
    for b in boards {
      flat.extend_from_slice(b);
    }
    let x =
      Tensor::<4>::from_data(TensorData::new(flat, [batch, planes, self.rows, self.cols]), device);
    let (_, logits, values) = self.forward(x);
    let probs = softmax(logits, 1);

    let probs_vec = probs
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("failed to read policy probs: {e:?}"))?;
    let vals_vec = values
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("failed to read value outputs: {e:?}"))?;

    let mut out_probs = Vec::with_capacity(batch);
    for i in 0..batch {
      let s = i * self.action_space;
      out_probs.push(probs_vec[s..s + self.action_space].to_vec());
    }
    Ok((out_probs, vals_vec))
  }
}

/// AlphaZero self-play training example `(canonical_board, mcts_policy, outcome_z)`.
#[derive(Debug, Clone)]
pub struct SelfPlaySample {
  pub board: Vec<f32>,
  pub policy: Vec<f32>,
  pub value: f32,
}

/// Circular replay buffer storing symmetry-augmented AlphaZero self-play examples.
pub struct SelfPlayBuffer {
  capacity: usize,
  write_pos: usize,
  samples: Vec<SelfPlaySample>,
}

impl SelfPlayBuffer {
  pub fn new(capacity: usize) -> Self {
    Self {
      capacity: capacity.max(1),
      write_pos: 0,
      samples: Vec::with_capacity(capacity.min(4096)),
    }
  }

  pub fn len(&self) -> usize {
    self.samples.len()
  }

  pub fn push(&mut self, sample: SelfPlaySample) {
    if self.samples.len() < self.capacity {
      self.samples.push(sample);
    } else {
      self.samples[self.write_pos] = sample;
    }
    self.write_pos = (self.write_pos + 1) % self.capacity;
  }
}

/// Computes AlphaZero combined loss: Value MSE + Policy Cross-Entropy.
pub fn alphazero_loss(
  logits: Tensor<2>,
  values: Tensor<2>,
  target_policy: Tensor<2>,
  target_value: Tensor<2>,
) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
  let value_loss = (values - target_value).powf_scalar(2.0).mean();
  let log_probs = log_softmax(logits, 1);
  let policy_loss = -(target_policy * log_probs).sum_dim(1).mean();
  let total_loss = value_loss.clone() + policy_loss.clone();
  (total_loss, policy_loss, value_loss)
}

/// Training hyperparameters for one AlphaZero game benchmark.
#[derive(Debug, Clone)]
pub struct AlphaZeroTrainConfig {
  pub channels: usize,
  pub num_blocks: usize,
  pub iterations: usize,
  pub self_play_games_per_iter: usize,
  pub mcts_sims: usize,
  pub vl_batch_size: usize,
  pub temp_drop_ply: usize,
  pub train_epochs: usize,
  pub batch_size: usize,
  pub lr: f64,
  pub replay_capacity: usize,
  pub eval_games: usize,
  pub eval_sims: usize,
  pub arena_gate_score: f32,
  pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct IterRecord {
  pub iter: usize,
  pub buffer_samples: usize,
  pub policy_loss: f32,
  pub value_loss: f32,
  pub arena_score_vs_prev: f32,
  pub promoted: bool,
  pub score_vs_random: f32,
  pub score_vs_heuristic: f32,
  pub elo_estimate: f32,
  pub iter_secs: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct GameTrainReport {
  pub game: String,
  pub channels: usize,
  pub num_blocks: usize,
  pub mcts_sims: usize,
  pub total_selfplay_games: usize,
  pub total_wall_secs: f32,
  pub final_score_vs_random: f32,
  pub final_score_vs_heuristic: f32,
  pub final_elo: f32,
  pub history: Vec<IterRecord>,
}

/// Computes an Elo estimate anchored at `Random = 1000` and `Heuristic = 1300`.
fn estimate_elo(score_vs_random: f32, score_vs_heuristic: f32) -> f32 {
  let clamp_p = |s: f32| s.clamp(0.02, 0.98);
  let elo_from = |anchor: f32, s: f32| {
    let p = clamp_p(s);
    anchor + 400.0 * (p / (1.0 - p)).log10()
  };
  let e_rand = elo_from(1000.0, score_vs_random);
  let e_heur = elo_from(1300.0, score_vs_heuristic);
  if score_vs_random >= 0.90 { e_heur } else { 0.5 * (e_rand + e_heur) }
}

/// Evaluates `net` (with MCTS) against Random, Heuristic, or another `PolicyValueNet`.
pub enum Opponent<'a> {
  Random,
  Heuristic,
  Network(&'a PolicyValueNet),
}

pub fn evaluate_match<G: BoardGame>(
  initial: &G,
  challenger: &PolicyValueNet,
  opponent: Opponent<'_>,
  num_games: usize,
  eval_sims: usize,
  device: &Device,
  rng: &mut Rng,
) -> Result<f32, String> {
  let eval_cfg = MctsConfig {
    simulations: eval_sims,
    c_puct: 1.5,
    dirichlet_alpha: 0.3,
    dirichlet_eps: 0.0,
    virtual_loss: 1.0,
    vl_batch_size: 4,
  };
  let mut score_sum = 0.0f32;
  let mut tree_a = ArenaMcts::new(eval_sims * 8 + 16);
  let mut tree_b = ArenaMcts::new(eval_sims * 8 + 16);

  for game_idx in 0..num_games {
    let mut state = initial.clone();
    let challenger_side: i8 = if game_idx.is_multiple_of(2) { 1 } else { -1 };
    let planes = state.planes();

    while state.terminal_value_for_current().is_none() {
      let action = if state.current_player() == challenger_side {
        let out = tree_a.search_batched(&state, &eval_cfg, 0.0, false, rng, |boards| {
          challenger.eval_boards(boards, planes, device)
        })?;
        argmax_index(&out.policy)
      } else {
        match opponent {
          Opponent::Random => {
            let legal: Vec<usize> = state
              .legal_mask()
              .iter()
              .enumerate()
              .filter_map(|(i, &ok)| if ok { Some(i) } else { None })
              .collect();
            legal[rng.gen_range_usize(legal.len())]
          }
          Opponent::Heuristic => state.heuristic_action(rng),
          Opponent::Network(prev_net) => {
            let out = tree_b.search_batched(&state, &eval_cfg, 0.0, false, rng, |boards| {
              prev_net.eval_boards(boards, planes, device)
            })?;
            argmax_index(&out.policy)
          }
        }
      };
      state.apply_action(action)?;
    }

    let term = state.terminal_value_for_current().unwrap_or(0.0);
    let challenger_outcome = if state.current_player() == challenger_side { term } else { -term };
    score_sum += 0.5 * (challenger_outcome + 1.0);
  }
  Ok(score_sum / (num_games.max(1) as f32))
}

fn argmax_index(slice: &[f32]) -> usize {
  let mut best_idx = 0usize;
  let mut best_val = f32::NEG_INFINITY;
  for (i, &v) in slice.iter().enumerate() {
    if v > best_val {
      best_val = v;
      best_idx = i;
    }
  }
  best_idx
}

/// Runs batched multi-game self-play using `net` and appends symmetry-augmented samples to `buffer`.
fn run_self_play_batch<G: BoardGame>(
  initial: &G,
  net: &PolicyValueNet,
  cfg: &AlphaZeroTrainConfig,
  mcts_cfg: &MctsConfig,
  device: &Device,
  rng: &mut Rng,
  buffer: &mut SelfPlayBuffer,
) -> Result<(), String> {
  let num_games = cfg.self_play_games_per_iter;
  let temp_drop_ply = cfg.temp_drop_ply;
  let concurrent = num_games.clamp(1, 12);
  let planes = initial.planes();
  let mut finished_games = 0usize;

  while finished_games < num_games {
    let batch_games = (num_games - finished_games).min(concurrent);
    let mut states: Vec<G> = (0..batch_games).map(|_| initial.clone()).collect();
    let mut histories: Vec<Vec<(G, Vec<f32>, i8)>> = vec![Vec::new(); batch_games];
    let mut plies: Vec<usize> = vec![0; batch_games];
    let mut done: Vec<bool> = vec![false; batch_games];

    while done.iter().any(|&d| !d) {
      let active_ids: Vec<usize> =
        done.iter().enumerate().filter_map(|(i, &d)| if !d { Some(i) } else { None }).collect();
      let active_states: Vec<G> = active_ids.iter().map(|&i| states[i].clone()).collect();
      let (outcomes, _, _) =
        search_multi_game_batched(&active_states, mcts_cfg, 1.0, true, rng, |boards| {
          net.eval_boards(boards, planes, device)
        })?;

      for (k, &g_idx) in active_ids.iter().enumerate() {
        let out = &outcomes[k];
        let ply = plies[g_idx];
        let temp = if ply < temp_drop_ply { 1.0 } else { 0.05 };
        let pol = crate::mcts::visits_to_policy(&out.visits, temp);
        histories[g_idx].push((
          states[g_idx].clone(),
          out.policy.clone(),
          states[g_idx].current_player(),
        ));

        let action =
          if ply < temp_drop_ply { rng.sample_categorical(&pol) } else { argmax_index(&pol) };
        states[g_idx].apply_action(action)?;
        plies[g_idx] += 1;

        if let Some(term_val) = states[g_idx].terminal_value_for_current() {
          let final_player = states[g_idx].current_player();
          for (st, target_pol, player_at_st) in histories[g_idx].drain(..) {
            let z = if player_at_st == final_player { term_val } else { -term_val };
            for (sym_board, sym_pol) in st.symmetries(&target_pol) {
              buffer.push(SelfPlaySample { board: sym_board, policy: sym_pol, value: z });
            }
          }
          done[g_idx] = true;
        }
      }
    }
    finished_games += batch_games;
  }
  Ok(())
}

/// Runs mini-batch SGD epochs over `buffer` and returns `(updated_net, avg_policy_loss, avg_value_loss)`.
fn train_net_epochs(
  mut net: PolicyValueNet,
  opt: &mut ModuleOptimizer,
  buffer: &SelfPlayBuffer,
  planes: usize,
  cfg: &AlphaZeroTrainConfig,
  device: &Device,
  rng: &mut Rng,
) -> Result<(PolicyValueNet, f32, f32), String> {
  let rows = net.rows;
  let cols = net.cols;
  let action_space = net.action_space;
  let epochs = cfg.train_epochs;
  let batch_size = cfg.batch_size;
  let lr = cfg.lr;
  let n = buffer.len();
  if n == 0 {
    return Ok((net, 0.0, 0.0));
  }
  let mut indices: Vec<usize> = (0..n).collect();
  let mut p_loss_sum = 0.0f32;
  let mut v_loss_sum = 0.0f32;
  let mut steps = 0usize;

  for _ in 0..epochs {
    // Fisher-Yates shuffle
    for i in (1..n).rev() {
      let j = rng.gen_range_usize(i + 1);
      indices.swap(i, j);
    }
    for chunk in indices.chunks(batch_size) {
      let b = chunk.len();
      let mut x_flat = Vec::with_capacity(b * planes * rows * cols);
      let mut p_flat = Vec::with_capacity(b * action_space);
      let mut v_flat = Vec::with_capacity(b);
      for &idx in chunk {
        let s = &buffer.samples[idx];
        x_flat.extend_from_slice(&s.board);
        p_flat.extend_from_slice(&s.policy);
        v_flat.push(s.value);
      }
      let x = Tensor::<4>::from_data(TensorData::new(x_flat, [b, planes, rows, cols]), device);
      let tp = Tensor::<2>::from_data(TensorData::new(p_flat, [b, action_space]), device);
      let tv = Tensor::<2>::from_data(TensorData::new(v_flat, [b, 1]), device);

      let (_, logits, values) = net.forward(x);
      let (total_loss, p_loss, v_loss) = alphazero_loss(logits, values, tp, tv);

      let p_val = p_loss
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("read p_loss: {e:?}"))?
        .first()
        .copied()
        .unwrap_or(0.0);
      let v_val = v_loss
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|e| format!("read v_loss: {e:?}"))?
        .first()
        .copied()
        .unwrap_or(0.0);
      p_loss_sum += p_val;
      v_loss_sum += v_val;
      steps += 1;

      let grads = total_loss.backward();
      let grads_params = GradientsParams::from_grads(grads, &net);
      net = opt.step(lr, net, grads_params);
    }
  }

  let denom = steps.max(1) as f32;
  Ok((net, p_loss_sum / denom, v_loss_sum / denom))
}

/// Complete AlphaZero self-play + Arena promotion training loop for any `BoardGame`.
pub fn train_alphazero<G: BoardGame>(
  initial: &G,
  cfg: &AlphaZeroTrainConfig,
) -> Result<(PolicyValueNet, GameTrainReport), String> {
  let train_device = Device::flex().autodiff();
  let eval_device = Device::flex();
  let mut rng = Rng::from_seed(cfg.seed);

  let mut champion = PolicyValueNet::new(
    initial.planes(),
    initial.rows(),
    initial.cols(),
    initial.action_space(),
    cfg.channels,
    cfg.num_blocks,
    &train_device,
  );
  let mut opt = AdamConfig::new().with_epsilon(1e-8).init();
  let mut buffer = SelfPlayBuffer::new(cfg.replay_capacity);
  let mut history = Vec::new();
  let total_start = Instant::now();

  let eval_champ_0 = champion.valid();
  let init_vs_rand = evaluate_match(
    initial,
    &eval_champ_0,
    Opponent::Random,
    cfg.eval_games,
    cfg.eval_sims,
    &eval_device,
    &mut rng,
  )?;
  let init_vs_heur = evaluate_match(
    initial,
    &eval_champ_0,
    Opponent::Heuristic,
    cfg.eval_games,
    cfg.eval_sims,
    &eval_device,
    &mut rng,
  )?;
  let init_elo = estimate_elo(init_vs_rand, init_vs_heur);
  history.push(IterRecord {
    iter: 0,
    buffer_samples: 0,
    policy_loss: 0.0,
    value_loss: 0.0,
    arena_score_vs_prev: 0.5,
    promoted: true,
    score_vs_random: init_vs_rand,
    score_vs_heuristic: init_vs_heur,
    elo_estimate: init_elo,
    iter_secs: 0.0,
  });

  let mcts_cfg = MctsConfig {
    simulations: cfg.mcts_sims,
    c_puct: 1.5,
    dirichlet_alpha: 0.3,
    dirichlet_eps: 0.25,
    virtual_loss: 1.0,
    vl_batch_size: cfg.vl_batch_size,
  };

  for iter in 1..=cfg.iterations {
    let t0 = Instant::now();
    // 1. Zero-autodiff self-play using current champion on Flex inference device.
    let selfplay_net = champion.valid();
    run_self_play_batch(
      initial,
      &selfplay_net,
      cfg,
      &mcts_cfg,
      &eval_device,
      &mut rng,
      &mut buffer,
    )?;

    // 2. Train challenger from current champion weights on Flex Autodiff.
    let (candidate, p_loss, v_loss) = train_net_epochs(
      champion.clone(),
      &mut opt,
      &buffer,
      initial.planes(),
      cfg,
      &train_device,
      &mut rng,
    )?;

    // 3. Arena promotion gate (challenger vs previous champion).
    let cand_eval = candidate.valid();
    let prev_eval = champion.valid();
    let arena_score = evaluate_match(
      initial,
      &cand_eval,
      Opponent::Network(&prev_eval),
      cfg.eval_games.min(12),
      cfg.eval_sims,
      &eval_device,
      &mut rng,
    )?;
    let promoted = arena_score >= cfg.arena_gate_score;
    if promoted {
      champion = candidate;
    }

    let champ_eval = champion.valid();
    let vs_rand = evaluate_match(
      initial,
      &champ_eval,
      Opponent::Random,
      cfg.eval_games,
      cfg.eval_sims,
      &eval_device,
      &mut rng,
    )?;
    let vs_heur = evaluate_match(
      initial,
      &champ_eval,
      Opponent::Heuristic,
      cfg.eval_games,
      cfg.eval_sims,
      &eval_device,
      &mut rng,
    )?;
    let elo = estimate_elo(vs_rand, vs_heur);
    let secs = t0.elapsed().as_secs_f32();
    history.push(IterRecord {
      iter,
      buffer_samples: buffer.len(),
      policy_loss: p_loss,
      value_loss: v_loss,
      arena_score_vs_prev: arena_score,
      promoted,
      score_vs_random: vs_rand,
      score_vs_heuristic: vs_heur,
      elo_estimate: elo,
      iter_secs: secs,
    });
  }

  let last = history.last().cloned().ok_or_else(|| "empty training history".to_string())?;
  let report = GameTrainReport {
    game: initial.name().to_string(),
    channels: cfg.channels,
    num_blocks: cfg.num_blocks,
    mcts_sims: cfg.mcts_sims,
    total_selfplay_games: cfg.iterations * cfg.self_play_games_per_iter,
    total_wall_secs: total_start.elapsed().as_secs_f32(),
    final_score_vs_random: last.score_vs_random,
    final_score_vs_heuristic: last.score_vs_heuristic,
    final_elo: last.elo_estimate,
    history,
  };
  Ok((champion, report))
}

#[derive(Debug, Clone, Serialize)]
pub struct MctsThroughputRow {
  pub mode: String,
  pub backend: String,
  pub channels: usize,
  pub num_blocks: usize,
  pub concurrent_games: usize,
  pub vl_batch: usize,
  pub total_simulations: usize,
  pub eval_batches: usize,
  pub avg_batch_size: f32,
  pub elapsed_ms: f32,
  pub sims_per_sec: f32,
}

/// Benchmarks Sequential (`batch=1`) vs Virtual-Loss Batched vs Multi-Game Batched Arena MCTS.
pub fn benchmark_mcts_throughput() -> Result<Vec<MctsThroughputRow>, String> {
  let mut rows = Vec::new();
  let game = Connect4::new();

  let configs: &[(&str, usize, usize)] = &[("Flex", 32, 2), ("Flex", 64, 4)];
  for &(backend_name, channels, num_blocks) in configs {
    let device = Device::flex();
    let net = PolicyValueNet::new(3, 6, 7, 7, channels, num_blocks, &device).no_grad();
    let sims = 256usize;
    let mut rng = Rng::from_seed(42);

    // 1. Single-tree sequential (batch = 1)
    let mut tree = ArenaMcts::new(4096);
    let seq_cfg = MctsConfig {
      simulations: sims,
      dirichlet_eps: 0.0,
      vl_batch_size: 1,
      ..MctsConfig::default()
    };
    let t0 = Instant::now();
    let seq_out = tree.search_sequential(&game, &seq_cfg, 1.0, false, &mut rng, |b| {
      net.eval_boards(b, 3, &device)
    })?;
    let seq_ms = t0.elapsed().as_secs_f32() * 1000.0;
    rows.push(MctsThroughputRow {
      mode: "single_tree_seq_b1".to_string(),
      backend: backend_name.to_string(),
      channels,
      num_blocks,
      concurrent_games: 1,
      vl_batch: 1,
      total_simulations: sims,
      eval_batches: seq_out.eval_batches,
      avg_batch_size: (seq_out.evaluated_leaves as f32) / (seq_out.eval_batches.max(1) as f32),
      elapsed_ms: seq_ms,
      sims_per_sec: (sims as f32) / (seq_ms / 1000.0).max(1e-6),
    });

    // 2. Single-tree Virtual-Loss batched (vl_batch = 8)
    let vl_cfg = MctsConfig {
      simulations: sims,
      dirichlet_eps: 0.0,
      vl_batch_size: 8,
      ..MctsConfig::default()
    };
    let t1 = Instant::now();
    let vl_out = tree
      .search_batched(&game, &vl_cfg, 1.0, false, &mut rng, |b| net.eval_boards(b, 3, &device))?;
    let vl_ms = t1.elapsed().as_secs_f32() * 1000.0;
    rows.push(MctsThroughputRow {
      mode: "single_tree_vloss_b8".to_string(),
      backend: backend_name.to_string(),
      channels,
      num_blocks,
      concurrent_games: 1,
      vl_batch: 8,
      total_simulations: sims,
      eval_batches: vl_out.eval_batches,
      avg_batch_size: (vl_out.evaluated_leaves as f32) / (vl_out.eval_batches.max(1) as f32),
      elapsed_ms: vl_ms,
      sims_per_sec: (sims as f32) / (vl_ms / 1000.0).max(1e-6),
    });

    // 3. Multi-game Virtual-Loss batched (16 games x vl_batch 4 = 64 leaves/forward)
    let multi_games = 16usize;
    let per_game_sims = 64usize;
    let total_sims = multi_games * per_game_sims;
    let states: Vec<Connect4> = (0..multi_games).map(|_| Connect4::new()).collect();
    let mg_cfg = MctsConfig {
      simulations: per_game_sims,
      dirichlet_eps: 0.0,
      vl_batch_size: 4,
      ..MctsConfig::default()
    };
    let t2 = Instant::now();
    let (_, mg_batches, mg_leaves) =
      search_multi_game_batched(&states, &mg_cfg, 1.0, false, &mut rng, |b| {
        net.eval_boards(b, 3, &device)
      })?;
    let mg_ms = t2.elapsed().as_secs_f32() * 1000.0;
    rows.push(MctsThroughputRow {
      mode: "multi_game_16x_vl4".to_string(),
      backend: backend_name.to_string(),
      channels,
      num_blocks,
      concurrent_games: multi_games,
      vl_batch: 4,
      total_simulations: total_sims,
      eval_batches: mg_batches,
      avg_batch_size: (mg_leaves as f32) / (mg_batches.max(1) as f32),
      elapsed_ms: mg_ms,
      sims_per_sec: (total_sims as f32) / (mg_ms / 1000.0).max(1e-6),
    });
  }

  #[cfg(feature = "metal")]
  {
    use burn::tensor::DeviceKind;
    let device = Device::metal(DeviceKind::DefaultDevice);
    let channels = 64usize;
    let num_blocks = 4usize;
    let net = PolicyValueNet::new(3, 6, 7, 7, channels, num_blocks, &device).no_grad();
    let mut rng = Rng::from_seed(42);
    // Warmup Metal pipelines
    let _ = net.eval_boards(&[game.encode_canonical()], 3, &device)?;

    let mut tree = ArenaMcts::new(4096);
    let sims = 128usize;
    let seq_cfg = MctsConfig {
      simulations: sims,
      dirichlet_eps: 0.0,
      vl_batch_size: 1,
      ..MctsConfig::default()
    };
    let t0 = Instant::now();
    let seq_out = tree.search_sequential(&game, &seq_cfg, 1.0, false, &mut rng, |b| {
      net.eval_boards(b, 3, &device)
    })?;
    let seq_ms = t0.elapsed().as_secs_f32() * 1000.0;
    rows.push(MctsThroughputRow {
      mode: "single_tree_seq_b1".to_string(),
      backend: "Metal".to_string(),
      channels,
      num_blocks,
      concurrent_games: 1,
      vl_batch: 1,
      total_simulations: sims,
      eval_batches: seq_out.eval_batches,
      avg_batch_size: (seq_out.evaluated_leaves as f32) / (seq_out.eval_batches.max(1) as f32),
      elapsed_ms: seq_ms,
      sims_per_sec: (sims as f32) / (seq_ms / 1000.0).max(1e-6),
    });

    let multi_games = 16usize;
    let per_game_sims = 64usize;
    let total_sims = multi_games * per_game_sims;
    let states: Vec<Connect4> = (0..multi_games).map(|_| Connect4::new()).collect();
    let mg_cfg = MctsConfig {
      simulations: per_game_sims,
      dirichlet_eps: 0.0,
      vl_batch_size: 4,
      ..MctsConfig::default()
    };
    let t2 = Instant::now();
    let (_, mg_batches, mg_leaves) =
      search_multi_game_batched(&states, &mg_cfg, 1.0, false, &mut rng, |b| {
        net.eval_boards(b, 3, &device)
      })?;
    let mg_ms = t2.elapsed().as_secs_f32() * 1000.0;
    rows.push(MctsThroughputRow {
      mode: "multi_game_16x_vl4".to_string(),
      backend: "Metal".to_string(),
      channels,
      num_blocks,
      concurrent_games: multi_games,
      vl_batch: 4,
      total_simulations: total_sims,
      eval_batches: mg_batches,
      avg_batch_size: (mg_leaves as f32) / (mg_batches.max(1) as f32),
      elapsed_ms: mg_ms,
      sims_per_sec: (total_sims as f32) / (mg_ms / 1000.0).max(1e-6),
    });
  }

  Ok(rows)
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityProbe {
  pub batch: usize,
  pub planes: usize,
  pub rows: usize,
  pub cols: usize,
  pub action_space: usize,
  pub channels: usize,
  pub lr: f64,
  pub eps: f64,
  pub x_flat: Vec<f32>,
  pub target_policy: Vec<f32>,
  pub target_value: Vec<f32>,
  // Exact initial weights (Conv2d: [out, in, kh, kw], Linear: Burn [in, out])
  pub stem_w: Vec<f32>,
  pub stem_b: Vec<f32>,
  pub b0_c1_w: Vec<f32>,
  pub b0_c1_b: Vec<f32>,
  pub b0_c2_w: Vec<f32>,
  pub b0_c2_b: Vec<f32>,
  pub p_conv_w: Vec<f32>,
  pub p_conv_b: Vec<f32>,
  pub p_fc_w: Vec<f32>,
  pub p_fc_b: Vec<f32>,
  pub v_conv_w: Vec<f32>,
  pub v_conv_b: Vec<f32>,
  pub v_fc1_w: Vec<f32>,
  pub v_fc1_b: Vec<f32>,
  pub v_fc2_w: Vec<f32>,
  pub v_fc2_b: Vec<f32>,
  // Forward & 1-step Adam outputs from Burn
  pub init_logits: Vec<f32>,
  pub init_values: Vec<f32>,
  pub policy_loss: f32,
  pub value_loss: f32,
  pub total_loss: f32,
  pub updated_stem_w: Vec<f32>,
  pub updated_p_fc_w: Vec<f32>,
  pub updated_v_fc2_w: Vec<f32>,
  // Deterministic PUCT Arena MCTS probe on fixed mid-game Connect4 position
  pub mcts_c_puct: f32,
  pub mcts_simulations: usize,
  pub mcts_root_priors: Vec<f32>,
  pub mcts_visits: Vec<u32>,
  pub mcts_root_value: f32,
}

fn tensor4_to_vec(t: Tensor<4>) -> Result<Vec<f32>, String> {
  t.into_data().try_to_vec::<f32>().map_err(|e| format!("tensor4 read: {e:?}"))
}

fn tensor2_to_vec(t: Tensor<2>) -> Result<Vec<f32>, String> {
  t.into_data().try_to_vec::<f32>().map_err(|e| format!("tensor2 read: {e:?}"))
}

fn tensor1_to_vec(t: Tensor<1>) -> Result<Vec<f32>, String> {
  t.into_data().try_to_vec::<f32>().map_err(|e| format!("tensor1 read: {e:?}"))
}

/// Deterministic Burn `0.22.1` ResNet + 1-step Adam + Arena MCTS PUCT probe for PyTorch `<= 1e-5` parity.
pub fn run_parity_probe() -> Result<ParityProbe, String> {
  let device = Device::flex().autodiff();
  let batch = 4usize;
  let planes = 3usize;
  let rows = 6usize;
  let cols = 7usize;
  let action_space = 7usize;
  let channels = 8usize;
  let lr = 1e-3f64;
  let eps = 1e-8f64;

  let net = PolicyValueNet::new(planes, rows, cols, action_space, channels, 1, &device);
  let stem_w = tensor4_to_vec(net.stem.weight.val())?;
  let stem_b = tensor1_to_vec(net.stem.bias.as_ref().ok_or("no stem bias")?.val())?;
  let b0_c1_w = tensor4_to_vec(net.blocks[0].conv1.weight.val())?;
  let b0_c1_b = tensor1_to_vec(net.blocks[0].conv1.bias.as_ref().ok_or("no b0 c1 bias")?.val())?;
  let b0_c2_w = tensor4_to_vec(net.blocks[0].conv2.weight.val())?;
  let b0_c2_b = tensor1_to_vec(net.blocks[0].conv2.bias.as_ref().ok_or("no b0 c2 bias")?.val())?;
  let p_conv_w = tensor4_to_vec(net.policy_conv.weight.val())?;
  let p_conv_b = tensor1_to_vec(net.policy_conv.bias.as_ref().ok_or("no p_conv bias")?.val())?;
  let p_fc_w = tensor2_to_vec(net.policy_fc.weight.val())?;
  let p_fc_b = tensor1_to_vec(net.policy_fc.bias.as_ref().ok_or("no p_fc bias")?.val())?;
  let v_conv_w = tensor4_to_vec(net.value_conv.weight.val())?;
  let v_conv_b = tensor1_to_vec(net.value_conv.bias.as_ref().ok_or("no v_conv bias")?.val())?;
  let v_fc1_w = tensor2_to_vec(net.value_fc1.weight.val())?;
  let v_fc1_b = tensor1_to_vec(net.value_fc1.bias.as_ref().ok_or("no v_fc1 bias")?.val())?;
  let v_fc2_w = tensor2_to_vec(net.value_fc2.weight.val())?;
  let v_fc2_b = tensor1_to_vec(net.value_fc2.bias.as_ref().ok_or("no v_fc2 bias")?.val())?;

  let mut rng = Rng::from_seed(202606);
  let mut x_flat = Vec::with_capacity(batch * planes * rows * cols);
  for _ in 0..batch {
    let mut g = Connect4::new();
    let plies = 2 + rng.gen_range_usize(8);
    for _ in 0..plies {
      if g.terminal_value_for_current().is_some() {
        break;
      }
      let legal: Vec<usize> = g
        .legal_mask()
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| if ok { Some(i) } else { None })
        .collect();
      let _ = g.apply_action(legal[rng.gen_range_usize(legal.len())]);
    }
    x_flat.extend_from_slice(&g.encode_canonical());
  }

  let mut target_policy = Vec::with_capacity(batch * action_space);
  for _ in 0..batch {
    let p = rng.sample_dirichlet(action_space, 0.8);
    target_policy.extend_from_slice(&p);
  }
  let target_value = vec![1.0f32, -1.0, 0.0, 1.0];

  let x =
    Tensor::<4>::from_data(TensorData::new(x_flat.clone(), [batch, planes, rows, cols]), &device);
  let tp =
    Tensor::<2>::from_data(TensorData::new(target_policy.clone(), [batch, action_space]), &device);
  let tv = Tensor::<2>::from_data(TensorData::new(target_value.clone(), [batch, 1]), &device);

  let (_, logits, values) = net.forward(x);
  let init_logits = tensor2_to_vec(logits.clone())?;
  let init_values = tensor2_to_vec(values.clone())?;

  let (total_t, policy_t, value_t) = alphazero_loss(logits, values, tp, tv);
  let total_loss = tensor1_to_vec(total_t.clone())?[0];
  let policy_loss = tensor1_to_vec(policy_t)?[0];
  let value_loss = tensor1_to_vec(value_t)?[0];

  let mut opt = AdamConfig::new().with_epsilon(eps as f32).init();
  let grads = total_t.backward();
  let grads_params = GradientsParams::from_grads(grads, &net);
  let updated = opt.step(lr, net, grads_params);

  let updated_stem_w = tensor4_to_vec(updated.stem.weight.val())?;
  let updated_p_fc_w = tensor2_to_vec(updated.policy_fc.weight.val())?;
  let updated_v_fc2_w = tensor2_to_vec(updated.value_fc2.weight.val())?;

  // Deterministic 32-simulation PUCT MCTS probe using an analytic evaluator
  // (board-sum deterministic prior + value) so Python can reproduce visit counts identically!
  let mut probe_game = Connect4::new();
  for col in [3usize, 3, 2, 4] {
    probe_game.apply_action(col)?;
  }
  let fixed_priors = vec![0.08f32, 0.12, 0.22, 0.28, 0.14, 0.10, 0.06];
  let mcts_cfg = MctsConfig {
    simulations: 32,
    c_puct: 1.5,
    dirichlet_alpha: 0.3,
    dirichlet_eps: 0.0,
    virtual_loss: 1.0,
    vl_batch_size: 1,
  };
  let mut tree = ArenaMcts::new(512);
  let mut mcts_rng = Rng::from_seed(99);
  let mcts_out =
    tree.search_sequential(&probe_game, &mcts_cfg, 1.0, false, &mut mcts_rng, |boards| {
      let mut ps = Vec::with_capacity(boards.len());
      let mut vs = Vec::with_capacity(boards.len());
      for b in boards {
        // Deterministic value in [-0.5, 0.5] from stone count difference in center columns
        let mut s = 0.0f32;
        for r in 0..6 {
          s += b[r * 7 + 3] * 0.15 - b[42 + r * 7 + 3] * 0.15;
          s += b[r * 7 + 2] * 0.08 - b[42 + r * 7 + 2] * 0.08;
        }
        ps.push(fixed_priors.clone());
        vs.push(s.tanh());
      }
      Ok((ps, vs))
    })?;

  Ok(ParityProbe {
    batch,
    planes,
    rows,
    cols,
    action_space,
    channels,
    lr,
    eps,
    x_flat,
    target_policy,
    target_value,
    stem_w,
    stem_b,
    b0_c1_w,
    b0_c1_b,
    b0_c2_w,
    b0_c2_b,
    p_conv_w,
    p_conv_b,
    p_fc_w,
    p_fc_b,
    v_conv_w,
    v_conv_b,
    v_fc1_w,
    v_fc1_b,
    v_fc2_w,
    v_fc2_b,
    init_logits,
    init_values,
    policy_loss,
    value_loss,
    total_loss,
    updated_stem_w,
    updated_p_fc_w,
    updated_v_fc2_w,
    mcts_c_puct: mcts_cfg.c_puct,
    mcts_simulations: mcts_cfg.simulations,
    mcts_root_priors: fixed_priors,
    mcts_visits: mcts_out.visits,
    mcts_root_value: mcts_out.root_value,
  })
}

/// Interactive human-vs-AlphaZero terminal match (`--play connect4` or `--play othello`).
pub fn play_interactive<G: BoardGame>(
  initial: &G,
  net: &PolicyValueNet,
  ai_sims: usize,
) -> Result<(), String> {
  let device = Device::flex();
  let eval_net = net.clone().no_grad();
  let mut state = initial.clone();
  let mut tree = ArenaMcts::new(ai_sims * 8 + 16);
  let mut rng = Rng::from_seed(777);
  let cfg = MctsConfig {
    simulations: ai_sims,
    c_puct: 1.5,
    dirichlet_alpha: 0.3,
    dirichlet_eps: 0.0,
    virtual_loss: 1.0,
    vl_batch_size: 4,
  };
  let planes = state.planes();

  println!("\n=== Interactive Match: Human (X) vs rie-rl v0.6.0 AlphaZero (O) ===");
  while state.terminal_value_for_current().is_none() {
    println!("\n{}", state.render_ascii());
    if state.current_player() == 1 {
      let legal: Vec<usize> = state
        .legal_mask()
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| if ok { Some(i) } else { None })
        .collect();
      print!("Your legal actions {:?} -> enter action index (or q to quit): ", legal);
      let _ = io::stdout().flush();
      let mut line = String::new();
      if io::stdin().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        break;
      }
      let trimmed = line.trim();
      if trimmed == "q" || trimmed == "quit" {
        println!("Match ended by user.");
        return Ok(());
      }
      match trimmed.parse::<usize>() {
        Ok(act) if legal.contains(&act) => state.apply_action(act)?,
        _ => {
          println!("Invalid action, please choose one of {:?}", legal);
          continue;
        }
      }
    } else {
      let out = tree.search_batched(&state, &cfg, 0.0, false, &mut rng, |b| {
        eval_net.eval_boards(b, planes, &device)
      })?;
      let act = argmax_index(&out.policy);
      println!(
        "AlphaZero chooses action {} (root value = {:+.3}, tree nodes = {})",
        act, out.root_value, out.tree_nodes
      );
      state.apply_action(act)?;
    }
  }
  println!("\n{}", state.render_ascii());
  let term = state.terminal_value_for_current().unwrap_or(0.0);
  let human_val = if state.current_player() == 1 { term } else { -term };
  if human_val > 0.5 {
    println!("Result: Human (X) wins!");
  } else if human_val < -0.5 {
    println!("Result: AlphaZero (O) wins!");
  } else {
    println!("Result: Draw!");
  }
  Ok(())
}
