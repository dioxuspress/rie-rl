mod alphazero;
mod games;
mod mcts;

use std::env;
use std::fs;

use serde::Serialize;

use crate::alphazero::{
  AlphaZeroTrainConfig, GameTrainReport, MctsThroughputRow, ParityProbe, benchmark_mcts_throughput,
  play_interactive, run_parity_probe, train_alphazero,
};
use crate::games::{Connect4, Othello6x6};

#[derive(Debug, Serialize)]
struct MetricsOutput {
  engine: String,
  burn_version: String,
  parity_probe: ParityProbe,
  throughput_bench: Vec<MctsThroughputRow>,
  connect4_report: GameTrainReport,
  othello6x6_report: GameTrainReport,
}

fn run() -> Result<(), String> {
  let args: Vec<String> = env::args().collect();
  if args.len() >= 3 && args[1] == "--play" {
    let game_name = args[2].to_lowercase();
    if game_name == "connect4" {
      let cfg = AlphaZeroTrainConfig {
        channels: 32,
        num_blocks: 2,
        iterations: 4,
        self_play_games_per_iter: 16,
        mcts_sims: 48,
        vl_batch_size: 8,
        temp_drop_ply: 8,
        train_epochs: 3,
        batch_size: 64,
        lr: 2e-3,
        replay_capacity: 4096,
        eval_games: 10,
        eval_sims: 32,
        arena_gate_score: 0.52,
        seed: 20260601,
      };
      println!("Training quick Connect4 AlphaZero opponent...");
      let (net, _) = train_alphazero(&Connect4::new(), &cfg)?;
      return play_interactive(&Connect4::new(), &net, 96);
    }
    if game_name == "othello" {
      let cfg = AlphaZeroTrainConfig {
        channels: 32,
        num_blocks: 2,
        iterations: 3,
        self_play_games_per_iter: 12,
        mcts_sims: 40,
        vl_batch_size: 8,
        temp_drop_ply: 10,
        train_epochs: 3,
        batch_size: 64,
        lr: 2e-3,
        replay_capacity: 8192,
        eval_games: 10,
        eval_sims: 24,
        arena_gate_score: 0.52,
        seed: 20260602,
      };
      println!("Training quick Othello-6x6 AlphaZero opponent...");
      let (net, _) = train_alphazero(&Othello6x6::new(), &cfg)?;
      return play_interactive(&Othello6x6::new(), &net, 64);
    }
    return Err(format!("Unsupported --play game '{}', expected connect4 or othello", args[2]));
  }

  println!("==> [1/4] Running deterministic Burn 0.22.1 ResNet + PUCT parity probe");
  let parity_probe = run_parity_probe()?;
  println!(
    "    policy_loss={:.6}, value_loss={:.6}, total_loss={:.6}, mcts_visits={:?}",
    parity_probe.policy_loss,
    parity_probe.value_loss,
    parity_probe.total_loss,
    parity_probe.mcts_visits
  );

  println!(
    "==> [2/4] Benchmarking Arena MCTS throughput (seq b=1 vs vloss b=8 vs multi-game 16x4)"
  );
  let throughput_bench = benchmark_mcts_throughput()?;
  for row in &throughput_bench {
    println!(
      "    [{} C={} B={}] {:<20} batches={:<4} avg_b={:<5.1} {:>7.1} ms  {:>8.1} sims/s",
      row.backend,
      row.channels,
      row.num_blocks,
      row.mode,
      row.eval_batches,
      row.avg_batch_size,
      row.elapsed_ms,
      row.sims_per_sec
    );
  }

  println!("==> [3/4] Training AlphaZero on Connect4 (6x7, 2x mirror symmetry)");
  let c4_cfg = AlphaZeroTrainConfig {
    channels: 32,
    num_blocks: 2,
    iterations: 6,
    self_play_games_per_iter: 24,
    mcts_sims: 48,
    vl_batch_size: 8,
    temp_drop_ply: 10,
    train_epochs: 3,
    batch_size: 64,
    lr: 2e-3,
    replay_capacity: 6000,
    eval_games: 20,
    eval_sims: 48,
    arena_gate_score: 0.50,
    seed: 20260601,
  };
  let (_, connect4_report) = train_alphazero(&Connect4::new(), &c4_cfg)?;
  for rec in &connect4_report.history {
    println!(
      "    Connect4 iter={} buf={:<4} p_loss={:.3} v_loss={:.3} vs_rand={:>5.1}% vs_heur={:>5.1}% elo={:.0} ({:.2}s)",
      rec.iter,
      rec.buffer_samples,
      rec.policy_loss,
      rec.value_loss,
      rec.score_vs_random * 100.0,
      rec.score_vs_heuristic * 100.0,
      rec.elo_estimate,
      rec.iter_secs
    );
  }

  println!("==> [4/4] Training AlphaZero on Othello-6x6 (6x6, 8x D4 symmetry)");
  let oth_cfg = AlphaZeroTrainConfig {
    channels: 32,
    num_blocks: 2,
    iterations: 5,
    self_play_games_per_iter: 16,
    mcts_sims: 40,
    vl_batch_size: 8,
    temp_drop_ply: 10,
    train_epochs: 3,
    batch_size: 64,
    lr: 2e-3,
    replay_capacity: 12000,
    eval_games: 20,
    eval_sims: 40,
    arena_gate_score: 0.50,
    seed: 20260602,
  };
  let (_, othello6x6_report) = train_alphazero(&Othello6x6::new(), &oth_cfg)?;
  for rec in &othello6x6_report.history {
    println!(
      "    Othello6x6 iter={} buf={:<5} p_loss={:.3} v_loss={:.3} vs_rand={:>5.1}% vs_heur={:>5.1}% elo={:.0} ({:.2}s)",
      rec.iter,
      rec.buffer_samples,
      rec.policy_loss,
      rec.value_loss,
      rec.score_vs_random * 100.0,
      rec.score_vs_heuristic * 100.0,
      rec.elo_estimate,
      rec.iter_secs
    );
  }

  let output = MetricsOutput {
    engine: "rie-rl v0.6.0".to_string(),
    burn_version: "0.22.1".to_string(),
    parity_probe,
    throughput_bench,
    connect4_report,
    othello6x6_report,
  };
  let json = serde_json::to_string_pretty(&output).map_err(|e| format!("serialize json: {e}"))?;
  fs::write("metal_metrics.json", json).map_err(|e| format!("write metal_metrics.json: {e}"))?;
  println!("==> Saved metal_metrics.json");
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl v0.6.0 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use crate::games::{BoardGame, Connect4, Othello6x6, Rng};
  use crate::mcts::{ArenaMcts, MctsConfig};

  #[test]
  fn connect4_detects_diagonal_win_and_symmetry() -> Result<(), String> {
    let mut g = Connect4::new();
    // Build a P1 (X) rising diagonal at (5,0), (4,1), (3,2), (2,3)
    for col in [0usize, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3] {
      g.apply_action(col)?;
    }
    // After P1 completes diagonal, it is P2's turn so terminal_value_for_current == -1.0
    assert_eq!(g.terminal_value_for_current(), Some(-1.0));

    let g2 = Connect4::new();
    let syms = g2.symmetries(&[0.5, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05]);
    assert_eq!(syms.len(), 2);
    assert!((syms[1].1[6] - 0.5).abs() < 1e-6);
    Ok(())
  }

  #[test]
  fn othello_legal_flips_and_d4_symmetries() -> Result<(), String> {
    let mut g = Othello6x6::new();
    let mask = g.legal_mask();
    let legal_count = mask.iter().filter(|&&ok| ok).count();
    assert_eq!(legal_count, 4);
    assert!(!mask[Othello6x6::PASS_ACTION]);

    let mut pol = vec![0.0f32; Othello6x6::ACTIONS];
    pol[14] = 1.0;
    let syms = g.symmetries(&pol);
    assert_eq!(syms.len(), 8);
    for (_, sp) in &syms {
      let sum: f32 = sp.iter().sum();
      assert!((sum - 1.0).abs() < 1e-6);
    }

    // Play a legal move and verify board stone count increases by 1 (4 -> 5)
    let first_legal =
      mask.iter().position(|&ok| ok).ok_or_else(|| "no legal opening move".to_string())?;
    g.apply_action(first_legal)?;
    let enc = g.encode_canonical();
    let total_stones: f32 = enc[..72].iter().sum();
    assert!((total_stones - 5.0).abs() < 1e-6);
    Ok(())
  }

  #[test]
  fn arena_mcts_finds_forced_winning_move_and_reverts_virtual_loss() -> Result<(), String> {
    let mut g = Connect4::new();
    // P1 places 3 in column 0; P2 places 3 in column 1 -> P1 must win immediately at col 0
    for col in [0usize, 1, 0, 1, 0, 1] {
      g.apply_action(col)?;
    }
    let mut tree = ArenaMcts::new(512);
    let cfg = MctsConfig {
      simulations: 64,
      c_puct: 1.5,
      dirichlet_alpha: 0.3,
      dirichlet_eps: 0.0,
      virtual_loss: 1.0,
      vl_batch_size: 8,
    };
    let mut rng = Rng::from_seed(123);
    let out = tree.search_batched(&g, &cfg, 0.0, false, &mut rng, |boards| {
      let n = boards.len();
      Ok((vec![vec![1.0 / 7.0; 7]; n], vec![0.0; n]))
    })?;
    // Winning column 0 must dominate visits
    let best_col = out
      .visits
      .iter()
      .enumerate()
      .max_by_key(|&(_, v)| v)
      .map(|(i, _)| i)
      .ok_or_else(|| "empty visits".to_string())?;
    assert_eq!(best_col, 0);
    assert_eq!(tree.max_residual_virtual_loss(), 0);
    assert!(out.root_value > 0.55, "expected winning root value > 0.55, got {}", out.root_value);
    Ok(())
  }
}
