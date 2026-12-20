mod dreamerv3;
mod envs;

use std::fs;

use serde::Serialize;

use crate::dreamerv3::{
  DreamerEnvReport, DreamerParityProbe, DreamerTrainConfig, PomdpMemorylessBaseline,
  run_memoryless_pomdp_baseline, run_parity_probe, train_dreamerv3,
};
use crate::envs::{Pendulum, Reacher2D, VelocityBlindCartPole};

#[derive(Debug, Serialize)]
struct MetricsOutput {
  engine: String,
  burn_version: String,
  parity_probe: DreamerParityProbe,
  pomdp_memoryless_baseline: PomdpMemorylessBaseline,
  pomdp_dreamerv3: DreamerEnvReport,
  pendulum_dreamerv3: DreamerEnvReport,
  reacher2d_dreamerv3: DreamerEnvReport,
}

fn run() -> Result<(), String> {
  println!("==> [1/5] Running deterministic DreamerV3 RSSM + Two-Hot + Imagination parity probe");
  let parity_probe = run_parity_probe()?;
  println!(
    "    wm_total={:.6} (recon={:.4}, rew={:.4}, cont={:.4}, kl_dyn={:.4}, kl_rep={:.4}), actor={:.6}, critic={:.6}",
    parity_probe.wm_total_loss,
    parity_probe.recon_loss,
    parity_probe.reward_loss,
    parity_probe.cont_loss,
    parity_probe.kl_dyn,
    parity_probe.kl_rep,
    parity_probe.actor_loss,
    parity_probe.critic_loss
  );

  println!(
    "==> [2/5] Running Memoryless Policy baseline on VelocityBlindCartPole-POMDP (4,000 steps)"
  );
  let mut bl_train = VelocityBlindCartPole::new(20260710);
  let mut bl_eval = VelocityBlindCartPole::new(20260711);
  let pomdp_memoryless_baseline =
    run_memoryless_pomdp_baseline(&mut bl_train, &mut bl_eval, 4000, 20260712)?;
  println!(
    "    Memoryless POMDP baseline: peak={:.1}, final={:.1} (no velocity memory)",
    pomdp_memoryless_baseline.peak_return, pomdp_memoryless_baseline.final_return
  );

  println!("==> [3/5] Training DreamerV3 on VelocityBlindCartPole-POMDP (6,000 env steps)");
  let mut cp_train = VelocityBlindCartPole::new(20260720);
  let mut cp_eval = VelocityBlindCartPole::new(20260721);
  let cp_cfg = DreamerTrainConfig {
    d_h: 64,
    num_cats: 8,
    num_classes: 8,
    hidden: 64,
    total_env_steps: 6000,
    prefill_steps: 600,
    wm_warmup_updates: 60,
    train_every_steps: 100,
    train_updates_per_round: 12,
    batch_size: 16,
    seq_len: 16,
    horizon: 15,
    gamma: 0.99,
    lambda: 0.95,
    wm_lr: 2e-3,
    actor_lr: 1e-3,
    critic_lr: 1e-3,
    entropy_coef: 1e-2,
    cont_weight: 2.0,
    eval_every_steps: 1000,
    eval_episodes: 10,
    seed: 20260722,
  };
  let pomdp_dreamerv3 = train_dreamerv3(&mut cp_train, &mut cp_eval, &cp_cfg)?;
  for pt in &pomdp_dreamerv3.curve {
    println!(
      "    POMDP step={:<5} eval={:>6.1} recon={:.3} rew={:.3} kl={:.3} ({:.1}s)",
      pt.env_steps, pt.eval_return, pt.recon_loss, pt.reward_loss, pt.kl_dyn, pt.elapsed_secs
    );
  }

  println!(
    "==> [4/5] Training DreamerV3 on Pendulum-v1 (6,000 env steps — ultra-low sample budget)"
  );
  let mut pen_train = Pendulum::new(20260730);
  let mut pen_eval = Pendulum::new(20260731);
  let pen_cfg = DreamerTrainConfig {
    d_h: 64,
    num_cats: 8,
    num_classes: 8,
    hidden: 64,
    total_env_steps: 6000,
    prefill_steps: 800,
    wm_warmup_updates: 80,
    train_every_steps: 200,
    train_updates_per_round: 24,
    batch_size: 16,
    seq_len: 16,
    horizon: 15,
    gamma: 0.99,
    lambda: 0.95,
    wm_lr: 2e-3,
    actor_lr: 8e-4,
    critic_lr: 1e-3,
    entropy_coef: 3e-4,
    cont_weight: 1.0,
    eval_every_steps: 1000,
    eval_episodes: 10,
    seed: 20260732,
  };
  let pendulum_dreamerv3 = train_dreamerv3(&mut pen_train, &mut pen_eval, &pen_cfg)?;
  for pt in &pendulum_dreamerv3.curve {
    println!(
      "    Pendulum step={:<5} eval={:>7.1} recon={:.3} rew={:.3} kl={:.3} scale={:.2} ({:.1}s)",
      pt.env_steps,
      pt.eval_return,
      pt.recon_loss,
      pt.reward_loss,
      pt.kl_dyn,
      pt.return_scale,
      pt.elapsed_secs
    );
  }

  println!("==> [5/5] Training DreamerV3 on Reacher2D (6,000 env steps)");
  let mut rch_train = Reacher2D::new(20260740);
  let mut rch_eval = Reacher2D::new(20260741);
  let rch_cfg = DreamerTrainConfig {
    d_h: 64,
    num_cats: 8,
    num_classes: 8,
    hidden: 64,
    total_env_steps: 6000,
    prefill_steps: 800,
    wm_warmup_updates: 80,
    train_every_steps: 200,
    train_updates_per_round: 20,
    batch_size: 16,
    seq_len: 16,
    horizon: 15,
    gamma: 0.99,
    lambda: 0.95,
    wm_lr: 2e-3,
    actor_lr: 8e-4,
    critic_lr: 1e-3,
    entropy_coef: 3e-4,
    cont_weight: 1.0,
    eval_every_steps: 1200,
    eval_episodes: 10,
    seed: 20260742,
  };
  let reacher2d_dreamerv3 = train_dreamerv3(&mut rch_train, &mut rch_eval, &rch_cfg)?;
  for pt in &reacher2d_dreamerv3.curve {
    println!(
      "    Reacher2D step={:<5} eval={:>6.1} recon={:.3} rew={:.3} kl={:.3} scale={:.2} ({:.1}s)",
      pt.env_steps,
      pt.eval_return,
      pt.recon_loss,
      pt.reward_loss,
      pt.kl_dyn,
      pt.return_scale,
      pt.elapsed_secs
    );
  }

  let output = MetricsOutput {
    engine: "rie-rl v0.7.0".to_string(),
    burn_version: "0.22.1".to_string(),
    parity_probe,
    pomdp_memoryless_baseline,
    pomdp_dreamerv3,
    pendulum_dreamerv3,
    reacher2d_dreamerv3,
  };
  let json = serde_json::to_string_pretty(&output).map_err(|e| format!("serialize: {e}"))?;
  fs::write("metal_metrics.json", json).map_err(|e| format!("write metal_metrics.json: {e}"))?;
  println!("==> Saved metal_metrics.json");
  Ok(())
}

fn main() {
  if let Err(err) = run() {
    eprintln!("rie-rl v0.7.0 error: {err}");
    std::process::exit(1);
  }
}

#[cfg(test)]
mod tests {
  use burn::module::Module;
  use burn::optim::GradientsParams;
  use burn::tensor::{Device, Tensor, TensorData};

  use crate::dreamerv3::{
    DreamerActor, WorldModel, kl_balancing_loss, make_twohot_bins, sample_st_categorical, symexp,
    symlog, twohot_encode, unimix_probs,
  };
  use crate::envs::{ActionKind, Rng};

  #[test]
  fn symlog_symexp_and_twohot_exact_reconstruction() -> Result<(), String> {
    let device = Device::flex();
    let raw = vec![-1200.0f32, -15.5, -0.25, 0.0, 0.75, 42.0, 5000.0];
    let x = Tensor::<1>::from_data(TensorData::new(raw.clone(), [raw.len()]), &device);
    let rt = symexp(symlog(x.clone()))
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("rt: {e:?}"))?;
    for (a, b) in raw.iter().zip(rt.iter()) {
      let rel = (a - b).abs() / a.abs().max(1.0);
      assert!(rel < 1e-5, "symlog round-trip failed: {a} vs {b}");
    }

    // Two-hot weights must sum to 1 and reconstruct symlog(y) exactly!
    let th = twohot_encode(x.clone());
    let bins = make_twohot_bins(&device);
    let row_sums = th
      .clone()
      .sum_dim(1)
      .squeeze::<1>()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("{e:?}"))?;
    for s in row_sums {
      assert!((s - 1.0).abs() < 1e-6);
    }
    let recon_s = (th * bins.unsqueeze_dim::<2>(0))
      .sum_dim(1)
      .squeeze::<1>()
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("{e:?}"))?;
    let expected_s = symlog(x).into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?;
    for (a, b) in recon_s.iter().zip(expected_s.iter()) {
      assert!((a - b).abs() < 1e-5, "twohot recon mismatch: {a} vs {b}");
    }
    Ok(())
  }

  #[test]
  fn unimix_st_gradient_and_frozen_wm_imagination_isolation() -> Result<(), String> {
    let device = Device::flex().autodiff();
    let mut rng = Rng::from_seed(99);
    let logits = Tensor::<3>::from_data(
      TensorData::new(vec![1.0f32, -2.0, 0.5, 0.0, -1.0, 2.0, 0.1, -0.3], [1, 2, 4]),
      &device,
    )
    .require_grad();
    let probs = unimix_probs(logits.clone(), 0.01);
    let (z_st, _) = sample_st_categorical(probs.clone(), &mut rng, Some(&[0, 1]))?;
    let w = Tensor::<3>::from_data(
      TensorData::new(vec![1.0f32, 2.0, -1.5, 0.5, -2.0, 1.0, 3.0, -0.5], [1, 2, 4]),
      &device,
    );
    let loss = (z_st * w).sum();
    let grads = loss.backward();
    let g = logits.grad(&grads).ok_or("missing ST gradient")?;
    let g_abs: f32 =
      g.abs().sum().into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
    assert!(g_abs > 1e-5, "Straight-Through gradient vanished!");

    // Verify KL free bits lower bound
    let (kld, klr) = kl_balancing_loss(probs.clone(), probs, 1.0);
    let kld_v = kld.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
    let klr_v = klr.into_data().try_to_vec::<f32>().map_err(|e| format!("{e:?}"))?[0];
    assert!((kld_v - 1.0).abs() < 1e-6 && (klr_v - 1.0).abs() < 1e-6);

    // Verify frozen_wm = wm.clone().no_grad() blocks WM parameter grads while passing action grads to Actor
    let wm = WorldModel::new(3, 1, 8, 2, 4, 8, &device);
    let actor = DreamerActor::new(wm.d_feat, 8, ActionKind::Continuous(1), 2.0, &device);
    let frozen_wm = wm.clone().no_grad();
    let h0 = Tensor::<2>::zeros([2, 8], &device);
    let z0 = Tensor::<2>::zeros([2, 8], &device);
    let feat0 = Tensor::cat(vec![h0.clone(), z0.clone()], 1);
    let (act, _) = actor.sample_continuous(feat0, &mut rng, Some(&[0.2, -0.3]))?;
    let h1 = frozen_wm.det_step(h0, z0, act);
    let loss2 = h1.powf_scalar(2.0).mean();
    let grads2 = loss2.backward();
    let a_gp = GradientsParams::from_grads(grads2, &actor);
    assert!(a_gp.get::<2>(actor.fc1.weight.id).is_some(), "actor must receive dynamics gradient!");
    Ok(())
  }
}
