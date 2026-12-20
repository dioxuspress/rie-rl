use std::any::Any;
use std::collections::HashMap;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::nn::{Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::tensor::activation::relu;
use burn::tensor::{Device as BurnDevice, Int, Tensor as BurnTensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::replay::{DiscreteEnv, ReplayBatch, Rng, SoaReplayBuffer};

/// Flexible Q-Network supporting both Standard DQN (`dueling = false`) and
/// Dueling DQN (`dueling = true`, Wang et al. 2016: `Q(s,a) = V(s) + (A(s,a) - mean(A))`).
#[derive(Module, Debug)]
pub struct QNetwork {
  fc1: Linear,
  fc2: Linear,
  val_head: Linear,
  adv_head: Linear,
  dueling: bool,
}

impl QNetwork {
  pub fn new(
    obs_dim: usize,
    hidden: usize,
    num_actions: usize,
    dueling: bool,
    device: &BurnDevice,
  ) -> Self {
    Self {
      fc1: LinearConfig::new(obs_dim, hidden).init(device),
      fc2: LinearConfig::new(hidden, hidden).init(device),
      val_head: LinearConfig::new(hidden, 1).init(device),
      adv_head: LinearConfig::new(hidden, num_actions).init(device),
      dueling,
    }
  }

  /// Deterministic parameter initializer matching `verify_pytorch.py` (with PyTorch `[out, in]`
  /// transposed to Burn `[in, out]` layout).
  pub fn from_deterministic(
    obs_dim: usize,
    hidden: usize,
    num_actions: usize,
    dueling: bool,
    phase: f64,
    device: &BurnDevice,
  ) -> Self {
    let mut net = Self::new(obs_dim, hidden, num_actions, dueling, device);
    net.fc1 = set_linear_det(net.fc1, obs_dim, hidden, 0.25, phase + 0.1, device);
    net.fc2 = set_linear_det(net.fc2, hidden, hidden, 0.20, phase + 1.3, device);
    net.val_head = set_linear_det(net.val_head, hidden, 1, 0.15, phase + 2.7, device);
    net.adv_head = set_linear_det(net.adv_head, hidden, num_actions, 0.15, phase + 3.9, device);
    net
  }

  pub fn forward(&self, x: BurnTensor<2>) -> BurnTensor<2> {
    let h = relu(self.fc1.forward(x));
    let h = relu(self.fc2.forward(h));
    if self.dueling {
      let v = self.val_head.forward(h.clone());
      let a = self.adv_head.forward(h);
      let a_mean = a.clone().mean_dim(1);
      v + (a - a_mean)
    } else {
      self.adv_head.forward(h)
    }
  }

  pub fn export_pytorch_weights(&self) -> Result<HashMap<String, Vec<f32>>, String> {
    let mut out = HashMap::new();
    export_linear(&self.fc1, "fc1", &mut out)?;
    export_linear(&self.fc2, "fc2", &mut out)?;
    export_linear(&self.val_head, "val_head", &mut out)?;
    export_linear(&self.adv_head, "adv_head", &mut out)?;
    Ok(out)
  }
}

fn det_vec(len: usize, scale: f64, freq: f64, phase: f64) -> Vec<f32> {
  (0..len).map(|k| (scale * (phase + (k + 1) as f64 * freq).sin()) as f32).collect()
}

/// Transposes a row-major `[rows, cols]` matrix into `[cols, rows]`.
pub fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
  if src.len() != rows * cols {
    return Err(format!("transpose_2d len {} != {}*{}", src.len(), rows, cols));
  }
  let mut dst = vec![0.0f32; rows * cols];
  for r in 0..rows {
    for c in 0..cols {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
  Ok(dst)
}

fn set_linear_det(
  mut layer: Linear,
  in_f: usize,
  out_f: usize,
  scale: f64,
  phase: f64,
  device: &BurnDevice,
) -> Linear {
  // Generate in PyTorch [out_f, in_f] order, then transpose to Burn [in_f, out_f].
  let w_pt = det_vec(out_f * in_f, scale, 0.137, phase);
  let w_burn = transpose_2d(&w_pt, out_f, in_f).unwrap_or_default();
  let b = det_vec(out_f, scale * 0.25, 0.271, phase + 0.5);
  layer.weight = Param::initialized(
    layer.weight.id,
    BurnTensor::<2>::from_data(TensorData::new(w_burn, [in_f, out_f]), device).require_grad(),
  );
  if let Some(bias) = layer.bias.take() {
    layer.bias = Some(Param::initialized(
      bias.id,
      BurnTensor::<1>::from_data(TensorData::new(b, [out_f]), device).require_grad(),
    ));
  }
  layer
}

fn export_linear(
  layer: &Linear,
  prefix: &str,
  out: &mut HashMap<String, Vec<f32>>,
) -> Result<(), String> {
  let dims = layer.weight.val().dims();
  let raw_w = layer
    .weight
    .val()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("{prefix}.weight to_vec: {e:?}"))?;
  out.insert(format!("{prefix}.weight"), transpose_2d(&raw_w, dims[0], dims[1])?);
  if let Some(bias) = &layer.bias {
    let raw_b = bias
      .val()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("{prefix}.bias to_vec: {e:?}"))?;
    out.insert(format!("{prefix}.bias"), raw_b);
  }
  Ok(())
}

/// Collects detached on-device float parameter tensors in deterministic module traversal order.
struct DetachedParamCollector {
  tensors: Vec<Box<dyn Any>>,
}

impl ModuleVisitor for DetachedParamCollector {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    // `.detach()` strips Autodiff graph links while keeping data 100% on GPU/CPU device.
    self.tensors.push(Box::new(param.val().detach()));
  }
}

/// Applies `target <- (1 - tau) * target + tau * online` completely on-device via `ModuleMapper`,
/// ensuring target weights never accumulate Autodiff graph edges.
struct PolyakMapper {
  online_tensors: Vec<Box<dyn Any>>,
  cursor: usize,
  tau: f32,
  mismatches: usize,
}

impl ModuleMapper for PolyakMapper {
  fn map_float<const D: usize>(&mut self, param: Param<BurnTensor<D>>) -> Param<BurnTensor<D>> {
    let Some(boxed) = self.online_tensors.get(self.cursor) else {
      self.mismatches += 1;
      return param;
    };
    self.cursor += 1;
    let Some(online) = boxed.downcast_ref::<BurnTensor<D>>() else {
      self.mismatches += 1;
      return param;
    };
    let target_detached = param.val().detach();
    let blended = if (self.tau - 1.0).abs() < 1e-7 {
      online.clone()
    } else {
      target_detached * (1.0 - self.tau) + online.clone() * self.tau
    };
    Param::initialized(param.id, blended)
  }
}

/// Generic on-device Polyak soft target update (`tau = 1.0` equals hard copy).
pub fn polyak_update<M: Module>(online: &M, target: M, tau: f32) -> Result<M, String> {
  let mut collector = DetachedParamCollector { tensors: Vec::new() };
  online.visit(&mut collector);
  let expected = collector.tensors.len();
  let mut mapper =
    PolyakMapper { online_tensors: collector.tensors, cursor: 0, tau, mismatches: 0 };
  let updated = target.map(&mut mapper);
  if mapper.mismatches > 0 || mapper.cursor != expected {
    return Err(format!(
      "polyak_update parameter mismatch: cursor={} expected={} mismatches={}",
      mapper.cursor, expected, mapper.mismatches
    ));
  }
  Ok(updated)
}

#[derive(Debug, Clone, Copy)]
pub struct DqnHyperparams {
  pub double_dqn: bool,
  pub dueling: bool,
  pub prioritized: bool,
  pub gamma: f32,
  pub lr: f64,
  pub tau: f32,
  pub batch_size: usize,
  pub hidden: usize,
}

/// Performs one Double/Standard DQN gradient step with weighted Huber (Smooth-L1, beta=1.0) loss.
/// Returns `(updated_online, loss_scalar, mean_q_pred, abs_td_errors)`.
pub fn dqn_train_step(
  online: QNetwork,
  target: &QNetwork,
  optimizer: &mut ModuleOptimizer,
  batch: &ReplayBatch,
  obs_dim: usize,
  hp: DqnHyperparams,
  device: &BurnDevice,
) -> Result<(QNetwork, f32, f32, Vec<f32>), String> {
  let b = batch.actions.len();
  let obs = BurnTensor::<2>::from_data(TensorData::new(batch.obs.clone(), [b, obs_dim]), device);
  let next_obs =
    BurnTensor::<2>::from_data(TensorData::new(batch.next_obs.clone(), [b, obs_dim]), device);
  let actions =
    BurnTensor::<2, Int>::from_data(TensorData::new(batch.actions.clone(), [b, 1]), device);
  let rewards = BurnTensor::<2>::from_data(TensorData::new(batch.rewards.clone(), [b, 1]), device);
  let terminated =
    BurnTensor::<2>::from_data(TensorData::new(batch.terminated.clone(), [b, 1]), device);
  let is_weights =
    BurnTensor::<2>::from_data(TensorData::new(batch.is_weights.clone(), [b, 1]), device);

  // 1. Current Q(s, a) with Autodiff active
  let q_all = online.forward(obs);
  let q_pred = q_all.gather(1, actions);

  // 2. Bootstrapped TD target strictly detached from Autodiff graph
  let next_q_target = target.forward(next_obs.clone()).detach();
  let next_q_val = if hp.double_dqn {
    // Double DQN: select argmax with online net (detached), evaluate with target net
    let next_actions = online.forward(next_obs).detach().argmax(1);
    next_q_target.gather(1, next_actions)
  } else {
    next_q_target.max_dim(1)
  };
  let not_done = BurnTensor::<2>::ones([b, 1], device) - terminated;
  let td_target = (rewards + not_done * next_q_val * hp.gamma).detach();

  // 3. Weighted Smooth-L1 (Huber, beta=1.0) loss
  let td_err = q_pred.clone() - td_target;
  let abs_err = td_err.abs();
  let quad = abs_err.clone().clamp_max(1.0);
  let linear = abs_err.clone() - quad.clone();
  let huber = quad.clone() * quad * 0.5 + linear;
  let loss = (huber * is_weights).mean();

  let loss_val =
    loss.clone().inner().to_data().try_to_vec::<f32>().map_err(|e| format!("read loss: {e:?}"))?[0];
  let mean_q = q_pred
    .detach()
    .mean()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("read mean_q: {e:?}"))?[0];
  let abs_td_vec = abs_err
    .detach()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("read abs_td: {e:?}"))?;

  let grads = loss.backward();
  let grads_params = GradientsParams::from_grads(grads, &online);
  let updated = optimizer.step(hp.lr, online, grads_params);

  Ok((updated, loss_val, mean_q, abs_td_vec))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParitySnapshot {
  pub loss: f32,
  pub mean_q_pred: f32,
  pub abs_td_errors: Vec<f32>,
  pub post_adam_online_checksums: HashMap<String, f64>,
  pub post_polyak_target_checksums: HashMap<String, f64>,
  pub post_adam_fc1_weight_first8: Vec<f32>,
  pub post_polyak_fc1_weight_first8: Vec<f32>,
}

fn checksum_map(weights: &HashMap<String, Vec<f32>>) -> HashMap<String, f64> {
  weights
    .iter()
    .map(|(k, v)| {
      let s: f64 = v.iter().enumerate().map(|(i, &x)| (x as f64) * ((i % 7 + 1) as f64)).sum();
      (k.clone(), s)
    })
    .collect()
}

/// Deterministic 1-step Double + Dueling + PER DQN parity snapshot compared against `verify_pytorch.py`.
pub fn run_deterministic_dqn_parity(device: &BurnDevice) -> Result<ParitySnapshot, String> {
  let obs_dim = 4;
  let hidden = 16;
  let num_actions = 2;
  let batch_size = 8;

  let online = QNetwork::from_deterministic(obs_dim, hidden, num_actions, true, 0.0, device);
  let target = QNetwork::from_deterministic(obs_dim, hidden, num_actions, true, 10.0, device);

  // PyTorch Adam defaults to eps=1e-8 (Burn 0.22 AdamConfig defaults to 1e-5 — set explicitly!).
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-8).init();

  let obs = det_vec(batch_size * obs_dim, 0.8, 0.31, 0.2);
  let next_obs = det_vec(batch_size * obs_dim, 0.8, 0.37, 1.1);
  let actions: Vec<i32> = (0..batch_size).map(|i| (i % num_actions) as i32).collect();
  let rewards: Vec<f32> = (0..batch_size).map(|i| 0.5 + 0.1 * (i as f32)).collect();
  let terminated: Vec<f32> = (0..batch_size).map(|i| if i == 5 { 1.0 } else { 0.0 }).collect();
  let is_weights: Vec<f32> = (0..batch_size).map(|i| 0.65 + 0.05 * (i as f32)).collect();

  let batch = ReplayBatch {
    indices: (0..batch_size).collect(),
    obs,
    next_obs,
    actions,
    rewards,
    terminated,
    is_weights,
  };
  let hp = DqnHyperparams {
    double_dqn: true,
    dueling: true,
    prioritized: true,
    gamma: 0.99,
    lr: 1e-3,
    tau: 0.05,
    batch_size,
    hidden,
  };

  let (online_after, loss, mean_q, abs_td) =
    dqn_train_step(online, &target, &mut opt, &batch, obs_dim, hp, device)?;
  let target_after = polyak_update(&online_after, target, hp.tau)?;

  let w_online = online_after.export_pytorch_weights()?;
  let w_target = target_after.export_pytorch_weights()?;
  let online_first8 =
    w_online.get("fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default();
  let target_first8 =
    w_target.get("fc1.weight").map(|v| v.iter().take(8).copied().collect()).unwrap_or_default();

  Ok(ParitySnapshot {
    loss,
    mean_q_pred: mean_q,
    abs_td_errors: abs_td,
    post_adam_online_checksums: checksum_map(&w_online),
    post_polyak_target_checksums: checksum_map(&w_target),
    post_adam_fc1_weight_first8: online_first8,
    post_polyak_fc1_weight_first8: target_first8,
  })
}

/// Selects greedy action from a single observation slice using a non-autodiff tensor pass.
pub fn select_greedy_action(
  net: &QNetwork,
  obs: &[f32],
  device: &BurnDevice,
) -> Result<(usize, f32), String> {
  let t = BurnTensor::<2>::from_data(TensorData::new(obs.to_vec(), [1, obs.len()]), device);
  let q_vals = net
    .forward(t)
    .detach()
    .inner()
    .to_data()
    .try_to_vec::<f32>()
    .map_err(|e| format!("greedy q read: {e:?}"))?;
  let mut best_a = 0usize;
  let mut best_q = f32::NEG_INFINITY;
  for (a, &q) in q_vals.iter().enumerate() {
    if q > best_q {
      best_q = q;
      best_a = a;
    }
  }
  Ok((best_a, best_q))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingCurvePoint {
  pub step: usize,
  pub eval_mean_return: f32,
  pub mean_q_pred: f32,
  pub mean_loss: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DqnRunReport {
  pub name: String,
  pub env_name: String,
  pub total_steps: usize,
  pub elapsed_sec: f64,
  pub steps_per_sec: f64,
  pub final_eval_return: f32,
  pub peak_eval_return: f32,
  pub final_mean_q: f32,
  pub curve: Vec<TrainingCurvePoint>,
}

/// Generic training loop for discrete-action environments (used for CartPole & LunarLander).
#[allow(clippy::too_many_arguments)]
pub fn train_dqn_generic<E, EvalFn>(
  name: &str,
  env_name: &str,
  obs_dim: usize,
  num_actions: usize,
  hp: DqnHyperparams,
  total_steps: usize,
  warmup_steps: usize,
  train_freq: usize,
  eval_every: usize,
  seed: u64,
  device: &BurnDevice,
  env: &mut E,
  mut eval_fn: EvalFn,
) -> Result<DqnRunReport, String>
where
  E: DiscreteEnv,
  EvalFn: FnMut(&QNetwork) -> Result<f32, String>,
{
  let t0 = std::time::Instant::now();
  let mut rng = Rng::from_seed(seed);
  let mut online = QNetwork::new(obs_dim, hp.hidden, num_actions, hp.dueling, device);
  let mut target = polyak_update(
    &online,
    QNetwork::new(obs_dim, hp.hidden, num_actions, hp.dueling, device),
    1.0,
  )?;
  let mut opt = AdamConfig::new().with_beta_1(0.9).with_beta_2(0.999).with_epsilon(1e-8).init();
  let mut buf = SoaReplayBuffer::new(20_000, obs_dim, hp.prioritized, 0.6);

  let mut obs = env.reset_vec();
  let mut curve = Vec::new();
  let mut loss_acc = 0.0f32;
  let mut q_acc = 0.0f32;
  let mut updates = 0usize;
  let mut peak_eval = f32::NEG_INFINITY;

  for step in 1..=total_steps {
    let frac = (step as f64 / (total_steps as f64 * 0.65)).min(1.0);
    let eps = 1.0 - frac * 0.95; // 1.0 -> 0.05
    let action = if step <= warmup_steps || rng.next_f64() < eps {
      rng.gen_range_usize(num_actions)
    } else {
      select_greedy_action(&online, &obs, device)?.0
    };

    let (next_obs, reward, terminated, truncated) = env.step_vec(action);
    buf.push(&obs, action, reward, &next_obs, terminated);
    obs = if terminated || truncated { env.reset_vec() } else { next_obs };

    if step > warmup_steps && step % train_freq == 0 && buf.len() >= hp.batch_size {
      let beta = 0.4 + 0.6 * (step as f64 / total_steps as f64);
      let batch = buf.sample(hp.batch_size, beta, &mut rng)?;
      let (new_online, loss, mean_q, abs_td) =
        dqn_train_step(online, &target, &mut opt, &batch, obs_dim, hp, device)?;
      online = new_online;
      buf.update_priorities(&batch.indices, &abs_td);
      target = polyak_update(&online, target, hp.tau)?;
      loss_acc += loss;
      q_acc += mean_q;
      updates += 1;
    }

    if step % eval_every == 0 || step == total_steps {
      let eval_ret = eval_fn(&online)?;
      if eval_ret > peak_eval {
        peak_eval = eval_ret;
      }
      let mean_loss = if updates > 0 { loss_acc / updates as f32 } else { 0.0 };
      let mean_q = if updates > 0 { q_acc / updates as f32 } else { 0.0 };
      curve.push(TrainingCurvePoint {
        step,
        eval_mean_return: eval_ret,
        mean_q_pred: mean_q,
        mean_loss,
      });
      loss_acc = 0.0;
      q_acc = 0.0;
      updates = 0;
    }
  }

  let elapsed = t0.elapsed().as_secs_f64();
  let final_eval = curve.last().map(|c| c.eval_mean_return).unwrap_or(0.0);
  let final_q = curve.last().map(|c| c.mean_q_pred).unwrap_or(0.0);
  Ok(DqnRunReport {
    name: name.to_string(),
    env_name: env_name.to_string(),
    total_steps,
    elapsed_sec: elapsed,
    steps_per_sec: total_steps as f64 / elapsed.max(1e-9),
    final_eval_return: final_eval,
    peak_eval_return: peak_eval,
    final_mean_q: final_q,
    curve,
  })
}
