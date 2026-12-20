use std::f32::consts::PI;

use burn::module::{Module, ModuleVisitor, Param};
use burn::optim::GradientsParams;
use burn::tensor::activation::log_softmax;
use burn::tensor::{Int, Tensor as BurnTensor};

/// Deterministic `Xoshiro256++` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone)]
pub struct Rng {
  state: [u64; 4],
}

impl Rng {
  pub fn from_seed(mut seed: u64) -> Self {
    let mut state = [0u64; 4];
    for slot in &mut state {
      seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
      let mut z = seed;
      z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
      z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
      *slot = z ^ (z >> 31);
    }
    Self { state }
  }

  #[inline]
  pub fn next_u64(&mut self) -> u64 {
    let result =
      self.state[0].wrapping_add(self.state[3]).rotate_left(23).wrapping_add(self.state[0]);
    let t = self.state[1] << 17;
    self.state[2] ^= self.state[0];
    self.state[3] ^= self.state[1];
    self.state[1] ^= self.state[2];
    self.state[0] ^= self.state[3];
    self.state[2] ^= t;
    self.state[3] = self.state[3].rotate_left(45);
    result
  }

  #[inline]
  pub fn next_f64(&mut self) -> f64 {
    ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
  }

  #[inline]
  pub fn uniform_f64(&mut self, low: f64, high: f64) -> f64 {
    low + (high - low) * self.next_f64()
  }

  /// Samples discrete action index from a probability row slice.
  pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
    let u = self.next_f64() as f32;
    let mut acc = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
      acc += p;
      if u < acc {
        return idx;
      }
    }
    probs.len().saturating_sub(1)
  }
}

/// Numerically stable discrete categorical distribution backed by `log_softmax`.
pub struct CategoricalDist {
  log_probs: BurnTensor<2>,
  probs: BurnTensor<2>,
}

impl CategoricalDist {
  pub fn from_logits(logits: BurnTensor<2>) -> Self {
    let log_probs = log_softmax(logits, 1);
    let probs = log_probs.clone().exp();
    Self { log_probs, probs }
  }

  /// Returns `log pi(a | s)` with shape `[B, 1]`.
  pub fn log_prob(&self, actions: BurnTensor<2, Int>) -> BurnTensor<2> {
    self.log_probs.clone().gather(1, actions)
  }

  /// Returns Shannon entropy `-sum_a p_a log p_a` with shape `[B, 1]`.
  pub fn entropy(&self) -> BurnTensor<2> {
    -(self.probs.clone() * self.log_probs.clone()).sum_dim(1)
  }

  /// Returns probabilities `[B, A]` as flat `Vec<f32>` for host-side categorical sampling.
  pub fn probs_vec(&self) -> Result<Vec<f32>, String> {
    self
      .probs
      .clone()
      .detach()
      .inner()
      .to_data()
      .try_to_vec::<f32>()
      .map_err(|e| format!("categorical probs read: {e:?}"))
  }
}

/// Diagonal Gaussian distribution `N(mean, diag(std^2))` for continuous-action RL.
pub struct DiagGaussianDist {
  mean: BurnTensor<2>,
  log_std: BurnTensor<2>,
  std: BurnTensor<2>,
}

impl DiagGaussianDist {
  pub fn new(mean: BurnTensor<2>, log_std: BurnTensor<2>) -> Self {
    let clamped = log_std.clamp(-5.0, 2.0);
    let std = clamped.clone().exp();
    Self { mean, log_std: clamped, std }
  }

  /// Returns joint log probability summed across action dims, shape `[B, 1]`.
  pub fn log_prob(&self, actions: BurnTensor<2>) -> BurnTensor<2> {
    let z = (actions - self.mean.clone()) / self.std.clone();
    let log_2pi = (2.0 * PI).ln();
    let per_dim = (z.clone() * z + self.log_std.clone() * 2.0 + log_2pi) * (-0.5);
    per_dim.sum_dim(1)
  }

  /// Returns differential entropy summed across action dims, shape `[B, 1]`.
  pub fn entropy(&self) -> BurnTensor<2> {
    let c = 0.5 + 0.5 * (2.0 * PI).ln();
    (self.log_std.clone() + c).sum_dim(1)
  }
}

struct GlobalNormVisitor<'a> {
  grads: &'a GradientsParams,
  sum_sq: f64,
  err: Option<String>,
}

impl ModuleVisitor for GlobalNormVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    if self.err.is_some() {
      return;
    }
    if let Some(g) = self.grads.get::<D>(param.id) {
      match g.powf_scalar(2.0).sum().to_data().try_to_vec::<f32>() {
        Ok(v) => {
          if let Some(&sq) = v.first() {
            self.sum_sq += sq as f64;
          }
        }
        Err(e) => {
          self.err = Some(format!("grad norm read: {e:?}"));
        }
      }
    }
  }
}

struct GradScaleVisitor<'a> {
  grads: &'a mut GradientsParams,
  scale: f32,
}

impl ModuleVisitor for GradScaleVisitor<'_> {
  fn visit_float<const D: usize>(&mut self, param: &Param<BurnTensor<D>>) {
    if let Some(g) = self.grads.remove::<D>(param.id) {
      self.grads.register::<D>(param.id, g * self.scale);
    }
  }
}

/// True global L2 gradient norm clipping matching `torch.nn.utils.clip_grad_norm_(params, max_norm)`.
///
/// Unlike Burn 0.22's built-in `GradientClippingConfig::Norm` (which clips each parameter tensor
/// independently), this scales all gradients by one shared scalar `min(1, max_norm / (norm + 1e-6))`,
/// strictly preserving the gradient direction across Actor and Critic layers.
pub fn clip_global_grad_norm<M: Module>(
  module: &M,
  grads: &mut GradientsParams,
  max_norm: f32,
) -> Result<f32, String> {
  let mut norm_visitor = GlobalNormVisitor { grads, sum_sq: 0.0, err: None };
  module.visit(&mut norm_visitor);
  if let Some(e) = norm_visitor.err {
    return Err(e);
  }
  let total_norm = (norm_visitor.sum_sq as f32).sqrt();
  let clip_coef = max_norm / (total_norm + 1e-6);
  if clip_coef < 1.0 {
    let mut scaler = GradScaleVisitor { grads, scale: clip_coef };
    module.visit(&mut scaler);
  }
  Ok(total_norm)
}
