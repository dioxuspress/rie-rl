//! Pure-Rust zero-allocation MLP inference engine matching `#![no_std]` WASM codegen semantics.

use std::fmt;

use crate::loader::{Activation, PolicyModel};

/// Full-domain `no_std`-compatible `tanh` using range reduction (`u = x / 8`) + `[7/6]` Padé
/// approximant + 3 double-angle steps.
///
/// Achieves `<= 2e-7` absolute error across `(-inf, +inf)` against `f32::tanh` / `torch.tanh`
/// with zero `libm` dependency.
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
  if x >= 10.0 {
    return 1.0;
  }
  if x <= -10.0 {
    return -1.0;
  }
  let u = f64::from(x) * 0.125;
  let u2 = u * u;
  let num = u * (135_135.0 + u2 * (17_325.0 + u2 * (378.0 + u2)));
  let den = 135_135.0 + u2 * (62_370.0 + u2 * (3_150.0 + u2 * 28.0));
  let mut t = num / den;
  // 3x double-angle: tanh(2z) = 2*tanh(z) / (1 + tanh(z)^2)
  t = (2.0 * t) / (1.0 + t * t);
  t = (2.0 * t) / (1.0 + t * t);
  t = (2.0 * t) / (1.0 + t * t);
  (t as f32).clamp(-1.0, 1.0)
}

#[inline]
fn apply_activation(x: f32, act: Activation) -> f32 {
  match act {
    Activation::Tanh => fast_tanh(x),
    Activation::Relu => x.max(0.0),
  }
}

/// Errors returned by zero-allocation inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
  InputDimMismatch { expected: usize, found: usize },
  OutputBufferTooSmall { expected: usize, found: usize },
  ScratchBufferTooSmall { expected: usize, found: usize },
  NonFiniteInput { index: usize },
}

impl fmt::Display for RuntimeError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InputDimMismatch { expected, found } => {
        write!(f, "observation dim {found} != model input_dim {expected}")
      }
      Self::OutputBufferTooSmall { expected, found } => {
        write!(f, "output buffer len {found} < model output_dim {expected}")
      }
      Self::ScratchBufferTooSmall { expected, found } => {
        write!(f, "scratch buffer len {found} < max layer width {expected}")
      }
      Self::NonFiniteInput { index } => {
        write!(f, "observation contains NaN or Inf at index {index}")
      }
    }
  }
}

impl std::error::Error for RuntimeError {}

impl PolicyModel {
  /// Executes an arbitrary-depth PyTorch-layout MLP forward pass without heap allocation.
  ///
  /// Uses native `[out_dim, in_dim]` row-major indexing (`w[o * in_dim + i]`) so each output
  /// neuron reads a contiguous cache line from `weight`.
  pub fn forward_into(
    &self,
    obs: &[f32],
    out: &mut [f32],
    buf_a: &mut [f32],
    buf_b: &mut [f32],
  ) -> Result<(), RuntimeError> {
    let input_dim = self.input_dim();
    let output_dim = self.output_dim();
    let max_width = self.max_layer_width();

    if obs.len() != input_dim {
      return Err(RuntimeError::InputDimMismatch { expected: input_dim, found: obs.len() });
    }
    if out.len() < output_dim {
      return Err(RuntimeError::OutputBufferTooSmall { expected: output_dim, found: out.len() });
    }
    if buf_a.len() < max_width || buf_b.len() < max_width {
      return Err(RuntimeError::ScratchBufferTooSmall {
        expected: max_width,
        found: buf_a.len().min(buf_b.len()),
      });
    }

    for (i, &val) in obs.iter().enumerate() {
      if !val.is_finite() {
        return Err(RuntimeError::NonFiniteInput { index: i });
      }
      buf_a[i] = match &self.obs_norm {
        Some(norm) => {
          let standardized = (val - norm.mean[i]) / norm.std[i];
          match norm.clip {
            Some(c) => standardized.clamp(-c, c),
            None => standardized,
          }
        }
        None => val,
      };
    }

    let last_idx = self.layers.len().saturating_sub(1);
    let mut use_a_as_src = true;

    for (layer_idx, layer) in self.layers.iter().enumerate() {
      let is_last = layer_idx == last_idx;
      let (src, dst): (&[f32], &mut [f32]) = if use_a_as_src {
        (&buf_a[..layer.in_dim], &mut buf_b[..layer.out_dim])
      } else {
        (&buf_b[..layer.in_dim], &mut buf_a[..layer.out_dim])
      };

      for (o, slot) in dst.iter_mut().enumerate() {
        let row = &layer.weight[o * layer.in_dim..(o + 1) * layer.in_dim];
        let mut acc = layer.bias[o];
        for (&w, &x) in row.iter().zip(src.iter()) {
          acc += w * x;
        }
        *slot = if is_last { acc } else { apply_activation(acc, self.activation) };
      }

      use_a_as_src = !use_a_as_src;
    }

    let final_slice = if use_a_as_src { &buf_a[..output_dim] } else { &buf_b[..output_dim] };
    out[..output_dim].copy_from_slice(final_slice);
    Ok(())
  }

  /// Convenience allocating wrapper around [`Self::forward_into`].
  pub fn forward(&self, obs: &[f32]) -> Result<Vec<f32>, RuntimeError> {
    let mut out = vec![0.0f32; self.output_dim()];
    let max_w = self.max_layer_width();
    let mut buf_a = vec![0.0f32; max_w];
    let mut buf_b = vec![0.0f32; max_w];
    self.forward_into(obs, &mut out, &mut buf_a, &mut buf_b)?;
    Ok(out)
  }
}

/// Deterministic greedy action selection matching `torch.argmax`.
pub fn argmax(logits: &[f32]) -> Option<usize> {
  let mut best_idx = None;
  let mut best_val = f32::NEG_INFINITY;
  for (idx, &val) in logits.iter().enumerate() {
    if val > best_val || best_idx.is_none() {
      best_val = val;
      best_idx = Some(idx);
    }
  }
  best_idx
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::loader::{LinearLayer, ObsNorm};

  #[test]
  fn fast_tanh_matches_std_tanh_within_2e7_across_entire_domain() {
    let mut max_err = 0.0f32;
    for step in -2000..=2000 {
      let x = (step as f32) * 0.01;
      let err = (fast_tanh(x) - x.tanh()).abs();
      if err > max_err {
        max_err = err;
      }
      assert!(err <= 2e-7, "fast_tanh({x}) err {err} > 2e-7");
    }
    assert_eq!(fast_tanh(25.0), 1.0);
    assert_eq!(fast_tanh(-25.0), -1.0);
    assert!(max_err <= 2e-7);
  }

  #[test]
  fn forward_matches_manual_pytorch_layout_and_obs_norm() -> Result<(), String> {
    let model = PolicyModel {
      layers: vec![
        LinearLayer {
          in_dim: 2,
          out_dim: 2,
          // PyTorch [out=2, in=2]: row0=[0.5, -1.0], row1=[0.25, 0.75]
          weight: vec![0.5, -1.0, 0.25, 0.75],
          bias: vec![0.1, -0.2],
        },
        LinearLayer {
          in_dim: 2,
          out_dim: 2,
          // PyTorch [out=2, in=2]: row0=[1.2, -0.5], row1=[-0.3, 0.8]
          weight: vec![1.2, -0.5, -0.3, 0.8],
          bias: vec![0.05, -0.15],
        },
      ],
      activation: Activation::Tanh,
      obs_norm: Some(ObsNorm { mean: vec![1.0, -2.0], std: vec![2.0, 4.0], clip: Some(10.0) }),
    };

    let obs = [3.0f32, 2.0f32]; // normalized -> [1.0, 1.0]
    let got = model.forward(&obs).map_err(|e| e.to_string())?;

    let h0 = (0.5f32 * 1.0 - 1.0 + 0.1).tanh();
    let h1 = (0.25f32 * 1.0 + 0.75 * 1.0 - 0.2).tanh();
    let expected = [1.2 * h0 - 0.5 * h1 + 0.05, -0.3 * h0 + 0.8 * h1 - 0.15];

    for (g, e) in got.iter().zip(expected.iter()) {
      assert!((g - e).abs() < 1e-6, "got {g} vs expected {e}");
    }
    Ok(())
  }
}
