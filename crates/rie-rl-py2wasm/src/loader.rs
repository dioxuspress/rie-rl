//! Zero-copy PyTorch `.safetensors` MLP loader with strict layout & finiteness validation.
//!
//! Expects native PyTorch `nn.Linear` weight layout `[out_features, in_features]` (row-major),
//! named `layers.{k}.weight` and `layers.{k}.bias` (`k = 0..L`), plus optional input observation
//! normalization tensors `obs_mean` and `obs_std`.

use std::fmt;

use safetensors::{Dtype, SafeTensors};

/// Supported hidden-layer elementwise activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
  Tanh,
  Relu,
}

impl Activation {
  /// Parses `"tanh"` or `"relu"` (case-insensitive).
  pub fn parse(raw: &str) -> Result<Self, LoadError> {
    match raw.trim().to_ascii_lowercase().as_str() {
      "tanh" => Ok(Self::Tanh),
      "relu" => Ok(Self::Relu),
      other => Err(LoadError::UnsupportedActivation(other.to_string())),
    }
  }

  /// Canonical lowercase name.
  pub fn as_str(self) -> &'static str {
    match self {
      Self::Tanh => "tanh",
      Self::Relu => "relu",
    }
  }
}

/// One PyTorch `nn.Linear(in_dim, out_dim)` layer stored in native `[out_dim, in_dim]` layout.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearLayer {
  pub in_dim: usize,
  pub out_dim: usize,
  /// Flat row-major weights of length `out_dim * in_dim`, indexed as `weight[o * in_dim + i]`.
  pub weight: Vec<f32>,
  /// Bias vector of length `out_dim`.
  pub bias: Vec<f32>,
}

/// Optional VecNormalize-style observation standardization (`(obs - mean) / std`).
#[derive(Debug, Clone, PartialEq)]
pub struct ObsNorm {
  pub mean: Vec<f32>,
  pub std: Vec<f32>,
  /// Optional symmetric clip applied after standardization (e.g. `10.0`).
  pub clip: Option<f32>,
}

/// Validated feed-forward MLP policy ready for runtime inference or `#![no_std]` codegen.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyModel {
  pub layers: Vec<LinearLayer>,
  pub activation: Activation,
  pub obs_norm: Option<ObsNorm>,
}

impl PolicyModel {
  /// Input observation dimensionality.
  pub fn input_dim(&self) -> usize {
    self.layers.first().map_or(0, |l| l.in_dim)
  }

  /// Output action logit dimensionality.
  pub fn output_dim(&self) -> usize {
    self.layers.last().map_or(0, |l| l.out_dim)
  }

  /// Maximum width across input and all layer outputs (determines static scratch size).
  pub fn max_layer_width(&self) -> usize {
    let mut max_w = self.input_dim();
    for layer in &self.layers {
      max_w = max_w.max(layer.out_dim);
    }
    max_w
  }

  /// Total trainable float32 parameters (weights + biases, excluding obs_norm stats).
  pub fn total_params(&self) -> usize {
    self.layers.iter().map(|l| l.weight.len() + l.bias.len()).sum()
  }

  /// Human-readable layer topology such as `"4 -> 32 -> 32 -> 2"`.
  pub fn topology_string(&self) -> String {
    let mut dims = Vec::with_capacity(self.layers.len() + 1);
    if let Some(first) = self.layers.first() {
      dims.push(first.in_dim.to_string());
    }
    for layer in &self.layers {
      dims.push(layer.out_dim.to_string());
    }
    dims.join(" -> ")
  }
}

/// Fail-fast validation errors encountered when loading a PyTorch `.safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
  InvalidSafetensors(String),
  MissingTensor(String),
  NoLayersFound,
  UnsupportedDtype { tensor: String, found: String },
  InvalidRank { tensor: String, expected: usize, found: usize },
  EmptyDimension { tensor: String },
  ShapeMismatch { message: String },
  NonFiniteValue { tensor: String, index: usize },
  NonPositiveStd { index: usize },
  InvalidObsNormPair,
  UnsupportedActivation(String),
  InvalidMetadataValue { key: String, value: String },
}

impl fmt::Display for LoadError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::InvalidSafetensors(msg) => write!(f, "invalid safetensors payload: {msg}"),
      Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
      Self::NoLayersFound => {
        write!(f, "no sequential layers found (expected layers.0.weight / layers.0.bias)")
      }
      Self::UnsupportedDtype { tensor, found } => {
        write!(f, "tensor '{tensor}' has dtype {found}; convert weights to float32 (F32) first")
      }
      Self::InvalidRank { tensor, expected, found } => {
        write!(f, "tensor '{tensor}' has rank {found}, expected {expected}")
      }
      Self::EmptyDimension { tensor } => {
        write!(f, "tensor '{tensor}' contains a zero-sized dimension")
      }
      Self::ShapeMismatch { message } => write!(f, "shape mismatch: {message}"),
      Self::NonFiniteValue { tensor, index } => {
        write!(f, "tensor '{tensor}' contains NaN or Inf at flat index {index}")
      }
      Self::NonPositiveStd { index } => {
        write!(f, "tensor 'obs_std' has non-positive value at index {index}")
      }
      Self::InvalidObsNormPair => {
        write!(f, "obs_mean and obs_std must either both be present or both be omitted")
      }
      Self::UnsupportedActivation(act) => {
        write!(f, "unsupported activation '{act}' (expected 'tanh' or 'relu')")
      }
      Self::InvalidMetadataValue { key, value } => {
        write!(f, "invalid metadata '{key}' = '{value}'")
      }
    }
  }
}

impl std::error::Error for LoadError {}

fn decode_f32_tensor(
  tensors: &SafeTensors<'_>,
  name: &str,
) -> Result<(Vec<usize>, Vec<f32>), LoadError> {
  let view = tensors.tensor(name).map_err(|_| LoadError::MissingTensor(name.to_string()))?;
  if view.dtype() != Dtype::F32 {
    return Err(LoadError::UnsupportedDtype {
      tensor: name.to_string(),
      found: format!("{:?}", view.dtype()),
    });
  }
  let shape = view.shape().to_vec();
  if shape.is_empty() || shape.contains(&0) {
    return Err(LoadError::EmptyDimension { tensor: name.to_string() });
  }
  let raw = view.data();
  if !raw.len().is_multiple_of(4) {
    return Err(LoadError::InvalidSafetensors(format!(
      "tensor '{name}' byte length {} is not a multiple of 4",
      raw.len()
    )));
  }
  let expected_elems: usize = shape
    .iter()
    .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    .ok_or_else(|| LoadError::InvalidSafetensors(format!("tensor '{name}' shape overflow")))?;
  if raw.len() / 4 != expected_elems {
    return Err(LoadError::ShapeMismatch {
      message: format!("tensor '{name}' byte count {} does not match shape {:?}", raw.len(), shape),
    });
  }

  let mut values = Vec::with_capacity(expected_elems);
  for (idx, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
    let val = f32::from_le_bytes(*chunk);
    if !val.is_finite() {
      return Err(LoadError::NonFiniteValue { tensor: name.to_string(), index: idx });
    }
    values.push(val);
  }

  Ok((shape, values))
}

/// Parses and validates a PyTorch-layout `.safetensors` MLP checkpoint.
pub fn load_pytorch_safetensors(
  bytes: &[u8],
  activation_override: Option<Activation>,
) -> Result<PolicyModel, LoadError> {
  let (_, metadata) =
    SafeTensors::read_metadata(bytes).map_err(|e| LoadError::InvalidSafetensors(e.to_string()))?;
  let meta_map = metadata.metadata();

  let activation = match activation_override {
    Some(act) => act,
    None => match meta_map.as_ref().and_then(|m| m.get("activation")) {
      Some(raw) => Activation::parse(raw)?,
      None => Activation::Tanh,
    },
  };

  let obs_clip = match meta_map.as_ref().and_then(|m| m.get("obs_clip")) {
    Some(raw) if !raw.trim().is_empty() => {
      let val = raw.trim().parse::<f32>().map_err(|_| LoadError::InvalidMetadataValue {
        key: "obs_clip".to_string(),
        value: raw.clone(),
      })?;
      if !val.is_finite() || val <= 0.0 {
        return Err(LoadError::InvalidMetadataValue {
          key: "obs_clip".to_string(),
          value: raw.clone(),
        });
      }
      Some(val)
    }
    _ => None,
  };

  let tensors =
    SafeTensors::deserialize(bytes).map_err(|e| LoadError::InvalidSafetensors(e.to_string()))?;
  let names = tensors.names();

  let mut layers = Vec::new();
  let mut idx = 0usize;
  loop {
    let w_name = format!("layers.{idx}.weight");
    let b_name = format!("layers.{idx}.bias");
    let has_w = names.contains(&w_name.as_str());
    let has_b = names.contains(&b_name.as_str());
    if !has_w && !has_b {
      break;
    }
    if !has_w {
      return Err(LoadError::MissingTensor(w_name));
    }
    if !has_b {
      return Err(LoadError::MissingTensor(b_name));
    }

    let (w_shape, weight) = decode_f32_tensor(&tensors, &w_name)?;
    if w_shape.len() != 2 {
      return Err(LoadError::InvalidRank { tensor: w_name, expected: 2, found: w_shape.len() });
    }
    let out_dim = w_shape[0];
    let in_dim = w_shape[1];

    let (b_shape, bias) = decode_f32_tensor(&tensors, &b_name)?;
    if b_shape.len() != 1 {
      return Err(LoadError::InvalidRank { tensor: b_name, expected: 1, found: b_shape.len() });
    }
    if b_shape[0] != out_dim {
      return Err(LoadError::ShapeMismatch {
        message: format!("layer {idx} bias len {} != weight out_features {out_dim}", b_shape[0]),
      });
    }

    if let Some(prev) = layers.last() {
      let prev: &LinearLayer = prev;
      if prev.out_dim != in_dim {
        return Err(LoadError::ShapeMismatch {
          message: format!(
            "layer {idx} in_features {in_dim} != previous layer out_features {}",
            prev.out_dim
          ),
        });
      }
    }

    layers.push(LinearLayer { in_dim, out_dim, weight, bias });
    idx += 1;
  }

  if layers.is_empty() {
    return Err(LoadError::NoLayersFound);
  }

  let has_mean = names.contains(&"obs_mean");
  let has_std = names.contains(&"obs_std");
  let obs_norm = match (has_mean, has_std) {
    (false, false) => None,
    (true, true) => {
      let (m_shape, mean) = decode_f32_tensor(&tensors, "obs_mean")?;
      let (s_shape, std) = decode_f32_tensor(&tensors, "obs_std")?;
      if m_shape.len() != 1 {
        return Err(LoadError::InvalidRank {
          tensor: "obs_mean".to_string(),
          expected: 1,
          found: m_shape.len(),
        });
      }
      if s_shape.len() != 1 {
        return Err(LoadError::InvalidRank {
          tensor: "obs_std".to_string(),
          expected: 1,
          found: s_shape.len(),
        });
      }
      let input_dim = layers[0].in_dim;
      if m_shape[0] != input_dim || s_shape[0] != input_dim {
        return Err(LoadError::ShapeMismatch {
          message: format!(
            "obs_mean ({}) / obs_std ({}) must match input_dim ({input_dim})",
            m_shape[0], s_shape[0]
          ),
        });
      }
      for (i, &s) in std.iter().enumerate() {
        if s <= 0.0 {
          return Err(LoadError::NonPositiveStd { index: i });
        }
      }
      Some(ObsNorm { mean, std, clip: obs_clip })
    }
    _ => return Err(LoadError::InvalidObsNormPair),
  };

  Ok(PolicyModel { layers, activation, obs_norm })
}

#[cfg(test)]
mod tests {
  use std::collections::HashMap;

  use safetensors::tensor::TensorView;

  use super::*;

  fn to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
      out.extend_from_slice(&v.to_le_bytes());
    }
    out
  }

  #[test]
  fn loads_pytorch_row_major_weights_and_obs_norm() -> Result<(), String> {
    let w0 = to_le_bytes(&[0.5, -0.25, 0.1, 0.2, -0.3, 0.4]); // [out=2, in=3]
    let b0 = to_le_bytes(&[0.01, -0.02]);
    let w1 = to_le_bytes(&[0.7, -0.8, -0.2, 0.9]); // [out=2, in=2]
    let b1 = to_le_bytes(&[0.0, 0.1]);
    let mean = to_le_bytes(&[0.1, 0.2, 0.3]);
    let std = to_le_bytes(&[1.0, 2.0, 0.5]);

    let tensors = [
      ("layers.0.weight", TensorView::new(Dtype::F32, vec![2, 3], &w0)),
      ("layers.0.bias", TensorView::new(Dtype::F32, vec![2], &b0)),
      ("layers.1.weight", TensorView::new(Dtype::F32, vec![2, 2], &w1)),
      ("layers.1.bias", TensorView::new(Dtype::F32, vec![2], &b1)),
      ("obs_mean", TensorView::new(Dtype::F32, vec![3], &mean)),
      ("obs_std", TensorView::new(Dtype::F32, vec![3], &std)),
    ];
    let mut built = Vec::new();
    for (k, v) in tensors {
      built.push((k, v.map_err(|e| format!("tensor view err: {e}"))?));
    }
    let mut meta = HashMap::new();
    meta.insert("activation".to_string(), "relu".to_string());
    meta.insert("obs_clip".to_string(), "10.0".to_string());

    let bytes = safetensors::serialize(built, Some(meta)).map_err(|e| format!("ser err: {e}"))?;
    let model = load_pytorch_safetensors(&bytes, None).map_err(|e| format!("load err: {e}"))?;

    assert_eq!(model.input_dim(), 3);
    assert_eq!(model.output_dim(), 2);
    assert_eq!(model.activation, Activation::Relu);
    assert_eq!(model.topology_string(), "3 -> 2 -> 2");
    assert_eq!(model.total_params(), 14);
    assert!(model.obs_norm.is_some());
    Ok(())
  }

  #[test]
  fn rejects_nan_weights_and_shape_mismatches() -> Result<(), String> {
    let w_nan = to_le_bytes(&[1.0, f32::NAN, 0.0, 1.0]);
    let b0 = to_le_bytes(&[0.0, 0.0]);
    let t_nan = vec![
      (
        "layers.0.weight",
        TensorView::new(Dtype::F32, vec![2, 2], &w_nan).map_err(|e| e.to_string())?,
      ),
      ("layers.0.bias", TensorView::new(Dtype::F32, vec![2], &b0).map_err(|e| e.to_string())?),
    ];
    let bytes_nan = safetensors::serialize(t_nan, None).map_err(|e| e.to_string())?;
    let err_nan = load_pytorch_safetensors(&bytes_nan, None);
    assert!(matches!(err_nan, Err(LoadError::NonFiniteValue { index: 1, .. })));

    let w_ok = to_le_bytes(&[1.0, 0.0, 0.0, 1.0]);
    let b_bad = to_le_bytes(&[0.0, 0.0, 0.0]);
    let t_bad = vec![
      (
        "layers.0.weight",
        TensorView::new(Dtype::F32, vec![2, 2], &w_ok).map_err(|e| e.to_string())?,
      ),
      ("layers.0.bias", TensorView::new(Dtype::F32, vec![3], &b_bad).map_err(|e| e.to_string())?),
    ];
    let bytes_bad = safetensors::serialize(t_bad, None).map_err(|e| e.to_string())?;
    let err_bad = load_pytorch_safetensors(&bytes_bad, None);
    assert!(matches!(err_bad, Err(LoadError::ShapeMismatch { .. })));
    Ok(())
  }
}
