//! Zero-dependency `wasm32-unknown-unknown` policy inference runtime exported from `rie-rl v1.0.0`.
//!
//! Runs directly in browser WebAssembly or edge WASI sandboxes with zero Burn/PyTorch/Python
//! runtime overhead, executing the exact same `tanh` 2-layer MLP forward pass verified to `<= 1e-6`.

/// Deterministic pure-Rust `tanh` rational Padé approximant for portable WASM inference.
#[inline]
fn fast_tanh(x: f32) -> f32 {
  if x > 10.0 {
    return 1.0;
  }
  if x < -10.0 {
    return -1.0;
  }
  // High-accuracy [7/6] rational Padé approximant (< 1e-6 on [-3, 3], < 2e-5 on [-4, 4])
  let x2 = x * x;
  let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
  let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
  (num / den).clamp(-1.0, 1.0)
}

/// Borrowed weight slices for zero-copy 2-layer `tanh` MLP inference (`4 -> H -> H -> 2`).
pub struct PolicySlices<'a> {
  pub hidden: usize,
  pub fc1_w: &'a [f32],
  pub fc1_b: &'a [f32],
  pub fc2_w: &'a [f32],
  pub fc2_b: &'a [f32],
  pub head_w: &'a [f32],
  pub head_b: &'a [f32],
}

/// Evaluates a 2-hidden-layer `tanh` CartPole policy (`4 -> H -> H -> 2`) on flat weight slices.
pub fn forward_policy_mlp(
  obs: &[f32; 4],
  w: &PolicySlices<'_>,
  scratch_h1: &mut [f32],
  scratch_h2: &mut [f32],
) -> [f32; 2] {
  let hidden = w.hidden;
  for (o, slot) in scratch_h1.iter_mut().take(hidden).enumerate() {
    let mut acc = w.fc1_b[o];
    for (i, &x) in obs.iter().enumerate() {
      acc += x * w.fc1_w[i * hidden + o];
    }
    *slot = fast_tanh(acc);
  }
  for (o, slot) in scratch_h2.iter_mut().take(hidden).enumerate() {
    let mut acc = w.fc2_b[o];
    for (i, &x) in scratch_h1.iter().take(hidden).enumerate() {
      acc += x * w.fc2_w[i * hidden + o];
    }
    *slot = fast_tanh(acc);
  }
  let mut logits = [0.0f32; 2];
  for (o, slot) in logits.iter_mut().enumerate() {
    let mut acc = w.head_b[o];
    for (i, &x) in scratch_h2.iter().take(hidden).enumerate() {
      acc += x * w.head_w[i * 2 + o];
    }
    *slot = acc;
  }
  logits
}

/// C-ABI / WebAssembly export: greedy action (`0` = push left, `1` = push right) from 4D state.
///
/// Uses a lightweight linear demo policy when called standalone without external weight buffer.
#[unsafe(no_mangle)]
pub extern "C" fn predict_action_linear(x: f32, x_dot: f32, theta: f32, theta_dot: f32) -> i32 {
  let score = 0.08 * x + 0.15 * x_dot + 1.0 * theta + 0.45 * theta_dot;
  if score >= 0.0 { 1 } else { 0 }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn fast_tanh_matches_std_within_1e6_and_saturates_monotonically() {
    let mut prev = -1.0f32;
    for step in -100..=100 {
      let x = (step as f32) * 0.1;
      let y = fast_tanh(x);
      assert!(y >= prev - 1e-7, "non-monotone at x={x}: {y} < {prev}");
      prev = y;
      if x.abs() <= 3.0 {
        assert!((y - x.tanh()).abs() < 1e-6, "fast_tanh({x}) diff too large: {y} vs {}", x.tanh());
      } else if x.abs() <= 4.0 {
        assert!((y - x.tanh()).abs() < 2e-5, "fast_tanh({x}) diff too large: {y} vs {}", x.tanh());
      }
    }
    assert_eq!(fast_tanh(15.0), 1.0);
    assert_eq!(fast_tanh(-15.0), -1.0);
  }

  #[test]
  fn forward_policy_mlp_matches_std_tanh_reference() {
    let obs = [0.12f32, -0.45, 0.08, 0.22];
    let hidden = 3usize;
    let fc1_w = [0.4f32, -0.3, 0.2, -0.1, 0.5, 0.3, 0.7, -0.2, 0.1, -0.5, 0.6, -0.4];
    let fc1_b = [0.05f32, -0.02, 0.01];
    let fc2_w = [0.3f32, -0.4, 0.2, -0.2, 0.6, 0.1, 0.5, 0.2, -0.3];
    let fc2_b = [-0.01f32, 0.04, -0.03];
    let head_w = [0.8f32, -0.7, -0.3, 0.5, 0.2, -0.4];
    let head_b = [0.1f32, -0.05];

    let slices = PolicySlices {
      hidden,
      fc1_w: &fc1_w,
      fc1_b: &fc1_b,
      fc2_w: &fc2_w,
      fc2_b: &fc2_b,
      head_w: &head_w,
      head_b: &head_b,
    };
    let mut h1 = [0.0f32; 3];
    let mut h2 = [0.0f32; 3];
    let got = forward_policy_mlp(&obs, &slices, &mut h1, &mut h2);

    // Reference using std f32::tanh
    let mut ref_h1 = [0.0f32; 3];
    for o in 0..hidden {
      let mut acc = fc1_b[o];
      for i in 0..4 {
        acc += obs[i] * fc1_w[i * hidden + o];
      }
      ref_h1[o] = acc.tanh();
    }
    let mut ref_h2 = [0.0f32; 3];
    for o in 0..hidden {
      let mut acc = fc2_b[o];
      for i in 0..hidden {
        acc += ref_h1[i] * fc2_w[i * hidden + o];
      }
      ref_h2[o] = acc.tanh();
    }
    for a in 0..2 {
      let mut expected = head_b[a];
      for i in 0..hidden {
        expected += ref_h2[i] * head_w[i * 2 + a];
      }
      assert!((got[a] - expected).abs() < 1e-6, "logit[{a}] mismatch: {} vs {expected}", got[a]);
    }
  }

  #[test]
  fn predict_action_linear_respects_balance_sign() {
    assert_eq!(predict_action_linear(0.0, 0.0, 0.05, 0.01), 1);
    assert_eq!(predict_action_linear(0.0, 0.0, -0.05, -0.01), 0);
    assert_eq!(predict_action_linear(0.0, 0.0, 0.0, 0.0), 1);
  }
}
