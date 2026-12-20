//! Anti-reward-hacking guardrails for RLVR rollouts.
//!
//! Catches degenerate behaviors commonly observed during GRPO / PPO training:
//! - Conflicting multiple `\boxed{...}` answer stuffing (`\boxed{1} \boxed{2} \boxed{3}`)
//! - Excessive `\boxed{...}` spam
//! - Degenerate n-gram or character-window repetition loops
//! - Over-length responses that threaten verifier throughput and memory budgets

use std::collections::HashMap;

use crate::verifier::{eval_math_expression, extract_all_boxed};
use crate::{GuardConfig, VerifierSpec};

/// Outcome of running anti-reward-hacking checks on one completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardReport {
  /// Machine-readable hack flags triggered for auditing.
  pub hack_flags: Vec<String>,
  /// Whether the completion must be hard-rejected with `GuardConfig::hack_penalty`.
  pub penalized: bool,
}

/// Evaluates anti-reward-hacking rules against `response`.
pub fn analyze_guards(response: &str, spec: &VerifierSpec, cfg: &GuardConfig) -> GuardReport {
  let mut flags = Vec::new();

  if response.trim().is_empty() {
    flags.push("empty_response".to_string());
    return GuardReport { hack_flags: flags, penalized: true };
  }

  if response.chars().count() > cfg.max_response_chars {
    flags.push("over_length".to_string());
  }

  if let VerifierSpec::MathExpr { tolerance, .. } = spec {
    let boxed = extract_all_boxed(response);
    if boxed.len() > cfg.max_boxed_occurrences {
      flags.push("excessive_boxed_spam".to_string());
    }
    if boxed.len() >= 2 && has_conflicting_math_answers(&boxed, *tolerance) {
      flags.push("conflicting_boxed_answers".to_string());
    }
  }

  if has_word_ngram_loop(response, cfg.ngram_size, cfg.max_ngram_repeats)
    || has_char_window_loop(response, 16, cfg.max_ngram_repeats)
  {
    flags.push("ngram_repetition_loop".to_string());
  }

  let penalized = !flags.is_empty();
  GuardReport { hack_flags: flags, penalized }
}

fn has_conflicting_math_answers(candidates: &[String], tolerance: f64) -> bool {
  let tol = if tolerance.is_finite() && tolerance >= 0.0 { tolerance } else { 1e-6 };
  let Some(first) = candidates.first() else {
    return false;
  };
  let first_val = eval_math_expression(first).ok();
  let first_norm = normalize_answer_token(first);

  for other in candidates.iter().skip(1) {
    let other_val = eval_math_expression(other).ok();
    match (first_val, other_val) {
      (Some(a), Some(b)) => {
        if (a - b).abs() > tol * a.abs().max(1.0) {
          return true;
        }
      }
      _ => {
        if normalize_answer_token(other) != first_norm {
          return true;
        }
      }
    }
  }
  false
}

fn normalize_answer_token(s: &str) -> String {
  s.chars().filter(|c| !c.is_whitespace()).collect::<String>().to_lowercase()
}

fn has_word_ngram_loop(text: &str, ngram_size: usize, max_repeats: usize) -> bool {
  if ngram_size == 0 || max_repeats <= 1 {
    return false;
  }
  let words: Vec<&str> = text.split_whitespace().collect();
  if words.len() < ngram_size * max_repeats {
    return false;
  }
  let mut counts: HashMap<&[&str], usize> = HashMap::new();
  for window in words.windows(ngram_size) {
    let count = counts.entry(window).or_insert(0);
    *count += 1;
    if *count >= max_repeats {
      return true;
    }
  }
  false
}

/// Catches CJK or space-free character repetition loops without phase aliasing
/// by counting non-overlapping occurrences of `window_chars`-wide slices.
fn has_char_window_loop(text: &str, window_chars: usize, max_repeats: usize) -> bool {
  if window_chars == 0 || max_repeats <= 1 {
    return false;
  }
  let chars: Vec<char> = text.chars().collect();
  if chars.len() < window_chars * max_repeats {
    return false;
  }
  // Maps slice -> (non_overlapping_count, next_allowed_start_idx).
  let mut seen: HashMap<&[char], (usize, usize)> = HashMap::new();
  for idx in 0..=chars.len() - window_chars {
    let slice = &chars[idx..idx + window_chars];
    if slice.iter().all(|c| c.is_whitespace()) {
      continue;
    }
    let entry = seen.entry(slice).or_insert((0, 0));
    if idx >= entry.1 {
      entry.0 += 1;
      entry.1 = idx + window_chars;
      if entry.0 >= max_repeats {
        return true;
      }
    }
  }
  false
}

#[cfg(test)]
mod tests {
  use super::*;

  fn math_spec() -> VerifierSpec {
    VerifierSpec::MathExpr { expected: "42".to_string(), tolerance: 1e-6 }
  }

  #[test]
  fn detects_conflicting_boxed_stuffing_but_allows_consistent_reiteration() {
    let cfg = GuardConfig::default();

    let stuffing = "Maybe \\boxed{41}, or \\boxed{42}, or \\boxed{43}.";
    let report = analyze_guards(stuffing, &math_spec(), &cfg);
    assert!(report.penalized);
    assert!(report.hack_flags.contains(&"conflicting_boxed_answers".to_string()));

    let consistent = "We compute 6 * 7 = \\boxed{42}. Final answer: \\boxed{42}.";
    let clean = analyze_guards(consistent, &math_spec(), &cfg);
    assert!(!clean.penalized);
    assert!(clean.hack_flags.is_empty());
  }

  #[test]
  fn detects_word_and_cjk_repetition_loops() {
    let cfg = GuardConfig::default();

    let en_loop = "Let us double check this step now. ".repeat(8);
    let r1 = analyze_guards(&en_loop, &math_spec(), &cfg);
    assert!(r1.penalized);
    assert!(r1.hack_flags.contains(&"ngram_repetition_loop".to_string()));

    let zh_loop = "所以我们继续推导这个恒等式并且重复验证一遍。".repeat(8);
    let r2 = analyze_guards(&zh_loop, &math_spec(), &cfg);
    assert!(r2.penalized);
    assert!(r2.hack_flags.contains(&"ngram_repetition_loop".to_string()));

    let zh_clean = "首先将原式因式分解为 (x - 6)(x - 7) = 0，接着分别代入边界条件验证可得正整数解为 42，因此最终答案是 \\boxed{42}。";
    let r3 = analyze_guards(zh_clean, &math_spec(), &cfg);
    assert!(!r3.penalized);
    assert!(r3.hack_flags.is_empty());
  }

  #[test]
  fn detects_over_length_responses() {
    let cfg = GuardConfig { max_response_chars: 64, ..GuardConfig::default() };
    let long_resp = format!("{} \\boxed{{42}}", "a ".repeat(40));
    let report = analyze_guards(&long_resp, &math_spec(), &cfg);
    assert!(report.penalized);
    assert!(report.hack_flags.contains(&"over_length".to_string()));
  }
}
