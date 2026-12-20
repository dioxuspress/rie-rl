//! Deterministic, injection-safe verifiers for RLVR rollouts.
//!
//! Supports:
//! - Recursive-descent arithmetic / LaTeX expression evaluation (`\boxed{...}` and `####`)
//! - Strict JSON object / tool-call payload validation with dot-path lookup
//! - Weighted multi-case deterministic output matching

use std::collections::BTreeMap;

use serde_json::Value;

use crate::{OutputCase, VerifierSpec};

const MAX_EXPR_DEPTH: usize = 64;
const MAX_EXPR_TOKENS: usize = 512;
const DIV_ZERO_EPS: f64 = 1e-15;
const JSON_FLOAT_EPS: f64 = 1e-6;

/// Raw deterministic verification outcome before guardrail overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifierVerdict {
  pub reward: f64,
  pub passed: bool,
  pub extracted: Option<String>,
  pub reason: String,
}

/// Evaluates `response` against `spec`.
pub fn verify_response(response: &str, spec: &VerifierSpec) -> VerifierVerdict {
  match spec {
    VerifierSpec::MathExpr { expected, tolerance } => {
      verify_math_expr(response, expected, *tolerance)
    }
    VerifierSpec::JsonToolCall { expected_tool_name, required_keys, expected_values } => {
      verify_json_tool_call(response, expected_tool_name.as_deref(), required_keys, expected_values)
    }
    VerifierSpec::MultiCaseOutput { cases, case_sensitive, trim_whitespace } => {
      verify_multi_case_output(response, cases, *case_sensitive, *trim_whitespace)
    }
  }
}

/// Extracts all `\boxed{...}` payloads in source order, supporting balanced nested braces.
pub fn extract_all_boxed(text: &str) -> Vec<String> {
  let mut out = Vec::new();
  let bytes = text.as_bytes();
  let needle = b"\\boxed";
  let mut i = 0usize;

  while i + needle.len() <= bytes.len() {
    if &bytes[i..i + needle.len()] == needle {
      let mut j = i + needle.len();
      while j < bytes.len() && bytes[j].is_ascii_whitespace() {
        j += 1;
      }
      if j < bytes.len() && bytes[j] == b'{' {
        let start = j + 1;
        let mut depth = 1usize;
        let mut k = start;
        while k < bytes.len() && depth > 0 {
          match bytes[k] {
            b'{' => depth += 1,
            b'}' => depth -= 1,
            _ => {}
          }
          k += 1;
        }
        if depth == 0 && k > start {
          if let Some(slice) = text.get(start..k - 1) {
            out.push(slice.trim().to_string());
          }
          i = k;
          continue;
        }
      }
    }
    i += 1;
  }

  out
}

/// Extracts a GSM8K-style `#### <answer>` candidate (taking the final occurrence if repeated).
pub fn extract_gsm8k_hash_answer(text: &str) -> Option<String> {
  let (_, tail) = text.rsplit_once("####")?;
  let first_line = tail.lines().next()?.trim();
  let cleaned = first_line.trim_end_matches(['.', ',', ';']).trim();
  if cleaned.is_empty() { None } else { Some(cleaned.to_string()) }
}

/// Extracts the primary math candidate from `\boxed{...}` (last match) or `####`.
pub fn extract_math_candidate(text: &str) -> Option<String> {
  let boxed = extract_all_boxed(text);
  if let Some(last) = boxed.into_iter().last() {
    return Some(last);
  }
  extract_gsm8k_hash_answer(text)
}

fn verify_math_expr(response: &str, expected: &str, tolerance: f64) -> VerifierVerdict {
  let tol = if tolerance.is_finite() && tolerance >= 0.0 { tolerance } else { 1e-6 };
  let expected_val = match eval_math_expression(expected) {
    Ok(v) => v,
    Err(err) => {
      return VerifierVerdict {
        reward: 0.0,
        passed: false,
        extracted: None,
        reason: format!("invalid_expected_expr:{err}"),
      };
    }
  };

  let Some(candidate) = extract_math_candidate(response) else {
    return VerifierVerdict {
      reward: 0.0,
      passed: false,
      extracted: None,
      reason: "no_math_answer_extracted".to_string(),
    };
  };

  let got_val = match eval_math_expression(&candidate) {
    Ok(v) => v,
    Err(err) => {
      return VerifierVerdict {
        reward: 0.0,
        passed: false,
        extracted: Some(candidate),
        reason: format!("invalid_candidate_expr:{err}"),
      };
    }
  };

  let scale = expected_val.abs().max(1.0);
  let diff = (got_val - expected_val).abs();
  if diff <= tol * scale {
    VerifierVerdict {
      reward: 1.0,
      passed: true,
      extracted: Some(candidate),
      reason: "math_exact_match".to_string(),
    }
  } else {
    VerifierVerdict {
      reward: 0.0,
      passed: false,
      extracted: Some(candidate),
      reason: format!("math_mismatch:got={got_val},expected={expected_val}"),
    }
  }
}

/// Normalizes common LaTeX arithmetic fragments into plain infix math syntax.
fn normalize_latex_math(raw: &str) -> Result<String, &'static str> {
  let mut s = raw
    .trim()
    .replace("\\left", "")
    .replace("\\right", "")
    .replace("\\times", "*")
    .replace("\\cdot", "*")
    .replace("\\div", "/")
    .replace('−', "-")
    .replace('×', "*")
    .replace('÷', "/")
    .replace('$', "")
    .replace("\\$", "")
    .replace("\\,", "");

  // Remove thousand-separator commas strictly between digits (e.g. "1,234" -> "1234").
  let chars: Vec<char> = s.chars().collect();
  let mut no_commas = String::with_capacity(s.len());
  for (idx, &ch) in chars.iter().enumerate() {
    if ch == ','
      && idx > 0
      && idx + 1 < chars.len()
      && chars[idx - 1].is_ascii_digit()
      && chars[idx + 1].is_ascii_digit()
    {
      continue;
    }
    no_commas.push(ch);
  }
  s = no_commas;

  // Expand `\frac{a}{b}` and `\dfrac{a}{b}` iteratively (bounded to prevent abuse).
  s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac");
  for _ in 0..32 {
    let Some(pos) = s.find("\\frac") else {
      break;
    };
    let rest = &s[pos + 5..];
    let (num, after_num) = parse_brace_group(rest)?;
    let (den, after_den) = parse_brace_group(after_num)?;
    let mut rebuilt = String::with_capacity(s.len() + 8);
    rebuilt.push_str(&s[..pos]);
    rebuilt.push_str("((");
    rebuilt.push_str(num);
    rebuilt.push_str(")/(");
    rebuilt.push_str(den);
    rebuilt.push_str("))");
    rebuilt.push_str(after_den);
    s = rebuilt;
  }
  if s.contains("\\frac") {
    return Err("frac_nesting_limit");
  }

  // Convert trailing/inline percent signs into `*(0.01)`.
  s = s.replace("\\%", "*(0.01)").replace('%', "*(0.01)");
  Ok(s)
}

fn parse_brace_group(input: &str) -> Result<(&str, &str), &'static str> {
  let trimmed = input.trim_start();
  let bytes = trimmed.as_bytes();
  if bytes.first() != Some(&b'{') {
    return Err("expected_brace_group");
  }
  let mut depth = 1usize;
  let mut idx = 1usize;
  while idx < bytes.len() && depth > 0 {
    match bytes[idx] {
      b'{' => depth += 1,
      b'}' => depth -= 1,
      _ => {}
    }
    idx += 1;
  }
  if depth != 0 {
    return Err("unclosed_brace_group");
  }
  let inner = trimmed.get(1..idx - 1).ok_or("invalid_brace_slice")?;
  let rest = trimmed.get(idx..).ok_or("invalid_brace_tail")?;
  Ok((inner, rest))
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
  Number(f64),
  Plus,
  Minus,
  Star,
  Slash,
  Caret,
  LParen,
  RParen,
}

fn tokenize_math(input: &str) -> Result<Vec<Token>, &'static str> {
  let bytes = input.as_bytes();
  let mut tokens = Vec::new();
  let mut i = 0usize;

  while i < bytes.len() {
    let b = bytes[i];
    if b.is_ascii_whitespace() {
      i += 1;
      continue;
    }
    if tokens.len() >= MAX_EXPR_TOKENS {
      return Err("too_many_tokens");
    }
    match b {
      b'+' => {
        tokens.push(Token::Plus);
        i += 1;
      }
      b'-' => {
        tokens.push(Token::Minus);
        i += 1;
      }
      b'*' => {
        tokens.push(Token::Star);
        i += 1;
      }
      b'/' => {
        tokens.push(Token::Slash);
        i += 1;
      }
      b'^' => {
        tokens.push(Token::Caret);
        i += 1;
      }
      b'(' => {
        tokens.push(Token::LParen);
        i += 1;
      }
      b')' => {
        tokens.push(Token::RParen);
        i += 1;
      }
      b'0'..=b'9' | b'.' => {
        let start = i;
        let mut saw_dot = false;
        let mut saw_digit = false;
        while i < bytes.len() {
          match bytes[i] {
            b'0'..=b'9' => {
              saw_digit = true;
              i += 1;
            }
            b'.' if !saw_dot => {
              saw_dot = true;
              i += 1;
            }
            _ => break,
          }
        }
        if !saw_digit {
          return Err("invalid_number");
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
          let exp_mark = i;
          i += 1;
          if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
          }
          let exp_digits_start = i;
          while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
          }
          if i == exp_digits_start {
            i = exp_mark;
          }
        }
        let slice = input.get(start..i).ok_or("invalid_number_slice")?;
        let val = slice.parse::<f64>().map_err(|_| "number_parse_error")?;
        if !val.is_finite() {
          return Err("non_finite_literal");
        }
        tokens.push(Token::Number(val));
      }
      _ => return Err("unexpected_character"),
    }
  }

  if tokens.is_empty() {
    return Err("empty_expression");
  }
  Ok(tokens)
}

struct ExprParser<'a> {
  tokens: &'a [Token],
  pos: usize,
  depth: usize,
}

impl<'a> ExprParser<'a> {
  fn new(tokens: &'a [Token]) -> Self {
    Self { tokens, pos: 0, depth: 0 }
  }

  fn peek(&self) -> Option<&'a Token> {
    self.tokens.get(self.pos)
  }

  fn next(&mut self) -> Option<&'a Token> {
    let tok = self.tokens.get(self.pos)?;
    self.pos += 1;
    Some(tok)
  }

  fn parse_expr(&mut self) -> Result<f64, &'static str> {
    self.depth += 1;
    if self.depth > MAX_EXPR_DEPTH {
      return Err("max_depth_exceeded");
    }
    let mut lhs = self.parse_term()?;
    while let Some(tok) = self.peek() {
      match tok {
        Token::Plus => {
          self.next();
          lhs += self.parse_term()?;
        }
        Token::Minus => {
          self.next();
          lhs -= self.parse_term()?;
        }
        _ => break,
      }
      if !lhs.is_finite() {
        return Err("non_finite_result");
      }
    }
    self.depth -= 1;
    Ok(lhs)
  }

  fn parse_term(&mut self) -> Result<f64, &'static str> {
    let mut lhs = self.parse_unary()?;
    while let Some(tok) = self.peek() {
      match tok {
        Token::Star => {
          self.next();
          lhs *= self.parse_unary()?;
        }
        Token::Slash => {
          self.next();
          let rhs = self.parse_unary()?;
          if rhs.abs() < DIV_ZERO_EPS {
            return Err("division_by_zero");
          }
          lhs /= rhs;
        }
        Token::LParen => {
          // Support safe implicit multiplication like `2(3 + 4)` or `(1+2)(3+4)`.
          lhs *= self.parse_unary()?;
        }
        _ => break,
      }
      if !lhs.is_finite() {
        return Err("non_finite_result");
      }
    }
    Ok(lhs)
  }

  fn parse_unary(&mut self) -> Result<f64, &'static str> {
    self.depth += 1;
    if self.depth > MAX_EXPR_DEPTH {
      return Err("max_depth_exceeded");
    }
    let result = match self.peek() {
      Some(Token::Plus) => {
        self.next();
        self.parse_unary()
      }
      Some(Token::Minus) => {
        self.next();
        Ok(-self.parse_unary()?)
      }
      _ => self.parse_power(),
    };
    self.depth -= 1;
    result
  }

  fn parse_power(&mut self) -> Result<f64, &'static str> {
    let base = self.parse_primary()?;
    if matches!(self.peek(), Some(Token::Caret)) {
      self.next();
      let exp = self.parse_unary()?;
      if exp.abs() > 1_000.0 {
        return Err("exponent_too_large");
      }
      let val = base.powf(exp);
      if !val.is_finite() {
        return Err("non_finite_power");
      }
      return Ok(val);
    }
    Ok(base)
  }

  fn parse_primary(&mut self) -> Result<f64, &'static str> {
    match self.next() {
      Some(Token::Number(n)) => Ok(*n),
      Some(Token::LParen) => {
        let val = self.parse_expr()?;
        match self.next() {
          Some(Token::RParen) => Ok(val),
          _ => Err("unclosed_paren"),
        }
      }
      _ => Err("expected_primary"),
    }
  }
}

/// Safely evaluates a plain or lightweight LaTeX arithmetic expression without any `eval()`.
pub fn eval_math_expression(raw: &str) -> Result<f64, &'static str> {
  let normalized = normalize_latex_math(raw)?;
  let tokens = tokenize_math(&normalized)?;
  let mut parser = ExprParser::new(&tokens);
  let val = parser.parse_expr()?;
  if parser.pos != tokens.len() {
    return Err("trailing_tokens");
  }
  if !val.is_finite() {
    return Err("non_finite_result");
  }
  Ok(val)
}

/// Extracts the last fenced JSON block or balanced JSON object from a response.
fn extract_json_object(response: &str) -> Option<(String, Value)> {
  // 1. Prefer the last fenced ```json ... ``` (or ``` ... ```) block that parses as an object.
  let mut last_fenced: Option<(String, Value)> = None;
  let mut rest = response;
  while let Some(open) = rest.find("```") {
    let after_open = &rest[open + 3..];
    let Some(newline) = after_open.find('\n') else {
      break;
    };
    let lang = after_open[..newline].trim().to_ascii_lowercase();
    let body_start = &after_open[newline + 1..];
    let Some(close) = body_start.find("```") else {
      break;
    };
    let body = body_start[..close].trim();
    if (lang.is_empty() || lang == "json")
      && let Ok(val) = serde_json::from_str::<Value>(body)
      && val.is_object()
    {
      last_fenced = Some((body.to_string(), val));
    }
    rest = &body_start[close + 3..];
  }
  if last_fenced.is_some() {
    return last_fenced;
  }

  // 2. Try parsing the entire trimmed response directly.
  let trimmed = response.trim();
  if let Ok(val) = serde_json::from_str::<Value>(trimmed)
    && val.is_object()
  {
    return Some((trimmed.to_string(), val));
  }

  // 3. Scan top-level balanced `{ ... }` objects respecting JSON string escaping.
  let bytes = response.as_bytes();
  let mut in_string = false;
  let mut escape = false;
  let mut depth = 0usize;
  let mut obj_start: Option<usize> = None;
  let mut last_obj: Option<(String, Value)> = None;

  for (idx, &b) in bytes.iter().enumerate() {
    if in_string {
      if escape {
        escape = false;
      } else if b == b'\\' {
        escape = true;
      } else if b == b'"' {
        in_string = false;
      }
      continue;
    }
    match b {
      b'"' => in_string = true,
      b'{' => {
        if depth == 0 {
          obj_start = Some(idx);
        }
        depth += 1;
      }
      b'}' if depth > 0 => {
        depth -= 1;
        if depth == 0
          && let Some(start) = obj_start.take()
          && let Some(slice) = response.get(start..=idx)
          && let Ok(val) = serde_json::from_str::<Value>(slice)
          && val.is_object()
        {
          last_obj = Some((slice.to_string(), val));
        }
      }
      _ => {}
    }
  }

  last_obj
}

fn lookup_dot_path<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
  let mut cur = root;
  for part in path.split('.') {
    cur = cur.get(part)?;
  }
  Some(cur)
}

fn json_values_match(got: &Value, expected: &Value) -> bool {
  match (got, expected) {
    (Value::Number(a), Value::Number(b)) => match (a.as_f64(), b.as_f64()) {
      (Some(af), Some(bf)) => (af - bf).abs() <= JSON_FLOAT_EPS * bf.abs().max(1.0),
      _ => a == b,
    },
    (Value::Array(a), Value::Array(b)) => {
      a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| json_values_match(x, y))
    }
    (Value::Object(a), Value::Object(b)) => {
      a.len() == b.len()
        && b.iter().all(|(k, v)| a.get(k).is_some_and(|gv| json_values_match(gv, v)))
    }
    _ => got == expected,
  }
}

fn verify_json_tool_call(
  response: &str,
  expected_tool_name: Option<&str>,
  required_keys: &[String],
  expected_values: &BTreeMap<String, Value>,
) -> VerifierVerdict {
  let Some((raw_json, obj)) = extract_json_object(response) else {
    return VerifierVerdict {
      reward: 0.0,
      passed: false,
      extracted: None,
      reason: "no_valid_json_object".to_string(),
    };
  };

  if let Some(expected_tool) = expected_tool_name {
    let actual_tool = obj
      .get("tool")
      .or_else(|| obj.get("name"))
      .or_else(|| obj.get("function"))
      .and_then(Value::as_str);
    if actual_tool != Some(expected_tool) {
      return VerifierVerdict {
        reward: 0.0,
        passed: false,
        extracted: Some(raw_json),
        reason: format!("tool_name_mismatch:expected={expected_tool}"),
      };
    }
  }

  for key in required_keys {
    match lookup_dot_path(&obj, key) {
      Some(val) if !val.is_null() => {}
      _ => {
        return VerifierVerdict {
          reward: 0.0,
          passed: false,
          extracted: Some(raw_json),
          reason: format!("missing_required_key:{key}"),
        };
      }
    }
  }

  for (key, expected_val) in expected_values {
    match lookup_dot_path(&obj, key) {
      Some(actual_val) if json_values_match(actual_val, expected_val) => {}
      Some(_) => {
        return VerifierVerdict {
          reward: 0.0,
          passed: false,
          extracted: Some(raw_json),
          reason: format!("value_mismatch:{key}"),
        };
      }
      None => {
        return VerifierVerdict {
          reward: 0.0,
          passed: false,
          extracted: Some(raw_json),
          reason: format!("missing_expected_key:{key}"),
        };
      }
    }
  }

  VerifierVerdict {
    reward: 1.0,
    passed: true,
    extracted: Some(raw_json),
    reason: "json_tool_call_valid".to_string(),
  }
}

fn strip_single_fence(text: &str) -> &str {
  let trimmed = text.trim();
  if let Some(rest) = trimmed.strip_prefix("```")
    && let Some(nl) = rest.find('\n')
    && let Some(body) = rest[nl + 1..].strip_suffix("```")
  {
    return body;
  }
  trimmed
}

fn normalize_output_text(text: &str, case_sensitive: bool, trim_whitespace: bool) -> String {
  let base = if trim_whitespace { text.trim() } else { text };
  if case_sensitive { base.to_string() } else { base.to_lowercase() }
}

/// Parses `CASE <tag>: <value>` lines (supports optional multi-line continuation until next CASE).
fn parse_tagged_cases(text: &str) -> BTreeMap<String, String> {
  let mut map: BTreeMap<String, String> = BTreeMap::new();
  let mut current_tag: Option<String> = None;
  let mut current_buf = String::new();

  for line in text.lines() {
    let trimmed = line.trim_start();
    if let Some(after_prefix) = trimmed
      .strip_prefix("CASE ")
      .or_else(|| trimmed.strip_prefix("Case "))
      .or_else(|| trimmed.strip_prefix("case "))
      && let Some((tag, rest)) = after_prefix.split_once(':')
    {
      if let Some(prev_tag) = current_tag.take() {
        map.insert(prev_tag, current_buf.trim_end().to_string());
      }
      current_tag = Some(tag.trim().to_string());
      current_buf = rest.trim_start().to_string();
      continue;
    }

    if current_tag.is_some() {
      if !current_buf.is_empty() {
        current_buf.push('\n');
      }
      current_buf.push_str(line);
    }
  }

  if let Some(prev_tag) = current_tag {
    map.insert(prev_tag, current_buf.trim_end().to_string());
  }

  map
}

fn verify_multi_case_output(
  response: &str,
  cases: &[OutputCase],
  case_sensitive: bool,
  trim_whitespace: bool,
) -> VerifierVerdict {
  if cases.is_empty() {
    return VerifierVerdict {
      reward: 0.0,
      passed: false,
      extracted: None,
      reason: "empty_case_list".to_string(),
    };
  }

  let body = strip_single_fence(response);
  let has_tags = cases.iter().any(|c| c.tag.is_some());
  let tagged_map = if has_tags { parse_tagged_cases(body) } else { BTreeMap::new() };
  let lines: Vec<&str> = body.lines().filter(|l| !l.trim().is_empty()).collect();

  let mut total_weight = 0.0f64;
  let mut passed_weight = 0.0f64;
  let mut passed_cases = 0usize;

  for (idx, case) in cases.iter().enumerate() {
    let w = if case.weight.is_finite() && case.weight > 0.0 { case.weight } else { 1.0 };
    total_weight += w;

    let candidate_opt: Option<&str> = if let Some(tag) = &case.tag {
      tagged_map.get(tag).map(String::as_str)
    } else if cases.len() == 1 {
      Some(body)
    } else {
      lines.get(idx).copied()
    };

    if let Some(candidate) = candidate_opt {
      let lhs = normalize_output_text(candidate, case_sensitive, trim_whitespace);
      let rhs = normalize_output_text(&case.expected, case_sensitive, trim_whitespace);
      if lhs == rhs {
        passed_cases += 1;
        passed_weight += w;
      }
    }
  }

  let reward = if total_weight > 0.0 { passed_weight / total_weight } else { 0.0 };
  let all_passed = passed_cases == cases.len();
  VerifierVerdict {
    reward,
    passed: all_passed,
    extracted: Some(format!("{passed_cases}/{}", cases.len())),
    reason: if all_passed {
      format!("multi_case_all_passed:{passed_cases}/{}", cases.len())
    } else {
      format!("multi_case_partial:{passed_cases}/{}", cases.len())
    },
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use serde_json::json;

  #[test]
  fn math_eval_handles_latex_fractions_precedence_and_negatives() {
    assert_eq!(eval_math_expression("2 + 3 * 4"), Ok(14.0));
    assert_eq!(eval_math_expression("-2^2 + (-2)^2"), Ok(0.0));
    assert_eq!(eval_math_expression("\\frac{3}{4} + 0.25"), Ok(1.0));
    assert_eq!(eval_math_expression("\\frac{\\frac{1}{2}}{0.25}"), Ok(2.0));
    assert_eq!(eval_math_expression("$1,250 * 20%"), Ok(250.0));
    assert_eq!(eval_math_expression("2(3 + 4)"), Ok(14.0));
    assert!(eval_math_expression("1 / 0").is_err());
    assert!(eval_math_expression("__import__('os').system('id')").is_err());
  }

  #[test]
  fn math_verifier_extracts_nested_boxed_and_gsm8k_hash() {
    let spec = VerifierSpec::MathExpr { expected: "3/4".to_string(), tolerance: 1e-6 };
    let v1 = verify_response("Step 1... Therefore \\boxed{\\frac{6}{8}}.", &spec);
    assert!(v1.passed);
    assert_eq!(v1.reward, 1.0);

    let v2 = verify_response("Reasoning...\n#### 0.75", &spec);
    assert!(v2.passed);
    assert_eq!(v2.reward, 1.0);

    let v3 = verify_response("Reasoning...\n#### 0.76", &spec);
    assert!(!v3.passed);
    assert_eq!(v3.reward, 0.0);
  }

  #[test]
  fn json_tool_call_verifier_checks_nested_paths_and_embedded_braces() {
    let mut expected_values = BTreeMap::new();
    expected_values.insert("arguments.city".to_string(), json!("Tokyo"));
    expected_values.insert("arguments.days".to_string(), json!(3));

    let spec = VerifierSpec::JsonToolCall {
      expected_tool_name: Some("get_weather".to_string()),
      required_keys: vec!["tool".to_string(), "arguments.city".to_string()],
      expected_values,
    };

    let ok_resp = "Let me call the tool:\n```json\n{\"tool\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\",\"days\":3,\"note\":\"{braces}\"}}\n```";
    let v_ok = verify_response(ok_resp, &spec);
    assert!(v_ok.passed, "unexpected failure: {}", v_ok.reason);

    let bad_resp = "{\"tool\":\"wrong_tool\",\"arguments\":{\"city\":\"Tokyo\",\"days\":3}}";
    let v_bad = verify_response(bad_resp, &spec);
    assert!(!v_bad.passed);
    assert!(v_bad.reason.starts_with("tool_name_mismatch"));
  }

  #[test]
  fn multi_case_verifier_computes_weighted_partial_credit() {
    let spec = VerifierSpec::MultiCaseOutput {
      cases: vec![
        OutputCase { tag: Some("1".to_string()), expected: "42".to_string(), weight: 1.0 },
        OutputCase { tag: Some("2".to_string()), expected: "hello".to_string(), weight: 3.0 },
      ],
      case_sensitive: false,
      trim_whitespace: true,
    };

    let partial = verify_response("CASE 1: 42\nCASE 2: wrong", &spec);
    assert!(!partial.passed);
    assert!((partial.reward - 0.25).abs() < 1e-9);

    let full = verify_response("CASE 1: 42\nCASE 2: HELLO", &spec);
    assert!(full.passed);
    assert!((full.reward - 1.0).abs() < 1e-9);
  }
}
