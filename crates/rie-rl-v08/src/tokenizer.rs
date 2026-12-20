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
  pub fn gen_range_usize(&mut self, upper: usize) -> usize {
    if upper <= 1 {
      return 0;
    }
    (self.next_u64() as usize) % upper
  }

  #[inline]
  pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
    let total: f64 = probs.iter().map(|&p| (p as f64).max(0.0)).sum();
    if total <= 1e-12 {
      return 0;
    }
    let target = self.next_f64() * total;
    let mut acc = 0.0;
    for (idx, &p) in probs.iter().enumerate() {
      acc += (p as f64).max(0.0);
      if acc >= target {
        return idx;
      }
    }
    probs.len().saturating_sub(1)
  }
}

/// Compact token vocabulary for verifiable symbolic arithmetic RLVR.
pub const PAD_ID: usize = 0;
pub const BOS_ID: usize = 1;
pub const EOS_ID: usize = 2;
pub const ANS_OPEN_ID: usize = 3;
pub const ANS_CLOSE_ID: usize = 4;
pub const DIGIT_BASE: usize = 5; // 5..=14 -> '0'..'9'
pub const PLUS_ID: usize = 15;
pub const MINUS_ID: usize = 16;
pub const EQ_ID: usize = 17;
pub const VOCAB_SIZE: usize = 18;

pub const MAX_SEQ_LEN: usize = 16;
pub const MAX_GEN_LEN: usize = 6;

/// Verifiable arithmetic problem (`a + b =` or `a - b =` with non-negative 2-digit answer).
#[derive(Debug, Clone)]
pub struct MathProblem {
  pub answer: i32,
  pub prompt_ids: Vec<usize>,
  pub target_completion_ids: Vec<usize>,
}

fn encode_two_digit(n: i32) -> [usize; 2] {
  let clamped = n.clamp(0, 99) as usize;
  [DIGIT_BASE + (clamped / 10), DIGIT_BASE + (clamped % 10)]
}

/// Builds a verifiable arithmetic problem with fixed-length prompt `<bos> d1 d2 op d3 d4 =` (7 tokens)
/// and target completion `<ans> r1 r2 </ans> <eos>` (5 tokens).
pub fn make_problem(a: i32, b: i32, is_add: bool) -> MathProblem {
  let answer = if is_add { a + b } else { a - b };
  let ad = encode_two_digit(a);
  let bd = encode_two_digit(b);
  let rd = encode_two_digit(answer);
  let op = if is_add { PLUS_ID } else { MINUS_ID };
  let prompt_ids = vec![BOS_ID, ad[0], ad[1], op, bd[0], bd[1], EQ_ID];
  let target_completion_ids = vec![ANS_OPEN_ID, rd[0], rd[1], ANS_CLOSE_ID, EOS_ID];
  MathProblem { answer, prompt_ids, target_completion_ids }
}

/// Generates disjoint train & held-out test verifiable arithmetic datasets (`a, b in 1..=19`).
pub fn build_datasets(seed: u64) -> (Vec<MathProblem>, Vec<MathProblem>) {
  let mut all = Vec::new();
  for a in 1..=19 {
    for b in 1..=19 {
      all.push(make_problem(a, b, true));
      if a >= b {
        all.push(make_problem(a, b, false));
      }
    }
  }
  let mut rng = Rng::from_seed(seed);
  for i in (1..all.len()).rev() {
    let j = rng.gen_range_usize(i + 1);
    all.swap(i, j);
  }
  let test_len = 80usize.min(all.len() / 5);
  let test = all.split_off(all.len() - test_len);
  (all, test)
}

/// Deterministic RLVR verifier scoring a generated completion token sequence.
///
/// Reward rubric:
/// - Exact `<ans> d1 d2 </ans> <eos>` matching ground-truth integer -> **`1.0`**
/// - Valid format `<ans> d1 d2 </ans>` matching one digit (ones or tens) -> **`0.25`**
/// - Valid format `<ans> d1 d2 </ans>` wrong digits -> **`0.10`**
/// - Malformed output -> **`0.0`**
#[derive(Debug, Clone, Copy)]
pub struct VerifyScore {
  pub reward: f32,
  pub exact_correct: bool,
  pub valid_format: bool,
}

pub fn verify_completion(completion: &[usize], answer: i32) -> VerifyScore {
  let expected = encode_two_digit(answer);
  if completion.len() >= 4
    && completion[0] == ANS_OPEN_ID
    && completion[1] >= DIGIT_BASE
    && completion[1] < DIGIT_BASE + 10
    && completion[2] >= DIGIT_BASE
    && completion[2] < DIGIT_BASE + 10
    && completion[3] == ANS_CLOSE_ID
  {
    let d_tens = completion[1] == expected[0];
    let d_ones = completion[2] == expected[1];
    let has_eos = completion.get(4).copied() == Some(EOS_ID);
    if d_tens && d_ones && has_eos {
      return VerifyScore { reward: 1.0, exact_correct: true, valid_format: true };
    }
    if d_tens || d_ones {
      return VerifyScore { reward: 0.25, exact_correct: false, valid_format: true };
    }
    return VerifyScore { reward: 0.10, exact_correct: false, valid_format: true };
  }
  VerifyScore { reward: 0.0, exact_correct: false, valid_format: false }
}
