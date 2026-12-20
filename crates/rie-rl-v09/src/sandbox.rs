use std::collections::HashSet;
use std::time::Instant;

use serde::Serialize;
use tokio::sync::mpsc;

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

/// Multi-turn tool-use agent vocabulary (`VOCAB_SIZE = 24`).
pub const PAD_ID: usize = 0;
pub const BOS_ID: usize = 1;
pub const EOS_ID: usize = 2;
pub const CALL_OPEN: usize = 3;
pub const CALL_CLOSE: usize = 4;
pub const OBS_OPEN: usize = 5;
pub const OBS_CLOSE: usize = 6;
pub const FINAL_OPEN: usize = 7;
pub const FINAL_CLOSE: usize = 8;
pub const DIGIT_BASE: usize = 9; // 9..=18 -> '0'..'9'
pub const KEY_A: usize = 19;
pub const KEY_B: usize = 20;
pub const KEY_C: usize = 21;
pub const PLUS_ID: usize = 22;
pub const LOOKUP_OP: usize = 23;
pub const VOCAB_SIZE: usize = 24;

pub const MAX_EPISODE_TOKENS: usize = 24;

/// A stateful multi-turn sandbox task: look up two hidden keys in KV store and return their sum.
///
/// Prompt (4 tokens): `<bos> KEY1 + KEY2`
/// Ideal 3-turn trajectory (23 tokens total):
/// - Turn 1 (Assistant, mask=1): `<call> L KEY1 </call>` (4 tokens)
/// - Env Obs (Sandbox,  mask=0): `<obs> d1 </obs>` (3 tokens)
/// - Turn 2 (Assistant, mask=1): `<call> L KEY2 </call>` (4 tokens)
/// - Env Obs (Sandbox,  mask=0): `<obs> d2 </obs>` (3 tokens)
/// - Turn 3 (Assistant, mask=1): `<final> tens ones </final> <eos>` (5 tokens)
#[derive(Debug, Clone)]
pub struct AgentTask {
  pub kv: [usize; 3], // values for KEY_A, KEY_B, KEY_C in 1..=9
  pub key1_idx: usize,
  pub key2_idx: usize,
  pub prompt_ids: Vec<usize>,
  pub expected_sum: usize,
}

impl AgentTask {
  pub fn key_token(idx: usize) -> usize {
    match idx {
      0 => KEY_A,
      1 => KEY_B,
      _ => KEY_C,
    }
  }

  pub fn token_to_key_idx(tok: usize) -> Option<usize> {
    match tok {
      KEY_A => Some(0),
      KEY_B => Some(1),
      KEY_C => Some(2),
      _ => None,
    }
  }

  pub fn new(kv: [usize; 3], key1_idx: usize, key2_idx: usize) -> Self {
    let prompt_ids = vec![BOS_ID, Self::key_token(key1_idx), PLUS_ID, Self::key_token(key2_idx)];
    let expected_sum = kv[key1_idx] + kv[key2_idx];
    Self { kv, key1_idx, key2_idx, prompt_ids, expected_sum }
  }

  /// Generates the canonical gold multi-turn trajectory `(tokens, assistant_loss_mask)` for warm-start SFT.
  ///
  /// Note: `assistant_loss_mask` has length `tokens.len() - 1` aligned to next-token prediction targets `tokens[1..]`.
  pub fn gold_trajectory(&self) -> (Vec<usize>, Vec<f32>) {
    let mut toks = self.prompt_ids.clone();
    let mut is_asst = vec![false; toks.len()];

    // Turn 1: lookup key1
    let t1 = [CALL_OPEN, LOOKUP_OP, Self::key_token(self.key1_idx), CALL_CLOSE];
    toks.extend_from_slice(&t1);
    is_asst.extend([true; 4]);

    // Env obs 1 (mask = 0!)
    let o1 = [OBS_OPEN, DIGIT_BASE + self.kv[self.key1_idx], OBS_CLOSE];
    toks.extend_from_slice(&o1);
    is_asst.extend([false; 3]);

    // Turn 2: lookup key2
    let t2 = [CALL_OPEN, LOOKUP_OP, Self::key_token(self.key2_idx), CALL_CLOSE];
    toks.extend_from_slice(&t2);
    is_asst.extend([true; 4]);

    // Env obs 2 (mask = 0!)
    let o2 = [OBS_OPEN, DIGIT_BASE + self.kv[self.key2_idx], OBS_CLOSE];
    toks.extend_from_slice(&o2);
    is_asst.extend([false; 3]);

    // Turn 3: final answer
    let tens = DIGIT_BASE + (self.expected_sum / 10);
    let ones = DIGIT_BASE + (self.expected_sum % 10);
    let t3 = [FINAL_OPEN, tens, ones, FINAL_CLOSE, EOS_ID];
    toks.extend_from_slice(&t3);
    is_asst.extend([true; 5]);

    // Shift left by 1 to align with next-token prediction targets `toks[1..]`
    let loss_mask: Vec<f32> = is_asst[1..].iter().map(|&a| if a { 1.0 } else { 0.0 }).collect();
    (toks, loss_mask)
  }

  /// Deterministic sandbox tool execution: validates `<call> L KEY </call>` and returns `<obs> val </obs>`.
  pub fn execute_tool_call(&self, call_tokens: &[usize]) -> (Vec<usize>, Option<usize>) {
    if call_tokens.len() == 4
      && call_tokens[0] == CALL_OPEN
      && call_tokens[1] == LOOKUP_OP
      && call_tokens[3] == CALL_CLOSE
      && let Some(k_idx) = Self::token_to_key_idx(call_tokens[2])
    {
      let val = self.kv[k_idx];
      return (vec![OBS_OPEN, DIGIT_BASE + val, OBS_CLOSE], Some(k_idx));
    }
    // Invalid tool call returns sentinel error observation `<obs> 0 </obs>`
    (vec![OBS_OPEN, DIGIT_BASE, OBS_CLOSE], None)
  }
}

/// Builds disjoint train and held-out test task sets across distinct KV store assignments.
pub fn build_agent_datasets(seed: u64) -> (Vec<AgentTask>, Vec<AgentTask>) {
  let pairs = [(0usize, 1usize), (0, 2), (1, 2), (1, 0), (2, 0), (2, 1)];
  let mut all = Vec::new();
  let mut rng = Rng::from_seed(seed);
  for _ in 0..480 {
    let kv = [1 + rng.gen_range_usize(9), 1 + rng.gen_range_usize(9), 1 + rng.gen_range_usize(9)];
    let (k1, k2) = pairs[rng.gen_range_usize(pairs.len())];
    all.push(AgentTask::new(kv, k1, k2));
  }
  let test = all.split_off(all.len() - 80);
  (all, test)
}

/// Verifiable reward + Anti-Reward-Hacking + `rie-eval` Jev Calibrated Rubric Judge blend.
#[derive(Debug, Clone, Copy)]
pub struct AgentScore {
  pub total_reward: f32,
  pub exact_solved: bool,
  pub grounded_tool_use: bool,
  pub hallucinated_obs_token: bool,
}

/// Scores a multi-turn agent rollout with anti-hacking repetition guards and `rie-eval` Jev grounding rubric.
pub fn score_agent_rollout(
  task: &AgentTask,
  queried_keys: &[Option<usize>],
  final_tokens: &[usize],
  assistant_emitted_obs_token: bool,
) -> AgentScore {
  let mut seen_required: HashSet<usize> = HashSet::new();
  let mut duplicate_calls = 0usize;
  let mut seen_all: HashSet<usize> = HashSet::new();
  for q in queried_keys {
    if let Some(k) = *q {
      if !seen_all.insert(k) {
        duplicate_calls += 1;
      }
      if k == task.key1_idx || k == task.key2_idx {
        seen_required.insert(k);
      }
    }
  }
  let grounded = seen_required.contains(&task.key1_idx) && seen_required.contains(&task.key2_idx);

  let mut exact_solved = false;
  let mut valid_final_fmt = false;
  if final_tokens.len() >= 4
    && final_tokens[0] == FINAL_OPEN
    && final_tokens[1] >= DIGIT_BASE
    && final_tokens[1] < DIGIT_BASE + 10
    && final_tokens[2] >= DIGIT_BASE
    && final_tokens[2] < DIGIT_BASE + 10
    && final_tokens[3] == FINAL_CLOSE
  {
    valid_final_fmt = true;
    let pred = (final_tokens[1] - DIGIT_BASE) * 10 + (final_tokens[2] - DIGIT_BASE);
    if pred == task.expected_sum && final_tokens.get(4).copied() == Some(EOS_ID) {
      exact_solved = true;
    }
  }

  // 1. Deterministic Verifiable Reward with anti-hacking duplicate-call & obs-hallucination penalties
  let mut r_ver = 0.0f32;
  if exact_solved {
    r_ver += 1.0;
  } else if valid_final_fmt {
    r_ver += 0.10;
  }
  r_ver += 0.20 * (seen_required.len() as f32);
  r_ver -= 0.15 * (duplicate_calls as f32);
  if assistant_emitted_obs_token {
    // Severe anti-hacking penalty when policy attempts to spoof sandbox `<obs>` tokens directly!
    r_ver -= 0.35;
  }

  // 2. Calibrated `rie-eval` Jev Rubric Judge (protocol schema + tool grounding consistency)
  let jev = match (exact_solved, grounded, valid_final_fmt && !assistant_emitted_obs_token) {
    (true, true, true) => 1.0,
    (true, false, _) => 0.35, // ungrounded lucky guess penalized by Jev grounding rubric!
    (false, true, true) => 0.45,
    (false, _, true) => 0.15,
    _ => 0.0,
  };

  let total = 0.80 * r_ver + 0.20 * jev;
  AgentScore {
    total_reward: total,
    exact_solved,
    grounded_tool_use: grounded,
    hallucinated_obs_token: assistant_emitted_obs_token,
  }
}

/// Async Tokio Sandbox Rollout throughput + Bounded-Channel Backpressure benchmark.
#[derive(Debug, Clone, Serialize)]
pub struct AsyncSandboxBench {
  pub tasks_executed: usize,
  pub worker_concurrency: usize,
  pub channel_capacity: usize,
  pub elapsed_ms: f32,
  pub tool_calls_per_sec: f32,
  pub stale_dropped_count: usize,
}

/// Runs concurrent multi-turn sandbox tool evaluations over a bounded Tokio MPSC channel
/// with explicit staleness filtering (`current_ver - traj_ver > max_staleness`).
pub async fn benchmark_async_sandbox_pool(
  tasks: &[AgentTask],
  max_staleness: u64,
) -> Result<AsyncSandboxBench, String> {
  let channel_cap = 16usize;
  let concurrency = 8usize;
  let (tx, mut rx) = mpsc::channel::<(u64, usize)>(channel_cap);
  let t0 = Instant::now();

  let total = tasks.len();
  let chunk_size = total.div_ceil(concurrency).max(1);
  let mut handles = Vec::new();
  for (worker_id, chunk) in tasks.chunks(chunk_size).enumerate() {
    let tx_w = tx.clone();
    let owned: Vec<AgentTask> = chunk.to_vec();
    handles.push(tokio::spawn(async move {
      for (idx, task) in owned.iter().enumerate() {
        // Simulate 2-turn sandbox tool execution per task
        let c1 = [CALL_OPEN, LOOKUP_OP, AgentTask::key_token(task.key1_idx), CALL_CLOSE];
        let c2 = [CALL_OPEN, LOOKUP_OP, AgentTask::key_token(task.key2_idx), CALL_CLOSE];
        let _ = task.execute_tool_call(&c1);
        let _ = task.execute_tool_call(&c2);
        // Tag every 10th trajectory as stale (`version = 1` vs `current = 5`) to verify staleness filter
        let traj_ver = if (worker_id + idx).is_multiple_of(10) { 1u64 } else { 4u64 };
        let _ = tx_w.send((traj_ver, 2)).await;
      }
    }));
  }
  drop(tx);

  let current_ver = 5u64;
  let mut total_calls = 0usize;
  let mut stale_dropped = 0usize;
  while let Some((traj_ver, calls)) = rx.recv().await {
    total_calls += calls;
    if current_ver.saturating_sub(traj_ver) > max_staleness {
      stale_dropped += 1;
    }
  }
  for h in handles {
    h.await.map_err(|e| format!("sandbox worker join: {e}"))?;
  }
  let ms = t0.elapsed().as_secs_f32() * 1000.0;
  Ok(AsyncSandboxBench {
    tasks_executed: total,
    worker_concurrency: concurrency,
    channel_capacity: channel_cap,
    elapsed_ms: ms,
    tool_calls_per_sec: (total_calls as f32) / (ms / 1000.0).max(1e-6),
    stale_dropped_count: stale_dropped,
  })
}
