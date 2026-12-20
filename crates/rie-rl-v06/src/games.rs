use std::f64::consts::PI;
use std::fmt::Write as _;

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
  pub fn next_normal_f64(&mut self) -> f64 {
    let u1 = self.next_f64().max(1e-12);
    let u2 = self.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
  }

  #[inline]
  pub fn gen_range_usize(&mut self, upper: usize) -> usize {
    if upper <= 1 {
      return 0;
    }
    (self.next_u64() as usize) % upper
  }

  /// Marsaglia-Tsang Gamma(shape, scale=1) sampler for exact Dirichlet noise.
  pub fn sample_gamma(&mut self, shape: f64) -> f64 {
    let alpha = shape.max(1e-3);
    if alpha < 1.0 {
      let g = self.sample_gamma(alpha + 1.0);
      let u = self.next_f64().max(1e-12);
      return g * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
      let x = self.next_normal_f64();
      let v_base = 1.0 + c * x;
      if v_base <= 0.0 {
        continue;
      }
      let v = v_base * v_base * v_base;
      let u = self.next_f64().max(1e-12);
      let x2 = x * x;
      if u < 1.0 - 0.0331 * x2 * x2 {
        return d * v;
      }
      if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
        return d * v;
      }
    }
  }

  /// Samples a `k`-dimensional symmetric Dirichlet(alpha) probability vector.
  pub fn sample_dirichlet(&mut self, k: usize, alpha: f64) -> Vec<f32> {
    if k == 0 {
      return Vec::new();
    }
    let mut samples = Vec::with_capacity(k);
    let mut sum = 0.0f64;
    for _ in 0..k {
      let g = self.sample_gamma(alpha);
      samples.push(g);
      sum += g;
    }
    if sum <= 1e-12 {
      return vec![1.0 / (k as f32); k];
    }
    samples.into_iter().map(|g| (g / sum) as f32).collect()
  }

  /// Samples an index according to probability weights.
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

/// Pure-Rust zero-sum two-player perfect-information board game contract.
///
/// Every observation and terminal value is expressed in the **canonical perspective of
/// `current_player`**, so a single policy-value network plays both sides seamlessly.
pub trait BoardGame: Clone + Send + Sync {
  fn name(&self) -> &'static str;
  fn rows(&self) -> usize;
  fn cols(&self) -> usize;
  fn planes(&self) -> usize;
  fn action_space(&self) -> usize;
  fn current_player(&self) -> i8;
  fn legal_mask(&self) -> Vec<bool>;
  fn apply_action(&mut self, action: usize) -> Result<(), String>;
  /// Returns `Some(v)` from the **current player's** perspective if the game has ended
  /// (`+1.0` current player won, `-1.0` current player lost, `0.0` draw).
  fn terminal_value_for_current(&self) -> Option<f32>;
  /// Encodes board into `[planes, rows, cols]` row-major `f32` buffer.
  fn encode_canonical(&self) -> Vec<f32>;
  /// Generates dihedral/mirror data augmentations `(encoded_board, transformed_policy)`.
  fn symmetries(&self, policy: &[f32]) -> Vec<(Vec<f32>, Vec<f32>)>;
  /// Fast deterministic heuristic opponent move for quantitative evaluation.
  fn heuristic_action(&self, rng: &mut Rng) -> usize;
  fn render_ascii(&self) -> String;
}

/// Pure-Rust `Connect4` (6 rows x 7 columns, 7 drop-column actions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Connect4 {
  /// Row-major `6 x 7`, row 0 = top, row 5 = bottom. `0` empty, `+1` P1, `-1` P2.
  board: [i8; 42],
  heights: [u8; 7],
  current: i8,
  moves: u8,
  winner: i8,
}

impl Connect4 {
  pub const ROWS: usize = 6;
  pub const COLS: usize = 7;
  pub const ACTIONS: usize = 7;

  pub fn new() -> Self {
    Self { board: [0; 42], heights: [0; 7], current: 1, moves: 0, winner: 0 }
  }

  #[inline]
  fn idx(r: usize, c: usize) -> usize {
    r * Self::COLS + c
  }

  fn check_win_from(&self, r: usize, c: usize, player: i8) -> bool {
    const DIRS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
    for (dr, dc) in DIRS {
      let mut count = 1usize;
      for sign in [-1isize, 1isize] {
        let mut nr = r as isize + dr * sign;
        let mut nc = c as isize + dc * sign;
        while nr >= 0
          && nr < Self::ROWS as isize
          && nc >= 0
          && nc < Self::COLS as isize
          && self.board[Self::idx(nr as usize, nc as usize)] == player
        {
          count += 1;
          nr += dr * sign;
          nc += dc * sign;
        }
      }
      if count >= 4 {
        return true;
      }
    }
    false
  }

  fn encode_board_slice(board: &[i8; 42], current: i8, flip_h: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * Self::ROWS * Self::COLS];
    let plane_size = Self::ROWS * Self::COLS;
    for r in 0..Self::ROWS {
      for c in 0..Self::COLS {
        let src_c = if flip_h { Self::COLS - 1 - c } else { c };
        let cell = board[Self::idx(r, src_c)];
        let dst = r * Self::COLS + c;
        if cell == current {
          out[dst] = 1.0;
        } else if cell == -current {
          out[plane_size + dst] = 1.0;
        }
        // Plane 2 encodes whether this square is empty (spatial affordance).
        if cell == 0 {
          out[2 * plane_size + dst] = 1.0;
        }
      }
    }
    out
  }

  fn score_window(window: [i8; 4], me: i8) -> i32 {
    let mut mine = 0;
    let mut opp = 0;
    let mut empty = 0;
    for cell in window {
      if cell == me {
        mine += 1;
      } else if cell == -me {
        opp += 1;
      } else {
        empty += 1;
      }
    }
    if mine == 4 {
      1000
    } else if mine == 3 && empty == 1 {
      12
    } else if mine == 2 && empty == 2 {
      3
    } else if opp == 3 && empty == 1 {
      -15
    } else if opp == 2 && empty == 2 {
      -2
    } else {
      0
    }
  }

  fn evaluate_heuristic(&self, me: i8) -> i32 {
    let mut score = 0;
    // Center column control bonus.
    for r in 0..Self::ROWS {
      let cell = self.board[Self::idx(r, 3)];
      if cell == me {
        score += 4;
      } else if cell == -me {
        score -= 4;
      }
    }
    // Horizontal windows
    for r in 0..Self::ROWS {
      for c in 0..=Self::COLS - 4 {
        score += Self::score_window(
          [
            self.board[Self::idx(r, c)],
            self.board[Self::idx(r, c + 1)],
            self.board[Self::idx(r, c + 2)],
            self.board[Self::idx(r, c + 3)],
          ],
          me,
        );
      }
    }
    // Vertical windows
    for c in 0..Self::COLS {
      for r in 0..=Self::ROWS - 4 {
        score += Self::score_window(
          [
            self.board[Self::idx(r, c)],
            self.board[Self::idx(r + 1, c)],
            self.board[Self::idx(r + 2, c)],
            self.board[Self::idx(r + 3, c)],
          ],
          me,
        );
      }
    }
    // Diagonals
    for r in 0..=Self::ROWS - 4 {
      for c in 0..=Self::COLS - 4 {
        score += Self::score_window(
          [
            self.board[Self::idx(r, c)],
            self.board[Self::idx(r + 1, c + 1)],
            self.board[Self::idx(r + 2, c + 2)],
            self.board[Self::idx(r + 3, c + 3)],
          ],
          me,
        );
        score += Self::score_window(
          [
            self.board[Self::idx(r + 3, c)],
            self.board[Self::idx(r + 2, c + 1)],
            self.board[Self::idx(r + 1, c + 2)],
            self.board[Self::idx(r, c + 3)],
          ],
          me,
        );
      }
    }
    score
  }
}

impl Default for Connect4 {
  fn default() -> Self {
    Self::new()
  }
}

impl BoardGame for Connect4 {
  fn name(&self) -> &'static str {
    "Connect4"
  }

  fn rows(&self) -> usize {
    Self::ROWS
  }

  fn cols(&self) -> usize {
    Self::COLS
  }

  fn planes(&self) -> usize {
    3
  }

  fn action_space(&self) -> usize {
    Self::ACTIONS
  }

  fn current_player(&self) -> i8 {
    self.current
  }

  fn legal_mask(&self) -> Vec<bool> {
    if self.winner != 0 || self.moves >= 42 {
      return vec![false; Self::ACTIONS];
    }
    self.heights.iter().map(|&h| (h as usize) < Self::ROWS).collect()
  }

  fn apply_action(&mut self, action: usize) -> Result<(), String> {
    if action >= Self::COLS {
      return Err(format!("Connect4 column out of range: {action}"));
    }
    if self.winner != 0 || self.moves >= 42 {
      return Err("Connect4 game already finished".to_string());
    }
    let h = self.heights[action] as usize;
    if h >= Self::ROWS {
      return Err(format!("Connect4 column {action} is full"));
    }
    let row = Self::ROWS - 1 - h;
    let player = self.current;
    self.board[Self::idx(row, action)] = player;
    self.heights[action] += 1;
    self.moves += 1;
    if self.check_win_from(row, action, player) {
      self.winner = player;
    }
    self.current = -player;
    Ok(())
  }

  fn terminal_value_for_current(&self) -> Option<f32> {
    if self.winner != 0 {
      return Some(if self.winner == self.current { 1.0 } else { -1.0 });
    }
    if self.moves >= 42 {
      return Some(0.0);
    }
    None
  }

  fn encode_canonical(&self) -> Vec<f32> {
    Self::encode_board_slice(&self.board, self.current, false)
  }

  fn symmetries(&self, policy: &[f32]) -> Vec<(Vec<f32>, Vec<f32>)> {
    let orig_board = Self::encode_board_slice(&self.board, self.current, false);
    let flip_board = Self::encode_board_slice(&self.board, self.current, true);
    let mut flip_policy = vec![0.0f32; Self::ACTIONS];
    for c in 0..Self::COLS {
      flip_policy[Self::COLS - 1 - c] = policy.get(c).copied().unwrap_or(0.0);
    }
    vec![(orig_board, policy.to_vec()), (flip_board, flip_policy)]
  }

  fn heuristic_action(&self, rng: &mut Rng) -> usize {
    let legal: Vec<usize> = self
      .legal_mask()
      .iter()
      .enumerate()
      .filter_map(|(i, &ok)| if ok { Some(i) } else { None })
      .collect();
    if legal.is_empty() {
      return 0;
    }
    let me = self.current;
    // 1. Immediate winning drop
    for &c in &legal {
      let mut next = self.clone();
      if next.apply_action(c).is_ok() && next.winner == me {
        return c;
      }
    }
    // 2. Immediate block against opponent 1-move win
    for &c in &legal {
      let mut probe = self.clone();
      probe.current = -me;
      if probe.apply_action(c).is_ok() && probe.winner == -me {
        return c;
      }
    }
    // 3. 1-ply tactical evaluation with slight random tie-break
    let mut best_score = i32::MIN;
    let mut best_moves = Vec::new();
    for &c in &legal {
      let mut next = self.clone();
      if next.apply_action(c).is_ok() {
        let mut sc = next.evaluate_heuristic(me);
        // Penalize moves that hand opponent an immediate winning reply above us.
        let opp_legal = next.legal_mask();
        for (oc, &ok) in opp_legal.iter().enumerate() {
          if ok {
            let mut reply = next.clone();
            if reply.apply_action(oc).is_ok() && reply.winner == -me {
              sc -= 500;
              break;
            }
          }
        }
        if sc > best_score {
          best_score = sc;
          best_moves.clear();
          best_moves.push(c);
        } else if sc == best_score {
          best_moves.push(c);
        }
      }
    }
    let pick = rng.gen_range_usize(best_moves.len());
    best_moves.get(pick).copied().unwrap_or(legal[0])
  }

  fn render_ascii(&self) -> String {
    let mut out = String::new();
    let _ = writeln!(out, " 0 1 2 3 4 5 6");
    for r in 0..Self::ROWS {
      for c in 0..Self::COLS {
        let ch = match self.board[Self::idx(r, c)] {
          1 => 'X',
          -1 => 'O',
          _ => '.',
        };
        let _ = write!(out, " {ch}");
      }
      out.push('\n');
    }
    out
  }
}

/// Pure-Rust `Othello-6x6` (Reversi on 6x6 board, 36 placement squares + pass action 36).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Othello6x6 {
  board: [i8; 36],
  current: i8,
  consecutive_passes: u8,
  finished: bool,
}

impl Othello6x6 {
  pub const SIZE: usize = 6;
  pub const PASS_ACTION: usize = 36;
  pub const ACTIONS: usize = 37;
  const DIRS: [(isize, isize); 8] =
    [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

  pub fn new() -> Self {
    let mut board = [0i8; 36];
    board[2 * 6 + 2] = -1;
    board[3 * 6 + 3] = -1;
    board[2 * 6 + 3] = 1;
    board[3 * 6 + 2] = 1;
    Self { board, current: 1, consecutive_passes: 0, finished: false }
  }

  #[inline]
  fn idx(r: usize, c: usize) -> usize {
    r * Self::SIZE + c
  }

  fn flips_for_move(&self, r: usize, c: usize, player: i8) -> Vec<usize> {
    if self.board[Self::idx(r, c)] != 0 {
      return Vec::new();
    }
    let opp = -player;
    let mut total_flips = Vec::new();
    for (dr, dc) in Self::DIRS {
      let mut nr = r as isize + dr;
      let mut nc = c as isize + dc;
      let mut line = Vec::new();
      while nr >= 0
        && nr < Self::SIZE as isize
        && nc >= 0
        && nc < Self::SIZE as isize
        && self.board[Self::idx(nr as usize, nc as usize)] == opp
      {
        line.push(Self::idx(nr as usize, nc as usize));
        nr += dr;
        nc += dc;
      }
      if !line.is_empty()
        && nr >= 0
        && nr < Self::SIZE as isize
        && nc >= 0
        && nc < Self::SIZE as isize
        && self.board[Self::idx(nr as usize, nc as usize)] == player
      {
        total_flips.extend_from_slice(&line);
      }
    }
    total_flips
  }

  fn has_placement_move(&self, player: i8) -> bool {
    for r in 0..Self::SIZE {
      for c in 0..Self::SIZE {
        if !self.flips_for_move(r, c, player).is_empty() {
          return true;
        }
      }
    }
    false
  }

  fn transform_coord(r: usize, c: usize, rot: usize, flip: bool) -> (usize, usize) {
    let n = Self::SIZE - 1;
    let (mut rr, mut cc) = (r, c);
    for _ in 0..rot {
      let (nr, nc) = (cc, n - rr);
      rr = nr;
      cc = nc;
    }
    if flip {
      cc = n - cc;
    }
    (rr, cc)
  }

  fn encode_with_transform(&self, rot: usize, flip: bool) -> Vec<f32> {
    let mask = self.legal_mask();
    let plane_size = Self::SIZE * Self::SIZE;
    let mut out = vec![0.0f32; 3 * plane_size];
    for r in 0..Self::SIZE {
      for c in 0..Self::SIZE {
        let (tr, tc) = Self::transform_coord(r, c, rot, flip);
        let src = Self::idx(r, c);
        let dst = Self::idx(tr, tc);
        let cell = self.board[src];
        if cell == self.current {
          out[dst] = 1.0;
        } else if cell == -self.current {
          out[plane_size + dst] = 1.0;
        }
        if mask[src] {
          out[2 * plane_size + dst] = 1.0;
        }
      }
    }
    out
  }

  fn disc_diff(&self, player: i8) -> i32 {
    let mut diff = 0i32;
    for &cell in &self.board {
      if cell == player {
        diff += 1;
      } else if cell == -player {
        diff -= 1;
      }
    }
    diff
  }
}

impl Default for Othello6x6 {
  fn default() -> Self {
    Self::new()
  }
}

impl BoardGame for Othello6x6 {
  fn name(&self) -> &'static str {
    "Othello-6x6"
  }

  fn rows(&self) -> usize {
    Self::SIZE
  }

  fn cols(&self) -> usize {
    Self::SIZE
  }

  fn planes(&self) -> usize {
    3
  }

  fn action_space(&self) -> usize {
    Self::ACTIONS
  }

  fn current_player(&self) -> i8 {
    self.current
  }

  fn legal_mask(&self) -> Vec<bool> {
    if self.finished {
      return vec![false; Self::ACTIONS];
    }
    let mut mask = vec![false; Self::ACTIONS];
    let mut any = false;
    for r in 0..Self::SIZE {
      for c in 0..Self::SIZE {
        if !self.flips_for_move(r, c, self.current).is_empty() {
          mask[Self::idx(r, c)] = true;
          any = true;
        }
      }
    }
    if !any {
      mask[Self::PASS_ACTION] = true;
    }
    mask
  }

  fn apply_action(&mut self, action: usize) -> Result<(), String> {
    if self.finished {
      return Err("Othello-6x6 game already finished".to_string());
    }
    if action == Self::PASS_ACTION {
      if self.has_placement_move(self.current) {
        return Err("Othello-6x6 pass illegal while placement moves exist".to_string());
      }
      self.consecutive_passes += 1;
      self.current = -self.current;
      if self.consecutive_passes >= 2 {
        self.finished = true;
      }
      return Ok(());
    }
    if action >= Self::PASS_ACTION {
      return Err(format!("Othello-6x6 action out of range: {action}"));
    }
    let r = action / Self::SIZE;
    let c = action % Self::SIZE;
    let flips = self.flips_for_move(r, c, self.current);
    if flips.is_empty() {
      return Err(format!("Othello-6x6 illegal square ({r}, {c})"));
    }
    self.board[action] = self.current;
    for f in flips {
      self.board[f] = self.current;
    }
    self.consecutive_passes = 0;
    self.current = -self.current;
    let board_full = self.board.iter().all(|&cell| cell != 0);
    if board_full
      || (!self.has_placement_move(self.current) && !self.has_placement_move(-self.current))
    {
      self.finished = true;
    }
    Ok(())
  }

  fn terminal_value_for_current(&self) -> Option<f32> {
    if !self.finished {
      return None;
    }
    let diff = self.disc_diff(self.current);
    if diff > 0 {
      Some(1.0)
    } else if diff < 0 {
      Some(-1.0)
    } else {
      Some(0.0)
    }
  }

  fn encode_canonical(&self) -> Vec<f32> {
    self.encode_with_transform(0, false)
  }

  fn symmetries(&self, policy: &[f32]) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut out = Vec::with_capacity(8);
    for flip in [false, true] {
      for rot in 0..4 {
        let enc = self.encode_with_transform(rot, flip);
        let mut pol = vec![0.0f32; Self::ACTIONS];
        for r in 0..Self::SIZE {
          for c in 0..Self::SIZE {
            let (tr, tc) = Self::transform_coord(r, c, rot, flip);
            pol[Self::idx(tr, tc)] = policy.get(Self::idx(r, c)).copied().unwrap_or(0.0);
          }
        }
        pol[Self::PASS_ACTION] = policy.get(Self::PASS_ACTION).copied().unwrap_or(0.0);
        out.push((enc, pol));
      }
    }
    out
  }

  fn heuristic_action(&self, rng: &mut Rng) -> usize {
    const WEIGHTS: [i32; 36] = [
      40, -10, 8, 8, -10, 40, -10, -16, 2, 2, -16, -10, 8, 2, 3, 3, 2, 8, 8, 2, 3, 3, 2, 8, -10,
      -16, 2, 2, -16, -10, 40, -10, 8, 8, -10, 40,
    ];
    let mask = self.legal_mask();
    let legal: Vec<usize> =
      mask.iter().enumerate().filter_map(|(i, &ok)| if ok { Some(i) } else { None }).collect();
    if legal.is_empty() {
      return Self::PASS_ACTION;
    }
    if legal.len() == 1 {
      return legal[0];
    }
    let me = self.current;
    let mut best_score = i32::MIN;
    let mut best_moves = Vec::new();
    for &act in &legal {
      let mut next = self.clone();
      if next.apply_action(act).is_ok() {
        let mut pos_score = 0i32;
        for (idx, &cell) in next.board.iter().enumerate() {
          if cell == me {
            pos_score += WEIGHTS[idx];
          } else if cell == -me {
            pos_score -= WEIGHTS[idx];
          }
        }
        let opp_mob = next.legal_mask().iter().filter(|&&ok| ok).count() as i32;
        let sc = pos_score - 3 * opp_mob;
        if sc > best_score {
          best_score = sc;
          best_moves.clear();
          best_moves.push(act);
        } else if sc == best_score {
          best_moves.push(act);
        }
      }
    }
    let pick = rng.gen_range_usize(best_moves.len());
    best_moves.get(pick).copied().unwrap_or(legal[0])
  }

  fn render_ascii(&self) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "   0 1 2 3 4 5");
    for r in 0..Self::SIZE {
      let _ = write!(out, "{r} ");
      for c in 0..Self::SIZE {
        let ch = match self.board[Self::idx(r, c)] {
          1 => 'X',
          -1 => 'O',
          _ => '.',
        };
        let _ = write!(out, " {ch}");
      }
      out.push('\n');
    }
    out
  }
}
