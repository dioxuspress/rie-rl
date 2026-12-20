use crate::games::{BoardGame, Rng};

/// Hyperparameters controlling Arena MCTS PUCT selection, Dirichlet root noise,
/// and Virtual Loss batching.
#[derive(Debug, Clone)]
pub struct MctsConfig {
  pub simulations: usize,
  pub c_puct: f32,
  pub dirichlet_alpha: f32,
  pub dirichlet_eps: f32,
  pub virtual_loss: f32,
  pub vl_batch_size: usize,
}

impl Default for MctsConfig {
  fn default() -> Self {
    Self {
      simulations: 48,
      c_puct: 1.5,
      dirichlet_alpha: 0.3,
      dirichlet_eps: 0.25,
      virtual_loss: 1.0,
      vl_batch_size: 8,
    }
  }
}

/// Cache-friendly flat arena node (zero heap pointers per node).
///
/// Children of a node are allocated contiguously in `ArenaMcts::nodes` at
/// `first_child .. first_child + child_count`, enabling sequential L1 cache scans
/// during PUCT selection.
#[derive(Debug, Clone)]
pub struct MctsNode {
  pub action: u16,
  pub prior: f32,
  pub visits: u32,
  pub value_sum: f32,
  pub virtual_loss_count: u32,
  pub first_child: u32,
  pub child_count: u16,
  pub expanded: bool,
  pub terminal: Option<f32>,
}

impl MctsNode {
  fn new(action: u16, prior: f32) -> Self {
    Self {
      action,
      prior,
      visits: 0,
      value_sum: 0.0,
      virtual_loss_count: 0,
      first_child: 0,
      child_count: 0,
      expanded: false,
      terminal: None,
    }
  }

  /// Effective Q-value from the **parent's** perspective with Virtual Loss applied.
  ///
  /// Because `self.value_sum` accumulates values from `self`'s player-to-move perspective,
  /// the parent maximizes `-self.q_for_self_with_vloss()`, where Virtual Loss pushes the
  /// parent's perceived value down so concurrent paths explore distinct leaves.
  #[inline]
  fn parent_q_eff(&self, vloss: f32) -> f32 {
    let n_eff = self.visits + self.virtual_loss_count;
    if n_eff == 0 {
      return 0.0;
    }
    let parent_value_sum = -self.value_sum - vloss * (self.virtual_loss_count as f32);
    parent_value_sum / (n_eff as f32)
  }

  #[inline]
  fn eff_visits(&self) -> u32 {
    self.visits + self.virtual_loss_count
  }
}

/// Output of a root MCTS search: improved visit policy, visit counts, and root value estimate.
#[derive(Debug, Clone)]
pub struct SearchOutcome {
  pub policy: Vec<f32>,
  pub visits: Vec<u32>,
  pub root_value: f32,
  pub tree_nodes: usize,
  pub eval_batches: usize,
  pub evaluated_leaves: usize,
}

/// Flat contiguous Arena MCTS tree.
pub struct ArenaMcts {
  nodes: Vec<MctsNode>,
}

/// Pending leaf selection awaiting batched neural-network evaluation.
struct PendingLeaf<G: BoardGame> {
  path: Vec<usize>,
  leaf_idx: usize,
  state: G,
  terminal: Option<f32>,
}

impl ArenaMcts {
  pub fn new(capacity_hint: usize) -> Self {
    Self { nodes: Vec::with_capacity(capacity_hint) }
  }

  /// Returns maximum un-reverted virtual loss count across all nodes (must be `0` post-search).
  #[cfg(test)]
  pub fn max_residual_virtual_loss(&self) -> u32 {
    self.nodes.iter().map(|n| n.virtual_loss_count).max().unwrap_or(0)
  }

  fn reset_root(&mut self, terminal: Option<f32>) {
    self.nodes.clear();
    let mut root = MctsNode::new(u16::MAX, 1.0);
    root.terminal = terminal;
    self.nodes.push(root);
  }

  fn select_child_puct(&self, parent_idx: usize, c_puct: f32, vloss: f32) -> Option<usize> {
    let parent = self.nodes.get(parent_idx)?;
    if parent.child_count == 0 {
      return None;
    }
    let start = parent.first_child as usize;
    let end = start + parent.child_count as usize;
    let children = self.nodes.get(start..end)?;

    let mut total_visits = 0u32;
    for child in children {
      total_visits += child.eff_visits();
    }
    let sqrt_total = (total_visits.max(1) as f32).sqrt();

    let mut best_offset = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (offset, child) in children.iter().enumerate() {
      let q = child.parent_q_eff(vloss);
      let u = c_puct * child.prior * sqrt_total / (1.0 + child.eff_visits() as f32);
      let score = q + u;
      if score > best_score {
        best_score = score;
        best_offset = offset;
      }
    }
    Some(start + best_offset)
  }

  fn expand_node(&mut self, node_idx: usize, legal_mask: &[bool], raw_priors: &[f32]) {
    if let Some(node) = self.nodes.get(node_idx)
      && node.expanded
    {
      return;
    }
    let mut sum = 0.0f32;
    let mut legal_actions = Vec::new();
    for (act, &ok) in legal_mask.iter().enumerate() {
      if ok {
        let p = raw_priors.get(act).copied().unwrap_or(0.0).max(0.0);
        legal_actions.push((act, p));
        sum += p;
      }
    }
    let first_child = self.nodes.len() as u32;
    let child_count = legal_actions.len() as u16;
    let uniform = if legal_actions.is_empty() { 0.0 } else { 1.0 / (legal_actions.len() as f32) };
    for (act, p) in legal_actions {
      let prior = if sum > 1e-8 { p / sum } else { uniform };
      self.nodes.push(MctsNode::new(act as u16, prior));
    }
    if let Some(node) = self.nodes.get_mut(node_idx) {
      node.first_child = first_child;
      node.child_count = child_count;
      node.expanded = true;
    }
  }

  fn add_dirichlet_noise_to_root(&mut self, alpha: f32, eps: f32, rng: &mut Rng) {
    if eps <= 0.0 {
      return;
    }
    let (start, count) = match self.nodes.first() {
      Some(root) if root.child_count > 1 => (root.first_child as usize, root.child_count as usize),
      _ => return,
    };
    let noise = rng.sample_dirichlet(count, alpha as f64);
    for (offset, &eta) in noise.iter().enumerate() {
      if let Some(child) = self.nodes.get_mut(start + offset) {
        child.prior = (1.0 - eps) * child.prior + eps * eta;
      }
    }
  }

  fn backup_path(&mut self, path: &[usize], leaf_value: f32, revert_vloss: bool) {
    let mut value = leaf_value;
    for &idx in path.iter().rev() {
      if let Some(node) = self.nodes.get_mut(idx) {
        if revert_vloss {
          node.virtual_loss_count = node.virtual_loss_count.saturating_sub(1);
        }
        node.visits += 1;
        node.value_sum += value;
      }
      value = -value;
    }
  }

  fn build_outcome(
    &self,
    action_space: usize,
    temperature: f32,
    eval_batches: usize,
    evaluated_leaves: usize,
  ) -> SearchOutcome {
    let mut visits = vec![0u32; action_space];
    let mut root_value = 0.0f32;
    if let Some(root) = self.nodes.first() {
      if root.visits > 0 {
        root_value = root.value_sum / (root.visits as f32);
      }
      let start = root.first_child as usize;
      let end = start + root.child_count as usize;
      if let Some(children) = self.nodes.get(start..end) {
        for child in children {
          let act = child.action as usize;
          if act < action_space {
            visits[act] = child.visits;
          }
        }
      }
    }
    let policy = visits_to_policy(&visits, temperature);
    SearchOutcome {
      policy,
      visits,
      root_value,
      tree_nodes: self.nodes.len(),
      eval_batches,
      evaluated_leaves,
    }
  }

  /// Classic single-leaf sequential MCTS (`batch = 1` per neural-network call).
  pub fn search_sequential<G, F>(
    &mut self,
    root_state: &G,
    cfg: &MctsConfig,
    temperature: f32,
    add_noise: bool,
    rng: &mut Rng,
    mut eval_batch: F,
  ) -> Result<SearchOutcome, String>
  where
    G: BoardGame,
    F: FnMut(&[Vec<f32>]) -> Result<(Vec<Vec<f32>>, Vec<f32>), String>,
  {
    let root_term = root_state.terminal_value_for_current();
    self.reset_root(root_term);
    if root_term.is_some() {
      return Ok(self.build_outcome(root_state.action_space(), temperature, 0, 0));
    }

    let enc = root_state.encode_canonical();
    let (priors, values) = eval_batch(&[enc])?;
    let root_prior = priors.first().ok_or_else(|| "missing root prior".to_string())?;
    let root_v = values.first().copied().ok_or_else(|| "missing root value".to_string())?;
    self.expand_node(0, &root_state.legal_mask(), root_prior);
    if add_noise {
      self.add_dirichlet_noise_to_root(cfg.dirichlet_alpha, cfg.dirichlet_eps, rng);
    }
    self.backup_path(&[0], root_v, false);

    let mut eval_batches = 1usize;
    let mut evaluated_leaves = 1usize;

    for _ in 0..cfg.simulations {
      let mut state = root_state.clone();
      let mut node_idx = 0usize;
      let mut path = vec![0usize];

      while let Some(node) = self.nodes.get(node_idx) {
        if !node.expanded || node.terminal.is_some() || node.child_count == 0 {
          break;
        }
        let next_idx = match self.select_child_puct(node_idx, cfg.c_puct, 0.0) {
          Some(i) => i,
          None => break,
        };
        let act = self.nodes[next_idx].action as usize;
        state.apply_action(act)?;
        node_idx = next_idx;
        path.push(node_idx);
      }

      let term = state.terminal_value_for_current();
      if let Some(v) = term {
        if let Some(node) = self.nodes.get_mut(node_idx) {
          node.terminal = Some(v);
        }
        self.backup_path(&path, v, false);
      } else {
        let leaf_enc = state.encode_canonical();
        let (lp, lv) = eval_batch(&[leaf_enc])?;
        eval_batches += 1;
        evaluated_leaves += 1;
        let prior = lp.first().ok_or_else(|| "missing leaf prior".to_string())?;
        let val = lv.first().copied().ok_or_else(|| "missing leaf value".to_string())?;
        self.expand_node(node_idx, &state.legal_mask(), prior);
        self.backup_path(&path, val, false);
      }
    }

    Ok(self.build_outcome(root_state.action_space(), temperature, eval_batches, evaluated_leaves))
  }

  /// Virtual-Loss Batched Arena MCTS: selects `vl_batch_size` leaves per wave using
  /// Virtual Loss repulsion, then evaluates all non-terminal leaves in ONE Burn forward pass.
  pub fn search_batched<G, F>(
    &mut self,
    root_state: &G,
    cfg: &MctsConfig,
    temperature: f32,
    add_noise: bool,
    rng: &mut Rng,
    mut eval_batch: F,
  ) -> Result<SearchOutcome, String>
  where
    G: BoardGame,
    F: FnMut(&[Vec<f32>]) -> Result<(Vec<Vec<f32>>, Vec<f32>), String>,
  {
    let root_term = root_state.terminal_value_for_current();
    self.reset_root(root_term);
    if root_term.is_some() {
      return Ok(self.build_outcome(root_state.action_space(), temperature, 0, 0));
    }

    let enc = root_state.encode_canonical();
    let (priors, values) = eval_batch(&[enc])?;
    let root_prior = priors.first().ok_or_else(|| "missing root prior".to_string())?;
    let root_v = values.first().copied().ok_or_else(|| "missing root value".to_string())?;
    self.expand_node(0, &root_state.legal_mask(), root_prior);
    if add_noise {
      self.add_dirichlet_noise_to_root(cfg.dirichlet_alpha, cfg.dirichlet_eps, rng);
    }
    self.backup_path(&[0], root_v, false);

    let mut eval_batches = 1usize;
    let mut evaluated_leaves = 1usize;
    let wave_cap = cfg.vl_batch_size.max(1);
    let mut done_sims = 0usize;

    while done_sims < cfg.simulations {
      let wave = (cfg.simulations - done_sims).min(wave_cap);
      let mut pending: Vec<PendingLeaf<G>> = Vec::with_capacity(wave);
      let mut nn_encodings: Vec<Vec<f32>> = Vec::with_capacity(wave);
      let mut nn_slots: Vec<usize> = Vec::with_capacity(wave);

      for _ in 0..wave {
        let mut state = root_state.clone();
        let mut node_idx = 0usize;
        let mut path = vec![0usize];
        if let Some(root) = self.nodes.get_mut(0) {
          root.virtual_loss_count += 1;
        }

        while let Some(node) = self.nodes.get(node_idx) {
          if !node.expanded || node.terminal.is_some() || node.child_count == 0 {
            break;
          }
          let next_idx = match self.select_child_puct(node_idx, cfg.c_puct, cfg.virtual_loss) {
            Some(i) => i,
            None => break,
          };
          let act = self.nodes[next_idx].action as usize;
          state.apply_action(act)?;
          node_idx = next_idx;
          if let Some(next_node) = self.nodes.get_mut(node_idx) {
            next_node.virtual_loss_count += 1;
          }
          path.push(node_idx);
        }

        let term = state.terminal_value_for_current();
        if let Some(v) = term
          && let Some(node) = self.nodes.get_mut(node_idx)
        {
          node.terminal = Some(v);
        }
        let slot = pending.len();
        if term.is_none() {
          nn_encodings.push(state.encode_canonical());
          nn_slots.push(slot);
        }
        pending.push(PendingLeaf { path, leaf_idx: node_idx, state, terminal: term });
      }

      if !nn_encodings.is_empty() {
        let (batch_priors, batch_vals) = eval_batch(&nn_encodings)?;
        eval_batches += 1;
        evaluated_leaves += nn_encodings.len();
        for (k, &slot) in nn_slots.iter().enumerate() {
          let leaf = &pending[slot];
          let prior =
            batch_priors.get(k).ok_or_else(|| "missing batched leaf prior".to_string())?;
          let val =
            batch_vals.get(k).copied().ok_or_else(|| "missing batched leaf value".to_string())?;
          self.expand_node(leaf.leaf_idx, &leaf.state.legal_mask(), prior);
          self.backup_path(&leaf.path, val, true);
        }
      }

      for leaf in &pending {
        if let Some(v) = leaf.terminal {
          self.backup_path(&leaf.path, v, true);
        }
      }

      done_sims += wave;
    }

    Ok(self.build_outcome(root_state.action_space(), temperature, eval_batches, evaluated_leaves))
  }
}

/// Runs `states.len()` independent MCTS searches in lockstep, packing every wave across
/// all active games into a SINGLE Burn neural-network forward pass (`M * vl_batch_size` boards).
pub fn search_multi_game_batched<G, F>(
  states: &[G],
  cfg: &MctsConfig,
  temperature: f32,
  add_noise: bool,
  rng: &mut Rng,
  mut eval_batch: F,
) -> Result<(Vec<SearchOutcome>, usize, usize), String>
where
  G: BoardGame,
  F: FnMut(&[Vec<f32>]) -> Result<(Vec<Vec<f32>>, Vec<f32>), String>,
{
  let m = states.len();
  if m == 0 {
    return Ok((Vec::new(), 0, 0));
  }
  let mut trees: Vec<ArenaMcts> =
    (0..m).map(|_| ArenaMcts::new(cfg.simulations * 8 + 16)).collect();
  let mut active: Vec<bool> = vec![false; m];
  let mut root_encs = Vec::with_capacity(m);
  let mut root_indices = Vec::with_capacity(m);

  for (g_idx, state) in states.iter().enumerate() {
    let term = state.terminal_value_for_current();
    trees[g_idx].reset_root(term);
    if term.is_none() {
      active[g_idx] = true;
      root_encs.push(state.encode_canonical());
      root_indices.push(g_idx);
    }
  }

  let mut eval_batches = 0usize;
  let mut evaluated_leaves = 0usize;

  if !root_encs.is_empty() {
    let (priors, values) = eval_batch(&root_encs)?;
    eval_batches += 1;
    evaluated_leaves += root_encs.len();
    for (k, &g_idx) in root_indices.iter().enumerate() {
      let prior = priors.get(k).ok_or_else(|| "missing multi-game root prior".to_string())?;
      let val = values.get(k).copied().ok_or_else(|| "missing multi-game root val".to_string())?;
      trees[g_idx].expand_node(0, &states[g_idx].legal_mask(), prior);
      if add_noise {
        trees[g_idx].add_dirichlet_noise_to_root(cfg.dirichlet_alpha, cfg.dirichlet_eps, rng);
      }
      trees[g_idx].backup_path(&[0], val, false);
    }
  }

  let wave_cap = cfg.vl_batch_size.max(1);
  let mut done_sims = 0usize;
  while done_sims < cfg.simulations {
    let wave = (cfg.simulations - done_sims).min(wave_cap);
    let mut pending: Vec<(usize, PendingLeaf<G>)> = Vec::with_capacity(m * wave);
    let mut nn_encodings: Vec<Vec<f32>> = Vec::with_capacity(m * wave);
    let mut nn_slots: Vec<usize> = Vec::with_capacity(m * wave);

    for (g_idx, root_state) in states.iter().enumerate() {
      if !active[g_idx] {
        continue;
      }
      let tree = &mut trees[g_idx];
      for _ in 0..wave {
        let mut state = root_state.clone();
        let mut node_idx = 0usize;
        let mut path = vec![0usize];
        if let Some(root) = tree.nodes.get_mut(0) {
          root.virtual_loss_count += 1;
        }
        while let Some(node) = tree.nodes.get(node_idx) {
          if !node.expanded || node.terminal.is_some() || node.child_count == 0 {
            break;
          }
          let next_idx = match tree.select_child_puct(node_idx, cfg.c_puct, cfg.virtual_loss) {
            Some(i) => i,
            None => break,
          };
          let act = tree.nodes[next_idx].action as usize;
          state.apply_action(act)?;
          node_idx = next_idx;
          if let Some(next_node) = tree.nodes.get_mut(node_idx) {
            next_node.virtual_loss_count += 1;
          }
          path.push(node_idx);
        }
        let term = state.terminal_value_for_current();
        if let Some(v) = term
          && let Some(node) = tree.nodes.get_mut(node_idx)
        {
          node.terminal = Some(v);
        }
        let slot = pending.len();
        if term.is_none() {
          nn_encodings.push(state.encode_canonical());
          nn_slots.push(slot);
        }
        pending.push((g_idx, PendingLeaf { path, leaf_idx: node_idx, state, terminal: term }));
      }
    }

    if !nn_encodings.is_empty() {
      let (batch_priors, batch_vals) = eval_batch(&nn_encodings)?;
      eval_batches += 1;
      evaluated_leaves += nn_encodings.len();
      for (k, &slot) in nn_slots.iter().enumerate() {
        let (g_idx, ref leaf) = pending[slot];
        let prior =
          batch_priors.get(k).ok_or_else(|| "missing multi-game leaf prior".to_string())?;
        let val =
          batch_vals.get(k).copied().ok_or_else(|| "missing multi-game leaf val".to_string())?;
        trees[g_idx].expand_node(leaf.leaf_idx, &leaf.state.legal_mask(), prior);
        trees[g_idx].backup_path(&leaf.path, val, true);
      }
    }

    for (g_idx, leaf) in &pending {
      if let Some(v) = leaf.terminal {
        trees[*g_idx].backup_path(&leaf.path, v, true);
      }
    }

    done_sims += wave;
  }

  let outcomes = trees
    .iter()
    .enumerate()
    .map(|(i, tree)| {
      tree.build_outcome(states[i].action_space(), temperature, eval_batches, evaluated_leaves)
    })
    .collect();
  Ok((outcomes, eval_batches, evaluated_leaves))
}

/// Converts MCTS root visit counts to a sampling policy with temperature annealing.
pub fn visits_to_policy(visits: &[u32], temperature: f32) -> Vec<f32> {
  let n = visits.len();
  if n == 0 {
    return Vec::new();
  }
  let max_v = visits.iter().copied().max().unwrap_or(0);
  if max_v == 0 {
    return vec![0.0; n];
  }
  if temperature <= 1e-3 {
    let mut policy = vec![0.0f32; n];
    let best_count = visits.iter().filter(|&&v| v == max_v).count() as f32;
    for (i, &v) in visits.iter().enumerate() {
      if v == max_v {
        policy[i] = 1.0 / best_count;
      }
    }
    return policy;
  }
  let inv_t = 1.0 / (temperature as f64);
  let mut weights = vec![0.0f64; n];
  let mut sum = 0.0f64;
  for (i, &v) in visits.iter().enumerate() {
    if v > 0 {
      let w = (v as f64).powf(inv_t);
      weights[i] = w;
      sum += w;
    }
  }
  if sum <= 1e-12 {
    return vec![0.0; n];
  }
  weights.into_iter().map(|w| (w / sum) as f32).collect()
}
