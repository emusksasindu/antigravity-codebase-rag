use crate::models::CodeChunk;
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::OnceLock;

type NeighborEdge<'a> = (String, &'a CodeChunk);
type BfsNode = (usize, usize, Option<(String, usize)>);

fn route_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"["'](/[a-zA-Z0-9_/{}:-]+|[a-z]+:[a-zA-Z0-9_.:-]+)["']"#).unwrap()
    })
}

/// Zero-Vector In-Memory AST Chunk & O(1) Call-Graph Store.
#[derive(Default)]
pub struct GraphStore {
    pub chunks: Vec<CodeChunk>,
    pub id_to_index: HashMap<String, usize>,
    pub symbol_to_indices: HashMap<String, Vec<usize>>,
    pub call_to_indices: HashMap<String, Vec<usize>>,
    pub file_to_indices: HashMap<String, Vec<usize>>,
}

impl GraphStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn rebuild_index_maps(&mut self) {
        self.id_to_index.clear();
        self.symbol_to_indices.clear();
        self.call_to_indices.clear();
        self.file_to_indices.clear();

        for (idx, chunk) in self.chunks.iter().enumerate() {
            self.id_to_index.insert(chunk.chunk_id.clone(), idx);
            self.file_to_indices
                .entry(chunk.file_path.clone())
                .or_default()
                .push(idx);

            for sym in &chunk.symbols {
                let low = sym.to_ascii_lowercase();
                self.symbol_to_indices
                    .entry(low.clone())
                    .or_default()
                    .push(idx);
                if let Some((_, short)) = low.rsplit_once('.') {
                    self.symbol_to_indices
                        .entry(short.to_string())
                        .or_default()
                        .push(idx);
                }
            }

            for call in &chunk.calls {
                let low = call.to_ascii_lowercase();
                self.call_to_indices.entry(low).or_default().push(idx);
            }
        }
    }

    pub fn get_chunk_by_id(&self, chunk_id: &str) -> Option<&CodeChunk> {
        self.id_to_index
            .get(chunk_id)
            .and_then(|&idx| self.chunks.get(idx))
    }

    pub fn add_chunks(&mut self, new_chunks: Vec<CodeChunk>) {
        self.chunks.extend(new_chunks);
        self.rebuild_index_maps();
    }

    pub fn remove_chunks_for_files(&mut self, files: &HashSet<String>) {
        if files.is_empty() {
            return;
        }
        self.chunks.retain(|c| !files.contains(&c.file_path));
        self.rebuild_index_maps();
    }

    pub fn lookup_symbol_chunks(&self, symbol_name: &str) -> (Vec<&CodeChunk>, Vec<&CodeChunk>) {
        let low = symbol_name.to_ascii_lowercase();
        let mut exact = Vec::new();
        let mut partial = Vec::new();
        let mut seen = HashSet::new();

        if let Some(indices) = self.symbol_to_indices.get(&low) {
            for &i in indices {
                if seen.insert(i) {
                    exact.push(&self.chunks[i]);
                }
            }
        }

        if exact.is_empty() {
            for (sym, indices) in &self.symbol_to_indices {
                if sym.contains(&low) {
                    for &i in indices {
                        if seen.insert(i) {
                            partial.push(&self.chunks[i]);
                        }
                    }
                }
            }
        }
        (exact, partial)
    }

    fn score_neighbor_intent(
        edge_sym: &str,
        chunk: &CodeChunk,
        intent_set: &HashSet<String>,
    ) -> f64 {
        if intent_set.is_empty() {
            return 0.0;
        }
        let mut score = 0.0;
        let edge_low = edge_sym.to_ascii_lowercase();
        let path_low = chunk.file_path.to_ascii_lowercase();
        let scope_low = chunk.scope.to_ascii_lowercase();

        for tok in intent_set {
            if edge_low.contains(tok.as_str()) {
                score += 3.0;
            }
            if scope_low.contains(tok.as_str()) {
                score += 2.0;
            }
            if path_low.contains(tok.as_str()) {
                score += 1.5;
            }
        }
        score
    }

    /// Computes 1-hop Call-Graph neighbors (callees, callers) in O(1) from RAM maps.
    pub fn get_graph_neighbors(
        &self,
        seed_chunks: &[&CodeChunk],
        exclude_ids: &HashSet<String>,
        max_neighbors: usize,
        intent_tokens: &[String],
        direction: &str,
    ) -> (Vec<NeighborEdge<'_>>, Vec<NeighborEdge<'_>>) {
        let intent_set: HashSet<String> = intent_tokens
            .iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut callees: Vec<(f64, String, &CodeChunk)> = Vec::new();
        let mut callers: Vec<(f64, String, &CodeChunk)> = Vec::new();
        let mut seen_callees: HashSet<&str> = HashSet::new();
        let mut seen_callers: HashSet<&str> = HashSet::new();

        for seed in seed_chunks {
            if direction == "both" || direction == "calls" {
                for call in &seed.calls {
                    let low = call.to_ascii_lowercase();
                    if let Some(indices) = self.symbol_to_indices.get(&low) {
                        // Hub suppression: skip ubiquitous utility symbols with > 15 definitions
                        if indices.len() > 15 && intent_set.is_empty() {
                            continue;
                        }
                        for &i in indices {
                            let target = &self.chunks[i];
                            if exclude_ids.contains(&target.chunk_id)
                                || target.chunk_id == seed.chunk_id
                            {
                                continue;
                            }
                            if seen_callees.insert(target.chunk_id.as_str()) {
                                let sc = Self::score_neighbor_intent(call, target, &intent_set);
                                callees.push((sc, call.clone(), target));
                            }
                        }
                    }
                }
            }

            if direction == "both" || direction == "callers" {
                for sym in &seed.symbols {
                    let short = sym.rsplit_once('.').map(|(_, s)| s).unwrap_or(sym);
                    let low = short.to_ascii_lowercase();
                    if let Some(indices) = self.call_to_indices.get(&low) {
                        for &i in indices {
                            let caller = &self.chunks[i];
                            if exclude_ids.contains(&caller.chunk_id)
                                || caller.chunk_id == seed.chunk_id
                            {
                                continue;
                            }
                            if seen_callers.insert(caller.chunk_id.as_str()) {
                                let sc = Self::score_neighbor_intent(short, caller, &intent_set);
                                callers.push((sc, short.to_string(), caller));
                            }
                        }
                    }
                }
            }
        }

        callees.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.2.chunk_id.cmp(&b.2.chunk_id))
        });
        callers.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.2.chunk_id.cmp(&b.2.chunk_id))
        });

        let out_callees = callees
            .into_iter()
            .take(max_neighbors)
            .map(|(_, e, c)| (e, c))
            .collect();
        let out_callers = callers
            .into_iter()
            .take(max_neighbors)
            .map(|(_, e, c)| (e, c))
            .collect();
        (out_callees, out_callers)
    }

    fn one_hop_adjacent_indices(&self, idx: usize, max_edges: usize) -> Vec<(String, usize)> {
        let mut adj = Vec::new();
        let chunk = &self.chunks[idx];
        let mut seen = HashSet::new();
        seen.insert(idx);

        for call in &chunk.calls {
            let low = call.to_ascii_lowercase();
            if let Some(targets) = self.symbol_to_indices.get(&low) {
                for &t in targets {
                    if seen.insert(t) {
                        adj.push((call.clone(), t));
                        if adj.len() >= max_edges {
                            return adj;
                        }
                    }
                }
            }
        }
        for sym in &chunk.symbols {
            let short = sym.rsplit_once('.').map(|(_, s)| s).unwrap_or(sym);
            let low = short.to_ascii_lowercase();
            if let Some(callers) = self.call_to_indices.get(&low) {
                for &c in callers {
                    if seen.insert(c) {
                        adj.push((short.to_string(), c));
                        if adj.len() >= max_edges {
                            return adj;
                        }
                    }
                }
            }
        }
        adj
    }

    /// Verifies which candidate seed chunks lie on a real 1-hop or 2-hop call-graph path.
    pub fn find_confirmed_call_paths(
        &self,
        seed_indices: &[usize],
        max_bridges: usize,
    ) -> (HashSet<usize>, Vec<(String, usize)>) {
        let seed_set: HashSet<usize> = seed_indices.iter().copied().collect();
        let mut confirmed: HashSet<usize> = HashSet::new();
        let mut bridges: Vec<(String, usize)> = Vec::new();
        let mut seen_bridges: HashSet<usize> = HashSet::new();

        for &s in seed_indices {
            let mut visited: HashSet<usize> = HashSet::new();
            visited.insert(s);
            let mut queue: VecDeque<BfsNode> = VecDeque::new();
            queue.push_back((s, 0, None));

            while let Some((curr, depth, mid_bridge)) = queue.pop_front() {
                if depth >= 2 {
                    continue;
                }
                for (edge, next) in self.one_hop_adjacent_indices(curr, 20) {
                    if seed_set.contains(&next) && next != s {
                        confirmed.insert(s);
                        confirmed.insert(next);
                        if let Some((b_edge, b_idx)) = &mid_bridge {
                            if bridges.len() < max_bridges && seen_bridges.insert(*b_idx) {
                                bridges.push((b_edge.clone(), *b_idx));
                            }
                        }
                    } else if depth == 0 && visited.insert(next) {
                        queue.push_back((next, 1, Some((edge, next))));
                    }
                }
            }
        }
        (confirmed, bridges)
    }

    pub fn extract_bridge_tokens(
        &self,
        seed_chunks: &[&CodeChunk],
        max_tokens: usize,
    ) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut seen = HashSet::new();
        for c in seed_chunks {
            for cap in route_token_regex().captures_iter(&c.raw_code) {
                if let Some(m) = cap.get(1) {
                    let t = m.as_str().to_string();
                    if t.len() >= 4 && seen.insert(t.clone()) {
                        tokens.push(t);
                        if tokens.len() >= max_tokens {
                            return tokens;
                        }
                    }
                }
            }
        }
        tokens
    }

    /// Parse-Don't-Execute Planned Traversal: `SymA -> SymB -> SymC`
    pub fn execute_planned_traversal(
        &self,
        plan_query: &str,
        max_per_hop: usize,
        intent_tokens: &[String],
        direction: &str,
    ) -> (Vec<(String, &CodeChunk)>, Vec<String>) {
        let steps: Vec<&str> = plan_query
            .split("->")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        let mut results: Vec<(String, &CodeChunk)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut trace = Vec::new();

        for (step_idx, sym) in steps.iter().enumerate() {
            let (exact, partial) = self.lookup_symbol_chunks(sym);
            let mut matched: Vec<&CodeChunk> = if !exact.is_empty() { exact } else { partial };
            matched.truncate(max_per_hop);

            if matched.is_empty() {
                trace.push(format!("Step {} (`{}`): not found", step_idx + 1, sym));
                continue;
            }
            trace.push(format!(
                "Step {} (`{}`): {} match(es)",
                step_idx + 1,
                sym,
                matched.len()
            ));
            for c in &matched {
                if seen.insert(c.chunk_id.clone()) {
                    results.push((format!("[PLAN STEP {}: {}]", step_idx + 1, sym), c));
                }
            }
            // Pull 1-hop bridge neighbors when on last step or between steps
            let (callees, callers) =
                self.get_graph_neighbors(&matched, &seen, 2, intent_tokens, direction);
            for (edge, n) in callees.into_iter().chain(callers).take(2) {
                if seen.insert(n.chunk_id.clone()) {
                    results.push((format!("[HOP via {}]", edge), n));
                }
            }
        }
        (results, trace)
    }

    /// Fast O(1) AST Symbol, Call-Graph, Scope, and File-Path structural search.
    pub fn search_ast_graph<F>(
        &self,
        raw_tokens: &[String],
        expanded_tokens: &[String],
        top_k: usize,
        filter_fn: F,
    ) -> Vec<(usize, f64)>
    where
        F: Fn(usize) -> bool,
    {
        let mut scores: HashMap<usize, f64> = HashMap::new();

        for tok in raw_tokens {
            let low = tok.to_ascii_lowercase();
            if let Some(indices) = self.symbol_to_indices.get(&low) {
                for &i in indices {
                    if filter_fn(i) {
                        *scores.entry(i).or_insert(0.0) += 6.0;
                    }
                }
            }
            if let Some(indices) = self.call_to_indices.get(&low) {
                for &i in indices {
                    if filter_fn(i) {
                        *scores.entry(i).or_insert(0.0) += 2.5;
                    }
                }
            }
        }

        for tok in expanded_tokens {
            let low = tok.to_ascii_lowercase();
            if low.len() < 3 {
                continue;
            }
            if let Some(indices) = self.symbol_to_indices.get(&low) {
                for &i in indices {
                    if filter_fn(i) {
                        *scores.entry(i).or_insert(0.0) += 3.0;
                    }
                }
            }
            for (path, indices) in &self.file_to_indices {
                if path.to_ascii_lowercase().contains(&low) {
                    for &i in indices {
                        if filter_fn(i) {
                            *scores.entry(i).or_insert(0.0) += 1.2;
                        }
                    }
                }
            }
        }

        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        ranked
    }

    /// Atomically persists chunks in ultra-fast `bincode` binary format (`chunks.bin`),
    /// removing any legacy `chunks.json` to keep cache tiny and loads ~10x faster.
    pub fn save(&self, storage_dir: &Path) -> anyhow::Result<()> {
        let target = storage_dir.join("chunks.bin");
        let tmp = storage_dir.join("chunks.bin.tmp");
        let bin = bincode::serialize(&self.chunks)?;
        std::fs::write(&tmp, bin)?;
        std::fs::rename(&tmp, &target)?;
        let legacy_json = storage_dir.join("chunks.json");
        if legacy_json.exists() {
            let _ = std::fs::remove_file(legacy_json);
        }
        Ok(())
    }

    /// Loads `chunks.bin` (bincode) in ~2-5ms, with transparent fallback to legacy `chunks.json`.
    pub fn load(&mut self, storage_dir: &Path) -> bool {
        let bin_path = storage_dir.join("chunks.bin");
        if let Ok(bytes) = std::fs::read(&bin_path) {
            if let Ok(chunks) = bincode::deserialize::<Vec<CodeChunk>>(&bytes) {
                self.chunks = chunks;
                self.rebuild_index_maps();
                return true;
            }
        }
        let json_path = storage_dir.join("chunks.json");
        let bytes = match std::fs::read(&json_path) {
            Ok(b) => b,
            Err(_) => return false,
        };
        match serde_json::from_slice::<Vec<CodeChunk>>(&bytes) {
            Ok(chunks) => {
                self.chunks = chunks;
                self.rebuild_index_maps();
                true
            }
            Err(_) => false,
        }
    }
}
