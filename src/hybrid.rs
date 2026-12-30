use crate::branch_inspector::BranchInspector;
use crate::graph_store::GraphStore;
use crate::lexical::LexicalStore;
use crate::models::{CodeChunk, SearchResult};
use crate::semantic::SemanticStore;
use globset::Glob;
use std::collections::{HashMap, HashSet};

pub struct HybridSearcher {
    pub rrf_k: f64,
}

impl Default for HybridSearcher {
    fn default() -> Self {
        Self { rrf_k: 60.0 }
    }
}

impl HybridSearcher {
    pub fn new(rrf_k: f64) -> Self {
        Self { rrf_k }
    }

    pub fn matches_file_pattern(file_path: &str, file_pattern: Option<&str>) -> bool {
        let Some(pat) = file_pattern.map(|p| p.trim()).filter(|p| !p.is_empty()) else {
            return true;
        };
        let norm_path = file_path.replace('\\', "/").to_ascii_lowercase();
        let norm_pat = pat.replace('\\', "/").to_ascii_lowercase();

        if norm_pat.ends_with('/') {
            return norm_path.starts_with(&norm_pat)
                || norm_path.contains(&format!("/{}", norm_pat));
        }
        if norm_pat.contains('*') || norm_pat.contains('?') {
            if let Ok(glob) = Glob::new(&norm_pat) {
                let matcher = glob.compile_matcher();
                if matcher.is_match(&norm_path) {
                    return true;
                }
                if let Some(fname) = norm_path.rsplit('/').next() {
                    if matcher.is_match(fname) {
                        return true;
                    }
                }
            }
        }
        norm_path.contains(&norm_pat)
    }

    pub fn expand_code_query(query: &str) -> (Vec<String>, Vec<String>) {
        let raw_tokens: Vec<String> = query
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_string())
            .collect();
        let expanded = LexicalStore::tokenize(query);
        (raw_tokens, expanded)
    }

    fn compute_symbol_and_path_boost(query: &str, chunk: &CodeChunk, raw_tokens: &[String]) -> f64 {
        let q_low = query.trim().to_ascii_lowercase();
        let mut boost = 0.0;
        for sym in &chunk.symbols {
            let s_low = sym.to_ascii_lowercase();
            if s_low == q_low {
                boost += 0.25;
            } else if raw_tokens.iter().any(|t| t.eq_ignore_ascii_case(&s_low)) {
                boost += 0.12;
            }
        }
        let path_low = chunk.file_path.to_ascii_lowercase();
        for tok in raw_tokens {
            let tl = tok.to_ascii_lowercase();
            if tl.len() >= 3 && path_low.contains(&tl) {
                boost += 0.04;
            }
        }
        boost
    }

    fn late_interaction_rerank_score(chunk: &CodeChunk, expanded_tokens: &[String]) -> f64 {
        if expanded_tokens.is_empty() {
            return 0.0;
        }
        let chunk_toks: HashSet<String> = LexicalStore::tokenize(&chunk.embed_text)
            .into_iter()
            .collect();
        if chunk_toks.is_empty() {
            return 0.0;
        }
        let mut hits = 0.0;
        for qt in expanded_tokens {
            if chunk_toks.contains(qt) {
                hits += 1.0;
            } else if chunk_toks.iter().any(|ct| ct.contains(qt.as_str())) {
                hits += 0.5;
            }
        }
        hits / (expanded_tokens.len() as f64)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn search(
        &self,
        graph: &GraphStore,
        lexical: &LexicalStore,
        semantic: &SemanticStore,
        query: &str,
        top_k: usize,
        mode: &str,
        file_pattern: Option<&str>,
        changed_files: Option<&HashSet<String>>,
    ) -> Vec<SearchResult> {
        if graph.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let (raw_tokens, expanded_tokens) = Self::expand_code_query(query);
        let candidate_k = (top_k * 5).max(30);

        let filter_fn = |idx: usize| -> bool {
            graph
                .chunks
                .get(idx)
                .map(|c| {
                    if let Some(changed) = changed_files {
                        let norm = c.file_path.replace('\\', "/");
                        if !changed.contains(&norm) {
                            return false;
                        }
                    }
                    Self::matches_file_pattern(&c.file_path, file_pattern)
                })
                .unwrap_or(false)
        };

        let mut rrf_scores: HashMap<usize, f64> = HashMap::new();

        // 1. Sub-tokenized BM25 Lexical Search
        if mode != "symbol" && mode != "vector" && mode != "semantic" {
            let bm25_hits = lexical.search(query, candidate_k, filter_fn);
            for (rank, (idx, _score)) in bm25_hits.into_iter().enumerate() {
                *rrf_scores.entry(idx).or_insert(0.0) += 1.0 / (self.rrf_k + (rank as f64) + 1.0);
            }
        }

        // 2. O(1) AST Symbol & Call-Graph Structural Search
        if mode != "vector" && mode != "semantic" {
            let ast_hits =
                graph.search_ast_graph(&raw_tokens, &expanded_tokens, candidate_k, filter_fn);
            let ast_weight = if mode == "symbol" { 2.0 } else { 1.15 };
            for (rank, (idx, _score)) in ast_hits.into_iter().enumerate() {
                *rrf_scores.entry(idx).or_insert(0.0) +=
                    ast_weight / (self.rrf_k + (rank as f64) + 1.0);
            }
        }

        // 3. Pure-CPU 128d Semantic Vector Search (Model2Vec / Code-Concept + Subword)
        if mode != "symbol" {
            let sem_hits = semantic.search(query, candidate_k, filter_fn);
            let sem_weight = if mode == "vector" || mode == "semantic" {
                2.0
            } else {
                0.85
            };
            for (rank, (idx, _score)) in sem_hits.into_iter().enumerate() {
                *rrf_scores.entry(idx).or_insert(0.0) +=
                    sem_weight / (self.rrf_k + (rank as f64) + 1.0);
            }
        }

        if rrf_scores.is_empty() {
            return Vec::new();
        }

        // Stage-2 Late-Interaction Reranking + Symbol/Path Boost
        let mut ranked: Vec<(usize, f64)> = rrf_scores
            .into_iter()
            .map(|(idx, base)| {
                let chunk = &graph.chunks[idx];
                let boost = Self::compute_symbol_and_path_boost(query, chunk, &raw_tokens);
                let late = Self::late_interaction_rerank_score(chunk, &expanded_tokens) * 0.08;
                (idx, base + boost + late)
            })
            .collect();

        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Path confirmation & bridge re-seeding on top candidates
        let seed_indices: Vec<usize> = ranked.iter().take(top_k.min(8)).map(|(i, _)| *i).collect();
        let (confirmed, bridges) = graph.find_confirmed_call_paths(&seed_indices, 2);

        let mut seen: HashSet<usize> = HashSet::new();
        let mut results: Vec<SearchResult> = Vec::new();

        for (idx, score) in ranked.into_iter().take(top_k * 2) {
            if !seen.insert(idx) {
                continue;
            }
            let chunk = graph.chunks[idx].clone();
            let badge = if confirmed.contains(&idx) {
                "[CONFIRMED PATH]".to_string()
            } else {
                String::new()
            };
            let risk_banner = if results.len() < 4 {
                BranchInspector::summarize_chunk_risks(&chunk, graph)
            } else {
                String::new()
            };
            results.push(SearchResult {
                chunk,
                score,
                match_badge: badge,
                risk_banner,
            });
        }

        // Inject confirmed bridge chunks if not already included
        for (edge, b_idx) in bridges {
            if seen.insert(b_idx) && filter_fn(b_idx) {
                let chunk = graph.chunks[b_idx].clone();
                let risk_banner = BranchInspector::summarize_chunk_risks(&chunk, graph);
                results.push(SearchResult {
                    chunk,
                    score: 0.05,
                    match_badge: format!("[BRIDGE via {}]", edge),
                    risk_banner,
                });
            }
        }

        // Cross-Boundary Bridge Re-Seeding:
        // Extract high-signal API routes / event keys (e.g. "/api/v1/orders", "event:paid")
        // from top seed chunks and pull matching counterparts across invisible boundaries
        // (e.g. frontend fetch -> backend route handler).
        let seed_chunk_refs: Vec<&CodeChunk> = seed_indices
            .iter()
            .filter_map(|&i| graph.chunks.get(i))
            .collect();
        let bridge_tokens = graph.extract_bridge_tokens(&seed_chunk_refs, 4);
        let mut cross_boundary_added = 0usize;
        for token in &bridge_tokens {
            // Also tag any already-retrieved counterpart chunk from a different file sharing this route/event key
            let primary_file = seed_chunk_refs
                .iter()
                .find(|c| c.raw_code.contains(token.as_str()))
                .map(|c| c.file_path.as_str());
            for r in &mut results {
                if r.match_badge.is_empty()
                    && r.chunk.raw_code.contains(token.as_str())
                    && Some(r.chunk.file_path.as_str()) != primary_file
                {
                    r.match_badge = format!("[BRIDGE via {}]", token);
                }
            }

            if cross_boundary_added >= 2 {
                break;
            }
            for (idx, candidate) in graph.chunks.iter().enumerate() {
                if seen.contains(&idx) || !filter_fn(idx) {
                    continue;
                }
                if candidate.raw_code.contains(token.as_str()) {
                    seen.insert(idx);
                    let risk_banner = BranchInspector::summarize_chunk_risks(candidate, graph);
                    results.push(SearchResult {
                        chunk: candidate.clone(),
                        score: 0.045,
                        match_badge: format!("[BRIDGE via {}]", token),
                        risk_banner,
                    });
                    cross_boundary_added += 1;
                    if cross_boundary_added >= 2 {
                        break;
                    }
                }
            }
        }

        // Re-sort so [CONFIRMED PATH] and [BRIDGE] stay prioritized while preserving score order
        results.sort_by(|a, b| b.score.total_cmp(&a.score));
        results.truncate(top_k * 2);
        results
    }
}
