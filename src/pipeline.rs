use crate::branch_inspector::BranchInspector;
use crate::chunker::SmartCodeChunker;
use crate::config::RagConfig;
use crate::flow_xray;
use crate::git_state::GitHeadState;
use crate::graph_store::GraphStore;
use crate::hybrid::HybridSearcher;
use crate::lexical::LexicalStore;
use crate::models::{CodeChunk, FileState, IndexSummary, SearchResult};
use crate::quality;
use crate::sca;
use crate::semantic::SemanticStore;
use crate::taint;
use crate::tracker::ProgressiveTracker;
use crate::watcher::RepoWatcher;
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

fn py_trace_frame_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"File\s+"([^"]+)",\s+line\s+(\d+)"#).unwrap())
}

fn generic_trace_frame_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"(?:-->\s+|at\s+.*?\(?|\s|^)([A-Za-z0-9_./\\-]+\.(?:rs|py|ts|tsx|js|jsx|go|java|cs|cpp|c)):(\d+)"#).unwrap()
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MetadataBundle {
    #[serde(default)]
    git_head: Option<GitHeadState>,
    files: HashMap<String, FileState>,
}

pub struct CodebaseRagPipeline {
    pub config: RagConfig,
    pub graph: GraphStore,
    pub lexical: LexicalStore,
    pub semantic: SemanticStore,
    pub searcher: HybridSearcher,
    pub current_codebase: Option<PathBuf>,
    pub file_states: HashMap<String, FileState>,
    pub git_head: Option<GitHeadState>,
    pub watcher: Option<RepoWatcher>,
    pub last_synced_at: Option<Instant>,
    pub enable_watcher: bool,
}

impl Default for CodebaseRagPipeline {
    fn default() -> Self {
        Self::new(RagConfig::default())
    }
}

impl CodebaseRagPipeline {
    pub fn new(config: RagConfig) -> Self {
        let rrf_k = config.rrf_k;
        Self {
            config,
            graph: GraphStore::new(),
            lexical: LexicalStore::new(),
            semantic: SemanticStore::new(),
            searcher: HybridSearcher::new(rrf_k),
            current_codebase: None,
            file_states: HashMap::new(),
            git_head: None,
            watcher: None,
            last_synced_at: None,
            enable_watcher: true,
        }
    }

    fn load_metadata(storage_dir: &Path) -> (Option<GitHeadState>, HashMap<String, FileState>) {
        let path = storage_dir.join("metadata.json");
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(_) => return (None, HashMap::new()),
        };
        if let Ok(bundle) = serde_json::from_slice::<MetadataBundle>(&bytes) {
            return (bundle.git_head, bundle.files);
        }
        // Backward compatibility with v2.0 flat HashMap<String, FileState>
        let legacy =
            serde_json::from_slice::<HashMap<String, FileState>>(&bytes).unwrap_or_default();
        (None, legacy)
    }

    fn save_metadata(&self, storage_dir: &Path) -> anyhow::Result<()> {
        let path = storage_dir.join("metadata.json");
        let tmp = storage_dir.join("metadata.json.tmp");
        let bundle = MetadataBundle {
            git_head: self.git_head.clone(),
            files: self.file_states.clone(),
        };
        let json = serde_json::to_vec(&bundle)?;
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    fn ensure_watcher(&mut self, resolved: &Path) {
        if !self.enable_watcher {
            return;
        }
        let need_new = self.watcher.is_none() || self.current_codebase.as_deref() != Some(resolved);
        if need_new {
            self.watcher = Some(RepoWatcher::start(
                resolved,
                self.config.ignored_dirs.clone(),
            ));
        }
    }

    pub fn load_index(&mut self, codebase_dir: &Path) -> bool {
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let Ok(storage_dir) = self.config.resolve_storage_dir(&resolved) else {
            return false;
        };

        self.graph = GraphStore::new();
        self.lexical = LexicalStore::new();
        self.file_states.clear();
        self.git_head = None;
        self.watcher = None;
        self.last_synced_at = None;

        let loaded = self.graph.load(&storage_dir);
        // Auto-prune any legacy Python v1 cache files (`index_meta.json`, `vectors.npy`)
        for legacy in ["index_meta.json", "vectors.npy", "chunks.json"] {
            let p = storage_dir.join(legacy);
            if p.exists() {
                let _ = std::fs::remove_file(p);
            }
        }
        let (head, files) = Self::load_metadata(&storage_dir);
        self.git_head = head;
        self.file_states = files;
        if loaded && !self.graph.is_empty() {
            self.lexical.build_from_chunks(&self.graph.chunks);
            self.semantic.build_from_chunks(&self.graph.chunks);
        }
        self.ensure_watcher(&resolved);
        self.current_codebase = Some(resolved);
        loaded
    }

    pub fn index_codebase(
        &mut self,
        codebase_dir: &Path,
        force_full: bool,
        file_pattern: Option<&str>,
        max_files: Option<usize>,
    ) -> anyhow::Result<IndexSummary> {
        self.index_codebase_internal(codebase_dir, force_full, file_pattern, max_files, false)
    }

    fn index_codebase_internal(
        &mut self,
        codebase_dir: &Path,
        force_full: bool,
        file_pattern: Option<&str>,
        max_files: Option<usize>,
        force_hash_verify: bool,
    ) -> anyhow::Result<IndexSummary> {
        let t0 = Instant::now();
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let storage_dir = self.config.resolve_storage_dir(&resolved)?;

        if force_full {
            self.graph = GraphStore::new();
            self.lexical = LexicalStore::new();
            self.file_states.clear();
            self.git_head = None;
        } else if self.current_codebase.as_deref() != Some(resolved.as_path()) {
            self.load_index(&resolved);
        }

        self.ensure_watcher(&resolved);

        // Detect Git HEAD (returns None cleanly for non-Git local projects)
        let current_head = GitHeadState::detect(&resolved);
        let head_changed = current_head != self.git_head;
        let verify_hashes = force_hash_verify || head_changed;

        let tracker = ProgressiveTracker::new(&resolved, &self.config);
        let mut scanned = tracker.scan_codebase_files();
        if let Some(pat) = file_pattern.filter(|p| !p.trim().is_empty()) {
            scanned.retain(|p| {
                let rel = tracker.to_rel_path(p);
                HybridSearcher::matches_file_pattern(&rel, Some(pat))
            });
        }
        if let Some(limit) = max_files {
            if limit > 0 && scanned.len() > limit {
                scanned.truncate(limit);
            }
        }

        let (report, new_states) =
            tracker.detect_changes(&self.file_states, &scanned, verify_hashes);
        if !force_full && !report.has_changes() && !self.graph.is_empty() {
            if head_changed {
                self.git_head = current_head;
                let _ = self.save_metadata(&storage_dir);
            }
            if let Some(w) = &self.watcher {
                w.clear_dirty();
            }
            self.last_synced_at = Some(Instant::now());
            self.current_codebase = Some(resolved);
            return Ok(IndexSummary {
                added_files: 0,
                modified_files: 0,
                deleted_files: 0,
                unchanged_files: report.unchanged.len(),
                total_files: self.file_states.len(),
                total_chunks: self.graph.len(),
                duration_secs: t0.elapsed().as_secs_f64(),
                up_to_date: true,
            });
        }

        // Always remove any pre-existing chunks for added + modified + deleted files
        // so stale/migrated chunks can NEVER duplicate alongside freshly parsed chunks.
        let stale_files: HashSet<String> = report
            .added
            .iter()
            .chain(report.modified.iter())
            .chain(report.deleted.iter())
            .cloned()
            .collect();
        self.graph.remove_chunks_for_files(&stale_files);

        let files_to_chunk: Vec<String> = report
            .added
            .iter()
            .chain(report.modified.iter())
            .cloned()
            .collect();

        // Parallel AST/structural chunking across all CPU cores via rayon
        let chunker = SmartCodeChunker::new(&self.config);
        let new_chunks: Vec<CodeChunk> = files_to_chunk
            .par_iter()
            .flat_map(|rel| {
                let full = resolved.join(rel);
                chunker.chunk_file(&full, rel)
            })
            .collect();

        self.graph.add_chunks(new_chunks);
        self.lexical.build_from_chunks(&self.graph.chunks);
        self.semantic.build_from_chunks(&self.graph.chunks);
        self.file_states = new_states;
        self.git_head = current_head;
        self.current_codebase = Some(resolved);
        if let Some(w) = &self.watcher {
            w.clear_dirty();
        }
        self.last_synced_at = Some(Instant::now());

        self.graph.save(&storage_dir)?;
        self.save_metadata(&storage_dir)?;

        Ok(IndexSummary {
            added_files: report.added.len(),
            modified_files: report.modified.len(),
            deleted_files: report.deleted.len(),
            unchanged_files: report.unchanged.len(),
            total_files: self.file_states.len(),
            total_chunks: self.graph.len(),
            duration_secs: t0.elapsed().as_secs_f64(),
            up_to_date: false,
        })
    }

    pub fn ensure_ready_and_synced(&mut self, codebase_dir: &Path) -> anyhow::Result<()> {
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        if self.current_codebase.as_deref() != Some(resolved.as_path()) || self.graph.is_empty() {
            let loaded = self.load_index(&resolved);
            if !loaded || self.graph.is_empty() {
                self.index_codebase_internal(&resolved, false, None, None, false)?;
                return Ok(());
            }
        }

        self.ensure_watcher(&resolved);

        // Check Git HEAD state (returns None for non-Git local projects)
        let current_head = GitHeadState::detect(&resolved);
        let head_changed = current_head != self.git_head;

        let (watcher_active, watcher_dirty, watcher_force_hash) = match &self.watcher {
            Some(w) => (w.active, w.is_dirty(), w.take_force_hash_verify()),
            None => (false, false, false),
        };

        let elapsed = self
            .last_synced_at
            .map(|t| t.elapsed())
            .unwrap_or(Duration::from_secs(3600));

        // Enterprise Fast-Path:
        // 1. If OS watcher is active, no dirty event occurred, Git HEAD is unchanged,
        //    and periodic safety sweep (< 30s) hasn't expired -> 0ms disk walk!
        if watcher_active && !watcher_dirty && !head_changed && elapsed < Duration::from_secs(30) {
            return Ok(());
        }

        // 2. Fallback when OS watcher is unavailable (e.g. network drive / permissions):
        //    use a 2s cooldown unless Git HEAD changed.
        if !watcher_active && !head_changed && elapsed < Duration::from_secs(2) {
            return Ok(());
        }

        let _ = self.index_codebase_internal(
            &resolved,
            false,
            None,
            None,
            head_changed || watcher_force_hash,
        );
        Ok(())
    }

    fn parse_page_directive(text: &str) -> (String, usize) {
        let mut page = 1usize;
        let mut parts = Vec::new();
        for tok in text.split_whitespace() {
            if let Some(p_str) = tok.strip_prefix("@page:") {
                if let Ok(p) = p_str.parse::<usize>() {
                    page = p.max(1);
                    continue;
                }
            }
            parts.push(tok);
        }
        (parts.join(" "), page)
    }

    fn parse_graph_directives(text: &str) -> (String, Vec<String>, String) {
        let mut intent = Vec::new();
        let mut direction = "both".to_string();
        let mut parts = Vec::new();
        for tok in text.split_whitespace() {
            if let Some(val) = tok.strip_prefix("@intent=") {
                for t in val.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if t.len() >= 2 {
                        intent.push(t.to_ascii_lowercase());
                    }
                }
            } else if let Some(val) = tok.strip_prefix("@dir=") {
                let v = val.to_ascii_lowercase();
                if matches!(v.as_str(), "calls" | "callers" | "both") {
                    direction = v;
                }
            } else {
                parts.push(tok);
            }
        }
        (parts.join(" "), intent, direction)
    }

    pub fn search_formatted(
        &mut self,
        query: &str,
        codebase_dir: &Path,
        top_k: usize,
        mode: &str,
        file_pattern: Option<&str>,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;

        // Batch query support: `ConceptA || ConceptB`
        if query.contains("||") {
            let sub_queries: Vec<&str> = query
                .split("||")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            let mut combined = String::new();
            let per_q_budget = self.config.inline_char_budget / sub_queries.len().max(1);
            for (i, sq) in sub_queries.iter().enumerate() {
                if i > 0 {
                    combined.push_str("\n---\n\n");
                }
                let res = self.search_single(
                    sq,
                    codebase_dir,
                    top_k.min(3),
                    mode,
                    file_pattern,
                    per_q_budget,
                );
                combined.push_str(&res);
            }
            return Ok(combined);
        }

        Ok(self.search_single(
            query,
            codebase_dir,
            top_k,
            mode,
            file_pattern,
            self.config.inline_char_budget,
        ))
    }

    fn search_single(
        &self,
        raw_query: &str,
        codebase_dir: &Path,
        top_k: usize,
        mode: &str,
        file_pattern: Option<&str>,
        char_budget: usize,
    ) -> String {
        let trimmed = raw_query.trim();

        // 1. Direct O(1) RAM chunk jump: `chunk:<chunk_id>`
        if let Some(cid) = trimmed.strip_prefix("chunk:") {
            let cid = cid.trim();
            if let Some(chunk) = self.graph.get_chunk_by_id(cid) {
                let risk = BranchInspector::summarize_chunk_risks(chunk, &self.graph);
                let sr = SearchResult {
                    chunk: chunk.clone(),
                    score: 1.0,
                    match_badge: "[DIRECT CHUNK]".to_string(),
                    risk_banner: risk,
                };
                return format!(
                    "### Direct In-Memory Chunk (`{}`)\n\n{}",
                    cid,
                    sr.format_markdown(Some(codebase_dir), 1)
                );
            }
            return format!("Chunk `{}` not found in in-memory index.", cid);
        }

        // 2. 1-Hop Call-Graph ego-network jump: `graph:<Symbol> [@intent=...] [@dir=...]`
        if let Some(rest) = trimmed.strip_prefix("graph:") {
            let (sym, intent, dir) = Self::parse_graph_directives(rest.trim());
            let (exact, partial) = self.graph.lookup_symbol_chunks(&sym);
            let seeds = if !exact.is_empty() { exact } else { partial };
            if seeds.is_empty() {
                return format!("No symbol `{}` found in Call-Graph.", sym);
            }
            let exclude: HashSet<String> = seeds.iter().map(|c| c.chunk_id.clone()).collect();
            let (callees, callers) = self
                .graph
                .get_graph_neighbors(&seeds, &exclude, top_k, &intent, &dir);

            let mut out = format!("### 1-Hop Call-Graph for `{}` (dir=`{}`)\n\n", sym, dir);
            let mut rank = 1;
            for (edge, c) in callees {
                let sr = SearchResult {
                    chunk: c.clone(),
                    score: 1.0,
                    match_badge: format!("[CALLS: {}]", edge),
                    risk_banner: BranchInspector::summarize_chunk_risks(c, &self.graph),
                };
                let block = sr.format_markdown(Some(codebase_dir), rank);
                if out.len() + block.len() > char_budget && rank > 1 {
                    out.push_str(&format!(
                        "- `chunk:{}` ({} L{}-L{})\n",
                        c.chunk_id, c.file_path, c.start_line, c.end_line
                    ));
                } else {
                    out.push_str(&block);
                    out.push('\n');
                }
                rank += 1;
            }
            for (edge, c) in callers {
                let sr = SearchResult {
                    chunk: c.clone(),
                    score: 0.9,
                    match_badge: format!("[CALLED BY via {}]", edge),
                    risk_banner: BranchInspector::summarize_chunk_risks(c, &self.graph),
                };
                let block = sr.format_markdown(Some(codebase_dir), rank);
                if out.len() + block.len() > char_budget && rank > 1 {
                    out.push_str(&format!(
                        "- `chunk:{}` ({} L{}-L{})\n",
                        c.chunk_id, c.file_path, c.start_line, c.end_line
                    ));
                } else {
                    out.push_str(&block);
                    out.push('\n');
                }
                rank += 1;
            }
            return out;
        }

        // 3. Planned Multi-Hop Traversal: `plan:<SymA -> SymB -> SymC>`
        if let Some(rest) = trimmed.strip_prefix("plan:") {
            let (plan_q, intent, dir) = Self::parse_graph_directives(rest.trim());
            let (hits, trace) = self
                .graph
                .execute_planned_traversal(&plan_q, 2, &intent, &dir);
            let mut out = format!(
                "### Planned Graph Traversal (`{}`)\n- Trace: {}\n\n",
                plan_q,
                trace.join(" → ")
            );
            for (idx, (badge, c)) in hits.into_iter().enumerate() {
                let sr = SearchResult {
                    chunk: c.clone(),
                    score: 1.0 - (idx as f64) * 0.05,
                    match_badge: badge,
                    risk_banner: BranchInspector::summarize_chunk_risks(c, &self.graph),
                };
                let block = sr.format_markdown(Some(codebase_dir), idx + 1);
                if out.len() + block.len() > char_budget && idx > 0 {
                    out.push_str(&format!(
                        "- `chunk:{}` → `{}` (L{}-L{})\n",
                        c.chunk_id, c.file_path, c.start_line, c.end_line
                    ));
                } else {
                    out.push_str(&block);
                    out.push('\n');
                }
            }
            return out;
        }

        // 3b. Stack-Trace / Compiler-Error Auto-Resolver (`trace:<error>` or auto-detected frames)
        let trace_input = trimmed.strip_prefix("trace:").unwrap_or(trimmed);
        let frames = Self::extract_trace_frames(trace_input);
        if trimmed.starts_with("trace:") || !frames.is_empty() {
            if let Some(resolved_trace) =
                self.resolve_trace_frames(&frames, trace_input, codebase_dir, char_budget)
            {
                return resolved_trace;
            }
        }

        // 4. Standard 3-Way Hybrid (BM25 + AST Graph + 128d Semantic) Search with `@page:N` & `@changed`
        let (clean_q, page) = Self::parse_page_directive(trimmed);
        let (effective_pat, changed_set) = if file_pattern
            .map(|p| p.trim().eq_ignore_ascii_case("@changed"))
            .unwrap_or(false)
        {
            (None, GitHeadState::changed_files(codebase_dir))
        } else {
            (file_pattern, None)
        };

        let all_results = self.searcher.search(
            &self.graph,
            &self.lexical,
            &self.semantic,
            &clean_q,
            top_k * page,
            mode,
            effective_pat,
            changed_set.as_ref(),
        );

        if all_results.is_empty() {
            return format!("No matches found for `{}`.", clean_q);
        }

        let start_idx = (page - 1) * top_k;
        let slice = if start_idx < all_results.len() {
            &all_results[start_idx..]
        } else {
            &[]
        };

        let mut out = format!(
            "### Code Search Results ({} matches for `{}`{})\n\n",
            slice.len().min(top_k),
            clean_q,
            if page > 1 {
                format!(" [Page {}]", page)
            } else {
                String::new()
            }
        );

        let mut shown = Vec::new();
        let mut overflow = Vec::new();

        for (i, sr) in slice.iter().take(top_k).enumerate() {
            let block = sr.format_markdown(Some(codebase_dir), start_idx + i + 1);
            if out.len() + block.len() <= char_budget || shown.is_empty() {
                out.push_str(&block);
                out.push('\n');
                shown.push(sr);
            } else {
                overflow.push(sr);
            }
        }

        if !overflow.is_empty() {
            out.push_str(&format!(
                "#### 📌 Overflow Matches (Inline Budget Reached — Run `query=\"chunk:<id>\"` or `query=\"{} @page:{}\"`)\n",
                clean_q,
                page + 1
            ));
            for sr in &overflow {
                out.push_str(&format!(
                    "- `chunk:{}` → `{}` (L{}-L{}) `{}` [Score: {:.4}]\n",
                    sr.chunk.chunk_id,
                    sr.chunk.file_path,
                    sr.chunk.start_line,
                    sr.chunk.end_line,
                    sr.chunk.scope,
                    sr.score
                ));
            }
            out.push('\n');
        }

        // 1-Hop Next Graph Hops footer
        let seed_chunks: Vec<&CodeChunk> = shown.iter().map(|r| &r.chunk).collect();
        let exclude: HashSet<String> = shown.iter().map(|r| r.chunk.chunk_id.clone()).collect();
        let (callees, callers) =
            self.graph
                .get_graph_neighbors(&seed_chunks, &exclude, 3, &[], "both");
        if !callees.is_empty() || !callers.is_empty() {
            out.push_str("#### 🧭 Next Graph Hops (1-Hop Call-Graph Pointers)\n");
            for (edge, c) in callees.into_iter().take(3) {
                out.push_str(&format!(
                    "- **Calls** `{}` → `chunk:{}` (`{}` L{}-L{})\n",
                    edge, c.chunk_id, c.file_path, c.start_line, c.end_line
                ));
            }
            for (edge, c) in callers.into_iter().take(3) {
                out.push_str(&format!(
                    "- **Called By** `{}` (uses `{}`) → `chunk:{}` (`{}` L{}-L{})\n",
                    c.scope, edge, c.chunk_id, c.file_path, c.start_line, c.end_line
                ));
            }
        }

        out
    }

    fn extract_trace_frames(text: &str) -> Vec<(String, usize)> {
        let mut frames = Vec::new();
        let mut seen = HashSet::new();

        for cap in py_trace_frame_regex().captures_iter(text) {
            if let (Some(f), Some(l)) = (cap.get(1), cap.get(2)) {
                if let Ok(line_no) = l.as_str().parse::<usize>() {
                    let norm = f.as_str().replace('\\', "/");
                    if seen.insert((norm.clone(), line_no)) {
                        frames.push((norm, line_no));
                    }
                }
            }
        }
        for cap in generic_trace_frame_regex().captures_iter(text) {
            if let (Some(f), Some(l)) = (cap.get(1), cap.get(2)) {
                if let Ok(line_no) = l.as_str().parse::<usize>() {
                    let norm = f.as_str().replace('\\', "/");
                    if seen.insert((norm.clone(), line_no)) {
                        frames.push((norm, line_no));
                    }
                }
            }
        }
        frames
    }

    fn resolve_trace_frames(
        &self,
        frames: &[(String, usize)],
        _raw: &str,
        codebase_dir: &Path,
        char_budget: usize,
    ) -> Option<String> {
        if frames.is_empty() {
            return None;
        }
        let mut matched: Vec<(&CodeChunk, usize)> = Vec::new();
        let mut seen_chunks = HashSet::new();

        for (raw_file, line_no) in frames {
            let low_target = raw_file.to_ascii_lowercase();
            for (rel_path, indices) in &self.graph.file_to_indices {
                let low_rel = rel_path.replace('\\', "/").to_ascii_lowercase();
                if low_target == low_rel || low_target.ends_with(&format!("/{}", low_rel)) {
                    for &idx in indices {
                        let c = &self.graph.chunks[idx];
                        if *line_no >= c.start_line
                            && *line_no <= c.end_line
                            && seen_chunks.insert(c.chunk_id.clone())
                        {
                            matched.push((c, *line_no));
                        }
                    }
                }
            }
        }

        if matched.is_empty() {
            return None;
        }

        let mut out = format!(
            "### Stack-Trace / Compiler-Error Root-Cause Resolver ({} frame(s) matched)\n\n",
            matched.len()
        );
        for (i, (chunk, line_no)) in matched.iter().enumerate() {
            let sr = SearchResult {
                chunk: (*chunk).clone(),
                score: 1.0,
                match_badge: format!("[TRACE FRAME L{}]", line_no),
                risk_banner: BranchInspector::summarize_chunk_risks(chunk, &self.graph),
            };
            let block = sr.format_markdown(Some(codebase_dir), i + 1);
            if out.len() + block.len() > char_budget && i > 0 {
                out.push_str(&format!(
                    "- `chunk:{}` → `{}:L{}` (`{}`)\n",
                    chunk.chunk_id, chunk.file_path, line_no, chunk.scope
                ));
            } else {
                out.push_str(&block);
                out.push('\n');
            }
        }

        // Attach 1-hop callers for root-cause chain
        let seeds: Vec<&CodeChunk> = matched.iter().map(|(c, _)| *c).collect();
        let (_, callers) = self
            .graph
            .get_graph_neighbors(&seeds, &seen_chunks, 3, &[], "callers");
        if !callers.is_empty() {
            out.push_str("#### 🧭 Upstream Callers of Error Frames\n");
            for (edge, c) in callers {
                out.push_str(&format!(
                    "- **Called By** `{}` (uses `{}`) → `chunk:{}` (`{}` L{}-L{})\n",
                    c.scope, edge, c.chunk_id, c.file_path, c.start_line, c.end_line
                ));
            }
        }

        Some(out)
    }

    /// Computes true iterative Graph-RAG PageRank centrality across files using
    /// cross-file symbol calls and imports (damping = 0.85, 20 iterations).
    pub fn compute_file_pagerank(&self, rel_files: &[String]) -> HashMap<String, f64> {
        let n = rel_files.len();
        if n == 0 {
            return HashMap::new();
        }
        let file_to_idx: HashMap<&str, usize> = rel_files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i))
            .collect();

        // Build directed adjacency list: caller_file -> set of callee_file indices
        let mut out_edges: Vec<HashSet<usize>> = vec![HashSet::new(); n];
        for (src_idx, rel) in rel_files.iter().enumerate() {
            let Some(chunk_indices) = self.graph.file_to_indices.get(rel) else {
                continue;
            };
            for &ci in chunk_indices {
                let chunk = &self.graph.chunks[ci];
                for call in &chunk.calls {
                    let low = call.to_ascii_lowercase();
                    if let Some(target_chunks) = self.graph.symbol_to_indices.get(&low) {
                        for &tc in target_chunks {
                            let target_file = self.graph.chunks[tc].file_path.as_str();
                            if let Some(&dst_idx) = file_to_idx.get(target_file) {
                                if dst_idx != src_idx {
                                    out_edges[src_idx].insert(dst_idx);
                                }
                            }
                        }
                    }
                }
                for imp in &chunk.imports {
                    let stem = imp
                        .rsplit(['.', ':', '/'])
                        .next()
                        .unwrap_or(imp)
                        .to_ascii_lowercase();
                    if stem.len() < 2 {
                        continue;
                    }
                    for (dst_idx, cand) in rel_files.iter().enumerate() {
                        if dst_idx == src_idx {
                            continue;
                        }
                        let cand_stem = Path::new(cand)
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if cand_stem == stem {
                            out_edges[src_idx].insert(dst_idx);
                        }
                    }
                }
            }
        }

        let d = 0.85_f64;
        let inv_n = 1.0 / (n as f64);
        let mut ranks = vec![inv_n; n];

        for _ in 0..20 {
            let mut next = vec![(1.0 - d) * inv_n; n];
            let mut dangling_sum = 0.0;
            for (u, edges) in out_edges.iter().enumerate() {
                if edges.is_empty() {
                    dangling_sum += ranks[u];
                } else {
                    let share = d * ranks[u] / (edges.len() as f64);
                    for &v in edges {
                        next[v] += share;
                    }
                }
            }
            if dangling_sum > 0.0 {
                let leak = d * dangling_sum * inv_n;
                for r in &mut next {
                    *r += leak;
                }
            }
            ranks = next;
        }

        rel_files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.clone(), ranks[i]))
            .collect()
    }

    pub fn get_repo_map(
        &mut self,
        codebase_dir: &Path,
        file_pattern: Option<&str>,
        max_files: usize,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let (clean_pat, page) = file_pattern
            .map(Self::parse_page_directive)
            .unwrap_or_else(|| (String::new(), 1));
        let pat_opt = if clean_pat.is_empty() {
            None
        } else {
            Some(clean_pat.as_str())
        };

        let (effective_pat, changed_set) = if pat_opt
            .map(|p| p.eq_ignore_ascii_case("@changed"))
            .unwrap_or(false)
        {
            (None, GitHeadState::changed_files(codebase_dir))
        } else {
            (pat_opt, None)
        };

        let mut files: Vec<String> = self
            .file_states
            .keys()
            .filter(|f| {
                if let Some(ref changed) = changed_set {
                    if !changed.contains(&f.replace('\\', "/")) {
                        return false;
                    }
                }
                HybridSearcher::matches_file_pattern(f, effective_pat)
            })
            .cloned()
            .collect();

        // Rank files by true Cross-File Dependency PageRank centrality
        let pagerank = self.compute_file_pagerank(&files);
        files.sort_by(|a, b| {
            let ra = pagerank.get(a).copied().unwrap_or(0.0);
            let rb = pagerank.get(b).copied().unwrap_or(0.0);
            rb.total_cmp(&ra).then_with(|| a.cmp(b))
        });

        let total_files = files.len();
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let repo_name = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("codebase");

        let mut out = format!(
            "### Repository Structural Map for `{}` ({} files{})\n\n",
            repo_name,
            total_files,
            if page > 1 {
                format!(" [Page {}]", page)
            } else {
                String::new()
            }
        );

        let chunker = SmartCodeChunker::new(&self.config);
        let skip = (page - 1) * 5;

        for (shown, rel) in files.iter().skip(skip).take(max_files).enumerate() {
            let full = resolved.join(rel);
            let line_count = std::fs::read_to_string(&full)
                .map(|s| s.lines().count())
                .unwrap_or(0);
            let abs_str = full.to_string_lossy();
            let cleaned = abs_str
                .strip_prefix(r"\\?\")
                .unwrap_or(&abs_str)
                .replace('\\', "/");

            let mut entry = format!(
                "- **[{}](file:///{})** ({} lines)\n",
                rel, cleaned, line_count
            );
            for o in chunker.extract_file_outline(&full, rel) {
                let indent = if o.parent.is_empty() { "  " } else { "    " };
                let doc = if o.docstring.is_empty() {
                    String::new()
                } else {
                    format!(" — *{}*", o.docstring)
                };
                entry.push_str(&format!(
                    "{}- [L{}-L{}](file:///{}#L{}-L{}) `{}`{}\n",
                    indent,
                    o.start_line,
                    o.end_line,
                    cleaned,
                    o.start_line,
                    o.end_line,
                    o.signature,
                    doc
                ));
            }

            if out.len() + entry.len() > self.config.inline_char_budget && shown > 0 {
                let remaining = total_files.saturating_sub(skip + shown);
                out.push_str(&format!(
                    "\n#### 🧭 Next Repo Map Hops ({} more files — Run `file_pattern=\"@page:{}\"` or filter by file)\n",
                    remaining,
                    page + 1
                ));
                break;
            }
            out.push_str(&entry);
        }

        Ok(out)
    }

    pub fn lookup_symbol(
        &mut self,
        symbol_name: &str,
        codebase_dir: &Path,
        include_usages: bool,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let (exact, partial) = self.graph.lookup_symbol_chunks(symbol_name);
        let defs = if !exact.is_empty() { exact } else { partial };

        let mut out = format!("### Symbol Lookup: `{}`\n\n", symbol_name);
        if defs.is_empty() {
            out.push_str("No exact or partial definitions found in AST index.\n");
        } else {
            out.push_str(&format!("#### Definitions ({})\n", defs.len()));
            for (i, c) in defs.iter().take(4).enumerate() {
                let sr = SearchResult {
                    chunk: (*c).clone(),
                    score: 1.0,
                    match_badge: "[DEFINITION]".to_string(),
                    risk_banner: BranchInspector::summarize_chunk_risks(c, &self.graph),
                };
                out.push_str(&sr.format_markdown(Some(codebase_dir), i + 1));
                out.push('\n');
            }
        }

        if include_usages {
            let short = symbol_name
                .rsplit_once('.')
                .map(|(_, s)| s)
                .unwrap_or(symbol_name);
            let low = short.to_ascii_lowercase();
            let mut usages = Vec::new();
            if let Some(indices) = self.graph.call_to_indices.get(&low) {
                for &idx in indices.iter().take(25) {
                    let c = &self.graph.chunks[idx];
                    for (offset, line) in c.raw_code.lines().enumerate() {
                        let t = line.trim();
                        if t.starts_with('#') || t.starts_with("//") {
                            continue;
                        }
                        if line.contains(short) {
                            usages.push((
                                c.file_path.clone(),
                                c.start_line + offset,
                                t.chars().take(100).collect::<String>(),
                                c.chunk_id.clone(),
                            ));
                            break;
                        }
                    }
                }
            }
            out.push_str(&format!("\n#### Usages ({})\n", usages.len()));
            for (fp, ln, preview, cid) in usages.into_iter().take(20) {
                out.push_str(&format!(
                    "- `{}:L{}` — `{}` (`chunk:{}`)\n",
                    fp, ln, preview, cid
                ));
            }
        }

        Ok(out)
    }

    pub fn inspect_branches(
        &mut self,
        symbol_name: &str,
        file_path: Option<&str>,
        codebase_dir: &Path,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;

        if let Some(fp) = file_path.filter(|s| !s.trim().is_empty()) {
            let full = if Path::new(fp).is_absolute() {
                PathBuf::from(fp)
            } else {
                codebase_dir.join(fp)
            };
            if let Ok(content) = std::fs::read_to_string(&full) {
                let res = BranchInspector::inspect(&content, symbol_name, fp, Some(&self.graph), 0);
                return Ok(res.format_report());
            }
        }

        let (exact, partial) = self.graph.lookup_symbol_chunks(symbol_name);
        let target = exact.first().or_else(|| partial.first());
        let Some(chunk) = target else {
            return Ok(format!(
                "Symbol `{}` not found in codebase index. Pass `file_path` to inspect directly.",
                symbol_name
            ));
        };

        let res = BranchInspector::inspect(
            &chunk.raw_code,
            symbol_name,
            &chunk.file_path,
            Some(&self.graph),
            chunk.start_line.saturating_sub(1),
        );
        Ok(res.format_report())
    }

    pub fn status(&mut self, codebase_dir: &Path) -> anyhow::Result<String> {
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let storage_dir = self.config.resolve_storage_dir(&resolved)?;
        if self.current_codebase.as_deref() != Some(resolved.as_path()) {
            self.load_index(&resolved);
        }
        let current_head = GitHeadState::detect(&resolved);
        let head_changed = current_head != self.git_head;
        let tracker = ProgressiveTracker::new(&resolved, &self.config);
        let scanned = tracker.scan_codebase_files();
        let (report, _) = tracker.detect_changes(&self.file_states, &scanned, head_changed);

        let status_label = if self.graph.is_empty() {
            "[NOT INDEXED]"
        } else if report.has_changes() || head_changed {
            "[PENDING CHANGES]"
        } else {
            "[IN SYNC]"
        };

        let git_label = match &current_head {
            Some(h) => h.display_label(),
            None => "Non-Git Local Project (Filesystem Sync)".to_string(),
        };
        let sync_mode = match &self.watcher {
            Some(w) if w.active => "OS File Watcher (Active + 30s Safety Sweep)",
            _ => "Filesystem Fallback (2s Cooldown)",
        };

        Ok(format!(
            "Codebase RAG Status for `{}`:\n- Status: {}\n- Engine: Rust v3.2 (tree-sitter AST + BM25 + Call-Graph + Model2Vec + SonarQube Quality/SCA)\n- Semantic Layer: {}\n- Cache Format: bincode (`chunks.bin`)\n- Git State: {}\n- Sync Mode: {}\n- Total Source Files: {}\n- Indexed Files in DB: {}\n- Total Chunks: {}\n- Pending Changes -> Added: {}, Modified: {}, Deleted: {}\n- Storage Location: `{}`",
            codebase_dir.display(),
            status_label,
            self.semantic.mode_label(),
            git_label,
            sync_mode,
            scanned.len(),
            self.file_states.len(),
            self.graph.len(),
            report.added.len(),
            report.modified.len(),
            report.deleted.len(),
            storage_dir.display()
        ))
    }

    pub fn quality_gate(
        &mut self,
        codebase_dir: &Path,
        file_pattern: Option<&str>,
        max_complexity: usize,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let (effective_pat, changed_set) = if file_pattern
            .map(|p| p.trim().eq_ignore_ascii_case("@changed"))
            .unwrap_or(false)
        {
            (None, GitHeadState::changed_files(codebase_dir))
        } else {
            (file_pattern, None)
        };

        let filtered: Vec<&CodeChunk> = self
            .graph
            .chunks
            .iter()
            .filter(|c| {
                if let Some(ref changed) = changed_set {
                    if !changed.contains(&c.file_path.replace('\\', "/")) {
                        return false;
                    }
                }
                HybridSearcher::matches_file_pattern(&c.file_path, effective_pat)
            })
            .collect();

        Ok(quality::run_quality_gate(
            &filtered,
            max_complexity,
            self.config.inline_char_budget,
        ))
    }

    pub fn duplication_audit(
        &mut self,
        codebase_dir: &Path,
        file_pattern: Option<&str>,
        min_lines: usize,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let files: Vec<String> = self
            .file_states
            .keys()
            .filter(|f| HybridSearcher::matches_file_pattern(f, file_pattern))
            .cloned()
            .collect();
        Ok(quality::run_duplication_audit(
            &resolved,
            &files,
            min_lines,
            self.config.inline_char_budget,
        ))
    }

    pub fn hotspots_audit(
        &mut self,
        codebase_dir: &Path,
        file_pattern: Option<&str>,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let files: Vec<String> = self
            .file_states
            .keys()
            .filter(|f| HybridSearcher::matches_file_pattern(f, file_pattern))
            .cloned()
            .collect();
        Ok(quality::run_hotspots_audit(
            &resolved,
            &self.graph,
            &files,
            self.config.inline_char_budget,
        ))
    }

    pub fn dependency_audit(
        &mut self,
        codebase_dir: &Path,
        force_refresh: bool,
    ) -> anyhow::Result<String> {
        let resolved = codebase_dir
            .canonicalize()
            .unwrap_or_else(|_| codebase_dir.to_path_buf());
        let storage_dir = self.config.resolve_storage_dir(&resolved)?;
        Ok(sca::run_dependency_audit(
            &resolved,
            &storage_dir,
            force_refresh,
        ))
    }

    pub fn taint_audit(
        &mut self,
        codebase_dir: &Path,
        file_pattern: Option<&str>,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        let (effective_pat, changed_set) = if file_pattern
            .map(|p| p.trim().eq_ignore_ascii_case("@changed"))
            .unwrap_or(false)
        {
            (None, GitHeadState::changed_files(codebase_dir))
        } else {
            (file_pattern, None)
        };

        let filtered: Vec<&CodeChunk> = self
            .graph
            .chunks
            .iter()
            .filter(|c| {
                if let Some(ref changed) = changed_set {
                    if !changed.contains(&c.file_path.replace('\\', "/")) {
                        return false;
                    }
                }
                HybridSearcher::matches_file_pattern(&c.file_path, effective_pat)
            })
            .collect();

        Ok(taint::run_taint_audit(
            &filtered,
            &self.graph,
            self.config.inline_char_budget,
        ))
    }

    pub fn trace_flow(
        &mut self,
        symbol_name: &str,
        file_path: Option<&str>,
        codebase_dir: &Path,
        max_depth: usize,
    ) -> anyhow::Result<String> {
        self.ensure_ready_and_synced(codebase_dir)?;
        Ok(flow_xray::run_flow_xray(
            &self.graph,
            symbol_name,
            file_path,
            max_depth,
            self.config.inline_char_budget,
        ))
    }
}
