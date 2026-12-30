use crate::config::RagConfig;
use crate::models::{ChangeReport, FileState};
use ignore::WalkBuilder;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;
use xxhash_rust::xxh3::xxh3_64;

pub struct ProgressiveTracker<'a> {
    pub codebase_root: PathBuf,
    pub config: &'a RagConfig,
}

impl<'a> ProgressiveTracker<'a> {
    pub fn new(codebase_root: &Path, config: &'a RagConfig) -> Self {
        let resolved = codebase_root
            .canonicalize()
            .unwrap_or_else(|_| codebase_root.to_path_buf());
        Self {
            codebase_root: resolved,
            config,
        }
    }

    pub fn scan_codebase_files(&self) -> Vec<PathBuf> {
        let ignored_dirs = self.config.ignored_dirs.clone();
        let supported_exts = &self.config.supported_extensions;
        let max_size = self.config.max_file_size_bytes;

        let mut walker = WalkBuilder::new(&self.codebase_root);
        walker
            .hidden(false)
            .git_ignore(true)
            .git_global(false)
            .git_exclude(true)
            .filter_entry(move |entry| {
                if entry.depth() == 0 {
                    return true;
                }
                let name = entry.file_name().to_string_lossy();
                !(entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false)
                    && (ignored_dirs.contains(name.as_ref()) || name.ends_with(".egg-info")))
            });

        let mut files = Vec::new();
        for entry in walker.build().flatten() {
            if !entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                continue;
            }
            let path = entry.path();
            let ext = match path.extension().and_then(|e| e.to_str()) {
                Some(e) => e.to_ascii_lowercase(),
                None => continue,
            };
            if !supported_exts.contains(ext.as_str()) {
                continue;
            }
            if let Ok(meta) = entry.metadata() {
                if meta.len() > max_size || meta.len() == 0 {
                    continue;
                }
            }
            files.push(path.to_path_buf());
        }
        files.sort();
        files
    }

    pub fn to_rel_path(&self, full_path: &Path) -> String {
        full_path
            .strip_prefix(&self.codebase_root)
            .unwrap_or(full_path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    pub fn compute_hash(file_path: &Path) -> String {
        match std::fs::read(file_path) {
            Ok(bytes) => format!("{:016x}", xxh3_64(&bytes)),
            Err(_) => String::new(),
        }
    }

    pub fn detect_changes(
        &self,
        previous_states: &HashMap<String, FileState>,
        current_files: &[PathBuf],
        verify_all_hashes: bool,
    ) -> (ChangeReport, HashMap<String, FileState>) {
        // Compute current metadata & hashes in parallel via rayon
        let entries: Vec<(String, FileState, u8)> = current_files
            .par_iter()
            .filter_map(|full_path| {
                let rel = self.to_rel_path(full_path);
                let meta = std::fs::metadata(full_path).ok()?;
                let size = meta.len();
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);

                if let Some(prev) = previous_states.get(&rel) {
                    if !verify_all_hashes && prev.size == size && (prev.mtime - mtime).abs() < 1e-4
                    {
                        return Some((rel, prev.clone(), 0u8)); // unchanged fast-path
                    }
                    let hash = Self::compute_hash(full_path);
                    let state = FileState {
                        rel_path: rel.clone(),
                        mtime,
                        size,
                        content_hash: hash.clone(),
                    };
                    if hash == prev.content_hash {
                        Some((rel, state, 0u8)) // unchanged content
                    } else {
                        Some((rel, state, 1u8)) // modified
                    }
                } else {
                    let hash = Self::compute_hash(full_path);
                    let state = FileState {
                        rel_path: rel.clone(),
                        mtime,
                        size,
                        content_hash: hash,
                    };
                    Some((rel, state, 2u8)) // added
                }
            })
            .collect();

        let mut report = ChangeReport::default();
        let mut new_states = HashMap::with_capacity(entries.len());
        let mut seen = HashSet::with_capacity(entries.len());

        for (rel, state, kind) in entries {
            seen.insert(rel.clone());
            match kind {
                0 => report.unchanged.push(rel.clone()),
                1 => report.modified.push(rel.clone()),
                _ => report.added.push(rel.clone()),
            }
            new_states.insert(rel, state);
        }

        for prev_rel in previous_states.keys() {
            if !seen.contains(prev_rel) {
                report.deleted.push(prev_rel.clone());
            }
        }

        report.added.sort();
        report.modified.sort();
        report.deleted.sort();
        report.unchanged.sort();

        (report, new_states)
    }

    #[allow(dead_code)]
    pub fn prioritize_files(
        rel_paths: &[String],
        focus_query: &str,
        file_pattern: &str,
    ) -> Vec<String> {
        let query_tokens: Vec<String> = focus_query
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .collect();
        let pat_lower = file_pattern.to_ascii_lowercase();

        let mut scored: Vec<(i32, &String)> = rel_paths
            .iter()
            .map(|p| {
                let low = p.to_ascii_lowercase();
                let mut score = 0i32;
                if !pat_lower.is_empty() && low.contains(&pat_lower) {
                    score += 100;
                }
                for tok in &query_tokens {
                    if low.contains(tok.as_str()) {
                        score += 25;
                    }
                }
                if low.starts_with("src/") || low.starts_with("lib/") || low.starts_with("app/") {
                    score += 10;
                }
                if low.contains("test") || low.contains("spec") {
                    score -= 5;
                }
                (score, p)
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        scored.into_iter().map(|(_, p)| p.clone()).collect()
    }
}
