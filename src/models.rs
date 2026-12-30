use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolOutline {
    pub name: String,
    pub kind: String,
    pub signature: String,
    pub start_line: usize,
    pub end_line: usize,
    #[serde(default)]
    pub parent: String,
    #[serde(default)]
    pub docstring: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeChunk {
    pub chunk_id: String,
    pub file_path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub language: String,
    #[serde(default)]
    pub symbols: Vec<String>,
    #[serde(default)]
    pub raw_code: String,
    #[serde(default)]
    pub embed_text: String,
    #[serde(default)]
    pub scope: String,
    #[serde(default)]
    pub signatures: Vec<String>,
    #[serde(default)]
    pub imports: Vec<String>,
    #[serde(default)]
    pub calls: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileState {
    pub rel_path: String,
    pub mtime: f64,
    pub size: u64,
    pub content_hash: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChangeReport {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
    pub unchanged: Vec<String>,
}

impl ChangeReport {
    pub fn has_changes(&self) -> bool {
        !self.added.is_empty() || !self.modified.is_empty() || !self.deleted.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexSummary {
    pub added_files: usize,
    pub modified_files: usize,
    pub deleted_files: usize,
    pub unchanged_files: usize,
    pub total_files: usize,
    pub total_chunks: usize,
    pub duration_secs: f64,
    pub up_to_date: bool,
}

impl IndexSummary {
    pub fn format_text(&self) -> String {
        if self.up_to_date {
            format!(
                "[OK] Codebase index is completely UP TO DATE.\n- Total files: {}\n- Total chunks: {}\n- Duration: {:.4}s (Rust Zero-Vector Engine)",
                self.total_files, self.total_chunks, self.duration_secs
            )
        } else {
            format!(
                "[PROGRESSIVE SYNC] Indexing Complete in {:.4}s (Rust Zero-Vector Engine):\n- Added: {} files\n- Modified: {} files\n- Deleted (or pruned noise): {} files\n- Unchanged (skipped): {} files\n- Total Indexed Files: {}\n- Total Indexed Chunks: {}",
                self.duration_secs,
                self.added_files,
                self.modified_files,
                self.deleted_files,
                self.unchanged_files,
                self.total_files,
                self.total_chunks
            )
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub chunk: CodeChunk,
    pub score: f64,
    pub match_badge: String,
    pub risk_banner: String,
}

impl SearchResult {
    pub fn format_numbered_code(&self) -> String {
        let lines: Vec<&str> = self.chunk.raw_code.lines().collect();
        let max_line_no = self.chunk.start_line + lines.len();
        let width = max_line_no.to_string().len().max(2);
        let mut out = String::with_capacity(self.chunk.raw_code.len() + lines.len() * 6);
        for (i, line) in lines.iter().enumerate() {
            let line_no = self.chunk.start_line + i;
            if i > 0 {
                out.push('\n');
            }
            out.push_str(&format!("{:>width$}: {}", line_no, line, width = width));
        }
        out
    }

    pub fn format_markdown(&self, base_path: Option<&Path>, rank: usize) -> String {
        let rel = self.chunk.file_path.replace('\\', "/");
        let link = if let Some(base) = base_path {
            let abs = base.join(&rel);
            let abs_str = abs.to_string_lossy();
            let cleaned = abs_str
                .strip_prefix(r"\\?\")
                .unwrap_or(&abs_str)
                .replace('\\', "/");
            format!(
                "file:///{}#L{}-L{}",
                cleaned, self.chunk.start_line, self.chunk.end_line
            )
        } else {
            format!(
                "{}#L{}-L{}",
                rel, self.chunk.start_line, self.chunk.end_line
            )
        };

        let scope_part = if self.chunk.scope.is_empty() {
            String::new()
        } else {
            format!(" | Scope: `{}`", self.chunk.scope)
        };

        let sym_part = if self.chunk.symbols.is_empty() {
            String::new()
        } else {
            let preview: Vec<&str> = self
                .chunk
                .symbols
                .iter()
                .take(6)
                .map(|s| s.as_str())
                .collect();
            format!(" | Symbols: `{}`", preview.join(", "))
        };

        let badge_part = if self.match_badge.is_empty() {
            String::new()
        } else {
            format!(" {}", self.match_badge)
        };

        let mut out = format!(
            "#### {}. ### [{} (Lines {}-{})]({}){}{} [Score: {:.4}]{}\n```{}\n{}\n```\n",
            rank,
            rel,
            self.chunk.start_line,
            self.chunk.end_line,
            link,
            scope_part,
            sym_part,
            self.score,
            badge_part,
            self.chunk.language,
            self.format_numbered_code()
        );

        if !self.risk_banner.is_empty() {
            out.push_str(&self.risk_banner);
            out.push('\n');
        }
        out
    }
}
