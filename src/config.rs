use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct RagConfig {
    pub global_cache_dir: PathBuf,
    pub max_chunk_lines: usize,
    pub chunk_overlap_lines: usize,
    pub max_file_size_bytes: u64,
    pub inline_char_budget: usize,
    pub rrf_k: f64,
    pub supported_extensions: HashSet<&'static str>,
    pub ignored_dirs: HashSet<&'static str>,
}

impl Default for RagConfig {
    fn default() -> Self {
        let base = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".gemini")
            .join("antigravity")
            .join("cache")
            .join("codebase_rag");

        let supported_extensions: HashSet<&'static str> = [
            "py", "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java", "kt", "kts", "cs",
            "cpp", "cc", "cxx", "c", "h", "hpp", "rb", "php", "swift", "scala", "dart", "lua",
            "sh", "bash", "ps1", "sql", "yaml", "yml", "toml", "json", "md", "mdx", "html", "css",
            "scss", "vue", "svelte", "proto", "graphql", "gql", "tf",
        ]
        .into_iter()
        .collect();

        let ignored_dirs: HashSet<&'static str> = [
            ".git",
            ".hg",
            ".svn",
            "node_modules",
            "target",
            "dist",
            "build",
            "out",
            ".next",
            ".nuxt",
            ".venv",
            "venv",
            "env",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".tox",
            ".idea",
            ".vscode",
            ".antigravity_rag",
            "coverage",
            "vendor",
            "pkg",
            "bin",
            "obj",
            ".gradle",
            ".cargo",
        ]
        .into_iter()
        .collect();

        Self {
            global_cache_dir: base,
            max_chunk_lines: 120,
            chunk_overlap_lines: 12,
            max_file_size_bytes: 512 * 1024,
            inline_char_budget: 5400,
            rrf_k: 60.0,
            supported_extensions,
            ignored_dirs,
        }
    }
}

impl RagConfig {
    pub fn resolve_storage_dir(&self, codebase_path: &Path) -> anyhow::Result<PathBuf> {
        let resolved = codebase_path
            .canonicalize()
            .unwrap_or_else(|_| codebase_path.to_path_buf());
        // Strip Windows verbatim prefix `\\?\` so hash matches Python's Path.resolve()
        let raw_str = resolved.to_string_lossy();
        let cleaned = raw_str.strip_prefix(r"\\?\").unwrap_or(&raw_str);
        let norm_key = cleaned
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_lowercase();

        let mut hasher = Sha256::new();
        hasher.update(norm_key.as_bytes());
        let digest = hasher.finalize();
        let path_hash: String = digest
            .iter()
            .take(8)
            .map(|b| format!("{:02x}", b))
            .collect();

        let dir_name = resolved
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("codebase");
        let safe_name: String = dir_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let safe_name = if safe_name.is_empty() {
            "codebase".to_string()
        } else {
            safe_name
        };

        let global_dir = self
            .global_cache_dir
            .join(format!("{}_{}", safe_name, path_hash));
        std::fs::create_dir_all(&global_dir)?;
        Ok(global_dir)
    }

    pub fn detect_language(path: &Path) -> String {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("py") => "python",
            Some("rs") => "rust",
            Some("ts" | "tsx") => "typescript",
            Some("js" | "jsx" | "mjs" | "cjs") => "javascript",
            Some("go") => "go",
            Some("java") => "java",
            Some("kt" | "kts") => "kotlin",
            Some("cs") => "csharp",
            Some("cpp" | "cc" | "cxx" | "hpp") => "cpp",
            Some("c" | "h") => "c",
            Some("rb") => "ruby",
            Some("php") => "php",
            Some("swift") => "swift",
            Some("scala") => "scala",
            Some("dart") => "dart",
            Some("md" | "mdx") => "markdown",
            Some("json") => "json",
            Some("yaml" | "yml") => "yaml",
            Some("toml") => "toml",
            Some("sql") => "sql",
            Some("sh" | "bash") => "bash",
            Some("ps1") => "powershell",
            Some("html") => "html",
            Some("css" | "scss") => "css",
            Some(ext) => return ext.to_string(),
            None => "text",
        }
        .to_string()
    }
}
