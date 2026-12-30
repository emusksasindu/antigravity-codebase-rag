use crate::pipeline::CodebaseRagPipeline;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const MAX_CACHED_REPOS: usize = 4;

#[derive(Clone)]
struct JobStatus {
    running: bool,
    last_result: String,
}

struct CachedRepo {
    pipeline: Arc<Mutex<CodebaseRagPipeline>>,
    last_used: Instant,
}

/// Bounded Multi-Repo LRU RAM Cache so switching between up to 4 repositories
/// in one MCP session is 0ms, while evicted repos cleanly drop their OS watchers.
#[derive(Default)]
pub struct RepoLruCache {
    entries: HashMap<String, CachedRepo>,
}

impl RepoLruCache {
    pub fn normalize_key(path: &Path) -> String {
        let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let raw = resolved.to_string_lossy();
        let cleaned = raw.strip_prefix(r"\\?\").unwrap_or(&raw);
        cleaned
            .replace('\\', "/")
            .trim_end_matches('/')
            .to_lowercase()
    }

    pub fn get_or_create(&mut self, target: &Path) -> Arc<Mutex<CodebaseRagPipeline>> {
        let key = Self::normalize_key(target);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = Instant::now();
            return Arc::clone(&entry.pipeline);
        }

        // Evict least-recently-used repo when at capacity
        if self.entries.len() >= MAX_CACHED_REPOS {
            if let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&lru_key);
            }
        }

        let pipe = Arc::new(Mutex::new(CodebaseRagPipeline::default()));
        self.entries.insert(
            key,
            CachedRepo {
                pipeline: Arc::clone(&pipe),
                last_used: Instant::now(),
            },
        );
        pipe
    }

    pub fn evict(&mut self, target: &Path) {
        let key = Self::normalize_key(target);
        self.entries.remove(&key);
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

fn resolve_target(codebase_path: &str) -> PathBuf {
    let trimmed = codebase_path.trim();
    if trimmed.is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        PathBuf::from(trimmed)
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "codebase_rag_index",
            "description": "Initializes or progressively re-indexes a codebase for high-speed AST + BM25 + Call-Graph search (Rust v2.1 engine with Git HEAD & OS Watcher).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "force_reindex": { "type": "boolean", "default": false },
                    "file_pattern": { "type": "string", "default": "" },
                    "max_files": { "type": "integer", "default": 500 },
                    "background": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "codebase_rag_search",
            "description": "High-speed AST-aware hybrid BM25 + Call-Graph code search (< 5500 chars inline). Supports '||', 'chunk:<id>', 'graph:<sym>', 'plan:<A -> B>', and '@page:N'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "codebase_path": { "type": "string", "default": "" },
                    "top_k": { "type": "integer", "default": 6 },
                    "search_mode": { "type": "string", "default": "hybrid" },
                    "file_pattern": { "type": "string", "default": "" }
                },
                "required": ["query"]
            }
        },
        {
            "name": "codebase_rag_repo_map",
            "description": "Generates a structural Repository Map showing files, line counts, classes, methods, and function signatures with exact start and end line numbers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" },
                    "max_files": { "type": "integer", "default": 100 }
                }
            }
        },
        {
            "name": "codebase_rag_symbol_lookup",
            "description": "Locates the exact AST/structural definition and codebase usages of a function, class, or method.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol_name": { "type": "string" },
                    "codebase_path": { "type": "string", "default": "" },
                    "include_usages": { "type": "boolean", "default": true }
                },
                "required": ["symbol_name"]
            }
        },
        {
            "name": "codebase_rag_inspect_branches",
            "description": "Runs deterministic AST/CFG and in-memory RAM Call-Graph inspection on a target or modified function for N+1 loop I/O, missing else guards, swallowed exceptions, and caller contracts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol_name": { "type": "string" },
                    "file_path": { "type": "string", "default": "" },
                    "codebase_path": { "type": "string", "default": "" }
                },
                "required": ["symbol_name"]
            }
        },
        {
            "name": "codebase_rag_status",
            "description": "Checks the current indexing, Git branch, watcher, and synchronization status of a codebase.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" }
                }
            }
        },
        {
            "name": "codebase_rag_sync",
            "description": "Performs a progressive sync, identifying modified, added, or deleted files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" },
                    "max_files": { "type": "integer", "default": 500 },
                    "background": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "codebase_rag_quality_gate",
            "description": "Runs SonarQube-style Cognitive Complexity, SAST Security Hotspots, Hardcoded Secret Scanner, and PASS/FAIL Quality Gate offline in milliseconds. Supports file_pattern='@changed'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" },
                    "max_complexity": { "type": "integer", "default": 15 }
                }
            }
        },
        {
            "name": "codebase_rag_duplication",
            "description": "Runs SonarQube CPD-style cross-file Copy-Paste Duplication detector using xxh3 rolling hashes, returning exact Duplication % and duplicate block ranges.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" },
                    "min_lines": { "type": "integer", "default": 6 }
                }
            }
        },
        {
            "name": "codebase_rag_hotspots",
            "description": "Runs CodeScene-style Git Churn x Cognitive Complexity hotspots, Dead Code / unused symbol audit, and Circular File Dependency detection (works on non-Git local projects too).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" }
                }
            }
        },
        {
            "name": "codebase_rag_dependency_audit",
            "description": "Scans Cargo.lock, package-lock.json, requirements.txt, and go.mod against the free Google OSV.dev batch CVE API with 1-hour local caching (<5ms repeat calls).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "force_refresh": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "codebase_rag_taint_audit",
            "description": "Runs SonarQube Enterprise-style Cross-File Taint & Data-Flow Analysis (HTTP/CLI sources -> up to 4-hop inter-procedural call chains -> SQLi/CMDi/SSRF/Path-Traversal/XSS/Deser sinks, with sanitizer and parameterized-SQL guards). Supports file_pattern='@changed'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "codebase_path": { "type": "string", "default": "" },
                    "file_pattern": { "type": "string", "default": "" }
                }
            }
        },
        {
            "name": "codebase_rag_trace_flow",
            "description": "Pre-Test X-Ray Flow, Contract & Blast-Radius Simulator. Traces forward data/execution flow to terminal DB/HTTP/File/Event sinks, computes upstream blast radius (impacted callers & entrypoints), catches static contract bugs (missing await, arity mismatch, unchecked None/error, missing HTTP timeout) WITHOUT running tests, and discovers impacted existing test files.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol_name": { "type": "string" },
                    "file_path": { "type": "string", "default": "" },
                    "codebase_path": { "type": "string", "default": "" },
                    "max_depth": { "type": "integer", "default": 4 }
                },
                "required": ["symbol_name"]
            }
        }
    ])
}

pub fn run_mcp_stdio() -> anyhow::Result<()> {
    let cache = Arc::new(Mutex::new(RepoLruCache::default()));
    let jobs: Arc<Mutex<HashMap<String, JobStatus>>> = Arc::new(Mutex::new(HashMap::new()));

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(_) => continue,
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

        if id.is_none() {
            continue;
        }

        let response = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": {
                        "name": "antigravity-codebase-rag",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }
            }),
            "ping" => json!({ "jsonrpc": "2.0", "id": id, "result": {} }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            }),
            "tools/call" => {
                let tool_name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let text = dispatch_tool(tool_name, &args, &cache, &jobs);
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "content": [{ "type": "text", "text": text }]
                    }
                })
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("Method not found: {}", method) }
            }),
        };

        let serialized = serde_json::to_string(&response)?;
        writeln!(out_lock, "{}", serialized)?;
        out_lock.flush()?;
    }

    Ok(())
}

fn dispatch_tool(
    name: &str,
    args: &Value,
    cache: &Arc<Mutex<RepoLruCache>>,
    jobs: &Arc<Mutex<HashMap<String, JobStatus>>>,
) -> String {
    let cb_path = args
        .get("codebase_path")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let target = resolve_target(cb_path);

    // Guard against deleted / non-existent target directory
    if !target.exists() || !target.is_dir() {
        if let Ok(mut c) = cache.lock() {
            c.evict(&target);
        }
        return format!(
            "Error: Target directory does not exist or is not a directory: {}",
            target.display()
        );
    }

    let pipeline = match cache.lock() {
        Ok(mut c) => c.get_or_create(&target),
        Err(e) => return format!("Cache lock error: {}", e),
    };

    match name {
        "codebase_rag_index" | "codebase_rag_sync" => {
            let force = args
                .get("force_reindex")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let pat = args
                .get("file_pattern")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let max_files = args
                .get("max_files")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            let background = args
                .get("background")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);

            if !background {
                let mut pipe = match pipeline.lock() {
                    Ok(p) => p,
                    Err(e) => return format!("Lock error: {}", e),
                };
                return match pipe.index_codebase(
                    &target,
                    force,
                    if pat.is_empty() {
                        None
                    } else {
                        Some(pat.as_str())
                    },
                    max_files,
                ) {
                    Ok(summary) => summary.format_text(),
                    Err(e) => format!("Error indexing codebase: {}", e),
                };
            }

            let key = RepoLruCache::normalize_key(&target);
            if let Ok(mut jmap) = jobs.lock() {
                if jmap.get(&key).map(|j| j.running).unwrap_or(false) {
                    return format!(
                        "[BACKGROUND INDEXING IN PROGRESS] Already indexing `{}`. Check `codebase_rag_status`.",
                        target.display()
                    );
                }
                jmap.insert(
                    key.clone(),
                    JobStatus {
                        running: true,
                        last_result: "Running...".to_string(),
                    },
                );
            }

            let p_clone = Arc::clone(&pipeline);
            let j_clone = Arc::clone(jobs);
            let t_clone = target.clone();
            thread::spawn(move || {
                let msg = match p_clone.lock() {
                    Ok(mut pipe) => match pipe.index_codebase(
                        &t_clone,
                        force,
                        if pat.is_empty() {
                            None
                        } else {
                            Some(pat.as_str())
                        },
                        max_files,
                    ) {
                        Ok(s) => s.format_text(),
                        Err(e) => format!("Error: {}", e),
                    },
                    Err(e) => format!("Lock error: {}", e),
                };
                if let Ok(mut jmap) = j_clone.lock() {
                    jmap.insert(
                        key,
                        JobStatus {
                            running: false,
                            last_result: msg,
                        },
                    );
                }
            });

            format!(
                "[BACKGROUND INDEXING STARTED] Rust v2.1 engine indexing `{}` in background. Use `codebase_rag_status` to check completion.",
                target.display()
            )
        }
        "codebase_rag_search" => {
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let top_k = args.get("top_k").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
            let mode = args
                .get("search_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("hybrid");
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.search_formatted(query, &target, top_k, mode, pat) {
                Ok(s) => s,
                Err(e) => format!("Search error: {}", e),
            }
        }
        "codebase_rag_repo_map" => {
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let max_files = args
                .get("max_files")
                .and_then(|v| v.as_u64())
                .unwrap_or(100) as usize;
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.get_repo_map(&target, pat, max_files) {
                Ok(s) => s,
                Err(e) => format!("Repo map error: {}", e),
            }
        }
        "codebase_rag_symbol_lookup" => {
            let sym = args
                .get("symbol_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let include_usages = args
                .get("include_usages")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.lookup_symbol(sym, &target, include_usages) {
                Ok(s) => s,
                Err(e) => format!("Symbol lookup error: {}", e),
            }
        }
        "codebase_rag_inspect_branches" => {
            let sym = args
                .get("symbol_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let fp = args.get("file_path").and_then(|v| v.as_str());
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.inspect_branches(sym, fp, &target) {
                Ok(s) => s,
                Err(e) => format!("Branch inspection error: {}", e),
            }
        }
        "codebase_rag_status" => {
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            let mut base = match pipe.status(&target) {
                Ok(s) => s,
                Err(e) => format!("Status error: {}", e),
            };
            let key = RepoLruCache::normalize_key(&target);
            if let Ok(jmap) = jobs.lock() {
                if let Some(j) = jmap.get(&key) {
                    base.push_str(&format!(
                        "\n- Background Job: {} ({})",
                        if j.running { "RUNNING" } else { "COMPLETED" },
                        j.last_result.lines().next().unwrap_or("")
                    ));
                }
            }
            base
        }
        "codebase_rag_quality_gate" => {
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let max_cc = args
                .get("max_complexity")
                .and_then(|v| v.as_u64())
                .unwrap_or(15) as usize;
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.quality_gate(&target, pat, max_cc) {
                Ok(s) => s,
                Err(e) => format!("Quality gate error: {}", e),
            }
        }
        "codebase_rag_duplication" => {
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let min_lines = args.get("min_lines").and_then(|v| v.as_u64()).unwrap_or(6) as usize;
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.duplication_audit(&target, pat, min_lines) {
                Ok(s) => s,
                Err(e) => format!("Duplication audit error: {}", e),
            }
        }
        "codebase_rag_hotspots" => {
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.hotspots_audit(&target, pat) {
                Ok(s) => s,
                Err(e) => format!("Hotspots audit error: {}", e),
            }
        }
        "codebase_rag_dependency_audit" => {
            let force = args
                .get("force_refresh")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.dependency_audit(&target, force) {
                Ok(s) => s,
                Err(e) => format!("Dependency audit error: {}", e),
            }
        }
        "codebase_rag_taint_audit" => {
            let pat = args.get("file_pattern").and_then(|v| v.as_str());
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.taint_audit(&target, pat) {
                Ok(s) => s,
                Err(e) => format!("Taint audit error: {}", e),
            }
        }
        "codebase_rag_trace_flow" => {
            let sym = args
                .get("symbol_name")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let fp = args.get("file_path").and_then(|v| v.as_str());
            let max_depth = args.get("max_depth").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let mut pipe = match pipeline.lock() {
                Ok(p) => p,
                Err(e) => return format!("Lock error: {}", e),
            };
            match pipe.trace_flow(sym, fp, &target, max_depth) {
                Ok(s) => s,
                Err(e) => format!("Trace flow error: {}", e),
            }
        }
        _ => format!("Unknown tool: {}", name),
    }
}
