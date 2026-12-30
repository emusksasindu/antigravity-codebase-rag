mod branch_inspector;
mod chunker;
mod config;
mod flow_xray;
mod git_state;
mod graph_store;
mod hybrid;
mod lexical;
mod mcp;
mod models;
mod pipeline;
mod quality;
mod sca;
mod semantic;
mod taint;
mod tracker;
mod watcher;

use clap::{Parser, Subcommand};
use pipeline::CodebaseRagPipeline;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "antigravity-codebase-rag",
    version,
    about = "Ultra-fast Rust v2 Zero-Vector AST + BM25 + Call-Graph Codebase RAG MCP Server"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Start the MCP server over stdio (default when no subcommand is given)
    Mcp,
    /// Index or progressively sync a codebase
    Index {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short, long)]
        force: bool,
        #[arg(long)]
        file_pattern: Option<String>,
    },
    /// Search a codebase using Hybrid AST + BM25 + Call-Graph
    Search {
        query: String,
        #[arg(short, long, default_value = ".")]
        path: PathBuf,
        #[arg(short = 'k', long, default_value_t = 6)]
        top_k: usize,
        #[arg(short, long, default_value = "hybrid")]
        mode: String,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
    },
    /// Print structural repository map
    Map {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
        #[arg(long, default_value_t = 100)]
        max_files: usize,
    },
    /// Look up symbol definition and usages
    Symbol {
        symbol_name: String,
        #[arg(short, long, default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        no_usages: bool,
    },
    /// Inspect AST/CFG branches and caller risks for a symbol
    Inspect {
        symbol_name: String,
        #[arg(short = 'f', long)]
        file_path: Option<String>,
        #[arg(short, long, default_value = ".")]
        path: PathBuf,
    },
    /// Show codebase indexing status
    Status {
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// Run SonarQube-style Quality & Security Gate (Cognitive Complexity + SAST + Secrets)
    Quality {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
        #[arg(long, default_value_t = 15)]
        max_complexity: usize,
    },
    /// Run SonarQube CPD-style Code Duplication detector
    Duplication {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
        #[arg(long, default_value_t = 6)]
        min_lines: usize,
    },
    /// Run CodeScene-style Hotspots, Dead Code, and Circular Dependency audit
    Hotspots {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
    },
    /// Run free Google OSV.dev CVE Dependency Vulnerability Audit
    AuditDeps {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(long)]
        force_refresh: bool,
    },
    /// Run SonarQube Enterprise-style Cross-File Taint & Data-Flow Analysis
    Taint {
        #[arg(default_value = ".")]
        path: PathBuf,
        #[arg(short = 'f', long)]
        file_pattern: Option<String>,
    },
    /// Run Pre-Test X-Ray End-to-End Flow, Contract & Blast-Radius Simulator
    TraceFlow {
        symbol_name: String,
        #[arg(short = 'f', long)]
        file_path: Option<String>,
        #[arg(short, long, default_value = ".")]
        path: PathBuf,
        #[arg(long, default_value_t = 4)]
        max_depth: usize,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command.unwrap_or(Commands::Mcp) {
        Commands::Mcp => mcp::run_mcp_stdio(),
        Commands::Index {
            path,
            force,
            file_pattern,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let summary = pipe.index_codebase(&path, force, file_pattern.as_deref(), None)?;
            println!("{}", summary.format_text());
            Ok(())
        }
        Commands::Search {
            query,
            path,
            top_k,
            mode,
            file_pattern,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out =
                pipe.search_formatted(&query, &path, top_k, &mode, file_pattern.as_deref())?;
            println!("{}", out);
            Ok(())
        }
        Commands::Map {
            path,
            file_pattern,
            max_files,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.get_repo_map(&path, file_pattern.as_deref(), max_files)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Symbol {
            symbol_name,
            path,
            no_usages,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.lookup_symbol(&symbol_name, &path, !no_usages)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Inspect {
            symbol_name,
            file_path,
            path,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.inspect_branches(&symbol_name, file_path.as_deref(), &path)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Status { path } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.status(&path)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Quality {
            path,
            file_pattern,
            max_complexity,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.quality_gate(&path, file_pattern.as_deref(), max_complexity)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Duplication {
            path,
            file_pattern,
            min_lines,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.duplication_audit(&path, file_pattern.as_deref(), min_lines)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Hotspots { path, file_pattern } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.hotspots_audit(&path, file_pattern.as_deref())?;
            println!("{}", out);
            Ok(())
        }
        Commands::AuditDeps {
            path,
            force_refresh,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.dependency_audit(&path, force_refresh)?;
            println!("{}", out);
            Ok(())
        }
        Commands::Taint { path, file_pattern } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.taint_audit(&path, file_pattern.as_deref())?;
            println!("{}", out);
            Ok(())
        }
        Commands::TraceFlow {
            symbol_name,
            file_path,
            path,
            max_depth,
        } => {
            let mut pipe = CodebaseRagPipeline::default();
            let out = pipe.trace_flow(&symbol_name, file_path.as_deref(), &path, max_depth)?;
            println!("{}", out);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::branch_inspector::BranchInspector;
    use crate::config::RagConfig;
    use crate::lexical::LexicalStore;

    #[test]
    fn test_camel_and_snake_tokenization() {
        let toks = LexicalStore::tokenize("getUserAuthToken snake_case_fn");
        assert!(toks.contains(&"getuserauthtoken".to_string()));
        assert!(toks.contains(&"user".to_string()));
        assert!(toks.contains(&"auth".to_string()));
        assert!(toks.contains(&"token".to_string()));
        assert!(toks.contains(&"snake".to_string()));
        assert!(toks.contains(&"case".to_string()));
    }

    #[test]
    fn test_branch_inspector_detects_n_plus_one_and_swallowed_except() {
        let code = r#"
def sync_orders(orders, db):
    for o in orders:
        db.execute("SELECT * FROM items WHERE id = ?", o.id)
    try:
        process()
    except:
        pass
"#;
        let res = BranchInspector::inspect(code, "sync_orders", "orders.py", None, 0);
        assert!(!res.n_plus_one_risks.is_empty());
        assert!(!res.swallowed_exception_risks.is_empty());
        assert!(res.format_inline_risk_banner().contains("N+1 Loop I/O"));
    }

    #[test]
    fn test_end_to_end_pipeline_index_search_graph_plan_and_map() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_rust_test_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_rust_test_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        std::fs::write(
            tmp.join("auth.py"),
            r#"
def verify_token(token: str) -> bool:
    return validate_signature(token)

def validate_signature(token: str) -> bool:
    return token.startswith("ag_")
"#,
        )
        .unwrap();

        std::fs::write(
            tmp.join("handler.py"),
            r#"
from auth import verify_token

def handle_request(token: str):
    if verify_token(token):
        return "ok"
"#,
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);

        let sum = pipe.index_codebase(&tmp, true, None, None).unwrap();
        assert_eq!(sum.added_files, 2);
        assert!(sum.total_chunks >= 2);

        // Hybrid search
        let res = pipe
            .search_formatted("verify_token", &tmp, 5, "hybrid", None)
            .unwrap();
        assert!(res.contains("verify_token"));

        // Planned traversal
        let plan = pipe
            .search_formatted(
                "plan:handle_request -> verify_token -> validate_signature",
                &tmp,
                5,
                "hybrid",
                None,
            )
            .unwrap();
        assert!(plan.contains("Planned Graph Traversal"));
        assert!(plan.contains("validate_signature"));

        // Graph 1-hop
        let graph = pipe
            .search_formatted("graph:verify_token @dir=both", &tmp, 5, "hybrid", None)
            .unwrap();
        assert!(graph.contains("1-Hop Call-Graph"));

        // Symbol lookup
        let sym = pipe.lookup_symbol("verify_token", &tmp, true).unwrap();
        assert!(sym.contains("Definitions"));
        assert!(sym.contains("Usages"));

        // Repo map
        let map = pipe.get_repo_map(&tmp, None, 20).unwrap();
        assert!(map.contains("auth.py"));
        assert!(map.contains("handler.py"));

        // Up-to-date progressive sync
        let sum2 = pipe.index_codebase(&tmp, false, None, None).unwrap();
        assert!(sum2.up_to_date);

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_non_git_local_project_fallback_and_sync() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_nongit_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_nongit_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        std::fs::write(tmp.join("app.py"), "def greet():\n    return 'hello'\n").unwrap();
        assert!(crate::git_state::GitHeadState::detect(&tmp).is_none());

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.enable_watcher = false; // Explicitly test non-watcher fallback path

        let s1 = pipe.index_codebase(&tmp, true, None, None).unwrap();
        assert_eq!(s1.added_files, 1);

        let st = pipe.status(&tmp).unwrap();
        assert!(st.contains("Non-Git Local Project"));
        assert!(st.contains("Filesystem Fallback"));

        // Add a second file and verify progressive sync picks it up
        std::fs::write(tmp.join("extra.py"), "def extra_fn():\n    return 42\n").unwrap();
        let s2 = pipe.index_codebase(&tmp, false, None, None).unwrap();
        assert_eq!(s2.added_files, 1);
        assert_eq!(s2.unchanged_files, 1);

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_git_branch_switch_catches_same_byte_size_edit() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_gitbranch_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_gitbranch_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(tmp.join(".git/refs/heads")).unwrap();

        // Simulate branch `main`
        std::fs::write(tmp.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
        std::fs::write(
            tmp.join(".git/refs/heads/main"),
            "1111111111111111111111111111111111111111\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("logic.py"),
            "def mode_flag():\n    return 'AAAA'\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        let s1 = pipe.index_codebase(&tmp, true, None, None).unwrap();
        assert_eq!(s1.added_files, 1);
        assert_eq!(pipe.git_head.as_ref().unwrap().branch, "main");

        // Simulate branch switch to `feat` with EXACT SAME byte size ('AAAA' -> 'BBBB')
        std::fs::write(tmp.join(".git/HEAD"), "ref: refs/heads/feat\n").unwrap();
        std::fs::write(
            tmp.join(".git/refs/heads/feat"),
            "2222222222222222222222222222222222222222\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("logic.py"),
            "def mode_flag():\n    return 'BBBB'\n",
        )
        .unwrap();

        // Search must automatically detect Git HEAD change & re-sync even within 30s watcher window
        let out = pipe
            .search_formatted("BBBB", &tmp, 5, "hybrid", None)
            .unwrap();
        assert!(out.contains("BBBB"));
        assert_eq!(pipe.git_head.as_ref().unwrap().branch, "feat");

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_git_worktree_and_packed_refs_detection() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_worktree_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let main_git = tmp.join("main_repo/.git");
        let wt_git = main_git.join("worktrees/wt1");
        let wt_dir = tmp.join("wt1");
        std::fs::create_dir_all(&wt_git).unwrap();
        std::fs::create_dir_all(&wt_dir).unwrap();

        std::fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", wt_git.display()),
        )
        .unwrap();
        std::fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        std::fs::write(wt_git.join("HEAD"), "ref: refs/heads/release\n").unwrap();
        std::fs::write(
            main_git.join("packed-refs"),
            "# pack-refs\nabcdef1234567890abcdef1234567890abcdef12 refs/heads/release\n",
        )
        .unwrap();

        let head = crate::git_state::GitHeadState::detect(&wt_dir).expect("should detect worktree");
        assert!(head.is_worktree);
        assert_eq!(head.branch, "release");
        assert_eq!(head.commit_sha, "abcdef1234567890abcdef1234567890abcdef12");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_multi_repo_lru_cache_eviction() {
        let mut cache = crate::mcp::RepoLruCache::default();
        for i in 0..6 {
            let p = PathBuf::from(format!("C:/fake_repo_{}", i));
            let _ = cache.get_or_create(&p);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(cache.len(), 4);
    }

    #[test]
    fn test_cross_boundary_route_bridge_reseeding() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_bridge_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_bridge_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        // Frontend calls `/api/v1/checkout` with no shared symbol names with backend
        std::fs::write(
            tmp.join("frontend.ts"),
            "export async function submitCart() {\n  return fetch('/api/v1/checkout');\n}\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("backend.py"),
            "@app.post('/api/v1/checkout')\ndef create_invoice():\n    return {'ok': True}\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        // Searching only for frontend symbol `submitCart` should pull backend via `/api/v1/checkout` bridge!
        let out = pipe
            .search_formatted("submitCart", &tmp, 5, "hybrid", None)
            .unwrap();
        assert!(out.contains("submitCart"));
        assert!(out.contains("[BRIDGE via /api/v1/checkout]"));
        assert!(out.contains("create_invoice"));

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_pagerank_surfaces_core_dependency_first() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_pr_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_pr_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        // `core_db.py` is small (1 function) but imported & called by 3 other files
        std::fs::write(tmp.join("core_db.py"), "def run_sql():\n    return []\n").unwrap();
        std::fs::write(
            tmp.join("svc_a.py"),
            "from core_db import run_sql\ndef a1():\n    return run_sql()\ndef a2():\n    return 1\ndef a3():\n    return 2\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("svc_b.py"),
            "from core_db import run_sql\ndef b1():\n    return run_sql()\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("svc_c.py"),
            "from core_db import run_sql\ndef c1():\n    return run_sql()\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        let files: Vec<String> = pipe.file_states.keys().cloned().collect();
        let pr = pipe.compute_file_pagerank(&files);
        let core_rank = pr.get("core_db.py").copied().unwrap_or(0.0);
        let svc_a_rank = pr.get("svc_a.py").copied().unwrap_or(0.0);
        assert!(
            core_rank > svc_a_rank,
            "core_db.py ({}) should outrank svc_a.py ({})",
            core_rank,
            svc_a_rank
        );

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_semantic_search_retrieves_conceptual_synonyms() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_sem_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_sem_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        // Notice: neither "payment" nor "retries" appears literally in `charge_backoff`!
        std::fs::write(
            tmp.join("stripe_worker.py"),
            "def charge_backoff(invoice_id: str, attempt: int):\n    return exponential_delay(attempt)\n",
        )
        .unwrap();
        std::fs::write(
            tmp.join("ui_theme.py"),
            "def render_dark_button(label: str):\n    return f'<button>{label}</button>'\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        let out = pipe
            .search_formatted(
                "where do we handle payment retries",
                &tmp,
                3,
                "hybrid",
                None,
            )
            .unwrap();
        assert!(
            out.contains("charge_backoff"),
            "Expected semantic match for charge_backoff, got:\n{}",
            out
        );

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_stack_trace_auto_resolver_and_bincode_cache() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_trace_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_trace_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        std::fs::write(
            tmp.join("orders.rs"),
            "pub fn process_order(id: u64) -> Result<(), String> {\n    validate_total(id)?;\n    Ok(())\n}\n\npub fn validate_total(id: u64) -> Result<(), String> {\n    if id == 0 { return Err(\"zero\".into()); }\n    Ok(())\n}\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg.clone());
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        // Verify bincode `chunks.bin` was written and reloads cleanly in a fresh pipeline
        let storage = cfg.resolve_storage_dir(&tmp).unwrap();
        assert!(storage.join("chunks.bin").exists());
        let mut pipe2 = CodebaseRagPipeline::new(cfg);
        assert!(pipe2.load_index(&tmp));

        // Pass a Rust compiler/panic stack trace directly to search
        let trace_query = "error[E0308]: mismatched types\n  --> orders.rs:7:5\n";
        let out = pipe2
            .search_formatted(trace_query, &tmp, 4, "hybrid", None)
            .unwrap();
        assert!(out.contains("Stack-Trace / Compiler-Error Root-Cause Resolver"));
        assert!(out.contains("validate_total"));
        assert!(out.contains("process_order"));

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_quality_gate_duplication_hotspots_and_dep_parsing() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_qual_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_qual_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        let dup_block = "    total = 0\n    for x in items:\n        if x > 0:\n            total += x * 2\n        else:\n            total -= 1\n    return total\n";
        std::fs::write(
            tmp.join("service_a.py"),
            format!(
                "def calc_a(items):\n{}\ndef bad_sql(db, user):\n    secret_key = \"super_secret_12345\"\n    return db.execute(f\"SELECT * FROM users WHERE name={{user}}\")\n",
                dup_block
            ),
        )
        .unwrap();
        std::fs::write(
            tmp.join("service_b.py"),
            format!("def calc_b(items):\n{}\n", dup_block),
        )
        .unwrap();
        std::fs::write(
            tmp.join("requirements.txt"),
            "requests==2.31.0\nflask==3.0.0\n",
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        // 1. Quality gate catches hardcoded secret + SQLi
        let q = pipe.quality_gate(&tmp, None, 15).unwrap();
        assert!(q.contains("FAILED"));
        assert!(q.contains("SQL Injection"));
        assert!(q.contains("Hardcoded Password/Secret"));

        // 2. Duplication detector catches shared 7-line block across service_a.py & service_b.py
        let d = pipe.duplication_audit(&tmp, None, 6).unwrap();
        assert!(d.contains("service_a.py"));
        assert!(d.contains("service_b.py"));

        // 3. Hotspots works cleanly on non-Git local project
        let h = pipe.hotspots_audit(&tmp, None).unwrap();
        assert!(h.contains("Non-Git Local Project"));

        // 4. Dependency parser extracts PyPI packages from requirements.txt
        let deps = crate::sca::collect_dependencies(&tmp);
        assert_eq!(deps.len(), 2);
        assert_eq!(deps[0].ecosystem, "PyPI");

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_cross_file_taint_analysis_catches_3_hop_sqli_and_respects_sanitizers() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_taint_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_taint_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        // Hop 1: HTTP entrypoint receives untrusted `request.GET['user']`
        std::fs::write(
            tmp.join("views.py"),
            r#"
from service import load_profile, load_safe_profile

def user_view(request):
    raw_user = request.GET.get("user")
    return load_profile(raw_user)

def safe_user_view(request):
    safe_id = int(request.GET.get("id"))
    return load_safe_profile(safe_id)
"#,
        )
        .unwrap();

        // Hop 2: Service passes untrusted param into repo
        std::fs::write(
            tmp.join("service.py"),
            r#"
from repo import run_unsafe_sql, run_param_sql

def load_profile(username):
    return run_unsafe_sql(username)

def load_safe_profile(uid):
    return run_param_sql(uid)
"#,
        )
        .unwrap();

        // Hop 3: Repo executes f-string SQL (VULNERABLE) vs parameterized SQL (SAFE)
        std::fs::write(
            tmp.join("repo.py"),
            r#"
def run_unsafe_sql(target_name):
    return cursor.execute(f"SELECT * FROM users WHERE name = '{target_name}'")

def run_param_sql(uid):
    return cursor.execute("SELECT * FROM users WHERE id = %s", (uid,))
"#,
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        let report = pipe.taint_audit(&tmp, None).unwrap();
        assert!(
            report.contains("SQL Injection (SQLI)"),
            "Expected 3-hop SQLI taint flow, got:\n{}",
            report
        );
        assert!(
            report.contains("3 hops"),
            "Expected 3-hop chain:\n{}",
            report
        );
        assert!(report.contains("views.py"));
        assert!(report.contains("service.py"));
        assert!(report.contains("repo.py"));
        // Parameterized + int()-sanitized flow must NOT be flagged
        assert!(!report.contains("run_param_sql"));

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_flow_xray_catches_missing_await_arity_mismatch_sinks_and_tests() {
        let tmp = std::env::temp_dir().join(format!("ag_rag_xray_{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("ag_rag_xray_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
        std::fs::create_dir_all(&tmp).unwrap();

        std::fs::write(
            tmp.join("billing.py"),
            r#"
async def charge_customer(user_id, amount):
    return persist_invoice(user_id, amount)

def persist_invoice(user_id, amount):
    return db.execute("INSERT INTO invoices VALUES (%s, %s)", (user_id, amount))
"#,
        )
        .unwrap();

        std::fs::write(
            tmp.join("api.py"),
            r#"
from billing import charge_customer

@app.post("/api/pay")
def broken_pay_handler(request):
    # Bug 1: Missing await on async def!
    # Bug 2: Arity mismatch (passes 1 arg instead of 2)!
    return charge_customer(request.user_id)
"#,
        )
        .unwrap();

        std::fs::write(
            tmp.join("test_billing.py"),
            r#"
from billing import charge_customer

async def test_charge_ok():
    await charge_customer(1, 50)
"#,
        )
        .unwrap();

        let cfg = RagConfig {
            global_cache_dir: cache_dir.clone(),
            ..Default::default()
        };
        let mut pipe = CodebaseRagPipeline::new(cfg);
        pipe.index_codebase(&tmp, true, None, None).unwrap();

        let xray = pipe.trace_flow("charge_customer", None, &tmp, 4).unwrap();
        assert!(
            xray.contains("Missing `await`"),
            "Expected Missing await:\n{}",
            xray
        );
        assert!(
            xray.contains("Signature / Arity Mismatch"),
            "Expected Arity mismatch:\n{}",
            xray
        );
        assert!(
            xray.contains("DB_WRITE"),
            "Expected DB_WRITE forward sink:\n{}",
            xray
        );
        assert!(
            xray.contains("[ENTRYPOINT]"),
            "Expected ENTRYPOINT blast radius:\n{}",
            xray
        );
        assert!(
            xray.contains("test_billing.py"),
            "Expected impacted test discovery:\n{}",
            xray
        );

        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
