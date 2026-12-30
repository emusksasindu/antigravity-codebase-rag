mod branch_inspector;
mod chunker;
mod config;
mod graph_store;
mod hybrid;
mod lexical;
mod mcp;
mod models;
mod pipeline;
mod tracker;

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
}
