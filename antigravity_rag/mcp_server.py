import asyncio
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from mcp.server.mcpserver import MCPServer

from .pipeline import CodebaseRAGPipeline

# Create MCP Server instance
app = MCPServer("antigravity-codebase-rag")
pipeline = CodebaseRAGPipeline()

_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}


def _job_key(target: Path) -> str:
    return str(target.resolve()).replace("\\", "/").rstrip("/").lower()


def _is_job_running(target: Path) -> bool:
    key = _job_key(target)
    with _jobs_lock:
        job = _jobs.get(key)
        return bool(job and job.get("status") == "running")


def _get_job_snapshot(target: Path) -> Optional[Dict[str, Any]]:
    key = _job_key(target)
    with _jobs_lock:
        job = _jobs.get(key)
        return dict(job) if job else None


def _run_indexing_job(
    key: str,
    job_id: str,
    target: Path,
    force_reindex: bool,
    file_pattern: str,
    limit: Optional[int],
) -> None:
    """Execute indexing in a background thread supervising an isolated worker subprocess.

    Running ONNX/DirectML in a separate process prevents Windows DirectML thread-affinity
    access violations while keeping the MCP server main thread responsive.
    """
    started = time.perf_counter()
    worker_script = (
        "import json, sys; "
        "from pathlib import Path; "
        "from antigravity_rag.pipeline import CodebaseRAGPipeline; "
        "cfg = json.loads(sys.argv[1]); "
        "p = CodebaseRAGPipeline(); "
        "t = Path(cfg['target']); "
        "s = p.reset_index(t) if cfg['force_reindex'] else p.index_codebase("
        "t, force_full=False, file_pattern=cfg['file_pattern'] or None, "
        "max_files=cfg['limit'], scope_only=bool(cfg['file_pattern'])); "
        "print('__RAG_RESULT__' + json.dumps({'text': s.format_text(), 'dict': s.to_dict()}))"
    )
    payload = json.dumps(
        {
            "target": str(target),
            "force_reindex": force_reindex,
            "file_pattern": file_pattern or "",
            "limit": limit,
        }
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", worker_script, payload],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = round(time.perf_counter() - started, 2)

        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"Worker exited with code {proc.returncode}").strip()
            with _jobs_lock:
                if _jobs.get(key, {}).get("job_id") == job_id:
                    _jobs[key].update(
                        {
                            "status": "failed",
                            "finished_at": time.time(),
                            "elapsed_seconds": elapsed,
                            "error": err_msg[-1000:],
                        }
                    )
            return

        summary_text = ""
        summary_dict = None
        for line in proc.stdout.splitlines():
            if line.startswith("__RAG_RESULT__"):
                parsed = json.loads(line[len("__RAG_RESULT__") :])
                summary_text = parsed.get("text", "")
                summary_dict = parsed.get("dict")
                break

        with _jobs_lock:
            if _jobs.get(key, {}).get("job_id") == job_id:
                _jobs[key].update(
                    {
                        "status": "completed",
                        "finished_at": time.time(),
                        "elapsed_seconds": elapsed,
                        "summary": summary_text or proc.stdout.strip(),
                        "summary_dict": summary_dict,
                        "error": None,
                    }
                )
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 2)
        with _jobs_lock:
            if _jobs.get(key, {}).get("job_id") == job_id:
                _jobs[key].update(
                    {
                        "status": "failed",
                        "finished_at": time.time(),
                        "elapsed_seconds": elapsed,
                        "error": str(exc),
                    }
                )


def _start_background_job(
    target: Path,
    force_reindex: bool,
    file_pattern: str,
    limit: Optional[int],
) -> str:
    key = _job_key(target)
    with _jobs_lock:
        existing = _jobs.get(key)
        if existing and existing.get("status") == "running":
            elapsed = round(time.time() - existing["started_at"], 1)
            return (
                f"[BACKGROUND INDEXING ALREADY RUNNING]\n"
                f"- Job ID: {existing['job_id']}\n"
                f"- Target: `{target}`\n"
                f"- Status: running ({elapsed}s elapsed)\n"
                f"- Note: Call `codebase_rag_status(codebase_path=\"{target}\")` to check live progress."
            )

        job_id = uuid.uuid4().hex[:12]
        _jobs[key] = {
            "job_id": job_id,
            "codebase_path": str(target),
            "status": "running",
            "started_at": time.time(),
            "finished_at": None,
            "elapsed_seconds": None,
            "force_reindex": force_reindex,
            "file_pattern": file_pattern or "*",
            "max_files": limit if limit is not None else "unlimited",
            "summary": None,
            "summary_dict": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_indexing_job,
        args=(key, job_id, target, force_reindex, file_pattern, limit),
        name=f"rag-index-{job_id}",
        daemon=True,
    )
    thread.start()

    return (
        f"[BACKGROUND INDEXING STARTED]\n"
        f"- Job ID: {job_id}\n"
        f"- Target: `{target}`\n"
        f"- File Pattern: `{file_pattern or '*'}`\n"
        f"- Max Files: {limit if limit is not None else 'unlimited'}\n"
        f"- Force Reindex: {force_reindex}\n"
        f"- Status: running\n"
        f"- Next: Call `codebase_rag_status(codebase_path=\"{target}\")` to check live progress."
    )


def _resolve_target_path(codebase_path: Optional[str] = None) -> Path:
    if codebase_path and codebase_path.strip():
        return Path(codebase_path.strip()).resolve()
    return Path.cwd().resolve()


@app.tool()
def codebase_rag_index(
    codebase_path: str = "",
    force_reindex: bool = False,
    file_pattern: str = "",
    max_files: int = 500,
    background: bool = True,
) -> str:
    """
    Initializes or progressively re-indexes a codebase for high-speed AST-aware semantic & vector search.
    Only new or modified files will be embedded unless force_reindex=True.
    Supports optional `file_pattern` to focus indexing on a specific folder, microservice, or file type.
    By default (`background=True`), launches indexing in a background thread and returns immediately.

    Args:
        codebase_path: Absolute or relative directory path of the codebase. Defaults to current working directory.
        force_reindex: If True, purges old index files and completely rebuilds the index from scratch.
        file_pattern: Optional glob or folder prefix to focus indexing on (e.g. 'services/cfp-svc-ap/*', '*.py').
        max_files: Maximum number of prioritized files to embed in one call (default 500; 0 for unlimited).
        background: If True (default), runs indexing in a background thread and returns immediately with job status.
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    limit = max_files if max_files and max_files > 0 else None
    if background:
        return _start_background_job(target, force_reindex, file_pattern, limit)

    if force_reindex:
        summary = pipeline.reset_index(target)
    else:
        summary = pipeline.index_codebase(
            target,
            force_full=False,
            file_pattern=file_pattern or None,
            max_files=limit,
            scope_only=bool(file_pattern),
        )
    return summary.format_text()


@app.tool()
def codebase_rag_search(
    query: str,
    codebase_path: str = "",
    top_k: int = 6,
    search_mode: str = "hybrid",
    file_pattern: str = "",
) -> str:
    """
    High-speed AST-aware vector and semantic code search across the codebase (< 5500 chars inline).
    Automatically detects and progressively syncs any modified files before searching.
    Supports:
    - Standard & natural language queries (with automatic Call-Graph Path Confirmation & Bridge Re-Seeding)
    - Batch queries separated by '||' (e.g. 'AuthService || token_refresh')
    - Direct in-memory chunk jump: 'chunk:<chunk_id>' (e.g. 'chunk:antigravity_rag/pipeline.py:2')
    - Intent-pruned 1-Hop Call-Graph ego-network jump: 'graph:<SymbolName> [@intent=...] [@dir=calls|callers|both]'
    - Parse-Don't-Execute Planned Single-Hop Traversal: 'plan:<SymA -> SymB -> SymC> [@intent=...] [@dir=calls|callers|both]'
    - Cursor pagination: '<query> @page:2'

    Args:
        query: Search query, '||' batch queries, 'chunk:<id>', 'graph:<symbol>', 'plan:<A -> B -> C>', or '<query> @page:2'.
        codebase_path: Codebase root directory. Defaults to current working directory.
        top_k: Number of relevant code snippets to return (default 6).
        search_mode: Search strategy ('hybrid', 'vector', 'symbol').
        file_pattern: Optional filter by file extension, folder prefix, or glob (e.g. '*.py', 'antigravity_rag/').
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    should_sync = not _is_job_running(target)
    if "||" in query:
        sub_queries = [q.strip() for q in query.split("||") if q.strip()]
        per_q_budget = max(1200, 5200 // max(1, len(sub_queries)))
        batch_map = pipeline.search_batch(
            queries=sub_queries,
            codebase_dir=target,
            top_k=max(2, top_k // max(1, len(sub_queries)) + 1),
            mode=search_mode,
            file_pattern=file_pattern or None,
            auto_sync=should_sync,
        )
        sections = [
            pipeline.format_search_results(
                res_list, query=q, file_pattern=file_pattern or None, max_chars=per_q_budget
            )
            for q, res_list in batch_map.items()
        ]
        combined = "\n\n---\n\n".join(sections)
        return combined[:5440] + "\n..." if len(combined) > 5450 else combined

    results = pipeline.search(
        query=query,
        codebase_dir=target,
        top_k=top_k,
        mode=search_mode,
        file_pattern=file_pattern or None,
        auto_sync=should_sync,
    )
    return pipeline.format_search_results(results, query=query, file_pattern=file_pattern or None)


@app.tool()
def codebase_rag_repo_map(
    codebase_path: str = "",
    file_pattern: str = "",
    max_files: int = 100,
) -> str:
    """
    Generates a structural Repository Map (Aider-style) of the codebase showing all files, line counts,
    classes, methods, and function signatures with exact start and end line numbers.
    Use this first to understand the overall architecture or locate files and function line ranges.

    Args:
        codebase_path: Codebase root directory. Defaults to current working directory.
        file_pattern: Optional glob, directory prefix, or extension filter (e.g. '*.py', 'src/').
        max_files: Maximum number of files to include in the structural map (default 100).
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    return pipeline.get_repo_map(
        codebase_dir=target,
        file_pattern=file_pattern or None,
        max_files=max_files,
    )


@app.tool()
def codebase_rag_symbol_lookup(
    symbol_name: str,
    codebase_path: str = "",
    include_usages: bool = True,
) -> str:
    """
    Locates the exact AST/structural definition of a function, class, or method by name
    (with line-numbered code) and traces all call sites / references across the codebase.

    Args:
        symbol_name: Exact or qualified symbol name (e.g. 'HybridSearcher', 'index_codebase', 'CodebaseRAGPipeline.search').
        codebase_path: Codebase root directory. Defaults to current working directory.
        include_usages: If True, also lists all files and line numbers where this symbol is called or imported.
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    return pipeline.lookup_symbol(
        symbol_name=symbol_name,
        codebase_dir=target,
        include_usages=include_usages,
    )


@app.tool()
def codebase_rag_inspect_branches(
    symbol_name: str,
    file_path: str = "",
    codebase_path: str = "",
) -> str:
    """
    Runs deterministic AST, Control-Flow Graph (CFG), and in-memory RAM Call-Graph inspection on a target or modified function.
    Detects:
    - Direct & cross-file transitive N+1 I/O calls inside loops
    - Missing else/fallthrough guards and conditional branches
    - Bare or swallowed exceptions ('except: pass')
    - Unprotected external I/O calls outside try/except
    - Upstream caller contract risks (callers without try/except) with 1-hop RAM `chunk:<id>` pointers
    Call this immediately AFTER writing or editing a function and BEFORE writing unit tests.

    Args:
        symbol_name: Function, method, or class name to inspect (e.g. 'process_order', 'PaymentProcessor.charge_card').
        file_path: Optional relative or absolute file path containing the symbol (reads fresh disk bytes if provided).
        codebase_path: Codebase root directory. Defaults to current working directory.
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    return pipeline.inspect_branches(
        symbol_name=symbol_name,
        file_path=file_path or None,
        codebase_dir=target,
    )


@app.tool()
def codebase_rag_status(codebase_path: str = "") -> str:
    """
    Checks the current indexing and synchronization status of a codebase,
    including any active or recently finished background indexing job.

    Args:
        codebase_path: Codebase root directory. Defaults to current working directory.
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    # Reload from disk on the main thread so status reflects any background thread writes.
    pipeline._active_codebase = None
    status = pipeline.get_status(target)

    sync_status = "[IN SYNC]" if status["is_in_sync"] else "[OUT OF SYNC] (Changes detected)"
    lines = [
        f"Codebase RAG Status for `{target}`:",
        f"- Status: {sync_status}",
        f"- Hardware Device: {status['hardware_device']}",
        f"- Total Source Files: {status['total_files']}",
        f"- Indexed Files in DB: {status['indexed_files']}",
        f"- Total Vector Chunks: {status['total_chunks']}",
        f"- Pending Changes -> Added: {status['pending_added']}, Modified: {status['pending_modified']}, Deleted: {status['pending_deleted']}",
        f"- Storage Location: `{status['storage_path']}`",
    ]

    job = _get_job_snapshot(target)
    if job:
        if job["status"] == "running":
            elapsed = round(time.time() - job["started_at"], 1)
            lines.append(f"- Background Job: [RUNNING] (job_id={job['job_id']}, elapsed={elapsed}s, max_files={job['max_files']})")
        elif job["status"] == "completed":
            lines.append(f"- Background Job: [COMPLETED] (job_id={job['job_id']}, elapsed={job['elapsed_seconds']}s)")
            if job.get("summary"):
                lines.append(f"\nLast Job Result:\n{job['summary']}")
        elif job["status"] == "failed":
            lines.append(f"- Background Job: [FAILED] (job_id={job['job_id']}, elapsed={job['elapsed_seconds']}s, error={job['error']})")

    return "\n".join(lines)


@app.tool()
def codebase_rag_sync(
    codebase_path: str = "",
    file_pattern: str = "",
    max_files: int = 500,
    background: bool = True,
) -> str:
    """
    Performs a progressive sync, identifying modified, added, or newly ignored noise files and updating embeddings.
    Supports optional `file_pattern` to focus syncing on a specific folder or microservice.
    By default (`background=True`), launches syncing in a background thread and returns immediately.

    Args:
        codebase_path: Codebase root directory. Defaults to current working directory.
        file_pattern: Optional glob or folder prefix to focus syncing on (e.g. 'services/cfp-svc-ap/*').
        max_files: Maximum number of prioritized files to embed in one call (default 500; 0 for unlimited).
        background: If True (default), runs syncing in a background thread and returns immediately with job status.
    """
    target = _resolve_target_path(codebase_path)
    if not target.exists() or not target.is_dir():
        return f"Error: Target directory does not exist or is not a directory: {target}"

    limit = max_files if max_files and max_files > 0 else None
    if background:
        return _start_background_job(target, False, file_pattern, limit)

    summary = pipeline.index_codebase(
        target,
        force_full=False,
        file_pattern=file_pattern or None,
        max_files=limit,
        scope_only=bool(file_pattern),
    )
    return summary.format_text()


def main():
    """Runs the MCP server over stdio."""
    app.run()


if __name__ == "__main__":
    main()

