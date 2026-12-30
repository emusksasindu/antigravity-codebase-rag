# Antigravity Codebase RAG 🚀

Ultra-fast, **Zero-Vector Pure CPU/RAM** AST, Control-Flow Graph (CFG), Call-Graph, and BM25 Codebase Intelligence Pipeline built for **Google Antigravity** (`google-antigravity`) and multi-agent coding harnesses — now powered by a **Native Rust Engine (`3.14 MB` single binary, 15x–25x faster than Python)**.

---

## ⚡ Native Rust v3.0 Engine Benchmark (Python v1 vs Rust v2 vs Rust v3)

Measured head-to-head on `antigravity-codebase-rag` (Windows 11 x64, `6.67 MB` standalone binary — includes real `tree-sitter` AST grammars for Python/Rust/TS/JS/Go, 128d Pure-CPU `Model2Vec`-style Semantic Layer, `bincode` binary cache, OS File Watcher, `@changed` Git diff scope, and Stack-Trace Auto-Resolver):

| Operation | Python v1 (`.venv`) | Rust v2 (`chunks.json`) | **Rust v3.0 (`tree-sitter` + Semantic + `bincode`)** | Speedup vs Python |
| :--- | :---: | :---: | :---: | :---: |
| **Full Force Re-Index** | `2,349.02 ms` | `153.58 ms` | **`133.12 ms`** | **17.6x faster** |
| **Progressive Sync (Up-to-date)** | `987.41 ms` | `47.56 ms` | **`31.33 ms`** | **31.5x faster** |
| **3-Way Hybrid Search (BM25 + AST + Semantic)** | `975.32 ms` | `51.82 ms` | **`33.19 ms`** | **29.4x faster** |
| **Iterative PageRank Repo Map** | `886.99 ms` | `46.06 ms` | **`39.27 ms`** | **22.6x faster** |
| **O(1) Symbol Lookup** | `956.13 ms` | `38.33 ms` | **`31.70 ms`** | **30.2x faster** |
| **Status Check** | `778.04 ms` | `40.34 ms` | **`32.13 ms`** | **24.2x faster** |
| **Warm Persistent MCP (10 Live Tool Calls)** | `~5,000+ ms` | — | **`68.58 ms` (`6.86 ms / call`)** | **~75x faster** |

### Quick Build & Run (Rust)
```powershell
# Build optimized native binary (3.14 MB)
cargo build --release

# Start MCP stdio server directly (scripts/run_mcp.bat auto-detects this binary!)
.\target\release\antigravity-codebase-rag.exe mcp

# CLI usage
.\target\release\antigravity-codebase-rag.exe index . --force
.\target\release\antigravity-codebase-rag.exe search "HybridSearcher" --path .
.\target\release\antigravity-codebase-rag.exe map .
.\target\release\antigravity-codebase-rag.exe symbol BranchInspector --path .
.\target\release\antigravity-codebase-rag.exe inspect inspect --path .
```

---

## 🔥 Architecture Update (v2.0): Why We Replaced GPU Vector Databases with Pure CPU/RAM AST + Call-Graph + BM25

> **Release Note (`v2.0` — Commit `262e1f1`)**: Following extensive production benchmarking with autonomous multi-agent coding workflows, **we completely removed the dense GPU vector embedding layer (`FastEmbed` / ONNX / DirectML / `vectors.npy`)** in favor of a **100% Pure CPU/RAM AST + Call-Graph + Sub-Tokenized BM25 + Stage-2 Structural Reranker Engine**.

### Why Vector DBs Underperform for Autonomous Coding Agents
In real-world agentic software engineering, **90%+ of actionable retrieval value** comes from exact structural ground truth—AST symbol definitions, cross-file call graphs (`used_by` / `calls`), function signatures, control-flow branch analysis, and sub-tokenized identifier matching (`camelCase` / `snake_case`):
1. **Eliminating GPU Lock Contention & Subagent Timeouts**: When 3–5 parallel subagents invoke RAG tools concurrently, ONNX/DirectML GPU vector sessions suffer from driver lock contention, cold-start model loading delays, and multi-minute timeouts. Moving to pure CPU/RAM dropped cold-start latency to **`0.00ms`** with **zero thread/process contention**.
2. **Sub-Tokenized BM25 + Stage-2 Structural Reranking Outperforms Dense Vectors on Code**: Dense embedding models (`bge-small` / `bge-m3`) often blur distinct identifiers that share general English semantics. By combining **Code-Expanded Sub-Tokenized BM25**, **O(1) AST Symbol & Call-Graph Matching**, and a **ColBERT-inspired Stage-2 Late-Interaction Structural Reranker** (scoring token coverage across function signatures, symbol definitions, scope hierarchy, and code bodies), agents locate the exact target function on Turn 1.
3. **10ms Progressive Sync (6x Faster Execution)**: Without neural tensor re-embedding on every file edit, incremental codebase synchronization (`xxhash.xxh3_64` + AST chunking + `orjson` persistence) completes in **`~10ms` (`0.01s`)**, and the entire 15-test unit & integration suite runs in **`1.1 seconds`** (down from `6.8+ seconds`).

| Metric / Capability | v1.0 (GPU Vector + BM25 Hybrid) | v2.0 (Zero-Vector AST + RAM Call-Graph + BM25) |
| :--- | :--- | :--- |
| **Cold-Start Latency** | `1.5s – 4.0s` (ONNX / DirectML init) | **`0.00ms` (Instantaneous CPU/RAM)** |
| **Parallel Subagent Concurrency** | Prone to GPU lock contention / timeouts | **100% Lock-Free Concurrent Execution** |
| **Incremental File Sync** | `0.5s – 3.0s` (GPU vector re-embedding) | **`~0.01s` (`10ms` via `xxhash` + `orjson`)** |
| **Cross-File N+1 & Branch Audit** | Not available | **Deterministic AST + CFG + RAM Graph (`~2ms`)** |
| **Inline Harness Delivery** | Frequently spilled to `output.txt` (>8 KB) | **Strict `< 5500` Char Inline Budget + `chunk:<id>` Pointers** |
| **Disk Cache Footprint** | `chunks.json` + heavy `vectors.npy` | **Compact `chunks.json` (`orjson`) + `index_meta.json` only** |

---

## 🌟 Key Features

1. **Zero-Vector Hybrid Search (BM25 + AST Call-Graph + Stage-2 Structural Reranker)**:
   - **Pre-Filtered Candidate Retrieval**: Applies `file_pattern` globs *before* top-$k$ selection so scoped folder/file searches never drop results.
   - **Code Query Expansion**: Automatically splits `camelCase` and `snake_case` identifiers into constituent sub-tokens.
   - **Reciprocal Rank Fusion (RRF) + Stage-2 Late-Interaction Reranker**: Fuses sub-tokenized BM25 lexical scores with O(1) AST symbol, scope, and path scores, then re-ranks candidates by signature and structural token alignment.

2. **Deterministic Post-Edit AST & Call-Graph Branch Inspector (`codebase_rag_inspect_branches`)**:
   - **Cross-File Transitive N+1 Detection**: Traces calls inside `for`/`while`/comprehensions across files up to 3 hops in RAM (`loop -> helper_fn() -> db.execute`) in `~2ms`.
   - **Missing `else` & Fallthrough Guards**: Identifies conditional branches lacking `else` clauses or terminal early exits (`return`, `raise`, `break`, `continue`).
   - **Exception & I/O Safety**: Flags bare `except:`, swallowed exceptions (`except: pass`), and external DB/HTTP/filesystem I/O outside `try/except`.
   - **Upstream Caller Contract Verification (`used_by`)**: Checks every caller across the codebase in RAM and flags callers invoking the target function without `try/except` protection.
   - **Turn-1 Inline `⚠️ [RISKS: ...]` Banners**: Automatically attaches an ultra-compact 1-line risk banner to the top 3 hybrid search chunks so agents see structural bugs on Turn 1.

3. **Strict Inline Character Budget (`< 5500 chars`) & In-Memory Graph Navigation**:
   - Guarantees every MCP tool response stays under `5,500` characters so IDE harnesses **never** spill outputs into external `output.txt` files.
   - Appends **`📌 Overflow Matches`** and **`🧭 Next Graph Hops (1-Hop Call-Graph Pointers)`** to every search and symbol lookup, enabling instant O(1) RAM traversal via:
     - `query="chunk:<chunk_id>"` (or `chunk:id1,id2`) — O(1) direct chunk retrieval from RAM
     - `query="graph:<SymbolName>"` — 1-hop caller + callee ego-network retrieval
     - `query="<query> @page:2"` — Zero-disk cursor pagination
     - `query="ConceptA || ConceptB"` — Single-turn multi-query batch retrieval

4. **Graph-RAG PageRank Repository Map (`codebase_rag_repo_map`)**:
   - Builds a cross-file symbol dependency graph (`File A` imports/calls symbols defined in `File B`) and ranks files by **PageRank centrality** (`networkx`) so architecturally core modules surface first.

5. **Multi-Language Brace-Balanced AST Chunking & Contextual Headers**:
   - Native Python `ast` parsing plus a brace/scope-balanced multi-language structural parser for TypeScript, JavaScript, JSX/TSX, Go, Rust, Java, C++, and C# with exact `start_line`, `end_line`, `parent` class/struct linkage, and Anthropic-style Contextual Retrieval headers (`Module`, `Scope`, `Symbols`, `Imports`, `Calls`, `Signatures`).

---

## 🔌 MCP Tools for Antigravity

Registered as `antigravity-codebase-rag`, exposing **7 native tools**:

| Tool | Description |
| :--- | :--- |
| `codebase_rag_search` | Zero-vector hybrid search (BM25 + AST Call-Graph + Stage-2 Reranker) with Turn-1 `⚠️ [RISKS: ...]` banners, `\|\|` batch queries, `chunk:<id>`, `graph:<symbol>`, and `@page:N` navigation (`< 5500 chars` inline). |
| `codebase_rag_inspect_branches` | Deterministic AST, CFG, and RAM Call-Graph inspection on any function/method: detects cross-file N+1 loop I/O, missing `else` guards, swallowed exceptions, and unprotected upstream callers. |
| `codebase_rag_symbol_lookup` | O(1) inverted-index symbol definition lookup and in-memory call-site tracing (with automatic comment false-positive filtering and 1-hop graph pointers). |
| `codebase_rag_repo_map` | Generates a PageRank-ordered structural Repository Map of files, classes, and function signatures with exact 1-indexed line ranges and `@page:N` pagination. |
| `codebase_rag_index` | Initializes, progressively updates, or resets (`force_reindex=True`) the target codebase index in `~/.gemini/antigravity/cache/codebase_rag` (zero in-repo file pollution). |
| `codebase_rag_status` | Reports indexed file counts, chunk counts, and pending change detection state. |
| `codebase_rag_sync` | Progressively syncs modified, added, or deleted files in `~10ms` using `xxhash` (`xxh3_64`) and `orjson`. |

---

## 🛠️ CLI Quickstart

```powershell
# 1. Index or reset (--force) the current codebase
agy-rag index . --force

# 2. Generate a PageRank-ordered Structural Repository Map
agy-rag map --filter "*.py"

# 3. Look up exact symbol definition & all call sites in O(1)
agy-rag symbol "CodebaseRAGPipeline"

# 4. Hybrid AST + BM25 + Stage-2 Reranked Search
agy-rag search "cross-file transitive N+1 detection" --filter "antigravity_rag/*"
agy-rag search "BranchInspector || HybridSearcher"

# 5. Direct in-memory chunk & 1-hop call-graph navigation
agy-rag search "chunk:antigravity_rag/branch_inspector.py:3"
agy-rag search "graph:inspect_branches"

# 6. Check index health and sync status
agy-rag status
```

---

## 🐍 Python SDK Integration & Closed-Loop Verification

```python
from antigravity_rag.pipeline import CodebaseRAGPipeline

pipeline = CodebaseRAGPipeline()

# 1. Instantaneous CPU/RAM Progressive Indexing (~10ms on changes)
summary = pipeline.index_codebase("./my-project")
print(summary.format_text())

# 2. Hybrid Search with Inline [RISKS: ...] & 1-Hop Next Graph Hops (< 5500 chars)
results = pipeline.search("sync_active_users", top_k=5, mode="hybrid")
print(pipeline.format_search_results(results, query="sync_active_users"))

# 3. Post-Edit Deterministic AST + RAM Call-Graph Branch Inspection
risk_report = pipeline.inspect_branches("sync_active_users", file_path="service.py")
print(risk_report)
```

---

## 🧪 Running the Test Suite

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
*(Runs all 15 unit and integration tests—covering multi-language AST chunking, pre-filtered search, Stage-2 reranking, O(1) symbol lookup, PageRank repo map, `< 5500` char cursor/graph navigation, legacy cache auto-backfill, cross-file N+1 branch inspection, and background MCP sync—in **~1.1 seconds**).*
