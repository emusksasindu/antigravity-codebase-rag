# Antigravity Codebase RAG 🚀

High-speed, progressive codebase RAG (Retrieval-Augmented Generation) pipeline built on top of the **Google Antigravity Python SDK** (`google-antigravity`).

## 🌟 Key Features

1. **Progressive / Incremental Indexing (`ප්‍රොග්‍රෙසිව් එම්බෙඩින්ග්ස්`)**:
   - Compares file modification times (`mtime`), sizes, and SHA-256 hashes against cached index state.
   - **Zero Compute for Unchanged Files**: Skips unchanged files instantaneously (<0.04s across the repository).
   - Dynamically indexes only newly added or modified files and purges deleted files from the vector index.

2. **Balanced GPU Acceleration (NVIDIA RTX 3050) & CPU Pipeline**:
   - **GPU (RTX 3050 via DirectML/CUDA)**: Accelerates neural tensor embeddings and batch vector operations on dedicated 8GB VRAM.
   - **CPU**: Handles high-speed filesystem traversal, AST/syntax code chunking, SHA-256 change detection, and BM25 lexical tokenization.
   - **Automatic Fallback**: Seamlessly falls back to optimized CPU SIMD execution if GPU VRAM is constrained.

3. **AST & Structural Code Chunking + Context Stacking**:
   - Uses Python AST parsing and multi-language structural boundary detection so functions, classes, and methods are never cut mid-block.
   - Stacks enclosing class/module scope (`Scope: class CodebaseRAGPipeline > def index_codebase`) and prefixes 1-indexed line numbers on every returned snippet for immediate agent editing.

4. **Hybrid Search (Dense Vector + BM25 Lexical + RRF + Symbol Boosting)**:
   - Combines semantic understanding with exact code symbol matching using Reciprocal Rank Fusion (RRF), deterministic symbol/filename boosting, overlapping chunk merging, and glob/path filtering (`file_pattern`).

5. **Multi-Surface Antigravity Integration**:
   - **MCP Server**: Integrated into `~/.gemini/config/mcp_config.json` as `antigravity-codebase-rag`, offering 6 native tools (`codebase_rag_repo_map`, `codebase_rag_symbol_lookup`, `codebase_rag_search`, `codebase_rag_index`, `codebase_rag_status`, `codebase_rag_sync`).
   - **Global Skill**: Added to `~/.gemini/config/plugins/codebase-rag-plugin/skills/codebase-rag/SKILL.md`.
   - **Antigravity SDK Agent**: Programmatically spawns `google.antigravity.Agent` configured with local RAG tools.
   - **Global CLI**: Run `agy-rag` from any terminal or PowerShell.

---

## 🛠️ CLI Quickstart

The `agy-rag` command is globally available on PATH:

```powershell
# 1. Index or reset (--force) the current codebase
agy-rag index . --force

# 2. Generate a structural Repository Map (files, classes, functions, exact line ranges)
agy-rag map --filter "*.py"

# 3. Look up exact symbol definition & all call sites across the codebase
agy-rag symbol "CodebaseRAGPipeline"

# 4. Search for code concepts or symbols (with optional file_pattern filter)
agy-rag search "progressive file hashing and change detection" --filter "antigravity_rag/*"
agy-rag search "class LocalAgentConfig" --mode symbol

# 5. Check index health and file sync status
agy-rag status

# 6. Live file watcher (automatically updates embeddings when files change)
agy-rag watch .

# 7. Ask the Antigravity SDK Agent directly
agy-rag ask "How does the incremental indexing work?"
```

---

## 🔌 MCP Tools for Antigravity

The MCP server is registered in your Antigravity configuration. Antigravity can call:

| Tool | Description |
| :--- | :--- |
| `codebase_rag_repo_map` | Generates an Aider-style structural Repository Map of files, classes, and function signatures with exact line numbers. |
| `codebase_rag_symbol_lookup` | Locates exact AST/structural definition(s) of any symbol and traces all callers/references across the codebase. |
| `codebase_rag_search` | Performs AST-aware hybrid semantic & symbol search with auto-sync, path filtering, and 1-indexed line-numbered snippets. |
| `codebase_rag_index` | Indexes, progressively updates, or resets (`force_reindex=True`) the target codebase. |
| `codebase_rag_status` | Returns total indexed files, chunk counts, and sync status. |
| `codebase_rag_sync` | Identifies changed files and re-indexes only what was modified. |

---

## 🐍 Python SDK Integration

```python
import asyncio
from antigravity_rag.pipeline import CodebaseRAGPipeline

pipeline = CodebaseRAGPipeline()

# Progressive indexing
summary = pipeline.index_codebase("./my-project")
print(summary.format_text())

# Search
results = pipeline.search("how does vector search work", top_k=5)
for res in results:
    print(f"{res.file_path}:{res.start_line} - Score: {res.score}")
```

### Running the SDK Agent:
```python
from antigravity_rag.sdk_agent import CodebaseRAGAgent

agent = CodebaseRAGAgent("./my-project")
answer = await agent.query("Explain the hybrid search mechanism")
print(answer)
```
