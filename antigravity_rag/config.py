import os
from pathlib import Path
from pydantic import BaseModel, Field


class RAGConfig(BaseModel):
    """Configuration options for Antigravity Codebase RAG."""

    embedding_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="FastEmbed model for ultra-fast local embeddings.",
    )
    embedding_dim: int = Field(
        default=384,
        description="Dimensionality of embeddings (384 for bge-small).",
    )
    device: str = Field(
        default="auto",
        description="Hardware acceleration device: 'auto' (GPU if available, fallback CPU), 'gpu', or 'cpu'.",
    )
    chunk_size_lines: int = Field(
        default=50,
        description="Target number of lines when splitting oversized blocks or plain text.",
    )
    max_ast_chunk_lines: int = Field(
        default=85,
        description="Maximum lines for a single AST function/class block before splitting into sub-chunks.",
    )
    chunk_overlap_lines: int = Field(
        default=10,
        description="Number of overlapping lines between consecutive sub-chunks.",
    )
    min_chunk_lines: int = Field(
        default=3,
        description="Ignore tiny chunks fewer than this number of lines.",
    )
    index_dir_name: str = Field(
        default=".antigravity_rag",
        description="Directory inside target codebase where index artifacts are stored.",
    )
    global_cache_dir: Path = Field(
        default=Path(os.path.expanduser("~")) / ".gemini" / "antigravity" / "cache" / "codebase_rag",
        description="Fallback global cache directory when codebase is read-only.",
    )
    supported_extensions: list[str] = Field(
        default=[
            ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
            ".go", ".rs", ".java", ".kt", ".c", ".cpp", ".cc", ".cxx", ".h", ".hpp",
            ".cs", ".php", ".rb", ".swift", ".scala", ".lua", ".sh", ".bash", ".ps1",
            ".sql", ".html", ".css", ".scss", ".json", ".yaml", ".yml", ".toml",
            ".md", ".rst", ".txt", ".pbtxt", ".proto", ".dockerfile", "Dockerfile"
        ],
        description="File extensions to include in indexing.",
    )
    ignore_patterns: list[str] = Field(
        default=[
            ".git", ".venv", "venv", "env", "node_modules", "dist", "build", "target",
            "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
            ".coverage", ".egg-info", ".eggs", ".antigravity_rag", ".idea", ".vscode",
            "coverage", "htmlcov", ".next", ".nuxt", "out", "bin", "obj", ".turbo",
            ".cache", "tmp", "temp", "migrations", "__snapshots__", "storybook-static",
            "vendor", "bower_components"
        ],
        description="Directory patterns to ignore during codebase scanning.",
    )
    ignore_file_patterns: list[str] = Field(
        default=[
            "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
            "Pipfile.lock", "Cargo.lock", "composer.lock", "go.sum", "uv.lock",
            "*.min.js", "*.min.css", "*.bundle.js", "*.chunk.js", "*.map",
            "*.d.ts", "*_pb2.py", "*_pb2_grpc.py", "*.pb.go", "*.generated.*",
            "wsgi.py", "asgi.py", "manage.py"
        ],
        description="Boilerplate, lockfile, and auto-generated file patterns to skip.",
    )
    min_init_file_bytes: int = Field(
        default=64,
        description="Skip empty or trivial __init__.py files smaller than this size in bytes.",
    )
    auto_sync_max_files: int = Field(
        default=250,
        description="Maximum number of query-prioritized files to embed in a single on-demand search sync.",
    )
    max_file_size_bytes: int = Field(
        default=500_000,  # 500 KB
        description="Skip files larger than this size in bytes to prevent indexing huge generated bundles.",
    )
    batch_size: int = Field(
        default=128,
        description="Batch size for generating embeddings.",
    )
    sync_cooldown_seconds: float = Field(
        default=1.5,
        description="Cooldown window in seconds to skip redundant full-directory disk scans on rapid consecutive queries.",
    )
    enable_reranker: bool = Field(
        default=True,
        description="Enable Stage-2 Late-Interaction & Structural Cross-Scoring Reranker after Hybrid RRF.",
    )
    enable_query_expansion: bool = Field(
        default=True,
        description="Enable code-aware identifier & camelCase/snake_case query expansion.",
    )
    enable_pagerank_repo_map: bool = Field(
        default=True,
        description="Rank files and symbols in Repo Map using dependency graph PageRank centrality.",
    )
    default_max_output_tokens: int = Field(
        default=1300,
        description="Default token budget (~5200 chars) for inline outputs to prevent harness output.txt truncation.",
    )
    max_inline_chars: int = Field(
        default=5200,
        description="Strict maximum character budget (< 5500 chars) for inline responses with next-hop graph pointers.",
    )
