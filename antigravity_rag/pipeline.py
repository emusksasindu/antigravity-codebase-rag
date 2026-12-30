import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .chunker import CodeChunk, SmartCodeChunker
from .config import RAGConfig
from .embeddings import EmbeddingProvider
from .hybrid_search import HybridSearcher, SearchResult
from .lexical_store import LexicalStore
from .progressive_tracker import FileState, ProgressiveTracker
from .vector_store import VectorStore


@dataclass
class IndexSummary:
    codebase_path: str
    total_files_indexed: int
    total_chunks: int
    added_files: int
    modified_files: int
    deleted_files: int
    unchanged_files: int
    duration_seconds: float
    is_up_to_date: bool
    remaining_pending_files: int = 0

    def to_dict(self) -> dict:
        return {
            "codebase_path": self.codebase_path,
            "total_files_indexed": self.total_files_indexed,
            "total_chunks": self.total_chunks,
            "added_files": self.added_files,
            "modified_files": self.modified_files,
            "deleted_files": self.deleted_files,
            "unchanged_files": self.unchanged_files,
            "duration_seconds": round(self.duration_seconds, 3),
            "is_up_to_date": self.is_up_to_date,
            "remaining_pending_files": self.remaining_pending_files,
        }

    def format_text(self) -> str:
        if self.is_up_to_date:
            return (
                f"[OK] Codebase index is completely UP TO DATE.\n"
                f"- Total files: {self.total_files_indexed}\n"
                f"- Total chunks: {self.total_chunks}\n"
                f"- Duration: {self.duration_seconds:.2f}s (no re-embedding needed)"
            )
        pending_str = (
            f"\n- Remaining Pending Files (deferred for on-demand sync): {self.remaining_pending_files}"
            if self.remaining_pending_files > 0
            else ""
        )
        return (
            f"[PROGRESSIVE SYNC] Indexing Complete in {self.duration_seconds:.2f}s:\n"
            f"- Added: {self.added_files} files\n"
            f"- Modified: {self.modified_files} files\n"
            f"- Deleted (or pruned noise): {self.deleted_files} files\n"
            f"- Unchanged (skipped): {self.unchanged_files} files\n"
            f"- Total Indexed Files: {self.total_files_indexed}\n"
            f"- Total Indexed Chunks: {self.total_chunks}{pending_str}"
        )


class CodebaseRAGPipeline:
    """End-to-end Progressive Codebase RAG Pipeline with High-Speed Hybrid Vector/BM25 Search."""

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()
        self.chunker = SmartCodeChunker(self.config)
        self.embedding_provider = EmbeddingProvider(self.config)
        self._active_codebase: Optional[Path] = None
        self._storage_dir: Optional[Path] = None
        self._tracker: Optional[ProgressiveTracker] = None
        self._vector_store = VectorStore(self.config.embedding_dim)
        self._lexical_store = LexicalStore()
        self._searcher: Optional[HybridSearcher] = None
        self._file_states: Dict[str, FileState] = {}
        self._last_sync_time: float = 0.0

    def _resolve_storage_dir(self, codebase_path: Path) -> Path:
        """
        Resolves the index storage directory inside the central global cache (~/.gemini/antigravity/cache/codebase_rag)
        so zero index files (.antigravity_rag, chunks.json, vectors.npy) are ever created inside the user's codebase.
        Automatically migrates and removes any legacy local .antigravity_rag directory if present.
        """
        import hashlib
        import re
        import shutil

        resolved = codebase_path.resolve()
        norm_key = str(resolved).replace("\\", "/").rstrip("/").lower()
        path_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:16]
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", resolved.name) or "codebase"

        global_dir = self.config.global_cache_dir / f"{safe_name}_{path_hash}"
        global_dir.mkdir(parents=True, exist_ok=True)

        # Clean up any legacy in-repo .antigravity_rag folder so Git working tree stays 100% clean
        legacy_local_dir = resolved / self.config.index_dir_name
        if legacy_local_dir.exists() and legacy_local_dir.is_dir():
            try:
                for artifact in ("vectors.npy", "chunks.json", "index_meta.json"):
                    src_file = legacy_local_dir / artifact
                    dst_file = global_dir / artifact
                    if src_file.exists() and not dst_file.exists():
                        shutil.move(str(src_file), str(dst_file))
                shutil.rmtree(legacy_local_dir, ignore_errors=True)
            except Exception:
                pass

        return global_dir

    def _load_metadata(self) -> Dict[str, FileState]:
        meta_file = self._storage_dir / "index_meta.json"
        if not meta_file.exists():
            return {}
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            saved_root = data.get("codebase_root", "")
            if saved_root and self._active_codebase:
                norm_saved = saved_root.replace("\\", "/").rstrip("/").lower()
                norm_active = str(self._active_codebase).replace("\\", "/").rstrip("/").lower()
                if norm_saved != norm_active:
                    return {}
            return {path: FileState.from_dict(d) for path, d in data.get("files", {}).items()}
        except Exception:
            return {}

    def _save_metadata(self):
        meta_file = self._storage_dir / "index_meta.json"
        data = {
            "version": "1.0",
            "last_updated": time.time(),
            "codebase_root": str(self._active_codebase),
            "total_chunks": len(self._vector_store),
            "files": {path: state.to_dict() for path, state in self._file_states.items()},
        }
        temp_file = self._storage_dir / "index_meta.json.tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        if temp_file.exists():
            temp_file.replace(meta_file)

    def load_index(self, codebase_dir: str | Path) -> bool:
        """Loads an existing index from disk into memory, completely resetting previous codebase state and purging orphan chunks."""
        path = Path(codebase_dir).resolve()
        self._active_codebase = path
        self._storage_dir = self._resolve_storage_dir(path)
        self._tracker = ProgressiveTracker(path, self.config)

        # Guarantee complete codebase isolation: reset in-memory stores
        self._vector_store = VectorStore(self.config.embedding_dim)
        self._lexical_store = LexicalStore()
        self._searcher = None
        self._file_states = self._load_metadata()

        loaded = self._vector_store.load(self._storage_dir)
        if loaded:
            # Sanitize any orphan chunks that are not in _file_states or do not belong to this codebase
            valid_files = set(self._file_states.keys())
            orphan_files = {
                c.file_path
                for c in self._vector_store.chunks
                if c.file_path not in valid_files or not (path / c.file_path).exists()
            }
            if orphan_files:
                self._vector_store.remove_chunks_for_files(orphan_files)
                self._vector_store.save(self._storage_dir)
                self._save_metadata()

            # Auto-backfill calls & imports in-memory for legacy cached indexes so Call-Graph & PageRank work immediately
            backfilled = False
            for c in self._vector_store.chunks:
                if not getattr(c, "calls", None) and not getattr(c, "imports", None) and c.raw_code:
                    calls, imports = self.chunker.extract_calls_and_imports(c.raw_code, c.symbols)
                    if calls or imports:
                        c.calls = calls
                        c.imports = imports
                        backfilled = True
            if backfilled:
                self._vector_store._rebuild_index_map()

            self._lexical_store.build_from_chunks(self._vector_store.chunks)
            self._searcher = HybridSearcher(
                self._vector_store,
                self._lexical_store,
                self.embedding_provider,
                enable_reranker=getattr(self.config, "enable_reranker", True),
                enable_query_expansion=getattr(self.config, "enable_query_expansion", True),
            )
        return loaded

    def index_codebase(
        self,
        codebase_dir: str | Path,
        force_full: bool = False,
        file_pattern: Optional[str] = None,
        focus_query: Optional[str] = None,
        max_files: Optional[int] = None,
        scope_only: bool = False,
    ) -> IndexSummary:
        """
        Incrementally/progressively indexes a codebase with Smart Priority & Scope Focusing.
        - Existing indexed files that haven't changed are 100% preserved (zero re-embedding).
        - Newly ignored noise files (e.g., migrations, lockfiles, boilerplate) are automatically pruned.
        - Pending files are prioritized by `file_pattern`, `focus_query` keywords, and core code vs tests.
        """
        start_time = time.time()
        path = Path(codebase_dir).resolve()
        self._active_codebase = path
        self._storage_dir = self._resolve_storage_dir(path)
        self._tracker = ProgressiveTracker(path, self.config)

        # Load existing index if present
        if not force_full:
            self.load_index(path)
        else:
            self._file_states = {}
            self._vector_store = VectorStore(self.config.embedding_dim)

        # Scan filesystem for eligible code files (automatically skipping migrations/boilerplate/lockfiles)
        current_files = self._tracker.scan_codebase_files()

        # Detect changes against cached index
        report, new_states = self._tracker.detect_changes(self._file_states, current_files)

        if not report.has_changes and len(self._vector_store) > 0 and not force_full:
            duration = time.time() - start_time
            return IndexSummary(
                codebase_path=str(path),
                total_files_indexed=len(self._file_states),
                total_chunks=len(self._vector_store),
                added_files=0,
                modified_files=0,
                deleted_files=0,
                unchanged_files=len(report.unchanged),
                duration_seconds=duration,
                is_up_to_date=True,
                remaining_pending_files=0,
            )

        # Determine candidate files to embed and prioritize them intelligently
        all_candidates = report.added + report.modified
        if scope_only and file_pattern:
            filtered_candidates = [
                f for f in all_candidates if HybridSearcher.matches_file_pattern(f, file_pattern)
            ]
        else:
            filtered_candidates = all_candidates

        prioritized_files = ProgressiveTracker.prioritize_files(
            filtered_candidates,
            focus_query=focus_query or "",
            file_pattern=file_pattern or "",
        )

        if max_files is not None and max_files > 0 and len(prioritized_files) > max_files:
            files_to_embed = prioritized_files[:max_files]
        else:
            files_to_embed = prioritized_files

        remaining_pending = max(0, len(all_candidates) - len(files_to_embed))
        embed_set = set(files_to_embed)
        active_added = [a for a in report.added if a in embed_set]
        active_modified = [m for m in report.modified if m in embed_set]

        # 1. Remove deleted (or newly ignored noise) files and active modified files from vector store
        files_to_remove: Set[str] = set(report.deleted + active_modified)
        if files_to_remove:
            self._vector_store.remove_chunks_for_files(files_to_remove)
            for d in report.deleted:
                self._file_states.pop(d, None)
            # Save immediately if deletions/pruning occurred even when files_to_embed is empty
            if not files_to_embed:
                self._vector_store.save(self._storage_dir)
                self._save_metadata()

        # 2. Process prioritized added and modified files in fast in-memory AST + Call-Graph batches (Zero-Vector CPU/RAM)
        batch_size_files = 100

        for i in range(0, len(files_to_embed), batch_size_files):
            file_slice = files_to_embed[i : i + batch_size_files]
            batch_chunks: List[CodeChunk] = []

            for rel_path_str in file_slice:
                full_path = self._active_codebase / rel_path_str
                file_chunks = self.chunker.chunk_file(full_path, rel_path_str)
                if rel_path_str in new_states:
                    new_states[rel_path_str].chunk_count = len(file_chunks)
                    self._file_states[rel_path_str] = new_states[rel_path_str]
                batch_chunks.extend(file_chunks)

            if batch_chunks:
                self._vector_store.add_chunks(batch_chunks)

            # Checkpoint save progress to disk
            self._vector_store.save(self._storage_dir)
            self._save_metadata()

        # 3. Rebuild BM25 lexical index with updated chunks
        self._lexical_store.build_from_chunks(self._vector_store.chunks)

        # Update searcher
        self._searcher = HybridSearcher(
            self._vector_store,
            self._lexical_store,
            self.embedding_provider,
            enable_reranker=getattr(self.config, "enable_reranker", True),
            enable_query_expansion=getattr(self.config, "enable_query_expansion", True),
        )
        self._last_sync_time = time.time()

        duration = time.time() - start_time
        return IndexSummary(
            codebase_path=str(path),
            total_files_indexed=len(self._file_states),
            total_chunks=len(self._vector_store),
            added_files=len(active_added),
            modified_files=len(active_modified),
            deleted_files=len(report.deleted),
            unchanged_files=len(report.unchanged),
            duration_seconds=duration,
            is_up_to_date=False,
            remaining_pending_files=remaining_pending,
        )

    def reset_index(self, codebase_dir: str | Path) -> IndexSummary:
        """Purges all cached vector/metadata artifacts for the codebase and rebuilds the index from scratch."""
        path = Path(codebase_dir).resolve()
        storage_dir = self._resolve_storage_dir(path)
        for artifact in ("vectors.npy", "chunks.json", "index_meta.json"):
            artifact_path = storage_dir / artifact
            if artifact_path.exists():
                try:
                    artifact_path.unlink()
                except OSError:
                    pass
        return self.index_codebase(path, force_full=True)

    def _ensure_ready_and_synced(
        self,
        codebase_dir: Optional[str | Path] = None,
        auto_sync: bool = True,
        focus_query: str = "",
        file_pattern: Optional[str] = None,
    ):
        """
        Ensures the requested codebase index is loaded and progressively synchronized with disk changes,
        prioritizing files that match `file_pattern` and `focus_query` with a bounded per-call budget.
        """
        if codebase_dir:
            path = Path(codebase_dir).resolve()
            if self._active_codebase != path:
                self._last_sync_time = 0.0
                self.load_index(path)

        target = self._active_codebase
        if not target or not target.exists():
            return

        if not self._searcher or len(self._vector_store) == 0:
            self._last_sync_time = 0.0
            self.load_index(target)

        if auto_sync:
            max_sync = getattr(self.config, "auto_sync_max_files", 250)
            if len(self._vector_store) == 0:
                self.index_codebase(
                    target,
                    force_full=False,
                    file_pattern=file_pattern,
                    focus_query=focus_query,
                    max_files=max_sync,
                    scope_only=bool(file_pattern),
                )
            else:
                cooldown = getattr(self.config, "sync_cooldown_seconds", 0.0)
                now = time.time()
                # Check if directory root mtime changed or cooldown expired
                root_mtime_changed = False
                try:
                    root_mtime = target.stat().st_mtime
                    if root_mtime > self._last_sync_time:
                        root_mtime_changed = True
                except OSError:
                    pass

                if (now - self._last_sync_time) >= min(cooldown, 0.02) or root_mtime_changed:
                    tracker = self._tracker or ProgressiveTracker(target, self.config)
                    current_files = tracker.scan_codebase_files()
                    report, _ = tracker.detect_changes(self._file_states, current_files)
                    self._last_sync_time = time.time()
                    if report.has_changes:
                        self.index_codebase(
                            target,
                            force_full=False,
                            file_pattern=file_pattern,
                            focus_query=focus_query,
                            max_files=max_sync,
                            scope_only=bool(file_pattern),
                        )

    @staticmethod
    def _parse_page_directive(text: Optional[str]) -> Tuple[str, int]:
        """Extracts optional '@page:N' cursor directive from a query or file_pattern string."""
        import re as _re
        if not text:
            return "", 1
        m = _re.search(r"(?:^|\s)@page:(\d+)\b", text)
        if not m:
            return text.strip(), 1
        page_num = max(1, int(m.group(1)))
        cleaned = (text[: m.start()] + text[m.end() :]).strip()
        return cleaned, page_num

    @staticmethod
    def _parse_graph_directives(text: str) -> Tuple[str, List[str], str]:
        """
        Extracts optional `@intent=...` and `@dir=calls|callers|both` directives from `graph:` or `plan:` queries.
        Returns `(cleaned_target, intent_tokens, direction)`.
        """
        import re as _re

        if not text:
            return "", [], "both"

        direction = "both"
        dir_match = _re.search(r"(?:^|\s)@dir=(calls|callers|both)\b", text, flags=_re.IGNORECASE)
        if dir_match:
            direction = dir_match.group(1).lower()
            text = (text[: dir_match.start()] + " " + text[dir_match.end() :]).strip()

        intent_tokens: List[str] = []
        # Support @intent="multi word" or @intent=token1,token2 or trailing @intent=foo bar
        intent_quoted = _re.search(r'(?:^|\s)@intent=(?:"([^"]+)"|\'([^\']+)\')', text, flags=_re.IGNORECASE)
        if intent_quoted:
            intent_raw = intent_quoted.group(1) or intent_quoted.group(2) or ""
            intent_tokens.extend(t for t in _re.split(r"[\s,]+", intent_raw.strip()) if t)
            text = (text[: intent_quoted.start()] + " " + text[intent_quoted.end() :]).strip()
        else:
            intent_unquoted = _re.search(r"(?:^|\s)@intent=([^\n]+)$", text, flags=_re.IGNORECASE)
            if intent_unquoted:
                intent_raw = intent_unquoted.group(1).strip()
                intent_tokens.extend(t for t in _re.split(r"[\s,]+", intent_raw) if t)
                text = text[: intent_unquoted.start()].strip()

        return text.strip(), intent_tokens, direction

    def search(
        self,
        query: str,
        codebase_dir: Optional[str | Path] = None,
        top_k: int = 6,
        mode: str = "hybrid",
        file_pattern: Optional[str] = None,
        auto_sync: bool = True,
    ) -> List[SearchResult]:
        """
        Performs high-speed search across the indexed codebase with query-prioritized progressive sync.
        Also supports O(1) direct in-memory cursor queries:
        - `chunk:<chunk_id>` (or `chunk:id1,id2`): Retrieves exact chunk(s) by ID directly from RAM.
        - `graph:<symbol_name> [@intent=...] [@dir=calls|callers|both]`: Intent-pruned 1-hop ego-network.
        - `plan:<SymA -> SymB -> SymC> [@intent=...] [@dir=calls|callers|both]`: Parse-Don't-Execute
          planned single-hop traversal with soft AST fallback and bridge discovery.
        - `<query> @page:<N>`: Cursor pagination through ranked search candidates.
        """
        clean_query, page_num = self._parse_page_directive(query)
        self._ensure_ready_and_synced(
            codebase_dir,
            auto_sync=auto_sync,
            focus_query=clean_query,
            file_pattern=file_pattern,
        )

        if not self._searcher or len(self._vector_store) == 0:
            return []

        filter_fn = (
            (lambda c: self._searcher.matches_file_pattern(c.file_path, file_pattern))
            if (file_pattern and file_pattern.strip())
            else None
        )

        # 1. Direct O(1) Chunk Pointer Navigation: query="chunk:path/to/file.py:2"
        if clean_query.lower().startswith("chunk:"):
            raw_ids = [cid.strip() for cid in clean_query[6:].split(",") if cid.strip()]
            direct_results: List[SearchResult] = []
            for cid in raw_ids:
                chunk = self._vector_store.get_chunk_by_id(cid)
                if chunk:
                    direct_results.append(
                        SearchResult(
                            chunk_id=chunk.chunk_id,
                            file_path=chunk.file_path,
                            start_line=chunk.start_line,
                            end_line=chunk.end_line,
                            language=chunk.language,
                            symbols=chunk.symbols,
                            score=1.0,
                            raw_code=chunk.raw_code,
                            search_type="direct_chunk",
                            scope=chunk.scope,
                            signatures=chunk.signatures,
                        )
                    )
            return direct_results

        # 1b. Parse-Don't-Execute Planned Single-Hop Traversal: query="plan:SymA -> SymB -> SymC"
        if clean_query.lower().startswith("plan:"):
            raw_plan, intent_tokens, direction = self._parse_graph_directives(clean_query[5:].strip())
            confirmed_hops, _ = self._vector_store.execute_planned_traversal(
                plan_query=raw_plan,
                max_per_hop=2,
                intent_tokens=intent_tokens,
                direction=direction,
                filter_fn=filter_fn,
            )
            plan_results: List[SearchResult] = []
            total_hops = max(1, len(confirmed_hops))
            for idx_h, (hop_label, h_chunk) in enumerate(confirmed_hops):
                tier = "bridge" if hop_label.startswith("plan_bridge:") else "confirmed"
                plan_results.append(
                    SearchResult(
                        chunk_id=h_chunk.chunk_id,
                        file_path=h_chunk.file_path,
                        start_line=h_chunk.start_line,
                        end_line=h_chunk.end_line,
                        language=h_chunk.language,
                        symbols=h_chunk.symbols,
                        score=round(1.0 - (idx_h / (total_hops + 1)) * 0.2, 4),
                        raw_code=h_chunk.raw_code,
                        search_type=hop_label,
                        scope=h_chunk.scope,
                        signatures=h_chunk.signatures,
                        path_tier=tier,
                        path_reason=hop_label,
                    )
                )
            if plan_results:
                return plan_results[: max(top_k, 6)]
            # Soft fallback to hybrid search if plan had no resolvable AST symbols
            fallback_q = raw_plan.replace("->", " ").replace("=>", " ").strip()
            if fallback_q:
                return self._searcher.search(
                    query=fallback_q, top_k=top_k, mode="hybrid", file_pattern=file_pattern
                )
            return []

        # 2. Direct Intent-Pruned 1-Hop Call-Graph Ego-Network Navigation: query="graph:SymbolName [@intent=...] [@dir=...]"
        if clean_query.lower().startswith("graph:"):
            raw_graph_body, intent_tokens, direction = self._parse_graph_directives(clean_query[6:].strip())
            # Support optional inline intent after symbol name: "graph:OrderService payment rollback"
            parts = raw_graph_body.split()
            sym_target = parts[0] if parts else ""
            if len(parts) > 1:
                intent_tokens = intent_tokens + parts[1:]

            exact_defs, ci_defs = self._vector_store.lookup_symbol_chunks(sym_target) if sym_target else ([], [])
            seed_chunks = exact_defs if exact_defs else ci_defs
            if filter_fn is not None and seed_chunks:
                seed_chunks = [c for c in seed_chunks if filter_fn(c)]
            if not seed_chunks and raw_graph_body:
                seed_res = self._searcher.search(
                    query=raw_graph_body, top_k=2, mode="hybrid", file_pattern=file_pattern
                )
                seed_chunks = [
                    self._vector_store.get_chunk_by_id(r.chunk_id)
                    for r in seed_res
                    if self._vector_store.get_chunk_by_id(r.chunk_id) is not None
                ]
            outgoing, incoming = self._vector_store.get_graph_neighbors(
                seed_chunks,
                max_neighbors=top_k,
                intent_tokens=intent_tokens if intent_tokens else None,
                direction=direction,
            )
            graph_results: List[SearchResult] = []
            for sc in seed_chunks[:2]:
                graph_results.append(
                    SearchResult(
                        chunk_id=sc.chunk_id,
                        file_path=sc.file_path,
                        start_line=sc.start_line,
                        end_line=sc.end_line,
                        language=sc.language,
                        symbols=sc.symbols,
                        score=1.0,
                        raw_code=sc.raw_code,
                        search_type="graph_seed",
                        scope=sc.scope,
                        signatures=sc.signatures,
                        path_tier="confirmed",
                        path_reason=f"graph_seed:{sym_target}",
                    )
                )
            for sym_edge, neigh_chunk in outgoing + incoming:
                if filter_fn is not None and not filter_fn(neigh_chunk):
                    continue
                graph_results.append(
                    SearchResult(
                        chunk_id=neigh_chunk.chunk_id,
                        file_path=neigh_chunk.file_path,
                        start_line=neigh_chunk.start_line,
                        end_line=neigh_chunk.end_line,
                        language=neigh_chunk.language,
                        symbols=neigh_chunk.symbols,
                        score=0.85,
                        raw_code=neigh_chunk.raw_code,
                        search_type=f"graph_hop:{sym_edge}",
                        scope=neigh_chunk.scope,
                        signatures=neigh_chunk.signatures,
                        path_tier="confirmed",
                        path_reason=f"{sym_target} -> {sym_edge}",
                    )
                )
            return graph_results[: max(top_k, 6)]

        # 3. Standard or Paginated (@page:N) Search
        fetch_k = top_k * page_num
        all_matches = self._searcher.search(
            query=clean_query,
            top_k=fetch_k,
            mode=mode,
            file_pattern=file_pattern,
        )
        if page_num > 1:
            start_idx = (page_num - 1) * top_k
            return all_matches[start_idx : start_idx + top_k]
        return all_matches

    def search_batch(
        self,
        queries: List[str],
        codebase_dir: Optional[str | Path] = None,
        top_k: int = 4,
        mode: str = "hybrid",
        file_pattern: Optional[str] = None,
        auto_sync: bool = True,
    ) -> Dict[str, List[SearchResult]]:
        """Executes multiple search queries in a single call with a single shared sync check."""
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return {}

        combined_focus = " ".join(clean_queries)
        self._ensure_ready_and_synced(
            codebase_dir,
            auto_sync=auto_sync,
            focus_query=combined_focus,
            file_pattern=file_pattern,
        )

        if not self._searcher or len(self._vector_store) == 0:
            return {q: [] for q in clean_queries}

        return {
            q: self.search(query=q, codebase_dir=codebase_dir, top_k=top_k, mode=mode, file_pattern=file_pattern, auto_sync=False)
            for q in clean_queries
        }

    def _build_next_hop_graph_footer(
        self,
        results: List[SearchResult],
        overflow_results: List[SearchResult],
        query: str,
        remaining_budget: int,
    ) -> str:
        """
        Builds a compact in-memory Graph-Guided Navigation Footer with:
        1. Direct `chunk:<id>` pointers for any overflow matches that were compacted to stay under <5500 chars.
        2. 1-Hop Call-Graph Outgoing Callees (`Calls ->`) and Incoming Callers (`Called By <-`) ranked by centrality.
        """
        if remaining_budget < 120:
            return ""

        footer_lines: List[str] = []

        # 1. Overflow result pointers (so the agent can jump directly via query="chunk:<id>" or "@page:2")
        if overflow_results:
            clean_q, page_num = self._parse_page_directive(query)
            next_page_cmd = f"{clean_q} @page:{page_num + 1}".strip()
            footer_lines.append(
                f"\n#### 📌 Overflow Matches (Inline Budget Reached — Run `query=\"chunk:<id>\"` or `query=\"{next_page_cmd}\"`)"
            )
            for ov in overflow_results[:5]:
                sig_hint = f" `{ov.signatures[0]}`" if ov.signatures else (f" `{ov.scope}`" if ov.scope else "")
                footer_lines.append(
                    f"- `chunk:{ov.chunk_id}` → `{ov.file_path}` (L{ov.start_line}-L{ov.end_line}){sig_hint} [Score: {ov.score:.4f}]"
                )

        # 2. 1-Hop Call-Graph Neighbors from VectorStore inverted indices
        seed_chunks: List[CodeChunk] = []
        shown_ids: Set[str] = {r.chunk_id for r in results}
        for r in results[:3]:
            c = self._vector_store.get_chunk_by_id(r.chunk_id)
            if c is not None:
                seed_chunks.append(c)

        if seed_chunks and len(self._vector_store) > 0:
            clean_q, _ = self._parse_page_directive(query)
            intent_tokens = self._vector_store._tokenize_intent(clean_q) if clean_q else None
            outgoing, incoming = self._vector_store.get_graph_neighbors(
                seed_chunks,
                exclude_ids=shown_ids,
                max_neighbors=4,
                intent_tokens=intent_tokens,
            )
            if outgoing or incoming:
                footer_lines.append("\n#### 🧭 Next Graph Hops (1-Hop Call-Graph Pointers)")
                for callee_sym, target_chunk in outgoing[:3]:
                    footer_lines.append(
                        f"- **Calls** `{callee_sym}` → `chunk:{target_chunk.chunk_id}` (`{target_chunk.file_path}` L{target_chunk.start_line}-L{target_chunk.end_line})"
                    )
                for defined_sym, caller_chunk in incoming[:3]:
                    footer_lines.append(
                        f"- **Called By** `{caller_chunk.scope or caller_chunk.file_path}` (uses `{defined_sym}`) → `chunk:{caller_chunk.chunk_id}` (`{caller_chunk.file_path}` L{caller_chunk.start_line}-L{caller_chunk.end_line})"
                    )

        if not footer_lines:
            return ""

        joined = "\n".join(footer_lines)
        if len(joined) > remaining_budget:
            return joined[: remaining_budget - 4] + "..."
        return joined

    def format_search_results(
        self,
        results: List[SearchResult],
        query: str = "",
        file_pattern: Optional[str] = None,
        compact: bool = False,
        max_tokens: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> str:
        """
        Formats search results under a Strict Inline Character Budget (< 5500 chars) so output never
        spills to an external output.txt file, providing direct in-memory `chunk:<id>` and 1-hop graph pointers.
        """
        filter_note = f" (filter: `{file_pattern}`)" if file_pattern else ""
        if not results:
            return f"No matching code snippets found for query: `{query}`{filter_note}."

        hard_max_chars = max_chars or (
            max_tokens * 4 if (max_tokens and max_tokens > 0) else getattr(self.config, "max_inline_chars", 5200)
        )
        hard_max_chars = min(hard_max_chars, 5400)  # Strictly < 5500 chars to guarantee inline delivery
        footer_reserve = 850

        from .branch_inspector import BranchInspector

        base_str = str(self._active_codebase) if self._active_codebase else ""
        lines: List[str] = [
            f"### Code Search Results ({len(results)} matches for `{query}`{filter_note})\n"
        ]
        used_chars = len(lines[0])
        overflow_results: List[SearchResult] = []
        shown_full_results: List[SearchResult] = []

        for i, res in enumerate(results, 1):
            # Attach compact 1-2 line [RISKS: ...] banner to the top 3 ranked chunks for Turn-1 edge-case awareness
            risk_banner = ""
            if i <= 3 and len(self._vector_store) > 0:
                c_obj = self._vector_store.get_chunk_by_id(res.chunk_id)
                if c_obj is not None:
                    banner_str = BranchInspector.summarize_chunk_risks(c_obj, self._vector_store)
                    if banner_str:
                        risk_banner = f"{banner_str}\n"

            if compact:
                block = f"#### {i}. {res.format_markdown(base_str, compact=True)}{risk_banner}"
                if used_chars + len(block) <= hard_max_chars - 250:
                    lines.append(block)
                    used_chars += len(block)
                    shown_full_results.append(res)
                else:
                    overflow_results.append(res)
                continue

            full_block = f"#### {i}. {res.format_markdown(base_str, compact=False)}{risk_banner}"
            # Always show at least the #1 result; truncate its code body only if #1 alone exceeds the budget
            if i == 1 and used_chars + len(full_block) > hard_max_chars - footer_reserve:
                avail = max(800, hard_max_chars - footer_reserve - used_chars - 120)
                trimmed_block = full_block[:avail] + f"\n... [truncated to fit inline budget; use `chunk:{res.chunk_id}`]\n```\n{risk_banner}"
                lines.append(trimmed_block)
                used_chars += len(trimmed_block)
                shown_full_results.append(res)
            elif used_chars + len(full_block) <= hard_max_chars - footer_reserve:
                lines.append(full_block)
                used_chars += len(full_block)
                shown_full_results.append(res)
            else:
                overflow_results.append(res)

        remaining = hard_max_chars - used_chars
        footer = self._build_next_hop_graph_footer(
            results=shown_full_results or results[:1],
            overflow_results=overflow_results,
            query=query,
            remaining_budget=remaining,
        )
        if footer:
            lines.append(footer)

        final_out = "\n".join(lines)
        if len(final_out) > 5450:
            final_out = final_out[:5440] + "\n..."
        return final_out

    def _compute_file_pagerank(self, rel_files: List[str]) -> Dict[str, float]:
        """
        Computes Graph-RAG PageRank centrality across files using symbol definitions and outgoing calls/imports.
        Files that define core abstractions referenced by many other files receive higher centrality scores.
        """
        if len(rel_files) <= 1 or len(self._vector_store) == 0:
            return {f: 1.0 for f in rel_files}

        sym_to_files: Dict[str, Set[str]] = {}
        file_calls: Dict[str, Set[str]] = {f: set() for f in rel_files}

        for chunk in self._vector_store.chunks:
            fp = chunk.file_path
            if fp not in file_calls:
                continue
            for sym in chunk.symbols:
                if len(sym) >= 3:
                    sym_to_files.setdefault(sym, set()).add(fp)
            for callee in getattr(chunk, "calls", []):
                file_calls[fp].add(callee)
            for imp in getattr(chunk, "imports", []):
                file_calls[fp].add(imp.split(".")[-1])

        try:
            import networkx as nx
            graph = nx.DiGraph()
            for f in rel_files:
                graph.add_node(f)
            for src_file, refs in file_calls.items():
                for ref in refs:
                    for dst_file in sym_to_files.get(ref, ()):
                        if dst_file != src_file:
                            if graph.has_edge(src_file, dst_file):
                                graph[src_file][dst_file]["weight"] += 1.0
                            else:
                                graph.add_edge(src_file, dst_file, weight=1.0)
            if graph.number_of_edges() == 0:
                return {f: 1.0 for f in rel_files}
            return nx.pagerank(graph, alpha=0.85)
        except Exception:
            in_deg: Dict[str, float] = {f: 1.0 for f in rel_files}
            for src_file, refs in file_calls.items():
                for ref in refs:
                    for dst_file in sym_to_files.get(ref, ()):
                        if dst_file != src_file:
                            in_deg[dst_file] = in_deg.get(dst_file, 1.0) + 1.0
            return in_deg

    def get_repo_map(
        self,
        codebase_dir: Optional[str | Path] = None,
        file_pattern: Optional[str] = None,
        max_files: int = 100,
        max_chars: Optional[int] = None,
    ) -> str:
        """
        Generates a Graph-RAG PageRank Structural Repository Map under the Strict Inline Character Budget (< 5500 chars),
        with '@page:N' cursor pagination and next-hop file pointers for overflow files.
        """
        clean_pattern, page_num = self._parse_page_directive(file_pattern)
        path = Path(codebase_dir).resolve() if codebase_dir else (self._active_codebase or Path.cwd().resolve())
        if self._active_codebase != path and len(self._vector_store) == 0:
            self.load_index(path)

        tracker = ProgressiveTracker(path, self.config)
        all_files = sorted(
            tracker.scan_codebase_files(),
            key=lambda p: p.relative_to(path).as_posix().lower(),
        )

        matched_files: List[Path] = []
        for fpath in all_files:
            rel_str = fpath.relative_to(path).as_posix()
            if HybridSearcher.matches_file_pattern(rel_str, clean_pattern or None):
                matched_files.append(fpath)

        if not matched_files:
            return f"No files matched in `{path}`" + (f" for pattern `{clean_pattern}`." if clean_pattern else ".")

        pr_scores: Dict[str, float] = {}
        if getattr(self.config, "enable_pagerank_repo_map", True) and len(self._vector_store) > 0:
            rel_list = [f.relative_to(path).as_posix() for f in matched_files]
            pr_scores = self._compute_file_pagerank(rel_list)
            matched_files.sort(
                key=lambda p: (-pr_scores.get(p.relative_to(path).as_posix(), 0.0), p.relative_to(path).as_posix().lower())
            )

        hard_max_chars = min(max_chars or getattr(self.config, "max_inline_chars", 5200), 5400)
        base_url = str(path).replace("\\", "/").rstrip("/")
        header_filter = f" (filter: `{clean_pattern}`)" if clean_pattern else ""
        page_note = f" [Page {page_num}]" if page_num > 1 else ""
        out_lines: List[str] = [
            f"### Repository Structural Map for `{path.name}` ({len(matched_files)} files{header_filter}{page_note})\n"
        ]
        used_chars = len(out_lines[0])

        shown_files = matched_files[:max_files]
        # Build per-file blocks first, then paginate by page_num within hard_max_chars
        file_blocks: List[Tuple[str, str]] = []
        for fpath in shown_files:
            rel_str = fpath.relative_to(path).as_posix()
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                    line_count = sum(1 for _ in f)
            except Exception:
                line_count = 0

            file_link = f"[{rel_str}](file:///{base_url}/{rel_str})"
            outlines = self.chunker.extract_file_outline(fpath, rel_str)

            f_lines = [f"- **{file_link}** ({line_count} lines)"]
            for item in outlines:
                indent = "    - " if item.parent else "  - "
                loc_link = f"[L{item.start_line}-L{item.end_line}](file:///{base_url}/{rel_str}#L{item.start_line}-L{item.end_line})"
                doc_suffix = f" — *{item.docstring[:65]}*" if item.docstring else ""
                f_lines.append(f"{indent}{loc_link} `{item.signature}`{doc_suffix}")
            file_blocks.append((rel_str, "\n".join(f_lines)))

        # Group file_blocks into pages that each fit inside (hard_max_chars - 550)
        page_budget = hard_max_chars - 550
        pages: List[List[Tuple[str, str]]] = [[]]
        curr_page_chars = 0
        for rel_str, block_str in file_blocks:
            b_len = len(block_str) + 1
            if pages[-1] and (curr_page_chars + b_len > page_budget):
                pages.append([(rel_str, block_str)])
                curr_page_chars = b_len
            else:
                pages[-1].append((rel_str, block_str))
                curr_page_chars += b_len

        active_page_idx = min(page_num - 1, len(pages) - 1)
        active_blocks = pages[active_page_idx]
        shown_rel_set = {r for r, _ in active_blocks}

        for _, block_str in active_blocks:
            out_lines.append(block_str)
            used_chars += len(block_str) + 1

        remaining_files = [r for r, _ in file_blocks if r not in shown_rel_set]
        if remaining_files or len(matched_files) > max_files:
            next_p = active_page_idx + 2
            next_pat = f"{clean_pattern} @page:{next_p}".strip() if clean_pattern else f"@page:{next_p}"
            preview_names = ", ".join(f"`{r}`" for r in remaining_files[:6])
            more_count = len(remaining_files) + max(0, len(matched_files) - max_files)
            out_lines.append(
                f"\n#### 🧭 Next Repo Map Hops ({more_count} more files — Run `file_pattern=\"{next_pat}\"` or filter by file)\n"
                f"- Next files by PageRank: {preview_names}"
            )

        final_map = "\n".join(out_lines)
        if len(final_map) > 5450:
            final_map = final_map[:5440] + "\n..."
        return final_map

    def lookup_symbol(
        self,
        symbol_name: str,
        codebase_dir: Optional[str | Path] = None,
        include_usages: bool = True,
        max_usages: int = 25,
        max_chars: Optional[int] = None,
    ) -> str:
        """
        Locates exact AST/structural definition(s) of a function, class, or method by name in O(1) via
        inverted symbol index, traces call sites, and includes 1-Hop Call-Graph Pointers under < 5500 chars.
        """
        import re as _re

        target_sym = symbol_name.strip()
        if not target_sym:
            return "Error: `symbol_name` cannot be empty."

        self._ensure_ready_and_synced(codebase_dir, auto_sync=True, focus_query=target_sym)
        path = self._active_codebase or Path.cwd().resolve()
        base_str = str(path)
        base_url = base_str.replace("\\", "/").rstrip("/")
        hard_max_chars = min(max_chars or getattr(self.config, "max_inline_chars", 5200), 5400)

        short_sym = target_sym.split(".")[-1]

        # 1. O(1) Inverted Symbol Index lookup for exact or case-insensitive definition chunks
        exact_matched_chunks, ci_matched_chunks = self._vector_store.lookup_symbol_chunks(target_sym)

        exact_chunks: List[SearchResult] = [
            SearchResult(
                chunk_id=chunk.chunk_id,
                file_path=chunk.file_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                language=chunk.language,
                symbols=chunk.symbols,
                score=1.0,
                raw_code=chunk.raw_code,
                search_type="symbol_definition",
                scope=chunk.scope,
                signatures=chunk.signatures,
            )
            for chunk in exact_matched_chunks
        ]
        ci_chunks: List[SearchResult] = [
            SearchResult(
                chunk_id=chunk.chunk_id,
                file_path=chunk.file_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                language=chunk.language,
                symbols=chunk.symbols,
                score=0.9,
                raw_code=chunk.raw_code,
                search_type="symbol_definition",
                scope=chunk.scope,
                signatures=chunk.signatures,
            )
            for chunk in ci_matched_chunks
        ]

        matched_defs = exact_chunks if exact_chunks else ci_chunks

        # On-demand AST fallback if a large monorepo has unindexed files containing the definition
        if not matched_defs:
            tracker = self._tracker or ProgressiveTracker(path, self.config)
            def_pat = _re.compile(rf"\b(?:def|class|function|interface|struct|type|fn|func)\s+{_re.escape(short_sym)}\b")
            for fpath in tracker.scan_codebase_files():
                rel_str = fpath.relative_to(path).as_posix()
                if rel_str in self._file_states:
                    continue
                try:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                if def_pat.search(text):
                    for chunk in self.chunker.chunk_file(fpath, rel_str):
                        if target_sym in chunk.symbols or short_sym in chunk.symbols:
                            matched_defs.append(
                                SearchResult(
                                    chunk_id=chunk.chunk_id,
                                    file_path=chunk.file_path,
                                    start_line=chunk.start_line,
                                    end_line=chunk.end_line,
                                    language=chunk.language,
                                    symbols=chunk.symbols,
                                    score=1.0,
                                    raw_code=chunk.raw_code,
                                    search_type="symbol_definition",
                                    scope=chunk.scope,
                                    signatures=chunk.signatures,
                                )
                            )

        matched_defs = HybridSearcher._deduplicate_and_merge_results(matched_defs, top_k=10)

        out: List[str] = [f"### Symbol Lookup: `{target_sym}`\n"]
        used_chars = len(out[0])
        def_budget = int(hard_max_chars * 0.65) if include_usages else (hard_max_chars - 500)
        overflow_defs: List[SearchResult] = []

        if matched_defs:
            hdr = f"#### Definitions ({len(matched_defs)} found)\n"
            out.append(hdr)
            used_chars += len(hdr)
            for i, res in enumerate(matched_defs, 1):
                block = f"##### {i}. {res.format_markdown(base_str)}"
                if i == 1 and used_chars + len(block) > def_budget:
                    avail = max(700, def_budget - used_chars - 100)
                    trimmed = block[:avail] + f"\n... [use `query=\"chunk:{res.chunk_id}\"`]\n```\n"
                    out.append(trimmed)
                    used_chars += len(trimmed)
                elif used_chars + len(block) <= def_budget:
                    out.append(block)
                    used_chars += len(block)
                else:
                    overflow_defs.append(res)
            if overflow_defs:
                out.append("##### 📌 Additional Definition Pointers (In-Memory)")
                for ov in overflow_defs[:5]:
                    out.append(f"- `chunk:{ov.chunk_id}` → `{ov.file_path}` (L{ov.start_line}-L{ov.end_line}) `{ov.scope}`")
        else:
            out.append(f"No direct function/class definition found for `{target_sym}` in indexed symbols.\n")

        # 2. Trace usages / references across codebase (fast in-memory chunk scan)
        if include_usages and len(short_sym) >= 2:
            usage_regex = _re.compile(rf"\b{_re.escape(short_sym)}\b")
            usages: List[str] = []
            seen_file_lines: Set[Tuple[str, int]] = set()

            sorted_chunks = sorted(self._vector_store.chunks, key=lambda c: (c.file_path.lower(), c.start_line))
            for chunk in sorted_chunks:
                if short_sym not in chunk.raw_code:
                    continue
                for offset, line_text in enumerate(chunk.raw_code.splitlines()):
                    line_num = chunk.start_line + offset
                    if (chunk.file_path, line_num) in seen_file_lines:
                        continue
                    stripped = line_text.strip()
                    if stripped.startswith(("#", "//", "/*", "*")):
                        continue
                    if usage_regex.search(line_text):
                        if stripped.startswith((
                            f"def {short_sym}",
                            f"async def {short_sym}",
                            f"class {short_sym}",
                            f"function {short_sym}",
                            f"interface {short_sym}",
                            f"struct {short_sym}",
                        )):
                            continue
                        seen_file_lines.add((chunk.file_path, line_num))
                        link = f"[{chunk.file_path}:{line_num}](file:///{base_url}/{chunk.file_path}#L{line_num})"
                        snippet = stripped[:110] + ("..." if len(stripped) > 110 else "")
                        usages.append(f"- {link} (`chunk:{chunk.chunk_id}`): `{snippet}`")
                        if len(usages) >= max_usages:
                            break
                if len(usages) >= max_usages:
                    break

            out.append(f"#### References & Call Sites ({len(usages)} shown)\n")
            if usages:
                for u_line in usages:
                    if sum(len(x) for x in out) + len(u_line) > hard_max_chars - 450:
                        out.append(f"- *...more call sites omitted to fit inline budget (use `query=\"graph:{short_sym}\"`).*")
                        break
                    out.append(u_line)
            else:
                out.append(f"- No external call sites found for `{short_sym}`.")

        # 3. 1-Hop Call-Graph Outgoing Callees from the definition chunk(s)
        seed_chunks = (exact_matched_chunks or ci_matched_chunks)[:2]
        if seed_chunks:
            outgoing, _ = self._vector_store.get_graph_neighbors(seed_chunks, max_neighbors=4)
            if outgoing and sum(len(x) for x in out) < hard_max_chars - 300:
                out.append("\n#### 🧭 Next Graph Hops (1-Hop Outgoing Callees)")
                for callee_sym, target_chunk in outgoing[:4]:
                    out.append(
                        f"- **Calls** `{callee_sym}` → `chunk:{target_chunk.chunk_id}` (`{target_chunk.file_path}` L{target_chunk.start_line}-L{target_chunk.end_line})"
                    )

        final_sym = "\n".join(out)
        if len(final_sym) > 5450:
            final_sym = final_sym[:5440] + "\n..."
        return final_sym

    def inspect_branches(
        self,
        symbol_name: str,
        file_path: Optional[str] = None,
        codebase_dir: Optional[str | Path] = None,
    ) -> str:
        """
        Deterministically inspects a function, method, or class AST + in-memory RAM Call-Graph (~2ms).
        Always reads fresh bytes from disk if `file_path` exists and syncs modified chunks into RAM first.
        Returns N+1 loop queries (direct & cross-file transitive), missing else paths, swallowed exceptions,
        unprotected I/O, upstream caller contract risks, and Next-Hop RAM Tree Pointers (< 5500 chars inline).
        """
        from .branch_inspector import BranchInspector

        target_sym = symbol_name.strip()
        if not target_sym:
            return "Error: `symbol_name` cannot be empty."

        # Force immediate sync check (bypassing cooldown) so post-edit files on disk are reflected in RAM graph
        self._last_sync_time = 0.0
        self._ensure_ready_and_synced(codebase_dir, auto_sync=True, focus_query=target_sym, file_pattern=file_path)
        root_path = self._active_codebase or Path.cwd().resolve()

        resolved_rel_path = ""
        source_text = ""
        line_offset = 0
        lang = "python"

        if file_path and file_path.strip():
            fp_candidate = Path(file_path.strip())
            full_fp = fp_candidate if fp_candidate.is_absolute() else (root_path / fp_candidate)
            if full_fp.exists() and full_fp.is_file():
                try:
                    resolved_rel_path = full_fp.resolve().relative_to(root_path).as_posix()
                except ValueError:
                    resolved_rel_path = full_fp.name
                source_text = full_fp.read_text(encoding="utf-8", errors="replace")
                lang = self.chunker.LANG_MAP.get(full_fp.suffix.lower(), "python")

        if not source_text:
            exact_chunks, ci_chunks = self._vector_store.lookup_symbol_chunks(target_sym)
            matched = exact_chunks or ci_chunks
            if matched:
                best_chunk = matched[0]
                resolved_rel_path = best_chunk.file_path
                lang = best_chunk.language
                full_fp = root_path / best_chunk.file_path
                if full_fp.exists() and full_fp.is_file():
                    source_text = full_fp.read_text(encoding="utf-8", errors="replace")
                    line_offset = 0
                else:
                    source_text = best_chunk.raw_code
                    line_offset = max(0, best_chunk.start_line - 1)

        if not source_text:
            return f"[INSPECT: Symbol `{target_sym}` not found in indexed codebase or `{file_path or ''}`]"

        inspection = BranchInspector.inspect(
            source_text=source_text,
            symbol_name=target_sym,
            file_path=resolved_rel_path or (file_path or ""),
            language=lang,
            vector_store=self._vector_store,
            line_offset=line_offset,
        )
        report = inspection.format_report()
        if len(report) > 5450:
            report = report[:5440] + "\n..."
        return report

    def get_status(self, codebase_dir: str | Path) -> dict:
        """Returns the health, file count, and sync state of the codebase index."""
        path = Path(codebase_dir).resolve()
        if self._active_codebase != path:
            self.load_index(path)

        storage_dir = self._resolve_storage_dir(path)
        meta = self._load_metadata()

        tracker = ProgressiveTracker(path, self.config)
        current_files = tracker.scan_codebase_files()
        report, _ = tracker.detect_changes(meta, current_files)

        return {
            "codebase_path": str(path),
            "storage_path": str(storage_dir),
            "total_files": len(current_files),
            "indexed_files": len(meta),
            "total_chunks": len(self._vector_store),
            "pending_added": len(report.added),
            "pending_modified": len(report.modified),
            "pending_deleted": len(report.deleted),
            "is_in_sync": not report.has_changes,
            "hardware_device": self.embedding_provider.active_device,
        }

