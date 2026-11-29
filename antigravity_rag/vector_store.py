import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

from .chunker import CodeChunk


class VectorStore:
    """
    In-Memory AST Chunk & Call-Graph Store (Zero-Vector Architecture).
    Maintains O(1) inverted indices for symbols, files, and cross-file call edges in RAM.
    """

    def __init__(self, embedding_dim: int = 0):
        self.embedding_dim = embedding_dim
        self.chunks: List[CodeChunk] = []
        self._id_to_index: Dict[str, int] = {}
        self.symbol_to_indices: Dict[str, List[int]] = {}
        self.symbol_lower_to_indices: Dict[str, List[int]] = {}
        self.file_to_indices: Dict[str, List[int]] = {}
        self.call_to_indices: Dict[str, List[int]] = {}

    def __len__(self) -> int:
        return len(self.chunks)

    def _rebuild_index_map(self):
        self._id_to_index = {}
        self.symbol_to_indices = {}
        self.symbol_lower_to_indices = {}
        self.file_to_indices = {}
        self.call_to_indices = {}

        for i, chunk in enumerate(self.chunks):
            self._id_to_index[chunk.chunk_id] = i
            self.file_to_indices.setdefault(chunk.file_path, []).append(i)
            for sym in chunk.symbols:
                self.symbol_to_indices.setdefault(sym, []).append(i)
                self.symbol_lower_to_indices.setdefault(sym.lower(), []).append(i)
            for callee in getattr(chunk, "calls", []):
                self.call_to_indices.setdefault(callee, []).append(i)

    def get_chunk_by_id(self, chunk_id: str) -> Optional[CodeChunk]:
        """O(1) direct retrieval of a CodeChunk by its chunk_id (e.g. 'src/auth.py:2')."""
        norm_id = chunk_id.strip().replace("\\", "/")
        idx = self._id_to_index.get(norm_id)
        if idx is not None and 0 <= idx < len(self.chunks):
            return self.chunks[idx]
        if "+" in norm_id:
            base_id = norm_id.split("+")[0]
            b_idx = self._id_to_index.get(base_id)
            if b_idx is not None and 0 <= b_idx < len(self.chunks):
                return self.chunks[b_idx]
        return None

    def get_graph_neighbors(
        self,
        seed_chunks: List[CodeChunk],
        exclude_ids: Optional[Set[str]] = None,
        max_neighbors: int = 5,
    ) -> Tuple[List[Tuple[str, CodeChunk]], List[Tuple[str, CodeChunk]]]:
        """
        Computes 1-hop Call-Graph neighbors in O(1) from the in-memory inverted symbol and call maps:
        - outgoing_callees: [(called_symbol, target_definition_chunk), ...]
        - incoming_callers: [(defined_symbol, caller_chunk), ...]
        """
        excluded = set(exclude_ids or ())
        for sc in seed_chunks:
            excluded.add(sc.chunk_id)

        outgoing: List[Tuple[str, CodeChunk]] = []
        seen_out_ids: Set[str] = set()
        for sc in seed_chunks:
            for callee in getattr(sc, "calls", []):
                for target_idx in self.symbol_to_indices.get(callee, []):
                    target_chunk = self.chunks[target_idx]
                    if target_chunk.chunk_id not in excluded and target_chunk.chunk_id not in seen_out_ids:
                        seen_out_ids.add(target_chunk.chunk_id)
                        outgoing.append((callee, target_chunk))
                        if len(outgoing) >= max_neighbors:
                            break
                if len(outgoing) >= max_neighbors:
                    break

        incoming: List[Tuple[str, CodeChunk]] = []
        seen_in_ids: Set[str] = set()
        for sc in seed_chunks:
            for sym in sc.symbols:
                short_sym = sym.split(".")[-1]
                for caller_idx in self.call_to_indices.get(short_sym, []):
                    caller_chunk = self.chunks[caller_idx]
                    if caller_chunk.chunk_id not in excluded and caller_chunk.chunk_id not in seen_in_ids:
                        seen_in_ids.add(caller_chunk.chunk_id)
                        incoming.append((short_sym, caller_chunk))
                        if len(incoming) >= max_neighbors:
                            break
                if len(incoming) >= max_neighbors:
                    break

        return outgoing, incoming

    def lookup_symbol_chunks(self, symbol_name: str) -> Tuple[List[CodeChunk], List[CodeChunk]]:
        """O(1) exact and case-insensitive symbol definition chunk lookup via inverted symbol map."""
        short_sym = symbol_name.split(".")[-1]
        exact_idx_set: List[int] = []
        for candidate in (symbol_name, short_sym):
            for idx in self.symbol_to_indices.get(candidate, []):
                if idx not in exact_idx_set:
                    exact_idx_set.append(idx)

        ci_idx_set: List[int] = []
        if not exact_idx_set:
            for candidate in (symbol_name.lower(), short_sym.lower()):
                for idx in self.symbol_lower_to_indices.get(candidate, []):
                    if idx not in ci_idx_set:
                        ci_idx_set.append(idx)

        return [self.chunks[i] for i in exact_idx_set], [self.chunks[i] for i in ci_idx_set]

    def add_chunks(self, new_chunks: List[CodeChunk], new_embeddings: Any = None):
        """Appends new chunks and updates O(1) in-memory graph maps."""
        if not new_chunks:
            return
        if len(self.chunks) == 0:
            self.chunks = list(new_chunks)
        else:
            self.chunks.extend(new_chunks)
        self._rebuild_index_map()

    def remove_chunks_for_files(self, file_paths: Set[str]):
        """Removes all chunks belonging to the given file paths."""
        if not file_paths or len(self.chunks) == 0:
            return
        keep_chunks = [c for c in self.chunks if c.file_path not in file_paths]
        if len(keep_chunks) == len(self.chunks):
            return
        self.chunks = keep_chunks
        self._rebuild_index_map()

    def search_ast_graph(
        self,
        raw_tokens: List[str],
        expanded_tokens: List[str],
        top_k: int = 30,
        filter_fn: Optional[Callable[[CodeChunk], bool]] = None,
    ) -> List[Tuple[CodeChunk, float]]:
        """
        Fast O(1) AST Symbol, Call-Graph, Scope, and File-Path structural candidate retrieval in RAM.
        Complements BM25 by surfacing chunks whose AST symbols, calls, imports, or file paths match query tokens.
        """
        if not self.chunks:
            return []

        scores: Dict[int, float] = {}
        token_set = {t.lower() for t in (raw_tokens + expanded_tokens) if len(t) >= 2}

        # 1. O(1) Exact & Case-Insensitive Symbol Definition hits
        for tok in token_set:
            for idx in self.symbol_lower_to_indices.get(tok, []):
                scores[idx] = scores.get(idx, 0.0) + 3.0

        # 2. Substring symbol, file path, scope, and call-graph hits
        for idx, chunk in enumerate(self.chunks):
            if filter_fn is not None and not filter_fn(chunk):
                scores.pop(idx, None)
                continue
            c_score = scores.get(idx, 0.0)
            fp_low = chunk.file_path.lower()
            scope_low = chunk.scope.lower()
            for tok in token_set:
                if tok in fp_low:
                    c_score += 1.5
                if tok in scope_low:
                    c_score += 1.2
                for sym in chunk.symbols:
                    s_low = sym.lower()
                    if tok != s_low and tok in s_low:
                        c_score += 1.0
            if c_score > 0:
                scores[idx] = c_score

        if not scores:
            return []

        ranked_indices = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.chunks[i], scores[i]) for i in ranked_indices]

    def save(self, storage_dir: Path):
        """Atomically saves chunks.json using orjson and removes any legacy vectors.npy file."""
        storage_dir.mkdir(parents=True, exist_ok=True)
        chunks_file = storage_dir / "chunks.json"
        legacy_vec_file = storage_dir / "vectors.npy"
        if legacy_vec_file.exists():
            try:
                legacy_vec_file.unlink()
            except OSError:
                pass

        chunks_data = [chunk.to_dict() for chunk in self.chunks]
        temp_chunks_file = storage_dir / "chunks.json.tmp"
        if _orjson is not None:
            with open(temp_chunks_file, "wb") as f:
                f.write(_orjson.dumps(chunks_data))
        else:
            with open(temp_chunks_file, "w", encoding="utf-8") as f:
                json.dump(chunks_data, f, ensure_ascii=False)

        if temp_chunks_file.exists():
            temp_chunks_file.replace(chunks_file)

    def load(self, storage_dir: Path) -> bool:
        """Loads chunks.json from disk into RAM and removes any legacy vectors.npy file."""
        chunks_file = storage_dir / "chunks.json"
        legacy_vec_file = storage_dir / "vectors.npy"
        if legacy_vec_file.exists():
            try:
                legacy_vec_file.unlink()
            except OSError:
                pass

        if not chunks_file.exists():
            return False

        try:
            if _orjson is not None:
                with open(chunks_file, "rb") as f:
                    chunks_data = _orjson.loads(f.read())
            else:
                with open(chunks_file, "r", encoding="utf-8") as f:
                    chunks_data = json.load(f)
            self.chunks = [CodeChunk.from_dict(d) for d in chunks_data]
            self._rebuild_index_map()
            return True
        except Exception:
            return False
