import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

from .chunker import CodeChunk


class VectorStore:
    """Manages dense vector embeddings, pre-filtered cosine search, and O(1) inverted symbol indices."""

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.chunks: List[CodeChunk] = []
        self.embeddings: np.ndarray = np.empty((0, embedding_dim), dtype=np.float32)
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
        # Fallback: if merged chunk_id like 'file.py:0+1', return the primary chunk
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

    def add_chunks(self, new_chunks: List[CodeChunk], new_embeddings: np.ndarray):
        """Appends new chunks and their corresponding normalized vectors."""
        if not new_chunks or len(new_embeddings) == 0:
            return

        if len(self.chunks) == 0:
            self.chunks = list(new_chunks)
            self.embeddings = new_embeddings.astype(np.float32)
        else:
            self.chunks.extend(new_chunks)
            self.embeddings = np.vstack([self.embeddings, new_embeddings.astype(np.float32)])

        self._rebuild_index_map()

    def remove_chunks_for_files(self, file_paths: Set[str]):
        """Removes all chunks belonging to the given file paths from both metadata and matrix."""
        if not file_paths or len(self.chunks) == 0:
            return

        keep_indices: List[int] = []
        keep_chunks: List[CodeChunk] = []

        for idx, chunk in enumerate(self.chunks):
            if chunk.file_path not in file_paths:
                keep_indices.append(idx)
                keep_chunks.append(chunk)

        if len(keep_chunks) == len(self.chunks):
            return  # Nothing removed

        self.chunks = keep_chunks
        if keep_indices:
            self.embeddings = self.embeddings[keep_indices]
        else:
            self.embeddings = np.empty((0, self.embedding_dim), dtype=np.float32)

        self._rebuild_index_map()

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filter_fn: Optional[Callable[[CodeChunk], bool]] = None,
    ) -> List[Tuple[CodeChunk, float]]:
        """
        Executes pre-filtered vector dot product (cosine similarity since vectors are unit-normalized)
        and returns the top-k ranked chunks with scores.
        """
        if len(self.chunks) == 0 or len(self.embeddings) == 0:
            return []

        if filter_fn is not None:
            valid_indices = [i for i, c in enumerate(self.chunks) if filter_fn(c)]
            if not valid_indices:
                return []
            valid_arr = np.array(valid_indices, dtype=np.int64)
            sub_embeddings = self.embeddings[valid_arr]
            scores = np.dot(sub_embeddings, query_vector)
            k = min(top_k, len(scores))
            if k == 0:
                return []
            top_local = np.argpartition(-scores, k - 1)[:k]
            sorted_local = top_local[np.argsort(-scores[top_local])]
            return [(self.chunks[int(valid_arr[idx])], float(scores[idx])) for idx in sorted_local]

        # Unfiltered vectorized cosine similarity: shape (N,)
        scores = np.dot(self.embeddings, query_vector)
        k = min(top_k, len(scores))
        if k == 0:
            return []

        top_indices = np.argpartition(-scores, k - 1)[:k]
        sorted_top_indices = top_indices[np.argsort(-scores[top_indices])]

        results: List[Tuple[CodeChunk, float]] = []
        for idx in sorted_top_indices:
            score = float(scores[idx])
            results.append((self.chunks[int(idx)], score))

        return results

    def save(self, storage_dir: Path):
        """Atomically saves chunks and vectors to storage directory using orjson when available."""
        storage_dir.mkdir(parents=True, exist_ok=True)
        vec_file = storage_dir / "vectors.npy"
        chunks_file = storage_dir / "chunks.json"

        np.save(vec_file, self.embeddings)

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
        """Loads chunks and vectors from disk using orjson when available. Returns True if successful."""
        vec_file = storage_dir / "vectors.npy"
        chunks_file = storage_dir / "chunks.json"

        if not vec_file.exists() or not chunks_file.exists():
            return False

        try:
            self.embeddings = np.load(vec_file).astype(np.float32)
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
