import json
import re
from collections import deque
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

    _BRIDGE_ROUTE_RE = re.compile(r"""['"](/[a-zA-Z0-9_\-/:{}]{3,80})['"]""")
    _BRIDGE_EVENT_RE = re.compile(r"""['"]([a-zA-Z][a-zA-Z0-9_]*[.:][a-zA-Z0-9_.:-]{2,60})['"]""")
    _PLAN_SPLIT_RE = re.compile(r"\s*(?:->|=>|→)\s*")
    _TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+")
    _CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

    @classmethod
    def _tokenize_intent(cls, text: str) -> List[str]:
        """Splits identifiers (camelCase, snake_case) and phrases into lowercase intent tokens."""
        if not text:
            return []
        tokens: List[str] = []
        seen: Set[str] = set()
        for raw in cls._TOKEN_SPLIT_RE.findall(text):
            low = raw.lower()
            if len(low) >= 2 and low not in seen:
                seen.add(low)
                tokens.append(low)
            for part in cls._CAMEL_SPLIT_RE.split(raw):
                for sub in part.split("_"):
                    s_low = sub.lower()
                    if len(s_low) >= 2 and s_low not in seen:
                        seen.add(s_low)
                        tokens.append(s_low)
        return tokens

    @staticmethod
    def _score_neighbor_intent(edge_sym: str, chunk: CodeChunk, intent_set: Set[str]) -> float:
        """Scores a 1-hop neighbor against query/plan intent tokens for hub-node noise pruning."""
        if not intent_set:
            return 0.0
        score = 0.0
        edge_low = edge_sym.lower()
        fp_low = chunk.file_path.lower()
        scope_low = chunk.scope.lower()
        code_low = chunk.raw_code[:600].lower()
        syms_low = [s.lower() for s in chunk.symbols]
        for tok in intent_set:
            if tok == edge_low or tok in edge_low:
                score += 4.0
            if any(tok == s or tok in s for s in syms_low):
                score += 3.0
            if tok in scope_low:
                score += 2.0
            if tok in fp_low:
                score += 1.5
            if tok in code_low:
                score += 0.75
        return score

    def get_graph_neighbors(
        self,
        seed_chunks: List[CodeChunk],
        exclude_ids: Optional[Set[str]] = None,
        max_neighbors: int = 5,
        intent_tokens: Optional[List[str]] = None,
        direction: str = "both",
    ) -> Tuple[List[Tuple[str, CodeChunk]], List[Tuple[str, CodeChunk]]]:
        """
        Computes 1-hop Call-Graph neighbors in O(1) from the in-memory inverted symbol and call maps:
        - outgoing_callees: [(called_symbol, target_definition_chunk), ...]
        - incoming_callers: [(defined_symbol, caller_chunk), ...]
        Supports optional intent-pruned ranking (`intent_tokens`) to prevent hub-node noise flooding,
        and `direction` filtering ('both', 'calls', 'callers').
        """
        if not seed_chunks or max_neighbors <= 0:
            return [], []

        dir_norm = (direction or "both").strip().lower()
        if dir_norm not in ("both", "calls", "callers"):
            dir_norm = "both"

        excluded = set(exclude_ids or ())
        for sc in seed_chunks:
            excluded.add(sc.chunk_id)

        intent_set: Set[str] = set()
        if intent_tokens:
            for t in intent_tokens:
                for sub in self._tokenize_intent(t):
                    intent_set.add(sub)

        # When intent filtering is active, collect a wider candidate pool then rank by intent relevance
        scan_cap = max(max_neighbors * 6, 30) if intent_set else max_neighbors

        outgoing: List[Tuple[str, CodeChunk]] = []
        seen_out_ids: Set[str] = set()
        if dir_norm in ("both", "calls"):
            for sc in seed_chunks:
                for callee in getattr(sc, "calls", []):
                    for target_idx in self.symbol_to_indices.get(callee, []):
                        target_chunk = self.chunks[target_idx]
                        if target_chunk.chunk_id not in excluded and target_chunk.chunk_id not in seen_out_ids:
                            seen_out_ids.add(target_chunk.chunk_id)
                            outgoing.append((callee, target_chunk))
                            if len(outgoing) >= scan_cap:
                                break
                    if len(outgoing) >= scan_cap:
                        break
                if len(outgoing) >= scan_cap:
                    break

        incoming: List[Tuple[str, CodeChunk]] = []
        seen_in_ids: Set[str] = set()
        if dir_norm in ("both", "callers"):
            for sc in seed_chunks:
                for sym in sc.symbols:
                    short_sym = sym.split(".")[-1]
                    for caller_idx in self.call_to_indices.get(short_sym, []):
                        caller_chunk = self.chunks[caller_idx]
                        if caller_chunk.chunk_id not in excluded and caller_chunk.chunk_id not in seen_in_ids:
                            seen_in_ids.add(caller_chunk.chunk_id)
                            incoming.append((short_sym, caller_chunk))
                            if len(incoming) >= scan_cap:
                                break
                    if len(incoming) >= scan_cap:
                        break
                if len(incoming) >= scan_cap:
                    break

        if intent_set:
            outgoing.sort(
                key=lambda item: self._score_neighbor_intent(item[0], item[1], intent_set),
                reverse=True,
            )
            incoming.sort(
                key=lambda item: self._score_neighbor_intent(item[0], item[1], intent_set),
                reverse=True,
            )

        return outgoing[:max_neighbors], incoming[:max_neighbors]

    def _one_hop_adjacent_indices(self, idx: int, max_edges: int = 24) -> List[Tuple[str, int]]:
        """Returns bounded 1-hop (edge_label, neighbor_idx) pairs (calls + callers) for a chunk index."""
        if idx < 0 or idx >= len(self.chunks):
            return []
        chunk = self.chunks[idx]
        neighbors: List[Tuple[str, int]] = []
        seen: Set[int] = {idx}

        for callee in getattr(chunk, "calls", []):
            for t_idx in self.symbol_to_indices.get(callee, []):
                if t_idx not in seen:
                    seen.add(t_idx)
                    neighbors.append((callee, t_idx))
                    if len(neighbors) >= max_edges:
                        return neighbors

        for sym in chunk.symbols:
            short_sym = sym.split(".")[-1]
            for c_idx in self.call_to_indices.get(short_sym, []):
                if c_idx not in seen:
                    seen.add(c_idx)
                    neighbors.append((short_sym, c_idx))
                    if len(neighbors) >= max_edges:
                        return neighbors

        return neighbors

    def find_confirmed_call_paths(
        self,
        seed_chunks: List[CodeChunk],
        max_hops: int = 2,
        max_bridges: int = 2,
    ) -> Tuple[Dict[str, str], List[Tuple[str, CodeChunk]]]:
        """
        Verifies which candidate seed chunks lie on a real 1-hop or 2-hop AST call-graph path
        connecting two distinct candidates (inspired by SPARQL-Planned Single-Hop Path Confirmation).
        Returns:
        - confirmed_reasons: {chunk_id: "symA -> symB"} for confirmed seed chunks
        - bridge_chunks: [(path_reason, intermediate_bridge_chunk), ...] for newly discovered middle hops
        """
        if not seed_chunks or len(seed_chunks) < 2 or max_hops <= 0 or not self.chunks:
            return {}, []

        seed_idx_map: Dict[int, CodeChunk] = {}
        for sc in seed_chunks:
            idx = self._id_to_index.get(sc.chunk_id)
            if idx is not None and idx not in seed_idx_map:
                seed_idx_map[idx] = sc

        if len(seed_idx_map) < 2:
            return {}, []

        seed_indices = set(seed_idx_map.keys())
        confirmed_reasons: Dict[str, str] = {}
        bridge_map: Dict[int, str] = {}
        bounded_hops = min(max_hops, 2)

        for start_idx in seed_idx_map:
            start_chunk = self.chunks[start_idx]
            start_label = start_chunk.symbols[0] if start_chunk.symbols else start_chunk.file_path
            # Queue entries: (current_idx, depth, edge_labels, intermediate_indices)
            queue: deque[Tuple[int, int, List[str], List[int]]] = deque([(start_idx, 0, [], [])])
            visited: Set[int] = {start_idx}

            while queue:
                curr_idx, depth, edges, intermediates = queue.popleft()
                if depth >= bounded_hops:
                    continue
                for edge_sym, nxt_idx in self._one_hop_adjacent_indices(curr_idx):
                    if nxt_idx in seed_indices and nxt_idx != start_idx:
                        target_chunk = self.chunks[nxt_idx]
                        target_label = target_chunk.symbols[0] if target_chunk.symbols else target_chunk.file_path
                        chain = " -> ".join([start_label] + edges + [edge_sym, target_label])
                        confirmed_reasons.setdefault(start_chunk.chunk_id, chain)
                        confirmed_reasons.setdefault(target_chunk.chunk_id, chain)
                        for b_idx in intermediates:
                            if b_idx not in seed_indices and b_idx not in bridge_map:
                                bridge_map[b_idx] = chain
                    elif depth + 1 < bounded_hops and nxt_idx not in visited:
                        visited.add(nxt_idx)
                        queue.append((nxt_idx, depth + 1, edges + [edge_sym], intermediates + [nxt_idx]))

        bridge_chunks: List[Tuple[str, CodeChunk]] = []
        for b_idx, reason in list(bridge_map.items())[: max(0, max_bridges)]:
            bridge_chunks.append((reason, self.chunks[b_idx]))

        return confirmed_reasons, bridge_chunks

    def extract_bridge_tokens(self, seed_chunks: List[CodeChunk], max_tokens: int = 4) -> List[str]:
        """
        Extracts high-signal cross-boundary bridge identifiers (API routes like '/api/v1/orders',
        dotted/colon event/topic keys like 'order.created' or 'auth:refresh') from seed chunks
        to enable interleaved re-seeding across invisible AST boundaries.
        """
        if not seed_chunks or max_tokens <= 0:
            return []

        ignore_prefixes = ("http://", "https://", "utf-", "application/", "text/")
        found: List[str] = []
        seen: Set[str] = set()

        for sc in seed_chunks[:3]:
            code = sc.raw_code
            for pattern in (self._BRIDGE_ROUTE_RE, self._BRIDGE_EVENT_RE):
                for m in pattern.findall(code):
                    val = m.strip()
                    low = val.lower()
                    if any(low.startswith(p) for p in ignore_prefixes):
                        continue
                    # Skip common file extensions that aren't event keys
                    if low.endswith((".py", ".ts", ".js", ".json", ".md", ".yaml", ".yml", ".txt", ".css", ".html")):
                        continue
                    if low not in seen:
                        seen.add(low)
                        found.append(val)
                        if len(found) >= max_tokens:
                            return found
        return found

    def execute_planned_traversal(
        self,
        plan_query: str,
        max_per_hop: int = 2,
        intent_tokens: Optional[List[str]] = None,
        direction: str = "both",
        filter_fn: Optional[Callable[[CodeChunk], bool]] = None,
    ) -> Tuple[List[Tuple[str, CodeChunk]], List[str]]:
        """
        Parse-Don't-Execute Planned Single-Hop Traversal:
        Parses a multi-hop plan (e.g. 'AuthService -> verify_token -> UserRepo') into anchored
        single-hop AST lookups with soft fallback so minor identifier mismatches never return empty.
        Returns:
        - confirmed_hops: [(hop_label, chunk), ...]
        - unresolved_hops: [hop_term, ...] for any hop that had no match
        """
        if not plan_query or not plan_query.strip() or not self.chunks:
            return [], []

        raw_hops = [h.strip() for h in self._PLAN_SPLIT_RE.split(plan_query.strip()) if h.strip()]
        if not raw_hops:
            return [], []

        extra_intent = list(intent_tokens or [])
        confirmed_hops: List[Tuple[str, CodeChunk]] = []
        seen_ids: Set[str] = set()
        unresolved: List[str] = []
        prev_chunks: List[CodeChunk] = []

        def _resolve_soft(term: str) -> List[CodeChunk]:
            exact_defs, ci_defs = self.lookup_symbol_chunks(term)
            cands = exact_defs if exact_defs else ci_defs
            if filter_fn is not None:
                cands = [c for c in cands if filter_fn(c)]
            if cands:
                return cands[:max_per_hop]
            toks = self._tokenize_intent(term)
            if not toks:
                return []
            ast_hits = self.search_ast_graph(
                raw_tokens=toks,
                expanded_tokens=toks,
                top_k=max_per_hop,
                filter_fn=filter_fn,
            )
            return [c for c, _ in ast_hits]

        for hop_idx, hop_term in enumerate(raw_hops):
            hop_tokens = self._tokenize_intent(hop_term)
            step_chunks: List[CodeChunk] = []

            if hop_idx == 0 or not prev_chunks:
                step_chunks = _resolve_soft(hop_term)
                label_prefix = f"plan_seed:{hop_term}"
            else:
                # Anchored single-hop lookup guided by the parsed target hop tokens
                outgoing, incoming = self.get_graph_neighbors(
                    seed_chunks=prev_chunks,
                    exclude_ids=seen_ids,
                    max_neighbors=max(max_per_hop * 3, 6),
                    intent_tokens=hop_tokens + extra_intent,
                    direction=direction,
                )
                hop_set = set(hop_tokens)
                scored_neighbors: List[Tuple[float, str, CodeChunk]] = []
                for edge_sym, n_chunk in outgoing + incoming:
                    if filter_fn is not None and not filter_fn(n_chunk):
                        continue
                    sc_val = self._score_neighbor_intent(edge_sym, n_chunk, hop_set)
                    if sc_val > 0.0:
                        scored_neighbors.append((sc_val, edge_sym, n_chunk))

                scored_neighbors.sort(key=lambda item: item[0], reverse=True)
                if scored_neighbors:
                    step_chunks = [c for _, _, c in scored_neighbors[:max_per_hop]]
                    label_prefix = f"plan_hop_{hop_idx}:{raw_hops[hop_idx - 1]}->{hop_term}"
                else:
                    # Parse-Don't-Execute resilience: soft-resolve target and check for a 1-hop bridge
                    soft_targets = _resolve_soft(hop_term)
                    if soft_targets:
                        _, bridges = self.find_confirmed_call_paths(
                            prev_chunks + soft_targets, max_hops=2, max_bridges=1
                        )
                        for b_reason, b_chunk in bridges:
                            if filter_fn is not None and not filter_fn(b_chunk):
                                continue
                            if b_chunk.chunk_id not in seen_ids:
                                seen_ids.add(b_chunk.chunk_id)
                                confirmed_hops.append((f"plan_bridge:{b_reason}", b_chunk))
                        step_chunks = soft_targets
                        label_prefix = f"plan_soft_hop_{hop_idx}:{hop_term}"
                    else:
                        label_prefix = f"plan_hop_{hop_idx}:{hop_term}"

            if not step_chunks:
                unresolved.append(hop_term)
                continue

            added_any = False
            for ch in step_chunks:
                if ch.chunk_id not in seen_ids:
                    seen_ids.add(ch.chunk_id)
                    confirmed_hops.append((label_prefix, ch))
                    added_any = True
            if added_any:
                prev_chunks = step_chunks

        return confirmed_hops, unresolved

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
