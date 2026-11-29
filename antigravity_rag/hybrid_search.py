import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .chunker import CodeChunk
from .embeddings import EmbeddingProvider
from .lexical_store import LexicalStore
from .vector_store import VectorStore


@dataclass
class SearchResult:
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    symbols: List[str]
    score: float
    raw_code: str
    search_type: str = "hybrid"  # "hybrid", "vector", "lexical"
    scope: str = ""
    signatures: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "symbols": self.symbols,
            "score": round(self.score, 4),
            "raw_code": self.raw_code,
            "search_type": self.search_type,
            "scope": self.scope,
            "signatures": self.signatures,
        }

    def format_numbered_code(self) -> str:
        """Returns the code snippet with 1-indexed line numbers prefixed to each line for direct agent editing."""
        raw_lines = self.raw_code.splitlines()
        # Strip trailing empty lines while keeping internal blank lines intact
        while raw_lines and not raw_lines[-1].strip():
            raw_lines.pop()
        width = len(str(self.start_line + len(raw_lines)))
        numbered = [
            f"{self.start_line + idx:>{width}}: {line}"
            for idx, line in enumerate(raw_lines)
        ]
        return "\n".join(numbered)

    def format_markdown(
        self,
        base_path: Optional[str] = None,
        include_line_numbers: bool = True,
        compact: bool = False,
    ) -> str:
        """Formats the result as clean Markdown with clickable file link, scope, symbols, and line-numbered code."""
        if base_path:
            full_target = f"{base_path.rstrip('/')}/{self.file_path}".replace("\\", "/")
            link = f"[{self.file_path} (Lines {self.start_line}-{self.end_line})](file:///{full_target}#L{self.start_line}-L{self.end_line})"
        else:
            link = f"`{self.file_path}` (Lines {self.start_line}-{self.end_line})"

        scope_text = f" | Scope: `{self.scope}`" if self.scope else ""
        sym_text = f" | Symbols: `{', '.join(self.symbols)}`" if self.symbols else ""

        if compact:
            sig_preview = f"\n  - Signatures: `{'; '.join(self.signatures[:3])}`" if self.signatures else ""
            return f"### {link}{scope_text}{sym_text} [Score: {self.score:.4f}]{sig_preview}\n"

        code_body = self.format_numbered_code() if include_line_numbers else self.raw_code.strip()

        return (
            f"### {link}{scope_text}{sym_text} [Score: {self.score:.4f}]\n"
            f"```{self.language}\n"
            f"{code_body}\n"
            f"```\n"
        )


class HybridSearcher:
    """
    Combines Pre-Filtered Dense Vector and BM25 Lexical rankings via Reciprocal Rank Fusion (RRF),
    enhanced with Query Expansion, Stage-2 Late-Interaction Structural Reranking, and overlapping chunk merging.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        lexical_store: LexicalStore,
        embedding_provider: EmbeddingProvider,
        rrf_k: int = 60,
        enable_reranker: bool = True,
        enable_query_expansion: bool = True,
    ):
        self.vector_store = vector_store
        self.lexical_store = lexical_store
        self.embedding_provider = embedding_provider
        self.rrf_k = rrf_k
        self.enable_reranker = enable_reranker
        self.enable_query_expansion = enable_query_expansion

    @staticmethod
    def matches_file_pattern(file_path: str, file_pattern: Optional[str]) -> bool:
        """Checks if a relative file path matches a user/agent-supplied glob, extension, or directory filter."""
        if not file_pattern or not file_pattern.strip():
            return True
        pat = file_pattern.strip().replace("\\", "/")
        norm_path = file_path.replace("\\", "/")
        filename = Path(norm_path).name

        # Support comma-separated patterns (e.g. "*.py,*.ts")
        for sub_pat in [p.strip() for p in pat.split(",") if p.strip()]:
            if sub_pat.startswith(".") and "/" not in sub_pat and "*" not in sub_pat:
                if norm_path.lower().endswith(sub_pat.lower()):
                    return True
            elif "*" in sub_pat or "?" in sub_pat:
                if fnmatch.fnmatch(norm_path.lower(), sub_pat.lower()) or fnmatch.fnmatch(filename.lower(), sub_pat.lower()):
                    return True
            else:
                if sub_pat.lower() in norm_path.lower():
                    return True
        return False

    @staticmethod
    def expand_code_query(query: str) -> str:
        """
        Expands camelCase and snake_case identifiers in a code query into sub-tokens
        so semantic embeddings and BM25 capture both exact identifiers and constituent words.
        """
        import re as _re
        raw_tokens = LexicalStore.TOKEN_REGEX.findall(query)
        extra_terms: List[str] = []
        seen = {t.lower() for t in raw_tokens}

        for tok in raw_tokens:
            if "_" in tok:
                for sub in tok.split("_"):
                    if len(sub) >= 3 and sub.lower() not in seen:
                        extra_terms.append(sub.lower())
                        seen.add(sub.lower())
            camel_subs = _re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)", tok)
            if len(camel_subs) > 1:
                for sub in camel_subs:
                    if len(sub) >= 3 and sub.lower() not in seen:
                        extra_terms.append(sub.lower())
                        seen.add(sub.lower())

        if extra_terms:
            return f"{query} {' '.join(extra_terms)}"
        return query

    @staticmethod
    def _compute_symbol_and_path_boost(query: str, chunk: CodeChunk, raw_tokens: List[str]) -> float:
        """
        Computes a deterministic boost factor when query terms directly match a chunk's defined symbols
        or file name, ensuring exact function/class/file queries always surface at #1.
        """
        boost = 0.0
        q_lower = query.strip().lower()
        token_set = {t.lower() for t in raw_tokens if len(t) >= 2}

        # 1. Exact or token match against extracted AST/structural symbols
        if chunk.symbols:
            sym_lowers = [s.lower() for s in chunk.symbols]
            for s_low in sym_lowers:
                if s_low == q_lower:
                    boost += 0.045  # Direct full query == symbol name
                elif s_low in token_set:
                    boost += 0.025  # Exact identifier token in query matches symbol
                elif "." in s_low and any(part in token_set for part in s_low.split(".")):
                    boost += 0.015

        # 2. Match against file stem or file path
        file_stem = Path(chunk.file_path).stem.lower()
        file_name = Path(chunk.file_path).name.lower()
        if file_name in q_lower or (len(file_stem) >= 3 and file_stem in token_set):
            boost += 0.015

        return boost

    @staticmethod
    def _late_interaction_rerank_score(
        query: str,
        chunk: CodeChunk,
        expanded_tokens: List[str],
        cosine_sim: float = 0.0,
    ) -> float:
        """
        Stage-2 ColBERT-inspired Late-Interaction & Structural Cross-Encoder Reranker.
        Evaluates token-level coverage across signatures, scope, calls/imports, and code body.
        """
        if not expanded_tokens:
            return 0.0

        unique_q_tokens = list(dict.fromkeys(t.lower() for t in expanded_tokens if len(t) >= 2))
        if not unique_q_tokens:
            return 0.0

        chunk_tokens = set(LexicalStore.tokenize(chunk.raw_code))
        sig_tokens = set(LexicalStore.tokenize(" ".join(chunk.signatures))) if chunk.signatures else set()
        scope_tokens = set(LexicalStore.tokenize(chunk.scope)) if chunk.scope else set()
        sym_tokens = set(LexicalStore.tokenize(" ".join(chunk.symbols))) if chunk.symbols else set()

        matched_body = 0
        matched_sig_or_sym = 0
        for qt in unique_q_tokens:
            if qt in chunk_tokens:
                matched_body += 1
            if qt in sig_tokens or qt in sym_tokens or qt in scope_tokens:
                matched_sig_or_sym += 1

        body_coverage = matched_body / len(unique_q_tokens)
        structural_coverage = matched_sig_or_sym / len(unique_q_tokens)

        # Phrase / contiguous bigram bonus in raw_code or signatures
        q_lower = query.strip().lower()
        phrase_bonus = 0.015 if len(q_lower) >= 4 and q_lower in chunk.raw_code.lower() else 0.0

        return (
            0.025 * structural_coverage
            + 0.020 * body_coverage
            + 0.015 * max(0.0, cosine_sim)
            + phrase_bonus
        )

    @staticmethod
    def _merge_two_chunks(first: SearchResult, second: SearchResult) -> SearchResult:
        """Merges two overlapping or immediately adjacent SearchResults from the same file."""
        if second.start_line < first.start_line:
            first, second = second, first

        first_lines = first.raw_code.splitlines(keepends=True)
        second_lines = second.raw_code.splitlines(keepends=True)

        prefix_count = max(0, second.start_line - first.start_line)
        merged_lines = first_lines[:prefix_count] + second_lines

        merged_end = second.start_line + len(second_lines) - 1
        if first.end_line > merged_end:
            tail_offset = merged_end - first.start_line + 1
            if tail_offset < len(first_lines):
                merged_lines.extend(first_lines[tail_offset:])

        merged_symbols: List[str] = []
        for s in first.symbols + second.symbols:
            if s not in merged_symbols:
                merged_symbols.append(s)

        merged_sigs: List[str] = []
        for sig in first.signatures + second.signatures:
            if sig not in merged_sigs:
                merged_sigs.append(sig)

        merged_scope = first.scope
        if second.scope and second.scope != first.scope:
            merged_scope = f"{first.scope}; {second.scope}" if first.scope else second.scope

        return SearchResult(
            chunk_id=f"{first.chunk_id}+{second.chunk_id.split(':')[-1]}",
            file_path=first.file_path,
            start_line=min(first.start_line, second.start_line),
            end_line=max(first.end_line, second.end_line),
            language=first.language,
            symbols=merged_symbols,
            score=max(first.score, second.score),
            raw_code="".join(merged_lines),
            search_type=first.search_type,
            scope=merged_scope,
            signatures=merged_sigs,
        )

    @classmethod
    def _deduplicate_and_merge_results(cls, results: List[SearchResult], top_k: int) -> List[SearchResult]:
        """Merges overlapping chunks from the same file so the agent never receives duplicate overlapping lines."""
        if len(results) <= 1:
            return results[:top_k]

        merged_list: List[SearchResult] = []
        for candidate in results:
            was_merged = False
            for idx, existing in enumerate(merged_list):
                if existing.file_path == candidate.file_path:
                    overlaps = (
                        candidate.start_line <= existing.end_line
                        and candidate.end_line >= existing.start_line
                    )
                    if overlaps:
                        merged_list[idx] = cls._merge_two_chunks(existing, candidate)
                        was_merged = True
                        break
            if not was_merged:
                merged_list.append(candidate)
            if len(merged_list) >= top_k:
                break

        merged_list.sort(key=lambda r: r.score, reverse=True)
        return merged_list[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 6,
        mode: str = "hybrid",
        dense_weight: float = 1.0,
        lexical_weight: float = 1.0,
        file_pattern: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Executes pre-filtered search in specified mode with Stage-2 Late-Interaction Reranking:
        - "hybrid": Pre-filtered RRF of dense vectors + BM25 + symbol boost + Stage-2 reranker
        - "vector": Pre-filtered pure vector/semantic search
        - "symbol" / "lexical": Pre-filtered BM25 keyword/symbol search + exact symbol boost
        """
        raw_query_tokens = LexicalStore.TOKEN_REGEX.findall(query)
        expanded_query = self.expand_code_query(query) if self.enable_query_expansion else query
        expanded_tokens = LexicalStore.tokenize(expanded_query)
        pool_k = max(top_k * 4, 30)

        filter_fn = (
            (lambda c: self.matches_file_pattern(c.file_path, file_pattern))
            if (file_pattern and file_pattern.strip())
            else None
        )

        if mode == "vector":
            query_vec = self.embedding_provider.embed_query(expanded_query)
            vec_results = self.vector_store.search(query_vec, top_k=pool_k, filter_fn=filter_fn)
            filtered = [
                SearchResult(
                    chunk_id=c.chunk_id,
                    file_path=c.file_path,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    language=c.language,
                    symbols=c.symbols,
                    score=score,
                    raw_code=c.raw_code,
                    search_type="vector",
                    scope=c.scope,
                    signatures=c.signatures,
                )
                for c, score in vec_results
            ]
            return self._deduplicate_and_merge_results(filtered, top_k=top_k)

        if mode in ("symbol", "lexical"):
            lex_results = self.lexical_store.search(expanded_query, top_k=pool_k, filter_fn=filter_fn)
            scored_lex: List[SearchResult] = []
            for c, score in lex_results:
                sym_boost = self._compute_symbol_and_path_boost(query, c, raw_query_tokens) * 100.0
                scored_lex.append(
                    SearchResult(
                        chunk_id=c.chunk_id,
                        file_path=c.file_path,
                        start_line=c.start_line,
                        end_line=c.end_line,
                        language=c.language,
                        symbols=c.symbols,
                        score=score + sym_boost,
                        raw_code=c.raw_code,
                        search_type="lexical",
                        scope=c.scope,
                        signatures=c.signatures,
                    )
                )
            scored_lex.sort(key=lambda r: r.score, reverse=True)
            return self._deduplicate_and_merge_results(scored_lex, top_k=top_k)

        # Stage 1: Pre-filtered Hybrid Candidate Retrieval (Dense Vector + BM25 Lexical + O(1) Exact Symbol Hits)
        query_vec = self.embedding_provider.embed_query(expanded_query)
        vec_hits = self.vector_store.search(query_vec, top_k=pool_k, filter_fn=filter_fn)
        lex_hits = self.lexical_store.search(expanded_query, top_k=pool_k, filter_fn=filter_fn)

        rrf_scores: Dict[str, float] = {}
        cosine_map: Dict[str, float] = {}
        chunks_map: Dict[str, CodeChunk] = {}

        for vec_rank, (chunk, sim_score) in enumerate(vec_hits):
            cid = chunk.chunk_id
            chunks_map[cid] = chunk
            cosine_map[cid] = sim_score
            score = dense_weight / (self.rrf_k + vec_rank + 1)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

        for lex_rank, (chunk, _) in enumerate(lex_hits):
            cid = chunk.chunk_id
            chunks_map[cid] = chunk
            score = lexical_weight / (self.rrf_k + lex_rank + 1)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + score

        # Stage 2: Symbol/Path Boosting + Late-Interaction Structural Cross-Scoring Reranker
        for cid, chunk in chunks_map.items():
            boost = self._compute_symbol_and_path_boost(query, chunk, raw_query_tokens)
            if self.enable_reranker:
                boost += self._late_interaction_rerank_score(
                    query=query,
                    chunk=chunk,
                    expanded_tokens=expanded_tokens,
                    cosine_sim=cosine_map.get(cid, 0.0),
                )
            rrf_scores[cid] += boost

        sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        candidates: List[SearchResult] = []
        for cid in sorted_cids:
            chunk = chunks_map[cid]
            candidates.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    language=chunk.language,
                    symbols=chunk.symbols,
                    score=rrf_scores[cid],
                    raw_code=chunk.raw_code,
                    search_type="hybrid",
                    scope=chunk.scope,
                    signatures=chunk.signatures,
                )
            )

        return self._deduplicate_and_merge_results(candidates, top_k=top_k)

