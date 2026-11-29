import re
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from .chunker import CodeChunk


class LexicalStore:
    """Provides high-speed BM25 tokenized lexical matching and pre-filtered search for code symbols."""

    TOKEN_REGEX = re.compile(r"[a-zA-Z0-9_]+")

    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[CodeChunk] = []
        self.tokenized_corpus: List[List[str]] = []
        self.token_sets: List[Set[str]] = []

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        """
        Splits text into tokens and sub-tokens (e.g. split camelCase and snake_case)
        to make code symbol search match both full identifiers and component words.
        """
        raw_tokens = cls.TOKEN_REGEX.findall(text)
        tokens: List[str] = []
        for tok in raw_tokens:
            tok_lower = tok.lower()
            tokens.append(tok_lower)

            # Sub-tokenise snake_case
            if "_" in tok:
                for sub in tok.split("_"):
                    if sub:
                        tokens.append(sub.lower())

            # Sub-tokenise camelCase
            camel_subs = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", tok)
            if len(camel_subs) > 1:
                for sub in camel_subs:
                    tokens.append(sub.lower())

        return tokens

    def build_from_chunks(self, chunks: List[CodeChunk]):
        """Builds or rebuilds the BM25 index from the list of chunks."""
        self.chunks = list(chunks)
        if not self.chunks:
            self.bm25 = None
            self.tokenized_corpus = []
            self.token_sets = []
            return

        self.tokenized_corpus = [self.tokenize(c.embed_text) for c in self.chunks]
        self.token_sets = [set(toks) for toks in self.tokenized_corpus]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        # Ensure non-negative IDF so frequent terms or small corpora never produce negative scores
        for word, idf_val in self.bm25.idf.items():
            if idf_val <= 0:
                self.bm25.idf[word] = 0.25

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_fn: Optional[Callable[[CodeChunk], bool]] = None,
    ) -> List[Tuple[CodeChunk, float]]:
        """Searches BM25 corpus (with optional pre-filtering) and returns top-k matching chunks with scores."""
        if not self.chunks or self.bm25 is None:
            return []

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = np.array(self.bm25.get_scores(query_tokens), dtype=np.float32)

        if filter_fn is not None:
            mask = np.array([filter_fn(c) and scores[i] > 0 for i, c in enumerate(self.chunks)], dtype=bool)
        else:
            mask = scores > 0

        if not np.any(mask):
            return []

        positive_indices = np.where(mask)[0]
        positive_scores = scores[positive_indices]

        k = min(top_k, len(positive_scores))
        top_local = np.argpartition(-positive_scores, k - 1)[:k]
        sorted_local = top_local[np.argsort(-positive_scores[top_local])]

        results: List[Tuple[CodeChunk, float]] = []
        for loc_idx in sorted_local:
            chunk_idx = int(positive_indices[loc_idx])
            results.append((self.chunks[chunk_idx], float(positive_scores[loc_idx])))

        return results
