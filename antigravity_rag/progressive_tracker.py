import fnmatch
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import xxhash as _xxhash
except ImportError:
    _xxhash = None

from .config import RAGConfig


@dataclass
class FileState:
    path: str
    sha256: str
    mtime: float
    size: int
    chunk_count: int = 0

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "mtime": self.mtime,
            "size": self.size,
            "chunk_count": self.chunk_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FileState":
        return cls(
            path=data["path"],
            sha256=data["sha256"],
            mtime=data["mtime"],
            size=data["size"],
            chunk_count=data.get("chunk_count", 0),
        )


@dataclass
class ChangeReport:
    added: List[str] = field(default_factory=list)
    modified: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)

    def summary(self) -> str:
        return (
            f"Added: {len(self.added)}, "
            f"Modified: {len(self.modified)}, "
            f"Deleted: {len(self.deleted)}, "
            f"Unchanged: {len(self.unchanged)}"
        )


class ProgressiveTracker:
    """Tracks codebase file modifications to enable instantaneous progressive/incremental indexing."""

    def __init__(self, codebase_root: Path, config: RAGConfig):
        self.codebase_root = codebase_root.resolve()
        self.config = config
        self._gitignore_patterns = self._load_gitignore()

    def _load_gitignore(self) -> List[str]:
        gitignore_path = self.codebase_root / ".gitignore"
        patterns: List[str] = []
        if gitignore_path.is_file():
            try:
                with open(gitignore_path, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and not line.startswith("!"):
                            patterns.append(line.rstrip("/"))
            except Exception:
                pass
        return patterns

    def is_ignored(self, rel_path: Path) -> bool:
        parts = rel_path.parts
        rel_posix = rel_path.as_posix()
        file_name = rel_path.name
        file_name_lower = file_name.lower()

        for part in parts:
            if part == self.config.index_dir_name or part.startswith(".antigravity_rag"):
                return True
            if part in self.config.ignore_patterns:
                return True
            for ign in self.config.ignore_patterns:
                if ign.startswith(".") and (part.endswith(ign) or part.startswith(ign)):
                    return True
                if "*" in ign and fnmatch.fnmatch(part, ign):
                    return True

        # Check file-level boilerplate / lockfile / generated ignore patterns
        for fpat in getattr(self.config, "ignore_file_patterns", []):
            fpat_low = fpat.lower()
            if file_name_lower == fpat_low or fnmatch.fnmatch(file_name_lower, fpat_low):
                return True

        for pat in self._gitignore_patterns:
            if "/" in pat and fnmatch.fnmatch(rel_posix, pat):
                return True
            for part in parts:
                if part == pat or fnmatch.fnmatch(part, pat):
                    return True
        return False

    def scan_codebase_files(self) -> List[Path]:
        """Scans codebase for eligible source files, skipping auto-generated noise and empty boilerplate."""
        matched: List[Path] = []
        min_init_bytes = getattr(self.config, "min_init_file_bytes", 64)

        for root, dirs, files in os.walk(self.codebase_root):
            # Prune ignored directories in-place for high speed
            dirs[:] = [
                d for d in dirs
                if not self.is_ignored(Path(root, d).relative_to(self.codebase_root))
            ]

            for file_name in files:
                full_path = Path(root, file_name)
                try:
                    rel_path = full_path.relative_to(self.codebase_root)
                except ValueError:
                    continue

                if self.is_ignored(rel_path):
                    continue

                ext = full_path.suffix.lower()
                name = full_path.name
                if ext not in self.config.supported_extensions and name not in self.config.supported_extensions:
                    continue

                try:
                    stat = full_path.stat()
                    if stat.st_size > self.config.max_file_size_bytes:
                        continue
                    if stat.st_size == 0:
                        continue
                    # Skip trivial/empty __init__.py module marker files
                    if name == "__init__.py" and stat.st_size < min_init_bytes:
                        continue
                except OSError:
                    continue

                matched.append(full_path)

        return matched

    @staticmethod
    def prioritize_files(
        rel_paths: List[str],
        focus_query: str = "",
        file_pattern: str = "",
    ) -> List[str]:
        """
        Orders files to be indexed so the most relevant files for the agent's current need are embedded first:
        1. Files matching `file_pattern` (if provided)
        2. Files whose path/name matches tokens in `focus_query`
        3. Core business logic / source code (.py, .ts, .js, .go, .rs, etc.) before config/docs
        4. Implementation code before test files (tests/, test_*)
        """
        import re as _re
        from .hybrid_search import HybridSearcher

        q_tokens: Set[str] = set()
        if focus_query and focus_query.strip():
            for raw in _re.findall(r"[a-zA-Z0-9_]+", focus_query):
                if len(raw) >= 2:
                    q_tokens.add(raw.lower())
                for sub in raw.split("_"):
                    if len(sub) >= 3:
                        q_tokens.add(sub.lower())
                for camel in _re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)", raw):
                    if len(camel) >= 3:
                        q_tokens.add(camel.lower())

        primary_code_exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java", ".kt", ".cs", ".cpp", ".c"}

        def _score_path(rel_p: str) -> Tuple[int, str]:
            score = 0
            p_low = rel_p.lower()
            parts_low = p_low.split("/")
            fname_low = parts_low[-1]
            ext = Path(fname_low).suffix

            # 1. Explicit file_pattern match
            if file_pattern and HybridSearcher.matches_file_pattern(rel_p, file_pattern):
                score += 1000

            # 2. Query token match against file name or folder path
            if q_tokens:
                for tok in q_tokens:
                    if tok in fname_low:
                        score += 150
                    elif tok in p_low:
                        score += 60

            # 3. Primary code vs config/text
            if ext in primary_code_exts:
                score += 40
            elif ext in (".md", ".rst"):
                score += 10
            else:
                score -= 20

            # 4. Implementation code vs tests/scaffolds
            is_test = (
                "tests" in parts_low
                or "test" in parts_low
                or fname_low.startswith("test_")
                or fname_low.endswith("_test.py")
                or fname_low == "conftest.py"
            )
            if is_test:
                score -= 80

            # Sort descending by score, then alphabetically by path
            return (-score, rel_p)

        return sorted(rel_paths, key=_score_path)

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Computes ultra-fast content hash using xxhash (xxh3_64) when available, with SHA-256 fallback."""
        hasher = _xxhash.xxh3_64() if _xxhash is not None else hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                while chunk := f.read(65536):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception:
            return ""

    def detect_changes(
        self,
        previous_states: Dict[str, FileState],
        current_files: List[Path],
    ) -> Tuple[ChangeReport, Dict[str, FileState]]:
        """
        Compares current filesystem state against cached index state.
        Uses fast mtime & size checks first, falling back to SHA256 only on modification.
        """
        report = ChangeReport()
        new_states: Dict[str, FileState] = {}
        seen_paths: Set[str] = set()

        for file_path in current_files:
            rel_path_str = file_path.relative_to(self.codebase_root).as_posix()
            seen_paths.add(rel_path_str)

            try:
                stat = file_path.stat()
                mtime = stat.st_mtime
                size = stat.st_size
            except OSError:
                continue

            prev = previous_states.get(rel_path_str)

            if prev is None:
                # Newly added file
                sha = self.compute_sha256(file_path)
                state = FileState(path=rel_path_str, sha256=sha, mtime=mtime, size=size)
                new_states[rel_path_str] = state
                report.added.append(rel_path_str)
            else:
                # Fast-path: if mtime and size are identical, content is unchanged
                if abs(prev.mtime - mtime) < 1e-4 and prev.size == size:
                    new_states[rel_path_str] = prev
                    report.unchanged.append(rel_path_str)
                else:
                    # Mtime or size changed, verify SHA256
                    sha = self.compute_sha256(file_path)
                    if sha == prev.sha256:
                        # Only mtime touched, content identical
                        prev.mtime = mtime
                        new_states[rel_path_str] = prev
                        report.unchanged.append(rel_path_str)
                    else:
                        state = FileState(path=rel_path_str, sha256=sha, mtime=mtime, size=size)
                        new_states[rel_path_str] = state
                        report.modified.append(rel_path_str)

        # Check for deleted files
        for old_path, old_state in previous_states.items():
            if old_path not in seen_paths:
                report.deleted.append(old_path)

        return report, new_states
