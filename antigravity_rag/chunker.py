import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .config import RAGConfig


@dataclass
class SymbolOutline:
    name: str
    kind: str  # "class", "function", "method", "interface", "struct", "section"
    signature: str
    start_line: int
    end_line: int
    parent: str = ""
    docstring: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "signature": self.signature,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "parent": self.parent,
            "docstring": self.docstring,
        }


@dataclass
class CodeChunk:
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    symbols: List[str] = field(default_factory=list)
    raw_code: str = ""
    embed_text: str = ""
    scope: str = ""
    signatures: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "language": self.language,
            "symbols": self.symbols,
            "raw_code": self.raw_code,
            "embed_text": self.embed_text,
            "scope": self.scope,
            "signatures": self.signatures,
            "imports": self.imports,
            "calls": self.calls,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CodeChunk":
        return cls(
            chunk_id=d["chunk_id"],
            file_path=d["file_path"],
            start_line=d["start_line"],
            end_line=d["end_line"],
            language=d.get("language", "text"),
            symbols=d.get("symbols", []),
            raw_code=d.get("raw_code", ""),
            embed_text=d.get("embed_text", ""),
            scope=d.get("scope", ""),
            signatures=d.get("signatures", []),
            imports=d.get("imports", []),
            calls=d.get("calls", []),
        )


class SmartCodeChunker:
    """
    AST & Structure-Aware Code Chunker with Enclosing Scope Context Stacking.
    - Uses Python's native AST parser for .py/.pyw files to chunk at exact class/method/function boundaries.
    - Uses Markdown section boundaries for .md/.rst files.
    - Uses structural declaration boundary detection for JS/TS/Go/Rust/Java/C++/C#.
    """

    LANG_MAP = {
        ".py": "python",
        ".pyw": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".kt": "kotlin",
        ".c": "c",
        ".cpp": "cpp",
        ".cc": "cpp",
        ".h": "c",
        ".hpp": "cpp",
        ".cs": "csharp",
        ".php": "php",
        ".rb": "ruby",
        ".md": "markdown",
        ".rst": "rst",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".sql": "sql",
        ".sh": "bash",
        ".ps1": "powershell",
    }

    SYMBOL_REGEXES = [
        # Python
        re.compile(r"^\s*(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.MULTILINE),
        re.compile(r"^\s*class\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.MULTILINE),
        # JS/TS
        re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.MULTILINE),
        re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>", re.MULTILINE),
        re.compile(r"^\s*(?:export\s+)?(?:class|interface|enum)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.MULTILINE),
        re.compile(r"^\s*(?:export\s+)?type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=", re.MULTILINE),
        # Go
        re.compile(r"^\s*func\s+(?:\([^)]+\)\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.MULTILINE),
        re.compile(r"^\s*type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(?:struct|interface)\b", re.MULTILINE),
        # Rust
        re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*[<(]", re.MULTILINE),
        re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.MULTILINE),
        # Java / C# / Kotlin
        re.compile(r"^\s*(?:public|private|protected|internal|static|final|abstract|synchronized)\s+[a-zA-Z0-9_<>\[\],\s]+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.MULTILINE),
    ]

    BOUNDARY_LINE_REGEX = re.compile(
        r"^(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+|internal\s+|pub\s+)?(?:async\s+|static\s+|abstract\s+)*"
        r"(?:def|class|function|interface|type|struct|enum|trait|impl|func)\s+[a-zA-Z_]"
    )

    MD_HEADING_REGEX = re.compile(r"^(#{1,4})\s+(.+)$")

    def __init__(self, config: RAGConfig):
        self.config = config

    def _effective_max_block_lines(self) -> int:
        # Respect custom small chunk_size_lines if overridden in tests, otherwise use max_ast_chunk_lines
        if self.config.chunk_size_lines < 50:
            return self.config.chunk_size_lines
        return getattr(self.config, "max_ast_chunk_lines", 85)

    CALL_REGEX = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
    IMPORT_REGEX = re.compile(
        r"(?:^\s*from\s+([a-zA-Z0-9_.]+)\s+import\s+([a-zA-Z0-9_.,\s*]+)|"
        r"^\s*import\s+([a-zA-Z0-9_.,\s]+)|"
        r"from\s+['\"]([^'\"]+)['\"]|"
        r"require\(\s*['\"]([^'\"]+)['\"]\s*\))",
        re.MULTILINE,
    )
    _KEYWORDS = {
        "if", "for", "while", "switch", "catch", "return", "print", "len", "str", "int",
        "float", "bool", "list", "dict", "set", "tuple", "super", "isinstance", "getattr",
        "setattr", "hasattr", "open", "range", "enumerate", "zip", "map", "filter", "sorted",
        "min", "max", "sum", "any", "all", "abs", "round", "type", "id", "dir", "vars",
        "sizeof", "typeof", "new", "delete", "await", "yield", "throw", "raise",
    }

    def extract_symbols_from_text(self, raw_code: str) -> List[str]:
        symbols: List[str] = []
        for regex in self.SYMBOL_REGEXES:
            for match in regex.finditer(raw_code):
                sym = match.group(1)
                if sym not in symbols and sym not in self._KEYWORDS:
                    symbols.append(sym)
        return symbols

    def extract_calls_and_imports(self, raw_code: str, defined_symbols: List[str]) -> Tuple[List[str], List[str]]:
        """Extracts outgoing function/class calls and imported modules/symbols for call-graph & PageRank."""
        defined_set = set(defined_symbols)
        calls: List[str] = []
        for m in self.CALL_REGEX.finditer(raw_code):
            callee = m.group(1)
            if len(callee) >= 3 and callee not in self._KEYWORDS and callee not in defined_set:
                if callee not in calls:
                    calls.append(callee)
                if len(calls) >= 25:
                    break

        imports: List[str] = []
        for m in self.IMPORT_REGEX.finditer(raw_code):
            for grp in m.groups():
                if grp:
                    for token in re.findall(r"[a-zA-Z_][a-zA-Z0-9_./-]*", grp):
                        if token not in ("as", "from", "import") and token not in imports:
                            imports.append(token)
        return calls, imports[:20]

    def _build_chunk(
        self,
        rel_path: str,
        chunk_idx: int,
        start_line: int,
        end_line: int,
        language: str,
        raw_code: str,
        scope: str = "",
        extra_symbols: Optional[List[str]] = None,
        signatures: Optional[List[str]] = None,
    ) -> CodeChunk:
        symbols: List[str] = []
        if extra_symbols:
            for s in extra_symbols:
                if s and s not in symbols:
                    symbols.append(s)
        for s in self.extract_symbols_from_text(raw_code):
            if s not in symbols:
                symbols.append(s)

        calls, imports = self.extract_calls_and_imports(raw_code, symbols)

        # Contextual Retrieval enrichment: add module path context, scope, symbols, signatures, and call graph hints
        path_parts = rel_path.replace("\\", "/").split("/")
        module_context = " > ".join(path_parts)
        scope_str = f" | Scope: {scope}" if scope else ""
        symbols_str = f" | Symbols: {', '.join(symbols)}" if symbols else ""
        calls_str = f" | Calls: {', '.join(calls[:10])}" if calls else ""
        imports_str = f" | Imports: {', '.join(imports[:8])}" if imports else ""
        sig_str = f"\n[Signatures: {'; '.join(signatures)}]" if signatures else ""
        header = (
            f"[File: {rel_path} | Module: {module_context} | Lines: {start_line}-{end_line} | Lang: {language}"
            f"{scope_str}{symbols_str}{imports_str}{calls_str}]{sig_str}\n"
        )
        embed_text = header + raw_code.strip()

        return CodeChunk(
            chunk_id=f"{rel_path}:{chunk_idx}",
            file_path=rel_path,
            start_line=start_line,
            end_line=end_line,
            language=language,
            symbols=symbols,
            raw_code=raw_code,
            embed_text=embed_text,
            scope=scope,
            signatures=signatures or [],
            imports=imports,
            calls=calls,
        )

    @staticmethod
    def _node_start_line(node: ast.AST, lines: List[str]) -> int:
        """Returns 1-based start line including decorators and immediately preceding comment lines."""
        lineno = getattr(node, "lineno", 1)
        decorators = getattr(node, "decorator_list", [])
        if decorators:
            lineno = min(lineno, *(getattr(d, "lineno", lineno) for d in decorators))
        # Include immediately preceding single-line comments (# ...) attached to the definition
        while lineno > 1:
            prev_line = lines[lineno - 2].strip()
            if prev_line.startswith("#"):
                lineno -= 1
            else:
                break
        return lineno

    @staticmethod
    def _extract_py_signature(node: ast.AST, lines: List[str]) -> str:
        """Extracts clean signature string (e.g. 'def foo(a: int) -> str:') from source lines."""
        start_0 = getattr(node, "lineno", 1) - 1
        end_0 = min(start_0 + 8, len(lines))
        sig_lines = []
        for idx in range(start_0, end_0):
            line_s = lines[idx].strip()
            sig_lines.append(line_s)
            if line_s.endswith(":"):
                break
        sig = " ".join(sig_lines)
        return re.sub(r"\s+", " ", sig).strip()

    def extract_file_outline(self, full_path: Path, rel_path: str) -> List[SymbolOutline]:
        """Extracts structural symbol outline (classes, methods, functions, sections) for Repo Map & Symbol Lookup."""
        try:
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception:
            return []

        if not content.strip():
            return []

        lines = content.splitlines(keepends=True)
        ext = full_path.suffix.lower()
        language = self.LANG_MAP.get(ext, "text")
        outlines: List[SymbolOutline] = []

        if language == "python":
            try:
                tree = ast.parse(content)
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        start_l = self._node_start_line(node, lines)
                        end_l = getattr(node, "end_lineno", start_l)
                        doc = (ast.get_docstring(node) or "").splitlines()[0].strip() if ast.get_docstring(node) else ""
                        outlines.append(
                            SymbolOutline(
                                name=node.name,
                                kind="function",
                                signature=self._extract_py_signature(node, lines),
                                start_line=start_l,
                                end_line=end_l,
                                docstring=doc,
                            )
                        )
                    elif isinstance(node, ast.ClassDef):
                        start_l = self._node_start_line(node, lines)
                        end_l = getattr(node, "end_lineno", start_l)
                        doc = (ast.get_docstring(node) or "").splitlines()[0].strip() if ast.get_docstring(node) else ""
                        outlines.append(
                            SymbolOutline(
                                name=node.name,
                                kind="class",
                                signature=self._extract_py_signature(node, lines),
                                start_line=start_l,
                                end_line=end_l,
                                docstring=doc,
                            )
                        )
                        for sub in node.body:
                            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                                m_start = self._node_start_line(sub, lines)
                                m_end = getattr(sub, "end_lineno", m_start)
                                m_doc = (ast.get_docstring(sub) or "").splitlines()[0].strip() if ast.get_docstring(sub) else ""
                                outlines.append(
                                    SymbolOutline(
                                        name=sub.name,
                                        kind="method",
                                        signature=self._extract_py_signature(sub, lines),
                                        start_line=m_start,
                                        end_line=m_end,
                                        parent=node.name,
                                        docstring=m_doc,
                                    )
                                )
                return outlines
            except SyntaxError:
                pass

        if language in ("markdown", "rst"):
            for idx, line in enumerate(lines, 1):
                m = self.MD_HEADING_REGEX.match(line.strip())
                if m:
                    outlines.append(
                        SymbolOutline(
                            name=m.group(2).strip(),
                            kind="section",
                            signature=line.strip(),
                            start_line=idx,
                            end_line=idx,
                        )
                    )
            return outlines

        # Multi-language brace & scope-balanced structural outline (TS/JS/Go/Rust/Java/C++/C#)
        return self._extract_structural_outlines(lines)

    def _split_large_range(
        self,
        lines: List[str],
        start_line: int,
        end_line: int,
        rel_path: str,
        language: str,
        start_chunk_idx: int,
        scope: str = "",
        extra_symbols: Optional[List[str]] = None,
        signatures: Optional[List[str]] = None,
    ) -> List[CodeChunk]:
        """Splits an oversized line range [start_line, end_line] (1-indexed inclusive) with overlap."""
        chunks: List[CodeChunk] = []
        chunk_size = self.config.chunk_size_lines
        overlap = min(self.config.chunk_overlap_lines, max(chunk_size // 2, 1))
        step = max(chunk_size - overlap, 1)

        cur_start = start_line
        chunk_idx = start_chunk_idx

        while cur_start <= end_line:
            cur_end = min(cur_start + chunk_size - 1, end_line)
            if end_line - cur_end < self.config.min_chunk_lines:
                cur_end = end_line

            raw_code = "".join(lines[cur_start - 1 : cur_end])
            if raw_code.strip():
                chunks.append(
                    self._build_chunk(
                        rel_path=rel_path,
                        chunk_idx=chunk_idx,
                        start_line=cur_start,
                        end_line=cur_end,
                        language=language,
                        raw_code=raw_code,
                        scope=scope,
                        extra_symbols=extra_symbols,
                        signatures=signatures,
                    )
                )
                chunk_idx += 1

            if cur_end >= end_line:
                break
            cur_start += step

        return chunks

    def _chunk_python_ast(
        self,
        content: str,
        lines: List[str],
        rel_path: str,
    ) -> Optional[List[CodeChunk]]:
        """
        Parses Python code via AST and creates syntax-aligned chunks for functions, classes, and methods,
        preserving enclosing class scope and complete function bodies.
        """
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return None

        total_lines = len(lines)
        max_block = self._effective_max_block_lines()

        # If the entire file fits inside max_block, emit a single complete file chunk with all AST symbols
        top_defs = [
            n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if not top_defs:
            return None

        chunks: List[CodeChunk] = []
        chunk_idx = 0

        # Track line coverage (1-based)
        cursor_line = 1

        for node in top_defs:
            node_start = self._node_start_line(node, lines)
            node_end = getattr(node, "end_lineno", node_start)

            # 1. Handle any top-level code (imports, constants, globals) before this definition
            if node_start > cursor_line:
                pre_end = node_start - 1
                pre_code = "".join(lines[cursor_line - 1 : pre_end])
                if pre_code.strip():
                    # If the preamble is small and this is the first node, and combined they fit in max_block,
                    # merge preamble with the first node so imports/module docstrings stay attached
                    if cursor_line == 1 and (node_end - cursor_line + 1) <= max_block:
                        node_start = 1
                    else:
                        sub_chunks = self._split_large_range(
                            lines=lines,
                            start_line=cursor_line,
                            end_line=pre_end,
                            rel_path=rel_path,
                            language="python",
                            start_chunk_idx=chunk_idx,
                            scope="module",
                        )
                        chunks.extend(sub_chunks)
                        chunk_idx += len(sub_chunks)

            block_len = node_end - node_start + 1

            # 2. Top-level Function / AsyncFunction
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                sig = self._extract_py_signature(node, lines)
                if block_len <= max_block:
                    raw_code = "".join(lines[node_start - 1 : node_end])
                    chunks.append(
                        self._build_chunk(
                            rel_path=rel_path,
                            chunk_idx=chunk_idx,
                            start_line=node_start,
                            end_line=node_end,
                            language="python",
                            raw_code=raw_code,
                            scope=f"def {node.name}",
                            extra_symbols=[node.name],
                            signatures=[sig],
                        )
                    )
                    chunk_idx += 1
                else:
                    sub_chunks = self._split_large_range(
                        lines=lines,
                        start_line=node_start,
                        end_line=node_end,
                        rel_path=rel_path,
                        language="python",
                        start_chunk_idx=chunk_idx,
                        scope=f"def {node.name}",
                        extra_symbols=[node.name],
                        signatures=[sig],
                    )
                    chunks.extend(sub_chunks)
                    chunk_idx += len(sub_chunks)

            # 3. Top-level ClassDef
            elif isinstance(node, ast.ClassDef):
                class_sig = self._extract_py_signature(node, lines)
                methods = [
                    m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                # If the whole class fits in max_block, keep the entire class intact in 1 chunk!
                if block_len <= max_block or not methods:
                    raw_code = "".join(lines[node_start - 1 : node_end])
                    cls_symbols = [node.name]
                    cls_sigs = [class_sig]
                    for m in methods:
                        cls_symbols.append(m.name)
                        cls_symbols.append(f"{node.name}.{m.name}")
                        cls_sigs.append(self._extract_py_signature(m, lines))

                    if block_len <= max_block:
                        chunks.append(
                            self._build_chunk(
                                rel_path=rel_path,
                                chunk_idx=chunk_idx,
                                start_line=node_start,
                                end_line=node_end,
                                language="python",
                                raw_code=raw_code,
                                scope=f"class {node.name}",
                                extra_symbols=cls_symbols,
                                signatures=cls_sigs,
                            )
                        )
                        chunk_idx += 1
                    else:
                        sub_chunks = self._split_large_range(
                            lines=lines,
                            start_line=node_start,
                            end_line=node_end,
                            rel_path=rel_path,
                            language="python",
                            start_chunk_idx=chunk_idx,
                            scope=f"class {node.name}",
                            extra_symbols=cls_symbols,
                            signatures=cls_sigs,
                        )
                        chunks.extend(sub_chunks)
                        chunk_idx += len(sub_chunks)
                else:
                    # Large class: chunk by methods while stacking the enclosing class context!
                    first_method_start = self._node_start_line(methods[0], lines)
                    # Class header + fields + first method if small
                    cls_cursor = node_start
                    for m_idx, m in enumerate(methods):
                        m_start = self._node_start_line(m, lines)
                        m_end = getattr(m, "end_lineno", m_start)
                        m_sig = self._extract_py_signature(m, lines)

                        # Include class header with the first method if it fits, else emit class header chunk
                        if m_idx == 0 and m_start > cls_cursor:
                            if (m_end - cls_cursor + 1) <= max_block:
                                m_start = cls_cursor
                            else:
                                hdr_end = m_start - 1
                                hdr_code = "".join(lines[cls_cursor - 1 : hdr_end])
                                if hdr_code.strip():
                                    chunks.append(
                                        self._build_chunk(
                                            rel_path=rel_path,
                                            chunk_idx=chunk_idx,
                                            start_line=cls_cursor,
                                            end_line=hdr_end,
                                            language="python",
                                            raw_code=hdr_code,
                                            scope=f"class {node.name}",
                                            extra_symbols=[node.name],
                                            signatures=[class_sig],
                                        )
                                    )
                                    chunk_idx += 1
                        elif m_start > cls_cursor:
                            # Include any class attributes/comments between methods
                            m_start = cls_cursor

                        m_len = m_end - m_start + 1
                        method_symbols = [node.name, m.name, f"{node.name}.{m.name}"]
                        method_sigs = [class_sig, m_sig]
                        scope_label = f"class {node.name} > def {m.name}"

                        if m_len <= max_block:
                            raw_code = "".join(lines[m_start - 1 : m_end])
                            chunks.append(
                                self._build_chunk(
                                    rel_path=rel_path,
                                    chunk_idx=chunk_idx,
                                    start_line=m_start,
                                    end_line=m_end,
                                    language="python",
                                    raw_code=raw_code,
                                    scope=scope_label,
                                    extra_symbols=method_symbols,
                                    signatures=method_sigs,
                                )
                            )
                            chunk_idx += 1
                        else:
                            sub_chunks = self._split_large_range(
                                lines=lines,
                                start_line=m_start,
                                end_line=m_end,
                                rel_path=rel_path,
                                language="python",
                                start_chunk_idx=chunk_idx,
                                scope=scope_label,
                                extra_symbols=method_symbols,
                                signatures=method_sigs,
                            )
                            chunks.extend(sub_chunks)
                            chunk_idx += len(sub_chunks)

                        cls_cursor = m_end + 1

                    # Any trailing lines inside the class after the last method
                    if cls_cursor <= node_end:
                        tail_code = "".join(lines[cls_cursor - 1 : node_end])
                        if tail_code.strip():
                            chunks.append(
                                self._build_chunk(
                                    rel_path=rel_path,
                                    chunk_idx=chunk_idx,
                                    start_line=cls_cursor,
                                    end_line=node_end,
                                    language="python",
                                    raw_code=tail_code,
                                    scope=f"class {node.name}",
                                    extra_symbols=[node.name],
                                    signatures=[class_sig],
                                )
                            )
                            chunk_idx += 1

            cursor_line = node_end + 1

        # 4. Handle any trailing module code (e.g. if __name__ == "__main__":)
        if cursor_line <= total_lines:
            tail_code = "".join(lines[cursor_line - 1 : total_lines])
            if tail_code.strip():
                # If tiny tail and we have a previous chunk that isn't huge, or emit its own chunk
                sub_chunks = self._split_large_range(
                    lines=lines,
                    start_line=cursor_line,
                    end_line=total_lines,
                    rel_path=rel_path,
                    language="python",
                    start_chunk_idx=chunk_idx,
                    scope="module",
                )
                chunks.extend(sub_chunks)

        return chunks if chunks else None

    def _chunk_markdown(
        self,
        lines: List[str],
        rel_path: str,
        language: str,
    ) -> List[CodeChunk]:
        """Splits Markdown / documentation files cleanly at heading boundaries (#, ##, ###)."""
        total_lines = len(lines)
        max_block = self._effective_max_block_lines()

        # Find all heading line numbers (1-indexed) outside fenced code blocks
        heading_starts: List[Tuple[int, str]] = []
        in_fence = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence:
                m = self.MD_HEADING_REGEX.match(stripped)
                if m:
                    heading_starts.append((idx, m.group(2).strip()))

        if not heading_starts:
            return self._split_large_range(
                lines=lines,
                start_line=1,
                end_line=total_lines,
                rel_path=rel_path,
                language=language,
                start_chunk_idx=0,
            )

        chunks: List[CodeChunk] = []
        chunk_idx = 0

        # Preamble before first heading
        if heading_starts[0][0] > 1:
            pre_end = heading_starts[0][0] - 1
            if "".join(lines[:pre_end]).strip():
                sub = self._split_large_range(
                    lines=lines,
                    start_line=1,
                    end_line=pre_end,
                    rel_path=rel_path,
                    language=language,
                    start_chunk_idx=chunk_idx,
                    scope="Document Header",
                )
                chunks.extend(sub)
                chunk_idx += len(sub)

        for i, (h_line, h_title) in enumerate(heading_starts):
            h_end = heading_starts[i + 1][0] - 1 if i + 1 < len(heading_starts) else total_lines
            sec_len = h_end - h_line + 1
            if sec_len <= max_block:
                raw_code = "".join(lines[h_line - 1 : h_end])
                if raw_code.strip():
                    chunks.append(
                        self._build_chunk(
                            rel_path=rel_path,
                            chunk_idx=chunk_idx,
                            start_line=h_line,
                            end_line=h_end,
                            language=language,
                            raw_code=raw_code,
                            scope=f"Section: {h_title}",
                            extra_symbols=[h_title],
                        )
                    )
                    chunk_idx += 1
            else:
                sub = self._split_large_range(
                    lines=lines,
                    start_line=h_line,
                    end_line=h_end,
                    rel_path=rel_path,
                    language=language,
                    start_chunk_idx=chunk_idx,
                    scope=f"Section: {h_title}",
                    extra_symbols=[h_title],
                )
                chunks.extend(sub)
                chunk_idx += len(sub)

        return chunks

    STRUCTURAL_DECL_REGEX = re.compile(
        r"^(\s*)(?:export\s+)?(?:default\s+)?(?:public\s+|private\s+|protected\s+|internal\s+|pub(?:\([^)]*\))?\s+)?"
        r"(?:async\s+|static\s+|final\s+|abstract\s+|override\s+|virtual\s+)*"
        r"(?:(class|interface|struct|enum|trait|impl|function|fn|func|def|type)\s+([a-zA-Z_][a-zA-Z0-9_]*)"
        r"|(?:const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z_][a-zA-Z0-9_]*)\s*=>)"
    )
    METHOD_DECL_REGEX = re.compile(
        r"^(\s+)(?:public\s+|private\s+|protected\s+|internal\s+|pub\s+)?(?:async\s+|static\s+|final\s+|override\s+)*"
        r"(?:(?:get|set)\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\([^;]*\)\s*(?::\s*[^{=]+)?\{"
    )

    def _extract_structural_outlines(self, lines: List[str]) -> List[SymbolOutline]:
        """
        Multi-language brace-depth and scope-aware structural parser for TS/JS/Go/Rust/Java/C++/C#.
        Tracks enclosing classes/structs/impls and computes exact start_line and end_line for each block.
        """
        total_lines = len(lines)
        outlines: List[SymbolOutline] = []
        active_containers: List[Tuple[str, int, int]] = []  # (name, brace_depth_at_open, outline_idx)
        brace_depth = 0

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*", "#")):
                continue

            # Strip string literals and inline comments before counting braces
            clean_line = re.sub(r"//.*$|/\*.*?\*/|'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|`(?:\\.|[^`])*`", "", line)
            open_braces = clean_line.count("{")
            close_braces = clean_line.count("}")

            # Check if any active class/container closed before or on this line
            curr_parent = active_containers[-1][0] if active_containers else ""

            m = self.STRUCTURAL_DECL_REGEX.match(line)
            sym_name = ""
            kind = "symbol"
            if m:
                raw_kind = m.group(2) or "function"
                sym_name = m.group(3) or m.group(4) or ""
                if raw_kind in ("class", "interface", "struct", "enum", "trait", "impl"):
                    kind = "class" if raw_kind in ("class", "impl") else raw_kind
                elif raw_kind == "type":
                    kind = "interface"
                else:
                    kind = "method" if curr_parent else "function"
            elif curr_parent and brace_depth >= 1:
                mm = self.METHOD_DECL_REGEX.match(line)
                if mm:
                    candidate = mm.group(2)
                    if candidate not in self._KEYWORDS and candidate != "constructor":
                        sym_name = candidate
                        kind = "method"
                    elif candidate == "constructor":
                        sym_name = "constructor"
                        kind = "method"

            if sym_name and sym_name not in self._KEYWORDS:
                # Include preceding doc comments
                start_l = idx
                while start_l > 1 and lines[start_l - 2].strip().startswith(("//", "/*", "*", "///", "#[", "@")):
                    start_l -= 1

                # Find matching closing brace for exact end_line
                end_l = idx
                if open_braces > close_braces or "{" in clean_line:
                    depth = 0
                    started = False
                    for scan_idx in range(idx - 1, total_lines):
                        s_clean = re.sub(
                            r"//.*$|/\*.*?\*/|'(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\"|`(?:\\.|[^`])*`",
                            "",
                            lines[scan_idx],
                        )
                        if "{" in s_clean:
                            started = True
                        depth += s_clean.count("{") - s_clean.count("}")
                        if started and depth <= 0:
                            end_l = scan_idx + 1
                            break
                    if end_l < idx:
                        end_l = idx

                sig = stripped.rstrip("{").strip()
                parent_name = curr_parent if kind == "method" else ""
                outline_idx = len(outlines)
                outlines.append(
                    SymbolOutline(
                        name=sym_name,
                        kind=kind,
                        signature=sig,
                        start_line=start_l,
                        end_line=end_l,
                        parent=parent_name,
                    )
                )
                if kind in ("class", "interface", "struct", "trait") and open_braces > close_braces:
                    active_containers.append((sym_name, brace_depth, outline_idx))

            brace_depth = max(0, brace_depth + open_braces - close_braces)
            while active_containers and brace_depth <= active_containers[-1][1]:
                active_containers.pop()

        return outlines

    def _chunk_structural(
        self,
        lines: List[str],
        rel_path: str,
        language: str,
    ) -> List[CodeChunk]:
        """
        Chunks non-Python source files (JS/TS/Go/Rust/Java/C++/etc.) using multi-language
        brace-balanced structural AST outlines with enclosing class/struct scope stacking.
        """
        total_lines = len(lines)
        max_block = self._effective_max_block_lines()
        outlines = self._extract_structural_outlines(lines)

        top_outlines = [o for o in outlines if not o.parent]
        if not top_outlines:
            return self._split_large_range(
                lines=lines,
                start_line=1,
                end_line=total_lines,
                rel_path=rel_path,
                language=language,
                start_chunk_idx=0,
            )

        chunks: List[CodeChunk] = []
        chunk_idx = 0
        cursor_line = 1

        for i, item in enumerate(top_outlines):
            b_start = max(cursor_line, item.start_line)
            next_start = top_outlines[i + 1].start_line if i + 1 < len(top_outlines) else total_lines + 1
            b_end = max(item.end_line, next_start - 1) if item.end_line == item.start_line else min(max(item.end_line, b_start), next_start - 1)

            if b_start > cursor_line:
                pre_end = b_start - 1
                if "".join(lines[cursor_line - 1 : pre_end]).strip():
                    if cursor_line == 1 and (b_end - 1 + 1) <= max_block:
                        b_start = 1
                    else:
                        sub = self._split_large_range(
                            lines=lines,
                            start_line=cursor_line,
                            end_line=pre_end,
                            rel_path=rel_path,
                            language=language,
                            start_chunk_idx=chunk_idx,
                            scope="module",
                        )
                        chunks.extend(sub)
                        chunk_idx += len(sub)

            child_methods = [m for m in outlines if m.parent == item.name]
            extra_syms = [item.name] + [m.name for m in child_methods] + [f"{item.name}.{m.name}" for m in child_methods]
            sigs = [item.signature] + [m.signature for m in child_methods[:6]]
            scope_prefix = f"{item.kind} {item.name}"

            block_len = b_end - b_start + 1
            if block_len <= max_block:
                raw_code = "".join(lines[b_start - 1 : b_end])
                if raw_code.strip():
                    chunks.append(
                        self._build_chunk(
                            rel_path=rel_path,
                            chunk_idx=chunk_idx,
                            start_line=b_start,
                            end_line=b_end,
                            language=language,
                            raw_code=raw_code,
                            scope=scope_prefix,
                            extra_symbols=extra_syms,
                            signatures=sigs,
                        )
                    )
                    chunk_idx += 1
            else:
                sub = self._split_large_range(
                    lines=lines,
                    start_line=b_start,
                    end_line=b_end,
                    rel_path=rel_path,
                    language=language,
                    start_chunk_idx=chunk_idx,
                    scope=scope_prefix,
                    extra_symbols=extra_syms,
                    signatures=sigs,
                )
                chunks.extend(sub)
                chunk_idx += len(sub)

            cursor_line = b_end + 1

        if cursor_line <= total_lines:
            tail = "".join(lines[cursor_line - 1 : total_lines])
            if tail.strip():
                sub = self._split_large_range(
                    lines=lines,
                    start_line=cursor_line,
                    end_line=total_lines,
                    rel_path=rel_path,
                    language=language,
                    start_chunk_idx=chunk_idx,
                    scope="module",
                )
                chunks.extend(sub)

        return chunks

    def chunk_file(self, full_path: Path, rel_path: str) -> List[CodeChunk]:
        """Reads and segments a source code or markdown file into syntax-aligned CodeChunk objects."""
        try:
            with open(full_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception:
            return []

        if not content.strip():
            return []

        lines = content.splitlines(keepends=True)
        total_lines = len(lines)
        if total_lines == 0:
            return []

        ext = full_path.suffix.lower()
        language = self.LANG_MAP.get(ext, "text")

        # 1. Python AST-Aware Chunking
        if language == "python":
            ast_chunks = self._chunk_python_ast(content, lines, rel_path)
            if ast_chunks:
                return ast_chunks

        # 2. Markdown / Documentation Heading-Aware Chunking
        if language in ("markdown", "rst"):
            return self._chunk_markdown(lines, rel_path, language)

        # 3. Multi-Language Structural Boundary Chunking
        return self._chunk_structural(lines, rel_path, language)

