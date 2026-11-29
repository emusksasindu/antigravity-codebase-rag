import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .chunker import CodeChunk
from .vector_store import VectorStore


# Unconditional ORM, Database, HTTP, Cache, and Filesystem I/O sink method/function names
IO_SINKS: Set[str] = {
    "execute", "executemany", "scalar", "scalars", "query", "filter_by",
    "one_or_none", "commit", "flush", "rollback",
    "bulk_create", "bulk_update", "fetchall", "fetchone", "urlopen", "hget", "hset", "mget",
    "find_one", "insert_one", "insert_many", "update_one", "update_many",
    "delete_one", "delete_many", "aggregate", "select",
    "read_text", "write_text", "read_bytes", "write_bytes",
}

# Methods that are I/O only when called on an I/O receiver (db, session, client, requests, objects, redis, etc.)
QUALIFIED_IO_METHODS: Set[str] = {
    "get", "post", "put", "patch", "delete", "request", "fetch",
    "filter", "all", "first", "one", "count", "exists", "save", "create", "update", "find", "insert", "raw",
}

IO_RECEIVER_PREFIXES: Set[str] = {
    "db", "session", "cursor", "conn", "connection", "client", "http", "https",
    "requests", "httpx", "aiohttp", "urllib", "redis", "cache", "repo", "repository",
    "objects", "model", "table", "collection", "store", "api", "supabase", "prisma",
}


@dataclass
class CallerInfo:
    caller_symbol: str
    file_path: str
    line: int
    in_try: bool
    chunk_id: str


@dataclass
class BranchInspectionResult:
    symbol_name: str
    file_path: str
    start_line: int
    end_line: int
    branches: List[str] = field(default_factory=list)
    missing_else: List[str] = field(default_factory=list)
    n_plus_one: List[str] = field(default_factory=list)
    error_handling: List[str] = field(default_factory=list)
    unprotected_io: List[str] = field(default_factory=list)
    callers: List[CallerInfo] = field(default_factory=list)
    next_hop_chunks: List[str] = field(default_factory=list)

    @property
    def unprotected_callers(self) -> List[CallerInfo]:
        return [c for c in self.callers if not c.in_try]

    @property
    def has_risks(self) -> bool:
        return bool(
            self.n_plus_one
            or self.missing_else
            or self.error_handling
            or self.unprotected_io
            or self.unprotected_callers
        )

    def format_inline_risk_banner(self) -> str:
        """
        Formats an ultra-compact 1-2 line `[RISKS: ...]` annotation for embedding inside
        top-ranked Hybrid RAG search results (~50-120 tokens).
        """
        if not self.has_risks:
            return ""
        parts: List[str] = []
        if self.n_plus_one:
            parts.append(f"N+1 loop I/O: {'; '.join(self.n_plus_one[:2])}")
        if self.missing_else:
            parts.append(f"Missing else/guard: {'; '.join(self.missing_else[:2])}")
        if self.error_handling:
            parts.append(f"Exception risk: {'; '.join(self.error_handling[:2])}")
        if self.unprotected_io and not self.n_plus_one:
            parts.append(f"Unprotected I/O: {'; '.join(self.unprotected_io[:2])}")
        unprot = self.unprotected_callers
        if unprot:
            caller_strs = [f"{c.file_path}:L{c.line}" for c in unprot[:3]]
            parts.append(f"{len(unprot)} caller(s) without try/except: {', '.join(caller_strs)}")
        if not parts:
            return ""
        return f"⚠️ `[RISKS: {' | '.join(parts)}]`"

    def format_report(self) -> str:
        """Formats the full deterministic AST & Call-Graph Edge-Case Report (< 5500 chars inline)."""
        unprot = self.unprotected_callers
        unprot_strs = [
            f"{c.file_path}:L{c.line} ({c.caller_symbol} -> `chunk:{c.chunk_id}`)"
            for c in unprot[:6]
        ]
        lines = [
            f"### 🔍 AST Edge-Case & Risk Report: `{self.symbol_name}` (`{self.file_path}` L{self.start_line}-L{self.end_line})",
            f"- **N+1 / Loop I/O**: {', '.join(self.n_plus_one) if self.n_plus_one else 'None detected'}",
            f"- **Missing Else / Fallthroughs**: {', '.join(self.missing_else) if self.missing_else else 'None'}",
            f"- **Exception Risks**: {', '.join(self.error_handling) if self.error_handling else 'None'}",
            f"- **Unprotected I/O Calls**: {', '.join(self.unprotected_io[:6]) if self.unprotected_io else 'None'}",
            f"- **Branches Covered ({len(self.branches)})**: {', '.join(self.branches[:8]) if self.branches else 'Linear flow'}",
            (
                f"- **Upstream Callers ({len(self.callers)} total)**: "
                f"{len(unprot)} without try/except -> {', '.join(unprot_strs) if unprot_strs else 'All guarded'}"
            ),
        ]
        if self.next_hop_chunks:
            lines.append("\n#### 🧭 Next Graph Hops (RAM Tree Pointers for Hardening)")
            for hop in self.next_hop_chunks[:6]:
                lines.append(f"- {hop}")
        return "\n".join(lines)


class BranchInspector:
    """
    Deterministic AST + Control Flow Graph (CFG) + In-Memory Call-Graph Analyzer.
    Detects cross-file N+1 queries inside loops, missing else/fallthrough paths,
    swallowed/bare exceptions, unprotected external I/O, and upstream caller contract risks.
    """

    @staticmethod
    def _extract_call_name(node: ast.Call) -> str:
        func = node.func
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            parts: List[str] = [func.attr]
            curr = func.value
            while isinstance(curr, ast.Attribute):
                parts.append(curr.attr)
                curr = curr.value
            if isinstance(curr, ast.Name):
                parts.append(curr.id)
            return ".".join(reversed(parts))
        return ""

    @staticmethod
    def _block_has_terminal_exit(stmts: List[ast.stmt]) -> bool:
        """Returns True if a block of statements ends with return, raise, continue, or break."""
        if not stmts:
            return False
        last = stmts[-1]
        return isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break))

    @classmethod
    def _transitive_hits_io(
        cls,
        call_name: str,
        vector_store: Optional[VectorStore],
        depth: int = 0,
        visited: Optional[Set[str]] = None,
    ) -> Tuple[Optional[str], Optional[CodeChunk]]:
        """
        Traces `call_name` across the in-memory VectorStore call-graph up to depth 3
        to detect cross-file transitive I/O sink calls (e.g. `process_item -> fetch_user_orders -> db.execute`).
        """
        short_sym = call_name.split(".")[-1]
        if short_sym in IO_SINKS:
            return call_name, None
        # Receiver-qualified heuristic (e.g. cursor.execute, session.query, client.get, repo.save)
        if "." in call_name:
            parts = [p.lower() for p in call_name.split(".")[:-1]]
            if short_sym in QUALIFIED_IO_METHODS and any(p in IO_RECEIVER_PREFIXES for p in parts):
                return call_name, None
        elif short_sym in ("fetch", "request"):
            return call_name, None

        if depth >= 3 or vector_store is None or len(vector_store) == 0:
            return None, None

        visited = visited or set()
        if short_sym in visited:
            return None, None
        visited.add(short_sym)

        exact_chunks, ci_chunks = vector_store.lookup_symbol_chunks(short_sym)
        target_chunks = exact_chunks or ci_chunks
        for t_chunk in target_chunks[:2]:
            # Check raw_code of target chunk for receiver-qualified I/O calls like db.execute / session.query first
            for m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", t_chunk.raw_code):
                obj_name, meth_name = m.group(1), m.group(2)
                if meth_name in IO_SINKS or (meth_name in QUALIFIED_IO_METHODS and obj_name.lower() in IO_RECEIVER_PREFIXES):
                    return f"{call_name} -> {obj_name}.{meth_name} ({t_chunk.file_path}:L{t_chunk.start_line})", t_chunk
            # Fallback to direct calls list inside the target chunk
            for callee in getattr(t_chunk, "calls", []):
                c_short = callee.split(".")[-1]
                if c_short in IO_SINKS:
                    return f"{call_name} -> {callee} ({t_chunk.file_path}:L{t_chunk.start_line})", t_chunk
            # Recurse deeper along call graph
            for callee in getattr(t_chunk, "calls", []):
                sub_chain, sub_chunk = cls._transitive_hits_io(callee, vector_store, depth + 1, visited)
                if sub_chain:
                    return f"{call_name} -> {sub_chain}", (sub_chunk or t_chunk)

        return None, None

    @classmethod
    def _find_upstream_callers(
        cls,
        func_name: str,
        defining_file: str,
        vector_store: Optional[VectorStore],
    ) -> List[CallerInfo]:
        """
        Uses the O(1) RAM call-graph (`vector_store.call_to_indices`) to find all callers of `func_name`
        and deterministically checks whether each call site is protected by a `try/except` block.
        """
        if vector_store is None or len(vector_store) == 0:
            return []

        short_sym = func_name.split(".")[-1]
        caller_indices = list(dict.fromkeys(vector_store.call_to_indices.get(short_sym, [])))
        callers: List[CallerInfo] = []

        for idx in caller_indices:
            if not (0 <= idx < len(vector_store.chunks)):
                continue
            c_chunk = vector_store.chunks[idx]
            # Skip self-definition chunk if it only defines the function and doesn't call it externally
            if c_chunk.file_path == defining_file and short_sym in c_chunk.symbols and len(c_chunk.symbols) == 1:
                continue

            # Parse caller chunk with Python AST if Python, otherwise line/brace scan
            if c_chunk.language == "python":
                try:
                    c_tree = ast.parse(c_chunk.raw_code)
                    line_offset = c_chunk.start_line - 1

                    def _scan_caller_ast(node: ast.AST, in_try: bool = False, enclosing: str = c_chunk.scope):
                        curr_scope = enclosing
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            curr_scope = f"def {node.name}"
                        elif isinstance(node, ast.ClassDef):
                            curr_scope = f"class {node.name}"

                        if isinstance(node, ast.Try):
                            for body_stmt in node.body:
                                _scan_caller_ast(body_stmt, True, curr_scope)
                            for handler in node.handlers:
                                for h_stmt in handler.body:
                                    _scan_caller_ast(h_stmt, in_try, curr_scope)
                            for o_stmt in node.orelse + node.finalbody:
                                _scan_caller_ast(o_stmt, in_try, curr_scope)
                            return

                        if isinstance(node, ast.Call):
                            cname = cls._extract_call_name(node)
                            if cname == short_sym or cname.endswith(f".{short_sym}"):
                                call_line = line_offset + getattr(node, "lineno", 1)
                                callers.append(
                                    CallerInfo(
                                        caller_symbol=curr_scope or c_chunk.file_path,
                                        file_path=c_chunk.file_path,
                                        line=call_line,
                                        in_try=in_try,
                                        chunk_id=c_chunk.chunk_id,
                                    )
                                )
                        for child in ast.iter_child_nodes(node):
                            _scan_caller_ast(child, in_try, curr_scope)

                    _scan_caller_ast(c_tree)
                    continue
                except SyntaxError:
                    pass

            # Multi-language / fallback caller scan
            in_try_block = "try" in c_chunk.raw_code and "catch" in c_chunk.raw_code
            call_pat = re.compile(rf"\b{re.escape(short_sym)}\s*\(")
            for offset, line_txt in enumerate(c_chunk.raw_code.splitlines()):
                stripped = line_txt.strip()
                if stripped.startswith(("#", "//", "/*", "*", "def ", "async def ", "function ")):
                    continue
                if call_pat.search(line_txt):
                    callers.append(
                        CallerInfo(
                            caller_symbol=c_chunk.scope or c_chunk.file_path,
                            file_path=c_chunk.file_path,
                            line=c_chunk.start_line + offset,
                            in_try=in_try_block,
                            chunk_id=c_chunk.chunk_id,
                        )
                    )

        return callers

    @classmethod
    def inspect_python_ast(
        cls,
        source_text: str,
        symbol_name: str,
        file_path: str = "",
        vector_store: Optional[VectorStore] = None,
        line_offset: int = 0,
    ) -> Optional[BranchInspectionResult]:
        """Deterministically inspects a Python function/method/class AST + RAM Call-Graph."""
        try:
            tree = ast.parse(source_text)
        except SyntaxError:
            return None

        short_target = symbol_name.split(".")[-1]
        parent_target = symbol_name.split(".")[0] if "." in symbol_name else ""
        target_node: Optional[ast.AST] = None

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == short_target:
                    target_node = node
                    break

        # If target_node wasn't found by exact name, but we are inspecting a single-function chunk, inspect the first function
        if target_node is None:
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    target_node = node
                    break

        if target_node is None:
            return None

        start_l = line_offset + getattr(target_node, "lineno", 1)
        end_l = line_offset + getattr(target_node, "end_lineno", start_l)
        result = BranchInspectionResult(
            symbol_name=symbol_name or getattr(target_node, "name", "unknown"),
            file_path=file_path,
            start_line=start_l,
            end_line=end_l,
        )
        seen_hops: Set[str] = set()

        def _walk_cfg(node: ast.AST, in_loop: bool = False, in_try: bool = False):
            lineno = line_offset + getattr(node, "lineno", 1)

            # 1. Conditional branches & missing else/fallthrough detection
            if isinstance(node, ast.If):
                try:
                    cond_str = ast.unparse(node.test).strip()
                except Exception:
                    cond_str = "..."
                result.branches.append(f"L{lineno}: if ({cond_str})")

                has_else = bool(node.orelse)
                if not has_else and not cls._block_has_terminal_exit(node.body):
                    result.missing_else.append(f"L{lineno}: if ({cond_str}) has no else/fallthrough guard")

            # 2. Try / Except analysis (correctly keeping in_try=True only for try.body!)
            if isinstance(node, ast.Try):
                for b_stmt in node.body:
                    _walk_cfg(b_stmt, in_loop=in_loop, in_try=True)
                for handler in node.handlers:
                    h_line = line_offset + getattr(handler, "lineno", lineno)
                    if handler.type is None:
                        result.error_handling.append(f"L{h_line}: bare 'except:' catches BaseException/SystemExit")
                    elif isinstance(handler.type, ast.Name) and handler.type.id in ("Exception", "BaseException"):
                        if len(handler.body) == 1 and isinstance(handler.body[0], ast.Pass):
                            pass  # Handled below as swallowed exception
                    # Check swallowed exception body ('pass' or '...')
                    if len(handler.body) == 1:
                        only_stmt = handler.body[0]
                        if isinstance(only_stmt, ast.Pass) or (
                            isinstance(only_stmt, ast.Expr)
                            and isinstance(getattr(only_stmt, "value", None), ast.Constant)
                            and getattr(only_stmt.value, "value", None) is Ellipsis
                        ):
                            result.error_handling.append(f"L{h_line}: swallowed exception ('except: pass/...')")
                    for h_stmt in handler.body:
                        _walk_cfg(h_stmt, in_loop=in_loop, in_try=in_try)
                for o_stmt in node.orelse + node.finalbody:
                    _walk_cfg(o_stmt, in_loop=in_loop, in_try=in_try)
                return

            # 3. Loop context tracking (for, async for, while, comprehensions)
            next_in_loop = in_loop or isinstance(
                node,
                (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
            )

            # 4. Call-site analysis (Direct & Cross-File Transitive N+1 + Unprotected I/O)
            if isinstance(node, ast.Call):
                call_name = cls._extract_call_name(node)
                if call_name:
                    io_chain, hop_chunk = cls._transitive_hits_io(call_name, vector_store)
                    if io_chain:
                        if next_in_loop:
                            msg = f"L{lineno}: loop calls I/O '{io_chain}' (potential N+1)"
                            if msg not in result.n_plus_one:
                                result.n_plus_one.append(msg)
                        if not in_try:
                            u_msg = f"L{lineno}: '{io_chain}' outside try/except"
                            if u_msg not in result.unprotected_io:
                                result.unprotected_io.append(u_msg)
                        if hop_chunk and hop_chunk.chunk_id not in seen_hops:
                            seen_hops.add(hop_chunk.chunk_id)
                            result.next_hop_chunks.append(
                                f"**Transitive I/O Target** `{hop_chunk.scope or call_name}` → `chunk:{hop_chunk.chunk_id}` (`{hop_chunk.file_path}` L{hop_chunk.start_line}-L{hop_chunk.end_line})"
                            )

            for child in ast.iter_child_nodes(node):
                _walk_cfg(child, in_loop=next_in_loop, in_try=in_try)

        _walk_cfg(target_node)

        # 5. Upstream caller contract check from RAM Call-Graph
        result.callers = cls._find_upstream_callers(short_target, file_path, vector_store)
        for unprot in result.unprotected_callers[:4]:
            if unprot.chunk_id not in seen_hops:
                seen_hops.add(unprot.chunk_id)
                result.next_hop_chunks.append(
                    f"**Unprotected Caller** `{unprot.caller_symbol}` at `{unprot.file_path}:L{unprot.line}` → `chunk:{unprot.chunk_id}`"
                )

        return result

    @classmethod
    def inspect_structural_code(
        cls,
        source_text: str,
        symbol_name: str,
        file_path: str = "",
        vector_store: Optional[VectorStore] = None,
        line_offset: int = 0,
    ) -> BranchInspectionResult:
        """Multi-language (TS/JS/Go/Rust/Java/C#) brace-aware CFG & Call-Graph risk inspector."""
        lines = source_text.splitlines()
        short_target = symbol_name.split(".")[-1]
        result = BranchInspectionResult(
            symbol_name=symbol_name,
            file_path=file_path,
            start_line=line_offset + 1,
            end_line=line_offset + max(1, len(lines)),
        )

        in_loop_depth = 0
        in_try_depth = 0
        brace_depth = 0
        loop_depths: List[int] = []
        try_depths: List[int] = []

        for idx, line in enumerate(lines, 1):
            real_line = line_offset + idx
            stripped = line.strip()
            if not stripped or stripped.startswith(("//", "/*", "*", "#")):
                continue

            open_b = stripped.count("{")
            close_b = stripped.count("}")

            if re.match(r"^if\s*\((.+)\)", stripped) or re.match(r"^if\s+([^{]+)\{", stripped):
                m = re.match(r"^if\s*\(?([^{)]+)\)?", stripped)
                cond = m.group(1).strip() if m else "..."
                result.branches.append(f"L{real_line}: if ({cond})")
                # Check if next few lines have else or early return
                window = "\n".join(lines[idx - 1 : min(len(lines), idx + 6)])
                if "else" not in window and "return " not in window and "throw " not in window:
                    result.missing_else.append(f"L{real_line}: if ({cond}) has no else/fallthrough guard")

            if re.search(r"\b(?:for|while)\s*\(|\.(?:forEach|map)\s*\(", stripped):
                loop_depths.append(brace_depth)

            if re.match(r"^try\b", stripped):
                try_depths.append(brace_depth)

            if re.search(r"\bcatch\s*\([^)]*\)\s*\{\s*\}", stripped):
                result.error_handling.append(f"L{real_line}: swallowed exception ('catch {{}}')")

            for call_m in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_.]*)\s*\(", stripped):
                cname = call_m.group(1)
                if cname in ("if", "for", "while", "switch", "catch", "function", "return", short_target):
                    continue
                io_chain, _ = cls._transitive_hits_io(cname, vector_store)
                if io_chain:
                    if loop_depths:
                        result.n_plus_one.append(f"L{real_line}: loop calls I/O '{io_chain}' (potential N+1)")
                    if not try_depths:
                        result.unprotected_io.append(f"L{real_line}: '{io_chain}' outside try/catch")

            brace_depth = max(0, brace_depth + open_b - close_b)
            while loop_depths and brace_depth <= loop_depths[-1]:
                loop_depths.pop()
            while try_depths and brace_depth <= try_depths[-1]:
                try_depths.pop()

        result.callers = cls._find_upstream_callers(short_target, file_path, vector_store)
        return result

    @classmethod
    def inspect(
        cls,
        source_text: str,
        symbol_name: str,
        file_path: str = "",
        language: str = "python",
        vector_store: Optional[VectorStore] = None,
        line_offset: int = 0,
    ) -> BranchInspectionResult:
        """Main entrypoint: inspects Python via AST or non-Python via structural CFG + RAM Call-Graph."""
        if language == "python" or file_path.endswith((".py", ".pyw")):
            py_res = cls.inspect_python_ast(
                source_text=source_text,
                symbol_name=symbol_name,
                file_path=file_path,
                vector_store=vector_store,
                line_offset=line_offset,
            )
            if py_res is not None:
                return py_res
        return cls.inspect_structural_code(
            source_text=source_text,
            symbol_name=symbol_name,
            file_path=file_path,
            vector_store=vector_store,
            line_offset=line_offset,
        )

    @classmethod
    def summarize_chunk_risks(
        cls,
        chunk: CodeChunk,
        vector_store: Optional[VectorStore] = None,
    ) -> str:
        """
        Computes the compact 1-2 line `[RISKS: ...]` banner for a CodeChunk in ~1ms
        to embed directly inside top-ranked Hybrid RAG search results.
        """
        if not chunk or not chunk.raw_code.strip() or chunk.language in ("markdown", "rst", "json", "yaml", "toml", "text"):
            return ""
        primary_sym = chunk.symbols[0] if chunk.symbols else chunk.scope
        res = cls.inspect(
            source_text=chunk.raw_code,
            symbol_name=primary_sym,
            file_path=chunk.file_path,
            language=chunk.language,
            vector_store=vector_store,
            line_offset=max(0, chunk.start_line - 1),
        )
        return res.format_inline_risk_banner()
