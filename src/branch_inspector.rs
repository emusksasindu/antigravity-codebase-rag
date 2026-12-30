use crate::graph_store::GraphStore;
use crate::models::CodeChunk;
use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;

fn io_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b((?:[A-Za-z_][A-Za-z0-9_]*\.)*(?:execute|query|fetch|fetchone|fetchall|commit|rollback|insert|update|delete|save|select|find_one|find_many|get|post|put|patch|request|urlopen|read_text|write_text|read_bytes|write_bytes|open|send|recv|connect))\s*\("
        )
        .unwrap()
    })
}

fn any_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(").unwrap())
}

#[derive(Debug, Clone)]
pub struct CallerInfo {
    pub file_path: String,
    pub line: usize,
    pub scope: String,
    pub chunk_id: String,
    pub protected_by_try: bool,
}

#[derive(Debug, Clone, Default)]
pub struct BranchInspectionResult {
    pub symbol_name: String,
    pub file_path: String,
    pub n_plus_one_risks: Vec<String>,
    pub missing_else_risks: Vec<String>,
    pub swallowed_exception_risks: Vec<String>,
    pub unprotected_io_risks: Vec<String>,
    pub callers: Vec<CallerInfo>,
}

impl BranchInspectionResult {
    pub fn unprotected_callers(&self) -> Vec<&CallerInfo> {
        self.callers
            .iter()
            .filter(|c| !c.protected_by_try)
            .collect()
    }

    pub fn has_risks(&self) -> bool {
        !self.n_plus_one_risks.is_empty()
            || !self.missing_else_risks.is_empty()
            || !self.swallowed_exception_risks.is_empty()
            || !self.unprotected_io_risks.is_empty()
            || !self.unprotected_callers().is_empty()
    }

    pub fn format_inline_risk_banner(&self) -> String {
        if !self.has_risks() {
            return String::new();
        }
        let mut parts = Vec::new();
        if let Some(first) = self.n_plus_one_risks.first() {
            parts.push(format!("N+1 Loop I/O: {}", first));
        }
        if let Some(first) = self.swallowed_exception_risks.first() {
            parts.push(format!("Swallowed Exception: {}", first));
        }
        if let Some(first) = self.unprotected_io_risks.first() {
            parts.push(format!("Unprotected I/O: {}", first));
        }
        if !self.missing_else_risks.is_empty() {
            parts.push(format!(
                "{} branch(es) without else/guard",
                self.missing_else_risks.len()
            ));
        }
        let unprot = self.unprotected_callers();
        if !unprot.is_empty() {
            let preview: Vec<String> = unprot
                .iter()
                .take(3)
                .map(|c| format!("{}:L{}", c.file_path, c.line))
                .collect();
            parts.push(format!(
                "{} caller(s) without try/except: {}",
                unprot.len(),
                preview.join(", ")
            ));
        }
        format!("⚠️ `[RISKS: {}]`", parts.join(" | "))
    }

    pub fn format_report(&self) -> String {
        let mut out = format!(
            "### Deterministic AST & Call-Graph Branch Inspection: `{}` ({})\n",
            self.symbol_name, self.file_path
        );
        if !self.has_risks() {
            out.push_str("\n- ✅ No N+1 loop I/O, swallowed exceptions, missing else guards, or unprotected caller contracts detected.\n");
            return out;
        }
        if !self.n_plus_one_risks.is_empty() {
            out.push_str("\n#### 1. N+1 / Loop I/O Risks\n");
            for r in &self.n_plus_one_risks {
                out.push_str(&format!("- ⚠️ {}\n", r));
            }
        }
        if !self.swallowed_exception_risks.is_empty() {
            out.push_str("\n#### 2. Bare / Swallowed Exceptions\n");
            for r in &self.swallowed_exception_risks {
                out.push_str(&format!("- ⚠️ {}\n", r));
            }
        }
        if !self.unprotected_io_risks.is_empty() {
            out.push_str("\n#### 3. Unprotected External I/O Calls\n");
            for r in &self.unprotected_io_risks {
                out.push_str(&format!("- ⚠️ {}\n", r));
            }
        }
        if !self.missing_else_risks.is_empty() {
            out.push_str("\n#### 4. Missing `else` / Fallthrough Guards\n");
            for r in &self.missing_else_risks {
                out.push_str(&format!("- ⚠️ {}\n", r));
            }
        }
        let unprot = self.unprotected_callers();
        if !unprot.is_empty() {
            out.push_str("\n#### 5. Upstream Caller Contract Risks\n");
            for c in unprot.iter().take(10) {
                out.push_str(&format!(
                    "- ⚠️ `{}` at `{}:L{}` calls `{}` without try/except → `chunk:{}`\n",
                    c.scope, c.file_path, c.line, self.symbol_name, c.chunk_id
                ));
            }
        }
        out
    }
}

pub struct BranchInspector;

impl BranchInspector {
    fn transitive_hits_io(
        call_name: &str,
        graph: &GraphStore,
        depth: usize,
        visited: &mut HashSet<String>,
    ) -> Option<String> {
        if depth > 3 {
            return None;
        }
        let low = call_name.to_ascii_lowercase();
        if !visited.insert(low.clone()) {
            return None;
        }
        let indices = graph.symbol_to_indices.get(&low)?;
        for &idx in indices.iter().take(3) {
            let chunk = &graph.chunks[idx];
            if let Some(m) = io_call_regex()
                .captures(&chunk.raw_code)
                .and_then(|c| c.get(1))
            {
                return Some(format!(
                    "{} -> {} ({}:L{})",
                    call_name,
                    m.as_str(),
                    chunk.file_path,
                    chunk.start_line
                ));
            }
            for inner in &chunk.calls {
                if let Some(chain) = Self::transitive_hits_io(inner, graph, depth + 1, visited) {
                    return Some(format!("{} -> {}", call_name, chain));
                }
            }
        }
        None
    }

    fn find_upstream_callers(
        symbol_name: &str,
        defining_file: &str,
        graph: &GraphStore,
    ) -> Vec<CallerInfo> {
        let short = symbol_name
            .rsplit_once('.')
            .map(|(_, s)| s)
            .unwrap_or(symbol_name);
        let low = short.to_ascii_lowercase();
        let mut callers = Vec::new();
        let Some(indices) = graph.call_to_indices.get(&low) else {
            return callers;
        };

        for &idx in indices.iter().take(25) {
            let c = &graph.chunks[idx];
            if c.file_path == defining_file
                && c.symbols
                    .iter()
                    .any(|s| s.eq_ignore_ascii_case(symbol_name))
            {
                continue;
            }
            let mut in_try = false;
            let mut call_line = c.start_line;
            for (offset, line) in c.raw_code.lines().enumerate() {
                let t = line.trim();
                if t.starts_with("try:") || t.starts_with("try ") || t.starts_with("try{") {
                    in_try = true;
                }
                if line.contains(short) && line.contains('(') {
                    call_line = c.start_line + offset;
                    break;
                }
            }
            callers.push(CallerInfo {
                file_path: c.file_path.clone(),
                line: call_line,
                scope: if c.scope.is_empty() {
                    "module".to_string()
                } else {
                    c.scope.clone()
                },
                chunk_id: c.chunk_id.clone(),
                protected_by_try: in_try,
            });
        }
        callers
    }

    pub fn inspect(
        source_text: &str,
        symbol_name: &str,
        file_path: &str,
        graph: Option<&GraphStore>,
        line_offset: usize,
    ) -> BranchInspectionResult {
        let mut res = BranchInspectionResult {
            symbol_name: symbol_name.to_string(),
            file_path: file_path.to_string(),
            ..Default::default()
        };

        let lines: Vec<&str> = source_text.lines().collect();
        let mut loop_indent: Option<usize> = None;
        let mut try_indent: Option<usize> = None;

        for (i, line) in lines.iter().enumerate() {
            let line_no = line_offset + i + 1;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("//") {
                continue;
            }
            let indent = line.len() - line.trim_start().len();

            if let Some(li) = loop_indent {
                if indent <= li && !trimmed.starts_with('}') {
                    loop_indent = None;
                }
            }
            if let Some(ti) = try_indent {
                if indent <= ti
                    && !trimmed.starts_with("except")
                    && !trimmed.starts_with("catch")
                    && !trimmed.starts_with("finally")
                    && !trimmed.starts_with('}')
                {
                    try_indent = None;
                }
            }

            if trimmed.starts_with("for ")
                || trimmed.starts_with("async for ")
                || trimmed.starts_with("while ")
                || trimmed.starts_with("loop ")
            {
                loop_indent = Some(indent);
            }

            if trimmed.starts_with("try:") || trimmed.starts_with("try ") || trimmed == "try {" {
                try_indent = Some(indent);
            }

            // Detect bare / swallowed exceptions
            if trimmed == "except:" || trimmed.starts_with("except Exception:") {
                if let Some(next_line) = lines.get(i + 1) {
                    let nt = next_line.trim();
                    if nt == "pass" || nt == "..." || nt == "return None" {
                        res.swallowed_exception_risks
                            .push(format!("L{}: `{}` followed by `{}`", line_no, trimmed, nt));
                    }
                }
            } else if trimmed.contains("catch") && trimmed.contains("{}") {
                res.swallowed_exception_risks
                    .push(format!("L{}: empty catch block `{}`", line_no, trimmed));
            }

            // Detect missing else on non-guard `if` statements
            if trimmed.starts_with("if ") && (trimmed.ends_with(':') || trimmed.ends_with('{')) {
                let mut has_else = false;
                let mut has_early_exit = false;
                for next in lines.iter().skip(i + 1).take(12) {
                    let nt = next.trim();
                    if nt.is_empty() {
                        continue;
                    }
                    let nindent = next.len() - next.trim_start().len();
                    if nindent > indent
                        && (nt.starts_with("return")
                            || nt.starts_with("raise ")
                            || nt.starts_with("throw ")
                            || nt.starts_with("continue")
                            || nt.starts_with("break"))
                    {
                        has_early_exit = true;
                    }
                    if nindent == indent
                        && (nt.starts_with("else")
                            || nt.starts_with("elif ")
                            || nt.starts_with("} else"))
                    {
                        has_else = true;
                        break;
                    }
                    if nindent < indent {
                        break;
                    }
                }
                if !has_else && !has_early_exit && res.missing_else_risks.len() < 3 {
                    let preview: String = trimmed.chars().take(60).collect();
                    res.missing_else_risks.push(format!(
                        "L{}: `{}` has no else/early-return guard",
                        line_no, preview
                    ));
                }
            }

            // Detect direct or transitive I/O inside loops & unprotected I/O
            if let Some(cap) = io_call_regex().captures(trimmed) {
                let call = cap.get(1).map(|m| m.as_str()).unwrap_or("io_call");
                if loop_indent.is_some() && res.n_plus_one_risks.len() < 3 {
                    res.n_plus_one_risks
                        .push(format!("L{}: `{}` inside loop", line_no, call));
                } else if try_indent.is_none() && res.unprotected_io_risks.len() < 2 {
                    res.unprotected_io_risks
                        .push(format!("L{}: `{}` outside try/except", line_no, call));
                }
            } else if loop_indent.is_some() && res.n_plus_one_risks.len() < 3 {
                if let Some(g) = graph {
                    for cap in any_call_regex().captures_iter(trimmed) {
                        if let Some(m) = cap.get(1) {
                            let mut visited = HashSet::new();
                            if let Some(chain) =
                                Self::transitive_hits_io(m.as_str(), g, 0, &mut visited)
                            {
                                res.n_plus_one_risks
                                    .push(format!("L{}: transitive loop I/O `{}`", line_no, chain));
                                break;
                            }
                        }
                    }
                }
            }
        }

        if let Some(g) = graph {
            res.callers = Self::find_upstream_callers(symbol_name, file_path, g);
        }

        res
    }

    pub fn summarize_chunk_risks(chunk: &CodeChunk, graph: &GraphStore) -> String {
        let sym = chunk
            .symbols
            .first()
            .map(|s| s.as_str())
            .unwrap_or(chunk.scope.as_str());
        if sym.is_empty() || sym == "module" {
            return String::new();
        }
        let res = Self::inspect(
            &chunk.raw_code,
            sym,
            &chunk.file_path,
            Some(graph),
            chunk.start_line.saturating_sub(1),
        );
        res.format_inline_risk_banner()
    }
}
