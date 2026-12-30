use crate::graph_store::GraphStore;
use crate::models::CodeChunk;
use regex::Regex;
use std::collections::{HashSet, VecDeque};
use std::sync::OnceLock;

fn sig_params_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:async\s+)?(?:def|fn|function|func)\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:<[^>]*>)?\s*\(([^)]*)\)")
            .unwrap()
    })
}

fn db_write_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\.(?:save|create|update|delete|bulk_create|bulk_update|commit|insert|upsert)\s*\(|\b(?:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM)\b")
            .unwrap()
    })
}

fn db_read_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\.(?:execute|query|filter|fetchone|fetchall|select_related|prefetch_related|objects\.get|objects\.all)\s*\(|\bSELECT\s+.+\s+FROM\b")
            .unwrap()
    })
}

fn http_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(?:requests\.(?:get|post|put|patch|delete|request)|httpx\.(?:get|post|put|delete|request)|fetch|axios\.(?:get|post|put|delete)|ureq::(?:get|post)|urlopen)\s*\(")
            .unwrap()
    })
}

fn file_io_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(?:std::fs::(?:read|write|remove)|fs::(?:read|write)|open|read_text|write_text|fs\.readFile|fs\.writeFile|send_file)\s*\(")
            .unwrap()
    })
}

fn event_emit_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\.(?:emit|publish|delay|apply_async)\s*\(|\b(?:send_mail|post_webhook|dispatch_event)\s*\(")
            .unwrap()
    })
}

fn entrypoint_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"@(?:app|router|api_view|csrf_exempt|action|Get|Post|Put|Delete|Patch)|pub\s+async\s+fn\s+handle")
            .unwrap()
    })
}

fn classify_side_effects(code: &str) -> Vec<&'static str> {
    let mut tags = Vec::new();
    if db_write_regex().is_match(code) {
        tags.push("DB_WRITE");
    }
    if db_read_regex().is_match(code) {
        tags.push("DB_READ");
    }
    if http_call_regex().is_match(code) {
        tags.push("HTTP_CALL");
    }
    if file_io_regex().is_match(code) {
        tags.push("FILE_IO");
    }
    if event_emit_regex().is_match(code) {
        tags.push("EVENT_EMIT");
    }
    tags
}

fn is_async_chunk(chunk: &CodeChunk) -> bool {
    let header = chunk
        .signatures
        .first()
        .map(|s| s.as_str())
        .unwrap_or_else(|| chunk.raw_code.lines().next().unwrap_or(""));
    let t = header.trim();
    t.starts_with("async def ")
        || t.contains("async fn ")
        || t.contains("async function ")
        || t.starts_with("export async ")
}

/// Returns `(min_required, max_positional, has_varargs)` for a function signature.
fn parse_arity(chunk: &CodeChunk) -> Option<(usize, usize, bool)> {
    let header = if !chunk.signatures.is_empty() {
        chunk.signatures.join(" ")
    } else {
        chunk.raw_code.lines().take(5).collect::<Vec<_>>().join(" ")
    };
    let cap = sig_params_regex().captures(&header)?;
    let raw = cap[1].trim();
    if raw.is_empty() {
        return Some((0, 0, false));
    }

    let mut min_req = 0usize;
    let mut max_pos = 0usize;
    let mut has_varargs = false;

    for part in raw.split(',') {
        let p = part.trim();
        if p.is_empty() || p == "/" || p == "*" {
            continue;
        }
        let clean_name = p
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        if matches!(clean_name, "self" | "cls" | "this") {
            continue;
        }
        if p.starts_with('*') || p.starts_with("...") {
            has_varargs = true;
            continue;
        }
        max_pos += 1;
        if !p.contains('=') && !p.contains('?') {
            min_req += 1;
        }
    }
    Some((min_req, max_pos, has_varargs))
}

/// Counts top-level comma-separated arguments inside a single-line call `sym(...)`.
fn count_call_args_on_line(line: &str, sym: &str) -> Option<(usize, bool)> {
    let needle = format!("{}(", sym);
    let idx = line.find(&needle)?;
    let rest = &line[idx + needle.len()..];
    let mut depth = 1i32;
    let mut end_idx = None;
    for (i, ch) in rest.char_indices() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                depth -= 1;
                if depth == 0 {
                    end_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let inside = rest[..end_idx?].trim();
    if inside.is_empty() {
        return Some((0, false));
    }
    // Skip splats (*args / **kwargs / ...spread)
    if inside.contains('*') || inside.contains("...") {
        return Some((0, true));
    }
    let mut count = 1usize;
    let mut nested = 0i32;
    let mut in_quote: Option<char> = None;
    for ch in inside.chars() {
        if let Some(q) = in_quote {
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_quote = Some(ch),
            '(' | '[' | '{' => nested += 1,
            ')' | ']' | '}' => nested -= 1,
            ',' if nested == 0 => count += 1,
            _ => {}
        }
    }
    Some((count, false))
}

/// Runs the Pre-Test X-Ray End-to-End Flow, Contract & Blast-Radius Simulator in pure RAM.
pub fn run_flow_xray(
    graph: &GraphStore,
    symbol_name: &str,
    file_path: Option<&str>,
    max_depth: usize,
    char_budget: usize,
) -> String {
    let depth_limit = max_depth.clamp(1, 6);
    let (exact, partial) = graph.lookup_symbol_chunks(symbol_name);
    let mut candidates: Vec<&CodeChunk> = if !exact.is_empty() { exact } else { partial };
    if let Some(fp) = file_path.filter(|s| !s.trim().is_empty()) {
        let norm_fp = fp.replace('\\', "/").to_ascii_lowercase();
        let narrowed: Vec<&CodeChunk> = candidates
            .iter()
            .copied()
            .filter(|c| {
                c.file_path
                    .replace('\\', "/")
                    .to_ascii_lowercase()
                    .contains(&norm_fp)
            })
            .collect();
        if !narrowed.is_empty() {
            candidates = narrowed;
        }
    }

    let Some(root) = candidates.first().copied() else {
        return format!(
            "### X-Ray Flow Simulator: `{}`\n\nSymbol `{}` not found in RAM index. Run `codebase_rag_search` to confirm its exact name.",
            symbol_name, symbol_name
        );
    };

    let short_sym = symbol_name
        .rsplit_once('.')
        .map(|(_, s)| s)
        .unwrap_or(symbol_name);
    let root_is_async = is_async_chunk(root);
    let root_arity = parse_arity(root);
    let root_can_return_none = root.raw_code.contains("return None")
        || root.raw_code.contains("-> Optional[")
        || root.raw_code.contains("-> Option<");
    let root_can_throw = root.raw_code.contains("raise ")
        || root.raw_code.contains("throw ")
        || root.raw_code.contains("Result<");

    // 1. FORWARD FLOW BFS (Entrypoint -> Callees -> Terminal Side Effects)
    let mut fwd_nodes: Vec<(usize, String, &CodeChunk, Vec<&'static str>)> = Vec::new();
    let mut fwd_visited: HashSet<String> = HashSet::new();
    let mut fwd_queue: VecDeque<(usize, String, &CodeChunk)> = VecDeque::new();
    fwd_visited.insert(root.chunk_id.clone());
    fwd_queue.push_back((0, short_sym.to_string(), root));

    let mut flow_issues: Vec<String> = Vec::new();
    let mut terminal_sinks: Vec<String> = Vec::new();

    while let Some((depth, via_edge, chunk)) = fwd_queue.pop_front() {
        let effects = classify_side_effects(&chunk.raw_code);
        if !effects.is_empty() {
            terminal_sinks.push(format!(
                "`{}` ({}:L{}) → **[{}]**",
                if chunk.scope.is_empty() {
                    &chunk.chunk_id
                } else {
                    &chunk.scope
                },
                chunk.file_path,
                chunk.start_line,
                effects.join(", ")
            ));
        }

        // Check missing timeout on HTTP calls along the forward path
        if effects.contains(&"HTTP_CALL") && !chunk.raw_code.contains("timeout") {
            flow_issues.push(format!(
                "⚠️ **Missing HTTP Timeout** at `{}:L{}` (`{}`) — external HTTP call without `timeout=` can hang workers",
                chunk.file_path, chunk.start_line, chunk.scope
            ));
        }

        fwd_nodes.push((depth, via_edge, chunk, effects));
        if depth >= depth_limit || fwd_nodes.len() >= 18 {
            continue;
        }

        for call in &chunk.calls {
            let low = call.to_ascii_lowercase();
            let Some(targets) = graph.symbol_to_indices.get(&low) else {
                continue;
            };
            if targets.len() > 4 {
                continue;
            }
            for &ti in targets {
                let target = &graph.chunks[ti];
                if target.file_path.to_ascii_lowercase().contains("test") {
                    continue;
                }
                if fwd_visited.insert(target.chunk_id.clone()) {
                    fwd_queue.push_back((depth + 1, call.clone(), target));
                }
            }
        }
    }

    // 2. REVERSE BLAST-RADIUS BFS (Upstream Callers -> API Endpoints + Affected Tests)
    let mut rev_callers: Vec<(usize, String, &CodeChunk, bool)> = Vec::new();
    let mut affected_tests: Vec<(String, String, usize)> = Vec::new();
    let mut seen_tests: HashSet<String> = HashSet::new();
    let mut rev_visited: HashSet<String> = HashSet::new();
    let mut rev_queue: VecDeque<(usize, String, &CodeChunk)> = VecDeque::new();
    rev_visited.insert(root.chunk_id.clone());
    rev_queue.push_back((0, short_sym.to_string(), root));

    while let Some((depth, sym_used, chunk)) = rev_queue.pop_front() {
        if depth >= depth_limit || rev_callers.len() >= 18 {
            continue;
        }
        for sym in &chunk.symbols {
            let short = sym.rsplit_once('.').map(|(_, s)| s).unwrap_or(sym);
            let low = short.to_ascii_lowercase();
            let Some(caller_indices) = graph.call_to_indices.get(&low) else {
                continue;
            };
            for &ci in caller_indices.iter().take(20) {
                let caller = &graph.chunks[ci];
                if caller.chunk_id == chunk.chunk_id {
                    continue;
                }
                let is_test = caller.file_path.to_ascii_lowercase().contains("test")
                    || caller.scope.to_ascii_lowercase().contains("test");
                if is_test {
                    let key = format!("{}:{}", caller.file_path, caller.scope);
                    if seen_tests.insert(key) {
                        affected_tests.push((
                            caller.file_path.clone(),
                            caller.scope.clone(),
                            caller.start_line,
                        ));
                    }
                    continue;
                }

                // Direct caller contract checks (depth == 0 -> calling `root` directly!)
                if depth == 0 {
                    check_direct_caller_contracts(
                        caller,
                        short_sym,
                        root_is_async,
                        root_arity,
                        root_can_return_none,
                        root_can_throw,
                        &mut flow_issues,
                    );
                }

                if rev_visited.insert(caller.chunk_id.clone()) {
                    let is_entry = entrypoint_regex().is_match(&caller.raw_code);
                    rev_callers.push((depth + 1, sym_used.clone(), caller, is_entry));
                    rev_queue.push_back((depth + 1, short.to_string(), caller));
                }
            }
        }
    }

    // Format concise, high-signal X-Ray report under inline char budget
    let arity_label = match root_arity {
        Some((min_r, max_p, true)) => format!("{}+ args (varargs)", min_r.max(max_p.min(min_r))),
        Some((min_r, max_p, false)) if min_r == max_p => format!("{} arg(s)", min_r),
        Some((min_r, max_p, false)) => format!("{}..={} args", min_r, max_p),
        None => "unknown".to_string(),
    };

    let mut out = format!(
        "### 🩻 Pre-Test X-Ray Flow & Blast-Radius Simulator: `{}`\n\n- **Target:** `{}` (L{}-L{}) `{}` | `async={}` | Arity: `{}` | Nullable: `{}` | Can Raise/Err: `{}`\n- **Forward Nodes Traced:** {} | **Terminal Side-Effects:** {} | **Upstream Blast Radius:** {} caller(s) | **Static Contract Issues:** {}\n",
        short_sym,
        root.file_path,
        root.start_line,
        root.end_line,
        root.scope,
        root_is_async,
        arity_label,
        root_can_return_none,
        root_can_throw,
        fwd_nodes.len(),
        terminal_sinks.len(),
        rev_callers.len(),
        flow_issues.len()
    );

    if !flow_issues.is_empty() {
        out.push_str("\n#### 🚨 Static Flow & Contract Issues (Caught Before Running Tests!)\n");
        for issue in flow_issues.iter().take(10) {
            let line = format!("- {}\n", issue);
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    } else {
        out.push_str("\n- ✅ **0 static contract mismatches** (arity, `await`, null/error propagation, HTTP timeouts).\n");
    }

    out.push_str("\n#### ➡️ Forward Execution & Data-Flow Map (Where Data Ends Up)\n");
    for (depth, edge, chunk, effects) in fwd_nodes.iter().take(14) {
        let indent = "  ".repeat(*depth);
        let eff_str = if effects.is_empty() {
            String::new()
        } else {
            format!(" → **[{}]**", effects.join(", "))
        };
        let line = format!(
            "{}- `L{}` `{}` (`{}` via `{}`){}\n",
            indent, chunk.start_line, chunk.scope, chunk.file_path, edge, eff_str
        );
        if out.len() + line.len() > char_budget {
            break;
        }
        out.push_str(&line);
    }

    if !rev_callers.is_empty() {
        out.push_str("\n#### 💥 Upstream Blast Radius (Callers Impacted by Changes)\n");
        for (depth, _edge, caller, is_entry) in rev_callers.iter().take(10) {
            let badge = if *is_entry { " **[ENTRYPOINT]**" } else { "" };
            let line = format!(
                "- [Hop {}]{} `{}` at `{}:L{}` (`chunk:{}`)\n",
                depth, badge, caller.scope, caller.file_path, caller.start_line, caller.chunk_id
            );
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if !affected_tests.is_empty() {
        out.push_str("\n#### 🧪 Impacted Existing Tests (Run These Next)\n");
        for (fp, scope, ln) in affected_tests.iter().take(8) {
            let line = format!("- `{}:L{}` (`{}`)\n", fp, ln, scope);
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    out
}

fn check_direct_caller_contracts(
    caller: &CodeChunk,
    sym: &str,
    root_is_async: bool,
    root_arity: Option<(usize, usize, bool)>,
    root_can_return_none: bool,
    root_can_throw: bool,
    issues: &mut Vec<String>,
) {
    let needle = format!("{}(", sym);
    let has_try = caller.raw_code.contains("try:")
        || caller.raw_code.contains("try {")
        || caller.raw_code.contains("match ")
        || caller.raw_code.contains('?');
    let has_null_check = caller.raw_code.contains("is None")
        || caller.raw_code.contains("is not None")
        || caller.raw_code.contains("if let Some")
        || caller.raw_code.contains("?.")
        || caller.raw_code.contains("!= null")
        || caller.raw_code.contains("!== null")
        || caller.raw_code.contains("unwrap_or");

    for (offset, line) in caller.raw_code.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') || trimmed.starts_with("//") || !trimmed.contains(&needle) {
            continue;
        }
        let line_no = caller.start_line + offset;

        // 1. Missing `await` check on async functions
        if root_is_async
            && !trimmed.contains("await ")
            && !trimmed.contains(".await")
            && !trimmed.contains("create_task")
            && !trimmed.contains("gather(")
            && !trimmed.contains("spawn(")
        {
            issues.push(format!(
                "❌ **Missing `await`** at `{}:L{}` (`{}`) — calling async `{}` without `await`",
                caller.file_path, line_no, caller.scope, sym
            ));
        }

        // 2. Arity / Signature Mismatch check
        if let (Some((min_req, max_pos, has_varargs)), Some((passed, is_splat))) =
            (root_arity, count_call_args_on_line(trimmed, sym))
        {
            if !is_splat && (passed < min_req || (!has_varargs && passed > max_pos)) {
                issues.push(format!(
                    "❌ **Signature / Arity Mismatch** at `{}:L{}` (`{}`) — passes {} arg(s) to `{}` (expects {}..={})",
                    caller.file_path, line_no, caller.scope, passed, sym, min_req, max_pos
                ));
            }
        }

        // 3. Unchecked Nullable return / Unprotected Exception propagation
        if root_can_return_none && !has_null_check && issues.len() < 10 {
            issues.push(format!(
                "⚠️ **Unchecked Nullable Return** at `{}:L{}` (`{}`) — `{}` can return `None`/`Option`, but caller has no null/None guard",
                caller.file_path, line_no, caller.scope, sym
            ));
        } else if root_can_throw && !has_try && issues.len() < 10 {
            issues.push(format!(
                "⚠️ **Unprotected Error Propagation** at `{}:L{}` (`{}`) — `{}` can raise/Err, but caller lacks `try/except` or `?`",
                caller.file_path, line_no, caller.scope, sym
            ));
        }
        break;
    }
}
