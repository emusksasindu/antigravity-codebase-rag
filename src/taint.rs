use crate::graph_store::GraphStore;
use crate::models::CodeChunk;
use rayon::prelude::*;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const MAX_TAINT_HOPS: usize = 4;

#[derive(Debug, Clone)]
pub struct TaintStep {
    pub kind: &'static str, // "SOURCE" | "PROPAGATE" | "CALL" | "SINK"
    pub file_path: String,
    pub line: usize,
    pub scope: String,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct TaintFlow {
    pub severity: &'static str,
    pub vuln_type: &'static str,
    pub hops: usize,
    pub steps: Vec<TaintStep>,
}

fn source_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b(?:request\.(?:GET|POST|data|query_params|body|args|form|json|headers|cookies|FILES)|req\.(?:body|query|params|headers|cookies)|searchParams\.get|window\.location|document\.cookie|sys\.argv|input\s*\(|r\.URL\.Query|r\.FormValue|c\.(?:Query|Param|PostForm)\s*\(|std::env::args)",
        )
        .unwrap()
    })
}

fn assign_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:(?:let|const|var)\s+(?:mut\s+)?)?([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?(?::=|=)[^=](.+)$",
        )
        .unwrap()
    })
}

fn sanitizer_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b(?:int|float|bool|Number|parseInt|parseFloat|UUID|escape|bleach\.clean|DOMPurify\.sanitize|shlex\.quote|quote_plus|basename|file_name|sanitize_[A-Za-z0-9_]*|validate_[A-Za-z0-9_]*|clean_[A-Za-z0-9_]*)\s*\(|\.\s*parse::<(?:i|u|f)\d+|usize>",
        )
        .unwrap()
    })
}

fn call_with_args_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)").unwrap())
}

fn ident_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\b").unwrap())
}

fn param_list_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:def|fn|function|func)\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:<[^>]*>)?\s*\(([^)]*)\)",
        )
        .unwrap()
    })
}

fn sink_rules() -> &'static [(&'static str, &'static str, Regex)] {
    static RULES: OnceLock<Vec<(&'static str, &'static str, Regex)>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            (
                "CRITICAL",
                "SQL Injection (SQLI)",
                Regex::new(r"(?i)\.(?:execute|executemany|raw|extra|query)\s*\(|RawSQL\s*\(")
                    .unwrap(),
            ),
            (
                "CRITICAL",
                "Command Injection (CMDI)",
                Regex::new(
                    r"\b(?:os\.system|os\.popen|subprocess\.(?:run|Popen|call|check_output)|child_process\.exec|Command::new)\s*\(",
                )
                .unwrap(),
            ),
            (
                "CRITICAL",
                "Code Injection (RCE)",
                Regex::new(r"\b(?:eval|exec)\s*\(").unwrap(),
            ),
            (
                "HIGH",
                "Insecure Deserialization (DESER)",
                Regex::new(r"\b(?:pickle\.loads?|yaml\.load)\s*\(").unwrap(),
            ),
            (
                "HIGH",
                "Server-Side Request Forgery (SSRF)",
                Regex::new(
                    r"\b(?:requests\.(?:get|post|put|delete|request)|httpx\.(?:get|post|request)|urllib\.request\.urlopen|fetch|axios\.(?:get|post)|ureq::(?:get|post))\s*\(",
                )
                .unwrap(),
            ),
            (
                "HIGH",
                "Path Traversal (PATH_TRAVERSAL)",
                Regex::new(r"\b(?:open|send_file|fs::read|fs::write|fs\.readFile|fs\.writeFile)\s*\(")
                    .unwrap(),
            ),
            (
                "MEDIUM",
                "Cross-Site Scripting (XSS)",
                Regex::new(r"\b(?:mark_safe|dangerouslySetInnerHTML)\b|\.innerHTML\s*=").unwrap(),
            ),
        ]
    })
}

/// Checks if a SQL sink call is safely parameterized (e.g., `cursor.execute("SELECT ... %s", (var,))`).
/// Returns `true` when the first argument is a plain static string literal with NO f-string / format / `+`.
fn is_safe_parameterized_sql(line: &str, tainted_vars: &HashSet<String>) -> bool {
    let Some(pos) = line.find('(') else {
        return false;
    };
    let after = line[pos + 1..].trim();
    // If f-string, format!, %, or string `+` concatenation is present, it is NOT safely parameterized
    if after.starts_with("f\"")
        || after.starts_with("f'")
        || after.contains(".format(")
        || after.contains("format!(")
        || after.contains(" + ")
        || after.contains(" % ")
    {
        return false;
    }
    // Extract first argument before comma (if static string literal, check that tainted var isn't inside it)
    if let Some(quote) = after.chars().next().filter(|&c| c == '"' || c == '\'') {
        if let Some(end_q) = after[1..].find(quote) {
            let first_arg = &after[1..1 + end_q];
            let has_interp = tainted_vars
                .iter()
                .any(|v| first_arg.contains(&format!("{{{}}}", v)));
            return !has_interp;
        }
    }
    false
}

/// Extracts parameter names (excluding `self`/`cls`/`&self`/`&mut self`) from a function header.
fn extract_param_names(chunk: &CodeChunk) -> Vec<String> {
    let header_text = if !chunk.signatures.is_empty() {
        chunk.signatures.join(" ")
    } else {
        chunk.raw_code.lines().take(5).collect::<Vec<_>>().join(" ")
    };
    let Some(cap) = param_list_regex().captures(&header_text) else {
        return Vec::new();
    };
    let raw_params = &cap[1];
    let mut params = Vec::new();
    for part in raw_params.split(',') {
        let p = part
            .split('=')
            .next()
            .unwrap_or("")
            .split(':')
            .next()
            .unwrap_or("")
            .trim()
            .trim_start_matches(['*', '&'])
            .trim_start_matches("mut ")
            .trim();
        if p.is_empty() || matches!(p, "self" | "cls" | "this") {
            continue;
        }
        // In Go `a int`, take first token
        if let Some(name) = p.split_whitespace().next() {
            if !name.is_empty() {
                params.push(name.to_string());
            }
        }
    }
    params
}

fn line_uses_any_tainted(expr: &str, tainted: &HashSet<String>) -> Option<String> {
    for cap in ident_regex().captures_iter(expr) {
        let id = &cap[1];
        if tainted.contains(id) {
            return Some(id.to_string());
        }
    }
    None
}

/// Recursively traces tainted variables inside `chunk` and across up to `MAX_TAINT_HOPS`
/// cross-file function calls in `GraphStore`.
fn trace_chunk_taint(
    chunk: &CodeChunk,
    initial_tainted: HashMap<String, TaintStep>,
    graph: &GraphStore,
    depth: usize,
    visited_chunks: &mut HashSet<String>,
    chain_prefix: &[TaintStep],
    out_flows: &mut Vec<TaintFlow>,
) {
    if depth > MAX_TAINT_HOPS || out_flows.len() >= 12 {
        return;
    }
    if !visited_chunks.insert(chunk.chunk_id.clone()) {
        return;
    }

    let mut tainted_vars: HashSet<String> = initial_tainted.keys().cloned().collect();
    let mut var_origin: HashMap<String, TaintStep> = initial_tainted;

    let scope_name = if chunk.scope.is_empty() {
        chunk.chunk_id.clone()
    } else {
        chunk.scope.clone()
    };

    for (offset, line) in chunk.raw_code.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with('"')
            || trimmed.starts_with('\'')
            || trimmed.contains("Regex::new")
        {
            continue;
        }
        let line_no = chunk.start_line + offset;

        // 1. Detect new taint sources or intra-procedural variable propagation on assignments
        if let Some(cap) = assign_regex().captures(line) {
            let lhs = cap[1].to_string();
            let rhs = cap[2].trim();

            if sanitizer_regex().is_match(rhs) {
                // Explicitly sanitized -> clear taint on lhs
                tainted_vars.remove(&lhs);
                var_origin.remove(&lhs);
            } else if source_regex().is_match(rhs) {
                tainted_vars.insert(lhs.clone());
                var_origin.insert(
                    lhs,
                    TaintStep {
                        kind: "SOURCE",
                        file_path: chunk.file_path.clone(),
                        line: line_no,
                        scope: scope_name.clone(),
                        detail: trimmed.chars().take(110).collect(),
                    },
                );
            } else if let Some(src_var) = line_uses_any_tainted(rhs, &tainted_vars) {
                tainted_vars.insert(lhs.clone());
                if let Some(orig) = var_origin.get(&src_var).cloned() {
                    var_origin.insert(lhs, orig);
                }
            }
        }

        // Also catch inline direct source-to-sink on the same line (e.g. `cursor.execute(f"...{request.GET['id']}")`)
        let inline_source =
            source_regex().is_match(trimmed) && !sanitizer_regex().is_match(trimmed);
        let used_tainted = line_uses_any_tainted(trimmed, &tainted_vars);

        if used_tainted.is_none() && !inline_source {
            continue;
        }

        // 2. Check Security Sinks
        for (sev, vuln_type, re) in sink_rules() {
            if re.is_match(trimmed) {
                if *vuln_type == "SQL Injection (SQLI)"
                    && is_safe_parameterized_sql(trimmed, &tainted_vars)
                {
                    continue;
                }
                if *vuln_type == "Insecure Deserialization (DESER)"
                    && trimmed.contains("SafeLoader")
                {
                    continue;
                }
                if *vuln_type == "Command Injection (CMDI)"
                    && trimmed.contains("subprocess.")
                    && !trimmed.contains("shell=True")
                    && trimmed.contains('[')
                {
                    // Safe list-arg subprocess without shell=True
                    continue;
                }

                let mut steps = chain_prefix.to_vec();
                if steps.is_empty() {
                    if let Some(ref tv) = used_tainted {
                        if let Some(orig) = var_origin.get(tv) {
                            steps.push(orig.clone());
                        }
                    } else if inline_source {
                        steps.push(TaintStep {
                            kind: "SOURCE",
                            file_path: chunk.file_path.clone(),
                            line: line_no,
                            scope: scope_name.clone(),
                            detail: trimmed.chars().take(110).collect(),
                        });
                    }
                }
                steps.push(TaintStep {
                    kind: "SINK",
                    file_path: chunk.file_path.clone(),
                    line: line_no,
                    scope: scope_name.clone(),
                    detail: trimmed.chars().take(110).collect(),
                });

                out_flows.push(TaintFlow {
                    severity: sev,
                    vuln_type,
                    hops: depth + 1,
                    steps,
                });
                break;
            }
        }

        // 3. Inter-Procedural Cross-File Propagation: map tainted call args -> callee parameters
        if depth < MAX_TAINT_HOPS && !tainted_vars.is_empty() {
            for cap in call_with_args_regex().captures_iter(trimmed) {
                let callee_name = &cap[1];
                let raw_args = &cap[2];
                if sanitizer_regex().is_match(&format!("{}(", callee_name)) {
                    continue;
                }
                let args: Vec<&str> = raw_args.split(',').map(|a| a.trim()).collect();
                let mut tainted_arg_positions: Vec<(usize, String)> = Vec::new();
                for (pos, arg_expr) in args.iter().enumerate() {
                    if sanitizer_regex().is_match(arg_expr) {
                        continue;
                    }
                    if let Some(tv) = line_uses_any_tainted(arg_expr, &tainted_vars) {
                        tainted_arg_positions.push((pos, tv));
                    }
                }
                if tainted_arg_positions.is_empty() {
                    continue;
                }

                let low = callee_name.to_ascii_lowercase();
                let Some(target_indices) = graph.symbol_to_indices.get(&low) else {
                    continue;
                };
                // Skip ubiquitous hubs (> 4 definitions) to prevent noisy false positives
                if target_indices.len() > 4 {
                    continue;
                }

                for &ti in target_indices {
                    let target_chunk = &graph.chunks[ti];
                    if target_chunk.chunk_id == chunk.chunk_id
                        || target_chunk.file_path.to_ascii_lowercase().contains("test")
                    {
                        continue;
                    }
                    let params = extract_param_names(target_chunk);
                    let mut next_tainted: HashMap<String, TaintStep> = HashMap::new();
                    let mut mapped_param_names = Vec::new();

                    for (pos, tv) in &tainted_arg_positions {
                        if let Some(param_name) = params.get(*pos) {
                            let step = TaintStep {
                                kind: "CALL",
                                file_path: chunk.file_path.clone(),
                                line: line_no,
                                scope: scope_name.clone(),
                                detail: format!(
                                    "passes `{}` → `{}` (`{}:L{}`, param `{}`)",
                                    tv,
                                    callee_name,
                                    target_chunk.file_path,
                                    target_chunk.start_line,
                                    param_name
                                ),
                            };
                            next_tainted.insert(param_name.clone(), step);
                            mapped_param_names.push(param_name.clone());
                        }
                    }

                    if !next_tainted.is_empty() {
                        let mut next_chain = chain_prefix.to_vec();
                        if next_chain.is_empty() {
                            if let Some((_, first_tv)) = tainted_arg_positions.first() {
                                if let Some(orig) = var_origin.get(first_tv) {
                                    next_chain.push(orig.clone());
                                }
                            }
                        }
                        next_chain.push(TaintStep {
                            kind: "CALL",
                            file_path: chunk.file_path.clone(),
                            line: line_no,
                            scope: scope_name.clone(),
                            detail: format!(
                                "calls `{}(...)` → `{}:L{}` (tainted param: `{}`)",
                                callee_name,
                                target_chunk.file_path,
                                target_chunk.start_line,
                                mapped_param_names.join(", ")
                            ),
                        });

                        trace_chunk_taint(
                            target_chunk,
                            next_tainted,
                            graph,
                            depth + 1,
                            visited_chunks,
                            &next_chain,
                            out_flows,
                        );
                    }
                }
            }
        }
    }
}

/// Runs Pure-Rust Parallel Cross-File Taint Analysis (Source → Call-Graph → Sanitizer → Sink).
pub fn run_taint_audit(chunks: &[&CodeChunk], graph: &GraphStore, char_budget: usize) -> String {
    // Fast pre-filter: only scan non-test chunks that contain a potential untrusted source
    let source_chunks: Vec<&CodeChunk> = chunks
        .iter()
        .copied()
        .filter(|c| {
            !c.file_path.to_ascii_lowercase().contains("test")
                && c.language != "markdown"
                && c.language != "json"
                && c.language != "toml"
                && source_regex().is_match(&c.raw_code)
        })
        .collect();

    let source_count = source_chunks.len();

    let all_flows: Vec<TaintFlow> = source_chunks
        .par_iter()
        .flat_map(|chunk| {
            let mut visited = HashSet::new();
            let mut flows = Vec::new();
            trace_chunk_taint(
                chunk,
                HashMap::new(),
                graph,
                0,
                &mut visited,
                &[],
                &mut flows,
            );
            flows
        })
        .collect();

    // Deduplicate identical sink flows
    let mut unique_flows: Vec<TaintFlow> = Vec::new();
    let mut seen_keys: HashSet<String> = HashSet::new();
    for flow in all_flows {
        let sink_key = flow
            .steps
            .last()
            .map(|s| format!("{}:{}:{}", flow.vuln_type, s.file_path, s.line))
            .unwrap_or_default();
        if seen_keys.insert(sink_key) {
            unique_flows.push(flow);
        }
    }

    unique_flows.sort_by(|a, b| {
        let sev_rank = |s: &str| match s {
            "CRITICAL" => 3,
            "HIGH" => 2,
            _ => 1,
        };
        sev_rank(b.severity)
            .cmp(&sev_rank(a.severity))
            .then_with(|| b.hops.cmp(&a.hops))
    });

    let crit = unique_flows
        .iter()
        .filter(|f| f.severity == "CRITICAL")
        .count();
    let high = unique_flows.iter().filter(|f| f.severity == "HIGH").count();
    let cross_file = unique_flows.iter().filter(|f| f.hops > 1).count();

    let status = if crit > 0 || high > 0 {
        "❌ TAINT FLOWS DETECTED"
    } else if !unique_flows.is_empty() {
        "⚠️ MEDIUM TAINT WARNINGS"
    } else {
        "✅ CLEAN (0 UNSANITIZED TAINT FLOWS)"
    };

    let mut out = format!(
        "### Cross-File Taint & Data-Flow Analysis (SonarQube Enterprise Style): {}\n\n- **Untrusted Entrypoint Chunks Scanned:** {}\n- **Unsanitized Taint Flows Found:** {} (**Critical:** {} | **High:** {} | **Cross-File Multi-Hop:** {})\n- **Max Inter-Procedural Depth:** {} hops (with sanitizer & parameterized-SQL guards)\n",
        status,
        source_count,
        unique_flows.len(),
        crit,
        high,
        cross_file,
        MAX_TAINT_HOPS
    );

    if unique_flows.is_empty() {
        out.push_str("\n- ✅ No unsanitized untrusted data flows from HTTP/CLI sources to SQL/Command/Path/SSRF/XSS sinks detected.\n");
        return out;
    }

    out.push_str("\n#### 🚨 Detected Taint Flows (Source → Call Chain → Sink)\n");
    for (idx, flow) in unique_flows.iter().take(12).enumerate() {
        let mut block = format!(
            "\n{}. **[{} / {}]** ({} hop{})\n",
            idx + 1,
            flow.severity,
            flow.vuln_type,
            flow.hops,
            if flow.hops == 1 { "" } else { "s" }
        );
        for step in &flow.steps {
            block.push_str(&format!(
                "   - **{}** `{}:L{}` (`{}`): `{}`\n",
                step.kind, step.file_path, step.line, step.scope, step.detail
            ));
        }
        if out.len() + block.len() > char_budget && idx > 0 {
            out.push_str(&format!(
                "\n... ({} more taint flow(s) omitted to fit inline budget — filter with `file_pattern`)\n",
                unique_flows.len() - idx
            ));
            break;
        }
        out.push_str(&block);
    }

    out
}
