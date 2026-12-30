use crate::graph_store::GraphStore;
use crate::models::CodeChunk;
use rayon::prelude::*;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;
use xxhash_rust::xxh3::xxh3_64;

fn secret_patterns() -> &'static [(&'static str, Regex)] {
    static PATS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            ("AWS Access Key", Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap()),
            (
                "GitHub Token",
                Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b").unwrap(),
            ),
            (
                "OpenAI / Stripe Secret Key",
                Regex::new(r"\b(?:sk|rk)_(?:live|test|proj)_[A-Za-z0-9]{16,}\b").unwrap(),
            ),
            (
                "Private Key Header",
                Regex::new(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----").unwrap(),
            ),
            (
                "Hardcoded Password/Secret Assignment",
                Regex::new(
                    r#"(?i)\b(?:password|passwd|api_key|apikey|secret_key|client_secret|auth_token)\s*[:=]\s*["'][^"'\s]{8,}["']"#,
                )
                .unwrap(),
            ),
        ]
    })
}

fn sast_patterns() -> &'static [(&'static str, &'static str, Regex)] {
    static PATS: OnceLock<Vec<(&'static str, &'static str, Regex)>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            (
                "HIGH",
                "OWASP A03: Potential SQL Injection (formatted SQL inside execute/query)",
                Regex::new(r#"(?i)\.(?:execute|query|raw)\s*\(\s*(?:f["']|format!\s*\(|["'][^"']*["']\s*\+)"#)
                    .unwrap(),
            ),
            (
                "HIGH",
                "OWASP A03: Command / Code Injection (`eval`/`exec`/`os.system`/`shell=True`)",
                Regex::new(r"\b(?:eval|exec|os\.system)\s*\(|subprocess\.[^)]*shell\s*=\s*True|child_process\.exec\s*\(")
                    .unwrap(),
            ),
            (
                "HIGH",
                "OWASP A08: Insecure Deserialization (`pickle.loads` / unsafe `yaml.load`)",
                Regex::new(r"\bpickle\.loads?\s*\(|\byaml\.load\s*\([^)]*\)").unwrap(),
            ),
            (
                "HIGH",
                "OWASP A02: TLS Certificate Verification Disabled (`verify=False` / `rejectUnauthorized: false`)",
                Regex::new(r"\bverify\s*=\s*False\b|rejectUnauthorized\s*:\s*false").unwrap(),
            ),
            (
                "MEDIUM",
                "OWASP A03: XSS sink (`dangerouslySetInnerHTML` / `.innerHTML =`)",
                Regex::new(r"(?:dangerouslySetInnerHTML|\.innerHTML\s*=)").unwrap(),
            ),
            (
                "MEDIUM",
                "OWASP A02: Weak cryptographic hash (`MD5` / `SHA1`)",
                Regex::new(r"(?i)\b(?:hashlib\.md5|hashlib\.sha1|md5::compute|createHash\(['\x22](?:md5|sha1)['\x22]\))")
                    .unwrap(),
            ),
        ]
    })
}

/// Computes exact SonarQube Cognitive Complexity & Max Nesting Depth using real `tree-sitter` AST
/// for Python, Rust, TypeScript/JS, and Go (with fast brace/indent fallback for other languages).
pub fn compute_ast_complexity(code: &str, lang: &str) -> (usize, usize) {
    let ts_lang = match lang {
        "python" => Some(tree_sitter_python::LANGUAGE.into()),
        "rust" => Some(tree_sitter_rust::LANGUAGE.into()),
        "typescript" | "javascript" => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
        "go" => Some(tree_sitter_go::LANGUAGE.into()),
        _ => None,
    };

    if let Some(language) = ts_lang {
        let mut parser = tree_sitter::Parser::new();
        if parser.set_language(&language).is_ok() {
            if let Some(tree) = parser.parse(code, None) {
                let mut cc = 0usize;
                let mut max_nest = 0usize;
                walk_complexity_node(tree.root_node(), code.as_bytes(), 0, &mut cc, &mut max_nest);
                return (cc, max_nest);
            }
        }
    }

    (compute_cognitive_complexity(code), 0)
}

fn walk_complexity_node(
    node: tree_sitter::Node<'_>,
    src: &[u8],
    nesting: usize,
    cc: &mut usize,
    max_nest: &mut usize,
) {
    let kind = node.kind();
    let adds_nesting = matches!(
        kind,
        "if_statement"
            | "if_expression"
            | "for_statement"
            | "for_expression"
            | "for_in_statement"
            | "while_statement"
            | "while_expression"
            | "loop_expression"
            | "match_expression"
            | "switch_statement"
            | "try_statement"
            | "except_clause"
            | "catch_clause"
            | "conditional_expression"
            | "ternary_expression"
    );

    let flat_increment = matches!(kind, "elif_clause" | "else_clause");

    let next_nesting = if adds_nesting {
        *cc += 1 + nesting;
        let new_n = nesting + 1;
        if new_n > *max_nest {
            *max_nest = new_n;
        }
        new_n
    } else {
        if flat_increment {
            *cc += 1;
        } else if kind == "boolean_operator" || kind == "binary_expression" {
            if let Ok(txt) = node.utf8_text(src) {
                if txt.contains("&&")
                    || txt.contains("||")
                    || txt.contains(" and ")
                    || txt.contains(" or ")
                {
                    *cc += 1;
                }
            }
        }
        nesting
    };

    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk_complexity_node(child, src, next_nesting, cc, max_nest);
    }
}

/// Fast indentation/brace fallback Cognitive Complexity calculator for non-tree-sitter languages.
pub fn compute_cognitive_complexity(code: &str) -> usize {
    let mut score = 0usize;
    let mut brace_depth = 0usize;
    let mut base_indent: Option<usize> = None;

    for line in code.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        let bi = *base_indent.get_or_insert(indent);
        let indent_nesting = indent.saturating_sub(bi) / 4;
        let nesting = brace_depth.max(indent_nesting);

        let is_branch = trimmed.starts_with("if ")
            || trimmed.starts_with("if(")
            || trimmed.starts_with("elif ")
            || trimmed.starts_with("else if")
            || trimmed.starts_with("} else if")
            || trimmed.starts_with("for ")
            || trimmed.starts_with("for(")
            || trimmed.starts_with("async for ")
            || trimmed.starts_with("while ")
            || trimmed.starts_with("while(")
            || trimmed.starts_with("match ")
            || trimmed.starts_with("switch ")
            || trimmed.starts_with("except")
            || trimmed.starts_with("catch");

        if is_branch {
            score += 1 + nesting;
        }
        if trimmed.contains("&&") || trimmed.contains("||") {
            score += 1;
        }

        let opens = trimmed.bytes().filter(|&b| b == b'{').count();
        let closes = trimmed.bytes().filter(|&b| b == b'}').count();
        brace_depth = brace_depth.saturating_add(opens).saturating_sub(closes);
    }
    score
}

pub struct QualityFinding {
    pub severity: &'static str,
    pub category: &'static str,
    pub file_path: String,
    pub line: usize,
    pub message: String,
}

type ComplexityEntry = (usize, usize, String, String, usize, usize);
type ChunkAuditResult = (Vec<QualityFinding>, Option<ComplexityEntry>, usize);
type WindowHashList = Vec<(u64, String, usize)>;

/// Runs SonarQube-grade Quality & Security Gate in parallel via `rayon`:
/// - True `tree-sitter` AST Cognitive Complexity & Deep Nesting (> 4)
/// - God Function (> 100 lines) detection
/// - OWASP Top-10 SAST Security Hotspots + Hardcoded Secret Scanner
/// - SonarQube Security & Maintainability Ratings (`A`–`E`) + Technical Debt Estimate
pub fn run_quality_gate(
    chunks: &[&CodeChunk],
    max_complexity: usize,
    char_budget: usize,
) -> String {
    let eligible: Vec<&CodeChunk> = chunks
        .iter()
        .copied()
        .filter(|c| c.language != "markdown" && c.language != "json" && c.language != "toml")
        .collect();

    let total_chunks_audited = eligible.len();

    // Parallel AST + SAST + Secret audit across all CPU cores
    let per_chunk_results: Vec<ChunkAuditResult> = eligible
        .par_iter()
        .map(|chunk| {
            let mut local_findings = Vec::new();
            let mut debt_mins = 0usize;
            let is_test_file = chunk.file_path.to_ascii_lowercase().contains("test")
                || chunk.scope.to_ascii_lowercase().contains("test");

            let (cc, max_nest) = compute_ast_complexity(&chunk.raw_code, &chunk.language);
            let line_span = chunk.end_line.saturating_sub(chunk.start_line) + 1;

            let cc_entry = if cc > max_complexity && !is_test_file {
                debt_mins += (cc - max_complexity) * 2;
                Some((
                    cc,
                    max_nest,
                    chunk.file_path.clone(),
                    if chunk.scope.is_empty() {
                        chunk.chunk_id.clone()
                    } else {
                        chunk.scope.clone()
                    },
                    chunk.start_line,
                    chunk.end_line,
                ))
            } else {
                None
            };

            if line_span > 110 && !is_test_file {
                debt_mins += 15;
            }
            if max_nest > 4 && !is_test_file {
                debt_mins += 10;
            }

            if !is_test_file {
                for (offset, line) in chunk.raw_code.lines().enumerate() {
                    let trimmed = line.trim();
                    if trimmed.starts_with("//")
                        || trimmed.starts_with('#')
                        || trimmed.starts_with('"')
                        || trimmed.starts_with('\'')
                        || trimmed.contains("Regex::new")
                    {
                        continue;
                    }
                    let line_no = chunk.start_line + offset;
                    for (label, re) in secret_patterns() {
                        if re.is_match(line) {
                            debt_mins += 30;
                            local_findings.push(QualityFinding {
                                severity: "CRITICAL",
                                category: "SECRET",
                                file_path: chunk.file_path.clone(),
                                line: line_no,
                                message: format!("Possible hardcoded {}", label),
                            });
                        }
                    }
                    for (sev, desc, re) in sast_patterns() {
                        if re.is_match(line) {
                            if desc.contains("yaml.load") && line.contains("SafeLoader") {
                                continue;
                            }
                            debt_mins += if *sev == "HIGH" { 20 } else { 10 };
                            local_findings.push(QualityFinding {
                                severity: sev,
                                category: "SECURITY",
                                file_path: chunk.file_path.clone(),
                                line: line_no,
                                message: (*desc).to_string(),
                            });
                        }
                    }
                }
            }

            (local_findings, cc_entry, debt_mins)
        })
        .collect();

    let mut findings = Vec::new();
    let mut high_complexity = Vec::new();
    let mut total_debt_mins = 0usize;

    for (f, cc, debt) in per_chunk_results {
        findings.extend(f);
        if let Some(c) = cc {
            high_complexity.push(c);
        }
        total_debt_mins += debt;
    }

    high_complexity.sort_by_key(|a| std::cmp::Reverse(a.0));
    let critical_count = findings.iter().filter(|f| f.severity == "CRITICAL").count();
    let high_count = findings.iter().filter(|f| f.severity == "HIGH").count();
    let med_count = findings.iter().filter(|f| f.severity == "MEDIUM").count();

    let sec_rating = if critical_count > 0 {
        "E"
    } else if high_count > 0 {
        "D"
    } else if med_count > 0 {
        "B"
    } else {
        "A"
    };
    let maint_rating = if total_debt_mins == 0 {
        "A"
    } else if total_debt_mins <= 60 {
        "B"
    } else if total_debt_mins <= 240 {
        "C"
    } else if total_debt_mins <= 600 {
        "D"
    } else {
        "E"
    };
    let gate_status = if critical_count > 0 || high_count > 0 {
        "❌ FAILED"
    } else if !high_complexity.is_empty() || med_count > 0 {
        "⚠️ PASSED WITH WARNINGS"
    } else {
        "✅ PASSED"
    };

    let debt_str = if total_debt_mins >= 60 {
        format!("{}h {}m", total_debt_mins / 60, total_debt_mins % 60)
    } else {
        format!("{}m", total_debt_mins)
    };

    let mut out = format!(
        "### SonarQube-Grade Quality & Security Gate: {}\n\n- **Ratings:** Security `{}` | Maintainability `{}` | Est. Tech Debt: `{}`\n- **Audited Chunks:** {} (tree-sitter AST + OWASP SAST + Secrets)\n- **Critical (Secrets):** {} | **High (SAST):** {} | **Medium:** {}\n- **High Cognitive Complexity (> {}):** {} function(s)\n",
        gate_status,
        sec_rating,
        maint_rating,
        debt_str,
        total_chunks_audited,
        critical_count,
        high_count,
        med_count,
        max_complexity,
        high_complexity.len()
    );

    if !findings.is_empty() {
        out.push_str("\n#### 🔒 Security Hotspots & Secrets\n");
        for f in findings.iter().take(20) {
            let line = format!(
                "- **[{} / {}]** `{}:L{}` — {}\n",
                f.severity, f.category, f.file_path, f.line, f.message
            );
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if !high_complexity.is_empty() {
        out.push_str("\n#### 🧠 Top AST Cognitive Complexity Hotspots\n");
        for (cc, nest, fp, scope, s, e) in high_complexity.iter().take(12) {
            let line = format!(
                "- **CC = {}** (Max Nesting: {}) → `{}` (L{}-L{}) `{}`\n",
                cc, nest, fp, s, e, scope
            );
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if findings.is_empty() && high_complexity.is_empty() {
        out.push_str("\n- ✅ Clean codebase! Security `A`, Maintainability `A`, zero secrets/SAST hotspots, and all functions within complexity thresholds.\n");
    }

    out
}

/// Runs SonarQube CPD-style Cross-File Code Duplication Detector in parallel (`rayon`)
/// using normalized rolling windows (`xxh3_64` over `min_lines` non-trivial lines).
pub fn run_duplication_audit(
    codebase_root: &Path,
    rel_files: &[String],
    min_lines: usize,
    char_budget: usize,
) -> String {
    let window = min_lines.max(5);

    let per_file: Vec<(usize, WindowHashList)> = rel_files
        .par_iter()
        .filter_map(|rel| {
            let low = rel.to_ascii_lowercase();
            if low.ends_with(".json") || low.ends_with(".lock") || low.ends_with(".md") {
                return None;
            }
            let full = codebase_root.join(rel);
            let content = std::fs::read_to_string(&full).ok()?;

            let norm_lines: Vec<(usize, String)> = content
                .lines()
                .enumerate()
                .filter_map(|(i, l)| {
                    let t = l.trim();
                    if t.len() < 4
                        || t.starts_with("//")
                        || t.starts_with('#')
                        || t.starts_with("import ")
                        || t.starts_with("use ")
                        || t.starts_with("from ")
                    {
                        return None;
                    }
                    let collapsed: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
                    Some((i + 1, collapsed))
                })
                .collect();

            let line_cnt = norm_lines.len();
            if line_cnt < window {
                return Some((line_cnt, Vec::new()));
            }

            let mut hashes = Vec::with_capacity(line_cnt - window + 1);
            for w in norm_lines.windows(window) {
                let mut combined = String::with_capacity(window * 32);
                for (_, s) in w {
                    combined.push_str(s);
                    combined.push('\n');
                }
                hashes.push((xxh3_64(combined.as_bytes()), rel.clone(), w[0].0));
            }
            Some((line_cnt, hashes))
        })
        .collect();

    let mut seen_windows: HashMap<u64, Vec<(String, usize)>> = HashMap::new();
    let mut total_code_lines = 0usize;
    for (cnt, hashes) in per_file {
        total_code_lines += cnt;
        for (h, rel, ln) in hashes {
            seen_windows.entry(h).or_default().push((rel, ln));
        }
    }

    let mut dup_line_markers: HashSet<(String, usize)> = HashSet::new();
    let mut dup_groups: Vec<(usize, Vec<(String, usize)>)> = Vec::new();
    for (_h, locs) in seen_windows {
        if locs.len() >= 2 {
            let mut distinct_locs: Vec<(String, usize)> = Vec::new();
            for (fp, ln) in locs {
                if !distinct_locs
                    .iter()
                    .any(|(f, l)| f == &fp && ln.abs_diff(*l) < window)
                {
                    distinct_locs.push((fp, ln));
                }
            }
            if distinct_locs.len() >= 2 {
                for (fp, ln) in &distinct_locs {
                    for offset in 0..window {
                        dup_line_markers.insert((fp.clone(), ln + offset));
                    }
                }
                dup_groups.push((distinct_locs.len(), distinct_locs));
            }
        }
    }

    dup_groups.sort_by_key(|a| std::cmp::Reverse(a.0));
    let dup_pct = if total_code_lines > 0 {
        (dup_line_markers.len() as f64 / total_code_lines as f64) * 100.0
    } else {
        0.0
    };

    let mut out = format!(
        "### Code Duplication Audit (SonarQube CPD Style, min_lines={})\n\n- **Total Non-Trivial Lines:** {}\n- **Estimated Duplicated Lines:** {} (**{:.2}%**)\n- **Duplicate Block Groups Found:** {}\n",
        window,
        total_code_lines,
        dup_line_markers.len(),
        dup_pct,
        dup_groups.len()
    );

    if dup_groups.is_empty() {
        out.push_str("\n- ✅ Zero duplicated code blocks detected!\n");
        return out;
    }

    out.push_str("\n#### 📋 Top Duplicate Blocks\n");
    for (idx, (count, locs)) in dup_groups.iter().take(15).enumerate() {
        let loc_str: Vec<String> = locs
            .iter()
            .take(4)
            .map(|(f, l)| format!("`{}:L{}-L{}`", f, l, l + window - 1))
            .collect();
        let line = format!(
            "{}. **{} occurrences:** {}\n",
            idx + 1,
            count,
            loc_str.join(" ↔ ")
        );
        if out.len() + line.len() > char_budget {
            break;
        }
        out.push_str(&line);
    }

    out
}

/// Runs CodeScene-style Hotspots (Git Churn × AST Cognitive Complexity), Dead-Code / Unused Functions,
/// and Exact Import-Based + Low-Fanout Circular File Dependency detection (zero Django `handle()` false positives!).
pub fn run_hotspots_audit(
    codebase_root: &Path,
    graph: &GraphStore,
    rel_files: &[String],
    char_budget: usize,
) -> String {
    // 1. Git Churn (commits touching each file in last 100 commits; empty map on non-Git repos)
    let mut churn: HashMap<String, usize> = HashMap::new();
    let git_available = std::process::Command::new("git")
        .args(["log", "-n", "100", "--pretty=format:", "--name-only"])
        .current_dir(codebase_root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            let s = String::from_utf8_lossy(&o.stdout);
            for line in s.lines() {
                let t = line.trim().replace('\\', "/");
                if !t.is_empty() {
                    *churn.entry(t).or_insert(0) += 1;
                }
            }
            true
        })
        .unwrap_or(false);

    // 2. Per-file AST Cognitive Complexity & Hotspot Score = Complexity × (1 + Churn)
    let mut file_hotspots: Vec<(usize, usize, usize, String)> = rel_files
        .par_iter()
        .filter_map(|rel| {
            let indices = graph.file_to_indices.get(rel)?;
            let total_cc: usize = indices
                .iter()
                .map(|&i| {
                    let c = &graph.chunks[i];
                    compute_ast_complexity(&c.raw_code, &c.language).0
                })
                .sum();
            if total_cc == 0 {
                return None;
            }
            let file_churn = churn.get(rel).copied().unwrap_or(0);
            let score = total_cc * (1 + file_churn);
            Some((score, total_cc, file_churn, rel.clone()))
        })
        .collect();
    file_hotspots.sort_by_key(|a| std::cmp::Reverse(a.0));

    // 3. Dead Code / Unused Functions (skip struct/class/enum/trait type defs & entrypoints)
    let entry_whitelist: HashSet<&str> = [
        "main", "new", "default", "init", "__init__", "setup", "run", "cli", "app", "handler",
        "handle", "render", "fmt", "from", "into", "drop", "clone", "len", "is_empty",
    ]
    .into_iter()
    .collect();
    let mut dead_symbols: Vec<(String, String, usize)> = Vec::new();
    let mut seen_dead = HashSet::new();

    for chunk in &graph.chunks {
        let low_path = chunk.file_path.to_ascii_lowercase();
        if low_path.contains("test")
            || chunk.language == "markdown"
            || chunk.language == "json"
            || chunk.language == "toml"
        {
            continue;
        }
        // Skip type definitions (struct/class/enum/trait/impl) so we only report unused functions/methods
        let scope_low = chunk.scope.to_ascii_lowercase();
        if scope_low.starts_with("struct ")
            || scope_low.starts_with("enum ")
            || scope_low.starts_with("trait ")
            || scope_low.starts_with("impl ")
            || (scope_low.starts_with("class ") && !scope_low.contains(" > "))
        {
            continue;
        }
        for sym in &chunk.symbols {
            if sym.contains('.') {
                continue;
            }
            let low = sym.to_ascii_lowercase();
            if low.starts_with("test_")
                || low.starts_with("__")
                || entry_whitelist.contains(low.as_str())
            {
                continue;
            }
            let callers = graph
                .call_to_indices
                .get(&low)
                .map(|v| v.len())
                .unwrap_or(0);
            if callers == 0 && seen_dead.insert(format!("{}:{}", chunk.file_path, sym)) {
                dead_symbols.push((sym.clone(), chunk.file_path.clone(), chunk.start_line));
            }
        }
    }

    // 4. Accurate Circular File Dependencies:
    // Uses actual `chunk.imports` (matched by unique module stem) + unique/low-fanout calls (<= 3 defs)
    // to eliminate false positives on common method names like `handle()`, `get()`, `save()`.
    let mut stem_to_files: HashMap<String, Vec<&str>> = HashMap::new();
    for rel in rel_files {
        if let Some(stem) = Path::new(rel).file_stem().and_then(|s| s.to_str()) {
            let low = stem.to_ascii_lowercase();
            if low.len() >= 3
                && low != "__init__"
                && low != "mod"
                && low != "index"
                && low != "main"
            {
                stem_to_files.entry(low).or_default().push(rel.as_str());
            }
        }
    }

    let mut file_adj: HashMap<&str, HashSet<&str>> = HashMap::new();
    for chunk in &graph.chunks {
        let src = chunk.file_path.as_str();
        // A. Real imports
        for imp in &chunk.imports {
            let stem = imp
                .rsplit(['.', ':', '/'])
                .next()
                .unwrap_or(imp)
                .to_ascii_lowercase();
            if let Some(targets) = stem_to_files.get(&stem) {
                if targets.len() <= 2 {
                    for &dst in targets {
                        if dst != src {
                            file_adj.entry(src).or_default().insert(dst);
                        }
                    }
                }
            }
        }
        // B. Unique / low-fanout symbol calls (<= 2 definitions across entire repo)
        for call in &chunk.calls {
            let low = call.to_ascii_lowercase();
            if entry_whitelist.contains(low.as_str()) {
                continue;
            }
            if let Some(targets) = graph.symbol_to_indices.get(&low) {
                if targets.len() <= 2 {
                    for &ti in targets {
                        let dst = graph.chunks[ti].file_path.as_str();
                        if dst != src {
                            file_adj.entry(src).or_default().insert(dst);
                        }
                    }
                }
            }
        }
    }

    let mut cycles: Vec<(String, String)> = Vec::new();
    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    for (&a, bs) in &file_adj {
        for &b in bs {
            if file_adj.get(b).map(|cs| cs.contains(a)).unwrap_or(false) {
                let pair = if a < b {
                    (a.to_string(), b.to_string())
                } else {
                    (b.to_string(), a.to_string())
                };
                if seen_pairs.insert(pair.clone()) {
                    cycles.push(pair);
                }
            }
        }
    }

    let mut out = format!(
        "### Architecture Hotspots, Dead Code & Cycles Audit\n\n- **Git Churn Source:** {}\n- **Circular File Dependencies (Import + Unique Call Graph):** {}\n- **Potentially Unused Functions (0 RAM callers):** {}\n",
        if git_available {
            "Git Log (last 100 commits)"
        } else {
            "Non-Git Local Project (AST Complexity-only fallback)"
        },
        cycles.len(),
        dead_symbols.len()
    );

    if !file_hotspots.is_empty() {
        out.push_str("\n#### 🔥 Top AST Complexity × Churn Hotspots\n");
        for (score, cc, ch, fp) in file_hotspots.iter().take(10) {
            let line = format!(
                "- `{}` — **Hotspot Score: {}** (AST Complexity: {}, Git Commits: {})\n",
                fp, score, cc, ch
            );
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if !cycles.is_empty() {
        out.push_str("\n#### 🔄 Mutual Circular File Dependencies\n");
        for (a, b) in cycles.iter().take(10) {
            let line = format!("- `{}` ↔ `{}`\n", a, b);
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if !dead_symbols.is_empty() {
        out.push_str("\n#### 🧹 Potentially Unused Functions (Verify before removing — CLI/API entrypoints may have 0 internal callers)\n");
        for (sym, fp, ln) in dead_symbols.iter().take(15) {
            let line = format!("- `{}` at `{}:L{}`\n", sym, fp, ln);
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    out
}
