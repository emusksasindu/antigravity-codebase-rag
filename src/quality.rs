use crate::graph_store::GraphStore;
use crate::models::CodeChunk;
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
                "Potential SQL Injection (string formatting inside query/execute)",
                Regex::new(r#"(?i)\.(?:execute|query|raw)\s*\(\s*(?:f["']|format!\s*\(|["'][^"']*["']\s*\+)"#)
                    .unwrap(),
            ),
            (
                "HIGH",
                "Dangerous dynamic code execution (`eval`/`exec`)",
                Regex::new(r"\b(?:eval|exec)\s*\(").unwrap(),
            ),
            (
                "HIGH",
                "Shell injection risk (`shell=True`)",
                Regex::new(r"shell\s*=\s*True").unwrap(),
            ),
            (
                "MEDIUM",
                "XSS risk (`dangerouslySetInnerHTML` / `innerHTML =`)",
                Regex::new(r"(?:dangerouslySetInnerHTML|\.innerHTML\s*=)").unwrap(),
            ),
            (
                "MEDIUM",
                "Weak cryptographic hash (`MD5` / `SHA1`)",
                Regex::new(r"(?i)\b(?:hashlib\.md5|hashlib\.sha1|md5::compute|createHash\(['\x22](?:md5|sha1)['\x22]\))")
                    .unwrap(),
            ),
        ]
    })
}

/// Computes SonarQube-style Cognitive Complexity for a code block:
/// Each control-flow branch (`if`, `else if`/`elif`, `for`, `while`, `match`/`switch`, `catch`/`except`, `&&`/`||`)
/// adds `1 + current_nesting_depth`.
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
        // Boolean operator chains add +1 each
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

/// Runs SonarQube-style Quality Gate: Cognitive Complexity + SAST Security Hotspots + Secret Scanner.
pub fn run_quality_gate(
    chunks: &[&CodeChunk],
    max_complexity: usize,
    char_budget: usize,
) -> String {
    let mut findings: Vec<QualityFinding> = Vec::new();
    let mut high_complexity: Vec<(usize, String, String, usize, usize)> = Vec::new();
    let mut total_chunks_audited = 0usize;

    for chunk in chunks {
        if chunk.language == "markdown" || chunk.language == "json" || chunk.language == "toml" {
            continue;
        }
        total_chunks_audited += 1;
        let is_test_file = chunk.file_path.to_ascii_lowercase().contains("test")
            || chunk.scope.to_ascii_lowercase().contains("test");

        // 1. Cognitive Complexity
        let cc = compute_cognitive_complexity(&chunk.raw_code);
        if cc > max_complexity && !is_test_file {
            high_complexity.push((
                cc,
                chunk.file_path.clone(),
                if chunk.scope.is_empty() {
                    chunk.chunk_id.clone()
                } else {
                    chunk.scope.clone()
                },
                chunk.start_line,
                chunk.end_line,
            ));
        }

        // 2. Secret Scanner & SAST Security Hotspots
        for (offset, line) in chunk.raw_code.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") || trimmed.starts_with('#') {
                continue;
            }
            let line_no = chunk.start_line + offset;

            if !is_test_file {
                for (label, re) in secret_patterns() {
                    if re.is_match(line) && !trimmed.contains("Regex::new") {
                        findings.push(QualityFinding {
                            severity: "CRITICAL",
                            category: "SECRET",
                            file_path: chunk.file_path.clone(),
                            line: line_no,
                            message: format!("Possible hardcoded {}", label),
                        });
                    }
                }
                for (sev, desc, re) in sast_patterns() {
                    if re.is_match(line) && !trimmed.contains("Regex::new") {
                        findings.push(QualityFinding {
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
    }

    high_complexity.sort_by_key(|a| std::cmp::Reverse(a.0));
    let critical_count = findings.iter().filter(|f| f.severity == "CRITICAL").count();
    let high_count = findings.iter().filter(|f| f.severity == "HIGH").count();
    let gate_status = if critical_count > 0 || high_count > 0 {
        "❌ FAILED"
    } else if !high_complexity.is_empty() || !findings.is_empty() {
        "⚠️ PASSED WITH WARNINGS"
    } else {
        "✅ PASSED"
    };

    let mut out = format!(
        "### SonarQube-Style Quality & Security Gate: {}\n\n- **Audited Chunks:** {}\n- **Critical (Secrets):** {} | **High (SAST):** {} | **Medium:** {}\n- **High Cognitive Complexity (> {}):** {} function(s)\n",
        gate_status,
        total_chunks_audited,
        critical_count,
        high_count,
        findings.iter().filter(|f| f.severity == "MEDIUM").count(),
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
        out.push_str("\n#### 🧠 Top Cognitive Complexity Hotspots\n");
        for (cc, fp, scope, s, e) in high_complexity.iter().take(12) {
            let line = format!("- **CC = {}** → `{}` (L{}-L{}) `{}`\n", cc, fp, s, e, scope);
            if out.len() + line.len() > char_budget {
                break;
            }
            out.push_str(&line);
        }
    }

    if findings.is_empty() && high_complexity.is_empty() {
        out.push_str("\n- ✅ Clean codebase! Zero secrets, zero SAST hotspots, and all functions are within cognitive complexity thresholds.\n");
    }

    out
}

/// Runs SonarQube CPD-style Cross-File Code Duplication Detector using normalized
/// rolling windows (`xxh3_64` over `min_lines` consecutive non-trivial lines).
pub fn run_duplication_audit(
    codebase_root: &Path,
    rel_files: &[String],
    min_lines: usize,
    char_budget: usize,
) -> String {
    let window = min_lines.max(5);
    // hash -> list of (file_path, start_line)
    let mut seen_windows: HashMap<u64, Vec<(String, usize)>> = HashMap::new();
    let mut total_code_lines = 0usize;
    let mut dup_line_markers: HashSet<(String, usize)> = HashSet::new();

    for rel in rel_files {
        let low = rel.to_ascii_lowercase();
        if low.ends_with(".json") || low.ends_with(".lock") || low.ends_with(".md") {
            continue;
        }
        let full = codebase_root.join(rel);
        let Ok(content) = std::fs::read_to_string(&full) else {
            continue;
        };

        // Collect normalized non-empty, non-comment lines with original 1-based line numbers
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
                // Normalize whitespace
                let collapsed: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
                Some((i + 1, collapsed))
            })
            .collect();

        total_code_lines += norm_lines.len();
        if norm_lines.len() < window {
            continue;
        }

        for w in norm_lines.windows(window) {
            let mut combined = String::with_capacity(window * 32);
            for (_, s) in w {
                combined.push_str(s);
                combined.push('\n');
            }
            let h = xxh3_64(combined.as_bytes());
            seen_windows
                .entry(h)
                .or_default()
                .push((rel.clone(), w[0].0));
        }
    }

    let mut dup_groups: Vec<(usize, Vec<(String, usize)>)> = Vec::new();
    for (_h, locs) in seen_windows {
        if locs.len() >= 2 {
            // Deduplicate overlapping adjacent lines from the same file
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

/// Runs CodeScene-style Hotspots (Git Churn × Cognitive Complexity), Dead-Code / Unused Internal Symbols,
/// and Circular File Dependency detection. Cleanly falls back on non-Git local projects!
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

    // 2. Per-file Cognitive Complexity & Hotspot Score = Complexity × (1 + Churn)
    let mut file_hotspots: Vec<(usize, usize, usize, String)> = Vec::new();
    for rel in rel_files {
        let Some(indices) = graph.file_to_indices.get(rel) else {
            continue;
        };
        let total_cc: usize = indices
            .iter()
            .map(|&i| compute_cognitive_complexity(&graph.chunks[i].raw_code))
            .sum();
        let file_churn = churn.get(rel).copied().unwrap_or(0);
        let score = total_cc * (1 + file_churn);
        if total_cc > 0 {
            file_hotspots.push((score, total_cc, file_churn, rel.clone()));
        }
    }
    file_hotspots.sort_by_key(|a| std::cmp::Reverse(a.0));

    // 3. Dead Code / Unused Symbols (defined in non-test files with 0 callers in RAM Call-Graph)
    let entry_whitelist: HashSet<&str> = [
        "main", "new", "default", "init", "__init__", "setup", "run", "cli", "app", "handler",
        "render", "fmt", "from", "into", "drop", "clone",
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

    // 4. Circular File Dependencies (A -> B -> A)
    let mut file_adj: HashMap<&str, HashSet<&str>> = HashMap::new();
    for chunk in &graph.chunks {
        let src = chunk.file_path.as_str();
        for call in &chunk.calls {
            let low = call.to_ascii_lowercase();
            if let Some(targets) = graph.symbol_to_indices.get(&low) {
                for &ti in targets {
                    let dst = graph.chunks[ti].file_path.as_str();
                    if dst != src {
                        file_adj.entry(src).or_default().insert(dst);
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
        "### Architecture Hotspots, Dead Code & Cycles Audit\n\n- **Git Churn Source:** {}\n- **Circular File Dependencies:** {}\n- **Potentially Unused Symbols (0 RAM callers):** {}\n",
        if git_available {
            "Git Log (last 100 commits)"
        } else {
            "Non-Git Local Project (Complexity-only fallback)"
        },
        cycles.len(),
        dead_symbols.len()
    );

    if !file_hotspots.is_empty() {
        out.push_str("\n#### 🔥 Top Complexity × Churn Hotspots\n");
        for (score, cc, ch, fp) in file_hotspots.iter().take(10) {
            let line = format!(
                "- `{}` — **Hotspot Score: {}** (Complexity: {}, Git Commits: {})\n",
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
        out.push_str("\n#### 🧹 Potentially Unused Symbols (Verify before removing — public/CLI entrypoints may have 0 internal callers)\n");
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
