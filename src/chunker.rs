use crate::config::RagConfig;
use crate::models::{CodeChunk, SymbolOutline};
use regex::Regex;
use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;

fn call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(").unwrap())
}

fn py_def_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)").unwrap()
    })
}

fn brace_def_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:pub(?:\([^)]*\))?\s+|export\s+|default\s+|async\s+|static\s+|private\s+|protected\s+|public\s+|abstract\s+|override\s+|final\s+)*(?:(fn|struct|enum|trait|impl|mod|function|class|interface|type|func)\s+([A-Za-z_][A-Za-z0-9_]*)|(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?\()"
        )
        .unwrap()
    })
}

fn import_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+)|use\s+([A-Za-z0-9_:]+)|#include\s+[<"]([^>"]+)[>"])"#,
        )
        .unwrap()
    })
}

fn stop_calls() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        [
            "if",
            "for",
            "while",
            "switch",
            "match",
            "catch",
            "return",
            "sizeof",
            "typeof",
            "new",
            "print",
            "println",
            "len",
            "str",
            "int",
            "float",
            "bool",
            "list",
            "dict",
            "set",
            "tuple",
            "range",
            "enumerate",
            "zip",
            "map",
            "filter",
            "super",
            "isinstance",
            "hasattr",
            "getattr",
            "setattr",
            "format",
            "vec",
            "Some",
            "None",
            "Ok",
            "Err",
        ]
        .into_iter()
        .collect()
    })
}

pub struct SmartCodeChunker<'a> {
    config: &'a RagConfig,
}

impl<'a> SmartCodeChunker<'a> {
    pub fn new(config: &'a RagConfig) -> Self {
        Self { config }
    }

    pub fn extract_calls_and_imports(
        raw_code: &str,
        defined_symbols: &[String],
    ) -> (Vec<String>, Vec<String>) {
        let defined_set: HashSet<&str> = defined_symbols.iter().map(|s| s.as_str()).collect();
        let stops = stop_calls();

        let mut calls = Vec::new();
        let mut seen_calls = HashSet::new();
        for cap in call_regex().captures_iter(raw_code) {
            if let Some(m) = cap.get(1) {
                let name = m.as_str();
                if name.len() >= 2
                    && !stops.contains(name)
                    && !defined_set.contains(name)
                    && seen_calls.insert(name.to_string())
                {
                    calls.push(name.to_string());
                }
            }
        }

        let mut imports = Vec::new();
        let mut seen_imports = HashSet::new();
        for line in raw_code.lines() {
            if let Some(cap) = import_regex().captures(line) {
                for idx in 1..=4 {
                    if let Some(m) = cap.get(idx) {
                        let imp = m.as_str().to_string();
                        if seen_imports.insert(imp.clone()) {
                            imports.push(imp);
                        }
                    }
                }
            }
        }

        (calls, imports)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_chunk(
        rel_path: &str,
        chunk_idx: usize,
        start_line: usize,
        end_line: usize,
        language: &str,
        raw_code: String,
        symbols: Vec<String>,
        scope: String,
        signatures: Vec<String>,
    ) -> CodeChunk {
        let (calls, imports) = Self::extract_calls_and_imports(&raw_code, &symbols);
        let header = format!(
            "File: {} | Scope: {} | Symbols: {}\n",
            rel_path,
            scope,
            symbols.join(", ")
        );
        let embed_text = format!("{}{}", header, raw_code);

        CodeChunk {
            chunk_id: format!("{}:{}", rel_path, chunk_idx),
            file_path: rel_path.to_string(),
            start_line,
            end_line,
            language: language.to_string(),
            symbols,
            raw_code,
            embed_text,
            scope,
            signatures,
            imports,
            calls,
        }
    }

    pub fn extract_file_outline(&self, full_path: &Path, _rel_path: &str) -> Vec<SymbolOutline> {
        let content = match std::fs::read_to_string(full_path) {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };
        let lang = RagConfig::detect_language(full_path);
        let lines: Vec<&str> = content.lines().collect();

        // Try compiler-grade tree-sitter AST first for Python, Rust, TypeScript/JS, and Go
        if let Some(ts_outlines) = Self::extract_treesitter_outlines(&content, &lines, &lang) {
            if !ts_outlines.is_empty() {
                return ts_outlines;
            }
        }

        if lang == "python" {
            self.extract_python_outlines(&lines)
        } else if lang == "markdown" {
            self.extract_markdown_outlines(&lines)
        } else {
            self.extract_brace_outlines(&lines)
        }
    }

    fn extract_treesitter_outlines(
        content: &str,
        lines: &[&str],
        lang: &str,
    ) -> Option<Vec<SymbolOutline>> {
        let ts_lang = match lang {
            "python" => tree_sitter_python::LANGUAGE.into(),
            "rust" => tree_sitter_rust::LANGUAGE.into(),
            "typescript" | "javascript" => tree_sitter_typescript::LANGUAGE_TSX.into(),
            "go" => tree_sitter_go::LANGUAGE.into(),
            _ => return None,
        };

        let mut parser = tree_sitter::Parser::new();
        parser.set_language(&ts_lang).ok()?;
        let tree = parser.parse(content, None)?;
        let root = tree.root_node();

        let mut outlines = Vec::new();
        Self::walk_ts_node(root, content.as_bytes(), lines, lang, "", &mut outlines);
        Some(outlines)
    }

    fn walk_ts_node(
        node: tree_sitter::Node<'_>,
        src: &[u8],
        lines: &[&str],
        lang: &str,
        parent: &str,
        outlines: &mut Vec<SymbolOutline>,
    ) {
        let kind = node.kind();

        // Unwrap Python `decorated_definition` so decorators stay attached to start_line!
        if lang == "python" && kind == "decorated_definition" {
            let deco_start_line = node.start_position().row + 1;
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                let ck = child.kind();
                if ck == "function_definition" || ck == "class_definition" {
                    Self::record_ts_symbol(
                        child,
                        Some(deco_start_line),
                        src,
                        lines,
                        lang,
                        parent,
                        outlines,
                    );
                }
            }
            return;
        }

        let is_symbol = match lang {
            "python" => matches!(kind, "function_definition" | "class_definition"),
            "rust" => matches!(
                kind,
                "function_item" | "struct_item" | "enum_item" | "trait_item" | "impl_item"
            ),
            "typescript" | "javascript" => matches!(
                kind,
                "function_declaration"
                    | "class_declaration"
                    | "interface_declaration"
                    | "method_definition"
                    | "type_alias_declaration"
            ),
            "go" => matches!(
                kind,
                "function_declaration" | "method_declaration" | "type_declaration"
            ),
            _ => false,
        };

        if is_symbol {
            Self::record_ts_symbol(node, None, src, lines, lang, parent, outlines);
            return;
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            Self::walk_ts_node(child, src, lines, lang, parent, outlines);
        }
    }

    fn record_ts_symbol(
        node: tree_sitter::Node<'_>,
        override_start_line: Option<usize>,
        src: &[u8],
        lines: &[&str],
        lang: &str,
        parent: &str,
        outlines: &mut Vec<SymbolOutline>,
    ) {
        let kind_str = node.kind();
        let name = node
            .child_by_field_name("name")
            .or_else(|| node.child_by_field_name("type"))
            .and_then(|n| n.utf8_text(src).ok())
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        if name.is_empty() {
            return;
        }

        let start_line = override_start_line.unwrap_or(node.start_position().row + 1);
        let end_line = (node.end_position().row + 1).max(start_line);

        let def_row = node.start_position().row;
        let mut sig = lines.get(def_row).copied().unwrap_or("").trim().to_string();
        if sig.len() > 160 {
            sig.truncate(157);
            sig.push_str("...");
        }

        let normalized_kind = match kind_str {
            "class_definition" | "class_declaration" => "class",
            "impl_item" => "impl",
            "struct_item" => "struct",
            "enum_item" => "enum",
            "trait_item" | "interface_declaration" => "trait",
            "method_definition" | "method_declaration" => "method",
            _ if !parent.is_empty() => "method",
            _ => "function",
        };

        outlines.push(SymbolOutline {
            name: name.clone(),
            kind: normalized_kind.to_string(),
            signature: sig,
            start_line,
            end_line,
            parent: parent.to_string(),
            docstring: String::new(),
        });

        // Recurse into class / impl / trait bodies to capture methods with parent scope
        if matches!(
            kind_str,
            "class_definition" | "class_declaration" | "impl_item" | "trait_item"
        ) {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                Self::walk_ts_node(child, src, lines, lang, &name, outlines);
            }
        }
    }

    fn extract_python_outlines(&self, lines: &[&str]) -> Vec<SymbolOutline> {
        let mut raw_defs: Vec<(usize, usize, String, String, String, String)> = Vec::new();
        let mut class_stack: Vec<(usize, String)> = Vec::new();

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let indent = line.len() - line.trim_start().len();
            while let Some(&(c_indent, _)) = class_stack.last() {
                if indent <= c_indent {
                    class_stack.pop();
                } else {
                    break;
                }
            }

            if let Some(cap) = py_def_regex().captures(line) {
                let kind_kw = cap.get(2).map(|m| m.as_str()).unwrap_or("def");
                let name = cap.get(3).map(|m| m.as_str()).unwrap_or("").to_string();
                let parent = class_stack
                    .last()
                    .map(|(_, c)| c.clone())
                    .unwrap_or_default();
                let kind = if kind_kw == "class" {
                    class_stack.push((indent, name.clone()));
                    "class".to_string()
                } else if !parent.is_empty() {
                    "method".to_string()
                } else {
                    "function".to_string()
                };
                // Collect signature up to `:`
                let mut sig = trimmed.to_string();
                let mut look = idx + 1;
                while !sig.ends_with(':') && look < lines.len() && look <= idx + 6 {
                    sig.push(' ');
                    sig.push_str(lines[look].trim());
                    look += 1;
                }
                if sig.len() > 160 {
                    sig.truncate(157);
                    sig.push_str("...");
                }
                // Walk upward to include immediately preceding @decorator lines with matching indent
                let mut deco_start = idx;
                while deco_start > 0 {
                    let prev_line = lines[deco_start - 1];
                    let prev_trim = prev_line.trim();
                    let prev_indent = prev_line.len() - prev_line.trim_start().len();
                    if prev_trim.starts_with('@') && prev_indent == indent {
                        deco_start -= 1;
                    } else {
                        break;
                    }
                }
                raw_defs.push((deco_start + 1, indent, kind, name, parent, sig));
            }
        }

        let total_lines = lines.len();
        let mut outlines = Vec::with_capacity(raw_defs.len());
        for (i, (start_line, indent, kind, name, parent, sig)) in raw_defs.iter().enumerate() {
            let mut end_line = total_lines;
            for (next_start, next_indent, _, _, _, _) in raw_defs.iter().skip(i + 1) {
                if next_indent <= indent {
                    end_line = next_start.saturating_sub(1).max(*start_line);
                    break;
                }
            }
            // Trim trailing blank lines
            while end_line > *start_line && lines[end_line - 1].trim().is_empty() {
                end_line -= 1;
            }
            // Extract short docstring if present
            let mut doc = String::new();
            for j in *start_line..end_line.min(start_line + 5) {
                let t = lines[j].trim();
                if t.starts_with("\"\"\"") || t.starts_with("'''") {
                    let stripped = t.trim_matches('"').trim_matches('\'').trim();
                    if !stripped.is_empty() {
                        doc = stripped.chars().take(70).collect();
                        break;
                    } else if j + 1 < end_line {
                        doc = lines[j + 1].trim().chars().take(70).collect();
                        break;
                    }
                }
            }
            outlines.push(SymbolOutline {
                name: name.clone(),
                kind: kind.clone(),
                signature: sig.clone(),
                start_line: *start_line,
                end_line,
                parent: parent.clone(),
                docstring: doc,
            });
        }
        outlines
    }

    fn extract_brace_outlines(&self, lines: &[&str]) -> Vec<SymbolOutline> {
        let mut outlines = Vec::new();
        let mut brace_depth: i32 = 0;
        let mut open_blocks: Vec<(usize, i32)> = Vec::new(); // (outline_idx, entry_depth)

        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") || trimmed.starts_with('*') || trimmed.starts_with("/*") {
                continue;
            }
            if let Some(cap) = brace_def_regex().captures(line) {
                let (kind, name) = if let (Some(k), Some(n)) = (cap.get(1), cap.get(2)) {
                    (k.as_str().to_string(), n.as_str().to_string())
                } else if let Some(n) = cap.get(3) {
                    ("const_fn".to_string(), n.as_str().to_string())
                } else {
                    continue;
                };
                let mut sig = trimmed.trim_end_matches('{').trim().to_string();
                if sig.len() > 160 {
                    sig.truncate(157);
                    sig.push_str("...");
                }
                let out_idx = outlines.len();
                outlines.push(SymbolOutline {
                    name,
                    kind,
                    signature: sig,
                    start_line: idx + 1,
                    end_line: idx + 1,
                    parent: String::new(),
                    docstring: String::new(),
                });
                open_blocks.push((out_idx, brace_depth));
            }

            let opens = line.bytes().filter(|&b| b == b'{').count() as i32;
            let closes = line.bytes().filter(|&b| b == b'}').count() as i32;
            brace_depth += opens - closes;

            while let Some(&(out_idx, entry_depth)) = open_blocks.last() {
                if brace_depth <= entry_depth && closes > 0 {
                    outlines[out_idx].end_line = idx + 1;
                    open_blocks.pop();
                } else {
                    break;
                }
            }
        }

        let total = lines.len();
        for (out_idx, _) in open_blocks {
            outlines[out_idx].end_line = total.max(outlines[out_idx].start_line);
        }
        outlines
    }

    fn extract_markdown_outlines(&self, lines: &[&str]) -> Vec<SymbolOutline> {
        let mut outlines = Vec::new();
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                let title = trimmed.trim_start_matches('#').trim().to_string();
                if !title.is_empty() {
                    if let Some(prev) = outlines.last_mut() {
                        let prev_o: &mut SymbolOutline = prev;
                        prev_o.end_line = idx.max(prev_o.start_line);
                    }
                    outlines.push(SymbolOutline {
                        name: title.clone(),
                        kind: "heading".to_string(),
                        signature: trimmed.to_string(),
                        start_line: idx + 1,
                        end_line: lines.len(),
                        parent: String::new(),
                        docstring: String::new(),
                    });
                }
            }
        }
        outlines
    }

    pub fn chunk_file(&self, full_path: &Path, rel_path: &str) -> Vec<CodeChunk> {
        let content = match std::fs::read_to_string(full_path) {
            Ok(c) => c,
            Err(_) => return Vec::new(),
        };
        if content.trim().is_empty() {
            return Vec::new();
        }
        let lang = RagConfig::detect_language(full_path);
        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            return Vec::new();
        }

        let outlines =
            if let Some(ts_outlines) = Self::extract_treesitter_outlines(&content, &lines, &lang) {
                if !ts_outlines.is_empty() {
                    ts_outlines
                } else if lang == "python" {
                    self.extract_python_outlines(&lines)
                } else {
                    self.extract_brace_outlines(&lines)
                }
            } else if lang == "python" {
                self.extract_python_outlines(&lines)
            } else if lang == "markdown" {
                self.extract_markdown_outlines(&lines)
            } else {
                self.extract_brace_outlines(&lines)
            };

        if outlines.is_empty() {
            return self.split_range(
                &lines,
                1,
                lines.len(),
                rel_path,
                &lang,
                0,
                Vec::new(),
                "module".to_string(),
                Vec::new(),
            );
        }

        let mut chunks = Vec::new();
        let mut covered_until = 0usize;

        // Top-level header / imports before first symbol
        let first_start = outlines[0].start_line;
        if first_start > 1 {
            let header_end = first_start - 1;
            let raw = lines[0..header_end].join("\n");
            if !raw.trim().is_empty() {
                chunks.push(Self::build_chunk(
                    rel_path,
                    chunks.len(),
                    1,
                    header_end,
                    &lang,
                    raw,
                    Vec::new(),
                    "module".to_string(),
                    Vec::new(),
                ));
            }
            covered_until = header_end;
        }

        for o in &outlines {
            // Skip methods/nested symbols if their parent class chunk was small enough to cover them
            if o.start_line <= covered_until && o.end_line <= covered_until {
                continue;
            }
            let block_len = o.end_line.saturating_sub(o.start_line) + 1;
            // For large classes that have child methods, skip the whole-class chunk so methods become individual chunks
            if (o.kind == "class" || o.kind == "impl") && block_len > self.config.max_chunk_lines {
                continue;
            }

            let mut syms = vec![o.name.clone()];
            if !o.parent.is_empty() {
                syms.push(format!("{}.{}", o.parent, o.name));
            }
            let scope = if o.parent.is_empty() {
                format!("{} {}", o.kind, o.name)
            } else {
                format!("class {} > {} {}", o.parent, o.kind, o.name)
            };

            let sub_chunks = self.split_range(
                &lines,
                o.start_line,
                o.end_line,
                rel_path,
                &lang,
                chunks.len(),
                syms,
                scope,
                vec![o.signature.clone()],
            );
            chunks.extend(sub_chunks);
            if o.end_line > covered_until {
                covered_until = o.end_line;
            }
        }

        if covered_until < lines.len() {
            let tail = self.split_range(
                &lines,
                covered_until + 1,
                lines.len(),
                rel_path,
                &lang,
                chunks.len(),
                Vec::new(),
                "module".to_string(),
                Vec::new(),
            );
            chunks.extend(tail);
        }

        chunks
    }

    #[allow(clippy::too_many_arguments)]
    fn split_range(
        &self,
        lines: &[&str],
        start_line: usize,
        end_line: usize,
        rel_path: &str,
        lang: &str,
        mut chunk_idx: usize,
        symbols: Vec<String>,
        scope: String,
        signatures: Vec<String>,
    ) -> Vec<CodeChunk> {
        let mut out = Vec::new();
        let max_lines = self.config.max_chunk_lines.max(20);
        let overlap = self.config.chunk_overlap_lines.min(max_lines / 3);
        let clamped_end = end_line.min(lines.len());
        let mut cur = start_line.max(1);

        while cur <= clamped_end {
            let next_end = (cur + max_lines - 1).min(clamped_end);
            let raw = lines[(cur - 1)..next_end].join("\n");
            if !raw.trim().is_empty() {
                out.push(Self::build_chunk(
                    rel_path,
                    chunk_idx,
                    cur,
                    next_end,
                    lang,
                    raw,
                    symbols.clone(),
                    scope.clone(),
                    signatures.clone(),
                ));
                chunk_idx += 1;
            }
            if next_end >= clamped_end {
                break;
            }
            cur = next_end.saturating_sub(overlap) + 1;
        }
        out
    }
}
