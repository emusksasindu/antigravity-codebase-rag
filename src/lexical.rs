use crate::models::CodeChunk;
use rayon::prelude::*;
use std::collections::HashMap;

/// High-speed in-memory BM25 inverted index with camelCase & snake_case sub-tokenization.
#[derive(Default)]
pub struct LexicalStore {
    /// term -> list of (doc_idx, term_freq)
    postings: HashMap<String, Vec<(usize, u32)>>,
    doc_lengths: Vec<u32>,
    avg_doc_len: f64,
    num_docs: usize,
}

impl LexicalStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.num_docs
    }

    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.num_docs == 0
    }

    /// Splits text into lowercase tokens plus camelCase/snake_case sub-tokens.
    pub fn tokenize(text: &str) -> Vec<String> {
        let mut tokens = Vec::with_capacity(text.len() / 5 + 8);
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut i = 0;

        while i < len {
            while i < len && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i > start {
                let raw = &text[start..i];
                let lower = raw.to_ascii_lowercase();
                if lower.len() >= 2 {
                    tokens.push(lower.clone());
                }
                // Sub-tokenize snake_case & camelCase
                let mut sub_start = 0;
                let rbytes = raw.as_bytes();
                for j in 0..rbytes.len() {
                    let is_underscore = rbytes[j] == b'_';
                    let is_camel_boundary = j > sub_start
                        && rbytes[j].is_ascii_uppercase()
                        && rbytes[j - 1].is_ascii_lowercase();
                    if is_underscore || is_camel_boundary {
                        if j > sub_start {
                            let part = raw[sub_start..j].to_ascii_lowercase();
                            if part.len() >= 2 && part != lower {
                                tokens.push(part);
                            }
                        }
                        sub_start = if is_underscore { j + 1 } else { j };
                    }
                }
                if sub_start > 0 && sub_start < raw.len() {
                    let part = raw[sub_start..].to_ascii_lowercase();
                    if part.len() >= 2 && part != lower {
                        tokens.push(part);
                    }
                }
            }
        }
        tokens
    }

    pub fn build_from_chunks(&mut self, chunks: &[CodeChunk]) {
        self.postings.clear();
        self.doc_lengths.clear();
        self.num_docs = chunks.len();
        if chunks.is_empty() {
            self.avg_doc_len = 0.0;
            return;
        }

        // Tokenize all chunks in parallel using rayon
        let per_doc_tf: Vec<(u32, HashMap<String, u32>)> = chunks
            .par_iter()
            .map(|chunk| {
                let text = if !chunk.embed_text.is_empty() {
                    chunk.embed_text.as_str()
                } else {
                    chunk.raw_code.as_str()
                };
                let toks = Self::tokenize(text);
                let doc_len = toks.len() as u32;
                let mut tf: HashMap<String, u32> = HashMap::with_capacity(toks.len() / 2 + 4);
                for t in toks {
                    *tf.entry(t).or_insert(0) += 1;
                }
                (doc_len, tf)
            })
            .collect();

        let mut total_len: u64 = 0;
        self.doc_lengths.reserve(chunks.len());
        for (doc_idx, (dlen, tf_map)) in per_doc_tf.into_iter().enumerate() {
            self.doc_lengths.push(dlen);
            total_len += dlen as u64;
            for (term, freq) in tf_map {
                self.postings.entry(term).or_default().push((doc_idx, freq));
            }
        }
        self.avg_doc_len = (total_len as f64) / (self.num_docs as f64).max(1.0);
    }

    /// Searches BM25 inverted index with optional pre-filtering predicate on doc index.
    pub fn search<F>(&self, query: &str, top_k: usize, filter_fn: F) -> Vec<(usize, f64)>
    where
        F: Fn(usize) -> bool,
    {
        if self.num_docs == 0 || top_k == 0 {
            return Vec::new();
        }
        let q_tokens = Self::tokenize(query);
        if q_tokens.is_empty() {
            return Vec::new();
        }

        let k1 = 1.5_f64;
        let b = 0.75_f64;
        let n = self.num_docs as f64;
        let avgdl = self.avg_doc_len.max(1.0);

        let mut scores: HashMap<usize, f64> = HashMap::new();
        for tok in q_tokens {
            if let Some(posting) = self.postings.get(&tok) {
                let df = posting.len() as f64;
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                if idf <= 0.0 {
                    continue;
                }
                for &(doc_idx, tf) in posting {
                    if !filter_fn(doc_idx) {
                        continue;
                    }
                    let tf_f = tf as f64;
                    let dl = self.doc_lengths[doc_idx] as f64;
                    let num = tf_f * (k1 + 1.0);
                    let den = tf_f + k1 * (1.0 - b + b * (dl / avgdl));
                    *scores.entry(doc_idx).or_insert(0.0) += idf * (num / den);
                }
            }
        }

        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k);
        ranked
    }
}
