use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const OSV_BATCH_URL: &str = "https://api.osv.dev/v1/querybatch";
const OSV_CACHE_TTL_SECS: u64 = 3600; // 1 hour local cache -> <5ms repeat calls

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct DepPackage {
    pub name: String,
    pub version: String,
    pub ecosystem: String,
    pub source_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulnFinding {
    pub package: String,
    pub version: String,
    pub ecosystem: String,
    pub source_file: String,
    pub vuln_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedOsvReport {
    timestamp_secs: u64,
    deps_count: usize,
    findings: Vec<VulnFinding>,
}

fn req_line_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^([A-Za-z0-9_.-]+)\s*==\s*([A-Za-z0-9_.*+-]+)").unwrap())
}

fn go_mod_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*([a-zA-Z0-9._/-]+)\s+v([0-9][^\s]+)").unwrap())
}

/// Discovers pinned dependencies across `Cargo.lock`, `package-lock.json`, `requirements.txt`, and `go.mod`.
pub fn collect_dependencies(codebase_root: &Path) -> Vec<DepPackage> {
    let mut deps = Vec::new();
    let mut seen = HashSet::new();

    // 1. Cargo.lock (crates.io)
    let cargo_lock = codebase_root.join("Cargo.lock");
    if let Ok(content) = std::fs::read_to_string(&cargo_lock) {
        let mut cur_name = String::new();
        let mut cur_ver = String::new();
        for line in content.lines() {
            let t = line.trim();
            if t == "[[package]]" {
                cur_name.clear();
                cur_ver.clear();
            } else if let Some(rest) = t.strip_prefix("name = ") {
                cur_name = rest.trim_matches('"').to_string();
            } else if let Some(rest) = t.strip_prefix("version = ") {
                cur_ver = rest.trim_matches('"').to_string();
                if !cur_name.is_empty() && !cur_ver.is_empty() {
                    let pkg = DepPackage {
                        name: cur_name.clone(),
                        version: cur_ver.clone(),
                        ecosystem: "crates.io".to_string(),
                        source_file: "Cargo.lock".to_string(),
                    };
                    if seen.insert((pkg.ecosystem.clone(), pkg.name.clone(), pkg.version.clone())) {
                        deps.push(pkg);
                    }
                }
            }
        }
    }

    // 2. package-lock.json (npm)
    let pkg_lock = codebase_root.join("package-lock.json");
    if let Ok(bytes) = std::fs::read(&pkg_lock) {
        if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
            if let Some(pkgs) = val.get("packages").and_then(|v| v.as_object()) {
                for (path_key, meta) in pkgs {
                    if path_key.is_empty() {
                        continue;
                    }
                    let name = path_key
                        .rsplit("node_modules/")
                        .next()
                        .unwrap_or("")
                        .to_string();
                    let version = meta
                        .get("version")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if !name.is_empty() && !version.is_empty() {
                        let pkg = DepPackage {
                            name,
                            version,
                            ecosystem: "npm".to_string(),
                            source_file: "package-lock.json".to_string(),
                        };
                        if seen.insert((
                            pkg.ecosystem.clone(),
                            pkg.name.clone(),
                            pkg.version.clone(),
                        )) {
                            deps.push(pkg);
                        }
                    }
                }
            }
        }
    }

    // 3. requirements.txt (PyPI)
    let req_txt = codebase_root.join("requirements.txt");
    if let Ok(content) = std::fs::read_to_string(&req_txt) {
        for line in content.lines() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            if let Some(cap) = req_line_regex().captures(t) {
                let pkg = DepPackage {
                    name: cap[1].to_string(),
                    version: cap[2].to_string(),
                    ecosystem: "PyPI".to_string(),
                    source_file: "requirements.txt".to_string(),
                };
                if seen.insert((pkg.ecosystem.clone(), pkg.name.clone(), pkg.version.clone())) {
                    deps.push(pkg);
                }
            }
        }
    }

    // 4. go.mod (Go)
    let go_mod = codebase_root.join("go.mod");
    if let Ok(content) = std::fs::read_to_string(&go_mod) {
        for line in content.lines() {
            if let Some(cap) = go_mod_regex().captures(line) {
                let pkg = DepPackage {
                    name: cap[1].to_string(),
                    version: cap[2].to_string(),
                    ecosystem: "Go".to_string(),
                    source_file: "go.mod".to_string(),
                };
                if seen.insert((pkg.ecosystem.clone(), pkg.name.clone(), pkg.version.clone())) {
                    deps.push(pkg);
                }
            }
        }
    }

    deps
}

/// Queries the free Google OSV.dev batch API (`https://api.osv.dev/v1/querybatch`)
/// with 1-hour local disk caching (`osv_cache.json`) for millisecond repeat checks.
pub fn run_dependency_audit(
    codebase_root: &Path,
    storage_dir: &Path,
    force_refresh: bool,
) -> String {
    let deps = collect_dependencies(codebase_root);
    if deps.is_empty() {
        return "### Dependency CVE Audit (OSV.dev)\n\nNo supported lockfiles found (`Cargo.lock`, `package-lock.json`, `requirements.txt`, `go.mod`).".to_string();
    }

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let cache_path = storage_dir.join("osv_cache.json");

    if !force_refresh {
        if let Ok(bytes) = std::fs::read(&cache_path) {
            if let Ok(cached) = serde_json::from_slice::<CachedOsvReport>(&bytes) {
                if cached.deps_count == deps.len()
                    && now_secs.saturating_sub(cached.timestamp_secs) < OSV_CACHE_TTL_SECS
                {
                    return format_osv_report(deps.len(), &cached.findings, true);
                }
            }
        }
    }

    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(12))
        .build();

    let mut findings: Vec<VulnFinding> = Vec::new();
    for chunk in deps.chunks(400) {
        let queries: Vec<Value> = chunk
            .iter()
            .map(|d| {
                json!({
                    "version": d.version,
                    "package": {
                        "name": d.name,
                        "ecosystem": d.ecosystem
                    }
                })
            })
            .collect();

        let resp = match agent
            .post(OSV_BATCH_URL)
            .send_json(json!({ "queries": queries }))
        {
            Ok(r) => r,
            Err(e) => {
                return format!(
                    "### Dependency CVE Audit (OSV.dev)\n\n⚠️ Could not reach free OSV.dev API (`{}`): {}\n- Discovered {} dependencies locally; retry when online.",
                    OSV_BATCH_URL,
                    e,
                    deps.len()
                );
            }
        };

        let body: Value = match resp.into_json() {
            Ok(v) => v,
            Err(e) => return format!("Error parsing OSV.dev JSON response: {}", e),
        };

        if let Some(results) = body.get("results").and_then(|v| v.as_array()) {
            for (pkg, res) in chunk.iter().zip(results.iter()) {
                if let Some(vulns) = res.get("vulns").and_then(|v| v.as_array()) {
                    if !vulns.is_empty() {
                        let ids: Vec<String> = vulns
                            .iter()
                            .filter_map(|v| {
                                v.get("id").and_then(|id| id.as_str()).map(String::from)
                            })
                            .collect();
                        if !ids.is_empty() {
                            findings.push(VulnFinding {
                                package: pkg.name.clone(),
                                version: pkg.version.clone(),
                                ecosystem: pkg.ecosystem.clone(),
                                source_file: pkg.source_file.clone(),
                                vuln_ids: ids,
                            });
                        }
                    }
                }
            }
        }
    }

    let report_cache = CachedOsvReport {
        timestamp_secs: now_secs,
        deps_count: deps.len(),
        findings: findings.clone(),
    };
    if let Ok(json_bytes) = serde_json::to_vec(&report_cache) {
        let _ = std::fs::write(&cache_path, json_bytes);
    }

    format_osv_report(deps.len(), &findings, false)
}

fn format_osv_report(total_deps: usize, findings: &[VulnFinding], from_cache: bool) -> String {
    let source = if from_cache {
        "Local Cache (<1h TTL, 0ms network)"
    } else {
        "Live Google OSV.dev Batch API (Free)"
    };
    let mut out = format!(
        "### Dependency CVE Audit (OSV.dev)\n\n- **Source:** {}\n- **Dependencies Scanned:** {}\n- **Vulnerable Packages:** {}\n",
        source,
        total_deps,
        findings.len()
    );

    if findings.is_empty() {
        out.push_str(
            "\n- ✅ **0 known CVEs / advisories found** across all scanned dependencies!\n",
        );
        return out;
    }

    out.push_str("\n| Package | Version | Ecosystem | Source | Advisory / CVE IDs |\n| :--- | :--- | :--- | :--- | :--- |\n");
    for f in findings.iter().take(25) {
        out.push_str(&format!(
            "| `{}` | `{}` | `{}` | `{}` | `{}` |\n",
            f.package,
            f.version,
            f.ecosystem,
            f.source_file,
            f.vuln_ids.join(", ")
        ));
    }
    out
}
