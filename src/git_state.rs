use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Represents the current Git HEAD state of a repository.
/// Returns `None` cleanly for non-Git local projects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GitHeadState {
    pub branch: String,
    pub commit_sha: String,
    pub is_worktree: bool,
}

impl GitHeadState {
    /// Detects the Git HEAD state for `codebase_root` without spawning any subprocesses.
    /// Supports:
    /// - Standard `.git/` directory
    /// - Git worktrees / submodules where `.git` is a `gitdir: ...` file (with `commondir`)
    /// - Detached HEAD
    /// - Packed refs (`.git/packed-refs`)
    /// - Unborn branches (`git init` with 0 commits)
    /// - Non-Git local folders (returns `None` cleanly)
    pub fn detect(codebase_root: &Path) -> Option<Self> {
        let dot_git = find_dot_git(codebase_root)?;
        let (git_dir, common_dir, is_worktree) = resolve_git_dirs(&dot_git)?;

        let head_path = git_dir.join("HEAD");
        let head_content = std::fs::read_to_string(&head_path).ok()?;
        let trimmed = head_content.trim();
        if trimmed.is_empty() {
            return None;
        }

        if let Some(ref_name) = trimmed.strip_prefix("ref:") {
            let ref_name = ref_name.trim();
            let branch = ref_name
                .strip_prefix("refs/heads/")
                .unwrap_or(ref_name)
                .to_string();

            let sha = resolve_ref_sha(&git_dir, &common_dir, ref_name)
                .unwrap_or_else(|| "unborn".to_string());

            Some(Self {
                branch,
                commit_sha: sha,
                is_worktree,
            })
        } else {
            // Detached HEAD (raw SHA)
            Some(Self {
                branch: "HEAD (detached)".to_string(),
                commit_sha: trimmed.to_string(),
                is_worktree,
            })
        }
    }

    pub fn display_label(&self) -> String {
        let short_sha: String = self.commit_sha.chars().take(8).collect();
        if self.is_worktree {
            format!("{}@{} (worktree)", self.branch, short_sha)
        } else {
            format!("{}@{}", self.branch, short_sha)
        }
    }

    /// Returns relative paths of modified/untracked/staged files in the working tree
    /// for `file_pattern="@changed"`. Returns `None` cleanly on non-Git folders.
    pub fn changed_files(codebase_root: &Path) -> Option<std::collections::HashSet<String>> {
        find_dot_git(codebase_root)?;
        let output = std::process::Command::new("git")
            .args(["status", "--porcelain", "-uall"])
            .current_dir(codebase_root)
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut set = std::collections::HashSet::new();
        for line in stdout.lines() {
            if line.len() < 4 {
                continue;
            }
            let raw = line[3..].trim().trim_matches('"');
            let path = raw.split(" -> ").last().unwrap_or(raw).replace('\\', "/");
            if !path.is_empty() {
                set.insert(path);
            }
        }
        Some(set)
    }
}

/// Walks up at most 5 parent directories to find `.git` (handles subdirectory indexing inside a repo).
fn find_dot_git(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    for _ in 0..6 {
        let dir = cur?;
        let candidate = dir.join(".git");
        if candidate.exists() {
            return Some(candidate);
        }
        cur = dir.parent();
    }
    None
}

fn resolve_git_dirs(dot_git: &Path) -> Option<(PathBuf, PathBuf, bool)> {
    if dot_git.is_dir() {
        return Some((dot_git.to_path_buf(), dot_git.to_path_buf(), false));
    }
    if dot_git.is_file() {
        let content = std::fs::read_to_string(dot_git).ok()?;
        let gitdir_line = content
            .lines()
            .find_map(|l| l.trim().strip_prefix("gitdir:"))?;
        let raw_dir = PathBuf::from(gitdir_line.trim());
        let git_dir = if raw_dir.is_absolute() {
            raw_dir
        } else {
            dot_git.parent()?.join(raw_dir)
        };

        // Worktrees store shared refs in `<git_dir>/commondir`
        let common_dir = std::fs::read_to_string(git_dir.join("commondir"))
            .ok()
            .map(|c| {
                let p = PathBuf::from(c.trim());
                if p.is_absolute() {
                    p
                } else {
                    git_dir.join(p)
                }
            })
            .unwrap_or_else(|| git_dir.clone());

        return Some((git_dir, common_dir, true));
    }
    None
}

fn resolve_ref_sha(git_dir: &Path, common_dir: &Path, ref_name: &str) -> Option<String> {
    // 1. Loose ref inside git_dir
    if let Ok(s) = std::fs::read_to_string(git_dir.join(ref_name)) {
        let t = s.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    // 2. Loose ref inside common_dir (worktree)
    if common_dir != git_dir {
        if let Ok(s) = std::fs::read_to_string(common_dir.join(ref_name)) {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    // 3. Packed refs fallback
    for dir in [git_dir, common_dir] {
        if let Ok(packed) = std::fs::read_to_string(dir.join("packed-refs")) {
            for line in packed.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') || l.starts_with('^') {
                    continue;
                }
                let mut parts = l.split_whitespace();
                if let (Some(sha), Some(r)) = (parts.next(), parts.next()) {
                    if r == ref_name {
                        return Some(sha.to_string());
                    }
                }
            }
        }
    }
    None
}
