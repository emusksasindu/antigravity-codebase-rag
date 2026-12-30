use notify::{Config, Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Lightweight OS filesystem watcher that marks a repo dirty on source file changes
/// or `.git/HEAD` / `.git/refs` updates, while filtering out noisy build/cache directories.
/// If OS watching fails (e.g. network drive, permissions, watch limit), `is_active()` is false
/// and callers automatically fall back to cooldown-based filesystem scanning.
pub struct RepoWatcher {
    _watcher: Option<RecommendedWatcher>,
    pub dirty: Arc<AtomicBool>,
    pub force_hash_verify: Arc<AtomicBool>,
    pub active: bool,
}

impl RepoWatcher {
    pub fn start(codebase_root: &Path, ignored_dirs: HashSet<&'static str>) -> Self {
        let dirty = Arc::new(AtomicBool::new(false));
        let force_hash_verify = Arc::new(AtomicBool::new(false));

        let dirty_cb = Arc::clone(&dirty);
        let hash_cb = Arc::clone(&force_hash_verify);
        let ignored_owned: HashSet<String> = ignored_dirs.into_iter().map(String::from).collect();

        let watcher_res = RecommendedWatcher::new(
            move |res: Result<Event, notify::Error>| match res {
                Ok(event) => {
                    // Ignore pure metadata/access reads
                    if matches!(event.kind, EventKind::Access(_)) {
                        return;
                    }
                    if matches!(event.kind, EventKind::Other) {
                        // Rescan / overflow signal -> force full hash check
                        dirty_cb.store(true, Ordering::Release);
                        hash_cb.store(true, Ordering::Release);
                        return;
                    }
                    for path in &event.paths {
                        let norm = path.to_string_lossy().replace('\\', "/");
                        // Always react to .git/HEAD or .git/refs changes (branch switch / commit)
                        if norm.ends_with("/.git/HEAD")
                            || norm.contains("/.git/refs/")
                            || norm.ends_with("/.git/packed-refs")
                        {
                            dirty_cb.store(true, Ordering::Release);
                            hash_cb.store(true, Ordering::Release);
                            return;
                        }
                        // Ignore noisy directories (target, node_modules, .git/objects, etc.)
                        let is_noise = path.components().any(|c| {
                            let s = c.as_os_str().to_string_lossy();
                            ignored_owned.contains(s.as_ref()) || s.ends_with(".egg-info")
                        });
                        if !is_noise {
                            dirty_cb.store(true, Ordering::Release);
                            return;
                        }
                    }
                }
                Err(_) => {
                    // On watcher error (e.g. Windows ReadDirectoryChangesW buffer overflow),
                    // conservatively mark dirty + require hash verification on next sync.
                    dirty_cb.store(true, Ordering::Release);
                    hash_cb.store(true, Ordering::Release);
                }
            },
            Config::default(),
        );

        match watcher_res {
            Ok(mut w) => {
                if w.watch(codebase_root, RecursiveMode::Recursive).is_ok() {
                    Self {
                        _watcher: Some(w),
                        dirty,
                        force_hash_verify,
                        active: true,
                    }
                } else {
                    Self {
                        _watcher: None,
                        dirty,
                        force_hash_verify,
                        active: false,
                    }
                }
            }
            Err(_) => Self {
                _watcher: None,
                dirty,
                force_hash_verify,
                active: false,
            },
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    pub fn take_force_hash_verify(&self) -> bool {
        self.force_hash_verify.swap(false, Ordering::AcqRel)
    }

    pub fn clear_dirty(&self) {
        self.dirty.store(false, Ordering::Release);
    }
}
