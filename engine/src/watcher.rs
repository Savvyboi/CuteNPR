use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

pub struct ShaderWatcher {
    _watcher: RecommendedWatcher,
    changed: Arc<Mutex<HashSet<PathBuf>>>,
}

impl ShaderWatcher {
    pub fn new(shader_dir: &Path) -> Result<Self, String> {
        let changed = Arc::new(Mutex::new(HashSet::new()));
        let changed_cb = Arc::clone(&changed);

        let mut watcher = notify::recommended_watcher(move |res: Result<Event, notify::Error>| {
            let Ok(event) = res else {
                return;
            };
            if matches!(
                event.kind,
                EventKind::Modify(_) | EventKind::Create(_) | EventKind::Any
            ) {
                if let Ok(mut set) = changed_cb.lock() {
                    for p in event.paths {
                        if p.extension().and_then(|e| e.to_str()) == Some("wgsl") {
                            set.insert(p);
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("Failed to create shader watcher: {e}"))?;

        watcher
            .watch(shader_dir, RecursiveMode::Recursive)
            .map_err(|e| format!("Failed to watch shader dir '{}': {e}", shader_dir.display()))?;

        eprintln!("[cutenpr-engine] Watching shaders in {}", shader_dir.display());
        Ok(Self {
            _watcher: watcher,
            changed,
        })
    }

    pub fn drain_changed(&self) -> Vec<PathBuf> {
        let Ok(mut set) = self.changed.lock() else {
            return Vec::new();
        };
        set.drain().collect()
    }
}
