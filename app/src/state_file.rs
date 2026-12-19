//! Keeps `$XDG_RUNTIME_DIR/steno/state.json` up to date with the service's state, so bar
//! widgets can watch a file instead of polling the service. Removed when the service exits.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use crate::engine::Engine;

pub fn path() -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from)?;
    let name = match crate::store::env("PORT") {
        // A second service on another port (tests) keeps its own file.
        Some(p) if p != crate::server::DEFAULT_PORT.to_string() => format!("state-{p}.json"),
        _ => "state.json".into(),
    };
    Some(dir.join("steno").join(name))
}

/// Starts the writer; returns the function to call when something changed.
pub fn start(engine: Arc<Engine>) -> impl Fn() + Send + Sync + 'static {
    let (tx, rx) = mpsc::channel::<()>();
    std::thread::Builder::new().name("state-file".into()).spawn(move || {
        let Some(path) = path() else { return };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut last = String::new();
        loop {
            let s = engine.snapshot();
            let mut v = serde_json::to_value(&s).unwrap_or_default();
            // The widget counts the time itself; leaving it out means the file only
            // changes when something happens.
            v.as_object_mut().map(|o| o.remove("elapsed_secs"));
            let text = v.to_string();
            if text != last {
                // Written in place (one small write), not renamed over: file watchers lose
                // track of a file that's replaced.
                if std::fs::write(&path, &text).is_ok() {
                    last = text;
                }
            }
            // Progress (model download, improving a transcript) changes without events.
            let busy = s.finalizing.is_some() || !s.recovering.is_empty()
                || matches!(s.model_status.as_str(), "downloading" | "loading");
            let wait = if busy { Duration::from_secs(1) } else { Duration::from_secs(3600) };
            match rx.recv_timeout(wait) {
                Ok(()) => {
                    // Coalesce bursts (a line and a state change arrive together).
                    std::thread::sleep(Duration::from_millis(100));
                    while rx.try_recv().is_ok() {}
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
    }).expect("state-file thread");
    move || {
        let _ = tx.send(());
    }
}

/// Called on the way out, so widgets see the service has stopped.
pub fn remove() {
    if let Some(p) = path() {
        let _ = std::fs::remove_file(p);
    }
}
