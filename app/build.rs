use std::process::Command;

fn main() {
    // sherpa-onnx (speaker identification) is linked as a shared library, kept next to the
    // binary: linked statically, its C++ runtime clashes with whisper.cpp's.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
    println!("cargo:rustc-env=STENO_VERSION={}", version());
    #[cfg(feature = "gui")]
    tauri_build::build()
}

/// The version comes from the git tag, not Cargo.toml: `STENO_VERSION` when CI sets it, else
/// `git describe` ("0.6.1", or "0.6.1-7-g4a680a7" seven commits later).
fn version() -> String {
    println!("cargo:rerun-if-env-changed=STENO_VERSION");
    // Look again after a commit or checkout (HEAD's log) and after a new tag.
    for path in ["logs/HEAD", "refs/tags", "packed-refs"] {
        if let Some(path) = git(&["rev-parse", "--git-path", path]).filter(|p| std::path::Path::new(p).exists()) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let tag = std::env::var("STENO_VERSION").ok().filter(|v| !v.is_empty())
        .or_else(|| git(&["describe", "--tags", "--match", "v[0-9]*"]))
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").into());
    tag.strip_prefix('v').unwrap_or(&tag).to_string()
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok().filter(|o| o.status.success())?;
    Some(String::from_utf8(out.stdout).ok()?.trim().to_string())
}
