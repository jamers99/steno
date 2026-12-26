//! The command line: a thin client of the running service, plus installing it.
//!
//! `steno <operation> [value] [key=value ...] [--flag] [--json]` posts to the service's
//! `/api/op/<operation>` and prints the text it returns (or the JSON with `--json`).
//! Operations and their arguments are listed by `steno help`; they're the same ones
//! Claude and the bar widget use (ops.rs).

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use serde_json::{Map, Value, json};

use crate::{ops, server, store};

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder().timeout(std::time::Duration::from_secs(120)).build().expect("http client")
}

/// Calls an operation on the running service.
pub fn call(op: &str, args: &Value) -> Result<Value> {
    let url = server::url(&format!("/api/op/{op}"));
    let resp = client().post(&url).header("X-Steno", "1").header("Content-Type", "application/json")
        .body(args.to_string()).send()
        .map_err(|e| if e.is_connect() {
            anyhow::anyhow!("Steno Live isn't running. Open it from the app launcher or run \
                             `systemctl --user start steno` (`steno install` sets it up).")
        } else {
            e.into()
        })?;
    let status = resp.status();
    let text = resp.text()?;
    let body: Value = serde_json::from_str(&text)
        .with_context(|| format!("unexpected answer from the service ({status}): {text}"))?;
    Ok(body)
}

/// Turns `value key=value --flag` into JSON arguments for `op`.
pub fn parse_op_args(op: &ops::Op, words: &[String]) -> Result<Value> {
    let props = (op.schema)().get("properties").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    let mut out = Map::new();
    let mut loose = vec![];
    for w in words {
        if let Some(flag) = w.strip_prefix("--") {
            let (k, v) = flag.split_once('=').map(|(k, v)| (k, Some(v))).unwrap_or((flag, None));
            out.insert(k.replace('-', "_"), v.map(typed).unwrap_or(json!(true)));
        } else if let Some((k, v)) = w.split_once('=').filter(|(k, _)| props.contains_key(*k)) {
            out.insert(k.to_string(), typed(v));
        } else {
            loose.push(w.clone());
        }
    }
    if !loose.is_empty() {
        let key = op.positional.with_context(|| format!("'{}' takes no value (got '{}')", op.name, loose.join(" ")))?;
        out.insert(key.to_string(), json!(loose.join(" ")));
    }
    for k in out.keys() {
        anyhow::ensure!(props.contains_key(k), "'{}' has no argument '{k}' (see `steno help {}`)", op.name, op.name);
    }
    Ok(Value::Object(out))
}

/// "3" → 3, "true" → true, anything else stays text.
fn typed(v: &str) -> Value {
    match serde_json::from_str::<Value>(v) {
        Ok(x @ (Value::Number(_) | Value::Bool(_))) => x,
        _ => json!(v),
    }
}

/// `steno <op> ...`; returns the exit code.
pub fn run_op(name: &str, words: &[String]) -> i32 {
    let Some(op) = ops::find(name) else {
        eprintln!("unknown command '{name}'. Try `steno help`.");
        return 2;
    };
    let as_json = words.iter().any(|w| w == "--json");
    let words: Vec<String> = words.iter().filter(|w| *w != "--json").cloned().collect();
    let args = match parse_op_args(op, &words) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e:#}");
            return 2;
        }
    };
    match call(op.name, &args) {
        Ok(body) => {
            let ok = body["ok"].as_bool().unwrap_or(false);
            if as_json {
                println!("{body}");
            } else if let Some(t) = body["text"].as_str().filter(|t| !t.is_empty()) {
                if ok { println!("{t}") } else { eprintln!("{t}") }
            }
            if ok { 0 } else { 1 }
        }
        Err(e) => {
            if as_json {
                println!("{}", json!({ "ok": false, "offline": true, "text": e.to_string() }));
            } else {
                eprintln!("{e:#}");
            }
            1
        }
    }
}

pub fn help(topic: Option<&str>) {
    if let Some(op) = topic.and_then(ops::find) {
        println!("steno {}{} — {}", op.name, op.positional.map(|p| format!(" [{p}]")).unwrap_or_default(), op.description);
        if let Some(props) = (op.schema)().get("properties").and_then(|p| p.as_object()) {
            for (k, v) in props {
                let d = v["description"].as_str().unwrap_or("").replace('\n', " ");
                println!("  {k}=…  {d}");
            }
        }
        return;
    }
    println!("Steno Live: real-time meeting transcription for Claude, on this computer.\n");
    println!("  steno serve              run the service (normally systemd does: see `steno install`)");
    println!("  steno install            run the service at login; add it to the app launcher and Omarchy bar");
    println!("  steno uninstall          undo `steno install` (meetings are kept)");
    #[cfg(feature = "gui")]
    println!("  steno gui                the window and tray app");
    println!();
    for op in ops::all() {
        let pos = op.positional.map(|p| format!(" [{p}]")).unwrap_or_default();
        let first = op.description.split(". ").next().unwrap_or("").trim_end_matches('.');
        println!("  steno {:<22} {first}", format!("{}{pos}", op.name));
    }
    println!("\nArguments go as key=value or --flag (e.g. `steno start \"Board meeting\" mode=room`,");
    println!("`steno start --resume`); `steno help <command>` lists them. Add --json for the raw answer.");
    println!("Data: {}", store::data_dir().display());
}

// ---------------------------------------------------------------- install

const UNIT: &str = include_str!("../dist/steno.service");
/// Starts the service again after quitting it.
const LAUNCHER: &str = include_str!("../dist/steno.desktop");
const ICON: &[u8] = include_bytes!("../icons/128x128.png");
const WIDGET_ID: &str = "jamers99.steno";
const WIDGET_FILES: &[(&str, &str)] = &[
    ("manifest.json", include_str!("../../ui/omarchy/jamers99.steno/manifest.json")),
    ("Panel.qml", include_str!("../../ui/omarchy/jamers99.steno/Panel.qml")),
    ("Model.js", include_str!("../../ui/omarchy/jamers99.steno/Model.js")),
    ("i18n/en.json", include_str!("../../ui/omarchy/jamers99.steno/i18n/en.json")),
];

fn home() -> PathBuf {
    dirs::home_dir().expect("home directory")
}

fn bin_link() -> PathBuf {
    home().join(".local/bin/steno")
}

fn unit_path() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| home().join(".config")).join("systemd/user/steno.service")
}

fn launcher_path() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| home().join(".local/share")).join("applications/steno.desktop")
}

fn icon_path() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| home().join(".local/share")).join("icons/hicolor/128x128/apps/steno.png")
}

fn widget_dir() -> PathBuf {
    dirs::config_dir().unwrap_or_else(|| home().join(".config")).join("omarchy/plugins").join(WIDGET_ID)
}

fn sh(cmd: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(cmd).args(args).output().with_context(|| format!("running {cmd}"))?;
    anyhow::ensure!(out.status.success(), "{cmd} {}: {}", args.join(" "), String::from_utf8_lossy(&out.stderr).trim());
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn link(target: &Path, link: &Path) -> Result<()> {
    if let Some(parent) = link.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if link.symlink_metadata().is_ok() {
        std::fs::remove_file(link)?;
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link)?;
    #[cfg(not(unix))]
    std::fs::copy(target, link).map(|_| ())?;
    Ok(())
}

/// Installed by version (mise: `.../installs/steno/0.6.0/steno`, with a `latest` link
/// beside the version folder), the path through `latest`, so an upgrade only needs a restart.
fn stable_path(exe: PathBuf) -> PathBuf {
    let (Some(dir), Some(name)) = (exe.parent(), exe.file_name()) else { return exe };
    let latest = dir.with_file_name("latest");
    if latest.canonicalize().is_ok_and(|l| l == dir) { latest.join(name) } else { exe }
}

/// Writes a file if it differs. True if it did.
fn write_if_changed(path: &Path, content: &[u8]) -> Result<bool> {
    if std::fs::read(path).is_ok_and(|old| old == content) {
        return Ok(false);
    }
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, content)?;
    Ok(true)
}

/// Writes the bar widget's files where they differ. True if any changed.
fn write_widget() -> Result<bool> {
    let mut changed = false;
    for (name, text) in WIDGET_FILES {
        changed |= write_if_changed(&widget_dir().join(name), text.replace("@VERSION@", crate::VERSION).as_bytes())?;
    }
    Ok(changed)
}

/// The systemd service. True if it changed.
fn write_unit() -> Result<bool> {
    let changed = write_if_changed(&unit_path(), UNIT.replace("@BIN@", &bin_link().display().to_string()).as_bytes())?;
    if changed {
        sh("systemctl", &["--user", "daemon-reload"])?;
    }
    Ok(changed)
}

/// The app launcher's entry and its icon. True if either changed.
fn write_launcher() -> Result<bool> {
    // The icon first, so it's there when the launcher notices the entry.
    Ok(write_if_changed(&icon_path(), ICON)? | write_if_changed(&launcher_path(), LAUNCHER.as_bytes())?)
}

/// At service start: bring what `steno install` set up to this version (after an upgrade).
/// True if the systemd service changed, which takes a restart to apply.
pub fn refresh_installed() -> bool {
    if upgraded() {
        return false; // this isn't the installed one, but e.g. a build that's being tried out
    }
    let report = |what: &str, changed: Result<bool>| match changed {
        Ok(true) => { log::info!("updated the {what}"); true }
        Ok(false) => false,
        Err(e) => { log::warn!("can't update the {what}: {e:#}"); false }
    };
    let mut service = false;
    if unit_path().exists() {
        service = report("systemd service", write_unit());
        report("app launcher entry", write_launcher());
    }
    if widget_dir().join("manifest.json").exists() {
        report("bar widget", write_widget());
    }
    service
}

/// True once `~/.local/bin/steno` points at a different binary than this one, as after
/// `mise up` moves `latest` to a new version.
pub fn upgraded() -> bool {
    let (Ok(linked), Ok(me)) = (bin_link().canonicalize(), std::env::current_exe()) else { return false };
    me.canonicalize().map_or(true, |me| me != linked)
}

pub fn install() -> Result<()> {
    anyhow::ensure!(cfg!(target_os = "linux"), "`steno install` sets up a systemd user service, so it's Linux only. \
                                                On Windows, start the app at login instead.");
    let exe = stable_path(std::env::current_exe()?.canonicalize()?);
    link(&exe, &bin_link())?;
    println!("✓ {} → {}", bin_link().display(), exe.display());

    write_unit()?;
    sh("systemctl", &["--user", "daemon-reload"])?;
    sh("systemctl", &["--user", "enable", "steno"])?;
    sh("systemctl", &["--user", "restart", "steno"])?;
    println!("✓ service installed and started: {} (logs: journalctl --user -u steno)", unit_path().display());
    write_launcher()?;
    println!("✓ in the app launcher as Steno Live, to start it after quitting");

    if dirs::config_dir().is_some_and(|c| c.join("omarchy").is_dir()) {
        let was_installed = widget_dir().join("manifest.json").exists();
        let changed = write_widget()?;
        println!("✓ Omarchy bar widget in {}", widget_dir().display());
        // The shell notices a new plugin folder within a second or two; enabling it before
        // then fails, so try for a few seconds.
        let mut on_bar = false;
        for _ in 0..10 {
            if sh("omarchy", &["plugin", "enable", WIDGET_ID, "--section", "right"]).is_ok() {
                on_bar = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        if on_bar {
            println!("✓ on the bar: click the pen for the transcript; middle-click mutes, right-click quits");
        } else {
            println!("  Put it on the bar with: omarchy plugin enable {WIDGET_ID} --section right");
        }
        if changed && was_installed {
            // A running shell keeps the widget's old code until it restarts.
            println!("  If the widget doesn't update, run: omarchy restart shell");
        }
    }
    register_mcp();
    println!("\nFor transcript lines in each message, add the Claude Code plugin (once):");
    println!("  /plugin marketplace add jamers99/steno   then   /plugin install steno@jamers99");
    Ok(())
}

fn mcp_url() -> String {
    server::url("/mcp")
}

/// Tells Claude Code where the tools and skills are (user-wide, so they show as `/steno:...`).
fn register_mcp() {
    if Command::new("claude").arg("--version").output().is_err() {
        println!("! Claude Code isn't on PATH. Register the server yourself:");
        println!("  claude mcp add --scope user --transport http steno {}", mcp_url());
        return;
    }
    if sh("claude", &["mcp", "get", "steno"]).is_ok_and(|o| o.contains(&mcp_url())) {
        println!("✓ Claude Code already knows the steno MCP server");
        return;
    }
    let _ = sh("claude", &["mcp", "remove", "--scope", "user", "steno"]);
    match sh("claude", &["mcp", "add", "--scope", "user", "--transport", "http", "steno", &mcp_url()]) {
        Ok(_) => println!("✓ added the steno MCP server to Claude Code (tools and /steno:start, /steno:stop)"),
        Err(e) => println!("! couldn't add the MCP server to Claude Code: {e:#}"),
    }
}

pub fn uninstall() -> Result<()> {
    let _ = sh("systemctl", &["--user", "disable", "--now", "steno"]);
    if unit_path().exists() {
        std::fs::remove_file(unit_path())?;
        let _ = sh("systemctl", &["--user", "daemon-reload"]);
        println!("✓ removed the service");
    }
    if launcher_path().exists() {
        std::fs::remove_file(launcher_path())?;
        let _ = std::fs::remove_file(icon_path());
        println!("✓ removed the app launcher entry");
    }
    if widget_dir().exists() {
        std::fs::remove_dir_all(widget_dir())?;
        println!("✓ removed the bar widget");
    }
    if bin_link().symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
        std::fs::remove_file(bin_link())?;
        println!("✓ removed {}", bin_link().display());
    }
    if sh("claude", &["mcp", "remove", "--scope", "user", "steno"]).is_ok() {
        println!("✓ removed the steno MCP server from Claude Code");
    }
    println!("Meetings are kept in {}.", store::data_dir().display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn versioned_installs_go_through_latest() {
        let root = std::env::temp_dir().join(format!("steno-stable-path-{}", std::process::id()));
        let version = root.join("0.6.0");
        std::fs::create_dir_all(&version).unwrap();
        std::fs::write(version.join("steno"), "").unwrap();
        let exe = version.join("steno").canonicalize().unwrap();
        // No `latest` beside it (a build folder): the path is kept.
        assert_eq!(stable_path(exe.clone()), exe);
        std::os::unix::fs::symlink("./0.6.0", root.join("latest")).unwrap();
        assert_eq!(stable_path(exe.clone()), exe.parent().unwrap().with_file_name("latest").join("steno"));
        // `latest` pointing at another version: the path is kept.
        std::fs::create_dir_all(root.join("0.7.0")).unwrap();
        std::fs::remove_file(root.join("latest")).unwrap();
        std::os::unix::fs::symlink("./0.7.0", root.join("latest")).unwrap();
        assert_eq!(stable_path(exe.clone()), exe);
        std::fs::remove_dir_all(root).unwrap();
    }


    #[test]
    fn parses_words_into_arguments() {
        let start = ops::find("start").unwrap();
        let a = parse_op_args(start, &["STP".into(), "board".into(), "mode=room".into(), "--resume".into()]).unwrap();
        assert_eq!(a, json!({ "title": "STP board", "mode": "room", "resume": true }));
        let read = ops::find("read").unwrap();
        assert_eq!(parse_op_args(read, &["offset=40".into()]).unwrap(), json!({ "offset": 40 }));
        assert!(parse_op_args(read, &["oops".into()]).is_err());
        assert!(parse_op_args(read, &["--bogus".into()]).is_err());
        let mark = ops::find("mark").unwrap();
        assert_eq!(parse_op_args(mark, &["action".into()]).unwrap(), json!({ "tag": "action" }));
    }
}
