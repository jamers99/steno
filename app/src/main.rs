//! Steno Live: real-time meeting transcription for Claude, on this computer.
//!
//! A service (the hub) records and transcribes meetings and serves them to Claude over
//! MCP; small UIs (the Omarchy bar widget, the Windows tray app) and the CLI show and
//! control it. See `steno help`.
//!
//! ```text
//! steno serve [--preload] [--test-input LABEL=FILE.wav ...]   run the service
//! steno install | uninstall                                   set up the service and widget
//! steno <operation> [args] [--json]                           talk to the running service
//! steno gui [--background]                                    window + tray app (gui feature)
//! ```

#![cfg_attr(all(windows, feature = "gui", not(debug_assertions)), windows_subsystem = "windows")]

mod archive;
mod audio;
mod cli;
mod engine;
mod finalize;
#[cfg(feature = "gui")]
mod gui;
mod ops;
mod server;
mod speakers;
mod speech;
mod state_file;
mod store;

use engine::{Engine, Event, Mode};

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,rmcp=warn,tracing=warn,zbus=warn")).init();
    whisper_rs::install_logging_hooks(); // keep whisper.cpp's chatter off stderr
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let rest = argv.get(1..).unwrap_or_default();
    let code = match argv.first().map(String::as_str) {
        None => default_action(),
        Some("serve" | "--headless") => serve(rest),
        Some("help" | "--help" | "-h") => {
            cli::help(rest.first().map(String::as_str));
            0
        }
        Some("--version" | "-V") => {
            println!("steno {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("install") => report(cli::install()),
        Some("uninstall") => report(cli::uninstall()),
        #[cfg(feature = "gui")]
        Some("gui" | "--background" | "show") => {
            gui::run(argv.iter().any(|a| a == "--background"));
            0
        }
        Some(op) => cli::run_op(op, rest),
    };
    std::process::exit(code);
}

fn report(r: anyhow::Result<()>) -> i32 {
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e:#}");
            1
        }
    }
}

/// No arguments: the window app where there is one (Windows), else the status.
fn default_action() -> i32 {
    #[cfg(all(windows, feature = "gui"))]
    {
        gui::run(false);
        return 0;
    }
    #[allow(unreachable_code)]
    {
        let code = cli::run_op("status", &[]);
        println!("\n`steno help` lists what it can do.");
        code
    }
}

fn serve(args: &[String]) -> i32 {
    let mut test_inputs = vec![];
    let mut preload = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--test-input" => {
                if let Some((label, path)) = it.next().and_then(|v| v.split_once('=')) {
                    test_inputs.push((label.to_string(), path.to_string()));
                }
            }
            "--preload" => preload = true,
            other => eprintln!("ignoring unknown argument '{other}'"),
        }
    }
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    // Bind before loading the speech model: exiting with GPU drivers loaded can crash them.
    let listener = match rt.block_on(server::bind()) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("{err:#}");
            return 1;
        }
    };
    log::info!("Steno Live {} — data in {}", env!("CARGO_PKG_VERSION"), store::data_dir().display());
    let engine = Engine::new(preload);
    let testing = !test_inputs.is_empty();
    let state_changed = state_file::start(engine.clone());
    engine.subscribe(move |ev| match ev {
        Event::Line(l) if testing => {
            state_changed();
            println!("{}", store::format_line(l, &store::Names::new()))
        }
        Event::Stopped { id, lines } => {
            state_changed();
            log::info!("stopped {id}: {lines} lines")
        }
        Event::Recovered { id, lines, .. } => {
            state_changed();
            log::info!("recovered {id}: {lines} more lines")
        }
        Event::Line(_) | Event::State | Event::Started { .. } => state_changed(),
    });
    engine.recover();
    rt.spawn(server::serve_on(listener, engine.clone()));
    let done = std::sync::Arc::new(tokio::sync::Notify::new());
    if testing {
        let resume = store::env("TEST_RESUME").is_some();
        let id = match engine.start(Mode::Auto, "test", "", "test", &test_inputs, resume) {
            Ok(id) => id,
            Err(e) => {
                eprintln!("can't start test meeting: {e:#}");
                return 1;
            }
        };
        // Exit once the test meeting is over and its audio and transcript are finished.
        if store::env("TEST_KEEP_RUNNING").is_none() {
            let (e, done) = (engine.clone(), done.clone());
            std::thread::spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                let s = e.snapshot();
                let final_status = store::get_meta(&id).get("final").and_then(|f| f["status"].as_str().map(String::from));
                let compressing = std::fs::read_dir(archive::audio_dir(&id))
                    .map(|rd| rd.filter_map(|x| x.ok()).any(|x| x.path().is_dir())).unwrap_or(false);
                if s.status == "idle" && s.finalizing.is_none() && s.recovering.is_empty() && !compressing
                    && final_status.as_deref() != Some("queued") {
                    done.notify_one();
                    return;
                }
            });
        }
    }
    rt.block_on(async {
        let finished = done.notified();
        #[cfg(unix)]
        {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("signal");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
                _ = finished => {}
            }
        }
        #[cfg(not(unix))]
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = finished => {}
        }
    });
    log::info!("shutting down");
    engine.stop();
    state_file::remove();
    0
}
