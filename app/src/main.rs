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
mod cleanup;
mod cli;
mod diarize;
mod echo;
mod engine;
#[cfg(feature = "gui")]
mod gui;
mod ops;
mod priority;
mod server;
mod speakers;
mod speech;
mod state_file;
mod store;

use engine::{Engine, Event, Mode};

/// From the git tag (build.rs).
pub const VERSION: &str = env!("STENO_VERSION");

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,rmcp=warn,tracing=warn,zbus=warn")).init();
    whisper_rs::install_logging_hooks(); // keep whisper.cpp's chatter off stderr
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let rest = argv.get(1..).unwrap_or_default();
    let code = match argv.first().map(String::as_str) {
        None => default_action(),
        Some("serve") => serve(rest),
        Some("help" | "--help" | "-h") => {
            cli::help(rest.first().map(String::as_str));
            0
        }
        Some("--version" | "-V") => {
            println!("steno {}", VERSION);
            0
        }
        Some("install") => report(cli::install()),
        Some("uninstall") => report(cli::uninstall()),
        #[cfg(feature = "gui")]
        Some("gui") => {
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

/// Recording, recovering, or still finishing a meeting (`id`: compressing its audio or
/// cleaning it up).
fn busy(engine: &Engine, id: Option<&str>) -> bool {
    let s = engine.snapshot();
    let finishing = id.is_some_and(|id| {
        archive::uncompressed(id) || cleanup::state(id).is_ok_and(|c| c.under_way())
    });
    s.status != "idle" || cleanup::running().is_some() || !s.recovering.is_empty() || finishing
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
    log::info!("Steno Live {} — data in {}", VERSION, store::data_dir().display());
    let engine = Engine::new(preload);
    let testing = !test_inputs.is_empty();
    let state_changed = state_file::start(engine.clone());
    engine.subscribe(move |ev| {
        state_changed();
        match ev {
            Event::Stopped { id, lines } => {
                log::info!("stopped {id}: {lines} lines");
                if testing {
                    // The live transcript as it was shown (eval-audio.py scores it).
                    store::read_lines(id).iter().for_each(|l| println!("{}", serde_json::json!(l)));
                }
            }
            Event::Recovered { id, lines, .. } => log::info!("recovered {id}: {lines} more lines"),
            _ => {}
        }
    });
    engine.recover();
    rt.spawn(server::serve_on(listener, engine.clone()));
    let done = std::sync::Arc::new(tokio::sync::Notify::new());
    if !testing {
        let service_changed = cli::refresh_installed();
        // After an upgrade (`mise up`, which `omarchy update` runs), exit once nothing is
        // being recorded or finished, and systemd starts the new version.
        let (e, done) = (engine.clone(), done.clone());
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(60));
            if (service_changed || cli::upgraded()) && !busy(&e, store::latest_meeting_id().as_deref()) {
                log::info!("restarting into {}", if cli::upgraded() { "the new version" } else { "the updated systemd service" });
                done.notify_one();
                return;
            }
        });
    }
    if testing {
        let resume = store::env("TEST_RESUME").is_some();
        let id = match engine.start(Mode::Auto, "test", "", "test", &test_inputs, resume) {
            Ok(id) => id,
            Err(e) => {
                eprintln!("can't start test meeting: {e:#}");
                return 1;
            }
        };
        // Exit once the test meeting is over and its audio is finished, and with
        // STENO_TEST_CLEAN_UP=1, once its transcript is cleaned up.
        if store::env("TEST_KEEP_RUNNING").is_none() {
            let (e, done) = (engine.clone(), done.clone());
            let mut clean_up = store::env("TEST_CLEAN_UP").is_some();
            std::thread::spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                if !busy(&e, Some(&id)) {
                    if std::mem::take(&mut clean_up) && cleanup::start(&e, &id).is_ok() {
                        continue;
                    }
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
    // Exit at once, with no cleanup: a clean-up may be running, and crashes when
    // the speech libraries are torn down under it. The next start finishes it (`recover`).
    #[cfg(unix)]
    unsafe { libc::_exit(0) }
    #[cfg(not(unix))]
    0
}
