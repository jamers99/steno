//! Live Meeting: transcribes meetings locally and serves them to Claude over MCP.
//!
//! ```text
//! live-meeting                     open the app (window + tray)
//! live-meeting --background        start in the tray only (for autostart)
//! live-meeting start|stop|mute|resume|toggle-mute|show
//!                                  control the running app (e.g. from a keyboard shortcut)
//! live-meeting --headless [--test-input LABEL=FILE.wav ...]
//!                                  no GUI: just the engine and MCP server (for testing)
//! ```

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod audio;
mod engine;
mod gui;
mod server;
mod speech;
mod store;

use engine::{Engine, Event, Mode};

#[derive(Debug, Default)]
pub struct Args {
    pub headless: bool,
    pub background: bool,
    pub action: Option<String>,
    pub test_inputs: Vec<(String, String)>,
}

pub fn parse_args(argv: impl IntoIterator<Item = String>) -> Args {
    let mut args = Args::default();
    let mut it = argv.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--headless" => args.headless = true,
            "--background" => args.background = true,
            "--test-input" => {
                if let Some((label, path)) = it.next().and_then(|v| v.split_once('=').map(|(l, p)| (l.into(), p.into()))) {
                    args.test_inputs.push((label, path));
                }
            }
            "start" | "stop" | "mute" | "resume" | "toggle-mute" | "show" => args.action = Some(a),
            other => eprintln!("ignoring unknown argument '{other}'"),
        }
    }
    args
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,rmcp=warn,tracing=warn,zbus=warn")).init();
    whisper_rs::install_logging_hooks(); // keep whisper.cpp's chatter off stderr
    let args = parse_args(std::env::args().skip(1));
    if args.headless {
        run_headless(args);
    } else {
        gui::run(args);
    }
}

fn run_headless(args: Args) {
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    let engine = Engine::new(true);
    engine.subscribe(|ev| match ev {
        Event::Line(l) => println!("[{}] {}: {}", l.clock, store::speaker(&l.src), l.text),
        Event::Stopped { id, lines } => eprintln!("stopped {id}: {lines} lines"),
        _ => {}
    });
    let e = engine.clone();
    rt.spawn(async move {
        if let Err(err) = server::serve(e).await {
            log::error!("{err:#}");
            std::process::exit(1);
        }
    });
    if !args.test_inputs.is_empty() {
        engine.start(Mode::Auto, "test", "", "test", &args.test_inputs).expect("start test meeting");
    }
    rt.block_on(async {
        let _ = tokio::signal::ctrl_c().await;
    });
    engine.stop();
}
