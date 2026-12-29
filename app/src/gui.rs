//! Tray icon, window and notifications: the window app (`gui` feature), used on Windows,
//! where there's no bar widget. It runs the same service in-process.
//!
//! The tray icon is grey when idle, red while recording and amber while muted, so
//! it's always clear whether anything is being captured. Whenever recording starts,
//! whoever started it, the window opens and a notification says so.

use std::sync::Arc;

use parking_lot::Mutex;
use tauri::image::Image;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State, WindowEvent, Wry};
use tauri_plugin_notification::NotificationExt;

use serde_json::{Value, json};

use crate::cleanup::{self, Status};
use crate::engine::{Engine, Event, Mode, Snapshot};
use crate::ops::{self, Caller};
use crate::store::Line;
use crate::server;

struct Tray {
    icon: TrayIcon,
    status: MenuItem<Wry>,
    start_stop: MenuItem<Wry>,
    mute: MenuItem<Wry>,
    clean_up: MenuItem<Wry>,
    last: Mutex<String>,
}

// ---------------------------------------------------------------- commands

#[tauri::command]
fn get_state(engine: State<Arc<Engine>>) -> Snapshot {
    engine.snapshot()
}

/// Runs an operation (ops.rs), the same ones the CLI, bar widget and Claude use.
async fn op(engine: &Arc<Engine>, name: &'static str, args: Value) -> Result<Value, String> {
    let e = engine.clone();
    tauri::async_runtime::spawn_blocking(move || ops::call(&e, name, args, Caller::User))
        .await.map_err(|e| e.to_string())?
        .map(|o| o.data).map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn get_lines(engine: State<'_, Arc<Engine>>) -> Result<Vec<Line>, String> {
    let id = engine.meeting_id();
    Ok(id.map(|id| crate::store::read_lines(&id)).unwrap_or_default())
}

#[tauri::command]
async fn start(engine: State<'_, Arc<Engine>>, mode: String, title: String) -> Result<(), String> {
    let data = op(engine.inner(), "start", json!({ "mode": mode, "title": title })).await?;
    match data["error"].as_str() {
        Some(e) => Err(e.to_string()),
        None => Ok(()),
    }
}

#[tauri::command]
async fn stop(engine: State<'_, Arc<Engine>>) -> Result<(), String> {
    op(engine.inner(), "stop", Value::Null).await.map(|_| ())
}

#[tauri::command]
async fn set_muted(engine: State<'_, Arc<Engine>>, muted: bool) -> Result<(), String> {
    op(engine.inner(), if muted { "mute" } else { "resume" }, Value::Null).await.map(|_| ())
}

#[tauri::command]
async fn mark(engine: State<'_, Arc<Engine>>, tag: String) -> Result<(), String> {
    op(engine.inner(), "mark", json!({ "tag": tag })).await.map(|_| ())
}

#[tauri::command]
fn mcp_url() -> String {
    server::url("/mcp")
}

// ---------------------------------------------------------------- tray

/// A filled circle; amber "muted" gets a white bar through it.
fn dot_icon(rgb: [u8; 3], bar: bool) -> Image<'static> {
    const N: u32 = 64;
    let mut px = vec![0u8; (N * N * 4) as usize];
    let c = (N as f32 - 1.0) / 2.0;
    for y in 0..N {
        for x in 0..N {
            let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
            let alpha = (c - 2.0 - d + 0.5).clamp(0.0, 1.0);
            let i = ((y * N + x) * 4) as usize;
            let white = bar && (y as f32 - c).abs() < 5.0 && (x as f32 - c).abs() < c - 14.0;
            let color = if white { [255, 255, 255] } else { rgb };
            px[i..i + 3].copy_from_slice(&color);
            px[i + 3] = (alpha * 255.0) as u8;
        }
    }
    Image::new_owned(px, N, N)
}

fn describe(s: &Snapshot) -> (String, [u8; 3], bool) {
    match s.status {
        "recording" => {
            let what = match s.mode {
                Some(Mode::Auto) if s.in_call => format!("on a call ({})", s.call_app.clone().unwrap_or_default()),
                Some(Mode::Call) => "call".into(),
                _ => "room".into(),
            };
            (format!("● Recording — {what}"), [220, 38, 38], false)
        }
        "muted" => ("Muted — not capturing".into(), [217, 119, 6], true),
        _ => ("Not recording".into(), [120, 120, 120], false),
    }
}

fn build_tray(app: &AppHandle, engine: &Arc<Engine>) -> tauri::Result<Tray> {
    let status = MenuItem::with_id(app, "status", "Not recording", false, None::<&str>)?;
    let start_stop = MenuItem::with_id(app, "start_stop", "Start listening", true, None::<&str>)?;
    let mute = MenuItem::with_id(app, "mute", "Mute", false, None::<&str>)?;
    let clean_up = MenuItem::with_id(app, "clean_up", "Clean up transcript", false, None::<&str>)?;
    let show = MenuItem::with_id(app, "show", "Show window", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Steno Live", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let menu = Menu::with_items(app, &[&status, &sep, &start_stop, &mute, &clean_up, &show, &sep2, &quit_item])?;
    let engine = engine.clone();
    let icon = TrayIconBuilder::with_id("main")
        .icon(dot_icon([120, 120, 120], false))
        .tooltip("Steno Live — not recording")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app, ev| match ev.id().as_ref() {
            "start_stop" => run_op(&engine, if engine.meeting_id().is_some() { "stop" } else { "start" }),
            "mute" => run_op(&engine, "toggle-mute"),
            "clean_up" => run_op(&engine, "clean-up"),
            "show" => show_window(app),
            "quit" => quit(app),
            _ => {}
        })
        .on_tray_icon_event(|tray, ev| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = ev {
                show_window(tray.app_handle());
            }
        })
        .build(app)?;
    Ok(Tray { icon, status, start_stop, mute, clean_up, last: Mutex::new(String::new()) })
}

/// The menu item for cleaning up the last meeting's transcript: its text, and whether it
/// can be clicked.
fn describe_cleanup(c: Option<&cleanup::State>) -> (String, bool) {
    match c {
        Some(c) if c.status == Status::Busy => (format!("Cleaning up the transcript… {}%", c.percent), false),
        Some(c) if c.status == Status::Done => ("Transcript is cleaned up".into(), false),
        c => ("Clean up transcript".into(), c.is_some()),
    }
}

fn update_tray(tray: &Tray, s: &Snapshot) {
    let (text, rgb, bar) = describe(s);
    let (cleanup, can_clean_up) = describe_cleanup(s.cleanup.as_ref());
    let now = format!("{text}\n{cleanup}\n{can_clean_up}");
    if *tray.last.lock() == now {
        return;
    }
    *tray.last.lock() = now;
    let _ = tray.clean_up.set_text(&cleanup);
    let _ = tray.clean_up.set_enabled(can_clean_up);
    let _ = tray.icon.set_icon(Some(dot_icon(rgb, bar)));
    let _ = tray.icon.set_tooltip(Some(format!("Steno Live — {text}")));
    let _ = tray.status.set_text(&text);
    let active = s.status != "idle";
    let _ = tray.start_stop.set_text(if active { "Stop listening" } else { "Start listening" });
    let _ = tray.mute.set_text(if s.status == "muted" { "Resume" } else { "Mute" });
    let _ = tray.mute.set_enabled(active);
}

fn run_op(engine: &Arc<Engine>, name: &'static str) {
    let e = engine.clone();
    std::thread::spawn(move || {
        if let Err(err) = ops::call(&e, name, Value::Null, Caller::User) {
            log::warn!("{err:#}");
        }
    });
}

fn show_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

fn notify(app: &AppHandle, title: &str, body: &str) {
    let _ = app.notification().builder().title(title).body(body).show();
}

fn quit(app: &AppHandle) {
    let (engine, app) = (app.state::<Arc<Engine>>().inner().clone(), app.clone());
    std::thread::spawn(move || {
        engine.stop();
        app.exit(0);
    });
}

// ---------------------------------------------------------------- app

pub fn run(background: bool) {
    tauri::Builder::default()
        // Opening the app again shows the window. (Commands like `steno mute` talk to the
        // service over HTTP instead, see cli.rs.)
        .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| show_window(app)))
        .plugin(tauri_plugin_notification::init())
        .invoke_handler(tauri::generate_handler![get_state, get_lines, start, stop, set_muted, mark, mcp_url])
        .setup(move |app| {
            let handle = app.handle().clone();
            // Created here, after the single-instance check: a second launch hands over and
            // exits before touching the GPU.
            let engine = Engine::new(false);
            engine.recover();
            app.manage(engine.clone());
            app.manage(build_tray(&handle, &engine)?);

            let h = handle.clone();
            engine.subscribe(move |ev| match ev {
                Event::State => {
                    let s = h.state::<Arc<Engine>>().snapshot();
                    update_tray(&h.state::<Tray>(), &s);
                    let _ = h.emit("steno-state", s);
                }
                Event::Line(line) => {
                    let _ = h.emit("steno-line", line);
                }
                Event::Started { by } => {
                    show_window(&h);
                    let who = if by == "you" { "Recording started" } else { &format!("{by} started recording") };
                    notify(&h, who, "Steno Live is transcribing what it hears. Mute or stop from the tray.");
                }
                Event::Stopped { lines, .. } => {
                    notify(&h, "Recording stopped", &format!("The transcript has {lines} lines (saved as it was heard)."))
                }
                Event::Recovered { title, lines, .. } => notify(&h, "Recovered an interrupted meeting",
                    &format!("{}: {lines} more lines transcribed from the saved audio.",
                             if title.is_empty() { "Untitled" } else { title })),
            });

            // The menu starts out as if there were no last meeting.
            update_tray(&handle.state::<Tray>(), &engine.snapshot());

            let (e, h) = (engine.clone(), handle.clone());
            tauri::async_runtime::spawn(async move {
                if let Err(err) = server::serve(e).await {
                    log::error!("{err:#}");
                    notify(&h, "Steno Live can't serve Claude", &format!("{err:#}"));
                }
            });

            if !background {
                show_window(&handle);
            }
            Ok(())
        })
        .on_window_event(|window, ev| {
            // Closing the window keeps the app (and any recording) running in the tray.
            if let WindowEvent::CloseRequested { api, .. } = ev {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building Steno Live")
        .run(|_app, ev| {
            if let RunEvent::ExitRequested { api, code: None, .. } = ev {
                api.prevent_exit();
            }
        });
}
