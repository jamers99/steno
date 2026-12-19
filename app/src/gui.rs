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

use crate::engine::{Engine, Event, Mode, Snapshot};
use crate::ops::{self, Caller};
use crate::store::Line;
use crate::server;

struct Tray {
    icon: TrayIcon,
    status: MenuItem<Wry>,
    start_stop: MenuItem<Wry>,
    mute: MenuItem<Wry>,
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
    let id = engine.snapshot().meeting_id;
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
    format!("http://127.0.0.1:{}/mcp", server::port())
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
    let show = MenuItem::with_id(app, "show", "Show window", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "Quit Steno Live", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let menu = Menu::with_items(app, &[&status, &sep, &start_stop, &mute, &show, &sep2, &quit_item])?;
    let engine = engine.clone();
    let icon = TrayIconBuilder::with_id("main")
        .icon(dot_icon([120, 120, 120], false))
        .tooltip("Steno Live — not recording")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(move |app, ev| match ev.id().as_ref() {
            "start_stop" => toggle_recording(&engine),
            "mute" => {
                let e = engine.clone();
                std::thread::spawn(move || e.set_muted(e.snapshot().status != "muted"));
            }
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
    Ok(Tray { icon, status, start_stop, mute, last: Mutex::new(String::new()) })
}

fn update_tray(tray: &Tray, s: &Snapshot) {
    let (text, rgb, bar) = describe(s);
    if *tray.last.lock() == text {
        return;
    }
    *tray.last.lock() = text.clone();
    let _ = tray.icon.set_icon(Some(dot_icon(rgb, bar)));
    let _ = tray.icon.set_tooltip(Some(format!("Steno Live — {text}")));
    let _ = tray.status.set_text(&text);
    let active = s.status != "idle";
    let _ = tray.start_stop.set_text(if active { "Stop listening" } else { "Start listening" });
    let _ = tray.mute.set_text(if s.status == "muted" { "Resume" } else { "Mute" });
    let _ = tray.mute.set_enabled(active);
}

fn toggle_recording(engine: &Arc<Engine>) {
    let e = engine.clone();
    std::thread::spawn(move || {
        if e.snapshot().status == "idle" {
            if let Err(err) = e.start(Mode::Auto, "", "", "you", &[], false) {
                log::warn!("{err}");
            }
        } else {
            e.stop();
        }
    });
}

fn show_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
        float_on_hyprland();
    }
}

/// Tiling Hyprland would stretch the window across the screen, so the first time it
/// appears, float it at its normal size in the middle. Other desktops float it anyway.
fn float_on_hyprland() {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_none() || DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(|| {
        // Supports both the Lua dispatchers (Hyprland 0.55+) and the older ones.
        let dispatch = |lua: String, legacy: &[&str]| {
            let ok = std::process::Command::new("hyprctl").args(["dispatch", &lua]).output()
                .map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).contains("rror"))
                .unwrap_or(false);
            if !ok {
                let _ = std::process::Command::new("hyprctl").arg("dispatch").args(legacy).output();
            }
        };
        for _ in 0..30 {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let Ok(out) = std::process::Command::new("hyprctl").args(["clients", "-j"]).output() else { return };
            let clients: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap_or_default();
            let Some(c) = clients.iter().find(|c| c["pid"].as_u64() == Some(std::process::id() as u64)) else { continue };
            if c["floating"].as_bool() == Some(true) {
                return;
            }
            let w = format!("address:{}", c["address"].as_str().unwrap_or_default());
            dispatch(format!("hl.dsp.window.float({{ window = \"{w}\", action = \"toggle\" }})"), &["togglefloating", &w]);
            dispatch(format!("hl.dsp.window.resize({{ window = \"{w}\", x = 460, y = 640 }})"),
                     &["resizewindowpixel", "exact 460 640,", &w]);
            dispatch(format!("hl.dsp.window.center({{ window = \"{w}\" }})"), &["centerwindow"]);
            return;
        }
    });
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
