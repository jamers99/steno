//! Staying out of the way of whatever else the computer is doing.
//!
//! The service runs in systemd's background slice (dist/steno.service), so when the CPU is
//! busy, it gets a smaller share than other apps. Among its own threads, the heavy work
//! started here yields to recording. (Neither covers the GPU, or Windows yet.)

/// Starts a thread for heavy work. Threads it starts get its low priority too.
pub fn spawn(name: &str, f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new().name(name.into()).spawn(|| {
        // On Linux, 0 is the calling thread rather than the whole process.
        #[cfg(target_os = "linux")]
        if unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, 10) } != 0 {
            log::warn!("can't lower the priority: {}", std::io::Error::last_os_error());
        }
        f()
    }).expect("starting a thread");
}

/// Gives freed memory back to the system. Models leave a lot of it behind.
pub fn release_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe { libc::malloc_trim(0); }
}
