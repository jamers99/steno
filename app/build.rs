fn main() {
    // sherpa-onnx (speaker identification) is linked as a shared library, kept next to the
    // binary: linked statically, its C++ runtime clashes with whisper.cpp's.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
    #[cfg(feature = "gui")]
    tauri_build::build()
}
