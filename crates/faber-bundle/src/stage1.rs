//! Minimal Stage-1 Faber binary linking `faber_cli` with the in-process Rust emitter.
//!
//! Intended for two-stage builds: compile `faber_cli` and `faber-emit-rust` as libraries once,
//! link this binary to emit pure-Faber emitters (`emitters/*`) into Rust, and then link
//! `faber-all` reusing the exact compiled `.rlib`s without recompiling `faber_cli` or `radix-*`.

fn main() {
    if std::env::var_os("FABER_STAGE1_EXTERNAL_NORMA").as_deref() == Some(std::ffi::OsStr::new("1"))
    {
        faber_emitter_api::register(&faber_emit_rust::STAGE1_EXTERNAL_NORMA_PLUGIN);
    } else {
        faber_emitter_api::register(&faber_emit_rust::PLUGIN);
    }
    faber_cli::run_cli();
}
