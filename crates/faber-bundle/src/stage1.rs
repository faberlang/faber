//! Minimal Stage-1 Faber binary linking `faber_cli` with the in-process Rust emitter.
//!
//! Intended for two-stage builds: compile `faber_cli` and `faber-emit-rust` as libraries once,
//! link this binary to emit pure-Faber emitters (`emitters/*`) into Rust, and then link
//! `faber-all` reusing the exact compiled `.rlib`s without recompiling `faber_cli` or `radix-*`.

fn main() {
    faber_emitter_api::register(&faber_emit_rust::PLUGIN);
    faber_cli::run_cli();
}
