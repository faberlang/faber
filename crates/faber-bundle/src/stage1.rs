//! Minimal Stage-1 Faber binary linking `faber_cli` with the in-process Rust emitter.
//!
//! Intended for two-stage builds: compile `faber_cli` and `faber-emit-rust` as libraries once,
//! link this binary to emit pure-Faber emitters (`emitters/*`) into Rust, and then link
//! `faber-full` reusing the exact compiled `.rlib`s without recompiling `faber_cli` or `radix-*`.

#[path = "../../../emitters-gen/norma_fingerprint.rs"]
mod norma_fingerprint;

#[cfg(feature = "emit-metal")]
mod metal_schedule;

fn main() {
    #[cfg(not(feature = "emit-metal"))]
    faber_cli::emitter_protocol::restrict_first_party_targets(&["rust"]);
    #[cfg(feature = "emit-metal")]
    {
        faber_cli::emitter_protocol::restrict_first_party_targets(&["rust", "metal"]);
        faber_emitter_api::register(&faber_emit_metal::PLUGIN);
        metal_schedule::register();
    }
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some(std::ffi::OsStr::new("--print-norma-fingerprint")) {
        let Some(root) = args.next() else {
            eprintln!("missing Norma generation root");
            std::process::exit(1);
        };
        let current = norma_fingerprint::inputs(std::path::Path::new(&root), false);
        if current != faber_emit_rust::NORMA_INPUTS {
            eprintln!("Norma generation inputs changed. Rebuild faber-thin before generating.");
            std::process::exit(1);
        }
        println!("{current}");
        return;
    }
    if std::env::var_os("FABER_STAGE1_EXTERNAL_NORMA").as_deref() == Some(std::ffi::OsStr::new("1"))
    {
        faber_emitter_api::register(&faber_emit_rust::STAGE1_EXTERNAL_NORMA_PLUGIN);
    } else {
        faber_emitter_api::register(&faber_emit_rust::PLUGIN);
    }
    faber_cli::run_cli();
}
