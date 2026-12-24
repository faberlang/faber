//! Single-binary Faber CLI linking `faber_cli` with every enabled in-process emitter library.
//!
//! Neither `faber_cli` nor any emitter crate depends on the other: this thin composition root
//! registers the selected emitters with `faber_emitter_api` and delegates directly to
//! `faber_cli::run_cli()`.

#[cfg(feature = "emit-rust")]
const _: () = assert!(
    !faber_emit_rust::STALE_NORMA,
    "stale Norma artifact. Rebuild faber-stage1 and run scripta/generate-fab-emitters"
);

fn main() {
    #[cfg(feature = "emit-amd")]
    faber_emitter_api::register(&faber_emit_amd::PLUGIN);
    #[cfg(feature = "emit-c")]
    faber_emitter_api::register(&faber_emit_c::PLUGIN);
    #[cfg(feature = "emit-cuda")]
    faber_emitter_api::register(&faber_emit_cuda::PLUGIN);
    #[cfg(feature = "emit-go")]
    faber_emitter_api::register(&faber_emit_go::PLUGIN);
    #[cfg(feature = "emit-isa")]
    if faber_gen_isa::is_available() {
        faber_emitter_api::register(&faber_gen_isa::PLUGIN);
    }
    #[cfg(feature = "emit-metal")]
    faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    #[cfg(feature = "emit-python")]
    faber_emitter_api::register(&faber_emit_python::PLUGIN);
    #[cfg(feature = "emit-rust")]
    faber_emitter_api::register(&faber_emit_rust::PLUGIN);
    #[cfg(feature = "emit-swift")]
    faber_emitter_api::register(&faber_emit_swift::PLUGIN);
    #[cfg(feature = "emit-ts")]
    faber_emitter_api::register(&faber_emit_ts::PLUGIN);
    #[cfg(feature = "emit-fortran")]
    faber_emitter_api::register(&faber_gen_fortran::PLUGIN);
    #[cfg(feature = "emit-haskell")]
    faber_emitter_api::register(&faber_gen_haskell::PLUGIN);
    #[cfg(feature = "emit-wasm")]
    faber_emitter_api::register(&faber_gen_wasm::PLUGIN);
    #[cfg(feature = "emit-wgsl")]
    faber_emitter_api::register(&faber_gen_wgsl::PLUGIN);
    faber_cli::run_cli();
}
