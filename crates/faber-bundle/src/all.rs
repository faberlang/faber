//! Complete CLI distribution. Cargo requires all emitter dependencies for this binary.
//! Generated crates can compile as stubs for development, so verify their contents too.

mod metal_schedule;

const _: () = assert!(
    !faber_emit_rust::STALE_NORMA,
    "stale Norma artifact. Rebuild faber-thin and run scripta/generate-fab-emitters"
);

fn main() {
    // Evaluate at code generation so metadata-only checks can use the
    // development stubs, but linking a partial distribution fails.
    const {
        assert!(
            faber_gen_fortran::is_available()
                && faber_gen_haskell::is_available()
                && faber_gen_pascal::is_available()
                && faber_gen_isa::is_available()
                && faber_gen_wasm::is_available()
                && faber_gen_wgsl::is_available(),
            "faber-full requires all generated emitters. Run scripta/generate-fab-emitters with faber-thin"
        );
    }
    faber_cli::runtime_cache::register(faber_cli::runtime_cache::RuntimeCache {
        c: faber_emit_c::build::corpus_cached_runtime,
        invalidate_c: faber_emit_c::build::corpus_invalidate_pch,
        go: || faber_emit_go::build::ensure_cached_go_runtime().ok(),
    });
    faber_emitter_api::register(&faber_emit_amd::PLUGIN);
    faber_emitter_api::register(&faber_emit_c::PLUGIN);
    faber_emitter_api::register(&faber_emit_cuda::PLUGIN);
    faber_emitter_api::register(&faber_emit_go::PLUGIN);
    faber_emitter_api::register(&faber_gen_isa::PLUGIN);
    faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    metal_schedule::register();
    faber_emitter_api::register(&faber_emit_python::PLUGIN);
    faber_emitter_api::register(&faber_emit_rust::PLUGIN);
    faber_emitter_api::register(&faber_emit_swift::PLUGIN);
    faber_emitter_api::register(&faber_emit_ts::PLUGIN);
    faber_emitter_api::register(&faber_gen_fortran::PLUGIN);
    faber_emitter_api::register(&faber_gen_haskell::PLUGIN);
    faber_emitter_api::register(&faber_gen_pascal::PLUGIN);
    faber_emitter_api::register(&faber_gen_wasm::PLUGIN);
    faber_emitter_api::register(&faber_gen_wgsl::PLUGIN);
    faber_cli::run_cli();
}
