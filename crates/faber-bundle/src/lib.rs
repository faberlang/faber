//! Provider registration for a complete Faber distribution.

#[cfg(feature = "all-emitters")]
mod metal_schedule;

#[cfg(feature = "all-emitters")]
const _: () = assert!(
    !faber_emit_rust::STALE_NORMA,
    "stale Norma artifact. Rebuild faber-thin and run scripta/generate-fab-emitters"
);

/// Install the bundle's linked in-process HIR passes idempotently.
///
/// Pass registration is independent of emitter registration and does not require
/// Stage-1-generated emitters. Repeated calls reuse the initial registration
/// without installing duplicate or colliding pass handlers.
pub fn register_passes() {
    static INSTALLED_PASSES: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INSTALLED_PASSES.get_or_init(|| {
        const LINKED_PASSES: &[&'static dyn faber_emitter_api::InProcessPass] = &[];
        faber_emitter_api::register_passes(LINKED_PASSES);
    });
}

/// Install the full bundle's emitters, linked passes, and runtime-cache providers.
///
/// Call this before using the CLI or querying its in-process targets. Generated
/// emitters must be available when this function is linked. Repeated calls
/// reuse the initial registration without installing duplicate plugins.
#[cfg(feature = "all-emitters")]
pub fn register() {
    // Evaluate at code generation so metadata-only checks can use the
    // development stubs, but linking a partial distribution fails.
    const {
        assert!(
            faber_gen_basic::is_available()
                && faber_gen_fortran::is_available()
                && faber_gen_haskell::is_available()
                && faber_gen_pascal::is_available()
                && faber_gen_isa::is_available()
                && faber_gen_odin::is_available()
                && faber_gen_wasm::is_available()
                && faber_gen_wgsl::is_available(),
            "faber-full requires all generated emitters. Run scripta/generate-fab-emitters with faber-thin"
        );
    }
    static INSTALLED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    INSTALLED.get_or_init(install);
}

#[cfg(feature = "all-emitters")]
fn install() {
    faber_cli::runtime_cache::register(faber_cli::runtime_cache::RuntimeCache {
        c: faber_emit_c::build::corpus_cached_runtime,
        invalidate_c: faber_emit_c::build::corpus_invalidate_pch,
        go: || faber_emit_go::build::ensure_cached_go_runtime().ok(),
        rust_norma: faber_emit_rust::embedded_norma_crate_dir,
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
    faber_emitter_api::register(&faber_gen_basic::PLUGIN);
    faber_emitter_api::register(&faber_gen_fortran::PLUGIN);
    faber_emitter_api::register(&faber_gen_haskell::PLUGIN);
    faber_emitter_api::register(&faber_gen_pascal::PLUGIN);
    faber_emitter_api::register(&faber_gen_odin::PLUGIN);
    faber_emitter_api::register(&faber_gen_wasm::PLUGIN);
    faber_emitter_api::register(&faber_gen_wgsl::PLUGIN);
    register_passes();
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
