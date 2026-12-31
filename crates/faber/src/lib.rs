//! Thin product facade for `faber` that wires the build-time precompiled CLIF
//! standard-library archive and symbol tables into [`faber_cli_core`] before
//! launching the CLI or registering the CLIF JIT runtime.

pub use faber_cli_core::*;

/// In-tree device, GPU, and cluster CLI execution runtime.
#[cfg(all(feature = "run", feature = "device-runtime"))]
#[doc(hidden)]
pub use faber_device_cli as device_cli;

/// Register the build-time precompiled CLIF standard-library archive and symbol
/// hooks into `faber_cli_core` when `mir-clif` and `prebuilt-clif-runtime` are enabled.
pub fn install_prebuilt_clif_std() {
    #[cfg(all(feature = "mir-clif", feature = "prebuilt-clif-runtime"))]
    faber_cli_core::package::clif_std::register_prebuilt_clif_std(
        faber_clif_std::PREBUILT_CLIF_STD,
        faber_clif_std::symbols,
        faber_clif_std::signatures,
    );
}

/// Package discovery, locale policy, compilation, build, and execution workflows.
pub mod package {
    pub use faber_cli_core::package::*;

    /// Register the linked CLIF runtime (and prebuilt Norma symbols when enabled) with the JIT.
    #[cfg(feature = "mir-clif")]
    pub fn register_clif_runtime() {
        crate::install_prebuilt_clif_std();
        faber_cli_core::package::register_clif_runtime();
    }

    /// Return the full linked CLIF runtime and Norma symbol table for in-process JIT emission.
    #[cfg(feature = "mir-clif")]
    pub fn clif_runtime_symbols() -> Vec<(&'static str, *const u8)> {
        crate::install_prebuilt_clif_std();
        faber_cli_core::package::clif_runtime_symbols()
    }
}

/// Run the `faber` command-line interface for the current process.
pub fn run_cli() {
    install_prebuilt_clif_std();
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    faber_device_cli::install_device_cli_hooks();
    faber_corpus::install_corpus_hooks();
    faber_cli_core::run_cli();
}

/// Run the process-owning CLI with an explicit OS argument vector.
pub fn run_cli_with_args<I, T>(args: I)
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
{
    install_prebuilt_clif_std();
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    faber_device_cli::install_device_cli_hooks();
    faber_corpus::install_corpus_hooks();
    faber_cli_core::run_cli_with_args(args);
}

/// Parse and dispatch an invocation only if `allow` accepts its classification.
pub fn run_cli_with_args_filtered<I, T, F>(args: I, allow: F) -> bool
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString>,
    F: FnOnce(CliInvocation) -> bool,
{
    install_prebuilt_clif_std();
    #[cfg(all(feature = "run", feature = "device-runtime"))]
    faber_device_cli::install_device_cli_hooks();
    faber_corpus::install_corpus_hooks();
    faber_cli_core::run_cli_with_args_filtered(args, allow)
}
