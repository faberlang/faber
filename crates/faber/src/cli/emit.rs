//! Emission arguments and product target spellings shared by `emit`, `build`, and `check`.
//!
//! Clap produces `EmitArgs` and recognizes `FaberCliTarget` names and aliases independently of
//! Cargo features. `to_radix` converts those spellings into compiler target identity, not a proof
//! that a backend is compiled in or that a file/package route exists. Hidden engine names remain
//! parseable so artifact commands can reject them with specific guidance before conversion loses
//! the distinction between `clif` and `clif-jit`.
//!
//! These records carry paths and policy choices, not source text or HIR/MIR state. Defaults and
//! value-enum validation apply only when clap constructs them; direct Rust construction can bypass
//! those checks. Unknown spellings are parse errors; unavailable backends and unsupported input
//! shapes are refused later by dispatch and package target gates.
//!
//! Nothing here reads files, invokes tools, writes output, or terminates the process. Command
//! dispatch in `commands/mod.rs` selects single-file emission in `commands/emit.rs` or package
//! emission in the product library. Those consumers own locale lookup, diagnostics, sinks, and
//! optional formatter/linter processes; compiler target identity lives in `radix::module::codegen`.

use clap::Args;
use faber_cli::target_catalog::FaberCliTarget;
use std::path::PathBuf;

/// Parsed `faber emit` request, including sink and postprocessing policy.
///
/// Clap supplies the Rust target default but does not establish backend availability or validate
/// input paths. Dispatch selects a file/package compiler route before a handler writes output.
/// Constructing this record directly does not compile or validate anything.
#[derive(Args, Debug)]
pub struct EmitArgs {
    /// Use compact diagnostics instead of the default message and help
    #[arg(long)]
    pub no_diagnostics: bool,

    /// Reader/code locale override; `None` leaves selection to source/package/product policy.
    /// The handler resolves the pack, not clap.
    #[arg(long = "locale", value_name = "LOCALE")]
    pub locale: Option<String>,

    /// Message language for diagnostics, independent of code locale. `None` uses the handler's
    /// selected code pack when one is available.
    #[arg(long = "diagnostics-locale", value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,

    /// Compiler output target, defaulting to `rust`; acceptance here does not prove availability.
    #[arg(short = 't', long = "target", value_enum, default_value_t = FaberCliTarget::HirRust)]
    pub target: FaberCliTarget,

    /// Request package mode instead of relying only on target/input autodetection.
    /// Some targets, notably Faber source re-emission, refuse package input.
    #[arg(long)]
    pub package: bool,

    /// Run the target's external formatter after emission; requires an installed supported tool.
    /// Binary targets can refuse this option, and reflection output bypasses text postprocessing.
    #[arg(long)]
    pub format: bool,

    /// Run a linter and auto-fix issues where possible.
    /// This is independent of --format; use both flags if you want formatting + linting.
    #[arg(long)]
    pub linter: bool,

    /// Select GPU reflection JSON instead of the normal artifact. The handler refuses outputs
    /// without reflection metadata; this flag does not make a target device-executable.
    #[arg(long)]
    pub reflection: bool,

    /// Worker count baked into emitted host targets. With no explicit value,
    /// the generated program keeps its existing worker policy (the manifest
    /// `[device] threads` on package routes, otherwise half of the available
    /// cores at runtime, minimum one).
    #[arg(long = "threads", value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,

    /// Optional artifact destination. `Some` requests a file instead of stdout, for both ordinary
    /// output and reflection JSON; `None` leaves the selected output on stdout.
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Input file or package path; empty or a first argument of `-` selects stdin on the
    /// single-file route. Consumers use the first element, not a batch of sources.
    pub input: Vec<String>,

    /// Library-home override for import resolution, shared with the other
    /// package-aware commands (`super::LibraryHomeArgs`); `None` defers to
    /// the manifest `[paths] library_home` and then the embedded home
    #[command(flatten)]
    pub library: super::LibraryHomeArgs,
}
