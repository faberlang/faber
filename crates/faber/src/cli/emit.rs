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

use clap::{Args, ValueEnum};
use radix::module::codegen::Target;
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

    /// Optional NVVM kernel descriptor JSON sidecar (llvm-text only).
    #[cfg(faber_nvvm_emit)]
    #[arg(long = "cuda-descriptor", value_name = "FILE")]
    pub cuda_descriptor: Option<PathBuf>,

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

/// Target spellings accepted by `--target` on `faber emit`, `faber build`,
/// and `faber check`.
///
/// The variant set is a spelling table, not a capability claim: an enum
/// variant can name a backend whose feature is not compiled into the binary,
/// and dispatch refuses such a target through the product gate. Two hidden
/// spellings name in-memory engines rather than output targets; they exist in
/// this table so the artifact commands can refuse them by name with a precise
/// message instead of clap's generic invalid-value error. Parsing an alias normalizes to the same
/// variant; `to_radix` is total and performs no feature, toolchain, or capability check.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, ValueEnum)]
pub enum FaberCliTarget {
    /// Rust backend.
    #[default]
    #[value(name = "rust")]
    HirRust,

    /// Canonical Faber re-emission through the HIR re-emitter. Single-file
    /// only: dispatch refuses `--package` for this spelling.
    #[value(name = "faber", alias = "fab")]
    HirFaber,

    /// TypeScript backend.
    #[value(name = "ts", alias = "typescript")]
    HirTypeScript,

    /// Go backend.
    #[value(name = "go")]
    HirGo,

    /// Python backend.
    #[value(name = "python")]
    HirPython,

    /// Haskell backend.
    #[value(name = "haskell")]
    HirHaskell,

    /// Novelty Free Pascal program (default-off `hir-pascal` feature).
    #[value(name = "pascal", alias = "pas")]
    HirPascal,
    /// Novelty GnuCOBOL 3.2 free-format source (default-off `hir-cobol` feature).
    #[value(name = "cobol", alias = "cob")]
    HirCobol,
    /// Novelty Fortran 2008 program (default-off `hir-fortran` feature).
    #[value(name = "fortran", alias = "f90")]
    HirFortran,
    /// Novelty Odin program (default-off `hir-odin` feature).
    #[value(name = "odin")]
    HirOdin,
    /// C source emission through the HIR backend. The `hir-c` feature is enabled by default in
    /// this package; an explicitly reduced-feature binary can still lack it.
    #[value(name = "c")]
    HirC,

    /// Experimental MIR-backed WebAssembly text target. Emits `.wat` text
    /// only; `wasm` is an alias kept for compatibility (binary conversion is
    /// an external-tool step).
    #[value(name = "wasm-text", alias = "wat", alias = "wasm")]
    MirWasm,

    /// Experimental MIR-backed LLVM text target.
    #[value(name = "llvm-text", alias = "llvm-ir", alias = "llvm")]
    MirLlvm,

    /// Experimental MIR-backed Metal Shading Language source probe.
    #[value(name = "metal-text", alias = "metal")]
    MirMetal,

    /// Experimental MIR-backed WGSL compute-shader source probe.
    #[value(name = "wgsl-text", alias = "wgsl")]
    MirWgsl,

    /// Experimental MIR-backed Racket s-expression probe.
    #[value(name = "sexp", alias = "racket", alias = "lisp")]
    MirSexp,

    /// Novelty MIR-backed classic line-numbered BASIC listing (default-off `mir-basic` feature).
    #[value(name = "basic", alias = "bas")]
    MirBasic,

    /// Experimental EVM deployment bytecode (default-off mir-evm feature).
    #[value(name = "evm")]
    MirEvm,

    /// Swift backend.
    #[value(name = "swift")]
    HirSwift,

    /// HIR artifact serialization target.
    #[value(name = "fhir")]
    HirFhir,

    /// Native host executable product target.
    #[value(name = "llvm-host")]
    MirLlvmHost,

    /// Public Cranelift native object (host triple); `faber build --target clif` links it.
    #[value(name = "clif", alias = "cranelift")]
    MirClif,

    /// In-memory Cranelift engine: `faber run --target clif-jit` only. Named
    /// here so `build` and `emit` can refuse it by name; it lowers exactly as
    /// `clif` does.
    #[value(name = "clif-jit", hide = true)]
    ClifJit,

    /// The MIR interpreter's legacy artifact spelling, retained so `build` and `emit` can refuse it
    /// by name. Source `run` selects interpretation with `--device reference` instead.
    #[value(name = "runner", hide = true)]
    Runner,

    /// Legacy source-backed MIR package artifact runtime.
    #[value(name = "scena", hide = true)]
    MirScena,

    /// Source-independent package MIR text image.
    #[value(name = "fmir-text")]
    MirFmir,

    /// Source-independent package MIR binary image.
    #[value(name = "fmir")]
    MirFmirBinary,
}

impl FaberCliTarget {
    /// Return whether this is the Faber source re-emission spelling.
    ///
    /// The emit dispatcher uses this to select its single-file-only handler. This predicate
    /// neither checks input shape nor enforces that handler's package prohibition.
    pub fn is_faber(self) -> bool {
        matches!(self, Self::HirFaber)
    }

    /// Whether this spelling names an engine that runs in memory and has no build or emit output:
    /// `clif-jit` (Cranelift, in this process) and the legacy `runner` spelling (the MIR
    /// interpreter). `build` and `emit` refuse both by name; source `run` selects the interpreter
    /// with `--device reference`.
    pub fn is_in_memory_engine(self) -> bool {
        matches!(self, Self::ClifJit | Self::Runner)
    }

    /// Map this spelling to compiler identity without checking availability or input policy.
    ///
    /// Every spelling maps, including the engine-only ones: `clif-jit`
    /// lowers exactly as `clif` does (the difference is the execution
    /// route), and `runner` maps onto the MIR interpreter target. Callers
    /// that produce artifacts must refuse those two spellings first
    /// (`is_in_memory_engine`); the mapping itself does not guard them.
    pub fn to_radix(self) -> Target {
        match self {
            FaberCliTarget::HirFaber => Target::HirFaber,
            FaberCliTarget::HirRust => Target::HirRust,
            FaberCliTarget::HirTypeScript => Target::HirTypeScript,
            FaberCliTarget::HirGo => Target::HirGo,
            FaberCliTarget::HirPython => Target::HirPython,
            FaberCliTarget::HirHaskell => Target::HirHaskell,
            FaberCliTarget::HirPascal => Target::HirPascal,
            FaberCliTarget::HirCobol => Target::HirCobol,
            FaberCliTarget::HirFortran => Target::HirFortran,
            FaberCliTarget::HirOdin => Target::HirOdin,
            FaberCliTarget::HirC => Target::HirC,
            FaberCliTarget::MirWasm => Target::MirWasm,
            FaberCliTarget::MirLlvm => Target::MirLlvm,
            FaberCliTarget::MirMetal => Target::MirMetal,
            FaberCliTarget::MirWgsl => Target::MirWgsl,
            FaberCliTarget::MirSexp => Target::MirSexp,
            FaberCliTarget::MirBasic => Target::MirBasic,
            FaberCliTarget::MirEvm => Target::MirEvm,
            FaberCliTarget::HirSwift => Target::HirSwift,
            FaberCliTarget::HirFhir => Target::HirFhir,
            FaberCliTarget::MirLlvmHost => Target::MirLlvmHost,
            FaberCliTarget::MirClif | FaberCliTarget::ClifJit => Target::MirClif,
            // Artifact commands reject engine spellings before this total mapping. Keep the
            // interpreter identity distinct from the compiled Cranelift target above.
            FaberCliTarget::Runner => Target::MirStepper,
            FaberCliTarget::MirScena => Target::MirScena,
            FaberCliTarget::MirFmir => Target::MirFmir,
            FaberCliTarget::MirFmirBinary => Target::MirFmirBinary,
        }
    }
}
