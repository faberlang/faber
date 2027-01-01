//! Emission arguments and product target spellings shared by `emit`, `build`, and `check`.
//!
//! Clap produces `EmitArgs`; its `--target` keeps the raw spelling, and dispatch normalizes
//! builtin `FaberCliTarget` names and aliases while sending unknown spellings to the external
//! emitter route, independently of Cargo features. `to_radix` converts builtin spellings into
//! compiler target identity, not a proof that a backend is compiled in or that a file/package
//! route exists. Hidden engine names remain parseable so artifact commands can reject them with
//! specific guidance before conversion loses the distinction between `clif` and `clif-jit`.
//!
//! These records carry paths and policy choices, not source text or HIR/MIR state. Defaults apply
//! only when clap constructs them; direct Rust construction can bypass those checks. Unknown
//! target spellings dispatch to the external emitter route; unavailable backends and unsupported
//! input shapes are refused later by dispatch and package target gates.
//!
//! Nothing here reads files, invokes tools, writes output, or terminates the process. Command
//! dispatch in `commands/mod.rs` selects single-file emission in `commands/emit.rs` or package
//! emission in the product library. Those consumers own locale lookup, diagnostics, sinks, and
//! optional formatter/linter processes; compiler target identity lives in `radix::module::codegen`.

use clap::Args;
use std::path::PathBuf;

/// KIR target profile whose descriptor and facts a `--target kir` document embeds.
///
/// Parsing is independent of Cargo features: every profile maps to a
/// `radix-kir` target row, and lowering reads only that row's facts. Whether a
/// printer for the profile is compiled in does not affect document emission.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
pub enum KirTargetProfile {
    /// Host Cranelift row (subgroup width 1, no shared memory).
    #[default]
    #[value(name = "cranelift")]
    Cranelift,
    /// Apple GPU Metal row.
    #[value(name = "metal")]
    Metal,
    /// NVIDIA SM 8.0 PTX row.
    #[value(name = "nvptx", alias = "nvptx-sm80")]
    NvptxSm80,
    /// AMD CDNA3 `gfx942` row.
    #[value(name = "amdgcn", alias = "amdgcn-gfx942")]
    AmdgcnGfx942,
    /// WebGPU WGSL row.
    #[value(name = "wgsl")]
    Wgsl,
}

impl KirTargetProfile {
    /// Canonical KIR target id this profile selects.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Cranelift => "cranelift",
            Self::Metal => "metal",
            Self::NvptxSm80 => "nvptx-sm80",
            Self::AmdgcnGfx942 => "amdgcn-gfx942",
            Self::Wgsl => "wgsl",
        }
    }
}

/// Parsed `faber emit` request, including sink and postprocessing policy.
///
/// Clap supplies the Rust target default but does not establish backend availability or validate
/// input paths. Dispatch selects a file/package compiler route before a handler writes output.
/// Constructing this record directly does not compile or validate anything.
#[derive(Args, Debug)]
pub struct EmitArgs {
    /// Shared kernel admission and lowering policy.
    #[command(flatten)]
    pub kernel: super::KernelPolicyArgs,

    /// Shared diagnostic presentation, locale, and warning-promotion policy.
    #[command(flatten)]
    pub diagnostics: super::DiagnosticsArgs,

    /// Reader locale policy; `None` preserves source/package/product defaults.
    #[command(flatten)]
    pub source: super::SourcePolicyArgs,

    /// Compiler output target spelling, defaulting to `rust`; acceptance here does not prove
    /// availability. A spelling that names no builtin target resolves to an external
    /// `faber-emit-<name>` plugin during dispatch.
    #[arg(short = 't', long = "target", default_value = "rust")]
    pub target: String,

    /// Emit ISA assembly text instead of an object file.
    #[arg(long)]
    pub asm: bool,

    /// KIR target profile whose document `--target kir` emits. Required with
    /// `--target kir`, and refused with every other target.
    #[arg(long = "kir-target", value_enum)]
    pub kir_target: Option<KirTargetProfile>,

    /// Emit only the target library surface, omitting the host entry.
    #[arg(long = "library")]
    pub emit_library: bool,

    /// Include co-located `+++ faber test` sections and standalone `*.proba` suites when the
    /// selected external emitter plugin advertises `test_emission` support.
    #[arg(long = "with-tests")]
    pub with_tests: bool,

    /// Opt in to experimental BFAB v1 binary HIR package transport for external emitter plugins.
    #[arg(long = "experimental-bfab")]
    pub experimental_bfab: bool,

    /// Internal transport for plugins requiring an AIR-only module with positional tuples.
    #[arg(long, hide = true)]
    pub internal_standalone_air: bool,

    /// Internal transport for self-contained MIR.
    #[arg(long, hide = true)]
    pub internal_mir_arena: bool,

    /// Internal transport for a negotiated external HIR lowering profile.
    #[arg(long, hide = true)]
    pub internal_hir_host_float_widen: bool,

    /// Internal transport for Canonical HIR `format 1` encoding.
    #[arg(long, hide = true)]
    pub internal_hir_canonical: bool,

    /// Internal opt-in selector for the Format 2 HIR text writer (`--target hir` only; the
    /// spike accepts only `2`).
    #[arg(long = "hir-format", hide = true, value_name = "FORMAT")]
    pub hir_format: Option<u32>,

    /// Internal transport for Canonical LIR `format 1` encoding.
    #[arg(long, hide = true)]
    pub internal_lir_canonical: bool,

    /// Explicit opt-in in-place section cache refresh (`--target hir`, `--target air`, or an
    /// external plugin that declares `cache_section`). Appends or replaces the file's
    /// freshness-stamped section (`+++ sexp hir sha256:<digest>`, `+++ sexp air sha256:<digest>`,
    /// or `+++ lean model sha256:<digest>`) without modifying any other section. Rejects
    /// `-o` / `--output`.
    #[arg(long)]
    pub cache: bool,

    /// Package vs single-file routing override; neither flag keeps automatic detection.
    #[command(flatten)]
    pub routing: super::PackageRoutingArgs,

    /// Run the target's external formatter after emission; requires an installed supported tool.
    /// Binary targets can refuse this option, and reflection output bypasses text postprocessing.
    #[arg(long)]
    pub format: bool,

    /// Run a linter and auto-fix issues where possible.
    /// This is independent of --format; use both flags if you want formatting + linting.
    #[arg(long)]
    pub linter: bool,

    /// Disable reading from or writing to the local IR/output cache for this invocation.
    #[arg(long = "no-ir-cache")]
    pub no_ir_cache: bool,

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
    /// output and reflection JSON; `None` leaves the selected output on stdout. Conflicts with
    /// `--out-dir`.
    #[arg(short = 'o', long = "output")]
    pub output: Option<PathBuf>,

    /// Optional bundle output directory for multi-file external target emission (required for
    /// companion `--with-tests` layouts). Conflicts with `-o` / `--output`.
    #[arg(long = "out-dir", value_name = "DIR")]
    pub out_dir: Option<PathBuf>,

    /// Ordered HIR transformation pass to run before target emission (repeatable; preserves order).
    #[arg(short = 'p', long = "pass", value_name = "NAME", action = clap::ArgAction::Append)]
    pub passes: Vec<String>,

    /// Input file or package path, or `-` to read one source document from stdin.
    /// Consumers use the first element, not a batch of sources.
    #[arg(required = true, value_name = "PATH")]
    pub input: Vec<String>,

    /// Library-home override for import resolution, shared with the other
    /// package-aware commands (`super::LibraryHomeArgs`); `None` defers to
    /// the manifest `[paths] library_home` and then the embedded home
    #[command(flatten)]
    pub library: super::LibraryHomeArgs,
}
