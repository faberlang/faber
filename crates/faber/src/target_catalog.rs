//! Shared Faber target spellings and product-feature report rows.
//!
//! Both `faber targets` and unavailable-target diagnostics use this catalog, so the advertised
//! names and the help list cannot drift apart. Target availability is a product Cargo-feature
//! observation, not a promise of command-route or host-tool support.

use clap::ValueEnum;
use radix::module::codegen::Target;
use std::collections::BTreeSet;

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
    /// C source emission through the HIR backend (default-off `hir-c` feature).
    #[value(name = "c")]
    HirC,

    /// Experimental MIR-backed WebAssembly text target. Emits `.wat` text
    /// only; `wasm` is an alias kept for compatibility (binary conversion is
    /// an external-tool step).
    #[value(name = "wasm-text", alias = "wat", alias = "wasm")]
    MirWasm,

    /// Experimental MIR-backed Metal Shading Language source probe.
    #[value(name = "metal-text", alias = "metal")]
    MirMetal,

    /// Experimental MIR-backed WGSL compute-shader source probe.
    #[value(name = "wgsl-text", alias = "wgsl")]
    MirWgsl,

    #[value(name = "stablehlo", alias = "tpu", alias = "xla")]
    AirStableHlo,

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

    /// Canonical portable HIR `.fab` document (`+++ toml` + `+++ sexp hir`, emit only).
    #[value(name = "hir")]
    HirDocument,

    /// HIR artifact serialization target.
    #[value(name = "fhir")]
    HirFhir,

    /// Public Cranelift native object (host triple); `faber build --target clif` links it.
    #[value(name = "clif", alias = "cranelift")]
    MirClif,

    /// In-memory Cranelift engine: `faber run --target clif-jit` only. Named
    /// here so `build` and `emit` can refuse it by name; it lowers exactly as
    /// `clif` does.
    #[value(name = "clif-jit", hide = true)]
    ClifJit,

    /// The MIR interpreter's legacy artifact spelling, retained so `build` and `emit` can refuse it
    /// by name. Source `run` selects interpretation with `--device interpreter` instead.
    #[value(name = "interpreter", hide = true)]
    Interpreter,

    /// Legacy source-backed MIR package artifact runtime.
    #[value(name = "scena", hide = true)]
    MirScena,

    /// Canonical MIR S-expression document (emit only).
    #[value(name = "mir")]
    MirDocument,

    /// Canonical KIR program S-expression document for the selected
    /// `--kir-target` profile. Emit-only: `build` and `check` refuse the
    /// spelling, and `faber targets` does not report it as a product target.
    #[value(name = "kir")]
    Kir,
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
    /// `clif-jit` (Cranelift, in this process) and the `interpreter` spelling (the MIR
    /// interpreter). `build` and `emit` refuse both by name; source `run` selects the interpreter
    /// with `--device interpreter`.
    pub fn is_in_memory_engine(self) -> bool {
        matches!(self, Self::ClifJit | Self::Interpreter)
    }

    /// Whether this spelling selects the KIR program document route.
    ///
    /// Only `emit` serves it; `build` and `check` refuse it by name. The route
    /// lowers with the neutral Cranelift front-end identity and embeds the KIR
    /// target profile selected by `--kir-target` in the document.
    pub fn is_kir(self) -> bool {
        matches!(self, Self::Kir)
    }

    /// Map this spelling to compiler identity without checking availability or input policy.
    ///
    /// Every spelling maps, including the engine-only ones: `clif-jit`
    /// lowers exactly as `clif` does (the difference is the execution
    /// route), and `interpreter` maps onto the MIR interpreter target. Callers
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
            FaberCliTarget::MirMetal => Target::MirMetal,
            FaberCliTarget::AirStableHlo => Target::AirStableHlo,
            FaberCliTarget::MirWgsl => Target::MirWgsl,
            FaberCliTarget::MirSexp => Target::MirSexp,
            FaberCliTarget::MirBasic => Target::MirBasic,
            FaberCliTarget::MirEvm => Target::MirEvm,
            FaberCliTarget::HirSwift => Target::HirSwift,
            FaberCliTarget::HirDocument | FaberCliTarget::HirFhir => Target::HirFhir,
            FaberCliTarget::MirClif | FaberCliTarget::ClifJit => Target::MirClif,
            // Artifact commands reject engine spellings before this total mapping. Keep the
            // interpreter identity distinct from the compiled Cranelift target above.
            FaberCliTarget::Interpreter => Target::MirStepper,
            FaberCliTarget::MirScena => Target::MirScena,
            // The KIR document route chooses its own KIR target profile; the
            // neutral device-inspection identity admits source analysis and
            // device lowering. Emit dispatch selects the route first and
            // build/check refuse the spelling.
            FaberCliTarget::Kir | FaberCliTarget::MirDocument => Target::MirStepper,
        }
    }
}

/// A CLI-derived emit target and the product feature that controls its availability.
pub struct FaberTargetRowSpec {
    /// Shared backend identity; compatibility spellings can share this value.
    pub target: Target,
    /// Canonical target spelling, except for the explicit `wasm` compatibility row.
    pub name: String,
    /// Faber Cargo feature required for `available=yes`.
    pub feature: &'static str,
}

/// Derive report rows from the emit grammar, preserving variant order.
///
/// Hidden execution spellings and the emit-only MIR and KIR document spellings have
/// no emit row. `wasm` and `wasm-text` deliberately share a target and feature;
/// other clap aliases do not receive separate rows.
///
/// The target's `Display` implementation supplies row names, not clap's primary-name metadata;
/// CLI and neutral spellings must stay aligned. `row_set_equals_cli_selectable_variant_set` checks
/// that agreement independently of this builder. Discovery is driven by the emit grammar rather
/// than `Target::ALL`, so a target with no product spelling is not advertised by accident.
///
/// # Errors
///
/// Returns a mapping error if any included target has neither a required feature nor a product
/// override. No partial row list is returned; this does not check whether the feature is enabled.
pub fn faber_target_row_specs() -> Result<Vec<FaberTargetRowSpec>, String> {
    let mut rows = Vec::new();
    for variant in FaberCliTarget::value_variants() {
        if matches!(
            variant,
            FaberCliTarget::MirScena
                | FaberCliTarget::ClifJit
                | FaberCliTarget::Interpreter
                | FaberCliTarget::HirDocument
                | FaberCliTarget::Kir
                | FaberCliTarget::MirDocument
        ) {
            // Execution engines are not additional emit products. A plain run can try JIT and
            // fall back to interpretation before execution; neither deserves a separate emit row.
            // MIR and KIR are document sinks, not product target rows.
            continue;
        }
        let target = variant.to_radix();
        let feature = faber_row_feature(target)?;
        rows.push(FaberTargetRowSpec {
            target,
            name: target.to_string(),
            feature,
        });
        if matches!(variant, FaberCliTarget::MirWasm) {
            rows.push(FaberTargetRowSpec {
                target,
                name: "wasm".to_string(),
                feature,
            });
        }
    }
    Ok(rows)
}

/// Resolve the Faber feature for a reportable target, or reject an unmapped target.
///
/// Names forward `Target::required_feature` unchanged.
/// Refusing a `None` mapping makes new CLI targets require an explicit reporting policy.
/// The returned name must also be represented in `compiled_features`; this lookup does not verify
/// that a Cargo feature or a corresponding `cfg!` arm actually exists.
///
/// # Errors
///
/// Returns a descriptive string for an ungated target without an explicit product override.
fn faber_row_feature(target: Target) -> Result<&'static str, String> {
    match target {
        other => other.required_feature().ok_or_else(|| {
            format!(
                "CLI target {other} has no faber feature mapping: every \
                 `faber targets` row must name a faber feature (extend \
                 faber_row_feature's overrides)"
            )
        }),
    }
}

/// Collect the report-relevant Faber Cargo features enabled in this binary.
///
/// Each feature returned by the row mapping needs a corresponding `cfg!` arm here, so enabled
/// product features are not confused with neutral target availability. Missing arms silently
/// report their rows unavailable; `every_row_feature_is_compiled_in_the_default_test_build`
/// checks the expected full-targets surface. The set is recomputed, not cached or read from the user's
/// environment, and an empty set is valid for a build without these features. No host probes occur.
pub fn compiled_features() -> BTreeSet<&'static str> {
    let mut compiled = BTreeSet::new();
    if cfg!(feature = "hir-rust") {
        compiled.insert("hir-rust");
    }
    if cfg!(feature = "hir-fhir") {
        compiled.insert("hir-fhir");
    }
    if cfg!(feature = "mir-fmir") {
        compiled.insert("mir-fmir");
    }
    if cfg!(feature = "hir-faber") {
        compiled.insert("hir-faber");
    }
    if cfg!(feature = "hir-go") {
        compiled.insert("hir-go");
    }
    if cfg!(feature = "hir-python") {
        compiled.insert("hir-python");
    }
    if cfg!(feature = "hir-haskell") {
        compiled.insert("hir-haskell");
    }
    if cfg!(feature = "hir-pascal") {
        compiled.insert("hir-pascal");
    }
    if cfg!(feature = "hir-cobol") {
        compiled.insert("hir-cobol");
    }
    if cfg!(feature = "hir-fortran") {
        compiled.insert("hir-fortran");
    }
    if cfg!(feature = "hir-odin") {
        compiled.insert("hir-odin");
    }
    if cfg!(feature = "hir-c") {
        compiled.insert("hir-c");
    }
    if cfg!(feature = "hir-swift") {
        compiled.insert("hir-swift");
    }
    if cfg!(feature = "mir-wasm") {
        compiled.insert("mir-wasm");
    }
    if cfg!(feature = "mir-evm") {
        compiled.insert("mir-evm");
    }
    if cfg!(feature = "mir-clif") {
        compiled.insert("mir-clif");
    }
    if cfg!(feature = "mir-metal") {
        compiled.insert("mir-metal");
    }
    if cfg!(feature = "air-stablehlo") {
        compiled.insert("air-stablehlo");
    }
    if cfg!(feature = "mir-wgsl") {
        compiled.insert("mir-wgsl");
    }
    if cfg!(feature = "mir-sexp") {
        compiled.insert("mir-sexp");
    }
    if cfg!(feature = "mir-basic") {
        compiled.insert("mir-basic");
    }
    if cfg!(feature = "hir-ts") {
        compiled.insert("hir-ts");
    }
    if cfg!(feature = "device-runtime") {
        compiled.insert("device-runtime");
    }
    compiled
}

/// Return the target names this build reports as available in `faber targets`.
pub fn compiled_target_names() -> Result<Vec<String>, String> {
    let compiled = compiled_features();
    Ok(faber_target_row_specs()?
        .into_iter()
        .filter(|spec| compiled.contains(spec.feature))
        .map(|spec| spec.name)
        .collect())
}
