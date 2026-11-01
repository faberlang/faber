//! Shared target discovery, filename suffixes, and command-capability metadata.
//!
//! Target identity, canonical spelling, declared native leaves, and feature availability belong to
//! `crate::codegen::Target`. This module selects the discoverable rows and describes workflow
//! support for the Radix and Faber service surfaces; it neither compiles nor probes host tools or
//! devices.
//!
//! Discovery order is stable within this table and includes unavailable targets. Capability lookup
//! masks build/run/package support when the target is not compiled in, but retains semantic
//! checking and the explanatory note. A row is not proof that a particular program or host
//! toolchain works. Faber's product printer in `faber/src/commands/targets.rs` further adjusts run
//! reachability and product-feature availability. Callers own rendering; these queries do no file
//! or process I/O.

/// Presentation-ordered selection of the target universe, independent of enabled features.
///
/// AMD emission and the legacy runtime are deliberately hidden, as is the interpreter variant,
/// which has no selectable source-emission CLI spelling. The
/// `discoverable_targets_equal_universe_minus_hidden` test in `services_test.rs` pins the selection
/// against `Target::ALL`, so a new variant requires an explicit discovery decision.
const DISCOVERABLE_TARGET_ROWS: [crate::codegen::Target; 24] = [
    crate::codegen::Target::HirRust,
    crate::codegen::Target::MirFmir,
    crate::codegen::Target::MirFmirBinary,
    crate::codegen::Target::HirFaber,
    crate::codegen::Target::HirFhir,
    crate::codegen::Target::HirGo,
    crate::codegen::Target::HirSwift,
    crate::codegen::Target::HirPython,
    crate::codegen::Target::HirHaskell,
    crate::codegen::Target::HirPascal,
    crate::codegen::Target::HirCobol,
    crate::codegen::Target::HirFortran,
    crate::codegen::Target::HirOdin,
    crate::codegen::Target::HirC,
    crate::codegen::Target::MirWasm,
    crate::codegen::Target::MirLlvm,
    crate::codegen::Target::MirLlvmHost,
    crate::codegen::Target::MirClif,
    crate::codegen::Target::MirMetal,
    crate::codegen::Target::MirWgsl,
    crate::codegen::Target::MirSexp,
    crate::codegen::Target::MirBasic,
    crate::codegen::Target::MirEvm,
    crate::codegen::Target::HirTypeScript,
];

/// Declared command support for one target on one service surface.
///
/// Values returned by the lookup functions are masked by compiled-in target availability. They do
/// not probe external tools, promise complete language coverage, or replace the product's own route
/// checks. Faber's printer may override these values, notably `run`, for its executable routes.
pub struct TargetCapabilities {
    /// Whether semantic checking is advertised; retained even when the backend is unavailable.
    pub check: bool,
    /// Whether the selected surface advertises a build/emission route, not just target identity.
    pub build: bool,
    /// Whether the service row advertises execution; Faber rows leave this false for product
    /// policy.
    pub run: bool,
    /// Whether package workflows are advertised for the selected surface.
    pub package: bool,
    /// Explanatory prose retained even for unavailable targets; not a structured capability key.
    pub note: &'static str,
}

/// Workflow policy to use when looking up a target's capability row.
///
/// This selects metadata, not a backend feature set or a compilation session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetCommandSurface {
    /// Module-level service policy, including notes delegating product-only workflows to Faber.
    Radix,
    /// Faber package-workflow policy before the product printer's own route adjustments.
    Faber,
}

/// Return the shared, presentation-ordered discovery selection.
///
/// Includes targets whose backend feature is disabled; query availability separately. Hidden
/// variants are omitted but still accepted by the metadata lookup functions. The returned slice is
/// static and does not depend on the host or current working directory.
#[must_use]
pub fn discoverable_targets() -> &'static [crate::codegen::Target] {
    &DISCOVERABLE_TARGET_ROWS
}

/// Return the output filename suffix without a leading dot, including for hidden targets.
///
/// Suffixes may contain dots (`fmir.txt`) or describe non-text output (`o`). This is naming
/// metadata, not an availability check or a promise that source emission supports the target.
#[must_use]
pub fn target_extension(target: crate::codegen::Target) -> &'static str {
    match target {
        crate::codegen::Target::MirStepper => "stepper",
        crate::codegen::Target::HirRust => "rs",
        crate::codegen::Target::HirFaber => "fab",
        crate::codegen::Target::HirTypeScript => "ts",
        crate::codegen::Target::HirGo => "go",
        crate::codegen::Target::HirSwift => "swift",
        crate::codegen::Target::HirPython => "py",
        crate::codegen::Target::HirHaskell => "hs",
        crate::codegen::Target::HirPascal => "pas",
        crate::codegen::Target::HirCobol => "cob",
        crate::codegen::Target::HirFortran => "f90",
        crate::codegen::Target::HirOdin => "odin",
        crate::codegen::Target::HirC => "c",
        crate::codegen::Target::MirWasm => "wat",
        crate::codegen::Target::MirLlvm | crate::codegen::Target::MirAmd => "ll",
        crate::codegen::Target::MirLlvmHost => "run",
        crate::codegen::Target::MirClif => "o",
        crate::codegen::Target::MirMetal => "metal",
        crate::codegen::Target::MirWgsl => "wgsl",
        crate::codegen::Target::MirSexp => "rkt",
        crate::codegen::Target::MirBasic => "bas",
        crate::codegen::Target::MirEvm => "evm",
        crate::codegen::Target::MirScena => "scena",
        crate::codegen::Target::MirFmir => "fmir.txt",
        crate::codegen::Target::MirFmirBinary => "fmir",
        crate::codegen::Target::HirFhir => "fhir",
    }
}

/// Return the target's declared native-leaf families, independent of compiled-in availability.
///
/// An empty slice means no native leaves are declared: shared codegen rejects their use with
/// `leaf_unsupported_on_target`. A declaration does not prove a host can provide that capability.
#[must_use]
pub fn target_leaves(target: crate::codegen::Target) -> &'static [crate::codegen::Leaf] {
    target.supported_leaves()
}

/// Format declared leaf spellings in target-owned order, separated by commas without spaces.
///
/// Returns `-` when the target declares no leaves. This allocates a label without probing a host.
#[must_use]
pub fn target_leaves_label(target: crate::codegen::Target) -> String {
    let leaves = target_leaves(target);
    if leaves.is_empty() {
        "-".to_owned()
    } else {
        leaves
            .iter()
            .map(|leaf| leaf.as_str())
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Return the canonical CLI spelling owned by [`crate::codegen::Target`].
///
/// Includes hidden and unavailable variants, whether or not they occur in [`discoverable_targets`].
#[must_use]
pub fn target_name(target: crate::codegen::Target) -> &'static str {
    target.as_str()
}

/// Return the availability-masked capability row for the Radix service surface.
///
/// Equivalent to [`target_capabilities_for_surface`] with [`TargetCommandSurface::Radix`]. File
/// emission support and package support are separate; this does not describe backend maturity.
#[must_use]
pub fn target_capabilities(target: crate::codegen::Target) -> TargetCapabilities {
    target_capabilities_for_surface(TargetCommandSurface::Radix, target)
}

/// Return declared workflow support for `surface`, masked by the target's feature availability.
///
/// An unavailable backend loses build, run, and package flags but retains checking and its note.
/// Hidden variants are accepted. Faber rows leave `run` false because the product owns execution
/// reachability; consult its printer rather than treating this row as the final `faber targets`
/// output. No host tool, runtime, or device checks are performed.
#[must_use]
pub fn target_capabilities_for_surface(
    surface: TargetCommandSurface,
    target: crate::codegen::Target,
) -> TargetCapabilities {
    let capabilities = match surface {
        TargetCommandSurface::Radix => radix_target_capabilities(target),
        TargetCommandSurface::Faber => faber_target_capabilities(target),
    };
    if target.is_available() {
        capabilities
    } else {
        // A capability row describes the command contract, but a target that
        // is not compiled into this binary cannot honestly claim that it can
        // build, run, or package. Keep `check=yes`: semantic checking remains
        // target-neutral, while all target-owned output/workflow operations
        // fail closed at the dispatch boundary with `target_unavailable`.
        TargetCapabilities { build: false, run: false, package: false, ..capabilities }
    }
}

/// Define the unmasked module-service policy; product-only routes remain delegated in the notes.
fn radix_target_capabilities(target: crate::codegen::Target) -> TargetCapabilities {
    match target {
        crate::codegen::Target::MirStepper => TargetCapabilities {
            check: true,
            build: false,
            run: true,
            package: false,
            note: "core MIR interpreter target; use faber script/faber test rather than source emit",
        },
        crate::codegen::Target::HirRust => TargetCapabilities {
            check: true,
            build: true,
            run: true,
            package: true,
            note: "primary backend; full package build via `faber build`; `faber run` interprets source rather than running the Rust build",
        },
        crate::codegen::Target::HirFaber => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "canonical Faber re-emission for compiler inspection; package compilation not supported",
        },
        crate::codegen::Target::HirGo
        | crate::codegen::Target::HirSwift
        | crate::codegen::Target::HirPython
        | crate::codegen::Target::HirHaskell
        | crate::codegen::Target::HirTypeScript => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "file emission supported; package compilation not yet supported",
        },
        crate::codegen::Target::HirPascal => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "novelty HIR-backed Free Pascal program (scalar subset: int, float, bool, control flow, calls, print; fail-closed); default-off `hir-pascal` feature",
        },
        crate::codegen::Target::HirCobol => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "novelty GnuCOBOL 3.2 free-format emit (integer scalars, structured control flow, functions, print; fail-closed); default-off `hir-cobol` feature",
        },
        crate::codegen::Target::HirFortran => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "novelty HIR-backed Fortran 2008 program (scalar subset plus rank-1 fixed-shape tensors; fail-closed); default-off `hir-fortran` feature",
        },
        crate::codegen::Target::HirOdin => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "novelty HIR-backed Odin program (scalar-and-print registration spike; fail-closed); default-off `hir-odin` feature",
        },
        crate::codegen::Target::HirC => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "preview: readable C from checked HIR, output matches the runner, no undefined behavior emitted, unsupported constructs rejected by name; build with GCC or Clang; default in faber, outside full-targets",
        },
        crate::codegen::Target::MirWasm => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "supported MIR-backed WAT emit (fail-closed subset); binary conversion via external wat2wasm/wasm-tools; external host + faber_* imports; not faber run/package",
        },
        crate::codegen::Target::MirLlvm => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "supported MIR-backed LLVM IR staging (fail-closed subset); external toolchain verify/link; not native codegen or package runtime",
        },
        crate::codegen::Target::MirLlvmHost => TargetCapabilities {
            check: true,
            build: false,
            run: false,
            package: false,
            note: "native host executable product target delegated to `faber build --target llvm-host`; radix emit rejects this target",
        },
        crate::codegen::Target::MirClif => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "public MIR-backed Cranelift native object for the host triple (fail-closed subset; named gaps); linked against the `runtime/clif` archive by `faber build --target clif`",
        },
        crate::codegen::Target::MirAmd => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "MIR-backed AMDGPU LLVM IR emit for the explicit gfx942 row (mir-amd feature); NOT discoverable until the leaf proves a truthful baseline (OQ2 deferred target-support-matrix posture)",
        },
        crate::codegen::Target::MirMetal => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "supported MIR-backed Metal compute shader source (fail-closed device-safe subset); not GPU launch or package runtime",
        },
        crate::codegen::Target::MirWgsl => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "supported MIR-backed WGSL compute shader source (fail-closed device-safe subset); external naga validate; not GPU launch or package runtime",
        },
        crate::codegen::Target::MirSexp => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "supported MIR-backed Racket validation target (fail-closed subset); run via external racket; not a package runtime",
        },
        crate::codegen::Target::MirEvm => TargetCapabilities {
            check: true,
            build: false,
            run: false,
            package: false,
            note: "experimental Shanghai contracts with static scalar ABI; emit only; no storage or external calls; default-off mir-evm",
        },
        crate::codegen::Target::MirBasic => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "novelty MIR-backed classic line-numbered BASIC listing (Commodore 64 BASIC V2 compatible scalar subset; fail-closed); default-off `mir-basic` feature",
        },
        crate::codegen::Target::MirScena => TargetCapabilities {
            check: true,
            build: false,
            run: false,
            package: false,
            note: "hidden legacy package runtime delegated to `faber build --target scena`; radix emit rejects this target",
        },
        crate::codegen::Target::MirFmir => TargetCapabilities {
            check: true,
            build: false,
            run: false,
            package: false,
            note: "delegated to `faber build --target fmir-text`; radix emit rejects package MIR image targets",
        },
        crate::codegen::Target::MirFmirBinary => TargetCapabilities {
            check: true,
            build: false,
            run: false,
            package: false,
            note: "delegated to `faber build --target fmir`; radix emit rejects package MIR image targets",
        },
        crate::codegen::Target::HirFhir => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: false,
            note: "portable analyzed HIR artifact via `radix emit -t fhir`; re-import through loader, no package or execution surface",
        },
    }
}

/// Adapt module-service defaults for Faber's package and device workflows.
///
/// Leave `run` false even for executable routes: the product printer derives that flag from its
/// own command-routing policy. This avoids maintaining a second execution-route list here. The
/// outer lookup applies feature availability after these overrides.
fn faber_target_capabilities(target: crate::codegen::Target) -> TargetCapabilities {
    let mut capabilities = radix_target_capabilities(target);
    capabilities.run = false;
    match target {
        crate::codegen::Target::MirScena => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "hidden legacy source-backed MIR package runtime; use `fmir-text` or `fmir` for package MIR artifacts",
        },
        crate::codegen::Target::MirFmir => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "source-independent package MIR image via `faber build --target fmir-text`; `faber run` does not take the image",
        },
        crate::codegen::Target::MirFmirBinary => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "compact package MIR binary image via `faber build --target fmir`; `faber run` does not take the image",
        },
        crate::codegen::Target::HirGo => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "file emission; `faber build` on a package writes a self-contained Go module (`go` from PATH); `faber run --target go` builds and runs it",
        },
        crate::codegen::Target::HirTypeScript => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "file emission; `faber build` on a package writes a self-contained Node project (`tsc` and `node` from PATH); `faber run --target ts` builds and runs it",
        },
        crate::codegen::Target::HirC => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "preview: readable C from checked HIR, output matches the runner, no undefined behavior emitted, unsupported constructs rejected by name; `faber build` on a package writes one C translation unit per module and builds a native binary with the host C compiler (`cc`, `gcc` or `clang` from PATH); default in faber, outside full-targets",
        },
        crate::codegen::Target::HirFhir => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "portable FHIR package envelope via `faber build --target fhir`; `faber run` does not load the envelope",
        },
        // Faber device execution uses runtime backends rather than
        // target-specific text emitters. These rows describe the runtime
        // surface: `faber run --device <metal|cuda>` on the package source
        // (the FMIR image runner refuses an explicit device);
        // `-t metal-text` / `-t llvm-text` remain emit-only.
        crate::codegen::Target::MirMetal => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "Metal device execution via `faber run --device metal` (in process, Apple GPUs); `-t metal-text` remains emit-only",
        },
        crate::codegen::Target::MirLlvm => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "CUDA device execution via `faber run --device cuda` (in process through the NVIDIA driver; PTX built at run time with clang's NVPTX target; whole-tensor kernels, lane-form kernels execute through the NVVM lane emitter (statements, control flow, genus parameters, bounds faults, constant throws)); `-t llvm-text` remains emit-only",
        },
        crate::codegen::Target::HirRust => capabilities,
        // This row advertises the product's native executable route, not ordinary module emission.
        // Toolchain and host-triple admission belong to that builder; this static table does not
        // establish that the required executables or runtime archive exist on the current host.
        crate::codegen::Target::MirLlvmHost => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "native host executable via `faber build --target llvm-host` (MIR-to-LLVM emitter + llvm-as/clang from PATH + faber-host-llvm runtime archive on the local host triple); `faber run --target llvm-host` builds and runs it",
        },
        _ => {
            capabilities.package = false;
            capabilities
        }
    }
}
