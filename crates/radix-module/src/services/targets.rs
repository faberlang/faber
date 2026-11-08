//! Target discovery, artifact suffixes, native-leaf declarations, and command capability metadata.
//!
//! `crate::codegen::Target` owns target identity, spellings, supported leaves, and compiled-in
//! availability. This module projects that identity into ordered discovery rows and separate Radix
//! and Faber command policies. A row is descriptive metadata, not a dispatch permit or a guarantee
//! that a particular program, host toolchain, or device is supported.
//!
//! Discovery retains unavailable targets; capability lookup masks build/run/package when the target
//! feature is absent but preserves check and explanatory notes. Product adapters may further mask
//! features and derive run support from their actual routes; see `faber`'s `commands/targets.rs`.
//! These queries do no I/O, printing, compilation, or host probing. Actual admission and emission
//! remain in the driver/codegen paths; product build and execution orchestration live elsewhere.
//! Extension and leaf queries are total even for hidden or unavailable variants. Discovery is only
//! a presentation selection: consumers must query availability and the intended command surface
//! separately rather than use row membership as an admission test.

/// Presentation-ordered selection from `Target::ALL`, independent of compiled-in availability.
///
/// AMD emission is deliberately undiscoverable, the legacy package runtime is hidden, and the
/// interpreter is not a source-emission row. The service test
/// `discoverable_targets_equal_universe_minus_hidden` pins those three exclusions against the
/// target universe so a new variant cannot silently disappear from discovery.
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

/// Command-policy flags for a target on a selected reporting surface.
///
/// Returned rows are availability-masked by [`target_capabilities_for_surface`]. They describe
/// routes, not language coverage or backend maturity. Public fields allow product adapters to
/// refine the row for their own compiled features and execution routes. The flags are independent:
/// `check` does not imply `build`, and an artifact suffix or emitter can exist even when `build`
/// is false on this reporting surface.
pub struct TargetCapabilities {
    /// Whether source checking is advertised; retained even when the target backend is absent.
    /// This is not a promise that all target-specific lowering or legality checks will pass.
    pub check: bool,
    /// Whether this surface advertises artifact production. Depending on the target this means
    /// file emission or a product build route, not necessarily a native executable.
    pub build: bool,
    /// Whether this row advertises execution. Shared Faber rows deliberately set this false;
    /// the product report recomputes it from actual command routes.
    pub run: bool,
    /// Whether package workflows are advertised by this surface; false for file-only routes.
    /// Toolchain presence and acceptance of a particular package are not checked here.
    pub package: bool,
    /// Static explanatory prose retained even for unavailable targets. This is report text,
    /// not a stable machine-readable capability key or an availability probe.
    pub note: &'static str,
}

/// Select which command policy a capability query describes, not which backend is enabled.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetCommandSurface {
    /// Compiler-facing file-emission policy, also used by [`target_capabilities`].
    Radix,
    /// Product build/package policy; execution flags are refined by the Faber adapter.
    Faber,
}

/// Borrow the ordered discoverable target list, including targets whose features are disabled.
///
/// Order is report presentation order, not preference or compilation order. The list omits the
/// hidden AMD/legacy-runtime targets and the interpreter; it is not the full `Target::ALL` set.
/// Query capabilities and availability separately before reporting usable workflows.
#[must_use]
pub fn discoverable_targets() -> &'static [crate::codegen::Target] {
    &DISCOVERABLE_TARGET_ROWS
}

/// Return the artifact suffix without a leading dot, including for hidden/unavailable targets.
///
/// Compound suffixes such as `fmir.txt` are intentional. A suffix is only a naming convention:
/// it does not establish that file emission exists for the target or that the output is text.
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

/// Borrow the target's declared native-effect leaf families in target-owned order.
///
/// Delegates to `Target::supported_leaves` without probing the host or feature availability.
/// Empty means no native leaf family is declared, so shared codegen rejects any such use with
/// `leaf_unsupported_on_target`; a nonempty list is not evidence of installed host support.
#[must_use]
pub fn target_leaves(target: crate::codegen::Target) -> &'static [crate::codegen::Leaf] {
    target.supported_leaves()
}

/// Render declared leaf spellings in target order, comma-separated with no spaces.
///
/// Returns `"-"` for an empty declaration list. The label is report text and does not probe
/// whether any of the named effects can execute on the current host.
#[must_use]
pub fn target_leaves_label(target: crate::codegen::Target) -> String {
    let mut label = String::new();
    for leaf in target_leaves(target) {
        if !label.is_empty() {
            label.push(',');
        }
        label.push_str(leaf.as_str());
    }
    if label.is_empty() { "-".to_owned() } else { label }
}

/// Return the canonical CLI spelling owned by [`crate::codegen::Target`].
///
/// Includes hidden and unavailable variants, whether or not they occur in [`discoverable_targets`].
#[must_use]
pub fn target_name(target: crate::codegen::Target) -> &'static str {
    target.as_str()
}

/// Return compiler-facing command metadata with compiled-in availability applied.
///
/// Equivalent to [`target_capabilities_for_surface`] with [`TargetCommandSurface::Radix`].
/// File emission and package support are separate flags; neither measures language coverage.
#[must_use]
pub fn target_capabilities(target: crate::codegen::Target) -> TargetCapabilities {
    target_capabilities_for_surface(TargetCommandSurface::Radix, target)
}

/// Return a surface-specific row, masking target-owned workflows when its feature is absent.
///
/// Lookup is total, including hidden targets. An unavailable target loses `build`, `run`, and
/// `package`, but retains `check` and `note`. Availability comes from `Target::is_available`, not
/// external-tool or device discovery. Product adapters can impose stricter feature masks and
/// replace execution flags; this service does not enforce command admission itself.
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
        // Missing backend code rules out its output workflows, but does not remove semantic
        // checking from the command surface. Retaining `check` advertises that command, not
        // acceptance of every program: explicit backend checking can still refuse source.
        // Dispatch, rather than this descriptive table, enforces target availability.
        TargetCapabilities { build: false, run: false, package: false, ..capabilities }
    }
}

/// Unmasked baseline policy; keep exhaustive matching so every target gets an explicit answer.
/// Feature masking belongs to the public query so both command surfaces use the same rule.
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

/// Refine baseline metadata for product build/package routes, before availability masking.
///
/// All returned `run` flags are false: the Faber targets adapter derives that column from its
/// actual execution routes. This avoids maintaining a competing execution-target inventory here.
/// Package support is inherited only for explicitly selected rows; the fallback clears it.
/// Product package support can differ from file-emission support, notably for portable images
/// and native host output. Do not infer either policy solely from the other surface's row.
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
        // The executable route belongs to the product's package-to-LLVM builder, not the
        // text emitter. Reporting build/package here does not probe the host triple, LLVM
        // tools, or runtime archive; those failures are diagnosed by the product builder.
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
