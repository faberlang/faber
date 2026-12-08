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
/// interpreter and retired FMIR CLI targets are not source-emission rows. The service test
/// `discoverable_targets_equal_universe_minus_hidden` pins those exclusions against the
/// target universe so a new variant cannot silently disappear from discovery.
const DISCOVERABLE_TARGET_ROWS: [crate::codegen::Target; 13] = [
    crate::codegen::Target::HirRust,
    crate::codegen::Target::HirFaber,
    crate::codegen::Target::HirFhir,
    crate::codegen::Target::HirGo,
    crate::codegen::Target::HirSwift,
    crate::codegen::Target::HirPython,
    crate::codegen::Target::HirC,
    crate::codegen::Target::MirWasm,
    crate::codegen::Target::MirClif,
    crate::codegen::Target::MirMetal,
    crate::codegen::Target::AirStableHlo,
    crate::codegen::Target::MirSexp,
    crate::codegen::Target::HirTypeScript,
];

/// Command-policy flags for a target on a selected reporting surface.
///
/// Returned rows are availability-masked by [`target_capabilities_for_surface`]. They describe
/// routes, not language coverage or backend maturity. Public fields allow product adapters to
/// refine the row for their own compiled features and execution routes. The flags are independent:
/// `check` does not imply `build`, and an artifact suffix or emitter can exist even when `build`
/// is false on this reporting surface.
#[allow(clippy::struct_excessive_bools)] // WHY: check, build, run and package are independent answers.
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
        crate::codegen::Target::HirC => "c",
        crate::codegen::Target::MirWasm => "wat",
        crate::codegen::Target::MirAmd => "ll",
        crate::codegen::Target::MirClif => "o",
        crate::codegen::Target::MirMetal => "metal",
        crate::codegen::Target::AirStableHlo => "mlir",
        crate::codegen::Target::MirSexp => "rkt",
        crate::codegen::Target::MirScena => "scena",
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
    let capabilities = unmasked_target_capabilities(surface, target);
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

/// Unmasked baseline policy for both reporting surfaces; keep exhaustive matching so every target
/// declares both its Radix file-emission row and its Faber product row together.
///
/// All returned Faber `run` flags are false: the Faber targets adapter derives that column from
/// its actual execution routes so no competing execution-target inventory lives here.
/// Feature masking belongs to [`target_capabilities_for_surface`] so both surfaces share one rule.
fn unmasked_target_capabilities(surface: TargetCommandSurface, target: crate::codegen::Target) -> TargetCapabilities {
    let (radix, faber) = match target {
        crate::codegen::Target::MirStepper => {
            let note = "core MIR interpreter target; use faber script/faber test rather than source emit";
            (
                TargetCapabilities { check: true, build: false, run: true, package: false, note },
                TargetCapabilities { check: true, build: false, run: false, package: false, note },
            )
        }
        crate::codegen::Target::HirRust => (
            TargetCapabilities {
                check: true,
                build: true,
                run: true,
                package: true,
                note: "primary backend; full package build via `faber build`; `faber run` interprets source rather than running the Rust build",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "Rust HIR backend; full Cargo package build via `faber build --target rust`; `faber run` does not run the Rust build",
            },
        ),
        crate::codegen::Target::HirFaber => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "canonical Faber re-emission for compiler inspection; package compilation not supported",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "canonical Faber re-emission for compiler inspection; single-file only, package compilation not supported",
            },
        ),
        crate::codegen::Target::HirGo => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "file emission supported; package compilation not yet supported",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "file emission; `faber build` on a package writes a self-contained Go module (`go` from PATH); `faber run --target go` builds and runs it",
            },
        ),
        crate::codegen::Target::HirSwift => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "file emission supported; package compilation not yet supported",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "file emission; `faber build --target swift` on a package folds local modules into one `.swift` file; `faber run --target swift` builds and runs it (`swift` from PATH)",
            },
        ),
        crate::codegen::Target::HirPython => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "file emission supported; package compilation not yet supported",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "file emission; `faber build --target python` on a package writes `main.py` and sibling modules under `target/faber/python`; `faber run --target python` builds and runs it",
            },
        ),
        crate::codegen::Target::HirTypeScript => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "file emission supported; package compilation not yet supported",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "file emission; `faber build` on a package writes a self-contained Node project (`tsc` and `node` from PATH); `faber run --target ts` builds and runs it",
            },
        ),
        crate::codegen::Target::HirC => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "preview: readable C from checked HIR, output matches the runner, no undefined behavior emitted, unsupported constructs rejected by name; build with GCC or Clang",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "preview: readable C from checked HIR, no undefined behavior emitted, unsupported constructs rejected by name; `faber build --target c` on a package writes one C translation unit per module and builds a native binary (`cc`, `gcc` or `clang` from PATH); `faber run --target c` builds and runs it",
            },
        ),
        crate::codegen::Target::MirWasm => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "supported MIR-backed WAT emit (fail-closed subset); binary conversion via external wat2wasm/wasm-tools; external host + faber_* imports; not faber run/package",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "package build via `faber build --target wasm`: one linked `.wasm` binary encoded in-tree (executed by an external host; not faber run)",
            },
        ),
        crate::codegen::Target::MirClif => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "public MIR-backed Cranelift native object for the host triple (fail-closed subset; named gaps); linked against the `runtime/clif` archive by `faber build --target clif`",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "default `faber build` target; MIR-backed Cranelift native executable for the host triple (single-file and package builds linked against `runtime/clif`); `faber run` executes in memory via `clif-jit`",
            },
        ),
        crate::codegen::Target::MirAmd => {
            let note = "AMD device policy identity; the MIR-to-AMDGPU LLVM IR emit leaf is deleted and an AMD launch goes only through KIR; not a discoverable target row";
            (
                TargetCapabilities { check: true, build: true, run: false, package: false, note },
                TargetCapabilities { check: true, build: true, run: false, package: false, note },
            )
        }
        // `faber emit` and `faber build --target metal-text` lower single-file and package
        // device kernels through KIR to Metal Shading Language source, while
        // `faber run --device metal` executes Metal kernels in process on Apple GPUs.
        crate::codegen::Target::MirMetal => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "supported MIR-backed Metal compute shader source (fail-closed device-safe subset); not GPU launch or package runtime",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "Metal shader source via `faber emit`/`faber build --target metal-text` (single-file and package); in-process Apple GPU execution via `faber run --device metal`",
            },
        ),
        crate::codegen::Target::AirStableHlo => (
            TargetCapabilities {
                check: true,
                build: false,
                run: false,
                package: false,
                note: "AIR-backed StableHLO MLIR (fail-closed subset); not an executable or package runtime",
            },
            TargetCapabilities {
                check: true,
                build: false,
                run: false,
                package: false,
                note: "AIR-backed StableHLO MLIR (fail-closed subset); emit-only via `faber emit --target stablehlo`",
            },
        ),
        crate::codegen::Target::MirSexp => (
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: false,
                note: "supported MIR-backed Racket validation target (fail-closed subset); run via external racket; not a package runtime",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "supported MIR-backed Racket validation target (fail-closed subset); `faber build --target sexp` emits a single `.rkt` file for a file or package; run via external racket",
            },
        ),
        crate::codegen::Target::MirScena => (
            TargetCapabilities {
                check: true,
                build: false,
                run: false,
                package: false,
                note: "hidden legacy package runtime delegated to `faber build --target scena`; radix emit rejects this target",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "hidden legacy source-backed MIR package runtime",
            },
        ),
        crate::codegen::Target::HirFhir => (
            TargetCapabilities {
                check: true,
                build: false,
                run: false,
                package: false,
                note: "neutral HIR analysis; use `radix emit -t hir` to emit an IR-only .fab document",
            },
            TargetCapabilities {
                check: true,
                build: true,
                run: false,
                package: true,
                note: "portable FHIR package envelope via `faber build --target fhir`; `faber run` does not load the envelope",
            },
        ),
    };
    match surface {
        TargetCommandSurface::Radix => radix,
        TargetCommandSurface::Faber => faber,
    }
}
