//! Product-level target discovery for `faber targets`.
//!
//! Combines the emit CLI's target spellings, Faber's compiled features, and the shared service
//! capability table into text rows; it takes no source, analyzed HIR, MIR, or companion arenas.
//! Target identity and backend dispatch live in `radix-target` and `radix-module`; actual build
//! and execution routes live in the neighbouring commands and the product's package layer. This
//! module neither compiles source nor probes installed tools or device admission.
//!
//! Emit rows follow CLI variant order, excluding hidden execution spellings, with an extra
//! `wasm` compatibility row. Uncompiled emit targets remain visible with `available=no` and no
//! build/run/package support; `check`, leaf labels, and notes remain descriptive metadata.
//! Non-target support rows appear only when compiled. `run` relates a row's canonical target
//! spelling to device/explicit-run grammar, not to the default JIT/interpreter engine policy in
//! `run.rs`; engines do not get their own rows here. Availability is not a maturity or host
//! compatibility guarantee. Missing feature mappings fail the whole report rather than silently
//! omitting a target. Rendering is pure; the command entry prints to stdout or reports a mapping
//! error to stderr and exits with the software-error status.

use crate::cli::FaberCliTarget;
use clap::ValueEnum;
use faber_cli::package::DeviceChoice;
use radix::module::codegen::Target;
use radix::services::{
    TargetCapabilities, TargetCommandSurface, target_capabilities_for_surface, target_leaves_label,
};
use std::collections::BTreeSet;

/// A CLI-derived emit target and the product feature that controls its availability.
struct FaberTargetRowSpec {
    /// Shared backend identity; compatibility spellings can share this value.
    target: Target,
    /// Canonical target spelling, except for the explicit `wasm` compatibility row.
    name: String,
    /// Faber Cargo feature required for `available=yes`.
    feature: &'static str,
}

/// Derive report rows from the emit grammar, preserving variant order.
///
/// Hidden execution spellings have no emit row. `wasm` and `wasm-text` deliberately share a
/// target and feature; other clap aliases do not receive separate rows.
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
fn faber_target_row_specs() -> Result<Vec<FaberTargetRowSpec>, String> {
    let mut rows = Vec::new();
    for variant in FaberCliTarget::value_variants() {
        if matches!(
            variant,
            FaberCliTarget::MirScena | FaberCliTarget::ClifJit | FaberCliTarget::Runner
        ) {
            // Execution engines are not additional emit products. A plain run can try JIT and
            // fall back to interpretation before execution; neither deserves a separate emit row.
            continue;
        }
        let target = variant.to_radix();
        rows.push(FaberTargetRowSpec {
            target,
            name: target.to_string(),
            feature: faber_row_feature(target)?,
        });
        if matches!(variant, FaberCliTarget::MirWasm) {
            rows.push(FaberTargetRowSpec {
                target,
                name: "wasm".to_string(),
                feature: faber_row_feature(target)?,
            });
        }
    }
    Ok(rows)
}

/// Resolve the Faber feature for a reportable target, or reject an unmapped target.
///
/// Most names forward `Target::required_feature` unchanged. Both FMIR package-image targets
/// instead require Faber's `mir-fmir` feature even though their neutral target identity is ungated.
/// Refusing any other `None` mapping makes new CLI targets require an explicit reporting policy.
/// The returned name must also be represented in `compiled_features`; this lookup does not verify
/// that a Cargo feature or a corresponding `cfg!` arm actually exists.
///
/// # Errors
///
/// Returns a descriptive string for an ungated target without an explicit product override.
fn faber_row_feature(target: Target) -> Result<&'static str, String> {
    match target {
        Target::MirFmir | Target::MirFmirBinary => Ok("mir-fmir"),
        other => other.required_feature().ok_or_else(|| {
            format!(
                "CLI target {other} has no faber feature mapping: every \
                 `faber targets` row must name a faber feature (extend \
                 faber_row_feature's overrides)"
            )
        }),
    }
}

/// Non-target support rows as `(name, required Faber feature, explanatory note)`.
///
/// These describe compiled support, not selectable build/run products, so all command capability
/// flags are false. Rows whose feature is absent are omitted rather than marked unavailable.
const FABER_CAPABILITY_ROWS: &[(&str, &str, &str)] = &[(
    "device-runtime",
    "device-runtime",
    "device runtime support surface (faber runtime + package/device modules); compiled only under the device-runtime feature",
)];

/// Whether a row's canonical target spelling occurs in device or explicit-run routing metadata.
///
/// Device choices use `DeviceChoice::run_target_spelling`; explicit targets use the primary clap
/// names of `RunTarget`. This is a spelling comparison, not a conversion between emit targets and
/// engines: `clif-jit` is not the `clif` object row, even though both use Cranelift. A false result
/// therefore does not imply that default execution cannot use that backend. Default engine choice
/// and compile-time fallback live in `run.rs`, not in this predicate.
///
/// This query checks neither compiled features nor device/tool availability. The caller masks its
/// result with the row's emit feature, not independent `runner` or `device-runtime` requirements.
/// Built FMIR/FHIR images and native executables are output products, not inputs accepted by
/// ordinary `faber run`.
fn faber_run_reaches(target: Target) -> bool {
    let name = target.to_string();
    DeviceChoice::value_variants()
        .iter()
        .any(|choice| choice.run_target_spelling() == Some(name.as_str()))
        || run_target_names().contains(&name)
}

/// Primary `faber run --target` spellings in grammar order; clap aliases are not expanded.
fn run_target_names() -> Vec<String> {
    crate::cli::RunTarget::value_variants()
        .iter()
        .filter_map(|target| target.to_possible_value())
        .map(|value| value.get_name().to_owned())
        .collect()
}

/// One report row after product routing and feature policy have been applied.
///
/// `available` is the product feature observation, while capabilities include shared metadata and
/// product overrides. Neither is a dispatch permit: execution still performs its own admission.
struct TargetRow {
    /// Report spelling; aliases may yield multiple rows for the same target.
    name: String,
    /// Whether this binary includes the row's Faber feature.
    available: bool,
    /// Shared metadata with product overrides and availability masking applied.
    capabilities: TargetCapabilities,
    /// Comma-separated native effect leaves, or `-` when none are declared.
    leaves: String,
}

impl TargetRow {
    /// Render one space-separated row without a trailing newline; `note` is free-form prose.
    ///
    /// Values are not quoted or escaped. Spaces in the final note are intentional; splitting every
    /// space would not yield a fixed column count. This is report text, not a JSON artifact schema.
    fn render(&self) -> String {
        format!(
            "{} available={} check={} build={} run={} package={} leaves={} note={}",
            self.name,
            yes_no(self.available),
            yes_no(self.capabilities.check),
            yes_no(self.capabilities.build),
            yes_no(self.capabilities.run),
            yes_no(self.capabilities.package),
            self.leaves,
            self.capabilities.note
        )
    }
}

/// Build rows for the supplied set of Faber feature names, without inspecting the host.
///
/// Supplying the feature set explicitly also allows reduced-build reporting tests. This replaces
/// only the product mask; shared capability lookup still observes the linked target crate's real
/// feature set. Unknown names are ignored; an empty set leaves all emit rows visible but
/// unavailable and omits support rows. Unavailable rows lose build/run/package flags but retain
/// the shared check flag, notes, and leaves; compiled support rows follow the emit rows.
///
/// # Errors
///
/// Propagates target-to-feature mapping errors before any partial table can be returned.
fn target_rows(compiled: &BTreeSet<&'static str>) -> Result<Vec<TargetRow>, String> {
    let specs = faber_target_row_specs()?;
    let mut rows = Vec::with_capacity(specs.len() + FABER_CAPABILITY_ROWS.len());
    for spec in specs {
        let available = compiled.contains(spec.feature);
        let mut capabilities = faber_surface_capabilities(
            spec.target,
            target_capabilities_for_surface(TargetCommandSurface::Faber, spec.target),
        );
        // The shared row is descriptive backend metadata. Execution belongs to the product's
        // grammar, so replace rather than OR its run flag before applying product availability.
        capabilities.run = faber_run_reaches(spec.target);
        if !available {
            // Product features can be narrower than neutral target availability. Mask product
            // operations here rather than inheriting a backend's always-available status.
            capabilities.build = false;
            capabilities.run = false;
            capabilities.package = false;
        }
        rows.push(TargetRow {
            name: spec.name,
            available,
            capabilities,
            leaves: target_leaves_label(spec.target),
        });
    }
    for &(name, feature, note) in FABER_CAPABILITY_ROWS {
        if !compiled.contains(feature) {
            continue;
        }
        rows.push(TargetRow {
            name: name.to_string(),
            available: true,
            capabilities: TargetCapabilities {
                check: false,
                build: false,
                run: false,
                package: false,
                note,
            },
            leaves: "-".to_owned(),
        });
    }
    Ok(rows)
}

/// Replace module-level FMIR emission metadata with Faber's package-image build contract.
///
/// The text and binary image routes support package construction even though ordinary module
/// emission delegates them elsewhere. Other targets retain the shared service row. The caller
/// recomputes `run` from actual CLI routes and masks unavailable features afterwards.
fn faber_surface_capabilities(
    target: Target,
    capabilities: TargetCapabilities,
) -> TargetCapabilities {
    match target {
        Target::MirFmir => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "faber package MIR image target: `faber build --target fmir-text`; inspection image, `faber run` does not take it",
        },
        Target::MirFmirBinary => TargetCapabilities {
            check: true,
            build: true,
            run: false,
            package: true,
            note: "faber package MIR image target: `faber build --target fmir`; `faber run` refuses the image, the hidden `faber __fmir-run` executes it",
        },
        _ => capabilities,
    }
}

/// Collect the report-relevant Faber Cargo features enabled in this binary.
///
/// Each feature returned by the row mapping needs a corresponding `cfg!` arm here, so enabled
/// product features are not confused with neutral target availability. Missing arms silently
/// report their rows unavailable; `every_row_feature_is_compiled_in_the_default_test_build`
/// checks the expected default surface. The set is recomputed, not cached or read from the user's
/// environment, and an empty set is valid for a build without these features. No host probes occur.
fn compiled_features() -> BTreeSet<&'static str> {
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
    if cfg!(feature = "mir-llvm") {
        compiled.insert("mir-llvm");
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

/// Return this binary's full target table, with newline-separated rows and no final newline.
///
/// Each line contains a name, lowercase yes/no availability and command flags, a comma-separated
/// leaf label (`-` for none), and a free-form note. Row order follows `FaberCliTarget` with
/// compatibility/support additions, not alphabetical order or backend preference. No filesystem,
/// external tool, or runtime is consulted; unavailable targets remain in the result.
///
/// # Errors
///
/// Returns a descriptive string when a CLI target has no Faber feature mapping. No output is
/// written here, so callers cannot receive a partially printed table on that failure.
pub(crate) fn rendered_targets_table() -> Result<String, String> {
    let compiled = compiled_features();
    Ok(target_rows(&compiled)?
        .iter()
        .map(TargetRow::render)
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Print the complete target table to stdout, adding exactly one final newline.
///
/// All rows are constructed before printing, so a missing feature mapping produces only an error
/// on stderr and terminates with the software-error exit status, not a partial stdout table. Output
/// write failures are handled by the standard print macros rather than converted to exit statuses.
///
/// # Panics
///
/// Standard print macros can panic if their output stream cannot be written.
pub(crate) fn cmd_targets() {
    match rendered_targets_table() {
        Ok(table) => println!("{table}"),
        Err(message) => {
            eprintln!("error: {message}");
            faber_cli::exit_status::exit_software();
        }
    }
}

/// Stable lowercase boolean spelling used in the human-readable table.
fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

#[cfg(test)]
#[path = "targets_test.rs"]
mod tests;
