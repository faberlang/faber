//! Product-level target discovery for `faber targets`.
//!
//! Combines the emit CLI's target spellings, Faber's compiled features, and the shared service
//! capability table into text rows; it takes no source, analyzed HIR, MIR, or companion arenas.
//! Target identity and backend dispatch live in `radix-target` and `radix-module`; actual build
//! and execution routes live in the neighbouring commands and the product's package layer. This
//! module does not compile source or probe device admission; it queries discovered emitter tools.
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

use clap::ValueEnum;
use faber_cli::package::DeviceChoice;
#[cfg(test)]
use faber_cli::target_catalog::FaberTargetRowSpec;
use faber_cli::target_catalog::{compiled_features, faber_target_row_specs};
use radix::module::codegen::Target;
use radix::services::{
    TargetCapabilities, TargetCommandSurface, target_capabilities_for_surface, target_leaves_label,
};
use std::collections::BTreeSet;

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
        || run_target_reaches(&name)
}

/// Whether `faber run --target` accepts a primary spelling; clap aliases are not expanded.
fn run_target_reaches(name: &str) -> bool {
    crate::cli::RunTarget::value_variants()
        .iter()
        .any(|target| {
            target
                .to_possible_value()
                .is_some_and(|value| value.get_name() == name)
        })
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
        let mut capabilities =
            target_capabilities_for_surface(TargetCommandSurface::Faber, spec.target);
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

/// Return this binary's full target table, with newline-separated rows and no final newline.
///
/// Each line contains a name, lowercase yes/no availability and command flags, a comma-separated
/// leaf label (`-` for none), and a free-form note. Row order follows `FaberCliTarget` with
/// compatibility/support additions, followed by discovered external plugins. Plugin capabilities
/// are queried from the filesystem and external executables; unavailable targets remain visible.
///
/// # Errors
///
/// Returns a descriptive string when a CLI target has no Faber feature mapping. No output is
/// written here, so callers cannot receive a partially printed table on that failure.
pub(crate) fn rendered_targets_table() -> Result<String, String> {
    let compiled = compiled_features();
    let mut rows = target_rows(&compiled)?
        .iter()
        .map(TargetRow::render)
        .collect::<Vec<_>>();
    rows.extend(external_plugin_rows());
    Ok(rows.join("\n"))
}

/// Report discovered `faber-emit-*` plugins as external target rows.
///
/// Build and package support reflect compiled, schema-compatible routes; run remains unavailable.
/// The declared flags stay visible in the note. A plugin whose
/// capabilities cannot be read is still listed with its discovery path, so an installed but
/// broken emitter is visible rather than silently omitted.
fn external_plugin_rows() -> Vec<String> {
    super::emitter_plugin::discover_all()
        .into_iter()
        .map(|plugin| {
            match super::emitter_plugin::capabilities(&plugin.path, &plugin.name) {
                Ok(caps) => {
                    let tiers = caps
                        .input_tiers
                        .iter()
                        .map(|request| request.tier.spelling())
                        .collect::<Vec<_>>()
                        .join(",");
                    format!(
                        "{} available={} check=no build={} run=no package={} leaves=- note={} output_extension={} declares_build={} declares_run={} declares_package={} input_tiers={} plugin={}",
                        plugin.name,
                        yes_no(caps.supports_single_dispatch() || caps.supports_package_dispatch()),
                        yes_no(caps.supports_build_dispatch()),
                        yes_no(caps.supports_package_dispatch()),
                        caps.description,
                        caps.output_extension,
                        yes_no(caps.supports_build),
                        yes_no(caps.supports_run),
                        yes_no(caps.supports_package),
                        tiers,
                        plugin.path.display()
                    )
                }
                Err(error) => format!(
                    "{} available=no check=no build=no run=no package=no leaves=- note=external plugin unavailable: {} plugin={}",
                    plugin.name,
                    error,
                    plugin.path.display()
                ),
            }
        })
        .collect()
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
