//! Runtime consumers of device-program construction: source diagnostics and Metal admission.

use radix_diagnostics::{Diagnostic, DiagnosticArg};
pub use radix_kir_lower::kir_build::program::{
    device_program_with_emissions, device_program_with_scoped_emissions,
};
use radix_mir::MirFunctionId;

#[cfg(test)]
use radix_kir_lower::{
    device_program::{DeviceProgram, DeviceProgramBuildOptions},
    device_semantics::DeviceSemantics,
};
#[cfg(test)]
use radix_lexer::Interner;
#[cfg(test)]
use radix_mir::{
    MirIntrinsic, MirStatementKind, ValidatedMir, device::MirDeviceFunctionMetadataMap,
};

/// Construct a target-neutral device program, semantic sidecar, and recognized step-function IDs.
///
/// All carriers must describe one validated package snapshot. Training recognition runs first;
/// recognized training facts choose `RepeatingStep`, persistent parameter origins, update
/// aliases, and gradient links; otherwise the lifetime is `SingleRun`. The shared constructor
/// owns composition, and the third result slot carries the recognized step functions in program
/// order — empty when training is not recognized.
///
/// `None` means no compute-stage body was present after successful training analysis. A compute
/// body alone is not admission: metadata and the constructor's entry/host-call rules select
/// launches, so `Some` may contain an empty program. Device-resident companion and training
/// selections are passed to the shared constructor as additional facts. The product effect gate
/// runs after construction and before any result is returned; target-specific requirements are
/// checked separately by consumers. Inputs are not mutated and no tools or devices are invoked.
///
/// # Errors
/// Returns training-analysis diagnostics, structured dependency-cycle diagnostics, descriptor
/// diagnostics for other constructor failures, or `E_DEVICE_HOSTILE_EFFECT` for the collected
/// direct runtime-call effects. No partially constructed program is returned.
///
/// # Panics
/// Inherits `radix_kir_lower::device_program::build_device_program` consistency assertions for missing
/// selected training functions or unregistered internal buffers. The validated token does not
/// independently validate the separately supplied interner, companions, or metadata.
#[cfg(test)]
pub fn device_program_for_lowered_with_metadata(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &radix_mir::device::MirCompanionMap,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
) -> Result<Option<(DeviceProgram, DeviceSemantics, Vec<MirFunctionId>)>, Vec<Diagnostic>> {
    device_program_for_lowered_with_options(
        validated,
        interner,
        companions,
        device_function_metadata,
        &DeviceProgramBuildOptions::default(),
    )
}

/// Target-specific optional plans, with the same legality and constructor gates.
#[cfg(test)]
pub fn device_program_for_lowered_with_options(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &radix_mir::device::MirCompanionMap,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
) -> Result<Option<(DeviceProgram, DeviceSemantics, Vec<MirFunctionId>)>, Vec<Diagnostic>> {
    device_program_with_emissions(
        validated,
        interner,
        companions,
        device_function_metadata,
        options,
        None,
    )
    .map(|built| built.map(|(program, semantics, step_ids, _)| (program, semantics, step_ids)))
}

/// Best-effort enrich dependency-cycle diagnostics with physical entry-file locations.
///
/// Only spans tagged by `dependency_cycle_diag` as entry-function calls may be resolved against
/// `entry`; imported function spans must not be supplied as entry spans. Body-relative offsets
/// are checked when adding the frontmatter offset and against the raw source length. The writer
/// becomes the primary source location and receives `writer_at`; the reader receives `reader_at`
/// only. Other issues are untouched. Repeated calls can append duplicate location arguments.
///
/// Reads UTF-8 source from `entry`. An unreadable file leaves all diagnostics unchanged; a
/// malformed frontmatter peel uses offset zero. Missing, malformed, overflowing, or out-of-range
/// span arguments leave that side unqualified. This function adds no new error and prints nothing.
pub fn attach_dependency_cycle_locations(diagnostics: &mut [Diagnostic], entry: &std::path::Path) {
    let Some((source, offset)) = read_entry_source(entry) else {
        return;
    };
    let display = entry.display().to_string();
    let arg = |args: &[DiagnosticArg], name: &str| {
        args.iter()
            .find(|arg| arg.name == name)
            .and_then(|arg| arg.value.parse::<u32>().ok())
    };
    for diagnostic in diagnostics.iter_mut() {
        if diagnostic.diagnostic_id()
            != Some(radix_diagnostics::DiagnosticId::DeviceDependencyCycle)
            && diagnostic.issue() != Some("device_dependency_cycle")
        {
            continue;
        }
        let sides = [
            (("writer_span_start", "writer_span_end"), "writer_at", true),
            (("reader_span_start", "reader_span_end"), "reader_at", false),
        ];
        for ((start_name, end_name), at_name, primary) in sides {
            let (Some(start), Some(end)) = (
                arg(&diagnostic.args, start_name),
                arg(&diagnostic.args, end_name),
            ) else {
                continue;
            };
            let Some((start, end)) = (start.checked_add(offset)).zip(end.checked_add(offset))
            else {
                continue;
            };
            if start > end || (end as usize) > source.len() {
                continue;
            }
            if primary {
                // The writer side becomes the diagnostic's primary location;
                // the reader side only gains its `reader_at` line arg below.
                let span = radix_lexer::Span::new(start, end);
                *diagnostic = diagnostic
                    .clone()
                    .with_source_context(&display, &source, span);
            }
            let line = radix_diagnostics::offset_to_line(&source, start as usize);
            diagnostic
                .args
                .push(DiagnosticArg::new(at_name, format!("{display}:{line}")));
        }
    }
}

/// Read raw entry text and the frontmatter body offset used to translate MIR byte spans.
///
/// `None` means the file cannot be read as UTF-8. A peel failure is not an I/O failure here:
/// it keeps the raw text and uses zero offset, as does a source with no frontmatter.
fn read_entry_source(entry: &std::path::Path) -> Option<(String, u32)> {
    let raw = std::fs::read_to_string(entry).ok()?;
    let offset = frontmatter_body_byte_offset(&raw);
    Some((raw, offset))
}

/// Compute the byte offset where the Faber body begins after an optional shebang and `+++`
/// frontmatter/section headers, matching `radix_module::driver::split_frontmatter`.
fn frontmatter_body_byte_offset(raw: &str) -> u32 {
    let mut offset = 0usize;
    if let Some(after_shebang) = raw.strip_prefix("#!") {
        let Some(nl) = after_shebang.find('\n') else {
            return u32::try_from(raw.len()).unwrap_or(0);
        };
        offset = 2 + nl + 1;
    }
    let rest = &raw[offset..];
    let first_line_end = rest.find('\n').unwrap_or(rest.len());
    let first_line = rest[..first_line_end].trim_end_matches('\r');
    let after_first = offset + first_line_end + usize::from(first_line_end < rest.len());

    if first_line == "+++ faber" {
        return u32::try_from(after_first).unwrap_or(0);
    }

    if first_line == "+++" {
        let mut cursor = after_first;
        while cursor < raw.len() {
            let slice = &raw[cursor..];
            let line_end = slice.find('\n').unwrap_or(slice.len());
            let line = slice[..line_end].trim_end_matches('\r');
            cursor += line_end + usize::from(line_end < slice.len());
            if line == "+++" {
                return u32::try_from(cursor).unwrap_or(0);
            }
        }
        return u32::try_from(offset).unwrap_or(0);
    }

    // Section-first files (including optional leading blank lines before the first `+++ ...`
    // marker) place the program body right after the `+++ faber` section header.
    let mut cursor = offset;
    let mut saw_section = false;
    while cursor < raw.len() {
        let slice = &raw[cursor..];
        let line_end = slice.find('\n').unwrap_or(slice.len());
        let line = slice[..line_end].trim_end_matches('\r');
        cursor += line_end + usize::from(line_end < slice.len());
        if line == "+++ faber" {
            return u32::try_from(cursor).unwrap_or(0);
        }
        if line.starts_with("+++ ") {
            saw_section = true;
            continue;
        }
        if !saw_section && !line.trim().is_empty() {
            return u32::try_from(offset).unwrap_or(0);
        }
    }
    u32::try_from(offset).unwrap_or(0)
}

/// Issue spelling embedded in the reason for a kernel refused by inferred target requirements.
///
/// The Metal helper returns reason strings, not diagnostics; image/section consumers decide
/// whether that reason becomes an omission or a build rejection.
pub const TARGET_REQUIREMENTS_ISSUE: &str = "kernel_target_requirements_not_met";

/// Project carried Metal requirement refusals into function IDs and human-readable reasons.
///
/// Reads `lowered.device_function_metadata` and resolves names with the matching MIR/interner;
/// a missing function or name uses the numeric function ID instead. It neither infers target
/// requirements again nor probes hardware. Empty means no carried row refuses Metal, not that
/// every kernel can be emitted or run. A carried width refusal names the width (`f64`, `u64`,
/// `d64`, …) so the refusal is by name and never a silent narrowing; the refusal stays a
/// per-target fact. Reason strings include `TARGET_REQUIREMENTS_ISSUE`; callers apply them
/// before emission as omissions or package-build rejections. No I/O occurs.
pub fn metal_refused_kernels<'b, 'a: 'b>(
    lowered: impl Into<radix_mir::device::MirDeviceUnitView<'b, 'a>>,
) -> Vec<(MirFunctionId, String)> {
    let lowered = lowered.into();
    radix_mir::device::functions_refused_by(
        lowered.device_function_metadata,
        radix_mir::device::MirDeviceBackend::Metal,
    )
    .into_iter()
    .map(|id| {
        let name = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == id)
            .and_then(|function| function.name)
            .map_or_else(
                || id.0.to_string(),
                |name| lowered.interner.resolve(name).to_owned(),
            );
        let detail = lowered
            .device_function_metadata
            .get(&id)
            .and_then(|row| row.width_refusal)
            .map_or_else(
                || "its inferred device requirements refuse it".to_owned(),
                |refusal| {
                    format!(
                        "the `{}` value it needs has no native Metal lane",
                        refusal.width.faber_marker()
                    )
                },
            );
        (
            id,
            format!(
                "{TARGET_REQUIREMENTS_ISSUE}: kernel `{name}` is not admitted for Metal: {detail}"
            ),
        )
    })
    .collect()
}

/// Render `entry:line` for one carried width refusal, when the entry source is readable.
///
/// The refusal span is body-relative exactly like the dependency-cycle spans; the same
/// frontmatter offset translation applies. `None` leaves the caller's width-naming reason
/// unchanged (unreadable entry, malformed frontmatter, or an out-of-range span); no new
/// error is invented and nothing is printed.
pub fn width_refusal_location(
    entry: &std::path::Path,
    refusal: radix_mir::device::MirKernelWidthRefusal,
) -> Option<String> {
    let (source, offset) = read_entry_source(entry)?;
    let start = refusal.span.start.checked_add(offset)?;
    if (start as usize) > source.len() {
        return None;
    }
    let line = radix_diagnostics::offset_to_line(&source, start as usize);
    Some(format!("{}:{}", entry.display(), line))
}

#[cfg(test)]
#[path = "legality_test.rs"]
mod tests;

#[cfg(test)]
#[path = "dependency_cycle_test.rs"]
mod cycle_tests;

#[cfg(test)]
#[path = "program_test.rs"]
mod program_tests;
