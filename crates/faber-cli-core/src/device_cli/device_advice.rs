//! Device split advice, partition sync audit, and placement table reporting for `check --device`.

use crate::package::DeviceAdviceRequest;
use radix::services::DiagnosticMode;
use std::path::Path;

pub fn advice_target(
    request: DeviceAdviceRequest,
) -> (faber_device_runtime::device::AdviceDevice, u32) {
    use crate::package::DeviceChoice;
    use faber_device_runtime::device::AdviceDevice;
    let device = match request.device {
        DeviceChoice::Cpu => AdviceDevice::Cpu,
        DeviceChoice::Metal => AdviceDevice::Metal,
        DeviceChoice::Cuda => AdviceDevice::Cuda,
        DeviceChoice::Amd => {
            if request.partitions.unwrap_or(1) > 1 {
                let refusal = faber_device_runtime::host_factory::amd_partitions_refusal(
                    request.partitions.unwrap_or(1),
                );
                eprintln!("error: {}", refusal.message);
                crate::exit_status::exit_usage();
            }
            AdviceDevice::Amd
        }
        DeviceChoice::Interpreter => {
            eprintln!(
                "error: `check --device` names the device to advise for: cpu, metal, cuda or amd"
            );
            crate::exit_status::exit_usage();
        }
    };
    (device, request.partitions.unwrap_or(1))
}

/// Prepare device-image, partition-sync, and placement advice for every lowering unit.
///
/// Requires a concrete `device` and positive `partitions` from `advice_target`. Lowering and image
/// preparation consume coherent validated MIR through the checking driver; no device execution
/// occurs. Either the outer lowering result or the inner advice result can fail. Both failure
/// sets are accumulated and reported through `exit_does_not_lower`, before any rows from this
/// helper are printed. Earlier region reports from the command are not retracted.
///
/// On success, sorts reports and removes adjacent duplicates so library modules sharing kernels
/// need not repeat identical rows. Advice and sync audits become informational diagnostics;
/// placement stays a separate text table. `json` writes versioned JSON Lines to stdout, including
/// a `placement_text` payload only for nonempty placement. Otherwise `mode` chooses plain or
/// expanded diagnostics on stderr, with `locale_pack` used only by expanded rendering. Advice
/// rows do not fail checking, but an expanded-render error terminates as a software error.
pub fn print_device_advice(
    config: &radix::module::Config,
    input_path: &Path,
    device: faber_device_runtime::device::AdviceDevice,
    partitions: u32,
    json: bool,
    mode: DiagnosticMode,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    let mut advice = Vec::new();
    let mut audit = Vec::new();
    let mut placement = Vec::new();
    let mut failures = Vec::new();
    for unit in crate::package::lowering_units(config, input_path) {
        match crate::package::mir::with_check_lowered_package_mir(config, &unit.path, |lowered| {
            let mut rows = faber_device_runtime::device::split_advice(lowered, device, partitions)?;
            rows.extend(faber_device_runtime::device::lane_advisories(
                lowered, device, partitions,
            )?);
            let syncs = faber_device_runtime::device::span_audit(lowered, device, partitions)?;
            let table = faber_device_runtime::device::placement_table(lowered, device, partitions)?;
            Ok((rows, syncs, table))
        }) {
            Ok(Ok((rows, syncs, table))) => {
                advice.extend(rows);
                audit.extend(syncs);
                placement.extend(table);
            }
            Ok(Err(mut errors)) | Err(mut errors) => {
                // Each failure locates against its own unit's entry file,
                // never the CLI input: a manifest or directory is not
                // source text, and reading it as one fabricates locations.
                faber_device_runtime::device::attach_dependency_cycle_locations(
                    &mut errors,
                    &unit.entry,
                );
                failures.extend(errors);
            }
        }
    }
    if !failures.is_empty() {
        crate::package::exit_does_not_lower(&failures, input_path, mode, locale_pack);
    }
    // A library's modules lower one by one and may share kernels.
    advice.sort_by(|a, b| a.kernel.cmp(&b.kernel));
    advice.dedup();
    audit.sort();
    audit.dedup();
    placement.sort();
    placement.dedup();
    let file = input_path.display().to_string();
    let diagnostics: Vec<_> = advice
        .iter()
        .map(|row| faber_device_runtime::device::advice_diagnostic(row, device, partitions, &file))
        .chain(audit.iter().map(|row| {
            faber_device_runtime::device::audit_diagnostic(row, device, partitions, &file)
        }))
        .collect();
    if json {
        for diagnostic in &diagnostics {
            crate::package::print_device_eligibility_json("diagnostic", diagnostic);
        }
        if !placement.is_empty() {
            crate::package::print_device_eligibility_json(
                "placement_text",
                serde_json::json!({
                    "partitions": partitions, "lines": placement,
                }),
            );
        }
        return;
    }
    if mode == DiagnosticMode::Diagnostics {
        if !diagnostics.is_empty() {
            let rendered = match locale_pack {
                Some(pack) => radix::module::diagnostics::render_expanded_diagnostics_with_pack(
                    &diagnostics,
                    pack,
                )
                .unwrap_or_else(|err| {
                    eprintln!("error: failed to render reader-pack diagnostics: {err}");
                    crate::exit_status::exit_software();
                }),
                None => radix::module::diagnostics::render_expanded_diagnostics(&diagnostics),
            };
            eprintln!("{rendered}");
        }
    } else {
        for diag in &diagnostics {
            eprintln!("{}", radix::module::diagnostics::render_plain(diag));
        }
    }
    // The placement table is a table, not a diagnostic: one line per tensor.
    if !placement.is_empty() {
        eprintln!("placement ({partitions} partitions):");
        for line in &placement {
            eprintln!("  {line}");
        }
    }
}

/// Advice hook callback compatible with `crate::package::cmd_check_package_with_advice_hook`.
pub fn check_device_advice_hook(
    config: &radix::module::Config,
    input_path: &Path,
    request: DeviceAdviceRequest,
    mode: DiagnosticMode,
    locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    let (device, partitions) = advice_target(request);
    print_device_advice(
        config,
        input_path,
        device,
        partitions,
        request.json,
        mode,
        locale_pack,
    );
}
