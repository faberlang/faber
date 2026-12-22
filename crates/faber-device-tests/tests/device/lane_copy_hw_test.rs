//! The first lane-loop kernel on the real route (gpu-reset C4-3): the
//! `corpus/device/c4-lane-copy` package runs on a physical Metal device through
//! `SessionKernelDispatcher` and prints exactly what the sequential oracle
//! (`faber run --device cpu`) prints, at two shapes that only the program
//! arguments fix. A second test pins the sync count of one lane launch plus
//! one host read. Both skip without a Metal device.
//!
//! The dispatcher is the run route's own (`session_dispatcher`): Metal launches only through
//! KIR, and the units KIR prints for every kernel form are installed there, not by the test.

use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_package,
};
use crate::package::mir::{CpuDeviceShape, open_device_session};
use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
use faber_device_runtime::radix_device_core::runtime::RuntimeStats;
use std::path::{Path, PathBuf};

/// Run the package at `input` on the real Metal device with `args`; `None`
/// when no Metal device is available.
pub(super) fn run_on_metal(input: &Path, args: &[&str]) -> Option<(Vec<String>, RuntimeStats)> {
    let (stdout, outcome) = try_run_on_metal_receipt(input, args)?;
    let receipt = outcome.unwrap_or_else(|e| panic!("run failed: {e}"));
    Some((stdout, receipt.to_runtime_stats()))
}

/// [`run_on_metal`] that hands back the rendered failure text (a delivered kernel fault, an
/// uncaught throw) instead of panicking, with the stdout printed up to it.
pub(super) fn try_run_on_metal(
    input: &Path,
    args: &[&str],
) -> Option<(Vec<String>, Result<RuntimeStats, String>)> {
    let (stdout, outcome) = try_run_on_metal_receipt(input, args)?;
    Some((stdout, outcome.map(|r| r.to_runtime_stats())))
}

/// [`run_on_metal`] returning the full [`ClifRuntimeReceipt`] snapshot.
pub(super) fn try_run_on_metal_receipt(
    input: &Path,
    args: &[&str],
) -> Option<(Vec<String>, Result<ClifRuntimeReceipt, String>)> {
    let run = run_package(request(input, ClifTestTarget::Metal, args));
    if run.is_no_device() {
        eprintln!("no Metal device: skipped");
        return None;
    }
    let stdout = run.stdout_lines.clone();
    if run.exit_status == 0 {
        let receipt = run
            .runtime_receipt
            .expect("Metal run should emit a runtime receipt");
        Some((stdout, Ok(receipt)))
    } else {
        let err = run.into_stdout_or_err().expect_err("failed run");
        Some((stdout, Err(err)))
    }
}

/// Whether admission failed because this machine has no Metal device to open (a skip), as
/// opposed to any other refusal (a failure).
fn no_device(diagnostics: &[radix::module::diagnostics::Diagnostic]) -> bool {
    diagnostics.iter().any(|diagnostic| {
        matches!(
            diagnostic.diagnostic_id,
            Some(
                radix::module::diagnostics::DiagnosticId::DeviceNoneAdmitted
                    | radix::module::diagnostics::DiagnosticId::DeviceUnavailable
            )
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_device_session_is_a_skip_with_a_reason() {
        let mut registry = DeviceRegistry::new();
        let refusal = open_device_session(
            Path::new("."),
            radix::program::mir::DeviceSelection::Metal,
            &mut registry,
            CpuDeviceShape::default(),
        )
        .err()
        .expect("an empty registry opens no device");
        assert!(no_device(&refusal), "{refusal:?}");
    }
}

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-lane-copy")
}

/// `faber run --device cpu corpus/device/c4-lane-copy -- <rows> <cols>`, the
/// sequential oracle, captured 2026-10-08.
#[test]
fn lane_copy_package_matches_the_sequential_oracle_at_two_shapes() {
    for (args, want) in [
        (["7", "5"], ["7", "5", "0.0", "6004.0", "105070.0", "0"]),
        (
            ["130", "3"],
            ["130", "3", "0.0", "129002.0", "25155414.0", "0"],
        ),
    ] {
        let Some((stdout, _)) = run_on_metal(&acceptance_package(), &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_eq!(stdout, want, "shape {args:?}");
    }
}

const ONE_READ: &str = r#"@ kernel
@ public
fn copy<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [H, W]> dst) → void {
    for from src at [i, j] thread lane let v {
        dst[[i, j]] ← v
    }
}

@ cli "c4-lane-copy"
@ operand signed rows
@ operand signed cols
main args args {
    let signed rows ← args.rows
    let signed cols ← args.cols
    let size R ← rows
    let size C ← cols
    mut tensor<f32, [R, C]> src ← tf32[R, C] {}
    src[[rows - 1, cols - 1]] ← 5.0
    mut tensor<f32, [R, C]> dst ← tf32[R, C] {}
    copy(src, mut dst)
    print dst[[rows - 1, cols - 1]]
}
"#;

#[test]
fn one_lane_launch_and_one_host_read_commit_and_wait_once() {
    let root = std::env::temp_dir().join(format!("faber-lane-sync-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, ONE_READ).expect("write source");
    let Some((stdout, stats)) = run_on_metal(&entry, &["7", "5"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, ["5.0"]);
    assert_eq!(stats.command_submit_count, 1, "{stats:?}");
    assert_eq!(stats.blocking_wait_count, 1, "{stats:?}");
}
