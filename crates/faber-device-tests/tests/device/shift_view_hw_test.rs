//! Shift views read inside kernels: the `corpus/device/c4-shift-view` package
//! runs on a physical Metal device and prints exactly what the reference
//! route (`faber run --device interpreter`) prints. Each view is resolved onto
//! its base parameter, so `clamp` and `wrap` past the edge, offsets larger
//! than the extent, iteration over a view and a rank-1 view all hold.
//! Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-shift-view")
}

fn whole_tensor_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-shift-view-whole-tensor")
}

/// `faber run --device cpu corpus/device/c4-shift-view -- 3 5 7`, captured
/// 2026-10-23.
const REFERENCE: [&str; 7] = [
    "[3.0, 4.0, 5.0, 5.0, 5.0, 3.0, 4.0, 5.0, 5.0, 5.0, 8.0, 9.0, 10.0, 10.0, 10.0]",
    "[8.0, 9.0, 10.0, 6.0, 7.0, 13.0, 14.0, 15.0, 11.0, 12.0, 3.0, 4.0, 5.0, 1.0, 2.0]",
    "[10.0, 6.0, 7.0, 8.0, 9.0, 15.0, 11.0, 12.0, 13.0, 14.0, 5.0, 1.0, 2.0, 3.0, 4.0]",
    "[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]",
    "[51.0, 12.0, 23.0, 34.0, 45.0, 106.0, 67.0, 78.0, 89.0, 100.0, 161.0, 122.0, 133.0, 144.0, 155.0]",
    "[6.0, 5.0, 5.0, 5.0, 4.0, 1.0, 0.0, 0.0, 0.0, -1.0, -4.0, -5.0, -5.0, -5.0, -6.0]",
    "[104.0, 105.0, 106.0, 207.0, 301.0, 402.0, 503.0]",
];

const WHOLE_TENSOR_REFERENCE_3_5_7: [&str; 5] = [
    "[0.5, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0, 1.0, 0.5]",
    "[18.0, 15.0, 17.0, 14.0, 16.0, 28.0, 25.0, 27.0, 24.0, 26.0, 8.0, 5.0, 7.0, 4.0, 6.0]",
    "[6.0, 5.0, 5.0, 5.0, 4.0, 1.0, 0.0, 0.0, 0.0, -1.0, -4.0, -5.0, -5.0, -5.0, -6.0]",
    "[3.0, 4.0, 5.0, 5.0, 5.0, 3.0, 4.0, 5.0, 5.0, 5.0, 8.0, 9.0, 10.0, 10.0, 10.0]",
    "[104.0, 105.0, 106.0, 207.0, 301.0, 402.0, 503.0]",
];

fn run_on_cpu(package: &Path, args: &[&str]) -> Vec<String> {
    let mut req = request(package, ClifTestTarget::Cpu, args);
    req.cpu_workers = Some(9);
    run_package(req)
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("cpu device run failed: {err}"))
}

#[test]
fn shift_view_package_matches_the_reference_route() {
    let Some((stdout, _)) = run_on_metal(&acceptance_package(), &["3", "5", "7"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, REFERENCE);
}

#[test]
fn whole_tensor_shift_view_package_matches_cpu_and_metal() {
    let package = whole_tensor_package();
    let cpu = run_on_cpu(&package, &["3", "5", "7"]);
    assert_eq!(cpu, WHOLE_TENSOR_REFERENCE_3_5_7);
    let Some((metal, _)) = run_on_metal(&package, &["3", "5", "7"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(metal, cpu);
}
