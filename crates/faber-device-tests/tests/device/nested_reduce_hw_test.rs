//! Cooperative nested lane reductions on the real Metal and CPU device routes:
//! the `corpus/device/l-nested-reduce` acceptance package exercises rmsnorm
//! (sum of squares), softmax stats (max, then sum of exp), dot product, and an
//! `i64` sum at `n = 1`, `300`, and `960`. Each kernel result is checked
//! in-program against a serial `f64` reference within `kernel.ATOL`/`kernel.RTOL`
//! (exact equality for `i64`), printing per-size counts and the total verdict
//! line. The Metal test compares physical Metal output against `--device cpu`
//! and skips cleanly when no Metal device is present.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

const EXPECTED_VERDICT: [&str; 4] = [
    "n=1 rms=0 softmax_max=0 softmax_sum=0 dot=0 i64=0",
    "n=300 rms=0 softmax_max=0 softmax_sum=0 dot=0 i64=0",
    "n=960 rms=0 softmax_max=0 softmax_sum=0 dot=0 i64=0",
    "outside_tolerance 0",
];

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/l-nested-reduce")
}

/// Run `corpus/device/l-nested-reduce` on `--device cpu` (the CPU device route).
fn run_on_cpu(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

/// `--device cpu` executes all four nested-reduction shapes (`rms_norm`,
/// `softmax_stats`, `dot_rows`, `sum_i64`) at `n = 1, 300, 960` within tolerance.
#[test]
fn nested_reduce_package_passes_on_cpu_device() {
    let cpu = run_on_cpu(&acceptance_package());
    assert_eq!(cpu, EXPECTED_VERDICT);
}

/// Physical Metal execution of `corpus/device/l-nested-reduce` matches the
/// `--device cpu` verdict at `n = 1, 300, 960`; skips cleanly without a Metal
/// device.
#[test]
fn nested_reduce_package_matches_cpu_oracle_on_metal() {
    let package = acceptance_package();
    let cpu = run_on_cpu(&package);
    assert_eq!(cpu, EXPECTED_VERDICT, "cpu device verdict");
    let Some((metal, stats)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    eprintln!("l-nested-reduce metal stdout: {metal:?}");
    eprintln!("l-nested-reduce metal stats: {stats:?}");
    assert_eq!(metal, cpu, "metal verdict matches cpu device");
    assert_eq!(
        metal, EXPECTED_VERDICT,
        "metal verdict has zero outside tolerance"
    );
    assert!(
        stats.gpu_launch_count > 0,
        "metal run must submit physical kernel launches: {stats:?}"
    );
}
