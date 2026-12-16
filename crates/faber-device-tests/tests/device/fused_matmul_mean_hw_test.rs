//! A fused matmul + bias + mean kernel gives the sequential oracle's value at
//! every matrix extent on Metal (`corpus/product/kernel-fused-mean-extents`:
//! 4, 8, 32, 64 and two non-square shapes). The mean's partition changes with
//! the extent (one workgroup up to 256 elements, several past that), so a
//! partition that is wrong passes the small extents and fails the large ones.
//! The data is small integers and every element count is a power of two, so
//! the values are exact and the comparison is textual. Skips without a Metal
//! device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/product")
        .join("kernel-fused-mean-extents")
}

fn run_on_cpu(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

/// Every extent's fused mean on Metal equals the oracle and the pinned golden.
#[test]
fn fused_matmul_mean_matches_the_sequential_oracle_at_every_extent_on_metal() {
    let package = package();
    let golden = crate::package::test_support::stdout_section_lines(&package.join("src/main.fab"));
    let cpu = run_on_cpu(&package);
    assert_eq!(cpu, golden, "oracle output");
    let Some((metal, _)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        metal, cpu,
        "Metal output, in order 4 8 32 64 16x48x32 8x40x64"
    );
}
