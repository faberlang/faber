//! KFOR: a counted `for range` loop inside a lane body, on the runner and on a
//! physical Metal device.
//!
//! `corpus/device/k-for-range` runs a lane GEMV whose serial row dot is a range
//! loop, and the same dot in blocks (a range inside a range), at a small shape
//! (mode 0, 5 x 6) and a real one (mode 1, 960 x 960), plus a lane-per-pair
//! kernel whose lanes each own one scratch row, written at `[lane, k]` for `k`
//! in a range loop (modes 2 and 3, the same two shapes). The program prints
//! the kernels' rows. The sequential oracle (`faber run --device cpu`) must
//! compute the host-side reference, and Metal must equal the oracle within the
//! L7 float tolerance. The Metal test skips without a device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("k-for-range")
}

/// `faber run --device cpu <input> -- <args>`: the CPU device oracle.
fn run_on_cpu(input: &Path, args: &[&str]) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, args)
}

fn number(label: &str, index: usize, line: &str) -> f64 {
    line.parse()
        .unwrap_or_else(|_| panic!("{label} line {index}: {line:?} is not a number"))
}

/// `got` against `want` within the L7 tolerance; returns the max abs diff.
fn assert_within_l7(label: &str, got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: line count");
    let mut max_diff = 0.0_f64;
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        max_diff = max_diff.max((g - w).abs());
        assert!(
            (g - w).abs() <= 1e-5 + 1e-4 * w.abs(),
            "{label} line {index}: {g} vs {w}"
        );
    }
    eprintln!(
        "k-for-range {label}: {} values, max abs diff {max_diff:e}",
        got.len()
    );
    max_diff
}

fn parse(label: &str, lines: &[String]) -> Vec<f64> {
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| number(label, index, line))
        .collect()
}

/// Metal equals the sequential oracle at the small and the real shape.
#[test]
fn k_for_range_metal_matches_the_sequential_oracle() {
    for mode in ["0", "1"] {
        let want = parse("cpu", &run_on_cpu(&package(), &[mode]));
        let Some((got, _)) = run_on_metal(&package(), &[mode]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_within_l7(&format!("mode {mode} metal"), &parse("metal", &got), &want);
    }
}

/// Metal equals the sequential oracle for the lane-owned scratch rows.
#[test]
fn lane_owned_scratch_rows_metal_matches_the_sequential_oracle() {
    for mode in ["2", "3"] {
        let want = parse("cpu", &run_on_cpu(&package(), &[mode]));
        let Some((got, _)) = run_on_metal(&package(), &[mode]) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        assert_within_l7(&format!("mode {mode} metal"), &parse("metal", &got), &want);
    }
}
