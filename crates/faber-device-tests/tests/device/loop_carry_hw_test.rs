//! Loop-carried in-place update, on the runner and on a
//! physical Metal device.
//!
//! `corpus/device/loop-carry-probe` seeds a weight with a `mut tensor` + scalar
//! kernel, then runs `fwd(w, mut y); upd(y, mut w)` three times in a host loop:
//! `fwd` reads the `w` the previous iteration's `upd` wrote. The device program
//! orders that by the host call order instead of refusing it as a cycle. The
//! runner must compute the host reference, and Metal must equal it within the
//! L7 float tolerance. The Metal test skips without a device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("loop-carry-probe")
}

/// CPU device oracle.
fn run_on_runner(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

fn parse(label: &str, lines: &[String]) -> Vec<f64> {
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            line.parse()
                .unwrap_or_else(|_| panic!("{label} line {index}: {line:?} is not a number"))
        })
        .collect()
}

fn assert_within_l7(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}: line count");
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-5 + 1e-4 * w.abs(),
            "{label} line {index}: {g} vs {w}"
        );
    }
}

/// Metal builds the device program (no cycle) and equals the runner.
#[test]
fn loop_carry_metal_matches_the_runner() {
    let want = parse("runner", &run_on_runner(&package()));
    let Some((got, _)) = run_on_metal(&package(), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_within_l7("metal", &parse("metal", &got), &want);
}
