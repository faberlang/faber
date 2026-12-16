//! Integer results of reductions on Metal (gpu-reset S-01): the
//! `corpus/device/c4-reduce-int` package stores `reduce via argmax` and
//! `reduce via argmin` (rank 1, NaN cells and ties) straight into a
//! `mut tensor<i32, [2]>` with no conversion and no 64-bit device store, and
//! prints exactly what the live sequential oracle (`faber run --device cpu`)
//! prints, at a one-element, a small and a 49152-element shape. This package
//! does not yet exercise count/all/any result stores; their predicate-valued
//! lane terms are admitted by current Metal lowering, but end-to-end coverage
//! remains a separate follow-up. Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn acceptance_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-reduce-int")
}

/// Run the package on the CPU device oracle.
fn run_on_cpu(args: &[&str]) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(&acceptance_package(), args)
}

#[test]
fn reduce_int_package_cpu_device_matches_the_expected_fold() {
    for (args, want) in [
        (["1"], ["1", "0", "0"]),
        (["20"], ["20", "11", "0"]),
        (["4096"], ["4096", "11", "0"]),
        (["49152"], ["49152", "11", "0"]),
    ] {
        let stdout = run_on_cpu(&args);
        assert_eq!(stdout, want, "cpu route, n {args:?}");
    }
}

/// Compare Metal against today's CPU device result, not a captured output.
#[test]
fn reduce_int_package_matches_the_sequential_oracle() {
    for args in [["1"], ["20"], ["4096"], ["49152"]] {
        let Some((metal_stdout, _)) = run_on_metal(&acceptance_package(), &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let cpu_stdout = run_on_cpu(&args);
        assert_eq!(metal_stdout, cpu_stdout, "n {args:?}");
    }
}
