//! A kernel that returns a constructed tuple of tensors (the gradus
//! transformer `dense_qkv` shape, `corpus/device/c4-tuple-return`): three
//! projections of one input built into a `tuple<..>` at the return. The
//! decomposition resolves the return tuple through the per-field output
//! buffers (the multi-output ABI), each projection subchain writing its own
//! buffer, and Metal prints exactly what the sequential oracle (the MIR
//! runner with host kernels) prints — at equal field extents and at unequal
//! ones (Q != K, the union-dispatch shape). Skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::{Path, PathBuf};

fn tuple_return_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join("c4-tuple-return")
}

fn oracle_lines(input: &Path) -> Vec<String> {
    crate::package::clif_device::test_support::run_cpu_oracle(input, &[])
}

/// The tuple-returning kernel's fields land in distinct buffers on Metal and
/// the assembled tuple reads back element-for-element like the oracle.
#[test]
fn tuple_returning_kernel_matches_the_sequential_oracle_on_metal() {
    let package = tuple_return_package();
    let oracle = oracle_lines(&package);
    assert_eq!(
        oracle,
        [
            "0.0", "3.0", "0.0", "3.0", "2.0", "2.0", "2.0", "4.0", "0.0", "4.0", "5.0",
        ],
        "oracle output"
    );
    let Some((metal, _)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(metal, oracle);
}
