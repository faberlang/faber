//! The `corpus/reference/kernel/lane-local-tensor` case on a physical Metal
//! device: a lane kernel with a per-lane `mut tensor<f32, [M]>` accumulator
//! (KIR `PrivateArray` / `Place::Private` on the `thread` scope) prints the
//! case's pinned stdout, exact in f32. A person runs this on the studio; it
//! skips without a Metal device.

use super::lane_copy_hw_test::run_on_metal;
use std::path::Path;

#[test]
fn lane_local_tensor_kernel_runs_on_metal() {
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/kernel/lane-local-tensor/lane-local-tensor.fab");
    let Some((stdout, _)) = run_on_metal(&case, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, ["9.0", "7.0", "5.0", "8.0", "6.0", "2.5"]);
}
