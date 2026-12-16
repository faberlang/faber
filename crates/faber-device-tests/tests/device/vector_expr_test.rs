//! Portable device coverage for vector expressions in kernel bodies.
//!
//! `corpus/device/c4-vector-expr` runs four lane-form kernels over one
//! `tensor<vector<f32, size 4>, [3]>` — each row's vector is reduced through a
//! different expression (contraction `⋅`, Hadamard `⊙`, literal lane reads,
//! and the scalar register lift folded back with lane-wise addition) — plus a
//! straight-line kernel whose by-value `vf32[4]` parameters combine
//! elementwise before the contraction. The rows hold distinct values, so lane
//! order and lane width are observable in every output row.
//!
//! The reference route must print the sequential oracle. The CPU device runs the lane-form
//! kernels through KIR (`radix_kir_lower::lane` holds a vector slot lane by lane and a vector
//! cell as consecutive lane cells), so its output is the oracle too.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::{Path, PathBuf};

/// One line per printed value: each lane kernel's three rows, then the
/// straight-line kernel's scalar.
const ORACLE: [&str; 13] = [
    "30.0", "14.0", "1.0", "100.0", "34.0", "0.5", "3.0", "1.0", "0.0", "90.0", "42.0", "3.0",
    "340.0",
];

fn vector_expr_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-vector-expr")
}

fn run_cpu(package: &Path) -> Result<Vec<String>, String> {
    let mut req = request(package, ClifTestTarget::Cpu, &[]);
    req.cpu_workers = Some(9);
    run_package(req).into_stdout_or_err()
}

/// The CPU device runs the lane-form kernels through KIR and prints the oracle.
#[test]
fn vector_expressions_run_on_the_cpu_device() {
    assert_eq!(
        run_cpu(&vector_expr_package()).expect("the CPU device runs the package"),
        ORACLE,
        "CPU output"
    );
}
