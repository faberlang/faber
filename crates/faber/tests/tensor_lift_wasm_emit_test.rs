//! Pin the wasm tensor-lift rows against the corpus oracles through the CLI
//! emit path.

#![cfg(feature = "mir-wasm")]

use std::path::Path;
use std::process::{Command, Stdio};

/// Rows whose lift lowers to the inline flat element loop: the emitted WAT
/// must name the v1 tensor rows `tensor_flatten` and `tensor_from_flat`.
///
/// `ranks-one-to-three-lift` and `an-empty-tensor-lifts-to-an-empty-tensor`
/// also hold a `≻` comparison, whose TensorLift(Gt) refuses on wasm with
/// `mir_wasm_tensor_lift_op_unsupported_not_yet` until the comparisons part of
/// the wasm route admits it; they rejoin this list then.
const LOOP_CASES: &[&str] = &[
    "plus-minus-and-negation-lift-against-a-scalar",
    "plus-and-minus-lift-against-a-scalar-on-either-side",
    "unary-minus-lifts-over-a-tensor-1",
    "unary-minus-lifts-over-a-tensor-2",
    "unary-minus-on-u8-lanes-traps-at-the-store",
    "u8-lanes-widen-at-the-operation",
];

/// The scalar range-rule rows are `check_only` corpus cases: emission must
/// succeed, but the scalar arithmetic carries no tensor loop to the WAT.
const EMIT_ONLY_CASES: &[&str] = &[
    "tensor-lift-range-rule-intermediate-add-widens-to-u16",
    "tensor-lift-range-rule-intermediate-sub-widens-to-i16",
    "tensor-lift-range-rule-intermediate-narrows-only-at-the-store",
];

fn emit_wasm(name: &str) -> (std::process::ExitStatus, String, String) {
    let case = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/behavior/tensor-lift")
        .join(name)
        .join("main.fab");
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "wasm"])
        .arg(&case)
        .stdin(Stdio::null())
        .output()
        .expect("run faber emit --target wasm");
    (
        output.status,
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn tensor_lift_rows_emit_wasm_loops_naming_the_v1_tensor_rows() {
    for name in LOOP_CASES {
        let (status, stdout, stderr) = emit_wasm(name);
        assert!(
            status.success(),
            "{name}: exit {:?}\n{stderr}",
            status.code()
        );
        assert!(stdout.contains("tensor_flatten"), "{name}: {stdout}");
        assert!(stdout.contains("tensor_from_flat"), "{name}: {stdout}");
    }
}

#[test]
fn scalar_range_rule_rows_emit_wasm_without_failure() {
    for name in EMIT_ONLY_CASES {
        let (status, _stdout, stderr) = emit_wasm(name);
        assert!(
            status.success(),
            "{name}: exit {:?}\n{stderr}",
            status.code()
        );
    }
}
