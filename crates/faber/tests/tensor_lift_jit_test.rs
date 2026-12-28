//! Pin the eager tensor bridge against the unmodified corpus oracles.
#![cfg(all(feature = "run", feature = "mir-clif"))]

use std::path::Path;
use std::process::{Command, Stdio};

const CASES: &[&str] = &[
    "a-constant-beyond-the-element-widens-the-join",
    "a-negative-i16-store-into-u8-traps",
    "a-widened-300-store-into-u8-traps",
    "a-zero-float-divisor-is-ieee",
    "a-zero-integer-divisor-traps-with-numerus-division-failed",
    "an-empty-tensor-lifts-to-an-empty-tensor",
    "coalesce-fills-the-none-elements",
    "comparisons-produce-a-boolean-tensor",
    "equality-compares-whole-tensors-to-one-verdict",
    "extrema-lift-tensor-against-tensor-and-scalar",
    "integer-division-and-remainder-floor-per-element",
    "logic-and-select-evaluate-both-sides",
    "mixed-integer-widths-take-the-range-rule-between-tensors",
    "nan-compares-false-everywhere-and-unequal-to-itself",
    "plus-minus-and-negation-lift-against-a-scalar",
    "ranks-one-to-three-lift",
    "select-takes-scalar-branches",
    "times-split-and-remainder-lift-against-a-scalar",
    "true-division-by-an-integer-zero-divisor-traps",
    "true-division-takes-ruling-23-widths",
    "u8-lanes-widen-at-the-operation",
    "unary-minus-on-u8-lanes-traps-at-the-store",
    "whole-equality-differs-across-run-time-shapes-without-an-error",
];

#[test]
fn tensor_lifts_match_all_twenty_three_corpus_oracles() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for name in CASES {
        let case = root
            .join("corpus/behavior/tensor-lift")
            .join(name)
            .join("main.fab");
        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .args(["corpus"])
            .arg(case)
            .args(["--target", "clif-jit"])
            .stdin(Stdio::null())
            .output()
            .expect("run tensor corpus case");
        assert!(
            output.status.success(),
            "{name}: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
