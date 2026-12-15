#![cfg(all(feature = "mir-clif", feature = "private-tests"))]

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

#[test]
fn non_native_conversions_run_corpus_cases() {
    for (name, source) in [
        (
            "packed",
            include_str!(
                "../../../../corpus/behavior/non-native-ints/accept-packed-word-and-byte-conversions/main.fab"
            ),
        ),
        (
            "signed",
            include_str!("../../../../corpus/behavior/non-native-ints/run-signed-conversion-recovery/main.fab"),
        ),
    ] {
        let (source, expected) = source.split_once("\n+++ text stdout\n").unwrap();
        let expected: Vec<&str> = expected.lines().collect();
        let out = run_source_clif_jit(&ClifRunRequest::new(format!("{name}.fab"), source));
        assert_eq!(out.assert_ok(), expected.as_slice(), "{name}");
    }
}
