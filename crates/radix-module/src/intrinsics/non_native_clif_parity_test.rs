#![cfg(all(feature = "mir-clif", feature = "private-tests"))]

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

#[test]
fn non_native_int_clif_parity_cases() {
    for (name, source) in [
        (
            "stored_u6_arith",
            include_str!("../../../../corpus/behavior/non-native-ints/run-stored-u6-arith/main.fab"),
        ),
        (
            "scalar_widening_narrowing",
            include_str!("../../../../corpus/behavior/non-native-ints/run-scalar-widening-narrowing/main.fab"),
        ),
        (
            "trailing_pad_zeroing",
            include_str!("../../../../corpus/behavior/non-native-ints/run-trailing-pad-zeroing/main.fab"),
        ),
        (
            "store_policies",
            include_str!("../../../../corpus/behavior/non-native-ints/run-store-policies/main.fab"),
        ),
    ] {
        let (source, expected) = source.split_once("\n+++ text stdout\n").unwrap();
        let expected: Vec<&str> = expected.lines().collect();
        let out = run_source_clif_jit(&ClifRunRequest::new(format!("{name}.fab"), source));
        assert_eq!(out.assert_ok(), expected.as_slice(), "{name}");
    }

    for (name, source, expected_stdout, expected_stderr) in [
        (
            "stored_i6_mul_trap",
            include_str!("../../../../corpus/behavior/non-native-ints/run-stored-i6-mul-trap/main.fab"),
            &[][..],
            "961 does not fit in `signed[6]`",
        ),
        (
            "inf_trapping_u6_store",
            include_str!("../../../../corpus/behavior/non-native-ints/run-inf-trapping-u6-store/main.fab"),
            &["0", "63"][..],
            "64 does not fit in `unsigned[6]`",
        ),
    ] {
        let source = source
            .split_once("\n+++ text stdout\n")
            .map_or(source, |(body, _)| body);
        let out = run_source_clif_jit(&ClifRunRequest::new(format!("{name}.fab"), source));
        assert!(!out.compile_failed, "{name} should compile: {}", out.stderr);
        assert_eq!(out.exit_code, Some(70), "{name} should trap: {}", out.stderr);
        assert_eq!(out.stdout_lines.as_slice(), expected_stdout, "{name} stdout");
        assert!(
            out.stderr.contains(expected_stderr),
            "{name} stderr missing `{expected_stderr}`: {}",
            out.stderr
        );
    }
}
