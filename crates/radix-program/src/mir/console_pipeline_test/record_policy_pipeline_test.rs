#![cfg(feature = "private-tests")]
//! Record policy stores through semantic analysis and MIR validation.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;

#[test]
fn record_arrow_policy_construction_validates() {
    for case in [
        include_str!(
            "../../../../../corpus/behavior/store-policy/construction-record-arrow-policy/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/store-policy/construction-record-arrow-policy-signed/main.fab"
        ),
    ] {
        let body = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ ")
            .unwrap()
            .0;
        with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
            let object =
                radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
            assert!(!object.bytes.is_empty());
        });
    }
}
