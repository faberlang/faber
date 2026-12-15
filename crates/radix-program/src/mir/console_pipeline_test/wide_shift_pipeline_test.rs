#![cfg(feature = "private-tests")]
//! Source-to-CLIF coverage for narrow operands producing wide shifts.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;

#[test]
fn wide_shift_uses_limb_arithmetic_through_pipeline() {
    let cases = [
        include_str!("../../../../../corpus/behavior/wide-shift/checked-store/main.fab"),
        include_str!("../../../../../corpus/behavior/wide-shift/negative-count/main.fab"),
        include_str!("../../../../../corpus/behavior/wide-shift/lost-bits/main.fab"),
        include_str!("../../../../../corpus/behavior/wide-shift/intermediates/main.fab"),
    ];
    for case in cases {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        with_lowered_case_mode_and_interner(source, "en", false, true, |validated, interner| {
            let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object");
            let symbol = radix_mir_clif::abi::WIDE_LIMBS_BINOP.name.as_bytes();
            assert!(
                object
                    .bytes
                    .windows(symbol.len())
                    .any(|window| window == symbol),
                "wide arithmetic must use limbs"
            );
        });
    }
}
