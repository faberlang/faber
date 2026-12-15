#![cfg(feature = "private-tests")]
//! Pipeline coverage for narrowed optional field projections.

use super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner;

/// The JSON case exercises genus fields decoded through aliases, optional
/// unions and sponte slots; the narrowing case covers the same nested
/// projection outside JSON. Both failed MIR validation with E0470 when a
/// narrowed base lost its struct type before a second projection.
const CASES: [&str; 2] = [
    include_str!(
        "../../../../corpus/behavior/json-genus/nested-genus-fields-decode-through-aliases-options-and-sponte/main.fab"
    ),
    include_str!(
        "../../../../corpus/behavior/optional-narrowing/narrowed-optional-fields-as-projection-bases/main.fab"
    ),
];

fn case_body(source: &str) -> &str {
    source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
}

#[test]
fn nested_json_optional_fields_lower_through_pipeline() {
    let body = case_body(CASES[0]);
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let dump = radix_mir::dump_program(validated.program());
        assert_eq!(dump.matches("option unwrap_assume").count(), 2, "{dump}");
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}

#[test]
fn narrowed_optional_projection_bases_lower_through_pipeline() {
    let body = case_body(CASES[1]);
    with_lowered_case_mode_and_interner(body, "en", false, true, |validated, interner| {
        let object = radix_mir_clif::emit_object(validated, interner).expect("CLIF object emission");
        assert!(!object.bytes.is_empty());
    });
}
