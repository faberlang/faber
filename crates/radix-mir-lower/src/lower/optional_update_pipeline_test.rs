#![cfg(feature = "private-tests")]
//! Copy-with-changes retains the optional carrier of an inherited class field.

#[test]
fn inherited_optional_class_emits_clif() {
    let case = include_str!("../../../../corpus/behavior/optional-copy/update-inherited-optional-class/main.fab");
    let source = case.split_once("+++ faber\n").unwrap().1;
    super::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        true,
        |validated, interner| {
            radix_mir_clif::emit_object(validated, interner).expect("optional update emits CLIF");
        },
    );
}
