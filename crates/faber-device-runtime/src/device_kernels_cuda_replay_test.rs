//! Tests for CUDA emitter module entry validation.

#[test]
fn module_entries_disambiguate_stage_names_and_ignore_comments_and_strings() {
    let stages = ["a-b", "a_b"];
    let module = r#".file 1 ".entry fake"
        // .entry fake()
        /* .entry fake() */
        .visible .entry kir_a_b() {}
        .visible .entry /* a different stage */ kir_a_b_2() {}"#;
    super::validate_module_entries(stages.into_iter(), module).unwrap();
    for invalid in [
        ".entry kir_a_b() {}",
        ".entry kir_a_b() {} .entry kir_a_b() {}",
        ".entry kir_a_b() {} /* .entry kir_a_b_2() {} */",
        ".entry kir_a_b() {} .entry kir_a_b_2() {} .entry extra() {}",
    ] {
        assert!(super::validate_module_entries(stages.into_iter(), invalid).is_err());
    }
}
