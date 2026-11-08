use crate::test_support::{parse_ok_la, parse_program, parse_program_la};

#[test]
fn latin_test_pack_parses_incipit() {
    // Pin keyword claiming, not semantic entry validity.
    let result = parse_ok_la("incipit { }");
    assert!(result.success());
}

#[test]
fn latin_test_pack_matches_packless_surface() {
    // Count agreement alone does not establish syntax-tree equivalence.
    let source = "generis numerus LIMES = 4 * 1024";
    assert_eq!(
        parse_program_la(source).errors.len(),
        parse_program(source).errors.len()
    );
}
