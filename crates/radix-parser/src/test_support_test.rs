use crate::test_support::{parse_ok_la, parse_program_la, parse_program_registry_direct};

#[test]
fn latin_test_pack_parses_incipit() {
    // Pin keyword claiming, not semantic entry validity.
    let result = parse_ok_la("incipit { }");
    assert!(result.success());
}

#[test]
fn latin_test_pack_matches_registry_direct_surface() {
    let source = "generis signatus LIMES = 4 * 1024";
    // Deliberately compare against pack-less registry-direct Latin lexing.
    assert_eq!(
        parse_program_la(source).errors.len(),
        parse_program_registry_direct(source).errors.len()
    );
}
