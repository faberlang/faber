//! Focused proofs for the two-family comma separator law.

use crate::test_support::{parse_ok_la, parse_program_la};

fn assert_issue(source: &str, id: radix_diagnostics::DiagnosticId, position: &str) {
    let result = parse_program_la(source);
    assert!(
        result.errors.iter().any(|error| {
            error.diagnostic_id == Some(id)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "position" && arg.value == position)
        }),
        "expected {id:?} at {position}, got {:?}",
        result.errors
    );
}

#[test]
fn missing_discretio_variant_separator_is_targeted() {
    assert_issue(
        "discretio Color { Rubrum Viridis }",
        radix_diagnostics::DiagnosticId::ItemListMissingSeparator,
        "discretio_variants",
    );
}

#[test]
fn discretio_payload_comma_is_targeted() {
    assert_issue(
        "discretio Color { Rubrum { signatus value, signatus other } }",
        radix_diagnostics::DiagnosticId::DeclarationBlockComma,
        "discretio_payload",
    );
}

#[test]
fn comma_less_discretio_payload_remains_lawful() {
    let _ = parse_ok_la("discretio Color { Rubrum { signatus red signatus green } }");
}

#[test]
fn item_list_trailing_comma_is_targeted() {
    assert_issue(
        "functio f(signatus value,) → vacuum { }",
        radix_diagnostics::DiagnosticId::ItemListTrailingComma,
        "function_parameters",
    );
}

#[test]
fn tuple_type_arguments_trailing_comma_is_targeted() {
    assert_issue(
        "incipit { sit _ pair ← iuncta<textus, signatus,> [\"salve\", 42] }",
        radix_diagnostics::DiagnosticId::ItemListTrailingComma,
        "type_arguments",
    );
}
