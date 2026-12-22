//! Parser contract for DECISIONS design note: `ordo` and `discretio` are data only.
//!
//! A function declared inside a sum type, or an `implet` clause on its header,
//! reports one pointed `DeclarationInvalid` diagnostic (`sum_type_function` /
//! `sum_type_implements`) instead of a generic separator or expression error.

use crate::ParseErrorKind;
use crate::test_support::{parse_ok_la, parse_program_la};

fn assert_single_issue(source: &str, id: radix_diagnostics::DiagnosticId) {
    let result = parse_program_la(source);
    assert_eq!(
        result.errors.len(),
        1,
        "expected exactly one pointed error, got {:?}",
        result.errors
    );
    let error = &result.errors[0];
    assert_eq!(error.kind, ParseErrorKind::DeclarationInvalid);
    assert_eq!(error.diagnostic_id, Some(id), "got {error:?}");
}

#[test]
fn function_inside_ordo_is_sum_type_function() {
    assert_single_issue(
        "ordo Color {\n    rubrum,\n    functio f() → signatus { redde 1 }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
    assert_single_issue(
        "ordo Color {\n    functio f() → signatus { redde 1 }\n    rubrum\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
    assert_single_issue(
        "ordo Color {\n    rubrum\n    functio f() → signatus { redde 1 }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
    assert_single_issue(
        "discretio Figura {\n    Circulus { fractus r }\n    functio area() → fractus { redde 0.0 }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
}

#[test]
fn function_inside_discretio_is_sum_type_function() {
    assert_single_issue(
        "discretio Figura {\n    Circulus { fractus r },\n    functio area() → fractus { redde 0.0 }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
    assert_single_issue(
        "discretio Figura {\n    functio area() → fractus { redde 0.0 }\n    Circulus { fractus r }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
}

#[test]
fn annotated_function_inside_discretio_is_sum_type_function() {
    assert_single_issue(
        "discretio Figura {\n    @ publica\n    functio area() → fractus { redde 0.0 }\n    Circulus { fractus r }\n}\n",
        radix_diagnostics::DiagnosticId::SumTypeFunction,
    );
}

#[test]
fn implet_on_sum_type_header_is_sum_type_implements() {
    assert_single_issue(
        "ordo Color implet Nominatum { rubrum }\n",
        radix_diagnostics::DiagnosticId::SumTypeImplements,
    );
    assert_single_issue(
        "discretio Figura implet Mensurabile { Circulus }\n",
        radix_diagnostics::DiagnosticId::SumTypeImplements,
    );
    assert_single_issue(
        "discretio Capsa<T> implet Mensurabile { Plena { T valor } }\n",
        radix_diagnostics::DiagnosticId::SumTypeImplements,
    );
}

#[test]
fn recovery_resumes_after_the_rejected_member() {
    let result = parse_program_la(
        "ordo Color {\n    rubrum,\n    functio f() → signatus { redde 1 }\n}\nfunctio g() → signatus { redde 2 }\n",
    );
    assert_eq!(result.errors.len(), 1, "got {:?}", result.errors);
    let program = result.program.expect("program");
    assert_eq!(program.statements.len(), 2);
}

#[test]
fn plain_sum_types_still_parse() {
    let _ = parse_ok_la("ordo Color { rubrum, viridis }\n");
    let _ = parse_ok_la(
        "discretio Figura {\n    Circulus { fractus r },\n    Quadratum { fractus latus }\n}\n",
    );
}
