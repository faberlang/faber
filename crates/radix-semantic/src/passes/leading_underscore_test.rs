//! Coverage for the leading-underscore style warning (design note, WARN030).
//!
//! Each declaration kind warns once, at the declared identifier; uses of the
//! name do not warn again; a bare `_` never warns.

use crate::test_support::{analyze_source_la, has_arg};
use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_diagnostics::DiagnosticId;

fn underscore_findings(source: &str) -> Vec<SemanticError> {
    analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|diag| diag.kind == SemanticErrorKind::Warning(WarningKind::LeadingUnderscore))
        .cloned()
        .collect()
}

fn assert_single(source: &str, name: &str, kind: &str) {
    let findings = underscore_findings(source);
    assert_eq!(findings.len(), 1, "{findings:?}");
    let finding = &findings[0];
    assert!(
        !finding.is_error(),
        "leading `_` is a warning, not an error"
    );
    assert_eq!(crate::semantic_spec(finding.kind).code, "WARN030");
    assert_eq!(finding.diagnostic_id, Some(DiagnosticId::LeadingUnderscore));
    assert!(
        has_arg(finding, "name", name),
        "expected name={name} in {:?}",
        finding.args
    );
    assert!(
        has_arg(finding, "kind", kind),
        "expected kind={kind} in {:?}",
        finding.args
    );
}

#[test]
fn function_name_warns() {
    assert_single(
        "functio _auxilium() → signatus { redde 1 }\nincipit { nota _auxilium() }",
        "_auxilium",
        "function",
    );
}

#[test]
fn method_name_warns() {
    assert_single(
        "genus Punctum {\n    varia signatus x\n    functio _norma() → signatus { redde ego.x }\n}",
        "_norma",
        "function",
    );
}

#[test]
fn type_name_warns() {
    assert_single(
        "genus _Punctum {\n    varia signatus x\n}",
        "_Punctum",
        "type",
    );
}

#[test]
fn type_alias_name_warns() {
    assert_single("typus _Numeri = signatus", "_Numeri", "type");
}

#[test]
fn field_name_warns() {
    assert_single("genus Punctum {\n    varia signatus _x\n}", "_x", "field");
}

#[test]
fn local_warns_once_at_declaration() {
    assert_single(
        "incipit {\n    sit signatus _n ← 1\n    nota _n\n    nota _n\n}",
        "_n",
        "local",
    );
}

#[test]
fn parameter_warns() {
    assert_single(
        "functio duplex(signatus _n) → signatus { redde _n * 2 }\nincipit { nota duplex(2) }",
        "_n",
        "parameter",
    );
}

#[test]
fn enum_member_warns_as_constant() {
    assert_single("ordo Color { _Red, Green }", "_Red", "constant");
}

#[test]
fn enum_without_leading_underscore_never_warns() {
    let source = "ordo Color { Red, Green }";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(underscore_findings(source).is_empty());
}

#[test]
fn union_variant_warns_as_type() {
    assert_single(
        "discretio Figura { _Circulus { fractus r }, Quadratum { fractus l } }",
        "_Circulus",
        "type",
    );
}

#[test]
fn size_binding_warns() {
    assert_single("incipit { sit magnitudo _N ← 4 }", "_N", "local");
}

#[test]
fn static_warns() {
    assert_single("fixum signatus _LIMES = 4096", "_LIMES", "constant");
}

#[test]
fn top_level_const_warns_as_constant_and_local_const_as_local() {
    assert_single("fixum signatus _LIMES = 4096", "_LIMES", "constant");
    assert_single(
        "incipit {\n    fixum signatus _n = 4\n    nota _n\n}",
        "_n",
        "local",
    );
}

#[test]
fn bare_hole_never_warns() {
    let source = "incipit {\n    sit lista<signatus> triplex ← [1, 2, 3]\n    \
        sit [?, medius, ?] ← triplex\n    sit _ x ← medius\n    nota x\n}";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(underscore_findings(source).is_empty());
}

#[test]
fn plain_names_never_warn() {
    let source = "functio duplex(signatus n) → signatus { redde n * 2 }\n\
        incipit { sit signatus n_x ← duplex(2)\n nota n_x }";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(underscore_findings(source).is_empty());
}

#[test]
fn anonymous_answer_head_does_not_warn_on_synthetic_name() {
    let source = "responsum '@demo/salutatio:saluta' (textus nomen) → textus {\n\
        redde nomen\n\
    }\n\
    responsum '@demo/host:tempus' () externa → textus\n\
    incipit {\n\
        sit textus r ← ad '@demo/salutatio:saluta' (\"munde\") ↦ textus\n\
        nota r\n\
    }";
    let result = analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(
        underscore_findings(source).is_empty(),
        "anonymous answer head should not emit W0049: {:?}",
        underscore_findings(source)
    );
}

#[test]
fn anonymous_answer_head_still_warns_on_parameter_and_local() {
    assert_single(
        "responsum '@demo/salutatio:saluta' (textus _nomen) → textus {\n\
            redde _nomen\n\
        }",
        "_nomen",
        "parameter",
    );
}

#[test]
fn legacy_answer_annotation_still_warns_on_function_name() {
    assert_single(
        "@ ad '@demo/salutatio:saluta'\n\
        functio _saluta(textus nomen) → textus { redde nomen }",
        "_saluta",
        "function",
    );
}
