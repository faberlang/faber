//! `est` / `non est` type-target resolution (DECISIONS design note, superseding design note).
//!
//! The right-hand side is always a type (design note/design note), so an imported type —
//! qualified (`aux.Felis`) or selectively imported (`Canis`) — is a legal
//! target. A right-hand side that resolves to a value is rejected by name:
//! value comparison belongs to the equality family.

use std::collections::BTreeMap;

use radix_diagnostics::DiagnosticId;

use crate::Primitive;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceLibraryIdentity, InterfaceStructExport,
    InterfaceStructField, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support;

const EXPECTED_ID: DiagnosticId = DiagnosticId::IsValueRhs;

fn record(name: &str) -> FileExport {
    FileExport {
        name: name.to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            params: Vec::new(),
            name: name.to_owned(),
            fields: vec![InterfaceStructField {
                name: "nomen".to_owned(),
                ty: InterfaceTypeSnapshot::Primitive(Primitive::String),
                optional: false,
                required: true,
                default: None,
                modifier: None,
                visibility: radix_syntax::MemberVisibility::Public,
            }],
            methods: Vec::new(),
            annotation_contract: None,
        }),
    }
}

fn aux_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    // One module identity, so the namespace and path installs unify.
    interface.identity = Some(InterfaceLibraryIdentity {
        provider: "faber".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["aux".to_owned()],
    });
    interface.insert(record("Felis"));
    interface.insert(record("Canis"));
    interface.insert(FileExport {
        name: "NOMEN".to_owned(),
        kind: FileExportKind::Const(InterfaceTypeSnapshot::Primitive(Primitive::String), None),
    });
    interface
}

/// Analyze `source` with `./aux` installed both as the `aux` namespace and
/// under its path (the key selective imports resolve through).
fn analyze(source: &str) -> test_support::AnalyzedFixture {
    let tiers = BTreeMap::from([
        ("Felis".to_owned(), VisibilityTier::Public),
        ("Canis".to_owned(), VisibilityTier::Public),
        ("NOMEN".to_owned(), VisibilityTier::Public),
    ]);
    test_support::analyze_source_with_import_contract_la(
        source,
        BTreeMap::from([
            ("aux".to_owned(), tiers.clone()),
            ("./aux".to_owned(), tiers),
        ]),
        BTreeMap::from([
            ("aux".to_owned(), aux_interface()),
            ("./aux".to_owned(), aux_interface()),
        ]),
    )
}

fn has_diagnostic_id(result: &test_support::AnalyzedFixture, expected: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|err| err.is_error() && test_support::has_id(err, expected))
}

fn assert_is_value_rhs(source: &str) {
    let result = analyze(source);
    assert!(
        has_diagnostic_id(&result, EXPECTED_ID),
        "expected {EXPECTED_ID:?}, got: {:?}",
        result.diagnostics
    );
}

// ---------------------------------------------------------------------------
// design note/design note: imported types are legal `est` targets
// ---------------------------------------------------------------------------

#[test]
fn is_qualified_imported_type_is_legal() {
    let result = analyze(
        r#"importa ex "./aux" aux

functio f(aux.Felis ∪ aux.Canis x) → bivalens {
    redde x ⊨ aux.Felis
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn non_is_qualified_imported_type_is_legal() {
    let result = analyze(
        r#"importa ex "./aux" aux

functio f(aux.Felis ∪ aux.Canis x) → bivalens {
    redde x ⊭ aux.Canis
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn is_selective_imported_type_is_legal() {
    let result = analyze(
        r#"importa ex "./aux" fixum Felis, Canis

functio f(Felis ∪ Canis x) → bivalens {
    redde x ⊨ Canis
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

// ---------------------------------------------------------------------------
// design note: a value right-hand side names the equality operator
// ---------------------------------------------------------------------------

#[test]
fn is_imported_const_value_is_rejected() {
    // A const export is a value: `est` against it is not a type test.
    assert_is_value_rhs(
        r#"importa ex "./aux" aux

functio f(textus x) → bivalens {
    redde x ⊨ aux.NOMEN
}

incipit { tacet }"#,
    );
}

#[test]
fn is_local_value_name_is_rejected() {
    assert_is_value_rhs("functio f(signatus x, signatus aliud) → bivalens { redde x ⊨ aliud }");
}

#[test]
fn is_boolean_literal_is_rejected() {
    assert_is_value_rhs("functio f(ignotum x) → bivalens { redde x ⊨ verum }");
    assert_is_value_rhs("functio f(ignotum x) → bivalens { redde x ⊭ falsum }");
}

// ---------------------------------------------------------------------------
// design note: selective imports bind types as well as values
// ---------------------------------------------------------------------------

#[test]
fn selective_type_import_binds_a_type_name() {
    let result = analyze(
        r#"importa ex "./aux" fixum Canis

functio nomen(Canis c) → textus {
    redde c.nomen
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn selective_type_import_alias_binds_the_local_name() {
    let result = analyze(
        r#"importa ex "./aux" fixum Canis ut Hund

functio nomen(Hund c) → textus {
    redde c.nomen
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn selective_type_import_is_the_imported_type() {
    // The bare selective name and the qualified path are one type: a value of
    // one flows into a slot of the other with no conversion.
    let result = analyze(
        r#"importa ex "./aux" aux
importa ex "./aux" fixum Canis

functio nomen(Canis c) → textus {
    redde c.nomen
}

functio f(aux.Canis c) → textus {
    redde nomen(c)
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn selective_value_import_still_binds_a_value() {
    let result = analyze(
        r#"importa ex "./aux" fixum NOMEN

functio f() → textus {
    redde NOMEN
}

incipit { tacet }"#,
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn selective_type_import_is_not_a_value() {
    let result = analyze(
        r#"importa ex "./aux" fixum Canis

incipit {
    nota Canis
}"#,
    );
    assert!(
        has_diagnostic_id(&result, DiagnosticId::NameNotValue),
        "{:?}",
        result.diagnostics
    );
}
