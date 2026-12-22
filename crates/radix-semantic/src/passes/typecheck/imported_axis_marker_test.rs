//! Imported axis-marked parameters keep the call-site echo rule (polish
//! A-202): a local `functio rows(axis numerus a)` requires every call to
//! write `axis` again (`SEM057:axis_marker_required`). The file interface
//! must carry the flag on the exported parameter record so an importer's
//! call is refused exactly like the producer's own call.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use std::collections::BTreeMap;

use radix_diagnostics::DiagnosticId;

use crate::Primitive;
use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceMethodExport,
    InterfaceParam, InterfaceStructExport, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{self, AnalyzedFixture};

const EXPECTED_ID: DiagnosticId = DiagnosticId::AxisMarkerRequired;

fn error_ids(unit: &AnalyzedFixture) -> Vec<Option<DiagnosticId>> {
    unit.diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

fn has_diagnostic_id(unit: &AnalyzedFixture, expected: DiagnosticId) -> bool {
    unit.diagnostics
        .iter()
        .any(|diagnostic| diagnostic.is_error() && test_support::has_id(diagnostic, expected))
}

/// One `axis numerus` parameter.
fn axis_param() -> InterfaceParam {
    InterfaceParam {
        ty: InterfaceTypeSnapshot::Primitive(Primitive::Int),
        mode: crate::SemanticParamMode::Owned,
        optional: false,
        sponte: false,
        axis: true,
        has_default: false,
    }
}

fn rows_callable() -> InterfaceCallable {
    InterfaceCallable {
        mutates_receiver: Some(false),
        type_params: Vec::new(),
        params: vec![axis_param()],
        ret: Box::new(InterfaceTypeSnapshot::Primitive(Primitive::Int)),
        err: None,
        is_async: false,
        is_generator: false,
        tensor_edge_policy_requirements: Vec::new(),
        eligibility: None,
        device: None,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }
}

fn axis_rows_method() -> InterfaceMethodExport {
    InterfaceMethodExport {
        name: "rows".to_owned(),
        callable: rows_callable(),
        visibility: radix_syntax::MemberVisibility::Public,
        unavailable: Vec::new(),
    }
}

fn axis_rows_interface() -> FileInterface {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "rows".to_owned(),
        kind: FileExportKind::Function(rows_callable()),
    });
    interface.insert(FileExport {
        name: "Row".to_owned(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            is_json: false,
            implements: Vec::new(),
            name: "Row".to_owned(),
            params: Vec::new(),
            fields: Vec::new(),
            methods: vec![axis_rows_method()],
            annotation_contract: None,
        }),
    });
    interface
}

fn analyze_imported(source: &str) -> AnalyzedFixture {
    let rows = BTreeMap::from([
        ("rows".to_owned(), VisibilityTier::Public),
        ("Row".to_owned(), VisibilityTier::Public),
    ]);
    test_support::analyze_source_with_import_contract_la(
        source,
        BTreeMap::from([("lib".to_owned(), rows)]),
        BTreeMap::from([("lib".to_owned(), axis_rows_interface())]),
    )
}

// LOCAL FORM

#[test]
fn local_axis_parameter_requires_the_marker() {
    let unit = test_support::analyze_source_la(
        "functio rows(axis signatus a) → signatus { redde a + 1 }\n\
incipit {\n    sit signatus x ← rows(1)\n}",
    );
    assert!(
        has_diagnostic_id(&unit, EXPECTED_ID),
        "diagnostics: {:?}",
        unit.diagnostics
    );
}

#[test]
fn local_instance_method_axis_parameter_requires_the_marker() {
    let unit = test_support::analyze_source_la(
        "genus Row {\n    functio rows(axis signatus a) → signatus { redde a + 1 }\n}\n\
functio use(Row r) → signatus { redde r.rows(1) }",
    );
    assert!(
        has_diagnostic_id(&unit, EXPECTED_ID),
        "diagnostics: {:?}",
        unit.diagnostics
    );
}

// IMPORTED FORM

#[test]
fn imported_axis_parameter_requires_the_marker() {
    let unit = analyze_imported(
        r#"importa ex "./lib" lib

incipit {
    sit signatus x ← lib.rows(1)
}"#,
    );
    assert!(
        has_diagnostic_id(&unit, EXPECTED_ID),
        "an imported axis parameter must echo `axis` like the local form, got: {:?}",
        error_ids(&unit)
    );
}

#[test]
fn imported_axis_parameter_accepts_the_marker() {
    let unit = analyze_imported(
        r#"importa ex "./lib" lib

incipit {
    sit signatus x ← lib.rows(axis 1)
}"#,
    );
    assert!(
        unit.is_ok(),
        "an echoed imported axis argument must check, got: {:?}",
        unit.diagnostics
    );
}

#[test]
fn imported_instance_method_axis_parameter_requires_the_marker() {
    let unit = analyze_imported(
        r#"importa ex "./lib" lib

functio use(lib.Row r) → signatus {
    redde r.rows(1)
}"#,
    );
    assert!(
        has_diagnostic_id(&unit, EXPECTED_ID),
        "an imported method axis parameter must echo `axis` like the local form, got: {:?}",
        error_ids(&unit)
    );
}
