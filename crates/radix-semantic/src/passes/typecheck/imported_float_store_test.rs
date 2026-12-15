use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceConstValue, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use std::collections::BTreeMap;

fn analyze(body: &str, value: Option<f64>) -> crate::test_support::AnalyzedFixture {
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "BAD".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::SizedNumeric(crate::Primitive::Float, crate::NumericWidth::F64),
            value.map(InterfaceConstValue::Float),
        ),
    });
    interface.insert(FileExport {
        name: "sub.BAD".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::SizedNumeric(crate::Primitive::Float, crate::NumericWidth::F64),
            value.map(InterfaceConstValue::Float),
        ),
    });
    interface.insert(FileExport {
        name: "sub.inner.BAD".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::SizedNumeric(crate::Primitive::Float, crate::NumericWidth::F64),
            value.map(InterfaceConstValue::Float),
        ),
    });
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    config.namespace_exports = BTreeMap::from([(
        "m".to_owned(),
        BTreeMap::from([
            ("BAD".to_owned(), VisibilityTier::Public),
            ("sub.BAD".to_owned(), VisibilityTier::Public),
            ("sub.inner.BAD".to_owned(), VisibilityTier::Public),
        ]),
    )]);
    config.file_interfaces = BTreeMap::from([("m".to_owned(), interface)]);
    crate::test_support::analyze_source_with_config(
        &format!("import from \"./m\" let m\n{body}"),
        config,
    )
}

#[test]
fn imported_float_constants_in_policy_stores() {
    let id = radix_diagnostics::DiagnosticId::StoreConstantOutOfRange;
    for body in [
        "main { let trapping<f64, 0.0 … 1.0> x ← 2.0 }",
        "main { let trapping<f64, 0.0 … 1.0> x ← m.BAD }",
        "main { let trapping<f64, 0.0 … 1.0> x ← m.sub.BAD }",
        "main { let trapping<f64, 0.0 … 1.0> x ← m.sub.inner.BAD }",
        "main { const f64 local = m.BAD\n let trapping<f64, 0.0 … 1.0> x ← local }",
        "const f64 B = A + 1.0\nconst f64 A = m.BAD\nmain { let trapping<f64, 0.0 … 1.0> x ← B }",
        "main { let trapping<f64, 0.0 … 1.0> x ← -(m.BAD * -1.0) }",
    ] {
        let fixture = analyze(body, Some(2.0));
        assert!(
            fixture
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(id)),
            "{body}: {:?}",
            fixture.diagnostics
        );
    }
    let dynamic = analyze(
        "main { let trapping<f64> input ← 1.0\n let trapping<f64> x ← input * ∞ }",
        Some(2.0),
    );
    assert!(dynamic.is_ok(), "{:?}", dynamic.diagnostics);
    // The f64 intermediate would lose the decimal before subtraction.  The
    // destination-width exact tree must preserve it for the range decision.
    let exact = analyze(
        "main { let trapping<f64, 0.0 … 0.00000000000000005> x ← m.BAD + 0.0000000000000001 - 1.0 }",
        Some(1.0),
    );
    assert!(
        exact
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(id)),
        "{:?}",
        exact.diagnostics
    );
    let unknown = analyze("main { let trapping<f64> x ← m.BAD }", None);
    assert!(
        !unknown
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(id))
    );
    let cycle = analyze(
        "const f64 A = B\nconst f64 B = A\nmain { let trapping<f64> x ← A }",
        Some(2.0),
    );
    assert!(!cycle.is_ok(), "cycle must retain its existing diagnostic");
    assert!(
        !cycle
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(id)),
        "{:?}",
        cycle.diagnostics
    );
}

#[test]
fn saturating_float_constants_reject_out_of_domain_on_equal() {
    for source in [
        "const saturating<f32> X = ∞\nmain {}",
        "const saturating<f64> X = -∞\nmain {}",
        "const saturating<f32, 0.0 … 1.0> X = 2.0\nmain {}",
        "const saturating<f64, 0.0 … 1.0> X = -1.0\nmain {}",
        "class Box { let saturating<f32, 0.0 … 1.0> x = 2.0 }\nmain {}",
    ] {
        let fixture = analyze(source, Some(2.0));
        assert!(
            fixture.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::StoreConstantOutOfRange)),
            "{source}: {:?}",
            fixture.diagnostics
        );
    }
}
