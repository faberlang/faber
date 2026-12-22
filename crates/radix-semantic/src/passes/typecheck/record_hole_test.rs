//! RR-3 — ratio element-hole solving and union-hole rejection.

use crate::passes::typecheck::test_support;
use crate::{NumericWidth, Primitive, Type};

#[test]
fn anonymous_record_element_hole_solves_from_constructor_witness() {
    let result = test_support::analyze_source_la(
        r"
incipit {
    sit ratio<g: _, w: signatus> r ← ratio<g: f32, w: signatus> { g = 1.0, w = 2 }
    nota r.g + 0.0
}
",
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let local_ty = test_support::entry_local_tys(&result)
        .into_iter()
        .next()
        .expect("r local");
    let Type::Record(fields) = result.types.get(local_ty) else {
        panic!(
            "expected record local type, got {:?}",
            result.types.get(local_ty)
        );
    };
    assert_eq!(fields.len(), 2);
    let mut saw_f32 = false;
    let mut saw_number = false;
    for field_ty in fields.values() {
        match result.types.get(*field_ty) {
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => saw_f32 = true,
            Type::Primitive(Primitive::Signed) => saw_number = true,
            other => panic!("unexpected field type {other:?}"),
        }
    }
    assert!(saw_f32, "hole should solve to f32: {fields:?}");
    assert!(saw_number, "w should remain signatus: {fields:?}");
}

#[test]
fn list_union_hole_keeps_existing_warn017_behavior() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"
incipit {
    sit lista<∪> values ← [1, 2]
    nota values[0]
}
",
    );
    assert!(
        diagnostics.iter().all(|diagnostic| !diagnostic.is_error()),
        "lista<∪> must remain legal: {diagnostics:?}"
    );
    assert_eq!(
        diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnUnionHoleSolvedMonomorphically017))
            .count(),
        1,
        "lista<∪> keeps WARN017: {diagnostics:?}"
    );
}
