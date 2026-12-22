//! IL-3 — iuncta element-hole solving and union-hole rejection.

use crate::passes::typecheck::test_support;
use crate::{Primitive, Type};

#[test]
fn tuple_element_hole_solves_from_constructor_witness() {
    let result = test_support::analyze_source_la(
        r"
incipit {
    sit iuncta<f32, _> pair ← iuncta<f32, signatus> [1.0, 2]
    nota pair[1] + 0
}
",
    );
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    let local_ty = test_support::entry_local_tys(&result)
        .into_iter()
        .next()
        .expect("pair local");
    let Type::Tuple(elements) = result.types.get(local_ty) else {
        panic!(
            "expected tuple local type, got {:?}",
            result.types.get(local_ty)
        );
    };
    assert_eq!(elements.len(), 2);
    assert!(matches!(
        result.types.get(elements[1]),
        Type::Primitive(Primitive::Int)
    ));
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
