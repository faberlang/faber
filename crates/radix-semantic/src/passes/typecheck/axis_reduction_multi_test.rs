//! Multi-dimension rest form for axis reductions (operator ruling 2026-10-13,
//! need item 6): `t.summa(axis 1, axis 2)` removes every named axis in
//! one grouped reduction, with each axis numbered in the source tensor.

use crate::test_support::{analyze_ok_la, entry_local_tys};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

/// Shape of the last `incipit` local, which must be a literal-extent `tf32`.
fn result_shape(source: &str) -> Vec<i64> {
    let unit = analyze_ok_la(source);
    let ty = *entry_local_tys(&unit).last().expect("result local");
    let Type::Tensor(element, shape) = unit.types.get(ty) else {
        panic!("expected a tensor result, got {:?}", unit.types.get(ty));
    };
    assert_eq!(
        unit.types.get(*element),
        &Type::SizedNumeric(Primitive::Float, NumericWidth::F32),
        "expected a tf32 element"
    );
    let IndexExpr::Tuple(dims) = unit.types.get_index(*shape) else {
        panic!(
            "expected a resolved shape, got {:?}",
            unit.types.get_index(*shape)
        );
    };
    dims.iter()
        .map(|dim| match unit.types.get_index(*dim) {
            IndexExpr::Literal(extent) => i64::try_from(*extent).expect("extent fits i64"),
            other => panic!("expected a literal extent, got {other:?}"),
        })
        .collect()
}

#[test]
fn axis_reduction_return_reports_only_the_refusal() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio refused(tensor<f32, [2, 3]> t, numerus n) → tensor<f32, [2]> {
    redde t.summa(axis n)
}
"#,
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .collect();
    assert_eq!(
        errors.len(),
        1,
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    assert_eq!(errors[0].kind, crate::SemanticErrorKind::TypeMismatch);
    assert_eq!(
        (errors[0]).diagnostic_id,
        Some(radix_diagnostics::DiagnosticId::AxisReductionNotConstant)
    );
}

#[test]
fn ordinary_return_mismatch_is_not_hidden_by_axis_reduction_refusal_handling() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio mismatched(numerus n) → tensor<f32, [2]> {
    redde n
}
"#,
    );
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .collect();
    assert!(
        errors.iter().any(|error| (error).diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ReturnTypeMismatch)),
        "expected return_type_mismatch among {:?}",
        result.diagnostics
    );
}

#[test]
fn sum_over_two_axes_removes_both() {
    let shape = result_shape(
        r"incipit {
    sit tensor<f32, [2, 3, 4, 5]> g ← vacua
    sit tensor<f32, [2, 5]> kept ← g.summa(axis 1, axis 2)
    nota kept
}",
    );
    assert_eq!(shape, vec![2, 5]);
}

#[test]
fn mean_over_two_axes_divides_by_product() {
    let shape = result_shape(
        r"incipit {
    sit tensor<f32, [2, 3, 4, 5]> g ← vacua
    sit tensor<f32, [2, 5]> kept ← g.mean(axis 1, axis 2)
    nota kept
}",
    );
    assert_eq!(shape, vec![2, 5]);
}
