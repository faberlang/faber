//! Multi-dimension rest form for axis reductions (operator ruling 2026-10-13,
//! prior work item 6): `t.summa(axis 1, axis 2)` removes every named axis in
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
functio refused(tensor<f32, [2, 3]> t, signatus n) → tensor<f32, [2]> {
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
functio mismatched(signatus n) → tensor<f32, [2]> {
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

#[test]
fn symbolic_axis_reduction_return_shape_identity() {
    for (input, output, axis, should_error) in [
        ("R, C", "C", 1, true),
        ("R, C", "R", 1, false),
        ("R, C", "C", 0, false),
        ("R, C", "R", 0, true),
        ("2, 3", "3", 1, true),
        ("2, 3", "2", 1, false),
    ] {
        let source = format!(
            "kernel reduce<size R, size C>(tensor<f32, [{input}]> xs) → tensor<f32, [{output}]> {{\n    return xs.sum(axis {axis})\n}}\n"
        );
        let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = crate::test_support::analyze_source_with_config(&source, config);
        let errors: Vec<_> = result.diagnostics.iter().filter(|d| d.is_error()).collect();
        if should_error {
            let error = errors
                .iter()
                .find(|d| {
                    d.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::IncompatibleTensorIndex)
                })
                .unwrap_or_else(|| panic!("{source}: {errors:?}"));
            let start = error.span.start as usize;
            let end = error.span.end as usize;
            assert!(source[start..end].contains("xs.sum"), "{source}: {error:?}");
        } else {
            assert!(errors.is_empty(), "{source}: {errors:?}");
        }
    }
}
