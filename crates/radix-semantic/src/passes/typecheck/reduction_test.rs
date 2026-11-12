//! Semantic laws for the closed `reducta via Op` family.

use crate::test_support::assert_accepts;

#[test]
fn identity_coalesce_diagnostic_is_emitted_for_reproduction() {
    use crate::PassConfig;
    use crate::locale::{LocalePack, workspace_locale_pack_path};
    use crate::test_support::analyze_source_with_config;
    use radix_target::Target;

    let source = r#"@ kernel
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [1]> out) → void {
    out[[0]] ← reduce via sum from src at [i, j] thread lane let v { return v } coalesce 0.0
}
main {}
"#;
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English locale pack"),
    );
    let fixture = analyze_source_with_config(source, config);
    let error = fixture
        .result
        .diagnostics
        .iter()
        .find(|error| error.issue() == Some("reducta_identity_not_applicable"))
        .expect("identity-bearing reduction rejects coalesce");
    assert_eq!(error.issue(), Some("reducta_identity_not_applicable"));
}

#[test]
fn thread_admits_partial_literal_and_generic_extents() {
    assert_accepts(
        r"
@ nucleum
functio partial(tensor<f32, [33]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum f sit s { redde s }
}
@ nucleum
functio generic<magnitudo N>(tensor<f32, [N]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum f sit s { redde s }
}
",
    );
}

// Need: `pro [i, j]` is a bracketed coordinate list; the result is a
// rank-N tensor whose rank equals the key count and `pro k` is `pro [k]`.

// Need: `t.summa(axis n)` / `t.media(axis n)` on a rank-2 tensor
// expand to the grouped reduction and drop the named axis from the shape.

#[test]
fn runtime_extent_axis_sum_is_admitted_but_mean_keeps_its_extent_refusal() {
    use crate::test_support::{assert_accepts, assert_rejects_with_issue};

    assert_accepts(
        r"
functio sum0(tensor<f32, [_, _]> t) → vacuum { nota t.summa(axis 0) }
functio sum1(tensor<f32, [_, _]> t) → vacuum { nota t.summa(axis 1) }
",
    );
    // Mean still needs a literal removed-axis extent. Max/min are deliberately not changed here:
    // empty dynamic-axis behavior needs a separate ruling before those operators can be relaxed.
    assert_rejects_with_issue(
        r"
functio mean1(tensor<f32, [_, _]> t) → vacuum { nota t.media(axis 1) }
",
        "axis_reduction_extent_unknown",
    );
}

#[test]
fn product_reduction_terms_are_wide() {
    use crate::test_support::analyze_ok;
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind, HirReductionOp};
    use radix_types::{NumericWidth, Primitive, Type};

    struct ProductTypes(Vec<crate::TypeId>);

    impl HirVisitor for ProductTypes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Reduction {
                    op: HirReductionOp::Product,
                    ..
                }
            ) && let Some(ty) = expr.ty
            {
                self.0.push(ty);
            }
            walk_expr(self, expr);
        }
    }

    let result = analyze_ok(
        r"
incipit {
    sit lista<i8> p ← [100, 2, 0]
    sit ti8[3] pt ← p ↦ ti8[3]
    nota reducta via factum ex pt
    sit lista<u8> q ← [100, 2, 0]
    sit tu8[3] qt ← q ↦ tu8[3]
    nota reducta via factum ex qt
}
",
    );
    let mut collector = ProductTypes(Vec::new());
    collector.visit_program(result.hir.as_ref().expect("hir"));
    assert_eq!(collector.0.len(), 2, "both product reductions are typed");
    let ty = |id: crate::TypeId| result.types.get(id).clone();
    assert_eq!(
        ty(collector.0[0]),
        Type::Primitive(Primitive::Numerus),
        "a signed product total sits at the 64-bit cap"
    );
    assert_eq!(
        ty(collector.0[1]),
        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64),
        "an unsigned product total sits at the 64-bit cap"
    );
}
