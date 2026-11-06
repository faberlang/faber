//! Semantic laws for the closed `reducta via Op` family.

use crate::test_support::{assert_accepts, assert_rejects_with_issue};

#[test]
fn empty_dynamic_extrema_are_nullable_or_take_an_identity() {
    assert_accepts(
        r"
functio maximum<magnitudo N>(tensor<f32, [N]> xs) → f32 ∪ nihil {
    redde reducta via maxima ex xs apud [i]
}
functio minimum<magnitudo N>(tensor<f32, [N]> xs, f32 identity) → f32 {
    redde reducta via minima ex xs vel identity
}
",
    );
    assert_rejects_with_issue(
        r"
functio maximum<magnitudo N>(tensor<f32, [N]> xs) → f32 {
    redde reducta via maxima ex xs
}
",
        "reducta_nullable_result_requires_coalesce",
    );
}

#[test]
fn thread_placement_is_checked() {
    assert_accepts(
        r"
@ nucleum
functio k(tensor<f32, [32]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum f sit s { redde s }
}
",
    );
    assert_rejects_with_issue(
        r"
functio k(tensor<f32, [32]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum f sit s { redde s }
}
",
        "reducta_filum_requires_nucleum_kernel",
    );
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

#[test]
fn reduction_terms_enforce_numeric_and_boolean_families() {
    assert_rejects_with_issue(
        r"
functio sum(tensor<textus, [4]> xs) → textus {
    redde reducta via summa ex xs
}
",
        "reducta_term_type_non_scalar",
    );
    assert_rejects_with_issue(
        r"
functio all(tensor<numerus, [4]> xs) → bivalens {
    redde reducta via omnia ex xs
}
",
        "reducta_term_type_not_bool",
    );
}

#[test]
fn body_requires_one_value_return_and_rejects_captured_mutation() {
    assert_rejects_with_issue(
        r"
functio sum(tensor<numerus, [4]> xs) → numerus {
    redde reducta via summa ex xs sit x { x }
}
",
        "reducta_body_requires_single_redde",
    );
    assert_rejects_with_issue(
        r"
functio sum(tensor<numerus, [4]> xs) → numerus {
    varia numerus captured ← 0
    redde reducta via summa ex xs sit x { captured ← captured + 1 redde x }
}
",
        "reducta_body_effect",
    );
}

#[test]
fn grouped_reductions_require_integer_keys_and_supported_operators() {
    assert_rejects_with_issue(
        r"
functio no_coordinates(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via summa ex xs pro [keys[0]]
}
",
        "reducta_group_requires_apud",
    );
    assert_rejects_with_issue(
        r"
functio non_integer_key(tensor<numerus, [3]> xs, tensor<fractus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via summa ex xs apud [i] pro [keys[i]]
}
",
        "reducta_group_key_not_integer",
    );
    assert_rejects_with_issue(
        r"
functio grouped_argmax(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via argmaxima ex xs apud [i] pro [keys[i]]
}
",
        "reducta_group_op_unsupported",
    );
    assert_rejects_with_issue(
        r"
functio grouped_max(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via maxima ex xs apud [i] pro [keys[i]]
}
",
        "reducta_group_op_unsupported",
    );
}

// Need: `pro [i, j]` is a bracketed coordinate list; the result is a
// rank-N tensor whose rank equals the key count and `pro k` is `pro [k]`.

#[test]
fn grouped_reduction_key_count_must_match_the_result_rank() {
    assert_rejects_with_issue(
        r"
functio too_few(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2, 4]> {
    redde reducta via summa ex xs apud [i] pro [keys[i]]
}
",
        "reducta_group_rank_mismatch",
    );
    assert_rejects_with_issue(
        r"
functio too_many(tensor<numerus, [3]> xs, tensor<numerus, [3]> rows, tensor<numerus, [3]> cols) → tensor<numerus, [2]> {
    redde reducta via summa ex xs apud [i] pro [rows[i], cols[i]]
}
",
        "reducta_group_rank_mismatch",
    );
}

#[test]
fn a_one_element_key_list_gives_the_rank_one_result() {
    assert_accepts(
        r"
functio listed(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via summa ex xs apud [i] pro [keys[i]]
}
",
    );
    assert_rejects_with_issue(
        r"
functio listed(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2, 4]> {
    redde reducta via summa ex xs apud [i] pro [keys[i]]
}
",
        "reducta_group_rank_mismatch",
    );
}

// Need: `t.summa(axis n)` / `t.media(axis n)` on a rank-2 tensor
// expand to the grouped reduction and drop the named axis from the shape.

#[test]
fn axis_reduction_rank_three_out_of_range_axis_is_named() {
    assert_accepts(
        r"
functio last(tensor<f32, [2, 3, 4]> g) → tensor<f32, [2, 3]> { redde g.summa(axis 2) }
",
    );
    assert_rejects_with_issue(
        r"
functio bad(tensor<f32, [2, 3, 4]> g) → tensor<f32, [2, 3]> { redde g.summa(axis 3) }
",
        "axis_reduction_out_of_range",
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
