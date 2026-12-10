//! Semantic laws for the closed `reducta via Op` family.

use crate::test_support::assert_accepts_la;

/// Analyze an English-locale kernel source for the `coalesce`-after-reduction rules.
fn analyze_en_kernel(source: &str) -> Vec<crate::SemanticError> {
    use crate::PassConfig;
    use crate::locale::{LocalePack, workspace_locale_pack_path};
    use crate::test_support::analyze_source_with_config;
    use radix_target::Target;

    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English locale pack"),
    );
    analyze_source_with_config(source, config)
        .result
        .diagnostics
}

/// Ruling 2026-11-12 items 5 and 6: `coalesce` after a reduction is the general operator,
/// so a sum (never empty) is refused as `coalesce` on any plain value is, not by a
/// reduction-specific name.
#[test]
fn coalesce_after_a_sum_is_refused_as_on_any_plain_value() {
    let diagnostics = analyze_en_kernel(
        r#"@ kernel
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [1]> out) → void {
    out[[0]] ← reduce via sum from src at [i, j] thread lane let v { return v } coalesce 0.0
}
main {}
"#,
    );
    assert!(
        diagnostics.iter().any(|error| matches!(
            error.kind,
            crate::SemanticErrorKind::TypeMismatch
        ) && error.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ExpressionTypeMismatch)),
        "coalesce on a plain sum is a type mismatch: {diagnostics:?}"
    );
}

/// A max over a generic shape may be empty, so its result is optional and the general
/// `coalesce` gives a plain value.
#[test]
fn coalesce_after_a_generic_max_gives_a_plain_value() {
    let diagnostics = analyze_en_kernel(
        r#"@ kernel
@ public
fn mx<size H, size W>(tensor<f32, [H, W]> src, mut tensor<f32, [1]> out) → void {
    out[[0]] ← reduce via max from src at [i, j] thread lane let v { return v } coalesce 0.0
}
main {}
"#,
    );
    assert!(
        diagnostics.iter().all(|error| !error.is_error()),
        "a generic max with coalesce is accepted: {diagnostics:?}"
    );
}

#[test]
fn thread_admits_partial_literal_and_generic_extents() {
    assert_accepts_la(
        r"
@ nucleum
functio partial(tensor<f32, [33]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum lane sit s { redde s }
}
@ nucleum
functio generic<magnitudo N>(tensor<f32, [N]> xs) → f32 {
    redde reducta via summa ex xs apud [i] filum lane sit s { redde s }
}
",
    );
}

// Need: `pro [i, j]` is a bracketed coordinate list; the result is a
// rank-N tensor whose rank equals the key count and `pro k` is `pro [k]`.

// Need: `t.summa(axis n)` / `t.media(axis n)` on a rank-2 tensor
// expand to the grouped reduction and drop the named axis from the shape.

#[test]
fn grouped_arg_extrema_return_optional_bucket_coordinates() {
    use crate::test_support::{assert_accepts_la, assert_rejects_with_id_la};

    assert_accepts_la(
        r#"
functio grouped(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus ∪ nihil, [2]> {
    redde reducta via argmaxima ex xs apud [i] pro [keys[i]]
}
functio filled(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus, [2]> {
    redde reducta via argminima ex xs apud [i] pro [keys[i]] vel singula -1
}
functio grouped_rank_three(tensor<numerus, [2, 2, 3]> xs) → tensor<numerus ∪ nihil, [2, 2]> {
    redde reducta via argmaxima ex xs apud [i, j, k] pro [i, j]
}
"#,
    );
    assert_rejects_with_id_la(
        r"@ nucleum
functio grouped(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus ∪ nihil, [2]> {
    redde reducta via argmaxima ex xs apud [i] pro [keys[i]]
}",
        radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
    );
    assert_rejects_with_id_la(
        r"@ nucleum
functio grouped_helper(tensor<numerus, [3]> xs, tensor<numerus, [3]> keys) → tensor<numerus ∪ nihil, [2]> {
    redde reducta via argmaxima ex xs apud [i] pro [keys[i]]
}",
        radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
    );
    assert_rejects_with_id_la(
        r"functio grouped(matrix<numerus, [2, 3]> xs, tensor<numerus, [6]> keys) → tensor<iuncta<numerus, numerus> ∪ nihil, [2]> {
    redde reducta via argmaxima ex xs apud [i, j] pro [keys[i]]
}",
        radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
    );
    assert_rejects_with_id_la(
        r"functio grouped(tensor<numerus, [2, 2, 3]> xs) → tensor<numerus ∪ nihil, [2]> {
    redde reducta via argmaxima ex xs apud [i, j, k] pro [i]
}",
        radix_diagnostics::DiagnosticId::ReductionGroupOpUnsupported,
    );
}

#[test]
fn runtime_extent_axis_sum_and_mean_are_admitted() {
    use crate::test_support::assert_accepts_la;

    assert_accepts_la(
        r#"
functio sum0(tensor<f32, [_, _]> t) → vacuum { nota t.summa(axis 0) }
functio sum1(tensor<f32, [_, _]> t) → vacuum { nota t.summa(axis 1) }
functio mean1(tensor<f32, [_, _]> t) → vacuum { nota t.mean(axis 1) }
"#,
    );
}

#[test]
fn product_reduction_terms_are_wide() {
    use crate::test_support::analyze_ok_la;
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

    let result = analyze_ok_la(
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
        Type::Primitive(Primitive::Int),
        "a signed product total sits at the 64-bit cap"
    );
    assert_eq!(
        ty(collector.0[1]),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
        "an unsigned product total sits at the 64-bit cap"
    );
}

#[test]
fn bodyless_range_reductions_fold_numeric_values_and_count_members() {
    assert_accepts_la(
        r"
incipit {
    nota reducta via summa ex 0 … 4
    nota reducta via summa ex 0 ‥ 0
    nota reducta via factum ex 1 … 4
    nota reducta via maxima ex 0 … 4
    nota reducta via minima ex 0 … 4
    nota reducta via maxima ex 0 ‥ 0
    nota reducta via numeratio ante -2
    nota reducta via numeratio usque 0
}
",
    );
}

#[test]
fn explicit_range_extrema_follow_ascending_walks_and_empty_bounds() {
    use crate::test_support::assert_rejects_with_id_la;

    for op in ["maxima", "minima"] {
        // Equal exclusive, and inverted tails of either convention, visit nothing.
        for range in ["3 ‥ 3", "3 ‥ 0", "3 … 0"] {
            assert_rejects_with_id_la(
                &format!("incipit {{ sit numerus x ← reducta via {op} ex {range} }}"),
                radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
            );
        }
        // An inverted head with a nonoptional sink is still accepted once coalesced.
        assert_accepts_la("incipit { sit numerus x ← reducta via maxima ex 3 ‥ 0 ⁇ 0 }");
        for range in ["3 … 3", "0 ‥ 3"] {
            assert_accepts_la(&format!(
                "incipit {{ sit numerus x ← reducta via {op} ex {range} }}"
            ));
        }
    }
}

#[test]
fn nested_sum_and_product_reductions_in_terms_remain_refused() {
    use crate::test_support::assert_rejects_with_id_la;

    for outer in ["summa", "factum"] {
        for inner in [
            "reducta via summa ante k",
            "reducta via factum ante k",
            "reducta via summa ante k sit j { redde j }",
            "reducta via factum ante k sit j { redde j }",
        ] {
            let program =
                format!("incipit {{ nota reducta via {outer} usque 1 sit k {{ redde {inner} }} }}");
            assert_rejects_with_id_la(
                &program,
                radix_diagnostics::DiagnosticId::ReductionBodyEffect,
            );
        }
    }
}

/// Every reduction operator nested in a term body is refused, not only `sum`/`product`:
/// the ruling of 2026-11-29 keeps them outside the term-body subset.
#[test]
fn non_sum_product_nested_reductions_remain_refused_in_term_bodies() {
    use crate::test_support::assert_rejects_with_id_la;

    for inner in [
        "reducta via maxima ante k",
        "reducta via minima ante k",
        "reducta via numeratio ante k",
        "reducta via prima ante k sit j { redde j ≻ 0 }",
        "reducta via omnia ante k sit j { redde j ≻ 0 }",
        "reducta via quilibet ante k sit j { redde j ≻ 0 }",
    ] {
        let program =
            format!("incipit {{ nota reducta via summa usque 1 sit k {{ redde {inner} }} }}");
        assert_rejects_with_id_la(
            &program,
            radix_diagnostics::DiagnosticId::ReductionBodyEffect,
        );
    }
}

#[test]
fn range_reduction_bodyless_boolean_operators_require_bodies() {
    use crate::test_support::assert_rejects_with_id_la;

    for op in ["omnia", "quilibet"] {
        for source in [
            "ante 4",
            "ante -2",
            "usque 0",
            "usque -1",
            "ex 0 ‥ 4",
            "ex 3 … 0",
        ] {
            let program = format!("incipit {{ nota reducta via {op} {source} }}");
            assert_rejects_with_id_la(
                &program,
                radix_diagnostics::DiagnosticId::ReductionRangeSourceRequiresBody,
            );
        }
    }
}

#[test]
fn range_reduction_first_selects_integer_members_and_requires_boolean_predicates() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};

    let _ = analyze_ok_la(
        "incipit { sit numerus ∪ nihil a ← reducta via prima ante -2 sit i { redde i ≻ 1 }\n sit numerus ∪ nihil b ← reducta via prima usque 0 sit i { redde i ≻ 1 }\n sit numerus ∪ nihil c ← reducta via prima usque 4 sit i { redde i ≻ 1 }\n sit numerus ∪ nihil d ← reducta via prima ex 3 … 0 sit i { redde i ≻ 1 }\n sit numerus ∪ nihil e ← reducta via prima ex 3 ‥ 0 sit i { redde i ≺ 2 } }",
    );
    assert_rejects_with_id_la(
        "incipit { nota reducta via prima usque 4 sit i { redde i } }",
        radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool,
    );
    assert_rejects_with_id_la(
        "incipit { nota reducta via prima ex 3 ‥ 0 sit i si i { redde i ≻ 0 } }",
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
    assert_rejects_with_id_la(
        "incipit { sit numerus x ← reducta via prima ante 1 sit i { redde i ≻ 0 } }",
        radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
    );
}

/// A `first` over an implied unsigned range keeps the member width in its optional
/// result type, and a nonboolean predicate over an explicit range stays refused.
#[test]
fn range_reduction_first_preserves_unsigned_member_type() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_id_la};
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind, HirReductionOp};
    use radix_types::{NumericWidth, Primitive, Type};

    struct FirstTypes(Vec<crate::TypeId>);
    impl HirVisitor for FirstTypes {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Reduction {
                    op: HirReductionOp::First,
                    ..
                }
            ) && let Some(ty) = expr.ty
            {
                self.0.push(ty);
            }
            walk_expr(self, expr);
        }
    }

    let result = analyze_ok_la(
        "incipit { sit u64 n ← 4\n sit u64 ∪ nihil x ← reducta via prima ante n sit i { redde i ≻ 1 } }",
    );
    let mut found = FirstTypes(Vec::new());
    found.visit_program(result.hir.as_ref().expect("hir"));
    assert_eq!(found.0.len(), 1);
    let Type::Option(inner) = result.types.get(found.0[0]) else {
        panic!("first must return an optional member");
    };
    assert_eq!(
        result.types.get(*inner),
        &Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
    );
    assert_rejects_with_id_la(
        "incipit { nota reducta via prima ex 3 … 0 sit i { redde i } }",
        radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool,
    );
}

#[test]
fn range_reduction_first_accepts_bodyless_ranges() {
    use crate::test_support::analyze_ok_la;

    for source in [
        "ante 4",
        "ante -2",
        "usque 0",
        "usque -1",
        "ex 0 ‥ 4",
        "ex 3 … 0",
    ] {
        let program = format!("incipit {{ sit numerus ∪ nihil x ← reducta via prima {source} }}");
        let _ = analyze_ok_la(&program);
    }
}

#[test]
fn range_reduction_bodyless_count_respects_range_origin() {
    use crate::test_support::assert_rejects_with_id_la;

    for source in [
        "ex 0 ‥ 4",
        "ex 0 … 4",
        "ex 3 ‥ 0",
        "ex 1 … 10 per 2",
        "ex 0 ‥ 0",
    ] {
        let program = format!("incipit {{ nota reducta via numeratio {source} }}");
        assert_rejects_with_id_la(
            &program,
            radix_diagnostics::DiagnosticId::ReductionRangeSourceRequiresBody,
        );
    }
    for source in ["ante 4", "ante -2", "usque 0", "usque -1", "ante 4 per 2"] {
        let program = format!("incipit {{ sit numerus x ← reducta via numeratio {source} }}");
        assert_accepts_la(&program);
    }
}

#[test]
fn range_reduction_predicate_operators_require_boolean_terms() {
    use crate::test_support::assert_rejects_with_id_la;

    for op in ["numeratio", "omnia", "quilibet"] {
        for source in ["ante 4", "ex 0 ‥ 4"] {
            let program =
                format!("incipit {{ nota reducta via {op} {source} sit k {{ redde k }} }}");
            assert_rejects_with_id_la(
                &program,
                radix_diagnostics::DiagnosticId::ReductionTermTypeNotBool,
            );
        }
    }
}

#[test]
fn range_reduction_arg_extrema_remain_positional_refusals() {
    use crate::test_support::assert_rejects_with_id_la;

    for op in ["argmaxima", "argminima"] {
        for source in ["ex 0 ‥ 4", "ante -2"] {
            for body in ["", " sit k { redde k }"] {
                let program = format!("incipit {{ nota reducta via {op} {source}{body} }}");
                assert_rejects_with_id_la(
                    &program,
                    radix_diagnostics::DiagnosticId::ReductionRangeSourcePositional,
                );
            }
        }
    }
}

#[test]
fn filtered_extrema_are_optional_and_non_bool_guards_are_rejected() {
    use crate::test_support::assert_rejects_with_id_la;

    assert_accepts_la(
        r"
incipit {
    sit lista<numerus> xs ← [1, -2, 3]
    sit tensor<numerus, [3]> t ← xs ↦ tensor<numerus, [3]>
    sit numerus s ← reducta via summa ex t sit x si x ≻ 0 { redde 2 * x }
    sit numerus ∪ nihil m1 ← reducta via maxima ex t sit x si x ≻ 0 { redde x }
    sit numerus ∪ nihil m2 ← reducta via minima ex 1 … 5 sit k si k ≻ 2 { redde k }
    nota s
    nota m1 vel 0
    nota m2 vel 0
}
",
    );
    // Non-optional destination for filtered extremum is refused.
    assert_rejects_with_id_la(
        r"
incipit {
    sit tensor<numerus, [3]> t ← [1, 2, 3] ↦ tensor<numerus, [3]>
    sit numerus m ← reducta via maxima ex t sit x si x ≻ 0 { redde x }
}
",
        radix_diagnostics::DiagnosticId::ReductionNullableResultRequiresCoalesce,
    );
    // Non-boolean filter guard is refused on both `itera` and `reducta`.
    assert_rejects_with_id_la(
        "incipit { itera ex [1, 2] sit x si x { scribe x } }",
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
    assert_rejects_with_id_la(
        "incipit { sit tensor<numerus, [2]> t ← [1, 2] ↦ tensor<numerus, [2]>\n nota reducta via summa ex t sit x si x { redde x } }",
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn lockstep_tensor_shape_and_binding_checks() {
    use crate::test_support::analyze_source_la;
    let ok = analyze_source_la(
        "functio total(tensor<numerus, [4]> a, tensor<fractus, [4]> b) → fractus { redde reducta via summa ex a cum b sit x cum y { redde y } }",
    );
    assert!(ok.success(), "{:?}", ok.diagnostics);
    for (signature, reason) in [
        (
            "tensor<numerus, [4]> a, tensor<numerus, [5]> b",
            "extent_mismatch",
        ),
        (
            "tensor<numerus, [4]> a, tensor<numerus, [2, 2]> b",
            "rank_mismatch",
        ),
        (
            "numerus n, tensor<numerus, [4]> a, tensor<numerus, [n]> b",
            "unproven_extent",
        ),
    ] {
        let source = format!(
            "functio total({signature}) → numerus {{ redde reducta via summa ex a cum b sit x cum y {{ redde x }} }}"
        );
        let result = analyze_source_la(&source);
        let error = result
            .diagnostics
            .iter()
            .find(|e| {
                e.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven)
            })
            .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
        assert_eq!(
            crate::catalog_semantic::semantic_spec(error.kind).code,
            "SEM010"
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == reason),
            "{error:?}"
        );
    }
    let result = analyze_source_la(
        "functio total(tensor<numerus, [2, 2]> a, tensor<numerus, [2, 2]> b) → numerus { redde reducta via summa ex a cum b apud [i] sit x cum y { redde x } }",
    );
    assert!(
        result.diagnostics.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch)
            && crate::catalog_semantic::semantic_spec(e.kind).code == "SEM010"),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn lockstep_matrix_and_tensor_shapes() {
    use crate::test_support::analyze_source_la;
    let ok = analyze_source_la(
        "functio total(matrix<numerus, [2, 3]> a, tensor<numerus, [2, 3]> b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x + y } }",
    );
    assert!(ok.success(), "{:?}", ok.diagnostics);
    let result = analyze_source_la(
        "functio total(matrix<numerus, [2, 3]> a, tensor<numerus, [2, 4]> b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x + y } }",
    );
    let error = result
        .diagnostics
        .iter()
        .find(|e| {
            e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven)
        })
        .expect("shape diagnostic");
    assert_eq!(
        crate::catalog_semantic::semantic_spec(error.kind).code,
        "SEM010"
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "reason" && arg.value == "extent_mismatch")
    );
}

#[test]
fn lockstep_tensor_walk_coordinates_cover_rank() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct Walk(Vec<usize>);
    impl HirVisitor for Walk {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Reduction {
                lockstep,
                walk_coordinates,
                ..
            } = &expr.kind
                && !lockstep.is_empty()
            {
                self.0.push(walk_coordinates.len());
            }
            walk_expr(self, expr);
        }
    }
    let result = crate::test_support::analyze_source_la(
        "functio total(tensor<numerus, [2, 2]> a, tensor<numerus, [2, 2]> b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x + y } }",
    );
    assert!(result.success(), "{:?}", result.diagnostics);
    let mut walk = Walk(Vec::new());
    walk.visit_program(result.hir.as_ref().unwrap());
    assert_eq!(walk.0, [2]);
}

#[test]
fn lockstep_parenthesized_ranges_check_before_qualification() {
    let result = crate::test_support::analyze_source_la(
        "functio total() → numerus { redde reducta via summa ex (0 ‥ 4) cum (0 ‥ 4) sit x cum y { redde x + y } }",
    );
    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn lockstep_tensor_checks_each_extra_source_before_binding() {
    let source = "functio total(tensor<numerus, [4]> a, tensor<numerus, [5]> b, tensor<numerus, [6]> c) → numerus { redde reducta via summa ex a cum b cum c sit x cum y cum z { redde x + y + z } }";
    let result = crate::test_support::analyze_source_la(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|e| {
            e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven)
        })
        .collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    for error in errors {
        assert_eq!(
            crate::catalog_semantic::semantic_spec(error.kind).code,
            "SEM010"
        );
        assert!(
            error
                .args
                .iter()
                .any(|a| a.name == "reason" && a.value == "extent_mismatch")
        );
        assert!(matches!(
            &source[error.span.start as usize..error.span.end as usize],
            "b" | "c"
        ));
    }
    let result = crate::test_support::analyze_source_la(
        "functio total(tensor<numerus, [4]> a, numerus b) → numerus { redde reducta via summa ex a cum b sit x cum y { redde x } }",
    );
    assert!(
        result.diagnostics.iter().any(|e| e.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ReductionRequiresShapedIterable)
            && crate::catalog_semantic::semantic_spec(e.kind).code == "SEM010"),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn lockstep_tensor_compares_each_source_to_first() {
    let source = "functio total(tensor<numerus, [4]> a, tensor<numerus, [5]> b, tensor<numerus, [5]> c) → numerus { redde reducta via summa ex a cum b cum c sit x cum y cum z { redde x } }";
    let result = crate::test_support::analyze_source_la(source);
    let errors: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|e| {
            e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::ReductionLockstepShapeUnproven)
        })
        .collect();
    assert_eq!(errors.len(), 2, "{:?}", result.diagnostics);
    for (error, expected_source) in errors.iter().zip(["b", "c"]) {
        assert_eq!(
            crate::catalog_semantic::semantic_spec(error.kind).code,
            "SEM010"
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "reason" && arg.value == "extent_mismatch")
        );
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            expected_source
        );
    }
}

#[test]
fn lockstep_tensor_shared_coordinate_is_in_scope() {
    let result = crate::test_support::analyze_source_la(
        "functio total(tensor<numerus, [4]> a, tensor<numerus, [4]> b) → numerus { redde reducta via summa ex a cum b apud [i] sit x cum y { redde x + y + i } }",
    );
    assert!(result.success(), "{:?}", result.diagnostics);
}

#[test]
fn carried_lockstep_length_checks() {
    for (source, expected) in [
        (
            r#"fn fold() → int {
    return reduce from [1, 2] with [10, 20, 30] carry 0 as acc let x with y {
        return acc + x * y
    }
}"#,
            Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthMismatch),
        ),
        (
            r#"fn fold(int n, int m) → int {
    return reduce range 0 ‥ n with 0 ‥ m carry 0 as acc let x with y {
        return acc + x + y
    }
}"#,
            None,
        ),
        (
            r#"fn fold(int n, int m) → int {
    return reduce exclusive 3, range 0 ‥ n with 0 ‥ m carry 0 as acc let i, x with y {
        return acc + i + x + y
    }
}"#,
            None,
        ),
    ] {
        let diagnostics = analyze_en_kernel(source);
        if let Some(id) = expected {
            assert!(
                diagnostics
                    .iter()
                    .any(|error| error.diagnostic_id == Some(id)),
                "expected {id:?}: {diagnostics:?}"
            );
        } else {
            assert!(
                diagnostics.iter().all(|error| !error.is_error()),
                "{diagnostics:?}"
            );
            let mut config = crate::PassConfig::for_target(radix_target::Target::HirC);
            config.locale_pack = Some(
                crate::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
                    .unwrap(),
            );
            let unguarded = crate::test_support::analyze_source_with_config(source, config);
            assert!(
                unguarded.diagnostics.iter().any(|error| error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepLengthUnproven)),
                "{:?}",
                unguarded.diagnostics
            );
        }
    }
}

#[test]
fn optional_range_extremum_stores_selected_wide_value() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
    );
    let source =
        "fn least(int n) → int ∪ none { return reduce via min from n ‥ 3 let k { return 10 - k } }";
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn optional_range_extremum_store_accepts_rust_return() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap(),
    );
    let source =
        "fn least(int n) → int ∪ none { return reduce via min from n ‥ 3 let k { return 10 - k } }";
    let result = crate::test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn reduction_term_nested_loop_still_forbids_break() {
    use crate::test_support::assert_rejects_with_id_la;
    assert_rejects_with_id_la(
        "incipit { nota reducta via summa usque 1 sit k { itera ∞ dum verum { rumpe } redde k } }",
        radix_diagnostics::DiagnosticId::ReductionBodyForbidsBreak,
    );
}

#[test]
fn reduction_loop_writes_distinguish_local_and_captured_roots() {
    use crate::test_support::{assert_accepts_la, assert_rejects_with_id_la};
    assert_accepts_la(
        "functio f() → numerus { redde reducta via summa usque 1 sit k { itera ∞ dum falsum { varia numerus x ← 0\n x ← 1 }\n redde k } }",
    );
    assert_rejects_with_id_la(
        "functio f() → numerus { varia numerus x ← 0\n redde reducta via summa usque 1 sit k { itera ∞ dum falsum { x ← 1 }\n redde k } }",
        radix_diagnostics::DiagnosticId::ReductionBodyEffect,
    );
}

#[test]
fn refused_axis_expansions_do_not_publish_sugar() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio repeated(tensor<f32, [2, 3, 4]> t) → tensor<f32, [2, 4]> {
    redde t.summa(axis 1, axis 1)
}
functio outside(tensor<f32, [2, 3, 4]> t) → tensor<f32, [2, 4]> {
    redde t.summa(axis 3)
}
functio valid(tensor<f32, [2, 3, 4]> t) → tensor<f32, [2, 4]> {
    redde t.summa(axis 1)
}
"#,
    );
    for id in [
        radix_diagnostics::DiagnosticId::AxisReductionRepeated,
        radix_diagnostics::DiagnosticId::AxisReductionOutOfRange,
    ] {
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(id)),
            "{id:?}: {:?}",
            result.diagnostics
        );
    }
    let sugar = &result.presentation.loops.axis_sugar;
    assert_eq!(
        sugar.len(),
        1,
        "only the valid expansion publishes a witness: {sugar:?}"
    );
    assert_eq!(sugar[0].axis, 1);
}

#[test]
fn reduction_loop_return_contributes_to_outer_return_count() {
    use crate::test_support::assert_rejects_with_id_la;
    assert_rejects_with_id_la(
        "functio f() → numerus { redde reducta via summa usque 1 sit k { itera ∞ dum falsum { redde k }\n redde k } }",
        radix_diagnostics::DiagnosticId::ReductionBodyRequiresSingleReturn,
    );
}

#[test]
fn carried_body_plain_lockstep_range_keeps_guarded_admission() {
    let result = crate::test_support::analyze_source_la(
        r#"functio plica(numerus m, numerus n) → numerus {
    redde reducta ante 3 fer 0 ut acc sit i {
        itera ab 0‥m cum 0‥n sit a cum b { }
        redde acc + i
    }
}"#,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}
