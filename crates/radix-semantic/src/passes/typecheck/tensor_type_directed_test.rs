//! Regression coverage for the tensor type-directed construction and reshape clean break.
//!
//! These tests lock the typecheck behaviour for `tensor.creata()`, `tensor.structa()`,
//! `tensor.formata()`, and receiver-based alternatives (`crea`, `forma`, `formata`).
//! They also verify that stale API shapes produce structured diagnostics.

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(source: &str) {
    let result = compile(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_id(source: &str, id: DiagnosticId) {
    crate::test_support::assert_rejects_with_id_la(source, id);
}

const IMPORT: &str = r#"importa ex "norma:tensor" sit tensor
"#;

#[test]
fn static_tensor_create_and_construct_accept_complete_type_args() {
    accepts(
        &(IMPORT.to_owned()
            + r"incipit {
  sit tf32[2, 2] grid ← tensor.creata<tf32[2, 2]>(0.0)
  sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  sit tf32[2, 3] data ← tensor.structa<tf32[2, 3]>(flat)
  nota grid.longitudo()
  nota data.longitudo()
}"),
    );
}

#[test]
fn tensor_concat_axis_accepts_matching_peers_under_bridge_import() {
    // Importing the norma:tensor bridge must not hide the ruled `tensor.concat`
    // namespace intrinsic behind a missing-export rejection (E0538).
    accepts(
        &(IMPORT.to_owned()
            + r"functio iungere(tf32[2, 3] a, tf32[4, 3] b) → tf32[6, 3] {
  redde tensor.concat(axis 0, [a, b])
}
incipit { }
"),
    );
}

#[test]
fn renamed_tensor_bridge_concat_typechecks() {
    accepts(
        r#"importa ex "norma:tensor" sit tensors
functio iungere(tf32[2, 3] a, tf32[4, 3] b) → tf32[6, 3] {
  redde tensors.concat(axis 0, [a, b])
}
incipit { }
"#,
    );
}

#[test]
fn tensor_concat_rejects_two_explicit_type_arguments() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"functio mala(tf32[2] a, tf32[2] b) → tf32[4] {
  redde tensor.concat<signatus, signatus>(axis 0, [a, b])
}
incipit { }
"),
        DiagnosticId::WrongNumberOfTypeArguments,
    );
}

#[test]
fn tensor_concat_rejects_mismatched_off_axis_extents() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"functio mala(tf32[2, 3] a, tf32[4, 5] b) → tf32[6, 3] {
  redde tensor.concat(axis 0, [a, b])
}
incipit { }
"),
        DiagnosticId::TypeMismatch,
    );
}

#[test]
fn rejects_old_tensor_create_with_runtime_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata(0.0, [2, 2])
}"),
        DiagnosticId::TensorCreataCompleteTypeArgRequired,
    );
}

#[test]
fn rejects_old_tensor_create_element_type_arg_with_runtime_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata<signatus>(0, [2, 2])
}"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
}

#[test]
fn rejects_element_only_tensor_create_type_arg() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata<f32>(0.0)
}"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
}

#[test]
fn rejects_tensor_construct_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  sit _ grid ← tensor.structa_forma(flat, [2, 3])
}"),
        DiagnosticId::TensorStructaShapeRemoved,
    );
}

#[test]
fn rejects_tensor_create_without_complete_type_arg() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata(0.0)
}"),
        DiagnosticId::TensorCreataCompleteTypeArgRequired,
    );
}

#[test]
fn rejects_tensor_create_element_type_mismatch_at_assignment() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r#"incipit {
  sit _ grid ← tensor.creata<tf32[2, 2]>("bad")
}"#),
        DiagnosticId::SemanticArgumentTypeMismatch,
    );
}

#[test]
fn tensor_type_directed_count_terms_normalize_and_refuse_unknowns() {
    use crate::index::IndexExpr;
    use crate::tensor_type_directed::{CountTerm, count_term};
    use radix_lexer::Symbol;
    let mut types = crate::TypeTable::new();
    let h = types.intern_index(IndexExpr::Param(Symbol(2)));
    let d = types.intern_index(IndexExpr::Param(Symbol(1)));
    let one = types.intern_index(IndexExpr::Literal(1));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![h, one, two, d, three, h]));
    assert_eq!(
        count_term(shape, &types),
        Some(CountTerm {
            coefficient: 6,
            factors: vec![Symbol(1), Symbol(2), Symbol(2)]
        })
    );
    let empty = types.intern_index(IndexExpr::Tuple(vec![]));
    assert_eq!(
        count_term(empty, &types),
        Some(CountTerm {
            coefficient: 1,
            factors: vec![]
        })
    );
    let huge = types.intern_index(IndexExpr::Literal(u64::MAX));
    let overflow = types.intern_index(IndexExpr::Tuple(vec![huge, two]));
    assert_eq!(count_term(overflow, &types), None);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let zero_shape = types.intern_index(IndexExpr::Tuple(vec![huge, two, zero, h]));
    assert_eq!(
        count_term(zero_shape, &types),
        Some(CountTerm {
            coefficient: 0,
            factors: vec![]
        })
    );
    let unknown = types.intern_index(IndexExpr::Unspecified);
    let invalid = types.intern_index(IndexExpr::Tuple(vec![zero, unknown]));
    assert_eq!(count_term(invalid, &types), None);
}

#[test]
fn tensor_type_directed_symbolic_formata_requires_matching_counts() {
    accepts(
        r"
functio reshape_one<magnitudo D>(tf32[D] data) → tensor<f32, [1, D]> {
    redde data.formata<tensor<f32, [1, D]>>()
}
",
    );
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[D] data) → tf32[E] {
    redde data.formata<tf32[E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tf32[4] {
    redde data.formata<tf32[4]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[0, D] data) → tf32[0, E] {
    redde data.formata<tf32[0, E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tensor<signatus, [1, D]> {
    redde data.formata<tensor<signatus, [1, D]>>()
}
",
        DiagnosticId::TensorFormataElementTypeMismatch,
    );
}

#[test]
fn tensor_type_directed_formata_hole_uses_expected_tensor() {
    accepts(
        r"
functio reshape<magnitudo D>(tf32[D] data) → tf32[1, D] {
    redde data.formata<_>()
}
",
    );
    accepts(
        r"
functio consume(tf32[1, 4] data) { nota data.longitudo() }
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[4] data ← flat ↦ tf32[4]
    sit tf32[1, 4] view ← data.formata<_>()
    consume(data.formata<_>())
}
",
    );
    accepts(
        r"
functio fill(varia tf32[4] out, tf32[2, 2] src) → vacuum {
    out.formata<_>() ⇇ src
}
",
    );
    rejects_with_id(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[4] data ← flat ↦ tf32[4]
    sit signatus wrong ← data.formata<_>()
}
",
        DiagnosticId::TensorFormataHoleRequiresExpectedType,
    );
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"
incipit {
    sit tf32[4] data ← tensor.creata<_>(0.0)
}
"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) {
    sit _ result ← data.formata<_>()
}
",
        DiagnosticId::TensorFormataHoleRequiresExpectedType,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tf32[2, D] {
    redde data.formata<_>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
}

#[test]
fn tensor_type_directed_symbolic_formata_proves_count_with_facts() {
    // A dominating `adfirma` product equality proves the split reshape.
    accepts(
        r"
functio reshape<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data) → tf32[QD] {
    adfirma H * DH ≡ QD
    redde data.formata<tf32[QD]>()
}
",
    );
    // The same proof on a `si` guard's taken edge.
    accepts(
        r"
functio reshape_guard<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data, bivalens flag) {
    si H * DH ≡ QD {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
    si H * DH ≢ QD {
        nota flag
    } secus {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
}
",
    );
    // A fact naming other parameters does not prove the needed equality.
    rejects_with_id(
        r"
functio bad<magnitudo H, magnitudo DH, magnitudo QD, magnitudo E>(tf32[H, DH] data) → tf32[E] {
    adfirma H * DH ≡ QD
    redde data.formata<tf32[E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    // A branch-local assertion is unwound with its frame; the join drops it.
    rejects_with_id(
        r"
functio bad<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data, bivalens flag) → tf32[QD] {
    si flag ergo {
        adfirma H * DH ≡ QD
    }
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    // Zero products stay refused even when an assertion is present.
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[0, D] data) → tf32[0, E] {
    adfirma D ≡ E
    redde data.formata<tf32[0, E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
}

#[test]
fn tensor_type_directed_symbolic_formata_admits_positive_literal_factors() {
    // Exact English-locale reproducer from prior work (`assert 2 * H ≡ QD` with `.view<tf32[QD]>()`).
    let en_pack =
        crate::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack");
    let mut en_config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    en_config.locale_pack = Some(en_pack);
    let en_result = crate::test_support::analyze_source_with_config(
        r"
fn f<size H, size QD>(tf32[2, H] x) → tf32[QD] {
    assert 2 * H ≡ QD
    return x.view<tf32[QD]>()
}
",
        en_config,
    );
    assert!(
        en_result.is_ok(),
        "English reproducer diagnostics: {:?}",
        en_result.diagnostics
    );

    // `literal * size`, `size * literal`, and symmetric orientations.
    accepts(
        r"
functio lit_left<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma 2 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
functio lit_right<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma H * 2 ≡ QD
    redde data.formata<tf32[QD]>()
}
functio symmetric_rhs<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma QD ≡ 2 * H
    redde data.formata<tf32[QD]>()
}
functio symmetric_reshape<magnitudo H, magnitudo QD>(tf32[QD] data) → tf32[2, H] {
    adfirma 2 * H ≡ QD
    redde data.formata<tf32[2, H]>()
}
",
    );

    // Multi-factor literal + size products on one or both sides, and `si` guards.
    accepts(
        r"
functio multi_lit<magnitudo H, magnitudo QD>(tf32[2, 3, H] data) → tf32[QD] {
    adfirma 2 * 3 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
functio multi_lit_folded<magnitudo H, magnitudo QD>(tf32[6, H] data) → tf32[QD] {
    adfirma 2 * H * 3 ≡ QD
    redde data.formata<tf32[QD]>()
}
functio identity_lit<magnitudo H>(tf32[2, 3, H] data) → tf32[6, H] {
    adfirma 2 * 3 * H ≡ 6 * H
    redde data.formata<tf32[6, H]>()
}
functio both_sides<magnitudo H, magnitudo DH, magnitudo QD>(tf32[2, H, DH] data) → tf32[2, QD] {
    adfirma 2 * H * DH ≡ 2 * QD
    redde data.formata<tf32[2, QD]>()
}
functio both_sides_cancelled<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data) → tf32[QD] {
    adfirma 2 * H * DH ≡ 2 * QD
    redde data.formata<tf32[QD]>()
}
functio distinct_coeffs<magnitudo H, magnitudo DH, magnitudo QD>(tf32[2, H, DH] data) → tf32[3, QD] {
    adfirma 2 * H * DH ≡ 3 * QD
    redde data.formata<tf32[3, QD]>()
}
functio shared_batch<magnitudo B, magnitudo H, magnitudo QD>(tf32[B, 2, H] data) → tf32[B, QD] {
    adfirma 2 * H ≡ QD
    redde data.formata<tf32[B, QD]>()
}
functio guarded_lit<magnitudo H, magnitudo QD>(tf32[2, H] data, bivalens flag) {
    si 2 * H ≡ QD {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
    si H * 2 ≢ QD {
        nota flag
    } secus {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
}
",
    );

    // Transitive facts (direct and coefficient-scaled) and symbolic-to-literal facts.
    accepts(
        r"
functio transitive<magnitudo H, magnitudo M, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma 2 * H ≡ M
    adfirma M ≡ QD
    redde data.formata<tf32[QD]>()
}
functio transitive_scaled<magnitudo H, magnitudo M, magnitudo QD>(tf32[6, H] data) → tf32[QD] {
    adfirma 2 * H ≡ M
    adfirma 3 * M ≡ QD
    redde data.formata<tf32[QD]>()
}
functio symbolic_to_literal<magnitudo D>(tf32[2, D] data) → tf32[8] {
    adfirma 2 * D ≡ 8
    redde data.formata<tf32[8]>()
}
",
    );

    // Module-level and local `const size` bindings fold into positive literal coefficients.
    accepts(
        r"
fixum magnitudo K = 2
functio module_const_size<magnitudo H, magnitudo QD>(tf32[K, H] data) → tf32[QD] {
    adfirma K * H ≡ QD
    redde data.formata<tf32[QD]>()
}
functio local_const_size<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    fixum magnitudo L = 2
    adfirma L * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
    );
}

#[test]
fn tensor_type_directed_symbolic_formata_refuses_invalid_literal_factors() {
    // Zero literal factor is refused.
    rejects_with_id(
        r"
functio bad_zero<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma 0 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad_zero_rhs<magnitudo D>(tf32[D] data) → tf32[0] {
    adfirma D ≡ 0
    redde data.formata<tf32[0]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
fixum magnitudo Z = 0
functio bad_zero_const<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma Z * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Negative literal factor is refused.
    rejects_with_id(
        r"
functio bad_neg<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma -2 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Mismatched literal coefficients are refused.
    rejects_with_id(
        r"
functio bad_coeff<magnitudo H, magnitudo QD>(tf32[3, H] data) → tf32[QD] {
    adfirma 2 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad_both_coeffs<magnitudo H, magnitudo DH, magnitudo QD>(tf32[2, H, DH] data) → tf32[2, QD] {
    adfirma 2 * H * DH ≡ 3 * QD
    redde data.formata<tf32[2, QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Overflowing literal coefficient product (`2^62 * 4 = 2^64 > u64::MAX`) is refused.
    rejects_with_id(
        r"
functio bad_overflow<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    adfirma 4611686018427387904 * 4 * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Runtime `let` binding is not a compile-time constant factor.
    rejects_with_id(
        r"
functio bad_runtime_binding<magnitudo H, magnitudo QD>(tf32[2, H] data) → tf32[QD] {
    sit signatus k ← 2
    adfirma k * H ≡ QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Symbolic factors may be zero, so cancelling a symbolic factor is refused.
    rejects_with_id(
        r"
functio bad_symbolic_cancel<magnitudo B, magnitudo H, magnitudo QD>(tf32[H] data) → tf32[QD] {
    adfirma B * H ≡ B * QD
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );

    // Pure-literal contradictory assertions do not pollute count facts.
    rejects_with_id(
        r"
functio bad_literal_contradiction<magnitudo H>(tf32[H] data) → tf32[3] {
    adfirma 2 ≡ 3
    adfirma H ≡ 2
    redde data.formata<tf32[3]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
}

#[test]
fn tensor_concat_canonicalizes_constant_axes_and_preserves_spans() {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_hir::{HirExpression, HirExpressionKind, HirLiteral};

    let source = concat!(
        "importa ex \"norma:tensor\" sit tensor\n",
        "fixum signatus AXIS_ONE = 1\n",
        "functio iuncta(tf32[2, 2] a, tf32[2, 2] b) → tf32[2, 4] {\n",
        "  sit signatus local_zero ← 0\n",
        "  sit tf32[4, 2] c0 ← tensor.concat(axis 0, [a, b])\n",
        "  sit tf32[4, 2] c1 ← tensor.concat(axis local_zero, [a, b])\n",
        "  sit tf32[4, 2] c2 ← tensor.concat(axis 1 - 1, [a, b])\n",
        "  sit tf32[2, 4] c3 ← tensor.concat(axis AXIS_ONE, [a, b])\n",
        "  sit tf32[2, 4] c4 ← tensor.concat(axis 2 - 1, [a, b])\n",
        "  nota c0.longitudo() + c1.longitudo() + c2.longitudo() + c3.longitudo()\n",
        "  redde c4\n",
        "}\n",
        "incipit { }\n",
    );
    let result = compile(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);

    struct ConcatAxes<'a> {
        source: &'a str,
        found: Vec<(u64, &'a str)>,
    }
    impl HirVisitor for ConcatAxes<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind
                && args.len() == 2
                && args[0].marker == Some(radix_hir::HirArgMarker::Axis)
            {
                let HirExpressionKind::Literal(HirLiteral::Int(axis)) = args[0].expr.kind else {
                    panic!("checked concat axis was not canonicalized to an signed literal");
                };
                let span = args[0].expr.span;
                self.found
                    .push((axis, &self.source[span.start as usize..span.end as usize]));
            }
            walk_expr(self, expr);
        }
    }

    let mut axes = ConcatAxes {
        source,
        found: Vec::new(),
    };
    walk_program(&mut axes, result.hir.as_ref().expect("typed HIR"));
    assert_eq!(
        axes.found,
        vec![
            (0, "0"),
            (0, "local_zero"),
            (0, "1 - 1"),
            (1, "AXIS_ONE"),
            (1, "2 - 1"),
        ]
    );
}

#[test]
fn tensor_concat_rejects_nonconstant_and_out_of_range_axes() {
    for (axis_expr, expected) in [
        ("k", DiagnosticId::IndexedAxisNotConstant),
        ("k + 0", DiagnosticId::IndexedAxisNotConstant),
        ("-1", DiagnosticId::AxisReductionOutOfRange),
        ("1 - 2", DiagnosticId::AxisReductionOutOfRange),
        ("2", DiagnosticId::TypeMismatch),
        ("1 + 1", DiagnosticId::TypeMismatch),
    ] {
        let source = format!(
            "{IMPORT}functio mala(tf32[2, 2] a, tf32[2, 2] b, signatus k) → tf32[4, 2] {{\n  redde tensor.concat(axis {axis_expr}, [a, b])\n}}\nincipit {{ }}\n"
        );
        rejects_with_id(&source, expected);
    }
}

#[test]
fn unsigned_authored_tensor_indices_remain_rejected() {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack");
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(pack);
    let fixture = crate::test_support::analyze_source_with_config(
        r#"fn read(tensor<f32, [2]> value, unsigned index) → f32 {
    return value[[index]]
}"#,
        config,
    );
    assert!(
        fixture.result.diagnostics.iter().any(
            |error| error.diagnostic_id == Some(DiagnosticId::TensorBracketSlotIntegerOrRange)
        ),
        "ordinary unsigned tensor index vectors must remain rejected: {:?}",
        fixture.result.diagnostics
    );
}
