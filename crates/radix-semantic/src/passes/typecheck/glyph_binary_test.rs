#![cfg(feature = "private-tests")]
//! TENSOR-GLYPHS-1B rank-rule coverage for the glyph product operators
//! (`⋅` `×` `⊗` `⊙`). The glyphs typecheck on the built-in static-shape
//! families (vector / matrix / tensor); every mismatch fails closed with a
//! structured `issue` + `op` pair and never silently passes as scalar
//! arithmetic.

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn rejects_with_id(source: &str, expected: DiagnosticId, op: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted"
    );
    let diagnostics = result.diagnostics.clone();
    let op_arg = DiagnosticArg::new("op", op);
    assert!(
        diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(expected) && d.args.contains(&op_arg)),
        "expected a diagnostic {expected:?} with op `{op}`, got: {diagnostics:?}"
    );
}

// --- `⋅` inner product (dot / matvec / matmul by rank) ---

// --- S0-G7: size-parametric glyph matmul (symbolic shape contract) ---

#[test]
fn glyph_dot_generic_matrix_matmul_returns_parametric_matrix() {
    accepts(
        r"functio multiply<magnitudo R, magnitudo K, magnitudo C>(matrix<f32, [R, K]> a, matrix<f32, [K, C]> b) → matrix<f32, [R, C]> {
    redde a ⋅ b
}",
    );
}

#[test]
fn glyph_dot_generic_matrix_matmul_inner_dim_mismatch_rejects() {
    rejects_with_id(
        r"functio multiply<magnitudo R, magnitudo K, magnitudo C>(matrix<f32, [R, K]> a, matrix<f32, [C, C]> b) → matrix<f32, [R, C]> {
    redde a ⋅ b
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_generic_vs_concrete_matrix_matmul_rejects() {
    rejects_with_id(
        r"functio multiply<magnitudo R, magnitudo C>(matrix<f32, [R, 3]> a, matrix<f32, [4, C]> b) → matrix<f32, [R, C]> {
    redde a ⋅ b
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_vector_width_mismatch_rejects() {
    rejects_with_id(
        r"functio dot(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → f32 {
    redde a ⋅ b
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_concrete_vector_width_mismatch_rejects() {
    rejects_with_id(
        r"incipit {
    sit vf32[3] a ← [1.0, 2.0, 3.0] ↦ vector<f32, magnitudo 3>
    sit vf32[4] b ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, magnitudo 4>
    sit f32 d ← a ⋅ b
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_matmul_inner_dim_mismatch_rejects() {
    rejects_with_id(
        r"functio product(matrix<f32, [2, 3]> a, matrix<f32, [4, 2]> b) → matrix<f32, [2, 2]> {
    redde a ⋅ b
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_matvec_width_mismatch_rejects() {
    rejects_with_id(
        r"functio apply(matrix<f32, [2, 3]> m, vector<f32, magnitudo 4> v) → vector<f32, magnitudo 2> {
    redde m ⋅ v
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_dot_scalar_operands_do_not_silently_pass() {
    rejects_with_id(
        r"incipit {
  sit signatus a ← 1
  sit signatus b ← 2
  sit _ c ← a ⋅ b
}",
        DiagnosticId::GlyphOperandsUnsupported,
        "⋅",
    );
}

#[test]
fn glyph_dot_non_numeric_element_rejects() {
    rejects_with_id(
        r"functio dot(vector<textus, magnitudo 3> a, vector<textus, magnitudo 3> b) → textus {
    redde a ⋅ b
}",
        DiagnosticId::GlyphOpNumericElementRequired,
        "⋅",
    );
}

#[test]
fn glyph_dot_element_type_mismatch_rejects() {
    rejects_with_id(
        r"functio dot(vector<f32, magnitudo 3> a, vector<f64, magnitudo 3> b) → f64 {
    redde a ⋅ b
}",
        DiagnosticId::GlyphElementTypeMismatch,
        "⋅",
    );
}

// --- `×` cross product (width 3 only) ---

#[test]
fn glyph_cross_non_width_three_rejects() {
    rejects_with_id(
        r"functio cross(vector<f32, magnitudo 4> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> {
    redde a × b
}",
        DiagnosticId::GlyphCrossWidthThreeRequired,
        "×",
    );
}

#[test]
fn glyph_cross_width_mismatch_rejects() {
    rejects_with_id(
        r"functio cross(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> {
    redde a × b
}",
        DiagnosticId::GlyphCrossWidthMismatch,
        "×",
    );
}

#[test]
fn glyph_cross_matrix_operands_reject() {
    rejects_with_id(
        r"functio cross(matrix<f32, [3, 3]> a, matrix<f32, [3, 3]> b) → matrix<f32, [3, 3]> {
    redde a × b
}",
        DiagnosticId::GlyphOperandsUnsupported,
        "×",
    );
}

// --- `⊗` outer product (vector ⊗ vector → matrix) ---

#[test]
fn glyph_tensor_product_kronecker_on_matrices_deferred() {
    rejects_with_id(
        r"functio kronecker(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [4, 4]> {
    redde a ⊗ b
}",
        DiagnosticId::GlyphOperandsUnsupported,
        "⊗",
    );
}

// --- `⊙` Hadamard (identical shapes) ---

#[test]
fn glyph_hadamard_vector_width_mismatch_rejects() {
    rejects_with_id(
        r"functio elementwise(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊙",
    );
}

#[test]
fn glyph_hadamard_matrix_shape_mismatch_rejects() {
    rejects_with_id(
        r"functio elementwise(matrix<f32, [2, 3]> a, matrix<f32, [2, 4]> b) → matrix<f32, [2, 4]> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊙",
    );
}

// --- `⊘` Hadamard divide (the exact `⊙` shape contract) ---

#[test]
fn glyph_hadamard_divide_vector_shape_mismatch_rejects() {
    rejects_with_id(
        r"functio elementwise(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> {
    redde a ⊘ b
}",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊘",
    );
}

// --- `⋅` / `⊙` tensor arms over the symbolic contracts (shape-generics Phase 2) ---

// --- `⊺` postfix transpose (rank-2 v1 law) ---

// --- S0-G9: `⊺` on matrix carriers (rank-2 matrix glyph law) ---

#[test]
fn glyph_transpose_matrix_parametric_swaps_shape_terms() {
    accepts(
        r"functio transpose<magnitudo R, magnitudo C>(matrix<f32, [R, C]> grid) → matrix<f32, [C, R]> {
    redde grid ⊺
}",
    );
}

#[test]
fn glyph_transpose_desugars_to_transpose_method_call() {
    let fixture = crate::test_support::analyze_ok_la(
        r"@ publica
functio flip(matrix<f32, [2, 3]> grid) → matrix<f32, [3, 2]> {
    redde grid ⊺
}",
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(func) = &hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = func.body.as_ref().expect("body");
    let radix_hir::HirStatementKind::Return(Some(ret)) = &body.statements[0].kind else {
        panic!("expected redde");
    };
    let radix_hir::HirExpressionKind::MethodCall(_, method, type_args, args, _) = &ret.kind else {
        panic!("expected MethodCall, got {:?}", ret.kind);
    };
    assert_eq!(fixture.interner.resolve(*method), "transpose");
    assert!(type_args.is_empty());
    assert!(args.is_empty());
    assert!(
        fixture
            .result
            .presentation
            .exprs
            .has_mark(ret.id, radix_hir::HirExprMarkKind::Glyph)
    );
}

#[test]
fn glyph_dot_dense_mixed_narrow_f32_returns_f32_in_either_order() {
    for narrow in ["f16", "bf16"] {
        // vector ⋅ vector
        accepts(&format!(
            r"functio vv(vector<{narrow}, magnitudo 3> a, vector<f32, magnitudo 3> b) → f32 {{
    redde a ⋅ b
}}"
        ));
        accepts(&format!(
            r"functio vv(vector<f32, magnitudo 3> a, vector<{narrow}, magnitudo 3> b) → f32 {{
    redde a ⋅ b
}}"
        ));
        accepts(&format!(
            r"functio vv_same(vector<{narrow}, magnitudo 3> a, vector<{narrow}, magnitudo 3> b) → {narrow} {{
    redde a ⋅ b
}}"
        ));
        // matrix ⋅ matrix
        accepts(&format!(
            r"functio mm(matrix<{narrow}, [2, 3]> a, matrix<f32, [3, 2]> b) → matrix<f32, [2, 2]> {{
    redde a ⋅ b
}}"
        ));
        accepts(&format!(
            r"functio mm(matrix<f32, [2, 3]> a, matrix<{narrow}, [3, 2]> b) → matrix<f32, [2, 2]> {{
    redde a ⋅ b
}}"
        ));
        accepts(&format!(
            r"functio mm_same(matrix<{narrow}, [2, 3]> a, matrix<{narrow}, [3, 2]> b) → matrix<{narrow}, [2, 2]> {{
    redde a ⋅ b
}}"
        ));
        // matrix ⋅ vector
        accepts(&format!(
            r"functio mv(matrix<{narrow}, [2, 3]> m, vector<f32, magnitudo 3> v) → vector<f32, magnitudo 2> {{
    redde m ⋅ v
}}"
        ));
        accepts(&format!(
            r"functio mv(matrix<f32, [2, 3]> m, vector<{narrow}, magnitudo 3> v) → vector<f32, magnitudo 2> {{
    redde m ⋅ v
}}"
        ));
        accepts(&format!(
            r"functio mv_same(matrix<{narrow}, [2, 3]> m, vector<{narrow}, magnitudo 3> v) → vector<{narrow}, magnitudo 2> {{
    redde m ⋅ v
}}"
        ));
        // vector ⋅ matrix
        accepts(&format!(
            r"functio vm(vector<{narrow}, magnitudo 3> v, matrix<f32, [3, 2]> m) → vector<f32, magnitudo 2> {{
    redde v ⋅ m
}}"
        ));
        accepts(&format!(
            r"functio vm(vector<f32, magnitudo 3> v, matrix<{narrow}, [3, 2]> m) → vector<f32, magnitudo 2> {{
    redde v ⋅ m
}}"
        ));
        accepts(&format!(
            r"functio vm_same(vector<{narrow}, magnitudo 3> v, matrix<{narrow}, [3, 2]> m) → vector<{narrow}, magnitudo 2> {{
    redde v ⋅ m
}}"
        ));
    }
}

#[test]
fn glyph_dot_dense_incompatible_mixed_pairs_and_cross_reject() {
    for source in [
        r"functio vv(vector<f16, magnitudo 3> a, vector<bf16, magnitudo 3> b) → f32 {
    redde a ⋅ b
}",
        r"functio vv(vector<f16, magnitudo 3> a, vector<f64, magnitudo 3> b) → f64 {
    redde a ⋅ b
}",
        r"functio mm(matrix<f16, [2, 3]> a, matrix<bf16, [3, 2]> b) → matrix<f32, [2, 2]> {
    redde a ⋅ b
}",
        r"functio mm(matrix<f16, [2, 3]> a, matrix<f64, [3, 2]> b) → matrix<f64, [2, 2]> {
    redde a ⋅ b
}",
        r"functio mv(matrix<f16, [2, 3]> m, vector<bf16, magnitudo 3> v) → vector<f32, magnitudo 2> {
    redde m ⋅ v
}",
        r"functio mv(matrix<f16, [2, 3]> m, vector<f64, magnitudo 3> v) → vector<f64, magnitudo 2> {
    redde m ⋅ v
}",
        r"functio vm(vector<f16, magnitudo 3> v, matrix<bf16, [3, 2]> m) → vector<f32, magnitudo 2> {
    redde v ⋅ m
}",
        r"functio vm(vector<f16, magnitudo 3> v, matrix<f64, [3, 2]> m) → vector<f64, magnitudo 2> {
    redde v ⋅ m
}",
    ] {
        rejects_with_id(source, DiagnosticId::GlyphElementTypeMismatch, "⋅");
    }
    // `×` remains strict: mixed f16/f32 cross products stay rejected.
    for source in [
        r"functio cx(vector<f16, magnitudo 3> a, vector<f32, magnitudo 3> b) → vector<f32, magnitudo 3> {
    redde a × b
}",
        r"functio cx(vector<f32, magnitudo 3> a, vector<bf16, magnitudo 3> b) → vector<f32, magnitudo 3> {
    redde a × b
}",
    ] {
        rejects_with_id(source, DiagnosticId::GlyphElementTypeMismatch, "×");
    }
}

#[test]
fn glyph_dot_tensor_mixed_narrow_f32_returns_f32_in_either_order() {
    // `f16` or `bf16` paired with `f32` contracts in `f32`, whichever side
    // the narrow operand is on, and through a transposed narrow weight.
    for narrow in ["f16", "bf16"] {
        accepts(&format!(
            r"functio apply(tensor<{narrow}, [2, 3]> weights, tensor<f32, [3]> input) → tensor<f32, [2]> {{
    redde weights ⋅ input
}}"
        ));
        accepts(&format!(
            r"functio apply(tensor<f32, [2, 3]> weights, tensor<{narrow}, [3]> input) → tensor<f32, [2]> {{
    redde weights ⋅ input
}}"
        ));
        accepts(&format!(
            r"functio gemm(tensor<f32, [4, 3]> x, tensor<{narrow}, [3, 2]> w) → tensor<f32, [4, 2]> {{
    redde x ⋅ w
}}"
        ));
        accepts(&format!(
            r"functio transposed(tensor<{narrow}, [3, 2]> w, tensor<f32, [3]> x) → tensor<f32, [2]> {{
    redde w ⊺.materialize() ⋅ x
}}"
        ));
        // A narrow product stays in the narrow element: only an `f32` peer
        // promotes it.
        accepts(&format!(
            r"functio same(tensor<{narrow}, [2, 3]> weights, tensor<{narrow}, [3]> input) → tensor<{narrow}, [2]> {{
    redde weights ⋅ input
}}"
        ));
        // An explicitly widened peer is the ordinary same-element product.
        accepts(&format!(
            r"functio widened(tensor<f32, [2, 3]> weights, tensor<{narrow}, [3]> input) → tensor<f32, [2]> {{
    redde weights ⋅ (input ↠ f32)
}}"
        ));
    }
}

#[test]
fn glyph_dot_tensor_mixed_narrow_corpus_cases_typecheck() {
    for source in [
        include_str!(
            "../../../../../corpus/behavior/glyph-binary/glyph-dot-tensor-mixed-narrow-f32-returns-f32-in-either-order/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/glyph-binary/glyph-dot-tensor-mixed-narrow-f32-returns-f32-in-either-order-transposed/main.fab"
        ),
    ] {
        let body = source.split_once("+++ faber\n").unwrap().1;
        accepts(body);
    }
}

#[test]
fn glyph_dot_tensor_incompatible_mixed_pair_stays_fail_closed() {
    rejects_with_id(
        r"functio apply(tensor<f16, [2, 3]> weights, tensor<bf16, [3]> input) → tensor<f32, [2]> {
    redde weights ⋅ input
}",
        DiagnosticId::GlyphElementTypeMismatch,
        "⋅",
    );
    rejects_with_id(
        r"functio apply(tensor<f16, [2, 3]> weights, tensor<f64, [3]> input) → tensor<f64, [2]> {
    redde weights ⋅ input
}",
        DiagnosticId::GlyphElementTypeMismatch,
        "⋅",
    );
}

#[test]
fn glyph_hadamard_symbolic_shape_mismatch_rejects() {
    rejects_with_id(
        r"functio mask<magnitudo B, magnitudo D>(tensor<f32, [B, D]> a, tensor<f32, [B, B]> b) → tensor<f32, [B, D]> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊙",
    );
}

#[test]
fn glyph_hadamard_distinct_shape_params_reject() {
    // D5-conservative: distinct `magnitudo` params do not unify, so whole-shape
    // params that are not textually the same reject rather than silently merge.
    rejects_with_id(
        r"functio mask<magnitudo Figura, magnitudo Forma>(tensor<f32, Figura> a, tensor<f32, Forma> b) → tensor<f32, Figura> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊙",
    );
}

// --- S0-G8: size-parametric `⊗` outer product (symbolic shape contract) ---

#[test]
fn glyph_tensor_product_parametric_width_returns_symbolic_matrix() {
    accepts(
        r"functio scala<magnitudo N>(vector<f32, magnitudo N> v, vector<f32, magnitudo 1> w) → matrix<f32, [N, 1]> {
    redde v ⊗ w
}",
    );
}

#[test]
fn glyph_hadamard_parametric_width_still_fails_closed() {
    // Only `⊗` publishes a symbolic shape; same-shape `⊙` keeps the literal
    // demand so an unsolved parametric width cannot silently pass.
    rejects_with_id(
        r"functio mask<magnitudo N>(vector<f32, magnitudo N> a, vector<f32, magnitudo N> b) → vector<f32, magnitudo N> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphStaticShapeRequired,
        "⊙",
    );
}

#[test]
fn glyph_matmul_outer_product_inner_dim_mismatch_rejects() {
    rejects_with_id(
        r"incipit {
    sit vf32[3] a ← [1.0, 2.0, 3.0] ↦ vector<f32, magnitudo 3>
    sit vf32[2] b ← [1.0, 1.0] ↦ vector<f32, magnitudo 2>
    sit vf32[4] c ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, magnitudo 4>
    sit matrix<f32, [3, 2]> left ← a ⊗ b
    sit matrix<f32, [3, 4]> right ← a ⊗ c
    sit matrix<f32, [3, 4]> product ← left ⋅ right
}",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
}

#[test]
fn glyph_matmul_reference_source_typechecks() {
    let case = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../corpus/reference/operator-group/middle-dot/glyph-matmul.fab"
    ));
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("+++ text stdout\n")
        .unwrap()
        .0;
    for target in [
        crate::Target::HirRust,
        crate::Target::HirTypeScript,
        crate::Target::HirGo,
    ] {
        let mut config = crate::PassConfig::for_target(target);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        let result = crate::test_support::analyze_source_with_config(source, config);
        assert!(result.is_ok(), "{target:?}: {:?}", result.diagnostics);
    }
}

// --- `ⅈ` postfix imaginary rotation ---

#[test]
fn glyph_imaginary_accepts_floats_complex_and_cf32_literal_expectation() {
    let fixture = crate::test_support::analyze_ok_la(
        r"@ publica
functio rotate(f32 b, cf32 z) → cf32 {
    sit cf32 w ← 2.0 ⅈ
    sit cf32 twice ← (2.0 ⅈ) ⅈ
    sit cf32 neg ← -2.0 ⅈ
    sit cf32 from_b ← b ⅈ
    sit cf32 from_z ← z ⅈ
    redde w + twice + neg + from_b + from_z
}",
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(func) = &hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = func.body.as_ref().expect("body");
    let radix_hir::HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("expected local `w`");
    };
    let init = local.init.as_ref().expect("init");
    let radix_hir::HirExpressionKind::MethodCall(recv, method, type_args, args, _) = &init.kind
    else {
        panic!("expected MethodCall, got {:?}", init.kind);
    };
    assert_eq!(fixture.interner.resolve(*method), "__faber_glyph_imaginary");
    assert!(type_args.is_empty());
    assert!(args.is_empty());
    assert_eq!(
        recv.ty.map(|ty| fixture.result.types.get(ty)),
        Some(&crate::Type::SizedNumeric(
            crate::Primitive::Float,
            radix_types::NumericWidth::F32
        ))
    );
    assert!(
        fixture
            .result
            .presentation
            .exprs
            .has_mark(init.id, radix_hir::HirExprMarkKind::Glyph)
    );
}

#[test]
fn glyph_imaginary_rejects_invalid_operands_with_e1822() {
    for source in [
        "incipit { sit _ x ← 1 ⅈ }",
        "incipit { sit fractus[0, 4, 3] u ← 1.0\n sit _ x ← u ⅈ }",
        "incipit { sit fractus[8, 0] e ← 1.0\n sit _ x ← e ⅈ }",
        "incipit { sit exactus<f32> p ← 1.0\n sit _ x ← p ⅈ }",
        r#"incipit { sit _ x ← "hi" ⅈ }"#,
    ] {
        let result = crate::test_support::analyze_source_la(source);
        let diag = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::GlyphImaginaryOperandsUnsupported))
            .unwrap_or_else(|| {
                panic!(
                    "expected GlyphImaginaryOperandsUnsupported (E1822) for `{source}`, got: {:?}",
                    result.diagnostics
                )
            });
        assert_eq!(
            DiagnosticId::GlyphImaginaryOperandsUnsupported.code(),
            "E1822"
        );
        assert!(
            diag.args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "glyph_imaginary_operands_unsupported"),
            "expected issue arg on E1822 for `{source}`, got: {:?}",
            diag.args
        );
    }
    assert_eq!(
        crate::semantic_spec(crate::SemanticErrorKind::OperandTypesInvalid).code,
        "SEM011"
    );
}

#[test]
fn complex_tensor_glyph_identities_and_float_only_lifts() {
    accepts(
        r"functio prod(tensor<cf64, [2]> a, tensor<cf64, [2]> b) → tensor<cf64, [2]> {
    redde a ⊙ b
}",
    );
    accepts(
        r"functio quot(tensor<cf32, [2]> a, tensor<cf32, [2]> b) → tensor<cf32, [2]> {
    redde a ⊘ b
}",
    );
    accepts(
        r"functio matmul(tensor<cf64, [2, 3]> a, tensor<cf64, [3, 4]> b) → tensor<cf64, [2, 4]> {
    redde a ⋅ b
}",
    );
    rejects_with_id(
        r"functio mixed(tensor<cf32, [2]> a, tensor<cf64, [2]> b) → tensor<cf64, [2]> {
    redde a ⊙ b
}",
        DiagnosticId::GlyphElementTypeMismatch,
        "⊙",
    );
    for method in ["abs", "exp"] {
        let source = format!(
            "functio lifted(tensor<cf64, [2]> a) → tensor<cf64, [2]> {{\n    redde a.{method}()\n}}"
        );
        let result = crate::test_support::analyze_source_la(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| { d.diagnostic_id == Some(DiagnosticId::TensorMathFloatElementRequired) }),
            "expected TensorMathFloatElementRequired for complex tensor `.{method}()`, got: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn complex_tensor_scalar_arithmetic_both_orders() {
    for op in ["+", "-", "*", "/", "÷"] {
        for expr in [format!("a {op} b"), format!("b {op} a")] {
            accepts(&format!(
                "functio lifted(tensor<cf64, [2]> a, cf64 b) → tensor<cf64, [2]> {{ redde {expr} }}"
            ));
        }
    }
    let result = crate::test_support::analyze_source_la(
        "functio mixed(tensor<cf32, [2]> a, cf64 b) → tensor<cf32, [2]> { redde a + b }",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ComplexOperandMismatch))
    );
}
