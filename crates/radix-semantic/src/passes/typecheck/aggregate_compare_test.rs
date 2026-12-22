//! Comparisons, logic and masks over aggregates (advisor rulings 2026-10-04,
//! gpu-reset rule 15): `≡`/`≢` compare WHOLE values on every type, the numeric
//! comparison glyphs `< > ≼ ≽ ≅ ≇` lift per element over a tensor, vector or
//! matrix (against a scalar on either side or a same-shape peer), `et`/`aut`/
//! `non` and the `✓ ✗` select lift over a bool aggregate, and a bool aggregate
//! is never a truth value.
//!
//! Every rejection is pinned by kind (SEM code), `issue` and args.

use crate::test_support::analyze_source_la;
use crate::{SemanticErrorKind, Type};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirLiteral};
use radix_types::{NumericWidth, Primitive, TypeId};

const T: &str = "tensor<f32, [2, 2]>";
const V: &str = "vector<f32, magnitudo 3>";
const M: &str = "matrix<f32, [2, 3]>";

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

/// Reject with an error of `kind` carrying `id` and every `(name, value)` in `args`.
fn rejects(source: &str, kind: SemanticErrorKind, id: DiagnosticId, args: &[(&str, &str)]) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    let found = result.diagnostics.iter().any(|err| {
        err.is_error()
            && err.kind == kind
            && err.diagnostic_id == Some(id)
            && args.iter().all(|(name, value)| {
                err.args
                    .iter()
                    .any(|arg| arg.name == *name && arg.value == *value)
            })
    });
    assert!(
        found,
        "expected {kind:?} {id:?} args {args:?}, got: {:?}\n{source}",
        result.diagnostics
    );
}

fn function(params: &str, ret: &str, body: &str) -> String {
    format!("functio lifted({params}) → {ret} {{\n    redde {body}\n}}")
}

/// Written integer and float literals of a program in visit order, as table `Type`s.
fn literal_types(source: &str) -> (Vec<Type>, Vec<Type>) {
    let fixture = analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}\n{source}", fixture.diagnostics);
    let mut probe = LiteralTypes::default();
    walk_program(&mut probe, fixture.hir.as_ref().expect("hir"));
    let read = |types: &[TypeId]| {
        types
            .iter()
            .map(|ty| fixture.types.get(*ty).clone())
            .collect()
    };
    (read(&probe.floats), read(&probe.ints))
}

#[derive(Default)]
struct LiteralTypes {
    floats: Vec<TypeId>,
    ints: Vec<TypeId>,
}

impl HirVisitor for LiteralTypes {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            match &expr.kind {
                HirExpressionKind::Literal(HirLiteral::Float(_) | HirLiteral::FloatText { .. }) => {
                    self.floats.push(ty)
                }
                HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
                    self.ints.push(ty);
                }
                _ => {}
            }
        }
        walk_expr(self, expr);
    }
}

fn assert_literal_is_f32(source: &str) {
    let (floats, ints) = literal_types(source);
    assert!(ints.is_empty(), "only the written float is a literal");
    assert_eq!(
        floats,
        [Type::SizedNumeric(Primitive::Float, NumericWidth::F32)][..],
        "the written constant takes the aggregate's f32 element"
    );
}

// --- `≡ ≢` compare whole values ------------------------------------------------

#[test]
fn tensor_equality_is_one_boolean() {
    for op in ["≡", "≢"] {
        accepts(&function(
            &format!("{T} a, {T} b"),
            "bivalens",
            &format!("a {op} b"),
        ));
    }
    // The result is never a tensor.
    rejects(
        &function(
            &format!("{T} a, {T} b"),
            "tensor<bivalens, [2, 2]>",
            "a ≡ b",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
        &[],
    );
    // It is a truth value, so it may stand as a condition.
    accepts(&format!(
        "functio lifted({T} a, {T} b) → bivalens {{\n    si a ≡ b {{ redde verum }}\n    redde falsum\n}}"
    ));
}

#[test]
fn tensor_equality_needs_identical_element_types() {
    rejects(
        &function("tensor<u8, [2]> a, tensor<u16, [2]> b", "bivalens", "a ≡ b"),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::EqualityExactTypesRequired,
        &[],
    );
}

#[test]
fn a_scalar_is_never_equal_to_an_aggregate() {
    for (ty, kind) in [(T, "tensor"), (V, "vector"), (M, "matrix")] {
        for op in ["≡", "≢"] {
            rejects(
                &function(&format!("{ty} a"), "bivalens", &format!("a {op} 2.0")),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::AggregateEqualityScalarOperand,
                &[("kind", kind)],
            );
            rejects(
                &function(&format!("{ty} a"), "bivalens", &format!("2.0 {op} a")),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::AggregateEqualityScalarOperand,
                &[("kind", kind)],
            );
        }
    }
    rejects(
        &function("tensor<i32, [2]> a", "bivalens", "a ≡ 2"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityScalarOperand,
        &[("kind", "tensor")],
    );
    rejects(
        &function("tensor<bivalens, [2]> a", "bivalens", "a ≡ verum"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityScalarOperand,
        &[("kind", "tensor")],
    );
}

#[test]
fn a_null_test_on_an_aggregate_keeps_its_own_rule() {
    accepts(&function(&format!("{T} a"), "bivalens", "a ≡ nulla"));
}

#[test]
fn a_shape_that_is_part_of_the_type_must_agree() {
    rejects(
        &function(
            "tensor<f32, [3]> a, tensor<f32, [2]> b",
            "bivalens",
            "a ≡ b",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityShapeMismatch,
        &[("kind", "tensor")],
    );
    // A different rank is a different type as well.
    rejects(
        &function(
            "tensor<f32, [2, 2]> a, tensor<f32, [4]> b",
            "bivalens",
            "a ≢ b",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityShapeMismatch,
        &[("kind", "tensor")],
    );
    rejects(
        &function(
            "vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b",
            "bivalens",
            "a ≡ b",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityShapeMismatch,
        &[("kind", "vector")],
    );
    rejects(
        &function(
            "matrix<f32, [2, 3]> a, matrix<f32, [3, 2]> b",
            "bivalens",
            "a ≡ b",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::AggregateEqualityShapeMismatch,
        &[("kind", "matrix")],
    );
}

#[test]
fn the_shape_mismatch_names_both_types() {
    let result = analyze_source_la(&function(
        "tensor<f32, [3]> a, tensor<f32, [2]> b",
        "bivalens",
        "a ≡ b",
    ));
    let error = result
        .diagnostics
        .iter()
        .find(|err| err.diagnostic_id == Some(DiagnosticId::AggregateEqualityShapeMismatch))
        .expect("shape mismatch diagnostic");
    let arg = |name: &str| {
        error
            .args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.clone())
            .expect("named arg")
    };
    assert!(arg("left").contains('3'), "left names its shape: {error:?}");
    assert!(
        arg("right").contains('2'),
        "right names its shape: {error:?}"
    );
}

// --- numeric comparisons lift over a vector or matrix ---------------------------

#[test]
fn a_register_comparison_gives_a_bool_register_of_the_same_shape() {
    for op in ["≺", "≻", "≼", "≽"] {
        accepts(&function(
            &format!("{V} a, {V} b"),
            "vector<bivalens, magnitudo 3>",
            &format!("a {op} b"),
        ));
        accepts(&function(
            &format!("{V} a"),
            "vector<bivalens, magnitudo 3>",
            &format!("a {op} 1.0"),
        ));
        accepts(&function(
            &format!("{V} a"),
            "vector<bivalens, magnitudo 3>",
            &format!("1.0 {op} a"),
        ));
        accepts(&function(
            &format!("{M} a, {M} b"),
            "matrix<bivalens, [2, 3]>",
            &format!("a {op} b"),
        ));
        accepts(&function(
            &format!("{M} a"),
            "matrix<bivalens, [2, 3]>",
            &format!("a {op} 1.0"),
        ));
        accepts(&function(
            &format!("{M} a"),
            "matrix<bivalens, [2, 3]>",
            &format!("1.0 {op} a"),
        ));
    }
    for method in ["eq", "neq"] {
        accepts(&function(
            &format!("{V} a, {V} b"),
            "vector<bivalens, magnitudo 3>",
            &format!("a.{method}(b)"),
        ));
        accepts(&function(
            &format!("{V} a"),
            "vector<bivalens, magnitudo 3>",
            &format!("a.{method}(1.0)"),
        ));
        accepts(&function(
            &format!("{M} a, {M} b"),
            "matrix<bivalens, [2, 3]>",
            &format!("a.{method}(b)"),
        ));
        accepts(&function(
            &format!("{M} a"),
            "matrix<bivalens, [2, 3]>",
            &format!("a.{method}(1.0)"),
        ));
    }
    for op in ["≅", "≇", "≈", "≉"] {
        accepts(&function(
            &format!("{V} a, {V} b"),
            "bivalens",
            &format!("a {op} b"),
        ));
        accepts(&function(
            &format!("{M} a, {M} b"),
            "bivalens",
            &format!("a {op} b"),
        ));
    }
}

#[test]
fn a_register_comparison_is_never_a_scalar() {
    rejects(
        &function(&format!("{V} a, {V} b"), "bivalens", "a ≺ b"),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
        &[],
    );
    rejects(
        &function(
            &format!("{M} a, {M} b"),
            "vector<bivalens, magnitudo 3>",
            "a.eq(b)",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
        &[],
    );
}

#[test]
fn register_comparisons_join_elements_by_value_as_scalars_do() {
    accepts(&function(
        "vector<i32, magnitudo 3> a, vector<f32, magnitudo 3> b",
        "vector<bivalens, magnitudo 3>",
        "a ≺ b",
    ));
    accepts(&function(
        "vector<u8, magnitudo 3> a",
        "vector<bivalens, magnitudo 3>",
        "a ≻ 100",
    ));
    accepts(&function(
        "matrix<u8, [2, 2]> a, matrix<u16, [2, 2]> b",
        "bivalens",
        "a ≅ b",
    ));
    accepts(&function(
        "matrix<u8, [2, 2]> a, matrix<u16, [2, 2]> b",
        "matrix<bivalens, [2, 2]>",
        "a.eq(b)",
    ));
}

#[test]
fn register_comparisons_need_the_same_shape_and_numeric_operands() {
    rejects(
        &function(
            "vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b",
            "vector<bivalens, magnitudo 3>",
            "a ≺ b",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        &function(
            "matrix<f32, [2, 3]> a, matrix<f32, [3, 2]> b",
            "matrix<bivalens, [2, 3]>",
            "a ≼ b",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        &function(
            &format!("{V} a, bivalens s"),
            "vector<bivalens, magnitudo 3>",
            "a ≺ s",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticNumericOperandsRequired011,
        &[],
    );
}

#[test]
fn approximate_comparison_over_a_register_returns_bool_for_pairs_and_rejects_scalar() {
    for op in ["≈", "≉"] {
        accepts(&function(
            &format!("{V} a, {V} b"),
            "bivalens",
            &format!("a {op} b"),
        ));
        rejects(
            &function(&format!("{M} a"), "bivalens", &format!("a {op} 1.0")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
            &[("kind", "matrix")],
        );
    }
}

#[test]
fn a_tensor_approximate_comparison_against_a_scalar_is_the_whole_value_rejection() {
    // `≈ ≉` take the same tensor/scalar route as `≡ ≢`, so the diagnostic that
    // names the refusal covers every equality glyph, not one of them.
    for op in ["≈", "≉"] {
        rejects(
            &function(&format!("{T} a"), "bivalens", &format!("a {op} 2.0")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
            &[("kind", "tensor")],
        );
        rejects(
            &function(&format!("{T} a"), "bivalens", &format!("2.0 {op} a")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
            &[("kind", "tensor")],
        );
    }
}

#[test]
fn a_list_equality_against_a_scalar_is_the_whole_value_rejection() {
    // A `lista` has no `.eq`/`.neq` mask, so whole-value equality is the only
    // reported path and the diagnostic names `list`.
    for op in ["≡", "≢"] {
        rejects(
            &function("lista<f32> a", "bivalens", &format!("a {op} 2.0")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
            &[("kind", "list")],
        );
        rejects(
            &function("lista<signatus> a", "bivalens", &format!("2 {op} a")),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateEqualityScalarOperand,
            &[("kind", "list")],
        );
    }
}

#[test]
fn a_literal_beside_a_register_float_comparison_takes_the_element_type() {
    for op in ["≺", "≼", "≻", "≽"] {
        assert_literal_is_f32(&function(
            &format!("{V} a, {V} b"),
            "vector<bivalens, magnitudo 3>",
            &format!("(a ⊙ b) {op} 0.0"),
        ));
        assert_literal_is_f32(&function(
            &format!("{V} a"),
            "vector<bivalens, magnitudo 3>",
            &format!("0.0 {op} a"),
        ));
    }
}

#[test]
fn a_literal_beside_a_tensor_float_comparison_takes_the_element_type() {
    for op in ["≺", "≼", "≻", "≽"] {
        assert_literal_is_f32(&function(
            &format!("{T} a"),
            "tensor<bivalens, [2, 2]>",
            &format!("a {op} 0.0"),
        ));
        assert_literal_is_f32(&function(
            &format!("{T} a"),
            "tensor<bivalens, [2, 2]>",
            &format!("0.0 {op} a"),
        ));
    }
    assert_literal_is_f32(&function(
        &format!("{T} a"),
        "tensor<bivalens, [2, 2]>",
        "a.eq(0.0)",
    ));
}

#[test]
fn a_literal_beside_a_promoted_exact_register_comparison_takes_the_element_type() {
    for method in ["eq", "neq"] {
        assert_literal_is_f32(&function(
            &format!("{V} a"),
            "vector<bivalens, magnitudo 3>",
            &format!("a.{method}(0.0)"),
        ));
    }
}

#[test]
fn a_literal_that_does_not_fit_the_register_element_keeps_its_own_typing() {
    let source = function(
        "vector<i8, magnitudo 3> a",
        "vector<bivalens, magnitudo 3>",
        "a ≺ 1000",
    );
    accepts(&source);
    let (floats, ints) = literal_types(&source);
    assert!(floats.is_empty());
    assert_eq!(
        ints,
        [Type::Primitive(Primitive::Int)][..],
        "1000 stays an unbounded integer literal; it does not adopt the i8 lane"
    );
}

#[test]
fn an_out_of_range_negative_or_big_literal_beside_an_integer_element_keeps_its_own_typing() {
    let negative = function(
        "tensor<i32, [2]> a",
        "tensor<bivalens, [2]>",
        "a ≻ -3000000000",
    );
    accepts(&negative);
    let (floats, ints) = literal_types(&negative);
    assert!(floats.is_empty());
    assert_eq!(
        ints,
        [Type::Primitive(Primitive::Int)][..],
        "-3000000000 stays an unbounded integer literal; it does not adopt the i32 element"
    );
    let big = function(
        "tensor<i32, [2]> a",
        "tensor<bivalens, [2]>",
        "a ≺ 10000000000000000000000000",
    );
    accepts(&big);
    let (floats, ints) = literal_types(&big);
    assert!(floats.is_empty());
    assert_eq!(
        ints,
        [Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)][..],
        "the big literal keeps its own inf constant typing; it does not adopt the i32 element"
    );
}

// --- logic and select over a bool register ---------------------------------------

#[test]
fn logic_over_registers_needs_bool_elements_and_one_shape() {
    rejects(
        &function(
            &format!("{V} a, {V} b"),
            "vector<bivalens, magnitudo 3>",
            "a et b",
        ),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticBooleanOperandsRequired011,
        &[],
    );
    rejects(
        &function(&format!("{V} a"), "vector<bivalens, magnitudo 3>", "¬ a"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::SemanticBooleanOperandRequired011,
        &[],
    );
    rejects(
        &function(
            "vector<bivalens, magnitudo 3> a, vector<bivalens, magnitudo 4> b",
            "vector<bivalens, magnitudo 3>",
            "a et b",
        ),
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
}

#[test]
fn select_lifts_over_a_bool_register_mask() {
    accepts(
        r"functio f(vector<f32, magnitudo 3> a, vector<f32, magnitudo 3> b) → vector<f32, magnitudo 3> { redde (a ≻ b) ✓ a ✗ b }
functio g(vector<f32, magnitudo 3> a) → vector<f32, magnitudo 3> { redde (a ≻ 0.0) ✓ a ✗ 0.0 }
functio h(vector<f32, magnitudo 3> a) → vector<f32, magnitudo 3> { redde (a ≻ 0.0) ✓ 1.0 ✗ 0.0 }
functio i(matrix<f32, [2, 2]> a, matrix<f32, [2, 2]> b) → matrix<f32, [2, 2]> { redde (a ≻ b) ✓ a ✗ b }
functio j(matrix<f32, [2, 2]> a) → matrix<f32, [2, 2]> { redde (a ≻ 0.0) ✓ a ✗ 0.0 }",
    );
    // A branch of another kind or shape is rejected.
    rejects(
        "functio f(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 3> { redde (a ≻ a) ✓ a ✗ b }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        "functio f(vector<f32, magnitudo 3> a, tensor<f32, [3]> b) → vector<f32, magnitudo 3> { redde (a ≻ a) ✓ a ✗ b }",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::CommonTypeMismatchOperand,
        &[],
    );
}

// --- a bool aggregate is never a truth value ---------------------------------------

#[test]
fn a_bool_aggregate_is_not_a_truth_value() {
    for (ty, kind) in [
        ("tensor<bivalens, [2]>", "tensor"),
        ("vector<bivalens, magnitudo 3>", "vector"),
        ("matrix<bivalens, [2, 2]>", "matrix"),
    ] {
        rejects(
            &format!("functio lifted({ty} m) {{\n    si m {{ nota \"yes\" }}\n}}"),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateMaskNotTruthValue,
            &[("kind", kind)],
        );
    }
    // A non-bool aggregate keeps the plain condition diagnostic.
    rejects(
        "functio lifted(tensor<f32, [2]> m) {\n    si m { nota \"yes\" }\n}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::ConditionMustBeBool,
        &[],
    );
}

// --- lists join the aggregate diagnostics (Q-E, 2026-10-04 comparisons ruling) --------

#[test]
fn list_equality_against_a_scalar_names_the_per_element_glyph() {
    for ty in ["lista<f32>", "lista<f32, magnitudo 4>", "lista<signatus>"] {
        for op in ["≡", "≢"] {
            rejects(
                &function(&format!("{ty} a"), "bivalens", &format!("a {op} 2")),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::AggregateEqualityScalarOperand,
                &[("kind", "list")],
            );
        }
    }
    // Two lists keep the whole-value rule.
    accepts(&function(
        "lista<signatus> a, lista<signatus> b",
        "bivalens",
        "a ≡ b",
    ));
}

#[test]
fn a_bool_list_is_not_a_truth_value() {
    for ty in ["lista<bivalens>", "lista<bivalens, magnitudo 3>"] {
        rejects(
            &format!("functio lifted({ty} m) {{\n    si m {{ nota \"yes\" }}\n}}"),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::AggregateMaskNotTruthValue,
            &[("kind", "list")],
        );
    }
}

#[test]
fn hadamard_glyphs_with_a_scalar_operand_name_the_scalar_forms() {
    for (ty, kind) in [
        (T, "tensor"),
        (V, "vector"),
        (M, "matrix"),
        ("lista<f32>", "list"),
        ("lista<f32, magnitudo 3>", "list"),
    ] {
        for op in ["⊙", "⊘"] {
            rejects(
                &function(&format!("{ty} a"), ty, &format!("a {op} 2.0")),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::GlyphScalarOperand,
                &[("kind", kind), ("op", op)],
            );
            rejects(
                &function(&format!("{ty} a, f32 s"), ty, &format!("s {op} a")),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::GlyphScalarOperand,
                &[("kind", kind), ("op", op)],
            );
        }
    }
}

#[test]
fn list_value_equality_allows_differing_capacities_and_nested_cross_representation() {
    for op in ["≅", "≇"] {
        accepts(&function(
            "lista<i32, magnitudo 2> a, lista<i32, magnitudo 3> b",
            "bivalens",
            &format!("a {op} b"),
        ));
        accepts(&function(
            "lista<lista<i32>> a, lista<lista<f64>> b",
            "bivalens",
            &format!("a {op} b"),
        ));
    }
}

#[test]
fn approximate_comparison_over_lists_fails_closed_at_check_time() {
    for op in ["≈", "≉"] {
        for body in [
            format!("a {op} b"),
            format!("a {op} 1.0"),
            format!("1.0 {op} a"),
        ] {
            rejects(
                &function("lista<f32> a, lista<f32> b", "bivalens", &body),
                SemanticErrorKind::OperandTypesInvalid,
                DiagnosticId::TensorApproxComparisonDeferred,
                &[("op", op), ("kind", "list")],
            );
        }
        rejects(
            &function(
                "lista<f32, magnitudo 4> a, lista<f32, magnitudo 4> b",
                "bivalens",
                &format!("a {op} b"),
            ),
            SemanticErrorKind::OperandTypesInvalid,
            DiagnosticId::TensorApproxComparisonDeferred,
            &[("op", op), ("kind", "list")],
        );
    }
}

#[test]
fn approximate_comparison_deferral_names_its_aggregate_kind() {
    rejects(
        &function("lista<f32> a, lista<f32> b", "bivalens", "a ≈ b"),
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::TensorApproxComparisonDeferred,
        &[("op", "≈"), ("kind", "list")],
    );
    accepts(&function(&format!("{V} a, {V} b"), "bivalens", "a ≈ b"));
    accepts(&function(&format!("{M} a, {M} b"), "bivalens", "a ≉ b"));
    accepts(&function(&format!("{T} a, {T} b"), "bivalens", "a ≈ b"));
}

#[test]
fn redundant_same_type_value_equality_warns_only_on_concrete_types() {
    let has_warn = |src: &str| {
        let result = analyze_source_la(src);
        assert!(result.is_ok(), "{src}\n{:?}", result.diagnostics);
        result.diagnostics.iter().any(|d| {
            matches!(
                d.kind,
                SemanticErrorKind::Warning(crate::WarningKind::RedundantValueEquality)
            )
        })
    };
    assert!(has_warn(&function("i32 a, i32 b", "bivalens", "a ≅ b")));
    assert!(has_warn(&function(
        "textus a, textus b",
        "bivalens",
        "a ≇ b"
    )));
    assert!(has_warn(&function(
        "lista<i32> a, lista<i32> b",
        "bivalens",
        "a ≅ b"
    )));
    assert!(has_warn(&function(
        &format!("{T} a, {T} b"),
        "bivalens",
        "a ≅ b"
    )));

    assert!(!has_warn(&function("u8 a, u16 b", "bivalens", "a ≅ b")));
    assert!(!has_warn(&function(
        "ascii a, textus b",
        "bivalens",
        "a ≅ b"
    )));
    assert!(!has_warn(
        "functio eq<T>(T a, T b) → bivalens { redde a ≅ b }\n",
    ));
}
