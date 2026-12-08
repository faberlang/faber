use super::{
    EXACT_64_CAP_MAX, EXACT_64_CAP_MIN, EnvelopeAnalysis, analyze_exact_int_envelope,
    child_exceeds_i128, wide_int_not_yet,
};
use radix_diagnostics::Span;
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_target::Target;
use radix_types::{DefId, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn expr(kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        span: Span::default(),
        ty,
    }
}

fn leaf(ty: TypeId) -> HirExpression {
    expr(HirExpressionKind::Path(DefId(1)), Some(ty))
}

fn int_lit(n: u64) -> HirExpression {
    expr(HirExpressionKind::Literal(HirLiteral::Int(n)), None)
}

#[test]
fn u64_midpoint_exceeds_64_cap_but_fits_i128() {
    let mut types = TypeTable::new();
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let sum = expr(
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(leaf(u64_ty)),
            Box::new(leaf(u64_ty)),
        ),
        Some(types.intern(Type::Primitive(Primitive::Int))),
    );
    let mid = expr(
        HirExpressionKind::Binary(HirBinOp::Div, Box::new(sum.clone()), Box::new(int_lit(2))),
        Some(u64_ty),
    );

    let sum_analysis = analyze_exact_int_envelope(&sum, &types);
    let sum_env = sum_analysis.bounded().expect("sum envelope");
    assert!(sum_env.exceeds_exact_64_cap());
    assert!(sum_env.fits_i128());
    assert_eq!(
        sum_env.value.to_int_range(),
        Some((0, i128::from(u64::MAX) * 2))
    );

    let mid_analysis = analyze_exact_int_envelope(&mid, &types);
    let mid_env = mid_analysis.bounded().expect("mid envelope");
    assert!(mid_env.exceeds_exact_64_cap());
    assert!(!mid_env.value_exceeds_exact_64_cap());
    assert!(mid_env.fits_i128());
    assert_eq!(
        mid_env.value.to_int_range(),
        Some((0, i128::from(u64::MAX)))
    );
}

#[test]
fn i64_midpoint_exceeds_64_cap_negatively_and_fits_i128() {
    let mut types = TypeTable::new();
    let i64_ty = types.intern(Type::Primitive(Primitive::Int));
    let sum = expr(
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(leaf(i64_ty)),
            Box::new(leaf(i64_ty)),
        ),
        Some(i64_ty),
    );
    let mid = expr(
        HirExpressionKind::Binary(HirBinOp::Div, Box::new(sum), Box::new(int_lit(2))),
        Some(i64_ty),
    );

    let mid_analysis = analyze_exact_int_envelope(&mid, &types);
    let mid_env = mid_analysis.bounded().expect("signed mid envelope");
    assert!(mid_env.exceeds_exact_64_cap());
    assert!(!mid_env.value_exceeds_exact_64_cap());
    assert!(mid_env.fits_i128());
    assert_eq!(
        mid_env.value.to_int_range(),
        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
    );
}

#[test]
fn i64_plus_one_stays_inside_64_bit_cap() {
    let mut types = TypeTable::new();
    let i64_ty = types.intern(Type::Primitive(Primitive::Int));
    let sum = expr(
        HirExpressionKind::Binary(HirBinOp::Add, Box::new(leaf(i64_ty)), Box::new(int_lit(1))),
        Some(i64_ty),
    );

    let analysis = analyze_exact_int_envelope(&sum, &types);
    let env = analysis.bounded().expect("i64 + 1 envelope");
    assert!(!env.exceeds_exact_64_cap());
    assert_eq!(
        env.envelope.to_int_range(),
        Some((EXACT_64_CAP_MIN, i128::from(i64::MAX) + 1))
    );
    assert!(EXACT_64_CAP_MAX >= i128::from(i64::MAX) + 1);
}

#[test]
fn u64_product_div_reports_child_exceeding_i128() {
    let mut types = TypeTable::new();
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let prod = expr(
        HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(leaf(u64_ty)),
            Box::new(leaf(u64_ty)),
        ),
        Some(types.intern(Type::Primitive(Primitive::Int))),
    );
    let div = expr(
        HirExpressionKind::Binary(HirBinOp::Div, Box::new(prod), Box::new(leaf(u64_ty))),
        Some(u64_ty),
    );

    let width = child_exceeds_i128(&div, &types).expect("u64 * u64 exceeds i128");
    assert_eq!(width, NumericWidth::UnsignedBits(128));
    let err = wide_int_not_yet(Target::HirC, width);
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "type" && arg.value == "u128")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue"
                && arg.value == "wide_int_width_target_unsupported_not_yet")
    );
}

#[test]
fn negated_u64_exceeds_64_cap_and_fits_i128() {
    let mut types = TypeTable::new();
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let neg = expr(
        HirExpressionKind::Unary(HirUnOp::Neg, Box::new(leaf(u64_ty))),
        Some(u64_ty),
    );
    let analysis = analyze_exact_int_envelope(&neg, &types);
    let env = analysis.bounded().expect("neg u64 envelope");
    assert!(env.exceeds_exact_64_cap());
    assert!(env.fits_i128());
    assert_eq!(env.value.to_int_range(), Some((-i128::from(u64::MAX), 0)));
}

#[test]
fn exhausted_budget_returns_unbounded_rather_than_non_integer() {
    let mut types = TypeTable::new();
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let i64_ty = types.intern(Type::Primitive(Primitive::Int));
    let mut chain = leaf(u64_ty);
    for _ in 0..140 {
        chain = expr(
            HirExpressionKind::Binary(HirBinOp::Add, Box::new(chain), Box::new(leaf(u64_ty))),
            Some(i64_ty),
        );
    }
    let div = expr(
        HirExpressionKind::Binary(HirBinOp::Div, Box::new(chain), Box::new(int_lit(2))),
        Some(u64_ty),
    );

    let analysis = analyze_exact_int_envelope(&div, &types);
    assert_eq!(analysis, EnvelopeAnalysis::Unbounded);
    assert!(analysis.may_exceed_exact_64_cap());
    assert!(analysis.value_may_exceed_exact_64_cap());
    assert_eq!(
        analysis.exceeds_i128_width(),
        Some(NumericWidth::SignedBits(256))
    );
    assert_eq!(
        child_exceeds_i128(&div, &types),
        Some(NumericWidth::SignedBits(256))
    );

    let float_ty = types.intern(Type::Primitive(Primitive::Float));
    let float_add = expr(
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(leaf(float_ty)),
            Box::new(leaf(float_ty)),
        ),
        Some(float_ty),
    );
    assert_eq!(
        analyze_exact_int_envelope(&float_add, &types),
        EnvelopeAnalysis::NonInteger
    );
    assert!(!analyze_exact_int_envelope(&float_add, &types).may_exceed_exact_64_cap());
}
