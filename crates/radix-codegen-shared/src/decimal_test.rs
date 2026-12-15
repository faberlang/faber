//! Decimal carrier math pins for codegen tiers (decimal-widths D5).

use super::{
    ExactDecimal, carrier_in_width, d64_sqrt_carrier, decimal_binop_width, decimal_expr_width,
    decimal_extremum_operands, decimal_leaf_scale, decimal_literal_payload, decimal_scale_factor,
    decimal_source_width, decimal_text_to_carrier, exact_decimal, is_decimal_computation,
    round_half_even_quotient, yields_exact_decimal_tail,
};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirId, HirMatchArm,
    HirPattern,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, SemanticMutability, Type, TypeId, TypeTable};

#[test]
fn d64_sqrt_carrier_rounds_without_binary_float() {
    assert_eq!(d64_sqrt_carrier(-1), None);
    assert_eq!(d64_sqrt_carrier(i64::MIN), None);
    assert_eq!(d64_sqrt_carrier(0), Some(0));
    assert_eq!(d64_sqrt_carrier(1), Some(10_000));
    assert_eq!(d64_sqrt_carrier(2), Some(14_142));
    assert_eq!(d64_sqrt_carrier(3), Some(17_321));
    assert_eq!(d64_sqrt_carrier(400_000_000), Some(200_000_000));
    assert_eq!(d64_sqrt_carrier(i64::MAX), Some(30_370_004_999_760));
}

#[test]
fn decimal_scale_factors_match_the_cto_ruling() {
    assert_eq!(decimal_scale_factor(NumericWidth::D64), Some(100_000_000));
    assert_eq!(decimal_scale_factor(NumericWidth::I32), None);
}

#[test]
fn round_half_even_quotient_pins() {
    assert_eq!(round_half_even_quotient(5, 2), Some(2));
    assert_eq!(round_half_even_quotient(7, 2), Some(4));
    assert_eq!(round_half_even_quotient(-5, 2), Some(-2));
    assert_eq!(round_half_even_quotient(-7, 2), Some(-4));
    assert_eq!(round_half_even_quotient(6, 2), Some(3));
    assert_eq!(round_half_even_quotient(1, 0), None);
}

#[test]
fn decimal_text_to_carrier_rounds_half_even_at_the_width_scale() {
    // d64 scale = 8 fractional digits: 2.000000005 → 200000000 (even tie
    // down), 2.000000015 → 200000002 (odd tie up).
    assert_eq!(
        decimal_text_to_carrier("2.000000005", NumericWidth::D64),
        Some(200_000_000)
    );
    assert_eq!(
        decimal_text_to_carrier("2.000000015", NumericWidth::D64),
        Some(200_000_002)
    );
    assert_eq!(
        decimal_text_to_carrier("4.2", NumericWidth::D64),
        Some(420_000_000)
    );
    assert_eq!(
        decimal_text_to_carrier("42", NumericWidth::D64),
        Some(4_200_000_000)
    );
}

#[test]
fn decimal_width_helpers_agree_on_decimal_and_non_decimal_types() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);

    assert_eq!(
        decimal_expr_width(&path(1, d64), &types),
        Some(NumericWidth::D64)
    );
    assert_eq!(decimal_expr_width(&path(1, i64), &types), None);

    let literal = HirExpressionKind::Literal(radix_hir::HirLiteral::FloatText {
        value: 4.2,
        text: radix_lexer::Symbol(0),
        atom: None,
    });
    assert_eq!(
        decimal_literal_payload(&typed(1, d64, literal.clone()), &types),
        Some((radix_lexer::Symbol(0), NumericWidth::D64))
    );
    // A non-decimal expression type hides the literal payload.
    assert_eq!(
        decimal_literal_payload(&typed(1, i64, literal), &types),
        None
    );

    // A path recovers its declared binding type; the binding wins over the
    // expression type, and a non-decimal binding stays non-decimal.
    assert_eq!(
        decimal_source_width(&path(1, d64), &types, |_| None),
        Some(NumericWidth::D64)
    );
    assert_eq!(
        decimal_source_width(&path(1, i64), &types, |_| Some(d64)),
        Some(NumericWidth::D64)
    );
    assert_eq!(decimal_source_width(&path(1, i64), &types, |_| None), None);
}

#[test]
fn alias_of_a_decimal_reports_the_decimal_width() {
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let alias = types.intern(Type::Alias(radix_types::DefId(9_001), d64));
    let alias_of_alias = types.intern(Type::Alias(radix_types::DefId(9_002), alias));
    let int_alias = types.intern(Type::Alias(radix_types::DefId(9_003), i64));

    assert_eq!(
        decimal_expr_width(&path(1, alias), &types),
        Some(NumericWidth::D64)
    );
    assert_eq!(
        decimal_expr_width(&path(1, alias_of_alias), &types),
        Some(NumericWidth::D64)
    );
    assert_eq!(decimal_expr_width(&path(1, int_alias), &types), None);

    // The leaf scale follows the width: an alias of `d64` is a scale-8 leaf.
    assert_eq!(decimal_leaf_scale(&path(1, alias), &types), 8);
    assert_eq!(decimal_leaf_scale(&path(1, int_alias), &types), 0);

    // An alias of `d64` joins decimal arithmetic as a decimal operand.
    assert_eq!(
        decimal_binop_width(HirBinOp::Add, &path(1, alias), &path(2, alias), &types),
        Some(NumericWidth::D64)
    );

    // A `ref` access marker over an aliased decimal is still the decimal.
    let referenced = types.reference(SemanticMutability::Immutable, alias);
    assert_eq!(
        decimal_expr_width(&path(1, referenced), &types),
        Some(NumericWidth::D64)
    );
}

#[test]
fn true_division_over_decimals_is_decimal_arithmetic() {
    // d11-6 ruling 15: `÷` over decimal operands is `/`, so the shared gates
    // route it through the exact-decimal helpers like any other decimal
    // binop (a scale-above-8 quotient stored into `d64` otherwise skips the
    // store rounding and prints at its own scale).
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let int = types.sized_numeric(Primitive::Int, NumericWidth::I64);

    assert_eq!(
        decimal_binop_width(HirBinOp::TrueDiv, &path(1, d64), &path(2, d64), &types),
        Some(NumericWidth::D64)
    );
    assert_eq!(
        decimal_binop_width(HirBinOp::Div, &path(1, d64), &path(2, d64), &types),
        Some(NumericWidth::D64)
    );
    // An integer `÷` is float-typed with no decimal operand: never decimal
    // arithmetic.
    assert_eq!(
        decimal_binop_width(HirBinOp::TrueDiv, &path(1, int), &path(2, int), &types),
        None
    );

    let true_div = typed(
        3,
        d64,
        HirExpressionKind::Binary(
            HirBinOp::TrueDiv,
            Box::new(path(1, d64)),
            Box::new(path(2, d64)),
        ),
    );
    assert!(matches!(
        exact_decimal(&true_div, &types),
        ExactDecimal::Binary(HirBinOp::TrueDiv, _, _)
    ));
}

#[test]
fn carrier_in_width_rejects_out_of_range_values() {
    assert_eq!(
        carrier_in_width(i128::from(i64::MAX) + 1, NumericWidth::D64),
        None
    );
    assert_eq!(
        carrier_in_width(i128::from(i64::MAX), NumericWidth::D64),
        Some(i64::MAX)
    );
    assert_eq!(carrier_in_width(-1, NumericWidth::I32), None);
}

fn typed(id: u32, ty: TypeId, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    }
}

fn path(id: u32, ty: TypeId) -> HirExpression {
    typed(id, ty, HirExpressionKind::Path(DefId(id)))
}

fn mul(id: u32, ty: TypeId) -> HirExpression {
    typed(
        id,
        ty,
        HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(path(id + 100, ty)),
            Box::new(path(id + 200, ty)),
        ),
    )
}

fn block_of(tail: HirExpression) -> HirBlock {
    HirBlock::simple(Vec::new(), Some(Box::new(tail)), Span::default())
}

fn conditional_expression(
    ty: TypeId,
    then_tail: HirExpression,
    else_tail: HirExpression,
) -> HirExpression {
    typed(
        1,
        ty,
        HirExpressionKind::If {
            cond: Box::new(path(900, ty)),
            then_block: block_of(then_tail),
            then_catch: None,
            else_block: Some(block_of(else_tail)),
        },
    )
}

#[test]
fn branching_construct_yields_exact_decimal_when_a_tail_is_arithmetic() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);

    // Either tail being decimal arithmetic is enough.
    assert!(yields_exact_decimal_tail(
        &conditional_expression(d64, mul(10, d64), path(11, d64)),
        &types,
        &interner
    ));
    assert!(yields_exact_decimal_tail(
        &conditional_expression(d64, path(11, d64), mul(10, d64)),
        &types,
        &interner
    ));
    // Stored leaves in every tail stay stored.
    assert!(!yields_exact_decimal_tail(
        &conditional_expression(d64, path(10, d64), path(11, d64)),
        &types,
        &interner
    ));
    // Nested branching tails are followed.
    let nested = typed(
        2,
        d64,
        HirExpressionKind::Block(block_of(conditional_expression(
            d64,
            mul(10, d64),
            path(11, d64),
        ))),
    );
    assert!(yields_exact_decimal_tail(&nested, &types, &interner));
    // A `discerne` arm body counts.
    let discerne = typed(
        3,
        d64,
        HirExpressionKind::Match {
            scrutinees: vec![path(900, d64)],
            arms: vec![
                HirMatchArm {
                    patterns: vec![HirPattern::Wildcard],
                    body: path(11, d64),
                    span: Span::default(),
                },
                HirMatchArm {
                    patterns: vec![HirPattern::Wildcard],
                    body: mul(10, d64),
                    span: Span::default(),
                },
            ],
            exhaustive: true,
        },
    );
    assert!(yields_exact_decimal_tail(&discerne, &types, &interner));
}

fn extremum_method(
    interner: &mut Interner,
    name: &str,
    receiver: HirExpression,
    arg: HirExpression,
    ty: TypeId,
) -> HirExpression {
    let symbol = interner.intern(name);
    typed(
        5,
        ty,
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            symbol,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: arg,
                span: Span::default(),
            }],
            None,
        ),
    )
}

fn decimal_test_types(types: &mut TypeTable) -> (TypeId, TypeId) {
    let int = types.ranged_int(
        radix_types::IntPolicy::Trapping,
        NumericWidth::I64,
        i64::MIN as i128,
        i64::MAX as i128,
    );
    let Type::SizedNumeric(primitive, _) = types.get(int) else {
        panic!("full-width trapping integer must be a sized numeric type");
    };
    let d64 = types.sized_numeric(*primitive, NumericWidth::D64);
    (d64, int)
}

#[test]
fn extremum_selecting_an_exact_operand_carries_the_exact_decimal() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (d64, int) = decimal_test_types(&mut types);

    // An extremum keeps the selected operand unrounded, so a product operand
    // makes the extremum itself an unstored intermediate.
    let exact = extremum_method(&mut interner, "maximus", mul(10, d64), path(11, d64), d64);
    assert!(is_decimal_computation(&exact, &types, &interner));
    // Both operands stored leaves: the selection stays stored.
    let stored = extremum_method(&mut interner, "minimus", path(10, d64), path(11, d64), d64);
    assert!(!is_decimal_computation(&stored, &types, &interner));
    // A nondecimal receiver or another method is not an extremum.
    let other_name = extremum_method(&mut interner, "modulus", path(10, d64), path(11, d64), d64);
    let nondecimal = extremum_method(&mut interner, "maximus", path(10, int), path(11, d64), d64);
    assert!(!is_decimal_computation(&other_name, &types, &interner));
    assert!(!is_decimal_computation(&nondecimal, &types, &interner));
    // The operand probe reports the direction and borrows both operands.
    let (receiver, arg, is_minimum) =
        decimal_extremum_operands(&exact, &types, &interner).expect("decimal extremum");
    assert!(!is_minimum);
    assert!(matches!(receiver.kind, HirExpressionKind::Binary(_, _, _)));
    assert!(matches!(arg.kind, HirExpressionKind::Path(_)));
}

fn zero_arg_method(
    interner: &mut Interner,
    name: &str,
    receiver: HirExpression,
    ty: TypeId,
) -> HirExpression {
    let symbol = interner.intern(name);
    typed(
        5,
        ty,
        HirExpressionKind::MethodCall(Box::new(receiver), symbol, Vec::new(), Vec::new(), None),
    )
}

#[test]
fn abs_over_an_exact_receiver_carries_the_exact_decimal() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (d64, int) = decimal_test_types(&mut types);

    // `abs` keeps the receiver's exact pair (the sign flips the carrier), so a
    // product receiver makes the abs itself an unstored intermediate.
    let exact = zero_arg_method(&mut interner, "abs", mul(10, d64), d64);
    assert!(is_decimal_computation(&exact, &types, &interner));
    // abs of a stored leaf stays stored.
    let stored = zero_arg_method(&mut interner, "abs", path(10, d64), d64);
    assert!(!is_decimal_computation(&stored, &types, &interner));
    // A nondecimal receiver or another zero-argument method is not an exact abs.
    let nondecimal = zero_arg_method(&mut interner, "abs", path(10, int), d64);
    let other_name = zero_arg_method(&mut interner, "modulus", mul(10, d64), d64);
    assert!(!is_decimal_computation(&nondecimal, &types, &interner));
    assert!(!is_decimal_computation(&other_name, &types, &interner));
}

#[test]
fn abs_tail_with_an_exact_receiver_yields_an_exact_decimal_tail() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (d64, int) = decimal_test_types(&mut types);

    // `cond ✓ a ✗ (a * r).abs()`: the abs tail keeps a product exact, so the
    // enclosing construct counts as exact branching.
    let tail = zero_arg_method(&mut interner, "abs", mul(10, d64), d64);
    assert!(yields_exact_decimal_tail(
        &conditional_expression(d64, path(11, d64), tail),
        &types,
        &interner
    ));
    // An abs of stored leaves in every tail stays stored.
    let stored_tail = zero_arg_method(&mut interner, "abs", path(10, d64), d64);
    assert!(!yields_exact_decimal_tail(
        &conditional_expression(d64, stored_tail, path(12, d64)),
        &types,
        &interner
    ));
    // Not itself decimal-typed.
    let nondecimal_tail = zero_arg_method(&mut interner, "abs", path(10, int), d64);
    assert!(!yields_exact_decimal_tail(
        &conditional_expression(d64, nondecimal_tail, path(12, d64)),
        &types,
        &interner
    ));
}

#[test]
fn extremum_tail_with_an_exact_operand_yields_an_exact_decimal_tail() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (d64, _) = decimal_test_types(&mut types);

    // `cond ✓ (a * r).maximus(a) ✗ a`: the extremum tail keeps a product exact,
    // so the enclosing construct counts as exact branching (n5c).
    let tail = extremum_method(&mut interner, "maximus", mul(10, d64), path(11, d64), d64);
    assert!(yields_exact_decimal_tail(
        &conditional_expression(d64, tail, path(12, d64)),
        &types,
        &interner
    ));
    // Extrema of stored leaves in every tail stay stored.
    let stored_tail = extremum_method(&mut interner, "minimus", path(10, d64), path(11, d64), d64);
    assert!(!yields_exact_decimal_tail(
        &conditional_expression(d64, stored_tail, path(12, d64)),
        &types,
        &interner
    ));
    // An extremum operand may itself be the branch carrying the exact value.
    let branch_operand = extremum_method(
        &mut interner,
        "maximus",
        path(10, d64),
        conditional_expression(d64, mul(20, d64), path(21, d64)),
        d64,
    );
    assert!(is_decimal_computation(&branch_operand, &types, &interner));
}

#[test]
fn branching_construct_of_other_type_or_plain_arithmetic_is_not_a_decimal_tail() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let i64 = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    // Not itself decimal-typed.
    assert!(!yields_exact_decimal_tail(
        &conditional_expression(i64, mul(10, d64), path(11, d64)),
        &types,
        &interner
    ));
    // Plain decimal arithmetic is not a branching construct.
    assert!(!yields_exact_decimal_tail(&mul(10, d64), &types, &interner));
}
