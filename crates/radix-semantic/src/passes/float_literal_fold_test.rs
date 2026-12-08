//! F9 ruling 31 (inf-U7, lit1): literal-only float expressions are exact
//! rationals rounded once at the slot; typed operands stay IEEE per
//! operation; the front end emits one literal. Exact float comparisons are the
//! point of these tests.
#![allow(clippy::float_cmp, clippy::unreadable_literal)]

use radix_hir::{
    HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirStatementKind, HirUnOp,
};
use radix_target::Target;

use crate::PassConfig;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config_la};

fn analyze(body: &str, config: PassConfig) -> AnalyzedFixture {
    let result = analyze_source_with_config_la(&format!("incipit {{\n{body}\n}}\n"), config);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    result
}

/// Initializer expressions of the `incipit` locals, in source order.
fn inits_with(body: &str, config: PassConfig) -> Vec<HirExpression> {
    let result = analyze(body, config);
    let hir = result.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("incipit");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.init.clone(),
            _ => None,
        })
        .collect()
}

fn inits(body: &str) -> Vec<HirExpression> {
    inits_with(body, PassConfig::for_target(Target::HirRust))
}

/// The last local's initializer.
fn last_init(body: &str) -> HirExpression {
    inits(body).pop().expect("a local")
}

/// The value of an expression that is one folded literal (`-x` is `Neg` over
/// the literal, the parser's shape for a negative literal); `None` otherwise.
fn literal_value(expr: &HirExpression) -> Option<f64> {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::FloatText { value, .. } | HirLiteral::Float(value),
        ) => Some(*value),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => literal_value(inner).map(|v| -v),
        _ => None,
    }
}

fn folded(body: &str) -> f64 {
    let expr = last_init(body);
    literal_value(&expr).unwrap_or_else(|| panic!("not folded: {:?}", expr.kind))
}

fn is_binary(expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Binary(..))
}

#[test]
fn point_one_plus_point_two_folds_to_the_f64_nearest_three_tenths() {
    let value = folded("sit fractus c ← 0.1 + 0.2");
    assert_eq!(value.to_bits(), 0.3_f64.to_bits());
    assert_ne!(value.to_bits(), (0.1_f64 + 0.2_f64).to_bits());
}

#[test]
fn the_folded_expression_is_one_float_literal() {
    let expr = last_init("sit fractus c ← 0.1 + 0.2");
    assert!(
        matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Float(_))),
        "{:?}",
        expr.kind
    );
}

#[test]
fn an_f32_slot_rounds_once_from_the_exact_value() {
    // 3/10 once into f32; an f64 sum narrowed would also give this here, so the
    // discriminating case below sits just above an f32 midpoint.
    assert_eq!(folded("sit f32 x ← 0.1 + 0.2"), f64::from(0.3_f32));
    let above = 1.0_f32 + f32::EPSILON;
    let value = folded("sit f32 x ← 1.00000005960464477539062501 + 0.0");
    assert_eq!(value, f64::from(above));
    // Through f64 first, the same exact value ties to even and lands on 1.0.
    let through_f64: f64 = "1.00000005960464477539062501".parse().unwrap();
    assert_eq!(f64_to_f32(through_f64), 1.0_f32);
}

#[allow(clippy::cast_possible_truncation)] // the point is the narrowing
fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[test]
fn f16_and_bf16_slots_round_once_from_the_exact_value() {
    assert_eq!(folded("sit f16 x ← 0.1 + 0.2"), 0.300_048_828_125);
    assert_eq!(folded("sit bf16 x ← 0.1 + 0.2"), 0.300_781_25);
}

#[test]
fn one_third_is_one_exact_rational() {
    assert_eq!(
        folded("sit fractus t ← 1.0 / 3.0").to_bits(),
        (1.0_f64 / 3.0).to_bits()
    );
    assert_eq!(folded("sit fractus t ← 1.0 / 3.0 * 3.0"), 1.0);
    assert_eq!(
        folded("sit f32 t ← 1.0 / 3.0").to_bits(),
        f64::from(1.0_f32 / 3.0).to_bits()
    );
}

#[test]
fn parenthesised_sum_times_ten_is_exactly_three() {
    assert_eq!(folded("sit fractus t ← (0.1 + 0.2) * 10.0"), 3.0);
    assert_eq!(folded("sit fractus t ← 10.0 * (0.1 + 0.2)"), 3.0);
    assert_eq!(folded("sit fractus t ← 0.7 + 0.1"), 0.8);
    assert_eq!(folded("sit fractus t ← 0.1 * 3.0"), 0.3);
}

#[test]
fn remainder_and_true_division_fold_exactly() {
    assert_eq!(folded("sit fractus t ← 7.5 % 2.0"), 1.5);
    assert_eq!(folded("sit fractus t ← -7.5 % 2.0"), 0.5);
    assert_eq!(folded("sit fractus t ← 7.5 % -2.0"), -0.5);
    assert_eq!(folded("sit fractus t ← 0.3 % 0.1"), 0.0);
    assert_eq!(folded("sit fractus t ← 1.0 ÷ 4.0"), 0.25);
}

#[test]
fn negative_results_keep_the_negative_literal_shape() {
    let expr = last_init("sit fractus t ← 0.1 - 0.3");
    let HirExpressionKind::Unary(HirUnOp::Neg, inner) = &expr.kind else {
        panic!("{:?}", expr.kind)
    };
    assert!(matches!(
        inner.kind,
        HirExpressionKind::Literal(HirLiteral::Float(_))
    ));
    assert_eq!(literal_value(&expr), Some(-0.2));
    assert_eq!(folded("sit fractus t ← -(0.1 + 0.2)"), -0.3);
}

#[test]
fn large_and_small_exponents_keep_the_exact_intermediate() {
    // The product overflows f64 (and underflows, below) but the exact value does not.
    assert_eq!(folded("sit fractus t ← 1e300 * 1e300 / 1e300"), 1e300);
    assert_eq!(folded("sit fractus t ← 1e-300 * 1e-300 / 1e-300"), 1e-300);
    assert_eq!(folded("sit fractus t ← 1.5e3 + 2.5e-3"), 1500.0025);
}

#[test]
fn a_result_that_overflows_the_slot_is_not_folded() {
    assert!(is_binary(&last_init("sit fractus t ← 1e300 * 1e300")));
    assert!(is_binary(&last_init("sit f32 t ← 1e30 * 1e30")));
}

#[test]
fn a_zero_divisor_is_left_to_run_time() {
    assert!(is_binary(&last_init("sit fractus t ← 1.0 / 0.0")));
    assert!(is_binary(&last_init("sit fractus t ← 1.0 % 0.0")));
    assert!(is_binary(&last_init("sit fractus t ← 0.5 + 1.0 / 0.0")));
}

#[test]
fn typed_operands_stay_ieee_per_operation() {
    let exprs = inits("sit fractus d ← 0.1\nsit fractus e ← 0.2\nsit fractus s ← d + e");
    let sum = exprs.last().unwrap();
    let HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) = &sum.kind else {
        panic!("{:?}", sum.kind)
    };
    assert!(matches!(lhs.kind, HirExpressionKind::Path(_)));
    assert!(matches!(rhs.kind, HirExpressionKind::Path(_)));
}

#[test]
fn a_variable_operand_stops_folding() {
    let exprs = inits(
        "sit fractus a ← 0.1\nsit fractus left ← a + 0.1 + 0.2\nsit fractus right ← 0.1 + 0.2 + a",
    );
    // `(a + 0.1) + 0.2`: nothing is literal-only, nothing reassociates.
    let HirExpressionKind::Binary(HirBinOp::Add, inner, constant) = &exprs[1].kind else {
        panic!("{:?}", exprs[1].kind)
    };
    assert!(is_binary(inner));
    assert_eq!(literal_value(constant), Some(0.2));
    // `(0.1 + 0.2) + a`: the literal-only left operand folds, the join stays.
    let HirExpressionKind::Binary(HirBinOp::Add, folded_left, variable) = &exprs[2].kind else {
        panic!("{:?}", exprs[2].kind)
    };
    assert_eq!(literal_value(folded_left), Some(0.3));
    assert!(matches!(variable.kind, HirExpressionKind::Path(_)));
}

#[test]
fn a_parenthesised_constant_beside_a_variable_folds_at_its_own_join() {
    let exprs = inits("sit fractus a ← 0.1\nsit fractus s ← a + (0.1 + 0.2)");
    let HirExpressionKind::Binary(HirBinOp::Add, _, constant) = &exprs[1].kind else {
        panic!("{:?}", exprs[1].kind)
    };
    assert_eq!(literal_value(constant), Some(0.3));
}

#[test]
fn a_method_call_on_a_literal_is_not_constant() {
    let expr = last_init("sit fractus p ← (0.1 + 0.2).power(2.0)");
    let HirExpressionKind::MethodCall(receiver, ..) = &expr.kind else {
        panic!("{:?}", expr.kind)
    };
    // The receiver is a constant expression; the call itself is not.
    assert_eq!(literal_value(receiver), Some(0.3));
}

#[test]
fn an_integer_typed_leaf_is_never_folded_as_an_exact_quotient() {
    // `7 / 2` is integer floor division; its leaves are integer-typed, so the
    // fold leaves the expression to today's evaluation.
    assert!(is_binary(&last_init("sit fractus t ← 7 / 2 * 0.5")));
    assert!(is_binary(&last_init("sit fractus t ← 1 / 3 * 3.0")));
}

#[test]
fn an_integer_constant_expression_in_a_float_slot_folds_to_a_float_literal() {
    // Ruling 20: typecheck leaves the integer literals integer-typed under the
    // float-typed root. Without the fold the runner kept the integer in the
    // float slot and printed `300`.
    let expr = last_init("sit fractus c ← 200 + 100");
    assert!(
        matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Float(value)) if value.to_bits() == 300.0_f64.to_bits()),
        "{:?}",
        expr.kind
    );
    assert_eq!(folded("sit f32 x ← 2 * 3"), 6.0);
    // The integer operators run first: `/` and `%` floor, then one conversion.
    assert_eq!(folded("sit fractus t ← 7 / 2"), 3.0);
    assert_eq!(folded("sit fractus t ← (200 + 100) / 2"), 150.0);
    assert_eq!(folded("sit fractus t ← 7 % 4"), 3.0);
    assert_eq!(folded("sit fractus t ← 1 ⇐ 4"), 16.0);
    assert_eq!(folded("sit fractus t ← -(2 + 3)"), -5.0);
}

#[test]
fn an_integer_constant_expression_with_a_zero_divisor_is_left_to_run_time() {
    assert!(is_binary(&last_init("sit fractus t ← 7 / 0")));
}

#[test]
fn a_decimal_slot_is_not_rewritten() {
    // Typecheck stores the decimal sum through an implicit conversion; the
    // literal-only sum inside it is decimal-typed and keeps its two literals.
    let expr = last_init("sit d64 e ← 0.1 + 0.2");
    let HirExpressionKind::Conversion { source, .. } = &expr.kind else {
        panic!("{:?}", expr.kind)
    };
    assert!(is_binary(source), "{:?}", source.kind);
}

#[test]
fn a_lone_literal_and_a_negated_literal_are_untouched() {
    let exprs = inits("sit fractus a ← 0.1\nsit fractus b ← -0.1");
    assert!(matches!(exprs[0].kind, HirExpressionKind::Literal(_)));
    let HirExpressionKind::Unary(HirUnOp::Neg, inner) = &exprs[1].kind else {
        panic!("{:?}", exprs[1].kind)
    };
    assert!(matches!(inner.kind, HirExpressionKind::Literal(_)));
}

#[test]
fn source_preserving_targets_and_the_opt_out_keep_the_authors_expression() {
    let body = "sit fractus c ← 0.1 + 0.2";
    assert!(is_binary(
        &inits_with(body, PassConfig::for_target(Target::HirFaber))
            .pop()
            .unwrap()
    ));
    assert!(is_binary(
        &inits_with(body, PassConfig::for_target(Target::HirFhir))
            .pop()
            .unwrap()
    ));
    let mut opted_out = PassConfig::for_target(Target::HirRust);
    opted_out.fold_literal_floats = false;
    assert!(is_binary(&inits_with(body, opted_out).pop().unwrap()));
    assert!(!is_binary(
        &inits_with(body, PassConfig::for_target(Target::HirRust))
            .pop()
            .unwrap()
    ));
}

/// Issue #12501: `1 + 3*2^-24 - 2^-53` double-rounds through `f64` to `0x3f800002`,
/// whereas direct exact-rational rounding to `f32` gives `0x3f800001`.
const F32_WITNESS: &str = "1.00000017881393421514957253748434595763683319091796875";
/// `1 + 3*2^-11 - 2^-53`: direct `f16` gives `1.0009765625` (`0x3c01`); via `f64` gives `1.001953125` (`0x3c02`).
const F16_WITNESS: &str = "1.00146484374999988897769753748434595763683319091796875";
/// `1 + 3*2^-8 - 2^-53`: direct `bf16` gives `1.0078125` (`0x3f81`); via `f64` gives `1.015625` (`0x3f82`).
const BF16_WITNESS: &str = "1.01171874999999988897769753748434595763683319091796875";
/// `1 + 3*2^-4 - 2^-53`: direct `float[4, 3]` gives `1.125` (`0x39`); via `f64` gives `1.25` (`0x3a`).
const E4M3_WITNESS: &str = "1.18749999999999988897769753748434595763683319091796875";

fn f32_bits(value: f64) -> u32 {
    f64_to_f32(value).to_bits()
}

#[test]
fn double_rounding_witness_rounds_once_for_zero_one_and_multi_op_f32_trees() {
    // Sanity check: going through f64 double-rounds to 0x3f800002.
    let via_f64: f64 = F32_WITNESS.parse().unwrap();
    assert_eq!(f32_bits(via_f64), 0x3f80_0002);

    let body = format!(
        "\
sit f32 lone ← {F32_WITNESS}
sit f32 neg_lone ← -{F32_WITNESS}
sit f32 oneop ← {F32_WITNESS} + 0.0
sit f32 twoop_left ← {F32_WITNESS} + 0.0 + 0.0
sit f32 twoop_right ← 0.0 + ({F32_WITNESS} + 0.0)
sit f32 twoop_both ← ({F32_WITNESS} + 0.0) + (0.0 + 0.0)
sit f32 neg_twoop ← -({F32_WITNESS} + 0.0 + 0.0)
sit f32 neg_inner_twoop ← (-{F32_WITNESS} + 0.0) + 0.0
sit f32 neg_zero ← -0.0
"
    );
    let exprs = inits(&body);
    assert_eq!(exprs.len(), 9);
    for (label, expr, expected_bits) in [
        ("lone", &exprs[0], 0x3f80_0001_u32),
        ("neg_lone", &exprs[1], 0xbf80_0001_u32),
        ("oneop", &exprs[2], 0x3f80_0001_u32),
        ("twoop_left", &exprs[3], 0x3f80_0001_u32),
        ("twoop_right", &exprs[4], 0x3f80_0001_u32),
        ("twoop_both", &exprs[5], 0x3f80_0001_u32),
        ("neg_twoop", &exprs[6], 0xbf80_0001_u32),
        ("neg_inner_twoop", &exprs[7], 0xbf80_0001_u32),
        ("neg_zero", &exprs[8], 0x8000_0000_u32),
    ] {
        let value = literal_value(expr)
            .unwrap_or_else(|| panic!("{label}: expected folded literal, got {:?}", expr.kind));
        assert_eq!(
            f32_bits(value),
            expected_bits,
            "{label}: got {:#010x}",
            f32_bits(value)
        );
    }
}

#[test]
fn double_rounding_witnesses_round_once_for_f16_bf16_and_param_float() {
    let body = format!(
        "\
sit f16 h0 ← {F16_WITNESS}
sit f16 h1 ← {F16_WITNESS} + 0.0
sit f16 h2 ← {F16_WITNESS} + 0.0 + 0.0
sit f16 hn ← -{F16_WITNESS}
sit bf16 b0 ← {BF16_WITNESS}
sit bf16 b1 ← {BF16_WITNESS} + 0.0
sit bf16 b2 ← {BF16_WITNESS} + 0.0 + 0.0
sit bf16 bn ← -{BF16_WITNESS}
sit fractus[4, 3] p0 ← {E4M3_WITNESS}
sit fractus[4, 3] p1 ← {E4M3_WITNESS} + 0.0
sit fractus[4, 3] p2 ← {E4M3_WITNESS} + 0.0 + 0.0
sit fractus[4, 3] pn ← -{E4M3_WITNESS}
"
    );
    let exprs = inits(&body);
    let expected: [(&str, f64); 12] = [
        ("f16 lone", 1.000_976_562_5),
        ("f16 oneop", 1.000_976_562_5),
        ("f16 twoop", 1.000_976_562_5),
        ("f16 neg", -1.000_976_562_5),
        ("bf16 lone", 1.007_812_5),
        ("bf16 oneop", 1.007_812_5),
        ("bf16 twoop", 1.007_812_5),
        ("bf16 neg", -1.007_812_5),
        ("float[4,3] lone", 1.125),
        ("float[4,3] oneop", 1.125),
        ("float[4,3] twoop", 1.125),
        ("float[4,3] neg", -1.125),
    ];
    for ((label, want), expr) in expected.iter().zip(exprs.iter()) {
        let got = literal_value(expr)
            .unwrap_or_else(|| panic!("{label}: expected folded literal, got {:?}", expr.kind));
        assert_eq!(got.to_bits(), want.to_bits(), "{label}: got {got}");
    }
}

#[test]
fn policy_and_optional_f32_slots_round_once_without_double_rounding() {
    let source = format!(
        "\
fixum f32 C_LONE = {F32_WITNESS}
fixum f32 C_TWOOP = {F32_WITNESS} + 0.0 + 0.0
fixum f32 C_NEG = -{F32_WITNESS}
fixum exactus<f32> C_TRAP = {F32_WITNESS}
fixum saturatus<f32> C_SAT = {F32_WITNESS} + 0.0 + 0.0
incipit {{
    sit exactus<f32> t0 ← {F32_WITNESS}
    sit exactus<f32> t2 ← {F32_WITNESS} + 0.0 + 0.0
    sit saturatus<f32> s0 ← {F32_WITNESS}
    sit saturatus<f32> s2 ← {F32_WITNESS} + 0.0 + 0.0
    sit f32 ∪ nihil o0 ← {F32_WITNESS}
    sit f32 ∪ nihil o2 ← {F32_WITNESS} + 0.0 + 0.0
}}
"
    );
    let fixture = analyze_source_with_config_la(&source, PassConfig::for_target(Target::HirRust));
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("hir");
    for item in &hir.items {
        if let radix_hir::HirItemKind::Constant(c) = &item.kind {
            let name = fixture.interner.resolve(c.name);
            let expected = if name == "C_NEG" {
                0xbf80_0001_u32
            } else {
                0x3f80_0001_u32
            };
            let got = literal_value(&c.value)
                .unwrap_or_else(|| panic!("{name}: expected literal, got {:?}", c.value.kind));
            assert_eq!(f32_bits(got), expected, "{name}");
        }
    }
    let entry = hir.entry.as_ref().expect("incipit");
    fn peel_conversion(expr: &HirExpression) -> &HirExpression {
        match &expr.kind {
            HirExpressionKind::Conversion { source, .. } => source.as_ref(),
            _ => expr,
        }
    }
    for stmt in &entry.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            let name = fixture.interner.resolve(local.name);
            let init = peel_conversion(local.init.as_ref().expect("init"));
            let got = literal_value(init)
                .unwrap_or_else(|| panic!("{name}: expected literal, got {:?}", init.kind));
            assert_eq!(f32_bits(got), 0x3f80_0001_u32, "{name}");
        }
    }
}

#[test]
fn kernel_and_compound_sites_round_f32_witnesses_once() {
    let source = format!(
        "\
@ nucleum
functio k() → f32 {{
    sit f32 a ← {F32_WITNESS}
    sit f32 b ← {F32_WITNESS} + 0.0
    sit f32 c ← {F32_WITNESS} + 0.0 + 0.0
    redde a + b + c
}}

incipit {{
    sit lista<f32> xs ← [{F32_WITNESS}, {F32_WITNESS} + 0.0, {F32_WITNESS} + 0.0 + 0.0]
    sit tensor<f32, [1]> t ← [{F32_WITNESS}] ↦ tensor<f32, [1]>
}}
"
    );
    let fixture = analyze_source_with_config_la(&source, PassConfig::for_target(Target::MirClif));
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("hir");
    let kernel = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "k" => {
                f.body.as_ref()
            }
            _ => None,
        })
        .expect("kernel k");
    for stmt in &kernel.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            let init = local.init.as_ref().expect("init");
            let got = literal_value(init).expect("kernel local folded");
            assert_eq!(f32_bits(got), 0x3f80_0001_u32);
        }
    }
    let entry = hir.entry.as_ref().expect("incipit");
    let HirStatementKind::Local(xs_local) = &entry.statements[0].kind else {
        panic!("expected xs local");
    };
    let HirExpressionKind::Array(elements) = &xs_local.init.as_ref().unwrap().kind else {
        panic!("expected list literal");
    };
    for element in elements {
        let radix_hir::HirArrayElement::Expr(expr) = element else {
            panic!("expected element expr");
        };
        assert_eq!(
            f32_bits(literal_value(expr).expect("list element folded")),
            0x3f80_0001_u32
        );
    }
    let HirStatementKind::Local(t_local) = &entry.statements[1].kind else {
        panic!("expected t local");
    };
    let HirExpressionKind::Conversion { source, .. } = &t_local.init.as_ref().unwrap().kind else {
        panic!("expected tensor conversion");
    };
    let HirExpressionKind::Array(t_elements) = &source.kind else {
        panic!("expected array inside tensor conversion");
    };
    let radix_hir::HirArrayElement::Expr(elem) = &t_elements[0] else {
        panic!("expected element");
    };
    assert_eq!(
        f32_bits(literal_value(elem).expect("tensor literal folded")),
        0x3f80_0001_u32
    );
}

#[test]
fn mixed_numeric_tensor_literals_round_float_elements_once() {
    let source = format!(
        "incipit {{\n    sit tensor<f32, [2]> flat ← [1, {F32_WITNESS}] ↦ tensor<f32, [2]>\n    sit tensor<f32, [2]> neg ← [-1, -{F32_WITNESS}] ↦ tensor<f32, [2]>\n    sit tensor<f32, [1, 2]> rect ← [[1, {F32_WITNESS}]] ↦ tensor<f32, [1, 2]>\n}}\n"
    );
    let fixture = analyze_source_with_config_la(&source, PassConfig::for_target(Target::MirClif));
    assert!(fixture.is_ok(), "diagnostics: {:?}", fixture.diagnostics);
    let hir = fixture.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("incipit");
    for (stmt_idx, expected_bits) in [(0, 0x3f80_0001_u32), (1, 0xbf80_0001_u32)] {
        let HirStatementKind::Local(local) = &entry.statements[stmt_idx].kind else {
            panic!("expected tensor local at stmt {stmt_idx}");
        };
        let HirExpressionKind::Conversion { source, .. } = &local.init.as_ref().unwrap().kind
        else {
            panic!("expected tensor conversion at stmt {stmt_idx}");
        };
        let HirExpressionKind::Array(elements) = &source.kind else {
            panic!("expected array inside tensor conversion at stmt {stmt_idx}");
        };
        let radix_hir::HirArrayElement::Expr(elem) = &elements[1] else {
            panic!("expected float literal element at index 1");
        };
        assert_eq!(
            f32_bits(literal_value(elem).expect("mixed tensor float element folded")),
            expected_bits,
            "stmt {stmt_idx} double-rounded mixed tensor literal element"
        );
    }
    let HirStatementKind::Local(rect_local) = &entry.statements[2].kind else {
        panic!("expected rect local");
    };
    let HirExpressionKind::Conversion { source, .. } = &rect_local.init.as_ref().unwrap().kind
    else {
        panic!("expected rect conversion");
    };
    let HirExpressionKind::Array(rows) = &source.kind else {
        panic!("expected outer rows array");
    };
    let radix_hir::HirArrayElement::Expr(row0) = &rows[0] else {
        panic!("expected row0");
    };
    let HirExpressionKind::Array(cols) = &row0.kind else {
        panic!("expected row0 cols");
    };
    let radix_hir::HirArrayElement::Expr(elem) = &cols[1] else {
        panic!("expected rect float element");
    };
    assert_eq!(
        f32_bits(literal_value(elem).expect("rect mixed tensor float element folded")),
        0x3f80_0001_u32
    );
}

#[test]
fn source_preserving_targets_keep_lone_float_text_and_comparisons_stay_unrounded() {
    let body = format!("sit f32 lone ← {F32_WITNESS}");
    for target in [Target::HirFaber, Target::HirFhir] {
        let expr = inits_with(&body, PassConfig::for_target(target))
            .pop()
            .unwrap();
        assert!(
            matches!(
                expr.kind,
                HirExpressionKind::Literal(HirLiteral::FloatText { .. })
            ),
            "{target:?}: must preserve FloatText, got {:?}",
            expr.kind
        );
    }

    // Exact comparison operands keep their unrounded f64 literal value rather than
    // rounding to the narrow peer's f32 width.
    let cmp_body = "sit f32 v ← 1.0 / 3.0\nsit bivalens gt ← v ≻ 0.33333334\nsit bivalens eq ← v ≡ 0.33333334\nsit bivalens ngt ← -0.33333334 ≻ -v";
    let exprs = inits(cmp_body);
    let HirExpressionKind::Binary(HirBinOp::Gt, _, rhs) = &exprs[1].kind else {
        panic!("{:?}", exprs[1].kind);
    };
    assert_eq!(literal_value(rhs), Some(0.33333334));
    let HirExpressionKind::Binary(HirBinOp::Eq, _, rhs) = &exprs[2].kind else {
        panic!("{:?}", exprs[2].kind);
    };
    assert_eq!(literal_value(rhs), Some(0.33333334));
    let HirExpressionKind::Binary(HirBinOp::Gt, lhs, _) = &exprs[3].kind else {
        panic!("{:?}", exprs[3].kind);
    };
    assert_eq!(literal_value(lhs), Some(-0.33333334));
}
