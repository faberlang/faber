//! Non-plain integer pattern spellings (`HirLiteral::IntText`) must route
//! through the same bigint / exact-comparison rules as plain
//! [`HirLiteral::Int`] patterns, so a `>MAX_SAFE_INTEGER` case value (`0x…`,
//! negated `0b…`, …) never falls back to a rounding-prone plain-number
//! literal.

use super::*;
use radix_hir::{HirId, HirMatchArm, HirModule, HirPattern};
use radix_lexer::{Interner, Span};

/// 2^53 + 1: the first positive integer a JS `number` rounds.
const ABOVE_SAFE: u64 = 9_007_199_254_740_993;

fn condition(
    interner: &Interner,
    pattern: HirPattern,
    bigint: bool,
    dynamic_integer: bool,
) -> String {
    let types = TypeTable::new();
    let module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&module, &types, interner);
    let mut writer = CodeWriter::new();
    write_pattern_condition(&codegen, &pattern, "n", bigint, dynamic_integer, &mut writer)
        .expect("pattern condition emission");
    writer.finish()
}

fn above_safe_pattern(interner: &mut Interner, text: &str) -> HirPattern {
    HirPattern::Literal(HirLiteral::IntText {
        value: ABOVE_SAFE,
        text: interner.intern(text),
    })
}

#[test]
fn hex_pattern_above_safe_integer_compares_exactly_on_a_dynamic_integer() {
    let mut interner = Interner::new();
    let pattern = above_safe_pattern(&mut interner, "0x20000000000001");
    let code = condition(&interner, pattern, false, true);
    assert_eq!(
        code, "exact.cmp(n, 9007199254740993n) === 0",
        "a hex case above 2^53-1 must ride the exact-cmp helper with a bigint literal: {code}"
    );
}

#[test]
fn negated_binary_pattern_above_safe_integer_compares_exactly() {
    // `casu -0b1000…0001`: the sign lives on the pattern, the magnitude in
    // the `IntText` payload.
    let mut interner = Interner::new();
    let pattern = HirPattern::NegatedLiteral(HirLiteral::IntText {
        value: ABOVE_SAFE,
        text: interner.intern("0b100000000000000000000000000000000000000000000000000001"),
    });
    let code = condition(&interner, pattern, false, true);
    assert_eq!(
        code, "exact.cmp(n, -9007199254740993n) === 0",
        "a negated binary case above 2^53-1 must negate the bigint operand: {code}"
    );
}

#[test]
fn inf_scrutinee_compares_the_authored_magnitude_as_a_bigint_literal() {
    let mut interner = Interner::new();
    let pattern = above_safe_pattern(&mut interner, "0x20000000000001");
    let code = condition(&interner, pattern, true, false);
    assert_eq!(
        code, "n === 9007199254740993n",
        "an `inf` scrutinee must compare against the magnitude as a bigint literal: {code}"
    );
}

#[test]
fn small_authored_pattern_stays_a_plain_number_on_a_dynamic_integer() {
    // `0xFF` is exactly representable: the exact-cmp routing still applies
    // (the carrier is split), but the operand stays a `number` literal.
    let mut interner = Interner::new();
    let pattern = HirPattern::Literal(HirLiteral::IntText {
        value: 255,
        text: interner.intern("0xFF"),
    });
    let code = condition(&interner, pattern, false, true);
    assert_eq!(
        code, "exact.cmp(n, 255) === 0",
        "an exactly representable spelling must keep the number operand: {code}"
    );
}

#[test]
fn discerne_on_a_dynamic_integer_routes_the_hex_pattern_through_exact_cmp() {
    let mut interner = Interner::new();
    let hex = interner.intern("0x20000000000001");
    let types = TypeTable::new();
    let module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&module, &types, &interner);
    let numerus = types.primitive(Primitive::Int);
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(numerus),
        span: Span::new(0, 1),
    };
    let discerne = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Match {
            scrutinees: vec![literal(2, 7)],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Literal(HirLiteral::IntText {
                    value: ABOVE_SAFE,
                    text: hex,
                })],
                body: literal(3, 7),
                span: Span::new(0, 1),
            }],
            exhaustive: false,
        },
        ty: Some(numerus),
        span: Span::new(0, 1),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &discerne, &mut writer).expect("discerne emission");
    let code = writer.finish();
    assert_eq!(
        code,
        "(() => {\n    let t0: number | bigint = 7;\n    if (exact.cmp(t0, 9007199254740993n) \
         === 0) {\n        return 7;\n    } else {\n        throw __faberRaise(\"non-exhaustive \
         match\",70,false);\n    }})()",
        "the subject's split carrier must reach the fixed pattern routing: {code}"
    );
}
