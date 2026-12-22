//! inf track U3: the typing rules of the unbounded integer `inf` — literals of
//! any size (ruling 34), the join and range rule (35), exact arithmetic types
//! (36), comparisons (37), stores (38) and the conversion rows (40/41).
//!
//! Types are read from `sit r ← <expr>` locals, so the tests pin the
//! expression's own type; rejections assert the structured `issue`.

use super::test_support::{self, entry_local_tys};
use crate::types::{Primitive, Type};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirConversionTarget, HirExpression, HirExpressionKind};
use radix_types::NumericWidth::{self, Inf};
use radix_types::TypeId;
use radix_types::numeric_width::numerus_integer_width;

const INF: &str = "sit inf x ← 3\nsit inf y ← 4";
const INF_AND_FRIENDS: &str =
    "sit inf x ← 3\nsit inf y ← 4\nsit u64 u ← 5\nsit i8 s ← 6\nsit u8 b ← 7";

fn analyze(decls: &str, expr: &str) -> test_support::AnalyzedFixture {
    let source = format!("incipit {{\n{decls}\nsit _ r ← {expr}\nnota r\n}}\n");
    test_support::analyze_ok_la(&source)
}

/// Integer width of `sit r ← <expr>`.
fn width_of(decls: &str, expr: &str) -> Option<NumericWidth> {
    let result = analyze(decls, expr);
    let ty = *entry_local_tys(&result).last().expect("locals");
    numerus_integer_width(&result.types, ty)
}

fn is_f64(decls: &str, expr: &str) -> bool {
    let result = analyze(decls, expr);
    let ty = *entry_local_tys(&result).last().expect("locals");
    matches!(result.types.get(ty), Type::Primitive(Primitive::Float))
}

fn assert_rejects(source: &str, expected: DiagnosticId) {
    test_support::assert_rejects_with_id_la(source, expected);
}

fn in_function(decls: &str, body: &str) -> String {
    format!("functio f({decls}) → signatus {{\n{body}\nredde 0\n}}\n")
}

// ---------------------------------------------------------------------------
// Ruling 34: literals of any size
// ---------------------------------------------------------------------------

const TWO_TO_64: &str = "18446744073709551616";

#[test]
fn a_literal_beyond_u64_is_accepted_in_an_inf_slot() {
    for literal in [
        TWO_TO_64,
        "0x10000000000000000",
        "0b1_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000_0000",
        "0o2000000000000000000000",
        "100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
    ] {
        test_support::assert_accepts_la(&format!(
            "incipit {{\nsit inf x ← {literal}\nnota x\n}}\n"
        ));
    }
}

#[test]
fn a_negated_big_literal_is_accepted_in_an_inf_slot() {
    test_support::assert_accepts_la(&format!(
        "incipit {{\nsit inf x ← -{TWO_TO_64}\nnota x\n}}\n"
    ));
}

#[test]
fn a_literal_beyond_u64_is_out_of_range_everywhere_else() {
    for slot in ["_ ", "signatus ", "u64 ", "i64 ", "u8 "] {
        assert_rejects(
            &format!("incipit {{\nsit {slot}x ← {TWO_TO_64}\nnota x\n}}\n"),
            DiagnosticId::IntLiteralOutOfRange,
        );
    }
    assert_rejects(
        &format!("incipit {{\nnota {TWO_TO_64}\n}}\n"),
        DiagnosticId::IntLiteralOutOfRange,
    );
}

#[test]
fn a_constant_expression_beyond_every_64_bit_type_is_out_of_range_unless_an_inf_takes_it() {
    assert_rejects(
        "incipit {\nnota 2 ⇐ 200\n}\n",
        DiagnosticId::IntLiteralOutOfRange,
    );
    assert_rejects(
        &format!("incipit {{\nsit _ x ← {TWO_TO_64} + 1\nnota x\n}}\n"),
        DiagnosticId::IntLiteralOutOfRange,
    );
    test_support::assert_accepts_la("incipit {\nsit inf x ← 2 ⇐ 200\nnota x\n}\n");
    test_support::assert_accepts_la(&format!(
        "incipit {{\nsit inf x ← {TWO_TO_64} + 1\nnota x\n}}\n"
    ));
    // A constant whose exact value fits is fine however it is spelled.
    test_support::assert_accepts_la(&format!(
        "incipit {{\nsit _ x ← {TWO_TO_64} - {TWO_TO_64}\nnota x\n}}\n"
    ));
}

#[test]
fn a_constant_beyond_u64_beside_a_bounded_operand_widens_to_u128() {
    assert_eq!(
        width_of("sit u8 b ← 1", &format!("b + {TWO_TO_64}")),
        Some(NumericWidth::UnsignedBits(128))
    );
}

#[test]
fn a_big_literal_beside_an_inf_operand_joins_by_exact_value() {
    assert_eq!(width_of(INF, &format!("x + {TWO_TO_64}")), Some(Inf));
    assert_eq!(width_of(INF, &format!("{TWO_TO_64} * x")), Some(Inf));
    assert_eq!(width_of(INF, &format!("x ∧ {TWO_TO_64}")), Some(Inf));
}

#[test]
fn a_big_literal_in_a_float_slot_follows_the_float_constant_rule() {
    // 2^64 is exactly an f64; 10^40 is not representable in f32's range.
    test_support::assert_accepts_la(&format!(
        "incipit {{\nsit f64 f ← {TWO_TO_64}\nnota f\n}}\n"
    ));
    assert_rejects(
        "incipit {\nsit f32 f ← 10000000000000000000000000000000000000000\nnota f\n}\n",
        DiagnosticId::FloatConstantOutOfRange,
    );
}

#[test]
fn a_big_literal_pattern_on_an_inf_subject_is_a_constant_pattern() {
    test_support::assert_accepts_la(&format!(
        "functio f(inf x) → signatus {{\nelige x {{\ncasu {TWO_TO_64} {{ redde 1 }}\nceterum {{ redde 0 }}\n}}\n}}\n"
    ));
    test_support::assert_accepts_la(
        "functio f(inf x) → signatus {\nelige x {\ncasu 5 { redde 1 }\nceterum { redde 0 }\n}\n}\n",
    );
}

// ---------------------------------------------------------------------------
// Ruling 35: a typed inf operand makes the result inf; bounded stays capped
// ---------------------------------------------------------------------------

#[test]
fn every_integer_operator_on_inf_types_as_inf() {
    for expr in [
        "x + y",
        "x - y",
        "x * y",
        "x / y",
        "x % y",
        "x ∧ y",
        "x ∨ y",
        "x ⊻ y",
        "x ⇐ 3",
        "x ⇒ 3",
        "x ⇐ y",
        "-x",
        "∼x",
        "x + 1",
        "1 + x",
        "x * x * x",
        "x.power(5)",
        "x.power(y)",
        "x.abs()",
    ] {
        assert_eq!(width_of(INF, expr), Some(Inf), "{expr}");
    }
}

#[test]
fn an_untyped_constant_beside_inf_and_any_bounded_width_joins_to_inf() {
    for expr in ["u + x", "x - u", "s * x", "b ⇐ x", "x ∧ u", "u - x"] {
        assert_eq!(width_of(INF_AND_FRIENDS, expr), Some(Inf), "{expr}");
    }
}

#[test]
fn true_division_of_inf_is_f64() {
    assert!(is_f64(INF, "x ÷ y"));
    assert!(is_f64(INF_AND_FRIENDS, "x ÷ b"));
}

#[test]
fn sum_of_a_list_of_inf_is_inf() {
    assert_eq!(
        width_of("sit inf x ← 3\nsit lista<inf> xs ← [x, x]", "xs.summa()"),
        Some(Inf)
    );
}

#[test]
fn branches_and_collections_of_inf_are_inf() {
    let decls = "sit inf x ← 3\nsit bivalens c ← verum";
    assert_eq!(width_of(decls, "c ✓ x ✗ 0"), Some(Inf));
    assert_eq!(width_of(decls, "c ✓ 0 ✗ x"), Some(Inf));
    let decls = "sit inf x ← 3\nsit u8 b ← 1\nsit bivalens c ← verum";
    assert_eq!(width_of(decls, "c ✓ b ✗ x"), Some(Inf));
    test_support::assert_accepts_la(
        "incipit {\nsit inf x ← 3\nsit u8 b ← 1\nsit lista<inf> xs ← [b, x, 7]\nnota xs\n}\n",
    );
}

#[test]
fn policy_words_and_inf_join_by_value() {
    let decls = "sit saturatus<u8> s ← 200\nsit modulus<u8> w ← 100\nsit inf x ← 300";
    for expr in ["s + x", "x - s", "w * x", "x ∧ s", "w ∨ x"] {
        assert_eq!(width_of(decls, expr), Some(Inf), "{expr}");
    }
}

#[test]
fn u64_arithmetic_widens_to_power_of_two_wide_widths() {
    let decls = "sit u64 a ← 7\nsit u64 b ← 5";
    assert_eq!(
        width_of(decls, "a - b"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a + b"),
        Some(NumericWidth::UnsignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a * b"),
        Some(NumericWidth::UnsignedBits(128))
    );
}

#[test]
fn a_bounded_operand_expression_widens_beyond_64_bits() {
    let decls = "sit i64 a ← 7";
    assert_eq!(
        width_of(decls, "a * a"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a + 1"),
        Some(NumericWidth::SignedBits(128))
    );
}

#[test]
fn u64_with_a_signed_operand_widens_to_i128_and_inf_still_works() {
    let decls = "sit u64 a ← 7\nsit i8 b ← -1";
    assert_eq!(
        width_of(decls, "a + b"),
        Some(NumericWidth::SignedBits(128))
    );
    test_support::assert_accepts_la(
        "functio f(u64 a, i8 b) → signatus {\nsit _ r ← (a ↦ inf) + b\nnota r\nredde 0 }\n",
    );
}

#[test]
fn inf_widens_into_nothing_implicitly_a_bounded_slot_takes_a_checked_narrowing() {
    // The implicit store of ruling 38: accepted, a trap at run time.
    test_support::assert_accepts_la("functio f(inf a) → u8 {\nsit u8 z ← a\nredde z\n}\n");
    test_support::assert_accepts_la("functio f(inf a) → signatus {\nredde a\n}\n");
    // Policy-word slots take the destination-keyed store: the implicit node
    // applies the slot's own wrap or clamp, and its target is the slot type,
    // as store_policy_test pins.
    for (slot, slot_ty) in [
        ("modulus<u8>", Type::ModularWord(NumericWidth::U8)),
        ("saturatus<u8>", Type::SaturatingWord(NumericWidth::U8)),
    ] {
        let source = format!("functio f(inf a) → signatus {{\nsit {slot} z ← a\nredde 0\n}}\n");
        let fixture = test_support::analyze_ok_la(&source);
        let hir = fixture.hir.as_ref().expect("hir");
        let mut stores = ImplicitStores::default();
        walk_program(&mut stores, hir);
        assert_eq!(stores.count, 1, "the store into {slot} carries its node");
        assert_eq!(
            *fixture.types.get(stores.targets[0]),
            slot_ty,
            "the store into {slot} targets the slot's type"
        );
    }
}

// ---------------------------------------------------------------------------
// Ruling 37: comparisons and equality
// ---------------------------------------------------------------------------

#[test]
fn inf_compares_by_value_against_every_numeric_family() {
    let decls = "sit inf x ← 3\nsit u64 u ← 5\nsit i64 i ← 5\nsit fractus f ← 1.5\nsit d64 d ← 1.5";
    for expr in [
        "x ≺ u",
        "u ≺ x",
        "x ≻ i",
        "x ≼ f",
        "f ≽ x",
        "x ≅ u",
        "x ≇ i",
        "x ≅ f",
        "x ≺ d",
        "d ≻ x",
        "x ≅ 5",
        "x ≺ 18446744073709551616",
    ] {
        test_support::assert_accepts_la(&format!("incipit {{\n{decls}\nnota {expr}\n}}\n"));
    }
}

#[test]
fn inf_integer_equality_compares_by_value() {
    test_support::assert_accepts_la("functio f(inf a, u64 b) → bivalens { redde a ≡ b }\n");
    test_support::assert_accepts_la("functio f(inf a, inf b) → bivalens { redde a ≡ b }\n");
    // An untyped constant compares by value.
    test_support::assert_accepts_la("functio f(inf a) → bivalens { redde a ≡ 5 }\n");
    test_support::assert_accepts_la(&format!(
        "functio f(inf a) → bivalens {{ redde a ≡ {TWO_TO_64} }}\n"
    ));
}

// ---------------------------------------------------------------------------
// Ruling 38: stores
// ---------------------------------------------------------------------------

#[test]
fn an_inf_store_into_a_bounded_slot_is_an_implicit_checked_narrowing() {
    let source = "functio f(inf a) → u8 {\nsit u8 z ← a\nredde z\n}\n";
    let fixture = test_support::analyze_ok_la(source);
    let hir = fixture.hir.as_ref().expect("hir");
    let mut stores = ImplicitStores::default();
    walk_program(&mut stores, hir);
    assert_eq!(
        stores.count, 1,
        "one implicit store node carries the narrowing"
    );
    // Into an inf slot there is nothing to check, so no node.
    let total = test_support::analyze_ok_la(
        "functio f(u64 a, u64 b) → inf {\nsit inf d ← a - b\nredde d\n}\n",
    );
    let mut none = ImplicitStores::default();
    walk_program(&mut none, total.hir.as_ref().expect("hir"));
    assert_eq!(none.count, 0, "a store into inf is total");
}

#[derive(Default)]
struct ImplicitStores {
    count: usize,
    targets: Vec<TypeId>,
}

impl HirVisitor for ImplicitStores {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } = &expr.kind
        {
            self.count += 1;
            self.targets.push(*target);
        }
        walk_expr(self, expr);
    }
}

#[test]
fn a_constant_into_a_word_slot_beyond_u64_follows_the_slot_policy() {
    test_support::assert_accepts_la(&format!(
        "incipit {{\nsit saturatus<u8> s ← 2 ⇐ 200\nsit modulus<u8> w ← {TWO_TO_64} + 5\nnota s\nnota w\n}}\n"
    ));
}

#[test]
fn a_constant_expression_beyond_a_bounded_trapping_slot_is_a_compile_error() {
    assert_rejects(
        "incipit {\nsit u8 x ← 2 ⇐ 200\nnota x\n}\n",
        DiagnosticId::StoreConstantOutOfRange,
    );
}

// ---------------------------------------------------------------------------
// Ruling 40/41: conversion rows and design note
// ---------------------------------------------------------------------------

fn conversion(param: &str, target: &str, expr: &str) -> String {
    format!("functio f({param}) → {target} {{\nredde {expr}\n}}\n")
}

#[test]
fn a_bounded_integer_converts_into_inf_and_never_fails() {
    for source in ["u8", "i64", "u64", "modulus<u16>", "saturatus<i32>"] {
        test_support::assert_accepts_la(&conversion(&format!("{source} a"), "inf", "a ↦ inf"));
    }
}

#[test]
fn inf_into_a_bounded_trapping_integer_is_failable() {
    for target in ["u8", "i64", "u64", "signatus"] {
        assert_rejects(
            &conversion("inf a", target, &format!("a ↦ {target}")),
            DiagnosticId::FailableConversionRequiresHandler,
        );
        test_support::assert_accepts_la(&conversion("inf a", target, &format!("a ↦ {target} ⊥ 0")));
    }
    // `main` is exempt: an unhandled failure there panics.
    test_support::assert_accepts_la("incipit {\nsit inf x ← 300\nnota x ↦ u8\n}\n");
}

#[test]
fn inf_into_a_policy_word_reduces_or_clamps_and_cannot_fail() {
    test_support::assert_accepts_la(&conversion("inf a", "modulus<u8>", "a ↦ modulus<u8>"));
    test_support::assert_accepts_la(&conversion("inf a", "saturatus<u8>", "a ↦ saturatus<u8>"));
}

#[test]
fn inf_into_a_float_never_fails() {
    for target in ["f16", "f32", "fractus"] {
        test_support::assert_accepts_la(&conversion("inf a", target, &format!("a ↦ {target}")));
    }
}

#[test]
fn a_float_into_inf_fails_only_at_nan_and_infinity() {
    assert_rejects(
        &conversion("fractus a", "inf", "a ↦ inf via trunc"),
        DiagnosticId::FailableConversionRequiresHandler,
    );
    test_support::assert_accepts_la(&conversion("fractus a", "inf", "a ↦ inf via trunc ⊥ 0"));
    // A finite constant is proven.
    test_support::assert_accepts_la(&conversion("signatus a", "inf", "3.5 ↦ inf via trunc"));
    assert_rejects(
        &conversion("signatus a", "inf", "∞ ↦ inf via trunc"),
        DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn d64_into_inf_never_fails_and_inf_into_d64_is_checked() {
    test_support::assert_accepts_la(&conversion("d64 a", "inf", "a ↦ inf via half_even"));
    assert_rejects(
        &conversion("inf a", "d64", "a ↦ d64"),
        DiagnosticId::FailableConversionRequiresHandler,
    );
    test_support::assert_accepts_la(&conversion("inf a", "d64", "a ↦ d64 ⊥ 0"));
    test_support::assert_accepts_la(&conversion("signatus a", "d64", "5 ↦ d64"));
}

#[test]
fn text_into_inf_is_failable_and_inf_into_text_is_total() {
    assert_rejects(
        &conversion("textus a", "inf", "a ↦ inf"),
        DiagnosticId::FailableConversionRequiresHandler,
    );
    test_support::assert_accepts_la(&conversion("textus a", "inf", "a ↦ inf ⊥ 0"));
    test_support::assert_accepts_la(&conversion("inf a", "textus", "a ↦ textus"));
}

#[test]
fn inf_packs_into_ascii_digits_through_a_radix_hint() {
    test_support::assert_accepts_la(&conversion(
        "inf a",
        "ascii<magnitudo 40>",
        "a ↦ ascii<magnitudo 40> via hex ⊥ 'x'",
    ));
}

#[test]
fn inf_converts_to_and_from_bytes_through_an_endian_hint() {
    test_support::assert_accepts_la(&conversion("lista<b8> a", "inf", "a ↦ inf via be"));
    test_support::assert_accepts_la(&conversion("lista<b8> a", "inf", "a ↦ inf via le"));
    test_support::assert_accepts_la(&conversion("inf a", "lista<b8>", "a ↦ lista<b8> via be"));
    // Without an endian hint there is no meaning, exactly as for every width.
    assert_rejects(
        &conversion("inf a", "lista<b8>", "a ↦ lista<b8>"),
        DiagnosticId::NumericToBytesUnspecified,
    );
    assert_rejects(
        &conversion("lista<b8> a", "inf", "a ↦ inf"),
        DiagnosticId::BytesToIntUnspecified,
    );
    // A bounded width still has no byte encoding.
    assert_rejects(
        &conversion("u32 a", "lista<b8>", "a ↦ lista<b8> via be"),
        DiagnosticId::NumericToBytesUnspecified,
    );
}

#[test]
fn inf_and_value_convert_both_ways() {
    test_support::assert_accepts_la(&conversion("inf a", "valor", "a ↦ valor"));
    test_support::assert_accepts_la(&conversion("valor a", "inf", "a ↦ inf ⊥ 0"));
}

#[test]
fn inf_has_no_bits_view() {
    assert_rejects(
        &conversion("inf a", "b32", "a ↦ b32"),
        DiagnosticId::BitsConversionWidthMismatch,
    );
    assert_rejects(
        &conversion("b64 a", "inf", "a ↦ inf"),
        DiagnosticId::BitsConversionWidthMismatch,
    );
}

#[test]
fn a_fact_ascription_widens_into_inf_and_holds_any_constant() {
    test_support::assert_accepts_la(&conversion("u8 a", "inf", "a ∷ inf"));
    test_support::assert_accepts_la(&conversion("u64 a", "inf", "a ∷ inf"));
    test_support::assert_accepts_la(&conversion("signatus a", "inf", "5 ∷ inf"));
    assert_rejects(
        &conversion("inf a", "u64", "a ∷ u64"),
        DiagnosticId::NumericAscriptionRequiresConversion,
    );
}

#[test]
fn a_conversion_into_a_float_of_a_constant_beyond_its_range_is_a_compile_error() {
    // Ruling 20 for constants of any size: 10^40 is beyond f32, exact in f64.
    assert_rejects(
        "incipit {\nsit f32 f ← 10000000000000000000000000000000000000000 ↦ f32\nnota f\n}\n",
        DiagnosticId::FloatConstantOutOfRange,
    );
}

// ---------------------------------------------------------------------------
// Value flow and unrelated code keep working
// ---------------------------------------------------------------------------

#[test]
fn shift_and_potentia_counts_follow_the_existing_negative_rules_on_inf() {
    assert_rejects(
        &in_function("inf a", "sit _ r ← a ⇐ -1"),
        DiagnosticId::ShiftCountNegative,
    );
    assert_rejects(
        &in_function("inf a", "sit _ r ← a.power(-1)"),
        DiagnosticId::PowerExponentNegative,
    );
}

// ---------------------------------------------------------------------------
// Constants beside inf, float retyping, discerne patterns
// ---------------------------------------------------------------------------

#[test]
fn a_constant_of_any_sign_and_size_beside_inf_joins_by_exact_value() {
    for constant in [
        "9223372036854775808",
        "-9223372036854775809",
        "-18446744073709551616",
        "(2 ⇐ 100)",
    ] {
        assert_eq!(
            width_of(INF, &format!("x + {constant}")),
            Some(Inf),
            "{constant}"
        );
        assert_eq!(
            width_of(INF, &format!("{constant} - y")),
            Some(Inf),
            "{constant}"
        );
    }
}

#[derive(Default)]
struct BigLiterals {
    big: usize,
    floats: usize,
    digits: Vec<String>,
}

impl HirVisitor for BigLiterals {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(text)) => {
                self.big += 1;
                self.digits.push(text.to_string());
            }
            HirExpressionKind::Literal(
                radix_hir::HirLiteral::Float(_) | radix_hir::HirLiteral::FloatText { .. },
            ) => self.floats += 1,
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn literals_of(source: &str) -> BigLiterals {
    let fixture = test_support::analyze_ok_la(source);
    let hir = fixture.hir.as_ref().expect("hir");
    let mut literals = BigLiterals::default();
    walk_program(&mut literals, hir);
    literals
}

#[test]
fn a_big_literal_in_a_float_slot_becomes_a_float_constant() {
    let literals = literals_of(&format!(
        "incipit {{\nsit f64 f ← {TWO_TO_64}\nnota f\n}}\n"
    ));
    assert_eq!(literals.big, 0, "no integer literal carries a float type");
    assert_eq!(literals.floats, 1);
}

#[test]
fn a_big_literal_normalises_to_canonical_decimal_in_hir() {
    let literals = literals_of("incipit {\nsit inf x ← 0x10000000000000000\nnota x\n}\n");
    assert_eq!(literals.digits, vec![TWO_TO_64.to_owned()]);
}

#[test]
fn a_big_literal_pattern_on_an_inf_subject_match_is_accepted() {
    test_support::assert_accepts_la(&format!(
        "functio f(inf x) → signatus {{\nelige x {{\ncasu {TWO_TO_64} ergo redde 1\ncasu -{TWO_TO_64} ergo redde 2\nceterum ergo redde 0\n}}\n}}\n"
    ));
}
