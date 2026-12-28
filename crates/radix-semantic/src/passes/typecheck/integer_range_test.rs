//! d11-6 U3: range typing of trapping integer expressions, untyped integer
//! constants, and number-family crossing (rulings 8, 12, 13, 16, 19, 20, 21).
//!
//! Types are read from `sit r ← <expr>` locals, so the tests pin the
//! expression's own type and never the store rule (U4).

use super::test_support::{self, entry_local_tys};
use crate::types::{Primitive, Type};
use radix_types::NumericWidth::{self, I8, I16, I32, I64, U8, U16, U64};
use radix_types::numeric_width::numerus_integer_width;

/// Analyze an `incipit` whose last local is `sit r ← <expr>` and return
/// that local's integer width.
fn width_of(decls: &str, expr: &str) -> Option<NumericWidth> {
    let source = format!("incipit {{\n{decls}\nsit _ r ← {expr}\n}}\n");
    let result = test_support::analyze_ok_la(&source);
    let tys = entry_local_tys(&result);
    let ty = *tys.last().expect("locals");
    numerus_integer_width(&result.types, ty)
}

/// Analyze an `incipit` for a specific target and return the last local's integer width.
fn width_of_for_target(
    target: radix_target::Target,
    decls: &str,
    expr: &str,
) -> Option<NumericWidth> {
    let source = format!("incipit {{\n{decls}\nsit _ r ← {expr}\n}}\n");
    let result = test_support::analyze_source_for_target_la(&source, target);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
    let tys = entry_local_tys(&result);
    let ty = *tys.last().expect("locals");
    numerus_integer_width(&result.types, ty)
}

const U8S: &str = "sit u8 a ← 200\nsit u8 b ← 100";
const I8S: &str = "sit i8 a ← 100\nsit i8 b ← 100";

#[test]
fn computed_matrix_index_preserves_widened_integer_width() {
    let decls = "sit signatus i ← 1\nsit signatus k ← 32\nsit signatus q ← 2";
    assert_eq!(width_of(decls, "i"), Some(I64));
    assert_eq!(
        width_of(decls, "i * k"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "i * k + q"),
        Some(NumericWidth::SignedBits(128))
    );
}

#[test]
fn u8_table_types() {
    assert_eq!(width_of(U8S, "a + b"), Some(U16));
    assert_eq!(width_of(U8S, "a * b"), Some(U16));
    assert_eq!(width_of(U8S, "a - b"), Some(I16));
    assert_eq!(width_of(U8S, "a / b"), Some(U8));
    assert_eq!(width_of(U8S, "a % b"), Some(U8));
    assert_eq!(width_of(U8S, "-a"), Some(I16));
    assert_eq!(width_of(U8S, "∼a"), Some(I16));
    assert_eq!(width_of(U8S, "a ∧ b"), Some(U8));
    assert_eq!(width_of(U8S, "a ∨ b"), Some(U8));
    assert_eq!(width_of(U8S, "a ⊻ b"), Some(U8));
    assert_eq!(width_of(U8S, "a ⇒ 2"), Some(U8));
    assert_eq!(width_of(U8S, "a ⇐ 4"), Some(U16));
}

#[test]
fn constants_take_part_by_value() {
    assert_eq!(width_of(U8S, "a + 1"), Some(U16));
    assert_eq!(width_of(U8S, "a ∧ 255"), Some(U8));
    assert_eq!(width_of(U8S, "a % 10"), Some(U8));
    assert_eq!(width_of(U8S, "1000 - a"), Some(U16));
    assert_eq!(width_of(U8S, "a - 1000"), Some(I16));
    assert_eq!(width_of(I8S, "a + 1"), Some(I16));
}

#[test]
fn mixed_widths_join_by_range_not_by_identity() {
    let decls = "sit u8 a ← 1\nsit i16 b ← 1";
    assert_eq!(width_of(decls, "a + b"), Some(I32));
    let decls = "sit i32 a ← 1\nsit i64 b ← 1";
    assert_eq!(
        width_of(decls, "a + b"),
        Some(NumericWidth::SignedBits(128))
    );
}

#[test]
fn wide_widening_past_64_bits_keeps_the_sign() {
    let decls = "sit u64 a ← 1\nsit u64 b ← 1";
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
    assert_eq!(
        width_of(decls, "a + 1"),
        Some(NumericWidth::UnsignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a - 1"),
        Some(NumericWidth::SignedBits(128))
    );
    let decls = "sit u32 a ← 1\nsit u32 b ← 1";
    assert_eq!(width_of(decls, "a - b"), Some(I64));
}

#[test]
fn untyped_constants_default_to_int() {
    let ten = width_of("", "10 - 100");
    assert_eq!(ten, Some(I64));
    let result = test_support::analyze_ok_la("incipit {\nsit _ d ← 10 - 100\n}\n");
    let ty = entry_local_tys(&result)[0];
    assert!(matches!(
        result.types.get(ty),
        Type::Primitive(Primitive::Int)
    ));
    assert_eq!(width_of("", "7 / 2"), Some(I64));
    assert_eq!(width_of("", "1 ⇐ 4"), Some(I64));
}

#[test]
fn integer_constant_slot_takes_its_type() {
    let result = test_support::analyze_ok_la("incipit {\nsit u8 d ← 10 + 20\n}\n");
    let ty = entry_local_tys(&result)[0];
    assert_eq!(numerus_integer_width(&result.types, ty), Some(U8));
}

#[test]
fn collection_literal_of_constants_is_list_of_int() {
    let result = test_support::analyze_ok_la("incipit {\nsit _ xs ← [1, 2, 3]\n}\n");
    let ty = entry_local_tys(&result)[0];
    let (Type::Array(elem) | Type::BoundedArray { element: elem, .. }) = result.types.get(ty)
    else {
        panic!("expected lista, got {:?}", result.types.get(ty));
    };
    assert!(matches!(
        result.types.get(*elem),
        Type::Primitive(Primitive::Int)
    ));
}

#[test]
fn branch_join_is_the_smallest_type_holding_both() {
    let decls = "sit u8 a ← 1\nsit i8 b ← 1\nsit bivalens c ← verum";
    assert_eq!(width_of(decls, "c ✓ a ✗ b"), Some(I16));
}

#[test]
fn u64_with_signed_typed_operand_widens_to_i128() {
    let decls = "sit u64 a ← 10\nsit i32 b ← -1";
    assert_eq!(
        width_of(decls, "a + b"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a - b"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a * b"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a / b"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(width_of(decls, "a % b"), Some(NumericWidth::I32));
    let decls64 = "sit i64 a ← -1\nsit u64 b ← 10";
    assert_eq!(
        width_of(decls64, "a + b"),
        Some(NumericWidth::SignedBits(128))
    );
}

#[test]
fn u64_with_signed_bitwise_operand_widens_losslessly() {
    let decls = "sit u64 a ← 10\nsit i32 b ← -1";
    assert_eq!(width_of(decls, "a ∧ b"), Some(U64));
    for op in ["∨", "⊻"] {
        assert_eq!(
            width_of(decls, &format!("a {op} b")),
            Some(NumericWidth::SignedBits(128))
        );
    }
    let mod_decls = "sit modulus<u64> a ← 10\nsit i32 b ← -1";
    for op in ["∧", "∨", "⊻"] {
        test_support::assert_analysis_accepts_la(&format!(
            "incipit {{\n{mod_decls}\nsit _ r ← a {op} b\n}}\n"
        ));
    }
}

#[test]
fn u64_range_endpoint_beside_signed_typed_endpoint_joins_to_i128() {
    for (a, b) in [("u64 a", "signatus b"), ("i32 a", "u64 b")] {
        test_support::assert_analysis_accepts_la(&format!(
            "functio f({a}, {b}) {{\n    sit _ r ← a‥b\n}}\n"
        ));
    }
    test_support::assert_analysis_accepts_la("functio f(u64 a) {\n    sit _ r ← 0‥a\n}\n");
}

#[test]
fn modular_and_saturating_words_land_plain_in_inferred_slots() {
    // Ruling 51: `let _` drops store policy and keeps the range-rule plain type.
    let decls = "sit modulus<u8> a ← 200\nsit modulus<u8> b ← 100";
    let source = format!("incipit {{\n{decls}\nsit _ r ← a + b\n}}\n");
    let result = test_support::analyze_ok_la(&source);
    let ty = *entry_local_tys(&result).last().unwrap();
    assert!(matches!(
        result.types.get(ty),
        Type::SizedNumeric(Primitive::Int, U16)
    ));
    let decls = "sit saturatus<u8> a ← 200\nsit saturatus<u8> b ← 100";
    let source = format!("incipit {{\n{decls}\nsit _ r ← a + b\n}}\n");
    let result = test_support::analyze_ok_la(&source);
    let ty = *entry_local_tys(&result).last().unwrap();
    assert!(matches!(
        result.types.get(ty),
        Type::SizedNumeric(Primitive::Int, U16)
    ));
}

#[test]
fn signed_negation_grows() {
    assert_eq!(width_of(I8S, "-a"), Some(I16));
    let decls = "sit i64 a ← 1";
    assert_eq!(width_of(decls, "-a"), Some(NumericWidth::SignedBits(128)));
    assert_eq!(width_of(U8S, "a + b + a"), Some(U16));
}

#[test]
fn integer_widths_beyond_i8_are_reachable() {
    let decls = "sit i8 a ← 1\nsit i8 b ← 1";
    assert_eq!(width_of(decls, "a * b"), Some(I16));
    assert_eq!(width_of(decls, "a / b"), Some(I16));
    assert_eq!(width_of("", "-1"), Some(I64));
    assert_ne!(I8, U8);
}

#[test]
fn failable_value_twins_type_by_range_like_their_operators() {
    // `divisa`/`sinistrata` stay failable method calls (no `HirBinOp` twin),
    // so their result keeps the receiver's width unless refined here; the
    // widened type is what makes a narrow store take its checked node.
    assert_eq!(width_of(U8S, "a.divisa(b)"), Some(U8));
    assert_eq!(width_of(U8S, "a.divisa(2)"), Some(U8));
    assert_eq!(width_of(U8S, "a.sinistrata(1)"), Some(U16));
    assert_eq!(
        width_of(U8S, "a.sinistrata(b)"),
        Some(NumericWidth::UnsignedBits(512))
    );
    let decls = "sit i8 a ← 100\nsit i8 b ← 3";
    assert_eq!(width_of(decls, "a.divisa(b)"), Some(I16));
    assert_eq!(width_of(decls, "a.divisa(-1)"), Some(I16));
    assert_eq!(width_of(decls, "a.sinistrata(1)"), Some(I16));
    assert_eq!(width_of(decls, "a.sinistrata(20)"), Some(I32));
    let decls = "sit i32 a ← 100000\nsit i32 b ← 3";
    assert_eq!(width_of(decls, "a.sinistrata(20)"), Some(I64));
    assert_eq!(width_of(decls, "a.divisa(b)"), Some(I64));
    // 64-bit widths now widen to 128-bit power-of-two containers; unbounded stays inf.
    let decls = "sit i64 a ← 1\nsit i64 b ← 1";
    assert_eq!(
        width_of(decls, "a.divisa(b)"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(decls, "a.sinistrata(20)"),
        Some(NumericWidth::SignedBits(128))
    );
    let decls = "sit inf a ← 1\nsit inf b ← 1";
    assert_eq!(width_of(decls, "a.divisa(b)"), Some(NumericWidth::Inf));
    assert_eq!(width_of(decls, "a.sinistrata(2)"), Some(NumericWidth::Inf));
    // Ruling 51: an inferred `let _` slot strips the policy word to its plain width.
    let decls = "sit modulus<u8> a ← 200\nsit modulus<u8> b ← 100";
    let source = format!("incipit {{\n{decls}\nsit _ r ← a.divisa(b)\n}}\n");
    let result = test_support::analyze_ok_la(&source);
    let ty = *entry_local_tys(&result).last().expect("locals");
    assert!(matches!(
        result.types.get(ty),
        Type::SizedNumeric(Primitive::Int, U8)
    ));
}

#[test]
fn annotated_range_checks_widened_arithmetic_endpoints() {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_hir::{HirExpression, HirExpressionKind, HirStoreKind};

    #[derive(Default)]
    struct EndpointStores(usize);
    impl HirVisitor for EndpointStores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Conversion { implicit: Some(site), .. }
                if site.kind == HirStoreKind::Element)
            {
                self.0 += 1;
            }
            walk_expr(self, expr);
        }
    }
    let fixture = test_support::analyze_ok_la(
        "functio f(signatus lo, signatus hi) → intervallum<signatus> {\n    redde lo … hi - 1\n}\n",
    );
    let mut stores = EndpointStores::default();
    walk_program(&mut stores, fixture.hir.as_ref().unwrap());
    assert_eq!(stores.0, 1, "the widened end needs a checked store");
    test_support::assert_analysis_rejects_with_id_la(
        "incipit { sit intervallum<u8> r ← 0 … 256 }",
        radix_diagnostics::DiagnosticId::StoreConstantOutOfRange,
    );
    test_support::assert_analysis_rejects_with_id_la(
        "incipit { sit intervallum<signatus> r ← 0 … 1.0 }",
        radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn range_endpoints_join_like_a_binary_pair() {
    // An untyped constant joins the typed endpoint by value (ruling 12).
    for source in [
        "functio p(u8 x) {\n    itera ab 0‥(x + x - 398) sit i {\n        nota i\n    }\n}\n",
        "functio p(u8 x) {\n    itera ab 0‥x sit i {\n        nota i\n    }\n}\n",
        "functio p(u8 x) {\n    itera ab (x + x - 398)‥3 sit i {\n        nota i\n    }\n}\n",
        "functio p(u8 x) {\n    itera ab x‥(x + x) sit i {\n        nota i\n    }\n}\n",
    ] {
        test_support::assert_analysis_accepts_la(source);
    }
    // A family crossing is still an error.
    test_support::assert_analysis_rejects_with_id_la(
        "functio p(u8 x, fractus f) {\n    itera ab 0‥f sit i {\n        nota i\n    }\n}\n",
        radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
    );
}

#[test]
fn word_mutator_comparisons_reject_vacuum() {
    for family in ["saturatus", "modulus"] {
        for method in ["sinistra", "dextra", "divida", "modula"] {
            for (expr, expected) in [
                (
                    format!("a.{method}(1) ≺ a"),
                    radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                ),
                (
                    format!("a.{method}(1) ≡ a"),
                    radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
                ),
                (
                    format!("a.{method}(1) ≺ a.dextra(1)"),
                    radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                ),
                (
                    format!("a.{method}(1) ≡ a.dextra(1)"),
                    radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
                ),
                (
                    format!("(a.{method}(1) ⊥ a.dextra(1)) ≺ a"),
                    radix_diagnostics::DiagnosticId::SemanticNumericOperandsRequired011,
                ),
            ] {
                let source = format!(
                    "functio f() → bivalens ⇥ textus {{\nvaria {family}<u8> a ← 10\nredde {expr}\n}}\n"
                );
                test_support::assert_rejects_with_id_la(&source, expected);
            }
        }
    }
}

#[test]
fn word_value_method_comparisons_remain_valid() {
    for family in ["saturatus", "modulus"] {
        for expr in [
            "(a.sinistrata(1) ⊥ 0) ≺ a",
            "(a.dextrata(1) ⊥ 0) ≺ a",
            "(a.divisa(2) ⊥ 0) ≡ a",
            "(a.modulata(2) ⊥ 0) ≡ a",
            "(a.power(2) ⊥ 0) ≡ a",
        ] {
            let source =
                format!("functio f() → bivalens {{\nsit {family}<u8> a ← 10\nredde {expr}\n}}\n");
            test_support::assert_accepts_la(&source);
        }
    }
}

#[test]
fn runtime_left_shift_widens_without_under_approximating() {
    assert_eq!(
        width_of("varia u8 sh ← 128\n", "1 ⇐ sh"),
        Some(NumericWidth::UnsignedBits(256))
    );
    assert_eq!(
        width_of("varia u8 a ← 1\nvaria u8 sh ← 128\n", "a ⇐ sh"),
        Some(NumericWidth::UnsignedBits(512))
    );
    assert_eq!(
        width_of("varia u16 sh ← 128\n", "1 ⇐ sh"),
        Some(NumericWidth::Inf)
    );
    assert_eq!(
        width_of("varia signatus sh ← 128\n", "1 ⇐ sh"),
        Some(NumericWidth::Inf)
    );
}

#[test]
fn wide_mul_and_constant_power_past_the_bit_cap_widen_to_inf() {
    // `insignatus[32768] * insignatus[32768]` is a 65536-bit exact product: `inf`.
    assert_eq!(
        width_of(
            "sit insignatus[32768] a ← 1\nsit insignatus[32768] b ← 1",
            "a * b"
        ),
        Some(NumericWidth::Inf)
    );
    // `insignatus[32769] * insignatus[32769]` used to cap at 65535 bits and
    // truncate modulo `2^65535`; it widens to unbounded `inf` instead.
    assert_eq!(
        width_of(
            "sit insignatus[32769] a ← 1\nsit insignatus[32769] b ← 1",
            "a * b"
        ),
        Some(NumericWidth::Inf)
    );
    assert_eq!(
        width_of(
            "sit signatus[32769] a ← 1\nsit signatus[32769] b ← 1",
            "a * b"
        ),
        Some(NumericWidth::Inf)
    );
    // `insignatus[1024].power(100)` needs 102400 bits: `inf`, not 65535 bits.
    assert_eq!(
        width_of("sit insignatus[1024] a ← 2", "a.power(100)"),
        Some(NumericWidth::Inf)
    );
    // In-cap neighbors keep exact widths (1024·2 bits and 128·2 bits).
    assert_eq!(
        width_of("sit insignatus[1024] a ← 2", "a.power(2)"),
        Some(NumericWidth::UnsignedBits(2048))
    );
    assert_eq!(
        width_of("sit u64 a ← 1\nsit u64 b ← 1", "a * b"),
        Some(NumericWidth::UnsignedBits(128))
    );
}

#[test]
fn range_product_accumulator_covers_all_terms() {
    // Each term fits i128, but their product needs 193 signed bits.
    assert_eq!(
        width_of("sit signatus k ← 2", "9223372036854775807 * (k + 1)"),
        Some(NumericWidth::SignedBits(128))
    );
    assert_eq!(
        width_of(
            "",
            "reducta via factum usque 2 sit k { redde 9223372036854775807 * (k + 1) }"
        ),
        Some(NumericWidth::SignedBits(256))
    );
    // Three small terms and a single large term still fit the term carrier.
    for expr in [
        "reducta via factum usque 2 sit k { redde 3 * (k + 1) }",
        "reducta via factum usque 0 sit k { redde 9223372036854775807 * (k + 1) }",
    ] {
        assert_eq!(width_of("", expr), Some(NumericWidth::SignedBits(128)));
    }
    assert_eq!(
        width_of(
            "sit signatus max ← 9223372036854775807",
            "reducta via factum usque 1 sit k { redde max }"
        ),
        Some(I64)
    );
}

#[test]
fn exact_host_intervals_prevent_exponential_widening() {
    use radix_target::Target;

    let decls = "sit signatus a ← 1\nsit signatus b ← 2\nsit signatus c ← 3\nsit signatus d ← 4\nsit signatus acc ← 0\nsit signatus i ← 0";
    for target in [Target::MirClif, Target::HirFaber, Target::HirRust] {
        // Issue #2512 reproducers fit strictly inside signed 128 bits.
        assert_eq!(
            width_of_for_target(target, decls, "a * 3 + b * 5 - c + d"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "acc + i * 3"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "acc + i + 1"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "i * 2 + 1"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        // Immutable inferred wide locals preserve their exact initializer interval.
        assert_eq!(
            width_of_for_target(
                target,
                &format!("{decls}\nsit _ t ← a * 3"),
                "t + b * 5 - c + d"
            ),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        // True mathematical intervals past 128 bits still widen beyond i128.
        assert_eq!(
            width_of_for_target(target, decls, "a * b * c"),
            Some(NumericWidth::SignedBits(256)),
            "target={target:?}"
        );
        // No legacy u128 -> i128 coercion on NativeAndWide / All / UpTo128AndInferredWide.
        let u64s = "sit u64 x ← 1\nsit u64 y ← 2\nsit u64 z ← 3";
        assert_eq!(
            width_of_for_target(target, u64s, "x + y"),
            Some(NumericWidth::UnsignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, u64s, "x + y + z"),
            Some(NumericWidth::UnsignedBits(128)),
            "target={target:?}"
        );
    }
}

#[test]
fn exact_host_intervals_propagate_through_unary_bitwise_and_methods() {
    use radix_target::Target;

    let decls = "sit signatus a ← 1\nsit signatus b ← 2";
    for target in [Target::MirClif, Target::HirRust] {
        assert_eq!(
            width_of_for_target(target, decls, "-(a * 3) + b"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(∼(a * 3)) + 1"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3).abs() + b"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3).divisa(2) + b"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3).sinistrata(1) + b"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3) ⇐ 1"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3) ∧ 255"),
            Some(U8),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "(a * 3) ⇒ 4"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
        assert_eq!(
            width_of_for_target(target, decls, "a.power(2) + b"),
            Some(NumericWidth::SignedBits(128)),
            "target={target:?}"
        );
    }
}
