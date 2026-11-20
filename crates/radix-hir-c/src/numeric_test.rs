//! Pinned-output tests for the integer methods and the bitwise operators.

use crate::test_support::{emitted, rejected_construct, run_c};

#[test]
fn bitwise_operators_use_the_exact_helpers() {
    let code = emitted(
        "main {\n    mut int a ← 12\n    mut int b ← 10\n    print a ∧ b\n    print a ∨ b\n    print a ⊻ b\n    print ¬ a\n}",
    );
    for call in [
        "faber_bit_and(l_a, l_b)",
        "faber_bit_or(l_a, l_b)",
        "faber_bit_xor(l_a, l_b)",
        "faber_bit_not(l_a)",
    ] {
        assert!(code.contains(call), "{call:?} missing in {code}");
    }
}

#[test]
fn shifts_use_the_exact_helpers() {
    let code = emitted(
        "main {\n    mut int a ← 12\n    mut int n ← 2\n    print a ⇐ n\n    print a ⇒ n\n}",
    );
    for call in ["faber_shl(l_a, l_n)", "faber_shr(l_a, l_n)"] {
        assert!(code.contains(call), "{call:?} missing in {code}");
    }
}

#[test]
fn bitwise_constant_folds_with_the_cap() {
    let code =
        emitted("main {\n    print 0b1010 ∧ 0b1100\n    print 1 ⇐ 4\n    print 0 - 1 ⇒ 200\n}");
    assert!(code.contains("INT64_C(8)"), "{code}");
    assert!(code.contains("INT64_C(16)"), "{code}");
    // A right shift past the width fills with the sign, not by truncating.
    assert!(code.contains("-INT64_C(1)"), "{code}");
}

// `shift-unmasked.fab` establishes that counts are not masked. A nonzero
// left shift past the exact-integer cap instead faults at run time with
// `numerus overflow`; the emitter must retain the helper call.
#[test]
fn overflowing_constant_shift_reaches_the_runtime_helper() {
    let code =
        emitted("main {\n    let int one ← 1\n    let int count ← 127\n    print one ⇐ count\n}");
    assert!(code.contains("faber_shl("), "{code}");
}

// The complement is a constant fold too. `¬u64::MAX` falls below the exact
// carrier cap, so it follows the same runner `numerus overflow` path as the
// `max * max` oracle rather than being an emission-time refusal.
#[test]
fn out_of_cap_constant_complement_reaches_the_runtime_helper() {
    let code = emitted("main {\n    let u64 full ← 18446744073709551615\n    print ¬ full\n}");
    assert!(code.contains("faber_bit_not("), "{code}");
}

#[test]
fn integer_methods_use_the_exact_helpers() {
    let code = emitted(
        "main {\n    mut int a ← 0 - 7\n    print a.abs()\n    print a.sign()\n    print a.minimum(3)\n    print a.maximum(3)\n    print a.power(2)\n}",
    );
    for call in [
        "faber_abs(l_a)",
        "faber_sign(l_a)",
        "faber_min_i128(l_a, INT64_C(3))",
        "faber_max_i128(l_a, INT64_C(3))",
        "faber_pow(l_a, INT64_C(2))",
    ] {
        assert!(code.contains(call), "{call:?} missing in {code}");
    }
}

#[test]
fn decimal_numeric_methods_are_declined_by_name() {
    assert_eq!(
        rejected_construct(
            "decimal-method.fab",
            "main {\n    let d64 amount ← 1.5\n    print amount.minimum(2.0)\n}",
        ),
        "decimal numeric method"
    );
}

#[test]
fn decimal_formatting_is_declined_by_name() {
    assert_eq!(
        rejected_construct(
            "decimal-format.fab",
            "main {\n    let d64 amount ← 1.5\n    print amount ¶ \".2\"\n}",
        ),
        "decimal format operator"
    );
}

#[test]
fn float_power_uses_libm_pow() {
    let code = emitted("main {\n    mut float a ← 2.0\n    print a.power(3.0)\n}");
    assert!(code.contains("faber_pow_f64(l_a, 3.0)"), "{code}");
}

#[test]
fn fuzzy_equality_uses_the_tolerance_helper() {
    let code = emitted(
        "main {\n    mut int a ← 5\n    mut int b ← 5\n    print a ≈ b\n    print a ≉ b\n    mut float x ← 1.0\n    print x ≈ x\n}",
    );
    assert!(code.contains("faber_approx_int(l_a, l_b)"), "{code}");
    assert!(code.contains("(!faber_approx_int(l_a, l_b))"), "{code}");
    assert!(code.contains("faber_approx_f64(l_x, l_x)"), "{code}");
}

#[test]
fn value_equality_crosses_families_without_rounding() {
    let code = emitted("main {\n    print 1 ≅ 1.0\n}");
    assert!(
        code.contains("faber_int_eq_float(INT64_C(1), 1.0)"),
        "{code}"
    );
}

#[test]
fn policy_word_arguments_apply_their_store_at_call_sites() {
    let code = emitted(
        "fn clamp(saturating<u8> value) → saturating<u8> { return value }\nfn wrap(wrapping<u8> value) → wrapping<u8> { return value }\nmain { print clamp(250 + 10)\n print wrap(250 + 10) }",
    );
    assert!(
        code.contains("f_clamp(((int64_t)faber_store_saturating_u8("),
        "saturating argument must clamp before the call:\n{code}"
    );
    assert!(
        code.contains("f_wrap(((int64_t)faber_store_wrapping_u8("),
        "wrapping argument must reduce before the call:\n{code}"
    );
}

#[test]
fn a_plain_wrapping_u64_sum_is_checked_when_printed_or_compared() {
    let code = emitted(
        "fn compare_sum(wrapping<u64> a, wrapping<u64> b) {\n    print a + b ≡ 16\n}\nfn print_sum(wrapping<u64> a, wrapping<u64> b) {\n    print a + b\n}\nmain {\n    compare_sum(18446744073709551600, 32)\n    print_sum(18446744073709551600, 32)\n}",
    );
    assert_eq!(code.matches("faber_add(").count(), 2, "{code}");
    assert!(!code.contains("faber_add_wide("), "{code}");
}

#[test]
fn modular_zero_divisors_keep_their_failure_in_printed_and_compared_expressions() {
    let code = emitted(
        "fn print_div(wrapping<u8> n, wrapping<u8> d) {\n    print n / d\n}\nfn print_rem(wrapping<u8> n, wrapping<u8> d) {\n    print n % d\n}\nfn compare_div(wrapping<u8> n, wrapping<u8> d) {\n    print n / d ≡ 1\n}\nmain {\n    print_div(7, 0)\n    print_rem(7, 0)\n    compare_div(7, 0)\n}",
    );
    assert_eq!(
        code.matches("faber_div_wide(((int64_t)p_n), ((int64_t)p_d))")
            .count(),
        2,
        "{code}"
    );
    assert!(
        code.contains("faber_rem_wide(((int64_t)p_n), ((int64_t)p_d))"),
        "{code}"
    );
    assert!(
        !code.contains("faber_div(((int64_t)p_n), ((int64_t)p_d))"),
        "{code}"
    );
    assert!(
        !code.contains("faber_rem(((int64_t)p_n), ((int64_t)p_d))"),
        "{code}"
    );
}

#[test]
fn division_checks_a_wide_wrapping_sum_before_using_it() {
    let code = emitted(
        "fn divide_sum(wrapping<u64> a, wrapping<u64> b) {\n    let _ quotient ← (a + b) / 2\n    print quotient\n}\nmain {\n    divide_sum(18446744073709551600, 32)\n}",
    );
    assert!(code.contains("faber_add("), "{code}");
    assert!(!code.contains("faber_add_wide("), "{code}");
}

#[test]
fn nested_wrapping_stores_leave_checked_consumers_in_wide_mode() {
    assert_eq!(
        run_c(
            "fn identity(wrapping<u64> value) → wrapping<u64> { return value }\nmain {\n    let wrapping<u64> full ← 18446744073709551615\n    print 0 + ((full * full + 7) ↦ wrapping<u64>)\n    print identity(full * full + 7) ≡ 8\n}",
        ),
        "8\ntrue\n"
    );
}

#[test]
fn wrapping_store_keeps_the_wide_intermediate_path() {
    let code = emitted(
        "main {\n    let wrapping<u64> full ← 18446744073709551615\n    let wrapping<u64> reduced ← full * full + 7\n    print reduced\n}",
    );
    assert!(code.contains("faber_mul_wide("), "{code}");
    assert!(code.contains("faber_add_wide("), "{code}");
}

#[test]
fn checked_consumers_preserve_wide_arithmetic_for_wrapping_stores() {
    let code = emitted(
        "fn echo(wrapping<u64> value) → wrapping<u64> { return value }\nmain {\n    let wrapping<u64> full ← 18446744073709551615\n    print 8 ≡ ((full * full + 7) ↦ wrapping<u64>)\n    print 8 ≡ echo(full * full + 7)\n}",
    );
    assert_eq!(code.matches("faber_mul_wide(").count(), 2, "{code}");
    assert_eq!(code.matches("faber_add_wide(").count(), 2, "{code}");
    assert!(!code.contains("faber_mul("), "{code}");
    assert!(!code.contains("faber_add("), "{code}");
}

#[test]
fn a_u64_constant_that_fits_i64_reads_exact() {
    let code = emitted("main {\n    let u64 b ← 9007199254740992\n    print b\n}");
    assert!(code.contains("((faber_i128)"), "{code}");
}
