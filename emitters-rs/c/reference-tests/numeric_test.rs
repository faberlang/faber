//! Pinned-output tests for the integer methods and the bitwise operators.

use crate::test_support::{emitted, rejected_construct};

// `shift-unmasked.fab` establishes that counts are not masked. A nonzero
// left shift past the exact-integer cap instead faults at run time with
// `integer overflow`; the emitter must retain the helper call.
// The complement is a constant fold too. `∼u64::MAX` falls below the exact
// carrier cap, so it follows the same runner `integer overflow` path as the
// `max * max` oracle rather than being an emission-time refusal.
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
fn decimal_sqrt_is_declined_uniformly_with_e1765() {
    assert_eq!(
        rejected_construct(
            "decimal-sqrt-method.fab",
            "main {\n    let d64 amount ← 2.0\n    let d64 root ← amount.sqrt()\n}",
        ),
        "decimal numeric method"
    );
    assert_eq!(
        rejected_construct(
            "decimal-sqrt-glyph.fab",
            "main {\n    let d64 amount ← 2.0\n    let d64 root ← √ amount\n}",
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
fn failable_scalar_arithmetic_methods_fail_closed_with_not_yet() {
    for (file, src) in [
        (
            "divide.fab",
            "main {\n    let int a ← 10\n    print a.divided(2)\n}",
        ),
        (
            "modulo.fab",
            "main {\n    let int a ← 10\n    print a.modulo(2)\n}",
        ),
        (
            "pow.fab",
            "main {\n    let int a ← 10\n    print a.power(2)\n}",
        ),
        (
            "shl.fab",
            "main {\n    let int a ← 10\n    print a.shifted_left(2)\n}",
        ),
        (
            "shr.fab",
            "main {\n    let int a ← 10\n    print a.shifted_right(2)\n}",
        ),
        (
            "fpow.fab",
            "main {\n    let float a ← 10.0\n    print a.power(2.0)\n}",
        ),
    ] {
        assert_eq!(
            rejected_construct(file, src),
            if file == "fpow.fab" {
                "failable scalar arithmetic method"
            } else {
                "failable scalar arithmetic or unsupported integer method"
            },
            "{file}"
        );
    }
}

#[test]
fn float_rounding_methods_return_rounded_integers_and_map_nan_to_zero() {
    let stdout = crate::test_support::run_c(
        "main {\n\
         \x20   let float value ← -3.75\n\
         \x20   do {\n\
         \x20       print value.round(), value.floor(), value.ceiling(), value.truncate()\n\
         \x20   }\n\
         \x20   catch err {\n\
         \x20       print err\n\
         \x20   }\n\
         \x20   let float half_neg ← -3.5\n\
         \x20   let float half_even ← -2.5\n\
         \x20   do {\n\
         \x20       print half_neg.round(), half_even.round()\n\
         \x20   }\n\
         \x20   catch err {\n\
         \x20       print err\n\
         \x20   }\n\
         \x20   let float nan_value ← 0.0 / 0.0\n\
         \x20   do {\n\
         \x20       let int bad ← nan_value.round()\n\
         \x20       print bad\n\
         \x20   }\n\
         \x20   catch err {\n\
         \x20       print err\n\
         \x20   }\n\
         }",
    );
    // Rounding methods use the glyph contract: NaN maps to zero, not a caught conversion fault.
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        vec!["-4 -4 -3 -3", "-4 -2", "0",]
    );
}

#[test]
fn rounding_reference_case_runs_on_c() {
    let source = include_str!("../../../corpus/reference/keyword/fractus/fractus-rotundatio.fab");
    let code = crate::test_support::program("fractus-rotundatio.fab", source);
    assert_eq!(crate::test_support::run_c_code(&code), "-4 -4 -3 -3\n");
}

#[test]
fn handled_rounding_still_routes_a_real_fault_to_catch() {
    let stdout = crate::test_support::run_c(
        "main {\n    let float value ← -3.75\n    do {\n        let int rounded ← value.round()\n        print rounded\n        throw \"fault\"\n        print \"unreachable\"\n    }\n    catch err { print err }\n}",
    );
    assert_eq!(stdout, "-4\nfault\n");
}

#[test]
fn skipped_inner_rounding_handler_keeps_the_outer_catch_reachable() {
    let stdout = crate::test_support::run_c(
        "main {\n    let float value ← -3.75\n    do {\n        let int outer ← value.round()\n        do {\n            let int inner ← value.floor()\n            print outer, inner\n        }\n        catch inner_err { print inner_err }\n        throw \"fault\"\n    }\n    catch err { print err }\n}",
    );
    assert_eq!(stdout, "-4 -4\nfault\n");
}
