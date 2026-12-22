//! Regression tests for exact inferred 128-bit host integer intermediates on C (#12504).

use radix_module::Output;
use radix_module::codegen::Target;
use radix_module::program::compile_cli_source;

fn emit_c(name: &str, source: &str) -> String {
    let result = compile_cli_source(name, source, Target::HirC);
    assert!(
        result.success(),
        "c compile failed for {name}: {:?}",
        result.diagnostics
    );
    match result.output {
        Some(Output::C(out)) => out.code,
        _ => panic!("expected C output for {name}"),
    }
}

#[test]
fn u64_and_i64_midpoints_widen_intermediates_without_64_bit_cap() {
    let code = emit_c(
        "midpoints.fab",
        r#"
fn mid(u64 a, u64 b) → u64 {
    return (a + b) / 2
}

fn mid_signed(i64 a, i64 b) → i64 {
    return (a + b) / 2
}

main {
    print mid(18446744073709551615, 18446744073709551615)
    print mid_signed(-9223372036854775808, -9223372036854775808)
    print mid_signed(9223372036854775807, 9223372036854775807)
}
"#,
    );
    assert!(
        !code.contains("faber_add("),
        "inferred u128/i128 sums must not use the 64-bit capped helper:\n{code}"
    );
    assert!(
        code.matches("faber_add_exact_wide(").count() >= 2,
        "both u64 and i64 midpoints must use faber_add_exact_wide:\n{code}"
    );
    assert!(
        code.matches("faber_div_exact_wide(").count() >= 2,
        "both midpoints must divide in __int128 via faber_div_exact_wide:\n{code}"
    );
    assert!(
        code.contains("faber_store_u64(")
            && (code.contains("faber_store_i64(") || code.contains("faber_fit_i64(")),
        "final returns must narrow through checked u64/i64 helpers:\n{code}"
    );
}

#[test]
fn wide_intermediate_ops_retain_exact_range_and_overflow_stores() {
    let code = emit_c(
        "wide-ops.fab",
        r#"
fn add_sub(u64 a) → u64 {
    return (a + 1) - 1
}

fn sub_div(u64 a, u64 b) → i64 {
    return (a - b) / 2
}

fn neg_div(u64 a) → i64 {
    return (-a) / 2
}

fn mod_sum(u64 a, u64 b) → u64 {
    return (a + b) % 3
}

fn cmp_sum(u64 a, u64 b) → bool {
    return (a + b) ≻ a
}

fn true_div_sum(u64 a, u64 b) → f64 {
    return (a + b) ÷ 2
}

fn mul_div_i64(i64 a, i64 b) → i64 {
    return (a * b) / a
}

fn overflow_u64(u64 a) → u64 {
    return a + 1
}

fn overflow_i64(i64 a) → i64 {
    return a + 1
}

main { }
"#,
    );
    assert!(
        code.contains("faber_add_exact_wide(")
            && code.contains("faber_sub_exact_wide(")
            && code.contains("faber_mul_exact_wide(")
            && code.contains("faber_div_exact_wide(")
            && code.contains("faber_rem(")
            && code.contains("faber_store_u64(")
            && code.contains("faber_store_i64("),
        "expected wide exact helpers and checked stores:\n{code}"
    );
}

#[test]
fn intermediates_exceeding_i128_fail_closed_with_e1765() {
    let result = compile_cli_source(
        "u64-prod-div.fab",
        r#"
fn prod_div(u64 a, u64 b) → u64 {
    return (a * b) / a
}
main { }
"#,
        Target::HirC,
    );
    assert!(
        !result.success(),
        "C must fail closed when a nested intermediate exceeds signed __int128"
    );
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.code.as_deref() == Some("E1765")
                && diag.args.iter().any(|arg| {
                    arg.name == "issue" && arg.value == "wide_int_width_target_unsupported_not_yet"
                })
        }),
        "expected E1765 with wide_int_width_target_unsupported_not_yet, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn budget_exhausted_long_u64_sum_fails_closed_with_e1765() {
    let zeros = " + 0".repeat(140);
    let source = format!(
        "fn deep_mid(u64 a, u64 b) → u64 {{\n    return (a + b{zeros}) / 2\n}}\nmain {{ }}\n"
    );
    let result = compile_cli_source("deep-sum-mid.fab", &source, Target::HirC);
    assert!(
        !result.success(),
        "C must fail closed when envelope analysis exhausts its node budget"
    );
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.code.as_deref() == Some("E1765")
                && diag.args.iter().any(|arg| {
                    arg.name == "issue" && arg.value == "wide_int_width_target_unsupported_not_yet"
                })
        }),
        "expected E1765 with wide_int_width_target_unsupported_not_yet, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn wide_intermediates_execute_exact_values_and_trap_on_final_overflow_with_cc() {
    let stdout = crate::test_support::run_c(
        r#"
fn mid(u64 a, u64 b) → u64 {
    return (a + b) / 2
}

fn mid_signed(i64 a, i64 b) → i64 {
    return (a + b) / 2
}

fn add_sub(u64 a) → u64 {
    return (a + 1) - 1
}

fn sub_div(u64 a, u64 b) → i64 {
    return (a - b) / 2
}

fn neg_div(u64 a) → i64 {
    return (-a) / 2
}

fn mod_sum(u64 a, u64 b) → u64 {
    return (a + b) % 3
}

fn cmp_sum(u64 a, u64 b) → bool {
    return (a + b) ≻ a
}

fn mul_div_i64(i64 a, i64 b) → i64 {
    return (a * b) / a
}

main {
    print mid(18446744073709551615, 18446744073709551615)
    print mid_signed(-9223372036854775808, -9223372036854775808)
    print mid_signed(9223372036854775807, 9223372036854775807)
    print add_sub(18446744073709551615)
    print sub_div(0, 18446744073709551615)
    print neg_div(18446744073709551615)
    print mod_sum(18446744073709551615, 18446744073709551615)
    print cmp_sum(18446744073709551615, 18446744073709551615)
    print mul_div_i64(-9223372036854775808, -9223372036854775808)
}
"#,
    );
    assert_eq!(
        stdout,
        concat!(
            "18446744073709551615\n",
            "-9223372036854775808\n",
            "9223372036854775807\n",
            "18446744073709551615\n",
            "-9223372036854775808\n",
            "-9223372036854775808\n",
            "0\n",
            "true\n",
            "-9223372036854775808\n",
        )
    );

    for (source, expected_stderr) in [
        (
            "fn f(u64 a) → u64 { return a + 1 }\nmain { print f(18446744073709551615) }\n",
            "does not fit in `u64`",
        ),
        (
            "fn f(i64 a) → i64 { return a + 1 }\nmain { print f(9223372036854775807) }\n",
            "does not fit in `i64`",
        ),
        (
            "fn f(i64 a) → i64 { return a - 1 }\nmain { print f(-9223372036854775808) }\n",
            "does not fit in `i64`",
        ),
    ] {
        let stderr = crate::test_support::run_c_failure(source);
        assert!(
            stderr.contains(expected_stderr),
            "expected `{expected_stderr}`, got: {stderr}"
        );
    }
}
