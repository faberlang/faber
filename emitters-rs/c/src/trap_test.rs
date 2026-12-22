use super::{c_abort_lit, c_trap_lit, dynamic_class_selector};
use crate::test_support::{inline, program, run_c, run_c_failure, run_c_output};
use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap::{self, TRAP_TABLE, TrapKind};

#[test]
fn emitted_traps_use_every_shared_table_class() {
    for row in TRAP_TABLE {
        assert_eq!(
            c_trap_lit("fault", row.kind),
            format!("faber_trap_class(\"fault\", {})", row.class),
            "{:?} / {}",
            row.kind,
            row.name,
        );
        assert_eq!(
            c_abort_lit("fault", row.kind),
            format!("faber_abort_class(\"fault\", {})", row.class),
            "{:?} / {}",
            row.kind,
            row.name,
        );
    }
}

#[test]
fn generated_dynamic_abort_selector_uses_the_registered_fault_mapping() {
    let selector = dynamic_class_selector(true, true);
    for fault in FAULT_CODES {
        let Some(kind) = trap::fault_code_kind(fault.code) else {
            continue;
        };
        assert!(
            selector.contains(&format!(
                "strncmp(reason, \"{}\", {}) == 0 && reason[{}] == ' ') return {};",
                fault.code,
                fault.code.len(),
                fault.code.len(),
                trap::exit_class(kind),
            )),
            "missing selector for {} ({kind:?})",
            fault.code,
        );
    }
    assert!(selector.contains("return 70;"), "{selector}");
}

#[test]
fn conversion_traps_use_dataerr_and_program_logic_traps_use_software() {
    assert_eq!(
        c_trap_lit("conversion failed", TrapKind::Conversion),
        "faber_trap_class(\"conversion failed\", 65)"
    );
    assert_eq!(
        c_trap_lit("array index out of bounds", TrapKind::ProgramLogic),
        "faber_trap_class(\"array index out of bounds\", 70)"
    );
}

#[test]
fn unknown_dynamic_abort_reason_uses_the_shared_software_fallback() {
    assert_eq!(trap::exit_class(TrapKind::ProgramLogic), 70);
}

#[test]
fn unhandled_failable_call_in_main_traps_with_error_prefix() {
    let source = "fn risky(int n) → int ⇥ string {\n    if n ≺ 0 {\n        throw \"negative input\"\n    }\n    return n + 1\n}\nmain {\n    let int x ← risky(-1)\n    print x\n}";
    let code = program("failable_main.fab", &inline(source));
    assert!(code.contains("faber_trap_dynamic("), "{code}");
    let stderr = run_c_failure(source);
    assert!(stderr.contains("error: negative input"), "{stderr}");
}

#[test]
fn wrapping_u64_multiply_into_plain_int_traps_at_the_store() {
    let stderr = run_c_failure(
        "fn triple(wrapping<u64> value) → int {\n    return value * 3\n}\nmain {\n    let wrapping<u64> factor ← 9223372036854775807\n    print triple(factor)\n}",
    );
    assert!(stderr.contains("does not fit in `i64`"), "{stderr}");
    assert!(!stderr.contains("integer overflow"), "{stderr}");
}

#[test]
fn wrapping_u64_plain_sum_keeps_its_exact_wide_value() {
    let stdout = run_c(
        "fn sum(wrapping<u64> a, wrapping<u64> b) → void {\n    print a + b\n    print a + b ≡ 18446744073709551632\n}\nmain { sum(18446744073709551600, 32) }",
    );
    assert_eq!(stdout, "18446744073709551632\ntrue\n");
}

#[test]
fn wide_remainder_chain_keeps_its_intermediate() {
    let source = include_str!(
        "../../../corpus/reference/operator-group/numerus/wide-chain-store-i64-slot.fab"
    );
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout\n")
        .next()
        .unwrap();
    assert_eq!(
        run_c(body),
        "-20\n0\n-13\n1\n-14\n25\n0\n4611686014132420609\n-7\n4611686012498861097\n-12\n1\n"
    );
}

#[test]
fn exact_range_product_keeps_its_wide_accumulator() {
    let source = include_str!(
        "../../../corpus/reference/concept/range-head-sugar-en/invalid-exact-product-overflow.fab"
    );
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout\n")
        .next()
        .unwrap();
    assert_eq!(
        run_c(body),
        "4707826301540010571345571416261526726657601546568454897658\n"
    );
}

#[test]
fn wide_range_product_retains_negative_sign() {
    let stdout = run_c(
        "main { print reduce via product inclusive 2 let k { return -9223372036854775807 * (k + 1) } }",
    );
    assert_eq!(
        stdout,
        "-4707826301540010571345571416261526726657601546568454897658\n"
    );
}

#[test]
fn dynamic_range_product_keeps_its_existing_bounded_consumers() {
    let stdout = run_c(
        "fn show(int n, string s) → void { let string t ← s + \"!\"\n let int r ← (reduce via product inclusive 2 let k { return n * (k + 1) }) / 2\n print t\n print r }\nmain { show(0, \"x\") }",
    );
    assert_eq!(stdout, "x!\n0\n");
}

#[test]
fn wide_range_product_supports_division_and_remainder() {
    let stdout = run_c(
        "main { print 0 + (reduce via product inclusive 2 let k { return 9223372036854775807 * (k + 1) }) / 2 }",
    );
    assert_eq!(
        stdout,
        "2353913150770005285672785708130763363328800773284227448829\n"
    );
}

#[test]
fn wide_product_divrem_obeys_floor_signs_and_zero_traps() {
    let product = "(reduce via product inclusive 2 let k { return 9223372036854775807 * (k + 1) })";
    let source = format!(
        "main {{ print 0 + {product} / 5\n print 0 + {product} % 5\n print 0 + -{product} / 5\n print 0 + -{product} % 5\n print 0 + {product} / -5\n print 0 + {product} % -5\n print 0 + -{product} / -5\n print 0 + -{product} % -5\n print 0 + 1 / {product}\n print 0 + 1 % {product}\n print 0 + {product} / {product}\n print 0 + {product} % {product}\n print 0 + {product} / ({product} - 1)\n print 0 + {product} % ({product} - 1)\n print 0 + 1 / -{product}\n print 0 + 1 % -{product} }}"
    );
    assert_eq!(
        run_c(&source),
        concat!(
            "941565260308002114269114283252305345331520309313690979531\n3\n",
            "-941565260308002114269114283252305345331520309313690979532\n2\n",
            "-941565260308002114269114283252305345331520309313690979532\n-2\n",
            "941565260308002114269114283252305345331520309313690979531\n-3\n",
            "0\n1\n1\n0\n1\n1\n-1\n",
            "-4707826301540010571345571416261526726657601546568454897657\n"
        )
    );
    for op in ["/", "%"] {
        let source = format!("main {{ print 0 + {product} {op} 0 }}");
        assert!(run_c_failure(&source).contains("integer division failed"));
    }
}

#[test]
fn wide_range_product_runs_body_prefix_for_each_accepted_term() {
    let body = "let int unused ← 1 / (2 - k)\n return 9223372036854775807 * (k + 1)";
    let failing = format!(
        "main {{ let int result ← (reduce via product inclusive 2 let k {{ {body} }}) % 7\n print result }}"
    );
    assert!(run_c_failure(&failing).contains("integer division failed"));
    let filtered = format!(
        "main {{ let int result ← (reduce via product inclusive 2 let k if k ≢ 2 {{ {body} }}) % 7\n print result }}"
    );
    assert_eq!(run_c(&filtered), "0\n");
}

#[test]
fn filtered_wide_product_supports_bounded_consumers() {
    let stdout = run_c(
        "main { let int a ← (reduce via product inclusive 2 let k if k ≡ 0 { return 9223372036854775807 * (k + 1) }) / 2\n let int b ← (reduce via product inclusive 2 let k if k ≡ 0 { return 9223372036854775807 * (k + 1) }) % 2\n print a\n print b }",
    );
    assert_eq!(stdout, "4611686018427387903\n1\n");
    let stdout = run_c(
        "main { let int x ← (reduce via product inclusive 2 let k if k ≺ 0 { return 9223372036854775807 * (k + 1) }) % 2\n print x }",
    );
    assert_eq!(stdout, "1\n");
}

#[test]
fn wrapping_range_product_keeps_its_cap() {
    let stderr = run_c_failure(
        "main { let wrapping<u64> result ← reduce via product inclusive 2 let k { return 9223372036854775807 * (k + 1) }\n print result }",
    );
    assert!(stderr.contains("integer overflow"), "{stderr}");
}

#[test]
fn wide_range_product_still_checks_explicit_store() {
    let stderr = run_c_failure(
        "main { let i64 result ← reduce via product inclusive 2 let k { return 9223372036854775807 * (k + 1) }\n print result }",
    );
    assert!(stderr.contains("does not fit in `i64`"), "{stderr}");
}

#[test]
fn wide_remainder_keeps_floor_sign_and_store_checks() {
    let stdout = run_c(
        "fn show(int n) → void { let i64 x ← (n * n) % -41\n print x }\nmain { show(9223372036854775807) }",
    );
    assert_eq!(stdout, "-33\n");
    let stdout = run_c(
        "fn show(int n) → void { let i64 x ← (-n * n) % 41\n print x }\nmain { show(9223372036854775807) }",
    );
    assert_eq!(stdout, "33\n");
    let stdout = run_c(
        "main { let i64 x ← ((-9223372036854775808 * 9223372036854775808) * 2) % -1\n print x }",
    );
    assert_eq!(stdout, "0\n");
    let stdout = run_c(
        "main { let i64 x ← ((-9223372036854775808 * 9223372036854775808) * 2) % 3\n print x }",
    );
    assert_eq!(stdout, "1\n");
    let stderr = run_c_failure(
        "fn show(int n) → void { let i8 x ← (n * n) % 1000\n print x }\nmain { show(9223372036854775807) }",
    );
    assert!(stderr.contains("does not fit in `i8`"), "{stderr}");
    let stderr = run_c_failure(
        "fn show(int n, int d) → void { let i64 x ← (n * n) % d\n print x }\nmain { show(9223372036854775807, 0) }",
    );
    assert!(stderr.contains("integer division failed"), "{stderr}");
}

#[test]
fn wrapping_plain_negation_preserves_the_wide_sum() {
    let stdout = run_c(
        "fn show(wrapping<u64> a, wrapping<u64> b) → void { print -(a + b) }\nmain { show(18446744073709551600, 32) }",
    );
    assert_eq!(stdout, "-18446744073709551632\n");
}

#[test]
fn wrapping_plain_overflow_never_wraps_to_a_valid_store() {
    let stderr = run_c_failure(
        "fn store(wrapping<u64> a) → void {\n    let int result ← a * a + a + a + 1\n    print result\n}\nmain { store(18446744073709551615) }",
    );
    assert!(stderr.contains("error: integer overflow"), "{stderr}");
}

#[test]
fn wrapping_plain_shift_cannot_wrap_into_a_valid_store() {
    let stderr = run_c_failure(
        "fn store(wrapping<u64> a) → void {\n    let int result ← a ⇐ 128\n    print result\n}\nmain { store(1) }",
    );
    assert!(stderr.contains("error: integer overflow"), "{stderr}");
}

#[test]
fn wrapping_u64_plain_sum_store_traps_with_the_slot_text() {
    let stderr = run_c_failure(
        "fn store_sum(wrapping<u64> a, wrapping<u64> b) → void {\n    let u64 result ← a + b\n    print result\n}\nmain { store_sum(18446744073709551600, 32) }",
    );
    assert!(stderr.contains("does not fit in `u64`"), "{stderr}");
    assert!(!stderr.contains("integer overflow"), "{stderr}");
}

#[test]
fn wrapping_store_reduces_an_admitted_chain() {
    let stdout = run_c(
        "main {\n    let wrapping<u64> full ← 18446744073709551615\n    let wrapping<u64> past ← full * full + 7\n    print past\n}",
    );
    assert_eq!(stdout, "8\n");
}

#[test]
fn wrapping_loop_product_reassignment_traps_before_the_store() {
    // corpus/reference/operator-group/modulus-u64/wrapping-loop-product-overflow.fab:
    // exit 70, `integer overflow`, and `start` printed before the trap.
    let code = program(
        "wrapping-loop-product-overflow.fab",
        &inline(
            "main {\n    mut wrapping<u64> z ← 8027708234668681072\n    let wrapping<u64> m ← 13787848793156543929\n    print \"start\"\n\n    for exclusive 2 let i {\n        z ← (z ⊻ z ⇒ 30) * m\n        print z\n    }\n}",
        ),
    );
    let run = run_c_output(&code);
    assert_eq!(run.status.code(), Some(70), "exit class");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "start\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("integer overflow"),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

#[test]
fn wrapping_store_caps_a_product_it_cannot_reduce() {
    let stderr = run_c_failure(
        "main {\n    let wrapping<u64> z ← 8027708234668681072\n    let wrapping<u64> m ← 13787848793156543929\n    let wrapping<u64> b ← (z ⊻ z ⇒ 30) * m\n    print b\n}",
    );
    assert!(stderr.contains("error: integer overflow"), "{stderr}");
    let stdout = run_c(
        "main {\n    let wrapping<u64> z ← 1000000007\n    let wrapping<u64> m ← 998244353\n    let wrapping<u64> b ← (z ⊻ z ⇒ 30) * m\n    print b\n}",
    );
    assert_eq!(stdout, "998244359987710471\n");
}

#[test]
fn wrapping_store_caps_a_sum_it_cannot_reduce() {
    let stderr = run_c_failure(
        "fn store(wrapping<u64> a) → void {\n    let wrapping<u64> r ← (a + 1) / 2\n    print r\n}\nmain { store(18446744073709551615) }",
    );
    assert!(stderr.contains("error: integer overflow"), "{stderr}");
}

#[test]
fn wrapping_u64_plain_sum_quotient_keeps_its_inferred_u64_slot() {
    // corpus/reference/operator-group/numerus/wrapping-u64-plain-sum-division-trap.fab:
    // exit 0 and the exact quotient, which exceeds `int` and lands in the widened slot.
    let source = include_str!(
        "../../../corpus/reference/operator-group/numerus/wrapping-u64-plain-sum-division-trap.fab"
    );
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout\n")
        .next()
        .unwrap();
    assert_eq!(run_c(body), "9223372036854775816\n");
    // A quotient proven to fit `int` keeps the `int` cell.
    let stdout = run_c(
        "fn divide_sum(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ quotient ← (a + b) / 4\n    print quotient\n}\nmain { divide_sum(18446744073709551600, 32) }",
    );
    assert_eq!(stdout, "4611686018427387908\n");
    // An interval wider than `u64` retains its exact value.
    let stdout = run_c(
        "fn divide_sum(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ quotient ← (a + b) / 1\n    print quotient\n}\nmain { divide_sum(18446744073709551600, 32) }",
    );
    assert_eq!(stdout, "18446744073709551632\n");
}

#[test]
fn inferred_wide_reads_arithmetic_and_checked_destinations() {
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ q ← (a + b) / 1\n    print q\n    let _ next ← q + 3\n    print next\n    print q / 2\n    print q % 3\n    let u64 ok ← q - b\n    print ok\n}\nmain { check(18446744073709551600, 32) }";
    assert_eq!(
        run_c(source),
        "18446744073709551632\n18446744073709551635\n9223372036854775816\n2\n18446744073709551600\n"
    );
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ q ← (a - b) / 1\n    print q\n    let _ next ← q - 2\n    print next\n    print q / 3\n    print q % 3\n    let int ok ← q + b\n    print ok\n}\nmain { check(1, 18446744073709551600) }";
    assert_eq!(
        run_c(source),
        "-18446744073709551599\n-18446744073709551601\n-6148914691236517200\n1\n1\n"
    );
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ q ← (a + b) / 1\n    let u64 bad ← q\n    print bad\n}\nmain { check(18446744073709551600, 32) }";
    let stderr = run_c_failure(source);
    assert!(stderr.contains("does not fit in `u64`"), "{stderr}");
}

#[test]
fn inferred_wide_overflow_and_negative_stores_trap() {
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ q ← (a + b) / 1\n    print q * q\n}\nmain { check(18446744073709551600, 32) }";
    let stderr = run_c_failure(source);
    assert!(stderr.contains("integer overflow"), "{stderr}");
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    let _ q ← (a - b) / 1\n    let i64 bad ← q\n    print bad\n}\nmain { check(1, 18446744073709551600) }";
    let stderr = run_c_failure(source);
    assert!(stderr.contains("integer overflow"), "{stderr}");
    let source = "fn check(wrapping<u64> a, wrapping<u64> b, int divisor) → void {\n    let _ q ← (a + b) / 1\n    print q / divisor\n}\nmain { check(18446744073709551600, 32, 0) }";
    let stderr = run_c_failure(source);
    assert!(stderr.contains("integer division failed"), "{stderr}");
}

#[test]
fn inferred_wide_mutable_binding_retains_value_after_assignment() {
    let source = "fn check(wrapping<u64> a, wrapping<u64> b) → void {\n    mut _ q ← (a + b) / 1\n    q ← q + 1\n    let _ next ← q + 2\n    print q\n    print next\n}\nmain { check(18446744073709551600, 32) }";
    assert_eq!(
        run_c(source),
        "18446744073709551633\n18446744073709551635\n"
    );
}

#[test]
fn inferred_mixed_sign_interval_wider_than_i64() {
    let source = "fn check(int a, wrapping<u64> b) → void {\n    let _ q ← (a + b) / 1\n    print q\n    print q + 1\n}\nmain { check(-1, 18446744073709551615) }";
    assert_eq!(
        run_c(source),
        "18446744073709551614\n18446744073709551615\n"
    );
}

#[test]
fn inferred_wide_plain_integer_source_is_not_capped() {
    let source = "fn check(int a, int b) → void {\n    let _ q ← (a - b) / 1\n    print q\n    print q - 1\n}\nmain { check(-9223372036854775807, 9223372036854775807) }";
    assert_eq!(
        run_c(source),
        "-18446744073709551614\n-18446744073709551615\n"
    );
}

#[test]
fn inferred_wide_assignment_evaluates_plain_source_wide() {
    let source = "fn check(int a, int b) → void {\n    mut _ q ← (a - b) / 1\n    q ← a - b\n    print q\n}\nmain { check(-9223372036854775807, 9223372036854775807) }";
    assert_eq!(run_c(source), "-18446744073709551614\n");
}
