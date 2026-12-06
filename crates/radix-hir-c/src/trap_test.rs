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
