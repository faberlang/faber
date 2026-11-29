use super::{c_abort_lit, c_trap_lit, dynamic_class_selector};
use crate::test_support::{inline, program, run_c_failure};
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
fn wrapping_u64_multiply_into_plain_int_traps_integer_overflow() {
    let stderr = run_c_failure(
        "fn triple(wrapping<u64> value) → int {\n    return value * 3\n}\nmain {\n    let wrapping<u64> factor ← 9223372036854775807\n    print triple(factor)\n}",
    );
    assert!(stderr.contains("error: integer overflow"), "{stderr}");
}
