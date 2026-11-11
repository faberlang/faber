use super::{abort_class_selector, c_abort_lit, c_trap_lit};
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
    let selector = abort_class_selector();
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
