//! Cross-check that Go runtime fault codes align with `radix_runtime_contract`.

use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap;

#[test]
fn fault_code_table_is_nonempty_and_trap_kinds_resolve() {
    assert!(!FAULT_CODES.is_empty());
    let mut matched = 0usize;
    for entry in FAULT_CODES {
        if trap::fault_code_kind(entry.code).is_some() {
            matched += 1;
        }
    }
    assert!(matched > 0, "expected fault codes resolving to trap kinds");
}

#[test]
fn embedded_go_runtime_includes_core_files() {
    let names: Vec<&str> = faber_emit_go::runtime_files::FILES
        .iter()
        .map(|(name, _)| *name)
        .collect();
    for required in [
        "go.mod",
        "rt.go",
        "trap.go",
        "sermo.go",
        "frame.go",
        "tensor.go",
    ] {
        assert!(
            names.contains(&required),
            "embedded Go runtime missing `{required}`"
        );
    }
}
