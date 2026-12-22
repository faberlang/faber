//! Verify `runtime/c` tables stay in lockstep with `radix-runtime-contract`.

use radix_runtime_contract::fault_codes::FAULT_CODES;

#[test]
fn c_runtime_carries_every_registered_fault_code() {
    let header = include_str!("../runtime/c/faber.h");
    let faults = include_str!("../runtime/c/faber_faults.inc");
    assert!(
        header.contains("#include \"faber_faults.inc\""),
        "runtime/c/faber.h does not include the fault-code table"
    );
    for entry in FAULT_CODES {
        let row = format!(
            "{{\"{}\", \"{}\", \"{}\"}}",
            entry.family, entry.variant, entry.code
        );
        assert!(
            faults.contains(&row),
            "runtime/c/faber_faults.inc lacks the registry row {row}"
        );
    }
}

#[test]
fn c_runtime_carries_elementwise_list_labels() {
    let c = include_str!("../runtime/c/faber_elementwise.inc");
    for expected in [
        "list add",
        "list sub",
        "list mul",
        "list div",
        "list lt",
        "list gt",
        "list lt-eq",
        "list gt-eq",
        "list value-eq",
        "list value-not-eq",
    ] {
        assert!(
            c.contains(&format!("\"{expected}\"")),
            "missing C elementwise label {expected}"
        );
    }
}
