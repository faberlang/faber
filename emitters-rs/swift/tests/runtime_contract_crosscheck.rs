//! Cross-check that Swift runtime fault codes and embedded `FaberRuntime` files
//! stay aligned with `radix_runtime_contract`.

use radix_runtime_contract::fault_codes::FAULT_CODES;
use radix_runtime_contract::trap;
use std::path::Path;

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
fn bundled_swift_runtime_includes_core_files() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime/Sources/FaberRuntime");
    for required in [
        "Clock.swift",
        "Console.swift",
        "ErrorFormatting.swift",
        "FaberRef.swift",
        "FaberRuntimeError.swift",
        "LaneLaunch.swift",
        "Magnus.swift",
        "Matrix.swift",
        "Regex.swift",
        "RegexPatternScanner.swift",
        "Tensor.swift",
        "ValueHelpers.swift",
    ] {
        assert!(
            root.join(required).is_file(),
            "bundled FaberRuntime missing `{required}`"
        );
    }
}
