use std::collections::HashSet;

use super::{FAULT_CODES, RETIRED_CODES, fault_code};

/// The `IoFault` variants in declaration order in `lib/norma/src/fault.fab`.
const IO_FAULT_VARIANTS: &[&str] = &[
    "NotFound",
    "Permission",
    "NotADirectory",
    "IsADirectory",
    "InvalidArgument",
    "AlreadyExists",
    "TimedOut",
    "ConnectionRefused",
    "ConnectionReset",
    "AddrInUse",
    "Io",
    "Closed",
    "Unset",
    "Unavailable",
    "Cancelled",
];

/// The built-in families of `docs/design/built-in-error-codes.md`
/// (approved 2026-11-25), declared in `runtime/faults.fab`, with the
/// variants `Trap` names. Each pair has its registry row, issued in this
/// declaration order from `ERR016`.
const BUILTIN_FAULT_PAIRS: &[(&str, &str)] = &[
    ("ConversioFault", "Failed"),
    ("ConversioFault", "OutOfRange"),
    ("IndexFault", "NegativeIndex"),
    ("IndexFault", "ListIndexOutOfBounds"),
    ("IndexFault", "ListWindowOutOfBounds"),
    ("IndexFault", "TextIndexOutOfBounds"),
    ("IndexFault", "TextWindowOutOfBounds"),
    ("IndexFault", "BytesIndexOutOfBounds"),
    ("IndexFault", "TensorStoreOutOfBounds"),
    ("MapFault", "MissingKey"),
    ("MapFault", "ChangedDuringIteration"),
    ("MapFault", "PushAtCapacity"),
    ("RangeFault", "RangeStep"),
    ("RangeFault", "IntervalStep"),
    ("RangeFault", "IntervalBoundsMonotonic"),
    ("RangeFault", "IntervalClampEmpty"),
    ("ArithmeticaFault", "DivideByZero"),
    ("ArithmeticaFault", "Overflow"),
    ("ArithmeticaFault", "ModulusDivideByZero"),
    ("ArithmeticaFault", "NegativeShiftCount"),
    ("ArithmeticaFault", "ShiftCountTooLarge"),
    ("ArithmeticaFault", "NegativeExponent"),
];

fn code_number(code: &str) -> u32 {
    code.strip_prefix("ERR")
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| panic!("code `{code}` is not ERR + digits"))
}

#[test]
fn fault_codes_are_unique() {
    let mut seen = HashSet::new();
    for entry in FAULT_CODES {
        assert!(seen.insert(entry.code), "duplicate code `{}`", entry.code);
    }
}

#[test]
fn fault_codes_family_variant_pairs_are_unique() {
    let mut seen = HashSet::new();
    for entry in FAULT_CODES {
        assert!(
            seen.insert((entry.family, entry.variant)),
            "duplicate pair `{}`/`{}`",
            entry.family,
            entry.variant
        );
    }
}

#[test]
fn fault_codes_match_err_plus_three_digits() {
    for entry in FAULT_CODES {
        let digits = entry
            .code
            .strip_prefix("ERR")
            .unwrap_or_else(|| panic!("code `{}` lacks the ERR prefix", entry.code));
        assert!(
            digits.len() == 3 && digits.bytes().all(|byte| byte.is_ascii_digit()),
            "code `{}` is not ERR + exactly three digits",
            entry.code
        );
    }
}

#[test]
fn fault_codes_are_consecutive_except_retired() {
    let mut present: HashSet<u32> = FAULT_CODES
        .iter()
        .map(|entry| code_number(entry.code))
        .collect();
    for code in RETIRED_CODES {
        present.insert(code_number(code));
    }
    let highest = *present.iter().max().expect("registry is not empty");
    assert_eq!(
        highest, 37,
        "new fault code rows must update this assertion"
    );
    for number in 1..=highest {
        assert!(
            present.contains(&number),
            "ERR{number:03} is a gap not listed in RETIRED_CODES"
        );
    }
}

#[test]
fn fault_codes_retired_are_not_active() {
    let active: HashSet<&str> = FAULT_CODES.iter().map(|entry| entry.code).collect();
    for code in RETIRED_CODES {
        assert!(!active.contains(*code), "retired code `{code}` is active");
    }
}

#[test]
fn fault_codes_iofault_not_found_is_err001() {
    assert_eq!(fault_code("IoFault", "NotFound"), Some("ERR001"));
}

#[test]
fn fault_codes_unknown_iofault_variant_is_none() {
    assert_eq!(fault_code("IoFault", "NoSuch"), None);
}

#[test]
fn fault_codes_every_iofault_variant_has_a_code() {
    for (index, variant) in IO_FAULT_VARIANTS.iter().enumerate() {
        let expected = format!("ERR{:03}", index + 1);
        assert_eq!(
            fault_code("IoFault", variant),
            Some(expected.as_str()),
            "IoFault/{variant} is not registered in declaration order"
        );
    }
}

#[test]
fn fault_codes_builtin_families_are_registered_from_err016_in_order() {
    for (index, (family, variant)) in BUILTIN_FAULT_PAIRS.iter().enumerate() {
        let expected = format!("ERR{:03}", index + 16);
        assert_eq!(
            fault_code(family, variant),
            Some(expected.as_str()),
            "{family}/{variant} is not registered in declaration order \
             from ERR016"
        );
    }
}

// Compile the standalone runtime's actual table and lookup, rather than
// parsing its source or keeping a second test-only copy of its rows.
#[cfg(feature = "private-tests")]
#[allow(dead_code)]
#[path = "../../../runtime/rust/src/contract/trap.rs"]
mod rust_runtime_trap;

#[cfg(feature = "private-tests")]
#[test]
fn rust_runtime_builtin_fault_rows_match_registry() {
    let expected: Vec<_> = FAULT_CODES
        .iter()
        .filter(|row| super::BUILTIN_FAMILIES.contains(&row.family))
        .map(|row| (row.code, row.family, row.variant))
        .collect();
    assert_eq!(rust_runtime_trap::FAULT_CODES, expected);
    for (code, family, variant) in expected {
        assert_eq!(rust_runtime_trap::fault_code(family, variant), Some(code));
    }
    assert_eq!(rust_runtime_trap::fault_code("IndexFault", "Unknown"), None);
    assert_eq!(rust_runtime_trap::fault_code("IoFault", "NotFound"), None);
}
