use std::collections::HashSet;

use super::text;
use super::{
    ABORT_LINE_PREFIX, ConversionTrap, TRAP_LINE_PREFIX, TRAP_TABLE, Trap, TrapKind,
    abort_exit_class, abort_exit_status, exit_class, exit_status, fault_code_kind, io_fault_kind,
    trap_line,
};
use crate::fault_codes::FAULT_CODES;

/// Every kind, listed exhaustively: adding a variant breaks this match.
fn all_kinds() -> Vec<TrapKind> {
    let kinds = [
        TrapKind::CliOperand,
        TrapKind::Conversion,
        TrapKind::NotFound,
        TrapKind::Unavailable,
        TrapKind::ProgramLogic,
        TrapKind::OsSpawn,
        TrapKind::CannotCreate,
        TrapKind::OtherIo,
        TrapKind::Timeout,
        TrapKind::Protocol,
        TrapKind::Permission,
    ];
    for kind in kinds {
        match kind {
            TrapKind::CliOperand
            | TrapKind::Conversion
            | TrapKind::NotFound
            | TrapKind::Unavailable
            | TrapKind::ProgramLogic
            | TrapKind::OsSpawn
            | TrapKind::CannotCreate
            | TrapKind::OtherIo
            | TrapKind::Timeout
            | TrapKind::Protocol
            | TrapKind::Permission => {}
        }
    }
    kinds.to_vec()
}

#[test]
fn every_row_of_the_table_has_its_ruled_class() {
    let ruled = [
        (TrapKind::CliOperand, 64),
        (TrapKind::Conversion, 65),
        (TrapKind::NotFound, 66),
        (TrapKind::Unavailable, 69),
        (TrapKind::ProgramLogic, 70),
        (TrapKind::OsSpawn, 71),
        (TrapKind::CannotCreate, 73),
        (TrapKind::OtherIo, 74),
        (TrapKind::Timeout, 75),
        (TrapKind::Protocol, 76),
        (TrapKind::Permission, 77),
    ];
    assert_eq!(ruled.len(), TRAP_TABLE.len());
    for (kind, class) in ruled {
        assert_eq!(exit_class(kind), class, "{kind:?}");
        assert_eq!(exit_status(kind), i32::from(class), "{kind:?}");
    }
}

#[test]
fn the_table_lists_every_kind_exactly_once() {
    let kinds = all_kinds();
    assert_eq!(kinds.len(), TRAP_TABLE.len());
    let mut seen = HashSet::new();
    for row in TRAP_TABLE {
        assert!(seen.insert(row.kind), "duplicate row for {:?}", row.kind);
    }
    for kind in kinds {
        assert!(seen.contains(&kind), "no row for {kind:?}");
    }
}

#[test]
fn classes_are_sysexits_and_never_shell_or_signal_statuses() {
    let mut classes = HashSet::new();
    for row in TRAP_TABLE {
        assert!(
            (64..=77).contains(&row.class),
            "{:?} class {} is outside sysexits 64..=77",
            row.kind,
            row.class
        );
        assert!(!matches!(row.class, 126 | 127), "{:?}", row.kind);
        assert!(row.class < 128, "{:?} collides with 128+N", row.kind);
        assert!(row.name.starts_with("EX_"), "{:?}", row.kind);
        assert!(classes.insert(row.class), "class {} reused", row.class);
    }
}

#[test]
fn the_trap_line_is_error_then_the_text() {
    assert_eq!(TRAP_LINE_PREFIX, "error: ");
    assert_eq!(ABORT_LINE_PREFIX, "abort: ");
    assert_eq!(text::UNWRAP_OF_NIHIL, "unwrap of nihil");
    assert_eq!(text::ASSERTION_FAILED, "assertion failed");
    assert_eq!(trap_line("numerus overflow"), "error: numerus overflow");
}

#[test]
fn conversion_failure_messages_match_the_runner_contract() {
    assert_eq!(
        super::text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
        "textus to numerus conversion failed"
    );
    assert_eq!(
        super::text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
        "textus to numerus conversion out of range"
    );
    assert_eq!(
        super::text::VALOR_TO_INSTANS_CONVERSION_FAILED,
        "valor to instans conversion failed"
    );
    assert_eq!(
        super::text::TEXTUS_TO_INSTANS_CONVERSION_FAILED,
        "textus to instans conversion failed"
    );
    assert_eq!(
        super::text::VALOR_TO_GENUS_CONVERSION_FAILED,
        "valor to genus conversion failed"
    );
    assert_eq!(
        super::text::LITTERA_CONVERSION_FAILED,
        "littera conversion failed"
    );
    assert_eq!(
        super::text::SERMO_REPLY_CONVERSION_FAILED,
        "sermo reply conversion failed"
    );
    assert_eq!(
        super::text::BITS_LIST_LENGTH_MISMATCH,
        "bits list length mismatch"
    );
    assert_eq!(
        super::text::BYTES_TO_LISTA_REQUIRES_U8,
        "list<b8> to lista conversion requires lista<u8>"
    );
    assert_eq!(super::text::INVALID_REGEX_LITERAL, "invalid regex literal");
    assert_eq!(super::text::INTERVAL_STEP, "interval step must be positive");
}

#[test]
fn every_io_fault_variant_has_a_kind() {
    let mut variants = 0;
    for entry in FAULT_CODES.iter().filter(|entry| entry.family == "IoFault") {
        variants += 1;
        let kind = io_fault_kind(entry.variant)
            .unwrap_or_else(|| panic!("IoFault::{} has no trap kind", entry.variant));
        assert_eq!(fault_code_kind(entry.code), Some(kind), "{}", entry.code);
    }
    assert!(variants > 0);
    assert_eq!(io_fault_kind("NoSuchVariant"), None);
    assert_eq!(fault_code_kind("ERR999"), None);
    assert_eq!(fault_code_kind("not a code"), None);
}

#[test]
fn io_fault_variants_map_to_the_ruled_classes() {
    let ruled = [
        ("NotFound", 66),
        ("Permission", 77),
        ("NotADirectory", 74),
        ("IsADirectory", 74),
        ("InvalidArgument", 70),
        ("AlreadyExists", 73),
        ("TimedOut", 75),
        ("ConnectionRefused", 69),
        ("ConnectionReset", 74),
        ("AddrInUse", 73),
        ("Io", 74),
        ("Closed", 74),
        ("Unset", 70),
        ("Unavailable", 69),
        ("Cancelled", 75),
    ];
    for (variant, class) in ruled {
        let kind = io_fault_kind(variant).unwrap_or_else(|| panic!("{variant}"));
        assert_eq!(exit_class(kind), class, "{variant}");
    }
}

#[test]
fn an_abort_takes_the_class_of_a_leading_fault_code() {
    assert_eq!(abort_exit_class("ERR001 NotFound"), 66);
    assert_eq!(abort_exit_class("ERR002 Permission"), 77);
    assert_eq!(abort_exit_status("ERR007 TimedOut"), 75);
    assert_eq!(abort_exit_class("ERR001\tNotFound"), 66);
    assert_eq!(abort_exit_class("ERR002\nPermission"), 77);
    assert_eq!(abort_exit_class("ERR005 InvalidArgument"), 70);
}

#[test]
fn any_other_abort_is_program_logic() {
    for reason in [
        "values differ",
        "negative input",
        "",
        "ERR999 unregistered",
        "ERR001",
        "NotFound",
    ] {
        assert_eq!(abort_exit_class(reason), 70, "{reason:?}");
    }
}

#[test]
fn shared_arithmetic_and_collection_trap_texts_are_pinned() {
    use super::text::{
        BOUNDED_COLLECTION_PUSH_AT_CAPACITY, INTERVAL_BOUNDS_MONOTONIC, INTERVAL_CLAMP_EMPTY,
        INTERVAL_STEP, MODULUS_DIVISION_FAILED, NEGATIVE_SHIFT_COUNT, NUMERUS_DIVISION_FAILED,
    };

    assert_eq!(NUMERUS_DIVISION_FAILED, "numerus division failed");
    assert_eq!(MODULUS_DIVISION_FAILED, "modulus division failed");
    assert_eq!(INTERVAL_STEP, "interval step must be positive");
    assert_eq!(
        INTERVAL_BOUNDS_MONOTONIC,
        "interval bounds must be monotonic (start ≤ end)"
    );
    assert_eq!(
        INTERVAL_CLAMP_EMPTY,
        "interval clamp produced an empty interval"
    );
    assert_eq!(
        BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
        "bounded collection push at capacity"
    );
    assert_eq!(NEGATIVE_SHIFT_COUNT, "negative shift count");
}

#[test]
fn bounded_list_conversion_trap_texts_are_pinned() {
    use super::text::{
        BYTES_TO_BOUNDED_FAILED, INVALID_REGEX_LITERAL_PREFIX, LIST_TO_BOUNDED_FAILED,
        TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
    };

    assert_eq!(
        BYTES_TO_BOUNDED_FAILED,
        "list<b8> to bounded list<b8> conversion failed"
    );
    assert_eq!(
        LIST_TO_BOUNDED_FAILED,
        "lista to bounded lista conversion failed"
    );
    assert_eq!(
        TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
        "textus to bounded textus conversion failed"
    );
    assert_eq!(INVALID_REGEX_LITERAL_PREFIX, "invalid regex literal: ");
}

#[test]
fn the_window_texts_name_the_bounds_and_the_length() {
    use super::text::{list_window_outside, text_window_outside};
    assert_eq!(list_window_outside(0, 9, 3), "list range 0‥9 outside 0‥3");
    assert_eq!(text_window_outside(-1, 2, 4), "text range -1‥2 outside 0‥4");
}

#[test]
fn a_window_is_inside_only_when_it_fits_the_length() {
    use super::text::window_inside;
    assert_eq!(window_inside(0, 3, 3), Some((0, 3)));
    assert_eq!(window_inside(3, 3, 3), Some((3, 3)));
    assert_eq!(window_inside(0, 9, 3), None);
    assert_eq!(window_inside(2, 1, 3), None);
    assert_eq!(window_inside(-1, 2, 3), None);
}

#[test]
fn negative_tensor_shapes_keep_the_reference_trap_text() {
    assert_eq!(
        trap_line(text::TENSOR_SHAPE_SCALAR_NEGATIVE),
        "error: tensor shape scalar is negative",
    );
    for value in [-1, -3, i64::MIN] {
        assert_eq!(
            trap_line(&text::size_lift_negative(value)),
            format!("error: size lift must be non-negative: {value}"),
        );
    }
}

#[test]
fn a_finished_tensor_cell_past_the_element_width_keeps_the_store_trap_text() {
    assert_eq!(
        trap_line(&text::tensor_element_does_not_fit(300, "i8")),
        "error: 300 does not fit in `i8` (tensor element)",
    );
    assert_eq!(
        trap_line(&text::tensor_element_does_not_fit(-32_769, "i16")),
        "error: -32769 does not fit in `i16` (tensor element)",
    );
}

#[test]
fn language_traps_render_their_full_error_lines() {
    let cases = [
        (
            Trap::NumerusDivisionByZero,
            "error: numerus division failed",
        ),
        (Trap::NumerusOverflow, "error: numerus overflow"),
        (
            Trap::ModulusDivisionByZero,
            "error: modulus division failed",
        ),
        (Trap::NegativeShiftCount, "error: negative shift count"),
        (Trap::ShiftCountTooLarge, "error: numerus overflow"),
        (
            Trap::NegativeExponent,
            "error: numerus potentia failed: negative exponent",
        ),
        (
            Trap::NegativeIndex,
            "error: expected non-negative numerus index",
        ),
        (
            Trap::ListIndexOutOfBounds,
            "error: array index out of bounds",
        ),
        (
            Trap::TextIndexOutOfBounds,
            "error: text index out of bounds",
        ),
        (Trap::BytesIndexOutOfBounds, "error: list<b8> index trap"),
        (Trap::MapMissingKey, "error: tabula missing key"),
        (
            Trap::MapChangedDuringIteration,
            "error: map changed size during iteration",
        ),
        (
            Trap::BoundedCollectionPushAtCapacity,
            "error: bounded collection push at capacity",
        ),
        (Trap::RangeStep, "error: range step must be positive"),
        (Trap::IntervalStep, "error: interval step must be positive"),
        (
            Trap::IntervalBoundsMonotonic,
            "error: interval bounds must be monotonic (start ≤ end)",
        ),
        (
            Trap::IntervalClampEmpty,
            "error: interval clamp produced an empty interval",
        ),
        (Trap::UnwrapOfNihil, "error: unwrap of nihil"),
    ];
    for (trap, expected) in cases {
        assert_eq!(trap.prefix(), TRAP_LINE_PREFIX, "{trap:?}");
        assert_eq!(trap.line(), expected, "{trap:?}");
    }
}

#[test]
fn the_clif_route_uses_the_shared_trap_texts() {
    use super::text::{
        EXP_OVERFLOW, INTEGER_INDEX_OUT_OF_RANGE, LOG_NON_FINITE_RESULT,
        LOG_REQUIRES_POSITIVE_INPUT, MAIN_EXIT_OUT_OF_RANGE, OPTION_NONE_REQUIRED,
        RECOVERABLE_FAILURE_CHANNEL, SQRT_OF_NEGATIVE_FLOAT,
    };

    assert_eq!(SQRT_OF_NEGATIVE_FLOAT, "sqrt of negative float");
    assert_eq!(LOG_REQUIRES_POSITIVE_INPUT, "log requires positive input");
    assert_eq!(LOG_NON_FINITE_RESULT, "log produced non-finite result");
    assert_eq!(EXP_OVERFLOW, "exp overflow");
    assert_eq!(INTEGER_INDEX_OUT_OF_RANGE, "integer index out of range");
    assert_eq!(OPTION_NONE_REQUIRED, "none where a value is required");
    assert_eq!(MAIN_EXIT_OUT_OF_RANGE, "main exit code outside 0..255");
    assert_eq!(
        RECOVERABLE_FAILURE_CHANNEL,
        "recoverable runtime failure requires textus-compatible alternate-exit type"
    );
    assert_eq!(
        trap_line(&text::list_lift_length_mismatch("add")),
        "error: lista add length mismatch"
    );
    assert_eq!(
        trap_line(&text::sermo_route_before_provider("signum")),
        "error: sermo route signum before runner provider runtime"
    );
    assert_eq!(text::clif::TENSOR_HANDLE, "clif tensor handle");
    assert_eq!(
        trap_line(&text::tensor_conversion_element_count(3, 2)),
        "error: tensor conversion expected 3 elements, got 2"
    );
}

#[test]
fn window_traps_render_their_bounds_inside_the_error_line() {
    assert_eq!(
        Trap::ListWindowOutOfBounds {
            start: 0,
            end: 9,
            len: 3,
        }
        .line(),
        "error: list range 0‥9 outside 0‥3",
    );
    assert_eq!(
        Trap::TextWindowOutOfBounds {
            start: -1,
            end: 2,
            len: 4,
        }
        .line(),
        "error: text range -1‥2 outside 0‥4",
    );
}

#[test]
fn conversion_traps_render_the_shared_conversion_texts() {
    let cases = [
        (
            ConversionTrap::failed("textus", "numerus"),
            text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
        ),
        (
            ConversionTrap::out_of_range("textus", "numerus"),
            text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
        ),
        (
            ConversionTrap::failed("valor", "instans"),
            text::VALOR_TO_INSTANS_CONVERSION_FAILED,
        ),
        (
            ConversionTrap::failed("list<b8>", "textus"),
            text::BYTES_TO_TEXT_FAILED,
        ),
    ];
    for (conversion, expected) in cases {
        let trap = Trap::Conversion(conversion);
        assert_eq!(trap.prefix(), TRAP_LINE_PREFIX, "{trap:?}");
        assert_eq!(trap.line(), format!("error: {expected}"), "{trap:?}");
    }
}

#[test]
fn only_mori_and_a_failed_adfirma_use_the_abort_prefix() {
    let aborts = [
        (Trap::Mori("boom".to_owned()), "abort: boom"),
        (Trap::FailedAssertion(None), "abort: assertion failed"),
        (
            Trap::FailedAssertion(Some("values differ".to_owned())),
            "abort: values differ",
        ),
    ];
    for (trap, expected) in aborts {
        assert_eq!(trap.prefix(), ABORT_LINE_PREFIX, "{trap:?}");
        assert_eq!(trap.line(), expected, "{trap:?}");
    }
    let unhandled = Trap::UnhandledFailable("negative input".to_owned());
    assert_eq!(unhandled.prefix(), TRAP_LINE_PREFIX);
    assert_eq!(unhandled.line(), "error: negative input");
}
