use std::collections::HashSet;

use super::text;
use super::{
    ABORT_LINE_PREFIX, ConversionTrap, TRAP_LINE_PREFIX, TRAP_TABLE, Trap, TrapKind,
    abort_exit_class, abort_exit_status, arithmetic_fault_for_text, exit_class, exit_status,
    fault_code_kind, io_fault_kind, trap_line, trap_line_with_code,
};
use crate::fault_codes::{FAULT_CODES, fault_code};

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
    assert_eq!(text::UNWRAP_OF_NIHIL, "unwrap of none");
    assert_eq!(text::ASSERTION_FAILED, "assertion failed");
    assert_eq!(trap_line("integer overflow"), "error: integer overflow");
}

#[test]
fn remaining_runtime_traps_use_english_words() {
    assert_eq!(text::MAP_MISSING_KEY, "map missing key");
    assert_eq!(
        text::ASCII_PACK_NEGATIVE_SOURCE,
        "ascii packing cannot use a negative source"
    );
    assert_eq!(
        text::ASCII_PACK_WIDTH_OVERFLOW,
        "ascii packing exceeds the available width"
    );
    assert_eq!(
        text::FORMAT_VALUE_OPERAND,
        "value cannot be formatted with ¶"
    );
    assert_eq!(
        text::SORT_BY_KEYS_LENGTH_MISMATCH,
        "sort by keys length mismatch"
    );
    assert_eq!(
        text::SERMO_MATERIALIZATION_FAILED,
        "channel materialization failed"
    );
    assert_eq!(
        text::VALUE_OUTSIDE_KERNEL_VALOR_BRIDGE,
        "value variant is outside kernel value bridge"
    );
    assert_eq!(text::MAP_KEY_NOT_TEXTUS_VALOR, "map key is not text value");
    assert_eq!(text::SERMO_SEND_HALF_CLOSED, "send half-stream is closed");
    assert_eq!(
        text::SERMO_FLUSH_AFTER_CLOSED_SEND_HALF,
        "channel flush after closed send half"
    );
    assert_eq!(
        text::TENSOR_SHAPE_ELEMENT_NOT_NUMERUS,
        "tensor shape element is not integer"
    );
    assert_eq!(
        text::list_lift_length_mismatch("multiply"),
        "list multiply length mismatch"
    );
    assert_eq!(
        text::sermo_route_before_provider("other"),
        "channel route other before runner provider runtime"
    );
    assert_eq!(
        text::inf_digit_ceiling_exceeded(42),
        "inf size exhausted in text to inf: the digit token exceeds the runner ceiling of 42 digits"
    );
}

#[test]
fn conversion_failure_messages_match_the_runner_contract() {
    assert_eq!(
        super::text::TEXTUS_TO_NUMERUS_CONVERSION_FAILED,
        "text to integer conversion failed"
    );
    assert_eq!(
        super::text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE,
        "text to integer conversion out of range"
    );
    assert_eq!(
        super::text::VALOR_TO_INSTANS_CONVERSION_FAILED,
        "value to instant conversion failed"
    );
    assert_eq!(
        super::text::TEXTUS_TO_INSTANS_CONVERSION_FAILED,
        "text to instant conversion failed"
    );
    assert_eq!(
        super::text::VALOR_TO_GENUS_CONVERSION_FAILED,
        "value to record conversion failed"
    );
    assert_eq!(
        super::text::LITTERA_CONVERSION_FAILED,
        "character conversion failed"
    );
    assert_eq!(
        super::text::SERMO_REPLY_CONVERSION_FAILED,
        "channel reply conversion failed"
    );
    assert_eq!(
        super::text::BITS_LIST_LENGTH_MISMATCH,
        "bits list length mismatch"
    );
    assert_eq!(
        super::text::BYTES_VECTOR_LENGTH_MISMATCH,
        "list<b8> to vector length mismatch"
    );
    assert_eq!(
        super::text::VECTOR_BYTES_LENGTH_MISMATCH,
        "vector to list<b8> length mismatch"
    );
    assert_eq!(
        super::text::BYTES_TO_LISTA_REQUIRES_U8,
        "list<b8> to list conversion requires list<u8>"
    );
    assert_eq!(
        super::text::LIST_TO_BOUNDED_FAILED,
        "list to bounded list conversion failed"
    );
    assert_eq!(super::text::INVALID_REGEX_LITERAL, "invalid regex literal");
    assert_eq!(super::text::INTERVAL_STEP, "interval step must be positive");
}

#[test]
fn scalar_type_words_and_conversion_messages_are_english() {
    for (label, word) in [
        ("numerus", "integer"),
        ("fractus", "float"),
        ("textus", "text"),
        ("bivalens", "bool"),
        ("instans", "instant"),
        ("littera", "character"),
        ("decimal", "decimal"),
        ("valor", "value"),
        ("lista", "list"),
        ("verba", "words"),
        ("paginae", "pages"),
        ("tabula", "map"),
        ("genus", "record"),
        ("nihil", "none"),
        ("sermo", "channel"),
    ] {
        assert_eq!(super::text::type_word(label), word);
        assert_eq!(
            super::text::conversion_failed(label, "target"),
            format!("{word} to target conversion failed")
        );
    }
    for label in ["matrix", "bounded ascii", "bits", "target"] {
        assert_eq!(super::text::type_word(label), label);
    }
    assert_eq!(
        super::text::conversion_failed("lista", "verba"),
        "list to words conversion failed"
    );
    assert_eq!(
        super::text::conversion_failed("textus", "verba"),
        "text to words conversion failed"
    );
    assert_eq!(
        super::text::conversion_failed("lista", "paginae"),
        "list to pages conversion failed"
    );
    assert_eq!(
        super::text::conversion_out_of_range("numerus", "numerus"),
        "integer conversion out of range"
    );
}

#[test]
fn conversion_caller_labels_render_without_latin_scalar_words() {
    for label in super::text::CALLER_LABELS {
        for rendered in [
            super::text::conversion_failed(label, "probe"),
            super::text::conversion_failed("probe", label),
            super::text::conversion_out_of_range(label, "probe"),
            super::text::conversion_out_of_range("probe", label),
        ] {
            for latin in [
                "numerus", "fractus", "textus", "bivalens", "instans", "littera", "valor", "lista",
                "tabula", "genus", "sermo", "nihil", "verba", "paginae",
            ] {
                assert!(!rendered.contains(latin), "{label:?} rendered {rendered:?}");
            }
        }
    }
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

    assert_eq!(NUMERUS_DIVISION_FAILED, "integer division failed");
    assert_eq!(MODULUS_DIVISION_FAILED, "modular division failed");
    assert_eq!(INTERVAL_STEP, "interval step must be positive");
    assert_eq!(
        INTERVAL_BOUNDS_MONOTONIC,
        "interval bounds must be monotonic (start ≼ end)"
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
        "list to bounded list conversion failed"
    );
    assert_eq!(
        TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
        "text to bounded text conversion failed"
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
fn detail_free_window_texts_keep_the_site_identity_only() {
    use super::text::{LIST_WINDOW_OUT_OF_BOUNDS, TEXT_WINDOW_OUT_OF_BOUNDS};
    assert_eq!(LIST_WINDOW_OUT_OF_BOUNDS, "list window out of bounds");
    assert_eq!(TEXT_WINDOW_OUT_OF_BOUNDS, "text window out of bounds");
}

#[test]
fn carrier_text_is_the_bare_sentence_with_the_detail_free_windows() {
    assert_eq!(
        Trap::carrier_text("ConversioFault", "Failed", "textus", "numerus").as_deref(),
        Some("text to integer conversion failed")
    );
    assert_eq!(
        Trap::carrier_text("ConversioFault", "OutOfRange", "textus", "numerus").as_deref(),
        Some("text to integer conversion out of range")
    );
    assert_eq!(
        Trap::carrier_text("IndexFault", "ListWindowOutOfBounds", "", "").as_deref(),
        Some(super::text::LIST_WINDOW_OUT_OF_BOUNDS)
    );
    assert_eq!(
        Trap::carrier_text("IndexFault", "TextWindowOutOfBounds", "", "").as_deref(),
        Some(super::text::TEXT_WINDOW_OUT_OF_BOUNDS)
    );
    assert_eq!(
        Trap::carrier_text("IndexFault", "NegativeIndex", "", "").as_deref(),
        Some(super::text::NEGATIVE_INDEX)
    );
    assert_eq!(Trap::carrier_text("IoFault", "NotFound", "", ""), None);
}

#[test]
fn from_fault_parts_rebuilds_the_five_families_and_rejects_the_rest() {
    use super::ConversionTrap;
    for (family, variant, from, to, expected) in [
        (
            "ConversioFault",
            "Failed",
            "textus",
            "numerus",
            Trap::Conversion(ConversionTrap::failed("textus", "numerus")),
        ),
        (
            "ConversioFault",
            "OutOfRange",
            "numerus",
            "naturalis",
            Trap::Conversion(ConversionTrap::out_of_range("numerus", "naturalis")),
        ),
        ("IndexFault", "NegativeIndex", "a", "b", Trap::NegativeIndex),
        (
            "IndexFault",
            "ListIndexOutOfBounds",
            "a",
            "b",
            Trap::ListIndexOutOfBounds,
        ),
        (
            "IndexFault",
            "BytesIndexOutOfBounds",
            "a",
            "b",
            Trap::BytesIndexOutOfBounds,
        ),
        ("MapFault", "MissingKey", "a", "b", Trap::MapMissingKey),
        (
            "MapFault",
            "PushAtCapacity",
            "a",
            "b",
            Trap::BoundedCollectionPushAtCapacity,
        ),
        ("RangeFault", "RangeStep", "a", "b", Trap::RangeStep),
        (
            "RangeFault",
            "IntervalClampEmpty",
            "a",
            "b",
            Trap::IntervalClampEmpty,
        ),
        (
            "ArithmeticaFault",
            "Overflow",
            "a",
            "b",
            Trap::NumerusOverflow,
        ),
        (
            "ArithmeticaFault",
            "ShiftCountTooLarge",
            "a",
            "b",
            Trap::ShiftCountTooLarge,
        ),
        (
            "ArithmeticaFault",
            "NegativeShiftCount",
            "a",
            "b",
            Trap::NegativeShiftCount,
        ),
    ] {
        assert_eq!(
            Trap::from_fault_parts(family, variant, from, to),
            Some(expected),
            "{family}.{variant}"
        );
    }
    assert_eq!(
        Trap::from_fault_parts("IoFault", "NotFound", "a", "b"),
        None
    );
    assert_eq!(
        Trap::from_fault_parts("UnknownFault", "Overflow", "a", "b"),
        None
    );
    assert_eq!(
        Trap::from_fault_parts("IndexFault", "ListWindowOutOfBounds", "a", "b"),
        None
    );
}

#[test]
fn shift_count_and_overflow_have_distinct_codes() {
    let shift = Trap::from_fault_parts("ArithmeticaFault", "ShiftCountTooLarge", "", "")
        .expect("shift family member");
    let overflow = Trap::from_fault_parts("ArithmeticaFault", "Overflow", "", "")
        .expect("overflow family member");
    assert_eq!(shift.fault_code(), Some("ERR036"));
    assert_eq!(overflow.fault_code(), Some("ERR033"));
    assert_ne!(shift.fault_code(), overflow.fault_code());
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
            "error[ERR032]: integer division failed",
        ),
        (Trap::NumerusOverflow, "error[ERR033]: integer overflow"),
        (
            Trap::ModulusDivisionByZero,
            "error[ERR034]: modular division failed",
        ),
        (
            Trap::NegativeShiftCount,
            "error[ERR035]: negative shift count",
        ),
        (Trap::ShiftCountTooLarge, "error[ERR036]: integer overflow"),
        (
            Trap::NegativeExponent,
            "error[ERR037]: integer power failed: negative exponent",
        ),
        (
            Trap::NegativeIndex,
            "error[ERR018]: expected non-negative integer index",
        ),
        (
            Trap::ListIndexOutOfBounds,
            "error[ERR019]: array index out of bounds",
        ),
        (
            Trap::TextIndexOutOfBounds,
            "error[ERR021]: text index out of bounds",
        ),
        (
            Trap::BytesIndexOutOfBounds,
            "error[ERR023]: list<b8> index trap",
        ),
        (Trap::MapMissingKey, "error[ERR025]: map missing key"),
        (
            Trap::MapChangedDuringIteration,
            "error[ERR026]: map changed size during iteration",
        ),
        (
            Trap::BoundedCollectionPushAtCapacity,
            "error[ERR027]: bounded collection push at capacity",
        ),
        (
            Trap::RangeStep,
            "error[ERR028]: range step must be positive",
        ),
        (
            Trap::IntervalStep,
            "error[ERR029]: interval step must be positive",
        ),
        (
            Trap::IntervalBoundsMonotonic,
            "error[ERR030]: interval bounds must be monotonic (start ≼ end)",
        ),
        (
            Trap::IntervalClampEmpty,
            "error[ERR031]: interval clamp produced an empty interval",
        ),
        (Trap::UnwrapOfNihil, "error: unwrap of none"),
    ];
    for (trap, expected) in cases {
        assert_eq!(trap.prefix(), TRAP_LINE_PREFIX, "{trap:?}");
        // Every family-named failure carries its registry code on the line;
        // `UnwrapOfNihil` names no family and stays plain.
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
        "recoverable runtime failure requires text-compatible alternate-exit type"
    );
    assert_eq!(
        trap_line(&text::list_lift_length_mismatch("add")),
        "error: list add length mismatch"
    );
    assert_eq!(
        trap_line(&text::sermo_route_before_provider("signum")),
        "error: channel route signum before runner provider runtime"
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
        "error[ERR020]: list range 0‥9 outside 0‥3",
    );
    assert_eq!(
        Trap::TextWindowOutOfBounds {
            start: -1,
            end: 2,
            len: 4,
        }
        .line(),
        "error[ERR022]: text range -1‥2 outside 0‥4",
    );
}

#[test]
fn conversion_fault_display_uses_registry_codes_and_site_types() {
    let cases = [
        (
            ConversionTrap::failed("textus", "numerus"),
            "[ERR016] text to integer conversion failed",
        ),
        (
            ConversionTrap::out_of_range("textus", "numerus"),
            "[ERR017] text to integer conversion out of range",
        ),
        (
            ConversionTrap::failed("lista", "verba"),
            "[ERR016] list to words conversion failed",
        ),
        (
            ConversionTrap::failed("lista", "paginae"),
            "[ERR016] list to pages conversion failed",
        ),
        (
            ConversionTrap::out_of_range("lista", "paginae"),
            "[ERR017] list to pages conversion out of range",
        ),
        (
            ConversionTrap::out_of_range("numerus", "numerus"),
            "[ERR017] integer conversion out of range",
        ),
    ];
    for (fault, expected) in cases {
        assert_eq!(fault.fault_display().as_deref(), Some(expected));
    }
    let other = ConversionTrap::failed("valor", "instans");
    assert_eq!(
        other.fault_display(),
        Some(format!("[ERR016] {}", other.text()))
    );
}

#[test]
fn conversion_fault_identity_round_trips_and_rejects_other_faults() {
    for fault in [
        ConversionTrap::failed("textus", "numerus"),
        ConversionTrap::out_of_range("numerus", "naturalis"),
    ] {
        let (family, variant) = fault.fault_identity();
        let (from, to) = match &fault {
            ConversionTrap::Failed { from, to } | ConversionTrap::OutOfRange { from, to } => {
                (from, to)
            }
        };
        assert_eq!(
            ConversionTrap::from_fault_identity(family, variant, from, to),
            Some(fault.clone())
        );
    }
    assert_eq!(
        ConversionTrap::from_fault_identity("IndexFault", "Failed", "a", "b"),
        None
    );
    assert_eq!(
        ConversionTrap::from_fault_identity("ConversioFault", "Unknown", "a", "b"),
        None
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
        // ConversioFault.Failed (ERR016) and ConversioFault.OutOfRange
        // (ERR017) carry their code on the line.
        let code = if expected == text::TEXTUS_TO_NUMERUS_CONVERSION_OUT_OF_RANGE {
            "ERR017"
        } else {
            "ERR016"
        };
        assert_eq!(
            trap.line(),
            format!("error[{code}]: {expected}"),
            "{trap:?}"
        );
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

/// Every `Trap` a fault family names, with its declared identity.
fn familied_traps() -> Vec<(&'static str, Trap, (&'static str, &'static str))> {
    vec![
        (
            "divide by zero",
            Trap::NumerusDivisionByZero,
            ("ArithmeticaFault", "DivideByZero"),
        ),
        (
            "overflow",
            Trap::NumerusOverflow,
            ("ArithmeticaFault", "Overflow"),
        ),
        (
            "modulus divide by zero",
            Trap::ModulusDivisionByZero,
            ("ArithmeticaFault", "ModulusDivideByZero"),
        ),
        (
            "negative shift count",
            Trap::NegativeShiftCount,
            ("ArithmeticaFault", "NegativeShiftCount"),
        ),
        (
            "shift count too large",
            Trap::ShiftCountTooLarge,
            ("ArithmeticaFault", "ShiftCountTooLarge"),
        ),
        (
            "negative exponent",
            Trap::NegativeExponent,
            ("ArithmeticaFault", "NegativeExponent"),
        ),
        (
            "negative index",
            Trap::NegativeIndex,
            ("IndexFault", "NegativeIndex"),
        ),
        (
            "list index out of bounds",
            Trap::ListIndexOutOfBounds,
            ("IndexFault", "ListIndexOutOfBounds"),
        ),
        (
            "list window out of bounds",
            Trap::ListWindowOutOfBounds {
                start: 3,
                end: 7,
                len: 5,
            },
            ("IndexFault", "ListWindowOutOfBounds"),
        ),
        (
            "text index out of bounds",
            Trap::TextIndexOutOfBounds,
            ("IndexFault", "TextIndexOutOfBounds"),
        ),
        (
            "text window out of bounds",
            Trap::TextWindowOutOfBounds {
                start: 2,
                end: 9,
                len: 4,
            },
            ("IndexFault", "TextWindowOutOfBounds"),
        ),
        (
            "bytes index out of bounds",
            Trap::BytesIndexOutOfBounds,
            ("IndexFault", "BytesIndexOutOfBounds"),
        ),
        (
            "tensor store out of bounds",
            Trap::TensorStoreOutOfBounds,
            ("IndexFault", "TensorStoreOutOfBounds"),
        ),
        (
            "map missing key",
            Trap::MapMissingKey,
            ("MapFault", "MissingKey"),
        ),
        (
            "map changed during iteration",
            Trap::MapChangedDuringIteration,
            ("MapFault", "ChangedDuringIteration"),
        ),
        (
            "bounded push at capacity",
            Trap::BoundedCollectionPushAtCapacity,
            ("MapFault", "PushAtCapacity"),
        ),
        ("range step", Trap::RangeStep, ("RangeFault", "RangeStep")),
        (
            "interval step",
            Trap::IntervalStep,
            ("RangeFault", "IntervalStep"),
        ),
        (
            "interval bounds monotonic",
            Trap::IntervalBoundsMonotonic,
            ("RangeFault", "IntervalBoundsMonotonic"),
        ),
        (
            "interval clamp empty",
            Trap::IntervalClampEmpty,
            ("RangeFault", "IntervalClampEmpty"),
        ),
        (
            "conversion failed",
            Trap::Conversion(ConversionTrap::failed("textus", "i32")),
            ("ConversioFault", "Failed"),
        ),
        (
            "conversion out of range",
            Trap::Conversion(ConversionTrap::out_of_range("textus", "i32")),
            ("ConversioFault", "OutOfRange"),
        ),
    ]
}

#[test]
fn every_family_failure_carries_its_declared_identity() {
    // The identity is the declared (family, variant) pair, and every pair
    // has its registry row: the fault code is present and the line is the
    // coded form, never the plain prefix. The code is display-only
    // plumbing; the exit status never carries it.
    for (what, trap, identity) in familied_traps() {
        let (family, variant) = identity;
        let code = fault_code(family, variant)
            .unwrap_or_else(|| panic!("{what}: {family}/{variant} has no registry row"));
        assert_eq!(trap.fault_identity(), Some(identity), "{what}");
        assert_eq!(trap.fault_code(), Some(code), "{what}");
        assert_eq!(
            trap.line(),
            trap_line_with_code(code, &trap.text()),
            "{what}"
        );
    }
}

/// A registered fault code rides the stderr line in brackets. The built-in
/// rows are withheld today, so the form is pinned through the formatter
/// directly, with registered codes: one code space, the registry's, and the
/// same `error` word as the plain line. The code is display-only plumbing:
/// the exit status never carries it.
#[test]
fn the_trap_line_carries_a_registered_code_in_brackets() {
    assert_eq!(
        trap_line_with_code("ERR001", "not found"),
        "error[ERR001]: not found",
    );
    let text = "text to integer conversion failed";
    assert_eq!(
        trap_line_with_code("ERR015", text),
        format!("error[ERR015]: {text}"),
    );
    // One definition of the line word: removing the bracketed code from a
    // coded line yields exactly the plain trap line.
    assert_eq!(
        trap_line_with_code("ERR007", text).replacen("[ERR007]", "", 1),
        trap_line(text),
    );
}

/// The `(family, variant)` pairs declared in `runtime/faults.fab`, parsed
/// the way `scripta/check-fault-registry.py` parses a fault file: `#`
/// comments stripped, a `union <Name> {` header, an identifier at
/// union-member depth opening a variant, payload braces nesting past it.
fn declared_fault_pairs() -> Vec<(String, String)> {
    let mut declared = Vec::new();
    let mut family: Option<String> = None;
    let mut depth = 0usize;
    for line in include_str!("../../../runtime/faults.fab").lines() {
        if line.trim_start().starts_with('#') {
            continue;
        }
        match family {
            None => {
                let Some(rest) = line.trim_start().strip_prefix("union ") else {
                    continue;
                };
                let Some(brace) = rest.find('{') else {
                    continue;
                };
                family = Some(rest[..brace].trim().to_owned());
                depth = 1;
            }
            Some(_) => {
                let at_union_member = depth == 1;
                depth += line.matches('{').count();
                depth -= line.matches('}').count();
                if !at_union_member {
                    continue;
                }
                let trimmed = line.trim_start();
                if trimmed.starts_with('}') {
                    family = None;
                    depth = 0;
                    continue;
                }
                let name: String = trimmed
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                assert!(!name.is_empty(), "runtime/faults.fab: no variant on {line}");
                declared.push((family.clone().expect("family at member depth"), name));
            }
        }
    }
    declared
}

#[test]
fn runtime_faults_declares_exactly_the_familied_pairs() {
    // While the proposed unions file carries no registry rows the stage-1
    // gate does not audit it, so this test pins it to the identities `Trap`
    // names: a pair on either side alone is drift.
    let mut declared = declared_fault_pairs();
    declared.sort();
    let mut familied: Vec<(String, String)> = familied_traps()
        .into_iter()
        .map(|(_, _, (family, variant))| (family.to_owned(), variant.to_owned()))
        .collect();
    familied.sort();
    assert_eq!(declared, familied);
}

#[test]
fn only_the_uncatchable_and_unfamilied_kinds_lack_a_fault_identity() {
    let without = [
        Trap::Mori("boom".to_owned()),
        Trap::FailedAssertion(None),
        Trap::UnhandledFailable("negative input".to_owned()),
        Trap::UnwrapOfNihil,
    ];
    for trap in without {
        assert_eq!(trap.fault_identity(), None, "{trap:?}");
        assert_eq!(trap.fault_code(), None, "{trap:?}");
    }
}

/// Source file extensions each runtime route keeps its hand-copied trap words in.
fn runtime_sources(root: &std::path::Path, suffix: &str, is_test: fn(&str) -> bool) -> String {
    let mut text = String::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if !name.ends_with(suffix) || is_test(name) {
                continue;
            }
            if let Ok(source) = std::fs::read_to_string(&path) {
                text.push_str(&source);
                text.push('\n');
            }
        }
    }
    text
}

#[test]
fn every_runtime_route_carries_the_english_arithmetic_and_index_texts() {
    // The binary does not know the locale, so these four phrases are English in
    // every locale. The C route keeps its own copy of the words (the contract
    // cannot be linked from C), the Go route writes the shared constant into its
    // generated code, and the TypeScript and Rust routes take bounds that cannot
    // reach the index trap at all. A change to the shared constants must reach
    // the routes that carry the text, and the retired Latin wording must not
    // survive on any route.
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let routes = [
        (
            "C",
            vec![runtime_sources(&root.join("runtime/c"), ".inc", |_| false)],
            vec!["expected non-negative integer index"],
        ),
        (
            "Go",
            vec![
                runtime_sources(&root.join("runtime/go"), ".go", |name| {
                    name.ends_with("_test.go")
                }),
                runtime_sources(&root.join("crates/radix-hir-go/src"), ".rs", |name| {
                    name.ends_with("_test.rs")
                }),
            ],
            vec!["trap::text::NEGATIVE_INDEX"],
        ),
        (
            "TypeScript",
            vec![runtime_sources(
                &root.join("runtime/typescript"),
                ".ts",
                |name| name.ends_with(".test.ts"),
            )],
            vec![],
        ),
        (
            "Rust",
            vec![runtime_sources(
                &root.join("runtime/rust/src"),
                ".rs",
                |name| name.ends_with("_test.rs"),
            )],
            vec![],
        ),
    ];
    for (route, sources, index_phrases) in routes {
        let text = sources.concat();
        assert!(!text.is_empty(), "runtime route {route} has no source text");
        for phrase in [
            "integer overflow",
            "integer division failed",
            "integer power failed: negative exponent",
        ]
        .into_iter()
        .chain(index_phrases)
        {
            assert!(
                text.contains(phrase),
                "runtime route {route} lacks {phrase:?}"
            );
        }
        for retired in [
            &["numerus", "overflow"][..],
            &["numerus", "division", "failed"][..],
            &["numerus", "potentia", "failed"][..],
            &["non-negative", "numerus", "index"][..],
        ] {
            let retired = retired.join(" ");
            assert!(
                !text.contains(&retired),
                "runtime route {route} still carries the retired phrase {retired:?}"
            );
        }
    }
}

#[test]
fn tensor_construction_count_text_is_english() {
    assert_eq!(
        text::TENSOR_CONSTRUCTION_COUNT_MISMATCH,
        "tensor construction element count does not match shape"
    );
}

#[test]
fn tensor_gather_non_integer_text() {
    assert_eq!(
        text::tensor_gather_non_integer("Float(1.5)"),
        "tensor gather id is not an integer: Float(1.5)"
    );
}

#[test]
fn arithmetic_fault_for_text_resolves_the_shared_sentences_to_registered_codes() {
    for (sentence, identity, code) in [
        (
            text::NUMERUS_DIVISION_FAILED,
            ("ArithmeticaFault", "DivideByZero"),
            "ERR032",
        ),
        (
            text::NUMERUS_OVERFLOW,
            ("ArithmeticaFault", "Overflow"),
            "ERR033",
        ),
        (
            text::MODULUS_DIVISION_FAILED,
            ("ArithmeticaFault", "ModulusDivideByZero"),
            "ERR034",
        ),
        (
            text::NEGATIVE_SHIFT_COUNT,
            ("ArithmeticaFault", "NegativeShiftCount"),
            "ERR035",
        ),
        (
            text::NEGATIVE_EXPONENT,
            ("ArithmeticaFault", "NegativeExponent"),
            "ERR037",
        ),
    ] {
        let trap = arithmetic_fault_for_text(sentence).expect("a registered arithmetic sentence");
        assert_eq!(trap.fault_identity(), Some(identity));
        assert_eq!(trap.fault_code(), Some(code));
        assert_eq!(trap.line(), format!("error[{code}]: {sentence}"));
    }
    // The shift-count variant shares the overflow sentence and must be named directly.
    assert_eq!(Trap::ShiftCountTooLarge.fault_code(), Some("ERR036"));
    assert!(arithmetic_fault_for_text(text::RANGE_STEP).is_none());
    assert!(arithmetic_fault_for_text("integer overflow ").is_none());
    assert!(arithmetic_fault_for_text("").is_none());
}
