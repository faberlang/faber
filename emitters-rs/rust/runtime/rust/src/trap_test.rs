use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::Trap;
use crate::trap::{fail, ok, ok_static, require, some, unreachable};

/// Run `f`, require a panic, and return its message text.
fn panic_text<R>(f: impl FnOnce() -> R) -> String {
    let Err(payload) = catch_unwind(AssertUnwindSafe(f)) else {
        panic!("expected a panic, none occurred")
    };
    if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&'static str>() {
        (*text).to_owned()
    } else {
        panic!("panic payload is neither String nor &str")
    }
}

const FIXED: &[(Trap, &str)] = &[
    (Trap::ListaIndex, "array index out of bounds"),
    (Trap::TextusIndex, "text index out of bounds"),
    (Trap::NegativeIndex, "expected non-negative integer index"),
    (Trap::AsciiIndex, "ascii index trap"),
    (Trap::OctetiIndex, "list<b8> index trap"),
    (Trap::TabulaKey, "map missing key"),
    (Trap::Nonnull, "unwrap of none"),
    (Trap::RangeStep, "range step must be positive"),
    (Trap::Lockstep, "iteration sources must have equal length"),
    (Trap::ListaLength, "list elementwise length mismatch"),
    (Trap::Capacity, "bounded list literal exceeds capacity"),
    (Trap::FailableCall, "failable call failed"),
    (
        Trap::Conversion("value", "integer"),
        "value to integer conversion failed",
    ),
    (
        Trap::OutOfRange("decimal", "integer"),
        "decimal to integer conversion out of range",
    ),
    (
        Trap::OutOfRange("integer", "integer"),
        "integer conversion out of range",
    ),
    (
        Trap::Other("channel materialization failed"),
        "channel materialization failed",
    ),
];

#[test]
fn every_trap_displays_its_exact_text() {
    for (trap, text) in FIXED {
        assert_eq!(trap.to_string(), *text);
    }
}

#[test]
fn equal_word_out_of_range_stays_in_the_conversion_class() {
    let trap = Trap::OutOfRange("integer", "integer");
    assert_eq!(trap.to_string(), "integer conversion out of range");
    assert_eq!(trap.exit_class(), crate::contract::trap::EXIT_CONVERSION);
}

#[test]
fn fail_panics_with_the_message() {
    assert_eq!(panic_text(|| fail("boom")), "boom");
    assert_eq!(
        panic_text(|| fail(Trap::ListaIndex)),
        "array index out of bounds"
    );
}

#[test]
fn some_returns_the_value_and_traps_on_none_like_option_expect() {
    assert_eq!(some(Some(7), Trap::ListaIndex), 7);
    for (trap, text) in FIXED {
        let ours = panic_text(|| some(None::<i32>, *trap));
        let std = panic_text(|| black_box(None::<i32>).expect(text));
        assert_eq!(ours, *text);
        assert_eq!(ours, std, "{trap:?} differs from Option::expect");
    }
}

#[test]
fn fail_result_returns_success_unchanged() {
    assert_eq!(crate::trap::fail_result::<_, &str>(Ok(7)), 7);
}

#[test]
fn fail_result_panics_with_the_display_payload() {
    assert_eq!(
        panic_text(|| crate::trap::fail_result::<(), _>(Err("negative input"))),
        "negative input"
    );
    assert_eq!(
        panic_text(|| {
            crate::trap::fail_result::<(), _>(Err(String::from("negative \"input\"\n")));
        }),
        "negative \"input\"\n"
    );
}

#[test]
fn fail_result_accepts_debug_only_error_carriers() {
    #[derive(Debug)]
    enum Error {
        Unavailable,
    }
    assert_eq!(
        panic_text(|| crate::trap::fail_result::<(), _>(Err(Error::Unavailable))),
        "Unavailable"
    );
}

#[test]
fn ok_returns_the_value_and_traps_on_err_like_result_expect() {
    assert_eq!(ok(Ok::<_, String>(7), Trap::FailableCall), 7);
    for (trap, text) in FIXED {
        let ours = panic_text(|| ok(Err::<i32, _>("bad input"), *trap));
        let std = panic_text(|| black_box(Err::<i32, _>("bad input")).expect(text));
        assert_eq!(ours, format!("{text}: \"bad input\""));
        assert_eq!(ours, std, "{trap:?} differs from Result::expect");
    }
}

#[test]
fn ok_uses_the_debug_form_of_the_error() {
    // Any `Debug` error: the text carries its `{:?}` form, not its `Display`.
    let ours = panic_text(|| {
        ok(
            Err::<(), _>((3_usize, "x")),
            Trap::Conversion("text", "integer"),
        );
    });
    assert_eq!(ours, "text to integer conversion failed: (3, \"x\")");
}

#[test]
fn ok_static_returns_the_value_and_traps_with_the_err_text() {
    assert_eq!(ok_static(Ok::<_, &'static str>(7)), 7);
    assert_eq!(
        panic_text(|| ok_static(Err::<i32, _>(
            "tensor construction element count does not match shape"
        ))),
        "tensor construction element count does not match shape"
    );
}

#[test]
fn require_passes_on_true_and_traps_on_false() {
    require(true, Trap::RangeStep);
    for (trap, text) in FIXED {
        assert_eq!(panic_text(|| require(false, *trap)), *text);
    }
}

#[test]
fn unreachable_names_the_broken_invariant() {
    assert_eq!(
        panic_text(|| unreachable("emitter lowered a hole")),
        "internal error: entered unreachable code: emitter lowered a hole"
    );
}

#[test]
fn the_oracle_substrings_survive_through_other() {
    for text in [
        "channel materialization failed",
        "does not fit in `i64`",
        "negative input",
        "tensor construction element count does not match shape",
    ] {
        assert_eq!(panic_text(|| fail(Trap::Other(text))), text);
    }
}

#[test]
fn canonical_conversion_labels_render_as_contract_words() {
    assert_eq!(
        Trap::Conversion("textus", "numerus").line(),
        "error[ERR016]: text to integer conversion failed"
    );
    assert_eq!(
        Trap::OutOfRange("numerus", "integer").line(),
        "error[ERR017]: integer conversion out of range"
    );
    assert_eq!(
        Trap::OutOfRange("fractus", "numerus").to_string(),
        "float to integer conversion out of range"
    );
    assert_eq!(
        Trap::Conversion("custom", "littera").to_string(),
        "custom to character conversion failed"
    );
}

#[test]
fn fault_display_covers_all_five_builtin_families_and_keeps_table_synced() {
    assert_eq!(crate::contract::trap::FAULT_CODES.len(), 37);
    assert_eq!(
        crate::contract::trap::fault_code("IoFault", "NotFound"),
        Some("ERR001")
    );
    assert_eq!(
        crate::contract::trap::fault_code("IoFault", "Cancelled"),
        Some("ERR015")
    );
    let cases = [
        (
            "ConversioFault",
            "Failed",
            "textus",
            "numerus",
            "[ERR016] text to integer conversion failed",
        ),
        (
            "ConversioFault",
            "Failed",
            "text",
            "integer",
            "[ERR016] text to integer conversion failed",
        ),
        (
            "ConversioFault",
            "OutOfRange",
            "textus",
            "numerus",
            "[ERR017] text to integer conversion out of range",
        ),
        (
            "ConversioFault",
            "OutOfRange",
            "fractus",
            "numerus",
            "[ERR017] float to integer conversion out of range",
        ),
        (
            "ConversioFault",
            "OutOfRange",
            "numerus",
            "integer",
            "[ERR017] integer conversion out of range",
        ),
        (
            "IndexFault",
            "NegativeIndex",
            "",
            "",
            "[ERR018] expected non-negative integer index",
        ),
        (
            "IndexFault",
            "ListIndexOutOfBounds",
            "",
            "",
            "[ERR019] array index out of bounds",
        ),
        (
            "IndexFault",
            "ListWindowOutOfBounds",
            "",
            "",
            "[ERR020] list window out of bounds",
        ),
        (
            "IndexFault",
            "TextIndexOutOfBounds",
            "",
            "",
            "[ERR021] text index out of bounds",
        ),
        (
            "IndexFault",
            "TextWindowOutOfBounds",
            "",
            "",
            "[ERR022] text window out of bounds",
        ),
        (
            "IndexFault",
            "BytesIndexOutOfBounds",
            "",
            "",
            "[ERR023] list<b8> index trap",
        ),
        (
            "IndexFault",
            "TensorStoreOutOfBounds",
            "",
            "",
            "[ERR024] tensor set invalid index",
        ),
        ("MapFault", "MissingKey", "", "", "[ERR025] map missing key"),
        (
            "MapFault",
            "ChangedDuringIteration",
            "",
            "",
            "[ERR026] map changed size during iteration",
        ),
        (
            "MapFault",
            "PushAtCapacity",
            "",
            "",
            "[ERR027] bounded collection push at capacity",
        ),
        (
            "RangeFault",
            "RangeStep",
            "",
            "",
            "[ERR028] range step must be positive",
        ),
        (
            "RangeFault",
            "IntervalStep",
            "",
            "",
            "[ERR029] interval step must be positive",
        ),
        (
            "RangeFault",
            "IntervalBoundsMonotonic",
            "",
            "",
            "[ERR030] interval bounds must be monotonic (start ≼ end)",
        ),
        (
            "RangeFault",
            "IntervalClampEmpty",
            "",
            "",
            "[ERR031] interval clamp produced an empty interval",
        ),
        (
            "ArithmeticaFault",
            "DivideByZero",
            "",
            "",
            "[ERR032] integer division failed",
        ),
        (
            "ArithmeticaFault",
            "Overflow",
            "",
            "",
            "[ERR033] integer overflow",
        ),
        (
            "ArithmeticaFault",
            "ModulusDivideByZero",
            "",
            "",
            "[ERR034] modular division failed",
        ),
        (
            "ArithmeticaFault",
            "NegativeShiftCount",
            "",
            "",
            "[ERR035] negative shift count",
        ),
        (
            "ArithmeticaFault",
            "ShiftCountTooLarge",
            "",
            "",
            "[ERR036] integer overflow",
        ),
        (
            "ArithmeticaFault",
            "NegativeExponent",
            "",
            "",
            "[ERR037] integer power failed: negative exponent",
        ),
    ];
    for (family, variant, from, to, expected) in cases {
        assert_eq!(
            crate::trap::fault_display(family, variant, from, to).as_deref(),
            Some(expected),
            "{family}.{variant}({from}, {to})"
        );
    }
    assert_eq!(
        crate::trap::fault_display("IoFault", "NotFound", "", ""),
        None
    );
    assert_eq!(
        crate::trap::fault_display("ConversioFault", "Unknown", "text", "integer"),
        None
    );
}
