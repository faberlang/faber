//! Structural tests for the host ABI symbol table.

use super::{GRADIENT_SYMBOL_ROWS, SYMBOL_ROWS};
use std::collections::HashMap;

fn all_rows() -> impl Iterator<Item = &'static (&'static str, &'static str)> {
    SYMBOL_ROWS.iter().chain(GRADIENT_SYMBOL_ROWS)
}

#[test]
fn genus_field_policy_family_is_a_closed_two_row_contract() {
    // The genus field-layout contract consumed by `valor_get_genus` callers:
    // two codes, derived from one declaration list. The LLVM emitter and the
    // host descriptor-table callers read these codes by name.
    use super::{
        GENUS_FIELD_POLICY_DEFAULTABLE, GENUS_FIELD_POLICY_MANDATORY, GENUS_FIELD_POLICY_ROWS,
    };
    assert_eq!(
        GENUS_FIELD_POLICY_ROWS,
        &[
            ("GENUS_FIELD_POLICY_MANDATORY", 0u32),
            ("GENUS_FIELD_POLICY_DEFAULTABLE", 1u32)
        ]
    );
    assert_eq!(u32::from(GENUS_FIELD_POLICY_MANDATORY), 0);
    assert_eq!(u32::from(GENUS_FIELD_POLICY_DEFAULTABLE), 1);
}

#[test]
fn magnus_value_kind_is_a_distinct_pointer_carrier_row() {
    use super::{VALUE_KIND_MAGNUS, VALUE_KIND_ROWS};

    assert_eq!(VALUE_KIND_MAGNUS, 19);
    assert!(
        VALUE_KIND_ROWS
            .iter()
            .any(|(name, value)| *name == "VALUE_KIND_MAGNUS" && *value == 19)
    );
}

#[test]
fn inf_operation_codes_are_the_runtime_contract() {
    use super::{
        FaberRtInfBinaryOpV1, FaberRtInfFloatRoundingV1, FaberRtInfShiftDirectionV1,
        INF_BINARY_ADD, INF_BINARY_DIV, INF_BINARY_MOD, INF_BINARY_MUL, INF_BINARY_OP_ROWS,
        INF_BINARY_SUB, INF_FLOAT_ROUND_CEIL, INF_FLOAT_ROUND_FLOOR, INF_FLOAT_ROUND_HALF_EVEN,
        INF_FLOAT_ROUND_TRUNC, INF_FLOAT_ROUNDING_ROWS, INF_SHIFT_DIRECTION_ROWS, INF_SHIFT_LEFT,
        INF_SHIFT_RIGHT,
    };
    assert_eq!(
        INF_BINARY_OP_ROWS,
        &[
            ("INF_BINARY_ADD", 0),
            ("INF_BINARY_SUB", 1),
            ("INF_BINARY_MUL", 2),
            ("INF_BINARY_DIV", 3),
            ("INF_BINARY_MOD", 4),
        ]
    );
    assert_eq!(
        INF_FLOAT_ROUNDING_ROWS,
        &[
            ("INF_FLOAT_ROUND_FLOOR", 0),
            ("INF_FLOAT_ROUND_CEIL", 1),
            ("INF_FLOAT_ROUND_HALF_EVEN", 2),
            ("INF_FLOAT_ROUND_TRUNC", 3),
        ]
    );
    assert_eq!(
        INF_SHIFT_DIRECTION_ROWS,
        &[("INF_SHIFT_LEFT", 0), ("INF_SHIFT_RIGHT", 1)]
    );
    let _: FaberRtInfBinaryOpV1 = INF_BINARY_ADD;
    let _: FaberRtInfBinaryOpV1 = INF_BINARY_SUB;
    let _: FaberRtInfBinaryOpV1 = INF_BINARY_MUL;
    let _: FaberRtInfBinaryOpV1 = INF_BINARY_DIV;
    let _: FaberRtInfBinaryOpV1 = INF_BINARY_MOD;
    let _: FaberRtInfFloatRoundingV1 = INF_FLOAT_ROUND_FLOOR;
    let _: FaberRtInfFloatRoundingV1 = INF_FLOAT_ROUND_CEIL;
    let _: FaberRtInfFloatRoundingV1 = INF_FLOAT_ROUND_HALF_EVEN;
    let _: FaberRtInfFloatRoundingV1 = INF_FLOAT_ROUND_TRUNC;
    let _: FaberRtInfShiftDirectionV1 = INF_SHIFT_LEFT;
    let _: FaberRtInfShiftDirectionV1 = INF_SHIFT_RIGHT;
}

#[test]
fn cursor_stream_has_no_shared_symbol_row() {
    assert!(
        !all_rows().any(|(_, symbol)| symbol.starts_with("__faber_rt_v1_cursor_")),
        "cursor-stream hosts are no longer part of the shared ABI symbol family"
    );
}

#[test]
fn symbol_names_and_values_are_unique() {
    let mut by_name: HashMap<&str, &str> = HashMap::new();
    let mut by_value: HashMap<&str, &str> = HashMap::new();
    for (name, value) in all_rows() {
        assert!(
            by_name.insert(name, value).is_none(),
            "duplicate constant name {name}"
        );
        if let Some(previous) = by_value.insert(value, name) {
            panic!("symbol {value} is declared twice: {previous} and {name}");
        }
    }
}

#[test]
fn new_runtime_rows_have_their_stable_link_names() {
    use super::{
        SYMBOL_ASCII_I64, SYMBOL_FLOAT_STORE_MESSAGE, SYMBOL_FORMAT_I64_I64_I64_I64,
        SYMBOL_INF_BINARY, SYMBOL_INF_COMPARE, SYMBOL_INF_FLOAT_COMPARE, SYMBOL_INF_FROM_FLOAT,
        SYMBOL_INF_INT, SYMBOL_INF_NEG, SYMBOL_INF_PARSE, SYMBOL_INF_SHIFT, SYMBOL_INF_TEXT,
        SYMBOL_INF_TO_FLOAT, SYMBOL_INF_WIDE, SYMBOL_NATIVE_LANES, SYMBOL_NATIVE_TENSORS_DATA,
        SYMBOL_NATIVE_TENSORS_FINISH, SYMBOL_NATIVE_TENSORS_PREPARE, SYMBOL_SCALAR_MATH_LN,
        SYMBOL_SERMO_RELEASE_STORAGE, SYMBOL_TRAP_FLOAT_STORE, SYMBOL_TRAP_STORE,
        SYMBOL_TRAP_STORE_WIDE,
    };

    for (name, symbol) in [
        ("SYMBOL_ASCII_I64", SYMBOL_ASCII_I64),
        (
            "SYMBOL_FORMAT_I64_I64_I64_I64",
            SYMBOL_FORMAT_I64_I64_I64_I64,
        ),
        ("SYMBOL_SERMO_RELEASE_STORAGE", SYMBOL_SERMO_RELEASE_STORAGE),
        ("SYMBOL_SCALAR_MATH_LN", SYMBOL_SCALAR_MATH_LN),
        ("SYMBOL_INF_INT", SYMBOL_INF_INT),
        ("SYMBOL_INF_WIDE", SYMBOL_INF_WIDE),
        ("SYMBOL_INF_PARSE", SYMBOL_INF_PARSE),
        ("SYMBOL_INF_FROM_FLOAT", SYMBOL_INF_FROM_FLOAT),
        ("SYMBOL_INF_BINARY", SYMBOL_INF_BINARY),
        ("SYMBOL_INF_SHIFT", SYMBOL_INF_SHIFT),
        ("SYMBOL_INF_NEG", SYMBOL_INF_NEG),
        ("SYMBOL_INF_COMPARE", SYMBOL_INF_COMPARE),
        ("SYMBOL_INF_TEXT", SYMBOL_INF_TEXT),
        ("SYMBOL_INF_TO_FLOAT", SYMBOL_INF_TO_FLOAT),
        ("SYMBOL_INF_FLOAT_COMPARE", SYMBOL_INF_FLOAT_COMPARE),
        ("SYMBOL_NATIVE_LANES", SYMBOL_NATIVE_LANES),
        (
            "SYMBOL_NATIVE_TENSORS_PREPARE",
            SYMBOL_NATIVE_TENSORS_PREPARE,
        ),
        ("SYMBOL_NATIVE_TENSORS_DATA", SYMBOL_NATIVE_TENSORS_DATA),
        ("SYMBOL_NATIVE_TENSORS_FINISH", SYMBOL_NATIVE_TENSORS_FINISH),
        ("SYMBOL_TRAP_STORE", SYMBOL_TRAP_STORE),
        ("SYMBOL_TRAP_STORE_WIDE", SYMBOL_TRAP_STORE_WIDE),
        ("SYMBOL_TRAP_FLOAT_STORE", SYMBOL_TRAP_FLOAT_STORE),
        ("SYMBOL_FLOAT_STORE_MESSAGE", SYMBOL_FLOAT_STORE_MESSAGE),
    ] {
        assert!(
            all_rows().any(|(row_name, row_symbol)| *row_name == name && *row_symbol == symbol),
            "missing {name} ({symbol}) from ABI symbol rows"
        );
    }
}

#[test]
fn escape_and_match_accessors_have_one_spelling() {
    let count = |symbol: &str| all_rows().filter(|(_, value)| *value == symbol).count();
    for shared in [
        "__faber_rt_v1_text_escape",
        "__faber_rt_v1_match_text",
        "__faber_rt_v1_match_start",
        "__faber_rt_v1_match_end",
        "__faber_rt_v1_match_group",
        "__faber_rt_v1_match_named",
    ] {
        assert_eq!(count(shared), 1, "{shared} must be one row");
    }
}

#[test]
fn regex_family_rows_are_operations_on_the_regex_value() {
    // `regex_*` names operations whose receiver is the regex value; escape
    // belongs to `text_*` and the match accessors to `match_*`.
    const REGEX_RECEIVER_OPERATIONS: &[&str] = &[
        "from_text",
        "from_ascii",
        "get_text",
        "literal_1_ptr_to_ptr",
        "matches",
        "find",
        "find_all",
        "split",
        "replace",
        "replace_each",
    ];
    for (name, value) in all_rows() {
        if let Some(operation) = value.strip_prefix("__faber_rt_v1_regex_") {
            assert!(
                REGEX_RECEIVER_OPERATIONS.contains(&operation),
                "{name} ({value}) is not an operation on the regex value"
            );
        }
    }
}

#[test]
fn sermo_math_and_window_rows_have_expected_link_names() {
    use super::{
        SYMBOL_APPROX_INT, SYMBOL_ARRAY_SUM_U64, SYMBOL_ARRAY_WINDOW, SYMBOL_FLOAT_ATAN2,
        SYMBOL_FLOAT_HYPOT, SYMBOL_FLOAT_REM, SYMBOL_FLOAT_SINCOS, SYMBOL_MAP_SET_KEY_DESC,
        SYMBOL_MATH_F64, SYMBOL_SERMO_FAILED, SYMBOL_SERMO_FAULT_MESSAGE,
        SYMBOL_SERMO_FAULT_RECORD, SYMBOL_SERMO_INTEGER_STATUS, SYMBOL_SERMO_MATERIALIZE_INTEGER,
        SYMBOL_SERMO_OPEN_HANDLER, SYMBOL_SERMO_SET_HANDLER_ERROR, SYMBOL_SERMO_SET_HANDLER_REPLY,
        SYMBOL_TEXT_RANGE,
    };

    for (name, symbol) in [
        ("SYMBOL_SERMO_OPEN_HANDLER", SYMBOL_SERMO_OPEN_HANDLER),
        (
            "SYMBOL_SERMO_SET_HANDLER_REPLY",
            SYMBOL_SERMO_SET_HANDLER_REPLY,
        ),
        (
            "SYMBOL_SERMO_SET_HANDLER_ERROR",
            SYMBOL_SERMO_SET_HANDLER_ERROR,
        ),
        ("SYMBOL_SERMO_FAILED", SYMBOL_SERMO_FAILED),
        ("SYMBOL_SERMO_FAULT_RECORD", SYMBOL_SERMO_FAULT_RECORD),
        ("SYMBOL_SERMO_FAULT_MESSAGE", SYMBOL_SERMO_FAULT_MESSAGE),
        (
            "SYMBOL_SERMO_MATERIALIZE_INTEGER",
            SYMBOL_SERMO_MATERIALIZE_INTEGER,
        ),
        ("SYMBOL_SERMO_INTEGER_STATUS", SYMBOL_SERMO_INTEGER_STATUS),
        (
            "SYMBOL_SERMO_MATERIALIZE_STRS",
            super::SYMBOL_SERMO_MATERIALIZE_STRS,
        ),
        (
            "SYMBOL_SERMO_MATERIALIZE_BYTES",
            super::SYMBOL_SERMO_MATERIALIZE_BYTES,
        ),
        ("SYMBOL_SERMO_SEND", super::SYMBOL_SERMO_SEND),
        ("SYMBOL_SERMO_FLUSH", super::SYMBOL_SERMO_FLUSH),
        ("SYMBOL_SERMO_FINISH", super::SYMBOL_SERMO_FINISH),
        ("SYMBOL_SERMO_CLOSE", super::SYMBOL_SERMO_CLOSE),
        (
            "SYMBOL_SERMO_CLOSE_FAILED",
            super::SYMBOL_SERMO_CLOSE_FAILED,
        ),
        ("SYMBOL_SERMO_CLOSE_ERROR", super::SYMBOL_SERMO_CLOSE_ERROR),
        ("SYMBOL_SERMO_RECEIVE", super::SYMBOL_SERMO_RECEIVE),
        ("SYMBOL_SERMO_ROUTE", super::SYMBOL_SERMO_ROUTE),
        ("SYMBOL_SERMO_ID", super::SYMBOL_SERMO_ID),
        ("SYMBOL_MATH_F64", SYMBOL_MATH_F64),
        ("SYMBOL_FLOAT_ATAN2", SYMBOL_FLOAT_ATAN2),
        ("SYMBOL_FLOAT_HYPOT", SYMBOL_FLOAT_HYPOT),
        ("SYMBOL_FLOAT_REM", SYMBOL_FLOAT_REM),
        ("SYMBOL_FLOAT_SINCOS", SYMBOL_FLOAT_SINCOS),
        ("SYMBOL_APPROX_INT", SYMBOL_APPROX_INT),
        ("SYMBOL_TEXT_RANGE", SYMBOL_TEXT_RANGE),
        ("SYMBOL_ARRAY_WINDOW", SYMBOL_ARRAY_WINDOW),
        ("SYMBOL_ARRAY_SUM_U64", SYMBOL_ARRAY_SUM_U64),
        ("SYMBOL_MAP_SET_KEY_DESC", SYMBOL_MAP_SET_KEY_DESC),
        ("SYMBOL_TENSOR_EMPTY", super::SYMBOL_TENSOR_EMPTY),
        ("SYMBOL_TENSOR_FORMAT", super::SYMBOL_TENSOR_FORMAT),
        ("SYMBOL_TENSOR_WHOLE_EQ", super::SYMBOL_TENSOR_WHOLE_EQ),
        (
            "SYMBOL_TENSOR_FROM_FLAT_CELLS",
            super::SYMBOL_TENSOR_FROM_FLAT_CELLS,
        ),
        (
            "SYMBOL_VALOR_STRUCT_FROM_LEDGER",
            super::SYMBOL_VALOR_STRUCT_FROM_LEDGER,
        ),
        (
            "SYMBOL_VALOR_IS_GENUS_OR_MAP",
            super::SYMBOL_VALOR_IS_GENUS_OR_MAP,
        ),
        (
            "SYMBOL_VALOR_GET_STRUCT_MAP_OR",
            super::SYMBOL_VALOR_GET_STRUCT_MAP_OR,
        ),
        ("SYMBOL_PAGES_ZERO", super::SYMBOL_PAGES_ZERO),
        ("SYMBOL_PAGES_CLONE", super::SYMBOL_PAGES_CLONE),
        ("SYMBOL_PAGES_EQ", super::SYMBOL_PAGES_EQ),
        ("SYMBOL_PAGES_BITOP", super::SYMBOL_PAGES_BITOP),
        ("SYMBOL_PAGES_GET", super::SYMBOL_PAGES_GET),
        ("SYMBOL_PAGES_TO_W32_LIST", super::SYMBOL_PAGES_TO_W32_LIST),
        (
            "SYMBOL_PAGES_FROM_W32_LIST",
            super::SYMBOL_PAGES_FROM_W32_LIST,
        ),
        ("SYMBOL_PAGES_TO_B32_LIST", super::SYMBOL_PAGES_TO_B32_LIST),
        (
            "SYMBOL_PAGES_FROM_B32_LIST",
            super::SYMBOL_PAGES_FROM_B32_LIST,
        ),
        ("SYMBOL_PAGES_TO_B8_LIST", super::SYMBOL_PAGES_TO_B8_LIST),
        (
            "SYMBOL_PAGES_FROM_B8_LIST",
            super::SYMBOL_PAGES_FROM_B8_LIST,
        ),
        ("SYMBOL_PAGES_TO_BYTES", super::SYMBOL_PAGES_TO_BYTES),
        ("SYMBOL_PAGES_FROM_BYTES", super::SYMBOL_PAGES_FROM_BYTES),
        ("SYMBOL_PAGES_FORMAT", super::SYMBOL_PAGES_FORMAT),
        ("SYMBOL_MATRIX_NEW", super::SYMBOL_MATRIX_NEW),
        ("SYMBOL_MATRIX_GET", super::SYMBOL_MATRIX_GET),
        ("SYMBOL_MATRIX_SET", super::SYMBOL_MATRIX_SET),
        ("SYMBOL_MATRIX_EQ", super::SYMBOL_MATRIX_EQ),
        ("SYMBOL_MATRIX_COMPARE", super::SYMBOL_MATRIX_COMPARE),
        ("SYMBOL_MATRIX_FORMAT", super::SYMBOL_MATRIX_FORMAT),
        ("SYMBOL_MATRIX_DUPLICATE", super::SYMBOL_MATRIX_DUPLICATE),
        ("SYMBOL_VALOR_U64", super::SYMBOL_VALOR_U64),
        ("SYMBOL_VALOR_GET_U64_OR", super::SYMBOL_VALOR_GET_U64_OR),
    ] {
        assert!(
            all_rows().any(|(row_name, row_symbol)| *row_name == name && *row_symbol == symbol),
            "missing {name} ({symbol}) from ABI symbol rows"
        );
    }
}
