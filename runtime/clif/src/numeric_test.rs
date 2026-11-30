use super::*;

#[test]
fn wide_join_and_return_round_trip_signed_and_unsigned_extremes() {
    for value in [
        EXACT_MIN,
        -1_i128,
        0_i128,
        1_i128,
        i128::from(i64::MAX),
        EXACT_MAX,
    ] {
        let low = return_wide(value);
        let high = WIDE_HIGH.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(join_wide(low, high), value);
    }
}

#[test]
fn scalar_bytes_and_list_rewidth_preserve_endianness_and_sign_extension() {
    let arena = crate::test_arena_ptr();
    // -2 as 16-bit big-endian -> [0xff, 0xfe]
    let bytes = __faber_clif_v1_scalar_bytes(arena, -2, 2, 1);
    assert_eq!(
        unsafe { list_ref(bytes) }.items.as_slice(),
        &[(TAG_BITS, 0xff), (TAG_BITS, 0xfe)]
    );
    // Read back as signed big-endian 2-byte scalar -> -2
    assert_eq!(
        unsafe { __faber_clif_v1_list_read_scalar(arena, bytes, 2, 1 | 2) },
        -2
    );
    // Rewidth [0xff, 0xfe] (8-bit -> 16-bit signed big-endian)
    let rewidthed = unsafe { __faber_clif_v1_list_rewidth(arena, bytes, 8, 16, 1 | (2 << 1)) };
    assert_eq!(
        unsafe { list_ref(rewidthed) }.items.as_slice(),
        &[(TAG_INT, -2)]
    );
    // Misaligned byte count returns null
    let three = list_new_from(arena, &[(TAG_BITS, 1), (TAG_BITS, 2), (TAG_BITS, 3)]);
    assert!(unsafe { __faber_clif_v1_list_rewidth(arena, three, 8, 16, 0) }.is_null());
}

#[test]
fn convert_fault_status_rows_keep_the_runner_text() {
    for (status, expected) in [
        (2, "text to integer conversion out of range"),
        (3, "text to float conversion failed"),
        (4, "decimal to integer conversion out of range"),
        (5, "decimal to integer conversion failed"),
        (6, "integer conversion out of range"),
        (1, "text to integer conversion failed"),
        (7, "text to integer conversion failed"),
    ] {
        assert_eq!(convert_fault(status).text(), expected, "status {status}");
    }
    // The message route renders the same words the fault text carries.
    let arena = crate::test_arena_ptr();
    let message = __faber_clif_v1_convert_message(arena, 2);
    assert_eq!(
        unsafe { crate::text_string(message) },
        "text to integer conversion out of range"
    );
}

#[test]
fn numeric_module_has_no_clippy_suppressions() {
    assert!(!include_str!("numeric.rs").contains("clippy::"));
}
