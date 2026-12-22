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
        let high = __faber_clif_v1_wide_hi(std::ptr::null());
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
fn byte_list_rewidth_decodes_each_carrier_and_window_without_copy() {
    let arena = crate::test_arena_ptr();
    // Payload: [0xee, 0x01, 0x00, 0x02, 0x00, 0xdd]; window [1..5] is [0x01, 0x00, 0x02, 0x00].
    let raw_bytes: [u8; 6] = [0xee, 0x01, 0x00, 0x02, 0x00, 0xdd];
    let list = list_new_from(arena, &raw_bytes.map(|b| (TAG_BITS, i64::from(b))));
    let exact_list = list_new_from(
        arena,
        &raw_bytes[1..5]
            .iter()
            .map(|&b| (TAG_BITS, i64::from(b)))
            .collect::<Vec<_>>(),
    );
    let list_window =
        unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 0, list.cast(), 1, 4) };
    let text = crate::text::text_new(arena, &raw_bytes);
    let text_window =
        unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 1, text.cast(), 1, 4) };
    let nested =
        unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 2, list_window.cast(), 0, 4) };
    for (kind, handle) in [
        (0_i64, exact_list.cast_const().cast::<u8>()),
        (2_i64, list_window.cast::<u8>()),
        (2_i64, text_window.cast::<u8>()),
        (2_i64, nested.cast::<u8>()),
    ] {
        // Unsigned 16-bit LE -> [1, 2]; BE -> [256, 512]
        let le = unsafe { __faber_clif_v1_byte_list_rewidth(arena, kind, handle, 16, 1 << 1) };
        assert_eq!(
            unsafe { list_ref(le) }.items.as_slice(),
            &[(TAG_INT, 1), (TAG_INT, 2)]
        );
        let be =
            unsafe { __faber_clif_v1_byte_list_rewidth(arena, kind, handle, 16, 1 | (1 << 1)) };
        assert_eq!(
            unsafe { list_ref(be) }.items.as_slice(),
            &[(TAG_INT, 256), (TAG_INT, 512)]
        );
    }
    let odd_window =
        unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 0, list.cast(), 1, 3) };
    assert!(
        unsafe { __faber_clif_v1_byte_list_rewidth(arena, 2, odd_window.cast(), 16, 0) }.is_null()
    );
}

#[test]
fn list_append_encoded_bytes_pushes_the_encoded_bytes_onto_the_existing_list() {
    let arena = crate::test_arena_ptr();
    let bit = |byte: u8| (TAG_BITS, i64::from(byte));
    for (big, order) in [(0, [0x04, 0x03, 0x02, 0x01]), (1, [0x01, 0x02, 0x03, 0x04])] {
        // A nonempty sink: the encoded bytes follow the existing element, in place.
        let sink = list_new_from(arena, &[(TAG_BITS, 0x7f)]);
        let returned =
            unsafe { __faber_clif_v1_list_append_encoded_bytes(arena, sink, 0x0102_0304, 4, big) };
        assert_eq!(returned, sink, "the append is in place");
        let expected = core::iter::once(bit(0x7f))
            .chain(order.map(bit))
            .collect::<Vec<_>>();
        assert_eq!(
            unsafe { list_ref(sink) }.items.as_slice(),
            expected.as_slice()
        );
    }
    // An f32 carrier narrows through binary32 before the bytes are taken: 1.5 -> 0x3fc00000.
    let sink = list_new_from(arena, &[]);
    let f64_bits = 1.5_f64.to_bits() as i64;
    unsafe { __faber_clif_v1_list_append_encoded_bytes(arena, sink, f64_bits, 4, 4) };
    assert_eq!(
        unsafe { list_ref(sink) }.items.as_slice(),
        &[bit(0x00), bit(0x00), bit(0xc0), bit(0x3f)]
    );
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
        (7, "float to integer conversion out of range"),
        (8, "text to integer conversion failed"),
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

#[test]
fn checked_integer_list_conversion_rejects_out_of_range_and_non_integer_cells() {
    let arena = crate::test_arena_ptr();
    let input = list_new_from(arena, &[(TAG_INT, -128), (TAG_INT, 127)]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, input, 8, 1) };
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_INT, -128), (TAG_INT, 127)]
    );
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, input, 8, 0) }.is_null());
    let overflow = list_new_from(arena, &[(TAG_INT, 127), (TAG_INT, 128)]);
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, overflow, 8, 1) }.is_null());
    let wide = list_new_from(arena, &[(TAG_U64, -1)]);
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, wide, 64, 1) }.is_null());
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, wide, 64, 0) };
    assert!(!result.is_null());
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_U64, -1)]
    );
    let other = list_new_from(arena, &[(TAG_BITS, 0)]);
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, other, 8, 1) }.is_null());
    let empty = list_new_from(arena, &[]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, empty, 8, 1) };
    assert!(unsafe { list_ref(result) }.items.is_empty());
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, empty, 0, 1) }.is_null());
}

#[test]
fn checked_unsigned_64_list_conversion_checks_edges() {
    let arena = crate::test_arena_ptr();
    let cell = |value: f64| (TAG_FLOAT, value.to_bits().cast_signed());
    let input = list_new_from(arena, &[cell(-0.9), cell(9223372036854775808.0)]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, input, 64, 0) };
    assert!(!result.is_null());
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_U64, 0), (TAG_U64, i64::MIN)]
    );
    let big = crate::inf::__faber_clif_v1_inf_wide(arena, -1, 0);
    let input = list_new_from(arena, &[(TAG_INF, big as i64)]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, input, 64, 0) };
    assert!(!result.is_null());
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_U64, -1)]
    );
    assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, input, 64, 1) }.is_null());
    for value in [-1.0, 18446744073709551616.0, f64::NAN, f64::INFINITY] {
        let input = list_new_from(arena, &[cell(value)]);
        assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, input, 64, 0) }.is_null());
    }
}

#[test]
fn checked_integer_list_conversion_truncates_floats_before_checking_bounds() {
    let arena = crate::test_arena_ptr();
    let cell = |value: f64| (TAG_FLOAT, value.to_bits().cast_signed());
    let input = list_new_from(arena, &[cell(-128.9), cell(127.9)]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, input, 8, 1) };
    assert!(!result.is_null());
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_INT, -128), (TAG_INT, 127)]
    );
    for value in [
        128.0,
        -129.0,
        f64::NAN,
        f64::INFINITY,
        9223372036854775808.0,
    ] {
        let input = list_new_from(arena, &[cell(value)]);
        let width = if value == 9223372036854775808.0 {
            64
        } else {
            8
        };
        assert!(unsafe { __faber_clif_v1_list_convert_integer(arena, input, width, 1) }.is_null());
    }
    let input = list_new_from(arena, &[(TAG_FLOAT32, (-0.9_f64).to_bits().cast_signed())]);
    let result = unsafe { __faber_clif_v1_list_convert_integer(arena, input, 8, 0) };
    assert!(!result.is_null());
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_INT, 0)]
    );
}

#[test]
fn float_list_conversion_rounds_integer_cells_once_and_rejects_other_tags() {
    let arena = crate::test_arena_ptr();
    let integer = (1_i64 << 62) + (1_i64 << 38) + 1;
    let inf = crate::inf::__faber_clif_v1_inf_int(arena, integer);
    let input = list_new_from(
        arena,
        &[
            (TAG_INT, integer),
            (TAG_INF, inf as i64),
            (TAG_U64, integer),
        ],
    );
    let result = unsafe { __faber_clif_v1_list_convert_float(arena, input, 32) };
    assert!(!result.is_null());
    let expected = f64::from(f32::from_bits(0x5e80_0001))
        .to_bits()
        .cast_signed();
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[(TAG_FLOAT32, expected); 3]
    );
    let input = list_new_from(
        arena,
        &[(TAG_FLOAT, 1.1_f64.to_bits().cast_signed()), (TAG_INT, -7)],
    );
    let result = unsafe { __faber_clif_v1_list_convert_float(arena, input, 64) };
    assert_eq!(
        unsafe { list_ref(result) }.items.as_slice(),
        &[
            (TAG_FLOAT, 1.1_f64.to_bits().cast_signed()),
            (TAG_FLOAT, (-7.0_f64).to_bits().cast_signed())
        ]
    );
    let result = unsafe { __faber_clif_v1_list_convert_float(arena, input, 32) };
    assert_eq!(
        unsafe { list_ref(result) }.items[0],
        (TAG_FLOAT32, f64::from(1.1_f32).to_bits().cast_signed())
    );
    let other = list_new_from(arena, &[(TAG_BITS, 0)]);
    assert!(unsafe { __faber_clif_v1_list_convert_float(arena, other, 32) }.is_null());
    let empty = list_new_from(arena, &[]);
    assert!(unsafe { __faber_clif_v1_list_convert_float(arena, empty, 16) }.is_null());
    let result = unsafe { __faber_clif_v1_list_convert_float(arena, empty, 32) };
    assert!(unsafe { list_ref(result) }.items.is_empty());
}

#[test]
fn numeric_list_to_inf_truncates_and_rejects_nonfinite() {
    let arena = crate::test_arena_ptr();
    let input = list_new_from(
        arena,
        &[
            (TAG_INT, -7),
            (TAG_U64, -1),
            (TAG_FLOAT, (-2.9_f64).to_bits().cast_signed()),
        ],
    );
    let result = unsafe { __faber_clif_v1_list_convert_inf(arena, input) };
    assert!(!result.is_null());
    let cells = &unsafe { list_ref(result) }.items;
    assert_eq!(
        cells.iter().map(|v| v.0).collect::<Vec<_>>(),
        vec![TAG_INF; 3]
    );
    assert_eq!(
        unsafe { crate::inf::as_i64(cells[0].1 as *const u8) },
        Some(-7)
    );
    let expected = crate::inf::__faber_clif_v1_inf_wide(arena, -1, 0);
    assert_eq!(
        unsafe {
            crate::inf::__faber_clif_v1_inf_compare(arena, cells[1].1 as *const u8, expected)
        },
        0
    );
    assert_eq!(
        unsafe { crate::inf::as_i64(cells[2].1 as *const u8) },
        Some(-2)
    );
    let bad = list_new_from(arena, &[(TAG_FLOAT, f64::INFINITY.to_bits().cast_signed())]);
    assert!(unsafe { __faber_clif_v1_list_convert_inf(arena, bad) }.is_null());
    let bad = list_new_from(arena, &[(TAG_BITS, 1)]);
    assert!(unsafe { __faber_clif_v1_list_convert_inf(arena, bad) }.is_null());
}

#[test]
fn wide_mul_checks_exact_cap_before_returning() {
    const CHILD: &str = "FABER_WIDE_MUL_CAP_CASE";
    if let Ok(case) = std::env::var(CHILD) {
        let (a, b, expected) = match case.as_str() {
            "upper" => (EXACT_MAX, 1, Some(EXACT_MAX)),
            "lower" => (EXACT_MIN, 1, Some(EXACT_MIN)),
            "zero" => (EXACT_MAX, 0, Some(0)),
            "above" => (EXACT_MAX, 2, None),
            "below" => (EXACT_MIN, 2, None),
            "carrier" => (EXACT_MAX, EXACT_MAX, None),
            "corpus" => (
                8027708234668681072_i128 ^ (8027708234668681072_i128 >> 30),
                13787848793156543929_i128,
                None,
            ),
            _ => panic!("unknown case"),
        };
        let low = __faber_clif_v1_wide_mul(
            std::ptr::null(),
            a as i64,
            (a >> 64) as i64,
            b as i64,
            (b >> 64) as i64,
        );
        let high = __faber_clif_v1_wide_hi(std::ptr::null());
        assert_eq!(Some(join_wide(low, high)), expected, "{case}");
        return;
    }
    for case in [
        "upper", "lower", "zero", "above", "below", "carrier", "corpus",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "numeric::numeric_test::wide_mul_checks_exact_cap_before_returning",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        if matches!(case, "upper" | "lower" | "zero") {
            assert!(output.status.success(), "{case}: {:?}", output);
        } else {
            assert_eq!(output.status.code(), Some(70), "{case}: {:?}", output);
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("integer overflow"),
                "{case}: {:?}",
                output
            );
        }
    }
}

#[test]
fn wide_high_is_private_to_each_producer_thread() {
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    let threads: Vec<_> = [-1_i64, 0]
        .into_iter()
        .map(|high| {
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                return_wide(i128::from(high) << 64);
                barrier.wait();
                assert_eq!(__faber_clif_v1_wide_hi(std::ptr::null()), high);
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}
