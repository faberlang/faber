use super::*;

#[test]
fn list_header_tracks_cell_and_wide_buffer_growth() {
    let arena = crate::test_arena_ptr();
    let list = __faber_clif_v1_list_new_wide(arena, 1, 1);
    let mut wide = [0_u64; 5];
    // SAFETY: the slot has room for a 256-bit value and both buffers outlive the calls.
    unsafe {
        crate::wide_limbs::__faber_clif_v1_wide_limbs_from_u64(
            std::ptr::null(),
            wide.as_mut_ptr().cast(),
            123,
            256,
            0,
            0,
        );
        __faber_clif_v1_list_push_wide(arena, list, TAG_WIDE_INT, wide.as_ptr().cast(), 256);
        __faber_clif_v1_list_push(arena, list, TAG_INT, 9);

        // Read the header only: tuple cells are not yet the contract cell type.
        let header = &*list.cast::<FaberClifListHeader>();
        let runtime = &*list;
        assert_eq!(header.items.cast::<(i32, i64)>(), runtime.items.items);
        assert_eq!(header.len, 2);
        assert_eq!(header.capacity, runtime.items.capacity);
        assert_eq!(header.wide_storage, runtime.wide_storage.items);
        assert_eq!(header.wide_len, runtime.wide_storage.length);
        assert!(header.wide_len > 1);
        assert_eq!(header.wide_capacity, runtime.wide_storage.capacity);
        assert_eq!(__faber_clif_v1_list_tag(arena, list, 0), TAG_WIDE_INT);
        assert_eq!(__faber_clif_v1_list_get(arena, list, 1), 9);
    }
}

#[test]
fn prefilled_list_preserves_handles_and_rejects_negative_counts() {
    let arena = crate::test_arena_ptr();
    let before = unsafe { &*arena }.allocations();
    assert!(list_prefilled(arena, -1, (TAG_INT, 7)).is_none());
    assert!(list_prefilled(arena, i64::MIN, (TAG_INT, 7)).is_none());
    assert_eq!(unsafe { &*arena }.allocations(), before);
    let empty = list_prefilled(arena, 0, (TAG_INT, 7)).unwrap();
    assert!(unsafe { &*empty }.items.is_empty());
    let scalar = list_prefilled(arena, 3, (TAG_INT, 7)).unwrap();
    assert_eq!(unsafe { &*scalar }.items.as_slice(), &[(TAG_INT, 7); 3]);

    let inner = list_new_from(arena, &[(TAG_INT, 1)]);
    let outer = list_prefilled(arena, 2, (TAG_LIST, inner as i64)).unwrap();
    assert_ne!(outer, inner);
    assert_eq!(unsafe { &*outer }.items.len(), 2);
    unsafe { __faber_clif_v1_list_push(arena, inner, TAG_INT, 2) };
    for &(tag, bits) in unsafe { &*outer }.items.as_slice() {
        assert_eq!(tag, TAG_LIST);
        assert_eq!(bits, inner as i64);
        assert_eq!(
            unsafe { __faber_clif_v1_list_len(arena, bits as *const List) },
            2
        );
    }
    // The adjacent capacity-hint API still clamps negatives instead of rejecting them.
    let hinted = __faber_clif_v1_list_with_capacity(arena, -1);
    assert!(unsafe { &*hinted }.items.is_empty());
}

#[test]
fn tensor_handle_cells_remain_indexable_in_single_and_multiple_result_lists() {
    let arena = crate::test_arena_ptr();
    let list = __faber_clif_v1_list_new(arena);
    let first = 0x1_0000_0009_i64;
    let second = 0x1_0000_000a_i64;
    // SAFETY: the list and its arena remain live throughout the test.
    unsafe {
        __faber_clif_v1_list_push(arena, list, crate::TAG_TENSOR, first);
        assert_eq!(__faber_clif_v1_list_len(arena, list), 1);
        assert_eq!(__faber_clif_v1_list_tag(arena, list, 0), crate::TAG_TENSOR);
        assert_eq!(__faber_clif_v1_list_get(arena, list, 0), first);
        __faber_clif_v1_list_push(arena, list, crate::TAG_TENSOR, second);
        assert_eq!(__faber_clif_v1_list_len(arena, list), 2);
        assert_eq!(__faber_clif_v1_list_get(arena, list, 0), first);
        assert_eq!(__faber_clif_v1_list_tag(arena, list, 1), crate::TAG_TENSOR);
        assert_eq!(__faber_clif_v1_list_get(arena, list, 1), second);
    }
}

#[test]
fn arg_extremum_handles_signed_unsigned_floats_nans_and_ties() {
    let arena = crate::test_arena_ptr();
    let empty = list_new_from(arena, &[]);
    assert!(unsafe { __faber_clif_v1_list_arg_extremum(arena, empty, 1) }.is_null());

    // Ties keep the first index
    let ints = list_new_from(
        arena,
        &[(TAG_INT, 5), (TAG_INT, 9), (TAG_INT, 9), (TAG_INT, -3)],
    );
    let max = unsafe { __faber_clif_v1_list_arg_extremum(arena, ints, 1).as_ref() }.unwrap();
    let min = unsafe { __faber_clif_v1_list_arg_extremum(arena, ints, 0).as_ref() }.unwrap();
    assert_eq!((max.tag, max.bits), (TAG_INT, 1));
    assert_eq!((min.tag, min.bits), (TAG_INT, 3));

    // Unsigned values compare beyond i64::MAX
    let unsigned = list_new_from(arena, &[(TAG_U64, 1), (TAG_U64, -1), (TAG_U64, 0)]);
    let umax = unsafe { __faber_clif_v1_list_arg_extremum(arena, unsigned, 1).as_ref() }.unwrap();
    let umin = unsafe { __faber_clif_v1_list_arg_extremum(arena, unsigned, 0).as_ref() }.unwrap();
    assert_eq!(umax.bits, 1);
    assert_eq!(umin.bits, 2);

    // Leading NaN is replaced by the first finite number; trailing NaN never replaces it
    let floats = list_new_from(
        arena,
        &[
            (TAG_FLOAT, f64::NAN.to_bits().cast_signed()),
            (TAG_FLOAT, 2.5_f64.to_bits().cast_signed()),
            (TAG_FLOAT, f64::NAN.to_bits().cast_signed()),
            (TAG_FLOAT, 1.5_f64.to_bits().cast_signed()),
        ],
    );
    let fmax = unsafe { __faber_clif_v1_list_arg_extremum(arena, floats, 1).as_ref() }.unwrap();
    let fmin = unsafe { __faber_clif_v1_list_arg_extremum(arena, floats, 0).as_ref() }.unwrap();
    assert_eq!(fmax.bits, 1);
    assert_eq!(fmin.bits, 3);
}

#[test]
fn byte_view_checks_bounds_and_reads_backing_without_copying() {
    let arena = crate::test_arena_ptr();
    let source = list_new_from(arena, &[(TAG_BITS, 10), (TAG_BITS, 20), (TAG_BITS, 30)]);
    let before = unsafe { &*arena }.allocations();
    let view = unsafe { __faber_clif_v1_byte_view(arena, source, 1, 2) };
    assert!(!view.is_null());
    assert_eq!(unsafe { &*arena }.allocations() - before, 1);
    assert_eq!(unsafe { (*view).source }, source.cast_const().cast());
    assert_eq!(unsafe { __faber_clif_v1_byte_view_get(arena, view, 1) }, 30);
    assert!(!unsafe { __faber_clif_v1_byte_view(arena, source, 3, 0) }.is_null());
    for (start, size) in [(-1, 1), (0, -1), (4, 0), (2, 2), (i64::MAX, i64::MAX)] {
        assert!(unsafe { __faber_clif_v1_byte_view(arena, source, start, size) }.is_null());
    }
    assert!(unsafe { __faber_clif_v1_byte_view(arena, std::ptr::null(), 0, 0) }.is_null());
}

#[test]
fn byte_view_get_rejects_indices_outside_its_window() {
    let arena = crate::test_arena_ptr();
    let source = list_new_from(arena, &[(TAG_BITS, 10), (TAG_BITS, 20), (TAG_BITS, 30)]);
    let view = unsafe { &*__faber_clif_v1_byte_view(arena, source, 1, 1) };
    assert_eq!(view.get(0), Some(20));
    assert_eq!(view.get(1), None); // The source still contains 30 here.
    assert_eq!(view.get(-1), None);
    assert_eq!(view.get(i64::MAX), None);
    let empty = unsafe { &*__faber_clif_v1_byte_view(arena, source, 1, 0) };
    assert_eq!(empty.get(0), None);
}

#[test]
fn byte_view_get_traps_outside_window() {
    const CHILD: &str = "FABER_TEST_BYTE_VIEW_INDEX";
    if let Ok(index) = std::env::var(CHILD) {
        let arena = crate::test_arena_ptr();
        let source = list_new_from(arena, &[(TAG_BITS, 10), (TAG_BITS, 20), (TAG_BITS, 30)]);
        let view = unsafe { __faber_clif_v1_byte_view(arena, source, 1, 1) };
        unsafe { __faber_clif_v1_byte_view_get(arena, view, index.parse().unwrap()) };
        panic!("out-of-window read returned");
    }
    for (index, expected) in [("1", "out of bounds"), ("-1", "negative")] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "list::list_test::byte_view_get_traps_outside_window",
            ])
            .env(CHILD, index)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70));
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{:?}",
            output
        );
    }
}

#[test]
fn byte_view_conversion_helpers_decode_and_copy_only_the_window() {
    let arena = crate::test_arena_ptr();
    let source = list_new_from(
        arena,
        &[
            (TAG_BITS, 99),
            (TAG_BITS, 1),
            (TAG_BITS, 2),
            (TAG_BITS, 3),
            (TAG_BITS, 4),
            (TAG_BITS, 88),
        ],
    );
    let view = unsafe { __faber_clif_v1_byte_view(arena, source, 1, 4) };
    let before = unsafe { &*arena }.allocations();
    assert_eq!(
        unsafe { __faber_clif_v1_byte_view_read_scalar(arena, view, 4, 0) },
        0x0403_0201
    );
    assert_eq!(
        unsafe { __faber_clif_v1_byte_view_read_scalar(arena, view, 4, 1) },
        0x0102_0304
    );
    assert_eq!(unsafe { &*arena }.allocations(), before);
    let copy = unsafe { __faber_clif_v1_byte_view_bytes(arena, view, 4) };
    assert_ne!(copy, source);
    assert_eq!(
        unsafe { &*copy }.items.as_ref(),
        &[(TAG_BITS, 1), (TAG_BITS, 2), (TAG_BITS, 3), (TAG_BITS, 4)]
    );
    let empty = unsafe { __faber_clif_v1_byte_view(arena, source, 6, 0) };
    let empty_copy = unsafe { __faber_clif_v1_byte_view_bytes(arena, empty, 0) };
    assert!(unsafe { &*empty_copy }.items.is_empty());
}

#[test]
fn list_sorted_fast_path_matches_element_order_for_scalars_and_preserves_source() {
    let arena = crate::test_arena_ptr();

    // Empty and single-element lists return fresh copies without mutating source.
    let empty = list_new_from(arena, &[]);
    let empty_sorted = unsafe { __faber_clif_v1_list_sorted(arena, empty) };
    assert_ne!(empty_sorted, empty);
    assert!(unsafe { &*empty_sorted }.items.is_empty());

    let single = list_new_from(arena, &[(TAG_INT, 42)]);
    let single_sorted = unsafe { __faber_clif_v1_list_sorted(arena, single) };
    assert_ne!(single_sorted, single);
    assert_eq!(
        unsafe { &*single_sorted }.items.as_slice(),
        &[(TAG_INT, 42)]
    );

    // Signed integers including extremes and duplicates.
    let ints = list_new_from(
        arena,
        &[
            (TAG_INT, 7),
            (TAG_INT, i64::MIN),
            (TAG_INT, 0),
            (TAG_INT, i64::MAX),
            (TAG_INT, -1),
            (TAG_INT, 7),
        ],
    );
    let sorted_ints = unsafe { __faber_clif_v1_list_sorted(arena, ints) };
    assert_eq!(
        unsafe { &*sorted_ints }.items.as_slice(),
        &[
            (TAG_INT, i64::MIN),
            (TAG_INT, -1),
            (TAG_INT, 0),
            (TAG_INT, 7),
            (TAG_INT, 7),
            (TAG_INT, i64::MAX),
        ]
    );
    // Source list remains unmodified.
    assert_eq!(unsafe { &*ints }.items.as_slice()[0], (TAG_INT, 7));

    // Unsigned integers order above i64::MAX (where signed bit is set).
    let unsigned = list_new_from(
        arena,
        &[
            (TAG_U64, 5),
            (TAG_U64, -1),
            (TAG_U64, 0),
            (TAG_U64, i64::MIN),
            (TAG_U64, i64::MAX),
        ],
    );
    let sorted_unsigned = unsafe { __faber_clif_v1_list_sorted(arena, unsigned) };
    assert_eq!(
        unsafe { &*sorted_unsigned }.items.as_slice(),
        &[
            (TAG_U64, 0),
            (TAG_U64, 5),
            (TAG_U64, i64::MAX),
            (TAG_U64, i64::MIN),
            (TAG_U64, -1),
        ]
    );

    // IEEE 754 totalOrder: -NaN < -inf < -1.0 < -0.0 < +0.0 < +1.0 < +inf < +NaN.
    let neg_nan = (-f64::NAN).to_bits().cast_signed();
    let pos_nan = f64::NAN.to_bits().cast_signed();
    let neg_inf = f64::NEG_INFINITY.to_bits().cast_signed();
    let pos_inf = f64::INFINITY.to_bits().cast_signed();
    let neg_one = (-1.0_f64).to_bits().cast_signed();
    let pos_one = 1.0_f64.to_bits().cast_signed();
    let neg_zero = (-0.0_f64).to_bits().cast_signed();
    let pos_zero = 0.0_f64.to_bits().cast_signed();
    let float_cells = [
        (TAG_FLOAT, pos_nan),
        (TAG_FLOAT, pos_zero),
        (TAG_FLOAT, neg_one),
        (TAG_FLOAT, pos_inf),
        (TAG_FLOAT, neg_zero),
        (TAG_FLOAT, neg_nan),
        (TAG_FLOAT, pos_one),
        (TAG_FLOAT, neg_inf),
    ];
    let floats = list_new_from(arena, &float_cells);
    let sorted_floats = unsafe { __faber_clif_v1_list_sorted(arena, floats) };
    let mut expected_floats = float_cells.to_vec();
    expected_floats.sort_by(|a, b| element_order(a.0, a.1, b.1));
    assert_eq!(
        unsafe { &*sorted_floats }.items.as_slice(),
        expected_floats.as_slice()
    );

    // Mixed-tag lists fall back cleanly to element_order without dropping tags.
    let mixed = list_new_from(arena, &[(TAG_INT, 10), (TAG_BOOL, 0), (TAG_INT, 2)]);
    let sorted_mixed = unsafe { __faber_clif_v1_list_sorted(arena, mixed) };
    assert_eq!(
        unsafe { &*sorted_mixed }.items.as_slice(),
        &[(TAG_BOOL, 0), (TAG_INT, 2), (TAG_INT, 10)]
    );
}

#[test]
fn byte_list_view_flattens_list_and_text_windows() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(
        arena,
        &[
            (TAG_BITS, 9),
            (TAG_BITS, 10),
            (TAG_BITS, 11),
            (TAG_BITS, 12),
        ],
    );
    let text = text_new(arena, &[9, 10, 11, 12]);
    for (kind, handle) in [
        (ByteListCarrier::LIST, list.cast_const().cast()),
        (ByteListCarrier::TEXT, text),
    ] {
        // SAFETY: both windows are within their visible parent and all handles stay live.
        let parent = unsafe { __faber_clif_v1_byte_list_view(arena, kind, handle, 1, 3) };
        let child = unsafe {
            __faber_clif_v1_byte_list_view(arena, ByteListCarrier::WINDOW, parent.cast(), 1, 1)
        };
        let view = unsafe { &*child };
        assert_eq!(view.source, handle);
        assert_eq!(view.start, 2);
        assert_eq!(view.get(0), Some(11));
        assert_eq!(view.get(1), None);
        // SAFETY: an empty window at the visible end is valid.
        let empty = unsafe {
            __faber_clif_v1_byte_list_view(arena, ByteListCarrier::WINDOW, parent.cast(), 3, 0)
        };
        assert_eq!(unsafe { &*empty }.get(0), None);
        assert_eq!(unsafe { &*empty }.start, 4);
        assert_eq!(
            unsafe { __faber_clif_v1_byte_list_len(arena, ByteListCarrier::WINDOW, child.cast()) },
            1
        );
        assert_eq!(
            unsafe { __faber_clif_v1_byte_view_read_scalar(arena, child, 1, 0) },
            11
        );
        assert_eq!(
            unsafe {
                __faber_clif_v1_byte_list_get(arena, ByteListCarrier::WINDOW, child.cast(), 0)
            },
            11
        );
        assert_eq!(
            unsafe {
                __faber_clif_v1_byte_list_read_scalar(
                    arena,
                    ByteListCarrier::WINDOW,
                    child.cast(),
                    1,
                    0,
                )
            },
            11
        );
        let copy = unsafe { __faber_clif_v1_byte_view_bytes(arena, child, 1) };
        assert_eq!(unsafe { &*copy }.items[0].1, 11);
    }
}

#[test]
fn list_topk_preserves_stable_ties_and_byte_carriers() {
    let arena = crate::test_arena_ptr();
    let source = list_new_from(
        arena,
        &[(TAG_INT, 3), (TAG_INT, 1), (TAG_INT, 3), (TAG_INT, 1)],
    );
    for (descending, expected) in [(0, vec![1, 3, 0, 2]), (1, vec![0, 2, 1, 3])] {
        // SAFETY: source and all returned lists live in the test arena.
        let pair = unsafe { __faber_clif_v1_list_topk(arena, 0, source.cast(), 9, descending) };
        let tuple = unsafe { &*pair }.items.as_slice();
        let values = unsafe { &*(tuple[0].1 as *const List) }.items.as_slice();
        let indices = unsafe { &*(tuple[1].1 as *const List) }.items.as_slice();
        assert_eq!(
            indices.iter().map(|cell| cell.1).collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            values.iter().map(|cell| cell.1).collect::<Vec<_>>(),
            expected
                .iter()
                .map(|&i| [3, 1, 3, 1][i as usize])
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(
        unsafe { &*source }.items.as_slice(),
        &[(TAG_INT, 3), (TAG_INT, 1), (TAG_INT, 3), (TAG_INT, 1)]
    );
    let text = text_new(arena, b"baab");
    // SAFETY: the text handle is live and selects text-backed bytes.
    let pair = unsafe { __faber_clif_v1_list_topk(arena, 1, text, 3, 0) };
    let tuple = unsafe { &*pair }.items.as_slice();
    let values = unsafe { &*(tuple[0].1 as *const List) }.items.as_slice();
    let indices = unsafe { &*(tuple[1].1 as *const List) }.items.as_slice();
    assert_eq!(
        values.iter().map(|x| x.1).collect::<Vec<_>>(),
        vec![97, 97, 98]
    );
    assert_eq!(
        indices.iter().map(|x| x.1).collect::<Vec<_>>(),
        vec![1, 2, 0]
    );
}

#[test]
fn list_argsort_stable_and_preserves_source() {
    let arena = crate::test_arena_ptr();
    let source = [(TAG_INT, 30), (TAG_INT, 10), (TAG_INT, 20), (TAG_INT, 10)];
    let list = list_new_from(arena, &source);
    for (descending, expected) in [(0, [1, 3, 2, 0]), (1, [0, 2, 1, 3])] {
        let result = unsafe { __faber_clif_v1_list_argsort(arena, list, descending) };
        let actual: Vec<i64> = unsafe { &*result }
            .items
            .iter()
            .map(|&(tag, bits)| {
                assert_eq!(tag, TAG_INT);
                bits
            })
            .collect();
        assert_eq!(actual, expected);
        assert_eq!(unsafe { &*list }.items.as_slice(), &source);
    }
    // Unsigned values use their element ordering, not signed bit ordering.
    let unsigned = list_new_from(arena, &[(TAG_U64, -1), (TAG_U64, 1), (TAG_U64, -1)]);
    let result = unsafe { __faber_clif_v1_list_argsort(arena, unsigned, 1) };
    assert_eq!(
        unsafe { &*result }.items.as_slice(),
        &[(TAG_INT, 0), (TAG_INT, 2), (TAG_INT, 1)]
    );
    let empty = list_new_from(arena, &[]);
    for direction in [0, 1] {
        let result = unsafe { __faber_clif_v1_list_argsort(arena, empty, direction) };
        assert!(unsafe { &*result }.items.is_empty());
    }
}

#[test]
fn list_bytes_extracts_valid_payloads_and_rejects_out_of_range_cells() {
    let arena = crate::test_arena_ptr();

    let empty = list_new_from(arena, &[]);
    assert_eq!(unsafe { list_bytes(empty) }, Some(Vec::new()));

    // Edge byte payloads and non-`TAG_BITS` tags are accepted to match dense tensor decode.
    let valid = list_new_from(
        arena,
        &[
            (crate::TAG_BITS, 0x00),
            (TAG_INT, 0x7f),
            (crate::TAG_BITS, 0x80),
            (TAG_INT, 0xff),
        ],
    );
    assert_eq!(
        unsafe { list_bytes(valid) },
        Some(vec![0x00, 0x7f, 0x80, 0xff])
    );

    for bad in [-1_i64, 256, i64::MIN, i64::MAX] {
        let invalid = list_new_from(arena, &[(crate::TAG_BITS, 0x42), (crate::TAG_BITS, bad)]);
        assert_eq!(unsafe { list_bytes(invalid) }, None, "bad payload {bad}");
    }

    // 2 MiB compact extraction checks every output byte.
    let len = 2 * 1024 * 1024;
    let cells: Vec<(i32, i64)> = (0..len)
        .map(|i| (crate::TAG_BITS, i64::from(((i * 73 + 19) & 0xff) as u8)))
        .collect();
    let large = list_new_from(arena, &cells);
    let extracted = unsafe { list_bytes(large) }.expect("valid 2 MiB byte list");
    assert_eq!(extracted.len(), len);
    for (i, &byte) in extracted.iter().enumerate() {
        assert_eq!(byte, ((i * 73 + 19) & 0xff) as u8, "mismatch at byte {i}");
    }
}
