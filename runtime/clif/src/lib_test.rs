use super::*;

#[test]
fn byte_list_read_scalar_decodes_each_backing_and_only_the_window() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(
        arena,
        &[
            (TAG_BITS, 0x99),
            (TAG_BITS, 0xfe),
            (TAG_BITS, 0xff),
            (TAG_BITS, 0x77),
        ],
    );
    let text = text_new(arena, &[0xfe, 0xff]);
    let window = unsafe { __faber_clif_v1_byte_view(arena, list, 1, 2) };
    assert!(!window.is_null());
    for (kind, handle) in [
        (
            ByteListCarrier::LIST,
            list_new_from(arena, &[(TAG_BITS, 0xfe), (TAG_BITS, 0xff)]).cast::<u8>() as *const u8,
        ),
        (ByteListCarrier::TEXT, text),
        (ByteListCarrier::WINDOW, window.cast::<u8>()),
    ] {
        assert_eq!(
            unsafe { __faber_clif_v1_byte_list_read_scalar(arena, kind, handle, 2, 0) },
            0xfffe
        );
        assert_eq!(
            unsafe { __faber_clif_v1_byte_list_read_scalar(arena, kind, handle, 2, 1) },
            0xfeff
        );
        assert_eq!(
            unsafe { __faber_clif_v1_byte_list_read_scalar(arena, kind, handle, 2, 2) },
            -2
        );
        assert_eq!(
            unsafe { __faber_clif_v1_byte_list_read_scalar(arena, kind, handle, 1, 0) },
            0xfe
        );
    }
}

#[test]
fn byte_list_carrier_decodes_without_owning_backing() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 0), (TAG_BITS, 255)]);
    let text = text_new(arena, &[0, 255]);
    for carrier in [
        ByteListCarrier {
            kind: ByteListCarrier::LIST,
            handle: list.cast(),
        },
        ByteListCarrier {
            kind: ByteListCarrier::TEXT,
            handle: text,
        },
    ] {
        let view = unsafe { carrier.view() }.unwrap();
        assert_eq!(view.len(), 2);
        assert_eq!(view.get(1), Some(255));
        assert_eq!(view.get(-1), None);
        assert_eq!(view.get(2), None);
        assert_eq!(
            unsafe { list_ref(view.slice(arena, 0, 2)) }
                .items
                .as_slice(),
            &[(TAG_BITS, 0), (TAG_BITS, 255)]
        );
    }
    assert_eq!(unsafe { list_ref(list) }.items.len(), 2);
    assert_eq!(unsafe { text_bytes(text) }, &[0, 255]);
    assert!(
        unsafe {
            ByteListCarrier {
                kind: 99,
                handle: text,
            }
            .view()
        }
        .is_none()
    );
    assert!(
        unsafe {
            ByteListCarrier {
                kind: ByteListCarrier::LIST,
                handle: std::ptr::null(),
            }
            .view()
        }
        .is_none()
    );
}

#[test]
fn byte_list_view_reads_both_backings_without_owning_them() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 195), (TAG_BITS, 191)]);
    let text = text_new(arena, "ÿ".as_bytes());
    let backing = unsafe { &*list };
    let bytes = unsafe { text_bytes(text) };
    for view in [ByteListView::List(backing), ByteListView::Text(bytes)] {
        assert_eq!(view.len(), 2);
        assert_eq!(view.get(0), Some(195));
        assert_eq!(view.get(1), Some(191));
        assert_eq!(view.get(-1), None);
        assert_eq!(view.get(2), None);
        assert_eq!(view.get(i64::MAX), None);
        let copy = view.slice(arena, 1, i64::MAX);
        assert_eq!(
            unsafe { list_ref(copy) }.items.as_slice(),
            &[(TAG_BITS, 191)]
        );
        let empty = view.slice(arena, 2, 1);
        assert!(unsafe { list_ref(empty) }.items.as_slice().is_empty());
    }
    // Dropping the views leaves both original handles usable.
    assert_eq!(unsafe { __faber_clif_v1_list_get(arena, list, 1) }, 191);
    assert_eq!(unsafe { text_bytes(text) }, "ÿ".as_bytes());
    let empty_list = list_new_from(arena, &[]);
    for empty in [
        ByteListView::Text(&[]),
        ByteListView::List(unsafe { &*empty_list }),
    ] {
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.get(0), None);
    }
}

#[test]
fn byte_list_view_queries_across_backings() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 0), (TAG_BITS, 255)]);
    let other = list_new_from(arena, &[(TAG_BITS, 0), (TAG_BITS, 254)]);
    let text = text_new(arena, &[0, 255]);
    let unordered_list = list_new_from(arena, &[(TAG_BITS, 255), (TAG_BITS, 0), (TAG_BITS, 1)]);
    let unordered_text = text_new(arena, &[255, 0, 1]);
    for view in [
        ByteListView::List(unsafe { &*unordered_list }),
        ByteListView::Text(unsafe { text_bytes(unordered_text) }),
    ] {
        for (sorted, expected) in [
            (false, &[(TAG_BITS, 1), (TAG_BITS, 0), (TAG_BITS, 255)][..]),
            (true, &[(TAG_BITS, 0), (TAG_BITS, 1), (TAG_BITS, 255)][..]),
        ] {
            let copy = view.ordered_copy(arena, sorted);
            assert_eq!(unsafe { list_ref(copy) }.items.as_slice(), expected);
        }
    }
    let list_view = ByteListView::List(unsafe { &*list });
    let text_view = ByteListView::Text(unsafe { text_bytes(text) });
    let other_view = ByteListView::List(unsafe { &*other });
    let empty = ByteListView::Text(&[]);
    for view in [&list_view, &text_view] {
        assert!(view.contains(255));
        assert!(!view.contains(256));
        assert_eq!(view.compare(&list_view), std::cmp::Ordering::Equal);
        assert_eq!(view.compare(&text_view), std::cmp::Ordering::Equal);
        assert_eq!(view.compare(&other_view), std::cmp::Ordering::Greater);
        assert_eq!(view.compare(&empty), std::cmp::Ordering::Greater);
    }
    assert!(!empty.contains(0));
    assert_eq!(empty.compare(&empty), std::cmp::Ordering::Equal);
    assert_eq!(other_view.compare(&text_view), std::cmp::Ordering::Less);
    assert_eq!(unsafe { text_bytes(text) }, &[0, 255]);
    assert_eq!(unsafe { list_ref(list) }.items.len(), 2);
}

#[test]
fn byte_list_runtime_reads_and_slices_both_backings() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 0), (TAG_BITS, 255)]);
    let text = text_new(arena, &[0, 255]);
    let empty = text_new(arena, &[]);
    for (kind, handle) in [
        (ByteListCarrier::LIST, list.cast_const().cast::<u8>()),
        (ByteListCarrier::TEXT, text),
    ] {
        unsafe {
            assert_eq!(__faber_clif_v1_byte_list_len(arena, kind, handle), 2);
            assert_eq!(__faber_clif_v1_byte_list_get(arena, kind, handle, 1), 255);
            let present = __faber_clif_v1_byte_list_get_opt(arena, kind, handle, 0);
            assert_eq!(optional_cell(present), Some((TAG_BITS, 0)));
            for index in [-1, 2, i64::MAX] {
                assert!(__faber_clif_v1_byte_list_get_opt(arena, kind, handle, index).is_null());
            }
            let slice = __faber_clif_v1_byte_list_slice(arena, kind, handle, 1, i64::MAX);
            assert_eq!(list_ref(slice).items.as_slice(), &[(TAG_BITS, 255)]);
            let slice = __faber_clif_v1_byte_list_slice(arena, kind, handle, 2, 1);
            assert!(list_ref(slice).items.as_slice().is_empty());
        }
    }
    unsafe {
        assert_eq!(
            __faber_clif_v1_byte_list_len(arena, ByteListCarrier::TEXT, empty),
            0
        );
        assert!(
            __faber_clif_v1_byte_list_get_opt(arena, ByteListCarrier::TEXT, empty, 0).is_null()
        );
        assert_eq!(
            list_ref(list).items.as_slice(),
            &[(TAG_BITS, 0), (TAG_BITS, 255)]
        );
        assert_eq!(text_bytes(text), &[0, 255]);
    }
}

#[test]
fn byte_list_runtime_queries_and_copies() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 255), (TAG_BITS, 0), (TAG_BITS, 1)]);
    let text = text_new(arena, &[255, 0, 1]);
    let empty = text_new(arena, &[]);
    let carriers = [
        (ByteListCarrier::LIST, list.cast_const().cast::<u8>()),
        (ByteListCarrier::TEXT, text),
    ];
    unsafe {
        for (kind, handle) in carriers {
            assert_eq!(
                __faber_clif_v1_byte_list_contains(arena, kind, handle, 255),
                1
            );
            assert_eq!(
                __faber_clif_v1_byte_list_contains(arena, kind, handle, 256),
                0
            );
            for (other_kind, other) in carriers {
                assert_eq!(
                    __faber_clif_v1_byte_list_compare(arena, kind, handle, other_kind, other),
                    0
                );
            }
            assert_eq!(
                __faber_clif_v1_byte_list_compare(
                    arena,
                    kind,
                    handle,
                    ByteListCarrier::TEXT,
                    empty
                ),
                1
            );
            assert_eq!(
                __faber_clif_v1_byte_list_compare(
                    arena,
                    ByteListCarrier::TEXT,
                    empty,
                    kind,
                    handle
                ),
                -1
            );
            let reversed = __faber_clif_v1_byte_list_reversed(arena, kind, handle);
            assert_eq!(
                list_ref(reversed).items.as_slice(),
                &[(TAG_BITS, 1), (TAG_BITS, 0), (TAG_BITS, 255)]
            );
            let sorted = __faber_clif_v1_byte_list_sorted(arena, kind, handle);
            assert_eq!(
                list_ref(sorted).items.as_slice(),
                &[(TAG_BITS, 0), (TAG_BITS, 1), (TAG_BITS, 255)]
            );
        }
        assert_eq!(
            __faber_clif_v1_byte_list_contains(arena, ByteListCarrier::TEXT, empty, 0),
            0
        );
        assert!(
            list_ref(__faber_clif_v1_byte_list_sorted(
                arena,
                ByteListCarrier::TEXT,
                empty
            ))
            .items
            .as_slice()
            .is_empty()
        );
        assert_eq!(
            list_ref(list).items.as_slice(),
            &[(TAG_BITS, 255), (TAG_BITS, 0), (TAG_BITS, 1)]
        );
        assert_eq!(text_bytes(text), &[255, 0, 1]);
    }
}

#[test]
fn inf_runtime_does_not_allow_possible_truncation() {
    assert!(!include_str!("inf.rs").contains("clippy::cast_possible_truncation"));
}

#[test]
fn unsigned_integer_tag_is_distinct_from_collection_tags() {
    assert_ne!(TAG_U64, TAG_TENSOR_VALUE);
    assert_ne!(TAG_U64, TAG_TUPLE);
    assert_eq!(
        element_text(TAG_U64, u64::MAX.cast_signed()),
        u64::MAX.to_string()
    );

    let arena = crate::test_arena_ptr();
    let tensor_cells = list_new_from(arena, &[(TAG_INT, 1), (TAG_INT, 2)]);
    assert_eq!(
        element_text(TAG_TENSOR_VALUE, tensor_cells as i64),
        "[1, 2]"
    );
}

#[allow(clippy::cast_possible_wrap)] // runtime handles are 64-bit pointer-shaped cell payloads
#[test]
fn dynamic_collection_conversions_are_strict_and_genus_values_become_objects() {
    let arena = crate::test_arena_ptr();
    let int_items = list_new_from(arena, &[(TAG_INT, 5), (TAG_INT, -2)]);
    let boxed_list = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, int_items as i64) };
    let floats = unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed_list, 1) };
    assert_eq!(
        unsafe { list_ref(floats) }.items.as_slice(),
        &[
            (TAG_FLOAT, 5.0_f64.to_bits().cast_signed()),
            (TAG_FLOAT, (-2.0_f64).to_bits().cast_signed()),
        ]
    );
    let strings = list_new_from(arena, &[(TAG_TEXT, text_new(arena, b"5") as i64)]);
    assert!(unsafe { __faber_clif_v1_list_scalar_convert(arena, strings, 0) }.is_null());

    let key = text_new(arena, b"count");
    let map = arena.put(Map {
        set: false,
        ledger: false,
        entries: ArenaBuf::from_slice(arena, &[(TAG_TEXT, key as i64, TAG_INT, 5)]),
        wide_storage: ArenaBuf::new(),
        slots: ArenaBuf::new(),
        index_mask: 0,
        indexed_len: 0,
    });
    let boxed_map = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, map as i64) };
    let widened = unsafe { __faber_clif_v1_dyn_scalar_map(arena, boxed_map, 1) };
    assert_eq!(
        unsafe { &*widened }.entries.as_slice(),
        &[(
            TAG_TEXT,
            key as i64,
            TAG_FLOAT,
            5.0_f64.to_bits().cast_signed()
        )]
    );
    let converted = unsafe { __faber_clif_v1_map_scalar_convert(arena, map, 1) };
    assert_eq!(
        unsafe { &*converted }.entries.as_slice(),
        &[(
            TAG_TEXT,
            key as i64,
            TAG_FLOAT,
            5.0_f64.to_bits().cast_signed()
        )]
    );

    let flat = list_new_from(arena, &[(TAG_INT, 1), (TAG_INT, 2)]);
    let tensor = unsafe { __faber_clif_v1_dyn_box(arena, TAG_TENSOR_VALUE, flat as i64) };
    let boxed_tensor = unsafe { tensor.as_ref().expect("boxed tensor") };
    assert_eq!(boxed_tensor.tag, TAG_TENSOR_VALUE);
    assert_eq!(
        unsafe { __faber_clif_v1_union_has_tag(arena, tensor, TAG_TENSOR) },
        0
    );
    assert_eq!(
        element_text_in(boxed_tensor.tag, boxed_tensor.bits, true),
        "[1, 2]"
    );

    let record_name = text_new(arena, b"Punctum");
    let field_name = text_new(arena, b"x");
    let record = arena.put(Record {
        fields: ArenaBuf::from_slice(
            arena,
            &[radix_runtime_contract::clif_shapes::FaberClifRecordField {
                name: field_name,
                tag: TAG_INT,
                initialized: 1,
                bits: 7,
            }],
        ),
        display_order: ArenaBuf::from_slice(arena, &[0]),
        wide_storage: ArenaBuf::new(),
        name: record_name,
        variant: false,
    });
    let boxed_record = unsafe { __faber_clif_v1_dyn_box(arena, TAG_STRUCT, record as i64) };
    let object = unsafe { boxed_record.as_ref().expect("boxed genus") };
    assert_eq!(object.tag, TAG_STRUCT);
    assert_eq!(
        record_text_in(unsafe { &*(object.bits as *const Record) }, true),
        "{\"x\": 7}"
    );
}

#[test]
fn typed_tuple_display_preserves_nested_tuple_identity() {
    let arena = crate::test_arena_ptr();
    let text = text_new(arena, b"a");
    let nested = list_new_from(
        arena,
        &[(TAG_FLOAT, 0.5_f64.to_bits().cast_signed()), (TAG_BOOL, 1)],
    );
    let tuple = list_new_from(
        arena,
        &[(TAG_TEXT, text as i64), (TAG_TUPLE, nested as i64)],
    );
    assert_eq!(
        element_text_in(TAG_TUPLE, tuple as i64, false),
        "tuple [\"a\", tuple [0.5, true]]"
    );
}

#[test]
fn text_tuple_prefix_uses_active_display_tokens() {
    let arena = crate::test_arena_ptr();
    let prefix = __faber_clif_v1_text_tuple_prefix(arena);
    assert_eq!(unsafe { text_string(prefix) }, "tuple [");
}

#[test]
fn duplicate_preserves_optional_tuple_payloads() {
    let arena = crate::test_arena_ptr();
    let text = text_new(arena, b"kept");
    let tuple = list_new_from(arena, &[(TAG_TEXT, text as i64)]);
    let original = arena.put(Present {
        tag: TAG_TUPLE,
        bits: tuple as i64,
    });
    let copied = duplicate(arena, TAG_OPT, original as i64) as *const Present;
    assert_ne!(unsafe { (*copied).bits }, tuple as i64);
    assert_eq!(unsafe { (*copied).tag }, TAG_TUPLE);
}

#[test]
fn inf_to_u64_checks_the_full_unsigned_range() {
    let arena = crate::test_arena_ptr();
    let maximum =
        unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, b"18446744073709551615")) };
    let converted = unsafe { inf::__faber_clif_v1_inf_to_u64(arena, maximum) };
    assert_eq!(u64::from_ne_bytes(converted.to_ne_bytes()), u64::MAX);
    assert_eq!(PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed), 0);

    for digits in [b"18446744073709551616".as_slice(), b"-1"] {
        let value = unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits)) };
        assert_eq!(unsafe { inf::__faber_clif_v1_inf_to_u64(arena, value) }, 0);
        assert_eq!(PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed), 6);
    }
}

#[test]
fn dynamic_list_failure_selects_the_whole_fallback() {
    let arena = crate::test_arena_ptr();

    let source_list = list_new_from(
        arena,
        &[
            (TAG_INT, 1),
            (TAG_TEXT, text_new(arena, b"not an integer") as i64),
        ],
    );
    let fallback_list = list_new_from(arena, &[(TAG_INT, 9)]);
    let converted_list =
        unsafe { __faber_clif_v1_dyn_list_int_default(arena, source_list, fallback_list) };
    assert_eq!(
        unsafe { list_ref(converted_list) }.items.as_slice(),
        &[(TAG_INT, 9)],
        "one invalid item must recover the entire list"
    );
}

#[test]
fn dynamic_map_failure_selects_the_whole_fallback() {
    let arena = crate::test_arena_ptr();
    let source_map = __faber_clif_v1_map_new(arena, 0);
    let fallback_map = __faber_clif_v1_map_new(arena, 0);
    let good_key = text_new(arena, b"good");
    let bad_key = text_new(arena, b"bad");
    let fallback_key = text_new(arena, b"fallback");
    unsafe {
        __faber_clif_v1_map_set(arena, source_map, TAG_TEXT, good_key as i64, TAG_INT, 1);
        __faber_clif_v1_map_set(
            arena,
            source_map,
            TAG_TEXT,
            bad_key as i64,
            TAG_TEXT,
            text_new(arena, b"not an integer") as i64,
        );
        __faber_clif_v1_map_set(
            arena,
            fallback_map,
            TAG_TEXT,
            fallback_key as i64,
            TAG_INT,
            9,
        );
    }
    let converted_map =
        unsafe { __faber_clif_v1_dyn_map_int_default(arena, source_map, fallback_map) };
    assert_eq!(
        unsafe { __faber_clif_v1_map_eq(arena, converted_map, fallback_map) },
        1,
        "one invalid value must recover the entire map"
    );
}

#[test]
fn inf_pack_formats_full_radix_payloads_and_rejects_negative_values() {
    let arena = crate::test_arena_ptr();
    let digits = text_new(arena, b"18446744073709551616");
    let value = unsafe { inf::__faber_clif_v1_inf_digits(arena, digits) };
    let packed = unsafe { inf::__faber_clif_v1_inf_pack(arena, value, 17, 16) };
    assert_eq!(unsafe { text_bytes(packed) }, b"10000000000000000");

    let negative_digits = text_new(arena, b"-1");
    let negative = unsafe { inf::__faber_clif_v1_inf_digits(arena, negative_digits) };
    assert!(unsafe { inf::__faber_clif_v1_inf_pack(arena, negative, 17, 16) }.is_null());
    // The sign predicate behind the compiler's negative-source failure identity.
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_negative(arena, negative) },
        1
    );
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_negative(arena, value) },
        0
    );
}

#[test]
fn inf_left_shift_accepts_unbounded_shift_counts() {
    let arena = crate::test_arena_ptr();
    let base = unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, b"2")) };
    let shift = unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, b"100")) };
    let shifted = unsafe { inf::__faber_clif_v1_inf_shift(arena, base, shift, 0) };
    assert_eq!(
        unsafe { inf::text(shifted) },
        "2535301200456458802993406410752"
    );
}

#[test]
fn inf_list_sum_is_exact_and_handles_empty_input() {
    let arena = crate::test_arena_ptr();
    let arr = crate::rt_v1::__faber_rt_v1_array_new(arena, 19 /* VALUE_KIND_MAGNUS */);
    let empty_sum = unsafe { crate::rt_v1_numerics::__faber_rt_v1_inf_list_sum(arena, arr) };
    assert_eq!(unsafe { inf::text(empty_sum) }, "0");
    let one = unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, b"1")) };
    let large = unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, b"1267650600228229401496703205376"))
    };
    unsafe {
        crate::rt_v1::__faber_rt_v1_array_push(arena, arr, one as i64);
        crate::rt_v1::__faber_rt_v1_array_push(arena, arr, large as i64);
    }
    let sum = unsafe { crate::rt_v1_numerics::__faber_rt_v1_inf_list_sum(arena, arr) };
    assert_eq!(unsafe { inf::text(sum) }, "1267650600228229401496703205377");
    let items = [
        (TAG_INT, 2),
        (TAG_U64, 3),
        (TAG_INF, one as i64),
        (TAG_INF, large as i64),
    ];
    let list = list_new_from(arena, &items);
    let total = unsafe { inf::__faber_clif_v1_list_sum_inf(arena, list) };
    assert_eq!(
        unsafe { inf::text(total) },
        "1267650600228229401496703205382"
    );

    let empty = list_new_from(arena, &[]);
    let total = unsafe { inf::__faber_clif_v1_list_sum_inf(arena, empty) };
    assert_eq!(unsafe { inf::text(total) }, "0");
}

#[test]
fn list_sum_u64_preserves_values_beyond_signed_i64() {
    let arena = crate::test_arena_ptr();
    let items = [(TAG_INT, i64::MAX), (TAG_INT, i64::MAX)];
    let list = list_new_from(arena, &items);
    let total = unsafe { __faber_clif_v1_list_sum_u64(arena, list) };
    assert_eq!(u64::from_ne_bytes(total.to_ne_bytes()), u64::MAX - 1);
}

#[test]
fn list_sum_wide_preserves_unsigned_payloads_above_i64() {
    let arena = crate::test_arena_ptr();
    let items = [(TAG_INT, i64::MIN), (TAG_INT, 7)];
    let list = list_new_from(arena, &items);
    let mode = 1;
    let low = unsafe { __faber_clif_v1_list_sum_wide(arena, list, mode) };
    let high = WIDE_HIGH.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(join_wide(low, high), i128::from(1_u64 << 63) + 7);
}

#[test]
fn list_sum_wide_unsigned_exceeds_u64() {
    let arena = crate::test_arena_ptr();
    let items = [(TAG_INT, -1), (TAG_INT, -1)];
    let list = list_new_from(arena, &items);
    let low = unsafe { __faber_clif_v1_list_sum_wide(arena, list, 1) };
    let high = WIDE_HIGH.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(join_wide(low, high), i128::from(u64::MAX) * 2);
}

#[test]
fn list_with_capacity_honors_the_hint_and_survives_bad_counts() {
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);

    let empty = __faber_clif_v1_list_with_capacity(arena, 0);
    assert_eq!(unsafe { list_ref(empty) }.items.capacity(), 0);
    unsafe { __faber_clif_v1_list_push(arena, empty, TAG_INT, 1) };
    assert_eq!(unsafe { __faber_clif_v1_list_len(arena, empty) }, 1);

    let hinted = __faber_clif_v1_list_with_capacity(arena, 64);
    assert_eq!(unsafe { list_ref(hinted) }.items.capacity(), 64);
    assert_eq!(unsafe { __faber_clif_v1_list_len(arena, hinted) }, 0);
    for value in 0..64_i64 {
        unsafe { __faber_clif_v1_list_push(arena, hinted, TAG_INT, value) };
    }
    assert_eq!(unsafe { __faber_clif_v1_list_len(arena, hinted) }, 64);
    assert_eq!(unsafe { __faber_clif_v1_list_get(arena, hinted, 63) }, 63);

    // A negative or absurd count clamps instead of failing: capacity is only a hint.
    let negative = __faber_clif_v1_list_with_capacity(arena, -3);
    assert_eq!(unsafe { list_ref(negative) }.items.capacity(), 0);
    let absurd = __faber_clif_v1_list_with_capacity(arena, i64::MAX);
    let capacity = unsafe { list_ref(absurd) }.items.capacity();
    assert!(
        capacity > 0 && capacity <= LIST_CAPACITY_HINT_MAX,
        "clamped hint, got {capacity}"
    );
    unsafe { __faber_clif_v1_list_push(arena, absurd, TAG_INT, 7) };
    assert_eq!(unsafe { __faber_clif_v1_list_len(arena, absurd) }, 1);
}

#[test]
fn anonymous_record_display_tracks_first_write_order() {
    let arena = crate::test_arena_ptr();
    let empty_name = text_new(arena, b"");
    let record = unsafe { __faber_clif_v1_record_new(arena, empty_name, 0) };
    let steps = text_new(arena, b"steps");
    let loss = text_new(arena, b"loss");
    unsafe {
        __faber_clif_v1_record_set(arena, record, 1, steps, TAG_INT, 4);
        __faber_clif_v1_record_set(
            arena,
            record,
            0,
            loss,
            TAG_FLOAT,
            3.0_f64.to_bits().cast_signed(),
        );
    }
    assert_eq!(
        record_text(unsafe { &*record }),
        "{ steps = 4, loss = 3.0 }"
    );
}

#[test]
fn updating_integer_record_field_does_not_duplicate_display_order() {
    let arena = crate::test_arena_ptr();
    let empty_name = text_new(arena, b"");
    let record = unsafe { __faber_clif_v1_record_new(arena, empty_name, 0) };
    let count = text_new(arena, b"count");
    unsafe {
        __faber_clif_v1_record_set(arena, record, 0, count, TAG_INT, 1);
        __faber_clif_v1_record_set(arena, record, 0, count, TAG_INT, 2);
    }
    assert_eq!(record_text(unsafe { &*record }), "{ count = 2 }");
}

#[test]
fn list_encode_bytes_does_not_suppress_cast_lints() {
    let source = include_str!("numeric.rs");
    let encoder_doc = source
        .find("/// Every element of a list written as its own bytes")
        .expect("list encoder documentation exists");
    let attributes_start = source[..encoder_doc]
        .rfind("\n\n")
        .map_or(0, |offset| offset + 2);
    let declaration_start = source[encoder_doc..]
        .find("pub unsafe extern \"C\" fn __faber_clif_v1_list_encode_bytes")
        .map(|offset| encoder_doc + offset)
        .expect("list encoder declaration exists");
    let declaration = &source[attributes_start..declaration_start];

    assert!(
        !declaration.contains("#[allow") && !declaration.contains("clippy::cast_possible"),
        "the list byte encoder must not suppress cast lints"
    );
}

#[test]
fn dyn_scalar_cell_does_not_suppress_cast_precision_loss() {
    let source = include_str!("dynamic.rs");
    let helper_start = source
        .find("fn dyn_scalar_cell(")
        .expect("dynamic scalar helper declaration exists");
    let helper_end = source[helper_start..]
        .find("\n/// Read one list cell")
        .map(|offset| helper_start + offset)
        .expect("dynamic cell helper documentation follows");
    let helper = &source[helper_start..helper_end];

    assert!(
        !helper.contains("#[allow") && !helper.contains("clippy::cast_precision_loss"),
        "integer widening must not suppress cast-precision lints"
    );
}

#[test]
fn dynamic_scalar_cells_widen_integers_with_nearest_even_rounding() {
    let cases: [(i64, f64); 8] = [
        (0, 0.0),
        (-1, -1.0),
        (9_007_199_254_740_993, 9_007_199_254_740_992.0),
        (9_007_199_254_740_995, 9_007_199_254_740_996.0),
        (-9_007_199_254_740_993, -9_007_199_254_740_992.0),
        (-9_007_199_254_740_995, -9_007_199_254_740_996.0),
        (i64::MIN, -9_223_372_036_854_775_808.0),
        (i64::MAX, 9_223_372_036_854_775_808.0),
    ];
    for (value, expected) in cases {
        assert_eq!(
            dyn_scalar_cell(1, TAG_INT, value),
            Some((TAG_FLOAT, expected.to_bits().cast_signed()))
        );
    }
}

#[test]
fn f64_to_f32_bits_rounds_nearest_even_at_binary32_boundaries() {
    assert_eq!(f64_to_f32_bits(1.0), 1.0_f32.to_bits());
    assert_eq!(f64_to_f32_bits(1.0 + 2.0_f64.powi(-24)), 1.0_f32.to_bits());
    assert_eq!(
        f64_to_f32_bits(1.0 + 3.0 * 2.0_f64.powi(-24)),
        1.0_f32.to_bits() + 2
    );
    assert_eq!(f64_to_f32_bits(2.0_f64.powi(-149)), 1);
    assert_eq!(f64_to_f32_bits(2.0_f64.powi(-150)), 0);
    assert_eq!(f64_to_f32_bits(-2.0_f64.powi(-150)), 0x8000_0000);
    assert_eq!(f64_to_f32_bits(f64::from(f32::MAX)), f32::MAX.to_bits());
    assert_eq!(f64_to_f32_bits(f64::INFINITY), f32::INFINITY.to_bits());
    assert!(f32::from_bits(f64_to_f32_bits(f64::NAN)).is_nan());
}

#[test]
fn list_encode_bytes_preserves_integer_bits_and_narrows_float_cells() {
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let floats = list_new_from(arena, &[(TAG_FLOAT, 1.5_f64.to_bits().cast_signed())]);
    let encoded = unsafe { __faber_clif_v1_list_encode_bytes(arena, floats, 4, 4) };
    assert_eq!(
        unsafe { list_ref(encoded) }.items.as_slice(),
        &[
            (TAG_BITS, 0),
            (TAG_BITS, 0),
            (TAG_BITS, 192),
            (TAG_BITS, 63)
        ]
    );

    let integers = list_new_from(arena, &[(TAG_INT, -1)]);
    let encoded = unsafe { __faber_clif_v1_list_encode_bytes(arena, integers, 8, 0) };
    assert_eq!(
        unsafe { list_ref(encoded) }.items.as_slice(),
        &[(TAG_BITS, 255); 8]
    );
}

#[test]
fn interval_query_clamp_honors_ascending_descending_and_empty_bounds() {
    let arena = crate::test_arena_ptr();
    let asc_excl = list_new_from(arena, &[(TAG_INT, 5), (TAG_INT, 10), (TAG_BOOL, 0)]);
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, asc_excl, 3) },
        5
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, asc_excl, 10) },
        9
    );

    let desc_excl = list_new_from(arena, &[(TAG_INT, 10), (TAG_INT, 5), (TAG_BOOL, 0)]);
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, desc_excl, 3) },
        6
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, desc_excl, 20) },
        10
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, desc_excl, 8) },
        8
    );

    let desc_incl = list_new_from(arena, &[(TAG_INT, 10), (TAG_INT, 5), (TAG_BOOL, 1)]);
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, desc_incl, 3) },
        5
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, desc_incl, 12) },
        10
    );

    let empty_min = list_new_from(
        arena,
        &[(TAG_INT, i64::MIN), (TAG_INT, i64::MIN), (TAG_BOOL, 0)],
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, empty_min, 0) },
        0
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 2, empty_min, 42) },
        42
    );

    // Mode 2 (range-to-range clamp) handles descending receivers and returns null when disjoint.
    let desc_full = list_new_from(arena, &[(TAG_INT, 10), (TAG_INT, 0), (TAG_BOOL, 1)]);
    let window = list_new_from(arena, &[(TAG_INT, 2), (TAG_INT, 8), (TAG_BOOL, 1)]);
    let clamped_box = unsafe { __faber_clif_v1_interval_combine(arena, 2, desc_full, window) };
    assert!(!clamped_box.is_null(), "descending clamp should intersect");
    let clamped_list = unsafe { __faber_clif_v1_opt_bits(arena, clamped_box) as *const List };
    assert_eq!(unsafe { interval_parts(clamped_list) }, (8, 2, true));

    // Mode 2 also retains a stepped target's stride.
    let stepped_target = list_new_from(
        arena,
        &[(TAG_INT, 0), (TAG_INT, 10), (TAG_BOOL, 1), (TAG_INT, 2)],
    );
    let stepped_box =
        unsafe { __faber_clif_v1_interval_combine(arena, 2, desc_full, stepped_target) };
    assert!(
        !stepped_box.is_null(),
        "stepped target clamp should intersect"
    );
    let stepped_list = unsafe { __faber_clif_v1_opt_bits(arena, stepped_box) as *const List };
    assert_eq!(unsafe { interval_parts(stepped_list) }, (10, 0, true));
    assert_eq!(unsafe { interval_stride(stepped_list) }, 2);

    let left = list_new_from(arena, &[(TAG_INT, 0), (TAG_INT, 5), (TAG_BOOL, 0)]);
    let right = list_new_from(arena, &[(TAG_INT, 5), (TAG_INT, 10), (TAG_BOOL, 1)]);
    let disjoint_box = unsafe { __faber_clif_v1_interval_combine(arena, 2, left, right) };
    assert!(
        disjoint_box.is_null(),
        "disjoint range clamp must yield null for caller trap"
    );
}

#[test]
fn stepped_interval_query_and_materialization_honor_stride() {
    let arena = crate::test_arena_ptr();
    let interval = list_new_from(
        arena,
        &[(TAG_INT, 0), (TAG_INT, 10), (TAG_BOOL, 1), (TAG_INT, 2)],
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 0, interval, 0) },
        6
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 1, interval, 4) },
        1
    );
    assert_eq!(
        unsafe { __faber_clif_v1_interval_query(arena, 1, interval, 3) },
        0
    );
    let materialized = unsafe { __faber_clif_v1_interval_materialize(arena, interval) };
    assert_eq!(
        unsafe { list_ref(materialized) }.items.as_slice(),
        &[
            (TAG_INT, 0),
            (TAG_INT, 2),
            (TAG_INT, 4),
            (TAG_INT, 6),
            (TAG_INT, 8),
            (TAG_INT, 10),
        ]
    );

    let descending = list_new_from(
        arena,
        &[(TAG_INT, 10), (TAG_INT, 0), (TAG_BOOL, 1), (TAG_INT, 3)],
    );
    let materialized = unsafe { __faber_clif_v1_interval_materialize(arena, descending) };
    assert_eq!(
        unsafe { list_ref(materialized) }.items.as_slice(),
        &[(TAG_INT, 10), (TAG_INT, 7), (TAG_INT, 4), (TAG_INT, 1)]
    );
}

#[test]
fn stepped_list_and_text_windows_honor_interval_stride() {
    let arena = crate::test_arena_ptr();
    let interval = list_new_from(
        arena,
        &[(TAG_INT, 0), (TAG_INT, 6), (TAG_BOOL, 0), (TAG_INT, 2)],
    );
    let list = list_new_from(
        arena,
        &[
            (TAG_INT, 10),
            (TAG_INT, 20),
            (TAG_INT, 30),
            (TAG_INT, 40),
            (TAG_INT, 50),
            (TAG_INT, 60),
        ],
    );
    let window = unsafe { __faber_clif_v1_list_range(arena, list, interval) };
    assert_eq!(
        unsafe { list_ref(window) }.items.as_slice(),
        &[(TAG_INT, 10), (TAG_INT, 30), (TAG_INT, 50)]
    );

    let text_interval = list_new_from(
        arena,
        &[(TAG_INT, 0), (TAG_INT, 11), (TAG_BOOL, 0), (TAG_INT, 2)],
    );
    let text = text_new(arena, "hello world".as_bytes());
    let window = unsafe { __faber_clif_v1_text_range(arena, text, text_interval) };
    assert_eq!(unsafe { text_str(text_bytes(window)) }, "hlowrd");
}

#[test]
fn f64_cell_addresses_are_current_and_preserve_tags() {
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let float_bits = |value: f64| i64::from_ne_bytes(value.to_bits().to_ne_bytes());
    let list = list_new_from(
        arena,
        &[(TAG_FLOAT, float_bits(1.5)), (TAG_FLOAT, float_bits(2.5))],
    );

    let before = unsafe { __faber_clif_v1_list_f64_cell(arena, list, 1) };
    assert_eq!(unsafe { *before }, float_bits(2.5));
    unsafe { before.write(float_bits(9.25)) };
    assert_eq!(unsafe { list_ref(list) }.items[1].0, TAG_FLOAT);
    assert_eq!(
        unsafe { __faber_clif_v1_list_get(arena, list, 1) },
        float_bits(9.25)
    );

    for value in 0..8 {
        unsafe {
            __faber_clif_v1_list_push(arena, list, TAG_FLOAT, float_bits(f64::from(value)));
        }
    }
    let current = unsafe { __faber_clif_v1_list_f64_cell(arena, list, 1) };
    assert_ne!(before, current, "growth must trigger address reacquisition");
    assert_eq!(unsafe { *current }, float_bits(9.25));
    unsafe { current.write(float_bits(-0.5)) };
    assert_eq!(
        unsafe { __faber_clif_v1_list_get(arena, list, 1) },
        float_bits(-0.5)
    );
}

#[test]
fn i64_cell_addresses_reacquire_after_growth_and_preserve_integer_bits() {
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let list = list_new_from(arena, &[(TAG_INT, -7), (TAG_INT, 11)]);

    let before = unsafe { __faber_clif_v1_list_i64_cell(arena, list, 1) };
    assert_eq!(unsafe { *before }, 11);
    unsafe { before.write(-4) };
    assert_eq!(unsafe { list_ref(list) }.items[1], (TAG_INT, -4));

    for value in 0..8 {
        unsafe { __faber_clif_v1_list_push(arena, list, TAG_INT, value) };
    }
    let current = unsafe { __faber_clif_v1_list_i64_cell(arena, list, 1) };
    assert_ne!(before, current, "growth must trigger address reacquisition");
    assert_eq!(unsafe { *current }, -4);
    unsafe { current.write(i64::MIN) };
    assert_eq!(unsafe { list_ref(list) }.items[1], (TAG_INT, i64::MIN));
}

#[test]
fn bool_cell_addresses_preserve_tags_and_reacquire_after_growth() {
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let list = list_new_from(arena, &[(TAG_BOOL, 0), (TAG_BOOL, 1)]);

    let before = unsafe { __faber_clif_v1_list_bool_cell(arena, list, 1) };
    assert_eq!(unsafe { *before }, 1);
    unsafe { before.write(0) };
    assert_eq!(unsafe { list_ref(list) }.items[1], (TAG_BOOL, 0));
    assert_eq!(unsafe { __faber_clif_v1_list_get(arena, list, 1) }, 0);

    for value in 0..8 {
        unsafe { __faber_clif_v1_list_push(arena, list, TAG_BOOL, value & 1) };
    }
    let current = unsafe { __faber_clif_v1_list_bool_cell(arena, list, 1) };
    assert_ne!(before, current, "growth must trigger address reacquisition");
    assert_eq!(unsafe { *current }, 0);
    unsafe { current.write(1) };
    assert_eq!(unsafe { list_ref(list) }.items[1], (TAG_BOOL, 1));
}

#[test]
fn read_line_preserves_blank_lines_and_distinguishes_eof() {
    let mut input = std::io::Cursor::new(b"first\r\n\nlast\r");
    assert_eq!(
        read_line_from(&mut input).unwrap().as_deref(),
        Some("first")
    );
    assert_eq!(read_line_from(&mut input).unwrap().as_deref(), Some(""));
    assert_eq!(read_line_from(&mut input).unwrap().as_deref(), Some("last"));
    assert_eq!(read_line_from(&mut input).unwrap(), None);
}

#[test]
fn read_all_preserves_every_byte_and_distinguishes_empty_input() {
    for (bytes, expected) in [
        (&b"one\ntwo\n"[..], "one\ntwo\n"),
        (&b"first\nsecond\n"[..], "first\nsecond\n"),
    ] {
        let mut input = std::io::Cursor::new(bytes);
        assert_eq!(
            read_all_from(&mut input).unwrap().as_deref(),
            Some(expected)
        );
    }
    let mut empty = std::io::Cursor::new(b"");
    assert_eq!(read_all_from(&mut empty).unwrap(), None);
}

#[test]
fn dynamic_nested_map_values_keep_raw_tags_for_projection() {
    let arena = crate::test_arena_ptr();
    let outer = __faber_clif_v1_map_new(arena, 0);
    let inner = __faber_clif_v1_map_new(arena, 0);
    let outer_key = text_new(arena, b"nested");
    let inner_key = text_new(arena, b"answer");
    unsafe {
        __faber_clif_v1_map_set(arena, inner, TAG_TEXT, inner_key as i64, TAG_INT, 42);
        __faber_clif_v1_map_set(
            arena,
            outer,
            TAG_TEXT,
            outer_key as i64,
            TAG_MAP,
            inner as i64,
        );
    }

    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, outer as i64) };
    let outer_map = unsafe { &*(boxed.as_ref().expect("dynamic map box").bits as *const Map) };
    let nested =
        unsafe { __faber_clif_v1_map_get_opt(arena, outer_map, TAG_TEXT, outer_key as i64) };
    let nested = unsafe { nested.as_ref().expect("nested map entry") };
    assert_eq!(nested.tag, TAG_MAP, "map values keep raw tags, not TAG_OPT");

    let nested_map = nested.bits as *const Map;
    let projected = unsafe { __faber_clif_v1_map_values(arena, nested_map) };
    let projected = unsafe { list_ref(projected) };
    assert_eq!(projected.items.as_slice(), &[(TAG_INT, 42)]);
}

#[test]
fn dynamic_byte_lists_box_as_numbers_and_round_trip_as_bytes() {
    let arena = crate::test_arena_ptr();
    let bytes = list_new_from(arena, &[(TAG_BITS, 0xde), (TAG_BITS, 0xad)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, bytes as i64) };
    let boxed = unsafe { boxed.as_ref().expect("valor list") };
    assert_eq!(boxed.tag, TAG_LIST);
    let numbers = unsafe { list_ref(boxed.bits as *const List) };
    assert_eq!(list_text(numbers), "[222, 173]");
    assert!(numbers.items.iter().all(|&(tag, _)| tag == TAG_OPT));

    let round_trip = unsafe { __faber_clif_v1_dyn_bytes(arena, boxed) };
    assert!(!round_trip.is_null());
    assert_eq!(
        unsafe { list_ref(round_trip) }.items.as_slice(),
        &[(TAG_BITS, 0xde), (TAG_BITS, 0xad)]
    );

    // Boxing a list changes its elements, not how a scalar b8 is displayed.
    assert_eq!(element_text(TAG_BITS, 0xde), "0xde");
}

#[test]
fn empty_byte_lists_box_as_empty_number_lists_and_round_trip() {
    let arena = crate::test_arena_ptr();
    let bytes = list_new_from(arena, &[]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, bytes as i64) };
    let boxed = unsafe { boxed.as_ref().expect("valor list") };
    assert_eq!(boxed.tag, TAG_LIST);
    assert_eq!(
        list_text(unsafe { list_ref(boxed.bits as *const List) }),
        "[]"
    );

    let round_trip = unsafe { __faber_clif_v1_dyn_bytes(arena, boxed) };
    assert!(!round_trip.is_null());
    assert!(unsafe { list_ref(round_trip) }.items.is_empty());
}

#[test]
fn dynamic_scalar_lists_read_each_element_by_value_and_refuse_a_mismatch() {
    let arena = crate::test_arena_ptr();
    let ints = list_new_from(arena, &[(TAG_INT, 3), (TAG_INT, -7)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, ints as i64) };
    let boxed = unsafe { boxed.as_ref().expect("document list") };
    // A document list holds boxed elements; the typed read returns raw cells in a fresh list.
    let read = unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed, 0) };
    assert!(!read.is_null());
    assert_eq!(
        unsafe { list_ref(read) }.items.as_slice(),
        &[(TAG_INT, 3), (TAG_INT, -7)]
    );
    // Integers widen under the float kind; no other kind accepts them.
    let widened = unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed, 1) };
    assert!(!widened.is_null());
    assert_eq!(
        unsafe { list_ref(widened) }.items.as_slice(),
        &[
            (TAG_FLOAT, 3.0_f64.to_bits().cast_signed()),
            (TAG_FLOAT, (-7.0_f64).to_bits().cast_signed())
        ]
    );
    assert!(unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed, 2) }.is_null());
    assert!(unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed, 3) }.is_null());
    // An absent box and a non-list payload are refused; an empty list reads as an empty list.
    assert!(unsafe { __faber_clif_v1_dyn_scalar_list(arena, std::ptr::null(), 0) }.is_null());
    let empty = list_new_from(arena, &[]);
    let boxed_empty = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, empty as i64) };
    let read = unsafe { __faber_clif_v1_dyn_scalar_list(arena, boxed_empty, 3) };
    assert!(!read.is_null());
    assert!(unsafe { list_ref(read) }.items.is_empty());
}

#[test]
fn math_f64_code_6_is_the_real_cube_root() {
    assert_eq!(
        __faber_clif_v1_math_f64(crate::test_arena_ptr(), 6, -8.0),
        -2.0
    );
    assert_eq!(
        __faber_clif_v1_math_f64(crate::test_arena_ptr(), 6, 8.0),
        2.0
    );
    assert!(__faber_clif_v1_math_f64(crate::test_arena_ptr(), 6, -0.0).is_sign_negative());
}

#[test]
fn text_concat_and_integer_text_keep_exact_bytes() {
    let left = text_new(crate::test_arena_ptr(), "héllo".as_bytes());
    let right = text_new(crate::test_arena_ptr(), " world".as_bytes());
    let joined = unsafe { __faber_clif_v1_text_concat(crate::test_arena_ptr(), left, right) };
    assert_eq!(unsafe { text_bytes(joined) }, "héllo world".as_bytes());

    for (value, expected) in [
        (0, "0"),
        (-1, "-1"),
        (i64::MIN, "-9223372036854775808"),
        (i64::MAX, "9223372036854775807"),
    ] {
        let text = unsafe { __faber_clif_v1_text_from_i64(crate::test_arena_ptr(), value) };
        assert_eq!(unsafe { text_bytes(text) }, expected.as_bytes());
    }
}

#[test]
fn text_concat_fills_one_arena_block_and_keeps_empty_operands_exact() {
    let arena = crate::test_arena_ptr();
    let empty = text_new(arena, b"");
    let left = text_new(arena, "salve".as_bytes());
    let before = unsafe { (*arena).allocations() };
    let joined = unsafe { __faber_clif_v1_text_concat(arena, left, empty) };
    // The header and both operands land in one arena block, and the operands
    // themselves are untouched.
    assert_eq!(unsafe { (*arena).allocations() } - before, 1);
    assert_eq!(unsafe { text_bytes(joined) }, b"salve");
    assert_eq!(unsafe { text_bytes(left) }, b"salve");
    assert_eq!(unsafe { text_bytes(empty) }, b"");
    let empty_join = unsafe { __faber_clif_v1_text_concat(arena, empty, empty) };
    assert_eq!(unsafe { text_bytes(empty_join) }, b"");
}

#[test]
fn text_join_writes_every_part_once_into_one_block() {
    let arena = crate::test_arena_ptr();
    let parts = [
        text_new(arena, "vitae".as_bytes()),
        text_new(arena, b"|"),
        text_new(arena, b"17"),
        text_new(arena, b""),
        text_new(arena, " vale".as_bytes()),
    ];
    let before = unsafe { (*arena).allocations() };
    let joined = unsafe { __faber_clif_v1_text_join(arena, 5, parts.as_ptr()) };
    // The header and every part land in one arena block, and the parts are
    // untouched.
    assert_eq!(unsafe { (*arena).allocations() } - before, 1);
    assert_eq!(unsafe { text_bytes(joined) }, "vitae|17 vale".as_bytes());
    assert_eq!(unsafe { text_bytes(parts[0]) }, b"vitae");
    // Zero parts join to the empty text; one part keeps its bytes.
    let none = unsafe { __faber_clif_v1_text_join(arena, 0, parts.as_ptr()) };
    assert_eq!(unsafe { text_bytes(none) }, b"");
    let one = unsafe { __faber_clif_v1_text_join(arena, 1, parts.as_ptr()) };
    assert_eq!(unsafe { text_bytes(one) }, b"vitae");
}

#[test]
fn inf_bitwise_and_wide_conversions_remain_exact() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    let large = integer("18446744073709551616");
    let minus_one = integer("-1");
    for (operation, expected) in [
        (5, "18446744073709551616"),
        (6, "-1"),
        (7, "-18446744073709551617"),
    ] {
        let result = unsafe { inf::__faber_clif_v1_inf_binary(arena, large, minus_one, operation) };
        assert_eq!(unsafe { inf::text(result) }, expected);
    }

    let maximum = integer("18446744073709551615");
    assert_eq!(
        u64::from_ne_bytes(
            unsafe { inf::__faber_clif_v1_inf_to_u64(arena, maximum) }.to_ne_bytes()
        ),
        u64::MAX
    );
    assert_eq!(PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed), 0);
    assert_eq!(unsafe { inf::__faber_clif_v1_inf_to_u64(arena, large) }, 0);
    assert_eq!(PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed), 6);

    let decimal = arena
        .put(dec::Dec::narrow((1_i128 << 64) * 10 + 5, 1))
        .cast::<u8>();
    let rounded = unsafe { dec::__faber_clif_v1_inf_from_dec(arena, decimal, 3) };
    assert_eq!(unsafe { inf::text(rounded) }, "18446744073709551616");
    assert_eq!(PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn inf_shift_float_decimal_compare_and_radix_pack_match_exact_values() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    let one = integer("1");
    let count = integer("64");
    let shifted = unsafe { inf::__faber_clif_v1_inf_shift(arena, one, count, 0) };
    assert_eq!(unsafe { inf::text(shifted) }, "18446744073709551616");
    let packed = unsafe { inf::__faber_clif_v1_inf_pack(arena, shifted, 17, 16) };
    assert_eq!(unsafe { text_str(text_bytes(packed)) }, "10000000000000000");

    let decimal = unsafe { dec::__faber_clif_v1_dec_from_text(arena, text_new(arena, b"1.5")) };
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_dec_compare(arena, integer("1"), decimal) },
        -1
    );
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_dec_compare(arena, integer("2"), decimal) },
        1
    );
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_float(arena, integer("7"), 0) },
        7.0
    );
    assert_eq!(
        unsafe { inf::__faber_clif_v1_inf_float_compare(arena, integer("1"), 1.5) },
        -1
    );
    assert_eq!(
        unsafe {
            inf::__faber_clif_v1_inf_float_compare(
                arena,
                integer("9007199254740993"),
                9_007_199_254_740_992.0,
            )
        },
        1
    );
}

#[test]
fn inf_approximate_equality_matches_the_exact_default_tolerance_rule() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    // `10^9 · |a − b| ≤ max(|a|, |b|)` exactly: a difference of one is inside at
    // 10^12, never at 5, and doubling 2^64 is far outside.
    for (left, right, expected) in [
        ("1000000000000", "1000000000001", true),
        ("5", "6", false),
        ("18446744073709551616", "18446744073709551617", true),
        ("18446744073709551616", "18446744073709551616", true),
        ("18446744073709551616", "36893488147419103232", false),
        ("-7", "-7", true),
    ] {
        assert_eq!(
            unsafe { inf::__faber_clif_v1_approx_inf(arena, integer(left), integer(right)) },
            i8::from(expected),
            "{left} ≈ {right}"
        );
    }
    // A bounded peer joins through the same rule: 5 against the inf 5 is equal.
    let bounded = inf::__faber_clif_v1_inf_int(arena, 5);
    assert_eq!(
        unsafe { inf::__faber_clif_v1_approx_inf(arena, bounded, integer("5")) },
        1
    );
}

#[test]
fn inf_shifts_keep_sign_and_accept_huge_counts_without_materializing_them() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    let huge = integer("18446744073709551616");
    for (value, count, direction, expected) in [
        ("0", huge, 0, "0"),
        ("5", huge, 1, "0"),
        ("-5", huge, 1, "-1"),
        ("-5", integer("1"), 1, "-3"),
        ("-5", integer("0"), 0, "-5"),
    ] {
        let result =
            unsafe { inf::__faber_clif_v1_inf_shift(arena, integer(value), count, direction) };
        assert_eq!(unsafe { inf::text(result) }, expected);
    }
}

#[test]
fn inf_float_rounding_keeps_sticky_bits_and_overflow_boundaries() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    // 2^60 + 2^36 + 1 lies just above an f32 midpoint. Rounding first to
    // nearest-even f64 would erase the final bit and incorrectly round down.
    let above_tie = integer("1152921573326323713");
    let below_negative_tie = integer("-1152921573326323713");
    let rounded = f64::from(f32::from_bits(0x5d80_0001));
    for width in [1, 3] {
        assert_eq!(
            unsafe { inf::__faber_clif_v1_inf_float(arena, above_tie, width) },
            rounded
        );
        assert_eq!(
            unsafe { inf::__faber_clif_v1_inf_float(arena, below_negative_tie, width) },
            -rounded
        );
    }
    for (digits, width, expected) in [
        ("9007199254740993", 0, 9_007_199_254_740_992.0),
        ("9007199254740995", 0, 9_007_199_254_740_996.0),
        ("65519", 2, 65_519.0),
        ("65520", 2, f64::INFINITY),
        ("-65520", 2, f64::NEG_INFINITY),
    ] {
        assert_eq!(
            unsafe { inf::__faber_clif_v1_inf_float(arena, integer(digits), width) },
            expected
        );
    }
}

#[test]
fn inf_mixed_comparisons_keep_fraction_sign_and_unordered_values() {
    let arena = crate::test_arena_ptr();
    let integer = |digits: &str| unsafe {
        inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes()))
    };
    for (digits, fraction, expected) in [
        ("-2", "-1.5", -1),
        ("-1", "-1.5", 1),
        ("0", "-0.5", 1),
        ("0", "0.5", -1),
        ("-1", "-1.0", 0),
        ("18446744073709551616", "1.5", 1),
        ("-18446744073709551616", "1.5", -1),
    ] {
        let decimal = unsafe {
            dec::__faber_clif_v1_dec_from_text(arena, text_new(arena, fraction.as_bytes()))
        };
        assert_eq!(
            unsafe { inf::__faber_clif_v1_inf_dec_compare(arena, integer(digits), decimal) },
            expected
        );
    }
    let zero = integer("0");
    for (float, expected) in [
        (f64::NAN, 2),
        (f64::NEG_INFINITY, 1),
        (f64::INFINITY, -1),
        (-0.0, 0),
        (-0.5, 1),
        (0.5, -1),
    ] {
        assert_eq!(
            unsafe { inf::__faber_clif_v1_inf_float_compare(arena, zero, float) },
            expected
        );
    }
}

#[test]
fn open_data_boxes_inf_with_canonical_integer_tags_and_exact_payloads() {
    let arena = crate::test_arena_ptr();
    for (digits, tag) in [
        ("7", TAG_INT),
        ("-9223372036854775808", TAG_INT),
        ("9223372036854775808", TAG_INF),
        ("18446744073709551616", TAG_INF),
        ("-18446744073709551617", TAG_INF),
    ] {
        let value =
            unsafe { inf::__faber_clif_v1_inf_digits(arena, text_new(arena, digits.as_bytes())) };
        let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_INF, value as i64) };
        assert_eq!(unsafe { &*boxed }.tag, tag, "{digits}");
        let recovered = unsafe { inf::__faber_clif_v1_inf_unbox(arena, boxed) };
        assert!(!recovered.is_null());
        assert_eq!(unsafe { inf::text(recovered) }, digits);

        let list = list_new_from(arena, &[(TAG_INF, value as i64)]);
        let boxed_list = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, list as i64) };
        let elements = unsafe { list_ref((*boxed_list).bits as *const List) };
        let (element_tag, bits) = elements.items[0];
        assert_eq!(element_tag, TAG_OPT, "{digits}");
        let element = bits as *const Present;
        assert_eq!(unsafe { &*element }.tag, tag, "{digits}");
        let recovered = unsafe { inf::__faber_clif_v1_inf_unbox(arena, element) };
        assert!(!recovered.is_null());
        assert_eq!(unsafe { inf::text(recovered) }, digits);
    }
}

#[test]
fn anonymous_record_display_has_no_leading_name_separator() {
    let arena = crate::test_arena_ptr();
    let empty_name = text_new(arena, b"");
    let field_name = text_new(arena, b"field");
    let empty = Record {
        name: empty_name,
        variant: false,
        fields: ArenaBuf::new(),
        display_order: ArenaBuf::new(),
        wide_storage: ArenaBuf::new(),
    };
    let fields = ArenaBuf::from_slice(
        arena,
        &[radix_runtime_contract::clif_shapes::FaberClifRecordField {
            name: field_name,
            tag: TAG_INT,
            initialized: 1,
            bits: 9,
        }],
    );
    let one_field = Record {
        name: empty_name,
        variant: false,
        fields,
        display_order: ArenaBuf::from_slice(arena, &[0]),
        wide_storage: ArenaBuf::new(),
    };
    assert_eq!(record_text(&empty), "{}");
    assert_eq!(record_text(&one_field), "{ field = 9 }");
}

#[test]
fn map_equality_distinguishes_ordered_ledgers_from_unordered_maps() {
    let arena = crate::test_arena_ptr();
    let left = __faber_clif_v1_map_new(arena, 0);
    let right = __faber_clif_v1_map_new(arena, 0);
    let b_left = text_new(arena, b"b");
    let a_left = text_new(arena, b"a");
    let b_right = text_new(arena, b"b");
    let a_right = text_new(arena, b"a");
    unsafe {
        __faber_clif_v1_map_set(arena, left, TAG_TEXT, b_left as i64, TAG_INT, 2);
        __faber_clif_v1_map_set(arena, left, TAG_TEXT, a_left as i64, TAG_INT, 1);
        __faber_clif_v1_map_set(arena, right, TAG_TEXT, a_right as i64, TAG_INT, 1);
        __faber_clif_v1_map_set(arena, right, TAG_TEXT, b_right as i64, TAG_INT, 2);
        assert_eq!(__faber_clif_v1_map_eq(arena, left, right), 1);
        assert_eq!(__faber_clif_v1_ledger_eq(arena, left, right), 0);
    }
}

#[test]
fn ledger_flag_preserves_dynamic_display_order_through_duplication() {
    let arena = crate::test_arena_ptr();
    let map = __faber_clif_v1_map_new(arena, 0);
    let ledger = __faber_clif_v1_map_new(arena, 2);
    unsafe {
        for target in [map, ledger] {
            __faber_clif_v1_map_set(
                arena,
                target,
                TAG_TEXT,
                text_new(arena, b"b") as i64,
                TAG_INT,
                2,
            );
            __faber_clif_v1_map_set(
                arena,
                target,
                TAG_TEXT,
                text_new(arena, b"a") as i64,
                TAG_INT,
                1,
            );
        }
        assert!(!(*map).ledger);
        assert!((*ledger).ledger);
        assert_eq!(map_text_in(&*map, true), "{\"a\": 1, \"b\": 2}");
        assert_eq!(map_text_in(&*ledger, true), "{\"b\": 2, \"a\": 1}");

        let copied = duplicate(arena, TAG_LEDGER, ledger as i64) as *mut Map;
        assert!((*copied).ledger);
        assert_eq!(map_text_in(&*copied, true), "{\"b\": 2, \"a\": 1}");
    }
}

#[test]
#[ignore = "timing oracle: run with --release -- --ignored --nocapture"]
fn indexed_map_insert_scaling_probe() {
    use std::time::Instant;
    for count in [256i64, 512, 1024, 2048] {
        let before = Instant::now();
        let mut entries = Vec::new();
        for key in 0..count {
            if entries
                .iter()
                .position(|&(tag, bits, _, _)| tag == TAG_INT && element_equal(TAG_INT, bits, key))
                .is_none()
            {
                entries.push((TAG_INT, key, TAG_INT, key));
            }
        }
        let before_us = before.elapsed().as_micros();

        let after = Instant::now();
        let map = __faber_clif_v1_map_new(crate::test_arena_ptr(), 0);
        for key in 0..count {
            unsafe {
                __faber_clif_v1_map_set(crate::test_arena_ptr(), map, TAG_INT, key, TAG_INT, key);
            }
        }
        let after_us = after.elapsed().as_micros();
        println!("map_insert_scaling n={count} scan_us={before_us} indexed_us={after_us}");
    }
}

#[test]
fn integer_map_index_collisions_preserve_keys_and_tags() {
    let arena = crate::test_arena_ptr();
    let map = __faber_clif_v1_map_new(arena, 0);
    let slot = 5;
    let keys: Vec<i64> = (0..10_000)
        .filter(|&key| map_key_hash(TAG_INT, key).is_some_and(|hash| hash & 15 == slot))
        .take(8)
        .collect();
    assert_eq!(keys.len(), 8);
    for &key in &keys {
        unsafe { __faber_clif_v1_map_set(arena, map, TAG_INT, key, TAG_INT, key * 10) };
    }
    // Replacing a key in the collision chain must not append a second entry.
    let replaced_key = keys[2];
    unsafe { __faber_clif_v1_map_set(arena, map, TAG_INT, replaced_key, TAG_INT, 999) };
    // A different numeric tag with identical bits is a distinct map key.
    unsafe { __faber_clif_v1_map_set(arena, map, TAG_U64, keys[0], TAG_INT, 777) };

    assert_eq!(unsafe { __faber_clif_v1_map_len(arena, map) }, 9);
    for &key in &keys {
        let expected = if key == replaced_key { 999 } else { key * 10 };
        assert_eq!(
            unsafe { __faber_clif_v1_map_get(arena, map, TAG_INT, key) },
            expected
        );
    }
    assert_eq!(
        unsafe { __faber_clif_v1_map_get(arena, map, TAG_U64, keys[0]) },
        777
    );
}

#[test]
fn indexed_map_grows_at_eighty_percent_fill_and_keeps_every_key() {
    let arena = crate::test_arena_ptr();
    let set = __faber_clif_v1_map_new(arena, 1);
    // 2050 keys pass the fill threshold of a 1024-slot index (819) and then of the
    // 2048-slot one it rebuilds (1638), so the growth path runs twice over a set that
    // keeps filling afterwards.
    for key in 0..2050i64 {
        unsafe { __faber_clif_v1_map_set(arena, set, TAG_INT, key, TAG_INT, 0) };
    }
    assert_eq!(unsafe { __faber_clif_v1_map_len(arena, set) }, 2050);
    for key in 0..2050i64 {
        assert_eq!(
            unsafe { __faber_clif_v1_map_has(arena, set, TAG_INT, key) },
            1,
            "present key {key}"
        );
        assert_eq!(
            unsafe { __faber_clif_v1_map_has(arena, set, TAG_INT, key + 100_000) },
            0,
            "absent key {key}"
        );
    }
}

#[test]
fn indexed_map_preserves_order_equality_and_delete_probe_chains() {
    let map = __faber_clif_v1_map_new(crate::test_arena_ptr(), 1);
    for key in 0..512 {
        unsafe {
            __faber_clif_v1_map_set(
                crate::test_arena_ptr(),
                map,
                TAG_INT,
                key,
                TAG_INT,
                key * 10,
            );
        }
    }
    for key in (0..512).step_by(3) {
        assert_eq!(
            unsafe { __faber_clif_v1_map_remove(crate::test_arena_ptr(), map, TAG_INT, key) },
            1
        );
        assert_eq!(
            unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), map, TAG_INT, key) },
            0
        );
        for probe in key.saturating_sub(2).max(0)..=(key + 2).min(511) {
            assert_eq!(
                unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), map, TAG_INT, probe) },
                i8::from(probe % 3 != 0 || probe > key),
                "removed {key}, probing {probe}"
            );
        }
    }
    for key in 0..512 {
        assert_eq!(
            unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), map, TAG_INT, key) },
            i8::from(key % 3 != 0)
        );
    }
    let expected: Vec<i64> = (0..512).filter(|key| key % 3 != 0).collect();
    assert_eq!(
        unsafe { list_ref(__faber_clif_v1_map_keys(crate::test_arena_ptr(), map)) }.items,
        expected
            .iter()
            .map(|&key| (TAG_INT, key))
            .collect::<Vec<_>>()
    );

    // Equal text at distinct addresses must share a bucket and replace.
    let text_map = __faber_clif_v1_map_new(crate::test_arena_ptr(), 0);
    let first = text_new(crate::test_arena_ptr(), b"same key");
    let second = text_new(crate::test_arena_ptr(), b"same key");
    for key in 0..12 {
        let text = text_new(crate::test_arena_ptr(), format!("key-{key}").as_bytes());
        unsafe {
            __faber_clif_v1_map_set(
                crate::test_arena_ptr(),
                text_map,
                TAG_TEXT,
                text as i64,
                TAG_INT,
                key,
            );
        }
    }
    unsafe {
        __faber_clif_v1_map_set(
            crate::test_arena_ptr(),
            text_map,
            TAG_TEXT,
            first as i64,
            TAG_INT,
            1,
        );
    }
    unsafe {
        __faber_clif_v1_map_set(
            crate::test_arena_ptr(),
            text_map,
            TAG_TEXT,
            second as i64,
            TAG_INT,
            99,
        );
    }
    assert_eq!(
        unsafe { __faber_clif_v1_map_len(crate::test_arena_ptr(), text_map) },
        13
    );
    assert_eq!(
        unsafe {
            __faber_clif_v1_map_get(crate::test_arena_ptr(), text_map, TAG_TEXT, first as i64)
        },
        99
    );

    // Deep/pointer-backed keys stay on the equality scan even after the
    // scalar index has been built; distinct but equal list handles match.
    let deep_map = __faber_clif_v1_map_new(crate::test_arena_ptr(), 0);
    for key in 0..8 {
        unsafe {
            __faber_clif_v1_map_set(
                crate::test_arena_ptr(),
                deep_map,
                TAG_INT,
                key,
                TAG_INT,
                key,
            );
        }
    }
    let left = list_new_from(crate::test_arena_ptr(), &[(TAG_INT, 41), (TAG_BOOL, 1)]);
    let right = list_new_from(crate::test_arena_ptr(), &[(TAG_INT, 41), (TAG_BOOL, 1)]);
    unsafe {
        __faber_clif_v1_map_set(
            crate::test_arena_ptr(),
            deep_map,
            TAG_LIST,
            left as i64,
            TAG_INT,
            77,
        );
    }
    assert_eq!(
        unsafe {
            __faber_clif_v1_map_get(crate::test_arena_ptr(), deep_map, TAG_LIST, right as i64)
        },
        77
    );

    // Floats use the fallback so the existing EQ rules stay authoritative.
    let float_map = __faber_clif_v1_map_new(crate::test_arena_ptr(), 0);
    for value in 2..10 {
        unsafe {
            __faber_clif_v1_map_set(
                crate::test_arena_ptr(),
                float_map,
                TAG_FLOAT,
                f64::from(i32::try_from(value).unwrap())
                    .to_bits()
                    .cast_signed(),
                TAG_INT,
                value,
            );
        }
    }
    unsafe {
        __faber_clif_v1_map_set(
            crate::test_arena_ptr(),
            float_map,
            TAG_FLOAT,
            0.0f64.to_bits().cast_signed(),
            TAG_INT,
            5,
        );
    }
    assert_eq!(
        unsafe {
            __faber_clif_v1_map_has(
                crate::test_arena_ptr(),
                float_map,
                TAG_FLOAT,
                (-0.0f64).to_bits().cast_signed(),
            )
        },
        1
    );
    let nan = f64::NAN.to_bits().cast_signed();
    unsafe {
        __faber_clif_v1_map_set(
            crate::test_arena_ptr(),
            float_map,
            TAG_FLOAT,
            nan,
            TAG_INT,
            6,
        );
    }
    assert_eq!(
        unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), float_map, TAG_FLOAT, nan) },
        0
    );

    let list = list_new_from(
        crate::test_arena_ptr(),
        &[(TAG_INT, 7), (TAG_INT, 8), (TAG_INT, 7), (TAG_INT, 9)],
    );
    let set = unsafe { __faber_clif_v1_list_to_set(crate::test_arena_ptr(), list) };
    assert_eq!(
        unsafe { __faber_clif_v1_map_len(crate::test_arena_ptr(), set) },
        3
    );
    assert_eq!(
        unsafe { list_ref(__faber_clif_v1_map_keys(crate::test_arena_ptr(), set)) }.items,
        vec![(TAG_INT, 7), (TAG_INT, 8), (TAG_INT, 9)]
    );
    assert_eq!(
        unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), set, TAG_INT, 8) },
        1
    );
    assert_eq!(
        unsafe { __faber_clif_v1_map_remove(crate::test_arena_ptr(), set, TAG_INT, 8) },
        1
    );
    assert_eq!(
        unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), set, TAG_INT, 8) },
        0
    );
    assert_eq!(
        unsafe { __faber_clif_v1_map_has(crate::test_arena_ptr(), set, TAG_INT, 9) },
        1
    );

    let ordered_other = list_new_from(crate::test_arena_ptr(), &[(TAG_INT, 9), (TAG_INT, 7)]);
    let other_set = unsafe { __faber_clif_v1_list_to_set(crate::test_arena_ptr(), ordered_other) };
    assert_eq!(
        unsafe { __faber_clif_v1_set_subset(crate::test_arena_ptr(), set, other_set, 0) },
        1
    );
    assert_eq!(
        unsafe { __faber_clif_v1_set_subset(crate::test_arena_ptr(), other_set, set, 0) },
        1
    );
}

#[test]
fn set_relation_modes_cover_strict_inclusive_and_empty_sets() {
    let make = |values: &[(i32, i64)]| {
        let list = list_new_from(crate::test_arena_ptr(), values);
        unsafe { __faber_clif_v1_list_to_set(crate::test_arena_ptr(), list) }
    };
    let empty = make(&[]);
    let one = make(&[(TAG_INT, 1)]);
    let equal = make(&[(TAG_INT, 1), (TAG_INT, 1)]);
    let two = make(&[(TAG_INT, 1), (TAG_INT, 2)]);
    let disjoint = make(&[(TAG_INT, 3), (TAG_INT, 4)]);
    let reordered = make(&[(TAG_INT, 2), (TAG_INT, 1)]);
    let overlap = make(&[(TAG_INT, 1), (TAG_INT, 3)]);
    for (left, right, expected) in [
        (empty, empty, [1, 1, 0, 0]),
        (empty, one, [1, 0, 1, 0]),
        (one, empty, [0, 1, 0, 1]),
        (one, equal, [1, 1, 0, 0]),
        (one, two, [1, 0, 1, 0]),
        (two, one, [0, 1, 0, 1]),
        (one, disjoint, [0, 0, 0, 0]),
        (two, reordered, [1, 1, 0, 0]),
        (two, overlap, [0, 0, 0, 0]),
        (two, disjoint, [0, 0, 0, 0]),
        (disjoint, one, [0, 0, 0, 0]),
    ] {
        for (mode, result) in expected.into_iter().enumerate() {
            assert_eq!(
                unsafe {
                    __faber_clif_v1_set_subset(crate::test_arena_ptr(), left, right, mode as i32)
                },
                result,
                "mode {mode}"
            );
        }
    }
}

#[test]
fn set_relation_modes_match_membership_for_all_small_sets_and_indexed_sets() {
    let make = |values: &[i64]| {
        let entries: Vec<_> = values.iter().map(|&value| (TAG_INT, value)).collect();
        let list = list_new_from(crate::test_arena_ptr(), &entries);
        unsafe { __faber_clif_v1_list_to_set(crate::test_arena_ptr(), list) }
    };
    let check = |left: &[i64], right: &[i64]| {
        let a = make(left);
        let b = make(right);
        let subset = left.iter().all(|value| right.contains(value));
        let superset = right.iter().all(|value| left.contains(value));
        let expected = [
            subset,
            superset,
            subset && left.len() < right.len(),
            superset && left.len() > right.len(),
        ];
        for (mode, expected) in expected.into_iter().enumerate() {
            assert_eq!(
                unsafe { __faber_clif_v1_set_subset(crate::test_arena_ptr(), a, b, mode as i32) },
                i8::from(expected),
                "left={left:?} right={right:?} mode={mode}"
            );
        }
    };
    for a in 0..16 {
        for b in 0..16 {
            let left: Vec<_> = (0..4).filter(|i| a & (1 << i) != 0).collect();
            let right: Vec<_> = (0..4).rev().filter(|i| b & (1 << i) != 0).collect();
            check(&left, &right);
        }
    }
    let eight: Vec<_> = (0..8).collect();
    let twelve: Vec<_> = (0..12).collect();
    let shifted: Vec<_> = (4..16).collect();
    check(&eight, &twelve);
    check(&twelve, &eight);
    check(&twelve, &shifted);
}

#[test]
fn text_parse_bool_returns_one_zero_and_minus_one() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let words = default_tokens();
    let yes = text_new(arena_ptr, words.true_.as_bytes());
    let no = text_new(arena_ptr, words.false_.as_bytes());
    let unknown = text_new(arena_ptr, b"neither word");

    assert_eq!(
        unsafe { __faber_clif_v1_text_parse_bool(arena_ptr, yes) },
        1
    );
    assert_eq!(unsafe { __faber_clif_v1_text_parse_bool(arena_ptr, no) }, 0);
    assert_eq!(
        unsafe { __faber_clif_v1_text_parse_bool(arena_ptr, unknown) },
        -1
    );
}

#[test]
fn entry_arguments_are_fresh_lists_of_text_cells() {
    let arena = crate::test_arena_ptr();
    let expected = vec!["a".to_owned(), "b".to_owned()];
    let first = entry_argument_list(arena, &expected);
    let second = entry_argument_list(arena, &expected);
    assert_ne!(first, second);

    let values = unsafe { list_ref(first) };
    let rendered = values
        .items
        .iter()
        .map(|&(tag, bits)| {
            assert_eq!(tag, TAG_TEXT);
            text_str(unsafe { text_bytes(bits as *const u8) }).into_owned()
        })
        .collect::<Vec<_>>();
    assert_eq!(rendered, expected);
}

#[test]
fn arguments_skip_program_name_and_preserve_invalid_utf8() {
    let program = b"program\0";
    let text = b"ordinary\0";
    let invalid = [b'b', b'a', b'd', 0xff, 0];
    let argv = [
        program.as_ptr().cast(),
        text.as_ptr().cast(),
        invalid.as_ptr().cast(),
    ];

    assert_eq!(
        capture_arguments(i32::try_from(argv.len()).unwrap(), argv.as_ptr()),
        vec!["ordinary".to_owned(), "bad�".to_owned()]
    );
}

/// An `f32`-tagged float cell carries the `f64` bits of the `f32`-rounded
/// value: it renders at single precision and compares by its bits like any
/// other float cell.
#[test]
fn f32_tagged_float_cells_render_and_compare_at_single_precision() {
    let rounded = f64::from(0.1f32);
    let bits = rounded.to_bits().cast_signed();
    let list = list_new_from(
        crate::test_arena_ptr(),
        &[
            (TAG_FLOAT32, bits),
            (TAG_FLOAT, 0.1f64.to_bits().cast_signed()),
        ],
    );
    let text = list_text(unsafe { &*list });
    assert_eq!(text, "[0.1, 0.1]");
    assert!(element_equal(TAG_FLOAT32, bits, bits));
    assert_eq!(
        element_order(
            TAG_FLOAT32,
            bits,
            (f64::from(0.2f32)).to_bits().cast_signed()
        ),
        std::cmp::Ordering::Less
    );
}

#[test]
fn root_arena_drops_heap_owning_values_before_releasing_storage() {
    struct DropProbe<'a>(&'a std::cell::Cell<bool>);

    impl Drop for DropProbe<'_> {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    let dropped = std::cell::Cell::new(false);
    {
        let arena = crate::Arena::new();
        let probe = arena.put_drop(DropProbe(&dropped));
        assert!(!dropped.get());
        // The stored value remains at a stable, non-null arena address.
        assert!(!probe.is_null());
    }
    assert!(dropped.get());
}

#[test]
#[ignore = "one-off before/after root-arena churn measure"]
fn arena_churn_measurement() {
    use std::hint::black_box;
    use std::time::Instant;

    const ROUNDS: usize = 20_000;
    const TEXT: &[u8] = b"allocation-heavy text/list churn";

    let before = Instant::now();
    for round in 0..ROUNDS {
        let mut bytes = Vec::with_capacity(8 + TEXT.len());
        bytes.extend_from_slice(&i64::try_from(TEXT.len()).unwrap().to_ne_bytes());
        bytes.extend_from_slice(TEXT);
        let text = Box::leak(bytes.into_boxed_slice());
        let mut list = Vec::new();
        for index in 0..8 {
            list.push((TAG_INT, i64::try_from(round + index).unwrap()));
        }
        black_box(text.as_ptr());
        black_box(Box::into_raw(Box::new(list)));
    }
    let legacy = before.elapsed();

    let arena = crate::Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let before = Instant::now();
    for round in 0..ROUNDS {
        let text = text_new(arena, TEXT);
        let list = __faber_clif_v1_list_new(arena);
        for index in 0..8 {
            unsafe {
                __faber_clif_v1_list_push(
                    arena,
                    list,
                    TAG_INT,
                    i64::try_from(round + index).unwrap(),
                );
            }
        }
        black_box(text);
        black_box(list);
    }
    let arena_time = before.elapsed();
    println!("text/list churn rounds={ROUNDS} legacy_box_vec={legacy:?} root_arena={arena_time:?}");
}

#[test]
fn repeated_small_extends_grow_geometrically_not_one_run_per_extend() {
    const EXTENDS: usize = 5_000;

    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    // SAFETY: the arena outlives every use here and the runtime is
    // single-threaded.
    let allocations = || unsafe { (*arena).allocations() };

    let mut buffer = crate::arena::ArenaBuf::new();
    for value in 0..EXTENDS {
        let element = i64::try_from(value).unwrap();
        buffer.extend_from_slice(arena, std::slice::from_ref(&element));
    }
    assert_eq!(buffer.len(), EXTENDS);
    assert_eq!(buffer.as_slice()[0], 0);
    assert_eq!(
        buffer.as_slice()[EXTENDS / 2],
        i64::try_from(EXTENDS / 2).unwrap()
    );
    assert_eq!(
        buffer.as_slice()[EXTENDS - 1],
        i64::try_from(EXTENDS - 1).unwrap()
    );
    // Exact growth allocates one fresh run per extend and copies every live
    // element again each time (quadratic work, quadratic retained garbage);
    // geometric growth needs only a logarithmic number of runs and leaves
    // headroom under twice the demand.
    let runs = allocations();
    assert!(
        runs <= 24,
        "each single-element extend allocated its own run: {runs} runs for {EXTENDS} extends"
    );
    let capacity = buffer.capacity();
    assert!(
        capacity > EXTENDS,
        "no headroom after {EXTENDS} extends: capacity {capacity}"
    );
    assert!(
        capacity <= 2 * EXTENDS,
        "capacity {capacity} overshoots doubling for {EXTENDS} extends"
    );

    // The resize path grows by the same law.
    let before = allocations();
    let mut buffer = crate::arena::ArenaBuf::new();
    for length in 1..=EXTENDS {
        buffer.resize(arena, length, 7);
    }
    assert_eq!(buffer.len(), EXTENDS);
    assert_eq!(buffer.as_slice()[0], 7);
    assert_eq!(buffer.as_slice()[EXTENDS - 1], 7);
    let runs = allocations() - before;
    assert!(
        runs <= 24,
        "each one-element resize allocated its own run: {runs} runs for {EXTENDS} resizes"
    );
    assert!(buffer.capacity() > EXTENDS);

    // Direct construction stays exact: one run of the asked capacity.
    let before = allocations();
    let exact = crate::arena::ArenaBuf::from_slice(arena, &[1i64, 2, 3]);
    assert_eq!(exact.capacity(), 3);
    assert_eq!(allocations() - before, 1);
}

#[test]
fn chunk_layout_refuses_an_overflowing_header_addition() {
    use crate::arena::{CHUNK_ALIGN, CHUNK_DATA, HEADER, chunk_layout};

    assert!(
        chunk_layout(usize::MAX).is_none(),
        "a capacity that overflows the header addition must refuse the layout"
    );
    let layout = chunk_layout(CHUNK_DATA).expect("an ordinary chunk has a layout");
    assert_eq!(layout.size(), HEADER + CHUNK_DATA);
    assert_eq!(layout.align(), CHUNK_ALIGN);
}

#[test]
fn allocations_span_chunks_and_straddle_chunk_boundaries() {
    use crate::arena::{ArenaPointer, CHUNK_DATA};

    // An allocation larger than one fresh chunk gets a chunk of its own and
    // reads back whole.
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let oversized = vec![0xA5u8; CHUNK_DATA + 1];
    let big = ArenaPointer::put_slice(arena, &oversized);
    // SAFETY: `big` is a live slice of this test's arena.
    let read_back = unsafe { &*big };
    assert_eq!(read_back.len(), CHUNK_DATA + 1);
    assert!(read_back.iter().all(|&byte| byte == 0xA5));
    assert_eq!(
        // SAFETY: see above.
        unsafe { (*arena).chunk_count() },
        1,
        "an oversized allocation lives in a single chunk"
    );

    // A pair straddling the chunk boundary: the first allocation ends on the
    // chunk's last byte, the second must open the next chunk.
    let arena = Arena::new();
    let arena = std::ptr::from_ref(&arena);
    let almost_all = vec![0x11u8; CHUNK_DATA - 1];
    let a = ArenaPointer::put_slice(arena, &almost_all);
    let last = ArenaPointer::put_slice(arena, &[0x22u8]);
    assert_eq!(
        // SAFETY: `arena` is live for the whole test.
        unsafe { (*arena).chunk_count() },
        1,
        "an allocation filling the chunk's last byte stays in the first chunk"
    );
    let first = ArenaPointer::put_slice(arena, &[0x33u8]);
    assert_eq!(
        // SAFETY: `arena` is live for the whole test.
        unsafe { (*arena).chunk_count() },
        2,
        "the byte after a full chunk opens the next chunk"
    );

    // SAFETY: all three slices are live in this test's arena.
    unsafe {
        assert!((*a).iter().all(|&byte| byte == 0x11));
        assert_eq!((*last)[0], 0x22);
        assert_eq!((*first)[0], 0x33);
    }

    // Addresses stay stable as the arena grows past the boundary.
    let addresses = [
        a.cast::<u8>() as usize,
        last.cast::<u8>() as usize,
        first.cast::<u8>() as usize,
    ];
    let trailing = ArenaPointer::put_slice(arena, &[0x44u8; 128]);
    assert_eq!(
        [
            a.cast::<u8>() as usize,
            last.cast::<u8>() as usize,
            first.cast::<u8>() as usize
        ],
        addresses,
        "arena addresses are stable for the program's life"
    );
    // SAFETY: `trailing` is a live slice of this test's arena.
    unsafe {
        assert!((*trailing).iter().all(|&byte| byte == 0x44));
    }
}

#[test]
fn arena_chunks_grow_geometrically_up_to_cap() {
    use crate::arena::{ArenaPointer, CHUNK_DATA};

    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let block = vec![0x5Au8; CHUNK_DATA / 2];
    // 20 blocks = 10 * CHUNK_DATA (640 KiB). Fixed 64 KiB chunks would need 10
    // chunks; geometric growth (64 + 128 + 256 + 512 = 960 KiB) fits in 4.
    for _ in 0..20 {
        let _ = ArenaPointer::put_slice(arena_ptr, &block);
    }
    assert!(
        arena.chunk_count() <= 5,
        "geometric chunk growth should use far fewer chunks than fixed CHUNK_DATA slabs (got {})",
        arena.chunk_count()
    );
}

// The collect-based clamp-and-index the text helpers shipped with; kept here as
// the behavioral oracle for the scalar-window helpers below.
fn reference_text_slice(bytes: &[u8], start: i64, end: i64) -> String {
    let text = String::from_utf8_lossy(bytes);
    let chars: Vec<char> = text.chars().collect();
    let (start, end) = clamp_range(start, end, chars.len());
    chars[start..end].iter().collect()
}

#[test]
fn text_slice_matches_reference_across_ascii_and_multibyte_windows() {
    let samples: [(&str, &str); 2] = [
        ("ascii hello", "ascii"),
        (
            "aé漢字bëfghij¥k",
            "multibyte with two-byte and three-byte scalars",
        ),
    ];
    let bounds = [
        (0_i64, 3_i64),
        (2, 5),
        (5, 2),
        (0, 0),
        (-3, 4),
        (3, -3),
        (0, i64::MAX),
        (-i64::MAX, 2),
        (4, 4),
        (7, 100),
        (100, 200),
        (-100, -1),
    ];
    for (text, label) in samples {
        let bytes = text.as_bytes();
        for (start, end) in bounds {
            assert_eq!(
                slice_text_characters(bytes, start, end),
                reference_text_slice(bytes, start, end),
                "{label}: window {start}..{end}"
            );
        }
    }
}

#[test]
fn text_slice_on_ascii_bytes_is_the_byte_window() {
    let text = "checkpoint_state,cell,density_bits";
    let sliced = slice_text_characters(text.as_bytes(), 17, 21);
    assert_eq!(sliced, "cell");
    // A one-scalar window near the end must not depend on the text length.
    let sliced = slice_text_characters(text.as_bytes(), 33, 34);
    assert_eq!(sliced, "s");
}

#[allow(clippy::cast_possible_wrap)] // character-list cells carry text pointers in i64 slots
#[test]
fn text_chars_reuses_immutable_snapshot_for_the_same_handle() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let text = arena.put_text("Aé漢".as_bytes());
    let allocations_before = arena.allocations();

    let first = unsafe { __faber_clif_v1_text_chars(arena_ptr, text) };
    let allocations_after_first = arena.allocations();
    let cells = unsafe { list_ref(first) }.items.as_slice();
    assert_eq!(
        cells.iter().map(|&(tag, _)| tag).collect::<Vec<_>>(),
        [TAG_TEXT; 3]
    );
    for ((_, bits), expected) in cells.iter().zip(["A", "é", "漢"]) {
        assert_eq!(
            unsafe { text_bytes(*bits as *const u8) },
            expected.as_bytes()
        );
    }

    let second = unsafe { __faber_clif_v1_text_chars(arena_ptr, text) };
    assert_eq!(first, second);
    assert_eq!(arena.allocations(), allocations_after_first);
    assert!(allocations_after_first > allocations_before);

    let equal_text = arena.put_text("Aé漢".as_bytes());
    let equal_list = unsafe { __faber_clif_v1_text_chars(arena_ptr, equal_text) };
    assert_ne!(first, equal_list);
    let equal_cells = unsafe { list_ref(equal_list) }.items.as_slice();
    assert_eq!(
        equal_cells.iter().map(|&(tag, _)| tag).collect::<Vec<_>>(),
        [TAG_TEXT; 3]
    );
    for ((_, bits), expected) in equal_cells.iter().zip(["A", "é", "漢"]) {
        assert_eq!(
            unsafe { text_bytes(*bits as *const u8) },
            expected.as_bytes()
        );
    }
}

#[test]
fn text_slice_on_multibyte_text_splits_only_at_scalar_boundaries() {
    let text = "aé漢字b";
    let sliced = slice_text_characters(text.as_bytes(), 2, 4);
    assert_eq!(sliced, "漢字");
    let sliced = slice_text_characters(text.as_bytes(), 0, 1);
    assert_eq!(sliced, "a");
    let sliced = slice_text_characters(text.as_bytes(), 1, 2);
    assert_eq!(sliced, "é");
}

#[test]
fn text_ascii_keeps_ascii_and_refuses_a_non_ascii_scalar() {
    let arena = crate::test_arena_ptr();
    let ascii = text_new(arena, b"checkpoint,cell");
    let multibyte = text_new(arena, "caf\u{e9}".as_bytes());
    unsafe {
        let narrowed = __faber_clif_v1_text_ascii(arena, ascii);
        assert_eq!(narrowed, ascii);
        assert!(__faber_clif_v1_text_ascii(arena, multibyte).is_null());
        assert!(!__faber_clif_v1_text_ascii(arena, text_new(arena, b"")).is_null());
    }
}

#[test]
fn text_len_counts_scalars_and_ascii_bytes_identically() {
    let arena = crate::test_arena_ptr();
    let ascii = text_new(arena, b"checkpoint,cell,density");
    let multi = text_new(arena, "aé漢字b".as_bytes());
    unsafe {
        assert_eq!(__faber_clif_v1_text_len(arena, ascii), 23);
        assert_eq!(__faber_clif_v1_text_len(arena, multi), 5);
        assert_eq!(__faber_clif_v1_text_len(arena, text_new(arena, b"")), 0);
    }
}

#[test]
fn text_index_reads_ascii_bytes_and_multibyte_scalars() {
    let arena = crate::test_arena_ptr();
    let ascii = text_new(arena, b"state,cell");
    let multi = text_new(arena, "aé漢字b".as_bytes());
    unsafe {
        let at = __faber_clif_v1_text_index(arena, ascii, 6);
        assert_eq!(text_str(text_bytes(at)), "c");
        let at = __faber_clif_v1_text_index(arena, multi, 2);
        assert_eq!(text_str(text_bytes(at)), "漢");
        assert!(
            __faber_clif_v1_text_index_opt(arena, ascii, 3)
                .as_ref()
                .expect("in-range optional index")
                .bits
                != 0
        );
        assert!(__faber_clif_v1_text_index_opt(arena, ascii, 99).is_null());
    }
}

#[test]
fn text_find_returns_character_indices_and_observes_boundaries() {
    let arena = crate::test_arena_ptr();
    let text = text_new(arena, "aé漢é".as_bytes());
    let find = |needle: &str, offset| unsafe {
        __faber_clif_v1_text_find(arena, text, text_new(arena, needle.as_bytes()), offset)
            .as_ref()
            .map(|present| (present.tag, present.bits))
    };
    assert_eq!(find("é", 0), Some((TAG_INT, 1)));
    assert_eq!(find("é", 2), Some((TAG_INT, 3)));
    assert_eq!(find("漢é", 1), Some((TAG_INT, 2)));
    assert_eq!(find("x", 0), None);
    assert_eq!(find("", -1), None);
    assert_eq!(find("é", -1), None);
    assert_eq!(find("", 4), Some((TAG_INT, 4)));
    assert_eq!(find("é", 4), None);
    assert_eq!(find("", 5), None);
    assert_eq!(find("", i64::MAX), None);
    let combining = text_new(arena, "e\u{301}e\u{301}".as_bytes());
    let needle = text_new(arena, "e\u{301}".as_bytes());
    let found = unsafe { __faber_clif_v1_text_find(arena, combining, needle, 1).as_ref() };
    assert_eq!(
        found.map(|value| (value.tag, value.bits)),
        Some((TAG_INT, 2))
    );
    let overlapping = text_new(arena, "🦊🦊🦊".as_bytes());
    let pair = text_new(arena, "🦊🦊".as_bytes());
    let found = unsafe { __faber_clif_v1_text_find(arena, overlapping, pair, 1).as_ref() };
    assert_eq!(
        found.map(|value| (value.tag, value.bits)),
        Some((TAG_INT, 1))
    );
    assert!(unsafe { __faber_clif_v1_text_find(arena, overlapping, pair, 2) }.is_null());
    assert_eq!(find("", 0), Some((TAG_INT, 0)));
    let empty = text_new(arena, b"");
    let found = unsafe { __faber_clif_v1_text_find(arena, empty, empty, 0).as_ref() };
    assert_eq!(
        found.map(|value| (value.tag, value.bits)),
        Some((TAG_INT, 0))
    );
}

#[test]
fn text_find_is_callable_through_jit_symbol_table() {
    let arena = crate::test_arena_ptr();
    let address = crate::runtime_symbols()
        .into_iter()
        .find(|(name, _)| *name == "__faber_clif_v1_text_find")
        .expect("JIT text find symbol")
        .1;
    let find: unsafe extern "C" fn(*const Arena, *const u8, *const u8, i64) -> *const Present =
        unsafe { std::mem::transmute(address) };
    let text = text_new(arena, "éaé".as_bytes());
    let needle = text_new(arena, "é".as_bytes());
    let result = unsafe { find(arena, text, needle, 1).as_ref() };
    assert_eq!(
        result.map(|value| (value.tag, value.bits)),
        Some((TAG_INT, 2))
    );
    assert!(unsafe { find(arena, text, needle, 3) }.is_null());
}

#[test]
fn unsigned_tensor_cells_keep_decimal_display_order_and_sum() {
    let arena = crate::test_arena_ptr();
    let high = (1_u64 << 63).cast_signed();
    let list = list_new_from(arena, &[(TAG_U64, high), (TAG_U64, 7)]);
    assert_eq!(
        list_text(unsafe { list_ref(list) }),
        "[9223372036854775808, 7]"
    );
    let sorted = unsafe { __faber_clif_v1_list_sorted(arena, list) };
    assert_eq!(
        list_text(unsafe { list_ref(sorted) }),
        "[7, 9223372036854775808]"
    );
    assert_eq!(unsafe { __faber_clif_v1_list_get(arena, list, 0) }, high);
    assert_eq!(
        unsafe { __faber_clif_v1_list_sum_i64(arena, list) }.cast_unsigned(),
        (1_u64 << 63) + 7
    );
    let tensor = unsafe {
        tensor::__faber_clif_v1_tensor_from_flat(
            arena,
            list,
            list_new_from(arena, &[(TAG_INT, 2)]),
            6,
            0,
            0,
            0,
        )
    };
    let flat = unsafe { tensor::__faber_clif_v1_tensor_flatten(arena, tensor, TAG_U64) };
    assert_eq!(
        list_text(unsafe { list_ref(flat) }),
        "[9223372036854775808, 7]"
    );
}

#[test]
fn checked_integer_tensor_narrowing_reports_out_of_range_without_trapping() {
    let arena = crate::test_arena_ptr();
    let from_integers = |cells: &[(i32, i64)]| unsafe {
        tensor::__faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, cells),
            list_new_from(arena, &[(TAG_INT, 2)]),
            3,
            0,
            0,
            0,
        )
    };

    let wide = from_integers(&[(TAG_INT, 200), (TAG_INT, 7)]);
    assert_eq!(
        unsafe { tensor::__faber_clif_v1_tensor_narrow_checked(arena, wide, 10) },
        0,
        "a cell outside i8 returns the zero handle instead of trapping"
    );
    let message = unsafe { tensor::__faber_clif_v1_tensor_narrow_failure(arena) };
    assert_eq!(
        text_str(unsafe { text_bytes(message as *const u8) }).as_ref(),
        radix_runtime_contract::trap::text::conversion_out_of_range("numerus", "numerus").as_str()
    );

    let fitting = from_integers(&[(TAG_INT, 12), (TAG_INT, -5)]);
    let narrowed = unsafe { tensor::__faber_clif_v1_tensor_narrow_checked(arena, fitting, 10) };
    assert_ne!(narrowed, 0, "a fitting tensor returns its fresh handle");
    let flat = unsafe { tensor::__faber_clif_v1_tensor_flatten(arena, narrowed, TAG_INT) };
    assert_eq!(list_text(unsafe { list_ref(flat) }), "[12, -5]");
}

#[test]
fn maps_compare_without_order_but_ledgers_keep_insertion_order() {
    let arena = crate::test_arena_ptr();
    let first = __faber_clif_v1_map_new(arena, 0);
    let second = __faber_clif_v1_map_new(arena, 0);
    let ledger_first = __faber_clif_v1_map_new(arena, 0);
    let ledger_second = __faber_clif_v1_map_new(arena, 0);
    unsafe {
        for map in [first, ledger_first] {
            __faber_clif_v1_map_set(arena, map, TAG_INT, 1, TAG_INT, 10);
            __faber_clif_v1_map_set(arena, map, TAG_INT, 2, TAG_INT, 20);
        }
        for map in [second, ledger_second] {
            __faber_clif_v1_map_set(arena, map, TAG_INT, 2, TAG_INT, 20);
            __faber_clif_v1_map_set(arena, map, TAG_INT, 1, TAG_INT, 10);
        }
    }
    assert_eq!(unsafe { __faber_clif_v1_map_eq(arena, first, second) }, 1);
    assert_eq!(
        unsafe { __faber_clif_v1_ledger_eq(arena, ledger_first, ledger_second) },
        0
    );
    assert!(!element_equal(
        TAG_LEDGER,
        ledger_first as i64,
        ledger_second as i64
    ));
}

#[test]
fn text_debug_uses_quoted_collection_display() {
    let arena = crate::test_arena_ptr();
    let text = text_new(arena, b"a \"b\"");
    let rendered = unsafe { __faber_clif_v1_text_debug(arena, text) };
    assert_eq!(text_str(unsafe { text_bytes(rendered) }), "\"a \\\"b\\\"\"");
}

#[test]
fn native_frame_depth_is_arena_local_and_balanced() {
    let arena = Arena::new();
    let independent = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    for expected in 1..=10_000 {
        // SAFETY: the local arena is live and every entered frame leaves below.
        unsafe { __faber_clif_v1_call_enter(arena_ptr) };
        assert_eq!(arena.call_depth.get(), expected);
        assert_eq!(independent.call_depth.get(), 0);
    }
    for expected in (0..10_000).rev() {
        // SAFETY: a matching call-enter was made above.
        unsafe { __faber_clif_v1_call_leave(arena_ptr) };
        assert_eq!(arena.call_depth.get(), expected);
    }
    // SAFETY: demonstrate that returning from a deep call restores the full budget.
    unsafe {
        __faber_clif_v1_call_enter(arena_ptr);
        __faber_clif_v1_call_leave(arena_ptr);
    }
    assert_eq!(arena.call_depth.get(), 0);
}

#[test]
fn unsigned_text_parsing_preserves_the_full_bit_pattern() {
    let arena = crate::test_arena_ptr();
    for (text, radix, expected) in [
        ("0", 10, 0),
        ("9223372036854775808", 10, 1_u64 << 63),
        ("18446744073709551615", 10, u64::MAX),
        ("ffffffffffffffff", 16, u64::MAX),
        ("+255", 10, 255),
    ] {
        let text = text_new(arena, text.as_bytes());
        let value = unsafe { __faber_clif_v1_parse_u64(arena, text, radix) };
        assert_eq!(value.cast_unsigned(), expected);
    }
}

#[test]
fn dynamic_list_conversion_narrows_float_cells_and_rejects_wrong_kinds() {
    let arena = crate::test_arena_ptr();
    let value = 1.0 + 2.0_f64.powi(-25);
    let list = list_new_from(arena, &[(TAG_FLOAT, value.to_bits().cast_signed())]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, list as i64) };
    let converted =
        unsafe { __faber_clif_v1_dyn_list_convert(arena, boxed, TAG_FLOAT32, std::ptr::null()) };
    assert!(!converted.is_null());
    assert_eq!(
        unsafe { list_ref(converted) }.items.as_slice(),
        &[(TAG_FLOAT32, 1.0_f64.to_bits().cast_signed())]
    );
    assert_eq!(
        unsafe { list_ref(list) }.items[0].1,
        value.to_bits().cast_signed()
    );
    assert!(
        unsafe { __faber_clif_v1_dyn_list_convert(arena, boxed, TAG_INT, std::ptr::null()) }
            .is_null()
    );
    assert!(
        unsafe {
            __faber_clif_v1_dyn_list_convert(arena, std::ptr::null(), TAG_INT, std::ptr::null())
        }
        .is_null()
    );
}

#[test]
fn dynamic_map_conversion_checks_keys_and_values_without_mutating_the_source() {
    let arena = crate::test_arena_ptr();
    let key = text_new(arena, b"value") as i64;
    let source = __faber_clif_v1_map_new(arena, 0);
    let boxed_value = __faber_clif_v1_opt_some(arena, TAG_INT, 7);
    unsafe { __faber_clif_v1_map_set(arena, source, TAG_TEXT, key, TAG_OPT, boxed_value as i64) };
    let converted = unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_TEXT, TAG_FLOAT) };
    assert!(!converted.is_null());
    assert_eq!(
        unsafe { &*converted }.entries.as_slice(),
        &[(TAG_TEXT, key, TAG_FLOAT, 7.0_f64.to_bits().cast_signed())]
    );
    assert_eq!(unsafe { &*source }.entries[0].2, TAG_OPT);
    let dynamic = unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_TEXT, TAG_OPT) };
    assert!(!dynamic.is_null());
    assert_eq!(
        unsafe { &*dynamic }.entries.as_slice(),
        &[(TAG_TEXT, key, TAG_INT, 7)]
    );
    let absent_key = text_new(arena, b"absent") as i64;
    unsafe { __faber_clif_v1_map_set(arena, source, TAG_TEXT, absent_key, TAG_OPT, 0) };
    let dynamic = unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_TEXT, TAG_OPT) };
    assert!(!dynamic.is_null());
    assert_eq!(
        unsafe { &*dynamic }.entries.as_slice(),
        &[
            (TAG_TEXT, key, TAG_INT, 7),
            (TAG_TEXT, absent_key, TAG_OPT, 0)
        ]
    );
    assert!(unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_TEXT, TAG_INT) }.is_null());
    assert!(
        unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_INT, TAG_FLOAT) }.is_null()
    );
    assert!(
        unsafe { __faber_clif_v1_dyn_map_convert(arena, source, TAG_TEXT, TAG_BOOL) }.is_null()
    );
    assert!(
        unsafe { __faber_clif_v1_dyn_map_convert(arena, std::ptr::null(), TAG_TEXT, TAG_INT) }
            .is_null()
    );
}

#[test]
fn json_record_collections_preserve_names_and_reject_missing_or_mistyped_fields() {
    let arena = crate::test_arena_ptr();
    let name = text_new(arena, b"Leaf");
    let schema = text_new(arena, b"d0000000500000005ratioratio");
    let ratio = text_new(arena, b"ratio") as i64;
    let source = __faber_clif_v1_map_new(arena, 0);
    unsafe { __faber_clif_v1_map_set(arena, source, TAG_TEXT, ratio, TAG_INT, 2) };
    let rows = list_new_from(arena, &[(TAG_MAP, source as i64)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, rows as i64) };
    let converted = unsafe { __faber_clif_v1_dyn_json_record_list(arena, boxed, name, schema) };
    assert!(!converted.is_null());
    let (tag, bits) = unsafe { list_ref(converted) }.items[0];
    assert_eq!(tag, TAG_STRUCT);
    let record = unsafe { &*(bits as *const Record) };
    assert_eq!(unsafe { text_bytes(record.name) }, b"Leaf");
    assert_eq!(record.fields[0].tag, TAG_FLOAT);
    assert_eq!(record.fields[0].bits, 2.0_f64.to_bits().cast_signed());

    let key = text_new(arena, b"k") as i64;
    let index = __faber_clif_v1_map_new(arena, 0);
    unsafe { __faber_clif_v1_map_set(arena, index, TAG_TEXT, key, TAG_MAP, source as i64) };
    let index = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, index as i64) };
    let converted = unsafe { __faber_clif_v1_dyn_json_record_map(arena, index, name, schema) };
    assert!(!converted.is_null());
    assert_eq!(unsafe { &*converted }.entries[0].0, TAG_TEXT);
    assert_eq!(unsafe { &*converted }.entries[0].1, key);
    assert_eq!(unsafe { &*converted }.entries[0].2, TAG_STRUCT);

    let missing = text_new(arena, b"d0000000700000007missingmissing");
    assert!(unsafe { __faber_clif_v1_dyn_json_record_list(arena, boxed, name, missing) }.is_null());
    assert!(unsafe { __faber_clif_v1_dyn_json_record_map(arena, index, name, missing) }.is_null());
    unsafe { __faber_clif_v1_map_set(arena, source, TAG_TEXT, ratio, TAG_BOOL, 1) };
    let rows = list_new_from(arena, &[(TAG_MAP, source as i64)]);
    let boxed = unsafe { __faber_clif_v1_dyn_box(arena, TAG_LIST, rows as i64) };
    let index = __faber_clif_v1_map_new(arena, 0);
    unsafe { __faber_clif_v1_map_set(arena, index, TAG_TEXT, key, TAG_MAP, source as i64) };
    let index = unsafe { __faber_clif_v1_dyn_box(arena, TAG_MAP, index as i64) };
    assert!(unsafe { __faber_clif_v1_dyn_json_record_list(arena, boxed, name, schema) }.is_null());
    assert!(unsafe { __faber_clif_v1_dyn_json_record_map(arena, index, name, schema) }.is_null());
}

#[test]
fn keyed_integer_sort_caches_keys_and_preserves_ties() {
    let arena = crate::test_arena_ptr();
    let items: Vec<_> = (0_i64..128).map(|index| (TAG_INT, index)).collect();
    let keys: Vec<_> = (0_i64..128).map(|index| (TAG_INT, index % 5)).collect();
    let items = list_new_from(arena, &items);
    let keys = list_new_from(arena, &keys);

    let sorted = unsafe { __faber_clif_v1_list_sorted_by_keys(arena, items, keys) };
    let mut expected: Vec<_> = (0_i64..128).collect();
    expected.sort_by_key(|&index| index % 5);
    let expected: Vec<_> = expected.into_iter().map(|index| (TAG_INT, index)).collect();
    assert_eq!(unsafe { list_ref(sorted) }.items.as_slice(), expected);
}

#[test]
fn keyed_nested_tuple_sort_is_lexicographic_and_stable() {
    let arena = crate::test_arena_ptr();
    let key = |first: i64, second: f64| {
        let nested = list_new_from(arena, &[(TAG_FLOAT, second.to_bits().cast_signed())]);
        let tuple = list_new_from(arena, &[(TAG_INT, first), (TAG_TUPLE, nested as i64)]);
        (TAG_TUPLE, tuple as i64)
    };
    let items = list_new_from(
        arena,
        &[(TAG_INT, 0), (TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)],
    );
    let keys = list_new_from(
        arena,
        &[key(2, 0.0), key(1, 0.0), key(1, -0.0), key(1, 0.0)],
    );
    let sorted = unsafe { __faber_clif_v1_list_sorted_by_keys(arena, items, keys) };
    assert_eq!(
        unsafe { list_ref(sorted) }.items.as_slice(),
        &[(TAG_INT, 2), (TAG_INT, 1), (TAG_INT, 3), (TAG_INT, 0)]
    );

    // MIR descending sort reverses both the input and the stable ascending result.
    let reversed_items = unsafe { __faber_clif_v1_list_reversed(arena, items) };
    let reversed_keys = unsafe { __faber_clif_v1_list_reversed(arena, keys) };
    let sorted =
        unsafe { __faber_clif_v1_list_sorted_by_keys(arena, reversed_items, reversed_keys) };
    let descending = unsafe { __faber_clif_v1_list_reversed(arena, sorted) };
    assert_eq!(
        unsafe { list_ref(descending) }.items.as_slice(),
        &[(TAG_INT, 0), (TAG_INT, 1), (TAG_INT, 3), (TAG_INT, 2)]
    );
}

#[test]
fn keyed_text_sort_keeps_the_generic_ordering_path_stable() {
    let arena = crate::test_arena_ptr();
    let items = list_new_from(arena, &[(TAG_INT, 11), (TAG_INT, 22), (TAG_INT, 33)]);
    let keys = list_new_from(
        arena,
        &[
            (TAG_TEXT, text_new(arena, b"b") as i64),
            (TAG_TEXT, text_new(arena, b"a") as i64),
            (TAG_TEXT, text_new(arena, b"a") as i64),
        ],
    );

    let sorted = unsafe { __faber_clif_v1_list_sorted_by_keys(arena, items, keys) };
    assert_eq!(
        unsafe { list_ref(sorted) }.items.as_slice(),
        &[(TAG_INT, 22), (TAG_INT, 33), (TAG_INT, 11)]
    );
}

#[test]
fn record_trap_line_uses_family_codes_and_detail_free_windows() {
    let arena = crate::test_arena_ptr();
    let text = |value: &str| text_new(arena, value.as_bytes());
    let record = |name: &str| unsafe { __faber_clif_v1_record_new(arena, text(name), 1) };
    for (name, expected) in [
        (
            "IndexFault.ListIndexOutOfBounds",
            "error[ERR019]: array index out of bounds",
        ),
        (
            "IndexFault.TextWindowOutOfBounds",
            "error[ERR022]: text window out of bounds",
        ),
        ("MapFault.MissingKey", "error[ERR025]: map missing key"),
        (
            "ArithmeticaFault.ShiftCountTooLarge",
            "error[ERR036]: integer overflow",
        ),
        (
            "ArithmeticaFault.Overflow",
            "error[ERR033]: integer overflow",
        ),
    ] {
        let handle = record(name);
        assert_eq!(record_trap_line(unsafe { &*handle }), expected, "{name}");
    }

    let handle = record("ConversioFault.Failed");
    let (from, to) = (text("from"), text("to"));
    unsafe {
        __faber_clif_v1_record_set(arena, handle, 0, from, TAG_TEXT, text("textus") as i64);
        __faber_clif_v1_record_set(arena, handle, 1, to, TAG_TEXT, text("numerus") as i64);
    }
    assert_eq!(
        record_trap_line(unsafe { &*handle }),
        "error[ERR016]: text to integer conversion failed"
    );

    let out_of_range = record("ConversioFault.OutOfRange");
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            out_of_range,
            0,
            from,
            TAG_TEXT,
            text("textus") as i64,
        );
        __faber_clif_v1_record_set(arena, out_of_range, 1, to, TAG_TEXT, text("numerus") as i64);
    }
    assert_eq!(
        record_trap_line(unsafe { &*out_of_range }),
        "error[ERR017]: text to integer conversion out of range"
    );

    let io = record("IoFault.NotFound");
    assert_eq!(
        record_trap_line(unsafe { &*io }),
        "error: ERR001 IoFault.NotFound"
    );
}

/// The code-prefixed display of caught conversion, window and arithmetic faults,
/// and null for records that are not registered built-in fault variants.
#[test]
fn fault_record_text_renders_coded_display_or_null() {
    let arena = crate::test_arena_ptr();
    let text = |value: &str| text_new(arena, value.as_bytes());
    let record = |name: &str| unsafe { __faber_clif_v1_record_new(arena, text(name), 1) };

    let failed = record("ConversioFault.Failed");
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            failed,
            0,
            text("from"),
            TAG_TEXT,
            text("textus") as i64,
        );
        __faber_clif_v1_record_set(
            arena,
            failed,
            1,
            text("to"),
            TAG_TEXT,
            text("numerus") as i64,
        );
    }
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_text(arena, failed)) },
        "[ERR016] text to integer conversion failed"
    );

    let range = record("ConversioFault.OutOfRange");
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            range,
            0,
            text("from"),
            TAG_TEXT,
            text("fractus") as i64,
        );
        __faber_clif_v1_record_set(
            arena,
            range,
            1,
            text("to"),
            TAG_TEXT,
            text("numerus") as i64,
        );
    }
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_text(arena, range)) },
        "[ERR017] float to integer conversion out of range"
    );

    let window = record("IndexFault.TextWindowOutOfBounds");
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_text(arena, window)) },
        "[ERR022] text window out of bounds"
    );

    let arithmetic = record("ArithmeticaFault.Overflow");
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_text(arena, arithmetic)) },
        "[ERR033] integer overflow"
    );

    let io = record("IoFault.NotFound");
    assert!(unsafe { __faber_clif_v1_fault_record_text(arena, io) }.is_null());
    let plain = unsafe { __faber_clif_v1_record_new(arena, text("ConversioFault.Failed"), 0) };
    assert!(unsafe { __faber_clif_v1_fault_record_text(arena, plain) }.is_null());
    let unknown = record("ConversioFault.Unknown");
    assert!(unsafe { __faber_clif_v1_fault_record_text(arena, unknown) }.is_null());
}

#[test]
fn fault_record_message_renders_bare_sentence_or_null() {
    let arena = crate::test_arena_ptr();
    let text = |value: &str| text_new(arena, value.as_bytes());
    let record = |name: &str| unsafe { __faber_clif_v1_record_new(arena, text(name), 1) };
    let failed = record("ConversioFault.Failed");
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            failed,
            0,
            text("from"),
            TAG_TEXT,
            text("textus") as i64,
        );
        __faber_clif_v1_record_set(
            arena,
            failed,
            1,
            text("to"),
            TAG_TEXT,
            text("numerus") as i64,
        );
    }
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_message(arena, failed)) },
        "text to integer conversion failed"
    );
    let window = record("IndexFault.TextWindowOutOfBounds");
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_message(arena, window)) },
        "text window out of bounds"
    );
    let index = record("IndexFault.NegativeIndex");
    assert_eq!(
        unsafe { text_string(__faber_clif_v1_fault_record_message(arena, index)) },
        "expected non-negative integer index"
    );
    let unknown = record("IoFault.NotFound");
    assert!(unsafe { __faber_clif_v1_fault_record_message(arena, unknown) }.is_null());
    let unknown_variant = record("IndexFault.Unknown");
    assert!(unsafe { __faber_clif_v1_fault_record_message(arena, unknown_variant) }.is_null());
    let plain = unsafe { __faber_clif_v1_record_new(arena, text("IndexFault.NegativeIndex"), 0) };
    assert!(unsafe { __faber_clif_v1_fault_record_message(arena, plain) }.is_null());
}

#[test]
fn union_text_displays_faults_and_preserves_other_members() {
    let arena = crate::test_arena_ptr();
    let text = |value: &str| text_new(arena, value.as_bytes());
    let fault = unsafe { __faber_clif_v1_record_new(arena, text("ConversioFault.Failed"), 1) };
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            fault,
            0,
            text("from"),
            TAG_TEXT,
            text("textus") as i64,
        );
        __faber_clif_v1_record_set(
            arena,
            fault,
            1,
            text("to"),
            TAG_TEXT,
            text("numerus") as i64,
        );
    }
    let display = |tag, bits| unsafe {
        text_string(__faber_clif_v1_text_from_union(
            arena,
            __faber_clif_v1_opt_some(arena, tag, bits),
            0,
        ))
    };
    assert_eq!(
        display(TAG_STRUCT, fault as i64),
        "[ERR016] text to integer conversion failed"
    );
    let range = unsafe { __faber_clif_v1_record_new(arena, text("ConversioFault.OutOfRange"), 1) };
    unsafe {
        __faber_clif_v1_record_set(
            arena,
            range,
            0,
            text("from"),
            TAG_TEXT,
            text("fractus") as i64,
        );
        __faber_clif_v1_record_set(
            arena,
            range,
            1,
            text("to"),
            TAG_TEXT,
            text("numerus") as i64,
        );
    }
    assert_eq!(
        display(TAG_STRUCT, range as i64),
        "[ERR017] float to integer conversion out of range"
    );
    assert_eq!(display(TAG_TEXT, text("plain") as i64), "plain");
    assert_eq!(display(TAG_INT, 42), "42");
    let ordinary = unsafe { __faber_clif_v1_record_new(arena, text("Example.One"), 1) };
    assert_eq!(display(TAG_STRUCT, ordinary as i64), "Example.One");
}

#[test]
fn conversion_fault_text_uses_variant_and_site_names() {
    let arena = crate::test_arena_ptr();
    let from = text_new(arena, b"textus");
    let to = text_new(arena, b"numerus");
    for (variant, expected) in [
        ("Failed", "[ERR016] text to integer conversion failed"),
        (
            "OutOfRange",
            "[ERR017] text to integer conversion out of range",
        ),
    ] {
        let variant = text_new(arena, variant.as_bytes());
        let result = unsafe { __faber_clif_v1_conversion_fault_text(arena, variant, from, to) };
        assert!(!result.is_null());
        assert_eq!(unsafe { text_string(result) }, expected);
    }
    let unknown = text_new(arena, b"Other");
    assert!(unsafe { __faber_clif_v1_conversion_fault_text(arena, unknown, from, to) }.is_null());
    let number = text_new(arena, b"numerus");
    let range = text_new(arena, b"OutOfRange");
    let result = unsafe { __faber_clif_v1_conversion_fault_text(arena, range, number, number) };
    assert_eq!(
        unsafe { text_string(result) },
        "[ERR017] integer conversion out of range"
    );
}

#[test]
fn char_classification_runtime_unicode_and_invalid_text() {
    let arena = test_arena_ptr();
    let predicates: [unsafe extern "C" fn(*const Arena, *const u8) -> i8; 7] = [
        __faber_clif_v1_char_is_digit,
        __faber_clif_v1_char_is_letter,
        __faber_clif_v1_char_is_space,
        __faber_clif_v1_char_is_upper,
        __faber_clif_v1_char_is_lower,
        __faber_clif_v1_char_is_control,
        __faber_clif_v1_char_is_ascii,
    ];
    for (text, expected) in [
        ("3", [1, 0, 0, 0, 0, 0, 1]),
        ("٣", [1, 0, 0, 0, 0, 0, 0]),
        ("²", [0, 0, 0, 0, 0, 0, 0]),
        ("Ⅷ", [0, 1, 0, 1, 0, 0, 0]),
        ("ª", [0, 1, 0, 0, 1, 0, 0]),
        ("\u{a0}", [0, 0, 1, 0, 0, 0, 0]),
        ("\u{7f}", [0, 0, 0, 0, 0, 1, 1]),
        ("\u{200d}", [0, 0, 0, 0, 0, 0, 0]),
        ("ab", [0, 0, 0, 0, 0, 0, 0]),
        ("", [0, 0, 0, 0, 0, 0, 0]),
    ] {
        let handle = text_new(arena, text.as_bytes());
        for (predicate, expected) in predicates.iter().zip(expected) {
            assert_eq!(unsafe { predicate(arena, handle) }, expected, "{text:?}");
        }
    }
    let ascii_digit = char_text(arena, '3');
    let unicode_digit = char_text(arena, '٣');
    assert_eq!(unsafe { __faber_clif_v1_char_digit(arena, ascii_digit) }, 3);
    assert_eq!(
        unsafe { __faber_clif_v1_char_digit(arena, unicode_digit) },
        -1
    );
}

#[test]
fn byte_list_appended_materializes_without_changing_backing() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(arena, &[(TAG_BITS, 0), (TAG_BITS, 255)]);
    let text = text_new(arena, &[0, 255]);
    let empty_list = list_new_from(arena, &[]);
    let empty_text = text_new(arena, &[]);
    for (kind, handle, expected) in [
        (
            ByteListCarrier::LIST,
            list.cast_const().cast(),
            &[(TAG_BITS, 0), (TAG_BITS, 255), (TAG_BITS, 1)][..],
        ),
        (
            ByteListCarrier::TEXT,
            text,
            &[(TAG_BITS, 0), (TAG_BITS, 255), (TAG_BITS, 1)][..],
        ),
        (
            ByteListCarrier::LIST,
            empty_list.cast_const().cast(),
            &[(TAG_BITS, 1)][..],
        ),
        (ByteListCarrier::TEXT, empty_text, &[(TAG_BITS, 1)][..]),
    ] {
        let result = unsafe { __faber_clif_v1_byte_list_appended(arena, kind, handle, 1) };
        assert_eq!(unsafe { list_ref(result) }.items.as_slice(), expected);
    }
    assert_eq!(
        unsafe { list_ref(list) }.items.as_slice(),
        &[(TAG_BITS, 0), (TAG_BITS, 255)]
    );
    assert_eq!(unsafe { text_bytes(text) }, &[0, 255]);
}

#[test]
fn float_print_formats_tanh_and_neg_cells_at_declared_width() {
    for (value, expected) in [
        (0.761_594_2_f32, "0.7615942"),
        (-0.964_027_6_f32, "-0.9640276"),
        (-1.0_f32, "-1.0"),
        (2.0_f32, "2.0"),
        (0.419_974_33_f32, "0.41997433"),
        (0.070_650_816_f32, "0.070650816"),
        (-1.0_f32, "-1.0"),
        (-1.0_f32, "-1.0"),
    ] {
        assert_eq!(super::float_text(f64::from(value), 1), expected);
    }
    assert_eq!(super::float_text(-0.0, 1), "-0.0");
    assert_eq!(super::float_text(-1.0, 0), "-1.0");
}

#[test]
fn byte_list_window_carrier_respects_window_and_empty_end() {
    let arena = crate::test_arena_ptr();
    let list = list_new_from(
        arena,
        &[(TAG_BITS, 9), (TAG_BITS, 2), (TAG_BITS, 3), (TAG_BITS, 8)],
    );
    unsafe {
        let window = __faber_clif_v1_byte_view(arena, list, 1, 2);
        assert!(!window.is_null());
        let kind = ByteListCarrier::WINDOW;
        let handle = window.cast::<u8>();
        assert_eq!(__faber_clif_v1_byte_list_len(arena, kind, handle), 2);
        assert_eq!(__faber_clif_v1_byte_list_get(arena, kind, handle, 0), 2);
        assert_eq!(__faber_clif_v1_byte_list_get(arena, kind, handle, 1), 3);
        assert!(__faber_clif_v1_byte_list_get_opt(arena, kind, handle, 2).is_null());
        let view = ByteListCarrier { kind, handle }.view().unwrap();
        assert!(view.contains(2));
        assert!(!view.contains(9));
        assert_eq!(
            list_ref(view.slice(arena, 0, 2)).items.as_slice(),
            &[(TAG_BITS, 2), (TAG_BITS, 3)]
        );
        let empty = __faber_clif_v1_byte_view(arena, list, 4, 0);
        assert_eq!(__faber_clif_v1_byte_list_len(arena, kind, empty.cast()), 0);
        assert!(__faber_clif_v1_byte_view(arena, list, 4, 1).is_null());
        assert!(__faber_clif_v1_byte_view(arena, list, -1, 0).is_null());
    }
}

#[test]
fn float_store_g_matches_go_format_float_bits() {
    // Pins against Go strconv.FormatFloat(v, 'g', -1, bits) (+Inf/-Inf → inf/-inf).
    let cases: &[(f64, bool, &str)] = &[
        (1.1, false, "1.1"),
        (f64::from(1.1_f32), true, "1.1"),
        (f64::from(1.1_f32), false, "1.100000023841858"),
        (3.0, true, "3"),
        (3.0, false, "3"),
        (1e20, false, "1e+20"),
        (1e20, true, "1e+20"),
        (1e-7, false, "1e-07"),
        (1e-5, false, "1e-05"),
        (1e-4, false, "0.0001"),
        (f64::from(1e-4_f32), true, "0.0001"),
        (f64::from(-1e-4_f32), true, "-0.0001"),
        (1e-4, true, "0.0001"),
        (-1e-4, true, "-0.0001"),
        (f64::from(f32::from_bits(0x38d1_b716)), true, "9.999999e-05"),
        (
            f64::from(-f32::from_bits(0x38d1_b716)),
            true,
            "-9.999999e-05",
        ),
        (f64::from(1e-5_f32), true, "1e-05"),
        (f64::from(-1e-5_f32), true, "-1e-05"),
        (1e-5, true, "1e-05"),
        (-1e-5, true, "-1e-05"),
        (1e6, false, "1e+06"),
        (f64::from(1e6_f32), true, "1e+06"),
        (f64::from(-1e6_f32), true, "-1e+06"),
        (f64::from(999_999.94_f32), true, "999999.94"),
        (f64::from(-999_999.94_f32), true, "-999999.94"),
        (1e5, false, "100000"),
        (1234567.0, false, "1.234567e+06"),
        (f64::from(0.1_f32), true, "0.1"),
        (-1.1, false, "-1.1"),
        (-1e-5, false, "-1e-05"),
        (0.0, false, "0"),
        (-0.0, false, "-0"),
        (1e-50, true, "0"),
        (-1e-50, true, "-0"),
        (1e40, true, "inf"),
        (-1e40, true, "-inf"),
        (f64::INFINITY, true, "inf"),
        (f64::NEG_INFINITY, false, "-inf"),
        (f64::NAN, true, "NaN"),
        // Shortest-decimal midpoint ties break to the even last digit (matching Go).
        (1.003_906_25, true, "1.0039062"),
        (-1.003_906_25, true, "-1.0039062"),
        (1.011_718_75, true, "1.0117188"),
        (-1.011_718_75, true, "-1.0117188"),
        (1.0 + 1.0 / 131_072.0, false, "1.0000076293945312"),
        (-(1.0 + 1.0 / 131_072.0), false, "-1.0000076293945312"),
        (1.0 + 3.0 / 131_072.0, false, "1.0000228881835938"),
        (-(1.0 + 3.0 / 131_072.0), false, "-1.0000228881835938"),
        // Narrow f32 notation thresholds, subnormals, and narrow overflow/underflow.
        (f64::from(0.0001_f32), true, "0.0001"),
        (f64::from(-0.0001_f32), true, "-0.0001"),
        (f64::from(999_999.94_f32), true, "999999.94"),
        (f64::from(1_000_000.0_f32), true, "1e+06"),
        (1e40, true, "inf"),
        (-1e40, true, "-inf"),
        (-1e-46, true, "-0"),
        (f64::from(f32::from_bits(1)), true, "1e-45"),
        (f64::from(f32::MAX), true, "3.4028235e+38"),
        (f64::from_bits(1), false, "5e-324"),
        (f64::MAX, false, "1.7976931348623157e+308"),
    ];
    for &(value, narrow, want) in cases {
        assert_eq!(
            super::format_float_store_g(value, narrow),
            want,
            "value={value} narrow={narrow}"
        );
    }
}

#[test]
fn float_store_message_matches_go_midpoint_ties() {
    let arena = crate::test_arena_ptr();
    let suffix = " does not fit in `trapping<f32, 0.0 … 1.0>`";
    let suffix_len = i64::try_from(suffix.len()).expect("suffix length fits in i64");
    for &(value, want) in &[
        (
            1.003_906_25,
            "1.0039062 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            -1.003_906_25,
            "-1.0039062 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            1.011_718_75,
            "1.0117188 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            -1.011_718_75,
            "-1.0117188 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
    ] {
        let msg = unsafe {
            __faber_clif_v1_float_store_message(arena, value, suffix.as_ptr(), suffix_len, 1)
        };
        assert_eq!(unsafe { text_str(text_bytes(msg)) }, want);
    }
}

#[test]
fn float_store_message_renders_f32_boundary_complete_text() {
    let arena = crate::test_arena_ptr();
    let suffix = " does not fit in `trapping<f32, 0.0 … 1.0>`";
    for (value, want) in [
        (
            -0.0001_f64,
            "-0.0001 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            0.0001_f64,
            "0.0001 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (
            -1e-5_f64,
            "-1e-05 does not fit in `trapping<f32, 0.0 … 1.0>`",
        ),
        (1e-5_f64, "1e-05 does not fit in `trapping<f32, 0.0 … 1.0>`"),
    ] {
        let handle = unsafe {
            __faber_clif_v1_float_store_message(
                arena,
                value,
                suffix.as_ptr(),
                i64::try_from(suffix.len()).unwrap(),
                1,
            )
        };
        assert_eq!(unsafe { text_string(handle) }, want, "value={value}");
    }
}
