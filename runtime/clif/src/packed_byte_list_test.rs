//! Comprehensive unit tests for the packed 1 B/byte `list<b8>` runtime carrier (#241, #645).

use std::sync::atomic::Ordering;

use crate::arena::{
    Arena, ArenaPointer, arena_detach_active, arena_enter_child, arena_release_child,
};
use crate::bits_words::{
    __faber_clif_v1_bits_small_from_packed_b8, __faber_clif_v1_bits_small_to_packed_b8,
    __faber_clif_v1_bits_wide_from_packed_b8, __faber_clif_v1_bits_wide_to_packed_b8,
    __faber_clif_v1_list_bits_to_packed_b8, __faber_clif_v1_packed_b8_to_list_bits,
};
use crate::complex::{
    __faber_clif_v1_complex_from_packed_bytes, __faber_clif_v1_complex_list_from_packed_bytes,
    __faber_clif_v1_complex_list_to_packed_bytes, __faber_clif_v1_complex_new,
    __faber_clif_v1_complex_to_packed_bytes, complex_eq,
};
use crate::dynamic::{
    __faber_clif_v1_dyn_box, __faber_clif_v1_dyn_bytes, __faber_clif_v1_dyn_json,
    __faber_clif_v1_dyn_list, __faber_clif_v1_dyn_list_convert, __faber_clif_v1_dyn_packed_bytes,
};
use crate::inf::{
    __faber_clif_v1_inf_from_packed_bytes, __faber_clif_v1_inf_int,
    __faber_clif_v1_inf_to_packed_bytes, order as inf_order,
};
use crate::list::{
    __faber_clif_v1_byte_list_appended_packed, __faber_clif_v1_byte_list_compare,
    __faber_clif_v1_byte_list_contains, __faber_clif_v1_byte_list_get,
    __faber_clif_v1_byte_list_get_opt, __faber_clif_v1_byte_list_len,
    __faber_clif_v1_byte_list_read_scalar, __faber_clif_v1_byte_list_reversed_packed,
    __faber_clif_v1_byte_list_slice_packed, __faber_clif_v1_byte_list_sorted_packed,
    __faber_clif_v1_byte_list_view, __faber_clif_v1_byte_view_get,
    __faber_clif_v1_byte_view_packed_bytes, __faber_clif_v1_byte_view_read_scalar, ByteListCarrier,
    list_new_from, list_ref,
};
use crate::numeric::{__faber_clif_v1_byte_list_rewidth, PARSE_STATUS};
use crate::packed_byte_list::{
    __faber_clif_v1_packed_byte_list_append_encoded_bytes,
    __faber_clif_v1_packed_byte_list_append_immutable, __faber_clif_v1_packed_byte_list_clone,
    __faber_clif_v1_packed_byte_list_compare, __faber_clif_v1_packed_byte_list_concat,
    __faber_clif_v1_packed_byte_list_contains, __faber_clif_v1_packed_byte_list_decode,
    __faber_clif_v1_packed_byte_list_encode_bytes, __faber_clif_v1_packed_byte_list_eq,
    __faber_clif_v1_packed_byte_list_extend, __faber_clif_v1_packed_byte_list_extend_carrier,
    __faber_clif_v1_packed_byte_list_from_list, __faber_clif_v1_packed_byte_list_get,
    __faber_clif_v1_packed_byte_list_get_opt, __faber_clif_v1_packed_byte_list_index_of,
    __faber_clif_v1_packed_byte_list_len, __faber_clif_v1_packed_byte_list_new,
    __faber_clif_v1_packed_byte_list_pop, __faber_clif_v1_packed_byte_list_push,
    __faber_clif_v1_packed_byte_list_range, __faber_clif_v1_packed_byte_list_read_scalar,
    __faber_clif_v1_packed_byte_list_remove_first, __faber_clif_v1_packed_byte_list_remove_last,
    __faber_clif_v1_packed_byte_list_repeat, __faber_clif_v1_packed_byte_list_reverse_in_place,
    __faber_clif_v1_packed_byte_list_reversed, __faber_clif_v1_packed_byte_list_rewidth,
    __faber_clif_v1_packed_byte_list_scalar_bytes, __faber_clif_v1_packed_byte_list_set,
    __faber_clif_v1_packed_byte_list_slice, __faber_clif_v1_packed_byte_list_sorted,
    __faber_clif_v1_packed_byte_list_to_list, __faber_clif_v1_packed_byte_list_to_text,
    __faber_clif_v1_packed_byte_list_window, __faber_clif_v1_packed_byte_list_with_capacity,
    __faber_clif_v1_packed_byte_view, PackedByteList, packed_bytes, packed_new_from,
};
use crate::pages::{
    __faber_clif_v1_pages_eq, __faber_clif_v1_pages_from_packed_b8,
    __faber_clif_v1_pages_to_packed_b8, __faber_clif_v1_pages_zero,
};
use crate::producer::__faber_clif_v1_producer_yield;
use crate::promote::promote_to_arena;
use crate::sermo::{
    __faber_clif_v1_conversation_set_handler_producer, __faber_clif_v1_sermo_close,
    __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_materialize_bytes,
    __faber_clif_v1_sermo_materialize_packed_bytes, __faber_clif_v1_sermo_open,
    __faber_clif_v1_sermo_open_handler, __faber_clif_v1_sermo_set_handler_reply,
    __faber_clif_v1_sermo_set_opener_bytes, sermo_bytes::set_test_strs_reply,
};
use crate::text::{__faber_clif_v1_text_encode_packed, text_bytes, text_new, text_str};
use crate::values::{
    __faber_clif_v1_opt_eq, Present, TAG_BITS, TAG_INT, TAG_LIST, TAG_OPT, TAG_PACKED_BYTES,
    TAG_TEXT, duplicate, element_equal, element_order, element_text_in, tagged_value_equal,
};

const F64_PACKED_FMT: i32 = (1 << 16) | (11 << 8) | 52;

fn make_bytes(arena: *const Arena, bytes: &[u8]) -> *mut PackedByteList {
    packed_new_from(arena, bytes)
}

fn read_bytes(list: *const PackedByteList) -> Vec<u8> {
    unsafe { packed_bytes(list) }.to_vec()
}

#[test]
fn packed_byte_list_empty_and_boundaries_zero_extend() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let before = arena.alloc_stats();
    let list = __faber_clif_v1_packed_byte_list_new(arena_ptr);
    let after_new = arena.alloc_stats().delta_since(before);
    assert_eq!(after_new.allocations, 1);
    assert_eq!(after_new.non_buf_requested_bytes(), 24);
    assert_eq!(after_new.buf_live_bytes(), 0);
    assert_eq!(after_new.buf_superseded_bytes, 0);
    assert_eq!(unsafe { (*list).items.len() }, 0);
    assert_eq!(unsafe { (*list).items.capacity() }, 0);

    unsafe {
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 0);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 127);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 128);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 255);
        assert_eq!(__faber_clif_v1_packed_byte_list_len(arena_ptr, list), 4);
        assert_eq!((*list).items.capacity(), 4);
        assert_eq!(__faber_clif_v1_packed_byte_list_get(arena_ptr, list, 0), 0);
        assert_eq!(
            __faber_clif_v1_packed_byte_list_get(arena_ptr, list, 1),
            127
        );
        assert_eq!(
            __faber_clif_v1_packed_byte_list_get(arena_ptr, list, 2),
            128
        );
        assert_eq!(
            __faber_clif_v1_packed_byte_list_get(arena_ptr, list, 3),
            255
        );
    }
    let after_four = arena.alloc_stats().delta_since(before);
    assert_eq!(after_four.buf_live_bytes(), 4);
    assert_eq!(after_four.buf_superseded_bytes, 0);
    assert_eq!(after_four.non_buf_requested_bytes(), 24);
}

#[test]
fn packed_byte_list_growth_uses_one_byte_per_slot() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let before = arena.alloc_stats();
    let list = __faber_clif_v1_packed_byte_list_new(arena_ptr);
    for i in 0..1500_usize {
        unsafe { __faber_clif_v1_packed_byte_list_push(arena_ptr, list, (i % 256) as u8) };
    }
    let stats = arena.alloc_stats().delta_since(before);
    assert_eq!(unsafe { (*list).items.len() }, 1500);
    assert_eq!(unsafe { (*list).items.capacity() }, 2048);
    assert_eq!(stats.non_buf_requested_bytes(), 24);
    assert_eq!(stats.buf_live_bytes(), 2048);
    assert_eq!(stats.buf_superseded_bytes, 2044);
    assert_eq!(stats.requested_bytes, 24 + 2044 + 2048);
    assert_eq!(std::mem::size_of::<PackedByteList>(), 24);

    for i in 0..1500_i64 {
        assert_eq!(
            unsafe { __faber_clif_v1_packed_byte_list_get(arena_ptr, list, i) },
            i % 256
        );
    }
}

#[test]
fn packed_byte_list_construction_conversion_and_mutation_ops() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);

    let hinted = __faber_clif_v1_packed_byte_list_with_capacity(a, 16);
    assert_eq!(unsafe { (*hinted).items.len() }, 0);
    assert_eq!(unsafe { (*hinted).items.capacity() }, 16);
    let neg_hint = __faber_clif_v1_packed_byte_list_with_capacity(a, -5);
    assert_eq!(unsafe { (*neg_hint).items.capacity() }, 0);

    let rep = __faber_clif_v1_packed_byte_list_repeat(a, 0xAB, 5);
    assert_eq!(read_bytes(rep), vec![0xAB; 5]);
    assert!(read_bytes(__faber_clif_v1_packed_byte_list_repeat(a, 1, -3)).is_empty());

    let src = make_bytes(a, &[0, 127, 128, 255]);
    let cloned = unsafe { __faber_clif_v1_packed_byte_list_clone(a, src) };
    assert_ne!(cloned, src);
    assert_eq!(read_bytes(cloned), vec![0, 127, 128, 255]);

    unsafe {
        __faber_clif_v1_packed_byte_list_set(a, cloned, 1, 0x42);
        assert_eq!(__faber_clif_v1_packed_byte_list_get(a, cloned, 1), 0x42);
        assert_eq!(__faber_clif_v1_packed_byte_list_get(a, src, 1), 127);

        let opt_ok = __faber_clif_v1_packed_byte_list_get_opt(a, src, 2);
        assert_eq!((*opt_ok).tag, TAG_BITS);
        assert_eq!((*opt_ok).bits, 128);
        assert!(
            __faber_clif_v1_packed_byte_list_get_opt(a, src, -1).is_null()
                && __faber_clif_v1_packed_byte_list_get_opt(a, src, 4).is_null()
        );

        let poly = __faber_clif_v1_packed_byte_list_to_list(a, src);
        assert_eq!(list_ref(poly).items.len(), 4);
        assert_eq!(list_ref(poly).items[2], (TAG_BITS, 128));
        let back = __faber_clif_v1_packed_byte_list_from_list(a, poly);
        assert_eq!(read_bytes(back), vec![0, 127, 128, 255]);

        // Self-extend and cross-carrier extend
        let buf = make_bytes(a, &[1, 2]);
        __faber_clif_v1_packed_byte_list_extend(a, buf, buf);
        assert_eq!(read_bytes(buf), vec![1, 2, 1, 2]);
        let txt = text_new(a, b"XY");
        __faber_clif_v1_packed_byte_list_extend_carrier(a, buf, ByteListCarrier::TEXT, txt);
        assert_eq!(read_bytes(buf), vec![1, 2, 1, 2, b'X', b'Y']);
        __faber_clif_v1_packed_byte_list_extend_carrier(a, buf, ByteListCarrier::LIST, poly.cast());
        assert_eq!(
            read_bytes(buf),
            vec![1, 2, 1, 2, b'X', b'Y', 0, 127, 128, 255]
        );
        __faber_clif_v1_packed_byte_list_extend_carrier(
            a,
            buf,
            ByteListCarrier::PACKED,
            buf.cast(),
        );
        assert_eq!(read_bytes(buf).len(), 20);

        let joined = __faber_clif_v1_packed_byte_list_concat(a, src, make_bytes(a, &[10, 20]));
        assert_eq!(read_bytes(joined), vec![0, 127, 128, 255, 10, 20]);
        let appended = __faber_clif_v1_packed_byte_list_append_immutable(a, src, 99);
        assert_eq!(read_bytes(appended), vec![0, 127, 128, 255, 99]);
        assert_eq!(read_bytes(src), vec![0, 127, 128, 255]);

        // Pop / remove_first / remove_last
        let mut_list = make_bytes(a, &[10, 20, 30, 40]);
        assert_eq!(
            (*__faber_clif_v1_packed_byte_list_remove_first(a, mut_list)).bits,
            10
        );
        assert_eq!(
            (*__faber_clif_v1_packed_byte_list_remove_last(a, mut_list)).bits,
            40
        );
        assert_eq!(
            (*__faber_clif_v1_packed_byte_list_pop(a, mut_list)).bits,
            30
        );
        assert_eq!(
            (*__faber_clif_v1_packed_byte_list_pop(a, mut_list)).bits,
            20
        );
        assert!(__faber_clif_v1_packed_byte_list_pop(a, mut_list).is_null());
        assert!(__faber_clif_v1_packed_byte_list_remove_first(a, mut_list).is_null());
    }
}

#[test]
fn packed_byte_list_slice_window_range_reverse_sort_search_and_compare() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let list = make_bytes(a, &[200, 5, 128, 0, 255, 127]);

    unsafe {
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_slice(a, list, 1, 4)),
            vec![5, 128, 0]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_slice(a, list, -10, 99)),
            vec![200, 5, 128, 0, 255, 127]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_window(a, list, 0, 2)),
            vec![200, 5]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_window(a, list, 1, 2)),
            vec![255, 127]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_window(a, list, 2, 4)),
            vec![255, 127]
        );

        let interval = list_new_from(a, &[(TAG_INT, 1), (TAG_INT, 5), (TAG_INT, 0), (TAG_INT, 2)]);
        assert_eq!(
            read_bytes(__faber_clif_v1_packed_byte_list_range(a, list, interval)),
            vec![5, 0]
        );

        let rev = __faber_clif_v1_packed_byte_list_reversed(a, list);
        assert_eq!(read_bytes(rev), vec![127, 255, 0, 128, 5, 200]);
        __faber_clif_v1_packed_byte_list_reverse_in_place(a, rev);
        assert_eq!(read_bytes(rev), vec![200, 5, 128, 0, 255, 127]);

        let sorted = __faber_clif_v1_packed_byte_list_sorted(a, list);
        assert_eq!(read_bytes(sorted), vec![0, 5, 127, 128, 200, 255]);

        assert_eq!(__faber_clif_v1_packed_byte_list_contains(a, list, 255), 1);
        assert_eq!(__faber_clif_v1_packed_byte_list_contains(a, list, 256), 0);
        assert_eq!(__faber_clif_v1_packed_byte_list_contains(a, list, -1), 0);
        assert_eq!(__faber_clif_v1_packed_byte_list_index_of(a, list, 128), 2);
        assert_eq!(__faber_clif_v1_packed_byte_list_index_of(a, list, 42), -1);
        assert_eq!(__faber_clif_v1_packed_byte_list_index_of(a, list, 300), -1);

        let lo = make_bytes(a, &[127]);
        let hi = make_bytes(a, &[128]);
        assert_eq!(__faber_clif_v1_packed_byte_list_compare(a, lo, hi), -1);
        assert_eq!(__faber_clif_v1_packed_byte_list_compare(a, hi, lo), 1);
        assert_eq!(__faber_clif_v1_packed_byte_list_compare(a, lo, lo), 0);
        assert_eq!(__faber_clif_v1_packed_byte_list_eq(a, lo, lo), 1);
        assert_eq!(__faber_clif_v1_packed_byte_list_eq(a, lo, hi), 0);
    }
}

#[test]
fn packed_byte_list_decode_scalar_encode_and_rewidth() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);

    unsafe {
        let utf8 = make_bytes(a, "héllo".as_bytes());
        assert_eq!(
            text_str(text_bytes(__faber_clif_v1_packed_byte_list_decode(
                a, utf8, 8
            ))),
            "héllo"
        );
        assert!(__faber_clif_v1_packed_byte_list_decode(a, utf8, 1).is_null());

        let invalid = make_bytes(a, &[0xFF, 0xFE]);
        assert!(__faber_clif_v1_packed_byte_list_decode(a, invalid, 8).is_null());

        let buf = __faber_clif_v1_packed_byte_list_new(a);
        __faber_clif_v1_packed_byte_list_append_encoded_bytes(a, buf, 0x0102_0304, 4, 1);
        assert_eq!(read_bytes(buf), vec![0x01, 0x02, 0x03, 0x04]);
        assert_eq!(
            __faber_clif_v1_packed_byte_list_read_scalar(a, buf, 4, 1),
            0x0102_0304
        );
        assert_eq!(
            __faber_clif_v1_packed_byte_list_read_scalar(a, buf, 4, 0),
            0x0403_0201
        );

        let sc = __faber_clif_v1_packed_byte_list_scalar_bytes(a, 0x1234, 2, 0);
        assert_eq!(read_bytes(sc), vec![0x34, 0x12]);

        let ints = list_new_from(a, &[(TAG_INT, 0x0102), (TAG_INT, 0x0304)]);
        let enc = __faber_clif_v1_packed_byte_list_encode_bytes(a, ints, 2, 1);
        assert_eq!(read_bytes(enc), vec![0x01, 0x02, 0x03, 0x04]);

        let rewidthed = __faber_clif_v1_packed_byte_list_rewidth(a, enc, 16, 1);
        assert_eq!(list_ref(rewidthed).items.len(), 2);
        assert_eq!(list_ref(rewidthed).items[0].1, 0x0102);
        assert_eq!(list_ref(rewidthed).items[1].1, 0x0304);
        assert!(
            __faber_clif_v1_packed_byte_list_rewidth(a, make_bytes(a, &[1, 2, 3]), 16, 0).is_null()
        );
    }
}

#[test]
fn packed_byte_view_survives_source_growth() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let src = make_bytes(a, &[0, 10, 20, 30]);

    unsafe {
        let view = __faber_clif_v1_packed_byte_view(a, src, 1, 2);
        assert!(!view.is_null());
        let old_capacity = (*src).items.capacity();
        let old_ptr = (*src).items.as_slice().as_ptr();
        while (*src).items.capacity() == old_capacity {
            __faber_clif_v1_packed_byte_list_push(a, src, 42);
        }
        assert_ne!((*src).items.as_slice().as_ptr(), old_ptr);
        assert_eq!(__faber_clif_v1_byte_view_get(a, view, 0), 10);
        assert_eq!(__faber_clif_v1_byte_view_get(a, view, 1), 20);
    }
}

#[test]
fn byte_view_and_carrier_packed_zero_copy_and_nested_windows() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let src = make_bytes(a, &[0, 10, 20, 127, 128, 255]);

    unsafe {
        assert!(__faber_clif_v1_packed_byte_view(a, src, 5, 2).is_null());
        assert!(__faber_clif_v1_packed_byte_view(a, src, -1, 2).is_null());

        let view = __faber_clif_v1_packed_byte_view(a, src, 1, 4);
        assert!(!view.is_null());
        assert_eq!(__faber_clif_v1_byte_view_get(a, view, 0), 10);
        assert_eq!(__faber_clif_v1_byte_view_get(a, view, 3), 128);
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_view_packed_bytes(a, view, 4)),
            vec![10, 20, 127, 128]
        );
        assert_eq!(
            __faber_clif_v1_byte_view_read_scalar(a, view, 4, 0),
            i64::from(u32::from_le_bytes([10, 20, 127, 128]))
        );

        let nested = __faber_clif_v1_byte_list_view(a, ByteListCarrier::WINDOW, view.cast(), 1, 2);
        assert_eq!(__faber_clif_v1_byte_view_get(a, nested, 0), 20);
        assert_eq!(__faber_clif_v1_byte_view_get(a, nested, 1), 127);

        let direct = __faber_clif_v1_byte_list_view(a, ByteListCarrier::PACKED, src.cast(), 2, 3);
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_view_packed_bytes(a, direct, 3)),
            vec![20, 127, 128]
        );

        assert_eq!(
            __faber_clif_v1_byte_list_len(a, ByteListCarrier::PACKED, src.cast()),
            6
        );
        assert_eq!(
            __faber_clif_v1_byte_list_get(a, ByteListCarrier::PACKED, src.cast(), 5),
            255
        );
        assert_eq!(
            (*__faber_clif_v1_byte_list_get_opt(a, ByteListCarrier::PACKED, src.cast(), 4)).bits,
            128
        );
        assert_eq!(
            __faber_clif_v1_byte_list_contains(a, ByteListCarrier::PACKED, src.cast(), 128),
            1
        );
        assert_eq!(
            __faber_clif_v1_byte_list_read_scalar(a, ByteListCarrier::PACKED, src.cast(), 2, 1),
            10
        );
        assert_eq!(
            __faber_clif_v1_byte_list_compare(
                a,
                ByteListCarrier::PACKED,
                src.cast(),
                ByteListCarrier::TEXT,
                text_new(a, &[0, 10, 20, 127, 128, 255]),
            ),
            0
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_list_slice_packed(
                a,
                ByteListCarrier::PACKED,
                src.cast(),
                2,
                5
            )),
            vec![20, 127, 128]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_list_reversed_packed(
                a,
                ByteListCarrier::PACKED,
                src.cast()
            )),
            vec![255, 128, 127, 20, 10, 0]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_list_sorted_packed(
                a,
                ByteListCarrier::PACKED,
                src.cast()
            )),
            vec![0, 10, 20, 127, 128, 255]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_byte_list_appended_packed(
                a,
                ByteListCarrier::PACKED,
                src.cast(),
                77
            )),
            vec![0, 10, 20, 127, 128, 255, 77]
        );
        let rw = __faber_clif_v1_byte_list_rewidth(a, ByteListCarrier::PACKED, src.cast(), 16, 1);
        assert_eq!(list_ref(rw).items.len(), 3);
    }
}

#[test]
fn promote_packed_bytes_is_one_byte_per_element_and_memoized() {
    let arena = Arena::new();
    let root = std::ptr::from_ref(&arena);
    let payload: Vec<u8> = (0..1024).map(|i| (i % 256) as u8).collect();

    let prev = arena_enter_child(root);
    let p = make_bytes(root, &payload);
    // Container with aliased references to the same PackedByteList.
    let pair = list_new_from(
        root,
        &[(TAG_PACKED_BYTES, p as i64), (TAG_PACKED_BYTES, p as i64)],
    );
    let child = arena_detach_active(root, prev);

    let before = arena.alloc_stats();
    let promoted_pair = promote_to_arena(root, child, TAG_LIST, pair as i64) as *const crate::List;
    let delta = arena.alloc_stats().delta_since(before);
    arena_release_child(root, child);

    unsafe {
        let items = list_ref(promoted_pair).items.as_slice();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].0, TAG_PACKED_BYTES);
        assert_eq!(items[1].0, TAG_PACKED_BYTES);
        // Memoized: both entries point to the exact same promoted PackedByteList.
        assert_eq!(items[0].1, items[1].1);
        assert_eq!(read_bytes(items[0].1 as *const PackedByteList), payload);
    }
    // Single 1024-byte copy (not 2048, and not 16384).
    assert_eq!(delta.buf_live_bytes(), 1024 + 32);
}

#[test]
fn values_and_dynamic_handle_packed_bytes_without_expansion() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let p1 = make_bytes(a, &[0, 127, 128, 255]);
    let p2 = make_bytes(a, &[0, 127, 128, 255]);
    let p3 = make_bytes(a, &[0, 127, 129, 0]);
    let poly = list_new_from(
        a,
        &[
            (TAG_BITS, 0),
            (TAG_BITS, 127),
            (TAG_BITS, 128),
            (TAG_BITS, 255),
        ],
    );

    assert!(element_equal(TAG_PACKED_BYTES, p1 as i64, p2 as i64));
    assert!(!element_equal(TAG_PACKED_BYTES, p1 as i64, p3 as i64));
    assert!(tagged_value_equal(
        TAG_PACKED_BYTES,
        p1 as i64,
        TAG_LIST,
        poly as i64
    ));
    assert!(tagged_value_equal(
        TAG_LIST,
        poly as i64,
        TAG_PACKED_BYTES,
        p1 as i64
    ));
    assert_eq!(
        element_order(TAG_PACKED_BYTES, p1 as i64, p3 as i64),
        std::cmp::Ordering::Less
    );

    // Formatting: dynamic matches boxed integer display, typed matches bits_text.
    let typed_text = unsafe {
        text_str(text_bytes(__faber_clif_v1_packed_byte_list_to_text(
            a, p1, 0,
        )))
    };
    let dyn_text = unsafe {
        text_str(text_bytes(__faber_clif_v1_packed_byte_list_to_text(
            a, p1, 1,
        )))
    };
    assert_eq!(
        element_text_in(TAG_PACKED_BYTES, p1 as i64, false),
        typed_text
    );
    assert_eq!(
        element_text_in(TAG_PACKED_BYTES, p1 as i64, true),
        "[0, 127, 128, 255]"
    );
    assert_eq!(dyn_text, "[0, 127, 128, 255]");

    // Deep duplicate preserves 1 B/byte storage.
    let dup = duplicate(a, TAG_PACKED_BYTES, p1 as i64) as *mut PackedByteList;
    assert_ne!(dup, p1);
    assert_eq!(read_bytes(dup), vec![0, 127, 128, 255]);

    unsafe {
        let boxed_packed = __faber_clif_v1_dyn_box(a, TAG_PACKED_BYTES, p1 as i64);
        assert_eq!((*boxed_packed).tag, TAG_PACKED_BYTES);
        assert_eq!(__faber_clif_v1_dyn_json(a, boxed_packed), 1);

        let boxed_poly = __faber_clif_v1_dyn_box(a, TAG_LIST, poly as i64);
        let opt_p = a.put(Present {
            tag: TAG_PACKED_BYTES,
            bits: p1 as i64,
        });
        let opt_l = a.put(Present {
            tag: TAG_LIST,
            bits: poly as i64,
        });
        assert_eq!(__faber_clif_v1_opt_eq(a, opt_p, opt_l), 1);

        assert_eq!(
            read_bytes(__faber_clif_v1_dyn_packed_bytes(a, boxed_packed)),
            vec![0, 127, 128, 255]
        );
        assert_eq!(
            read_bytes(__faber_clif_v1_dyn_packed_bytes(a, boxed_poly)),
            vec![0, 127, 128, 255]
        );
        assert_eq!(
            list_ref(__faber_clif_v1_dyn_bytes(a, boxed_packed))
                .items
                .len(),
            4
        );
        assert_eq!(
            list_ref(__faber_clif_v1_dyn_list(a, boxed_packed))
                .items
                .len(),
            4
        );
        let as_ints = __faber_clif_v1_dyn_list_convert(a, boxed_packed, TAG_INT, std::ptr::null());
        assert_eq!(list_ref(as_ints).items[2], (TAG_INT, 128));
        let as_bits = __faber_clif_v1_dyn_list_convert(a, boxed_packed, TAG_BITS, std::ptr::null());
        assert_eq!(list_ref(as_bits).items[2], (TAG_BITS, 128));
    }
}

#[test]
fn codec_interop_with_text_bits_complex_inf_and_pages() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);

    unsafe {
        // Text
        let enc = __faber_clif_v1_text_encode_packed(a, text_new(a, "hi!".as_bytes()));
        assert_eq!(read_bytes(enc), b"hi!");

        // Bits small & wide
        let small = __faber_clif_v1_bits_small_to_packed_b8(a, 0x0102_0304, 4, 1);
        assert_eq!(read_bytes(small), vec![1, 2, 3, 4]);
        assert_eq!(
            __faber_clif_v1_bits_small_from_packed_b8(a, small, 4, 1),
            0x0102_0304
        );
        assert_eq!(PARSE_STATUS.load(Ordering::Relaxed), 0);
        // Oversized byte_count clamps cleanly instead of shifting >= 64.
        let clamped = __faber_clif_v1_bits_small_to_packed_b8(a, 0x0102_0304_0506_0708, 12, 1);
        assert_eq!(read_bytes(clamped), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            __faber_clif_v1_bits_small_from_packed_b8(a, clamped, 12, 1),
            0
        );
        assert_eq!(PARSE_STATUS.load(Ordering::Relaxed), 1);

        let mut wide_slot = [0u64; 3]; // header + 2 limbs for bits[128]
        let wide_ptr = wide_slot.as_mut_ptr().cast::<u8>();
        let pattern: Vec<u8> = (0..16).collect();
        __faber_clif_v1_bits_wide_from_packed_b8(a, make_bytes(a, &pattern), 16, 0, wide_ptr);
        assert_eq!(PARSE_STATUS.load(Ordering::Relaxed), 0);
        assert_eq!(
            read_bytes(__faber_clif_v1_bits_wide_to_packed_b8(a, wide_ptr, 16, 0)),
            pattern
        );

        let blist = list_new_from(a, &[(TAG_BITS + 1, 0x1234), (TAG_BITS + 1, 0x5678)]);
        let flat = __faber_clif_v1_list_bits_to_packed_b8(a, blist, 2, 1);
        assert_eq!(read_bytes(flat), vec![0x12, 0x34, 0x56, 0x78]);
        let back = __faber_clif_v1_packed_b8_to_list_bits(a, flat, 2, 1);
        assert_eq!(list_ref(back).items.len(), 2);
        assert_eq!(list_ref(back).items[0].1, 0x1234);

        // Complex
        let c = __faber_clif_v1_complex_new(a, 1.5, -2.25, F64_PACKED_FMT);
        let c_bytes = __faber_clif_v1_complex_to_packed_bytes(a, c, F64_PACKED_FMT, 0);
        assert_eq!(read_bytes(c_bytes).len(), 16);
        let c_back = __faber_clif_v1_complex_from_packed_bytes(a, c_bytes, F64_PACKED_FMT, 0);
        assert!(complex_eq(c, c_back));

        let c_list = list_new_from(a, &[(crate::values::TAG_COMPLEX, c as i64)]);
        let cl_bytes = __faber_clif_v1_complex_list_to_packed_bytes(a, c_list, F64_PACKED_FMT, 1);
        let cl_back =
            __faber_clif_v1_complex_list_from_packed_bytes(a, cl_bytes, F64_PACKED_FMT, 1);
        assert_eq!(list_ref(cl_back).items.len(), 1);
        assert!(complex_eq(c, list_ref(cl_back).items[0].1 as *const u8));

        // Inf
        let big = __faber_clif_v1_inf_int(a, 123_456_789);
        let big_bytes = __faber_clif_v1_inf_to_packed_bytes(a, big, 1);
        let big_back = __faber_clif_v1_inf_from_packed_bytes(a, big_bytes, 1);
        assert!(inf_order(big, big_back).is_eq());

        // Pages
        let pg = __faber_clif_v1_pages_zero(a, 1);
        let pg_bytes = __faber_clif_v1_pages_to_packed_b8(a, pg, 0);
        assert_eq!(read_bytes(pg_bytes).len(), 4096);
        let pg_back = __faber_clif_v1_pages_from_packed_b8(a, pg_bytes, 1, 0);
        assert_eq!(__faber_clif_v1_pages_eq(a, pg, pg_back), 1);
    }
}

#[test]
fn sermo_materialize_packed_bytes_roundtrip_and_memory_ratio() {
    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let route = "runtime:echo";
    let payload: Vec<u8> = (0..4096).map(|i| (i % 256) as u8).collect();
    let packed = make_bytes(a, &payload);
    let boxed = a.put(Present {
        tag: TAG_PACKED_BYTES,
        bits: packed as i64,
    });

    unsafe {
        // Measure packed materialization vs polymorphic materialization via runtime:echo.
        let h_packed = __faber_clif_v1_sermo_open(a, route.as_ptr(), route.len() as i64);
        __faber_clif_v1_sermo_set_opener_bytes(a, h_packed, boxed);
        let before_packed = arena.alloc_stats();
        let out_packed =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_packed, std::ptr::null_mut());
        let stats_packed = arena.alloc_stats().delta_since(before_packed);
        assert_eq!(__faber_clif_v1_sermo_failed(a, h_packed), 0);
        assert_eq!(read_bytes(out_packed), payload);
        __faber_clif_v1_sermo_close(a, h_packed);

        let h_poly = __faber_clif_v1_sermo_open(a, route.as_ptr(), route.len() as i64);
        __faber_clif_v1_sermo_set_opener_bytes(a, h_poly, boxed);
        let before_poly = arena.alloc_stats();
        let out_poly = __faber_clif_v1_sermo_materialize_bytes(a, h_poly, std::ptr::null_mut());
        let stats_poly = arena.alloc_stats().delta_since(before_poly);
        assert_eq!(__faber_clif_v1_sermo_failed(a, h_poly), 0);
        assert_eq!(list_ref(out_poly).items.len(), payload.len());
        __faber_clif_v1_sermo_close(a, h_poly);

        // 1 B/byte (4096 bytes) vs 16 B/cell (65536 bytes) -> exactly 16x buffer reduction.
        assert_eq!(stats_packed.buf_live_bytes(), 4096);
        assert_eq!(stats_poly.buf_live_bytes(), 4096 * 16);

        // Handler returning TAG_PACKED_BYTES works for both materializers.
        let h_handler = __faber_clif_v1_sermo_open_handler(a, "h:bytes".as_ptr(), 7);
        __faber_clif_v1_sermo_set_handler_reply(a, h_handler, TAG_PACKED_BYTES, packed as i64);
        let got_packed =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_handler, std::ptr::null_mut());
        assert_eq!(read_bytes(got_packed), payload);
        let got_poly = __faber_clif_v1_sermo_materialize_bytes(a, h_handler, std::ptr::null_mut());
        assert_eq!(list_ref(got_poly).items.len(), payload.len());
        __faber_clif_v1_sermo_close(a, h_handler);

        // Handler returning TAG_TEXT falls through to UTF-8 bytes.
        let h_text = __faber_clif_v1_sermo_open_handler(a, "h:text".as_ptr(), 6);
        __faber_clif_v1_sermo_set_handler_reply(a, h_text, TAG_TEXT, text_new(a, b"ok") as i64);
        let got_text_bytes =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_text, std::ptr::null_mut());
        assert_eq!(read_bytes(got_text_bytes), b"ok");
        __faber_clif_v1_sermo_close(a, h_text);

        // Handler returning TAG_LIST<b8> compacts cleanly into PackedByteList.
        let h_list = __faber_clif_v1_sermo_open_handler(a, "h:list".as_ptr(), 6);
        __faber_clif_v1_sermo_set_handler_reply(a, h_list, TAG_LIST, out_poly as i64);
        let got_list_packed =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_list, std::ptr::null_mut());
        assert_eq!(read_bytes(got_list_packed), payload);
        __faber_clif_v1_sermo_close(a, h_list);

        // Unknown handle returns fallback untouched.
        assert_eq!(
            __faber_clif_v1_sermo_materialize_packed_bytes(a, 999_999, packed),
            packed
        );
    }
}

#[test]
fn sermo_materialize_packed_bytes_generator_and_strs_single_alloc() {
    #[repr(C, align(16))]
    struct ChunkEnv {
        arena: *const Arena,
        first: usize,
        second: usize,
        _pad: usize,
    }

    extern "C" fn yield_two_chunks(env: *mut std::ffi::c_void) -> i64 {
        let state = unsafe { &*(env as *const ChunkEnv) };
        if unsafe { __faber_clif_v1_producer_yield(state.arena, state.first as i64) } != 1 {
            return 0;
        }
        unsafe { __faber_clif_v1_producer_yield(state.arena, state.second as i64) };
        0
    }

    extern "C" fn yield_byte_and_invalid(env: *mut std::ffi::c_void) -> i64 {
        let arena = unsafe { *(env as *const *const Arena) };
        if unsafe { __faber_clif_v1_producer_yield(arena, 0x41) } != 1 {
            return 0;
        }
        unsafe { __faber_clif_v1_producer_yield(arena, 300) };
        0
    }

    let arena = Arena::new();
    let a = std::ptr::from_ref(&arena);
    let chunk_a: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
    let chunk_b: Vec<u8> = (0..2048).map(|i| ((i * 3) % 253) as u8).collect();
    let expected_packed: Vec<u8> = chunk_a.iter().chain(&chunk_b).copied().collect();
    let packed_a = make_bytes(a, &chunk_a);
    let packed_b = make_bytes(a, &chunk_b);

    unsafe {
        // Multi-chunk TAG_PACKED_BYTES generator allocates one exact-sized ArenaBuf<u8>.
        let h_gen = __faber_clif_v1_sermo_open_handler(a, "gen:packed".as_ptr(), 10);
        let env = ChunkEnv {
            arena: a,
            first: packed_a as usize,
            second: packed_b as usize,
            _pad: 0,
        };
        assert_eq!(
            __faber_clif_v1_conversation_set_handler_producer(
                a,
                h_gen,
                Some(yield_two_chunks),
                std::ptr::from_ref(&env).cast::<u128>(),
                std::mem::size_of::<ChunkEnv>() as i64,
                -1,
                TAG_PACKED_BYTES,
            ),
            1
        );
        let before = arena.alloc_stats();
        let out = __faber_clif_v1_sermo_materialize_packed_bytes(a, h_gen, std::ptr::null_mut());
        let stats = arena.alloc_stats().delta_since(before);
        assert_eq!(__faber_clif_v1_sermo_failed(a, h_gen), 0);
        assert_eq!(read_bytes(out), expected_packed);
        // generator_next deep-copies each yielded PackedByteList snapshot (1x),
        // then drain_generator_packed_bytes writes one exact-sized ArenaBuf<u8> (1x)
        // with zero Vec staging and zero buffer growth/superseded bytes.
        assert_eq!(stats.buf_allocated_bytes(), expected_packed.len() * 2);
        assert_eq!(stats.buf_live_bytes(), expected_packed.len() * 2);
        assert_eq!(stats.buf_superseded_bytes, 0);
        assert_eq!(stats.buf_reallocations, 0);
        // Re-materializing the cached generator writes strictly 1x into ArenaBuf<u8>.
        let before_cached = arena.alloc_stats();
        let out_cached =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_gen, std::ptr::null_mut());
        let stats_cached = arena.alloc_stats().delta_since(before_cached);
        assert_eq!(read_bytes(out_cached), expected_packed);
        assert_eq!(stats_cached.buf_allocated_bytes(), expected_packed.len());
        assert_eq!(stats_cached.buf_live_bytes(), expected_packed.len());
        assert_eq!(stats_cached.buf_superseded_bytes, 0);
        assert_eq!(stats_cached.buf_reallocations, 0);
        __faber_clif_v1_sermo_close(a, h_gen);

        // Multi-chunk TAG_TEXT generator borrows UTF-8 directly into one exact-sized ArenaBuf<u8>.
        let t_a = text_new(a, b"hello, ");
        let t_b = text_new(a, b"world!");
        let h_text_gen = __faber_clif_v1_sermo_open_handler(a, "gen:text".as_ptr(), 8);
        let text_env = ChunkEnv {
            arena: a,
            first: t_a as usize,
            second: t_b as usize,
            _pad: 0,
        };
        assert_eq!(
            __faber_clif_v1_conversation_set_handler_producer(
                a,
                h_text_gen,
                Some(yield_two_chunks),
                std::ptr::from_ref(&text_env).cast::<u128>(),
                std::mem::size_of::<ChunkEnv>() as i64,
                -1,
                TAG_TEXT,
            ),
            1
        );
        let before_text = arena.alloc_stats();
        let out_text =
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_text_gen, std::ptr::null_mut());
        let stats_text = arena.alloc_stats().delta_since(before_text);
        assert_eq!(__faber_clif_v1_sermo_failed(a, h_text_gen), 0);
        assert_eq!(read_bytes(out_text), b"hello, world!");
        assert_eq!(stats_text.buf_allocated_bytes(), b"hello, world!".len());
        assert_eq!(stats_text.buf_superseded_bytes, 0);
        __faber_clif_v1_sermo_close(a, h_text_gen);

        // Invalid byte in generator fails before allocating an ArenaBuf<u8>.
        let h_bad = __faber_clif_v1_sermo_open_handler(a, "gen:bad".as_ptr(), 7);
        let bad_env = [a as usize as u128, 0];
        assert_eq!(
            __faber_clif_v1_conversation_set_handler_producer(
                a,
                h_bad,
                Some(yield_byte_and_invalid),
                bad_env.as_ptr(),
                32,
                -1,
                TAG_BITS,
            ),
            1
        );
        let before_bad = arena.alloc_stats();
        assert_eq!(
            __faber_clif_v1_sermo_materialize_packed_bytes(a, h_bad, packed_a),
            packed_a
        );
        let stats_bad = arena.alloc_stats().delta_since(before_bad);
        assert_ne!(__faber_clif_v1_sermo_failed(a, h_bad), 0);
        assert_eq!(stats_bad.buf_allocated_bytes(), 0);
        __faber_clif_v1_sermo_close(a, h_bad);

        // Multi-part, single-part, and empty Reply::Strs copy directly into one exact-sized ArenaBuf<u8>.
        for parts in [
            vec!["alpha".to_owned(), "-".to_owned(), "omega".to_owned()],
            vec!["solo".to_owned()],
            vec![],
        ] {
            let expected: Vec<u8> = parts.iter().flat_map(|p| p.as_bytes()).copied().collect();
            let h_strs = __faber_clif_v1_sermo_open(a, "runtime:echo".as_ptr(), 12);
            set_test_strs_reply(h_strs, parts);
            let before_strs = arena.alloc_stats();
            let out_strs =
                __faber_clif_v1_sermo_materialize_packed_bytes(a, h_strs, std::ptr::null_mut());
            let stats_strs = arena.alloc_stats().delta_since(before_strs);
            assert_eq!(__faber_clif_v1_sermo_failed(a, h_strs), 0);
            assert_eq!(read_bytes(out_strs), expected);
            assert_eq!(stats_strs.buf_allocated_bytes(), expected.len());
            assert_eq!(stats_strs.buf_live_bytes(), expected.len());
            assert_eq!(stats_strs.buf_superseded_bytes, 0);
            assert_eq!(stats_strs.buf_reallocations, 0);
            __faber_clif_v1_sermo_close(a, h_strs);
        }
    }
}

#[test]
fn packed_byte_list_get_and_set_oob_trap() {
    const CHILD: &str = "FABER_PACKED_OOB_CHILD";
    if let Ok(kind) = std::env::var(CHILD) {
        let arena = Arena::new();
        let a = std::ptr::from_ref(&arena);
        let list = make_bytes(a, &[1, 2]);
        unsafe {
            match kind.as_str() {
                "get_hi" => {
                    let _ = __faber_clif_v1_packed_byte_list_get(a, list, 2);
                }
                "get_neg" => {
                    let _ = __faber_clif_v1_packed_byte_list_get(a, list, -1);
                }
                "set_hi" => __faber_clif_v1_packed_byte_list_set(a, list, 2, 9),
                _ => panic!("unknown child case {kind}"),
            }
        }
        panic!("out-of-bounds packed byte-list operation returned");
    }
    for (kind, expected) in [
        ("get_hi", "out of bounds"),
        ("get_neg", "negative"),
        ("set_hi", "out of bounds"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "packed_byte_list::packed_byte_list_test::packed_byte_list_get_and_set_oob_trap",
            ])
            .env(CHILD, kind)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "{kind}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{kind}: {output:?}"
        );
    }
}

#[test]
fn packed_byte_list_unused_tag_constant_matches_contract() {
    assert_eq!(TAG_OPT, 10);
    assert_eq!(TAG_PACKED_BYTES, 33);
}

#[test]
fn packed_byte_list_four_byte_helpers_reject_overflow_and_preserve_order() {
    let arena = Arena::new();
    let mul_overflow = usize::MAX / 4 + 1;
    let isize_overflow = (isize::MAX as usize) / 4 + 1;
    for bad in [mul_overflow, isize_overflow] {
        assert!(
            super::packed_byte_list_from_four_byte_words(&arena, bad, false, std::iter::empty())
                .is_none()
        );
        assert!(super::packed_byte_list_zeroed_four_byte(&arena, bad).is_none());
    }

    // Short iterator must clamp length to written bytes rather than exposing uninitialized memory.
    let short = super::packed_byte_list_from_four_byte_words(
        &arena,
        4,
        false,
        [0x0403_0201_u32].into_iter(),
    )
    .expect("short iter");
    assert_eq!(read_bytes(short), vec![1, 2, 3, 4]);

    let words = [0x0102_0304_u32, 0xdead_beef_u32];
    let le = super::packed_byte_list_from_u32_bytes(&arena, &words, false).expect("u32 le");
    let be = super::packed_byte_list_from_u32_bytes(&arena, &words, true).expect("u32 be");
    assert_eq!(read_bytes(le), vec![4, 3, 2, 1, 0xef, 0xbe, 0xad, 0xde]);
    assert_eq!(read_bytes(be), vec![1, 2, 3, 4, 0xde, 0xad, 0xbe, 0xef]);

    let signed = [i32::MIN, -1];
    let i_le = super::packed_byte_list_from_i32_bytes(&arena, &signed, false).expect("i32 le");
    let i_be = super::packed_byte_list_from_i32_bytes(&arena, &signed, true).expect("i32 be");
    assert_eq!(
        read_bytes(i_le),
        vec![0, 0, 0, 0x80, 0xff, 0xff, 0xff, 0xff]
    );
    assert_eq!(
        read_bytes(i_be),
        vec![0x80, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]
    );

    let zeros = super::packed_byte_list_zeroed_four_byte(&arena, 3).expect("zeroed");
    assert_eq!(read_bytes(zeros), vec![0; 12]);
    assert_eq!(unsafe { (*zeros).items.capacity }, 12);

    let empty = super::packed_byte_list_zeroed_four_byte(&arena, 0).expect("empty zeroed");
    assert!(read_bytes(empty).is_empty());
    assert_eq!(unsafe { (*empty).items.capacity }, 0);
}
