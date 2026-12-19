//! Unit tests for the private packed byte-list runtime carrier (#241).

use crate::arena::Arena;
use crate::packed_byte_list::{
    __faber_clif_v1_packed_byte_list_get, __faber_clif_v1_packed_byte_list_new,
    __faber_clif_v1_packed_byte_list_push, PackedByteList,
};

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
    // SAFETY: `list` was just allocated in `arena`.
    assert_eq!(unsafe { (*list).items.len() }, 0);
    assert_eq!(unsafe { (*list).items.capacity() }, 0);

    unsafe {
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 0);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 127);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 128);
        __faber_clif_v1_packed_byte_list_push(arena_ptr, list, 255);
        assert_eq!((*list).items.len(), 4);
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
        let byte = (i % 256) as u8;
        unsafe { __faber_clif_v1_packed_byte_list_push(arena_ptr, list, byte) };
    }
    let stats = arena.alloc_stats().delta_since(before);
    // Growth sequence: 0 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 1024 -> 2048.
    assert_eq!(unsafe { (*list).items.len() }, 1500);
    assert_eq!(unsafe { (*list).items.capacity() }, 2048);
    assert_eq!(stats.non_buf_requested_bytes(), 24);
    assert_eq!(stats.buf_live_bytes(), 2048);
    assert_eq!(stats.buf_superseded_bytes, 2044);
    assert_eq!(stats.requested_bytes, 24 + 2044 + 2048);
    assert_eq!(std::mem::size_of::<PackedByteList>(), 24);

    for i in 0..1500_i64 {
        let got = unsafe { __faber_clif_v1_packed_byte_list_get(arena_ptr, list, i) };
        assert_eq!(got, i % 256);
    }
}
