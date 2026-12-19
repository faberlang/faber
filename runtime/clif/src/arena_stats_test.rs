//! Tests for test-only `ArenaAllocStats` accounting across `ArenaBuf`,
//! ordinary records, and 1,024-integer list growth.

use super::{Arena, ArenaBuf};
use crate::list::{__faber_clif_v1_list_new, __faber_clif_v1_list_push};
use crate::text::text_new;
use crate::values::{__faber_clif_v1_record_new, __faber_clif_v1_record_set, TAG_INT};

#[test]
fn arena_buf_stats_track_initial_superseded_and_growth_bytes() {
    let arena = Arena::new();
    let before = arena.alloc_stats();
    assert_eq!(before.allocations, 0);
    assert_eq!(before.requested_bytes, 0);
    assert_eq!(before.committed_bytes, 0);
    assert_eq!(before.chunk_count, 0);

    let mut buf: ArenaBuf<u64> = ArenaBuf::new();
    // Empty buffer performs no arena allocation.
    assert_eq!(arena.alloc_stats(), before);

    // 1st push: 0 -> 4 (initial 32 B)
    buf.push(&raw const arena, 1);
    let after_init = arena.alloc_stats().delta_since(before);
    assert_eq!(after_init.allocations, 1);
    assert_eq!(after_init.buf_initial_bytes, 4 * size_of::<u64>());
    assert_eq!(after_init.buf_superseded_bytes, 0);
    assert_eq!(after_init.buf_growth_bytes, 0);
    assert_eq!(after_init.buf_reallocations, 0);
    assert_eq!(after_init.buf_live_bytes(), 4 * size_of::<u64>());

    // 5th push: 4 -> 8 (supersedes 32 B, allocates 64 B)
    for i in 1..5_u64 {
        buf.push(&raw const arena, i + 1);
    }
    let after_grow = arena.alloc_stats().delta_since(before);
    assert_eq!(after_grow.allocations, 2);
    assert_eq!(after_grow.buf_initial_bytes, 4 * size_of::<u64>());
    assert_eq!(after_grow.buf_superseded_bytes, 4 * size_of::<u64>());
    assert_eq!(after_grow.buf_growth_bytes, 8 * size_of::<u64>());
    assert_eq!(after_grow.buf_reallocations, 1);
    assert_eq!(after_grow.buf_live_bytes(), 8 * size_of::<u64>());
    assert_eq!(after_grow.requested_bytes, (4 + 8) * size_of::<u64>());
    assert_eq!(after_grow.non_buf_requested_bytes(), 0);
    assert!(after_grow.committed_bytes >= after_grow.requested_bytes);
    assert_eq!(after_grow.chunk_count, 1);

    // Direct `with_capacity` counts as initial buffer bytes, never growth.
    let before_direct = arena.alloc_stats();
    let _direct: ArenaBuf<u64> = ArenaBuf::with_capacity(&raw const arena, 6);
    let direct_delta = arena.alloc_stats().delta_since(before_direct);
    assert_eq!(direct_delta.allocations, 1);
    assert_eq!(direct_delta.buf_initial_bytes, 6 * size_of::<u64>());
    assert_eq!(direct_delta.buf_growth_bytes, 0);
    assert_eq!(direct_delta.buf_superseded_bytes, 0);
    assert_eq!(direct_delta.buf_reallocations, 0);
}

#[test]
fn record_and_list_1024_baseline_stats_report_buffer_churn() {
    let arena = Arena::new();
    let arena_ptr = &raw const arena;
    let rec_name = text_new(arena_ptr, b"Pair");
    let field_a = text_new(arena_ptr, b"a");
    let field_b = text_new(arena_ptr, b"b");

    let before_record = arena.alloc_stats();
    // SAFETY: `arena_ptr` and interned text handles live for the entire test.
    let record = unsafe { __faber_clif_v1_record_new(arena_ptr, rec_name, 0) };
    unsafe {
        __faber_clif_v1_record_set(arena_ptr, record, 0, field_a, TAG_INT, 10);
        __faber_clif_v1_record_set(arena_ptr, record, 1, field_b, TAG_INT, 32);
    }
    let rec_stats = arena.alloc_stats().delta_since(before_record);
    assert!(rec_stats.committed_bytes >= rec_stats.requested_bytes);
    assert_eq!(
        rec_stats.buf_live_bytes(),
        rec_stats.buf_allocated_bytes() - rec_stats.buf_superseded_bytes
    );
    assert_eq!(
        rec_stats.non_buf_requested_bytes() + rec_stats.buf_allocated_bytes(),
        rec_stats.requested_bytes
    );
    // Current ordinary record layout allocates header + fields(1) + display_order(4) + fields(2).
    assert_eq!(rec_stats.allocations, 4);
    assert_eq!(rec_stats.buf_reallocations, 1);
    assert_eq!(rec_stats.buf_superseded_bytes, 24);
    assert_eq!(rec_stats.buf_growth_bytes, 48);

    let before_list = arena.alloc_stats();
    let list = __faber_clif_v1_list_new(arena_ptr);
    for i in 0..1024_i64 {
        // SAFETY: `list` is live in `arena_ptr`.
        unsafe { __faber_clif_v1_list_push(arena_ptr, list, TAG_INT, i) };
    }
    let list_stats = arena.alloc_stats().delta_since(before_list);
    assert!(list_stats.committed_bytes >= list_stats.requested_bytes);
    assert_eq!(
        list_stats.buf_live_bytes(),
        list_stats.buf_allocated_bytes() - list_stats.buf_superseded_bytes
    );
    assert_eq!(
        list_stats.non_buf_requested_bytes() + list_stats.buf_allocated_bytes(),
        list_stats.requested_bytes
    );
    // Current doubling sequence: 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256 -> 512 -> 1024 (16 B/cell).
    // On a cold arena, all 8 displaced buffers (1020 * 16 = 16,320 B) are recycled into the
    // pool rather than abandoned, while the final 1,024-cell buffer stays live.
    assert_eq!(list_stats.allocations, 10);
    assert_eq!(list_stats.buf_initial_bytes, 4 * 16);
    assert_eq!(list_stats.buf_superseded_bytes, 0);
    assert_eq!(list_stats.buf_growth_bytes, 2040 * 16);
    assert_eq!(list_stats.list_buf_recycled_count, 8);
    assert_eq!(list_stats.list_buf_recycled_bytes, 1020 * 16);
    assert_eq!(list_stats.list_buf_reused_count, 0);
    assert_eq!(list_stats.list_buf_reused_bytes, 0);
    assert_eq!(list_stats.list_buf_idle_bytes(), 1020 * 16);
    assert_eq!(list_stats.list_buf_live_count, 1);
    assert_eq!(list_stats.list_buf_live_bytes, 1024 * 16);
    assert_eq!(list_stats.buf_live_bytes(), 2044 * 16);
    assert_eq!(
        list_stats.buf_live_bytes() - list_stats.list_buf_idle_bytes(),
        1024 * 16
    );
    assert_eq!(list_stats.buf_reallocations, 8);
    assert_eq!(list_stats.non_buf_requested_bytes(), 48);

    // A second 1,024-int list reuses all 8 displaced growth buffers from the pool and only
    // bump-allocates a new header (48 B) and its own retained final buffer (16,384 B).
    let before_second = arena.alloc_stats();
    let second = __faber_clif_v1_list_new(arena_ptr);
    for i in 0..1024_i64 {
        // SAFETY: `second` is live in `arena_ptr`.
        unsafe { __faber_clif_v1_list_push(arena_ptr, second, TAG_INT, i) };
    }
    let second_stats = arena.alloc_stats().delta_since(before_second);
    assert_eq!(second_stats.allocations, 2);
    assert_eq!(second_stats.requested_bytes, 48 + 1024 * 16);
    assert_eq!(second_stats.buf_initial_bytes, 0);
    assert_eq!(second_stats.buf_growth_bytes, 1024 * 16);
    assert_eq!(second_stats.buf_superseded_bytes, 0);
    assert_eq!(second_stats.buf_reallocations, 8);
    assert_eq!(second_stats.list_buf_recycled_count, 8);
    assert_eq!(second_stats.list_buf_recycled_bytes, 1020 * 16);
    assert_eq!(second_stats.list_buf_reused_count, 8);
    assert_eq!(second_stats.list_buf_reused_bytes, 1020 * 16);
    assert_eq!(second_stats.list_buf_idle_bytes(), 0);
    assert_eq!(second_stats.list_buf_live_count, 1);
    assert_eq!(second_stats.list_buf_live_bytes, 1024 * 16);
}
