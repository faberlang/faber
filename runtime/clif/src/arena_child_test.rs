//! Runtime proofs for the root-context active arena, pooled child-arena
//! lifecycle, reset semantics, root routing, `owns_ptr`, and test counters.

use super::{
    Arena, CHILD_POOL_CAP, CHILD_WARM_CAP_BYTES, CHUNK_DATA, LIST_BUF_CLASSES, arena_detach_active,
    arena_enter_child, arena_ref, arena_release_child,
};
use crate::inf::{__faber_clif_v1_inf_int, __faber_clif_v1_inf_release};
use crate::list::{__faber_clif_v1_list_push, list_new_from};
use crate::rational::{__faber_clif_v1_rational_new, __faber_clif_v1_rational_release};
use crate::tensor::{__faber_clif_v1_tensor_create, __faber_clif_v1_tensor_get, allocator, host};
use crate::text::{__faber_clif_v1_text_chars, __faber_clif_v1_text_len};
use crate::values::{TAG_FLOAT, TAG_INT};
use crate::{__faber_clif_v1_set_display_tokens, with_tokens};
use std::cell::RefCell;
use std::rc::Rc;

struct DropRecorder {
    id: usize,
    log: Rc<RefCell<Vec<usize>>>,
}

impl Drop for DropRecorder {
    fn drop(&mut self) {
        self.log.borrow_mut().push(self.id);
    }
}

#[test]
fn warm_pool_reuse_has_zero_os_churn_under_1mib() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let before = root.alloc_stats();

    // First activation fills 64K + 128K + 256K + 512K = 960 KiB <= 1 MiB.
    let prev1 = arena_enter_child(root_ptr);
    assert!(prev1.is_null());
    let child1_ptr = root.active.get();
    for _ in 0..14 {
        let ptr = arena_ref(root_ptr).alloc_raw(60 * 1024, 16);
        assert!(!ptr.is_null());
    }
    let stats_active1 = unsafe { &*child1_ptr }.alloc_stats();
    assert!(stats_active1.chunk_capacity_bytes <= CHILD_WARM_CAP_BYTES);
    let chunks_after_first = stats_active1.chunk_count;
    let cap_after_first = stats_active1.chunk_capacity_bytes;

    let detached1 = arena_detach_active(root_ptr, prev1);
    assert_eq!(detached1, child1_ptr);
    assert!(root.active.get().is_null());
    arena_release_child(root_ptr, detached1);

    // Second activation reuses the exact same pooled child and warm chunks.
    let prev2 = arena_enter_child(root_ptr);
    assert!(prev2.is_null());
    let child2_ptr = root.active.get();
    assert_eq!(child2_ptr, child1_ptr);
    for _ in 0..14 {
        let ptr = arena_ref(root_ptr).alloc_raw(60 * 1024, 16);
        assert!(!ptr.is_null());
    }
    let stats_active2 = unsafe { &*child2_ptr }.alloc_stats();
    assert_eq!(stats_active2.chunk_count, chunks_after_first);
    assert_eq!(stats_active2.chunk_capacity_bytes, cap_after_first);

    let detached2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, detached2);

    let delta = root.alloc_stats().delta_since(before);
    assert_eq!(delta.allocations, 0);
    assert_eq!(delta.requested_bytes, 0);
    assert_eq!(delta.committed_bytes, 0);
    assert_eq!(delta.chunk_count, 0);
    assert_eq!(delta.chunk_capacity_bytes, 0);
    assert_eq!(delta.child_arena_enters, 2);
    assert_eq!(delta.child_arena_pool_hits, 1);
    assert_eq!(delta.child_overflow_chunks_freed, 0);
    assert_eq!(delta.child_allocations, 28);
    assert_eq!(delta.child_requested_bytes, 28 * 60 * 1024);
    assert!(delta.child_peak_committed_bytes >= 14 * 60 * 1024);
}

#[test]
fn overflow_chunks_above_1mib_are_freed_on_reset() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Grow across multiple chunks past 1 MiB.
    let prev = arena_enter_child(root_ptr);
    let child_ptr = root.active.get();
    for _ in 0..4 {
        arena_ref(root_ptr).alloc_raw(512 * 1024, 16);
    }
    let before_release = unsafe { &*child_ptr }.alloc_stats();
    assert!(before_release.chunk_capacity_bytes > CHILD_WARM_CAP_BYTES);

    let detached = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, detached);

    let after_release = root.alloc_stats();
    assert!(after_release.child_overflow_chunks_freed > 0);
    assert!(after_release.child_peak_committed_bytes >= 2 * 1024 * 1024);

    // Re-enter to inspect retained warm capacity.
    let prev2 = arena_enter_child(root_ptr);
    let reused_ptr = root.active.get();
    assert_eq!(reused_ptr, child_ptr);
    let after_trim = unsafe { &*reused_ptr }.alloc_stats();
    assert!(after_trim.chunk_capacity_bytes <= CHILD_WARM_CAP_BYTES);
    assert_eq!(after_trim.committed_bytes, 0);
    assert_eq!(after_trim.allocations, 0);

    // Single chunk larger than 1 MiB is freed completely on reset.
    arena_ref(root_ptr).alloc_raw(CHILD_WARM_CAP_BYTES + CHUNK_DATA, 16);
    let freed_before = root.alloc_stats().child_overflow_chunks_freed;
    let detached2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, detached2);
    assert!(root.alloc_stats().child_overflow_chunks_freed > freed_before);
}

#[test]
fn nested_child_scopes_route_and_restore_correctly() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    let root_p0 = root.alloc_raw(32, 8);
    assert!(root.owns_ptr(root_p0));

    let prev1 = arena_enter_child(root_ptr);
    assert!(prev1.is_null());
    let child1_ptr = root.active.get();
    let child1 = unsafe { &*child1_ptr };
    let c1_p0 = arena_ref(root_ptr).alloc_raw(64, 8);
    assert!(child1.owns_ptr(c1_p0));
    assert!(!root.owns_ptr(c1_p0));

    let prev2 = arena_enter_child(root_ptr);
    assert_eq!(prev2, child1_ptr);
    let child2_ptr = root.active.get();
    assert_ne!(child2_ptr, child1_ptr);
    let child2 = unsafe { &*child2_ptr };
    let c2_p0 = arena_ref(root_ptr).alloc_raw(64, 8);
    assert!(child2.owns_ptr(c2_p0));
    assert!(!child1.owns_ptr(c2_p0));
    assert!(!root.owns_ptr(c2_p0));

    // Detach child2 before releasing: allocations now go into child1 while
    // child2's pointer remains live for promotion.
    let detached2 = arena_detach_active(root_ptr, prev2);
    assert_eq!(detached2, child2_ptr);
    assert_eq!(root.active.get(), child1_ptr);
    let c1_p1 = arena_ref(root_ptr).alloc_raw(64, 8);
    assert!(child1.owns_ptr(c1_p1));
    assert!(child2.owns_ptr(c2_p0));
    assert!(!root.owns_ptr(c1_p1));

    arena_release_child(root_ptr, detached2);
    assert!(!unsafe { &*detached2 }.owns_ptr(c2_p0));

    // Detach child1 back to root.
    let detached1 = arena_detach_active(root_ptr, prev1);
    assert_eq!(detached1, child1_ptr);
    assert!(root.active.get().is_null());
    let root_p1 = arena_ref(root_ptr).alloc_raw(32, 8);
    assert!(root.owns_ptr(root_p1));
    assert!(!child1.owns_ptr(root_p1));

    arena_release_child(root_ptr, detached1);
    assert!(!unsafe { &*detached1 }.owns_ptr(c1_p0));
    assert!(root.owns_ptr(root_p0));
    assert!(root.owns_ptr(root_p1));

    let stats = root.alloc_stats();
    assert_eq!(stats.child_arena_enters, 2);
    assert_eq!(stats.child_arena_pool_hits, 0);
    assert_eq!(stats.child_allocations, 3);
    assert_eq!(stats.child_requested_bytes, 192);
    assert_eq!(stats.allocations, 2);
    assert_eq!(stats.requested_bytes, 64);
}

#[test]
fn child_reset_runs_drops_newest_first() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let log = Rc::new(RefCell::new(Vec::new()));

    let prev = arena_enter_child(root_ptr);
    for id in 1..=4 {
        root.put_drop(DropRecorder {
            id,
            log: Rc::clone(&log),
        });
    }
    assert!(log.borrow().is_empty());

    let child = arena_detach_active(root_ptr, prev);
    assert!(log.borrow().is_empty());

    arena_release_child(root_ptr, child);
    assert_eq!(*log.borrow(), vec![4, 3, 2, 1]);

    // Reuse must not re-run previously executed destructors.
    log.borrow_mut().clear();
    let prev2 = arena_enter_child(root_ptr);
    let child2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, child2);
    assert!(log.borrow().is_empty());
}

#[test]
fn display_tokens_and_tensor_host_route_to_root_while_child_is_active() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    unsafe {
        __faber_clif_v1_set_display_tokens(
            root_ptr,
            b"verum".as_ptr(),
            5,
            b"falsum".as_ptr(),
            6,
            b"nihil".as_ptr(),
            5,
            b"par".as_ptr(),
            3,
        );
    }

    let prev = arena_enter_child(root_ptr);
    let child_ptr = root.active.get();
    let child = unsafe { &*child_ptr };

    // Display tokens stay on root even while a child arena is active.
    with_tokens(root_ptr, |tokens| {
        assert_eq!(tokens.true_, "verum");
        assert_eq!(tokens.false_, "falsum");
        assert_eq!(tokens.none, "nihil");
        assert_eq!(tokens.tuple, "par");
    });

    // First TensorHost creation and RegionAllocator allocation while child is
    // active must land on root, not on the transient child arena.
    let shape = list_new_from(root_ptr, &[(TAG_INT, 4)]);
    let handle = unsafe { __faber_clif_v1_tensor_create(root_ptr, TAG_FLOAT, 0, shape, 1) };
    let host_ptr = unsafe { std::ptr::from_mut(host(root_ptr)) }.cast::<u8>();
    assert!(root.owns_ptr(host_ptr));
    assert!(!child.owns_ptr(host_ptr));

    let alloc = unsafe { allocator(root_ptr) };
    let _tensor_buf = {
        let mut v: allocator_api2::vec::Vec<u64, _> = allocator_api2::vec::Vec::new_in(alloc);
        v.extend(0..64);
        assert!(root.owns_ptr(v.as_ptr().cast::<u8>()));
        assert!(!child.owns_ptr(v.as_ptr().cast::<u8>()));
        v
    };

    // Release child and confirm the tensor created during the child scope stays live.
    let detached = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, detached);

    let idx = list_new_from(root_ptr, &[(TAG_INT, 0)]);
    let val = unsafe { __faber_clif_v1_tensor_get(root_ptr, handle, idx) };
    assert_eq!(val, 0);
}

#[test]
fn child_reset_clears_all_address_keyed_caches_and_free_lists() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Build a >64 B inline text literal `[len][bytes]` on the stack for text_meta.
    let payload = b"abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz0123456789";
    let mut inline_buf = Vec::with_capacity(8 + payload.len());
    inline_buf.extend_from_slice(&(payload.len() as i64).to_ne_bytes());
    inline_buf.extend_from_slice(payload);
    let literal_ptr = inline_buf.as_ptr();

    let prev = arena_enter_child(root_ptr);
    let child_ptr = root.active.get();
    let child = unsafe { &*child_ptr };

    // Populate list_buf_live and list_buf_free.
    let list = list_new_from(root_ptr, &[]);
    for i in 0..32_i64 {
        unsafe { __faber_clif_v1_list_push(root_ptr, list, TAG_INT, i) };
    }
    assert!(!child.list_buf_live.borrow().is_empty());

    // Populate inf_refs and inf_free.
    let n = __faber_clif_v1_inf_int(root_ptr, 123);
    let d = __faber_clif_v1_inf_int(root_ptr, 45);
    assert_eq!(child.inf_refs.borrow().len(), 2);

    // Populate rational_refs and rational_free.
    let rat = unsafe { __faber_clif_v1_rational_new(root_ptr, n, d) };
    assert_eq!(child.rational_refs.borrow().len(), 1);
    unsafe {
        __faber_clif_v1_rational_release(root_ptr, rat);
        __faber_clif_v1_inf_release(root_ptr, n);
        __faber_clif_v1_inf_release(root_ptr, d);
    }
    assert_eq!(child.inf_free.borrow().len(), 2);
    assert_eq!(child.rational_free.borrow().len(), 1);

    // Populate text_meta and text_char_lists.
    let len = unsafe { __faber_clif_v1_text_len(root_ptr, literal_ptr) };
    assert_eq!(len, payload.len() as i64);
    assert_eq!(child.text_meta.borrow().len(), 1);
    let _chars = unsafe { __faber_clif_v1_text_chars(root_ptr, literal_ptr) };
    assert_eq!(child.text_char_lists.borrow().len(), 1);

    // Root caches remain completely untouched.
    assert!(root.list_buf_live.borrow().is_empty());
    assert!(root.inf_refs.borrow().is_empty());
    assert!(root.inf_free.borrow().is_empty());
    assert!(root.rational_refs.borrow().is_empty());
    assert!(root.rational_free.borrow().is_empty());
    assert!(root.text_meta.borrow().is_empty());
    assert!(root.text_char_lists.borrow().is_empty());

    // Reset and re-enter the exact same child arena.
    let detached = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, detached);

    let prev2 = arena_enter_child(root_ptr);
    assert_eq!(root.active.get(), child_ptr);
    let reused = unsafe { &*root.active.get() };
    assert!(reused.list_buf_live.borrow().is_empty());
    assert_eq!(
        unsafe { *reused.list_buf_free.get() },
        [std::ptr::null_mut(); LIST_BUF_CLASSES]
    );
    assert!(reused.inf_free.borrow().is_empty());
    assert!(reused.inf_refs.borrow().is_empty());
    assert!(reused.rational_free.borrow().is_empty());
    assert!(reused.rational_refs.borrow().is_empty());
    assert!(reused.text_meta.borrow().is_empty());
    assert!(reused.text_char_lists.borrow().is_empty());

    // Fresh operations on reused child allocate cleanly without stale entries.
    let len2 = unsafe { __faber_clif_v1_text_len(root_ptr, literal_ptr) };
    assert_eq!(len2, payload.len() as i64);
    assert_eq!(reused.text_meta.borrow().len(), 1);

    let detached2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, detached2);
}

#[test]
fn owns_ptr_distinguishes_root_child_external_and_reset_memory() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let stack_byte = 7_u8;

    assert!(!root.owns_ptr(std::ptr::null()));
    assert!(!root.owns_ptr(&raw const stack_byte));

    let root_alloc = root.alloc_raw(48, 8);
    assert!(root.owns_ptr(root_alloc));
    assert!(root.owns_ptr(unsafe { root_alloc.add(47) }));

    let prev = arena_enter_child(root_ptr);
    let child_ptr = root.active.get();
    let child = unsafe { &*child_ptr };
    let child_alloc = arena_ref(root_ptr).alloc_raw(48, 8);

    // `owns_ptr` never consults `active_arena()`.
    assert!(child.owns_ptr(child_alloc));
    assert!(child.owns_ptr(unsafe { child_alloc.add(47) }));
    assert!(!root.owns_ptr(child_alloc));
    assert!(!child.owns_ptr(root_alloc));
    assert!(!child.owns_ptr(&raw const stack_byte));

    let detached = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, detached);
    // After reset, `used = 0` so the stale address is no longer reported owned.
    assert!(!unsafe { &*detached }.owns_ptr(child_alloc));
    assert!(root.owns_ptr(root_alloc));
}

#[test]
fn child_pool_is_capped_and_drops_excess_children() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let total = CHILD_POOL_CAP + 3;
    let mut prevs = Vec::with_capacity(total);
    let mut drops = Rc::new(RefCell::new(Vec::new()));

    // Enter `total` nested scopes simultaneously so all must allocate distinct children.
    for id in 0..total {
        let prev = arena_enter_child(root_ptr);
        root.put_drop(DropRecorder {
            id,
            log: Rc::clone(&drops),
        });
        prevs.push(prev);
    }

    // Release all `total` scopes; at most `CHILD_POOL_CAP` are retained.
    while let Some(prev) = prevs.pop() {
        let child = arena_detach_active(root_ptr, prev);
        arena_release_child(root_ptr, child);
    }
    assert_eq!(root.child_pool.borrow().len(), CHILD_POOL_CAP);
    assert_eq!(drops.borrow().len(), total);
    assert_eq!(root.alloc_stats().child_arena_enters, total);
    assert_eq!(root.alloc_stats().child_arena_pool_hits, 0);

    // Re-entering `CHILD_POOL_CAP` times hits the pool every time.
    drops = Rc::new(RefCell::new(Vec::new()));
    for _ in 0..CHILD_POOL_CAP {
        let prev = arena_enter_child(root_ptr);
        prevs.push(prev);
    }
    while let Some(prev) = prevs.pop() {
        let child = arena_detach_active(root_ptr, prev);
        arena_release_child(root_ptr, child);
    }
    assert_eq!(root.alloc_stats().child_arena_pool_hits, CHILD_POOL_CAP);
    assert!(drops.borrow().is_empty());
}

#[test]
fn arena_drop_reclaims_un_detached_active_children_and_runs_drop_nodes_lifo() {
    let log = Rc::new(RefCell::new(Vec::new()));
    let sermo_handle = Rc::new(RefCell::new(0_i64));
    let route = b"tempus:nunc";

    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let root = Arena::new();
        let root_ptr = &raw const root;

        root.put_drop(DropRecorder {
            id: 1,
            log: Rc::clone(&log),
        });

        // First active child arena (outer), never detached before unwind.
        let _prev1 = arena_enter_child(root_ptr);
        root.put_drop(DropRecorder {
            id: 2,
            log: Rc::clone(&log),
        });
        let h = unsafe {
            crate::sermo::__faber_clif_v1_sermo_open(root_ptr, route.as_ptr(), route.len() as i64)
        };
        assert!(h > 0);
        *sermo_handle.borrow_mut() = h;

        // Second active child arena (inner), never detached before unwind.
        let _prev2 = arena_enter_child(root_ptr);
        root.put_drop(DropRecorder {
            id: 3,
            log: Rc::clone(&log),
        });

        // Third child arena detached for promotion, never released before unwind.
        let prev3 = arena_enter_child(root_ptr);
        root.put_drop(DropRecorder {
            id: 4,
            log: Rc::clone(&log),
        });
        let _detached = arena_detach_active(root_ptr, prev3);

        // Simulate a panic unwinding out of the active scope before detach/release.
        panic!("simulated unwind across active child arenas");
    }));
    assert!(unwind.is_err());

    // Dropping root during unwind must reclaim every active/detached child LIFO
    // (4 -> 3 -> 2 -> sermo tombstone -> 1).
    assert_eq!(*log.borrow(), vec![4, 3, 2, 1]);
    let check_root = Arena::new();
    let h = *sermo_handle.borrow();
    assert!(h > 0);
    assert_eq!(
        crate::sermo::__faber_clif_v1_sermo_failed(&raw const check_root, h),
        1
    );
}

#[test]
fn disqualify_list_buf_removes_parent_and_outer_child_buffers_while_child_is_active() {
    let root = Arena::new();
    let root_ptr = &raw const root;

    // Allocate a recyclable list buffer on root.
    let (root_buf, _) = root.alloc_list_buf_slot(4);
    root.register_list_buf(root_buf.cast(), 4);
    assert_eq!(root.list_buf_live.borrow().len(), 1);

    // Enter outer child and register a recyclable list buffer there.
    let prev1 = arena_enter_child(root_ptr);
    let outer_child_ptr = root.active.get();
    let outer_child = unsafe { &*outer_child_ptr };
    let (outer_buf, _) = root.alloc_list_buf_slot(4);
    root.register_list_buf(outer_buf.cast(), 4);
    assert_eq!(outer_child.list_buf_live.borrow().len(), 1);

    // Enter inner child and register a recyclable list buffer there.
    let prev2 = arena_enter_child(root_ptr);
    let inner_child_ptr = root.active.get();
    let inner_child = unsafe { &*inner_child_ptr };
    let (inner_buf, _) = root.alloc_list_buf_slot(4);
    root.register_list_buf(inner_buf.cast(), 4);
    assert_eq!(inner_child.list_buf_live.borrow().len(), 1);

    // Null and untracked pointers remain safe no-ops.
    let stack_byte = 0_u8;
    root.disqualify_list_buf(std::ptr::null_mut());
    root.disqualify_list_buf((&raw const stack_byte).cast_mut());
    assert_eq!(root.list_buf_live.borrow().len(), 1);
    assert_eq!(outer_child.list_buf_live.borrow().len(), 1);
    assert_eq!(inner_child.list_buf_live.borrow().len(), 1);

    // Disqualifying root-owned buffer while inner child is active removes it from root.
    root.disqualify_list_buf(root_buf.cast());
    assert!(root.list_buf_live.borrow().is_empty());
    assert_eq!(outer_child.list_buf_live.borrow().len(), 1);
    assert_eq!(inner_child.list_buf_live.borrow().len(), 1);

    // Disqualifying outer-child buffer while inner child is active removes it from outer child.
    root.disqualify_list_buf(outer_buf.cast());
    assert!(outer_child.list_buf_live.borrow().is_empty());
    assert_eq!(inner_child.list_buf_live.borrow().len(), 1);

    // Disqualifying inner-child buffer removes it from inner child.
    root.disqualify_list_buf(inner_buf.cast());
    assert!(inner_child.list_buf_live.borrow().is_empty());

    let detached2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, detached2);
    let detached1 = arena_detach_active(root_ptr, prev1);
    arena_release_child(root_ptr, detached1);
}
