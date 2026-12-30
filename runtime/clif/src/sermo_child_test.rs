//! Regression tests for `sermo::Slot::drop` child-arena tombstoning and
//! producer cancellation/joining (#513).

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    __faber_clif_v1_conversation_set_handler_producer, __faber_clif_v1_sermo_close,
    __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_finish, __faber_clif_v1_sermo_id,
    __faber_clif_v1_sermo_open, __faber_clif_v1_sermo_open_handler, __faber_clif_v1_sermo_receive,
    __faber_clif_v1_sermo_route, CONVERSATIONS, Conversation, ConversationTable, HANDLE_INDEX_MASK,
    Slot, slot,
};
use crate::arena::{Arena, arena_detach_active, arena_enter_child, arena_ref, arena_release_child};
use crate::producer::__faber_clif_v1_producer_yield;
use crate::values::TAG_INT;

static PRODUCER_STARTED: AtomicUsize = AtomicUsize::new(0);
static PRODUCER_CANCELLED: AtomicUsize = AtomicUsize::new(0);
static PRODUCER_EXITED: AtomicUsize = AtomicUsize::new(0);

/// Producer body that reads its initial value from the child-arena `env`,
/// yields it, then waits until cancelled by `Slot::drop` on child-arena exit.
unsafe extern "C" fn child_env_producer(env: *mut c_void) -> i64 {
    PRODUCER_STARTED.fetch_add(1, Ordering::AcqRel);
    let seed = unsafe { *(env.cast::<u128>()) } as i64;
    let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), seed) };
    if status == -1 {
        PRODUCER_CANCELLED.fetch_add(1, Ordering::AcqRel);
        PRODUCER_EXITED.fetch_add(1, Ordering::AcqRel);
        return 0;
    }
    let status2 = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), seed + 1) };
    if status2 == -1 {
        PRODUCER_CANCELLED.fetch_add(1, Ordering::AcqRel);
    }
    PRODUCER_EXITED.fetch_add(1, Ordering::AcqRel);
    0
}

fn assert_handle_invalid(root_ptr: *const Arena, handle: i64) {
    {
        let mut table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(slot(&mut table, handle).is_none(), "stale handle resolved");
        assert!(
            slot(&mut table, -handle).is_none(),
            "stale inbound handle resolved"
        );
    }
    assert_eq!(__faber_clif_v1_sermo_failed(root_ptr, handle), 1);
    assert_eq!(__faber_clif_v1_sermo_close(root_ptr, handle), 0);
    assert!(__faber_clif_v1_sermo_receive(root_ptr, handle).is_null());
    let id = __faber_clif_v1_sermo_id(root_ptr, handle);
    assert_eq!(unsafe { crate::text::text_bytes(id) }, b"");
    let route = __faber_clif_v1_sermo_route(root_ptr, handle);
    assert_eq!(unsafe { crate::text::text_bytes(route) }, b"");
}

#[test]
fn child_arena_tombstones_slots_without_dangling_pointers_or_handle_aliasing() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let route = b"tempus:nunc";

    // Open a root-owned conversation that must survive child-arena churn.
    let root_handle =
        unsafe { __faber_clif_v1_sermo_open(root_ptr, route.as_ptr(), route.len() as i64) };
    assert!(root_handle > 0);

    let mut seen_handles = std::collections::HashSet::new();
    seen_handles.insert(root_handle);

    for _ in 0..64 {
        let prev = arena_enter_child(root_ptr);
        let child_handle =
            unsafe { __faber_clif_v1_sermo_open(root_ptr, route.as_ptr(), route.len() as i64) };
        assert!(child_handle > 0);
        assert!(
            seen_handles.insert(child_handle),
            "reused stale handle {child_handle}"
        );

        let slot_addr = {
            let mut table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let open = slot(&mut table, child_handle).expect("live child slot");
            std::ptr::from_mut(open) as usize
        };
        assert!(arena_ref(root_ptr).owns_ptr(slot_addr as *const u8));

        // Release child arena without explicit sermo_close.
        let child = arena_detach_active(root_ptr, prev);
        arena_release_child(root_ptr, child);

        // No dangling pointer to the child slot may remain in CONVERSATIONS.
        {
            let table = CONVERSATIONS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert!(
                table.slots.iter().all(|entry| entry.slot != slot_addr),
                "dangling child slot pointer left in CONVERSATIONS"
            );
            let idx = usize::try_from((child_handle as u64) & HANDLE_INDEX_MASK)
                .expect("index fits usize")
                .checked_sub(1)
                .expect("one-based index");
            let entry = &table.slots[idx];
            assert!(
                entry.slot == 0 || entry.generation != ((child_handle as u64) >> 32) as u32,
                "tombstoned entry still matches stale handle"
            );
        }

        // Overwrite pooled child chunk memory with junk bytes and verify stale handle fails safely.
        let prev_poison = arena_enter_child(root_ptr);
        let junk = arena_ref(root_ptr).alloc_raw(16 * 1024, 16);
        unsafe { std::ptr::write_bytes(junk, 0xDD, 16 * 1024) };
        let poison_child = arena_detach_active(root_ptr, prev_poison);
        arena_release_child(root_ptr, poison_child);

        assert_handle_invalid(root_ptr, child_handle);
        assert_eq!(__faber_clif_v1_sermo_failed(root_ptr, root_handle), 0);
    }

    // All previously issued stale handles remain invalid even after 64 reuse cycles.
    for stale in seen_handles {
        if stale != root_handle {
            assert_handle_invalid(root_ptr, stale);
        }
    }
    assert_eq!(__faber_clif_v1_sermo_close(root_ptr, root_handle), 1);
}

#[test]
fn child_arena_drop_cancels_and_joins_active_handler_producer_before_reset() {
    let root = Arena::new();
    let root_ptr = &raw const root;
    let route = b"fixture:child-producer";
    let started_before = PRODUCER_STARTED.load(Ordering::Acquire);
    let cancelled_before = PRODUCER_CANCELLED.load(Ordering::Acquire);
    let exited_before = PRODUCER_EXITED.load(Ordering::Acquire);

    let prev = arena_enter_child(root_ptr);
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(root_ptr, route.as_ptr(), route.len() as i64) };
    assert!(handle > 0);
    let env_word: [u128; 1] = [42];
    let installed = unsafe {
        __faber_clif_v1_conversation_set_handler_producer(
            root_ptr,
            handle,
            Some(child_env_producer),
            env_word.as_ptr(),
            16,
            -1,
            TAG_INT,
        )
    };
    assert_eq!(installed, 1);

    // Pull one frame so the producer thread is parked inside yield holding child-arena env.
    let frame = __faber_clif_v1_sermo_receive(root_ptr, handle);
    assert!(!frame.is_null());
    assert_eq!(unsafe { (*frame).tag }, TAG_INT);
    assert_eq!(unsafe { (*frame).bits }, 42);

    // Drop the child arena WITHOUT calling sermo_close or sermo_finish.
    let child = arena_detach_active(root_ptr, prev);
    arena_release_child(root_ptr, child);

    // Producer must have observed cancellation AND exited synchronously before return.
    assert_eq!(PRODUCER_STARTED.load(Ordering::Acquire), started_before + 1);
    assert_eq!(
        PRODUCER_CANCELLED.load(Ordering::Acquire),
        cancelled_before + 1
    );
    assert_eq!(PRODUCER_EXITED.load(Ordering::Acquire), exited_before + 1);

    // Overwrite reused child chunk memory and verify stale handle stays invalid.
    let prev_poison = arena_enter_child(root_ptr);
    let junk = arena_ref(root_ptr).alloc_raw(16 * 1024, 16);
    unsafe { std::ptr::write_bytes(junk, 0xEE, 16 * 1024) };
    let poison_child = arena_detach_active(root_ptr, prev_poison);
    arena_release_child(root_ptr, poison_child);

    assert_handle_invalid(root_ptr, handle);

    // Also verify explicit close (never resumed) and inbound finish (resumed)
    // followed by child drop are idempotent.
    let prev2 = arena_enter_child(root_ptr);
    let closed_handle =
        unsafe { __faber_clif_v1_sermo_open_handler(root_ptr, route.as_ptr(), route.len() as i64) };
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                root_ptr,
                closed_handle,
                Some(child_env_producer),
                env_word.as_ptr(),
                16,
                -1,
                TAG_INT,
            )
        },
        1
    );
    assert_eq!(__faber_clif_v1_sermo_close(root_ptr, closed_handle), 1);
    let finished_handle =
        unsafe { __faber_clif_v1_sermo_open_handler(root_ptr, route.as_ptr(), route.len() as i64) };
    assert_eq!(
        unsafe {
            __faber_clif_v1_conversation_set_handler_producer(
                root_ptr,
                finished_handle,
                Some(child_env_producer),
                env_word.as_ptr(),
                16,
                -1,
                TAG_INT,
            )
        },
        1
    );
    let fin_frame = __faber_clif_v1_sermo_receive(root_ptr, finished_handle);
    assert!(!fin_frame.is_null());
    assert_eq!(unsafe { (*fin_frame).bits }, 42);
    let _ = __faber_clif_v1_sermo_finish(root_ptr, -finished_handle);
    let child2 = arena_detach_active(root_ptr, prev2);
    arena_release_child(root_ptr, child2);
    assert_handle_invalid(root_ptr, closed_handle);
    assert_handle_invalid(root_ptr, finished_handle);
    assert_eq!(PRODUCER_STARTED.load(Ordering::Acquire), started_before + 2);
    assert_eq!(
        PRODUCER_CANCELLED.load(Ordering::Acquire),
        cancelled_before + 2
    );
    assert_eq!(PRODUCER_EXITED.load(Ordering::Acquire), exited_before + 2);
}

#[test]
fn conversation_table_reclaims_tombstoned_slots_without_growth_or_cross_reset_clobber() {
    let mut table = ConversationTable::new();
    let arena = Arena::new();
    let mut prev_handle = 0_i64;
    for cycle in 0..100 {
        let ptr = arena.put_drop(Slot::new(Conversation::open("tempus:nunc")));
        let handle = table.register(ptr);
        assert!(handle > 0);
        assert_ne!(handle, prev_handle, "cycle {cycle} reused handle");
        let (generation, index) = unsafe { (*ptr).registered.expect("recorded coordinates") };
        assert!(table.tombstone(generation, index, ptr as usize));
        assert!(slot(&mut table, handle).is_none());
        // Slot vector stays bounded to 1 entry across all 100 reuse cycles.
        assert_eq!(table.slots.len(), 1);
        assert_eq!(table.free, vec![0]);
        prev_handle = handle;
    }

    // Cross-reset tombstone must not clobber a newly registered slot at the same index.
    let old_ptr = arena.put_drop(Slot::new(Conversation::open("tempus:nunc")));
    let _old_handle = table.register(old_ptr);
    let (old_gen, old_idx) = unsafe { (*old_ptr).registered.expect("old coordinates") };
    table.reset();
    let new_ptr = arena.put_drop(Slot::new(Conversation::open("tempus:monotonicum")));
    let new_handle = table.register(new_ptr);
    assert!(!table.tombstone(old_gen, old_idx, old_ptr as usize));
    assert_eq!(
        slot(&mut table, new_handle)
            .expect("new slot must remain live")
            .conversation
            .route(),
        "tempus:monotonicum"
    );
}

#[test]
fn stackless_handler_copies_frame_and_cleans_up_before_child_arena_release() {
    static CANCELLED: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn resume(env: *mut u8, out: *mut i64, cancel: i8) -> i8 {
        let frame = env.cast::<u128>();
        if cancel != 0 {
            CANCELLED.fetch_add(1, Ordering::AcqRel);
            return 0;
        }
        unsafe { *out = *frame as i64 };
        1
    }
    let root = Arena::new();
    let arena = &raw const root;
    let previous = arena_enter_child(arena);
    let route = b"fixture:stackless-child";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let mut env = [42_u128];
    let installed = unsafe {
        super::__faber_clif_v1_conversation_set_handler_stackless(
            arena,
            handle,
            Some(resume),
            env.as_ptr(),
            16,
            -1,
            TAG_INT,
        )
    };
    assert_eq!(installed, 1);
    env[0] = 99;
    assert_eq!(env[0], 99);
    let frame = __faber_clif_v1_sermo_receive(arena, handle);
    assert!(!frame.is_null());
    assert_eq!(unsafe { (*frame).bits }, 42);
    let cancelled = CANCELLED.load(Ordering::Acquire);
    let child = arena_detach_active(arena, previous);
    arena_release_child(arena, child);
    assert_eq!(CANCELLED.load(Ordering::Acquire), cancelled + 1);
    assert_handle_invalid(arena, handle);
}

#[test]
fn stackless_handler_preserves_zero_error_payload() {
    unsafe extern "C" fn fail(_env: *mut u8, out: *mut i64, _cancel: i8) -> i8 {
        unsafe { *out = 0 };
        -1
    }
    let root = Arena::new();
    let arena = &raw const root;
    let route = b"fixture:stackless-error";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let env = [0_u128, 99_u128];
    assert_eq!(
        unsafe {
            super::__faber_clif_v1_conversation_set_handler_stackless(
                arena,
                handle,
                Some(fail),
                env.as_ptr(),
                32,
                16,
                TAG_INT,
            )
        },
        1
    );
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 1);
    assert_eq!(env[1], 99);
    __faber_clif_v1_sermo_close(arena, handle);
}

#[test]
fn stackless_handler_foreign_close_and_release_preserve_owner_frame() {
    unsafe extern "C" fn resume(env: *mut u8, out: *mut i64, cancel: i8) -> i8 {
        if cancel != 0 {
            return 0;
        }
        unsafe { *out = *env.cast::<u128>() as i64 };
        1
    }
    let root = Arena::new();
    let arena = &raw const root;
    let route = b"fixture:owner";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let env = [42_u128];
    assert_eq!(
        unsafe {
            super::__faber_clif_v1_conversation_set_handler_stackless(
                arena,
                handle,
                Some(resume),
                env.as_ptr(),
                16,
                -1,
                TAG_INT,
            )
        },
        1
    );
    std::thread::spawn(move || {
        assert_eq!(__faber_clif_v1_sermo_close(std::ptr::null(), handle), 0);
        super::__faber_clif_v1_sermo_release(std::ptr::null(), handle);
    })
    .join()
    .unwrap();
    let frame = __faber_clif_v1_sermo_receive(arena, handle);
    assert!(!frame.is_null());
    assert_eq!(unsafe { (*frame).bits }, 42);
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
}

#[test]
fn stackless_handler_nonzero_text_error_is_recorded() {
    unsafe extern "C" fn fail(env: *mut u8, out: *mut i64, _: i8) -> i8 {
        unsafe { *out = *env.cast::<u128>() as i64 };
        -1
    }
    let root = Arena::new();
    let arena = &raw const root;
    let route = b"fixture:text-error";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let text = crate::text_new(arena, b"failure");
    let env = [text as u128, 0];
    assert_eq!(
        unsafe {
            super::__faber_clif_v1_conversation_set_handler_stackless(
                arena,
                handle,
                Some(fail),
                env.as_ptr(),
                32,
                16,
                TAG_INT,
            )
        },
        1
    );
    assert!(__faber_clif_v1_sermo_receive(arena, handle).is_null());
    let message = super::__faber_clif_v1_sermo_fault_message(arena, handle);
    assert_eq!(unsafe { crate::text::text_bytes(message) }, b"failure");
    __faber_clif_v1_sermo_close(arena, handle);
}

#[test]
fn stackless_handler_survives_foreign_registry_resets() {
    const CHILD_FLAG: &str = "FABER_SERMO_RESET_ISOLATED_CHILD";
    if std::env::var_os(CHILD_FLAG).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sermo::sermo_child_test::stackless_handler_survives_foreign_registry_resets",
                "--nocapture",
            ])
            .env(CHILD_FLAG, "1")
            .output()
            .expect("run isolated conversation reset test");
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "isolated test failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    unsafe extern "C" fn resume(env: *mut u8, out: *mut i64, cancel: i8) -> i8 {
        if cancel != 0 {
            return 0;
        }
        unsafe { *out = *env.cast::<u128>() as i64 };
        1
    }
    let root = Arena::new();
    let arena = &raw const root;
    let route = b"fixture:foreign-reset";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let env = [42_u128];
    assert_eq!(
        unsafe {
            super::__faber_clif_v1_conversation_set_handler_stackless(
                arena,
                handle,
                Some(resume),
                env.as_ptr(),
                16,
                -1,
                TAG_INT,
            )
        },
        1
    );
    let first = __faber_clif_v1_sermo_receive(arena, handle);
    assert_eq!(unsafe { (*first).bits }, 42);
    std::thread::spawn(move || {
        super::reset_conversations();
        crate::producer::reset_producers();
        let other_arena = Arena::new();
        let other_ptr = &raw const other_arena;
        let route = b"fixture:after-reset";
        let other = unsafe {
            __faber_clif_v1_sermo_open_handler(other_ptr, route.as_ptr(), route.len() as i64)
        };
        assert_ne!(other, handle);
        assert_eq!(__faber_clif_v1_sermo_close(other_ptr, other), 1);
    })
    .join()
    .unwrap();
    let next = __faber_clif_v1_sermo_receive(arena, handle);
    assert!(!next.is_null());
    assert_eq!(unsafe { (*next).bits }, 42);
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
}

#[test]
fn handler_replacement_updates_thread_owner_in_both_directions() {
    unsafe extern "C" fn resume(_: *mut u8, _: *mut i64, _: i8) -> i8 {
        0
    }
    let root = Arena::new();
    let arena = &raw const root;
    let route = b"fixture:replacement-owner";
    let handle =
        unsafe { __faber_clif_v1_sermo_open_handler(arena, route.as_ptr(), route.len() as i64) };
    let env = [42_u128];
    let install_stackless = || unsafe {
        super::__faber_clif_v1_conversation_set_handler_stackless(
            arena,
            handle,
            Some(resume),
            env.as_ptr(),
            16,
            -1,
            TAG_INT,
        )
    };
    let install_threaded = || unsafe {
        __faber_clif_v1_conversation_set_handler_producer(
            arena,
            handle,
            Some(child_env_producer),
            env.as_ptr(),
            16,
            -1,
            TAG_INT,
        )
    };
    let owner = || {
        let table = CONVERSATIONS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = ((handle as u64 & HANDLE_INDEX_MASK) - 1) as usize;
        table.slots[index].owner
    };
    assert_eq!(install_stackless(), 1);
    assert_eq!(owner(), Some(std::thread::current().id()));
    assert_eq!(install_threaded(), 1);
    assert_eq!(owner(), None);
    assert_eq!(install_stackless(), 1);
    assert_eq!(owner(), Some(std::thread::current().id()));
    assert_eq!(__faber_clif_v1_sermo_close(arena, handle), 1);
}
