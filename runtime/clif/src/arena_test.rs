use super::Arena;
use std::sync::atomic::{AtomicUsize, Ordering};

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Counted;

impl Drop for Counted {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn arena_drops_owned_values_once() {
    DROPS.store(0, Ordering::SeqCst);
    let arena = Arena::new();
    arena.put(Counted);
    drop(arena);
    assert_eq!(DROPS.load(Ordering::SeqCst), 1);
}

#[test]
fn arena_copy_values_add_no_drop_obligation() {
    let arena = Arena::new();
    arena.put(42_u64);
    // SAFETY: test uses the arena exclusively and observes its drop list.
    assert!(unsafe { *arena.drops.get() }.is_null());
}

#[test]
fn arena_drops_inf_bignum_payload() {
    let arena = Arena::new();
    let handle = crate::inf::__faber_clif_v1_inf_wide(&raw const arena, 0, 1);
    // This value requires Magnus' owned digit storage, released by the
    // arena's registered drop obligation.
    assert_eq!(unsafe { crate::inf::text(handle) }, "18446744073709551616");
    drop(arena);
}
