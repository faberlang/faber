use super::rounded_float_integer;
use crate::arena::Arena;

#[test]
fn inf_from_float_nonfinite_status_and_reset() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let result = super::__faber_clif_v1_inf_from_float(arena_ptr, value, 3);
        assert!(result.is_null(), "{value}");
        assert_eq!(
            crate::numeric::__faber_clif_v1_parse_status(arena_ptr),
            7,
            "{value}"
        );
    }
    let result = super::__faber_clif_v1_inf_from_float(arena_ptr, -2.9, 3);
    assert!(!result.is_null());
    assert_eq!(crate::numeric::__faber_clif_v1_parse_status(arena_ptr), 0);
    assert_eq!(unsafe { super::text(result) }, "-2");
}

/// Run `iterations` of `acc = acc + step`, materializing the `int` step as a
/// pooled handle and releasing it after the arithmetic read it, as the
/// lowering does. Returns the final value and the arena's allocation count.
fn accumulating_loop(iterations: usize, arena: &Arena) -> (String, usize, usize, usize) {
    let arena_ptr = std::ptr::from_ref(arena);
    let mut acc = super::__faber_clif_v1_inf_int(arena_ptr, 0);
    let mut text = String::new();
    for _ in 0..iterations {
        let step = super::__faber_clif_v1_inf_int(arena_ptr, 3);
        let next = unsafe { super::__faber_clif_v1_inf_binary(arena_ptr, acc, step, 0) };
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, step) };
        acc = next;
        text = unsafe { super::text(acc) };
    }
    (
        text,
        arena.allocations(),
        arena.used_bytes(),
        arena.idle_inf_slots(),
    )
}

#[test]
fn inf_loop_reclaim_pooled_step_handles_reuse_one_slot_and_drop_node() {
    let short = Arena::new();
    let (text, allocations, used, idle) = accumulating_loop(4, &short);
    assert_eq!(text, "12");
    // The step handle is pooled and released each iteration: one slot and
    // one drop node serve every iteration, so the idle list stays at one.
    assert_eq!(idle, 1);
    let long = Arena::new();
    let (text, long_allocations, long_used, long_idle) = accumulating_loop(2_000, &long);
    assert_eq!(text, "6000");
    // Each iteration still allocates the escaping accumulator result on the
    // root arena (one slot + one node, small inline values): the pooled
    // step adds exactly one slot and node over the whole run, not per
    // iteration. Growth in allocations and bytes is 2 and 2 inline slots
    // per iteration for the accumulator alone.
    assert_eq!(long_idle, 1);
    assert_eq!(
        long_allocations - allocations,
        2 * (2_000 - 4),
        "only the root-arena accumulator is allocated per iteration"
    );
    assert!(
        long_used - used
            <= (2_000 - 4) * (size_of::<super::Magnus>() + size_of::<usize>() * 3 + 32),
        "the retained bytes are the accumulator slot and node only"
    );
}

/// The Fibonacci-shaped loop as the lowering emits it for tracked locals:
/// `next = a + b` (a pooled result holding one reference), release the old
/// `next`, then `a`: release old `a`, retain `b`, then `b`: release old `b`,
/// retain `next`. Returns `next` and the arena's allocation counts.
fn fibonacci_loop(iterations: usize, arena: &Arena) -> (String, usize, usize, usize) {
    let arena_ptr = std::ptr::from_ref(arena);
    let (mut a, mut b, mut next) = (
        super::__faber_clif_v1_inf_int(arena_ptr, 1),
        super::__faber_clif_v1_inf_int(arena_ptr, 1),
        super::__faber_clif_v1_inf_int(arena_ptr, 0),
    );
    for _ in 0..iterations {
        let sum = unsafe { super::__faber_clif_v1_inf_binary(arena_ptr, a, b, 0) };
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, next) };
        next = sum;
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, a) };
        a = b;
        unsafe { super::__faber_clif_v1_inf_retain(arena_ptr, b) };
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, b) };
        b = next;
        unsafe { super::__faber_clif_v1_inf_retain(arena_ptr, next) };
    }
    (
        unsafe { super::text(next) },
        arena.allocations(),
        arena.used_bytes(),
        arena.idle_inf_slots(),
    )
}

#[test]
fn inf_loop_reclaim_tracked_fibonacci_loop_keeps_slots_and_bytes_bounded() {
    let short = Arena::new();
    let (text, allocations, used, idle) = fibonacci_loop(30, &short);
    assert_eq!(text, "2178309");
    let long = Arena::new();
    let (text, long_allocations, long_used, long_idle) = fibonacci_loop(2_000, &long);
    assert_eq!(text.len(), 419, "the 2002nd Fibonacci number");
    // Three locals share at most three handles: every overwritten handle
    // whose last reference is gone frees its slot for the next result, so
    // slots, drop nodes and bump bytes stop growing after the first iterations.
    assert_eq!(
        long_idle, idle,
        "the idle list does not grow: {long_idle} vs {idle}"
    );
    assert!(
        long_allocations <= allocations + 4,
        "allocations {allocations} -> {long_allocations} track the live set, not iterations"
    );
    let slot = size_of::<super::Magnus>() + size_of::<usize>() * 3 + 32;
    assert!(
        long_used <= used + 4 * slot,
        "retained bytes {} -> {} are a few slots",
        used,
        long_used
    );
    drop(long);
}

#[test]
fn inf_loop_reclaim_retain_and_release_leave_root_and_shared_handles_valid() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    // A root handle (a float conversion) has no count: retains and releases are no-ops.
    let root = super::__faber_clif_v1_inf_from_float(arena_ptr, 5.0, 3);
    assert_eq!(unsafe { super::text(root) }, "5");
    let shared = unsafe { super::__faber_clif_v1_inf_binary(arena_ptr, root, root, 2) };
    assert_eq!(unsafe { super::text(shared) }, "25");
    for _ in 0..3 {
        unsafe { super::__faber_clif_v1_inf_retain(arena_ptr, shared) };
    }
    for _ in 0..3 {
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, shared) };
    }
    assert_eq!(
        unsafe { super::text(shared) },
        "25",
        "three copies still hold it"
    );
    // A root handle released as an untracked copy would be is untouched.
    unsafe { super::__faber_clif_v1_inf_release(arena_ptr, root) };
    assert_eq!(unsafe { super::text(root) }, "5");
    assert_eq!(arena.idle_inf_slots(), 0);
    // The last reference frees the slot exactly once.
    unsafe { super::__faber_clif_v1_inf_release(arena_ptr, shared) };
    assert_eq!(arena.idle_inf_slots(), 1);
    unsafe { super::__faber_clif_v1_inf_release(arena_ptr, shared) };
    assert_eq!(
        arena.idle_inf_slots(),
        1,
        "a released handle is not freed twice"
    );
    drop(arena);
}

#[test]
fn inf_loop_reclaim_keeps_root_handles_and_unreleased_pooled_aliases_valid() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    let root = unsafe {
        super::__faber_clif_v1_inf_binary(
            arena_ptr,
            super::__faber_clif_v1_inf_int(arena_ptr, 40),
            super::__faber_clif_v1_inf_int(arena_ptr, 2),
            0,
        )
    };
    let kept = super::__faber_clif_v1_inf_int(arena_ptr, 7);
    let alias = kept;
    // Releasing other pooled handles, and reusing their slots, leaves
    // the root handle and the unreleased alias untouched.
    for index in 0..500 {
        let step = super::__faber_clif_v1_inf_int(arena_ptr, index);
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, step) };
    }
    assert_eq!(unsafe { super::text(root) }, "42");
    assert_eq!(unsafe { super::text(alias) }, "7");
    assert_eq!(unsafe { super::text(kept) }, "7");
    let after = unsafe { super::__faber_clif_v1_inf_binary(arena_ptr, root, alias, 0) };
    assert_eq!(unsafe { super::text(after) }, "49");
    drop(arena);
}

#[test]
fn inf_loop_reclaim_reused_pooled_slots_drop_exactly_once_at_teardown() {
    let arena = Arena::new();
    let arena_ptr = std::ptr::from_ref(&arena);
    for index in 0..1_000_i64 {
        let big = super::__faber_clif_v1_inf_wide(arena_ptr, index, -1);
        assert_eq!(
            unsafe { super::text(big) },
            (-1_i128 << 64 | index as u128 as i128).to_string()
        );
        unsafe { super::__faber_clif_v1_inf_release(arena_ptr, big) };
    }
    // One slot and one drop node served the thousand heap-owning values.
    assert_eq!(arena.allocations(), 2);
    drop(arena);
}

#[test]
fn unsigned_open_data_unboxes_to_exact_inf() {
    let arena = crate::test_arena_ptr();
    for (bits, expected) in [
        (0_u64, "0"),
        (i64::MAX as u64, "9223372036854775807"),
        (1_u64 << 63, "9223372036854775808"),
        (u64::MAX, "18446744073709551615"),
    ] {
        let boxed = unsafe {
            crate::dynamic::__faber_clif_v1_dyn_box(arena, crate::TAG_U64, bits.cast_signed())
        };
        let value = unsafe { super::__faber_clif_v1_inf_unbox(arena, boxed) };
        assert!(!value.is_null());
        assert_eq!(unsafe { super::text(value) }, expected);
    }
    let wrong = unsafe { crate::dynamic::__faber_clif_v1_dyn_box(arena, crate::TAG_BOOL, 1) };
    assert!(unsafe { super::__faber_clif_v1_inf_unbox(arena, wrong) }.is_null());
}

#[test]
fn float_to_inf_rounding_modes_match_signed_ties_and_fractions() {
    assert_eq!(rounded_float_integer(-2.5, 0), Some(-3.0));
    assert_eq!(rounded_float_integer(-2.5, 1), Some(-2.0));
    assert_eq!(rounded_float_integer(-2.5, 2), Some(-2.0));
    assert_eq!(rounded_float_integer(-2.5, 3), Some(-2.0));
    assert_eq!(rounded_float_integer(3.5, 2), Some(4.0));
    assert_eq!(rounded_float_integer(4.5, 2), Some(4.0));
    assert_eq!(rounded_float_integer(f64::INFINITY, 2), None);
}
