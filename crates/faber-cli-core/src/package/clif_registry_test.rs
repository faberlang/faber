//! Lifetime of bridged tensors: handles, roots, pins, and the root stack.

use std::cell::RefCell;
use std::rc::Rc;

use radix_mir_values::dense::{DenseKind, DenseStorage};
use radix_mir_values::value::TensorValue;

use super::*;

fn tensor() -> Tensor {
    Rc::new(RefCell::new(TensorValue::empty()))
}

fn materialized_u8_tensor(bytes: usize) -> Tensor {
    let value =
        TensorValue::try_contiguous_typed(DenseStorage::U8(vec![0; bytes]), vec![bytes as i64])
            .expect("u8 tensor");
    Rc::new(RefCell::new(value))
}

fn deferred_f32_tensor(bytes: usize) -> Tensor {
    assert_eq!(bytes % size_of::<f32>(), 0);
    let len = bytes / size_of::<f32>();
    let value = TensorValue::try_contiguous_typed(
        DenseStorage::fresh_zeros(DenseKind::F32, len),
        vec![len as i64],
    )
    .expect("deferred f32 tensor");
    Rc::new(RefCell::new(value))
}

fn deferred_f32_vec4_tensor(bytes: usize) -> Tensor {
    let lanes: u8 = 4;
    let vec_bytes = usize::from(lanes) * size_of::<f32>();
    assert_eq!(bytes % vec_bytes, 0);
    let len = bytes / vec_bytes;
    let value = TensorValue::try_contiguous_typed(
        DenseStorage::fresh_zeros_vector(DenseKind::F32, lanes, len),
        vec![len as i64],
    )
    .expect("deferred f32 vector tensor");
    Rc::new(RefCell::new(value))
}

fn pin_small_survivors(registry: &mut TensorRegistry, count: usize) -> Vec<Tensor> {
    let keep = (0..count).map(|_| tensor()).collect::<Vec<_>>();
    for held in &keep {
        let handle = registry.handle(held);
        assert!(registry.pin(handle));
    }
    registry.collect([]);
    assert_eq!(registry.survivors, count);
    assert!(!registry.collection_due());
    keep
}

#[test]
fn a_tensor_keeps_one_handle_while_it_is_registered() {
    let mut registry = TensorRegistry::new();
    let held = tensor();
    let handle = registry.handle(&held);
    assert_ne!(handle, 0, "zero names no tensor");
    assert_eq!(registry.handle(&held), handle);
    assert!(Rc::ptr_eq(
        &registry.get(handle).expect("registered"),
        &held
    ));
    assert_eq!(
        registry.stats().created,
        1,
        "the second crossing registered nothing"
    );
}

#[test]
fn a_collection_frees_what_no_root_names_and_keeps_the_rest() {
    let mut registry = TensorRegistry::new();
    let named = tensor();
    let dropped = tensor();
    let kept = registry.handle(&named);
    let freed = registry.handle(&dropped);
    registry.collect([kept]);
    assert!(registry.get(kept).is_some(), "a rooted tensor survives");
    assert!(registry.get(freed).is_none(), "an unrooted tensor is freed");
    assert_eq!(registry.stats().live, 1);
    assert_eq!(registry.stats().freed, 1);
}

#[test]
fn freeing_drops_the_registrys_reference() {
    let mut registry = TensorRegistry::new();
    let held = tensor();
    let weak = Rc::downgrade(&held);
    registry.handle(&held);
    drop(held);
    assert!(
        weak.upgrade().is_some(),
        "the registry holds it until a collection"
    );
    registry.collect([]);
    assert!(
        weak.upgrade().is_none(),
        "once the program drops its last reference, nothing else keeps the tensor alive"
    );
}

#[test]
fn a_pinned_tensor_outlives_every_collection() {
    let mut registry = TensorRegistry::new();
    let held = tensor();
    let handle = registry.handle(&held);
    assert!(registry.pin(handle));
    registry.collect([]);
    assert!(registry.get(handle).is_some());
    assert!(
        registry.pin(0),
        "pinning the empty handle is a no-op, not a failure"
    );
    assert!(
        !registry.pin(handle + (1 << 32)),
        "a handle of another generation is refused"
    );
}

#[test]
fn a_handle_never_resolves_to_the_tensor_that_reuses_its_slot() {
    let mut registry = TensorRegistry::new();
    let first = tensor();
    let old = registry.handle(&first);
    registry.collect([]);
    let second = tensor();
    let new = registry.handle(&second);
    assert_ne!(old, new, "the reused slot has a new generation");
    assert!(registry.get(old).is_none(), "the old handle stays dead");
    assert!(Rc::ptr_eq(&registry.get(new).expect("registered"), &second));
    // A stale word in a frame must not keep the new tensor alive either.
    registry.collect([old]);
    assert!(registry.get(new).is_none());
}

#[test]
fn a_slot_at_the_generation_limit_is_retired_instead_of_reused() {
    let mut registry = TensorRegistry::new();
    let first = tensor();
    let handle = registry.handle(&first);
    let index = unpack(handle).expect("registry handle").0;
    registry.entries[index].generation = MAX_HANDLE_GENERATION;
    let old = pack(index, MAX_HANDLE_GENERATION);

    registry.collect([]);

    assert!(
        !registry.free.contains(&index),
        "the exhausted slot is retired"
    );
    assert!(registry.get(old).is_none(), "the old handle stays dead");
    let second = tensor();
    let new = registry.handle(&second);
    assert_ne!(unpack(new).expect("new handle").0, index);
    assert!(Rc::ptr_eq(&registry.get(new).expect("registered"), &second));
}

#[test]
fn a_slot_below_the_generation_limit_is_reused_with_a_decodable_handle() {
    let mut registry = TensorRegistry::new();
    let first = tensor();
    let old = registry.handle(&first);
    let index = unpack(old).expect("registry handle").0;
    registry.entries[index].generation = MAX_HANDLE_GENERATION - 1;

    registry.collect([]);

    assert!(registry.free.contains(&index));
    let second = tensor();
    let new = registry.handle(&second);
    assert_eq!(
        unpack(new),
        Some((index, MAX_HANDLE_GENERATION)),
        "the last packable generation is still issued"
    );
    assert!(registry.get(old).is_none());
    assert!(Rc::ptr_eq(&registry.get(new).expect("registered"), &second));
}

#[test]
fn roots_that_name_no_tensor_are_ignored() {
    let mut registry = TensorRegistry::new();
    let held = tensor();
    let handle = registry.handle(&held);
    registry.collect([0, -1, i64::MAX, handle + 1_000]);
    assert!(registry.get(handle).is_none());
}

#[test]
fn collection_follows_the_registrations_it_pays_for() {
    let mut registry = TensorRegistry::new();
    let keep = (0..200).map(|_| tensor()).collect::<Vec<_>>();
    let handles = keep
        .iter()
        .map(|held| registry.handle(held))
        .collect::<Vec<_>>();
    assert!(registry.collection_due());
    registry.collect(handles.iter().copied());
    assert!(!registry.collection_due(), "nothing was registered since");
    for _ in 0..199 {
        registry.handle(&tensor());
    }
    assert!(
        !registry.collection_due(),
        "fewer registrations than survivors"
    );
    registry.handle(&tensor());
    assert!(
        registry.collection_due(),
        "as many registrations as survivors"
    );
}

#[test]
fn a_long_loop_holds_a_bounded_number_of_tensors() {
    let mut registry = TensorRegistry::new();
    let mut stack = RootStack::new();
    let frame = stack.enter(3).expect("frame");
    // A host loop that keeps the last three tensors it made, in three slots.
    for step in 0..50_000usize {
        if registry.collection_due() {
            registry.collect(stack.words());
        }
        let made = tensor();
        let handle = registry.handle(&made);
        // SAFETY: `frame` has three words.
        unsafe { frame.add(step % 3).write(handle) };
    }
    let stats = registry.stats();
    assert_eq!(stats.created, 50_000);
    assert!(
        stats.peak <= 70,
        "a loop holding three tensors peaked at {} registered",
        stats.peak
    );
    assert!(stats.freed >= 49_000, "freed only {}", stats.freed);
}

#[test]
fn frames_open_zeroed_close_with_their_callees_and_report_their_words() {
    let mut stack = RootStack::new();
    let outer = stack.enter(2).expect("outer frame");
    // SAFETY: two words.
    unsafe {
        outer.write(7);
        outer.add(1).write(9);
    }
    let inner = stack.enter(3).expect("inner frame");
    assert_eq!(stack.words().collect::<Vec<_>>(), [7, 9, 0, 0, 0]);
    // SAFETY: three words.
    unsafe { inner.write(11) };
    // An interior address is not a frame base and must not discard published roots.
    let interior = unsafe { outer.add(1) };
    stack.leave(interior);
    assert_eq!(stack.words().collect::<Vec<_>>(), [7, 9, 11, 0, 0]);
    stack.leave(inner);
    assert_eq!(stack.words().collect::<Vec<_>>(), [7, 9]);
    // A frame reopened over a closed one starts zeroed, not with the callee's stale words.
    let again = stack.enter(3).expect("frame again");
    assert_eq!(stack.words().collect::<Vec<_>>(), [7, 9, 0, 0, 0]);
    // Closing the caller closes anything a callee left open.
    stack.leave(outer);
    assert_eq!(stack.words().count(), 0);
    let _ = again;
}

#[test]
fn the_root_stack_refuses_a_frame_it_cannot_hold() {
    let mut stack = RootStack::new();
    assert!(stack.enter(ROOT_WORDS + 1).is_none());
    assert!(stack.enter(ROOT_WORDS).is_some());
    assert!(stack.enter(1).is_none());
}

#[test]
fn large_unrooted_tensors_trigger_collection_before_survivor_count() {
    let mut registry = TensorRegistry::new();
    let _pinned = pin_small_survivors(&mut registry, 200);
    let half = (COLLECT_BYTES_FLOOR / 2) as usize;

    let first = materialized_u8_tensor(half);
    let first_handle = registry.handle(&first);
    assert!(
        !registry.collection_due(),
        "128 MiB is still below the byte threshold"
    );

    let second = materialized_u8_tensor(half);
    let second_handle = registry.handle(&second);
    assert!(
        registry.collection_due(),
        "256 MiB triggers collection well before 200 registrations"
    );

    registry.collect([]);
    assert!(
        !registry.collection_due(),
        "byte accumulator resets after collection"
    );
    assert!(registry.get(first_handle).is_none());
    assert!(registry.get(second_handle).is_none());
    assert_eq!(registry.stats().live, 200);
    assert_eq!(registry.stats().freed, 2);
}

#[test]
fn deferred_zero_tensors_count_toward_byte_threshold() {
    let mut registry = TensorRegistry::new();
    let _pinned = pin_small_survivors(&mut registry, 200);
    let half = (COLLECT_BYTES_FLOOR / 2) as usize;

    let first = deferred_f32_tensor(half);
    assert_eq!(first.borrow().data.backing_bytes(), 0);
    let first_handle = registry.handle(&first);
    assert!(!registry.collection_due());

    let second = deferred_f32_tensor(half);
    assert_eq!(second.borrow().data.backing_bytes(), 0);
    let second_handle = registry.handle(&second);
    assert!(
        registry.collection_due(),
        "deferred-zero logical bytes must trigger collection"
    );

    registry.collect([]);
    assert!(!registry.collection_due());
    assert!(registry.get(first_handle).is_none());
    assert!(registry.get(second_handle).is_none());
    assert_eq!(registry.stats().live, 200);
    assert_eq!(registry.stats().freed, 2);
}

#[test]
fn deferred_vector_zero_tensors_count_toward_byte_threshold() {
    let mut registry = TensorRegistry::new();
    let _pinned = pin_small_survivors(&mut registry, 200);
    let half = (COLLECT_BYTES_FLOOR / 2) as usize;

    let first = deferred_f32_vec4_tensor(half);
    assert_eq!(first.borrow().data.backing_bytes(), 0);
    assert_eq!(first.borrow().data.deferred_logical_bytes(), Some(half));
    let first_handle = registry.handle(&first);
    assert!(first.borrow().data.is_deferred_zeros());
    assert!(!registry.collection_due());

    let second = deferred_f32_vec4_tensor(half);
    assert_eq!(second.borrow().data.backing_bytes(), 0);
    assert_eq!(second.borrow().data.deferred_logical_bytes(), Some(half));
    let second_handle = registry.handle(&second);
    assert!(second.borrow().data.is_deferred_zeros());
    assert!(
        registry.collection_due(),
        "deferred-zero vector logical bytes must trigger collection"
    );

    registry.collect([]);
    assert!(!registry.collection_due());
    assert!(registry.get(first_handle).is_none());
    assert!(registry.get(second_handle).is_none());
    assert_eq!(registry.stats().live, 200);
    assert_eq!(registry.stats().freed, 2);
}

#[test]
fn small_tensors_below_byte_threshold_keep_handle_count_cadence() {
    let mut registry = TensorRegistry::new();
    let _pinned = pin_small_survivors(&mut registry, 200);
    for _ in 0..199 {
        registry.handle(&materialized_u8_tensor(1024));
    }
    assert!(
        !registry.collection_due(),
        "200 KiB across 199 handles stays below both thresholds"
    );
    registry.handle(&materialized_u8_tensor(1024));
    assert!(
        registry.collection_due(),
        "200th handle still triggers handle-count collection"
    );
}

#[test]
fn live_large_tensors_do_not_thrash_after_collection() {
    let mut registry = TensorRegistry::new();
    let third = 100 * 1024 * 1024;
    let keep = (0..3)
        .map(|_| deferred_f32_tensor(third))
        .collect::<Vec<_>>();

    let h0 = registry.handle(&keep[0]);
    assert!(registry.pin(h0));
    assert!(!registry.collection_due());

    let h1 = registry.handle(&keep[1]);
    assert!(registry.pin(h1));
    assert!(!registry.collection_due());

    let h2 = registry.handle(&keep[2]);
    assert!(registry.pin(h2));
    assert!(
        registry.collection_due(),
        "300 MiB crosses the 256 MiB threshold"
    );

    registry.collect([]);
    assert!(!registry.collection_due());
    assert_eq!(registry.stats().live, 3);
    assert_eq!(registry.stats().freed, 0);

    let next = deferred_f32_tensor(third);
    let h3 = registry.handle(&next);
    assert!(registry.pin(h3));
    assert!(
        !registry.collection_due(),
        "a single 100 MiB allocation after collection does not re-trigger"
    );
}

#[test]
fn shared_backing_views_are_counted_once_while_live() {
    let mut registry = TensorRegistry::new();
    let _pinned = pin_small_survivors(&mut registry, 200);
    let full = COLLECT_BYTES_FLOOR as usize;
    let base = deferred_f32_tensor(full);
    let base_handle = registry.handle(&base);
    assert!(registry.pin(base_handle));
    assert!(registry.collection_due());
    registry.collect([]);
    assert!(!registry.collection_due());

    let (data, shape) = {
        let borrowed = base.borrow();
        (Arc::clone(&borrowed.data), borrowed.shape.clone())
    };
    let views = (0..100)
        .map(|_| {
            Rc::new(RefCell::new(
                TensorValue::try_contiguous_shared(Arc::clone(&data), shape.clone())
                    .expect("shared view"),
            ))
        })
        .collect::<Vec<_>>();
    for view in &views {
        registry.handle(view);
    }
    assert_eq!(
        registry.registered_bytes_since_collection, 0,
        "zero-copy views of a live backing must not repeatedly charge its byte footprint"
    );
    assert!(!registry.collection_due());
}

#[test]
fn freeing_last_handle_releases_backing_tracking() {
    let mut registry = TensorRegistry::new();
    let full = COLLECT_BYTES_FLOOR as usize;
    let base = deferred_f32_tensor(full);
    let handle = registry.handle(&base);
    let backing = Arc::as_ptr(&base.borrow().data) as usize;
    assert_eq!(registry.backing_counts.get(&backing), Some(&1));

    registry.collect([]);
    assert!(registry.get(handle).is_none());
    assert!(!registry.backing_counts.contains_key(&backing));
}
