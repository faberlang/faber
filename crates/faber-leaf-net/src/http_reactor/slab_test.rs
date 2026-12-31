use super::*;
use std::time::{Duration, Instant};

#[test]
fn slab_insert_reuse_token_pack_and_generation_wrap() {
    let mut slab = Slab::new();
    let k1 = slab.insert("a").unwrap();
    let k2 = slab.insert("b").unwrap();
    assert_eq!(slab.len(), 2);
    assert_eq!(SlabKey::unpack_token(k2.pack_token()), k2);

    assert_eq!(slab.remove(k1), Some("a"));
    assert_eq!(slab.get(k1), None);
    assert_eq!(slab.remove(k1), None);

    let k3 = slab.insert("c").unwrap();
    assert_eq!(k3.index, k1.index);
    assert_eq!(k3.generation, k1.generation.wrapping_add(1));
    assert_eq!(slab.get(k1), None);
    assert_eq!(slab.get(k3), Some(&"c"));

    // Explicit generation wraparound check: u32::MAX -> 0.
    assert!(slab.set_slot_generation(k3, u32::MAX));
    let max_key = SlabKey {
        index: k3.index,
        generation: u32::MAX,
    };
    assert_eq!(slab.remove(max_key), Some("c"));
    let wrapped = slab.insert("d").unwrap();
    assert_eq!(wrapped.index, k3.index);
    assert_eq!(wrapped.generation, 0);
    assert_eq!(slab.get(max_key), None);
    assert_eq!(slab.get(wrapped), Some(&"d"));

    let count = slab.iter_mut().count();
    assert_eq!(count, 2);
}

#[test]
fn deadline_heap_cancel_reschedule_and_expiry() {
    let base = Instant::now();
    let mut heap = DeadlineHeap::new();

    heap.schedule(1, TimerKind::ReadHeader, base + Duration::from_millis(50));
    heap.schedule(2, TimerKind::Idle, base + Duration::from_millis(100));
    // Reschedule token 1 later; stale 50ms entry must be ignored.
    heap.schedule(1, TimerKind::ReadHeader, base + Duration::from_millis(200));
    // Cancel token 2.
    heap.cancel(2, TimerKind::Idle);

    assert_eq!(heap.len(), 1);
    assert_eq!(
        heap.next_deadline(),
        Some(base + Duration::from_millis(200))
    );
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(150)),
        Vec::new()
    );
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(200)),
        vec![(1, TimerKind::ReadHeader)]
    );
    assert!(heap.is_empty());
    assert_eq!(heap.next_deadline(), None);
}

#[test]
fn byte_queue_consumes_compacts_and_shrinks_when_drained() {
    let mut q = ByteQueue::new();
    let big = vec![0x42u8; IDLE_SHRINK_THRESHOLD * 2];
    q.push_slice(&big);
    assert!(q.capacity() > IDLE_SHRINK_THRESHOLD);
    q.consume(10_000);
    assert_eq!(q.len(), big.len() - 10_000);
    q.consume(q.len());
    assert!(q.is_empty());
    assert_eq!(q.capacity(), 0);

    // Partial drain past half compacts in place without losing unread bytes.
    q.push_slice(&vec![0xAAu8; 10_000]);
    q.push_slice(b"tail");
    q.consume(9_000);
    assert_eq!(q.len(), 1_004);
    assert!(q.readable().ends_with(b"tail"));

    let mut raw = Vec::with_capacity(IDLE_SHRINK_THRESHOLD + 128);
    shrink_idle_buf(&mut raw, IDLE_SHRINK_THRESHOLD);
    assert_eq!(raw.capacity(), 0);
}
