use super::*;
use std::time::Duration;

/// Domain-defined generational key unrelated to HTTP tokens or slabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct DomainKey {
    slot: u32,
    generation: u16,
}

impl DomainKey {
    const fn new(slot: u32, generation: u16) -> Self {
        Self { slot, generation }
    }
}

/// Domain-defined timer categories unrelated to HTTP timer kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum DomainKind {
    Escalate,
    Reap,
    Flush,
}

#[test]
fn empty_waits_and_idle_operations() {
    let base = Instant::now();
    let mut heap: DeadlineHeap<DomainKey, DomainKind> = DeadlineHeap::default();

    assert!(heap.is_empty());
    assert_eq!(heap.len(), 0);
    assert_eq!(heap.heap_len(), 0);
    assert_eq!(heap.stale_len(), 0);
    assert_eq!(heap.next_deadline(), None);
    assert_eq!(heap.pop_expired(base), Vec::new());
    assert_eq!(
        heap.pop_expired(base + Duration::from_secs(3600)),
        Vec::new()
    );
    assert!(!heap.cancel(DomainKey::new(1, 0), DomainKind::Reap));
    assert_eq!(heap.heap_len(), 0);
}

#[test]
fn equal_deadlines_and_deterministic_ordering() {
    let base = Instant::now();
    let mut heap = DeadlineHeap::new();

    let t1 = base + Duration::from_millis(25);
    let t2 = base + Duration::from_millis(50);
    let t3 = base + Duration::from_millis(75);

    let k1 = DomainKey::new(1, 0);
    let k2 = DomainKey::new(2, 0);
    let k2_next = DomainKey::new(2, 1);

    // Insert intentionally out of order with shared deadlines.
    heap.schedule(k2_next, DomainKind::Escalate, t1);
    heap.schedule(k2, DomainKind::Flush, t1);
    heap.schedule(k2, DomainKind::Escalate, t1);
    heap.schedule(k1, DomainKind::Reap, t1);
    heap.schedule(k1, DomainKind::Escalate, t1);
    heap.schedule(k1, DomainKind::Flush, t2);
    heap.schedule(k2, DomainKind::Reap, t3);

    assert_eq!(heap.len(), 7);
    assert_eq!(heap.next_deadline(), Some(t1));
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(24)),
        Vec::new()
    );

    // Equal deadlines expire in strict (key, kind) order.
    assert_eq!(
        heap.pop_expired(t1),
        vec![
            (k1, DomainKind::Escalate),
            (k1, DomainKind::Reap),
            (k2, DomainKind::Escalate),
            (k2, DomainKind::Flush),
            (k2_next, DomainKind::Escalate),
        ]
    );

    assert_eq!(heap.len(), 2);
    assert_eq!(heap.next_deadline(), Some(t2));
    assert_eq!(heap.pop_expired(t2), vec![(k1, DomainKind::Flush)]);
    assert_eq!(heap.next_deadline(), Some(t3));
    assert_eq!(heap.pop_expired(t3), vec![(k2, DomainKind::Reap)]);
    assert!(heap.is_empty());
    assert_eq!(heap.heap_len(), 0);
    assert_eq!(heap.next_deadline(), None);
}

#[test]
fn cancel_reuse_and_stale_entry_rejection() {
    let base = Instant::now();
    let mut heap = DeadlineHeap::new();
    let k1 = DomainKey::new(7, 1);
    let k2 = DomainKey::new(7, 2);

    // Schedule, cancel, and reschedule the exact same (key, kind) later.
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(10));
    assert!(heap.cancel(k1, DomainKind::Escalate));
    assert!(!heap.cancel(k1, DomainKind::Escalate));
    assert!(heap.is_empty());
    assert_eq!(heap.heap_len(), 0);

    // Replace with earlier deadline, then same deadline, then later deadline.
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(50));
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(20));
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(20));
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(80));
    heap.schedule(k2, DomainKind::Reap, base + Duration::from_millis(40));

    assert_eq!(heap.len(), 2);
    assert_eq!(heap.next_deadline(), Some(base + Duration::from_millis(40)));
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(40)),
        vec![(k2, DomainKind::Reap)]
    );

    // Stale 20ms and 50ms entries for k1 must not fire before the live 80ms deadline.
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(79)),
        Vec::new()
    );
    assert_eq!(heap.next_deadline(), Some(base + Duration::from_millis(80)));

    // Popping the final live entry also clears any stale entries behind it.
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(150));
    heap.schedule(k1, DomainKind::Escalate, base + Duration::from_millis(90));
    assert_eq!(
        heap.pop_expired(base + Duration::from_millis(90)),
        vec![(k1, DomainKind::Escalate)]
    );
    assert!(heap.is_empty());
    assert_eq!(heap.heap_len(), 0);
}

#[test]
fn reschedule_storm_and_repeated_cancel_storage_bounds() {
    let base = Instant::now();
    let mut heap = DeadlineHeap::new();
    let key = DomainKey::new(42, 3);

    // 1. Reschedule storm on a single active key (20,000 replacements).
    let mut max_heap_len_storm = 0usize;
    let mut max_heap_cap_storm = 0usize;
    let mut max_schedule_ns = 0u128;
    for i in 1..=20_000u64 {
        let t0 = Instant::now();
        heap.schedule(key, DomainKind::Flush, base + Duration::from_millis(i));
        let elapsed = t0.elapsed().as_nanos();
        if elapsed > max_schedule_ns {
            max_schedule_ns = elapsed;
        }
        assert!(heap.heap_len() <= COMPACT_FLOOR);
        max_heap_len_storm = max_heap_len_storm.max(heap.heap_len());
        max_heap_cap_storm = max_heap_cap_storm.max(heap.heap_capacity());
    }
    assert_eq!(heap.len(), 1);
    let storm_final_heap_len = heap.heap_len();
    let storm_final_stale = heap.stale_len();
    // Stale entries sit strictly before the live deadline (i = 20_000).
    let storm_next_pops = heap.heap_len();
    assert_eq!(
        heap.next_deadline(),
        Some(base + Duration::from_millis(20_000))
    );
    let storm_pops_performed = storm_next_pops - heap.heap_len();
    assert_eq!(heap.heap_len(), 1);
    assert!(heap.cancel(key, DomainKind::Flush));
    assert_eq!(heap.heap_len(), 0);

    // 2. Repeated full-cancel rounds (20 rounds x 2,500 keys).
    let mut max_heap_len_cancel_round = 0usize;
    let mut max_after_round_heap_cap = 0usize;
    let mut max_cancel_ns = 0u128;
    for round in 0..20u16 {
        for slot in 0..2_500u32 {
            heap.schedule(
                DomainKey::new(slot, round),
                DomainKind::Reap,
                base + Duration::from_millis(u64::from(slot) + 1),
            );
            max_heap_len_cancel_round = max_heap_len_cancel_round.max(heap.heap_len());
        }
        for slot in 0..2_500u32 {
            let t0 = Instant::now();
            assert!(heap.cancel(DomainKey::new(slot, round), DomainKind::Reap));
            let elapsed = t0.elapsed().as_nanos();
            if elapsed > max_cancel_ns {
                max_cancel_ns = elapsed;
            }
            let bound = heap.len().saturating_mul(COMPACT_FACTOR).max(COMPACT_FLOOR);
            assert!(heap.heap_len() <= bound);
        }
        assert!(heap.is_empty());
        assert_eq!(heap.heap_len(), 0);
        assert!(heap.heap_capacity() <= COMPACT_FLOOR);
        max_after_round_heap_cap = max_after_round_heap_cap.max(heap.heap_capacity());
    }

    // 3. Steady live set (1,000 far-future timers) + 20,000 short-lived canceled timers.
    let far_deadline = base + Duration::from_secs(3600);
    for slot in 0..1_000u32 {
        heap.schedule(DomainKey::new(slot, 0), DomainKind::Escalate, far_deadline);
    }
    let steady_bound = 1_001usize.saturating_mul(COMPACT_FACTOR).max(COMPACT_FLOOR);
    let mut max_heap_len_steady = 0usize;
    for i in 0..20_000u32 {
        let churn_key = DomainKey::new(10_000 + i, 1);
        heap.schedule(
            churn_key,
            DomainKind::Reap,
            base + Duration::from_millis(u64::from(i % 100) + 1),
        );
        max_heap_len_steady = max_heap_len_steady.max(heap.heap_len());
        assert!(heap.heap_len() <= steady_bound);
        assert!(heap.cancel(churn_key, DomainKind::Reap));
        assert!(heap.heap_len() <= steady_bound);
    }
    let steady_before_peek = heap.heap_len();
    assert_eq!(heap.next_deadline(), Some(far_deadline));
    let steady_pops_performed = steady_before_peek - heap.heap_len();
    assert_eq!(heap.len(), 1_000);
    assert_eq!(heap.stale_len(), 0);

    // Emit measured metrics for issue #3949 / PR notes (visible with --nocapture).
    println!(
        "storm: max_heap_len={max_heap_len_storm} max_heap_cap={max_heap_cap_storm} \
         final_heap_len={storm_final_heap_len} final_stale={storm_final_stale} \
         next_deadline_stale_pops={storm_pops_performed} max_schedule_ns={max_schedule_ns}"
    );
    println!(
        "full_cancel_rounds: max_heap_len={max_heap_len_cancel_round} \
         after_round_heap_len=0 max_after_round_heap_cap={max_after_round_heap_cap} \
         max_cancel_ns={max_cancel_ns}"
    );
    println!(
        "steady_live_1000_churn_20000: bound={steady_bound} max_heap_len={max_heap_len_steady} \
         before_peek_heap_len={steady_before_peek} next_deadline_stale_pops={steady_pops_performed}"
    );
}

#[test]
fn duration_to_wait_ms_rounding_and_saturation() {
    assert_eq!(duration_to_wait_ms(Duration::ZERO), 0);
    assert_eq!(duration_to_wait_ms(Duration::from_nanos(1)), 1);
    assert_eq!(duration_to_wait_ms(Duration::from_millis(5)), 5);
    assert_eq!(
        duration_to_wait_ms(Duration::from_millis(5) + Duration::from_nanos(1)),
        6
    );
    assert_eq!(
        duration_to_wait_ms(Duration::from_secs(1) + Duration::from_nanos(999_999_999)),
        2_000
    );
    assert_eq!(
        duration_to_wait_ms(Duration::from_millis(u64::MAX)),
        u64::MAX
    );
    assert_eq!(duration_to_wait_ms(Duration::MAX), u64::MAX);
}

#[test]
fn next_wait_ms_handles_empty_expired_and_sub_ms_deadlines() {
    let base = Instant::now();
    let mut heap = DeadlineHeap::new();

    assert_eq!(heap.next_wait_ms(base), None);

    let key = DomainKey::new(1, 0);
    heap.schedule(key, DomainKind::Reap, base + Duration::from_millis(5));
    assert_eq!(heap.next_wait_ms(base + Duration::from_millis(10)), Some(0));
    assert_eq!(heap.next_wait_ms(base + Duration::from_millis(5)), Some(0));
    assert_eq!(heap.next_wait_ms(base), Some(5));

    heap.schedule(
        key,
        DomainKind::Reap,
        base + Duration::from_millis(5) + Duration::from_nanos(1),
    );
    assert_eq!(heap.next_wait_ms(base), Some(6));
    assert_eq!(heap.next_wait_ms(base + Duration::from_millis(5)), Some(1));
}
