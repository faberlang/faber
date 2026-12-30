use super::{QueueStats, ReadyQueue, ReadyToken};

#[test]
fn duplicate_cancel_reuse_and_generation_wrap() {
    let mut queue = ReadyQueue::with_capacity(8);
    assert!(queue.is_empty());
    assert!(!queue.has_ready());
    assert_eq!(queue.ready_len(), 0);
    assert_eq!(queue.capacity(), 8);

    let a = queue.register("a").expect("register a");
    let b = queue.register("b").expect("register b");
    let c = queue.register("c").expect("register c");
    let d = queue.register("d").expect("register d");
    assert_eq!(queue.len(), 4);
    assert_eq!(ReadyToken::unpack_token(b.pack_token()), b);

    // Duplicate notifications coalesce into a single FIFO entry.
    assert!(queue.mark_ready(a));
    assert!(!queue.mark_ready(a));
    assert!(!queue.mark_ready(a));
    assert!(queue.is_queued(a));
    assert_eq!(queue.ready_len(), 1);
    assert_eq!(queue.stats().coalesced, 2);

    // Cancel head, middle, and tail entries before drain.
    assert!(queue.mark_ready(b));
    assert!(queue.mark_ready(c));
    assert!(queue.mark_ready(d));
    assert_eq!(queue.ready_len(), 4);

    assert_eq!(queue.unregister(a), Some("a")); // head
    assert_eq!(queue.unregister(c), Some("c")); // middle
    assert_eq!(queue.unregister(d), Some("d")); // tail
    assert_eq!(queue.ready_len(), 1);
    assert!(!queue.is_live(a));
    assert!(!queue.is_queued(a));
    assert_eq!(queue.get(a), None);
    assert_eq!(queue.get_mut(a), None);

    // Only live entry `b` is visited and popped.
    assert_eq!(queue.pop_ready(), Some(b));
    assert_eq!(queue.pop_ready(), None);
    assert_eq!(
        queue.stats(),
        QueueStats {
            visited: 1,
            popped: 1,
            rejected: 0,
            coalesced: 2,
            requeued: 0,
        }
    );

    // Slot reuse rejects retired tokens across every mutation path.
    let reused = queue.register("e").expect("register reused");
    assert_eq!(reused.index, d.index);
    assert_eq!(reused.generation, d.generation.wrapping_add(1));
    assert!(!queue.is_live(d));
    assert!(!queue.is_queued(d));
    assert_eq!(queue.get(d), None);
    assert_eq!(queue.get_mut(d), None);
    assert!(!queue.mark_ready(d));
    assert!(!queue.finish_turn(d, true));
    assert_eq!(queue.unregister(d), None);
    assert_eq!(queue.stats().rejected, 3);

    // `finish_turn(token, false)` tolerates a token retired during its turn.
    let rejected_before = queue.stats().rejected;
    assert!(!queue.finish_turn(d, false));
    assert_eq!(queue.stats().rejected, rejected_before);

    // Explicit generation wraparound: u32::MAX -> 0.
    assert!(queue.set_slot_generation(reused, u32::MAX));
    let max_token = ReadyToken::new(reused.index, u32::MAX);
    assert_eq!(queue.get(max_token), Some(&"e"));
    assert_eq!(queue.unregister(max_token), Some("e"));
    let wrapped = queue.register("f").expect("register wrapped");
    assert_eq!(wrapped.index, reused.index);
    assert_eq!(wrapped.generation, 0);
    assert_eq!(queue.get(max_token), None);
    assert!(!queue.mark_ready(max_token));
    assert_eq!(queue.get(wrapped), Some(&"f"));
    assert!(queue.mark_ready(wrapped));
    assert_eq!(queue.pop_ready(), Some(wrapped));

    // Unlink an out-of-range fabricated token safely.
    let bogus = ReadyToken::new(999, 0);
    assert!(!queue.mark_ready(bogus));
    assert_eq!(queue.unregister(bogus), None);
}

#[test]
fn self_wake_and_hot_vs_cold_fairness() {
    let mut queue = ReadyQueue::with_capacity(4);
    let hot = queue.register("hot").expect("register hot");
    let cold = queue.register("cold").expect("register cold");

    // Self-wake while processing a popped entry preserves the wakeup at the tail.
    assert!(queue.mark_ready(hot));
    assert_eq!(queue.pop_ready(), Some(hot));
    assert!(!queue.is_queued(hot));
    assert!(queue.mark_ready(hot));
    assert!(queue.is_queued(hot));
    assert_eq!(queue.ready_len(), 1);
    assert_eq!(queue.pop_ready(), Some(hot));
    assert_eq!(queue.pop_ready(), None);

    // Competing hot and cold sources alternate fairly when hot requeues after a bounded turn.
    assert!(queue.mark_ready(hot));
    assert!(queue.mark_ready(cold));
    let mut served = Vec::with_capacity(6);
    for round in 0..6 {
        let token = queue.pop_ready().expect("next ready source");
        let label = *queue.get(token).expect("live label");
        served.push(label);
        if token == hot {
            // Simulate a self-wake during hot's turn followed by finish_turn(_, true):
            // it must coalesce so hot only occupies one tail position behind cold.
            if round == 0 {
                assert!(queue.mark_ready(hot));
                assert!(!queue.finish_turn(hot, true));
            } else {
                assert!(queue.finish_turn(hot, true));
            }
        } else {
            assert!(queue.finish_turn(token, true));
        }
        assert_eq!(queue.ready_len(), 2);
    }
    assert_eq!(served, vec!["hot", "cold", "hot", "cold", "hot", "cold"]);

    // Bounded batch drain caps work per turn and preserves FIFO order for the next turn.
    let mut batch = Vec::with_capacity(2);
    assert_eq!(queue.drain_ready(1, &mut batch), 1);
    assert_eq!(batch, vec![hot]);
    assert_eq!(queue.ready_len(), 1);
    assert!(queue.finish_turn(hot, true));
    batch.clear();
    assert_eq!(queue.drain_ready(4, &mut batch), 2);
    assert_eq!(batch, vec![cold, hot]);
    assert!(!queue.has_ready());
}

fn measure_single_ready_among_idle(idle_count: usize, ready_slot_pos: usize) -> QueueStats {
    let mut queue = ReadyQueue::with_capacity(idle_count + 1);
    let mut ready = None;
    for i in 0..=idle_count {
        let token = queue.register(i).expect("register slot");
        if i == ready_slot_pos {
            ready = Some(token);
        }
    }
    let ready = ready.expect("ready token");
    assert_eq!(queue.len(), idle_count + 1);
    assert!(queue.mark_ready(ready));
    queue.reset_stats();

    assert_eq!(queue.pop_ready(), Some(ready));
    assert_eq!(queue.pop_ready(), None);
    let stats = queue.stats();
    assert_eq!(stats.visited, 1);
    assert_eq!(stats.popped, 1);
    stats
}

#[test]
fn sparse_ready_work_is_independent_of_idle_population() {
    let small = measure_single_ready_among_idle(128, 64);
    let large = measure_single_ready_among_idle(10_000, 9_999);
    assert_eq!(small.visited, large.visited);
    assert_eq!(small.popped, large.popped);
    assert_eq!(small.visited, 1);
    assert_eq!(large.visited, 1);

    // Cancel-before-drain among 10,000 idle registrations visits zero entries.
    let mut queue = ReadyQueue::with_capacity(10_001);
    let mut target = None;
    for i in 0..=10_000 {
        let token = queue.register(i).expect("register slot");
        if i == 5_000 {
            target = Some(token);
        }
    }
    let target = target.expect("target token");
    assert!(queue.mark_ready(target));
    assert_eq!(queue.unregister(target), Some(5_000));
    queue.reset_stats();
    assert_eq!(queue.pop_ready(), None);
    assert_eq!(queue.stats().visited, 0);
    assert_eq!(queue.stats().popped, 0);
}
