use super::*;
use crate::readiness::{SourceId, WaitSet, WakeBatch};

#[test]
fn retired_attachment_cannot_consume_or_subscribe_to_replacement() {
    let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
    let old = PoolWait {
        events: Arc::clone(&events),
        generation: 0,
    };
    let set = WaitSet::new();
    let (_, notifier) = set.register_with_notifier(SourceId(77)).unwrap();
    let RegisterStatus::Armed(lease) =
        old.subscribe(SubscriptionMode::Persistent, WakeTarget::WaitSet(notifier))
    else {
        panic!("expected armed subscription")
    };
    let mut batch = WakeBatch::new();
    {
        let mut queue = events.0.lock().unwrap();
        queue.push(Reply::Int(7), 0);
        queue.clear();
        queue.close_and_reset_readiness(&mut batch);
        queue.push(Reply::Int(9), 0);
        assert_eq!(queue.rearm(lease), RearmStatus::Rejected);
        assert_eq!(queue.readiness_stats().active, 0);
    }
    batch.flush();
    let fresh = PoolWait {
        events: Arc::clone(&events),
        generation: 1,
    };
    assert!(old.drain(10).unwrap().is_empty());
    assert_eq!(old.rearm(lease), RearmStatus::Closed);
    assert!(!old.cancel(lease));
    let (_, notifier) = set.register_with_notifier(SourceId(78)).unwrap();
    assert_eq!(
        old.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(notifier)),
        RegisterStatus::Closed
    );
    assert_eq!(fresh.drain(10).unwrap(), vec![Reply::Int(9)]);
}
