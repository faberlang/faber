use super::*;
use crate::frame::{self, FrameStatus};

fn entry() -> (frame::Sermo, Entry) {
    let (sermo, responses, cancellation) = frame::test_response_sender(ROUTE);
    (
        sermo,
        Entry {
            responses,
            cancellation,
        },
    )
}

fn await_released(sermo: &frame::Sermo) {
    let end = Instant::now() + Duration::from_secs(2);
    while !sermo.released() {
        assert!(Instant::now() < end, "timer did not complete");
        thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn timer_deadline_order_and_capacity_reuse() {
    let timer = Timer::new(2);
    let (mut slow, slow_entry) = entry();
    let (mut fast, fast_entry) = entry();
    let (mut extra, extra_entry) = entry();
    let now = Instant::now();
    timer
        .insert(now + Duration::from_millis(150), slow_entry)
        .unwrap();
    timer
        .insert(now + Duration::from_millis(25), fast_entry)
        .unwrap();
    timer
        .insert(now + Duration::from_millis(10), extra_entry)
        .unwrap();
    {
        let state = timer.shared.state.lock().unwrap();
        assert_eq!(state.entries.len(), 2);
        assert_eq!(state.waiting.len(), 1);
    }
    await_released(&extra);
    assert!(!slow.released());
    assert_eq!(
        frame::sermo_recv(&mut extra).unwrap().status,
        FrameStatus::Done
    );
    await_released(&fast);
    assert!(!slow.released());
    assert_eq!(
        frame::sermo_recv(&mut fast).unwrap().status,
        FrameStatus::Done
    );
    let (replacement, replacement_entry) = entry();
    timer
        .insert(Instant::now() + Duration::from_millis(5), replacement_entry)
        .unwrap();
    await_released(&replacement);
    await_released(&slow);
    assert!(Instant::now() >= now + Duration::from_millis(150));
    assert_eq!(
        frame::sermo_recv(&mut slow).unwrap().status,
        FrameStatus::Done
    );
}

#[test]
fn timer_cancel_isolated_and_shutdown() {
    let timer = Timer::new(2);
    let (mut cancelled, cancelled_entry) = entry();
    let cancel = cancelled_entry.cancellation.clone();
    let (mut other, other_entry) = entry();
    let (mut queued, queued_entry) = entry();
    let queued_cancel = queued_entry.cancellation.clone();
    let deadline = Instant::now() + Duration::from_secs(10);
    timer.insert(deadline, cancelled_entry).unwrap();
    timer.insert(deadline, other_entry).unwrap();
    timer
        .insert(deadline + Duration::from_secs(1), queued_entry)
        .unwrap();
    queued_cancel.cancel();
    cancel.cancel();
    {
        let _state = timer.shared.state.lock().unwrap();
        timer.shared.changed.notify_one();
    }
    await_released(&cancelled);
    await_released(&queued);
    assert!(!other.released());
    assert_eq!(
        frame::sermo_recv(&mut queued).unwrap().status,
        FrameStatus::Cancel
    );
    assert_eq!(
        frame::sermo_recv(&mut cancelled).unwrap().status,
        FrameStatus::Cancel
    );
    drop(timer);
    await_released(&other);
    assert_eq!(
        frame::sermo_recv(&mut other).unwrap().status,
        FrameStatus::Cancel
    );
}

#[test]
fn timer_invalid_and_zero_duration() {
    for args in [vec![], vec![Arg::Int(-1)], vec![Arg::Float(1.0)]] {
        let (mut sermo, entry) = entry();
        start(&args, entry.responses, entry.cancellation).unwrap();
        let frame = frame::sermo_recv(&mut sermo).unwrap();
        assert_eq!(frame.status, FrameStatus::Error);
        let crate::Valor::Tabula(facts) = frame.data else {
            panic!("expected fault facts")
        };
        assert_eq!(
            facts.get("kind"),
            Some(&crate::Valor::Textus("InvalidArgument".into()))
        );
        assert_eq!(
            facts.get("path"),
            Some(&crate::Valor::Textus(String::new()))
        );
    }
    let (mut sermo, entry) = entry();
    start(&[Arg::Int(0)], entry.responses, entry.cancellation).unwrap();
    assert_eq!(
        frame::sermo_recv(&mut sermo).unwrap().status,
        FrameStatus::Done
    );
}

#[test]
fn timer_default_host_waits_and_cancellation_does_not_wake_neighbor() {
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    #[derive(Default)]
    struct Signal(AtomicUsize);
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    for phase in 0..2 {
        if phase == 1 {
            let mut first = frame::sermo_open(ROUTE);
            frame::sermo_set_opener(&mut first, crate::Valor::Numerus(1));
            assert_eq!(
                frame::sermo_recv(&mut first).unwrap().status,
                FrameStatus::Done
            );
        }
        let mut cancelled = frame::sermo_open(ROUTE);
        let mut neighbor = frame::sermo_open(ROUTE);
        frame::sermo_set_opener(&mut cancelled, crate::Valor::Numerus(100));
        frame::sermo_set_opener(&mut neighbor, crate::Valor::Numerus(60));
        let signal = Arc::new(Signal::default());
        let waker = Waker::from(Arc::clone(&signal));
        let mut cx = Context::from_waker(&waker);
        let cancelled_waker = Waker::from(Arc::new(Signal::default()));
        let mut cancelled_cx = Context::from_waker(&cancelled_waker);
        let started = Instant::now();
        let mut cancelled_wait = Box::pin(frame::sermo_recv_async(&mut cancelled));
        let mut neighbor_wait = Box::pin(frame::sermo_recv_async(&mut neighbor));
        assert!(matches!(
            cancelled_wait.as_mut().poll(&mut cancelled_cx),
            Poll::Pending
        ));
        assert!(matches!(
            neighbor_wait.as_mut().poll(&mut cx),
            Poll::Pending
        ));
        drop(cancelled_wait);
        thread::sleep(Duration::from_millis(15));
        assert_eq!(
            signal.0.load(Ordering::SeqCst),
            0,
            "cancel must not wake the neighboring waiter"
        );
        thread::sleep(Duration::from_millis(60));
        assert!(
            matches!(neighbor_wait.as_mut().poll(&mut cx), Poll::Ready(Some(frame)) if frame.status == FrameStatus::Done)
        );
        assert!(started.elapsed() >= Duration::from_millis(60));
    }
}
