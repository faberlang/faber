use super::*;
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn dropping_completed_sender_while_sermo_is_held_does_not_deadlock() {
    let (sermo, sender, _) = test_response_sender("test:completed-sender-drop");
    let (finished_tx, finished_rx) = mpsc::channel();
    thread::spawn(move || {
        let mut inner = lock_sermo(&sermo.inner);
        sender
            .send_held(&mut inner, FrameStatus::Done, Valor::Nihil)
            .expect("terminal enqueue");
        // The last sender is dropped before this dispatch releases the
        // sermo lock. It must see the queued terminal without reacquiring it.
        drop(sender);
        drop(inner);
        finished_tx.send(()).expect("test receiver remains open");
    });

    finished_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("completed response sender drop must not deadlock");
}

#[test]
fn accepted_item_is_enqueued_before_concurrent_terminal() {
    let (mut sermo, sender, _) = test_response_sender("test:accepted-item-before-terminal");
    sender
        .lease
        .pause_item_after_prepare
        .store(true, Ordering::SeqCst);

    let item_sender = sender.clone();
    let item = thread::spawn(move || item_sender.item(Valor::Textus("item".into())));
    let prepared_deadline = Instant::now() + Duration::from_secs(2);
    while !sender.lease.item_prepared.load(Ordering::SeqCst) && Instant::now() < prepared_deadline {
        thread::yield_now();
    }
    let item_reached_pause = sender.lease.item_prepared.load(Ordering::SeqCst);

    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let done_sender = sender.clone();
    let done = thread::spawn(move || {
        started_tx.send(()).expect("test receiver remains open");
        let result = done_sender.done();
        done_tx.send(result).expect("test receiver remains open");
    });
    started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("terminal producer started");
    let terminal_overtook_item = done_rx.recv_timeout(Duration::from_millis(200)).is_ok();

    // Always release a paused producer before asserting, so a failed test
    // cannot strand its worker thread.
    sender.lease.resume_item.store(true, Ordering::SeqCst);
    assert!(item_reached_pause, "item producer reached the send window");
    item.join().expect("item producer").expect("item accepted");
    done.join().expect("terminal producer");
    assert!(
        !terminal_overtook_item,
        "terminal enqueue must wait for an already accepted item"
    );

    let first = sermo_recv(&mut sermo).expect("accepted item frame");
    let terminal = sermo_recv(&mut sermo).expect("terminal frame");
    assert_eq!(first.status, FrameStatus::Item);
    assert_eq!(terminal.status, FrameStatus::Done);
}
