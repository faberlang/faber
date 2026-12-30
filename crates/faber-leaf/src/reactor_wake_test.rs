use super::{WakeDrain, WakeWrite, drain_wake_with, write_wake_with};
use std::io;

#[test]
fn write_wake_retries_eintr_and_maps_full_and_closed() {
    let mut attempts = 0usize;
    let res = write_wake_with(|| {
        attempts += 1;
        if attempts <= 2 {
            Err(io::Error::from(io::ErrorKind::Interrupted))
        } else {
            Ok(1)
        }
    });
    assert_eq!(res, WakeWrite::Signaled);
    assert_eq!(attempts, 3);

    let full = write_wake_with(|| Err(io::Error::from(io::ErrorKind::WouldBlock)));
    assert_eq!(full, WakeWrite::AlreadyFull);

    let broken = write_wake_with(|| Err(io::Error::from(io::ErrorKind::BrokenPipe)));
    assert_eq!(broken, WakeWrite::Closed);

    let zero = write_wake_with(|| Ok(0));
    assert_eq!(zero, WakeWrite::Closed);
}

#[test]
fn write_wake_bounds_repeated_eintr_without_hot_loop() {
    let mut attempts = 0usize;
    let res = write_wake_with(|| {
        attempts += 1;
        Err(io::Error::from(io::ErrorKind::Interrupted))
    });
    assert_eq!(res, WakeWrite::Deferred);
    assert_eq!(attempts, 65);
}

#[test]
fn drain_wake_retries_eintr_and_stops_on_eof_or_cap() {
    let mut step = 0usize;
    let drained = drain_wake_with(
        || {
            step += 1;
            match step {
                1 => Err(io::Error::from(io::ErrorKind::Interrupted)),
                2 => Ok(16),
                3 => Ok(8),
                _ => Err(io::Error::from(io::ErrorKind::WouldBlock)),
            }
        },
        16,
    );
    assert_eq!(drained, WakeDrain::Drained(24));

    let eof = drain_wake_with(|| Ok(0), 16);
    assert_eq!(eof, WakeDrain::Closed);

    let mut capped_calls = 0usize;
    let capped = drain_wake_with(
        || {
            capped_calls += 1;
            Ok(4)
        },
        5,
    );
    assert_eq!(capped, WakeDrain::Drained(20));
    assert_eq!(capped_calls, 5);
}

#[cfg(unix)]
mod unix_tests {
    use super::super::{
        DrainOutcome, SendStatus, WakeDrain, WakeWrite, drain_wake_fd, signal_wake_fd, wake_channel,
    };
    use faber_channel_wire::reactor::Reactor;
    use faber_channel_wire::sys::close_fd;
    use std::io;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    #[derive(Debug, PartialEq, Eq)]
    enum Cmd {
        Work(u32),
        Shutdown,
    }

    #[test]
    fn interleaving_between_last_queue_check_and_pending_reset_never_loses_command() {
        let (tx, mut rx) = wake_channel::<Cmd>().unwrap();
        assert_eq!(
            tx.send(Cmd::Work(1)),
            SendStatus::Accepted(WakeWrite::Signaled)
        );

        // Keep `wake_pending` set so the sender injected between the last queue check and
        // pending-bit reset coalesces and skips writing a wake byte.
        let mut handled = Vec::new();
        let mut injected_status = None;
        let outcome = rx.drain_commands_with_hooks(
            true,
            |cmd| handled.push(cmd),
            || {
                tx.wake().force_pending_for_test(true);
                injected_status = Some(tx.send(Cmd::Work(2)));
            },
            || {},
        );
        assert_eq!(outcome, DrainOutcome::Idle);
        assert_eq!(
            injected_status,
            Some(SendStatus::Accepted(WakeWrite::Coalesced))
        );
        assert_eq!(handled, vec![Cmd::Work(1), Cmd::Work(2)]);
        assert!(!rx.is_pending());

        // Subsequent send after reset sees cleared pending bit and writes a fresh wake byte.
        assert_eq!(
            tx.send(Cmd::Work(3)),
            SendStatus::Accepted(WakeWrite::Signaled)
        );
        assert!(rx.is_pending());
        let mut reactor = Reactor::new().unwrap();
        let read_fd = rx.read_fd().unwrap();
        reactor.add_read(read_fd, 42).unwrap();
        let mut events = Vec::new();
        reactor.wait(&mut events, Some(100)).unwrap();
        assert!(events.iter().any(|ev| ev.token == 42 && ev.is_readable()));

        handled.clear();
        let outcome2 = rx.drain_commands(true, |cmd| handled.push(cmd));
        assert_eq!(outcome2, DrainOutcome::Idle);
        assert_eq!(handled, vec![Cmd::Work(3)]);

        reactor.del_read(read_fd);
        rx.close_read_fd();
        tx.close_write_fd();
    }

    #[test]
    fn deferred_eintr_clears_pending_bit_so_next_sender_wakes() {
        let (tx, mut rx) = wake_channel::<Cmd>().unwrap();
        let mut attempts = 0usize;
        let res = tx.wake().notify_with_writer(|| {
            attempts += 1;
            Err(io::Error::from(io::ErrorKind::Interrupted))
        });
        assert_eq!(res, WakeWrite::Deferred);
        assert!(!rx.is_pending());

        // Next send is not suppressed by the failed notify.
        assert_eq!(
            tx.send(Cmd::Work(7)),
            SendStatus::Accepted(WakeWrite::Signaled)
        );
        let mut handled = Vec::new();
        assert_eq!(
            rx.drain_commands(true, |cmd| handled.push(cmd)),
            DrainOutcome::Idle
        );
        assert_eq!(handled, vec![Cmd::Work(7)]);

        rx.close_read_fd();
        tx.close_write_fd();
    }

    #[test]
    fn full_pipe_and_closed_pipe_are_handled_without_blocking_or_spinning() {
        let (tx, mut rx) = wake_channel::<Cmd>().unwrap();
        let write_fd = {
            let mut count = 0usize;
            loop {
                let res = tx.wake().force_notify();
                if res == WakeWrite::AlreadyFull {
                    break count;
                }
                assert_eq!(res, WakeWrite::Signaled);
                count += 1;
                assert!(count < 2_000_000, "pipe unexpectedly never filled");
            }
        };
        assert!(write_fd > 0);
        // Full pipe is already readable in the reactor.
        let mut reactor = Reactor::new().unwrap();
        let read_fd = rx.read_fd().unwrap();
        const CUSTOM_TOKEN: u64 = 0xDEAD_BEEF;
        reactor.add_read(read_fd, CUSTOM_TOKEN).unwrap();
        let mut events = Vec::new();
        reactor.wait(&mut events, Some(50)).unwrap();
        assert!(
            events
                .iter()
                .any(|ev| ev.token == CUSTOM_TOKEN && ev.is_readable())
        );

        // Drain clears the full pipe completely; waiter now parks cleanly when idle.
        assert_eq!(rx.drain_commands(true, |_| {}), DrainOutcome::Idle);
        let start = Instant::now();
        reactor.wait(&mut events, Some(40)).unwrap();
        assert!(events.is_empty(), "idle waiter should not wake spuriously");
        assert!(start.elapsed() >= Duration::from_millis(25));

        // Closing the write end yields WakeWrite::Closed on write and WakePipeClosed on drain
        // while still delivering queued commands.
        assert_eq!(
            tx.send(Cmd::Work(99)),
            SendStatus::Accepted(WakeWrite::Signaled)
        );
        tx.close_write_fd();
        assert_eq!(tx.wake().force_notify(), WakeWrite::Closed);
        assert_eq!(signal_wake_fd(-1), WakeWrite::Closed);

        let mut handled = Vec::new();
        let outcome = rx.drain_commands(true, |cmd| handled.push(cmd));
        assert_eq!(outcome, DrainOutcome::WakePipeClosed);
        assert_eq!(handled, vec![Cmd::Work(99)]);

        // Deregistering after WakePipeClosed keeps idle waits from hot-spinning on EOF.
        reactor.del_read(read_fd);
        let start_after = Instant::now();
        reactor.wait(&mut events, Some(40)).unwrap();
        assert!(events.is_empty());
        assert!(start_after.elapsed() >= Duration::from_millis(25));

        rx.close_read_fd();
        // Calling close_fd on an already-closed descriptor via raw drain returns Closed.
        let (r2, w2) = faber_channel_wire::sys::make_wake_pipe().unwrap();
        close_fd(w2);
        assert_eq!(drain_wake_fd(r2), WakeDrain::Closed);
        close_fd(r2);
    }

    #[test]
    fn shutdown_racing_sender_handles_every_accepted_command_or_rejects() {
        let (tx, mut rx) = wake_channel::<Cmd>().unwrap();
        let tx = Arc::new(tx);
        let saw_shutdown = Arc::new(AtomicBool::new(false));
        let saw_shutdown_bg = Arc::clone(&saw_shutdown);

        // Interleave shutdown right before pending-bit reset so the recheck catches it.
        let mut hook_handled = Vec::new();
        let tx_hook = Arc::clone(&tx);
        let hook_outcome = rx.drain_commands_with_hooks(
            false,
            |cmd| {
                if cmd == Cmd::Shutdown {
                    saw_shutdown_bg.store(true, Ordering::SeqCst);
                }
                hook_handled.push(cmd);
            },
            || {
                assert_eq!(
                    tx_hook.begin_shutdown(Some(Cmd::Shutdown)),
                    WakeWrite::Signaled
                );
            },
            || {},
        );
        assert_eq!(hook_outcome, DrainOutcome::Closed);
        assert!(saw_shutdown.load(Ordering::SeqCst));
        assert_eq!(hook_handled, vec![Cmd::Shutdown]);
        assert!(tx.is_closed());
        assert!(tx.wake().is_closed());
        assert!(!tx.send(Cmd::Work(1)).is_accepted());
        rx.close_read_fd();
        tx.close_write_fd();

        // Multi-thread race: every Accepted command must be drained before Closed.
        let (tx, mut rx) = wake_channel::<Cmd>().unwrap();
        let tx = Arc::new(tx);
        let mut accepted_ids = Vec::new();
        let producers: Vec<_> = (0..4u32)
            .map(|tid| {
                let tx_p = Arc::clone(&tx);
                thread::spawn(move || {
                    let mut local = Vec::new();
                    for i in 0..500u32 {
                        let id = tid * 1000 + i;
                        if tx_p.send(Cmd::Work(id)).is_accepted() {
                            local.push(id);
                        }
                    }
                    local
                })
            })
            .collect();

        let tx_close = Arc::clone(&tx);
        let closer = thread::spawn(move || {
            thread::yield_now();
            tx_close.begin_shutdown(Some(Cmd::Shutdown))
        });

        let mut handled_ids = Vec::new();
        let mut saw_shutdown_cmd = false;
        let mut reactor = Reactor::new().unwrap();
        let read_fd = rx.read_fd().unwrap();
        reactor.add_read(read_fd, 7).unwrap();
        let mut events = Vec::new();
        let mut saw_wake = false;
        let mut wake_registered = true;
        loop {
            let outcome = rx.drain_commands(saw_wake, |cmd| match cmd {
                Cmd::Work(id) => handled_ids.push(id),
                Cmd::Shutdown => saw_shutdown_cmd = true,
            });
            saw_wake = false;
            match outcome {
                DrainOutcome::Closed => break,
                DrainOutcome::WakePipeClosed => {
                    if wake_registered {
                        reactor.del_read(read_fd);
                        wake_registered = false;
                    }
                }
                DrainOutcome::Idle => {}
            }
            if rx.is_pending() {
                continue;
            }
            reactor.wait(&mut events, Some(50)).unwrap();
            for ev in &events {
                if ev.token == 7 {
                    saw_wake = true;
                }
            }
        }
        assert!(closer.join().is_ok());
        for p in producers {
            accepted_ids.extend(p.join().unwrap());
        }
        accepted_ids.sort_unstable();
        handled_ids.sort_unstable();
        assert!(saw_shutdown_cmd);
        assert_eq!(handled_ids, accepted_ids);
        if wake_registered {
            reactor.del_read(read_fd);
        }
        rx.close_read_fd();
        tx.close_write_fd();
    }
}
