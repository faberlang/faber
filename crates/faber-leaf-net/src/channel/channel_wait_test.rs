use super::types::EventInbox;
use super::{ChannelReadinessFilter, ChannelWait};
use faber_channel_wire::Value;
use std::sync::{Arc, Condvar, Mutex};

fn open(listener: &str) -> Value {
    Value::Map(vec![
        ("kind".into(), Value::Str("inbound_open".into())),
        ("listener".into(), Value::Str(listener.into())),
    ])
}

#[test]
fn stale_listener_wait_cannot_drain_replacement_events() {
    let inbox = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
    let stale = {
        let (lock, _) = &*inbox;
        let mut guard = lock.lock().unwrap();
        let identity = guard.bind_listener_identity("x");
        ChannelWait {
            events: Arc::clone(&inbox),
            filter: ChannelReadinessFilter::Listener("x".into()),
            generation: guard.generation,
            listener_identity: Some(identity),
        }
    };
    {
        let (lock, _) = &*inbox;
        let mut guard = lock.lock().unwrap();
        guard.register_listener_identity("y");
        guard.register_listener_identity("x");
        guard.remove_listener_identity("x");
        guard.register_listener_identity("x");
        guard.push(open("x"), None);
    }
    assert!(stale.drain(8).unwrap().is_empty());
    let current = {
        let (lock, _) = &*inbox;
        let mut guard = lock.lock().unwrap();
        ChannelWait {
            events: Arc::clone(&inbox),
            filter: ChannelReadinessFilter::Listener("x".into()),
            generation: guard.generation,
            listener_identity: Some(guard.bind_listener_identity("x")),
        }
    };
    assert_eq!(current.drain(8).unwrap().len(), 1);
}

#[test]
fn blocked_listener_waits_exit_after_invalidation() {
    for finite in [false, true] {
        let events = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
        let wait = {
            let (lock, _) = &*events;
            let mut inbox = lock.lock().unwrap();
            ChannelWait {
                events: Arc::clone(&events),
                filter: ChannelReadinessFilter::Listener("blocked".into()),
                generation: inbox.generation,
                listener_identity: Some(inbox.bind_listener_identity("blocked")),
            }
        };
        let waiter = wait.clone();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let thread = std::thread::spawn(move || {
            let (lock, cvar) = &*waiter.events;
            let mut inbox = lock.lock().unwrap();
            let mut signaled = false;
            while waiter.should_wait(&inbox) {
                if !signaled {
                    let _ = ready_tx.send(());
                    signaled = true;
                }
                inbox = if finite {
                    cvar.wait_timeout(inbox, std::time::Duration::from_secs(2))
                        .unwrap()
                        .0
                } else {
                    cvar.wait(inbox).unwrap()
                };
            }
            let _ = done_tx.send(!waiter.valid(&inbox));
        });
        ready_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        let (lock, cvar) = &*events;
        let mut inbox = lock.lock().unwrap();
        inbox.remove_listener_identity("blocked");
        cvar.notify_all();
        drop(inbox);
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
        );
        thread.join().unwrap();
    }
}
