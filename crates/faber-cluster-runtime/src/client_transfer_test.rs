#![cfg(feature = "private-tests")]
use super::{abandon_bound_channels, idle_data_channel, observe_data_transfer};
use radix_device_cluster::CompletionId;

struct StubChannel {
    aborted: std::rc::Rc<std::cell::Cell<bool>>,
}

#[test]
fn missing_transfer_receipt_aborts_and_removes_channel_before_reuse() {
    let aborted = std::rc::Rc::new(std::cell::Cell::new(false));
    let idle_aborted = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut channels = vec![
        (
            Some(CompletionId(7)),
            StubChannel {
                aborted: aborted.clone(),
            },
        ),
        (
            None,
            StubChannel {
                aborted: idle_aborted.clone(),
            },
        ),
    ];

    let result = observe_data_transfer(
        &mut channels,
        CompletionId(7),
        |_| Err("receive failed".to_owned()),
        |channel| channel.aborted.set(true),
    );

    assert_eq!(result.unwrap_err(), "receive failed");
    assert!(aborted.get());
    assert_eq!(channels.len(), 1);
    assert_eq!(idle_data_channel(&channels), Some(0));
    assert!(!idle_aborted.get());
}

#[test]
fn abandoning_transfers_removes_only_bound_channels() {
    let pending_aborted = std::rc::Rc::new(std::cell::Cell::new(false));
    let idle_aborted = std::rc::Rc::new(std::cell::Cell::new(false));
    let mut channels = vec![
        (
            Some(CompletionId(9)),
            StubChannel {
                aborted: pending_aborted.clone(),
            },
        ),
        (
            None,
            StubChannel {
                aborted: idle_aborted.clone(),
            },
        ),
    ];

    abandon_bound_channels(&mut channels, |channel| channel.aborted.set(true));

    assert!(pending_aborted.get());
    assert!(!idle_aborted.get());
    assert_eq!(channels.len(), 1);
    assert!(channels[0].0.is_none());
}
