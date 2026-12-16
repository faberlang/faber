use super::{State, StreamBracket};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Model {
    Closed,
    Open {
        end: Option<u8>,
        total: Option<u64>,
        seen: bool,
    },
}

#[derive(Clone, Copy, Debug)]
enum Action {
    Open,
    Close,
    Timed,
    Untimed,
    MissingEnd,
    MissingGap,
}

#[test]
fn breadth_first_open_close_and_untimed_poison() {
    let actions = [
        Action::Open,
        Action::Close,
        Action::Timed,
        Action::Untimed,
        Action::MissingEnd,
        Action::MissingGap,
    ];
    let mut queue = VecDeque::from([(StreamBracket::default(), Model::Closed, 0)]);
    while let Some((machine, model, depth)) = queue.pop_front() {
        if depth == 6 {
            continue;
        }
        for action in actions {
            let mut next = machine.clone();
            let mut expected = model;
            match action {
                Action::Open => {
                    let old = match expected {
                        Model::Closed => None,
                        Model::Open { end, .. } => end,
                    };
                    assert_eq!(next.open(), old);
                    expected = Model::Open {
                        end: None,
                        total: Some(0),
                        seen: false,
                    };
                }
                Action::Close => {
                    let old = match expected {
                        Model::Closed => (None, None),
                        Model::Open { end, total, .. } => (end, total),
                    };
                    assert_eq!(next.close(), old);
                    expected = Model::Closed;
                }
                _ => {
                    let end = if matches!(action, Action::MissingEnd) {
                        None
                    } else {
                        Some(1)
                    };
                    let step = if matches!(action, Action::Untimed) {
                        None
                    } else {
                        Some(3)
                    };
                    let gap = if matches!(action, Action::MissingGap) {
                        None
                    } else {
                        Some(5)
                    };
                    let old = match expected {
                        Model::Closed => end,
                        Model::Open {
                            end: previous,
                            total,
                            seen,
                        } => {
                            let step = if end.is_some() { step } else { None };
                            let total = match (total, step) {
                                (Some(total), Some(step)) if !seen => Some(total + step),
                                (Some(total), Some(step))
                                    if previous.is_some() && gap.is_some() =>
                                {
                                    Some(total + step + gap.unwrap())
                                }
                                _ => None,
                            };
                            expected = Model::Open {
                                end,
                                total,
                                seen: true,
                            };
                            previous
                        }
                    };
                    assert_eq!(next.retire(end, step, |_| gap), old);
                }
            }
            let observed = match &next.state {
                State::Closed => Model::Closed,
                State::Open {
                    previous_end,
                    idle_ns,
                    steps,
                } => Model::Open {
                    end: *previous_end,
                    total: *idle_ns,
                    seen: *steps != 0,
                },
            };
            assert_eq!(observed, expected, "after {action:?}");
            queue.push_back((next, expected, depth + 1));
        }
    }
}

#[test]
fn accumulates_cross_batch_gap_and_saturates() {
    let mut bracket = StreamBracket::default();
    assert_eq!(bracket.open(), None);
    assert_eq!(
        bracket.retire(Some(1), Some(u64::MAX - 3), |_| panic!(
            "first batch has no gap"
        )),
        None
    );
    assert_eq!(
        bracket.retire(Some(2), Some(2), |previous| {
            assert_eq!(*previous, 1);
            Some(5)
        }),
        Some(1)
    );
    assert_eq!(bracket.close(), (Some(2), Some(u64::MAX)));
    assert_eq!(bracket.open(), None);
    assert_eq!(bracket.close(), (None, Some(0)));
}

#[test]
fn timed_batches_sum_step_idle_and_cross_gap_and_untimed_stays_poisoned() {
    let mut bracket = StreamBracket::default();
    bracket.open();
    bracket.retire(Some(1), Some(3), |_| unreachable!());
    assert_eq!(
        bracket.retire(Some(2), Some(7), |end| {
            assert_eq!(*end, 1);
            Some(5)
        }),
        Some(1)
    );
    assert_eq!(bracket.close(), (Some(2), Some(15)));
    bracket.open();
    bracket.retire(Some(3), None, |_| unreachable!());
    bracket.retire(Some(4), Some(7), |_| Some(5));
    assert_eq!(bracket.close(), (Some(4), None));
    bracket.open();
    bracket.retire(Some(5), Some(0), |_| unreachable!());
    assert_eq!(bracket.close(), (Some(5), Some(0)));
}
