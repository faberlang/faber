//! Exhaustive check of the stream ring's transitions.
//!
//! For every chunk count 1..=5 and ring size 1..=3 this walks every reachable
//! ring state under every step the public transition surface accepts, and
//! asserts: chunks only go upload, compute, download, finish, once each and in
//! order; at most `ring` slots are in use; no chunk is held twice; a slot is
//! never re-uploaded before its previous download is submitted; and every
//! reachable state can still finish every download.

use super::{Ring, RingFault, SlotState, SlotStep, advance};
use std::collections::{BTreeSet, VecDeque};

type State = (Vec<SlotState<u64, u64>>, u64, u64, u64);

fn key(state: &State) -> String {
    format!("{:?}|{}|{}|{}", state.0, state.1, state.2, state.3)
}

fn snapshot(ring: &Ring<u64, u64>) -> State {
    (
        (0..ring.slots())
            .map(|slot| ring.state(slot).expect("slot state").clone())
            .collect(),
        ring.next_upload(),
        ring.next_submit(),
        ring.next_download(),
    )
}

fn steps(chunks: u64) -> Vec<SlotStep<u64, u64>> {
    let mut all = Vec::new();
    for chunk in 0..chunks {
        all.push(SlotStep::BeginUpload {
            chunk,
            event: chunk,
        });
        all.push(SlotStep::BeginCompute { chunk });
        all.push(SlotStep::BeginDownload {
            chunk,
            token: chunk,
        });
        all.push(SlotStep::FinishDownload { chunk });
    }
    all
}

#[test]
fn every_ring_transition_keeps_the_pipeline_in_order() {
    for chunks in 1..=5_u64 {
        for slots in 1..=3_usize {
            let ring = Ring::new(slots, chunks);
            let mut seen: BTreeSet<String> = BTreeSet::new();
            seen.insert(key(&snapshot(&ring)));
            let mut queue = VecDeque::from([ring]);
            let mut edges: Vec<(String, String)> = Vec::new();
            let all_steps = steps(chunks);
            let mut transitions = 0_u64;

            while let Some(current) = queue.pop_front() {
                let state = snapshot(&current);
                check_invariants(&state, slots, chunks);
                for slot in 0..slots {
                    for step in &all_steps {
                        let mut next = current.clone();
                        let applied = next.apply(slot, step.clone());
                        transitions += 1;
                        if applied.is_err() {
                            continue;
                        }
                        let next_state = snapshot(&next);
                        let from = key(&state);
                        let to = key(&next_state);
                        if seen.insert(to.clone()) {
                            queue.push_back(next);
                        }
                        edges.push((from, to));
                    }
                }
            }

            let terminals: BTreeSet<String> = seen
                .iter()
                .filter(|state| {
                    **state == key(&(vec![SlotState::Free; slots], chunks, chunks, chunks))
                })
                .cloned()
                .collect();
            assert_eq!(terminals.len(), 1, "one terminal ring state");

            // Every reachable state must still be able to finish all downloads.
            let mut reversed: std::collections::BTreeMap<&str, Vec<&str>> = Default::default();
            for (from, to) in &edges {
                reversed.entry(to.as_str()).or_default().push(from.as_str());
            }
            let mut can_finish: BTreeSet<&str> = terminals.iter().map(String::as_str).collect();
            let mut back = VecDeque::from_iter(can_finish.iter().copied());
            while let Some(state) = back.pop_front() {
                for previous in reversed.get(state).into_iter().flatten() {
                    if can_finish.insert(previous) {
                        back.push_back(previous);
                    }
                }
            }
            for state in &seen {
                assert!(
                    can_finish.contains(state.as_str()),
                    "ring {slots} chunks {chunks}: {state} cannot finish"
                );
            }
            assert!(transitions > 0);
        }
    }
}

fn check_invariants(state: &State, slots: usize, chunks: u64) {
    let (slot_states, next_upload, next_submit, next_download) = state;
    assert_eq!(slot_states.len(), slots);
    assert!(*next_download <= *next_submit);
    assert!(*next_submit <= *next_upload);
    assert!(*next_upload <= chunks);
    let mut held = BTreeSet::new();
    let mut in_use = 0_u64;
    for slot_state in slot_states {
        let chunk = match slot_state {
            SlotState::Free => continue,
            SlotState::Uploading { chunk, .. }
            | SlotState::Computing { chunk }
            | SlotState::Downloading { chunk, .. } => *chunk,
        };
        in_use += 1;
        assert!(
            chunk < *next_upload,
            "a chunk is held before it is uploaded"
        );
        match slot_state {
            SlotState::Downloading { .. } => {
                assert!(
                    chunk < *next_submit,
                    "a download is only submitted in chunk order"
                );
                assert!(chunk >= *next_download, "downloads finish in chunk order");
            }
            SlotState::Uploading { .. } | SlotState::Computing { .. } => assert!(
                chunk >= *next_submit,
                "a chunk not yet downloading is at or after the next submission"
            ),
            SlotState::Free => {}
        }
        assert!(held.insert(chunk), "one chunk is held by two slots");
    }
    assert!(in_use <= slots as u64);
}

#[test]
fn a_refused_step_returns_the_old_state() {
    let computing = SlotState::Computing { chunk: 3 };
    let refused = advance::<u64, u64>(computing.clone(), SlotStep::FinishDownload { chunk: 3 });
    assert_eq!(
        refused,
        Err((computing, RingFault::SlotFree)),
        "a refused step hands the old state back"
    );

    let mut ring = Ring::new(2, 4);
    ring.apply(0, SlotStep::BeginUpload { chunk: 0, event: 9 })
        .expect("upload");
    let out_of_order = ring.apply(1, SlotStep::BeginDownload { chunk: 1, token: 1 });
    assert_eq!(
        out_of_order,
        Err(RingFault::ChunkOutOfOrder {
            expected: 0,
            got: 1
        })
    );
    let skipped = ring.apply(1, SlotStep::BeginUpload { chunk: 2, event: 2 });
    assert_eq!(
        skipped,
        Err(RingFault::ChunkOutOfOrder {
            expected: 1,
            got: 2
        })
    );
    assert_eq!(ring.state(1), Some(&SlotState::Free));
}
