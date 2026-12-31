use super::*;
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateExpr,
};
use radix_types::{DefId, IndexExpr, Primitive, TypeTable};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};

#[derive(Debug, PartialEq, Eq)]
struct Worker {
    coord: i128,
    count: u64,
}

fn fixture_with_holes() -> (TypeTable, SpaceRef, SpaceRef) {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(6));
    let axis = SpaceAxisSpec {
        def_id: DefId(10),
        origin: None,
        name: Symbol(1),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..6).map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    // Admit [0, 2, 3, 5]; holes at 1 and 4.
    let spec = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![],
        axes: vec![axis],
        methods: vec![],
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
            }),
            rhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::NotEq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(4))),
            }),
        },
    };
    types.register_space_domain(DefId(1), spec);
    let parent = SpaceRef::Named(DefId(1));
    let subset = SpaceRef::Refine {
        base: Box::new(parent.clone()),
        span: (10, 11),
    };
    types.register_space_refinement(
        (10, 11),
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Axis(0)),
            rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(3))),
        },
    );
    (types, parent, subset)
}

fn int_coord(coords: &[SpaceAxisValue]) -> i128 {
    match coords {
        [SpaceAxisValue::Int(v)] => *v,
        _ => panic!("expected single int coordinate"),
    }
}

fn make_owner<'a>(
    types: &'a TypeTable,
    parent: &SpaceRef,
) -> (OwnerDomain<'a>, ManagedOwner<Worker, &'static str>) {
    let domain = OwnerDomain::new(types, parent.clone(), 16).unwrap();
    ManagedOwner::init(
        domain,
        |_key, coords| {
            Ok::<_, ()>(Worker {
                coord: int_coord(coords),
                count: 0,
            })
        },
        |_key, _worker| Ok::<(), ()>(()),
    )
    .unwrap()
}

#[test]
fn mutation_visible_across_handles_and_isolated_across_owners() {
    let (types, parent, subset) = fixture_with_holes();
    let (domain_a, owner_a) = make_owner(&types, &parent);
    let (domain_b, owner_b) = make_owner(&types, &parent);

    assert_eq!(owner_a.phase(), OwnerPhase::Open);
    assert_eq!(owner_a.len(), 4);
    assert!(!owner_a.is_empty());

    let key_parent = owner_a
        .key(&domain_a, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_subset = owner_a
        .key(&domain_a, &subset, &[SpaceAxisValue::Int(3)])
        .unwrap();
    assert_eq!(key_parent, key_subset);

    let handle_1 = owner_a.handle(&key_parent).unwrap();
    let handle_2 = owner_a.handle(&key_subset).unwrap();
    assert_eq!(handle_1, handle_2);
    assert_eq!(handle_1.generation(), 1);

    let updated = owner_a
        .with_mut(&handle_1, |worker| {
            worker.count += 7;
            worker.count
        })
        .unwrap();
    assert_eq!(updated, 7);

    // Second handle and fresh lookup observe the mutation.
    assert_eq!(owner_a.with_ref(&handle_2, |w| w.count).unwrap(), 7);
    let handle_3 = owner_a.handle(&key_subset).unwrap();
    assert_eq!(owner_a.with_ref(&handle_3, |w| w.count).unwrap(), 7);

    // Separate owner holds completely isolated state and rejects cross-owner handles/domains.
    let key_b = owner_b
        .key(&domain_b, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let handle_b = owner_b.handle(&key_b).unwrap();
    assert_eq!(owner_b.with_ref(&handle_b, |w| w.count).unwrap(), 0);
    assert_eq!(
        owner_b.key(&domain_a, &parent, &[SpaceAxisValue::Int(3)]),
        Err(OwnerLifecycleError::Key(OwnerKeyError::DomainMismatch))
    );
    assert_eq!(
        owner_b.with_ref(&handle_1, |w| w.count),
        Err(OwnerLifecycleError::StaleHandle)
    );
    assert_eq!(
        owner_b.with_mut(&handle_1, |w| w.count += 1),
        Err(OwnerLifecycleError::StaleHandle)
    );
    assert_eq!(
        owner_b.handle(&key_parent),
        Err(OwnerLifecycleError::Key(OwnerKeyError::DomainMismatch))
    );
}

#[test]
fn rejects_simultaneous_and_reentrant_forbidden_mutation_without_corruption() {
    let (types, parent, _) = fixture_with_holes();
    let (domain, owner) = make_owner(&types, &parent);
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_5 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(5)])
        .unwrap();
    let h3 = owner.handle(&key_3).unwrap();
    let h5 = owner.handle(&key_5).unwrap();

    // Same-thread re-entrant mutation and read during with_mut are rejected cleanly.
    owner
        .with_mut(&h3, |worker| {
            worker.count = 11;
            assert_eq!(
                owner.with_mut(&h3, |w| w.count = 99),
                Err(OwnerLifecycleError::ConcurrentMutation)
            );
            assert_eq!(
                owner.with_ref(&h3, |w| w.count),
                Err(OwnerLifecycleError::ConcurrentMutation)
            );
            // Independent sibling remains accessible while key 3 is mutating.
            assert_eq!(
                owner
                    .with_mut(&h5, |sibling| {
                        sibling.count = 5;
                        sibling.count
                    })
                    .unwrap(),
                5
            );
        })
        .unwrap();
    assert_eq!(owner.with_ref(&h3, |w| w.count).unwrap(), 11);
    assert_eq!(owner.with_ref(&h5, |w| w.count).unwrap(), 5);

    // Same-thread re-entrant mutation during with_ref is rejected cleanly.
    owner
        .with_ref(&h3, |worker| {
            assert_eq!(worker.count, 11);
            assert_eq!(
                owner.with_mut(&h3, |w| w.count = 42),
                Err(OwnerLifecycleError::ConcurrentMutation)
            );
        })
        .unwrap();
    assert_eq!(owner.with_ref(&h3, |w| w.count).unwrap(), 11);

    // Cross-thread simultaneous mutation is rejected while the holder mutates.
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let owner_ref = &owner;
        let h3_ref = &h3;
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let holder = scope.spawn(move || {
            owner_ref
                .with_mut(h3_ref, |w| {
                    entered_c.wait();
                    w.count += 100;
                    release_c.wait();
                })
                .unwrap();
        });
        entered.wait();
        let contender_mut = owner.with_mut(&h3, |w| w.count = 999);
        let contender_ref = owner.with_ref(&h3, |w| w.count);
        release.wait();
        holder.join().unwrap();
        assert_eq!(contender_mut, Err(OwnerLifecycleError::ConcurrentMutation));
        assert_eq!(contender_ref, Err(OwnerLifecycleError::ConcurrentMutation));
    });
    assert_eq!(owner.with_ref(&h3, |w| w.count).unwrap(), 111);
}

#[test]
fn close_is_idempotent_runs_lifo_once_and_rejects_lookup_during_close() {
    let (types, parent, subset) = fixture_with_holes();
    let (domain, owner) = make_owner(&types, &parent);
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let handle_3 = owner.handle(&key_3).unwrap();
    owner.with_mut(&handle_3, |w| w.count = 23).unwrap();

    // Forged stale handle with wrong generation.
    let forged = EntryHandle {
        key: key_3.clone(),
        generation: 99,
    };
    assert_eq!(
        owner.with_ref(&forged, |w| w.count),
        Err(OwnerLifecycleError::StaleHandle)
    );

    let mut cancelled = Vec::new();
    let done_token = owner
        .begin_pending(Some(&key_3), "already-finished", || {
            panic!("completed pending work must not cancel")
        })
        .unwrap();
    assert!(owner.complete_pending(done_token));
    assert!(!owner.complete_pending(done_token));

    let pending_1 = owner
        .begin_pending(None, "job-1", {
            let mut log = Vec::new();
            move || {
                log.push("job-1");
                PendingCancelOutcome::Cancelled
            }
        })
        .unwrap();
    assert!(pending_1 != done_token);
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_flag_c = Arc::clone(&cancel_flag);
    owner
        .begin_pending(Some(&key_3), "job-2", move || {
            cancel_flag_c.store(true, Ordering::SeqCst);
            PendingCancelOutcome::Cancelled
        })
        .unwrap();

    let mut destroyed = Vec::new();
    let mut saw_closing = false;
    let first_report = owner.close(|key, worker| {
        if !saw_closing {
            saw_closing = true;
            assert_eq!(owner.phase(), OwnerPhase::Closing);
            // Lookup, handle, mutation, and new pending work are all rejected during close.
            assert_eq!(
                owner.key(&domain, &subset, &[SpaceAxisValue::Int(3)]),
                Err(OwnerLifecycleError::OwnerClosed)
            );
            assert_eq!(owner.handle(&key_3), Err(OwnerLifecycleError::OwnerClosed));
            assert_eq!(
                owner.with_ref(&handle_3, |w| w.count),
                Err(OwnerLifecycleError::OwnerClosed)
            );
            assert_eq!(
                owner.with_mut(&handle_3, |w| w.count = 0),
                Err(OwnerLifecycleError::OwnerClosed)
            );
            assert_eq!(
                owner.begin_pending(None, "late", || PendingCancelOutcome::Cancelled),
                Err(OwnerLifecycleError::OwnerClosed)
            );
            // Re-entrant close does not deadlock or report clean success.
            let nested = owner.close(|_, _| CloseOutcome::Confirmed);
            assert!(!nested.is_clean());
            assert_eq!(nested.unconfirmed.len(), 1);
            cancelled.push("saw-closing");
        }
        destroyed.push((key.ordinal().clone(), worker.coord, worker.count));
        CloseOutcome::Confirmed
    });

    assert!(saw_closing);
    assert!(cancel_flag.load(Ordering::SeqCst));
    assert_eq!(cancelled, vec!["saw-closing"]);
    assert_eq!(owner.phase(), OwnerPhase::Closed);
    assert!(first_report.is_clean());
    assert_eq!(first_report.confirmed_entries, 4);
    assert_eq!(first_report.cancelled_pending, 2);
    assert!(first_report.errors.is_empty());
    assert!(first_report.unconfirmed.is_empty());
    // Strict LIFO reverse creation order: [5, 3, 2, 0].
    assert_eq!(
        destroyed,
        vec![
            (SpaceCount::from(3_u128), 5, 0),
            (SpaceCount::from(2_u128), 3, 23),
            (SpaceCount::from(1_u128), 2, 0),
            (SpaceCount::from(0_u128), 0, 0),
        ]
    );

    // Calling close() a second time is idempotent and runs zero additional teardowns.
    let mut second_calls = 0_usize;
    let second_report = owner.close(|_, _| {
        second_calls += 1;
        CloseOutcome::Confirmed
    });
    assert_eq!(second_calls, 0);
    assert_eq!(second_report, first_report);
    assert_eq!(owner.report(), Some(first_report));

    // Post-close lookups and handles remain rejected.
    assert_eq!(owner.handle(&key_3), Err(OwnerLifecycleError::OwnerClosed));
    assert_eq!(
        owner.with_mut(&handle_3, |w| w.count = 1),
        Err(OwnerLifecycleError::OwnerClosed)
    );
}

#[test]
fn close_preserves_errors_and_unconfirmed_shutdown_honestly() {
    let (types, parent, _) = fixture_with_holes();
    let (domain, owner) = make_owner(&types, &parent);
    let key_0 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();

    owner
        .begin_pending(None, "pending-err", || {
            PendingCancelOutcome::Failed("cancel-boom")
        })
        .unwrap();
    owner
        .begin_pending(Some(&key_0), "pending-hang", || {
            PendingCancelOutcome::Unconfirmed {
                reason: "backend did not ack cancel".to_owned(),
                error: Some("ack-timeout"),
            }
        })
        .unwrap();

    let mut destroyed = Vec::new();
    let report = owner.close(|key, worker| {
        destroyed.push(worker.coord);
        match worker.coord {
            3 => CloseOutcome::Failed("close-3-failed"),
            2 => CloseOutcome::Unconfirmed {
                reason: "worker-2 still draining".to_owned(),
                error: Some("worker-2-err"),
            },
            0 => CloseOutcome::Unconfirmed {
                reason: "worker-0 awaiting ack".to_owned(),
                error: None,
            },
            _ => {
                assert_ne!(key, &key_3);
                CloseOutcome::Confirmed
            }
        }
    });

    // Teardown did not abort early; every entry ran LIFO exactly once.
    assert_eq!(destroyed, vec![5, 3, 2, 0]);
    assert!(!report.is_clean());
    assert_eq!(report.confirmed_entries, 1);
    assert_eq!(report.cancelled_pending, 0);
    assert_eq!(report.errors.len(), 4);
    assert_eq!(report.unconfirmed.len(), 3);

    // Repeated close returns the exact same dirty report without running cleanup again.
    let second = owner.close(|_, _| panic!("must not destroy twice"));
    assert_eq!(second, report);
    assert!(!second.is_clean());

    // Confirming worker 0 (no error) removes it from unconfirmed and increments confirmed_entries.
    assert!(owner.confirm_unconfirmed(&key_0));
    assert!(!owner.confirm_unconfirmed(&key_0));
    let after_0 = owner.report().unwrap();
    assert_eq!(after_0.confirmed_entries, 2);
    assert_eq!(after_0.unconfirmed.len(), 2);
    assert!(!after_0.is_clean());

    // Confirming worker 2 removes its unconfirmed entry, but its error stays preserved.
    assert!(owner.confirm_unconfirmed(&key_2));
    let after_2 = owner.report().unwrap();
    assert_eq!(after_2.confirmed_entries, 2);
    assert_eq!(after_2.unconfirmed.len(), 1);
    assert!(!after_2.is_clean());
    assert!(
        after_2
            .errors
            .iter()
            .any(|err| err.key.as_ref() == Some(&key_2) && err.error == "worker-2-err")
    );
}

#[test]
fn close_waits_for_other_thread_mutation_and_flags_self_borrowed_entry() {
    let (types, parent, _) = fixture_with_holes();
    let (domain, owner) = make_owner(&types, &parent);
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let h3 = owner.handle(&key_3).unwrap();

    // Cross-thread close waits for active mutation to complete before destroying entry 3.
    let entered = Arc::new(Barrier::new(2));
    let mut seen_count = None;
    std::thread::scope(|scope| {
        let owner_ref = &owner;
        let h3_ref = &h3;
        let entered_c = Arc::clone(&entered);
        let mutator = scope.spawn(move || {
            owner_ref
                .with_mut(h3_ref, |w| {
                    entered_c.wait();
                    w.count = 55;
                })
                .unwrap();
        });
        entered.wait();
        let report = owner.close(|_, worker| {
            if worker.coord == 3 {
                seen_count = Some(worker.count);
            }
            CloseOutcome::Confirmed
        });
        mutator.join().unwrap();
        assert!(report.is_clean());
        assert_eq!(report.confirmed_entries, 4);
    });
    assert_eq!(seen_count, Some(55));

    // Re-entrant close while holding a borrow on the same thread avoids deadlock
    // and marks the borrowed entry unconfirmed instead of destroying under &mut T.
    let (domain_2, owner_2) = make_owner(&types, &parent);
    let key_2 = owner_2
        .key(&domain_2, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let h2 = owner_2.handle(&key_2).unwrap();
    let mut destroyed = Vec::new();
    let report = owner_2
        .with_mut(&h2, |w| {
            w.count = 9;
            owner_2.close(|_, worker| {
                destroyed.push(worker.coord);
                CloseOutcome::Confirmed
            })
        })
        .unwrap();
    assert_eq!(destroyed, vec![5, 3, 0]);
    assert!(!report.is_clean());
    assert_eq!(report.confirmed_entries, 3);
    assert_eq!(report.unconfirmed.len(), 1);
    assert_eq!(report.unconfirmed[0].key.as_ref(), Some(&key_2));
    // Self-borrowed entry never ran its destructor, so confirm_unconfirmed refuses it.
    assert!(!owner_2.confirm_unconfirmed(&key_2));
}
