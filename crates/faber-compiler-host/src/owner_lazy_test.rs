use super::*;
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateExpr,
};
use radix_types::{DefId, IndexExpr, Primitive, TypeTable};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

#[derive(Debug, PartialEq, Eq)]
struct Item {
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

fn empty_fixture() -> (TypeTable, SpaceRef) {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(2));
    let axis = SpaceAxisSpec {
        def_id: DefId(20),
        origin: None,
        name: Symbol(2),
        order: 0,
        ty: types.primitive(Primitive::Int),
        domain: SpaceAxisDomain::Values((0..2).map(SpaceAxisValue::Int).collect()),
        extent,
        requires_runtime_uniqueness_check: false,
    };
    let spec = SpaceDomainSpec {
        space_def_id: DefId(2),
        type_param_names: vec![],
        axes: vec![axis],
        methods: vec![],
        predicate: SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(0))),
            }),
            rhs: Box::new(SpacePredicateExpr::Binary {
                op: SpacePredicateBinOp::Eq,
                lhs: Box::new(SpacePredicateExpr::Axis(0)),
                rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
            }),
        },
    };
    types.register_space_domain(DefId(2), spec);
    (types, SpaceRef::Named(DefId(2)))
}

fn make_owner(
    domain: &OwnerDomain<'_>,
) -> (
    LazyOwner<Item, &'static str, &'static str>,
    Arc<Mutex<Vec<i128>>>,
) {
    let destroyed = Arc::new(Mutex::new(Vec::new()));
    let destroyed_c = Arc::clone(&destroyed);
    let owner = LazyOwner::new(domain, move |_key, item: Item| {
        destroyed_c.lock().unwrap().push(item.coord);
        CloseOutcome::Confirmed
    });
    (owner, destroyed)
}

#[test]
fn pure_queries_and_empty_owner_invoke_zero_factories() {
    let (types, parent, subset) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let other_domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, destroyed) = make_owner(&domain);

    assert_eq!(owner.phase(), OwnerPhase::Open);
    assert_eq!(owner.ready_count(), 0);

    let key_parent = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_subset = owner
        .key(&domain, &subset, &[SpaceAxisValue::Int(3)])
        .unwrap();
    assert_eq!(key_parent, key_subset);

    // Excluded hole and foreign domain rejected cleanly.
    assert_eq!(
        owner.key(&domain, &parent, &[SpaceAxisValue::Int(1)]),
        Err(LazyOwnerError::Key(OwnerKeyError::InvalidPoint))
    );
    assert_eq!(
        owner.key(&other_domain, &parent, &[SpaceAxisValue::Int(3)]),
        Err(LazyOwnerError::Key(OwnerKeyError::DomainMismatch))
    );

    assert_eq!(owner.entry_state(&key_parent), Ok(LazyEntryState::Vacant));
    assert_eq!(owner.get(&key_parent), Err(LazyOwnerError::NotInitialized));
    assert_eq!(
        owner.retry(&key_parent, |_, _| panic!(
            "must not call factory on vacant retry"
        )),
        Err(LazyOwnerError::NotFailed)
    );
    assert_eq!(owner.ready_count(), 0);

    let report = owner.close();
    assert!(report.is_clean());
    assert_eq!(report.confirmed_entries, 0);
    assert!(destroyed.lock().unwrap().is_empty());

    // Empty domain rejects all keys and closes cleanly.
    let (empty_types, empty_ref) = empty_fixture();
    let empty_domain = OwnerDomain::new(&empty_types, empty_ref.clone(), 16).unwrap();
    let (empty_owner, empty_destroyed) = make_owner(&empty_domain);
    assert_eq!(
        empty_owner.key(&empty_domain, &empty_ref, &[SpaceAxisValue::Int(0)]),
        Err(LazyOwnerError::Key(OwnerKeyError::InvalidPoint))
    );
    let empty_report = empty_owner.close();
    assert!(empty_report.is_clean());
    assert_eq!(empty_report.confirmed_entries, 0);
    assert!(empty_destroyed.lock().unwrap().is_empty());
}

#[test]
fn simultaneous_requests_run_one_factory_and_expose_no_partial_result() {
    let (types, parent, subset) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let domain_b = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, _) = make_owner(&domain);
    let (owner_b, _) = make_owner(&domain_b);

    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_3_subset = owner
        .key(&domain, &subset, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    let (h1, h2) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let key_a = &key_3;
        let key_b = &key_3_subset;
        let calls_c = Arc::clone(&calls);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let t1 = scope.spawn(move || {
            owner_ref
                .get_or_init(key_a, |_, _| {
                    calls_c.fetch_add(1, Ordering::SeqCst);
                    entered_c.wait();
                    release_c.wait();
                    Ok(Item { coord: 3, count: 0 })
                })
                .unwrap()
        });

        entered.wait();
        // While constructing: no partial value exposed, entry state is Constructing.
        assert_eq!(owner.entry_state(&key_3), Ok(LazyEntryState::Constructing));
        assert_eq!(owner.get(&key_3), Err(LazyOwnerError::NotInitialized));
        assert_eq!(owner.ready_count(), 0);

        let t2 = scope.spawn(move || {
            owner_ref
                .get_or_init(key_b, |_, _| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(Item {
                        coord: 3,
                        count: 99,
                    })
                })
                .unwrap()
        });

        assert!(owner.wait_for_waiters(&key_3, 1));
        assert_eq!(owner.waiter_count(&key_3), 1);
        release.wait();
        (t1.join().unwrap(), t2.join().unwrap())
    });

    assert_eq!(h1, h2);
    assert_eq!(owner.ready_count(), 1);
    assert_eq!(owner.entry_state(&key_3), Ok(LazyEntryState::Ready));
    assert_eq!(
        owner.retry(&key_3, |_, _| panic!("must not retry ready entry")),
        Err(LazyOwnerError::AlreadyInitialized)
    );

    owner.with_mut(&h1, |item| item.count = 42).unwrap();
    assert_eq!(owner.with_ref(&h2, |item| item.count).unwrap(), 42);
    let h3 = owner.get(&key_3_subset).unwrap();
    assert_eq!(owner.with_ref(&h3, |item| item.count).unwrap(), 42);

    // Second owner is isolated.
    let key_b = owner_b
        .key(&domain_b, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let hb = owner_b
        .get_or_init(&key_b, |_, _| Ok(Item { coord: 3, count: 7 }))
        .unwrap();
    assert_eq!(owner_b.with_ref(&hb, |i| i.count).unwrap(), 7);
    assert_eq!(
        owner_b.with_ref(&h1, |i| i.count),
        Err(LazyOwnerError::StaleHandle)
    );
}

#[test]
fn cancel_one_waiter_leaves_other_waiter_and_factory_intact() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, _) = make_owner(&domain);
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();

    // Pre-cancelled waiter returns Cancelled without starting construction.
    let pre = owner.new_waiter().unwrap();
    assert!(owner.cancel_waiter(&pre));
    assert_eq!(
        owner.get_or_init_with_cancel(&key_2, &pre, |_, _| panic!("pre-cancelled must not run")),
        Err(LazyOwnerError::Cancelled)
    );
    assert_eq!(owner.entry_state(&key_2), Ok(LazyEntryState::Vacant));

    let ticket_a = owner.new_waiter().unwrap();
    let ticket_b = owner.new_waiter().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    let (r1, r2, r3) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let key_ref = &key_2;
        let calls_c = Arc::clone(&calls);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let t1 = scope.spawn(move || {
            owner_ref.get_or_init(key_ref, |_, _| {
                calls_c.fetch_add(1, Ordering::SeqCst);
                entered_c.wait();
                release_c.wait();
                Ok(Item {
                    coord: 2,
                    count: 19,
                })
            })
        });

        entered.wait();
        let ta = &ticket_a;
        let tb = &ticket_b;
        let t2 = scope.spawn(move || {
            owner_ref.get_or_init_with_cancel(key_ref, ta, |_, _| {
                panic!("waiter A must not start factory")
            })
        });
        let t3 = scope.spawn(move || {
            owner_ref.get_or_init_with_cancel(key_ref, tb, |_, _| {
                panic!("waiter B must not start factory")
            })
        });

        assert!(owner.wait_for_waiters(&key_2, 2));
        assert!(owner.cancel_waiter(&ticket_a));
        let res_a = t2.join().unwrap();
        assert_eq!(owner.waiter_count(&key_2), 1);

        release.wait();
        (t1.join().unwrap(), res_a, t3.join().unwrap())
    });

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(r2, Err(LazyOwnerError::Cancelled));
    let h1 = r1.unwrap();
    let h3 = r3.unwrap();
    assert_eq!(h1, h3);
    assert_eq!(owner.with_ref(&h3, |item| item.count).unwrap(), 19);
}

#[test]
fn cancel_last_waiter_leaves_attempt_running_while_owner_open() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, destroyed) = make_owner(&domain);
    let key_5 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(5)])
        .unwrap();

    let guard = match owner.claim_attempt(&key_5).unwrap() {
        LazyClaim::Start(guard) => guard,
        _ => panic!("expected Start"),
    };
    let ticket = owner.new_waiter().unwrap();
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    std::thread::scope(|scope| {
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let worker = scope.spawn(move || {
            guard.run(|_, _| {
                entered_c.wait();
                release_c.wait();
                Ok(Item {
                    coord: 5,
                    count: 88,
                })
            })
        });

        entered.wait();
        let owner_ref = &owner;
        let key_ref = &key_5;
        let ticket_ref = &ticket;
        let waiter = scope.spawn(move || owner_ref.wait_attempt(key_ref, ticket_ref));

        assert!(owner.wait_for_waiters(&key_5, 1));
        assert!(owner.cancel_waiter(&ticket));
        assert_eq!(waiter.join().unwrap(), Err(LazyOwnerError::Cancelled));
        // Zero waiters remain, yet the attempt is still running while the owner is open.
        assert_eq!(owner.waiter_count(&key_5), 0);
        assert_eq!(owner.entry_state(&key_5), Ok(LazyEntryState::Constructing));

        release.wait();
        let worker_handle = worker.join().unwrap().unwrap();
        let peeked = owner.get(&key_5).unwrap();
        assert_eq!(worker_handle, peeked);
        assert_eq!(owner.with_ref(&peeked, |item| item.count).unwrap(), 88);
    });

    assert!(destroyed.lock().unwrap().is_empty());
    let report = owner.close();
    assert!(report.is_clean());
    assert_eq!(report.confirmed_entries, 1);
    assert_eq!(*destroyed.lock().unwrap(), vec![5]);

    // Sibling branch: cancel last waiter, then close owner before factory finishes ->
    // late Ok is destroyed and never published.
    let domain_2 = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner_2, destroyed_2) = make_owner(&domain_2);
    let key_3 = owner_2
        .key(&domain_2, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let guard_2 = match owner_2.claim_attempt(&key_3).unwrap() {
        LazyClaim::Start(guard) => guard,
        _ => panic!("expected Start"),
    };
    let ticket_2 = owner_2.new_waiter().unwrap();
    let entered_2 = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let entered_c = Arc::clone(&entered_2);
        let worker = scope.spawn(move || {
            guard_2.run(|_, cancel| {
                entered_c.wait();
                cancel.wait_cancelled();
                Ok(Item { coord: 3, count: 7 })
            })
        });
        entered_2.wait();
        let owner_ref = &owner_2;
        let key_ref = &key_3;
        let ticket_ref = &ticket_2;
        let waiter = scope.spawn(move || owner_ref.wait_attempt(key_ref, ticket_ref));
        assert!(owner_2.wait_for_waiters(&key_3, 1));
        assert!(owner_2.cancel_waiter(&ticket_2));
        assert_eq!(waiter.join().unwrap(), Err(LazyOwnerError::Cancelled));
        assert_eq!(owner_2.waiter_count(&key_3), 0);

        let close_report = owner_2.close();
        assert_eq!(worker.join().unwrap(), Err(LazyOwnerError::OwnerClosed));
        assert!(close_report.is_clean());
        assert_eq!(close_report.confirmed_entries, 1);
        assert_eq!(owner_2.ready_count(), 0);
        assert_eq!(*destroyed_2.lock().unwrap(), vec![3]);
    });
}

#[test]
fn failure_is_cached_until_explicit_retry_and_panic_or_drop_contained() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, _) = make_owner(&domain);
    let key_0 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();

    // Concurrent waiters share failure; subsequent calls observe cache without re-running.
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let (r1, r2) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let key_ref = &key_0;
        let calls_c = Arc::clone(&calls);
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let t1 = scope.spawn(move || {
            owner_ref.get_or_init(key_ref, |_, _| {
                calls_c.fetch_add(1, Ordering::SeqCst);
                entered_c.wait();
                release_c.wait();
                Err("init-boom")
            })
        });
        entered.wait();
        let t2 = scope.spawn(move || {
            owner_ref.get_or_init(key_ref, |_, _| panic!("must join active failing attempt"))
        });
        assert!(owner.wait_for_waiters(&key_0, 1));
        release.wait();
        (t1.join().unwrap(), t2.join().unwrap())
    });
    assert_eq!(
        r1,
        Err(LazyOwnerError::InitFailed(InitFailure::Factory(
            "init-boom"
        )))
    );
    assert_eq!(
        r2,
        Err(LazyOwnerError::InitFailed(InitFailure::Factory(
            "init-boom"
        )))
    );
    assert_eq!(owner.entry_state(&key_0), Ok(LazyEntryState::Failed));
    assert_eq!(
        owner.get(&key_0),
        Err(LazyOwnerError::InitFailed(InitFailure::Factory(
            "init-boom"
        )))
    );
    assert_eq!(
        owner.get_or_init(&key_0, |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Item { coord: 0, count: 1 })
        }),
        Err(LazyOwnerError::InitFailed(InitFailure::Factory(
            "init-boom"
        )))
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Explicit retry succeeds.
    let h0 = owner
        .retry(&key_0, |_, _| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Item {
                coord: 0,
                count: 12,
            })
        })
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(owner.with_ref(&h0, |i| i.count).unwrap(), 12);

    // Panicking factory is contained as InitFailure::Panicked and retryable.
    let panicked = owner.get_or_init(&key_2, |_, _| -> Result<Item, &'static str> {
        panic!("factory boom")
    });
    assert_eq!(
        panicked,
        Err(LazyOwnerError::InitFailed(InitFailure::Panicked))
    );
    assert_eq!(owner.entry_state(&key_2), Ok(LazyEntryState::Failed));
    let h2 = owner
        .retry(&key_2, |_, _| {
            Ok(Item {
                coord: 2,
                count: 20,
            })
        })
        .unwrap();
    assert_eq!(owner.with_ref(&h2, |i| i.count).unwrap(), 20);

    // Dropped AttemptGuard settles as Abandoned and is retryable.
    {
        let guard = match owner.claim_attempt(&key_3).unwrap() {
            LazyClaim::Start(g) => g,
            _ => panic!("expected Start"),
        };
        drop(guard);
    }
    assert_eq!(
        owner.get(&key_3),
        Err(LazyOwnerError::InitFailed(InitFailure::Abandoned))
    );
    let h3 = owner
        .retry(&key_3, |_, _| {
            Ok(Item {
                coord: 3,
                count: 30,
            })
        })
        .unwrap();
    assert_eq!(owner.with_ref(&h3, |i| i.count).unwrap(), 30);
}

#[test]
fn independent_key_progresses_and_ready_sibling_accessible_during_construction() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, _) = make_owner(&domain);
    let key_0 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_5 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(5)])
        .unwrap();

    let h0 = owner
        .get_or_init(&key_0, |_, _| Ok(Item { coord: 0, count: 1 }))
        .unwrap();
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));

    let h2 = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let k2 = &key_2;
        let h0_ref = &h0;
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let t1 = scope.spawn(move || {
            owner_ref
                .get_or_init(k2, |_, _| {
                    // Ready sibling can be read/mutated while key 2 constructs.
                    owner_ref.with_mut(h0_ref, |i| i.count += 10).unwrap();
                    entered_c.wait();
                    release_c.wait();
                    Ok(Item { coord: 2, count: 2 })
                })
                .unwrap()
        });

        entered.wait();
        // Completely independent key 5 constructs, mutates, and reads before key 2 finishes.
        let h5 = owner
            .get_or_init(&key_5, |_, _| Ok(Item { coord: 5, count: 5 }))
            .unwrap();
        owner.with_mut(&h5, |i| i.count += 50).unwrap();
        assert_eq!(owner.with_ref(&h5, |i| i.count).unwrap(), 55);
        assert_eq!(owner.entry_state(&key_2), Ok(LazyEntryState::Constructing));

        release.wait();
        t1.join().unwrap()
    });

    assert_eq!(owner.with_ref(&h0, |i| i.count).unwrap(), 11);
    assert_eq!(owner.with_ref(&h2, |i| i.count).unwrap(), 2);
}

#[test]
fn recursive_lookup_and_cross_key_cycle_rejected_without_deadlock() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, _) = make_owner(&domain);
    let key_0 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();

    // Direct same-key recursion and indirect same-thread A -> B -> A cycle.
    let h0 = owner
        .get_or_init(&key_0, |_, _| {
            assert_eq!(
                owner.get_or_init(&key_0, |_, _| panic!("self-recursion must not run")),
                Err(LazyOwnerError::RecursiveInit)
            );
            assert!(matches!(
                owner.claim_attempt(&key_0),
                Err(LazyOwnerError::RecursiveInit)
            ));
            let hb = owner
                .get_or_init(&key_2, |_, _| {
                    assert_eq!(
                        owner.get_or_init(&key_0, |_, _| panic!("A->B->A must reject")),
                        Err(LazyOwnerError::RecursiveInit)
                    );
                    Ok(Item { coord: 2, count: 2 })
                })
                .unwrap();
            assert_eq!(owner.with_ref(&hb, |i| i.count).unwrap(), 2);
            Ok(Item { coord: 0, count: 1 })
        })
        .unwrap();
    assert_eq!(owner.with_ref(&h0, |i| i.count).unwrap(), 1);

    // Cross-thread 2-key cycle: T1 holds key_3 waiting on key_5; T2 holds key_5 tries key_3.
    let key_5 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(5)])
        .unwrap();
    let both_started = Arc::new(Barrier::new(2));
    let (r3, r5) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let k3 = &key_3;
        let k5 = &key_5;
        let started_1 = Arc::clone(&both_started);
        let t1 = scope.spawn(move || {
            owner_ref.get_or_init(k3, |_, _| {
                started_1.wait();
                let dep = owner_ref
                    .get_or_init(k5, |_, _| panic!("must join T2's attempt"))
                    .unwrap();
                let count = owner_ref.with_ref(&dep, |i| i.count).unwrap();
                Ok(Item {
                    coord: 3,
                    count: count + 1,
                })
            })
        });
        let started_2 = Arc::clone(&both_started);
        let t2 = scope.spawn(move || {
            owner_ref.get_or_init(k5, |_, _| {
                started_2.wait();
                assert!(owner_ref.wait_for_waiters(k5, 1));
                let cycle = owner_ref.get_or_init(k3, |_, _| panic!("cycle must not start"));
                assert_eq!(cycle, Err(LazyOwnerError::RecursiveInit));
                Ok(Item {
                    coord: 5,
                    count: 10,
                })
            })
        });
        (t1.join().unwrap(), t2.join().unwrap())
    });
    assert_eq!(owner.with_ref(&r5.unwrap(), |i| i.count).unwrap(), 10);
    assert_eq!(owner.with_ref(&r3.unwrap(), |i| i.count).unwrap(), 11);
}

#[test]
fn close_during_construction_drains_cooperatively_and_destroys_lifo() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, destroyed) = make_owner(&domain);
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_5 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(5)])
        .unwrap();

    // Create in order [5, 2]; LIFO close must destroy [2, 5].
    let h5 = owner
        .get_or_init(&key_5, |_, _| Ok(Item { coord: 5, count: 5 }))
        .unwrap();
    let _h2 = owner
        .get_or_init(&key_2, |_, _| Ok(Item { coord: 2, count: 2 }))
        .unwrap();

    let entered = Arc::new(Barrier::new(2));
    let (factory_res, waiter_res, report) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let k3 = &key_3;
        let entered_c = Arc::clone(&entered);
        let t1 = scope.spawn(move || {
            owner_ref.get_or_init(k3, |_, cancel| {
                entered_c.wait();
                cancel.wait_cancelled();
                // Return Ok after cancel: must be disposed, never published.
                Ok(Item {
                    coord: 3,
                    count: 99,
                })
            })
        });
        entered.wait();
        let t2 = scope.spawn(move || {
            owner_ref.get_or_init(k3, |_, _| panic!("must join constructing attempt"))
        });
        assert!(owner.wait_for_waiters(&key_3, 1));
        let report = owner.close();
        (t1.join().unwrap(), t2.join().unwrap(), report)
    });

    assert_eq!(factory_res, Err(LazyOwnerError::OwnerClosed));
    assert_eq!(waiter_res, Err(LazyOwnerError::OwnerClosed));
    assert_eq!(owner.phase(), OwnerPhase::Closed);
    assert_eq!(owner.ready_count(), 0);
    assert!(report.is_clean());
    assert_eq!(report.confirmed_entries, 3);
    assert_eq!(*destroyed.lock().unwrap(), vec![2, 5, 3]);
    assert_eq!(
        owner.with_ref(&h5, |i| i.count),
        Err(LazyOwnerError::OwnerClosed)
    );
    assert_eq!(owner.get(&key_3), Err(LazyOwnerError::OwnerClosed));

    // Second close is idempotent and runs zero extra teardowns.
    assert_eq!(owner.close(), report);
    assert_eq!(*destroyed.lock().unwrap(), vec![2, 5, 3]);
}

#[test]
fn close_nowait_disposes_late_ok_and_reentrant_close_avoids_deadlock() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let destroyed = Arc::new(Mutex::new(Vec::new()));
    let destroyed_c = Arc::clone(&destroyed);
    let owner: LazyOwner<Item, &'static str, &'static str> =
        LazyOwner::new(&domain, move |_, item: Item| {
            destroyed_c.lock().unwrap().push(item.coord);
            if item.coord == 3 {
                CloseOutcome::Failed("late-destroy-failed")
            } else {
                CloseOutcome::Confirmed
            }
        });
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let (factory_res, waiter_res, initial_report) = std::thread::scope(|scope| {
        let owner_ref = &owner;
        let k3 = &key_3;
        let entered_c = Arc::clone(&entered);
        let release_c = Arc::clone(&release);
        let t1 = scope.spawn(move || {
            owner_ref.get_or_init(k3, |_, cancel| {
                entered_c.wait();
                release_c.wait();
                assert!(cancel.is_cancelled());
                Ok(Item { coord: 3, count: 1 })
            })
        });
        entered.wait();
        let t2 = scope.spawn(move || owner_ref.get_or_init(k3, |_, _| panic!("must join attempt")));
        assert!(owner.wait_for_waiters(&key_3, 1));
        let initial = owner.close_nowait();
        assert!(!initial.is_clean());
        assert_eq!(initial.unconfirmed.len(), 1);
        assert_eq!(initial.unconfirmed[0].key.as_ref(), Some(&key_3));
        // Destructor has not run yet, so confirm_unconfirmed must refuse.
        assert!(!owner.confirm_unconfirmed(&key_3));

        release.wait();
        (t1.join().unwrap(), t2.join().unwrap(), initial)
    });

    assert_eq!(factory_res, Err(LazyOwnerError::OwnerClosed));
    assert_eq!(waiter_res, Err(LazyOwnerError::OwnerClosed));
    assert_eq!(*destroyed.lock().unwrap(), vec![3]);
    assert_eq!(initial_report.confirmed_entries, 0);
    // Once late factory settled, unconfirmed cleared and cleanup error preserved.
    let updated = owner.report().unwrap();
    assert!(updated.unconfirmed.is_empty());
    assert_eq!(updated.errors.len(), 1);
    assert_eq!(updated.errors[0].error, "late-destroy-failed");
    assert!(!updated.is_clean());

    // Re-entrant close inside factory does not deadlock and clears unconfirmed on Err.
    let domain_2 = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner_2, destroyed_2) = make_owner(&domain_2);
    let key_0 = owner_2
        .key(&domain_2, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner_2
        .key(&domain_2, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    owner_2
        .get_or_init(&key_0, |_, _| Ok(Item { coord: 0, count: 1 }))
        .unwrap();
    let res = owner_2.get_or_init(&key_2, |_, _| {
        let nested = owner_2.close();
        assert!(!nested.is_clean());
        assert_eq!(nested.confirmed_entries, 1);
        assert_eq!(nested.unconfirmed.len(), 1);
        assert_eq!(nested.unconfirmed[0].key.as_ref(), Some(&key_2));
        Err("aborted-by-reentrant-close")
    });
    assert_eq!(res, Err(LazyOwnerError::OwnerClosed));
    assert_eq!(*destroyed_2.lock().unwrap(), vec![0]);
    let final_report = owner_2.report().unwrap();
    assert!(final_report.is_clean());
    assert_eq!(final_report.confirmed_entries, 1);
}

#[test]
fn close_and_same_thread_lookup_with_unrun_claim_guard_do_not_hang() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (owner, destroyed) = make_owner(&domain);
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();

    let guard = match owner.claim_attempt(&key_3).unwrap() {
        LazyClaim::Start(guard) => guard,
        _ => panic!("expected Start"),
    };

    // Same-thread re-entry against an unrun guard returns RecursiveInit instead of hanging.
    assert_eq!(
        owner.get_or_init(&key_3, |_, _| panic!("must not start second factory")),
        Err(LazyOwnerError::RecursiveInit)
    );
    let ticket = owner.new_waiter().unwrap();
    assert_eq!(
        owner.wait_attempt(&key_3, &ticket),
        Err(LazyOwnerError::RecursiveInit)
    );

    // close() on the claiming thread with an unrun guard returns unconfirmed promptly.
    let report = owner.close();
    assert!(!report.is_clean());
    assert_eq!(report.confirmed_entries, 0);
    assert_eq!(report.unconfirmed.len(), 1);
    assert_eq!(report.unconfirmed[0].key.as_ref(), Some(&key_3));
    assert!(guard.cancel_token().is_cancelled());
    assert!(!owner.confirm_unconfirmed(&key_3));

    // Dropping the unrun guard clears unconfirmed with no leaked entry.
    drop(guard);
    assert!(destroyed.lock().unwrap().is_empty());
    let settled = owner.report().unwrap();
    assert!(settled.is_clean());
    assert_eq!(settled.confirmed_entries, 0);
    assert!(settled.unconfirmed.is_empty());
}
