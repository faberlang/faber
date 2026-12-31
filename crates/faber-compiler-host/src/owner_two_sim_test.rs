//! Combined Track 6 (#4454) integration proof over the 32-worker, 224-link,
//! 448-endpoint-occurrence topology across two independent simulations.
//!
//! Exercises the actual Rust host owner stack (`OwnerDomain`, `EagerOwner`,
//! `ManagedOwner`, `LazyOwner`, `OwnerAddress`, `PlacementEpoch`,
//! `MockOwnerResolver`, `SessionAdapter`, and `HostedDriver`).

use crate::hosted::HostedSession;
use crate::hosted::driver::{HostedDriver, SessionHandle};
use crate::owner_address::{
    DomainRevision, MockOwnerResolver, OwnerAddress, OwnerId, OwnerResolver, PlacementEpoch,
    PlacementMetadata, ResolveResult, RoutedAddress,
};
use crate::owner_key::{OwnerDomain, OwnerKeyError};
use crate::owner_lazy::{LazyEntryState, LazyOwner, LazyOwnerError};
use crate::owner_lifecycle::{CloseOutcome, ManagedOwner, OwnerLifecycleError, OwnerPhase};
use crate::owner_session_adapter::{SessionAdapter, SessionAdapterError, SessionSlotState};
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceCardinality, SpaceDomainSpec,
    SpacePointValue, SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateProjectionStep,
    SpaceWideCoordinateCodec, WideDensePosition,
};
use radix_types::space_count::SpaceCount;
use radix_types::{DefId, IndexExpr, Primitive, SpaceRef, TypeTable};
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::task::{Context, Poll};

const WORKER_TEAMS: i128 = 4;
const WORKER_SLOTS: i128 = 8;
const WORKER_COUNT: usize = 32;
const LINK_CAPACITY: u128 = 1024;
const LINK_COUNT: usize = 224;
const ENDPOINT_OCCURRENCES: usize = 448;
const DOMAIN_BUDGET: u128 = 4096;

const SYM_TEAM: Symbol = Symbol(1);
const SYM_SLOT: Symbol = Symbol(2);
const SYM_SENDER: Symbol = Symbol(3);
const SYM_RECEIVER: Symbol = Symbol(4);
const SYM_BIT_VALUE: Symbol = Symbol(5);

struct TopologyFixture {
    types: TypeTable,
    worker: SpaceRef,
    link: SpaceRef,
    bit: SpaceRef,
    topology: SpaceRef,
}

fn build_topology_fixture() -> TopologyFixture {
    let mut types = TypeTable::new();
    let uint_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);

    // Worker = team ∈ 0..4, slot ∈ 0..8 (32 points).
    let team_extent = types.intern_index(IndexExpr::Literal(WORKER_TEAMS as u64));
    let slot_extent = types.intern_index(IndexExpr::Literal(WORKER_SLOTS as u64));
    let worker_spec = SpaceDomainSpec {
        space_def_id: DefId(1),
        type_param_names: vec![],
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(101),
                origin: None,
                name: SYM_TEAM,
                order: 0,
                ty: uint_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(WORKER_TEAMS),
                    inclusive: false,
                    step: 1,
                },
                extent: team_extent,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(102),
                origin: None,
                name: SYM_SLOT,
                order: 1,
                ty: uint_ty,
                domain: SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::Int(WORKER_SLOTS),
                    inclusive: false,
                    step: 1,
                },
                extent: slot_extent,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(DefId(1), worker_spec);
    let worker = SpaceRef::Named(DefId(1));
    let worker_pt_ty = types.point(worker.clone());

    // Link = sender: point<Worker>, receiver: point<Worker>,
    //   with sender.team == receiver.team, without sender.slot == receiver.slot (224 links).
    let worker_extent = types.intern_index(IndexExpr::Literal(WORKER_COUNT as u64));
    let link_predicate = SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::And,
        lhs: Box::new(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::Eq,
            lhs: Box::new(SpacePredicateExpr::Projection {
                axis: 0,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: SYM_TEAM,
                }],
                ty: uint_ty,
            }),
            rhs: Box::new(SpacePredicateExpr::Projection {
                axis: 1,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 0,
                    name: SYM_TEAM,
                }],
                ty: uint_ty,
            }),
        }),
        rhs: Box::new(SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::NotEq,
            lhs: Box::new(SpacePredicateExpr::Projection {
                axis: 0,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 1,
                    name: SYM_SLOT,
                }],
                ty: uint_ty,
            }),
            rhs: Box::new(SpacePredicateExpr::Projection {
                axis: 1,
                steps: vec![SpacePredicateProjectionStep::Axis {
                    order: 1,
                    name: SYM_SLOT,
                }],
                ty: uint_ty,
            }),
        }),
    };
    let link_spec = SpaceDomainSpec {
        space_def_id: DefId(2),
        type_param_names: vec![],
        axes: vec![
            SpaceAxisSpec {
                def_id: DefId(201),
                origin: None,
                name: SYM_SENDER,
                order: 0,
                ty: worker_pt_ty,
                domain: SpaceAxisDomain::Space(worker.clone()),
                extent: worker_extent,
                requires_runtime_uniqueness_check: false,
            },
            SpaceAxisSpec {
                def_id: DefId(202),
                origin: None,
                name: SYM_RECEIVER,
                order: 1,
                ty: worker_pt_ty,
                domain: SpaceAxisDomain::Space(worker.clone()),
                extent: worker_extent,
                requires_runtime_uniqueness_check: false,
            },
        ],
        methods: vec![],
        predicate: link_predicate,
    };
    types.register_space_domain(DefId(2), link_spec);
    let link = SpaceRef::Named(DefId(2));

    // Bit = { false, true } (2 points).
    let bit_extent = types.intern_index(IndexExpr::Literal(2));
    let bit_spec = SpaceDomainSpec {
        space_def_id: DefId(3),
        type_param_names: vec![],
        axes: vec![SpaceAxisSpec {
            def_id: DefId(301),
            origin: None,
            name: SYM_BIT_VALUE,
            order: 0,
            ty: bool_ty,
            domain: SpaceAxisDomain::Values(vec![
                SpaceAxisValue::Bool(false),
                SpaceAxisValue::Bool(true),
            ]),
            extent: bit_extent,
            requires_runtime_uniqueness_check: false,
        }],
        methods: vec![],
        predicate: SpacePredicateExpr::bool(true),
    };
    types.register_space_domain(DefId(3), bit_spec);
    let bit = SpaceRef::Named(DefId(3));

    // Topology = Link -> Bit (2^224 members).
    let topology = SpaceRef::Mapping {
        domain: Box::new(link.clone()),
        codomain: Box::new(bit.clone()),
    };

    TopologyFixture {
        types,
        worker,
        link,
        bit,
        topology,
    }
}

fn enumerate_link_endpoints(
    fixture: &TopologyFixture,
) -> Vec<(Vec<SpaceAxisValue>, Vec<SpaceAxisValue>)> {
    let spec = fixture
        .types
        .resolve_space_ref_domain_readonly(&fixture.link)
        .expect("link domain resolves")
        .expect("link domain present");
    let codec = SpaceWideCoordinateCodec::new(&spec, &fixture.types).expect("link codec");
    assert_eq!(codec.layout.capacity.to_u128(), Some(LINK_CAPACITY));

    let mut links = Vec::with_capacity(LINK_COUNT);
    for pos in 0_u128..LINK_CAPACITY {
        let point = codec
            .decode_position(&WideDensePosition(SpaceCount::from(pos)))
            .expect("decode link pos");
        if !point.is_member {
            continue;
        }
        assert_eq!(point.coordinates.len(), 2);
        let SpaceAxisValue::Point(SpacePointValue {
            coordinates: sender,
            ..
        }) = &point.coordinates[0]
        else {
            panic!("expected sender point");
        };
        let SpaceAxisValue::Point(SpacePointValue {
            coordinates: receiver,
            ..
        }) = &point.coordinates[1]
        else {
            panic!("expected receiver point");
        };
        links.push((sender.clone(), receiver.clone()));
    }
    assert_eq!(links.len(), LINK_COUNT);
    links
}

#[derive(Debug)]
struct WorkerState {
    owner_tag: &'static str,
    instance_id: usize,
    ordinal: u128,
    team: i128,
    slot: i128,
    mutations: u64,
}

fn extract_team_slot(coords: &[SpaceAxisValue]) -> (i128, i128) {
    match coords {
        [SpaceAxisValue::Int(team), SpaceAxisValue::Int(slot)] => (*team, *slot),
        _ => panic!("expected (team, slot) coordinates"),
    }
}

fn worker_coords(team: i128, slot: i128) -> [SpaceAxisValue; 2] {
    [SpaceAxisValue::Int(team), SpaceAxisValue::Int(slot)]
}

#[test]
fn two_sim_eager_identity_isolation_and_teardown() {
    let fixture = build_topology_fixture();

    // Pure domain inspection (Worker=32, Link=224, Bit=2 -> 2^224 Topology) triggers zero factory calls.
    let worker_spec = fixture
        .types
        .resolve_space_ref_domain_readonly(&fixture.worker)
        .unwrap()
        .unwrap();
    assert_eq!(
        worker_spec.cardinality_with_budget(&fixture.types, DOMAIN_BUDGET),
        Ok(SpaceCardinality::Exact(SpaceCount::from(
            WORKER_COUNT as u128
        )))
    );
    let link_spec = fixture
        .types
        .resolve_space_ref_domain_readonly(&fixture.link)
        .unwrap()
        .unwrap();
    assert_eq!(
        link_spec.cardinality_with_budget(&fixture.types, DOMAIN_BUDGET),
        Ok(SpaceCardinality::Exact(SpaceCount::from(
            LINK_COUNT as u128
        )))
    );
    let bit_spec = fixture
        .types
        .resolve_space_ref_domain_readonly(&fixture.bit)
        .unwrap()
        .unwrap();
    assert_eq!(
        bit_spec.cardinality_with_budget(&fixture.types, DOMAIN_BUDGET),
        Ok(SpaceCardinality::Exact(SpaceCount::from(2_u128)))
    );
    let link_endpoints = enumerate_link_endpoints(&fixture);
    assert_eq!(link_endpoints.len() * 2, ENDPOINT_OCCURRENCES);

    // Wide mapping domain (Topology = Link -> Bit) is not materialized as an ordinary owner domain.
    assert!(matches!(
        OwnerDomain::new(&fixture.types, fixture.topology.clone(), DOMAIN_BUDGET),
        Err(OwnerKeyError::UnresolvedDomain)
    ));
    // Under-budgeted eager init refuses Worker (capacity 32 > budget 10) before any factory call.
    let tight_calls = AtomicUsize::new(0);
    let tight_worker = OwnerDomain::new(&fixture.types, fixture.worker.clone(), 10).unwrap();
    let tight_init = ManagedOwner::<WorkerState, &'static str>::init(
        tight_worker,
        |_, _| {
            tight_calls.fetch_add(1, Ordering::SeqCst);
            Err::<WorkerState, &'static str>("must not run")
        },
        |_, _| Ok::<(), &'static str>(()),
    );
    assert!(matches!(
        tight_init,
        Err(crate::owner_key::EagerInitError::Domain(
            OwnerKeyError::Unaffordable
        ))
    ));
    assert_eq!(tight_calls.load(Ordering::SeqCst), 0);

    let next_id = AtomicUsize::new(1);
    let factory_calls = AtomicUsize::new(0);
    let teardown_calls = AtomicUsize::new(0);
    assert_eq!(factory_calls.load(Ordering::SeqCst), 0);

    let domain_a = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();
    let domain_b = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();
    assert_eq!(
        domain_a.len().unwrap(),
        SpaceCount::from(WORKER_COUNT as u128)
    );
    assert_eq!(
        domain_b.len().unwrap(),
        SpaceCount::from(WORKER_COUNT as u128)
    );
    assert_eq!(factory_calls.load(Ordering::SeqCst), 0);

    let (domain_a, owner_a) = ManagedOwner::<WorkerState, &'static str>::init(
        domain_a,
        |key, coords| {
            let (team, slot) = extract_team_slot(coords);
            factory_calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, &'static str>(WorkerState {
                owner_tag: "A",
                instance_id: next_id.fetch_add(1, Ordering::SeqCst),
                ordinal: key.ordinal().to_u128().unwrap(),
                team,
                slot,
                mutations: 0,
            })
        },
        |_key, _state| Ok::<(), &'static str>(()),
    )
    .expect("eager init owner A");
    let (domain_b, owner_b) = ManagedOwner::<WorkerState, &'static str>::init(
        domain_b,
        |key, coords| {
            let (team, slot) = extract_team_slot(coords);
            factory_calls.fetch_add(1, Ordering::SeqCst);
            Ok::<_, &'static str>(WorkerState {
                owner_tag: "B",
                instance_id: next_id.fetch_add(1, Ordering::SeqCst),
                ordinal: key.ordinal().to_u128().unwrap(),
                team,
                slot,
                mutations: 0,
            })
        },
        |_key, _state| Ok::<(), &'static str>(()),
    )
    .expect("eager init owner B");

    assert_eq!(owner_a.len(), WORKER_COUNT);
    assert_eq!(owner_b.len(), WORKER_COUNT);
    assert_eq!(factory_calls.load(Ordering::SeqCst), WORKER_COUNT * 2);

    // Resolve all 448 endpoint occurrences per owner with zero additional factory calls.
    let mut seen_a = HashSet::new();
    let mut seen_b = HashSet::new();
    let mut resolutions_a = 0usize;
    let mut resolutions_b = 0usize;
    for (sender, receiver) in &link_endpoints {
        for coords in [sender, receiver] {
            let key_a = owner_a.key(&domain_a, &fixture.worker, coords).unwrap();
            let handle_a = owner_a.handle(&key_a).unwrap();
            owner_a
                .with_ref(&handle_a, |w| {
                    assert_eq!(w.owner_tag, "A");
                    assert_eq!((w.team, w.slot), extract_team_slot(coords));
                    seen_a.insert(w.instance_id);
                })
                .unwrap();
            resolutions_a += 1;

            let key_b = owner_b.key(&domain_b, &fixture.worker, coords).unwrap();
            let handle_b = owner_b.handle(&key_b).unwrap();
            owner_b
                .with_ref(&handle_b, |w| {
                    assert_eq!(w.owner_tag, "B");
                    assert_eq!((w.team, w.slot), extract_team_slot(coords));
                    seen_b.insert(w.instance_id);
                })
                .unwrap();
            resolutions_b += 1;
            assert_ne!(key_a, key_b);
        }
    }
    assert_eq!(resolutions_a, ENDPOINT_OCCURRENCES);
    assert_eq!(resolutions_b, ENDPOINT_OCCURRENCES);
    assert_eq!(seen_a.len(), WORKER_COUNT);
    assert_eq!(seen_b.len(), WORKER_COUNT);
    assert!(seen_a.is_disjoint(&seen_b));
    assert_eq!(factory_calls.load(Ordering::SeqCst), WORKER_COUNT * 2);

    // Mutate one worker in owner A; second handle in A observes it; all others stay unchanged.
    let target = worker_coords(1, 2);
    let key_a = owner_a.key(&domain_a, &fixture.worker, &target).unwrap();
    let h_a1 = owner_a.handle(&key_a).unwrap();
    let h_a2 = owner_a.handle(&key_a).unwrap();
    owner_a
        .with_mut(&h_a1, |w| {
            w.mutations += 1;
        })
        .unwrap();
    assert_eq!(owner_a.with_ref(&h_a2, |w| w.mutations).unwrap(), 1);

    for team in 0..WORKER_TEAMS {
        for slot in 0..WORKER_SLOTS {
            let coords = worker_coords(team, slot);
            let kb = owner_b.key(&domain_b, &fixture.worker, &coords).unwrap();
            let hb = owner_b.handle(&kb).unwrap();
            assert_eq!(owner_b.with_ref(&hb, |w| w.mutations).unwrap(), 0);
            if (team, slot) != (1, 2) {
                let ka = owner_a.key(&domain_a, &fixture.worker, &coords).unwrap();
                let ha = owner_a.handle(&ka).unwrap();
                assert_eq!(owner_a.with_ref(&ha, |w| w.mutations).unwrap(), 0);
            }
        }
    }

    // Close both owners once in LIFO order; second close is idempotent.
    let mut lifo_a = Vec::new();
    let report_a = owner_a.close(|_key, state| {
        teardown_calls.fetch_add(1, Ordering::SeqCst);
        lifo_a.push(state.ordinal);
        CloseOutcome::Confirmed
    });
    let mut lifo_b = Vec::new();
    let report_b = owner_b.close(|_key, state| {
        teardown_calls.fetch_add(1, Ordering::SeqCst);
        lifo_b.push(state.ordinal);
        CloseOutcome::Confirmed
    });
    let expected_lifo: Vec<u128> = (0..WORKER_COUNT as u128).rev().collect();
    assert!(report_a.is_clean());
    assert!(report_b.is_clean());
    assert_eq!(report_a.confirmed_entries, WORKER_COUNT);
    assert_eq!(report_b.confirmed_entries, WORKER_COUNT);
    assert_eq!(lifo_a, expected_lifo);
    assert_eq!(lifo_b, expected_lifo);
    assert_eq!(teardown_calls.load(Ordering::SeqCst), WORKER_COUNT * 2);

    assert_eq!(owner_a.phase(), OwnerPhase::Closed);
    assert_eq!(owner_b.phase(), OwnerPhase::Closed);
    assert_eq!(
        owner_a.close(|_, _| {
            teardown_calls.fetch_add(1, Ordering::SeqCst);
            CloseOutcome::Confirmed
        }),
        report_a
    );
    assert_eq!(
        owner_b.close(|_, _| {
            teardown_calls.fetch_add(1, Ordering::SeqCst);
            CloseOutcome::Confirmed
        }),
        report_b
    );
    assert_eq!(teardown_calls.load(Ordering::SeqCst), WORKER_COUNT * 2);
    assert_eq!(
        owner_a.handle(&key_a),
        Err(OwnerLifecycleError::OwnerClosed)
    );
    assert_eq!(
        owner_a.with_ref(&h_a1, |w| w.mutations),
        Err(OwnerLifecycleError::OwnerClosed)
    );
}

#[test]
fn two_sim_lazy_single_flight_and_isolation() {
    let fixture = build_topology_fixture();
    let link_endpoints = enumerate_link_endpoints(&fixture);

    let domain_a = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();
    let domain_b = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();

    let next_id = Arc::new(AtomicUsize::new(1));
    let factory_a = Arc::new(AtomicUsize::new(0));
    let factory_b = Arc::new(AtomicUsize::new(0));
    let teardown_a = Arc::new(Mutex::new(Vec::new()));
    let teardown_b = Arc::new(Mutex::new(Vec::new()));

    let teardown_a_cb = Arc::clone(&teardown_a);
    let lazy_a = Arc::new(LazyOwner::<WorkerState, &'static str, &'static str>::new(
        &domain_a,
        move |key, _state| {
            teardown_a_cb
                .lock()
                .unwrap()
                .push(key.ordinal().to_u128().unwrap());
            CloseOutcome::Confirmed
        },
    ));
    let teardown_b_cb = Arc::clone(&teardown_b);
    let lazy_b = Arc::new(LazyOwner::<WorkerState, &'static str, &'static str>::new(
        &domain_b,
        move |key, _state| {
            teardown_b_cb
                .lock()
                .unwrap()
                .push(key.ordinal().to_u128().unwrap());
            CloseOutcome::Confirmed
        },
    ));

    // Zero constructions after domain creation and inspection.
    assert_eq!(lazy_a.ready_count(), 0);
    assert_eq!(lazy_b.ready_count(), 0);
    assert_eq!(factory_a.load(Ordering::SeqCst), 0);
    assert_eq!(factory_b.load(Ordering::SeqCst), 0);

    let shared_coords = worker_coords(0, 0);
    let shared_key_a = lazy_a
        .key(&domain_a, &fixture.worker, &shared_coords)
        .unwrap();
    assert_eq!(
        lazy_a.entry_state(&shared_key_a),
        Ok(LazyEntryState::Vacant)
    );
    assert_eq!(
        lazy_a.get(&shared_key_a),
        Err(LazyOwnerError::NotInitialized)
    );

    // Two concurrent requests on the same key in simulation A execute exactly one factory call.
    let started = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let handle_t1 = {
        let lazy_a = Arc::clone(&lazy_a);
        let key = shared_key_a.clone();
        let next_id = Arc::clone(&next_id);
        let factory_a = Arc::clone(&factory_a);
        let started = Arc::clone(&started);
        let release = Arc::clone(&release);
        std::thread::spawn(move || {
            lazy_a.get_or_init(&key, |k, _cancel| {
                factory_a.fetch_add(1, Ordering::SeqCst);
                started.wait();
                release.wait();
                Ok(WorkerState {
                    owner_tag: "LA",
                    instance_id: next_id.fetch_add(1, Ordering::SeqCst),
                    ordinal: k.ordinal().to_u128().unwrap(),
                    team: 0,
                    slot: 0,
                    mutations: 0,
                })
            })
        })
    };
    started.wait();
    assert!(lazy_a.wait_for_waiters(&shared_key_a, 0));
    let waiter_thread = {
        let lazy_a = Arc::clone(&lazy_a);
        let key = shared_key_a.clone();
        let factory_a = Arc::clone(&factory_a);
        std::thread::spawn(move || {
            lazy_a.get_or_init(&key, |_k, _cancel| {
                factory_a.fetch_add(1, Ordering::SeqCst);
                panic!("second concurrent caller must not invoke factory");
            })
        })
    };
    assert!(lazy_a.wait_for_waiters(&shared_key_a, 1));
    release.wait();
    let h1 = handle_t1.join().unwrap().unwrap();
    let h2 = waiter_thread.join().unwrap().unwrap();
    assert_eq!(h1, h2);
    assert_eq!(factory_a.load(Ordering::SeqCst), 1);

    // Demand all team-0 links (56 links -> 112 endpoint observations over 8 distinct workers).
    let mut team0_endpoints = 0usize;
    for (sender, receiver) in &link_endpoints {
        let (s_team, _) = extract_team_slot(sender);
        if s_team != 0 {
            continue;
        }
        for coords in [sender, receiver] {
            let (team, slot) = extract_team_slot(coords);
            let key = lazy_a.key(&domain_a, &fixture.worker, coords).unwrap();
            let h = lazy_a
                .get_or_init(&key, |k, _cancel| {
                    factory_a.fetch_add(1, Ordering::SeqCst);
                    Ok(WorkerState {
                        owner_tag: "LA",
                        instance_id: next_id.fetch_add(1, Ordering::SeqCst),
                        ordinal: k.ordinal().to_u128().unwrap(),
                        team,
                        slot,
                        mutations: 0,
                    })
                })
                .unwrap();
            lazy_a
                .with_ref(&h, |w| assert_eq!((w.team, w.slot), (team, slot)))
                .unwrap();
            team0_endpoints += 1;
        }
    }
    assert_eq!(team0_endpoints, 112);
    assert_eq!(factory_a.load(Ordering::SeqCst), 8);
    assert_eq!(lazy_a.ready_count(), 8);
    assert_eq!(factory_b.load(Ordering::SeqCst), 0);
    assert_eq!(lazy_b.ready_count(), 0);

    // Demand one worker in simulation B and mutate it; simulation A stays isolated.
    let key_b0 = lazy_b
        .key(&domain_b, &fixture.worker, &shared_coords)
        .unwrap();
    let hb0 = lazy_b
        .get_or_init(&key_b0, |k, _cancel| {
            factory_b.fetch_add(1, Ordering::SeqCst);
            Ok(WorkerState {
                owner_tag: "LB",
                instance_id: next_id.fetch_add(1, Ordering::SeqCst),
                ordinal: k.ordinal().to_u128().unwrap(),
                team: 0,
                slot: 0,
                mutations: 0,
            })
        })
        .unwrap();
    lazy_b.with_mut(&hb0, |w| w.mutations = 9).unwrap();
    assert_eq!(lazy_a.with_ref(&h1, |w| w.mutations).unwrap(), 0);
    assert_eq!(lazy_b.with_ref(&hb0, |w| w.mutations).unwrap(), 9);
    assert_eq!(factory_b.load(Ordering::SeqCst), 1);

    // Deterministic LIFO teardown, exactly once per created instance.
    let report_a = lazy_a.close();
    let report_b = lazy_b.close();
    assert!(report_a.is_clean());
    assert!(report_b.is_clean());
    assert_eq!(report_a.confirmed_entries, 8);
    assert_eq!(report_b.confirmed_entries, 1);
    assert_eq!(teardown_a.lock().unwrap().len(), 8);
    assert_eq!(teardown_b.lock().unwrap().len(), 1);
    assert_eq!(lazy_a.close(), report_a);
    assert_eq!(lazy_b.close(), report_b);
    assert_eq!(teardown_a.lock().unwrap().len(), 8);
    assert_eq!(teardown_b.lock().unwrap().len(), 1);
}

struct StubDispatch;

impl HostDispatch for StubDispatch {
    fn start(
        &self,
        _request: SermoRequest,
        _sender: ResponseSender,
        _cancel: Cancellation,
    ) -> Result<(), DispatchError> {
        Err(DispatchError::new(
            "UnsupportedRoute",
            "deterministic stub dispatch performs no external calls",
        ))
    }
}

struct PendingFuture;

impl Future for PendingFuture {
    type Output = Result<i64, String>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Pending
    }
}

fn stub_session() -> HostedSession {
    HostedSession::new(Arc::new(StubDispatch), PendingFuture)
}

#[test]
fn two_sim_hosted_adapter_and_mock_relocation() {
    let fixture = build_topology_fixture();
    let mut resolver = MockOwnerResolver::new();
    let mut driver = HostedDriver::new(4, || {});

    let domain_a = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();
    let domain_b = OwnerDomain::new(&fixture.types, fixture.worker.clone(), DOMAIN_BUDGET).unwrap();
    let (domain_a, owner_a, mut adapter_a) =
        SessionAdapter::init_owner(domain_a, &mut resolver).expect("init sim A");
    let (domain_b, owner_b, mut adapter_b) =
        SessionAdapter::init_owner(domain_b, &mut resolver).expect("init sim B");
    assert_eq!(owner_a.len(), WORKER_COUNT);
    assert_eq!(owner_b.len(), WORKER_COUNT);
    assert_eq!(adapter_a.active_sessions(), 0);
    assert_eq!(adapter_b.active_sessions(), 0);
    assert_ne!(adapter_a.owner_id(), adapter_b.owner_id());

    let coords = worker_coords(1, 2);
    let key_a = owner_a.key(&domain_a, &fixture.worker, &coords).unwrap();
    let key_b = owner_b.key(&domain_b, &fixture.worker, &coords).unwrap();
    let entry_a = owner_a.handle(&key_a).unwrap();
    let entry_b = owner_b.handle(&key_b).unwrap();

    let lease_a0 = adapter_a
        .admit(
            &owner_a,
            &entry_a,
            &mut resolver,
            PlacementMetadata::new("node-1", Some("slot-0".to_owned())).unwrap(),
            &mut driver,
            stub_session(),
        )
        .expect("admit sim A");
    let lease_b0 = adapter_b
        .admit(
            &owner_b,
            &entry_b,
            &mut resolver,
            PlacementMetadata::new("node-1", Some("slot-1".to_owned())).unwrap(),
            &mut driver,
            stub_session(),
        )
        .expect("admit sim B");
    assert_eq!(lease_a0.epoch(), PlacementEpoch::INITIAL);
    assert_eq!(lease_b0.epoch(), PlacementEpoch::INITIAL);
    assert_ne!(lease_a0.address(), lease_b0.address());
    assert_ne!(lease_a0.session_handle(), lease_b0.session_handle());

    // Wire round-trip keeps epoch strictly outside OwnerAddress.
    let routed = lease_a0.routed_address();
    let encoded = routed.encode().unwrap();
    let decoded = RoutedAddress::decode(&encoded).unwrap();
    assert_eq!(decoded, routed);

    // Mismatched domain revision is rejected before touching state.
    let wrong_rev = OwnerAddress::new(
        lease_a0.address().owner().clone(),
        DomainRevision::digest_parts(&[b"other-worker-rev"]).unwrap(),
        lease_a0.address().key().clone(),
    )
    .unwrap();
    assert!(matches!(
        resolver.resolve(&wrong_rev, PlacementEpoch::INITIAL),
        ResolveResult::DomainRevisionMismatch { .. }
    ));

    // Note on A mutates only A; B stays isolated.
    assert_eq!(
        adapter_a.deliver_note(&owner_a, &entry_a, &mut resolver, &lease_a0, "a-v0"),
        Ok(PlacementEpoch::new(0))
    );
    assert_eq!(
        adapter_a.snapshot(&owner_a, &entry_a).unwrap().notes,
        vec!["a-v0"]
    );
    assert!(
        adapter_b
            .snapshot(&owner_b, &entry_b)
            .unwrap()
            .notes
            .is_empty()
    );

    // Close and rebind A: address stays stable, epoch advances 0 -> 1, old lease rejected.
    let closed = adapter_a
        .close_session(&owner_a, &entry_a, &mut driver, |_, _| {
            CloseOutcome::Confirmed
        })
        .unwrap();
    assert!(matches!(
        closed,
        crate::owner_session_adapter::SessionCloseResult::Confirmed { .. }
    ));
    let lease_a1 = adapter_a
        .rebind(
            &owner_a,
            &entry_a,
            &mut resolver,
            PlacementMetadata::new("node-2", Some("slot-3".to_owned())).unwrap(),
            &mut driver,
            stub_session(),
        )
        .expect("rebind sim A");
    assert_eq!(lease_a1.address(), lease_a0.address());
    assert_eq!(lease_a1.epoch(), PlacementEpoch::new(1));
    assert_ne!(lease_a1.session_handle(), lease_a0.session_handle());

    assert_eq!(
        adapter_a.deliver_note(&owner_a, &entry_a, &mut resolver, &lease_a0, "stale"),
        Err(SessionAdapterError::ResolverRejected(
            ResolveResult::StaleEpoch {
                expected: PlacementEpoch::new(0),
                current: PlacementEpoch::new(1),
            }
        ))
    );
    assert_eq!(
        adapter_a.deliver_note(&owner_a, &entry_a, &mut resolver, &lease_a1, "a-v1"),
        Ok(PlacementEpoch::new(1))
    );
    let snap_a = adapter_a.snapshot(&owner_a, &entry_a).unwrap();
    assert_eq!(snap_a.state, SessionSlotState::Admitted);
    assert_eq!(snap_a.rebinds, 1);
    assert_eq!(snap_a.notes, vec!["a-v0", "a-v1"]);
    assert_eq!(adapter_b.snapshot(&owner_b, &entry_b).unwrap().rebinds, 0);

    // Cleanly close both owners once; repeated close triggers zero extra session confirms.
    let confirms = AtomicUsize::new(0);
    let mut cancelled_handles: HashMap<OwnerId, Vec<SessionHandle>> = HashMap::new();
    let owner_a_id = adapter_a.owner_id().clone();
    let owner_b_id = adapter_b.owner_id().clone();
    let report_a = adapter_a.close_owner(&owner_a, &mut resolver, &mut driver, |_addr, handle| {
        confirms.fetch_add(1, Ordering::SeqCst);
        cancelled_handles
            .entry(owner_a_id.clone())
            .or_default()
            .push(handle);
        CloseOutcome::Confirmed
    });
    let report_b = adapter_b.close_owner(&owner_b, &mut resolver, &mut driver, |_addr, handle| {
        confirms.fetch_add(1, Ordering::SeqCst);
        cancelled_handles
            .entry(owner_b_id.clone())
            .or_default()
            .push(handle);
        CloseOutcome::Confirmed
    });
    assert!(report_a.is_clean());
    assert!(report_b.is_clean());
    assert_eq!(report_a.confirmed_entries, WORKER_COUNT);
    assert_eq!(report_b.confirmed_entries, WORKER_COUNT);
    assert_eq!(confirms.load(Ordering::SeqCst), 2);
    assert_eq!(
        cancelled_handles.get(&owner_a_id),
        Some(&vec![lease_a1.session_handle()])
    );
    assert_eq!(
        cancelled_handles.get(&owner_b_id),
        Some(&vec![lease_b0.session_handle()])
    );
    assert_eq!(adapter_a.active_sessions(), 0);
    assert_eq!(adapter_b.active_sessions(), 0);

    // Repeated close returns the recorded report without invoking extra confirms.
    assert_eq!(
        adapter_a.close_owner(&owner_a, &mut resolver, &mut driver, |_, _| {
            confirms.fetch_add(1, Ordering::SeqCst);
            CloseOutcome::Confirmed
        }),
        report_a
    );
    assert_eq!(
        adapter_b.close_owner(&owner_b, &mut resolver, &mut driver, |_, _| {
            confirms.fetch_add(1, Ordering::SeqCst);
            CloseOutcome::Confirmed
        }),
        report_b
    );
    assert_eq!(confirms.load(Ordering::SeqCst), 2);

    // Confirming resolver rejects after close.
    assert_eq!(
        resolver.resolve(lease_a1.address(), lease_a1.epoch()),
        ResolveResult::OwnerClosed
    );
    assert_eq!(
        resolver.resolve(lease_b0.address(), lease_b0.epoch()),
        ResolveResult::OwnerClosed
    );
}
