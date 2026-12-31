use super::*;
use crate::owner_address::ResolveResult;
use crate::owner_key::OwnerDomain;
use crate::owner_lifecycle::{OwnerLifecycleError, OwnerPhase};
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use radix_lexer::Symbol;
use radix_types::space::{
    SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue, SpaceDomainSpec, SpacePredicateBinOp,
    SpacePredicateExpr,
};
use radix_types::{DefId, IndexExpr, Primitive, SpaceRef, TypeTable};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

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

#[derive(Default)]
struct ManualState {
    polls: usize,
    ready: Option<Result<i64, String>>,
    dropped: bool,
    waker: Option<Waker>,
    pending_stdout: Vec<String>,
}

#[derive(Clone)]
struct ManualController {
    state: Arc<Mutex<ManualState>>,
}

impl ManualController {
    fn queue_stdout(&self, line: impl Into<String>) {
        self.state.lock().unwrap().pending_stdout.push(line.into());
    }

    fn wake(&self) {
        let waker = self.state.lock().unwrap().waker.take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn complete(&self, result: Result<i64, String>) {
        let waker = {
            let mut state = self.state.lock().unwrap();
            state.ready = Some(result);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn polls(&self) -> usize {
        self.state.lock().unwrap().polls
    }

    fn is_dropped(&self) -> bool {
        self.state.lock().unwrap().dropped
    }
}

struct ManualFuture {
    state: Arc<Mutex<ManualState>>,
}

impl Future for ManualFuture {
    type Output = Result<i64, String>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let (lines, ready) = {
            let mut state = self.state.lock().unwrap();
            state.polls += 1;
            let lines = std::mem::take(&mut state.pending_stdout);
            if let Some(result) = state.ready.take() {
                (lines, Some(result))
            } else {
                state.waker = Some(cx.waker().clone());
                (lines, None)
            }
        };
        for line in lines {
            faber::stdout::println(format_args!("{line}"));
        }
        match ready {
            Some(result) => Poll::Ready(result),
            None => Poll::Pending,
        }
    }
}

impl Drop for ManualFuture {
    fn drop(&mut self) {
        self.state.lock().unwrap().dropped = true;
    }
}

fn manual_session() -> (HostedSession, ManualController) {
    let state = Arc::new(Mutex::new(ManualState::default()));
    let session = HostedSession::new(
        Arc::new(StubDispatch),
        ManualFuture {
            state: Arc::clone(&state),
        },
    );
    (session, ManualController { state })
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

fn meta(endpoint: &str, slot: Option<&str>) -> PlacementMetadata {
    PlacementMetadata::new(endpoint, slot.map(str::to_owned)).unwrap()
}

fn make_driver(capacity: usize) -> (HostedDriver, Arc<AtomicUsize>) {
    let pokes = Arc::new(AtomicUsize::new(0));
    let pokes_c = Arc::clone(&pokes);
    let driver = HostedDriver::new(capacity, move || {
        pokes_c.fetch_add(1, Ordering::SeqCst);
    });
    (driver, pokes)
}

#[test]
fn two_references_share_one_session_and_observe_polling_and_state() {
    let (types, parent, subset) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let mut resolver = MockOwnerResolver::new();
    let (mut driver, pokes) = make_driver(4);

    // Initialization performs zero admissions and zero driver wakes.
    let (domain, owner, mut adapter) = SessionAdapter::init_owner(domain, &mut resolver).unwrap();
    assert_eq!(owner.len(), 4);
    assert_eq!(driver.len(), 0);
    assert_eq!(adapter.active_sessions(), 0);
    assert_eq!(pokes.load(Ordering::SeqCst), 0);

    // Two logical references (parent + proven subset) resolve to the same entry.
    let key_parent = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_subset = owner
        .key(&domain, &subset, &[SpaceAxisValue::Int(3)])
        .unwrap();
    assert_eq!(key_parent, key_subset);
    let handle_1 = owner.handle(&key_parent).unwrap();
    let handle_2 = owner.handle(&key_subset).unwrap();
    assert_eq!(handle_1, handle_2);

    // Admit once via handle_1; admitting again via handle_2 is refused.
    let (s1, ctrl_1) = manual_session();
    let lease = adapter
        .admit(
            &owner,
            &handle_1,
            &mut resolver,
            meta("node-a", Some("slot-3")),
            &mut driver,
            s1,
        )
        .unwrap();
    assert_eq!(lease.epoch(), PlacementEpoch::INITIAL);
    assert_eq!(driver.len(), 1);
    assert_eq!(adapter.active_sessions(), 1);
    assert_eq!(pokes.load(Ordering::SeqCst), 1);

    let (dup, dup_ctrl) = manual_session();
    assert_eq!(
        adapter.admit(
            &owner,
            &handle_2,
            &mut resolver,
            meta("node-a", Some("slot-dup")),
            &mut driver,
            dup,
        ),
        Err(SessionAdapterError::AlreadyAdmitted)
    );
    assert!(dup_ctrl.is_dropped());
    assert_eq!(driver.len(), 1);

    // RoutedAddress carries only (OwnerAddress, PlacementEpoch), never SessionHandle.
    let wire = lease.routed_address().encode().unwrap();
    let decoded = RoutedAddress::decode(&wire).unwrap();
    assert_eq!(decoded.address, *lease.address());
    assert_eq!(decoded.epoch, PlacementEpoch::INITIAL);

    // State delivered via handle_1 is observed via handle_2.
    assert_eq!(
        adapter
            .deliver_note(&owner, &handle_1, &mut resolver, &lease, "hello")
            .unwrap(),
        PlacementEpoch::INITIAL
    );
    let snap_2 = adapter.snapshot(&owner, &handle_2).unwrap();
    assert_eq!(snap_2.session_handle, Some(lease.session_handle()));
    assert_eq!(snap_2.placement_epoch, Some(PlacementEpoch::INITIAL));
    assert_eq!(snap_2.state, SessionSlotState::Admitted);
    assert_eq!(snap_2.notes, vec!["hello"]);

    // First poll returns Pending with captured stdout and increments polls on both references.
    ctrl_1.queue_stdout("step-1");
    match adapter.poll_next(&owner, &mut driver) {
        PollOutcome::Managed {
            address,
            session_handle,
            epoch,
            poll: SessionPoll::Pending,
        } => {
            assert_eq!(address, *lease.address());
            assert_eq!(session_handle, lease.session_handle());
            assert_eq!(epoch, Some(PlacementEpoch::INITIAL));
        }
        _ => panic!("expected managed pending poll"),
    }
    assert_eq!(ctrl_1.polls(), 1);
    assert_eq!(adapter.snapshot(&owner, &handle_1).unwrap().polls, 1);
    assert_eq!(adapter.snapshot(&owner, &handle_2).unwrap().polls, 1);

    // Complete session deterministically and verify both handles observe completion.
    ctrl_1.complete(Ok(7));
    match adapter.poll_next(&owner, &mut driver) {
        PollOutcome::Managed {
            poll: SessionPoll::Complete(output),
            ..
        } => {
            assert_eq!(output.result, Ok(7));
            assert_eq!(output.stdout, "step-1\n");
        }
        _ => panic!("expected managed completed poll"),
    }
    assert_eq!(driver.len(), 0);
    assert_eq!(adapter.active_sessions(), 0);
    let final_1 = adapter.snapshot(&owner, &handle_1).unwrap();
    let final_2 = adapter.snapshot(&owner, &handle_2).unwrap();
    assert_eq!(final_1, final_2);
    assert_eq!(final_1.state, SessionSlotState::Completed);
    assert_eq!(final_1.polls, 2);
    assert_eq!(final_1.session_handle, None);
    assert_eq!(
        final_1.last_output,
        Some(SessionOutputSummary {
            result: Ok(7),
            stdout: "step-1\n".to_owned(),
            stderr: String::new(),
        })
    );
}

#[test]
fn close_and_rebind_rejects_stale_handles_and_stale_epoch_work() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let mut resolver = MockOwnerResolver::new();
    let (mut driver, _pokes) = make_driver(4);
    let (domain, owner, mut adapter) = SessionAdapter::init_owner(domain, &mut resolver).unwrap();

    let key = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let handle = owner.handle(&key).unwrap();

    let (s1, ctrl_1) = manual_session();
    let lease_1 = adapter
        .admit(
            &owner,
            &handle,
            &mut resolver,
            meta("node-a", Some("slot-0")),
            &mut driver,
            s1,
        )
        .unwrap();
    adapter
        .deliver_note(&owner, &handle, &mut resolver, &lease_1, "v1")
        .unwrap();
    assert_eq!(resolver.write_count(lease_1.address()), 1);

    // Close S1 while keeping owner open and resolver binding intact.
    assert_eq!(
        adapter
            .close_session(&owner, &handle, &mut driver, |_addr, _h| {
                CloseOutcome::Confirmed
            })
            .unwrap(),
        SessionCloseResult::Confirmed {
            address: lease_1.address().clone(),
            session_handle: lease_1.session_handle(),
        }
    );
    assert!(ctrl_1.is_dropped());
    assert_eq!(driver.len(), 0);
    assert_eq!(adapter.active_sessions(), 0);

    // Work sent while closed is rejected without touching notes or resolver state.
    assert_eq!(
        adapter.deliver_note(&owner, &handle, &mut resolver, &lease_1, "while-closed"),
        Err(SessionAdapterError::SessionClosed)
    );
    assert_eq!(resolver.write_count(lease_1.address()), 1);

    // Rebind slot to S2; logical OwnerAddress stays identical, epoch advances 0 -> 1.
    let (s2, ctrl_2) = manual_session();
    let lease_2 = adapter
        .rebind(
            &owner,
            &handle,
            &mut resolver,
            meta("node-b", Some("slot-1")),
            &mut driver,
            s2,
        )
        .unwrap();
    assert_eq!(lease_2.address(), lease_1.address());
    assert_ne!(lease_2.session_handle(), lease_1.session_handle());
    assert_eq!(lease_2.epoch(), PlacementEpoch::new(1));

    // Stale lease (epoch 0, S1) is rejected by the resolver before touching S2.
    assert_eq!(
        adapter.deliver_note(&owner, &handle, &mut resolver, &lease_1, "stale-epoch"),
        Err(SessionAdapterError::ResolverRejected(
            ResolveResult::StaleEpoch {
                expected: PlacementEpoch::INITIAL,
                current: PlacementEpoch::new(1),
            }
        ))
    );
    // Forged lease with new epoch 1 but old S1 handle is rejected as StaleSession.
    let forged = SessionLease::for_test(
        lease_2.address().clone(),
        lease_2.epoch(),
        lease_1.session_handle(),
    );
    assert_eq!(
        adapter.deliver_note(&owner, &handle, &mut resolver, &forged, "stale-handle"),
        Err(SessionAdapterError::StaleSession)
    );
    // Wrong domain revision is rejected before touching S2.
    let wrong_rev = DomainRevision::from_sha256([0xab; 32]);
    let wrong_addr = OwnerAddress::new(
        lease_2.address().owner().clone(),
        wrong_rev.clone(),
        lease_2.address().key().clone(),
    )
    .unwrap();
    let mismatched = SessionLease::for_test(wrong_addr, lease_2.epoch(), lease_2.session_handle());
    assert_eq!(
        adapter.deliver_note(&owner, &handle, &mut resolver, &mismatched, "wrong-rev"),
        Err(SessionAdapterError::AddressMismatch)
    );
    assert_eq!(
        resolver.resolve(
            &OwnerAddress::new(
                lease_2.address().owner().clone(),
                wrong_rev.clone(),
                lease_2.address().key().clone(),
            )
            .unwrap(),
            lease_2.epoch()
        ),
        ResolveResult::DomainRevisionMismatch {
            expected: lease_2.address().domain_rev().clone(),
            actual: wrong_rev,
        }
    );

    // None of the rejected deliveries reached S2 or incremented resolver write_count.
    assert_eq!(resolver.write_count(lease_2.address()), 1);
    assert_eq!(adapter.snapshot(&owner, &handle).unwrap().notes, vec!["v1"]);

    // Fresh work using lease_2 reaches S2 cleanly.
    assert_eq!(
        adapter
            .deliver_note(&owner, &handle, &mut resolver, &lease_2, "v2")
            .unwrap(),
        PlacementEpoch::new(1)
    );
    assert_eq!(resolver.write_count(lease_2.address()), 2);
    let snap = adapter.snapshot(&owner, &handle).unwrap();
    assert_eq!(snap.notes, vec!["v1", "v2"]);
    assert_eq!(snap.rebinds, 1);

    ctrl_2.complete(Ok(0));
    match adapter.poll_next(&owner, &mut driver) {
        PollOutcome::Managed {
            session_handle,
            epoch,
            poll: SessionPoll::Complete(output),
            ..
        } => {
            assert_eq!(session_handle, lease_2.session_handle());
            assert_eq!(epoch, Some(PlacementEpoch::new(1)));
            assert_eq!(output.result, Ok(0));
        }
        _ => panic!("expected S2 completion"),
    }

    // Closing the owner rejects both stale EntryHandle and stale lease_2.
    let report = adapter.close_owner(&owner, &mut resolver, &mut driver, |_addr, _h| {
        CloseOutcome::Confirmed
    });
    assert!(report.is_clean());
    assert_eq!(owner.phase(), OwnerPhase::Closed);
    assert_eq!(
        adapter.deliver_note(&owner, &handle, &mut resolver, &lease_2, "post-close"),
        Err(SessionAdapterError::ResolverRejected(
            ResolveResult::OwnerClosed
        ))
    );
    assert_eq!(
        adapter.snapshot(&owner, &handle),
        Err(SessionAdapterError::Lifecycle(
            OwnerLifecycleError::OwnerClosed
        ))
    );
}

#[test]
fn capacity_enforcement_prevents_admission_and_rebind_without_corruption() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let mut resolver = MockOwnerResolver::new();
    let (mut driver, _pokes) = make_driver(1);
    let (domain, owner, mut adapter) = SessionAdapter::init_owner(domain, &mut resolver).unwrap();

    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let h2 = owner.handle(&key_2).unwrap();
    let h3 = owner.handle(&key_3).unwrap();

    let (s2, _c2) = manual_session();
    let lease_2 = adapter
        .admit(
            &owner,
            &h2,
            &mut resolver,
            meta("node-a", Some("slot-2")),
            &mut driver,
            s2,
        )
        .unwrap();
    assert_eq!(driver.len(), 1);

    // Driver at capacity 1: admission on key_3 fails cleanly without binding in resolver.
    let (s3, c3) = manual_session();
    assert_eq!(
        adapter.admit(
            &owner,
            &h3,
            &mut resolver,
            meta("node-a", Some("slot-3")),
            &mut driver,
            s3,
        ),
        Err(SessionAdapterError::Admission(AdmissionError::Capacity))
    );
    assert!(c3.is_dropped());
    let snap_3 = adapter.snapshot(&owner, &h3).unwrap();
    assert_eq!(snap_3.state, SessionSlotState::Vacant);
    assert_eq!(
        resolver.resolve(&snap_3.address, PlacementEpoch::INITIAL),
        ResolveResult::Unavailable
    );

    // Close key_2, occupy driver capacity with an unrelated direct session, and confirm rebind fails cleanly.
    adapter
        .close_session(&owner, &h2, &mut driver, |_addr, _h| {
            CloseOutcome::Confirmed
        })
        .unwrap();
    let (unrelated, _cu) = manual_session();
    let unrelated_handle = driver.admit(unrelated).unwrap();

    let (s2_rebind_fail, c2_fail) = manual_session();
    assert_eq!(
        adapter.rebind(
            &owner,
            &h2,
            &mut resolver,
            meta("node-b", Some("slot-2")),
            &mut driver,
            s2_rebind_fail,
        ),
        Err(SessionAdapterError::Admission(AdmissionError::Capacity))
    );
    assert!(c2_fail.is_dropped());
    assert_eq!(
        adapter.snapshot(&owner, &h2).unwrap().state,
        SessionSlotState::Closed
    );
    // Epoch was NOT advanced on failed rebind.
    assert_eq!(
        resolver.resolve(lease_2.address(), PlacementEpoch::INITIAL),
        ResolveResult::Bound {
            metadata: meta("node-a", Some("slot-2")),
            current_epoch: PlacementEpoch::INITIAL,
        }
    );

    // Releasing the unrelated session restores capacity and allows rebind to advance epoch.
    assert!(driver.cancel(unrelated_handle));
    let (s2_rebind_ok, _c2_ok) = manual_session();
    let lease_2b = adapter
        .rebind(
            &owner,
            &h2,
            &mut resolver,
            meta("node-b", Some("slot-2")),
            &mut driver,
            s2_rebind_ok,
        )
        .unwrap();
    assert_eq!(lease_2b.epoch(), PlacementEpoch::new(1));
}

#[test]
fn unconfirmed_shutdown_blocks_rebind_and_reports_honestly_on_close() {
    let (types, parent, _) = fixture_with_holes();
    let domain = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let mut resolver = MockOwnerResolver::new();
    let (mut driver, _pokes) = make_driver(4);
    let (domain, owner, mut adapter) = SessionAdapter::init_owner(domain, &mut resolver).unwrap();

    let key_0 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let key_2 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(2)])
        .unwrap();
    let key_3 = owner
        .key(&domain, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let h0 = owner.handle(&key_0).unwrap();
    let h2 = owner.handle(&key_2).unwrap();
    let h3 = owner.handle(&key_3).unwrap();

    let (s0, _c0) = manual_session();
    let (s2, c2) = manual_session();
    let (s3, _c3) = manual_session();
    let l0 = adapter
        .admit(
            &owner,
            &h0,
            &mut resolver,
            meta("node-a", Some("0")),
            &mut driver,
            s0,
        )
        .unwrap();
    let l2 = adapter
        .admit(
            &owner,
            &h2,
            &mut resolver,
            meta("node-a", Some("2")),
            &mut driver,
            s2,
        )
        .unwrap();
    let l3 = adapter
        .admit(
            &owner,
            &h3,
            &mut resolver,
            meta("node-a", Some("3")),
            &mut driver,
            s3,
        )
        .unwrap();

    // Unconfirmed close_session drops the future but flags slot Unconfirmed and blocks rebind.
    let close_2 = adapter
        .close_session(&owner, &h2, &mut driver, |_addr, _h| {
            CloseOutcome::Unconfirmed {
                reason: "backend ack pending".to_owned(),
                error: Some(SessionCloseError::new("cancel-timeout")),
            }
        })
        .unwrap();
    assert!(c2.is_dropped());
    assert!(matches!(close_2, SessionCloseResult::Unconfirmed { .. }));
    assert_eq!(
        adapter.deliver_note(&owner, &h2, &mut resolver, &l2, "after-unconfirmed"),
        Err(SessionAdapterError::UnconfirmedShutdown {
            reason: "backend ack pending".to_owned()
        })
    );
    let (s2_blocked, c2_blocked) = manual_session();
    assert_eq!(
        adapter.rebind(
            &owner,
            &h2,
            &mut resolver,
            meta("node-b", Some("2")),
            &mut driver,
            s2_blocked,
        ),
        Err(SessionAdapterError::UnconfirmedShutdown {
            reason: "backend ack pending".to_owned()
        })
    );
    assert!(c2_blocked.is_dropped());

    // Closing the owner reports unconfirmed key_2 and error on key_3 honestly (never clean).
    let addr_3 = l3.address().clone();
    let report = adapter.close_owner(&owner, &mut resolver, &mut driver, |addr, _h| {
        if *addr == addr_3 {
            CloseOutcome::Failed(SessionCloseError::new("slot-3-close-err"))
        } else {
            CloseOutcome::Confirmed
        }
    });
    assert!(!report.is_clean());
    // Keys 0 (admitted->confirmed) and 5 (vacant->confirmed) are confirmed; key 3 errored; key 2 unconfirmed.
    assert_eq!(report.confirmed_entries, 2);
    assert_eq!(report.errors.len(), 1);
    assert_eq!(report.errors[0].key.as_ref(), Some(&key_3));
    assert_eq!(report.unconfirmed.len(), 1);
    assert_eq!(report.unconfirmed[0].key.as_ref(), Some(&key_2));
    assert_eq!(
        resolver.resolve(l0.address(), PlacementEpoch::INITIAL),
        ResolveResult::OwnerClosed
    );

    // Repeating close_owner is idempotent and runs zero additional teardowns.
    let mut second_teardowns = 0_usize;
    let second_report = adapter.close_owner(&owner, &mut resolver, &mut driver, |_addr, _h| {
        second_teardowns += 1;
        CloseOutcome::Confirmed
    });
    assert_eq!(second_teardowns, 0);
    assert_eq!(second_report, report);

    // Confirming key_2 clears its unconfirmed record while leaving key_3's error preserved.
    assert!(adapter.confirm_owner_unconfirmed(&owner, &key_2));
    let updated = owner.report().unwrap();
    assert_eq!(updated.confirmed_entries, 3);
    assert!(updated.unconfirmed.is_empty());
    assert_eq!(updated.errors.len(), 1);
    assert!(!updated.is_clean());

    // Separate owner verifies confirm_session_shutdown unlocks rebind while open.
    let domain_2 = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (domain_2, owner_2, mut adapter_2) =
        SessionAdapter::init_owner(domain_2, &mut resolver).unwrap();
    let key_open = owner_2
        .key(&domain_2, &parent, &[SpaceAxisValue::Int(0)])
        .unwrap();
    let h_open = owner_2.handle(&key_open).unwrap();
    let (sa, _ca) = manual_session();
    adapter_2
        .admit(
            &owner_2,
            &h_open,
            &mut resolver,
            meta("node-a", Some("0")),
            &mut driver,
            sa,
        )
        .unwrap();
    adapter_2
        .close_session(&owner_2, &h_open, &mut driver, |_addr, _h| {
            CloseOutcome::Unconfirmed {
                reason: "draining".to_owned(),
                error: None,
            }
        })
        .unwrap();
    assert!(
        adapter_2
            .confirm_session_shutdown(&owner_2, &h_open)
            .unwrap()
    );
    let (sb, _cb) = manual_session();
    let rebound = adapter_2
        .rebind(
            &owner_2,
            &h_open,
            &mut resolver,
            meta("node-b", Some("0")),
            &mut driver,
            sb,
        )
        .unwrap();
    assert_eq!(rebound.epoch(), PlacementEpoch::new(1));
}

#[test]
fn second_owner_and_unrelated_sessions_remain_isolated_on_shared_driver() {
    let (types, parent, _) = fixture_with_holes();
    let mut resolver = MockOwnerResolver::new();
    let (mut driver, _pokes) = make_driver(4);

    let domain_a = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (domain_a, owner_a, mut adapter_a) =
        SessionAdapter::init_owner(domain_a, &mut resolver).unwrap();

    let domain_b = OwnerDomain::new(&types, parent.clone(), 16).unwrap();
    let (domain_b, owner_b, mut adapter_b) =
        SessionAdapter::init_owner(domain_b, &mut resolver).unwrap();

    let key_a = owner_a
        .key(&domain_a, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let key_b = owner_b
        .key(&domain_b, &parent, &[SpaceAxisValue::Int(3)])
        .unwrap();
    let h_a = owner_a.handle(&key_a).unwrap();
    let h_b = owner_b.handle(&key_b).unwrap();

    // Admit an unrelated direct session first, then Owner A, then Owner B on the SAME driver.
    let (s_unrel, ctrl_unrel) = manual_session();
    let h_unrel = driver.admit(s_unrel).unwrap();

    let (s_a, ctrl_a) = manual_session();
    let lease_a = adapter_a
        .admit(
            &owner_a,
            &h_a,
            &mut resolver,
            meta("node-a", Some("a")),
            &mut driver,
            s_a,
        )
        .unwrap();

    let (s_b, ctrl_b) = manual_session();
    let lease_b = adapter_b
        .admit(
            &owner_b,
            &h_b,
            &mut resolver,
            meta("node-b", Some("b")),
            &mut driver,
            s_b,
        )
        .unwrap();

    assert_ne!(lease_a.address(), lease_b.address());
    assert_ne!(lease_a.session_handle(), lease_b.session_handle());
    assert_ne!(lease_a.session_handle(), h_unrel);
    assert_eq!(driver.len(), 3);

    // Cross-owner handles and leases are rejected cleanly.
    assert_eq!(
        adapter_a.deliver_note(&owner_b, &h_a, &mut resolver, &lease_a, "cross"),
        Err(SessionAdapterError::Lifecycle(
            OwnerLifecycleError::StaleHandle
        ))
    );
    assert_eq!(
        adapter_a.deliver_note(&owner_a, &h_a, &mut resolver, &lease_b, "cross-lease"),
        Err(SessionAdapterError::AddressMismatch)
    );
    assert_eq!(
        adapter_b.snapshot(&owner_b, &h_a),
        Err(SessionAdapterError::Lifecycle(
            OwnerLifecycleError::StaleHandle
        ))
    );

    // Mutating Owner A never affects Owner B.
    adapter_a
        .deliver_note(&owner_a, &h_a, &mut resolver, &lease_a, "only-a")
        .unwrap();
    assert_eq!(
        adapter_a.snapshot(&owner_a, &h_a).unwrap().notes,
        vec!["only-a"]
    );
    assert!(adapter_b.snapshot(&owner_b, &h_b).unwrap().notes.is_empty());

    // Polling Owner A sees the unrelated session as Unrelated without touching Owner A.
    match adapter_a.poll_next(&owner_a, &mut driver) {
        PollOutcome::Unrelated {
            session_handle,
            poll: SessionPoll::Pending,
        } => assert_eq!(session_handle, h_unrel),
        _ => panic!("expected unrelated session poll"),
    }
    assert_eq!(adapter_a.snapshot(&owner_a, &h_a).unwrap().polls, 0);

    // Closing Owner A cancels only Owner A's session; Owner B and unrelated stay live.
    let report_a = adapter_a.close_owner(&owner_a, &mut resolver, &mut driver, |_addr, _h| {
        CloseOutcome::Confirmed
    });
    assert!(report_a.is_clean());
    assert!(ctrl_a.is_dropped());
    assert!(!ctrl_b.is_dropped());
    assert!(!ctrl_unrel.is_dropped());
    assert_eq!(driver.len(), 2);

    // Poll Owner B's session through Owner B's adapter to completion.
    ctrl_b.queue_stdout("owner-b-ok");
    ctrl_b.complete(Ok(42));
    // Owner A's session was cancelled, so Owner B is now next in the FIFO queue.
    match adapter_b.poll_next(&owner_b, &mut driver) {
        PollOutcome::Managed {
            address,
            session_handle,
            poll: SessionPoll::Complete(output),
            ..
        } => {
            assert_eq!(address, *lease_b.address());
            assert_eq!(session_handle, lease_b.session_handle());
            assert_eq!(output.result, Ok(42));
            assert_eq!(output.stdout, "owner-b-ok\n");
        }
        _ => panic!("expected owner B completion"),
    }

    // Re-wake and complete the unrelated session directly on the driver.
    ctrl_unrel.queue_stdout("unrel-ok");
    ctrl_unrel.complete(Ok(99));
    ctrl_unrel.wake();
    match driver.poll_next() {
        Some((handle, SessionPoll::Complete(output))) => {
            assert_eq!(handle, h_unrel);
            assert_eq!(output.result, Ok(99));
            assert_eq!(output.stdout, "unrel-ok\n");
        }
        _ => panic!("expected unrelated completion"),
    }
    assert_eq!(driver.len(), 0);
}
