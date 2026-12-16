//! Bounded exploration of the coupled driver lifecycle across the production
//! resource, launch, fault, sync and release machines.
use super::{
    Logical, PendingFault,
    lifecycle::{
        AllocationFrame, AllocationNext, BufferReleaseFrame, BufferReleaseNext, ChildSyncFrame,
        ChildSyncNext, CompilationFrame, CompilationNext, Handles, ModuleReleaseFrame,
        ModuleReleaseNext, SpanState, SyncPolicy,
    },
};
use crate::runtime::{LaunchId, Layout, SpanEntryStats, SpanFallback, SpanStats};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Machine = SpanState<Logical<u8>, Vec<PendingFault>, u8, u8, u8, u8, u8, LaunchId>;

#[derive(Clone, Debug)]
struct State {
    machine: Machine,
    issued: Vec<u64>,
    buffer: Option<u64>,
    module: Option<u64>,
    launches: u64,
    fatal: Option<u8>,
    entries: BTreeMap<String, SpanEntryStats>,
    span: SpanStats,
    depth: u8,
}

fn buffer(handles: Handles<u8>) -> Logical<u8> {
    Logical {
        handles,
        len_bytes: 1,
        layout: Layout::replica(),
        residency: super::residency::Residency::new(vec![(0, 1), (0, 1)]),
        owned: vec![(0, 1), (0, 1)],
    }
}

#[test]
fn coupled_driver_lifecycle_bfs_keeps_every_resource_invariant() {
    let mut queue = VecDeque::from([State {
        machine: Machine::new(),
        issued: Vec::new(),
        buffer: None,
        module: None,
        launches: 0,
        fatal: None,
        entries: BTreeMap::new(),
        span: SpanStats::default(),
        depth: 0,
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        // IDs are issued once and never recycled across buffers and modules.
        let mut unique = state.issued.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique, state.issued);
        assert!(state.issued.iter().all(|id| *id < state.machine.next_id()));
        for id in state
            .machine
            .buffers
            .entries
            .keys()
            .chain(state.machine.modules.entries().keys())
        {
            assert!(state.issued.contains(id));
        }
        // A fault range never outlives its buffer.
        assert!(
            state.machine.buffers.faults.keys().all(|id| state
                .machine
                .buffers
                .entries
                .contains_key(id))
        );
        // The module cache only names a live module; pending launches are
        // bounded by the sequence and the first fatal error never changes.
        for id in state.machine.modules.entries().keys() {
            let live = state.machine.modules.slot_presence(*id);
            assert!(live.is_some());
            if state.machine.modules.child_live(*id, 0) == Some(10) {
                assert_eq!(state.machine.modules.child_live(*id, 1), Some(11));
            }
        }
        assert!(
            state
                .machine
                .launches
                .pending
                .values()
                .all(|id| id.get() < state.machine.launches.next)
        );
        assert_eq!(state.machine.lifecycle.fatal().copied(), state.fatal);
        let accounted = state.entries.values().fold(0, |sum, entry| {
            sum + entry.split_launches + entry.replicated_launches + entry.first_launches
        });
        assert_eq!(accounted, state.launches);
        if state.depth == 5 {
            continue;
        }
        let push = |next: State, queue: &mut VecDeque<State>| queue.push_back(next);

        if state.buffer.is_none() {
            let mut next = state.clone();
            next.depth += 1;
            let mut frame = AllocationFrame::new(&[(0, 1), (1, 1)], false);
            let handles = loop {
                match frame.next() {
                    AllocationNext::Request { child, pending, .. } => {
                        frame = pending.acquired(child as u8);
                    }
                    AllocationNext::Complete(handles) => break handles,
                }
            };
            let id = next.machine.publish_buffer(|| buffer(handles)).unwrap();
            next.issued.push(id);
            next.buffer = Some(id);
            push(next, &mut queue);
        }
        if state.module.is_none() {
            let mut next = state.clone();
            next.depth += 1;
            let mut frame = CompilationFrame::new(2);
            let ids = loop {
                match frame.next() {
                    CompilationNext::Request { child, pending } => {
                        frame = pending.compiled(10 + child as u8);
                    }
                    CompilationNext::Complete(ids) => break ids,
                }
            };
            let id = next.machine.publish_module(9, ids).unwrap();
            next.issued.push(id);
            next.module = Some(id);
            push(next, &mut queue);
        }
        if let (Some(buffer), Some(module)) = (state.buffer, state.module)
            && state.fatal.is_none()
            && state.launches < 2
        {
            for mode in [
                super::LaunchMode::Split,
                super::LaunchMode::Replicated,
                super::LaunchMode::First(SpanFallback::Unstated),
            ] {
                let mut next = state.clone();
                next.depth += 1;
                let candidate = next.machine.launches.candidate().unwrap();
                // A healthy launch writes, defers faults, then commits its ID
                // and accounting only after the driver encoded every child.
                next.machine
                    .buffers
                    .entries
                    .get_mut(&buffer)
                    .unwrap()
                    .residency
                    .written(0, 0, 1)
                    .unwrap();
                next.machine
                    .buffers
                    .defer_faults(&[(buffer, 0, 1)], false, "e");
                next.machine.launches.record(candidate, candidate);
                let committed =
                    next.machine
                        .launches
                        .complete(&mut next.entries, &mut next.span, "e", mode);
                assert_eq!(committed, Some(candidate));
                next.machine.launches.retire();
                assert!(next.machine.modules.child_live(module, 0).is_some());
                next.launches += 1;
                push(next, &mut queue);

                // A failed launch burns only an ID whose work was encoded or
                // reported, and never mutates residency or faults.
                for encoded in [false, true] {
                    for reported in [false, true] {
                        let mut failed = state.clone();
                        failed.depth += 1;
                        let id = failed.machine.launches.candidate().unwrap();
                        let physical = LaunchId::new(id.get() + 10);
                        failed.machine.launches.failed_shared(
                            id,
                            encoded.then_some(physical),
                            reported.then_some(physical).into_iter().collect(),
                        );
                        let (_, newly_fatal) =
                            failed.machine.lifecycle.child_error(3, false, |e| e + 10);
                        assert_eq!(newly_fatal, true);
                        failed.fatal = Some(13);
                        assert_eq!(failed.machine.buffers.faults, state.machine.buffers.faults);
                        push(failed, &mut queue);
                    }
                }
            }
        }
        if let Some(buffer) = state.buffer
            && state.machine.buffers.faults.contains_key(&buffer)
        {
            for ok in [false, true] {
                let mut next = state.clone();
                next.depth += 1;
                let plan = next.machine.buffers.prepare_faults(buffer, 0, 1);
                next.machine.buffers.finish_faults(plan, ok);
                if !ok {
                    next.machine.lifecycle.child_error(4, true, |e| e + 10);
                }
                push(next, &mut queue);
            }
        }
        for policy in [SyncPolicy::StopOnError, SyncPolicy::DrainAll] {
            let mut next = state.clone();
            next.depth += 1;
            let mut frame = ChildSyncFrame::new(2, policy);
            loop {
                match frame.next() {
                    ChildSyncNext::Request { pending, .. } => {
                        frame = pending.resolved(Err(5));
                    }
                    ChildSyncNext::Complete(_) => break,
                }
            }
            next.machine.lifecycle.child_error(5, false, |e| e + 10);
            next.fatal = state.fatal.or(Some(15));
            push(next, &mut queue);
        }
        if let Some(buffer) = state.buffer {
            for outcomes in 0..9 {
                let mut next = state.clone();
                next.depth += 1;
                let handles = &mut next
                    .machine
                    .buffers
                    .entries
                    .get_mut(&buffer)
                    .unwrap()
                    .handles;
                let mut frame = BufferReleaseFrame::new();
                loop {
                    match frame.next(handles) {
                        BufferReleaseNext::Request { child, pending, .. } => {
                            let outcome = (outcomes / 3usize.pow(child as u32)) % 3;
                            frame = pending.finished(
                                handles,
                                if outcome == 0 { Ok(()) } else { Err(6) },
                                outcome == 2,
                            );
                        }
                        BufferReleaseNext::Complete(_) => break,
                    }
                }
                if next
                    .machine
                    .buffers
                    .finish_release(buffer, |logical| logical.handles.all_released())
                {
                    next.buffer = None;
                }
                push(next, &mut queue);
            }
        }
        if let Some(module) = state.module {
            let mut next = state.clone();
            next.depth += 1;
            if let Some(pending) = next.machine.modules.begin_release(module) {
                assert_eq!(next.machine.modules.lookup_cached(&9), None);
                let mut frame: ModuleReleaseFrame<u8, u8> = ModuleReleaseFrame::new(pending);
                loop {
                    match frame.next() {
                        ModuleReleaseNext::Request { child, pending, .. } => {
                            frame =
                                pending.released(&mut next.machine.modules, module, Ok(()), false);
                            assert!(child < 2);
                        }
                        ModuleReleaseNext::Complete(_) => break,
                    }
                }
                next.module = None;
                push(next, &mut queue);
            }
        }
        if state.fatal.is_none() {
            let mut next = state.clone();
            next.depth += 1;
            next.machine
                .lifecycle
                .child_error(7, false, |error| error + 10);
            next.fatal = Some(17);
            push(next, &mut queue);
        }
        // A deferred write cannot become current through a failed scatter.
        if let Some(buffer) = state.buffer {
            let mut next = state.clone();
            next.depth += 1;
            let residency = &mut next
                .machine
                .buffers
                .entries
                .get_mut(&buffer)
                .unwrap()
                .residency;
            residency.bump_version().unwrap();
            next.machine
                .lifecycle
                .child_error(8, true, |error| error + 10);
            push(next, &mut queue);
        }
    }
    assert!(seen.len() > 20);
}
