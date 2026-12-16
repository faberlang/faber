//! Pure buffer and first-fatal-error transitions, independent of device effects.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Lifecycle<E> {
    fatal: Option<E>,
}

impl<E: Clone> Lifecycle<E> {
    pub(super) fn new() -> Self {
        Self { fatal: None }
    }

    pub(super) fn fatal(&self) -> Option<&E> {
        self.fatal.as_ref()
    }

    /// Recoverable errors pass through even after a fatal error. A new fatal
    /// error is attributed once; subsequent fatal errors return the first.
    pub(super) fn child_error(
        &mut self,
        error: E,
        recoverable: bool,
        attribute: impl FnOnce(E) -> E,
    ) -> (E, bool) {
        if recoverable {
            return (error, false);
        }
        if let Some(first) = &self.fatal {
            return (first.clone(), false);
        }
        let attributed = attribute(error);
        self.fatal = Some(attributed.clone());
        (attributed, true)
    }
}

/// Child allocations retained by a logical buffer. A failed release can have
/// consumed the handle already; only the child's ownership answer decides
/// whether the handle must remain available for retry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Handles<H>(Vec<Option<H>>);

impl<H> From<Vec<Option<H>>> for Handles<H> {
    fn from(handles: Vec<Option<H>>) -> Self {
        Self(handles)
    }
}

impl<H> Handles<H> {
    pub(super) fn as_slice(&self) -> &[Option<H>] {
        &self.0
    }

    pub(super) fn finish_release(&mut self, child: usize, still_owned: bool) {
        if !still_owned && let Some(slot) = self.0.get_mut(child) {
            *slot = None;
        }
    }

    pub(super) fn all_released(&self) -> bool {
        self.0.iter().all(Option::is_none)
    }
}

/// Cursor over a buffer release attempt. Every retained child is attempted
/// once, even after an error; the ownership result determines retry state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BufferReleaseFrame<E> {
    next: usize,
    errors: ReleaseErrors<E>,
}

pub(super) enum BufferReleaseNext<H, E> {
    Request {
        child: usize,
        handle: H,
        pending: PendingBufferRelease<E>,
    },
    Complete(Option<ReleaseError<E>>),
}

pub(super) struct PendingBufferRelease<E> {
    frame: BufferReleaseFrame<E>,
    child: usize,
}

impl<E> BufferReleaseFrame<E> {
    pub(super) fn new() -> Self {
        Self {
            next: 0,
            errors: ReleaseErrors::new(),
        }
    }

    pub(super) fn next<H: Clone>(mut self, handles: &Handles<H>) -> BufferReleaseNext<H, E> {
        while let Some(slot) = handles.as_slice().get(self.next) {
            let child = self.next;
            self.next += 1;
            if let Some(handle) = slot {
                return BufferReleaseNext::Request {
                    child,
                    handle: handle.clone(),
                    pending: PendingBufferRelease { frame: self, child },
                };
            }
        }
        BufferReleaseNext::Complete(self.errors.finish())
    }
}

impl<E> PendingBufferRelease<E> {
    pub(super) fn finished<H>(
        mut self,
        handles: &mut Handles<H>,
        result: Result<(), E>,
        still_owned: bool,
    ) -> BufferReleaseFrame<E> {
        match result {
            Ok(()) => handles.finish_release(self.child, false),
            Err(error) => {
                handles.finish_release(self.child, still_owned);
                self.frame.errors.record(ReleaseError::Child {
                    child: self.child,
                    error,
                });
            }
        }
        self.frame
    }
}

/// A module's cache is already evicted before this frame is constructed.
/// Every pending child is attempted, retaining ownership on identity errors or
/// on failed releases that did not consume the physical module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModuleReleaseFrame<M, E> {
    children: Vec<(usize, M)>,
    next: usize,
    errors: ReleaseErrors<E>,
}

pub(super) enum ModuleReleaseNext<M, E> {
    Request {
        child: usize,
        module: M,
        pending: PendingModuleRelease<M, E>,
    },
    Complete(Option<ReleaseError<E>>),
}

pub(super) struct PendingModuleRelease<M, E> {
    frame: ModuleReleaseFrame<M, E>,
    child: usize,
}

impl<M: Copy, E> ModuleReleaseFrame<M, E> {
    pub(super) fn new(children: Vec<(usize, M)>) -> Self {
        Self {
            children,
            next: 0,
            errors: ReleaseErrors::new(),
        }
    }

    pub(super) fn next(mut self) -> ModuleReleaseNext<M, E> {
        if let Some(&(child, module)) = self.children.get(self.next) {
            self.next += 1;
            ModuleReleaseNext::Request {
                child,
                module,
                pending: PendingModuleRelease { frame: self, child },
            }
        } else {
            ModuleReleaseNext::Complete(self.errors.finish())
        }
    }
}

impl<M: Copy + Eq, E> PendingModuleRelease<M, E> {
    pub(super) fn identity_failed(mut self, error: E) -> ModuleReleaseFrame<M, E> {
        self.frame.errors.record(ReleaseError::Unattributed(error));
        self.frame
    }

    pub(super) fn released<K: Ord + Clone>(
        mut self,
        modules: &mut super::module_table::SpanModuleTable<K, M>,
        id: u64,
        result: Result<(), E>,
        still_owned: bool,
    ) -> ModuleReleaseFrame<M, E> {
        match result {
            Ok(()) => modules.mark_child_released(id, self.child),
            Err(error) => {
                if !still_owned {
                    modules.mark_child_released(id, self.child);
                }
                self.frame.errors.record(ReleaseError::Child {
                    child: self.child,
                    error,
                });
            }
        }
        self.frame
    }
}

/// Child synchronization has two policies: an explicit sync stops at its
/// first error, while a host wait attempts every child and returns the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SyncPolicy {
    StopOnError,
    DrainAll,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ChildSyncFrame<E> {
    next: usize,
    count: usize,
    policy: SyncPolicy,
    first_error: Option<E>,
}

pub(super) enum ChildSyncNext<E> {
    Request {
        child: usize,
        pending: PendingChildSync<E>,
    },
    Complete(Result<(), E>),
}

pub(super) struct PendingChildSync<E>(ChildSyncFrame<E>);

impl<E> ChildSyncFrame<E> {
    pub(super) fn new(count: usize, policy: SyncPolicy) -> Self {
        Self {
            next: 0,
            count,
            policy,
            first_error: None,
        }
    }

    pub(super) fn next(mut self) -> ChildSyncNext<E> {
        if self.next == self.count
            || (self.policy == SyncPolicy::StopOnError && self.first_error.is_some())
        {
            return ChildSyncNext::Complete(self.first_error.map_or(Ok(()), Err));
        }
        let child = self.next;
        self.next += 1;
        ChildSyncNext::Request {
            child,
            pending: PendingChildSync(self),
        }
    }
}

impl<E> PendingChildSync<E> {
    pub(super) fn resolved(mut self, result: Result<(), E>) -> ChildSyncFrame<E> {
        if let Err(error) = result
            && self.0.first_error.is_none()
        {
            self.0.first_error = Some(error);
        }
        self.0
    }
}

/// A replica write becomes coherent only after each child accepted its write.
/// Missing handles and child failures leave the completed prefix untouched and
/// never produce the completion transition.
#[derive(Clone, Debug)]
pub(super) struct ReplicaWriteFrame<H> {
    remaining: std::vec::IntoIter<Option<H>>,
    next: usize,
    offset: u64,
    len: u64,
}

pub(super) enum ReplicaWriteNext<H> {
    Request {
        child: usize,
        handle: Option<H>,
        pending: PendingReplicaWrite<H>,
    },
    Complete(CompletedReplicaWrite),
}

pub(super) struct CompletedReplicaWrite {
    offset: u64,
    len: u64,
}

impl CompletedReplicaWrite {
    pub(super) fn commit(self, residency: &mut super::residency::Residency) -> Option<()> {
        residency.host_written(self.offset, self.len)
    }
}

pub(super) struct PendingReplicaWrite<H>(ReplicaWriteFrame<H>);

impl<H> ReplicaWriteFrame<H> {
    pub(super) fn new(handles: Vec<Option<H>>, offset: u64, len: u64) -> Self {
        Self {
            remaining: handles.into_iter(),
            next: 0,
            offset,
            len,
        }
    }

    pub(super) fn next(mut self) -> ReplicaWriteNext<H> {
        match self.remaining.next() {
            Some(handle) => {
                let child = self.next;
                self.next += 1;
                ReplicaWriteNext::Request {
                    child,
                    handle,
                    pending: PendingReplicaWrite(self),
                }
            }
            None => ReplicaWriteNext::Complete(CompletedReplicaWrite {
                offset: self.offset,
                len: self.len,
            }),
        }
    }
}

impl<H> PendingReplicaWrite<H> {
    pub(super) fn written(self) -> ReplicaWriteFrame<H> {
        self.0
    }
}

/// Private opening owns a newly created child through discovery and open.
/// Only an opened child contributes an ordinal to the published sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OpenFrame<O, C> {
    count: usize,
    ordinals: Vec<O>,
    phase: OpenPhase<O, C>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum OpenPhase<O, C> {
    Create,
    DiscoverFirst,
    DiscoverNew(C),
    OpenFirst(O),
    OpenNew(C, O),
}

pub(super) enum OpenNext<O, C> {
    Create {
        child: usize,
        pending: PendingOpenCreate<O>,
    },
    DiscoverFirst {
        pending: PendingOpenFirstDiscover<O>,
    },
    DiscoverNew {
        child: usize,
        runtime: C,
        pending: PendingOpenNewDiscover<O>,
    },
    OpenFirst {
        pending: PendingOpenDevice<O>,
    },
    OpenNew {
        child: usize,
        runtime: C,
        pending: PendingOpenDevice<O>,
    },
    Complete(Vec<O>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingOpenCreate<O> {
    count: usize,
    ordinals: Vec<O>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingOpenFirstDiscover<O> {
    count: usize,
    ordinals: Vec<O>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingOpenNewDiscover<O> {
    count: usize,
    ordinals: Vec<O>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingOpenDevice<O> {
    count: usize,
    ordinals: Vec<O>,
    ordinal: O,
}

impl<O, C> OpenFrame<O, C> {
    pub(super) fn new(count: usize) -> Self {
        Self {
            count,
            ordinals: Vec::with_capacity(count),
            phase: OpenPhase::DiscoverFirst,
        }
    }

    pub(super) fn next(self) -> OpenNext<O, C> {
        let Self {
            count,
            ordinals,
            phase,
        } = self;
        let child = ordinals.len();
        if child == count {
            return OpenNext::Complete(ordinals);
        }
        match phase {
            OpenPhase::Create => OpenNext::Create {
                child,
                pending: PendingOpenCreate { count, ordinals },
            },
            OpenPhase::DiscoverFirst => OpenNext::DiscoverFirst {
                pending: PendingOpenFirstDiscover { count, ordinals },
            },
            OpenPhase::DiscoverNew(runtime) => OpenNext::DiscoverNew {
                child,
                runtime,
                pending: PendingOpenNewDiscover { count, ordinals },
            },
            OpenPhase::OpenFirst(ordinal) => OpenNext::OpenFirst {
                pending: PendingOpenDevice {
                    count,
                    ordinals,
                    ordinal,
                },
            },
            OpenPhase::OpenNew(runtime, ordinal) => OpenNext::OpenNew {
                child,
                runtime,
                pending: PendingOpenDevice {
                    count,
                    ordinals,
                    ordinal,
                },
            },
        }
    }
}

impl<O> PendingOpenCreate<O> {
    pub(super) fn created<C>(self, runtime: C) -> OpenFrame<O, C> {
        OpenFrame {
            count: self.count,
            ordinals: self.ordinals,
            phase: OpenPhase::DiscoverNew(runtime),
        }
    }
}
impl<O> PendingOpenFirstDiscover<O> {
    pub(super) fn discovered<C>(self, ordinal: O) -> OpenFrame<O, C> {
        OpenFrame {
            count: self.count,
            ordinals: self.ordinals,
            phase: OpenPhase::OpenFirst(ordinal),
        }
    }
}
impl<O> PendingOpenNewDiscover<O> {
    pub(super) fn discovered<C>(self, runtime: C, ordinal: O) -> OpenFrame<O, C> {
        OpenFrame {
            count: self.count,
            ordinals: self.ordinals,
            phase: OpenPhase::OpenNew(runtime, ordinal),
        }
    }
}
impl<O> PendingOpenDevice<O> {
    pub(super) fn opened<C>(mut self) -> OpenFrame<O, C> {
        self.ordinals.push(self.ordinal);
        OpenFrame {
            count: self.count,
            ordinals: self.ordinals,
            phase: OpenPhase::Create,
        }
    }
}

/// Pure compilation progress: publication is possible only after every child
/// has returned a module. A failed child leaves the acquired prefix unpublished,
/// matching the driver's existing ownership semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CompilationFrame<M> {
    count: usize,
    children: Vec<M>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum CompilationNext<M> {
    Request {
        child: usize,
        pending: PendingCompilation<M>,
    },
    Complete(Vec<M>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingCompilation<M>(CompilationFrame<M>);

impl<M> CompilationFrame<M> {
    pub(super) fn new(count: usize) -> Self {
        Self {
            count,
            children: Vec::with_capacity(count),
        }
    }

    pub(super) fn next(self) -> CompilationNext<M> {
        if self.children.len() == self.count {
            CompilationNext::Complete(self.children)
        } else {
            CompilationNext::Request {
                child: self.children.len(),
                pending: PendingCompilation(self),
            }
        }
    }
}

impl<M> PendingCompilation<M> {
    pub(super) fn compiled(mut self, module: M) -> CompilationFrame<M> {
        self.0.children.push(module);
        self.0
    }
}

/// An unpublished prefix of child allocations, in partition order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AllocationFrame<'a, H> {
    handles: Vec<Option<H>>,
    extents: &'a [(u64, u64)],
    slab: bool,
}

/// The next driver effect, or a complete set ready to publish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum AllocationNext<'a, H> {
    Request {
        child: usize,
        len: u64,
        pending: PendingAllocation<'a, H>,
    },
    Complete(Handles<H>),
}

/// A request has been issued; only its result can advance or abort the frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PendingAllocation<'a, H>(AllocationFrame<'a, H>);

impl<'a, H> AllocationFrame<'a, H> {
    pub(super) fn new(extents: &'a [(u64, u64)], slab: bool) -> Self {
        Self {
            handles: Vec::with_capacity(extents.len()),
            extents,
            slab,
        }
    }

    /// Empty slab extents require no driver call, but retain their child slot.
    pub(super) fn next(mut self) -> AllocationNext<'a, H> {
        while let Some(&(lo, hi)) = self.extents.get(self.handles.len()) {
            if self.slab && lo == hi {
                self.handles.push(None);
            } else {
                return AllocationNext::Request {
                    child: self.handles.len(),
                    len: hi - lo,
                    pending: PendingAllocation(self),
                };
            }
        }
        AllocationNext::Complete(self.handles.into())
    }
}

impl<'a, H> PendingAllocation<'a, H> {
    pub(super) fn acquired(mut self, handle: H) -> AllocationFrame<'a, H> {
        self.0.handles.push(Some(handle));
        self.0
    }

    pub(super) fn rollback(self) -> AllocationRollback<H> {
        AllocationRollback {
            children: self.0.handles.into_iter().enumerate(),
        }
    }
}

/// Rollback stops at the first child release error, which supersedes the
/// allocation refusal. Remaining child handles follow the existing ownership
/// semantics when that pending frame is dropped.
#[derive(Clone, Debug)]
pub(super) struct AllocationRollback<H> {
    children: std::iter::Enumerate<std::vec::IntoIter<Option<H>>>,
}

pub(super) enum AllocationRollbackNext<H> {
    Request {
        child: usize,
        handle: H,
        pending: PendingAllocationRollback<H>,
    },
    Complete,
}

pub(super) struct PendingAllocationRollback<H>(AllocationRollback<H>);

impl<H> AllocationRollback<H> {
    pub(super) fn next(mut self) -> AllocationRollbackNext<H> {
        match self
            .children
            .find_map(|(child, handle)| handle.map(|handle| (child, handle)))
        {
            Some((child, handle)) => AllocationRollbackNext::Request {
                child,
                handle,
                pending: PendingAllocationRollback(self),
            },
            None => AllocationRollbackNext::Complete,
        }
    }
}

impl<H> PendingAllocationRollback<H> {
    pub(super) fn released(self) -> AllocationRollback<H> {
        self.0
    }
}

/// Logical buffers and deferred faults share a lifetime: retirement removes
/// both together only after every child has relinquished its handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BufferTable<L, F> {
    pub(super) entries: BTreeMap<u64, L>,
    pub(super) faults: BTreeMap<u64, F>,
}

impl<L, F> BufferTable<L, F> {
    pub(super) fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            faults: BTreeMap::new(),
        }
    }

    pub(super) fn finish_release(
        &mut self,
        id: u64,
        all_released: impl FnOnce(&L) -> bool,
    ) -> bool {
        if !self.entries.get(&id).is_some_and(all_released) {
            return false;
        }
        self.entries.remove(&id);
        self.faults.remove(&id);
        true
    }
}

/// Shared namespace for logical buffers and modules. IDs are never recycled,
/// including after release, and exhaustion leaves the sequence unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResourceIds {
    next: u64,
}

impl ResourceIds {
    pub(super) fn new() -> Self {
        Self { next: 1 }
    }

    pub(super) fn mint(&mut self) -> Option<u64> {
        let next = self.next.checked_add(1)?;
        Some(std::mem::replace(&mut self.next, next))
    }

    #[cfg(test)]
    pub(super) fn starting_at(next: u64) -> Self {
        Self { next }
    }
}

/// Release tries every child, but reports only its first error. A failure to
/// construct a physical identity is not a child error and must not poison it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ReleaseError<E> {
    Child { child: usize, error: E },
    Unattributed(E),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReleaseErrors<E>(Option<ReleaseError<E>>);

impl<E> ReleaseErrors<E> {
    pub(super) fn new() -> Self {
        Self(None)
    }

    pub(super) fn record(&mut self, error: ReleaseError<E>) {
        if self.0.is_none() {
            self.0 = Some(error);
        }
    }

    pub(super) fn finish(self) -> Option<ReleaseError<E>> {
        self.0
    }
}

/// The logical resource namespace and both of its publication tables.
/// Child driver work happens before these atomic publication transitions.
#[derive(Clone, Debug)]
pub(super) struct SpanState<L, F, K, M, O, S, E, C: Ord> {
    ids: ResourceIds,
    pub(super) buffers: BufferTable<L, F>,
    pub(super) modules: super::module_table::SpanModuleTable<K, M>,
    pub(super) operations: super::operation::Operations<M, O>,
    pub(super) scratch: BTreeMap<u64, S>,
    pub(super) lifecycle: Lifecycle<E>,
    pub(super) launches: super::launch::LaunchLedger<C>,
}

impl<L, F, K: Ord + Clone, M: Copy + Eq, O: super::operation::OperationKind, S, E: Clone, C: Ord>
    SpanState<L, F, K, M, O, S, E, C>
{
    pub(super) fn new() -> Self {
        Self {
            ids: ResourceIds::new(),
            buffers: BufferTable::new(),
            modules: super::module_table::SpanModuleTable::new(),
            operations: super::operation::Operations::new(),
            scratch: BTreeMap::new(),
            lifecycle: Lifecycle::new(),
            launches: super::launch::LaunchLedger::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn starting_at(next: u64) -> Self {
        Self {
            ids: ResourceIds::starting_at(next),
            buffers: BufferTable::new(),
            modules: super::module_table::SpanModuleTable::new(),
            operations: super::operation::Operations::new(),
            scratch: BTreeMap::new(),
            lifecycle: Lifecycle::new(),
            launches: super::launch::LaunchLedger::new(),
        }
    }

    /// A release attempt invalidates matching completion even if scratch
    /// cleanup subsequently fails and the module remains live.
    pub(super) fn begin_module_teardown(&mut self, module: &M) {
        self.operations.invalidate_module(module);
    }

    /// Retain scratch on either failure so teardown can retry both resources.
    pub(super) fn finish_scratch_teardown(
        &mut self,
        module: u64,
        status_ok: bool,
        partial_ok: bool,
    ) {
        if status_ok && partial_ok {
            self.scratch.remove(&module);
        }
    }

    pub(super) fn publish_buffer(&mut self, make: impl FnOnce() -> L) -> Option<u64> {
        let id = self.ids.mint()?;
        self.buffers.entries.insert(id, make());
        Some(id)
    }

    #[cfg(test)]
    pub(super) fn next_id(&self) -> u64 {
        self.ids.next
    }

    pub(super) fn publish_module(&mut self, key: K, children: Vec<M>) -> Option<u64> {
        let id = self.ids.mint()?;
        self.modules.insert_live(id, key, children);
        Some(id)
    }
}
