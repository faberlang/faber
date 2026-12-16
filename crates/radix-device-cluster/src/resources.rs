//! Worker-owned opaque resources and bounded submission/completion accounting.

use crate::protocol::{
    CompletionId, Identity, JobId, Limits, MAX_COLLECTION_ITEMS, ProtocolError, RemoteHandle,
    RequestId, SessionId,
};
use std::collections::{BTreeMap, BTreeSet};

struct Resource<T> {
    generation: u64,
    bytes: u64,
    value: T,
}

/// This table is owned by exactly one admitted job/session and worker incarnation.
/// Caller addresses and device-native event values are never accepted as handles.
///
/// # Uniform handle ID and generation invariant
/// - Only live handles reside in `entries` (`entries.len() <= max_handles`). `ProtocolError::Budget`
///   is returned solely when live handle count or live byte budget would be exceeded.
/// - Every fresh handle ID (`id > high_water_id`, or the first allocation) must start at
///   `generation == 1`.
/// - Every reuse of a previously reached ID (`id <= high_water_id`) must carry a strictly greater
///   generation than any generation allocated so far (`generation > max_generation`).
/// - Because every allocation either introduces a strictly higher ID at generation 1 or raises
///   `max_generation` strictly above all prior allocations, no `(id, generation)` pair can ever
///   be allocated twice while total table state stays strictly `O(max_handles)` forever.
/// - `recent_releases` retains up to `max_handles` recently released `(id, generation)` pairs
///   solely for idempotent repeated `release()` (`Ok(None)`), never for allocation legality.
pub struct ResourceTable<T> {
    pub job: JobId,
    pub session: SessionId,
    identity: Identity,
    budget: u64,
    used: u64,
    max_handles: usize,
    /// Live handles only (`entries.len() <= max_handles`).
    entries: BTreeMap<u64, Resource<T>>,
    /// Highest handle ID ever allocated (`None` before the first allocation).
    high_water_id: Option<u64>,
    /// Highest handle generation ever allocated (`0` before the first allocation).
    max_generation: u64,
    /// Bounded (`<= max_handles`) cache of recently released `(id -> (generation, release_seq))`
    /// for idempotent repeated `release()` calls.
    recent_releases: BTreeMap<u64, (u64, u64)>,
    /// FIFO eviction order (`release_seq -> id`) paired 1:1 with `recent_releases`.
    recent_release_order: BTreeMap<u64, u64>,
    release_seq: u64,
    closed: bool,
}

impl<T> ResourceTable<T> {
    /// # Errors
    /// Rejects zero or excessive resource budgets.
    pub fn new(
        job: JobId,
        session: SessionId,
        identity: Identity,
        budget: u64,
        max_handles: usize,
    ) -> Result<Self, ProtocolError> {
        if budget == 0 || max_handles == 0 || max_handles > MAX_COLLECTION_ITEMS {
            return Err(ProtocolError::Budget);
        }
        Ok(Self {
            job,
            session,
            identity,
            budget,
            used: 0,
            max_handles,
            entries: BTreeMap::new(),
            high_water_id: None,
            max_generation: 0,
            recent_releases: BTreeMap::new(),
            recent_release_order: BTreeMap::new(),
            release_seq: 0,
            closed: false,
        })
    }

    /// The factory runs only after identity, generation, count and byte-budget checks.
    /// # Errors
    /// Rejects stale/repeated handles, exhausted budgets, a closed session or factory failure.
    pub fn allocate(
        &mut self,
        handle: RemoteHandle,
        bytes: u64,
        factory: impl FnOnce() -> Result<T, ProtocolError>,
    ) -> Result<(), ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        self.check_identity(handle)?;
        let used = self.used.checked_add(bytes).ok_or(ProtocolError::Budget)?;
        if bytes == 0 || used > self.budget {
            return Err(ProtocolError::Budget);
        }
        if self.entries.contains_key(&handle.id) {
            return Err(ProtocolError::Duplicate);
        }
        let is_fresh = self.high_water_id.is_none_or(|hw| handle.id > hw);
        if is_fresh {
            if handle.generation != 1 {
                return Err(ProtocolError::Duplicate);
            }
        } else if handle.generation <= self.max_generation {
            return Err(ProtocolError::Duplicate);
        }
        if self.entries.len() >= self.max_handles {
            return Err(ProtocolError::Budget);
        }
        let value = factory()?;
        if is_fresh {
            self.high_water_id = Some(handle.id);
        }
        self.max_generation = self.max_generation.max(handle.generation);
        if let Some((_, seq)) = self.recent_releases.remove(&handle.id) {
            self.recent_release_order.remove(&seq);
        }
        self.entries.insert(
            handle.id,
            Resource {
                generation: handle.generation,
                bytes,
                value,
            },
        );
        self.used = used;
        Ok(())
    }

    /// # Errors
    /// Rejects a closed session, stale identity/generation or an out-of-bounds byte range.
    pub fn get(&self, handle: RemoteHandle, offset: u64, bytes: u64) -> Result<&T, ProtocolError> {
        Ok(&self.resource(handle, offset, bytes)?.value)
    }

    /// # Errors
    /// Rejects a closed session, stale identity/generation or an out-of-bounds byte range.
    pub fn get_mut(
        &mut self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
    ) -> Result<&mut T, ProtocolError> {
        self.resource(handle, offset, bytes)?;
        self.entries
            .get_mut(&handle.id)
            .map(|entry| &mut entry.value)
            .ok_or(ProtocolError::StaleHandle)
    }

    fn resource(
        &self,
        handle: RemoteHandle,
        offset: u64,
        bytes: u64,
    ) -> Result<&Resource<T>, ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        self.check_identity(handle)?;
        let resource = self
            .entries
            .get(&handle.id)
            .ok_or(ProtocolError::StaleHandle)?;
        if resource.generation != handle.generation {
            return Err(ProtocolError::StaleHandle);
        }
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > resource.bytes)
        {
            return Err(ProtocolError::Range);
        }
        Ok(resource)
    }

    /// # Errors
    /// Rejects an unknown handle, wrong worker incarnation or mismatched generation.
    pub fn release(&mut self, handle: RemoteHandle) -> Result<Option<T>, ProtocolError> {
        self.check_identity(handle)?;
        if let Some(resource) = self.entries.get(&handle.id) {
            if resource.generation != handle.generation {
                return Err(ProtocolError::StaleHandle);
            }
            if let Some(removed) = self.entries.remove(&handle.id) {
                self.used -= removed.bytes;
                self.record_recent_release(handle.id, removed.generation);
                return Ok(Some(removed.value));
            }
        }
        if self
            .recent_releases
            .get(&handle.id)
            .is_some_and(|&(generation, _)| generation == handle.generation)
        {
            return Ok(None);
        }
        Err(ProtocolError::StaleHandle)
    }

    /// Repeating cancel/close is safe. The owner releases these local runtime values.
    pub fn cancel(&mut self) -> Vec<T> {
        self.closed = true;
        self.used = 0;
        self.recent_releases.clear();
        self.recent_release_order.clear();
        std::mem::take(&mut self.entries)
            .into_values()
            .map(|resource| resource.value)
            .collect()
    }

    pub fn used_bytes(&self) -> u64 {
        self.used
    }

    fn record_recent_release(&mut self, id: u64, generation: u64) {
        if let Some((_, old_seq)) = self.recent_releases.remove(&id) {
            self.recent_release_order.remove(&old_seq);
        }
        let seq = self.release_seq;
        self.release_seq = self.release_seq.wrapping_add(1);
        self.recent_releases.insert(id, (generation, seq));
        self.recent_release_order.insert(seq, id);
        while self.recent_releases.len() > self.max_handles {
            if let Some((_, oldest_id)) = self.recent_release_order.pop_first() {
                self.recent_releases.remove(&oldest_id);
            } else {
                break;
            }
        }
    }

    fn check_identity(&self, handle: RemoteHandle) -> Result<(), ProtocolError> {
        if handle.worker != self.identity.worker || handle.incarnation != self.identity.incarnation
        {
            return Err(ProtocolError::StaleHandle);
        }
        Ok(())
    }
}

/// Accepted submissions consume budget until their explicit completion arrives.
/// Monotonic request IDs prevent replay without retaining an unbounded request history.
pub struct SubmissionLedger {
    limits: Limits,
    last_request: Option<RequestId>,
    last_completion: Option<CompletionId>,
    inflight_bytes: u64,
    pending: BTreeMap<CompletionId, Pending>,
    completed: BTreeSet<CompletionId>,
    closed: bool,
}

struct Pending {
    request: RequestId,
    bytes: u64,
    waits: Vec<CompletionId>,
}

impl SubmissionLedger {
    /// # Errors
    /// Rejects invalid protocol limits.
    pub fn new(limits: Limits) -> Result<Self, ProtocolError> {
        limits.validate()?;
        Ok(Self {
            limits,
            last_request: None,
            last_completion: None,
            inflight_bytes: 0,
            pending: BTreeMap::new(),
            completed: BTreeSet::new(),
            closed: false,
        })
    }

    /// # Errors
    /// Rejects replay, unknown dependencies, exhausted in-flight budgets or a closed session.
    pub fn accept(
        &mut self,
        request: RequestId,
        completion: CompletionId,
        bytes: u64,
        waits: &[CompletionId],
    ) -> Result<(), ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        if self.last_request.is_some_and(|last| request <= last)
            || self.last_completion.is_some_and(|last| completion <= last)
            || self.pending.contains_key(&completion)
            || self.completed.contains(&completion)
        {
            return Err(ProtocolError::Duplicate);
        }
        if waits.len() > MAX_COLLECTION_ITEMS
            || waits
                .iter()
                .any(|id| !self.completed.contains(id) && !self.pending.contains_key(id))
        {
            return Err(ProtocolError::Dependency);
        }
        if self.pending.len() >= self.limits.max_inflight_commands as usize
            || self.pending.len() + self.completed.len() >= MAX_COLLECTION_ITEMS
        {
            return Err(ProtocolError::Budget);
        }
        let total = self
            .inflight_bytes
            .checked_add(bytes)
            .ok_or(ProtocolError::Budget)?;
        if total > self.limits.max_inflight_bytes {
            return Err(ProtocolError::Budget);
        }
        self.last_request = Some(request);
        self.last_completion = Some(completion);
        self.inflight_bytes = total;
        self.pending.insert(
            completion,
            Pending {
                request,
                bytes,
                waits: waits.to_vec(),
            },
        );
        Ok(())
    }

    pub fn dependencies_complete(&self, waits: &[CompletionId]) -> bool {
        !self.closed && waits.iter().all(|id| self.completed.contains(id))
    }

    /// # Errors
    /// Rejects a completion that is not pending or belongs to a closed session.
    pub fn complete(&mut self, completion: CompletionId) -> Result<RequestId, ProtocolError> {
        if self.closed {
            return Err(ProtocolError::Closed);
        }
        let pending = self
            .pending
            .get(&completion)
            .ok_or(ProtocolError::Dependency)?;
        if !self.dependencies_complete(&pending.waits) {
            return Err(ProtocolError::Dependency);
        }
        let pending = self
            .pending
            .remove(&completion)
            .ok_or(ProtocolError::Dependency)?;
        self.inflight_bytes -= pending.bytes;
        self.completed.insert(completion);
        Ok(pending.request)
    }

    /// Forget only after every consumer has completed; future dependencies then fail closed.
    /// # Errors
    /// Rejects an unknown or still-pending completion.
    pub fn retire_completion(&mut self, completion: CompletionId) -> Result<(), ProtocolError> {
        if self
            .pending
            .values()
            .any(|pending| pending.waits.contains(&completion))
        {
            return Err(ProtocolError::Dependency);
        }
        if !self.completed.remove(&completion) {
            return Err(ProtocolError::Dependency);
        }
        Ok(())
    }

    pub fn cancel(&mut self) {
        self.closed = true;
        self.pending.clear();
        self.completed.clear();
        self.inflight_bytes = 0;
    }
    pub fn inflight_bytes(&self) -> u64 {
        self.inflight_bytes
    }
}

#[cfg(test)]
#[path = "protocol_test.rs"]
mod protocol_test;
