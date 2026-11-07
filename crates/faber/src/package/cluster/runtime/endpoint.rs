//! Uniform protocol-effect dispatch for local and authenticated network workers.
//!
//! This wrapper keeps storage/launch planning independent of transport. Arguments and string
//! errors pass through unchanged to `LocalClient` or `WorkerClient`; it adds no retries,
//! validation, ownership decisions, or statistics. Local submission executes synchronously,
//! while network submission can return before completion. Both require explicit receipt
//! observation before dependency retirement. The runtime's lifecycle code translates errors
//! and owns shutdown of these endpoints.

use super::{LocalClient, WorkerClient, wire};

/// Transport choice for one configured worker; both variants retain private worker stores.
pub(super) enum Endpoint {
    /// Authenticated network control channel and its auxiliary halo channels.
    Remote(Box<WorkerClient>),
    /// In-process worker dispatcher with launch/transfer receipt queues.
    Local(Box<LocalClient>),
}

/// Keep identical forwarding semantics for both transports; policy belongs in the caller.
macro_rules! route {
    ($self:expr, $method:ident($($argument:expr),* $(,)?)) => {
        match $self { Endpoint::Remote(client) => client.$method($($argument),*), Endpoint::Local(client) => client.$method($($argument),*) }
    };
}
impl Endpoint {
    /// Upload and prepare nonempty artifact bytes.
    ///
    /// # Errors
    /// Returns worker/transport or preparation-receipt errors.
    pub(super) fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        route!(self, prepare(id, bytes))
    }

    /// Allocate a 16-byte-aligned private range under a supplied handle and global partition ID.
    ///
    /// # Errors
    /// Returns worker/transport errors or a mismatched allocation receipt.
    pub(super) fn allocate(
        &mut self,
        partition: u32,
        handle: wire::RemoteHandle,
        bytes: u64,
    ) -> Result<(), String> {
        route!(self, allocate(partition, handle, bytes))
    }

    /// Publish a byte slice at the supplied private offset/version; empty data sends no chunks.
    ///
    /// # Errors
    /// Returns worker/transport or acknowledgement errors; earlier chunks are not rolled back.
    pub(super) fn write(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        version: u64,
        data: &[u8],
    ) -> Result<(), String> {
        route!(self, write(handle, offset, version, data))
    }

    /// Read exactly the requested bytes/version after a producer ID (`0` means ready).
    ///
    /// The caller supplies a nonempty valid range.
    ///
    /// # Errors
    /// Returns worker/transport or chunk-shape errors.
    pub(super) fn read(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        bytes: u64,
        version: u64,
        after: u64,
    ) -> Result<Vec<u8>, String> {
        route!(self, read(handle, offset, bytes, version, after))
    }

    /// Submit an ordered launch batch; local execution finishes before return, remote may not.
    ///
    /// # Errors
    /// Returns worker/transport, queue, or acceptance errors. Completions require `complete`.
    pub(super) fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        route!(self, submit(launches))
    }

    /// Observe launch IDs in order; an empty ID list consumes no receipts.
    ///
    /// # Errors
    /// Returns worker/transport or missing/mismatched-ID errors.
    pub(super) fn complete(&mut self, ids: &[wire::CompletionId]) -> Result<(), String> {
        route!(self, complete(ids))
    }

    /// Execute a source-side store/peer copy and await its completion.
    ///
    /// In-process transfers across distinct local workers are instead staged by buffer logic.
    ///
    /// # Errors
    /// Returns worker/transport or transfer-receipt errors.
    pub(super) fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        route!(self, transfer(transfer))
    }

    /// Return an i64 sum of `elements` i32 cells at a private byte offset/version.
    ///
    /// The caller supplies producer and fresh completion IDs.
    ///
    /// # Errors
    /// Returns worker/transport or reduction-receipt errors.
    pub(super) fn reduce(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        elements: u32,
        version: u64,
        after: u64,
        completion: u64,
    ) -> Result<i64, String> {
        route!(
            self,
            reduce(handle, offset, elements, version, after, completion)
        )
    }

    /// Release the named allocation.
    ///
    /// # Errors
    /// Returns worker/transport or release-receipt errors.
    pub(super) fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        route!(self, release(handle))
    }

    /// Request orderly worker closure.
    ///
    /// # Errors
    /// Returns worker/transport or closure-receipt errors.
    pub(super) fn close(&mut self) -> Result<(), String> {
        route!(self, close())
    }

    /// Fetch one worker statistics receipt.
    ///
    /// # Errors
    /// Returns worker/transport or receipt-shape errors.
    pub(super) fn inspect(&mut self) -> Result<wire::WorkerStats, String> {
        route!(self, inspect())
    }
}

impl Endpoint {
    /// Accept a split-phase transfer; local effects finish now, remote completion may follow.
    ///
    /// # Errors
    /// Returns connection, worker, receipt-queue, or acceptance errors.
    pub(super) fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        route!(self, begin_transfer(transfer))
    }

    /// Observe pending transfer IDs; an empty list is a no-op, and local observation is FIFO.
    ///
    /// # Errors
    /// Returns worker/transport or missing/mismatched-ID errors.
    pub(super) fn finish_transfers(&mut self, ids: &[wire::CompletionId]) -> Result<(), String> {
        route!(self, finish_transfers(ids))
    }

    /// Abandon all unobserved transfer completions, aborting pending remote channels.
    pub(super) fn abandon_transfers(&mut self) {
        route!(self, abandon_transfers());
    }
}

impl Endpoint {
    /// Request retirement through a frontier after all participating effects are observed.
    ///
    /// # Errors
    /// Returns worker/transport, unobserved-local-receipt, or frontier-acknowledgement errors.
    pub(super) fn retire_completed(&mut self, through: wire::CompletionId) -> Result<(), String> {
        route!(self, retire_completed(through))
    }
}

impl Endpoint {
    /// Drop active socket traffic or close local worker state without remote acknowledgement.
    ///
    /// Subprocess ownership is separate; the runtime drops its process guards during abort.
    pub(super) fn abort(&mut self) {
        route!(self, abort());
    }
}
