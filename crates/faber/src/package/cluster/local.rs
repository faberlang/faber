//! In-process protocol adapter for private CPU stores.
//!
//! `LocalClient` sends the same artifact, allocation, launch, and transfer messages as the
//! network client to `worker::LocalWorker`; it does not bypass the worker's validation or
//! prepared-entry dispatcher. No socket, TLS handshake, or subprocess is created here.
//! Ownership and version choices remain in `runtime`.
//!
//! The dispatcher executes requests synchronously. Separate bounded FIFO receipt queues
//! retain launch and transfer completions so callers can still split submission from
//! observation. Methods check expected response shapes and return strings; a worker request
//! failure closes its local state. Queue errors are not transactional: already-observed
//! receipts and completed native effects are not restored.

use super::{config::ClusterWorkerConfig, worker::LocalWorker};
use radix_device_cluster as wire;
use std::collections::VecDeque;
use wire::{CompletionId, Message};

/// One local worker store with bounded, ordered launch and transfer receipt queues.
///
/// Completion IDs are supplied by the runtime; empty queues mean there are no unobserved
/// receipts in that category, not that the worker has never executed work.
pub(crate) struct LocalClient {
    worker: LocalWorker,
    // Completed native launches awaiting coordinator observation, in submission order.
    completions: VecDeque<CompletionId>,
    // Independent FIFO so transfer observation cannot consume a launch receipt.
    transfers: VecDeque<CompletionId>,
}

impl LocalClient {
    /// Validate a declaration and create private worker state, without admission over TLS.
    ///
    /// # Errors
    /// Returns configuration validation or worker-state initialization errors, including
    /// refused native CPU partition/resource setup. Credential files are not loaded.
    pub fn new(config: ClusterWorkerConfig) -> Result<Self, String> {
        Ok(Self {
            worker: LocalWorker::new(config)?,
            completions: VecDeque::new(),
            transfers: VecDeque::new(),
        })
    }

    /// Close local worker state and discard queued receipts without waiting for acknowledgement.
    pub fn abort(&mut self) {
        self.worker.abort();
        self.completions.clear();
        self.transfers.clear();
    }

    /// Upload bounded artifact chunks through the local dispatcher and require preparation.
    ///
    /// # Errors
    /// Returns worker errors, unexpected response shapes, or absence of a matching prepared ID.
    /// Empty bytes do not produce a prepared receipt in this implementation.
    pub fn prepare(&mut self, id: wire::ArtifactId, bytes: &[u8]) -> Result<(), String> {
        let response = self.worker.request(Message::Prepare(wire::ArtifactSpec {
            id,
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::CpuImage,
            bytes: bytes.len() as u64,
            digest: wire::Digest::of(bytes),
            entries: Vec::new(),
        }))?;
        if !matches!(response.as_slice(), [Message::Accepted { .. }]) {
            return Err("local prepare was not accepted".to_owned());
        }
        let mut prepared = false;
        for (index, chunk) in bytes.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            let response = self.worker.request(Message::ArtifactChunk {
                artifact: id,
                offset: (index * wire::MAX_CHUNK_BYTES) as u64,
                data: chunk.to_vec(),
            })?;
            match response.as_slice() {
                [] => {}
                [Message::Prepared { artifact }] if *artifact == id => prepared = true,
                _ => return Err("local artifact has an unexpected preparation receipt".to_owned()),
            }
        }
        if !prepared {
            return Err("local artifact was not prepared".to_owned());
        }
        Ok(())
    }

    /// Allocate a private buffer in the global partition at 16-byte alignment under `handle`.
    ///
    /// # Errors
    /// Returns worker allocation/validation errors or a mismatched allocation acknowledgement.
    pub fn allocate(
        &mut self,
        partition: u32,
        handle: wire::RemoteHandle,
        bytes: u64,
    ) -> Result<(), String> {
        let response = self.worker.request(Message::Allocate {
            partition,
            handle,
            bytes,
            alignment: 16,
        })?;
        match response.as_slice() {
            [Message::Allocated { handle: returned }] if *returned == handle => Ok(()),
            _ => Err("local allocation was not acknowledged".to_owned()),
        }
    }

    /// Publish bytes in bounded chunks at a byte offset and version; an empty slice does nothing.
    ///
    /// # Errors
    /// Returns offset overflow, worker failures, or a non-completion response. Earlier chunks
    /// remain published if a later chunk fails.
    pub fn write(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        version: u64,
        data: &[u8],
    ) -> Result<(), String> {
        for (index, chunk) in data.chunks(wire::MAX_CHUNK_BYTES).enumerate() {
            let at = offset
                .checked_add((index * wire::MAX_CHUNK_BYTES) as u64)
                .ok_or("local write offset overflow")?;
            let response = self.worker.request(Message::Write {
                handle,
                offset: at,
                version: wire::Version(version),
                data: chunk.to_vec(),
                last: true,
                ack: true,
            })?;
            if !matches!(response.as_slice(), [Message::Completed { .. }]) {
                return Err("local write was not acknowledged".to_owned());
            }
        }
        Ok(())
    }

    /// Read a byte range at the requested version after a producer completion (`0` means ready).
    ///
    /// Success requires contiguous chunks, matching handle/version, exact length, and a final
    /// chunk marker. No final chunk is returned for an empty range by the current dispatcher.
    ///
    /// # Errors
    /// Returns worker failures, malformed receipts, excess bytes, or incomplete reads.
    pub fn read(
        &mut self,
        handle: wire::RemoteHandle,
        offset: u64,
        bytes: u64,
        version: u64,
        after: u64,
    ) -> Result<Vec<u8>, String> {
        let response = self.worker.request(Message::Read {
            handle,
            offset,
            bytes,
            version: wire::Version(version),
            after: CompletionId(after),
        })?;
        let mut result = Vec::new();
        let mut finished = false;
        for message in response {
            match message {
                Message::ReadChunk {
                    handle: returned,
                    offset: at,
                    version: actual,
                    data,
                    last,
                } if !finished
                    && returned == handle
                    && offset.checked_add(result.len() as u64) == Some(at)
                    && actual.0 == version =>
                {
                    let received = (result.len() as u64)
                        .checked_add(data.len() as u64)
                        .ok_or("local read length overflow")?;
                    if received > bytes {
                        return Err("local read exceeded its requested extent".to_owned());
                    }
                    result.extend(data);
                    finished = last;
                }
                _ => return Err("local read has an unexpected receipt".to_owned()),
            }
        }
        if !finished || result.len() as u64 != bytes {
            return Err("local read was incomplete".to_owned());
        }
        Ok(result)
    }

    /// Execute an ordered batch locally, queueing its completions for later observation.
    ///
    /// Unlike the network adapter, native execution finishes before this method returns.
    ///
    /// # Errors
    /// Returns a full receipt queue, worker failure, or unexpected acceptance/completion response.
    pub fn submit(&mut self, launches: Vec<wire::Launch>) -> Result<(), String> {
        // Native execution is synchronous, but receipt memory must stay bounded until the
        // coordinator observes it; reserve room for every possible completion before effects.
        if self.completions.len().saturating_add(launches.len())
            > wire::Limits::default().max_inflight_commands as usize
        {
            return Err("local completion queue is full".to_owned());
        }
        let response = self.worker.request(Message::SubmitBatch { launches })?;
        let mut responses = response.into_iter();
        if !matches!(responses.next(), Some(Message::Accepted { .. })) {
            return Err("local batch was not accepted".to_owned());
        }
        for message in responses {
            match message {
                Message::Completed { completion } => self.completions.push_back(completion),
                _ => return Err("local launch has an unexpected receipt".to_owned()),
            }
        }
        Ok(())
    }

    /// Consume the requested launch completion IDs from the FIFO; an empty list does nothing.
    ///
    /// # Errors
    /// Returns an error on the first missing or out-of-order receipt. A mismatched receipt has
    /// already been removed, so the error cannot be retried as if nothing happened.
    pub fn complete(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if self.completions.pop_front() != Some(*id) {
                return Err("local completion was absent or out of order".to_owned());
            }
        }
        Ok(())
    }

    /// Copy between stores belonging to this local worker and observe completion immediately.
    ///
    /// Cross-worker copies for in-process topologies are staged by `runtime::buffers` instead.
    ///
    /// # Errors
    /// Returns worker transfer/dependency errors or a mismatched completion receipt.
    pub fn transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        let completion = transfer.completion;
        let response = self.worker.request(Message::Transfer(transfer))?;
        match response.as_slice() {
            [Message::Completed { completion: actual }] if *actual == completion => Ok(()),
            _ => Err("local transfer was incomplete".to_owned()),
        }
    }

    /// Execute a local transfer and retain its receipt in the bounded transfer FIFO.
    ///
    /// This preserves the split-phase API, not asynchronous local execution.
    ///
    /// # Errors
    /// Returns a full queue, worker failure, or an unexpected acceptance/completion pair.
    pub fn begin_transfer(&mut self, transfer: wire::PeerRange) -> Result<(), String> {
        if self.transfers.len() >= wire::Limits::default().max_inflight_commands as usize {
            return Err("local transfer receipt queue full".to_owned());
        }
        let completion = transfer.completion;
        let messages = self.worker.request(Message::BeginTransfer(transfer))?;
        if !matches!(messages.as_slice(),[Message::Accepted{..},Message::Completed{completion:actual}] if *actual==completion)
        {
            return Err("local transfer snapshot was not accepted".to_owned());
        }
        self.transfers.push_back(completion);
        Ok(())
    }

    /// Consume transfer completions in FIFO order; an empty list is a no-op.
    ///
    /// # Errors
    /// Returns an error for missing or out-of-order receipts; earlier and mismatched pops persist.
    pub fn finish_transfers(&mut self, ids: &[CompletionId]) -> Result<(), String> {
        for id in ids {
            if self.transfers.pop_front() != Some(*id) {
                return Err("local transfer completion was absent or out of order".to_owned());
            }
        }
        Ok(())
    }

    /// Discard unobserved local transfer receipts when their halo group is abandoned.
    pub fn abandon_transfers(&mut self) {
        self.transfers.clear();
    }

    /// Sum `elements` little-endian i32 cells at a byte offset into an i64 worker partial.
    ///
    /// The worker checks the version and producer dependency (`after == 0` means ready). The
    /// caller supplies a fresh completion ID.
    ///
    /// # Errors
    /// Returns worker range/version/arithmetic failures or a mismatched reduction receipt.
    pub fn reduce(
        &mut self,
        handle: wire::RemoteHandle,
        offset_bytes: u64,
        elements: u32,
        version: u64,
        after: u64,
        completion: u64,
    ) -> Result<i64, String> {
        let response = self.worker.request(Message::ReduceI32 {
            handle,
            offset_bytes,
            elements,
            version: wire::Version(version),
            after: CompletionId(after),
            completion: CompletionId(completion),
        })?;
        match response.as_slice() {
            [
                Message::ReducedI64 {
                    completion: actual,
                    value,
                },
            ] if actual.0 == completion => Ok(*value),
            _ => Err("local reduction was incomplete".to_owned()),
        }
    }

    /// Release one private allocation and verify the returned handle.
    ///
    /// # Errors
    /// Returns worker release failures or a mismatched release receipt.
    pub fn release(&mut self, handle: wire::RemoteHandle) -> Result<(), String> {
        let response = self.worker.request(Message::Release { handle })?;
        match response.as_slice() {
            [Message::Released { handle: actual }] if *actual == handle => Ok(()),
            _ => Err("local release was incomplete".to_owned()),
        }
    }

    /// Retire dependency IDs through `through` only after both receipt queues have drained.
    ///
    /// # Errors
    /// Returns an error for unobserved receipts, worker barrier refusal, or a mismatched frontier.
    pub fn retire_completed(&mut self, through: CompletionId) -> Result<(), String> {
        if !self.completions.is_empty() || !self.transfers.is_empty() {
            return Err(
                "local retirement requires observed launch and transfer completions".to_owned(),
            );
        }
        let response = self.worker.request(Message::RetireCompleted { through })?;
        if matches!(response.as_slice(),[Message::Retired{through:actual}] if *actual==through) {
            Ok(())
        } else {
            Err("local completion retirement was not acknowledged".to_owned())
        }
    }

    /// Return the first local worker statistics receipt without aggregating it.
    ///
    /// # Errors
    /// Returns worker failures or a response that is not exactly one statistics receipt.
    pub fn inspect(&mut self) -> Result<wire::WorkerStats, String> {
        let response = self.worker.request(Message::Inspect)?;
        match response.as_slice() {
            [Message::Stats(stats)] => Ok(stats.clone()),
            _ => Err("local inspection was incomplete".to_owned()),
        }
    }

    /// Close local worker state and clear both receipt queues after the request succeeds.
    ///
    /// # Errors
    /// Returns worker failures or a non-closure receipt. A shape error still leaves queues cleared.
    pub fn close(&mut self) -> Result<(), String> {
        let response = self.worker.request(Message::Close)?;
        self.completions.clear();
        self.transfers.clear();
        if matches!(response.as_slice(), [Message::Closed]) {
            Ok(())
        } else {
            Err("local close was incomplete".to_owned())
        }
    }
}

#[cfg(test)]
#[path = "local_test.rs"]
mod tests;
