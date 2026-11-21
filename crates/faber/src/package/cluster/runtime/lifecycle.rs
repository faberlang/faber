//! Quiescent dependency retirement and terminal job cleanup.
//!
//! Synchronous launches call the retirement barrier after all native launches, transfers,
//! and publications are acknowledged. Only after every endpoint retires the same frontier
//! may physical metadata replace old dependency IDs with the ready sentinel zero.
//!
//! Host-effect callers route errors through `finish_effect`; terminal failures preserve the
//! first error, abort endpoints without waiting for orderly acknowledgements, and drop owned
//! subprocess guards. Recoverable errors leave the job active unless it already failed.
//! Normal orderly closure is handled by the parent runtime, not this failure path.

use super::{ClusterRuntime, HostError, HostResult, failure, wire};

impl ClusterRuntime {
    /// Retire through the last allocated runtime ID when at least 1,024 IDs separate frontiers.
    ///
    /// The caller must have observed all effects and have no active transfers. Resource IDs share
    /// the counter, so the threshold measures ID growth rather than completed-launch count.
    ///
    /// # Errors
    /// Returns the first worker/transport/barrier error. Earlier workers may already have retired;
    /// the caller must treat such partial barrier failure as terminal, not resume with stale IDs.
    pub(super) fn retire_quiescent(&mut self) -> HostResult<()> {
        let through = self.next.saturating_sub(1);
        if through.saturating_sub(self.retired_through) < 1024 {
            return Ok(());
        }
        for endpoint in &mut self.endpoints {
            endpoint
                .retire_completed(wire::CompletionId(through))
                .map_err(failure)?;
        }
        // Every native launch, transfer and publication is acknowledged before
        // reaching this barrier. Zero now represents this proven ready state.
        for buffer in self.buffers.values_mut() {
            if let Some(distributed) = buffer.distributed_mut() {
                for physical in &mut distributed.physical {
                    physical.after = 0;
                    physical.halo_waits.clear();
                }
            }
        }
        self.retired_through = through;
        Ok(())
    }
}

impl ClusterRuntime {
    /// Latch and return the first terminal error, then abort all endpoints and owned processes.
    ///
    /// Repeated calls preserve the original error and may safely repeat empty-resource cleanup.
    pub(super) fn mark_failed(&mut self, error: HostError) -> HostError {
        let first = self.first_error.get_or_insert(error).clone();
        self.failed = true;
        self.abort_all();
        first
    }

    /// Apply terminal failure policy to a completed host effect without discarding successful
    /// values.
    ///
    /// A recoverable error is returned unchanged while active. Nonrecoverable errors, and errors
    /// after the failed flag is set, trigger first-error preservation and abort cleanup.
    pub(super) fn finish_effect<T>(&mut self, result: HostResult<T>) -> HostResult<T> {
        match result {
            Err(error) if self.failed || !error.is_recoverable() => Err(self.mark_failed(error)),
            other => other,
        }
    }
}

impl ClusterRuntime {
    /// Abort all endpoint traffic, clear endpoints, and drop owned worker-process guards.
    ///
    /// No remote receipt is awaited. This releases resources but does not itself latch an error
    /// or clear logical buffer/module records; failed release can forget those records later.
    pub(super) fn abort_all(&mut self) {
        for endpoint in &mut self.endpoints {
            endpoint.abort();
        }
        self.endpoints.clear();
        // WorkerProcess owns exactly the children it spawned. Its destructor
        // kills and reaps them; externally owned workers observe socket EOF.
        self.processes.clear();
    }
}
