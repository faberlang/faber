//! Retire execution dependencies only after every participating store is idle.

use super::{ClusterRuntime, HostError, HostResult, failure, wire};

impl ClusterRuntime {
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
            if let Some(distributed) = &mut buffer.distributed {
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
    pub(super) fn mark_failed(&mut self, error: HostError) -> HostError {
        let first = self.first_error.get_or_insert(error).clone();
        self.failed = true;
        self.abort_all();
        first
    }

    pub(super) fn finish_effect<T>(&mut self, result: HostResult<T>) -> HostResult<T> {
        match result {
            Err(error) if self.failed || !error.is_recoverable() => Err(self.mark_failed(error)),
            other => other,
        }
    }
}

impl ClusterRuntime {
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
