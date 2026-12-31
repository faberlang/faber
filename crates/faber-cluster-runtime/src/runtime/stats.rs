//! Refresh measured worker receipts and project them into product runtime statistics.
//!
//! `refresh` inspects endpoints in configuration order, combines native counters, and builds
//! per-worker, per-partition, and bounded launch-log metadata. Configured resources stay
//! distinct from worker-reported thread counts. Aggregate field-movement counters come from
//! coordinator span bookkeeping; per-worker traffic is retained from receipts. This is
//! observation, not hardware discovery or scheduling.
//!
//! Inspection can perform socket I/O or local worker dispatch and returns host errors on
//! failure. A failed inspection leaves the previous receipt set in place. `DeviceRuntime`
//! callers apply lifecycle failure policy; its `stats` accessor only clones cached data.

use super::{ClusterRuntime, HostResult, failure};
use radix_device_core::runtime::{
    ClusterLaunchStats, ClusterPartitionStats, ClusterStats, ClusterWorkerStats,
};

impl ClusterRuntime {
    /// Inspect every worker and refresh aggregate counters plus the complete cached receipt set.
    ///
    /// Current allocation bytes and native command/wait/allocation counters are summed. Peak
    /// allocation bytes are the maximum observed sum of worker peaks, not a simultaneous global
    /// high-water measurement. Logical-call counts and latest module-image digest come from the
    /// coordinator. Launch logs remain bounded worker receipts, with unlogged counts retained.
    ///
    /// # Errors
    /// Returns worker/transport/receipt errors or configuration/count conversion failures. No new
    /// receipt vector is installed unless collection and projection both succeed; this method does
    /// not itself mark the runtime failed.
    pub(super) fn refresh(&mut self) -> HostResult<()> {
        let mut receipts = Vec::new();
        for endpoint in &mut self.endpoints {
            receipts.push(endpoint.inspect().map_err(failure)?);
        }
        // Gather all receipts first so a failed endpoint inspection cannot produce an
        // aggregate that mixes newly sampled workers with cached workers from a prior sync.
        self.stats.command_submit_count = receipts
            .iter()
            .map(|receipt| receipt.command_submit_count)
            .sum();
        self.stats.blocking_wait_count = receipts
            .iter()
            .map(|receipt| receipt.blocking_wait_count)
            .sum();
        self.stats.blocking_wait_ns = receipts
            .iter()
            .map(|receipt| receipt.blocking_wait_ns)
            .sum();
        self.stats.allocated_bytes = receipts.iter().map(|receipt| receipt.resource_bytes).sum();
        self.stats.peak_allocated_bytes = self.stats.peak_allocated_bytes.max(
            receipts
                .iter()
                .map(|receipt| receipt.peak_resource_bytes)
                .sum(),
        );
        self.stats.buffer_alloc_count = receipts
            .iter()
            .map(|receipt| receipt.allocation_calls)
            .sum();
        let (partitions, threads) = self.config.shape().map_err(failure)?;
        let workers = receipts
            .iter()
            .map(|receipt| ClusterWorkerStats {
                worker_id: receipt.worker.0,
                completed_reductions: receipt.completed_reductions,
                command_submit_count: receipt.command_submit_count,
                blocking_wait_count: receipt.blocking_wait_count,
                blocking_wait_ns: receipt.blocking_wait_ns,
                incarnation: receipt.incarnation.0,
                process_id: receipt.process_id,
                threads: receipt.runtime_threads,
                configured_threads: receipt.configured_threads,
                entries: receipt
                    .entries
                    .iter()
                    .map(|entry| radix_device_core::runtime::ClusterEntryStats {
                        partition: entry.partition,
                        entry: entry.entry.clone(),
                        completed_launches: entry.completed_launches,
                        completed_lanes: entry.completed_lanes,
                    })
                    .collect(),
                partitions: receipt
                    .partitions
                    .iter()
                    .map(|partition| ClusterPartitionStats {
                        id: partition.partition,
                        threads: partition.runtime_threads,
                        configured_threads: partition.configured_threads,
                        worker_priorities: partition.worker_priorities.clone(),
                        allocated_bytes: partition.allocated_bytes,
                        peak_allocated_bytes: partition.peak_allocated_bytes,
                        allocation_calls: partition.allocation_calls,
                        release_calls: partition.release_calls,
                        completed_launches: partition.completed_launches,
                        gpu_busy_ns: partition.gpu_busy_ns,
                    })
                    .collect(),
                launches: receipt
                    .launches
                    .iter()
                    .map(|launch| ClusterLaunchStats {
                        partition: launch.partition,
                        entry: launch.entry.clone(),
                        logical_call: launch.logical_call,
                        start: launch.range.start,
                        len: launch.range.len,
                        completion: launch.completion.0,
                    })
                    .collect(),
                completed_launches: receipt.completed_launches,
                unlogged_launches: receipt.unlogged_launches,
                allocated_bytes: receipt.resource_bytes,
                peak_allocated_bytes: receipt.peak_resource_bytes,
                allocation_calls: receipt.allocation_calls,
                module_uploads: 0,
                artifact_bytes: receipt.artifact_bytes,
                read_bytes: receipt.read_bytes,
                write_bytes: receipt.write_bytes,
                peer_sent_bytes: receipt.peer_sent_bytes,
                peer_received_bytes: receipt.peer_received_bytes,
                local_transfer_bytes: receipt.local_transfer_bytes,
                reduction_bytes: receipt.reduction_bytes,
            })
            .collect();
        let span = self.stats.span.as_ref();
        self.stats.cluster = Some(ClusterStats {
            workers,
            completed_logical_calls: self.completed_logical_calls,
            worker_image_sha256: self.image_digest,
            field_bytes: span.map_or(0, |span| span.moved_bytes),
            network_field_bytes: span.map_or(0, |span| span.peer_bytes),
            configured_workers: u64::try_from(self.config.workers.len()).map_err(failure)?,
            global_partitions: u64::from(partitions),
            global_threads: u64::from(threads),
        });
        self.receipts = receipts;
        Ok(())
    }
}
