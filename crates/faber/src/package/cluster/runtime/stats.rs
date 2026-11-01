//! Projection of actual worker receipts into product runtime metadata.

use super::{ClusterRuntime, HostResult, failure};
use radix_device_core::runtime::{
    ClusterLaunchStats, ClusterPartitionStats, ClusterStats, ClusterWorkerStats,
};

impl ClusterRuntime {
    pub(super) fn refresh(&mut self) -> HostResult<()> {
        let mut receipts = Vec::new();
        for endpoint in &mut self.endpoints {
            receipts.push(endpoint.inspect().map_err(failure)?);
        }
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
