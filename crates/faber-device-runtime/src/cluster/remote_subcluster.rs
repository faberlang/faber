//! Recursive sub-cluster RPC helpers on [`NodeClient`].
//!
//! Keeps hierarchical `AllocSlabWindow`, `SubmitSubSpan`, per-leaf budget enforcement,
//! and sub-cluster telemetry rollup separate from leaf-worker client plumbing.

use super::{
    COMPLETION_RETIRE_THRESHOLD, NodeClient, PIPELINE_ENVELOPE_FLUSH_THRESHOLD, PendingAllocAck,
    RemoteAllocation,
};
use radix_device_cluster as wire;
use radix_device_core::backend::DeviceClass;
use radix_device_core::device_handle::{DeviceHandle, DeviceHandleKind};
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::error::{HostError, HostResult};
use radix_device_core::partition::VirtualDevicePartitionId;
use radix_device_core::runtime::{
    Arg, ClusterStats, LaunchGeometry, LaunchId, ModuleId, RuntimeStats,
};
use wire::Message;

/// Conservative upper bound on the bytes held by any single leaf partition inside a sub-cluster
/// controller for an `AllocSlabWindow` covering `owned` / `extent` across `leaf_stride` leaves.
fn slab_max_leaf_bytes(
    owned: (u64, u64),
    extent: (u64, u64),
    spec: &wire::WireSlabSpec,
    leaf_stride: u64,
) -> u64 {
    let window_len = extent.1.saturating_sub(extent.0);
    let owned_len = owned.1.saturating_sub(owned.0);
    if window_len == 0 || owned_len == 0 {
        return 0;
    }
    let unit = spec.row_bytes.max(1).saturating_mul(spec.align_rows.max(1));
    let units = owned_len.div_ceil(unit);
    let max_leaf_units = units.div_ceil(leaf_stride.max(1));
    let max_leaf_owned = max_leaf_units.saturating_mul(unit);
    max_leaf_owned
        .saturating_add(spec.halo_bytes.saturating_mul(2))
        .min(window_len)
}

impl NodeClient {
    /// Configure per-leaf budget enforcement for a recursive sub-cluster controller client.
    pub(in crate::cluster) fn set_subcluster_leaf_budget(
        &mut self,
        leaf_stride: usize,
        per_leaf_budget_bytes: u64,
    ) {
        self.subcluster_leaf_budget = Some((leaf_stride.max(1) as u64, per_leaf_budget_bytes));
    }

    /// Allocate a contiguous slab window on a recursive sub-cluster controller.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster) fn alloc_slab_window_for_partition(
        &mut self,
        partition: u32,
        global_len_bytes: u64,
        spec: wire::WireSlabSpec,
        owned: (u64, u64),
        extent: (u64, u64),
        zeroed: bool,
        device_class: DeviceClass,
        device_id: PhysicalDeviceId,
    ) -> HostResult<DeviceHandle> {
        self.check_open()?;
        let len_bytes = extent
            .1
            .checked_sub(extent.0)
            .ok_or_else(|| HostError::invalid_args("slab window extent is inverted"))?;
        let leaf_bytes = if let Some((leaf_stride, per_leaf_budget)) = self.subcluster_leaf_budget {
            let lb = slab_max_leaf_bytes(owned, extent, &spec, leaf_stride);
            if self.subcluster_leaf_used.saturating_add(lb) > per_leaf_budget {
                return Err(HostError::device_out_of_memory(
                    self.subcluster_leaf_used.saturating_add(lb),
                    per_leaf_budget,
                ));
            }
            lb
        } else {
            len_bytes
        };
        if let Some(&budget) = self.partition_budgets.get(&partition) {
            let current_used = self
                .partition_stats
                .get(&partition)
                .map_or(0, |s| s.allocated_bytes);
            if current_used.saturating_add(len_bytes) > budget {
                return Err(HostError::device_out_of_memory(
                    current_used.saturating_add(len_bytes),
                    budget,
                ));
            }
        }
        let remote = if len_bytes == 0 {
            None
        } else {
            let handle = self.alloc_remote_handle()?;
            if self.pending_alloc_acks.len() >= PIPELINE_ENVELOPE_FLUSH_THRESHOLD {
                self.flush_pipelined()?;
                self.drain_pending_alloc_acks()?;
            }
            let req = self.enqueue_pipelined(Message::AllocSlabWindow {
                handle,
                global_len_bytes,
                spec,
                owned_lo: owned.0,
                owned_hi: owned.1,
                extent_lo: extent.0,
                extent_hi: extent.1,
                zeroed,
            })?;
            self.pending_alloc_acks.push_back(PendingAllocAck {
                request: req,
                partition,
                handle_id: handle.id,
                remote: handle,
                len_bytes,
            });
            Some(handle)
        };
        let handle_id = remote.map_or_else(
            || {
                self.next_handle_id = self.next_handle_id.saturating_add(1);
                self.next_handle_id
            },
            |h| h.id,
        );
        self.allocations.insert(
            (partition, handle_id),
            RemoteAllocation {
                remote,
                len_bytes,
                leaf_bytes,
            },
        );
        if self.subcluster_leaf_budget.is_some() {
            self.subcluster_leaf_used = self.subcluster_leaf_used.saturating_add(leaf_bytes);
        }
        let stats = self.partition_stats.entry(partition).or_default();
        stats.live_buffers = stats.live_buffers.saturating_add(1);
        stats.allocated_bytes = stats.allocated_bytes.saturating_add(len_bytes);
        stats.peak_allocated_bytes = stats.peak_allocated_bytes.max(stats.allocated_bytes);
        if len_bytes > 0 {
            stats.buffer_alloc_count = stats.buffer_alloc_count.saturating_add(1);
            self.inspect_dirty = true;
        }
        Ok(DeviceHandle {
            class: device_class,
            kind: DeviceHandleKind::Buffer { len_bytes },
            id: handle_id,
            device: device_id,
            partition: VirtualDevicePartitionId::new(u64::from(partition)),
        })
    }

    /// Queue one recursive sub-span launch on a sub-cluster controller without blocking.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster) fn submit_sub_span_for_partition(
        &mut self,
        partition: u32,
        module: ModuleId,
        entry: &str,
        args: &[Arg<'_>],
        geometry: LaunchGeometry,
        span: wire::WireLaunchSpan,
        unit_range: (u64, u64),
    ) -> HostResult<LaunchId> {
        self.check_open()?;
        let (artifact, entries) = self
            .module_by_id
            .get(&module)
            .ok_or_else(|| HostError::device_invalid_handle("unknown remote module id"))?;
        let artifact = *artifact;
        if !entries.iter().any(|candidate| candidate == entry) {
            return Err(HostError::invalid_args(format!(
                "entry `{entry}` is absent from compiled remote module"
            )));
        }
        let mut wire_args = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Arg::Buffer {
                    id,
                    offset_bytes,
                    span_bytes,
                } => {
                    let remote = self
                        .resolve_buffer(partition, *id, *offset_bytes, *span_bytes)?
                        .ok_or_else(|| {
                            HostError::invalid_args("cannot bind zero-byte remote buffer")
                        })?;
                    wire_args.push(wire::GpuArg::Buffer {
                        handle: remote,
                        offset_bytes: *offset_bytes,
                        span_bytes: *span_bytes,
                        write_version: None,
                    });
                }
                Arg::Bytes(data) => {
                    wire_args.push(wire::GpuArg::Bytes((*data).to_vec()));
                }
            }
        }
        if self.unretired_completions >= COMPLETION_RETIRE_THRESHOLD {
            self.retire_completions_now()?;
        }
        let completion = self.alloc_completion()?;
        self.next_launch_id = self
            .next_launch_id
            .checked_add(1)
            .ok_or_else(|| HostError::internal("cluster launch id space exhausted"))?;
        let launch_id = LaunchId::new(self.next_launch_id);
        let sub_launch = wire::SubSpanLaunch {
            artifact,
            entry: entry.to_owned(),
            logical_call: self.next_launch_id,
            grid: geometry.grid,
            block: geometry.block,
            args: wire_args,
            span,
            unit_start: unit_range.0,
            unit_end: unit_range.1,
            completion,
        };
        self.dirty_partitions.insert(partition);
        self.inspect_dirty = true;
        let _req = self.enqueue_pipelined(Message::SubmitSubSpan(sub_launch))?;
        // Push the sub-span frame onto the TCP socket immediately (non-blocking, no ACK wait)
        // so every child controller starts executing its inner tier in parallel right away.
        self.flush_pipelined()?;
        Ok(launch_id)
    }

    /// Validate per-leaf peak cardinality in an inspection snapshot against admitted topology.
    ///
    /// Empty vectors indicate missing measurements and are preserved without fabrication;
    /// non-empty vectors must match the admitted sub-cluster leaf count.
    pub(in crate::cluster) fn validate_subcluster_leaf_peaks(
        &self,
        stats: &wire::WorkerStats,
    ) -> HostResult<Vec<u64>> {
        validate_subcluster_leaf_peaks_for_topology(
            stats,
            self.config.worker.0,
            self.subcluster_leaf_budget,
        )
    }

    /// Snapshot aggregated runtime and inner-span telemetry reported by one sub-cluster controller.
    pub(in crate::cluster) fn stats_for_subcluster(
        &self,
        partition: u32,
        leaf_count: usize,
        worker_image_sha256: [u8; 32],
    ) -> RuntimeStats {
        let mut stats = self
            .partition_stats
            .get(&partition)
            .cloned()
            .unwrap_or_default();
        let inspect = &self.last_inspect;
        let expected_leaves = self
            .subcluster_leaf_budget
            .map_or(leaf_count, |(stride, _)| {
                usize::try_from(stride).unwrap_or(leaf_count)
            });
        let sub_leaves = usize::try_from(inspect.sub_global_partitions)
            .ok()
            .filter(|&n| n > 0)
            .unwrap_or(expected_leaves);
        let leaf_peaks = resolve_subcluster_leaf_peaks(
            &inspect.sub_leaf_peak_bytes,
            inspect.sub_global_partitions,
            expected_leaves,
        );
        stats.span = Some(radix_device_core::runtime::SpanStats {
            partitions: sub_leaves as u64,
            moved_bytes: inspect.sub_span_moved_bytes,
            transfers: inspect.sub_span_transfers,
            peer_bytes: inspect.sub_span_peer_bytes,
            cluster_peer_bytes: inspect.sub_span_cluster_peer_bytes,
            host_staged_bytes: inspect.sub_span_host_staged_bytes,
            capacity: Some(radix_device_core::runtime::SpanCapacity {
                sum_budget: 0,
                min_budget: 0,
                replicated_bytes: 0,
                slab_bytes: 0,
                peak_per_partition: leaf_peaks,
            }),
            ..radix_device_core::runtime::SpanStats::default()
        });
        stats.cluster = Some(ClusterStats {
            completed_logical_calls: 0,
            workers: vec![self.cluster_worker_stats()],
            worker_image_sha256,
            field_bytes: inspect.sub_span_moved_bytes,
            network_field_bytes: inspect
                .sub_span_cluster_peer_bytes
                .saturating_add(self.cross_node_sent_bytes),
            configured_workers: inspect.sub_configured_workers.max(1),
            global_partitions: sub_leaves as u64,
            global_threads: 0,
        });
        stats
    }
}

fn validate_subcluster_leaf_peaks_for_topology(
    stats: &wire::WorkerStats,
    worker_id: u64,
    subcluster_leaf_budget: Option<(u64, u64)>,
) -> HostResult<Vec<u64>> {
    stats.validate().map_err(|err| {
        HostError::internal(format!("worker {worker_id} malformed stats payload: {err}"))
    })?;
    if stats.sub_leaf_peak_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let Some((expected_leaves, _)) = subcluster_leaf_budget else {
        return Err(HostError::internal(format!(
            "worker {worker_id} reported sub-cluster leaf peaks without sub-cluster admission"
        )));
    };
    if stats.sub_global_partitions != expected_leaves
        || stats.sub_leaf_peak_bytes.len() as u64 != expected_leaves
    {
        return Err(HostError::internal(format!(
            "worker {worker_id} sub-cluster leaf peaks length {} (global {}) does not match admitted leaf count {expected_leaves}",
            stats.sub_leaf_peak_bytes.len(),
            stats.sub_global_partitions
        )));
    }
    Ok(stats.sub_leaf_peak_bytes.clone())
}

fn resolve_subcluster_leaf_peaks(
    observed_peaks: &[u64],
    sub_global_partitions: u64,
    expected_leaves: usize,
) -> Vec<u64> {
    if observed_peaks.len() == expected_leaves && sub_global_partitions == expected_leaves as u64 {
        observed_peaks.to_vec()
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subcluster_leaf_peak_validation_preserves_order_and_rejects_mismatches() {
        let valid = wire::WorkerStats {
            sub_global_partitions: 2,
            sub_max_partition_peak_bytes: 100,
            sub_leaf_peak_bytes: vec![100, 1],
            ..wire::WorkerStats::default()
        };
        assert_eq!(
            validate_subcluster_leaf_peaks_for_topology(&valid, 1, Some((2, 1024)))
                .expect("valid asymmetric peaks"),
            vec![100, 1]
        );
        assert_eq!(resolve_subcluster_leaf_peaks(&[100, 1], 2, 2), vec![100, 1]);

        // Missing measurements stay empty and never repeat sub_max_partition_peak_bytes.
        let missing = wire::WorkerStats {
            sub_global_partitions: 2,
            sub_max_partition_peak_bytes: 100,
            sub_leaf_peak_bytes: Vec::new(),
            ..wire::WorkerStats::default()
        };
        assert!(
            validate_subcluster_leaf_peaks_for_topology(&missing, 1, Some((2, 1024)))
                .expect("missing peaks allowed")
                .is_empty()
        );
        assert!(resolve_subcluster_leaf_peaks(&[], 2, 2).is_empty());

        // Self-consistent payload with wrong cardinality against admitted leaf count is rejected.
        let wrong_admitted = wire::WorkerStats {
            sub_global_partitions: 3,
            sub_max_partition_peak_bytes: 100,
            sub_leaf_peak_bytes: vec![100, 50, 1],
            ..wire::WorkerStats::default()
        };
        assert!(
            validate_subcluster_leaf_peaks_for_topology(&wrong_admitted, 1, Some((2, 1024)))
                .is_err()
        );
        assert!(resolve_subcluster_leaf_peaks(&[100, 50, 1], 3, 2).is_empty());

        // Non-empty leaf peaks from a flat leaf worker (no sub-cluster admission) are rejected.
        assert!(validate_subcluster_leaf_peaks_for_topology(&valid, 1, None).is_err());

        // Internally inconsistent payload is rejected even if admitted count matches global count.
        let malformed = wire::WorkerStats {
            sub_global_partitions: 2,
            sub_max_partition_peak_bytes: 100,
            sub_leaf_peak_bytes: vec![100],
            ..wire::WorkerStats::default()
        };
        assert!(
            validate_subcluster_leaf_peaks_for_topology(&malformed, 1, Some((2, 1024))).is_err()
        );

        // Single-leaf control passes with exact 1-element vector.
        let single_leaf = wire::WorkerStats {
            sub_global_partitions: 1,
            sub_max_partition_peak_bytes: 64,
            sub_leaf_peak_bytes: vec![64],
            ..wire::WorkerStats::default()
        };
        assert_eq!(
            validate_subcluster_leaf_peaks_for_topology(&single_leaf, 1, Some((1, 1024)))
                .expect("single leaf"),
            vec![64]
        );
    }
}
