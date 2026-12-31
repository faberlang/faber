//! Device/cluster/span receipt projections into `faber_cli_core::run_stats` JSON schemas.

pub use faber_cli_core::run_stats::*;

/// The block of a receipt, or `None` when it had no KIR launch and no
/// not-yet-lowered row kernel.
pub fn device_kir_metadata_from_receipt(
    receipt: &crate::device_cli::mir_session::DeviceRunReceipt,
) -> Option<DeviceKirMetadata> {
    if receipt.kir_launches.is_empty()
        && receipt.kir_not_yet.is_empty()
        && receipt.old_path.is_empty()
    {
        return None;
    }
    Some(DeviceKirMetadata {
        launches: receipt
            .kir_launches
            .iter()
            .map(|launch| DeviceKirLaunchMetadata {
                entry: launch.entry.clone(),
                class: launch.class.clone(),
                target: launch.target.clone(),
                calls: launch.calls,
            })
            .collect(),
        not_yet: receipt
            .kir_not_yet
            .iter()
            .map(|row| DeviceKirNotYetMetadata {
                entry: row.entry.clone(),
                form: row.form.clone(),
                class: Some(row.class.as_str().to_owned()),
            })
            .collect(),
        stage_launches: receipt.kir_stage_launches,
        old_path: receipt
            .old_path
            .iter()
            .map(|row| DeviceOldPathMetadata {
                entry: row.entry.clone(),
                target: row.target.clone(),
                calls: row.calls,
                launches: row.launches,
                reason: row.reason.clone(),
                class: row.class.map(|c| c.as_str().to_owned()),
            })
            .collect(),
    })
}

/// Project the optional KIR session-preparation receipt into the run-stats schema.
pub fn device_kir_prepare_metadata_from_receipt(
    receipt: &crate::device_cli::mir_session::DeviceRunReceipt,
) -> Option<DeviceKirPrepareMetadata> {
    let prep = receipt.kir_prepare.as_ref()?;
    Some(DeviceKirPrepareMetadata {
        total_ns: prep.total_ns,
        classification_lowering_ns: prep.classification_lowering_ns,
        input_serialize_ns: prep.input_serialize_ns,
        discovery_capability_ns: prep.discovery_capability_ns,
        child_invoke_ns: prep.child_invoke_ns,
        response_parse_validate_ns: prep.response_parse_validate_ns,
        sink_finalize_ns: prep.sink_finalize_ns,
        residual_ns: prep.residual_ns,
        image_kernel_count: prep.image_kernel_count,
        prepared_class_programs: prep.prepared_class_programs,
        emit_batch_sizes: prep.emit_batch_sizes.clone(),
        capability_processes: prep.capability_processes,
        emit_processes: prep.emit_processes,
        distinct_launched_entries: prep.distinct_launched_entries,
    })
}

/// Own a runtime cluster snapshot without querying workers or changing row order.
///
/// Fixed-size identity and digest bytes become lowercase hex; strings and nested vectors are
/// copied without validation, sorting, or reconciliation with configured counts. No digest is
/// calculated here. An empty worker list is preserved rather than synthesized from topology.
pub fn device_cluster_metadata_from_stats(
    stats: &faber_device_runtime::radix_device_core::runtime::ClusterStats,
) -> DeviceClusterMetadata {
    DeviceClusterMetadata {
        workers: stats
            .workers
            .iter()
            .map(|worker| DeviceClusterWorkerMetadata {
                worker_id: worker.worker_id,
                incarnation: handroll::hex(&worker.incarnation),
                process_id: worker.process_id,
                threads: worker.threads,
                configured_threads: worker.configured_threads,
                partitions: worker
                    .partitions
                    .iter()
                    .map(|partition| DeviceClusterPartitionMetadata {
                        id: partition.id,
                        threads: partition.threads,
                        worker_priorities: partition.worker_priorities.clone(),
                        configured_threads: partition.configured_threads,
                        allocated_bytes: partition.allocated_bytes,
                        peak_allocated_bytes: partition.peak_allocated_bytes,
                        allocation_calls: partition.allocation_calls,
                        release_calls: partition.release_calls,
                        completed_launches: partition.completed_launches,
                        gpu_busy_ns: partition.gpu_busy_ns,
                    })
                    .collect(),
                entries: worker
                    .entries
                    .iter()
                    .map(|entry| DeviceClusterEntryMetadata {
                        partition: entry.partition,
                        entry: entry.entry.clone(),
                        completed_launches: entry.completed_launches,
                        completed_lanes: entry.completed_lanes,
                    })
                    .collect(),
                launches: worker
                    .launches
                    .iter()
                    .map(|launch| DeviceClusterLaunchMetadata {
                        partition: launch.partition,
                        entry: launch.entry.clone(),
                        logical_call: launch.logical_call,
                        start: launch.start,
                        len: launch.len,
                        completion: launch.completion,
                    })
                    .collect(),
                completed_launches: worker.completed_launches,
                unlogged_launches: worker.unlogged_launches,
                completed_reductions: worker.completed_reductions,
                command_submit_count: worker.command_submit_count,
                blocking_wait_count: worker.blocking_wait_count,
                blocking_wait_ns: worker.blocking_wait_ns,
                allocated_bytes: worker.allocated_bytes,
                peak_allocated_bytes: worker.peak_allocated_bytes,
                allocation_calls: worker.allocation_calls,
                module_uploads: worker.module_uploads,
                artifact_bytes: worker.artifact_bytes,
                read_bytes: worker.read_bytes,
                write_bytes: worker.write_bytes,
                peer_sent_bytes: worker.peer_sent_bytes,
                peer_received_bytes: worker.peer_received_bytes,
                local_transfer_bytes: worker.local_transfer_bytes,
                reduction_bytes: worker.reduction_bytes,
            })
            .collect(),
        worker_image_sha256: handroll::hex(&stats.worker_image_sha256),
        field_bytes: stats.field_bytes,
        network_field_bytes: stats.network_field_bytes,
        configured_workers: stats.configured_workers,
        global_partitions: stats.global_partitions,
        global_threads: stats.global_threads,
        completed_logical_calls: stats.completed_logical_calls,
    }
}

/// Copy a completed or failed session receipt into the wire schema, preserving runtime order.
///
/// No device calls or further timing occur. Range objects become half-open endpoint arrays;
/// dispatcher classifications are joined only to matching per-entry synchronization rows.
/// `host_blocked_ns` is always present, even when the receipt's value is zero.
pub fn device_metadata_from_receipt(
    receipt: &crate::device_cli::mir_session::DeviceRunReceipt,
) -> DeviceMetadata {
    let runtime = &receipt.runtime;
    DeviceMetadata {
        admit_ns: receipt.admit_ns,
        prepare_ns: receipt.prepare_ns,
        host_compile_ns: Some(receipt.host_compile_ns),
        image_build_ns: receipt.image_build_ns,
        module_compile_ns: receipt.module_compile_ns,
        execution_ns: receipt.execution_ns,
        gpu_busy_ns: runtime.gpu_busy_ns,
        gpu_timing: receipt.gpu_timing.clone().as_str().to_owned(),
        timed_launches: runtime.timed_launch_count,
        untimed_launches: runtime.untimed_launch_count,
        gpu_timer_available: runtime.gpu_timer_available,
        gpu_sample_launch_capacity: runtime.gpu_sample_launch_capacity,
        host_encode_ns: receipt.host_encode_ns,
        launch_plan_ns: Some(receipt.launch_plan_ns),
        launch_submit_ns: Some(receipt.launch_submit_ns),
        host_blocked_ns: Some(receipt.host_blocked_ns),
        transfer_write_api_ns: receipt.transfer_write_api_ns,
        transfer_read_api_ns: receipt.transfer_read_api_ns,
        host_fresh_output_bytes: receipt.host_fresh_output_bytes,
        uploads: receipt.uploads,
        downloads: receipt.downloads,
        uploaded_bytes: receipt.uploaded_bytes,
        device_cleared_bytes: receipt.device_cleared_bytes,
        downloaded_bytes: receipt.downloaded_bytes,
        cluster: runtime
            .cluster
            .as_ref()
            .map(device_cluster_metadata_from_stats),
        kir: device_kir_metadata_from_receipt(receipt),
        kir_prepare: device_kir_prepare_metadata_from_receipt(receipt),
        stream: DeviceStreamMetadata {
            chunk_bytes: receipt.stream.chunk_bytes,
            inter_chunk_idle_ns: receipt.stream.inter_chunk_idle_ns,
            launches: receipt.stream.launches,
            chunks: receipt.stream.chunks,
            h2d_bytes: receipt.stream.h2d_bytes,
            d2h_bytes: receipt.stream.d2h_bytes,
            fallbacks: receipt
                .stream
                .fallbacks
                .iter()
                .map(|fallback| DeviceStreamFallbackMetadata {
                    entry: fallback.entry.clone(),
                    reason: fallback.reason.clone(),
                    calls: fallback.calls,
                })
                .collect(),
        },
        runtime: DeviceRuntimeMetadata {
            cpu_launch_count: runtime.cpu_launch_count,
            gpu_launch_count: runtime.gpu_launch_count,
            launch_count: runtime.launch_count,
            command_submit_count: runtime.command_submit_count,
            blocking_wait_count: runtime.blocking_wait_count,
            blocking_wait_ns: runtime.blocking_wait_ns,
            live_modules: runtime.live_modules,
            live_buffers: runtime.live_buffers,
            allocated_bytes: runtime.allocated_bytes,
            peak_allocated_bytes: runtime.peak_allocated_bytes,
            buffer_alloc_count: runtime.buffer_alloc_count,
            buffer_release_count: runtime.buffer_release_count,
            buffer_pool_hits: runtime.buffer_pool_hits,
            buffer_pool_buffers: runtime.buffer_pool_buffers,
            buffer_pool_bytes: runtime.buffer_pool_bytes,
            host_to_device_bytes: runtime.host_to_device_bytes,
            device_to_host_bytes: runtime.device_to_host_bytes,
            span: runtime.span.as_ref().map(|span| {
                let avoidable: Vec<crate::package::mir::SpanAvoidable> = receipt
                    .span_avoidable
                    .iter()
                    .map(|row| crate::package::mir::SpanAvoidable {
                        entry: row.entry.clone(),
                        kind: row.kind,
                        avoidable: row.avoidable,
                        detail: row.detail.clone(),
                    })
                    .collect();
                device_span_metadata_from_stats(span)
                    .with_avoidable(&avoidable)
                    .with_entry_sources(&receipt.image_entry_sources)
            }),
            cpu_partitions: runtime.cpu_partitions.as_ref().map(|coverage| {
                DeviceCpuPartitionMetadata {
                    partitions: coverage.partitions,
                    workers: coverage.workers,
                    worker_priorities: coverage.worker_priorities.clone(),
                    memory_model: coverage.memory_model.as_str().to_owned(),
                    launch_log_bound: coverage.launch_log_bound,
                    logged_launches: coverage.logged_launches,
                    unlogged_launches: coverage.unlogged_launches,
                    entries: coverage
                        .entries
                        .iter()
                        .map(|entry| DeviceCpuEntryCoverage {
                            entry: entry.entry.clone(),
                            launches: entry.launches,
                            logged_launches: entry.logged_launches,
                            scheduled_workgroups: entry.scheduled_workgroups,
                            completed_workgroups: entry.completed_workgroups,
                            complete_launches: entry.complete_launches,
                            faulted_launches: entry.faulted_launches,
                            evaluation_ns: entry.evaluation_ns,
                        })
                        .collect(),
                    launches: coverage
                        .launches
                        .iter()
                        .map(|launch| DeviceCpuLaunchCoverage {
                            launch: launch.launch,
                            entry: launch.entry.clone(),
                            workgroups: launch.workgroups,
                            partitions: launch
                                .partitions
                                .iter()
                                .map(|row| DeviceCpuLaunchPartitionCoverage {
                                    partition: row.partition,
                                    scheduled: [row.scheduled.start, row.scheduled.end],
                                    completed: [row.completed.start, row.completed.end],
                                })
                                .collect(),
                            complete: launch.complete,
                            faulted: launch.faulted,
                        })
                        .collect(),
                    work: Some(DeviceCpuWorkMetadata {
                        logical_calls: coverage.work.logical_calls,
                        stage_launches: coverage.work.stage_launches,
                        planned_chunks: coverage.work.planned_chunks,
                        started_chunks: coverage.work.started_chunks,
                        completed_chunks: coverage.work.completed_chunks,
                        observed_chunks: coverage.work.observed_chunks,
                        unobserved_chunks: coverage.work.unobserved_chunks,
                        evaluator_invocations: coverage.work.evaluator_invocations,
                        native_evaluations: coverage.work.native_evaluations,
                        idle_chunks: coverage.work.idle_chunks,
                        submissions: coverage.work.submissions,
                        queue_residence_ns: coverage.work.queue_residence_ns,
                        pool_wall_ns: coverage.work.pool_wall_ns,
                        runtime_binding_decode_ns: coverage.work.runtime_binding_decode_ns,
                        binding_decode_ns: coverage.work.binding_decode_ns,
                        workspace_setup_ns: coverage.work.workspace_setup_ns,
                        evaluation_ns: coverage.work.evaluation_ns,
                        write_encode_ns: coverage.work.write_encode_ns,
                        validation_writeback_ns: coverage.work.validation_writeback_ns,
                    }),
                }
            }),
            gpu_steps: runtime
                .gpu_steps
                .iter()
                .map(|step| DeviceGpuStepMetadata {
                    launches: step.launches,
                    timed_launches: step.timed_launches,
                    gpu_busy_ns: step.gpu_busy_ns,
                    wall_ns: step.wall_ns,
                    idle_ns: step.idle_ns,
                })
                .collect(),
        },
        entries: runtime
            .entry_gpu
            .iter()
            .map(|entry| DeviceEntryMetadata {
                entry: entry.entry.clone(),
                launches: entry.launches,
                gpu_us: entry.gpu_us,
            })
            .collect(),
    }
}

/// Copy spanning-runtime counters and placement without querying devices or sorting rows.
///
/// Peer detail is absent when no copies occurred, including when other span traffic exists.
/// Avoidable classifications start empty and can be attached with `with_avoidable`.
pub fn device_span_metadata_from_stats(
    span: &faber_device_runtime::radix_device_core::runtime::SpanStats,
) -> DeviceSpanMetadata {
    DeviceSpanMetadata {
        partitions: span.partitions,
        moved_bytes: span.moved_bytes,
        transfers: span.transfers,
        replica_write_bytes: span.replica_write_bytes,
        split_launches: span.split_launches,
        replicated_launches: span.replicated_launches,
        first_launches: span.first_launches,
        peer_bytes: span.peer_bytes,
        network_bytes: span.cluster_peer_bytes,
        host_staged_bytes: span.host_staged_bytes,
        links: span
            .links
            .iter()
            .map(|link| DeviceSpanLinkMetadata {
                from: link.from,
                to: link.to,
                class: link.class.as_str().to_owned(),
                transfers: link.transfers,
                bytes: link.bytes,
            })
            .collect(),
        peer: (span.peer.copies != 0).then(|| DevicePeerCopyMetadata {
            copies: span.peer.copies,
            bytes: span.peer.bytes,
            timed: span.peer.timed,
            dependency_us: span.peer.dependency_us,
            max_dependency_us: span.peer.max_dependency_us,
        }),
        syncs: span
            .syncs
            .iter()
            .map(|sync| {
                DeviceSpanSyncMetadata::new(
                    sync.kind.as_str(),
                    sync.count,
                    sync.bytes,
                    sync.peer_bytes,
                    sync.cluster_peer_bytes,
                    sync.blocked_ns,
                )
            })
            .collect(),
        avoidable: Vec::new(),
        capacity: span
            .capacity
            .as_ref()
            .map(|capacity| DeviceSpanCapacityMetadata {
                sum_budget: capacity.sum_budget,
                min_budget: capacity.min_budget,
                replicated_bytes: capacity.replicated_bytes,
                slab_bytes: capacity.slab_bytes,
                peak_per_partition: capacity.peak_per_partition.clone(),
            }),
        placement: span
            .placement
            .iter()
            .map(|row| DeviceSpanPlacementMetadata {
                buffer: row.buffer,
                bytes: row.bytes,
                layout: row.layout.as_str().to_owned(),
                axis: row.axis,
                align: row.align_rows,
                shares: row.shares.clone(),
                halo_bytes: row.halo_bytes,
                forced_by: row.forced_by.clone(),
            })
            .collect(),
        entries: span
            .entries
            .iter()
            .map(|entry| DeviceSpanEntryMetadata {
                entry: entry.entry.clone(),
                split_launches: entry.split_launches,
                replicated_launches: entry.replicated_launches,
                first_launches: entry.first_launches,
                fallback: entry.fallback.map(|reason| reason.as_str().to_owned()),
                source: None,
                syncs: entry
                    .syncs
                    .iter()
                    .map(|sync| {
                        DeviceSpanSyncMetadata::new(
                            sync.kind.as_str(),
                            sync.count,
                            sync.bytes,
                            sync.peer_bytes,
                            sync.cluster_peer_bytes,
                            sync.blocked_ns,
                        )
                    })
                    .collect(),
            })
            .collect(),
    }
}

#[cfg(test)]
#[path = "run_stats_test.rs"]
mod tests;
