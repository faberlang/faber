//! Assemble a logical CPU device from explicitly configured worker partitions.
//!
//! Input is a validated `ClusterConfig`; output is an `OpenedDevice` owning a cluster
//! runtime plus a human-readable admission receipt. The local CPU discovery snapshot
//! supplies the coordinator control-handle identity and capabilities, not worker hardware
//! measurements. Per-worker memory/thread policy comes only from the declarations.
//!
//! Partitions are sorted by their dense global IDs before runtime admission. Each binding
//! retains worker identity/incarnation and a coordinator owner. Invalid counts, budgets,
//! missing local CPU identity, and endpoint initialization failures return host errors;
//! admission can create private stores, sockets, and child processes. The resulting runtime
//! is consumed by the package MIR device-session route, not by target source emission.

use super::{
    client::ClusterConfig, config::WorkerDeviceKind, remote::open_gpu_cluster,
    runtime::ClusterRuntime,
};
use radix_device_core::{
    DeviceClass, HostError, HostResult,
    cluster_plan::{WorkerId, WorkerIdentity, WorkerIncarnation},
    discovery::DeviceHealth,
    partition::{
        MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
        WorkerEndpointBinding,
    },
    registry::OpenedDevice,
    runtime::DeviceRuntime,
};
use std::num::NonZeroU32;

/// Build worker-endpoint partitions, admit them, and return their owned runtime and receipt.
///
/// The caller must use a topology satisfying `ClusterConfig::read`'s invariants, including
/// nonempty workers and dense global partition IDs. The first sorted partition is the primary
/// opened device; the rest are its spanned partitions. Declared byte budgets become both the
/// logical memory budget and safe physical limit, without probing remote free memory.
///
/// # Errors
/// Returns host errors for overflow, missing healthy coordinator CPU identity, refused virtual
/// partition policy, or runtime/worker admission failure. Partial runtime setup is dropped.
pub(crate) fn open(config: ClusterConfig) -> HostResult<(OpenedDevice, String)> {
    if config
        .workers
        .first()
        .is_some_and(|worker| worker.device != WorkerDeviceKind::Cpu)
    {
        let (opened, receipt, _nodes) = open_gpu_cluster(config)?;
        return Ok((opened, receipt));
    }
    let (count, threads) = config.shape().map_err(HostError::invalid_args)?;
    let worker_count = config.workers.len();
    let declarations: Vec<_> = config
        .workers
        .iter()
        .flat_map(|worker| {
            worker
                .partitions
                .iter()
                .map(move |part| (part.clone(), worker.worker, worker.incarnation))
        })
        .collect();
    let mut runtime = ClusterRuntime::new(config)?;
    // This sample identifies the coordinator's control-handle owner only.
    // It does not claim remote device discovery or determine worker budgets.
    let snapshot = runtime.discover()?;
    let owner = snapshot
        .devices()
        .values()
        .find(|entry| matches!(entry.health, DeviceHealth::Healthy))
        .ok_or_else(|| HostError::internal("coordinator has no CPU identity"))?;
    let mut parts = Vec::with_capacity(count as usize);
    let mut budget = 0u64;
    for (part, worker, incarnation) in declarations {
        budget = budget
            .checked_add(part.budget_bytes)
            .ok_or_else(|| HostError::invalid_args("cluster memory policy overflows"))?;
        let binding = WorkerEndpointBinding {
            coordinator: owner.identity.clone(),
            worker: WorkerIdentity::new(
                WorkerId::new(worker.0),
                WorkerIncarnation::new(incarnation.0),
            ),
            local_partition: part.id,
            cpu_workers: NonZeroU32::new(part.threads),
        };
        parts.push(
            VirtualDevice::worker_endpoint(
                VirtualDevicePartitionId::new(u64::from(part.id)),
                DeviceClass::Cpu,
                binding,
                owner.capabilities.clone(),
                MemoryBudget::new(part.budget_bytes),
                SafePhysicalLimit::new(part.budget_bytes),
            )
            .map_err(|_| HostError::invalid_args("worker memory policy refused"))?,
        );
    }
    parts.sort_by_key(VirtualDevice::partition_id);
    runtime.open_partitions(&parts)?;
    let mut parts = parts.into_iter();
    let device = parts
        .next()
        .ok_or_else(|| HostError::invalid_args("cluster has no partitions"))?;
    let receipt = format!(
        "device: logical cpu over {worker_count} worker endpoints ({count} partitions, {threads} CPU workers, declared memory budget {budget} bytes; coordinator owns control handles)"
    );
    Ok((
        OpenedDevice {
            snapshot,
            device,
            spanned: parts.collect(),
            runtime: Box::new(runtime),
        },
        receipt,
    ))
}
