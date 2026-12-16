//! Partition contract tests — one-budget reshape of the donor
//! `partition_test.rs`: identity-class distinctness, lifecycle, the
//! one-byte budget with policy-gated admission, and the failure taxonomy.
//! The donor's ledger-class and receipt-taxonomy tests did not port with
//! the vocabulary they pinned.

use crate::backend::DeviceClass;
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::{ComputeCapability, DeviceCapabilities, DtypeSurface};
use crate::partition::{
    AdmissionError, DeviceBinding, MemoryBudget, PartitionFailure, PartitionState,
    SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId, cpu_workers_for,
    default_cpu_workers,
};
use std::num::NonZeroU32;

const UUID_A: &str = "GPU-01234567-89ab-cdef-0123-456789abcdef";

fn cuda_device() -> PhysicalDeviceId {
    PhysicalDeviceId::cuda(UUID_A, None)
}

fn capabilities() -> DeviceCapabilities {
    DeviceCapabilities {
        compute_capability: ComputeCapability {
            major: 12,
            minor: 0,
        },
        sm_count: 48,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 49_152,
        workgroup_shared_memory_max_bytes: 101_376,
        collective_width: 32,
        unified_memory: false,
    }
}

fn admit_local(budget: u64, limit: u64) -> Result<VirtualDevice, AdmissionError> {
    VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(crate::backend::DeviceBackend::Cuda),
        DeviceBinding::Physical(cuda_device()),
        capabilities(),
        MemoryBudget::new(budget),
        SafePhysicalLimit::new(limit),
    )
}

/// A partition binds exactly one `PhysicalDeviceId`, and the
/// `VirtualDevicePartitionId` identity class is distinct — a virtual
/// partition never receives a physical id.
#[test]
fn partition_binds_exactly_one_physical_device_and_id_class_is_distinct() {
    let device = cuda_device();
    let id = VirtualDevicePartitionId::new(1);

    let partition = admit_local(100, 1000).unwrap();

    // Exactly one physical device is bound: `bound_device` is a single value.
    assert_eq!(partition.bound_device(), Some(&device));

    // The partition id is the virtual identity class; it is never the bound
    // physical id. The two are distinct types with no conversion.
    assert_eq!(partition.partition_id(), id);
    assert_eq!(partition.partition_id().get(), 1);

    // The display domains are disjoint, pinning the separation at the string
    // level too.
    assert_eq!(partition.partition_id().to_string(), "vp:1");
    assert!(
        partition
            .bound_device()
            .unwrap()
            .to_string()
            .starts_with("cuda:")
    );
}

/// A budget exceeding the partition policy limit is rejected at admission —
/// deterministic fail-closed, before any allocation. Exactly at the limit
/// admits (boundary).
#[test]
fn budget_over_policy_limit_rejected_as_budget_exceeded() {
    let err = admit_local(100, 99).unwrap_err();
    assert_eq!(
        err,
        AdmissionError::BudgetExceeded {
            requested_bytes: 100,
            policy_limit_bytes: 99,
        }
    );

    // Exactly at the limit admits (boundary).
    assert!(admit_local(100, 100).is_ok());
}

/// Admission is gated by the safe physical limit *policy*, never by total
/// reported memory — the two are never conflated. The admission surface
/// accepts no memory report at all: the only limit input is the policy
/// type, and discovery memory totals are device facts.
#[test]
fn admission_is_policy_gated_never_total_reported_memory() {
    // The declared budget is tiny next to the device's
    // reported totals, yet a smaller policy ceiling still rejects: the gate
    // is the policy, not the memory report.
    let err = admit_local(1_000_000, 500_000).unwrap_err();
    assert!(matches!(
        err,
        AdmissionError::BudgetExceeded {
            requested_bytes: 1_000_000,
            policy_limit_bytes: 500_000,
        }
    ));

    // The admitted partition exposes both facts distinctly: the budget it
    // enforces at allocation and the policy it was admitted under.
    let partition = admit_local(10_000, 500_000).unwrap();
    assert_eq!(partition.budget().bytes(), 10_000);
    assert_eq!(partition.safe_physical_limit().get(), 500_000);
}

/// The budget is one byte class (ruling 3): `MemoryBudget { bytes }` is the
/// whole admission equation; no ledger classes participate.
#[test]
fn memory_budget_is_one_byte_class() {
    let budget = MemoryBudget::new(4096);
    assert_eq!(budget.bytes, 4096);
    assert_eq!(budget.bytes(), 4096);

    let partition = admit_local(4096, 8192).unwrap();
    assert_eq!(partition.budget(), budget);
    // No class-derived totals exist: the budget is the ceiling itself.
    assert_eq!(partition.budget().bytes(), partition.budget.bytes());
}

/// A post-admission allocation failure maps to `allocation_failure` — a
/// `PartitionFailure`, never an `AdmissionError` (admission already passed).
#[test]
fn post_admission_allocation_failure_maps_to_allocation_failure() {
    let mut partition = admit_local(100, 1000).unwrap();
    partition.record_allocation_failure("device heap exhausted under pressure");

    assert!(!partition.is_active());
    assert_eq!(
        partition.failure(),
        Some(&PartitionFailure::AllocationFailure {
            detail: "device heap exhausted under pressure".to_owned(),
        })
    );
    assert_eq!(
        partition.state(),
        &PartitionState::Failed(PartitionFailure::AllocationFailure {
            detail: "device heap exhausted under pressure".to_owned(),
        })
    );
}

/// A removed/failed bound device maps to `device_loss`.
#[test]
fn removed_bound_device_maps_to_device_loss() {
    let mut partition = admit_local(100, 1000).unwrap();
    partition.report_device_loss("device disappeared from the bus");

    assert_eq!(
        partition.failure(),
        Some(&PartitionFailure::DeviceLoss {
            detail: "device disappeared from the bus".to_owned(),
        })
    );
}

/// The three failure classes are distinct and never conflated:
/// `budget_exceeded` is the sole admission-time class, while
/// `allocation_failure` and `device_loss` are the sole post-admission
/// classes, and the first recorded failure wins.
#[test]
fn three_failure_classes_are_distinct_and_first_failure_wins() {
    // Admission-time: the only way to see BudgetExceeded.
    assert!(matches!(
        admit_local(100, 99).unwrap_err(),
        AdmissionError::BudgetExceeded { .. }
    ));

    // Post-admission: first failure wins; a later record never relabels.
    let mut partition = admit_local(100, 1000).unwrap();
    partition.report_device_loss("gone");
    partition.record_allocation_failure("later pressure");
    assert!(
        matches!(
            partition.failure(),
            Some(PartitionFailure::DeviceLoss { .. })
        ),
        "a DeviceLoss is never relabeled as an AllocationFailure"
    );

    // A torn-down partition never adopts a failure.
    let mut torn = admit_local(100, 1000).unwrap();
    torn.teardown();
    torn.record_allocation_failure("too late");
    assert_eq!(torn.state(), &PartitionState::TornDown);
    assert!(torn.failure().is_none());
}

/// Teardown after a recorded failure never erases it: a failed partition
/// keeps its `Failed` state and failure value through teardown, so the
/// failure stays observable via `failure()` (the first-failure-wins law
/// means teardown cannot relabel or drop the failure record either).
#[test]
fn teardown_after_failure_keeps_the_failure_observable() {
    let mut partition = admit_local(100, 1000).unwrap();
    partition.report_device_loss("device disappeared from the bus");

    partition.teardown();

    assert_eq!(
        partition.state(),
        &PartitionState::Failed(PartitionFailure::DeviceLoss {
            detail: "device disappeared from the bus".to_owned(),
        })
    );
    assert_eq!(
        partition.failure(),
        Some(&PartitionFailure::DeviceLoss {
            detail: "device disappeared from the bus".to_owned(),
        })
    );
    assert!(!partition.is_active());

    // Idempotent on the failed partition too: a second teardown never
    // overwrites the failure with `TornDown`.
    partition.teardown();
    assert!(partition.failure().is_some());
}

/// One-device degenerate: `implicit_local` admits a purely local partition
/// with no distributed wrapper — the type surface carries no distributed
/// plan, transfer graph, or execution-transaction input.
#[test]
fn one_device_degenerate_builds_implicit_local_partition_without_distributed_wrapper() {
    let partition = admit_local(100, 1000).unwrap();

    assert!(partition.is_active());
    assert_eq!(partition.state(), &PartitionState::Active);
    assert_eq!(
        partition.class(),
        DeviceClass::Backend(crate::backend::DeviceBackend::Cuda)
    );
    assert_eq!(partition.binding(), &DeviceBinding::Physical(cuda_device()));
    assert_eq!(partition.capabilities(), &capabilities());
    assert!(partition.failure().is_none());
}

/// One logical device, one partition, N workers: a CPU worker-set binding
/// exposes the host CPU package and its worker count, a physical binding
/// exposes no workers.
#[test]
fn cpu_worker_set_binding_carries_the_worker_count() {
    let cpu = PhysicalDeviceId::cpu("host-cpu");
    let workers = std::num::NonZeroU32::new(6).unwrap();
    let partition = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(2),
        DeviceClass::Cpu,
        DeviceBinding::CpuWorkers {
            device: cpu.clone(),
            workers,
        },
        capabilities(),
        MemoryBudget::new(100),
        SafePhysicalLimit::new(1000),
    )
    .unwrap();

    assert_eq!(partition.class(), DeviceClass::Cpu);
    assert_eq!(partition.workers(), Some(workers));
    assert_eq!(partition.bound_device(), Some(&cpu));
    assert_eq!(admit_local(100, 1000).unwrap().workers(), None);
}

#[test]
fn worker_endpoint_keeps_control_identity_placement_and_policy_separate() {
    use crate::cluster_plan::{WorkerId, WorkerIdentity, WorkerIncarnation};
    use crate::partition::WorkerEndpointBinding;
    let coordinator = PhysicalDeviceId::cpu("coordinator control owner");
    let identity = WorkerIdentity::new(WorkerId::new(3), WorkerIncarnation::new([7; 16]));
    let binding = WorkerEndpointBinding {
        coordinator: coordinator.clone(),
        worker: identity,
        local_partition: 5,
        cpu_workers: NonZeroU32::new(3),
    };
    let make = |limit| {
        VirtualDevice::worker_endpoint(
            VirtualDevicePartitionId::new(5),
            DeviceClass::Cpu,
            binding.clone(),
            capabilities(),
            MemoryBudget::new(17),
            SafePhysicalLimit::new(limit),
        )
    };
    let endpoint = make(17).expect("declared endpoint policy");
    assert_eq!(endpoint.bound_device(), Some(&coordinator));
    assert_eq!(endpoint.workers().map(NonZeroU32::get), Some(3));
    assert_eq!(endpoint.budget().bytes(), 17);
    assert!(
        matches!(endpoint.binding(),DeviceBinding::WorkerEndpoint(owner) if owner.worker==identity&&owner.local_partition==5)
    );
    assert_eq!(
        make(16),
        Err(AdmissionError::BudgetExceeded {
            requested_bytes: 17,
            policy_limit_bytes: 16
        })
    );
}

/// The default CPU worker count is half the available cores rounded down,
/// never below one (operator ruling 2026-10-10): 18 -> 9, odd counts round
/// down (5 -> 2), and the floor is one even with zero or one core.
#[test]
fn cpu_workers_default_is_half_the_cores_rounded_down_with_floor_one() {
    assert_eq!(default_cpu_workers(18).get(), 9);
    assert_eq!(default_cpu_workers(1).get(), 1);
    assert_eq!(default_cpu_workers(2).get(), 1);
    assert_eq!(default_cpu_workers(3).get(), 1);
    assert_eq!(default_cpu_workers(5).get(), 2);
    assert_eq!(default_cpu_workers(0).get(), 1);
}

/// A `--threads N` request is honored as written, even above the available
/// core count: the count is a scheduling budget, never clamped.
#[test]
fn cpu_workers_request_is_honored_without_clamping() {
    assert_eq!(cpu_workers_for(NonZeroU32::new(7), 18).get(), 7);
    assert_eq!(cpu_workers_for(NonZeroU32::new(64), 4).get(), 64);
}

/// With no request, the worker count is the half-the-cores default.
#[test]
fn cpu_workers_absent_request_uses_the_default() {
    assert_eq!(cpu_workers_for(None, 18).get(), 9);
}

/// Teardown ends the budget draw, is idempotent, and the partition identity
/// facts survive it (the id is immutable; only the state moves).
#[test]
fn teardown_is_idempotent_and_ends_the_budget_draw() {
    let mut partition = admit_local(100, 1000).unwrap();
    let id = partition.partition_id();

    partition.teardown();
    assert_eq!(partition.state(), &PartitionState::TornDown);
    assert!(!partition.is_active());

    partition.teardown(); // idempotent
    assert_eq!(partition.state(), &PartitionState::TornDown);

    assert_eq!(partition.partition_id(), id);
    assert_eq!(partition.budget().bytes(), 100);
}
