//! Virtual device partition contract — one-budget reshape (gpu-reset C1-b).
//!
//! A virtual device is a **runtime/admission abstraction only**: created
//! by implicit local admission, it binds one local device, CPU worker set, or
//! worker endpoint and enforces one byte [`MemoryBudget`]. It is never
//! portable package content.
//!
//! Reshape against the donor (`hosts/crates/host-coordinator/src/partition.rs`):
//! C1 uses **one memory byte budget** (review ruling 3), so the seven-class
//! `PartitionBudgetLedger` is not ported — the classes are inference
//! semantics (bucket (c)) — and the admission request collapses into
//! [`VirtualDevice::implicit_local`]. The receipt taxonomy
//! (`PartitionReceipt`, `FixtureIdentityClass`, `TransportClass`,
//! `HardwareIsolationClaim`) and every distributed wrapper are
//! multi-device-campaign material and did not port.
//!
//! Failure taxonomy — never conflated:
//!
//! - [`AdmissionError::BudgetExceeded`] — admission-time only: the declared
//!   budget exceeds the policy [`SafePhysicalLimit`]. Deterministic
//!   fail-closed; no allocation has happened.
//! - [`PartitionFailure::AllocationFailure`] — a runtime allocation failed
//!   after admission (physical pressure). Post-admission only.
//! - [`PartitionFailure::DeviceLoss`] — the bound physical device failed or
//!   was removed. Post-admission only.

use crate::backend::DeviceClass;
use crate::device_identity::PhysicalDeviceId;
use crate::discovery::DeviceCapabilities;
use std::num::NonZeroU32;

/// Machine-local identity of one virtual partition.
///
/// A **distinct identity class from [`PhysicalDeviceId`]**: a virtual
/// partition never receives a physical id, and the two types have no
/// conversion and no equality between them. The registry mints these ids
/// (machine-local, monotonic) at admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VirtualDevicePartitionId(u64);

impl VirtualDevicePartitionId {
    /// Build a partition id from a machine-local seed.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The raw machine-local id value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for VirtualDevicePartitionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "vp:{}", self.0)
    }
}

/// The one byte memory budget of a partition (review ruling 3).
///
/// Every device allocation draws against this single byte ceiling; exceeding
/// it is a **recoverable** allocation-time error, never a silent spill and
/// never a panic. The donor's seven ledger classes did not port — they are
/// inference semantics (bucket (c)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryBudget {
    /// The single byte ceiling for all device allocations on the partition.
    pub bytes: u64,
}

impl MemoryBudget {
    /// Build a one-byte-class budget.
    #[must_use]
    pub const fn new(bytes: u64) -> Self {
        Self { bytes }
    }

    /// The byte ceiling.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// A policy-declared admission ceiling for one partition — **a policy fact,
/// never a hardware report**.
///
/// Distinct from total reported memory: the vendor MiB total and the
/// driver-API byte total are device facts, never the admission limit. On
/// Metal, unified memory is OS-managed — "partition budget = physical size"
/// is forbidden wording. The admission layer derives the limit from its
/// memory policy (tenant reservation, OS-managed pressure, fragmentation
/// headroom); it is not derived from a memory *total* alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SafePhysicalLimit(u64);

impl SafePhysicalLimit {
    /// Build a safe physical limit from a policy-declared byte ceiling.
    #[must_use]
    pub const fn new(policy_limit_bytes: u64) -> Self {
        Self(policy_limit_bytes)
    }

    /// The policy-declared byte ceiling.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Admission-time failure — the **only** error class admission can return.
///
/// Post-admission failures are [`PartitionFailure`]; the two types are never
/// conflated, so a `budget_exceeded` outcome can never be produced after a
/// partition exists and an allocation failure can never be an admission
/// outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionError {
    /// The declared budget exceeds the partition's safe physical limit.
    /// Deterministic fail-closed: no allocation has happened.
    BudgetExceeded {
        /// The requested budget bytes.
        requested_bytes: u64,
        /// The policy-declared ceiling that was exceeded.
        policy_limit_bytes: u64,
    },
}

/// Post-admission failure of a bound partition. Never an admission outcome
/// (admission rejects with [`AdmissionError::BudgetExceeded`] instead).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionFailure {
    /// A runtime allocation failed after admission (physical pressure).
    AllocationFailure {
        /// What failed, as reported by the runtime.
        detail: String,
    },
    /// The bound physical device failed or was removed.
    DeviceLoss {
        /// What happened to the device, as reported by the runtime.
        detail: String,
    },
}

/// Lifecycle state of a bound partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartitionState {
    /// Admitted and bound; the budget is enforced at every allocation.
    Active,
    /// A post-admission failure ended the partition ([`PartitionFailure`]).
    Failed(PartitionFailure),
    /// Teardown completed; the partition no longer draws a budget.
    TornDown,
}

/// What a virtual device is bound to.
///
/// A binding identifies one local physical device, a CPU worker set on the
/// host CPU package, or a worker endpoint. For an endpoint, the coordinator
/// identity is only the local control owner; execution remains on the worker.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DeviceBinding {
    /// Bound to exactly one physical device.
    Physical(PhysicalDeviceId),
    /// Bound to the host CPU package, with a worker set of `workers`
    /// workers. The worker count is a partition budget (like the byte
    /// budget), never part of `device`'s identity.
    CpuWorkers {
        /// The host CPU package identity.
        device: PhysicalDeviceId,
        /// Number of workers in the partition's worker set (at least one).
        workers: NonZeroU32,
    },
    /// Explicit worker placement. The coordinator identity tags local control
    /// handles; the worker owns execution and its own machine-local devices.
    WorkerEndpoint(WorkerEndpointBinding),
}

/// Runtime-only endpoint binding; no remote physical identity crosses a host.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct WorkerEndpointBinding {
    pub coordinator: PhysicalDeviceId,
    pub worker: crate::cluster_plan::WorkerIdentity,
    pub local_partition: u32,
    pub cpu_workers: Option<NonZeroU32>,
}

/// The default worker count for a CPU worker set: half the available cores
/// rounded down, never below one (operator ruling 2026-10-10).
///
/// `--threads N` overrides this default. The count is a scheduling budget,
/// never a semantics input: results are identical at any worker count, so
/// the default affects speed only. Saturates at [`u32::MAX`].
///
/// Pure by contract: the caller passes the core count (probed with
/// `std::thread::available_parallelism` at the process boundary), so this
/// function is deterministic and testable on its own.
#[must_use]
pub fn default_cpu_workers(available_cores: usize) -> NonZeroU32 {
    let workers = (available_cores / 2).max(1);
    let saturated = u32::try_from(workers).unwrap_or(u32::MAX);
    NonZeroU32::new(saturated).unwrap_or(NonZeroU32::MIN)
}

/// The worker count for a CPU worker set: `requested` when given, otherwise
/// [`default_cpu_workers`] (operator ruling 2026-10-10).
///
/// `--threads N` supplies the requested count. It is honored as written — an
/// author who wants every core writes the full count; the request is never
/// clamped to the available core count. Results are identical at any worker
/// count, so the choice affects speed only.
#[must_use]
pub fn cpu_workers_for(requested: Option<NonZeroU32>, available_cores: usize) -> NonZeroU32 {
    requested.unwrap_or_else(|| default_cpu_workers(available_cores))
}

/// A virtual device — the runtime/admission abstraction that binds one
/// local physical device, CPU worker set, or worker endpoint and enforces one
/// byte [`MemoryBudget`].
///
/// For a worker endpoint, the coordinator identity owns the local handle
/// namespace; it is not the remote execution location.
///
/// This is the **internal partition binding, not the dispatch surface**
/// (rule 18): callers hold a logical device handle; the runtime binds it to
/// exactly one partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualDevice {
    partition_id: VirtualDevicePartitionId,
    class: DeviceClass,
    binding: DeviceBinding,
    capabilities: DeviceCapabilities,
    budget: MemoryBudget,
    safe_limit: SafePhysicalLimit,
    state: PartitionState,
}

impl VirtualDevice {
    /// Admit an explicit worker endpoint under its own declared memory policy.
    /// Its coordinator device is a handle owner, not an execution location.
    ///
    /// # Errors
    /// Returns a budget refusal before allocation when policy is exceeded.
    pub fn worker_endpoint(
        partition_id: VirtualDevicePartitionId,
        class: DeviceClass,
        binding: WorkerEndpointBinding,
        capabilities: DeviceCapabilities,
        budget: MemoryBudget,
        safe_limit: SafePhysicalLimit,
    ) -> Result<Self, AdmissionError> {
        Self::admit_binding(
            partition_id,
            class,
            DeviceBinding::WorkerEndpoint(binding),
            capabilities,
            budget,
            safe_limit,
        )
    }
    /// Implicit local admission (the one-device degenerate): admit one
    /// partition over exactly one bound device with one byte budget.
    ///
    /// Deterministic fail-closed: when the declared budget exceeds the safe
    /// physical limit, admission is rejected as
    /// [`AdmissionError::BudgetExceeded`] before any allocation. The
    /// constructor accepts no distributed plan, transfer graph, or
    /// execution-transaction input — the partition is purely local runtime
    /// state.
    ///
    /// # Errors
    ///
    /// Returns [`AdmissionError::BudgetExceeded`] when `budget` exceeds
    /// `safe_limit`.
    pub fn implicit_local(
        partition_id: VirtualDevicePartitionId,
        class: DeviceClass,
        binding: DeviceBinding,
        capabilities: DeviceCapabilities,
        budget: MemoryBudget,
        safe_limit: SafePhysicalLimit,
    ) -> Result<Self, AdmissionError> {
        Self::admit_binding(
            partition_id,
            class,
            binding,
            capabilities,
            budget,
            safe_limit,
        )
    }

    fn admit_binding(
        partition_id: VirtualDevicePartitionId,
        class: DeviceClass,
        binding: DeviceBinding,
        capabilities: DeviceCapabilities,
        budget: MemoryBudget,
        safe_limit: SafePhysicalLimit,
    ) -> Result<Self, AdmissionError> {
        if budget.bytes > safe_limit.get() {
            return Err(AdmissionError::BudgetExceeded {
                requested_bytes: budget.bytes,
                policy_limit_bytes: safe_limit.get(),
            });
        }
        Ok(Self {
            partition_id,
            class,
            binding,
            capabilities,
            budget,
            safe_limit,
            state: PartitionState::Active,
        })
    }

    /// The partition's machine-local id (virtual identity class).
    #[must_use]
    pub const fn partition_id(&self) -> VirtualDevicePartitionId {
        self.partition_id
    }

    /// The device class of the bound device.
    #[must_use]
    pub const fn class(&self) -> DeviceClass {
        self.class
    }

    /// What the partition is bound to (exactly one device).
    #[must_use]
    pub const fn binding(&self) -> &DeviceBinding {
        &self.binding
    }

    /// Machine-local owner of this handle namespace. For a worker endpoint
    /// this is the coordinator's control owner, not the remote execution
    /// device; remote physical identities remain inside their workers.
    #[must_use]
    pub const fn bound_device(&self) -> Option<&PhysicalDeviceId> {
        match &self.binding {
            DeviceBinding::Physical(device) | DeviceBinding::CpuWorkers { device, .. } => {
                Some(device)
            }
            DeviceBinding::WorkerEndpoint(endpoint) => Some(&endpoint.coordinator),
        }
    }

    /// The worker count of a CPU worker-set binding; `None` for a physical
    /// (GPU) binding.
    #[must_use]
    pub const fn workers(&self) -> Option<NonZeroU32> {
        match &self.binding {
            DeviceBinding::Physical(_) => None,
            DeviceBinding::CpuWorkers { workers, .. } => Some(*workers),
            DeviceBinding::WorkerEndpoint(endpoint) => endpoint.cpu_workers,
        }
    }

    /// The discovery capabilities recorded at admission.
    #[must_use]
    pub const fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    /// The one byte budget enforced at every allocation.
    #[must_use]
    pub const fn budget(&self) -> MemoryBudget {
        self.budget
    }

    /// The safe physical limit under which this partition was admitted.
    #[must_use]
    pub const fn safe_physical_limit(&self) -> SafePhysicalLimit {
        self.safe_limit
    }

    /// The current lifecycle state.
    #[must_use]
    pub fn state(&self) -> &PartitionState {
        &self.state
    }

    /// True when the partition is admitted and enforcing its budget.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.state == PartitionState::Active
    }

    /// The post-admission failure, when the partition has one.
    #[must_use]
    pub fn failure(&self) -> Option<&PartitionFailure> {
        match &self.state {
            PartitionState::Failed(failure) => Some(failure),
            PartitionState::Active | PartitionState::TornDown => None,
        }
    }

    /// Record a post-admission failure. **First failure wins**: a later
    /// record never downgrades or overwrites an earlier one, so a
    /// `DeviceLoss` is never relabeled as an `AllocationFailure` (or vice
    /// versa) — the taxonomy classes stay distinct.
    pub fn record_failure(&mut self, failure: PartitionFailure) {
        if matches!(self.state, PartitionState::Active) {
            self.state = PartitionState::Failed(failure);
        }
    }

    /// Record a post-admission allocation failure (physical pressure) —
    /// [`PartitionFailure::AllocationFailure`].
    pub fn record_allocation_failure(&mut self, detail: impl Into<String>) {
        self.record_failure(PartitionFailure::AllocationFailure {
            detail: detail.into(),
        });
    }

    /// Report that the bound physical device failed or was removed —
    /// [`PartitionFailure::DeviceLoss`].
    pub fn report_device_loss(&mut self, detail: impl Into<String>) {
        self.record_failure(PartitionFailure::DeviceLoss {
            detail: detail.into(),
        });
    }

    /// Tear down the partition: it stops drawing a budget. Idempotent.
    ///
    /// Teardown never erases a recorded failure: a `Failed` partition keeps
    /// its `Failed` state and failure value (first-failure-wins also bars
    /// teardown from relabeling or dropping the record), so `failure()`
    /// stays observable after teardown. Only an `Active` partition
    /// transitions to [`PartitionState::TornDown`]; a torn-down one stays
    /// torn down.
    pub fn teardown(&mut self) {
        if matches!(self.state, PartitionState::Active) {
            self.state = PartitionState::TornDown;
        }
    }
}

#[cfg(test)]
#[path = "partition_test.rs"]
mod tests;
