//! Device registry: selection, discovery, and implicit local admission
//! (gpu-reset C1-b, rule 18).
//!
//! [`DeviceRegistry::open`] runs discovery across the registered runtimes,
//! then admits one logical device. By default the logical device is **one**
//! partition bound to one physical device with one byte budget;
//! [`DeviceRegistry::open_partitioned`] divides that budget over N virtual
//! partitions when the registered runtime supports spanning. CPU partitions
//! share one worker pool and buffer store. Metal's default spanning runtime
//! shares one allocation owner and queue; its private-copy test mode instead
//! models separate physical memories. Selection is fail-closed:
//!
//! - an explicit class never silently falls back to another class;
//! - `auto` considers GPU backends only (rule 16.4) and never picks the CPU
//!   class; zero admitted devices fails closed with a diagnostic naming the
//!   CPU device class;
//! - an explicit CPU selection admits the registered CPU runtime as one
//!   partition over the host CPU package with N workers, or as N
//!   partitions whose core sets and budget shares sum to the request;
//! - more than one partition is refused unless the selected runtime explicitly
//!   supports spanning. A runtime that spans physical devices (CUDA) admits
//!   one device per partition, the lowest-ordinal healthy ones, each with a
//!   budget derived from its own device; asking for more partitions than
//!   there are healthy devices fails closed naming both counts.
//!
//! The registry hands the bound runtime over in [`OpenedDevice`]: the
//! session layer owns `dyn DeviceRuntime` from open onward, and the
//! registry holds no shared state after the handover (one open per
//! registered class in this port).

use crate::backend::DeviceClass;
use crate::discovery::{DeviceDiscoveryEntry, DeviceDiscoverySnapshot, DeviceHealth};
use crate::error::{HostError, HostResult};
use crate::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use crate::policy::{BudgetRequest, resolve_budget};
use crate::runtime::DeviceRuntime;
use std::collections::BTreeMap;
use std::num::NonZeroU32;

/// The facade's device selection vocabulary.
///
/// Distinct from the product's build-time `DeviceSelection` in
/// `radix-program` (a compiler crate this crate never depends on): the
/// product seam (C1-e) resolves its own selection and lowers it to this
/// type. `Auto` admits any registered backend; an explicit class never
/// falls back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceSelection {
    /// Automatic selection: the first registered backend (in
    /// [`DeviceBackend`] order) with a healthy device admits.
    Auto,
    /// An explicit device class; fails closed when unavailable.
    Class(DeviceClass),
}

impl DeviceSelection {
    /// Parse a selection from a stable class spelling (`"auto"`, `"cpu"`,
    /// `"metal"`, `"cuda"`).
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "auto" => Some(Self::Auto),
            _ => DeviceClass::from_spelling(spelling).map(Self::Class),
        }
    }
}

/// A successfully opened logical device: the discovery sample it was
/// admitted from (the receipt source for the product seam), the admitted
/// [`VirtualDevice`] partitions (binding + budget each), and the bound
/// runtime, handed over for exclusive use.
///
/// A one-partition device has `device` only and an empty `spanned`; a
/// device spanning N partitions has its first partition in `device` and the
/// other N - 1, in partition order, in `spanned`.
pub struct OpenedDevice {
    /// Local discovery evidence. Explicit worker admission keeps a sample of
    /// the coordinator's control owner here; endpoint bindings carry the
    /// execution placement and declared budgets separately.
    pub snapshot: DeviceDiscoverySnapshot,
    /// The first admitted partition: partition id, class, binding,
    /// capabilities, byte budget. Handles minted by the session name it.
    pub device: VirtualDevice,
    /// The further partitions of a spanned logical device, in partition
    /// order; empty for a one-partition device.
    pub spanned: Vec<VirtualDevice>,
    /// The runtime bound to the partitions; the caller owns it from here.
    pub runtime: Box<dyn DeviceRuntime>,
}

impl OpenedDevice {
    /// Every partition of the logical device, in partition order.
    pub fn partitions(&self) -> impl Iterator<Item = &VirtualDevice> {
        std::iter::once(&self.device).chain(&self.spanned)
    }

    /// The number of partitions the logical device spans (at least one).
    #[must_use]
    pub fn partition_count(&self) -> usize {
        1 + self.spanned.len()
    }

    /// The logical device's byte budget: the sum of its partitions' budgets.
    ///
    /// This bounds a working set made of owned slabs, each partition holding
    /// only its share. A buffer held as a replica is still bounded by
    /// [`Self::min_budget_bytes`], since every partition holds all of it.
    #[must_use]
    pub fn budget_bytes(&self) -> u64 {
        self.partitions()
            .map(|partition| partition.budget().bytes())
            .fold(0, u64::saturating_add)
    }

    /// The smallest partition budget: the bound on one replicated buffer.
    #[must_use]
    pub fn min_budget_bytes(&self) -> u64 {
        self.partitions()
            .map(|partition| partition.budget().bytes())
            .min()
            .unwrap_or(0)
    }
}

/// Registry of device runtimes; the admission layer that owns the safe
/// physical limit policy.
///
/// The safe limit is a **policy fact, never a hardware report**: by default
/// the declared budget is its own ceiling (enforcement is at allocation),
/// and a caller with a real memory policy declares it with
/// [`DeviceRegistry::with_admission_limit`].
pub struct DeviceRegistry {
    runtimes: BTreeMap<DeviceClass, Box<dyn DeviceRuntime>>,
    admission_limit: Option<SafePhysicalLimit>,
    next_partition_seed: u64,
}

impl Default for DeviceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceRegistry {
    /// An empty registry with the default admission policy (the declared
    /// budget is its own ceiling).
    #[must_use]
    pub fn new() -> Self {
        Self {
            runtimes: BTreeMap::new(),
            admission_limit: None,
            next_partition_seed: 1,
        }
    }

    /// An empty registry with an explicit admission policy limit. A budget
    /// over the limit is rejected at [`Self::open`] — deterministic
    /// fail-closed, before any allocation.
    #[must_use]
    pub fn with_admission_limit(limit: SafePhysicalLimit) -> Self {
        Self {
            admission_limit: Some(limit),
            ..Self::new()
        }
    }

    /// Register a runtime, keyed by its device class. Registers replace; the
    /// displaced runtime is returned.
    pub fn register(&mut self, runtime: Box<dyn DeviceRuntime>) -> Option<Box<dyn DeviceRuntime>> {
        self.runtimes.insert(runtime.class(), runtime)
    }

    /// Sample a registered runtime without opening a device. Missing classes return `None`;
    /// discovery failures remain distinct from an empty successful snapshot.
    pub fn discover_class(
        &mut self,
        class: DeviceClass,
    ) -> Option<HostResult<DeviceDiscoverySnapshot>> {
        self.runtimes
            .get_mut(&class)
            .map(|runtime| runtime.discover())
    }

    /// Open one logical device with the class's default worker count: run
    /// discovery, then implicit local admission of exactly one partition
    /// (rule 18). See [`Self::open_workers`].
    ///
    /// # Errors
    ///
    /// As [`Self::open_workers`] with no worker request.
    pub fn open(
        &mut self,
        selection: DeviceSelection,
        request: BudgetRequest,
    ) -> HostResult<OpenedDevice> {
        self.open_workers(selection, request, None)
    }

    /// Open one logical device of exactly one partition: run discovery,
    /// then implicit local admission (rule 18). See
    /// [`Self::open_partitioned`], which this is at one partition.
    ///
    /// # Errors
    ///
    /// As [`Self::open_partitioned`].
    pub fn open_workers(
        &mut self,
        selection: DeviceSelection,
        request: BudgetRequest,
        workers: Option<NonZeroU32>,
    ) -> HostResult<OpenedDevice> {
        self.open_partitioned(selection, request, workers, NonZeroU32::MIN)
    }

    /// Open one logical device over `partitions` virtual partitions: run
    /// discovery, then implicit local admission (rule 18).
    ///
    /// At one partition the device binds one physical device (or the host
    /// CPU package with N workers) with the whole budget. At N > 1 on a
    /// runtime that spans physical devices
    /// ([`DeviceRuntime::spans_physical_devices`]) the registry mints N
    /// partitions, partition `i` bound to the `i`-th lowest-ordinal healthy
    /// device with the budget resolved from **that** device (no sharing of
    /// one budget). At N > 1 on the explicit CPU class the registry mints N partitions with
    /// distinct [`VirtualDevicePartitionId`]s, all bound to the same host
    /// CPU package: partition `i` is a core set of `workers / N` workers,
    /// the first `workers % N` partitions taking one more, never fewer than
    /// one (so the core sets sum to `workers` whenever `workers >= N`), and
    /// a byte share of the resolved budget split the same way (the shares
    /// sum to the budget). The runtime receives every partition through
    /// [`DeviceRuntime::open_partitions`].
    ///
    /// `auto` walks the registered GPU backends in [`DeviceClass`] order
    /// and admits the **lowest-ordinal healthy** device on the first
    /// backend that has one (rule 16: an explicit identity, never an
    /// implicit first-device pick); it never considers the CPU class (rule
    /// 16.4). An explicit class admits only that class.
    ///
    /// `workers` sizes the CPU worker set and applies to the CPU class
    /// only; `None` takes the discovered worker cap
    /// ([`crate::discovery::DeviceCapabilities::max_threads_per_workgroup`]
    /// of the admitted CPU entry).
    ///
    /// `request` is resolved against the **admitted entry's** discovery
    /// facts, not a constant handed in by the caller: a
    /// [`BudgetRequest::Derived`] budget comes from the device's reported
    /// availability (or its memory model), and a
    /// [`BudgetRequest::Declared`] budget is admitted only up to the device's
    /// reported total.
    ///
    /// # Errors
    ///
    /// - [`HostError::invalid_args`] for a worker request or more than one
    ///   partition on a selection that is not the explicit CPU class or a
    ///   spanning runtime, a CPU entry that reports zero workers, or more
    ///   partitions than healthy devices on a physical-spanning runtime (the
    ///   error names both counts);
    /// - [`HostError::device_unavailable`] for an explicit class
    ///   with no registered runtime (never a fallback);
    /// - [`HostError::device_budget_exceeded`] when a declared budget is
    ///   above the admitted device's reported total — refused with
    ///   `E_DEVICE_BUDGET_EXCEEDED` before any allocation — or when the
    ///   resolved budget exceeds the admission policy (the runtime stays
    ///   registered);
    /// - [`HostError::device_none_admitted`] when no candidate admits —
    ///   naming the CPU device class for `auto` or the explicitly selected
    ///   class, never a silent fallback.
    ///
    /// If the chosen runtime's `open_partitions` fails, open fails closed
    /// and the runtime is dropped (its state is unknown); re-register a
    /// fresh runtime to retry.
    pub fn open_partitioned(
        &mut self,
        selection: DeviceSelection,
        request: BudgetRequest,
        workers: Option<NonZeroU32>,
        partitions: NonZeroU32,
    ) -> HostResult<OpenedDevice> {
        let explicit_cpu = selection == DeviceSelection::Class(DeviceClass::Cpu);
        if workers.is_some() && !explicit_cpu {
            return Err(HostError::invalid_args(
                "a worker count applies only to the explicitly selected cpu device class",
            ));
        }
        // Spanning needs an explicit class: the cpu class, or a runtime that
        // spans (rule 18), refused before the runtime is
        // handed over so a refusal leaves it registered.
        let spans = match selection {
            DeviceSelection::Class(class) => {
                explicit_cpu
                    || self
                        .runtimes
                        .get(&class)
                        .is_some_and(|runtime| runtime.spans_partitions())
            }
            DeviceSelection::Auto => false,
        };
        if partitions.get() > 1 && !spans {
            return Err(HostError::invalid_args(format!(
                "a logical device spans {partitions} partitions only on the explicitly \
                 selected cpu device class or a spanning runtime; this runtime does not span"
            ))
            .with_arg("partitions", partitions.to_string()));
        }
        let physical = partitions.get() > 1
            && match selection {
                DeviceSelection::Class(class) => self
                    .runtimes
                    .get(&class)
                    .is_some_and(|runtime| runtime.spans_physical_devices()),
                DeviceSelection::Auto => false,
            };
        let candidates: Vec<DeviceClass> = match selection {
            DeviceSelection::Auto => self
                .runtimes
                .keys()
                .copied()
                .filter(|class| matches!(class, DeviceClass::Backend(_)))
                .collect(),
            DeviceSelection::Class(explicit) => {
                if !self.runtimes.contains_key(&explicit) {
                    return Err(HostError::device_unavailable(
                        explicit,
                        "no runtime registered for the explicitly selected device class; \
                         selection fails closed rather than falling back",
                    ));
                }
                vec![explicit]
            }
        };

        let mut notes: Vec<String> = Vec::new();
        // The same refusal facts as `notes`, as named args on the error.
        let mut facts: Vec<(&'static str, String)> = Vec::new();
        for class in candidates {
            let Some(runtime) = self.runtimes.get_mut(&class) else {
                notes.push(format!("{class}: no runtime registered"));
                facts.push(("unregistered_class", class.to_string()));
                continue;
            };
            let snapshot = match runtime.discover() {
                Ok(snapshot) => snapshot,
                Err(error) => {
                    notes.push(format!("{class}: discovery failed ({error})"));
                    facts.push(("discovery_failed_class", class.to_string()));
                    continue;
                }
            };
            // Healthy devices in ascending ordinal (the snapshot's order).
            let healthy: Vec<&DeviceDiscoveryEntry> = snapshot
                .devices()
                .values()
                .filter(|entry| matches!(entry.health, DeviceHealth::Healthy))
                .collect();
            let Some(&entry) = healthy.first() else {
                let degraded = degraded_entries(&snapshot);
                notes.push(no_healthy_device_note(class, &degraded));
                facts.push(("no_healthy_device_class", class.to_string()));
                for (identity, reason) in degraded {
                    facts.push(("degraded_device", identity));
                    facts.push(("degraded_reason", reason));
                }
                continue;
            };
            let count = u64::from(partitions.get());
            if physical && (healthy.len() as u64) < count {
                // Explicit class only, so no other candidate could admit.
                return Err(HostError::invalid_args(format!(
                    "{partitions} partitions were requested on the {class} device class, \
                     one per physical device, but only {} healthy device(s) were discovered",
                    healthy.len()
                ))
                .with_arg("partitions", partitions.to_string())
                .with_arg("healthy_devices", healthy.len().to_string()));
            }
            // One entry per partition: its own device when spanning physical
            // devices, else the one lowest-ordinal healthy entry.
            let selected: Vec<&DeviceDiscoveryEntry> = if physical {
                healthy
                    .iter()
                    .copied()
                    .take(partitions.get() as usize)
                    .collect()
            } else {
                vec![entry]
            };

            let mut budgets = Vec::with_capacity(selected.len());
            for device in &selected {
                let budget = match resolve_budget(
                    request,
                    &device.memory,
                    device.capabilities.unified_memory,
                ) {
                    Ok(bytes) => MemoryBudget::new(bytes),
                    Err(refusal) => {
                        return Err(HostError::device_budget_exceeded(
                            refusal.requested_bytes,
                            refusal.ceiling_bytes,
                        ));
                    }
                };
                // Each device (the whole logical device when not spanning
                // physical devices) is admitted against the policy limit
                // first; shared partitions then split the admitted budget.
                if let Some(limit) = self.admission_limit
                    && budget.bytes() > limit.get()
                {
                    return Err(HostError::device_budget_exceeded(
                        budget.bytes(),
                        limit.get(),
                    ));
                }
                budgets.push(budget);
            }
            let cpu_workers = if class == DeviceClass::Cpu {
                let Some(workers) = workers
                    .or_else(|| NonZeroU32::new(entry.capabilities.max_threads_per_workgroup))
                else {
                    return Err(HostError::invalid_args(
                        "the cpu discovery entry reports zero workers and none were requested",
                    ));
                };
                Some(workers)
            } else {
                None
            };
            let mut admitted = Vec::with_capacity(usize::try_from(count).unwrap_or(1));
            for index in 0..count {
                // A physical partition takes its own device and its own whole
                // budget; a shared one takes an even share of the single
                // device's.
                let (device, share) = if physical {
                    let position = usize::try_from(index).unwrap_or(usize::MAX);
                    (selected[position], budgets[position])
                } else {
                    (
                        entry,
                        MemoryBudget::new(even_share(budgets[0].bytes(), index, count)),
                    )
                };
                let binding = match cpu_workers {
                    Some(workers) => DeviceBinding::CpuWorkers {
                        device: device.identity.clone(),
                        workers: core_set(workers, index, count),
                    },
                    None => DeviceBinding::Physical(device.identity.clone()),
                };
                let partition_id = VirtualDevicePartitionId::new(self.next_partition_seed);
                self.next_partition_seed = self.next_partition_seed.saturating_add(1);
                let limit = self.effective_limit(share);
                let admitted_device = VirtualDevice::implicit_local(
                    partition_id,
                    class,
                    binding,
                    device.capabilities,
                    share,
                    limit,
                )
                .map_err(|error| match error {
                    crate::partition::AdmissionError::BudgetExceeded {
                        requested_bytes,
                        policy_limit_bytes,
                    } => HostError::device_budget_exceeded(requested_bytes, policy_limit_bytes),
                })?;
                admitted.push(admitted_device);
            }

            // Admission succeeded: hand the runtime over and bind it. A
            // bind failure drops the runtime (fail-closed; unknown state).
            let Some(mut runtime) = self.runtimes.remove(&class) else {
                return Err(HostError::internal(
                    "registered runtime vanished between discovery and admission",
                ));
            };
            runtime.open_partitions(&admitted)?;
            let mut admitted = admitted.into_iter();
            let Some(device) = admitted.next() else {
                return Err(HostError::internal("admission minted no partition"));
            };
            return Ok(OpenedDevice {
                snapshot,
                device,
                spanned: admitted.collect(),
                runtime,
            });
        }

        Err(no_admitted_error(selection, &notes, facts))
    }

    fn effective_limit(&self, budget: MemoryBudget) -> SafePhysicalLimit {
        self.admission_limit
            .unwrap_or(SafePhysicalLimit::new(budget.bytes()))
    }
}

/// Share `index` of `total` split over `count` parts: contiguous-even, the
/// first `total % count` shares taking one more, so the shares sum to
/// `total`.
fn even_share(total: u64, index: u64, count: u64) -> u64 {
    let count = count.max(1);
    total / count + u64::from(index < total % count)
}

/// The core set of partition `index` of `count` over `workers` workers:
/// its [`even_share`], never fewer than one worker.
fn core_set(workers: NonZeroU32, index: u64, count: u64) -> NonZeroU32 {
    let share = even_share(u64::from(workers.get()), index, count);
    u32::try_from(share)
        .ok()
        .and_then(NonZeroU32::new)
        .unwrap_or(NonZeroU32::MIN)
}

/// The fail-closed error for a selection that admitted no device. The short
/// message names what was selected: `auto` leads with the cpu selection hint,
/// while an explicit class names that class as the failed selection. Neither
/// implies a fallback. The refusal notes stay out of the short message and
/// become named `refusal_note` args, as does every collected refusal fact.
fn no_admitted_error(
    selection: DeviceSelection,
    notes: &[String],
    facts: Vec<(&'static str, String)>,
) -> HostError {
    let (message, explicit_class) = match selection {
        DeviceSelection::Auto => (
            "`--device cpu` selects the cpu device class; `auto` admitted zero GPU \
             devices and fails closed rather than falling back"
                .to_owned(),
            DeviceClass::Cpu,
        ),
        DeviceSelection::Class(class) => (
            format!(
                "`--device {class}` was explicitly selected; no {class} device was \
                 admitted, and selection fails closed rather than falling back"
            ),
            class,
        ),
    };
    let error = HostError::device_none_admitted(message)
        .with_arg("explicit_class", explicit_class.to_string())
        .with_arg("explicit_selection", format!("--device {explicit_class}"));
    let error = notes.iter().fold(error, |error, note| {
        error.with_arg("refusal_note", note.clone())
    });
    facts
        .into_iter()
        .fold(error, |error, (name, value)| error.with_arg(name, value))
}

/// Every degraded entry of the sample as `(identity, reason)`.
fn degraded_entries(snapshot: &DeviceDiscoverySnapshot) -> Vec<(String, String)> {
    snapshot
        .devices()
        .values()
        .filter_map(|entry| match &entry.health {
            DeviceHealth::Degraded(reason) => Some((entry.identity.to_string(), reason.clone())),
            DeviceHealth::Healthy => None,
        })
        .collect()
}

/// Refusal note for a sample with no admissible device: a `Degraded` entry
/// is never admitted, and the refusal names every degraded entry's missing
/// fact (identity + reason), so an unprobeable device is refused loudly,
/// never described with zeros.
fn no_healthy_device_note(class: DeviceClass, degraded: &[(String, String)]) -> String {
    if degraded.is_empty() {
        format!("{class}: no device in the discovery sample")
    } else {
        let degraded: Vec<String> = degraded
            .iter()
            .map(|(identity, reason)| format!("{identity}: {reason}"))
            .collect();
        format!(
            "{class}: no healthy device in the discovery sample \
             (degraded: {})",
            degraded.join("; ")
        )
    }
}

#[cfg(test)]
#[path = "registry_test.rs"]
mod tests;
