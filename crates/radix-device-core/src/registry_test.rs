//! Registry tests: selection, discovery, and implicit local admission over
//! the in-crate fake runtime — fail-closed selection (invariant 2), the
//! policy-gated one-budget admission (invariant 3), lowest-ordinal healthy
//! admission with an explicit identity (rule 16), and the one-partition
//! handover (rule 18).

use crate::backend::{DeviceBackend, DeviceClass};
use crate::device_identity::{DeviceOrdinal, PhysicalDeviceId};
use crate::discovery::{DeviceDiscoveryEntry, DeviceDiscoverySnapshot, DeviceHealth};
use crate::error::HostError;
use crate::fake_runtime::{FakeRuntime, budget_snapshot, cpu_snapshot, metal_snapshot};
use crate::partition::{DeviceBinding, MemoryBudget, SafePhysicalLimit};
use crate::policy::BudgetRequest;
use crate::registry::{DeviceRegistry, DeviceSelection};
use crate::session::DeviceSession;
use std::num::NonZeroU32;

/// `OpenedDevice` is not `Debug` (it owns the runtime), so `expect_err`
/// cannot be used; assert the failure by hand.
fn open_err(
    registry: &mut DeviceRegistry,
    selection: DeviceSelection,
    request: BudgetRequest,
    why: &str,
) -> HostError {
    let Err(error) = registry.open(selection, request) else {
        panic!("expected open to fail: {why}");
    };
    error
}

fn degraded_snapshot(snapshot: DeviceDiscoverySnapshot, reason: &str) -> DeviceDiscoverySnapshot {
    let degraded: Vec<DeviceDiscoveryEntry> = snapshot
        .devices()
        .values()
        .map(|entry| {
            let mut degraded = entry.clone();
            degraded.health = DeviceHealth::Degraded(reason.to_owned());
            degraded
        })
        .collect();
    DeviceDiscoverySnapshot::from_enumerated(2_000, degraded)
}

fn degraded_metal_snapshot(identity: &str) -> DeviceDiscoverySnapshot {
    degraded_snapshot(metal_snapshot(identity), "thermally throttled")
}

/// Two healthy devices at ordinals 1 and 0: `auto` admits the
/// **lowest-ordinal healthy** device and hands the identity through — an
/// explicit identity, never `devices.remove(0)` (rule 16).
#[test]
fn auto_admits_the_lowest_ordinal_healthy_device() {
    let healthy_high = {
        let mut entry = metal_snapshot("metal-high")
            .devices()
            .values()
            .next()
            .cloned()
            .expect("entry");
        entry.ordinal = DeviceOrdinal::new(1);
        entry
    };
    let healthy_low = {
        let mut entry = metal_snapshot("metal-low")
            .devices()
            .values()
            .next()
            .cloned()
            .expect("entry");
        entry.ordinal = DeviceOrdinal::new(0);
        entry
    };
    let snapshot = DeviceDiscoverySnapshot::from_enumerated(3_000, [healthy_high, healthy_low]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(DeviceBackend::Metal, snapshot)));

    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(1_024))
        .expect("auto admits the healthy device");

    // The admitted binding is the lowest-ordinal healthy identity.
    assert_eq!(
        opened.device.bound_device(),
        Some(&PhysicalDeviceId::metal("metal-low"))
    );
    assert_eq!(
        opened.device.binding(),
        &DeviceBinding::Physical(PhysicalDeviceId::metal("metal-low"))
    );

    // One logical device, one partition (rule 18); budget carried.
    assert_eq!(opened.device.partition_id().get(), 1);
    assert_eq!(
        opened.device.class(),
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert_eq!(opened.device.budget(), MemoryBudget::new(1_024));
    assert!(opened.device.is_active());

    // The runtime handed over is the bound one and reports its class.
    assert_eq!(
        opened.runtime.class(),
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert_eq!(opened.device.workers(), None);
    assert!(matches!(
        opened.device.binding(),
        DeviceBinding::Physical(_)
    ));
    assert_eq!(opened.runtime.stats().live_buffers, 0);

    // The snapshot rides along (the discovery receipt source).
    assert_eq!(opened.snapshot.devices().len(), 2);
}

/// `auto` with zero registered runtimes fails closed with a diagnostic
/// naming the CPU device class (invariant 2) — never a silent CPU
/// fallback.
#[test]
fn auto_with_zero_registered_runtimes_fails_closed_naming_cpu() {
    let mut registry = DeviceRegistry::new();
    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(64),
        "nothing is registered",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("explicit_class", "cpu"),
        "the diagnostic must name the cpu device class: {error}"
    );
}

/// `auto` over runtimes whose discovery sample has no healthy device fails
/// closed the same way.
#[test]
fn auto_with_no_healthy_devices_fails_closed_naming_cpu() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        degraded_metal_snapshot("metal-degraded"),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(64),
        "no healthy device",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "refusal_note" && value.contains("thermally throttled")),
        "the refusal detail is a named arg: {error}"
    );
    assert!(error.has_arg("explicit_class", "cpu"));
    assert!(
        error.has_arg("no_healthy_device_class", "metal"),
        "the probe note names the backend: {error}"
    );
}

/// A `Degraded` entry is never admitted — with zero or unknown capability
/// and memory facts the registry cannot describe the device it would bind —
/// and the refusal names the missing fact: the degraded entry's identity
/// and reason (the enumeration-gap rule; the reason is whatever the probe
/// could not read, e.g. "capability and memory facts are not probed").
#[test]
fn degraded_entries_are_refused_and_the_missing_fact_is_named() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        degraded_metal_snapshot("metal-gap"),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
        BudgetRequest::Declared(64),
        "a degraded device must not admit",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("degraded_device", "metal:metal-gap"),
        "the refusal names the degraded identity: {error}"
    );
    assert!(
        error.has_arg("degraded_reason", "thermally throttled"),
        "the refusal names the degraded reason (the missing fact): {error}"
    );
    assert!(
        error.has_arg("explicit_class", "metal")
            && error.has_arg("explicit_selection", "--device metal"),
        "an explicit selection names itself, not the cpu hint: {error}"
    );
}

/// An explicit GPU whose discovery fails names itself as the failed
/// selection, not `auto`, and still fails closed (invariant 2).
#[test]
fn explicit_backend_discovery_failure_names_the_selected_class() {
    let mut runtime = FakeRuntime::new(
        DeviceClass::Backend(DeviceBackend::Metal),
        metal_snapshot("metal-unprobeable"),
    );
    runtime.fail_discovery = true;
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));

    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
        BudgetRequest::Declared(64),
        "discovery failed for the selected backend",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("discovery_failed_class", "metal"),
        "the refusal names the failed discovery: {error}"
    );
    assert!(
        error.has_arg("explicit_class", "metal")
            && error.has_arg("explicit_selection", "--device metal"),
        "the explicit selection names itself: {error}"
    );
}

/// An explicitly selected CPU whose discovery sample has no healthy device
/// names the cpu selection that failed, not a suggestion to select it, and
/// never mentions auto.
#[test]
fn explicit_cpu_with_no_healthy_devices_names_the_selected_class() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        degraded_snapshot(cpu_snapshot("cpu-0", 8), "unprobeable"),
    )));

    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(64),
        "the explicitly selected cpu has no healthy device",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("no_healthy_device_class", "cpu"),
        "the refusal names the cpu discovery sample: {error}"
    );
    assert!(
        error.has_arg("explicit_class", "cpu")
            && error.has_arg("explicit_selection", "--device cpu"),
        "the explicit cpu selection names itself: {error}"
    );
}

/// An explicitly selected CPU whose discovery fails names the cpu selection
/// that failed, not `auto`, and never implies a fallback.
#[test]
fn explicit_cpu_discovery_failure_names_the_selected_class() {
    let mut runtime = FakeRuntime::new(DeviceClass::Cpu, cpu_snapshot("cpu-0", 8));
    runtime.fail_discovery = true;
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));

    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(64),
        "discovery failed for the selected cpu",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("discovery_failed_class", "cpu"),
        "the refusal names the failed discovery: {error}"
    );
    assert!(
        error.has_arg("explicit_class", "cpu")
            && error.has_arg("explicit_selection", "--device cpu"),
        "the explicit cpu selection names itself: {error}"
    );
}

/// An explicit backend with no registered runtime fails closed — an
/// explicit backend never silently falls back to another backend or CPU
/// (invariant 2).
#[test]
fn explicit_backend_without_a_registered_runtime_fails_closed() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));

    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Cuda)),
        BudgetRequest::Declared(64),
        "cuda is not registered",
    );
    assert_eq!(error.code, "E_DEVICE_UNAVAILABLE");
    assert!(error.has_arg("device_class", "cuda"));

    // No fallback happened: the metal runtime is still registered and the
    // explicit metal selection still opens.
    registry
        .open(
            DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
            BudgetRequest::Declared(64),
        )
        .expect("the registered backend still opens explicitly");
}

/// An explicit CPU selection with no CPU runtime registered fails closed by
/// name — like any unregistered class, never a fallback to the metal
/// runtime that is registered.
#[test]
fn explicit_cpu_class_without_a_registered_runtime_fails_closed() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(64),
        "no cpu runtime is registered",
    );
    assert_eq!(error.code, "E_DEVICE_UNAVAILABLE");
    assert!(error.has_arg("device_class", "cpu"));
}

/// An explicit GPU selection with only a CPU runtime registered fails
/// closed naming the GPU class; the CPU runtime is not substituted.
#[test]
fn explicit_metal_with_only_cpu_registered_fails_closed() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
        BudgetRequest::Declared(64),
        "metal is not registered",
    );
    assert_eq!(error.code, "E_DEVICE_UNAVAILABLE");
    assert!(error.has_arg("device_class", "metal"));
}

/// `auto` considers GPU backends only (rule 16.4): with only a CPU runtime
/// registered it fails closed, names the cpu device class and the explicit
/// `--device cpu` choice, and leaves the CPU runtime registered.
#[test]
fn auto_with_only_cpu_registered_fails_closed_naming_device_cpu() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(64),
        "auto never selects the cpu class",
    );
    assert_eq!(error.code, "E_DEVICE_NONE_ADMITTED");
    assert!(
        error.has_arg("explicit_selection", "--device cpu"),
        "the diagnostic names the explicit cpu choice: {error}"
    );

    // Nothing was consumed: the explicit selection still opens.
    registry
        .open(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(64),
        )
        .expect("the cpu runtime is still registered");
}

/// The CPU class round trip: a registry holding a CPU runtime admits
/// `Class(Cpu)` as one partition bound to the host CPU package with the
/// requested worker count, identity carries no worker count, and the
/// runtime handed over reports the cpu class.
#[test]
fn explicit_cpu_class_admits_one_partition_with_n_workers() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let opened = registry
        .open_workers(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1_024),
            NonZeroU32::new(4),
        )
        .expect("the registered cpu class admits explicitly");

    assert_eq!(opened.device.class(), DeviceClass::Cpu);
    assert_eq!(opened.device.workers(), NonZeroU32::new(4));
    assert_eq!(opened.device.partition_id().get(), 1);
    assert_eq!(opened.device.budget(), MemoryBudget::new(1_024));
    assert_eq!(opened.runtime.class(), DeviceClass::Cpu);
    let identity = PhysicalDeviceId::cpu("cpu-0");
    assert_eq!(opened.device.bound_device(), Some(&identity));
    assert_eq!(identity.class(), DeviceClass::Cpu);
    assert_eq!(
        opened.device.binding(),
        &DeviceBinding::CpuWorkers {
            device: identity,
            workers: NonZeroU32::new(4).unwrap(),
        }
    );
}

/// Without a worker request the CPU partition takes the discovered cap.
#[test]
fn cpu_class_defaults_to_the_discovered_worker_cap() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let opened = registry
        .open(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(64),
        )
        .expect("admits");
    assert_eq!(opened.device.workers(), NonZeroU32::new(8));
}

/// A worker count belongs to the explicit CPU class only: a GPU or `auto`
/// selection that carries one is rejected before any discovery.
#[test]
fn worker_request_outside_the_cpu_class_is_rejected() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    for selection in [
        DeviceSelection::Auto,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
    ] {
        let Err(error) =
            registry.open_workers(selection, BudgetRequest::Declared(64), NonZeroU32::new(2))
        else {
            panic!("a worker request on {selection:?} must be rejected");
        };
        assert_eq!(error.code, "E_INVALID_ARGS");
    }
    registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(64))
        .expect("the metal runtime stays registered");
}

/// The selection vocabulary parses both surfaces.
#[test]
fn selection_spellings_parse() {
    assert_eq!(
        DeviceSelection::from_spelling("auto"),
        Some(DeviceSelection::Auto)
    );
    assert_eq!(
        DeviceSelection::from_spelling("cpu"),
        Some(DeviceSelection::Class(DeviceClass::Cpu))
    );
    assert_eq!(
        DeviceSelection::from_spelling("metal"),
        Some(DeviceSelection::Class(DeviceClass::Backend(
            DeviceBackend::Metal
        )))
    );
    assert_eq!(DeviceSelection::from_spelling("sycl"), None);
}

/// A budget over the declared admission policy is rejected at open —
/// deterministic fail-closed, before any allocation, with the runtime
/// retained for a retry (invariant 3's admission edge).
#[test]
fn budget_over_policy_limit_is_rejected_and_the_runtime_is_retained() {
    let mut registry = DeviceRegistry::with_admission_limit(SafePhysicalLimit::new(1_000));
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));

    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(2_000),
        "budget exceeds the policy",
    );
    assert_eq!(error.code, "E_DEVICE_BUDGET_EXCEEDED");
    assert!(error.has_arg("requested_bytes", "2000"));
    assert!(error.has_arg("policy_limit_bytes", "1000"));

    // The runtime stayed registered: a retry within the policy admits.
    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(1_000))
        .expect("admits at the policy boundary");
    assert_eq!(opened.device.budget(), MemoryBudget::new(1_000));
    assert_eq!(
        opened.device.safe_physical_limit(),
        SafePhysicalLimit::new(1_000)
    );
}

/// A declared budget above the admitted device's reported total is refused
/// before any allocation: the report total is the ceiling, and the refusal
/// names both bytes counts.
#[test]
fn declared_budget_over_the_device_report_is_refused() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(u64::MAX / 2),
        "declared budget exceeds the device report",
    );
    assert_eq!(error.code, "E_DEVICE_BUDGET_EXCEEDED");
    assert!(error.has_arg("requested_bytes", &(u64::MAX / 2).to_string()));
    assert!(error.has_arg("policy_limit_bytes", "36123000000"));
}

/// A derived request takes the device's own policy budget: the fake Metal
/// device is unified with no availability report, so it admits 3/4 of the
/// reported total and no caller constant takes part.
#[test]
fn derived_request_admits_at_the_devices_policy_budget() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Derived)
        .expect("a derived request is always admitted");
    assert_eq!(opened.device.budget(), MemoryBudget::new(27_092_250_000));
    assert_eq!(
        opened.device.safe_physical_limit(),
        SafePhysicalLimit::new(27_092_250_000)
    );
}

/// A derived budget over a discrete device admits allocations below it and
/// at it (equal is admitted), refuses the byte above with a recoverable OOM
/// naming both counts, and a release reopens the accounting while leaving
/// the high-water mark at the peak.
#[test]
fn derived_budget_admits_below_equal_and_refuses_above_then_release_reopens() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        budget_snapshot("registry-budget", 1_000),
    )));
    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Derived)
        .expect("the discrete device admits a derived budget");
    // 1_000 / 10 * 9: the discrete arm's 10 % reserve, from discovery facts.
    assert_eq!(opened.device.budget().bytes(), 900);

    let mut session = DeviceSession::from_opened(opened).expect("physical identity");
    session.alloc(899).expect("below the budget");
    let filling = session
        .alloc(1)
        .expect("the running total equals the budget");
    let stats = session.stats();
    assert_eq!(stats.allocated_bytes, 900);
    assert_eq!(stats.peak_allocated_bytes, 900);

    let Err(error) = session.alloc(1) else {
        panic!("one byte above the budget must be refused");
    };
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    assert!(error.has_arg("requested_bytes", "1"));
    assert!(error.has_arg("budget_bytes", "900"));
    assert!(
        error.is_recoverable(),
        "an over-budget allocation is recoverable: {error}"
    );

    session
        .release(filling)
        .expect("release the filling handle");
    let stats = session.stats();
    assert_eq!(stats.allocated_bytes, 899);
    assert_eq!(
        stats.peak_allocated_bytes, 900,
        "a release never lowers the high-water mark"
    );
    session.alloc(1).expect("the release reopens one byte");
}

/// A bind failure at handover fails closed and drops the runtime: its state
/// is unknown, so a retry needs a fresh registration.
#[test]
fn open_partition_failure_fails_closed_and_drops_the_runtime() {
    let mut registry = DeviceRegistry::new();
    let mut fake = FakeRuntime::new(DeviceBackend::Metal, metal_snapshot("registry-1"));
    fake.fail_open_partition = true;
    registry.register(Box::new(fake));

    let error = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(64),
        "forced bind failure propagates",
    );
    assert_eq!(error.code, "E_INTERNAL");

    // The runtime was dropped, not returned to the pool: a second open has
    // nothing to admit from.
    let second = open_err(
        &mut registry,
        DeviceSelection::Auto,
        BudgetRequest::Declared(64),
        "the failed runtime is gone",
    );
    assert_eq!(second.code, "E_DEVICE_NONE_ADMITTED");
}

/// Registration replaces by backend and hands the displaced runtime back.
#[test]
fn register_replaces_by_backend() {
    let mut registry = DeviceRegistry::new();
    assert!(
        registry
            .register(Box::new(FakeRuntime::new(
                DeviceBackend::Metal,
                metal_snapshot("registry-1")
            )))
            .is_none()
    );
    let displaced = registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-2"),
    )));
    let displaced = displaced.expect("the first metal runtime is displaced");
    // The displaced runtime still answers its backend.
    assert_eq!(
        displaced.class(),
        DeviceClass::Backend(DeviceBackend::Metal)
    );

    // The replacement is live: admission binds registry-2.
    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(64))
        .expect("opens the replacement");
    assert_eq!(
        opened.device.bound_device(),
        Some(&PhysicalDeviceId::metal("registry-2"))
    );
}

/// Registry default and new agree (partition seeds start at 1).
#[test]
fn registry_default_matches_new() {
    let mut by_default = DeviceRegistry::default();
    by_default.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    let opened = by_default
        .open(DeviceSelection::Auto, BudgetRequest::Declared(64))
        .expect("default registry opens");
    assert_eq!(opened.device.partition_id().get(), 1);
}

fn open_cpu_partitioned(
    workers: u32,
    partitions: u32,
    budget: u64,
) -> crate::registry::OpenedDevice {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let Ok(opened) = registry.open_partitioned(
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(budget),
        NonZeroU32::new(workers),
        NonZeroU32::new(partitions).expect("nonzero"),
    ) else {
        panic!("the cpu class spans {partitions} partitions");
    };
    opened
}

/// One logical CPU device over three partitions (rule 18): distinct
/// partition ids in order, every partition bound to the one host CPU
/// package, core sets that sum to the worker request (remainder first), and
/// budget shares that sum to the admitted budget.
#[test]
fn cpu_class_spans_n_partitions_with_core_sets_and_budget_shares() {
    let opened = open_cpu_partitioned(7, 3, 1_000);
    let partitions: Vec<_> = opened.partitions().collect();
    assert_eq!(opened.partition_count(), 3);
    assert_eq!(partitions.len(), 3);
    let ids: Vec<u64> = partitions.iter().map(|p| p.partition_id().get()).collect();
    assert_eq!(ids, [1, 2, 3]);
    let workers: Vec<u32> = partitions
        .iter()
        .map(|p| p.workers().expect("cpu core set").get())
        .collect();
    assert_eq!(workers, [3, 2, 2]);
    let shares: Vec<u64> = partitions.iter().map(|p| p.budget().bytes()).collect();
    assert_eq!(shares, [334, 333, 333]);
    assert_eq!(opened.budget_bytes(), 1_000);
    let identity = PhysicalDeviceId::cpu("cpu-0");
    for partition in &partitions {
        assert_eq!(partition.class(), DeviceClass::Cpu);
        assert_eq!(partition.bound_device(), Some(&identity));
        assert!(partition.is_active());
    }
    assert_eq!(opened.runtime.class(), DeviceClass::Cpu);
}

/// One partition is exactly the one-partition open: the whole worker set,
/// the whole budget, nothing spanned.
#[test]
fn one_cpu_partition_is_the_unspanned_device() {
    let opened = open_cpu_partitioned(4, 1, 1_024);
    assert!(opened.spanned.is_empty());
    assert_eq!(opened.partition_count(), 1);
    assert_eq!(opened.device.workers(), NonZeroU32::new(4));
    assert_eq!(opened.device.budget(), MemoryBudget::new(1_024));
    assert_eq!(opened.device.partition_id().get(), 1);
}

/// More partitions than workers: every core set keeps one worker.
#[test]
fn more_partitions_than_workers_gives_one_worker_each() {
    let opened = open_cpu_partitioned(2, 3, 9);
    let workers: Vec<u32> = opened
        .partitions()
        .map(|p| p.workers().expect("core set").get())
        .collect();
    assert_eq!(workers, [1, 1, 1]);
    assert_eq!(opened.budget_bytes(), 9);
}

/// Spanning is the explicit CPU class only: `auto` and an explicit GPU
/// class with more than one partition are refused before discovery, and the
/// runtime stays registered.
#[test]
fn more_than_one_partition_outside_the_cpu_class_is_rejected() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(FakeRuntime::new(
        DeviceBackend::Metal,
        metal_snapshot("registry-1"),
    )));
    for selection in [
        DeviceSelection::Auto,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
    ] {
        let Err(error) = registry.open_partitioned(
            selection,
            BudgetRequest::Declared(64),
            None,
            NonZeroU32::new(2).expect("nonzero"),
        ) else {
            panic!("two partitions on {selection:?} must be rejected");
        };
        assert_eq!(error.code, "E_INVALID_ARGS");
        assert!(error.has_arg("partitions", "2"), "{error:?}");
    }
    registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(64))
        .expect("the metal runtime stays registered");
}

/// The admission policy limit binds the whole logical device, not a share.
#[test]
fn spanned_budget_is_admitted_against_the_policy_limit_as_a_whole() {
    let mut registry = DeviceRegistry::with_admission_limit(SafePhysicalLimit::new(500));
    registry.register(Box::new(FakeRuntime::new(
        DeviceClass::Cpu,
        cpu_snapshot("cpu-0", 8),
    )));
    let Err(error) = registry.open_partitioned(
        DeviceSelection::Class(DeviceClass::Cpu),
        BudgetRequest::Declared(900),
        NonZeroU32::new(4),
        NonZeroU32::new(3).expect("nonzero"),
    ) else {
        panic!("900 bytes over a 500 byte limit must be refused");
    };
    assert_eq!(error.code, "E_DEVICE_BUDGET_EXCEEDED");
}

/// A discovery sample of discrete CUDA devices, one per `(ordinal, uuid,
/// api_total_bytes, healthy)` row, in the order given.
fn cuda_snapshot(devices: &[(u32, &str, u64, bool)]) -> DeviceDiscoverySnapshot {
    let entries: Vec<DeviceDiscoveryEntry> = devices
        .iter()
        .map(|&(ordinal, uuid, total, healthy)| {
            let mut entry = budget_snapshot(uuid, total)
                .devices()
                .values()
                .next()
                .cloned()
                .expect("entry");
            entry.ordinal = DeviceOrdinal::new(ordinal);
            entry.identity = PhysicalDeviceId::cuda(uuid, None);
            if !healthy {
                entry.health = DeviceHealth::Degraded("fell off the bus".to_owned());
            }
            entry
        })
        .collect();
    DeviceDiscoverySnapshot::from_enumerated(4_000, entries)
}

fn physical_spanning_registry(snapshot: DeviceDiscoverySnapshot) -> DeviceRegistry {
    let mut runtime = FakeRuntime::new(DeviceBackend::Cuda, snapshot);
    runtime.spans_physical = true;
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    registry
}

fn open_cuda(
    registry: &mut DeviceRegistry,
    partitions: u32,
) -> Result<crate::registry::OpenedDevice, HostError> {
    registry.open_partitioned(
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Cuda)),
        BudgetRequest::Derived,
        None,
        NonZeroU32::new(partitions).expect("nonzero"),
    )
}

/// Two partitions on a runtime that spans physical devices bind ordinal 0 and
/// ordinal 1, each with the budget derived from its own device's memory, not
/// an even share of one.
#[test]
fn physical_spanning_binds_each_partition_to_its_own_device_and_budget() {
    // Listed out of order: admission follows the ordinal, not the listing.
    let mut registry = physical_spanning_registry(cuda_snapshot(&[
        (1, "uuid-b", 20_000, true),
        (0, "uuid-a", 10_000, true),
    ]));
    let Ok(opened) = open_cuda(&mut registry, 2) else {
        panic!("two partitions on two healthy devices must admit");
    };
    assert_eq!(opened.partition_count(), 2);
    let partitions: Vec<_> = opened.partitions().collect();
    assert_eq!(
        partitions[0].bound_device(),
        Some(&PhysicalDeviceId::cuda("uuid-a", None))
    );
    assert_eq!(
        partitions[1].bound_device(),
        Some(&PhysicalDeviceId::cuda("uuid-b", None))
    );
    assert_eq!(partitions[0].budget(), MemoryBudget::new(9_000));
    assert_eq!(partitions[1].budget(), MemoryBudget::new(18_000));
    // Owned slabs spread a working set over the partitions, so the logical
    // capacity is the 27,000 sum; a replica is still bounded by the smaller
    // device's budget.
    assert_eq!(opened.budget_bytes(), 27_000);
    assert_eq!(opened.min_budget_bytes(), 9_000);
    assert_eq!(opened.snapshot.devices().len(), 2);
}

/// Count-only admission selects only the lowest healthy ordinals even when
/// more devices are available than requested.
#[test]
fn physical_spanning_two_partition_count_ignores_extra_devices() {
    let mut registry = physical_spanning_registry(cuda_snapshot(&[
        (3, "uuid-d", 40_000, true),
        (1, "uuid-b", 20_000, false),
        (2, "uuid-c", 30_000, true),
        (0, "uuid-a", 10_000, true),
    ]));
    let opened = open_cuda(&mut registry, 2).expect("two healthy devices");
    let partitions: Vec<_> = opened.partitions().collect();
    assert_eq!(partitions.len(), 2);
    assert_eq!(
        partitions[0].bound_device(),
        Some(&PhysicalDeviceId::cuda("uuid-a", None))
    );
    assert_eq!(
        partitions[1].bound_device(),
        Some(&PhysicalDeviceId::cuda("uuid-c", None))
    );
    assert_eq!(partitions[0].budget(), MemoryBudget::new(9_000));
    assert_eq!(partitions[1].budget(), MemoryBudget::new(27_000));
    assert_eq!(opened.budget_bytes(), 36_000);
}

/// Four-way admission selects healthy devices by ordinal, regardless of discovery order.
#[test]
fn physical_spanning_four_partition_count_selects_healthy_ordinals() {
    let mut registry = physical_spanning_registry(cuda_snapshot(&[
        (4, "uuid-e", 50_000, true),
        (2, "uuid-c", 30_000, true),
        (0, "uuid-a", 10_000, true),
        (1, "uuid-b", 20_000, false),
        (3, "uuid-d", 40_000, true),
    ]));
    let opened = open_cuda(&mut registry, 4).expect("four healthy devices");
    let partitions: Vec<_> = opened.partitions().collect();
    assert_eq!(partitions.len(), 4);
    for (partition, (uuid, budget)) in partitions.iter().zip([
        ("uuid-a", 9_000),
        ("uuid-c", 27_000),
        ("uuid-d", 36_000),
        ("uuid-e", 45_000),
    ]) {
        assert_eq!(
            partition.bound_device(),
            Some(&PhysicalDeviceId::cuda(uuid, None))
        );
        assert_eq!(partition.budget(), MemoryBudget::new(budget));
    }
    assert_eq!(opened.budget_bytes(), 117_000);
}

/// More partitions than healthy devices fails closed naming both numbers, a
/// degraded device does not count, and the refusal leaves the runtime
/// registered.
#[test]
fn physical_spanning_refuses_more_partitions_than_healthy_devices() {
    let mut registry = physical_spanning_registry(cuda_snapshot(&[
        (0, "uuid-a", 10_000, true),
        (1, "uuid-b", 10_000, true),
        (2, "uuid-c", 10_000, false),
    ]));
    let Err(error) = open_cuda(&mut registry, 3) else {
        panic!("three partitions on two healthy devices must be refused");
    };
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(error.has_arg("partitions", "3"), "{error:?}");
    assert!(error.has_arg("healthy_devices", "2"), "{error:?}");
    assert!(error.to_string().contains('3') && error.to_string().contains('2'));
    open_cuda(&mut registry, 2).expect("the runtime stays registered");
}

/// One partition on a physical-spanning runtime is today's admission: the
/// lowest-ordinal healthy device with the whole derived budget, nothing
/// spanned.
#[test]
fn physical_spanning_at_one_partition_is_the_single_device_admission() {
    let mut registry = physical_spanning_registry(cuda_snapshot(&[
        (1, "uuid-b", 20_000, true),
        (0, "uuid-a", 10_000, true),
    ]));
    let Ok(opened) = open_cuda(&mut registry, 1) else {
        panic!("one partition admits");
    };
    assert!(opened.spanned.is_empty());
    assert_eq!(
        opened.device.bound_device(),
        Some(&PhysicalDeviceId::cuda("uuid-a", None))
    );
    assert_eq!(opened.device.budget(), MemoryBudget::new(9_000));
}

/// The admission policy limit binds each physical device's budget.
#[test]
fn physical_spanning_admits_each_device_against_the_policy_limit() {
    let mut runtime = FakeRuntime::new(
        DeviceBackend::Cuda,
        cuda_snapshot(&[(0, "uuid-a", 10_000, true), (1, "uuid-b", 20_000, true)]),
    );
    runtime.spans_physical = true;
    let mut registry = DeviceRegistry::with_admission_limit(SafePhysicalLimit::new(10_000));
    registry.register(Box::new(runtime));
    let Err(error) = open_cuda(&mut registry, 2) else {
        panic!("device 1's 18000 byte budget is over the 10000 byte limit");
    };
    assert_eq!(error.code, "E_DEVICE_BUDGET_EXCEEDED");
}
