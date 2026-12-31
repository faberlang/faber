//! Seam tests for the faber device seam (gpu-reset C1-e): the one
//! device-admission policy (N1.1 auto rule + N1.4 table re-expressed over
//! `DeviceRegistry::open`), the structured diagnostic mapping, and the
//! discovery receipts. All admission tests use an injected fake
//! `DeviceRuntime` — no real hardware (C1-f owns the physical proofs).

use super::*;
use crate::test_support::diagnostic_has_arg;
use radix::module::diagnostics::DiagnosticId;
use radix_device_core::device_handle::DeviceHandle;
use radix_device_core::device_identity::{DeviceHealthGeneration, DeviceOrdinal, PhysicalDeviceId};
use radix_device_core::discovery::{
    ComputeCapability, DeviceCapabilities, DeviceDiscoveryEntry, DeviceDiscoverySnapshot,
    DeviceHealth, DeviceMemory, DtypeSurface, P2pProbeState, ProbeProvenance,
};
use radix_device_core::error::HostResult;
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::policy::BudgetRequest;
use radix_device_core::runtime::{
    Arg, DeviceRuntime, LaunchGeometry, LaunchId, MappedRegion, ModuleId, ModuleSource,
    RuntimeStats,
};

/// Model selection precedence for tests: CLI, then manifest, then `auto`.
///
/// Both inputs are already parsed; `None` means that source stated no choice.
fn effective_device_selection(
    cli_device: Option<DeviceSelection>,
    manifest_device: Option<DeviceSelection>,
) -> DeviceSelection {
    cli_device
        .or(manifest_device)
        .unwrap_or(DeviceSelection::Auto)
}

/// A fake `DeviceRuntime`: one snapshot reported from `discover`, no
/// execution. The seam stops at admission — execution is C2's — so every
/// post-admission trait method fails closed.
struct FakeRuntime {
    backend: DeviceBackend,
    snapshot: DeviceDiscoverySnapshot,
    discover_error: Option<HostError>,
}

impl FakeRuntime {
    fn metal(snapshot: DeviceDiscoverySnapshot) -> Box<Self> {
        Box::new(Self {
            backend: DeviceBackend::Metal,
            snapshot,
            discover_error: None,
        })
    }

    fn metal_failing_discover(error: HostError) -> Box<Self> {
        Box::new(Self {
            backend: DeviceBackend::Metal,
            snapshot: DeviceDiscoverySnapshot::new(
                0,
                std::collections::BTreeMap::new(),
                P2pProbeState::NotAttempted,
            ),
            discover_error: Some(error),
        })
    }
}

fn fake_unsupported() -> HostError {
    HostError::device_unsupported("the seam test fake does not execute (C2 owns execution)")
}

impl DeviceRuntime for FakeRuntime {
    fn class(&self) -> DeviceClass {
        DeviceClass::Backend(self.backend)
    }

    fn discover(&mut self) -> HostResult<DeviceDiscoverySnapshot> {
        if let Some(error) = &self.discover_error {
            return Err(error.clone());
        }
        Ok(self.snapshot.clone())
    }

    fn open_partition(&mut self, _partition: &VirtualDevice) -> HostResult<()> {
        Ok(())
    }

    fn compile(&mut self, _source: &ModuleSource) -> HostResult<ModuleId> {
        Err(fake_unsupported())
    }

    fn alloc(&mut self, _len_bytes: u64) -> HostResult<DeviceHandle> {
        Err(fake_unsupported())
    }

    fn wrap_mapped(&mut self, _region: &MappedRegion) -> HostResult<DeviceHandle> {
        Err(fake_unsupported())
    }

    fn write(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        _bytes: &[u8],
    ) -> HostResult<()> {
        Err(fake_unsupported())
    }

    fn read(
        &mut self,
        _buffer: DeviceHandle,
        _offset_bytes: u64,
        _len_bytes: u64,
    ) -> HostResult<Vec<u8>> {
        Err(fake_unsupported())
    }

    fn launch(
        &mut self,
        _module: ModuleId,
        _entry: &str,
        _args: &[Arg<'_>],
        _geometry: LaunchGeometry,
    ) -> HostResult<LaunchId> {
        Err(fake_unsupported())
    }

    fn sync(&mut self) -> HostResult<()> {
        Err(fake_unsupported())
    }

    fn release(&mut self, _handle: DeviceHandle) -> HostResult<()> {
        Err(fake_unsupported())
    }

    fn stats(&self) -> RuntimeStats {
        RuntimeStats::default()
    }
}

/// One healthy Metal device with a vendor model report.
fn metal_snapshot(model: Option<&str>) -> DeviceDiscoverySnapshot {
    metal_snapshot_with_health(model, DeviceHealth::Healthy, 1 << 20, true, None)
}

fn metal_snapshot_with_memory(total_bytes: u64, unified_memory: bool) -> DeviceDiscoverySnapshot {
    metal_snapshot_with_health(
        None,
        DeviceHealth::Healthy,
        total_bytes,
        unified_memory,
        None,
    )
}

fn metal_snapshot_with_health(
    model: Option<&str>,
    health: DeviceHealth,
    total_bytes: u64,
    unified_memory: bool,
    available_bytes: Option<u64>,
) -> DeviceDiscoverySnapshot {
    let entry = DeviceDiscoveryEntry {
        ordinal: DeviceOrdinal::new(0),
        identity: PhysicalDeviceId::metal("fake-metal-registry-id"),
        device_model: model.map(str::to_owned),
        capabilities: DeviceCapabilities {
            compute_capability: ComputeCapability { major: 1, minor: 0 },
            sm_count: 1,
            dtype_surface: DtypeSurface::empty(),
            max_threads_per_workgroup: 1,
            workgroup_shared_memory_min_bytes: 1,
            workgroup_shared_memory_max_bytes: 1,
            collective_width: 1,
            unified_memory,
        },
        memory: DeviceMemory {
            tool_report_total_mib: None,
            api_total_bytes: total_bytes,
            available_bytes,
        },
        health,
        health_generation: DeviceHealthGeneration::initial(),
        probe_provenance: ProbeProvenance {
            probe: "seam test fake".to_owned(),
            tool_versions: "fake".to_owned(),
        },
    };
    let devices = [(entry.ordinal, entry)].into_iter().collect();
    DeviceDiscoverySnapshot::new(0, devices, P2pProbeState::NotAttempted)
}

fn registry_with_fake_metal(snapshot: DeviceDiscoverySnapshot) -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    registry.register(FakeRuntime::metal(snapshot));
    registry
}

fn budget() -> BudgetRequest {
    BudgetRequest::Declared(1 << 20)
}

// ---------------------------------------------------------------------------
// Memory-budget override parsing and derived admission
// ---------------------------------------------------------------------------

#[test]
fn derived_request_admits_a_budget_above_eight_gib() {
    let snapshot = metal_snapshot_with_memory(12 * 1024 * 1024 * 1024, false);
    let mut registry = registry_with_fake_metal(snapshot);
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Metal,
        true,
        BudgetRequest::Derived,
        CpuDeviceShape::default(),
    )
    .expect("derived budget from reported device memory is admitted")
    .expect("device route opens a partition");
    assert_eq!(opened.device.budget(), MemoryBudget::new(11_596_411_692));
}

#[test]
fn declared_override_above_the_device_report_fails_closed() {
    let snapshot = metal_snapshot_with_memory(12 * 1024 * 1024 * 1024, false);
    let mut registry = registry_with_fake_metal(snapshot);
    let diagnostic = match open_device_selection(
        &mut registry,
        DeviceSelection::Metal,
        true,
        BudgetRequest::Declared(12_884_901_889),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("a declared budget above reported total must fail closed"),
    };
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::DeviceBudgetExceeded)
    );
    assert!(diagnostic_has_arg(
        &diagnostic,
        "policy_limit_bytes",
        "12884901888"
    ));
}

// ---------------------------------------------------------------------------
// N1.1 precedence: CLI flag > manifest > default auto
// ---------------------------------------------------------------------------

#[test]
fn effective_selection_cli_overrides_manifest() {
    let selection =
        effective_device_selection(Some(DeviceSelection::Metal), Some(DeviceSelection::Auto));
    assert_eq!(selection, DeviceSelection::Metal);
}

#[test]
fn effective_selection_manifest_used_when_no_cli_flag() {
    let selection = effective_device_selection(None, Some(DeviceSelection::Cuda));
    assert_eq!(selection, DeviceSelection::Cuda);
}

#[test]
fn effective_selection_defaults_to_auto_when_both_absent() {
    let selection = effective_device_selection(None, None);
    assert_eq!(selection, DeviceSelection::Auto);
}

// ---------------------------------------------------------------------------
// N1.1 auto rule + N1.4 admission rows over the injected registry
// ---------------------------------------------------------------------------

#[test]
fn auto_without_device_program_is_cpu_route() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        false,
        budget(),
        CpuDeviceShape::default(),
    )
    .expect("cpu route");
    assert!(opened.is_none());
}

#[test]
fn reference_and_cpu_without_device_program_are_the_cpu_route() {
    for selection in [DeviceSelection::Interpreter, DeviceSelection::Cpu] {
        let mut registry = registry_with_fake_metal(metal_snapshot(None));
        let opened = open_device_selection(
            &mut registry,
            selection,
            false,
            budget(),
            CpuDeviceShape::default(),
        )
        .expect("cpu route");
        assert!(opened.is_none(), "{}", selection.spelling());
    }
}

#[test]
fn auto_with_device_program_admits_the_registered_backend() {
    let mut registry = registry_with_fake_metal(metal_snapshot(Some("Apple M5 Max")));
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        true,
        budget(),
        CpuDeviceShape::default(),
    )
    .expect("auto admits the single healthy metal device")
    .expect("a device route opens a partition");
    let receipt = discovery_receipt(&opened);
    assert_eq!(receipt.class, DeviceClass::Backend(DeviceBackend::Metal));
    assert_eq!(receipt.device_name, "Apple M5 Max");
}

#[test]
fn auto_with_zero_registered_runtimes_fails_closed() {
    let mut registry = DeviceRegistry::new();
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        true,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("auto with zero registered runtimes must fail closed"),
    };
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::DeviceNoneAdmitted));
    assert!(
        diagnostic_has_arg(&err, "explicit_class", "cpu"),
        "must name the cpu device class"
    );
}

#[test]
fn auto_with_no_healthy_device_fails_closed() {
    let mut registry = registry_with_fake_metal(metal_snapshot_with_health(
        None,
        DeviceHealth::Degraded("fake degradation".to_owned()),
        1 << 20,
        true,
        None,
    ));
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        true,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("a degraded device must not admit"),
    };
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::DeviceNoneAdmitted));
}

#[test]
fn explicit_device_on_payloadless_route_is_rejected() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Metal,
        false,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("explicit GPU on a payload-less package must fail closed"),
    };
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::NoDeviceProgram));
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "selection" && arg.value == "metal"),
        "the refused explicit selection is carried: {err:?}"
    );
}

#[test]
fn explicit_unavailable_device_never_silently_falls_back() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Cuda,
        true,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("explicit cuda with only metal registered must fail closed"),
    };
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::DeviceUnavailable));
    assert_eq!(
        crate::test_support::status_for_run_diagnostic(&err),
        crate::exit_status::UNAVAILABLE,
        "E0477 unavailable CUDA runtime must exit 69, not generic 1"
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "selection" && arg.value == "cuda"),
        "the refused explicit selection is carried: {err:?}"
    );
}

#[test]
fn explicit_amd_with_no_runtime_registered_fails_closed() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Amd,
        true,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("explicit amd with only metal registered must fail closed"),
    };
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::DeviceUnavailable));
    assert_eq!(
        crate::test_support::status_for_run_diagnostic(&err),
        crate::exit_status::UNAVAILABLE,
        "E0477 unavailable CUDA runtime must exit 69, not generic 1"
    );
    assert!(diagnostic_has_arg(&err, "device_class", "amd"));
    assert!(diagnostic_has_arg(&err, "selection", "amd"));
}

#[test]
fn explicit_amd_with_more_than_one_partition_is_refused_by_name_before_discovery() {
    // An empty registry would answer E_DEVICE_UNAVAILABLE; the AMD refusal comes first and
    // names the request.
    let mut registry = DeviceRegistry::new();
    let shape = CpuDeviceShape {
        partitions: std::num::NonZeroU32::new(2).expect("nonzero"),
        ..CpuDeviceShape::default()
    };
    let err =
        match open_device_selection(&mut registry, DeviceSelection::Amd, true, budget(), shape) {
            Err(diagnostic) => diagnostic,
            Ok(_) => panic!("amd spanning must be refused"),
        };
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::AmdPartitionsUnsupported)
    );
    assert!(diagnostic_has_arg(&err, "selection", "amd"));
    assert!(diagnostic_has_arg(&err, "partitions", "2"));
}

#[test]
fn amd_selection_maps_to_the_amd_registry_class_and_never_to_cuda() {
    assert_eq!(
        registry_selection(DeviceSelection::Amd),
        RegistrySelection::Class(DeviceClass::Backend(DeviceBackend::Amd))
    );
    assert_ne!(
        registry_selection(DeviceSelection::Amd),
        registry_selection(DeviceSelection::Cuda)
    );
}

#[test]
fn explicit_admitted_device_resolves() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Metal,
        true,
        budget(),
        CpuDeviceShape::default(),
    )
    .expect("explicit admitted device resolves")
    .expect("a device route opens a partition");
    assert_eq!(
        opened.device.class(),
        DeviceClass::Backend(DeviceBackend::Metal)
    );
}

// ---------------------------------------------------------------------------
// Structured diagnostics: code + issue + named args (N1.4)
// ---------------------------------------------------------------------------

#[test]
fn host_error_diagnostic_keeps_the_stable_host_code() {
    let error = HostError::device_unavailable(
        DeviceClass::Backend(DeviceBackend::Cuda),
        "no runtime registered for the explicitly selected device",
    );
    let diagnostic = host_error_diagnostic(&error);
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::DeviceUnavailable)
    );
    assert!(diagnostic_has_arg(&diagnostic, "device_class", "cuda"));
}

#[test]
fn admission_diagnostic_carries_selection_and_requires_device_args() {
    let mut registry = DeviceRegistry::new();
    let err = match open_device_selection(
        &mut registry,
        DeviceSelection::Cuda,
        true,
        budget(),
        CpuDeviceShape::default(),
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("must fail closed"),
    };
    let args: Vec<(String, String)> = err
        .args
        .iter()
        .map(|arg| (arg.name.to_owned(), arg.value.clone()))
        .collect();
    assert!(args.contains(&("selection".to_owned(), "cuda".to_owned())));
    assert!(args.contains(&("requires_device".to_owned(), "true".to_owned())));
}

// ---------------------------------------------------------------------------
// Discovery receipts (selected device, from the coordinator snapshot)
// ---------------------------------------------------------------------------

#[test]
fn receipt_reports_the_usable_policy_budget() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        true,
        BudgetRequest::Declared(786_432),
        CpuDeviceShape::default(),
    )
    .expect("declared policy budget admits on the local 1 MiB fake device")
    .expect("a device route opens a partition");
    let receipt = discovery_receipt(&opened);
    assert_eq!(receipt.budget_bytes, 786_432);
    assert_eq!(receipt.budget_bytes, opened.device.budget().bytes());
    assert!(receipt.render().contains("memory budget 786432 bytes"));
}

#[test]
fn discovery_receipt_falls_back_to_class_spelling_without_a_model() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Auto,
        true,
        budget(),
        CpuDeviceShape::default(),
    )
    .expect("auto admits")
    .expect("a device route opens a partition");
    let receipt = discovery_receipt(&opened);
    assert_eq!(receipt.device_name, "metal");
}

/// A one-partition receipt keeps the historical line; a spanned CPU device
/// names its partition count after the summed budget.
#[test]
fn receipt_names_the_partition_count_only_when_the_device_spans() {
    let receipt = |partitions| DeviceDiscoveryReceipt {
        class: DeviceClass::Cpu,
        device_name: "host".to_owned(),
        budget_bytes: 900,
        partitions,
        partition_identities: Vec::new(),
    };
    assert_eq!(
        receipt(1).render(),
        "device: selected backend `cpu` on host (memory budget 900 bytes)"
    );
    assert_eq!(
        receipt(3).render(),
        "device: selected backend `cpu` on host (memory budget 900 bytes, 3 partitions)"
    );
}

/// Copying admission facts keeps every bound partition identity for a spanned
/// device, not only the first partition's model.
#[test]
fn discovery_receipt_retains_each_bound_partition_identity() {
    fn cpu_partition(index: u64) -> VirtualDevice {
        VirtualDevice::implicit_local(
            VirtualDevicePartitionId::new(index),
            DeviceClass::Cpu,
            DeviceBinding::CpuWorkers {
                device: PhysicalDeviceId::cpu("host"),
                workers: std::num::NonZeroU32::new(4).expect("four workers"),
            },
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 1, minor: 0 },
                sm_count: 1,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 1,
                workgroup_shared_memory_min_bytes: 1,
                workgroup_shared_memory_max_bytes: 1,
                collective_width: 1,
                unified_memory: true,
            },
            MemoryBudget::new(900),
            SafePhysicalLimit::new(1000),
        )
        .expect("cpu partition admits")
    }

    let opened = OpenedDevice {
        snapshot: DeviceDiscoverySnapshot::new(
            0,
            std::collections::BTreeMap::new(),
            P2pProbeState::NotAttempted,
        ),
        device: cpu_partition(0),
        spanned: vec![cpu_partition(1)],
        runtime: FakeRuntime::metal(metal_snapshot(None)),
    };
    let receipt = discovery_receipt(&opened);
    assert_eq!(receipt.partitions, 2);
    assert_eq!(
        receipt.partition_identities,
        vec!["partition 0: cpu:host", "partition 1: cpu:host"]
    );
}

/// A spanned admission with retained identities appends them after the
/// historical line, so a physical audit can require distinct devices rather
/// than infer them from the model name.
#[test]
fn receipt_retains_each_admitted_partition_identity_when_spanned() {
    let receipt = DeviceDiscoveryReceipt {
        class: DeviceClass::Backend(DeviceBackend::Cuda),
        device_name: "fake cuda".to_owned(),
        budget_bytes: 900,
        partitions: 2,
        partition_identities: vec![
            "partition 0: cuda:GPU-aaaa".to_owned(),
            "partition 1: cuda:GPU-bbbb".to_owned(),
        ],
    };
    assert_eq!(
        receipt.render(),
        "device: selected backend `cuda` on fake cuda (memory budget 900 bytes, 2 partitions) \
         [admitted: partition 0: cuda:GPU-aaaa; partition 1: cuda:GPU-bbbb]"
    );
}

/// More than one partition is the CPU device only: a GPU selection with a
/// spanned shape fails closed with `E_INVALID_ARGS`.
#[test]
fn partitions_on_a_gpu_selection_fail_closed() {
    let mut registry = registry_with_fake_metal(metal_snapshot(None));
    let shape = CpuDeviceShape {
        workers: None,
        partitions: std::num::NonZeroU32::new(2).expect("two"),
    };
    let diagnostic =
        match open_device_selection(&mut registry, DeviceSelection::Metal, true, budget(), shape) {
            Err(diagnostic) => diagnostic,
            Ok(_) => panic!("a spanned metal device must fail closed"),
        };
    assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::InvalidArgs));
}

#[test]
fn capability_provider_preserves_discovery_and_admission_facts() {
    use crate::capability_provider::{self, BackendSample, CapabilitySample};
    use faber_leaf_core::machine_capability::CapabilityBackend;
    let snapshot = metal_snapshot_with_health(
        Some("fake"),
        DeviceHealth::Degraded("hot".into()),
        8192,
        true,
        Some(1024),
    );
    let identity = snapshot.devices().values().next().unwrap().identity.clone();
    let sample = CapabilitySample {
        cpu: BackendSample::Discovered(metal_snapshot_with_memory(4096, false)),
        metal: BackendSample::Discovered(snapshot),
        cuda: BackendSample::Unavailable("not registered".into()),
        amd: BackendSample::Unavailable("probe failed".into()),
        active: None,
    };
    let provider = capability_provider::provider({
        let sample = sample.clone();
        move || sample.clone()
    });
    let report = provider();
    let CapabilityBackend::Devices(metal) = report.metal else {
        panic!("missing metal")
    };
    assert_eq!(metal[0].active, None);
    assert_eq!(metal[0].degraded.as_deref(), Some("hot"));
    assert_eq!(metal[0].api_total_bytes, 8192);
    assert_eq!(metal[0].available_bytes, Some(1024));
    assert!(metal[0].unified_memory);
    let CapabilityBackend::Devices(cpu) = report.cpu else {
        panic!("missing cpu")
    };
    assert_eq!(cpu[0].available_bytes, None);
    assert!(!cpu[0].unified_memory);
    assert_eq!(
        report.cuda,
        CapabilityBackend::Unavailable("not registered".into())
    );
    assert_eq!(
        report.amd,
        CapabilityBackend::Unavailable("probe failed".into())
    );
    let mut none_selected = sample.clone();
    none_selected.active = Some(vec![]);
    let CapabilityBackend::Devices(metal) = none_selected.into_report().metal else {
        panic!("missing metal")
    };
    assert_eq!(metal[0].active, Some(false));
    let mut selected = sample;
    selected.active = Some(vec![identity]);
    let CapabilityBackend::Devices(metal) = selected.into_report().metal else {
        panic!("missing metal")
    };
    assert_eq!(metal[0].active, Some(true));

    let mut registry = DeviceRegistry::new();
    let missing = capability_provider::discover(&mut registry, Some(vec![])).into_report();
    assert_eq!(
        missing.cuda,
        CapabilityBackend::Unavailable("cuda runtime not registered".into())
    );
}

#[test]
fn admit_opened_retains_capability_provider_from_opened_session() {
    use faber_leaf_core::machine_capability::CapabilityBackend;

    let snapshot = metal_snapshot_with_health(
        Some("admitted-metal"),
        DeviceHealth::Healthy,
        4096,
        true,
        Some(2048),
    );
    let mut registry = registry_with_fake_metal(snapshot);
    let opened = open_device_selection(
        &mut registry,
        DeviceSelection::Metal,
        true,
        BudgetRequest::Derived,
        CpuDeviceShape::default(),
    )
    .expect("open succeeds")
    .expect("metal device admitted");
    let receipt = discovery_receipt(&opened).render();

    let admitted = crate::session::AdmittedDeviceSession::admit_opened(
        std::path::Path::new("admit-cap.fab"),
        opened,
        receipt,
        std::time::Instant::now(),
    )
    .expect("admit_opened succeeds");
    let provider = admitted
        .capability_provider
        .expect("admit_opened retains capability provider");
    let report = provider();

    let CapabilityBackend::Devices(metal) = report.metal else {
        panic!("expected admitted metal device row");
    };
    assert_eq!(metal.len(), 1);
    assert_eq!(metal[0].device_model.as_deref(), Some("admitted-metal"));
    assert_eq!(metal[0].active, Some(true));
    assert_eq!(metal[0].api_total_bytes, 4096);
    assert_eq!(metal[0].available_bytes, Some(2048));
    assert!(metal[0].unified_memory);

    assert_eq!(
        report.cpu,
        CapabilityBackend::Unavailable("cpu not sampled by admitted session".into())
    );
    assert_eq!(
        report.cuda,
        CapabilityBackend::Unavailable("cuda not sampled by admitted session".into())
    );
    assert_eq!(
        report.amd,
        CapabilityBackend::Unavailable("amd not sampled by admitted session".into())
    );
}

#[test]
fn admitted_identities_excludes_worker_endpoint_partitions() {
    use crate::capability_provider;
    use faber_leaf_core::machine_capability::CapabilityBackend;
    use radix_device_core::cluster_plan::{WorkerId, WorkerIdentity, WorkerIncarnation};
    use radix_device_core::partition::WorkerEndpointBinding;

    let coordinator = PhysicalDeviceId::cpu("coordinator");
    let capabilities = DeviceCapabilities {
        compute_capability: ComputeCapability { major: 1, minor: 0 },
        sm_count: 1,
        dtype_surface: DtypeSurface::empty(),
        max_threads_per_workgroup: 1,
        workgroup_shared_memory_min_bytes: 1,
        workgroup_shared_memory_max_bytes: 1,
        collective_width: 1,
        unified_memory: true,
    };
    let entry = DeviceDiscoveryEntry {
        ordinal: DeviceOrdinal::new(0),
        identity: coordinator.clone(),
        device_model: Some("coordinator-cpu".to_owned()),
        capabilities,
        memory: DeviceMemory {
            tool_report_total_mib: None,
            api_total_bytes: 4096,
            available_bytes: Some(2048),
        },
        health: DeviceHealth::Healthy,
        health_generation: DeviceHealthGeneration::initial(),
        probe_provenance: ProbeProvenance {
            probe: "seam test fake".to_owned(),
            tool_versions: "fake".to_owned(),
        },
    };
    let snapshot = DeviceDiscoverySnapshot::new(
        0,
        [(entry.ordinal, entry)].into_iter().collect(),
        P2pProbeState::NotAttempted,
    );
    let worker_partition = |index: u64, local_partition: u32| {
        VirtualDevice::worker_endpoint(
            VirtualDevicePartitionId::new(index),
            DeviceClass::Cpu,
            WorkerEndpointBinding {
                coordinator: coordinator.clone(),
                worker: WorkerIdentity::new(WorkerId::new(1), WorkerIncarnation::new([2; 16])),
                local_partition,
                cpu_workers: std::num::NonZeroU32::new(2),
            },
            capabilities,
            MemoryBudget::new(1024),
            SafePhysicalLimit::new(1024),
        )
        .expect("worker endpoint partition admits")
    };
    let local_partition = |index: u64| {
        VirtualDevice::implicit_local(
            VirtualDevicePartitionId::new(index),
            DeviceClass::Cpu,
            DeviceBinding::CpuWorkers {
                device: coordinator.clone(),
                workers: std::num::NonZeroU32::new(2).expect("two workers"),
            },
            capabilities,
            MemoryBudget::new(1024),
            SafePhysicalLimit::new(1024),
        )
        .expect("local cpu partition admits")
    };

    let endpoint_opened = OpenedDevice {
        snapshot: snapshot.clone(),
        device: worker_partition(0, 0),
        spanned: vec![],
        runtime: FakeRuntime::metal(snapshot.clone()),
    };
    assert_eq!(
        capability_provider::admitted_identities(&endpoint_opened),
        None
    );
    let CapabilityBackend::Devices(cpu) = capability_provider::from_opened(&endpoint_opened)
        .into_report()
        .cpu
    else {
        panic!("expected coordinator cpu discovery row");
    };
    assert_eq!(cpu.len(), 1);
    assert_eq!(cpu[0].active, None);

    let mixed_opened = OpenedDevice {
        snapshot: snapshot.clone(),
        device: local_partition(0),
        spanned: vec![worker_partition(1, 1)],
        runtime: FakeRuntime::metal(snapshot.clone()),
    };
    assert_eq!(
        capability_provider::admitted_identities(&mixed_opened),
        None
    );
    let CapabilityBackend::Devices(cpu) = capability_provider::from_opened(&mixed_opened)
        .into_report()
        .cpu
    else {
        panic!("expected coordinator cpu discovery row");
    };
    assert_eq!(cpu.len(), 1);
    assert_eq!(cpu[0].active, None);

    let local_opened = OpenedDevice {
        snapshot: snapshot.clone(),
        device: local_partition(0),
        spanned: vec![],
        runtime: FakeRuntime::metal(snapshot),
    };
    assert_eq!(
        capability_provider::admitted_identities(&local_opened),
        Some(vec![coordinator])
    );
    let CapabilityBackend::Devices(cpu) = capability_provider::from_opened(&local_opened)
        .into_report()
        .cpu
    else {
        panic!("expected coordinator cpu discovery row");
    };
    assert_eq!(cpu.len(), 1);
    assert_eq!(cpu[0].active, Some(true));
}

#[test]
fn capability_provider_discover_handles_success_and_probe_failure() {
    use crate::capability_provider;
    use faber_leaf_core::machine_capability::CapabilityBackend;

    let mut registry = registry_with_fake_metal(metal_snapshot_with_health(
        Some("fake-metal"),
        DeviceHealth::Healthy,
        4096,
        true,
        Some(2048),
    ));
    let report = capability_provider::discover(&mut registry, None).into_report();
    let CapabilityBackend::Devices(metal) = report.metal else {
        panic!("expected discovered metal device row");
    };
    assert_eq!(metal.len(), 1);
    assert_eq!(metal[0].device_model.as_deref(), Some("fake-metal"));
    assert_eq!(metal[0].active, None);
    assert_eq!(metal[0].api_total_bytes, 4096);
    assert_eq!(metal[0].available_bytes, Some(2048));
    assert!(metal[0].unified_memory);
    assert_eq!(
        report.cpu,
        CapabilityBackend::Unavailable("cpu runtime not registered".into())
    );
    assert_eq!(
        report.cuda,
        CapabilityBackend::Unavailable("cuda runtime not registered".into())
    );
    assert_eq!(
        report.amd,
        CapabilityBackend::Unavailable("amd runtime not registered".into())
    );

    let probe_error = HostError::internal("synthetic metal probe failure");
    let expected = probe_error.to_string();
    let mut failing_registry = DeviceRegistry::new();
    failing_registry.register(FakeRuntime::metal_failing_discover(probe_error));
    let failing_report =
        capability_provider::discover(&mut failing_registry, Some(vec![])).into_report();
    assert_eq!(
        failing_report.metal,
        CapabilityBackend::Unavailable(expected)
    );
}
