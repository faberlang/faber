//! Convert host-supplied discovery and admission samples without probing hardware.
use std::sync::Arc;

use faber_leaf_core::machine_capability::{
    CapabilityBackend, CapabilityDevice, CapabilityProvider, CapabilityReport,
};
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::discovery::{DeviceDiscoverySnapshot, DeviceHealth};
use radix_device_core::partition::DeviceBinding;
use radix_device_core::registry::OpenedDevice;

/// Discovery result for a backend. Missing runtimes and failed probes carry their reason.
#[derive(Clone, Debug)]
pub enum BackendSample {
    /// A successful discovery, including an empty result.
    Discovered(DeviceDiscoverySnapshot),
    /// The runtime is missing or discovery failed.
    Unavailable(String),
}

/// All four backend samples and, when known, the identities actually admitted.
/// `None` means selection is unknown, not that no device was selected.
#[derive(Clone, Debug)]
pub struct CapabilitySample {
    pub cpu: BackendSample,
    pub metal: BackendSample,
    pub cuda: BackendSample,
    pub amd: BackendSample,
    pub active: Option<Vec<PhysicalDeviceId>>,
}

/// Capture the local bound identities from an admission, without assuming discovered devices are
/// active. Worker endpoints leave selection unknown because their coordinator identity only owns
/// local control handles, not remote execution.
pub fn admitted_identities(opened: &OpenedDevice) -> Option<Vec<PhysicalDeviceId>> {
    opened
        .partitions()
        .map(|p| match p.binding() {
            DeviceBinding::Physical(device) | DeviceBinding::CpuWorkers { device, .. } => {
                Some(device.clone())
            }
            DeviceBinding::WorkerEndpoint(_) => None,
        })
        .collect()
}

/// Build a capability sample from an admitted device without opening or probing hardware.
///
/// Only the admitted device's backend class carries its discovery snapshot; the other backend
/// classes are reported unavailable because no cross-backend probe was performed. Selection comes
/// strictly from [`admitted_identities`].
pub fn from_opened(opened: &OpenedDevice) -> CapabilitySample {
    use radix_device_core::backend::{DeviceBackend, DeviceClass};
    let class = opened.device.class();
    let sample_for = |target: DeviceClass| {
        if target == class {
            BackendSample::Discovered(opened.snapshot.clone())
        } else {
            BackendSample::Unavailable(format!(
                "{} not sampled by admitted session",
                target.spelling()
            ))
        }
    };
    CapabilitySample {
        cpu: sample_for(DeviceClass::Cpu),
        metal: sample_for(DeviceClass::Backend(DeviceBackend::Metal)),
        cuda: sample_for(DeviceClass::Backend(DeviceBackend::Cuda)),
        amd: sample_for(DeviceClass::Backend(DeviceBackend::Amd)),
        active: admitted_identities(opened),
    }
}

fn backend(sample: BackendSample, active: Option<&[PhysicalDeviceId]>) -> CapabilityBackend {
    match sample {
        BackendSample::Unavailable(reason) => CapabilityBackend::Unavailable(reason),
        BackendSample::Discovered(snapshot) => CapabilityBackend::Devices(
            snapshot
                .devices()
                .values()
                .map(|d| {
                    let c = &d.capabilities;
                    let types = c.dtype_surface;
                    CapabilityDevice {
                        ordinal: d.ordinal.get(),
                        device_model: d.device_model.clone(),
                        unified_memory: c.unified_memory,
                        api_total_bytes: d.memory.api_total_bytes,
                        available_bytes: d.memory.available_bytes,
                        degraded: match &d.health {
                            DeviceHealth::Healthy => None,
                            DeviceHealth::Degraded(reason) => Some(reason.clone()),
                        },
                        active: active.map(|ids| ids.contains(&d.identity)),
                        compute_major: c.compute_capability.major,
                        compute_minor: c.compute_capability.minor,
                        sm_count: c.sm_count,
                        max_threads_per_workgroup: c.max_threads_per_workgroup,
                        workgroup_shared_memory_min_bytes: c.workgroup_shared_memory_min_bytes,
                        workgroup_shared_memory_max_bytes: c.workgroup_shared_memory_max_bytes,
                        collective_width: c.collective_width,
                        dtype_surface: [
                            ("f32", types.f32),
                            ("f64", types.f64),
                            ("f16", types.f16),
                            ("bf16", types.bf16),
                            ("i8", types.i8),
                            ("i32", types.i32),
                        ]
                        .into_iter()
                        .filter_map(|(name, present)| present.then(|| name.to_owned()))
                        .collect(),
                        probe: d.probe_provenance.probe.clone(),
                        tool_versions: d.probe_provenance.tool_versions.clone(),
                    }
                })
                .collect(),
        ),
    }
}

/// Sample each registered backend. This may invoke hardware discovery; it does not open a device.
/// Selection is supplied separately from admission and is never inferred from discovery.
pub fn discover(
    registry: &mut radix_device_core::registry::DeviceRegistry,
    active: Option<Vec<PhysicalDeviceId>>,
) -> CapabilitySample {
    use radix_device_core::backend::{DeviceBackend, DeviceClass};
    fn sample(
        registry: &mut radix_device_core::registry::DeviceRegistry,
        class: DeviceClass,
    ) -> BackendSample {
        match registry.discover_class(class) {
            None => {
                BackendSample::Unavailable(format!("{} runtime not registered", class.spelling()))
            }
            Some(Err(error)) => BackendSample::Unavailable(error.to_string()),
            Some(Ok(snapshot)) => BackendSample::Discovered(snapshot),
        }
    }
    CapabilitySample {
        cpu: sample(registry, DeviceClass::Cpu),
        metal: sample(registry, DeviceClass::Backend(DeviceBackend::Metal)),
        cuda: sample(registry, DeviceClass::Backend(DeviceBackend::Cuda)),
        amd: sample(registry, DeviceClass::Backend(DeviceBackend::Amd)),
        active,
    }
}

impl CapabilitySample {
    /// Translate the sample without performing discovery or inferring selection.
    pub fn into_report(self) -> CapabilityReport {
        let active = self.active.as_deref();
        CapabilityReport {
            cpu: backend(self.cpu, active),
            metal: backend(self.metal, active),
            cuda: backend(self.cuda, active),
            amd: backend(self.amd, active),
        }
    }
}

/// Build a provider that samples its source on each request. The source can be injected in tests.
pub fn provider(
    source: impl Fn() -> CapabilitySample + Send + Sync + 'static,
) -> CapabilityProvider {
    Arc::new(move || source().into_report())
}
