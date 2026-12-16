//! System and CPU device-registry construction plus worker/partition admission shapes.

use std::num::{NonZeroU32, NonZeroUsize};

/// Worker and partition request passed to device admission.
///
/// CPU partitions share the total worker budget; GPU routes retain the partition count but should
/// leave `workers` unset. Counts are nonzero by construction. The default is no worker override
/// and one partition; this carrier does not register runtimes or prove spanning support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuDeviceShape {
    /// Total CPU workers across partitions; `None` leaves route/runtime defaults in force.
    /// CPU session helpers resolve absence to half the available parallelism, at least one.
    pub workers: Option<NonZeroU32>,
    /// Requested logical partition count; CPU partitions share workers, whereas GPU memory
    /// sharing depends on the registered spanning runtime. One requests no spanning.
    pub partitions: NonZeroU32,
}

impl Default for CpuDeviceShape {
    fn default() -> Self {
        Self {
            workers: None,
            partitions: NonZeroU32::MIN,
        }
    }
}

/// Return half the available parallelism as a nonzero worker count, clamped to `u32`.
/// A failed OS query falls back to one; this implementation always returns `Some`.
pub fn default_cpu_workers() -> Option<NonZeroU32> {
    let cores = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    NonZeroU32::new(u32::try_from(cores / 2).unwrap_or(u32::MAX).max(1))
}

/// Construct a registry containing one CPU runtime over the process-wide lane engine.
///
/// `workers` is a total budget shared by all logical partitions. `None` uses half the available
/// parallelism, at least one; conversion to platform `usize` saturates if needed. Construction
/// registers the runtime but does not open a session or build an image. Automatic GPU admission
/// does not consider this CPU class; use an explicit CPU selection.
pub fn cpu_device_registry(
    workers: Option<NonZeroU32>,
) -> radix_device_core::registry::DeviceRegistry {
    let workers = workers
        .or_else(default_cpu_workers)
        .map_or(NonZeroUsize::MIN, |workers| {
            NonZeroUsize::try_from(workers).unwrap_or(NonZeroUsize::MAX)
        });
    let mut registry = radix_device_core::registry::DeviceRegistry::new();
    registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
        crate::device::CpuLaneEngine::shared(),
        workers,
    )));
    registry
}

/// Memory/queue model to install when registering the first available Metal device.
///
/// This selects a runtime wrapper, not a partition count or an admission result. It has no Metal
/// effect on non-macOS hosts; CPU and CUDA registration are independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalSpan {
    /// One ordinary Metal runtime without a spanning wrapper.
    Unspanned,
    /// One allocation owner and queue shared by all logical partitions.
    Shared,
    /// Separate stores and queues for transport tests on one physical GPU.
    PrivateCopies,
}

/// Construct the system GPU registry with unspanned Metal and one-partition CUDA policy.
///
/// Delegates to [`system_device_registry_spanning`]; no CPU runtime is registered. Metal discovery
/// and opening can occur immediately on macOS. CUDA registration probes driver-library presence,
/// deferring device discovery until admission. An empty registry is valid, not an error result:
/// later explicit selection distinguishes an unavailable class from no healthy admitted device.
pub fn system_device_registry() -> radix_device_core::registry::DeviceRegistry {
    system_device_registry_spanning(MetalSpan::Unspanned, 1)
}

/// Register available system GPU runtimes with the requested spanning policies.
///
/// AMD is always registered, as a single device (spanning several AMD GPUs is not built); a
/// host without the HIP runtime library fails its discovery with that reason.
///
/// CUDA is registered only when the driver library is present. `cuda_partitions > 1` requests a
/// physical-device spanning wrapper; otherwise the plain runtime is installed. Wrapper-construction
/// failure also installs the plain runtime, which refuses a later multi-partition request. This
/// parameter selects the wrapper, not the count later requested at admission: callers must pass a
/// matching shape when opening. Physical spanning uses the lowest healthy device ordinals with
/// separate memory and fails closed at open if too few devices exist.
///
/// On macOS, attempts to open only the first discovered Metal device. `metal_span` chooses a plain,
/// shared-owner, or private-copy runtime on that same device; it does not select multiple GPUs.
/// Metal discovery/open/wrapper failures silently omit that runtime. No CPU class is installed.
/// This helper returns no diagnostics and builds no package image; an empty result is valid.
/// Driver probing/opening can touch system libraries and hardware before later session admission.
pub fn system_device_registry_spanning(
    #[cfg_attr(not(target_os = "macos"), allow(unused_variables))] metal_span: MetalSpan,
    cuda_partitions: u32,
) -> radix_device_core::registry::DeviceRegistry {
    let mut registry = radix_device_core::registry::DeviceRegistry::new();
    use radix_device_cuda::{driver_library_present, system_runtime_for_partitions};
    if driver_library_present() {
        registry.register(system_runtime_for_partitions(cuda_partitions));
    }
    // AMD registers after CUDA: automatic selection takes the first healthy class in backend
    // order (Metal, CUDA, AMD), so AMD never displaces an existing choice. Unlike CUDA it is
    // registered even without the HIP runtime library: discovery then fails closed with the
    // runtime's own reason, so an explicit `--device amd` says the library is missing rather
    // than only that no runtime exists. Automatic selection skips a failed discovery.
    registry.register(Box::new(radix_device_amd::system_runtime()));
    #[cfg(target_os = "macos")]
    if let Some(info) = radix_device_metal::system_devices().into_iter().next()
        && let Ok(driver) = radix_device_metal::SystemMetalDriver::open(info.registry_id)
    {
        if metal_span == MetalSpan::PrivateCopies {
            let registry_id = info.registry_id;
            let mut first = Some(driver);
            let factory: radix_device_core::span::ChildFactory = Box::new(move || {
                let driver = match first.take() {
                    Some(driver) => driver,
                    None => radix_device_metal::SystemMetalDriver::open(registry_id).map_err(
                        |error| {
                            radix_device_core::HostError::invalid_args(format!(
                                "a Metal partition driver did not open: {error:?}"
                            ))
                        },
                    )?,
                };
                Ok(Box::new(radix_device_metal::MetalRuntime::new(driver))
                    as Box<dyn radix_device_core::runtime::DeviceRuntime>)
            });
            if let Ok(spanning) = radix_device_core::span::SpanningRuntime::new(factory) {
                registry.register(Box::new(spanning));
            }
        } else if metal_span == MetalSpan::Shared {
            registry.register(Box::new(radix_device_core::span::SpanningRuntime::shared(
                Box::new(radix_device_metal::MetalRuntime::new(driver)),
            )));
        } else {
            registry.register(Box::new(radix_device_metal::MetalRuntime::new(driver)));
        }
    }
    registry
}
