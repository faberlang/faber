//! Device registries for the in-process device routes: the CPU registry over the process-wide
//! lane engine, the system GPU registries, the lazily built registry source, and the default CPU
//! worker budget.
//!
//! This module is declared once, behind the runner and device-runtime features, so the items
//! below carry no gates of their own. They are re-exported from [`super`] under their original
//! names.

use radix_device_core::registry::DeviceRegistry;

/// Construct a registry containing one CPU runtime over the process-wide lane engine.
///
/// `workers` is a total budget shared by all logical partitions. `None` uses half the available
/// parallelism, at least one; conversion to platform `usize` saturates if needed. Construction
/// registers the runtime but does not open a session or build an image. Automatic GPU admission
/// does not consider this CPU class; use an explicit CPU selection.
pub fn cpu_device_registry(workers: Option<std::num::NonZeroU32>) -> DeviceRegistry {
    let workers = workers
        .or_else(default_cpu_workers)
        .map_or(std::num::NonZeroUsize::MIN, |workers| {
            std::num::NonZeroUsize::try_from(workers).unwrap_or(std::num::NonZeroUsize::MAX)
        });
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
        crate::package::device::CpuLaneEngine::shared(),
        workers,
    )));
    registry
}

/// Return half the available parallelism as a nonzero worker count, clamped to `u32`.
/// A failed OS query falls back to one; this implementation always returns `Some`.
pub(crate) fn default_cpu_workers() -> Option<std::num::NonZeroU32> {
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    std::num::NonZeroU32::new(u32::try_from(cores / 2).unwrap_or(u32::MAX).max(1))
}

/// Construct the system GPU registry with unspanned Metal and one-partition CUDA policy.
///
/// Delegates to [`system_device_registry_spanning`]; no CPU runtime is registered. Metal discovery
/// and opening can occur immediately on macOS. CUDA registration probes driver-library presence,
/// deferring device discovery until admission. An empty registry is valid, not an error result:
/// later explicit selection distinguishes an unavailable class from no healthy admitted device.
pub fn system_device_registry() -> DeviceRegistry {
    system_device_registry_spanning(MetalSpan::Unspanned, 1)
}

/// Where the device registry of a kernel-gated route comes from.
///
/// The gated routes ([`super::run_package_on_gpu_session_if_kernels`]) prepare a package before they
/// admit a device, so they ask for the registry only once the package is known to declare
/// kernels. An injected [`DeviceRegistry`] is its own source; a
/// [`LazySystemRegistry`] defers building (and thus probing and opening the system GPUs) until
/// the first request.
pub trait RegistrySource {
    /// The registry to admit from; built on first use.
    fn registry(&mut self) -> &mut DeviceRegistry;
}

impl RegistrySource for DeviceRegistry {
    fn registry(&mut self) -> &mut DeviceRegistry {
        self
    }
}

/// A [`system_device_registry_spanning`] registry built on first use.
///
/// Opening the system GPUs loads the driver and takes tens of milliseconds, which a package that
/// declares no kernels must not pay.
pub struct LazySystemRegistry {
    metal_span: MetalSpan,
    cuda_partitions: u32,
    built: Option<DeviceRegistry>,
}

impl LazySystemRegistry {
    /// A registry that [`system_device_registry_spanning`] will build with these arguments.
    #[must_use]
    pub const fn new(metal_span: MetalSpan, cuda_partitions: u32) -> Self {
        Self {
            metal_span,
            cuda_partitions,
            built: None,
        }
    }

    /// Whether any request has built the registry yet.
    #[must_use]
    pub const fn is_built(&self) -> bool {
        self.built.is_some()
    }
}

impl RegistrySource for LazySystemRegistry {
    fn registry(&mut self) -> &mut DeviceRegistry {
        let (metal_span, cuda_partitions) = (self.metal_span, self.cuda_partitions);
        self.built
            .get_or_insert_with(|| system_device_registry_spanning(metal_span, cuda_partitions))
    }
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

/// Register available system GPU runtimes with the requested spanning policies.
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
    metal_span: MetalSpan,
    cuda_partitions: u32,
) -> DeviceRegistry {
    let mut registry = DeviceRegistry::new();
    if radix_device_cuda::driver_library_present() {
        registry.register(radix_device_cuda::system_runtime_for_partitions(
            cuda_partitions,
        ));
    }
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
