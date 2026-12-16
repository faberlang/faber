//! Registry sources for the kernel-gated device routes.
//!
//! Declared once under the `runner` and `device-runtime` features; nothing here needs its own gate.

use crate::system_registry::{MetalSpan, system_device_registry_spanning};
use radix_device_core::registry::DeviceRegistry;

/// Where the device registry of a kernel-gated route comes from.
///
/// The gated routes ([`super::run_package_on_gpu_session_if_kernels`]) prepare a package before they
/// admit a device, so they ask for the registry only once the package is known to declare
/// kernels. An injected registry is its own source; a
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
