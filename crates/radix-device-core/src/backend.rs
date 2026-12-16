//! Physical device backend discriminator + the wider device class (C1).
//!
//! [`DeviceBackend`] ports from
//! `hosts/crates/host-coordinator/src/backend.rs`: the physical backend a
//! device-lifecycle fact or handle belongs to. The product build/selection
//! surface (`DeviceSelection` in `radix-program`) is compiler-side and not
//! this type; the facade's own registry selection vocabulary lives in
//! [`crate::registry::DeviceSelection`].
//!
//! [`DeviceClass`] extends the backend vocabulary with the CPU device class
//! (C1 review: "`DeviceClass { Cpu, Metal }` extends `DeviceBackend`"). No
//! CPU runtime ships in this port — it lands with C2/C3 (review ruling 1) —
//! so the class exists as vocabulary, and selecting it fails closed.

/// A native device backend admitted by the product host.
///
/// Covers Apple Metal, NVIDIA CUDA, and AMD HIP device runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceBackend {
    /// Apple Metal (MSL modules; macOS-only).
    Metal,
    /// NVIDIA CUDA Driver API (PTX modules).
    Cuda,
    /// AMD HIP runtime (code object modules).
    Amd,
}

impl DeviceBackend {
    /// Stable diagnostic spelling (`"metal"` / `"cuda"`). Used in
    /// structured error diagnostics.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Amd => "amd",
        }
    }

    /// Parse a backend from its stable spelling.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "metal" => Some(Self::Metal),
            "cuda" => Some(Self::Cuda),
            "amd" => Some(Self::Amd),
            _ => None,
        }
    }
}

impl std::fmt::Display for DeviceBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.spelling())
    }
}

/// The device class vocabulary: every [`DeviceBackend`], plus the CPU
/// device class.
///
/// The CPU class is selection vocabulary only in this port — no CPU
/// `DeviceRuntime` exists yet (C2/C3, review ruling 1) — so an explicit
/// `Cpu` selection fails closed instead of falling back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DeviceClass {
    /// The host CPU as a device class (runner-as-device; C2/C3).
    Cpu,
    /// A physical device backend.
    Backend(DeviceBackend),
}

impl DeviceClass {
    /// Stable diagnostic spelling (`"cpu"` or the backend spelling).
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Backend(backend) => backend.spelling(),
        }
    }

    /// Parse a class from its stable spelling.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "cpu" => Some(Self::Cpu),
            _ => DeviceBackend::from_spelling(spelling).map(Self::Backend),
        }
    }

    /// The physical backend, when this class is one; `None` for [`Self::Cpu`].
    #[must_use]
    pub fn backend(self) -> Option<DeviceBackend> {
        match self {
            Self::Cpu => None,
            Self::Backend(backend) => Some(backend),
        }
    }
}

impl From<DeviceBackend> for DeviceClass {
    fn from(backend: DeviceBackend) -> Self {
        Self::Backend(backend)
    }
}

impl std::fmt::Display for DeviceClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.spelling())
    }
}

#[cfg(test)]
#[path = "backend_test.rs"]
mod tests;
