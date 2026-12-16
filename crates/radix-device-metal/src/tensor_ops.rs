//! Metal 4 tensor-operations capability probe.
//!
//! Pure admission logic so tests can cover Metal 4 `mpp::tensor_ops::matmul2d`
//! admission and pre-Metal-4 fallback without touching a physical GPU.

use radix_device_core::discovery::ComputeCapability;

/// Minimum macOS major version supporting Metal 4 (`MetalPerformancePrimitives`).
pub const METAL4_MIN_MACOS_MAJOR: u32 = 26;

/// Minimum Apple GPU family supporting Metal 4 matrix units (`MTLGPUFamilyApple7` / M1+).
pub const METAL4_MIN_APPLE_GPU_FAMILY: u32 = 7;

/// MSL 4.0 header emitted when a module uses `mpp::tensor_ops::matmul2d`.
pub const MPP_HEADER: &str = "<MetalPerformancePrimitives/MetalPerformancePrimitives.h>";

/// Tensor-op lowering tier supported by a Metal device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetalTensorOps {
    /// Pre-Metal-4 fallback: `simdgroup_matrix` 8×8 fragments.
    SimdgroupMatrix,
    /// Metal 4: `mpp::tensor_ops::matmul2d` cooperative tensor ops.
    Metal4Matmul2d,
}

impl MetalTensorOps {
    /// Admit Metal 4 `matmul2d` iff the host runs macOS 26+ on an Apple GPU
    /// family 7 (M1) or newer; otherwise fall back to `simdgroup_matrix`.
    #[must_use]
    pub const fn probe(macos_major: u32, apple_gpu_family: u32) -> Self {
        if macos_major >= METAL4_MIN_MACOS_MAJOR && apple_gpu_family >= METAL4_MIN_APPLE_GPU_FAMILY
        {
            Self::Metal4Matmul2d
        } else {
            Self::SimdgroupMatrix
        }
    }

    /// Map the probed tensor-ops tier to the backend `ComputeCapability`
    /// carried on [`radix_device_core::DeviceCapabilities`].
    #[must_use]
    pub const fn compute_capability(self) -> ComputeCapability {
        match self {
            Self::Metal4Matmul2d => ComputeCapability { major: 4, minor: 0 },
            Self::SimdgroupMatrix => ComputeCapability { major: 0, minor: 0 },
        }
    }
}

/// Parse the leading decimal major version from a `kern.osproductversion`
/// string (e.g. `"26.1"` or `"27.2.1"`), returning `0` on empty or invalid input.
#[must_use]
pub fn parse_os_product_version_major(version: &str) -> u32 {
    let trimmed = version.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let major = trimmed.split('.').next().unwrap_or("");
    if major.is_empty() || !major.bytes().all(|b| b.is_ascii_digit()) {
        return 0;
    }
    major.parse::<u32>().unwrap_or(0)
}

#[cfg(test)]
#[path = "tensor_ops_test.rs"]
mod tests;
