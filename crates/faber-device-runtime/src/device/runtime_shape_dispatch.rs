//! Run-time shape checks for kernel calls, performed before device launch.

use radix_kir_lower::device_program::DeviceResource;
use radix_mir::abi::MirKernelResourceAccess;

/// Shape law for a run-time elementwise tensor expression: each run-time read
/// operand must match the result shape or a strict trailing suffix of it.
/// The `Err` text names both shapes; a mismatch is refused before any launch.
pub(super) fn check_elementwise_runtime_shapes(
    resources: &[DeviceResource],
    shapes: &[Vec<u64>],
) -> Result<(), String> {
    let runtime = |resource: &DeviceResource| {
        resource.version.element_count == radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
    };
    let domain = resources
        .iter()
        .position(|resource| runtime(resource) && resource.access != MirKernelResourceAccess::Read)
        .or_else(|| resources.iter().position(runtime));
    let Some(domain) = domain else {
        return Ok(());
    };
    let Some(shape) = shapes.get(domain) else {
        return Ok(());
    };
    for (index, resource) in resources.iter().enumerate() {
        if !runtime(resource) {
            continue;
        }
        let Some(other) = shapes.get(index) else {
            continue;
        };
        let trailing_bias = resource.access == MirKernelResourceAccess::Read
            && !other.is_empty()
            && other.len() < shape.len()
            && shape.ends_with(other);
        if other != shape && !trailing_bias {
            return Err(format!(
                "elementwise run-time shapes must agree or a read operand must match a strict trailing suffix: argument {index} is {other:?}, argument {domain} is {shape:?}"
            ));
        }
    }
    Ok(())
}
