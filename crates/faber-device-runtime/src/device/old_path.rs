//! The device launches that did not go through KIR, each with its reason.
//!
//! A kernel call launches either a KIR class program or an older body (a native CPU body, a
//! planner recipe). The run stats name the first kind in `device.kir.launches`;
//! this module names why every launch of the second kind did not take the KIR path, so a count
//! of KIR launches plus a count of old-path launches covers every launch the runtime made.

use radix_device_core::backend::DeviceClass;
use radix_kir_lower::CollectionKernelPlan;

/// A whole-grid reduction over an empty source never reaches KIR.
pub(super) const EMPTY_GRID_SOURCE: &str =
    "a grid reduction over an empty source never reaches KIR";

/// The kind of kernel a plan describes, in words.
pub(super) fn plan_name(plan: &CollectionKernelPlan) -> &'static str {
    // A plan added after this list still reports, as `unnamed`.
    #[allow(unreachable_patterns)]
    match plan {
        CollectionKernelPlan::Elementwise => "elementwise",
        CollectionKernelPlan::TiledMatMul(_) => "matrix product",
        CollectionKernelPlan::SharedInputGemv(_) => "shared-input matrix-vector product",
        CollectionKernelPlan::TreeReduction(_) => "tree reduction",
        CollectionKernelPlan::Transpose(_) => "transpose",
        CollectionKernelPlan::Permute(_) => "permute",
        CollectionKernelPlan::AxisReduction(_) => "axis reduction",
        CollectionKernelPlan::RowSoftmax(_) => "row softmax",
        CollectionKernelPlan::LayerNormalization(_) => "layer normalization",
        CollectionKernelPlan::Gather(_) => "gather",
        CollectionKernelPlan::Indexed(_) => "indexed gather or scatter",
        CollectionKernelPlan::RmsNormalization(_) => "RMS normalization",
        CollectionKernelPlan::Rope(_) => "rotary embedding",
        CollectionKernelPlan::CausalMaskedSoftmax(_) => "causal masked softmax",
        CollectionKernelPlan::QuantizedMatMul(_) => "quantized matrix product",
        CollectionKernelPlan::GroupedMatMul(_) => "grouped matrix product",
        CollectionKernelPlan::BatchedAttention(_) => "batched attention",
        CollectionKernelPlan::SsmConv1d(_) => "state-space convolution",
        CollectionKernelPlan::SsmScan(_) => "state-space scan",
        CollectionKernelPlan::DistributedSum(_) => "distributed sum",
        CollectionKernelPlan::LaneGrid { .. } => "lane",
        CollectionKernelPlan::SingleLane => "single-lane",
        CollectionKernelPlan::GridReduce { .. } => "grid reduction",
        CollectionKernelPlan::Scan { .. } => "scan",
        _ => "unnamed",
    }
}

/// Why a kernel's launch is not KIR's: the form KIR named when it declined the kernel, else
/// the part of the device path that sends this kind of kernel to its own body.
///
/// `not_yet` is the session's list of kernels KIR declined, by entry, with the form.
pub(super) fn reason(
    entry: &str,
    plan: &CollectionKernelPlan,
    class: DeviceClass,
    not_yet: &[(String, String, super::DeviceRefusalClass)],
) -> String {
    if let Some((_, form, _)) = not_yet.iter().find(|(named, _, _)| named == entry) {
        return form.clone();
    }
    format!(
        "no KIR recipe took this {} kernel on {}",
        plan_name(plan),
        class.spelling()
    )
}

/// The refusal of a kernel KIR does not take on a device that launches only through KIR (Metal, the
/// CPU, CUDA and AMD, operator decision 2026-11-20): a kernel without a class program is refused by
/// name, with the reason the old-path row would have carried.
pub(super) fn kir_only_refusal(entry: &str, class: DeviceClass, reason: &str) -> String {
    format!(
        "kernel `{entry}` cannot launch on {}, which launches only through KIR: {reason}",
        class.spelling()
    )
}
