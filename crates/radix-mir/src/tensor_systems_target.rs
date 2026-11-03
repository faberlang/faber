//! Descriptive tensor coverage refined by systems target, rank, and layout.
//!
//! These rows refine the broad categories in `tensor_operation_floor`: a particular shader
//! emission slice can be recorded as delivered while the remaining systems category stays
//! unimplemented. Rank/layout `Unselected` values mean no such slice was selected for that
//! row, not arbitrary-rank or arbitrary-layout support. Some rows describe host/reference
//! functionality rather than device kernels.
//!
//! Accessors expose immutable static records for reporting and tests. They neither select an
//! executable backend nor validate, compile, dispatch, or synchronize device work. A status
//! is only the claim recorded by the row, not proof that a backend ships in this tree or is
//! enabled. Evidence strings are not resolved here; several name paths absent from the current
//! source tree. Their execution results are not verified by these accessors. Missing combinations
//! make no support claim. Device admission belongs to `crate::device`; a reporting status is
//! not a substitute for its checks against the actual MIR and validation context.

use super::TensorOperationFloorFamily;

/// One recorded operation/target slice, qualified by rank, layout, and evidence level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSystemsTargetRow {
    /// Operation category shared with the broader coverage floor.
    pub family: TensorOperationFloorFamily,
    /// Named consumer or residual consumer group, not a compiled-in backend guarantee.
    pub target: TensorSystemsTarget,
    /// Selected tensor rank; `Unselected` does not mean all ranks are supported.
    pub rank: TensorSystemsTargetRank,
    /// Selected carrier layout; `Unselected` makes no arbitrary-layout promise.
    pub layout: TensorSystemsTargetLayout,
    /// Whether this table records the slice as delivered or still unimplemented.
    /// Delivery is relative to the evidence boundary, which can be host metadata or text emission.
    pub status: TensorSystemsTargetStatus,
    /// Uninterpreted source/test reference or explanation, not a resolved or executed proof.
    pub evidence: &'static str,
}

/// Consumer categories used to refine the aggregate systems-target coverage floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSystemsTarget {
    /// Metal shader text emission category.
    MetalText,
    /// WGSL shader text and associated host-facing support category.
    WgslText,
    /// Residual systems coverage outside the explicitly selected slices; not one backend.
    NativeSystemsRemainder,
    /// Rust reference behavior, not a device-native kernel route.
    RustReference,
}

impl TensorSystemsTarget {
    /// Return the fixed reporting label for this consumer category.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MetalText => "metal-text",
            Self::WgslText => "wgsl-text",
            Self::NativeSystemsRemainder => "native systems remainder",
            Self::RustReference => "rust-reference",
        }
    }
}

/// Rank qualification attached to a coverage row, not a runtime shape descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSystemsTargetRank {
    /// A one-dimensional tensor slice.
    Rank1,
    /// A two-dimensional tensor slice.
    Rank2,
    /// No rank slice is selected; the row supplies no general-rank support guarantee.
    Unselected,
}

impl TensorSystemsTargetRank {
    /// Return the fixed reporting label for this rank qualification.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Rank1 => "rank-1",
            Self::Rank2 => "rank-2",
            Self::Unselected => "unselected",
        }
    }
}

/// Carrier qualification attached to a coverage row, not an allocated layout handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSystemsTargetLayout {
    /// A device view with single-precision floating-point elements.
    F32DeviceView,
    /// No carrier slice is selected; this is not a wildcard layout admission.
    Unselected,
}

impl TensorSystemsTargetLayout {
    /// Return the fixed reporting label for this layout qualification.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::F32DeviceView => "f32 device view",
            Self::Unselected => "unselected",
        }
    }
}

/// Recorded delivery status, interpreted together with target, rank, layout, and evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorSystemsTargetStatus {
    /// The row records delivered support for its selected boundary.
    /// This label also occurs on host/reference rows, so it alone does not prove GPU execution.
    /// The gradient-handle row describes host-side annotations rather than a device kernel.
    NativeSupport,
    /// The residual or selected slice is explicitly recorded as not delivered.
    CheckedDebt,
}

impl TensorSystemsTargetStatus {
    /// Return the fixed reporting label for this delivery status.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeSupport => "native support",
            Self::CheckedDebt => "checked debt",
        }
    }
}

/// Baseline operation family selected for the table's initial systems-target slice.
///
/// This is not a filter: the full row set also records other operation families.
pub const SELECTED_TENSOR_SYSTEMS_FAMILY: TensorOperationFloorFamily =
    TensorOperationFloorFamily::ElementwiseArithmetic;

/// Recorded selected slices and residual coverage in presentation order.
///
/// Multiple rows can share a family: a delivered target/rank/layout slice does not erase
/// the residual category. This is a sparse report, not an exhaustive capability predicate.
/// Consumers must match the full qualification they need rather than taking the first row
/// for a family. `Unselected` is absence of a selection, not a wildcard that outranks a
/// rank/layout-qualified row.
pub const TENSOR_SYSTEMS_TARGET_ROWS: &[TensorSystemsTargetRow] = &[
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorSystemsTarget::MetalText,
        rank: TensorSystemsTargetRank::Rank1,
        layout: TensorSystemsTargetLayout::F32DeviceView,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "crates/radix/src/mir/metal_text_test.rs::gpu_math_metal_text_target_emits_f32_addition_kernel",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorSystemsTarget::WgslText,
        rank: TensorSystemsTargetRank::Rank1,
        layout: TensorSystemsTargetLayout::F32DeviceView,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "crates/radix/src/mir/wgsl_text_test.rs::gpu_math_wgsl_text_target_emits_f32_addition_kernel",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorSystemsTarget::WgslText,
        rank: TensorSystemsTargetRank::Rank1,
        layout: TensorSystemsTargetLayout::F32DeviceView,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "crates/radix/src/mir/wgsl_text_test.rs::gpu_math_wgsl_text_target_emits_f32_reduction_kernel",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorSystemsTarget::WgslText,
        rank: TensorSystemsTargetRank::Rank2,
        layout: TensorSystemsTargetLayout::F32DeviceView,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "crates/radix/src/mir/wgsl_text_test.rs::wgsl_text_target_emits_f32_matmul_kernel",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-target-lowering/stage-9-delivery.md::Non-goals",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-target-lowering/stage-9-delivery.md::Non-goals",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-target-lowering/stage-9-delivery.md::Non-goals",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "crates/radix/src/mir/tensor_operation_parity.rs::INDEXED_ACCESS_PARITY",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "Reductions promoted to WgslText rank-1 f32 device-view via commit f4917c740; non-WGSL targets remain checked debt (Stage 9 delivery :: Non-goals)",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorSystemsTarget::RustReference,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "faber/runtime/rust/src/tensor.rs::relu, sqrt, gelu, softmax; crates/radix-air/src/reverse_ad_ops_test.rs activation companion proofs",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-09-activation-expansion.md::Non-goals — device-native Gelu and Softmax deferred to post-v1; Softmax VJP deferred",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorSystemsTarget::RustReference,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "faber/runtime/rust/src/tensor.rs::layernorm; crates/radix-air/src/reverse_ad_ops_test.rs LayerNorm companion proofs",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-10-layernorm.md::Non-goals — No device-native layernorm kernels",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorSystemsTarget::MetalText,
        rank: TensorSystemsTargetRank::Rank2,
        layout: TensorSystemsTargetLayout::F32DeviceView,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "crates/radix-mir-metal/src/lib.rs::metal_text_emits_tiled_matmul_kernel (Metal M-mat tiled-matmul lowering landed via commit 3da583286)",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorSystemsTarget::NativeSystemsRemainder,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::CheckedDebt,
        evidence: "Rank2MatMul promoted to MetalText (commit 3da583286) and WgslText rank-2 f32 device-view; LLVM, Wasm, and Sexp targets remain checked debt (Stage 9 delivery :: Non-goals)",
    },
    TensorSystemsTargetRow {
        family: TensorOperationFloorFamily::GradientHandles,
        target: TensorSystemsTarget::WgslText,
        rank: TensorSystemsTargetRank::Unselected,
        layout: TensorSystemsTargetLayout::Unselected,
        status: TensorSystemsTargetStatus::NativeSupport,
        evidence: "radix-mir-wgsl/src/gradient.rs emits host-side gradient annotations; hosts/webgpu-browser/public/src/gradient-handle-check.mjs passes all 9 behavioral test steps (create, accumulate ×2, read, zero, shape-mismatch, unknown-handle)",
    },
];

/// Return the baseline selected family, without restricting the families present in the rows.
#[must_use]
pub fn selected_tensor_systems_family() -> TensorOperationFloorFamily {
    SELECTED_TENSOR_SYSTEMS_FAMILY
}

/// Borrow all declared selected and residual coverage rows without probing any backend.
#[must_use]
pub fn tensor_systems_target_rows() -> &'static [TensorSystemsTargetRow] {
    TENSOR_SYSTEMS_TARGET_ROWS
}
