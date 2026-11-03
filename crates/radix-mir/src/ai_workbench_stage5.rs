//! Static discovery metadata relating batched cosine scoring to MIR tensor support.
//!
//! Rows describe rank-one `f32` products and reductions associated with cosine
//! scoring. They distinguish a recorded product oracle, existing operation families,
//! and unclaimed native dot-batch support; they do not select or execute a backend.
//! Accessors and labels return static borrowed data without diagnostics or I/O.
//! No HIR/MIR, arenas, normalization witnesses, or runtime capabilities are inspected.
//!
//! `crate::tensor_operation_floor` and `crate::tensor_systems_target` own the referenced
//! support tables. This module does not recompute a row's status from those tables:
//! individual supported operation slices do not establish a complete batched route.
//! Evidence strings below are legacy provenance labels, not paths resolved by this
//! module; their current destinations and external claims are not verified here.
//! Consumers must not treat a row or the fixed native status as an executable-support
//! proof. Backend admission belongs to the selected consumer of validated MIR.

use super::{TensorOperationFloorFamily, TensorSystemsTargetStatus};

/// One declared workload facet and its relationship to the tensor support tables.
///
/// This is descriptive data, not a computed verdict about an input program. No
/// vector width, normalization proof, batch layout, accumulation order, or tolerance
/// is carried, so a row cannot establish numeric equivalence with an oracle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AiWorkbenchStage5Row {
    /// The part of cosine-batch scoring described by this row.
    pub facet: AiWorkbenchStage5Facet,
    /// The kind of support assertion recorded, not a runtime probe result.
    pub status: AiWorkbenchStage5Status,
    /// Related tensor operation family; `None` denotes the product-only oracle row.
    /// `Some` records a dependency, not a check that every target implements it.
    pub required_family: Option<TensorOperationFloorFamily>,
    /// Opaque recorded provenance; not opened or validated by this module.
    pub evidence: &'static str,
}

/// Independently reported parts of the batched cosine workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiWorkbenchStage5Facet {
    /// Product-level batch scoring oracle, separate from native MIR execution.
    ProductCosineBatch,
    /// Rank-one `f32` pairwise products used before summation.
    Rank1F32ElementwiseProduct,
    /// Rank-one `f32` summation needed to turn products into scores.
    Rank1F32Reduction,
    /// Native execution of the complete dot-product batch, not just one operation.
    NativeSystemsDotBatch,
}

impl AiWorkbenchStage5Facet {
    /// Return the fixed human-readable discovery label; no locale lookup occurs.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ProductCosineBatch => "product cosine batch",
            Self::Rank1F32ElementwiseProduct => "rank-1 f32 elementwise product",
            Self::Rank1F32Reduction => "rank-1 f32 reduction",
            Self::NativeSystemsDotBatch => "native systems dot batch",
        }
    }
}

/// Meaning of a recorded support assertion; variants do not perform checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AiWorkbenchStage5Status {
    /// A product oracle is recorded as proven; its evidence is not rechecked here.
    ProductOracleProven,
    /// A related MIR operation-family row exists; no full-workload claim is made.
    ExistingMirFloor,
    /// Native full-workload support remains explicitly unclaimed in this table.
    NativeCheckedDebt,
}

impl AiWorkbenchStage5Status {
    /// Return the fixed human-readable discovery label; no locale lookup occurs.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ProductOracleProven => "product oracle proven",
            Self::ExistingMirFloor => "existing MIR floor",
            Self::NativeCheckedDebt => "native checked debt",
        }
    }
}

/// Declared discovery rows in product, product-operation, reduction, native order.
///
/// The strings are retained provenance, not verified public file references. This
/// slice is static and does not change when target features or host devices change.
pub const AI_WORKBENCH_STAGE5_ROWS: &[AiWorkbenchStage5Row] = &[
    AiWorkbenchStage5Row {
        facet: AiWorkbenchStage5Facet::ProductCosineBatch,
        status: AiWorkbenchStage5Status::ProductOracleProven,
        required_family: None,
        evidence: "examples commit 6dcbb3c::check-cosine-batch.py",
    },
    AiWorkbenchStage5Row {
        facet: AiWorkbenchStage5Facet::Rank1F32ElementwiseProduct,
        status: AiWorkbenchStage5Status::ExistingMirFloor,
        required_family: Some(TensorOperationFloorFamily::ElementwiseArithmetic),
        evidence: "crates/radix/src/mir/tensor_systems_target.rs::SELECTED_TENSOR_SYSTEMS_FAMILY",
    },
    AiWorkbenchStage5Row {
        facet: AiWorkbenchStage5Facet::Rank1F32Reduction,
        status: AiWorkbenchStage5Status::ExistingMirFloor,
        required_family: Some(TensorOperationFloorFamily::Reductions),
        evidence: "crates/radix/src/mir/tensor_operation_floor.rs::TENSOR_OPERATION_FLOOR_ROWS",
    },
    AiWorkbenchStage5Row {
        facet: AiWorkbenchStage5Facet::NativeSystemsDotBatch,
        status: AiWorkbenchStage5Status::NativeCheckedDebt,
        required_family: Some(TensorOperationFloorFamily::Reductions),
        evidence: "crates/radix/src/mir/tensor_systems_target.rs::TENSOR_SYSTEMS_TARGET_ROWS",
    },
];

/// Borrow the full static table in declaration order without filtering or probing.
///
/// The returned slice is nonempty and includes all four facets, including the native
/// support non-claim. It is not filtered by target features or by requested workload.
#[must_use]
pub fn ai_workbench_stage5_rows() -> &'static [AiWorkbenchStage5Row] {
    AI_WORKBENCH_STAGE5_ROWS
}

/// Return the table's fixed `CheckedDebt` posture for native dot-batch execution.
///
/// This is independent of individual operation-family support and build features;
/// it does not inspect the rows or establish that a native route is available.
#[must_use]
pub fn ai_workbench_stage5_native_status() -> TensorSystemsTargetStatus {
    TensorSystemsTargetStatus::CheckedDebt
}
