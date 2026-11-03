//! Descriptive readiness records for rank-two matrix multiplication and reductions.
//!
//! The six static rows pair those two operation families with WGSL text, LLVM text, and
//! CUDA-directed reporting categories. They consume only shared family identities and return
//! immutable records; they do not inspect MIR, select a compiled-in backend, admit operations,
//! or launch device work. A path name or status is not an executable product route.
//!
//! `crate::tensor_operation_floor` records broader coverage, `crate::tensor_systems_target`
//! refines target/rank/layout slices, and `crate::tensor_placement` records transfer policy.
//! These tables are maintained separately: the status here is a recorded limitation, not a
//! capability fact derived from those siblings. In particular, selected shader slices can
//! appear there without updating the broader gaps recorded here. Several stored evidence paths
//! no longer name files in this layout; the recorded execution claims are not verified here.
//!
//! The current data has one row per family/path pair in presentation order. Coverage tests
//! live in `radix-module`'s MIR tests; some cross-table assertions are feature-gated. Rust's type
//! system does not enforce completeness or uniqueness. Reading the table cannot fail and has
//! no allocation, mutation, diagnostic, file, process, or runtime effects.

use super::TensorOperationFloorFamily;

/// One recorded family/path limitation and its supporting explanatory text.
///
/// Interpret the fields together: this is reporting data, not a validated capability token.
/// No lookup or execution is performed to establish the status or resolve its evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank2ReductionReadinessRow {
    /// Operation category shared with the tensor operation floor; this table selects
    /// only rank-two matrix multiplication and reductions, not every family variant.
    pub family: TensorOperationFloorFamily,
    /// Named reporting path, not a guarantee that its backend is present or enabled.
    pub path: Rank2ReductionReadinessPath,
    /// Coarse recorded limitation; does not derive admission from narrower target slices.
    pub status: Rank2ReductionReadinessStatus,
    /// Free-text responsibility label, not a Rust symbol or a backend registration key.
    pub owner: &'static str,
    /// Recorded gap before a stronger native or output-checked claim; descriptive prose,
    /// not a rejection reason produced by lowering or execution.
    pub gap: &'static str,
    /// Uninterpreted repository-path/item anchor retained with the row.
    /// Some paths predate crate separation; this field is not checked or resolved here.
    pub evidence: &'static str,
}

/// GPU-facing reporting categories, independent of target availability and command support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rank2ReductionReadinessPath {
    /// WGSL shader-source emission category; source emission is not device execution.
    WgslText,
    /// LLVM IR text category; naming runtime imports is not linked execution.
    LlvmText,
    /// Host/provider-directed CUDA placement, launch, and copy/readback category.
    /// The enum value alone does not supply that provider or an executable route.
    CudaDirected,
}

impl Rank2ReductionReadinessPath {
    /// Stable lower-case spelling, used in test failure messages and
    /// reports. This fixed label is not localized and does not query backend availability.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::WgslText => "wgsl-text",
            Self::LlvmText => "llvm-text",
            Self::CudaDirected => "cuda-directed",
        }
    }
}

/// Recorded class of missing evidence for an operation family/path pair.
///
/// No variant grants full readiness, schedules work, or proves an executor supports the family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rank2ReductionReadinessStatus {
    /// Native support is recorded for a narrower slice, with broader systems coverage
    /// still outstanding. The row's gap text retains the selected baseline, not a live query
    /// of the current target/rank/layout support table.
    NativeSystemsCheckedDebt,
    /// Import/probe-only boundary recorded for opaque tensor runtime helpers;
    /// this status makes no native-lowering or linked, output-checked execution claim.
    RuntimeImportOnly,
    /// Host/provider integration is recorded as blocking device placement,
    /// launch, copy/readback, or lifecycle evidence for the family.
    HostProviderBlocked,
}

impl Rank2ReductionReadinessStatus {
    /// Stable lower-case spelling, used in test failure messages and
    /// reports. This fixed label is not localized and does not query backend availability.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeSystemsCheckedDebt => "native systems checked debt",
            Self::RuntimeImportOnly => "runtime import only",
            Self::HostProviderBlocked => "host provider blocked",
        }
    }
}

/// Six immutable records in stored presentation order, not admission or execution priority.
///
/// There is currently one row for each pair of the two selected families and three paths.
/// Other `TensorOperationFloorFamily` variants are outside this table, not implicitly ready.
/// Coverage tests check pair presence; no constructor enforces uniqueness or agreement
/// with sibling tables.
pub const RANK2_REDUCTION_READINESS_ROWS: &[Rank2ReductionReadinessRow] = &[
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        path: Rank2ReductionReadinessPath::WgslText,
        status: Rank2ReductionReadinessStatus::NativeSystemsCheckedDebt,
        owner: "radix MIR GPU/tensor systems",
        gap: "WGSL native systems support only proves rank-1 f32 device-view elementwise arithmetic; rank-2 matmul still needs multi-axis indexing, inner-dimension accumulation, output-shape, and storage-view proof before shader-source readiness.",
        evidence: "crates/radix/src/mir/tensor_systems_target.rs::TENSOR_SYSTEMS_TARGET_ROWS",
    },
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Reductions,
        path: Rank2ReductionReadinessPath::WgslText,
        status: Rank2ReductionReadinessStatus::NativeSystemsCheckedDebt,
        owner: "radix MIR GPU/tensor systems",
        gap: "WGSL native systems support lacks reduction-axis, accumulator, broadcast/softmax, synchronization, and reduced-output-shape proof; current native rows stop at rank-1 elementwise arithmetic.",
        evidence: "crates/radix/src/mir/tensor_systems_target.rs::TENSOR_SYSTEMS_TARGET_ROWS",
    },
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        path: Rank2ReductionReadinessPath::LlvmText,
        status: Rank2ReductionReadinessStatus::RuntimeImportOnly,
        owner: "runtime helper consumer",
        gap: "LLVM text can name the tensor_matmul runtime helper over opaque tensor handles, but that is an import/probe boundary, not native loop/vector lowering or linked output-checked execution.",
        evidence: "crates/radix/src/mir/llvm_text/tensor.rs::TensorCall::MatMul",
    },
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Reductions,
        path: Rank2ReductionReadinessPath::LlvmText,
        status: Rank2ReductionReadinessStatus::RuntimeImportOnly,
        owner: "runtime helper consumer",
        gap: "LLVM text can name tensor_sum and tensor_mean runtime helpers over opaque tensor handles, but reductions are still import/probe-only rather than native lowering or linked output-checked execution.",
        evidence: "crates/radix/src/mir/llvm_text/tensor.rs::TensorCall::Sum",
    },
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        path: Rank2ReductionReadinessPath::CudaDirected,
        status: Rank2ReductionReadinessStatus::HostProviderBlocked,
        owner: "cuda-kernel-emit host/provider path",
        gap: "The GPU workload rung-0 matmul proof has a reference but no output-checked device success; device handle placement, CUDA launch, copy/readback, and provider lifecycle remain outside Radix execution.",
        evidence: "docs/archived/gpu-workload-floor/baseline-ledger.md::rung-0-matmul",
    },
    Rank2ReductionReadinessRow {
        family: TensorOperationFloorFamily::Reductions,
        path: Rank2ReductionReadinessPath::CudaDirected,
        status: Rank2ReductionReadinessStatus::HostProviderBlocked,
        owner: "cuda-kernel-emit host/provider path",
        gap: "The GPU workload rung-1 softmax/reduction path has a reference but no output-checked device success; device reduction/broadcasting plus CUDA launch and readback remain unproven.",
        evidence: "docs/archived/gpu-workload-floor/baseline-ledger.md::rung-1-softmax",
    },
];

/// Borrow all readiness rows in stored presentation order, without filtering by target or feature.
///
/// Returns a `&'static` slice of [`RANK2_REDUCTION_READINESS_ROWS`]: no
/// computation and no allocation, so a caller may hold the slice
/// indefinitely.
#[must_use]
pub fn rank2_reduction_readiness_rows() -> &'static [Rank2ReductionReadinessRow] {
    RANK2_REDUCTION_READINESS_ROWS
}
