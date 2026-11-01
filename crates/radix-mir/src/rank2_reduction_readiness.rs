//! Code-owned readiness map for rank-2 matmul and reduction systems paths.
//!
//! These rows are capability facts, not behavior: nothing in lowering or
//! execution consults them. They record, per operation family and per path,
//! why inference-shaped tensor work still stops short of a native
//! systems-target claim, so widening support means moving an explicit gate
//! here instead of silently changing an emitter. The paths are WGSL text,
//! LLVM text, and CUDA-directed; the families are rank-2 matmul and
//! reductions.
//!
//! The matrix is complete by construction: every (family, path) pair has
//! exactly one row. Tests cross-check each status against the sibling
//! capability tables — [`crate::tensor_systems_target`],
//! [`crate::tensor_operation_floor`], [`crate::tensor_placement`], and
//! [`crate::inference_blocker_matrix`] — so a status cannot move without the
//! matching evidence moving with it.
//!
//! Pure static data: no computation, no allocation, no diagnostics, no I/O.

use super::TensorOperationFloorFamily;

/// One readiness row: how far one path currently carries one operation
/// family, and what a stronger claim still has to prove.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank2ReductionReadinessRow {
    /// The operation family the row gates (rank-2 matmul or reductions) —
    /// the same family identity the tensor operation floor table uses.
    pub family: TensorOperationFloorFamily,
    /// The GPU-facing path the row describes.
    pub path: Rank2ReductionReadinessPath,
    /// How far that path currently carries the family; the coarse gate the
    /// row pins.
    pub status: Rank2ReductionReadinessStatus,
    /// Free-text label of the surface that owns moving the gate — where the
    /// missing work would land. Not a resolvable symbol.
    pub owner: &'static str,
    /// The blocking facts in prose: what a native or output-checked claim
    /// still owes.
    pub gap: &'static str,
    /// Source anchor (repository path plus item name) where the current
    /// boundary lives; informational for a reader, not machine-read.
    pub evidence: &'static str,
}

/// The GPU-facing path a readiness row describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rank2ReductionReadinessPath {
    /// The WGSL shader-source path.
    WgslText,
    /// The LLVM IR text path.
    LlvmText,
    /// The CUDA-directed path: device placement, kernel launch, and
    /// copy/readback driven by a host provider rather than compiler-emitted
    /// code.
    CudaDirected,
}

impl Rank2ReductionReadinessPath {
    /// Stable lower-case spelling, used in test failure messages and
    /// reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::WgslText => "wgsl-text",
            Self::LlvmText => "llvm-text",
            Self::CudaDirected => "cuda-directed",
        }
    }
}

/// How far a path currently carries an operation family. A status names the
/// class of proof that is still missing; it is not a schedule or a promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rank2ReductionReadinessStatus {
    /// The path has native systems support, but only part of it is proven
    /// (rank-1 elementwise arithmetic); the family's remaining facts are
    /// tracked debt.
    NativeSystemsCheckedDebt,
    /// The path can name runtime helpers over opaque tensor handles — an
    /// import/probe boundary — but has no native lowering and no linked,
    /// output-checked execution.
    RuntimeImportOnly,
    /// The path is blocked on the host/provider side: device handle
    /// placement, kernel launch, copy/readback, or provider lifecycle sit
    /// outside compiler execution.
    HostProviderBlocked,
}

impl Rank2ReductionReadinessStatus {
    /// Stable lower-case spelling, used in test failure messages and
    /// reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::NativeSystemsCheckedDebt => "native systems checked debt",
            Self::RuntimeImportOnly => "runtime import only",
            Self::HostProviderBlocked => "host provider blocked",
        }
    }
}

/// The complete readiness matrix: one row for every (family, path) pair —
/// rank-2 matmul and reductions, each across WGSL text, LLVM text, and
/// CUDA-directed. Tests assert the matrix covers every pair.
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

/// The readiness rows in table order.
///
/// Returns a `&'static` slice of [`RANK2_REDUCTION_READINESS_ROWS`]: no
/// computation and no allocation, so a caller may hold the slice
/// indefinitely.
#[must_use]
pub fn rank2_reduction_readiness_rows() -> &'static [Rank2ReductionReadinessRow] {
    RANK2_REDUCTION_READINESS_ROWS
}
