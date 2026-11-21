//! Descriptive operation-family coverage for MIR tensor consumers.
//!
//! The required-family list groups collection operations, unary activations, and host gradient
//! handles for capability reporting and tests. Rows distinguish runner execution, import-name
//! probes, structural dumps, and unimplemented coverage. They do not select a backend, validate
//! MIR, or grant permission to execute an operation. `tensor_systems_target` records narrower
//! target/rank/layout selections; `tensor_operation_parity` records indexed-access parity.
//! The families are a reporting taxonomy, not an exhaustive inventory of tensor intrinsics:
//! operations such as expansion and transpose are not classified by `mir_ops()` here.
//! Operation-specific well-formedness checks live in `crate::validate`, and execution dispatch
//! lives in `radix-mir-interpreter`; neither is derived from these records.
//!
//! Accessors return immutable static slices with no I/O or diagnostics. The table is sparse:
//! not every family has a row for every target, and a missing row supplies no support claim.
//! Evidence is stored text, not a resolved source link or a test result checked by this module;
//! several strings name paths absent from the current source tree. The reported execution
//! claims are not verified by these accessors, and table-content assertions do not execute
//! operations.

use super::MirCollectionOp;

/// One recorded family/target coverage claim; not an executable capability check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorOperationFloorRow {
    /// Operation category to which this row applies.
    pub family: TensorOperationFloorFamily,
    /// Consumer or consumer group being described, not a compiled-in target guarantee.
    pub target: TensorOperationFloorTarget,
    /// Strength of the recorded claim; probes and dumps are not execution support.
    pub status: TensorOperationFloorStatus,
    /// Uninterpreted source/test reference or explanation retained with the claim.
    /// Its presence alone does not establish that the referenced path exists or the proof ran.
    pub evidence: &'static str,
}

/// Semantic operation categories used by the coverage floor.
///
/// The mapping to `MirCollectionOp` is intentionally partial for non-collection dispatch.
/// A family's name describes its purpose; only `mir_ops()` specifies its listed collection
/// members. Neither the name nor a coverage row establishes support for every related op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOperationFloorFamily {
    /// Tensor allocation and construction from a flat element sequence.
    Construction,
    /// Flattening a tensor into a host-visible sequence.
    FlattenOutput,
    /// Retrieving tensor dimension information.
    Shape,
    /// Tensor element reads and writes.
    IndexedAccess,
    /// Tensor addition, subtraction, multiplication, and division.
    ElementwiseArithmetic,
    /// Sum, mean, maximum, and minimum reductions.
    Reductions,
    /// Matrix multiplication of rank-two tensors.
    Rank2MatMul,
    /// Unary and collection-dispatched activations grouped by purpose, not dispatch form.
    /// `mir_ops()` lists `TensorGelu` and `TensorRelu`, but not `MirUnOp` variants such as
    /// square root or exponential, which use `MirValueKind::Unary`.
    Activations,
    /// Collection-dispatched normalization operations: layer normalization and softmax.
    Normalizations,
    /// Host gradient-buffer creation, accumulation, reading, and zeroing.
    /// These use a separate gradient intrinsic/host surface, so `mir_ops()` is empty.
    /// That empty slice means no collection-op mapping, not missing gradient support.
    GradientHandles,
}

impl TensorOperationFloorFamily {
    /// Return the fixed human-readable family label without consulting a locale.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Construction => "construction/from-flat",
            Self::FlattenOutput => "flatten/output",
            Self::Shape => "shape",
            Self::IndexedAccess => "indexed access",
            Self::ElementwiseArithmetic => "elementwise arithmetic",
            Self::Reductions => "reductions",
            Self::Rank2MatMul => "rank-2 matmul",
            Self::Activations => "activations",
            Self::Normalizations => "normalizations",
            Self::GradientHandles => "gradient-handles",
        }
    }

    /// Return the explicitly listed collection-op members in declared order.
    ///
    /// Unary activation variants are not included. Gradient handles return an empty slice
    /// because they are not collection operations; this is not a support-status query.
    /// The list is identical for all targets, even those with unimplemented coverage rows.
    #[must_use]
    pub fn mir_ops(self) -> &'static [MirCollectionOp] {
        match self {
            Self::Construction => &[
                MirCollectionOp::TensorCreate,
                MirCollectionOp::TensorFromFlat,
            ],
            Self::FlattenOutput => &[MirCollectionOp::TensorFlatten],
            Self::Shape => &[MirCollectionOp::TensorShape],
            Self::IndexedAccess => &[MirCollectionOp::TensorGet, MirCollectionOp::TensorSet],
            Self::ElementwiseArithmetic => &[
                MirCollectionOp::TensorAdd,
                MirCollectionOp::TensorSub,
                MirCollectionOp::TensorMul,
                MirCollectionOp::TensorDiv,
            ],
            Self::Reductions => &[
                MirCollectionOp::Sum,
                MirCollectionOp::TensorMean,
                MirCollectionOp::TensorMax,
                MirCollectionOp::TensorMin,
            ],
            Self::Rank2MatMul => &[MirCollectionOp::TensorMatMul],
            // Value-level unary operations have a separate dispatch path. Including the
            // collection-dispatched activations keeps this reporting group independent of
            // whether lowering represents an activation as a value or a runtime call.
            Self::Activations => &[MirCollectionOp::TensorGelu, MirCollectionOp::TensorRelu],
            Self::Normalizations => &[
                MirCollectionOp::TensorLayerNorm,
                MirCollectionOp::TensorSoftmax,
            ],
            // Host gradient handles have no collection-op identity. An empty mapping keeps
            // coverage accounting without inventing collection operations for that ABI.
            Self::GradientHandles => &[],
        }
    }
}

/// Consumer categories in the coverage table, independent of target feature availability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOperationFloorTarget {
    /// Execution by the MIR interpreter.
    MirStepper,
    /// The LLVM text probe category; not a native executable route.
    LlvmText,
    /// The WebAssembly text probe category; imports alone do not execute tensors.
    WasmText,
    /// Structural MIR text dumping, without operation execution.
    SexpDump,
    /// Aggregate systems-target category refined by `tensor_systems_target` rows.
    NativeSystemsTargets,
}

impl TensorOperationFloorTarget {
    /// Return the fixed consumer-category spelling used in reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::MirStepper => "mir-stepper",
            Self::LlvmText => "llvm-text",
            Self::WasmText => "wasm-text",
            Self::SexpDump => "sexp-dump",
            Self::NativeSystemsTargets => "native-systems-targets",
        }
    }
}

/// Evidence level recorded for a family/consumer pair; no admission logic is attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOperationFloorStatus {
    /// The row records execution coverage in the MIR interpreter.
    MirExecutable,
    /// Only import/symbol probe coverage is recorded, not executable lowering.
    ImportProbeOnly,
    /// Only structural rendering is recorded, not execution.
    StructuralDump,
    /// The table explicitly records coverage as not delivered for this category.
    CheckedDebt,
}

impl TensorOperationFloorStatus {
    /// Return the fixed reporting label for this evidence level.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MirExecutable => "mir-executable",
            Self::ImportProbeOnly => "import/probe-only",
            Self::StructuralDump => "structural dump",
            Self::CheckedDebt => "checked debt",
        }
    }
}

/// Required reporting categories in presentation order.
///
/// Membership requests coverage accounting; it does not assert that all targets implement
/// each family or that each family maps to collection operations.
pub const REQUIRED_TENSOR_OPERATION_FLOOR_FAMILIES: &[TensorOperationFloorFamily] = &[
    TensorOperationFloorFamily::Construction,
    TensorOperationFloorFamily::FlattenOutput,
    TensorOperationFloorFamily::Shape,
    TensorOperationFloorFamily::IndexedAccess,
    TensorOperationFloorFamily::ElementwiseArithmetic,
    TensorOperationFloorFamily::Reductions,
    TensorOperationFloorFamily::Rank2MatMul,
    TensorOperationFloorFamily::Activations,
    TensorOperationFloorFamily::Normalizations,
    TensorOperationFloorFamily::GradientHandles,
];

/// Recorded family/target claims in presentation order, not a complete cross-product.
///
/// Interpret each row with its status. More specific systems-target rows can describe a
/// delivered subset even when the broad systems category remains `CheckedDebt`. The indexed
/// access entries cite the parity table but are stored independently: this constant is not
/// computed from that table, and the accessor does not reconcile the two.
pub const TENSOR_OPERATION_FLOOR_ROWS: &[TensorOperationFloorRow] = &[
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_shape_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Construction,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_shape_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::FlattenOutput,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_shape_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Shape,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/tensor_operation_parity.rs::INDEXED_ACCESS_PARITY",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/tensor_operation_parity.rs::INDEXED_ACCESS_PARITY",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/tensor_operation_parity.rs::INDEXED_ACCESS_PARITY",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/tensor_operation_parity.rs::INDEXED_ACCESS_PARITY",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::IndexedAccess,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_arithmetic_elementwise_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::ElementwiseArithmetic,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_arithmetic_reduction_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Reductions,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_arithmetic_matmul_fixture",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Rank2MatMul,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix-mir-interpreter — MirUnOp dispatch (ReLU, Sqrt, Exp, Log, …) + TensorGelu (MirCollectionOp) dispatch via runtime.rs tensor_gelu",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol — activation runtime symbols are imported but not yet lowered",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name — activation host imports are declared but not yet lowered",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs — MirUnOp variants are dumped as unary op labels; activation ops follow the same pattern",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Activations,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/tensor-systems-timeline/CAMPAIGN.md::Stage 9 - Kernel And Systems Target Lowering",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix-mir-interpreter/src/runtime.rs — TensorLayerNorm dispatched via manual shape-loops (d-p-10-layernorm U2)",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorOperationFloorTarget::LlvmText,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-10-layernorm.md::Non-goals — No device-native layernorm kernels; LLVM text lowering deferred",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorOperationFloorTarget::WasmText,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-10-layernorm.md::Non-goals — No device-native layernorm kernels; Wasm text lowering deferred",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorOperationFloorTarget::SexpDump,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-10-layernorm.md::Non-goals — LayerNorm is non-dumpable composite until s-expression policy exists",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::Normalizations,
        target: TensorOperationFloorTarget::NativeSystemsTargets,
        status: TensorOperationFloorStatus::CheckedDebt,
        evidence: "docs/factory/mir-swarm/delivery/d-p-10-layernorm.md::Non-goals — No device-native layernorm kernels; native systems targets deferred",
    },
    TensorOperationFloorRow {
        family: TensorOperationFloorFamily::GradientHandles,
        target: TensorOperationFloorTarget::MirStepper,
        status: TensorOperationFloorStatus::MirExecutable,
        evidence: "crates/radix-mir-interpreter/src/runtime.rs::eval_gradient — in-process gradient-handle dispatch (Create/Accumulate/Read/Zero over opaque handle storage); proof: crates/radix-mir-interpreter/src/lib_test.rs::runner_gradient_handle_create_accumulate_read_zero_round_trip",
    },
];

/// Borrow the required-family list in its declared order; no filtering or discovery occurs.
#[must_use]
pub fn required_tensor_operation_floor_families() -> &'static [TensorOperationFloorFamily] {
    REQUIRED_TENSOR_OPERATION_FLOOR_FAMILIES
}

/// Borrow all recorded coverage rows, including probe-only and unimplemented categories.
#[must_use]
pub fn tensor_operation_floor_rows() -> &'static [TensorOperationFloorRow] {
    TENSOR_OPERATION_FLOOR_ROWS
}
