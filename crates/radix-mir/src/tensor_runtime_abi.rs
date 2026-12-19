//! Descriptive coverage of the MIR tensor runtime boundary, not an ABI wire schema.
//!
//! Rows distinguish interpreter value carriage, execution, recoverable failures, and output
//! from text-target import-name probes. Runtime values live in `radix-mir-values` and
//! operation dispatch in the backends; concrete host ABI symbols and signatures are owned elsewhere. Physical
//! kernel parameter and resource contracts live in `crate::abi`, not in these facet rows. An
//! import row is not evidence that a generated program can link or execute tensor operations.
//!
//! Accessors return immutable static data for reports and tests without diagnostics or I/O.
//! The table is sparse and does not validate programs or discover compiled-in backends.
//! Evidence strings are not resolved or run here; several name paths absent from the current
//! source tree. Runtime behavior is not verified by these accessors. Broader operation
//! categories are recorded in `tensor_operation_floor`.

/// One recorded facet/consumer claim about the tensor runtime boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorRuntimeAbiRow {
    /// Runtime responsibility for which this row records coverage.
    pub facet: TensorRuntimeAbiFacet,
    /// Consumer boundary described by the row, independent of feature availability.
    pub target: TensorRuntimeAbiTarget,
    /// Execution or probe-only evidence level; not a runtime admission decision.
    pub status: TensorRuntimeAbiStatus,
    /// Uninterpreted source/test reference, not a checked link or result from running that test.
    pub evidence: &'static str,
}

/// Distinct runtime responsibilities; satisfying one does not establish the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRuntimeAbiFacet {
    /// Representation of a tensor value in the executing consumer.
    ValueCarrier,
    /// Evaluation of tensor operations rather than merely naming their imports.
    OperationExecution,
    /// Reporting a tensor failure through the consumer's recoverable error surface.
    /// This category does not specify a wire error code, exception representation, or signature.
    RecoverableFailure,
    /// Delivery of tensor-derived results to an observable output boundary.
    ObservableOutput,
    /// Runtime import/symbol naming, without a claim of execution.
    RuntimeImport,
}

impl TensorRuntimeAbiFacet {
    /// Return the fixed reporting label for this runtime responsibility.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ValueCarrier => "tensor value carrier",
            Self::OperationExecution => "tensor operation execution",
            Self::RecoverableFailure => "recoverable tensor failure",
            Self::ObservableOutput => "observable tensor output",
            Self::RuntimeImport => "tensor runtime import",
        }
    }
}

/// Consumer categories tracked for runtime-boundary coverage, not target registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRuntimeAbiTarget {
    /// The MIR interpreter and its in-process value/operation boundary.
    MirStepper,
    /// The WebAssembly text import probe category.
    WasmText,
    /// The LLVM text runtime-symbol probe category.
    LlvmText,
}

impl TensorRuntimeAbiTarget {
    /// Return the fixed reporting label for this consumer category.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MirStepper => "mir-stepper",
            Self::WasmText => "wasm-text",
            Self::LlvmText => "llvm-text",
        }
    }
}

/// Strength of the row's runtime-boundary claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRuntimeAbiStatus {
    /// Execution coverage is recorded for the named facet and consumer.
    Executable,
    /// Only import/symbol probing is recorded; linking and execution are not established.
    ImportProbeOnly,
}

impl TensorRuntimeAbiStatus {
    /// Return the fixed reporting label for this evidence level.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Executable => "executable",
            Self::ImportProbeOnly => "import/probe-only",
        }
    }
}

/// Recorded runtime-boundary claims in presentation order, not a full facet/target matrix.
///
/// Interpreter execution facets and text-target import facets are deliberately separate.
/// Missing rows establish no capability; these records are not executable ABI signatures.
/// In particular, execution facets do not imply that every tensor operation is implemented;
/// operation-family and target restrictions must be considered separately.
pub const TENSOR_RUNTIME_ABI_ROWS: &[TensorRuntimeAbiRow] = &[
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::ValueCarrier,
        target: TensorRuntimeAbiTarget::MirStepper,
        status: TensorRuntimeAbiStatus::Executable,
        evidence: "crates/radix/src/mir/runner/value.rs::Value::Tensor",
    },
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::OperationExecution,
        target: TensorRuntimeAbiTarget::MirStepper,
        status: TensorRuntimeAbiStatus::Executable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_runtime_abi_success_path",
    },
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::RecoverableFailure,
        target: TensorRuntimeAbiTarget::MirStepper,
        status: TensorRuntimeAbiStatus::Executable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_reports_tensor_runtime_abi_negative_index_failure",
    },
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::ObservableOutput,
        target: TensorRuntimeAbiTarget::MirStepper,
        status: TensorRuntimeAbiStatus::Executable,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_runtime_abi_success_path",
    },
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::RuntimeImport,
        target: TensorRuntimeAbiTarget::WasmText,
        status: TensorRuntimeAbiStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorRuntimeAbiRow {
        facet: TensorRuntimeAbiFacet::RuntimeImport,
        target: TensorRuntimeAbiTarget::LlvmText,
        status: TensorRuntimeAbiStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
];

/// Borrow all declared runtime-boundary rows without checking a runtime or toolchain.
#[must_use]
pub fn tensor_runtime_abi_rows() -> &'static [TensorRuntimeAbiRow] {
    TENSOR_RUNTIME_ABI_ROWS
}
