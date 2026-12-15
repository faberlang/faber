//! Descriptive parity records for tensor indexed access across consumers.
//!
//! `INDEXED_ACCESS_PARITY` maps `TensorGet`/`TensorSet` to reported support levels, separating
//! lowering and interpreter execution from rank-one device views, import probes, and dumps.
//! `tensor_operation_floor` reuses this category in its broader operation taxonomy. These
//! rows do not validate calls, enforce rank restrictions, or select an available backend.
//! The family groups reads and writes together; it does not encode separate status for each
//! operation, element layout, bounds case, or runtime failure. Consult `crate::validate` for
//! call checking and `crate::literal_indexed_access` for literal-coordinate device proofs.
//!
//! Accessors borrow immutable static data without diagnostics or I/O. Evidence strings are
//! not resolved or executed here; several name paths absent from the current source tree.
//! Execution parity is not verified by reading the rows. An absent family/target row establishes
//! no capability, and a support row does not establish cross-target numerical equivalence.

use super::MirCollectionOp;

/// Declared target/status row for one tensor operation family.
///
/// This is a descriptive record, with no constructor-time consistency checks between its
/// target, status, and evidence. Interpret it at the named consumer boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorOperationParityRow {
    /// Operation category; currently only indexed reads and writes are tracked.
    pub family: TensorOperationFamily,
    /// Consumer being compared, not proof of its availability in the current binary.
    pub target: TensorParityTarget,
    /// Recorded support level, including restrictions or non-executing probe coverage.
    pub status: TensorParityStatus,
    /// Uninterpreted source/test reference; not a checked link or an execution certificate.
    pub evidence: &'static str,
}

/// Operation category for which this table records consumer-by-consumer parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorOperationFamily {
    /// Tensor element reads (`TensorGet`) and writes (`TensorSet`).
    IndexedAccess,
}

impl TensorOperationFamily {
    /// Return the collection operations classified by this family, in read/write order.
    #[must_use]
    pub fn mir_ops(self) -> &'static [MirCollectionOp] {
        match self {
            Self::IndexedAccess => &[MirCollectionOp::TensorGet, MirCollectionOp::TensorSet],
        }
    }

    /// Return the fixed operation-family description used in reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::IndexedAccess => "TensorGet/TensorSet indexed access",
        }
    }
}

/// Target or target family covered by a parity row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorParityTarget {
    /// Reference Rust runtime operations.
    RustRuntime,
    /// Translation into tensor MIR operations, not their subsequent execution.
    MirLowering,
    /// MIR interpreter execution.
    MirStepper,
    /// LLVM text import/symbol probing.
    LlvmText,
    /// WebAssembly text import probing.
    WasmText,
    /// Metal shader text emission, with the restrictions of its row status.
    MetalText,
    /// WGSL shader text emission, with the restrictions of its row status.
    WgslText,
    /// Structural MIR text dumping.
    SexpDump,
}

impl TensorParityTarget {
    /// Return the fixed consumer spelling used by parity reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::RustRuntime => "rust-runtime",
            Self::MirLowering => "mir-lowering",
            Self::MirStepper => "mir-stepper",
            Self::LlvmText => "llvm-text",
            Self::WasmText => "wasm-text",
            Self::MetalText => "metal-text",
            Self::WgslText => "wgsl-text",
            Self::SexpDump => "sexp-dump",
        }
    }
}

/// Recorded coverage level for a tensor operation family at one consumer boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorParityStatus {
    /// The row records support at the named consumer boundary, not universal target parity.
    Support,
    /// Coverage is limited to rank-one device views; this is not general tensor support.
    Rank1DeviceViewSupport,
    /// Only runtime import/symbol probing is recorded, without execution.
    ImportProbeOnly,
    /// Only structural rendering is recorded, without execution.
    StructuralDump,
}

impl TensorParityStatus {
    /// Return the fixed display label, preserving any support restriction.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Support => "support",
            Self::Rank1DeviceViewSupport => "rank-1 device-view support",
            Self::ImportProbeOnly => "import/probe-only",
            Self::StructuralDump => "structural dump",
        }
    }
}

/// Indexed-access claims in presentation order.
///
/// Rows describe different boundaries; `Support` for MIR lowering is not an execution proof,
/// and rank-one device-view support does not admit arbitrary shapes or layouts. The array
/// order is for presentation, not a preference order for choosing an execution target.
pub const INDEXED_ACCESS_PARITY: &[TensorOperationParityRow] = &[
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::RustRuntime,
        status: TensorParityStatus::Support,
        evidence: "crates/faber/src/tensor_test.rs::ponde_reports_out_of_bounds_and_negative_index",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::MirLowering,
        status: TensorParityStatus::Support,
        evidence: "crates/radix/src/mir/lower_test.rs::lowers_tensor_bracket_access_to_tensor_runtime_ops",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::MirStepper,
        status: TensorParityStatus::Support,
        evidence: "crates/radix/src/mir/runner_test.rs::runner_runs_tensor_indexed_access",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::LlvmText,
        status: TensorParityStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/llvm_text/symbols.rs::runtime_symbol",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::WasmText,
        status: TensorParityStatus::ImportProbeOnly,
        evidence: "crates/radix/src/mir/wasm_text/import_names.rs::runtime_import_name",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::MetalText,
        status: TensorParityStatus::Rank1DeviceViewSupport,
        evidence: "crates/radix/src/mir/metal_text_test.rs::indexed_tensor_view_metal_text_target_emits_output_view_copy",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::WgslText,
        status: TensorParityStatus::Rank1DeviceViewSupport,
        evidence: "crates/radix/src/mir/wgsl_text_test.rs::indexed_tensor_view_wgsl_text_target_emits_output_view_copy",
    },
    TensorOperationParityRow {
        family: TensorOperationFamily::IndexedAccess,
        target: TensorParityTarget::SexpDump,
        status: TensorParityStatus::StructuralDump,
        evidence: "crates/radix/src/mir/dump.rs::collection_op",
    },
];

/// Borrow the complete declared indexed-access row set; no runtime probing occurs.
#[must_use]
pub fn indexed_access_parity() -> &'static [TensorOperationParityRow] {
    INDEXED_ACCESS_PARITY
}
