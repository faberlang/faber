//! Fixed dense-projection shapes and their packed matrix-multiplication plans.
//!
//! This module is currently compiled only for tests by `package::mod`; it has
//! no production device-run caller. It supplies the attention, feed-forward,
//! and logits shapes used by `packed_projection_test.rs`, then delegates plan
//! selection to `radix_kir_lower::kernel_plan::admit_quantized_matmul`.
//!
//! Inputs are element counts and an already decoded storage-layout enum.
//! Selection preserves those counts but does not validate buffer lengths or
//! packed-block alignment. It constructs a plan only: no tensors are loaded,
//! expanded, dispatched, or checked against a device's capabilities here. The
//! caller still owns plan validation and resource/target admission; returning a
//! plan establishes neither. `radix_kir_lower::kernel_plan` owns the plan invariants.

use radix_kir_lower::kernel_plan::{
    CollectionKernelPlan, MatMulShapes, QuantizedMatMulPlan, admit_quantized_matmul,
};
use radix_mir::MirScalarLayout;
use radix_mir::abi::PackedStorageLayout;

/// Matrix extents for one named projection: `(m × k) · (k × n) -> (m × n)`.
///
/// Counts describe logical elements, not bytes or packed blocks. Arbitrary
/// values can be constructed; plan selection does not check shape validity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedProjectionOp {
    /// Descriptive tensor/kernel label; not used to select or validate a plan.
    pub name: &'static str,
    /// Left-hand rows, corresponding to prompt tokens in the fixed inventory.
    pub m: u64,
    /// Contracted dimension shared by left-hand columns and right-hand rows.
    pub k: u64,
    /// Right-hand columns and therefore output columns.
    pub n: u64,
}

/// Fixed SmolLM2-360M-Instruct projection inventory for plan-selection tests.
///
/// Entries are query/key/value, attention output, feed-forward gate/up/down,
/// then logits. Shapes use nine tokens, hidden width 960, head width 64,
/// feed-forward width 2560, and vocabulary size 49152. These are individual
/// matrix shapes, not a complete model graph or a model-file shape check. The
/// tests pin Q5_0 selection and total-weight block divisibility for every entry;
/// they do not prove a device can execute these projections or load that model.
pub const DENSE_PROJECTIONS: &[PackedProjectionOp] = &[
    PackedProjectionOp {
        name: "attn_q",
        m: 9,
        k: 960,
        n: 64,
    },
    PackedProjectionOp {
        name: "attn_k",
        m: 9,
        k: 960,
        n: 64,
    },
    PackedProjectionOp {
        name: "attn_v",
        m: 9,
        k: 960,
        n: 64,
    },
    PackedProjectionOp {
        name: "attn_o",
        m: 9,
        k: 64,
        n: 960,
    },
    PackedProjectionOp {
        name: "ffn_gate",
        m: 9,
        k: 960,
        n: 2560,
    },
    PackedProjectionOp {
        name: "ffn_up",
        m: 9,
        k: 960,
        n: 2560,
    },
    PackedProjectionOp {
        name: "ffn_down",
        m: 9,
        k: 2560,
        n: 960,
    },
    PackedProjectionOp {
        name: "logits",
        m: 9,
        k: 960,
        n: 49152,
    },
];

/// Select a matrix-multiplication plan for `op` and the stored weight layout.
///
/// `F32` selects `TiledMatMul`; every other layout selects `QuantizedMatMul`.
/// Both dense operand scalar layouts are supplied as F32. The name is ignored
/// and the dimensions are copied without checking positivity, packed-block
/// divisibility, buffer sizes, or runtime support. Callers must establish those
/// conditions and call `CollectionKernelPlan::validate` before execution;
/// selection itself is infallible and does not validate the returned recipe.
/// Dense F32 retains the supplied operand layouts; a quantized payload carries
/// the stored layout and logical dimensions, not buffer ownership or bytes.
#[must_use]
pub fn admit_packed_projection(
    op: PackedProjectionOp,
    layout: PackedStorageLayout,
) -> CollectionKernelPlan {
    admit_quantized_matmul(
        layout,
        MatMulShapes {
            m: op.m,
            k: op.k,
            n: op.n,
            left_layout: MirScalarLayout::F32,
            right_layout: MirScalarLayout::F32,
        },
    )
}

/// Test whether a plan is the `QuantizedMatMul` variant.
///
/// This is a variant check, not proof of device support or of the memory used
/// by an eventual execution. Other packed operation variants also return false.
#[must_use]
pub fn is_packed_quantized_matmul(plan: &CollectionKernelPlan) -> bool {
    matches!(plan, CollectionKernelPlan::QuantizedMatMul(_))
}

/// Borrow the plan payload only for the `QuantizedMatMul` variant.
///
/// `None` means any other collection plan, including dense `TiledMatMul` and
/// unrelated operations; it does not denote failed analysis or a missing plan.
#[must_use]
pub fn packed_projection_plan(plan: &CollectionKernelPlan) -> Option<&QuantizedMatMulPlan> {
    match plan {
        CollectionKernelPlan::QuantizedMatMul(quantized) => Some(quantized),
        _ => None,
    }
}

#[cfg(test)]
#[path = "packed_projection_test.rs"]
mod tests;
