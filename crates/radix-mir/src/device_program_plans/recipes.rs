//! Closed-set classification of collection ops and admitted tensor unaries.
//!
//! The predicates here partition [`MirCollectionOp`] into the disjoint
//! classes the device plan pass and the emitters dispatch on: recipe ops
//! (one kernel carries one recipe), the contract-shaped and
//! transformer-shaped subsets of those, the pointwise transforms the
//! generic elementwise kernel body covers, and — for `MirUnOp` — the
//! tensor-level unaries admitted on the device elementwise surface.
//!
//! They are pure enum predicates: no MIR is walked, no validation context
//! is consulted, nothing mutates. The partition is closed by construction —
//! an op that is neither a recipe nor an elementwise transform has no kernel
//! plan at all, and the callers fail closed with a typed diagnostic rather
//! than degrading it to the elementwise kernel. Consumers: the
//! whole-function plan scan (`mapping.rs`), the subchain plan scan
//! (`subchain_resolution.rs`), the decomposition slice, and the emitters'
//! tensor-unary dispatch.

use crate::{MirCollectionOp, MirUnOp};
use radix_types::MirMathFunction;

// ---------------------------------------------------------------------------
// RECIPE CLASSIFICATION
// ---------------------------------------------------------------------------

/// Whether a collection op is a pointwise tensor transform the generic
/// elementwise kernel body covers, and therefore contributes no recipe of
/// its own.
///
/// This is the closed set that decides the no-recipe plan: an op outside it
/// and outside [`is_recipe_op`] has no kernel plan and fails closed with a
/// typed diagnostic — never a silent `CollectionKernelPlan::Elementwise`
/// floor.
///
/// The set is grounded in the emitters' elementwise arms and the reverse-AD
/// op surface the companion materializer consumes (elementwise
/// mul/div/fill): every member is a uniform pointwise transform.
pub(crate) fn is_elementwise_collection_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorAdd
            | MirCollectionOp::TensorSub
            | MirCollectionOp::TensorMul
            | MirCollectionOp::TensorDiv
            | MirCollectionOp::TensorNeg
            | MirCollectionOp::TensorFill
            // Explicit static expansion is a reindexed tensor expression.
            // Fusion remains a typed barrier until its planner represents reindexing.
            | MirCollectionOp::TensorExpand
            | MirCollectionOp::TensorRelu
            | MirCollectionOp::TensorGelu
            // The math functions the Metal elementwise lane lowers per
            // element (`t.sqrt()` / `t.exp()` — the LayerNorm sqrt lane and
            // the softmax/sigmoid exp lane as author-level calls). The other
            // `MirMathFunction` members have no elementwise emitter arm and
            // stay unplannable (the typed refusal above).
            | MirCollectionOp::TensorMath(MirMathFunction::Sqrt | MirMathFunction::Exp)
    )
}

/// Whether a collection op is a recipe-bearing op — the closed recipe-op
/// set the plan pass resolves a single `CollectionKernelPlan` for under its
/// dispatch contract or typed shape facts: the reductions, matmul, and
/// transpose; the axis-reduction / row-softmax / layer-norm transformer
/// recipes; and the pinned-row inference recipes (RMS norm, RoPE, row
/// gather, causal masked softmax, quantized and grouped matmul, batched
/// attention, and the SSM conv/scan pair), which are recipe boundaries like
/// the transformer ops.
///
/// This is the shared boundary predicate for the single-plan scan
/// (`kernel_plan_for_function` in `mapping.rs`) and the decomposition slice
/// ([`crate::kernel_decomposition::decompose_kernel_function`]): every op
/// outside it is either an elementwise transform
/// ([`is_elementwise_collection_op`]) or unplannable (a typed diagnostic).
#[must_use]
pub fn is_recipe_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::Sum
            | MirCollectionOp::TensorMean
            | MirCollectionOp::TensorMax
            | MirCollectionOp::TensorMin
            | MirCollectionOp::TensorMatMul
            | MirCollectionOp::TensorTranspose
            | MirCollectionOp::TensorSumAxis
            | MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorLayerNorm
            // The pinned-row inference recipes are recipe boundaries like
            // the transformer ops; their admission and resolution follow the
            // same typed-facts path.
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorQuantizedMatMul
            | MirCollectionOp::TensorGroupedMatMul
            | MirCollectionOp::TensorBatchedAttention
            | MirCollectionOp::TensorSsmConv1d
            | MirCollectionOp::TensorSsmScan
    )
}

/// Whether a collection op is a transformer-shaped recipe — the recipe ops
/// resolved from the function's typed facts by
/// `CollectionKernelPlan::from_transformer_op` instead of through a
/// `CollectionOpContract`: no contract variant exists for them, so the plan
/// reads the trailing const operands (axis, epsilon) and the operand tensor
/// dims directly. The pinned-row inference recipes (RMS norm, RoPE, row
/// gather, causal masked softmax) follow the same admission path.
#[must_use]
pub fn is_transformer_recipe_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorSumAxis
            | MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorLayerNorm
            // The inference recipes follow the same
            // `from_transformer_op`-sibling admission path (no
            // `CollectionOpContract` variant exists for them either).
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorCausalMaskedSoftmax
    )
}

/// Whether a collection op is a contract-shaped recipe — a recipe resolved
/// through a `CollectionOpContract` (reduction, matmul, rank-2 or batched
/// transpose, quantized or grouped matmul, batched attention, or the SSM
/// conv/scan pair) via `CollectionKernelPlan::from_contract`.
///
/// Transformer recipes ([`is_transformer_recipe_op`]) have no contract
/// variant and resolve through `CollectionKernelPlan::from_transformer_op`,
/// so this predicate is [`is_recipe_op`] minus those.
pub(super) fn is_contract_recipe_op(op: MirCollectionOp) -> bool {
    is_recipe_op(op) && !is_transformer_recipe_op(op)
}

/// Whether a tensor-level unary assign (`MirValueKind::Unary` on a
/// tensor-typed operand) is admitted in the device elementwise surface —
/// the MIR-level admission seam the emitter units dispatch tensor-unary
/// emission from.
///
/// The pre-existing elementwise tensor unaries (`Tanh` / `Relu` / `Gelu`)
/// are joined by `Exp` and `Sqrt` (the softmax exp lane and the layer-norm
/// sqrt/rsqrt lanes as author-level calls) and by `F16Round` (the device
/// K/V f16 register rounding). A unary outside this set on a tensor operand
/// has no elementwise arm and stays fail-closed at the emitters — never a
/// silent fallback.
#[must_use]
pub fn is_admitted_tensor_unary(op: MirUnOp) -> bool {
    matches!(
        op,
        MirUnOp::Tanh | MirUnOp::Relu | MirUnOp::Gelu | MirUnOp::Exp | MirUnOp::Sqrt
            // The device K/V f16 rounding unary (rounding a value through
            // the f16 register format).
            | MirUnOp::F16Round
    )
}
