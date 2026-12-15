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
pub fn is_elementwise_collection_op(op: MirCollectionOp) -> bool {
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
            // Whole-tensor shift views (`src.shift([...]).edge<via clamp|wrap>()`) are
            // validated by `kernel_shift_view` and lowered per-lane on the device
            // elementwise path; `elementwise_plan` retains a typed barrier.
            | MirCollectionOp::TensorShift
            | MirCollectionOp::TensorRelu
            | MirCollectionOp::TensorGelu
            // Only math functions with elementwise emitter support are plannable.
            // The fusion planner (`named_elementwise_op`) remains fail-closed on
            // ops outside Sqrt/Exp/Tanh (Sin/Cos precedent).
            | MirCollectionOp::TensorMath(
                MirMathFunction::Sqrt
                    | MirMathFunction::Exp
                    | MirMathFunction::Tanh
                    | MirMathFunction::Sin
                    | MirMathFunction::Cos
                    | MirMathFunction::Sign
                    | MirMathFunction::Floor
                    | MirMathFunction::Ceiling
                    | MirMathFunction::Round
                    | MirMathFunction::Truncate
            )
    )
}

/// Whether a collection op is a recipe-bearing op — the closed recipe-op
/// set the plan pass resolves a single `CollectionKernelPlan` for under
/// its dispatch contract (S5-U1: reduction, matmul, and the new transpose;
/// S6-P1: the transformer recipes `TensorSumAxis` / `TensorSoftmax` /
/// `TensorLayerNorm`).
///
/// This is the shared boundary predicate for the single-plan scan
/// (`kernel_plan_for_function`) and the decomposition slice
/// (`crate::kernel_decomposition::decompose_kernel_function`): every op
/// outside it is either an elementwise transform
/// (`is_elementwise_collection_op`) or unplannable (a typed diagnostic).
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
            | MirCollectionOp::TensorLogSumExp
            | MirCollectionOp::TensorLogSumExpVjp
            | MirCollectionOp::TensorLayerNorm
            // The pinned-row inference recipes are recipe boundaries like
            // the transformer ops; their admission and resolution follow the
            // same typed-facts path.
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorIndexedGather
            | MirCollectionOp::TensorIndexedScatter
            | MirCollectionOp::TensorCausalMaskedSoftmax
            | MirCollectionOp::TensorCruxEntropia
            | MirCollectionOp::TensorCruxEntropiaInteger
            | MirCollectionOp::TensorCruxEntropiaIntegerVjp
            | MirCollectionOp::TensorQuantizedMatMul
            | MirCollectionOp::TensorGroupedMatMul
            | MirCollectionOp::TensorBatchedAttention
            | MirCollectionOp::TensorSsmConv1d
            | MirCollectionOp::TensorSsmScan
            | MirCollectionOp::TensorScatterAdd
            | MirCollectionOp::TensorTopk
    )
}

/// Whether a collection op is one of the S6-P1 transformer-shaped recipes — the
/// ops resolved from typed facts. `TensorScatterAdd` resolves through the same typed facts as
/// the transformer recipes. No `CollectionOpContract` variant exists for these operations.
#[must_use]
pub fn is_transformer_recipe_op(op: MirCollectionOp) -> bool {
    matches!(
        op,
        MirCollectionOp::TensorSumAxis
            | MirCollectionOp::TensorSoftmax
            | MirCollectionOp::TensorLogSumExp
            | MirCollectionOp::TensorLogSumExpVjp
            | MirCollectionOp::TensorLayerNorm
            // The inference recipes follow the same
            // `from_transformer_op`-sibling admission path (no
            // `CollectionOpContract` variant exists for them either).
            | MirCollectionOp::TensorRmsNorm
            | MirCollectionOp::TensorRope
            | MirCollectionOp::TensorRopeHalf
            | MirCollectionOp::TensorGather
            | MirCollectionOp::TensorIndexedGather
            | MirCollectionOp::TensorIndexedScatter
            | MirCollectionOp::TensorCausalMaskedSoftmax
            // Cross-entropy is a transformer-shaped recipe: the plan reads
            // the two tensor operands' dims directly (no `CollectionOpContract`
            // variant exists for it).
            | MirCollectionOp::TensorCruxEntropia
            | MirCollectionOp::TensorCruxEntropiaInteger
            | MirCollectionOp::TensorCruxEntropiaIntegerVjp
            // Scatter-add resolves through typed facts like the transformer recipes.
            | MirCollectionOp::TensorScatterAdd
            // Per-slice top-k selection resolves through typed facts and multi-output resources.
            | MirCollectionOp::TensorTopk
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
pub fn is_contract_recipe_op(op: MirCollectionOp) -> bool {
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
