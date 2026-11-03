//! Rank-extension broadcast metadata derived from MIR tensor additions.
//!
//! Owns the shape triple and declaration returned by `rank_extension_broadcast_fact`, not tensor
//! type inference or storage layout. The query reads a function and its matching validation type
//! arena, returning at most one distinct operand/result shape triple. Only `TensorAdd` calls whose
//! two operands resolve through local bindings participate; equal-shape additions need no fact.
//! An unequal pair must add exactly one leading axis and keep the higher-rank shape as its result.
//!
//! Unsupported pairs and conflicting triples return `MirAbiError` without a partial result.
//! Skipped operands are not validated, and no signature or side table is populated automatically.
//! The scan allocates shape vectors but does not mutate MIR, emit diagnostics, or perform I/O.
//! Tensor shape decoding lives in `tensor_type`; launch geometry lives in `abi::contract`.
//! A broadcast fact alone establishes neither valid buffer bounds nor target support.

use crate::{
    MirAbiError, MirCollectionOp, MirFunction, MirRuntimeCall, MirStatementKind,
    MirValidationContext, collection_ops::statement_collection_op, local_ty::operand_local_ty,
    tensor_type::tensor_literal_dims,
};
use serde::{Deserialize, Serialize};

/// Shape relation carried with a tensor addition, independent of source spelling.
///
/// This describes the supported relation, not proof that an arbitrary manually constructed
/// shape triple satisfies it. Use [`rank_extension_broadcast_fact`] to derive a checked fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirBroadcastDeclaration {
    /// Replicate the lower-rank operand across one new leading axis of its peer.
    ///
    /// Either operand may have the higher rank. Its trailing dimensions must equal the
    /// entire lower-rank shape, and the result must have the higher-rank shape; for example,
    /// `[B, D] + [D] -> [B, D]`. This does not describe singleton-axis expansion within a rank.
    RankExtension,
}

/// Literal operand and result shapes for one rank-extension tensor addition.
///
/// Shapes retain call argument order: `lhs_shape` is not necessarily the higher-rank shape.
/// Facts returned by [`rank_extension_broadcast_fact`] satisfy the declaration and result-shape
/// relation. Public fields and deserialization do not enforce those relations on their own.
/// Empty dimension vectors mean rank zero, not an unknown shape; zero extents are literal values,
/// not runtime markers. Neither case is rejected by the shape relation itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirRankExtensionBroadcast {
    /// First call operand's literal dimensions, in axis order; may be the lower-rank shape.
    pub lhs_shape: Vec<u64>,
    /// Second call operand's literal dimensions, in axis order; may be the higher-rank shape.
    pub rhs_shape: Vec<u64>,
    /// Literal result dimensions, equal to whichever operand has the higher rank.
    pub result_shape: Vec<u64>,
    /// Relation that a consumer must preserve when indexing the lower-rank operand.
    pub declaration: MirBroadcastDeclaration,
}

/// Resolve the single distinct rank-extension broadcast fact present in a function.
///
/// `validation` must carry the type arena belonging to `function`. The scan follows stored block
/// and statement order, including unreachable blocks, without mutating either input. Only
/// collection `TensorAdd` runtime calls whose first two operands resolve to local types are
/// considered. Missing operands and operands not resolved by that local-only lookup are skipped.
/// Temporaries, value IDs, and constants therefore cannot contribute a fact. Local-place
/// projections are ignored: the binding's base type is read, not the projected element type.
/// Shape decoding requires a direct tensor type and does not follow aliases around the tensor.
///
/// Equal operand shapes are skipped without checking the call's result shape. `Ok(None)` therefore
/// means no participating unequal-shape addition was found, not that every addition was checked.
/// Repeated identical facts are accepted; argument order is significant when comparing facts.
/// `Ok(Some(fact))` proves that each participating unequal pair has a one-axis rank extension and
/// a result equal to its higher-rank operand. Extent positivity and buffer layout are not checked.
///
/// # Errors
///
/// Returns [`MirAbiError`] if a participating operand or required result type is not a tensor
/// with literal dimensions, if an unequal pair violates the rank-extension/result relation, or
/// if two additions yield different facts. An error aborts the scan rather than returning a
/// partial fact. A bad shape relation uses issue `mir_broadcast_pair_not_rank_extension`;
/// conflicting otherwise valid triples use the generic `mir_abi_error` issue.
///
/// # Panics
///
/// Panics if a type or shape index examined in `validation.types` is out of range. Operand
/// lookup uses local base types, so callers must not use this query to validate projections.
pub fn rank_extension_broadcast_fact(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Result<Option<MirRankExtensionBroadcast>, MirAbiError> {
    let mut found: Option<MirRankExtensionBroadcast> = None;
    for block in &function.blocks {
        for statement in &block.statements {
            if statement_collection_op(statement) != Some(MirCollectionOp::TensorAdd) {
                continue;
            }
            let MirStatementKind::RuntimeCall {
                call: MirRuntimeCall {
                    args, return_ty, ..
                },
                ..
            } = &statement.kind
            else {
                continue;
            };
            let Some(left) = args.first().and_then(|arg| operand_local_ty(function, arg)) else {
                continue;
            };
            let Some(right) = args.get(1).and_then(|arg| operand_local_ty(function, arg)) else {
                continue;
            };
            let left_dims = tensor_literal_dims(left, validation).map_err(MirAbiError::new)?;
            let right_dims = tensor_literal_dims(right, validation).map_err(MirAbiError::new)?;
            // Ordinary elementwise additions do not consume the function's one broadcast fact;
            // their result typing remains the validator's responsibility.
            if left_dims == right_dims {
                continue;
            }
            let result_dims =
                tensor_literal_dims(*return_ty, validation).map_err(MirAbiError::new)?;
            let Some(fact) = classify_rank_extension_pair(&left_dims, &right_dims, &result_dims)
            else {
                return Err(MirAbiError::new(format!(
                    "tensor-tensor add broadcast pair {left_dims:?} + {right_dims:?} → {result_dims:?} is neither same-shape nor a rank extension (S6-C2 A3/A7); the typed broadcast fact cannot be recorded"
                )));
            };
            // A single carried triple cannot describe two different broadcasts, even if both
            // would be individually valid. Refuse rather than silently keep the last one.
            if found.as_ref().is_some_and(|existing| existing != &fact) {
                return Err(MirAbiError::new(format!(
                    "kernel carries conflicting rank-extension broadcast facts ({found:?} vs {fact:?})"
                )));
            }
            found = Some(fact);
        }
    }
    Ok(found)
}

/// Check the one-leading-axis relation without normalizing operand order.
///
/// Returns `None` unless ranks differ by exactly one, the higher shape's suffix equals the
/// lower shape, and the result equals the higher shape. Dimensions are compared as supplied;
/// zero extents and empty lower-rank shapes are not separately rejected here. Keeping argument
/// order in the returned fact lets consumers distinguish which operand needs replicated indexing.
fn classify_rank_extension_pair(
    left_dims: &[u64],
    right_dims: &[u64],
    result_dims: &[u64],
) -> Option<MirRankExtensionBroadcast> {
    let (higher, lower) = match (left_dims.len(), right_dims.len()) {
        (h, l) if h == l + 1 => (left_dims, right_dims),
        (h, l) if l == h + 1 => (right_dims, left_dims),
        _ => return None,
    };
    if lower != &higher[1..] {
        return None;
    }
    if result_dims != higher {
        return None;
    }
    Some(MirRankExtensionBroadcast {
        lhs_shape: left_dims.to_vec(),
        rhs_shape: right_dims.to_vec(),
        result_shape: result_dims.to_vec(),
        declaration: MirBroadcastDeclaration::RankExtension,
    })
}
