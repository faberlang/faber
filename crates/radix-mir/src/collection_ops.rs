//! Ordered collection-intrinsic discovery for kernel planning and ABI selection.
//!
//! Reads MIR statements and returns distinct `MirCollectionOp` values in first-use
//! block/statement vector order. Only collection runtime-call statements participate;
//! ordinary calls and terminators do not. This is syntactic discovery, not validation
//! or execution, and it performs no mutation, diagnostics, or external I/O.
//!
//! The dead-result filter delegates to `crate::read_analysis`. When scanning a
//! decomposed slice, callers must provide the original function as read context so a
//! later slice's reads keep earlier results live. Slot IDs must retain the same
//! meaning in both functions. Parameter writes are considered observable according
//! to the read context's parameter list. ABI contract resolution in `abi/contract.rs`
//! and planning in `crate::device_program_plans` consume the resulting operation set;
//! those consumers, not this scan, decide
//! whether the operations have compatible recipes and supported typed shapes.

use crate::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirRuntimeCall, MirStatement, MirStatementKind,
};

/// Extract the operation only from a collection runtime-call statement.
///
/// `None` means another statement/intrinsic kind; arguments and destinations are
/// deliberately not checked, so `Some` does not prove a valid intrinsic signature.
pub(crate) fn statement_collection_op(statement: &MirStatement) -> Option<MirCollectionOp> {
    let MirStatementKind::RuntimeCall {
        call:
            MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                ..
            },
        ..
    } = &statement.kind
    else {
        return None;
    };
    Some(*op)
}

/// Collect distinct live-result operations, preserving first encounter order.
///
/// Reads are resolved in `read_context`, which must share `function`'s slot IDs.
/// Use the original function for a decomposition slice: a result may be consumed
/// by a later slice that is absent from `function` itself. Reads are conservative
/// whole-function base-local reads, not CFG liveness or dead-store analysis. An
/// overwritten result can remain live because any read of its base local suffices.
/// The shared walkers exclude `TensorFill`'s shape-only receiver from value reads.
///
/// Unread local destinations are omitted, except parameter destinations, which
/// are observable writes. Projected local destinations use the same base-local
/// predicate, not projection-level alias analysis. Temp destinations and calls
/// without a destination are retained. This filter does not inspect operation
/// effects and must not be used as a general dead-call elimination pass.
///
/// Deduplication occurs after filtering, so the returned order is first surviving
/// use, not necessarily first syntactic use. Repeated uses carry no multiplicity,
/// operands, or dependency edges in this result. An empty vector means no operations
/// survive this filter, not that the function is effect-free or device-safe.
pub(crate) fn collection_ops_with_read_context(
    function: &MirFunction,
    read_context: &MirFunction,
) -> Vec<MirCollectionOp> {
    let mut ops: Vec<MirCollectionOp> = Vec::new();
    for block in &function.blocks {
        for statement in &block.statements {
            let Some(op) = statement_collection_op(statement) else {
                continue;
            };
            let MirStatementKind::RuntimeCall { destination, .. } = &statement.kind else {
                continue;
            };
            // Do not let an unused reduction choose the contract for an otherwise
            // elementwise body. The shared predicate retains observable writes.
            if destination
                .as_ref()
                .is_some_and(|dest| !crate::read_analysis::place_is_read(read_context, dest))
            {
                continue;
            }
            // Filter before deduplication: a dead first use must not hide a later
            // live use of the same operation or claim its earlier position.
            if !ops.contains(&op) {
                ops.push(op);
            }
        }
    }
    ops
}

/// Discover distinct operations using the function itself as the read context.
///
/// Appropriate for an intact body; a decomposition slice needs
/// `collection_ops_with_read_context` to avoid dropping cross-slice results.
pub(crate) fn collection_ops_for_function(function: &MirFunction) -> Vec<MirCollectionOp> {
    collection_ops_with_read_context(function, function)
}
