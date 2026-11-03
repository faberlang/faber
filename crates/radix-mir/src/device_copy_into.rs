//! Rewrite device tensor copy-into calls into output-buffer forwarding assignments.
//!
//! Host `TensorCopyInto` preserves existing destination storage and copies through its strides.
//! Device recipe planning instead uses a forwarding assignment to associate a result with an output
//! buffer. This pass only constructs that MIR form; fusion and elementwise copy bodies belong to
//! downstream planning and emission, not to this rewrite.
//!
//! `radix-mir-lower` calls this during device-form lowering, before helper composition and final
//! validation. The caller must select device bodies and establish tensor type/size compatibility;
//! this module has no role context or type arena and performs no runtime shape checks. It accepts
//! only an unprojected local destination with a known parameter or local type. Other forms remain
//! unchanged for later validation or the shared device gate to reject.
//!
//! Replacements preserve statement positions and source spans, and clone the already lowered
//! source operand without re-evaluating its producer. Fresh value IDs start above the function's
//! existing assignments when enough ID space remains. The caller must not rely on a runtime call
//! result destination: that field is ignored by the match and absent from the replacement. The pass
//! mutates only the supplied function, emits no diagnostics, and performs no file access or tool
//! execution. Final validation and target planning own acceptance of the resulting assignments.

use crate::local_ty::local_ty;
use crate::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirOperand, MirPlaceBase, MirRuntimeCall,
    MirStatement, MirStatementKind, MirValue, MirValueId, MirValueKind,
};

/// Replace eligible `TensorCopyInto(dest, src)` runtime calls with forwarding `dest = src`.
///
/// Returns the replacement count; zero means no matching, resolvable destination. Eligibility
/// requires exactly two operands, a place destination rooted at an unprojected local, and a type
/// found in parameters or locals (parameters take precedence). The new value has that destination
/// type. The source operand and statement span are preserved; all other statements are untouched.
///
/// Call only for device functions whose tensor sizes and types have already been checked. This
/// function does not check a device role, parameter mode, tensor type, or the runtime call's result
/// destination. Require that result destination to be absent or otherwise unobservable, since the
/// replacement drops it. Host bodies must retain the storage-preserving intrinsic. Validate the
/// resulting program before handing it to a consumer that requires `ValidatedMir`. This is a MIR
/// shape rewrite, not a physical buffer copy or an alias analysis.
///
/// Replacements are collected before mutation, so an overflow panic during discovery leaves the
/// function unchanged. With sufficient ID space, repeating the pass finds no further eligible
/// calls and returns zero.
///
/// # Panics
///
/// Value-ID arithmetic uses unchecked `u32` additions. With overflow checks enabled, an existing
/// maximum ID of `u32::MAX` or exhaustion while reserving replacements panics. The initial scan
/// happens even when there are no copy-into calls. Callers must leave enough ID space for every
/// replacement and its next-ID increment; wrapping is not a supported allocation policy when
/// overflow checks are disabled.
pub fn lower_device_copy_into(function: &mut MirFunction) -> usize {
    let mut next_value = next_value_id(function);
    let mut rewrites = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (statement_index, statement) in block.statements.iter().enumerate() {
            if let Some(assign) = forwarding_assign(function, statement, &mut next_value) {
                rewrites.push((block_index, statement_index, assign));
            }
        }
    }
    // Collect first so destination types come from an immutable view of the complete function;
    // replacing in place afterward preserves ordering and never invalidates stored indices.
    let count = rewrites.len();
    for (block_index, statement_index, assign) in rewrites {
        function.blocks[block_index].statements[statement_index] = assign;
    }
    count
}

/// Build a replacement without mutating the function; `None` leaves the original call intact.
/// Refuse projected and temporary destinations rather than treating a partial storage update as
/// whole-buffer forwarding. A successful match reserves one ID from the caller's counter. The
/// intrinsic's return type and optional result destination are deliberately not used to type the
/// forwarding value; only the destination tensor local supplies that type.
fn forwarding_assign(
    function: &MirFunction,
    statement: &MirStatement,
    next_value: &mut u32,
) -> Option<MirStatement> {
    let MirStatementKind::RuntimeCall {
        call:
            MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
                args,
                ..
            },
        ..
    } = &statement.kind
    else {
        return None;
    };
    let [MirOperand::Place(dest), source] = args.as_slice() else {
        return None;
    };
    let MirPlaceBase::Local(local) = dest.base else {
        return None;
    };
    if !dest.projections.is_empty() {
        return None;
    }
    let ty = local_ty(function, local)?;
    let id = MirValueId(*next_value);
    *next_value += 1;
    Some(MirStatement {
        kind: MirStatementKind::Assign {
            place: dest.clone(),
            value: MirValue {
                id,
                kind: MirValueKind::Operand(source.clone()),
                ty,
                span: statement.span,
            },
        },
        span: statement.span,
    })
}

/// Start above all assignment-defined value IDs, or at zero when there are none. Scanning the full
/// function avoids collisions across blocks; this is not a checked allocator.
fn next_value_id(function: &MirFunction) -> u32 {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. } => Some(value.id.0 + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0)
}
