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
//! Replacements preserve statement positions, source spans, and operand evaluation order, with
//! fresh value IDs above the function's existing assignments. The pass mutates only the supplied
//! function, emits no diagnostics, and performs no file access or tool execution.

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
/// destination. Host bodies must retain the storage-preserving intrinsic. Validate the resulting
/// program before handing it to a consumer that requires `ValidatedMir`.
///
/// # Panics
///
/// Value-ID arithmetic uses unchecked `u32` additions. With overflow checks enabled, an existing
/// maximum ID of `u32::MAX` or exhaustion while reserving replacements panics. Callers must leave
/// enough ID space for every replacement and its next-ID increment; wrapping is not a supported
/// allocation policy when overflow checks are disabled.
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
/// whole-buffer forwarding. A successful match reserves one ID from the caller's counter.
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
