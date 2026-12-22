//! Read-side emission for proof-licensed read-only tensor regions (fusion
//! receipts perf-2026-11-04, increment 2): the flat rewrite of bracket
//! reads whose object is a bound region root, and the call rewrite to the
//! region variants of admitted callees. The analysis admits only reads and
//! calls these rewrites cover, so a bound root never falls back to the
//! tensor (a variant has none).

use super::{CodegenError, ExprEmitter, HirExpression, HirExpressionKind};
use radix_hir::HirCallArg;

/// Rewrite `root[indices]` as a flat snapshot read. An axis index whose
/// proven interval fits the axis's literal dimension (increment-1 facts) is
/// read unchecked; every other axis is checked against its own dimension with
/// `index_get`'s fault text, after all indices are evaluated. `Ok(None)` keeps
/// the caller's checked `index_get` (the root is not region-bound here).
pub(super) fn rewrite_read(
    emitter: &mut ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
) -> Result<Option<()>, CodegenError> {
    let Some(root) = region_root(emitter, object) else {
        return Ok(None);
    };
    let Some((flat, dims, access)) = emitter.codegen.read_region_binding(root) else {
        return Ok(None);
    };
    let Some(indices) = super::read_region::flat_indices(index, dims.len(), emitter.types) else {
        return Err(CodegenError {
            message: "read-region root read has no flat index form".to_owned(),
            args: Vec::new(),
        });
    };
    let unproven = unproven_axes(emitter, &indices, &dims);
    match access {
        super::RegionAccess::Snapshot => {
            emitter.writer.write(&flat);
            emitter.writer.write("[");
            write_flat_offset(emitter, &indices, &dims, &unproven)?;
            emitter.writer.write(" as usize]");
        }
        // A borrowed dense region reads through the runtime helper, which
        // traps with `index_get`'s own fault text on an unproven axis. A read
        // whose every axis a range loop proves is in bounds for the admitted
        // shape: it skips the helper and adds the walked coordinate to the
        // row-major base bound once per iteration.
        super::RegionAccess::Dense => {
            if !unproven.iter().any(|axis| *axis)
                && let Some(base) =
                    super::range_index_proof::read_base_name(emitter, root, &indices)
                && let Some((last, _)) = indices.split_last()
            {
                emitter.writer.write(&flat);
                emitter.writer.write(".at(");
                emitter.writer.write(&base);
                emitter.writer.write(" + (");
                emitter.expr(last)?;
                emitter.writer.write(") as usize)");
                return Ok(Some(()));
            }
            emitter.writer.write(&flat);
            emitter.writer.write(".at_checked(&[");
            for (position, index) in indices.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write("(");
                emitter.expr(index)?;
                emitter.writer.write(") as i64");
            }
            emitter.writer.write("], &[");
            for (position, dim) in dims.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                emitter
                    .writer
                    .write(&super::render_dim(emitter.codegen, *dim));
            }
            emitter.writer.write("], &[");
            for (position, axis) in unproven.iter().enumerate() {
                if position > 0 {
                    emitter.writer.write(", ");
                }
                emitter.writer.write(if *axis { "true" } else { "false" });
            }
            emitter.writer.write("])");
        }
    }
    Ok(Some(()))
}

/// Rewrite a call whose argument at the admitted position is the bound
/// region root into a call to the callee's queued region variant. `None`
/// keeps the ordinary call path.
pub(super) fn rewrite_call(
    emitter: &mut ExprEmitter<'_, '_>,
    callee: &HirExpression,
    args: &[HirCallArg],
) -> Result<Option<()>, CodegenError> {
    let HirExpressionKind::Path(def) = callee.kind else {
        return Ok(None);
    };
    let Some(position) = emitter.codegen.read_region_callee_position(def) else {
        return Ok(None);
    };
    let Some(arg) = args.get(position) else {
        return Ok(None);
    };
    let Some(root) = region_root(emitter, &arg.expr) else {
        return Ok(None);
    };
    let Some((flat, _, _)) = emitter.codegen.read_region_binding(root) else {
        return Ok(None);
    };
    let name = emitter.codegen.queue_read_region_variant(def, position);
    emitter.writer.write(&name);
    emitter.writer.write("(");
    for (index, arg) in args.iter().enumerate() {
        if index > 0 {
            emitter.writer.write(", ");
        }
        if index == position {
            emitter.writer.write("&");
            emitter.writer.write(&flat);
        } else {
            emitter.expr(&arg.expr)?;
        }
    }
    emitter.writer.write(")");
    Ok(Some(()))
}

/// The region-root definition behind a bracket object, when it is a plain
/// (non-projected) path to one.
fn region_root(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> Option<radix_hir::DefId> {
    let HirExpressionKind::Path(def) = &expr.kind else {
        return None;
    };
    if emitter.codegen.alias_bind_has_projected_source(*def) {
        return None;
    }
    Some(emitter.codegen.alias_bind_root(*def))
}

/// Per axis, whether the index is not proven to fit `[0, dim-1]`
/// (increment-1 facts); such an axis keeps a checked read.
fn unproven_axes(
    emitter: &ExprEmitter<'_, '_>,
    indices: &[&HirExpression],
    dims: &[super::RegionDim],
) -> Vec<bool> {
    indices
        .iter()
        .zip(dims)
        .map(|(index, dim)| {
            // A literal axis keeps the incremented interval proof; a size
            // parameter's run-time extent is proven only by a range-loop fact
            // whose end term is that same parameter.
            !super::range_index_proof::axis_proven(emitter.codegen, emitter.types, index, *dim)
        })
        .collect()
}

/// The row-major flat offset through the runtime helper: array literals
/// isolate each index expression from the cast and the arithmetic, so the
/// emitter never fights expression precedence. All proven axes keep the plain
/// offset; any unproven axis routes through the per-axis checked helper.
fn write_flat_offset(
    emitter: &mut ExprEmitter<'_, '_>,
    indices: &[&HirExpression],
    dims: &[super::RegionDim],
    unproven: &[bool],
) -> Result<(), CodegenError> {
    let checked = unproven.iter().any(|axis| *axis);
    emitter.writer.write(if checked {
        "faber::tensor::flat_offset_checked(&["
    } else {
        "faber::tensor::flat_offset(&["
    });
    for (position, index) in indices.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        emitter.writer.write("(");
        emitter.expr(index)?;
        emitter.writer.write(") as i64");
    }
    emitter.writer.write("], &[");
    for (position, dim) in dims.iter().enumerate() {
        if position > 0 {
            emitter.writer.write(", ");
        }
        emitter
            .writer
            .write(&super::render_dim(emitter.codegen, *dim));
    }
    emitter.writer.write("]");
    if checked {
        emitter.writer.write(", &[");
        for (position, axis) in unproven.iter().enumerate() {
            if position > 0 {
                emitter.writer.write(", ");
            }
            emitter.writer.write(if *axis { "true" } else { "false" });
        }
        emitter.writer.write("]");
    }
    emitter.writer.write(")");
    Ok(())
}
