//! Tensor shape-list holes in `forma` (reshape) and `expande` (expanded) calls.
//!
//! A shape argument such as `[_, 2]` reaches the Go emitter as an array
//! literal holding a `HirArrayElement::Infer`. Go has no lowering for the
//! hole as an ordinary argument, so these two tensor calls resolve it here and
//! pass the carrier a concrete `[]int`, as the Rust leaf does:
//!
//! - `forma`: the hole is the receiver's element count divided by the product
//!   of the other extents (Rust `forma_with_holes`, solved at run time). A zero
//!   product is underdetermined and panics; a non-divisible count falls
//!   through to `Forma`'s own element-count panic.
//! - `expande`: the hole is the extent of the same axis of the call's checked
//!   result tensor shape (Rust `expanded_with_witness`).
//!
//! INVARIANTS
//! ==========
//! - Exactly one hole is resolved. Two or more holes keep the fail-closed
//!   `go_shape_inference_hole_unresolved` error (Rust reports them as an
//!   underdetermined shape for `forma`; the checker is expected to reject them).
//! - Explicit extents are evaluated once, after the receiver.

use super::{
    CodeWriter, CodegenError, GoCodegen, HirArrayElement, HirExpression, HirExpressionKind,
    MethodCall, Primitive, Type, collection, dim_source, expr_return_type, floor_div_source,
    generate_expr_for_go_type, generate_narrowed_use_expr, normalize_receiver_type, types,
};
use radix_types::{IndexExpr, RuntimeExtentId, TypeId};

/// The shape list of a `forma` / `expande` call when it contains a hole.
fn holed_shape_elements<'a>(
    receiver: &HirExpression,
    method: &str,
    args: &'a [radix_hir::HirCallArg],
    codegen: &GoCodegen<'_>,
) -> Option<&'a [HirArrayElement]> {
    if !matches!(method, "reshape" | "expande") || args.len() != 1 {
        return None;
    }
    let ty = receiver.ty?;
    let (_, payload) = codegen.types.peel_access_marker(ty);
    if !matches!(
        normalize_receiver_type(codegen.types.get(payload), codegen.types),
        Type::Tensor(..)
    ) {
        return None;
    }
    let HirExpressionKind::Array(elements) = &args[0].expr.kind else {
        return None;
    };
    elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
        .then_some(elements.as_slice())
}

/// Lower a one-hole `forma` / `expande` shape argument. Returns `Ok(false)`
/// when the call is not such a call.
pub(super) fn try_generate_shape_hole_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    call: &MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method = codegen.resolve_symbol(call.method);
    let Some(elements) = holed_shape_elements(receiver, method, call.args, codegen) else {
        return Ok(false);
    };
    let hole_count = elements
        .iter()
        .filter(|element| matches!(element, HirArrayElement::Infer(_)))
        .count();
    if hole_count != 1
        || elements
            .iter()
            .any(|e| matches!(e, HirArrayElement::Spread(_)))
    {
        return Err(collection::shape_hole_error());
    }

    let go_ty = match call.result_ty {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => expr_return_type(receiver, codegen)?,
    };
    let recv = codegen.temp_name('t', receiver.id.0);
    let dims = format!("{recv}_dims");
    let int_ty: TypeId = codegen.types.primitive(Primitive::Int);

    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { ");
    writer.write(&recv);
    writer.write(" := ");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write("; ");

    // The hole is written as `0` first; the resolution below overwrites it.
    let hole_axis = elements
        .iter()
        .position(|element| matches!(element, HirArrayElement::Infer(_)))
        .unwrap_or_default();
    writer.write(&dims);
    writer.write(" := []int{");
    for (axis, element) in elements.iter().enumerate() {
        if axis > 0 {
            writer.write(", ");
        }
        match element {
            HirArrayElement::Expr(expr) => {
                generate_expr_for_go_type(codegen, expr, int_ty, writer)?;
            }
            HirArrayElement::Infer(_) | HirArrayElement::Spread(_) => writer.write("0"),
        }
    }
    writer.write("}; ");

    if method == "reshape" {
        let count = format!("{recv}_n");
        let known = format!("{recv}_known");
        let trap = crate::trap_form::fail(codegen, "tensor shape hole is underdetermined");
        writer.write(&format!(
            "{count} := 1; for _, d := range {recv}.Magnitudines() {{ {count} *= d }}; \
             {known} := 1; for i, d := range {dims} {{ if i != {hole_axis} {{ {known} *= d }} }}; \
             if {known} == 0 {{ {trap} }}; \
             {dims}[{hole_axis}] = {count} / {known}; return {recv}.Forma({dims}) }}()"
        ));
    } else {
        let witness = result_witness_dimension(codegen, call.result_ty, elements.len(), hole_axis)
            .and_then(|dim| witness_source(codegen, dim, receiver, &recv, 0))
            .ok_or_else(collection::shape_hole_error)?;
        writer.write(&format!(
            "{dims}[{hole_axis}] = {witness}; return {recv}.Expande({dims}) }}()"
        ));
    }
    Ok(true)
}

/// The checked result tensor's extent at `axis`, when its rank is `rank`.
fn result_witness_dimension(
    codegen: &GoCodegen<'_>,
    result_ty: Option<TypeId>,
    rank: usize,
    axis: usize,
) -> Option<radix_types::IndexId> {
    let (_, payload) = codegen.types.peel_access_marker(result_ty?);
    let Type::Tensor(_, shape) = normalize_receiver_type(codegen.types.get(payload), codegen.types)
    else {
        return None;
    };
    let IndexExpr::Tuple(dims) = codegen.types.get_index(*shape) else {
        return None;
    };
    (dims.len() == rank).then(|| dims[axis])
}

/// A Go `int` expression for one result-shape extent: a literal, a scalar
/// binding, a tensor-binding axis, an axis of the (temp-bound) receiver, or an
/// affine / exact-divide expression over those.
fn witness_source(
    codegen: &GoCodegen<'_>,
    dim: radix_types::IndexId,
    receiver: &HirExpression,
    receiver_temp: &str,
    depth: usize,
) -> Option<String> {
    if depth > codegen.types.index_count() {
        return None;
    }
    match codegen.types.get_index(dim) {
        IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis { expression, axis })
            if *expression == receiver.id.0 =>
        {
            Some(format!("{receiver_temp}.Magnitudines()[{axis}]"))
        }
        IndexExpr::Runtime(RuntimeExtentId::TensorBindingAxis { binding, axis }) => {
            let name = codegen.known_def_name(*binding)?;
            Some(format!("{name}.Magnitudines()[{axis}]"))
        }
        IndexExpr::Affine { base, offset } => {
            let base = witness_source(codegen, *base, receiver, receiver_temp, depth + 1)?;
            Some(match *offset {
                0 => base,
                offset if offset < 0 => format!("({base} - {})", offset.unsigned_abs()),
                offset => format!("({base} + {offset})"),
            })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = witness_source(codegen, *lhs, receiver, receiver_temp, depth + 1)?;
            let rhs = witness_source(codegen, *rhs, receiver, receiver_temp, depth + 1)?;
            Some(format!("({lhs} + {rhs})"))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = witness_source(codegen, *lhs, receiver, receiver_temp, depth + 1)?;
            let rhs = witness_source(codegen, *rhs, receiver, receiver_temp, depth + 1)?;
            Some(format!("({lhs} - {rhs})"))
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let numerator =
                witness_source(codegen, *numerator, receiver, receiver_temp, depth + 1)?;
            Some(floor_div_source(&numerator, *divisor))
        }
        _ => dim_source(dim, codegen, depth),
    }
}
