//! Elementwise arithmetic on numeric lists for the Swift backend.
//!
//! Faber's `+ - * /` on numeric lists apply per element, pair operands by
//! position, require equal length, and broadcast a scalar on either side (the
//! law the Go and TypeScript backends already implement). Swift's own `+` on
//! arrays is concatenation, so a bare operator with an array operand is never
//! emitted: every list operand is lowered here or fails closed with a
//! structured issue.

use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBinOp, HirExpression};
use radix_types::{Primitive, Type, TypeId};

use super::{exact, generate_expr};

/// Strip aliases and references to the structural type of `ty`.
fn peel(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

/// How an operand relates to list arithmetic.
enum ListShape {
    /// Not a list-family operand.
    Scalar,
    /// An array-backed list-family value with this element type.
    Array(TypeId),
}

fn list_shape(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> ListShape {
    let Some(ty) = expr.ty else {
        return ListShape::Scalar;
    };
    match codegen.ty(peel(codegen, ty)) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Queue(element)
        | Type::BoundedQueue { element, .. }
        | Type::Stack(element)
        | Type::BoundedStack { element, .. }
        | Type::Vector(element, _) => ListShape::Array(*element),
        _ => ListShape::Scalar,
    }
}

/// Whether `op` is an operator that Swift would otherwise emit bare.
fn is_list_sensitive_op(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

fn is_plain_numeric(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.ty(peel(codegen, ty)),
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

fn is_decimal_numeric(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.ty(peel(codegen, ty)),
        Type::SizedNumeric(_, width) if width.is_decimal()
    )
}

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &str, detail: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("Swift lista arithmetic is not lowered: {detail}"),
        vec![DiagnosticArg::new("issue", issue)],
    )
}

fn unsupported(issue: &str, detail: &str) -> CodegenError {
    CodegenError {
        message: format!("Swift lista arithmetic is not lowered: {detail}"),
        args: vec![DiagnosticArg::new("issue", issue)],
    }
}

/// Lower a binary operator with a list-family operand, if it has one.
///
/// Returns `Ok(false)` when neither operand is a list, leaving the ordinary
/// operator lowering to the caller. `Add`, `Sub`, `Mul` and `Div` over array
/// operands with a plain numeric element lower elementwise; any other
/// list-operand shape fails closed.
pub(super) fn try_generate_lista_arithmetic(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_list_sensitive_op(op) {
        return Ok(false);
    }
    let (lhs_shape, rhs_shape) = (list_shape(codegen, lhs), list_shape(codegen, rhs));
    let (lhs_element, rhs_element) = match (&lhs_shape, &rhs_shape) {
        (ListShape::Scalar, ListShape::Scalar) => return Ok(false),
        (ListShape::Array(l), ListShape::Array(r)) => (Some(*l), Some(*r)),
        (ListShape::Array(l), ListShape::Scalar) => (Some(*l), None),
        (ListShape::Scalar, ListShape::Array(r)) => (None, Some(*r)),
    };
    let token = match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Hadamard
            if matches!(
                (&lhs_shape, &rhs_shape),
                (ListShape::Array(_), ListShape::Array(_))
            ) =>
        {
            "*"
        }
        HirBinOp::HadamardDiv
            if matches!(
                (&lhs_shape, &rhs_shape),
                (ListShape::Array(_), ListShape::Array(_))
            ) =>
        {
            "/"
        }
        _ => {
            return Err(not_yet(
                "swift_lista_operator_unsupported",
                "only + - * / apply elementwise to lists",
            ));
        }
    };
    let Some(element) = lhs_element.or(rhs_element).map(|ty| peel(codegen, ty)) else {
        return Ok(false);
    };
    if !is_plain_numeric(codegen, element) {
        return Err(not_yet(
            "swift_lista_element_unsupported",
            "elementwise arithmetic needs a plain numeric element type",
        ));
    }
    // WHY: a decimal element is a scaled-integer carrier. `+` and `-` are
    // exact on same-scale carriers, but a bare `*` / `/` skips the rescale
    // (scale 8 × scale 8 is scale 16), and this lowering has none.
    if matches!(
        op,
        HirBinOp::Mul | HirBinOp::Div | HirBinOp::Hadamard | HirBinOp::HadamardDiv
    ) && is_decimal_numeric(codegen, element)
    {
        return Err(not_yet(
            "swift_lista_decimal_unsupported",
            "decimal elementwise * and / need the scale rescale",
        ));
    }
    if let (Some(l), Some(r)) = (lhs_element, rhs_element)
        && peel(codegen, l) != peel(codegen, r)
    {
        return Err(unsupported(
            "swift_lista_element_mismatch",
            "list operands have different element types",
        ));
    }
    for (operand, shape) in [(lhs, &lhs_shape), (rhs, &rhs_shape)] {
        if matches!(shape, ListShape::Scalar)
            && operand.ty.is_none_or(|ty| peel(codegen, ty) != element)
        {
            return Err(unsupported(
                "swift_lista_scalar_unsupported",
                "a broadcast scalar must have the list's element type",
            ));
        }
    }
    let element_swift = type_to_swift(codegen, element)?;
    writer.write(&format!("({{ () -> [{element_swift}] in "));
    write_operand_binding(codegen, "__left", lhs, &lhs_shape, &element_swift, writer)?;
    write_operand_binding(codegen, "__right", rhs, &rhs_shape, &element_swift, writer)?;
    match (&lhs_shape, &rhs_shape) {
        (ListShape::Array(_), ListShape::Array(_)) => {
            let message = if op == HirBinOp::Add {
                "list add length mismatch"
            } else {
                "list elementwise length mismatch"
            };
            writer.write(&format!(
                "if __left.count != __right.count {{ faberFail({message:?}, 70) }}; return zip(__left, __right).map {{ "
            ));
            if matches!(op, HirBinOp::Hadamard | HirBinOp::HadamardDiv)
                && exact::shape_of_type_id(codegen, element).is_some()
            {
                let helper = if op == HirBinOp::Hadamard {
                    "faberXMul(Int128($0), Int128($1))"
                } else {
                    "faberXDiv(Int128($0), Int128($1))"
                };
                let site = radix_hir::HirStoreSite {
                    kind: radix_hir::HirStoreKind::Element,
                    slot: None,
                    inferred_from: None,
                    inferred_text: None,
                };
                exact::write_cell_landing(codegen, element, &site, helper, writer)?;
            } else {
                writer.write(&format!("$0 {token} $1"));
            }
            writer.write(" } })()");
        }
        (ListShape::Array(_), _) => {
            writer.write(&format!("return __left.map {{ $0 {token} __right }} }})()"));
        }
        _ => {
            writer.write(&format!("return __right.map {{ __left {token} $0 }} }})()"));
        }
    }
    Ok(true)
}

fn write_operand_binding(
    codegen: &SwiftCodegen<'_>,
    name: &str,
    operand: &HirExpression,
    shape: &ListShape,
    element_swift: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(shape, ListShape::Array(_)) {
        writer.write(&format!("let {name}: [{element_swift}] = "));
    } else {
        writer.write(&format!("let {name}: {element_swift} = "));
    }
    generate_expr(codegen, operand, writer)?;
    writer.write("; ");
    Ok(())
}

/// Whether this list/queue/stack `⊙`/`⊘` expression emits through `exact_int`
/// helpers.
pub(super) fn uses_exact_helper(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let radix_hir::HirExpressionKind::Binary(HirBinOp::Hadamard | HirBinOp::HadamardDiv, lhs, rhs) =
        &expr.kind
    else {
        return false;
    };
    let (ListShape::Array(lhs_elem), ListShape::Array(rhs_elem)) =
        (list_shape(codegen, lhs), list_shape(codegen, rhs))
    else {
        return false;
    };
    let elem = peel(codegen, lhs_elem);
    elem == peel(codegen, rhs_elem)
        && is_plain_numeric(codegen, elem)
        && exact::shape_of_type_id(codegen, elem).is_some()
}

#[cfg(test)]
#[path = "list_arithmetic_test.rs"]
mod tests;
