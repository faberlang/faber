//! Glyph product operator lowering (`⋅`, `×`, `⊗`, `⊙`, `⊘`) for Swift.
//!
//! Vectors lower to `[Element]` and matrices lower to `FaberMatrix<Element>`.
//! Integer contractions accumulate in `Int128` through `faberX*` helpers and
//! apply the destination element policy once at each output cell store.

use super::{exact, generate_expr};
use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBinOp, HirCallArg, HirExpression, HirExpressionKind, HirStoreKind, HirStoreSite,
};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};

const ELEMENT_STORE_SITE: HirStoreSite = HirStoreSite {
    kind: HirStoreKind::Element,
    slot: None,
    inferred_from: None,
    inferred_text: None,
};

#[derive(Clone, Copy)]
enum CarrierKind {
    Vector(TypeId),
    Matrix(TypeId),
}

impl CarrierKind {
    fn element(self) -> TypeId {
        match self {
            Self::Vector(element) | Self::Matrix(element) => element,
        }
    }
}

fn peel(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        let (_, inner_after_access) = codegen.types.peel_access_marker(ty);
        ty = inner_after_access;
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn classify_carrier(codegen: &SwiftCodegen<'_>, ty: Option<TypeId>) -> Option<CarrierKind> {
    let ty = peel(codegen, ty?);
    match codegen.types.get(ty) {
        Type::Vector(element, _) => Some(CarrierKind::Vector(*element)),
        Type::Matrix(element, _) => Some(CarrierKind::Matrix(*element)),
        _ => None,
    }
}

fn output_element_type(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    fallback: TypeId,
) -> TypeId {
    let Some(ty) = expr.ty else {
        return fallback;
    };
    match classify_carrier(codegen, Some(ty)) {
        Some(carrier) => carrier.element(),
        None => peel(codegen, ty),
    }
}

fn is_exact_element(codegen: &SwiftCodegen<'_>, element: TypeId) -> bool {
    !is_decimal_element(codegen, element) && exact::shape_of_type_id(codegen, element).is_some()
}

fn is_decimal_element(codegen: &SwiftCodegen<'_>, element: TypeId) -> bool {
    matches!(
        codegen.types.get(peel(codegen, element)),
        Type::SizedNumeric(_, width) if width.is_decimal()
    )
}

fn reject_decimal_element(
    codegen: &SwiftCodegen<'_>,
    input_element: TypeId,
    output_element: TypeId,
) -> Result<(), CodegenError> {
    if is_decimal_element(codegen, input_element) || is_decimal_element(codegen, output_element) {
        return Err(CodegenError::not_yet(
            "Swift glyph product is not lowered: decimal arithmetic needs the scale rescale",
            vec![DiagnosticArg::new(
                "issue",
                "swift_glyph_decimal_unsupported",
            )],
        ));
    }
    Ok(())
}

fn write_term_mul(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    left: &str,
    right: &str,
    writer: &mut CodeWriter,
) {
    if is_exact_element(codegen, element) {
        writer.write(&format!("faberXMul(Int128({left}), Int128({right}))"));
    } else {
        writer.write(&format!("({left} * {right})"));
    }
}

fn write_term_div(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    left: &str,
    right: &str,
    writer: &mut CodeWriter,
) {
    if is_exact_element(codegen, element) {
        writer.write(&format!("faberXDiv(Int128({left}), Int128({right}))"));
    } else {
        writer.write(&format!("({left} / {right})"));
    }
}

fn write_acc_add(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    acc: &str,
    write_rhs: impl FnOnce(&mut CodeWriter),
    writer: &mut CodeWriter,
) {
    if is_exact_element(codegen, element) {
        writer.write(&format!("faberXAdd({acc}, "));
        write_rhs(writer);
        writer.write(")");
    } else {
        writer.write(&format!("{acc} + "));
        write_rhs(writer);
    }
}

fn write_cell_store(
    codegen: &SwiftCodegen<'_>,
    output_element: TypeId,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_exact_element(codegen, output_element) {
        exact::write_cell_landing(codegen, output_element, &ELEMENT_STORE_SITE, value, writer)
    } else {
        writer.write(value);
        Ok(())
    }
}

fn write_acc_type(codegen: &SwiftCodegen<'_>, element: TypeId, swift_element: &str) -> String {
    if is_exact_element(codegen, element) {
        "Int128".to_owned()
    } else {
        swift_element.to_owned()
    }
}

fn write_vector_dot(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    let acc_swift = write_acc_type(codegen, input_element, &in_swift);
    writer.write(&format!(
        "({{ () -> {out_swift} in let __left: [{in_swift}] = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: [{in_swift}] = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; if __left.count != __right.count {{ faberFail(\"vector productum shape mismatch\", 70) }}; var __total: {acc_swift} = 0; for __i in 0..<__left.count {{ __total = "
    ));
    write_acc_add(
        codegen,
        input_element,
        "__total",
        |writer| {
            write_term_mul(
                codegen,
                input_element,
                "__left[__i]",
                "__right[__i]",
                writer,
            )
        },
        writer,
    );
    writer.write(" }; return ");
    write_cell_store(codegen, output_element, "__total", writer)?;
    writer.write(" })()");
    Ok(())
}

fn write_matrix_matmul(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    let acc_swift = write_acc_type(codegen, input_element, &in_swift);
    writer.write(&format!(
        "({{ () -> FaberMatrix<{out_swift}> in let __left: FaberMatrix<{in_swift}> = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: FaberMatrix<{in_swift}> = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; let __rows = __left.rows; let __inner = __left.cols; let __cols = __right.cols; if __inner != __right.rows {{ faberFail(\"matrix productum shape mismatch\", 70) }}; var __out: [{out_swift}] = []; __out.reserveCapacity(__rows * __cols); for __i in 0..<__rows {{ for __j in 0..<__cols {{ var __total: {acc_swift} = 0; for __k in 0..<__inner {{ __total = "
    ));
    write_acc_add(
        codegen,
        input_element,
        "__total",
        |writer| {
            write_term_mul(
                codegen,
                input_element,
                "__left.data[__i * __inner + __k]",
                "__right.data[__k * __cols + __j]",
                writer,
            );
        },
        writer,
    );
    writer.write(" }; __out.append(");
    write_cell_store(codegen, output_element, "__total", writer)?;
    writer.write(") } }; return FaberMatrix(data: __out, rows: __rows, cols: __cols) })()");
    Ok(())
}

fn write_matrix_vector_product(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    let acc_swift = write_acc_type(codegen, input_element, &in_swift);
    writer.write(&format!(
        "({{ () -> [{out_swift}] in let __left: FaberMatrix<{in_swift}> = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: [{in_swift}] = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; let __rows = __left.rows; let __cols = __left.cols; if __cols != __right.count {{ faberFail(\"matrix application shape mismatch\", 70) }}; var __out: [{out_swift}] = []; __out.reserveCapacity(__rows); for __i in 0..<__rows {{ var __total: {acc_swift} = 0; for __k in 0..<__cols {{ __total = "
    ));
    write_acc_add(
        codegen,
        input_element,
        "__total",
        |writer| {
            write_term_mul(
                codegen,
                input_element,
                "__left.data[__i * __cols + __k]",
                "__right[__k]",
                writer,
            );
        },
        writer,
    );
    writer.write(" }; __out.append(");
    write_cell_store(codegen, output_element, "__total", writer)?;
    writer.write(") }; return __out })()");
    Ok(())
}

fn write_vector_matrix_product(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    let acc_swift = write_acc_type(codegen, input_element, &in_swift);
    writer.write(&format!(
        "({{ () -> [{out_swift}] in let __left: [{in_swift}] = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: FaberMatrix<{in_swift}> = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; let __rows = __right.rows; let __cols = __right.cols; if __left.count != __rows {{ faberFail(\"matrix productum shape mismatch\", 70) }}; var __out: [{out_swift}] = []; __out.reserveCapacity(__cols); for __j in 0..<__cols {{ var __total: {acc_swift} = 0; for __i in 0..<__rows {{ __total = "
    ));
    write_acc_add(
        codegen,
        input_element,
        "__total",
        |writer| {
            write_term_mul(
                codegen,
                input_element,
                "__left[__i]",
                "__right.data[__i * __cols + __j]",
                writer,
            );
        },
        writer,
    );
    writer.write(" }; __out.append(");
    write_cell_store(codegen, output_element, "__total", writer)?;
    writer.write(") }; return __out })()");
    Ok(())
}

fn write_cross_component(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    left_a: &str,
    right_a: &str,
    left_b: &str,
    right_b: &str,
    writer: &mut CodeWriter,
) {
    if is_exact_element(codegen, element) {
        writer.write("faberXSub(");
        write_term_mul(codegen, element, left_a, right_a, writer);
        writer.write(", ");
        write_term_mul(codegen, element, left_b, right_b, writer);
        writer.write(")");
    } else {
        writer.write(&format!("({left_a} * {right_a}) - ({left_b} * {right_b})"));
    }
}

fn write_vector_cross(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    writer.write(&format!(
        "({{ () -> [{out_swift}] in let __left: [{in_swift}] = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: [{in_swift}] = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(
        "; if __left.count != 3 || __right.count != 3 { faberFail(\"vector transversum shape mismatch\", 70) }",
    );
    for (index, (a, b, c, d)) in [(1, 2, 2, 1), (2, 0, 0, 2), (0, 1, 1, 0)]
        .into_iter()
        .enumerate()
    {
        writer.write(&format!("; let __v{index} = "));
        write_cross_component(
            codegen,
            input_element,
            &format!("__left[{a}]"),
            &format!("__right[{b}]"),
            &format!("__left[{c}]"),
            &format!("__right[{d}]"),
            writer,
        );
    }
    writer.write("; return [");
    for index in 0..3 {
        if index > 0 {
            writer.write(", ");
        }
        write_cell_store(codegen, output_element, &format!("__v{index}"), writer)?;
    }
    writer.write("] })()");
    Ok(())
}

fn write_vector_outer(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    writer.write(&format!(
        "({{ () -> FaberMatrix<{out_swift}> in let __left: [{in_swift}] = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: [{in_swift}] = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; let __rows = __left.count; let __cols = __right.count; var __out: [{out_swift}] = []; __out.reserveCapacity(__rows * __cols); for __lv in __left {{ for __rv in __right {{ let __cell = "
    ));
    write_term_mul(codegen, input_element, "__lv", "__rv", writer);
    writer.write("; __out.append(");
    write_cell_store(codegen, output_element, "__cell", writer)?;
    writer.write(") } }; return FaberMatrix(data: __out, rows: __rows, cols: __cols) })()");
    Ok(())
}

fn write_matrix_hadamard(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    writer.write(&format!(
        "({{ () -> FaberMatrix<{out_swift}> in let __left: FaberMatrix<{in_swift}> = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: FaberMatrix<{in_swift}> = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; if __left.rows != __right.rows || __left.cols != __right.cols {{ faberFail(\"matrix hadamard shape mismatch\", 70) }}; var __out: [{out_swift}] = []; __out.reserveCapacity(__left.data.count); for __i in 0..<__left.data.count {{ let __cell = "
    ));
    if op == HirBinOp::Hadamard {
        write_term_mul(
            codegen,
            input_element,
            "__left.data[__i]",
            "__right.data[__i]",
            writer,
        );
    } else {
        write_term_div(
            codegen,
            input_element,
            "__left.data[__i]",
            "__right.data[__i]",
            writer,
        );
    }
    writer.write("; __out.append(");
    write_cell_store(codegen, output_element, "__cell", writer)?;
    writer.write(") }; return FaberMatrix(data: __out, rows: __left.rows, cols: __left.cols) })()");
    Ok(())
}

fn write_vector_hadamard(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    input_element: TypeId,
    output_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let in_swift = type_to_swift(codegen, input_element)?;
    let out_swift = type_to_swift(codegen, output_element)?;
    writer.write(&format!(
        "({{ () -> [{out_swift}] in let __left: [{in_swift}] = "
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __right: [{in_swift}] = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; if __left.count != __right.count {{ faberFail(\"vector hadamard shape mismatch\", 70) }}; var __out: [{out_swift}] = []; __out.reserveCapacity(__left.count); for __i in 0..<__left.count {{ let __cell = "
    ));
    if op == HirBinOp::Hadamard {
        write_term_mul(
            codegen,
            input_element,
            "__left[__i]",
            "__right[__i]",
            writer,
        );
    } else {
        write_term_div(
            codegen,
            input_element,
            "__left[__i]",
            "__right[__i]",
            writer,
        );
    }
    writer.write("; __out.append(");
    write_cell_store(codegen, output_element, "__cell", writer)?;
    writer.write(") }; return __out })()");
    Ok(())
}

/// Emit `⋅`, `×`, `⊗`, `⊙`, and `⊘` over `vector` and `matrix` operands.
pub(super) fn try_generate_binary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(lhs_carrier) = classify_carrier(codegen, lhs.ty) else {
        return Ok(false);
    };
    let Some(rhs_carrier) = classify_carrier(codegen, rhs.ty) else {
        return Ok(false);
    };
    let input_element = lhs_carrier.element();
    let output_element = output_element_type(codegen, expr, input_element);
    match (op, lhs_carrier, rhs_carrier) {
        (HirBinOp::Dot, CarrierKind::Vector(_), CarrierKind::Vector(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_dot(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, CarrierKind::Matrix(_), CarrierKind::Matrix(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_matrix_matmul(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, CarrierKind::Matrix(_), CarrierKind::Vector(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_matrix_vector_product(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (HirBinOp::Dot, CarrierKind::Vector(_), CarrierKind::Matrix(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_matrix_product(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (HirBinOp::Cross, CarrierKind::Vector(_), CarrierKind::Vector(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_cross(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (HirBinOp::TensorProduct, CarrierKind::Vector(_), CarrierKind::Vector(_)) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_outer(codegen, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (
            HirBinOp::Hadamard | HirBinOp::HadamardDiv,
            CarrierKind::Matrix(_),
            CarrierKind::Matrix(_),
        ) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_matrix_hadamard(codegen, op, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        (
            HirBinOp::Hadamard | HirBinOp::HadamardDiv,
            CarrierKind::Vector(_),
            CarrierKind::Vector(_),
        ) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_hadamard(codegen, op, lhs, rhs, input_element, output_element, writer)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Emit `vector.dot(other)` and `matrix.matmul(other)` using the same
/// contraction paths as `⋅`.
pub(super) fn try_generate_method(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [other] = args else {
        return Ok(false);
    };
    let name = radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(method));
    let Some(lhs_carrier) = classify_carrier(codegen, receiver.ty) else {
        return Ok(false);
    };
    let Some(rhs_carrier) = classify_carrier(codegen, other.expr.ty) else {
        return Ok(false);
    };
    let input_element = lhs_carrier.element();
    let output_element = output_element_type(codegen, expr, input_element);
    match (name, lhs_carrier, rhs_carrier) {
        (
            Some(radix_intrinsics::IntrinsicId::Dot),
            CarrierKind::Vector(_),
            CarrierKind::Vector(_),
        ) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_vector_dot(
                codegen,
                receiver,
                &other.expr,
                input_element,
                output_element,
                writer,
            )?;
            Ok(true)
        }
        (
            Some(radix_intrinsics::IntrinsicId::Matmul),
            CarrierKind::Matrix(_),
            CarrierKind::Matrix(_),
        ) => {
            reject_decimal_element(codegen, input_element, output_element)?;
            write_matrix_matmul(
                codegen,
                receiver,
                &other.expr,
                input_element,
                output_element,
                writer,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Whether this expression lowers through `glyph_product` with an exact
/// integer element carrier (requiring `exact_int` helpers).
pub(super) fn uses_exact_helper(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let Some(lhs_carrier) = classify_carrier(codegen, lhs.ty) else {
                return false;
            };
            let Some(rhs_carrier) = classify_carrier(codegen, rhs.ty) else {
                return false;
            };
            let supported = matches!(
                (op, lhs_carrier, rhs_carrier),
                (
                    HirBinOp::Dot,
                    CarrierKind::Vector(_) | CarrierKind::Matrix(_),
                    CarrierKind::Vector(_) | CarrierKind::Matrix(_),
                ) | (
                    HirBinOp::Cross | HirBinOp::TensorProduct,
                    CarrierKind::Vector(_),
                    CarrierKind::Vector(_),
                ) | (
                    HirBinOp::Hadamard | HirBinOp::HadamardDiv,
                    CarrierKind::Vector(_),
                    CarrierKind::Vector(_),
                ) | (
                    HirBinOp::Hadamard | HirBinOp::HadamardDiv,
                    CarrierKind::Matrix(_),
                    CarrierKind::Matrix(_),
                )
            );
            supported
                && (is_exact_element(codegen, lhs_carrier.element())
                    || is_exact_element(
                        codegen,
                        output_element_type(codegen, expr, lhs_carrier.element()),
                    ))
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, None) => {
            let [other] = args.as_slice() else {
                return false;
            };
            let name =
                radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method));
            let Some(lhs_carrier) = classify_carrier(codegen, receiver.ty) else {
                return false;
            };
            let Some(rhs_carrier) = classify_carrier(codegen, other.expr.ty) else {
                return false;
            };
            let supported = matches!(
                (name, lhs_carrier, rhs_carrier),
                (
                    Some(radix_intrinsics::IntrinsicId::Dot),
                    CarrierKind::Vector(_),
                    CarrierKind::Vector(_)
                ) | (
                    Some(radix_intrinsics::IntrinsicId::Matmul),
                    CarrierKind::Matrix(_),
                    CarrierKind::Matrix(_)
                )
            );
            supported
                && (is_exact_element(codegen, lhs_carrier.element())
                    || is_exact_element(
                        codegen,
                        output_element_type(codegen, expr, lhs_carrier.element()),
                    ))
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "glyph_product_test.rs"]
mod tests;
