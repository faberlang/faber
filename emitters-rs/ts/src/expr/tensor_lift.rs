//! The remaining elementwise tensor lift forms on the TypeScript backend:
//! `+ - * / %` between a tensor and a scalar, `+ - ⊙ ⊘` between two tensors,
//! unary `-` and `non`, `et`/`aut`
//! over bool tensors, `vel` over a nullable-element tensor, the `✓ ✗` select
//! over a mask, and `⊔ ⊓` between two tensors. Matrix register arithmetic is
//! emitted in the same module through per-cell operations and the element-cell
//! store policy; vectors and unsupported matrix forms still fail closed.
//!
//! Each tensor form uses one `Tensor` carrier call (`lift`, `map`, `select`) that runs
//! the scalar operation once per element pair with the scalar emitter's own
//! element semantics. Matrix forms use flat-data loops over the `Matrix` carrier
//! and apply the corresponding scalar semantics per cell: `f64` elements use
//! IEEE JS operators, `f32` elements round each result through `Math.fround`,
//! float `%` is the floor remainder (`exact.floatRem`), and integer elements go
//! through the exact helpers (`exact.add`, `exact.div`, ...), which keep safe
//! results as numbers and promote larger exact results to bigint. Width limits
//! apply only at the store: the carrier does not narrow per element. Boolean
//! elements keep their boolean carrier; unsupported element families fail closed
//! by name.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_CLAMP, EXACT_CMP_FLOAT_INT, EXACT_CMP_INT_FLOAT, EXACT_DIV, EXACT_FLOAT_REM,
    EXACT_MOD, EXACT_MUL, EXACT_NEG, EXACT_STORE, EXACT_SUB, EXACT_TRUE_DIV, EXACT_TRUE_DIV_F32,
    EXACT_WRAP, FLOAT_ATAN2, FLOAT_HYPOT, TENSOR_TENSOR,
};
use radix_codegen_shared::tensor_lift_gate::{ISSUE, MATRIX_ISSUE, VECTOR_ISSUE};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_types::NumericWidth;

/// How the elements of a lifted result are computed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Element {
    F32,
    F64,
    Int,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RegisterFamily {
    Vector,
    Matrix,
}

#[derive(Clone, Copy)]
enum RegisterOperands {
    Scalar,
    Pair,
    Single,
}

fn register_family(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<RegisterFamily> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Vector(..)) => Some(RegisterFamily::Vector),
        Some(Type::Matrix(..)) => Some(RegisterFamily::Matrix),
        _ => None,
    }
}

fn refuse_register_lift(
    family: RegisterFamily,
    label: &str,
    operands: RegisterOperands,
) -> CodegenError {
    let (name, plural, issue) = match family {
        RegisterFamily::Vector => ("vector", "vectors", VECTOR_ISSUE),
        RegisterFamily::Matrix => ("matrix", "matrices", MATRIX_ISSUE),
    };
    let operands = match operands {
        RegisterOperands::Pair => format!(" between two {plural}"),
        RegisterOperands::Scalar | RegisterOperands::Single => String::new(),
    };
    CodegenError::not_yet(
        format!(
            "{name} {label}{operands} is not supported on the ts target: \
             the lanes are unrolled only on MIR-backed targets"
        ),
        vec![
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "ts"),
        ],
    )
}

fn matrix_element(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Matrix(element, _)) => Some(*element),
        _ => None,
    }
}

fn matrix_binary_supported(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let left = matrix_element(codegen, lhs).is_some();
    let right = matrix_element(codegen, rhs).is_some();
    if !left && !right {
        return false;
    }
    let pair = left && right;
    let supported_op = if pair {
        matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::TrueDiv
                | HirBinOp::Hadamard
                | HirBinOp::HadamardDiv
        )
    } else {
        matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::TrueDiv
        )
    };
    if !supported_op {
        return false;
    }
    if pair {
        return true;
    }
    let scalar = if left { rhs } else { lhs };
    !matches!(
        scalar
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..))
    )
}

fn matrix_element_type(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    matrix_element(codegen, expr)
}

fn matrix_pair_mismatch(op: MatrixOperation) -> &'static str {
    match op {
        MatrixOperation::Binary(HirBinOp::Add) => "matrix addition shape mismatch",
        MatrixOperation::Binary(HirBinOp::Sub) => "matrix subtraction shape mismatch",
        MatrixOperation::Binary(HirBinOp::Hadamard) => "matrix Hadamard shape mismatch",
        MatrixOperation::Binary(HirBinOp::HadamardDiv | HirBinOp::TrueDiv) => {
            "matrix division shape mismatch"
        }
        MatrixOperation::Maximum | MatrixOperation::Minimum => "matrix extrema shape mismatch",
        MatrixOperation::Binary(_) => "matrix elementwise shape mismatch",
    }
}

#[derive(Clone, Copy)]
enum MatrixOperation {
    Binary(HirBinOp),
    Maximum,
    Minimum,
}

fn is_integer_type(codegen: &TsCodegen<'_>, ty: Option<TypeId>, literal_int: bool) -> bool {
    ty.is_some_and(|ty| exact::shape_of_type_id(codegen.types, ty).is_some()) || literal_int
}

pub(super) fn write_matrix_store(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(shape) = exact::shape_of_type_id(codegen.types, element) {
        let (lo, hi) = shape.bounds();
        let site = HirStoreSite {
            kind: HirStoreKind::Element,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        let big = types::is_bigint_word(shape.width);
        let suffix = if big { "n" } else { "" };
        let lower = format!("{lo}{suffix}");
        let upper = format!("{hi}{suffix}");
        match shape.policy {
            exact::Policy::Trapping => {
                let (position, extra) = exact::store_text(codegen, &site, shape.width.rust_type());
                writer.write(&format!(
                    "{}({value}, {lower}, {upper}, {}, {}, {})",
                    codegen.runtime_store_helper(&EXACT_STORE, &site),
                    exact::js_string(shape.width.rust_type()),
                    exact::js_string(&position),
                    exact::js_string(&extra),
                ));
            }
            exact::Policy::Wrapping if shape.range.is_some() => {
                return exact::write_ranged_wrap_store(
                    shape,
                    |writer| {
                        writer.write(value);
                        Ok(())
                    },
                    writer,
                );
            }
            exact::Policy::Wrapping => {
                let bits = match shape.width {
                    NumericWidth::U8 | NumericWidth::I8 => 8,
                    NumericWidth::U16 | NumericWidth::I16 => 16,
                    NumericWidth::U32 | NumericWidth::I32 => 32,
                    _ => 64,
                };
                writer.write(&format!(
                    "{}({value}, {bits}, {})",
                    codegen.runtime_store_helper(&EXACT_WRAP, &site),
                    shape.width.is_signed_int(),
                ));
            }
            exact::Policy::Saturating => {
                let suffix = if types::is_bigint_word(shape.width) {
                    "n"
                } else {
                    ""
                };
                writer.write(&format!(
                    "{}({value}, {}{suffix}, {}{suffix})",
                    codegen.runtime_store_helper(&EXACT_CLAMP, &site),
                    lo,
                    hi,
                ));
            }
        }
        return Ok(());
    }

    if let Some(cell) = super::ranged_float::cell(codegen, element) {
        if !matches!(cell.width, NumericWidth::F32 | NumericWidth::F64) {
            return Err(decline());
        }
        return super::ranged_float::write_store_wrapper(
            codegen,
            cell,
            " (collection element)",
            |w| {
                w.write(value);
                Ok(())
            },
            writer,
        );
    }

    let width = match normalize_receiver_type(codegen.types.get(element), codegen) {
        Type::Primitive(Primitive::Float) => NumericWidth::F64,
        Type::SizedNumeric(Primitive::Float, width) | Type::PolicyFloat(_, width) => *width,
        _ => {
            return Err(decline());
        }
    };
    if !matches!(width, NumericWidth::F32 | NumericWidth::F64) {
        return Err(decline());
    }
    let trapping = exact::trapping_float_cell(codegen, element).is_some();
    if width == NumericWidth::F32 || trapping {
        writer.write("((__s: number): number => { const __r = ");
        if width == NumericWidth::F32 {
            writer.write("Math.fround(__s)");
        } else {
            writer.write("__s");
        }
        if trapping {
            let displayed = exact::js_string(&format!(
                " does not fit in `{}` (collection element)",
                width.rust_type()
            ));
            writer.write(&format!(
                "; if ({}) {{ throw __faberRaise((Number.isFinite(__r) ? String(__r) : Number.isNaN(__r) ? \"NaN\" : __r > 0 ? \"inf\" : \"-inf\") + {displayed},70,false); }}",
                exact::float_cell_fault(width)
            ));
        }
        writer.write("; return __r; }) (");
        writer.write(value);
        writer.write(")");
    } else {
        writer.write(value);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct MatrixCellTypes {
    left: Option<TypeId>,
    right: Option<TypeId>,
    left_literal_int: bool,
    right_literal_int: bool,
    result: TypeId,
    store: TypeId,
}

fn write_matrix_cell_operation(
    codegen: &TsCodegen<'_>,
    operation: MatrixOperation,
    cells: MatrixCellTypes,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let left_integer = is_integer_type(codegen, cells.left, cells.left_literal_int);
    let right_integer = is_integer_type(codegen, cells.right, cells.right_literal_int);
    let integer_result = exact::shape_of_type_id(codegen.types, cells.result).is_some();
    let f32_result = matches!(
        normalize_receiver_type(codegen.types.get(cells.result), codegen),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            | Type::PolicyFloat(_, NumericWidth::F32)
    );
    let computed = match operation {
        MatrixOperation::Maximum | MatrixOperation::Minimum if integer_result => {
            let comparison = if matches!(operation, MatrixOperation::Maximum) {
                ">"
            } else {
                "<"
            };
            format!("(__l {comparison} __r ? __l : __r)")
        }
        MatrixOperation::Maximum | MatrixOperation::Minimum => {
            let function = if matches!(operation, MatrixOperation::Maximum) {
                "max"
            } else {
                "min"
            };
            format!("Math.{function}(__l, __r)")
        }
        MatrixOperation::Binary(op) if op == HirBinOp::TrueDiv && left_integer && right_integer => {
            let helper = if f32_result {
                &EXACT_TRUE_DIV_F32
            } else {
                &EXACT_TRUE_DIV
            };
            format!("{}(__l, __r)", codegen.runtime_helper(helper))
        }
        MatrixOperation::Binary(op) if integer_result => {
            let scalar_op = match op {
                HirBinOp::Hadamard => HirBinOp::Mul,
                HirBinOp::HadamardDiv => HirBinOp::Div,
                other => other,
            };
            let helper = exact::exact_fn(scalar_op).ok_or_else(decline)?;
            format!("{}(__l, __r)", codegen.runtime_helper(helper))
        }
        MatrixOperation::Binary(HirBinOp::Mod) => {
            let helper = codegen.runtime_helper(&EXACT_FLOAT_REM);
            format!("{helper}(__l, __r)")
        }
        MatrixOperation::Binary(op) => {
            let token = match op {
                HirBinOp::Add => "+",
                HirBinOp::Sub => "-",
                HirBinOp::Mul | HirBinOp::Hadamard => "*",
                HirBinOp::Div | HirBinOp::HadamardDiv | HirBinOp::TrueDiv => "/",
                _ => return Err(decline()),
            };
            format!("__l {token} __r")
        }
    };
    write_matrix_store(codegen, cells.store, &computed, writer)
}

fn generate_matrix_lift(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    operation: MatrixOperation,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let left_element = matrix_element_type(codegen, lhs);
    let right_element = matrix_element_type(codegen, rhs);
    let result_element = matrix_element_type(codegen, expr).ok_or_else(decline)?;
    let pair = left_element.is_some() && right_element.is_some();
    let result_ty = types::type_to_ts(codegen, result_element)?;
    let store_element = match operation {
        MatrixOperation::Binary(HirBinOp::Add | HirBinOp::Sub | HirBinOp::Hadamard) if pair => {
            left_element.ok_or_else(decline)?
        }
        _ => result_element,
    };

    writer.write("((");
    if pair {
        writer.write("__left: matrix.Matrix<any>, __right: matrix.Matrix<any>");
    } else if left_element.is_some() {
        writer.write("__matrix: matrix.Matrix<any>, __scalar: any");
    } else {
        writer.write("__scalar: any, __matrix: matrix.Matrix<any>");
    }
    writer.write(") => {");
    if pair {
        writer.write(&format!(
            " if (__left.shape.length !== __right.shape.length || __left.shape.some((__d, __i) => __d !== __right.shape[__i])) {{ throw __faberRaise({:?},70,false); }}",
            matrix_pair_mismatch(operation)
        ));
    }
    writer.write(" const __data = new Array<any>(");
    writer.write(if pair {
        "__left.data.length"
    } else {
        "__matrix.data.length"
    });
    writer.write("); for (let __i = 0; __i < __data.length; __i++) { const __l = ");
    writer.write(if left_element.is_some() {
        if pair {
            "__left.data[__i]"
        } else {
            "__matrix.data[__i]"
        }
    } else {
        "__scalar"
    });
    writer.write(", __r = ");
    writer.write(if right_element.is_some() {
        if pair {
            "__right.data[__i]"
        } else {
            "__matrix.data[__i]"
        }
    } else {
        "__scalar"
    });
    writer.write("; __data[__i] = ");
    write_matrix_cell_operation(
        codegen,
        operation,
        MatrixCellTypes {
            left: left_element.or(lhs.ty),
            right: right_element.or(rhs.ty),
            left_literal_int: matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Int(_))),
            right_literal_int: matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Int(_))),
            result: result_element,
            store: store_element,
        },
        writer,
    )?;
    writer.write("; } return new ");
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX));
    writer.write("<");
    writer.write(&result_ty);
    writer.write(">(__data, ");
    writer.write(if pair {
        "__left.shape"
    } else {
        "__matrix.shape"
    });
    writer.write("); })(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn try_generate_matrix_binary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matrix_binary_supported(codegen, op, lhs, rhs) {
        return Ok(false);
    }
    generate_matrix_lift(codegen, expr, lhs, rhs, MatrixOperation::Binary(op), writer)?;
    Ok(true)
}

fn try_generate_matrix_negation(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(element) = matrix_element(codegen, operand) else {
        return Ok(false);
    };
    let result_element = matrix_element(codegen, expr).ok_or_else(decline)?;
    let ty = types::type_to_ts(codegen, result_element)?;
    let integer = exact::shape_of_type_id(codegen.types, element).is_some();
    let negated = if integer {
        format!("{}(__value)", codegen.runtime_helper(&EXACT_NEG))
    } else {
        "-__value".to_owned()
    };
    writer.write("((__matrix: matrix.Matrix<any>) => { const __data = new Array<any>(__matrix.data.length); for (let __i = 0; __i < __data.length; __i++) { const __value = __matrix.data[__i]; __data[__i] = ");
    write_matrix_store(codegen, result_element, &negated, writer)?;
    writer.write("; } return new ");
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX));
    writer.write("<");
    writer.write(&ty);
    writer.write(">(__data, __matrix.shape); })(");
    generate_expr(codegen, operand, writer)?;
    writer.write(")");
    Ok(true)
}

/// Fail closed for register operands that reach the leaf emitter in a form it
/// does not lower. Dot/outer products and matrix products are deliberately not
/// included: their dedicated emitters below continue to own those operations.
pub(super) fn reject_unlowered_binary_lift(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let label = match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "≼",
        HirBinOp::GtEq => "≽",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        _ => return Ok(()),
    };
    let left = register_family(codegen, lhs);
    let right = register_family(codegen, rhs);
    let refusal = match (left, right) {
        (Some(family), Some(other)) if family == other => Some((family, RegisterOperands::Pair)),
        (Some(family), None) if !is_tensor_expr(rhs, codegen) => {
            Some((family, RegisterOperands::Scalar))
        }
        (None, Some(family)) if !is_tensor_expr(lhs, codegen) => {
            Some((family, RegisterOperands::Scalar))
        }
        _ => None,
    };
    if let Some((family, operands)) = refusal {
        if family == RegisterFamily::Matrix && matrix_binary_supported(codegen, op, lhs, rhs) {
            return Ok(());
        }
        return Err(refuse_register_lift(family, label, operands));
    }
    Ok(())
}

fn reject_register_lift(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    label: &str,
    operands: RegisterOperands,
) -> Result<(), CodegenError> {
    if let Some(family) = register_family(codegen, expr) {
        return Err(refuse_register_lift(family, label, operands));
    }
    Ok(())
}

/// Different trapping widths share exact lane arithmetic; the checker has
/// already chosen the range-rule result element consumed by `classify`.
/// Keep other policies/families behind their existing rejection paths rather
/// than treating every TypeScript `number` carrier as interchangeable.
fn mixed_trapping_integer_elements(
    codegen: &TsCodegen<'_>,
    left: Option<TypeId>,
    right: Option<TypeId>,
) -> bool {
    [left, right].into_iter().all(|element| {
        element
            .and_then(|ty| exact::shape_of_type_id(codegen.types, ty))
            .is_some_and(|shape| shape.policy == exact::Policy::Trapping)
    })
}

/// Return the shaped-lift issue and operator label for a tensor binary form
/// that the TypeScript emitter does not lower. Supported carrier calls are
/// deliberately left to the existing lowering paths.
fn unlowered_tensor_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<(&'static str, &'static str)> {
    let left = tensor_element(codegen, lhs);
    let right = tensor_element(codegen, rhs);
    if left.is_none() && right.is_none() {
        return None;
    }

    let label = match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq => {
            // Whole-tensor equality has its own emitter below.
            return None;
        }
        HirBinOp::FuzzyEq => "≈",
        HirBinOp::FuzzyNotEq => "≉",
        HirBinOp::Add | HirBinOp::Sub => {
            if left.is_some() != right.is_some() {
                return None;
            }
            if left.is_some()
                && (codegen.types.equals(left?, right?)
                    || mixed_trapping_integer_elements(codegen, left, right))
            {
                return None;
            }
            if matches!(op, HirBinOp::Add) {
                "+"
            } else {
                "-"
            }
        }
        HirBinOp::Hadamard | HirBinOp::HadamardDiv => {
            if left.is_some()
                && right.is_some()
                && (codegen.types.equals(left?, right?)
                    || mixed_trapping_integer_elements(codegen, left, right))
            {
                return None;
            }
            if matches!(op, HirBinOp::Hadamard) {
                "⊙"
            } else {
                "⊘"
            }
        }
        HirBinOp::Mul => {
            if left.is_some() != right.is_some() {
                return None;
            }
            "*"
        }
        HirBinOp::Div => {
            if left.is_some() != right.is_some() {
                return None;
            }
            "/"
        }
        HirBinOp::Mod => {
            if left.is_some() != right.is_some() {
                return None;
            }
            "%"
        }
        HirBinOp::Coalesce => {
            if matches!(
                &lhs.kind,
                HirExpressionKind::MethodCall(_, name, ..)
                    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.interner.resolve(*name)) == Some(radix_intrinsics::IntrinsicId::Shift)
            ) {
                "coalesce"
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some((ISSUE, label))
}

/// Refuse a tensor binary form that did not have a TypeScript lowering path.
/// This is called before binary dispatch so unsupported operators cannot fall
/// through to scalar JavaScript syntax or another opportunistic writer.
pub(super) fn reject_unlowered_tensor_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    if let Some((issue, label)) = unlowered_tensor_binary(codegen, op, lhs, rhs) {
        return Err(CodegenError::not_yet(
            format!("tensor {label} is not supported on the ts target"),
            vec![
                DiagnosticArg::new("issue", issue),
                DiagnosticArg::new("op", label),
                DiagnosticArg::new("target", "ts"),
            ],
        ));
    }
    Ok(())
}

/// Construct the shared tensor-lift diagnostic for a shaped form the emitter
/// cannot lower.
pub(super) fn refuse_tensor_lift(label: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("tensor {label} is not supported on the ts target"),
        vec![
            DiagnosticArg::new("issue", ISSUE),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "ts"),
        ],
    )
}

fn decline() -> CodegenError {
    CodegenError::not_yet(
        "elementwise tensor operators lift only number and bool elements \
                  on the ts target"
            .to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "ts_tensor_lift_element_unsupported",
        )],
    )
}

/// The element type of a tensor-typed expression.
fn tensor_element(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    match normalize_receiver_type(codegen.types.get(expr.ty?), codegen) {
        Type::Tensor(element, _) => Some(*element),
        _ => None,
    }
}

/// Classifies a result element type, peeling a nullable wrapper when asked.
fn classify(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    peel_option: bool,
) -> Result<Element, CodegenError> {
    let types = codegen.types;
    let mut ty = normalize_receiver_type(types.get(element), codegen);
    if peel_option && let Type::Option(inner) = ty {
        ty = normalize_receiver_type(types.get(*inner), codegen);
    }
    match ty {
        Type::Primitive(Primitive::Bool) => Ok(Element::Bool),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Ok(Element::F64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Ok(Element::F32),
        _ => exact::shape_of_type_id(types, element)
            .filter(|shape| shape.policy == exact::Policy::Trapping)
            .map(|_| Element::Int)
            .ok_or_else(decline),
    }
}

fn write_lift_head(codegen: &TsCodegen<'_>, writer: &mut CodeWriter, name: &str) {
    writer.write(&codegen.runtime_helper(&TENSOR_TENSOR));
    writer.write(".");
    writer.write(name);
    writer.write("(");
}

/// `tensor <op> scalar`, `scalar <op> tensor`, `et`/`aut` over masks and `vel`
/// over a nullable-element tensor. Returns `false` and writes nothing when the
/// operands are not a lifted form.
pub(super) fn try_generate_binary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if try_generate_matrix_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    let left = is_tensor_expr(lhs, codegen);
    let right = is_tensor_expr(rhs, codegen);
    let applies = match op {
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod => {
            left != right || (left && matches!(op, HirBinOp::Add | HirBinOp::Sub))
        }
        // The Hadamard glyphs are the elementwise `*` and `/` between tensors.
        HirBinOp::Hadamard | HirBinOp::HadamardDiv => left && right,
        HirBinOp::And | HirBinOp::Or => left || right,
        HirBinOp::Coalesce => left,
        _ => false,
    };
    if !applies {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let label = match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        HirBinOp::Coalesce => "coalesce",
        _ => "elementwise",
    };
    let kind = classify(codegen, result, op == HirBinOp::Coalesce)
        .map_err(|_| refuse_tensor_lift(label))?;
    let op = match op {
        HirBinOp::Hadamard => HirBinOp::Mul,
        HirBinOp::HadamardDiv => HirBinOp::Div,
        other => other,
    };
    let body = match (op, kind) {
        (HirBinOp::And, _) => "__l && __r".to_owned(),
        (HirBinOp::Or, _) => "__l || __r".to_owned(),
        (HirBinOp::Coalesce, _) => "__l ?? __r".to_owned(),
        (HirBinOp::Mod, Element::F64) => {
            format!("{}(__l, __r)", codegen.runtime_helper(&EXACT_FLOAT_REM))
        }
        (HirBinOp::Mod, Element::F32) => {
            format!(
                "Math.fround({}(__l, __r))",
                codegen.runtime_helper(&EXACT_FLOAT_REM)
            )
        }
        (_, Element::Bool) => return Err(refuse_tensor_lift(label)),
        (_, Element::Int) => {
            let helper = match op {
                HirBinOp::Add => &EXACT_ADD,
                HirBinOp::Sub => &EXACT_SUB,
                HirBinOp::Mul => &EXACT_MUL,
                HirBinOp::Div => &EXACT_DIV,
                _ => &EXACT_MOD,
            };
            format!("{}(__l, __r)", codegen.runtime_helper(helper))
        }
        (_, float) => {
            let token = match op {
                HirBinOp::Add => "+",
                HirBinOp::Sub => "-",
                HirBinOp::Mul => "*",
                _ => "/",
            };
            if float == Element::F32 {
                format!("Math.fround(__l {token} __r)")
            } else {
                format!("__l {token} __r")
            }
        }
    };
    let normalize_integer_result = kind == Element::Int
        && !crate::types::is_dynamic_integer_type(exact::peel(
            codegen.types.get(result),
            codegen.types,
        ));
    write_lift_head(codegen, writer, "lift");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(", (__l: any, __r: any) => ");
    if normalize_integer_result {
        writer.write("Number(");
    }
    writer.write(&body);
    if normalize_integer_result {
        writer.write(")");
    }
    writer.write(")");
    Ok(true)
}

/// Unary `-t` and `non m` over a tensor.
pub(super) fn try_generate_unary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(op, HirUnOp::Neg | HirUnOp::Not) {
        return Ok(false);
    }
    if op == HirUnOp::Neg && try_generate_matrix_negation(codegen, expr, operand, writer)? {
        return Ok(true);
    }
    reject_register_lift(
        codegen,
        operand,
        if op == HirUnOp::Neg { "-" } else { "not" },
        RegisterOperands::Single,
    )?;
    if !is_tensor_expr(operand, codegen) {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let kind = classify(codegen, result, false)
        .map_err(|_| refuse_tensor_lift(if op == HirUnOp::Neg { "-" } else { "not" }))?;
    let body = match (op, kind) {
        (HirUnOp::Not, Element::Bool) => "!__v".to_owned(),
        (HirUnOp::Neg, Element::F32 | Element::F64) => "-__v".to_owned(),
        (HirUnOp::Neg, Element::Int) => {
            format!("{}(__v)", codegen.runtime_helper(&EXACT_NEG))
        }
        _ => {
            return Err(refuse_tensor_lift(if op == HirUnOp::Neg {
                "-"
            } else {
                "not"
            }));
        }
    };
    write_lift_head(codegen, writer, "map");
    generate_expr(codegen, operand, writer)?;
    writer.write(", (__v: any) => ");
    writer.write(&body);
    writer.write(")");
    Ok(true)
}

/// `mask ✓ a ✗ b` over a tensor mask: both arms are evaluated, the mask picks
/// per element, and a scalar arm broadcasts.
pub(super) fn try_generate_select(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    fn arm(block: &HirBlock) -> Option<&HirExpression> {
        (block.statements.is_empty() && block.breakable.is_none())
            .then_some(block.expr.as_deref())
            .flatten()
    }
    reject_register_lift(codegen, cond, "✓ ✗", RegisterOperands::Single)?;
    if !is_tensor_expr(cond, codegen) {
        return Ok(false);
    }
    let (Some(then_value), Some(else_value)) = (arm(then_block), else_block.and_then(arm)) else {
        return Err(refuse_tensor_lift("✓ ✗"));
    };
    if let Some(result) = tensor_element(codegen, expr) {
        classify(codegen, result, true).map_err(|_| refuse_tensor_lift("✓ ✗"))?;
    }
    write_lift_head(codegen, writer, "select");
    generate_condition_expr(codegen, cond, writer)?;
    writer.write(", ");
    generate_expr(codegen, then_value, writer)?;
    writer.write(", ");
    generate_expr(codegen, else_value, writer)?;
    writer.write(")");
    Ok(true)
}

/// `a ⊔ b` and `a ⊓ b` with a tensor operand: `Math.max` / `Math.min` per
/// element, broadcasting a scalar bound through the tensor carrier.
pub(super) fn try_generate_extremum(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let function = match radix_intrinsics::IntrinsicId::from_canonical_key(name) {
        Some(radix_intrinsics::IntrinsicId::Maximum) => "max",
        Some(radix_intrinsics::IntrinsicId::Minimum) => "min",
        _ => return Ok(false),
    };
    let Some(other) = args.first() else {
        return Ok(false);
    };
    let matrix_receiver = matrix_element(codegen, receiver).is_some();
    let matrix_argument = matrix_element(codegen, &other.expr).is_some();
    if matrix_receiver || matrix_argument {
        let family = RegisterFamily::Matrix;
        let operands = if matrix_receiver && matrix_argument {
            RegisterOperands::Pair
        } else {
            RegisterOperands::Scalar
        };
        let valid_scalar = |value: &HirExpression| {
            !matches!(
                value
                    .ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
                Some(Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..))
            )
        };
        if args.len() == 1
            && ((matrix_receiver && (matrix_argument || valid_scalar(&other.expr)))
                || (matrix_argument && valid_scalar(receiver)))
        {
            let operation = if function == "max" {
                MatrixOperation::Maximum
            } else {
                MatrixOperation::Minimum
            };
            generate_matrix_lift(codegen, expr, receiver, &other.expr, operation, writer)?;
            return Ok(true);
        }
        return Err(refuse_register_lift(family, "⊔ ⊓", operands));
    }
    let receiver_family = register_family(codegen, receiver);
    let other_family = register_family(codegen, &other.expr);
    if let Some(family) = receiver_family.or(other_family) {
        let operands = if receiver_family.is_some() && receiver_family == other_family {
            RegisterOperands::Pair
        } else {
            RegisterOperands::Scalar
        };
        return Err(refuse_register_lift(family, "⊔ ⊓", operands));
    }
    let tensor_receiver = is_tensor_expr(receiver, codegen);
    let tensor_argument = args.iter().any(|arg| is_tensor_expr(&arg.expr, codegen));
    let [other] = args else {
        return if tensor_receiver || tensor_argument {
            Err(refuse_tensor_lift("⊔ ⊓"))
        } else {
            Ok(false)
        };
    };
    if !tensor_receiver && !tensor_argument {
        return Ok(false);
    }
    if let Some(result) = tensor_element(codegen, expr) {
        classify(codegen, result, false).map_err(|_| refuse_tensor_lift("⊔ ⊓"))?;
    } else {
        return Err(refuse_tensor_lift("⊔ ⊓"));
    }
    write_lift_head(codegen, writer, "lift");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &other.expr, writer)?;
    let wide = tensor_element(codegen, expr).is_some_and(|element| {
        types::is_dynamic_integer_type(exact::peel(codegen.types.get(element), codegen.types))
    });
    if wide {
        let token = if function == "max" { ">" } else { "<" };
        writer.write(&format!(
            ", (__l: number | bigint, __r: number | bigint) => __l {token} __r ? __l : __r)"
        ));
    } else {
        writer.write(", (__l: any, __r: any) => Math.");
        writer.write(function);
        writer.write("(__l, __r))");
    }
    Ok(true)
}

/// `t.sqrt()`, `t.exp()`, ...: one `Tensor.map` over the receiver with
/// the scalar `Math.*` function per element. `Ln` spells `Math.log`; an `f32`
/// element rounds each result back to single precision, as the scalar emitter
/// does. `abs` also lifts over integer elements (its unsigned twin).
pub(super) fn try_generate_math_function(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !args.is_empty() || !is_tensor_expr(receiver, codegen) {
        return Ok(false);
    }
    // Glyph round markers are private HIR vocabulary, not intrinsic names.
    // Ordinary methods must first resolve to a catalog identity; the shared
    // math recognizer then applies its existing receiver and math-set gates.
    let math_name = if name.starts_with("__faber_glyph_round:") {
        name
    } else if let Some(id) = radix_intrinsics::IntrinsicId::from_canonical_key(name) {
        id.canonical_key()
    } else {
        return Ok(false);
    };
    let Some(function) = radix_codegen_shared::unsupported::lifted_tensor_math(
        codegen.types,
        receiver.ty,
        math_name,
    ) else {
        return Ok(false);
    };
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let kind = classify(codegen, result, false)?;
    // JS `Math.sign` returns ±0 for ±0 (not ±1), and `Math.round` ties toward +∞
    // (not ties-to-even); refuse both by name rather than emitting wrong semantics.
    if matches!(
        function,
        radix_types::MirMathFunction::Sign | radix_types::MirMathFunction::Round
    ) {
        return Err(radix_codegen_shared::unsupported::tensor_math_function(
            function,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        ));
    }
    let js_name = match function {
        radix_types::MirMathFunction::Ln => "log",
        radix_types::MirMathFunction::Ceiling => "ceil",
        radix_types::MirMathFunction::Truncate => "trunc",
        other => other.name(),
    };
    let wide = tensor_element(codegen, receiver).is_some_and(|element| {
        types::is_dynamic_integer_type(exact::peel(codegen.types.get(element), codegen.types))
    });
    let invoke = if wide && function == radix_types::MirMathFunction::Abs {
        format!(
            "{}(__v)",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_ABS)
        )
    } else if function == radix_types::MirMathFunction::Exp2 {
        if wide {
            "Math.pow(2, Number(__v))".to_owned()
        } else {
            "Math.pow(2, __v)".to_owned()
        }
    } else if wide {
        format!("Math.{js_name}(Number(__v))")
    } else {
        format!("Math.{js_name}(__v)")
    };
    let body = match kind {
        Element::F32 => format!("Math.fround({invoke})"),
        Element::F64 | Element::Int | Element::Bool => invoke,
    };
    write_lift_head(codegen, writer, "map");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", (__v: any) => ");
    writer.write(&body);
    writer.write(")");
    Ok(true)
}

/// Carrier of one equality operand. `number` and `bigint` are not strict-equal
/// in JavaScript (`1 === 1n` is false), so a mask across those carriers has to
/// compare the numeric value. Same-carrier `===` stays, including float/float,
/// where NaN is not equal to itself.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneCarrier {
    /// Narrow integer stored as a JS `number` (`i32` and the other fixed widths below 64).
    Number,
    /// Unbounded or wide integer stored only as `bigint` (`inf`).
    Bigint,
    /// Split `number | bigint` carrier (`i64`, `u64`, `int`).
    Split,
    Float,
    Other,
}

fn lane_carrier(codegen: &TsCodegen<'_>, ty: TypeId) -> LaneCarrier {
    let ty = normalize_receiver_type(codegen.types.get(ty), codegen);
    if matches!(
        ty,
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        return LaneCarrier::Float;
    }
    if types::is_dynamic_integer_type(ty) {
        return LaneCarrier::Split;
    }
    match ty {
        // Per `scalar_type_to_ts`: `Signed`/`Unsigned` ride `number | bigint`,
        // `b64` rides `bigint`, narrower bits ride `number` (the non-byte
        // `Width(_)` spelling is refused there), and narrow modular/saturating
        // words ride `number` (64-bit ones already returned `Split` above).
        Type::Primitive(Primitive::Signed | Primitive::Unsigned) => LaneCarrier::Split,
        Type::Bits(radix_types::BitsWidth::B64) => LaneCarrier::Bigint,
        Type::Bits(_) => LaneCarrier::Number,
        Type::ModularWord(_) | Type::SaturatingWord(_) => LaneCarrier::Number,
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::D64 | NumericWidth::DecimalBits(_) | NumericWidth::Inf,
        ) => LaneCarrier::Bigint,
        Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int() => LaneCarrier::Bigint,
        Type::SizedNumeric(Primitive::Int, width) if width.is_fixed_int() => LaneCarrier::Number,
        Type::RangedInt { width, .. } if width.is_fixed_int() => LaneCarrier::Number,
        _ => LaneCarrier::Other,
    }
}

fn operand_type(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    tensor_element(codegen, expr).or(expr.ty)
}

fn integer_carrier(carrier: LaneCarrier) -> bool {
    matches!(
        carrier,
        LaneCarrier::Number | LaneCarrier::Bigint | LaneCarrier::Split
    )
}

/// `===` is the numeric answer only when both sides share one strict carrier.
/// A split carrier may be either `number` or `bigint` at run time, so it is
/// never strict against itself or against the other integer carriers.
fn strict_lane_equality(left: LaneCarrier, right: LaneCarrier) -> bool {
    matches!(
        (left, right),
        (LaneCarrier::Number, LaneCarrier::Number)
            | (LaneCarrier::Bigint, LaneCarrier::Bigint)
            | (LaneCarrier::Float, LaneCarrier::Float)
            | (LaneCarrier::Other, LaneCarrier::Other)
    )
}

/// One lane of `.eq` / `.neq`. Each operand name is read once. Mixed integer
/// carriers go through `exact.cmp` (bigint stays bigint; a narrow number is
/// widened only when it is a safe integer). Mixed integer/float uses the same
/// null-on-NaN helpers as a vector lane, so a NaN lane is never equal.
fn write_lane_equality(
    codegen: &TsCodegen<'_>,
    equal: bool,
    left: LaneCarrier,
    right: LaneCarrier,
    writer: &mut CodeWriter,
) {
    let left_int = integer_carrier(left);
    let right_int = integer_carrier(right);
    if (left == LaneCarrier::Float && right_int) || (right == LaneCarrier::Float && left_int) {
        let helper = if left == LaneCarrier::Float {
            codegen.runtime_helper(&EXACT_CMP_FLOAT_INT)
        } else {
            codegen.runtime_helper(&EXACT_CMP_INT_FLOAT)
        };
        writer.write("((__c: number | null) => ");
        if equal {
            writer.write("__c !== null && __c === 0");
        } else {
            writer.write("__c === null || __c !== 0");
        }
        writer.write(")(");
        writer.write(&helper);
        writer.write("(__l, __r))");
        return;
    }
    if left_int && right_int && !strict_lane_equality(left, right) {
        writer.write(&codegen.runtime_helper(&EXACT_CMP));
        writer.write("(__l, __r) ");
        writer.write(if equal { "=== 0" } else { "!== 0" });
        return;
    }
    writer.write(if equal { "__l === __r" } else { "__l !== __r" });
}

/// `t.eq(peer)` / `t.neq(peer)`: a bool mask, one exact lane comparison.
/// `Tensor.lift` broadcasts a scalar peer, so `t.eq(2.0)` and `t.eq(other)`
/// share one path. Same-carrier `===` / `!==` keep IEEE: a NaN lane is never
/// equal. Mixed `number` and `bigint` carriers compare the numeric value.
pub(super) fn try_generate_equality_mask(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let equal = match radix_intrinsics::IntrinsicId::from_canonical_key(name) {
        Some(radix_intrinsics::IntrinsicId::Eq) => true,
        Some(radix_intrinsics::IntrinsicId::Neq) => false,
        _ => return Ok(false),
    };
    if args.len() != 1 || !is_tensor_expr(receiver, codegen) {
        return Ok(false);
    }
    if tensor_element(codegen, expr).is_none() {
        return Ok(false);
    }
    let left = operand_type(codegen, receiver).map(|ty| lane_carrier(codegen, ty));
    let right = operand_type(codegen, &args[0].expr).map(|ty| lane_carrier(codegen, ty));
    let (Some(left), Some(right)) = (left, right) else {
        return Ok(false);
    };
    write_lift_head(codegen, writer, "lift");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", (__l: any, __r: any) => ");
    write_lane_equality(codegen, equal, left, right, writer);
    writer.write(")");
    Ok(true)
}

/// `t.hypot(u)`, `t.atan2(u)`: the two-operand elementary methods lifted over
/// an equal-shape tensor pair with one `Tensor.lift`, the binary twin of
/// [`try_generate_math_function`]. Both run through the correctly rounded
/// `float` runtime members — `hypot(∞, x)` is infinity and huge finite pairs
/// stay finite, and the digits a printed tensor shows match the runner's libm
/// rather than V8's fdlibm; an `f32` element rounds each result back, as the
/// scalar emitter does. Integer and boolean elements decline: both functions
/// are float-only in the registry.
pub(super) fn try_generate_math_binary_function(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        Some(radix_intrinsics::IntrinsicId::Hypot | radix_intrinsics::IntrinsicId::Atan2)
    ) || args.len() != 1
        || !is_tensor_expr(receiver, codegen)
    {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let kind = classify(codegen, result, false)?;
    let helper = codegen.runtime_helper(
        if radix_intrinsics::IntrinsicId::from_canonical_key(name)
            == Some(radix_intrinsics::IntrinsicId::Hypot)
        {
            &FLOAT_HYPOT
        } else {
            &FLOAT_ATAN2
        },
    );
    let body = match kind {
        Element::F32 => format!("Math.fround({helper}(__l, __r))"),
        Element::F64 => format!("{helper}(__l, __r)"),
        Element::Int | Element::Bool => return Err(decline()),
    };
    write_lift_head(codegen, writer, "lift");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", (__l: any, __r: any) => ");
    writer.write(&body);
    writer.write(")");
    Ok(true)
}

/// `t.silu()`: the composed activation `x / (1 + exp(-x))`. The MIR lowering
/// expands it into the existing elementwise ops, so the emitter expands it
/// here too rather than passing a `silu` member to the carrier: an `f32`
/// element computes in `f64` and rounds once at the end to match the runner
/// and `clif-jit`.
pub(super) fn try_generate_silu(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        != Some(radix_intrinsics::IntrinsicId::Silu)
        || !args.is_empty()
        || !is_tensor_expr(receiver, codegen)
    {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let kind = classify(codegen, result, false)?;
    let body = match kind {
        Element::F32 => "Math.fround(__v / (1 + Math.exp(-__v)))".to_owned(),
        Element::F64 => "__v / (1 + Math.exp(-__v))".to_owned(),
        Element::Int | Element::Bool => return Err(decline()),
    };
    write_lift_head(codegen, writer, "map");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", (__v: any) => ");
    writer.write(&body);
    writer.write(")");
    Ok(true)
}

/// `t.sigmoid()`: the composed logistic activation
/// `0.5 * (1 + tanh(x / 2))`, stable for a large negative argument. The MIR
/// lowering expands it into the existing elementwise ops, so the emitter
/// expands it here too; an `f32` element rounds at each step.
pub(super) fn try_generate_sigmoid(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        != Some(radix_intrinsics::IntrinsicId::Sigmoid)
        || !args.is_empty()
        || !is_tensor_expr(receiver, codegen)
    {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Ok(false);
    };
    let kind = classify(codegen, result, false)?;
    let body = match kind {
        Element::F32 => {
            "Math.fround(0.5 * Math.fround(1 + Math.fround(Math.tanh(Math.fround(__v * 0.5)))))"
                .to_owned()
        }
        Element::F64 => "0.5 * (1 + Math.tanh(__v * 0.5))".to_owned(),
        Element::Int | Element::Bool => return Err(decline()),
    };
    write_lift_head(codegen, writer, "map");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", (__v: any) => ");
    writer.write(&body);
    writer.write(")");
    Ok(true)
}

/// Lift interpolation over a tensor pair, broadcasting the scalar weight.
pub(super) fn try_generate_lerp(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        != Some(radix_intrinsics::IntrinsicId::Lerp)
        || args.len() != 2
        || !is_tensor_expr(receiver, codegen)
    {
        return Ok(false);
    }
    let Some(result) = tensor_element(codegen, expr) else {
        return Err(decline());
    };
    let element = classify(codegen, result, false)?;
    let (diff_body, mul_body, add_body, scalar_body) = match element {
        Element::F32 => (
            "Math.fround(__b - __a)",
            "Math.fround(__d * __t)",
            "Math.fround(__a + __s)",
            "Math.fround(__a + Math.fround(Math.fround(__b - __a) * __t))",
        ),
        Element::F64 => (
            "__b - __a",
            "__d * __t",
            "__a + __s",
            "__a + (__b - __a) * __t",
        ),
        Element::Int | Element::Bool => return Err(decline()),
    };
    if is_tensor_expr(&args[1].expr, codegen) {
        writer.write("((__a0: any, __b0: any, __t0: any) => ");
        write_lift_head(codegen, writer, "lift");
        writer.write("__a0, ");
        write_lift_head(codegen, writer, "lift");
        write_lift_head(codegen, writer, "lift");
        writer.write("__b0, __a0, (__b: any, __a: any) => ");
        writer.write(diff_body);
        writer.write("), __t0, (__d: any, __t: any) => ");
        writer.write(mul_body);
        writer.write("), (__a: any, __s: any) => ");
        writer.write(add_body);
        writer.write("))(");
    } else {
        writer.write("((__a0: any, __b0: any, __t: number) => ");
        write_lift_head(codegen, writer, "lift");
        writer.write("__a0, __b0, (__a: any, __b: any) => ");
        writer.write(scalar_body);
        writer.write("))(");
    }
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, &args[1].expr, writer)?;
    writer.write(")");
    Ok(true)
}

/// Whether `expr` is a tensor whose element is a single-precision float.
fn is_f32_tensor(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    tensor_element(codegen, expr).is_some_and(|element| {
        matches!(
            normalize_receiver_type(codegen.types.get(element), codegen),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        )
    })
}

/// `a.matmul(b)` and `a ⋅ b` between two tensors: the carrier's matrix product,
/// told to round each cell to single precision when the elements are `f32`.
pub(super) fn generate_matmul(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, lhs, writer)?;
    writer.write(".matmul(");
    generate_expr(codegen, rhs, writer)?;
    if is_f32_tensor(codegen, lhs) {
        writer.write(", true");
    }
    writer.write(")");
    Ok(())
}

/// The method form of [`generate_matmul`]; `false` (nothing written) for any
/// other call or for a non-`f32` product, which takes the plain method call.
pub(super) fn try_generate_matmul(
    codegen: &TsCodegen<'_>,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [other] = args else {
        return Ok(false);
    };
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        != Some(radix_intrinsics::IntrinsicId::Matmul)
        || !is_tensor_expr(receiver, codegen)
        || !is_tensor_expr(&other.expr, codegen)
        || !is_f32_tensor(codegen, receiver)
    {
        return Ok(false);
    }
    generate_matmul(codegen, receiver, &other.expr, writer)?;
    Ok(true)
}
