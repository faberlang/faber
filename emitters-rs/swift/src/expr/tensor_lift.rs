//! Shared classification and Swift lowering for numeric tensor lifts.

use super::{exact, generate_expr};
use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirLiteral, HirStoreKind,
    HirStoreSite, HirUnOp,
};
use radix_types::{NumericWidth, Primitive, Type, TypeId};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum LiftOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    TrueDiv,
    Neg,
    Coalesce,
    Maximum,
    Minimum,
    /// Elementwise numeric comparison (`≺ ≻ ≼ ≽ ≅ ≇`): tensor/tensor or
    /// tensor/scalar, producing a boolean tensor cell per element.
    Compare(HirBinOp),
    /// `et` over boolean cells.
    And,
    /// `aut` over boolean cells.
    Or,
    /// `non` over boolean cells.
    Not,
    /// `≡ ≢` between two tensors: a gate-admission marker only. Whole-tensor
    /// equality is not an elementwise lift, so emission stays with
    /// `ops::generate_tensor_equality` via the `Ok(false)` fall-through.
    TensorEquality,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementKind {
    Integer,
    Float,
    Nullable,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Side {
    Tensor,
    Scalar,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LiftPlan {
    pub(crate) operation: LiftOp,
    pub(crate) lhs: Side,
    pub(crate) rhs: Option<Side>,
    pub(crate) lhs_kind: ElementKind,
    pub(crate) rhs_kind: Option<ElementKind>,
    pub(crate) result_element: TypeId,
    pub(crate) result_kind: ElementKind,
}

fn peel_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

fn tensor_element(codegen: &SwiftCodegen<'_>, ty: Option<TypeId>) -> Option<TypeId> {
    let ty = peel_type(codegen, ty?);
    match codegen.types.get(ty) {
        Type::Tensor(element, _) => Some(*element),
        Type::Vector(_, _) | Type::Matrix(_, _) => None,
        _ => None,
    }
}

fn float_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(peel_type(codegen, ty)),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
            | Type::PolicyFloat(_, NumericWidth::F32 | NumericWidth::F64)
    )
}

fn element_kind(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<ElementKind> {
    if exact::shape_of_type_id(codegen, ty).is_some() {
        Some(ElementKind::Integer)
    } else if float_type(codegen, ty) {
        Some(ElementKind::Float)
    } else {
        None
    }
}

fn bool_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(peel_type(codegen, ty)),
        Type::Primitive(Primitive::Bool)
    )
}

fn scalar_kind(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<ElementKind> {
    if let Some(ty) = expr.ty {
        return element_kind(codegen, ty);
    }
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_)) => Some(ElementKind::Integer),
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => Some(ElementKind::Float),
        _ => None,
    }
}

fn side(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<(Side, ElementKind)> {
    if let Some(element) = tensor_element(codegen, expr.ty) {
        return Some((Side::Tensor, element_kind(codegen, element)?));
    }
    Some((Side::Scalar, scalar_kind(codegen, expr)?))
}

fn classify_coalesce(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind else {
        return None;
    };
    let nullable_element = tensor_element(codegen, lhs.ty)?;
    let Type::Option(payload) = codegen.types.get(peel_type(codegen, nullable_element)) else {
        return None;
    };
    let payload = peel_type(codegen, *payload);
    let fallback = rhs.ty.map(|ty| peel_type(codegen, ty));
    if tensor_element(codegen, rhs.ty).is_some()
        || fallback.is_some_and(|fallback| !codegen.types.equals(payload, fallback))
    {
        return None;
    }
    let result_element = tensor_element(codegen, expr.ty)?;
    if !codegen
        .types
        .equals(payload, peel_type(codegen, result_element))
    {
        return None;
    }
    Some(LiftPlan {
        operation: LiftOp::Coalesce,
        lhs: Side::Tensor,
        rhs: Some(Side::Scalar),
        lhs_kind: ElementKind::Nullable,
        rhs_kind: Some(ElementKind::Other),
        result_element,
        result_kind: ElementKind::Other,
    })
}

/// Classify a tensor method extremum by its typed receiver and argument shapes.
fn classify_extremum(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, None) = &expr.kind else {
        return None;
    };
    let [arg] = args.as_slice() else {
        return None;
    };
    let operation =
        match radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)) {
            Some(radix_intrinsics::IntrinsicId::Maximum) => LiftOp::Maximum,
            Some(radix_intrinsics::IntrinsicId::Minimum) => LiftOp::Minimum,
            _ => return None,
        };
    tensor_element(codegen, receiver.ty)?;
    let result_element = tensor_element(codegen, expr.ty)?;
    let (lhs, lhs_kind) = side(codegen, receiver)?;
    let (rhs, rhs_kind) = side(codegen, &arg.expr)?;
    let result_kind = element_kind(codegen, result_element)?;
    if lhs != Side::Tensor || lhs_kind != rhs_kind || lhs_kind != result_kind {
        return None;
    }
    Some(LiftPlan {
        operation,
        lhs,
        rhs: Some(rhs),
        lhs_kind,
        rhs_kind: Some(rhs_kind),
        result_element,
        result_kind,
    })
}

/// `et` / `aut` / `non` over boolean tensor cells, with a boolean scalar
/// peer. All operand sides are boolean: the numeric element kinds do not
/// apply, and the result is a boolean tensor.
fn classify_logic(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    let (operation, lhs_expr, rhs_expr) = match &expr.kind {
        HirExpressionKind::Binary(op @ (HirBinOp::And | HirBinOp::Or), lhs, rhs) => {
            let operation = if *op == HirBinOp::And {
                LiftOp::And
            } else {
                LiftOp::Or
            };
            (operation, &**lhs, Some(&**rhs))
        }
        HirExpressionKind::Unary(HirUnOp::Not, operand) => (LiftOp::Not, &**operand, None),
        _ => return None,
    };
    let bool_side = |expr: &HirExpression| -> Option<Side> {
        if let Some(element) = tensor_element(codegen, expr.ty) {
            return bool_type(codegen, element).then_some(Side::Tensor);
        }
        let is_bool = match expr.ty {
            Some(ty) => bool_type(codegen, ty),
            None => matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Bool(_))),
        };
        is_bool.then_some(Side::Scalar)
    };
    let lhs = bool_side(lhs_expr)?;
    let rhs = match rhs_expr {
        Some(expr) => Some(bool_side(expr)?),
        None => None,
    };
    if lhs == Side::Scalar && rhs == Some(Side::Scalar) {
        return None;
    }
    let result_element = tensor_element(codegen, expr.ty)?;
    bool_type(codegen, result_element).then_some(LiftPlan {
        operation,
        lhs,
        rhs,
        lhs_kind: ElementKind::Other,
        rhs_kind: rhs.map(|_| ElementKind::Other),
        result_element,
        result_kind: ElementKind::Other,
    })
}

/// Elementwise numeric comparison lifted per cell; the result element is
/// boolean, so the plan carries the numeric operand kinds in `lhs_kind` and
/// `rhs_kind` and a boolean `result_kind`.
fn classify_compare(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
        return None;
    };
    if !matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    ) {
        return None;
    }
    if tensor_element(codegen, lhs.ty).is_none() && tensor_element(codegen, rhs.ty).is_none() {
        return None;
    }
    let result_element = tensor_element(codegen, expr.ty)?;
    if !bool_type(codegen, result_element) {
        return None;
    }
    let (lhs, lhs_kind) = side(codegen, lhs)?;
    let (rhs, rhs_kind) = side(codegen, rhs)?;
    Some(LiftPlan {
        operation: LiftOp::Compare(*op),
        lhs,
        rhs: Some(rhs),
        lhs_kind,
        rhs_kind: Some(rhs_kind),
        result_element,
        result_kind: ElementKind::Other,
    })
}

/// Classify the elementwise boolean-mask methods `.eq`/`.neq` on a tensor
/// receiver: one boolean cell per element, tensor–tensor or tensor–scalar
/// (a scalar operand broadcasts). Cell semantics ride the comparison lift:
/// float pairs compare through the native `==`/`!=` (under which a NaN cell
/// is unequal to itself), integer pairs through `Int128`, and a mixed
/// integer/float pair through the exact scalar helpers (ruling 22: the
/// integer is never rounded). The result must be the bool tensor the
/// typechecker produced for the call.
fn classify_mask_method(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    arg: &HirExpression,
    negate: bool,
) -> Option<LiftPlan> {
    let receiver_element = tensor_element(codegen, receiver.ty)?;
    let lhs_kind = element_kind(codegen, receiver_element)?;
    let result_element = tensor_element(codegen, expr.ty)?;
    if !bool_type(codegen, result_element) {
        return None;
    }
    let (rhs, rhs_kind) = side(codegen, arg)?;
    Some(LiftPlan {
        operation: LiftOp::Compare(if negate {
            HirBinOp::ApproxNotEq
        } else {
            HirBinOp::ApproxEq
        }),
        lhs: Side::Tensor,
        rhs: Some(rhs),
        lhs_kind,
        rhs_kind: Some(rhs_kind),
        result_element,
        result_kind: ElementKind::Other,
    })
}

// Only admit carriers for which the generated Swift `==` is available.
fn equality_cell(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    bool_type(codegen, ty)
        || element_kind(codegen, ty).is_some()
        // Float16 has native Swift equality even though arithmetic lifts do not
        // yet admit that carrier. BF16 has no Swift carrier.
        || matches!(
            codegen.types.get(peel_type(codegen, ty)),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F16)
                | Type::PolicyFloat(_, NumericWidth::F16)
        )
        || matches!(codegen.types.get(peel_type(codegen, ty)), Type::Bits(width) if !width.is_non_byte())
        || matches!(
            codegen.types.get(peel_type(codegen, ty)),
            Type::Primitive(
                Primitive::String | Primitive::Ascii | Primitive::Instant
            ) | Type::SizedInstant(_)
                | Type::BoundedAscii { .. }
                | Type::BoundedString { .. }
        )
}

/// `≡ ≢` between two tensors: admitted so the module gate lets the shared
/// whole-tensor equality through. The plan is a marker; the elementwise
/// emitter never lowers it (see [`LiftOp::TensorEquality`]).
fn classify_tensor_equality(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind else {
        return None;
    };
    if !matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) {
        return None;
    }
    let left_element = tensor_element(codegen, lhs.ty)?;
    let right_element = tensor_element(codegen, rhs.ty)?;
    // List cells compare their elements explicitly in generate_tensor_equality,
    // avoiding Swift Array's shared-storage shortcut for floating-point NaNs.
    let comparable = equality_cell(codegen, left_element)
        || matches!(codegen.types.get(peel_type(codegen, left_element)),
            Type::Array(element) if equality_cell(codegen, *element));
    if !comparable
        || !codegen.types.equals(
            peel_type(codegen, left_element),
            peel_type(codegen, right_element),
        )
    {
        return None;
    }
    let result = expr.ty?;
    if !bool_type(codegen, result) {
        return None;
    }
    Some(LiftPlan {
        operation: LiftOp::TensorEquality,
        lhs: Side::Tensor,
        rhs: Some(Side::Tensor),
        lhs_kind: ElementKind::Other,
        rhs_kind: Some(ElementKind::Other),
        result_element: result,
        result_kind: ElementKind::Other,
    })
}

/// Classify only the tensor operations this emitter actually lowers.
pub(crate) fn classify_lift(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<LiftPlan> {
    if let Some(plan) = classify_coalesce(codegen, expr) {
        return Some(plan);
    }
    if let Some(plan) = classify_extremum(codegen, expr) {
        return Some(plan);
    }
    if let Some(plan) = classify_logic(codegen, expr) {
        return Some(plan);
    }
    if let Some(plan) = classify_compare(codegen, expr) {
        return Some(plan);
    }
    if let Some(plan) = classify_tensor_equality(codegen, expr) {
        return Some(plan);
    }
    let (operation, lhs_expr, rhs_expr) = match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if (tensor_element(codegen, lhs.ty).is_some()
                || tensor_element(codegen, rhs.ty).is_some())
                && matches!(
                    op,
                    HirBinOp::Add
                        | HirBinOp::Sub
                        | HirBinOp::Mul
                        | HirBinOp::Div
                        | HirBinOp::Mod
                        | HirBinOp::TrueDiv
                ) =>
        {
            let operation = match op {
                HirBinOp::Add => LiftOp::Add,
                HirBinOp::Sub => LiftOp::Sub,
                HirBinOp::Mul => LiftOp::Mul,
                HirBinOp::Div => LiftOp::Div,
                HirBinOp::Mod => LiftOp::Mod,
                HirBinOp::TrueDiv => LiftOp::TrueDiv,
                _ => return None,
            };
            (operation, &**lhs, Some(&**rhs))
        }
        HirExpressionKind::Binary(op @ (HirBinOp::Hadamard | HirBinOp::HadamardDiv), lhs, rhs)
            if tensor_element(codegen, lhs.ty).is_some_and(|left| {
                tensor_element(codegen, rhs.ty)
                    .is_some_and(|right| codegen.types.equals(left, right))
            }) =>
        {
            let operation = if *op == HirBinOp::Hadamard {
                LiftOp::Mul
            } else {
                LiftOp::Div
            };
            (operation, &**lhs, Some(&**rhs))
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand)
            if tensor_element(codegen, operand.ty).is_some() =>
        {
            (LiftOp::Neg, &**operand, None)
        }
        _ => return None,
    };
    let result_element = tensor_element(codegen, expr.ty)?;
    let result_kind = element_kind(codegen, result_element)?;
    let (lhs, lhs_kind) = side(codegen, lhs_expr)?;
    let (rhs, rhs_kind) = if let Some(rhs_expr) = rhs_expr {
        let (rhs, kind) = side(codegen, rhs_expr)?;
        (Some(rhs), Some(kind))
    } else {
        (None, None)
    };
    if result_kind == ElementKind::Integer
        && (lhs_kind != ElementKind::Integer
            || rhs_kind.is_some_and(|kind| kind != ElementKind::Integer)
            || operation == LiftOp::TrueDiv)
    {
        return None;
    }
    Some(LiftPlan {
        operation,
        lhs,
        rhs,
        lhs_kind,
        rhs_kind,
        result_element,
        result_kind,
    })
}

pub(crate) fn refuse(label: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("tensor {label} is not supported on the swift target"),
        vec![
            DiagnosticArg::new("issue", radix_codegen_shared::tensor_lift_gate::ISSUE),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "swift"),
        ],
    )
}

fn binary_label(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::Div => "/",
        HirBinOp::Mod => "%",
        HirBinOp::TrueDiv => "÷",
        HirBinOp::Hadamard => "⊙",
        HirBinOp::HadamardDiv => "⊘",
        HirBinOp::FuzzyEq => "≈",
        HirBinOp::FuzzyNotEq => "≉",
        HirBinOp::Lt => "≺",
        HirBinOp::Gt => "≻",
        HirBinOp::LtEq => "≼",
        HirBinOp::GtEq => "≽",
        HirBinOp::ApproxEq => "≅",
        HirBinOp::ApproxNotEq => "≇",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        HirBinOp::Eq | HirBinOp::StrictEq => "=",
        HirBinOp::NotEq | HirBinOp::StrictNotEq => "≠",
        _ => "operator",
    }
}

pub(crate) fn is_tensor(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    tensor_element(codegen, expr.ty).is_some()
}

fn exact_cell(plan: &LiftPlan, left: &str, right: Option<&str>) -> Option<String> {
    let left = format!("Int128({left})");
    match (plan.operation, right) {
        (LiftOp::Add, Some(right)) => Some(format!("faberXAdd({left}, Int128({right}))")),
        (LiftOp::Sub, Some(right)) => Some(format!("faberXSub({left}, Int128({right}))")),
        (LiftOp::Mul, Some(right)) => Some(format!("faberXMul({left}, Int128({right}))")),
        (LiftOp::Div, Some(right)) => Some(format!("faberXDiv({left}, Int128({right}))")),
        (LiftOp::Mod, Some(right)) => Some(format!("faberXMod({left}, Int128({right}))")),
        (LiftOp::Neg, None) => Some(format!("faberXNeg({left})")),
        _ => None,
    }
}

pub(crate) fn float_extremum_body(is_max: bool, left: &str, right: &str) -> String {
    let (order, zero_sign) = if is_max {
        (">", "plus")
    } else {
        ("<", "minus")
    };
    format!(
        "({left}.isNaN || {right}.isNaN) ? {left} + {right} : \
         (({left} {order} {right} || ({left} == {right} && {left}.sign == .{zero_sign})) ? {left} : {right})"
    )
}

fn write_float_extremum(
    codegen: &SwiftCodegen<'_>,
    result_element: TypeId,
    is_max: bool,
    left: &str,
    right: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ty = crate::types::type_to_swift(codegen, result_element)?;
    let body = float_extremum_body(is_max, "a", "b");
    writer.write(&format!(
        "{{ (a: {ty}, b: {ty}) -> {ty} in {body} }}({ty}({left}), {ty}({right}))"
    ));
    Ok(())
}

fn write_extremum_cell(
    codegen: &SwiftCodegen<'_>,
    plan: &LiftPlan,
    is_max: bool,
    left: &str,
    right: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.result_kind {
        ElementKind::Integer => {
            let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
            let ordering = if is_max { ">" } else { "<" };
            writer.write(&format!(
                "(Int128({left}) {ordering} Int128({right}) ? {result_ty}(Int128({left})) : {result_ty}(Int128({right})))"
            ));
            Ok(())
        }
        ElementKind::Float => {
            write_float_extremum(codegen, plan.result_element, is_max, left, right, writer)
        }
        ElementKind::Nullable | ElementKind::Other => Err(CodegenError {
            message: "non-numeric result in tensor extremum".to_owned(),
            args: Vec::new(),
        }),
    }
}

fn write_cell(
    codegen: &SwiftCodegen<'_>,
    plan: &LiftPlan,
    left: &str,
    right: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.operation {
        LiftOp::TensorEquality => {
            return Err(CodegenError {
                message: "whole-tensor equality is not an elementwise lift".to_owned(),
                args: Vec::new(),
            });
        }
        LiftOp::And | LiftOp::Or => {
            let right = right.ok_or_else(|| CodegenError {
                message: "tensor logic lift has no right operand".to_owned(),
                args: Vec::new(),
            })?;
            let operator = if plan.operation == LiftOp::And {
                "&&"
            } else {
                "||"
            };
            writer.write(&format!("({left} {operator} {right})"));
            return Ok(());
        }
        LiftOp::Not => {
            writer.write(&format!("(!{left})"));
            return Ok(());
        }
        LiftOp::Compare(op) => {
            write_compare_cell(plan, op, left, right, writer)?;
            return Ok(());
        }
        _ => {}
    }
    if plan.operation == LiftOp::Coalesce {
        let right = right.ok_or_else(|| CodegenError {
            message: "tensor coalesce lift has no fallback".to_owned(),
            args: Vec::new(),
        })?;
        writer.write(&format!("({left} ?? {right})"));
        return Ok(());
    }
    if matches!(plan.operation, LiftOp::Maximum | LiftOp::Minimum) {
        let right = right.ok_or_else(|| CodegenError {
            message: "tensor extremum lift has no peer".to_owned(),
            args: Vec::new(),
        })?;
        return write_extremum_cell(
            codegen,
            plan,
            plan.operation == LiftOp::Maximum,
            left,
            right,
            writer,
        );
    }
    if plan.result_kind == ElementKind::Integer
        && (plan.lhs_kind != ElementKind::Integer
            || plan
                .rhs_kind
                .is_some_and(|kind| kind != ElementKind::Integer))
    {
        return Err(CodegenError {
            message: "non-integer operand in integer tensor lift".to_owned(),
            args: Vec::new(),
        });
    }
    match plan.result_kind {
        ElementKind::Integer => {
            let site = HirStoreSite {
                kind: HirStoreKind::Element,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            };
            let value = exact_cell(plan, left, right).ok_or_else(|| CodegenError {
                message: "invalid integer tensor lift plan".to_owned(),
                args: Vec::new(),
            })?;
            exact::write_cell_landing(codegen, plan.result_element, &site, &value, writer)
        }
        ElementKind::Float => {
            let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
            if plan.operation == LiftOp::Neg {
                writer.write(&format!("-{result_ty}({left})"));
                return Ok(());
            }
            let right = right.ok_or_else(|| CodegenError {
                message: "binary float tensor lift has no right operand".to_owned(),
                args: Vec::new(),
            })?;
            if plan.operation == LiftOp::TrueDiv
                && plan.lhs_kind == ElementKind::Integer
                && plan.rhs_kind == Some(ElementKind::Integer)
            {
                writer.write(&format!(
                    "faberXDivF(Int128({left}), Int128({right}), {result_ty}.self)"
                ));
                return Ok(());
            }
            if plan.operation == LiftOp::Mod {
                writer.write("({ () -> ");
                writer.write(&result_ty);
                writer.write(" in let __a: ");
                writer.write(&result_ty);
                writer.write(&format!(
                    " = {result_ty}({left}); let __b: {result_ty} = {result_ty}({right});"
                ));
                super::ops::write_float_floor_remainder_body(&result_ty, writer);
                writer.write(" })()");
                return Ok(());
            }
            writer.write(&format!("{result_ty}({left})"));
            let operator = match plan.operation {
                LiftOp::Add => "+",
                LiftOp::Sub => "-",
                LiftOp::Mul => "*",
                LiftOp::Div | LiftOp::TrueDiv => "/",
                LiftOp::Mod => {
                    return Err(CodegenError {
                        message: "remainder operation was not lowered in float tensor lift"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
                LiftOp::Neg => {
                    return Err(CodegenError {
                        message: "unary operation in binary float tensor lift".to_owned(),
                        args: Vec::new(),
                    });
                }
                LiftOp::Coalesce
                | LiftOp::Maximum
                | LiftOp::Minimum
                | LiftOp::Compare(_)
                | LiftOp::And
                | LiftOp::Or
                | LiftOp::Not
                | LiftOp::TensorEquality => {
                    return Err(CodegenError {
                        message: "non-arithmetic operation in float tensor lift".to_owned(),
                        args: Vec::new(),
                    });
                }
            };
            writer.write(&format!(" {operator} {result_ty}({right})"));
            Ok(())
        }
        ElementKind::Nullable | ElementKind::Other => Err(CodegenError {
            message: "non-numeric result in arithmetic tensor lift".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// One boolean comparison cell: integer pairs compare through `Int128`
/// (exact across mixed widths), float pairs through the native operators on
/// `Double` (under which NaN is unordered), and a mixed integer/float
/// pair rides the exact scalar helpers (ruling 22: the integer is never
/// rounded to the float). A float on the left mirrors the ordering instead.
fn write_compare_cell(
    plan: &LiftPlan,
    op: HirBinOp,
    left: &str,
    right: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let right = right.ok_or_else(|| CodegenError {
        message: "tensor comparison lift has no right operand".to_owned(),
        args: Vec::new(),
    })?;
    let glyph = exact::comparison_glyph(op);
    match (plan.lhs_kind, plan.rhs_kind) {
        (ElementKind::Integer, Some(ElementKind::Integer)) => {
            writer.write(&format!("(Int128({left}) {glyph} Int128({right}))"));
        }
        (ElementKind::Float, Some(ElementKind::Float)) => {
            writer.write(&format!("(Double({left}) {glyph} Double({right}))"));
        }
        (ElementKind::Integer, Some(ElementKind::Float)) => {
            write_int_float_compare(op, left, right, false, writer);
        }
        (ElementKind::Float, Some(ElementKind::Integer)) => {
            // `f op x` is `x op' f` with the ordering mirrored.
            write_int_float_compare(op, right, left, true, writer);
        }
        _ => {
            return Err(CodegenError {
                message: "non-numeric operand in tensor comparison lift".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// The exact integer/float comparison helpers: `mirrored` is set when the
/// integer is the right operand, so the ordering is mirrored onto the
/// integer-first helper (`f < x` is `x > f`).
fn write_int_float_compare(
    op: HirBinOp,
    int: &str,
    float: &str,
    mirrored: bool,
    writer: &mut CodeWriter,
) {
    let effective = if mirrored {
        match op {
            HirBinOp::Lt => HirBinOp::Gt,
            HirBinOp::Gt => HirBinOp::Lt,
            HirBinOp::LtEq => HirBinOp::GtEq,
            HirBinOp::GtEq => HirBinOp::LtEq,
            other => other,
        }
    } else {
        op
    };
    let (negate, name) = match effective {
        HirBinOp::Lt => (false, "faberXLtF"),
        HirBinOp::Gt => (false, "faberXGtF"),
        HirBinOp::LtEq => (false, "faberXLeF"),
        HirBinOp::GtEq => (false, "faberXGeF"),
        HirBinOp::ApproxNotEq => (true, "faberXEqF"),
        _ => (false, "faberXEqF"),
    };
    if negate {
        writer.write("!");
    }
    writer.write(&format!("{name}(Int128({int}), Double({float}))"));
}

fn write_lift_head(
    codegen: &SwiftCodegen<'_>,
    plan: &LiftPlan,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
    let throws = codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get();
    writer.write("(");
    if throws {
        writer.write("try ");
    }
    writer.write("{ ()");
    if throws {
        writer.write(" throws");
    }
    writer.write(&format!(" -> FaberTensor<{result_ty}> in "));
    Ok(())
}

/// Emit a classified lift in one closure, evaluating each operand once in source order.
pub(crate) fn generate_lift(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    plan: LiftPlan,
    lhs: &HirExpression,
    rhs: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if plan.rhs.is_some() != rhs.is_some() {
        return Err(CodegenError {
            message: "tensor lift plan and operands disagree".to_owned(),
            args: Vec::new(),
        });
    }
    let id = expr.id.0;
    let left_name = format!("_fabl{id}");
    let right_name = format!("_fabr{id}");
    write_lift_head(codegen, &plan, writer)?;
    writer.write(&format!("let {left_name} = "));
    generate_expr(codegen, lhs, writer)?;
    if let Some(rhs) = rhs {
        if plan.operation == LiftOp::Coalesce {
            let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
            writer.write(&format!("; let {right_name}: {result_ty} = "));
        } else {
            writer.write(&format!("; let {right_name} = "));
        }
        generate_expr(codegen, rhs, writer)?;
    }
    writer.write("; return ");
    match (plan.lhs, plan.rhs) {
        (Side::Tensor, Some(Side::Tensor)) => {
            writer.write(&format!("{left_name}.zipCells({right_name}) {{ l, r in "));
            write_cell(codegen, &plan, "l", Some("r"), writer)?;
        }
        (Side::Tensor, Some(Side::Scalar)) => {
            writer.write(&format!("{left_name}.mapCells {{ l in "));
            write_cell(codegen, &plan, "l", Some(&right_name), writer)?;
        }
        (Side::Scalar, Some(Side::Tensor)) => {
            writer.write(&format!("{right_name}.mapCells {{ r in "));
            write_cell(codegen, &plan, &left_name, Some("r"), writer)?;
        }
        (Side::Tensor, None) => {
            writer.write(&format!("{left_name}.mapCells {{ v in "));
            write_cell(codegen, &plan, "v", None, writer)?;
        }
        _ => {
            return Err(CodegenError {
                message: "tensor lift plan has no tensor operand".to_owned(),
                args: Vec::new(),
            });
        }
    }
    writer.write(" } }())");
    Ok(())
}

/// One branch of a mask select: a tensor of the result element's kind, or a
/// scalar of that kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectBranch {
    Tensor,
    Scalar,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectPlan {
    pub(crate) then_branch: SelectBranch,
    pub(crate) else_branch: SelectBranch,
    pub(crate) result_element: TypeId,
    pub(crate) result_kind: ElementKind,
}

/// The lone tail expression of a select branch, or `None` when the branch
/// carries statements (then the construct is a conditional, not a select).
fn branch_value(block: &HirBlock) -> Option<&HirExpression> {
    if block.statements.is_empty() {
        block.expr.as_deref()
    } else {
        None
    }
}

fn select_branch(
    codegen: &SwiftCodegen<'_>,
    value: &HirExpression,
    result_kind: ElementKind,
    result_element: TypeId,
) -> Option<SelectBranch> {
    if result_kind == ElementKind::Other {
        if let Some(ty) = value.ty {
            let (side, element) = match tensor_element(codegen, Some(ty)) {
                Some(element) => (SelectBranch::Tensor, element),
                None => (SelectBranch::Scalar, ty),
            };
            return codegen
                .types
                .equals(
                    peel_type(codegen, element),
                    peel_type(codegen, result_element),
                )
                .then_some(side);
        }
        return (bool_type(codegen, result_element)
            && matches!(value.kind, HirExpressionKind::Literal(HirLiteral::Bool(_))))
        .then_some(SelectBranch::Scalar);
    }
    if let Some(element) = tensor_element(codegen, value.ty) {
        // The checker joins branch elements; a differing width lands through
        // the same cell landing as the arithmetic lift.
        return (element_kind(codegen, element) == Some(result_kind))
            .then_some(SelectBranch::Tensor);
    }
    (scalar_kind(codegen, value) == Some(result_kind)).then_some(SelectBranch::Scalar)
}

/// Classify a `✓ ... ✗ ...` select whose condition is a boolean tensor: the
/// mask element and both branch values must be plain expression forms with
/// a compatible result element. Every other shape stays refused by the shared
/// gate (a conditional over a mask is not a truth value).
pub(crate) fn classify_select(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<SelectPlan> {
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block: Some(else_block),
    } = &expr.kind
    else {
        return None;
    };
    let mask_element = tensor_element(codegen, cond.ty)?;
    if !bool_type(codegen, mask_element) {
        return None;
    }
    let then_value = branch_value(then_block)?;
    let else_value = branch_value(else_block)?;
    let result_element = tensor_element(codegen, expr.ty)?;
    let result_kind = if bool_type(codegen, result_element) {
        ElementKind::Other
    } else {
        element_kind(codegen, result_element).unwrap_or(ElementKind::Other)
    };
    let then_branch = select_branch(codegen, then_value, result_kind, result_element)?;
    let else_branch = select_branch(codegen, else_value, result_kind, result_element)?;
    Some(SelectPlan {
        then_branch,
        else_branch,
        result_element,
        result_kind,
    })
}

/// The per-cell landing of one select branch value: integers store through
/// the exact element landing (so a joined width narrows exactly like the
/// arithmetic lift), floats cast to the result element's carrier.
fn write_select_landing(
    codegen: &SwiftCodegen<'_>,
    plan: &SelectPlan,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match plan.result_kind {
        ElementKind::Integer => {
            let site = HirStoreSite {
                kind: HirStoreKind::Element,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            };
            exact::write_cell_landing(codegen, plan.result_element, &site, value, writer)
        }
        ElementKind::Float => {
            let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
            writer.write(&format!("{result_ty}({value})"));
            Ok(())
        }
        ElementKind::Other => {
            writer.write(value);
            Ok(())
        }
        ElementKind::Nullable => Err(CodegenError {
            message: "non-numeric element in tensor select lift".to_owned(),
            args: Vec::new(),
        }),
    }
}

fn write_select_cell(
    codegen: &SwiftCodegen<'_>,
    plan: &SelectPlan,
    cond: &str,
    then_value: &str,
    else_value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    writer.write(cond);
    writer.write(" ? ");
    write_select_landing(codegen, plan, then_value, writer)?;
    writer.write(" : ");
    write_select_landing(codegen, plan, else_value, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a mask select in one closure: the mask, then the then-branch, then
/// the else-branch are evaluated into locals in that order (never
/// short-circuited), and the per-cell select follows.
pub(crate) fn generate_select(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    plan: SelectPlan,
    cond: &HirExpression,
    then_value: &HirExpression,
    else_value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let id = expr.id.0;
    let mask_name = format!("_fabs{id}");
    let then_name = format!("_fabt{id}");
    let else_name = format!("_fabe{id}");
    let result_ty = crate::types::type_to_swift(codegen, plan.result_element)?;
    let throws = codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get();
    writer.write("(");
    if throws {
        writer.write("try ");
    }
    writer.write("{ ()");
    if throws {
        writer.write(" throws");
    }
    writer.write(&format!(" -> FaberTensor<{result_ty}> in "));
    writer.write(&format!("let {mask_name} = "));
    generate_expr(codegen, cond, writer)?;
    let branch_type = |branch| match branch {
        SelectBranch::Scalar => result_ty.clone(),
        SelectBranch::Tensor => format!("FaberTensor<{result_ty}>"),
    };
    if plan.result_kind == ElementKind::Other {
        writer.write(&format!(
            "; let {then_name}: {} = ",
            branch_type(plan.then_branch)
        ));
    } else {
        writer.write(&format!("; let {then_name} = "));
    }
    generate_expr(codegen, then_value, writer)?;
    if plan.result_kind == ElementKind::Other {
        writer.write(&format!(
            "; let {else_name}: {} = ",
            branch_type(plan.else_branch)
        ));
    } else {
        writer.write(&format!("; let {else_name} = "));
    }
    generate_expr(codegen, else_value, writer)?;
    writer.write("; ");
    match (plan.then_branch, plan.else_branch) {
        (SelectBranch::Scalar, SelectBranch::Scalar) => {
            writer.write(&format!("return {mask_name}.mapCells {{ c in "));
            write_select_cell(codegen, &plan, "c", &then_name, &else_name, writer)?;
            writer.write(" } ");
        }
        (SelectBranch::Tensor, SelectBranch::Scalar) => {
            writer.write(&format!(
                "return {mask_name}.zipCells({then_name}) {{ c, tv in "
            ));
            write_select_cell(codegen, &plan, "c", "tv", &else_name, writer)?;
            writer.write(" } ");
        }
        (SelectBranch::Scalar, SelectBranch::Tensor) => {
            writer.write(&format!(
                "return {mask_name}.zipCells({else_name}) {{ c, ev in "
            ));
            write_select_cell(codegen, &plan, "c", &then_name, "ev", writer)?;
            writer.write(" } ");
        }
        (SelectBranch::Tensor, SelectBranch::Tensor) => {
            writer.write(&format!("precondition({mask_name}.shape == {then_name}.shape, \"tensor lift shapes differ\"); precondition({mask_name}.shape == {else_name}.shape, \"tensor lift shapes differ\"); "));
            let data_name = format!("_fabd{id}");
            let index_name = format!("_fabi{id}");
            writer.write(&format!(
                "var {data_name}: [{result_ty}] = []; \
                 {data_name}.reserveCapacity({mask_name}.data.count); \
                 for {index_name} in 0..<{mask_name}.data.count {{ \
                 {data_name}.append("
            ));
            write_select_cell(
                codegen,
                &plan,
                &format!("{mask_name}.data[{index_name}]"),
                &format!("{then_name}.data[{index_name}]"),
                &format!("{else_name}.data[{index_name}]"),
                writer,
            )?;
            writer.write(&format!(
                ") }}; \
                 return FaberTensor<{result_ty}>(data: {data_name}, shape: {mask_name}.shape)"
            ));
        }
    }
    writer.write("}())");
    Ok(())
}

/// Generate a mask select over a tensor condition; `Ok(false)` when the
/// conditional is not a select this emitter lowers.
pub(crate) fn try_generate_select(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(plan) = classify_select(codegen, expr) else {
        return Ok(false);
    };
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block: Some(else_block),
    } = &expr.kind
    else {
        return Ok(false);
    };
    let (Some(then_value), Some(else_value)) = (branch_value(then_block), branch_value(else_block))
    else {
        return Ok(false);
    };
    generate_select(codegen, expr, plan, cond, then_value, else_value, writer)?;
    Ok(true)
}

/// Generate supported binary tensor lifts; unsupported numeric forms fail by the shared issue.
pub(crate) fn try_generate_binary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_tensor(codegen, lhs) && !is_tensor(codegen, rhs) {
        return Ok(false);
    }
    if !matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::Coalesce
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::And
            | HirBinOp::Or
    ) {
        if op == HirBinOp::Dot
            || (matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            ) && is_tensor(codegen, lhs)
                && is_tensor(codegen, rhs))
        {
            return Ok(false);
        }
        return Err(refuse(binary_label(op)));
    }
    let plan = classify_lift(codegen, expr).ok_or_else(|| refuse(binary_label(op)))?;
    generate_lift(codegen, expr, plan, lhs, Some(rhs), writer)?;
    Ok(true)
}

/// Generate unary tensor negation and refuse other unary tensor forms by name.
pub(crate) fn try_generate_unary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_tensor(codegen, operand) {
        return Ok(false);
    }
    let label = if op == HirUnOp::Neg {
        "-"
    } else {
        "unary operator"
    };
    let plan = classify_lift(codegen, expr).ok_or_else(|| refuse(label))?;
    generate_lift(codegen, expr, plan, operand, None, writer)?;
    Ok(true)
}

/// Lower a tensor `.eq`/`.neq` mask call, or return `Ok(false)` when the call
/// is not one (another dispatch keeps its own route). The receiver is bound
/// once, then the argument once, then one boolean cell per element:
/// tensor–tensor through `zipCells`, a scalar argument broadcast through
/// `mapCells`. A mask call this emitter cannot lower is refused under the
/// shared tensor-lift issue instead of the generic Tensor fall-through.
/// Like the tensor extrema, this intercepts before the collection dispatch
/// because that route does not carry the call expression the plan needs.
pub(crate) fn try_generate_mask_method(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method_name = codegen.resolve_symbol(method);
    let method_id = radix_intrinsics::IntrinsicId::from_canonical_key(method_name);
    if !matches!(
        method_id,
        Some(radix_intrinsics::IntrinsicId::Eq | radix_intrinsics::IntrinsicId::Neq)
    ) || !is_tensor(codegen, receiver)
    {
        return Ok(false);
    }
    let [arg] = args else {
        return Err(refuse(method_name));
    };
    let plan = classify_mask_method(
        codegen,
        expr,
        receiver,
        &arg.expr,
        method_id == Some(radix_intrinsics::IntrinsicId::Neq),
    )
    .ok_or_else(|| refuse(method_name))?;
    generate_lift(codegen, expr, plan, receiver, Some(&arg.expr), writer)?;
    Ok(true)
}
