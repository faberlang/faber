//! Lane-exact TypeScript lowering for register vectors.
//!
//! A vector is represented by its fixed-width array carrier on the TypeScript
//! route. Lifted expressions evaluate each operand once, walk the lanes, do
//! integer arithmetic in `bigint` (including floor division/remainder), then
//! leave each result lane through the result element's store policy.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    EXACT_CLAMP, EXACT_CMP_FLOAT_INT, EXACT_CMP_INT_FLOAT, EXACT_FLOAT_REM, EXACT_STORE,
    EXACT_TRUE_DIV, EXACT_WRAP,
};
use radix_hir::{HirCallArg, HirStoreKind, HirStoreSite};
use radix_types::FloatPolicy;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaneKind {
    Integer,
    Float,
    Bool,
}

fn vector_element(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Vector(element, _)) => Some(*element),
        _ => None,
    }
}

fn vector_result_element(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<TypeId> {
    vector_element(codegen, expr)
}

fn kind(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<LaneKind> {
    if exact::shape_of_type_id(codegen.types, ty).is_some() {
        return Some(LaneKind::Integer);
    }
    let ty = normalize_receiver_type(codegen.types.get(ty), codegen);
    Some(match ty {
        Type::Primitive(Primitive::Bool) => LaneKind::Bool,
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            LaneKind::Float
        }
        _ => return None,
    })
}

fn vector_lift_error(label: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("vector {label} is not supported on the ts target"),
        vec![
            DiagnosticArg::new(
                "issue",
                radix_codegen_shared::tensor_lift_gate::VECTOR_ISSUE,
            ),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "ts"),
        ],
    )
}

fn label(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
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
        _ => return None,
    })
}

fn is_integer(codegen: &TsCodegen<'_>, ty: TypeId) -> bool {
    exact::shape_of_type_id(codegen.types, ty).is_some()
}

fn write_bigint_operand(writer: &mut CodeWriter, value: &str) {
    writer.write("BigInt(");
    writer.write(value);
    writer.write(")");
}

pub(super) fn write_integer_result_store(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = exact::shape_of_type_id(codegen.types, element)
        .ok_or_else(|| vector_lift_error("integer lane store"))?;
    let site = HirStoreSite {
        kind: HirStoreKind::Element,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    };
    let bits = match shape.width {
        NumericWidth::I8 | NumericWidth::U8 => 8,
        NumericWidth::I16 | NumericWidth::U16 => 16,
        NumericWidth::I32 | NumericWidth::U32 => 32,
        _ => 64,
    };
    let signed = shape.width.is_signed_int();
    match shape.policy {
        exact::Policy::Trapping => {
            let (lo, hi) = shape.bounds();
            let suffix = if matches!(shape.width, NumericWidth::I64 | NumericWidth::U64) {
                "n"
            } else {
                ""
            };
            let store = codegen.runtime_store_helper(&EXACT_STORE, &site);
            writer.write(&store);
            writer.write("(");
            value(writer)?;
            writer.write(&format!(
                ", {lo}{suffix}, {hi}{suffix}, {}, \"collection element\", \"\")",
                exact::js_string(&shape.trap_name())
            ));
        }
        exact::Policy::Wrapping if shape.range.is_some() => {
            return exact::write_ranged_wrap_store(shape, value, writer);
        }
        exact::Policy::Wrapping => {
            let wrap = codegen.runtime_store_helper(&EXACT_WRAP, &site);
            writer.write(&wrap);
            writer.write("(");
            value(writer)?;
            writer.write(&format!(", {bits}, {signed})"));
        }
        exact::Policy::Saturating => {
            let (lo, hi) = shape.bounds();
            let suffix = if matches!(shape.width, NumericWidth::I64 | NumericWidth::U64) {
                "n"
            } else {
                ""
            };
            let clamp = codegen.runtime_store_helper(&EXACT_CLAMP, &site);
            writer.write(&clamp);
            writer.write("(");
            value(writer)?;
            writer.write(&format!(", {lo}{suffix}, {hi}{suffix})"));
        }
    }
    Ok(())
}

fn write_float_result_store(
    codegen: &TsCodegen<'_>,
    element: TypeId,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(cell) = super::ranged_float::cell(codegen, element) {
        if !matches!(cell.width, NumericWidth::F32 | NumericWidth::F64) {
            return Err(vector_lift_error("ranged float lane store"));
        }
        return super::ranged_float::write_store_wrapper(
            codegen,
            cell,
            " (collection element)",
            value,
            writer,
        );
    }
    let mut ty = codegen.types.get(element);
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = ty {
        ty = codegen.types.get(*inner);
    }
    let (policy, width) = match ty {
        Type::PolicyFloat(policy, width) => (Some(*policy), *width),
        Type::SizedNumeric(Primitive::Float, width) => (None, *width),
        Type::Primitive(Primitive::Float) => (None, NumericWidth::F64),
        _ => return Err(vector_lift_error("float lane store")),
    };
    let rounded = if width == NumericWidth::F32 {
        "Math.fround(__s)"
    } else {
        "__s"
    };
    if policy == Some(FloatPolicy::Saturating)
        && matches!(width, NumericWidth::F32 | NumericWidth::F64)
    {
        let message = exact::js_string(&format!(
            "NaN does not fit in `saturating<{}>` (collection element)",
            width.rust_type()
        ));
        writer.write(&format!("((__s: number): number => {{ const __r = {rounded}; if (Number.isNaN(__r)) {{ throw __faberRaise({message},70,false); }} return {}; }})(", exact::saturating_float_clamp(width)));
        value(writer)?;
        writer.write(")");
        return Ok(());
    }
    let Some(FloatPolicy::Trapping) = policy else {
        if width == NumericWidth::F32 {
            writer.write("Math.fround(");
            value(writer)?;
            writer.write(")");
        } else {
            value(writer)?;
        }
        return Ok(());
    };
    if !matches!(width, NumericWidth::F32 | NumericWidth::F64) {
        return Err(vector_lift_error("trapping float lane store"));
    }
    let fault = exact::float_cell_fault(width);
    writer.write("((__s: number): number => { const __r = ");
    writer.write(rounded);
    writer.write("; if (");
    writer.write(&fault);
    writer.write(") { throw __faberRaise((Number.isFinite(__r) ? String(__r) : Number.isNaN(__r) ? \"NaN\" : __r > 0 ? \"inf\" : \"-inf\") + ");
    writer.write(&exact::js_string(&format!(
        " does not fit in `{}` (collection element)",
        width.rust_type()
    )));
    writer.write(",70,false); } return __r; }) (");
    value(writer)?;
    writer.write(")");
    Ok(())
}

fn write_stored_lane(
    codegen: &TsCodegen<'_>,
    result_element: TypeId,
    result_kind: LaneKind,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match result_kind {
        LaneKind::Integer => write_integer_result_store(codegen, result_element, value, writer),
        LaneKind::Float => write_float_result_store(codegen, result_element, value, writer),
        LaneKind::Bool => value(writer),
    }
}

fn write_binary_lane(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lane_types: (Option<TypeId>, Option<TypeId>),
    lane_values: (&str, &str),
    result_element: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (left_lane, right_lane) = lane_values;
    let integer_lanes = lane_types.0.is_some_and(|ty| is_integer(codegen, ty))
        && lane_types.1.is_some_and(|ty| is_integer(codegen, ty));
    let result_kind =
        kind(codegen, result_element).ok_or_else(|| vector_lift_error("lane type"))?;

    let normalized_op = match op {
        HirBinOp::Hadamard => HirBinOp::Mul,
        HirBinOp::HadamardDiv => HirBinOp::Div,
        other => other,
    };
    let value = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::And
                | HirBinOp::Or
        ) {
            let left_kind = lane_types.0.and_then(|ty| kind(codegen, ty));
            let right_kind = lane_types.1.and_then(|ty| kind(codegen, ty));
            if left_kind != right_kind
                && matches!(
                    (left_kind, right_kind),
                    (Some(LaneKind::Integer), Some(LaneKind::Float))
                        | (Some(LaneKind::Float), Some(LaneKind::Integer))
                )
            {
                let (helper, integer_first) = if left_kind == Some(LaneKind::Integer) {
                    (&EXACT_CMP_INT_FLOAT, true)
                } else {
                    (&EXACT_CMP_FLOAT_INT, false)
                };
                let tail = match op {
                    HirBinOp::Lt => "__c !== null && __c < 0",
                    HirBinOp::Gt => "__c !== null && __c > 0",
                    HirBinOp::LtEq => "__c !== null && __c <= 0",
                    HirBinOp::GtEq => "__c !== null && __c >= 0",
                    HirBinOp::ApproxEq => "__c !== null && __c === 0",
                    HirBinOp::ApproxNotEq => "__c === null || __c !== 0",
                    _ => return Err(vector_lift_error(label(op).unwrap_or("operator"))),
                };
                writer.write("((__c: number | null) => ");
                writer.write(tail);
                writer.write(")(");
                writer.write(&codegen.runtime_helper(helper));
                writer.write("(");
                if integer_first {
                    write_bigint_operand(writer, left_lane);
                    writer.write(", ");
                    writer.write(right_lane);
                } else {
                    writer.write(left_lane);
                    writer.write(", ");
                    write_bigint_operand(writer, right_lane);
                }
                writer.write("))");
                return Ok(());
            }
            if integer_lanes {
                write_bigint_operand(writer, left_lane);
                writer.write(match op {
                    HirBinOp::Lt => " < ",
                    HirBinOp::Gt => " > ",
                    HirBinOp::LtEq => " <= ",
                    HirBinOp::GtEq => " >= ",
                    HirBinOp::ApproxEq => " === ",
                    _ => " !== ",
                });
                write_bigint_operand(writer, right_lane);
            } else {
                let token = match op {
                    HirBinOp::Lt => " < ",
                    HirBinOp::Gt => " > ",
                    HirBinOp::LtEq => " <= ",
                    HirBinOp::GtEq => " >= ",
                    HirBinOp::ApproxEq => " === ",
                    HirBinOp::ApproxNotEq => " !== ",
                    HirBinOp::And => " && ",
                    HirBinOp::Or => " || ",
                    _ => return Err(vector_lift_error(label(op).unwrap_or("operator"))),
                };
                writer.write(left_lane);
                writer.write(token);
                writer.write(right_lane);
            }
            return Ok(());
        }
        if op == HirBinOp::TrueDiv && integer_lanes {
            let item = codegen.runtime_helper(&EXACT_TRUE_DIV);
            return write_stored_lane(
                codegen,
                result_element,
                result_kind,
                |writer| {
                    writer.write(&item);
                    writer.write("(");
                    writer.write(left_lane);
                    writer.write(", ");
                    writer.write(right_lane);
                    writer.write(")");
                    Ok(())
                },
                writer,
            );
        }
        if integer_lanes
            && matches!(
                normalized_op,
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            )
        {
            let lhs_big = format!("BigInt({left_lane})");
            let rhs_big = format!("BigInt({right_lane})");
            let operator_value = match normalized_op {
                HirBinOp::Add => format!("({lhs_big} + {rhs_big})"),
                HirBinOp::Sub => format!("({lhs_big} - {rhs_big})"),
                HirBinOp::Mul => format!("({lhs_big} * {rhs_big})"),
                HirBinOp::Div => format!(
                    "((__x: bigint, __y: bigint) => {{ if (__y === 0n) throw __faberRaise(\"integer division failed\",70,false); const __q = __x / __y; return __x % __y !== 0n && (__x < 0n) !== (__y < 0n) ? __q - 1n : __q; }})({lhs_big}, {rhs_big})"
                ),
                HirBinOp::Mod => format!(
                    "((__x: bigint, __y: bigint) => {{ if (__y === 0n) throw __faberRaise(\"integer division failed\",70,false); const __r = __x % __y; return __r !== 0n && (__r < 0n) !== (__y < 0n) ? __r + __y : __r; }})({lhs_big}, {rhs_big})"
                ),
                _ => return Err(vector_lift_error(label(op).unwrap_or("operator"))),
            };
            return write_stored_lane(
                codegen,
                result_element,
                result_kind,
                |writer| {
                    writer.write(&operator_value);
                    Ok(())
                },
                writer,
            );
        }
        let token = match normalized_op {
            HirBinOp::Add => " + ",
            HirBinOp::Sub => " - ",
            HirBinOp::Mul => " * ",
            HirBinOp::Div | HirBinOp::TrueDiv => " / ",
            HirBinOp::Mod => " % ",
            _ => return Err(vector_lift_error(label(op).unwrap_or("operator"))),
        };
        write_stored_lane(
            codegen,
            result_element,
            result_kind,
            |writer| {
                if normalized_op == HirBinOp::Mod && result_kind == LaneKind::Float {
                    writer.write(&codegen.runtime_helper(&EXACT_FLOAT_REM));
                    writer.write("(");
                    writer.write(left_lane);
                    writer.write(", ");
                    writer.write(right_lane);
                    writer.write(")");
                } else {
                    writer.write(left_lane);
                    writer.write(token);
                    writer.write(right_lane);
                }
                Ok(())
            },
            writer,
        )
    };
    value(writer)
}

fn validate_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result: &HirExpression,
) -> Result<Option<(TypeId, LaneKind)>, CodegenError> {
    let Some(element) = vector_result_element(codegen, result) else {
        return Ok(None);
    };
    let operands = [lhs, rhs];
    let mut lane_kind = None;
    for operand in operands {
        let operand_type = operand
            .ty
            .ok_or_else(|| vector_lift_error(label(op).unwrap_or("operator")))?;
        let lane_type = vector_element(codegen, operand).unwrap_or(operand_type);
        let this_kind = kind(codegen, lane_type)
            .ok_or_else(|| vector_lift_error(label(op).unwrap_or("operator")))?;
        let comparison = matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        );
        if let Some(seen) = lane_kind
            && seen != this_kind
            && !(comparison
                && matches!(
                    (seen, this_kind),
                    (LaneKind::Integer, LaneKind::Float) | (LaneKind::Float, LaneKind::Integer)
                ))
        {
            return Err(vector_lift_error(label(op).unwrap_or("operator")));
        }
        if lane_kind.is_none() {
            lane_kind = Some(this_kind);
        }
    }
    let result_kind =
        kind(codegen, element).ok_or_else(|| vector_lift_error(label(op).unwrap_or("operator")))?;
    Ok(Some((element, result_kind)))
}

/// Emit an elementwise vector binary form, returning false when it is not a
/// vector-valued operator. Tensor and matrix lowering retain their own paths.
pub(super) fn try_generate_binary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if vector_element(codegen, lhs).is_none() && vector_element(codegen, rhs).is_none() {
        return Ok(false);
    }
    let Some(op_label) = label(op) else {
        return Ok(false);
    };
    let Some((result_element, result_kind)) = validate_binary(codegen, op, lhs, rhs, expr)? else {
        return Err(vector_lift_error(op_label));
    };
    let left_vector = vector_element(codegen, lhs).is_some();
    let right_vector = vector_element(codegen, rhs).is_some();
    // These pair operators are the register method twins in MIR lowering.
    // Their fresh carrier stores under the receiver's element policy, even
    // when scalar range analysis gave the HIR expression a wider element.
    // Scalar lifts instead retain the analyzed result element (e.g. u8 + 100).
    let result_element = if left_vector
        && right_vector
        && matches!(
            op,
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Hadamard | HirBinOp::HadamardDiv
        ) {
        vector_element(codegen, lhs).unwrap_or(result_element)
    } else {
        result_element
    };
    if !left_vector && !right_vector {
        return Ok(false);
    }
    let pair_allowed = matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::TrueDiv
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::And
            | HirBinOp::Or
    );
    if left_vector && right_vector && !pair_allowed {
        return Err(vector_lift_error(op_label));
    }
    let result_is_boolean = result_kind == LaneKind::Bool;
    let operand_kind = lhs
        .ty
        .and_then(|ty| vector_element(codegen, lhs).or(Some(ty)))
        .and_then(|ty| kind(codegen, ty));
    if matches!(op, HirBinOp::And | HirBinOp::Or) && operand_kind != Some(LaneKind::Bool) {
        return Err(vector_lift_error(op_label));
    }
    if !matches!(op, HirBinOp::And | HirBinOp::Or)
        && result_is_boolean
            != matches!(
                op,
                HirBinOp::Lt
                    | HirBinOp::Gt
                    | HirBinOp::LtEq
                    | HirBinOp::GtEq
                    | HirBinOp::ApproxEq
                    | HirBinOp::ApproxNotEq
            )
    {
        return Err(vector_lift_error(op_label));
    }

    let lane_types = (
        vector_element(codegen, lhs).or(lhs.ty),
        vector_element(codegen, rhs).or(rhs.ty),
    );
    let left_lane = if left_vector { "__l" } else { "__a" };
    let right_lane = if right_vector {
        if left_vector { "__b[__i]" } else { "__r" }
    } else {
        "__b"
    };
    writer.write("((__a: any, __b: any): any[] => ");
    writer.write(if left_vector {
        "__a.map((__l: any, __i: number) => "
    } else {
        "__b.map((__r: any, __i: number) => "
    });
    write_binary_lane(
        codegen,
        op,
        lane_types,
        (left_lane, right_lane),
        result_element,
        writer,
    )?;
    writer.write(") )(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

/// Arithmetic method twins build a fresh vector under the receiver's element
/// policy, just as the MIR vector-method route does. Products and reductions
/// retain their dedicated emitters.
pub(super) fn try_generate_method(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if vector_element(codegen, receiver).is_none() {
        return Ok(false);
    }
    // `.eq` / `.neq` are lane masks. Whole-value `≡` stays on the operator
    // path (`label` omits `Eq`), so this reuses the exact `===` lane of `≅`
    // without turning `v ≡ w` into a mask.
    if matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        Some(radix_intrinsics::IntrinsicId::Eq | radix_intrinsics::IntrinsicId::Neq)
    ) {
        let [arg] = args else {
            return Err(vector_lift_error(".eq"));
        };
        let op = if radix_intrinsics::IntrinsicId::from_canonical_key(name)
            == Some(radix_intrinsics::IntrinsicId::Eq)
        {
            HirBinOp::ApproxEq
        } else {
            HirBinOp::ApproxNotEq
        };
        return try_generate_binary(codegen, expr, op, receiver, &arg.expr, writer);
    }
    if radix_intrinsics::IntrinsicId::from_canonical_key(name)
        == Some(radix_intrinsics::IntrinsicId::Dot4)
    {
        let [arg] = args else {
            return Err(vector_lift_error("dot4"));
        };
        let sign = |expr: &HirExpression| {
            let ty = expr.ty?;
            let Type::Vector(element, width) =
                normalize_receiver_type(codegen.types.get(ty), codegen)
            else {
                return None;
            };
            if radix_types::evaluate_index_dimension(*width, codegen.types)
                .ok()
                .flatten()
                != Some(4)
            {
                return None;
            }
            match normalize_receiver_type(codegen.types.get(*element), codegen) {
                Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => Some(true),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => Some(false),
                _ => None,
            }
        };
        let (Some(left_signed), Some(right_signed)) = (sign(receiver), sign(&arg.expr)) else {
            return Err(vector_lift_error("dot4"));
        };
        let lane = |name: &str, signed| {
            if signed {
                format!("(({name}[__i] << 24) >> 24)")
            } else {
                format!("({name}[__i] & 255)")
            }
        };
        writer.write("((__a: number[], __b: number[]) => { let __sum = 0; for (let __i = 0; __i < 4; __i++) __sum += ");
        writer.write(&lane("__a", left_signed));
        writer.write(" * ");
        writer.write(&lane("__b", right_signed));
        writer.write("; return __sum; })(");
        generate_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
        writer.write(")");
        return Ok(true);
    }
    let op = match radix_intrinsics::IntrinsicId::from_canonical_key(name) {
        Some(radix_intrinsics::IntrinsicId::Added) => HirBinOp::Add,
        Some(radix_intrinsics::IntrinsicId::Subtracted) => HirBinOp::Sub,
        Some(radix_intrinsics::IntrinsicId::Multiplied) => HirBinOp::Hadamard,
        Some(radix_intrinsics::IntrinsicId::Divided) => HirBinOp::HadamardDiv,
        _ => return Ok(false),
    };
    let [arg] = args else {
        return Err(vector_lift_error(label(op).unwrap_or("operator")));
    };
    try_generate_binary(codegen, receiver, op, receiver, &arg.expr, writer)
}

/// Lift unary negation and boolean complement through a vector carrier.
pub(super) fn try_generate_unary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(element) = vector_element(codegen, operand) else {
        return Ok(false);
    };
    let result_element =
        vector_result_element(codegen, expr).ok_or_else(|| vector_lift_error("unary operator"))?;
    let lane_kind = kind(codegen, element).ok_or_else(|| vector_lift_error("unary operator"))?;
    let result_kind =
        kind(codegen, result_element).ok_or_else(|| vector_lift_error("unary operator"))?;
    match (op, lane_kind) {
        (HirUnOp::Neg, LaneKind::Integer | LaneKind::Float) | (HirUnOp::Not, LaneKind::Bool) => {}
        _ => {
            return Err(vector_lift_error(if op == HirUnOp::Neg {
                "-"
            } else {
                "not"
            }));
        }
    }
    writer.write("((__v: any[]): any[] => __v.map((__lane: any) => ");
    write_stored_lane(
        codegen,
        result_element,
        result_kind,
        |writer| {
            if lane_kind == LaneKind::Integer {
                writer.write("(-BigInt(__lane))");
            } else if op == HirUnOp::Not {
                writer.write("!__lane");
            } else {
                writer.write("(-__lane)");
            }
            Ok(())
        },
        writer,
    )?;
    writer.write("))(");
    generate_expr(codegen, operand, writer)?;
    writer.write(")");
    Ok(true)
}

fn select_arm(block: &HirBlock) -> Option<&HirExpression> {
    (block.statements.is_empty() && block.breakable.is_none())
        .then_some(block.expr.as_deref())
        .flatten()
}

/// Lift a boolean-vector mask select. Scalar branches broadcast and each
/// result passes through its own element store policy.
pub(super) fn try_generate_select(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(mask_element) = vector_element(codegen, cond) else {
        return Ok(false);
    };
    if kind(codegen, mask_element) != Some(LaneKind::Bool) {
        return Err(vector_lift_error("✓ ✗"));
    }
    let (Some(then_value), Some(else_value), Some(result_element)) = (
        select_arm(then_block),
        else_block.and_then(select_arm),
        vector_result_element(codegen, expr),
    ) else {
        return Err(vector_lift_error("✓ ✗"));
    };
    let result_kind = kind(codegen, result_element).ok_or_else(|| vector_lift_error("✓ ✗"))?;
    writer.write("((__m: boolean[], __a: any, __b: any): any[] => __m.map((__test: boolean, __i: number) => ");
    write_stored_lane(
        codegen,
        result_element,
        result_kind,
        |writer| {
            writer.write("__test ? ");
            if vector_element(codegen, then_value).is_some() {
                writer.write("__a[__i]");
            } else {
                writer.write("__a");
            }
            writer.write(" : ");
            if vector_element(codegen, else_value).is_some() {
                writer.write("__b[__i]");
            } else {
                writer.write("__b");
            }
            Ok(())
        },
        writer,
    )?;
    writer.write("))(");
    generate_condition_expr(codegen, cond, writer)?;
    writer.write(", ");
    generate_expr(codegen, then_value, writer)?;
    writer.write(", ");
    generate_expr(codegen, else_value, writer)?;
    writer.write(")");
    Ok(true)
}

/// Lift `⊔` and `⊓` method forms where either operand is a vector.
pub(super) fn try_generate_extremum(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    name: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_max = match radix_intrinsics::IntrinsicId::from_canonical_key(name) {
        Some(radix_intrinsics::IntrinsicId::Maximum) => true,
        Some(radix_intrinsics::IntrinsicId::Minimum) => false,
        _ => return Ok(false),
    };
    let receiver_vector = vector_element(codegen, receiver).is_some();
    let argument_vector = args
        .iter()
        .any(|arg| vector_element(codegen, &arg.expr).is_some());
    if !receiver_vector && !argument_vector {
        return Ok(false);
    }
    let [arg] = args else {
        return Err(vector_lift_error("⊔ ⊓"));
    };
    let result_element =
        vector_result_element(codegen, expr).ok_or_else(|| vector_lift_error("⊔ ⊓"))?;
    let lane_kind = receiver
        .ty
        .and_then(|ty| vector_element(codegen, receiver).or(Some(ty)))
        .and_then(|ty| kind(codegen, ty))
        .ok_or_else(|| vector_lift_error("⊔ ⊓"))?;
    let peer_kind = arg
        .expr
        .ty
        .and_then(|ty| vector_element(codegen, &arg.expr).or(Some(ty)))
        .and_then(|ty| kind(codegen, ty))
        .ok_or_else(|| vector_lift_error("⊔ ⊓"))?;
    if lane_kind != peer_kind || lane_kind == LaneKind::Bool {
        return Err(vector_lift_error("⊔ ⊓"));
    }
    let result_kind = kind(codegen, result_element).ok_or_else(|| vector_lift_error("⊔ ⊓"))?;
    writer.write("((__a: any, __b: any): any[] => ");
    writer.write(if receiver_vector {
        "__a.map((__l: any, __i: number) => "
    } else {
        "__b.map((__r: any, __i: number) => "
    });
    write_stored_lane(
        codegen,
        result_element,
        result_kind,
        |writer| {
            if lane_kind == LaneKind::Integer {
                writer.write("BigInt(");
                if receiver_vector {
                    writer.write("__l");
                } else {
                    writer.write("__a");
                }
                writer.write(") ");
                writer.write(if is_max { ">" } else { "<" });
                writer.write(" BigInt(");
                if argument_vector {
                    writer.write("__b[__i]");
                } else {
                    writer.write("__b");
                }
                writer.write(") ? BigInt(");
                if receiver_vector {
                    writer.write("__l");
                } else {
                    writer.write("__a");
                }
                writer.write(") : BigInt(");
                if argument_vector {
                    writer.write("__b[__i]");
                } else {
                    writer.write("__b");
                }
                writer.write(")");
            } else {
                writer.write("Math.");
                writer.write(if is_max { "max(" } else { "min(" });
                if receiver_vector {
                    writer.write("__l");
                } else {
                    writer.write("__a");
                }
                writer.write(", ");
                if argument_vector {
                    writer.write("__b[__i]");
                } else {
                    writer.write("__b");
                }
                writer.write(")");
            }
            Ok(())
        },
        writer,
    )?;
    writer.write("))(");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &arg.expr, writer)?;
    writer.write(")");
    Ok(true)
}

#[cfg(test)]
#[path = "../register_lift_saturating_test.rs"]
mod saturating_tests;

#[cfg(test)]
#[path = "register_lift_refusal_test.rs"]
mod refusal_label_tests;
