//! Python lowering for register vectors and matrices.
//!
//! The target represents a vector as a flat list and a matrix as a list of
//! rows. This module keeps the register glyph/method operations explicit and
//! supplies the shape checks needed when a list is converted to a register.

use crate::PythonCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr, walk_field, walk_function, walk_item, walk_local};
use radix_hir::{
    HirBinOp, HirExpression, HirExpressionKind, HirField, HirFunction, HirItem, HirItemKind,
    HirLocal, HirModule,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{IndexExpr, Primitive, Type, TypeId};

#[derive(Clone, Copy)]
enum RegisterFamily {
    Vector(TypeId),
    Matrix(TypeId),
}

fn family(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> Option<RegisterFamily> {
    let ty = expr.ty?;
    match crate::arith::peel_type(codegen, ty) {
        Type::Vector(element, _) => Some(RegisterFamily::Vector(*element)),
        Type::Matrix(element, _) => Some(RegisterFamily::Matrix(*element)),
        _ => None,
    }
}

fn narrow(codegen: &PythonCodegen<'_>, family: RegisterFamily) -> bool {
    crate::arith::is_f32(codegen, element(family))
}

fn element(kind: RegisterFamily) -> TypeId {
    match kind {
        RegisterFamily::Vector(element) | RegisterFamily::Matrix(element) => element,
    }
}

fn is_integer_element(codegen: &PythonCodegen<'_>, element: TypeId) -> bool {
    crate::types::is_numerus(codegen, element)
}

fn store_policy(codegen: &PythonCodegen<'_>, element: TypeId) -> Option<String> {
    crate::store::collection_store_policy(codegen, element)
}

/// Emit one lane-wise binary over a register. The helper recurses through the
/// list/row carrier, applies `op` at each scalar lane, rounds an `f32` result,
/// and then applies the element's collection store policy once per lane.
fn write_lane_binary(
    codegen: &PythonCodegen<'_>,
    op: &str,
    element: TypeId,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("_faber_register_binary(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(&format!(", \"{op}\", "));
    if let Some(policy) = store_policy(codegen, element) {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(if crate::arith::is_f32(codegen, element) {
        ", True)"
    } else {
        ", False)"
    });
    Ok(())
}

/// Lower register-class glyph and lane operations, returning `false` for other forms.
pub(crate) fn write_binary(
    codegen: &PythonCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let left = family(codegen, lhs);
    let right = family(codegen, rhs);
    if left.is_none() && right.is_none() {
        return Ok(false);
    }
    if matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) {
        let negated = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
        writer.write(if negated {
            "(not _faber_register_equal("
        } else {
            "_faber_register_equal("
        });
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(if negated { "))" } else { ")" });
        return Ok(true);
    }

    let left_element = left.map(element);
    let right_element = right.map(element);
    let declared_element = result_ty.and_then(|ty| match crate::arith::peel_type(codegen, ty) {
        Type::Vector(element, _) | Type::Matrix(element, _) => Some(*element),
        _ => None,
    });
    let operand_element = left_element.or(right_element);
    // Arithmetic keeps the register's element (so `u8 + u8` still stores into
    // `u8` lanes); true division and the comparison/logical rows take the
    // checker's declared result element.
    let result_element = match op {
        HirBinOp::TrueDiv
        | HirBinOp::Lt
        | HirBinOp::Gt
        | HirBinOp::LtEq
        | HirBinOp::GtEq
        | HirBinOp::ApproxEq
        | HirBinOp::ApproxNotEq
        | HirBinOp::And
        | HirBinOp::Or => declared_element.or(operand_element),
        _ => operand_element.or(declared_element),
    };

    let helper = match (op, left, right) {
        (HirBinOp::Dot, Some(RegisterFamily::Vector(_)), Some(RegisterFamily::Vector(_))) => {
            Some("_faber_register_dot")
        }
        (HirBinOp::Dot, Some(RegisterFamily::Matrix(_)), Some(RegisterFamily::Matrix(_))) => {
            Some("_faber_register_matmul")
        }
        (HirBinOp::Dot, Some(RegisterFamily::Matrix(_)), Some(RegisterFamily::Vector(_))) => {
            Some("_faber_register_matvec")
        }
        (HirBinOp::Dot, Some(RegisterFamily::Vector(_)), Some(RegisterFamily::Matrix(_))) => {
            Some("_faber_register_vecmat")
        }
        (HirBinOp::Cross, Some(RegisterFamily::Vector(_)), Some(RegisterFamily::Vector(_))) => {
            Some("_faber_register_cross")
        }
        (
            HirBinOp::TensorProduct,
            Some(RegisterFamily::Vector(_)),
            Some(RegisterFamily::Vector(_)),
        ) => Some("_faber_register_outer"),
        _ => None,
    };
    if let Some(helper) = helper {
        writer.write(helper);
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        let use_f32 = result_element.is_some_and(|element| crate::arith::is_f32(codegen, element));
        writer.write(if use_f32 { ", True, " } else { ", False, " });
        if let Some(policy) = result_element.and_then(|element| store_policy(codegen, element)) {
            writer.write(&policy);
        } else {
            writer.write("None");
        }
        writer.write(")");
        return Ok(true);
    }

    let integer_lane = match (left_element, right_element) {
        (Some(left), Some(right)) => {
            is_integer_element(codegen, left) && is_integer_element(codegen, right)
        }
        (Some(element), None) | (None, Some(element)) => is_integer_element(codegen, element),
        (None, None) => false,
    };
    let token = match op {
        HirBinOp::Add => "add",
        HirBinOp::Sub => "sub",
        HirBinOp::Mul | HirBinOp::Hadamard => "mul",
        HirBinOp::Div | HirBinOp::HadamardDiv => {
            if integer_lane {
                "div"
            } else {
                "fdiv"
            }
        }
        HirBinOp::TrueDiv => {
            if integer_lane {
                "tdiv"
            } else {
                "fdiv"
            }
        }
        HirBinOp::Mod => {
            if integer_lane {
                "mod"
            } else {
                "fmod"
            }
        }
        HirBinOp::Lt => "lt",
        HirBinOp::Gt => "gt",
        HirBinOp::LtEq => "le",
        HirBinOp::GtEq => "ge",
        HirBinOp::ApproxEq => "eq",
        HirBinOp::ApproxNotEq => "ne",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        _ => return Ok(false),
    };
    let Some(result_element) = result_element else {
        return Err(crate::lift::not_yet("register lane"));
    };
    write_lane_binary(codegen, token, result_element, lhs, rhs, writer)?;
    Ok(true)
}

/// Lower unary negation and boolean negation over a register lane by lane.
pub(crate) fn write_unary(
    codegen: &PythonCodegen<'_>,
    op: radix_hir::HirUnOp,
    inner: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(kind) = family(codegen, inner) else {
        return Ok(false);
    };
    let token = match op {
        radix_hir::HirUnOp::Neg => "neg",
        radix_hir::HirUnOp::Not => "not",
        radix_hir::HirUnOp::BitNot => return Err(crate::lift::not_yet("∼")),
    };
    let element = element(kind);
    writer.write("_faber_register_map(");
    generate_expr(codegen, inner, writer)?;
    writer.write(&format!(", \"{token}\", "));
    if let Some(policy) = store_policy(codegen, element) {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(
        if op == radix_hir::HirUnOp::Neg && crate::arith::is_f32(codegen, element) {
            ", True)"
        } else {
            ", False)"
        },
    );
    Ok(true)
}

/// Lower the `mask ✓ then ✗ else` register select lane by lane.
pub(crate) fn write_select(
    codegen: &PythonCodegen<'_>,
    cond: &HirExpression,
    then_expr: Option<&HirExpression>,
    else_expr: Option<&HirExpression>,
    result_element: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if family(codegen, cond).is_none() {
        return Ok(false);
    }
    writer.write("_faber_register_select(");
    generate_expr(codegen, cond, writer)?;
    writer.write(", ");
    if let Some(then_expr) = then_expr {
        generate_expr(codegen, then_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(", ");
    if let Some(else_expr) = else_expr {
        generate_expr(codegen, else_expr, writer)?;
    } else {
        writer.write("None");
    }
    writer.write(", ");
    if let Some(policy) = result_element.and_then(|element| store_policy(codegen, element)) {
        writer.write(&policy);
    } else {
        writer.write("None");
    }
    writer.write(")");
    Ok(true)
}

/// Lower matrix and vector intrinsic methods before Python's builtin fallback.
pub(crate) fn write_method(
    codegen: &PythonCodegen<'_>,
    recv: &HirExpression,
    name: &str,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(kind) = family(codegen, recv) else {
        return Ok(false);
    };
    if let [arg] = args
        && let Some(token) = match crate::intrinsic::intrinsic_id(name) {
            Some(IntrinsicId::Maximum) => Some("max"),
            Some(IntrinsicId::Minimum) => Some("min"),
            _ => None,
        }
    {
        write_lane_binary(codegen, token, element(kind), recv, &arg.expr, writer)?;
        return Ok(true);
    }
    let (helper, arity) = match (kind, crate::intrinsic::intrinsic_id(name), args.len()) {
        (RegisterFamily::Vector(_), Some(IntrinsicId::Norm), 0) => ("_faber_register_norm", 0),
        (RegisterFamily::Vector(_), Some(IntrinsicId::Normalize), 0) => {
            ("_faber_register_normalize", 0)
        }
        (RegisterFamily::Matrix(_), Some(IntrinsicId::Matmul), 1) => ("_faber_register_matmul", 1),
        (RegisterFamily::Matrix(_), Some(IntrinsicId::Transpose), 0) => {
            ("_faber_register_transpose", 0)
        }
        (RegisterFamily::Matrix(_), Some(IntrinsicId::Apply), 1) => ("_faber_register_matvec", 1),
        (RegisterFamily::Matrix(_), Some(IntrinsicId::Added), 1) => ("_faber_register_add", 1),
        (RegisterFamily::Matrix(_), Some(IntrinsicId::Invert), 0) => ("_faber_register_inverse", 0),
        _ => return Ok(false),
    };
    debug_assert_eq!(args.len(), arity);
    writer.write(helper);
    writer.write("(");
    generate_expr(codegen, recv, writer)?;
    if let Some(arg) = args.first() {
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
    }
    let use_f32 = narrow(codegen, kind);
    if helper == "_faber_register_norm" {
        // A norm is a scalar, so no lane store policy applies.
        writer.write(if use_f32 { ", True)" } else { ", False)" });
    } else if matches!(
        helper,
        "_faber_register_matmul"
            | "_faber_register_matvec"
            | "_faber_register_add"
            | "_faber_register_normalize"
    ) {
        writer.write(if use_f32 { ", True, " } else { ", False, " });
        if let Some(policy) = store_policy(codegen, element(kind)) {
            writer.write(&policy);
        } else {
            writer.write("None");
        }
        writer.write(")");
    } else {
        writer.write(")");
    }
    Ok(true)
}

/// Whether any register carrier is named by this HIR unit.
pub(crate) fn module_uses(codegen: &PythonCodegen<'_>, hir: &HirModule) -> bool {
    struct Finder<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }

    impl Finder<'_, '_> {
        fn note(&mut self, ty: Option<TypeId>) {
            if let Some(ty) = ty {
                self.found |= matches!(
                    crate::arith::peel_type(self.codegen, ty),
                    Type::Vector(..) | Type::Matrix(..)
                );
            }
        }
    }

    impl HirVisitor for Finder<'_, '_> {
        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.note(Some(param.ty));
            self.visit_def(param.def_id, param.name);
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_function(&mut self, function: &HirFunction) {
            self.note(function.ret_ty);
            self.note(function.err_ty);
            walk_function(self, function);
        }

        fn visit_field(&mut self, field: &HirField) {
            self.note(Some(field.ty));
            walk_field(self, field);
        }

        fn visit_local(&mut self, local: &HirLocal) {
            self.note(local.ty);
            walk_local(self, local);
        }

        fn visit_item(&mut self, item: &HirItem) {
            if let HirItemKind::TypeAlias(alias) = &item.kind {
                self.note(Some(alias.ty));
            }
            walk_item(self, item);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            self.note(expr.ty);
            walk_expr(self, expr);
        }
    }

    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

fn byte_order(codegen: &PythonCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<bool> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "le" => Some(false),
            "be" => Some(true),
            _ => None,
        })
}

/// The Python raw-bits packing tag and exact bit width for a numeric register lane.
fn numeric_layout(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<(&'static str, u32)> {
    match crate::arith::peel_type(codegen, ty) {
        Type::Primitive(Primitive::Int) => Some(("i", 64)),
        Type::Primitive(Primitive::Float) => Some(("f", 64)),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            radix_types::NumericWidth::I8 => Some(("i", 8)),
            radix_types::NumericWidth::I16 => Some(("i", 16)),
            radix_types::NumericWidth::I32 => Some(("i", 32)),
            radix_types::NumericWidth::I64 => Some(("i", 64)),
            radix_types::NumericWidth::U8 => Some(("u", 8)),
            radix_types::NumericWidth::U16 => Some(("u", 16)),
            radix_types::NumericWidth::U32 => Some(("u", 32)),
            radix_types::NumericWidth::U64 => Some(("u", 64)),
            _ => None,
        },
        Type::SizedNumeric(Primitive::Float, width) => match width {
            radix_types::NumericWidth::F32 => Some(("f", 32)),
            radix_types::NumericWidth::F64 => Some(("f", 64)),
            _ => None,
        },
        _ => None,
    }
}

fn is_byte_list(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    match crate::arith::peel_type(codegen, ty) {
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            matches!(
                crate::arith::peel_type(codegen, *element),
                Type::Bits(radix_types::BitsWidth::B8)
            )
        }
        _ => false,
    }
}

fn write_bytes_to_vector(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    element: TypeId,
    width: u64,
    big_endian: bool,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((kind, bits)) = numeric_layout(codegen, element) else {
        return Ok(false);
    };
    writer.write("_faber_register_from_octeti(");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ", \"{kind}\", {bits}, {width}, {}, ",
        if big_endian { "True" } else { "False" }
    ));
    crate::convert::write_recovery(codegen, recovery, writer)?;
    writer.write(")");
    Ok(true)
}

fn write_vector_to_bytes(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    element: TypeId,
    width: u64,
    big_endian: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((kind, bits)) = numeric_layout(codegen, element) else {
        return Ok(false);
    };
    let Type::BoundedBytes { capacity } = crate::arith::peel_type(codegen, target) else {
        return Ok(false);
    };
    let IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
        return Ok(false);
    };
    if u128::from(width) * u128::from(bits / 8) != u128::from(*capacity) {
        return Ok(false);
    }
    writer.write("_faber_register_to_octeti(");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ", \"{kind}\", {bits}, {}, {capacity})",
        if big_endian { "True" } else { "False" }
    ));
    Ok(true)
}

/// Write the register operation/conversion runtime when the carrier is used.
pub(crate) fn write_helpers(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }
    let trap = crate::trap::program_logic_class();
    let lines = vec![
        "def _faber_register_f32(value):".to_owned(),
        "    return __import__(\"ctypes\").c_float(value).value".to_owned(),
        "".to_owned(),
        "def _faber_register_round(value, narrow):".to_owned(),
        "    return _faber_register_f32(value) if narrow else value".to_owned(),
        "".to_owned(),
        "def _faber_register_cell(value, narrow, policy):".to_owned(),
        "    value = _faber_register_round(value, narrow)".to_owned(),
        "    return policy(value) if policy is not None else value".to_owned(),
        "".to_owned(),
        "def _faber_register_div(left, right):".to_owned(),
        "    if right == 0:".to_owned(),
        format!("        raise FaberTrap(\"integer division failed\", {trap})"),
        "    return left // right".to_owned(),
        "".to_owned(),
        "def _faber_register_tdiv(left, right, narrow):".to_owned(),
        "    if right == 0:".to_owned(),
        format!("        raise FaberTrap(\"integer division failed\", {trap})"),
        "    return _faber_register_round(float(left) / float(right), narrow)".to_owned(),
        "".to_owned(),
        "def _faber_register_fdiv(left, right):".to_owned(),
        "    try:".to_owned(),
        "        return left / right".to_owned(),
        "    except ZeroDivisionError:".to_owned(),
        "        if left != left or left == 0:".to_owned(),
        "            return float(\"nan\")".to_owned(),
        "        import math".to_owned(),
        "        negative = (left < 0) != (math.copysign(1.0, right) < 0)".to_owned(),
        "        return float(\"-inf\") if negative else float(\"inf\")".to_owned(),
        "".to_owned(),
        "def _faber_register_mod(left, right):".to_owned(),
        "    if right == 0:".to_owned(),
        format!("        raise FaberTrap(\"integer division failed\", {trap})"),
        "    return left % right".to_owned(),
        "".to_owned(),
        "def _faber_register_fmod(left, right):".to_owned(),
        "    if right == 0:".to_owned(),
        "        return float(\"nan\")".to_owned(),
        "    return left % right".to_owned(),
        "".to_owned(),
        "def _faber_register_binary(left, right, op, policy, narrow):".to_owned(),
        "    if isinstance(left, list):".to_owned(),
        "        if isinstance(right, list):".to_owned(),
        "            return [_faber_register_binary(a, b, op, policy, narrow) for a, b in zip(left, right)]".to_owned(),
        "        return [_faber_register_binary(a, right, op, policy, narrow) for a in left]".to_owned(),
        "    if isinstance(right, list):".to_owned(),
        "        return [_faber_register_binary(left, b, op, policy, narrow) for b in right]".to_owned(),
        "    if op == \"add\":".to_owned(),
        "        value = left + right".to_owned(),
        "    elif op == \"sub\":".to_owned(),
        "        value = left - right".to_owned(),
        "    elif op == \"mul\":".to_owned(),
        "        value = left * right".to_owned(),
        "    elif op == \"div\":".to_owned(),
        "        value = _faber_register_div(left, right)".to_owned(),
        "    elif op == \"tdiv\":".to_owned(),
        "        value = _faber_register_tdiv(left, right, narrow)".to_owned(),
        "    elif op == \"fdiv\":".to_owned(),
        "        value = _faber_register_fdiv(left, right)".to_owned(),
        "    elif op == \"mod\":".to_owned(),
        "        value = _faber_register_mod(left, right)".to_owned(),
        "    elif op == \"fmod\":".to_owned(),
        "        value = _faber_register_fmod(left, right)".to_owned(),
        "    elif op == \"lt\":".to_owned(),
        "        value = left < right".to_owned(),
        "    elif op == \"gt\":".to_owned(),
        "        value = left > right".to_owned(),
        "    elif op == \"le\":".to_owned(),
        "        value = left <= right".to_owned(),
        "    elif op == \"ge\":".to_owned(),
        "        value = left >= right".to_owned(),
        "    elif op == \"eq\":".to_owned(),
        "        value = left == right".to_owned(),
        "    elif op == \"ne\":".to_owned(),
        "        value = left != right".to_owned(),
        "    elif op == \"and\":".to_owned(),
        "        value = bool(left) and bool(right)".to_owned(),
        "    elif op == \"or\":".to_owned(),
        "        value = bool(left) or bool(right)".to_owned(),
        "    elif op == \"max\":".to_owned(),
        "        value = left if left >= right else right".to_owned(),
        "    elif op == \"min\":".to_owned(),
        "        value = left if left <= right else right".to_owned(),
        "    else:".to_owned(),
        "        raise FaberError(\"unknown register lane operator\")".to_owned(),
        "    return _faber_register_cell(value, narrow, policy)".to_owned(),
        "".to_owned(),
        "def _faber_register_map(value, op, policy, narrow):".to_owned(),
        "    if isinstance(value, list):".to_owned(),
        "        return [_faber_register_map(item, op, policy, narrow) for item in value]".to_owned(),
        "    if op == \"neg\":".to_owned(),
        "        result = -value".to_owned(),
        "    elif op == \"not\":".to_owned(),
        "        result = not value".to_owned(),
        "    else:".to_owned(),
        "        raise FaberError(\"unknown register lane map\")".to_owned(),
        "    return _faber_register_cell(result, narrow, policy)".to_owned(),
        "".to_owned(),
        "def _faber_register_select(mask, then, other, policy):".to_owned(),
        "    if isinstance(mask, list):".to_owned(),
        "        if isinstance(then, list):".to_owned(),
        "            if isinstance(other, list):".to_owned(),
        "                return [_faber_register_select(m, t, o, policy) for m, t, o in zip(mask, then, other)]".to_owned(),
        "            return [_faber_register_select(m, t, other, policy) for m, t in zip(mask, then)]".to_owned(),
        "        if isinstance(other, list):".to_owned(),
        "            return [_faber_register_select(m, then, o, policy) for m, o in zip(mask, other)]".to_owned(),
        "        return [_faber_register_select(m, then, other, policy) for m in mask]".to_owned(),
        "    value = then if mask else other".to_owned(),
        "    return policy(value) if policy is not None else value".to_owned(),
        "".to_owned(),
        "def _faber_register_equal(left, right):".to_owned(),
        "    if isinstance(left, list) and isinstance(right, list):".to_owned(),
        "        return len(left) == len(right) and all(_faber_register_equal(a, b) for a, b in zip(left, right))".to_owned(),
        "    return left == right".to_owned(),
        "".to_owned(),
        "def _faber_register_dot(left, right, narrow=False, policy=None):".to_owned(),
        "    total = 0".to_owned(),
        "    for a, b in zip(left, right):".to_owned(),
        "        total = _faber_register_round(total + _faber_register_round(a * b, narrow), narrow)".to_owned(),
        "    return _faber_register_cell(total, narrow, policy)".to_owned(),
        "".to_owned(),
        "def _faber_register_cross(left, right, narrow=False, policy=None):".to_owned(),
        "    return [".to_owned(),
        "        _faber_register_cell(_faber_register_round(left[1] * right[2], narrow) - _faber_register_round(left[2] * right[1], narrow), narrow, policy),".to_owned(),
        "        _faber_register_cell(_faber_register_round(left[2] * right[0], narrow) - _faber_register_round(left[0] * right[2], narrow), narrow, policy),".to_owned(),
        "        _faber_register_cell(_faber_register_round(left[0] * right[1], narrow) - _faber_register_round(left[1] * right[0], narrow), narrow, policy),".to_owned(),
        "    ]".to_owned(),
        "".to_owned(),
        "def _faber_register_outer(left, right, narrow=False, policy=None):".to_owned(),
        "    return [[_faber_register_cell(a * b, narrow, policy) for b in right] for a in left]".to_owned(),
        "".to_owned(),
        "def _faber_register_matmul(left, right, narrow=False, policy=None):".to_owned(),
        "    columns = [[row[column] for row in right] for column in range(len(right[0]))]".to_owned(),
        "    return [[_faber_register_dot(row, column, narrow, policy) for column in columns] for row in left]".to_owned(),
        "".to_owned(),
        "def _faber_register_matvec(matrix, vector, narrow=False, policy=None):".to_owned(),
        "    return [_faber_register_dot(row, vector, narrow, policy) for row in matrix]".to_owned(),
        "".to_owned(),
        "def _faber_register_vecmat(vector, matrix, narrow=False, policy=None):".to_owned(),
        "    columns = [[row[column] for row in matrix] for column in range(len(matrix[0]))]".to_owned(),
        "    return [_faber_register_dot(vector, column, narrow, policy) for column in columns]".to_owned(),
        "".to_owned(),
        "def _faber_register_hadamard(left, right, narrow=False, policy=None):".to_owned(),
        "    return [[_faber_register_cell(a * b, narrow, policy) for a, b in zip(lrow, rrow)] for lrow, rrow in zip(left, right)]".to_owned(),
        "".to_owned(),
        "def _faber_register_add(left, right, narrow=False, policy=None):".to_owned(),
        "    return [[_faber_register_cell(a + b, narrow, policy) for a, b in zip(lrow, rrow)] for lrow, rrow in zip(left, right)]".to_owned(),
        "".to_owned(),
        "def _faber_register_transpose(matrix):".to_owned(),
        "    return [list(column) for column in zip(*matrix)]".to_owned(),
        "".to_owned(),
        "def _faber_register_norm(vector, narrow=False):".to_owned(),
        "    return __import__(\"math\").sqrt(_faber_register_dot(vector, vector, narrow))".to_owned(),
        "".to_owned(),
        "def _faber_register_normalize(vector, narrow=False, policy=None):".to_owned(),
        "    length = _faber_register_norm(vector, narrow)".to_owned(),
        "    if length == 0.0:".to_owned(),
        "        return [_faber_register_cell(0.0, narrow, policy) for _ in vector]".to_owned(),
        "    return [_faber_register_cell(value / length, narrow, policy) for value in vector]".to_owned(),
        "".to_owned(),
        "def _faber_register_inverse(matrix):".to_owned(),
        "    size = len(matrix)".to_owned(),
        "    if any(len(row) != size for row in matrix):".to_owned(),
        "        return None".to_owned(),
        "    if size == 2:".to_owned(),
        "        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]".to_owned(),
        "        if determinant == 0.0:".to_owned(),
        "            return None".to_owned(),
        "        return [[matrix[1][1] / determinant, -matrix[0][1] / determinant], [-matrix[1][0] / determinant, matrix[0][0] / determinant]]".to_owned(),
        "    work = [list(row) + [1.0 if row_index == column else 0.0 for column in range(size)] for row_index, row in enumerate(matrix)]".to_owned(),
        "    for column in range(size):".to_owned(),
        "        pivot = max(range(column, size), key=lambda row: abs(work[row][column]))".to_owned(),
        "        if work[pivot][column] == 0.0:".to_owned(),
        "            return None".to_owned(),
        "        work[column], work[pivot] = work[pivot], work[column]".to_owned(),
        "        scale = work[column][column]".to_owned(),
        "        work[column] = [value / scale for value in work[column]]".to_owned(),
        "        for row_index in range(size):".to_owned(),
        "            if row_index == column:".to_owned(),
        "                continue".to_owned(),
        "            factor = work[row_index][column]".to_owned(),
        "            work[row_index] = [value - factor * pivot_value for value, pivot_value in zip(work[row_index], work[column])]".to_owned(),
        "    return [row[size:] for row in work]".to_owned(),
        "".to_owned(),
        "def _faber_register_from_octeti(value, kind, bits, width, big, recover):".to_owned(),
        "    size = bits // 8".to_owned(),
        "    try:".to_owned(),
        "        data = bytes(value)".to_owned(),
        "    except (TypeError, ValueError):".to_owned(),
        "        data = b\"\"".to_owned(),
        "    if len(data) % size != 0:".to_owned(),
        "        if recover is not None:".to_owned(),
        "            return recover()".to_owned(),
        format!("        raise FaberError({:?})", radix_runtime_contract::trap::text::BITS_LIST_LENGTH_MISMATCH),
        "    if len(data) != width * size:".to_owned(),
        "        if recover is not None:".to_owned(),
        "            return recover()".to_owned(),
        format!("        raise FaberError({:?})", radix_runtime_contract::trap::text::BYTES_VECTOR_LENGTH_MISMATCH),
        "    return [_faber_unpack(data[i:i + size], kind, bits, big) for i in range(0, len(data), size)]".to_owned(),
        "".to_owned(),
        "def _faber_register_to_octeti(value, kind, bits, big, capacity):".to_owned(),
        "    data = b\"\".join(_faber_pack(lane, kind, bits, big) for lane in value)".to_owned(),
        "    if len(data) != capacity:".to_owned(),
        format!("        raise FaberError({:?})", radix_runtime_contract::trap::text::VECTOR_BYTES_LENGTH_MISMATCH),
        "    return list(data)".to_owned(),
        "".to_owned(),
        "def _faber_register_cast(value, kind, bits, source_float):".to_owned(),
        "    if kind == \"f\":".to_owned(),
        "        result = float(value)".to_owned(),
        "        return _faber_register_f32(result) if bits == 32 else result".to_owned(),
        "    signed = kind == \"i\"".to_owned(),
        "    low = -(1 << (bits - 1)) if signed else 0".to_owned(),
        "    high = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1".to_owned(),
        "    if source_float:".to_owned(),
        "        import math".to_owned(),
        "        if math.isnan(value):".to_owned(),
        "            return 0".to_owned(),
        "        if value <= low:".to_owned(),
        "            return low".to_owned(),
        "        if value >= high:".to_owned(),
        "            return high".to_owned(),
        "        return int(value)".to_owned(),
        "    result = int(value) & ((1 << bits) - 1)".to_owned(),
        "    return result - (1 << bits) if signed and result >= (1 << (bits - 1)) else result".to_owned(),
        "".to_owned(),
        "def _faber_register_vector_cast(value, width, kind, bits, source_float):".to_owned(),
        "    if len(value) != width:".to_owned(),
        "        raise FaberError(f\"vector construct expected {width} lanes, got {len(value)}\")".to_owned(),
        "    return [_faber_register_cast(lane, kind, bits, source_float) for lane in value]".to_owned(),
        "".to_owned(),
        "def _faber_register_vector(value, width, recover, policy=None, convert=None):".to_owned(),
        "    try:".to_owned(),
        "        result = list(value)".to_owned(),
        "    except TypeError:".to_owned(),
        "        result = None".to_owned(),
        "    if result is not None and len(result) == width:".to_owned(),
        "        if convert is not None:".to_owned(),
        "            result = [convert(lane) for lane in result]".to_owned(),
        "        return [policy(lane) if policy is not None else lane for lane in result]".to_owned(),
        "    if recover is not None:".to_owned(),
        "        return recover()".to_owned(),
        "    actual = 0 if result is None else len(result)".to_owned(),
        "    raise FaberError(f\"vector construct expected {width} lanes, got {actual}\")".to_owned(),
        "".to_owned(),
        "def _faber_register_matrix(value, rows, columns, recover, policy=None, convert=None):".to_owned(),
        "    try:".to_owned(),
        "        values = list(value)".to_owned(),
        "    except TypeError:".to_owned(),
        "        values = None".to_owned(),
        "    if values is not None:".to_owned(),
        "        nested = bool(values) and all(isinstance(row, (list, tuple)) for row in values)".to_owned(),
        "        if nested:".to_owned(),
        "            if len(values) == rows and all(len(row) == columns for row in values):".to_owned(),
        "                flat = [cell for row in values for cell in row]".to_owned(),
        "            else:".to_owned(),
        "                flat = None".to_owned(),
        "        else:".to_owned(),
        "            flat = values if len(values) == rows * columns else None".to_owned(),
        "    else:".to_owned(),
        "        flat = None".to_owned(),
        "    if flat is None:".to_owned(),
        "        if recover is not None:".to_owned(),
        "            return recover()".to_owned(),
        "        raise FaberError(\"list to matrix conversion failed\")".to_owned(),
        "    if convert is not None:".to_owned(),
        "        flat = [convert(cell) for cell in flat]".to_owned(),
        "    flat = [policy(cell) if policy is not None else cell for cell in flat]".to_owned(),
        "    return [flat[row * columns:(row + 1) * columns] for row in range(rows)]".to_owned(),
        "".to_owned(),
        "def _faber_register_matrix_flat(matrix):".to_owned(),
        "    return [cell for row in matrix for cell in row]".to_owned(),
        "".to_owned(),
        "def _faber_matrix_copy(matrix):".to_owned(),
        "    return [list(row) for row in matrix]".to_owned(),
        "".to_owned(),
        "def _faber_matrix_store(matrix, indices, value):".to_owned(),
        "    if not isinstance(indices, (list, tuple)) or len(indices) != 2:".to_owned(),
        format!("        raise FaberTrap(\"array index out of bounds\", {trap})"),
        "    row, column = indices".to_owned(),
        "    if row < 0 or row >= len(matrix) or column < 0 or column >= len(matrix[row]):".to_owned(),
        format!("        raise FaberTrap(\"array index out of bounds\", {trap})"),
        "    matrix[row][column] = value".to_owned(),
        "".to_owned(),
        "def _faber_matrix_at(matrix, indices):".to_owned(),
        "    if not isinstance(indices, (list, tuple)):".to_owned(),
        "        indices = [indices]".to_owned(),
        "    value = matrix".to_owned(),
        "    for index in indices:".to_owned(),
        "        if index < 0 or index >= len(value):".to_owned(),
        format!("            raise FaberTrap(\"array index out of bounds\", {trap})"),
        "        value = value[index]".to_owned(),
        "    return value".to_owned(),
        "".to_owned(),
    ];
    for line in lines {
        writer.writeln(&line);
    }
}

/// Literal vector width from the target's static type.
pub(crate) fn vector_width(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<u64> {
    let Type::Vector(_, width) = crate::arith::peel_type(codegen, ty) else {
        return None;
    };
    match codegen.types.get_index(*width) {
        IndexExpr::Literal(width) => Some(*width),
        _ => None,
    }
}

/// Literal matrix dimensions from a target's static type.
pub(crate) fn matrix_shape(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<(u64, u64)> {
    let Type::Matrix(_, shape) = crate::arith::peel_type(codegen, ty) else {
        return None;
    };
    let IndexExpr::Tuple(axes) = codegen.types.get_index(*shape) else {
        return None;
    };
    let [rows, columns] = axes.as_slice() else {
        return None;
    };
    match (
        codegen.types.get_index(*rows),
        codegen.types.get_index(*columns),
    ) {
        (IndexExpr::Literal(rows), IndexExpr::Literal(columns)) => Some((*rows, *columns)),
        _ => None,
    }
}

/// The scalar element of an array source, whether it is flat or a row list.
fn array_scalar_element(codegen: &PythonCodegen<'_>, source_ty: TypeId) -> Option<TypeId> {
    match crate::arith::peel_type(codegen, source_ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => {
            match crate::arith::peel_type(codegen, *element) {
                Type::Array(row_element)
                | Type::BoundedArray {
                    element: row_element,
                    ..
                } => Some(*row_element),
                _ => Some(*element),
            }
        }
        _ => None,
    }
}

/// A conversion callback for an array lane whose element type differs from
/// the register element. Integer lanes stay exact and rely on the store
/// policy; float lanes convert and round through the target width.
fn element_convert(
    codegen: &PythonCodegen<'_>,
    source_element: TypeId,
    target_element: TypeId,
) -> Option<String> {
    if codegen.types.equals(source_element, target_element) {
        return None;
    }
    let (kind, bits) = numeric_layout(codegen, target_element)?;
    if kind != "f" {
        return None;
    }
    let source_float = crate::types::is_fractus(codegen, source_element);
    Some(format!(
        "lambda value: _faber_register_cast(value, \"{kind}\", {bits}, {})",
        if source_float { "True" } else { "False" }
    ))
}

/// Emit a supported list/register conversion, returning false for other pairs.
pub(crate) fn write_conversion(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Conversion {
        source,
        target: radix_hir::HirConversionTarget::Type(target),
        params,
        recovery,
        route: None,
        implicit: None,
    } = &expr.kind
    else {
        return Ok(false);
    };
    let target_ty = crate::arith::peel_type(codegen, *target);
    let source_ty = source.ty.map(|ty| crate::arith::peel_type(codegen, ty));
    if let Some(endian) = byte_order(codegen, params) {
        if let (Some(source_ty), Type::Vector(element, _)) = (source.ty, target_ty)
            && is_byte_list(codegen, source_ty)
        {
            let Some(width) = vector_width(codegen, *target) else {
                return Ok(false);
            };
            return write_bytes_to_vector(
                codegen,
                source,
                *element,
                width,
                endian,
                recovery.as_deref(),
                writer,
            );
        }
        if let (Some(Type::Vector(element, _)), Type::BoundedBytes { .. }) = (source_ty, target_ty)
        {
            let Some(source_type) = source.ty else {
                return Ok(false);
            };
            let Some(width) = vector_width(codegen, source_type) else {
                return Ok(false);
            };
            return write_vector_to_bytes(
                codegen, source, *target, *element, width, endian, writer,
            );
        }
        return Ok(false);
    }
    if !params.is_empty() {
        return Ok(false);
    }
    match (source_ty, target_ty) {
        (Some(Type::Array(_) | Type::BoundedArray { .. }), Type::Vector(target_element, _)) => {
            let Some(source_element) = source.ty.and_then(|ty| array_scalar_element(codegen, ty))
            else {
                return Ok(false);
            };
            if !codegen.types.equals(source_element, *target_element)
                && numeric_layout(codegen, source_element).is_none()
            {
                return Ok(false);
            }
            let Some(width) = vector_width(codegen, *target) else {
                return Ok(false);
            };
            writer.write("_faber_register_vector(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {width}, "));
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(", ");
            if let Some(policy) = store_policy(codegen, *target_element) {
                writer.write(&policy);
            } else {
                writer.write("None");
            }
            writer.write(", ");
            if let Some(convert) = element_convert(codegen, source_element, *target_element) {
                writer.write(&convert);
            } else {
                writer.write("None");
            }
            writer.write(")");
            Ok(true)
        }
        (Some(Type::Array(_) | Type::BoundedArray { .. }), Type::Matrix(target_element, _)) => {
            let Some(source_ty) = source.ty else {
                return Ok(false);
            };
            let Some(source_element) = array_scalar_element(codegen, source_ty) else {
                return Ok(false);
            };
            if !codegen.types.equals(source_element, *target_element)
                && numeric_layout(codegen, source_element).is_none()
            {
                return Ok(false);
            }
            let Some((rows, columns)) = matrix_shape(codegen, *target) else {
                return Ok(false);
            };
            writer.write("_faber_register_matrix(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {rows}, {columns}, "));
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(", ");
            if let Some(policy) = store_policy(codegen, *target_element) {
                writer.write(&policy);
            } else {
                writer.write("None");
            }
            writer.write(", ");
            if let Some(convert) = element_convert(codegen, source_element, *target_element) {
                writer.write(&convert);
            } else {
                writer.write("None");
            }
            writer.write(")");
            Ok(true)
        }
        (Some(Type::Matrix(source_element, _)), Type::Array(target_element))
            if codegen.types.equals(*source_element, *target_element) =>
        {
            writer.write("_faber_register_matrix_flat(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(true)
        }
        (Some(Type::Vector(source_element, _)), Type::Vector(target_element, _)) => {
            let Some(width) = vector_width(codegen, *target) else {
                return Ok(false);
            };
            let Some((kind, bits)) = numeric_layout(codegen, *target_element) else {
                return Ok(false);
            };
            let Some((source_kind, _)) = numeric_layout(codegen, *source_element) else {
                return Ok(false);
            };
            writer.write("_faber_register_vector_cast(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ", {width}, \"{kind}\", {bits}, {})",
                if source_kind == "f" { "True" } else { "False" }
            ));
            Ok(true)
        }
        (Some(Type::Vector(source_element, _)), Type::Array(target_element))
            if codegen.types.equals(*source_element, *target_element) =>
        {
            writer.write("list(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(true)
        }
        (Some(Type::Matrix(source_element, _)), Type::Vector(target_element, _))
            if codegen.types.equals(*source_element, *target_element) =>
        {
            let Some(width) = vector_width(codegen, *target) else {
                return Ok(false);
            };
            writer.write("_faber_register_vector(_faber_register_matrix_flat(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!("), {width}, "));
            crate::convert::write_recovery(codegen, recovery.as_deref(), writer)?;
            writer.write(", ");
            if let Some(policy) = store_policy(codegen, *target_element) {
                writer.write(&policy);
            } else {
                writer.write("None");
            }
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}
