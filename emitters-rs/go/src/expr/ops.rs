//! Operator expression lowering for the Go backend.
//!
//! Most Faber operators map directly to Go infix or prefix syntax, but the
//! exceptions are important target contracts: strict equality is only as strict
//! as Go comparability, coalescing has custom lowering, integer division may be
//! promoted for fractional results, and nil checks are only meaningful for
//! pointer-capable option shapes.
//!
//! TARGET CONTRACTS
//! ================
//! - `==`, strict equality, and identity-style equality all emit Go equality.
//! - `??` is not emitted through the operator table in normal expression
//!   lowering; it is routed to the coalesce helper.
//! - Numeric division promotes both integer operands to `float64` only when the
//!   resolved result type is fractional.
//! - Range and between tokens share a table entry for composite lowering paths;
//!   this file does not expand range endpoints by itself.
//! - Null tests on non-option, non-unknown, non-param values fail closed to
//!   constant `false` or `true` instead of generating invalid Go comparisons.

use super::exact;
#[allow(clippy::wildcard_imports)]
use super::*;
use crate::copy_value::register_class_store_copies;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::runtime_api::{
    DEC_CMP, DEC_F64, DEC_FLOAT_CMP, DEC_NEG, DEC_STORE, EXACT_ADD, EXACT_CLAMP_I, EXACT_CLAMP_U,
    EXACT_DIV, EXACT_I, EXACT_MOD, EXACT_MUL, EXACT_NEG, EXACT_STORE, EXACT_SUB, EXACT_U,
    EXACT_WRAP, INF_CMP, ORDER_COMPARE, ORDER_EQUAL,
};
use radix_codegen_shared::unsupported::{self, Target};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBinOp, HirExpressionKind, HirLiteral, HirUnOp};

#[allow(clippy::match_same_arms)]
pub(super) fn binop_to_go(op: HirBinOp) -> Result<&'static str, CodegenError> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    match op {
        Add => Ok("+"),
        Sub => Ok("-"),
        Mul => Ok("*"),
        Div => Ok("/"),
        Mod => Ok("%"),
        Eq | StrictEq | ApproxEq | FuzzyEq | Is => Ok("=="),
        NotEq | StrictNotEq | ApproxNotEq | FuzzyNotEq | IsNot => Ok("!="),
        Lt => Ok("<"),
        Gt => Ok(">"),
        LtEq => Ok("<="),
        GtEq => Ok(">="),
        And => Ok("&&"),
        Or => Ok("||"),
        // Fallback table value only; generate_binary_expr routes real coalesce
        // expressions through generate_coalesce_expr before this is used.
        Coalesce => Ok("||"),
        BitAnd => Ok("&"),
        BitOr => Ok("|"),
        BitXor => Ok("^"),
        Shl => Ok("<<"),
        Shr => Ok(">>"),
        InRange | Between => Ok("&&"),
        // Negated membership is routed to the positive form's emitter by
        // `generate_binary_expr` before the token map.
        NotInRange | NotBetween => Err(CodegenError {
            message: "negated membership `∉` has no Go operator token".to_owned(),
            args: Vec::new(),
        }),
        Contains | NotContains => Err(CodegenError {
            message: "reverse membership `∋` / `∌` has no Go operator token".to_owned(),
            args: Vec::new(),
        }),
        // Glyphs without a shaped-carrier lowering have no Go token.
        // `TrueDiv` is lowered before the operator table (`generate_binary_expr`).
        Dot | Cross | TensorProduct | Hadamard | HadamardDiv | TrueDiv => {
            Err(unsupported::glyph_binop(op, Target::HirGo))
        }
    }
}

/// Whether a value of `ty` holds a genus anywhere a structural `≡` must reach:
/// the genus itself (a Go `*Name`, compared by identity under `==`), or an
/// optional, list, map, set or tuple around one.
fn type_holds_genus(codegen: &GoCodegen<'_>, ty: radix_types::TypeId, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        // A genus is a Go `*Name` compared by identity under `==`, and a byte
        // slice does not compile under Go `==`; `rt.OrderEqual` compares it by
        // content. A Go slice or map does not compile under `==` either, and
        // two optionals are pointers that `==` would compare by address,
        // whatever they hold.
        Type::Struct(_)
        | Type::Primitive(Primitive::Bytes)
        | Type::BoundedBytes { .. }
        | Type::Option(_)
        | Type::Array(_)
        | Type::Set(_)
        | Type::BoundedArray { .. }
        | Type::Map(_, _)
        | Type::Tuple(_) => true,
        // An anonymous record carries its construction order as display
        // metadata; `rt.OrderEqual` skips that field, Go `==` would not.
        Type::Record(_) => true,
        _ => false,
    }
}

/// `≡` / `≢` over a genus value, or a collection, tuple or optional holding
/// one, is the structural equality every type has (the runner and Rust
/// answer field by field). Go's `==` over the `*Name` carrier is identity (and
/// does not compile over a slice), so the comparison goes through
/// `rt.OrderEqual`. A comparison against `nihil` stays the nil test.
fn try_generate_structural_equality(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let negate = match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => true,
        _ => return Ok(false),
    };
    let (Some(lhs_ty), Some(rhs_ty)) = (lhs.ty, rhs.ty) else {
        return Ok(false);
    };
    let is_nihil = |ty: radix_types::TypeId| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::None)
        )
    };
    if is_nihil(lhs_ty) || is_nihil(rhs_ty) {
        return Ok(false);
    }
    if !type_holds_genus(codegen, lhs_ty, 0) || !type_holds_genus(codegen, rhs_ty, 0) {
        return Ok(false);
    }
    if negate {
        writer.write("!");
    }
    writer.write(&codegen.rt_helper(&ORDER_EQUAL)?);
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

fn is_lista_family_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
    )
}

fn is_lista_lifted_binary(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv
            | HirBinOp::Hadamard
            | HirBinOp::HadamardDiv
            | HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    )
}

fn is_lista_arithmetic_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
        is_lista_family_type(normalize_receiver_type(
            codegen.types.get(ty),
            codegen.types,
        ))
    })
}

fn is_array_lista_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        )
    })
}

fn is_queue_stack_arithmetic_operand(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    [lhs.ty, rhs.ty].into_iter().flatten().any(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Queue(_) | Type::BoundedQueue { .. } | Type::Stack(_) | Type::BoundedStack { .. }
        )
    })
}

fn generate_lista_elementwise(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let lhs_is_lista = lhs.ty.is_some_and(|ty| {
        is_lista_family_type(normalize_receiver_type(
            codegen.types.get(ty),
            codegen.types,
        ))
    });
    let rhs_is_lista = rhs.ty.is_some_and(|ty| {
        is_lista_family_type(normalize_receiver_type(
            codegen.types.get(ty),
            codegen.types,
        ))
    });
    let result_ty = expr.ty.ok_or_else(|| CodegenError {
        message: "lista elementwise result type is missing".to_owned(),
        args: Vec::new(),
    })?;
    let result_go = crate::types::type_to_go(codegen, result_ty)?;
    let element_ty = if lhs_is_lista {
        lhs.ty
            .and_then(|ty| lista_element_type(codegen.types.get(ty), codegen.types))
    } else {
        rhs.ty
            .and_then(|ty| lista_element_type(codegen.types.get(ty), codegen.types))
    };
    let result_element_ty = lista_element_type(codegen.types.get(result_ty), codegen.types);
    // A written literal beside a sized-element list takes the element's Go
    // type (`float32(2.0)`); a bare `2.0` is a `float64` and does not compile
    // against a `[]float32`.
    let scalar_go = match element_ty {
        Some(element) if is_sized_numeric_element(codegen, element) => {
            Some(crate::types::type_to_go(codegen, element)?)
        }
        _ => None,
    };
    let write_operand = |operand: &HirExpression,
                         is_lista: bool,
                         writer: &mut CodeWriter|
     -> Result<(), CodegenError> {
        match &scalar_go {
            Some(go) if !is_lista && is_written_numeric_literal(operand) => {
                writer.write(go);
                writer.write("(");
                generate_narrowed_use_expr(codegen, operand, writer)?;
                writer.write(")");
                Ok(())
            }
            _ => generate_narrowed_use_expr(codegen, operand, writer),
        }
    };
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { left := ");
    write_operand(lhs, lhs_is_lista, writer)?;
    writer.write("; right := ");
    write_operand(rhs, rhs_is_lista, writer)?;
    writer.write("; out := make(");
    writer.write(&result_go);
    writer.write(", ");
    if lhs_is_lista {
        writer.write("len(left)");
    } else {
        writer.write("len(right)");
    }
    writer.write("); ");
    if lhs_is_lista && rhs_is_lista {
        let text = if op == HirBinOp::Add {
            "list add length mismatch"
        } else {
            "list elementwise length mismatch"
        };
        let trap = crate::trap_form::fail(codegen, text);
        writer.write(&format!("if len(left) != len(right) {{ {trap} }}; "));
        writer.write("for i := range left { out[i] = ");
        write_lista_element_binary_go(
            op,
            element_ty,
            result_element_ty,
            "left[i]",
            "right[i]",
            codegen,
            writer,
        )?;
        writer.write(" }; ");
    } else if lhs_is_lista {
        writer.write("for i := range left { out[i] = ");
        write_lista_element_binary_go(
            op,
            element_ty,
            result_element_ty,
            "left[i]",
            "right",
            codegen,
            writer,
        )?;
        writer.write(" }; ");
    } else if rhs_is_lista {
        writer.write("for i := range right { out[i] = ");
        write_lista_element_binary_go(
            op,
            element_ty,
            result_element_ty,
            "left",
            "right[i]",
            codegen,
            writer,
        )?;
        writer.write(" }; ");
    } else {
        return Err(CodegenError {
            message: "lista elementwise lowering requires a lista operand".to_owned(),
            args: Vec::new(),
        });
    }
    writer.write("return out }()");
    Ok(())
}

/// Whether a list element is a sized numeric (`f32`, `i32`, `u8`, ...), whose
/// Go type differs from the one an untyped Go constant defaults to.
fn is_sized_numeric_element(codegen: &GoCodegen<'_>, element: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(element), codegen.types),
        Type::SizedNumeric(_, width) if !width.is_decimal()
    )
}

/// A written numeric literal, with or without a leading minus.
fn is_written_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => is_written_numeric_literal(operand),
        _ => false,
    }
}

/// The element type of a list-family type, if any.
fn lista_element_type<'a>(ty: &'a Type, types: &'a TypeTable) -> Option<radix_types::TypeId> {
    match ty {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Queue(element)
        | Type::BoundedQueue { element, .. }
        | Type::Stack(element)
        | Type::BoundedStack { element, .. } => Some(*element),
        Type::Alias(_, resolved) => lista_element_type(types.get(*resolved), types),
        _ => None,
    }
}

/// Emit one list-elementwise operation. Integer number elements ride the
/// checked carrier (FORK-2 ruling 2fb79900 — elementwise add/sub/mul/div must
/// not wrap silently); float and other element families keep the plain op.
fn write_lista_element_binary_go(
    op: HirBinOp,
    element_ty: Option<radix_types::TypeId>,
    result_element_ty: Option<radix_types::TypeId>,
    lhs: &str,
    rhs: &str,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let effective_op = match op {
        HirBinOp::Hadamard => HirBinOp::Mul,
        HirBinOp::HadamardDiv => HirBinOp::Div,
        other => other,
    };
    if matches!(
        op,
        HirBinOp::And
            | HirBinOp::Or
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    ) {
        writer.write(lhs);
        writer.write(" ");
        writer.write(binop_to_go(op)?);
        writer.write(" ");
        writer.write(rhs);
        return Ok(());
    }
    if matches!(effective_op, HirBinOp::Mod)
        && result_element_ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
            )
        })
    {
        let float = result_element_ty
            .map(|ty| types::type_to_go(codegen, ty))
            .transpose()?
            .unwrap_or_else(|| "float64".to_owned());
        writer.write("func() ");
        writer.write(&float);
        writer.write(" { left := ");
        writer.write(&float);
        writer.write("(");
        writer.write(lhs);
        writer.write("); right := ");
        writer.write(&float);
        writer.write("(");
        writer.write(rhs);
        writer.write("); remainder := ");
        writer.write(&float);
        writer.write("(math.Mod(float64(left), float64(right))); if remainder == 0 { return ");
        writer.write(&float);
        writer.write("(math.Copysign(0, float64(right))) }; if (remainder < 0) != (right < 0) { remainder += right }; return remainder }()");
        return Ok(());
    }
    let result_element_ty = result_element_ty.or(element_ty);
    let result_width = result_element_ty.and_then(|ty| {
        checked_numerus_width(normalize_receiver_type(
            codegen.types.get(ty),
            codegen.types,
        ))
    });
    if let Some(width) = result_width {
        let (go_ty, signed, max) = numerus_carrier(width)?;
        if matches!(effective_op, HirBinOp::Div | HirBinOp::Mod) {
            writer.write("func() ");
            writer.write(go_ty);
            writer.write(" { left := ");
            writer.write(go_ty);
            writer.write("(");
            writer.write(lhs);
            writer.write("); right := ");
            writer.write(go_ty);
            writer.write("(");
            writer.write(rhs);
            writer.write("); ");
            write_checked_arithmetic_bounds(effective_op, signed, max, writer);
            write_checked_arithmetic_guard(effective_op, signed, codegen, writer)?;
            if matches!(effective_op, HirBinOp::Div) {
                writer.write("quotient := left / right; remainder := left % right; ");
                if signed {
                    writer.write(
                        "if remainder != 0 && (remainder < 0) != (right < 0) { quotient-- }; ",
                    );
                }
                writer.write("return quotient }()");
            } else {
                writer.write("remainder := left % right; ");
                if signed {
                    writer.write("if remainder != 0 && (remainder < 0) != (right < 0) { remainder += right }; ");
                }
                writer.write("return remainder }()");
            }
            return Ok(());
        }
        writer.write("func() ");
        writer.write(go_ty);
        writer.write(" { left := ");
        writer.write(go_ty);
        writer.write("(");
        writer.write(lhs);
        writer.write("); right := ");
        writer.write(go_ty);
        writer.write("(");
        writer.write(rhs);
        writer.write("); ");
        write_checked_arithmetic_bounds(effective_op, signed, max, writer);
        write_checked_arithmetic_guard(effective_op, signed, codegen, writer)?;
        writer.write("return left ");
        writer.write(binop_to_go(effective_op)?);
        writer.write(" right }()");
    } else if matches!(effective_op, HirBinOp::TrueDiv) {
        let result_go = result_element_ty
            .map(|ty| types::type_to_go(codegen, ty))
            .transpose()?
            .unwrap_or_else(|| "float64".to_owned());
        let integer_operands = element_ty.is_some_and(|ty| {
            checked_numerus_width(normalize_receiver_type(
                codegen.types.get(ty),
                codegen.types,
            ))
            .is_some()
        });
        if integer_operands {
            let trap = crate::trap_form::fail(codegen, "integer division failed");
            writer.write("func() ");
            writer.write(&result_go);
            writer.write(" { left := ");
            writer.write(lhs);
            writer.write("; right := ");
            writer.write(rhs);
            writer.write(&format!(
                "; if right == 0 {{ {trap} }}; return {result_go}(left) / {result_go}(right) }}()"
            ));
        } else {
            writer.write(&result_go);
            writer.write("(");
            writer.write(lhs);
            writer.write(") / ");
            writer.write(&result_go);
            writer.write("(");
            writer.write(rhs);
            writer.write(")");
        }
    } else {
        if let Some(result_element_ty) = result_element_ty {
            let result_go = types::type_to_go(codegen, result_element_ty)?;
            let cast = result_element_ty != element_ty.unwrap_or(result_element_ty);
            if cast {
                writer.write(&result_go);
                writer.write("(");
                writer.write(lhs);
                writer.write(")");
            } else {
                writer.write(lhs);
            }
            writer.write(" ");
            writer.write(binop_to_go(effective_op)?);
            writer.write(" ");
            if cast {
                writer.write(&result_go);
                writer.write("(");
                writer.write(rhs);
                writer.write(")");
            } else {
                writer.write(rhs);
            }
        } else {
            writer.write(lhs);
            writer.write(" ");
            writer.write(binop_to_go(effective_op)?);
            writer.write(" ");
            writer.write(rhs);
        }
    }
    Ok(())
}

fn is_addita_family_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _)
        )
    })
}

fn generate_fuzzy_comparison(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = fuzzy_comparison_width(lhs, rhs, codegen);
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    if negated {
        writer.write("!(");
    } else {
        writer.write("(");
    }
    writer.write("math.Abs(");
    write_fuzzy_operand(codegen, lhs, width, writer)?;
    writer.write(" - ");
    write_fuzzy_operand(codegen, rhs, width, writer)?;
    writer.write(") <= 1e-9 * math.Max(math.Abs(");
    write_fuzzy_operand(codegen, lhs, width, writer)?;
    writer.write("), math.Abs(");
    write_fuzzy_operand(codegen, rhs, width, writer)?;
    writer.write("))");
    writer.write(")");
    Ok(())
}

/// Runner-mirrored fuzzy width: bare `float` or any f64 operand compares at
/// f64 precision; an f32-family pair (no f64/bare float) rounds both operands
/// through f32 (own precision). Matches `fuzzy_comparison_width` in the MIR
/// runner so emitted Go verdicts agree on f32 ≈ rows.
fn fuzzy_comparison_width(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> radix_types::NumericWidth {
    let mut saw_f32 = false;
    for expr in [lhs, rhs] {
        match expr
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        {
            Some(Type::Primitive(Primitive::Float)) => return radix_types::NumericWidth::F64,
            Some(Type::SizedNumeric(Primitive::Float, width)) => {
                if matches!(width, radix_types::NumericWidth::F64) {
                    return radix_types::NumericWidth::F64;
                }
                saw_f32 = true;
            }
            _ => {}
        }
    }
    if saw_f32 {
        radix_types::NumericWidth::F32
    } else {
        radix_types::NumericWidth::F64
    }
}

fn write_fuzzy_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let f32_width = matches!(width, radix_types::NumericWidth::F32);
    // An `inf` converts to the float width by ruling 40 (nearest-even).
    if super::inf::is_inf_expr(codegen, expr) {
        return super::inf::write_fuzzy_operand(codegen, expr, f32_width, writer);
    }
    if f32_width {
        writer.write("float64(float32(");
    } else {
        writer.write("float64(");
    }
    // Ruling 22: a decimal operand is unscaled to its value first
    // (`carrier / 10^scale`, the runner's `fuzzy_operand`).
    if decimal_expr_width(expr, codegen).is_some() {
        writer.write(&codegen.rt_helper(&DEC_F64)?);
        writer.write("(");
        super::decimal::write_dec(codegen, expr, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, expr, writer)?;
    }
    writer.write(if f32_width { "))" } else { ")" });
    Ok(())
}

/// The Go float type of a float `%` result (`float32` or `float64`), or `None`
/// when `expr` is not a float remainder.
pub(crate) fn float_lista_remainder_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<&'static str> {
    let HirExpressionKind::Binary(HirBinOp::Mod, lhs, rhs) = &expr.kind else {
        return None;
    };
    if !is_array_lista_operand(lhs, rhs, codegen) {
        return None;
    }
    let result_ty = expr.ty?;
    let element = lista_element_type(codegen.types.get(result_ty), codegen.types)?;
    match normalize_receiver_type(codegen.types.get(element), codegen.types) {
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => Some("float32"),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            Some("float64")
        }
        _ => None,
    }
}

pub(crate) fn float_remainder_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<&'static str> {
    let HirExpressionKind::Binary(HirBinOp::Mod, _, _) = &expr.kind else {
        return None;
    };
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Float)) => Some("float64"),
        Some(Type::SizedNumeric(Primitive::Float, width)) => {
            Some(if matches!(width, radix_types::NumericWidth::F32) {
                "float32"
            } else {
                "float64"
            })
        }
        _ => None,
    }
}

/// Float `%` (F9 ruling 29): `math.Mod` (C `fmod`), then the divisor once when
/// the signs disagree (Python's definition); an exact multiple is a zero
/// carrying the divisor's sign. Go has no float `%` operator.
fn generate_float_floor_remainder(
    codegen: &GoCodegen<'_>,
    float: &str,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("func() {float} {{ var a, b {float} = "));
    generate_narrowed_use_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_narrowed_use_expr(codegen, rhs, writer)?;
    writer.write(&format!(
        "; r := {float}(math.Mod(float64(a), float64(b))); if r == 0 {{ return {float}(math.Copysign(0, float64(b))) }}; if (r < 0) != (b < 0) {{ r += b }}; return r }}()"
    ));
    Ok(())
}

/// Emit `expr` as the sole operand of a position that already supplies its own
/// parentheses (`!(…)` of an assertion, the argument of `rt.Verum(…)`).
///
/// A comparison (a binary expression, or the `x == nil` of an `est nihil` test)
/// closes in its own `( … )` wrapper, which the position would double. The
/// wrapper is dropped only when one parenthesis pair spans the whole emission;
/// every other emission is written unchanged.
pub(super) fn generate_bare_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut scratch = CodeWriter::new();
    generate_expr(codegen, expr, &mut scratch)?;
    let text = scratch.finish();
    writer.write(strip_spanning_parens(&text));
    Ok(())
}

/// `(…)` without its outer pair when that pair encloses the whole text; Go
/// string, raw string and rune literals are skipped when matching.
fn strip_spanning_parens(text: &str) -> &str {
    let Some(inner) = text
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
    else {
        return text;
    };
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            if c == '\\' && q != '`' {
                chars.next();
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '`' | '\'' => quote = Some(c),
            '(' => depth += 1,
            ')' => {
                if depth == 0 {
                    return text;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    if depth == 0 && quote.is_none() {
        inner
    } else {
        text
    }
}

/// A raw-bits shift (`bN ⇐ n`, `bN ⇒ n`): the result stays N bits. A left shift
/// drops bits off the top, a right shift fills zeros, a count of N or more gives
/// all zeros (the count is not wrapped), and a negative count traps with the
/// runner's message.
fn generate_bits_shift(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    width: radix_types::BitsWidth,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let carrier = types::bits_carrier(width);
    let glyph = if matches!(op, HirBinOp::Shl) {
        "<<"
    } else {
        ">>"
    };
    // WHY: an unsigned count above `i64::MAX` is a count of N or more (zero),
    // not a negative one; `int64(count)` would wrap it negative and trap.
    let unsigned_count = match rhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Bits(_)) => true,
        Some(Type::SizedNumeric(_, count_width)) => count_width.is_unsigned_int(),
        _ => false,
    };
    let count_ty = if unsigned_count { "uint64" } else { "int64" };
    writer.write(&format!(
        "func() {carrier} {{ faberShiftCount := {count_ty}("
    ));
    generate_expr(codegen, rhs, writer)?;
    writer.write("); ");
    if !unsigned_count {
        let trap = crate::trap_form::fail(codegen, "negative shift count");
        writer.write(&format!("if faberShiftCount < 0 {{ {trap} }}; "));
    }
    writer.write(&format!(
        "if faberShiftCount >= {} {{ return 0 }}; return {carrier}(",
        width.bits()
    ));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!(") {glyph} uint(faberShiftCount) }}()"));
    Ok(())
}

/// The shaped carriers the arithmetic rows lift over.
#[derive(Clone, Copy)]
pub(super) enum Shaped {
    /// `rt.TensorTensor[E]`.
    Tensor(radix_types::TypeId),
    /// `rt.VectorVector[E]`.
    Vector(radix_types::TypeId),
}

pub(super) fn shaped_family(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Option<Shaped> {
    match normalize_receiver_type(codegen.types.get(ty?), codegen.types) {
        Type::Tensor(element, _) => Some(Shaped::Tensor(*element)),
        Type::Vector(element, _) => Some(Shaped::Vector(*element)),
        _ => None,
    }
}

/// The lane bounds a vector's declared element checks at the lane store, with
/// the runner's wording: the exact lane value fits the width or the run dies
/// in the conversion class. `None` for float lanes (no fit rule).
fn lane_bounds(element: &Type) -> Option<(i64, i64, &'static str)> {
    match element {
        Type::SizedNumeric(Primitive::Int, width) => match width {
            radix_types::NumericWidth::I8 => Some((-128, 127, "i8")),
            radix_types::NumericWidth::U8 => Some((0, 255, "u8")),
            radix_types::NumericWidth::I16 => Some((-32768, 32767, "i16")),
            radix_types::NumericWidth::U16 => Some((0, 65535, "u16")),
            radix_types::NumericWidth::I32 => Some((-2147483648, 2147483647, "i32")),
            radix_types::NumericWidth::U32 => Some((0, 4294967295, "u32")),
            _ => None,
        },
        _ => None,
    }
}

/// Spell a vector lift whose carrier widened to the join element: after the
/// lanes compute exactly, each one must still fit the declared lane width —
/// the store check the runner applies before the result exists.
fn write_vector_lane_checked(
    codegen: &GoCodegen<'_>,
    lane_element: radix_types::TypeId,
    carrier_element: radix_types::TypeId,
    narrow_to_lane: bool,
    emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some((lo, hi, name)) = lane_bounds(codegen.types.get(lane_element)) else {
        return emit(writer);
    };
    // The returned carrier is the compute carrier, unless the lanes narrow
    // into the declared width — then the check rides the conversion and the
    // result carrier is the lane width itself.
    let result_element = if narrow_to_lane {
        lane_element
    } else {
        carrier_element
    };
    let element_go = types::type_to_go(codegen, result_element)?;
    let carrier_go = format!("rt.VectorVector[{element_go}]");
    let lane_go = types::type_to_go(codegen, lane_element)?;
    writer.write("func() ");
    writer.write(&carrier_go);
    writer.write(" { faberLanes := ");
    emit(writer)?;
    if narrow_to_lane {
        writer.write("; out := rt.VectorFromList[");
        writer.write(&lane_go);
        writer.write("](func() []");
        writer.write(&lane_go);
        writer.write(" { src := faberLanes.AdLista(); out := make([]");
        writer.write(&lane_go);
        writer.write(", len(src)); for i, v := range src { if v < ");
        writer.write(&lo.to_string());
        writer.write(" || v > ");
        writer.write(&hi.to_string());
        writer.write(" { ");
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            &format!("does not fit in `{name}` (collection element)"),
        ));
        writer.write(" }; out[i] = ");
        writer.write(&lane_go);
        writer.write("(v) }; return out }(), faberLanes.Longitudo()); return out }()");
    } else {
        writer.write("; for _, faberLane := range faberLanes.AdLista() { if faberLane < ");
        writer.write(&lo.to_string());
        writer.write(" || faberLane > ");
        writer.write(&hi.to_string());
        writer.write(" { ");
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            &format!("does not fit in `{name}` (collection element)"),
        ));
        writer.write(" } }; return faberLanes }()");
    }
    Ok(())
}

/// Return the element type of a matrix carrier after peeling access markers and aliases.
fn matrix_element(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Option<radix_types::TypeId> {
    match normalize_receiver_type(codegen.types.get(ty?), codegen.types) {
        Type::Matrix(element, _) => Some(*element),
        _ => None,
    }
}

fn matrix_shape(codegen: &GoCodegen<'_>, ty: Option<radix_types::TypeId>) -> Option<(u8, u8)> {
    let Type::Matrix(_, shape) = normalize_receiver_type(codegen.types.get(ty?), codegen.types)
    else {
        return None;
    };
    let radix_types::IndexExpr::Tuple(axes) = codegen.types.get_index(*shape) else {
        return None;
    };
    let [rows, cols] = axes.as_slice() else {
        return None;
    };
    let radix_types::IndexExpr::Literal(rows) = codegen.types.get_index(*rows) else {
        return None;
    };
    let radix_types::IndexExpr::Literal(cols) = codegen.types.get_index(*cols) else {
        return None;
    };
    Some((u8::try_from(*rows).ok()?, u8::try_from(*cols).ok()?))
}

fn emit_matrix_transpose(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_element) = matrix_element(codegen, receiver.ty) else {
        return Ok(false);
    };
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Some(result_element) = matrix_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    let source_go = types::type_to_go(codegen, source_element)?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { faberMatrix := ");
    generate_expr(codegen, receiver, writer)?;
    writer.write("; faberOut := ");
    writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
    writer.write("[");
    writer.write(&element_go);
    writer.write("](faberMatrix.Cols, faberMatrix.Rows); for row := 0; row < faberMatrix.Rows; row++ { for col := 0; col < faberMatrix.Cols; col++ { faberOut.Data[col*faberOut.Cols+row] = ");
    writer.write(&source_go);
    writer.write("(faberMatrix.Data[row*faberMatrix.Cols+col]) } }; return faberOut }()");
    Ok(true)
}

fn emit_matrix_inverse(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((rows, cols)) = matrix_shape(codegen, receiver.ty) else {
        return Ok(false);
    };
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Type::Option(inverse_ty) =
        normalize_receiver_type(codegen.types.get(result_ty), codegen.types)
    else {
        return Ok(false);
    };
    let Some(element) = matrix_element(codegen, Some(*inverse_ty)) else {
        return Ok(false);
    };
    if rows != cols || !matches!(rows, 2 | 4) {
        return Err(CodegenError::not_yet(
            format!(
                "matrix inversa Go lowering supports square 2x2 and affine 4x4 matrices, got {rows}x{cols}"
            ),
            vec![DiagnosticArg::new(
                "issue",
                "go_matrix_inverse_shape_unsupported",
            )],
        ));
    }
    let element_go = types::type_to_go(codegen, element)?;
    let option_go = types::type_to_go(codegen, result_ty)?;
    writer.write("func() ");
    writer.write(&option_go);
    writer.write(" { faberMatrix := ");
    generate_expr(codegen, receiver, writer)?;
    writer.write("; ");
    if rows == 2 {
        writer.write(&format!(
            "faberA := {element_go}(faberMatrix.Data[0]); faberB := {element_go}(faberMatrix.Data[1]); faberC := {element_go}(faberMatrix.Data[2]); faberD := {element_go}(faberMatrix.Data[3]); faberAD := faberA*faberD; faberBC := faberB*faberC; faberDet := faberAD-faberBC; if !(faberDet > {element_go}(0.000001) || faberDet < {element_go}(-0.000001)) {{ return nil }}; faberInvDet := {element_go}(1.0)/faberDet; faberOut := "
        ));
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
        writer.write(&format!("[{element_go}](2, 2); faberOut.Data[0] = faberD*faberInvDet; faberOut.Data[1] = (-faberB)*faberInvDet; faberOut.Data[2] = (-faberC)*faberInvDet; faberOut.Data[3] = faberA*faberInvDet; return &faberOut }}()"));
    } else {
        writer.write(&format!(
            "faberA00 := {element_go}(faberMatrix.Data[0]); faberA01 := {element_go}(faberMatrix.Data[1]); faberA02 := {element_go}(faberMatrix.Data[2]); faberA10 := {element_go}(faberMatrix.Data[4]); faberA11 := {element_go}(faberMatrix.Data[5]); faberA12 := {element_go}(faberMatrix.Data[6]); faberA20 := {element_go}(faberMatrix.Data[8]); faberA21 := {element_go}(faberMatrix.Data[9]); faberA22 := {element_go}(faberMatrix.Data[10]); faberTx := {element_go}(faberMatrix.Data[3]); faberTy := {element_go}(faberMatrix.Data[7]); faberTz := {element_go}(faberMatrix.Data[11]); "
        ));
        for (term, a, b, c, d) in [
            ("T0", "faberA11", "faberA22", "faberA12", "faberA21"),
            ("T1", "faberA10", "faberA22", "faberA12", "faberA20"),
            ("T2", "faberA10", "faberA21", "faberA11", "faberA20"),
        ] {
            writer.write(&format!("faber{term}L := {a}*{b}; faber{term}R := {c}*{d}; faber{term} := faber{term}L-faber{term}R; "));
        }
        writer.write("faberP0 := faberA00*faberT0; faberP1 := faberA01*faberT1; faberP2 := faberA02*faberT2; faberDet01 := faberP0-faberP1; faberDet := faberDet01+faberP2; ");
        writer.write(&format!("if !(faberDet > {element_go}(0.000001) || faberDet < {element_go}(-0.000001)) {{ return nil }}; faberInvDet := {element_go}(1.0)/faberDet; "));
        for (entry, a, b, c, d) in [
            ("I00", "faberA11", "faberA22", "faberA12", "faberA21"),
            ("I01", "faberA02", "faberA21", "faberA01", "faberA22"),
            ("I02", "faberA01", "faberA12", "faberA02", "faberA11"),
            ("I10", "faberA12", "faberA20", "faberA10", "faberA22"),
            ("I11", "faberA00", "faberA22", "faberA02", "faberA20"),
            ("I12", "faberA02", "faberA10", "faberA00", "faberA12"),
            ("I20", "faberA10", "faberA21", "faberA11", "faberA20"),
            ("I21", "faberA01", "faberA20", "faberA00", "faberA21"),
            ("I22", "faberA00", "faberA11", "faberA01", "faberA10"),
        ] {
            writer.write(&format!("faber{entry}L := {a}*{b}; faber{entry}R := {c}*{d}; faber{entry}Raw := faber{entry}L-faber{entry}R; faber{entry} := faber{entry}Raw*faberInvDet; "));
        }
        for (entry, row) in [("Ntx", 0), ("Nty", 1), ("Ntz", 2)] {
            writer.write(&format!("faber{entry}P0 := faberI{row}0*faberTx; faber{entry}P1 := faberI{row}1*faberTy; faber{entry}S01 := faber{entry}P0+faber{entry}P1; faber{entry}P2 := faberI{row}2*faberTz; faber{entry}S := faber{entry}S01+faber{entry}P2; faber{entry} := -faber{entry}S; "));
        }
        writer.write("faberOut := ");
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
        writer.write(&format!("[{element_go}](4, 4); faberOut.Data[0] = faberI00; faberOut.Data[1] = faberI01; faberOut.Data[2] = faberI02; faberOut.Data[3] = faberNtx; faberOut.Data[4] = faberI10; faberOut.Data[5] = faberI11; faberOut.Data[6] = faberI12; faberOut.Data[7] = faberNty; faberOut.Data[8] = faberI20; faberOut.Data[9] = faberI21; faberOut.Data[10] = faberI22; faberOut.Data[11] = faberNtz; faberOut.Data[12] = 0; faberOut.Data[13] = 0; faberOut.Data[14] = 0; faberOut.Data[15] = 1; return &faberOut }}()"));
    }
    Ok(true)
}

fn emit_matrix_equality(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matrix_element(codegen, lhs.ty).is_none() || matrix_element(codegen, rhs.ty).is_none() {
        return Ok(false);
    }
    let negated = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
    if !matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) {
        return Ok(false);
    }
    if negated {
        writer.write("!(");
    }
    writer.write("func() bool { faberLeft := ");
    generate_expr(codegen, lhs, writer)?;
    writer.write("; faberRight := ");
    generate_expr(codegen, rhs, writer)?;
    writer.write("; if faberLeft.Rows != faberRight.Rows || faberLeft.Cols != faberRight.Cols { return false }; for i, value := range faberLeft.Data { if value != faberRight.Data[i] { return false } }; return true }()");
    if negated {
        writer.write(")");
    }
    Ok(true)
}

fn try_generate_vector_whole_equality(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let negate = match op {
        HirBinOp::Eq | HirBinOp::StrictEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq => true,
        _ => return Ok(false),
    };
    if vector_element(codegen, lhs.ty).is_none() || vector_element(codegen, rhs.ty).is_none() {
        return Ok(false);
    }
    if negate {
        writer.write("!(");
    }
    writer.write("func() bool { left := ");
    generate_expr(codegen, lhs, writer)?;
    writer.write(".AdLista(); right := ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(".AdLista(); if len(left) != len(right) { return false }; for i, value := range left { if value != right[i] { return false } }; return true }()");
    if negate {
        writer.write(")");
    }
    Ok(true)
}

fn vector_element(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Option<radix_types::TypeId> {
    match normalize_receiver_type(codegen.types.get(ty?), codegen.types) {
        Type::Vector(element, _) => Some(*element),
        _ => None,
    }
}

fn tensor_element(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Option<radix_types::TypeId> {
    match normalize_receiver_type(codegen.types.get(ty?), codegen.types) {
        Type::Tensor(element, _) => Some(*element),
        _ => None,
    }
}

fn vector_lift_error(label: &str, pair: bool, single: bool) -> CodegenError {
    let operands = if single {
        String::new()
    } else if pair {
        " between two vectors".to_owned()
    } else {
        " against a scalar".to_owned()
    };
    CodegenError::not_yet(
        format!(
            "vector {label}{operands} is not supported on the go target: the lanes are unrolled only on MIR-backed targets"
        ),
        vec![
            DiagnosticArg::new(
                "issue",
                radix_codegen_shared::tensor_lift_gate::VECTOR_ISSUE,
            ),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "go"),
        ],
    )
}

fn tensor_lift_error(label: &str) -> CodegenError {
    CodegenError::not_yet(
        format!(
            "tensor {label} is not supported on the go target: the lifted operator has only the MIR runner as its executor"
        ),
        vec![
            DiagnosticArg::new("issue", radix_codegen_shared::tensor_lift_gate::ISSUE),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "go"),
        ],
    )
}

/// Refuse tensor operators whose lifted cell semantics have no Go lowering.
fn reject_unlowered_tensor_binary(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    if tensor_element(codegen, lhs.ty).is_none() && tensor_element(codegen, rhs.ty).is_none() {
        return Ok(());
    }
    if matches!(op, HirBinOp::And | HirBinOp::Or)
        && tensor_element(codegen, lhs.ty).is_some()
        && tensor_element(codegen, rhs.ty).is_some()
    {
        return Ok(());
    }
    let label = match op {
        HirBinOp::FuzzyEq => "≈",
        HirBinOp::FuzzyNotEq => "≉",
        HirBinOp::And => "and",
        HirBinOp::Or => "or",
        HirBinOp::Coalesce => "coalesce",
        HirBinOp::HadamardDiv => "⊘",
        _ => return Ok(()),
    };
    Err(tensor_lift_error(label))
}

/// Lower tensor `and` / `or` lane by lane. Both operands are captured before
/// iteration so every source expression is evaluated once, as the lifted
/// logic rows require.
fn try_generate_tensor_logic(
    codegen: &GoCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(op, HirBinOp::And | HirBinOp::Or) {
        return Ok(false);
    }
    if tensor_element(codegen, lhs.ty).is_none() || tensor_element(codegen, rhs.ty).is_none() {
        return Ok(false);
    }
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Some(result_element) = tensor_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let element_go = types::type_to_go(codegen, result_element)?;
    let symbol = if matches!(op, HirBinOp::And) {
        "&&"
    } else {
        "||"
    };
    writer.write("func() rt.TensorTensor[");
    writer.write(&element_go);
    writer.write("] { faberLeft := ");
    generate_expr(codegen, lhs, writer)?;
    writer.write("; faberRight := ");
    generate_expr(codegen, rhs, writer)?;
    writer.write("; ");
    write_tensor_shape_agreement(writer);
    writer.write("faberLeftData := faberLeft.Planata(); faberRightData := faberRight.Planata(); out := make([]");
    writer.write(&element_go);
    writer.write(", len(faberLeftData)); for i := range out { out[i] = faberLeftData[i] ");
    writer.write(symbol);
    writer.write(" faberRightData[i] }; return rt.TensorTensor[");
    writer.write(&element_go);
    writer.write("]{}.Strue(out, faberLeft.Magnitudines()) }()");
    Ok(true)
}

/// Check that two tensor operands carry the same runtime shape, trapping with
/// the carrier's elementwise wording when they disagree.
fn write_tensor_shape_agreement(writer: &mut CodeWriter) {
    let mismatch = "tensor elementwise arithmetic requires equal shapes";
    writer.write(
        "faberLeftShape := faberLeft.Magnitudines(); faberRightShape := faberRight.Magnitudines(); if len(faberLeftShape) != len(faberRightShape) { panic(\"",
    );
    writer.write(mismatch);
    writer.write("\") }; for i := range faberLeftShape { if faberLeftShape[i] != faberRightShape[i] { panic(\"");
    writer.write(mismatch);
    writer.write("\") } }; ");
}

/// Lower vector comparisons and boolean logic lane by lane. Both operands are
/// captured before iteration so every source expression is evaluated once.
fn try_generate_vector_comparison_logic(
    codegen: &GoCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(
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
        return Ok(false);
    }
    let left_element = vector_element(codegen, lhs.ty);
    let right_element = vector_element(codegen, rhs.ty);
    if left_element.is_none() && right_element.is_none() {
        return Ok(false);
    }
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Some(result_element) = vector_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    let lane_element = left_element.or(right_element).ok_or_else(|| CodegenError {
        message: "vector comparison lane type is missing".to_owned(),
        args: Vec::new(),
    })?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { left := ");
    if left_element.is_some() {
        generate_expr(codegen, lhs, writer)?;
        writer.write(".AdLista()");
    } else if matches!(op, HirBinOp::And | HirBinOp::Or) {
        generate_expr(codegen, lhs, writer)?;
    } else {
        write_broadcast_scalar(codegen, lhs, lane_element, writer)?;
    }
    writer.write("; right := ");
    if right_element.is_some() {
        generate_expr(codegen, rhs, writer)?;
        writer.write(".AdLista()");
    } else if matches!(op, HirBinOp::And | HirBinOp::Or) {
        generate_expr(codegen, rhs, writer)?;
    } else {
        write_broadcast_scalar(codegen, rhs, lane_element, writer)?;
    }
    writer.write("; ");
    if left_element.is_some() && right_element.is_some() {
        let trap = crate::trap_form::fail(
            codegen,
            "vector elementwise arithmetic requires equal widths",
        );
        writer.write(&format!("if len(left) != len(right) {{ {trap} }}; "));
    }
    writer.write("width := ");
    writer.write(if left_element.is_some() {
        "len(left)"
    } else {
        "len(right)"
    });
    writer.write("; out := make([]");
    writer.write(&element_go);
    writer.write(", width); for i := range out { out[i] = ");
    writer.write(if left_element.is_some() {
        "left[i]"
    } else {
        "left"
    });
    writer.write(" ");
    writer.write(binop_to_go(op)?);
    writer.write(" ");
    writer.write(if right_element.is_some() {
        "right[i]"
    } else {
        "right"
    });
    writer.write(" }; return rt.VectorFromList[");
    writer.write(&element_go);
    writer.write("](out, width) }()");
    Ok(true)
}

/// Lower a fused whole-shape square comparison (`⊏ ⊑ ⊐ ⊒`) to a scalar
/// boolean. Each operand is evaluated once in source order, then every lane is
/// compared in its own element type; a NaN lane fails the comparison, and an
/// empty shape is vacuously true.
pub(super) fn generate_shaped_compare_expr(
    codegen: &GoCodegen<'_>,
    compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_types::shaped_compare::{ShapedCompareOp, ShapedCompareOperands};

    let symbol = match compare.op {
        ShapedCompareOp::Below => "<",
        ShapedCompareOp::BelowEq => "<=",
        ShapedCompareOp::Above => ">",
        ShapedCompareOp::AboveEq => ">=",
    };
    writer.write("func() bool { ");
    match &compare.operands {
        ShapedCompareOperands::Shapes { left, right } => {
            writer.write("faberLeft := ");
            generate_expr(codegen, left, writer)?;
            writer.write("; faberRight := ");
            generate_expr(codegen, right, writer)?;
            writer.write("; ");
            write_shaped_compare_pair(compare, symbol, writer)?;
        }
        ShapedCompareOperands::ShapeScalar { left, right } => {
            writer.write("faberLeft := ");
            generate_expr(codegen, left, writer)?;
            writer.write("; faberScalar := ");
            write_broadcast_scalar(codegen, right, compare.ty.element, writer)?;
            writer.write("; ");
            write_shaped_compare_lanes(compare, "faberLeft", symbol, "faberScalar", true, writer)?;
        }
        ShapedCompareOperands::ScalarShape { left, right } => {
            writer.write("faberScalar := ");
            write_broadcast_scalar(codegen, left, compare.ty.element, writer)?;
            writer.write("; faberRight := ");
            generate_expr(codegen, right, writer)?;
            writer.write("; ");
            write_shaped_compare_lanes(
                compare,
                "faberRight",
                symbol,
                "faberScalar",
                false,
                writer,
            )?;
        }
    }
    writer.write(" }()");
    Ok(())
}

/// Emit the two data reads, their shape agreement, and the all-lane loop for a
/// whole-shape comparison.
fn write_shaped_compare_pair(
    compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
    symbol: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_types::shaped_compare::ShapedFamily;

    match compare.ty.family {
        ShapedFamily::Tensor => {
            write_tensor_shape_agreement(writer);
            writer.write(
                "faberLeftData := faberLeft.Planata(); faberRightData := faberRight.Planata(); ",
            );
        }
        ShapedFamily::Vector => {
            let lanes = shaped_lane_accessor(false);
            writer.write("faberLeftData := faberLeft.");
            writer.write(lanes);
            writer.write("(); faberRightData := faberRight.");
            writer.write(lanes);
            writer.write("(); if len(faberLeftData) != len(faberRightData) { panic(\"vector elementwise arithmetic requires equal widths\") }; ");
        }
        ShapedFamily::Matrix => {
            writer.write("if faberLeft.Rows != faberRight.Rows || faberLeft.Cols != faberRight.Cols { return false }; faberLeftData := faberLeft.Data; faberRightData := faberRight.Data; ");
        }
    }
    writer.write("for i, faberLane := range faberLeftData { if !(faberLane ");
    writer.write(symbol);
    writer.write(" faberRightData[i]) { return false } }; return true");
    Ok(())
}

/// Emit the all-lane loop for one shaped operand against a broadcast scalar.
/// `shaped_first` puts the lane on the left of the comparison.
fn write_shaped_compare_lanes(
    compare: &radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>,
    shaped: &str,
    symbol: &str,
    scalar: &str,
    shaped_first: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_types::shaped_compare::ShapedFamily;

    let data = match compare.ty.family {
        ShapedFamily::Tensor => format!("{shaped}.{}()", shaped_lane_accessor(true)),
        ShapedFamily::Vector => format!("{shaped}.{}()", shaped_lane_accessor(false)),
        ShapedFamily::Matrix => format!("{shaped}.Data"),
    };
    writer.write("faberData := ");
    writer.write(&data);
    writer.write("; for _, faberLane := range faberData { if !(");
    if shaped_first {
        writer.write("faberLane ");
        writer.write(symbol);
        writer.write(" ");
        writer.write(scalar);
    } else {
        writer.write(scalar);
        writer.write(" ");
        writer.write(symbol);
        writer.write(" faberLane");
    }
    writer.write(") { return false } }; return true");
    Ok(())
}

/// Lower a shaped `.eq(peer)` / `.neq(peer)` method call to its lane-wise
/// boolean mask. The runtime `Eq` / `Neq` methods compare each lane exactly in
/// its own element type; a scalar peer is broadcast into the receiver's carrier
/// first, so `.eq(2.0)` and `.eq(other)` share one path. Matrices keep their
/// existing refusal: their lane comparisons are not emitted by this target.
pub(super) fn try_generate_shaped_equality_mask(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    peer: &HirExpression,
    method: &str,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let carrier_method = match method {
        "eq" => "Eq",
        "neq" => "Neq",
        _ => return Ok(false),
    };
    let vector = vector_element(codegen, receiver.ty);
    let tensor = tensor_element(codegen, receiver.ty);
    if vector.is_none() && tensor.is_none() {
        return Ok(false);
    }
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let is_vector = vector.is_some();
    let element = vector.or(tensor).ok_or_else(|| CodegenError {
        message: "shaped equality lane type is missing".to_owned(),
        args: Vec::new(),
    })?;
    if is_vector != vector_element(codegen, Some(result_ty)).is_some()
        || (!is_vector && tensor_element(codegen, Some(result_ty)).is_none())
    {
        return Ok(false);
    }
    let shaped_peer = (is_vector && vector_element(codegen, peer.ty).is_some())
        || (!is_vector && tensor_element(codegen, peer.ty).is_some());
    if !shaped_peer {
        let result_go = types::type_to_go(codegen, result_ty)?;
        writer.write(&format!("func() {result_go} {{ faberReceiver := "));
    }
    generate_expr(codegen, receiver, writer)?;
    if !shaped_peer {
        writer.write("; return faberReceiver");
    }
    writer.write(".");
    writer.write(carrier_method);
    writer.write("(");
    if shaped_peer {
        generate_expr(codegen, peer, writer)?;
    } else if is_vector {
        let element_go = types::type_to_go(codegen, element)?;
        writer.write("rt.VectorReple[");
        writer.write(&element_go);
        writer.write("](");
        write_broadcast_scalar(codegen, peer, element, writer)?;
        writer.write(", ");
        writer.write("faberReceiver.Longitudo()");
        writer.write(")");
    } else {
        let element_go = types::type_to_go(codegen, element)?;
        writer.write("rt.TensorTensor[");
        writer.write(&element_go);
        writer.write("]{}.Crea(");
        write_broadcast_scalar(codegen, peer, element, writer)?;
        writer.write(", ");
        writer.write("faberReceiver.Magnitudines()");
        writer.write(")");
    }
    writer.write(")");
    if !shaped_peer {
        writer.write(" }()");
    }
    Ok(true)
}

/// Refuse register comparisons and logical forms that have no Go lane lowering.
fn reject_unlowered_register_binary(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let label = match op {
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
    let left = vector_element(codegen, lhs.ty).is_some();
    let right = vector_element(codegen, rhs.ty).is_some();
    if !left && !right {
        return Ok(());
    }
    Err(vector_lift_error(label, left && right, false))
}

/// Lower a boolean-vector mask select. Capture both branches before selection,
/// matching the value-conditional semantics of shaped expressions.
pub(super) fn try_generate_vector_select(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    condition: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(mask_element) = vector_element(codegen, condition.ty) else {
        return Ok(false);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(mask_element), codegen.types),
        Type::Primitive(Primitive::Bool)
    ) {
        return Ok(false);
    }
    let Some(result_ty) = expr.ty else {
        return Ok(false);
    };
    let Some(result_element) = vector_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let branch_ty = |block: &radix_hir::HirBlock| block.expr.as_deref().and_then(|value| value.ty);
    let (Some(then_ty), Some(else_ty)) = (branch_ty(then_block), branch_ty(else_block)) else {
        return Ok(false);
    };
    let then_vector = vector_element(codegen, Some(then_ty)).is_some();
    let else_vector = vector_element(codegen, Some(else_ty)).is_some();
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    let then_go = types::type_to_go(codegen, then_ty)?;
    let else_go = types::type_to_go(codegen, else_ty)?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { mask := ");
    generate_expr(codegen, condition, writer)?;
    writer.write(".AdLista(); thenValue := func() ");
    writer.write(&then_go);
    writer.write(" { ");
    crate::stmt::write_value_block(codegen, then_block, then_ty, writer)?;
    writer.write(" }(); elseValue := func() ");
    writer.write(&else_go);
    writer.write(" { ");
    crate::stmt::write_value_block(codegen, else_block, else_ty, writer)?;
    writer.write(" }(); ");
    let width_trap = crate::trap_form::fail(
        codegen,
        "vector elementwise arithmetic requires equal widths",
    );
    if then_vector {
        writer.write("thenLanes := thenValue.AdLista(); if len(thenLanes) != len(mask) { ");
        writer.write(&width_trap);
        writer.write(" }; ");
    }
    if else_vector {
        writer.write("elseLanes := elseValue.AdLista(); if len(elseLanes) != len(mask) { ");
        writer.write(&width_trap);
        writer.write(" }; ");
    }
    writer.write("out := make([]");
    writer.write(&element_go);
    writer.write(", len(mask)); for i, selected := range mask { if selected { out[i] = ");
    if then_vector {
        writer.write(&element_go);
        writer.write("(thenLanes[i])");
    } else {
        writer.write(&element_go);
        writer.write("(thenValue)");
    }
    writer.write(" } else { out[i] = ");
    if else_vector {
        writer.write(&element_go);
        writer.write("(elseLanes[i])");
    } else {
        writer.write(&element_go);
        writer.write("(elseValue)");
    }
    writer.write(" } }; return rt.VectorFromList[");
    writer.write(&element_go);
    writer.write("](out, len(mask)) }()");
    Ok(true)
}

/// Lower a boolean-tensor mask select. Both branches are captured before
/// selection, matching the value-conditional semantics of shaped expressions.
pub(super) fn try_generate_tensor_select(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    condition: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(mask_element) = tensor_element(codegen, condition.ty) else {
        return Ok(false);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(mask_element), codegen.types),
        Type::Primitive(Primitive::Bool)
    ) {
        return Ok(false);
    }
    let Some(result_ty) = expr.ty else {
        return Ok(false);
    };
    let Some(result_element) = tensor_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let branch_ty = |block: &radix_hir::HirBlock| block.expr.as_deref().and_then(|value| value.ty);
    let (Some(then_ty), Some(else_ty)) = (branch_ty(then_block), branch_ty(else_block)) else {
        return Ok(false);
    };
    let then_tensor = tensor_element(codegen, Some(then_ty)).is_some();
    let else_tensor = tensor_element(codegen, Some(else_ty)).is_some();
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    let then_go = types::type_to_go(codegen, then_ty)?;
    let else_go = types::type_to_go(codegen, else_ty)?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { faberMask := ");
    generate_expr(codegen, condition, writer)?;
    writer.write("; mask := faberMask.Planata(); thenValue := func() ");
    writer.write(&then_go);
    writer.write(" { ");
    crate::stmt::write_value_block(codegen, then_block, then_ty, writer)?;
    writer.write(" }(); elseValue := func() ");
    writer.write(&else_go);
    writer.write(" { ");
    crate::stmt::write_value_block(codegen, else_block, else_ty, writer)?;
    writer.write(" }(); ");
    let shape_trap = crate::trap_form::fail(
        codegen,
        "tensor elementwise arithmetic requires equal shapes",
    );
    if then_tensor || else_tensor {
        writer.write("maskShape := faberMask.Magnitudines(); ");
    }
    if then_tensor {
        writer
            .write("thenShape := thenValue.Magnitudines(); if len(thenShape) != len(maskShape) { ");
        writer.write(&shape_trap);
        writer.write(" }; for i := range maskShape { if thenShape[i] != maskShape[i] { ");
        writer.write(&shape_trap);
        writer.write(" } }; thenLanes := thenValue.Planata(); if len(thenLanes) != len(mask) { ");
        writer.write(&shape_trap);
        writer.write(" }; ");
    }
    if else_tensor {
        writer
            .write("elseShape := elseValue.Magnitudines(); if len(elseShape) != len(maskShape) { ");
        writer.write(&shape_trap);
        writer.write(" }; for i := range maskShape { if elseShape[i] != maskShape[i] { ");
        writer.write(&shape_trap);
        writer.write(" } }; elseLanes := elseValue.Planata(); if len(elseLanes) != len(mask) { ");
        writer.write(&shape_trap);
        writer.write(" }; ");
    }
    writer.write("out := make([]");
    writer.write(&element_go);
    writer.write(", len(mask)); for i, selected := range mask { if selected { out[i] = ");
    writer.write(&element_go);
    writer.write("(");
    writer.write(if then_tensor {
        "thenLanes[i]"
    } else {
        "thenValue"
    });
    writer.write(") } else { out[i] = ");
    writer.write(&element_go);
    writer.write("(");
    writer.write(if else_tensor {
        "elseLanes[i]"
    } else {
        "elseValue"
    });
    writer.write(") } }; return rt.TensorTensor[");
    writer.write(&element_go);
    writer.write("]{}.Strue(out, faberMask.Magnitudines()) }()");
    Ok(true)
}

/// Refuse shaped masks whose selection is not emitted as a lane-wise Go value.
pub(super) fn reject_unlowered_shaped_select(
    codegen: &GoCodegen<'_>,
    condition: &HirExpression,
) -> Result<(), CodegenError> {
    if tensor_element(codegen, condition.ty).is_some() {
        return Err(tensor_lift_error("✓ ✗"));
    }
    if vector_element(codegen, condition.ty).is_some() {
        return Err(vector_lift_error("✓ ✗", false, true));
    }
    if matrix_element(codegen, condition.ty).is_some() {
        return Err(matrix_lift_error("✓ ✗", false, true));
    }
    Ok(())
}

fn matrix_lift_error(label: &str, pair: bool, single: bool) -> CodegenError {
    let operands = if single {
        String::new()
    } else if pair {
        " between two matrices".to_owned()
    } else {
        " against a scalar".to_owned()
    };
    CodegenError::not_yet(
        format!(
            "matrix {label}{operands} is not supported on the go target: the lanes are unrolled only on MIR-backed targets"
        ),
        vec![
            DiagnosticArg::new(
                "issue",
                radix_codegen_shared::tensor_lift_gate::MATRIX_ISSUE,
            ),
            DiagnosticArg::new("op", label),
            DiagnosticArg::new("target", "go"),
        ],
    )
}

/// Emit an integer lane as the runtime's exact sign-magnitude carrier.
fn write_matrix_exact_operand(
    codegen: &GoCodegen<'_>,
    operand_ty: Option<radix_types::TypeId>,
    fallback: exact::IntShape,
    operand: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = operand_ty
        .and_then(|ty| exact::shape_of_type_id(codegen, ty))
        .unwrap_or(fallback);
    if shape.signed() {
        writer.write(&codegen.rt_helper(&EXACT_I)?);
        writer.write("(int64(");
        writer.write(operand);
        writer.write("))");
    } else {
        writer.write(&codegen.rt_helper(&EXACT_U)?);
        writer.write("(uint64(");
        writer.write(operand);
        writer.write("))");
    }
    Ok(())
}

/// Leave an exact matrix-cell result through the result element's policy.
fn write_matrix_exact_store(
    codegen: &GoCodegen<'_>,
    shape: exact::IntShape,
    exact_value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(shape.go_type());
    match shape.policy {
        exact::Policy::Trapping => {
            let store = codegen.rt_store_helper(&EXACT_STORE, &exact::carrier_exit_site())?;
            writer.write(&format!("({store}[{}](", shape.sized_go_type()));
            exact_value(writer)?;
            writer.write(", \"collection element\"))");
        }
        exact::Policy::Wrapping => {
            let wrap = codegen.rt_store_helper(&EXACT_WRAP, &exact::carrier_exit_site())?;
            writer.write(&format!("({wrap}("));
            exact_value(writer)?;
            writer.write("))");
        }
        exact::Policy::Saturating if shape.signed() => {
            let clamp = codegen.rt_store_helper(&EXACT_CLAMP_I, &exact::carrier_exit_site())?;
            let (lo, hi) = shape.signed_bounds();
            writer.write(&format!("({clamp}("));
            exact_value(writer)?;
            writer.write(&format!(", {lo}, {hi}))"));
        }
        exact::Policy::Saturating => {
            let clamp = codegen.rt_store_helper(&EXACT_CLAMP_U, &exact::carrier_exit_site())?;
            writer.write(&format!("({clamp}("));
            exact_value(writer)?;
            writer.write(&format!(", {}))", shape.unsigned_max()));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct MatrixCellOperands<'a> {
    lhs_ty: Option<radix_types::TypeId>,
    rhs_ty: Option<radix_types::TypeId>,
    rhs_integer: bool,
    lhs: &'a str,
    rhs: &'a str,
}

/// One matrix cell operation: integer arithmetic runs in the exact carrier and
/// stores once under the result element policy; float arithmetic rounds at the
/// result width. Operands are already bound/evaluated and retain source order.
fn write_matrix_binary_cell(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    result_ty: radix_types::TypeId,
    operands: MatrixCellOperands<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let MatrixCellOperands {
        lhs_ty,
        rhs_ty,
        rhs_integer,
        lhs,
        rhs,
    } = operands;
    let result_go = types::type_to_go(codegen, result_ty)?;
    let result_shape = exact::shape_of_type_id(codegen, result_ty);
    let lhs_int = lhs_ty.and_then(|ty| exact::shape_of_type_id(codegen, ty));
    let rhs_int = rhs_ty.and_then(|ty| exact::shape_of_type_id(codegen, ty));
    // Integer true division computes in float, but a zero integer divisor is
    // the runner's division trap, never an IEEE infinity.
    if matches!(op, HirBinOp::TrueDiv) && lhs_int.is_some() && (rhs_int.is_some() || rhs_integer) {
        let trap = crate::trap_form::fail(codegen, "integer division failed");
        writer.write(&format!(
            "func() {result_go} {{ if {rhs} == 0 {{ {trap} }}; return {result_go}(float64({lhs}) / float64({rhs})) }}()"
        ));
        return Ok(());
    }
    if let (Some(shape), Some(left_shape), Some(right_shape)) = (result_shape, lhs_int, rhs_int) {
        let helper = match op {
            HirBinOp::Add => &EXACT_ADD,
            HirBinOp::Sub => &EXACT_SUB,
            HirBinOp::Mul | HirBinOp::Hadamard => &EXACT_MUL,
            HirBinOp::Div | HirBinOp::HadamardDiv => &EXACT_DIV,
            HirBinOp::Mod => &EXACT_MOD,
            _ => return Ok(()),
        };
        write_matrix_exact_store(
            codegen,
            shape,
            |writer| {
                writer.write(&codegen.rt_helper(helper)?);
                writer.write("(");
                write_matrix_exact_operand(codegen, lhs_ty, left_shape, lhs, writer)?;
                writer.write(", ");
                write_matrix_exact_operand(codegen, rhs_ty, right_shape, rhs, writer)?;
                writer.write(")");
                Ok(())
            },
            writer,
        )?;
        return Ok(());
    }

    let float_result = matches!(
        normalize_receiver_type(codegen.types.get(result_ty), codegen.types),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(..)
    );
    if float_result {
        if matches!(op, HirBinOp::TrueDiv) && lhs_int.is_some() && rhs_int.is_some() {
            let trap = crate::trap_form::fail(codegen, "integer division failed");
            writer.write(&format!(
                "func() {result_go} {{ if {rhs} == 0 {{ {trap} }}; return {result_go}({result_go}({lhs}) / {result_go}({rhs})) }}()"
            ));
            return Ok(());
        }
        if matches!(op, HirBinOp::Mod) {
            let helper = if result_go == "float32" {
                "FloorMod32"
            } else {
                "FloorMod64"
            };
            writer.write(&format!(
                "rt.{helper}({result_go}({lhs}), {result_go}({rhs}))"
            ));
            return Ok(());
        }
        let glyph = match op {
            HirBinOp::Add => "+",
            HirBinOp::Sub => "-",
            HirBinOp::Mul | HirBinOp::Hadamard => "*",
            HirBinOp::Div | HirBinOp::TrueDiv | HirBinOp::HadamardDiv => "/",
            _ => return Ok(()),
        };
        writer.write(&format!("({result_go}({lhs}) {glyph} {result_go}({rhs}))"));
        return Ok(());
    }
    // Upstream type checking rules out the remaining non-numeric combinations.
    writer.write(&format!(
        "({result_go}({lhs}) {} {result_go}({rhs}))",
        match op {
            HirBinOp::Add => "+",
            HirBinOp::Sub => "-",
            HirBinOp::Mul | HirBinOp::Hadamard => "*",
            HirBinOp::Div | HirBinOp::TrueDiv | HirBinOp::HadamardDiv => "/",
            HirBinOp::Mod => "%",
            _ => "+",
        }
    ));
    Ok(())
}

fn write_matrix_neg_cell(
    codegen: &GoCodegen<'_>,
    result_ty: radix_types::TypeId,
    source_ty: Option<radix_types::TypeId>,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_go = types::type_to_go(codegen, result_ty)?;
    if let (Some(shape), Some(source_shape)) = (
        exact::shape_of_type_id(codegen, result_ty),
        source_ty.and_then(|ty| exact::shape_of_type_id(codegen, ty)),
    ) {
        write_matrix_exact_store(
            codegen,
            shape,
            |writer| {
                writer.write(&codegen.rt_helper(&EXACT_NEG)?);
                writer.write("(");
                write_matrix_exact_operand(codegen, source_ty, source_shape, value, writer)?;
                writer.write(")");
                Ok(())
            },
            writer,
        )?;
    } else {
        writer.write(&format!("(-{result_go}({value}))"));
    }
    Ok(())
}

struct MatrixProductSum<'a> {
    result_ty: radix_types::TypeId,
    lhs_ty: radix_types::TypeId,
    rhs_ty: radix_types::TypeId,
    lhs: &'a str,
    rhs: &'a str,
    limit: &'a str,
    output: &'a str,
}

fn write_matrix_product_sum(
    codegen: &GoCodegen<'_>,
    sum: MatrixProductSum<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let MatrixProductSum {
        result_ty,
        lhs_ty,
        rhs_ty,
        lhs,
        rhs,
        limit,
        output,
    } = sum;
    let result_go = types::type_to_go(codegen, result_ty)?;
    if let Some(shape) = exact::shape_of_type_id(codegen, result_ty) {
        writer.write("var faberSum rt.ExactX; for k := 0; k < ");
        writer.write(limit);
        writer.write("; k++ { faberSum = ");
        writer.write(&codegen.rt_helper(&EXACT_ADD)?);
        writer.write("(faberSum, ");
        writer.write(&codegen.rt_helper(&EXACT_MUL)?);
        writer.write("(");
        write_matrix_exact_operand(codegen, Some(lhs_ty), shape, lhs, writer)?;
        writer.write(", ");
        write_matrix_exact_operand(codegen, Some(rhs_ty), shape, rhs, writer)?;
        writer.write(")) }; ");
        writer.write(output);
        writer.write(" = ");
        write_matrix_exact_store(
            codegen,
            shape,
            |writer| {
                writer.write("faberSum");
                Ok(())
            },
            writer,
        )?;
    } else {
        writer.write("var faberSum ");
        writer.write(&result_go);
        writer.write("; for k := 0; k < ");
        writer.write(limit);
        writer.write("; k++ { faberProduct := ");
        write_matrix_binary_cell(
            codegen,
            HirBinOp::Mul,
            result_ty,
            MatrixCellOperands {
                lhs_ty: Some(lhs_ty),
                rhs_ty: Some(rhs_ty),
                rhs_integer: false,
                lhs,
                rhs,
            },
            writer,
        )?;
        writer.write("; faberSum = ");
        write_matrix_binary_cell(
            codegen,
            HirBinOp::Add,
            result_ty,
            MatrixCellOperands {
                lhs_ty: Some(result_ty),
                rhs_ty: Some(result_ty),
                rhs_integer: false,
                lhs: "faberSum",
                rhs: "faberProduct",
            },
            writer,
        )?;
        writer.write(" }; ");
        writer.write(output);
        writer.write(" = faberSum");
    }
    Ok(())
}

fn emit_matrix_binary(
    codegen: &GoCodegen<'_>,
    expr_ty: Option<radix_types::TypeId>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let left_element = matrix_element(codegen, lhs.ty);
    let right_element = matrix_element(codegen, rhs.ty);
    if left_element.is_none() && right_element.is_none() {
        return Ok(false);
    }
    let Some(result_ty) = expr_ty else {
        return Ok(false);
    };
    let Some(result_element) = matrix_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let pair = left_element.is_some() && right_element.is_some();
    let spelling = op.glyph_spelling().unwrap_or("?");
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
    ) {
        return Err(matrix_lift_error(spelling, pair, false));
    }
    let allowed = match op {
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::TrueDiv => true,
        HirBinOp::Hadamard | HirBinOp::HadamardDiv => pair,
        HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod => !pair,
        _ => false,
    };
    if !allowed {
        return Err(matrix_lift_error(spelling, pair, false));
    }
    let result_go = types::type_to_go(codegen, result_ty)?;
    let result_element_go = types::type_to_go(codegen, result_element)?;
    let matrix_on_left = left_element.is_some();
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { faberLeft := ");
    if matrix_on_left {
        generate_expr(codegen, lhs, writer)?;
    } else if let Some(ty) = lhs.ty {
        generate_expr_for_go_type(codegen, lhs, ty, writer)?;
    } else {
        generate_expr_for_go_type(codegen, lhs, result_element, writer)?;
    }
    writer.write("; faberRight := ");
    if right_element.is_some() {
        generate_expr(codegen, rhs, writer)?;
    } else if let Some(ty) = rhs.ty {
        generate_expr_for_go_type(codegen, rhs, ty, writer)?;
    } else {
        generate_expr_for_go_type(codegen, rhs, result_element, writer)?;
    }
    writer.write("; ");
    if pair {
        writer
            .write("if faberLeft.Rows != faberRight.Rows || faberLeft.Cols != faberRight.Cols { ");
        writer.write(&crate::trap_form::fail(
            codegen,
            "matrix elementwise arithmetic requires equal shapes",
        ));
        writer.write(" }; ");
    }
    writer.write("faberOut := ");
    writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
    writer.write("[");
    writer.write(&result_element_go);
    writer.write("]( ");
    if matrix_on_left {
        writer.write("faberLeft.Rows, faberLeft.Cols");
    } else {
        writer.write("faberRight.Rows, faberRight.Cols");
    }
    writer.write("); for i := range faberOut.Data { faberOut.Data[i] = ");
    let (left_ty, left_value, right_ty, right_value) = if matrix_on_left {
        (
            left_element,
            "faberLeft.Data[i]",
            if right_element.is_some() {
                right_element
            } else {
                rhs.ty
            },
            if right_element.is_some() {
                "faberRight.Data[i]"
            } else {
                "faberRight"
            },
        )
    } else {
        (lhs.ty, "faberLeft", right_element, "faberRight.Data[i]")
    };
    let rhs_integer = match right_element {
        Some(element) => exact::shape_of_type_id(codegen, element).is_some(),
        None => exact::is_int_operand(codegen, rhs),
    };
    let store_element = if pair && matches!(op, HirBinOp::Add | HirBinOp::Sub | HirBinOp::Hadamard)
    {
        left_element.unwrap_or(result_element)
    } else {
        result_element
    };
    if store_element != result_element {
        writer.write(&result_element_go);
        writer.write("(");
    }
    write_matrix_binary_cell(
        codegen,
        op,
        store_element,
        MatrixCellOperands {
            lhs_ty: left_ty,
            rhs_ty: right_ty,
            rhs_integer,
            lhs: left_value,
            rhs: right_value,
        },
        writer,
    )?;
    if store_element != result_element {
        writer.write(")");
    }
    writer.write(" }; return faberOut }()");
    Ok(true)
}

fn emit_matrix_neg(
    codegen: &GoCodegen<'_>,
    expr_ty: Option<radix_types::TypeId>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_element) = matrix_element(codegen, operand.ty) else {
        return Ok(false);
    };
    let Some(result_ty) = expr_ty else {
        return Ok(false);
    };
    let Some(result_element) = matrix_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { faberMatrix := ");
    generate_expr(codegen, operand, writer)?;
    writer.write("; faberOut := ");
    writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
    writer.write("[");
    writer.write(&element_go);
    writer.write("](faberMatrix.Rows, faberMatrix.Cols); for i, faberValue := range faberMatrix.Data { faberOut.Data[i] = ");
    write_matrix_neg_cell(
        codegen,
        result_element,
        Some(source_element),
        "faberValue",
        writer,
    )?;
    writer.write(" }; return faberOut }()");
    Ok(true)
}

fn emit_matrix_dot(
    codegen: &GoCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let left_matrix = matrix_element(codegen, lhs.ty);
    let right_matrix = matrix_element(codegen, rhs.ty);
    let left_vector = vector_element(codegen, lhs.ty);
    let right_vector = vector_element(codegen, rhs.ty);
    if left_matrix.is_none() && right_matrix.is_none() {
        return Ok(false);
    }
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let result_element = match normalize_receiver_type(codegen.types.get(result_ty), codegen.types)
    {
        Type::Matrix(element, _) | Type::Vector(element, _) => *element,
        _ => return Ok(false),
    };
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    if let (Some(left_element), Some(right_element)) = (left_matrix, right_matrix) {
        writer.write("func() ");
        writer.write(&result_go);
        writer.write(" { faberLeft := ");
        generate_expr(codegen, lhs, writer)?;
        writer.write("; faberRight := ");
        generate_expr(codegen, rhs, writer)?;
        writer.write("; if faberLeft.Cols != faberRight.Rows { ");
        writer.write(&crate::trap_form::fail(
            codegen,
            "matrix matmul requires compatible shapes",
        ));
        writer.write(" }; faberOut := ");
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
        writer.write("[");
        writer.write(&element_go);
        writer.write("](faberLeft.Rows, faberRight.Cols); for row := 0; row < faberLeft.Rows; row++ { for col := 0; col < faberRight.Cols; col++ { ");
        write_matrix_product_sum(
            codegen,
            MatrixProductSum {
                result_ty: result_element,
                lhs_ty: left_element,
                rhs_ty: right_element,
                lhs: "faberLeft.Data[row*faberLeft.Cols+k]",
                rhs: "faberRight.Data[k*faberRight.Cols+col]",
                limit: "faberLeft.Cols",
                output: "faberOut.Data[row*faberOut.Cols+col]",
            },
            writer,
        )?;
        writer.write(" } }; return faberOut }()");
        return Ok(true);
    }
    if let (Some(matrix_element), Some(vector_element)) = (left_matrix, right_vector) {
        writer.write("func() ");
        writer.write(&result_go);
        writer.write(" { faberMatrix := ");
        generate_expr(codegen, lhs, writer)?;
        writer.write("; faberVector := ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(
            "; faberData := faberVector.AdLista(); if len(faberData) != faberMatrix.Cols { ",
        );
        writer.write(&crate::trap_form::fail(
            codegen,
            "matrix apply requires vector width to match matrix columns",
        ));
        writer.write(" }; faberOut := make([]");
        writer.write(&element_go);
        writer.write(", faberMatrix.Rows); for row := 0; row < faberMatrix.Rows; row++ { ");
        write_matrix_product_sum(
            codegen,
            MatrixProductSum {
                result_ty: result_element,
                lhs_ty: matrix_element,
                rhs_ty: vector_element,
                lhs: "faberMatrix.Data[row*faberMatrix.Cols+k]",
                rhs: "faberData[k]",
                limit: "faberMatrix.Cols",
                output: "faberOut[row]",
            },
            writer,
        )?;
        writer.write(" }; return ");
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::VECTOR_FROM_LIST)?);
        writer.write("[");
        writer.write(&element_go);
        writer.write("](faberOut, faberMatrix.Rows) }()");
        return Ok(true);
    }
    if let (Some(vector_element), Some(matrix_element)) = (left_vector, right_matrix) {
        writer.write("func() ");
        writer.write(&result_go);
        writer.write(" { faberVector := ");
        generate_expr(codegen, lhs, writer)?;
        writer.write("; faberMatrix := ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(
            "; faberData := faberVector.AdLista(); if len(faberData) != faberMatrix.Rows { ",
        );
        writer.write(&crate::trap_form::fail(
            codegen,
            "vector⋅matrix requires vector width to match matrix rows",
        ));
        writer.write(" }; faberOut := make([]");
        writer.write(&element_go);
        writer.write(", faberMatrix.Cols); for col := 0; col < faberMatrix.Cols; col++ { ");
        write_matrix_product_sum(
            codegen,
            MatrixProductSum {
                result_ty: result_element,
                lhs_ty: vector_element,
                rhs_ty: matrix_element,
                lhs: "faberData[k]",
                rhs: "faberMatrix.Data[k*faberMatrix.Cols+col]",
                limit: "faberMatrix.Rows",
                output: "faberOut[col]",
            },
            writer,
        )?;
        writer.write(" }; return ");
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::VECTOR_FROM_LIST)?);
        writer.write("[");
        writer.write(&element_go);
        writer.write("](faberOut, faberMatrix.Cols) }()");
        return Ok(true);
    }
    Ok(false)
}

fn emit_matrix_extremum(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    peer: &HirExpression,
    maximum: bool,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matrix_element(codegen, receiver.ty).is_none() {
        return Ok(false);
    }
    let peer_element = matrix_element(codegen, peer.ty);
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Some(result_element) = matrix_element(codegen, Some(result_ty)) else {
        return Ok(false);
    };
    let result_go = types::type_to_go(codegen, result_ty)?;
    let element_go = types::type_to_go(codegen, result_element)?;
    writer.write("func() ");
    writer.write(&result_go);
    writer.write(" { faberLeft := ");
    generate_expr(codegen, receiver, writer)?;
    writer.write("; faberRight := ");
    if let Some(ty) = peer.ty {
        generate_expr_for_go_type(codegen, peer, ty, writer)?;
    } else {
        generate_expr_for_go_type(codegen, peer, result_element, writer)?;
    }
    writer.write("; ");
    if peer_element.is_some() {
        writer
            .write("if faberLeft.Rows != faberRight.Rows || faberLeft.Cols != faberRight.Cols { ");
        writer.write(&crate::trap_form::fail(
            codegen,
            "matrix elementwise arithmetic requires equal shapes",
        ));
        writer.write(" }; ");
    }
    writer.write("faberOut := ");
    writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
    writer.write("[");
    writer.write(&element_go);
    writer.write("](faberLeft.Rows, faberLeft.Cols); for i := range faberOut.Data { left := ");
    writer.write(&format!(
        "{element_go}(faberLeft.Data[i]); right := {element_go}("
    ));
    writer.write(if peer_element.is_some() {
        "faberRight.Data[i]"
    } else {
        "faberRight"
    });
    writer.write("); if ");
    writer.write(if maximum {
        "left < right"
    } else {
        "left > right"
    });
    writer.write(
        " { faberOut.Data[i] = right } else { faberOut.Data[i] = left } }; return faberOut }()",
    );
    Ok(true)
}

/// Matrix-specific method twins used by the Go emitter before generic method dispatch.
pub(super) fn try_generate_matrix_method(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method: &str,
    args: &[radix_hir::HirCallArg],
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let id = super::method_intrinsic(method);
    if args.is_empty() {
        return match id {
            Some(radix_intrinsics::IntrinsicId::Transpose) => {
                emit_matrix_transpose(codegen, receiver, result_ty, writer)
            }
            Some(radix_intrinsics::IntrinsicId::Invert) => {
                emit_matrix_inverse(codegen, receiver, result_ty, writer)
            }
            _ => Ok(false),
        };
    }
    let Some(peer) = args.first().map(|arg| &arg.expr) else {
        return Ok(false);
    };
    // `added` is the English surface spelling of the catalog's `addita`; a
    // snapshot that still carries the English name keeps the same lowering.
    if args.len() == 1 && (id == Some(radix_intrinsics::IntrinsicId::Added) || method == "added") {
        return emit_matrix_binary(codegen, result_ty, HirBinOp::Add, receiver, peer, writer);
    }
    match (id, args.len()) {
        (Some(radix_intrinsics::IntrinsicId::Matmul | radix_intrinsics::IntrinsicId::Apply), 1) => {
            emit_matrix_dot(codegen, result_ty, receiver, peer, writer)
        }
        (
            Some(radix_intrinsics::IntrinsicId::Maximum | radix_intrinsics::IntrinsicId::Minimum),
            1,
        ) => emit_matrix_extremum(
            codegen,
            receiver,
            peer,
            id == Some(radix_intrinsics::IntrinsicId::Maximum),
            result_ty,
            writer,
        ),
        _ => Ok(false),
    }
}

/// The dynamic axis-mean rewrite divides two grouped reductions after both
/// have been lifted to the float result carrier.
fn try_generate_dynamic_axis_mean_division(
    codegen: &GoCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if op != HirBinOp::HadamardDiv
        || !matches!(
            &lhs.kind,
            HirExpressionKind::Reduction { group: Some(_), .. }
        )
        || !matches!(
            &rhs.kind,
            HirExpressionKind::Reduction { group: Some(_), .. }
        )
    {
        return Ok(false);
    }
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Type::Tensor(result_element, _) =
        normalize_receiver_type(codegen.types.get(result_ty), codegen.types)
    else {
        return Ok(false);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(*result_element), codegen.types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        return Ok(false);
    }
    let Some(Shaped::Tensor(_)) = shaped_family(codegen, lhs.ty) else {
        return Ok(false);
    };
    let Some(Shaped::Tensor(_)) = shaped_family(codegen, rhs.ty) else {
        return Ok(false);
    };
    generate_tensor_as_element(codegen, lhs, *result_element, writer)?;
    writer.write(".Divisa(");
    generate_tensor_as_element(codegen, rhs, *result_element, writer)?;
    writer.write(")");
    Ok(true)
}

/// The Go emitter owns the shaped-carrier arithmetic rows and refuses every
/// register form that does not have a corresponding lowering here.
pub(super) fn try_generate_shaped_arithmetic(
    codegen: &GoCodegen<'_>,
    result_ty: Option<radix_types::TypeId>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(op, HirBinOp::Coalesce) {
        return Ok(false);
    }
    if (vector_element(codegen, lhs.ty).is_some() || vector_element(codegen, rhs.ty).is_some())
        && try_generate_vector_whole_equality(codegen, op, lhs, rhs, writer)?
    {
        return Ok(true);
    }
    let left_matrix = matrix_element(codegen, lhs.ty);
    let right_matrix = matrix_element(codegen, rhs.ty);
    if (left_matrix.is_some() || right_matrix.is_some())
        && matches!(
            op,
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
        )
        && emit_matrix_equality(codegen, op, lhs, rhs, writer)?
    {
        return Ok(true);
    }
    if left_matrix.is_some() || right_matrix.is_some() {
        if matches!(op, HirBinOp::Dot) {
            if emit_matrix_dot(codegen, result_ty, lhs, rhs, writer)? {
                return Ok(true);
            }
            return Err(matrix_lift_error(
                "⋅",
                left_matrix.is_some() && right_matrix.is_some(),
                false,
            ));
        }
        return emit_matrix_binary(codegen, result_ty, op, lhs, rhs, writer);
    }

    if try_generate_dynamic_axis_mean_division(codegen, result_ty, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    reject_unlowered_tensor_binary(codegen, op, lhs, rhs)?;
    if try_generate_tensor_logic(codegen, result_ty, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    if try_generate_vector_comparison_logic(codegen, result_ty, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    reject_unlowered_register_binary(codegen, op, lhs, rhs)?;

    if let (Some(Shaped::Vector(left_element)), Some(Shaped::Vector(right_element))) = (
        shaped_family(codegen, lhs.ty),
        shaped_family(codegen, rhs.ty),
    ) && matches!(op, HirBinOp::TensorProduct)
    {
        let Some(result_ty) = result_ty else {
            return Ok(false);
        };
        let Some(result_element) = matrix_element(codegen, Some(result_ty)) else {
            return Ok(false);
        };
        let result_go = types::type_to_go(codegen, result_ty)?;
        let element_go = types::type_to_go(codegen, result_element)?;
        writer.write("func() ");
        writer.write(&result_go);
        writer.write(" { faberLeft := ");
        generate_expr(codegen, lhs, writer)?;
        writer.write("; faberRight := ");
        generate_expr(codegen, rhs, writer)?;
        writer.write("; faberLeftData := faberLeft.AdLista(); faberRightData := faberRight.AdLista(); faberOut := ");
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::MATRIX_NEW)?);
        writer.write("[");
        writer.write(&element_go);
        writer.write("](len(faberLeftData), len(faberRightData)); for row := range faberLeftData { for col := range faberRightData { faberOut.Data[row*faberOut.Cols+col] = ");
        write_matrix_binary_cell(
            codegen,
            HirBinOp::Mul,
            result_element,
            MatrixCellOperands {
                lhs_ty: Some(left_element),
                rhs_ty: Some(right_element),
                rhs_integer: false,
                lhs: "faberLeftData[row]",
                rhs: "faberRightData[col]",
            },
            writer,
        )?;
        writer.write(" } }; return faberOut }()");
        return Ok(true);
    }

    // The vector glyph products first: dot, Hadamard, cross, and outer
    // products dispatch to their carrier-specific implementations above.
    if let (Some(Shaped::Vector(_)), Some(Shaped::Vector(_))) = (
        shaped_family(codegen, lhs.ty),
        shaped_family(codegen, rhs.ty),
    ) {
        let glyph = match op {
            HirBinOp::Dot => Some("Productum"),
            HirBinOp::Hadamard => Some("Multiplicata"),
            HirBinOp::Cross => Some("Transversum"),
            _ => None,
        };
        if let Some(name) = glyph {
            generate_expr(codegen, lhs, writer)?;
            writer.write(".");
            writer.write(name);
            writer.write("(");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            return Ok(true);
        }
    }
    // Tensor inner product (`·`): rank-2 through rank-4 contraction via `.Matmul`.
    if let (Some(Shaped::Tensor(left_element)), Some(Shaped::Tensor(right_element))) = (
        shaped_family(codegen, lhs.ty),
        shaped_family(codegen, rhs.ty),
    ) && matches!(op, HirBinOp::Dot)
    {
        let result_element = match result_ty.map(|ty| shaped_family(codegen, Some(ty))) {
            Some(Some(Shaped::Tensor(element))) => Some(element),
            _ => None,
        };
        writer.write("(");
        if let Some(result) = result_element
            && left_element != result
        {
            generate_tensor_as_element_inner(codegen, lhs, result, true, writer)?;
        } else {
            generate_expr(codegen, lhs, writer)?;
        }
        writer.write(").Matmul(");
        if let Some(result) = result_element
            && right_element != result
        {
            generate_tensor_as_element_inner(codegen, rhs, result, true, writer)?;
        } else {
            generate_expr(codegen, rhs, writer)?;
        }
        writer.write(")");
        return Ok(true);
    }
    // Whole-tensor equality first: both operands are tensors.
    if matches!(
        op,
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
    ) && shaped_family(codegen, lhs.ty).is_some()
        && shaped_family(codegen, rhs.ty).is_some()
    {
        let negated = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
        if negated {
            writer.write("!(");
        }
        generate_expr(codegen, lhs, writer)?;
        writer.write(".Aequa(");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
        if negated {
            writer.write(")");
        }
        return Ok(true);
    }
    // The lane-wise tensor tests: comparisons, the fuzzy pair, and the
    // remainder. Each produces a fresh carrier; the bool tests return
    // `TensorTensor[bool]`.
    if shaped_family(codegen, lhs.ty).is_some() {
        let lane_test = match op {
            HirBinOp::Lt => Some("Minora"),
            HirBinOp::Gt => Some("Maiora"),
            HirBinOp::LtEq => Some("MinoraAequa"),
            HirBinOp::GtEq => Some("MaioraAequa"),
            // `≅ ≇` are the per-lane fuzzy tests; the plain `==` of the
            // widened lanes keeps a NaN lane false against itself, the
            // runner's lifted rows.
            HirBinOp::ApproxEq => Some("FuzzyAequa"),
            HirBinOp::ApproxNotEq => Some("FuzzyNotAequa"),
            HirBinOp::Mod => Some("Modula"),
            _ => None,
        };
        if let Some(name) = lane_test {
            let left_is_shaped = shaped_family(codegen, lhs.ty).is_some();
            let right_is_shaped = shaped_family(codegen, rhs.ty).is_some();
            if left_is_shaped != right_is_shaped && !matches!(op, HirBinOp::Mod) {
                // A scalar peer rides the broadcast. A scalar on the left
                // reads the reversed comparator (`scalar < v` is
                // `v.Maiora(reple)`); a shaped left keeps its own comparator.
                // `≅ ≇` are symmetric.
                let swapped = match name {
                    "Minora" => "Maiora",
                    "Maiora" => "Minora",
                    "MinoraAequa" => "MaioraAequa",
                    "MaioraAequa" => "MinoraAequa",
                    other => other,
                };
                let comparator = if left_is_shaped { name } else { swapped };
                let shaped_expr = if left_is_shaped { lhs } else { rhs };
                let scalar = if left_is_shaped { rhs } else { lhs };
                let Some(Shaped::Tensor(element)) = shaped_family(codegen, shaped_expr.ty) else {
                    return Ok(false);
                };
                let element_go = types::type_to_go(codegen, element)?;
                generate_expr(codegen, shaped_expr, writer)?;
                writer.write(".");
                writer.write(comparator);
                writer.write("(rt.TensorTensor[");
                writer.write(&element_go);
                writer.write("]{}.Crea(");
                write_broadcast_scalar(codegen, scalar, element, writer)?;
                writer.write(", ");
                generate_magnitudes_of(codegen, shaped_expr, writer)?;
                writer.write("))");
                return Ok(true);
            }
            if matches!(op, HirBinOp::Mod) && shaped_family(codegen, rhs.ty).is_none() {
                // A scalar divisor rides the carrier broadcast. A tensor
                // receiver widens to the join element (the store narrows); a
                // vector receiver computes in its own lanes, and the result
                // carrier (the join) checks every lane against the declared
                // width — the store law — before it exists.
                let join_element = match result_ty.map(|ty| shaped_family(codegen, Some(ty))) {
                    Some(Some(Shaped::Tensor(element))) => Some(element),
                    Some(Some(Shaped::Vector(element))) => Some(element),
                    _ => None,
                };
                let receiver_widened = match (shaped_family(codegen, lhs.ty), join_element) {
                    (Some(Shaped::Tensor(element)), Some(result)) if element != result => {
                        generate_tensor_as_element(codegen, lhs, result, writer)?;
                        true
                    }
                    _ => false,
                };
                let compute_element = match shaped_family(codegen, lhs.ty) {
                    Some(Shaped::Tensor(element)) => join_element.unwrap_or(element),
                    Some(Shaped::Vector(element)) => element,
                    _ => return Ok(false),
                };
                let lane_element = match shaped_family(codegen, lhs.ty) {
                    Some(Shaped::Vector(_)) => join_element,
                    _ => None,
                };
                let emit_mod = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
                    let element_go = types::type_to_go(codegen, compute_element)?;
                    if !receiver_widened {
                        generate_expr(codegen, lhs, writer)?;
                    }
                    match shaped_family(codegen, lhs.ty) {
                        Some(Shaped::Tensor(_)) => {
                            writer.write(".Modula(rt.TensorTensor[");
                            writer.write(&element_go);
                            writer.write("]{}.Crea(");
                            write_broadcast_scalar(codegen, rhs, compute_element, writer)?;
                            writer.write(", ");
                            generate_magnitudes_of(codegen, lhs, writer)?;
                            writer.write("))");
                        }
                        _ => {
                            writer.write(".Modula(rt.VectorReple[");
                            writer.write(&element_go);
                            writer.write("](");
                            write_broadcast_scalar(codegen, rhs, compute_element, writer)?;
                            writer.write(", ");
                            generate_longitudo_of(codegen, lhs, writer)?;
                            writer.write("))");
                        }
                    }
                    Ok(())
                };
                if let Some(lane) = lane_element {
                    write_vector_lane_checked(
                        codegen,
                        lane,
                        compute_element,
                        true,
                        emit_mod,
                        writer,
                    )?;
                } else {
                    emit_mod(writer)?;
                }
                return Ok(true);
            }
            generate_expr(codegen, lhs, writer)?;
            writer.write(".");
            writer.write(name);
            writer.write("(");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            return Ok(true);
        }
    }
    let method = match op {
        HirBinOp::Mul | HirBinOp::Hadamard => "Multiplicata",
        HirBinOp::Add => "Addita",
        HirBinOp::Sub => "Subtracta",
        HirBinOp::Div | HirBinOp::TrueDiv => "Divisa",
        _ => return Ok(false),
    };
    let (left, right) = (
        shaped_family(codegen, lhs.ty),
        shaped_family(codegen, rhs.ty),
    );
    if let (Some(left), Some(right)) = (left, right) {
        let same_family = matches!(
            (left, right),
            (Shaped::Tensor(_), Shaped::Tensor(_)) | (Shaped::Vector(_), Shaped::Vector(_))
        );
        if !same_family {
            return Ok(false);
        }
        // The arithmetic happens in the exact ether, so the carriers widen to
        // the result's element before the lane kernel (mixed-width pair, the
        // range rule): the checker pairs the shapes, the store narrows. A
        // vector's declared lane width survives the join: the widened lanes
        // each check the fit before the result exists.
        let result_element = match result_ty.map(|ty| shaped_family(codegen, Some(ty))) {
            Some(Some(Shaped::Tensor(element))) | Some(Some(Shaped::Vector(element))) => {
                Some(element)
            }
            _ => None,
        };
        let lane_element = match (left, result_element) {
            (Shaped::Vector(lane), Some(result)) if lane != result => Some(lane),
            _ => None,
        };
        let checked_divisor = matches!(op, HirBinOp::TrueDiv)
            && result_element.is_some()
            && matches!(
                right,
                Shaped::Tensor(element) | Shaped::Vector(element)
                    if exact::shape_of_type_id(codegen, element).is_some()
            );
        let emit_pair = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
            // WHY: an axis-reduction value may be an IIFE; Go requires its
            // result parenthesized before method selection.
            writer.write("(");
            let widened_lhs = match (left, result_element) {
                (Shaped::Tensor(element), Some(result)) if element != result => {
                    generate_tensor_as_element(codegen, lhs, result, writer)?;
                    true
                }
                (Shaped::Vector(lane), Some(result)) if lane != result => {
                    generate_vector_as_element(codegen, lhs, result, writer)?;
                    true
                }
                _ => false,
            };
            if !widened_lhs {
                generate_expr(codegen, lhs, writer)?;
            }
            writer.write(").");
            writer.write(method);
            writer.write("(");
            let emit_right = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
                match (right, result_element) {
                    (Shaped::Tensor(element), Some(result)) if element != result => {
                        generate_tensor_as_element(codegen, rhs, result, writer)?
                    }
                    (Shaped::Vector(lane), Some(result)) if lane != result => {
                        generate_vector_as_element(codegen, rhs, result, writer)?
                    }
                    _ => generate_expr(codegen, rhs, writer)?,
                }
                Ok(())
            };
            if checked_divisor {
                let result_ty = result_ty.ok_or_else(|| {
                    CodegenError::not_yet(
                        "integer true division needs a result carrier on the go target",
                        Vec::new(),
                    )
                })?;
                let mut rhs_scratch = CodeWriter::new();
                emit_right(&mut rhs_scratch)?;
                let rhs_text = rhs_scratch.finish();
                writer.write(&checked_shaped_divisor_text(
                    codegen, result_ty, right, &rhs_text,
                )?);
            } else {
                emit_right(writer)?;
            }
            writer.write(")");
            Ok(())
        };
        if let (Some(lane), Some(carrier)) = (lane_element, result_element) {
            write_vector_lane_checked(codegen, lane, carrier, false, emit_pair, writer)?;
        } else {
            emit_pair(writer)?;
        }
        return Ok(true);
    }
    // A scalar lift broadcasts the scalar into the carrier's shape: a tensor
    // through `Crea`, a vector through `VectorReple`. The shaped operand
    // widens to the result's element first (the exact ether computes wider;
    // the store narrows).
    let (shaped, scalar, scalar_first, shaped_expr) = match (left, right) {
        (Some(family), None) => (family, rhs, false, lhs),
        (None, Some(family)) => (family, lhs, true, rhs),
        _ => return Ok(false),
    };
    let result_element = match result_ty.map(|ty| shaped_family(codegen, Some(ty))) {
        Some(Some(Shaped::Tensor(element))) | Some(Some(Shaped::Vector(element))) => Some(element),
        _ => None,
    };
    // The shaped operand spells once into scratch: a widening shell or the
    // expression itself, so either operand order reads it from position.
    let mut shaped_scratch = CodeWriter::new();
    match (shaped, result_element) {
        (Shaped::Tensor(element), Some(result)) if element != result => {
            generate_tensor_as_element(codegen, shaped_expr, result, &mut shaped_scratch)?;
        }
        (Shaped::Vector(lane), Some(result)) if lane != result => {
            // The join carrier computes wider; a vector pair checks the
            // declared lanes (the scalar path never does).
            generate_vector_as_element(codegen, shaped_expr, result, &mut shaped_scratch)?;
        }
        _ => {
            generate_expr(codegen, shaped_expr, &mut shaped_scratch)?;
        }
    };
    let shaped_text = shaped_scratch.finish();
    let shaped_text = if scalar_first
        && matches!(op, HirBinOp::TrueDiv)
        && matches!(
            shaped,
            Shaped::Tensor(element) | Shaped::Vector(element)
                if exact::shape_of_type_id(codegen, element).is_some()
        ) {
        match result_ty {
            Some(result_ty) => {
                checked_shaped_divisor_text(codegen, result_ty, shaped, &shaped_text)?
            }
            None => shaped_text,
        }
    } else {
        shaped_text
    };
    // The broadcast lane keeps the join element: an untyped literal must not
    // default to Go `int` / `float64`, and the lane kernel needs one carrier.
    let broadcast_element = match shaped {
        Shaped::Tensor(element) => result_element.or(Some(element)),
        Shaped::Vector(element) => result_element.or(Some(element)),
    };
    let Some(broadcast_element) = broadcast_element else {
        return Ok(false);
    };
    let (carrier_open, carrier_close) = match shaped {
        Shaped::Tensor(_) => {
            let element_go = types::type_to_go(codegen, broadcast_element)?;
            (
                format!("rt.TensorTensor[{element_go}]{{}}.Crea("),
                String::new(),
            )
        }
        Shaped::Vector(_) => {
            let element_go = types::type_to_go(codegen, broadcast_element)?;
            (format!("rt.VectorReple[{element_go}]("), String::new())
        }
    };
    // A scalar lift's result is the ether carrier (the join): the runner
    // prints it unchecked — the lane store checks only fire on a declared
    // narrowing destination, which arrives as the outer conversion, and on
    // vector-vector pairs (see the pair path).
    let lane_element: Option<radix_types::TypeId> = None;
    let emit_lift = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        if !scalar_first {
            // `<shaped> <op> <scalar>`: the receiver keeps the operand order.
            writer.write(&shaped_text);
            writer.write(".");
            writer.write(method);
            writer.write("(");
            writer.write(&carrier_open);
            if matches!(op, HirBinOp::TrueDiv) && exact::is_int_operand(codegen, scalar) {
                write_checked_scalar_divisor(codegen, scalar, broadcast_element, writer)?;
            } else {
                write_broadcast_scalar(codegen, scalar, broadcast_element, writer)?;
            }
            writer.write(&carrier_close);
            match shaped {
                Shaped::Tensor(_) => {
                    writer.write(", ");
                    generate_magnitudes_of(codegen, lhs, writer)?;
                    writer.write("))")
                }
                Shaped::Vector(_) => {
                    writer.write(", ");
                    generate_longitudo_of(codegen, lhs, writer)?;
                    writer.write("))")
                }
            }
            return Ok(());
        }
        // `<scalar> <op> <shaped>`: the broadcast is the receiver.
        writer.write(&carrier_open);
        generate_expr_for_go_type(codegen, scalar, broadcast_element, writer)?;
        writer.write(&carrier_close);
        match shaped {
            Shaped::Tensor(_) => {
                writer.write(", ");
                generate_magnitudes_of(codegen, rhs, writer)?;
                writer.write(").")
            }
            Shaped::Vector(_) => {
                writer.write(", ");
                generate_longitudo_of(codegen, rhs, writer)?;
                writer.write(").")
            }
        }
        writer.write(method);
        writer.write("(");
        writer.write(&shaped_text);
        writer.write(")");
        Ok(())
    };
    if let (Some(lane), Some(carrier)) = (lane_element, result_element) {
        write_vector_lane_checked(codegen, lane, carrier, false, emit_lift, writer)?;
    } else {
        emit_lift(writer)?;
    }
    Ok(true)
}

/// The broadcast scalar of a shaped lift, spelled in the carrier's element:
/// an untyped (or negated) literal must not default to Go `int`.
fn write_broadcast_scalar(
    codegen: &GoCodegen<'_>,
    scalar: &HirExpression,
    element: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_go = types::type_to_go(codegen, element)?;
    let literal = match &scalar.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(value.to_string()),
        HirExpressionKind::Unary(HirUnOp::Neg, inner)
            if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) =>
        {
            match inner.kind {
                HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(format!("-{value}")),
                _ => None,
            }
        }
        _ => None,
    };
    if let Some(text) = literal {
        writer.write(&element_go);
        writer.write("(");
        writer.write(&text);
        writer.write(")");
        return Ok(());
    }
    // A folded numeric the typed speller narrows to Go `int` rewraps into the
    // carrier element (`int(-2)` into `int8(-2)`); any other shape is already
    // element-typed.
    let mut scratch = CodeWriter::new();
    generate_expr_for_go_type(codegen, scalar, element, &mut scratch)?;
    let text = scratch.finish();
    if let Some(inner) = text
        .strip_prefix("int(")
        .and_then(|rest| rest.strip_suffix(')'))
        .filter(|_| element_go != "int")
    {
        writer.write(&element_go);
        writer.write("(");
        writer.write(inner);
        writer.write(")");
        return Ok(());
    }
    writer.write(&text);
    Ok(())
}

/// The flat-lane accessor of a shaped carrier: `Planata` on the tensor and
/// `AdLista` on the register vector.
fn shaped_lane_accessor(tensor: bool) -> &'static str {
    if tensor { "Planata" } else { "AdLista" }
}

/// A shaped integer divisor checked before a float quotient: every lane is
/// read from `source` exactly once, and a zero lane raises the runner's
/// `integer division failed` trap instead of producing an IEEE infinity.
fn checked_shaped_divisor_text(
    codegen: &GoCodegen<'_>,
    carrier_ty: radix_types::TypeId,
    family: Shaped,
    source: &str,
) -> Result<String, CodegenError> {
    let carrier_go = types::type_to_go(codegen, carrier_ty)?;
    let lanes = shaped_lane_accessor(matches!(family, Shaped::Tensor(_)));
    let trap = crate::trap_form::fail(codegen, "integer division failed");
    Ok(format!(
        "func() {carrier_go} {{ faberDivisor := {source}; for _, faberLane := range faberDivisor.{lanes}() {{ if faberLane == 0 {{ {trap} }} }}; return faberDivisor }}()"
    ))
}

/// A scalar integer divisor checked before a float quotient: the scalar is
/// read once, and zero raises the runner's `integer division failed` trap.
fn write_checked_scalar_divisor(
    codegen: &GoCodegen<'_>,
    scalar: &HirExpression,
    element: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_go = types::type_to_go(codegen, element)?;
    let trap = crate::trap_form::fail(codegen, "integer division failed");
    writer.write("func() ");
    writer.write(&element_go);
    writer.write(" { faberDivisor := ");
    write_broadcast_scalar(codegen, scalar, element, writer)?;
    writer.write(&format!(
        "; if faberDivisor == 0 {{ {trap} }}; return faberDivisor }}()"
    ));
    Ok(())
}

/// A tensor expression read as another element carrier: a fresh `Crea` shell
/// over the same run-time shape, filled with the cast lanes. The exact ether
/// computes wider, and the destination element is the carrier the lane
/// kernels run in.
fn generate_tensor_as_element(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    element: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_tensor_as_element_inner(codegen, expr, element, false, writer)
}

fn generate_tensor_as_element_inner(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    element: radix_types::TypeId,
    bf16_product: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_go = types::type_to_go(codegen, element)?;
    writer.write("func() rt.TensorTensor[");
    writer.write(&element_go);
    writer.write("] { src := ");
    generate_expr(codegen, expr, writer)?;
    writer.write("; out := rt.TensorTensor[");
    writer.write(&element_go);
    writer.write("]{}.Crea(*new(");
    writer.write(&element_go);
    writer.write("), src.Magnitudines()); for i, v := range src.Planata() { out.PondeFlat(i, ");
    let bf16_to_f32 = bf16_product
        && matches!(shaped_family(codegen, expr.ty), Some(Shaped::Tensor(source))
        if matches!(normalize_receiver_type(codegen.types.get(source), codegen.types),
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::BF16)))
        && matches!(
            normalize_receiver_type(codegen.types.get(element), codegen.types),
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
        );
    if bf16_to_f32 {
        writer.write("math.Float32frombits(uint32(v.faberBF16) << 16)");
    } else {
        writer.write(&element_go);
        writer.write("(v)");
    }
    writer.write(") }; return out }()");
    Ok(())
}

/// A vector expression read as another lane carrier: `VectorFromList` over
/// the cast lanes, the same width.
fn generate_vector_as_element(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    element: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_go = types::type_to_go(codegen, element)?;
    writer.write("rt.VectorFromList[");
    writer.write(&element_go);
    writer.write("](func() []");
    writer.write(&element_go);
    writer.write(" { src := ");
    generate_expr(codegen, expr, writer)?;
    writer.write(".AdLista(); out := make([]");
    writer.write(&element_go);
    writer.write(", len(src)); for i, v := range src { out[i] = ");
    writer.write(&element_go);
    writer.write("(v) }; return out }(), ");
    generate_longitudo_of(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// A tensor expression read as another element carrier: a fresh `Crea` shell
fn generate_magnitudes_of(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, expr, writer)?;
    writer.write(".Magnitudines()");
    Ok(())
}

/// The explicit Go float conversion kernel arithmetic takes, or `None` when
/// this is not an operation in a kernel body or lane launch.
fn kernel_float_cast(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<String> {
    if (codegen.kernel_launch().is_none() && codegen.current_kernel_name().is_none())
        || codegen.kernel_float_guard()
    {
        return None;
    }
    let ty = expr.ty?;
    match crate::types::type_to_go(codegen, ty).ok()?.as_str() {
        "float32" => Some("float32".to_owned()),
        "float64" => Some("float64".to_owned()),
        _ => None,
    }
}

/// The lane count of a vector expression (`Longitudo()`).
fn generate_longitudo_of(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, expr, writer)?;
    writer.write(".Longitudo()");
    Ok(())
}

pub(super) fn generate_binary_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // TARGET: Go fuses `a*b + c` into one FMA by default. A kernel lane must
    // round where the Faber source's operators say it rounds, so every float
    // arithmetic result is an explicit conversion, which forbids the fusion.
    if let Some(cast) = kernel_float_cast(codegen, expr) {
        writer.write(&cast);
        writer.write("(");
        let previous = codegen.replace_kernel_float_guard(true);
        let result = generate_binary_expr(codegen, expr, op, lhs, rhs, writer);
        codegen.replace_kernel_float_guard(previous);
        writer.write(")");
        return result;
    }
    // Size values use Go int, while lane coordinates use int32. Widen both
    // comparison operands without narrowing the size or changing its other uses.
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    ) && is_integer_expr(lhs, codegen)
        && is_integer_expr(rhs, codegen)
        && integer_expr_is_signed(lhs, codegen)
        && integer_expr_is_signed(rhs, codegen)
        && codegen
            .kernel_launch()
            .is_some_and(|state| state.size_coordinate_comparison(lhs, rhs))
    {
        writer.write("(int64(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(") ");
        writer.write(binop_to_go(op)?);
        writer.write(" int64(");
        generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        return Ok(());
    }
    // The shaped-carrier rows are resolved here before scalar Go operators.
    if try_generate_shaped_arithmetic(codegen, expr.ty, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && let Some(rows) = codegen.ordo_order_rows(lhs.id)
        && let Some(Type::Enum(def)) = lhs
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        && let Some(enum_item) = codegen.enum_item(*def)
    {
        let enum_name = crate::decl::go_function_name(codegen.resolve_symbol(enum_item.name));
        writer.write("(");
        generate_ordo_discriminant_value(codegen, enum_item, &enum_name, rows, lhs, writer)?;
        writer.write(" ");
        writer.write(binop_to_go(op)?);
        writer.write(" ");
        writer.write("(");
        generate_ordo_discriminant_value(codegen, enum_item, &enum_name, rows, rhs, writer)?;
        writer.write("))");
        return Ok(());
    }
    if matches!(op, HirBinOp::NotInRange | HirBinOp::NotBetween) {
        // `∉` negates the positive form's emission; both positive forms are
        // one call expression (`rhs.Continet(x)` / an immediately invoked
        // closure), so a prefix `!` binds to the whole test.
        let positive = if matches!(op, HirBinOp::NotInRange) {
            HirBinOp::InRange
        } else {
            HirBinOp::Between
        };
        writer.write("!");
        return generate_binary_expr(codegen, expr, positive, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::NotContains) {
        writer.write("!");
        return generate_binary_expr(codegen, expr, HirBinOp::Contains, lhs, rhs, writer);
    }
    // Raw bits (`b8..b64`, need 6a13d711): a shift acts at the type's width.
    if matches!(op, HirBinOp::Shl | HirBinOp::Shr)
        && let Some(Type::Bits(width)) = lhs
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        return generate_bits_shift(codegen, op, *width, lhs, rhs, writer);
    }
    // Unbounded integer (`inf`, U6g): exact `*big.Int` arithmetic, and exact
    // comparisons against every integer, float and decimal.
    if super::inf::try_generate_binary(codegen, expr, op, lhs, rhs, writer)?
        || super::inf::try_generate_compare(codegen, op, lhs, rhs, writer)?
        || super::inf::try_generate_composite_equality(codegen, op, lhs, rhs, writer)?
    {
        return Ok(());
    }
    if super::convert::try_generate_instans_compare(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if try_generate_structural_equality(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        if exact::try_generate_exact_compare(codegen, op, lhs, rhs, writer)? {
            return Ok(());
        }
        return generate_fuzzy_comparison(codegen, op, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::Coalesce) {
        return generate_coalesce_expr(codegen, expr, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::TrueDiv) {
        // d11-6 rulings 15, 23: integer `÷` divides in the chosen float width;
        // float and decimal `÷` is `/`.
        if super::inf::try_generate_true_division(codegen, expr, lhs, rhs, writer)?
            || exact::try_generate_true_division(codegen, expr, lhs, rhs, writer)?
        {
            return Ok(());
        }
        return generate_binary_expr(codegen, expr, HirBinOp::Div, lhs, rhs, writer);
    }
    if exact::is_exact_binary(codegen, expr, op, lhs, rhs) {
        return exact::generate_exact_root(codegen, expr, writer);
    }
    if exact::generate_wrapping_word_division(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if let Some(float) = float_remainder_type(codegen, expr)
        && !is_array_lista_operand(lhs, rhs, codegen)
    {
        return generate_float_floor_remainder(codegen, float, lhs, rhs, writer);
    }
    if exact::try_generate_exact_compare(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if try_generate_collection_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if try_generate_comparison_folds(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    with_float_product_barrier(codegen, op, expr.ty, writer, |writer| {
        generate_binary_expr_numeric_widths(codegen, expr, op, lhs, rhs, writer)
    })
}

/// Go may fuse a float product into a surrounding addition or subtraction on
/// arm64 (FMA), and parentheses or local bindings do not stop it: the Go
/// spec's barrier is an explicit conversion at the product's own width. Emit
/// `emit` wrapped in that conversion when `op` is a float product.
///
/// Every product goes through here, whatever destination requested it. `ty` is
/// the product's own type: its recorded HIR type when it has one, else the type
/// its operands and destination give it.
fn with_float_product_barrier<F>(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
    emit: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    let barrier = if matches!(op, HirBinOp::Mul) {
        float_product_conversion_type(codegen, ty)?
    } else {
        None
    };
    let Some(barrier) = barrier else {
        return emit(writer);
    };
    writer.write(&barrier);
    writer.write("(");
    emit(writer)?;
    writer.write(")");
    Ok(())
}

fn float_product_conversion_type(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
) -> Result<Option<String>, CodegenError> {
    let Some(ty) = ty else {
        return Ok(None);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    ) {
        return Ok(None);
    }
    Ok(Some(types::type_to_go(codegen, ty)?))
}

fn generate_ordo_discriminant_value(
    codegen: &GoCodegen<'_>,
    enum_item: &radix_hir::HirEnum,
    enum_name: &str,
    rows: &[(radix_hir::DefId, i64)],
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func(__ordo ");
    writer.write(enum_name);
    writer.write(") int64 { switch __ordo.(type) { ");
    for (variant_def, discriminant) in rows {
        if let Some(variant) = enum_item
            .variants
            .iter()
            .find(|variant| variant.def_id == *variant_def)
        {
            writer.write("case ");
            writer.write(&codegen.variant_type_name(variant.def_id, variant.name));
            writer.write(": return ");
            writer.write(&discriminant.to_string());
            writer.write("; ");
        }
    }
    writer.write("}; return 0 }(");
    generate_expr(codegen, value, writer)?;
    writer.write(")");
    Ok(())
}

/// The collection- and membership-shaped `generate_binary_expr` guards: tuple
/// ordering, interval `within`, `between` membership, and elementwise list /
/// queue / stack arithmetic. Returns `true` when the operator was handled.
fn try_generate_collection_binary(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if crate::is_tuple_order(codegen.types, op, lhs) {
        // D1.4: tuples order lexicographically through the contract compare.
        writer.write("(");
        writer.write(&codegen.rt_helper(&ORDER_COMPARE)?);
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write(") ");
        writer.write(match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            _ => ">=",
        });
        writer.write(" 0)");
        return Ok(true);
    }
    if matches!(op, HirBinOp::InRange) {
        // `within` keys on the right operand's type, never the operator alone:
        // an interval carrier answers membership through its `Continet` method
        // (which honors the declared inclusivity); no other right operand has
        // an `within` meaning, so it fails closed instead of emitting `&&`.
        let range_bound = rhs.ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Range(bound, _) => Some(*bound),
                _ => None,
            }
        });
        let Some(bound) = range_bound else {
            return Err(CodegenError {
                message: "`within` operator requires an interval operand".to_owned(),
                args: Vec::new(),
            });
        };
        generate_expr(codegen, rhs, writer)?;
        writer.write(".Continet(");
        super::generate_short_decl_initializer(codegen, lhs, bound, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if matches!(op, HirBinOp::Between) {
        if generate_membership_expr(codegen, lhs, rhs, writer)? {
            return Ok(true);
        }
        return Err(CodegenError {
            message: "`between` operator requires a collection (array, set, map) or text operand"
                .to_owned(),
            args: Vec::new(),
        });
    }
    if matches!(op, HirBinOp::Contains) {
        if generate_reverse_membership_expr(codegen, lhs, rhs, writer)? {
            return Ok(true);
        }
        return Err(CodegenError {
            message:
                "reverse membership `∋` / `∌` requires a collection, range, or text left operand"
                    .to_owned(),
            args: Vec::new(),
        });
    }
    if (is_lista_lifted_binary(op) && is_array_lista_operand(lhs, rhs, codegen))
        || (matches!(
            op,
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
        ) && is_lista_arithmetic_operand(lhs, rhs, codegen))
    {
        // WHY: `≅` / `≇` on two lists give one bool for the whole list, not a
        // lane mask; only a list-shaped result lifts per element.
        let lifts_to_list = expr.ty.is_some_and(|ty| {
            is_lista_family_type(normalize_receiver_type(
                codegen.types.get(ty),
                codegen.types,
            ))
        });
        if lifts_to_list {
            generate_lista_elementwise(codegen, expr, op, lhs, rhs, writer)?;
            return Ok(true);
        }
    }
    // `⊙` / `⊘` between two queues or stacks are the elementwise `*` / `/`.
    if matches!(op, HirBinOp::Hadamard | HirBinOp::HadamardDiv)
        && is_queue_stack_arithmetic_operand(lhs, rhs, codegen)
    {
        let op = if matches!(op, HirBinOp::Hadamard) {
            HirBinOp::Mul
        } else {
            HirBinOp::Div
        };
        generate_lista_elementwise(codegen, expr, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// The comparison and decimal-equality folds of `generate_binary_expr`: bool
/// literal identity, nil tests, decimal float comparison and ordering, and the
/// lossless integer equality join. Returns `true` when the operator was handled.
fn try_generate_comparison_folds(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // GC-001 U4: `x est verum` → `x`, `x est falsum` → `!x` (and the `non est`
    // mirrors) for statically bivalens operands, matching Go's native bool
    // identity. `Is`/`IsNot` with nil operands is handled by the nil-test fold.
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot
    ) && let Some(folded) = fold_bool_literal_comparison(codegen, op, lhs, rhs)
    {
        writer.write(&folded);
        return Ok(true);
    }
    if matches!(op, HirBinOp::Is | HirBinOp::IsNot)
        && let Some(result) = nil_test_constant_result(codegen, op, lhs, rhs)
    {
        writer.write(if result { "true" } else { "false" });
        return Ok(true);
    }
    // An `optional` parameter keeps `*T` storage under its payload type: a
    // null test reads the pointer itself, never the dereferenced value.
    if matches!(
        op,
        HirBinOp::Is
            | HirBinOp::IsNot
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
    ) {
        let stored_option = |expr: &HirExpression| {
            matches!(&expr.kind, HirExpressionKind::Path(def)
                if codegen.binding_stores_option(*def) && !codegen.is_deref_path(*def))
        };
        let subject = match (is_nil_expr(lhs, codegen), is_nil_expr(rhs, codegen)) {
            (true, false) if stored_option(rhs) => Some(rhs),
            (false, true) if stored_option(lhs) => Some(lhs),
            _ => None,
        };
        if let Some(subject) = subject {
            writer.write("(");
            generate_expr(codegen, subject, writer)?;
            writer.write(
                if matches!(op, HirBinOp::Is | HirBinOp::Eq | HirBinOp::StrictEq) {
                    " == nil)"
                } else {
                    " != nil)"
                },
            );
            return Ok(true);
        }
    }
    // Exact integer equality must not round through float64: the float64 join
    // answers verum on the cross-width 2^53+1 pair (`9007199254740993
    // int<i64> ≅ 9007199254740992 int<u64>`) where the runner answers falsum.
    // Equality-only — ordering keeps the shared float64 join (sibling seam).
    if let Some((decimal_on_lhs, _)) = decimal_float_comparison(codegen, op, lhs, rhs) {
        generate_decimal_float_comparison(codegen, op, decimal_on_lhs, lhs, rhs, writer)?;
        return Ok(true);
    }
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && (decimal_expr_width(lhs, codegen).is_some()
        || decimal_expr_width(rhs, codegen).is_some())
    {
        generate_decimal_ordering(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    // f3b + D11.7: decimal equality beside an integer, another decimal width or
    // an unstored computation compares exactly at any scale, like ordering.
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    ) {
        let (lw, rw) = (
            decimal_expr_width(lhs, codegen),
            decimal_expr_width(rhs, codegen),
        );
        if (lw.is_some() || rw.is_some())
            && (lw != rw
                || super::decimal::is_computation(codegen, lhs)
                || super::decimal::is_computation(codegen, rhs))
        {
            generate_decimal_ordering(codegen, op, lhs, rhs, writer)?;
            return Ok(true);
        }
    }
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    ) && numeric_equality_needs_lossless_integer_join(lhs, rhs, codegen)
    {
        generate_lossless_integer_equality_join(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// The numeric-width tails of `generate_binary_expr`: float promotion, the
/// addita-family fail-closed, decimal rescaling, integer division promotion,
/// literal division binding, and the final narrowed infix fallback.
fn generate_binary_expr_numeric_widths(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::FuzzyEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    ) && numeric_equality_needs_fractus_promotion(lhs, rhs, codegen)
    {
        writer.write("(");
        generate_float64_operand(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(binop_to_go(op)?);
        writer.write(" ");
        generate_float64_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    if matches!(op, HirBinOp::Add | HirBinOp::Sub)
        && (is_addita_family_expr(lhs, codegen) || is_addita_family_expr(rhs, codegen))
    {
        return Err(unsupported::addita_family(op, Target::HirGo));
    }
    // decimal-widths D5: decimal arithmetic rescales through the carrier
    // integer; add/sub/mod stay in carrier units, mul/div rescale with
    // round-half-even.
    if radix_codegen_shared::decimal::decimal_binop_width(op, lhs, rhs, codegen.types).is_some() {
        return generate_decimal_binary_expr(codegen, op, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::Div)
        && matches!(
            expr.ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Primitive(Primitive::Float))
        )
        && matches!(
            lhs.ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Primitive(Primitive::Int))
        )
        && matches!(
            rhs.ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Primitive(Primitive::Int))
        )
    {
        // WHY: Go integer division would truncate before assignment; when
        // Faber has already resolved a fractional result, promote both sides.
        writer.write("(float64(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(") / float64(");
        generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        return Ok(());
    }
    // Go folds a division of two literals at compile time and rejects a zero
    // divisor (`0.0 / 0.0`, `1.0 / 0.0`), where Faber's float division is IEEE
    // (NaN, ±∞). Bind the operands to variables so it divides at run time.
    if matches!(op, HirBinOp::Div)
        && ((is_float_literal(lhs) && is_float_literal(rhs)) || is_float_zero_literal(rhs))
        && let Some(ty) = expr.ty
    {
        let float = types::type_to_go(codegen, ty)?;
        writer.write(&format!("func() {float} {{ var a, b {float} = "));
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        writer.write("; return a / b }()");
        return Ok(());
    }
    writer.write("(");
    if let Some(float) = float_constant_operand_type(codegen, expr, op, lhs, rhs)? {
        // Go evaluates untyped constants exactly (`0.1 + 0.2` is `0.3`); a typed
        // operand makes each step round to the float width, as the add does.
        writer.write(&float);
        writer.write("(");
        generate_narrowed_use_expr(codegen, lhs, writer)?;
        writer.write(")");
    } else {
        generate_narrowed_use_expr(codegen, lhs, writer)?;
    }
    writer.write(" ");
    writer.write(binop_to_go(op)?);
    writer.write(" ");
    generate_narrowed_use_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// The Go float type to pin the left operand to when both operands of a float
/// arithmetic expression are Go untyped constants, and the left one is a bare
/// literal (a nested expression pins itself).
fn float_constant_operand_type(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<Option<String>, CodegenError> {
    if !matches!(
        op,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
    ) || !is_untyped_float_constant(lhs)
        || !is_untyped_float_constant(rhs)
        || !matches!(
            lhs.kind,
            HirExpressionKind::Literal(_) | HirExpressionKind::Unary(_, _)
        )
    {
        return Ok(None);
    }
    let Some(ty) = expr.ty else {
        return Ok(None);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        return Ok(None);
    }
    Ok(Some(types::type_to_go(codegen, ty)?))
}

/// Whether Go sees `expr` as an untyped numeric constant expression.
fn is_untyped_float_constant(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(_) | HirLiteral::FloatText { .. } | HirLiteral::Int(_),
        ) => true,
        HirExpressionKind::Unary(_, operand) => is_untyped_float_constant(operand),
        HirExpressionKind::Binary(
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div,
            lhs,
            rhs,
        ) => is_untyped_float_constant(lhs) && is_untyped_float_constant(rhs),
        _ => false,
    }
}

fn is_float_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => is_float_literal(operand),
        _ => false,
    }
}

/// A float literal that is zero, possibly negated: Go rejects a division by
/// this constant even when the dividend is a variable.
fn is_float_zero_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => *value == 0.0,
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => is_float_zero_literal(operand),
        _ => false,
    }
}

/// A number result width that rides the checked-arithmetic carrier: bare
/// `number` (the runner's i64 / Go `int`) or a sized integer width. Decimal
/// widths are excluded — they take the scaled-carrier path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckedNumerusWidth {
    Bare,
    Sized(radix_types::NumericWidth),
}

fn checked_numerus_width(ty: &Type) -> Option<CheckedNumerusWidth> {
    match ty {
        Type::Primitive(Primitive::Int) => Some(CheckedNumerusWidth::Bare),
        Type::SizedNumeric(Primitive::Int, width) if !width.is_decimal() => {
            Some(CheckedNumerusWidth::Sized(*width))
        }
        _ => None,
    }
}

/// The Go carrier for checked number arithmetic: Go type spelling, signedness,
/// and the `max` constant expression. The signed `min` is always `-max - 1`
/// (two's-complement), so it is derived at emission rather than stored.
fn numerus_carrier(
    width: CheckedNumerusWidth,
) -> Result<(&'static str, bool, &'static str), CodegenError> {
    let carrier = match width {
        CheckedNumerusWidth::Bare => ("int", true, "int(^uint(0) >> 1)"),
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::I8) => ("int8", true, "int8(127)"),
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::I16) => {
            ("int16", true, "int16(32767)")
        }
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::I32) => {
            ("int32", true, "int32(2147483647)")
        }
        CheckedNumerusWidth::Sized(
            radix_types::NumericWidth::I64 | radix_types::NumericWidth::D64,
        ) => ("int64", true, "int64(9223372036854775807)"),
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::U8) => ("uint8", false, "uint8(255)"),
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::U16) => {
            ("uint16", false, "uint16(65535)")
        }
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::U32) => {
            ("uint32", false, "uint32(4294967295)")
        }
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::U64) => {
            ("uint64", false, "uint64(18446744073709551615)")
        }
        CheckedNumerusWidth::Sized(
            radix_types::NumericWidth::F16
            | radix_types::NumericWidth::BF16
            | radix_types::NumericWidth::F32
            | radix_types::NumericWidth::F64
            | radix_types::NumericWidth::FloatBits(_),
        ) => {
            return Err(CodegenError {
                message: "fractus widths do not ride the integer carrier".to_owned(),
                args: Vec::new(),
            });
        }
        CheckedNumerusWidth::Sized(
            radix_types::NumericWidth::SignedBits(_) | radix_types::NumericWidth::UnsignedBits(_),
        ) => {
            return Err(CodegenError::not_yet(
                "non-native integer widths have no carrier on the go target".to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "non_native_int_width_target_unsupported",
                    ),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::DecimalBits(_)) => {
            return Err(CodegenError::not_yet(
                "parameterized decimal widths have no carrier on the go target".to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "param_decimal_width_target_unsupported",
                    ),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
        // `inf` has no fixed-width carrier; Go arithmetic on it is `*big.Int`
        // ops (inf track U6g), never the checked machine-integer guards.
        CheckedNumerusWidth::Sized(radix_types::NumericWidth::Inf) => {
            return Err(CodegenError::not_yet(
                "the unbounded integer `inf` does not ride a checked machine-integer carrier"
                    .to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new("issue", "inf_target_unsupported"),
                    radix_diagnostics::DiagnosticArg::new("type", "inf"),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
    };
    Ok(carrier)
}

/// Write the overflow/division guard for one checked arithmetic operator over
/// operands already bound as `left`/`right` in scope. The guard formulas are
/// Go's two's-complement over the bound carrier; unsigned underflow/overflow
/// only goes through the `max` bound.
fn write_checked_arithmetic_guard(
    op: HirBinOp,
    signed: bool,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (message, guard) = match (op, signed) {
        (HirBinOp::Add, true) => (
            "integer overflow",
            "(right > 0 && left > max-right) || (right < 0 && left < min-right)",
        ),
        (HirBinOp::Sub, true) => (
            "integer overflow",
            "(right < 0 && left > max+right) || (right > 0 && left < min+right)",
        ),
        (HirBinOp::Mul, true) => (
            "integer overflow",
            "(left > 0 && ((right > 0 && left > max/right) || (right < 0 && right < min/left))) || (left < 0 && ((right > 0 && left < min/right) || (right < 0 && left < max/right)))",
        ),
        (HirBinOp::Div | HirBinOp::Mod, true) => (
            "integer division failed",
            "right == 0 || (left == min && right == -1)",
        ),
        (HirBinOp::Add, false) => ("integer overflow", "right > max-left"),
        (HirBinOp::Sub, false) => ("integer overflow", "right > left"),
        (HirBinOp::Mul, false) => ("integer overflow", "left != 0 && right > max/left"),
        (HirBinOp::Div | HirBinOp::Mod, false) => ("integer division failed", "right == 0"),
        (other, _) => {
            return Err(CodegenError::not_yet(
                format!(
                    "checked numerus arithmetic does not support the {} operator on the Go target",
                    other.glyph_spelling().unwrap_or("?"),
                ),
                Vec::new(),
            ));
        }
    };
    writer.write("if ");
    writer.write(guard);
    writer.write(&format!(
        " {{ {} }}; ",
        crate::trap_form::fail(codegen, message)
    ));
    Ok(())
}

/// Which carrier bounds a checked operator actually references: `max` and/or
/// `min`. Only the referenced bounds are bound — an unused Go variable is a
/// compile error.
fn checked_arithmetic_bounds(signed: bool, op: HirBinOp) -> (bool, bool) {
    match op {
        // Div/mod only guard `min` (signed min/-1) or nothing (unsigned).
        HirBinOp::Div | HirBinOp::Mod => (false, signed),
        _ => (true, signed),
    }
}

/// Bind the `max`/`min` carrier constants referenced by the operator; the
/// signed `min` derives from `max` as `-max - 1`.
fn write_checked_arithmetic_bounds(op: HirBinOp, signed: bool, max: &str, writer: &mut CodeWriter) {
    let (needs_max, needs_min) = checked_arithmetic_bounds(signed, op);
    if needs_max {
        writer.write("max := ");
        writer.write(max);
        writer.write("; ");
    }
    if needs_min {
        writer.write("min := -");
        writer.write(max);
        writer.write(" - 1; ");
    }
}

fn decimal_expr_width(
    expr: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<radix_types::NumericWidth> {
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)
}

/// Go carrier spelling for the decimal width (`d64` rides `int64`).
pub(super) const GO_DECIMAL_CARRIER: &str = "int64";

/// Emit decimal arithmetic (D11.7): the operation evaluates exactly through the
/// `rt.Dec*` helpers and, read without an explicit store node, rounds
/// half-even to scale 8 where it is consumed as a stored carrier. Consumers
/// that keep the exact value (display, comparison, conversion sources,
/// operands of further arithmetic) call `decimal::write_dec` instead.
fn generate_decimal_binary_expr(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.rt_helper(&DEC_STORE)?);
    writer.write("(");
    super::decimal::write_dec_binary(codegen, op, lhs, rhs, writer)?;
    writer.write(", \"\", \"\")");
    Ok(())
}

fn generate_membership_expr(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(rhs_ty) = rhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    else {
        return Ok(false);
    };
    match rhs_ty {
        Type::Array(elem_ty)
        | Type::BoundedArray {
            element: elem_ty, ..
        }
        | Type::RangedArray {
            element: elem_ty, ..
        } => {
            writer.write("func() bool { needle := ");
            super::generate_short_decl_initializer(codegen, lhs, *elem_ty, writer)?;
            writer.write("; for _, item := range ");
            generate_expr(codegen, rhs, writer)?;
            // An `inf` element is a `*big.Int`: compare by value, not pointer.
            let equal = if super::is_inf_key(codegen, *elem_ty) {
                format!("{}(item, needle) == 0", codegen.rt_helper(&INF_CMP)?)
            } else {
                "item == needle".to_owned()
            };
            writer.write(&format!(
                " {{ if {equal} {{ return true }} }}; return false }}()"
            ));
            Ok(true)
        }
        Type::Set(elem_ty) => {
            writer.write("func() bool { needle := ");
            super::generate_set_key_expr(codegen, lhs, *elem_ty, writer)?;
            writer.write("; _, ok := ");
            generate_expr(codegen, rhs, writer)?;
            writer.write("[needle]; return ok }()");
            Ok(true)
        }
        Type::Map(key_ty, _) => {
            writer.write("func() bool { needle := ");
            super::generate_map_key_expr(codegen, lhs, *key_ty, writer)?;
            writer.write("; _, ok := ");
            generate_expr(codegen, rhs, writer)?;
            writer.write("[needle]; return ok }()");
            Ok(true)
        }
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => {
            writer.write("func() bool { needle := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; haystack := ");
            generate_expr(codegen, rhs, writer)?;
            writer.write("; return strings.Contains(haystack, needle) }()");
            Ok(true)
        }
        Type::Space(_) => Err(CodegenError {
            message: "membership over spaces is not yet supported on Go".to_owned(),
            args: Vec::new(),
        }),
        Type::Ledger(..) => Err(CodegenError {
            message: "membership over ledger is not yet supported on Go".to_owned(),
            args: Vec::new(),
        }),
        _ => Ok(false),
    }
}

fn is_direct_addressable_place(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if codegen.hoisted_snapshot(expr).is_some() {
        return false;
    }
    match &expr.kind {
        HirExpressionKind::Path(def_id) => {
            codegen.target_import(*def_id).is_none()
                && !codegen.is_variant_def(*def_id)
                && !codegen.is_error_text_binding(*def_id)
                && codegen.error_nominal_binding_ty(*def_id).is_none()
                && super::narrowed_union_path_type(codegen, expr).is_none()
        }
        HirExpressionKind::Field(object, field) => {
            if let HirExpressionKind::Path(def_id) = object.kind {
                if codegen.static_field_var(def_id, *field).is_some()
                    || codegen.is_struct_def(def_id)
                {
                    return true;
                }
                if codegen.imported_constant(def_id, *field).is_some()
                    || codegen.imported_static_field(def_id, *field).is_some()
                    || codegen.is_time_sleep(def_id, *field)
                    || codegen.console_write(def_id, *field).is_some()
                    || codegen.is_error_binding(def_id)
                {
                    return false;
                }
            }
            let field_name = codegen.resolve_symbol(*field);
            if matches!(field_name, "length" | "longitudo")
                && matches!(
                    object
                        .ty
                        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                    Some(
                        Type::Array(_)
                            | Type::BoundedArray { .. }
                            | Type::RangedArray { .. }
                            | Type::Primitive(Primitive::String)
                    )
                )
            {
                return false;
            }
            !codegen.is_target_rooted(object)
                && object.ty.is_some_and(|ty| {
                    let norm = normalize_receiver_type(codegen.types.get(ty), codegen.types);
                    matches!(norm, Type::Record(_))
                        || super::is_genus_value_type(norm, codegen.types)
                })
                && is_direct_addressable_place(codegen, object)
        }
        _ => false,
    }
}

/// Bind the LHS receiver of a reverse membership test once before evaluating
/// the RHS probe. Addressable places bind by pointer (`*T`) so RHS mutations
/// (such as `xs ∋ bump(mut xs)`) remain visible after RHS completes, while
/// computed receivers evaluate once in left-to-right order.
/// Returns whether the bound variable holds a pointer (`*T`) to dereference.
fn emit_reverse_receiver_binding(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    var_name: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.hoisted_snapshot(lhs).is_some() {
        writer.write(&format!("{var_name} := "));
        generate_expr(codegen, lhs, writer)?;
        return Ok(false);
    }
    match &lhs.kind {
        HirExpressionKind::Path(def_id)
            if !codegen.is_struct_def(*def_id) && is_direct_addressable_place(codegen, lhs) =>
        {
            if codegen.is_mut_pointer_param(*def_id)
                || codegen.is_shared_list(*def_id)
                || codegen.is_deref_path(*def_id)
                || super::path_binding_stores_option(codegen, *def_id)
            {
                writer.write(&format!("{var_name} := {}", codegen.resolve_def(*def_id)));
            } else {
                writer.write(&format!("{var_name} := &{}", codegen.resolve_def(*def_id)));
            }
            Ok(true)
        }
        HirExpressionKind::Field(object, field) => {
            if is_direct_addressable_place(codegen, lhs) {
                writer.write(&format!("{var_name} := &"));
                generate_expr(codegen, lhs, writer)?;
                return Ok(true);
            }
            if object
                .ty
                .is_some_and(|ty| crate::types::is_genus_pointer(codegen, ty))
                && !codegen.is_target_rooted(object)
            {
                let recv = codegen.temp_name('r', codegen.next_site_key());
                writer.write(&format!("{recv} := "));
                generate_expr(codegen, object, writer)?;
                let field_name = crate::decl::capitalize(codegen.resolve_symbol(*field));
                writer.write(&format!("; {var_name} := &{recv}.{field_name}"));
                return Ok(true);
            }
            writer.write(&format!("{var_name} := "));
            generate_expr(codegen, lhs, writer)?;
            Ok(false)
        }
        HirExpressionKind::Index(object, index)
            if !matches!(index.kind, HirExpressionKind::Range { .. })
                && !super::inf::is_inf_expr(codegen, index)
                && object.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                    )
                }) =>
        {
            let base = codegen.temp_name('b', codegen.next_site_key());
            let idx = codegen.temp_name('i', codegen.next_site_key());
            let base_deref = emit_reverse_receiver_binding(codegen, object, &base, writer)?;
            let base_expr = if base_deref {
                format!("(*{base})")
            } else {
                base.clone()
            };
            writer.write(&format!("; {idx} := "));
            super::access::write_window_int(codegen, index, writer)?;
            let trap = crate::trap_form::fail(codegen, "array index out of bounds");
            writer.write(&format!(
                "; if {idx} < 0 || {idx} >= len({base_expr}) {{ {trap} }}; {var_name} := &{base_expr}[{idx}]"
            ));
            Ok(true)
        }
        HirExpressionKind::Call(callee, type_args, args, None)
            if matches!(
                &callee.kind,
                HirExpressionKind::Path(def_id) if codegen.is_shared_list_return_fn(*def_id)
            ) =>
        {
            writer.write(&format!("{var_name} := "));
            super::call::generate_call_expr(codegen, callee, type_args, args, lhs.id, writer)?;
            Ok(true)
        }
        _ => {
            writer.write(&format!("{var_name} := "));
            generate_expr(codegen, lhs, writer)?;
            Ok(false)
        }
    }
}

fn generate_reverse_membership_expr(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(lhs_ty) = lhs
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    else {
        return Ok(false);
    };
    match lhs_ty {
        Type::Space(_) => Err(CodegenError {
            message: "reverse membership over spaces is not yet supported on Go".to_owned(),
            args: Vec::new(),
        }),
        Type::Ledger(..) => Err(CodegenError {
            message: "reverse membership over ledger is not yet supported on Go".to_owned(),
            args: Vec::new(),
        }),
        Type::Range(bound, _) => {
            writer.write("func() bool { carrier := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; needle := ");
            super::generate_short_decl_initializer(codegen, rhs, *bound, writer)?;
            writer.write("; return carrier.Continet(needle) }()");
            Ok(true)
        }
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => {
            writer.write("func() bool { haystack := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; needle := ");
            generate_expr(codegen, rhs, writer)?;
            writer.write("; return strings.Contains(haystack, needle) }()");
            Ok(true)
        }
        Type::Array(elem_ty)
        | Type::BoundedArray {
            element: elem_ty, ..
        }
        | Type::RangedArray {
            element: elem_ty, ..
        } => {
            writer.write("func() bool { ");
            let deref = emit_reverse_receiver_binding(codegen, lhs, "haystack", writer)?;
            writer.write("; needle := ");
            super::generate_short_decl_initializer(codegen, rhs, *elem_ty, writer)?;
            let equal = if super::is_inf_key(codegen, *elem_ty) {
                format!("{}(item, needle) == 0", codegen.rt_helper(&INF_CMP)?)
            } else {
                "item == needle".to_owned()
            };
            let haystack_expr = if deref { "(*haystack)" } else { "haystack" };
            writer.write(&format!(
                "; for _, item := range {haystack_expr} {{ if {equal} {{ return true }} }}; return false }}()"
            ));
            Ok(true)
        }
        Type::Set(elem_ty) => {
            writer.write("func() bool { carrier := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; needle := ");
            super::generate_set_key_expr(codegen, rhs, *elem_ty, writer)?;
            writer.write("; _, ok := carrier[needle]; return ok }()");
            Ok(true)
        }
        Type::Map(key_ty, _) => {
            writer.write("func() bool { carrier := ");
            generate_expr(codegen, lhs, writer)?;
            writer.write("; needle := ");
            super::generate_map_key_expr(codegen, rhs, *key_ty, writer)?;
            writer.write("; _, ok := carrier[needle]; return ok }()");
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[allow(clippy::match_same_arms)]
fn fold_bool_literal_comparison(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<String> {
    fn is_bool_typed(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
        matches!(
            expr.ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Primitive(Primitive::Bool))
        )
    }
    fn is_true_lit(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Literal(HirLiteral::Bool(true))
        )
    }
    fn is_false_lit(expr: &HirExpression) -> bool {
        matches!(
            expr.kind,
            HirExpressionKind::Literal(HirLiteral::Bool(false))
        )
    }

    // `literal op value`: pick the value side and the comparison polarity.
    let (value, literal_is_true) = if is_true_lit(lhs) && is_bool_typed(rhs, codegen) {
        (rhs, true)
    } else if is_false_lit(lhs) && is_bool_typed(rhs, codegen) {
        (rhs, false)
    } else if is_true_lit(rhs) && is_bool_typed(lhs, codegen) {
        (lhs, true)
    } else if is_false_lit(rhs) && is_bool_typed(lhs, codegen) {
        (lhs, false)
    } else {
        return None;
    };
    // `==`/`est` keeps the operand when the literal is true and negates when
    // false; `!=`/`non est` is the dual.
    let negate = match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::Is => !literal_is_true,
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::IsNot => literal_is_true,
        _ => return None,
    };
    let mut rendered = String::new();
    if negate {
        rendered.push('!');
    }
    let mut writer = CodeWriter::new();
    generate_expr(codegen, value, &mut writer).ok()?;
    rendered.push_str(&writer.finish());
    Some(rendered)
}

#[allow(clippy::match_same_arms)]
fn nil_test_constant_result(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<bool> {
    let lhs_nil = is_nil_expr(lhs, codegen);
    let rhs_nil = is_nil_expr(rhs, codegen);
    match (lhs_nil, rhs_nil) {
        (true, true) => Some(matches!(op, HirBinOp::Is)),
        (true, false) => nil_test_for_value(codegen, op, rhs),
        (false, true) => nil_test_for_value(codegen, op, lhs),
        (false, false) => None,
    }
}

#[allow(clippy::match_same_arms)]
fn nil_test_for_value(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    value: &HirExpression,
) -> Option<bool> {
    if matches!(&value.kind, HirExpressionKind::Path(def_id) if codegen.binding_stores_option(*def_id))
    {
        return None;
    }
    let ty = value.ty?;
    let nil_comparable = match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Space(_)
        | Type::Point(_)
        | Type::Field { .. }
        | Type::Rational
        | Type::Option(_)
        | Type::Param(_) => {
            return None;
        }
        Type::Primitive(Primitive::Unknown | Primitive::Value | Primitive::Regex) => return None,
        Type::Primitive(Primitive::None) => return Some(matches!(op, HirBinOp::Is)),
        // F-033: Go interfaces can be nil, so generate a runtime nil check
        // instead of constant-folding to false/true.
        Type::Interface(_) => return None,
        Type::Union(members) => members.iter().any(|member| {
            matches!(
                normalize_receiver_type(codegen.types.get(*member), codegen.types),
                Type::Primitive(Primitive::None)
            )
        }),
        Type::Intersection(_) => false,
        Type::Ref(_, _)
        | Type::TensorEdgePolicy(_)
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Array(_)
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::Heap { .. }
        | Type::AsyncCursor(_, _)
        | Type::Cursor(_)
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Complex(_)
        | Type::Range(..)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Func(_)
        | Type::Applied(_, _)
        | Type::Record(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. } => false,
        Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Tuple(_)
        | Type::Alias(_, _) => false,
    };

    if nil_comparable {
        None
    } else {
        Some(matches!(op, HirBinOp::IsNot))
    }
}

fn is_nil_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        || expr.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Primitive(Primitive::None)
            )
        })
}

pub(super) fn generate_binary_expr_for_go_type(
    codegen: &GoCodegen<'_>,
    expected_ty: radix_types::TypeId,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The shaped rows route before every infix spelling; the destination
    // never narrows a tensor or vector result here.
    if try_generate_shaped_arithmetic(codegen, Some(expected_ty), op, lhs, rhs, writer)? {
        return Ok(());
    }
    if !matches!(
        normalize_receiver_type(codegen.types.get(expected_ty), codegen.types),
        Type::Primitive(Primitive::Float)
    ) || !matches!(
        op,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
    ) {
        // Not a contextual bare-float destination, so the infix is emitted as
        // asked. A float product still carries its own-width barrier: here the
        // expected type is the product's own type, and Go fuses an unbarriered
        // product into a surrounding addition or subtraction on arm64 whatever
        // destination requested it.
        return with_float_product_barrier(codegen, op, Some(expected_ty), writer, |writer| {
            writer.write("(");
            generate_narrowed_use_expr(codegen, lhs, writer)?;
            writer.write(" ");
            writer.write(binop_to_go(op)?);
            writer.write(" ");
            generate_narrowed_use_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        });
    }

    // The same compile-time-fold guard as the typed path: a literal float
    // division by zero is IEEE (NaN, infinity) at run time, not a Go error.
    if matches!(op, HirBinOp::Div)
        && ((is_float_literal(lhs) && is_float_literal(rhs)) || is_float_zero_literal(rhs))
    {
        let float = types::type_to_go(codegen, expected_ty)?;
        writer.write(&format!("func() {float} {{ var a, b {float} = "));
        generate_fractus_operand(codegen, lhs, expected_ty, writer)?;
        writer.write(", ");
        generate_fractus_operand(codegen, rhs, expected_ty, writer)?;
        writer.write("; return a / b }()");
        return Ok(());
    }
    // The barrier is the operation's own width, which for this contextual path
    // is the destination type, not a fixed `float64`.
    with_float_product_barrier(codegen, op, Some(expected_ty), writer, |writer| {
        writer.write("(");
        generate_fractus_operand(codegen, lhs, expected_ty, writer)?;
        writer.write(" ");
        writer.write(binop_to_go(op)?);
        writer.write(" ");
        generate_fractus_operand(codegen, rhs, expected_ty, writer)?;
        writer.write(")");
        Ok(())
    })
}

/// Ruling 22: a comparison between a decimal and a float compares exact
/// values. Returns whether the decimal is the left operand and its width.
pub(crate) fn decimal_float_comparison(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<(bool, radix_types::NumericWidth)> {
    if !matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    ) {
        return None;
    }
    let lhs_decimal = decimal_expr_width(lhs, codegen);
    let rhs_decimal = decimal_expr_width(rhs, codegen);
    match (lhs_decimal, rhs_decimal) {
        (Some(width), None) if is_fractus_expr(rhs, codegen) => Some((true, width)),
        (None, Some(width)) if is_fractus_expr(lhs, codegen) => Some((false, width)),
        _ => None,
    }
}

fn generate_decimal_float_comparison(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    decimal_on_lhs: bool,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (decimal, float) = if decimal_on_lhs {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    // `c` is the decimal's order against the float (-1/0/1, or 2 for NaN);
    // a decimal on the right mirrors the ordering operators.
    let test = match (op, decimal_on_lhs) {
        (HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq, _) => "c == 0",
        (HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq, _) => "c != 0",
        (HirBinOp::Lt, true) | (HirBinOp::Gt, false) => "c == -1",
        (HirBinOp::Gt, true) | (HirBinOp::Lt, false) => "c == 1",
        (HirBinOp::LtEq, true) | (HirBinOp::GtEq, false) => "c == -1 || c == 0",
        _ => "c == 1 || c == 0",
    };
    writer.write(&format!(
        "func() bool {{ c := {}(",
        codegen.rt_helper(&DEC_FLOAT_CMP)?
    ));
    super::decimal::write_dec(codegen, decimal, writer)?;
    writer.write(", ");
    generate_float64_operand(codegen, float, writer)?;
    writer.write(&format!("); return {test} }}()"));
    Ok(())
}

fn generate_decimal_ordering(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let comparison = match op {
        HirBinOp::Lt => "< 0",
        HirBinOp::Gt => "> 0",
        HirBinOp::LtEq => "<= 0",
        HirBinOp::GtEq => ">= 0",
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "== 0",
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!= 0",
        other => {
            let glyph = other.glyph_spelling().unwrap_or("?");
            return Err(CodegenError::not_yet(
                format!("decimal ordering does not support the {glyph} operator on the Go target"),
                vec![DiagnosticArg::new("op", glyph)],
            ));
        }
    };
    writer.write(&format!("({}(", codegen.rt_helper(&DEC_CMP)?));
    super::decimal::write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    super::decimal::write_dec(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(comparison);
    writer.write(")");
    Ok(())
}

fn numeric_equality_needs_fractus_promotion(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    let lhs_numeric = is_numeric_expr(lhs, codegen);
    let rhs_numeric = is_numeric_expr(rhs, codegen);
    lhs_numeric
        && rhs_numeric
        && (is_fractus_expr(lhs, codegen)
            || is_fractus_expr(rhs, codegen)
            || numeric_carriers_differ(lhs, rhs, codegen))
}

fn is_numeric_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    )
}

fn is_fractus_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    )
}

fn numeric_carriers_differ(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    numeric_carrier(lhs, codegen) != numeric_carrier(rhs, codegen)
}

fn numeric_carrier(
    expr: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<(Primitive, Option<radix_types::NumericWidth>)> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))?
    {
        Type::Primitive(prim @ (Primitive::Int | Primitive::Float)) => Some((*prim, None)),
        Type::SizedNumeric(prim @ (Primitive::Int | Primitive::Float), width) => {
            Some((*prim, Some(*width)))
        }
        _ => None,
    }
}

/// Equality-only gate for the lossless integer join: integer carriers that
/// differ (sign or width) must not round through float64. Mixed signed/unsigned
/// is the lossy case — the float64 join aliases `9007199254740993 int<i64>`
/// with `9007199254740992 int<u64>` (round-to-even) and prints verum where the
/// runner prints falsum. Ordering is intentionally excluded: it keeps the
/// shared float64 join (the ordering wrap seam is owned by the sibling lane).
fn numeric_equality_needs_lossless_integer_join(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    is_integer_expr(lhs, codegen)
        && is_integer_expr(rhs, codegen)
        && numeric_carriers_differ(lhs, rhs, codegen)
}

fn is_integer_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(numeric_carrier(expr, codegen), Some((Primitive::Int, _)))
}

fn integer_expr_is_signed(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    match numeric_carrier(expr, codegen) {
        Some((Primitive::Int, Some(width))) => width.is_signed_int(),
        // Bare `number` is the platform 64-bit signed word (i64 in the runner).
        Some((Primitive::Int, None)) => true,
        _ => false,
    }
}

/// Emit an exact integer equality join for differing integer carriers.
///
/// Go has no i128 carrier, so the join adapts E2's lossless rule to Go types:
/// mixed signed/unsigned sign-splits (`s >= 0` guards the signed side, because
/// `uint64(-1)` reinterprets to `u64::MAX`), and same-sign pairs widen both
/// operands to the 64-bit signed or unsigned word. Every cast is exact, so the
/// emitted verdict matches the runner on the sign-boundary and cross-width
/// probe rows.
fn generate_lossless_integer_equality_join(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(
        op,
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq
    );
    // The negation's own `!(…)` is the only wrapper a negated join needs; a
    // positive join keeps its parentheses as one operand of an outer operator.
    writer.write(if negated { "!(" } else { "(" });
    let lhs_signed = integer_expr_is_signed(lhs, codegen);
    let rhs_signed = integer_expr_is_signed(rhs, codegen);
    if lhs_signed == rhs_signed {
        let cast = if lhs_signed { "int64" } else { "uint64" };
        writer.write(cast);
        writer.write("(");
        generate_expr(codegen, lhs, writer)?;
        writer.write(") == ");
        writer.write(cast);
        writer.write("(");
        generate_expr(codegen, rhs, writer)?;
        writer.write(")");
    } else {
        // WHY: a negative signed value reinterprets into the unsigned range
        // (`uint64(-1) == u64::MAX`), so exact equality holds only when the
        // signed side is non-negative and both operands widen to u64 losslessly.
        // An integer literal is never negative (`-1` is a negation of `1`), so
        // its guard `lit >= 0` is a tautology and is not emitted.
        let (signed, unsigned) = if lhs_signed { (lhs, rhs) } else { (rhs, lhs) };
        if !matches!(signed.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
            generate_expr(codegen, signed, writer)?;
            writer.write(" >= 0 && ");
        }
        writer.write("uint64(");
        generate_expr(codegen, signed, writer)?;
        writer.write(") == uint64(");
        generate_expr(codegen, unsigned, writer)?;
        writer.write(")");
    }
    writer.write(")");
    Ok(())
}

fn generate_float64_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("float64(");
    generate_narrowed_use_expr(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// An operand of a contextual bare-float arithmetic expression. `context_ty` is
/// the expression's own width, used when a nested product carries no recorded
/// type of its own: the product still rounds at the width Go gives it.
fn generate_fractus_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    context_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
        Some(Type::Primitive(Primitive::Int))
    ) {
        writer.write("float64(");
        generate_narrowed_use_expr(codegen, expr, writer)?;
        writer.write(")");
        return Ok(());
    }

    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => match expr.ty {
            Some(ty) => generate_binary_expr_for_go_type(codegen, ty, *op, lhs, rhs, writer),
            // An untyped nested operation keeps the typed emitter's own
            // handling, but its product must still round before the
            // surrounding addition or subtraction fuses it.
            None => with_float_product_barrier(codegen, *op, Some(context_ty), writer, |writer| {
                generate_expr(codegen, expr, writer)
            }),
        },
        _ => generate_narrowed_use_expr(codegen, expr, writer),
    }
}

pub(super) fn generate_assign_expr(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    super::reject_narrowed_union_subplace(codegen, lhs)?;
    if super::union_dispatch::try_generate_union_field_assign(codegen, lhs, rhs, writer)? {
        return Ok(());
    }
    // A shared list carrier rebinds the header pointer: paths, conditionals,
    // coalesces, and forwarding calls keep the shared pointer; any other value
    // allocates a fresh header, so names still sharing the old list keep it.
    if let HirExpressionKind::Path(def) = &lhs.kind
        && codegen.is_shared_list(*def)
    {
        writer.write(codegen.resolve_def(*def));
        writer.write(" = ");
        super::generate_list_ref_expr(codegen, rhs, writer)?;
        return Ok(());
    }
    // Map index LHS: emit plain `obj[key] = value` without wrapping the
    // index expression in a lookup IIFE (which would produce invalid Go).
    if let HirExpressionKind::Index(object, index) = &lhs.kind {
        if let Some(part) = tuple_element_part(codegen, lhs, object, index) {
            write_tuple_element_target(codegen, object, index, part, writer)?;
            generate_expr_for_go_type(codegen, rhs, part, writer)?;
            return write_tuple_element_close(codegen, part, writer);
        }
        if matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Map(_, _) | Type::Array(_) | Type::BoundedArray { .. })
        ) {
            generate_expr(codegen, object, writer)?;
            writer.write("[");
            write_assign_index(codegen, object, index, writer)?;
            writer.write("] = ");
            return if let Some(expected_ty) = assignment_target_type(codegen, lhs) {
                generate_expr_for_go_type(codegen, rhs, expected_ty, writer)
            } else {
                generate_expr(codegen, rhs, writer)
            };
        }
        // A vector lane write goes through the carrier's trapping `WriteAt`.
        if matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Vector(_, _))
        ) {
            generate_expr(codegen, object, writer)?;
            writer.write(".WriteAt(int(");
            generate_expr(codegen, index, writer)?;
            writer.write("), ");
            if let Some(expected_ty) = assignment_target_type(codegen, lhs) {
                generate_expr_for_go_type(codegen, rhs, expected_ty, writer)?;
            } else {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.write(")");
            return Ok(());
        }
        // Tensor bracket write sugar: `tensor[index] ← value` lowers to the
        // `ponde` call (pointer-receiver, so the object must be addressable —
        // locals are; computed receivers fail through normal Go rules).
        if matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Tensor(_, _))
        ) {
            if crate::kernel::open_lane_store(codegen, object, index, writer)? {
                if let Some(expected_ty) = assignment_target_type(codegen, lhs) {
                    generate_expr_for_go_type(codegen, rhs, expected_ty, writer)?;
                } else {
                    generate_expr(codegen, rhs, writer)?;
                }
                writer.write(")");
                return Ok(());
            }
            let receiver = open_tensor_write_receiver(codegen, object, writer)?;
            writer.write(".Ponde(");
            emit_tensor_bracket_index(codegen, index, writer)?;
            writer.write(", ");
            if let Some(expected_ty) = assignment_target_type(codegen, lhs) {
                generate_expr_for_go_type(codegen, rhs, expected_ty, writer)?;
            } else {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.write(")");
            close_tensor_write_receiver(receiver, writer);
            return Ok(());
        }
    }
    generate_assign_place(codegen, lhs, writer)?;
    writer.write(" = ");
    write_assign_value(codegen, lhs, rhs, writer)
}

pub(super) fn generate_assign_place(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = target.kind
        && super::narrowed_union_path_type(codegen, target).is_some()
    {
        if codegen.is_deref_path(def_id) && !codegen.is_mut_pointer_param(def_id) {
            writer.write("(*");
            writer.write(codegen.resolve_def(def_id));
            writer.write(")");
        } else {
            writer.write(&codegen.place_name(def_id));
        }
        Ok(())
    } else {
        generate_expr(codegen, target, writer)
    }
}

/// Open the receiver of a tensor `Ponde` write. `Ponde` has a pointer
/// receiver, and an element read out of a list (`ls[0][[0, 0]] ← v`) is a
/// call result Go cannot take the address of. The write only stores into the
/// shared data slice, so such a receiver is bound to a local first; every
/// other receiver is already an addressable place. Returns whether a local
/// was opened.
fn open_tensor_write_receiver(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !matches!(object.kind, HirExpressionKind::Index(..)) {
        generate_expr(codegen, object, writer)?;
        return Ok(false);
    }
    writer.write("func() { tensorRef := ");
    generate_expr(codegen, object, writer)?;
    writer.write("; tensorRef");
    Ok(true)
}

/// Close what [`open_tensor_write_receiver`] opened.
fn close_tensor_write_receiver(opened: bool, writer: &mut CodeWriter) {
    if opened {
        writer.write(" }()");
    }
}

/// The right side of an assignment to `lhs`, typed as the target place.
pub(crate) fn write_assign_value(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def) = lhs.kind
        && let Some(mut binding_site) = codegen
            .promoted_integer_bindings
            .borrow()
            .get(&def)
            .cloned()
        && let Some(target) = lhs.ty
    {
        if let HirExpressionKind::Conversion {
            source,
            implicit: Some(site),
            ..
        } = &rhs.kind
        {
            return exact::generate_implicit_store_with_carrier(
                codegen, source, target, site, true, writer,
            );
        }
        binding_site.kind = radix_hir::HirStoreKind::Assignment;
        return exact::generate_implicit_store_with_carrier(
            codegen,
            rhs,
            target,
            &binding_site,
            true,
            writer,
        );
    }
    if let (HirExpressionKind::Path(dest), HirExpressionKind::Path(source)) = (&lhs.kind, &rhs.kind)
        && codegen
            .promoted_integer_bindings
            .borrow()
            .contains_key(source)
        && let Some(target) = lhs.ty
        && exact::shape_of_type_id(codegen, target).is_some_and(|shape| shape.bare)
    {
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Assignment,
            slot: codegen.integer_binding_names.borrow().get(dest).copied(),
            inferred_from: None,
            inferred_text: None,
        };
        return exact::generate_implicit_store(codegen, rhs, target, &site, writer);
    }
    if super::exact_acc::try_generate_assign_value(codegen, lhs, rhs, writer)? {
        return Ok(());
    }
    if register_class_store_copies(codegen, rhs) {
        // A register-class `vector` is a silent value: `b ← a` copies
        // (operator ruling 7b25889f R1). The Go carrier holds its lanes in a
        // slice, so a plain assignment would share them; the carrier's
        // `Duplicata` rebuilds the slice.
        writer.write("(");
        generate_expr(codegen, rhs, writer)?;
        writer.write(").Duplicata()");
        return Ok(());
    }
    if let Some(expected_ty) = assignment_target_type(codegen, lhs) {
        // A `sponte` field is declared with its payload type and stored as a
        // pointer: the value is wrapped (or nil) like a struct literal's.
        if let HirExpressionKind::Field(object, field) = &lhs.kind
            && sponte_field_owner(codegen, object, *field).is_some()
            && !matches!(codegen.types.get(expected_ty), Type::Option(_))
        {
            return super::option::generate_option_wrapped_expr(codegen, rhs, expected_ty, writer);
        }
        generate_expr_for_go_type(codegen, rhs, expected_ty, writer)
    } else {
        generate_expr(codegen, rhs, writer)
    }
}

/// The declared part type when `target` is `tuple[index]` on a tuple-typed
/// object (the `[]any` carrier), else `None`.
fn tuple_element_part(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
) -> Option<radix_types::TypeId> {
    let Some(Type::Tuple(parts)) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    else {
        return None;
    };
    match index.kind {
        HirExpressionKind::Literal(HirLiteral::Int(i)) => {
            usize::try_from(i).ok().and_then(|i| parts.get(i).copied())
        }
        _ => target.ty,
    }
}

/// `obj[index] = ` plus the opening of the box conversion at the part type.
/// The store is to the `any` slot of the carrier, so there is no type
/// assertion (a Go assertion is not addressable); the value boxes at the
/// declared part type so a later typed read asserts it back (E-DEC-GO2b).
fn write_tuple_element_target(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    part: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, object, writer)?;
    writer.write("[");
    generate_expr(codegen, index, writer)?;
    writer.write("] = ");
    if let Some(go_ty) = super::show::tuple_part_go_type(codegen, part)? {
        writer.write("(");
        writer.write(&go_ty);
        writer.write(")(");
    }
    Ok(())
}

fn write_tuple_element_close(
    codegen: &GoCodegen<'_>,
    part: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::show::tuple_part_go_type(codegen, part)?.is_some() {
        writer.write(")");
    }
    Ok(())
}

/// The genus whose `sponte` field `field` an assignment through `object`
/// writes, when the field is stored as a pointer.
fn sponte_field_owner(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    field: radix_lexer::Symbol,
) -> Option<radix_hir::DefId> {
    let def_id = match &object.kind {
        HirExpressionKind::Path(def_id) if codegen.is_struct_def(*def_id) => *def_id,
        _ => match normalize_receiver_type(codegen.types.get(object.ty?), codegen.types) {
            Type::Struct(def_id) => *def_id,
            _ => return None,
        },
    };
    codegen
        .struct_field_is_sponte(def_id, field)
        .then_some(def_id)
}

fn assignment_target_type(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
) -> Option<radix_types::TypeId> {
    match &lhs.kind {
        HirExpressionKind::Path(def_id) => codegen.binding_type(*def_id).or(lhs.ty),
        HirExpressionKind::Field(object, field) => match &object.kind {
            HirExpressionKind::Path(def_id) if codegen.is_struct_def(*def_id) => {
                codegen.struct_field_type(*def_id, *field).or(lhs.ty)
            }
            _ => object
                .ty
                .and_then(|ty| {
                    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                        Type::Struct(def_id) => codegen.struct_field_type(*def_id, *field),
                        _ => None,
                    }
                })
                .or(lhs.ty),
        },
        _ => lhs.ty,
    }
}

/// Emit `target ↤ source` (conversion-directed assignment) in Go.
///
/// The destination mirrors ordinary `←` shapes (map/array index, tensor
/// `.Ponde`, plain place) and the right side is the `↦` conversion expression
/// through [`generate_conversio_expr`] — never a Go cast of the raw source and
/// never a constructor syntax. `⊥` default travels with the conversion.
pub(super) fn generate_conversio_assign_expr(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    super::reject_narrowed_union_subplace(codegen, target)?;
    if let HirExpressionKind::Index(object, index) = &target.kind {
        if let Some(part) = tuple_element_part(codegen, target, object, index) {
            write_tuple_element_target(codegen, object, index, part, writer)?;
            generate_conversio_expr(codegen, source, target_ty, &[], recovery, writer)?;
            return write_tuple_element_close(codegen, part, writer);
        }
        if matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Map(_, _) | Type::Array(_) | Type::BoundedArray { .. })
        ) {
            generate_expr(codegen, object, writer)?;
            writer.write("[");
            write_assign_index(codegen, object, index, writer)?;
            writer.write("] = ");
            return generate_conversio_expr(codegen, source, target_ty, &[], recovery, writer);
        }
        if matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Tensor(_, _))
        ) {
            let receiver = open_tensor_write_receiver(codegen, object, writer)?;
            writer.write(".Ponde(");
            emit_tensor_bracket_index(codegen, index, writer)?;
            writer.write(", ");
            generate_conversio_expr(codegen, source, target_ty, &[], recovery, writer)?;
            writer.write(")");
            close_tensor_write_receiver(receiver, writer);
            return Ok(());
        }
    }
    // Right-associated chain: `a ↤ b ↤ src` lowers to `a ↤ (b ↤ src)`, so this
    // node's `source` is itself a ConversioAssign. Go assignments are
    // statements, not expressions — `a = b = …` is not valid Go — and Go has
    // no block expressions (`{ …; x }` is not an expression), so the chain
    // cannot be nested inline. Emit the chain as sequential statements: the
    // inner store runs first (source converted exactly once into the inner
    // place), then the inner place feeds the outer store; differing link types
    // convert the stored value on the outer link (the outer `⊥` default
    // applies there). The statement wrapper terminates Go statements with a
    // newline, so the chain branch only separates the two statements and never
    // appends a terminator itself. Expression-position chains stay
    // unrepresentable in Go (assignments are not expressions); the sequential
    // form is emitted regardless, matching statement-position usage.
    if let HirExpressionKind::ConversionAssign {
        target: inner_target,
        source: inner_source,
        recovery: inner_recovery,
        ..
    } = &source.kind
    {
        let inner_target_ty = source
            .ty
            .or_else(|| assignment_target_type(codegen, inner_target));
        let Some(inner_target_ty) = inner_target_ty else {
            return Err(CodegenError {
                message: "conversio-assign destination type unresolved".to_owned(),
                args: Vec::new(),
            });
        };
        generate_conversio_assign_expr(
            codegen,
            inner_target,
            inner_source,
            inner_target_ty,
            inner_recovery.as_deref(),
            writer,
        )?;
        writer.newline();
        generate_assign_place(codegen, target, writer)?;
        writer.write(" = ");
        return if source
            .ty
            .is_some_and(|inner_ty| codegen.types.equals(target_ty, inner_ty))
        {
            generate_expr(codegen, inner_target, writer)
        } else {
            generate_conversio_expr(codegen, inner_target, target_ty, &[], recovery, writer)
        };
    }
    generate_assign_place(codegen, target, writer)?;
    writer.write(" = ");
    generate_conversio_expr(codegen, source, target_ty, &[], recovery, writer)
}

/// Whether a unary `-` operand is a signed number carrier that can overflow
/// (`-min`); includes the decimal carriers (`d64` rides `int64`).
fn neg_operand_is_signed_numerus(operand: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    match operand
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Int)) => true,
        Some(Type::SizedNumeric(Primitive::Int, width)) => {
            width.is_signed_int() || width.is_decimal()
        }
        _ => false,
    }
}

/// Emit `-operand` on the checked number carrier.
///
/// FORK-2 (2fb79900): `-min` overflows every signed number width; Go's unary
/// minus wraps silently at the edge, so trap on it. The operand is cast to the
/// carrier so untyped literals bind at the declared width (Go untyped constants
/// default to `int`).
fn generate_checked_numerus_neg(
    codegen: &GoCodegen<'_>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = match operand
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Int)) => CheckedNumerusWidth::Bare,
        Some(Type::SizedNumeric(Primitive::Int, width)) => CheckedNumerusWidth::Sized(*width),
        _ => {
            return Err(CodegenError {
                message: "signed numerus neg operand lost its numerus type".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let (go_ty, _, max) = numerus_carrier(width)?;
    // A negated integer literal is one constant: `-128` at int8 must not first
    // materialize `int8(128)`, which overflows the carrier.
    if let HirExpressionKind::Literal(HirLiteral::Int(magnitude)) = &operand.kind
        && !matches!(width, CheckedNumerusWidth::Sized(w) if w.is_decimal())
    {
        writer.write(&format!("{go_ty}(-{magnitude})"));
        return Ok(());
    }
    writer.write("func() ");
    writer.write(go_ty);
    writer.write(" { value := ");
    writer.write(go_ty);
    writer.write("(");
    generate_expr(codegen, operand, writer)?;
    writer.write("); min := -");
    writer.write(max);
    writer.write(" - 1; ");
    writer.write(&format!(
        "if value == min {{ {} }}; return -value }}()",
        crate::trap_form::fail(codegen, "integer overflow")
    ));
    Ok(())
}

/// Whether a unary `-` operand is decimal-typed, an alias of a decimal
/// included.
fn is_decimal_operand(codegen: &GoCodegen<'_>, operand: &HirExpression) -> bool {
    operand.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        )
    })
}

/// D11.7: negation is exact; the store rounds.
fn generate_decimal_neg(
    codegen: &GoCodegen<'_>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!(
        "{}({}(",
        codegen.rt_helper(&DEC_STORE)?,
        codegen.rt_helper(&DEC_NEG)?
    ));
    super::decimal::write_dec(codegen, operand, writer)?;
    writer.write("), \"\", \"\")");
    Ok(())
}

pub(super) fn generate_unary_expr(
    codegen: &GoCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(op, HirUnOp::Neg | HirUnOp::Not)
        && operand.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
            )
        })
    {
        let Some(result_ty) = operand.ty else {
            return Err(CodegenError {
                message: "lista unary lift result type is missing".to_owned(),
                args: Vec::new(),
            });
        };
        let go_ty = types::type_to_go(codegen, result_ty)?;
        let element_ty = lista_element_type(codegen.types.get(result_ty), codegen.types);
        let checked_neg_width = if matches!(op, HirUnOp::Neg) {
            element_ty.and_then(|element| {
                match normalize_receiver_type(codegen.types.get(element), codegen.types) {
                    Type::Primitive(Primitive::Int) => Some(CheckedNumerusWidth::Bare),
                    Type::SizedNumeric(Primitive::Int, width) if width.is_signed_int() => {
                        Some(CheckedNumerusWidth::Sized(*width))
                    }
                    _ => None,
                }
            })
        } else {
            None
        };
        let neg_bounds = checked_neg_width.map(numerus_carrier).transpose()?;
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { source := ");
        generate_expr(codegen, operand, writer)?;
        writer.write("; out := make(");
        writer.write(&go_ty);
        writer.write(", len(source)); for i, value := range source { out[i] = ");
        if matches!(op, HirUnOp::Not) {
            writer.write("!value");
        } else if let Some((go_element, _, max)) = neg_bounds {
            writer.write("func() ");
            writer.write(go_element);
            writer.write(" { min := -");
            writer.write(max);
            writer.write(" - 1; if value == min { ");
            writer.write(&crate::trap_form::fail(codegen, "integer overflow"));
            writer.write(" }; return -value }()");
        } else {
            writer.write("-value");
        }
        writer.write(" }; return out }()");
        return Ok(());
    }
    if matches!(op, HirUnOp::Neg) && emit_matrix_neg(codegen, operand.ty, operand, writer)? {
        return Ok(());
    }
    if matches!(op, HirUnOp::Not) {
        if matrix_element(codegen, operand.ty).is_some() {
            return Err(matrix_lift_error("not", false, true));
        }
        if vector_element(codegen, operand.ty).is_some() {
            let Some(result_ty) = operand.ty else {
                return Err(CodegenError {
                    message: "vector logical negation result type is missing".to_owned(),
                    args: Vec::new(),
                });
            };
            let Some(element) = vector_element(codegen, Some(result_ty)) else {
                return Err(vector_lift_error("not", false, true));
            };
            let result_go = types::type_to_go(codegen, result_ty)?;
            let element_go = types::type_to_go(codegen, element)?;
            writer.write("func() ");
            writer.write(&result_go);
            writer.write(" { source := ");
            generate_expr(codegen, operand, writer)?;
            writer.write(".AdLista(); out := make([]");
            writer.write(&element_go);
            writer.write(", len(source)); for i, value := range source { out[i] = !value }; return rt.VectorFromList[");
            writer.write(&element_go);
            writer.write("](out, len(source)) }()");
            return Ok(());
        }
        if tensor_element(codegen, operand.ty).is_some() {
            let Some(element) = tensor_element(codegen, operand.ty) else {
                return Err(CodegenError {
                    message: "tensor logical negation element type is missing".to_owned(),
                    args: Vec::new(),
                });
            };
            let element_go = types::type_to_go(codegen, element)?;
            writer.write("(");
            generate_narrowed_use_expr(codegen, operand, writer)?;
            writer.write(").Mappa(func(faberLane ");
            writer.write(&element_go);
            writer.write(") ");
            writer.write(&element_go);
            writer.write(" { return !faberLane })");
            return Ok(());
        }
    }
    // The shaped negation rows: `-t` / `-v` fill a fresh carrier lane by lane.
    if matches!(op, HirUnOp::Neg)
        && matches!(
            shaped_family(codegen, operand.ty),
            Some(Shaped::Tensor(_)) | Some(Shaped::Vector(_))
        )
    {
        generate_narrowed_use_expr(codegen, operand, writer)?;
        writer.write(".Negata()");
        return Ok(());
    }
    match op {
        HirUnOp::Neg if is_decimal_operand(codegen, operand) => {
            generate_decimal_neg(codegen, operand, writer)?;
        }
        HirUnOp::Neg if neg_operand_is_signed_numerus(operand, codegen) => {
            generate_checked_numerus_neg(codegen, operand, writer)?;
        }
        HirUnOp::Neg if super::literal::is_positive_zero_literal(operand) => {
            // `math.Copysign` answers `float64`; a sized-float slot (an `f32`
            // store or a `*f32` wrapper) needs the carrier spelled here.
            let carrier = operand.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::SizedNumeric(Primitive::Float, width) if !width.is_decimal() => {
                        Some(types::type_to_go(codegen, ty).ok())
                    }
                    Type::PolicyFloat(_, _) => Some(types::type_to_go(codegen, ty).ok()),
                    _ => None,
                }
            });
            if let Some(Some(carrier)) =
                carrier.filter(|carrier| carrier.as_deref() != Some("float64"))
            {
                writer.write(&carrier);
                writer.write("(");
                writer.write(super::literal::GO_NEGATIVE_ZERO);
                writer.write(")");
            } else {
                writer.write(super::literal::GO_NEGATIVE_ZERO);
            }
        }
        HirUnOp::Neg => {
            writer.write("-");
            generate_narrowed_use_expr(codegen, operand, writer)?;
        }
        HirUnOp::Not => {
            writer.write("!");
            generate_narrowed_use_expr(codegen, operand, writer)?;
        }
        // A raw-bits complement flips exactly N bits: the operand is cast to
        // the unsigned carrier first, so an untyped literal never becomes a
        // negative Go constant.
        HirUnOp::BitNot
            if let Some(Type::Bits(width)) = operand
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)) =>
        {
            let carrier = types::bits_carrier(*width);
            writer.write(&format!("^{carrier}("));
            generate_expr(codegen, operand, writer)?;
            writer.write(")");
        }
        HirUnOp::BitNot => {
            writer.write("^");
            generate_expr(codegen, operand, writer)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ops_test.rs"]
mod tests;

/// Index slot of an `obj[index] ← value` write: a map key goes through the
/// shared key emission (composite `iuncta` keys, D3.2); a list index stays
/// the plain expression.
pub(super) fn write_assign_index(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(Type::Map(key_ty, _)) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        return super::generate_map_key_expr(codegen, index, *key_ty, writer);
    }
    generate_expr(codegen, index, writer)
}

/// The lane-wise shaped extremum over a shaped peer (`t.maximus(u)`,
/// `v.minimus(w)`): the carriers widen to the result's element first, the
/// exact ether's join, and the lane kernel picks per lane. `Ok(true)` when
/// spelled.
pub(super) fn try_generate_shaped_extremum(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    peer: &HirExpression,
    method_name: &str,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method = match super::method_intrinsic(method_name) {
        Some(radix_intrinsics::IntrinsicId::Maximum) => "Maxima",
        Some(radix_intrinsics::IntrinsicId::Minimum) => "Minima",
        _ => return Ok(false),
    };
    let Some(left) = shaped_family(codegen, receiver.ty) else {
        return Ok(false);
    };
    let right = shaped_family(codegen, peer.ty);
    let result_element = match result_ty.map(|ty| shaped_family(codegen, Some(ty))) {
        Some(Some(Shaped::Tensor(element))) | Some(Some(Shaped::Vector(element))) => Some(element),
        _ => None,
    };
    let Some(right) = right else {
        // A scalar peer broadcasts into the receiver's carrier (widened to
        // the join element first).
        let element = result_element.unwrap_or(match left {
            Shaped::Tensor(element) => element,
            Shaped::Vector(element) => element,
        });
        let element_go = types::type_to_go(codegen, element)?;
        let widened = match (left, result_element) {
            (Shaped::Tensor(from), Some(result)) if from != result => {
                generate_tensor_as_element(codegen, receiver, result, writer)?;
                true
            }
            _ => false,
        };
        if !widened {
            generate_expr(codegen, receiver, writer)?;
        }
        writer.write(".");
        writer.write(method);
        writer.write("(");
        match left {
            Shaped::Tensor(_) => {
                writer.write("rt.TensorTensor[");
                writer.write(&element_go);
                writer.write("]{}.Crea(");
                write_broadcast_scalar(codegen, peer, element, writer)?;
                writer.write(", ");
                generate_magnitudes_of(codegen, receiver, writer)?;
                writer.write(")")
            }
            Shaped::Vector(_) => {
                writer.write("rt.VectorReple[");
                writer.write(&element_go);
                writer.write("](");
                write_broadcast_scalar(codegen, peer, element, writer)?;
                writer.write(", ");
                generate_longitudo_of(codegen, receiver, writer)?;
                writer.write(")")
            }
        }
        writer.write(")");
        return Ok(true);
    };
    let same_family = matches!(
        (left, right),
        (Shaped::Tensor(_), Shaped::Tensor(_)) | (Shaped::Vector(_), Shaped::Vector(_))
    );
    if !same_family {
        return Ok(false);
    }
    let widened_receiver = match (left, result_element) {
        (Shaped::Tensor(element), Some(result)) if element != result => {
            generate_tensor_as_element(codegen, receiver, result, writer)?;
            true
        }
        _ => false,
    };
    if !widened_receiver {
        generate_expr(codegen, receiver, writer)?;
    }
    writer.write(".");
    writer.write(method);
    writer.write("(");
    match (right, result_element) {
        (Shaped::Tensor(element), Some(result)) if element != result => {
            generate_tensor_as_element(codegen, peer, result, writer)?
        }
        _ => generate_expr(codegen, peer, writer)?,
    }
    writer.write(")");
    Ok(true)
}
