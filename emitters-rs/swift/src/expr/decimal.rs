//! Exact decimal emission for the Swift tier (D11.7, delivery rulings 19-20).
//!
//! An unstored decimal computation is emitted as an exact `FaberDec`
//! (`Int128` carrier and scale) through the `faberDec*` helpers; only a store
//! rounds half-even to scale 8 and traps outside `Int64`. Consumers that read
//! a value without storing it (display, comparison, conversion sources,
//! operands of further arithmetic) take the exact value.

use super::generate_expr;
use crate::SwiftCodegen;
use radix_codegen_shared::decimal::{
    ExactDecimal, decimal_expr_width, decimal_leaf_scale, exact_decimal, is_decimal_computation,
    yields_exact_decimal_tail,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirBinOp, HirBlock, HirExpression, HirExpressionKind};
use radix_intrinsics::IntrinsicId;

fn is_array_place(codegen: &SwiftCodegen<'_>, base: &HirExpression) -> bool {
    super::collection::is_checked_array_object(codegen, base)
        || base.ty.is_some_and(|ty| {
            matches!(
                codegen.ty(codegen.types.peel_access_marker(ty).1),
                radix_types::Type::Vector(..)
            )
        })
}

fn is_optional_map_index(
    codegen: &SwiftCodegen<'_>,
    base: &HirExpression,
    expr: &HirExpression,
) -> bool {
    base.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(codegen.types.peel_access_marker(ty).1),
            radix_types::Type::Map(..)
        )
    }) && expr.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(codegen.types.peel_access_marker(ty).1),
            radix_types::Type::Option(_)
        )
    })
}

fn optional_index_type<'a>(
    codegen: &'a SwiftCodegen<'_>,
    base: &HirExpression,
) -> Option<&'a radix_types::Type> {
    let mut ty = base.ty?;
    loop {
        match codegen.types.get(ty) {
            radix_types::Type::Ref(_, inner) | radix_types::Type::Alias(_, inner) => ty = *inner,
            radix_types::Type::Option(inner) => {
                ty = *inner;
                break;
            }
            _ => return None,
        }
    }
    loop {
        match codegen.types.get(ty) {
            radix_types::Type::Ref(_, inner) | radix_types::Type::Alias(_, inner) => ty = *inner,
            other => return Some(other),
        }
    }
}

fn supports_optional_index(
    codegen: &SwiftCodegen<'_>,
    base: &HirExpression,
    index: &HirExpression,
) -> bool {
    match optional_index_type(codegen, base) {
        Some(
            radix_types::Type::Array(_)
            | radix_types::Type::BoundedArray { .. }
            | radix_types::Type::Vector(..)
            | radix_types::Type::Matrix(..),
        ) => true,
        Some(radix_types::Type::Tensor(..)) => codegen.lane_launch().is_none(),
        Some(radix_types::Type::Map(..)) => true,
        Some(radix_types::Type::Tuple(_)) => matches!(
            index.kind,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(_))
        ),
        _ => false,
    }
}

pub(super) fn is_stable_place(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(base, _) => is_stable_place(codegen, base),
        HirExpressionKind::NonNull(
            base,
            radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_),
        ) => is_stable_place(codegen, base),
        HirExpressionKind::NonNull(base, radix_hir::HirNonNullKind::Index(index)) => {
            is_stable_place(codegen, base) && supports_optional_index(codegen, base, index)
        }
        HirExpressionKind::Index(base, index) => {
            is_stable_place(codegen, base)
                && (is_array_place(codegen, base)
                    || super::collection::matrix_type_parts(codegen, base.ty).is_some()
                    // Lane launches use snapshot reads and logged writes, not
                    // the live reference carrier used by this place lowering.
                    || (codegen.lane_launch().is_none()
                        && base
                            .ty
                            .is_some_and(|ty| super::collection::is_tensor_type(codegen, ty)))
                    || super::collection::map_read_unwraps(codegen, base, expr.ty)
                    || is_optional_map_index(codegen, base, expr)
                    || super::collection::tuple_position(codegen, base, index).is_some())
        }
        _ => false,
    }
}

/// Bind the reference carrier and coordinates once; a computed cell keeps
/// subsequent reads and the rounded store on the same checked tensor place.
fn bind_tensor_cell(
    codegen: &SwiftCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
    place: &mut String,
    next: &mut usize,
) -> Result<(), CodegenError> {
    let id = *next;
    *next += 1;
    writer.write(&format!(
        "let __dec_tensor{id} = {place}; let __dec_index{id} = "
    ));
    super::collection::write_tensor_indices(codegen, index, writer)?;
    codegen.uses_trap_helpers.set(true);
    let read = super::collection::TENSOR_CHECKED_READ;
    let write = super::collection::TENSOR_CHECKED_WRITE;
    writer.write(&format!("; var __dec_cell{id}: Int64 {{ get {{ switch __dec_tensor{id}.{read}(__dec_index{id}) {{ case .success(let v): return v; case .failure(let e): faberFail(e, 70) }} }} set {{ if case .failure(let e) = __dec_tensor{id}.{write}(__dec_index{id}, newValue) {{ faberFail(e, 70) }} }} }}; _ = __dec_cell{id}; "));
    *place = format!("__dec_cell{id}");
    Ok(())
}

fn bind_place(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    place: &mut String,
    next: &mut usize,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Path(_) => {
            let mut tmp = CodeWriter::new();
            generate_expr(codegen, expr, &mut tmp)?;
            place.push_str(&tmp.finish());
        }
        HirExpressionKind::Field(base, field) => {
            bind_place(codegen, base, writer, place, next)?;
            place.push('.');
            place.push_str(&crate::ident::swift_ident(codegen.resolve_symbol(*field)));
        }
        HirExpressionKind::NonNull(base, chain) => {
            bind_place(codegen, base, writer, place, next)?;
            codegen.uses_trap_helpers.set(true);
            place.push_str(".faberUnwrapped");
            writer.write(&format!("_ = {place}; "));
            match chain {
                radix_hir::HirNonNullKind::Member(field) => {
                    place.push('.');
                    place.push_str(&crate::ident::swift_ident(codegen.resolve_symbol(*field)));
                }
                radix_hir::HirNonNullKind::Index(index) => {
                    let kind = optional_index_type(codegen, base);
                    if matches!(kind, Some(radix_types::Type::Tensor(..))) {
                        bind_tensor_cell(codegen, index, writer, place, next)?;
                    } else if let (
                        Some(radix_types::Type::Tuple(elements)),
                        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(position)),
                    ) = (kind, &index.kind)
                    {
                        if elements.len() != 1 || *position != 0 {
                            place.push_str(&format!(".{position}"));
                        }
                    } else {
                        let name = format!("__dec_index{}", *next);
                        *next += 1;
                        writer.write(&format!("let {name} = "));
                        match kind {
                            Some(radix_types::Type::Matrix(..)) => {
                                super::collection::write_tensor_indices(codegen, index, writer)?
                            }
                            Some(radix_types::Type::Map(key, _))
                                if super::inf::is_inf_type(codegen, *key) =>
                            {
                                super::inf::write_inf_operand(codegen, index, writer)?
                            }
                            Some(radix_types::Type::Map(..)) => {
                                generate_expr(codegen, index, writer)?
                            }
                            _ => {
                                super::exact::generate_index_operand(codegen, base, index, writer)?
                            }
                        }
                        writer.write("; ");
                        match kind {
                            Some(radix_types::Type::Matrix(..)) => {
                                place.push_str(&format!("[{name}]"))
                            }
                            Some(radix_types::Type::Map(_, value)) => {
                                if matches!(
                                    codegen.ty(codegen.types.peel_access_marker(*value).1),
                                    radix_types::Type::Option(_)
                                ) {
                                    place.push_str(&format!("[{name}].faberUnwrapped"));
                                } else {
                                    place.push_str(&format!("[{name}].faberMapValue"));
                                }
                            }
                            _ => place.push_str(&format!("[faberChecked: {name}]")),
                        }
                        writer.write(&format!("_ = {place}; "));
                    }
                }
                _ => {}
            }
        }
        HirExpressionKind::Index(base, index) => {
            bind_place(codegen, base, writer, place, next)?;
            if let Some((position, arity)) = super::collection::tuple_position(codegen, base, index)
            {
                if arity != 1 || position != 0 {
                    place.push_str(&format!(".{position}"));
                }
            } else if base
                .ty
                .is_some_and(|ty| super::collection::is_tensor_type(codegen, ty))
            {
                bind_tensor_cell(codegen, index, writer, place, next)?;
            } else {
                let name = format!("__dec_index{}", *next);
                *next += 1;
                writer.write(&format!("let {name} = "));
                if super::collection::matrix_type_parts(codegen, base.ty).is_some() {
                    super::collection::write_tensor_indices(codegen, index, writer)?;
                } else {
                    super::exact::generate_index_operand(codegen, base, index, writer)?;
                }
                writer.write("; ");
                codegen.uses_trap_helpers.set(true);
                if is_array_place(codegen, base) {
                    place.push_str(&format!("[faberChecked: {name}]"));
                } else if super::collection::matrix_type_parts(codegen, base.ty).is_some() {
                    place.push_str(&format!("[{name}]"));
                } else if is_optional_map_index(codegen, base, expr) {
                    place.push_str(&format!("[{name}].faberUnwrapped"));
                } else {
                    place.push_str(&format!("[{name}].faberMapValue"));
                }
                // Resolve each projection before evaluating the next index or RHS.
                writer.write(&format!("_ = {place}; "));
            }
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Swift decimal mutator requires a stable place",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "swift_failable_scalar_arith_unsupported",
                )],
            ));
        }
    }
    Ok(())
}

/// Whether `expr` is a decimal-typed expression (stored or computed).
pub(super) fn is_decimal(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    decimal_expr_width(expr, codegen.types).is_some()
}

/// Map the direct superscript power glyph marker to `"power"` for decimal dispatch.
fn normalize_decimal_method(name: &str) -> &str {
    if name == "__faber_glyph_power:direct" {
        "power"
    } else {
        name
    }
}

/// Whether `expr` is unstored decimal arithmetic, or a branching construct
/// whose tails are (n5c): a store rounds the whole once.
pub(super) fn is_computation(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    is_decimal_computation(expr, codegen.types, codegen.interner())
        || matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if is_decimal(codegen, receiver) && matches!(IntrinsicId::from_canonical_key(normalize_decimal_method(codegen.resolve_symbol(*method))), Some(IntrinsicId::Power | IntrinsicId::Divided | IntrinsicId::Modulo | IntrinsicId::ShiftedLeft | IntrinsicId::ShiftedRight)) && args.len() == 1)
        || matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)) == Some(IntrinsicId::Abs) && args.is_empty() && is_decimal(codegen, receiver) && is_computation(codegen, receiver))
        || matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)) == Some(IntrinsicId::Sqrt) && args.is_empty() && is_decimal(codegen, receiver))
        || exact_branching(codegen, expr)
}

/// Whether `expr` is a block, conditional or `discerne` whose branch tails
/// carry unstored decimal arithmetic and that `write_dec_branching` can emit.
/// A `si` the value-conditional closure cannot wrap (a `cape` handler, a
/// missing `else`, a leaving statement) and a breakable block keep the stored
/// form.
fn exact_branching(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let shape = match &expr.kind {
        HirExpressionKind::Block(block) => block.breakable.is_none(),
        HirExpressionKind::If { .. } => {
            super::control::value_if_swift_type(codegen, expr).is_some()
        }
        HirExpressionKind::Match { .. } => true,
        _ => false,
    };
    shape && yields_exact_decimal_tail(expr, codegen.types, codegen.interner())
}

/// Emit a block, conditional or `discerne` as an exact `FaberDec`: an
/// immediately invoked closure whose branch tails return through `write_dec`,
/// so nothing rounds inside a branch.
fn write_dec_branching(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ () -> FaberDec in");
    match &expr.kind {
        HirExpressionKind::Block(block) => {
            writer.writeln("");
            let mut result = Ok(());
            writer.indented(|writer| result = write_exact_body(codegen, block, writer));
            result?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            else_block,
            ..
        } => {
            writer.write(" if ");
            generate_expr(codegen, cond, writer)?;
            writer.write(" ");
            write_exact_branch(codegen, then_block, writer)?;
            if let Some(else_block) = else_block {
                writer.write(" else ");
                write_exact_branch(codegen, else_block, writer)?;
            }
            writer.write(" ");
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            writer.writeln("");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = super::control::generate_exact_decimal_discerne(
                    codegen, scrutinees, arms, writer,
                );
            });
            result?;
        }
        _ => {
            return Err(CodegenError {
                message: "exact decimal branching called for a non-branching expression".to_owned(),
                args: Vec::new(),
            });
        }
    }
    writer.write("}()");
    Ok(())
}

/// A braced branch whose tail returns an exact `FaberDec`.
fn write_exact_branch(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| result = write_exact_body(codegen, block, writer));
    result?;
    writer.write("}");
    Ok(())
}

/// A block's statements, then its tail as `return` of an exact `FaberDec`
/// (the body of an exact-decimal closure or `switch` arm).
pub(super) fn write_exact_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for stmt in &block.statements {
        crate::stmt::generate_stmt(codegen, stmt, writer)?;
    }
    if let Some(tail) = &block.expr {
        writer.write("return ");
        write_dec(codegen, tail, writer)?;
        writer.newline();
    }
    Ok(())
}

/// A `switch` arm body whose value returns as an exact `FaberDec`.
pub(super) fn write_exact_arm_body(
    codegen: &SwiftCodegen<'_>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Block(block) = &body.kind {
        return write_exact_body(codegen, block, writer);
    }
    writer.write("return ");
    write_dec(codegen, body, writer)?;
    writer.newline();
    Ok(())
}

/// Emit `expr` as an exact `FaberDec`.
pub(super) fn write_dec(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if exact_branching(codegen, expr) {
        return write_dec_branching(codegen, expr, writer);
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && let raw_name = codegen.resolve_symbol(*method)
        && IntrinsicId::from_canonical_key(normalize_decimal_method(raw_name))
            == Some(IntrinsicId::Power)
        && is_decimal(codegen, receiver)
        && let [arg] = args.as_slice()
    {
        return write_decimal_power(
            codegen,
            receiver,
            &arg.expr,
            raw_name == "__faber_glyph_power:direct",
            writer,
        );
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && matches!(
            IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)),
            Some(IntrinsicId::Divided | IntrinsicId::Modulo)
        )
        && is_decimal(codegen, receiver)
        && let [arg] = args.as_slice()
    {
        return write_decimal_division(
            codegen,
            receiver,
            &arg.expr,
            IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
                == Some(IntrinsicId::Divided),
            writer,
        );
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && matches!(
            IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)),
            Some(IntrinsicId::ShiftedLeft | IntrinsicId::ShiftedRight)
        )
        && is_decimal(codegen, receiver)
        && let [arg] = args.as_slice()
    {
        return write_decimal_shift(
            codegen,
            receiver,
            &arg.expr,
            IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
                == Some(IntrinsicId::ShiftedRight),
            writer,
        );
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            == Some(IntrinsicId::Sqrt)
        && args.is_empty()
        && is_decimal(codegen, receiver)
    {
        writer.write("faberDecSqrt(");
        write_dec(codegen, receiver, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            == Some(IntrinsicId::Abs)
        && args.is_empty()
        && is_decimal(codegen, receiver)
        && is_computation(codegen, receiver)
    {
        writer.write("faberDecAbs(");
        write_dec(codegen, receiver, writer)?;
        writer.write(")");
        return Ok(());
    }
    match exact_decimal(expr, codegen.types) {
        ExactDecimal::Binary(op, lhs, rhs) => write_dec_binary(codegen, op, lhs, rhs, writer),
        ExactDecimal::Neg(operand) => {
            writer.write("faberDecNeg(");
            write_dec(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        }
        ExactDecimal::Leaf(leaf) => {
            // A written integer constant in a decimal slot joins by exact value
            // at scale 0 (`a + 1` is `a + 1`, not `a + 10⁻⁸`).
            let written = super::literal::written_decimal_int_literal(leaf, codegen);
            writer.write(
                if written.is_some() || decimal_leaf_scale(leaf, codegen.types) == 0 {
                    "faberDecInt(Int128("
                } else {
                    "faberDecOf(Int64("
                },
            );
            generate_expr(codegen, leaf, writer)?;
            writer.write("))");
            Ok(())
        }
    }
}

/// Emit `lhs op rhs` as an exact decimal.
pub(super) fn write_dec_binary(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let helper = match op {
        HirBinOp::Add => "faberDecAdd(",
        HirBinOp::Sub => "faberDecSub(",
        HirBinOp::Mul => "faberDecMul(",
        // `÷` over decimals is `/` (d11-6 ruling 15).
        HirBinOp::Div | HirBinOp::TrueDiv => "faberDecDiv(",
        HirBinOp::Mod => "faberDecRem(",
        _ => {
            return Err(CodegenError {
                message: "decimal binary called for non-arithmetic operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    writer.write(helper);
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `expr` as a stored `Int64` carrier: a leaf is already stored, a
/// computation rounds half-even at the store with the trap text of `at`.
pub(super) fn write_stored(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    at: &str,
    inferred: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !is_computation(codegen, expr) {
        return generate_expr(codegen, expr, writer);
    }
    writer.write("faberDecStore(");
    write_dec(codegen, expr, writer)?;
    writer.write(&format!(", {at:?}, {inferred:?})"));
    Ok(())
}

/// Emit the exact decimal's shortest text (D2.6).
pub(super) fn write_display(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("faberDecFmt(");
    write_dec(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit the exact decimal as a `Double` (`carrier / 10^scale`).
pub(super) fn write_dec_f64(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("faberDecF64(");
    write_dec(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// The numeric methods `absolutum`, `signum` and `potentia` on a stored `d64`
/// receiver, which is a scale-8 `Int64` carrier and has no Swift members.
///
/// `absolutum` and `signum` work at the carrier (the sign is the decimal
/// `-1`/`0`/`1`, not the raw scaled integer). `potentia` multiplies exactly in
/// the `FaberDec` domain and rounds half-even once, at the store.
pub(super) fn try_generate_decimal_method(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_decimal_receiver = receiver.ty.is_some_and(|ty| {
        matches!(
            codegen.types.get(ty),
            radix_types::Type::Primitive(radix_types::Primitive::Decimal)
        ) || matches!(
            codegen.types.get(ty),
            radix_types::Type::SizedNumeric(radix_types::Primitive::Int, width)
                if width.is_decimal()
        )
    });
    if !is_decimal_receiver {
        return Ok(false);
    }
    let method_id = IntrinsicId::from_canonical_key(normalize_decimal_method(method_name));
    match method_id {
        Some(IntrinsicId::Abs) if args.is_empty() => {
            writer.write("{ () -> Int64 in let v: Int64 = ");
            write_stored(codegen, receiver, "expression result", "", writer)?;
            writer.write(
                "; return v < 0 ? faberDecStore(faberDecNeg(faberDecOf(v)), \"expression result\", \"\") : v }()",
            );
        }
        Some(IntrinsicId::Sign) if args.is_empty() => {
            writer.write("{ () -> Int64 in let v = ");
            write_dec(codegen, receiver, writer)?;
            writer.write("; return v.c > 0 ? 100000000 : (v.c < 0 ? -100000000 : 0) }()");
        }
        _ if matches!(method_id, Some(IntrinsicId::Divided | IntrinsicId::Modulo))
            && args.len() == 1 =>
        {
            writer.write("faberDecStore(");
            write_decimal_division(
                codegen,
                receiver,
                &args[0].expr,
                method_id == Some(IntrinsicId::Divided),
                writer,
            )?;
            writer.write(", \"expression result\", \"\")");
        }
        _ if matches!(
            method_id,
            Some(IntrinsicId::ShiftedLeft | IntrinsicId::ShiftedRight)
        ) && args.len() == 1 =>
        {
            writer.write("faberDecStore(");
            write_decimal_shift(
                codegen,
                receiver,
                &args[0].expr,
                method_id == Some(IntrinsicId::ShiftedRight),
                writer,
            )?;
            writer.write(", \"expression result\", \"\")");
        }
        _ if matches!(
            method_id,
            Some(IntrinsicId::Divide | IntrinsicId::ModuloAssign)
        ) && args.len() == 1
            && is_stable_place(codegen, receiver) =>
        {
            codegen.uses_runtime_error.set(true);
            let unhandled = !codegen.in_call_default.get() && !codegen.can_throw();
            if unhandled {
                codegen.uses_try_bang.set(true);
                codegen.uses_trap_helpers.set(true);
                writer.write("faberTryBang { try ");
            } else if !codegen.in_call_default.get() {
                writer.write("try ");
            }
            writer.write("{ () throws -> Void in ");
            let mut place = String::new();
            codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
                bind_place(codegen, receiver, writer, &mut place, &mut 0)?;
                writer.write("let rhs = ");
                write_dec(codegen, &args[0].expr, writer)
            })?;
            writer.write("; let lhs = faberDecOf(");
            writer.write(&place);
            writer.write(
                "); if rhs.c == 0 { throw FaberRuntimeError.error(\"integer division failed\") }; ",
            );
            writer.write(&place);
            writer.write(" = faberDecStore(");
            writer.write(if method_id == Some(IntrinsicId::Divide) {
                "faberDecDiv(lhs, rhs)"
            } else {
                "faberDecRem(lhs, rhs)"
            });
            writer.write(", \"expression result\", \"\") }()");
            if unhandled {
                writer.write(" }");
            }
        }
        _ if matches!(
            method_id,
            Some(IntrinsicId::ShiftLeft | IntrinsicId::ShiftRight)
        ) && args.len() == 1
            && is_stable_place(codegen, receiver) =>
        {
            codegen.uses_runtime_error.set(true);
            let unhandled = !codegen.in_call_default.get() && !codegen.can_throw();
            if unhandled {
                codegen.uses_try_bang.set(true);
                codegen.uses_trap_helpers.set(true);
                writer.write("faberTryBang { try ");
            } else if !codegen.in_call_default.get() {
                writer.write("try ");
            }
            writer.write("{ () throws -> Void in ");
            let mut place = String::new();
            codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
                bind_place(codegen, receiver, writer, &mut place, &mut 0)?;
                writer.write("let rhs = ");
                write_dec(codegen, &args[0].expr, writer)
            })?;
            writer.write("; let lhs = faberDecOf(");
            writer.write(&place);
            writer.write(
                "); if rhs.c < 0 { throw FaberRuntimeError.error(\"negative shift count\") }; ",
            );
            writer.write(&place);
            writer.write(" = faberDecStore(faberDecShift(lhs, rhs, ");
            writer.write(if method_id == Some(IntrinsicId::ShiftRight) {
                "true"
            } else {
                "false"
            });
            writer.write("), \"expression result\", \"\") }()");
            if unhandled {
                writer.write(" }");
            }
        }
        Some(IntrinsicId::Power) if args.len() == 1 => {
            writer.write("faberDecStore(");
            write_decimal_power(
                codegen,
                receiver,
                &args[0].expr,
                method_name == "__faber_glyph_power:direct",
                writer,
            )?;
            writer.write(", \"expression result\", \"\")");
        }
        Some(IntrinsicId::Sqrt) if args.is_empty() => {
            writer.write("faberDecStore(faberDecSqrt(");
            write_dec(codegen, receiver, writer)?;
            writer.write("), \"expression result\", \"\")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Raise an exact decimal without rounding until its consumer stores it.
fn write_decimal_power(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    exponent: &HirExpression,
    direct_trap: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if direct_trap {
        codegen.uses_trap_helpers.set(true);
        writer.write(
            "{ (baseArg: FaberDec, nArg: Int64) -> FaberDec in \
             var base = baseArg; var n = nArg; \
             if n < 0 { faberFail(\"integer power failed: negative exponent\", 70) }; \
             var acc = faberDecOf(100000000); \
             while n > 0 { if n & 1 == 1 { acc = faberDecMul(acc, base) }; \
             if n > 1 { base = faberDecMul(base, base) }; n >>= 1 }; \
             return acc }(",
        );
        write_dec(codegen, receiver, writer)?;
        writer.write(", ");
        if is_decimal(codegen, exponent) {
            writer.write("faberDecToInt(");
            write_dec(codegen, exponent, writer)?;
            writer.write(")");
        } else {
            writer.write("Int64(");
            generate_expr(codegen, exponent, writer)?;
            writer.write(")");
        }
        writer.write(")");
        return Ok(());
    }
    codegen.uses_runtime_error.set(true);
    let unhandled = !codegen.in_call_default.get() && !codegen.can_throw();
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { try ");
    } else if !codegen.in_call_default.get() {
        writer.write("try ");
    }
    writer.write("{ () throws -> FaberDec in var base = ");
    codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
        write_dec(codegen, receiver, writer)?;
        writer.write("; var n: Int64 = ");
        if is_decimal(codegen, exponent) {
            writer.write("faberDecToInt(");
            write_dec(codegen, exponent, writer)?;
            writer.write(")");
        } else {
            writer.write("Int64(");
            generate_expr(codegen, exponent, writer)?;
            writer.write(")");
        }
        Ok(())
    })?;
    writer.write(
        "; if n < 0 { throw FaberRuntimeError.error(\"integer power failed: negative exponent\") }; \
         var acc = faberDecOf(100000000); \
         while n > 0 { if n & 1 == 1 { acc = faberDecMul(acc, base) }; \
         if n > 1 { base = faberDecMul(base, base) }; n >>= 1 }; \
         return acc }()",
    );
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

fn write_decimal_division(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    divisor: &HirExpression,
    divide: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_runtime_error.set(true);
    let unhandled = !codegen.in_call_default.get() && !codegen.can_throw();
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { try ");
    } else if !codegen.in_call_default.get() {
        writer.write("try ");
    }
    writer.write("{ () throws -> FaberDec in let lhs = ");
    codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
        write_dec(codegen, receiver, writer)?;
        writer.write("; let rhs = ");
        write_dec(codegen, divisor, writer)
    })?;
    writer.write(
        "; if rhs.c == 0 { throw FaberRuntimeError.error(\"integer division failed\") }; return ",
    );
    writer.write(if divide {
        "faberDecDiv(lhs, rhs)"
    } else {
        "faberDecRem(lhs, rhs)"
    });
    writer.write(" }()");
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

fn write_decimal_shift(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    count: &HirExpression,
    right: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_runtime_error.set(true);
    let unhandled = !codegen.in_call_default.get() && !codegen.can_throw();
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { try ");
    } else if !codegen.in_call_default.get() {
        writer.write("try ");
    }
    writer.write("{ () throws -> FaberDec in let lhs = ");
    codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
        write_dec(codegen, receiver, writer)?;
        writer.write("; let rhs = ");
        write_dec(codegen, count, writer)
    })?;
    writer.write("; if rhs.c < 0 { throw FaberRuntimeError.error(\"negative shift count\") }; return faberDecShift(lhs, rhs, ");
    writer.write(if right { "true" } else { "false" });
    writer.write(") }()");
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}
