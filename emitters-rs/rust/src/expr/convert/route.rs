//! Routed `↦` conversions for the Rust backend.
//!
//! Typecheck selects a [`HirConversionRoute`] for built-in `ordo` rows (D9.4).
//! An `ordo` lowers to a unit-variant Rust `enum`, so each row is a `match`:
//! the variant → discriminant / name rows cover every member, and the
//! `numerus ↦ Ordo` row yields an `Option` whose `None` arm follows the shared
//! conversion failure ladder (`⊥` default, `?` propagation, or `expect`).
//!
//! A registered `@ conversio` pair (D9.3) is a call to its function through
//! the ordinary call path, so propagation follows the call's own outcome
//! (`?`, handled match, or `expect`). A `⊥` default on a failable function
//! takes the raw `Result` and recovers with `unwrap_or_else`.

use super::super::call::write_call_without_outcome;
use super::super::conversion_outcome::{
    begin_handled_conversion_match, write_option_conversion_outcome, write_recovery_value,
};
use super::super::literal::write_rust_string_literal;
use super::{CodegenError, ExprEmitter, HirExpression, HirExpressionKind};
use radix_hir::{HirConversionRoute, HirEnumConversionMember, HirEnumConversionRow};
use radix_types::DefId;

const ENUM_NO_MEMBER: &str = "no enum member has this value";

pub(crate) fn generate_conversion_route_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    route: &HirConversionRoute,
    recovery: Option<&HirExpression>,
    conversion: &HirExpression,
) -> Result<(), CodegenError> {
    match route {
        HirConversionRoute::Enum { row, members } => {
            generate_order_conversion(emitter, source, *row, members, recovery)
        }
        HirConversionRoute::Function { def_id, failable } => {
            let call = HirConversionRoute::function_call(*def_id, source, conversion);
            match (failable, recovery, &call.kind) {
                (true, Some(recovery), HirExpressionKind::Call(callee, type_args, args, _)) => {
                    write_call_without_outcome(emitter, call.id, callee, type_args, args, call.ty)?;
                    emitter.writer.write(".unwrap_or_else(|_| ");
                    write_recovery_value(emitter, recovery)?;
                    emitter.writer.write(")");
                    Ok(())
                }
                _ => emitter.expr(&call),
            }
        }
    }
}

fn generate_order_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    row: HirEnumConversionRow,
    members: &[HirEnumConversionMember],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if row == HirEnumConversionRow::FromInt {
        super::super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
        let mark = begin_handled_conversion_match(emitter, recovery);
        // `i64::from` pins the scrutinee to `numerus` so an untyped literal
        // source cannot fall back to `i32` against the discriminant patterns.
        emitter.writer.write("(match i64::from(");
        emitter.expr(source)?;
        emitter.writer.write(") { ");
        for member in members {
            let Some(value) = member.value else {
                continue;
            };
            emitter.writer.write(&format!("{value} => Some("));
            write_variant_path(emitter, member.variant);
            emitter.writer.write("), ");
        }
        emitter.writer.write("_ => None })");
        return write_option_conversion_outcome(emitter, mark, recovery, ENUM_NO_MEMBER);
    }

    emitter.writer.write("(match &(");
    emitter.expr(source)?;
    emitter.writer.write(") { ");
    for member in members {
        write_variant_path(emitter, member.variant);
        emitter.writer.write(" => ");
        if row == HirEnumConversionRow::ToInt {
            let value = member.value.ok_or_else(|| CodegenError {
                message: "ordo ↦ numerus member lacks a discriminant".to_owned(),
                args: Vec::new(),
            })?;
            emitter.writer.write(&format!("{value}i64"));
        } else {
            emitter.writer.write("String::from(");
            let name = emitter.codegen.resolve_symbol(member.name).to_owned();
            write_rust_string_literal(&name, emitter.writer);
            emitter.writer.write(")");
        }
        emitter.writer.write(", ");
    }
    emitter.writer.write("})");
    Ok(())
}

pub(crate) fn write_variant_path(emitter: &mut ExprEmitter<'_, '_>, variant: DefId) {
    if let Some(info) = emitter.codegen.variant_info(variant) {
        let path = emitter.codegen.rust_type_path_for_def(info.enum_def);
        emitter.writer.write(&path);
        emitter.writer.write("::");
    }
    let name = emitter.codegen.resolve_def(variant).to_owned();
    emitter.writer.write(&name);
}

#[cfg(test)]
#[path = "route_test.rs"]
mod tests;
