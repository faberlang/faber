//! Routed `↦` conversions for the Swift backend.
//!
//! Typecheck selects a [`HirConversionRoute`] for built-in `ordo` rows (D9.4).
//! An `ordo` lowers to a Swift `enum` of plain cases, so each row is an
//! immediately applied closure around a `switch`: exhaustive over the cases
//! for the member → discriminant / name rows, and over the value for
//! `number ↦ Ordo`, whose `default` yields the `⊥` default or traps
//! (matching the Swift narrowing contract).
//!
//! A registered `@ conversion` pair (D9.3) is a call to its function. A
//! failable function's `⊥` default is lowered with Swift's `try?` and nil
//! coalescing; without a default the ordinary throwing-call path propagates
//! failure or aborts according to the surrounding Faber failure frame.

use super::generate_expr;
use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirConversionRoute, HirEnumConversionRow, HirExpression};

const ORDO_NO_MEMBER: &str = "no enum member has this value";

pub(super) fn generate_conversio_route_expr(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    route: &HirConversionRoute,
    recovery: Option<&HirExpression>,
    conversion: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_ty = conversion.ty;
    let (row, members) = match route {
        HirConversionRoute::Enum { row, members } => (row, members),
        HirConversionRoute::Function { def_id, failable } => {
            let call = HirConversionRoute::function_call(*def_id, source, conversion);
            if *failable && let Some(fallback) = recovery {
                // Swift's `try?` is the carrier for a conversion-local
                // fallback. Mark the call as handled so inner throwing
                // expressions rely on this outer `try?` without redundant
                // `try` / `try?` markers or `faberTryBang`.
                writer.write("((try? ");
                let prev = codegen.in_call_default.replace(true);
                let call_result = generate_expr(codegen, &call, writer);
                codegen.in_call_default.set(prev);
                call_result?;
                writer.write(") ?? ");
                generate_expr(codegen, fallback, writer)?;
                writer.write(")");
                return Ok(());
            }
            return generate_expr(codegen, &call, writer);
        }
    };
    let (Some(source_ty), Some(result_ty)) = (source.ty, result_ty) else {
        return Err(CodegenError {
            message: "ordo conversio types unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write("{ (__o: ");
    writer.write(&type_to_swift(codegen, source_ty)?);
    writer.write(") -> ");
    writer.write(&type_to_swift(codegen, result_ty)?);
    writer.write(" in switch __o { ");
    if *row == HirEnumConversionRow::FromInt {
        for member in members {
            let Some(value) = member.value else {
                continue;
            };
            writer.write(&format!("case {value}: return "));
            writer.write(&codegen.variant_qualified_name(member.variant));
            writer.write("; ");
        }
        writer.write("default: ");
        if let Some(fallback) = recovery {
            writer.write("return ");
            generate_expr(codegen, fallback, writer)?;
        } else {
            writer.write(&format!("faberFail({ORDO_NO_MEMBER:?}, 70)"));
        }
        writer.write(" ");
    } else {
        for member in members {
            writer.write(&format!(
                "case .{}: return ",
                codegen.resolve_def(member.variant)
            ));
            if *row == HirEnumConversionRow::ToInt {
                let value = member.value.ok_or_else(|| CodegenError {
                    message: "ordo ↦ numerus member lacks a discriminant".to_owned(),
                    args: Vec::new(),
                })?;
                writer.write(&value.to_string());
            } else {
                writer.write(&format!("{:?}", codegen.resolve_symbol(member.name)));
            }
            writer.write("; ");
        }
    }
    writer.write("} }(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}
