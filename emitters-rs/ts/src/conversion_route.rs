//! Routed `↦` conversions for the TypeScript backend.
//!
//! Typecheck selects a [`HirConversionRoute`] for built-in `ordo` rows (D9.4).
//! An `ordo` lowers to a tagged union of member constants, so each row is an
//! immediately applied arrow around a `switch`: on the member tag for the
//! member → discriminant / name rows, and on the value for `number ↦ Ordo`.
//! A value with no member yields the `⊥` default or throws, matching the
//! TypeScript narrowing contract. The source is evaluated once, as the
//! arrow's argument.
//!
//! A registered `@ conversion` pair (D9.3) is a call to its function. A
//! failable function returns a `FaberResult`: a `⊥` default unwraps it, and
//! expression-position propagation fails closed until TypeScript has a
//! carrier for it.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use crate::types::type_to_ts;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirConversionRoute, HirEnumConversionMember, HirEnumConversionRow, HirExpression};

const ORDO_NO_MEMBER: &str = "no enum member has this value";

pub(crate) fn write_conversion_route_expr(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    route: &HirConversionRoute,
    recovery: Option<&HirExpression>,
    conversio: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_ty = conversio.ty;
    let (row, members) = match route {
        HirConversionRoute::Enum { row, members } => (row, members),
        HirConversionRoute::Function { def_id, failable } => {
            let call = HirConversionRoute::function_call(*def_id, source, conversio);
            if !failable {
                return generate_expr(codegen, &call, writer);
            }
            // A failable function returns a `FaberResult`; the `⊥` default
            // replaces a failed result. Expression-position propagation has
            // no TypeScript carrier yet, so it fails closed.
            let Some(fallback) = recovery else {
                return Err(CodegenError::not_yet("propagating `↦` through a failable conversio function is not emitted by TypeScript codegen yet".to_owned(), vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "ts_conversion_function_propagation_unsupported",
                    )]));
            };
            writer.write("(() => { const __r = ");
            // The route unwraps the `FaberResult` itself, so the call is not
            // an unhandled call in `main` (D17.8).
            let was_main = codegen.replace_in_main_frame(false);
            let call_result = generate_expr(codegen, &call, writer);
            codegen.replace_in_main_frame(was_main);
            call_result?;
            writer.write("; return __r.ok ? __r.value : ");
            generate_expr(codegen, fallback, writer)?;
            writer.write("; })()");
            return Ok(());
        }
    };
    let (Some(source_ty), Some(result_ty)) = (source.ty, result_ty) else {
        return Err(CodegenError {
            message: "ordo conversio types unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write("((__o: ");
    writer.write(&type_to_ts(codegen, source_ty)?);
    writer.write("): ");
    writer.write(&type_to_ts(codegen, result_ty)?);
    writer.write(" => { switch (");
    if *row == HirEnumConversionRow::FromInt {
        writer.write("__o) { ");
        write_from_number_cases(codegen, members, writer);
        writer.write("} ");
        if let Some(fallback) = recovery {
            writer.write("return ");
            generate_expr(codegen, fallback, writer)?;
            writer.write("; ");
        } else {
            writer.write(&format!(
                "throw __faberRaise({ORDO_NO_MEMBER:?},70,false); "
            ));
        }
    } else {
        let tag = members.first().map_or("tag", |member| {
            codegen.enum_discriminant_name(member.variant)
        });
        writer.write("__o.");
        writer.write(tag);
        writer.write(") { ");
        write_member_cases(codegen, *row, members, writer)?;
        writer.write("} throw __faberRaise(\"unreachable enum member\",70,false); ");
    }
    writer.write("})(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

fn write_member_cases(
    codegen: &TsCodegen<'_>,
    row: HirEnumConversionRow,
    members: &[HirEnumConversionMember],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for member in members {
        // The case label is the tag value the declaration wrote (source
        // spelling); only the returned const identifier is target-named.
        writer.write(&format!(
            "case {:?}: return ",
            codegen.source_def_name(member.variant)
        ));
        if row == HirEnumConversionRow::ToInt {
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
    Ok(())
}

fn write_from_number_cases(
    codegen: &TsCodegen<'_>,
    members: &[HirEnumConversionMember],
    writer: &mut CodeWriter,
) {
    for member in members {
        let Some(value) = member.value else {
            continue;
        };
        writer.write(&format!("case {value}: return "));
        writer.write(codegen.resolve_def(member.variant));
        writer.write("; ");
    }
}
