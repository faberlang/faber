//! Routed `↦` conversions for the Go backend.
//!
//! Typecheck selects a [`HirConversionRoute`] for built-in `ordo` rows (D9.4).
//! An `ordo` lowers to a sealed Go interface with one empty struct per
//! member, so each row is an immediately invoked function around a `switch`:
//! a type switch for the member → discriminant / name rows, and a value switch
//! for `number ↦ Ordo`. A value with no member yields the `⊥` default or
//! panics, matching the Go narrowing contract (Go has no `⇥` propagation for
//! conversions yet).
//!
//! A registered `@ conversion` pair (D9.3) is a call to its function. A
//! failable function returns `(T, error)`; its `⊥` default lowers to an
//! immediately invoked function that tests the error, and propagation fails
//! closed until Go has an expression-position failable carrier.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::{HirConversionRoute, HirEnumConversionMember, HirEnumConversionRow};

const ORDO_NO_MEMBER: &str = "no enum member has this value";

pub(super) fn generate_conversion_route_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    route: &HirConversionRoute,
    recovery: Option<&HirExpression>,
    conversionn: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_ty = conversionn.ty;
    let (row, members) = match route {
        HirConversionRoute::Enum { row, members } => (row, members),
        HirConversionRoute::Function { def_id, failable } => {
            return generate_function_route(
                codegen,
                *def_id,
                *failable,
                source,
                recovery,
                conversionn,
                writer,
            );
        }
    };
    let Some(result_ty) = result_ty else {
        return Err(CodegenError {
            message: "ordo conversio result type unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    let go_ty = types::type_to_go(codegen, result_ty)?;
    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { switch ");
    if *row == HirEnumConversionRow::FromInt {
        generate_expr(codegen, source, writer)?;
        writer.write(" { ");
        write_from_number_cases(codegen, members, writer);
        writer.write("}; ");
        if let Some(fallback) = recovery {
            writer.write("return ");
            generate_expr_for_go_type(codegen, fallback, result_ty, writer)?;
        } else {
            writer.write(&crate::trap_form::fail(codegen, ORDO_NO_MEMBER));
        }
    } else {
        // `any(…)` admits a concrete member literal (`green{}`) as well as an
        // interface-typed value in the type switch.
        writer.write("any(");
        generate_expr(codegen, source, writer)?;
        writer.write(").(type) { ");
        write_member_cases(codegen, *row, members, writer)?;
        writer.write("}; ");
        writer.write(&crate::trap_form::fail(codegen, "unreachable enum member"));
    }
    writer.write(" }()");
    Ok(())
}

fn write_member_cases(
    codegen: &GoCodegen<'_>,
    row: HirEnumConversionRow,
    members: &[HirEnumConversionMember],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for member in members {
        writer.write("case ");
        writer.write(codegen.resolve_def(member.variant));
        writer.write(": return ");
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
    codegen: &GoCodegen<'_>,
    members: &[HirEnumConversionMember],
    writer: &mut CodeWriter,
) {
    for member in members {
        let Some(value) = member.value else {
            continue;
        };
        writer.write(&format!("case {value}: return "));
        writer.write(codegen.resolve_def(member.variant));
        writer.write("{}; ");
    }
}

/// D9.3: a registered `@ conversion` pair is a call to its function.
fn generate_function_route(
    codegen: &GoCodegen<'_>,
    def_id: radix_types::DefId,
    failable: bool,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    conversionn: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let call = HirConversionRoute::function_call(def_id, source, conversionn);
    if !failable {
        return generate_expr(codegen, &call, writer);
    }
    // Go failable calls return `(T, error)`; expression-position
    // propagation has no Go carrier yet, so only the `⊥` default lowers.
    let Some(fallback) = recovery else {
        return Err(CodegenError::not_yet("propagating `↦` through a failable conversio function is not emitted by Go codegen yet"
                .to_owned(), vec![DiagnosticArg::new(
                "issue",
                "go_conversio_function_propagation_unsupported",
            )]));
    };
    let Some(result_ty) = conversionn.ty else {
        return Err(CodegenError {
            message: "conversio function result type unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write("func() ");
    writer.write(&types::type_to_go(codegen, result_ty)?);
    writer.write(" { faberConversio, faberConversioErr := ");
    // This route owns the error check, so the call must keep its raw
    // `(T, error)` pair instead of panicking before the fallback can run.
    codegen.mark_raw_failable_call(&call);
    let was_failable = codegen.replace_current_failable(true);
    let call_result = generate_expr(codegen, &call, writer);
    codegen.replace_current_failable(was_failable);
    call_result?;
    writer.write("; if faberConversioErr != nil { return ");
    generate_expr_for_go_type(codegen, fallback, result_ty, writer)?;
    writer.write(" }; return faberConversio }()");
    Ok(())
}
