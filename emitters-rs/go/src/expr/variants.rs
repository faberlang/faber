//! Variant constructor lowering for Go enum and interface representations.
//!
//! Faber variants are emitted as concrete Go struct values. Those structs are
//! the runtime payloads that can satisfy generated enum or interface surfaces,
//! so this module keeps construction separate from later target assertions.
//! Conversion code can then recognize constructor-shaped expressions and avoid
//! wrapping or asserting values that are already in their concrete variant form.
//!
//! TARGET CONTRACTS
//! ================
//! - A bare variant path or a direct call to a variant path is considered a
//!   variant value expression.
//! - Constructor arguments are assigned positionally to generated, exported Go
//!   fields when field metadata is available.
//! - Missing or insufficient field metadata fails closed rather than generating
//!   malformed Go composite literals.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirCallArg;

pub(super) fn variant_value_expr(expr: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => codegen.is_variant_def(*def_id),
        HirExpressionKind::Call(callee, _, _, _) => match callee.kind {
            HirExpressionKind::Path(def_id) => codegen.is_variant_def(def_id),
            _ => false,
        },
        _ => false,
    }
}

/// Emit a variant value of an applied generic enum as its instantiated variant
/// struct (`Nada[int]{}`, `Has[int]{V: n}`). Go rejects the uninstantiated
/// `Nada{}` for a generic variant, and a type assertion on a concrete struct
/// value is not valid Go, so the enum interface needs no assertion either.
pub(super) fn generate_instantiated_variant(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    type_args: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &source.kind {
        HirExpressionKind::Path(def_id) => {
            writer.write(codegen.resolve_def(*def_id));
            writer.write("[");
            writer.write(type_args);
            writer.write("]{}");
            Ok(())
        }
        HirExpressionKind::Call(callee, _, args, _) => match callee.kind {
            HirExpressionKind::Path(def_id) => {
                generate_variant_constructor(codegen, def_id, Some(type_args), args, writer)
            }
            _ => generate_expr(codegen, source, writer),
        },
        _ => generate_expr(codegen, source, writer),
    }
}

pub(super) fn generate_variant_constructor(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    type_args: Option<&str>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(codegen.resolve_def(def_id));
    if let Some(type_args) = type_args {
        writer.write("[");
        writer.write(type_args);
        writer.write("]");
    }
    writer.write("{");
    if let Some(fields) = codegen.variant_fields(def_id) {
        if args.len() > fields.len() {
            return Err(CodegenError {
                message: format!(
                    "variant constructor for {} received {} arguments but variant has only {} fields",
                    codegen.resolve_def(def_id),
                    args.len(),
                    fields.len()
                ),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_variant_constructor_arity_mismatch",
                )],
            });
        }
        // INVARIANT: Variant field order is the ABI between HIR constructor
        // arguments and the generated Go struct payload.
        for (idx, arg) in args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            if let Some(field) = fields.get(idx) {
                writer.write(&capitalize(codegen.resolve_symbol(*field)));
                writer.write(": ");
            }
            generate_expr(codegen, &arg.expr, writer)?;
        }
    } else if !args.is_empty() {
        return Err(CodegenError {
            message: format!(
                "missing variant field metadata for {}",
                codegen.resolve_def(def_id)
            ),
            args: Vec::new(),
        });
    }
    writer.write("}");
    Ok(())
}
