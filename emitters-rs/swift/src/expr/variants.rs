//! Variant constructor lowering for the Swift backend.
//!
//! Faber value variants lower to Swift enum cases. Each constructor is
//! an already-qualified `EnumName.variantName` reference. Unit variants
//! are bare; payload variants carry labeled argument lists that match the
//! case declaration's associated-value labels.
//!
//! INVARIANTS
//! ==========
//! - Variant arguments are always labeled (positional-only lowering is
//!   brittle under reorder; Swift labels match the Faber field names).
//! - Missing or insufficient field metadata fails closed.

use crate::SwiftCodegen;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirPattern};
use radix_lexer::Symbol;

use super::generate_expr;

/// Emit a Swift enum case reference for a value variant construction.
///
/// Unit variants become `EnumName.variantName`. Payload variants become
/// `EnumName.variantName(label: value, ...)`.
pub(super) fn generate_variant_constructor(
    codegen: &SwiftCodegen<'_>,
    variant_def_id: radix_hir::DefId,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let qualified = codegen.variant_qualified_name(variant_def_id);
    writer.write(&qualified);

    if args.is_empty() {
        return Ok(());
    }

    let fields: &[Symbol] = codegen.variant_fields(variant_def_id).unwrap_or(&[]);

    if args.len() > fields.len() {
        return Err(CodegenError {
            message: format!(
                "variant constructor for {} received {} arguments but variant has only {} fields",
                qualified,
                args.len(),
                fields.len(),
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                "swift_variant_constructor_arity_mismatch",
            )],
        });
    }

    writer.write("(");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if let Some(&field_name) = fields.get(idx) {
            writer.write(&codegen.resolve_ident(field_name));
            writer.write(": ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Associated values a variant case label must cover: the declared fields, or
/// the arm's own subpatterns when the variant has no collected field metadata.
fn variant_field_count(
    codegen: &SwiftCodegen<'_>,
    variant_def_id: radix_hir::DefId,
    subpatterns: &[HirPattern],
) -> usize {
    codegen
        .variant_fields(variant_def_id)
        .map_or(subpatterns.len(), <[Symbol]>::len)
}

/// Emit a Swift `case` pattern label for a variant in a `switch` arm.
///
/// Unit variants → `case .variantName:`
/// Payload variants → `case let .variantName(binding1, binding2, ...):`
pub(super) fn write_variant_switch_case(
    codegen: &SwiftCodegen<'_>,
    variant_def_id: radix_hir::DefId,
    subpatterns: &[HirPattern],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let variant_name = codegen.resolve_def(variant_def_id);
    let field_count = variant_field_count(codegen, variant_def_id, subpatterns);
    if field_count == 0 {
        // Unit variant — simple dot-path case label.
        writer.write("case .");
        writer.write(&variant_name);
        writer.writeln(":");
        return Ok(());
    }

    // Payload variant with bound names. Commune fields live on every case,
    // so a unit-looking source arm still needs associated-value wildcards.
    writer.write("case let .");
    writer.write(&variant_name);
    writer.write("(");
    for idx in 0..field_count {
        if idx > 0 {
            writer.write(", ");
        }
        if let Some(sub) = subpatterns.get(idx) {
            write_pattern_binding(codegen, sub, writer)?;
        } else {
            writer.write("_");
        }
    }
    writer.write(")");
    writer.writeln(":");
    Ok(())
}

/// Emit a variant as one column of a multi-subject tuple pattern: `.Name`
/// for a unit variant, `.Name(let a, _)` for a payload variant.
pub(super) fn write_variant_column_pattern(
    codegen: &SwiftCodegen<'_>,
    variant_def_id: radix_hir::DefId,
    subpatterns: &[HirPattern],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let variant_name = codegen.resolve_def(variant_def_id);
    let field_count = variant_field_count(codegen, variant_def_id, subpatterns);
    writer.write(".");
    writer.write(&variant_name);
    if field_count == 0 {
        return Ok(());
    }
    writer.write("(");
    for idx in 0..field_count {
        if idx > 0 {
            writer.write(", ");
        }
        match subpatterns.get(idx) {
            Some(sub) => {
                if matches!(sub, HirPattern::Binding(..) | HirPattern::Alias(_, _, _)) {
                    writer.write("let ");
                }
                write_pattern_binding(codegen, sub, writer)?;
            }
            None => writer.write("_"),
        }
    }
    writer.write(")");
    Ok(())
}

/// Emit a single binding inside a variant sub-pattern.
///
/// `HirPattern::Binding` → the bound name.
/// `HirPattern::Wildcard` → `_`.
fn write_pattern_binding(
    codegen: &SwiftCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Wildcard => writer.write("_"),
        HirPattern::Binding(_, sym) => {
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(*sym),
            ));
        }
        HirPattern::Alias(_, alias, inner) => match inner.as_ref() {
            // `<field> as <alias>` renames the field binding: the arm body
            // refers to the alias, so the alias is the name bound in the
            // associated-value position.
            HirPattern::Binding(_, _) | HirPattern::Wildcard => {
                writer.write(&prefixed_binding_name(
                    BindingKind::Local,
                    codegen.resolve_symbol(*alias),
                ));
            }
            other => write_pattern_binding(codegen, other, writer)?,
        },
        HirPattern::Or(_) => {
            return Err(CodegenError::not_yet(
                "or-patterns are not supported in Swift variant bindings".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_or_pattern_variant_binding_unsupported",
                )],
            ));
        }
        HirPattern::Variant(_, _) => {
            return Err(CodegenError::not_yet(
                "nested variant patterns are not supported in Swift case labels".to_owned(),
                vec![],
            ));
        }
        HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {
            return Err(CodegenError::not_yet(
                "literal sub-patterns are not supported in variant associated-value bindings"
                    .to_owned(),
                vec![],
            ));
        }
        HirPattern::TypeTest { .. } | HirPattern::Family { .. } => {
            return Err(CodegenError::not_yet(
                "nested type-test patterns are not supported in Swift case labels".to_owned(),
                vec![],
            ));
        }
    }
    Ok(())
}
