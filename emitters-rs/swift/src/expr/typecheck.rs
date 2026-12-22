//! Swift lowering for `x is T` / `x not is T` (`TypeCheck`).
//!
//! The none test reads `(x == nil)` / `(x != nil)`. A non-none test whose
//! checked type equals the scrutinee type is statically `true` / `false`; an
//! enum-variant target is matched against the subject's own enum case.

use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{DefId, Primitive, Type, TypeId};

use super::generate_narrowed_use_expr;

/// The bare Swift identifier when `expr` is a defaultless `sponte` optional
/// binding (`T?` storage), so `valor` checks can `.map` without force-unwrapping.
fn optional_binding_name(
    codegen: &super::super::SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<String> {
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && codegen.is_optional_binding(*def_id)
        && !codegen.is_variant_def(*def_id)
        && !codegen.is_struct_def(*def_id)
    {
        Some(codegen.resolve_def(*def_id).into_owned())
    } else {
        None
    }
}

const SWIFT_VALOR_IS_NONE: &str = "faberValorIsNihil";

/// Emit a `TypeCheck` expression.
///
/// # Errors
///
/// Returns `swift_expr_not_implemented` when the checked type is not `none`,
/// an enum variant, a `valor` tag, or the scrutinee type itself.
pub(super) fn generate_type_check_expr(
    codegen: &super::super::SwiftCodegen<'_>,
    positive: bool,
    expr: &HirExpression,
    ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        peel_swift_type(codegen, ty),
        Type::Primitive(Primitive::None)
    ) {
        let is_valor = expr.ty.is_some_and(|expr_ty| {
            matches!(codegen.ty(expr_ty), Type::Primitive(Primitive::Value))
        });
        if is_valor {
            if let Some(bare) = optional_binding_name(codegen, expr) {
                if positive {
                    writer.write(&format!("({bare}.map({SWIFT_VALOR_IS_NONE}) ?? true)"));
                } else {
                    writer.write(&format!(
                        "({bare}.map {{ !{SWIFT_VALOR_IS_NONE}($0) }} ?? false)"
                    ));
                }
            } else {
                if !positive {
                    writer.write("!");
                }
                writer.write(SWIFT_VALOR_IS_NONE);
                writer.write("(");
                generate_narrowed_use_expr(codegen, expr, writer)?;
                writer.write(")");
            }
        } else {
            writer.write("(");
            // A null check (`x == nil` / `x != nil`) tests the optional
            // storage itself, never a narrowed unwrap (`x! == nil`).
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && !codegen.is_variant_def(*def_id)
                && !codegen.is_struct_def(*def_id)
            {
                writer.write(&codegen.resolve_def(*def_id));
            } else if let HirExpressionKind::Field(object, field) = &expr.kind
                && super::field_narrowed_use_requires_unwrap(codegen, expr, object, *field)
            {
                super::access::generate_field_expr(codegen, object, *field, writer)?;
            } else {
                generate_narrowed_use_expr(codegen, expr, writer)?;
            }
            writer.write(if positive { " == nil)" } else { " != nil)" });
        }
        return Ok(());
    }
    // A two-arm nullable union and Option<T> use Swift optional storage.
    // Inspect that storage, not a flow-narrowed force unwrap, and evaluate
    // even effectful subjects exactly once.
    if let Some(inner) = expr
        .ty
        .and_then(|subject| codegen.types.nullable_inner(subject))
        && codegen.types.nullable_inner(inner).is_none()
        && !matches!(
            peel_swift_type(codegen, inner),
            Type::Primitive(Primitive::Value | Primitive::Unknown)
        )
    {
        let mut target_members = Vec::new();
        let mut target_includes_none = false;
        collect_swift_target_members(
            codegen,
            ty,
            0,
            &mut target_members,
            &mut target_includes_none,
        );
        if swift_target_is_universal(codegen, &target_members) {
            write_single_eval_bool(codegen, expr, positive, writer)?;
            return Ok(());
        }
        if codegen.union_members_for_type(inner).is_some() {
            let cases = collect_matching_union_cases(codegen, inner, &target_members);
            if cases.is_empty() && !target_includes_none {
                write_single_eval_bool(codegen, expr, !positive, writer)?;
                return Ok(());
            }
            writer.write("({ () -> Bool in guard let _v = ");
            write_optional_storage_expr(codegen, expr, writer)?;
            writer.write(if target_includes_none == positive {
                " else { return true }; "
            } else {
                " else { return false }; "
            });
            if cases.is_empty() {
                writer.write(if positive {
                    "return false })()"
                } else {
                    "return true })()"
                });
            } else {
                writer.write("switch _v { case ");
                writer.write(&cases.join(", "));
                writer.write(if positive {
                    ": return true; default: return false } })()"
                } else {
                    ": return false; default: return true } })()"
                });
            }
            return Ok(());
        }
        let some_matches = target_members
            .iter()
            .any(|member| codegen.types.equals(inner, *member));
        if some_matches && !target_includes_none {
            writer.write("(");
            write_optional_storage_expr(codegen, expr, writer)?;
            writer.write(if positive { " != nil)" } else { " == nil)" });
            return Ok(());
        }
        if !some_matches && target_includes_none {
            writer.write("(");
            write_optional_storage_expr(codegen, expr, writer)?;
            writer.write(if positive { " == nil)" } else { " != nil)" });
            return Ok(());
        }
        if some_matches && target_includes_none {
            write_single_eval_bool(codegen, expr, positive, writer)?;
            return Ok(());
        }
        write_single_eval_bool(codegen, expr, !positive, writer)?;
        return Ok(());
    }
    // A `value` operand checks its tag at run time (`est text`, `⊨ int ∪ string`).
    if expr
        .ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::Value)))
    {
        let mut helpers: Vec<&'static str> = Vec::new();
        let mut always_true = false;
        collect_swift_valor_helpers(codegen, ty, &mut helpers, &mut always_true)?;
        if always_true {
            writer.write("({ () -> Bool in let _ = ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(if positive {
                "; return true })()"
            } else {
                "; return false })()"
            });
            return Ok(());
        }
        let includes_none = helpers.contains(&SWIFT_VALOR_IS_NONE);
        if let Some(bare) = optional_binding_name(codegen, expr) {
            if !positive {
                writer.write("!");
            }
            let nil_fallback = if includes_none { "true" } else { "false" };
            if helpers.len() == 1 {
                let helper = helpers[0];
                writer.write(&format!("({bare}.map({helper}) ?? {nil_fallback})"));
            } else {
                let checks = helpers
                    .iter()
                    .map(|helper| format!("{helper}($0)"))
                    .collect::<Vec<_>>()
                    .join(" || ");
                writer.write(&format!("({bare}.map {{ {checks} }} ?? {nil_fallback})"));
            }
        } else if helpers.len() == 1 {
            let helper = helpers[0];
            writer.write("(");
            if !positive {
                writer.write("!");
            }
            writer.write(helper);
            writer.write("(");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write("))");
        } else {
            writer.write("({ () -> Bool in let _v = ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write("; return ");
            if !positive {
                writer.write("!(");
            }
            for (index, helper) in helpers.iter().enumerate() {
                if index > 0 {
                    writer.write(" || ");
                }
                writer.write(helper);
                writer.write("(_v)");
            }
            if !positive {
                writer.write(")");
            }
            writer.write(" })()");
        }
        return Ok(());
    }
    // Variant targets are represented as `Struct(variant_def)`. Resolve the
    // parent enum through declaration identity, then let Swift match that enum's
    // own case. The subject appears exactly once in the closure, so calls and
    // other side effects are not duplicated by the test.
    if let Type::Struct(variant_def) = codegen.ty(ty)
        && let Some(enum_def) = codegen.variant_parent(*variant_def)
    {
        if expr
            .ty
            .and_then(|expr_ty| enum_def_for_type(codegen, expr_ty))
            == Some(enum_def)
        {
            writer.write("({ () -> Bool in if case .");
            writer.write(&codegen.resolve_def(*variant_def));
            writer.write(" = ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(if positive {
                " { return true }; return false })()"
            } else {
                " { return false }; return true })()"
            });
        } else {
            // Different nominal enum types cannot share a value. Still
            // evaluate the tested expression once, as an ordinary type test
            // does, before returning the known result.
            writer.write("({ () -> Bool in let _ = ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(if positive {
                "; return false })()"
            } else {
                "; return true })()"
            });
        }
        return Ok(());
    }
    if let Some(subject_ty) = expr.ty
        && codegen.union_members_for_type(subject_ty).is_some()
    {
        let mut target_members = Vec::new();
        let mut _includes_none = false;
        collect_swift_target_members(codegen, ty, 0, &mut target_members, &mut _includes_none);
        if swift_target_is_universal(codegen, &target_members) {
            write_single_eval_bool(codegen, expr, positive, writer)?;
            return Ok(());
        }
        let cases = collect_matching_union_cases(codegen, subject_ty, &target_members);
        if cases.is_empty() {
            write_single_eval_bool(codegen, expr, !positive, writer)?;
        } else if cases.len() == 1 {
            writer.write("({ () -> Bool in if case ");
            writer.write(&cases[0]);
            writer.write(" = ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(if positive {
                " { return true }; return false })()"
            } else {
                " { return false }; return true })()"
            });
        } else {
            writer.write("({ () -> Bool in switch ");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(" { case ");
            writer.write(&cases.join(", "));
            writer.write(if positive {
                ": return true; default: return false } })()"
            } else {
                ": return false; default: return true } })()"
            });
        }
        return Ok(());
    }
    if expr.ty == Some(ty) {
        writer.write(if positive { "true" } else { "false" });
        return Ok(());
    }
    Err(CodegenError::not_yet(
        "Swift lowering for a runtime type check whose type differs from the \
                  operand type is not yet implemented"
            .to_owned(),
        vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
    ))
}

fn collect_swift_valor_helpers(
    codegen: &super::super::SwiftCodegen<'_>,
    ty: TypeId,
    helpers: &mut Vec<&'static str>,
    always_true: &mut bool,
) -> Result<(), CodegenError> {
    collect_swift_valor_helpers_inner(codegen, ty, 0, helpers, always_true)
}

fn collect_swift_valor_helpers_inner(
    codegen: &super::super::SwiftCodegen<'_>,
    ty: TypeId,
    depth: u8,
    helpers: &mut Vec<&'static str>,
    always_true: &mut bool,
) -> Result<(), CodegenError> {
    if depth >= 16 {
        return Err(swift_valor_tag_error());
    }
    let push_unique = |helpers: &mut Vec<&'static str>, helper: &'static str| {
        if !helpers.contains(&helper) {
            helpers.push(helper);
        }
    };
    match codegen.ty(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => {
            collect_swift_valor_helpers_inner(codegen, *inner, depth + 1, helpers, always_true)?;
        }
        Type::Union(members) => {
            for member in members {
                collect_swift_valor_helpers_inner(
                    codegen,
                    *member,
                    depth + 1,
                    helpers,
                    always_true,
                )?;
            }
        }
        Type::Option(inner) => {
            collect_swift_valor_helpers_inner(codegen, *inner, depth + 1, helpers, always_true)?;
            push_unique(helpers, SWIFT_VALOR_IS_NONE);
        }
        Type::Primitive(Primitive::None) => push_unique(helpers, SWIFT_VALOR_IS_NONE),
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            push_unique(helpers, "faberValorIsN");
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            push_unique(helpers, "faberValorIsF");
        }
        Type::Primitive(Primitive::String) => push_unique(helpers, "faberValorIsS"),
        Type::Primitive(Primitive::Bool) => push_unique(helpers, "faberValorIsB"),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            push_unique(helpers, "faberValorIsD");
        }
        Type::Array(_) => push_unique(helpers, "faberValorIsL"),
        Type::Map(_, _) => push_unique(helpers, "faberValorIsM"),
        Type::Primitive(Primitive::Value | Primitive::Unknown) => *always_true = true,
        _ => {
            return Err(swift_valor_tag_error());
        }
    }
    Ok(())
}

fn swift_valor_tag_error() -> CodegenError {
    CodegenError::not_yet(
        "Swift does not lower this valor tag check".to_owned(),
        vec![DiagnosticArg::new("issue", "swift_tag_check_unsupported")],
    )
}

/// The nominal enum identity carried by an enum type, after aliases,
/// references, and generic application are removed.
fn enum_def_for_type(codegen: &super::super::SwiftCodegen<'_>, mut ty: TypeId) -> Option<DefId> {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Applied(base, _) => ty = *base,
            Type::Enum(def_id) => return Some(*def_id),
            _ => return None,
        }
    }
}

fn peel_swift_type<'a>(codegen: &'a super::super::SwiftCodegen<'_>, mut ty: TypeId) -> &'a Type {
    for _ in 0..16 {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            other => return other,
        }
    }
    codegen.ty(ty)
}

fn collect_swift_target_members(
    codegen: &super::super::SwiftCodegen<'_>,
    ty: TypeId,
    depth: u8,
    out: &mut Vec<TypeId>,
    includes_none: &mut bool,
) {
    if depth >= 16 {
        out.push(ty);
        return;
    }
    match codegen.ty(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => {
            collect_swift_target_members(codegen, *inner, depth + 1, out, includes_none);
        }
        Type::Union(members) => {
            for member in members {
                collect_swift_target_members(codegen, *member, depth + 1, out, includes_none);
            }
        }
        Type::Option(inner) => {
            *includes_none = true;
            collect_swift_target_members(codegen, *inner, depth + 1, out, includes_none);
        }
        Type::Primitive(Primitive::None) => {
            *includes_none = true;
        }
        _ => out.push(ty),
    }
}

fn swift_target_is_universal(
    codegen: &super::super::SwiftCodegen<'_>,
    target_members: &[TypeId],
) -> bool {
    target_members.iter().any(|member| {
        matches!(
            peel_swift_type(codegen, *member),
            Type::Primitive(Primitive::Value | Primitive::Unknown)
        )
    })
}

fn collect_matching_union_cases(
    codegen: &super::super::SwiftCodegen<'_>,
    subject_ty: TypeId,
    target_members: &[TypeId],
) -> Vec<String> {
    let mut cases = Vec::new();
    for member in target_members {
        if let Some((_, case_name)) = codegen.union_case_for_types(subject_ty, *member) {
            let formatted = format!(".{}", crate::ident::swift_ident(&case_name));
            if !cases.contains(&formatted) {
                cases.push(formatted);
            }
        }
    }
    cases
}

fn write_optional_storage_expr(
    codegen: &super::super::SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = &expr.kind
        && !codegen.is_variant_def(*def_id)
        && !codegen.is_struct_def(*def_id)
    {
        writer.write(&codegen.resolve_def(*def_id));
        Ok(())
    } else {
        generate_narrowed_use_expr(codegen, expr, writer)
    }
}

fn write_single_eval_bool(
    codegen: &super::super::SwiftCodegen<'_>,
    expr: &HirExpression,
    value: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ () -> Bool in let _ = ");
    write_optional_storage_expr(codegen, expr, writer)?;
    writer.write(if value {
        "; return true })()"
    } else {
        "; return false })()"
    });
    Ok(())
}

#[cfg(test)]
#[path = "typecheck_test.rs"]
mod tests;
