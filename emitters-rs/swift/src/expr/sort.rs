//! Sort expression lowering for the Swift backend (need 53333621).
//!
//! `sort via asc|desc from|ref source [const p { return key }]` is always a
//! new list, stable in both directions, ordered by key. Swift's `sort` is not
//! documented as stable, so each term carries its source offset and ties are
//! broken by ascending offset in both directions (`desc` is not the reverse
//! of `asc`). A set walks its members, a map walks its values (`from`) or its
//! keys (`ref`). Floats order by IEEE totalOrder and text by Unicode scalar,
//! as the runner's `compare_sort_values` does.

use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirSortDirection, HirSortSource,
    HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{Primitive, Type, TypeId};

use super::generate_expr_paren_if_closure;
use super::intrinsic::{FLOAT_TOTAL_ORDER, Family, TEXT_CODE_POINT_ORDER, family};

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &str, message: &str) -> CodegenError {
    CodegenError::not_yet(
        message.to_owned(),
        vec![DiagnosticArg::new("issue", issue.to_owned())],
    )
}

fn unsupported(issue: &str, message: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![DiagnosticArg::new("issue", issue.to_owned())],
    }
}

/// Strip aliases and references to the structural type of `ty`.
fn peel(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> TypeId {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            _ => return ty,
        }
    }
}

/// Type of the key a sort body returns: its last `redde` value, as the MIR
/// lowering reads it.
fn body_key_type(body: &HirBlock) -> Option<TypeId> {
    struct KeyType(Option<TypeId>);
    impl HirVisitor for KeyType {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Return(Some(value)) = &stmt.kind {
                // This body's own key: the value's type, never a nested
                // clausura's `redde`.
                self.0 = value.ty;
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            // A nested clausura body returns its own key, never this sort's.
            if let HirExpressionKind::Closure(..) = &expr.kind {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut key = KeyType(None);
    key.visit_block(body);
    key.0
}

/// Swift less-than closure for a key type.
fn key_less(codegen: &SwiftCodegen<'_>, key_ty: TypeId) -> Result<String, CodegenError> {
    if super::inf::is_inf_type(codegen, key_ty) {
        return Ok("{ $0 < $1 }".to_owned());
    }
    match family(codegen, key_ty) {
        Some(Family::Integer) => return Ok("{ $0 < $1 }".to_owned()),
        Some(Family::Float) => return Ok(FLOAT_TOTAL_ORDER.to_owned()),
        Some(Family::Text) => return Ok(TEXT_CODE_POINT_ORDER.to_owned()),
        _ => {}
    }
    if matches!(
        codegen.ty(peel(codegen, key_ty)),
        Type::Primitive(Primitive::Bool)
    ) {
        return Ok("{ !$0 && $1 }".to_owned());
    }
    Err(not_yet(
        "swift_sort_key_unsupported",
        "sort expression key type has no Swift ordering",
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate_sort_expr(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    direction: HirSortDirection,
    source_mode: HirSortSource,
    source: &HirExpression,
    binding: Option<&(DefId, Symbol)>,
    body: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(Type::Array(element)) = expr.ty.map(|ty| codegen.ty(ty).clone()) else {
        return Err(unsupported(
            "swift_sort_result_not_list",
            "sort expression result is not a lista",
        ));
    };
    let element_swift = type_to_swift(codegen, element)?;
    let key_ty = match body {
        Some(body) => body_key_type(body).ok_or_else(|| {
            unsupported(
                "swift_sort_key_untyped",
                "sort expression body key has no type",
            )
        })?,
        None => element,
    };
    let key_swift = type_to_swift(codegen, key_ty)?;
    let less = key_less(codegen, key_ty)?;
    let is_map = source
        .ty
        .is_some_and(|ty| matches!(codegen.ty(peel(codegen, ty)), Type::Map(_, _)));

    writer.write(&format!("{{ () -> [{element_swift}] in "));
    writer.write(&format!(
        "let __less: ({key_swift}, {key_swift}) -> Bool = {less}; "
    ));
    match (binding, body) {
        (Some((def_id, _)), Some(body)) => {
            writer.write(&format!(
                "let __key: ({element_swift}) -> {key_swift} = {{ ({}: {element_swift}) -> {key_swift} in",
                codegen.resolve_def(*def_id)
            ));
            writer.newline();
            let mut result = Ok(());
            writer.indented(|writer| {
                result = crate::stmt::generate_block_stmts(codegen, body, writer);
            });
            result?;
            writer.write("}; ");
        }
        _ => writer.write(&format!(
            "let __key: ({element_swift}) -> {key_swift} = {{ $0 }}; "
        )),
    }
    writer.write(&format!(
        "var __rows: [(offset: Int, term: {element_swift}, key: {key_swift})] = []; "
    ));
    writer.write("for (__i, __term) in ");
    generate_expr_paren_if_closure(codegen, source, writer)?;
    if is_map {
        writer.write(match source_mode {
            HirSortSource::Values => ".values",
            HirSortSource::Keys => ".keys",
        });
    }
    writer.write(
        ".enumerated() { __rows.append((offset: __i, term: __term, key: __key(__term))) }; ",
    );
    let (first, second) = match direction {
        HirSortDirection::Ascending => ("a", "b"),
        HirSortDirection::Descending => ("b", "a"),
        HirSortDirection::Param(_) => {
            return Err(not_yet(
                "swift_sort_direction_unsupported",
                "parameterized sort direction is not lowered for the Swift target",
            ));
        }
    };
    writer.write(&format!(
        "__rows.sort {{ (a, b) in let lt = __less({first}.key, {second}.key), \
         gt = __less({second}.key, {first}.key); \
         return lt || (!gt && a.offset < b.offset) }}; "
    ));
    writer.write("return __rows.map { $0.term } }()");
    Ok(())
}
