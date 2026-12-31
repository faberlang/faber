//! Fail closed when source emission reaches a space or point type.

#[cfg(test)]
#[path = "space_loop_gate_test.rs"]
mod tests;

use crate::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_lexer::Span;
use radix_target::Target;
use radix_types::{SpaceRef, Type, TypeId, TypeTable};

fn mapping_space(types: &TypeTable, space: &SpaceRef) -> bool {
    match space {
        SpaceRef::Named(id) => {
            types.space_mapping(*id).is_some() || types.space_relation(*id).is_some()
        }
        SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
            mapping_space(types, base)
        }
        SpaceRef::Mapping { .. } | SpaceRef::Relation { .. } => true,
        SpaceRef::Binary { .. } | SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
    }
}

fn mapping_value(types: &TypeTable, ty: TypeId) -> bool {
    let mut pending = vec![ty];
    let mut seen = std::collections::HashSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) || id.0 as usize >= types.type_count() {
            continue;
        }
        match types.get(id) {
            Type::Space(id) if types.space_mapping(*id).is_some() => return true,
            Type::Point(space) if mapping_space(types, space) => return true,
            ty => crate::symbolic_int_gate::push_child_types(ty, &mut pending),
        }
    }
    false
}

/// Find a live finite function-space expression before target-specific lowering.
/// Declarations alone and ordinary integer literals do not count as uses.
#[must_use]
pub fn function_space_use_in_hir(hir: &HirModule, types: &TypeTable) -> Option<Span> {
    struct MappingUse<'a> {
        types: &'a TypeTable,
        found: Option<Span>,
    }
    impl HirVisitor for MappingUse<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found.is_some() {
                return;
            }
            if expr.ty.is_some_and(|ty| mapping_value(self.types, ty)) {
                self.found = Some(expr.span);
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut mapping = MappingUse { types, found: None };
    walk_program(&mut mapping, hir);
    mapping.found
}

/// Reject reachable space and point types on source emitters that do not implement them.
///
/// # Errors
/// Returns a target-specific refusal before source emission.
pub fn reject_space_loop(
    hir: &HirModule,
    types: &TypeTable,
    target: Target,
) -> Result<(), CodegenError> {
    if !matches!(
        target,
        Target::HirRust
            | Target::HirC
            | Target::HirGo
            | Target::HirPython
            | Target::HirSwift
            | Target::HirTypeScript
    ) {
        return Ok(());
    }
    if crate::symbolic_int_gate::types_in_hir(hir, types, |ty| {
        matches!(ty, Type::Field { .. }).then_some(())
    })
    .is_some()
    {
        return Err(CodegenError::not_yet(
            format!("field values are not supported on the {target} target"),
            vec![
                DiagnosticArg::new("issue", "field_target_unsupported"),
                DiagnosticArg::new("target", target.as_str()),
            ],
        ));
    }
    if function_space_use_in_hir(hir, types).is_some() {
        return Err(CodegenError::not_yet(
            format!(
                "finite function-space values and queries are not supported on the {target} target"
            ),
            vec![
                DiagnosticArg::new("issue", "function_space_target_unsupported"),
                DiagnosticArg::new("target", target.as_str()),
            ],
        ));
    }
    struct PointConstructor(bool);
    impl HirVisitor for PointConstructor {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::PointConstruct { .. }
                    | HirExpressionKind::SpaceSpecialize { .. }
            ) {
                self.0 = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut constructor = PointConstructor(false);
    walk_program(&mut constructor, hir);
    if constructor.0
        || crate::symbolic_int_gate::types_in_hir(hir, types, |ty| {
            matches!(ty, Type::Space(_) | Type::Point(_)).then_some(())
        })
        .is_some()
    {
        return Err(space_loop_unsupported(target));
    }
    Ok(())
}

/// Return the source-target refusal for space and point values.
pub fn space_loop_unsupported(target: Target) -> CodegenError {
    let label = target.as_str();
    CodegenError::not_yet(
        format!("space or point values are not supported on the {label} target"),
        vec![
            DiagnosticArg::new("issue", "space_loop_target_unsupported"),
            DiagnosticArg::new("target", label),
        ],
    )
}
