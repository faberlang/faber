//! Typecheck a concrete field map: `mapa ex <source> sit <binder> { <body> }`.
//!
//! `dispatch_expr_kind` sends a lowered [`HirExpressionKind::MapFields`] node
//! here. The map is unrolled at typecheck: one checked body clone per
//! immediate instance field of a structural record or nominal `genus`
//! (class), each with the binder bound to that field's own concrete type.
//! Static (`fixum`) class fields are excluded, and no union or erased carrier
//! is introduced.
//!
//! The authored head refused before lowering (multiple sources, coordinates,
//! a `→` conversion, a binder count other than one, an escaping `stop`) never
//! reaches this module; a node that carries a conversion is malformed
//! metadata and is refused here by name as well.
//!
//! With no `→`, every field keeps its own type, so the map's result type is
//! the source's type and each step's term must return that field's type.
//! Each checked step clone is marked pure, so the purity machinery refuses
//! impure bodies without a map-specific walk.
//!
//! Field order is decided by the shared `field_slots` producer for
//! determinism only; a program may not depend on it. Each step body clone
//! has every definition bound inside it remapped to a fresh identity, so the
//! steps are independently typed and lowered. The authored body stays in the
//! HIR node untyped for re-emission.

use super::for_fields::freshen_defs;
#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirFieldStep;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};

/// Unroll a field map over one source into one checked body clone per field.
///
/// `source` is checked here; an empty field set checks a clone without a field type.
/// The binder is installed in a temporary scope around each step, and every
/// definition inside the clone is remapped first. Returns the map's result
/// type: the source's type, since no `→` conversion survives lowering.
pub(super) fn check_map_fields_expr(
    checker: &mut TypeChecker<'_>,
    source: &mut HirExpression,
    binder: DefId,
    binder_name: Symbol,
    conversion: Option<TypeId>,
    authored_body: &mut HirBlock,
    steps: &mut Vec<HirFieldStep>,
    span: Span,
) -> TypeId {
    // The lowering refuses an authored `→` conversion; a node that carries
    // one anyway is refused here rather than silently dropping the head.
    if conversion.is_some() {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::MapFieldsConversionUnsupported,
            span,
        );
    }
    let source_ty = checker.check_expr(source);
    let dispatch_ty = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(source_ty))
        .1;
    // A failed source keeps its own diagnostic; do not pile a structural
    // refusal on top of it.
    if dispatch_ty == checker.error_type {
        return dispatch_ty;
    }
    // A generic parameter carrier has no field set to unroll; the walk's
    // unresolved-structure refusal names it with the source's spelling.
    if matches!(checker.types.get(dispatch_ty), Type::Param(_)) {
        let ty_name = checker.format_type_for_diagnostic(dispatch_ty);
        checker.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopCampiStructureUnresolved,
            source.span,
            &[("type", ty_name)],
        );
        return checker.error_type;
    }
    let fields = match super::for_fields::field_slots(checker, dispatch_ty, source.span) {
        Some(fields) => fields,
        None => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiRequiresRecordOrClass,
                source.span,
            );
            return checker.error_type;
        }
    };
    // No field type exists for an empty class, but its body still needs
    // ordinary checking and the map return and purity laws.
    if fields.is_empty() {
        let mut checked_body = authored_body.clone();
        checker.push_scope();
        checker.insert_binding_with_scalar(binder, checker.error_type, false, false);
        checker.with_inferred_return(|tc| tc.check_block(&mut checked_body, None));
        super::reduction::check_map_body_laws(checker, (binder, binder_name), &checked_body);
        checker.release_range_binders([binder]);
        checker.pop_scope();
        // Preserve the authored tree, including any expressions rewritten by
        // checking, while giving the later purity pass the receiver/callee
        // types it needs. There is no field type to specialize in this case.
        let mut types = EmptyBodyTypes::default();
        types.visit_block(&checked_body);
        types.visit_block_mut(authored_body);
    }
    let mut checked_steps = Vec::with_capacity(fields.len());
    for (name, field_ty) in fields {
        let mut step_body = authored_body.clone();
        freshen_defs(
            &mut checker.ids.next_synthetic_def,
            &mut checker.ids.next_hir_id,
            &mut step_body,
        );
        super::for_fields::prune_field_walk_matches(
            checker,
            name,
            field_ty,
            binder,
            &mut step_body,
        );
        // A map body is a pure term body; marking the clone lets the purity
        // pass refuse impure bodies without a map-specific walk.
        step_body.discipline.pure = true;
        checker.push_scope();
        checker.insert_binding_with_scalar(binder, field_ty, false, false);
        // A step's `redde` infers that field's new value, not the enclosing
        // function's return type.
        let (_, inferred) = checker.with_inferred_return(|tc| tc.check_block(&mut step_body, None));
        let term = checker.resolve_inferred_type(inferred.unwrap_or(checker.error_type));
        // With no `→`, the field keeps its own type: the term must return it.
        let error_start = checker.errors.len();
        let term_carrier = checker.types.peel_access_marker(term).1;
        let field_carrier = checker.types.peel_access_marker(field_ty).1;
        checker.unify_invariant_issue(
            term_carrier,
            field_carrier,
            step_body.span,
            radix_diagnostics::DiagnosticId::MapFieldsReturnTypeMismatch,
        );
        let field = checker
            .interner
            .map_or("", |interner| interner.resolve(name))
            .to_owned();
        for error in &mut checker.errors[error_start..] {
            if error.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MapFieldsReturnTypeMismatch)
            {
                error.args.push(radix_diagnostics::DiagnosticArg::new(
                    "field",
                    field.clone(),
                ));
            }
        }
        super::reduction::check_map_body_laws(checker, (binder, binder_name), &step_body);
        checker.release_range_binders([binder]);
        checker.pop_scope();
        checked_steps.push(HirFieldStep {
            name,
            body: Box::new(step_body),
        });
    }
    *steps = checked_steps;
    // With no `→`, each field keeps its type, so the result is the source's
    // own record type.
    checker.resolve_inferred_type(source_ty)
}

/// Copy only type annotations back to the empty map's original syntax.
#[derive(Default)]
struct EmptyBodyTypes(handroll::FxHashMap<radix_hir::HirId, TypeId>);

impl HirVisitor for EmptyBodyTypes {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.0.insert(expr.id, ty);
        }
        walk_expr(self, expr);
    }
}

impl HirVisitorMut for EmptyBodyTypes {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let Some(&ty) = self.0.get(&expr.id) {
            expr.ty = Some(ty);
        }
        walk_expr_mut(self, expr);
    }
}
