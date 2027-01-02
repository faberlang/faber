//! Typecheck a concrete field map: `mapa ex <source> sit <binder> { <body> }`.
//!
//! `dispatch_expr_kind` sends a lowered [`HirExpressionKind::MapFields`] node
//! here. The map is unrolled at typecheck: one checked body clone per
//! immediate instance field of a structural record or nominal `genus`
//! (class), each with the binder bound to that field's own concrete type.
//! Static (`fixum`) class fields are excluded, and no union or erased carrier
//! is introduced.
//!
//! Lockstep sources must have equal labels; their field types may differ.
//! The optional name binding receives the field spelling as text. A conversion
//! produces a structural record whose fields all have the requested type.
//!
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

/// Check a space map once against its point and positional bindings.
pub(super) fn check_space_map_expr(
    checker: &mut TypeChecker<'_>,
    expr_id: HirId,
    space: DefId,
    binder: DefId,
    binder_name: Symbol,
    additional: &mut [(HirExpression, DefId, Symbol)],
    first_coordinate: Option<(DefId, Symbol)>,
    remaining_coordinates: &[(DefId, Symbol)],
    conversion: Option<TypeId>,
    body: &mut HirBlock,
    span: radix_lexer::Span,
) -> TypeId {
    if !additional.is_empty() {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::MapFieldsMultipleSources,
            span,
        );
        return checker.error_type;
    }
    let Some(domain) = checker.types.space_domain(space).cloned() else {
        return checker.error_type;
    };
    let coordinates: Vec<_> = first_coordinate
        .into_iter()
        .chain(remaining_coordinates.iter().copied())
        .collect();
    if !coordinates.is_empty() && coordinates.len() != domain.axes.len() {
        checker.errors.push(
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ForLoopApudArityMismatch,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("expected", domain.axes.len().to_string())
            .with_arg("actual", coordinates.len().to_string()),
        );
        return checker.error_type;
    }
    let point = checker.types.point(radix_types::SpaceRef::Named(space));
    let shape = checker
        .types
        .intern_index(radix_types::IndexExpr::Tuple(domain.extents()));
    let point_tensor = checker.types.tensor_with_shape(point, shape);
    checker.push_scope();
    checker.insert_binding(binder, point);
    let number = checker.number_type();
    checker.types.array(number);
    let coordinate_types = super::tensor_index::host_coordinate_types(
        checker,
        point_tensor,
        number,
        coordinates.len(),
    )
    .unwrap_or_else(|| vec![number; coordinates.len()]);
    for ((def, _), ty) in coordinates.iter().zip(coordinate_types) {
        checker.insert_binding(*def, ty);
        checker.loop_facts.dimension_binders.insert(*def);
    }
    checker.seed_coordinates_partial(
        point_tensor,
        None,
        &coordinates,
        super::tensor_index::PartialBind::Whole,
    );
    let space_ty = checker.types.intern(Type::Space(space));
    let mut prelude_len = 0usize;
    checker.validate_labeled_apud_coordinates(
        expr_id,
        space_ty,
        span,
        radix_hir::HirForMode::From,
        coordinates.len(),
        &mut prelude_len,
        body,
        true,
    );
    body.discipline.pure = true;
    checker
        .control_stack
        .push(super::expr::ControlFrame::Boundary);
    let inferred = if let Some(element) = conversion {
        let previous = std::mem::replace(
            &mut checker.body.return_channel,
            super::state::ReturnChannel::Expected(element),
        );
        checker.check_block(body, None);
        checker.body.return_channel = previous;
        Some(element)
    } else {
        checker
            .with_inferred_return(|tc| tc.check_block(body, None))
            .1
    };
    checker.control_stack.pop();
    super::reduction::check_map_body_laws(checker, &coordinates, (binder, binder_name), body);
    checker.release_range_binders(coordinates.iter().map(|(def, _)| *def));
    checker.pop_scope();
    let term = checker.resolve_inferred_type(inferred.unwrap_or(checker.error_type));
    let element = conversion.unwrap_or(term);
    let storage_element = checker.peel_nominal_aliases(checker.resolve_inferred_type(element));
    if !checker.is_tensor_numeric_element(element)
        || !matches!(
            checker.types.get(storage_element),
            Type::Primitive(_) | Type::SizedNumeric(_, _)
        )
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::SpaceMapElementUnsupported,
            span,
        );
        return checker.error_type;
    }
    let values = checker.types.tensor_with_shape(element, shape);
    let boolean = checker.types.primitive(Primitive::Bool);
    let valid = checker.types.tensor_with_shape(boolean, shape);
    let Some((values_name, valid_name)) = checker
        .interner
        .and_then(|i| Some((i.lookup("values")?, i.lookup("valid")?)))
    else {
        return checker.error_type;
    };
    checker
        .types
        .record(vec![(values_name, values), (valid_name, valid)])
}

/// Unroll a field map into one checked body clone per field.
///
/// `source` is checked here; an empty field set checks a clone without a field type.
/// The binder is installed in a temporary scope around each step, and every
/// definition inside the clone is remapped first. Returns the map's result
/// type: the source type, or a record of the requested conversion type.
pub(super) fn check_map_fields_expr(
    checker: &mut TypeChecker<'_>,
    source: &mut HirExpression,
    source_ty: TypeId,
    binder: DefId,
    binder_name: Symbol,
    additional: &mut [(HirExpression, DefId, Symbol)],
    name_binding: Option<(DefId, Symbol)>,
    conversion: Option<TypeId>,
    authored_body: &mut HirBlock,
    steps: &mut Vec<HirFieldStep>,
    _span: Span,
) -> TypeId {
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
    if !class_fields_reachable(checker, dispatch_ty, source.span) {
        // Recover the declared result type to avoid unrelated return-type errors.
        // Field reads are already covered by the single map refusal above.
        if let Some(conversion) = conversion {
            let error_count = checker.errors.len();
            let fields = super::for_fields::field_slots(checker, dispatch_ty, source.span);
            checker.errors.truncate(error_count);
            if let Some(fields) = fields {
                return checker
                    .types
                    .record(fields.into_iter().map(|(name, _)| (name, conversion)));
            }
        }
        return source_ty;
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
    let mut extra_fields = Vec::with_capacity(additional.len());
    for (extra, _, _) in additional.iter_mut() {
        let ty = checker.check_expr(extra);
        let ty = checker
            .types
            .peel_access_marker(checker.resolve_inferred_type(ty))
            .1;
        if ty == checker.error_type {
            return ty;
        }
        if matches!(checker.types.get(ty), Type::Param(_)) {
            let ty_name = checker.format_type_for_diagnostic(ty);
            checker.error_id_with_args(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiStructureUnresolved,
                extra.span,
                &[("type", ty_name)],
            );
            return checker.error_type;
        }
        if !class_fields_reachable(checker, ty, extra.span) {
            return conversion.map_or(source_ty, |conversion| {
                checker
                    .types
                    .record(fields.iter().map(|(name, _)| (*name, conversion)))
            });
        }
        let Some(slots) = super::for_fields::field_slots(checker, ty, extra.span) else {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiRequiresRecordOrClass,
                extra.span,
            );
            return checker.error_type;
        };
        if slots.len() != fields.len()
            || fields
                .iter()
                .any(|(name, _)| !slots.iter().any(|(other, _)| name == other))
        {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::MapFieldsLabelMismatch,
                extra.span,
            );
            return checker.error_type;
        }
        extra_fields.push(slots);
    }
    let mut bindings: Vec<_> = additional
        .iter()
        .map(|(_, def, name)| (*def, *name))
        .collect();
    if let Some(name) = name_binding {
        bindings.push(name);
    }
    let text = checker.types.primitive(Primitive::String);
    // No field type exists for an empty class, but its body still needs
    // ordinary checking and the map return and purity laws.
    if fields.is_empty() {
        let mut checked_body = authored_body.clone();
        checker.push_scope();
        checker.insert_binding_with_scalar(binder, checker.error_type, false, false);
        for (def, _) in &bindings {
            checker.insert_binding_with_scalar(*def, checker.error_type, false, false);
        }
        checker.with_inferred_return(|tc| tc.check_block(&mut checked_body, None));
        super::reduction::check_map_body_laws(
            checker,
            &bindings,
            (binder, binder_name),
            &checked_body,
        );
        checker.release_range_binders(
            std::iter::once(binder).chain(bindings.iter().map(|(def, _)| *def)),
        );
        checker.pop_scope();
        // Preserve the authored tree, including any expressions rewritten by
        // checking, while giving the later purity pass the receiver/callee
        // types it needs. There is no field type to specialize in this case.
        let mut types = EmptyBodyTypes::default();
        types.visit_block(&checked_body);
        types.visit_block_mut(authored_body);
    }
    let result_type = conversion.map(|ty| {
        checker
            .types
            .record(fields.iter().map(|(name, _)| (*name, ty)))
    });
    let mut checked_steps = Vec::with_capacity(fields.len());
    for (name, field_ty) in fields {
        let mut step_body = authored_body.clone();
        let remap = freshen_defs(
            &mut checker.ids.next_synthetic_def,
            &mut checker.ids.next_hir_id,
            &mut step_body,
        );
        super::for_fields::remap_comma_heads(&mut checker.comma_head_coords, remap);
        super::for_fields::prune_field_walk_matches(
            checker,
            name,
            field_ty,
            binder,
            &mut step_body,
        );
        for ((_, def, _), slots) in additional.iter().zip(&extra_fields) {
            let Some((_, ty)) = slots.iter().find(|(label, _)| *label == name) else {
                return checker.error_type;
            };
            let ty = *ty;
            super::for_fields::prune_field_walk_matches(checker, name, ty, *def, &mut step_body);
        }
        // A map body is a pure term body; marking the clone lets the purity
        // pass refuse impure bodies without a map-specific walk.
        step_body.discipline.pure = true;
        checker.push_scope();
        checker.insert_binding_with_scalar(binder, field_ty, false, false);
        for ((_, def, _), slots) in additional.iter().zip(&extra_fields) {
            let Some((_, ty)) = slots.iter().find(|(label, _)| *label == name) else {
                return checker.error_type;
            };
            let ty = *ty;
            checker.insert_binding_with_scalar(*def, ty, false, false);
        }
        if let Some((def, _)) = name_binding {
            checker.insert_binding_with_scalar(def, text, false, false);
        }
        // A step's `redde` infers that field's new value, not the enclosing
        // function's return type.
        let (_, inferred) = checker.with_inferred_return(|tc| tc.check_block(&mut step_body, None));
        let term = checker.resolve_inferred_type(inferred.unwrap_or(checker.error_type));
        // With no `→`, the field keeps its own type: the term must return it.
        let error_start = checker.errors.len();
        let term_carrier = checker.types.peel_access_marker(term).1;
        let field_carrier = checker
            .types
            .peel_access_marker(conversion.unwrap_or(field_ty))
            .1;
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
        super::reduction::check_map_body_laws(
            checker,
            &bindings,
            (binder, binder_name),
            &step_body,
        );
        checker.release_range_binders(
            std::iter::once(binder).chain(bindings.iter().map(|(def, _)| *def)),
        );
        checker.pop_scope();
        checked_steps.push(HirFieldStep {
            name,
            body: Box::new(step_body),
        });
    }
    *steps = checked_steps;
    // Without conversion, preserve the first source type.
    result_type.unwrap_or_else(|| checker.resolve_inferred_type(source_ty))
}

/// Refuse the whole map once if any instance field cannot be reached.
fn class_fields_reachable(checker: &mut TypeChecker<'_>, ty: TypeId, span: Span) -> bool {
    if let Type::Struct(owner) = checker.types.get(ty)
        && let Some(info) = checker.nominals.structs.get(owner)
        && info.fields.values().any(|field| {
            field.modifier != Some(radix_syntax::FieldModifier::Const)
                && !checker.member_reachable(*owner, field.visibility)
        })
    {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::MapClassFieldsUnreachable,
            span,
        );
        return false;
    }
    true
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
