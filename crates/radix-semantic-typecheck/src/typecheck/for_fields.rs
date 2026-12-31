//! Typecheck a concrete field walk: `itera ex <subject> apud [name] sit value`.
//!
//! `check_itera_expr` sends a walk here when the mode is `ex`, the head carries
//! at least one `apud` name, and the source peels to a structural record or a
//! nominal `genus`. The walk is unrolled at typecheck: one checked body clone
//! per immediate instance field, each with `name` bound as text and `value`
//! bound to that field's own concrete type. Static (`fixum`) class fields are
//! excluded, and no union or erased carrier is introduced.
//!
//! Field order is decided here for determinism only; a program may not depend
//! on it. Class fields follow the declaration's source order; record fields are
//! sorted by spelling.
//!
//! Each step body clone has every definition bound inside it remapped to a
//! fresh identity, so the steps are independently typed and lowered. The
//! authored body stays in the HIR node untyped for re-emission.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::member_privacy::MemberAccess;
use super::*;
use radix_hir::HirFieldStep;
use radix_hir::visit::{HirVisitor, HirVisitorMut};
use radix_hir::visit::{
    walk_block, walk_expr_mut, walk_function, walk_local_mut, walk_pattern_mut, walk_stmt_mut,
};

/// Checked field-walk pieces handed back to expression dispatch.
///
/// Expression dispatch owns the authored body's move into the new node; this
/// carries the binder identities and spellings with the checked step clones.
pub(super) struct FieldWalk {
    /// `apud` binder receiving each field's spelling as text.
    pub(super) name_binding: DefId,
    /// Source spelling of the `apud` binder.
    pub(super) name_binding_name: Symbol,
    /// Element binder receiving each field's value at its own type.
    pub(super) value_binding: DefId,
    /// Source spelling of the value binder.
    pub(super) value_binding_name: Symbol,
    /// One checked clone per immediate instance field.
    pub(super) steps: Vec<HirFieldStep>,
}

/// Refuse a lockstep/comma walk whose source is a record or class.
///
/// The caller has already checked the source. A field walk is a single-subject
/// `apud` form, so a joined or comma-separated head is refused by name rather
/// than reported as a missing list carrier. Returns whether it refused.
pub(super) fn refuse_joined_field_walk(
    checker: &mut TypeChecker<'_>,
    dispatch_ty: TypeId,
    span: Span,
) -> bool {
    let peeled = checker
        .types
        .peel_access_marker(checker.resolve_inferred_type(dispatch_ty))
        .1;
    if !matches!(checker.types.get(peeled), Type::Record(_) | Type::Struct(_)) {
        return false;
    }
    checker.error_id(
        SemanticErrorKind::TypeMismatch,
        radix_diagnostics::DiagnosticId::ForLoopCampiLockstepUnsupported,
        span,
    );
    true
}

/// Unroll a field walk over `dispatch_ty` into one checked body clone per field.
///
/// `source` is already checked; `body` is the authored body and is never
/// checked here. The two binders are installed in a temporary scope around each
/// step, and every definition inside the clone is remapped first. Returns the
/// binders and steps for expression dispatch, or `None` after a named refusal.
#[allow(clippy::too_many_arguments)]
pub(super) fn check_field_walk(
    checker: &mut TypeChecker<'_>,
    dispatch_ty: TypeId,
    coordinate_bindings: &[(DefId, Symbol)],
    binding: DefId,
    binding_name: Symbol,
    mutable: bool,
    source: &HirExpression,
    guard: Option<&radix_hir::HirLoopGuard>,
    filter: Option<&HirExpression>,
    body: &HirBlock,
    span: Span,
) -> Option<FieldWalk> {
    // The two-or-more `apud` names are the shape that would need one position
    // per name; a field walk names the field with exactly one.
    if coordinate_bindings.len() != 1 {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopCampiRequiresSingleApud,
            span,
        );
        return None;
    }
    // A field value is a read of an immutable member, so a writable element
    // binder has nothing to write.
    if mutable {
        checker.error_id(
            SemanticErrorKind::TypeMismatch,
            radix_diagnostics::DiagnosticId::ForLoopCampiBinderRequiresLet,
            span,
        );
        return None;
    }
    let fields = match field_slots(checker, dispatch_ty, source.span) {
        Some(fields) => fields,
        None => {
            checker.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiRequiresRecordOrClass,
                source.span,
            );
            return None;
        }
    };
    let text = checker.text_type();
    let mut steps = Vec::with_capacity(fields.len());
    for (name, ty) in fields {
        let mut step_body = body.clone();
        if let Some(filter_expr) = filter {
            let cond = filter_expr.clone();
            let block_span = step_body.span;
            let if_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            let stmt_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            step_body = HirBlock::simple(
                vec![HirStatement {
                    id: stmt_id,
                    kind: HirStatementKind::Expr(HirExpression {
                        id: if_id,
                        kind: HirExpressionKind::If {
                            cond: Box::new(cond),
                            then_block: step_body,
                            then_catch: None,
                            else_block: None,
                        },
                        ty: None,
                        span: block_span,
                    }),
                    span: block_span,
                }],
                None,
                block_span,
            );
        }
        if let Some(guard) = guard {
            let cond = (*guard.cond).clone();
            let cond_span = cond.span;
            let break_stmt_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            let if_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            let stmt_id = HirId(checker.ids.next_hir_id);
            checker.ids.next_hir_id += 1;
            let break_block = HirBlock::simple(
                vec![HirStatement {
                    id: break_stmt_id,
                    kind: HirStatementKind::Break(None),
                    span: cond_span,
                }],
                None,
                cond_span,
            );
            let (then_block, else_block) = match guard.polarity {
                radix_hir::HirLoopGuardPolarity::While => (
                    HirBlock::simple(Vec::new(), None, cond_span),
                    Some(break_block),
                ),
                radix_hir::HirLoopGuardPolarity::Until => (break_block, None),
            };
            let guard_stmt = HirStatement {
                id: stmt_id,
                kind: HirStatementKind::Expr(HirExpression {
                    id: if_id,
                    kind: HirExpressionKind::If {
                        cond: Box::new(cond),
                        then_block,
                        then_catch: None,
                        else_block,
                    },
                    ty: None,
                    span: cond_span,
                }),
                span: cond_span,
            };
            step_body.statements.insert(0, guard_stmt);
        }
        let remap = freshen_defs(
            &mut checker.ids.next_synthetic_def,
            &mut checker.ids.next_hir_id,
            &mut step_body,
        );
        remap_comma_heads(&mut checker.comma_head_coords, remap);
        prune_field_walk_matches(checker, name, ty, binding, &mut step_body);
        checker.push_scope();
        checker.insert_binding_with_scalar(coordinate_bindings[0].0, text, false, false);
        checker.insert_binding_with_scalar(binding, ty, false, false);
        checker.check_loop_block_over(std::iter::empty(), &mut step_body);
        checker.release_range_binders([coordinate_bindings[0].0, binding]);
        checker.pop_scope();
        steps.push(HirFieldStep {
            name,
            body: Box::new(step_body),
        });
    }
    Some(FieldWalk {
        name_binding: coordinate_bindings[0].0,
        name_binding_name: coordinate_bindings[0].1,
        value_binding: binding,
        value_binding_name: binding_name,
        steps,
    })
}

/// Immediate instance fields of a record or genus, in the producer's order.
///
/// Class fields come from the declaration in source order with static fields
/// skipped; record fields are sorted by spelling. Both orders exist for
/// determinism only and are not promised to a program.
pub(super) fn field_slots(
    checker: &mut TypeChecker<'_>,
    dispatch_ty: TypeId,
    span: Span,
) -> Option<Vec<(Symbol, TypeId)>> {
    match checker.types.get(dispatch_ty).clone() {
        // WHY: a record's field map has no order; sorting by spelling makes the
        // unrolled steps reproducible. No field order is promised to a program.
        Type::Record(fields) => {
            let mut slots: Vec<(Symbol, TypeId)> = fields.into_iter().collect();
            slots.sort_by(|left, right| {
                checker
                    .spelling_of(left.0)
                    .cmp(checker.spelling_of(right.0))
            });
            Some(slots)
        }
        // WHY: declaration order is the stable order here; no field order is
        // promised to a program, so a walk may not depend on it.
        Type::Struct(def_id) => {
            let order = checker.nominals.struct_field_order.get(&def_id)?.clone();
            let mut slots = Vec::with_capacity(order.len());
            for name in order {
                let ty = checker.nominals.structs.get(&def_id)?.fields.get(&name)?.ty;
                // The field read is an ordinary member read: a private field
                // outside its genus is denied exactly as `x.name` would be.
                checker.check_field_visibility(dispatch_ty, name, MemberAccess::Read, span);
                slots.push((name, ty));
            }
            Some(slots)
        }
        _ => None,
    }
}

impl TypeChecker<'_> {
    /// Resolve one interned spelling for deterministic ordering.
    fn spelling_of(&self, name: Symbol) -> &str {
        self.interner.map_or("", |interner| interner.resolve(name))
    }
}

/// Drop impossible `discerne` arms over `value_binding` before checking a field step.
///
/// Each field step binds `value_binding` to one concrete `field_ty`. Any
/// `discerne` expression in the step body whose single scrutinee is
/// `value_binding` has its incompatible arms removed prior to typechecking so
/// those arms are not checked against `field_ty`. If no arm (and no catchall)
/// survives, `itera_campi_field_unmatched` is emitted and the `discerne` is
/// replaced with an empty block so `SEM040` does not fire on top of it.
pub(super) fn prune_field_walk_matches(
    checker: &mut TypeChecker<'_>,
    field_name: Symbol,
    field_ty: TypeId,
    value_binding: DefId,
    block: &mut HirBlock,
) {
    struct MatchPruner<'a, 'tcx> {
        checker: &'a mut TypeChecker<'tcx>,
        field_name: Symbol,
        field_ty: TypeId,
        value_binding: DefId,
    }

    impl HirVisitorMut for MatchPruner<'_, '_> {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Match {
                scrutinees, arms, ..
            } = &mut expr.kind
                && scrutinees.len() == 1
                && matches!(scrutinees[0].kind, HirExpressionKind::Path(def_id) if def_id == self.value_binding)
            {
                arms.retain_mut(|arm| {
                    let Some(pattern) = arm.patterns.first_mut() else {
                        return true;
                    };
                    pattern_matches_field_type(self.checker, pattern, self.field_ty)
                });
                if arms.is_empty() {
                    let field = self.checker.spelling_of(self.field_name).to_owned();
                    let ty = self.checker.format_type_for_diagnostic(self.field_ty);
                    self.checker.error_id_with_args(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::ForLoopCampiFieldUnmatched,
                        expr.span,
                        &[("field", field), ("type", ty)],
                    );
                    expr.kind =
                        HirExpressionKind::Block(HirBlock::simple(Vec::new(), None, expr.span));
                    return;
                }
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut pruner = MatchPruner {
        checker,
        field_name,
        field_ty,
        value_binding,
    };
    pruner.visit_block_mut(block);
}

fn pattern_matches_field_type(
    checker: &mut TypeChecker<'_>,
    pattern: &mut HirPattern,
    field_ty: TypeId,
) -> bool {
    match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => true,
        HirPattern::Alias(_, _, inner) => pattern_matches_field_type(checker, inner, field_ty),
        HirPattern::Or(alternatives) => {
            alternatives.retain_mut(|alt| pattern_matches_field_type(checker, alt, field_ty));
            if alternatives.len() == 1 {
                *pattern = alternatives.pop().expect("single alternative");
                return true;
            }
            !alternatives.is_empty()
        }
        HirPattern::TypeTest { ty, candidate, .. } => {
            let resolved_field = checker.resolve_inferred_type(field_ty);
            if resolved_field == checker.error_type
                || matches!(
                    checker.types.get(resolved_field),
                    Type::Infer(_) | Type::Primitive(Primitive::Unknown)
                )
            {
                return true;
            }
            let named_ty = checker.resolve_inferred_type(*ty);
            let target = if let Some(candidate_def) = *candidate {
                let candidate_ty = checker.types.intern(Type::Struct(candidate_def));
                let candidate_is_member =
                    checker.union_members_of(field_ty).is_some_and(|members| {
                        members
                            .iter()
                            .copied()
                            .any(|member| checker.member_type_equals(member, candidate_ty))
                    });
                if candidate_is_member {
                    candidate_ty
                } else {
                    named_ty
                }
            } else {
                named_ty
            };
            checker.type_pattern_in_closed_set(field_ty, target)
        }
        HirPattern::Family { family, .. } => {
            let resolved_field = checker.resolve_inferred_type(field_ty);
            if resolved_field == checker.error_type
                || matches!(
                    checker.types.get(resolved_field),
                    Type::Infer(_) | Type::Primitive(Primitive::Unknown)
                )
            {
                return true;
            }
            match checker.union_members_of(resolved_field) {
                Some(members) => members.into_iter().any(|member| {
                    super::pattern::family_matches_type(checker.types, member, *family)
                }),
                None => super::pattern::family_matches_type(checker.types, resolved_field, *family),
            }
        }
        HirPattern::Variant(variant_def, _) => {
            let Some(parent) = checker.variants.variant_parent.get(variant_def).copied() else {
                return true;
            };
            if let Some(expected_parent) = checker.enum_def_from_type(field_ty) {
                return expected_parent == parent;
            }
            checker.union_members_of(field_ty).is_some_and(|members| {
                members
                    .into_iter()
                    .any(|member| checker.enum_def_from_type(member) == Some(parent))
            })
        }
        HirPattern::Literal(lit) | HirPattern::NegatedLiteral(lit) => {
            literal_matches_type(checker, lit, field_ty)
        }
    }
}

fn literal_matches_type(
    checker: &TypeChecker<'_>,
    lit: &radix_hir::HirLiteral,
    field_ty: TypeId,
) -> bool {
    let resolved = checker.resolve_inferred_type(field_ty);
    match checker.types.get(resolved) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => literal_matches_type(checker, lit, *inner),
        Type::Union(members) => members
            .iter()
            .copied()
            .any(|member| literal_matches_type(checker, lit, member)),
        Type::Option(inner) => {
            matches!(lit, radix_hir::HirLiteral::Nil) || literal_matches_type(checker, lit, *inner)
        }
        Type::Primitive(Primitive::Unknown) | Type::Infer(_) => true,
        Type::Primitive(Primitive::None) => matches!(lit, radix_hir::HirLiteral::Nil),
        Type::Primitive(Primitive::Bool) => matches!(lit, radix_hir::HirLiteral::Bool(_)),
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => {
            matches!(lit, radix_hir::HirLiteral::String(_))
        }
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
            matches!(lit, radix_hir::HirLiteral::Ascii(_))
        }
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            matches!(lit, radix_hir::HirLiteral::Bytes(_))
        }
        Type::Primitive(Primitive::Regex) => matches!(lit, radix_hir::HirLiteral::Regex(..)),
        Type::Primitive(Primitive::Json) | Type::Primitive(Primitive::Value) => {
            matches!(lit, radix_hir::HirLiteral::JsonValue(_))
        }
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
        | Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::PolicyFloat(..) => matches!(
            lit,
            radix_hir::HirLiteral::Int(_)
                | radix_hir::HirLiteral::IntText { .. }
                | radix_hir::HirLiteral::BigInt(_)
                | radix_hir::HirLiteral::Infinity
                | radix_hir::HirLiteral::NaN
                | radix_hir::HirLiteral::Float(_)
                | radix_hir::HirLiteral::FloatText { .. }
        ),
        _ => false,
    }
}

/// Give every definition bound inside `block` a fresh identity from `next`.
///
/// The collector observes the same definition events as the immutable walker,
/// so every binder a path inside the clone can read is remapped with it.
#[doc(hidden)]
pub fn freshen_defs(next_def: &mut u32, next_hir: &mut u32, block: &mut HirBlock) -> FreshenedIds {
    let mut defined = Vec::new();
    walk_block(&mut DefCollector(&mut defined), block);
    apply_freshened_defs(next_def, next_hir, &defined, |rewriter| {
        rewriter.visit_block_mut(block);
    })
}

/// Give every definition bound inside `func` (params, locals, binders) a fresh identity.
pub(super) fn freshen_function_defs(
    next_def: &mut u32,
    next_hir: &mut u32,
    func: &mut HirFunction,
) -> FreshenedIds {
    let mut defined = Vec::new();
    walk_function(&mut DefCollector(&mut defined), func);
    apply_freshened_defs(next_def, next_hir, &defined, |rewriter| {
        rewriter.visit_function_mut(func);
    })
}

#[doc(hidden)]
pub struct FreshenedIds {
    defs: FxHashMap<DefId, DefId>,
    exprs: FxHashMap<HirId, HirId>,
}

pub(super) fn remap_comma_heads(
    metadata: &mut FxHashMap<HirId, crate::lower::CommaHeadCoordMeta>,
    ids: FreshenedIds,
) {
    for (old, new) in ids.exprs {
        if let Some(mut meta) = metadata.get(&old).cloned() {
            meta.shadowed_outer = meta
                .shadowed_outer
                .into_iter()
                .map(|(key, value)| {
                    (
                        *ids.defs.get(&key).unwrap_or(&key),
                        *ids.defs.get(&value).unwrap_or(&value),
                    )
                })
                .collect();
            metadata.insert(new, meta);
        }
    }
}

fn apply_freshened_defs(
    next_def: &mut u32,
    next_hir: &mut u32,
    defined: &[DefId],
    visit: impl FnOnce(&mut DefRewriter<'_>),
) -> FreshenedIds {
    let mut map: FxHashMap<DefId, DefId> = FxHashMap::default();
    for &def_id in defined {
        if map.contains_key(&def_id) {
            continue;
        }
        map.insert(def_id, DefId(*next_def));
        *next_def += 1;
    }
    let mut rewriter = DefRewriter {
        map: &map,
        next_hir,
        exprs: FxHashMap::default(),
    };
    visit(&mut rewriter);
    let exprs = rewriter.exprs;
    FreshenedIds { defs: map, exprs }
}

/// Collect every definition identity bound inside a block.
struct DefCollector<'a>(&'a mut Vec<DefId>);

impl HirVisitor for DefCollector<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.0.push(def_id);
    }
}

/// Rewrite definition sites and the paths that read them.
struct DefRewriter<'a> {
    map: &'a FxHashMap<DefId, DefId>,
    next_hir: &'a mut u32,
    exprs: FxHashMap<HirId, HirId>,
}

impl DefRewriter<'_> {
    fn next_id(&mut self) -> HirId {
        let id = HirId(*self.next_hir);
        *self.next_hir += 1;
        id
    }

    fn def(&self, def_id: &mut DefId) {
        if let Some(mapped) = self.map.get(def_id) {
            *def_id = *mapped;
        }
    }

    fn defs(&self, defs: &mut [(DefId, Symbol)]) {
        for (def_id, _) in defs {
            self.def(def_id);
        }
    }
}

impl HirVisitorMut for DefRewriter<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        let old = expr.id;
        expr.id = self.next_id();
        self.exprs.insert(old, expr.id);
        match &mut expr.kind {
            HirExpressionKind::Path(def_id) => self.def(def_id),
            HirExpressionKind::For {
                coordinates,
                binding,
                ..
            } => {
                self.defs(coordinates);
                self.def(binding);
            }
            HirExpressionKind::ForLockstep {
                coordinates,
                bindings,
                ..
            } => {
                self.defs(coordinates);
                self.defs(bindings);
            }
            HirExpressionKind::ForRange { bindings, .. } => self.defs(bindings),
            HirExpressionKind::ForFields {
                name_binding,
                value_binding,
                ..
            } => {
                self.def(name_binding);
                self.def(value_binding);
            }
            HirExpressionKind::MapFields {
                binder,
                additional,
                name_binding,
                coordinates,
                ..
            } => {
                self.def(binder);
                for (_, def, _) in additional {
                    self.def(def);
                }
                if let Some((def, _)) = name_binding {
                    self.def(def);
                }
                self.defs(coordinates);
            }
            HirExpressionKind::Reduction {
                coordinates,
                walk_coordinates,
                binding,
                raw_binding,
                lockstep,
                ..
            } => {
                self.defs(coordinates);
                self.defs(walk_coordinates);
                if let Some((def_id, _)) = raw_binding {
                    self.def(def_id);
                }
                if let Some((def_id, _)) = binding {
                    self.def(def_id);
                }
                for extra in lockstep {
                    if let Some((def_id, _)) = &mut extra.raw_binding {
                        self.def(def_id);
                    }
                    self.def(&mut extra.binding.0);
                }
            }
            HirExpressionKind::CarriedReduce { carry, .. } => {
                self.def(&mut carry.0);
            }
            HirExpressionKind::Scan {
                coordinates,
                binding,
                ..
            } => {
                self.defs(coordinates);
                self.def(&mut binding.0);
            }
            HirExpressionKind::Sort {
                binding: Some((def_id, _)),
                ..
            } => {
                self.def(def_id);
            }
            _ => {}
        }
        walk_expr_mut(self, expr);
    }

    fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
        stmt.id = self.next_id();
        walk_stmt_mut(self, stmt);
    }

    fn visit_local_mut(&mut self, local: &mut HirLocal) {
        self.def(&mut local.def_id);
        walk_local_mut(self, local);
    }

    fn visit_param_mut(&mut self, param: &mut HirParam) {
        self.def(&mut param.def_id);
        if let Some(default) = &mut param.default {
            self.visit_expr_mut(default);
        }
    }

    fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
        self.def(&mut cape.binding_def_id);
        self.visit_block_mut(&mut cape.body);
    }

    fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
        match pattern {
            HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
                if let Some((def_id, _)) = binding {
                    self.def(def_id);
                }
            }
            HirPattern::Binding(def_id, _) | HirPattern::Alias(def_id, _, _) => self.def(def_id),
            _ => {}
        }
        walk_pattern_mut(self, pattern);
    }
}
