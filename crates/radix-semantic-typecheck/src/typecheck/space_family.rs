//! Scoped family witness registration, specialization, compatibility, and escape checking.
//!
//! Under Revised Ruling 8 (`#4418`), applying a space family to immutable value
//! arguments creates no new nominal domain. This module records family signatures
//! (`SpaceFamilySpec`), validates generic witness kinds (`space T`, `point P`,
//! `size N`) and immutable value witness bindings (`DefId`, never spelling),
//! registers scoped [`SpaceApplicationWitness`] evidence, and rejects escaping
//! locals that outlive their owning witness.

use super::*;
use radix_diagnostics::DiagnosticId;
use radix_hir::{
    HirExpression, HirExpressionKind, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind,
    visit::{HirVisitor, walk_expr},
};
use radix_lexer::{Span, Symbol};
use radix_syntax::SpaceParamKind;
use radix_types::{
    AppliedArg, SpaceApplicationWitness, SpaceFamilyParam, SpaceFamilySpec, SpaceFamilyValueParam,
    SpaceRef, SpaceWitnessArg,
};

struct ValueParamUseFinder<'a> {
    targets: &'a FxHashSet<DefId>,
    found: FxHashSet<DefId>,
}

impl<'a> HirVisitor for ValueParamUseFinder<'a> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = expr.kind
            && self.targets.contains(&def_id)
        {
            self.found.insert(def_id);
        }
        walk_expr(self, expr);
    }
}

fn collect_used_value_params(space: &HirSpaceDecl) -> FxHashSet<DefId> {
    let targets: FxHashSet<DefId> = space.value_params.iter().map(|p| p.def_id).collect();
    if targets.is_empty() {
        return FxHashSet::default();
    }
    let mut finder = ValueParamUseFinder {
        targets: &targets,
        found: FxHashSet::default(),
    };
    for axis in &space.axes {
        finder.visit_expr(&axis.domain);
    }
    for constraint in &space.constraints {
        finder.visit_expr(&constraint.predicate);
    }
    for method in &space.methods {
        finder.visit_expr(&method.body);
    }
    finder.found
}

fn collect_apply_exprs_from_space(
    expr: &HirSpaceExpr,
    out: &mut FxHashMap<(u32, u32), HirSpaceExpr>,
) {
    match &expr.kind {
        HirSpaceExprKind::Apply { base, .. } => {
            out.insert((expr.span.start, expr.span.end), expr.clone());
            collect_apply_exprs_from_space(base, out);
        }
        HirSpaceExprKind::Paren(inner)
        | HirSpaceExprKind::Specialize { base: inner, .. }
        | HirSpaceExprKind::Refine { base: inner, .. } => {
            collect_apply_exprs_from_space(inner, out);
        }
        HirSpaceExprKind::Binder {
            domain: left,
            body: right,
            ..
        } => {
            out.insert((expr.span.start, expr.span.end), expr.clone());
            collect_apply_exprs_from_space(left, out);
            collect_apply_exprs_from_space(right, out);
        }
        HirSpaceExprKind::Mapping {
            domain: left,
            codomain: right,
        }
        | HirSpaceExprKind::Binary { left, right, .. }
        | HirSpaceExprKind::Relation { left, right } => {
            collect_apply_exprs_from_space(left, out);
            collect_apply_exprs_from_space(right, out);
        }
        HirSpaceExprKind::Named { .. } => {}
    }
}

pub(super) fn collect_authored_space_exprs(
    form: &radix_hir::HirTypeForm,
    out_by_ty: &mut FxHashMap<TypeId, HirSpaceExpr>,
    out_by_span: &mut FxHashMap<(u32, u32), HirSpaceExpr>,
) {
    for arg in &form.args {
        match arg {
            radix_hir::HirTypeFormArg::Space(space) => {
                out_by_ty.insert(form.ty, (**space).clone());
                collect_apply_exprs_from_space(space, out_by_span);
            }
            radix_hir::HirTypeFormArg::Type(child) => {
                collect_authored_space_exprs(child, out_by_ty, out_by_span);
            }
            _ => {}
        }
    }
}

fn space_ref_contains_def(space: &SpaceRef, target: DefId) -> bool {
    match space {
        SpaceRef::Named(def_id) => *def_id == target,
        SpaceRef::Specialize { base, .. }
        | SpaceRef::Refine { base, .. }
        | SpaceRef::Apply { base, .. } => space_ref_contains_def(base, target),
        SpaceRef::Mapping { domain, codomain }
        | SpaceRef::Binder {
            domain,
            body: codomain,
            ..
        } => space_ref_contains_def(domain, target) || space_ref_contains_def(codomain, target),
        SpaceRef::Binary { left, right, .. } | SpaceRef::Relation { left, right } => {
            space_ref_contains_def(left, target) || space_ref_contains_def(right, target)
        }
    }
}

fn type_references_any_param(
    types: &TypeTable,
    ty: TypeId,
    space_defs: &FxHashSet<DefId>,
    point_names: &FxHashSet<Symbol>,
) -> bool {
    match types.get(ty) {
        Type::Point(space) => space_defs
            .iter()
            .any(|&def_id| space_ref_contains_def(space, def_id)),
        Type::Space(def_id) => space_defs.contains(def_id),
        Type::Param(name) => point_names.contains(name),
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) | Type::Array(inner) => {
            type_references_any_param(types, *inner, space_defs, point_names)
        }
        Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => items
            .iter()
            .any(|&item| type_references_any_param(types, item, space_defs, point_names)),
        Type::Field {
            domain, element, ..
        } => {
            space_defs
                .iter()
                .any(|&def_id| space_ref_contains_def(domain, def_id))
                || type_references_any_param(types, *element, space_defs, point_names)
        }
        _ => false,
    }
}

fn substitute_space_ref_witnesses(
    space: &SpaceRef,
    space_subst: &FxHashMap<DefId, SpaceRef>,
    type_subst: &FxHashMap<Symbol, TypeId>,
    types: &mut TypeTable,
) -> SpaceRef {
    match space {
        SpaceRef::Named(def_id) => space_subst
            .get(def_id)
            .cloned()
            .unwrap_or_else(|| SpaceRef::Named(*def_id)),
        SpaceRef::Specialize { base, args } => {
            let new_base = substitute_space_ref_witnesses(base, space_subst, type_subst, types);
            let new_args = args
                .iter()
                .map(|arg| match arg {
                    AppliedArg::Type(ty) => AppliedArg::Type(substitute_type_witnesses(
                        *ty,
                        space_subst,
                        type_subst,
                        types,
                    )),
                    other => *other,
                })
                .collect();
            SpaceRef::Specialize {
                base: Box::new(new_base),
                args: new_args,
            }
        }
        SpaceRef::Refine { base, span } => SpaceRef::Refine {
            base: Box::new(substitute_space_ref_witnesses(
                base,
                space_subst,
                type_subst,
                types,
            )),
            span: *span,
        },
        SpaceRef::Apply { base, span } => SpaceRef::Apply {
            base: Box::new(substitute_space_ref_witnesses(
                base,
                space_subst,
                type_subst,
                types,
            )),
            span: *span,
        },
        SpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => SpaceRef::Binder {
            op: *op,
            domain: Box::new(substitute_space_ref_witnesses(
                domain,
                space_subst,
                type_subst,
                types,
            )),
            body: Box::new(substitute_space_ref_witnesses(
                body,
                space_subst,
                type_subst,
                types,
            )),
            span: *span,
        },
        SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
            domain: Box::new(substitute_space_ref_witnesses(
                domain,
                space_subst,
                type_subst,
                types,
            )),
            codomain: Box::new(substitute_space_ref_witnesses(
                codomain,
                space_subst,
                type_subst,
                types,
            )),
        },
        SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
            left: Box::new(substitute_space_ref_witnesses(
                left,
                space_subst,
                type_subst,
                types,
            )),
            op: *op,
            right: Box::new(substitute_space_ref_witnesses(
                right,
                space_subst,
                type_subst,
                types,
            )),
        },
        SpaceRef::Relation { left, right } => SpaceRef::Relation {
            left: Box::new(substitute_space_ref_witnesses(
                left,
                space_subst,
                type_subst,
                types,
            )),
            right: Box::new(substitute_space_ref_witnesses(
                right,
                space_subst,
                type_subst,
                types,
            )),
        },
    }
}

fn substitute_type_witnesses(
    ty: TypeId,
    space_subst: &FxHashMap<DefId, SpaceRef>,
    type_subst: &FxHashMap<Symbol, TypeId>,
    types: &mut TypeTable,
) -> TypeId {
    match types.get(ty).clone() {
        Type::Param(name) => type_subst.get(&name).copied().unwrap_or(ty),
        Type::Space(def_id) => match space_subst.get(&def_id) {
            Some(SpaceRef::Named(target)) => types.space(*target),
            _ => ty,
        },
        Type::Point(space) => {
            let next = substitute_space_ref_witnesses(&space, space_subst, type_subst, types);
            if next == space { ty } else { types.point(next) }
        }
        Type::Field {
            domain,
            element,
            layout,
        } => {
            let next_domain =
                substitute_space_ref_witnesses(&domain, space_subst, type_subst, types);
            let next_elem = substitute_type_witnesses(element, space_subst, type_subst, types);
            if next_domain == domain && next_elem == element {
                ty
            } else {
                types.intern(Type::Field {
                    domain: next_domain,
                    element: next_elem,
                    layout,
                })
            }
        }
        Type::Ref(mutability, inner) => {
            let next = substitute_type_witnesses(inner, space_subst, type_subst, types);
            if next == inner {
                ty
            } else {
                types.reference(mutability, next)
            }
        }
        Type::Option(inner) => {
            let next = substitute_type_witnesses(inner, space_subst, type_subst, types);
            if next == inner {
                ty
            } else {
                types.option(next)
            }
        }
        Type::Array(inner) => {
            let next = substitute_type_witnesses(inner, space_subst, type_subst, types);
            if next == inner { ty } else { types.array(next) }
        }
        _ => ty,
    }
}

fn collect_apply_spans_in_type(
    types: &TypeTable,
    ty: TypeId,
    seen: &mut FxHashSet<TypeId>,
    out: &mut Vec<(u32, u32)>,
) {
    if !seen.insert(ty) {
        return;
    }
    fn collect_in_space(space: &SpaceRef, out: &mut Vec<(u32, u32)>) {
        match space {
            SpaceRef::Apply { base, span } => {
                out.push(*span);
                collect_in_space(base, out);
            }
            SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                collect_in_space(base, out);
            }
            SpaceRef::Mapping { domain, codomain }
            | SpaceRef::Binder {
                domain,
                body: codomain,
                ..
            } => {
                collect_in_space(domain, out);
                collect_in_space(codomain, out);
            }
            SpaceRef::Binary { left, right, .. } | SpaceRef::Relation { left, right } => {
                collect_in_space(left, out);
                collect_in_space(right, out);
            }
            SpaceRef::Named(_) => {}
        }
    }
    match types.get(ty) {
        Type::Point(space) => collect_in_space(space, out),
        Type::Field {
            domain, element, ..
        } => {
            collect_in_space(domain, out);
            collect_apply_spans_in_type(types, *element, seen, out);
        }
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Option(inner)
        | Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. }
        | Type::Heap { element: inner, .. } => {
            collect_apply_spans_in_type(types, *inner, seen, out);
        }
        Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
            for item in items {
                collect_apply_spans_in_type(types, *item, seen, out);
            }
        }
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => {
            collect_apply_spans_in_type(types, *k, seen, out);
            collect_apply_spans_in_type(types, *v, seen, out);
        }
        _ => {}
    }
}

impl TypeChecker<'_> {
    /// Register a space family declaration or partial family alias in dependency order.
    pub(super) fn try_register_family_space_decl(
        &mut self,
        space_def_id: DefId,
        space_span: Span,
        space: &mut HirSpaceDecl,
        local_spaces: &FxHashSet<DefId>,
        final_pass: bool,
    ) -> bool {
        if let Some(derived) = space.derived.clone() {
            if !final_pass && !self.space_expr_bases_ready_in(&derived, local_spaces) {
                return false;
            }
            let enclosing_point_params: FxHashSet<Symbol> = space
                .type_params
                .iter()
                .zip(&space.witness_kinds)
                .filter(|(_, kind)| matches!(kind, Some(SpaceParamKind::Point)))
                .map(|(param, _)| param.name)
                .collect();
            if let Some(spec) =
                self.resolve_family_spec_from_hir(&derived, space_span, &enclosing_point_params)
            {
                self.types.register_space_family(space_def_id, spec);
            }
            return true;
        }

        // Wait for local space dependencies used by value parameter types or axis domains.
        if !final_pass {
            for param in &space.value_params {
                if let Type::Point(dest) = self.types.get(param.ty)
                    && !self.space_ref_bases_ready_in(dest, local_spaces)
                {
                    return false;
                }
            }
            if !self.space_axis_deps_ready(space, local_spaces) {
                return false;
            }
        }

        let used_value_params = collect_used_value_params(space);
        let params: Vec<SpaceFamilyParam> = space
            .type_params
            .iter()
            .enumerate()
            .map(|(idx, param)| SpaceFamilyParam {
                def_id: param.def_id,
                name: param.name,
                kind: space.witness_kinds.get(idx).copied().flatten(),
                is_size: matches!(param.kind, radix_syntax::GenericParamKind::Size),
            })
            .collect();

        let value_params: Vec<SpaceFamilyValueParam> = space
            .value_params
            .iter()
            .map(|param| SpaceFamilyValueParam {
                def_id: param.def_id,
                name: param.name,
                ty: param.ty,
                used: used_value_params.contains(&param.def_id),
            })
            .collect();

        let space_witness_defs: FxHashSet<DefId> = params
            .iter()
            .filter(|p| p.kind == Some(SpaceParamKind::Space))
            .map(|p| p.def_id)
            .collect();
        let point_witness_names: FxHashSet<Symbol> = params
            .iter()
            .filter(|p| p.kind == Some(SpaceParamKind::Point))
            .map(|p| p.name)
            .collect();

        let body_references_witness_type = space.axes.iter().any(|axis| {
            type_references_any_param(
                self.types,
                axis.ty,
                &space_witness_defs,
                &point_witness_names,
            )
        });

        for param in &space.value_params {
            if matches!(param.mode, radix_hir::HirParamMode::Mut) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    param.span,
                );
            }
        }

        let (constant_domain, dependent_domain) =
            if used_value_params.is_empty() && !body_references_witness_type {
                // Check body without registering it as a concrete domain so the
                // family head remains partial until applied.
                let mut spec = self.check_base_space_decl_spec(space_def_id, space_span, space);
                if let Some(domain) = &mut spec {
                    let size_names: FxHashSet<Symbol> = params
                        .iter()
                        .filter(|p| p.is_size)
                        .map(|p| p.name)
                        .collect();
                    domain.type_param_names.retain(|n| size_names.contains(n));
                }
                let dep = if spec.is_none() {
                    self.types.space_dependent_domain(space_def_id).cloned()
                } else {
                    None
                };
                (spec, dep)
            } else {
                // Dependent family body: normalize axis domains and filters by DefId
                // without creating a fake static domain (#4421).
                let dep = self.check_dependent_space_decl_spec(space_def_id, space_span, space);
                (None, dep)
            };

        self.types.register_space_family(
            space_def_id,
            SpaceFamilySpec {
                root_def_id: space_def_id,
                partial_args: Vec::new(),
                params,
                value_params,
                constant_domain,
                dependent_domain,
            },
        );
        true
    }

    pub(super) fn resolve_family_spec_from_hir(
        &mut self,
        expr: &HirSpaceExpr,
        span: Span,
        enclosing_point_params: &FxHashSet<Symbol>,
    ) -> Option<SpaceFamilySpec> {
        match &expr.kind {
            HirSpaceExprKind::Named {
                def_id: Some(def_id),
                ..
            } => self.types.space_family(*def_id).cloned(),
            HirSpaceExprKind::Paren(inner) => {
                self.resolve_family_spec_from_hir(inner, span, enclosing_point_params)
            }
            HirSpaceExprKind::Specialize { base, args } => {
                let base_spec =
                    self.resolve_family_spec_from_hir(base, span, enclosing_point_params)?;
                self.specialize_family_spec(&base_spec, args, expr.span, enclosing_point_params)
            }
            _ => None,
        }
    }

    fn resolve_family_spec_from_ref(
        &mut self,
        space: &SpaceRef,
        span: Span,
    ) -> Option<SpaceFamilySpec> {
        let empty = FxHashSet::default();
        match space {
            SpaceRef::Named(def_id) => self.types.space_family(*def_id).cloned(),
            SpaceRef::Specialize { base, args } => {
                let base_spec = self.resolve_family_spec_from_ref(base, span)?;
                self.specialize_family_spec(&base_spec, args, span, &empty)
            }
            _ => None,
        }
    }

    fn specialize_family_spec(
        &mut self,
        base: &SpaceFamilySpec,
        args: &[AppliedArg],
        span: Span,
        enclosing_point_params: &FxHashSet<Symbol>,
    ) -> Option<SpaceFamilySpec> {
        if base.params.len() != args.len() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                span,
            );
            return None;
        }

        let mut space_subst = FxHashMap::default();
        let mut type_subst = FxHashMap::default();
        let mut size_args = Vec::new();
        for (param, arg) in base.params.iter().zip(args.iter()) {
            match (param.kind, param.is_size, arg) {
                (Some(SpaceParamKind::Space), _, AppliedArg::Type(ty)) => {
                    match self.types.get(*ty) {
                        Type::Space(def_id) => {
                            space_subst.insert(param.def_id, SpaceRef::Named(*def_id));
                        }
                        _ => {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                DiagnosticId::SpaceFamilyWitnessMismatch,
                                span,
                            );
                            return None;
                        }
                    }
                }
                (Some(SpaceParamKind::Point), _, AppliedArg::Type(ty)) => {
                    let mut peeled = *ty;
                    let mut seen = FxHashSet::default();
                    while seen.insert(peeled) {
                        match self.types.get(peeled) {
                            Type::Alias(_, inner) => peeled = *inner,
                            _ => break,
                        }
                    }
                    match self.types.get(peeled) {
                        Type::Point(_) => {
                            type_subst.insert(param.name, peeled);
                        }
                        Type::Param(sym) if enclosing_point_params.contains(sym) => {
                            type_subst.insert(param.name, *ty);
                        }
                        _ => {
                            self.error_id(
                                SemanticErrorKind::TypeMismatch,
                                DiagnosticId::SpaceFamilyWitnessMismatch,
                                span,
                            );
                            return None;
                        }
                    }
                }
                (None, true, AppliedArg::Size(_)) => {
                    size_args.push(*arg);
                }
                (None, false, AppliedArg::Type(ty)) => {
                    type_subst.insert(param.name, *ty);
                }
                _ => {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::SpaceFamilyWitnessMismatch,
                        span,
                    );
                    return None;
                }
            }
        }

        let mut partial_args = base.partial_args.clone();
        partial_args.extend_from_slice(args);

        let value_params = base
            .value_params
            .iter()
            .map(|vp| SpaceFamilyValueParam {
                def_id: vp.def_id,
                name: vp.name,
                ty: substitute_type_witnesses(vp.ty, &space_subst, &type_subst, self.types),
                used: vp.used,
            })
            .collect();

        let constant_domain = match &base.constant_domain {
            Some(dom)
                if !dom.type_param_names.is_empty()
                    && size_args.len() == dom.type_param_names.len() =>
            {
                match dom.specialize(&size_args, self.types) {
                    Ok(spec) => {
                        let _ = self.validate_space_domain_metrics(&spec, span);
                        Some(spec)
                    }
                    Err(err) => {
                        self.emit_space_specialize_error(None, &err, span);
                        None
                    }
                }
            }
            Some(dom) => Some(dom.clone()),
            None => None,
        };

        let dependent_domain = match &base.dependent_domain {
            Some(dep)
                if !dep.type_param_names.is_empty()
                    && size_args.len() == dep.type_param_names.len() =>
            {
                match dep.specialize_sizes(&size_args, self.types) {
                    Ok(spec) => Some(spec),
                    Err(err) => {
                        self.emit_space_specialize_error(None, &err, span);
                        None
                    }
                }
            }
            Some(dep) => Some(dep.clone()),
            None => None,
        };

        Some(SpaceFamilySpec {
            root_def_id: base.root_def_id,
            partial_args,
            params: Vec::new(),
            value_params,
            constant_domain,
            dependent_domain,
        })
    }

    /// Validate a [`SpaceRef::Apply`] occurrence in the active lexical scope and
    /// record its immutable [`SpaceApplicationWitness`] evidence.
    pub(super) fn validate_space_application_ref(
        &mut self,
        base: &SpaceRef,
        app_span: (u32, u32),
        call_span: Span,
    ) {
        let Some(spec) = self.resolve_family_spec_from_ref(base, call_span) else {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                call_span,
            );
            return;
        };

        let Some(authored) = self
            .presentation
            .authored_space_exprs_by_span
            .get(&app_span)
            .cloned()
        else {
            return;
        };
        let HirSpaceExprKind::Apply { args, .. } = authored.kind else {
            return;
        };
        let diag_span = if call_span == Span::default() {
            authored.span
        } else {
            call_span
        };

        if !spec.params.is_empty() || args.len() != spec.value_params.len() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                diag_span,
            );
            return;
        }

        let mut value_args = Vec::with_capacity(args.len());
        let mut dependent_value_args = Vec::new();
        for (idx, (arg_expr, expected)) in args.iter().zip(spec.value_params.iter()).enumerate() {
            let HirExpressionKind::Path(def_id) = arg_expr.kind else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg_expr.span,
                );
                return;
            };
            let Some(binding) = self.lookup_binding(def_id) else {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg_expr.span,
                );
                return;
            };
            if binding.mutable || !self.types.is_assignable(binding.ty, expected.ty) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg_expr.span,
                );
                return;
            }
            if expected.used {
                dependent_value_args.push(idx);
            }
            value_args.push(SpaceWitnessArg {
                def_id,
                ty: binding.ty,
            });
        }

        self.types.register_space_application(
            app_span,
            SpaceApplicationWitness {
                root_def_id: spec.root_def_id,
                generic_args: spec.partial_args,
                value_args,
                dependent_value_args,
                constant_domain: spec.constant_domain,
            },
        );
    }

    /// Return the source value's own witness-bearing type before expected-type coercion.
    pub(super) fn witness_escape_source_ty(
        &self,
        expr: &HirExpression,
        fallback: TypeId,
    ) -> TypeId {
        if let HirExpressionKind::Path(def_id) = expr.kind
            && let Some(info) = self.lookup_binding(def_id)
        {
            return info.ty;
        }
        expr.ty.unwrap_or(fallback)
    }

    /// Reject returning an applied family value whose immutable witness is a
    /// function-local binding rather than a parameter or module-level constant.
    pub(super) fn check_family_witness_escape_at_return(&mut self, value_ty: TypeId, span: Span) {
        let Some(param_depth) = self.fn_scope.witness_param_scope_depth else {
            return;
        };
        let mut app_spans = Vec::new();
        collect_apply_spans_in_type(
            self.types,
            value_ty,
            &mut FxHashSet::default(),
            &mut app_spans,
        );
        for app_span in app_spans {
            let Some(witness) = self.types.space_application(app_span) else {
                continue;
            };
            let escapes = witness.value_args.iter().any(|arg| {
                self.scopes
                    .binding_depth(&arg.def_id)
                    .is_some_and(|depth| depth > param_depth)
            });
            if escapes {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessEscape,
                    span,
                );
                return;
            }
        }
    }

    /// Reject assigning an applied family value into a binding whose scope is
    /// strictly shallower than the value's immutable witness binding.
    pub(super) fn check_family_witness_escape_at_assign(
        &mut self,
        target_def_id: DefId,
        value_ty: TypeId,
        span: Span,
    ) {
        let Some(target_depth) = self.scopes.binding_depth(&target_def_id) else {
            return;
        };
        let mut app_spans = Vec::new();
        collect_apply_spans_in_type(
            self.types,
            value_ty,
            &mut FxHashSet::default(),
            &mut app_spans,
        );
        for app_span in app_spans {
            let Some(witness) = self.types.space_application(app_span) else {
                continue;
            };
            let escapes = witness.value_args.iter().any(|arg| {
                self.scopes
                    .binding_depth(&arg.def_id)
                    .is_some_and(|depth| depth > target_depth)
            });
            if escapes {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessEscape,
                    span,
                );
                return;
            }
        }
    }

    /// True when the active compilation target admits host bound-family evaluation.
    pub(super) fn host_bound_space_supported(&self) -> bool {
        (matches!(
            self.config.target,
            radix_target::Target::MirClif | radix_target::Target::MirStepper
        ) || !self.config.check_backend)
            && !self.body.posture.is_device_function()
    }

    /// Evaluate `f` inside a direct bound-space consumer slot without leaking
    /// admission into nested subexpressions (such as family argument expressions).
    pub(super) fn with_bound_space_source<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev = self.allow_bound_space_source;
        self.allow_bound_space_source = true;
        let out = f(self);
        self.allow_bound_space_source = prev;
        out
    }

    /// Return `true` when `expr` is a direct call whose callee names a registered
    /// space family or partial family alias.
    pub(super) fn is_bound_family_call_expr(&self, expr: &HirExpression) -> bool {
        let HirExpressionKind::Call(callee, _, _, _) = &expr.kind else {
            return false;
        };
        let HirExpressionKind::Path(def_id) = callee.kind else {
            return false;
        };
        let resolved = self.resolver.bare_space_def_id(def_id).unwrap_or(def_id);
        self.types.space_family(resolved).is_some()
    }

    /// Look up an axis coordinate type for a point whose domain is a space family
    /// or direct dependent-axis declaration rather than a static `SpaceDomainSpec`.
    pub(super) fn space_ref_dependent_axis_ty(
        &self,
        space_ref: &SpaceRef,
        name: Symbol,
    ) -> Option<(DefId, TypeId)> {
        let base_def = match space_ref {
            SpaceRef::Named(def_id) => *def_id,
            SpaceRef::Apply { base, .. }
            | SpaceRef::Specialize { base, .. }
            | SpaceRef::Refine { base, .. } => return self.space_ref_dependent_axis_ty(base, name),
            _ => return None,
        };
        if let Some(dep) = self.types.space_dependent_domain(base_def) {
            return dep
                .axes
                .iter()
                .find(|axis| axis.name == name)
                .map(|axis| (dep.space_def_id, axis.ty));
        }
        let fam = self.types.space_family(base_def)?;
        if let Some(dep) = &fam.dependent_domain {
            return dep
                .axes
                .iter()
                .find(|axis| axis.name == name)
                .map(|axis| (dep.space_def_id, axis.ty));
        }
        fam.constant_domain
            .as_ref()
            .and_then(|dom| dom.axis(name).map(|axis| (dom.space_def_id, axis.ty)))
    }

    /// Return axis names/types for a `Type::Space(def_id)` regardless of whether it
    /// is concrete, dependent-axis, or a space family.
    pub(super) fn space_axis_summary(
        &self,
        def_id: DefId,
    ) -> Option<(usize, Vec<(Symbol, TypeId)>)> {
        if let Some(dom) = self.types.space_domain(def_id) {
            let axes = dom.axes.iter().map(|a| (a.name, a.ty)).collect();
            return Some((dom.axes.len(), axes));
        }
        if let Some(dep) = self.types.space_dependent_domain(def_id) {
            let axes = dep.axes.iter().map(|a| (a.name, a.ty)).collect();
            return Some((dep.axes.len(), axes));
        }
        let fam = self.types.space_family(def_id)?;
        if let Some(dep) = &fam.dependent_domain {
            let axes = dep.axes.iter().map(|a| (a.name, a.ty)).collect();
            return Some((dep.axes.len(), axes));
        }
        let dom = fam.constant_domain.as_ref()?;
        let axes = dom.axes.iter().map(|a| (a.name, a.ty)).collect();
        Some((dom.axes.len(), axes))
    }

    /// Validate a value-level space family application (`Family(arg, ...)`).
    ///
    /// Admitted only on host targets inside direct space-consumer slots (`for ... from`,
    /// `.length()`, `.capacity()`, `.rank()`, `.shape()`, `[i]`, `in`/`not in`).
    /// Escaping/first-class uses report `E2054`; non-host/device uses report `E2052`.
    pub(super) fn check_bound_family_call(
        &mut self,
        def_id: DefId,
        site: &mut super::call::CallSite<'_>,
    ) -> Option<TypeId> {
        let resolved_def = self.resolver.bare_space_def_id(def_id).unwrap_or(def_id);
        let spec = self.types.space_family(resolved_def)?.clone();
        let allowed_slot = self.allow_bound_space_source;
        self.allow_bound_space_source = false;

        // Always typecheck argument expressions with admission cleared so nested
        // family calls cannot escape inside an argument list.
        let mut ok = true;
        if !site.explicit_type_args.is_empty() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                site.span,
            );
            ok = false;
        }
        if !spec.params.is_empty() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyPartial,
                site.span,
            );
            self.typecheck_call_arg_exprs(site.args);
            return Some(self.error_type);
        }
        if site.args.len() != spec.value_params.len() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                site.span,
            );
            self.typecheck_call_arg_exprs(site.args);
            return Some(self.error_type);
        }
        for (arg, expected) in site.args.iter_mut().zip(spec.value_params.iter()) {
            let arg_ty = self.check_expr_with_expected(&mut arg.expr, Some(expected.ty));
            if arg.name.is_some() {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg.expr.span,
                );
                ok = false;
                continue;
            }
            if let HirExpressionKind::Path(arg_def) = arg.expr.kind
                && self
                    .lookup_binding(arg_def)
                    .is_some_and(|binding| binding.mutable)
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg.expr.span,
                );
                ok = false;
                continue;
            }
            if !self.types.is_assignable(arg_ty, expected.ty) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg.expr.span,
                );
                ok = false;
            }
        }
        if !allowed_slot {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessEscape,
                site.span,
            );
            return Some(self.error_type);
        }
        if !self.host_bound_space_supported() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyLiveUnsupported,
                site.span,
            );
            return Some(self.error_type);
        }
        if !ok {
            return Some(self.error_type);
        }
        Some(self.types.intern(Type::Space(resolved_def)))
    }

    /// Validate a specialized + value-applied space expression (`Worker<size 8>(team)`)
    /// used directly as a host `for ... from` loop source (reusing #3281 transport).
    pub(super) fn check_applied_space_loop_source(
        &mut self,
        base: &mut HirSpaceExpr,
        args: &mut [HirExpression],
        span: Span,
    ) -> TypeId {
        let enclosing = FxHashSet::default();
        let Some(spec) = self.resolve_family_spec_from_hir(base, span, &enclosing) else {
            for arg in args {
                self.check_expr(arg);
            }
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                span,
            );
            return self.error_type;
        };
        if !spec.params.is_empty() {
            for arg in args {
                self.check_expr(arg);
            }
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyPartial,
                span,
            );
            return self.error_type;
        }
        if args.len() != spec.value_params.len() {
            for arg in args {
                self.check_expr(arg);
            }
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyWitnessMismatch,
                span,
            );
            return self.error_type;
        }
        let mut ok = true;
        for (arg, expected) in args.iter_mut().zip(spec.value_params.iter()) {
            let arg_ty = self.check_expr_with_expected(arg, Some(expected.ty));
            if let HirExpressionKind::Path(arg_def) = arg.kind
                && self
                    .lookup_binding(arg_def)
                    .is_some_and(|binding| binding.mutable)
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg.span,
                );
                ok = false;
                continue;
            }
            if !self.types.is_assignable(arg_ty, expected.ty) {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceFamilyWitnessMismatch,
                    arg.span,
                );
                ok = false;
            }
        }
        if !self.host_bound_space_supported() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyLiveUnsupported,
                span,
            );
            return self.error_type;
        }
        if !ok {
            return self.error_type;
        }
        let mut value_args = Vec::with_capacity(args.len());
        let mut dependent_value_args = Vec::new();
        let all_paths = args
            .iter()
            .all(|arg| matches!(arg.kind, HirExpressionKind::Path(_)));
        if all_paths {
            for (idx, (arg, expected)) in args.iter().zip(spec.value_params.iter()).enumerate() {
                if let HirExpressionKind::Path(def_id) = arg.kind {
                    if expected.used {
                        dependent_value_args.push(idx);
                    }
                    value_args.push(SpaceWitnessArg {
                        def_id,
                        ty: arg.ty.unwrap_or(expected.ty),
                    });
                }
            }
            self.types.register_space_application(
                (span.start, span.end),
                SpaceApplicationWitness {
                    root_def_id: spec.root_def_id,
                    generic_args: spec.partial_args,
                    value_args,
                    dependent_value_args,
                    constant_domain: spec.constant_domain,
                },
            );
        }
        self.types.intern(Type::Space(spec.root_def_id))
    }

    /// Return `true` when `def_id` is a dependent-axis space, family, or dependent
    /// binder that is not supported for live operations on non-host/device targets.
    pub(super) fn check_dependent_space_host_admission(
        &mut self,
        def_id: DefId,
        span: Span,
    ) -> bool {
        if let Some(spec) = self.types.space_binder(def_id) {
            let allowed = self.host_bound_space_supported()
                && match spec.op {
                    radix_syntax::SpaceBinderOp::Sum => spec.sum_point_member_space().is_some(),
                    radix_syntax::SpaceBinderOp::Product => true,
                };
            if !allowed {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    DiagnosticId::SpaceBinderLiveUnsupported,
                    span,
                );
                return false;
            }
            return true;
        }
        if self.types.space_dependent_domain(def_id).is_none()
            && self.types.space_family(def_id).is_none()
        {
            return true;
        }
        if !self.host_bound_space_supported() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::SpaceFamilyLiveUnsupported,
                span,
            );
            return false;
        }
        true
    }
}
