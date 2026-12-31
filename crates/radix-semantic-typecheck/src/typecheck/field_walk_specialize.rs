//! Per-concrete-type instantiation of generic functions that walk a type parameter's fields.
//!
//! Ordinary generics are checked once and rigidly. A generic function whose body
//! walks the fields (`itera ex <source> apud [name]`) of a parameter or local
//! declared directly as one of its own type parameters cannot know those fields
//! until call sites supply concrete types. A syntactic pre-scan flags such
//! functions as `field_walk_template`, `check_function` checks their signatures
//! only, and after checking module items and `entry`, a capped worklist
//! materializes, checks, and retargets one non-generic clone per distinct
//! concrete witness vector.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_function, walk_pattern_mut,
};
use radix_syntax::GenericParamKind;
use std::collections::VecDeque;

/// Bound worklist growth from distinct template/witness keys, matching MIR monomorphization.
#[doc(hidden)]
pub const MAX_FIELD_WALK_MONOMORPHIZATIONS: usize = 1024;

/// Bound recursive specialization nesting depth so infinite polymorphic recursion
/// (e.g. wrapping `T` into `ratio<inner: T>` on each step) stops before building
/// deeply nested types that could overflow recursive type walks.
#[doc(hidden)]
pub const MAX_FIELD_WALK_SPECIALIZATION_DEPTH: usize = 64;

/// Flag generic top-level functions whose body walks the fields of one of their own type parameters.
pub(super) fn mark_field_walk_templates(hir: &mut HirModule, types: &TypeTable) {
    for item in &mut hir.items {
        if let HirItemKind::Function(func) = &mut item.kind
            && is_field_walk_template(func, types)
        {
            func.field_walk_template = true;
        }
    }
}

fn is_field_walk_template(func: &HirFunction, types: &TypeTable) -> bool {
    if func.type_params.is_empty() || func.body.is_none() {
        return false;
    }
    let typus_params: FxHashSet<Symbol> = func
        .type_params
        .iter()
        .filter(|param| matches!(param.kind, GenericParamKind::Type))
        .map(|param| param.name)
        .collect();
    if typus_params.is_empty() {
        return false;
    }
    let mut walkable_defs: FxHashSet<DefId> = func
        .params
        .iter()
        .filter(|param| is_exact_type_param(param.ty, &typus_params, types))
        .map(|param| param.def_id)
        .collect();

    struct LocalParamCollector<'a> {
        types: &'a TypeTable,
        typus_params: &'a FxHashSet<Symbol>,
        walkable_defs: &'a mut FxHashSet<DefId>,
    }

    impl HirVisitor for LocalParamCollector<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if local
                .ty
                .is_some_and(|ty| is_exact_type_param(ty, self.typus_params, self.types))
            {
                self.walkable_defs.insert(local.def_id);
            }
            radix_hir::visit::walk_local(self, local);
        }
    }

    walk_function(
        &mut LocalParamCollector {
            types,
            typus_params: &typus_params,
            walkable_defs: &mut walkable_defs,
        },
        func,
    );

    if walkable_defs.is_empty() {
        return false;
    }

    struct WalkSourceFinder<'a> {
        walkable_defs: &'a FxHashSet<DefId>,
        found: bool,
    }

    impl HirVisitor for WalkSourceFinder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::For {
                mode: radix_hir::HirForMode::From,
                coordinates,
                iter,
                ..
            } = &expr.kind
                && !coordinates.is_empty()
                && matches!(iter.kind, HirExpressionKind::Path(def_id) if self.walkable_defs.contains(&def_id))
            {
                self.found = true;
                return;
            }
            if let HirExpressionKind::MapFields { source, .. } = &expr.kind
                && matches!(source.kind, HirExpressionKind::Path(def_id) if self.walkable_defs.contains(&def_id))
            {
                self.found = true;
                return;
            }
            walk_expr(self, expr);
        }
    }

    let mut finder = WalkSourceFinder {
        walkable_defs: &walkable_defs,
        found: false,
    };
    walk_function(&mut finder, func);
    finder.found
}

fn is_exact_type_param(ty: TypeId, typus_params: &FxHashSet<Symbol>, types: &TypeTable) -> bool {
    let (_, peeled) = types.peel_access_marker(ty);
    matches!(types.get(peeled), Type::Param(sym) if typus_params.contains(sym))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum TemplateKey {
    Local(DefId),
    Imported { namespace: Symbol, member: Symbol },
}

#[derive(Clone, Copy)]
enum RetargetKind {
    Local(DefId),
    Selective,
    NamespaceMethod,
}

impl TypeChecker<'_> {
    /// Materialize and check concrete instances for every call to a `field_walk_template`
    /// (both in-module and cross-package).
    pub(super) fn specialize_field_walk_templates(&mut self, hir: &mut HirModule) {
        let mut templates: FxHashMap<DefId, HirItem> = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Function(func) = &item.kind
                && func.field_walk_template
            {
                templates.insert(item.def_id, item.clone());
            }
        }
        if templates.is_empty() && self.tensor_policy.imported_field_walk_calls.is_empty() {
            return;
        }

        let mut work: VecDeque<(Option<DefId>, usize, crate::ResolvedGenericCall)> = self
            .types
            .resolved_generic_calls
            .iter()
            .cloned()
            .map(|call| (None, 0, call))
            .collect();
        let mut instances: FxHashMap<(TemplateKey, Vec<crate::GenericWitness>), DefId> =
            FxHashMap::default();
        let mut used_names: FxHashSet<String> = hir
            .items
            .iter()
            .filter_map(|item| match (&item.kind, self.interner) {
                (HirItemKind::Function(func), Some(interner)) => {
                    Some(interner.resolve(func.name).to_owned())
                }
                _ => None,
            })
            .collect();
        let mut retargets: Vec<(Option<DefId>, Span, RetargetKind, DefId)> = Vec::new();
        let mut new_items: Vec<HirItem> = Vec::new();

        while let Some((caller_owner, depth, call)) = work.pop_front() {
            let (template_key, template_item, template_sig, template_axis, retarget_kind) =
                if let Some(template_def_id) = call.callee {
                    let Some(template_item) = templates.get(&template_def_id).cloned() else {
                        continue;
                    };
                    (
                        TemplateKey::Local(template_def_id),
                        template_item,
                        self.callables.functions.get(&template_def_id).cloned(),
                        self.callables.axis_params.get(&template_def_id).cloned(),
                        RetargetKind::Local(template_def_id),
                    )
                } else {
                    let Some(imported_call) = self
                        .tensor_policy
                        .imported_field_walk_calls
                        .iter()
                        .find(|entry| entry.call_span == call.call_span)
                        .copied()
                    else {
                        continue;
                    };
                    let imported_template = if imported_call.is_selective {
                        self.resolver.namespace_file_field_walk_template(
                            imported_call.namespace,
                            imported_call.member,
                        )
                    } else {
                        self.resolver.namespace_file_field_walk_template_canonical(
                            imported_call.namespace,
                            imported_call.member,
                        )
                    };
                    let Some(imported_template) = imported_template else {
                        continue;
                    };
                    let sig = if imported_call.is_selective {
                        self.resolver
                            .namespace_file_function(imported_call.namespace, imported_call.member)
                            .cloned()
                    } else {
                        self.resolver
                            .namespace_file_function_canonical(
                                imported_call.namespace,
                                imported_call.member,
                            )
                            .cloned()
                    };
                    let axis = self
                        .resolver
                        .namespace_file_axis_params_canonical(
                            imported_call.namespace,
                            imported_call.member,
                        )
                        .map(<[_]>::to_vec);
                    let item = HirItem {
                        id: HirId(0),
                        def_id: DefId(0),
                        annotations: imported_template.annotations.clone(),
                        kind: HirItemKind::Function(Box::new(imported_template.function.clone())),
                        span: call.call_span,
                    };
                    let retarget_kind = if imported_call.is_selective {
                        RetargetKind::Selective
                    } else {
                        RetargetKind::NamespaceMethod
                    };
                    (
                        TemplateKey::Imported {
                            namespace: imported_call.namespace,
                            member: imported_call.member,
                        },
                        item,
                        sig,
                        axis,
                        retarget_kind,
                    )
                };

            let HirItemKind::Function(template_func) = &template_item.kind else {
                continue;
            };

            let Some(witnesses) = self.resolve_concrete_witnesses(&call, template_func) else {
                continue;
            };

            let key = (template_key, witnesses);
            if let Some(&instance_def_id) = instances.get(&key) {
                retargets.push((caller_owner, call.call_span, retarget_kind, instance_def_id));
                continue;
            }

            if depth >= MAX_FIELD_WALK_SPECIALIZATION_DEPTH
                || instances.len() >= MAX_FIELD_WALK_MONOMORPHIZATIONS
            {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                    call.call_span,
                );
                continue;
            }

            let mangled_name =
                self.mangle_field_walk_instance_name(template_func.name, &key.1, &mut used_names);
            let instance_def_id = DefId(self.ids.next_synthetic_def);
            self.ids.next_synthetic_def += 1;
            let instance_hir_id = HirId(self.ids.next_hir_id);
            self.ids.next_hir_id += 1;

            self.types
                .field_walk_instance_names
                .insert(instance_def_id, mangled_name);
            if let TemplateKey::Local(template_def_id) = template_key {
                self.types
                    .field_walk_instance_templates
                    .insert(instance_def_id, template_def_id);
            }
            instances.insert(key, instance_def_id);
            retargets.push((caller_owner, call.call_span, retarget_kind, instance_def_id));

            let mut instance_item = template_item.clone();
            instance_item.id = instance_hir_id;
            instance_item.def_id = instance_def_id;

            let mut param_vars: FxHashMap<Symbol, TypeId> = FxHashMap::default();
            let mut shape_vars: FxHashMap<Symbol, crate::IndexId> = FxHashMap::default();
            for binding in &call.bindings {
                match binding.witness {
                    crate::GenericWitness::Type(ty) => {
                        param_vars.insert(binding.name, self.resolve_inferred_type(ty));
                    }
                    crate::GenericWitness::Size(idx) => {
                        shape_vars.insert(binding.name, self.resolve_index(idx));
                    }
                    crate::GenericWitness::Policy(_) => {}
                }
            }

            if let HirItemKind::Function(func) = &mut instance_item.kind {
                let remap = super::for_fields::freshen_function_defs(
                    &mut self.ids.next_synthetic_def,
                    &mut self.ids.next_hir_id,
                    func,
                );
                super::for_fields::remap_comma_heads(&mut self.comma_head_coords, remap);
                self.substitute_hir_function_types(func, &mut param_vars, &mut shape_vars);
                func.type_params.clear();
                func.field_walk_template = false;
                func.field_walk_instance = true;

                if let Some(template_sig) = template_sig {
                    let mut sig = self.substitute_func_sig(
                        &template_sig,
                        &mut param_vars,
                        Some(&mut shape_vars),
                    );
                    sig.type_params.clear();
                    self.callables.functions.insert(instance_def_id, sig);
                }
                if let Some(axis) = template_axis {
                    self.callables.axis_params.insert(instance_def_id, axis);
                }

                let before = self.types.resolved_generic_calls.len();
                self.check_function(instance_def_id, &instance_item.annotations, func, &[]);
                let after = self.types.resolved_generic_calls.len();
                for nested in &self.types.resolved_generic_calls[before..after] {
                    work.push_back((Some(instance_def_id), depth + 1, nested.clone()));
                }
            }

            new_items.push(instance_item);
        }

        hir.items.extend(new_items);

        // Checked field steps share spans; a selective callee remains a Path after
        // retargeting, so exclude instances on subsequent passes.
        let specialized_defs: FxHashSet<DefId> = instances.values().copied().collect();
        for (caller_owner, call_span, retarget_kind, new_callee) in retargets {
            let next_hir_id = &mut self.ids.next_hir_id;
            match caller_owner {
                None => {
                    for item in &mut hir.items {
                        if let HirItemKind::Function(func) = &mut item.kind
                            && (func.field_walk_template || func.field_walk_instance)
                        {
                            continue;
                        }
                        retarget_calls_in_item(
                            item,
                            call_span,
                            retarget_kind,
                            new_callee,
                            next_hir_id,
                            &specialized_defs,
                            false,
                        );
                    }
                    if let Some(entry) = &mut hir.entry {
                        retarget_calls_in_block(
                            entry,
                            call_span,
                            retarget_kind,
                            new_callee,
                            next_hir_id,
                            &specialized_defs,
                        );
                    }
                }
                Some(owner_def_id) => {
                    if let Some(item) = hir
                        .items
                        .iter_mut()
                        .find(|item| item.def_id == owner_def_id)
                    {
                        retarget_calls_in_item(
                            item,
                            call_span,
                            retarget_kind,
                            new_callee,
                            next_hir_id,
                            &specialized_defs,
                            true,
                        );
                    }
                }
            }
        }
    }

    fn mangle_field_walk_instance_name(
        &self,
        template_name: Symbol,
        witnesses: &[crate::GenericWitness],
        used_names: &mut FxHashSet<String>,
    ) -> String {
        let base_name = self.interner.map_or_else(
            || format!("__fw_{}", template_name.0),
            |interner| interner.resolve(template_name).to_owned(),
        );
        let mut suffix_parts = Vec::with_capacity(witnesses.len());
        for witness in witnesses {
            let raw = match witness {
                crate::GenericWitness::Type(ty) => match self.interner {
                    Some(interner) => crate::format_type::format_faber_type(
                        *ty,
                        self.types,
                        interner,
                        &|def_id| format!("def_{}", def_id.0),
                    ),
                    None => format!("ty_{}", ty.0),
                },
                crate::GenericWitness::Size(idx) => format!("sz_{}", idx.0),
                crate::GenericWitness::Policy(
                    radix_types::GenericPolicyArg::Policy(sym)
                    | radix_types::GenericPolicyArg::Param(sym),
                ) => self.interner.map_or_else(
                    || format!("via_{}", sym.0),
                    |interner| format!("via_{}", interner.resolve(*sym)),
                ),
                // An unsolved hole never reaches a field-walk instance; defensive suffix.
                crate::GenericWitness::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
                    "via_hole".to_owned()
                }
            };
            suffix_parts.push(sanitize_ident_segment(&raw));
        }
        let suffix = if suffix_parts.is_empty() {
            "concrete".to_owned()
        } else {
            suffix_parts.join("__")
        };
        let base_candidate = format!("{base_name}__{suffix}");
        let mut candidate = base_candidate.clone();
        let mut disambiguator = 2_usize;
        while !used_names.insert(candidate.clone()) {
            candidate = format!("{base_candidate}_{disambiguator}");
            disambiguator += 1;
        }
        candidate
    }

    fn resolve_concrete_witnesses(
        &mut self,
        call: &crate::ResolvedGenericCall,
        template_func: &HirFunction,
    ) -> Option<Vec<crate::GenericWitness>> {
        if call.bindings.len() != template_func.type_params.len() {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                call.call_span,
            );
            return None;
        }
        let mut witnesses = Vec::with_capacity(call.bindings.len());
        for binding in &call.bindings {
            match binding.witness {
                crate::GenericWitness::Type(ty) => {
                    let resolved = self.resolve_inferred_type(ty);
                    if self.type_has_error(resolved) {
                        return None;
                    }
                    if self.type_has_param_or_infer(resolved) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                            call.call_span,
                        );
                        return None;
                    }
                    witnesses.push(crate::GenericWitness::Type(resolved));
                }
                crate::GenericWitness::Size(idx) => {
                    let resolved = self.resolve_index(idx);
                    if matches!(
                        self.types.get_index(resolved),
                        crate::IndexExpr::Param(_) | crate::IndexExpr::Infer(_)
                    ) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                            call.call_span,
                        );
                        return None;
                    }
                    witnesses.push(crate::GenericWitness::Size(resolved));
                }
                crate::GenericWitness::Policy(policy) => {
                    if matches!(
                        policy,
                        radix_types::GenericPolicyArg::Param(_)
                            | radix_types::GenericPolicyArg::Infer(_)
                    ) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            radix_diagnostics::DiagnosticId::ForLoopCampiTemplateCallUnresolved,
                            call.call_span,
                        );
                        return None;
                    }
                    witnesses.push(crate::GenericWitness::Policy(policy));
                }
            }
        }
        Some(witnesses)
    }

    fn type_has_error(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if resolved == self.error_type || matches!(self.types.get(resolved), Type::Error) {
            return true;
        }
        false
    }

    pub(super) fn type_has_param_or_infer(&self, ty: TypeId) -> bool {
        let mut seen = FxHashSet::default();
        self.type_has_param_or_infer_inner(ty, &mut seen)
    }

    fn type_has_param_or_infer_inner(&self, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        if !seen.insert(resolved) {
            return false;
        }
        match self.types.get(resolved).clone() {
            Type::Param(_) | Type::Infer(_) => true,
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::Range(inner, _) => self.type_has_param_or_infer_inner(inner, seen),
            Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::BoundedArray { element, .. }
            | Type::Tensor(element, _)
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Sparse(element, _) => self.type_has_param_or_infer_inner(element, seen),
            Type::Map(k, v)
            | Type::Ledger(k, v)
            | Type::PromiseFailable(k, v)
            | Type::AsyncCursor(k, v) => {
                self.type_has_param_or_infer_inner(k, seen)
                    || self.type_has_param_or_infer_inner(v, seen)
            }
            Type::Tuple(elems) | Type::Union(elems) | Type::Intersection(elems) => elems
                .into_iter()
                .any(|e| self.type_has_param_or_infer_inner(e, seen)),
            Type::Record(fields) => fields
                .into_values()
                .any(|t| self.type_has_param_or_infer_inner(t, seen)),
            Type::Applied(base, args) => {
                self.type_has_param_or_infer_inner(base, seen)
                    || args.into_iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(t) => {
                            self.type_has_param_or_infer_inner(t, seen)
                        }
                        radix_types::AppliedArg::Size(_) => false,
                        radix_types::AppliedArg::Policy(policy) => {
                            matches!(
                                policy,
                                radix_types::GenericPolicyArg::Param(_)
                                    | radix_types::GenericPolicyArg::Infer(_)
                            )
                        }
                    })
            }
            Type::Func(sig) => {
                sig.params
                    .into_iter()
                    .any(|p| self.type_has_param_or_infer_inner(p.ty, seen))
                    || self.type_has_param_or_infer_inner(sig.ret, seen)
                    || sig
                        .err
                        .is_some_and(|e| self.type_has_param_or_infer_inner(e, seen))
            }
            _ => false,
        }
    }

    fn substitute_hir_function_types(
        &mut self,
        func: &mut HirFunction,
        param_vars: &mut FxHashMap<Symbol, TypeId>,
        shape_vars: &mut FxHashMap<Symbol, crate::IndexId>,
    ) {
        struct TypeSubstitutor<'a, 'tcx> {
            tc: &'a mut TypeChecker<'tcx>,
            param_vars: &'a mut FxHashMap<Symbol, TypeId>,
            shape_vars: &'a mut FxHashMap<Symbol, crate::IndexId>,
        }

        impl TypeSubstitutor<'_, '_> {
            fn subst(&mut self, ty: TypeId) -> TypeId {
                self.tc
                    .substitute_type_params(ty, self.param_vars, Some(self.shape_vars))
            }
        }

        impl HirVisitorMut for TypeSubstitutor<'_, '_> {
            fn visit_param_mut(&mut self, param: &mut HirParam) {
                param.ty = self.subst(param.ty);
                if let Some(default) = &mut param.default {
                    self.visit_expr_mut(default);
                }
            }

            fn visit_local_mut(&mut self, local: &mut HirLocal) {
                local.ty = local.ty.map(|ty| self.subst(ty));
                radix_hir::visit::walk_local_mut(self, local);
            }

            fn visit_cape_mut(&mut self, cape: &mut HirCatch) {
                cape.binding_ty = cape.binding_ty.map(|ty| self.subst(ty));
                radix_hir::visit::walk_cape_mut(self, cape);
            }

            fn visit_pattern_mut(&mut self, pattern: &mut HirPattern) {
                match pattern {
                    HirPattern::TypeTest { ty, .. } => *ty = self.subst(*ty),
                    HirPattern::Family { resolved, .. } => {
                        *resolved = resolved.map(|ty| self.subst(ty));
                    }
                    _ => {}
                }
                walk_pattern_mut(self, pattern);
            }

            fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                expr.ty = expr.ty.map(|ty| self.subst(ty));
                match &mut expr.kind {
                    HirExpressionKind::Call(_, type_args, _, _)
                    | HirExpressionKind::MethodCall(_, _, type_args, _, _) => {
                        for ty in type_args {
                            *ty = self.subst(*ty);
                        }
                    }
                    HirExpressionKind::Tuple(_, Some(type_args)) => {
                        for ty in type_args {
                            *ty = self.subst(*ty);
                        }
                    }
                    HirExpressionKind::For { binding_ty, .. } => {
                        *binding_ty = binding_ty.map(|ty| self.subst(ty));
                    }
                    HirExpressionKind::MapFields { conversion, .. } => {
                        *conversion = conversion.map(|ty| self.subst(ty));
                    }
                    HirExpressionKind::Closure(params, ret_ty, err_ty, _) => {
                        for param in params {
                            self.visit_param_mut(param);
                        }
                        *ret_ty = ret_ty.map(|ty| self.subst(ty));
                        *err_ty = err_ty.map(|ty| self.subst(ty));
                    }
                    HirExpressionKind::Ascribe { target, .. } => {
                        *target = self.subst(*target);
                    }
                    HirExpressionKind::Conversion {
                        target: radix_hir::HirConversionTarget::Type(target),
                        ..
                    } => {
                        *target = self.subst(*target);
                    }
                    HirExpressionKind::Widen { from, to, .. } => {
                        *from = self.subst(*from);
                        *to = self.subst(*to);
                    }
                    HirExpressionKind::TypeCheck { ty, .. } => {
                        *ty = self.subst(*ty);
                    }
                    _ => {}
                }
                walk_expr_mut(self, expr);
            }
        }

        func.ret_ty = func
            .ret_ty
            .map(|ty| self.substitute_type_params(ty, param_vars, Some(shape_vars)));
        func.err_ty = func
            .err_ty
            .map(|ty| self.substitute_type_params(ty, param_vars, Some(shape_vars)));
        let mut visitor = TypeSubstitutor {
            tc: self,
            param_vars,
            shape_vars,
        };
        visitor.visit_function_mut(func);
    }
}

struct Retarget<'a> {
    call_span: Span,
    retarget_kind: RetargetKind,
    new_callee: DefId,
    next_hir_id: &'a mut u32,
    specialized_defs: &'a FxHashSet<DefId>,
    first_only: bool,
    found: bool,
}

impl HirVisitorMut for Retarget<'_> {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if self.first_only && self.found {
            return;
        }
        // Authored field bodies are re-emission data; only the checked steps
        // contain calls recorded by typechecking. Each step has the same source
        // span, but may have a different concrete witness.
        if self.first_only {
            match &mut expr.kind {
                HirExpressionKind::MapFields {
                    source,
                    additional,
                    space_map,
                    authored_body,
                    steps,
                    ..
                } => {
                    self.visit_expr_mut(source);
                    for (source, _, _) in additional {
                        self.visit_expr_mut(source);
                    }
                    if *space_map {
                        self.visit_block_mut(authored_body);
                    }
                    for step in steps {
                        self.visit_block_mut(&mut step.body);
                    }
                    return;
                }
                HirExpressionKind::ForFields {
                    source,
                    guard,
                    filter,
                    steps,
                    ..
                } => {
                    self.visit_expr_mut(source);
                    if let Some(guard) = guard {
                        self.visit_expr_mut(&mut guard.cond);
                    }
                    if let Some(filter) = filter {
                        self.visit_expr_mut(filter);
                    }
                    for step in steps {
                        self.visit_block_mut(&mut step.body);
                    }
                    return;
                }
                _ => {}
            }
        }
        match (&mut expr.kind, self.retarget_kind) {
            (HirExpressionKind::Call(callee, type_args, _, _), RetargetKind::Local(old_callee))
                if matches!(callee.kind, HirExpressionKind::Path(def_id) if def_id == old_callee)
                    && (expr.span == self.call_span || callee.span == self.call_span) =>
            {
                if let HirExpressionKind::Path(def_id) = &mut callee.kind {
                    *def_id = self.new_callee;
                }
                type_args.clear();
                self.found = true;
            }
            (HirExpressionKind::Call(callee, type_args, _, _), RetargetKind::Selective)
                if matches!(callee.kind, HirExpressionKind::Path(def_id) if !self.specialized_defs.contains(&def_id))
                    && (expr.span == self.call_span || callee.span == self.call_span) =>
            {
                if let HirExpressionKind::Path(def_id) = &mut callee.kind {
                    *def_id = self.new_callee;
                }
                type_args.clear();
                self.found = true;
            }
            (
                HirExpressionKind::MethodCall(receiver, _, _, args, err_arm),
                RetargetKind::NamespaceMethod,
            ) if receiver.span == self.call_span => {
                let callee_id = HirId(*self.next_hir_id);
                *self.next_hir_id += 1;
                let callee = Box::new(HirExpression {
                    id: callee_id,
                    kind: HirExpressionKind::Path(self.new_callee),
                    ty: None,
                    span: receiver.span,
                });
                let moved_args = std::mem::take(args);
                let moved_err_arm = *err_arm;
                expr.kind = HirExpressionKind::Call(callee, Vec::new(), moved_args, moved_err_arm);
                self.found = true;
            }
            _ => {}
        }
        walk_expr_mut(self, expr);
    }
}

fn retarget_calls_in_item(
    item: &mut HirItem,
    call_span: Span,
    retarget_kind: RetargetKind,
    new_callee: DefId,
    next_hir_id: &mut u32,
    specialized_defs: &FxHashSet<DefId>,
    first_only: bool,
) {
    Retarget {
        call_span,
        retarget_kind,
        new_callee,
        next_hir_id,
        specialized_defs,
        first_only,
        found: false,
    }
    .visit_item_mut(item);
}

fn retarget_calls_in_block(
    block: &mut HirBlock,
    call_span: Span,
    retarget_kind: RetargetKind,
    new_callee: DefId,
    next_hir_id: &mut u32,
    specialized_defs: &FxHashSet<DefId>,
) {
    Retarget {
        call_span,
        retarget_kind,
        new_callee,
        next_hir_id,
        specialized_defs,
        first_only: false,
        found: false,
    }
    .visit_block_mut(block);
}

fn sanitize_ident_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_underscore = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_underscore = false;
        } else if !last_underscore {
            out.push('_');
            last_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "concrete".to_owned()
    } else {
        out
    }
}
