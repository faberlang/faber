use super::*;

#[cfg(test)]
#[path = "mutable_borrowed_locals_test.rs"]
mod tests;

pub(super) type MutableBorrowedLocalFacts = (
    FxHashSet<DefId>,
    FxHashMap<DefId, DefId>,
    FxHashSet<DefId>,
    FxHashSet<DefId>,
    FxHashSet<DefId>,
    FxHashSet<DefId>,
    FxHashSet<DefId>,
    FxHashMap<DefId, ReboundAliasRefusal>,
);

/// The first field projected from `expr`'s root binding, if any.
/// `self.func.bindings[i]` yields `Some(func)`; bare `self` yields `None`.
pub(crate) fn root_place_field(expr: &HirExpression) -> Option<Symbol> {
    match &expr.kind {
        HirExpressionKind::Field(base, field) => match base.kind {
            HirExpressionKind::Path(_) => Some(*field),
            _ => root_place_field(base),
        },
        HirExpressionKind::Index(base, _) | HirExpressionKind::Deref(base) => {
            root_place_field(base)
        }
        _ => None,
    }
}

/// Peel access markers, references, and aliases to reach a concrete struct def.
fn struct_def_id_of(ty: radix_types::TypeId, types: &TypeTable) -> Option<DefId> {
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match crate::type_shape::type_from_id(current, types) {
            radix_types::Type::Ref(_, inner) | radix_types::Type::Alias(_, inner) => {
                current = inner;
            }
            radix_types::Type::Struct(def_id) => return Some(def_id),
            _ => return None,
        }
    }
}

/// Collect every `(struct_def_id, field_symbol)` step along a place expression.
fn collect_place_owner_fields(
    expr: &HirExpression,
    types: &TypeTable,
    out: &mut Vec<(DefId, Symbol)>,
) {
    match &expr.kind {
        HirExpressionKind::Field(base, field) => {
            if let Some(struct_def) = base.ty.and_then(|ty| struct_def_id_of(ty, types)) {
                out.push((struct_def, *field));
            }
            collect_place_owner_fields(base, types, out);
        }
        HirExpressionKind::Index(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::NonNull(base, _) => {
            collect_place_owner_fields(base, types, out);
        }
        _ => {}
    }
}

/// Record which field of `def_id` was mutably borrowed in `statement_index`.
/// `None` means the whole root binding was mutably borrowed and overrides any
/// field-specific entries recorded for the same statement.
fn record_stmt_borrow_field(
    by_stmt: &mut FxHashMap<usize, FxHashMap<DefId, Option<FxHashSet<Symbol>>>>,
    statement_index: usize,
    def_id: DefId,
    field: Option<Symbol>,
) {
    let entry = by_stmt
        .entry(statement_index)
        .or_default()
        .entry(def_id)
        .or_insert_with(|| field.map(|_| FxHashSet::default()));
    match (entry, field) {
        (Some(fields), Some(field)) => {
            fields.insert(field);
        }
        (slot, None) => {
            *slot = None;
        }
        (None, Some(_)) => {}
    }
}

/// Why a rebound alias class cannot share one `Rc<RefCell<…>>` carrier.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ReboundAliasRefusal {
    /// The class root is a parameter that is not declared owned.
    ParamSource,
    /// A class member is referenced inside a closure.
    Capture { member: Symbol },
    /// One statement mutably borrows one member and also names another.
    SharedBorrow { other: Symbol },
}

struct AliasPathOccurrence {
    statement_index: usize,
    order: usize,
    loop_ids: Vec<usize>,
    storeback_target: bool,
}

pub(super) fn collect_mutable_borrowed_locals(
    codegen: &RustCodegen<'_>,
    hir: &HirModule,
    interner: &Interner,
) -> MutableBorrowedLocalFacts {
    struct MutableBorrowCollector<'a, 'c> {
        codegen: &'a RustCodegen<'c>,
        interner: &'a Interner,
        locals: FxHashSet<DefId>,
        path_refs: FxHashMap<DefId, u32>,
        bind_sources: FxHashMap<DefId, DefId>,
        projected_binds: FxHashSet<DefId>,
        /// First field projected from each projected bind's root binding.
        projected_root_fields: FxHashMap<DefId, Symbol>,
        /// Every `(owner_struct, field)` step along each projected bind's init.
        projected_owner_fields: FxHashMap<DefId, Vec<(DefId, Symbol)>>,
        /// Currently visited top-level function or struct method.
        current_callable: Option<DefId>,
        /// Direct `(owner_struct, field)` mutations performed inside each callable.
        callable_mutated_fields: FxHashMap<DefId, FxHashSet<(DefId, Symbol)>>,
        /// Structs passed by `mut` to an opaque/external callee inside each callable.
        callable_escaped_structs: FxHashMap<DefId, FxHashSet<DefId>>,
        /// Local functions/methods called directly inside each callable.
        callable_callees: FxHashMap<DefId, FxHashSet<DefId>>,
        /// Direct `(owner_struct, field)` mutations performed in each statement.
        statement_mutated_fields: FxHashMap<usize, FxHashSet<(DefId, Symbol)>>,
        /// Structs passed by `mut` to an opaque/external callee in each statement.
        statement_escaped_structs: FxHashMap<usize, FxHashSet<DefId>>,
        /// Local functions/methods called directly in each statement.
        statement_callees: FxHashMap<usize, FxHashSet<DefId>>,
        /// Statement -> root -> mutably borrowed root fields (`None` = whole root).
        mutable_borrow_fields_by_statement:
            FxHashMap<usize, FxHashMap<DefId, Option<FxHashSet<Symbol>>>>,
        /// `varia` binds and every method-call receiver root: a `varia` alias
        /// whose receiver may mutate (genus methods) needs its source `mut`.
        varia_binds: FxHashSet<DefId>,
        receivers: FxHashSet<DefId>,
        /// Genus alias binds. A Rust `&mut` carrier cannot re-point at a fresh
        /// genus value and the write-through (U11) would overwrite the aliased
        /// owner, so a rebound genus bind stays out of `aliases` unless its
        /// whole class is a rebound alias cell (see `rebound_alias_cells`).
        genus_binds: FxHashSet<DefId>,
        /// Explicit `mut T` place aliases require their root storage to be
        /// mutable when written or mutably borrowed. Eligible matching aliases
        /// use the root-binding representation; others retain a carrier.
        mutable_alias_binds: FxHashSet<DefId>,
        contract_alias_binds: FxHashSet<DefId>,
        local_types: FxHashMap<DefId, radix_types::TypeId>,
        borrowed_params: FxHashSet<DefId>,
        rebound: FxHashSet<DefId>,
        /// Class members referenced inside a closure body. A closure capture
        /// cannot be an `Rc<RefCell<…>>` carrier yet, so a rebound class with
        /// such a member is refused by name.
        closure_uses: FxHashSet<DefId>,
        closure_depth: usize,
        /// Every parameter binding (their Rust storage shapes vary, so an
        /// optional alias is admitted only from a local or place).
        param_defs: FxHashSet<DefId>,
        /// Non-closure parameters declared owned with no special binder shape;
        /// eligible as rebound-alias cell roots when all other gates pass.
        owned_param_defs: FxHashSet<DefId>,
        /// Source names of bindings and parameters, for refusal arguments.
        names: FxHashMap<DefId, Symbol>,
        /// Optional-container binds that are not same-shape option aliases:
        /// local → source place root. Unrepresentable when the source is used
        /// again (al2, advisor ruling 2026-09-30 Q2).
        optional_lift_binds: FxHashMap<DefId, DefId>,
        statement_index: usize,
        path_occurrences: FxHashMap<DefId, Vec<AliasPathOccurrence>>,
        mutable_borrows_by_statement: FxHashMap<usize, FxHashSet<DefId>>,
        path_order: usize,
        loop_stack: Vec<usize>,
        next_loop_id: usize,
        storeback_target_roots: Vec<Option<DefId>>,
        binding_statements: FxHashMap<DefId, usize>,
        /// Loop stack at each binding statement. A loop enclosing the bind
        /// re-executes it every iteration, so a borrow taken by that bind
        /// never spans iterations; only loops entered after the bind can
        /// stretch an alias borrow across a source access.
        binding_loop_stacks: FxHashMap<DefId, Vec<usize>>,
        evacuated_fields: FxHashSet<DefId>,
    }

    impl radix_hir::visit::HirVisitor for MutableBorrowCollector<'_, '_> {
        fn visit_block(&mut self, block: &radix_hir::HirBlock) {
            if let Some(types) = self.codegen.types {
                for pair in block.statements.windows(2) {
                    if let Some((local, _)) =
                        crate::stmt::evacuated_list_field(&pair[0], &pair[1], types)
                    {
                        self.evacuated_fields.insert(local.def_id);
                    }
                }
            }
            radix_hir::visit::walk_block(self, block);
        }

        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            let prev = self.current_callable;
            if matches!(item.kind, radix_hir::HirItemKind::Function(_)) {
                self.current_callable = Some(item.def_id);
            }
            radix_hir::visit::walk_item(self, item);
            self.current_callable = prev;
        }

        fn visit_method(&mut self, method: &radix_hir::HirMethod) {
            let prev = self.current_callable;
            self.current_callable = Some(method.def_id);
            radix_hir::visit::walk_method(self, method);
            self.current_callable = prev;
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.closure_depth > 0
                && let HirExpressionKind::Path(def_id) = &expr.kind
            {
                self.closure_uses.insert(*def_id);
            }
            if let HirExpressionKind::For {
                mode: radix_hir::HirForMode::From,
                binding_ty: Some(binding_ty),
                iter,
                mutable: true,
                ..
            } = &expr.kind
                && let Some(types) = self.codegen.types
                && matches!(
                    crate::type_shape::type_from_id(types.peel_access_marker(*binding_ty).1, types,),
                    radix_types::Type::Struct(_)
                )
                && iter.ty.is_some_and(|ty| {
                    let (_, payload) = types.peel_access_marker(ty);
                    matches!(
                        crate::type_shape::type_from_id(payload, types),
                        radix_types::Type::Array(_)
                            | radix_types::Type::BoundedArray { .. }
                            | radix_types::Type::RangedArray { .. }
                    )
                })
                && let Some(source) = root_place_def_id(iter)
            {
                // A mutable class binder is an alias of each list element;
                // the owner must therefore be mutable for `iter_mut()`.
                self.record_mutable_borrow_expr(source, iter);
            }
            // Checked argument markers also cover imported namespace calls,
            // whose MethodCall form has no local/genus parameter metadata.
            if let HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::MethodCall(_, _, _, args, _) = &expr.kind
            {
                for arg in args {
                    if arg.marker == Some(radix_hir::HirArgMarker::Mut)
                        && let Some(local) = root_place_def_id(&arg.expr)
                    {
                        self.record_mutable_borrow_expr(local, &arg.expr);
                    }
                }
            }
            match &expr.kind {
                HirExpressionKind::Call(callee, _, args, _) => {
                    if let HirExpressionKind::Path(def_id) = callee.kind
                        && let Some(params) = self.codegen.function_params(def_id)
                    {
                        let local_callee = self.codegen.hir_function(def_id).is_some();
                        if local_callee {
                            self.record_local_callee(def_id);
                        }
                        for (arg, param) in args.iter().zip(params) {
                            if matches!(param.mode, HirParamMode::Mut)
                                && let Some(local) = root_place_def_id(&arg.expr)
                            {
                                self.record_mutable_borrow_expr(local, &arg.expr);
                                if !local_callee {
                                    self.record_escaped_mut_struct(&arg.expr);
                                }
                            }
                        }
                    } else if let Some(types) = self.codegen.types
                        && let Some(radix_types::Type::Func(sig)) = callee
                            .ty
                            .map(|ty| crate::type_shape::type_from_id(ty, types))
                    {
                        // A function value or closure carries its parameter
                        // modes in its `Type::Func`: a `mut` parameter borrows
                        // the argument place mutably, as a named callee does.
                        for (arg, param) in args.iter().zip(&sig.params) {
                            if matches!(param.mode, radix_types::SemanticParamMode::MutRef)
                                && let Some(local) = root_place_def_id(&arg.expr)
                            {
                                self.record_mutable_borrow_expr(local, &arg.expr);
                                self.record_escaped_mut_struct(&arg.expr);
                            }
                        }
                    }
                }
                // Runtime assignment (`←`) to a place makes the binding
                // mutable in Rust regardless of the Faber `fixum`/`varia`
                // spelling — loop binders included (E0384).
                HirExpressionKind::Assign(target, _) => {
                    if let Some(local) = root_place_def_id(target) {
                        self.record_mutable_borrow_expr(local, target);
                    }
                    if let HirExpressionKind::Path(local) = target.kind {
                        self.rebound.insert(local);
                    }
                }
                // Mutating collection verbs borrow the receiver in place;
                // the root binding must be `mut` (E0596).
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    // `mut` parameters borrow their argument place mutably.
                    if let Some((_, params)) = self.codegen.method_call_params(receiver, *method) {
                        for (arg, param) in args.iter().zip(params) {
                            if matches!(param.mode, HirParamMode::Mut)
                                && let Some(local) = root_place_def_id(&arg.expr)
                            {
                                self.record_mutable_borrow_expr(local, &arg.expr);
                                if !self.method_call_is_local(receiver, *method) {
                                    self.record_escaped_mut_struct(&arg.expr);
                                }
                            }
                        }
                    }
                    // Namespace calls (`norma:bits.bits_put_bits(mut out, …)`)
                    // are HIR method calls whose receiver is an imported
                    // namespace path, not a local method. Their parameter
                    // rows live in the imported namespace table, so consult
                    // the same identity/canonical-member seam as call
                    // emission. Without this, the argument emitter correctly
                    // writes `&mut out` while this prepass leaves `out`
                    // immutable, producing Rust E0596.
                    if let HirExpressionKind::Path(receiver_def) = receiver.kind {
                        let surface = self.interner.resolve(*method);
                        if let Some(namespace_def) = self
                            .codegen
                            .imported_namespace_identity(receiver_def, surface)
                        {
                            let canonical = self
                                .codegen
                                .imported_member_canonical(namespace_def, surface);
                            let params = self
                                .codegen
                                .imported_namespace_function_params(namespace_def, canonical)
                                .or_else(|| {
                                    self.codegen
                                        .imported_namespace_function_params(namespace_def, surface)
                                });
                            if let Some(params) = params {
                                for (arg, param) in args.iter().zip(params) {
                                    if matches!(param.mode, HirParamMode::Mut)
                                        && let Some(local) = root_place_def_id(&arg.expr)
                                    {
                                        self.record_mutable_borrow_expr(local, &arg.expr);
                                        self.record_escaped_mut_struct(&arg.expr);
                                    }
                                }
                            }
                        }
                    }
                    let root = root_place_def_id(receiver);
                    if let Some(local) = root {
                        self.receivers.insert(local);
                    }
                    // Imported genus methods have no local HIR declaration.
                    // Use the same receiver fact as method emission.
                    let mut_self = crate::expr::call::generic_receiver_method_mutates(
                        self.interner.resolve(*method),
                    ) || self
                        .codegen
                        .imported_method_takes_mut_self(receiver, *method)
                        || self.codegen.types.is_some_and(|types| {
                            crate::decl::genus_method_takes_mut_self(
                                self.codegen,
                                types,
                                receiver,
                                *method,
                            ) || crate::decl::contract_call_takes_mut_self(
                                self.codegen,
                                types,
                                receiver,
                                *method,
                            )
                        });
                    if let Some(local) = root
                        && mut_self
                    {
                        self.record_mutable_borrow_expr(local, receiver);
                    }
                    if let Some(method_def) = self.local_method_def(receiver, *method) {
                        self.record_local_callee(method_def);
                    } else if mut_self {
                        // A non-local mutating method on a struct may mutate
                        // any field of that struct. Built-in container methods
                        // (`list.append`, etc.) already record their owner
                        // field chain via `record_mutable_borrow_expr`.
                        self.record_escaped_mut_struct(receiver);
                    }
                }
                HirExpressionKind::Path(def_id) => {
                    *self.path_refs.entry(*def_id).or_insert(0) += 1;
                    let storeback_target =
                        self.storeback_target_roots.last().copied().flatten() == Some(*def_id);
                    if storeback_target && let Some(root) = self.storeback_target_roots.last_mut() {
                        *root = None;
                    }
                    self.path_occurrences
                        .entry(*def_id)
                        .or_default()
                        .push(AliasPathOccurrence {
                            statement_index: self.statement_index,
                            order: self.path_order,
                            loop_ids: self.loop_stack.clone(),
                            storeback_target,
                        });
                    self.path_order += 1;
                }
                _ => {}
            }
            match &expr.kind {
                HirExpressionKind::Assign(target, value) => {
                    let storeback_source = match &value.kind {
                        HirExpressionKind::Path(alias) => self
                            .bind_sources
                            .get(alias)
                            .copied()
                            .filter(|source| root_place_def_id(target) == Some(*source)),
                        _ => None,
                    };
                    self.storeback_target_roots.push(storeback_source);
                    self.visit_expr(target);
                    self.storeback_target_roots
                        .truncate(self.storeback_target_roots.len() - 1);
                    self.visit_expr(value);
                }
                HirExpressionKind::For {
                    coordinates,
                    binding,
                    binding_name,
                    iter,
                    body,
                    ..
                } => {
                    for (def_id, name) in coordinates {
                        self.visit_def(*def_id, *name);
                    }
                    // The `thread lane` directive binds nothing, so it visits no def.
                    self.visit_def(*binding, *binding_name);
                    self.visit_expr(iter);
                    self.visit_repeating_block(body);
                }
                HirExpressionKind::ForLockstep {
                    sources,
                    coordinates,
                    bindings,
                    body,
                    ..
                } => {
                    for (def_id, name) in coordinates {
                        self.visit_def(*def_id, *name);
                    }
                    for (def_id, name) in bindings {
                        self.visit_def(*def_id, *name);
                    }
                    for source in sources {
                        self.visit_expr(source);
                    }
                    self.visit_repeating_block(body);
                }
                HirExpressionKind::ForRange {
                    ranges,
                    bindings,
                    body,
                    ..
                } => {
                    for range in ranges {
                        self.visit_expr(range);
                    }
                    for (def_id, name) in bindings {
                        self.visit_def(*def_id, *name);
                    }
                    self.visit_repeating_block(body);
                }
                HirExpressionKind::Reduction {
                    source,
                    coordinates,
                    group,
                    binding,
                    body,
                    identity,
                    ..
                } => {
                    for (def_id, name) in coordinates {
                        self.visit_def(*def_id, *name);
                    }
                    if let Some((def_id, name)) = binding {
                        self.visit_def(*def_id, *name);
                    }
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                    if let Some(body) = body {
                        self.visit_repeating_block(body);
                    }
                    if let Some(identity) = identity {
                        self.visit_expr(identity);
                    }
                }
                HirExpressionKind::Scan {
                    source,
                    coordinates,
                    group,
                    binding,
                    body,
                    ..
                } => {
                    for (def_id, name) in coordinates {
                        self.visit_def(*def_id, *name);
                    }
                    self.visit_def(binding.0, binding.1);
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                    self.visit_repeating_block(body);
                }
                HirExpressionKind::Closure(..) => {
                    self.closure_depth += 1;
                    radix_hir::visit::walk_expr(self, expr);
                    self.closure_depth -= 1;
                }
                _ => radix_hir::visit::walk_expr(self, expr),
            }
        }

        fn visit_param(&mut self, param: &radix_hir::HirParam) {
            self.local_types.insert(param.def_id, param.ty);
            self.names.insert(param.def_id, param.name);
            self.param_defs.insert(param.def_id);
            if matches!(param.mode, HirParamMode::Ref | HirParamMode::Mut) {
                self.borrowed_params.insert(param.def_id);
            }
            // Mirror `decl.rs::write_function_params`: only declared-owned,
            // non-optional, non-sponte, non-defaulted, non-closure parameters
            // have an owned Rust parameter slot that the prologue can shadow.
            if self.closure_depth == 0
                && matches!(param.mode, HirParamMode::Owned | HirParamMode::From)
                && !param.optional
                && !param.sponte
                && param.default.is_none()
                && self.codegen.types.is_some_and(|types| {
                    matches!(
                        types.peel_access_marker(param.ty).0,
                        None | Some(
                            radix_types::AccessMarker::Own | radix_types::AccessMarker::Copy
                        )
                    )
                })
            {
                self.owned_param_defs.insert(param.def_id);
            }
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }

        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            self.statement_index += 1;
            if let radix_hir::HirStatementKind::Local(local) = &stmt.kind {
                self.names.insert(local.def_id, local.name);
                self.binding_statements
                    .insert(local.def_id, self.statement_index);
                self.binding_loop_stacks
                    .insert(local.def_id, self.loop_stack.clone());
                if let Some(ty) = local.ty {
                    self.local_types.insert(local.def_id, ty);
                }
                if let Some(types) = self.codegen.types {
                    if let Some(ty) = local.ty
                        && crate::stmt::local_optional_container_type(types, ty)
                        && let Some(source) = local
                            .init
                            .as_ref()
                            .and_then(|init| crate::stmt::alias_bind_place_root(init, types))
                        && !local
                            .init
                            .as_ref()
                            .is_some_and(|init| self.option_alias_source(init, source, types))
                    {
                        self.optional_lift_binds.insert(local.def_id, source);
                    }
                    let contract_alias = crate::stmt::local_contract_alias_bind(
                        self.codegen,
                        local,
                        |def| self.local_types.get(&def).copied(),
                        types,
                    );
                    if contract_alias {
                        self.contract_alias_binds.insert(local.def_id);
                    }
                    let matching_alias = local.ty.is_some_and(|ty| {
                        let (marker, payload) = types.peel_access_marker(ty);
                        (marker.is_none() || marker == Some(radix_types::AccessMarker::Mut))
                            && crate::stmt::local_alias_bind_type(self.codegen, payload, types)
                            || (crate::stmt::local_optional_container_type(types, ty)
                                && local.init.as_ref().is_some_and(|init| {
                                    crate::stmt::alias_bind_place_root(init, types).is_some_and(
                                        |source| self.option_alias_source(init, source, types),
                                    )
                                }))
                    });
                    if (matching_alias || contract_alias)
                        && let Some(source) = local
                            .init
                            .as_ref()
                            .and_then(|init| crate::stmt::alias_bind_place_root(init, types))
                    {
                        self.bind_sources.insert(local.def_id, source);
                        if local.ty.is_some_and(|ty| {
                            types.peel_access_marker(ty).0 == Some(radix_types::AccessMarker::Mut)
                                && crate::stmt::local_alias_bind_type(
                                    self.codegen,
                                    types.peel_access_marker(ty).1,
                                    types,
                                )
                        }) {
                            self.mutable_alias_binds.insert(local.def_id);
                        }
                        if let Some(init) = local.init.as_ref()
                            && matches!(
                                &init.kind,
                                HirExpressionKind::Field(..) | HirExpressionKind::Index(..)
                            )
                        {
                            self.projected_binds.insert(local.def_id);
                            if let Some(field) = root_place_field(init) {
                                self.projected_root_fields.insert(local.def_id, field);
                            }
                            let mut owner_fields = Vec::new();
                            collect_place_owner_fields(init, types, &mut owner_fields);
                            if !owner_fields.is_empty() {
                                self.projected_owner_fields
                                    .insert(local.def_id, owner_fields);
                            }
                        }
                        if local.mutable {
                            self.varia_binds.insert(local.def_id);
                        }
                        if local.ty.is_some_and(|ty| {
                            matches!(
                                crate::type_shape::type_from_id(ty, types),
                                radix_types::Type::Struct(_)
                            )
                        }) {
                            self.genus_binds.insert(local.def_id);
                        }
                    }
                }
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }

    impl MutableBorrowCollector<'_, '_> {
        fn record_mutable_borrow_expr(&mut self, def_id: DefId, expr: &HirExpression) {
            self.locals.insert(def_id);
            self.mutable_borrows_by_statement
                .entry(self.statement_index)
                .or_default()
                .insert(def_id);
            record_stmt_borrow_field(
                &mut self.mutable_borrow_fields_by_statement,
                self.statement_index,
                def_id,
                root_place_field(expr),
            );
            if let Some(types) = self.codegen.types {
                let mut owner_fields = Vec::new();
                collect_place_owner_fields(expr, types, &mut owner_fields);
                // A mutation through an alias also mutates each projected
                // owner field used to reach that alias.
                let mut current = def_id;
                for _ in 0..=self.bind_sources.len() {
                    if let Some(fields) = self.projected_owner_fields.get(&current) {
                        owner_fields.extend(fields.iter().copied());
                    }
                    match self.bind_sources.get(&current) {
                        Some(&parent) if parent != current => current = parent,
                        _ => break,
                    }
                }
                if !owner_fields.is_empty() {
                    self.statement_mutated_fields
                        .entry(self.statement_index)
                        .or_default()
                        .extend(owner_fields.iter().copied());
                    if let Some(callable) = self.current_callable {
                        self.callable_mutated_fields
                            .entry(callable)
                            .or_default()
                            .extend(owner_fields);
                    }
                }
            }
        }

        fn record_local_callee(&mut self, callee: DefId) {
            self.statement_callees
                .entry(self.statement_index)
                .or_default()
                .insert(callee);
            if let Some(callable) = self.current_callable {
                self.callable_callees
                    .entry(callable)
                    .or_default()
                    .insert(callee);
            }
        }

        fn record_escaped_mut_struct(&mut self, expr: &HirExpression) {
            if let (Some(types), Some(ty)) = (self.codegen.types, expr.ty)
                && let Some(struct_def) = struct_def_id_of(ty, types)
            {
                self.statement_escaped_structs
                    .entry(self.statement_index)
                    .or_default()
                    .insert(struct_def);
                if let Some(callable) = self.current_callable {
                    self.callable_escaped_structs
                        .entry(callable)
                        .or_default()
                        .insert(struct_def);
                }
            }
        }

        fn local_method_def(&self, receiver: &HirExpression, method: Symbol) -> Option<DefId> {
            let (types, recv_ty) = self.codegen.types.zip(receiver.ty)?;
            let struct_def = struct_def_id_of(recv_ty, types)?;
            // `struct_method_defs` only indexes methods declared in this `hir`.
            self.codegen
                .struct_method_defs
                .get(&(struct_def, method))
                .copied()
        }

        fn method_call_is_local(&self, receiver: &HirExpression, method: Symbol) -> bool {
            self.local_method_def(receiver, method).is_some()
        }

        fn enter_loop(&mut self) {
            self.loop_stack.push(self.next_loop_id);
            self.next_loop_id += 1;
        }

        fn leave_loop(&mut self) {
            self.loop_stack.truncate(self.loop_stack.len() - 1);
        }

        fn visit_repeating_block(&mut self, block: &radix_hir::HirBlock) {
            self.enter_loop();
            self.visit_block(block);
            self.leave_loop();
        }

        /// Whether an optional-container bind can alias its source place as
        /// `&mut Option<…>`: the source place stores an option and is not a
        /// parameter (parameter storage is `&Option<T>`, `&mut Option<T>`, or
        /// `Option<&T>`, so a parameter source fails closed instead).
        fn option_alias_source(
            &self,
            init: &HirExpression,
            source: DefId,
            types: &TypeTable,
        ) -> bool {
            !self.param_defs.contains(&source) && self.place_stores_option(init, source, types)
        }

        /// Whether an alias-bind source place stores an option: a local's
        /// declared type, or the place expression's own type for fields and
        /// elements (a narrowed read of an option local is not a place type).
        fn place_stores_option(
            &self,
            init: &HirExpression,
            source: DefId,
            types: &TypeTable,
        ) -> bool {
            let ty = match &init.kind {
                HirExpressionKind::Path(_) => self.local_types.get(&source).copied(),
                _ => init.ty,
            };
            ty.is_some_and(|ty| {
                let (_, payload) = types.peel_access_marker(ty);
                crate::type_shape::type_id_is_option(payload, types)
            })
        }
    }

    let mut collector = MutableBorrowCollector {
        codegen,
        interner,
        locals: FxHashSet::default(),
        path_refs: FxHashMap::default(),
        bind_sources: FxHashMap::default(),
        projected_binds: FxHashSet::default(),
        projected_root_fields: FxHashMap::default(),
        projected_owner_fields: FxHashMap::default(),
        current_callable: None,
        callable_mutated_fields: FxHashMap::default(),
        callable_escaped_structs: FxHashMap::default(),
        callable_callees: FxHashMap::default(),
        statement_mutated_fields: FxHashMap::default(),
        statement_escaped_structs: FxHashMap::default(),
        statement_callees: FxHashMap::default(),
        mutable_borrow_fields_by_statement: FxHashMap::default(),
        varia_binds: FxHashSet::default(),
        receivers: FxHashSet::default(),
        genus_binds: FxHashSet::default(),
        mutable_alias_binds: FxHashSet::default(),
        contract_alias_binds: FxHashSet::default(),
        local_types: FxHashMap::default(),
        borrowed_params: FxHashSet::default(),
        rebound: FxHashSet::default(),
        closure_uses: FxHashSet::default(),
        closure_depth: 0,
        param_defs: FxHashSet::default(),
        owned_param_defs: FxHashSet::default(),
        names: FxHashMap::default(),
        optional_lift_binds: FxHashMap::default(),
        statement_index: 0,
        path_occurrences: FxHashMap::default(),
        mutable_borrows_by_statement: FxHashMap::default(),
        path_order: 0,
        loop_stack: Vec::new(),
        next_loop_id: 0,
        storeback_target_roots: Vec::new(),
        binding_statements: FxHashMap::default(),
        binding_loop_stacks: FxHashMap::default(),
        evacuated_fields: FxHashSet::default(),
    };
    radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
    // An alias initializer admitted by `local_contract_alias_bind` keeps its
    // contract carrier; the root-redirect representation applies only when
    // alias and root have the same concrete payload type.
    // A class with a rebound member must not write through to its root
    // (`corpus/reference/concept/alias-rebind`); projected, optional-lift and
    // contract classes keep their own carriers. A rebound class that a shared
    // carrier cannot represent is refused instead of silently copying: a
    // non-owned parameter root, a closure-referenced member, or a mutably
    // borrowed member named alongside another class member in one statement.
    let (rebound_alias_cells, unsupported_rebound_aliases) = {
        let root_of = |start: DefId| {
            let mut current = start;
            for _ in 0..=collector.bind_sources.len() {
                match collector.bind_sources.get(&current) {
                    Some(source) if *source != current => current = *source,
                    _ => break,
                }
            }
            current
        };
        let mut members: FxHashMap<DefId, Vec<DefId>> = Default::default();
        for local in collector.bind_sources.keys() {
            members.entry(root_of(*local)).or_default().push(*local);
        }
        let mut cells = FxHashSet::default();
        let mut unsupported: FxHashMap<DefId, ReboundAliasRefusal> = Default::default();
        if let Some(types) = codegen.types {
            'class: for (root, mut class) in members {
                class.push(root);
                if !class
                    .iter()
                    .any(|member| collector.rebound.contains(member))
                {
                    continue 'class;
                }
                let has_ineligible_param = class.iter().any(|member| {
                    collector.param_defs.contains(member)
                        && !collector.owned_param_defs.contains(member)
                });
                if has_ineligible_param {
                    for member in class
                        .iter()
                        .copied()
                        .filter(|member| !collector.param_defs.contains(member))
                    {
                        unsupported
                            .entry(member)
                            .or_insert(ReboundAliasRefusal::ParamSource);
                    }
                    continue 'class;
                }
                if let Some(captured) = class
                    .iter()
                    .find(|member| collector.closure_uses.contains(member))
                    .copied()
                {
                    let member = collector.names.get(&captured).copied().unwrap_or(Symbol(0));
                    for member_def in class.iter().copied() {
                        unsupported
                            .entry(member_def)
                            .or_insert(ReboundAliasRefusal::Capture { member });
                    }
                    continue 'class;
                }
                for member in &class {
                    let Some(ty) = collector.local_types.get(member) else {
                        continue 'class;
                    };
                    let (_, payload) = types.peel_access_marker(*ty);
                    if collector.projected_binds.contains(member)
                        || collector.optional_lift_binds.contains_key(member)
                        || collector.contract_alias_binds.contains(member)
                        || !matches!(
                            crate::type_shape::type_from_id(payload, types),
                            radix_types::Type::Struct(_) | radix_types::Type::Array(_)
                        )
                    {
                        continue 'class;
                    }
                }
                // Reads may share the carrier's immutable borrow. A mutable
                // borrow cannot overlap another member's access in the same
                // statement, so refuse only that mixed shape.
                let binding_statements: FxHashSet<usize> = class
                    .iter()
                    .filter_map(|member| collector.binding_statements.get(member).copied())
                    .collect();
                let mut members_by_statement: FxHashMap<usize, FxHashSet<DefId>> =
                    Default::default();
                for member in &class {
                    for occurrence in collector.path_occurrences.get(member).into_iter().flatten() {
                        if binding_statements.contains(&occurrence.statement_index) {
                            continue;
                        }
                        members_by_statement
                            .entry(occurrence.statement_index)
                            .or_default()
                            .insert(*member);
                    }
                }
                if let Some((_, shared)) = members_by_statement
                    .iter()
                    .filter(|(statement, members)| {
                        members.len() > 1
                            && collector
                                .mutable_borrows_by_statement
                                .get(statement)
                                .is_some_and(|borrowed| {
                                    borrowed.iter().any(|member| class.contains(member))
                                })
                    })
                    .min_by_key(|(statement, _)| **statement)
                {
                    let mut shared: Vec<DefId> = shared.iter().copied().collect();
                    shared.sort_by_key(|member| {
                        (
                            collector
                                .binding_statements
                                .get(member)
                                .copied()
                                .unwrap_or(usize::MAX),
                            member.0,
                        )
                    });
                    let first = shared[0];
                    let second = shared[1];
                    for member in class.iter().copied() {
                        let other = if member == second { first } else { second };
                        let other = collector.names.get(&other).copied().unwrap_or(Symbol(0));
                        unsupported
                            .entry(member)
                            .or_insert(ReboundAliasRefusal::SharedBorrow { other });
                    }
                    continue 'class;
                }
                cells.extend(class);
            }
        }
        (cells, unsupported)
    };
    let mut aliases: FxHashMap<DefId, DefId> = FxHashMap::default();
    loop {
        let alias_count = aliases.len();
        for (local, source) in &collector.bind_sources {
            if collector.evacuated_fields.contains(local) {
                continue;
            }
            if collector.genus_binds.contains(local)
                && collector.rebound.contains(local)
                && !rebound_alias_cells.contains(local)
            {
                continue;
            }
            // A `de`/`in` parameter cannot be moved out of. A bind from an
            // already-aliased local also follows that same place, even when
            // the intermediate name has no later source-level read.
            if collector.mutable_alias_binds.contains(local)
                || collector.path_refs.get(source).copied().unwrap_or(0) > 1
                || collector.borrowed_params.contains(source)
                || aliases.contains_key(source)
            {
                aliases.entry(*local).or_insert(*source);
                let mutated_alias = collector.locals.contains(local)
                    || (collector.varia_binds.contains(local)
                        && collector.receivers.contains(local));
                if collector.mutable_alias_binds.contains(local) || mutated_alias {
                    collector.locals.insert(*source);
                }
            }
        }
        if aliases.len() == alias_count {
            break;
        }
    }
    let shadowed_defs = collect_shadowed_binding_defs(codegen, hir);
    let mut root_renamed_aliases = FxHashSet::default();
    if let Some(types) = codegen.types {
        for local in aliases.keys().copied() {
            if collector.projected_binds.contains(&local)
                || collector.optional_lift_binds.contains_key(&local)
                || collector.contract_alias_binds.contains(&local)
            {
                continue;
            }
            let root = {
                let mut current = local;
                for _ in 0..=aliases.len() {
                    match aliases.get(&current) {
                        Some(source) if *source != current => current = *source,
                        _ => break,
                    }
                }
                current
            };
            let root_is_local_or_borrowed_param = collector.local_types.contains_key(&root)
                && (!collector.param_defs.contains(&root)
                    || collector.borrowed_params.contains(&root));
            if !root_is_local_or_borrowed_param
                || aliases.contains_key(&root)
                || shadowed_defs.contains(&root)
            {
                continue;
            }
            let Some(direct_source) = aliases.get(&local).copied() else {
                continue;
            };
            let (Some(alias_ty), Some(source_ty), Some(root_ty)) = (
                collector.local_types.get(&local).copied(),
                collector.local_types.get(&direct_source).copied(),
                collector.local_types.get(&root).copied(),
            ) else {
                continue;
            };
            let alias_payload = types.peel_access_marker(alias_ty).1;
            if alias_payload != types.peel_access_marker(source_ty).1
                || alias_payload != types.peel_access_marker(root_ty).1
            {
                continue;
            }
            let mut current = local;
            let mut rebound_chain = false;
            for _ in 0..=aliases.len() {
                rebound_chain |= collector.rebound.contains(&current);
                match aliases.get(&current) {
                    Some(source) if *source != current => current = *source,
                    _ => break,
                }
            }
            if !rebound_chain {
                root_renamed_aliases.insert(local);
            }
        }
    }
    for member in root_renamed_aliases.iter().copied() {
        if collector.locals.contains(&member)
            || collector.mutable_alias_binds.contains(&member)
            || (collector.varia_binds.contains(&member) && collector.receivers.contains(&member))
        {
            let mut root = member;
            for _ in 0..=aliases.len() {
                match aliases.get(&root) {
                    Some(source) if *source != root => root = *source,
                    _ => break,
                }
            }
            collector.locals.insert(root);
        }
    }
    let unsupported: FxHashSet<DefId> = collector
        .optional_lift_binds
        .iter()
        .filter(|(_, source)| {
            collector.path_refs.get(source).copied().unwrap_or(0) > 1
                || collector.borrowed_params.contains(source)
        })
        .map(|(local, _)| *local)
        .collect();
    let alias_is_mut = |local: DefId, locals: &FxHashSet<DefId>| {
        collector.mutable_alias_binds.contains(&local)
            || locals.contains(&local)
            || collector.varia_binds.contains(&local)
    };
    let alias_uses_owned_handle = |local: DefId| {
        !collector.mutable_alias_binds.contains(&local)
            && codegen.types.is_some_and(|types| {
                collector
                    .local_types
                    .get(&local)
                    .is_some_and(|ty| crate::stmt::local_alias_uses_owned_handle(types, *ty))
            })
    };
    for (alias, source) in &collector.bind_sources {
        if alias_is_mut(*alias, &collector.locals) && !alias_uses_owned_handle(*alias) {
            if let Some(&stmt) = collector.binding_statements.get(alias) {
                collector
                    .mutable_borrows_by_statement
                    .entry(stmt)
                    .or_default()
                    .insert(*source);
                record_stmt_borrow_field(
                    &mut collector.mutable_borrow_fields_by_statement,
                    stmt,
                    *source,
                    collector.projected_root_fields.get(alias).copied(),
                );
                if let Some(owner_fields) = collector.projected_owner_fields.get(alias) {
                    collector
                        .statement_mutated_fields
                        .entry(stmt)
                        .or_default()
                        .extend(owner_fields.iter().copied());
                }
            }
        }
    }
    // Transitive per-callable mutation summary so a whole-root `&mut self`
    // call only refuses projected binds whose owner fields that callee (or its
    // callees) can actually mutate.
    let mut callable_mutated_fields = collector.callable_mutated_fields;
    let mut callable_escaped_structs = collector.callable_escaped_structs;
    loop {
        let mut changed = false;
        for (caller, callees) in &collector.callable_callees {
            let mut add_fields = Vec::new();
            let mut add_escaped = Vec::new();
            for callee in callees {
                if let Some(fields) = callable_mutated_fields.get(callee) {
                    add_fields.extend(fields.iter().copied());
                }
                if let Some(escaped) = callable_escaped_structs.get(callee) {
                    add_escaped.extend(escaped.iter().copied());
                }
            }
            if !add_fields.is_empty() {
                let entry = callable_mutated_fields.entry(*caller).or_default();
                for pair in add_fields {
                    changed |= entry.insert(pair);
                }
            }
            if !add_escaped.is_empty() {
                let entry = callable_escaped_structs.entry(*caller).or_default();
                for def in add_escaped {
                    changed |= entry.insert(def);
                }
            }
        }
        if !changed {
            break;
        }
    }
    let can_clone_projected_alias = |local: DefId,
                                     bound_at: usize,
                                     last_alias_use: usize,
                                     conflicting_stmts: &[usize]|
     -> bool {
        let Some(types) = codegen.types else {
            return false;
        };
        if collector.contract_alias_binds.contains(&local)
            || collector.mutable_alias_binds.contains(&local)
        {
            return false;
        }
        let Some(ty) = collector.local_types.get(&local).copied() else {
            return false;
        };
        let (marker, payload) = types.peel_access_marker(ty);
        if marker.is_some() {
            return false;
        }
        let cloneable = matches!(
            crate::type_shape::type_from_id(payload, types),
            radix_types::Type::Struct(_)
                | radix_types::Type::Array(_)
                | radix_types::Type::BoundedArray { .. }
                | radix_types::Type::RangedArray { .. }
                | radix_types::Type::Primitive(radix_types::Primitive::String)
        );
        if !cloneable {
            return false;
        }
        let Some(owner_fields) = collector.projected_owner_fields.get(&local) else {
            return false;
        };
        (bound_at + 1..=last_alias_use)
            .chain(conflicting_stmts.iter().copied())
            .all(|stmt| {
                let stmt_mutated = collector.statement_mutated_fields.get(&stmt);
                let stmt_escaped = collector.statement_escaped_structs.get(&stmt);
                let stmt_callees = collector.statement_callees.get(&stmt);
                owner_fields.iter().all(|(owner, field)| {
                    if stmt_mutated.is_some_and(|set| set.contains(&(*owner, *field)))
                        || stmt_escaped.is_some_and(|set| set.contains(owner))
                    {
                        return false;
                    }
                    !stmt_callees.is_some_and(|callees| {
                        callees.iter().any(|callee| {
                            callable_mutated_fields
                                .get(callee)
                                .is_some_and(|set| set.contains(&(*owner, *field)))
                                || callable_escaped_structs
                                    .get(callee)
                                    .is_some_and(|set| set.contains(owner))
                        })
                    })
                })
            })
    };
    let mut cloned_projected_aliases: FxHashSet<DefId> = FxHashSet::default();
    let unsupported_alias_conflicts: FxHashSet<DefId> = collector
        .projected_binds
        .iter()
        .filter(|local| aliases.contains_key(local))
        .chain(collector.contract_alias_binds.iter())
        .filter(|local| {
            // Owned map/set/tensor handles clone an Rc or tensor handle rather
            // than holding a Rust borrow of their source place.
            if alias_uses_owned_handle(**local) {
                return false;
            }
            let Some(source) = collector.bind_sources.get(local) else {
                return false;
            };
            let Some(bound_at) = collector.binding_statements.get(local) else {
                return false;
            };
            let Some(bind_loop_ids) = collector.binding_loop_stacks.get(local) else {
                return false;
            };
            let Some(alias_uses) = collector.path_occurrences.get(local) else {
                return false;
            };
            let Some(last_alias_use) = alias_uses
                .iter()
                .map(|occurrence| occurrence.statement_index)
                .max()
            else {
                return false;
            };
            let is_mut_alias = alias_is_mut(**local, &collector.locals);
            let proj_field = collector.projected_root_fields.get(local).copied();
            let mut conflicting_stmts = Vec::new();
            // An immutable alias emits `&T`, which coexists with shared reads
            // of its source and disjoint field mutations on the same root.
            // It only conflicts with whole-root or overlapping mutable borrows
            // along its borrow chain. A mutable alias emits `&mut T` and
            // conflicts with any overlapping source access.
            let mut collect_conflicts = |target: DefId, require_mut_borrow: bool| {
                let mut found = false;
                if let Some(source_uses) = collector.path_occurrences.get(&target) {
                    for source_use in source_uses {
                        if source_use.storeback_target || source_use.statement_index <= *bound_at {
                            continue;
                        }
                        if require_mut_borrow {
                            let Some(mut_borrows) = collector
                                .mutable_borrows_by_statement
                                .get(&source_use.statement_index)
                            else {
                                continue;
                            };
                            if !mut_borrows.contains(&target) {
                                continue;
                            }
                            if target == *source
                                && let Some(pf) = proj_field
                                && let Some(Some(mutated_fields)) = collector
                                    .mutable_borrow_fields_by_statement
                                    .get(&source_use.statement_index)
                                    .and_then(|fields| fields.get(&target))
                                && !mutated_fields.contains(&pf)
                            {
                                // Rust split-borrows disjoint struct fields natively.
                                continue;
                            }
                        }
                        let overlaps = source_use.statement_index < last_alias_use
                            || alias_uses.iter().any(|alias_use| {
                                let same_statement_precedes_alias = source_use.statement_index
                                    == alias_use.statement_index
                                    && source_use.order < alias_use.order;
                                // A loop that encloses the bind re-executes
                                // it each iteration, so the alias borrow ends
                                // with the iteration; only a loop entered
                                // after the bind stretches the borrow across
                                // a source access.
                                let shares_enclosing_loop =
                                    source_use.loop_ids.iter().any(|loop_id| {
                                        alias_use.loop_ids.contains(loop_id)
                                            && !bind_loop_ids.contains(loop_id)
                                    });
                                same_statement_precedes_alias || shares_enclosing_loop
                            });
                        if overlaps {
                            found = true;
                            conflicting_stmts.push(source_use.statement_index);
                        }
                    }
                }
                found
            };
            let mut conflicts = collect_conflicts(*source, !is_mut_alias);
            if !is_mut_alias {
                let mut current = *source;
                for _ in 0..=collector.bind_sources.len() {
                    match collector.bind_sources.get(&current) {
                        Some(&parent) if parent != current => {
                            if collect_conflicts(parent, true) {
                                conflicts = true;
                            }
                            current = parent;
                        }
                        _ => break,
                    }
                }
            }
            if conflicts
                && !is_mut_alias
                && collector.projected_binds.contains(local)
                && can_clone_projected_alias(**local, *bound_at, last_alias_use, &conflicting_stmts)
            {
                cloned_projected_aliases.insert(**local);
                return false;
            }
            conflicts
        })
        .copied()
        .collect();
    for cloned in &cloned_projected_aliases {
        aliases.remove(cloned);
    }
    let projected_aliases = collector
        .projected_binds
        .into_iter()
        .filter(|local| aliases.contains_key(local))
        .collect();
    (
        collector.locals,
        aliases,
        root_renamed_aliases,
        rebound_alias_cells,
        projected_aliases,
        unsupported,
        unsupported_alias_conflicts,
        unsupported_rebound_aliases,
    )
}
