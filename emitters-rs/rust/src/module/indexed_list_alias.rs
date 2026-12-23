//! Bounded plan for an alias of an indexed list field.
//!
//! Capture the index once and re-read the place only when owner identity is
//! stable. An append-only scalar-list loop snapshots its initial elements,
//! matching the runner's fixed iteration extent without retaining a borrow.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirForMode, HirId, HirLocal, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Symbol};
use radix_types::{Primitive, Type, TypeTable};

#[derive(Clone)]
pub(crate) struct Projection {
    pub init: HirExpression,
    pub index: HirExpression,
    root: DefId,
    field: Symbol,
    supported: bool,
    pub snapshot_iteration: bool,
}

fn root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(id) => Some(*id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::Deref(base) => root(base),
        _ => None,
    }
}

/// A known non-mutating intrinsic with a scalar result cannot expose another
/// handle to the receiver. Unknown methods remain conservative.
fn readonly_scalar_method(
    types: &TypeTable,
    receiver: &HirExpression,
    result: &HirExpression,
    method: &str,
    arity: usize,
) -> bool {
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Some(result_ty) = result.ty else {
        return false;
    };
    types.is_scalar_for_access_marker(result_ty)
        && crate::intrinsics::lookup_method_for_type_id(receiver_ty, types, method, arity)
            .is_some_and(|row| !crate::intrinsics::is_mutating_receiver(row))
}

pub(super) fn collect(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> (FxHashMap<DefId, Projection>, FxHashSet<DefId>) {
    struct Candidates<'a> {
        types: &'a TypeTable,
        found: FxHashMap<DefId, Projection>,
    }
    impl HirVisitor for Candidates<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if !local.mutable
                && let Some(ty) = local.ty
                && self.types.peel_access_marker(ty).0.is_none()
                && let Type::Array(element) = crate::type_shape::type_from_id(ty, self.types)
                && let Some(init) = &local.init
                && let HirExpressionKind::Field(base, field) = &init.kind
                && let HirExpressionKind::Index(owner, index) = &base.kind
                && let HirExpressionKind::Path(owner_id) = owner.kind
                && !matches!(index.kind, HirExpressionKind::Range { .. })
            {
                self.found.insert(
                    local.def_id,
                    Projection {
                        init: init.clone(),
                        index: (**index).clone(),
                        root: owner_id,
                        field: *field,
                        supported: matches!(
                            crate::type_shape::type_from_id(element, self.types),
                            Type::Primitive(Primitive::Signed)
                        ),
                        snapshot_iteration: false,
                    },
                );
            }
            walk_local(self, local);
        }
    }
    let mut candidates = Candidates {
        types,
        found: FxHashMap::default(),
    };
    candidates.visit_program(hir);
    if candidates.found.is_empty() {
        return (FxHashMap::default(), FxHashSet::default());
    }

    // Direct unmarked aliases may only be used through scalar observations.
    // Other uses keep persistent escape treatment, including assignment RHS.
    struct SecondaryAliases<'a> {
        types: &'a TypeTable,
        interner: &'a Interner,
        roots: FxHashSet<DefId>,
        aliases: FxHashSet<DefId>,
        allowed_paths: FxHashSet<HirId>,
        unsafe_aliases: FxHashSet<DefId>,
        closure_depth: usize,
        collecting: bool,
    }
    impl SecondaryAliases<'_> {
        fn allow_read_place(&mut self, place: &HirExpression) {
            match &place.kind {
                HirExpressionKind::Path(id) if self.aliases.contains(id) => {
                    self.allowed_paths.insert(place.id);
                }
                HirExpressionKind::Field(base, _)
                | HirExpressionKind::Index(base, _)
                | HirExpressionKind::Deref(base) => self.allow_read_place(base),
                _ => {}
            }
        }

        fn reject_place(&mut self, place: &HirExpression) {
            if let Some(id) = root(place)
                && self.aliases.contains(&id)
            {
                self.unsafe_aliases.insert(id);
            }
        }
    }
    impl HirVisitor for SecondaryAliases<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if self.collecting
                && !local.mutable
                && let Some(ty) = local.ty
                && self.types.peel_access_marker(ty).0.is_none()
                && self.types.binds_by_sharing(ty)
                && let Some(init) = &local.init
                && let HirExpressionKind::Path(id) = init.kind
                && self.roots.contains(&id)
            {
                self.aliases.insert(local.def_id);
            }
            walk_local(self, local);
        }

        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if !self.collecting
                && let HirStatementKind::IncDec(op) = &stmt.kind
            {
                self.reject_place(&op.target);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if !self.collecting {
                if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                    self.closure_depth += 1;
                }
                if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind {
                    let name = self.interner.resolve(*method);
                    if readonly_scalar_method(self.types, receiver, expr, name, args.len()) {
                        self.allow_read_place(receiver);
                    } else {
                        self.reject_place(receiver);
                    }
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
                            self.reject_place(&arg.expr);
                        }
                    }
                }
                if let HirExpressionKind::Assign(target, _) = &expr.kind {
                    self.reject_place(target);
                }
                if matches!(
                    expr.kind,
                    HirExpressionKind::Field(..) | HirExpressionKind::Index(..)
                ) && expr
                    .ty
                    .is_some_and(|ty| self.types.is_scalar_for_access_marker(ty))
                {
                    self.allow_read_place(expr);
                }
                if let HirExpressionKind::Path(id) = expr.kind
                    && self.aliases.contains(&id)
                    && (self.closure_depth > 0 || !self.allowed_paths.contains(&expr.id))
                {
                    self.unsafe_aliases.insert(id);
                }
            }
            walk_expr(self, expr);
            if !self.collecting && matches!(expr.kind, HirExpressionKind::Closure(..)) {
                self.closure_depth -= 1;
            }
        }
    }
    let mut secondary = SecondaryAliases {
        types,
        interner,
        roots: candidates.found.values().map(|p| p.root).collect(),
        aliases: FxHashSet::default(),
        allowed_paths: FxHashSet::default(),
        unsafe_aliases: FxHashSet::default(),
        closure_depth: 0,
        collecting: true,
    };
    secondary.visit_program(hir);
    if !secondary.aliases.is_empty() {
        secondary.collecting = false;
        secondary.visit_program(hir);
        for id in &secondary.unsafe_aliases {
            secondary.aliases.remove(id);
        }
    }

    struct Uses<'a> {
        candidates: &'a FxHashMap<DefId, Projection>,
        interner: &'a Interner,
        types: &'a TypeTable,
        owner_roots: FxHashSet<DefId>,
        /// Element binders retain their owner's identity even in nested loops.
        binder_owners: FxHashMap<DefId, DefId>,
        readonly_secondary_aliases: FxHashSet<DefId>,
        allowed_alias_paths: FxHashSet<HirId>,
        bad_aliases: FxHashSet<DefId>,
        alias_uses: FxHashSet<DefId>,
        // None means owner replacement, escape, or mutation other than append.
        owner_mutations: FxHashMap<DefId, Vec<(usize, Option<Symbol>, bool)>>,
        bindings: FxHashMap<DefId, (usize, bool)>,
        last_use: FxHashMap<DefId, (usize, bool)>,
        order: usize,
        loop_depth: usize,
        closure_depth: usize,
    }
    impl Uses<'_> {
        fn owner(&self, place: &HirExpression) -> Option<DefId> {
            let id = root(place)?;
            self.binder_owners
                .get(&id)
                .copied()
                .or_else(|| self.owner_roots.contains(&id).then_some(id))
        }

        fn class_elements(&self, iter: &HirExpression) -> bool {
            let Some(ty) = iter.ty else {
                return false;
            };
            let payload = self.types.peel_access_marker(ty).1;
            let element = match crate::type_shape::type_from_id(payload, self.types) {
                Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. } => element,
                _ => return false,
            };
            matches!(
                crate::type_shape::type_from_id(element, self.types),
                Type::Struct(_)
            )
        }

        fn mutation(&mut self, target: &HirExpression, append_field: Option<Symbol>) {
            if let Some(id) = root(target) {
                let via_binder = self.binder_owners.get(&id).copied();
                let owner = via_binder.unwrap_or(id);
                self.owner_mutations.entry(owner).or_default().push((
                    self.order,
                    if via_binder.is_some() {
                        None
                    } else {
                        append_field
                    },
                    self.loop_depth > 0,
                ));
            }
        }
    }
    impl HirVisitor for Uses<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            self.order += 1;
            if self.candidates.contains_key(&local.def_id) {
                self.bindings
                    .insert(local.def_id, (self.order, self.loop_depth > 0));
            }
            // A second alias of the owner can mutate it without mentioning its
            // root later. Other reads, including scalar observations, are safe.
            if !self.candidates.contains_key(&local.def_id)
                && !self.readonly_secondary_aliases.contains(&local.def_id)
                && let Some(init) = &local.init
                && let Some(ty) = local.ty
                && self.owner(init).is_some()
                && (self.types.binds_by_sharing(ty)
                    || matches!(
                        crate::type_shape::type_from_id(ty, self.types),
                        Type::Struct(_)
                    ))
            {
                self.mutation(init, None);
                if let Some(id) = self.owner(init)
                    && let Some((_, _, persistent)) = self
                        .owner_mutations
                        .get_mut(&id)
                        .and_then(|rows| rows.last_mut())
                {
                    *persistent = true;
                }
            }
            walk_local(self, local);
        }
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::IncDec(op) = &stmt.kind {
                self.mutation(&op.target, None);
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.order += 1;
            let mut installed_binders = Vec::new();
            match &expr.kind {
                HirExpressionKind::For {
                    mode: HirForMode::From,
                    iter,
                    binding,
                    ..
                } => {
                    if self.class_elements(iter)
                        && let Some(owner) = self.owner(iter)
                    {
                        self.binder_owners.insert(*binding, owner);
                        installed_binders.push(*binding);
                    }
                }
                HirExpressionKind::ForLockstep {
                    sources, bindings, ..
                } => {
                    for (iter, (binding, _)) in sources.iter().zip(bindings) {
                        if self.class_elements(iter)
                            && let Some(owner) = self.owner(iter)
                        {
                            self.binder_owners.insert(*binding, owner);
                            installed_binders.push(*binding);
                        }
                    }
                }
                _ => {}
            }
            let looping = matches!(
                expr.kind,
                HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::ForFields { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::Scan { .. }
            );
            if looping {
                self.loop_depth += 1;
            }
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                self.closure_depth += 1;
            }
            match &expr.kind {
                HirExpressionKind::Assign(target, value) => {
                    self.mutation(target, None);
                    // Storing the owner in another binding can retain an alias
                    // beyond this statement, including when it occurs before
                    // the indexed alias is formed.
                    if let HirExpressionKind::Path(_) = value.kind
                        && let Some(id) = self.owner(value)
                    {
                        self.owner_mutations
                            .entry(id)
                            .or_default()
                            .push((self.order, None, true));
                    }
                }
                HirExpressionKind::Call(_, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            || matches!(arg.expr.kind, HirExpressionKind::Path(id) if self.binder_owners.contains_key(&id))
                        {
                            self.mutation(&arg.expr, None);
                        }
                    }
                }
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    let name = self.interner.resolve(*method);
                    if matches!(name, "length" | "longitudo")
                        && args.is_empty()
                        && matches!(receiver.kind, HirExpressionKind::Path(id) if self.candidates.contains_key(&id))
                    {
                        self.allowed_alias_paths.insert(receiver.id);
                    }
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            || matches!(arg.expr.kind, HirExpressionKind::Path(id) if self.binder_owners.contains_key(&id))
                        {
                            self.mutation(&arg.expr, None);
                        }
                    }
                    if crate::expr::call::generic_receiver_method_mutates(name) {
                        let append_field = if matches!(name, "append" | "appende") {
                            if let HirExpressionKind::Field(base, field) = &receiver.kind
                                && matches!(base.kind, HirExpressionKind::Index(..))
                            {
                                Some(*field)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        self.mutation(receiver, append_field);
                    } else if !readonly_scalar_method(self.types, receiver, expr, name, args.len())
                    {
                        // An opaque method on an owner projection can mutate
                        // through a class receiver even without an argument marker.
                        self.mutation(receiver, None);
                    }
                }
                HirExpressionKind::For {
                    mode: HirForMode::From,
                    iter,
                    mutable: false,
                    coordinates,
                    ..
                } if coordinates.is_empty()
                    && matches!(iter.kind, HirExpressionKind::Path(id) if self.candidates.contains_key(&id)) =>
                {
                    self.allowed_alias_paths.insert(iter.id);
                }
                _ => {}
            }
            if let HirExpressionKind::Path(id) = expr.kind
                && self.candidates.contains_key(&id)
            {
                self.alias_uses.insert(id);
                let entry = self.last_use.entry(id).or_insert((self.order, false));
                entry.0 = self.order;
                entry.1 |= self.loop_depth > 0;
                if self.closure_depth > 0 || !self.allowed_alias_paths.contains(&expr.id) {
                    self.bad_aliases.insert(id);
                }
            }
            if self.closure_depth > 0
                && let HirExpressionKind::Path(id) = expr.kind
            {
                let owner = self.binder_owners.get(&id).copied().unwrap_or(id);
                self.owner_mutations
                    .entry(owner)
                    .or_default()
                    .push((self.order, None, true));
            }
            walk_expr(self, expr);
            for binding in installed_binders {
                self.binder_owners.remove(&binding);
            }
            if looping {
                self.loop_depth -= 1;
            }
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                self.closure_depth -= 1;
            }
        }
    }
    let mut uses = Uses {
        candidates: &candidates.found,
        interner,
        types,
        owner_roots: candidates.found.values().map(|p| p.root).collect(),
        binder_owners: FxHashMap::default(),
        readonly_secondary_aliases: secondary.aliases,
        allowed_alias_paths: FxHashSet::default(),
        bad_aliases: FxHashSet::default(),
        alias_uses: FxHashSet::default(),
        owner_mutations: FxHashMap::default(),
        bindings: FxHashMap::default(),
        last_use: FxHashMap::default(),
        order: 0,
        loop_depth: 0,
        closure_depth: 0,
    };
    uses.visit_program(hir);
    let mut accepted = FxHashMap::default();
    let mut refused = FxHashSet::default();
    for (&alias, projection) in &candidates.found {
        let (bound, bind_loop) = uses.bindings.get(&alias).copied().unwrap_or((0, true));
        let (last, use_loop) = uses.last_use.get(&alias).copied().unwrap_or((bound, false));
        let changes: Vec<_> = uses
            .owner_mutations
            .get(&projection.root)
            .into_iter()
            .flatten()
            .filter(|(at, _, looped)| {
                *looped || bind_loop || use_loop || (*at > bound && *at < last)
            })
            .collect();
        let safe = changes
            .iter()
            .all(|(_, field, _)| *field == Some(projection.field));
        if projection.supported && safe && !uses.bad_aliases.contains(&alias) {
            let mut admitted = projection.clone();
            admitted.snapshot_iteration = !changes.is_empty();
            accepted.insert(alias, admitted);
        } else if !changes.is_empty() && uses.alias_uses.contains(&alias) {
            refused.insert(alias);
        }
    }
    (accepted, refused)
}
