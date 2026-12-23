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

    // Only a direct, unmarked alias whose every use is a length observation
    // is known not to mutate or escape the owner. All other acquisitions keep
    // the persistent escape treatment below, including assignment RHS uses.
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

        fn visit_expr(&mut self, expr: &HirExpression) {
            if !self.collecting {
                if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                    self.closure_depth += 1;
                }
                if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
                    && matches!(self.interner.resolve(*method), "length" | "longitudo")
                    && args.is_empty()
                    && matches!(receiver.kind, HirExpressionKind::Path(id) if self.aliases.contains(&id))
                {
                    self.allowed_paths.insert(receiver.id);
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
        fn mutation(&mut self, target: &HirExpression, append_field: Option<Symbol>) {
            if let Some(id) = root(target) {
                self.owner_mutations.entry(id).or_default().push((
                    self.order,
                    append_field,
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
                && root(init).is_some_and(|id| self.owner_roots.contains(&id))
                && (self.types.binds_by_sharing(ty)
                    || matches!(
                        crate::type_shape::type_from_id(ty, self.types),
                        Type::Struct(_)
                    ))
            {
                self.mutation(init, None);
                if let Some(id) = root(init)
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
                    if let HirExpressionKind::Path(id) = value.kind
                        && self.owner_roots.contains(&id)
                    {
                        self.owner_mutations
                            .entry(id)
                            .or_default()
                            .push((self.order, None, true));
                    }
                }
                HirExpressionKind::Call(_, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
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
                        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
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
                    } else if !matches!(name, "length" | "longitudo") {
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
                self.owner_mutations
                    .entry(id)
                    .or_default()
                    .push((self.order, None, true));
            }
            walk_expr(self, expr);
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
