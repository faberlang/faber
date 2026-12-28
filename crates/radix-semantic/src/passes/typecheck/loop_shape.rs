//! Reject known shape/order-changing mutations on collections being iterated.
//!
//! Single-source and lockstep iteration checking register active iteration roots
//! while `control.rs` checks the body. Intrinsic call checking supplies a
//! normalized receiver place and its resolved registry entry; matching uses
//! definition identity, tracked direct local alias groups, and canonical
//! intrinsic names, not the source locale's spelling.
//!
//! The rule covers:
//! - Shape/order-changing intrinsic methods on lists (including `insert` and
//!   `swap`), sets, maps, queues, and stacks (ledgers normalize to maps).
//! - Sink-into statements (`target ⇇ item`) targeting an iterated collection.
//! - Potentially growing map/ledger bracket stores (`m[k] ← v`, `m[k] ↤ v`),
//!   while preserving proven existing-key updates using the loop's own
//!   immutable key binder (`for from m at [k]`, `for ref m let k`) and
//!   in-place list element writes (`xs[i] ← v`).
//! - Direct local aliases (`let`/`mut`/`ref` bindings initialized or assigned
//!   from another local or parameter), excluding independent `copy`/`own`
//!   acquisitions and reflecting reassignments.
//!
//! The rule remains intra-procedural: it does not follow object fields or
//! mutations performed inside called functions. Nested loops retain outer
//! registrations; normal return restores their depth. Refusals append
//! operand-type diagnostics and do not rewrite HIR or stop body checking.

use super::TypeChecker;
use crate::passes::normal_exit::{ExitAnalysis, Exits};
use crate::{SemanticErrorKind, Type, TypeId};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirId,
    HirNonNullKind, HirStatement, HirStatementKind,
};
use radix_intrinsics::{IntrinsicId, IntrinsicReceiver, MethodIntrinsic};
use radix_lexer::Span;

/// Stable storage identity for direct local alias tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum LoopAliasGroup {
    /// Original storage of a declared local or parameter.
    Def(DefId),
    /// Fresh storage minted when a mutable local is rebound to a non-alias value.
    Fresh(u32),
}

/// One active iteration root registered by an enclosing `for` loop.
#[derive(Clone, Debug)]
pub(crate) struct ActiveLoopRoot {
    /// Binding named in the `for` source (reported as `{binding}` in `E1192`).
    pub(crate) source_def: DefId,
    /// Storage groups the source may alias at loop entry.
    pub(crate) groups: Vec<LoopAliasGroup>,
    /// Immutable key binder(s) proven to exist in this map/ledger for the
    /// current iteration (`for from m at [k]`, `for ref m let k`), or empty.
    pub(crate) proven_map_key: Vec<DefId>,
}

/// Canonical intrinsic receiver/name pairs forbidden on active iteration roots.
///
/// This is a conservative method-level rule: map insertion is included even if a
/// particular call only replaces a value. Matching the receiver kind as well as
/// the name avoids rejecting unrelated methods with the same spelling.
const SHAPE_CHANGING_METHODS: &[(IntrinsicReceiver, IntrinsicId)] = &[
    // list: append (appende and its sink twin immerge), extend, insert, swap,
    // remove first/last, in-place reverse, in-place sort.
    (IntrinsicReceiver::List, IntrinsicId::Append),
    (IntrinsicReceiver::List, IntrinsicId::Sink),
    (IntrinsicReceiver::List, IntrinsicId::Extend),
    (IntrinsicReceiver::List, IntrinsicId::Insere),
    (IntrinsicReceiver::List, IntrinsicId::Commuta),
    (IntrinsicReceiver::List, IntrinsicId::RemoveFirst),
    (IntrinsicReceiver::List, IntrinsicId::RemoveLast),
    (IntrinsicReceiver::List, IntrinsicId::Reverse),
    (IntrinsicReceiver::List, IntrinsicId::Sort),
    // copia: add (adde and its sink twin immerge), remove.
    (IntrinsicReceiver::Set, IntrinsicId::Add),
    (IntrinsicReceiver::Set, IntrinsicId::Sink),
    (IntrinsicReceiver::Set, IntrinsicId::Delete),
    // tabula: put (even when it would only update), delete.
    (IntrinsicReceiver::Map, IntrinsicId::Put),
    (IntrinsicReceiver::Map, IntrinsicId::Delete),
    // queue: append, remove first.
    (IntrinsicReceiver::Queue, IntrinsicId::Append),
    (IntrinsicReceiver::Queue, IntrinsicId::RemoveFirst),
    // stack: append, remove last.
    (IntrinsicReceiver::Stack, IntrinsicId::Append),
    (IntrinsicReceiver::Stack, IntrinsicId::RemoveLast),
];

/// Test an already resolved intrinsic against the explicit shape/order table.
fn changes_shape(entry: &MethodIntrinsic) -> bool {
    SHAPE_CHANGING_METHODS.iter().any(|(receiver, name)| {
        *receiver == entry.receiver
            && Some(*name) == IntrinsicId::from_canonical_key(entry.faber_name)
    })
}

/// Extract a bare resolved path, also accepting the value non-null assertion wrapper.
fn iterated_def(source: &HirExpression) -> Option<DefId> {
    match &TypeChecker::method_receiver_place(source).kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    }
}

/// Extract a direct local/parameter alias source, peeling transparent wrappers.
///
/// `copy` and `own` markers produce independent storage (or a move), so they
/// deliberately return `None`.
pub(super) fn direct_alias_source(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::NonNull(inner, HirNonNullKind::Value)
        | HirExpressionKind::Deref(inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Ascribe {
            source: inner,
            entries: None,
            ..
        } => direct_alias_source(inner),
        HirExpressionKind::Marked {
            marker: HirArgMarker::Ref | HirArgMarker::Mut,
            expr: inner,
        } => direct_alias_source(inner),
        HirExpressionKind::Marked { .. } => None,
        _ => None,
    }
}

/// Peel transparent value wrappers around a map bracket index expression.
fn unwrap_key_expr(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value)
            | HirExpressionKind::Ascribe {
                source: inner,
                entries: None,
                ..
            } => expr = inner,
            _ => return expr,
        }
    }
}

/// Unwrap transparent value wrappers around a map bracket index key.
fn key_path_def(expr: &HirExpression) -> Option<DefId> {
    match &unwrap_key_expr(expr).kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    }
}

/// Check whether `index` matches the immutable key binder(s) of a map loop.
///
/// `check_lvalue` rewrites composite-key bracket arrays `m[[k1, k2]]` (and the
/// one-part form `m[[k]]`) into `HirExpressionKind::Tuple(items, _)` before
/// `check_loop_shape_map_store` runs, so both `Tuple` and `Array` forms are
/// matched against `proven`.
fn index_matches_proven_key(index: &HirExpression, proven: &[DefId]) -> bool {
    if proven.is_empty() {
        return false;
    }
    let index = unwrap_key_expr(index);
    match &index.kind {
        HirExpressionKind::Tuple(items, _) if items.len() == proven.len() => items
            .iter()
            .zip(proven)
            .all(|(item, expected)| key_path_def(item) == Some(*expected)),
        HirExpressionKind::Array(elements) if elements.len() == proven.len() => {
            elements.iter().zip(proven).all(|(element, expected)| {
                matches!(element, HirArrayElement::Expr(expr) if key_path_def(expr) == Some(*expected))
            })
        }
        _ => matches!(proven, [single] if key_path_def(index) == Some(*single)),
    }
}

/// Look up the alias group set for `def_id` inside an explicit alias map.
fn groups_in(map: &FxHashMap<DefId, Vec<LoopAliasGroup>>, def_id: DefId) -> Vec<LoopAliasGroup> {
    map.get(&def_id)
        .cloned()
        .unwrap_or_else(|| vec![LoopAliasGroup::Def(def_id)])
}

/// Merge `src` groups into `dst`, keeping `dst` deduplicated.
/// Returns `true` if any new group was added.
fn union_groups(dst: &mut Vec<LoopAliasGroup>, src: &[LoopAliasGroup]) -> bool {
    let mut changed = false;
    for group in src {
        if !dst.contains(group) {
            dst.push(*group);
            changed = true;
        }
    }
    changed
}

/// Join two may-alias maps across diverging control-flow edges.
pub(super) fn join_loop_aliases(
    left: &FxHashMap<DefId, Vec<LoopAliasGroup>>,
    right: &FxHashMap<DefId, Vec<LoopAliasGroup>>,
) -> FxHashMap<DefId, Vec<LoopAliasGroup>> {
    if left.is_empty() && right.is_empty() {
        return FxHashMap::default();
    }
    let mut joined = FxHashMap::default();
    for &def_id in left.keys().chain(right.keys()) {
        if joined.contains_key(&def_id) {
            continue;
        }
        let mut groups = groups_in(left, def_id);
        let other = groups_in(right, def_id);
        union_groups(&mut groups, &other);
        joined.insert(def_id, groups);
    }
    joined
}

/// Transfer sites are computed before checking, while snapshots are captured at
/// the actual transfer, not at the containing match's normal join.
pub(crate) struct LoopAliasExits {
    owner: Option<HirId>,
    sites: FxHashSet<HirId>,
    aliases: Option<FxHashMap<DefId, Vec<LoopAliasGroup>>>,
    entry: FxHashMap<DefId, Vec<LoopAliasGroup>>,
}

fn loop_transfer_sites(
    block: &HirBlock,
    exits: &crate::passes::normal_exit::ExitAnalysis<'_>,
) -> FxHashSet<HirId> {
    struct Finder<'a, 'b> {
        exits: &'a crate::passes::normal_exit::ExitAnalysis<'b>,
        sites: FxHashSet<HirId>,
        scope_depth: usize,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_block(&mut self, block: &HirBlock) {
            let scope = block.breakable.is_some();
            self.scope_depth += usize::from(scope);
            let mut reachable = true;
            for stmt in &block.statements {
                if !reachable {
                    break;
                }
                self.visit_stmt(stmt);
                reachable = self
                    .exits
                    .stmt(stmt)
                    .has(crate::passes::normal_exit::Exits::NORMAL);
            }
            if reachable && let Some(expr) = &block.expr {
                self.visit_expr(expr);
            }
            self.scope_depth -= usize::from(scope);
        }
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            match stmt.kind {
                HirStatementKind::Break(_) if self.scope_depth == 0 => {
                    self.sites.insert(stmt.id);
                }
                HirStatementKind::Continue(_) => {
                    self.sites.insert(stmt.id);
                }
                _ => radix_hir::visit::walk_stmt(self, stmt),
            }
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Closure(..) => {}
                HirExpressionKind::For { iter: head, .. }
                | HirExpressionKind::ForFields { source: head, .. }
                | HirExpressionKind::CarriedReduction { init: head, .. }
                | HirExpressionKind::CarriedReduce { init: head, .. }
                | HirExpressionKind::Sort { source: head, .. } => self.visit_expr(head),
                HirExpressionKind::ForLockstep { sources, .. }
                | HirExpressionKind::ForRange {
                    ranges: sources, ..
                } => {
                    for source in sources {
                        self.visit_expr(source);
                    }
                }
                HirExpressionKind::MapFields {
                    source, additional, ..
                } => {
                    self.visit_expr(source);
                    for (extra, _, _) in additional {
                        self.visit_expr(extra);
                    }
                }
                HirExpressionKind::Reduction {
                    source, lockstep, ..
                } => {
                    self.visit_expr(source);
                    for clause in lockstep {
                        self.visit_expr(&clause.source);
                    }
                }
                HirExpressionKind::Scan { source, group, .. } => {
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut finder = Finder {
        exits,
        sites: FxHashSet::default(),
        scope_depth: 0,
    };
    finder.visit_block(block);
    finder.sites
}

/// Collect direct-alias assignments that may reach a loop backedge.
/// Diverging arms cannot seed later iterations. Nested loops and breakable
/// scopes are kept conservative because they consume their own breaks.
fn collect_body_alias_assignments(
    block: &HirBlock,
    exits: ExitAnalysis<'_>,
) -> Vec<(DefId, DefId)> {
    struct Collector<'a> {
        edges: Vec<(DefId, DefId)>,
        exits: ExitAnalysis<'a>,
        nested: usize,
    }

    impl HirVisitor for Collector<'_> {
        fn visit_block(&mut self, block: &HirBlock) {
            let scope = block.breakable.is_some();
            if self.nested == 0 && !scope {
                let exits = self.exits.block(block);
                // An error may be handled outside this block and then reach
                // the backedge; only discard paths that cannot be resumed.
                if !exits.has(Exits::NORMAL)
                    && !exits.has(Exits::CONTINUE)
                    && !exits.has_any_targeted_continue()
                    && !exits.has(Exits::ERROR)
                {
                    return;
                }
            }
            self.nested += usize::from(scope);
            radix_hir::visit::walk_block(self, block);
            self.nested -= usize::from(scope);
        }

        fn visit_casu_arm(&mut self, arm: &radix_hir::HirMatchArm) {
            // Only discard arms proven to return exclusively; other exits may
            // reach this loop backedge (including through enclosing handlers).
            let exits = self.exits.expr(&arm.body);
            if exits.has(Exits::RETURN)
                && !exits.has(
                    Exits::NORMAL
                        .or(Exits::CONTINUE)
                        .or(Exits::BREAK)
                        .or(Exits::ERROR)
                        .or(Exits::REDUCE)
                        .or(Exits::LANE),
                )
            {
                return;
            }
            radix_hir::visit::walk_casu_arm(self, arm);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Closure { .. }) {
                return;
            }
            if let HirExpressionKind::Assign(target, value) = &expr.kind
                && let HirExpressionKind::Path(lhs) = &target.kind
                && let Some(rhs) = direct_alias_source(value)
            {
                self.edges.push((*lhs, rhs));
            }
            let nested = matches!(
                expr.kind,
                HirExpressionKind::For { .. }
                    | HirExpressionKind::ForFields { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::CarriedReduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Sort { .. }
                    | HirExpressionKind::MapFields { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::Scan { .. }
            );
            self.nested += usize::from(nested);
            walk_expr(self, expr);
            self.nested -= usize::from(nested);
        }
    }

    let mut collector = Collector {
        edges: Vec::new(),
        exits,
        nested: 0,
    };
    collector.visit_block(block);
    collector.edges
}

impl TypeChecker<'_> {
    pub(super) fn begin_loop_alias_exits(&mut self, block: &HirBlock) {
        let sites = loop_transfer_sites(block, &self.exit_analysis());
        let owner = self.current_control_owner();
        self.loop_facts.loop_alias_exits.push(LoopAliasExits {
            owner,
            sites,
            aliases: None,
            entry: self.loop_facts.loop_aliases.clone(),
        });
    }

    pub(super) fn record_loop_alias_exit(&mut self, stmt: &HirStatement) {
        let target_owner = match &stmt.kind {
            HirStatementKind::Break(Some(target)) | HirStatementKind::Continue(Some(target)) => {
                match target.target_id {
                    Some(id) => Some(crate::passes::normal_exit::control_target_owner(id)),
                    None => return,
                }
            }
            _ => None,
        };
        let frame = if let Some(owner) = target_owner {
            self.loop_facts
                .loop_alias_exits
                .iter_mut()
                .rev()
                .find(|frame| frame.owner == Some(owner))
        } else {
            self.loop_facts
                .loop_alias_exits
                .last_mut()
                .filter(|frame| frame.sites.contains(&stmt.id))
        };
        let Some(frame) = frame else {
            return;
        };
        frame.aliases = Some(match frame.aliases.take() {
            Some(previous) => join_loop_aliases(&previous, &self.loop_facts.loop_aliases),
            None => self.loop_facts.loop_aliases.clone(),
        });
    }

    pub(super) fn end_loop_alias_exits(&mut self, block: &HirBlock) {
        let Some(frame) = self.loop_facts.loop_alias_exits.pop() else {
            return;
        };
        let exits = self.exit_analysis();
        let mut normal = true;
        for stmt in &block.statements {
            normal &= exits
                .stmt(stmt)
                .has(crate::passes::normal_exit::Exits::NORMAL);
        }
        if normal && let Some(expr) = &block.expr {
            normal = exits
                .expr(expr)
                .has(crate::passes::normal_exit::Exits::NORMAL);
        }
        if !normal {
            self.loop_facts.loop_aliases = frame.entry;
        }
        if let Some(aliases) = frame.aliases {
            self.loop_facts.loop_aliases =
                join_loop_aliases(&self.loop_facts.loop_aliases, &aliases);
        }
    }

    /// Return the current may-alias storage groups for `def_id`.
    fn loop_alias_groups(&self, def_id: DefId) -> Vec<LoopAliasGroup> {
        groups_in(&self.loop_facts.loop_aliases, def_id)
    }

    /// Mint a fresh storage identity for a non-aliasing reassignment.
    fn fresh_loop_alias_group(&mut self) -> LoopAliasGroup {
        let id = self.loop_facts.next_loop_alias_group;
        self.loop_facts.next_loop_alias_group = id.saturating_add(1);
        LoopAliasGroup::Fresh(id)
    }

    /// Record a local's current storage identity for direct-alias tracking.
    ///
    /// A fresh acquisition must replace stale may-alias facts for this binding:
    /// loop-body locals are re-created on every iteration, while back-edge
    /// pre-seeding can conservatively associate their names with a prior
    /// iteration's storage.
    pub(super) fn record_loop_local_alias(
        &mut self,
        def_id: DefId,
        slot_ty: TypeId,
        alias_source: Option<DefId>,
    ) {
        let resolved = self.resolve_inferred_type(slot_ty);
        let independent = self.types.is_copy_view(resolved)
            || self.types.is_own_view(resolved)
            || alias_source.is_none();
        let groups = match (independent, alias_source) {
            (false, Some(source_def)) => self.loop_alias_groups(source_def),
            (true, _) | (false, None) => vec![self.fresh_loop_alias_group()],
        };
        self.loop_facts.loop_aliases.insert(def_id, groups);
    }

    /// Update direct local aliasing after a bare binding assignment `target ← value`.
    ///
    /// A plain `b ← a` always aliases `a` even if `b` was initially declared
    /// with `← copy ...`; only an assignment-site `← copy` / `← own` marker on
    /// `value` (which yields `alias_source == None`) breaks aliasing.
    pub(super) fn update_loop_assigned_alias(
        &mut self,
        target: &HirExpression,
        alias_source: Option<DefId>,
    ) {
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return;
        };
        if let Some(source_def) = alias_source {
            let groups = self.loop_alias_groups(source_def);
            self.loop_facts.loop_aliases.insert(*def_id, groups);
        } else {
            let fresh = self.fresh_loop_alias_group();
            self.loop_facts.loop_aliases.insert(*def_id, vec![fresh]);
        }
    }

    /// Invalidate direct local aliasing on a bare binding conversion-assignment (`target ↤ source`).
    pub(super) fn invalidate_loop_alias_binding(&mut self, target: &HirExpression) {
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return;
        };
        let fresh = self.fresh_loop_alias_group();
        self.loop_facts.loop_aliases.insert(*def_id, vec![fresh]);
    }

    /// Pre-seed back-edge alias assignments inside `block` before checking the body,
    /// so an alias established later in the loop body is visible to earlier iterations.
    fn preseed_loop_body_aliases(&mut self, block: &HirBlock) {
        let edges = collect_body_alias_assignments(block, self.exit_analysis());
        if edges.is_empty() {
            return;
        }
        loop {
            let mut changed = false;
            for &(lhs, rhs) in &edges {
                let rhs_groups = self.loop_alias_groups(rhs);
                let mut lhs_groups = self.loop_alias_groups(lhs);
                if union_groups(&mut lhs_groups, &rhs_groups) {
                    self.loop_facts.loop_aliases.insert(lhs, lhs_groups);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Check a loop body with visible source paths registered as iteration roots.
    ///
    /// Sources must already be checked HIR; they are inspected, not evaluated or
    /// typechecked here. Non-path sources are ignored. The saved vector depth
    /// preserves outer-loop roots, including duplicates, and is restored after
    /// `check_loop_block` returns.
    pub(super) fn check_loop_block_over<'s>(
        &mut self,
        sources: impl IntoIterator<Item = &'s HirExpression>,
        block: &mut HirBlock,
    ) {
        self.check_loop_block_guarded_over(sources, 0, None, None, block);
    }

    /// Check a loop body with optional first-class termination (`while` / `until`) and `if`
    /// guards while visible source paths are registered as iteration roots.
    pub(super) fn check_loop_block_guarded_over<'s>(
        &mut self,
        sources: impl IntoIterator<Item = &'s HirExpression>,
        guard_prelude_len: usize,
        guard: Option<&mut radix_hir::HirLoopGuard>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
    ) {
        let roots: Vec<ActiveLoopRoot> = sources
            .into_iter()
            .filter_map(iterated_def)
            .map(|source_def| ActiveLoopRoot {
                source_def,
                groups: self.loop_alias_groups(source_def),
                proven_map_key: Vec::new(),
            })
            .collect();
        self.check_loop_block_with_roots(roots, guard_prelude_len, guard, filter, block);
    }

    /// Check a single-source loop body, carrying any immutable map key binder(s)
    /// proven to exist in that source for the current iteration.
    pub(super) fn check_loop_block_guarded_over_with_map_key(
        &mut self,
        source: &HirExpression,
        proven_map_key: Vec<DefId>,
        guard_prelude_len: usize,
        guard: Option<&mut radix_hir::HirLoopGuard>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
    ) {
        let roots = iterated_def(source)
            .map(|source_def| ActiveLoopRoot {
                source_def,
                groups: self.loop_alias_groups(source_def),
                proven_map_key,
            })
            .into_iter()
            .collect();
        self.check_loop_block_with_roots(roots, guard_prelude_len, guard, filter, block);
    }

    /// Register `roots`, pre-seed back-edge aliases, check the loop body, and
    /// join post-loop alias state with pre-loop state.
    fn check_loop_block_with_roots(
        &mut self,
        roots: Vec<ActiveLoopRoot>,
        guard_prelude_len: usize,
        guard: Option<&mut radix_hir::HirLoopGuard>,
        filter: Option<&mut HirExpression>,
        block: &mut HirBlock,
    ) {
        let depth = self.loop_facts.loop_iterated.len();
        self.loop_facts.loop_iterated.extend(roots);
        let pre_loop_aliases = self.loop_facts.loop_aliases.clone();
        self.begin_loop_alias_exits(block);
        self.preseed_loop_body_aliases(block);
        self.check_loop_block_guarded(guard_prelude_len, guard, filter, block);
        self.end_loop_alias_exits(block);
        self.loop_facts.loop_aliases =
            join_loop_aliases(&pre_loop_aliases, &self.loop_facts.loop_aliases);
        self.loop_facts.loop_iterated.truncate(depth);
    }

    /// Find the first active iteration root whose storage overlaps `def_id`.
    fn matching_loop_root(&self, def_id: DefId) -> Option<DefId> {
        if self.loop_facts.loop_iterated.is_empty() {
            return None;
        }
        let target_groups = self.loop_alias_groups(def_id);
        self.loop_facts
            .loop_iterated
            .iter()
            .find(|root| {
                root.groups
                    .iter()
                    .any(|group| target_groups.contains(group))
            })
            .map(|root| root.source_def)
    }

    /// Emit `E1192` naming the active iterated `source_def` and offending `method`.
    fn emit_loop_shape_error(&mut self, source_def: DefId, method: &str, span: Span) {
        let binding = self
            .binding_names
            .get(&source_def)
            .or_else(|| {
                self.resolver
                    .get_symbol(source_def)
                    .map(|symbol| &symbol.name)
            })
            .and_then(|symbol| self.interner.map(|interner| interner.resolve(*symbol)))
            .unwrap_or("value")
            .to_owned();
        self.error_id_with_args(
            SemanticErrorKind::OperandTypesInvalid,
            radix_diagnostics::DiagnosticId::LoopCollectionShapeChange,
            span,
            &[("binding", binding), ("method", method.to_owned())],
        );
    }

    /// Diagnose a forbidden intrinsic on a registered iteration root or its alias.
    pub(super) fn check_loop_shape_method(
        &mut self,
        place: &HirExpression,
        entry: &MethodIntrinsic,
        method: &str,
        span: Span,
    ) {
        let HirExpressionKind::Path(def_id) = &place.kind else {
            return;
        };
        if !changes_shape(entry) {
            return;
        }
        if let Some(source_def) = self.matching_loop_root(*def_id) {
            self.emit_loop_shape_error(source_def, method, span);
        }
    }

    /// Diagnose a sink-into write (`sink ⇇ item`) targeting an active iteration root or its alias.
    pub(super) fn check_loop_shape_sink(&mut self, sink: &HirExpression, span: Span) {
        let HirExpressionKind::Path(def_id) = &TypeChecker::method_receiver_place(sink).kind else {
            return;
        };
        if let Some(source_def) = self.matching_loop_root(*def_id) {
            self.emit_loop_shape_error(source_def, "sink", span);
        }
    }

    /// Whether `index` is proven to name an existing key of `root` by some active
    /// loop over the same map/ledger storage.
    fn is_proven_existing_map_key(&self, index: &HirExpression, root: &ActiveLoopRoot) -> bool {
        self.loop_facts.loop_iterated.iter().any(|witness| {
            !witness.proven_map_key.is_empty()
                && witness.groups == root.groups
                && (witness.groups.len() == 1 || witness.source_def == root.source_def)
                && index_matches_proven_key(index, &witness.proven_map_key)
        })
    }

    /// Diagnose a potentially growing map/ledger bracket store (`m[k] ← v` / `m[k] ↤ v`)
    /// inside a loop iterating `m` or a tracked direct local alias of `m`.
    ///
    /// List element writes (`xs[i] ← v`) do not change shape and are never rejected.
    /// Map bracket stores using the loop's own immutable key binder (`m[k] ← v` in
    /// `for from m at [k]` or `for ref m let k`) are proven existing-key updates
    /// and remain allowed.
    pub(super) fn check_loop_shape_map_store(
        &mut self,
        target: &HirExpression,
        span: Span,
        op_label: &str,
    ) {
        if self.loop_facts.loop_iterated.is_empty() {
            return;
        }
        let HirExpressionKind::Index(object, index) = &target.kind else {
            return;
        };
        let Some(object_ty) = object.ty else {
            return;
        };
        let resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(object_ty))
            .1;
        if !matches!(self.types.get(resolved), Type::Map(..) | Type::Ledger(..)) {
            return;
        }
        let HirExpressionKind::Path(def_id) = &TypeChecker::method_receiver_place(object).kind
        else {
            return;
        };
        let target_groups = self.loop_alias_groups(*def_id);
        let offending_source = self
            .loop_facts
            .loop_iterated
            .iter()
            .find(|root| {
                root.groups
                    .iter()
                    .any(|group| target_groups.contains(group))
                    && !self.is_proven_existing_map_key(index, root)
            })
            .map(|root| root.source_def);
        if let Some(source_def) = offending_source {
            self.emit_loop_shape_error(source_def, op_label, span);
        }
    }
}
