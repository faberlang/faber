//! Storage-origin classifications and event-local source deaths derived from HIR.
//!
//! This module supplies facts, not borrow legality or target policy. The initializer visitor
//! classifies newly constructed aggregate storage; the typed walk tracks transfers into `own`
//! destinations and unused bindings at lexical scope ends in named functions, struct methods,
//! and the module entry. Region inference and capability queries consume these facts rather
//! than deriving their own storage-origin rules.
//!
//! Inputs are one module and, for source deaths, its populated `TypeTable`. Definition and HIR
//! IDs in the returned `AccessFactTable` belong to that module; type IDs must address the supplied
//! arena. The typeless entry point supplies initializer rows only. Neither entry point validates
//! HIR or types, and neither changes its inputs.
//!
//! Missing initializer rows mean `Unknown`, not a negative freshness proof. Death rows describe
//! particular transfer or block-end sites, never a binding that is dead everywhere. The flow walk
//! withholds rows in unknown branches and loops, unions observed uses across alternatives, and
//! delays freshness-only transfer candidates until later uses can no longer invalidate them.
//! This is a structural HIR walk, not a replacement for the CFG in `passes::borrow_region` or for
//! the access-mode checks in `passes::borrow`.
//!
//! Construction emits no diagnostics and performs no file or process I/O. Missing type information
//! withholds the corresponding proof; invalid arena IDs can panic through type-table accessors.
//! The semantic coordinator derives this table after HIR rewrites, lends it to region inference,
//! and carries it through `analyzed_application` for later consumers.

use crate::{AccessMarker, Type, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirCasuArm, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItemKind, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::Span;

/// Conservative storage-origin classification for a binding initializer.
///
/// Describes the outer aggregate's storage, not the aliasing of all values stored inside it.
/// It is a shape classification, not a type, allocation-layout, or borrow-legality proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessFact {
    /// The expression constructs aggregate storage at its evaluation site: an
    /// all-expression array, a struct, tuple, or `verte` literal with an entries list.
    /// Empty arrays and empty entries lists also qualify.
    /// A consumer may treat binding such an initializer as taking storage
    /// that no other place aliases.
    Fresh,
    /// No fresh-storage proof: paths, calls, conversions, arrays with spread
    /// or range elements, and every other shape. A missing row answers the
    /// same way, so `Unknown` means "no fact", never "provably not fresh".
    Unknown,
}

/// Why a source binding is known to be dead at a recorded site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeadSourceReason {
    /// An exclusive or fresh source was transferred into an `own` destination: a local
    /// own-bind, an argument flowing into an `own` parameter, or an
    /// assignment to an `own` place.
    OwnTransfer,
    /// An unused exclusive or fresh source reached a recorded lexical block end.
    ScopeEnd,
}

/// One event-local dead-source fact.
///
/// `source` and `source_span` identify the source binding. `site` is the HIR
/// identity of an own-transfer expression when one exists; scope-end facts use
/// `None` because a structural block end is a presentation anchor rather than
/// an expression node. `site_span` remains available for both query and future
/// diagnostics without making this provider emit any diagnostics today.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeadSourceFact {
    /// Source binding in the analyzed module's definition namespace, not a global death flag.
    pub source: DefId,
    /// Source anchor: a local's initializer when present, otherwise its declaration statement;
    /// parameters use their declaration span. Byte offsets belong to the analyzed source unit.
    pub source_span: Span,
    /// HIR identity of the own-transfer expression when one exists; scope-end
    /// facts use `None` because a structural block end is a presentation
    /// anchor rather than an expression node.
    pub site: Option<HirId>,
    /// Span of the death site: the transfer expression, or the block end for
    /// scope-end facts. Comparable against use-site spans to order events.
    pub site_span: Span,
    /// Which kind of death this event records.
    pub reason: DeadSourceReason,
}

/// Derived access facts indexed by expression and binding identity.
///
/// A binding initializer is recorded under its expression [`HirId`] and its
/// local [`DefId`]. Queries default to [`AccessFact::Unknown`] when an identity
/// has no row, so downstream consumers do not need to re-walk HIR to stay
/// conservative. Dead-source facts are kept as a separate, ordered event list
/// because branch-local death must not be widened into global death. Rows cover local
/// initializers, not every expression; an explicit `Unknown` row still contributes to the counts.
/// The default table has no rows or events and does not prove that a module was analyzed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AccessFactTable {
    by_expression: FxHashMap<HirId, AccessFact>,
    by_binding: FxHashMap<DefId, AccessFact>,
    dead_sources: Vec<DeadSourceFact>,
}

impl AccessFactTable {
    /// Return an initializer's fact, or `Unknown` for an unrecorded expression ID.
    ///
    /// Supply an ID from this table's HIR; numeric IDs from another module are not detected.
    #[must_use]
    pub fn expression(&self, id: HirId) -> AccessFact {
        self.by_expression
            .get(&id)
            .copied()
            .unwrap_or(AccessFact::Unknown)
    }

    /// Return a local initializer's fact, or `Unknown` for an uninitialized or absent binding.
    ///
    /// Supply a definition ID from the HIR used to derive this table.
    #[must_use]
    pub fn binding(&self, def_id: DefId) -> AccessFact {
        self.by_binding
            .get(&def_id)
            .copied()
            .unwrap_or(AccessFact::Unknown)
    }

    /// Return dead-source events in deterministic order: grouped by source
    /// `DefId`, then by death-site span, site id, and reason. Repeated runs
    /// over the same HIR produce an identical list.
    #[must_use]
    pub fn dead_sources(&self) -> &[DeadSourceFact] {
        &self.dead_sources
    }

    /// Return dead-source events for one source identity, in table order.
    ///
    /// Empty means no provable death event was recorded for this source —
    /// which, given the conservative recording rules, must be read as "not
    /// proven dead", never as "proven live".
    pub fn dead_sources_of(&self, source: DefId) -> impl Iterator<Item = &DeadSourceFact> {
        self.dead_sources
            .iter()
            .filter(move |fact| fact.source == source)
    }

    /// Number of expression-site rows.
    #[must_use]
    pub fn expression_count(&self) -> usize {
        self.by_expression.len()
    }

    /// Number of binding-site rows.
    #[must_use]
    pub fn binding_count(&self) -> usize {
        self.by_binding.len()
    }

    /// Number of dead-source events.
    #[must_use]
    pub fn dead_source_count(&self) -> usize {
        self.dead_sources.len()
    }

    fn record(&mut self, local: &HirLocal) {
        // One initializer, two keys: either the expression id or the local's
        // definition id answers the same fact, so consumers that hold only one
        // of the two identities never need a second walk.
        let Some(init) = &local.init else {
            return;
        };
        let fact = classify_initializer(init);
        self.by_expression.insert(init.id, fact);
        self.by_binding.insert(local.def_id, fact);
    }

    fn record_dead_source(&mut self, fact: DeadSourceFact) {
        // Idempotent insert: an identical event (same source, site, span, and
        // reason) is dropped rather than duplicated, and the whole list is
        // re-sorted so every insertion restores the deterministic order the
        // accessor documents. The sort key mirrors the fact's identity fields
        // plus a reason tiebreak so two facts at the same site stay stable.
        if !self.dead_sources.contains(&fact) {
            self.dead_sources.push(fact);
            self.dead_sources.sort_by_key(|candidate| {
                (
                    candidate.source.0,
                    candidate.site_span.start,
                    candidate.site_span.end,
                    candidate.site.map_or(0, |site| site.0),
                    match candidate.reason {
                        DeadSourceReason::OwnTransfer => 0_u8,
                        DeadSourceReason::ScopeEnd => 1_u8,
                    },
                )
            });
        }
    }
}

/// Derive target-neutral access facts from a HIR module without a type table.
///
/// Shape-only entry point: it produces storage-origin rows and no dead-source
/// events, because deciding a transfer or a scope-end death needs the access
/// markers and call signatures that only a populated [`TypeTable`] carries.
/// Callers holding typed HIR should use [`analyze_access_facts_with_types`]
/// so the region and capability consumers get the full table. Resolution and typechecking
/// are not required for this shape-only walk; HIR identities must still be module-local.
#[must_use]
pub fn analyze_access_facts(hir: &HirModule) -> AccessFactTable {
    analyze_access_facts_impl(hir, None)
}

/// Derive access facts from typed HIR and ownership facts.
///
/// No semantic diagnostic is emitted here. The dead-source analysis is
/// conservative at joins: transfer and scope-end facts are suppressed inside
/// unknown branches and loops, and a source is only recorded while its
/// tracked liveness state is live on the analyzed path. Read-only on both
/// inputs; the returned table is the only output. Supply the type arena used to typecheck
/// this HIR. Missing optional types can prevent transfer detection; an empty death list is
/// not proof that every source remains live. Scope-end facts also require a `HirBlock::end`
/// anchor, and parameters receive no synthetic scope-end event.
///
/// # Panics
///
/// Panics if a visited type ID is outside `types`; this function does not validate arena IDs.
#[must_use]
pub fn analyze_access_facts_with_types(hir: &HirModule, types: &TypeTable) -> AccessFactTable {
    analyze_access_facts_impl(hir, Some(types))
}

fn analyze_access_facts_impl(hir: &HirModule, types: Option<&TypeTable>) -> AccessFactTable {
    // Phase one is typeless: the collector only classifies initializer shapes.
    // Phase two needs the type table (access markers, call signatures) and is
    // skipped entirely by the typeless entry point.
    let mut facts = AccessFactTable::default();
    let mut collector = AccessFactCollector { facts: &mut facts };
    collector.visit_program(hir);

    let Some(types) = types else {
        return facts;
    };

    let mut analyzer = DeadSourceAnalyzer::new(types, &mut facts);
    analyzer.analyze_module(hir);
    facts
}

/// Standard recursive HIR visitor: only local initializers contribute storage-origin rows.
struct AccessFactCollector<'a> {
    facts: &'a mut AccessFactTable,
}

impl HirVisitor for AccessFactCollector<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        self.facts.record(local);
        walk_local(self, local);
    }
}

fn classify_initializer(expr: &HirExpression) -> AccessFact {
    // Only shapes that allocate all of their storage at this site are fresh:
    // an array qualifies only when every element is a plain expression; spread
    // and range construction are outside this proof. A `verte` literal qualifies
    // only when its entries list is present. Paths, calls, and conversions may alias a
    // pre-existing place, so they stay unknown.
    match &expr.kind {
        HirExpressionKind::Array(elements)
            if elements
                .iter()
                .all(|element| matches!(element, HirArrayElement::Expr(_))) =>
        {
            AccessFact::Fresh
        }
        HirExpressionKind::Struct(_, _)
        | HirExpressionKind::Tuple(_, _)
        | HirExpressionKind::Verte {
            entries: Some(_), ..
        } => AccessFact::Fresh,
        _ => AccessFact::Unknown,
    }
}

/// Flow state of one tracked binding inside the dead-source walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Liveness {
    /// Declared and not yet transferred or scope-ended.
    Live,
    /// Killed by a recorded or suppressed event; no further death fact may be
    /// recorded for it unless an assignment hands it a new value.
    Dead,
    /// Dead on some but not all paths of an unknown branch. Never treated as
    /// dead when recording facts — the join exists to withhold proof, not to
    /// widen it.
    MaybeDead,
}

/// Declaration facts remembered about one binding.
#[derive(Debug, Clone, Copy)]
struct BindingSite {
    /// Span reported as `source_span` on recorded facts.
    span: Span,
    /// The binding's type is an exclusive value (`own`/`copy` marker): any
    /// transfer into an own destination kills it.
    exclusive: bool,
    /// The initializer built fresh aggregate storage: transferable even
    /// without an exclusive marker, though only provisionally (see the
    /// pending-candidate mechanism).
    fresh: bool,
}

/// A death candidate whose proof is not yet complete: the source is fresh but
/// not marked exclusive, so the fact only holds if no later use appears.
#[derive(Debug, Clone, Copy)]
struct PendingDeadSource {
    fact: DeadSourceFact,
    valid: bool,
}

/// Per-body structural flow state; the shared output table and signature index survive resets.
///
/// This walk recognizes direct path transfers, not arbitrary equivalent expressions or
/// interprocedural aliases. Suppression at uncertain control flow avoids exporting local kills
/// as unconditional events; access legality remains the responsibility of other passes.
struct DeadSourceAnalyzer<'a> {
    /// Shared type table, read-only: access markers and call signatures.
    types: &'a TypeTable,
    /// Destination for completed facts.
    facts: &'a mut AccessFactTable,
    /// Current liveness per binding; the join lattice is above.
    states: FxHashMap<DefId, Liveness>,
    /// Declaration facts per binding, for span/exclusive/fresh queries.
    bindings: FxHashMap<DefId, BindingSite>,
    /// Every binding referenced by a path anywhere in the current function or
    /// entry block. Uses from both arms of a branch are unioned in, because a
    /// use on either path still invalidates a pending candidate.
    used: FxHashSet<DefId>,
    /// Fresh-but-unmarked candidates awaiting end-of-walk validation.
    pending_dead_sources: Vec<PendingDeadSource>,
    /// Stack of lexically nested block scopes; a scope-end fact fires for the
    /// innermost pop.
    scopes: Vec<Vec<DefId>>,
    /// Parameter signatures of HIR-declared functions, consulted only when a callee has no
    /// type ID. A present but non-function type does not fall back to this index.
    function_params: FxHashMap<DefId, Vec<radix_types::ParamType>>,
    /// Depth of conditional/iterative contexts. Facts are recorded only at
    /// depth zero; deeper contexts still update liveness for the join.
    branch_depth: usize,
}

impl<'a> DeadSourceAnalyzer<'a> {
    fn new(types: &'a TypeTable, facts: &'a mut AccessFactTable) -> Self {
        Self {
            types,
            facts,
            states: FxHashMap::default(),
            bindings: FxHashMap::default(),
            used: FxHashSet::default(),
            pending_dead_sources: Vec::new(),
            scopes: Vec::new(),
            function_params: FxHashMap::default(),
            branch_depth: 0,
        }
    }

    fn analyze_module(&mut self, hir: &HirModule) {
        // Two passes: index every signature first so a call to a function
        // declared later in the item list still sees its parameter modes, then
        // analyze each body independently.
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(function) => {
                    self.function_params
                        .insert(item.def_id, function_params(function));
                }
                HirItemKind::Struct(strukt) => {
                    for method in &strukt.methods {
                        self.function_params
                            .insert(method.def_id, function_params(&method.func));
                    }
                }
                _ => {}
            }
        }
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(function) => self.analyze_function(function),
                HirItemKind::Struct(strukt) => {
                    for method in &strukt.methods {
                        self.analyze_function(&method.func);
                    }
                }
                _ => {}
            }
        }
        if let Some(entry) = &hir.entry {
            self.reset_flow();
            self.visit_block(entry);
            self.finalize_pending_dead_sources();
        }
    }

    fn analyze_function(&mut self, function: &HirFunction) {
        // Each item is analyzed in isolation: no liveness crosses function
        // boundaries, so the flow state starts fresh here.
        self.reset_flow();
        let mut params = Vec::with_capacity(function.params.len());
        for param in &function.params {
            self.declare(
                param.def_id,
                param.span,
                self.types.is_exclusive_value(param.ty),
                false,
            );
            params.push(param.def_id);
        }
        if let Some(body) = &function.body {
            self.visit_block(body);
        }
        self.finalize_pending_dead_sources();
        // Parameters are function-scope roots. Their body block owns the
        // lexical locals, so no synthetic scope-end fact is needed here.
        for param in params {
            self.states.remove(&param);
            self.bindings.remove(&param);
        }
    }

    /// Isolate function/entry liveness without discarding module-wide signatures or output rows.
    fn reset_flow(&mut self) {
        self.states.clear();
        self.bindings.clear();
        self.used.clear();
        self.pending_dead_sources.clear();
        self.scopes.clear();
        self.branch_depth = 0;
    }

    /// Start a binding lifetime and attach locals, but not function parameters, to a block scope.
    fn declare(&mut self, def_id: DefId, span: Span, exclusive: bool, fresh: bool) {
        self.states.insert(def_id, Liveness::Live);
        self.bindings.insert(
            def_id,
            BindingSite {
                span,
                exclusive,
                fresh,
            },
        );
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(def_id);
        }
    }

    /// Accept only a whole-binding path; projections and computed values have no tracked root here.
    fn source_path(expr: &HirExpression) -> Option<DefId> {
        match expr.kind {
            HirExpressionKind::Path(def_id) => Some(def_id),
            _ => None,
        }
    }

    /// Whether `expr` is a path to a currently-live binding that a transfer
    /// may kill: either its binding or type marks it exclusive, or its
    /// initializer built fresh storage. Returns the source plus whether the
    /// exclusivity proof (not just freshness) held — that distinction decides
    /// whether a death fact is recorded immediately or held as pending.
    fn source_is_live_transferable(&self, expr: &HirExpression) -> Option<(DefId, bool)> {
        let source = Self::source_path(expr)?;
        let binding = self.bindings.get(&source);
        let exclusive = binding.is_some_and(|binding| binding.exclusive)
            || expr.ty.is_some_and(|ty| self.types.is_exclusive_value(ty));
        let fresh = binding.is_some_and(|binding| binding.fresh);
        let live = matches!(self.states.get(&source), Some(Liveness::Live));
        (live && (exclusive || fresh)).then_some((source, exclusive))
    }

    /// Prefer the tracked declaration anchor, retaining a source-expression fallback for callers.
    fn source_span(&self, source: DefId, fallback: Span) -> Span {
        self.bindings
            .get(&source)
            .map_or(fallback, |binding| binding.span)
    }

    fn record_transfer(&mut self, source_expr: &HirExpression, site: &HirExpression) {
        let Some((source, exclusive)) = self.source_is_live_transferable(source_expr) else {
            return;
        };
        // A prior path use may have retained an alias. Stay conservative and
        // do not turn a later own transfer into a storage-death fact.
        if self.used.contains(&source) {
            return;
        }
        self.states.insert(source, Liveness::Dead);
        if self.branch_depth != 0 {
            return;
        }
        let fact = DeadSourceFact {
            source,
            source_span: self.source_span(source, source_expr.span),
            site: Some(site.id),
            site_span: site.span,
            reason: DeadSourceReason::OwnTransfer,
        };
        if exclusive {
            self.facts.record_dead_source(fact);
        } else {
            // A fresh-but-unmarked source earns a death fact only when nothing
            // references it afterwards: hold the candidate until the whole
            // function or entry block has been walked, so a later path use can
            // still invalidate it instead of leaving a falsely optimistic
            // fact behind.
            self.pending_dead_sources
                .push(PendingDeadSource { fact, valid: true });
        }
    }

    fn finalize_pending_dead_sources(&mut self) {
        // Runs once per function or entry block after the whole body walk;
        // candidates invalidated by any later use were flagged in
        // `mark_path_used` and are dropped here.
        for pending in std::mem::take(&mut self.pending_dead_sources) {
            if pending.valid {
                self.facts.record_dead_source(pending.fact);
            }
        }
    }

    fn record_scope_end(&mut self, block: &HirBlock, scope: &[DefId]) {
        // A scope-end death is only provable outside conditional contexts:
        // the table carries no branch predicate with which a consumer could qualify the event.
        // Also require an authored block-end anchor rather than inventing a source location.
        let Some(end) = &block.end else {
            return;
        };
        if self.branch_depth != 0 {
            return;
        }
        // Only bindings that could transfer (exclusive or fresh), were never
        // referenced, and are still live on this path die at the block end.
        for &source in scope {
            let Some(binding) = self.bindings.get(&source).copied() else {
                continue;
            };
            if !(binding.exclusive || binding.fresh)
                || self.used.contains(&source)
                || !matches!(self.states.get(&source), Some(Liveness::Live))
            {
                continue;
            }
            self.facts.record_dead_source(DeadSourceFact {
                source,
                source_span: binding.span,
                site: None,
                site_span: end.span,
                reason: DeadSourceReason::ScopeEnd,
            });
            self.states.insert(source, Liveness::Dead);
        }
    }

    fn mark_path_used(&mut self, def_id: DefId) {
        // Any reference to the source — even one in the other arm of a branch
        // — retires every pending (freshness-only) candidate for it.
        self.used.insert(def_id);
        for pending in &mut self.pending_dead_sources {
            if pending.fact.source == def_id {
                pending.valid = false;
            }
        }
    }

    /// Parameter signature from a callee type, peeling at most one alias, or from the HIR
    /// declaration when the type ID is absent. Other present types return `None` rather than
    /// falling back to the declaration. `None` leaves arguments to the ordinary use walk.
    fn call_params(&self, callee: &HirExpression) -> Option<Vec<radix_types::ParamType>> {
        if let Some(ty) = callee.ty {
            return match self.types.get(ty) {
                Type::Func(sig) => Some(sig.params.clone()),
                Type::Alias(_, resolved) => match self.types.get(*resolved) {
                    Type::Func(sig) => Some(sig.params.clone()),
                    _ => None,
                },
                _ => None,
            };
        }
        match callee.kind {
            HirExpressionKind::Path(def_id) => self.function_params.get(&def_id).cloned(),
            _ => None,
        }
    }

    /// Whether a destination type is a `copy` acquisition. Duplicating a
    /// source does not kill it, so copy destinations are not transfers.
    fn destination_is_copy(&self, ty: Option<radix_types::TypeId>) -> bool {
        ty.and_then(|id| self.types.peel_access_marker(id).0) == Some(AccessMarker::Copy)
    }

    /// Whether a destination type is a declared `own` destination.
    fn destination_is_own(&self, ty: Option<radix_types::TypeId>) -> bool {
        ty.is_some_and(|id| self.types.is_own_view(id))
    }

    /// Merge two branch outcomes against the pre-branch baseline. Bindings
    /// missing from an arm fall back to their baseline state. Dead on both
    /// arms stays dead, live on both stays live, and any disagreement becomes
    /// `MaybeDead`, which no fact recording treats as dead.
    fn join_states(
        baseline: &FxHashMap<DefId, Liveness>,
        left: &FxHashMap<DefId, Liveness>,
        right: &FxHashMap<DefId, Liveness>,
    ) -> FxHashMap<DefId, Liveness> {
        let mut joined = baseline.clone();
        for (&def_id, &before) in baseline {
            let left = left.get(&def_id).copied().unwrap_or(before);
            let right = right.get(&def_id).copied().unwrap_or(before);
            let state = match (left, right) {
                (Liveness::Dead, Liveness::Dead) => Liveness::Dead,
                (Liveness::Live, Liveness::Live) => Liveness::Live,
                _ => Liveness::MaybeDead,
            };
            joined.insert(def_id, state);
        }
        joined
    }

    /// Run both arms of an unknown conditional (or a loop body against an
    /// empty else) over copies of the pre-branch state, then join them.
    /// Bindings revert to the baseline — an arm may declare locals that must
    /// not leak — while `used` unions both arms' uses, since a reference on
    /// either path still invalidates pending candidates. Fact recording stays
    /// suppressed via `branch_depth` for the duration.
    fn with_unknown_branch(
        &mut self,
        then_body: impl FnOnce(&mut Self),
        else_body: impl FnOnce(&mut Self),
    ) {
        let baseline_states = self.states.clone();
        let baseline_bindings = self.bindings.clone();
        let baseline_used = self.used.clone();
        self.branch_depth += 1;
        then_body(self);
        let then_states = self.states.clone();
        let then_used = self.used.clone();
        self.states.clone_from(&baseline_states);
        self.bindings = baseline_bindings.clone();
        self.used = baseline_used.clone();
        else_body(self);
        let else_states = self.states.clone();
        let else_used = self.used.clone();
        self.branch_depth = self.branch_depth.saturating_sub(1);
        self.states = Self::join_states(&baseline_states, &then_states, &else_states);
        self.bindings = baseline_bindings;
        self.used = baseline_used;
        self.used.extend(then_used);
        self.used.extend(else_used);
    }

    /// The value of a literal boolean condition, when the front end folded it.
    fn known_bool(expr: &HirExpression) -> Option<bool> {
        match expr.kind {
            HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(value)) => Some(value),
            _ => None,
        }
    }

    /// Prune literal boolean alternatives; otherwise suppress events while joining both arms.
    /// The optional handler is visited only by the unknown-condition arm of this implementation.
    fn visit_if(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&radix_hir::HirCape>,
        else_block: Option<&HirBlock>,
    ) {
        self.visit_expr(cond);
        // A literal condition collapses the branch: only the arm that can
        // execute is walked, matching the single path the program takes.
        match Self::known_bool(cond) {
            Some(true) => self.visit_block(then_block),
            Some(false) => {
                if let Some(else_block) = else_block {
                    self.visit_block(else_block);
                }
            }
            None => self.with_unknown_branch(
                |this| {
                    this.visit_block(then_block);
                    if let Some(catch) = then_catch {
                        this.visit_block(&catch.body);
                    }
                },
                |this| {
                    if let Some(else_block) = else_block {
                        this.visit_block(else_block);
                    }
                },
            ),
        }
    }
}

/// Translate one HIR function's parameter list into the semantic signature
/// shape used for own-destination argument detection, so callers without an
/// interned callee type see the parameter modes recorded on the declaration.
/// `axis` parameters are owned values in signature presentation only, so they
/// map to the owned mode; `de`/`in`/`ex` map onto the reference,
/// mutable-reference, and move modes.
fn function_params(function: &HirFunction) -> Vec<radix_types::ParamType> {
    function
        .params
        .iter()
        .map(|param| radix_types::ParamType {
            ty: param.ty,
            mode: match param.mode {
                radix_hir::HirParamMode::Owned | radix_hir::HirParamMode::Axis => {
                    radix_types::SemanticParamMode::Owned
                }
                radix_hir::HirParamMode::De => radix_types::SemanticParamMode::Ref,
                radix_hir::HirParamMode::In => radix_types::SemanticParamMode::MutRef,
                radix_hir::HirParamMode::Ex => radix_types::SemanticParamMode::Move,
            },
            optional: param.optional,
            sponte: param.sponte,
        })
        .collect()
}

impl HirVisitor for DeadSourceAnalyzer<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        // Each block owns one lexical scope; popping it is the scope-end
        // event when a structural `end` anchor exists. The walk is lexical: it does not stop
        // visiting later statements after a return or other control-flow transfer.
        self.scopes.push(Vec::new());
        for statement in &block.statements {
            self.visit_stmt(statement);
        }
        if let Some(expr) = &block.expr {
            self.visit_expr(expr);
        }
        let scope = self.scopes.pop().unwrap_or_default();
        self.record_scope_end(block, &scope);
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                let binding_span = local.init.as_ref().map_or(statement.span, |init| init.span);
                self.declare(
                    local.def_id,
                    binding_span,
                    local.ty.is_some_and(|ty| self.types.is_exclusive_value(ty)),
                    local.init.is_some() && self.facts.binding(local.def_id) == AccessFact::Fresh,
                );
                if let Some(init) = &local.init {
                    // An `own` (non-`copy`) destination bound to a live
                    // transferable path is a transfer that kills the source;
                    // every other initializer is an ordinary expression walk.
                    // `copy` duplicates the source, so it never kills.
                    if self.destination_is_own(local.ty) && !self.destination_is_copy(local.ty) {
                        if self.source_is_live_transferable(init).is_some() {
                            self.record_transfer(init, init);
                        } else {
                            self.visit_expr(init);
                        }
                    } else {
                        self.visit_expr(init);
                    }
                }
            }
            HirStatementKind::Redde(value) => {
                if let Some(value) = value {
                    self.visit_expr(value);
                }
            }
            HirStatementKind::Custodi(custodi) => {
                // Guard clauses run conditionally, so their bodies get the
                // unknown-branch treatment: state updates apply, facts do not.
                for clause in &custodi.clauses {
                    self.visit_expr(&clause.cond);
                    self.branch_depth += 1;
                    self.visit_block(&clause.body);
                    self.branch_depth = self.branch_depth.saturating_sub(1);
                }
            }
            _ => walk_stmt(self, statement),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.mark_path_used(*def_id),
            HirExpressionKind::Call(callee, _, args, _) => {
                self.visit_expr(callee);
                let params = self.call_params(callee);
                // The callee's signature decides per argument: one flowing
                // into an `own` (non-`copy`) parameter is a transfer that
                // kills its source, while its siblings are ordinary uses.
                for (index, arg) in args.iter().enumerate() {
                    let own_dest = params
                        .as_ref()
                        .and_then(|params| params.get(index))
                        .is_some_and(|param| {
                            self.destination_is_own(Some(param.ty))
                                && !self.destination_is_copy(Some(param.ty))
                        });
                    if own_dest && self.source_is_live_transferable(&arg.expr).is_some() {
                        self.record_transfer(&arg.expr, &arg.expr);
                    } else {
                        self.visit_expr(&arg.expr);
                    }
                }
            }
            HirExpressionKind::Assign(target, value) => {
                let target_root = Self::source_path(target);
                let own_target = self.destination_is_own(target.ty)
                    || target_root.is_some_and(|def_id| {
                        self.bindings
                            .get(&def_id)
                            .is_some_and(|binding| binding.exclusive)
                    });
                if own_target && !self.destination_is_copy(target.ty) {
                    // Assigning to an own place transfers the source when the
                    // value is a transferable path, and revives the target
                    // binding: it now holds a new value whose own lifetime
                    // starts here, so a later scope end can still record its
                    // death even if an earlier transfer had killed it.
                    if self.source_is_live_transferable(value).is_some() {
                        self.record_transfer(value, value);
                    } else {
                        self.visit_expr(value);
                    }
                    if let Some(target_root) = target_root {
                        self.states.insert(target_root, Liveness::Live);
                    }
                } else {
                    self.visit_expr(target);
                    self.visit_expr(value);
                }
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.visit_if(cond, then_block, then_catch.as_deref(), else_block.as_ref()),
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => self.visit_discerne(scrutinees, arms),
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block) => {
                // Model loops against an empty alternative to withhold unconditional events
                // from a possibly repeated body. This is a conservative structural join, not
                // an assertion that every loop can execute zero times. Plain blocks retain
                // the surrounding recording context.
                if matches!(expr.kind, HirExpressionKind::Loop(_)) {
                    self.with_unknown_branch(|this| this.visit_block(block), |_| {});
                } else {
                    self.visit_block(block);
                }
            }
            HirExpressionKind::Dum(cond, block) => {
                // `dum` has the same shape as a loop: condition first, body
                // possibly never taken.
                self.visit_expr(cond);
                self.with_unknown_branch(|this| this.visit_block(block), |_| {});
            }
            HirExpressionKind::Itera {
                iter, body: block, ..
            } => {
                // The iterated collection is a definite use; the body may not
                // run, so it joins as an unknown branch.
                self.visit_expr(iter);
                self.with_unknown_branch(|this| this.visit_block(block), |_| {});
            }
            HirExpressionKind::Handled { body, catch } => {
                // Either the protected body or the handler runs to completion;
                // treat them as the two arms of an unknown branch.
                self.with_unknown_branch(
                    |this| this.visit_block(body),
                    |this| this.visit_block(&catch.body),
                );
            }
            HirExpressionKind::Clausura(_, _, _, body) => {
                // A closure body may run zero or many times and in another
                // context: its state effects (transfers, scope ends inside
                // the body) are discarded, because a capture is not a
                // transfer here — but the paths it references remain uses.
                let baseline_states = self.states.clone();
                let baseline_bindings = self.bindings.clone();
                let baseline_used = self.used.clone();
                self.branch_depth += 1;
                self.visit_expr(body);
                self.branch_depth = self.branch_depth.saturating_sub(1);
                let closure_used = self.used.clone();
                self.states = baseline_states;
                self.bindings = baseline_bindings;
                // Captured paths are uses even though closure execution is
                // deferred; keep scope-end facts conservative.
                self.used = baseline_used;
                self.used.extend(closure_used);
            }
            _ => walk_expr(self, expr),
        }
    }
}

impl DeadSourceAnalyzer<'_> {
    /// Match analysis: every arm is walked from a copy of the pre-match
    /// state (bindings declared in one arm must not leak into another), each
    /// as a suppressed branch, and the per-binding outcomes join like a
    /// conditional — dead on all arms stays dead, otherwise live or
    /// maybe-dead. A match with no arms keeps the baseline state.
    fn visit_discerne(&mut self, scrutinees: &[HirExpression], arms: &[HirCasuArm]) {
        for scrutinee in scrutinees {
            self.visit_expr(scrutinee);
        }
        let baseline = self.states.clone();
        let bindings = self.bindings.clone();
        let used = self.used.clone();
        let mut branch_states = Vec::new();
        let mut branch_used = Vec::new();
        for arm in arms {
            self.states = baseline.clone();
            self.bindings = bindings.clone();
            self.used = used.clone();
            self.branch_depth += 1;
            self.visit_expr(&arm.body);
            self.branch_depth = self.branch_depth.saturating_sub(1);
            branch_states.push(self.states.clone());
            branch_used.push(self.used.clone());
        }
        if let Some(first) = branch_states.first() {
            let mut joined = baseline.clone();
            for (&def_id, &before) in &baseline {
                let mut state = first.get(&def_id).copied().unwrap_or(before);
                for states in branch_states.iter().skip(1) {
                    let next = states.get(&def_id).copied().unwrap_or(before);
                    state = match (state, next) {
                        (Liveness::Dead, Liveness::Dead) => Liveness::Dead,
                        (Liveness::Live, Liveness::Live) => Liveness::Live,
                        _ => Liveness::MaybeDead,
                    };
                }
                joined.insert(def_id, state);
            }
            self.states = joined;
        } else {
            self.states = baseline;
        }
        self.bindings = bindings;
        self.used = used;
        for branch in branch_used {
            self.used.extend(branch);
        }
    }
}
