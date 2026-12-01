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
    DefId, HirArrayElement, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction,
    HirGuard, HirId, HirItemKind, HirLocal, HirMatchArm, HirModule, HirStatement, HirStatementKind,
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
        | HirExpressionKind::Ascribe {
            entries: Some(_), ..
        } => AccessFact::Fresh,
        _ => AccessFact::Unknown,
    }
}

/// Flow state of one tracked binding inside the dead-source walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

impl Liveness {
    /// Conservative join across control-flow alternatives.
    ///
    /// Dead on both arms stays dead, live on both stays live, and any
    /// disagreement becomes `MaybeDead`, which withholds death facts.
    const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Dead, Self::Dead) => Self::Dead,
            (Self::Live, Self::Live) => Self::Live,
            (Self::Live, Self::Dead | Self::MaybeDead)
            | (Self::Dead, Self::Live | Self::MaybeDead)
            | (Self::MaybeDead, Self::Live | Self::Dead | Self::MaybeDead) => Self::MaybeDead,
        }
    }
}

/// Declaration facts remembered about one binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// Origin of a tracked binding in [`DeadSourceFlow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingOrigin {
    /// Binding declared in the analyzed body (parameter or local).
    Declared(BindingSite),
    /// External binding revived by an `own` assignment without an in-body
    /// declaration; retains no local [`BindingSite`] metadata.
    RevivedExternal,
}

/// Combined liveness and declaration origin for one tracked binding.
///
/// Storing both together keeps liveness and binding metadata in one table so
/// they cannot drift out of sync across declarations, joins, and removals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrackedBinding {
    liveness: Liveness,
    origin: BindingOrigin,
}

impl TrackedBinding {
    const fn declared(span: Span, exclusive: bool, fresh: bool) -> Self {
        Self {
            liveness: Liveness::Live,
            origin: BindingOrigin::Declared(BindingSite {
                span,
                exclusive,
                fresh,
            }),
        }
    }

    const fn revived_external() -> Self {
        Self {
            liveness: Liveness::Live,
            origin: BindingOrigin::RevivedExternal,
        }
    }

    const fn binding_site(self) -> Option<BindingSite> {
        match self.origin {
            BindingOrigin::Declared(site) => Some(site),
            BindingOrigin::RevivedExternal => None,
        }
    }

    const fn is_declared_exclusive(self) -> bool {
        match self.origin {
            BindingOrigin::Declared(site) => site.exclusive,
            BindingOrigin::RevivedExternal => false,
        }
    }

    const fn is_declared_fresh(self) -> bool {
        match self.origin {
            BindingOrigin::Declared(site) => site.fresh,
            BindingOrigin::RevivedExternal => false,
        }
    }
}

/// A death candidate whose proof is not yet complete: the source is fresh but
/// not marked exclusive, so the fact only holds if no later use appears.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingDeadSource {
    fact: DeadSourceFact,
    valid: bool,
}

/// Mutable path-flow state forked at branches and closures and joined on exit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct FlowSnapshot {
    /// Tracked bindings and their current liveness on this path.
    bindings: FxHashMap<DefId, TrackedBinding>,
    /// Bindings referenced by a path on this path; unioned across alternatives
    /// because a use on any path invalidates pending freshness candidates.
    used: FxHashSet<DefId>,
}

/// Join recorded branch-arm snapshots onto the pre-branch baseline.
///
/// Bindings declared inside an arm are discarded; every baseline binding keeps
/// its pre-branch [`BindingOrigin`] and joins its [`Liveness`] across arms
/// (falling back to its baseline liveness if absent from an arm). `used` unions
/// the baseline with every arm's observed uses. An empty arm list returns the
/// baseline unchanged.
fn join_branch_outcomes(mut baseline: FlowSnapshot, arms: &[FlowSnapshot]) -> FlowSnapshot {
    let Some((first, rest)) = arms.split_first() else {
        return baseline;
    };
    for (&def_id, entry) in &mut baseline.bindings {
        let before = entry.liveness;
        let mut joined = first
            .bindings
            .get(&def_id)
            .map_or(before, |arm| arm.liveness);
        for arm in rest {
            let next = arm
                .bindings
                .get(&def_id)
                .map_or(before, |arm_entry| arm_entry.liveness);
            joined = joined.join(next);
        }
        entry.liveness = joined;
    }
    for arm in arms {
        baseline.used.extend(arm.used.iter().copied());
    }
    baseline
}

/// Active conditional, loop, match, guard, or closure frame on [`DeadSourceFlow`].
///
/// The stack depth is the branch depth: death facts are emitted only when the
/// stack is empty, making depth-counter drift unrepresentable.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ControlFrame {
    /// Guard clause body (`custodi`): suppresses fact emission while preserving
    /// liveness and use mutations made in the clause body.
    Guard,
    /// Closure body: suppresses fact emission, restores pre-closure bindings and
    /// liveness on exit, and unions captured path uses into the enclosing snapshot.
    Closure { baseline: FlowSnapshot },
    /// Multi-arm unknown branch, loop, handler, or match: suppresses fact emission,
    /// runs each arm from `baseline`, and joins arm outcomes on exit.
    Branch {
        baseline: FlowSnapshot,
        arm_outcomes: Vec<FlowSnapshot>,
    },
}

/// Illegal transition rejected without mutating [`DeadSourceFlow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlowFault {
    /// Attempted to pop a lexical scope when no scope is open.
    EmptyScopeStack,
    /// Attempted to advance or exit a control frame that does not match the stack top.
    MismatchedControlFrame,
}

/// Result of attempting to transfer a source binding into an `own` destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransferOutcome {
    /// Binding is not currently live and transferable; caller should walk it as a normal use.
    NotTransferable,
    /// Binding was live and transferable, but an earlier path use may have retained an alias.
    SuppressedByPriorUse,
    /// Binding transitioned to `Dead`; carries an immediate fact when exclusive at top level
    /// (freshness-only transfers queue a pending candidate; nested frames suppress facts).
    Transferred(Option<DeadSourceFact>),
}

/// Pure per-body flow state machine for dead-source analysis.
///
/// Holds no HIR, type-table, or I/O references so bounded BFS model checks in
/// `access_facts_proof_test.rs` can exhaustively verify its transitions.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct DeadSourceFlow {
    /// Current path snapshot (tracked bindings + observed path uses).
    snapshot: FlowSnapshot,
    /// Fresh-but-unmarked candidates awaiting end-of-walk validation.
    pending_dead_sources: Vec<PendingDeadSource>,
    /// Stack of lexically nested block scopes; a scope-end fact fires on pop.
    scopes: Vec<Vec<DefId>>,
    /// Stack of active conditional, loop, match, guard, and closure frames.
    control_frames: Vec<ControlFrame>,
}

impl DeadSourceFlow {
    fn is_top_level(&self) -> bool {
        self.control_frames.is_empty()
    }

    /// Start a binding lifetime and attach locals, but not function parameters, to a block scope.
    fn declare(&mut self, def_id: DefId, span: Span, exclusive: bool, fresh: bool) {
        self.snapshot
            .bindings
            .insert(def_id, TrackedBinding::declared(span, exclusive, fresh));
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(def_id);
        }
    }

    fn remove_binding(&mut self, def_id: DefId) {
        self.snapshot.bindings.remove(&def_id);
    }

    /// Revive a target binding after an `own` assignment, recording an external
    /// root if the binding was not declared in the current body.
    fn revive_target(&mut self, def_id: DefId) {
        self.snapshot
            .bindings
            .entry(def_id)
            .and_modify(|entry| entry.liveness = Liveness::Live)
            .or_insert_with(TrackedBinding::revived_external);
    }

    fn is_declared_exclusive(&self, def_id: DefId) -> bool {
        self.snapshot
            .bindings
            .get(&def_id)
            .is_some_and(|entry| entry.is_declared_exclusive())
    }

    /// Record a path reference and invalidate any pending freshness candidates for it.
    fn mark_path_used(&mut self, def_id: DefId) {
        // Any reference to the source — even one in the other arm of a branch
        // or inside a closure — retires every pending (freshness-only) candidate for it.
        self.snapshot.used.insert(def_id);
        for pending in &mut self.pending_dead_sources {
            if pending.fact.source == def_id {
                pending.valid = false;
            }
        }
    }

    /// Attempt to transfer `source` into an `own` (non-`copy`) destination.
    fn transfer(
        &mut self,
        source: DefId,
        expr_exclusive: bool,
        fallback_span: Span,
        site: HirId,
        site_span: Span,
    ) -> TransferOutcome {
        let Some(entry) = self.snapshot.bindings.get(&source).copied() else {
            return TransferOutcome::NotTransferable;
        };
        if entry.liveness != Liveness::Live {
            return TransferOutcome::NotTransferable;
        }
        let exclusive = entry.is_declared_exclusive() || expr_exclusive;
        let fresh = entry.is_declared_fresh();
        if !(exclusive || fresh) {
            return TransferOutcome::NotTransferable;
        }
        // A prior path use may have retained an alias. Stay conservative and
        // do not turn a later own transfer into a storage-death fact.
        if self.snapshot.used.contains(&source) {
            return TransferOutcome::SuppressedByPriorUse;
        }
        if let Some(tracked) = self.snapshot.bindings.get_mut(&source) {
            tracked.liveness = Liveness::Dead;
        }
        if !self.is_top_level() {
            return TransferOutcome::Transferred(None);
        }
        let fact = DeadSourceFact {
            source,
            source_span: entry.binding_site().map_or(fallback_span, |site| site.span),
            site: Some(site),
            site_span,
            reason: DeadSourceReason::OwnTransfer,
        };
        if exclusive {
            TransferOutcome::Transferred(Some(fact))
        } else {
            // A fresh-but-unmarked source earns a death fact only when nothing
            // references it afterwards: hold the candidate until the whole
            // function or entry block has been walked, so a later path use can
            // still invalidate it instead of leaving a falsely optimistic
            // fact behind.
            self.pending_dead_sources
                .push(PendingDeadSource { fact, valid: true });
            TransferOutcome::Transferred(None)
        }
    }

    fn enter_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    /// Pop the innermost lexical scope and emit scope-end death facts for
    /// unused, still-live, transferable bindings when at top level with an end anchor.
    fn exit_scope(&mut self, end_span: Option<Span>) -> Result<Vec<DeadSourceFact>, FlowFault> {
        let Some(scope) = self.scopes.pop() else {
            return Err(FlowFault::EmptyScopeStack);
        };
        let mut facts = Vec::new();
        // A scope-end death is only provable outside conditional contexts:
        // the table carries no branch predicate with which a consumer could qualify the event.
        // Also require an authored block-end anchor rather than inventing a source location.
        let Some(end_span) = end_span else {
            return Ok(facts);
        };
        if !self.is_top_level() {
            return Ok(facts);
        }
        // Only bindings that could transfer (exclusive or fresh), were never
        // referenced, and are still live on this path die at the block end.
        for source in scope {
            let Some(entry) = self.snapshot.bindings.get(&source).copied() else {
                continue;
            };
            let Some(binding) = entry.binding_site() else {
                continue;
            };
            if !(binding.exclusive || binding.fresh)
                || self.snapshot.used.contains(&source)
                || entry.liveness != Liveness::Live
            {
                continue;
            }
            facts.push(DeadSourceFact {
                source,
                source_span: binding.span,
                site: None,
                site_span: end_span,
                reason: DeadSourceReason::ScopeEnd,
            });
            if let Some(tracked) = self.snapshot.bindings.get_mut(&source) {
                tracked.liveness = Liveness::Dead;
            }
        }
        Ok(facts)
    }

    fn enter_guard(&mut self) {
        self.control_frames.push(ControlFrame::Guard);
    }

    fn exit_guard(&mut self) -> Result<(), FlowFault> {
        if !matches!(self.control_frames.last(), Some(ControlFrame::Guard)) {
            return Err(FlowFault::MismatchedControlFrame);
        }
        self.control_frames.pop();
        Ok(())
    }

    fn enter_closure(&mut self) {
        self.control_frames.push(ControlFrame::Closure {
            baseline: self.snapshot.clone(),
        });
    }

    fn exit_closure(&mut self) -> Result<(), FlowFault> {
        if !matches!(
            self.control_frames.last(),
            Some(ControlFrame::Closure { .. })
        ) {
            return Err(FlowFault::MismatchedControlFrame);
        }
        if let Some(ControlFrame::Closure { mut baseline }) = self.control_frames.pop() {
            // Captured paths are uses even though closure execution is deferred;
            // keep scope-end facts conservative while discarding closure-local transfers.
            baseline.used.extend(self.snapshot.used.iter().copied());
            self.snapshot = baseline;
        }
        Ok(())
    }

    fn enter_branch(&mut self) {
        self.control_frames.push(ControlFrame::Branch {
            baseline: self.snapshot.clone(),
            arm_outcomes: Vec::new(),
        });
    }

    /// Snapshot the current arm outcome and reset `self.snapshot` to the branch baseline.
    fn finish_branch_arm(&mut self) -> Result<(), FlowFault> {
        let Some(ControlFrame::Branch {
            baseline,
            arm_outcomes,
        }) = self.control_frames.last_mut()
        else {
            return Err(FlowFault::MismatchedControlFrame);
        };
        arm_outcomes.push(self.snapshot.clone());
        self.snapshot.clone_from(baseline);
        Ok(())
    }

    /// Exit the active branch frame and join all recorded arm outcomes onto its baseline.
    fn exit_branch(&mut self) -> Result<(), FlowFault> {
        if !matches!(
            self.control_frames.last(),
            Some(ControlFrame::Branch { .. })
        ) {
            return Err(FlowFault::MismatchedControlFrame);
        }
        if let Some(ControlFrame::Branch {
            baseline,
            arm_outcomes,
        }) = self.control_frames.pop()
        {
            self.snapshot = join_branch_outcomes(baseline, &arm_outcomes);
        }
        Ok(())
    }

    /// Drain pending freshness-only candidates, returning only those never invalidated by a use.
    fn finalize_pending(&mut self) -> Vec<DeadSourceFact> {
        // Runs once per function or entry block after the whole body walk;
        // candidates invalidated by any later use were flagged in
        // `mark_path_used` and are dropped here.
        std::mem::take(&mut self.pending_dead_sources)
            .into_iter()
            .filter(|pending| pending.valid)
            .map(|pending| pending.fact)
            .collect()
    }
}

/// Structural HIR driver over [`DeadSourceFlow`]; module-wide signatures and output rows survive body resets.
///
/// This walk recognizes direct path transfers, not arbitrary equivalent expressions or
/// interprocedural aliases. Suppression at uncertain control flow avoids exporting local kills
/// as unconditional events; access legality remains the responsibility of other passes.
struct DeadSourceAnalyzer<'a> {
    /// Shared type table, read-only: access markers and call signatures.
    types: &'a TypeTable,
    /// Destination for completed facts.
    facts: &'a mut AccessFactTable,
    /// Parameter signatures of HIR-declared functions, consulted only when a callee has no
    /// type ID. A present but non-function type does not fall back to this index.
    function_params: FxHashMap<DefId, Vec<radix_types::ParamType>>,
    /// Per-body pure flow state machine, replaced wholesale on every body reset.
    flow: DeadSourceFlow,
}

impl<'a> DeadSourceAnalyzer<'a> {
    fn new(types: &'a TypeTable, facts: &'a mut AccessFactTable) -> Self {
        Self {
            types,
            facts,
            function_params: FxHashMap::default(),
            flow: DeadSourceFlow::default(),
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
                HirItemKind::Enum(_)
                | HirItemKind::Interface(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Import(_) => {}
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
                HirItemKind::Enum(_)
                | HirItemKind::Interface(_)
                | HirItemKind::TypeAlias(_)
                | HirItemKind::Schema(_)
                | HirItemKind::Constant(_)
                | HirItemKind::Import(_) => {}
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
            self.flow.declare(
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
            self.flow.remove_binding(param);
        }
    }

    /// Isolate function/entry liveness without discarding module-wide signatures or output rows.
    fn reset_flow(&mut self) {
        self.flow = DeadSourceFlow::default();
    }

    /// Accept only a whole-binding path; projections and computed values have no tracked root here.
    fn source_path(expr: &HirExpression) -> Option<DefId> {
        let HirExpressionKind::Path(def_id) = expr.kind else {
            return None;
        };
        Some(def_id)
    }

    /// Attempt to record a transfer when `source_expr` names a currently-live transferable binding.
    ///
    /// Returns `true` if `source_expr` was handled as a transferable path (whether recorded,
    /// queued as pending, suppressed inside a branch, or suppressed by prior use) and `false`
    /// when the caller should walk `source_expr` as an ordinary expression.
    fn try_record_transfer(&mut self, source_expr: &HirExpression, site: &HirExpression) -> bool {
        let Some(source) = Self::source_path(source_expr) else {
            return false;
        };
        let expr_exclusive = source_expr
            .ty
            .is_some_and(|ty| self.types.is_exclusive_value(ty));
        match self
            .flow
            .transfer(source, expr_exclusive, source_expr.span, site.id, site.span)
        {
            TransferOutcome::NotTransferable => false,
            TransferOutcome::SuppressedByPriorUse => true,
            TransferOutcome::Transferred(fact) => {
                if let Some(fact) = fact {
                    self.facts.record_dead_source(fact);
                }
                true
            }
        }
    }

    fn finalize_pending_dead_sources(&mut self) {
        for fact in self.flow.finalize_pending() {
            self.facts.record_dead_source(fact);
        }
    }

    /// Parameter signature from a callee type, peeling at most one alias, or from the HIR
    /// declaration when the type ID is absent. Other present types return `None` rather than
    /// falling back to the declaration. `None` leaves arguments to the ordinary use walk.
    fn call_params(&self, callee: &HirExpression) -> Option<Vec<radix_types::ParamType>> {
        if let Some(ty) = callee.ty {
            let resolved_ty = if let Type::Alias(_, resolved) = self.types.get(ty) {
                *resolved
            } else {
                ty
            };
            let Type::Func(sig) = self.types.get(resolved_ty) else {
                return None;
            };
            return Some(sig.params.clone());
        }
        let def_id = Self::source_path(callee)?;
        self.function_params.get(&def_id).cloned()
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

    /// Whether a destination type accepts an `own` transfer (declared `own` and not `copy`).
    fn is_own_transfer_destination(&self, ty: Option<radix_types::TypeId>) -> bool {
        self.destination_is_own(ty) && !self.destination_is_copy(ty)
    }

    fn with_guard_body(&mut self, body: impl FnOnce(&mut Self)) {
        self.flow.enter_guard();
        body(self);
        let exited = self.flow.exit_guard();
        debug_assert_eq!(exited, Ok(()));
    }

    fn with_closure_body(&mut self, body: impl FnOnce(&mut Self)) {
        self.flow.enter_closure();
        body(self);
        let exited = self.flow.exit_closure();
        debug_assert_eq!(exited, Ok(()));
    }

    /// Run both arms of an unknown conditional over copies of the pre-branch
    /// state, then join them.
    fn with_unknown_branch(
        &mut self,
        then_body: impl FnOnce(&mut Self),
        else_body: impl FnOnce(&mut Self),
    ) {
        self.flow.enter_branch();
        then_body(self);
        let first = self.flow.finish_branch_arm();
        debug_assert_eq!(first, Ok(()));
        else_body(self);
        let second = self.flow.finish_branch_arm();
        debug_assert_eq!(second, Ok(()));
        let exited = self.flow.exit_branch();
        debug_assert_eq!(exited, Ok(()));
    }

    /// Model a loop body conservatively as an unknown branch against an empty
    /// alternative (`join(S, body(S))`), withholding unconditional death facts
    /// from repeated or zero-trip bodies.
    fn with_loop_body(&mut self, body: impl FnOnce(&mut Self)) {
        self.with_unknown_branch(body, |_| {});
    }

    /// The value of a literal boolean condition, when the front end folded it.
    fn known_bool(expr: &HirExpression) -> Option<bool> {
        let HirExpressionKind::Literal(radix_hir::HirLiteral::Bool(value)) = expr.kind else {
            return None;
        };
        Some(value)
    }

    /// Prune literal boolean alternatives; otherwise suppress events while joining both arms.
    /// The optional handler is visited only by the unknown-condition arm of this implementation.
    fn visit_if(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&radix_hir::HirCatch>,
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

    fn visit_local_stmt(&mut self, statement_span: Span, local: &HirLocal) {
        let binding_span = local.init.as_ref().map_or(statement_span, |init| init.span);
        self.flow.declare(
            local.def_id,
            binding_span,
            local.ty.is_some_and(|ty| self.types.is_exclusive_value(ty)),
            local.init.is_some() && self.facts.binding(local.def_id) == AccessFact::Fresh,
        );
        let Some(init) = &local.init else {
            return;
        };
        // An `own` (non-`copy`) destination bound to a live transferable path
        // is a transfer that kills the source; every other initializer is an
        // ordinary expression walk. `copy` duplicates the source, so it never kills.
        if self.is_own_transfer_destination(local.ty) && self.try_record_transfer(init, init) {
            return;
        }
        self.visit_expr(init);
    }

    fn visit_custodi_stmt(&mut self, custodi: &HirGuard) {
        // Guard clauses run conditionally, so their bodies suppress fact
        // recording while retaining flow updates.
        for clause in &custodi.clauses {
            self.visit_expr(&clause.cond);
            self.with_guard_body(|this| this.visit_block(&clause.body));
        }
    }

    fn visit_call_expr(&mut self, callee: &HirExpression, args: &[HirCallArg]) {
        self.visit_expr(callee);
        let params = self.call_params(callee);
        // The callee's signature decides per argument: one flowing into an `own`
        // (non-`copy`) parameter is a transfer that kills its source, while its
        // siblings are ordinary uses.
        for (index, arg) in args.iter().enumerate() {
            let own_dest = params
                .as_ref()
                .and_then(|params| params.get(index))
                .is_some_and(|param| self.is_own_transfer_destination(Some(param.ty)));
            if own_dest && self.try_record_transfer(&arg.expr, &arg.expr) {
                continue;
            }
            self.visit_expr(&arg.expr);
        }
    }

    fn visit_assign_expr(&mut self, target: &HirExpression, value: &HirExpression) {
        let target_root = Self::source_path(target);
        let own_target = self.destination_is_own(target.ty)
            || target_root.is_some_and(|def_id| self.flow.is_declared_exclusive(def_id));
        if !own_target || self.destination_is_copy(target.ty) {
            self.visit_expr(target);
            self.visit_expr(value);
            return;
        }
        // Assigning to an own place transfers the source when the value is a
        // transferable path, and revives the target binding: it now holds a new
        // value whose own lifetime starts here, so a later scope end can still
        // record its death even if an earlier transfer had killed it.
        if !self.try_record_transfer(value, value) {
            self.visit_expr(value);
        }
        if let Some(target_root) = target_root {
            self.flow.revive_target(target_root);
        }
    }

    /// Match analysis: every arm is walked from a copy of the pre-match
    /// state (bindings declared in one arm must not leak into another), each
    /// as a suppressed branch, and the per-binding outcomes join like a
    /// conditional — dead on all arms stays dead, otherwise live or
    /// maybe-dead. A match with no arms keeps the baseline state.
    fn visit_discerne(&mut self, scrutinees: &[HirExpression], arms: &[HirMatchArm]) {
        for scrutinee in scrutinees {
            self.visit_expr(scrutinee);
        }
        self.flow.enter_branch();
        for arm in arms {
            self.visit_expr(&arm.body);
            let finished = self.flow.finish_branch_arm();
            debug_assert_eq!(finished, Ok(()));
        }
        let exited = self.flow.exit_branch();
        debug_assert_eq!(exited, Ok(()));
    }

    fn visit_policy_dispatch(&mut self, arms: &[radix_hir::HirPolicyDispatchArm]) {
        self.flow.enter_branch();
        for arm in arms {
            self.visit_expr(&arm.body);
            let finished = self.flow.finish_branch_arm();
            debug_assert_eq!(finished, Ok(()));
        }
        let exited = self.flow.exit_branch();
        debug_assert_eq!(exited, Ok(()));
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
                radix_hir::HirParamMode::Ref => radix_types::SemanticParamMode::Ref,
                radix_hir::HirParamMode::Mut => radix_types::SemanticParamMode::MutRef,
                radix_hir::HirParamMode::From => radix_types::SemanticParamMode::Move,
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
        self.flow.enter_scope();
        for statement in &block.statements {
            self.visit_stmt(statement);
        }
        if let Some(expr) = &block.expr {
            self.visit_expr(expr);
        }
        let end_span = block.end.as_ref().map(|end| end.span);
        let exited = self.flow.exit_scope(end_span);
        debug_assert!(exited.is_ok(), "block scope was pushed before visit_block");
        if let Ok(scope_facts) = exited {
            for fact in scope_facts {
                self.facts.record_dead_source(fact);
            }
        }
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        match &statement.kind {
            HirStatementKind::Local(local) => self.visit_local_stmt(statement.span, local),
            HirStatementKind::Return(value) => {
                if let Some(value) = value {
                    self.visit_expr(value);
                }
            }
            HirStatementKind::Guard(custodi) => self.visit_custodi_stmt(custodi),
            HirStatementKind::Expr(_)
            | HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break
            | HirStatementKind::Continue
            | HirStatementKind::Pass
            | HirStatementKind::IncDec(_) => walk_stmt(self, statement),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.flow.mark_path_used(*def_id),
            HirExpressionKind::Call(callee, _, args, _) => self.visit_call_expr(callee, args),
            HirExpressionKind::Assign(target, value) => self.visit_assign_expr(target, value),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.visit_if(cond, then_block, then_catch.as_deref(), else_block.as_ref()),
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => self.visit_discerne(scrutinees, arms),
            HirExpressionKind::PolicyDispatch { arms, .. } => self.visit_policy_dispatch(arms),
            HirExpressionKind::Block(block) => self.visit_block(block),
            HirExpressionKind::Loop(block) => {
                // Model loops against an empty alternative to withhold unconditional events
                // from a possibly repeated body. This is a conservative structural join, not
                // an assertion that every loop can execute zero times.
                self.with_loop_body(|this| this.visit_block(block));
            }
            HirExpressionKind::While(cond, block) => {
                // `dum` has the same shape as a loop: condition first, body
                // possibly never taken.
                self.visit_expr(cond);
                self.with_loop_body(|this| this.visit_block(block));
            }
            HirExpressionKind::For {
                iter, body: block, ..
            } => {
                // The iterated collection is a definite use; the body may not
                // run, so it joins as an unknown branch.
                self.visit_expr(iter);
                self.with_loop_body(|this| this.visit_block(block));
            }
            HirExpressionKind::Handled { body, catch } => {
                // Either the protected body or the handler runs to completion;
                // treat them as the two arms of an unknown branch.
                self.with_unknown_branch(
                    |this| this.visit_block(body),
                    |this| this.visit_block(&catch.body),
                );
            }
            HirExpressionKind::Closure(_, _, _, body) => {
                self.with_closure_body(|this| this.visit_expr(body));
            }
            _ => walk_expr(self, expr),
        }
    }
}

#[cfg(test)]
#[path = "access_facts_proof_test.rs"]
mod access_facts_proof_test;
