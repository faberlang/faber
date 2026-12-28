//! Shared Go carriers for list aliases whose length changes.
//!
//! A Faber list bound to a second name (`var b ← a`, `var row ← grid[i]`,
//! `var xs ← h.items`) is the same list: a length change through either name
//! is visible through the other. A plain Go list is a slice header, so the
//! second name holds its own header: an `append` or a `remove_first` through
//! one name is lost to the other, and the program runs and prints the wrong
//! thing.
//!
//! When one name of an alias bind is changed after the bind and the other
//! name is still used after the bind, the two names are planned as shared
//! carriers: their Go storage becomes `*[]T`, the bind copies the pointer,
//! every read dereferences, and every length change writes through the shared
//! header — the same list Faber names. Optional lists (`list<T> ∪ none`) are
//! already stored as `*[]T`; they participate in the alias graph without being
//! wrapped in another pointer layer. Functions returning `list<T>` that forward
//! an optional list parameter through `return`, `coalesce`, `if`, or another
//! forwarding call are promoted to return `*[]T` so aliasing survives calls.
//! A bind whose two names are never both live after a change (for example, the
//! source is dead once the new name exists) is not a hazard and emits plain
//! slices as before.
//!
//! Shapes the carrier cannot express keep the fail-closed refusal by name
//! ([`ISSUE_LIST_ALIAS_LENGTH_CHANGE`]): a bind whose source or alias is a
//! field, map entry, non-forwarding call result or list literal (the sharing
//! would break at the header copy), an in-place `ordina`/`inverte` change
//! (Faber rebinds the receiver to a fresh list, so even a shared header must
//! not show it), and bindings whose declaration needs a special Go form. Forms
//! this guard does not see (a list stored into a field or a map entry, a list
//! passed into a function that keeps it) are listed in the Go lane report.

use crate::GoCodegen;
use crate::expr::normalize_receiver_type;
use radix_codegen_shared::CodegenError;
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirExpression, HirExpressionKind,
    HirItemKind, HirLocal, HirModule, HirNonNullKind, HirObjectKey, HirStatement, HirStatementKind,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{AccessMarker, Type, TypeId};
use std::collections::HashMap;

use handroll::FxHashSet;

/// The issue named when the guard refuses a program.
pub const ISSUE_LIST_ALIAS_LENGTH_CHANGE: &str = "go_list_alias_length_change_unsupported";

/// Planned Go carrier promotions for a module.
#[derive(Default)]
pub(crate) struct SharedListPlan {
    /// Non-optional list locals whose Go storage becomes `*[]T`.
    pub(crate) shared_list_defs: FxHashSet<DefId>,
    /// Functions returning `list<T>` whose Go return type becomes `*[]T`
    /// because they forward an optional list parameter into a hazard alias.
    pub(crate) shared_list_return_fns: FxHashSet<DefId>,
}

/// List methods whose effect on a second name differs between Faber and a Go
/// slice header: the length changes (`appende`, `extende`, `decapita`, `detrahe`), or the
/// elements move in place on a shared backing array while Faber rebinds the
/// receiver to a fresh list (`ordina`, `inverte`).
const DIVERGING_LIST_METHODS: &[IntrinsicId] = &[
    IntrinsicId::Append,
    IntrinsicId::Extend,
    IntrinsicId::RemoveFirst,
    IntrinsicId::RemoveLast,
    IntrinsicId::Sort,
    IntrinsicId::Reverse,
];

/// A place a list can be reached through: a binding, or a field of a
/// binding (first field level only; deeper places fall back to the root).
type Place = (DefId, Option<radix_lexer::Symbol>);

struct Bind {
    alias: Place,
    source: Place,
    end: u32,
    /// Recorded inside a closure: the bind runs when the closure is called,
    /// which span order cannot place, so it counts as live everywhere.
    deferred: bool,
    /// Block nesting at the bind, to judge whether a later rebind kills it.
    block_depth: u32,
    /// The source expression can preserve carrier identity (`Path`, `If`,
    /// `Block`, `Coalesce`, or a call to a carrier-forwarding function). Any
    /// other source shape (a non-forwarding call result, a list literal, an
    /// element read) copies a slice header, so a carrier cannot express the
    /// sharing and the bind refuses.
    carrier_source: bool,
    /// Carrier-forwarding functions called directly in this bind's source
    /// expression that must be promoted to return `*[]T` when the bind shares.
    carrier_callees: Vec<DefId>,
    /// The bind came from an alias declaration or assignment (`b ← a`). A
    /// store into a field or a collection (`h.items ← a`, `out.append(cur)`)
    /// copies the stored header, so even carriers cannot share it.
    from_alias: bool,
}

/// One recorded change of a list place: `at` is its span start, `deferred`
/// marks a closure body, and `in_place` marks a method that moves elements
/// without changing the shared list's length (`ordina`, `inverte`).
struct Change {
    place: Place,
    at: u32,
    deferred: bool,
    in_place: bool,
}

/// A plain assignment to a binding: whatever the binding held before no
/// longer shares with another name.
struct Rebind {
    def: DefId,
    at: u32,
    block_depth: u32,
    deferred: bool,
}

/// What a method does to the list fields of its receiver: the fields its
/// result may hand back as they are, and the fields it changes in length.
#[derive(Default, Clone)]
struct MethodSummary {
    returns: Vec<radix_lexer::Symbol>,
    changes: Vec<radix_lexer::Symbol>,
}

/// Method summaries by receiver genus and method name.
type MethodSummaries = HashMap<(DefId, radix_lexer::Symbol), MethodSummary>;

struct ReturnAnalysis {
    /// Functions whose result may be one of their list or optional-list
    /// parameters, by parameter position.
    returns_param: HashMap<DefId, Vec<usize>>,
    /// Non-failable, non-generator functions returning `list<T>` that forward
    /// at least one `Option(list<T>)` parameter via carrier-preserving forms.
    carrier_return_params: HashMap<DefId, Vec<usize>>,
    /// Direct carrier-forwarding callees each forwarding function returns from.
    carrier_return_callees: HashMap<DefId, Vec<DefId>>,
}

struct Collector<'a> {
    codegen: &'a GoCodegen<'a>,
    methods: MethodSummaries,
    binds: Vec<Bind>,
    changes: Vec<Change>,
    uses: Vec<(Place, u32, bool)>,
    rebinds: Vec<Rebind>,
    returns: ReturnAnalysis,
    /// Locals declared by a statement (not parameters): the bindings whose Go
    /// storage can become a shared `*[]T` carrier when non-optional.
    locals: FxHashSet<DefId>,
    /// Non-optional list locals (only these change Go storage from `[]T` to
    /// `*[]T`; optional list locals are already `*[]T`).
    non_optional_list_locals: FxHashSet<DefId>,
    /// Optional list parameters (already stored as `*[]T` in Go).
    option_list_params: FxHashSet<DefId>,
    depth: u32,
    block_depth: u32,
}

/// Plan the module's shared list carriers and forwarding return functions.
///
/// A list alias bind changed through one name and still read through the
/// other marks non-optional list locals as shared carriers (`*[]T`) and
/// promotes carrier-forwarding callees to return `*[]T`. Optional list locals
/// and parameters are already `*[]T` and keep their existing storage type.
/// A hazard the carrier cannot express — a field or element place, a
/// non-forwarding call or literal source, an in-place element move — refuses
/// the module by name instead.
///
/// # Errors
///
/// Returns a [`CodegenError`] naming [`ISSUE_LIST_ALIAS_LENGTH_CHANGE`] when
/// a hazard bind needs sharing the Go carrier cannot express.
pub(crate) fn plan_shared_list_carriers(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
) -> Result<SharedListPlan, CodegenError> {
    let mut collector = Collector {
        codegen,
        methods: method_summaries(codegen, hir),
        binds: Vec::new(),
        changes: Vec::new(),
        uses: Vec::new(),
        rebinds: Vec::new(),
        returns: returning_params(codegen, hir),
        locals: FxHashSet::default(),
        non_optional_list_locals: FxHashSet::default(),
        option_list_params: collect_option_list_params(codegen, hir),
        depth: 0,
        block_depth: 0,
    };
    collector.visit_program(hir);
    let mut shared = FxHashSet::default();
    let mut return_fns = FxHashSet::default();
    let mut mark_bind = |bind: &Bind| {
        if collector.non_optional_list_locals.contains(&bind.alias.0) {
            shared.insert(bind.alias.0);
        }
        if collector.non_optional_list_locals.contains(&bind.source.0) {
            shared.insert(bind.source.0);
        }
        for callee in &bind.carrier_callees {
            return_fns.insert(*callee);
        }
    };
    // A change or use inside a closure runs when the closure is called; span
    // order cannot place that, so a deferred change or use counts as after
    // every bind. A rebind ends sharing for changes, but a later read of the
    // other name still observes changes made before that rebind.
    for bind in &collector.binds {
        let kill_of = |def: DefId| {
            collector
                .rebinds
                .iter()
                .filter(|rebind| {
                    !bind.deferred
                        && !rebind.deferred
                        && rebind.at > bind.end
                        && rebind.block_depth <= bind.block_depth
                        && rebind.def == def
                })
                .map(|rebind| rebind.at)
                .min()
                .unwrap_or(u32::MAX)
        };
        let alias_kill = kill_of(bind.alias.0);
        let source_kill = kill_of(bind.source.0);
        let kill = alias_kill.min(source_kill);
        let bind_live_everywhere = bind.deferred;
        let in_window = |change: &Change, place: Place| {
            change.place == place && (change.deferred || (change.at > bind.end && change.at < kill))
        };
        let changed_here = |place: Place| {
            bind_live_everywhere
                || collector
                    .changes
                    .iter()
                    .any(|change| in_window(change, place))
        };
        let moved_here = |place: Place| {
            !bind_live_everywhere
                && collector
                    .changes
                    .iter()
                    .any(|change| change.in_place && in_window(change, place))
        };
        let used_here = |place: Place| {
            bind_live_everywhere
                || collector.uses.iter().any(|(at_place, at, deferred)| {
                    *at_place == place
                        && (*deferred
                            || (*at > bind.end
                                && *at
                                    < if place == bind.alias {
                                        alias_kill
                                    } else {
                                        source_kill
                                    }))
                })
        };
        let hazard = (changed_here(bind.alias) && used_here(bind.source))
            || (changed_here(bind.source) && used_here(bind.alias));
        if hazard {
            // The carrier shares a length change but cannot take back an
            // in-place element move: Faber rebinds the receiver to a fresh
            // list, so the other name must keep the old order.
            let movable = moved_here(bind.alias) || moved_here(bind.source);
            let carrier_able = !movable && collector.is_carrier_able_bind(bind);
            if carrier_able {
                mark_bind(bind);
            } else {
                return Err(CodegenError {
                    message: "a list bound to a second name is changed in length through one name and used through the other; Go lists are slice headers and cannot share the change".to_owned(),
                    args: vec![DiagnosticArg::new("issue", ISSUE_LIST_ALIAS_LENGTH_CHANGE)],
                });
            }
        }
    }
    // Transitive alias reachability catches multi-hop chains such as
    // `xs/ys -> view -> result -> peer` where a change happens on one end and
    // a read happens on the other, while respecting rebinds (`x ← null`) that
    // sever an earlier link.
    for bind_idx in transitive_hazard_binds(&collector) {
        mark_bind(&collector.binds[bind_idx]);
    }
    propagate_return_fns(&mut return_fns, &collector.returns.carrier_return_callees);
    Ok(SharedListPlan {
        shared_list_defs: shared,
        shared_list_return_fns: return_fns,
    })
}

/// Propagate promoted forwarding return types transitively to callees.
fn propagate_return_fns(return_fns: &mut FxHashSet<DefId>, callees: &HashMap<DefId, Vec<DefId>>) {
    let mut worklist: Vec<DefId> = return_fns.iter().copied().collect();
    while let Some(def) = worklist.pop() {
        let Some(targets) = callees.get(&def) else {
            continue;
        };
        for target in targets {
            if return_fns.insert(*target) {
                worklist.push(*target);
            }
        }
    }
}

/// Walk non-deferred carrier-able binds, rebinds, changes, and uses in span
/// order to find alias chains where one end changes and another is read.
fn transitive_hazard_binds(collector: &Collector<'_>) -> FxHashSet<usize> {
    enum Event<'a> {
        Rebind(DefId),
        BindGroup(Vec<(usize, &'a Bind)>),
        Change(DefId, bool),
        Use(DefId),
    }

    let mut events: Vec<(u32, u8, Event<'_>)> = Vec::new();
    for rebind in &collector.rebinds {
        if !rebind.deferred {
            events.push((rebind.at, 0, Event::Rebind(rebind.def)));
        }
    }
    let mut bind_groups: HashMap<(DefId, u32), Vec<(usize, &Bind)>> = HashMap::new();
    for (idx, bind) in collector.binds.iter().enumerate() {
        if !bind.deferred && collector.is_carrier_able_bind(bind) {
            bind_groups
                .entry((bind.alias.0, bind.end))
                .or_default()
                .push((idx, bind));
        }
    }
    for ((_, end), group) in bind_groups {
        events.push((end, 1, Event::BindGroup(group)));
    }
    for change in &collector.changes {
        if !change.deferred && change.place.1.is_none() {
            events.push((change.at, 2, Event::Change(change.place.0, change.in_place)));
        }
    }
    for (place, at, deferred) in &collector.uses {
        if !deferred && place.1.is_none() {
            events.push((*at, 3, Event::Use(place.0)));
        }
    }
    events.sort_by_key(|(pos, rank, _)| (*pos, *rank));

    #[derive(Clone, Default)]
    struct State {
        roots: FxHashSet<DefId>,
        binds: Vec<usize>,
    }
    let state_of = |states: &HashMap<DefId, State>, def: DefId| -> State {
        if let Some(state) = states.get(&def) {
            state.clone()
        } else {
            let mut roots = FxHashSet::default();
            roots.insert(def);
            State {
                roots,
                binds: Vec::new(),
            }
        }
    };

    let mut states: HashMap<DefId, State> = HashMap::new();
    let mut recorded_changes: Vec<(DefId, State, bool)> = Vec::new();
    let mut result = FxHashSet::default();
    for (_, _, event) in events {
        match event {
            Event::Rebind(def) => {
                states.remove(&def);
            }
            Event::BindGroup(group) => {
                let Some((_, first)) = group.first() else {
                    continue;
                };
                let alias_def = first.alias.0;
                let mut merged = State::default();
                for (idx, bind) in group {
                    let src = state_of(&states, bind.source.0);
                    merged.roots.extend(src.roots);
                    for b in src.binds {
                        if !merged.binds.contains(&b) {
                            merged.binds.push(b);
                        }
                    }
                    if !merged.binds.contains(&idx) {
                        merged.binds.push(idx);
                    }
                }
                states.insert(alias_def, merged);
            }
            Event::Change(def, in_place) => {
                if !in_place {
                    let state = state_of(&states, def);
                    recorded_changes.push((def, state, in_place));
                }
            }
            Event::Use(def) => {
                let use_state = state_of(&states, def);
                for (changed_def, change_state, _) in &recorded_changes {
                    if *changed_def == def {
                        continue;
                    }
                    if use_state
                        .roots
                        .iter()
                        .any(|root| change_state.roots.contains(root))
                    {
                        for b in &change_state.binds {
                            result.insert(*b);
                        }
                        for b in &use_state.binds {
                            result.insert(*b);
                        }
                    }
                }
            }
        }
    }
    result
}

impl Collector<'_> {
    fn is_list_type(&self, ty: TypeId) -> bool {
        matches!(
            normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Queue(_)
                | Type::Stack(_)
                | Type::BoundedQueue { .. }
                | Type::BoundedStack { .. }
        )
    }

    fn is_optional_list_type(&self, ty: TypeId) -> bool {
        matches!(
            normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types),
            Type::Option(inner) if self.is_list_type(*inner)
        )
    }

    fn is_carrier_able_bind(&self, bind: &Bind) -> bool {
        bind.from_alias
            && bind.carrier_source
            && bind.alias.1.is_none()
            && bind.source.1.is_none()
            && self.locals.contains(&bind.alias.0)
            && (self.locals.contains(&bind.source.0)
                || self.option_list_params.contains(&bind.source.0))
    }

    /// The place a list value is reached through: a plain name, a field of a
    /// name, an index into a name, or a null assertion over one. Only the
    /// first field level is kept; deeper places fall back to the root.
    fn place(expr: &HirExpression) -> Option<Place> {
        match &expr.kind {
            HirExpressionKind::Path(def) => Some((*def, None)),
            HirExpressionKind::Field(base, field) => {
                Self::place(base).map(|(def, _)| (def, Some(*field)))
            }
            HirExpressionKind::Index(base, _) | HirExpressionKind::NonNull(base, _) => {
                Self::place(base)
            }
            _ => None,
        }
    }

    /// Whether `expr` can preserve a shared `*[]T` carrier pointer across
    /// paths, conditionals, coalescing, blocks, and carrier-forwarding calls.
    fn is_carrier_source(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(_) => true,
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => {
                self.is_carrier_source(inner)
            }
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
                self.is_carrier_source(lhs) || self.is_carrier_source(rhs)
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block,
                ..
            } => then_block.expr.is_some() && else_block.as_ref().is_none_or(|b| b.expr.is_some()),
            HirExpressionKind::Block(block) => block.expr.is_some(),
            HirExpressionKind::Call(callee, _, _, None) => {
                matches!(
                    callee.kind,
                    HirExpressionKind::Path(def)
                        if self.returns.carrier_return_params.contains_key(&def)
                )
            }
            _ => false,
        }
    }

    /// Direct carrier-forwarding callees contributing to `expr`.
    fn source_carrier_callees(&self, expr: &HirExpression, out: &mut Vec<DefId>) {
        match &expr.kind {
            HirExpressionKind::Call(callee, _, args, None) => {
                if let HirExpressionKind::Path(def) = callee.kind
                    && let Some(positions) = self.returns.carrier_return_params.get(&def)
                {
                    if !out.contains(&def) {
                        out.push(def);
                    }
                    for pos in positions {
                        if let Some(arg) = args.get(*pos)
                            && !matches!(arg.marker, Some(HirArgMarker::Copy | HirArgMarker::Own))
                        {
                            self.source_carrier_callees(&arg.expr, out);
                        }
                    }
                }
            }
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => {
                self.source_carrier_callees(inner, out);
            }
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
                self.source_carrier_callees(lhs, out);
                self.source_carrier_callees(rhs, out);
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block,
                ..
            } => {
                if let Some(expr) = &then_block.expr {
                    self.source_carrier_callees(expr, out);
                }
                if let Some(else_block) = else_block
                    && let Some(expr) = &else_block.expr
                {
                    self.source_carrier_callees(expr, out);
                }
            }
            HirExpressionKind::Block(block) => {
                if let Some(expr) = &block.expr {
                    self.source_carrier_callees(expr, out);
                }
            }
            _ => {}
        }
    }

    /// The places a list-valued expression may share with: the place it is
    /// read from, the list arguments a call may hand back, branches of a
    /// conditional or coalesce, or the list names stored in a literal.
    fn source_places(&self, source: &HirExpression) -> Vec<Place> {
        match &source.kind {
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy | HirArgMarker::Own,
                ..
            } => Vec::new(),
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => self.source_places(inner),
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
                let mut places = self.source_places(lhs);
                for place in self.source_places(rhs) {
                    if !places.contains(&place) {
                        places.push(place);
                    }
                }
                places
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block,
                ..
            } => {
                let mut places = Vec::new();
                if let Some(expr) = &then_block.expr {
                    for place in self.source_places(expr) {
                        if !places.contains(&place) {
                            places.push(place);
                        }
                    }
                }
                if let Some(else_block) = else_block
                    && let Some(expr) = &else_block.expr
                {
                    for place in self.source_places(expr) {
                        if !places.contains(&place) {
                            places.push(place);
                        }
                    }
                }
                places
            }
            HirExpressionKind::Block(block) => block
                .expr
                .as_deref()
                .map(|expr| self.source_places(expr))
                .unwrap_or_default(),
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => self
                .method_summary(receiver, *method)
                .zip(Self::place(receiver))
                .filter(|(_, place)| place.1.is_none())
                .map(|(summary, (root, _))| {
                    summary
                        .returns
                        .iter()
                        .map(|field| (root, Some(*field)))
                        .collect()
                })
                .unwrap_or_default(),
            HirExpressionKind::Call(callee, _, args, _) => {
                let HirExpressionKind::Path(def) = callee.kind else {
                    return Vec::new();
                };
                let Some(positions) = self.returns.returns_param.get(&def) else {
                    return Vec::new();
                };
                positions
                    .iter()
                    .filter_map(|position| args.get(*position))
                    .filter(|arg| {
                        !matches!(arg.marker, Some(HirArgMarker::Copy | HirArgMarker::Own))
                    })
                    .filter(|arg| arg.expr.ty.is_some_and(|ty| self.is_list_value(ty)))
                    .filter_map(|arg| Self::place(&arg.expr))
                    .collect()
            }
            HirExpressionKind::Array(elements) => elements
                .iter()
                .filter_map(|element| match element {
                    HirArrayElement::Expr(expr) => Some(expr),
                    _ => None,
                })
                .filter(|expr| expr.ty.is_some_and(|ty| self.is_list_value(ty)))
                .filter_map(Self::place)
                .collect(),
            _ => Self::place(source).into_iter().collect(),
        }
    }

    /// The summary of the method `method` called on `receiver`, when the
    /// receiver is a genus value declared in this module.
    fn method_summary(
        &self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
    ) -> Option<&MethodSummary> {
        let genus = genus_of(self.codegen, receiver.ty?)?;
        self.methods.get(&(genus, method))
    }

    /// A list (or optional list) type that shares on bind: not a `copy` or
    /// `own` marked one.
    fn is_list_value(&self, ty: TypeId) -> bool {
        let (marker, payload) = self.codegen.types.peel_access_marker(ty);
        !matches!(marker, Some(AccessMarker::Copy | AccessMarker::Own))
            && (self.is_list_type(payload) || self.is_optional_list_type(payload))
    }

    fn record_bind(&mut self, alias: Place, source: &HirExpression, ty: Option<TypeId>) {
        self.record_alias_or_store(alias, source, ty, true);
    }

    /// A list stored into a field or map entry (`h.items ← xs`,
    /// `t["k"] ← xs`, `H { items = xs }`, `rows.append(row)`): the stored
    /// place and the source name are the same list. The stored value's own
    /// type carries the list and its access markers.
    fn record_field_store(&mut self, alias: Place, value: &HirExpression) {
        self.record_alias_or_store(alias, value, value.ty, false);
    }

    fn record_alias_or_store(
        &mut self,
        alias: Place,
        source: &HirExpression,
        ty: Option<TypeId>,
        from_alias: bool,
    ) {
        let Some(ty) = ty else { return };
        // A `copy` or `own` bind does not share: the list is a fresh value.
        let (marker, payload) = self.codegen.types.peel_access_marker(ty);
        if matches!(marker, Some(AccessMarker::Copy | AccessMarker::Own)) {
            return;
        }
        if !self.is_list_type(payload) && !self.is_optional_list_type(payload) {
            return;
        }
        let carrier_source = self.is_carrier_source(source);
        let mut carrier_callees = Vec::new();
        if carrier_source {
            self.source_carrier_callees(source, &mut carrier_callees);
        }
        for source_place in self.source_places(source) {
            if source_place != alias {
                let deferred = self.depth > 0;
                self.binds.push(Bind {
                    alias,
                    source: source_place,
                    end: source.span.end,
                    deferred,
                    block_depth: self.block_depth,
                    carrier_source,
                    carrier_callees: carrier_callees.clone(),
                    from_alias,
                });
            }
        }
    }

    /// A list passed `mut` may be grown by the callee through its address,
    /// which a second name holding the old header does not see.
    fn note_mut_arguments(&mut self, args: &[radix_hir::HirCallArg], at: u32, deferred: bool) {
        for arg in args {
            if arg.marker == Some(HirArgMarker::Mut)
                && arg.expr.ty.is_some_and(|ty| self.is_list_value(ty))
                && let Some(place) = Self::place(&arg.expr)
            {
                self.changes.push(Change {
                    place,
                    at,
                    deferred,
                    in_place: false,
                });
            }
        }
    }
}

/// The genus declared in this module that a receiver type names.
fn genus_of(codegen: &GoCodegen<'_>, ty: TypeId) -> Option<DefId> {
    let (_, payload) = codegen.types.peel_access_marker(ty);
    match normalize_receiver_type(codegen.types.get(payload), codegen.types) {
        Type::Struct(def) => Some(*def),
        _ => None,
    }
}

/// Summarize every genus method: which list fields of the receiver its
/// result may hand back as they are, and which it changes in length, directly
/// or through other methods of the same genus. Inside a method the receiver
/// is a path to the genus definition, so its fields are places of that root.
#[allow(clippy::too_many_lines)]
fn method_summaries(codegen: &GoCodegen<'_>, hir: &HirModule) -> MethodSummaries {
    struct Scan<'a> {
        codegen: &'a GoCodegen<'a>,
        genus: DefId,
        summary: MethodSummary,
        /// Methods of the same genus called on the receiver.
        callees: Vec<radix_lexer::Symbol>,
        closure_depth: u32,
    }
    impl Scan<'_> {
        fn field_of_self(&self, expr: &HirExpression) -> Option<radix_lexer::Symbol> {
            match Collector::place(expr) {
                Some((root, Some(field))) if root == self.genus => Some(field),
                _ => None,
            }
        }

        fn is_list(&self, expr: &HirExpression) -> bool {
            expr.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types),
                    Type::Array(_)
                        | Type::BoundedArray { .. }
                        | Type::Queue(_)
                        | Type::Stack(_)
                        | Type::BoundedQueue { .. }
                        | Type::BoundedStack { .. }
                )
            })
        }

        fn note_change(&mut self, expr: &HirExpression) {
            if self.is_list(expr)
                && let Some(field) = self.field_of_self(expr)
                && !self.summary.changes.contains(&field)
            {
                self.summary.changes.push(field);
            }
        }
    }
    impl HirVisitor for Scan<'_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.closure_depth == 0
                && let HirStatementKind::Return(Some(value)) = &stmt.kind
                && self.is_list(value)
                && let Some(field) = self.field_of_self(value)
                && !self.summary.returns.contains(&field)
            {
                self.summary.returns.push(field);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Closure(_, _, _, body) => {
                    self.closure_depth += 1;
                    self.visit_expr(body);
                    self.closure_depth -= 1;
                    return;
                }
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    if IntrinsicId::from_canonical_key(self.codegen.resolve_symbol(*method))
                        .is_some_and(|id| DIVERGING_LIST_METHODS.contains(&id))
                    {
                        self.note_change(receiver);
                    }
                    if matches!(&receiver.kind, HirExpressionKind::Path(def) if *def == self.genus)
                    {
                        self.callees.push(*method);
                    }
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            self.note_change(&arg.expr);
                        }
                    }
                }
                HirExpressionKind::Call(_, _, args, _) => {
                    for arg in args {
                        if arg.marker == Some(HirArgMarker::Mut) {
                            self.note_change(&arg.expr);
                        }
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut summaries = MethodSummaries::new();
    let mut calls: HashMap<(DefId, radix_lexer::Symbol), Vec<radix_lexer::Symbol>> = HashMap::new();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            let Some(body) = &method.func.body else {
                continue;
            };
            let mut scan = Scan {
                codegen,
                genus: item.def_id,
                summary: MethodSummary::default(),
                callees: Vec::new(),
                closure_depth: 0,
            };
            scan.visit_block(body);
            let key = (item.def_id, method.func.name);
            calls.insert(key, scan.callees);
            summaries.insert(key, scan.summary);
        }
    }
    // A method that calls another method of its genus on the receiver
    // inherits that method's field changes.
    loop {
        let mut grew = false;
        for (key, callees) in &calls {
            for callee in callees {
                let Some(inherited) = summaries.get(&(key.0, *callee)).map(|s| s.changes.clone())
                else {
                    continue;
                };
                let summary = summaries.entry(*key).or_default();
                for field in inherited {
                    if !summary.changes.contains(&field) {
                        summary.changes.push(field);
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            break;
        }
    }
    summaries
}

/// Optional list parameters across free functions (already `*[]T` in Go).
fn collect_option_list_params(codegen: &GoCodegen<'_>, hir: &HirModule) -> FxHashSet<DefId> {
    let mut out = FxHashSet::default();
    for item in &hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        for param in &function.params {
            if is_option_list_ty(codegen, param.ty) {
                out.insert(param.def_id);
            }
        }
    }
    out
}

fn is_list_ty(codegen: &GoCodegen<'_>, ty: TypeId) -> bool {
    let (_, payload) = codegen.types.peel_access_marker(ty);
    matches!(
        normalize_receiver_type(codegen.types.get(payload), codegen.types),
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
    )
}

fn is_option_list_ty(codegen: &GoCodegen<'_>, ty: TypeId) -> bool {
    let (_, payload) = codegen.types.peel_access_marker(ty);
    matches!(
        normalize_receiver_type(codegen.types.get(payload), codegen.types),
        Type::Option(inner) if is_list_ty(codegen, *inner)
    )
}

/// For each function, compute both:
/// - `returns_param`: list or optional-list parameter positions a `return` may
///   hand back directly or through `coalesce`, `if`, blocks, or calls.
/// - `carrier_return_params` / `carrier_return_callees`: the subset of
///   non-failable, non-generator, monomorphic functions returning `list<T>`
///   that forward an `Option(list<T>)` parameter through carrier-preserving
///   forms so Go can promote their return type to `*[]T`.
fn returning_params(codegen: &GoCodegen<'_>, hir: &HirModule) -> ReturnAnalysis {
    struct Scan {
        returns: Vec<HirExpression>,
        closure_depth: u32,
    }
    impl HirVisitor for Scan {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.closure_depth == 0
                && let HirStatementKind::Return(Some(value)) = &stmt.kind
            {
                self.returns.push(value.clone());
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Closure(_, _, _, body) = &expr.kind {
                self.closure_depth += 1;
                self.visit_expr(body);
                self.closure_depth -= 1;
                return;
            }
            walk_expr(self, expr);
        }
    }

    fn collect_returned_params(
        expr: &HirExpression,
        params: &[DefId],
        returns_param: &HashMap<DefId, Vec<usize>>,
        carrier_only: bool,
        found: &mut Vec<usize>,
        callees: &mut Vec<DefId>,
    ) {
        let push_pos = |pos: usize, found: &mut Vec<usize>| {
            if !found.contains(&pos) {
                found.push(pos);
            }
        };
        match &expr.kind {
            HirExpressionKind::Marked {
                marker: HirArgMarker::Copy | HirArgMarker::Own,
                ..
            } => {}
            HirExpressionKind::Path(def) => {
                if let Some(pos) = params.iter().position(|param| param == def) {
                    push_pos(pos, found);
                }
            }
            HirExpressionKind::NonNull(inner, HirNonNullKind::Value) => {
                collect_returned_params(inner, params, returns_param, carrier_only, found, callees);
            }
            HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::NonNull(..)
                if !carrier_only =>
            {
                if let Some((root, _)) = Collector::place(expr)
                    && let Some(pos) = params.iter().position(|param| *param == root)
                {
                    push_pos(pos, found);
                }
            }
            HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
                collect_returned_params(lhs, params, returns_param, carrier_only, found, callees);
                collect_returned_params(rhs, params, returns_param, carrier_only, found, callees);
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block,
                ..
            } => {
                if let Some(expr) = &then_block.expr {
                    collect_returned_params(
                        expr,
                        params,
                        returns_param,
                        carrier_only,
                        found,
                        callees,
                    );
                }
                if let Some(else_block) = else_block
                    && let Some(expr) = &else_block.expr
                {
                    collect_returned_params(
                        expr,
                        params,
                        returns_param,
                        carrier_only,
                        found,
                        callees,
                    );
                }
            }
            HirExpressionKind::Block(block) => {
                if let Some(expr) = &block.expr {
                    collect_returned_params(
                        expr,
                        params,
                        returns_param,
                        carrier_only,
                        found,
                        callees,
                    );
                }
            }
            HirExpressionKind::Call(callee, _, args, None) => {
                if let HirExpressionKind::Path(def) = callee.kind
                    && let Some(positions) = returns_param.get(&def)
                {
                    let mut matched = false;
                    for pos in positions {
                        if let Some(arg) = args.get(*pos)
                            && !matches!(arg.marker, Some(HirArgMarker::Copy | HirArgMarker::Own))
                        {
                            let before = found.len();
                            collect_returned_params(
                                &arg.expr,
                                params,
                                returns_param,
                                carrier_only,
                                found,
                                callees,
                            );
                            if found.len() > before {
                                matched = true;
                            }
                        }
                    }
                    if matched && !callees.contains(&def) {
                        callees.push(def);
                    }
                }
            }
            _ => {}
        }
    }

    struct FuncReturns {
        def_id: DefId,
        params: Vec<DefId>,
        opt_list_positions: Vec<usize>,
        carrier_eligible: bool,
        returns: Vec<HirExpression>,
    }

    let mut funcs = Vec::new();
    for item in &hir.items {
        let HirItemKind::Function(function) = &item.kind else {
            continue;
        };
        let Some(body) = &function.body else { continue };
        let mut scan = Scan {
            returns: Vec::new(),
            closure_depth: 0,
        };
        scan.visit_block(body);
        if let Some(tail) = &body.expr {
            scan.returns.push((**tail).clone());
        }
        let params: Vec<DefId> = function.params.iter().map(|param| param.def_id).collect();
        let opt_list_positions: Vec<usize> = function
            .params
            .iter()
            .enumerate()
            .filter(|(_, param)| is_option_list_ty(codegen, param.ty))
            .map(|(idx, _)| idx)
            .collect();
        let carrier_eligible = !function.is_generator
            && !function.is_kernel
            && function.type_params.is_empty()
            && !codegen.is_failable_def(item.def_id)
            && function.ret_ty.is_some_and(|ret| is_list_ty(codegen, ret));
        funcs.push(FuncReturns {
            def_id: item.def_id,
            params,
            opt_list_positions,
            carrier_eligible,
            returns: scan.returns,
        });
    }

    let mut returns_param: HashMap<DefId, Vec<usize>> = HashMap::new();
    loop {
        let mut grew = false;
        for func in &funcs {
            let mut found = returns_param.get(&func.def_id).cloned().unwrap_or_default();
            let mut unused_callees = Vec::new();
            let before = found.len();
            for ret in &func.returns {
                collect_returned_params(
                    ret,
                    &func.params,
                    &returns_param,
                    false,
                    &mut found,
                    &mut unused_callees,
                );
            }
            if found.len() > before {
                returns_param.insert(func.def_id, found);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    let mut carrier_return_params: HashMap<DefId, Vec<usize>> = HashMap::new();
    let mut carrier_return_callees: HashMap<DefId, Vec<DefId>> = HashMap::new();
    loop {
        let mut grew = false;
        for func in &funcs {
            if !func.carrier_eligible || func.opt_list_positions.is_empty() {
                continue;
            }
            let mut found = carrier_return_params
                .get(&func.def_id)
                .cloned()
                .unwrap_or_default();
            let mut callees = carrier_return_callees
                .get(&func.def_id)
                .cloned()
                .unwrap_or_default();
            let before_found = found.len();
            let before_callees = callees.len();
            for ret in &func.returns {
                let mut raw = Vec::new();
                let mut raw_callees = Vec::new();
                collect_returned_params(
                    ret,
                    &func.params,
                    &carrier_return_params,
                    true,
                    &mut raw,
                    &mut raw_callees,
                );
                for pos in raw {
                    if func.opt_list_positions.contains(&pos) && !found.contains(&pos) {
                        found.push(pos);
                    }
                }
                for callee in raw_callees {
                    if !callees.contains(&callee) {
                        callees.push(callee);
                    }
                }
            }
            if !found.is_empty() && (found.len() > before_found || callees.len() > before_callees) {
                if found.len() > before_found {
                    carrier_return_params.insert(func.def_id, found);
                }
                if callees.len() > before_callees {
                    carrier_return_callees.insert(func.def_id, callees);
                }
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }

    ReturnAnalysis {
        returns_param,
        carrier_return_params,
        carrier_return_callees,
    }
}

impl HirVisitor for Collector<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        self.block_depth += 1;
        walk_block(self, block);
        self.block_depth -= 1;
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.locals.insert(local.def_id);
        if let Some(ty) = local.ty.or_else(|| local.init.as_ref().and_then(|i| i.ty)) {
            let (_, payload) = self.codegen.types.peel_access_marker(ty);
            if self.is_list_type(payload) {
                self.non_optional_list_locals.insert(local.def_id);
            }
        }
        if let Some(init) = &local.init {
            // A struct literal initializer (`H { items = xs }`) aliases each
            // field to its list value's place.
            if let HirExpressionKind::Ascribe {
                entries: Some(fields),
                ..
            } = &init.kind
            {
                for field in fields {
                    let Some(value) = &field.value else { continue };
                    if let HirObjectKey::Ident(sym) | HirObjectKey::String(sym) = &field.key {
                        self.record_field_store((local.def_id, Some(*sym)), value);
                    }
                }
            }
            self.record_bind((local.def_id, None), init, local.ty.or(init.ty));
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        let deferred = self.depth > 0;
        match &expr.kind {
            HirExpressionKind::Path(def) => {
                self.uses.push(((*def, None), expr.span.start, deferred));
            }
            HirExpressionKind::Field(..) => {
                if let Some(place) = Self::place(expr) {
                    self.uses.push((place, expr.span.start, deferred));
                }
            }
            HirExpressionKind::Closure(_, _, _, body) => {
                // A closure body runs when the closure is called; its changes
                // and uses are deferred past every span-ordered bind.
                self.depth += 1;
                self.visit_expr(body);
                self.depth -= 1;
                return;
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let name = self.codegen.resolve_symbol(*method);
                if let Some(id) = IntrinsicId::from_canonical_key(name)
                    && DIVERGING_LIST_METHODS.contains(&id)
                    && receiver.ty.is_some_and(|ty| self.is_list_type(ty))
                    && let Some(place) = Self::place(receiver)
                {
                    self.changes.push(Change {
                        place,
                        at: expr.span.start,
                        deferred,
                        in_place: matches!(id, IntrinsicId::Sort | IntrinsicId::Reverse),
                    });
                }
                // A list stored into another collection (`rows.append(row)`,
                // `m.put(k, row)`) is the same list as the name it came from.
                if matches!(name, "appende" | "pone")
                    && let Some(place) = Self::place(receiver)
                    && let Some(stored) = args.last()
                {
                    self.record_field_store(place, &stored.expr);
                }
                // A method that grows a list field of its receiver changes
                // that field for every name that shares the list.
                if let Some(summary) = self.method_summary(receiver, *method)
                    && let Some((root, None)) = Self::place(receiver)
                {
                    let changed: Vec<Place> = summary
                        .changes
                        .iter()
                        .map(|field| (root, Some(*field)))
                        .collect();
                    for place in changed {
                        self.changes.push(Change {
                            place,
                            at: expr.span.start,
                            deferred,
                            in_place: matches!(name, "ordina" | "inverte"),
                        });
                    }
                }
                self.note_mut_arguments(args, expr.span.start, deferred);
            }
            HirExpressionKind::Call(_, _, args, _) => {
                self.note_mut_arguments(args, expr.span.start, deferred);
            }
            HirExpressionKind::Assign(target, value) => {
                match (&target.kind, Self::place(target)) {
                    (HirExpressionKind::Path(alias), _) => {
                        self.rebinds.push(Rebind {
                            def: *alias,
                            at: expr.span.start,
                            block_depth: self.block_depth,
                            deferred,
                        });
                        self.record_bind((*alias, None), value, target.ty.or(value.ty));
                    }
                    (_, Some(place)) => {
                        // A field or map-entry store aliases the stored list
                        // to the value's place.
                        self.record_field_store(place, value);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "alias_hazard_test.rs"]
mod alias_hazard_test;
