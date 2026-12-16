//! Function effects, call edges, and nested-closure capture demands for analyzed HIR.
//!
//! `analyze_function_facts` reads one module and its matching type arena, producing
//! a `FunctionFactTable` keyed by that module's definition IDs plus an optional
//! entry row. Analyzed-application construction carries this table to HIR and
//! MIR consumers; artifact loading can restore it with `FunctionFactTable::from_raw`.
//! Resolution and typechecking live elsewhere: method edges here are recovered
//! only for struct methods present in the same module and typed receivers.
//!
//! Every top-level function and struct method gets a row, even without a body.
//! Function failure propagates along unsuppressed calls; host materialization
//! is added afterward rather than seeding function-to-function propagation.
//! Async posture is not propagated through call edges. Closure bodies contribute
//! syntactic effects to the enclosing body, not independently invoked call-graph
//! nodes. Both branches and unreachable statements are walked: these are not
//! control-flow-sensitive execution summaries. Capture demands are collected in
//! a separate walk and sorted by definition ID; the entry row has no captures.
//!
//! This analysis does not mutate HIR, emit diagnostics, access files, or launch
//! processes. Missing method types or definitions leave an edge unrecorded, not
//! an error; callers must supply coherent analyzed HIR, arena-local IDs, and
//! terminating receiver-type wrappers. `analyzed_application.rs` packages the
//! results with the HIR; closure-environment construction remains a consumer's
//! responsibility.

use crate::{Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule,
    HirParam, HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use serde::{Deserialize, Serialize};

/// Strongest access a referencing closure demands from an outside binding.
///
/// Analysis gives consumption precedence over mutation, and mutation over reads.
/// Method receivers conservatively count as mutations without per-method effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaptureMode {
    /// Read-only / shared use (`de` posture).
    Read,
    /// Mutating use observed in a referencing closure body (`in` posture).
    Mutate,
    /// Consume/move demand (`ex` posture).
    Consume,
}

/// One captured name referenced from a closure body nested inside the
/// analyzed function: an enclosing local or parameter, a loop binder, or a
/// module item, together with the strongest access mode any referencing
/// closure demands.
///
/// Serialized with function facts so consumers can choose closure fields and
/// access posture without repeating capture analysis. This is an aggregate for
/// the enclosing function, not a separate environment layout for each closure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureFact {
    /// Referenced definition in the analyzed module's identity namespace.
    pub def_id: DefId,
    /// Strongest access demanded by closures referencing this definition.
    pub mode: CaptureMode,
}

/// Effect and call facts for one function, method, or entry body.
///
/// Serialized for downstream effect handling and reachability. The default
/// value is an empty row, not evidence that a body has been analyzed. Public
/// fields and artifact restoration do not enforce consistency with HIR.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
// WHY: the flags are independent, observable body facts (failure, async,
// generator, await); an enum would invent states the artifact can represent.
#[allow(clippy::struct_excessive_bools)]
pub struct FunctionFact {
    /// Direct unsuppressed `iace` in the body.
    pub direct_failure: bool,
    /// Function has a declared alternate exit, an unsuppressed throw, a
    /// transitively failable callee, or direct host materialization. The entry
    /// row uses only its direct throws and failable callees.
    pub may_fail: bool,
    /// Declared async posture or an analyzed await requirement. Calling an async
    /// function does not alone set this flag; declared generators do not acquire
    /// it from body awaits.
    pub is_async: bool,
    /// Declared generator posture; always false for the synthetic entry row.
    pub is_generator: bool,
    /// Await operation observed by the body walk, even inside handled regions.
    /// Function rows clear this for declared generators; entry rows do not.
    pub requires_await: bool,
    /// Unsuppressed direct path calls and resolvable local struct-method calls.
    /// Calls inside handled bodies are excluded; non-path callees and
    /// unresolved methods do not yield edges. A path can name a callable binding
    /// rather than an indexed function, so edge targets need not have table rows.
    /// An empty set is not proof that the body calls nothing.
    pub call_edges: FxHashSet<DefId>,
    /// Captures demanded by the closures nested in this body, derived from
    /// the closure bodies only (empty for functions without closures and for
    /// the entry row). Each entry is a name declared outside the referencing
    /// closure — a local or parameter of this function, a binding of an
    /// enclosing closure, a loop binder, or a module item — used inside it;
    /// the mode is the strongest access any referencing closure performs.
    /// Writes outside the referencing closures do not affect the mode.
    /// Computed rows sort by definition ID; restored rows retain supplied order.
    pub captures: Vec<CaptureFact>,
    /// Parameter access modes keyed by parameter definition ID; axis parameters
    /// map to owned mode. Empty for the entry row or a parameterless function.
    pub param_modes: FxHashMap<DefId, crate::SemanticParamMode>,
    /// Declared alternate-exit type in the matching type arena. `None` means
    /// no declared channel, not necessarily `may_fail == false`; entry has none.
    pub err_ty: Option<TypeId>,
}

/// Complete function-fact table for one analyzed unit.
///
/// The producer records functions and struct methods, not individual closure
/// expressions. Serialized rows can be restored without rerunning analysis;
/// callers must keep their IDs and type references coherent with the module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionFactTable {
    /// Function and method rows keyed by their definition IDs. Missing rows are
    /// absent facts, not implicit empty or non-failable functions.
    pub by_def: FxHashMap<DefId, FunctionFact>,
    /// Synthetic entry facts; `None` when the module has no entry body.
    pub entry: Option<FunctionFact>,
}

impl FunctionFactTable {
    /// Restore already-analyzed rows without validation or recomputation.
    ///
    /// The caller must supply facts, definition IDs, and embedded type IDs from
    /// the same analyzed module. `entry == None` means there is no entry row.
    #[must_use]
    pub fn from_raw(by_def: FxHashMap<DefId, FunctionFact>, entry: Option<FunctionFact>) -> Self {
        Self { by_def, entry }
    }

    /// Borrow a function or method row; `None` means the ID has no row.
    /// The synthetic entry is available through `entry`, not through an ID.
    #[must_use]
    pub fn get(&self, def_id: DefId) -> Option<&FunctionFact> {
        self.by_def.get(&def_id)
    }

    /// Iterate function and method rows in unspecified hash-map order.
    /// The synthetic entry is excluded.
    pub fn iter(&self) -> impl Iterator<Item = (DefId, &FunctionFact)> {
        self.by_def.iter().map(|(id, fact)| (*id, fact))
    }

    /// Collect definition IDs whose stored row has `may_fail` set.
    /// Empty means no recorded function or method is failable; entry is excluded.
    #[must_use]
    pub fn failable_defs(&self) -> FxHashSet<DefId> {
        self.by_def
            .iter()
            .filter(|(_, fact)| fact.may_fail)
            .map(|(id, _)| *id)
            .collect()
    }

    /// Number of function and method rows, excluding the optional entry row.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_def.len()
    }

    /// Whether both the definition map and the optional entry row are absent.
    /// Unlike `len() == 0`, this is false for a table containing only an entry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_def.is_empty() && self.entry.is_none()
    }

    /// Collect definition IDs with stored async posture, excluding the entry.
    #[must_use]
    pub fn async_defs(&self) -> FxHashSet<DefId> {
        self.by_def
            .iter()
            .filter_map(|(def_id, fact)| fact.is_async.then_some(*def_id))
            .collect()
    }

    /// Whether a function or method row exists, regardless of its effect flags.
    /// Consumers requiring complete facts can reject a missing row rather than
    /// treating it as a non-failable or synchronous function.
    #[must_use]
    pub fn has_fact(&self, def_id: DefId) -> bool {
        self.by_def.contains_key(&def_id)
    }
}

/// Compute rows for top-level functions, struct methods, and the optional entry.
///
/// Supply HIR and the `TypeTable` used to type its expressions. Function and
/// method rows include bodyless declarations; other item kinds are not indexed.
/// Definition IDs must uniquely identify declarations in this module: duplicate
/// IDs overwrite rows rather than producing a diagnostic. Call edges to IDs with
/// no local row are retained, but do not seed transitive failure propagation.
/// Missing receiver types or nonlocal methods silently omit method call edges.
/// Failure containment suppresses throws, host materialization, and call edges,
/// but does not suppress await requirements. No diagnostics are returned.
///
/// # Panics
///
/// Panics if a receiver type ID followed during method lookup is outside `types`.
#[must_use]
pub fn analyze_function_facts(hir: &HirModule, types: &TypeTable) -> FunctionFactTable {
    let method_index = collect_struct_method_defs(hir);
    let mut raw: FxHashMap<DefId, RawFnDeps> = FxHashMap::default();
    let mut declared_async = FxHashSet::default();
    let mut declared_generator = FxHashSet::default();
    let mut declared_err: FxHashMap<DefId, TypeId> = FxHashMap::default();
    let mut param_modes: FxHashMap<DefId, FxHashMap<DefId, crate::SemanticParamMode>> =
        FxHashMap::default();

    for_each_hir_function(hir, |def_id, func| {
        if func.is_async {
            declared_async.insert(def_id);
        }
        if func.is_generator {
            declared_generator.insert(def_id);
        }
        if let Some(err) = func.err_ty {
            declared_err.insert(def_id, err);
        }
        param_modes.insert(def_id, collect_param_modes(&func.params));

        let mut visitor = BodyVisitor {
            types,
            method_index: &method_index,
            deps: RawFnDeps::default(),
            suppressed: false,
        };
        if let Some(body) = &func.body {
            visitor.visit_block(body);
        }
        raw.insert(def_id, visitor.deps);
    });

    // Compute the least failure closure before adding per-body host effects.
    // Cycles without a throw or declared alternate exit do not seed failure.
    let failable = propagate_failable(&raw, &declared_err);

    let mut table = FunctionFactTable::default();
    for (def_id, deps) in raw {
        let may_fail = failable.contains(&def_id) || declared_err.contains_key(&def_id);
        // Generator posture is kept separate from promotion to async posture.
        let requires_await = deps.requires_await && !declared_generator.contains(&def_id);
        table.by_def.insert(
            def_id,
            FunctionFact {
                direct_failure: deps.direct_throw,
                may_fail,
                is_async: declared_async.contains(&def_id) || requires_await,
                is_generator: declared_generator.contains(&def_id),
                requires_await,
                call_edges: deps.calls,
                captures: Vec::new(),
                param_modes: param_modes.remove(&def_id).unwrap_or_default(),
                err_ty: declared_err.get(&def_id).copied(),
            },
        );
    }

    // The entry body gets its own row (failure, await and call edges only; its
    // `captures` stay empty). Closure captures are collected per function in
    // the second pass below.
    if let Some(entry) = &hir.entry {
        let mut visitor = BodyVisitor {
            types,
            method_index: &method_index,
            deps: RawFnDeps::default(),
            suppressed: false,
        };
        visitor.visit_block(entry);
        let entry_may_fail = visitor.deps.direct_throw
            || visitor
                .deps
                .calls
                .iter()
                .any(|c| failable.contains(c) || declared_err.contains_key(c));
        table.entry = Some(FunctionFact {
            direct_failure: visitor.deps.direct_throw,
            may_fail: entry_may_fail,
            is_async: hir.entry_is_async || visitor.deps.requires_await,
            is_generator: false,
            requires_await: visitor.deps.requires_await,
            call_edges: visitor.deps.calls,
            captures: Vec::new(),
            param_modes: FxHashMap::default(),
            err_ty: None,
        });
    }

    // Second pass: closure captures inside function bodies, derived from the
    // closure bodies only. A name is a capture when a nested closure
    // references it from outside that closure's own body; its mode is the
    // strongest access the referencing closures themselves perform — writes
    // (assignment, compound assignment, increment/decrement, `⇇` target,
    // method-call receiver) mutate, `own` moves consume, everything else
    // reads. Writes outside the referencing closures — in the function body
    // itself, or in a closure whose references do not reach past the
    // declaration — do not affect the mode. No per-method mutation facts
    // exist yet, so every method call on a captured name inside a referencing
    // closure counts as a mutate: fail closed, matching the shared capture
    // analysis. The entry row keeps no captures.
    for_each_hir_function(hir, |def_id, func| {
        let Some(body) = &func.body else {
            return;
        };
        let mut collector = ClosureCaptureCollector::default();
        for param in &func.params {
            collector.declared.insert(param.def_id, 0);
        }
        collector.visit_block(body);
        if let Some(fact) = table.by_def.get_mut(&def_id) {
            fact.captures = collector.finish();
        }
    });

    table
}

/// Unsuppressed body dependencies before call-graph failure propagation.
/// All definition IDs share the input module's namespace.
#[derive(Default)]
pub(crate) struct RawFnDeps {
    /// A throw outside a local failure-containment boundary.
    pub direct_throw: bool,
    /// Direct `ad` in body; makes this row failable but is not a propagation seed.
    pub direct_ad: bool,
    /// Direct callees outside failure-containment boundaries.
    pub calls: FxHashSet<DefId>,
    /// Await observed anywhere walked, including contained bodies.
    pub requires_await: bool,
}

/// Propagate throws and declared alternate exits backward through local calls.
///
/// Only definitions in `raw` seed the worklist. Host materialization is added
/// afterward and therefore cannot make its callers transitively failable.
/// Unknown callees contribute no seed; an empty result means no local row was
/// marked, not that arbitrary indirect or imported calls are infallible.
#[must_use]
pub(crate) fn propagate_failable(
    raw: &FxHashMap<DefId, RawFnDeps>,
    declared_err: &FxHashMap<DefId, TypeId>,
) -> FxHashSet<DefId> {
    // Reverse edges: callee → callers. Worklist visits each edge once (O(N+E))
    // instead of rescanning the full map each fixed-point iteration (O(D×N)).
    let mut callers: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    for (def_id, deps) in raw {
        for &callee in &deps.calls {
            callers.entry(callee).or_default().push(*def_id);
        }
    }

    let mut failable = FxHashSet::default();
    let mut worklist: Vec<DefId> = Vec::new();
    for (def_id, deps) in raw {
        // `iace` / declared ⇥ seed the worklist; propagation walks callers only.
        if (deps.direct_throw || declared_err.contains_key(def_id)) && failable.insert(*def_id) {
            worklist.push(*def_id);
        }
    }
    while let Some(callee) = worklist.pop() {
        let Some(cs) = callers.get(&callee) else {
            continue;
        };
        for &caller in cs {
            if failable.insert(caller) {
                worklist.push(caller);
            }
        }
    }
    // Host `ad` materialization is not a caller-propagation seed, so fac/cape
    // can catch FrameError without forcing every caller to declare ⇥.
    for (def_id, deps) in raw {
        if deps.direct_ad {
            failable.insert(*def_id);
        }
    }
    failable
}

/// Translate HIR access posture, treating axis parameters as owned values.
fn collect_param_modes(params: &[HirParam]) -> FxHashMap<DefId, crate::SemanticParamMode> {
    params
        .iter()
        .map(|param| {
            let mode = match param.mode {
                radix_hir::HirParamMode::Owned | radix_hir::HirParamMode::Axis => {
                    crate::SemanticParamMode::Owned
                }
                radix_hir::HirParamMode::Ref => crate::SemanticParamMode::Ref,
                radix_hir::HirParamMode::Mut => crate::SemanticParamMode::MutRef,
                radix_hir::HirParamMode::From => crate::SemanticParamMode::Move,
            };
            (param.def_id, mode)
        })
        .collect()
}

/// Struct definition and interned method name to local method definition.
type MethodDefIndex = FxHashMap<(DefId, Symbol), DefId>;

/// Index only methods declared by struct items in this module.
fn collect_struct_method_defs(hir: &HirModule) -> MethodDefIndex {
    let mut index = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            index.insert((item.def_id, method.func.name), method.def_id);
        }
    }
    index
}

/// Peel references, applications, and aliases; other receiver kinds have no
/// struct-method lookup here. Type IDs must belong to `types`.
fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Recover a local method edge from a typed receiver; missing types or absent
/// methods yield `None` rather than a semantic diagnostic.
fn resolve_method_call_def(
    method_index: &MethodDefIndex,
    receiver: &HirExpression,
    method: Symbol,
    types: &TypeTable,
) -> Option<DefId> {
    let receiver_ty = receiver.ty?;
    let struct_def = struct_def_from_type(receiver_ty, types)?;
    method_index.get(&(struct_def, method)).copied()
}

/// Syntactic effect walk with dynamically scoped failure containment.
/// Nested closures contribute to the enclosing body's effects in this walk.
struct BodyVisitor<'a> {
    /// Same-run arena used only to recover nominal receiver identities.
    types: &'a TypeTable,
    /// Local struct methods; imported and non-struct methods are not resolved here.
    method_index: &'a MethodDefIndex,
    /// Accumulated body effects, independent of branch reachability.
    deps: RawFnDeps,
    /// Whether local containment suppresses this region's failure contributions.
    suppressed: bool,
}

impl BodyVisitor<'_> {
    /// Restore the enclosing containment state after visiting a handled region.
    /// Await collection is independent of this flag.
    fn with_suppressed(&mut self, suppressed: bool, f: impl FnOnce(&mut Self)) {
        let previous = self.suppressed;
        self.suppressed = suppressed;
        f(self);
        self.suppressed = previous;
    }

    fn visit_recovered_conversion_source(&mut self, source: &HirExpression) {
        match &source.kind {
            HirExpressionKind::Route { opener, .. } => {
                if let Some(opener) = opener {
                    self.visit_expr(opener);
                }
            }
            _ => self.visit_expr(source),
        }
    }
}

impl HirVisitor for BodyVisitor<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Throw(_) => {
                if !self.suppressed {
                    self.deps.direct_throw = true;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Route { .. } => {
                if !self.suppressed {
                    self.deps.direct_ad = true;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if !self.suppressed
                    && let HirExpressionKind::Path(def_id) = &callee.kind
                {
                    self.deps.calls.insert(*def_id);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                if !self.suppressed
                    && let Some(method_def) =
                        resolve_method_call_def(self.method_index, receiver, *method, self.types)
                {
                    self.deps.calls.insert(method_def);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::LegacySuspend(_) => {
                // Legacy generic carrier; new source lowers to Yield or a
                // distinct await operation before function facts run.
                walk_expr(self, expr);
            }
            HirExpressionKind::ReturnAwait(_) | HirExpressionKind::Await(_) => {
                // Distinct await operations — always require async context.
                self.deps.requires_await = true;
                walk_expr(self, expr);
            }
            HirExpressionKind::Yield(_) => {
                // Yield-only — does not require async context.
                walk_expr(self, expr);
            }
            HirExpressionKind::Handled { body, catch } => {
                // A handler is outside its own containment boundary but still
                // inside any enclosing one; preserve the previous flag there.
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
                self.visit_block(&catch.body);
            }
            // A `capta` trap captures every alternate exit inside its
            // body into the trap value — the enclosing function stays
            // non-failable.
            HirExpressionKind::Trap(body) => {
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
            }
            // `call ⊥ default` contains the call's failure; the
            // default is evaluated outside the boundary.
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
                self.visit_expr(default);
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            } => {
                if let Some(recovery) = recovery {
                    self.visit_recovered_conversion_source(source);
                    self.visit_expr(recovery);
                } else {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                if let Some(recovery) = recovery {
                    self.visit_expr(target);
                    self.visit_recovered_conversion_source(source);
                    self.visit_expr(recovery);
                } else {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                if let Some(catch) = then_catch {
                    // Same containment as `fac`/`cape`: a then-arm throw is
                    // the catch's local channel, not the enclosing function.
                    self.with_suppressed(true, |visitor| visitor.visit_block(then_block));
                    self.visit_block(&catch.body);
                } else {
                    self.visit_block(then_block);
                }
                if let Some(else_block) = else_block {
                    self.visit_block(else_block);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Write and move classes observed while walking a callable body.
///
/// `written` records assignment, conversion-assignment, increment/decrement,
/// method-call receiver, and `⇇` copy-into roots. `moved` records `own`-marked
/// call arguments. Both are keyed by the root binding definition.
#[derive(Default)]
pub(crate) struct CaptureMutations {
    /// Root bindings written through any supported place projection.
    written: FxHashSet<DefId>,
    /// Direct path arguments with an explicit ownership marker.
    moved: FxHashSet<DefId>,
}

impl CaptureMutations {
    /// Record only this expression's writes and marked moves; the caller owns
    /// recursive traversal so the same helper can serve different visitors.
    pub(crate) fn note_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. } => self.note_place(target),
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.note_place(receiver);
                self.note_moves(args);
            }
            HirExpressionKind::Call(_, _, args, _) => self.note_moves(args),
            _ => {}
        }
    }

    /// Record statement-only increment/decrement writes without walking children.
    pub(crate) fn note_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.note_place(&inc_dec.target);
        }
    }

    /// The strongest access mode the walked body demands directly: a move out
    /// is a consume, any recorded write is a mutate, otherwise a read.
    pub(crate) fn mode(&self, def_id: DefId) -> CaptureMode {
        if self.moved.contains(&def_id) {
            CaptureMode::Consume
        } else if self.written.contains(&def_id) {
            CaptureMode::Mutate
        } else {
            CaptureMode::Read
        }
    }

    /// Collapse field/index writes to their root binding; other place forms do
    /// not establish a root in this analysis.
    fn note_place(&mut self, place: &HirExpression) {
        match &place.kind {
            HirExpressionKind::Path(def_id) => {
                self.written.insert(*def_id);
            }
            HirExpressionKind::Field(base, _) | HirExpressionKind::Index(base, _) => {
                self.note_place(base);
            }
            _ => {}
        }
    }

    /// Only an explicitly owned argument that is a direct path records a move.
    fn note_moves(&mut self, args: &[radix_hir::HirCallArg]) {
        for arg in args {
            if arg.marker == Some(HirArgMarker::Own)
                && let HirExpressionKind::Path(def_id) = &arg.expr.kind
            {
                self.moved.insert(*def_id);
            }
        }
    }
}

/// Collects, per enclosing function, the captures its nested closures demand.
///
/// One walk over the function body tracks a closure depth. Every definition
/// introduced along the way — function parameters (depth 0), locals, loop
/// binders, pattern bindings, `cape` handler bindings, and closure parameters
/// — is recorded through `visit_def` at the depth where it is declared, so a
/// binder introduced inside a closure body is never a capture of that
/// closure. Module items are never visited from a function body and so have
/// no declaration record; a reference to one from inside a closure
/// (depth > 0) captures it while a reference from the function body itself
/// does not.
///
/// Writes and moves are recorded with the depth at which they happen, so a
/// capture's mode reflects only the work done by the closures that reference
/// the name — never writes sitting elsewhere in the enclosing function.
#[derive(Default)]
struct ClosureCaptureCollector {
    /// Number of enclosing closure expressions; the function body is depth zero.
    depth: u32,
    /// Declaration depth; absent definitions are treated as module-level names.
    declared: FxHashMap<DefId, u32>,
    /// Greatest depth of a path reference, used to identify names crossing a boundary.
    deepest_use: FxHashMap<DefId, u32>,
    /// Greatest write depth, compared with declaration depth when choosing a mode.
    deepest_write: FxHashMap<DefId, u32>,
    /// Greatest depth of a marked move, with precedence over writes at finalization.
    deepest_move: FxHashMap<DefId, u32>,
}

impl ClosureCaptureCollector {
    /// Retain the deepest reference so outer-body reads cannot hide a capture.
    fn note_use(&mut self, def_id: DefId) {
        let deepest = self.deepest_use.entry(def_id).or_insert(self.depth);
        *deepest = (*deepest).max(self.depth);
    }

    /// Attribute a projected write to the root at the current closure depth.
    fn note_write(&mut self, place: &HirExpression) {
        match &place.kind {
            HirExpressionKind::Path(def_id) => {
                let deepest = self.deepest_write.entry(*def_id).or_insert(self.depth);
                *deepest = (*deepest).max(self.depth);
            }
            HirExpressionKind::Field(base, _) | HirExpressionKind::Index(base, _) => {
                self.note_write(base);
            }
            _ => {}
        }
    }

    /// Only an explicitly owned argument that is a direct path records a move.
    fn note_moves(&mut self, args: &[radix_hir::HirCallArg]) {
        for arg in args {
            if arg.marker == Some(HirArgMarker::Own)
                && let HirExpressionKind::Path(def_id) = &arg.expr.kind
            {
                let deepest = self.deepest_move.entry(*def_id).or_insert(self.depth);
                *deepest = (*deepest).max(self.depth);
            }
        }
    }

    /// Captures: names referenced strictly deeper than their declaration,
    /// each with the strongest access the referencing closures perform.
    /// Sorting makes serialized capture order independent of hash iteration.
    fn finish(self) -> Vec<CaptureFact> {
        let Self {
            declared,
            deepest_use,
            deepest_write,
            deepest_move,
            ..
        } = self;
        let mut captures: Vec<CaptureFact> = deepest_use
            .into_iter()
            .filter_map(|(def_id, used_at)| {
                let declared_at = declared.get(&def_id).copied().unwrap_or(0);
                (used_at > declared_at).then(|| {
                    let mode = if deepest_move
                        .get(&def_id)
                        .is_some_and(|at| *at > declared_at)
                    {
                        CaptureMode::Consume
                    } else if deepest_write
                        .get(&def_id)
                        .is_some_and(|at| *at > declared_at)
                    {
                        CaptureMode::Mutate
                    } else {
                        CaptureMode::Read
                    };
                    CaptureFact { def_id, mode }
                })
            })
            .collect();
        captures.sort_by_key(|capture| capture.def_id.0);
        captures
    }
}

impl HirVisitor for ClosureCaptureCollector {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.declared.insert(def_id, self.depth);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.note_use(*def_id),
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. } => self.note_write(target),
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.note_write(receiver);
                self.note_moves(args);
            }
            HirExpressionKind::Call(_, _, args, _) => self.note_moves(args),
            HirExpressionKind::Closure(params, _, _, body) => {
                // The shared walker would revisit this body at the restored
                // depth; handle parameters and children here and return instead.
                self.depth += 1;
                for param in params {
                    self.declared.insert(param.def_id, self.depth);
                }
                self.visit_expr(body);
                self.depth -= 1;
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.note_write(&inc_dec.target);
        }
        if let HirStatementKind::Local(local) = &stmt.kind {
            self.declared.insert(local.def_id, self.depth);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }
}

/// Share the same row-producing item coverage across effect and capture passes.
/// Closures and functions embedded in other item kinds do not get their own row.
fn for_each_hir_function<'a, F>(hir: &'a HirModule, mut visit: F)
where
    F: FnMut(DefId, &'a HirFunction),
{
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visit(item.def_id, func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visit(method.def_id, &method.func);
                }
            }
            _ => {}
        }
    }
}
