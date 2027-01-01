//! Binding-level initialization and write-discipline checks over typed HIR.
//!
//! Reads a module with its resolver, type arena, and interner after borrow/mode analysis. A
//! transient map from root `DefId` to `InitState` checks reads of tracked locals and parameters;
//! companion sets distinguish write-once names, repointable parameters, and `sponte` slots exempt
//! from read checks. A preliminary `method_receiver_mutation` scan identifies class methods that
//! mutate receivers. Constants, functions, methods, and the module entry are visited without
//! changing HIR or arenas.
//!
//! Initialization joins retain only facts true on every modeled path. Failable-promise
//! obligations use the opposite join: a pending value on any continuing path wins.
//! Promise frames are callable-local, so closure construction does not read or write
//! captured obligations. Returns report the current frame after evaluating their value.
//!
//! This is structured traversal, not a complete CFG proof. Initialization still walks
//! loops once and visits text after exits. Promise tracking additionally models branch
//! skips and loop-carried obligations; fields are not tracked independently.
//!
//! Violations accumulate as structured semantic errors; no partial state table is exported. The
//! coordinator appends them before exhaustiveness and return-path analysis. This pass does not read
//! files, execute code, or invoke tools, and it does not invalidate initialized state after moves
//! already checked by borrow analysis.

use super::exhaustive::{
    collect_all_enum_variants, combined_policy_domains, discerne_definitely_covered,
    policy_dispatch_definitely_covered, policy_domains_from_params,
};
use super::method_receiver_mutation::{self, MutatingMethods};
use super::normal_exit::{ExitAnalysis, Exits};
use crate::init_state::{InitState, PromiseState, join_pending};
use crate::{Resolver, SemanticError, SemanticErrorKind, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction, HirItem, HirItemKind,
    HirLocal, HirMatchArm, HirModule, HirParam, HirParamMode, HirPattern, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Symbol};

use radix_diagnostics::DiagnosticId;

// Central-registry diagnostic IDs distinguish assignment discipline from typecheck's lvalue/type errors.
const ISSUE_IMMUTABLE_SECOND_ASSIGNMENT: DiagnosticId = DiagnosticId::ImmutableSecondAssignment;
/// The left side of `⇇` is rooted in a binding classified as write-once.
const ISSUE_COPY_INTO_TARGET_IMMUTABLE: DiagnosticId = DiagnosticId::CopyIntoTargetImmutable;
const ISSUE_MUTATING_METHOD_ON_IMMUTABLE: DiagnosticId =
    DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver;
const ISSUE_POSSIBLY_UNINITIALIZED: DiagnosticId = DiagnosticId::PossiblyUninitialized;

/// Check tracked reads, deferred initialization, and immutable writes in a typed module.
///
/// Supply HIR, resolver, types, and interner from the same analysis, after typecheck and
/// borrow/mode checking. Root definition IDs identify entire bindings, not individual fields or
/// array elements. The pass resets binding state between functions, methods, constants, and the
/// entry, retaining diagnostics across all of them. Bodyless functions register parameters but have
/// no body to check. No HIR or shared arena is mutated, and no initialization facts are returned on
/// success.
///
/// `Ok(())` means no finding under the structured traversal described in the module header. In
/// particular, this is not a loop fixed-point analysis or a closure-capture initialization proof.
///
/// # Errors
///
/// Returns accumulated `UseBeforeInit`, `ImmutableAssignment`, `AssignToImmutableBorrow`, and
/// `FailablePromiseDropped` diagnostics, with issue arguments distinguishing the rejected use or
/// write. Ordinary tracked reads require `Assigned`; `sponte` slots and definitions absent from the
/// state map are exempt.
/// Findings do not stop the walk: even a refused store may mark a tracked root assigned, so a
/// later read need not produce another initialization finding. Callers must reject the
/// error-bearing result rather than infer that its eventual state was legal.
///
/// # Panics
///
/// Type and symbol handles inspected by the receiver-mutation scan and checker must belong to
/// `types` and `interner`. Their arena lookups can panic for incoherent caller-provided state;
/// recursive type-wrapper chains used by classification must terminate.
pub fn analyze(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    analyze_with_throw_sites(hir, resolver, types, interner, &FxHashSet::default())
}

/// Analyze using typecheck's synchronous alternate-exit sites.
pub fn analyze_with_throw_sites(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    throw_sites: &FxHashSet<radix_hir::HirId>,
) -> Result<(), Vec<SemanticError>> {
    let mutating = method_receiver_mutation::collect(hir, types, interner);
    let mut checker = DefiniteAssignmentChecker::new(types, resolver, interner, mutating);
    checker.throw_sites.clone_from(throw_sites);
    checker.enum_variants = collect_all_enum_variants(hir, resolver);
    checker.check_program(hir);

    if !checker.errors.is_empty() {
        return Err(checker.errors);
    }
    Ok(())
}

#[derive(Default)]
struct PromiseLoopFrame {
    owner: Option<radix_hir::HirId>,
    breaks: Option<FxHashMap<DefId, PromiseState>>,
    continues: Option<FxHashMap<DefId, PromiseState>>,
}

/// Per-run diagnostics and per-callable binding facts.
struct DefiniteAssignmentChecker<'a> {
    /// Absent means untracked, not unassigned; only explicitly introduced slots are checked.
    states: FxHashMap<DefId, InitState>,
    promises: FxHashMap<DefId, PromiseState>,
    promise_spans: FxHashMap<DefId, radix_lexer::Span>,
    promise_types: FxHashMap<DefId, Option<radix_types::TypeId>>,
    promise_loops: Vec<PromiseLoopFrame>,
    promise_handlers: Vec<Option<FxHashMap<DefId, PromiseState>>>,
    throw_sites: FxHashSet<radix_hir::HirId>,
    promise_reported: FxHashSet<DefId>,
    promise_reachable: bool,
    /// Parameters whose reads are permitted even without an observed assignment.
    sponte_slots: FxHashSet<DefId>,
    /// Immutable locals and selected non-exclusive parameters. Parameter entries also occur in
    /// `repointable`, which changes enforcement from second-write rejection to through-write
    /// rejection.
    write_once: FxHashSet<DefId>,
    /// Parameter names allowed to be rebound; through-write policy is separate from rebinding.
    repointable: FxHashSet<DefId>,
    /// Retained when callable-local facts are reset, so all visited bodies contribute findings.
    errors: Vec<SemanticError>,
    /// Complete known variant lists for handler exit coverage.
    enum_variants: FxHashMap<DefId, Vec<DefId>>,
    /// Active bounded `via` policy domains for the current function/method.
    policy_domains: FxHashMap<radix_lexer::Symbol, Vec<radix_lexer::Symbol>>,
    /// Type table for tensor/matrix coordinate-bracket mutation classification.
    types: &'a TypeTable,
    /// Definition metadata used to name an immutable receiver in a method-call diagnostic.
    resolver: &'a Resolver,
    /// Same-run spelling table for method classification and diagnostic binding/method names.
    interner: &'a Interner,
    /// Class methods whose body changes the receiver in place.
    mutating_methods: MutatingMethods,
}

impl<'a> DefiniteAssignmentChecker<'a> {
    /// Start with no tracked bindings and borrow the same-run arenas and mutation summary.
    fn new(
        types: &'a TypeTable,
        resolver: &'a Resolver,
        interner: &'a Interner,
        mutating_methods: MutatingMethods,
    ) -> Self {
        Self {
            resolver,
            interner,
            mutating_methods,
            enum_variants: FxHashMap::default(),
            policy_domains: FxHashMap::default(),
            states: FxHashMap::default(),
            promises: FxHashMap::default(),
            promise_spans: FxHashMap::default(),
            promise_types: FxHashMap::default(),
            promise_loops: Vec::new(),
            promise_handlers: Vec::new(),
            throw_sites: FxHashSet::default(),
            promise_reported: FxHashSet::default(),
            promise_reachable: true,
            sponte_slots: FxHashSet::default(),
            write_once: FxHashSet::default(),
            repointable: FxHashSet::default(),
            errors: Vec::new(),
            types,
        }
    }

    /// Analyze item bodies and then the entry; entry bindings have no enclosing function scope.
    fn check_program(&mut self, hir: &HirModule) {
        for item in &hir.items {
            self.check_item(item);
        }

        if let Some(entry) = &hir.entry {
            self.reset();
            self.check_block(entry);
            self.report_promises();
        }
    }

    /// Keep each callable or constant independent; type-only items need no expression-state walk.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => {
                self.check_function(func, policy_domains_from_params(&func.type_params));
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    let domains =
                        combined_policy_domains(&strukt.type_params, &method.func.type_params);
                    self.check_function(&method.func, domains);
                }
            }
            HirItemKind::Constant(const_item) => {
                self.reset();
                self.visit_expr(&const_item.value);
            }
            _ => {}
        }
    }

    /// Seed caller-provided parameters; synthetic CLI arguments are initialized even when `sponte`.
    fn check_function(
        &mut self,
        func: &HirFunction,
        policy_domains: FxHashMap<radix_lexer::Symbol, Vec<radix_lexer::Symbol>>,
    ) {
        if func.field_walk_template {
            return;
        }
        self.reset();
        self.policy_domains = policy_domains;
        for param in &func.params {
            self.register_param(param);
        }
        if let Some(cli_args) = &func.cli_args {
            self.register_param(cli_args);
            self.mark_assigned(cli_args.def_id);
        }
        if let Some(body) = &func.body {
            self.check_block(body);
            self.report_promises();
        }
    }

    /// Forget binding-local facts, but preserve arenas, the method summary, and accumulated errors.
    fn reset(&mut self) {
        self.states.clear();
        self.promises.clear();
        self.promise_spans.clear();
        self.promise_types.clear();
        self.promise_loops.clear();
        self.promise_handlers.clear();
        self.promise_reported.clear();
        self.promise_reachable = true;
        self.sponte_slots.clear();
        self.write_once.clear();
        self.repointable.clear();
        self.policy_domains.clear();
    }

    /// Classify a parameter's write policy and seed its initial read state.
    fn register_param(&mut self, param: &HirParam) {
        self.track_binding(param.def_id);
        if matches!(param.mode, HirParamMode::Owned | HirParamMode::From)
            && matches!(
                self.types.get(param.ty),
                radix_types::Type::PromiseFailable(..)
            )
        {
            self.promise_spans.insert(param.def_id, param.span);
            self.promise_types.insert(param.def_id, Some(param.ty));
            self.promises.insert(param.def_id, PromiseState::Pending);
        }
        // Writable `In` parameters and exclusive-value types bypass this restriction. Explicit `De`
        // references leave through-write rejection to borrow checking; other non-exclusive modes
        // permit callee-local rebinding but are added to write_once to refuse writes through them.
        if !matches!(param.mode, HirParamMode::Mut) && !self.types.is_exclusive_value(param.ty) {
            if matches!(param.mode, HirParamMode::Ref) {
                self.repointable.insert(param.def_id);
            } else {
                self.write_once.insert(param.def_id);
                self.repointable.insert(param.def_id);
            }
        }
        if param.sponte {
            self.sponte_slots.insert(param.def_id);
        } else {
            self.mark_assigned(param.def_id);
        }
    }

    /// Preserve statement order, then inspect the optional value-producing tail once.
    /// No lexical-state pop is needed for reads: resolution already gives each binding a unique ID.
    fn check_block(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.check_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            self.visit_expr(expr);
        }
    }

    /// Inspect reads even after exits; this traversal does not maintain reachability state.
    fn check_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.check_local(local, stmt.span),
            HirStatementKind::Expr(expr) => self.visit_expr(expr),
            HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
                if let Some(expr) = value {
                    self.visit_expr(expr);
                }
                self.report_promises();
                self.promise_reachable = false;
            }
            HirStatementKind::ReduceNext(expr) => self.visit_expr(expr),
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Pass => {}
            HirStatementKind::Break(target) | HirStatementKind::Continue(target) => {
                if self.promise_reachable {
                    let is_break = matches!(stmt.kind, HirStatementKind::Break(_));
                    let frame = match target {
                        None => self.promise_loops.last_mut(),
                        Some(target) => target.target_id.and_then(|id| {
                            let owner = super::normal_exit::control_target_owner(id);
                            self.promise_loops
                                .iter_mut()
                                .rev()
                                .find(|frame| frame.owner == Some(owner))
                        }),
                    };
                    if let Some(frame) = frame {
                        let slot = if is_break {
                            &mut frame.breaks
                        } else {
                            &mut frame.continues
                        };
                        *slot = Some(match slot.take() {
                            Some(previous) => join_promise_maps(previous, self.promises.clone()),
                            None => self.promises.clone(),
                        });
                        self.promise_reachable = false;
                    } else if target.is_some() {
                        self.promise_reachable = false;
                    }
                }
            }
            HirStatementKind::IncDec(inc_dec) => self.op_assign(&inc_dec.target),
            // Each guard body is optional for this analysis, even if it terminates at runtime.
            // Later clauses inherit the join rather than only the paths that reached them.
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.visit_expr(&clause.cond);
                    // Guard success and the skipped clause must start from the same state. Moving
                    // the map avoids an extra clone before run_branches makes independent copies.
                    let incoming = std::mem::take(&mut self.states);
                    self.states = self.run_branches(2, incoming, |checker, index| {
                        if index == 0 {
                            checker.check_block(&clause.body);
                            checker.exits().block(&clause.body).has(Exits::NORMAL)
                        } else {
                            true
                        }
                    });
                }
            }
        }
    }

    /// Track a local before its initializer so a self-read is diagnosed as uninitialized.
    /// Runtime-provided slots are initialized externally and their initializers are not visited.
    fn check_local(&mut self, local: &HirLocal, span: radix_lexer::Span) {
        self.track_binding(local.def_id);
        // WHY: `fixum` (!mutable) locals are write-once — they may be declared
        // without an initializer and assigned exactly once later. `varia`
        // (mutable) locals are freely reassignable.
        if !local.mutable {
            self.write_once.insert(local.def_id);
        }
        if local.runtime_provided {
            self.mark_assigned(local.def_id);
            return;
        }
        let name_hole = self
            .interner
            .strings()
            .get(local.name.0 as usize)
            .is_some_and(|name| name == "?");
        let ty = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty));
        if !name_hole && !local.is_await {
            self.promise_spans.insert(local.def_id, span);
            self.promise_types.insert(local.def_id, ty);
        }
        if let Some(init) = &local.init {
            self.visit_expr(init);
            if local.is_await
                && init.ty.is_some_and(|ty| {
                    matches!(self.types.get(ty), radix_types::Type::PromiseFailable(..))
                })
            {
                self.record_promise_throw();
            }
            if !self.exits().expr(init).has(Exits::NORMAL) {
                return;
            }
            self.mark_assigned(local.def_id);
            if self.promise_reachable
                && !name_hole
                && !local.is_await
                && ty.is_some_and(|ty| {
                    matches!(self.types.get(ty), radix_types::Type::PromiseFailable(..))
                })
            {
                self.report_promise(local.def_id);
                self.promises.insert(local.def_id, PromiseState::Pending);
            }
        }
    }

    fn report_promise(&mut self, id: DefId) {
        if self.promise_reachable
            && self.promises.get(&id) == Some(&PromiseState::Pending)
            && self.promise_reported.insert(id)
            && let Some(span) = self.promise_spans.get(&id).copied()
        {
            self.error(
                SemanticErrorKind::TypeMismatch,
                DiagnosticId::FailablePromiseDropped,
                span,
            );
        }
    }

    fn report_promises(&mut self) {
        let ids: Vec<_> = self.promises.keys().copied().collect();
        for id in ids {
            self.report_promise(id);
        }
    }

    // A replay contributes only promise effects; preserve the single-pass
    // initialization and write-policy walk and discard its other diagnostics.
    fn promise_only(&mut self, body: impl FnOnce(&mut Self)) {
        let states = self.states.clone();
        let sponte = self.sponte_slots.clone();
        let write_once = self.write_once.clone();
        let repointable = self.repointable.clone();
        let error_start = self.errors.len();
        body(self);
        let replay_errors = self.errors.split_off(error_start);
        for error in replay_errors {
            if error.diagnostic_id == Some(DiagnosticId::FailablePromiseDropped)
                && !self
                    .errors
                    .iter()
                    .any(|old| old.diagnostic_id == error.diagnostic_id && old.span == error.span)
            {
                self.errors.push(error);
            }
        }
        self.states = states;
        self.sponte_slots = sponte;
        self.write_once = write_once;
        self.repointable = repointable;
    }

    // Replay a loop body with obligations carried from a prior iteration. The
    // ordinary initialization walk remains single-pass; replay retains only
    // promise diagnostics and restores its other mutable analysis state.
    fn promise_loop(
        &mut self,
        owner: Option<radix_hir::HirId>,
        zero_trip: bool,
        mut body: impl FnMut(&mut Self),
    ) {
        let incoming = self.promises.clone();
        let incoming_reachable = self.promise_reachable;
        self.promise_loops.push(PromiseLoopFrame {
            owner,
            ..Default::default()
        });
        body(self);
        let mut carried = self.promise_reachable.then(|| self.promises.clone());
        if let Some(continued) = self
            .promise_loops
            .last_mut()
            .and_then(|frame| frame.continues.take())
        {
            carried = Some(match carried {
                Some(state) => join_promise_maps(state, continued),
                None => continued,
            });
        }
        if let Some(first) = carried.clone() {
            self.promises = join_promise_maps(incoming.clone(), first);
            self.promise_reachable = true;
            self.promise_only(|checker| body(checker));
            if self.promise_reachable {
                carried = Some(match carried.take() {
                    Some(state) => join_promise_maps(state, self.promises.clone()),
                    None => self.promises.clone(),
                });
            }
        }
        let frame = self.promise_loops.pop().unwrap_or_default();
        let mut exits = if zero_trip { carried } else { None };
        for path in [
            frame.breaks,
            if zero_trip { frame.continues } else { None },
            zero_trip.then_some(incoming).filter(|_| incoming_reachable),
        ]
        .into_iter()
        .flatten()
        {
            exits = Some(match exits {
                Some(state) => join_promise_maps(state, path),
                None => path,
            });
        }
        self.promise_reachable = exits.is_some();
        self.promises = exits.unwrap_or_default();
    }

    /// Introduce an unassigned slot without discarding any state already associated with its ID.
    fn track_binding(&mut self, def_id: DefId) {
        self.states.entry(def_id).or_default();
    }

    /// Mark an existing slot initialized; writes must not accidentally begin tracking global names.
    fn mark_assigned(&mut self, def_id: DefId) {
        if !self.states.contains_key(&def_id) {
            return;
        }
        self.states.insert(def_id, InitState::Assigned);
    }

    /// Enforce the write policy without updating initialization state.
    ///
    /// A write-once local permits its first assignment, but `Assigned` and `MaybeAssigned` both
    /// reject another. Repointable parameters instead permit bare-path rebinding and reject writes
    /// through projections. `repoint` must describe the actual target, not just its root identity.
    fn enforce_write_once(&mut self, def_id: DefId, span: radix_lexer::Span, repoint: bool) {
        if !self.write_once.contains(&def_id) {
            return;
        }
        // Re-pointing a parameter name is legal (callee-local); only a write
        // through it is refused.
        if self.repointable.contains(&def_id) {
            if !repoint {
                self.error(
                    SemanticErrorKind::AssignToImmutableBorrow,
                    DiagnosticId::AssignToFromParameter,
                    span,
                );
            }
            return;
        }
        if matches!(
            self.states.get(&def_id).copied(),
            Some(InitState::Unassigned) | None
        ) {
            return;
        }
        self.error(
            SemanticErrorKind::ImmutableAssignment,
            ISSUE_IMMUTABLE_SECOND_ASSIGNMENT,
            span,
        );
    }

    /// Reject known in-place class methods on receivers rooted directly in a write-once name.
    ///
    /// Non-null wrappers are peeled, but field/index receivers are not resolved to a root here.
    /// Method identity comes from the receiver class and interned method name; unknown receiver
    /// types or methods absent from the preliminary summary are not diagnosed by this check.
    fn check_mutating_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        span: radix_lexer::Span,
    ) {
        let HirExpressionKind::Path(def_id) =
            &method_receiver_mutation::unwrap_non_null(receiver).kind
        else {
            return;
        };
        if !self.write_once.contains(def_id) {
            return;
        }
        let Some(def) = receiver
            .ty
            .and_then(|ty| method_receiver_mutation::class_def(self.types, ty))
        else {
            return;
        };
        if !self.mutating_methods.contains(&(def, method)) {
            return;
        }
        let binding = self
            .resolver
            .get_symbol(*def_id)
            .map_or("value", |symbol| self.interner.resolve(symbol.name))
            .to_owned();
        self.errors.push(
            SemanticError::from_id(
                ISSUE_MUTATING_METHOD_ON_IMMUTABLE,
                SemanticErrorKind::ImmutableAssignment,
                span,
            )
            .with_arg("binding", binding)
            .with_arg("method", self.interner.resolve(method)),
        );
    }

    /// Require definite initialization only for tracked, non-`sponte` bindings.
    fn read_binding(&mut self, def_id: DefId, span: radix_lexer::Span) {
        if self.promise_reachable
            && let Some(state) = self.promises.get_mut(&def_id)
        {
            *state = PromiseState::Consumed;
        }
        if self.sponte_slots.contains(&def_id) {
            return;
        }
        let Some(state) = self.states.get(&def_id).copied() else {
            return;
        };
        if !state.is_definitely_initialized() {
            self.error(
                SemanticErrorKind::UseBeforeInit,
                ISSUE_POSSIBLY_UNINITIALIZED,
                span,
            );
        }
    }

    /// Validate a store target after its value has been read, then initialize the whole root unless
    /// it is a coordinate-bracket mutation. Indices are reads; projection bases are not read as
    /// ordinary rvalues here. Fields/elements do not have independent state: a non-tensor projected
    /// store marks the root, and this walk does not prove that all of its components were written.
    fn assign_binding(&mut self, target: &HirExpression) {
        if let Some(def_id) = Self::root_def_id(target) {
            self.check_projection_inputs(target);
            // Coordinate-bracket receivers use in-place writes rather than rebinding. The shared
            // helper recognizes tensors and matrices from the typecheck attachment, keeping this
            // choice aligned with bracket lowering rather than scalar/struct write-once policy.
            // This path neither enforces write-once nor marks the root initialized.
            if !self.is_tensor_index_mutation(target) {
                let repoint = matches!(target.kind, HirExpressionKind::Path(_));
                self.enforce_write_once(def_id, target.span, repoint);
                self.mark_assigned(def_id);
            }
        } else {
            self.visit_expr(target);
        }
    }

    /// Whether `target` is an index into a tensor or matrix coordinate-bracket receiver.
    /// The shared classifier peels access markers and aliases. These targets bypass both root
    /// write-once enforcement and the initialization transition; missing receiver types do not.
    fn is_tensor_index_mutation(&self, target: &HirExpression) -> bool {
        let HirExpressionKind::Index(object, _) = &target.kind else {
            return false;
        };
        object
            .ty
            .is_some_and(|ty| crate::tensor_bracket::is_coordinate_bracket_receiver(self.types, ty))
    }

    /// Read-modify-write of an lvalue: visit projection inputs once, read the
    /// root binding, then mark it assigned. Used by increment/decrement statements.
    fn op_assign(&mut self, target: &HirExpression) {
        if let Some(def_id) = Self::root_def_id(target) {
            self.check_projection_inputs(target);
            self.read_binding(def_id, target.span);
            let repoint = matches!(target.kind, HirExpressionKind::Path(_));
            self.enforce_write_once(def_id, target.span, repoint);
            self.mark_assigned(def_id);
        } else {
            self.visit_expr(target);
        }
    }

    /// Pattern-bound values exist on arm entry, before any read of the arm body.
    fn assign_pattern_bindings(&mut self, patterns: &[HirPattern]) {
        for pattern in patterns {
            self.assign_pattern_binding(pattern);
        }
    }

    /// Seed bindings recursively, including aliases, variant payloads, and type-test bindings.
    /// Every alternative is walked; upstream pattern validation owns consistency across
    /// alternatives.
    fn assign_pattern_binding(&mut self, pattern: &HirPattern) {
        match pattern {
            HirPattern::Binding(def_id, _) => {
                self.track_binding(*def_id);
                self.mark_assigned(*def_id);
            }
            HirPattern::Alias(def_id, _, inner) => {
                self.track_binding(*def_id);
                self.mark_assigned(*def_id);
                self.assign_pattern_binding(inner);
            }
            HirPattern::Variant(_, patterns) | HirPattern::Or(patterns) => {
                for pattern in patterns {
                    self.assign_pattern_binding(pattern);
                }
            }
            HirPattern::TypeTest { binding, .. } | HirPattern::Family { binding, .. } => {
                if let Some((def_id, _)) = binding {
                    self.track_binding(*def_id);
                    self.mark_assigned(*def_id);
                }
            }
            HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
        }
    }

    /// A caught error is initialized by handler entry, not by an authored initializer.
    fn check_cape(&mut self, cape: &HirCatch) {
        self.track_binding(cape.binding_def_id);
        self.mark_assigned(cape.binding_def_id);
        self.check_block(&cape.body);
    }

    /// Record a reachable alternate exit after evaluating its operands.
    fn record_promise_throw(&mut self) {
        if !self.promise_reachable {
            return;
        }
        if let Some(slot) = self.promise_handlers.last_mut() {
            *slot = Some(match slot.take() {
                Some(previous) => join_promise_maps(previous, self.promises.clone()),
                None => self.promises.clone(),
            });
        } else {
            self.report_promises();
        }
    }

    /// A throw may enter the handler before or after any protected assignment.
    fn check_handled(&mut self, body: &HirBlock, catch: &HirCatch) {
        let incoming = self.states.clone();
        let incoming_reachable = self.promise_reachable;
        self.promise_handlers.push(None);
        self.visit_block(body);
        let thrown = self.promise_handlers.pop().flatten();
        let normal_promises = self.promises.clone();
        let normal_reachable = self.promise_reachable;
        let normal = std::mem::take(&mut self.states);
        self.states = join_states(incoming, normal.clone());
        self.promises = thrown.clone().unwrap_or_default();
        self.promise_reachable = incoming_reachable && thrown.is_some();
        self.check_cape(catch);
        let caught_promises = self.promises.clone();
        let caught_reachable = self.promise_reachable;
        self.promise_reachable = normal_reachable || caught_reachable;
        self.promises = match (normal_reachable, caught_reachable) {
            (true, true) => join_promise_maps(normal_promises, caught_promises),
            (true, false) => normal_promises,
            (false, _) => caught_promises,
        };
        let caught = std::mem::take(&mut self.states);
        let exits = self.exits();
        let protected = exits.block(body);
        // A protected store can fault before committing. Retain the existing
        // conservative catch join for bodies with a normal store path.
        let recovers = protected.has(Exits::ERROR.or(Exits::NORMAL))
            && exits.block(&catch.body).has(Exits::NORMAL);
        self.states = match (protected.has(Exits::NORMAL), recovers) {
            (true, true) => join_states(normal, caught),
            (false, true) => caught,
            (_, false) => normal,
        };
    }

    fn exits(&self) -> ExitAnalysis<'_> {
        ExitAnalysis::new(self.types)
            .with_coverage(&self.enum_variants, &self.policy_domains)
            .with_throw_sites(&self.throw_sites)
    }

    /// Analyze one branch after making its pattern-bound inputs available.
    fn check_casu_arm(&mut self, arm: &HirMatchArm) {
        self.assign_pattern_bindings(&arm.patterns);
        self.visit_expr(&arm.body);
    }

    /// Collapse supported lvalue projections to a binding ID; computed targets return `None`.
    fn root_def_id(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                Self::root_def_id(object)
            }
            HirExpressionKind::Deref(inner) => Self::root_def_id(inner),
            _ => None,
        }
    }

    /// Check index computations without treating the stored-to root as a read of its old value.
    fn check_projection_inputs(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Field(object, _) | HirExpressionKind::Deref(object) => {
                self.check_projection_inputs(object);
            }
            HirExpressionKind::Index(object, index) => {
                self.check_projection_inputs(object);
                self.visit_expr(index);
            }
            _ => {}
        }
    }

    /// Retain a stable diagnostic ID and source span; user-facing message rendering is downstream.
    fn error(&mut self, kind: SemanticErrorKind, id: DiagnosticId, span: radix_lexer::Span) {
        self.errors.push(SemanticError::from_id(id, kind, span));
    }

    /// Run `branch_count` independent branches, each starting from `incoming`,
    /// and return the join of their exit states. A zero-branch call (e.g. an
    /// empty `discerne`) returns `incoming` unchanged.
    ///
    /// Callers move `self.states` out with `std::mem::take` to avoid a separate save-point clone.
    /// Only initialization state is forked and joined; binding-policy sets and diagnostics remain
    /// shared across branch visits. Branch-local IDs must therefore be distinct and out of scope
    /// after their arm. The callback reports whether the branch reaches the normal join.
    fn run_branches(
        &mut self,
        branch_count: usize,
        incoming: FxHashMap<DefId, InitState>,
        mut body: impl FnMut(&mut Self, usize) -> bool,
    ) -> FxHashMap<DefId, InitState> {
        let mut merged: Option<FxHashMap<DefId, InitState>> = None;
        let incoming_promises = self.promises.clone();
        let incoming_reachable = self.promise_reachable;
        let mut merged_promises = None;
        for index in 0..branch_count {
            // Each branch needs an independent mutable map; no structural sharing is used.
            self.states.clone_from(&incoming);
            self.promises.clone_from(&incoming_promises);
            self.promise_reachable = incoming_reachable;
            let reaches = body(self, index);
            // Returns report immediately; breaks, continues, and throws are recorded
            // in their enclosing exit frames, not merged into the continuing path.
            if reaches && self.promise_reachable {
                merged_promises = Some(match merged_promises {
                    None => self.promises.clone(),
                    Some(acc) => join_promise_maps(acc, self.promises.clone()),
                });
            }
            if reaches {
                let branch_state = std::mem::take(&mut self.states);
                merged = Some(match merged {
                    None => branch_state,
                    Some(acc) => join_states(acc, branch_state),
                });
            }
        }
        self.promise_reachable =
            merged_promises.is_some() || (branch_count == 0 && incoming_reachable);
        self.promises = merged_promises.unwrap_or(incoming_promises);
        merged.unwrap_or(incoming)
    }
}

fn join_promise_maps(
    mut a: FxHashMap<DefId, PromiseState>,
    b: FxHashMap<DefId, PromiseState>,
) -> FxHashMap<DefId, PromiseState> {
    for (id, state) in b {
        let joined = join_pending(a.get(&id).copied(), Some(state));
        if let Some(joined) = joined {
            a.insert(id, joined);
        }
    }
    a
}

/// Join two branch exit states.
///
/// Shared keys use `InitState::join_paths`. Keys only in `a` join with `Unassigned`; keys only in
/// `b` are inserted unchanged, so the operation is asymmetric for newly introduced bindings.
/// Pre-existing outer bindings occur in every branch's incoming map and therefore use the normal
/// lattice join. Branch-local IDs may survive here but resolution prevents reads outside their arm.
fn join_states(
    mut a: FxHashMap<DefId, InitState>,
    b: FxHashMap<DefId, InitState>,
) -> FxHashMap<DefId, InitState> {
    let mut seen: FxHashSet<DefId> = FxHashSet::default();
    for (key, rhs) in b {
        seen.insert(key);
        a.entry(key)
            .and_modify(|lhs| *lhs = lhs.join_paths(rhs))
            .or_insert(rhs);
    }
    // Keys only in `a`: join with Unassigned (absent from `b`).
    for (key, val) in &mut a {
        if !seen.contains(key) {
            *val = val.join_paths(InitState::Unassigned);
        }
    }
    a
}

impl HirVisitor for DefiniteAssignmentChecker<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        self.check_block(block);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.read_binding(*def_id, expr.span),
            HirExpressionKind::Throw(value) => {
                self.visit_expr(value);
                if self.promise_reachable {
                    self.record_promise_throw();
                    self.promise_reachable = false;
                }
            }
            HirExpressionKind::Await(value) | HirExpressionKind::ReturnAwait(value) => {
                self.visit_expr(value);
                if value.ty.is_some_and(|ty| {
                    matches!(self.types.get(ty), radix_types::Type::PromiseFailable(..))
                }) {
                    self.record_promise_throw();
                }
                if matches!(expr.kind, HirExpressionKind::ReturnAwait(_)) {
                    self.report_promises();
                    self.promise_reachable = false;
                }
            }
            HirExpressionKind::Trap(body) => {
                self.promise_handlers.push(None);
                self.visit_block(body);
                let thrown = self.promise_handlers.pop().flatten();
                if let Some(thrown) = thrown {
                    self.promises = if self.promise_reachable {
                        join_promise_maps(std::mem::take(&mut self.promises), thrown)
                    } else {
                        thrown
                    };
                    self.promise_reachable = true;
                }
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.promise_handlers.push(None);
                self.visit_block(body);
                let thrown = self.promise_handlers.pop().flatten();
                let normal = self.promises.clone();
                let normal_reachable = self.promise_reachable;
                self.promises = thrown.clone().unwrap_or_default();
                self.promise_reachable = thrown.is_some();
                self.visit_expr(default);
                self.promises = match (normal_reachable, self.promise_reachable) {
                    (true, true) => join_promise_maps(normal, std::mem::take(&mut self.promises)),
                    (true, false) => normal,
                    _ => std::mem::take(&mut self.promises),
                };
                self.promise_reachable |= normal_reachable;
            }
            HirExpressionKind::Binary(op, left, right)
                if matches!(
                    op,
                    radix_hir::HirBinOp::And
                        | radix_hir::HirBinOp::Or
                        | radix_hir::HirBinOp::Coalesce
                ) =>
            {
                self.visit_expr(left);
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(2, incoming, |checker, index| {
                    if index == 1 {
                        checker.visit_expr(right);
                        checker.exits().expr(right).has(Exits::NORMAL)
                    } else {
                        true
                    }
                });
            }
            HirExpressionKind::Assign(target, value) => {
                self.visit_expr(value);
                if self.promise_reachable
                    && let HirExpressionKind::Path(id) = target.kind
                    && let Some(declared) = self.promise_types.get(&id)
                    && declared.or(value.ty).is_some_and(|ty| {
                        matches!(self.types.get(ty), radix_types::Type::PromiseFailable(..))
                    })
                {
                    self.report_promise(id);
                    self.promises.insert(id, PromiseState::Pending);
                }
                if self.exits().expr(value).has(Exits::NORMAL) {
                    self.assign_binding(target);
                }
            }
            // `target ⇇ value` writes the storage `target` already names: the
            // value is read, the target is read (it must be initialized), and
            // the target's root must not be classified as write-once. Unlike `←` it never rebinds;
            // borrow and type checking own any further restrictions on writing through the target.
            HirExpressionKind::CopyInto { target, value } => {
                self.visit_expr(value);
                self.visit_expr(target);
                let receiver = super::tensor_window::writable_window_receiver(
                    target,
                    self.types,
                    self.interner,
                );
                if let Some(def_id) = Self::root_def_id(receiver.unwrap_or(target))
                    && self.write_once.contains(&def_id)
                {
                    self.error(
                        SemanticErrorKind::ImmutableAssignment,
                        ISSUE_COPY_INTO_TARGET_IMMUTABLE,
                        target.span,
                    );
                }
            }
            // The source and `⊥` recovery are reads; the destination is a place,
            // including when recovering from a refused shaped assignment.
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            }
            | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                target,
                source,
                recovery,
                ..
            }) => {
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
                self.assign_binding(target);
            }

            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for scrutinee in scrutinees {
                    self.visit_expr(scrutinee);
                }
                let has_miss =
                    !discerne_definitely_covered(scrutinees, arms, self.types, &self.enum_variants);
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(
                    arms.len() + usize::from(has_miss),
                    incoming,
                    |checker, index| {
                        let Some(arm) = arms.get(index) else {
                            return true;
                        };
                        checker.check_casu_arm(arm);
                        checker.exits().expr(&arm.body).has(Exits::NORMAL)
                    },
                );
            }
            HirExpressionKind::PolicyDispatch { param, arms, .. } => {
                let has_miss = !policy_dispatch_definitely_covered(
                    *param,
                    arms,
                    &self.policy_domains,
                    self.types,
                );
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(
                    arms.len() + usize::from(has_miss),
                    incoming,
                    |checker, index| {
                        let Some(arm) = arms.get(index) else {
                            return true;
                        };
                        checker.visit_expr(&arm.body);
                        checker.exits().expr(&arm.body).has(Exits::NORMAL)
                    },
                );
            }
            // Iteration bodies below are checked once. Their resulting state is not joined with
            // a skipped iteration, so this is not a proof of initialization after a zero-trip loop.
            // These overrides register value binders, not the coordinate/thread IDs that the shared
            // walker would report through visit_def; those IDs remain untracked by read_binding.
            HirExpressionKind::For {
                binding,
                iter,
                guard_prelude_len,
                guard,
                filter,
                body: block,
                mutable,
                ..
            } => {
                self.track_binding(*binding);
                // WHY: a `let` (`sit`) loop binder is a fixed name written once
                // by the loop head, so any store through it is a second
                // assignment. `mut` (`varia`) binders stay writable.
                if !*mutable {
                    self.write_once.insert(*binding);
                }
                self.visit_expr(iter);
                self.mark_assigned(*binding);
                let may_exit_at_head =
                    guard.is_some() || !radix_hir::is_unbounded_intervallum(iter);
                // A finite source can exhaust before its guard prelude runs, both
                // on entry and after any reachable backedge.
                let finite = !radix_hir::is_unbounded_intervallum(iter);
                let mut exhaustion =
                    (finite && self.promise_reachable).then(|| self.promises.clone());
                let prelude_end = (*guard_prelude_len).min(block.statements.len());
                // Visit the header before the loop body.
                for stmt in &block.statements[..prelude_end] {
                    self.visit_stmt(stmt);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                self.promise_loop(Some(expr.id), may_exit_at_head, |checker| {
                    if let Some(filter) = filter {
                        checker.visit_expr(filter);
                    }
                    let skipped = filter
                        .as_ref()
                        .map(|_| (checker.promises.clone(), checker.promise_reachable));
                    for stmt in &block.statements[prelude_end..] {
                        checker.visit_stmt(stmt);
                    }
                    if let Some(expr) = &block.expr {
                        checker.visit_expr(expr);
                    }
                    // Continue and filter-skip reach the header just like body fall-through.
                    if let Some(continued) = checker
                        .promise_loops
                        .last_mut()
                        .and_then(|frame| frame.continues.take())
                    {
                        checker.promises = if checker.promise_reachable {
                            join_promise_maps(std::mem::take(&mut checker.promises), continued)
                        } else {
                            continued
                        };
                        checker.promise_reachable = true;
                    }
                    if let Some((pending, reachable)) = skipped {
                        if reachable {
                            checker.promises = if checker.promise_reachable {
                                join_promise_maps(pending, std::mem::take(&mut checker.promises))
                            } else {
                                pending
                            };
                            checker.promise_reachable = true;
                        }
                    }
                    if checker.promise_reachable && finite {
                        exhaustion = Some(match exhaustion.take() {
                            Some(state) => join_promise_maps(state, checker.promises.clone()),
                            None => checker.promises.clone(),
                        });
                    }
                    checker.promise_only(|checker| {
                        for stmt in &block.statements[..prelude_end] {
                            checker.visit_stmt(stmt);
                        }
                        if let Some(guard) = guard {
                            checker.visit_expr(&guard.cond);
                        }
                    });
                });
                if let Some(state) = exhaustion {
                    self.promises = if self.promise_reachable {
                        join_promise_maps(state, std::mem::take(&mut self.promises))
                    } else {
                        state
                    };
                    self.promise_reachable = true;
                }
            }
            HirExpressionKind::ForLockstep {
                sources,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                mutable,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                for (binding, _) in bindings {
                    self.track_binding(*binding);
                    if !*mutable {
                        self.write_once.insert(*binding);
                    }
                    self.mark_assigned(*binding);
                }
                // Lockstep exhaustion likewise precedes the guard prelude.
                let mut exhaustion = self.promise_reachable.then(|| self.promises.clone());
                let prelude_end = (*guard_prelude_len).min(body.statements.len());
                // Visit the header before the loop body.
                for stmt in &body.statements[..prelude_end] {
                    self.visit_stmt(stmt);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                self.promise_loop(Some(expr.id), true, |checker| {
                    if let Some(filter) = filter {
                        checker.visit_expr(filter);
                    }
                    let skipped = filter
                        .as_ref()
                        .map(|_| (checker.promises.clone(), checker.promise_reachable));
                    for stmt in &body.statements[prelude_end..] {
                        checker.visit_stmt(stmt);
                    }
                    if let Some(expr) = &body.expr {
                        checker.visit_expr(expr);
                    }
                    // Continue and filter-skip reach the header just like body fall-through.
                    if let Some(continued) = checker
                        .promise_loops
                        .last_mut()
                        .and_then(|frame| frame.continues.take())
                    {
                        checker.promises = if checker.promise_reachable {
                            join_promise_maps(std::mem::take(&mut checker.promises), continued)
                        } else {
                            continued
                        };
                        checker.promise_reachable = true;
                    }
                    if let Some((pending, reachable)) = skipped {
                        if reachable {
                            checker.promises = if checker.promise_reachable {
                                join_promise_maps(pending, std::mem::take(&mut checker.promises))
                            } else {
                                pending
                            };
                            checker.promise_reachable = true;
                        }
                    }
                    if checker.promise_reachable {
                        exhaustion = Some(match exhaustion.take() {
                            Some(state) => join_promise_maps(state, checker.promises.clone()),
                            None => checker.promises.clone(),
                        });
                    }
                    checker.promise_only(|checker| {
                        for stmt in &body.statements[..prelude_end] {
                            checker.visit_stmt(stmt);
                        }
                        if let Some(guard) = guard {
                            checker.visit_expr(&guard.cond);
                        }
                    });
                });
                if let Some(state) = exhaustion {
                    self.promises = if self.promise_reachable {
                        join_promise_maps(state, std::mem::take(&mut self.promises))
                    } else {
                        state
                    };
                    self.promise_reachable = true;
                }
            }
            HirExpressionKind::ForFields {
                source,
                name_binding,
                value_binding,
                guard,
                filter,
                steps,
                ..
            } => {
                self.visit_expr(source);
                // Both binders are written by the walk head; a field walk never
                // carries a writable value binder.
                for binding in [*name_binding, *value_binding] {
                    self.track_binding(binding);
                    self.write_once.insert(binding);
                    self.mark_assigned(binding);
                }
                self.promise_loops.push(PromiseLoopFrame {
                    owner: Some(expr.id),
                    ..Default::default()
                });
                for step in steps {
                    if let Some(guard) = guard {
                        self.visit_expr(&guard.cond);
                        if self.promise_reachable
                            && let Some(frame) = self.promise_loops.last_mut()
                        {
                            frame.breaks = Some(match frame.breaks.take() {
                                Some(previous) => {
                                    join_promise_maps(previous, self.promises.clone())
                                }
                                None => self.promises.clone(),
                            });
                        }
                    }
                    if let Some(filter) = filter {
                        self.visit_expr(filter);
                    }
                    let skipped = filter
                        .as_ref()
                        .map(|_| (self.promises.clone(), self.promise_reachable));
                    self.visit_block(&step.body);
                    let continued = self
                        .promise_loops
                        .last_mut()
                        .and_then(|frame| frame.continues.take());
                    for state in skipped
                        .filter(|(_, reachable)| *reachable)
                        .map(|(state, _)| state)
                        .into_iter()
                        .chain(continued)
                    {
                        self.promises = if self.promise_reachable {
                            join_promise_maps(state, std::mem::take(&mut self.promises))
                        } else {
                            state
                        };
                        self.promise_reachable = true;
                    }
                }
                let frame = self.promise_loops.pop().unwrap_or_default();
                if let Some(state) = frame.breaks {
                    self.promises = if self.promise_reachable {
                        join_promise_maps(state, std::mem::take(&mut self.promises))
                    } else {
                        state
                    };
                    self.promise_reachable = true;
                }
            }
            // The map binder is written by the map head for every step; the
            // authored body stays re-emission data only, exactly as for a walk.
            HirExpressionKind::MapFields {
                source,
                binder,
                additional,
                name_binding,
                coordinates,
                space_map,
                authored_body,
                steps,
                ..
            } => {
                self.visit_expr(source);
                for (source, _, _) in additional {
                    self.visit_expr(source);
                }
                for binding in std::iter::once(*binder)
                    .chain(additional.iter().map(|(_, def, _)| *def))
                    .chain(name_binding.iter().map(|(def, _)| *def))
                    .chain(coordinates.iter().map(|(def, _)| *def))
                {
                    self.track_binding(binding);
                    self.mark_assigned(binding);
                }
                if *space_map {
                    self.promise_loop(None, true, |checker| checker.visit_block(authored_body));
                }
                for step in steps {
                    self.visit_block(&step.body);
                }
            }
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                mutable,
                ..
            } => {
                for range in ranges {
                    self.visit_expr(range);
                }
                for (binding, _) in bindings {
                    self.track_binding(*binding);
                    if !*mutable {
                        self.write_once.insert(*binding);
                    }
                    self.mark_assigned(*binding);
                }
                self.promise_loop(Some(expr.id), true, |checker| checker.visit_block(body));
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                binding,
                body,
                filter,
                prelude,
                identity,
                mutable,
                ..
            } => {
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
                if let Some((def_id, _)) = binding {
                    self.track_binding(*def_id);
                    if !*mutable {
                        self.write_once.insert(*def_id);
                    }
                    self.mark_assigned(*def_id);
                }
                for extra in lockstep {
                    self.track_binding(extra.binding.0);
                    if !*mutable {
                        self.write_once.insert(extra.binding.0);
                    }
                    self.mark_assigned(extra.binding.0);
                }
                self.promise_loop(None, true, |checker| {
                    for stmt in prelude {
                        checker.visit_stmt(stmt);
                    }
                    if let Some(filter) = filter {
                        checker.visit_expr(filter);
                    }
                    let skipped = filter
                        .as_ref()
                        .map(|_| (checker.promises.clone(), checker.promise_reachable));
                    if let Some(group) = group {
                        checker.visit_expr(group);
                    }
                    if let Some(body) = body {
                        checker.visit_block(body);
                    }
                    if let Some((state, true)) = skipped {
                        checker.promises = if checker.promise_reachable {
                            join_promise_maps(state, std::mem::take(&mut checker.promises))
                        } else {
                            state
                        };
                        checker.promise_reachable = true;
                    }
                });
            }
            HirExpressionKind::CarriedReduce {
                init, carry, nest, ..
            } => {
                self.visit_expr(init);
                self.track_binding(carry.0);
                self.write_once.insert(carry.0);
                self.mark_assigned(carry.0);
                self.visit_expr(nest);
            }
            HirExpressionKind::Scan {
                source,
                group,
                binding,
                body,
                ..
            } => {
                self.visit_expr(source);
                self.track_binding(binding.0);
                self.write_once.insert(binding.0);
                self.mark_assigned(binding.0);
                self.promise_loop(None, true, |checker| {
                    if let Some(group) = group {
                        checker.visit_expr(group);
                    }
                    checker.visit_block(body);
                });
            }
            HirExpressionKind::Sort {
                source,
                binding,
                body,
                mutable,
                ..
            } => {
                self.visit_expr(source);
                if let Some((def_id, _)) = binding {
                    self.track_binding(*def_id);
                    if !*mutable {
                        self.write_once.insert(*def_id);
                    }
                    self.mark_assigned(*def_id);
                }
                if let Some(body) = body {
                    self.promise_loop(None, true, |checker| checker.visit_block(body));
                }
            }
            HirExpressionKind::SortKeys { source, range, .. } => {
                self.visit_expr(source);
                if let Some(range) = range {
                    self.visit_expr(&range.expr);
                }
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                // Closure writes must not initialize outer slots when the closure is merely
                // constructed. Captured IDs are untracked in this fresh state and their reads are
                // ignored; only closure parameters and locals receive initialization checks.
                // Only initialization and sponte state are saved. write_once/repointable retain
                // the enclosing write classification for captured names; newly introduced IDs
                // stay distinct even after the outer initialization map is restored.
                let saved_promises = std::mem::take(&mut self.promises);
                let saved_spans = std::mem::take(&mut self.promise_spans);
                let saved_types = std::mem::take(&mut self.promise_types);
                let saved_loops = std::mem::take(&mut self.promise_loops);
                let saved_handlers = std::mem::take(&mut self.promise_handlers);
                let saved_reported = std::mem::take(&mut self.promise_reported);
                let saved_reachable = std::mem::replace(&mut self.promise_reachable, true);
                let saved_states = std::mem::take(&mut self.states);
                let saved_sponte = std::mem::take(&mut self.sponte_slots);
                for param in params {
                    self.register_param(param);
                }
                self.visit_expr(body);
                self.report_promises();
                self.promises = saved_promises;
                self.promise_spans = saved_spans;
                self.promise_types = saved_types;
                self.promise_loops = saved_loops;
                self.promise_handlers = saved_handlers;
                self.promise_reported = saved_reported;
                self.promise_reachable = saved_reachable;
                self.states = saved_states;
                self.sponte_slots = saved_sponte;
            }
            HirExpressionKind::Handled { body, catch } => self.check_handled(body, catch),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                // Without an else, the skipped branch retains incoming state. This prevents an
                // assignment in only the then branch from becoming definitely initialized.
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(2, incoming, |checker, index| {
                    if index == 0 {
                        if let Some(catch) = then_catch {
                            checker.check_handled(then_block, catch);
                            let exits = checker.exits();
                            exits
                                .block(then_block)
                                .handled_by(exits.block(&catch.body))
                                .has(Exits::NORMAL)
                        } else {
                            checker.visit_block(then_block);
                            checker.exits().block(then_block).has(Exits::NORMAL)
                        }
                    } else if let Some(else_block) = else_block {
                        checker.visit_block(else_block);
                        checker.exits().block(else_block).has(Exits::NORMAL)
                    } else {
                        true
                    }
                });
            }
            HirExpressionKind::Ref(_, inner) => self.visit_expr(inner),
            HirExpressionKind::MethodCall(receiver, method, ..) => {
                self.check_mutating_method_call(receiver, *method, expr.span);
                walk_expr(self, expr);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                if let Some(method) = self.interner.lookup("sink") {
                    self.check_mutating_method_call(sink, method, expr.span);
                }
                self.visit_expr(item);
                self.visit_expr(sink);
            }
            // Remaining expression forms use the shared structural traversal.
            _ => walk_expr(self, expr),
        }
        if self.throw_sites.contains(&expr.id) {
            self.record_promise_throw();
        }
        if matches!(
            expr.kind,
            HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
                | HirExpressionKind::Panic(_)
        ) && !self.exits().expr(expr).has(Exits::NORMAL)
        {
            self.promise_reachable = false;
        }
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        self.check_cape(cape);
    }
}
