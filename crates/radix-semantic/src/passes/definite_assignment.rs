//! Binding-level initialization and write-discipline checks over typed HIR.
//!
//! Reads a module with its resolver, type arena, and interner after borrow/mode analysis. A
//! transient map from root `DefId` to `InitState` checks reads of tracked locals and parameters;
//! companion sets distinguish write-once names, repointable parameters, and `sponte` slots exempt
//! from read checks. A preliminary `method_receiver_mutation` scan identifies class methods that
//! mutate receivers. Constants, functions, methods, and the module entry are visited without
//! changing HIR or arenas.
//!
//! `si`, `discerne`, and guard-clause branches join initialization states: only `Assigned` on both
//! modeled paths remains definitely initialized. Immutable locals permit deferred initialization
//! but reject later writes. Parameter modes and exclusive-value types control parameter write
//! checks; tensor/matrix index stores are treated as in-place mutations rather than root rebinding.
//! Borrow legality, type compatibility, lvalue validity, and return-path coverage live in
//! neighboring passes.
//!
//! This is statement-order analysis, not a full control-flow proof. Loops are walked once without a
//! zero-iteration join or fixed point, and exits do not stop traversal. Handler joins exclude
//! catches proven to exit. Match joins include the listed arms only, without an implicit unmatched path;
//! exhaustiveness is checked separately. Default expression traversal also visits both operands of
//! short-circuit forms. Closure analysis replaces initialization state rather than importing
//! capture states, but keeps the enclosing write-policy sets. Reads of untracked definitions are
//! ignored. These limits matter when interpreting success: it means no violation was found in this
//! traversal model, not that arbitrary CFG paths were proved.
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
use super::return_path::{
    contains_rumpe_block, contains_rumpe_expr, contains_rumpe_stmt, is_literal_true,
};
use crate::init_state::InitState;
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
/// Returns accumulated `UseBeforeInit`, `ImmutableAssignment`, and `AssignToImmutableBorrow`
/// diagnostics, with issue arguments distinguishing the rejected use or write. Ordinary tracked
/// reads require `Assigned`; `sponte` slots and definitions absent from the state map are exempt.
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
    let mutating = method_receiver_mutation::collect(hir, types, interner);
    let mut checker = DefiniteAssignmentChecker::new(types, resolver, interner, mutating);
    checker.enum_variants = collect_all_enum_variants(hir, resolver);
    checker.check_program(hir);

    if !checker.errors.is_empty() {
        return Err(checker.errors);
    }
    Ok(())
}

/// Per-run diagnostics and per-callable binding facts; branch joins replace only `states`.
struct DefiniteAssignmentChecker<'a> {
    /// Absent means untracked, not unassigned; only explicitly introduced slots are checked.
    states: FxHashMap<DefId, InitState>,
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
        }
    }

    /// Forget binding-local facts, but preserve arenas, the method summary, and accumulated errors.
    fn reset(&mut self) {
        self.states.clear();
        self.sponte_slots.clear();
        self.write_once.clear();
        self.repointable.clear();
        self.policy_domains.clear();
    }

    /// Classify a parameter's write policy and seed its initial read state.
    fn register_param(&mut self, param: &HirParam) {
        self.track_binding(param.def_id);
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
            HirStatementKind::Local(local) => self.check_local(local),
            HirStatementKind::Expr(expr) => self.visit_expr(expr),
            HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
                if let Some(expr) = value {
                    self.visit_expr(expr);
                }
            }
            HirStatementKind::ReduceNext(expr) => self.visit_expr(expr),
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break
            | HirStatementKind::Continue
            | HirStatementKind::Pass => {}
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
                        }
                    });
                }
            }
        }
    }

    /// Track a local before its initializer so a self-read is diagnosed as uninitialized.
    /// Runtime-provided slots are initialized externally and their initializers are not visited.
    fn check_local(&mut self, local: &HirLocal) {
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
        if let Some(init) = &local.init {
            self.visit_expr(init);
            self.mark_assigned(local.def_id);
        }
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

    /// A throw may enter the handler before or after any protected assignment.
    fn check_handled(&mut self, body: &HirBlock, catch: &HirCatch) {
        let incoming = self.states.clone();
        self.visit_block(body);
        let normal = std::mem::take(&mut self.states);
        self.states = join_states(incoming, normal.clone());
        self.check_cape(catch);
        let caught = std::mem::take(&mut self.states);
        self.states = if block_exits(
            &catch.body,
            self.types,
            &self.enum_variants,
            &self.policy_domains,
        ) {
            normal
        } else {
            join_states(normal, caught)
        };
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
    /// after their arm. There is no special treatment of non-returning branch exits.
    fn run_branches(
        &mut self,
        branch_count: usize,
        incoming: FxHashMap<DefId, InitState>,
        mut body: impl FnMut(&mut Self, usize),
    ) -> FxHashMap<DefId, InitState> {
        let mut merged: Option<FxHashMap<DefId, InitState>> = None;
        for index in 0..branch_count {
            // Each branch needs an independent mutable map; no structural sharing is used.
            self.states.clone_from(&incoming);
            body(self, index);
            let branch_state = std::mem::take(&mut self.states);
            merged = Some(match merged {
                None => branch_state,
                Some(acc) => join_states(acc, branch_state),
            });
        }
        merged.unwrap_or(incoming)
    }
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

// Conservative structural proof that control cannot reach the end of a handler.
fn block_exits(
    block: &HirBlock,
    types: &TypeTable,
    variants: &FxHashMap<DefId, Vec<DefId>>,
    policy_domains: &FxHashMap<radix_lexer::Symbol, Vec<radix_lexer::Symbol>>,
) -> bool {
    block.statements.iter().any(|stmt| match &stmt.kind {
        HirStatementKind::Return(_) | HirStatementKind::Break | HirStatementKind::Continue => true,
        HirStatementKind::Expr(expr) => expr_exits(expr, types, variants, policy_domains),
        _ => false,
    }) || block
        .expr
        .as_ref()
        .is_some_and(|expr| expr_exits(expr, types, variants, policy_domains))
}

fn expr_exits(
    expr: &HirExpression,
    types: &TypeTable,
    variants: &FxHashMap<DefId, Vec<DefId>>,
    policy_domains: &FxHashMap<radix_lexer::Symbol, Vec<radix_lexer::Symbol>>,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => block_exits(block, types, variants, policy_domains),
        HirExpressionKind::Handled { body, catch } => {
            block_exits(body, types, variants, policy_domains)
                && block_exits(&catch.body, types, variants, policy_domains)
        }
        HirExpressionKind::If {
            then_block,
            then_catch,
            else_block,
            ..
        } => {
            block_exits(then_block, types, variants, policy_domains)
                && then_catch
                    .as_ref()
                    .is_none_or(|catch| block_exits(&catch.body, types, variants, policy_domains))
                && else_block
                    .as_ref()
                    .is_some_and(|block| block_exits(block, types, variants, policy_domains))
        }
        HirExpressionKind::Loop(body) => match body.fac_dum_parts() {
            Some((stmts, _test, cond)) => {
                is_literal_true(cond)
                    && stmts.iter().all(|stmt| !contains_rumpe_stmt(stmt))
                    && body
                        .expr
                        .as_ref()
                        .is_none_or(|expr| !contains_rumpe_expr(expr))
            }
            None => !contains_rumpe_block(body),
        },
        HirExpressionKind::While(cond, body) => {
            is_literal_true(cond) && !contains_rumpe_block(body)
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            discerne_definitely_covered(scrutinees, arms, types, variants)
                && arms
                    .iter()
                    .all(|arm| expr_exits(&arm.body, types, variants, policy_domains))
        }
        HirExpressionKind::PolicyDispatch { param, arms, .. } => {
            policy_dispatch_definitely_covered(*param, arms, policy_domains, types)
                && arms
                    .iter()
                    .all(|arm| expr_exits(&arm.body, types, variants, policy_domains))
        }
        _ => false,
    }
}

impl HirVisitor for DefiniteAssignmentChecker<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        self.check_block(block);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.read_binding(*def_id, expr.span),
            HirExpressionKind::Assign(target, value) => {
                self.visit_expr(value);
                self.assign_binding(target);
            }
            // `target ⇇ value` writes the storage `target` already names: the
            // value is read, the target is read (it must be initialized), and
            // the target's root must not be classified as write-once. Unlike `←` it never rebinds;
            // borrow and type checking own any further restrictions on writing through the target.
            HirExpressionKind::CopyInto { target, value } => {
                self.visit_expr(value);
                self.visit_expr(target);
                if let Some(def_id) = Self::root_def_id(target)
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
                // Each arm starts after scrutinee evaluation, never after a previous arm's writes.
                // No extra miss branch is added, even if coverage has not yet been established.
                // A zero-arm match leaves the incoming map unchanged.
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(arms.len(), incoming, |checker, index| {
                    checker.check_casu_arm(&arms[index]);
                });
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                let incoming = std::mem::take(&mut self.states);
                self.states = self.run_branches(arms.len(), incoming, |checker, index| {
                    checker.visit_expr(&arms[index].body);
                });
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
                let prelude_end = (*guard_prelude_len).min(block.statements.len());
                for stmt in &block.statements[..prelude_end] {
                    self.visit_stmt(stmt);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                for stmt in &block.statements[prelude_end..] {
                    self.visit_stmt(stmt);
                }
                if let Some(expr) = &block.expr {
                    self.visit_expr(expr);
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
                let prelude_end = (*guard_prelude_len).min(body.statements.len());
                for stmt in &body.statements[..prelude_end] {
                    self.visit_stmt(stmt);
                }
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                for stmt in &body.statements[prelude_end..] {
                    self.visit_stmt(stmt);
                }
                if let Some(expr) = &body.expr {
                    self.visit_expr(expr);
                }
            }
            HirExpressionKind::ForFields {
                source,
                name_binding,
                value_binding,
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
                for step in steps {
                    self.visit_block(&step.body);
                }
            }
            // The map binder is written by the map head for every step; the
            // authored body stays re-emission data only, exactly as for a walk.
            HirExpressionKind::MapFields {
                source,
                binder,
                additional,
                name_binding,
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
                {
                    self.track_binding(binding);
                    self.mark_assigned(binding);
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
                self.visit_block(body);
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                binding,
                body,
                identity,
                mutable,
                ..
            } => {
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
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
                if let Some(body) = body {
                    self.visit_block(body);
                }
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
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                self.track_binding(binding.0);
                self.write_once.insert(binding.0);
                self.mark_assigned(binding.0);
                self.visit_block(body);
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
                    self.visit_block(body);
                }
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                // Closure writes must not initialize outer slots when the closure is merely
                // constructed. Captured IDs are untracked in this fresh state and their reads are
                // ignored; only closure parameters and locals receive initialization checks.
                // Only initialization and sponte state are saved. write_once/repointable retain
                // the enclosing write classification for captured names; newly introduced IDs
                // stay distinct even after the outer initialization map is restored.
                let saved_states = std::mem::take(&mut self.states);
                let saved_sponte = std::mem::take(&mut self.sponte_slots);
                for param in params {
                    self.register_param(param);
                }
                self.visit_expr(body);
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
                        } else {
                            checker.visit_block(then_block);
                        }
                    } else if let Some(else_block) = else_block {
                        checker.visit_block(else_block);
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
            // The shared walker supplies structural order only. In particular, short-circuit
            // operands and optional recovery subtrees are not forked into independent paths here.
            _ => walk_expr(self, expr),
        }
    }

    fn visit_cape(&mut self, cape: &HirCatch) {
        self.check_cape(cape);
    }
}
