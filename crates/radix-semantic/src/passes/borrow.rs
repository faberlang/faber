//! Access-mode, storage-alias, and approximate borrow checking after HIR typechecking.
//!
//! This pass owns diagnostics for declared access markers, ownership transfers,
//! overlapping argument storage, and read-only tensor views. Pure state
//! machines and module indexes live in `borrow/state.rs`; expression traversal
//! lives in `borrow/visit.rs`; call/lvalue/borrow acquisition lives in
//! `borrow/calls.rs`; storage aliasing and record-field provenance live in
//! `borrow/alias.rs`; tensor-view and receiver classification live in
//! `borrow/views.rs`; `borrow_own_arg.rs` supplies dead-name, branch-join,
//! loop, and closure-capture bookkeeping. Type compatibility belongs to
//! `typecheck`; initialization and binding write discipline belong to
//! `definite_assignment`, which runs after this pass in `crate::analyze_with_cli`.
//!
//! Inputs are resolved HIR after typechecking and any retained HIR rewrites,
//! with the matching `Resolver`, `TypeTable`, and `Interner`. The coordinator
//! also invokes this pass on recovered HIR when earlier diagnostics exist;
//! callers must retain those diagnostics. Arena coherence is assumed, not
//! checked, and invalid type IDs can panic through arena indexing. Missing
//! use-site types can fall back to declaration facts; unknown call contracts
//! leave arguments traversable without proving destination access compatibility.
//!
//! `analyze_modes` enforces target-neutral access rules; `analyze` additionally
//! enables the retained Rust-oriented approximation for unmarked values. Their
//! `_with_regions` forms borrow optional `borrow_region::RegionFacts` from the
//! same HIR snapshot. This module neither infers regions nor publishes a borrow
//! table: only diagnostics leave the pass. HIR and semantic arena entries are
//! unchanged, though type comparisons can populate the type table's internal
//! equality cache.
//!
//! Ownership and borrow state use root `DefId`s, so moving or borrowing a field,
//! index, or dereference generally affects the whole binding. Separate alias
//! tables connect bindings that share storage; `CopyInto` additionally compares
//! field paths. Blocks and selected calls delimit borrows. Borrows associated
//! with a local consult supplied region liveness at the current statement;
//! absent facts, regions, or locations keep the borrow live until scope exit.
//! This fallback is not fail-closed admission: the coordinator separately
//! retains region-inference failures and decides whether analysis succeeded.
//!
//! Findings accumulate without stopping at the first violation. `Err` contains
//! errors, warnings, or both; the caller must inspect diagnostic severity before
//! rejecting a program. Parameter-mode lints run even in mode-only analysis.
//! No files are read or written and no processes are launched. Success means
//! no findings from the selected traversal, not a proof of precise lifetimes
//! or complete control-flow coverage. The legacy simulation does not replace
//! Rust's borrow checker; the separate `analyze_rust_lifetime` qualification
//! hook is currently a no-op.

#[path = "borrow/alias.rs"]
mod alias;
#[path = "borrow/calls.rs"]
mod calls;
#[path = "borrow_own_arg.rs"]
pub(super) mod own_arg;
#[path = "borrow/record.rs"]
mod record;
#[path = "borrow/state.rs"]
pub(super) mod state;
#[path = "borrow/views.rs"]
mod views;
pub(crate) use views::is_byte_list;

/// Whether a method call retains its receiver's storage as a borrowed view.
pub(super) fn method_retains_receiver_storage(
    receiver: &HirExpression,
    method: Symbol,
    arity: usize,
    types: &TypeTable,
    interner: &Interner,
) -> bool {
    views::method_retains_receiver_storage(receiver, method, arity, types, interner)
}
#[path = "borrow/visit.rs"]
mod visit;

#[cfg(test)]
#[path = "borrow/alias_test.rs"]
mod alias_test;
#[cfg(test)]
#[path = "borrow/calls_test.rs"]
mod calls_test;
#[cfg(test)]
#[path = "borrow/record_test.rs"]
mod record_test;
#[cfg(test)]
#[path = "borrow/state_proof_test.rs"]
mod state_proof_test;
#[cfg(test)]
#[path = "borrow/views_test.rs"]
mod views_test;
#[cfg(test)]
#[path = "borrow/visit_test.rs"]
mod visit_test;

use self::own_arg::OwnArgState;
use self::state::{
    BindingFlags, BodyKind, BodyState, BorrowKind, CheckPolicy, ModuleIndex, ParamUsage,
    ParamUsageFacts, Rebind, RecordField,
};
use super::borrow_region::RegionFacts;
use super::normal_exit::{ExitAnalysis, Exits};

use crate::scope::ImportedFileInterfaceMethod;
use crate::{
    AccessMarker, ParamType, Resolver, SUGGESTION_COPY, SemanticError, SemanticErrorKind,
    SemanticParamMode, Type, TypeId, TypeTable, WarningKind,
};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};

// Central-registry diagnostic IDs for borrow/mode checking and its warning lints.
const ISSUE_BORROW_OF_MOVED: DiagnosticId = DiagnosticId::SemanticBorrowOfMoved051;
const ISSUE_CANNOT_MOVE_WHILE_BORROWED: DiagnosticId = DiagnosticId::CannotMoveWhileBorrowed;
const ISSUE_DE_TO_IN_OR_EX_POSITION: DiagnosticId = DiagnosticId::FromToInOrOwnPosition;
const ISSUE_MUTABLE_BORROW_CONFLICT: DiagnosticId = DiagnosticId::MutableBorrowConflict;
const ISSUE_SHARED_BORROW_CONFLICT: DiagnosticId = DiagnosticId::SharedBorrowConflict;
const ISSUE_UNUSED_OWN_PARAMETER: DiagnosticId = DiagnosticId::UnusedOwnParameter;
const ISSUE_UNUSED_MUT_PARAMETER: DiagnosticId = DiagnosticId::UnusedMutParameter;
const ISSUE_USE_AFTER_MOVE: DiagnosticId = DiagnosticId::SemanticUseAfterMove050;
const ISSUE_USE_WHILE_MUTABLY_BORROWED: DiagnosticId = DiagnosticId::UseWhileMutablyBorrowed;
const ISSUE_WRITE_WHILE_BORROWED: DiagnosticId = DiagnosticId::WriteWhileBorrowed;
const ISSUE_TENSOR_VIEW_ESCAPE: DiagnosticId = DiagnosticId::TensorViewEscape;
const ISSUE_BOUNDED_BUFFER_CAPTURE: DiagnosticId = DiagnosticId::BoundedBufferCapture;
const ISSUE_TENSOR_VIEW_READ_ONLY: DiagnosticId = DiagnosticId::TensorViewReadOnly;
/// The left side of `⇇` is a view, which is never writable storage.
const ISSUE_COPY_INTO_TARGET_VIEW: DiagnosticId = DiagnosticId::CopyIntoTargetView;
/// The left side of `⇇` is not a named storage place.
const ISSUE_COPY_INTO_TARGET_NOT_STORAGE: DiagnosticId = DiagnosticId::CopyIntoTargetNotStorage;
/// The right side of `⇇` reads the storage the left side writes.
const ISSUE_COPY_INTO_ALIAS: DiagnosticId = DiagnosticId::CopyIntoAlias;
/// A whole tensor is rebound into a `mut` tensor parameter by `←` inside a kernel.
const ISSUE_MUT_TENSOR_PARAM_REBIND: DiagnosticId = DiagnosticId::MutTensorParamRebind;
const ISSUE_ASSIGN_TO_NONMUT_TENSOR_PARAM: DiagnosticId = DiagnosticId::AssignToNonmutTensorParam;
const ISSUE_IMMUTABLE_SECOND_ASSIGNMENT: DiagnosticId = DiagnosticId::ImmutableSecondAssignment;
const ISSUE_MUT_ARGUMENT_NOT_WRITABLE: DiagnosticId = DiagnosticId::MutArgumentNotWritable;
/// A writable kernel argument overlaps another argument of the same call.
const ISSUE_KERNEL_ARGUMENT_OVERLAP: DiagnosticId = DiagnosticId::KernelArgumentOverlap;
const ISSUE_MUTATING_METHOD_ON_IMMUTABLE: DiagnosticId =
    DiagnosticId::ImperativusOperatorMethodRequiresMutReceiver;
const ISSUE_MUT_LOCAL: DiagnosticId = DiagnosticId::MutLocal;
const ISSUE_ASSIGN_THROUGH_REF: DiagnosticId = DiagnosticId::AssignThroughRef;
const ISSUE_ASSIGN_TO_DE_PARAMETER: DiagnosticId = DiagnosticId::AssignToFromParameter;
const ISSUE_MUT_INTO_OWN: DiagnosticId = DiagnosticId::MutIntoOwn;
const ISSUE_REF_TO_MUT_OR_OWN_POSITION: DiagnosticId = DiagnosticId::RefToMutOrOwnPosition;
const ISSUE_UNMARKED_INTO_OWN: DiagnosticId = DiagnosticId::UnmarkedIntoOwn;

/// Check declared access rules without the legacy Rust lifetime approximation.
///
/// # Errors
///
/// Returns a nonempty list of findings when any check or lint fires, including
/// when all findings are warnings.
///
/// # Panics
///
/// Can panic if a type ID used by HIR or a call contract is outside `types`.
pub fn analyze_modes(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    run(
        resolver,
        hir,
        types,
        interner,
        CheckPolicy::ModesOnly,
        None,
        None,
    )
}

/// Check target-neutral access rules using optional inferred borrow lifetimes.
///
/// # Errors
///
/// Returns a nonempty list of access findings and parameter-mode warnings, even
/// if there are no error-severity diagnostics. `Ok(())` means no findings.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze_modes_with_regions(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    regions: Option<&RegionFacts>,
) -> Result<(), Vec<SemanticError>> {
    run(
        resolver,
        hir,
        types,
        interner,
        CheckPolicy::ModesOnly,
        regions,
        None,
    )
}

/// Check declared access rules and the retained Rust-oriented approximation.
///
/// # Errors
///
/// Returns all accumulated access/borrow findings and parameter-mode warnings,
/// including a warning-only list. `Ok(())` means no findings.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> Result<(), Vec<SemanticError>> {
    run(
        resolver,
        hir,
        types,
        interner,
        CheckPolicy::RustLifetime,
        None,
        None,
    )
}

/// Run combined access and legacy borrow checks with optional region facts.
///
/// # Errors
///
/// Returns a nonempty list of access/borrow findings and parameter-mode warnings
/// when any are found, even when all are warnings. `Ok(())` means no findings.
///
/// # Panics
///
/// Can panic on out-of-range type IDs, as described by [`analyze_modes`].
pub fn analyze_with_regions(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    regions: Option<&RegionFacts>,
) -> Result<(), Vec<SemanticError>> {
    run(
        resolver,
        hir,
        types,
        interner,
        CheckPolicy::RustLifetime,
        regions,
        None,
    )
}

/// Preserve the target-qualification API without simulating Rust lifetimes.
///
/// # Errors
///
/// Always returns `Ok(())`.
pub fn analyze_rust_lifetime(
    _hir: &HirModule,
    _resolver: &Resolver,
    _types: &TypeTable,
) -> Result<(), Vec<SemanticError>> {
    Ok(())
}

/// Run the access checks with typecheck's resolved implicit throw sites.
pub(crate) fn analyze_with_throw_sites(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
    regions: Option<&RegionFacts>,
    throw_sites: &FxHashSet<HirId>,
    borrow_analysis: bool,
) -> Result<(), Vec<SemanticError>> {
    let policy = if borrow_analysis {
        CheckPolicy::RustLifetime
    } else {
        CheckPolicy::ModesOnly
    };
    run(
        resolver,
        hir,
        types,
        interner,
        policy,
        regions,
        Some(throw_sites),
    )
}

/// Share one traversal across the public policies; warnings also make the
/// findings list nonempty and therefore use the `Err` channel.
fn run(
    resolver: &Resolver,
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    policy: CheckPolicy,
    regions: Option<&RegionFacts>,
    throw_sites: Option<&FxHashSet<HirId>>,
) -> Result<(), Vec<SemanticError>> {
    let mut checker = BorrowChecker::new(resolver, types, interner, policy, regions);
    checker.throw_sites = throw_sites;
    checker.check_program(hir);

    if checker.errors.is_empty() {
        Ok(())
    } else {
        Err(checker.errors)
    }
}

/// Per-run diagnostic accumulator with separated module indexes and per-body state.
///
/// `index`, `errors`, and module-constant identities in `own` survive `reset`.
/// All per-body borrow, lexical-capture, binding-flag, alias, and flow state
/// lives in `body` and is replaced wholesale between functions and constants.
struct BorrowChecker<'a> {
    /// Semantic type table produced before analysis.
    types: &'a TypeTable,
    /// Resolves method-call and binding symbols.
    interner: &'a Interner,
    /// Resolved names and imported file interfaces of the analyzed unit.
    resolver: &'a Resolver,
    /// Target-neutral mode-only checking vs retained Rust-lifetime approximation.
    policy: CheckPolicy,
    /// Inferred region facts consumed for local-borrow conflict decisions.
    regions: Option<&'a RegionFacts>,
    /// Resolved implicit error edges in the analyzed HIR.
    throw_sites: Option<&'a FxHashSet<HirId>>,
    /// Module-wide function, method, and record declaration indexes.
    index: ModuleIndex,
    /// Complete per-body flow, borrow, alias, and lexical state (reset per body).
    body: BodyState,
    /// `own` call-argument rules: module constants, dead names, closures.
    own: OwnArgState,
    /// Findings for the whole module, including warning-kind diagnostics.
    errors: Vec<SemanticError>,
}

/// Collect call-argument positions that can supply every explicit value return
/// in a function body. Straight-line name bindings and rebindings are followed;
/// fresh collection literals contribute no input source, while control-flow
/// rebindings and other returns leave the summary unavailable so call-site
/// analysis keeps its conservative type-based fallback.
/// Parameter positions that may supply every value returned by a function, if all are known.
/// Returns `None` for unsupported control flow or unknown return expressions.
#[must_use]
pub fn returned_parameter_indexes(
    func: &HirFunction,
    types: &TypeTable,
    interner: &Interner,
) -> Option<FxHashSet<usize>> {
    returned_parameter_indexes_with_calls(
        func,
        None,
        &FxHashMap::default(),
        &FxHashMap::default(),
        types,
        interner,
        false,
    )
}

/// Internal sentinel for the implicit receiver, never a parameter index.
pub(super) const RECEIVER_ORIGIN: usize = usize::MAX;

pub(super) fn returned_parameter_indexes_with_calls(
    func: &HirFunction,
    receiver: Option<DefId>,
    calls: &FxHashMap<DefId, FxHashSet<usize>>,
    methods: &FxHashMap<HirId, DefId>,
    types: &TypeTable,
    interner: &Interner,
    include_tail: bool,
) -> Option<FxHashSet<usize>> {
    let body = func.body.as_ref()?;
    let mut bindings: FxHashMap<_, _> = func
        .params
        .iter()
        .enumerate()
        .map(|(index, param)| {
            let mut source = FxHashSet::default();
            source.insert(index);
            (param.def_id, source)
        })
        .collect();
    if let Some(receiver) = receiver {
        bindings.insert(receiver, [RECEIVER_ORIGIN].into_iter().collect());
    }
    let mut collector = ReturnedParameterCollector {
        bindings,
        calls,
        methods,
        types,
        interner,
        complete: true,
        sources: FxHashSet::default(),
        saw_value_return: false,
        block_depth: 0,
    };
    collector.visit_block(body);
    if include_tail && let Some(tail) = &body.expr {
        collector.note_result(tail);
    }
    (collector.saw_value_return && collector.complete).then_some(collector.sources)
}

struct ReturnedParameterCollector<'a> {
    calls: &'a FxHashMap<DefId, FxHashSet<usize>>,
    methods: &'a FxHashMap<HirId, DefId>,
    types: &'a TypeTable,
    interner: &'a Interner,
    /// Current parameter-source possibilities for named bindings.
    bindings: FxHashMap<DefId, FxHashSet<usize>>,
    sources: FxHashSet<usize>,
    saw_value_return: bool,
    /// Every value return seen so far resolved to a tracked parameter source or
    /// a known-fresh collection literal.
    complete: bool,
    /// Root function body is depth one; deeper blocks may execute conditionally.
    block_depth: usize,
}

impl ReturnedParameterCollector<'_> {
    fn expression_sources(&self, expression: &HirExpression) -> Option<FxHashSet<usize>> {
        if let Some(root) = BorrowChecker::root_def_id(expression) {
            return self.bindings.get(&root).cloned();
        }
        match &expression.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                let HirExpressionKind::Path(id) = callee.kind else {
                    return None;
                };
                let indexes = self.calls.get(&id)?;
                if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
                    return None;
                }
                let mut result = FxHashSet::default();
                for &index in indexes {
                    result.extend(self.expression_sources(&args.get(index)?.expr)?);
                }
                return Some(result);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if let Some(indexes) = self
                    .methods
                    .get(&expression.id)
                    .and_then(|id| self.calls.get(id))
                {
                    if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
                        return None;
                    }
                    let mut result = FxHashSet::default();
                    for &index in indexes {
                        let source = if index == RECEIVER_ORIGIN {
                            receiver.as_ref()
                        } else {
                            &args.get(index)?.expr
                        };
                        result.extend(self.expression_sources(source)?);
                    }
                    return Some(result);
                }
                // Slice and other view intrinsics retain the receiver; they are
                // not summarized as user methods.
                if views::method_retains_receiver_storage(
                    receiver,
                    *method,
                    args.len(),
                    self.types,
                    self.interner,
                ) {
                    return self.expression_sources(receiver);
                }
            }
            HirExpressionKind::CallDefault { body, default, .. }
                if body
                    .statements
                    .iter()
                    .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass)) =>
            {
                let body_expr = body.expr.as_deref()?;
                return match (
                    self.expression_sources(body_expr),
                    self.expression_sources(default),
                ) {
                    (Some(mut left), Some(right)) => {
                        left.extend(right);
                        Some(left)
                    }
                    // An argument-free unproven call (for example a throw-only
                    // callee) contributes no place; keep the default's tracked
                    // sources. Calls with arguments stay incomplete so possible
                    // parameter origins are not dropped.
                    (None, Some(right)) if self.is_argument_free_unproven_call(body_expr) => {
                        Some(right)
                    }
                    (Some(left), None) if self.is_argument_free_unproven_call(default) => {
                        Some(left)
                    }
                    _ => None,
                };
            }
            HirExpressionKind::If {
                then_block,
                then_catch: None,
                else_block: Some(other),
                ..
            } if then_block.statements.is_empty() && other.statements.is_empty() => {
                let mut sources = self.expression_sources(then_block.expr.as_deref()?)?;
                sources.extend(self.expression_sources(other.expr.as_deref()?)?);
                return Some(sources);
            }
            HirExpressionKind::Match { arms, .. } if !arms.is_empty() => {
                let mut sources = FxHashSet::default();
                for arm in arms {
                    sources.extend(self.expression_sources(&arm.body)?);
                }
                return Some(sources);
            }
            HirExpressionKind::Block(block) if block.statements.is_empty() => {
                return self.expression_sources(block.expr.as_deref()?);
            }
            _ => {}
        }
        // A collection literal allocates a new container. Its elements can be
        // borrowed values, but the container itself does not alias a list
        // argument passed to the function.
        matches!(expression.kind, HirExpressionKind::Array(_)).then(FxHashSet::default)
    }

    /// An argument-free call whose callee has no proven return-source summary.
    /// Method calls and calls with arguments are never treated this way: their
    /// receiver or actuals may still supply a returned parameter.
    fn is_argument_free_unproven_call(&self, expression: &HirExpression) -> bool {
        match &expression.kind {
            HirExpressionKind::Call(callee, _, args, _) => {
                args.is_empty()
                    && matches!(
                        &callee.kind,
                        HirExpressionKind::Path(id) if !self.calls.contains_key(id)
                    )
            }
            HirExpressionKind::MethodCall(..) => false,
            _ => false,
        }
    }

    fn note_result(&mut self, value: &HirExpression) {
        self.saw_value_return = true;
        if let Some(sources) = self.expression_sources(value) {
            self.sources.extend(sources);
        } else {
            self.complete = false;
        }
    }

    fn update_binding(&mut self, binding: DefId, value: &HirExpression) {
        if let Some(sources) = self.expression_sources(value) {
            self.bindings.insert(binding, sources);
        } else {
            self.bindings.remove(&binding);
        }
    }
}

impl HirVisitor for ReturnedParameterCollector<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        self.block_depth += 1;
        radix_hir::visit::walk_block(self, block);
        self.block_depth -= 1;
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.update_binding(local.def_id, init);
                } else {
                    self.bindings.remove(&local.def_id);
                }
            }
            HirStatementKind::Expr(expression)
                if let HirExpressionKind::Assign(target, value) = &expression.kind
                    && self.block_depth == 1 =>
            {
                if let Some((binding, path)) = BorrowChecker::place_key(target)
                    && path.is_empty()
                {
                    self.update_binding(binding, value);
                }
                self.visit_expr(value);
                return;
            }
            HirStatementKind::Return(value) => {
                if let Some(value) = value {
                    self.note_result(value);
                } else {
                    self.complete = false;
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expression: &HirExpression) {
        if matches!(expression.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        if matches!(expression.kind, HirExpressionKind::Assign(..)) {
            // An assignment nested in a branch, expression, or non-root block
            // cannot be applied in visitor order without a control-flow join.
            self.complete = false;
        }
        walk_expr(self, expression);
    }
}

impl<'a> BorrowChecker<'a> {
    /// Start with empty diagnostics and indexes; borrow all companion arenas
    /// rather than cloning or extending the analyzed module's semantic facts.
    fn new(
        resolver: &'a Resolver,
        types: &'a TypeTable,
        interner: &'a Interner,
        policy: CheckPolicy,
        regions: Option<&'a RegionFacts>,
    ) -> Self {
        Self {
            types,
            interner,
            resolver,
            policy,
            regions,
            throw_sites: None,
            index: ModuleIndex::default(),
            body: BodyState::default(),
            own: OwnArgState::default(),
            errors: Vec::new(),
        }
    }

    /// Index declarations before visiting bodies so forward calls have the same
    /// parameter facts as calls to earlier declarations.
    fn check_program(&mut self, hir: &HirModule) {
        self.index_imported_methods();
        for item in &hir.items {
            self.index_item(item);
        }
        for item in &hir.items {
            self.check_item(item);
        }

        if let Some(entry) = &hir.entry {
            self.reset();
            self.check_block(entry);
        }
    }

    /// Retain function/method parameter rows and module-constant identities.
    fn index_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => self.index_function(item.def_id, func),
            HirItemKind::Struct(strukt) => {
                self.index.record_fields.insert(
                    item.def_id,
                    strukt
                        .fields
                        .iter()
                        .map(|field| RecordField {
                            name: field.name,
                            ty: field.ty,
                            tensor: matches!(self.types.get(field.ty), Type::Tensor(_, _)),
                            mutable: field.modifier == Some(radix_syntax::FieldModifier::Mut)
                                || self.types.is_mut_view(field.ty),
                        })
                        .collect(),
                );
                for method in &strukt.methods {
                    self.index_function(method.def_id, &method.func);
                    self.index.insert_local_method(
                        item.def_id,
                        method.func.name,
                        Self::declared_params(&method.func),
                        returned_parameter_indexes(&method.func, self.types, self.interner),
                    );
                }
            }
            HirItemKind::Constant(_) => self.own.note_module_const(item.def_id),
            _ => {}
        }
    }

    /// Record call contracts even for declarations without bodies; kernel and
    /// fragment identities additionally enable launch-wide argument checks.
    fn index_function(&mut self, def_id: DefId, func: &HirFunction) {
        self.index.insert_function(
            def_id,
            Self::declared_params(func),
            returned_parameter_indexes(func, self.types, self.interner),
            func.is_kernel,
        );
    }

    /// Seed imported method contracts from the resolver's file interfaces.
    fn index_imported_methods(&mut self) {
        let seed =
            |index: &mut ModuleIndex, class: DefId, methods: &[ImportedFileInterfaceMethod]| {
                for method in methods {
                    let params = method.sig.params.clone();
                    index.seed_imported_method(class, method.surface_name, params.clone());
                    index.seed_imported_method(class, method.name, params);
                }
            };
        for (class, fields, methods, _) in self.resolver.imported_file_structs() {
            self.index.record_fields.insert(
                class,
                fields
                    .iter()
                    .map(|field| RecordField {
                        name: field.name,
                        ty: field.ty,
                        tensor: matches!(self.types.get(field.ty), Type::Tensor(_, _)),
                        mutable: field.modifier == Some(radix_syntax::FieldModifier::Mut)
                            || self.types.is_mut_view(field.ty),
                    })
                    .collect(),
            );
            seed(&mut self.index, class, &methods);
        }
        for (class, methods) in self.resolver.imported_file_interfaces() {
            seed(&mut self.index, class, &methods);
        }
    }

    /// Reconstruct call-facing parameter modes from HIR declarations when a
    /// named callee lacks an expression type. Preserve access-marked type IDs.
    fn declared_params(func: &HirFunction) -> Vec<ParamType> {
        func.params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: match param.mode {
                    HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
                    HirParamMode::Ref => SemanticParamMode::Ref,
                    HirParamMode::Mut => SemanticParamMode::MutRef,
                    HirParamMode::From => SemanticParamMode::Move,
                },
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect()
    }

    /// Check functions, struct methods, and constant initializers independently.
    fn check_item(&mut self, item: &HirItem) {
        match &item.kind {
            HirItemKind::Function(func) => self.check_function(func, None),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    let receiver = (!method.func.is_static
                        && method.receiver != radix_hir::HirReceiver::Owned)
                        .then_some(item.def_id);
                    self.check_function(&method.func, receiver);
                }
            }
            HirItemKind::Constant(const_item) => {
                self.reset();
                self.check_expr(&const_item.value);
            }
            _ => {}
        }
    }

    /// Seed parameter access roots before checking the body so writes and
    /// forwarding see declared restrictions.
    fn check_function(&mut self, func: &HirFunction, receiver: Option<DefId>) {
        if func.field_walk_template {
            return;
        }
        self.reset();
        if let Some(receiver) = receiver {
            self.body.control.return_params.insert(receiver);
        }
        self.body.control.ret_ty = func.ret_ty;
        for tp in &func.type_params {
            if tp.constraint == radix_hir::HirTypeParamConstraint::Page {
                self.body.control.page_params.insert(tp.name);
            }
        }
        self.body.control.body_kind = if func.is_kernel {
            BodyKind::Kernel
        } else {
            BodyKind::Host
        };
        for param in &func.params {
            if self.param_can_back_ref_return(param) {
                self.body.control.return_params.insert(param.def_id);
            }
            self.register_function_param(param);
        }
        if let Some(body) = &func.body {
            self.check_return_block(body);
            self.emit_mode_lints();
        }
    }

    /// Register one function parameter's visibility, access flags, and usage summary.
    fn register_function_param(&mut self, param: &HirParam) {
        self.body.bindings.set_name(param.def_id, param.name);
        self.body.lexical.bind_param(
            param.def_id,
            self.types.is_explicit_value(param.ty),
            self.param_return_is_borrowed(param),
        );
        self.body.ledger.ensure_state(param.def_id);
        if self.is_view_ref_type(param.ty) {
            self.body
                .aliases
                .bounded_view_roots
                .insert(param.def_id, std::iter::once(param.def_id).collect());
        }
        self.note_type_access_flags(param.def_id, param.ty);
        if matches!(param.mode, HirParamMode::Mut) || self.types.is_mut_view(param.ty) {
            self.body
                .bindings
                .set_flag(param.def_id, BindingFlags::MUT_PARAM);
        }
        let (marker, inner) = self.types.peel_access_marker(param.ty);
        if matches!(param.mode, HirParamMode::Owned | HirParamMode::Axis) && marker.is_none() {
            self.body
                .bindings
                .set_flag(param.def_id, BindingFlags::UNMARKED_PARAM);
            self.own.note_unmarked_param(param.def_id);
            if matches!(self.types.get(inner), Type::Tensor(_, _)) {
                self.body
                    .bindings
                    .set_flag(param.def_id, BindingFlags::NONMUT_TENSOR_PARAM);
            } else if self.is_aliasing_type(inner) {
                self.body
                    .bindings
                    .set_flag(param.def_id, BindingFlags::NONMUT_AGG_PARAM);
            }
        }
        self.body.bindings.set_param_usage(
            param.def_id,
            ParamUsage {
                mode: param.mode,
                marker,
                span: param.span,
                facts: ParamUsageFacts::default(),
            },
        );
    }

    /// Forget body-local flow, aliases, and borrow locations, but preserve
    /// module-wide call indexes, module constants, and accumulated findings.
    fn reset(&mut self) {
        self.body = BodyState::default();
        self.own.reset();
    }

    fn exits(&self) -> ExitAnalysis<'_> {
        ExitAnalysis::new(self.types).with_optional_throw_sites(self.throw_sites)
    }

    /// Keep a block's borrows through its tail expression, then release them.
    fn check_block(&mut self, block: &HirBlock) {
        self.check_block_result(block, false);
    }

    fn check_return_block(&mut self, block: &HirBlock) {
        self.check_block_result(block, true);
    }

    fn check_block_result(&mut self, block: &HirBlock, returns: bool) {
        let frame = self.body.lexical.enter_block();
        self.push_scope();
        let mut reaches = true;
        for stmt in &block.statements {
            self.check_stmt(stmt);
            reaches = self.exits().stmt(stmt).has(Exits::NORMAL);
            if !reaches {
                break;
            }
        }
        if reaches && let Some(expr) = &block.expr {
            if returns {
                self.check_return_expr(expr);
            } else {
                self.check_expr(expr);
            }
        }
        self.pop_scope();
        self.body.lexical.exit_block(frame);
    }

    /// Distinguish unconditional statement rebinds from guarded/nested ones so
    /// alias replacement does not erase storage still reachable on another path.
    fn check_stmt(&mut self, stmt: &HirStatement) {
        let straight = matches!(
            &stmt.kind,
            HirStatementKind::Expr(expr) if matches!(expr.kind, HirExpressionKind::Assign(..))
        );
        if !straight {
            self.body.control.enter_nested_flow();
        }
        self.check_stmt_inner(stmt);
        if !straight {
            self.body.control.exit_nested_flow();
        }
    }

    /// Select the statement's region location before its access events.
    fn check_stmt_inner(&mut self, stmt: &HirStatement) {
        self.body.control.stmt_node = self
            .regions
            .and_then(|facts| facts.cfg().node_for_hir_id(stmt.id));
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                self.check_local_decl(local, stmt.span);
                if let Some(init) = &local.init {
                    self.check_local_init(local, init);
                    if local.is_await && self.exits().await_can_throw(init) {
                        self.record_error_marks();
                    }
                }
            }
            HirStatementKind::Expr(expr) => {
                self.check_statement_fill(expr);
                self.visit_at_cfg_node(expr);
            }
            HirStatementKind::Return(value) => {
                if let Some(expr) = value {
                    self.check_redde_expr(expr);
                }
            }
            HirStatementKind::ReturnThread(value) => {
                if let Some(expr) = value {
                    self.check_expr(expr);
                }
            }
            HirStatementKind::ReduceNext(expr) => self.check_expr(expr),
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Pass => {}
            HirStatementKind::IncDec(inc_dec) => self.check_lvalue(&inc_dec.target),
            HirStatementKind::Guard(custodi) => {
                for clause in &custodi.clauses {
                    self.check_expr(&clause.cond);
                    self.check_block(&clause.body);
                }
            }
        }
    }

    /// Register writability and type markers before the initializer.
    fn check_local_decl(&mut self, local: &radix_hir::HirLocal, stmt_span: Span) {
        self.body.bindings.set_name(local.def_id, local.name);
        let is_bounded = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty))
            .is_some_and(|ty| self.types.is_explicit_value(ty));
        self.body.lexical.bind_local(local.def_id, is_bounded);
        if !local.mutable {
            self.body
                .bindings
                .set_flag(local.def_id, BindingFlags::IMMUTABLE_LOCAL);
        }
        self.body.ledger.ensure_state(local.def_id);
        if let Some(HirExpression {
            kind: HirExpressionKind::Closure(_, _, _, closure_body),
            ..
        }) = &local.init
        {
            let known = self.body.ledger.known_defs();
            self.note_closure_captures(local.def_id, closure_body, &known);
        }
        if let Some(ty) = local.ty {
            self.note_type_access_flags(local.def_id, ty);
            if self.types.is_mut_view(ty) {
                self.warn_mut_local(stmt_span);
            }
        }
    }

    /// Record declared `ref`/`mut`/`copy`/`own` access flags for `def_id` from `ty`.
    fn note_type_access_flags(&mut self, def_id: DefId, ty: TypeId) {
        if self.types.is_ref_view(ty) {
            self.body.bindings.set_flag(def_id, BindingFlags::REF_ROOT);
        }
        if self.types.is_mut_view(ty) {
            self.body.bindings.set_flag(def_id, BindingFlags::MUT_ROOT);
        }
        if self.types.is_copy_view(ty) {
            self.body.bindings.set_flag(def_id, BindingFlags::COPY_ROOT);
        }
        if self.types.is_exclusive_value(ty) {
            self.body.bindings.set_flag(def_id, BindingFlags::OWN_ROOT);
        }
    }

    fn check_return_expr(&mut self, expr: &HirExpression) {
        self.body.control.arm_return();
        self.visit_at_cfg_node(expr);
    }

    /// Check the value returned by a `redde` statement: reject escaping tensor
    /// views in host bodies, record parameter return demand, and arm return checks.
    fn check_redde_expr(&mut self, expr: &HirExpression) {
        // Kernel return values are written to the caller's output buffer by
        // device lowering, so a view-producing expression is materialized at
        // this boundary rather than escaping. A host return may still forward a
        // view whose every origin is a borrowed parameter of this function.
        if self.stores_tensor_view(expr) && !self.body.control.body_kind.is_kernel() {
            let origins = self.tensor_view_origins(expr);
            let allowed = !origins.is_empty()
                && origins
                    .iter()
                    .all(|root| self.body.control.return_params.contains(root));
            if !allowed {
                self.error(
                    SemanticErrorKind::ModeMismatch,
                    ISSUE_TENSOR_VIEW_ESCAPE,
                    expr.span,
                );
            }
        }
        if let Some(def_id) = Self::root_def_id(expr)
            && let Some(usage) = self.body.bindings.param_usage_mut(def_id)
        {
            usage.facts.record(ParamUsageFacts::RETURNED);
        }
        self.check_return_expr(expr);
    }

    /// A projection or a parameter is not a movable local return.
    fn check_bounded_return(&mut self, value: &HirExpression) {
        if self
            .body
            .control
            .ret_ty
            .is_some_and(|ty| super::borrow_region::unbounded_byte_ref(self.types, ty))
        {
            let valid = self.regions.is_some_and(|facts| {
                facts.bounded_places(value, false).is_some_and(|places| {
                    places.into_iter().all(|(source, _)| {
                        if facts.has_unknown_bounded_origin(source) {
                            return false;
                        }
                        if let Some(roots) = self.body.aliases.bounded_view_roots.get(&source) {
                            return !roots.is_empty()
                                && roots
                                    .iter()
                                    .all(|root| self.body.control.return_params.contains(root));
                        }
                        if self.body.control.return_params.contains(&source) {
                            return true;
                        }
                        let mut regions = facts.regions_for(source).peekable();
                        regions.peek().is_some()
                            && regions.all(|region| {
                                self.body.control.return_params.contains(&region.source)
                            })
                    })
                })
            });
            if !valid {
                self.report_bounded_view_return(
                    Self::bounded_view_diagnostic_root(value),
                    value.span,
                );
            }
            return;
        }
        if let HirExpressionKind::Path(view) = value.kind
            && let Some(roots) = self.body.aliases.bounded_view_roots.get(&view)
        {
            let allowed = self
                .body
                .control
                .ret_ty
                .is_some_and(|ty| self.types.is_ref_view(ty))
                && roots
                    .iter()
                    .all(|root| self.body.control.return_params.contains(root))
                && !self
                    .regions
                    .is_some_and(|facts| facts.has_unknown_bounded_origin(view));
            if !allowed {
                self.report_bounded_view_return(Some(view), value.span);
            }
            return;
        }
        // A direct bounded local or non-`ref` parameter is not a caller-facing
        // `ref` borrow that can be returned as a bounded `ref` view.
        if let HirExpressionKind::Path(source) = value.kind
            && (self.body.lexical.bounded_buffer_roots.contains(&source)
                || value.ty.is_some_and(|ty| {
                    self.types.is_bounded_buffer(ty) || self.types.is_bounded_text(ty)
                }))
            && !self.body.control.return_params.contains(&source)
            && self
                .body
                .control
                .ret_ty
                .is_some_and(|ty| self.is_view_ref_type(ty))
        {
            self.report_bounded_view_return(Some(source), value.span);
            return;
        }
        // A borrowed call result must not silently become an owned return.
        if self.is_bounded_view_result(value)
            && matches!(
                value.kind,
                HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
            )
            && !self
                .body
                .control
                .ret_ty
                .is_some_and(|ty| self.types.is_ref_view(ty))
        {
            self.report_bounded_view_return(Self::bounded_view_diagnostic_root(value), value.span);
            return;
        }
        // Owning the aggregate does not make an embedded view own its buffer.
        if matches!(
            value.kind,
            HirExpressionKind::Array(..)
                | HirExpressionKind::Tuple(..)
                | HirExpressionKind::Struct(..)
                | HirExpressionKind::Ascribe { .. }
        ) && let Some(view) = self.stored_bounded_view(value)
        {
            self.report_bounded_view_return(Self::bounded_view_diagnostic_root(view), value.span);
            return;
        }
        // An opaque call's candidate arguments are sufficient to freeze storage,
        // but cannot establish that its result is derived only from those arguments.
        if matches!(
            value.kind,
            HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
        ) && self
            .body
            .control
            .ret_ty
            .is_some_and(|ty| self.is_view_ref_type(ty))
            && self
                .regions
                .is_some_and(|facts| facts.bounded_places(value, false).is_none())
        {
            self.report_bounded_view_return(Self::bounded_view_diagnostic_root(value), value.span);
            return;
        }
        // A conditional or a proven ref-returning call can select a local even when
        // the expression itself is not a place. Check every possible named origin.
        if self
            .body
            .control
            .ret_ty
            .is_some_and(|ty| self.is_view_ref_type(ty))
            && !matches!(value.kind, HirExpressionKind::Path(_))
            && let Some(places) = self
                .regions
                .and_then(|facts| facts.bounded_places(value, true))
                .or_else(|| super::borrow_region::bounded_ref_known_places(value))
        {
            for (source, _) in places {
                let roots = self.body.aliases.bounded_view_roots.get(&source);
                let invalid = roots.map_or_else(
                    || !self.body.control.return_params.contains(&source),
                    |roots| {
                        roots
                            .iter()
                            .any(|root| !self.body.control.return_params.contains(root))
                            || self
                                .regions
                                .is_some_and(|facts| facts.has_unknown_bounded_origin(source))
                    },
                );
                if invalid {
                    self.report_bounded_view_return(Some(source), value.span);
                    return;
                }
            }
            return;
        }
        if let Some(root) = Self::bounded_return_root(value)
            && (!matches!(value.kind, HirExpressionKind::Path(_))
                || self.body.lexical.bounded_return_params.contains(&root))
        {
            self.report_bounded_named_place(value, root);
        }
    }

    fn report_bounded_view_return(&mut self, view: Option<DefId>, span: Span) {
        let name = view
            .and_then(|id| self.def_spelling(id))
            .unwrap_or_else(|| "<view>".to_owned());
        self.errors.push(
            SemanticError::from_id(
                DiagnosticId::RefViewEscapeReturn,
                SemanticErrorKind::LifetimeMismatch,
                span,
            )
            .with_arg("name", name)
            .with_arg("issue", "ref_view_escape_return"),
        );
    }

    /// Whether a parameter carries an explicit `ref` borrow and may back a
    /// returned bounded `ref` view (`→ ref T`). Unmarked, `mut`, `own`, and
    /// `copy` parameters cannot back a returned bounded view (`E1539`).
    fn param_can_back_ref_return(&self, param: &HirParam) -> bool {
        matches!(param.mode, HirParamMode::Ref) || self.types.is_ref_view(param.ty)
    }

    /// Whether returning such a parameter itself stays a read-only-root refusal.
    fn param_return_is_borrowed(&self, param: &HirParam) -> bool {
        if self
            .body
            .control
            .ret_ty
            .is_some_and(|ty| super::borrow_region::unbounded_byte_ref(self.types, ty))
        {
            return matches!(param.mode, HirParamMode::Ref | HirParamMode::Mut);
        }
        !matches!(param.mode, HirParamMode::From) && !self.types.is_exclusive_value(param.ty)
    }

    /// Returned places stop at calls, whose results are fresh values.
    fn bounded_return_root(expr: &HirExpression) -> Option<DefId> {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => Some(*def_id),
            HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Index(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::NonNull(
                inner,
                radix_hir::HirNonNullKind::Value
                | radix_hir::HirNonNullKind::Member(_)
                | radix_hir::HirNonNullKind::Index(_),
            ) => Self::bounded_return_root(inner),
            _ => None,
        }
    }

    fn report_bounded_named_place(&mut self, value: &HirExpression, source: DefId) {
        if value.ty.is_some_and(|ty| self.types.is_explicit_value(ty)) {
            let mut error = SemanticError::from_id(
                DiagnosticId::BoundedBufferNamedPlace,
                SemanticErrorKind::BoundedBufferCapture,
                value.span,
            );
            if let Some(name) = self.def_spelling(source) {
                error = error.with_arg("name", name);
            }
            self.errors.push(error);
        }
    }

    /// Apply acquisition semantics before recording ordinary storage aliases.
    fn check_local_init(&mut self, local: &radix_hir::HirLocal, init: &HirExpression) {
        self.check_local_mut_init_origins(local, init);
        if local
            .ty
            .is_some_and(|ty| super::borrow_region::unbounded_byte_ref(self.types, ty))
            && self.is_bounded_view_result(init)
            && self
                .regions
                .is_some_and(|facts| facts.bounded_places(init, false).is_none())
        {
            self.report_bounded_view_store(Self::bounded_view_diagnostic_root(init), init.span);
            self.check_expr(init);
            return;
        }
        let direct_view = matches!(init.kind, HirExpressionKind::Path(_));
        if (!direct_view
            && !(local.ty.is_some_and(|ty| self.is_view_ref_type(ty))
                && (self.is_bounded_view_result(init)
                    || self
                        .regions
                        .and_then(|facts| facts.bounded_places(init, false))
                        .or_else(|| super::borrow_region::bounded_ref_places(init))
                        .is_some())))
            || (!local.ty.is_some_and(|ty| self.types.is_ref_view(ty))
                && (local.mutable || local.ty.is_some_and(|ty| self.types.is_mut_or_own_view(ty))))
        {
            self.check_bounded_view_store(init);
        }
        if self.stores_tensor_view(init) {
            self.check_local_tensor_view_init(local, init);
            return;
        }
        if local.ty.is_some_and(|ty| self.is_view_ref_type(ty))
            && let Some(source) = Self::root_def_id(init)
        {
            let inherited = self.body.aliases.bounded_view_roots.get(&source).cloned();
            let roots = inherited
                .clone()
                .unwrap_or_else(|| std::iter::once(source).collect());
            self.body
                .aliases
                .bounded_view_roots
                .insert(local.def_id, roots);
            if let Some(roots) = inherited {
                self.check_expr(init);
                for root in roots {
                    if !self
                        .regions
                        .is_some_and(|facts| facts.has_unknown_bounded_origin(root))
                    {
                        self.borrow_shared_with(root, Some(local.def_id), init.span);
                    }
                }
                self.note_de_alias(local.def_id, local.ty, init);
                self.note_bind_alias(local.def_id, local.ty, init, Rebind::Fresh);
                self.note_local_mutability_alias(local);
                return;
            }
        }
        if local.ty.is_some_and(|ty| self.is_view_ref_type(ty))
            && Self::root_def_id(init).is_none()
            && let Some(places) = self
                .regions
                .and_then(|facts| facts.bounded_places(init, true))
                .or_else(|| super::borrow_region::bounded_ref_known_places(init))
        {
            let byte_ref = local
                .ty
                .is_some_and(|ty| super::borrow_region::unbounded_byte_ref(self.types, ty));
            let mut sources = handroll::FxHashSet::default();
            for (source, path) in places {
                if byte_ref && let Some(facts) = self.regions {
                    let mut regions = facts.regions_for(source).peekable();
                    if regions.peek().is_some() {
                        sources.extend(regions.map(|r| (r.source, r.source_path.clone())));
                        continue;
                    }
                }
                if let Some(inherited) = self.body.aliases.bounded_view_roots.get(&source) {
                    sources.extend(inherited.iter().map(|&root| (root, Vec::new())));
                } else {
                    sources.insert((source, if byte_ref { path } else { Vec::new() }));
                }
            }
            // A partial set of places is not complete provenance: retain an
            // unreturnable local origin for any temporary alternative.
            let mut provenance: FxHashSet<_> = sources.iter().map(|(root, _)| *root).collect();
            if self
                .regions
                .and_then(|facts| facts.bounded_places(init, false))
                .or_else(|| super::borrow_region::bounded_ref_places(init))
                .is_none()
            {
                provenance.insert(local.def_id);
            }
            self.body
                .aliases
                .bounded_view_roots
                .insert(local.def_id, provenance);
            self.check_expr(init);
            let mut sorted: Vec<_> = sources.into_iter().collect();
            sorted.sort_unstable_by(|(a, path_a), (b, path_b)| {
                a.0.cmp(&b.0)
                    .then_with(|| path_a.iter().map(|x| x.0).cmp(path_b.iter().map(|x| x.0)))
            });
            for (root, path) in sorted {
                if !self
                    .regions
                    .is_some_and(|facts| facts.has_unknown_bounded_origin(root))
                {
                    self.borrow_place_with(
                        root,
                        path,
                        Some(local.def_id),
                        BorrowKind::Shared,
                        init.span,
                    );
                }
            }
            self.note_bind_alias(local.def_id, local.ty, init, Rebind::Fresh);
            self.note_local_mutability_alias(local);
            return;
        }
        if local.ty.is_some_and(|ty| self.is_view_ref_type(ty))
            && Self::root_def_id(init).is_none()
            && self
                .regions
                .and_then(|facts| facts.bounded_places(init, true))
                .or_else(|| super::borrow_region::bounded_ref_known_places(init))
                .is_none()
        {
            // The source is not a named place; its lifetime is not a parameter's.
            self.body
                .aliases
                .bounded_view_roots
                .insert(local.def_id, std::iter::once(local.def_id).collect());
        }
        if self.try_region_explicit_ref_init(local, init) {
            return;
        }
        self.check_local_init_rhs(local, init);
        self.note_de_alias(local.def_id, local.ty, init);
        self.note_bind_alias(local.def_id, local.ty, init, Rebind::Fresh);
        self.note_local_mutability_alias(local);
    }

    /// Reject binding a `mut` local directly from a non-`mut` tensor or aggregate parameter.
    fn check_local_mut_init_origins(&mut self, local: &radix_hir::HirLocal, init: &HirExpression) {
        if !local.ty.is_some_and(|ty| self.types.is_mut_view(ty)) {
            return;
        }
        let Some(root) = Self::root_def_id(init) else {
            return;
        };
        if let Some(param) = self.body.bindings.nonmut_tensor_origin(root) {
            self.nonmut_tensor_write_error(param, init.span);
        }
        if let Some(param) = self.body.bindings.nonmut_agg_origin(root) {
            self.nonmut_agg_write_error(param, init.span);
        }
    }

    /// Bind a read-only tensor view local, rejecting escaping or mutable view bindings.
    fn check_local_tensor_view_init(&mut self, local: &radix_hir::HirLocal, init: &HirExpression) {
        let disallowed = !self.is_tensor_view(init)
            || local.mutable
            || local.ty.is_some_and(|ty| self.types.is_mut_or_own_view(ty));
        if disallowed {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_ESCAPE,
                init.span,
            );
            self.check_expr(init);
            return;
        }
        let roots = self.tensor_view_origins(init);
        if roots.is_empty() {
            self.error(
                SemanticErrorKind::ModeMismatch,
                ISSUE_TENSOR_VIEW_ESCAPE,
                init.span,
            );
            self.check_expr(init);
            return;
        }
        self.body
            .aliases
            .tensor_view_roots
            .insert(local.def_id, roots.clone());
        self.check_expr(init);
        for root in roots {
            self.borrow_shared_with(root, Some(local.def_id), init.span);
        }
    }

    /// Route an explicit-ref initializer of a marked root through region tracking.
    fn try_region_explicit_ref_init(
        &mut self,
        local: &radix_hir::HirLocal,
        init: &HirExpression,
    ) -> bool {
        let HirExpressionKind::Ref(kind, inner) = &init.kind else {
            return false;
        };
        let Some(source) = Self::root_def_id(inner) else {
            return false;
        };
        let is_marked = self.body.bindings.has_flag(source, BindingFlags::MUT_ROOT)
            || self.body.bindings.has_flag(source, BindingFlags::REF_ROOT);
        if !self.tracks_explicit_ref(source) || !is_marked {
            return false;
        }
        self.check_projection_inputs(inner);
        match kind {
            radix_hir::HirRefKind::Shared => {
                self.borrow_shared_with(source, Some(local.def_id), init.span);
            }
            radix_hir::HirRefKind::Mutable => {
                self.borrow_mut_with(source, Some(local.def_id), init.span);
            }
        }
        true
    }

    /// Dispatch a local initializer's RHS according to the local's declared view marker.
    fn check_local_init_rhs(&mut self, local: &radix_hir::HirLocal, init: &HirExpression) {
        if local.ty.is_some_and(|ty| self.types.is_copy_view(ty)) {
            self.bind_copy_from(init);
        } else if local.ty.is_some_and(|ty| self.types.is_own_view(ty)) {
            self.bind_own_from(init);
        } else if local.ty.is_some_and(|ty| self.types.is_mut_view(ty)) {
            self.bind_mut_from(init, Some(local.def_id));
        } else if local.ty.is_some_and(|ty| self.types.is_ref_view(ty)) {
            self.bind_ref_from(init, Some(local.def_id));
        } else {
            self.check_expr(init);
        }
    }

    /// Preserve read-only access when a nonexclusive bind aliases a `de` place.
    fn note_de_alias(&mut self, local: DefId, ty: Option<TypeId>, init: &HirExpression) {
        let Some(ty) = ty else { return };
        if self.types.is_exclusive_value(ty) || !self.is_aliasing_type(ty) {
            return;
        }
        let Some(source) = Self::root_def_id(init) else {
            return;
        };
        if self.body.bindings.is_de_param(source)
            || self.body.bindings.has_flag(source, BindingFlags::DE_ALIAS)
        {
            self.body.bindings.set_flag(local, BindingFlags::DE_ALIAS);
        }
    }

    /// Record `const_agg_aliases` for immutable locals or `SHARED_INTO_VAR` for mutable aliases.
    fn note_local_mutability_alias(&mut self, local: &radix_hir::HirLocal) {
        if !local.mutable {
            self.body
                .bindings
                .set_flag(local.def_id, BindingFlags::CONST_AGG_ALIAS);
            return;
        }
        if let Some(roots) = self.body.aliases.bind_alias_roots.get(&local.def_id) {
            // A `varia` cell just bound from a parameter's plain place read
            // shares that parameter's state: conservatively retain its `mut`
            // for WARN008, even when no write through the alias is seen.
            for (root, _) in roots {
                if let Some(usage) = self.body.bindings.param_usage_mut(*root) {
                    usage.facts.record(ParamUsageFacts::SHARED_INTO_VAR);
                }
            }
        }
    }

    /// Enter the access-aware visitor rather than bypassing its special cases
    /// with the generic HIR walker.
    fn check_expr(&mut self, expr: &HirExpression) {
        self.visit_expr(expr);
    }

    /// Source spelling of a recorded local or parameter.
    fn def_spelling(&self, def_id: DefId) -> Option<String> {
        self.body
            .bindings
            .name(def_id)
            .and_then(|name| self.interner.strings().get(name.0 as usize))
            .map(ToString::to_string)
    }

    /// A write through an aggregate alias, using the immutable-write issue.
    fn nonmut_agg_write_error(&mut self, _origin: DefId, span: Span) {
        self.error(
            SemanticErrorKind::ImmutableAssignment,
            ISSUE_IMMUTABLE_SECOND_ASSIGNMENT,
            span,
        );
    }

    /// An in-place method call through a non-`mut` aggregate alias.
    fn nonmut_agg_method_error(&mut self, origin: DefId, method: Symbol, span: Span) {
        let mut error = SemanticError::from_id(
            ISSUE_MUTATING_METHOD_ON_IMMUTABLE,
            SemanticErrorKind::ImmutableAssignment,
            span,
        )
        .with_arg("binding", self.def_spelling(origin).unwrap_or_default());
        if let Some(name) = self.interner.strings().get(method.0 as usize) {
            error = error.with_arg("method", name.clone());
        }
        self.errors.push(error);
    }

    /// A write through a tensor parameter that is not marked `mut`.
    fn nonmut_tensor_write_error(&mut self, def_id: DefId, span: Span) {
        let mut error = SemanticError::from_id(
            ISSUE_ASSIGN_TO_NONMUT_TENSOR_PARAM,
            SemanticErrorKind::AssignToImmutableBorrow,
            span,
        );
        if let Some(spelling) = self.def_spelling(def_id) {
            error = error.with_arg("name", spelling);
        }
        self.errors.push(error);
    }

    /// A borrow conflict on `def_id`: the diagnostic names the place whose borrow is live.
    fn conflict(&mut self, id: DiagnosticId, def_id: DefId, span: Span) {
        let mut error = SemanticError::from_id(id, SemanticErrorKind::MutableBorrowConflict, span);
        if let Some(spelling) = self.def_spelling(def_id) {
            error = error.with_arg("name", spelling);
        }
        self.errors.push(error);
    }

    /// Append a structured finding with a stable diagnostic ID.
    fn error(&mut self, kind: SemanticErrorKind, id: DiagnosticId, span: Span) {
        self.errors.push(SemanticError::from_id(id, kind, span));
    }

    /// Keep a discouraged mutable local traversable while reporting a warning.
    fn warn_mut_local(&mut self, span: Span) {
        self.errors.push(SemanticError::from_id(
            ISSUE_MUT_LOCAL,
            SemanticErrorKind::Warning(WarningKind::DiscouragedMutLocal),
            span,
        ));
    }

    /// Diagnose an acquisition whose source remained live, with a `copy` suggestion.
    fn error_own_bind(&mut self, id: DiagnosticId, span: Span) {
        self.errors.push(
            SemanticError::from_id(id, SemanticErrorKind::ModeMismatch, span)
                .with_arg("suggestion", SUGGESTION_COPY),
        );
    }

    /// Suggest weaker declared `mut`/`own` markers after the complete body has been traversed.
    fn emit_mode_lints(&mut self) {
        for usage in self.body.bindings.param_usages() {
            match usage.marker {
                Some(AccessMarker::Mut) => {
                    if !usage.facts.contains(ParamUsageFacts::MUTATED)
                        && !usage.facts.contains(ParamUsageFacts::PASSED_IN_OR_EX)
                        && !usage.facts.contains(ParamUsageFacts::SHARED_INTO_VAR)
                    {
                        self.errors.push(SemanticError::from_id(
                            ISSUE_UNUSED_MUT_PARAMETER,
                            SemanticErrorKind::Warning(WarningKind::UnusedMutRefParam),
                            usage.span,
                        ));
                    }
                }
                Some(AccessMarker::Own) => {
                    if !usage.facts.contains(ParamUsageFacts::PASSED_EX)
                        && !usage.facts.contains(ParamUsageFacts::RETURNED)
                        && !usage.facts.contains(ParamUsageFacts::MOVED)
                        && !usage.facts.contains(ParamUsageFacts::MUTATED)
                    {
                        self.errors.push(SemanticError::from_id(
                            ISSUE_UNUSED_OWN_PARAMETER,
                            SemanticErrorKind::Warning(WarningKind::UnusedMoveParam),
                            usage.span,
                        ));
                    }
                }
                Some(AccessMarker::Ref | AccessMarker::Copy) | None => {}
            }
        }
    }
}

#[cfg(test)]
pub(super) fn storage_places_for_test(
    bind_alias_roots: FxHashMap<DefId, FxHashSet<state::PlaceKey>>,
    field_storage: FxHashMap<DefId, Vec<(Vec<Symbol>, Option<Vec<state::PlaceKey>>)>>,
    query: &state::PlaceKey,
) -> FxHashSet<state::PlaceKey> {
    let resolver = Resolver::new();
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut checker =
        BorrowChecker::new(&resolver, &types, &interner, CheckPolicy::ModesOnly, None);
    checker.body.aliases.bind_alias_roots = bind_alias_roots;
    checker.body.aliases.records.field_storage = field_storage
        .into_iter()
        .map(|(root, rows)| {
            let converted = rows
                .into_iter()
                .map(|(path, known)| {
                    let prov = match known {
                        Some(targets) => state::FieldProvenance::Known(targets),
                        None => state::FieldProvenance::Unknown,
                    };
                    (path, prov)
                })
                .collect();
            (root, converted)
        })
        .collect();
    checker.storage_places(query)
}
