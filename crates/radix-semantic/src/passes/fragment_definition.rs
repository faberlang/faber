//! Definition-level effect admission for `@ nucleum fragment` functions and methods.
//!
//! Fragments may read and write explicit parameters, call other fragments, and use approved
//! device intrinsics. This is device-safety classification, not purity or a transitive effect
//! proof. Parameter effects are recognized by definition ID and syntactic projections; this
//! walk does not propagate aliases or inline callees. `kernel_legality` separately checks whole
//! kernels, `air_purity` checks its narrower lane subset, and MIR fragment instantiation checks
//! concrete call boundaries. Passing this check does not certify those other obligations.
//!
//! Input is lowered, typechecked HIR with the resolver, type arena, and interner from that same
//! analysis. Local IDs must be unique within the module: the checker retains declared-local IDs
//! across nested blocks and resets them only between fragments. Recovery `Error` expressions are
//! tolerated without a duplicate refusal. Missing symbol metadata is not diagnosed here;
//! collection, resolution, and typechecking remain responsible for valid input identities.
//!
//! `check` returns a `FragmentDefinitionReport`: one summary per fragment definition, including
//! declarations without bodies, plus accumulated `OperandTypesInvalid` diagnostics. Issues are
//! `nucleum_fragment_effect` for refused effects and `nucleum_fragment_context` for disallowed
//! callee roles. Summaries record admitted direct effects even around refusals; callers must
//! examine `errors` rather than treating table presence as proof of admission. Calls are recorded
//! once, not expanded into the callee's effects, and diagnostics do not stop the remaining walk.
//!
//! The semantic coordinator and package metadata collection no longer call this checker.
//! Inputs remain immutable; only report-local maps and vectors are populated. The shared
//! intrinsic admission list is initialized
//! lazily in memory. No source files are loaded and no host code or processes are executed.

use std::sync::LazyLock;

use crate::{Resolver, SemanticError, SemanticErrorKind, SymbolKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirCape, HirExpression, HirExpressionKind, HirFunction,
    HirItemKind, HirLocal, HirModule, HirObjectField, HirObjectKey, HirStatement, HirStatementKind,
    NucleumRole,
};
use radix_lexer::{Interner, Span, Symbol};

/// Issue of a fragment-body refusal: the `reason` arg names the effect kind.
const ISSUE_EFFECT: &str = "nucleum_fragment_effect";
/// Issue of a fragment-call refusal: the callee's role is not callable from
/// a fragment; the `site` arg marks this as a definition-level judgement.
const ISSUE_CONTEXT: &str = "nucleum_fragment_context";

/// One admitted direct effect observed while checking a fragment definition.
/// This record is not an admission token: it can occur in a report with errors,
/// and it identifies neither an argument index nor a callee definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceEffect {
    /// The syntactic effect category; not a transitive callee or alias summary.
    pub kind: DeviceEffectKind,
    /// Source byte span of the parameter access or call that produced this record.
    pub span: Span,
}

/// Direct effect categories retained for later fragment-boundary checks.
/// Refused host effects appear as diagnostics, not additional variants here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceEffectKind {
    /// A read of a fragment parameter's value (an argument or a view of it).
    ArgumentRead,
    /// A write through a fragment parameter (the in-place device updates a
    /// fragment exists to provide).
    ArgumentWrite,
    /// A call to another `@ nucleum fragment` definition.
    FragmentCall,
    /// A resolver-recognized GPU builtin call, or an approved tensor-family
    /// receiver intrinsic. This is not a general host-method admission.
    DeviceIntrinsic,
}

/// Direct effects observed for one fragment definition in one HIR module.
/// Empty effects can mean an effect-free body, a missing body, or a refused
/// construct with no admitted effects; consult the accompanying report errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentEffectSummary {
    /// Module-local definition identity, equal to this summary's table key.
    /// It is meaningful only with the originating HIR and resolver.
    pub def_id: DefId,
    /// Admitted direct effects in checker visit order, with duplicates retained.
    /// A fragment call contributes one record rather than the callee's effects.
    pub effects: Vec<DeviceEffect>,
}

/// Per-definition device-effect summaries for every fragment in a module.
///
/// Keys are module-local definition IDs, not portable package identities.
/// For a table returned by `check`, missing entries mean no fragment with that
/// definition was visited, not that it has no effects. A default-constructed
/// table is empty and conveys no checking result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FragmentEffectTable {
    by_def: FxHashMap<DefId, FragmentEffectSummary>,
}

impl FragmentEffectTable {
    /// Borrow a summary by definition ID from the module that produced the table.
    /// `None` means no entry; an entry with no effects still returns `Some` and
    /// may belong to a refused fragment. Foreign-module ID collisions are not detected.
    #[must_use]
    pub fn get(&self, def_id: DefId) -> Option<&FragmentEffectSummary> {
        self.by_def.get(&def_id)
    }

    /// Borrow every summary with its matching definition key, in unspecified
    /// hash-map order. Empty means no entries, not a successful checking certificate.
    pub fn iter(&self) -> impl Iterator<Item = (DefId, &FragmentEffectSummary)> {
        self.by_def.iter().map(|(id, summary)| (*id, summary))
    }
}

/// Result of checking every fragment definition in a module.
///
/// `summaries` is filled even when `errors` is non-empty: a refused
/// fragment still gets its entry, with whatever effects were recorded
/// around the refusal.
#[derive(Debug, Clone)]
pub struct FragmentDefinitionReport {
    /// Direct effects of every visited fragment definition, refusals included.
    /// An empty table is normal for a module with no fragments.
    pub summaries: FragmentEffectTable,
    /// Definition/signature and body refusals, in checker visit order.
    /// Empty means this checker found no refusal; upstream semantic validity and
    /// downstream target or instantiation checks remain separate.
    pub errors: Vec<SemanticError>,
}

/// How a callable is classified for a call inside a fragment body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CalleeKind {
    /// `@ nucleum fragment`: the one call another fragment may make.
    Fragment,
    /// `@ nucleum` entry kernel: a dispatchable device stage, not a
    /// composable helper.
    Entry,
    /// Host or library function: a fragment may not call it.
    Ordinary,
}

/// Check every `@ nucleum fragment` definition against the device-safe
/// subset.
///
/// HIR, resolver definitions, type IDs, and symbols must come from the same
/// analysis. Function items and struct methods are indexed by role before their
/// fragment bodies are visited, so a call may refer to a later definition.
/// Non-fragment bodies and the module entry block are not checked here.
///
/// Returns direct-effect summaries even for refused fragments and accumulates
/// all diagnostics without short-circuiting. Calls are classified by role, not
/// recursively checked at each use; the caller must not ignore `errors` when
/// deciding admission. No input arena, resolver metadata, or HIR node is written.
///
/// # Panics
///
/// May panic if a visited type or symbol ID is out of bounds in its arena.
#[must_use]
pub fn check(
    hir: &HirModule,
    resolver: &Resolver,
    types: &TypeTable,
    interner: &Interner,
) -> FragmentDefinitionReport {
    let mut checker = FragmentDefinitionChecker {
        resolver,
        types,
        interner,
        roles: collect_callee_kinds(hir),
        method_index: collect_struct_method_defs(hir),
        param_ids: FxHashSet::default(),
        local_ids: FxHashSet::default(),
        effects: Vec::new(),
        errors: Vec::new(),
        summaries: FragmentEffectTable::default(),
    };
    checker.check_program(hir);
    FragmentDefinitionReport {
        summaries: checker.summaries,
        errors: checker.errors,
    }
}

/// The checker state: read-only compiler context plus the per-fragment
/// scratch that `check_item` resets for each definition.
struct FragmentDefinitionChecker<'a> {
    /// Symbol metadata for captured paths.
    resolver: &'a Resolver,
    /// Type table for receiver and type classification.
    types: &'a TypeTable,
    /// Name resolution.
    interner: &'a Interner,
    /// Every callable's role, precollected from the item list.
    roles: FxHashMap<DefId, CalleeKind>,
    /// Instance methods by (struct definition, method name).
    method_index: FxHashMap<(DefId, Symbol), DefId>,
    /// Parameters of the fragment under check: accesses to these are
    /// argument effects rather than captures.
    param_ids: FxHashSet<DefId>,
    /// Locals declared so far in the fragment under check: local reads and
    /// writes are private and effect-free.
    local_ids: FxHashSet<DefId>,
    /// Effects accumulated for the fragment under check.
    effects: Vec<DeviceEffect>,
    /// Refusals found, across all fragments.
    errors: Vec<SemanticError>,
    /// Finished per-definition summaries.
    summaries: FragmentEffectTable,
}

impl FragmentDefinitionChecker<'_> {
    /// Visit every function item and struct method; `check_item` filters
    /// fragments out itself.
    fn check_program(&mut self, hir: &HirModule) {
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(function) => {
                    self.check_item(item.def_id, function, item.span);
                }
                HirItemKind::Struct(strukt) => {
                    for method in &strukt.methods {
                        self.check_item(method.def_id, &method.func, method.span);
                    }
                }
                _ => {}
            }
        }
    }

    /// Check one definition if it is a fragment: reset the per-definition
    /// scratch, walk the body, then file the effects as its summary. Errors
    /// remain module-wide, so a later valid fragment cannot erase an earlier refusal.
    fn check_item(&mut self, def_id: DefId, function: &HirFunction, span: Span) {
        if function.field_walk_template || function.nucleum_role() != Some(NucleumRole::Fragment) {
            return;
        }
        self.param_ids = function.params.iter().map(|param| param.def_id).collect();
        self.local_ids.clear();
        self.effects.clear();
        self.check_fragment(function, span);
        self.summaries.by_def.insert(
            def_id,
            FragmentEffectSummary {
                def_id,
                effects: std::mem::take(&mut self.effects),
            },
        );
    }

    /// Signature-level refusals first: alternate exits, async or streaming
    /// posture, CLI arguments, and a missing body are all visible before the
    /// body is walked.
    fn check_fragment(&mut self, function: &HirFunction, span: Span) {
        if function.err_ty.is_some() {
            self.effect(span, "alternate_exit");
        }
        if function.is_async || function.posture.is_async() {
            self.effect(span, "async_posture");
        }
        if function.is_generator || function.posture.is_stream() {
            self.effect(span, "generator_posture");
        }
        if function.cli_args.is_some() {
            self.effect(span, "host_runtime");
        }
        let Some(body) = &function.body else {
            self.effect(span, "missing_body");
            return;
        };
        self.check_block(body);
    }

    /// Visit statements before the optional tail expression. Local IDs are not
    /// popped at block exit: globally distinct definition IDs, rather than names,
    /// distinguish bindings in disjoint lexical scopes.
    fn check_block(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.check_stmt(stmt);
        }
        if let Some(expr) = &block.expr {
            self.check_expr(expr);
        }
    }

    /// Check executable operands and mutation places without imposing general
    /// control-flow validity. Typechecking and lane-exit passes own placement of
    /// returns, breaks, and continues; a bare exit carries no effect operand here.
    fn check_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => self.check_local(local),
            HirStatementKind::Redde(Some(expr))
            | HirStatementKind::ReddeFilum(Some(expr))
            | HirStatementKind::ReduceNext(expr)
            | HirStatementKind::Expr(expr) => {
                self.check_expr(expr);
            }
            // Bare exits, loop break/continue, and the explicit no-op touch
            // no host storage; the fragment-abort forms are handled by the
            // caller that lowers them.
            HirStatementKind::Redde(None)
            | HirStatementKind::ReddeFilum(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::Siste
            | HirStatementKind::Rumpe
            | HirStatementKind::Perge
            | HirStatementKind::Tacet => {}
            HirStatementKind::IncDec(inc) => self.check_place(&inc.target, true),
            HirStatementKind::Custodi(custodi) => {
                for clause in &custodi.clauses {
                    self.check_expr(&clause.cond);
                    self.check_block(&clause.body);
                }
            }
        }
    }

    /// Register a local's identity and inspect its initializer. An awaited local
    /// is refused even if its initializer is otherwise device-compatible.
    fn check_local(&mut self, local: &HirLocal) {
        // A local joins the effect-free set before its initializer is
        // walked, so a self-referential path cannot poison it.
        self.local_ids.insert(local.def_id);
        if local.is_await {
            self.effect(local_span_or_init(local), "async_posture");
        }
        if let Some(init) = &local.init {
            self.check_expr(init);
        }
    }

    /// Classify each supported HIR shape explicitly and keep inspecting operands
    /// after a refusal. This is not a generic visitor: which children are walked
    /// and whether a path is a value, place, or callee determine its effect.
    fn check_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.check_path_value(*def_id, expr.span),
            HirExpressionKind::Literal(_)
            | HirExpressionKind::Insere(_)
            | HirExpressionKind::Vacua
            | HirExpressionKind::Error => {}
            HirExpressionKind::Widen { operand, .. } | HirExpressionKind::Unary(_, operand) => {
                self.check_expr(operand);
            }
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.check_expr(lhs);
                self.check_expr(rhs);
            }
            HirExpressionKind::Call(callee, _, args, _) => self.check_call(callee, args, expr.span),
            // `target ⇇ value` writes existing tensor storage; fragments admit
            // no such effect yet, so classify it as one instead of admitting it
            // silently.
            HirExpressionKind::CopyInto { target, value } => {
                self.effect(expr.span, "dynamic_function");
                self.check_expr(target);
                self.check_expr(value);
            }
            // `sink ⇇ item` writes through the sink, an effect fragments admit
            // no more than `⇇`.
            HirExpressionKind::SinkInto { sink, item } => {
                self.effect(expr.span, "dynamic_function");
                self.check_expr(sink);
                self.check_expr(item);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(call);
                for selector in selected_arguments {
                    self.check_expr(selector);
                }
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.check_method_call(receiver, *method, args, expr.span);
            }
            HirExpressionKind::Field(object, _) => self.check_expr(object),
            HirExpressionKind::Index(object, index) => {
                self.check_expr(object);
                self.check_expr(index);
            }
            HirExpressionKind::OptionalChain(object, _) | HirExpressionKind::NonNull(object, _) => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(object);
            }
            HirExpressionKind::Marked { expr: inner, .. } | HirExpressionKind::Praefixum(inner) => {
                self.check_expr(inner);
            }
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block) => {
                self.check_block(block);
            }
            HirExpressionKind::Si {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.check_expr(cond);
                if let Some(catch) = then_catch {
                    self.check_cape(catch);
                }
                self.check_block(then_block);
                if let Some(else_block) = else_block {
                    self.check_block(else_block);
                }
            }
            HirExpressionKind::Discerne {
                scrutinees, arms, ..
            } => {
                for scrutinee in scrutinees {
                    self.check_expr(scrutinee);
                }
                for arm in arms {
                    self.check_expr(&arm.body);
                }
            }
            HirExpressionKind::Dum(cond, block) => {
                self.check_expr(cond);
                self.check_block(block);
            }
            HirExpressionKind::Itera {
                iter: source,
                body: block,
                ..
            } => {
                self.check_expr(source);
                self.check_block(block);
            }
            HirExpressionKind::IteraLockstep { sources, body, .. } => {
                for source in sources {
                    self.check_expr(source);
                }
                self.check_block(body);
            }
            HirExpressionKind::IteraCampi {
                source,
                authored_body,
                steps,
                ..
            } => {
                self.check_expr(source);
                self.check_block(authored_body);
                for step in steps {
                    self.check_block(&step.body);
                }
            }
            HirExpressionKind::IteraRange { ranges, body, .. } => {
                for range in ranges {
                    self.check_expr(range);
                }
                self.check_block(body);
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                body,
                identity,
                ..
            } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(source);
                for extra in lockstep {
                    self.check_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.check_expr(group);
                }
                if let Some(body) = body {
                    self.check_block(body);
                }
                if let Some(identity) = identity {
                    self.check_expr(identity);
                }
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(init);
                self.check_expr(walk);
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(init);
                self.check_expr(nest);
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(source);
                if let Some(group) = group {
                    self.check_expr(group);
                }
                self.check_block(body);
            }
            HirExpressionKind::Sort { source, body, .. } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(source);
                if let Some(body) = body {
                    self.check_block(body);
                }
            }
            HirExpressionKind::Intervallum {
                start, end, step, ..
            } => {
                self.check_expr(start);
                self.check_expr(end);
                if let Some(step) = step {
                    self.check_expr(step);
                }
            }
            HirExpressionKind::Assign(lhs, rhs) => {
                self.check_place(lhs, true);
                self.check_expr(rhs);
            }
            HirExpressionKind::ConversioAssign {
                target,
                source,
                recovery,
                ..
            } => {
                if recovery.is_some() {
                    self.effect(expr.span, "alternate_exit");
                }
                self.check_place(target, true);
                self.check_expr(source);
                if let Some(recovery) = recovery {
                    self.check_expr(recovery);
                }
            }
            // An array literal allocates on the host heap, which a device
            // lane has none of.
            HirExpressionKind::Array(elements) => {
                self.effect(expr.span, "host_allocation");
                for element in elements {
                    match element {
                        radix_hir::HirArrayElement::Expr(inner)
                        | radix_hir::HirArrayElement::Spread(inner) => {
                            self.check_expr(inner);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, value) in fields {
                    self.check_expr(value);
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for element in elements {
                    self.check_expr(element);
                }
            }
            // Both formatting and console output are outside the admitted device
            // subset; the shared host-I/O reason covers either representation.
            HirExpressionKind::Scriptum(_, elements) | HirExpressionKind::Scribe(_, elements) => {
                self.effect(expr.span, "host_io");
                for element in elements {
                    self.check_expr(element);
                }
            }
            HirExpressionKind::ReadLine(_) => self.effect(expr.span, "host_io"),
            HirExpressionKind::Adfirma(cond, message) => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(cond);
                if let Some(message) = message {
                    self.check_expr(message);
                }
            }
            HirExpressionKind::Panic(message) => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(message);
            }
            HirExpressionKind::Throw(value) => {
                self.effect(expr.span, "alternate_exit");
                self.check_expr(value);
            }
            HirExpressionKind::Handled { body, catch } => {
                self.effect(expr.span, "alternate_exit");
                self.check_block(body);
                self.check_cape(catch);
            }
            // `trap`'s capture boundary locally resolves the body's alternate
            // exits — the effect is the same class as a local handler.
            HirExpressionKind::Trap(body) => {
                self.effect(expr.span, "alternate_exit");
                self.check_block(body);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.effect(expr.span, "alternate_exit");
                self.check_block(body);
                self.check_expr(default);
            }
            // A closure is a host function value: the device lane cannot
            // hold one, let alone call it.
            HirExpressionKind::Clausura(params, _, _, body) => {
                self.effect(expr.span, "dynamic_function");
                for param in params {
                    if let Some(default) = &param.default {
                        self.check_expr(default);
                    }
                }
                self.check_expr(body);
            }
            // `await` and `yield` are async/streaming posture by
            // definition, whatever function shape they appear in.
            HirExpressionKind::Cede(value) | HirExpressionKind::Yield(value) => {
                self.effect(expr.span, "generator_posture");
                self.check_expr(value);
            }
            HirExpressionKind::ReturnAwait(value) | HirExpressionKind::Await(value) => {
                self.effect(expr.span, "async_posture");
                self.check_expr(value);
            }
            HirExpressionKind::Verte {
                source, entries, ..
            } => {
                self.check_expr(source);
                if let Some(entries) = entries {
                    for field in entries {
                        self.check_object_field(field);
                    }
                }
            }
            HirExpressionKind::Conversio {
                source,
                target,
                recovery,
                ..
            } => {
                if recovery.is_some() {
                    self.effect(expr.span, "alternate_exit");
                }
                self.check_expr(source);
                if let radix_hir::HirConversioTarget::Intervallum(operand) = target {
                    self.check_expr(operand);
                }
                if let Some(recovery) = recovery {
                    self.check_expr(recovery);
                }
            }
            HirExpressionKind::Ad { opener, .. } => {
                self.effect(expr.span, "host_runtime");
                if let Some(opener) = opener {
                    self.check_expr(opener);
                }
            }
            // Taking or following an address reaches the host's object
            // memory; device values have no addresses here.
            HirExpressionKind::Ref(_, operand) | HirExpressionKind::Deref(operand) => {
                self.effect(expr.span, "address_taking");
                self.check_expr(operand);
            }
            HirExpressionKind::TypeCheck { expr: inner, .. } => {
                self.effect(expr.span, "unapproved_effect");
                self.check_expr(inner);
            }
            // `¶` builds text, like `scriptum`: not a device-lane value.
            HirExpressionKind::Format { value, .. } => {
                self.effect(expr.span, "host_io");
                self.check_expr(value);
            }
        }
    }

    /// Classify a direct path by callable role without also treating it as a
    /// first-class function value. Computed callees are refused, but their
    /// expressions and all arguments still contribute independent findings.
    fn check_call(&mut self, callee: &HirExpression, args: &[HirCallArg], span: Span) {
        match &callee.kind {
            HirExpressionKind::Path(def_id) => self.classify_path_callee(*def_id, span),
            other => {
                // Any callee expression but a path is a value computed at
                // run time (a closure, a field, an index): the device cannot
                // bind it statically. An `Error` callee means an earlier
                // phase already refused it.
                if !matches!(other, HirExpressionKind::Error) {
                    self.effect(callee.span, "dynamic_function");
                }
                self.check_expr(callee);
            }
        }
        self.check_call_args(args);
    }

    /// Classify a method call: a resolved module method by its role, an
    /// approved tensor intrinsic on a device receiver as a device intrinsic,
    /// anything else as a host callable.
    fn check_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        span: Span,
    ) {
        if let Some(def_id) =
            resolve_method_call_def(&self.method_index, receiver, method, self.types)
        {
            self.classify_path_callee(def_id, span);
        } else if is_allowed_device_method(self.interner.resolve(method))
            && self.is_device_receiver(receiver)
        {
            self.record(DeviceEffectKind::DeviceIntrinsic, span);
        } else {
            self.context(span, "host_callable");
        }
        self.check_expr(receiver);
        self.check_call_args(args);
    }

    /// Classify a callee named by path: a device builtin is an intrinsic, a
    /// fragment is a fragment call, and every other role is a context error
    /// naming why that role is not callable from a fragment.
    fn classify_path_callee(&mut self, def_id: DefId, span: Span) {
        if self.resolver.gpu_builtin(def_id).is_some() {
            self.record(DeviceEffectKind::DeviceIntrinsic, span);
            return;
        }
        match self
            .roles
            .get(&def_id)
            .copied()
            .unwrap_or(CalleeKind::Ordinary)
        {
            CalleeKind::Fragment => self.record(DeviceEffectKind::FragmentCall, span),
            CalleeKind::Entry => self.context(span, "entry_callee"),
            CalleeKind::Ordinary => self.context(span, "host_callable"),
        }
    }

    /// Inspect argument values in stored order; argument binding, spreads, and
    /// names have already been checked by typechecking and are not resolved here.
    fn check_call_args(&mut self, args: &[HirCallArg]) {
        for arg in args {
            self.check_expr(&arg.expr);
        }
    }

    /// Inspect runtime keys and present values in an object conversion entry;
    /// literal keys and absent values introduce no extra expression to check.
    fn check_object_field(&mut self, field: &HirObjectField) {
        match &field.key {
            // Literal keys are compile-time names.
            HirObjectKey::Ident(_) | HirObjectKey::String(_) => {}
            // Computed and spread keys read a run-time value.
            HirObjectKey::Computed(expr) | HirObjectKey::Spread(expr) => self.check_expr(expr),
        }
        if let Some(value) = &field.value {
            self.check_expr(value);
        }
    }

    /// A handler clause resolves the body's failures, so it is an alternate
    /// exit just like `cape` itself.
    fn check_cape(&mut self, cape: &HirCape) {
        self.effect(cape.span, "alternate_exit");
        self.check_block(&cape.body);
    }

    /// Walk a store or read target: paths and projections are places
    /// (argument or hidden-storage effects); anything else falls back to the
    /// value walk.
    fn check_place(&mut self, expr: &HirExpression, writing: bool) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.check_path_place(*def_id, expr.span, writing),
            HirExpressionKind::Field(object, _) => self.check_place(object, writing),
            HirExpressionKind::Index(object, index) => {
                self.check_place(object, writing);
                self.check_expr(index);
            }
            _ => self.check_expr(expr),
        }
    }

    /// A path used as a place: a parameter is an argument read/write, a
    /// local is free, and anything else is host state — writing it is hidden
    /// storage, reading it a capture (mutable captures refused, immutable
    /// captures deferred to the value walk).
    fn check_path_place(&mut self, def_id: DefId, span: Span, writing: bool) {
        if self.param_ids.contains(&def_id) {
            self.record(
                if writing {
                    DeviceEffectKind::ArgumentWrite
                } else {
                    DeviceEffectKind::ArgumentRead
                },
                span,
            );
            return;
        }
        if self.local_ids.contains(&def_id) {
            return;
        }
        if writing {
            self.effect(span, "hidden_storage");
            return;
        }
        if self
            .resolver
            .get_symbol(def_id)
            .is_some_and(|symbol| symbol.mutable)
        {
            self.effect(span, "captured_mut_host");
        } else {
            self.check_path_value(def_id, span);
        }
    }

    /// A path used as a value: parameters read as argument effects, locals
    /// are free, function values are dynamic functions, and other host
    /// symbols are captures (mutable ones refused). Immutable non-function
    /// symbols and missing resolver symbols produce no additional record here;
    /// this routine is not a replacement for resolution or capture lowering.
    fn check_path_value(&mut self, def_id: DefId, span: Span) {
        if self.param_ids.contains(&def_id) {
            self.record(DeviceEffectKind::ArgumentRead, span);
            return;
        }
        if self.local_ids.contains(&def_id) {
            return;
        }
        if self.resolver.gpu_builtin(def_id).is_some() {
            self.effect(span, "dynamic_function");
            return;
        }
        if let Some(symbol) = self.resolver.get_symbol(def_id) {
            if matches!(symbol.kind, SymbolKind::Function | SymbolKind::Method) {
                self.effect(span, "dynamic_function");
                return;
            }
            if symbol.mutable {
                self.effect(span, "captured_mut_host");
                return;
            }
            if let Some(ty) = symbol.ty
                && is_func_type(ty, self.types)
            {
                self.effect(span, "dynamic_function");
            }
        }
    }

    /// Whether the receiver is a device value (tensor family): only those
    /// carry the approved intrinsic set.
    fn is_device_receiver(&self, receiver: &HirExpression) -> bool {
        receiver
            .ty
            .is_some_and(|ty| is_device_value_type(ty, self.types))
    }

    /// Record a `nucleum_fragment_effect` refusal naming `reason`.
    fn effect(&mut self, span: Span, reason: &'static str) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::OperandTypesInvalid, span)
                .with_arg("issue", ISSUE_EFFECT)
                .with_arg("reason", reason),
        );
    }

    /// Record a `nucleum_fragment_context` refusal: `reason` names what the
    /// callee is, and the `site` arg marks that this was judged at the
    /// definition (not at a dispatch site).
    fn context(&mut self, span: Span, reason: &'static str) {
        self.errors.push(
            SemanticError::structured(SemanticErrorKind::OperandTypesInvalid, span)
                .with_arg("issue", ISSUE_CONTEXT)
                .with_arg("reason", reason)
                .with_arg("site", "definition"),
        );
    }

    /// Record one visible device effect at `span`.
    fn record(&mut self, kind: DeviceEffectKind, span: Span) {
        self.effects.push(DeviceEffect { kind, span });
    }
}

/// Awaits carry no own span; the initializer's span (or a default one when
/// the local has none) is the closest anchor a diagnostic can use.
fn local_span_or_init(local: &HirLocal) -> Span {
    local
        .init
        .as_ref()
        .map_or(Span::default(), |init| init.span)
}

/// Precompute every callable's role so a fragment body can classify its
/// callees without a second item walk.
fn collect_callee_kinds(hir: &HirModule) -> FxHashMap<DefId, CalleeKind> {
    let mut roles = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                roles.insert(item.def_id, callee_kind(function));
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    roles.insert(method.def_id, callee_kind(&method.func));
                }
            }
            _ => {}
        }
    }
    roles
}

/// A callable's role: fragment and entry come from `nucleum_role`; everything
/// else is an ordinary host callable.
fn callee_kind(function: &HirFunction) -> CalleeKind {
    match function.nucleum_role() {
        Some(NucleumRole::Fragment) => CalleeKind::Fragment,
        Some(NucleumRole::Entry) => CalleeKind::Entry,
        None => CalleeKind::Ordinary,
    }
}

/// Index every struct method by (struct definition, method name), the same
/// static resolution the typechecker guarantees for method calls.
fn collect_struct_method_defs(hir: &HirModule) -> FxHashMap<(DefId, Symbol), DefId> {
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

/// The definition a `receiver.name(..)` call binds to: peel the receiver's
/// type to its struct and look the method up in `method_index`. `None` when
/// the receiver is untyped, not a struct of this module, or the method is
/// not one of its methods.
pub(crate) fn resolve_method_call_def(
    method_index: &FxHashMap<(DefId, Symbol), DefId>,
    receiver: &HirExpression,
    method: Symbol,
    types: &TypeTable,
) -> Option<DefId> {
    let receiver_ty = receiver.ty?;
    let struct_def = struct_def_from_type(receiver_ty, types)?;
    method_index.get(&(struct_def, method)).copied()
}

/// The struct definition a type names, peeling refs, applications and
/// aliases. `None` for every other type (a contract, a primitive, …).
pub(crate) fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Whether the type is (or wraps) a function type: a value of it is a
/// callable the device cannot bind statically.
fn is_func_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Func(_) => true,
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Applied(inner, _)
        | Type::Option(inner) => is_func_type(*inner, types),
        _ => false,
    }
}

/// Whether the type is (or wraps) a device value: the tensor family whose
/// methods carry the approved intrinsic set.
pub(crate) fn is_device_value_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) | Type::Sparsa(_, _) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
            is_device_value_type(*inner, types)
        }
        _ => false,
    }
}

/// Tensor methods the device-fragment subset withholds from the AIR-lane
/// vocabulary: the reduction/arg-reduction family and the higher-order combine
/// family. This is the only hand-typed list here; the device set is derived
/// from it.
pub(crate) const DEVICE_EXCLUDED: &[&str] = &[
    "maxima",
    "minima",
    "argmaxima",
    "argminima",
    "reducta",
    "cumulata",
    "mappata",
    "filtrata",
];

/// Derived device-fragment admission set: every AIR-lane tensor intrinsic
/// except `DEVICE_EXCLUDED`. Computed once from the shared tensor row set, so
/// there is no second literal list to drift.
static ALLOWED_DEVICE_METHODS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    super::air_tensor_intrinsics::allowed_tensor_intrinsics()
        .iter()
        .copied()
        .filter(|method| !DEVICE_EXCLUDED.contains(method))
        .collect()
});

/// Borrow the lazily initialized device-fragment intrinsic-name admission set.
///
/// This public test-support surface lets intrinsic-bijection checks derive
/// candidates from the same table as body checking. Names come from the shared
/// AIR tensor list with `DEVICE_EXCLUDED` removed; ordering follows that list.
/// Membership alone does not admit a call: the checker also requires a device
/// receiver unless a module method resolved first. No typechecking or I/O occurs.
#[doc(hidden)]
#[must_use]
pub fn allowed_device_methods() -> &'static [&'static str] {
    ALLOWED_DEVICE_METHODS.as_slice()
}

/// Whether `method` is in the derived admission set.
pub(crate) fn is_allowed_device_method(method: &str) -> bool {
    ALLOWED_DEVICE_METHODS.contains(&method)
}
