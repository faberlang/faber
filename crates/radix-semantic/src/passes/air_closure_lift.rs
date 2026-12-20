//! Capture-free callback lifting before AIR purity admission.
//!
//! `lift` consumes typed HIR in place, with lane metadata keyed by the same `DefId`s and the
//! matching interner/type table. Inside AIR items it recognizes literal closures in the first
//! argument of selected higher-order method calls. It moves each accepted closure into a
//! synthetic synchronous function, marks that definition AIR, and replaces the closure with a
//! `Path` retaining the expression's ID, type, and span. Named operands and other closures stay
//! unchanged. The intrinsic registry and `passes::air_purity` still own receiver and subset
//! legality.
//!
//! Capture admission is structural, not an effect or escape analysis: top-level item definitions,
//! callback parameters, visited local declarations, and nested closure parameters are exempt;
//! other path definitions are captures. The type table is read-only. New symbols, item/statement
//! IDs, and lane entries are allocated here; resolver entries, presentation, and other semantic
//! side tables are not rebuilt. Callers must consume the rewritten HIR with its updated lanes.
//!
//! Rejected callbacks become error expressions and produce one capture diagnostic per rejected
//! closure, allowing the following purity walk to avoid a generic closure diagnostic. Successful
//! lifts are retained even when another callback fails; there is no rollback. No files or
//! processes are used. The named call edge is the shape later automatic-differentiation consumers
//! expect, but lifting alone proves neither AIR purity nor differentiability.
//!
//! `passes::air_purity::check` is the immediate caller: it runs this rewrite before its read-only
//! subset walk. The semantic coordinator runs those checks only after error-free earlier analysis
//! and AIR unrolling; the Faber re-emission route probes a cloned tree instead of retaining the
//! executable rewrite.

use crate::function_facts::{CaptureFact, CaptureMode, CaptureMutations};
use crate::{RadixLane, RadixLaneMetadata, SemanticError, SemanticErrorKind, Type, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_program};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirModule, HirParam,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;

/// Higher-order tensor methods whose first argument is a combine/callback.
///
/// The intrinsic registry owns whether a method exists on a given receiver. This predicate
/// only recognizes canonical method names whose first argument is eligible for AIR lifting;
/// it does not validate the receiver, argument count, or callback type.
pub(crate) fn is_higher_order_method(name: &str) -> bool {
    matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(name),
        Some(
            radix_intrinsics::IntrinsicId::Reduce
                | radix_intrinsics::IntrinsicId::Cumulate
                | radix_intrinsics::IntrinsicId::Map
                | radix_intrinsics::IntrinsicId::Filter
        )
    )
}

/// Rewrite eligible literal callbacks in AIR items into synthetic function items.
///
/// Supply HIR after typechecking, lane metadata for its definitions, and its own interner and
/// type table. The pass walks original items before the entry block and appends generated items
/// after traversal; nested callbacks are processed while their enclosing callback is still AIR.
/// This pass does not exclude generic AIR templates, even though the following purity walk does.
/// The entry block starts outside AIR context. Parameters and body nodes move without renumbering.
/// Generated functions have no generic parameters, are synchronous and finite, and derive
/// return/error types from explicit closure annotations, then the closure signature (with body
/// type as a final return fallback). If none of those sources supplies a type, the generated slot
/// remains `None`; lifting does not infer or validate it.
///
/// Only `lanes`, `interner`, and `hir` are mutated. No resolver or presentation records are
/// created for the synthetic declarations. `Ok(())` means capture admission found no errors,
/// not that every closure was lifted or that purity was established. Definition allocation starts
/// at `radix_types::CLOSURE_LIFT_DEF_ID_BASE` and skips definitions reported by the HIR walker;
/// it does not enforce the upper boundary of that reserved band. The saturating counters assume
/// ID space remains available: definition exhaustion can fail to terminate, while node-ID
/// exhaustion can reuse an ID.
///
/// # Errors
///
/// Returns accumulated `AirPurityViolation` diagnostics with issue `closure_capture`, one per
/// rejected callback. The primary span covers the closure; arguments carry capture names and
/// debug-formatted first-use spans in traversal order. Each rejected callback remains an error
/// node with its original ID/type/span. Successful rewrites and lane/interner additions are not
/// rolled back on error.
///
/// # Panics
///
/// Panics if a type or symbol accessed by the pass is out of bounds in its supplied arena.
/// Closure-signature alias chains must terminate; this pass does not detect cycles.
pub fn lift(
    hir: &mut HirModule,
    lanes: &mut RadixLaneMetadata,
    interner: &mut Interner,
    types: &TypeTable,
) -> Result<(), Vec<SemanticError>> {
    let index = DefinitionIndex::from_hir(hir);
    let mut visitor = LiftVisitor::new(index, lanes, interner, types);
    radix_hir::visit::walk_program_mut(&mut visitor, hir);
    // Appending after the walk prevents newly generated bodies from being visited twice;
    // lift_callback has already visited their nested higher-order calls in AIR context.
    hir.items.extend(visitor.pending);

    if visitor.errors.is_empty() {
        Ok(())
    } else {
        Err(visitor.errors)
    }
}

/// Snapshot of module-level exemptions, diagnostic names, and allocation occupancy before edits.
#[derive(Default)]
struct DefinitionIndex {
    /// Only top-level item identities are exempt from capture checks by this set.
    module_defs: FxHashSet<DefId>,
    /// Names reported by the HIR definition walker; absent names use a numeric diagnostic fallback.
    names: FxHashMap<DefId, Symbol>,
    /// Definitions encountered by the walker, used to avoid allocating over an existing binding.
    used_defs: FxHashSet<DefId>,
    /// Largest visited item, expression, or statement ID; blocks have no separate HIR ID.
    max_hir_id: u32,
}

impl DefinitionIndex {
    /// Gather identities before mutation so moved nodes and pending items cannot hide collisions.
    fn from_hir(hir: &HirModule) -> Self {
        let mut index = Self::default();
        for item in &hir.items {
            index.module_defs.insert(item.def_id);
        }

        let mut collector = IndexCollector { index: &mut index };
        walk_program(&mut collector, hir);
        index
    }
}

/// Use the shared HIR walker for both definition occupancy and the node-ID high-water mark.
struct IndexCollector<'a> {
    index: &'a mut DefinitionIndex,
}

impl HirVisitor for IndexCollector<'_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.index.used_defs.insert(def_id);
        self.index.names.insert(def_id, name);
    }

    fn visit_item(&mut self, item: &HirItem) {
        self.index.max_hir_id = self.index.max_hir_id.max(item.id.0);
        radix_hir::visit::walk_item(self, item);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        self.index.max_hir_id = self.index.max_hir_id.max(expr.id.0);
        walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        self.index.max_hir_id = self.index.max_hir_id.max(stmt.id.0);
        radix_hir::visit::walk_stmt(self, stmt);
    }
}

/// Stateful rewrite with an item-scoped AIR flag and a deferred list of new module items.
///
/// Existing definition/name sets remain the pre-lift snapshot except that allocated definitions
/// enter `used_defs`. Generated definitions are immediately registered in `lanes`.
struct LiftVisitor<'a> {
    module_defs: FxHashSet<DefId>,
    names: FxHashMap<DefId, Symbol>,
    /// Reported definitions, not arbitrary `Path` references into other namespaces.
    used_defs: FxHashSet<DefId>,
    /// Candidate starting in the lift band; collisions advance the same saturating counter.
    next_def_id: u32,
    /// Item/statement IDs are new; moved parameters and body expressions keep their old IDs.
    next_hir_id: u32,
    lanes: &'a mut RadixLaneMetadata,
    interner: &'a mut Interner,
    types: &'a TypeTable,
    /// Selected by the carrying item's lane; no separate entry-block lane is installed.
    in_air_function: bool,
    /// Nested lifts enter this list before their enclosing lift, preserving discovery order.
    pending: Vec<HirItem>,
    errors: Vec<SemanticError>,
}

impl<'a> LiftVisitor<'a> {
    /// Start in non-AIR context; each item selects its own lane rather than inheriting the last.
    /// Counters are based on the pre-edit tree so deferred items cannot invalidate the next ID.
    fn new(
        index: DefinitionIndex,
        lanes: &'a mut RadixLaneMetadata,
        interner: &'a mut Interner,
        types: &'a TypeTable,
    ) -> Self {
        Self {
            module_defs: index.module_defs,
            names: index.names,
            used_defs: index.used_defs,
            next_def_id: radix_types::CLOSURE_LIFT_DEF_ID_BASE,
            next_hir_id: index.max_hir_id.saturating_add(1),
            lanes,
            interner,
            types,
            in_air_function: false,
            pending: Vec::new(),
            errors: Vec::new(),
        }
    }

    /// Allocate starting at the closure-lift base, skipping occupied, invalid, and companion IDs.
    ///
    /// There is no upper-band check. Once all remaining candidates are companion IDs or invalid,
    /// the saturating counter cannot reach another admissible ID and the loop does not terminate.
    fn fresh_def_id(&mut self) -> DefId {
        loop {
            let candidate = DefId(self.next_def_id);
            self.next_def_id = self.next_def_id.saturating_add(1);
            if candidate != DefId::INVALID
                && !candidate.is_companion()
                && self.used_defs.insert(candidate)
            {
                return candidate;
            }
        }
    }

    /// Allocate above the original node-ID maximum; saturation is not an overflow check.
    fn fresh_hir_id(&mut self) -> HirId {
        let id = HirId(self.next_hir_id);
        self.next_hir_id = self.next_hir_id.saturating_add(1);
        id
    }

    /// Move one literal closure into a queued function and return its path replacement.
    ///
    /// `Err(())` means either the operand was not a closure, or captures were diagnosed. The
    /// caller has already installed an error placeholder and only replaces it on `Ok`. Capture
    /// rejection happens before recursive lifting so a refused body does not create orphan items.
    /// Accepted bodies can still contain a failed nested callback; that diagnostic is retained
    /// and does not prevent construction of the enclosing function.
    fn lift_callback(&mut self, closure: HirExpression) -> Result<HirExpression, ()> {
        let HirExpression {
            id,
            kind: HirExpressionKind::Closure(params, explicit_ret, explicit_err, mut body),
            ty: closure_ty,
            span,
        } = closure
        else {
            return Err(());
        };

        let captures = collect_captures(&body, &params, &self.module_defs);
        if !captures.is_empty() {
            self.errors.push(self.capture_error(span, &captures));
            return Err(());
        }

        // Nested higher-order combines get the same treatment while the
        // enclosing closure still has its AIR-function context.
        self.visit_expr_mut(body.as_mut());

        // Explicit annotations win; inferred function types fill omitted channels without
        // interning a replacement type or requiring the body itself to have a signature.
        let return_ty = explicit_ret
            .or_else(|| closure_signature(closure_ty, self.types).map(|sig| sig.ret))
            .or(body.ty);
        let err_ty = explicit_err
            .or_else(|| closure_signature(closure_ty, self.types).and_then(|sig| sig.err));
        let def_id = self.fresh_def_id();
        let name = self.interner.intern(&format!("__air_closure_{}", def_id.0));
        let body_span = body.span;
        // Keep the original body as a single return operand, preserving its evaluation once.
        let body_statement = radix_hir::HirStatement {
            id: self.fresh_hir_id(),
            kind: radix_hir::HirStatementKind::Return(Some(*body)),
            span: body_span,
        };
        let function = HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: return_ty,
            err_ty,
            body: Some(HirBlock::simple(vec![body_statement], None, body_span)),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        };
        let item_id = self.fresh_hir_id();
        self.pending.push(HirItem {
            annotations: Vec::new(),
            id: item_id,
            def_id,
            kind: HirItemKind::Function(Box::new(function)),
            span,
        });
        self.lanes.insert(def_id, RadixLane::Air);

        Ok(HirExpression {
            id,
            kind: HirExpressionKind::Path(def_id),
            ty: closure_ty,
            span,
        })
    }

    /// Keep the closure as the primary location while carrying all distinct captures as arguments.
    fn capture_error(&self, closure_span: Span, captures: &[CaptureUse]) -> SemanticError {
        let names = captures
            .iter()
            .map(|capture| self.capture_name(capture.fact.def_id))
            .collect::<Vec<_>>();
        let spans = captures
            .iter()
            .map(|capture| format!("{:?}", capture.span))
            .collect::<Vec<_>>();
        SemanticError::from_id(
            radix_diagnostics::DiagnosticId::ClosureCapture,
            SemanticErrorKind::AirPurityViolation,
            closure_span,
        )
        .with_arg("lane", "air")
        .with_arg("capture", names.join(", "))
        .with_arg("capture_name", names.join(", "))
        .with_arg("captures", names.join(", "))
        .with_arg("capture_span", spans.join(", "))
        .with_arg("capture_spans", spans.join(", "))
    }

    /// Missing definition names are recoverable for diagnostics; do not perform textual lookup.
    fn capture_name(&self, def_id: DefId) -> String {
        self.names.get(&def_id).map_or_else(
            || format!("DefId({})", def_id.0),
            |symbol| self.interner.resolve(*symbol).to_owned(),
        )
    }
}

impl HirVisitorMut for LiftVisitor<'_> {
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        // Lane context belongs to the carrying item, not to the immediately preceding item.
        let previous = self.in_air_function;
        self.in_air_function = self.lanes.lane_for(item.def_id) == Some(RadixLane::Air);
        match &mut item.kind {
            // Use a function-only walk: the carrying item's annotations are not callback bodies
            // and must not be rewritten merely because the function itself belongs to AIR.
            HirItemKind::Function(function) => self.visit_function_mut(function),
            _ => radix_hir::visit::walk_item_mut(self, item),
        }
        self.in_air_function = previous;
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if self.in_air_function
            && let HirExpressionKind::MethodCall(_, method, _, args, _) = &mut expr.kind
        {
            let method_name = self.interner.resolve(*method);
            if is_higher_order_method(method_name)
                && let Some(combine) = args.first_mut()
                && matches!(combine.expr.kind, HirExpressionKind::Closure(..))
            {
                // Leave a typed, span-preserving error in place on failure. The purity walker
                // can then report the capture-specific error without a second closure rejection.
                let placeholder = HirExpression {
                    id: combine.expr.id,
                    kind: HirExpressionKind::Error,
                    ty: combine.expr.ty,
                    span: combine.expr.span,
                };
                let closure = std::mem::replace(&mut combine.expr, placeholder);
                if let Ok(path) = self.lift_callback(closure) {
                    combine.expr = path;
                }
            }
        }
        radix_hir::visit::walk_expr_mut(self, expr);
    }
}

/// Structural free-path collector with local/nested-parameter exemptions and access-mode facts.
///
/// `bound` is a traversal set, not a full resolver scope stack: ordinary local statements add
/// bindings for subsequent traversal, while a nested closure saves and restores the entire set.
/// Other binding forms, including loop, pattern, and catch bindings, are not added here merely
/// because the walker visits their definitions. Paths to such binders can therefore be reported
/// as captures even when the binders occur inside the callback.
struct CaptureCollector<'a> {
    module_defs: &'a FxHashSet<DefId>,
    /// Callback parameters and local declarations admitted by this collector, keyed by identity.
    bound: FxHashSet<DefId>,
    /// Distinct external paths in first-use order, not hash-map or definition-ID order.
    captures: Vec<CaptureUse>,
    /// Access demands are accumulated separately so a later write can strengthen an earlier read.
    mutations: CaptureMutations,
}

/// One distinct external definition and its first observed path-use span.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CaptureUse {
    /// Referenced definition and access demand across all observed uses.
    fact: CaptureFact,
    /// First path use, not the captured binding's declaration span.
    span: Span,
}

/// Collect distinct nonexempt paths in first-use order, then derive their strongest access mode.
///
/// Nested closures are traversed because an outer lift must also account for external paths used
/// only by a nested callback. This is not a general lexical capture or escape analysis.
fn collect_captures(
    body: &HirExpression,
    params: &[HirParam],
    module_defs: &FxHashSet<DefId>,
) -> Vec<CaptureUse> {
    let mut collector = CaptureCollector {
        module_defs,
        bound: params.iter().map(|param| param.def_id).collect(),
        captures: Vec::new(),
        mutations: CaptureMutations::default(),
    };
    collector.visit_expr(body);
    let CaptureCollector {
        mutations,
        captures,
        ..
    } = collector;
    let mut captures = captures;
    // Derive each capture's mode from the writes and moves the body performs:
    // the recorded fact stays truthful even though every capture is declined.
    for capture in &mut captures {
        capture.fact.mode = mutations.mode(capture.fact.def_id);
    }
    captures
}

impl HirVisitor for CaptureCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.mutations.note_expr(expr);
        match &expr.kind {
            HirExpressionKind::Path(def_id)
                if !self.bound.contains(def_id)
                    && !self.module_defs.contains(def_id)
                    && self
                        .captures
                        .iter()
                        .all(|capture| capture.fact.def_id != *def_id) =>
            {
                self.captures.push(CaptureUse {
                    fact: CaptureFact {
                        def_id: *def_id,
                        mode: CaptureMode::Read,
                    },
                    span: expr.span,
                });
                walk_expr(self, expr);
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                // Enclosing callback bindings remain visible, but a nested callback's own
                // parameters must not escape into the following sibling expression's bound set.
                let mut nested_bound = self.bound.clone();
                nested_bound.extend(params.iter().map(|param| param.def_id));
                let previous = std::mem::replace(&mut self.bound, nested_bound);
                self.visit_expr(body);
                self.bound = previous;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        self.mutations.note_stmt(stmt);
        // Resolved HIR supplies unique binding identities; exemption is recorded before the
        // initializer walk, without attempting to re-establish lexical visibility here.
        if let radix_hir::HirStatementKind::Local(local) = &stmt.kind {
            self.bound.insert(local.def_id);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }
}

/// Read an available function signature through aliases without changing the type arena.
///
/// `None` means no expression type or a non-function type, not a failed inference diagnostic.
/// IDs must belong to `types`, and alias chains are assumed acyclic.
fn closure_signature(
    ty: Option<radix_types::TypeId>,
    types: &TypeTable,
) -> Option<&radix_types::FuncSig> {
    let ty = ty?;
    match types.get(ty) {
        Type::Func(signature) => Some(signature),
        Type::Alias(_, inner) => closure_signature(Some(*inner), types),
        _ => None,
    }
}
