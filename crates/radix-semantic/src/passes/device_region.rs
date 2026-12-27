//! Discover, validate, and summarize typed-HIR `fac machina` (`do device`) regions.
//!
//! Regions reuse `kernel_legality_body`'s host-free body checks, then add boundary-exit, direct
//! lane/allocation, and device-read restrictions here. Input is a lowered module with region
//! markers and coherent resolver, type, interner, and kernel facts. `region_body` exposes a
//! borrowed body; no private function, launch sequence, or HIR rewrite is synthesized by this
//! module. A marked trailing-condition loop excludes its synthesized loop test from the device
//! body.
//!
//! `kernel_legality` invokes the checking path through `check_regions`. Violations accumulate in
//! its deduplicating diagnostic sink. The checking callback reports only a nesting error for a
//! nested region instead of launching another set of checks; the outer region's scans still
//! traverse its subtree.
//! Device taint only grows; selected loop forms rescan bodies to a fixed point. The loop-condition
//! exception is specifically `Target::MirStepper`, not every CPU-capable target. These are
//! check-time restrictions, not an execution or target-lowerability certificate.
//!
//! Separately, `kernel_requirements` uses `for_each_region` and `region_facts` to classify typed
//! outer bindings and count syntactic launch sites for device reports. Capture IDs and type IDs
//! remain local to the analyzed module. Counts assume legality has admitted the call shapes: they
//! do not resolve every callee, estimate iteration counts, or count calls below the first loop
//! nesting level. Both discovery and reporting use structural walks, including closure bodies;
//! their order does not prove execution or lexical visibility. Target requirements and MIR
//! lowering own the next boundaries. All input arenas and HIR are read-only; only local scan state
//! and the supplied diagnostic sink change. No files are read, processes launched, or device work
//! executed.

use super::kernel_legality::{Env, Sink, struct_def_from_type};
use super::kernel_legality_body::check_region_body;
use crate::file_interface::InterfaceDeviceVisibility;
use crate::{Primitive, SymbolKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirItemKind,
    HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;

/// Diagnostic issue for a `fac machina` block nested inside another region.
/// Reported through the kernel-legality sink as a lowering error, not a target capability verdict.
pub const ISSUE_MACHINA_NESTED: &str = "fac_machina_nested";
/// Diagnostic issue for a `redde`, `rumpe`, or `perge` crossing the region boundary.
/// Internal loops and breakable scopes are accounted for by the exit scan.
pub const ISSUE_EXIT_CROSSES_BOUNDARY: &str = "nucleum_block_exit_crosses_boundary";
/// Diagnostic issue for direct lane-generating forms rather than calls to kernels.
/// Covers a `filum` iteration, reduction, scan, or tensor-valued arithmetic/conversion expression.
pub const ISSUE_LANE_LOOP_NOT_BUILT: &str = "nucleum_region_lane_loop_not_built";
/// Diagnostic issue for tensor construction in the region's visited HIR subtree. Recognized forms
/// are array, empty-value, type-ascription, and struct expressions typed as tensors.
pub const ISSUE_ALLOC_NOT_BUILT: &str = "nucleum_region_alloc_not_built";
/// Diagnostic issue for device-dependent scalar loop conditions, except on `Target::MirStepper`.
/// Other device-read restrictions still apply there; this is not a general CPU-target exemption.
pub const ISSUE_LOOP_CONTROL_NOT_BUILT: &str = "nucleum_loop_control_not_built";
/// Diagnostic issue for device-tainted conditions, bounds, scalar stores, and call arguments;
/// loop conditions have a separate target-specific issue.
pub const ISSUE_DEVICE_READ_NOT_BUILT: &str = "nucleum_region_device_read_not_built";

/// Borrowed executable contents of one region, excluding any synthesized trailing loop test.
///
/// This view carries no arenas: consumers must use the enclosing module's semantic state. A
/// `fac machina … dum c` view contains the body only, because the loop test remains host control.
/// Public construction alone proves neither region marking nor legality; `region_body` extracts
/// this view from the expected HIR shape without running the semantic checks.
pub struct RegionBody<'a> {
    /// Statements in HIR order; empty is a valid region body.
    pub statements: &'a [HirStatement],
    /// Optional block result, visited after the statements. `None` means no tail in this view;
    /// trailing-condition loop views always omit it.
    pub tail: Option<&'a HirExpression>,
    /// Source span of the enclosing marked block, used for region-wide diagnostics and reports.
    pub span: Span,
}

/// Extract the device body of a lowered block carrying a device-region breakable marker.
///
/// Returns `None` for an unmarked or non-device block. The returned view borrows `block` and
/// performs no semantic validation.
pub fn region_body(block: &HirBlock) -> Option<RegionBody<'_>> {
    let kind = block.breakable?;
    if !kind.is_device_region() {
        return None;
    }
    Some(RegionBody {
        statements: &block.statements,
        tail: block.expr.as_deref(),
        span: block.span,
    })
}

/// Definition-to-name map of bindings encountered before a region in its enclosing body walk.
///
/// IDs and symbols belong to that module's resolver and interner. This is a candidate set, not an
/// exact lexical-scope map: entries are not removed on scope exit. `region_facts` admits only typed
/// uses of these IDs and excludes definitions introduced inside the region. A fresh map is used for
/// each host function, method, and entry; the entry's argument binding is not explicitly seeded
/// here.
pub type OuterNames = FxHashMap<DefId, Symbol>;

/// Callback receives a temporary body view, zero-based containing-region depth, and candidate
/// names. Neither borrowed view may be retained beyond the callback without copying the needed
/// facts.
type RegionCallback<'f> = dyn FnMut(&RegionBody<'_>, u32, &OuterNames) + 'f;

/// Preorder discovery: report before descending so names declared in the body are not outer inputs.
struct RegionFinder<'f> {
    /// Number of containing regions, not ordinary loop/block depth.
    depth: u32,
    /// Accumulates visited definition names within the current enclosing callable or entry.
    names: OuterNames,
    /// Called for nested regions too, allowing each consumer to choose its nesting policy.
    on_region: &'f mut RegionCallback<'f>,
}

impl HirVisitor for RegionFinder<'_> {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        let block = match &expr.kind {
            HirExpressionKind::Block(block) => Some(block),
            _ => None,
        };
        if let Some(body) = block.and_then(region_body) {
            (self.on_region)(&body, self.depth, &self.names);
            self.depth += 1;
            walk_expr(self, expr);
            self.depth -= 1;
        } else {
            walk_expr(self, expr);
        }
    }
}

/// Call `on_region` for marked block/loop expressions in host functions, methods, and the entry.
///
/// Kernel bodies and other item kinds are skipped. The shared HIR walk follows nested closures and
/// regions; callbacks run in preorder with depth zero for an outermost region, one for its child,
/// and so on. Names are those encountered before descent into that region, reset for each enclosing
/// callable or entry. There is no early-stop result and no legality check in discovery itself.
/// The trailing host test is omitted only from the body view: discovery still descends through the
/// full marked expression, so its nesting depth is structural, not an execution phase.
///
/// Views and name maps are borrowed only for the callback invocation. Copy IDs or owned report data
/// if they must survive traversal; keep the module's arenas with any copied semantic identities.
/// This walk does not mutate HIR, access files, or execute the represented code. A callback can
/// mutate its own captured state.
///
/// # Panics
///
/// Callback panics propagate to the caller. Nesting depth uses ordinary `u32` arithmetic and can
/// panic on overflow when overflow checks are enabled; the counter is not a depth-limit check.
pub fn for_each_region<'f>(hir: &HirModule, on_region: &'f mut RegionCallback<'f>) {
    let mut finder = RegionFinder {
        depth: 0,
        names: OuterNames::default(),
        on_region,
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !function.is_kernel => {
                finder.names.clear();
                finder.visit_function(function);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if !method.func.is_kernel {
                        finder.names.clear();
                        finder.visit_function(&method.func);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        finder.names.clear();
        finder.visit_block(entry);
    }
}

/// Append region-specific and shared kernel-body diagnostics to the existing legality sink.
/// `env` must describe this typed module; discovery excludes kernels, which have their own walk.
pub(super) fn check_regions(env: &Env<'_>, sink: &mut Sink, hir: &HirModule) {
    for_each_region(hir, &mut |body, depth, _| {
        check_region(env, sink, body, depth);
    });
}

/// Keep independent checks separate so one class of failure does not hide another.
/// The shared sink deduplicates identical findings, including repeated taint-loop visits.
fn check_region(env: &Env<'_>, sink: &mut Sink, body: &RegionBody<'_>, depth: u32) {
    if depth > 0 {
        sink.report(ISSUE_MACHINA_NESTED, body.span, &[]);
        return;
    }
    check_region_body(env, sink, body);
    let mut exits = ExitScan {
        sink,
        loops: 0,
        inner_loops: Vec::new(),
        closures: 0,
    };
    scan(&mut exits, body);
    let mut shape = ShapeScan {
        types: env.types,
        sink,
    };
    scan(&mut shape, body);
    let mut taint = TaintScan {
        env,
        sink,
        tainted: FxHashSet::default(),
    };
    scan(&mut taint, body);
}

/// Visit exactly the region view, not a trailing host loop test removed by `region_body`.
fn scan<V: HirVisitor>(visitor: &mut V, body: &RegionBody<'_>) {
    for statement in body.statements {
        visitor.visit_stmt(statement);
    }
    if let Some(tail) = body.tail {
        visitor.visit_expr(tail);
    }
}

// ---------------------------------------------------------------------------
// Block exits
// ---------------------------------------------------------------------------

/// Approximate exit targets by nesting rather than constructing a control-flow graph.
/// A loop/scope introduced inside the region can receive `break` without crossing its boundary.
struct ExitScan<'a> {
    sink: &'a mut Sink,
    /// Internal loop or breakable-scope depth; the region's enclosing loop is deliberately absent.
    loops: u32,
    /// Expression IDs of loops opened inside the region (for targeted jump legality).
    inner_loops: Vec<radix_hir::HirId>,
    /// Closure-like body depth, where return/break/continue are not attributed to the region.
    closures: u32,
}

impl HirVisitor for ExitScan<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Return(_) if self.closures == 0 => {
                self.sink.report(
                    ISSUE_EXIT_CROSSES_BOUNDARY,
                    stmt.span,
                    &[("construct", "redde")],
                );
            }
            HirStatementKind::Break(None) if self.loops == 0 && self.closures == 0 => {
                self.sink.report(
                    ISSUE_EXIT_CROSSES_BOUNDARY,
                    stmt.span,
                    &[("construct", "rumpe")],
                );
            }
            HirStatementKind::Break(Some(target)) if self.closures == 0 => {
                if let Some(id) = target.target_id
                    && !self
                        .inner_loops
                        .contains(&super::normal_exit::control_target_owner(id))
                {
                    self.sink.report(
                        ISSUE_EXIT_CROSSES_BOUNDARY,
                        stmt.span,
                        &[("construct", "rumpe")],
                    );
                }
            }
            HirStatementKind::Continue(None) if self.loops == 0 && self.closures == 0 => {
                self.sink.report(
                    ISSUE_EXIT_CROSSES_BOUNDARY,
                    stmt.span,
                    &[("construct", "perge")],
                );
            }
            HirStatementKind::Continue(Some(target)) if self.closures == 0 => {
                if let Some(id) = target.target_id
                    && !self
                        .inner_loops
                        .contains(&super::normal_exit::control_target_owner(id))
                {
                    self.sink.report(
                        ISSUE_EXIT_CROSSES_BOUNDARY,
                        stmt.span,
                        &[("construct", "perge")],
                    );
                }
            }
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::ForRange { .. } => {
                self.loops += 1;
                self.inner_loops.push(expr.id);
                walk_expr(self, expr);
                self.inner_loops.pop();
                self.loops -= 1;
            }
            HirExpressionKind::Block(block) if block.breakable.is_some() => {
                // A plain `fac { }` is a breakable scope: `rumpe` leaves it.
                self.loops += 1;
                walk_expr(self, expr);
                self.loops -= 1;
            }
            HirExpressionKind::Closure(..)
            | HirExpressionKind::Reduction { .. }
            | HirExpressionKind::CarriedReduce { .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { .. } => {
                self.closures += 1;
                walk_expr(self, expr);
                self.closures -= 1;
            }
            _ => walk_expr(self, expr),
        }
    }
}

// ---------------------------------------------------------------------------
// Direct lane loops and allocation
// ---------------------------------------------------------------------------

/// Recognize tensor types through aliases and references in a coherent, acyclic type arena.
/// Other wrappers are not peeled; this helper does not infer missing expression types.
pub(super) fn is_tensor(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(..) => true,
        Type::Alias(_, target) | Type::Ref(_, target) => is_tensor(*target, types),
        _ => false,
    }
}

/// Reject lane generation and tensor allocation in the visited region subtree.
/// Calls are walked for their arguments, not followed into the callee's definition body.
struct ShapeScan<'a> {
    types: &'a TypeTable,
    sink: &'a mut Sink,
}

impl ShapeScan<'_> {
    /// Missing types do not establish tensor allocation; typecheck owns such incomplete facts.
    fn tensor_valued(&self, expr: &HirExpression) -> bool {
        expr.ty.is_some_and(|ty| is_tensor(ty, self.types))
    }
}

impl HirVisitor for ShapeScan<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For { filum: Some(_), .. }
            | HirExpressionKind::ForLockstep {
                thread: Some(_), ..
            } => self.sink.report(
                ISSUE_LANE_LOOP_NOT_BUILT,
                expr.span,
                &[("construct", "filum")],
            ),
            HirExpressionKind::Reduction { .. } | HirExpressionKind::CarriedReduce { .. } => {
                self.sink.report(
                    ISSUE_LANE_LOOP_NOT_BUILT,
                    expr.span,
                    &[("construct", "reducta")],
                )
            }
            HirExpressionKind::Scan { .. } => self.sink.report(
                ISSUE_LANE_LOOP_NOT_BUILT,
                expr.span,
                &[("construct", "scan")],
            ),
            HirExpressionKind::Binary(..)
            | HirExpressionKind::Unary(..)
            | HirExpressionKind::Conversion { .. }
                if self.tensor_valued(expr) =>
            {
                self.sink.report(
                    ISSUE_LANE_LOOP_NOT_BUILT,
                    expr.span,
                    &[("construct", "tensor_expression")],
                );
            }
            HirExpressionKind::Array(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::Ascribe { .. }
            | HirExpressionKind::Struct(..)
                if self.tensor_valued(expr) =>
            {
                self.sink
                    .report(ISSUE_ALLOC_NOT_BUILT, expr.span, &[("construct", "tensor")]);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

// ---------------------------------------------------------------------------
// Device-dependent scalar reads and loop control
// ---------------------------------------------------------------------------

/// Tensor method spellings exempt from being immediate device-content read sources.
/// The probe still walks their child expressions; this list is not a blanket taint-clearing rule.
pub(super) fn is_shape_method(name: &str) -> bool {
    name == "length"
        || matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(name),
            Some(
                radix_intrinsics::IntrinsicId::Length
                    | radix_intrinsics::IntrinsicId::Rank
                    | radix_intrinsics::IntrinsicId::Shape
            )
        )
}

/// Whether `callee` names a kernel (local, or imported through a namespace).
/// A host function is already refused by name; its result is not device data.
pub(super) fn is_kernel_callee(env: &Env<'_>, callee: &HirExpression) -> bool {
    match &callee.kind {
        HirExpressionKind::Path(def_id) => {
            env.facts.kernels.contains_key(def_id)
                || env
                    .resolver
                    .selective_function_import(*def_id)
                    .is_some_and(|(path, member)| {
                        env.resolver
                            .namespace_file_device_contract_canonical(path, member)
                            .is_some_and(|contract| {
                                contract.visibility == InterfaceDeviceVisibility::Public
                            })
                    })
        }
        HirExpressionKind::Field(object, member) => is_namespace_kernel(env, object, *member),
        _ => false,
    }
}

/// Source name of a direct or namespace kernel call, or `None` for a host callee.
pub(super) fn kernel_callee_name(env: &Env<'_>, callee: &HirExpression) -> Option<String> {
    match &callee.kind {
        HirExpressionKind::Path(def_id) if is_kernel_callee(env, callee) => env
            .facts
            .names
            .get(def_id)
            .copied()
            .or_else(|| env.resolver.get_symbol(*def_id).map(|symbol| symbol.name))
            .map(|name| env.interner.resolve(name).to_owned()),
        HirExpressionKind::Field(object, member) if is_namespace_kernel(env, object, *member) => {
            Some(env.interner.resolve(*member).to_owned())
        }
        _ => None,
    }
}

/// Source name of a namespace kernel call, or `None` for any other method call.
pub(super) fn namespace_kernel_name(
    env: &Env<'_>,
    object: &HirExpression,
    member: Symbol,
) -> Option<String> {
    is_namespace_kernel(env, object, member).then(|| env.interner.resolve(member).to_owned())
}

/// Classify public imported kernel results as device data. The shared body walk
/// reports private kernels and checks callable-role legality.
fn is_namespace_kernel(env: &Env<'_>, object: &HirExpression, member: Symbol) -> bool {
    let HirExpressionKind::Path(module) = &object.kind else {
        return false;
    };
    env.resolver
        .get_symbol(*module)
        .filter(|symbol| symbol.kind == SymbolKind::Module)
        .is_some_and(|namespace| {
            env.resolver
                .namespace_file_device_contract_canonical(namespace.name, member)
                .is_some_and(|contract| contract.visibility == InterfaceDeviceVisibility::Public)
        })
}

/// Short-circuit expression probe for device data under the current set of tainted binding IDs.
/// Tensor indexing, non-shape tensor methods, and non-void kernel results are direct sources;
/// closure bodies are excluded because constructing a closure does not execute its body.
struct TaintProbe<'a, 'e> {
    env: &'a Env<'e>,
    tainted: &'a FxHashSet<DefId>,
    found: bool,
}

impl HirVisitor for TaintProbe<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) if self.tainted.contains(def_id) => {
                self.found = true;
            }
            HirExpressionKind::Index(base, _)
                if base.ty.is_some_and(|ty| is_tensor(ty, self.env.types)) =>
            {
                self.found = true;
            }
            HirExpressionKind::MethodCall(receiver, method, ..)
                if receiver.ty.is_some_and(|ty| is_tensor(ty, self.env.types))
                    && !is_shape_method(self.env.interner.resolve(*method)) =>
            {
                self.found = true;
            }
            HirExpressionKind::Call(callee, ..)
                if expr.ty.is_some_and(|ty| !is_void(ty, self.env.types))
                    && is_kernel_callee(self.env, callee) =>
            {
                self.found = true;
            }
            HirExpressionKind::MethodCall(receiver, member, ..)
                if expr.ty.is_some_and(|ty| !is_void(ty, self.env.types))
                    && is_namespace_kernel(self.env, receiver, *member) =>
            {
                self.found = true;
            }
            HirExpressionKind::Closure(..) => {}
            _ => walk_expr(self, expr),
        }
    }
}

/// Test the direct vacuum primitive; aliases and references are not normalized here.
fn is_void(ty: TypeId, types: &TypeTable) -> bool {
    matches!(types.get(ty), Type::Primitive(Primitive::Void))
}

/// Forward, may-be-device taint over statement order and all visited branches.
///
/// Taint is never killed by a later host-known assignment. Branches share the same growing set,
/// and selected loop bodies repeat until no binding is added; there is no per-element alias model.
/// The ordinary scan follows nested closure bodies as syntax, unlike `TaintProbe`, which excludes
/// them when asking whether a closure *value* itself reads device data.
struct TaintScan<'a, 'e> {
    env: &'a Env<'e>,
    sink: &'a mut Sink,
    /// Monotone root-binding set; initialized empty at each outermost region.
    tainted: FxHashSet<DefId>,
}

impl TaintScan<'_, '_> {
    /// Probe under the current binding facts without changing them or producing diagnostics.
    fn is_tainted(&self, expr: &HirExpression) -> bool {
        let mut probe = TaintProbe {
            env: self.env,
            tainted: &self.tainted,
            found: false,
        };
        probe.visit_expr(expr);
        probe.found
    }

    /// Treat every non-tensor, including a missing type, as a scalar for synchronization checks.
    fn scalar(&self, expr: &HirExpression) -> bool {
        expr.ty.is_none_or(|ty| !is_tensor(ty, self.env.types))
    }

    /// A direct class binding made entirely of tensor handles can be forwarded to a kernel.
    /// Computed arguments and classes with scalar fields still require the usual checks.
    fn tensor_class_binding(&self, expr: &HirExpression) -> bool {
        if !matches!(expr.kind, HirExpressionKind::Path(_)) {
            return false;
        }
        expr.ty
            .and_then(|ty| struct_def_from_type(ty, self.env.types))
            .and_then(|def| self.env.facts.struct_fields.get(&def))
            .is_some_and(|fields| {
                !fields.is_empty() && fields.iter().all(|ty| is_tensor(*ty, self.env.types))
            })
    }

    /// Keep the rejecting context in a named argument so callers need not inspect rendered text.
    fn read(&mut self, span: Span, construct: &str) {
        self.sink.report(
            ISSUE_DEVICE_READ_NOT_BUILT,
            span,
            &[("construct", construct)],
        );
    }

    /// Tensor handles can remain on device; scalar reads in other contexts need a host sync.
    fn check_scalar(&mut self, expr: &HirExpression, construct: &str) {
        if self.scalar(expr) && self.is_tainted(expr) {
            self.read(expr.span, construct);
        }
    }

    /// Use the loop-control issue rather than the ordinary read issue. Only the stepper route is
    /// exempted here; scalar stores, arguments, and non-loop conditions retain their checks.
    fn check_loop_condition(&mut self, expr: &HirExpression) {
        if self.scalar(expr) && self.is_tainted(expr) && self.env.target != Target::MirStepper {
            self.sink.report(
                ISSUE_LOOP_CONTROL_NOT_BUILT,
                expr.span,
                &[("construct", "condition")],
            );
        }
    }

    /// Collapse field/index writes to the containing binding; other target forms are not modeled.
    fn taint_root(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.tainted.insert(*def_id);
            }
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                self.taint_root(object);
            }
            _ => {}
        }
    }

    /// Iterate a monotone set to stability so a write late in one iteration affects earlier reads
    /// on the next. Termination follows because a finite HIR body can introduce only finitely many
    /// IDs.
    fn loop_body(&mut self, body: &HirBlock) {
        loop {
            let tainted_before = self.tainted.len();
            self.visit_block(body);
            if self.tainted.len() == tainted_before {
                break;
            }
        }
    }
}

impl HirVisitor for TaintScan<'_, '_> {
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        walk_local(self, local);
        if let Some(init) = &local.init
            && self.is_tainted(init)
        {
            if self.scalar(init) {
                self.read(init.span, "scalar_store");
            }
            self.tainted.insert(local.def_id);
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::If { cond, .. } => {
                self.check_scalar(cond, "condition");
                walk_expr(self, expr);
            }
            HirExpressionKind::Match { scrutinees, .. } => {
                for scrutinee in scrutinees {
                    self.check_scalar(scrutinee, "condition");
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::For {
                iter,
                guard,
                filter,
                body,
                binding,
                ..
            } => {
                if let HirExpressionKind::Range {
                    start, end, step, ..
                } = &iter.kind
                {
                    for bound in [Some(start), Some(end), step.as_ref()]
                        .into_iter()
                        .flatten()
                    {
                        self.check_scalar(bound, "bound");
                    }
                }
                self.visit_expr(iter);
                if self.is_tainted(iter) {
                    self.tainted.insert(*binding);
                }
                if let Some(guard) = guard {
                    self.check_loop_condition(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_loop_condition(filter);
                }
                self.loop_body(body);
                if let Some(guard) = guard {
                    self.check_loop_condition(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_loop_condition(filter);
                }
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                if let Some(guard) = guard {
                    self.check_loop_condition(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_loop_condition(filter);
                }
                self.loop_body(body);
                if let Some(guard) = guard {
                    self.check_loop_condition(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.check_loop_condition(filter);
                }
            }
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    if let HirExpressionKind::Range {
                        start, end, step, ..
                    } = &range.kind
                    {
                        for bound in [Some(start), Some(end), step.as_ref()]
                            .into_iter()
                            .flatten()
                        {
                            self.check_scalar(bound, "bound");
                        }
                    }
                    self.visit_expr(range);
                }
                self.loop_body(body);
            }
            HirExpressionKind::Assign(target, value) => {
                walk_expr(self, expr);
                if self.is_tainted(value) {
                    if self.scalar(target) {
                        self.read(expr.span, "scalar_store");
                    }
                    self.taint_root(target);
                }
            }
            HirExpressionKind::ConversionAssign { target, source, .. } => {
                walk_expr(self, expr);
                if self.is_tainted(source) {
                    if self.scalar(target) {
                        self.read(expr.span, "scalar_store");
                    }
                    self.taint_root(target);
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                for arg in args {
                    if !is_kernel_callee(self.env, callee) || !self.tensor_class_binding(&arg.expr)
                    {
                        self.check_scalar(&arg.expr, "kernel_argument");
                    }
                }
                walk_expr(self, expr);
                for arg in args {
                    if arg.marker == Some(HirArgMarker::Mut) && self.scalar(&arg.expr) {
                        self.taint_root(&arg.expr);
                    }
                }
            }
            HirExpressionKind::MethodCall(receiver, member, _, args, _) => {
                for arg in args {
                    if !is_namespace_kernel(self.env, receiver, *member)
                        || !self.tensor_class_binding(&arg.expr)
                    {
                        self.check_scalar(&arg.expr, "kernel_argument");
                    }
                }
                walk_expr(self, expr);
                for arg in args {
                    if arg.marker == Some(HirArgMarker::Mut) && self.scalar(&arg.expr) {
                        self.taint_root(&arg.expr);
                    }
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

// ---------------------------------------------------------------------------
// Bindings and launches (the `faber check --device` report)
// ---------------------------------------------------------------------------

/// Owned display data for a typed outer binding used by a region.
/// This is report text, not an identity or a type representation suitable for analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionBinding {
    /// Name resolved with the analyzed module's interner; not qualified for cross-module lookup.
    pub name: String,
    /// Source-style type text. Known runtime tensor extents use their outer binding names;
    /// unrepresentable or unavailable extent expressions print `_`. Outer aliases/references are
    /// peeled; this display is not a round-trip or locale-preserving source representation.
    pub ty: String,
}

/// Structural capture and launch summary used by `kernel_requirements` for one region.
///
/// This is not a legality proof. Capture lists contain only typed paths in `OuterNames` that are
/// not declared inside the region, each at most once. List order follows first typed use, not hash
/// order. Launch counts describe syntactic sites, not dynamic invocations or successful execution.
/// The default has empty lists and zero counts; that alone does not prove a region was analyzed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegionFacts {
    /// Captures with no recognized write; preserves their relative first-use order.
    pub inputs: Vec<RegionBinding>,
    /// Captures with a rooted store, copy-into, increment/decrement, or `mut`/`own` argument.
    /// Preserves relative first-use order; deeper alias effects and method receiver mutation are
    /// not inferred here.
    pub in_outs: Vec<RegionBinding>,
    /// Call sites at loop depth one and with no enclosing `si`/`discerne` guard in the walk.
    /// This structural category does not prove reachability or an iteration count.
    pub loop_launches: u32,
    /// Call sites at loop depth one beneath a `si`/`discerne`; guards outside the loop count too.
    pub guarded_launches: u32,
    /// Call sites at loop depth zero, including guarded sites. Calls at depth two or greater
    /// contribute to none of the three launch counters.
    pub other_launches: u32,
    /// Every admitted typed capture, in first-use order, for runtime-extent requirement binding.
    /// Definition and type IDs refer to the analyzed module's resolver and type arena. Empty may
    /// mean no typed capture was observed, rather than no outer name appeared.
    pub captured: Vec<(DefId, TypeId)>,
}

/// Classify typed outer uses by recognized writes and count launch-shaped call sites.
///
/// Supply `outer` from discovery and arenas from that same module. Untyped uses are omitted rather
/// than assigned a guessed type. Every direct `Call` counts; a `MethodCall` counts only for a
/// module receiver. Kernel legality, not this collector, establishes that those forms are valid
/// launches. Closure bodies are traversed, and conditional/loop depth covers each form's entire
/// subtree, including its condition or source expressions. Consequently counters describe the walk,
/// not necessarily launches performed by the enclosing region. Counts use unsaturated `u32`
/// arithmetic. No diagnostics are emitted and no input state is mutated.
///
/// # Panics
///
/// Captured type/index handles and symbols must belong to the supplied arenas; report formatting
/// can panic on invalid handles. Recursive alias/reference chains must terminate. Counter overflow
/// can panic when overflow checks are enabled.
pub(super) fn region_facts(
    resolver: &crate::Resolver,
    types: &TypeTable,
    outer: &OuterNames,
    interner: &Interner,
    body: &RegionBody<'_>,
) -> RegionFacts {
    let mut facts_scan = FactsScan {
        resolver,
        outer,
        declared: FxHashSet::default(),
        captured: FxHashMap::default(),
        written: FxHashSet::default(),
        order: Vec::new(),
        loops: 0,
        guards: 0,
        facts: RegionFacts::default(),
    };
    scan(&mut facts_scan, body);
    facts_scan.facts.captured = facts_scan
        .order
        .iter()
        .filter_map(|def_id| facts_scan.captured.get(def_id).map(|ty| (*def_id, *ty)))
        .collect();
    for def_id in facts_scan.order {
        let (Some(name), Some(ty)) = (
            outer.get(&def_id),
            facts_scan.captured.get(&def_id).copied(),
        ) else {
            continue;
        };
        let binding = RegionBinding {
            name: interner.resolve(*name).to_owned(),
            ty: describe_type(ty, types, interner, outer, resolver),
        };
        if facts_scan.written.contains(&def_id) {
            facts_scan.facts.in_outs.push(binding);
        } else {
            facts_scan.facts.inputs.push(binding);
        }
    }
    facts_scan.facts
}

/// Reporting-only walk: definitions distinguish internal names, `order` makes output deterministic,
/// and nesting depths classify sites without following calls into their definitions.
struct FactsScan<'a> {
    resolver: &'a crate::Resolver,
    outer: &'a OuterNames,
    /// Record definitions before their initializers, matching the shared visitor. This is enough
    /// to exclude region-local IDs without reconstructing lexical scopes; `outer` remains a
    /// separate candidate map from the enclosing discovery walk.
    declared: FxHashSet<DefId>,
    /// First typed outer uses, keyed by definition rather than display name.
    captured: FxHashMap<DefId, TypeId>,
    /// Root IDs with syntactically recognized writes; may include IDs not admitted as captures.
    written: FxHashSet<DefId>,
    /// First-use order, kept separately because hash iteration must not reorder reports.
    order: Vec<DefId>,
    /// Structural loop depth, counting loop sources/conditions as part of the loop subtree.
    loops: u32,
    /// Structural `si`/`discerne` depth, not a general control-dependence calculation.
    guards: u32,
    facts: RegionFacts,
}

impl FactsScan<'_> {
    /// Record only the first typed use of an outer, nonlocal definition. Missing types do not
    /// reserve an order slot, so a later typed use can still supply the capture.
    fn capture(&mut self, def_id: DefId, ty: Option<TypeId>) {
        if self.declared.contains(&def_id) || self.captured.contains_key(&def_id) {
            return;
        }
        if !self.outer.contains_key(&def_id) {
            return;
        }
        if let Some(ty) = ty {
            self.captured.insert(def_id, ty);
            self.order.push(def_id);
        }
    }

    /// Mark rooted path/field/index targets; capture admission is decided separately from writes.
    fn write(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.written.insert(*def_id);
            }
            HirExpressionKind::Field(object, _) | HirExpressionKind::Index(object, _) => {
                self.write(object);
            }
            _ => {}
        }
    }

    /// Classify a syntactic launch candidate. Nested-loop sites are not included in
    /// these counters; the report is not a total of all calls or their runtime multiplicities.
    fn call_site(&mut self) {
        if self.loops == 0 {
            self.facts.other_launches += 1;
        } else if self.loops == 1 {
            if self.guards == 0 {
                self.facts.loop_launches += 1;
            } else {
                self.facts.guarded_launches += 1;
            }
        }
    }

    /// Treat explicit mutable or ownership-transfer arguments as writes for capture reporting.
    fn marked_writes(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)) {
                self.write(&arg.expr);
            }
        }
    }
}

impl HirVisitor for FactsScan<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
        self.declared.insert(def_id);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.capture(*def_id, expr.ty),
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. } => {
                self.write(target);
                walk_expr(self, expr);
            }
            HirExpressionKind::Call(_, _, args, _) => {
                self.marked_writes(args);
                self.call_site();
                walk_expr(self, expr);
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.marked_writes(args);
                // `module.kernel(...)` is a launch; a method on a value is not.
                if matches!(
                    &receiver.kind,
                    HirExpressionKind::Path(def_id)
                        if self.resolver.get_symbol(*def_id).is_some_and(|symbol| symbol.kind == SymbolKind::Module)
                ) {
                    self.call_site();
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForRange { .. } => {
                self.loops += 1;
                walk_expr(self, expr);
                self.loops -= 1;
            }
            HirExpressionKind::If { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. } => {
                self.guards += 1;
                walk_expr(self, expr);
                self.guards -= 1;
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.write(&inc_dec.target);
        }
        walk_stmt(self, stmt);
    }
}

/// Render report-only type text, peeling aliases/references and spelling tensor dimensions.
///
/// Literal and parameter extents retain their values/names; scalar-bound runtime extents use
/// `outer`, and other extent expressions use `_`. Unknown definition names fall back to `DefN`.
/// Other type forms delegate to `format_faber_type`; this is not locale-aware source
/// reconstruction.
fn describe_type(
    ty: TypeId,
    types: &TypeTable,
    interner: &Interner,
    outer: &OuterNames,
    resolver: &crate::Resolver,
) -> String {
    use radix_types::{IndexExpr, RuntimeExtentId};
    let name_of = |def_id: DefId| {
        resolver.get_symbol(def_id).map_or_else(
            || format!("Def{}", def_id.0),
            |symbol| interner.resolve(symbol.name).to_owned(),
        )
    };
    let dimension = |index| match types.get_index(index) {
        IndexExpr::Literal(value) => value.to_string(),
        IndexExpr::Param(name) => interner.resolve(*name).to_owned(),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => outer
            .get(binding)
            .map_or_else(|| "_".to_owned(), |name| interner.resolve(*name).to_owned()),
        _ => "_".to_owned(),
    };
    match types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => "signed".to_owned(),
        Type::Primitive(Primitive::Unsigned) => "unsigned".to_owned(),
        Type::Primitive(Primitive::Float) => "float".to_owned(),
        Type::Primitive(Primitive::Bool) => "bool".to_owned(),
        Type::Primitive(Primitive::String) => "string".to_owned(),
        Type::Alias(_, target) | Type::Ref(_, target) => {
            describe_type(*target, types, interner, outer, resolver)
        }
        Type::Tensor(element, shape) => {
            let dimensions = match types.get_index(*shape) {
                IndexExpr::Tuple(dimensions) => dimensions
                    .iter()
                    .map(|index| dimension(*index))
                    .collect::<Vec<_>>()
                    .join(", "),
                _ => dimension(*shape),
            };
            format!(
                "tensor<{}, [{dimensions}]>",
                describe_type(*element, types, interner, outer, resolver)
            )
        }
        _ => crate::format_faber_type(ty, types, interner, &name_of),
    }
}
