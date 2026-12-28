//! Admission and lane-launch emission for kernel functions.
//!
//! Go schedules lane bodies, whole-grid reductions, and supported blocked scans
//! on a goroutine chunk executor, so unsupported work is refused by name rather
//! than emitted serially. Failable kernels may carry recoverable throws; in a
//! lane body, a throw stops its chunk and the launch publishes the lane's write
//! prefix before returning the error. Unsupported scan forms, failable scans,
//! and independent nested lane regions are refused.
//! Whole-grid reductions and supported rank-one floating-point sum scans are
//! admitted and lowered through fixed 1,024-element block launches.
//! For lane launches, stores stay within a `mut` tensor parameter or a local
//! declared inside the lane body, so no chunk writes shared local storage.
//! A read of a `mut` tensor parameter inside a lane would observe another
//! lane's chunk-local overlay, so only the lane loop's own source is read.
//! A whole-grid reduction captures its source and gives each fixed block its
//! own partial slot, then combines those slots on the caller goroutine.
//!
//! The lane-loop shape is a single top-level `thread lane` loop: its lanes
//! become `rt.KernelLaunch` chunks, stores to a `mut` parameter go through that
//! parameter's `rt.KernelOut` overlay, and the overlay is published back into
//! the parameter after the launch.

use crate::GoCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::lane_region::{
    LaneRegionKind, grid_reduction_from_expr, select_lane_region,
};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirLocal, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{Type, TypeTable};

use handroll::FxHashSet;
use std::rc::Rc;

/// One written `mut` tensor parameter of an active lane launch.
#[derive(Clone, Debug)]
pub(crate) struct KernelOutput {
    /// The parameter the overlay is published back into.
    def: DefId,
    /// The overlay variable (`rt.KernelOut`).
    overlay: String,
    /// The parameter's shape, read once before the launch.
    shape: String,
}

/// The lane launch active while its chunk body is emitted.
#[derive(Clone, Debug)]
pub(crate) struct KernelLaunchState {
    outputs: Vec<KernelOutput>,
    chunk: &'static str,
    lane: &'static str,
    pub(crate) return_label: String,
    /// The kernel function or method the launch belongs to.
    name: String,
    sizes: FxHashSet<DefId>,
    coordinates: FxHashSet<DefId>,
}

impl KernelLaunchState {
    pub(crate) fn size_coordinate_comparison(
        &self,
        lhs: &HirExpression,
        rhs: &HirExpression,
    ) -> bool {
        (contains_def(lhs, &self.coordinates) && contains_def(rhs, &self.sizes))
            || (contains_def(rhs, &self.coordinates) && contains_def(lhs, &self.sizes))
    }

    fn output(&self, def: DefId) -> Option<&KernelOutput> {
        self.outputs.iter().find(|output| output.def == def)
    }
}

fn contains_def(expr: &HirExpression, defs: &FxHashSet<DefId>) -> bool {
    struct Finder<'a> {
        defs: &'a FxHashSet<DefId>,
        found: bool,
    }
    impl HirVisitor for Finder<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(def) if self.defs.contains(&def)) {
                self.found = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    let mut finder = Finder { defs, found: false };
    finder.visit_expr(expr);
    finder.found
}

impl GoCodegen<'_> {
    /// The lane launch active while its chunk body is emitted.
    pub(crate) fn kernel_launch(&self) -> Option<Rc<KernelLaunchState>> {
        self.kernel_launch_frame.borrow().clone()
    }

    /// Install a lane launch, returning the one it replaces.
    pub(crate) fn replace_kernel_launch(
        &self,
        state: Option<Rc<KernelLaunchState>>,
    ) -> Option<Rc<KernelLaunchState>> {
        self.kernel_launch_frame.replace(state)
    }

    /// The kernel function or method whose body is being emitted, so a lane
    /// loop that reaches the serial `Itera` path can refuse by name.
    pub(crate) fn current_kernel_name(&self) -> Option<String> {
        self.current_kernel_name.borrow().clone()
    }

    /// Set the kernel whose body is being emitted, returning the previous one.
    pub(crate) fn replace_kernel_name(&self, name: Option<String>) -> Option<String> {
        self.current_kernel_name.replace(name)
    }

    /// Whether the active kernel-lane float barrier is being emitted.
    pub(crate) fn kernel_float_guard(&self) -> bool {
        self.kernel_float_guard.get()
    }

    /// Set the active kernel-lane float barrier, returning the previous value.
    pub(crate) fn replace_kernel_float_guard(&self, active: bool) -> bool {
        self.kernel_float_guard.replace(active)
    }
}

/// Why a kernel body was refused before Go emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelRefusal {
    /// The body uses a parallel construct or mutation shape the Go launcher
    /// does not schedule.
    ParallelLowering,
    /// The body contains a scan form that Go scan lowering does not support.
    UnsupportedScan,
}

/// The tensor parameters a lane body may store into, plus the body's locals.
struct KernelFacts<'a> {
    /// `mut` tensor parameters: the writable launch roots.
    roots: FxHashSet<DefId>,
    /// Bindings the body itself declares.
    locals: FxHashSet<DefId>,
    /// Bindings declared inside the admitted lane body.
    lane_locals: FxHashSet<DefId>,
    /// Whether traversal is currently inside the admitted lane expression.
    in_lane_body: bool,
    /// Whether the kernel has an ordinary Go error return.
    failable: bool,
    /// The admitted lane loop, when the body carries one.
    lane: Option<HirId>,
    /// The second clause of an admitted comma-head lane domain.
    comma_lane: Option<HirId>,
    /// The selected whole-grid reduction, when the body carries one.
    reduction: Option<HirId>,
    /// Source path exempted from the launch-snapshot read guard.
    reduction_source: Option<HirId>,
    /// Locals private to one reduction term evaluation.
    reduction_locals: FxHashSet<DefId>,
    /// Whether the visitor is inside a reduction term.
    in_reduction: bool,
    /// The final return of a serial reduction term within a lane.
    reduction_return: Option<HirId>,
    /// Source path of an admitted scan, exempted from the launch-snapshot read guard.
    scan_source: Option<HirId>,
    /// Locals private to one scan term evaluation.
    scan_locals: FxHashSet<DefId>,
    /// Whether the visitor is inside an admitted scan expression.
    in_scan: bool,
    /// The lane loop's source path, the one admitted read of a root.
    source: Option<HirId>,
    /// Written roots in first-store order.
    written: Vec<DefId>,
    /// Set by a construct the lane launch cannot schedule or lower.
    refusal: Option<KernelRefusal>,
    /// The type table that decides which range reads have a lane carrier.
    types: &'a TypeTable,
}

impl KernelFacts<'_> {
    fn local_writable(&self, def: DefId) -> bool {
        if self.in_scan {
            self.scan_locals.contains(&def)
        } else if self.in_reduction {
            self.reduction_locals.contains(&def)
        } else if self.in_lane_body {
            self.lane_locals.contains(&def)
        } else {
            self.locals.contains(&def)
        }
    }

    fn writable(&self, def: DefId) -> bool {
        self.roots.contains(&def) || self.local_writable(def)
    }

    fn check_store(&mut self, target: &HirExpression) {
        if self.in_scan {
            if !matches!(&target.kind, HirExpressionKind::Path(def) if self.scan_locals.contains(def))
            {
                self.refusal = Some(KernelRefusal::ParallelLowering);
            }
            return;
        }
        if self.in_reduction {
            if !matches!(&target.kind, HirExpressionKind::Path(def) if self.reduction_locals.contains(def))
            {
                self.refusal = Some(KernelRefusal::ParallelLowering);
            }
            return;
        }
        match &target.kind {
            HirExpressionKind::Path(def) if self.local_writable(*def) => {}
            HirExpressionKind::Index(object, _) => match &object.kind {
                HirExpressionKind::Path(def) if self.writable(*def) => {
                    if self.roots.contains(def) && !self.written.contains(def) {
                        self.written.push(*def);
                    }
                }
                // A capture, a non-`mut` parameter or a scalar slot would be
                // shared across lanes.
                _ => self.refusal = Some(KernelRefusal::ParallelLowering),
            },
            _ => self.refusal = Some(KernelRefusal::ParallelLowering),
        }
    }
}

impl HirVisitor for KernelFacts<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        self.locals.insert(local.def_id);
        if self.in_lane_body {
            self.lane_locals.insert(local.def_id);
        }
        if self.in_reduction {
            self.reduction_locals.insert(local.def_id);
        }
        if self.in_scan {
            self.scan_locals.insert(local.def_id);
        }
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, statement: &HirStatement) {
        // A lane body is a chunk callback returning `*rt.LaneFault`, so it has
        // no value to return; a returned value belongs to a reduction.
        if self.lane.is_some()
            && matches!(&statement.kind, HirStatementKind::Return(_))
            && self.reduction_return != Some(statement.id)
        {
            self.refusal = Some(KernelRefusal::ParallelLowering);
            return;
        }
        if let HirStatementKind::IncDec(inc) = &statement.kind {
            self.check_store(&inc.target);
            if let HirExpressionKind::Index(_, index) = &inc.target.kind {
                self.visit_expr(index);
            }
            return;
        }
        walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expression: &HirExpression) {
        if self.refusal.is_some() {
            return;
        }
        match &expression.kind {
            HirExpressionKind::Throw(value) => {
                if !self.failable || self.in_reduction || self.in_scan {
                    self.refusal = Some(KernelRefusal::ParallelLowering);
                    return;
                }
                self.visit_expr(value);
                return;
            }
            HirExpressionKind::Scan { source, .. } => {
                if self.failable
                    || self.in_lane_body
                    || self.in_reduction
                    || self.in_scan
                    || self.lane.is_some()
                    || self.reduction.is_some()
                {
                    self.refusal = Some(KernelRefusal::ParallelLowering);
                    return;
                }
                if !crate::expr::is_supported_scan(expression, self.types) {
                    self.refusal = Some(KernelRefusal::UnsupportedScan);
                    return;
                }
                let previous_source = self.scan_source.replace(source.id);
                let was_in_scan = std::mem::replace(&mut self.in_scan, true);
                walk_expr(self, expression);
                self.in_scan = was_in_scan;
                self.scan_source = previous_source;
                return;
            }
            HirExpressionKind::Reduction {
                source,
                filum: Some(radix_hir::HirFilumDirective::Lane),
                ..
            } => {
                if Some(expression.id) != self.reduction {
                    self.refusal = Some(KernelRefusal::ParallelLowering);
                    return;
                }
                let previous_source = self.reduction_source.replace(source.id);
                let was_in_reduction = std::mem::replace(&mut self.in_reduction, true);
                walk_expr(self, expression);
                self.in_reduction = was_in_reduction;
                self.reduction_source = previous_source;
                return;
            }
            // A serial reduction inside a lane is private to that lane. Its
            // term's return yields the reduction value, not the lane callback.
            HirExpressionKind::Reduction {
                filum: None, body, ..
            } if self.in_lane_body => {
                // A failable term needs its own error-return frame before it
                // can propagate failures through the lane callback.
                if self.failable {
                    self.refusal = Some(KernelRefusal::ParallelLowering);
                    return;
                }
                let was_in_reduction = std::mem::replace(&mut self.in_reduction, true);
                let term_return = body.as_ref().and_then(|body| {
                    body.statements.last().and_then(|stmt| {
                        matches!(stmt.kind, HirStatementKind::Return(Some(_))).then_some(stmt.id)
                    })
                });
                let previous_return = std::mem::replace(&mut self.reduction_return, term_return);
                walk_expr(self, expression);
                self.reduction_return = previous_return;
                self.in_reduction = was_in_reduction;
                return;
            }
            // WHY: a lane loop has one lowering, the goroutine chunk launch.
            // Any other lane loop in the body would reach the serial Itera
            // emission, which the host would read as a parallel kernel.
            HirExpressionKind::For { filum: Some(_), .. } => {
                if Some(expression.id) != self.lane && Some(expression.id) != self.comma_lane {
                    self.refusal = Some(KernelRefusal::ParallelLowering);
                    return;
                }
                let was_in_lane_body = self.in_lane_body;
                self.in_lane_body = true;
                walk_expr(self, expression);
                self.in_lane_body = was_in_lane_body;
                return;
            }
            // The `thread lane` directive binds no name, so no body path can
            // read a lane binder; a writable-root read still refuses below.
            HirExpressionKind::Path(def)
                if self.roots.contains(def)
                    && Some(expression.id) != self.source
                    && Some(expression.id) != self.reduction_source
                    && Some(expression.id) != self.scan_source =>
            {
                self.refusal = Some(KernelRefusal::ParallelLowering);
                return;
            }
            // Lists have no lane range carrier. Tensor and vector ranges have
            // dedicated checked slice lowerings.
            HirExpressionKind::Index(object, index)
                if self.lane.is_some()
                    && matches!(index.kind, HirExpressionKind::Range { .. })
                    && !object.ty.is_some_and(|ty| {
                        matches!(
                            crate::expr::normalize_receiver_type(self.types.get(ty), self.types),
                            Type::Tensor(..) | Type::Vector(..)
                        )
                    }) =>
            {
                self.refusal = Some(KernelRefusal::ParallelLowering);
                return;
            }
            // A whole-tensor copy outside a lane region runs once, through the
            // carrier's shape-checked copy operation. Never allow it inside a
            // lane, where it would mutate shared storage from every chunk.
            HirExpressionKind::CopyInto { target, value }
                if self.lane.is_none()
                    && !self.in_reduction
                    && !self.in_scan
                    && matches!(&target.kind, HirExpressionKind::Path(def) if self.roots.contains(def)) =>
            {
                self.visit_expr(value);
                return;
            }
            HirExpressionKind::Assign(target, value) => {
                self.check_store(target);
                if let HirExpressionKind::Index(_, index) = &target.kind {
                    self.visit_expr(index);
                }
                self.visit_expr(value);
                return;
            }
            HirExpressionKind::ConversionAssign { target, source, .. } => {
                self.check_store(target);
                if let HirExpressionKind::Index(_, index) = &target.kind {
                    self.visit_expr(index);
                }
                self.visit_expr(source);
                return;
            }
            _ => {}
        }
        walk_expr(self, expression);
    }
}

/// An admitted lane loop and the launch facts its emission needs.
pub(crate) struct LaneLoop<'a> {
    /// The top-level `thread lane` expression.
    pub expression: &'a HirExpression,
    /// The element source the lanes walk.
    pub iter: &'a HirExpression,
    /// The per-lane body.
    pub body: &'a HirBlock,
    /// One coordinate binder per source axis.
    pub coordinates: &'a [(DefId, Symbol)],
    /// The element binding.
    pub binding: DefId,
    /// A second, literal range axis in the same comma-head domain.
    comma_range: Option<(DefId, radix_types::TypeId, u32)>,
    /// Written `mut` tensor parameters, in first-store order.
    pub outputs: Vec<DefId>,
}

/// Whether `ty` is a tensor once its reference wrapper is stripped: a `mut`
/// tensor parameter is a mutable reference to the carrier.
fn is_tensor_type(types: &TypeTable, ty: radix_types::TypeId) -> bool {
    matches!(
        crate::expr::normalize_receiver_type(types.get(ty), types),
        Type::Tensor(..)
    )
}

fn tensor_param(func: &HirFunction, types: &TypeTable, def: DefId) -> bool {
    func.params
        .iter()
        .any(|param| param.def_id == def && is_tensor_type(types, param.ty))
}

/// Analyze `func` against the launch protocol.
///
/// `Ok(None)` admits a kernel without an iteration lane loop (including a
/// selected whole-grid reduction or supported scan); `Ok(Some(lane))` admits
/// the lane loop the launch lowers. `Err(refusal)` refuses the kernel.
fn analyze<'a>(
    func: &'a HirFunction,
    types: &TypeTable,
) -> Result<Option<LaneLoop<'a>>, KernelRefusal> {
    let Some(body) = &func.body else {
        return Ok(None);
    };
    let selection = select_lane_region(body).map_err(|_| KernelRefusal::ParallelLowering)?;
    if func.err_ty.is_some()
        && selection.is_some_and(|selection| selection.kind == LaneRegionKind::Reduction)
    {
        return Err(KernelRefusal::ParallelLowering);
    }
    let selected_reduction = selection
        .filter(|selection| selection.kind == LaneRegionKind::Reduction)
        .and_then(|selection| grid_reduction_from_expr(selection.expression))
        .map(|reduction| reduction.id);
    let mut facts = KernelFacts {
        roots: FxHashSet::default(),
        locals: FxHashSet::default(),
        lane_locals: FxHashSet::default(),
        in_lane_body: false,
        failable: func.err_ty.is_some(),
        lane: None,
        comma_lane: None,
        reduction: selected_reduction,
        reduction_source: None,
        reduction_locals: FxHashSet::default(),
        in_reduction: false,
        reduction_return: None,
        scan_source: None,
        scan_locals: FxHashSet::default(),
        in_scan: false,
        source: None,
        written: Vec::new(),
        refusal: None,
        types,
    };
    for param in &func.params {
        if param.mode == HirParamMode::Mut && is_tensor_type(types, param.ty) {
            facts.roots.insert(param.def_id);
        }
    }
    let lane = match selection {
        None => None,
        Some(selection) if selection.kind == LaneRegionKind::Reduction => None,
        Some(selection) => {
            if selection.kind != LaneRegionKind::Iteration {
                return Err(KernelRefusal::ParallelLowering);
            }
            let HirExpressionKind::For {
                coordinates,
                binding,
                iter,
                body,
                ..
            } = &selection.expression.kind
            else {
                return Err(KernelRefusal::ParallelLowering);
            };
            // One tensor source names the lanes; any other expression has no
            // element count to launch over.
            if !matches!(&iter.kind, HirExpressionKind::Path(def) if tensor_param(func, types, *def))
            {
                return Err(KernelRefusal::ParallelLowering);
            }
            // A comma head is lowered as nested For nodes with the same domain.
            // Flatten a literal, zero-origin range into the launch so each pair
            // retains its own lane number and fault/write ordering.
            let mut comma_range = None;
            let mut lane_body = body;
            if let [
                HirStatement {
                    kind: HirStatementKind::Expr(inner),
                    ..
                },
            ] = body.statements.as_slice()
                && let HirExpressionKind::For {
                    filum: Some(inner_filum),
                    mode: radix_hir::HirForMode::Range,
                    binding: inner_binding,
                    binding_ty: Some(inner_ty),
                    iter: inner_iter,
                    body: inner_body,
                    coordinates: inner_coordinates,
                    guard: None,
                    filter: None,
                    mutable: false,
                    ..
                } = &inner.kind
                && let HirExpressionKind::For {
                    filum: Some(outer_filum),
                    mode: radix_hir::HirForMode::From,
                    guard_prelude_len: 0,
                    guard: None,
                    filter: None,
                    mutable: false,
                    ..
                } = &selection.expression.kind
                && outer_filum.mode == radix_hir::HirFilumMode::Lane
                && iter.ty.is_some_and(|ty| {
                    match crate::expr::normalize_receiver_type(types.get(ty), types) {
                        Type::Tensor(_, shape) => match types.get_index(*shape) {
                            radix_types::IndexExpr::Tuple(dims) => {
                                !dims.is_empty() && dims.len() == coordinates.len()
                            }
                            radix_types::IndexExpr::Literal(_) => coordinates.len() == 1,
                            _ => false,
                        },
                        _ => false,
                    }
                })
                && inner_filum == outer_filum
                && inner_coordinates.is_empty()
                && let HirExpressionKind::Range {
                    start,
                    end,
                    step: None,
                    kind: radix_hir::HirRangeKind::Exclusive,
                    ..
                } = &inner_iter.kind
                && matches!(
                    start.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0))
                )
                && let HirExpressionKind::Literal(radix_hir::HirLiteral::Int(count)) = end.kind
                && count <= i32::MAX as u64
                && inner_body.expr.is_none()
            {
                // Size-valued comparisons need a separate coordinate cast for
                // the synthetic range binder; fail closed until that is lowered.
                struct SizeUse<'a> {
                    sizes: &'a FxHashSet<DefId>,
                    found: bool,
                }
                impl HirVisitor for SizeUse<'_> {
                    fn visit_expr(&mut self, expr: &HirExpression) {
                        if matches!(expr.kind, HirExpressionKind::Path(def) if self.sizes.contains(&def))
                        {
                            self.found = true;
                        }
                        walk_expr(self, expr);
                    }
                }
                let sizes = kernel_sizes(func);
                let mut size_use = SizeUse {
                    sizes: &sizes,
                    found: false,
                };
                size_use.visit_block(inner_body);
                if size_use.found {
                    return Err(KernelRefusal::ParallelLowering);
                }
                facts.comma_lane = Some(inner.id);
                comma_range = Some((*inner_binding, *inner_ty, count as u32));
                lane_body = inner_body;
            }
            // A block tail is a dropped value in a chunk callback.
            if body.expr.is_some() {
                return Err(KernelRefusal::ParallelLowering);
            }
            facts.lane = Some(selection.expression.id);
            facts.source = Some(iter.id);
            // The lane-loop body is checked with the same facts, so the loop
            // itself may not carry a second region.
            Some((
                selection.expression,
                iter,
                lane_body,
                coordinates,
                *binding,
                comma_range,
            ))
        }
    };
    facts.visit_block(body);
    if let Some(refusal) = facts.refusal {
        return Err(refusal);
    }
    Ok(lane.map(
        |(expression, iter, lane_body, coordinates, binding, comma_range)| {
            let outputs = func
                .params
                .iter()
                .map(|param| param.def_id)
                .filter(|def| facts.written.contains(def))
                .collect();
            LaneLoop {
                expression,
                iter,
                body: lane_body,
                coordinates,
                binding,
                comma_range,
                outputs,
            }
        },
    ))
}

/// The refusal for a lane body whose shape the launch emission cannot spell.
fn scheduling_error(name: &str) -> CodegenError {
    refuse("go", name)
}

/// The refusal for a lane loop that reached the serial `Itera` emission.
///
/// WHY: a lane loop has exactly one lowering, the goroutine chunk launch. The
/// serial loop would be read by the host as a parallel kernel while running on
/// one thread, so it is refused rather than emitted.
pub(crate) fn serial_lane_loop_refusal(codegen: &GoCodegen<'_>) -> CodegenError {
    let name = codegen
        .current_kernel_name()
        .or_else(|| codegen.kernel_launch().map(|state| state.name.clone()))
        .unwrap_or_else(|| "kernel".to_owned());
    refuse("go", &name)
}

fn refuse(target: &str, name: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("the kernel function `{name}` cannot be emitted for {target} yet"),
        vec![
            DiagnosticArg::new("issue", "emitted_kernel_parallel_lowering_unavailable"),
            DiagnosticArg::new("target", target),
            DiagnosticArg::new("function", name),
            DiagnosticArg::new("role", "kernel"),
        ],
    )
}

fn refusal_error(target: &str, name: &str, refusal: KernelRefusal) -> CodegenError {
    match refusal {
        KernelRefusal::ParallelLowering => refuse(target, name),
        KernelRefusal::UnsupportedScan => crate::expr::scan_refusal(),
    }
}

/// Admit a kernel function whose body the Go lane-launch lowering can carry.
///
/// `types` resolves parameter declarations used by the launch-safety analysis.
///
/// # Errors
///
/// Returns a `CodegenError` with issue `go_scan_expression_unsupported` when
/// `func` carries an unsupported scan form, or
/// `emitted_kernel_parallel_lowering_unavailable` when `func` throws without
/// an error channel or inside a reduction or scan, combines a failable error
/// channel with a reduction or scan, carries more than one lane region, reads
/// a writable tensor outside the selected lane source, reduction source, or
/// scan source, or stores outside a launch output or body-local slot.
pub fn admit_kernel(
    target: &str,
    name: &str,
    func: &HirFunction,
    types: &TypeTable,
) -> Result<(), CodegenError> {
    analyze(func, types)
        .map(|_| ())
        .map_err(|refusal| refusal_error(target, name, refusal))
}

/// Whether the module needs the generated worker-count declaration.
///
/// Package and device-program emission use this so a module that names
/// `faberGeneratedWorkerCount` always carries its declaration.
#[must_use]
pub fn module_has_lane_launch(hir: &radix_hir::HirModule) -> bool {
    struct Finder {
        in_kernel: bool,
        found: bool,
    }

    impl HirVisitor for Finder {
        fn visit_function(&mut self, func: &HirFunction) {
            let previous = self.in_kernel;
            self.in_kernel = func.is_kernel;
            radix_hir::visit::walk_function(self, func);
            self.in_kernel = previous;
        }

        fn visit_expr(&mut self, expression: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(
                &expression.kind,
                HirExpressionKind::For { filum: Some(_), .. }
            ) || (self.in_kernel
                && matches!(
                    &expression.kind,
                    HirExpressionKind::Reduction {
                        filum: Some(radix_hir::HirFilumDirective::Lane),
                        ..
                    } | HirExpressionKind::Scan { .. }
                ))
            {
                self.found = true;
                return;
            }
            walk_expr(self, expression);
        }
    }

    let mut finder = Finder {
        in_kernel: false,
        found: false,
    };
    finder.visit_program(hir);
    finder.found
}

/// Whether `func` carries the lane loop the Go launch lowers.
#[must_use]
pub(crate) fn has_lane_loop(func: &HirFunction, types: &TypeTable) -> bool {
    analyze(func, types).is_ok_and(|lane| lane.is_some())
}

pub(crate) struct KernelBody<'a> {
    pub(crate) function: &'a HirFunction,
    pub(crate) body: &'a HirBlock,
    pub(crate) prelude: &'a [(Option<DefId>, &'a str)],
    pub(crate) size_lines: &'a [String],
    pub(crate) return_type: Option<radix_types::TypeId>,
}

/// Emit a kernel body, lowering its lane loop onto `rt.KernelLaunch`.
///
/// A kernel with no lane loop keeps the ordinary body emission (it runs once).
///
/// # Errors
///
/// Returns `CodegenError` when the lane launch cannot be spelled.
pub(crate) fn write_kernel_body(
    codegen: &GoCodegen<'_>,
    name: &str,
    kernel_body: KernelBody<'_>,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    let KernelBody {
        function: func,
        body,
        prelude,
        size_lines,
        return_type: ret_ty,
    } = kernel_body;
    let lane = analyze(func, codegen.types)
        .map_err(|refusal| refusal_error("go", name, refusal))?
        .ok_or_else(|| refuse("go", name))?;
    let needs_nil_return = ret_ty.is_some_and(|ret_ty| {
        matches!(
            codegen.types.get(ret_ty),
            Type::Primitive(radix_types::Primitive::None)
        )
    });
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        crate::decl::write_body_prelude(codegen, prelude, size_lines, writer);
        for statement in &body.statements {
            if result.is_err() {
                return;
            }
            let is_region = matches!(&statement.kind, HirStatementKind::Expr(expr) if expr.id == lane.expression.id);
            result = if is_region {
                write_lane_launch(codegen, name, &kernel_sizes(func), false, &lane, writer)
            } else {
                crate::stmt::generate_stmt(codegen, statement, writer, ret_ty)
            };
        }
        if result.is_ok() {
            match &body.expr {
                Some(expr) if expr.id == lane.expression.id => {
                    result = write_lane_launch(codegen, name, &kernel_sizes(func), false, &lane, writer);
                }
                Some(_) => {}
                None => {}
            }
        }
        if result.is_ok()
            && codegen.in_failable_context()
            && (crate::stmt::block_can_fall_through(body)
                || body.expr.as_ref().is_some_and(|expr| expr.id == lane.expression.id))
        {
            result = crate::decl::write_failable_default_return(codegen, ret_ty, writer);
        } else if result.is_ok() && needs_nil_return {
            writer.writeln("return nil");
        }
    });
    result?;
    writer.write("}");
    Ok(())
}

fn literal_shape(types: &TypeTable, shape: radix_types::IndexId) -> Option<Vec<u64>> {
    match types.get_index(shape) {
        radix_types::IndexExpr::Literal(value) => Some(vec![*value]),
        radix_types::IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| match types.get_index(*dim) {
                radix_types::IndexExpr::Literal(value) => Some(*value),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Lower a host lane over a tensor path, retaining the same snapshot and
/// publication protocol as a kernel lane. More elaborate heads fail closed.
pub(crate) fn write_host_lane(
    codegen: &GoCodegen<'_>,
    expression: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    let refuse_host = || serial_lane_loop_refusal(codegen);
    let HirExpressionKind::For {
        mode: radix_hir::HirForMode::From,
        coordinates,
        binding,
        iter,
        body,
        filum: Some(filum),
        guard_prelude_len: 0,
        guard: None,
        filter: None,
        mutable: false,
        ..
    } = &expression.kind
    else {
        return Err(refuse_host());
    };
    if filum.mode != radix_hir::HirFilumMode::Lane
        || codegen.in_failable_context()
        || codegen.kernel_launch().is_some()
        || codegen.current_kernel_name().is_some()
        || body.expr.is_some()
        || !matches!(iter.kind, HirExpressionKind::Path(_))
    {
        return Err(refuse_host());
    }
    let Some(ty) = iter.ty else {
        return Err(refuse_host());
    };
    let Type::Tensor(_, shape) =
        crate::expr::normalize_receiver_type(codegen.types.get(ty), codegen.types)
    else {
        return Err(refuse_host());
    };
    let Some(dimensions) = literal_shape(codegen.types, *shape) else {
        return Err(refuse_host());
    };
    if coordinates.is_empty() || coordinates.len() != dimensions.len() {
        return Err(refuse_host());
    }

    // Find tensor roots written by this region. Locals declared in the body
    // are private to a lane, not output buffers.
    struct Roots<'a> {
        types: &'a TypeTable,
        codegen: &'a GoCodegen<'a>,
        locals: FxHashSet<DefId>,
        roots: Vec<DefId>,
        shape: Vec<u64>,
        coordinates: &'a [(DefId, Symbol)],
        unsupported: bool,
    }
    impl HirVisitor for Roots<'_> {
        fn visit_stmt(&mut self, statement: &HirStatement) {
            // Indexed increment/decrement is not emitted through the lane overlay.
            // Refuse it even when an assignment also discovered the output root.
            if let HirStatementKind::IncDec(inc) = &statement.kind
                && matches!(&inc.target.kind, HirExpressionKind::Index(..))
            {
                self.unsupported = true;
                return;
            }
            walk_stmt(self, statement);
        }
        fn visit_local(&mut self, local: &HirLocal) {
            self.locals.insert(local.def_id);
            walk_local(self, local);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Call(..)
                | HirExpressionKind::MethodCall(..)
                | HirExpressionKind::CopyInto { .. }
                | HirExpressionKind::SinkInto { .. } => {
                    self.unsupported = true;
                    return;
                }
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. } => {
                    if let HirExpressionKind::Index(object, index) = &target.kind
                        && let HirExpressionKind::Path(def) = &object.kind
                        && object.ty.is_some_and(|ty| is_tensor_type(self.types, ty))
                    {
                        let comparable_output =
                            object
                                .ty
                                .is_some_and(|ty| {
                                    match crate::expr::normalize_receiver_type(
                                        self.types.get(ty),
                                        self.types,
                                    ) {
                                        Type::Tensor(element, _) => {
                                            crate::types::type_to_go(self.codegen, *element)
                                                .is_ok_and(|ty| {
                                                    matches!(
                                                        ty.as_str(),
                                                        "int"
                                                            | "int8"
                                                            | "int16"
                                                            | "int32"
                                                            | "int64"
                                                            | "uint8"
                                                            | "uint16"
                                                            | "uint32"
                                                            | "uint64"
                                                            | "float32"
                                                            | "float64"
                                                            | "bool"
                                                    )
                                                })
                                        }
                                        _ => false,
                                    }
                                });
                        let same_shape = object.ty.is_some_and(|ty| matches!(
                            crate::expr::normalize_receiver_type(self.types.get(ty), self.types),
                            Type::Tensor(_, shape) if literal_shape(self.types, *shape).as_ref() == Some(&self.shape)
                        ));
                        let indices: Vec<&HirExpression> = match &index.kind {
                            HirExpressionKind::Array(elements) => elements
                                .iter()
                                .filter_map(|element| match element {
                                    radix_hir::HirArrayElement::Expr(expr) => Some(expr),
                                    _ => None,
                                })
                                .collect(),
                            _ => vec![index],
                        };
                        if !comparable_output || !same_shape || indices.len() != self.coordinates.len() || !indices.iter().zip(self.coordinates).all(|(index, (def, _))| matches!(&index.kind, HirExpressionKind::Path(id) if id == def)) {
                            self.unsupported = true;
                        } else if !self.roots.contains(def) {
                            self.roots.push(*def);
                        }
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut roots = Roots {
        types: codegen.types,
        codegen,
        locals: FxHashSet::default(),
        roots: Vec::new(),
        shape: dimensions,
        coordinates,
        unsupported: false,
    };
    roots.visit_block(body);
    if roots.unsupported {
        return Err(refuse_host());
    }
    roots.roots.retain(|def| !roots.locals.contains(def));
    let mut facts = KernelFacts {
        roots: roots.roots.iter().copied().collect(),
        locals: FxHashSet::default(),
        lane_locals: FxHashSet::default(),
        in_lane_body: false,
        failable: false,
        lane: Some(expression.id),
        comma_lane: None,
        reduction: None,
        reduction_source: None,
        reduction_locals: FxHashSet::default(),
        in_reduction: false,
        reduction_return: None,
        scan_source: None,
        scan_locals: FxHashSet::default(),
        in_scan: false,
        source: Some(iter.id),
        written: Vec::new(),
        refusal: None,
        types: codegen.types,
    };
    facts.visit_expr(expression);
    if facts.refusal.is_some() {
        return Err(refuse_host());
    }
    let lane = LaneLoop {
        expression,
        iter,
        body,
        coordinates,
        binding: *binding,
        comma_range: None,
        outputs: facts.written,
    };
    struct Sizes(FxHashSet<DefId>);
    impl HirVisitor for Sizes {
        fn visit_function(&mut self, func: &HirFunction) {
            self.0.extend(kernel_sizes(func));
            radix_hir::visit::walk_function(self, func);
        }
    }
    let mut sizes = Sizes(FxHashSet::default());
    sizes.visit_program(codegen.hir);
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_lane_launch(codegen, "host lane", &sizes.0, true, &lane, writer)
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn kernel_sizes(func: &HirFunction) -> FxHashSet<DefId> {
    func.type_params
        .iter()
        .filter(|p| p.kind == radix_syntax::GenericParamKind::Size)
        .map(|p| p.def_id)
        .collect()
}

/// Emit the `rt.KernelLaunch` call for an admitted lane loop.
fn write_lane_launch(
    codegen: &GoCodegen<'_>,
    name: &str,
    sizes: &FxHashSet<DefId>,
    host: bool,
    lane: &LaneLoop<'_>,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(source_def) = &lane.iter.kind else {
        return Err(refuse("go", name));
    };
    let source = codegen.resolve_def(*source_def);
    let lanes = codegen.temp_name('n', codegen.next_site_key());
    let shape = codegen.temp_name('h', codegen.next_site_key());
    let remainder = codegen.temp_name('q', codegen.next_site_key());
    let launch_err = codegen.temp_name('r', codegen.next_site_key());
    let return_label = codegen.temp_name('l', codegen.next_site_key());
    struct ReturnFinder(bool);
    impl HirVisitor for ReturnFinder {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if matches!(stmt.kind, HirStatementKind::ReturnThread(_)) {
                self.0 = true;
            }
            walk_stmt(self, stmt);
        }
    }
    let mut returns = ReturnFinder(false);
    for stmt in &lane.body.statements {
        returns.visit_stmt(stmt);
    }

    writer.write(&lanes);
    writer.write(" := ");
    writer.write(source);
    writer.writeln(".Longitudo()");
    if let Some((_, _, count)) = lane.comma_range {
        if count != 0 {
            writer.writeln(&format!("if {lanes} > int(^uint(0) >> 1) / {count} {{ panic(\"kernel lane count overflow\") }}"));
        }
        writer.writeln(&format!("{lanes} *= {count}"));
    }
    writer.write(&shape);
    writer.write(" := ");
    writer.write(source);
    writer.writeln(".Magnitudines()");

    let mut outputs = Vec::new();
    for (buffer, def) in lane.outputs.iter().enumerate() {
        let overlay = codegen.temp_name('o', codegen.next_site_key());
        let out_shape = codegen.temp_name('s', codegen.next_site_key());
        let param = codegen.resolve_def(*def);
        writer.write(&overlay);
        writer.write(" := rt.NewKernelOut(");
        writer.write(&buffer.to_string());
        writer.write(", ");
        writer.write(param);
        writer.writeln(".Planata())");
        writer.write(&out_shape);
        writer.write(" := ");
        writer.write(param);
        writer.writeln(".Magnitudines()");
        outputs.push(KernelOutput {
            def: *def,
            overlay,
            shape: out_shape,
        });
    }

    writer.writeln(&format!(
        "{launch_err} := rt.KernelLaunch({lanes}, faberGeneratedWorkerCount, func(chunk, lo, hi int) *rt.LaneFault {{"
    ));
    let comma_type = match lane.comma_range {
        Some((_, ty, _)) => crate::types::type_to_go(codegen, ty)?,
        None => String::new(),
    };
    let previous = codegen.replace_kernel_launch(Some(Rc::new(KernelLaunchState {
        outputs: outputs.clone(),
        chunk: "chunk",
        lane: "lane",
        return_label: return_label.clone(),
        name: name.to_owned(),
        sizes: sizes.clone(),
        coordinates: lane.coordinates.iter().map(|(def, _)| *def).collect(),
    })));
    let previous_return_frame = codegen.install_lane_fault_return("lane");
    let mut emitted = Ok(());
    writer.indented(|writer| {
        if returns.0 {
            writer.writeln(&format!("{return_label}:"));
        }
        writer.writeln("for lane := lo; lane < hi; lane++ {");
        writer.indented(|writer| {
            if let Some((binding, _, count)) = lane.comma_range {
                let binding = codegen.resolve_def(binding);
                // No lane runs for an empty range, but Go still rejects a
                // literal division by zero in the unreachable callback.
                let count = count.max(1);
                writer.writeln(&format!("{binding} := {}(lane % {count})", comma_type));
                writer.writeln(&format!("_ = {binding}"));
                writer.writeln(&format!("{remainder} := lane / {count}"));
            } else {
                writer.writeln(&format!("{remainder} := lane"));
            }
            for axis in (0..lane.coordinates.len()).rev() {
                let def_id = lane.coordinates[axis].0;
                let coordinate = codegen.resolve_def(def_id);
                writer.write(coordinate);
                writer.write(if host { " := int(" } else { " := int32(" });
                writer.write(&remainder);
                writer.write(" % ");
                writer.write(&shape);
                writer.writeln(&format!("[{axis}])"));
                if !codegen.is_used(def_id) {
                    writer.write("_ = ");
                    writer.writeln(coordinate);
                }
                writer.write(&remainder);
                writer.write(" = ");
                writer.write(&remainder);
                writer.write(" / ");
                writer.write(&shape);
                writer.writeln(&format!("[{axis}]"));
            }
            if codegen.is_used(lane.binding) {
                let binding = codegen.resolve_def(lane.binding);
                writer.write(binding);
                writer.write(" := ");
                writer.write(source);
                writer.write(".ReadAt([]int{");
                for (axis, (coordinate, _)) in lane.coordinates.iter().enumerate() {
                    if axis > 0 {
                        writer.write(", ");
                    }
                    writer.write("int(");
                    writer.write(codegen.resolve_def(*coordinate));
                    writer.write(")");
                }
                writer.writeln("})");
            }
            for statement in &lane.body.statements {
                if emitted.is_err() {
                    return;
                }
                emitted = crate::stmt::generate_stmt(codegen, statement, writer, None);
            }
        });
        writer.writeln("}");
        writer.writeln("return nil");
    });
    codegen.replace_current_return_ty(previous_return_frame);
    codegen.replace_kernel_launch(previous);
    emitted?;
    writer.writeln("})");

    for output in &outputs {
        let param = codegen.resolve_def(output.def);
        let published = codegen.temp_name('p', codegen.next_site_key());
        let publish_err = codegen.temp_name('e', codegen.next_site_key());
        writer.write(&published);
        writer.write(", ");
        writer.write(&publish_err);
        writer.write(" := ");
        writer.write(&output.overlay);
        writer.write(".Publish(");
        writer.write(&launch_err);
        writer.writeln(")");
        writer.write("if ");
        writer.write(&publish_err);
        writer.writeln(" != nil {");
        writer.indented(|writer| {
            writer.write("panic(");
            writer.write(&publish_err);
            writer.writeln(")");
        });
        writer.writeln("}");
        writer.write(param);
        writer.write(".Impone(");
        writer.write(param);
        writer.write(".Strue(");
        writer.write(&published);
        writer.write(", ");
        writer.write(&output.shape);
        writer.writeln("))");
    }
    // EDGE: the fault is delivered when the launch returns, not at the next host read inside the enclosing do-all; host statements between the launch and that read are skipped on Go (follow-up issue).
    writer.write("if ");
    writer.write(&launch_err);
    writer.writeln(" != nil {");
    let mut error_return = Ok(());
    writer.indented(|writer| {
        if codegen.in_failable_context() {
            let fault = codegen.temp_name('f', codegen.next_site_key());
            writer.write("if ");
            writer.write(&fault);
            writer.write(", ok := ");
            writer.write(&launch_err);
            writer.writeln(".(*rt.LaunchFault); ok {");
            writer.indented(|writer| {
                error_return = crate::stmt::write_error_return(codegen, None, writer, |writer| {
                    writer.write(&fault);
                    writer.write(".Cause");
                    Ok(())
                });
                if error_return.is_ok() {
                    writer.newline();
                }
            });
            writer.writeln("}");
        }
        writer.write("panic(");
        writer.write(&launch_err);
        writer.writeln(")");
    });
    error_return?;
    writer.writeln("}");
    Ok(())
}

/// Open a lane store through the active launch overlay, if the receiver is one
/// of its written roots. The caller closes the `rt.KernelOut.Write` call with
/// the value it emits.
///
/// # Errors
///
/// Returns `CodegenError` when the flat lane index cannot be spelled.
pub(crate) fn open_lane_store(
    codegen: &GoCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(state) = codegen.kernel_launch() else {
        return Ok(false);
    };
    let HirExpressionKind::Path(def) = &object.kind else {
        return Ok(false);
    };
    let Some(output) = state.output(*def) else {
        return Ok(false);
    };
    writer.write("_ = ");
    writer.write(&output.overlay);
    writer.write(".Write(");
    writer.write(state.chunk);
    writer.write(", ");
    writer.write(state.lane);
    writer.write(", ");
    let shape = output.shape.clone();
    write_flat_index(codegen, &shape, index, &state.name, writer)?;
    writer.write(", ");
    Ok(true)
}

/// Emit the row-major flat index of a tensor coordinate list over `shape`.
fn write_flat_index(
    codegen: &GoCodegen<'_>,
    shape: &str,
    index: &HirExpression,
    name: &str,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    let coordinates: Vec<&HirExpression> = match &index.kind {
        HirExpressionKind::Array(elements) => {
            let mut coordinates = Vec::with_capacity(elements.len());
            for element in elements {
                let radix_hir::HirArrayElement::Expr(element) = element else {
                    return Err(scheduling_error(name));
                };
                coordinates.push(element);
            }
            coordinates
        }
        _ => vec![index],
    };
    if coordinates.is_empty() {
        return Err(scheduling_error(name));
    }
    write_flat_terms(codegen, shape, &coordinates, 0, writer)
}

fn write_flat_terms(
    codegen: &GoCodegen<'_>,
    shape: &str,
    coordinates: &[&HirExpression],
    axis: usize,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    if axis + 1 == coordinates.len() {
        writer.write("int(");
        generate_expr(codegen, coordinates[axis], writer)?;
        writer.write(")");
        return Ok(());
    }
    writer.write("(int(");
    generate_expr(codegen, coordinates[axis], writer)?;
    writer.write(") * ");
    writer.write(shape);
    writer.write(&format!("[{}] + ", axis + 1));
    write_flat_terms(codegen, shape, coordinates, axis + 1, writer)?;
    writer.write(")");
    Ok(())
}
