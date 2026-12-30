//! Per-body flow-sensitive walker state, kernel/region entry points, and
//! statement/loop/refinement traversal for `kernel_requirements`.
//!
//! Splits the per-body walker state (`BodyFacts`) into explicit, scoped
//! sub-structures:
//! - [`ModuleEnv`] for borrowed read-only module tables
//! - [`BodyScope`] for prelaunch prefix ([`PrelaunchPrefix`]), coordinate
//!   envelope ([`CoordinateEnvelope`]), and scoped return/narrowing/lane state
//! - [`ScalarFlow`] for flow-sensitive binding ranges and coupled mutable-slot
//!   recovery ([`MutableLocalSlot`])
//! - [`ParamTracking`] for launch-contract parameter definitions and aliases
//! - [`CoordinateBindings`] for range-only classifications and coordinate vectors
//! - [`BodyOutput`] for deduplicated body-level facts and target-row projection
//!
//! Expression evaluation lives in `body_eval.rs`; intermediate, store, `d64`,
//! and type-recording checks live in `body_checks.rs`.

use super::call_graph::{AnalysisContext, imported_int_const};
use super::range::{
    AbstractRange, add, checked_floor_quotient, expr_contains_shape, extract_shape, maximum,
    merge_loop_ranges, merge_ranges, minimum, multiply, mutated_bindings_in_loop, proven_fits,
    refine_interval, reverse_comparison, subtract, symbolic_bounds, unary_range,
};
use super::report::{
    DeviceRegionRequirement, KernelExtentCondition, KernelNarrowingGuard, KernelNumericPolicy,
    KernelRangeExpr, KernelRequirement, KernelRequirementFailure, KernelTargetRequirement,
    KernelTrappingStore, KernelValueRange, KernelWidthRequirement, dedupe, target_rows,
    wide_lane_width,
};
use super::types::{
    TypeFacts, coordinate_range, integer_slot, is_integer_value_type, is_prelaunch_scalar_param_ty,
    is_range_narrowable_type, modular_carrier_bounds, shape_dimensions,
    single_prelaunch_error_expr, tensor_element,
};
use crate::{
    NumericWidth, Primitive, Resolver, SymbolKind, TensorEdgePolicyTable, TypeId, TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirIncDecOp,
    HirLocal, HirStatement, HirStatementKind, HirUnOp, KernelTier,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, IndexId, evaluate_index_dimension};

/// Read-only module state borrowed by one per-body walk.
#[derive(Clone, Copy)]
pub(super) struct ModuleEnv<'a> {
    /// The module's type table.
    pub(super) types: &'a TypeTable,
    /// Struct and enum member types, so widths record through named types.
    pub(super) facts: &'a TypeFacts,
    /// The module's interner, for names.
    pub(super) interner: &'a Interner,
    /// Resolved `limes` policies, to recognize deferred (generic) ones.
    pub(super) tensor_edge_policies: &'a TensorEdgePolicyTable,
    /// The module's folded constants, by definition.
    pub(super) const_values: &'a FxHashMap<DefId, i128>,
    /// Symbol and import resolution, for imported constant values.
    pub(super) resolver: &'a Resolver,
}

/// Optional call-site specialization seed for [`analyze_kernel`].
#[derive(Clone, Copy, Default)]
pub(super) struct KernelSeed<'a> {
    /// Per-axis coordinate ranges seeding the first parameter of a `limes` callback.
    pub(super) coordinate_ranges: Option<&'a [AbstractRange]>,
    /// Constant call-site argument values for a private kernel callee.
    pub(super) constant_params: Option<&'a FxHashMap<DefId, i128>>,
}

/// State machine for scanning host-executed launch-uniform pre-launch checks
/// at the top of a kernel body.
///
/// Once the first non-prelaunch statement is encountered (or from the start
/// for device regions and `limes` callbacks), the prefix transitions
/// irreversibly to [`PrelaunchPrefix::Closed`] and drops the uniform-local set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PrelaunchPrefix {
    /// Still scanning top-of-kernel launch-uniform statements; tracks
    /// launch-uniform scalar and `size` definitions usable in pre-launch checks.
    Active(FxHashSet<DefId>),
    /// Pre-launch prefix has closed; all subsequent statements execute in
    /// device-body mode.
    Closed,
}

impl PrelaunchPrefix {
    pub(super) fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    pub(super) fn contains_uniform(&self, def_id: &DefId) -> bool {
        match self {
            Self::Active(locals) => locals.contains(def_id),
            Self::Closed => false,
        }
    }

    pub(super) fn record_uniform(&mut self, def_id: DefId) {
        if let Self::Active(locals) = self {
            locals.insert(def_id);
        }
    }

    pub(super) fn close(&mut self) {
        *self = Self::Closed;
    }
}

/// Addressing envelope for a body walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CoordinateEnvelope {
    /// Ordinary kernel or device-region body: portable `[i32::MIN, u32::MAX]`
    /// addressing envelope.
    Portable,
    /// `limes` callback seeded with signed lane coordinates: intermediates are
    /// checked against the signed 32-bit envelope `[i32::MIN, i32::MAX]`.
    SignedCoordinate,
}

/// Coupled tracking for a mutable integer local slot.
///
/// Reads may recover the declared cell's type range when flow-sensitive
/// precision is lost only while every observed store into the local is proven
/// in range or guarded by an explicit trapping store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MutableLocalSlot {
    /// Declared cell type of the mutable integer local.
    ty: TypeId,
    /// Monotone latch: starts `true` only when the initializer was present and
    /// bounded; once any store is unbounded, stays `false` permanently.
    all_stores_bounded: bool,
}

impl MutableLocalSlot {
    pub(super) fn new(ty: TypeId, init_bounded: bool) -> Self {
        Self {
            ty,
            all_stores_bounded: init_bounded,
        }
    }

    pub(super) fn note_store(&mut self, bounded: bool) {
        self.all_stores_bounded &= bounded;
    }

    pub(super) fn recoverable_type(&self) -> Option<TypeId> {
        self.all_stores_bounded.then_some(self.ty)
    }
}

/// Scoped configuration and active-block context for one body walk.
pub(super) struct BodyScope {
    /// Kernel `size` parameter definitions keyed by symbol name, so shape axes
    /// compose with dominating `assert`/`require` bounds on that `size` param.
    pub(super) size_params_by_name: FxHashMap<Symbol, DefId>,
    /// Launch-uniform pre-launch prefix state.
    pub(super) prelaunch: PrelaunchPrefix,
    /// Portable vs. signed-coordinate addressing envelope.
    pub(super) coordinate_envelope: CoordinateEnvelope,
    /// Extents whose positivity follows from executing inside a nonempty
    /// tensor lane domain. Scoped to that lane body's walk.
    pub(super) lane_positive_extents: FxHashSet<IndexId>,
    /// Set only around the root implicit conversion for an annotated local store.
    pub(super) narrowing_guard_slot: Option<TypeId>,
    /// The kernel's declared return type, so `redde` values are store-checked
    /// against it. `None` for regions, and temporarily inside a reduction
    /// term body whose `redde` returns the term, not the kernel result.
    pub(super) return_type: Option<TypeId>,
}

/// Flow-sensitive scalar range facts and local slot metadata.
#[derive(Default)]
pub(super) struct ScalarFlow {
    /// The current abstract range per binding, updated as the walk proceeds.
    pub(super) ranges: FxHashMap<DefId, AbstractRange>,
    /// Declared cell types and all-stores-bounded latches for mutable integer
    /// locals.
    pub(super) mutable_local_slots: FxHashMap<DefId, MutableLocalSlot>,
    /// Explicitly annotated scalar locals that can receive later path stores.
    pub(super) annotated_local_slots: FxHashSet<DefId>,
}

/// Kernel formal parameter metadata used to recognize launch-contract divisors.
#[derive(Default)]
pub(super) struct ParamTracking {
    /// The declared type of each kernel parameter: only these can be named
    /// by a launch-time condition.
    pub(super) parameter_types: FxHashMap<DefId, TypeId>,
    /// `let` bindings whose initializer is a bare parameter: a derived value
    /// still names its parameter.
    pub(super) parameter_aliases: FxHashMap<DefId, DefId>,
}

/// Coordinate-vector and range-only binding classifications for one body walk.
#[derive(Default)]
pub(super) struct CoordinateBindings {
    /// Immutable point bindings produced directly by a space walk.
    pub(super) space_point_binders: FxHashSet<DefId>,
    /// Bindings holding a launch extent or lane coordinate rather than a
    /// device value cell: recording their `int` source type would demand a
    /// 64-bit lane the value does not need.
    pub(super) range_only_bindings: FxHashSet<DefId>,
    /// Per-axis coordinate ranges for lane binders and values derived from
    /// them, keyed by binding.
    pub(super) coordinate_ranges: FxHashMap<DefId, Vec<AbstractRange>>,
    /// Per-axis ranges of array-literal expressions, keyed by `HirId`: a
    /// coordinate vector `t[[a, b]]` is generated address arithmetic.
    pub(super) expression_vectors: FxHashMap<HirId, Vec<AbstractRange>>,
}

/// Append-only requirement facts collected during one body walk.
#[derive(Default)]
pub(super) struct BodyOutput {
    /// Refusal reasons found so far. Target-independent: each target row adds
    /// its own width and recursion refusals on top.
    pub(super) failures: Vec<KernelRequirementFailure>,
    /// Exact intermediates inside the 64-bit range but beyond the portable
    /// 32-bit envelope. The flag records whether the expression's own type is
    /// already that 64-bit lane. Each row names the expression by source span
    /// (diagnostics) and `HirId` (the carried-intermediate key).
    pub(super) wide_intermediates: Vec<(Span, HirId, KernelValueRange, bool)>,
    /// Launch-time extent conditions collected by the checks.
    pub(super) conditions: Vec<KernelExtentCondition>,
    /// Unproven trapping stores, one row each.
    pub(super) trapping_stores: Vec<KernelTrappingStore>,
    /// Explicit narrowing guards owned by this body's walk only.
    pub(super) narrowing_guards: Vec<KernelNarrowingGuard>,
    /// Every numeric carrier the body names, one row each.
    pub(super) widths: Vec<KernelWidthRequirement>,
}

impl BodyOutput {
    /// Deduplicate all collected body facts and project them into target rows,
    /// carried-intermediate expression ids, and narrowing guards.
    fn finish(
        self,
        recursive: bool,
    ) -> (
        Vec<KernelTargetRequirement>,
        Vec<HirId>,
        Vec<KernelNarrowingGuard>,
    ) {
        let widths = dedupe(self.widths);
        let conditions = dedupe(self.conditions);
        let trapping_stores = dedupe(self.trapping_stores);
        let narrowing_guards = dedupe(self.narrowing_guards);
        let failures = dedupe(self.failures);
        let wide_intermediates = dedupe(self.wide_intermediates);
        let target_reports = target_rows(
            &failures,
            &wide_intermediates,
            &widths,
            &conditions,
            &trapping_stores,
            recursive,
        );
        let carried_intermediates = wide_intermediates
            .iter()
            .filter(|(_, _, range, native)| !*native && wide_lane_width(range) == NumericWidth::I64)
            .map(|(_, id, _, _)| *id)
            .collect();
        (target_reports, carried_intermediates, narrowing_guards)
    }
}

/// The flow-sensitive walk over one kernel body or one device-region block.
/// It computes an `AbstractRange` per binding (refined by conditions,
/// merged at joins), records the widths the body names, and turns every
/// store and integer intermediate into a proof, a launch condition, or a
/// refusal row. One instance owns the facts of exactly one body; shared
/// module state (`env`) is borrowed read-only. Only `flow.ranges` is cloned
/// and joined at branches/backedges; coordinate vectors, parameter aliases,
/// and range-only classifications are separate walk state, not components of
/// those joins. This is a structural HIR walk, not a control-flow graph or a
/// reachability analysis.
pub(super) struct BodyFacts<'a> {
    pub(super) env: ModuleEnv<'a>,
    pub(super) scope: BodyScope,
    pub(super) flow: ScalarFlow,
    pub(super) params: ParamTracking,
    pub(super) coords: CoordinateBindings,
    pub(super) output: BodyOutput,
}

/// Analyze one kernel body (or one custom-policy callback body) into
/// requirement rows.
///
/// `seed.coordinate_ranges` seeds the first parameter with per-axis coordinate
/// ranges — a `limes` callback's lane binder — and `seed.constant_params` seeds
/// parameters with constant call-site values from the specialization of a
/// private callee; both are `None` for a plain kernel.
pub(super) fn analyze_kernel(
    ctx: &AnalysisContext<'_, '_>,
    def_id: DefId,
    function: &HirFunction,
    seed: KernelSeed<'_>,
) -> KernelRequirement {
    let prelaunch = if seed.coordinate_ranges.is_none() {
        let uniform_locals = function
            .type_params
            .iter()
            .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
            .map(|param| param.def_id)
            .chain(function.params.iter().filter_map(|param| {
                is_prelaunch_scalar_param_ty(ctx.types, param.ty).then_some(param.def_id)
            }))
            .collect();
        PrelaunchPrefix::Active(uniform_locals)
    } else {
        PrelaunchPrefix::Closed
    };
    let coordinate_envelope = if seed.coordinate_ranges.is_some() {
        CoordinateEnvelope::SignedCoordinate
    } else {
        CoordinateEnvelope::Portable
    };
    let mut base = BodyFacts {
        env: ctx.module_env(),
        scope: BodyScope {
            size_params_by_name: function
                .type_params
                .iter()
                .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
                .map(|param| (param.name, param.def_id))
                .collect(),
            prelaunch,
            coordinate_envelope,
            lane_positive_extents: FxHashSet::default(),
            narrowing_guard_slot: None,
            return_type: function.ret_ty,
        },
        flow: ScalarFlow::default(),
        params: ParamTracking::default(),
        coords: CoordinateBindings::default(),
        output: BodyOutput::default(),
    };
    base.seed_kernel_parameters(function, seed);
    base.bind_size_values(function);
    if let Some(ret_ty) = function.ret_ty
        && !is_integer_value_type(Some(ret_ty), ctx.types)
    {
        base.record_type(
            ret_ty,
            function
                .body
                .as_ref()
                .map_or(Span::default(), |body| body.span),
        );
    }
    if let Some(body) = &function.body {
        base.visit_block_stateful(body);
    }
    let recursive = ctx.recursive_kernels.contains(&def_id);
    let (target_reports, carried_intermediates, narrowing_guards) = base.output.finish(recursive);
    KernelRequirement {
        def_id,
        name: ctx.interner.resolve(function.name).to_owned(),
        tier: KernelTier::Default,
        target_reports,
        carried_intermediates,
        narrowing_guards,
    }
}

/// Requirements of one `fac machina` region: the same body facts a kernel
/// body gets, over the block's statements, with no parameters.
pub(super) fn analyze_region(
    ctx: &AnalysisContext<'_, '_>,
    region: &crate::passes::device_region::RegionBody<'_>,
    outer: &crate::passes::device_region::OuterNames,
) -> DeviceRegionRequirement {
    let region_facts = crate::passes::device_region::region_facts(
        ctx.resolver,
        ctx.types,
        outer,
        ctx.interner,
        region,
    );
    let mut base = BodyFacts {
        env: ctx.module_env(),
        scope: BodyScope {
            size_params_by_name: FxHashMap::default(),
            prelaunch: PrelaunchPrefix::Closed,
            coordinate_envelope: CoordinateEnvelope::Portable,
            lane_positive_extents: FxHashSet::default(),
            narrowing_guard_slot: None,
            return_type: None,
        },
        flow: ScalarFlow::default(),
        params: ParamTracking::default(),
        coords: CoordinateBindings::default(),
        output: BodyOutput::default(),
    };
    base.bind_captured_size_values(&region_facts.captured);
    for statement in region.statements {
        base.visit_statement_stateful(statement);
    }
    if let Some(tail) = region.tail {
        base.evaluate(tail);
    }
    let (target_reports, _, narrowing_guards) = base.output.finish(false);
    DeviceRegionRequirement {
        span: region.span,
        target_reports,
        facts: region_facts,
        host_syncs: 0,
        narrowing_guards,
    }
}

impl BodyFacts<'_> {
    fn seed_kernel_parameters(&mut self, function: &HirFunction, seed: KernelSeed<'_>) {
        for param in &function.params {
            self.params.parameter_types.insert(param.def_id, param.ty);
        }
        for (position, param) in function.params.iter().enumerate() {
            if position == 0
                && let Some(coordinates) = seed.coordinate_ranges
            {
                self.coords.range_only_bindings.insert(param.def_id);
                self.coords
                    .coordinate_ranges
                    .insert(param.def_id, coordinates.to_vec());
                self.output.widths.push(KernelWidthRequirement {
                    span: param.span,
                    primitive: Primitive::Int,
                    width: NumericWidth::I32,
                    policy: KernelNumericPolicy::Exact,
                });
                self.flow
                    .ranges
                    .insert(param.def_id, AbstractRange::unknown());
            } else {
                self.record_type(param.ty, param.span);
                let range = match seed
                    .constant_params
                    .and_then(|values| values.get(&param.def_id))
                {
                    Some(value) => AbstractRange::exact(*value),
                    None => AbstractRange::from_type(param.ty, self.env.types),
                };
                self.flow.ranges.insert(param.def_id, range);
            }
        }
    }

    /// Walk statements in HIR order, then the optional tail. Return and
    /// break statements do not stop this structural scan, and the tail is
    /// evaluated without an implicit return-slot check at this level.
    pub(super) fn visit_block_stateful(&mut self, block: &HirBlock) {
        for stmt in &block.statements {
            self.visit_statement_stateful(stmt);
        }
        if let Some(expr) = &block.expr {
            self.evaluate(expr);
        }
    }

    /// Walk one statement, keeping `flow.ranges` flow-sensitive.
    pub(super) fn visit_statement_stateful(&mut self, stmt: &HirStatement) {
        if self.scope.prelaunch.is_active() && self.try_handle_prelaunch_stmt(stmt) {
            return;
        }
        self.scope.prelaunch.close();
        match &stmt.kind {
            HirStatementKind::Local(local) => self.visit_local_stateful(local),
            HirStatementKind::Expr(expr) => {
                self.evaluate(expr);
            }
            HirStatementKind::Return(value) => self.visit_redde(stmt.span, value.as_ref()),
            HirStatementKind::ReturnThread(value) => {
                if let Some(value) = value {
                    self.evaluate(value);
                }
            }
            HirStatementKind::ReduceNext(value) => {
                self.evaluate(value);
            }
            HirStatementKind::IncDec(inc_dec) => self.visit_inc_dec(stmt, inc_dec),
            HirStatementKind::Guard(custodi) => self.visit_custodi(custodi),
            HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::Pass => {}
        }
    }

    fn visit_redde(&mut self, span: Span, value: Option<&HirExpression>) {
        let Some(value) = value else {
            return;
        };
        let range = self.evaluate(value);
        // A returned value is a store into the declared return type, so it
        // obeys the same fit proof as any slot.
        if let Some(return_type) = self.scope.return_type {
            self.check_store(span, return_type, range);
        }
    }

    fn visit_inc_dec(&mut self, stmt: &HirStatement, inc_dec: &radix_hir::HirIncDec) {
        // `x ↑` / `x ↓` is `x ± 1`: the exact intermediate and the store are
        // both checked, and the binding keeps the stored range.
        let target_range = self.evaluate(&inc_dec.target);
        let op = match inc_dec.op {
            HirIncDecOp::Inc => HirBinOp::Add,
            HirIncDecOp::Dec => HirBinOp::Sub,
        };
        let value = super::range::binary_range(op, target_range, AbstractRange::exact(1));
        let Some(ty) = inc_dec.target.ty else {
            return;
        };
        self.check_value_intermediate(stmt.span, value.clone(), Some(ty), stmt.id);
        let (stored, bounded) = self.check_store_status(stmt.span, ty, value);
        if let HirExpressionKind::Path(def_id) = inc_dec.target.kind {
            self.note_local_store(def_id, bounded);
            self.flow.ranges.insert(def_id, stored);
        }
    }

    fn visit_custodi(&mut self, custodi: &radix_hir::HirGuard) {
        for clause in &custodi.clauses {
            // Each clause may or may not run: walk it with its condition
            // refined true, then join the result with the state before the
            // guard.
            let before = self.flow.ranges.clone();
            self.evaluate(&clause.cond);
            self.flow.ranges.clone_from(&before);
            self.refine_condition(&clause.cond, true);
            self.visit_block_stateful(&clause.body);
            let entered = self.flow.ranges.clone();
            self.flow.ranges = merge_ranges(&before, entered);
        }
    }

    /// Walk one `let`/`fixum` binding: record the declared width (unless the
    /// initializer is a range-only value), evaluate the initializer, and
    /// store-check it into the declared slot.
    pub(super) fn visit_local_stateful(&mut self, local: &HirLocal) {
        let declared = local
            .ty
            .or_else(|| local.init.as_ref().and_then(|init| init.ty));
        // A launch-extent-valued initializer into a slot wide enough to hold
        // any proven sub-range keeps its range fact without recording a width:
        // for this value the slot is not a device value cell.
        let range_only_init = local.init.as_ref().is_some_and(|init| {
            self.range_only_expression(init)
                && declared.is_some_and(|ty| is_range_narrowable_type(ty, self.env.types))
        });
        if range_only_init {
            self.coords.range_only_bindings.insert(local.def_id);
        }
        if let Some(ty) = declared.filter(|_| !range_only_init) {
            self.record_type(ty, local.init.as_ref().map_or(Span::default(), |e| e.span));
        }
        if local.ty.is_some() {
            self.flow.annotated_local_slots.insert(local.def_id);
        }
        let value = match &local.init {
            None => AbstractRange::unknown(),
            Some(init) => match local.ty {
                Some(slot) => self.evaluate_annotated_store(init, slot),
                None => self.evaluate(init),
            },
        };
        if let Some(init) = &local.init {
            if let Some(vector_ranges) = self.vector_ranges_for_expr(init) {
                self.coords
                    .coordinate_ranges
                    .insert(local.def_id, vector_ranges);
            }
            // A local rebinding a bare parameter keeps the link, so a divisor
            // derived through it can still name the launch contract's parameter.
            if let HirExpressionKind::Path(source) = init.kind
                && let Some(parameter) = self.parameter_of(source)
            {
                self.params
                    .parameter_aliases
                    .insert(local.def_id, parameter);
            }
        }
        let stored = if let Some(ty) = declared {
            let (stored, bounded) = self.check_store_status(
                local.init.as_ref().map_or(Span::default(), |e| e.span),
                ty,
                value,
            );
            if local.mutable && integer_slot(ty, self.env.types).is_some() {
                self.flow.mutable_local_slots.insert(
                    local.def_id,
                    MutableLocalSlot::new(ty, local.init.is_some() && bounded),
                );
            }
            stored
        } else {
            value
        };
        self.flow.ranges.insert(local.def_id, stored);
    }

    pub(super) fn vector_ranges_for_expr(
        &self,
        expr: &HirExpression,
    ) -> Option<Vec<AbstractRange>> {
        self.coords
            .expression_vectors
            .get(&expr.id)
            .cloned()
            .or_else(|| match expr.kind {
                HirExpressionKind::Path(def_id) => {
                    self.coords.coordinate_ranges.get(&def_id).cloned()
                }
                _ => None,
            })
    }

    /// Evaluate an annotated local initializer or path assignment while
    /// marking only its root implicit conversion as a narrowing candidate.
    pub(super) fn evaluate_annotated_store(
        &mut self,
        expr: &HirExpression,
        slot: TypeId,
    ) -> AbstractRange {
        let is_store_conversion = matches!(
            &expr.kind,
            HirExpressionKind::Conversion {
                target: radix_hir::HirConversionTarget::Type(target),
                implicit: Some(_),
                ..
            } if *target == slot
        );
        if !is_store_conversion {
            return self.evaluate(expr);
        }
        let previous = self.scope.narrowing_guard_slot.replace(slot);
        let value = self.evaluate(expr);
        self.scope.narrowing_guard_slot = previous;
        value
    }

    /// Bind loop coordinates to `[0, extent - 1]` per axis, symbolic where
    /// the extent is symbolic, and mark them range-only. The checked interval
    /// extends through `extent`, not just the largest coordinate, so the loop
    /// bound itself must also fit the signed 32-bit carrier.
    pub(super) fn bind_tensor_coordinates(
        &mut self,
        iter: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        span: Span,
    ) {
        let dims = if let HirExpressionKind::SpaceSpecialize { space } = &iter.kind {
            space
                .to_space_ref()
                .and_then(|space_ref| {
                    self.env
                        .types
                        .resolve_space_ref_domain_readonly(&space_ref)
                        .ok()
                        .flatten()
                })
                .map_or_else(Vec::new, |domain| domain.extents())
        } else {
            iter.ty.map_or_else(Vec::new, |ty| {
                let ty = self.env.types.peel_access_marker(ty).1;
                match self.env.types.get(ty) {
                    crate::Type::Space(def) => self
                        .env
                        .types
                        .space_domain(*def)
                        .map_or_else(Vec::new, |space| space.extents()),
                    _ => shape_dimensions(ty, self.env.types),
                }
            })
        };
        for (axis, (def_id, _)) in coordinates.iter().enumerate() {
            let range = dims
                .get(axis)
                .copied()
                .map_or_else(AbstractRange::unknown, |dim| self.coordinate_range_for(dim));
            self.bind_coordinate_range(*def_id, range, span);
        }
    }

    fn bind_coordinate_range(&mut self, def_id: DefId, range: AbstractRange, span: Span) {
        if let Some(extent) = &range.0 {
            self.check_intermediate_with_bounds(
                span,
                AbstractRange(Some(KernelValueRange {
                    minimum: extent.minimum.clone(),
                    maximum: add(extent.maximum.clone(), KernelRangeExpr::Constant(1)),
                })),
                i128::from(i32::MIN),
                i128::from(i32::MAX),
            );
        }
        self.flow.ranges.insert(def_id, range);
        self.coords.range_only_bindings.insert(def_id);
    }

    /// Walk one tensor loop: bind the coordinates from the source's shape,
    /// type the element binding from the source's element type, then walk the
    /// body with loop-merge semantics.
    pub(super) fn visit_tensor_loop(
        &mut self,
        iter: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        body: &HirBlock,
        group: Option<&HirExpression>,
        lane_domain: bool,
        immutable_space_binding: bool,
    ) {
        let mutated = mutated_bindings_in_loop(None, body);
        let before = self.flow.ranges.clone();
        self.widen_mutated_loop_ranges(&mutated);
        // A single counted range lowers as Itera, not IteraRange. Its binder
        // has the interval's bounds, not a tensor element's range.
        if matches!(iter.kind, HirExpressionKind::Range { .. }) {
            let range = self.range_binding(iter);
            self.check_value_intermediate(iter.span, range.clone(), None, iter.id);
            for &(coordinate, _) in coordinates {
                self.flow.ranges.insert(coordinate, range.clone());
                self.coords.range_only_bindings.insert(coordinate);
            }
            self.flow.ranges.insert(binding, range);
            self.coords.range_only_bindings.insert(binding);
            self.visit_block_stateful(body);
            let after = self.flow.ranges.clone();
            self.flow.ranges = merge_loop_ranges(before, &after, &mutated);
            return;
        }
        self.bind_tensor_coordinates(iter, coordinates, body.span);
        if let Some(group) = group {
            self.evaluate(group);
        }
        if let Some(element) = iter.ty.and_then(|ty| tensor_element(ty, self.env.types)) {
            self.record_type(element, body.span);
            self.flow
                .ranges
                .insert(binding, AbstractRange::from_type(element, self.env.types));
        } else {
            self.flow.ranges.insert(binding, AbstractRange::unknown());
        }
        let previous_positive_extents = self.scope.lane_positive_extents.clone();
        if lane_domain {
            self.scope.lane_positive_extents.extend(
                iter.ty
                    .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.env.types)),
            );
        }
        let space_binder = immutable_space_binding
            && !mutated.contains(&binding)
            && iter.ty.is_some_and(|ty| {
                matches!(
                    self.env.types.get(self.env.types.peel_access_marker(ty).1),
                    crate::Type::Space(_)
                )
            });
        if space_binder {
            self.coords.space_point_binders.insert(binding);
        }
        self.visit_block_stateful(body);
        if space_binder {
            self.coords.space_point_binders.remove(&binding);
        }
        self.scope.lane_positive_extents = previous_positive_extents;
        let after = self.flow.ranges.clone();
        self.flow.ranges = merge_loop_ranges(before, &after, &mutated);
    }

    /// A lane walk binds each element from its own source type and uses a
    /// flattened shared coordinate. Ordinary walks and reductions keep the
    /// conservative unknown element bounds.
    pub(super) fn visit_tensor_loop_many(
        &mut self,
        first: &HirExpression,
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        lane_sources: &[HirExpression],
    ) {
        let mutated = mutated_bindings_in_loop(None, body);
        let before = self.flow.ranges.clone();
        self.widen_mutated_loop_ranges(&mutated);
        let dims = first
            .ty
            .filter(|_| !lane_sources.is_empty())
            .map_or_else(Vec::new, |ty| shape_dimensions(ty, self.env.types));
        if let [(coordinate, _)] = coordinates
            && dims.len() > 1
        {
            let extent = dims
                .iter()
                .try_fold(KernelRangeExpr::Constant(1), |total, dim| {
                    let axis = self.coordinate_range_for(*dim).0?;
                    Some(multiply(
                        total,
                        add(axis.maximum, KernelRangeExpr::Constant(1)),
                    ))
                });
            self.bind_coordinate_range(
                *coordinate,
                AbstractRange(extent.map(|extent| KernelValueRange {
                    minimum: KernelRangeExpr::Constant(0),
                    maximum: subtract(extent, KernelRangeExpr::Constant(1)),
                })),
                body.span,
            );
        } else {
            self.bind_tensor_coordinates(first, coordinates, body.span);
        }
        for (index, (def_id, _)) in bindings.iter().enumerate() {
            let element = lane_sources
                .get(index)
                .and_then(|source| source.ty)
                .and_then(|ty| tensor_element(ty, self.env.types));
            let range = if let Some(element) = element {
                self.record_type(element, body.span);
                AbstractRange::from_type(element, self.env.types)
            } else {
                AbstractRange::unknown()
            };
            self.flow.ranges.insert(*def_id, range);
        }
        let previous_positive_extents = self.scope.lane_positive_extents.clone();
        self.scope.lane_positive_extents.extend(dims);
        self.visit_block_stateful(body);
        self.scope.lane_positive_extents = previous_positive_extents;
        let after = self.flow.ranges.clone();
        self.flow.ranges = merge_loop_ranges(before, &after, &mutated);
    }

    /// Refine conjunctions known true, disjunctions known false, and negated
    /// conditions, then ordering comparisons and in-range membership against
    /// bounded intervals. Other truth/operator combinations leave the state
    /// unchanged; this does not model short-circuit evaluation or prove reachability.
    pub(super) fn refine_condition(&mut self, cond: &HirExpression, truth: bool) {
        match &cond.kind {
            HirExpressionKind::Binary(HirBinOp::And, lhs, rhs) if truth => {
                self.refine_condition(lhs, true);
                self.refine_condition(rhs, true);
            }
            HirExpressionKind::Binary(HirBinOp::Or, lhs, rhs) if !truth => {
                self.refine_condition(lhs, false);
                self.refine_condition(rhs, false);
            }
            HirExpressionKind::Unary(HirUnOp::Not, inner) => self.refine_condition(inner, !truth),
            HirExpressionKind::Binary(
                op @ (HirBinOp::InRange | HirBinOp::NotInRange),
                lhs,
                rhs,
            ) => {
                self.refine_range_membership(*op, lhs, rhs, truth);
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.refine_comparison(*op, lhs, rhs, truth);
            }
            _ => {}
        }
    }

    /// Homomorphic modular chains may flow to a wrapping store. A comparison,
    /// division, remainder, or right shift observes an exact value instead, so
    /// every modular arithmetic node in its operand tree must fit its carrier.
    pub(super) fn check_observed_modular_intermediates(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Unary(op, operand) => {
                self.check_observed_modular_intermediates(operand);
                if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                    && let Some(carrier) = modular_carrier_bounds(expr.ty, self.env.types)
                {
                    let exact = unary_range(*op, self.peek_range(operand));
                    self.check_value_intermediate_in(expr.span, exact, carrier, None, expr.id);
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                self.check_observed_modular_intermediates(lhs);
                self.check_observed_modular_intermediates(rhs);
                if matches!(
                    *op,
                    HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Shl | HirBinOp::Div
                ) && let Some(carrier) = modular_carrier_bounds(expr.ty, self.env.types)
                {
                    let exact =
                        super::range::binary_range(*op, self.peek_range(lhs), self.peek_range(rhs));
                    self.check_value_intermediate_in(expr.span, exact, carrier, None, expr.id);
                }
            }
            _ => {}
        }
    }

    /// Refine the path on the left of a range-membership test when the known
    /// truth means that value lies in the range. A positive step only removes
    /// values, so the endpoints still bound them; a complement is not one interval,
    /// and a non-positive literal step gives no usable bound.
    fn refine_range_membership(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        truth: bool,
    ) {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &rhs.kind
        else {
            return;
        };
        if step
            .as_deref()
            .and_then(crate::passes::const_int_value)
            .is_some_and(|step| step <= 0)
            || !matches!(
                (op, truth),
                (HirBinOp::InRange, true) | (HirBinOp::NotInRange, false)
            )
        {
            return;
        }
        self.refine_comparison(HirBinOp::GtEq, lhs, start, true);
        let upper_op = match kind {
            radix_hir::HirRangeKind::Inclusive => HirBinOp::LtEq,
            radix_hir::HirRangeKind::Exclusive => HirBinOp::Lt,
        };
        self.refine_comparison(upper_op, lhs, end, true);
    }

    /// The bounds a counted range gives its binder. A written step must be
    /// positive: one that is not fails the range's run-time check before the
    /// first iteration (the lowering emits that check unless it proves the
    /// step positive), and a positive step only skips values, so
    /// `a ‥ b step s` visits a subset of what `a ‥ b` visits and the
    /// unit-step bounds hold for any run-time step. A literal step that is not
    /// positive can never run the body, so it gives no bounds.
    pub(super) fn range_binding(&self, expr: &HirExpression) -> AbstractRange {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &expr.kind
        else {
            return self.peek_range(expr);
        };
        if step
            .as_deref()
            .and_then(crate::passes::const_int_value)
            .is_some_and(|step| step <= 0)
        {
            return AbstractRange::unknown();
        }
        let start = self.peek_range(start);
        let end = self.peek_range(end);
        let (Some(start), Some(end)) = (start.0, end.0) else {
            return AbstractRange::unknown();
        };
        let maximum = match kind {
            radix_hir::HirRangeKind::Exclusive => {
                subtract(end.maximum, KernelRangeExpr::Constant(1))
            }
            radix_hir::HirRangeKind::Inclusive => end.maximum,
        };
        AbstractRange(Some(KernelValueRange {
            minimum: start.minimum,
            maximum,
        }))
    }

    /// Whether a statement at the top of a kernel is a pure launch-uniform
    /// scalar/`size` pre-launch check or alias before device execution begins.
    /// Returns `true` when the prefix stays open and handled here (refining flow
    /// facts without recording GPU-lane numeric checks for host-executed guards).
    fn try_handle_prelaunch_stmt(&mut self, stmt: &HirStatement) -> bool {
        match &stmt.kind {
            HirStatementKind::Local(local)
                if !local.mutable
                    && local
                        .ty
                        .is_none_or(|ty| is_prelaunch_scalar_param_ty(self.env.types, ty))
                    && local
                        .init
                        .as_ref()
                        .is_some_and(|init| self.is_prelaunch_uniform_expr(init)) =>
            {
                self.visit_local_stateful(local);
                self.scope.prelaunch.record_uniform(local.def_id);
                true
            }
            HirStatementKind::Expr(expr) => self.try_handle_prelaunch_expr(expr),
            _ => false,
        }
    }

    fn try_handle_prelaunch_expr(&mut self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Assert(cond, message)
                if self.is_prelaunch_uniform_expr(cond)
                    && message
                        .as_deref()
                        .is_none_or(|msg| self.is_prelaunch_uniform_expr(msg)) =>
            {
                self.refine_condition(cond, true);
                true
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch: None,
                else_block: None,
            } => {
                let Some(err_expr) = single_prelaunch_error_expr(then_block) else {
                    return false;
                };
                if !self.is_prelaunch_uniform_expr(cond)
                    || !self.is_prelaunch_uniform_expr(err_expr)
                {
                    return false;
                }
                self.refine_condition(cond, false);
                true
            }
            _ => false,
        }
    }

    /// Whether `expr` depends solely on launch-uniform scalar/`size` bindings,
    /// top-level constants, and literals without reading buffer contents or
    /// mutating state.
    fn is_prelaunch_uniform_expr(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(_) => true,
            HirExpressionKind::Path(def_id) => {
                self.scope.prelaunch.contains_uniform(def_id)
                    || self.env.const_values.contains_key(def_id)
                    || self
                        .scope
                        .size_params_by_name
                        .values()
                        .any(|id| id == def_id)
                    || self
                        .env
                        .resolver
                        .get_symbol(*def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Module)
            }
            HirExpressionKind::Field(object, member) => {
                imported_int_const(self.env.resolver, object, *member).is_some()
            }
            HirExpressionKind::Unary(_, inner) => self.is_prelaunch_uniform_expr(inner),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.is_prelaunch_uniform_expr(lhs) && self.is_prelaunch_uniform_expr(rhs)
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                self.is_prelaunch_uniform_expr(start)
                    && self.is_prelaunch_uniform_expr(end)
                    && step
                        .as_deref()
                        .is_none_or(|s| self.is_prelaunch_uniform_expr(s))
            }
            HirExpressionKind::Conversion {
                source,
                recovery: None,
                params,
                ..
            } if params.is_empty() => self.is_prelaunch_uniform_expr(source),
            HirExpressionKind::Widen { operand, .. } => self.is_prelaunch_uniform_expr(operand),
            HirExpressionKind::FormatCall(_, args) => {
                args.iter().all(|arg| self.is_prelaunch_uniform_expr(arg))
            }
            HirExpressionKind::Format { value, .. } => self.is_prelaunch_uniform_expr(value),
            _ => false,
        }
    }

    /// Coordinate range `[0, extent - 1]` incorporating refined `size` parameter
    /// upper bounds when the dimension names a `size` parameter or runtime extent.
    fn coordinate_range_for(&self, dimension: IndexId) -> AbstractRange {
        let base = coordinate_range(dimension, self.env.types);
        let Ok(None) = evaluate_index_dimension(dimension, self.env.types) else {
            return base;
        };
        let refined_max = match self.env.types.get_index(dimension) {
            IndexExpr::Param(name) => self
                .scope
                .size_params_by_name
                .get(name)
                .and_then(|def_id| self.flow.ranges.get(def_id))
                .and_then(|range| range.0.as_ref())
                .map(|range| range.maximum.clone()),
            IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(def_id)) => self
                .flow
                .ranges
                .get(def_id)
                .and_then(|range| range.0.as_ref())
                .map(|range| range.maximum.clone()),
            _ => None,
        };
        let Some(bound_max) = refined_max else {
            return base;
        };
        let extent_max = if expr_contains_shape(&bound_max, dimension) {
            bound_max
        } else {
            minimum(KernelRangeExpr::Shape(dimension), bound_max)
        };
        AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(extent_max, KernelRangeExpr::Constant(1)),
        }))
    }

    /// An extent-derived value is positive inside a lane domain only when the
    /// value's upper bound names an axis in that active domain. A generic
    /// extent is represented as `[0, Shape]`, `Minimum(Shape, Bound)`, or
    /// `[Shape, Shape]` for runtime size witnesses.
    pub(super) fn positive_lane_extent(&self, range: &AbstractRange) -> Option<IndexId> {
        let range = range.0.as_ref()?;
        let dimension = match (&range.minimum, &range.maximum) {
            (KernelRangeExpr::Constant(0), max) => extract_shape(max)?,
            (KernelRangeExpr::Shape(minimum), KernelRangeExpr::Shape(maximum))
                if minimum == maximum =>
            {
                *minimum
            }
            _ => return None,
        };
        self.scope
            .lane_positive_extents
            .contains(&dimension)
            .then_some(dimension)
    }

    /// Refine a path variable's range from a comparison against a bounded
    /// interval, on either side of the operator (normalized so the variable
    /// is on the left), plus multiplicative equality narrowing (`a * b == c`).
    fn refine_comparison(
        &mut self,
        op: HirBinOp,
        lhs: &HirExpression,
        rhs: &HirExpression,
        truth: bool,
    ) {
        if matches!(
            (op, truth),
            (HirBinOp::Eq | HirBinOp::StrictEq, true)
                | (HirBinOp::NotEq | HirBinOp::StrictNotEq, false)
        ) {
            self.refine_product_equality(lhs, rhs);
            self.refine_product_equality(rhs, lhs);
        }
        let (def_id, current, bound, normalized_op) =
            if let HirExpressionKind::Path(def_id) = lhs.kind {
                let current = self.flow.ranges.get(&def_id).cloned().unwrap_or_else(|| {
                    lhs.ty.map_or_else(AbstractRange::unknown, |ty| {
                        AbstractRange::from_type(ty, self.env.types)
                    })
                });
                (def_id, current, self.peek_range(rhs), op)
            } else if let HirExpressionKind::Path(def_id) = rhs.kind {
                let current = self.flow.ranges.get(&def_id).cloned().unwrap_or_else(|| {
                    rhs.ty.map_or_else(AbstractRange::unknown, |ty| {
                        AbstractRange::from_type(ty, self.env.types)
                    })
                });
                (
                    def_id,
                    current,
                    self.peek_range(lhs),
                    reverse_comparison(op),
                )
            } else {
                return;
            };
        let (Some(current), Some(bound)) = (current.0, bound.0) else {
            return;
        };
        let Some(next) = refine_interval(normalized_op, current, &bound, truth) else {
            return;
        };
        self.flow.ranges.insert(def_id, AbstractRange(Some(next)));
    }

    /// Propagate bounds from an equality `lhs * rhs == product` to a path
    /// factor when the product's range and the sibling factor's positive floor
    /// bound that factor.
    fn refine_product_equality(&mut self, mul_side: &HirExpression, product_side: &HirExpression) {
        let HirExpressionKind::Binary(HirBinOp::Mul, f1, f2) = &mul_side.kind else {
            return;
        };
        let Some(prod_range) = self.peek_range(product_side).0 else {
            return;
        };
        let prod_lo = symbolic_bounds(&prod_range.minimum).minimum;
        let prod_hi = symbolic_bounds(&prod_range.maximum).maximum;
        for (target, other) in [(f1.as_ref(), f2.as_ref()), (f2.as_ref(), f1.as_ref())] {
            self.refine_product_factor(target, other, prod_lo, prod_hi);
        }
    }

    fn refine_product_factor(
        &mut self,
        target: &HirExpression,
        other: &HirExpression,
        prod_lo: Option<i128>,
        prod_hi: Option<i128>,
    ) {
        let HirExpressionKind::Path(def_id) = target.kind else {
            return;
        };
        let Some(other_range) = self.peek_range(other).0 else {
            return;
        };
        let Some(current) = self
            .flow
            .ranges
            .get(&def_id)
            .cloned()
            .or_else(|| {
                target
                    .ty
                    .map(|ty| AbstractRange::from_type(ty, self.env.types))
            })
            .and_then(|r| r.0)
        else {
            return;
        };
        let other_lo = symbolic_bounds(&other_range.minimum).minimum;
        let other_hi = symbolic_bounds(&other_range.maximum).maximum;
        let mut updated = current;
        if let (Some(max_prod), Some(min_other)) = (prod_hi, other_lo)
            && prod_lo.is_some_and(|lo| lo >= 0)
            && min_other >= 1
            && let Some(q_max) = checked_floor_quotient(max_prod, min_other)
        {
            updated.maximum = minimum(updated.maximum, KernelRangeExpr::Constant(q_max));
        }
        if let (Some(min_prod), Some(max_other)) = (prod_lo, other_hi)
            && min_prod >= 1
            && other_lo.is_some_and(|lo| lo >= 1)
            && max_other >= 1
            && let Some(num) = min_prod
                .checked_add(max_other)
                .and_then(|n| n.checked_sub(1))
            && let Some(q_min) = checked_floor_quotient(num, max_other)
        {
            updated.minimum = maximum(updated.minimum, KernelRangeExpr::Constant(q_min));
        }
        self.flow
            .ranges
            .insert(def_id, AbstractRange(Some(updated)));
    }

    /// A path's range by precedence: a known flow fact; for checked mutable
    /// locals whose flow fact was lost, the slot's declared range; otherwise a
    /// folded module constant, flow fact, declared type range, or unknown.
    pub(super) fn path_range(&self, def_id: DefId, ty: Option<TypeId>) -> AbstractRange {
        if let Some(range) = self.flow.ranges.get(&def_id)
            && range.0.is_some()
        {
            return range.clone();
        }
        if let Some(slot) = self.flow.mutable_local_slots.get(&def_id) {
            if let Some(local_ty) = slot.recoverable_type() {
                return AbstractRange::from_type(local_ty, self.env.types);
            }
            return self
                .flow
                .ranges
                .get(&def_id)
                .cloned()
                .unwrap_or_else(AbstractRange::unknown);
        }
        self.env
            .const_values
            .get(&def_id)
            .copied()
            .map(AbstractRange::exact)
            .or_else(|| self.flow.ranges.get(&def_id).cloned())
            .or_else(|| ty.map(|ty| AbstractRange::from_type(ty, self.env.types)))
            .unwrap_or_else(AbstractRange::unknown)
    }

    /// Re-derive an expression's range without recording requirements or
    /// touching flow state — used for operands an observer reads, where the
    /// check must not double-record the operand's widths.
    pub(super) fn peek_range(&self, expr: &HirExpression) -> AbstractRange {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => self.path_range(*def_id, expr.ty),
            HirExpressionKind::Literal(_) => crate::passes::const_int_value(expr)
                .map_or_else(AbstractRange::unknown, AbstractRange::exact),
            HirExpressionKind::Field(object, member) => {
                imported_int_const(self.env.resolver, object, *member).map_or_else(
                    || {
                        expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                            AbstractRange::from_type(ty, self.env.types)
                        })
                    },
                    AbstractRange::exact,
                )
            }
            HirExpressionKind::Unary(op, operand) => unary_range(*op, self.peek_range(operand)),
            // An ascription that provably fits its target preserves the
            // source value (mirrors the `check_store` retention in the
            // evaluating walk), so its exact interval survives a read-only
            // lookup; anything else falls back to the ascribed type's range.
            HirExpressionKind::Ascribe {
                source,
                target,
                entries: None,
            } => {
                let source_range = self.peek_range(source);
                if source_range.0.as_ref().is_some_and(|range| {
                    AbstractRange::from_type(*target, self.env.types)
                        .0
                        .as_ref()
                        .is_some_and(|slot| proven_fits(range, slot))
                }) {
                    source_range
                } else {
                    expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                        AbstractRange::from_type(ty, self.env.types)
                    })
                }
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                super::range::binary_range(*op, self.peek_range(lhs), self.peek_range(rhs))
            }
            _ => expr.ty.map_or_else(AbstractRange::unknown, |ty| {
                AbstractRange::from_type(ty, self.env.types)
            }),
        }
    }

    /// Add a store result to the all-stores proof for a mutable integer local.
    pub(super) fn note_local_store(&mut self, def_id: DefId, bounded: bool) {
        if let Some(slot) = self.flow.mutable_local_slots.get_mut(&def_id) {
            slot.note_store(bounded);
        }
    }

    /// Widen mutable bindings actually mutated by a loop before analyzing its
    /// body. Loop-invariant locals retain their incoming narrowed ranges across
    /// the loop; mutated locals with bounded stores widen to their cell type,
    /// and any other mutated binding drops its pre-loop narrowing.
    pub(super) fn widen_mutated_loop_ranges(&mut self, mutated: &FxHashSet<DefId>) {
        for def_id in mutated {
            if let Some(ty) = self
                .flow
                .mutable_local_slots
                .get(def_id)
                .and_then(MutableLocalSlot::recoverable_type)
            {
                self.flow
                    .ranges
                    .insert(*def_id, AbstractRange::from_type(ty, self.env.types));
            } else if self.flow.ranges.contains_key(def_id) {
                self.flow.ranges.insert(*def_id, AbstractRange::unknown());
            }
        }
    }
}

// Route the generic visitor surface onto the stateful walk, so a shared
// traversal (a collector's `visit_function`) reaches the same evaluation.
impl HirVisitor for BodyFacts<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.evaluate(expr);
    }

    fn visit_block(&mut self, block: &HirBlock) {
        self.visit_block_stateful(block);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.visit_local_stateful(local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.visit_statement_stateful(stmt);
    }
}

#[cfg(test)]
#[path = "body_proof_test.rs"]
mod proof_tests;
