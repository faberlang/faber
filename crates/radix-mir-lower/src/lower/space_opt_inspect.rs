//! Read-only compile-time inspection of host whole-space extremum optimization plans.
//!
//! Recomputes [`SpaceOptPlanInspection`] records purely from [`AnalyzedModuleApplicationView`]
//! without emitting MIR, mutating the analyzed module, persisting optimizer state in the IR
//! cache, launching kernels, executing user code, or exposing raw input values.

use super::control::reduction::ReductionExpr;
pub use super::control::reduction::space_opt::plan::HostPlanConfig;
use super::control::reduction::space_opt::{
    DependencyBudget, DependencyDecline, ExecutionTargetContract, FloatDeterminismMode, FloatHostPlanDecline,
    HostPlanDeclineReason, HostWorkInput, HostWorkSource, NormalizeBudget, NormalizeDecline, NormalizedQuadratic,
    NumericArithmeticPolicy, ProvenIntWidth, RangeProofDecline, ReuseLegality, RowExtentSpec, RowFactorDecline,
    RowFactorPlan, SafetyDeclineReason, SafetyInputFacts, SpaceExtremumDecline, build_row_sum_work_source,
    build_scalar_work_source, collect_body_local_defs, compute_guarded_row_sum_full_ranges_readonly,
    compute_min_crossover_rows, ensure_host_scratch_types, estimate_and_select_bounded_split, estimate_host_work,
    expr_references_any_def, find_expr_in_block, infer_dynamic_max_rows, is_pure_identity_expr_with_types,
    plan_host_factor_layout, plan_host_float_space_extremum, prove_normalized_quadratic_ranges,
    prove_row_plan_for_host_with_extent_readonly, seed_dynamic_row_var_extents_in_block,
};
use super::{
    BodyDeclarationTables, CliLoweringContext, DiagnosticSymbols, FunctionBuilder, ImportedSpaceMethod, KernelLowering,
    LocalBinding, LoweringContextMaps, MirLocalDecl, ShapeLoweringFacts, SpaceLoweringDescriptor,
    TensorEdgeLoweringContext, TopLevelConstCollector, device_role_for_function,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirPattern, HirReductionOp,
    HirStatement, HirStatementKind, HirStruct, HirUnOp,
};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirDeviceRole, MirFunctionId, MirType};
use radix_semantic_core::IndexExpr;
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::{AppliedArg, Type, TypeId};
use std::sync::Arc;

/// Unmeasured selectivity string separating compile-time planning from runtime data behavior.
pub const RUNTIME_SELECTIVITY_UNMEASURED: &str =
    "unmeasured (compile-time inspection; pruning depends on runtime inputs)";

/// Algebraic factor source form admitted for host space optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptFactorSourceKind {
    Scalar,
    RowSum,
    FloatQuadratic,
}

impl SpaceOptFactorSourceKind {
    /// Stable kebab-case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::RowSum => "row-sum",
            Self::FloatQuadratic => "float-quadratic",
        }
    }
}

/// Structured decline category explaining why a space extremum fell back to direct lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptDeclineCategory {
    DeviceTarget,
    UnsupportedCandidate,
    FilterOrEffectfulIdentity,
    EmptyDomain,
    UnsafeEffectsOrMutation,
    UnprovenTrap,
    UnsupportedHigherOrderProduct,
    NonFactorizableExpression,
    RangeProofDeclined,
    ScratchBudgetExceeded,
    UnknownDynamicCost,
    CostOverflow,
    Uneconomic,
    LoweringPreconditionFailed,
    NarrowIntermediateStore,
    NonFiniteOrSubnormal,
    OutOfProvedRangeOrNonDyadic,
    UnsupportedFloatExpression,
    UnsupportedFloatContract,
    BelowSplitThreshold,
}

impl SpaceOptDeclineCategory {
    /// Stable kebab-case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeviceTarget => "device-target",
            Self::UnsupportedCandidate => "unsupported-candidate",
            Self::FilterOrEffectfulIdentity => "filter-or-effectful-identity",
            Self::EmptyDomain => "empty-domain",
            Self::UnsafeEffectsOrMutation => "unsafe-effects-or-mutation",
            Self::UnprovenTrap => "unproven-trap",
            Self::UnsupportedHigherOrderProduct => "unsupported-higher-order-product",
            Self::NonFactorizableExpression => "non-factorizable-expression",
            Self::RangeProofDeclined => "range-proof-declined",
            Self::ScratchBudgetExceeded => "scratch-budget-exceeded",
            Self::UnknownDynamicCost => "unknown-dynamic-cost",
            Self::CostOverflow => "cost-overflow",
            Self::Uneconomic => "uneconomic",
            Self::LoweringPreconditionFailed => "lowering-precondition-failed",
            Self::NarrowIntermediateStore => "narrow-intermediate-store",
            Self::NonFiniteOrSubnormal => "non-finite-or-subnormal",
            Self::OutOfProvedRangeOrNonDyadic => "out-of-proved-range-or-non-dyadic",
            Self::UnsupportedFloatExpression => "unsupported-float-expression",
            Self::UnsupportedFloatContract => "unsupported-float-contract",
            Self::BelowSplitThreshold => "below-split-threshold",
        }
    }
}

/// Algebraic factorability verdict, evaluated independently of cost and scratch budgets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptAlgebraicStatus {
    Legal {
        source_kind: SpaceOptFactorSourceKind,
        constant_terms: usize,
        unary_terms: usize,
        pair_terms: usize,
        potential_layout_cells: u64,
        potential_layout_bytes: Option<u64>,
    },
    Declined {
        category: SpaceOptDeclineCategory,
        blocking_expr_kind: Option<String>,
        blocking_span: Option<Span>,
    },
}

/// Conservative integer range and accumulator-width proof status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptNumericProofStatus {
    Proven {
        cell_width: &'static str,
        accumulator_width: &'static str,
        requires_runtime_preflight: bool,
    },
    Declined {
        reason: String,
    },
    NotEvaluated,
}

/// Cost model and scratch budget decision, tracked independently of algebraic legality.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptCostStatus {
    Economic { direct_work: u64, factored_work: u64 },
    Uneconomic { direct_work: u64, factored_work: u64 },
    ScratchBudgetExceeded { required_bytes: u64, budget_bytes: u64 },
    DynamicCrossover { min_crossover_rows: u64 },
    UnknownDynamicCost,
    CostOverflow,
    NotEvaluated,
}

/// Execution route selected by the host planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceOptRouteKind {
    Factored,
    Bounded,
    FloatRefined,
    Direct,
}

impl SpaceOptRouteKind {
    /// Stable kebab-case representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Factored => "factored",
            Self::Bounded => "bounded",
            Self::FloatRefined => "float-refined",
            Self::Direct => "direct",
        }
    }
}

/// Runtime guard emitted in MIR whose outcome depends on runtime arguments or inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptPendingRuntimeGuard {
    InputRangePreflight { tensor_count: usize, row_extent: u64 },
    MinCrossoverRows { min_rows: u64 },
    BoundedPilotDenseSwitch { pilot_prefixes: u64 },
}

/// Complete compile-time explanation for one whole-space reduction in an analyzed module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptPlanInspection {
    pub owner_function: String,
    pub reduction_hir_id: HirId,
    pub span: Span,
    pub operator: String,
    pub space_name: Option<String>,
    pub rank: Option<usize>,
    pub extents: Vec<u64>,
    pub capacity: Option<u64>,
    pub capacity_text: Option<String>,
    pub free_axis_indices: Vec<usize>,
    pub free_axis_names: Vec<String>,
    pub dependencies_evaluated: bool,
    pub captured_input_count: usize,
    pub algebraic_legality: SpaceOptAlgebraicStatus,
    pub numeric_proof: SpaceOptNumericProofStatus,
    pub estimated_bytes: Option<u64>,
    pub budget_bytes: u64,
    pub cost_decision: SpaceOptCostStatus,
    pub split_depth: Option<usize>,
    pub selected_route: SpaceOptRouteKind,
    pub decline_category: Option<SpaceOptDeclineCategory>,
    pub decline_detail: Option<String>,
    pub pending_runtime_guards: Vec<SpaceOptPendingRuntimeGuard>,
    pub runtime_selectivity: &'static str,
}

/// Caller options aligning compile-time inspection with package/target lowering posture.
#[derive(Debug, Clone, Default)]
pub struct SpaceOptInspectOptions {
    pub plan_config: HostPlanConfig,
    pub kernel_lowering: KernelLowering,
    pub air_lanes_as_host: bool,
    pub imported_space_methods: Arc<FxHashMap<DefId, ImportedSpaceMethod>>,
}

/// Collect deterministic compile-time space-extremum plan inspections under default config.
#[must_use]
pub fn collect_unit_space_opt_inspections(unit: AnalyzedModuleApplicationView<'_>) -> Vec<SpaceOptPlanInspection> {
    collect_unit_space_opt_inspections_with_options(unit, &SpaceOptInspectOptions::default())
}

/// Collect deterministic compile-time space-extremum plan inspections under explicit `config`.
#[must_use]
pub fn collect_unit_space_opt_inspections_with_config(
    unit: AnalyzedModuleApplicationView<'_>,
    config: HostPlanConfig,
) -> Vec<SpaceOptPlanInspection> {
    collect_unit_space_opt_inspections_with_options(
        unit,
        &SpaceOptInspectOptions { plan_config: config, ..SpaceOptInspectOptions::default() },
    )
}

/// Collect deterministic compile-time space-extremum plan inspections matching caller lowering options.
#[must_use]
pub fn collect_unit_space_opt_inspections_with_options(
    unit: AnalyzedModuleApplicationView<'_>,
    options: &SpaceOptInspectOptions,
) -> Vec<SpaceOptPlanInspection> {
    let Ok(mut owned_types) = radix_semantic_core::TypeTable::from_snapshot(unit.types.snapshot()) else {
        return Vec::new();
    };
    owned_types.resolved_generic_calls = unit.types.resolved_generic_calls.clone();
    owned_types.scaled_contractions = unit.types.scaled_contractions.clone();
    owned_types.named_group_reductions = unit.types.named_group_reductions.clone();
    owned_types.absence_aware_predicates = unit.types.absence_aware_predicates.clone();
    owned_types.copy_space_metadata_from(unit.types);
    owned_types.ordering_contract = unit.types.ordering_contract;
    super::intern_applied_struct_field_types(unit, &mut owned_types);
    ensure_host_scratch_types(&mut owned_types);
    let types = &owned_types;

    let maps =
        LoweringContextMaps::collect_with_imported_space_methods(unit, Arc::clone(&options.imported_space_methods));
    let context = maps.builder_context(
        unit.interner,
        Symbol(0),
        DiagnosticSymbols::empty(),
        Arc::new(BodyDeclarationTables::default()),
        Arc::new(ShapeLoweringFacts::default()),
        TensorEdgeLoweringContext::default(),
        CliLoweringContext::default(),
        options.kernel_lowering,
    );
    let config = options.plan_config;

    let mut inspections = Vec::new();

    for item in &unit.hir.items {
        if item.is_unavailable_declaration(unit.interner) || item.is_external_route(unit.interner) {
            continue;
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                if func.field_walk_template
                    || (!func.type_params.is_empty()
                        && unit.radix_lanes.lane_for(item.def_id) == Some(radix_semantic_core::RadixLane::Air))
                {
                    continue;
                }
                let Some(body) = func.body.as_ref() else {
                    continue;
                };
                let owner_function = unit.interner.resolve(func.name);
                let mut device_role = device_role_for_function(func);
                if options.air_lanes_as_host
                    && unit.radix_lanes.lane_for(item.def_id) == Some(radix_semantic_core::RadixLane::Air)
                {
                    device_role = None;
                }
                let mut builder =
                    new_seeded_builder(unit, types, &context, device_role, config, body, None, &func.params);
                let mut visitor = ReductionInspectVisitor {
                    unit,
                    builder: &mut builder,
                    owner_function,
                    options,
                    inspections: &mut inspections,
                };
                visitor.visit_block(body);
            }
            HirItemKind::Struct(strukt) => {
                let struct_name = unit.interner.resolve(strukt.name);
                for method in &strukt.methods {
                    if method.is_unavailable_declaration(unit.interner) {
                        continue;
                    }
                    let Some(body) = method.func.body.as_ref() else {
                        continue;
                    };
                    let method_name = unit.interner.resolve(method.func.name);
                    let owner_function = format!("{struct_name}.{method_name}");
                    let mut device_role = device_role_for_function(&method.func);
                    if options.air_lanes_as_host
                        && unit.radix_lanes.lane_for(method.def_id) == Some(radix_semantic_core::RadixLane::Air)
                    {
                        device_role = None;
                    }
                    let receiver_ty = applied_genus_receiver_for_inspect(types, item.def_id, strukt)
                        .or_else(|| types.find_struct(item.def_id));
                    let receiver = receiver_ty.map(|ty| (item.def_id, strukt.name, ty, method.span));
                    let mut builder = new_seeded_builder(
                        unit,
                        types,
                        &context,
                        device_role,
                        config,
                        body,
                        receiver,
                        &method.func.params,
                    );
                    let mut visitor = ReductionInspectVisitor {
                        unit,
                        builder: &mut builder,
                        owner_function: &owner_function,
                        options,
                        inspections: &mut inspections,
                    };
                    visitor.visit_block(body);
                }
            }
            _ => {}
        }
    }

    if let Some(entry) = unit.hir.entry.as_ref() {
        let mut builder = new_seeded_builder(unit, types, &context, None, config, entry, None, &[]);
        let mut visitor = ReductionInspectVisitor {
            unit,
            builder: &mut builder,
            owner_function: "main",
            options,
            inspections: &mut inspections,
        };
        visitor.visit_block(entry);
    }

    inspections
}

fn applied_genus_receiver_for_inspect(
    types: &radix_semantic_core::TypeTable,
    def_id: DefId,
    strukt: &HirStruct,
) -> Option<TypeId> {
    if strukt.type_params.is_empty() {
        return None;
    }

    #[expect(clippy::cast_possible_truncation, reason = "TypeId is u32 by design")]
    (0..types.type_count()).find_map(|index| {
        let id = TypeId(index as u32);
        let Type::Applied(base, args) = types.get(id) else {
            return None;
        };
        if !matches!(types.get(*base), Type::Struct(found) if *found == def_id)
            || args.len() != strukt.type_params.len()
        {
            return None;
        }
        args.iter()
            .zip(&strukt.type_params)
            .all(|(arg, param)| match arg {
                AppliedArg::Type(ty) => {
                    param.is_typus() && matches!(types.get(*ty), Type::Param(name) if *name == param.name)
                }
                AppliedArg::Size(index) => {
                    param.kind == radix_syntax::GenericParamKind::Size
                        && matches!(types.get_index(*index), IndexExpr::Param(name) if *name == param.name)
                }
                AppliedArg::Policy(policy) => {
                    param.kind == radix_syntax::GenericParamKind::Policy
                        && matches!(policy, radix_types::GenericPolicyArg::Param(name) if *name == param.name)
                }
            })
            .then_some(id)
    })
}

#[allow(clippy::too_many_arguments)]
fn new_seeded_builder<'a>(
    _unit: AnalyzedModuleApplicationView<'a>,
    types: &'a radix_semantic_core::TypeTable,
    context: &super::FunctionBuilderContext<'a>,
    device_role: Option<MirDeviceRole>,
    config: HostPlanConfig,
    body: &HirBlock,
    receiver: Option<(DefId, Symbol, TypeId, Span)>,
    params: &[radix_hir::HirParam],
) -> FunctionBuilder<'a> {
    let mut builder = FunctionBuilder::for_function(types, None, context.clone(), MirFunctionId(0), device_role, None);
    builder.space_opt_plan_config = config;
    let entry_block = builder.fresh_block(Span::default());
    builder.switch_to(entry_block);

    let mut collector = TopLevelConstCollector {
        top_level_consts: &context.frozen.consts.top_level_consts,
        found: Vec::new(),
        seen: FxHashSet::default(),
    };
    collector.visit_block(body);
    for def_id in collector.found {
        if let Some(konst) = context.frozen.consts.top_level_consts.get(&def_id).copied()
            && let Some(ty) = konst.ty
        {
            register_readonly_binding(&mut builder, def_id, Some(konst.name), ty, false, body.span);
        }
    }

    if let Some((def_id, name, ty, span)) = receiver {
        builder.add_param(def_id, name, ty, radix_hir::HirParamMode::Owned, span);
    }

    for param in params {
        builder.add_param(param.def_id, param.name, param.ty, param.mode, param.span);
    }

    builder
}

fn register_readonly_binding(
    builder: &mut FunctionBuilder<'_>,
    def_id: DefId,
    name: Option<Symbol>,
    ty: TypeId,
    mutable: bool,
    span: Span,
) {
    let local = builder.next_local_id();
    let mir_ty = MirType::semantic(ty);
    builder
        .storage
        .locals
        .push(MirLocalDecl { id: local, name, ty: mir_ty, mutable, span });
    builder
        .bindings
        .insert(def_id, LocalBinding { local, ty: mir_ty });
}

fn bind_pattern_for_inspect(builder: &mut FunctionBuilder<'_>, pattern: &HirPattern, scrutinee_ty: Option<TypeId>) {
    match pattern {
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
        HirPattern::Binding(def_id, name) => {
            if let Some(ty) = scrutinee_ty {
                register_readonly_binding(builder, *def_id, Some(*name), ty, false, Span::default());
            }
        }
        HirPattern::Alias(def_id, name, inner) => {
            if let Some(ty) = scrutinee_ty {
                register_readonly_binding(builder, *def_id, Some(*name), ty, false, Span::default());
            }
            bind_pattern_for_inspect(builder, inner, scrutinee_ty);
        }
        HirPattern::Variant(_, subpatterns) | HirPattern::Or(subpatterns) => {
            for sub in subpatterns {
                bind_pattern_for_inspect(builder, sub, scrutinee_ty);
            }
        }
        HirPattern::TypeTest { ty, binding: Some((def_id, name)), .. } => {
            register_readonly_binding(builder, *def_id, Some(*name), *ty, false, Span::default());
        }
        HirPattern::TypeTest { binding: None, .. } => {}
        HirPattern::Family { binding: Some((def_id, name)), resolved, .. } => {
            if let Some(ty) = (*resolved).or(scrutinee_ty) {
                register_readonly_binding(builder, *def_id, Some(*name), ty, false, Span::default());
            }
        }
        HirPattern::Family { binding: None, .. } => {}
    }
}

struct ReductionInspectVisitor<'a, 'b> {
    unit: AnalyzedModuleApplicationView<'a>,
    builder: &'b mut FunctionBuilder<'a>,
    owner_function: &'b str,
    options: &'b SpaceOptInspectOptions,
    inspections: &'b mut Vec<SpaceOptPlanInspection>,
}

impl ReductionInspectVisitor<'_, '_> {
    fn save_scope(&self) -> (handroll::FxHashMap<DefId, LocalBinding>, usize) {
        (self.builder.bindings.clone(), self.builder.storage.locals.len())
    }

    fn restore_scope(&mut self, saved: (handroll::FxHashMap<DefId, LocalBinding>, usize)) {
        self.builder.bindings = saved.0;
        self.builder.storage.locals.truncate(saved.1);
    }
}

impl HirVisitor for ReductionInspectVisitor<'_, '_> {
    fn visit_block(&mut self, block: &HirBlock) {
        let saved = self.save_scope();
        walk_block(self, block);
        self.restore_scope(saved);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::Local(local) = &stmt.kind {
            if let Some(init) = &local.init {
                self.visit_expr(init);
            }
            if let Some(ty) = local.ty {
                register_readonly_binding(self.builder, local.def_id, Some(local.name), ty, local.mutable, stmt.span);
            }
            return;
        }
        walk_stmt(self, stmt);
    }

    fn visit_cape(&mut self, cape: &radix_hir::HirCatch) {
        let saved = self.save_scope();
        if let Some(ty) = cape.binding_ty {
            register_readonly_binding(self.builder, cape.binding_def_id, Some(cape.binding_name), ty, false, cape.span);
        }
        self.visit_block(&cape.body);
        self.restore_scope(saved);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For {
                binding, binding_name, binding_ty, mutable, iter, guard, filter, body, ..
            } => {
                self.visit_expr(iter);
                if let Some(g) = guard {
                    self.visit_expr(&g.cond);
                }
                if let Some(f) = filter {
                    self.visit_expr(f);
                }
                let saved = self.save_scope();
                if let Some(ty) = *binding_ty {
                    register_readonly_binding(self.builder, *binding, Some(*binding_name), ty, *mutable, expr.span);
                }
                self.visit_block(body);
                self.restore_scope(saved);
                return;
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                let saved = self.save_scope();
                for param in params {
                    self.builder
                        .add_param(param.def_id, param.name, param.ty, param.mode, param.span);
                }
                self.visit_expr(body);
                self.restore_scope(saved);
                return;
            }
            HirExpressionKind::Match { scrutinees, arms, .. } => {
                for scrutinee in scrutinees {
                    self.visit_expr(scrutinee);
                }
                for arm in arms {
                    let saved = self.save_scope();
                    for (idx, pattern) in arm.patterns.iter().enumerate() {
                        let scrutinee_ty = scrutinees.get(idx).and_then(|s| s.ty);
                        bind_pattern_for_inspect(self.builder, pattern, scrutinee_ty);
                    }
                    self.visit_expr(&arm.body);
                    self.restore_scope(saved);
                }
                return;
            }
            HirExpressionKind::Reduction { .. } => {
                if let Some(inspection) =
                    inspect_space_reduction_expr(self.unit, self.builder, self.owner_function, self.options, expr)
                {
                    self.inspections.push(inspection);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

struct SpaceHeaderFacts {
    operator: String,
    space_name: Option<String>,
    rank: Option<usize>,
    extents: Vec<u64>,
    axis_names: Vec<String>,
    capacity: Option<u64>,
    capacity_text: Option<String>,
    descriptor: Option<SpaceLoweringDescriptor>,
}

fn reduction_op_name(unit: AnalyzedModuleApplicationView<'_>, op: HirReductionOp) -> String {
    match op {
        HirReductionOp::Sum => "sum".to_owned(),
        HirReductionOp::Product => "product".to_owned(),
        HirReductionOp::Max => "max".to_owned(),
        HirReductionOp::Min => "min".to_owned(),
        HirReductionOp::ArgMax => "argmax".to_owned(),
        HirReductionOp::ArgMin => "argmin".to_owned(),
        HirReductionOp::All => "all".to_owned(),
        HirReductionOp::Any => "any".to_owned(),
        HirReductionOp::Count => "count".to_owned(),
        HirReductionOp::First => "first".to_owned(),
        HirReductionOp::Param(sym) => unit.interner.resolve(sym).to_owned(),
    }
}

fn extract_space_header_facts(
    unit: AnalyzedModuleApplicationView<'_>,
    builder: &FunctionBuilder<'_>,
    op: HirReductionOp,
    source: &HirExpression,
) -> Option<SpaceHeaderFacts> {
    let source_ty = source.ty?;
    let (_, peeled_source_ty) = builder.types.peel_access_marker(source_ty);
    let Type::Space(space_def_id) = *builder.normalized_type(peeled_source_ty) else {
        return None;
    };

    let operator = reduction_op_name(unit, op);
    let space_name = Some(resolve_space_name(unit, space_def_id));
    let descriptor = SpaceLoweringDescriptor::from_space_def(space_def_id, unit.types).and_then(Result::ok);

    let (rank, extents, axis_names, capacity, capacity_text) = if let Some(desc) = &descriptor {
        let cap = desc.capacity();
        let (capacity, capacity_text) = match u64::try_from(cap) {
            Ok(val) => (Some(val), None),
            Err(_) => (None, Some(cap.to_string())),
        };
        let axis_names = desc
            .spec
            .axes
            .iter()
            .map(|axis| unit.interner.resolve(axis.name).to_owned())
            .collect();
        (Some(desc.rank()), desc.extents().to_vec(), axis_names, capacity, capacity_text)
    } else {
        (None, Vec::new(), Vec::new(), None, None)
    };

    Some(SpaceHeaderFacts { operator, space_name, rank, extents, axis_names, capacity, capacity_text, descriptor })
}

#[allow(clippy::too_many_arguments)]
fn declined_inspection(
    owner_function: &str,
    reduction_expr_id: HirId,
    span: Span,
    header: &SpaceHeaderFacts,
    free_axis_indices: Vec<usize>,
    free_axis_names: Vec<String>,
    dependencies_evaluated: bool,
    captured_input_count: usize,
    budget_bytes: u64,
    category: SpaceOptDeclineCategory,
    blocking_expr_kind: Option<String>,
    blocking_span: Option<Span>,
    decline_detail: Option<String>,
) -> SpaceOptPlanInspection {
    SpaceOptPlanInspection {
        owner_function: owner_function.to_owned(),
        reduction_hir_id: reduction_expr_id,
        span,
        operator: header.operator.clone(),
        space_name: header.space_name.clone(),
        rank: header.rank,
        extents: header.extents.clone(),
        capacity: header.capacity,
        capacity_text: header.capacity_text.clone(),
        free_axis_indices,
        free_axis_names,
        dependencies_evaluated,
        captured_input_count,
        algebraic_legality: SpaceOptAlgebraicStatus::Declined { category, blocking_expr_kind, blocking_span },
        numeric_proof: SpaceOptNumericProofStatus::NotEvaluated,
        estimated_bytes: None,
        budget_bytes,
        cost_decision: SpaceOptCostStatus::NotEvaluated,
        split_depth: None,
        selected_route: SpaceOptRouteKind::Direct,
        decline_category: Some(category),
        decline_detail,
        pending_runtime_guards: Vec::new(),
        runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
    }
}

enum LegalSource<'a> {
    Scalar {
        normalized: NormalizedQuadratic,
    },
    RowSum {
        plan: RowFactorPlan,
        dynamic_expr: Option<&'a HirExpression>,
        dynamic_max_rows: Option<u64>,
        dynamic_cost_unknown: bool,
        dynamic_detail: Option<String>,
    },
}

#[allow(clippy::too_many_lines)]
fn inspect_space_reduction_expr(
    unit: AnalyzedModuleApplicationView<'_>,
    builder: &FunctionBuilder<'_>,
    owner_function: &str,
    options: &SpaceOptInspectOptions,
    expr: &HirExpression,
) -> Option<SpaceOptPlanInspection> {
    let config = options.plan_config;
    let HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        coordinates,
        group,
        filum,
        binding,
        filter,
        body,
        identity,
        prelude,
        raw_binding,
        ..
    } = &expr.kind
    else {
        return None;
    };

    let header = extract_space_header_facts(unit, builder, *op, source)?;
    let conversion =
        (!prelude.is_empty() || raw_binding.is_some()).then_some((prelude.as_slice(), raw_binding.as_ref()));
    let reduction = ReductionExpr {
        op: *op,
        source,
        lockstep,
        coordinates,
        group: group.as_deref(),
        filum: *filum,
        binding: binding.as_ref(),
        filter: filter.as_deref(),
        body: body.as_ref(),
        identity: identity.as_deref(),
        conversion,
        expr,
    };

    if builder.is_device_lowering() {
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            Vec::new(),
            Vec::new(),
            false,
            0,
            config.max_scratch_bytes,
            SpaceOptDeclineCategory::DeviceTarget,
            None,
            None,
            Some("device target lowering does not use host space optimization".to_owned()),
        ));
    }

    let candidate = match builder.discover_space_extremum_candidate(reduction) {
        Ok(cand) => cand,
        Err(decline) => {
            let (category, blocking_kind, blocking_span) = match &decline {
                SpaceExtremumDecline::EffectfulBody => (
                    SpaceOptDeclineCategory::UnsafeEffectsOrMutation,
                    Some("effectful-body".to_owned()),
                    reduction.body.map(|b| b.span),
                ),
                _ => (SpaceOptDeclineCategory::UnsupportedCandidate, None, None),
            };
            return Some(declined_inspection(
                owner_function,
                expr.id,
                expr.span,
                &header,
                Vec::new(),
                Vec::new(),
                false,
                0,
                config.max_scratch_bytes,
                category,
                blocking_kind,
                blocking_span,
                Some(format_candidate_decline(&decline)),
            ));
        }
    };

    if reduction.filter.is_some()
        || reduction
            .identity
            .is_some_and(|id| !is_pure_identity_expr_with_types(builder.types, id))
    {
        let (kind, span, detail) = if let Some(filter_expr) = reduction.filter {
            (
                Some("reduction-filter".to_owned()),
                Some(filter_expr.span),
                "reduction has filter clause".to_owned(),
            )
        } else {
            (
                Some("effectful-identity".to_owned()),
                reduction.identity.map(|id| id.span),
                "reduction identity expression is not pure".to_owned(),
            )
        };
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            Vec::new(),
            Vec::new(),
            false,
            0,
            config.max_scratch_bytes,
            SpaceOptDeclineCategory::FilterOrEffectfulIdentity,
            kind,
            span,
            Some(detail),
        ));
    }

    let Some(descriptor) = header.descriptor.clone() else {
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            Vec::new(),
            Vec::new(),
            false,
            0,
            config.max_scratch_bytes,
            SpaceOptDeclineCategory::UnsupportedCandidate,
            None,
            None,
            Some(format_candidate_decline(&SpaceExtremumDecline::UnresolvedConcreteDomain)),
        ));
    };

    if descriptor.is_empty() || descriptor.is_constantly_false {
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            Vec::new(),
            Vec::new(),
            false,
            0,
            config.max_scratch_bytes,
            SpaceOptDeclineCategory::EmptyDomain,
            None,
            None,
            Some("space domain has zero admitted members".to_owned()),
        ));
    }

    let deps = match builder.analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default()) {
        Ok(deps) => deps,
        Err(dep_decline) => {
            let category = match dep_decline {
                DependencyDecline::EffectfulHelper(_) => SpaceOptDeclineCategory::UnsafeEffectsOrMutation,
                _ => SpaceOptDeclineCategory::NonFactorizableExpression,
            };
            return Some(declined_inspection(
                owner_function,
                expr.id,
                expr.span,
                &header,
                Vec::new(),
                Vec::new(),
                false,
                0,
                config.max_scratch_bytes,
                category,
                None,
                None,
                Some(format_dependency_decline(&dep_decline)),
            ));
        }
    };

    let mut total_deps = deps.root_deps.clone();
    if let Some(filter_deps) = &deps.filter_deps {
        total_deps.merge(filter_deps);
    }
    let free_axis_indices: Vec<usize> = total_deps.axes.iter().copied().collect();
    let free_axis_names: Vec<String> = free_axis_indices
        .iter()
        .filter_map(|&idx| header.axis_names.get(idx).cloned())
        .collect();
    let captured_input_count = total_deps.captured_inputs.len();

    let mut facts = SafetyInputFacts::default();
    for (&def_id, binding) in &builder.bindings {
        if builder
            .storage
            .locals
            .iter()
            .any(|decl| decl.id == binding.local && decl.mutable)
        {
            facts.mutable_defs.insert(def_id);
        }
    }
    if let Some(body_block) = reduction.body {
        seed_dynamic_row_var_extents_in_block(body_block, builder.types, &mut facts);
    }

    let safety = builder.analyze_space_extremum_safety(&candidate, reduction, &deps, &facts);
    if safety.domain_empty || safety.admitted_member_count == Some(0) {
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            free_axis_indices,
            free_axis_names,
            true,
            captured_input_count,
            config.max_scratch_bytes,
            SpaceOptDeclineCategory::EmptyDomain,
            None,
            None,
            Some("admitted domain is empty".to_owned()),
        ));
    }

    if !safety.can_speculate_unconditionally() {
        let (category, failing_id, detail) = classify_safety_legality(&safety.legality);
        let (blocking_kind, blocking_span) = resolve_blocking_expr(
            unit,
            &options.imported_space_methods,
            reduction.body,
            reduction.filter,
            failing_id,
            &detail,
        );
        return Some(declined_inspection(
            owner_function,
            expr.id,
            expr.span,
            &header,
            free_axis_indices,
            free_axis_names,
            true,
            captured_input_count,
            config.max_scratch_bytes,
            category,
            blocking_kind,
            blocking_span,
            Some(detail),
        ));
    }

    if matches!(candidate.arithmetic_policy.term_policy, NumericArithmeticPolicy::Float { .. }) {
        return Some(inspect_float_space_reduction(
            owner_function,
            expr,
            &header,
            free_axis_indices,
            free_axis_names,
            captured_input_count,
            builder,
            &candidate,
            reduction,
            &descriptor,
            &safety,
            config,
        ));
    }

    let legal_source =
        match builder.normalize_space_extremum_quadratic(&candidate, reduction, &safety, NormalizeBudget::default()) {
            Ok(normalized) => LegalSource::Scalar { normalized },
            Err(norm_decline) => {
                match builder.extract_space_extremum_row_factors(
                    &candidate,
                    reduction,
                    &safety,
                    NormalizeBudget::default(),
                ) {
                    Ok(plan) => match plan.row_extent {
                        RowExtentSpec::Static(_) => LegalSource::RowSum {
                            plan,
                            dynamic_expr: None,
                            dynamic_max_rows: None,
                            dynamic_cost_unknown: false,
                            dynamic_detail: None,
                        },
                        RowExtentSpec::Dynamic { source_expr_id } => {
                            let (dyn_expr, max_rows, unknown_detail) = resolve_dynamic_row_extent(
                                builder,
                                &candidate,
                                &plan,
                                &safety,
                                &facts,
                                reduction.body,
                                source_expr_id,
                            );
                            LegalSource::RowSum {
                                plan,
                                dynamic_expr: dyn_expr,
                                dynamic_max_rows: max_rows,
                                dynamic_cost_unknown: unknown_detail.is_some(),
                                dynamic_detail: unknown_detail,
                            }
                        }
                    },
                    Err(row_decline) => {
                        let use_row_decline = matches!(norm_decline, NormalizeDecline::UnsupportedOperation(_))
                            && !matches!(row_decline, RowFactorDecline::UnsupportedReductionForm(_));
                        let (category, failing_id, detail) = if use_row_decline {
                            classify_row_factor_decline(&row_decline)
                        } else {
                            classify_normalize_decline(&norm_decline)
                        };
                        let (blocking_kind, blocking_span) = resolve_blocking_expr(
                            unit,
                            &options.imported_space_methods,
                            reduction.body,
                            reduction.filter,
                            failing_id,
                            &detail,
                        );
                        return Some(declined_inspection(
                            owner_function,
                            expr.id,
                            expr.span,
                            &header,
                            free_axis_indices,
                            free_axis_names,
                            true,
                            captured_input_count,
                            config.max_scratch_bytes,
                            category,
                            blocking_kind,
                            blocking_span,
                            Some(detail),
                        ));
                    }
                }
            }
        };

    let (source_kind, constant_terms, unary_terms, pair_terms, present_unary_axes, present_pairs) = match &legal_source
    {
        LegalSource::Scalar { normalized } => (
            SpaceOptFactorSourceKind::Scalar,
            usize::from(normalized.constant != 0),
            normalized.unary.len(),
            normalized.pairs.len(),
            normalized.present_unary_axes(),
            normalized.present_pairs(),
        ),
        LegalSource::RowSum { plan, .. } => (
            SpaceOptFactorSourceKind::RowSum,
            usize::from(plan.constant_recipe.scalar_constant != 0 || !plan.constant_recipe.residual_indices.is_empty()),
            plan.present_unary_axes.len(),
            plan.present_pairs.len(),
            plan.present_unary_axes.clone(),
            plan.present_pairs.clone(),
        ),
    };

    // Evaluate numeric range proof; dynamic row plans with unknown bounds cannot be proved.
    let proof_result: Result<
        super::control::reduction::space_opt::IntegerRangeProof,
        (SpaceOptDeclineCategory, SpaceOptNumericProofStatus, SpaceOptCostStatus, String),
    > = match &legal_source {
        LegalSource::Scalar { normalized } => prove_normalized_quadratic_ranges(
            &candidate,
            &descriptor,
            &safety,
            normalized,
            ExecutionTargetContract::HostExact,
        )
        .map_err(|decline| {
            let reason = format_range_proof_decline(&decline);
            (
                SpaceOptDeclineCategory::RangeProofDeclined,
                SpaceOptNumericProofStatus::Declined { reason: reason.clone() },
                SpaceOptCostStatus::NotEvaluated,
                reason,
            )
        }),
        LegalSource::RowSum { plan, dynamic_max_rows, dynamic_cost_unknown, dynamic_detail, .. } => {
            if *dynamic_cost_unknown {
                Err((
                    SpaceOptDeclineCategory::UnknownDynamicCost,
                    SpaceOptNumericProofStatus::NotEvaluated,
                    SpaceOptCostStatus::UnknownDynamicCost,
                    dynamic_detail
                        .clone()
                        .unwrap_or_else(|| "dynamic row extent cannot be bounded".to_owned()),
                ))
            } else {
                let extent = match (plan.row_extent.clone(), *dynamic_max_rows) {
                    (RowExtentSpec::Static(r), _) => Some(r),
                    (RowExtentSpec::Dynamic { .. }, Some(r)) => Some(r),
                    _ => None,
                };
                extent
                    .and_then(|r| prove_row_plan_for_host_with_extent_readonly(&candidate, plan, &safety, r))
                    .ok_or_else(|| {
                        let reason = "row-sum integer range proof declined".to_owned();
                        (
                            SpaceOptDeclineCategory::RangeProofDeclined,
                            SpaceOptNumericProofStatus::Declined { reason: reason.clone() },
                            SpaceOptCostStatus::NotEvaluated,
                            reason,
                        )
                    })
            }
        }
    };

    // Always compute potential algebraic layout independently of scratch budget or cost checks.
    let potential_cell_width = match &proof_result {
        Ok(proof) => proof.table_cell_width,
        Err(_) => ProvenIntWidth::I64,
    };
    let potential_layout = plan_host_factor_layout(
        descriptor.extents(),
        &present_unary_axes,
        &present_pairs,
        potential_cell_width,
        HostPlanConfig { max_scratch_bytes: u64::MAX, bounded_counters: None },
    );
    let (potential_layout_cells, potential_layout_bytes) = match &potential_layout {
        Ok((_, est)) => (est.logical_cell_count, Some(est.padded_total_bytes)),
        Err(_) => (
            compute_logical_cell_count(descriptor.extents(), &present_unary_axes, &present_pairs),
            None,
        ),
    };

    let algebraic_legality = SpaceOptAlgebraicStatus::Legal {
        source_kind,
        constant_terms,
        unary_terms,
        pair_terms,
        potential_layout_cells,
        potential_layout_bytes,
    };

    let proof = match proof_result {
        Ok(proof) => proof,
        Err((category, numeric_proof, cost_decision, detail)) => {
            return Some(SpaceOptPlanInspection {
                owner_function: owner_function.to_owned(),
                reduction_hir_id: expr.id,
                span: expr.span,
                operator: header.operator,
                space_name: header.space_name,
                rank: header.rank,
                extents: header.extents,
                capacity: header.capacity,
                capacity_text: header.capacity_text,
                free_axis_indices,
                free_axis_names,
                dependencies_evaluated: true,
                captured_input_count,
                algebraic_legality,
                numeric_proof,
                estimated_bytes: potential_layout_bytes,
                budget_bytes: config.max_scratch_bytes,
                cost_decision,
                split_depth: None,
                selected_route: SpaceOptRouteKind::Direct,
                decline_category: Some(category),
                decline_detail: Some(detail),
                pending_runtime_guards: Vec::new(),
                runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
            });
        }
    };

    let has_nonempty_preflight = proof
        .preflight
        .as_ref()
        .is_some_and(|guard| !guard.input_guards.is_empty());
    let numeric_proof = SpaceOptNumericProofStatus::Proven {
        cell_width: width_label(proof.table_cell_width),
        accumulator_width: width_label(proof.accumulator_width),
        requires_runtime_preflight: has_nonempty_preflight,
    };

    let (layout, peak_scratch) = match plan_host_factor_layout(
        descriptor.extents(),
        &present_unary_axes,
        &present_pairs,
        proof.table_cell_width,
        config,
    ) {
        Ok(pair) => pair,
        Err(reason) => {
            let (category, cost_decision, est_bytes, detail) = match reason {
                HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes, budget_bytes } => (
                    SpaceOptDeclineCategory::ScratchBudgetExceeded,
                    SpaceOptCostStatus::ScratchBudgetExceeded { required_bytes, budget_bytes },
                    Some(required_bytes),
                    format!("required scratch {required_bytes} bytes exceeds budget {budget_bytes} bytes"),
                ),
                HostPlanDeclineReason::CostOverflow => (
                    SpaceOptDeclineCategory::CostOverflow,
                    SpaceOptCostStatus::CostOverflow,
                    potential_layout_bytes,
                    "scratch layout size overflowed".to_owned(),
                ),
                _ => (
                    SpaceOptDeclineCategory::LoweringPreconditionFailed,
                    SpaceOptCostStatus::NotEvaluated,
                    potential_layout_bytes,
                    "factor layout precondition failed".to_owned(),
                ),
            };
            return Some(SpaceOptPlanInspection {
                owner_function: owner_function.to_owned(),
                reduction_hir_id: expr.id,
                span: expr.span,
                operator: header.operator,
                space_name: header.space_name,
                rank: header.rank,
                extents: header.extents,
                capacity: header.capacity,
                capacity_text: header.capacity_text,
                free_axis_indices,
                free_axis_names,
                dependencies_evaluated: true,
                captured_input_count,
                algebraic_legality,
                numeric_proof,
                estimated_bytes: est_bytes,
                budget_bytes: config.max_scratch_bytes,
                cost_decision,
                split_depth: None,
                selected_route: SpaceOptRouteKind::Direct,
                decline_category: Some(category),
                decline_detail: Some(detail),
                pending_runtime_guards: Vec::new(),
                runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
            });
        }
    };

    let estimated_bytes = Some(peak_scratch.padded_total_bytes);

    let Ok(capacity) = u64::try_from(descriptor.capacity()) else {
        return Some(SpaceOptPlanInspection {
            owner_function: owner_function.to_owned(),
            reduction_hir_id: expr.id,
            span: expr.span,
            operator: header.operator,
            space_name: header.space_name,
            rank: header.rank,
            extents: header.extents,
            capacity: header.capacity,
            capacity_text: header.capacity_text,
            free_axis_indices,
            free_axis_names,
            dependencies_evaluated: true,
            captured_input_count,
            algebraic_legality,
            numeric_proof,
            estimated_bytes,
            budget_bytes: config.max_scratch_bytes,
            cost_decision: SpaceOptCostStatus::CostOverflow,
            split_depth: None,
            selected_route: SpaceOptRouteKind::Direct,
            decline_category: Some(SpaceOptDeclineCategory::CostOverflow),
            decline_detail: Some("space capacity exceeds u64".to_owned()),
            pending_runtime_guards: Vec::new(),
            runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
        });
    };

    let admitted_member_count = safety
        .admitted_member_count
        .map(|c| u64::try_from(c).unwrap_or(capacity));

    let is_scalar = matches!(&legal_source, LegalSource::Scalar { .. });
    let (has_runtime_preflight, work_source, dynamic_max_rows) = match &legal_source {
        LegalSource::Scalar { normalized } => match build_scalar_work_source(normalized, &descriptor) {
            Ok(ws) => (false, ws, None),
            Err(reason) => {
                return Some(work_decline_inspection(
                    owner_function,
                    expr.id,
                    expr.span,
                    header,
                    free_axis_indices,
                    free_axis_names,
                    captured_input_count,
                    algebraic_legality,
                    numeric_proof,
                    estimated_bytes,
                    config.max_scratch_bytes,
                    &reason,
                ));
            }
        },
        LegalSource::RowSum { plan, dynamic_max_rows, .. } => {
            match build_row_sum_work_source(plan, &descriptor, &proof, dynamic_max_rows.is_some()) {
                Ok((has_pre, ws)) => (has_pre, ws, *dynamic_max_rows),
                Err(reason) => {
                    return Some(work_decline_inspection(
                        owner_function,
                        expr.id,
                        expr.span,
                        header,
                        free_axis_indices,
                        free_axis_names,
                        captured_input_count,
                        algebraic_legality,
                        numeric_proof,
                        estimated_bytes,
                        config.max_scratch_bytes,
                        &reason,
                    ));
                }
            }
        }
    };

    let work_input = HostWorkInput {
        capacity,
        admitted_member_count,
        source: work_source,
        logical_cell_count: peak_scratch.logical_cell_count,
        cell_width: proof.table_cell_width,
        accumulator_width: proof.accumulator_width,
        has_runtime_preflight,
    };

    let (work_estimate, min_crossover_rows) = if let Some(max_r) = dynamic_max_rows {
        let min_r = match compute_min_crossover_rows(&work_input, max_r) {
            Ok(r) => r,
            Err(reason) => {
                return Some(work_decline_inspection(
                    owner_function,
                    expr.id,
                    expr.span,
                    header,
                    free_axis_indices,
                    free_axis_names,
                    captured_input_count,
                    algebraic_legality,
                    numeric_proof,
                    estimated_bytes,
                    config.max_scratch_bytes,
                    &reason,
                ));
            }
        };
        if i64::try_from(min_r).is_err() {
            return Some(work_decline_inspection(
                owner_function,
                expr.id,
                expr.span,
                header,
                free_axis_indices,
                free_axis_names,
                captured_input_count,
                algebraic_legality,
                numeric_proof,
                estimated_bytes,
                config.max_scratch_bytes,
                &HostPlanDeclineReason::CostOverflow,
            ));
        }
        let mut est_input = work_input;
        if let HostWorkSource::RowSum { row_extent, .. } = &mut est_input.source {
            *row_extent = Some(min_r);
        }
        let est = match estimate_host_work(&est_input) {
            Ok(e) => e,
            Err(reason) => {
                return Some(work_decline_inspection(
                    owner_function,
                    expr.id,
                    expr.span,
                    header,
                    free_axis_indices,
                    free_axis_names,
                    captured_input_count,
                    algebraic_legality,
                    numeric_proof,
                    estimated_bytes,
                    config.max_scratch_bytes,
                    &reason,
                ));
            }
        };
        (est, Some(min_r))
    } else {
        let est = match estimate_host_work(&work_input) {
            Ok(e) => e,
            Err(reason) => {
                return Some(work_decline_inspection(
                    owner_function,
                    expr.id,
                    expr.span,
                    header,
                    free_axis_indices,
                    free_axis_names,
                    captured_input_count,
                    algebraic_legality,
                    numeric_proof,
                    estimated_bytes,
                    config.max_scratch_bytes,
                    &reason,
                ));
            }
        };
        if !is_scalar && !est.economic {
            return Some(work_decline_inspection(
                owner_function,
                expr.id,
                expr.span,
                header,
                free_axis_indices,
                free_axis_names,
                captured_input_count,
                algebraic_legality,
                numeric_proof,
                estimated_bytes,
                config.max_scratch_bytes,
                &HostPlanDeclineReason::Uneconomic { direct_work: est.direct_work, factored_work: est.factored_work },
            ));
        }
        (est, None)
    };

    let guarded_full_ranges = match &legal_source {
        LegalSource::RowSum { plan, .. } if proof.preflight.is_some() => {
            compute_guarded_row_sum_full_ranges_readonly(plan, &proof)
        }
        _ => None,
    };

    let bounded_estimate = estimate_and_select_bounded_split(
        &descriptor,
        &layout,
        &proof,
        guarded_full_ranges.as_ref(),
        &safety,
        candidate.op.direction(),
        &work_estimate,
        config,
    );

    let can_try_factored = min_crossover_rows.is_some() || work_estimate.economic;
    if bounded_estimate.is_none() && !can_try_factored {
        return Some(work_decline_inspection(
            owner_function,
            expr.id,
            expr.span,
            header,
            free_axis_indices,
            free_axis_names,
            captured_input_count,
            algebraic_legality,
            numeric_proof,
            estimated_bytes,
            config.max_scratch_bytes,
            &HostPlanDeclineReason::Uneconomic {
                direct_work: work_estimate.direct_work,
                factored_work: work_estimate.factored_work,
            },
        ));
    }

    let cost_decision = if let Some(min_rows) = min_crossover_rows {
        SpaceOptCostStatus::DynamicCrossover { min_crossover_rows: min_rows }
    } else if work_estimate.economic {
        SpaceOptCostStatus::Economic {
            direct_work: work_estimate.direct_work,
            factored_work: work_estimate.factored_work,
        }
    } else {
        SpaceOptCostStatus::Uneconomic {
            direct_work: work_estimate.direct_work,
            factored_work: work_estimate.factored_work,
        }
    };

    let stream_fold_ok = builder.can_emit_stream_fold_static_readonly(reduction, &candidate, &descriptor, &proof);
    let prep_ok = match &legal_source {
        LegalSource::Scalar { normalized } => builder.validate_host_prep_scalar_readonly(
            &candidate,
            &descriptor,
            normalized,
            &proof,
            config.max_scratch_bytes,
            expr.span,
            min_crossover_rows,
        ),
        LegalSource::RowSum { plan, dynamic_expr, .. } => builder.validate_host_prep_row_sum_readonly(
            &candidate,
            &descriptor,
            plan,
            *dynamic_expr,
            &proof,
            config.max_scratch_bytes,
            expr.span,
            min_crossover_rows,
        ),
    };

    if !stream_fold_ok || !prep_ok {
        return Some(SpaceOptPlanInspection {
            owner_function: owner_function.to_owned(),
            reduction_hir_id: expr.id,
            span: expr.span,
            operator: header.operator,
            space_name: header.space_name,
            rank: header.rank,
            extents: header.extents,
            capacity: header.capacity,
            capacity_text: header.capacity_text,
            free_axis_indices,
            free_axis_names,
            dependencies_evaluated: true,
            captured_input_count,
            algebraic_legality,
            numeric_proof,
            estimated_bytes,
            budget_bytes: config.max_scratch_bytes,
            cost_decision,
            split_depth: None,
            selected_route: SpaceOptRouteKind::Direct,
            decline_category: Some(SpaceOptDeclineCategory::LoweringPreconditionFailed),
            decline_detail: Some("host lowering precondition declined factored emission".to_owned()),
            pending_runtime_guards: Vec::new(),
            runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
        });
    }

    let mut pending_runtime_guards = Vec::new();
    if let Some(guard) = &proof.preflight
        && !guard.input_guards.is_empty()
    {
        pending_runtime_guards.push(SpaceOptPendingRuntimeGuard::InputRangePreflight {
            tensor_count: guard.input_guards.len(),
            row_extent: guard.row_extent,
        });
    }
    if let Some(min_rows) = min_crossover_rows {
        pending_runtime_guards.push(SpaceOptPendingRuntimeGuard::MinCrossoverRows { min_rows });
    }

    let (selected_route, split_depth, final_estimated_bytes) = if let Some(bounded_est) = bounded_estimate {
        if let Some(pilot_prefixes) = bounded_est.pilot_prefixes {
            pending_runtime_guards.push(SpaceOptPendingRuntimeGuard::BoundedPilotDenseSwitch { pilot_prefixes });
        }
        (
            SpaceOptRouteKind::Bounded,
            Some(bounded_est.split_depth),
            Some(bounded_est.total_scratch_bytes),
        )
    } else {
        (SpaceOptRouteKind::Factored, None, estimated_bytes)
    };

    Some(SpaceOptPlanInspection {
        owner_function: owner_function.to_owned(),
        reduction_hir_id: expr.id,
        span: expr.span,
        operator: header.operator,
        space_name: header.space_name,
        rank: header.rank,
        extents: header.extents,
        capacity: header.capacity,
        capacity_text: header.capacity_text,
        free_axis_indices,
        free_axis_names,
        dependencies_evaluated: true,
        captured_input_count,
        algebraic_legality,
        numeric_proof,
        estimated_bytes: final_estimated_bytes,
        budget_bytes: config.max_scratch_bytes,
        cost_decision,
        split_depth,
        selected_route,
        decline_category: None,
        decline_detail: None,
        pending_runtime_guards,
        runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
    })
}

#[allow(clippy::too_many_arguments)]
fn inspect_float_space_reduction(
    owner_function: &str,
    expr: &HirExpression,
    header: &SpaceHeaderFacts,
    free_axis_indices: Vec<usize>,
    free_axis_names: Vec<String>,
    captured_input_count: usize,
    builder: &FunctionBuilder<'_>,
    candidate: &super::control::reduction::space_opt::SpaceExtremumCandidate,
    reduction: ReductionExpr<'_>,
    descriptor: &SpaceLoweringDescriptor,
    safety: &super::control::reduction::space_opt::SpaceSafetyReport,
    config: HostPlanConfig,
) -> SpaceOptPlanInspection {
    match plan_host_float_space_extremum(
        builder,
        candidate,
        reduction,
        descriptor,
        safety,
        FloatDeterminismMode::Bounded,
        config,
    ) {
        Ok(plan) => {
            let (unary_terms, pair_terms) = plan.factor_term_counts();
            let algebraic_legality = SpaceOptAlgebraicStatus::Legal {
                source_kind: SpaceOptFactorSourceKind::FloatQuadratic,
                constant_terms: usize::from(plan.problem.scalar_constant != 0.0),
                unary_terms,
                pair_terms,
                potential_layout_cells: plan.peak_scratch.logical_cell_count,
                potential_layout_bytes: Some(plan.peak_scratch.padded_total_bytes),
            };
            let numeric_proof = SpaceOptNumericProofStatus::Proven {
                cell_width: "i64",
                accumulator_width: "f64",
                requires_runtime_preflight: false,
            };
            SpaceOptPlanInspection {
                owner_function: owner_function.to_owned(),
                reduction_hir_id: expr.id,
                span: expr.span,
                operator: header.operator.clone(),
                space_name: header.space_name.clone(),
                rank: header.rank,
                extents: header.extents.clone(),
                capacity: header.capacity,
                capacity_text: header.capacity_text.clone(),
                free_axis_indices,
                free_axis_names,
                dependencies_evaluated: true,
                captured_input_count,
                algebraic_legality,
                numeric_proof,
                estimated_bytes: Some(plan.total_scratch_bytes),
                budget_bytes: config.max_scratch_bytes,
                cost_decision: SpaceOptCostStatus::NotEvaluated,
                split_depth: Some(plan.split_depth),
                selected_route: SpaceOptRouteKind::FloatRefined,
                decline_category: None,
                decline_detail: None,
                pending_runtime_guards: Vec::new(),
                runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
            }
        }
        Err(decline) => {
            let detail = decline.detail();
            let (category, numeric_proof, cost_decision, estimated_bytes) = match &decline {
                FloatHostPlanDecline::UnsupportedContract(_) => (
                    SpaceOptDeclineCategory::UnsupportedFloatContract,
                    SpaceOptNumericProofStatus::Declined { reason: detail.clone() },
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::NarrowIntermediateStore => (
                    SpaceOptDeclineCategory::NarrowIntermediateStore,
                    SpaceOptNumericProofStatus::Declined { reason: detail.clone() },
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::NonFiniteOrSubnormal => (
                    SpaceOptDeclineCategory::NonFiniteOrSubnormal,
                    SpaceOptNumericProofStatus::Declined { reason: detail.clone() },
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::OutOfProvedRangeOrNonDyadic => (
                    SpaceOptDeclineCategory::OutOfProvedRangeOrNonDyadic,
                    SpaceOptNumericProofStatus::Declined { reason: detail.clone() },
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::UnsupportedExpression => (
                    SpaceOptDeclineCategory::UnsupportedFloatExpression,
                    SpaceOptNumericProofStatus::NotEvaluated,
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::SafetyNotAdmitted => (
                    SpaceOptDeclineCategory::UnprovenTrap,
                    SpaceOptNumericProofStatus::NotEvaluated,
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::ScratchBudgetExceeded { required_bytes, budget_bytes } => (
                    SpaceOptDeclineCategory::ScratchBudgetExceeded,
                    SpaceOptNumericProofStatus::Proven {
                        cell_width: "i64",
                        accumulator_width: "f64",
                        requires_runtime_preflight: false,
                    },
                    SpaceOptCostStatus::ScratchBudgetExceeded {
                        required_bytes: *required_bytes,
                        budget_bytes: *budget_bytes,
                    },
                    Some(*required_bytes),
                ),
                FloatHostPlanDecline::BelowSplitThreshold => (
                    SpaceOptDeclineCategory::BelowSplitThreshold,
                    SpaceOptNumericProofStatus::NotEvaluated,
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
                FloatHostPlanDecline::LoweringFailed => (
                    SpaceOptDeclineCategory::LoweringPreconditionFailed,
                    SpaceOptNumericProofStatus::NotEvaluated,
                    SpaceOptCostStatus::NotEvaluated,
                    None,
                ),
            };
            SpaceOptPlanInspection {
                owner_function: owner_function.to_owned(),
                reduction_hir_id: expr.id,
                span: expr.span,
                operator: header.operator.clone(),
                space_name: header.space_name.clone(),
                rank: header.rank,
                extents: header.extents.clone(),
                capacity: header.capacity,
                capacity_text: header.capacity_text.clone(),
                free_axis_indices,
                free_axis_names,
                dependencies_evaluated: true,
                captured_input_count,
                algebraic_legality: SpaceOptAlgebraicStatus::Declined {
                    category,
                    blocking_expr_kind: None,
                    blocking_span: None,
                },
                numeric_proof,
                estimated_bytes,
                budget_bytes: config.max_scratch_bytes,
                cost_decision,
                split_depth: None,
                selected_route: SpaceOptRouteKind::Direct,
                decline_category: Some(category),
                decline_detail: Some(detail),
                pending_runtime_guards: Vec::new(),
                runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
            }
        }
    }
}

fn resolve_dynamic_row_extent<'a>(
    builder: &FunctionBuilder<'_>,
    candidate: &super::control::reduction::space_opt::SpaceExtremumCandidate,
    plan: &RowFactorPlan,
    safety: &super::control::reduction::space_opt::SpaceSafetyReport,
    facts: &SafetyInputFacts,
    body: Option<&'a HirBlock>,
    source_expr_id: HirId,
) -> (Option<&'a HirExpression>, Option<u64>, Option<String>) {
    let Some(body_block) = body else {
        return (None, None, Some("missing reduction body for dynamic row extent".to_owned()));
    };
    let Some(dyn_expr) = find_expr_in_block(body_block, source_expr_id) else {
        return (None, None, Some("dynamic row extent expression not found in body".to_owned()));
    };
    let mut forbidden = FxHashSet::default();
    forbidden.insert(candidate.binders.point_binding);
    forbidden.insert(plan.row_var);
    for coord_id in candidate.binders.coordinate_bindings.iter().flatten() {
        forbidden.insert(*coord_id);
    }
    for axis_bind in &candidate.binders.destructured_axes {
        forbidden.insert(axis_bind.local_def_id);
    }
    collect_body_local_defs(body_block, &mut forbidden);
    if expr_references_any_def(dyn_expr, &forbidden)
        || !builder.validate_dynamic_row_extent_readonly(dyn_expr, source_expr_id)
    {
        return (
            Some(dyn_expr),
            None,
            Some("dynamic row extent depends on loop-bound or unsupported expression".to_owned()),
        );
    }
    let Some(max_rows) = infer_dynamic_max_rows(plan, safety, facts, builder.types, dyn_expr) else {
        return (
            Some(dyn_expr),
            None,
            Some("dynamic row extent has no static upper bound from container extents".to_owned()),
        );
    };
    (Some(dyn_expr), Some(max_rows), None)
}

#[allow(clippy::too_many_arguments)]
fn work_decline_inspection(
    owner_function: &str,
    reduction_expr_id: HirId,
    span: Span,
    header: SpaceHeaderFacts,
    free_axis_indices: Vec<usize>,
    free_axis_names: Vec<String>,
    captured_input_count: usize,
    algebraic_legality: SpaceOptAlgebraicStatus,
    numeric_proof: SpaceOptNumericProofStatus,
    estimated_bytes: Option<u64>,
    budget_bytes: u64,
    reason: &HostPlanDeclineReason,
) -> SpaceOptPlanInspection {
    let (category, cost_decision, detail) = match reason {
        HostPlanDeclineReason::Uneconomic { direct_work, factored_work } => (
            SpaceOptDeclineCategory::Uneconomic,
            SpaceOptCostStatus::Uneconomic { direct_work: *direct_work, factored_work: *factored_work },
            format!("factored work ({factored_work}) did not beat direct work ({direct_work}) by 25% margin"),
        ),
        HostPlanDeclineReason::UnknownDynamicCost => (
            SpaceOptDeclineCategory::UnknownDynamicCost,
            SpaceOptCostStatus::UnknownDynamicCost,
            "dynamic row extent cost is unknown at compile time".to_owned(),
        ),
        HostPlanDeclineReason::CostOverflow => (
            SpaceOptDeclineCategory::CostOverflow,
            SpaceOptCostStatus::CostOverflow,
            "work or scratch cost calculation overflowed u64".to_owned(),
        ),
        HostPlanDeclineReason::EmptyDomain => (
            SpaceOptDeclineCategory::EmptyDomain,
            SpaceOptCostStatus::NotEvaluated,
            "admitted domain is empty".to_owned(),
        ),
        HostPlanDeclineReason::ScratchBudgetExceeded { required_bytes, budget_bytes: b } => (
            SpaceOptDeclineCategory::ScratchBudgetExceeded,
            SpaceOptCostStatus::ScratchBudgetExceeded { required_bytes: *required_bytes, budget_bytes: *b },
            format!("required scratch {required_bytes} bytes exceeds budget {b} bytes"),
        ),
        _ => (
            SpaceOptDeclineCategory::LoweringPreconditionFailed,
            SpaceOptCostStatus::NotEvaluated,
            "work estimation precondition failed".to_owned(),
        ),
    };
    SpaceOptPlanInspection {
        owner_function: owner_function.to_owned(),
        reduction_hir_id: reduction_expr_id,
        span,
        operator: header.operator,
        space_name: header.space_name,
        rank: header.rank,
        extents: header.extents,
        capacity: header.capacity,
        capacity_text: header.capacity_text,
        free_axis_indices,
        free_axis_names,
        dependencies_evaluated: true,
        captured_input_count,
        algebraic_legality,
        numeric_proof,
        estimated_bytes,
        budget_bytes,
        cost_decision,
        split_depth: None,
        selected_route: SpaceOptRouteKind::Direct,
        decline_category: Some(category),
        decline_detail: Some(detail),
        pending_runtime_guards: Vec::new(),
        runtime_selectivity: RUNTIME_SELECTIVITY_UNMEASURED,
    }
}

fn compute_logical_cell_count(extents: &[u64], unary: &[usize], pairs: &[(usize, usize)]) -> u64 {
    let mut cells = 1u64;
    for &ax in unary {
        if let Some(&ext) = extents.get(ax) {
            cells = cells.saturating_add(ext);
        }
    }
    for &(l, r) in pairs {
        if let (Some(&le), Some(&re)) = (extents.get(l), extents.get(r)) {
            cells = cells.saturating_add(le.saturating_mul(re));
        }
    }
    cells
}

const fn width_label(width: ProvenIntWidth) -> &'static str {
    match width {
        ProvenIntWidth::I32 => "i32",
        ProvenIntWidth::I64 => "i64",
        ProvenIntWidth::I128 => "i128",
    }
}

fn classify_safety_legality(legality: &ReuseLegality) -> (SpaceOptDeclineCategory, Option<HirId>, String) {
    match legality {
        ReuseLegality::Declined { failing_expr, reason } => match reason {
            SafetyDeclineReason::PotentialDivisionOrModByZero => (
                SpaceOptDeclineCategory::UnprovenTrap,
                *failing_expr,
                "potential division or modulo by zero".to_owned(),
            ),
            SafetyDeclineReason::PotentialArithmeticOverflow => (
                SpaceOptDeclineCategory::UnprovenTrap,
                *failing_expr,
                "potential arithmetic overflow".to_owned(),
            ),
            SafetyDeclineReason::PotentialNullDeref => (
                SpaceOptDeclineCategory::UnprovenTrap,
                *failing_expr,
                "potential null dereference".to_owned(),
            ),
            SafetyDeclineReason::UnprovenIndexBounds => (
                SpaceOptDeclineCategory::UnprovenTrap,
                *failing_expr,
                "unproven index bounds".to_owned(),
            ),
            SafetyDeclineReason::EffectfulOperation => (
                SpaceOptDeclineCategory::UnsafeEffectsOrMutation,
                *failing_expr,
                "effectful operation in reduction body".to_owned(),
            ),
            SafetyDeclineReason::MutableOrAliasedInput(def_id) => (
                SpaceOptDeclineCategory::UnsafeEffectsOrMutation,
                *failing_expr,
                format!("mutable or aliased captured input def#{}", def_id.0),
            ),
            SafetyDeclineReason::OpaqueOrUnprovenCall(callee) => (
                SpaceOptDeclineCategory::NonFactorizableExpression,
                *failing_expr,
                match callee {
                    Some(id) => format!("opaque or unproven helper call def#{}", id.0),
                    None => "opaque or unproven call".to_owned(),
                },
            ),
            SafetyDeclineReason::MaskedTrapRequiresGuard => (
                SpaceOptDeclineCategory::UnprovenTrap,
                *failing_expr,
                "trap guarded only by domain mask; cannot speculate over holes".to_owned(),
            ),
            SafetyDeclineReason::DependencyUnavailable(dep) => (
                SpaceOptDeclineCategory::NonFactorizableExpression,
                *failing_expr,
                format_dependency_decline(dep),
            ),
            SafetyDeclineReason::UnsupportedExpression => (
                SpaceOptDeclineCategory::NonFactorizableExpression,
                *failing_expr,
                "unsupported expression in safety analysis".to_owned(),
            ),
        },
        ReuseLegality::GuardedByMaskOnly { guarded_exprs } => (
            SpaceOptDeclineCategory::UnprovenTrap,
            guarded_exprs.first().copied(),
            "trap guarded only by domain mask; cannot speculate over holes".to_owned(),
        ),
        ReuseLegality::SpeculatableUnconditionally => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            None,
            "unexpected safety decline".to_owned(),
        ),
    }
}

fn classify_normalize_decline(decline: &NormalizeDecline) -> (SpaceOptDeclineCategory, Option<HirId>, String) {
    match decline {
        NormalizeDecline::DegreeExceeded { expr_id, lhs_degree, rhs_degree } => (
            SpaceOptDeclineCategory::UnsupportedHigherOrderProduct,
            Some(*expr_id),
            format!("polynomial degree > 2 ({lhs_degree} + {rhs_degree})"),
        ),
        NormalizeDecline::SafetyNotAdmitted(reason) => (
            SpaceOptDeclineCategory::UnprovenTrap,
            None,
            format!("safety not admitted: {reason:?}"),
        ),
        NormalizeDecline::FloatingPointNotAdmitted(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "floating-point expression not admitted by exact integer normalizer".to_owned(),
        ),
        NormalizeDecline::UnsafeConversionBoundary(expr_id) => (
            SpaceOptDeclineCategory::UnprovenTrap,
            Some(*expr_id),
            "unsafe conversion boundary in reduction expression".to_owned(),
        ),
        NormalizeDecline::UnsupportedOperation(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "non-quadratic or unsupported operation in reduction expression".to_owned(),
        ),
        NormalizeDecline::CoefficientOverflow(expr_id) => (
            SpaceOptDeclineCategory::CostOverflow,
            Some(*expr_id),
            "quadratic coefficient overflowed i128".to_owned(),
        ),
        NormalizeDecline::BudgetExceeded { expr_id, kind } => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            format!("normalization budget exceeded ({kind:?})"),
        ),
        NormalizeDecline::MissingReturnTerm => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            None,
            "reduction body has no return term".to_owned(),
        ),
        NormalizeDecline::UnresolvedSpaceDomain => (
            SpaceOptDeclineCategory::UnsupportedCandidate,
            None,
            "unresolved space domain".to_owned(),
        ),
    }
}

fn classify_row_factor_decline(decline: &RowFactorDecline) -> (SpaceOptDeclineCategory, Option<HirId>, String) {
    match decline {
        RowFactorDecline::DegreeExceeded(expr_id) => (
            SpaceOptDeclineCategory::UnsupportedHigherOrderProduct,
            Some(*expr_id),
            "row-sum residual degree > 2".to_owned(),
        ),
        RowFactorDecline::SafetyNotAdmitted(reason) => (
            SpaceOptDeclineCategory::UnprovenTrap,
            None,
            format!("row-sum safety not admitted: {reason:?}"),
        ),
        RowFactorDecline::DependencyDeclined(dep) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            None,
            format_dependency_decline(dep),
        ),
        RowFactorDecline::UnsupportedReductionForm(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "unsupported inner row-sum reduction form".to_owned(),
        ),
        RowFactorDecline::MultiAxisReadNotAdmitted { expr_id, axes } => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            format!("tensor read depends on multiple space axes ({})", axes.len()),
        ),
        RowFactorDecline::MissingRowIndex(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "tensor read missing bound row index".to_owned(),
        ),
        RowFactorDecline::NonAxisInvariantWeight(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "row weight depends on space axes".to_owned(),
        ),
        RowFactorDecline::UnsafeConversionOrType(expr_id) => (
            SpaceOptDeclineCategory::UnprovenTrap,
            Some(*expr_id),
            "unsafe conversion or type in row-sum residual".to_owned(),
        ),
        RowFactorDecline::CoefficientOverflow(expr_id) => (
            SpaceOptDeclineCategory::CostOverflow,
            Some(*expr_id),
            "row-sum coefficient overflowed i128".to_owned(),
        ),
        RowFactorDecline::BudgetExceeded(kind) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            None,
            format!("row-factor extraction budget exceeded ({kind:?})"),
        ),
        RowFactorDecline::UnsupportedOperation(expr_id) => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            Some(*expr_id),
            "unsupported operation in row-sum expression".to_owned(),
        ),
        RowFactorDecline::MissingReturnTerm => (
            SpaceOptDeclineCategory::NonFactorizableExpression,
            None,
            "row-sum reduction missing return term".to_owned(),
        ),
    }
}

fn resolve_blocking_expr(
    unit: AnalyzedModuleApplicationView<'_>,
    imported_space_methods: &FxHashMap<DefId, ImportedSpaceMethod>,
    body: Option<&HirBlock>,
    filter: Option<&HirExpression>,
    failing_id: Option<HirId>,
    context_note: &str,
) -> (Option<String>, Option<Span>) {
    let Some(target) = failing_id else {
        return (None, None);
    };
    let mut finder = ExprDetailsByIdFinder { target, context_note, found: None };
    if let Some(b) = body {
        finder.visit_block(b);
    }
    if finder.found.is_none()
        && let Some(f) = filter
    {
        finder.visit_expr(f);
    }
    if finder.found.is_none() {
        finder.visit_program(unit.hir);
    }
    if finder.found.is_none() {
        for imported in imported_space_methods.values() {
            finder.visit_space_method(&imported.method);
            if finder.found.is_some() {
                break;
            }
        }
    }
    match finder.found {
        Some((kind, span)) => (Some(kind), Some(span)),
        None => (None, None),
    }
}

struct ExprDetailsByIdFinder<'a> {
    target: HirId,
    context_note: &'a str,
    found: Option<(String, Span)>,
}

impl HirVisitor for ExprDetailsByIdFinder<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found.is_some() {
            return;
        }
        if expr.id == self.target {
            self.found = Some((describe_expr_kind(expr, self.context_note), expr.span));
            return;
        }
        walk_expr(self, expr);
    }
}

fn describe_expr_kind(expr: &HirExpression, context_note: &str) -> String {
    let base = match &expr.kind {
        HirExpressionKind::Binary(op, _, _) => match op {
            HirBinOp::Add => "binary-add",
            HirBinOp::Sub => "binary-sub",
            HirBinOp::Mul => "binary-mul",
            HirBinOp::Div => "binary-div",
            HirBinOp::TrueDiv => "binary-truediv",
            HirBinOp::Mod => "binary-mod",
            _ => "binary-op",
        },
        HirExpressionKind::Unary(op, _) => match op {
            HirUnOp::Neg => "unary-neg",
            HirUnOp::Not => "unary-not",
            HirUnOp::BitNot => "unary-bitnot",
        },
        HirExpressionKind::Index(_, _) => "index",
        HirExpressionKind::Call(_, _, _, _) => "call",
        HirExpressionKind::MethodCall { .. } => "method-call",
        HirExpressionKind::Conversion { .. } => "conversion",
        HirExpressionKind::Ascribe { .. } => "ascribe",
        HirExpressionKind::NonNull { .. } | HirExpressionKind::OptionalChain { .. } => "null-deref",
        HirExpressionKind::Reduction { .. } => "reduction",
        HirExpressionKind::If { .. } => "conditional",
        HirExpressionKind::Field(_, _) => "field",
        HirExpressionKind::Path(_) => "path",
        HirExpressionKind::Literal(_) => "literal",
        _ => "expression",
    };
    format!("{base} ({context_note})")
}

fn format_candidate_decline(decline: &SpaceExtremumDecline) -> String {
    match decline {
        SpaceExtremumDecline::NotSpaceSource => "source is not a space".to_owned(),
        SpaceExtremumDecline::MappingSpace => "mapping spaces are not eligible".to_owned(),
        SpaceExtremumDecline::DeviceLowering => "device lowering is not eligible".to_owned(),
        SpaceExtremumDecline::ThreadDirective => "thread directive reductions are not eligible".to_owned(),
        SpaceExtremumDecline::LockstepSource => "lockstep reductions are not eligible".to_owned(),
        SpaceExtremumDecline::GroupedReduction => "grouped reductions are not eligible".to_owned(),
        SpaceExtremumDecline::CarriedReduction => "carried reductions are not eligible".to_owned(),
        SpaceExtremumDecline::UnsupportedOperator(op) => format!("operator `{op:?}` is not an extremum"),
        SpaceExtremumDecline::MutableBinder => "mutable reduction binder is not eligible".to_owned(),
        SpaceExtremumDecline::EffectfulBody => "reduction body has side effects".to_owned(),
        SpaceExtremumDecline::MissingBinding => "reduction missing point binding".to_owned(),
        SpaceExtremumDecline::MissingBody => "reduction missing body".to_owned(),
        SpaceExtremumDecline::MissingTermType => "reduction missing term type".to_owned(),
        SpaceExtremumDecline::MissingResultType => "reduction missing result type".to_owned(),
        SpaceExtremumDecline::UnresolvedConcreteDomain => "space domain is not concrete".to_owned(),
        SpaceExtremumDecline::CapacityExceedsHostIndex => "space capacity exceeds i64".to_owned(),
        SpaceExtremumDecline::UnsupportedBinderConversion => "unsupported binder destructuring".to_owned(),
    }
}

fn format_dependency_decline(decline: &DependencyDecline) -> String {
    match decline {
        DependencyDecline::UnknownCall(Some(def_id)) => format!("unknown call def#{}", def_id.0),
        DependencyDecline::UnknownCall(None) => "unknown call in reduction body".to_owned(),
        DependencyDecline::CyclicCall(def_id) => format!("cyclic helper call def#{}", def_id.0),
        DependencyDecline::EffectfulHelper(def_id) => format!("effectful helper def#{}", def_id.0),
        DependencyDecline::DynamicAlias(def_id) => format!("dynamic alias on def#{}", def_id.0),
        DependencyDecline::UnsupportedExpression => "unsupported expression in dependency tracking".to_owned(),
        DependencyDecline::BudgetExceeded(kind) => format!("dependency budget exceeded ({kind:?})"),
        DependencyDecline::MissingReturnTerm => "missing return term".to_owned(),
        DependencyDecline::UnresolvedSpaceDomain => "unresolved space domain".to_owned(),
    }
}

fn format_range_proof_decline(decline: &RangeProofDecline) -> String {
    match decline {
        RangeProofDecline::SafetyNotAdmitted(reason) => format!("safety not admitted: {reason:?}"),
        RangeProofDecline::NonExactArithmeticPolicy => "non-exact arithmetic policy".to_owned(),
        RangeProofDecline::OriginalStorePolicyWouldChange => "original store policy would change".to_owned(),
        RangeProofDecline::AxisDomainNotBoundedInt(axis) => {
            format!("axis {axis} does not have bounded integer domain")
        }
        RangeProofDecline::IntermediateOverflow128 => "intermediate value overflowed i128".to_owned(),
        RangeProofDecline::TargetWidthExceeded { .. } => "target accumulator width exceeded".to_owned(),
        RangeProofDecline::UnsafeDynamicPreflight(def_id) => {
            format!("unsafe dynamic preflight on def#{}", def_id.0)
        }
        RangeProofDecline::DynamicInputBoundsTooWide { .. } => "dynamic input bounds too wide".to_owned(),
    }
}

fn resolve_space_name(unit: AnalyzedModuleApplicationView<'_>, space_def_id: DefId) -> String {
    if let Some(name) = unit.hir.items.iter().find_map(|item| match &item.kind {
        HirItemKind::Space(space) if item.def_id == space_def_id => Some(unit.interner.resolve(space.name).to_owned()),
        _ => None,
    }) {
        return name;
    }

    if let Some(surface) = unit
        .resolver
        .imported_space_surfaces()
        .into_iter()
        .find(|surface| surface.space_def_id == space_def_id)
    {
        return unit.interner.resolve(surface.canonical_name).to_owned();
    }

    if let Some(symbol) = unit.resolver.get_symbol(space_def_id) {
        return unit.interner.resolve(symbol.name).to_owned();
    }

    format!("space#{}", space_def_id.0)
}
