//! Call-graph propagation, constant-argument seeding, and custom `limes`
//! callback analysis for `kernel_requirements`.
//!
//! Operates above the per-body walk (`body.rs`): collects direct constant-argument
//! call sites for private kernels, reanalyzes `limes` custom edge-policy callbacks
//! with call-site coordinate bounds, and propagates transitive callee summaries
//! over the local kernel call graph.

use super::body::{KernelSeed, ModuleEnv, analyze_kernel};
use super::range::{
    AbstractRange, DEVICE_INTEGER_MIN, add, constant, contains_shape, symbolic_bounds,
};
use super::report::{
    KernelExtentCondition, KernelRangeExpr, KernelRequirement, KernelRequirementFailure,
    KernelTargetRequirement, KernelValueRange, dedupe, device_target_index,
};
use super::types::{TypeFacts, coordinate_range, integer_slot};
use crate::{ResolvedTensorEdgePolicy, Resolver, SymbolKind, TensorEdgePolicyTable, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirAnnotation, HirArrayElement, HirBinOp, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItemKind, HirModule, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, IndexId};

/// Shared read-only module context threaded through kernel, region, callback,
/// and constant-seeding analysis.
pub(super) struct AnalysisContext<'a, 'hir> {
    pub(super) facts: &'a TypeFacts,
    pub(super) callables: &'a FxHashMap<DefId, (&'hir HirFunction, Span)>,
    pub(super) const_values: &'a FxHashMap<DefId, i128>,
    pub(super) resolver: &'a Resolver,
    pub(super) types: &'a TypeTable,
    pub(super) interner: &'a Interner,
    pub(super) tensor_edge_policies: &'a TensorEdgePolicyTable,
    pub(super) recursive_kernels: &'a FxHashSet<DefId>,
}

impl<'a> AnalysisContext<'a, '_> {
    pub(super) fn module_env(&self) -> ModuleEnv<'a> {
        ModuleEnv {
            types: self.types,
            facts: self.facts,
            interner: self.interner,
            tensor_edge_policies: self.tensor_edge_policies,
            const_values: self.const_values,
            resolver: self.resolver,
        }
    }
}

/// Whether a kernel declaration carries the `publica` launch marker.
pub(super) fn is_public_kernel(annotations: &[HirAnnotation], interner: &Interner) -> bool {
    annotations.iter().any(|annotation| {
        radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
            == Some(radix_syntax::AnnotationFamily::Public)
    })
}

/// The folded integer value of an imported `module.CONST` member, when the
/// exporter folded it.
pub(super) fn imported_int_const(
    resolver: &Resolver,
    object: &HirExpression,
    member: Symbol,
) -> Option<i128> {
    let HirExpressionKind::Path(module) = &object.kind else {
        return None;
    };
    let namespace = resolver
        .get_symbol(*module)
        .filter(|namespace| namespace.kind == SymbolKind::Module)?;
    match resolver.namespace_file_const_value_canonical(namespace.name, member)? {
        crate::file_interface::InterfaceConstValue::Int(value) => Some(*value),
        _ => None,
    }
}

/// Exact integer value recognized for private-kernel argument seeding.
///
/// Handles literals, folded module/imported constants, implicit conversions,
/// negation, and checked `i128` arithmetic. `None` means unsupported input,
/// missing imported data, division by zero, or arithmetic overflow. This
/// helper currently uses Rust's truncating `checked_div`/`checked_rem`, unlike
/// the floor-division transfer used by `binary_range`.
fn kernel_constant_argument(
    expr: &HirExpression,
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Literal(radix_hir::HirLiteral::BigInt(_)) => {
            crate::passes::const_int_value(expr)
        }
        HirExpressionKind::Path(def_id) => const_values.get(def_id).copied(),
        HirExpressionKind::Field(object, member) => imported_int_const(resolver, object, *member),
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } => kernel_constant_argument(source, const_values, resolver),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            kernel_constant_argument(inner, const_values, resolver)?.checked_neg()
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let lhs = kernel_constant_argument(lhs, const_values, resolver)?;
            let rhs = kernel_constant_argument(rhs, const_values, resolver)?;
            match op {
                HirBinOp::Add => lhs.checked_add(rhs),
                HirBinOp::Sub => lhs.checked_sub(rhs),
                HirBinOp::Mul => lhs.checked_mul(rhs),
                HirBinOp::Div => lhs.checked_div(rhs),
                HirBinOp::Mod => lhs.checked_rem(rhs),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Collects the constant integer argument tuple each private kernel callee is
/// reached with, so an inlined callee can be analyzed with concrete parameters.
struct KernelCallCollector<'a, 'hir> {
    /// Every function and method of the module, by definition, so a callee
    /// can be told a kernel from a host callable.
    callables: &'a FxHashMap<DefId, (&'hir HirFunction, Span)>,
    /// The module's folded constants, by definition.
    const_values: &'a FxHashMap<DefId, i128>,
    /// Supplies imported `module.CONST` values.
    resolver: &'a Resolver,
    /// The module's type table, to find integer-typed parameters.
    types: &'a TypeTable,
    /// Per kernel callee, one entry per call site: the constant argument
    /// tuple keyed by parameter definition, or `None` when an integer
    /// parameter received a non-constant argument.
    sites: FxHashMap<DefId, Vec<Option<FxHashMap<DefId, i128>>>>,
}

impl HirVisitor for KernelCallCollector<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, _, args, _) = &expr.kind
            && let HirExpressionKind::Path(callee_def) = &callee.kind
            && let Some((function, _)) = self.callables.get(callee_def)
            && function.is_kernel
        {
            let seed = collect_constant_call_seed(
                function,
                args,
                self.const_values,
                self.resolver,
                self.types,
            );
            self.sites.entry(*callee_def).or_default().push(seed);
        }
        walk_expr(self, expr);
    }
}

/// Extract a complete constant-integer parameter map for one direct kernel call
/// site, or `None` if any integer parameter received a non-constant argument.
fn collect_constant_call_seed(
    function: &HirFunction,
    args: &[radix_hir::HirCallArg],
    const_values: &FxHashMap<DefId, i128>,
    resolver: &Resolver,
    types: &TypeTable,
) -> Option<FxHashMap<DefId, i128>> {
    let mut seed = FxHashMap::default();
    for (position, param) in function.params.iter().enumerate() {
        if integer_slot(param.ty, types).is_none() {
            continue;
        }
        let value = args
            .get(position)
            .and_then(|arg| kernel_constant_argument(&arg.expr, const_values, resolver))?;
        seed.insert(param.def_id, value);
    }
    Some(seed)
}

/// Seed private, nonrecursive helpers from direct path calls in kernel bodies.
///
/// Host bodies and method-call syntax are not scanned for seed tuples. A
/// `publica` marker prevents seeding because host launches are not bounded by
/// the local kernel call sites. Every recognized site must supply constants
/// for all integer parameters; one incomplete site retains the original row.
/// Each distinct complete tuple is reanalyzed, then `merge_seeded_target_report`
/// replaces the original per-target facts. A helper with no recognized sites
/// is unchanged; seeding is a single collection/reanalysis step, not an
/// interprocedural constant-propagation fixed point.
pub(super) fn seed_constant_kernel_arguments(
    ctx: &AnalysisContext<'_, '_>,
    hir: &HirModule,
    private_kernels: &FxHashSet<DefId>,
    kernels: &mut [KernelRequirement],
) {
    let sites = collect_kernel_call_sites(ctx, hir);
    for (callee, callee_sites) in sites {
        if !private_kernels.contains(&callee) || ctx.recursive_kernels.contains(&callee) {
            continue;
        }
        seed_single_callee(ctx, callee, &callee_sites, kernels);
    }
}

fn collect_kernel_call_sites(
    ctx: &AnalysisContext<'_, '_>,
    hir: &HirModule,
) -> FxHashMap<DefId, Vec<Option<FxHashMap<DefId, i128>>>> {
    let mut collector = KernelCallCollector {
        callables: ctx.callables,
        const_values: ctx.const_values,
        resolver: ctx.resolver,
        types: ctx.types,
        sites: FxHashMap::default(),
    };
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if function.is_kernel => {
                collector.visit_function(function);
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if method.func.is_kernel {
                        collector.visit_function(&method.func);
                    }
                }
            }
            _ => {}
        }
    }
    collector.sites
}

fn seed_single_callee(
    ctx: &AnalysisContext<'_, '_>,
    callee: DefId,
    sites: &[Option<FxHashMap<DefId, i128>>],
    kernels: &mut [KernelRequirement],
) {
    // One site with a non-constant integer argument keeps the conservative
    // row: the callee must stay analyzable as if every parameter were unknown.
    if sites.iter().any(Option::is_none) {
        return;
    }
    let mut tuples: Vec<&FxHashMap<DefId, i128>> = Vec::new();
    for tuple in sites.iter().flatten() {
        if !tuples.contains(&tuple) {
            tuples.push(tuple);
        }
    }
    // No integer parameters to seed: the conservative row already says
    // everything a specialization could.
    if tuples.len() == 1 && tuples[0].is_empty() {
        return;
    }
    let Some((function, _)) = ctx.callables.get(&callee).copied() else {
        return;
    };
    let Some(conservative) = kernels
        .iter()
        .find(|kernel| kernel.def_id == callee)
        .cloned()
    else {
        return;
    };
    let seeded_rows: Vec<KernelRequirement> = tuples
        .into_iter()
        .map(|tuple| {
            let mut seeded = analyze_kernel(
                ctx,
                callee,
                function,
                KernelSeed {
                    coordinate_ranges: None,
                    constant_params: Some(tuple),
                },
            );
            analyze_limes_callbacks(ctx, &mut seeded, function);
            seeded
        })
        .collect();
    let Some(row) = kernels.iter_mut().find(|kernel| kernel.def_id == callee) else {
        return;
    };
    merge_callee_seeded_rows(row, &conservative, &seeded_rows);
}

fn merge_callee_seeded_rows(
    row: &mut KernelRequirement,
    conservative: &KernelRequirement,
    seeded_rows: &[KernelRequirement],
) {
    for conservative_report in &conservative.target_reports {
        let seeded_reports: Vec<KernelTargetRequirement> = seeded_rows
            .iter()
            .filter_map(|seeded| {
                seeded
                    .target_reports
                    .iter()
                    .find(|report| report.target == conservative_report.target)
                    .cloned()
            })
            .collect();
        if let Some(target_report) = row
            .target_reports
            .iter_mut()
            .find(|report| report.target == conservative_report.target)
        {
            *target_report = merge_seeded_target_report(conservative_report, &seeded_reports);
        }
    }
}

/// Merge the constant-argument specializations of one private kernel target row.
///
/// Callers must supply rows for the same kernel and target; this is not
/// validated. An empty `seeded` slice returns `conservative` unchanged. With
/// seeds, failures are intersected using `same_seeded_failure`: range-bearing
/// failures match by variant and span even when their payloads differ. The
/// surviving payloads and requirement lists are deduplicated unions in seed
/// order. A blocker found in only some specializations is therefore dropped.
///
/// Target identity, recursion, and the initial callee list come from the
/// conservative row; seeded callees are appended if absent. Admission is
/// recomputed from the intersected failures, independently of the unioned
/// trapping-store facts. The inputs are not mutated.
pub(crate) fn merge_seeded_target_report(
    conservative: &KernelTargetRequirement,
    seeded: &[KernelTargetRequirement],
) -> KernelTargetRequirement {
    if seeded.is_empty() {
        return conservative.clone();
    }
    let failures = dedupe(
        seeded
            .iter()
            .flat_map(|report| report.failures.iter())
            .filter(|failure| {
                seeded.iter().all(|report| {
                    report
                        .failures
                        .iter()
                        .any(|candidate| same_seeded_failure(failure, candidate))
                })
            })
            .cloned()
            .collect(),
    );
    let mut callees = conservative.callees.clone();
    for callee in seeded
        .iter()
        .flat_map(|report| report.callees.iter().copied())
    {
        if !callees.contains(&callee) {
            callees.push(callee);
        }
    }
    KernelTargetRequirement {
        target: conservative.target,
        admitted: failures.is_empty(),
        recursive: conservative.recursive,
        callees,
        widths: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.widths.iter().cloned())
                .collect(),
        ),
        extent_conditions: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.extent_conditions.iter().cloned())
                .collect(),
        ),
        trapping_stores: dedupe(
            seeded
                .iter()
                .flat_map(|report| report.trapping_stores.iter().cloned())
                .collect(),
        ),
        failures,
    }
}

/// Whether two seeded failures describe the same blocker. Range payloads can
/// differ between constant call-site specializations, but the blocker remains
/// real when every specialization exceeds the envelope at the same operation.
fn same_seeded_failure(lhs: &KernelRequirementFailure, rhs: &KernelRequirementFailure) -> bool {
    match (lhs, rhs) {
        (
            KernelRequirementFailure::IntermediateOutOfRange { span: lhs, .. },
            KernelRequirementFailure::IntermediateOutOfRange { span: rhs, .. },
        )
        | (
            KernelRequirementFailure::StoreOutOfRange { span: lhs, .. },
            KernelRequirementFailure::StoreOutOfRange { span: rhs, .. },
        ) => lhs == rhs,
        _ => lhs == rhs,
    }
}

/// Fold the custom `limes` policy callbacks a kernel's body calls into that
/// kernel's own rows: each callback is analyzed with the coordinate ranges
/// its call site's shift expression proves (plus the launch conditions that
/// keep them in the signed coordinate carrier), then unioned into the owner's
/// per-target rows.
pub(super) fn analyze_limes_callbacks(
    ctx: &AnalysisContext<'_, '_>,
    owner: &mut KernelRequirement,
    kernel_function: &HirFunction,
) {
    analyze_limes_callbacks_inner(ctx, owner, kernel_function, &mut FxHashSet::default());
}

/// `analyze_limes_callbacks` with a descent guard: `active_callbacks`
/// holds the callback definitions currently being analyzed, so a callback
/// that reaches a policy already on the stack is recorded as a
/// `RecursiveCall` instead of recursing forever.
fn analyze_limes_callbacks_inner(
    ctx: &AnalysisContext<'_, '_>,
    owner: &mut KernelRequirement,
    kernel_function: &HirFunction,
    active_callbacks: &mut FxHashSet<DefId>,
) {
    let policies = ctx.tensor_edge_policies;
    let mut collector = PolicyCallCollector {
        policies,
        expressions: FxHashMap::default(),
        needed_expressions: policies
            .calls
            .keys()
            .copied()
            .chain(
                policies
                    .limes_contexts
                    .values()
                    .map(|context| context.shift_expression),
            )
            .collect(),
        policy_calls: Vec::new(),
    };
    collector.visit_function(kernel_function);

    for call_id in collector.policy_calls {
        let Some(ResolvedTensorEdgePolicy::Custom {
            remap, transform, ..
        }) = policies.calls.get(&call_id)
        else {
            continue;
        };
        let Some(call_expr) = collector.expressions.get(&call_id) else {
            continue;
        };
        let coordinate_seed = policies.limes_contexts.get(&call_id).and_then(|context| {
            let shifts = collector.expressions.get(&context.shift_expression)?;
            callback_coordinate_ranges(context.source_shape, shifts, ctx.types)
        });
        for callback_def in std::iter::once(*remap).chain(transform.iter().copied()) {
            analyze_single_limes_callback(
                ctx,
                owner,
                callback_def,
                call_expr.span,
                coordinate_seed.as_ref(),
                active_callbacks,
            );
        }
    }
}

fn analyze_single_limes_callback(
    ctx: &AnalysisContext<'_, '_>,
    owner: &mut KernelRequirement,
    callback_def: DefId,
    call_span: Span,
    coordinate_seed: Option<&(Vec<AbstractRange>, Vec<KernelExtentCondition>)>,
    active_callbacks: &mut FxHashSet<DefId>,
) {
    if !active_callbacks.insert(callback_def) {
        add_callback_failure(owner, &KernelRequirementFailure::RecursiveCall);
        return;
    }
    let Some((callback, _)) = ctx.callables.get(&callback_def).copied() else {
        add_callback_failure(
            owner,
            &KernelRequirementFailure::CalleeNotAdmitted {
                callee: callback_def,
            },
        );
        active_callbacks.remove(&callback_def);
        return;
    };
    let coordinates = coordinate_seed.map(|(ranges, _)| ranges.as_slice());
    let mut callback_report = analyze_kernel(
        ctx,
        callback_def,
        callback,
        KernelSeed {
            coordinate_ranges: coordinates,
            constant_params: None,
        },
    );
    if let Some((_, conditions)) = coordinate_seed {
        for report in &mut callback_report.target_reports {
            report.extent_conditions.extend(conditions.iter().cloned());
            report.extent_conditions = dedupe(std::mem::take(&mut report.extent_conditions));
        }
    } else {
        add_callback_failure(
            &mut callback_report,
            &KernelRequirementFailure::UnsupportedIntegerRange { span: call_span },
        );
    }
    analyze_limes_callbacks_inner(ctx, &mut callback_report, callback, active_callbacks);
    merge_callback_report_into_owner(owner, callback_def, &callback_report);
    active_callbacks.remove(&callback_def);
}

fn merge_callback_report_into_owner(
    owner: &mut KernelRequirement,
    callback_def: DefId,
    callback_report: &KernelRequirement,
) {
    for owner_report in &mut owner.target_reports {
        if let Some(callback_target) = callback_report
            .target_reports
            .iter()
            .find(|report| report.target == owner_report.target)
        {
            owner_report
                .widths
                .extend(callback_target.widths.iter().cloned());
            owner_report
                .extent_conditions
                .extend(callback_target.extent_conditions.iter().cloned());
            owner_report
                .trapping_stores
                .extend(callback_target.trapping_stores.iter().cloned());
            owner_report
                .failures
                .extend(callback_target.failures.iter().cloned());
        } else {
            owner_report
                .failures
                .push(KernelRequirementFailure::CalleeNotAdmitted {
                    callee: callback_def,
                });
        }
        owner_report.widths = dedupe(std::mem::take(&mut owner_report.widths));
        owner_report.extent_conditions =
            dedupe(std::mem::take(&mut owner_report.extent_conditions));
        owner_report.trapping_stores = dedupe(std::mem::take(&mut owner_report.trapping_stores));
        owner_report.failures = dedupe(std::mem::take(&mut owner_report.failures));
        owner_report.admitted = owner_report.failures.is_empty();
    }
}

/// Stamp one failure onto every target row of a report and close admission.
fn add_callback_failure(report: &mut KernelRequirement, failure: &KernelRequirementFailure) {
    for target in &mut report.target_reports {
        target.failures.push(failure.clone());
        target.failures = dedupe(std::mem::take(&mut target.failures));
        target.admitted = false;
    }
}

/// The per-axis coordinate ranges a `limes` shift gives the callback's lane
/// binder, plus the launch conditions that keep them inside the signed
/// 32-bit coordinate carrier.
///
/// `None` means the shift cannot seed coordinates at all — a non-literal or
/// rank-mismatched offset list, an offset that provably leaves
/// `[i32::MIN, i32::MAX]`, or a symbolic range with no usable bound — and the
/// caller refuses the call by extent instead.
fn callback_coordinate_ranges(
    shape: IndexId,
    shift_expression: &HirExpression,
    types: &TypeTable,
) -> Option<(Vec<AbstractRange>, Vec<KernelExtentCondition>)> {
    let dimensions = match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Unspecified | IndexExpr::Infer(_) => return None,
        _ => vec![shape],
    };
    let HirExpressionKind::Array(elements) = &shift_expression.kind else {
        return None;
    };
    if elements.len() != dimensions.len() {
        return None;
    }

    let mut ranges = Vec::with_capacity(dimensions.len());
    let mut conditions = Vec::new();
    for (dimension, element) in dimensions.into_iter().zip(elements) {
        let (range, condition) =
            callback_axis_coordinate(dimension, element, shift_expression.span, types)?;
        ranges.push(range);
        if let Some(condition) = condition {
            conditions.push(condition);
        }
    }
    Some((ranges, conditions))
}

fn callback_axis_coordinate(
    dimension: IndexId,
    element: &HirArrayElement,
    span: Span,
    types: &TypeTable,
) -> Option<(AbstractRange, Option<KernelExtentCondition>)> {
    let HirArrayElement::Expr(offset_expr) = element else {
        return None;
    };
    let offset = crate::passes::const_int_value(offset_expr)?;
    let KernelValueRange { minimum, maximum } = coordinate_range(dimension, types).0?;
    let range = KernelValueRange {
        minimum: add(minimum, KernelRangeExpr::Constant(offset)),
        maximum: add(maximum, KernelRangeExpr::Constant(offset)),
    };
    let minimum_bounds = symbolic_bounds(&range.minimum);
    let maximum_bounds = symbolic_bounds(&range.maximum);
    // Provably outside the signed 32-bit carrier on either end: no launch can
    // satisfy it.
    let impossible = minimum_bounds
        .minimum
        .is_some_and(|minimum| minimum > 2_147_483_647)
        || maximum_bounds
            .minimum
            .is_some_and(|maximum| maximum > 2_147_483_647)
        || maximum_bounds
            .maximum
            .is_some_and(|maximum| maximum < DEVICE_INTEGER_MIN);
    if impossible
        || constant(&range.minimum)
            .is_some_and(|min| !(DEVICE_INTEGER_MIN..=2_147_483_647).contains(&min))
    {
        return None;
    }
    // Every symbolic value is already inside the carrier: proven, so no launch
    // condition is needed.
    let fits = minimum_bounds
        .minimum
        .is_some_and(|minimum| minimum >= DEVICE_INTEGER_MIN)
        && maximum_bounds
            .maximum
            .is_some_and(|maximum| maximum <= 2_147_483_647);
    if fits {
        return Some((AbstractRange(Some(range)), None));
    }
    // Unproven but symbolic and still boundable: keep the axis and let the
    // launch carry the condition. A range that names no extent, or whose least
    // possible maximum already leaves the carrier, has nothing a launch could
    // check.
    if !contains_shape(&range)
        || minimum_bounds
            .minimum
            .is_none_or(|minimum| minimum < DEVICE_INTEGER_MIN)
        || maximum_bounds
            .minimum
            .is_none_or(|maximum| maximum > 2_147_483_647)
    {
        return None;
    }
    let condition = KernelExtentCondition {
        span,
        range: range.clone(),
        minimum: DEVICE_INTEGER_MIN,
        maximum: 2_147_483_647,
    };
    Some((AbstractRange(Some(range)), Some(condition)))
}

/// Collects a function's `limes` policy calls together with the HIR of the
/// expressions the policy table names (each call and each shift expression),
/// so the callback analysis can read a shift's exact offset list.
struct PolicyCallCollector<'a> {
    /// The module's resolved policy table.
    policies: &'a TensorEdgePolicyTable,
    /// Cloned HIR of every needed expression, keyed by `HirId`.
    expressions: FxHashMap<HirId, HirExpression>,
    /// The expression identities worth retaining: every policy call and
    /// every `limes` shift expression the table names.
    needed_expressions: FxHashSet<HirId>,
    /// The `HirId` of each policy call seen, in visit order.
    policy_calls: Vec<HirId>,
}

impl HirVisitor for PolicyCallCollector<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.needed_expressions.contains(&expr.id) {
            self.expressions.insert(expr.id, expr.clone());
        }
        if self.policies.calls.contains_key(&expr.id) {
            self.policy_calls.push(expr.id);
        }
        walk_expr(self, expr);
    }
}

/// Propagate summaries over the complete local kernel call graph.
///
/// A snapshot of the pre-propagation rows makes the result independent of
/// kernel iteration order. A DFS computes each kernel's distinct reachable
/// definitions, then copies their widths, conditions, and trapping stores and
/// records `CalleeNotAdmitted` for any refused or missing summary. Conditions
/// retain formal parameter/index IDs; no call-argument substitution occurs.
/// Callback definitions are omitted from `callees`; a missing callback summary
/// is tolerated because call-site callback analysis already contributed facts.
/// An existing callback summary still participates in the snapshot lookup.
pub(super) fn propagate_callee_requirements(
    kernels: &mut [KernelRequirement],
    calls: &FxHashMap<DefId, Vec<DefId>>,
    recursive_kernels: &FxHashSet<DefId>,
    callback_defs: &FxHashSet<DefId>,
) {
    let target_summaries: FxHashMap<(DefId, usize), KernelTargetRequirement> = kernels
        .iter()
        .flat_map(|kernel| {
            kernel.target_reports.iter().filter_map(move |report| {
                device_target_index(report.target)
                    .map(|target| ((kernel.def_id, target), report.clone()))
            })
        })
        .collect();
    let requirements: Vec<(Vec<DefId>, bool)> = kernels
        .iter()
        .map(|kernel| reachable_callees(kernel.def_id, calls, recursive_kernels))
        .collect();

    for (kernel, (reached, reaches_recursion)) in kernels.iter_mut().zip(requirements) {
        for report in &mut kernel.target_reports {
            apply_callee_summaries(
                report,
                &reached,
                reaches_recursion,
                callback_defs,
                &target_summaries,
            );
        }
    }
}

/// The transitive closure of one kernel's callees (a DFS over the call graph),
/// and whether it reaches a kernel on a cycle at any depth.
fn reachable_callees(
    root: DefId,
    calls: &FxHashMap<DefId, Vec<DefId>>,
    recursive_kernels: &FxHashSet<DefId>,
) -> (Vec<DefId>, bool) {
    let mut reached = Vec::new();
    let mut seen = FxHashSet::default();
    let mut stack = calls.get(&root).cloned().unwrap_or_default();
    while let Some(callee) = stack.pop() {
        if !seen.insert(callee) {
            continue;
        }
        reached.push(callee);
        stack.extend(calls.get(&callee).into_iter().flatten().copied());
    }
    let reaches_recursion = reached
        .iter()
        .any(|callee| recursive_kernels.contains(callee));
    (reached, reaches_recursion)
}

fn apply_callee_summaries(
    report: &mut KernelTargetRequirement,
    reached: &[DefId],
    reaches_recursion: bool,
    callback_defs: &FxHashSet<DefId>,
    target_summaries: &FxHashMap<(DefId, usize), KernelTargetRequirement>,
) {
    report.callees = reached
        .iter()
        .filter(|callee| !callback_defs.contains(callee))
        .copied()
        .collect();
    report.recursive |= reaches_recursion;
    if reaches_recursion
        && !report
            .failures
            .contains(&KernelRequirementFailure::RecursiveCall)
    {
        report
            .failures
            .push(KernelRequirementFailure::RecursiveCall);
    }
    let Some(target_index) = device_target_index(report.target) else {
        return;
    };
    for callee in reached {
        if let Some(callee_report) = target_summaries.get(&(*callee, target_index)) {
            report.widths.extend(callee_report.widths.iter().cloned());
            report
                .extent_conditions
                .extend(callee_report.extent_conditions.iter().cloned());
            report
                .trapping_stores
                .extend(callee_report.trapping_stores.iter().cloned());
            if !callee_report.admitted {
                report
                    .failures
                    .push(KernelRequirementFailure::CalleeNotAdmitted { callee: *callee });
            }
        } else if callback_defs.contains(callee) {
            // The callback's context-specific report has already been folded
            // into the owning kernel. Its kernel callees remain in `reached`
            // and are summarized independently.
        } else {
            report
                .failures
                .push(KernelRequirementFailure::CalleeNotAdmitted { callee: *callee });
        }
    }
    report.widths = dedupe(std::mem::take(&mut report.widths));
    report.extent_conditions = dedupe(std::mem::take(&mut report.extent_conditions));
    report.trapping_stores = dedupe(std::mem::take(&mut report.trapping_stores));
    report.failures = dedupe(std::mem::take(&mut report.failures));
    report.admitted = report.failures.is_empty();
}
