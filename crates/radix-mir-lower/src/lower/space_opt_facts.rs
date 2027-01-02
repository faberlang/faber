//! Deterministic, zero-persisted-state recomputation of space-extremum optimizer facts.
//!
//! Recomputes [`SpaceOptUnitFact`] records directly from a verified
//! [`AnalyzedModuleApplicationView`] without mutating the analyzed module, persisting optimizer
//! state into portable HIR/FHIR artifacts, or emitting MIR.

pub use super::control::reduction::space_opt::{
    DependencyBudget, DependencyBudgetKind, DependencyDecline, SpaceExtremumDecline, SpaceExtremumOp,
};
use super::{
    BodyDeclarationTables, CliLoweringContext, DiagnosticSymbols, FunctionBuilder, KernelLowering, LoweringContextMaps,
    ShapeLoweringFacts, SpaceLoweringDescriptor, TensorEdgeLoweringContext, device_role_for_function,
};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind};
use radix_lexer::Symbol;
use radix_mir::{MirDeviceRole, MirFunctionId};
use radix_semantic_facts::analyzed_application::AnalyzedModuleApplicationView;
use radix_types::DensePosition;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Upper bound on rectangular dense capacity for materializing exact membership masks in facts.
const MAX_FACT_MASK_CAPACITY: u128 = 4096;

/// Outcome of classifying one reduction expression for whole-space extremum optimization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceOptFactOutcome {
    /// Reduction was admitted as a whole-space extremum candidate with pure trackable dependencies.
    Admitted {
        op: SpaceExtremumOp,
        space_def_id: DefId,
        space_name: String,
        extents: Vec<u64>,
        axis_names: Vec<String>,
        capacity: u128,
        is_unconstrained: bool,
        is_constantly_false: bool,
        membership_mask: Option<Vec<bool>>,
        free_axis_indices: BTreeSet<usize>,
        free_axis_names: Vec<String>,
        captured_input_count: usize,
    },
    /// Reduction was declined at candidate discovery before dependency tracking.
    CandidateDeclined(SpaceExtremumDecline),
    /// Candidate was admitted, then declined during pure axis-dependency analysis.
    DependencyDeclined {
        space_def_id: DefId,
        decline: DependencyDecline,
    },
}

/// Read-only optimizer fact recomputed for one reduction expression in an analyzed module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceOptUnitFact {
    /// Resolved owning function name, or `"main"` for the module entry block.
    pub owner_function: String,
    /// HIR node identity of the reduction expression within the unit.
    pub reduction_hir_id: HirId,
    /// Recomputed candidate/dependency outcome.
    pub outcome: SpaceOptFactOutcome,
}

/// Recompute deterministic space-extremum optimizer facts for every reduction in `unit`.
///
/// Purely read-only: never emits MIR, mutates `unit`, or reads/writes persisted optimizer state.
pub fn collect_unit_space_opt_facts(unit: AnalyzedModuleApplicationView<'_>) -> Vec<SpaceOptUnitFact> {
    let maps = LoweringContextMaps::collect(unit);
    let context = maps.builder_context(
        unit.interner,
        Symbol(0),
        DiagnosticSymbols::empty(),
        Arc::new(BodyDeclarationTables::default()),
        Arc::new(ShapeLoweringFacts::default()),
        TensorEdgeLoweringContext::default(),
        CliLoweringContext::default(),
        KernelLowering::Device,
    );

    let mut facts = Vec::new();

    for item in &unit.hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some(body) = func.body.as_ref() else {
            continue;
        };
        let owner_function = unit.interner.resolve(func.name);
        let device_role = device_role_for_function(func);
        collect_block_facts(unit, &context, device_role, owner_function, body, &mut facts);
    }

    if let Some(entry) = unit.hir.entry.as_ref() {
        collect_block_facts(unit, &context, None, "main", entry, &mut facts);
    }

    facts
}

fn collect_block_facts<'a>(
    unit: AnalyzedModuleApplicationView<'a>,
    context: &super::FunctionBuilderContext<'a>,
    device_role: Option<MirDeviceRole>,
    owner_function: &str,
    body: &HirBlock,
    facts: &mut Vec<SpaceOptUnitFact>,
) {
    let builder = FunctionBuilder::for_function(unit.types, None, context.clone(), MirFunctionId(0), device_role, None);
    let mut visitor = ReductionFactCollector { unit, builder: &builder, owner_function, facts };
    visitor.visit_block(body);
}

struct ReductionFactCollector<'a, 'b> {
    unit: AnalyzedModuleApplicationView<'a>,
    builder: &'b FunctionBuilder<'a>,
    owner_function: &'b str,
    facts: &'b mut Vec<SpaceOptUnitFact>,
}

impl HirVisitor for ReductionFactCollector<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Reduction { .. } = &expr.kind {
            self.facts
                .push(analyze_reduction_expr(self.unit, self.builder, self.owner_function, expr));
        }
        walk_expr(self, expr);
    }
}

fn analyze_reduction_expr(
    unit: AnalyzedModuleApplicationView<'_>,
    builder: &FunctionBuilder<'_>,
    owner_function: &str,
    expr: &HirExpression,
) -> SpaceOptUnitFact {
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
        return SpaceOptUnitFact {
            owner_function: owner_function.to_owned(),
            reduction_hir_id: expr.id,
            outcome: SpaceOptFactOutcome::CandidateDeclined(SpaceExtremumDecline::NotSpaceSource),
        };
    };

    let conversion =
        (!prelude.is_empty() || raw_binding.is_some()).then_some((prelude.as_slice(), raw_binding.as_ref()));
    let reduction = super::control::reduction::ReductionExpr {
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

    let outcome = match builder.discover_space_extremum_candidate(reduction) {
        Err(decline) => SpaceOptFactOutcome::CandidateDeclined(decline),
        Ok(candidate) => {
            match builder.analyze_space_extremum_dependencies(&candidate, reduction, DependencyBudget::default()) {
                Err(decline) => {
                    SpaceOptFactOutcome::DependencyDeclined { space_def_id: candidate.space_def_id, decline }
                }
                Ok(deps) => build_admitted_outcome(unit, &candidate, deps),
            }
        }
    };

    SpaceOptUnitFact { owner_function: owner_function.to_owned(), reduction_hir_id: expr.id, outcome }
}

fn build_admitted_outcome(
    unit: AnalyzedModuleApplicationView<'_>,
    candidate: &super::control::reduction::space_opt::SpaceExtremumCandidate,
    deps: super::control::reduction::space_opt::SpaceExprDependencies,
) -> SpaceOptFactOutcome {
    let Some(Ok(descriptor)) = SpaceLoweringDescriptor::from_space_def(candidate.space_def_id, unit.types) else {
        return SpaceOptFactOutcome::CandidateDeclined(SpaceExtremumDecline::UnresolvedConcreteDomain);
    };

    let space_name = resolve_space_name(unit, candidate.space_def_id);
    let extents = descriptor.extents().to_vec();
    let axis_names: Vec<String> = descriptor
        .spec
        .axes
        .iter()
        .map(|axis| unit.interner.resolve(axis.name).to_owned())
        .collect();
    let capacity = descriptor.capacity();
    let membership_mask = if capacity <= MAX_FACT_MASK_CAPACITY {
        usize::try_from(capacity).ok().and_then(|count| {
            let mut mask = Vec::with_capacity(count);
            for pos in 0..capacity {
                let decoded = descriptor.decode_dense_position(DensePosition(pos)).ok()?;
                mask.push(decoded.is_member);
            }
            Some(mask)
        })
    } else {
        None
    };

    let mut total_deps = deps.root_deps;
    if let Some(filter_deps) = deps.filter_deps {
        total_deps.merge(&filter_deps);
    }
    let free_axis_indices = total_deps.axes;
    let free_axis_names = free_axis_indices
        .iter()
        .filter_map(|&idx| axis_names.get(idx).cloned())
        .collect();
    let captured_input_count = total_deps.captured_inputs.len();

    SpaceOptFactOutcome::Admitted {
        op: candidate.op,
        space_def_id: candidate.space_def_id,
        space_name,
        extents,
        axis_names,
        capacity,
        is_unconstrained: descriptor.is_unconstrained,
        is_constantly_false: descriptor.is_constantly_false,
        membership_mask,
        free_axis_indices,
        free_axis_names,
        captured_input_count,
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
