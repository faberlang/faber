//! Integration hook connecting `kir_grid_units` to staged device space optimization.

use super::SpaceOptDispatchSpec;
use super::plan::{
    SpaceOptDeviceBudgetConfig, SpaceOptDeviceRoute, SpaceOptDeviceRoutePreference,
    plan_device_space_opt_route,
};
use super::program::{MAX_SINGLE_PROGRAM_TILES, build_bounded_single_program};
use radix_kir::ir::Constant;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Target};
use radix_kir_lower::grid_recipe::{GridOperands, OutOperand};
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::recipes::buffer_name;
use radix_kir_lower::space_opt_dense::{
    SpaceOptDenseConfig, SpaceOptDenseMembership, build_dense_space_fold,
};
use radix_kir_lower::space_opt_prep::{SpaceOptPrepConfig, SpaceOptPrepSource};
use radix_kir_lower::{CollectionKernelPlan, KernelEmission, KernelUnit, LowerError};
use radix_mir::{
    MirDeviceMembership, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirFilumForm,
    MirFunction, MirIntrinsic, MirKernelResourceAccess, MirKernelResourceKind, MirLocalId,
    MirOperand, MirPlaceBase, MirReduceOp, MirStatementKind, MirValidationContext,
};
use std::collections::BTreeMap;

fn extract_mir_factor_plan(
    emission: &KernelEmission,
) -> Option<(&MirDeviceSpaceFactorPlan, &[MirOperand], bool)> {
    for block in &emission.function.blocks {
        for stmt in &block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                && let MirIntrinsic::ThreadReduce(reduce) = &call.intrinsic
                && reduce.form == MirFilumForm::Grid
                && reduce.group.is_none()
                && let Some(domain) = &reduce.virtual_domain
                && let Some(plan) = &domain.integer_factor_plan
            {
                return Some((plan, &call.args, domain.has_fallback));
            }
        }
    }
    None
}

fn operand_local_id(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => Some(local),
            MirPlaceBase::Temp(_) => None,
        },
        _ => None,
    }
}

fn map_plan_capture_names(
    plan: &MirDeviceSpaceFactorPlan,
    call_args: &[MirOperand],
    has_fallback: bool,
    emission: &KernelEmission,
) -> Option<Vec<String>> {
    if plan.captures.is_empty() {
        return Some(Vec::new());
    }
    let prefix = usize::from(has_fallback);
    let mut names = Vec::with_capacity(plan.captures.len());
    for cap in &plan.captures {
        let arg_idx = prefix.checked_add(usize::try_from(cap.term_capture_index).ok()?)?;
        let operand = call_args.get(arg_idx)?;
        let local = operand_local_id(operand)?;
        let resource = std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .find(|res| {
                res.source_local == Some(local)
                    && res.kind == MirKernelResourceKind::StorageBuffer
                    && res.class_origin.is_none()
                    && res.access == MirKernelResourceAccess::Read
            })?;
        names.push(buffer_name(resource.binding));
    }
    Some(names)
}

/// Inspect a virtual-space `GridReduce` unit and, when it carries an eligible
/// `MirDeviceSpaceFactorPlan`, plan and emit a staged KIR program (`BoundedTiled`
/// or `DenseFactored`) under `budget`.
///
/// Returns `None` when the unit is not a factor-planned virtual extrema reduction,
/// has incompatible bindings, or declines to `OrdinaryDevice` under `budget`,
/// allowing `kir_grid_units` to proceed verbatim on the same requested device.
#[allow(clippy::too_many_arguments)]
pub fn try_lower_virtual_space_opt_programs(
    entry: &str,
    unit: &KernelUnit,
    emission: &KernelEmission,
    _functions: &[MirFunction],
    _context: &MirValidationContext<'_>,
    operands: &GridOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
    budget: &SpaceOptDeviceBudgetConfig,
) -> Option<Result<Vec<Program>, LowerError>> {
    if !matches!(unit.plan, CollectionKernelPlan::GridReduce { .. }) {
        return None;
    }
    if operands.group.is_some()
        || operands.out_index != OutOperand::Const(0)
        || operands.value != ReduceValue::Number
        || !operands.preconditions.is_empty()
    {
        return None;
    }
    let virtual_domain = operands.virtual_domain.as_ref()?;
    let (plan, call_args, has_fallback) = extract_mir_factor_plan(emission)?;
    if plan.ordered_extents != virtual_domain.extents {
        return None;
    }
    let op_matches = matches!(
        (plan.op, operands.op),
        (MirDeviceSpaceExtremumOp::Min, MirReduceOp::Min)
            | (MirDeviceSpaceExtremumOp::Max, MirReduceOp::Max)
            | (MirDeviceSpaceExtremumOp::ArgMin, MirReduceOp::ArgMin)
            | (MirDeviceSpaceExtremumOp::ArgMax, MirReduceOp::ArgMax)
    );
    if !op_matches {
        return None;
    }
    let capture_names = map_plan_capture_names(plan, call_args, has_fallback, emission)?;
    let output_elem = elems.get(&operands.output).copied()?;
    let output_name = buffer_name(operands.output);

    let fallback = match &virtual_domain.fallback {
        Some(Constant::Int { value, .. }) => Some(i64::try_from(*value).ok()?),
        Some(_) => return None,
        None => None,
    };

    let membership = match plan.membership {
        MirDeviceMembership::Unconstrained => None,
        MirDeviceMembership::PredicateHelper { .. } => {
            let pred = virtual_domain.membership.as_ref()?;
            Some(SpaceOptDenseMembership {
                coords: virtual_domain.term.coords.clone(),
                block: pred.block.clone(),
                value: pred.value.clone(),
                captures: pred.captures.clone(),
            })
        }
    };

    let mut spec = SpaceOptDispatchSpec::new(
        entry,
        SpaceOptPrepSource::FromMirPlan {
            plan: plan.clone(),
            capture_names,
        },
        output_name,
        output_elem,
    );
    spec.output_policy = operands.output_policy;
    spec.arg_coords = operands.arg_coords;
    spec.result_presence_name = virtual_domain.result_presence.clone();
    spec.fallback = fallback;
    spec.membership = membership;
    spec.tier = tier;
    spec.determinism = determinism;

    let route = plan_device_space_opt_route(&spec, target, budget).ok()?;
    match route {
        SpaceOptDeviceRoute::BoundedTiled(tile_plan) => {
            if tile_plan.num_bounded_tiles <= MAX_SINGLE_PROGRAM_TILES {
                if let Ok(program) = build_bounded_single_program(&spec, &tile_plan, target, budget)
                {
                    return Some(Ok(vec![program]));
                }
            }
            let mut dense_budget = budget.clone();
            dense_budget.route_preference = SpaceOptDeviceRoutePreference::ForceDense;
            let dense_route = plan_device_space_opt_route(&spec, target, &dense_budget).ok()?;
            match dense_route {
                SpaceOptDeviceRoute::DenseFactored(summary) => {
                    lower_dense_from_spec(&spec, summary.budget_bytes, budget, target)
                }
                _ => None,
            }
        }
        SpaceOptDeviceRoute::DenseFactored(summary) => {
            lower_dense_from_spec(&spec, summary.budget_bytes, budget, target)
        }
        SpaceOptDeviceRoute::OrdinaryDevice { .. } => None,
    }
}

fn lower_dense_from_spec(
    spec: &SpaceOptDispatchSpec,
    budget_bytes: u64,
    budget: &SpaceOptDeviceBudgetConfig,
    target: &Target,
) -> Option<Result<Vec<Program>, LowerError>> {
    let mut prep_cfg = SpaceOptPrepConfig::new(
        &spec.program_name,
        spec.prep_source.plan().scratch.max_scratch_bytes,
    );
    prep_cfg.tier = spec.tier;
    prep_cfg.determinism = spec.determinism;
    prep_cfg.workgroup_x_override = budget.workgroup_x_override;

    let mut dense_cfg = SpaceOptDenseConfig::new(
        spec.prep_source.clone(),
        prep_cfg,
        &spec.output_name,
        spec.output_elem,
        budget_bytes,
    );
    dense_cfg.output_policy = spec.output_policy;
    dense_cfg.arg_coords = spec.arg_coords;
    dense_cfg.result_presence_name = spec.result_presence_name.clone();
    dense_cfg.fallback = spec.fallback;
    dense_cfg.membership = spec.membership.clone();
    dense_cfg.workgroup_x_override = budget.workgroup_x_override;
    dense_cfg.max_workgroups = budget.max_workgroups;

    build_dense_space_fold(&dense_cfg, target)
        .ok()
        .map(|(program, _)| Ok(vec![program]))
}
