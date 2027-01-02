//! Fail-closed pre-emission validation for dense virtual-grid factored folds.

use super::{
    DEFAULT_PARTIAL_ORDINAL_NAME, DEFAULT_PARTIAL_OVERFLOW_NAME, DEFAULT_PARTIAL_SCORE_NAME,
    DEFAULT_PARTIAL_VALID_NAME, SpaceOptDenseConfig, SpaceOptDenseError, SpaceOptDenseMembership,
    width_to_scalar,
};
use crate::grid_reduce::{ArgCoords, TermCapture};
use crate::space_opt_prep::{SpaceOptCaptureBinding, SpaceOptPrepLayout, SpaceOptPrepSource};
use radix_kir::capability::Feature;
use radix_kir::ir::{ArithOp, Block, Constant, Expr, Place, Stmt, StorePolicy, UnaryOp, VarId};
use radix_kir::{ScalarType, Target, TargetKind};
use radix_mir::{
    MirDeviceFactorTerm, MirDeviceIntRange, MirDeviceOutputBinding, MirDeviceSpaceExtremumOp,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(crate) const fn scalar_fits_i64(scalar: ScalarType, val: i64) -> bool {
    match scalar {
        ScalarType::I32 => val >= i32::MIN as i64 && val <= i32::MAX as i64,
        ScalarType::U32 => val >= 0 && val <= u32::MAX as i64,
        ScalarType::I64 => true,
        ScalarType::U64 => val >= 0,
        _ => false,
    }
}

pub(crate) const fn u64_fits_scalar(scalar: ScalarType, val: u64) -> bool {
    match scalar {
        ScalarType::I32 => val <= i32::MAX as u64,
        ScalarType::U32 => val <= u32::MAX as u64,
        ScalarType::I64 => val <= i64::MAX as u64,
        ScalarType::U64 => true,
        _ => false,
    }
}

const fn is_term_scalar_only(term: &MirDeviceFactorTerm) -> bool {
    matches!(
        term,
        MirDeviceFactorTerm::Constant { .. }
            | MirDeviceFactorTerm::AxisLinear { .. }
            | MirDeviceFactorTerm::AxisSquare { .. }
            | MirDeviceFactorTerm::AxisPairProduct { .. }
    )
}

pub(crate) fn is_statically_proven_overflow_free(source: &SpaceOptPrepSource) -> bool {
    match source {
        SpaceOptPrepSource::FromMirPlan { plan, .. } => {
            plan.constant.terms.iter().all(is_term_scalar_only)
                && plan
                    .unary
                    .iter()
                    .all(|u| u.terms.iter().all(is_term_scalar_only))
                && plan
                    .pairs
                    .iter()
                    .all(|p| p.terms.iter().all(is_term_scalar_only))
        }
        SpaceOptPrepSource::RowResiduals { .. } => false,
    }
}

pub(super) fn validate_capacity(extents: &[u64]) -> Result<u64, SpaceOptDenseError> {
    let mut cap = 1u64;
    for &ext in extents {
        if ext == 0 {
            return Err(SpaceOptDenseError::EmptyCapacity);
        }
        cap = cap
            .checked_mul(ext)
            .ok_or(SpaceOptDenseError::CapacityOverflow)?;
    }
    if cap == 0 {
        return Err(SpaceOptDenseError::EmptyCapacity);
    }
    Ok(cap)
}

pub(super) fn validate_workgroup_geometry(
    config: &SpaceOptDenseConfig,
    capacity: u64,
    acc_scalar: ScalarType,
    track_overflow: bool,
    target: &Target,
) -> Result<(u32, u32, u32), SpaceOptDenseError> {
    validate_workgroup_geometry_params(
        config.workgroup_x_override,
        config.max_workgroups,
        capacity,
        acc_scalar,
        track_overflow,
        0,
        target,
    )
}

pub(crate) fn validate_workgroup_geometry_params(
    workgroup_x_override: Option<u32>,
    max_workgroups: u32,
    work_items: u64,
    acc_scalar: ScalarType,
    track_overflow: bool,
    extra_shared_bytes_per_lane: u64,
    target: &Target,
) -> Result<(u32, u32, u32), SpaceOptDenseError> {
    if max_workgroups == 0 {
        return Err(SpaceOptDenseError::InvalidWorkgroups(
            "max_workgroups must be at least 1",
        ));
    }
    let wg_x = match workgroup_x_override {
        Some(wg) => wg,
        None => match target.kind {
            TargetKind::Cranelift => 1,
            _ => 64.min(target.max_workgroup),
        },
    };
    if wg_x == 0 || !wg_x.is_power_of_two() || wg_x > target.max_workgroup {
        return Err(SpaceOptDenseError::InvalidWorkgroups(
            "workgroup_x must be a positive power of two <= target.max_workgroup",
        ));
    }
    if wg_x > 1
        && (!target.supports(Feature::WorkgroupBarrier) || !target.supports(Feature::SharedMemory))
    {
        return Err(SpaceOptDenseError::UnsupportedTarget(
            "workgroup_x > 1 requires SharedMemory and WorkgroupBarrier",
        ));
    }
    if wg_x > 1 {
        let ovf_bytes = if track_overflow { 4u64 } else { 0u64 };
        let per_lane = 4u64
            .checked_add(u64::from(acc_scalar.size_bytes()))
            .and_then(|v| v.checked_add(8))
            .and_then(|v| v.checked_add(ovf_bytes))
            .and_then(|v| v.checked_add(extra_shared_bytes_per_lane))
            .ok_or(SpaceOptDenseError::CapacityOverflow)?;
        let shared_bytes = u64::from(wg_x)
            .checked_mul(per_lane)
            .ok_or(SpaceOptDenseError::CapacityOverflow)?;
        if shared_bytes > target.shared_bytes {
            return Err(SpaceOptDenseError::InvalidWorkgroups(
                "workgroup reduction shared memory exceeds target.shared_bytes",
            ));
        }
    }

    let raw_groups = work_items.div_ceil(u64::from(wg_x));
    let cap_limit = u64::from(max_workgroups)
        .min(u64::from(target.fill.grid_partial_cap))
        .min(target.max_grid[0])
        .max(1);
    let workgroups_u64 = raw_groups.min(cap_limit).max(1);
    let workgroups = u32::try_from(workgroups_u64)
        .map_err(|_| SpaceOptDenseError::InvalidWorkgroups("workgroups count exceeds u32::MAX"))?;
    if u64::from(workgroups) > target.max_grid[0] {
        return Err(SpaceOptDenseError::InvalidWorkgroups(
            "workgroups exceeds target.max_grid[0]",
        ));
    }

    let chunk = work_items.div_ceil(u64::from(workgroups));
    if u64::from(workgroups)
        .checked_mul(chunk)
        .and_then(|end| end.checked_add(u64::from(wg_x)))
        .is_none()
    {
        return Err(SpaceOptDenseError::CapacityOverflow);
    }

    let combine_wg = if wg_x == 1 || workgroups == 1 {
        1
    } else {
        wg_x.min(workgroups.checked_next_power_of_two().unwrap_or(wg_x))
    };

    Ok((wg_x, workgroups, combine_wg))
}

pub(super) fn validate_output_contract(
    config: &SpaceOptDenseConfig,
    capacity: u64,
    extents: &[u64],
    op: MirDeviceSpaceExtremumOp,
    binding: MirDeviceOutputBinding,
    proven_score_range: MirDeviceIntRange,
    proven_overflow_free: bool,
) -> Result<(), SpaceOptDenseError> {
    validate_output_contract_fields(
        &config.output_name,
        config.output_elem,
        config.output_policy,
        config.arg_coords,
        config.result_presence_name.as_deref(),
        config.fallback,
        capacity,
        extents,
        op,
        binding,
        proven_score_range,
        proven_overflow_free,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_output_contract_fields(
    output_name: &str,
    output_elem: ScalarType,
    output_policy: StorePolicy,
    arg_coords: ArgCoords,
    result_presence_name: Option<&str>,
    fallback: Option<i64>,
    capacity: u64,
    extents: &[u64],
    op: MirDeviceSpaceExtremumOp,
    binding: MirDeviceOutputBinding,
    proven_score_range: MirDeviceIntRange,
    proven_overflow_free: bool,
) -> Result<(), SpaceOptDenseError> {
    if output_name.is_empty() {
        return Err(SpaceOptDenseError::NameCollision(
            "output_name cannot be empty",
        ));
    }
    if let Some(presence) = result_presence_name {
        if presence.is_empty() {
            return Err(SpaceOptDenseError::NameCollision(
                "result_presence_name cannot be empty",
            ));
        }
        if presence == output_name {
            return Err(SpaceOptDenseError::NameCollision(
                "result_presence_name collides with output_name",
            ));
        }
    }

    match (op, binding) {
        (
            MirDeviceSpaceExtremumOp::Min | MirDeviceSpaceExtremumOp::Max,
            MirDeviceOutputBinding::ScalarScore {
                output_width,
                has_fallback,
            },
        ) => {
            if arg_coords != ArgCoords::Flat {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "scalar Min/Max requires ArgCoords::Flat",
                ));
            }
            if output_elem != width_to_scalar(output_width) {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "output_elem does not match plan ScalarScore output_width",
                ));
            }
            if proven_overflow_free
                && output_policy == StorePolicy::Plain
                && !output_width.fits_range(proven_score_range)
            {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "proven_score_range exceeds output_elem under Plain StorePolicy",
                ));
            }
            if has_fallback {
                let Some(fb) = fallback else {
                    return Err(SpaceOptDenseError::InvalidOutputBinding(
                        "plan specifies has_fallback = true but config.fallback is None",
                    ));
                };
                if !scalar_fits_i64(output_elem, fb) {
                    return Err(SpaceOptDenseError::InvalidOutputBinding(
                        "fallback literal does not fit output_elem",
                    ));
                }
            } else {
                if fallback.is_some() {
                    return Err(SpaceOptDenseError::InvalidOutputBinding(
                        "config.fallback provided when plan specifies has_fallback = false",
                    ));
                }
                if result_presence_name.is_none() {
                    return Err(SpaceOptDenseError::InvalidOutputBinding(
                        "result_presence_name is required when scalar Min/Max has no fallback",
                    ));
                }
            }
        }
        (
            MirDeviceSpaceExtremumOp::ArgMin | MirDeviceSpaceExtremumOp::ArgMax,
            MirDeviceOutputBinding::ArgPointCoordinates { rank },
        ) => {
            if usize::from(rank) != extents.len() {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "ArgPointCoordinates rank does not match ordered_extents.len()",
                ));
            }
            if fallback.is_some() {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "ArgMin/ArgMax cannot carry a scalar score fallback",
                ));
            }
            if result_presence_name.is_none() {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "result_presence_name is required for ArgMin/ArgMax",
                ));
            }
            if !matches!(
                output_elem,
                ScalarType::I32 | ScalarType::U32 | ScalarType::I64 | ScalarType::U64
            ) {
                return Err(SpaceOptDenseError::InvalidOutputBinding(
                    "ArgMin/ArgMax output_elem must be a 32- or 64-bit integer",
                ));
            }
            match arg_coords {
                ArgCoords::Flat => {
                    if output_policy == StorePolicy::Plain
                        && !u64_fits_scalar(output_elem, capacity - 1)
                    {
                        return Err(SpaceOptDenseError::InvalidOutputBinding(
                            "flat capacity - 1 exceeds ArgMin/ArgMax output_elem under Plain policy",
                        ));
                    }
                }
                ArgCoords::RowMajor { rank: arg_rank } => {
                    if arg_rank != rank {
                        return Err(SpaceOptDenseError::InvalidOutputBinding(
                            "ArgCoords::RowMajor rank does not match plan rank",
                        ));
                    }
                    if output_policy == StorePolicy::Plain {
                        for &ext in extents {
                            if !u64_fits_scalar(output_elem, ext - 1) {
                                return Err(SpaceOptDenseError::InvalidOutputBinding(
                                    "axis extent - 1 exceeds ArgMin/ArgMax output_elem under Plain policy",
                                ));
                            }
                        }
                    }
                }
            }
        }
        _ => {
            return Err(SpaceOptDenseError::InvalidOutputBinding(
                "plan.op conflicts with plan.output_binding",
            ));
        }
    }

    Ok(())
}

pub(super) fn validate_names_and_captures(
    config: &SpaceOptDenseConfig,
    prep_layout: &SpaceOptPrepLayout,
    track_overflow: bool,
) -> Result<(), SpaceOptDenseError> {
    let mut scratch_names = BTreeSet::new();
    let mut candidates = vec![
        prep_layout.scratch_name.as_str(),
        DEFAULT_PARTIAL_VALID_NAME,
        DEFAULT_PARTIAL_SCORE_NAME,
        DEFAULT_PARTIAL_ORDINAL_NAME,
    ];
    if track_overflow {
        candidates.push(DEFAULT_PARTIAL_OVERFLOW_NAME);
    }
    for name in candidates {
        if !scratch_names.insert(name) {
            return Err(SpaceOptDenseError::NameCollision(
                "prep scratch_name collides with internal partial scratch buffer name",
            ));
        }
    }

    let check_not_scratch = |name: &str| -> Result<(), SpaceOptDenseError> {
        if scratch_names.contains(name) {
            return Err(SpaceOptDenseError::NameCollision(
                "buffer name collides with scratch buffer name",
            ));
        }
        Ok(())
    };

    check_not_scratch(&config.output_name)?;
    if let Some(presence) = &config.result_presence_name {
        check_not_scratch(presence)?;
    }

    let mut prep_capture_names = BTreeMap::new();
    for cap in &prep_layout.captures {
        let name = cap.name();
        if name == config.output_name
            || config.result_presence_name.as_deref() == Some(name)
            || scratch_names.contains(name)
        {
            return Err(SpaceOptDenseError::NameCollision(
                "prep capture name collides with output, presence, or scratch buffer",
            ));
        }
        prep_capture_names.insert(name, cap);
    }

    if let Some(membership) = &config.membership {
        let mut seen_mem_caps = BTreeSet::new();
        for cap in &membership.captures {
            let name = match cap {
                TermCapture::Tensor { name, .. }
                | TermCapture::Scalar { name, .. }
                | TermCapture::Record { name, .. } => name.as_str(),
            };
            if name.is_empty() {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership capture name cannot be empty",
                ));
            }
            check_not_scratch(name)?;
            if name == config.output_name || config.result_presence_name.as_deref() == Some(name) {
                return Err(SpaceOptDenseError::NameCollision(
                    "membership capture name collides with output or presence buffer",
                ));
            }
            if !seen_mem_caps.insert(name) {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "duplicate membership capture parameter name",
                ));
            }
            if let Some(prep_cap) = prep_capture_names.get(name) {
                let compatible = match (prep_cap, cap) {
                    (
                        SpaceOptCaptureBinding::Scalar { width, .. },
                        TermCapture::Scalar { ty, .. },
                    ) => width_to_scalar(*width) == *ty,
                    (
                        SpaceOptCaptureBinding::ReadOnlyTensor { elem_width, .. },
                        TermCapture::Tensor { elem, .. },
                    ) => width_to_scalar(*elem_width) == *elem,
                    _ => false,
                };
                if !compatible {
                    return Err(SpaceOptDenseError::NameCollision(
                        "membership capture type conflicts with prep capture of same name",
                    ));
                }
            }
        }
    }

    Ok(())
}

struct ScopeEnv {
    frames: Vec<HashMap<VarId, bool>>,
    loops: Vec<bool>,
}

impl ScopeEnv {
    fn lookup(&self, var: VarId) -> Option<bool> {
        self.frames.iter().rev().find_map(|f| f.get(&var).copied())
    }

    fn define(&mut self, var: VarId, mutable: bool) -> Result<(), SpaceOptDenseError> {
        if self.lookup(var).is_some() {
            return Err(SpaceOptDenseError::InvalidMembership(
                "redefined VarId inside membership predicate",
            ));
        }
        if let Some(top) = self.frames.last_mut() {
            top.insert(var, mutable);
        }
        Ok(())
    }
}

pub(crate) fn validate_membership(
    membership: &SpaceOptDenseMembership,
    rank: usize,
    scratch_names: &BTreeSet<&str>,
) -> Result<(), SpaceOptDenseError> {
    if membership.coords.len() != rank {
        return Err(SpaceOptDenseError::InvalidMembership(
            "membership.coords length must match ordered_extents rank",
        ));
    }
    let mut env = ScopeEnv {
        frames: vec![HashMap::new()],
        loops: Vec::new(),
    };
    for &var in &membership.coords {
        env.define(var, false)?;
    }

    let tensor_names: BTreeSet<&str> = membership
        .captures
        .iter()
        .filter_map(|c| match c {
            TermCapture::Tensor { name, .. } => Some(name.as_str()),
            TermCapture::Scalar { .. } | TermCapture::Record { .. } => None,
        })
        .collect();

    validate_pure_block(&membership.block, &tensor_names, scratch_names, &mut env)?;
    validate_pure_expr(&membership.value, &tensor_names, scratch_names, &env)?;
    Ok(())
}

fn validate_pure_block(
    block: &Block,
    tensor_names: &BTreeSet<&str>,
    scratch_names: &BTreeSet<&str>,
    env: &mut ScopeEnv,
) -> Result<(), SpaceOptDenseError> {
    for stmt in block {
        match stmt {
            Stmt::Let { var, value } => {
                validate_pure_expr(value, tensor_names, scratch_names, env)?;
                env.define(*var, false)?;
            }
            Stmt::Var { var, .. } => {
                env.define(*var, true)?;
            }
            Stmt::Assign { var, value } => {
                validate_pure_expr(value, tensor_names, scratch_names, env)?;
                match env.lookup(*var) {
                    None => {
                        return Err(SpaceOptDenseError::InvalidMembership(
                            "assignment to unbound VarId in membership predicate",
                        ));
                    }
                    Some(false) => {
                        return Err(SpaceOptDenseError::InvalidMembership(
                            "assignment to immutable VarId in membership predicate",
                        ));
                    }
                    Some(true) => {}
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
            } => {
                validate_pure_expr(cond, tensor_names, scratch_names, env)?;
                env.frames.push(HashMap::new());
                validate_pure_block(then_block, tensor_names, scratch_names, env)?;
                env.frames.pop();
                env.frames.push(HashMap::new());
                validate_pure_block(else_block, tensor_names, scratch_names, env)?;
                env.frames.pop();
            }
            Stmt::For {
                var,
                from,
                to,
                body,
                ..
            } => {
                validate_pure_expr(from, tensor_names, scratch_names, env)?;
                validate_pure_expr(to, tensor_names, scratch_names, env)?;
                env.loops.push(false);
                env.frames.push(HashMap::new());
                env.define(*var, false)?;
                validate_pure_block(body, tensor_names, scratch_names, env)?;
                env.frames.pop();
                env.loops.pop();
            }
            Stmt::Loop { body } => {
                env.loops.push(true);
                env.frames.push(HashMap::new());
                validate_pure_block(body, tensor_names, scratch_names, env)?;
                env.frames.pop();
                env.loops.pop();
            }
            Stmt::Break => match env.loops.last() {
                Some(true) => {}
                _ => {
                    return Err(SpaceOptDenseError::InvalidMembership(
                        "invalid break in membership predicate",
                    ));
                }
            },
            _ => {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate block contains non-pure or cooperative statement",
                ));
            }
        }
    }
    Ok(())
}

fn validate_pure_expr(
    expr: &Expr,
    tensor_names: &BTreeSet<&str>,
    scratch_names: &BTreeSet<&str>,
    env: &ScopeEnv,
) -> Result<(), SpaceOptDenseError> {
    match expr {
        Expr::Var(var) => {
            if env.lookup(*var).is_none() {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "unbound VarId referenced in membership predicate",
                ));
            }
        }
        Expr::Const(_) | Expr::ScalarOf(_) | Expr::FieldOf { .. } => {}
        Expr::Unary(op, _) => {
            if !matches!(op, UnaryOp::Not | UnaryOp::BitNot) {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate cannot use potentially faulting unary neg",
                ));
            }
        }
        Expr::Arith(op, _, b) => match op {
            ArithOp::And
            | ArithOp::Or
            | ArithOp::BitAnd
            | ArithOp::BitOr
            | ArithOp::BitXor
            | ArithOp::WrapAdd
            | ArithOp::WrapSub
            | ArithOp::WrapMul
            | ArithOp::WrapShl => {}
            ArithOp::Shr => {
                let in_range =
                    matches!(b.as_ref(), Expr::Const(Constant::Int { value: 0..=31, .. }));
                if !in_range {
                    return Err(SpaceOptDenseError::InvalidMembership(
                        "membership predicate shift must use literal count in 0..=31",
                    ));
                }
            }
            ArithOp::Add
            | ArithOp::Sub
            | ArithOp::Mul
            | ArithOp::Div
            | ArithOp::Rem
            | ArithOp::Shl => {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate cannot use potentially faulting arithmetic (use Wrap* or comparisons)",
                ));
            }
        },
        Expr::Compare(..) | Expr::Select { .. } | Expr::Extract { .. } => {}
        Expr::Convert { policy, .. } => {
            if !matches!(
                policy,
                StorePolicy::Plain | StorePolicy::Wrapping | StorePolicy::Saturating
            ) {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate cannot use trapping conversions",
                ));
            }
        }
        Expr::Load { from, .. } | Expr::PackedLoad { from, .. } => match from {
            Place::Buffer { param, .. } => {
                if !tensor_names.contains(param.as_str()) {
                    return Err(SpaceOptDenseError::InvalidMembership(
                        "membership predicate loads undeclared buffer",
                    ));
                }
            }
            Place::Scratch { name, .. } if scratch_names.contains(name.as_str()) => {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate cannot read internal scratch",
                ));
            }
            Place::Shared { .. } | Place::Scratch { .. } => {
                return Err(SpaceOptDenseError::InvalidMembership(
                    "membership predicate cannot load shared or scratch memory",
                ));
            }
            Place::Private { .. } => {}
        },
        Expr::ThreadId(_)
        | Expr::GroupId(_)
        | Expr::GroupSize(_)
        | Expr::SubgroupLane
        | Expr::SubgroupWidth
        | Expr::WorkgroupBroadcast { .. }
        | Expr::SubgroupBroadcast { .. }
        | Expr::SubgroupShuffle { .. }
        | Expr::RangeOf(_)
        | Expr::SlabOriginOf(_) => {
            return Err(SpaceOptDenseError::InvalidMembership(
                "membership predicate cannot reference lane/workgroup/subgroup builtins",
            ));
        }
        _ => {
            return Err(SpaceOptDenseError::InvalidMembership(
                "unsupported expression in membership predicate",
            ));
        }
    }
    for child in expr.children() {
        validate_pure_expr(child, tensor_names, scratch_names, env)?;
    }
    Ok(())
}

fn block_contains_fault(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(_) => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_contains_fault(then_block) || block_contains_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_contains_fault(body),
        _ => false,
    })
}

fn stmt_contains_barrier(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Barrier => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_contains_barrier(then_block) || block_contains_barrier(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => block_contains_barrier(body),
        _ => false,
    }
}

fn block_contains_barrier(block: &[Stmt]) -> bool {
    block.iter().any(stmt_contains_barrier)
}

pub(crate) fn has_fault_before_barrier(block: &[Stmt]) -> bool {
    let Some(last_barrier_idx) = block.iter().rposition(stmt_contains_barrier) else {
        return false;
    };
    block[..=last_barrier_idx]
        .iter()
        .any(|s| block_contains_fault(std::slice::from_ref(s)))
}
