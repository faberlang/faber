//! Recover the exact product from the compiler-emitted active-lane guard.
//! The left operand is the private invocation parameter, not any authored coordinate.

use crate::kernel_plan::LaneGridAxis;
use radix_mir::abi::{MirKernelResource, ParameterAliases};
use radix_mir::{
    MirBinOp, MirBlock, MirConstant, MirFunction, MirOperand, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirStatementKind, MirTerminatorKind, MirValueKind,
};

/// A product head uses `lane < product` with a direct return on the false
/// edge, distinct from the legacy tensor-form guard. An unrecognized operand
/// in that product is an error, never a fallback to the first tensor's shape.
pub(super) fn head_axes(
    function: &MirFunction,
    resources: &[&MirKernelResource],
) -> Result<Option<Vec<LaneGridAxis>>, String> {
    let Some(lane) = function
        .params
        .iter()
        .find(|param| param.mode == MirParamMode::Lane)
    else {
        return Ok(None);
    };
    let lane = MirOperand::Place(MirPlace::local(lane.local));
    for block in &function.blocks {
        let MirTerminatorKind::Branch {
            condition,
            else_block,
            ..
        } = &block.terminator.kind
        else {
            continue;
        };
        let Some(MirValueKind::Binary {
            op: MirBinOp::Lt,
            lhs,
            rhs,
        }) = definition(block, condition)
        else {
            continue;
        };
        if lhs != &lane
            || !function.blocks.iter().any(|exit| {
                exit.id == *else_block
                    && exit.statements.is_empty()
                    && matches!(exit.terminator.kind, MirTerminatorKind::Return(None))
            })
        {
            continue;
        }
        let aliases = ParameterAliases::new(function);
        let mut axes = Vec::new();
        let mut pending = vec![rhs];
        // A compiler-emitted product is a tree with at most as many factors
        // as there are arithmetic definitions plus one. Bound malformed DAGs.
        let mut fuel = block.statements.len().saturating_mul(2).saturating_add(1);
        while let Some(operand) = pending.pop() {
            fuel = fuel.checked_sub(1).ok_or_else(unsupported)?;
            if let Some(MirValueKind::Binary {
                op: MirBinOp::Mul,
                lhs,
                rhs,
            }) = definition(block, operand)
            {
                pending.push(rhs);
                pending.push(lhs);
            } else {
                axes.push(axis(block, operand, &aliases, resources).ok_or_else(unsupported)?);
            }
        }
        return Ok(Some(axes));
    }
    Ok(None)
}

fn unsupported() -> String {
    "lockstep lane product cannot be bound from launch-time tensor shapes".to_owned()
}

fn axis(
    block: &MirBlock,
    operand: &MirOperand,
    aliases: &ParameterAliases,
    resources: &[&MirKernelResource],
) -> Option<LaneGridAxis> {
    let operand = match definition(block, operand) {
        Some(MirValueKind::Operand(operand)) => operand,
        _ => operand,
    };
    if let MirOperand::Constant(MirConstant::Int(extent)) = operand {
        return u32::try_from(*extent).ok().map(LaneGridAxis::Literal);
    }
    let extent = definition(block, operand)?;
    let (extent, inclusive) = match extent {
        MirValueKind::Binary {
            op: MirBinOp::Add,
            lhs,
            rhs: MirOperand::Constant(MirConstant::Int(1)),
        } => (definition(block, lhs)?, true),
        _ => (extent, false),
    };
    let MirValueKind::TensorExtent {
        tensor: MirOperand::Place(place),
        axis,
    } = extent
    else {
        return None;
    };
    let MirPlaceBase::Local(local) = place.base else {
        return None;
    };
    let field = match place.projections.as_slice() {
        [] => None,
        [MirProjection::Field(field)] => Some(*field),
        _ => return None,
    };
    let local = aliases.resolve(local);
    let resource = resources.iter().position(|resource| {
        resource.source_local == Some(local) && resource.source_field() == field
    })?;
    Some(LaneGridAxis::Tensor {
        resource,
        axis: u8::try_from(*axis).ok()?,
        inclusive,
    })
}

fn definition<'a>(block: &'a MirBlock, operand: &MirOperand) -> Option<&'a MirValueKind> {
    let temp = match operand {
        MirOperand::Temp(temp) => *temp,
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => temp,
            _ => return None,
        },
        _ => return None,
    };
    block
        .statements
        .iter()
        .rev()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value }
                if place.base == MirPlaceBase::Temp(temp) && place.projections.is_empty() =>
            {
                Some(&value.kind)
            }
            _ => None,
        })
}
