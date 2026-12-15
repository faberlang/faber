//! Attention: a kernel's emitted body to its operand bindings, and from a
//! batched-attention plan to a KIR [`AttentionSpec`].
//!
//! The admitted form is the fused attention call: one
//! `TensorBatchedAttention` of kind context-sequence-major whose leading
//! operands are the query, key and value tensors and, for the prefix form, the
//! invocation-state cursor, followed by the score scale and the explicit axes.
//! The body contains the call (its result written to the kernel's output) and
//! may compute its scale from scalar inputs. Every other batched-attention kind is a form this lowering does not
//! take, refused by name ([`attention_form`]): the projections, the score
//! matrix, the causal softmax over a score tile and the unfused context.
//!
//! The key and value token stride is the plan's sequence for the live form
//! (no cursor) and the cache capacity for the prefix form: a literal read from
//! the resource's element count, or the run-time extent of the key's axis 1
//! when the signature binds one. The query row count is the plan's sequence,
//! or the run-time extent of the query's axis 2 when the signature binds one.

use crate::CollectionKernelPlan;
use crate::KernelEmission;
use crate::LowerError;
use crate::attention::{
    AttentionOperand, AttentionScale, AttentionSpec, CursorScalar, CursorSource, build_classes,
};
use crate::kernel_plan::{BatchedAttentionKind, BatchedAttentionPlan};
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target};
use radix_mir::{
    MirBinOp, MirCollectionOp, MirConstant, MirIntrinsic, MirKernelResource, MirKernelResourceKind,
    MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirStatement, MirStatementKind,
    MirTerminatorKind, MirUnOp, MirValueKind,
};
use std::collections::BTreeMap;

/// The resources a fused attention kernel binds, by MIR binding number, and
/// the facts its call states.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionOperands {
    pub q: u32,
    pub k: u32,
    pub v: u32,
    /// The invocation-state cursor of the prefix form.
    pub cursor: Option<u32>,
    /// Cached source form: (valid length, query position).
    pub scalar_cursor: Option<(CursorOperand, CursorOperand)>,
    pub out: u32,
    /// The score scale, as the `f32` the operation computes with.
    pub scale: ScaleOperand,
    /// Whether the signature binds the query's row count (axis 2) as a
    /// run-time extent.
    pub rows_runtime: bool,
    /// Whether the signature binds the key's token stride (axis 1) as a
    /// run-time extent.
    pub capacity_runtime: bool,
    /// The key's element count, when literal.
    pub k_count: Option<u64>,
}

/// Scale expression over literals and scalar resource bindings.
#[derive(Debug, Clone, PartialEq)]
pub enum ScaleOperand {
    Literal(f32),
    Binding(u32),
    Neg(Box<ScaleOperand>),
    Binary(MirBinOp, Box<ScaleOperand>, Box<ScaleOperand>),
}

/// Cursor word, literal or scalar resource binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorOperand {
    Literal(i32),
    Binding(u32),
}

/// The recipe name of a batched-attention kind this lowering does not take,
/// `None` for the fused form's kind.
pub fn attention_form(kind: BatchedAttentionKind) -> Option<&'static str> {
    match kind {
        BatchedAttentionKind::ProjectionQ
        | BatchedAttentionKind::ProjectionK
        | BatchedAttentionKind::ProjectionV => Some("batched attention projection"),
        BatchedAttentionKind::Scores => Some("batched attention scores"),
        BatchedAttentionKind::Softmax => Some("batched attention causal softmax"),
        BatchedAttentionKind::ContextSequenceMajor => None,
    }
}

fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(local),
            projections,
        }) if projections.is_empty() => Some(*local),
        _ => None,
    }
}

/// The batched-attention plan of a fused attention kernel.
fn fused_plan(plan: &CollectionKernelPlan) -> Result<&BatchedAttentionPlan, LowerError> {
    let CollectionKernelPlan::BatchedAttention(plan) = plan else {
        return Err(LowerError::NotYet {
            recipe: "a plan that is not batched attention",
        });
    };
    match attention_form(plan.kind) {
        Some(recipe) => Err(LowerError::NotYet { recipe }),
        None => Ok(plan),
    }
}

/// The operand bindings of a fused attention kernel from the body and
/// signature it was emitted from.
///
/// # Errors
///
/// [`LowerError::NotYet`] for another batched-attention kind, an unfused
/// context (fewer than three tensor operands) or a body that is more than the
/// attention call; [`LowerError::Shape`] when the body or signature does not
/// match the plan.
pub fn attention_operands(
    emission: &KernelEmission,
    plan: &CollectionKernelPlan,
) -> Result<AttentionOperands, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let fused = || LowerError::NotYet {
        recipe: "an attention call inside a larger kernel body",
    };
    fused_plan(plan)?;
    let [block] = emission.function.blocks.as_slice() else {
        return Err(fused());
    };
    let Some((statement, prefix)) = block.statements.split_last() else {
        return Err(fused());
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call,
    } = &statement.kind
    else {
        return Err(fused());
    };
    let returns_output = match &block.terminator.kind {
        MirTerminatorKind::Return(None) => true,
        MirTerminatorKind::Return(Some(MirOperand::Place(place))) => place == destination,
        _ => false,
    };
    if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorBatchedAttention)
        || !returns_output
    {
        return Err(fused());
    }
    // The kind and five axes are trailing constants. The source cached form
    // inserts valid_len and query_pos between scale and kind.
    let kind_index = call.args.len().checked_sub(6).ok_or_else(fused)?;
    let (scale_index, has_buffer, has_scalars) = match kind_index {
        4 => (3, false, false),
        5 => (4, true, false),
        6 => (3, false, true),
        _ => {
            return Err(LowerError::NotYet {
                recipe: "batched attention unfused context",
            });
        }
    };
    let signature = &emission.signature;
    let output_local = signature.output.source_local;
    if operand_local(&MirOperand::Place(destination.clone())) != output_local
        || output_local.is_none()
    {
        return Err(shape("an attention result that is not the kernel output"));
    }
    let resources: Vec<&MirKernelResource> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .collect();
    let storage = |operand: &MirOperand| -> Result<&MirKernelResource, LowerError> {
        let local = operand_local(operand).ok_or_else(fused)?;
        resources
            .iter()
            .copied()
            .find(|r| {
                r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local)
            })
            .ok_or(shape("an attention operand with no storage binding"))
    };
    let q = storage(&call.args[0])?;
    let k = storage(&call.args[1])?;
    let v = storage(&call.args[2])?;
    let cursor = if has_buffer {
        Some(storage(&call.args[3])?)
    } else {
        None
    };
    let cursor_scalar = |operand: &MirOperand| -> Result<CursorOperand, LowerError> {
        match operand {
            MirOperand::Constant(MirConstant::Int(value)) => i32::try_from(*value)
                .map(CursorOperand::Literal)
                .map_err(|_| shape("an attention cursor outside i32")),
            operand => {
                let resource = storage(operand)?;
                if resource.element_count != 1 {
                    return Err(shape("an attention cursor that is not scalar"));
                }
                Ok(CursorOperand::Binding(resource.binding))
            }
        }
    };
    let scalar_cursor = if has_scalars {
        Some((cursor_scalar(&call.args[4])?, cursor_scalar(&call.args[5])?))
    } else {
        None
    };
    let mut used = vec![false; prefix.len()];
    let scale = scale_operand(
        &call.args[scale_index],
        prefix,
        prefix.len(),
        &resources,
        &mut used,
        &mut 256,
    )?;
    // Do not silently discard unrelated computation or side effects. Literal
    // temporaries can remain after the bridge folds a literal scale.
    if prefix.iter().zip(&used).any(|(statement, used)| *used && matches!(
        &statement.kind, MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Local(local), .. }, .. }
            if emission.function.params.iter().any(|param| param.local == *local)
                || call.args[..scale_index].iter().any(|operand| operand_local(operand) == Some(*local))
    )) {
        return Err(fused());
    }
    if prefix.iter().zip(&used).any(|(statement, used)| !used && !matches!(
        &statement.kind,
        MirStatementKind::Assign { place: MirPlace { base: MirPlaceBase::Temp(_), projections }, value }
            if projections.is_empty() && matches!(&value.kind, MirValueKind::Operand(MirOperand::Constant(_)))
    )) {
        return Err(fused());
    }
    let extent = |binding: u32, wanted: u32| {
        resources.iter().any(|r| {
            matches!(
                r.kind,
                MirKernelResourceKind::TensorAxisExtent { tensor_binding, axis }
                    if tensor_binding == binding && axis == wanted
            )
        })
    };
    let literal = |resource: &MirKernelResource| {
        (resource.element_count != radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT)
            .then_some(resource.element_count)
    };
    Ok(AttentionOperands {
        q: q.binding,
        k: k.binding,
        v: v.binding,
        cursor: cursor.map(|c| c.binding),
        scalar_cursor,
        out: signature.output.binding,
        scale,
        rows_runtime: extent(q.binding, 2),
        capacity_runtime: extent(k.binding, 1),
        k_count: literal(k),
    })
}

// Recover only the scalar expression feeding the call, observing statement
// order and refusing other statements rather than dropping their effects.
#[allow(clippy::cast_possible_truncation, reason = "the scale computes as f32")]
fn scale_operand(
    operand: &MirOperand,
    prefix: &[MirStatement],
    before: usize,
    resources: &[&MirKernelResource],
    used: &mut [bool],
    budget: &mut usize,
) -> Result<ScaleOperand, LowerError> {
    let fused = || LowerError::NotYet {
        recipe: "an attention call inside a larger kernel body",
    };
    if *budget == 0 {
        return Err(fused());
    }
    *budget -= 1;
    if let MirOperand::Constant(MirConstant::Float(value)) = operand {
        return Ok(ScaleOperand::Literal(*value as f32));
    }
    let place = match operand {
        MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
        MirOperand::Temp(temp) => MirPlace::temp(*temp),
        _ => return Err(fused()),
    };
    if let Some((index, value)) =
        prefix[..before]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, statement)| match &statement.kind {
                MirStatementKind::Assign {
                    place: target,
                    value,
                } if *target == place => Some((index, value)),
                _ => None,
            })
    {
        used[index] = true;
        let mut read = |operand| scale_operand(operand, prefix, index, resources, used, budget);
        return match &value.kind {
            MirValueKind::Operand(operand) => read(operand),
            MirValueKind::Unary {
                op: MirUnOp::Neg,
                operand,
            } => Ok(ScaleOperand::Neg(Box::new(read(operand)?))),
            MirValueKind::Binary {
                op: op @ (MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div),
                lhs,
                rhs,
            } => Ok(ScaleOperand::Binary(
                *op,
                Box::new(read(lhs)?),
                Box::new(read(rhs)?),
            )),
            _ => Err(fused()),
        };
    }
    let local = operand_local(&MirOperand::Place(place)).ok_or_else(fused)?;
    let resource = resources
        .iter()
        .find(|r| r.kind == MirKernelResourceKind::StorageBuffer && r.source_local == Some(local))
        .ok_or_else(fused)?;
    if resource.element_count != 1 {
        return Err(LowerError::Shape {
            reason: "an attention scale that is not scalar",
            class: crate::RefusalClass::Internal,
        });
    }
    Ok(ScaleOperand::Binding(resource.binding))
}

fn scale_spec(
    scale: &ScaleOperand,
    elem: &impl Fn(u32) -> Result<ScalarType, LowerError>,
) -> Result<AttentionScale, LowerError> {
    Ok(match scale {
        ScaleOperand::Literal(value) => AttentionScale::Literal(*value),
        ScaleOperand::Binding(binding) => {
            if elem(*binding)? != ScalarType::F32 {
                return Err(LowerError::Shape {
                    reason: "an attention scale that is not f32",
                    class: crate::RefusalClass::Internal,
                });
            }
            AttentionScale::Scalar(crate::recipes::buffer_name(*binding))
        }
        ScaleOperand::Neg(value) => AttentionScale::Neg(Box::new(scale_spec(value, elem)?)),
        ScaleOperand::Binary(op, lhs, rhs) => AttentionScale::Binary(
            *op,
            Box::new(scale_spec(lhs, elem)?),
            Box::new(scale_spec(rhs, elem)?),
        ),
    })
}

/// The KIR name of the resource at MIR `binding`.
fn name(binding: u32) -> String {
    crate::recipes::buffer_name(binding)
}

/// The attention spec of a fused attention plan over its operands, each typed
/// by `elems` (MIR binding to element type) and computed under `determinism`.
///
/// # Errors
///
/// [`LowerError::NotYet`] for another kind; [`LowerError::Shape`] when the
/// operands do not fit the plan (a runtime-shaped cache with no cursor, a key
/// whose element count disagrees with the plan, an operand of an unknown
/// type).
pub fn attention_spec(
    kernel_name: &str,
    plan: &CollectionKernelPlan,
    operands: &AttentionOperands,
    elems: &BTreeMap<u32, ScalarType>,
    determinism: Determinism,
) -> Result<AttentionSpec, LowerError> {
    let shape = |reason| LowerError::Shape {
        reason,
        class: crate::RefusalClass::Internal,
    };
    let plan = fused_plan(plan)?;
    let elem = |binding: u32| {
        elems.get(&binding).copied().ok_or(shape(
            "an attention operand whose element type is not known",
        ))
    };
    let operand =
        |binding: u32| Ok::<_, LowerError>(AttentionOperand::new(name(binding), elem(binding)?));
    let query_rows = if operands.rows_runtime {
        Size::extent(&name(operands.q), 2)
    } else {
        Size::lit(plan.seq)
    };
    let capacity = if operands.capacity_runtime {
        if operands.cursor.is_none() && operands.scalar_cursor.is_none() {
            return Err(shape(
                "a run-time cache capacity with no invocation-state cursor",
            ));
        }
        Size::extent(&name(operands.k), 1)
    } else {
        let stride = plan.kv_heads.saturating_mul(plan.head_dim);
        match operands.k_count {
            Some(count) if stride != 0 && count % stride == 0 => Size::lit(count / stride),
            _ => return Err(shape("a key whose element count does not fit the plan")),
        }
    };
    if capacity == Size::lit(0) {
        return Err(shape("an attention key length of zero"));
    }
    if operands.cursor.is_none()
        && operands.scalar_cursor.is_none()
        && capacity != Size::lit(plan.seq)
    {
        return Err(shape("a cache-shaped key with no invocation-state cursor"));
    }
    Ok(AttentionSpec {
        name: kernel_name.to_owned(),
        q: operand(operands.q)?,
        k: operand(operands.k)?,
        v: operand(operands.v)?,
        cursor: if let Some((valid_len, pos)) = operands.scalar_cursor {
            let scalar = |value| match value {
                CursorOperand::Literal(value) => Ok(CursorScalar::Literal(value)),
                CursorOperand::Binding(binding) => {
                    if elem(binding)? != ScalarType::I32 {
                        return Err(shape("an attention cursor that is not i32"));
                    }
                    Ok(CursorScalar::Binding(name(binding)))
                }
            };
            Some(CursorSource::Scalars {
                pos: scalar(pos)?,
                valid_len: scalar(valid_len)?,
            })
        } else {
            operands
                .cursor
                .map(|binding| operand(binding).map(CursorSource::Buffer))
                .transpose()?
        },
        out: operand(operands.out)?,
        kv_heads: plan.kv_heads,
        q_per_kv: plan.q_per_kv,
        head_dim: plan.head_dim,
        scale: scale_spec(&operands.scale, &elem)?,
        query_rows,
        capacity,
        determinism,
    })
}

/// Lower a fused attention kernel to its KIR class list (one program).
///
/// # Errors
///
/// As [`attention_spec`] and [`crate::attention::build`].
pub fn lower_attention_kernel(
    kernel_name: &str,
    plan: &CollectionKernelPlan,
    operands: &AttentionOperands,
    elems: &BTreeMap<u32, ScalarType>,
    target: &Target,
    tier: KernelTier,
    determinism: Determinism,
) -> Result<Vec<Program>, LowerError> {
    build_classes(
        &attention_spec(kernel_name, plan, operands, elems, determinism)?,
        target,
        tier,
    )
}
