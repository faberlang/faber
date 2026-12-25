//! Typed admission for independent dense GEMVs over one shared vector.
//!
//! Only a straight-line sequence of product/forward pairs into distinct mutable
//! parameters qualifies. No reads of outputs, views, aliases, extra computation,
//! or run-time extents are moved across a launch boundary. Other bodies retain
//! ordinary recipe decomposition. Bindings are original parameter positions.
//!
//! This module is ABI admission that [`crate::abi::MirKernelSignature`] construction depends on:
//! `shared_input_gemv_plan` cannot be separated from the signature, so both stay in `radix-mir`
//! while the GPU planners move to `radix-kir-lower`.

use crate::abi::{
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize, buffer_element_type,
};
use crate::tensor_type::{Dim, dims_product_allow_empty};
use crate::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirLayoutKind, MirLocalId, MirOperand,
    MirParamMode, MirPlaceBase, MirRuntimeCall, MirScalarLayout, MirStatementKind,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
};
use radix_lexer::Interner;
use radix_types::{IndexExpr, Type, evaluate_index_dimension};
use std::collections::BTreeSet;

/// One independently stored product in a shared-input launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedGemvProduct {
    /// Weight buffer binding, in original parameter order.
    pub weight: u32,
    /// Output buffer binding, in original parameter order.
    pub output: u32,
    /// Logical rows, including a possible partial final eight-row tile.
    pub rows: u64,
}

/// Several rank-two floating (`f32`, `f16`, or `bf16`) weights contracted
/// against one rank-one floating input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedInputGemvPlan {
    /// Shared input binding, in original parameter order.
    pub input: u32,
    /// Contracted width.
    pub width: u64,
    /// Independent products in source order.
    pub products: Vec<SharedGemvProduct>,
}

impl SharedInputGemvPlan {
    /// Each product gets whole eight-row tiles, so no tile crosses buffers.
    #[must_use]
    pub fn tiles(&self) -> Option<u64> {
        self.tiles_for_rows(8)
    }

    /// Whole tiles at a target-selected row width, without crossing buffers.
    #[must_use]
    pub fn tiles_for_rows(&self, rows: u64) -> Option<u64> {
        if rows == 0 {
            return None;
        }
        self.products
            .iter()
            .try_fold(0u64, |n, p| n.checked_add(p.rows.div_ceil(rows)))
    }

    /// Check extent and binding disjointness without consulting MIR arenas.
    /// All outputs may be empty; mixed empty and nonempty outputs stay unfused
    /// because the nonempty launch would have to bind zero-byte buffers.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        let mut outputs = BTreeSet::new();
        self.width > 1
            && self.products.len() >= 2
            && (self.products.iter().all(|p| p.rows == 0)
                || self.products.iter().all(|p| p.rows > 0))
            && self.products.iter().all(|p| {
                p.rows
                    .checked_mul(self.width)
                    .is_some_and(|n| u32::try_from(n).is_ok())
                    && p.output != self.input
                    && p.weight != self.input
                    && outputs.insert(p.output)
            })
            && self.products.iter().all(|p| !outputs.contains(&p.weight))
            && self.tiles().is_some_and(|n| u32::try_from(n).is_ok())
    }
}

/// Resolve every axis of a tensor type (following aliases) to a concrete
/// natural extent. Returns `None` when any axis is unresolved (`Param`,
/// `Runtime`, `Infer`, `LengthRange`) or fails static index arithmetic.
fn resolved_tensor_dims(ty: MirType, validation: &MirValidationContext<'_>) -> Option<Vec<u64>> {
    let mut semantic = ty.semantic_id();
    let shape = loop {
        match validation.types.get(semantic) {
            Type::Tensor(_, shape) => break *shape,
            Type::Alias(_, target) => semantic = *target,
            _ => return None,
        }
    };
    match validation.types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes
            .iter()
            .map(|&axis| {
                evaluate_index_dimension(axis, &validation.types)
                    .ok()
                    .flatten()
            })
            .collect(),
        _ => evaluate_index_dimension(shape, &validation.types)
            .ok()
            .flatten()
            .map(|extent| vec![extent]),
    }
}

fn local(operand: &MirOperand) -> Option<MirLocalId> {
    let MirOperand::Place(place) = operand else {
        return None;
    };
    let MirPlaceBase::Local(local) = place.base else {
        return None;
    };
    place.projections.is_empty().then_some(local)
}

/// Recognize only direct product/forward pairs; an inapplicable shape is not
/// an error and must keep the existing unfused planner. `allow_host_owned_tensor_entry`
/// is the caller's entry policy: host-owned host-locus tensor parameters qualify only
/// when the caller opted in, matching the ABI constructors that share this recognizer.
#[must_use]
pub fn shared_input_gemv_plan(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    allow_host_owned_tensor_entry: bool,
) -> Option<SharedInputGemvPlan> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(None))
        || block.statements.len() < 4
        || !block.statements.len().is_multiple_of(2)
        || function.is_async
        || function.is_generator
        || function.error_ty.is_some()
    {
        return None;
    }
    let binding = |local| {
        function
            .params
            .iter()
            .position(|p| p.local == local)
            .and_then(|n| u32::try_from(n).ok())
    };
    let dims = |local| {
        let param = function.params.iter().find(|p| p.local == local)?;
        let element =
            buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry).ok()?;
        if !matches!(
            validation.layouts.layout_for_type(element).ok()?.kind,
            MirLayoutKind::Scalar(
                MirScalarLayout::F32 | MirScalarLayout::F16 | MirScalarLayout::Bf16
            )
        ) {
            return None;
        }
        resolved_tensor_dims(param.ty, validation)
    };
    let mut plan: Option<SharedInputGemvPlan> = None;
    let mut used = BTreeSet::new();
    let mut temps = BTreeSet::new();
    for pair in block.statements.as_chunks::<2>().0 {
        let MirStatementKind::RuntimeCall {
            destination: Some(result),
            call:
                MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                    args,
                    ..
                },
        } = &pair[0].kind
        else {
            return None;
        };
        let MirPlaceBase::Temp(temp) = result.base else {
            return None;
        };
        if !result.projections.is_empty() || !temps.insert(temp) {
            return None;
        }
        let [weight, input] = args.as_slice() else {
            return None;
        };
        let (weight, input) = (local(weight)?, local(input)?);
        let MirStatementKind::Assign { place, value } = &pair[1].kind else {
            return None;
        };
        let MirPlaceBase::Local(output) = place.base else {
            return None;
        };
        if !place.projections.is_empty()
            || !matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if *t == temp)
        {
            return None;
        }
        let weight_dims = dims(weight)?;
        let [rows, width] = *weight_dims.as_slice() else {
            return None;
        };
        if dims(input)?.as_slice() != [width] || dims(output)?.as_slice() != [rows] {
            return None;
        }
        for (id, mutable) in [(weight, false), (input, false), (output, true)] {
            let p = function.params.iter().find(|p| p.local == id)?;
            if (p.mode == MirParamMode::MutRef) != mutable
                || !matches!(
                    p.mode,
                    MirParamMode::Owned | MirParamMode::MutRef | MirParamMode::Ref
                )
            {
                return None;
            }
            used.insert(id);
        }
        let input = binding(input)?;
        let plan = plan.get_or_insert_with(|| SharedInputGemvPlan {
            input,
            width,
            products: Vec::new(),
        });
        if plan.input != input || plan.width != width {
            return None;
        }
        plan.products.push(SharedGemvProduct {
            weight: binding(weight)?,
            output: binding(output)?,
            rows,
        });
    }
    let plan = plan?;
    // Unused parameters and unrepresented side effects are not silently erased.
    (used.len() == function.params.len() && plan.is_valid()).then_some(plan)
}

/// Original-order ABI for an admitted shared-input GEMV body. Counts and names
/// are taken from the declared parameter types, never from emitted shader text.
/// `allow_host_owned_tensor_entry` is the caller's entry policy, applied to every
/// parameter as in the other kernel-signature forms.
pub fn signature(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    interner: Option<&Interner>,
    allow_host_owned_tensor_entry: bool,
) -> Option<MirKernelSignature> {
    let plan = shared_input_gemv_plan(function, validation, allow_host_owned_tensor_entry)?;
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for (binding, param) in function.params.iter().enumerate() {
        let output = param.mode == MirParamMode::MutRef;
        let resource = MirKernelResource {
            group: 0,
            binding: u32::try_from(binding).ok()?,
            kind: MirKernelResourceKind::StorageBuffer,
            role: if output {
                MirKernelResourceRole::Output
            } else {
                MirKernelResourceRole::Input
            },
            access: if output {
                MirKernelResourceAccess::Write
            } else {
                MirKernelResourceAccess::Read
            },
            element_ty: buffer_element_type(param.ty, validation, allow_host_owned_tensor_entry)
                .ok()?,
            element_count: {
                let dims = resolved_tensor_dims(param.ty, validation)?
                    .into_iter()
                    .map(Dim::Literal)
                    .collect::<Vec<_>>();
                dims_product_allow_empty(&dims).ok()?
            },
            source_local: Some(param.local),
            source_name: crate::abi::param_source_name(param, interner),
            reduced_projection: None,
            class_origin: None,
        };
        if output {
            outputs.push(resource);
        } else {
            inputs.push(resource);
        }
    }
    Some(MirKernelSignature {
        function: function.id,
        input: inputs.remove(0),
        extra_inputs: inputs,
        output: outputs.remove(0),
        extra_outputs: outputs,
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 8, y: 8, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: 1,
            y: plan.tiles()?,
            z: 1,
        },
    })
}
