//! The extents of run-time shaped lane tensors.
//!
//! A tensor parameter whose shape is only known at the call (a size parameter
//! of the kernel) reaches the lowering with one `TensorAxisExtent` resource for
//! each axis the body reads, and no more. Two things need every axis: the
//! element count a GPU body checks unproven indexes against, and the launch
//! over the domain tensor. KIR's dispatcher binds any `(buffer, axis)` extent
//! from the call's shapes (see `NamedExtents`), whether or not MIR declared
//! a resource for it, so the axes the body does not read are declared here as
//! further [`Param::Extent`] parameters.

use super::LaneKernel;
use super::body::Bindings;
use super::param_name;
use super::types::{impossible, internal, resolve};
use crate::LowerError;
use radix_kir::param::Param;
use radix_mir::{MirKernelResourceKind, abi::RUNTIME_SHAPED_ELEMENT_COUNT};
use radix_types::{IndexExpr, Type};

/// Declare the extent of every axis of each run-time shaped tensor the lowering
/// reads the whole shape of: the domain tensor (when the kernel has one), and
/// on a target whose body checks its own indexes (`all`), every tensor buffer.
///
/// # Errors
///
/// An unsupported shape: one whose axes cannot be counted from its type.
pub(super) fn bind_missing(
    kernel: &LaneKernel<'_>,
    bindings: &mut Bindings,
    params: &mut Vec<Param>,
    all: bool,
    has_domain: bool,
    prefix_domain: bool,
) -> Result<(), LowerError> {
    // A kernel with no domain (a single lane) has no domain tensor to read.
    let domain = has_domain
        .then(|| {
            kernel
                .signature
                .resources_by_binding()
                .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
                .nth(kernel.domain)
                .map(|resource| resource.binding)
        })
        .flatten();
    for resource in kernel
        .signature
        .resources_by_binding()
        .filter(|resource| matches!(resource.kind, MirKernelResourceKind::StorageBuffer))
    {
        let name = param_name(resource.binding);
        if !bindings
            .buffers
            .map
            .values()
            .any(|buffer| buffer.name == name)
        {
            continue;
        }
        // A bit-packed tensor's decode reads its inner axis even when nothing
        // else does (the row stride), so that extent is declared whatever the
        // target and the domain are (prior work Phase 2).
        if let Some(axis) = bindings
            .buffers
            .map
            .values()
            .find(|buffer| buffer.name == name)
            .and_then(|buffer| buffer.packed.as_ref())
            .and_then(|packed| match packed.inner {
                super::body::PackedExtent::Axis(axis) => Some(axis),
                super::body::PackedExtent::Literal(_) => None,
            })
            && bindings.buffers.extents.insert((name.clone(), axis))
        {
            params.push(Param::extent(&name, axis));
        }
        if !(prefix_domain && Some(resource.binding) == domain)
            && (resource.element_count != RUNTIME_SHAPED_ELEMENT_COUNT
                || !(all || Some(resource.binding) == domain))
        {
            continue;
        }
        let rank = rank_of(kernel, resource.source_local, resource.source_field())?;
        for axis in 0..rank {
            if bindings.buffers.extents.insert((name.clone(), axis)) {
                params.push(Param::extent(&name, axis));
            }
        }
    }
    Ok(())
}

/// The number of axes of the tensor parameter `local` (or `local.field`).
fn rank_of(
    kernel: &LaneKernel<'_>,
    local: Option<radix_mir::MirLocalId>,
    field: Option<radix_lexer::Symbol>,
) -> Result<u8, LowerError> {
    tensor_field_rank(kernel.function, kernel.context, local, field)
}

/// The number of axes of the tensor parameter `local` of `function`, counted
/// from its type.
///
/// # Errors
/// [`LowerError::Unsupported`] for a parameter that is not a tensor, or one
/// whose shape cannot be counted.
pub(crate) fn tensor_rank(
    function: &radix_mir::MirFunction,
    context: &radix_mir::MirValidationContext<'_>,
    local: Option<radix_mir::MirLocalId>,
) -> Result<u8, LowerError> {
    tensor_field_rank(function, context, local, None)
}

/// The per-axis literal extents of a tensor parameter's (or its field's) type:
/// `Some(n)` for a literal axis extent, `None` for a symbolic or run-time
/// axis, or `None` at top level when the tensor's shape is not decomposed.
pub(crate) fn tensor_axis_extents(
    function: &radix_mir::MirFunction,
    context: &radix_mir::MirValidationContext<'_>,
    local: Option<radix_mir::MirLocalId>,
    field: Option<radix_lexer::Symbol>,
) -> Option<Vec<Option<u64>>> {
    let ty = radix_mir::class_param::resource_tensor_type(local, field, function, context)?;
    let types = context.types.as_table();
    let Type::Tensor(_, shape) = types.get(resolve(types, ty)) else {
        return None;
    };
    let extent = |dim: radix_types::IndexId| match types.get_index(dim) {
        IndexExpr::Literal(extent) => Some(*extent),
        _ => None,
    };
    match types.get_index(*shape) {
        IndexExpr::Tuple(dims) => Some(dims.iter().map(|dim| extent(*dim)).collect()),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
        _ => Some(vec![extent(*shape)]),
    }
}

/// The per-axis extents of a tensor parameter's (or its field's) type when
/// every axis is a literal: `None` for a tensor of run-time or symbolic shape.
pub(crate) fn tensor_static_extents(
    function: &radix_mir::MirFunction,
    context: &radix_mir::MirValidationContext<'_>,
    local: Option<radix_mir::MirLocalId>,
    field: Option<radix_lexer::Symbol>,
) -> Option<Vec<u64>> {
    tensor_axis_extents(function, context, local, field)?
        .into_iter()
        .collect()
}

pub(crate) fn tensor_field_rank(
    function: &radix_mir::MirFunction,
    context: &radix_mir::MirValidationContext<'_>,
    local: Option<radix_mir::MirLocalId>,
    field: Option<radix_lexer::Symbol>,
) -> Result<u8, LowerError> {
    let ty = radix_mir::class_param::resource_tensor_type(local, field, function, context)
        .ok_or_else(|| internal("a resource whose source is not a parameter"))?;
    let types = context.types.as_table();
    let Type::Tensor(_, shape) = types.get(resolve(types, ty)) else {
        return Err(internal("a run-time shaped buffer that is not a tensor"));
    };
    let rank = match types.get_index(*shape) {
        // A scalar term, whether known or symbolic, is one axis.
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => 1,
        IndexExpr::Tuple(dims) => dims.len(),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => {
            return Err(internal(
                "a tensor whose shape is still to be inferred or was omitted",
            ));
        }
    };
    // target: KIR tensor axes are a u8
    u8::try_from(rank).map_err(|_| impossible("a tensor axis above 255"))
}
