//! Wire-level semantic admission for FMIR device programs.
//!
//! These checks run on the serialized wire form at the decode boundary and
//! fail closed on the first violation. They never reconstruct missing facts
//! or proceed to host construction. Plan-internal consistency of a
//! reconstructed distributed plan belongs to the fail-before-launch gate
//! invoked during distributed-section admission, not here.
//!
//! The entry points are [`validate_wire_program`] for the device program
//! and [`validate_wire_distributed_section`] /
//! [`validate_wire_session_section`] for the optional sections, each
//! cross-checked against the carried single-device program. Failures are
//! the structured `FmirImageError::WireProgramInvalid`,
//! `DistributedSectionInvalid`, and `SessionSectionInvalid` variants whose
//! detail names the broken rule; this module performs no I/O and mutates
//! nothing.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::SHA256_IDENTITY_PREFIX;
use super::device::FmirSessionSection;
use super::distributed::FmirDistributedExecutionSection;
use super::scatter::WireScatterExtent;
use super::wire::{
    WireBroadcastDeclaration, WireBufferIdentity, WireBufferLifetime, WireCollectionKernelPlan,
    WireDeviceProgram, WireInitializationPolicy, WireInputUpdateCadence, WireInvocationMode,
    WireKvCacheDtype, WireObservationCadence, WireReduceOp, WireReducedProjection,
    WireResourceAccess, WireSessionInput, WireSessionObservationCadence,
};

// ---------------------------------------------------------------------------
// Device program
// ---------------------------------------------------------------------------

/// Admit the carried semantic facts of the complete device program: value
/// identities and generations, the root/dependency graph, companion
/// relations, the initialization and observation axes, broadcast facts,
/// the batch laws, reduced-resource projections, and buffer shapes. Each
/// check runs in order and the first violation fails the whole admission.
pub(crate) fn validate_wire_program(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    let launches: Vec<u32> = wire.launches.iter().map(|launch| launch.id).collect();
    validate_wire_semantic_values(wire)?;
    validate_wire_generations(wire)?;
    validate_wire_graph(wire, &launches)?;
    validate_wire_relations(wire)?;
    validate_wire_axes(wire, &launches)?;
    validate_wire_broadcast_facts(wire)?;
    validate_wire_matmul_batch_facts(wire)?;
    validate_wire_row_softmax_batch_facts(wire)?;
    validate_wire_transpose_batch_facts(wire)?;
    validate_wire_permute_facts(wire)?;
    validate_wire_reduced_projections(wire)?;
    validate_wire_scatter_add_facts(wire)?;
    validate_wire_lane_axes(wire)?;
    validate_wire_buffer_shapes(wire)?;
    Ok(())
}

/// Check permutation facts and the exact non-aliasing input/output ABI.
#[cfg(feature = "kir")]
fn validate_wire_permute_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    use radix_kir_lower::kernel_plan::{CollectionKernelPlan, PermutePlan};
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::Permute(facts) = &kernel.plan else {
            continue;
        };
        let plan = PermutePlan {
            dims: facts.dims.clone(),
            map: facts.map.clone(),
            elements: facts.elements,
            workgroup: facts.workgroup,
        };
        let invalid = || {
            wire_invalid(format!(
                "kernel '{}' carries invalid permute facts or bindings",
                kernel.entry
            ))
        };
        CollectionKernelPlan::Permute(plan)
            .validate()
            .map_err(|_| invalid())?;
        if kernel.resources.len() != 2 {
            return Err(invalid());
        }
        let input = kernel
            .resources
            .iter()
            .find(|r| r.access == WireResourceAccess::Read)
            .ok_or_else(invalid)?;
        let output = kernel
            .resources
            .iter()
            .find(|r| r.access == WireResourceAccess::Write)
            .ok_or_else(invalid)?;
        let mapped: Vec<_> = facts
            .map
            .iter()
            .map(|&axis| facts.dims[axis as usize])
            .collect();
        let launch = &kernel.launch;
        if input.binding == output.binding
            || input.buffer.id == output.buffer.id
            || input.version.shape.as_ref() != Some(&facts.dims)
            || output.version.shape.as_ref() != Some(&mapped)
            || input.version.element_count != facts.elements
            || output.version.element_count != facts.elements
            || input.version.element_ty != output.version.element_ty
            || (launch.workgroup.x, launch.workgroup.y, launch.workgroup.z)
                != (facts.workgroup, 1, 1)
            || (
                launch.dispatch_size.x,
                launch.dispatch_size.y,
                launch.dispatch_size.z,
            ) != (facts.elements, 1, 1)
            || (
                launch.workgroup_count.x,
                launch.workgroup_count.y,
                launch.workgroup_count.z,
            ) != (facts.elements.div_ceil(u64::from(facts.workgroup)), 1, 1)
        {
            return Err(invalid());
        }
    }
    Ok(())
}

/// Without the plan validator, permutation facts must not be admitted unchecked.
#[cfg(not(feature = "kir"))]
fn validate_wire_permute_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        if matches!(kernel.plan, WireCollectionKernelPlan::Permute(_)) {
            return Err(wire_invalid(format!(
                "kernel '{}' carries permute facts requiring KIR validation",
                kernel.entry
            )));
        }
    }
    Ok(())
}

/// Check the shape of the carried domain before interpreting its launch plan.
fn validate_wire_lane_axes(wire: &WireDeviceProgram) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::LaneGrid(plan) = &kernel.plan else {
            continue;
        };
        if let Some(axes) = plan.group_outer_axes
            && (axes == 0 || axes > plan.rank || plan.nested_workgroup.is_some())
        {
            return Err(wire_invalid(format!(
                "kernel '{}' has invalid group axes or nested workgroup",
                kernel.entry
            )));
        }
        if !plan.head_axes.is_empty()
            && (plan.group_outer_axes.is_some() || plan.nested_workgroup.is_some())
        {
            return Err(wire_invalid(format!(
                "kernel '{}' has a cooperative lane product",
                kernel.entry
            )));
        }
        for axis in &plan.head_axes {
            if let super::WireLaneGridAxis::Tensor { resource, axis, .. } = *axis {
                let valid = usize::try_from(resource)
                    .ok()
                    .and_then(|index| kernel.resources.get(index))
                    .is_some_and(|resource| {
                        resource
                            .version
                            .shape
                            .as_ref()
                            .is_none_or(|shape| usize::from(axis) < shape.len())
                    });
                if !valid {
                    return Err(wire_invalid(format!(
                        "kernel '{}' has a lane product axis outside its resources",
                        kernel.entry
                    )));
                }
            }
        }
    }
    Ok(())
}

/// A carried scatter-add plan must satisfy its fact laws and name exactly the
/// three resources it accumulates into: IDs `[T]`, updates `[T, D]`, and
/// result `[V, D]`, bound in that order as read, read, and write.
///
/// The extents are carried, never inferred. A literal extent must be proven by
/// the resource's carried shape vector — an equal flattened count does not
/// prove rank or axes, so a missing or wrong-rank shape is a producer defect.
/// A runtime axis has no wire representation for its rank or literal axes, so
/// a runtime binding cannot prove them either; admission refuses it rather
/// than trusting the flattened-count sentinel alone.
fn validate_wire_scatter_add_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::ScatterAdd(facts) = &kernel.plan else {
            continue;
        };
        if let Err(detail) = facts.validate() {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a scatter-add plan violating its fact laws: {detail}",
                kernel.entry
            )));
        }
        if kernel.resources.len() != 3 {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a scatter-add plan with {} resources; exactly IDs, updates, and result are bound",
                kernel.entry,
                kernel.resources.len()
            )));
        }
        let ids = &kernel.resources[0];
        let updates = &kernel.resources[1];
        let result = &kernel.resources[2];
        if ids.access != WireResourceAccess::Read
            || updates.access != WireResourceAccess::Read
            || result.access != WireResourceAccess::Write
        {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a scatter-add slot set whose access is not read/read/write for IDs/updates/result ({:?}/{:?}/{:?})",
                kernel.entry, ids.access, updates.access, result.access
            )));
        }
        if result.generation == 0 {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a scatter-add result slot at generation 0; the accumulated result is a produced value",
                kernel.entry
            )));
        }
        let element_spelling = scatter_layout_spelling(facts.element_layout);
        let ids_spelling = scatter_layout_spelling(facts.ids_layout);
        for (name, resource, spelling) in [
            ("ids", ids, ids_spelling),
            ("updates", updates, element_spelling),
            ("result", result, element_spelling),
        ] {
            if resource.version.element_ty != spelling {
                return Err(wire_invalid(format!(
                    "kernel '{}' binds scatter-add {name} with element type '{}', but the carried plan requires '{spelling}'",
                    kernel.entry, resource.version.element_ty
                )));
            }
        }
        scatter_binding_matches(kernel.entry.as_str(), "ids", ids, &[facts.id_count])?;
        scatter_binding_matches(
            kernel.entry.as_str(),
            "updates",
            updates,
            &[facts.update_rows, facts.update_cols],
        )?;
        scatter_binding_matches(
            kernel.entry.as_str(),
            "result",
            result,
            &[facts.result_rows, facts.result_cols],
        )?;
    }
    Ok(())
}

/// The wire spelling of a scatter-add carrier layout: IDs are unsigned `u32`,
/// and updates/result share one supported floating-point carrier.
fn scatter_layout_spelling(layout: radix_mir_core::MirScalarLayout) -> &'static str {
    match layout {
        radix_mir_core::MirScalarLayout::U32 => "u32",
        radix_mir_core::MirScalarLayout::F16 => "f16",
        radix_mir_core::MirScalarLayout::Bf16 => "bf16",
        radix_mir_core::MirScalarLayout::F32 => "f32",
        radix_mir_core::MirScalarLayout::F64 => "f64",
        // The plan law admits only u32 ids and the float carriers above; any
        // other layout is named by this spelling so admission still refuses it
        // at the fact-law check.
        _ => "unsupported",
    }
}

/// Require one scatter-add resource to prove its carried rank and extents.
///
/// A literal extent multiplication overflow is refused explicitly, never
/// folded into the runtime case: an oversized all-literal shape is a producer
/// defect, not a launch-time axis.
fn scatter_binding_matches(
    entry: &str,
    name: &str,
    resource: &super::wire::WireDeviceResource,
    extents: &[WireScatterExtent],
) -> Result<(), crate::error::FmirImageError> {
    let mut dims = Vec::with_capacity(extents.len());
    let mut count = 1_u64;
    let mut runtime = false;
    for extent in extents {
        match extent {
            WireScatterExtent::Literal(n) => {
                count = count.checked_mul(*n).ok_or_else(|| {
                    wire_invalid(format!(
                        "kernel '{entry}' binds scatter-add {name} with literal extents {extents:?} whose product overflows u64"
                    ))
                })?;
                dims.push(*n);
            }
            WireScatterExtent::Runtime => runtime = true,
        }
    }
    if runtime {
        if !dims.is_empty() {
            return Err(wire_invalid(format!(
                "kernel '{entry}' binds scatter-add {name} with a mixed literal/runtime extent set; a partially literal rank cannot be proven"
            )));
        }
        return Err(wire_invalid(format!(
            "kernel '{entry}' binds scatter-add {name} with a runtime extent; a runtime-shaped resource carries no shape or rank on the wire, so its rank and literal axes cannot be proven"
        )));
    }
    let Some(shape) = &resource.version.shape else {
        return Err(wire_invalid(format!(
            "kernel '{entry}' binds scatter-add {name} with no carried shape; the literal axes {dims:?} must be proven by the binding shape, because an equal flattened count does not prove rank"
        )));
    };
    if shape != &dims {
        return Err(wire_invalid(format!(
            "kernel '{entry}' binds scatter-add {name} with shape {shape:?}, but the carried plan requires {dims:?}"
        )));
    }
    if resource.version.element_count != count {
        return Err(wire_invalid(format!(
            "kernel '{entry}' binds scatter-add {name} with element count {}, but the carried extents {dims:?} have {count}",
            resource.version.element_count
        )));
    }
    Ok(())
}

/// A carried batched tiled-matmul plan must satisfy the batch law
/// internally: positive M/K/N/tile, positive batch counts, and the argument
/// batch count dividing the receiver's (the prefix share). The fact is
/// carried, never inferred, so admission checks it rather than trusting
/// the producer's arithmetic.
fn validate_wire_matmul_batch_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::BatchedTiledMatMul(plan) = &kernel.plan else {
            continue;
        };
        if plan.m == 0
            || plan.k == 0
            || plan.n == 0
            || plan.tile == 0
            || plan.batch == 0
            || plan.right_batch == 0
            || plan.batch % plan.right_batch != 0
        {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a batched tiled-matmul plan violating the batch law (M={}, K={}, N={}, tile={}, batch={}, right_batch={}); batch and right_batch must be positive and right_batch must divide batch",
                kernel.entry, plan.m, plan.k, plan.n, plan.tile, plan.batch, plan.right_batch
            )));
        }
    }
    Ok(())
}

/// A carried batched row-softmax plan must satisfy the batch law
/// internally: positive batch/width and — when the additive mask count is
/// carried — a positive count dividing `batch · width` (the mask dims are a
/// trailing block of the score dims, so the broadcast read `flat % count`
/// covers exactly the mask buffer). The fact is carried, never inferred.
fn validate_wire_row_softmax_batch_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::BatchedRowSoftmax(plan) = &kernel.plan else {
            continue;
        };
        let total = plan.batch.saturating_mul(plan.width);
        if plan.batch == 0
            || plan.width == 0
            || plan
                .mask_count
                .is_some_and(|count| count == 0 || total % count != 0)
        {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a batched row-softmax plan violating the batch law (batch={}, width={}, mask_count={:?}); batch and width must be positive and a carried mask count must be positive and divide batch·width",
                kernel.entry, plan.batch, plan.width, plan.mask_count
            )));
        }
    }
    Ok(())
}

/// A carried batched transpose plan must satisfy the batch law internally:
/// positive M/N/batch and a dispatch extent tiling exactly `batch·M·N`
/// output elements (the batch folds into the same 1D contract). The fact
/// is carried, never inferred.
fn validate_wire_transpose_batch_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::BatchedTranspose(plan) = &kernel.plan else {
            continue;
        };
        let total = plan.batch.saturating_mul(plan.m).saturating_mul(plan.n);
        if plan.batch == 0 || plan.m == 0 || plan.n == 0 || plan.dispatch_x != total {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a batched transpose plan violating the batch law (batch={}, m={}, n={}, dispatch_x={}); batch, m, and n must be positive and dispatch_x must equal batch·m·n",
                kernel.entry, plan.batch, plan.m, plan.n, plan.dispatch_x
            )));
        }
    }
    Ok(())
}

/// A carried `RankExtensionAdd` fact must be internally consistent: the
/// higher-rank operand is exactly one rank above the lower-rank operand,
/// the lower-rank dims equal the higher-rank trailing dims, and the result
/// is the higher-rank shape. The fact is carried, never inferred.
fn validate_wire_broadcast_facts(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::RankExtensionAdd(fact) = &kernel.plan else {
            continue;
        };
        let (higher, lower) = if fact.lhs_shape.len() >= fact.rhs_shape.len() {
            (&fact.lhs_shape, &fact.rhs_shape)
        } else {
            (&fact.rhs_shape, &fact.lhs_shape)
        };
        if fact.declaration != WireBroadcastDeclaration::RankExtension {
            return Err(wire_invalid(format!(
                "kernel '{}' carries the unsupported broadcast declaration {fact:?}; only rank-extension is admitted (S6-C2 A7)",
                kernel.entry
            )));
        }
        if higher.len() != lower.len() + 1 || lower != &higher[1..] {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a mismatched rank-extension broadcast fact (lhs {:?}, rhs {:?}); the lower-rank dims must equal the higher-rank trailing dims (S6-C2 A7)",
                kernel.entry, fact.lhs_shape, fact.rhs_shape
            )));
        }
        if fact.result_shape != *higher {
            return Err(wire_invalid(format!(
                "kernel '{}' carries a rank-extension broadcast fact whose result shape {:?} does not equal the higher-rank operand shape {:?} (S6-C2 A7)",
                kernel.entry, fact.result_shape, *higher
            )));
        }
    }
    Ok(())
}

/// Admit every carried reduced-resource projection fail-closed.
///
/// The producer-defined mapping is carried, never reconstructed: extents
/// and strides must be positive, plan and write-slot stamps of the same
/// fact must agree, `element_count` must be a positive multiple of
/// `inner_stride`, `axis_extent · inner_stride` must fit in `u64` (the
/// keep-dims consumer divides by that width), and `AxisReduction` admits
/// `Sum` only.
fn validate_wire_reduced_projections(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for resource in wire
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
    {
        let Some(projection) = resource.version.reduced_projection else {
            continue;
        };
        validate_carried_reduced_projection(
            &format!("buffer '{}'", resource.buffer.name),
            resource.version.element_count,
            projection,
        )?;
    }
    for result in &wire.results {
        let Some(projection) = result.version.reduced_projection else {
            continue;
        };
        validate_carried_reduced_projection(
            &format!("result buffer '{}'", result.buffer.name),
            result.version.element_count,
            projection,
        )?;
    }
    for kernel in &wire.kernels {
        let WireCollectionKernelPlan::AxisReduction(plan) = &kernel.plan else {
            continue;
        };
        // Only `Sum` is emitted today. When an emitter lands another
        // axis-reduction op, extend this allow-list in lockstep with the
        // emitter and the faber boundary. `Mean` is tree-reduction-only.
        if plan.op != WireReduceOp::Sum {
            return Err(not_yet(format!(
                "kernel '{}' carries an axis-reduction plan with op {:?}; only Sum is emitted today, a non-Sum op would hit an unimplemented emitter path (council-13 cxo CB-W8)",
                kernel.entry, plan.op
            )));
        }
        let projection = plan.projection;
        if projection.axis_extent < 1 || projection.inner_stride < 1 {
            return Err(wire_invalid(format!(
                "kernel '{}' carries an axis-reduction plan with a non-positive reduced-resource projection ({projection:?}); the mapping is carried positive (council-8 CB-3)",
                kernel.entry
            )));
        }
        if projection
            .axis_extent
            .checked_mul(projection.inner_stride)
            .is_none()
        {
            return Err(wire_invalid(format!(
                "kernel '{}' carries an axis-reduction plan whose reduced-resource projection {projection:?} saturates u64 (axis_extent · inner_stride overflows); a saturated block width cannot address a real reduction (council-13 cxo CB-W8)",
                kernel.entry
            )));
        }
        for resource in &kernel.resources {
            if !matches!(
                resource.access,
                WireResourceAccess::Write | WireResourceAccess::ReadWrite
            ) {
                continue;
            }
            if let Some(carried) = resource.version.reduced_projection
                && carried != projection
            {
                return Err(wire_invalid(format!(
                    "kernel '{}' carries an axis-reduction plan projection {projection:?} that disagrees with the reduced output buffer's carried projection {carried:?}; the same fact must agree everywhere it is stamped (council-8 CB-3)",
                    kernel.entry
                )));
            }
        }
    }
    Ok(())
}

/// One carried projection must be positive, its buffer count a positive
/// multiple of `inner_stride`, and its block width representable in `u64`.
/// Positivity is checked before the modulus so a zero stride cannot panic.
fn validate_carried_reduced_projection(
    carrier: &str,
    element_count: u64,
    projection: WireReducedProjection,
) -> Result<(), crate::error::FmirImageError> {
    if projection.axis_extent < 1 || projection.inner_stride < 1 {
        return Err(wire_invalid(format!(
            "{carrier} carries a reduced-resource projection with a non-positive axis extent or inner stride ({projection:?}); the mapping is carried positive (council-8 CB-3)"
        )));
    }
    if element_count < 1 {
        return Err(wire_invalid(format!(
            "{carrier} carries a reduced-resource projection on a zero-element buffer ({element_count} elements, {projection:?}); a zero-count reduced buffer cannot address a real reduction (council-13 cxo CB-W8)"
        )));
    }
    if projection
        .axis_extent
        .checked_mul(projection.inner_stride)
        .is_none()
    {
        return Err(wire_invalid(format!(
            "{carrier} carries a reduced-resource projection whose block width saturates u64 ({projection:?}: axis_extent · inner_stride overflows); a saturated block width cannot address a real reduction (council-13 cxo CB-W8)"
        )));
    }
    if !element_count.is_multiple_of(projection.inner_stride) {
        return Err(wire_invalid(format!(
            "{carrier} element count {element_count} is not divisible by its carried projection's inner stride {} ({projection:?}); the keep-dims mapping cannot address the buffer (council-8 CB-3)",
            projection.inner_stride
        )));
    }
    Ok(())
}

/// Admit every carried parameter shape vector fail-closed: the dims are
/// the producer-stamped declaration-order fact, and their product must
/// equal the carried `element_count` — the vector and the count are two
/// views of one declaration, so a disagreement is a producer defect,
/// never a consumer inference.
fn validate_wire_buffer_shapes(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    let rows = wire
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .map(|resource| (&resource.buffer.name, &resource.version))
        .chain(
            wire.results
                .iter()
                .map(|result| (&result.buffer.name, &result.version)),
        );
    for (name, version) in rows {
        let Some(shape) = &version.shape else {
            continue;
        };
        let product = shape
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim));
        if product != Some(version.element_count) {
            return Err(wire_invalid(format!(
                "buffer '{name}' carries shape {shape:?} whose product does not equal its element count {} (the wire-shape widening); a carried shape that disagrees with the flattened count is a producer defect",
                version.element_count
            )));
        }
    }
    Ok(())
}

/// Unique semantic-value identities: never two origins for one id, never
/// two ids for one origin; every buffer reference names a declared value;
/// one buffer holds one value.
fn validate_wire_semantic_values(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    for left in &wire.semantic_values {
        for right in &wire.semantic_values {
            if left.id == right.id && left != right {
                return Err(wire_invalid(format!(
                    "semantic value id {} is declared with conflicting facts ({} vs {})",
                    left.id, left.name, right.name
                )));
            }
            if left.id != right.id && left.origin == right.origin {
                return Err(wire_invalid(format!(
                    "semantic values {} and {} both derive from origin {left:?}; distinct values must derive from distinct carried facts",
                    left.id, right.id
                )));
            }
        }
    }
    let buffers = wire_buffers(wire);
    for buffer in &buffers {
        let value = buffer.semantic_value;
        if !wire.semantic_values.iter().any(|row| row.id == value) {
            return Err(wire_invalid(format!(
                "buffer {} references semantic value {value}, which is never declared",
                buffer.id
            )));
        }
    }
    for left in &buffers {
        for right in &buffers {
            if left.id == right.id && left.semantic_value != right.semantic_value {
                return Err(wire_invalid(format!(
                    "buffer {} holds semantic values {} and {}; one buffer holds one value",
                    left.id, left.semantic_value, right.semantic_value
                )));
            }
        }
    }
    Ok(())
}

/// Each write slot carries one nonzero producer generation. A read
/// consumes its carried generation, with generation 0 reserved for the
/// separately initialized initial value; a read-write slot produces a
/// nonzero generation and consumes the previous one. Nonzero reads require
/// their producer dependency, and only generation 0 may be supplied by an
/// initialization fact.
fn validate_wire_generations(wire: &WireDeviceProgram) -> Result<(), crate::error::FmirImageError> {
    for kernel in &wire.kernels {
        for resource in &kernel.resources {
            if resource.generation == 0 && resource.access != WireResourceAccess::Read {
                return Err(wire_invalid(format!(
                    "a write or read-write slot on buffer {} carries generation 0 (reserved for an initialized initial read)",
                    resource.buffer.id,
                )));
            }
        }
    }
    validate_wire_producer_uniqueness(wire)?;
    // A read consumes its generation; a read-write consumes the previous
    // generation. Every consumed generation is produced by a different slot
    // or covered by the buffer's initialization policy.
    for (kernel_index, kernel) in wire.kernels.iter().enumerate() {
        for (slot_index, resource) in kernel.resources.iter().enumerate() {
            let value = resource.buffer.semantic_value;
            let consumed: Option<u32> = match resource.access {
                WireResourceAccess::Read => Some(resource.generation),
                WireResourceAccess::ReadWrite => Some(resource.generation - 1),
                WireResourceAccess::Write => None,
            };
            let Some(consumed) = consumed else {
                continue;
            };
            let producer_kernel = wire
                .kernels
                .iter()
                .enumerate()
                .flat_map(|(other_kernel, other_unit)| {
                    other_unit.resources.iter().enumerate().filter_map(
                        move |(other_slot, other)| {
                            if (other_kernel != kernel_index || other_slot != slot_index)
                                && other.buffer.semantic_value == value
                                && other.generation == consumed
                                && matches!(
                                    other.access,
                                    WireResourceAccess::Write | WireResourceAccess::ReadWrite
                                )
                            {
                                Some(other_kernel)
                            } else {
                                None
                            }
                        },
                    )
                })
                .next();
            if let Some(producer_kernel) = producer_kernel {
                let producer_launch = wire
                    .launches
                    .iter()
                    .find(|launch| launch.kernel_index as usize == producer_kernel)
                    .map(|launch| launch.id)
                    .ok_or_else(|| {
                        wire_invalid(format!(
                            "buffer {} reads semantic value {value} generation {consumed} from a producer kernel with no launch (F2)",
                            resource.buffer.id
                        ))
                    })?;
                let consumer_launch = wire
                    .launches
                    .iter()
                    .find(|launch| launch.kernel_index as usize == kernel_index)
                    .map(|launch| launch.id)
                    .ok_or_else(|| {
                        wire_invalid(format!(
                            "buffer {} reads semantic value {value} generation {consumed} from a consumer kernel with no launch (F2)",
                            resource.buffer.id
                        ))
                    })?;
                if producer_launch == consumer_launch {
                    return Err(wire_invalid(format!(
                        "buffer {} reads semantic value {value} generation {consumed} from a write in the same launch {}; the read must consume the prior generation (F2)",
                        resource.buffer.id, producer_launch
                    )));
                }
                if !wire.dependencies.iter().any(|edge| {
                    edge.producer == producer_launch
                        && edge.consumer == consumer_launch
                        && edge.buffer == resource.buffer.id
                        && edge.version == resource.version.version
                }) {
                    return Err(wire_invalid(format!(
                        "buffer {} reads semantic value {value} generation {consumed} from launch {producer_launch}, but launch {consumer_launch} has no producer dependency edge (F3)",
                        resource.buffer.id
                    )));
                }
                continue;
            }
            let init_defined = consumed == 0
                && wire_buffer_init_policy(wire, resource.buffer.id).is_some_and(|policy| {
                    matches!(
                        policy,
                        WireInitializationPolicy::HostProvided | WireInitializationPolicy::ZeroFill
                    )
                });
            if !init_defined {
                return Err(wire_invalid(format!(
                    "buffer {} reads semantic value {value} generation {consumed}, which no launch produces and no initialization defines (incomplete input)",
                    resource.buffer.id
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    pub(crate) static PRODUCER_INDEX_OPERATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Each (semantic value, generation) pair has at most one producer: two
/// distinct write/read-write slots may not claim the same pair. A second
/// producer would make a read's data flow ambiguous, so a later write must
/// mint a new generation.
fn validate_wire_producer_uniqueness(
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    // Keep the first occurrence of each pair and the smallest conflicting
    // first position. The first duplicate encountered need not be the pair
    // selected by the original lexicographic scan (e.g. A, B, B, A).
    let mut first = BTreeMap::new();
    let mut conflict = None;
    for (kernel, unit) in wire.kernels.iter().enumerate() {
        for (slot, resource) in unit.resources.iter().enumerate() {
            if !matches!(
                resource.access,
                WireResourceAccess::Write | WireResourceAccess::ReadWrite
            ) {
                continue;
            }
            #[cfg(test)]
            PRODUCER_INDEX_OPERATIONS.with(|count| count.set(count.get() + 1));
            let key = (resource.buffer.semantic_value, resource.generation);
            let position = (kernel, slot);
            match first.entry(key) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(position);
                }
                std::collections::btree_map::Entry::Occupied(entry) => {
                    let initial = *entry.get();
                    if conflict
                        .as_ref()
                        .is_none_or(|(prior, _, _)| initial < *prior)
                    {
                        conflict = Some((initial, position, key));
                    }
                }
            }
        }
    }
    if let Some(((kernel, slot), (other_kernel, other_slot), (value, generation))) = conflict {
        return Err(wire_invalid(format!(
            "semantic value {value} generation {generation} has a second producer (kernels {kernel}/{other_kernel}, slots {slot}/{other_slot}); a later write is a new generation"
        )));
    }
    Ok(())
}

/// Legal, unique, non-empty roots; well-formed, duplicate-free, acyclic
/// dependencies; every generation producer reachable from a root.
fn validate_wire_graph(
    wire: &WireDeviceProgram,
    launches: &[u32],
) -> Result<(), crate::error::FmirImageError> {
    if wire.roots.is_empty() && !wire.launches.is_empty() {
        return Err(wire_invalid(
            "the program declares launches but no execution root (F3: roots are carried, never inferred)"
                .to_owned(),
        ));
    }
    let launch_set: HashSet<u32> = launches.iter().copied().collect();
    let mut root_counts = HashMap::new();
    for root in &wire.roots {
        *root_counts.entry(*root).or_insert(0usize) += 1;
    }
    for root in &wire.roots {
        if !launch_set.contains(root) {
            return Err(wire_invalid(format!(
                "root {root} is not a declared launch"
            )));
        }
        if root_counts[root] > 1 {
            return Err(wire_invalid(format!(
                "root {root} is declared more than once"
            )));
        }
    }
    let mut counts = HashMap::new();
    let mut adjacency: HashMap<u32, Vec<u32>> = HashMap::new();
    for edge in &wire.dependencies {
        *counts
            .entry((edge.producer, edge.consumer, edge.buffer, edge.version))
            .or_insert(0usize) += 1;
        adjacency
            .entry(edge.producer)
            .or_default()
            .push(edge.consumer);
    }
    for edge in &wire.dependencies {
        if edge.producer == edge.consumer {
            return Err(wire_invalid(format!(
                "dependency edge runs from launch {} to itself",
                edge.producer
            )));
        }
        if !launch_set.contains(&edge.producer) {
            return Err(wire_invalid(format!(
                "dependency edge names producer launch {}, which does not exist",
                edge.producer
            )));
        }
        if !launch_set.contains(&edge.consumer) {
            return Err(wire_invalid(format!(
                "dependency edge names consumer launch {}, which does not exist",
                edge.consumer
            )));
        }
        if counts[&(edge.producer, edge.consumer, edge.buffer, edge.version)] > 1 {
            return Err(wire_invalid(format!(
                "dependency edge {} → {} is declared more than once",
                edge.producer, edge.consumer
            )));
        }
    }
    reject_wire_dependency_cycles(wire, &adjacency)?;
    // A generation producer hanging off the graph could never be scheduled.
    let producers: Vec<u32> = wire
        .launches
        .iter()
        .filter(|launch| {
            wire.kernels
                .get(launch.kernel_index as usize)
                .is_some_and(|kernel| {
                    kernel.resources.iter().any(|resource| {
                        matches!(
                            resource.access,
                            WireResourceAccess::Write | WireResourceAccess::ReadWrite
                        )
                    })
                })
        })
        .map(|launch| launch.id)
        .collect();
    let reachable = wire_reachable_from_roots(wire, &adjacency);
    for producer in &producers {
        if !reachable.contains(producer) {
            return Err(wire_invalid(format!(
                "launch {producer} produces a value but is not reachable from any root (missing dependency)"
            )));
        }
    }
    Ok(())
}

/// Traverse ordered outgoing edges once per reachable launch.
fn wire_reachable_from_roots(
    wire: &WireDeviceProgram,
    adjacency: &HashMap<u32, Vec<u32>>,
) -> HashSet<u32> {
    let mut seen: HashSet<u32> = wire.roots.iter().copied().collect();
    let mut frontier = wire.roots.clone();
    while let Some(current) = frontier.pop() {
        if let Some(consumers) = adjacency.get(&current) {
            for &consumer in consumers {
                if seen.insert(consumer) {
                    frontier.push(consumer);
                }
            }
        }
    }
    seen
}

/// Iterative depth-first search preserves edge order and the original cycle diagnostic.
fn reject_wire_dependency_cycles(
    wire: &WireDeviceProgram,
    adjacency: &HashMap<u32, Vec<u32>>,
) -> Result<(), crate::error::FmirImageError> {
    let mut visited = HashSet::new();
    let mut on_stack = HashSet::new();
    for edge in &wire.dependencies {
        if visited.contains(&edge.producer) {
            continue;
        }
        visited.insert(edge.producer);
        on_stack.insert(edge.producer);
        let mut stack = vec![(edge.producer, 0usize)];
        while let Some((node, next)) = stack.last_mut() {
            let children = adjacency.get(node).map(Vec::as_slice).unwrap_or(&[]);
            if *next == children.len() {
                on_stack.remove(node);
                stack.pop();
                continue;
            }
            let child = children[*next];
            *next += 1;
            if on_stack.contains(&child) {
                return Err(wire_invalid(format!(
                    "dependency graph contains a cycle through launch {}",
                    edge.producer
                )));
            }
            if visited.insert(child) {
                on_stack.insert(child);
                stack.push((child, 0));
            }
        }
    }
    Ok(())
}

/// Relation rows are unique per primal and internally well-formed;
/// duplicate or contradictory rows fail admission.
fn validate_wire_relations(wire: &WireDeviceProgram) -> Result<(), crate::error::FmirImageError> {
    for relation in &wire.relations {
        if relation.primal == relation.companion {
            return Err(wire_invalid(format!(
                "relation row for primal {} declares the same function as companion",
                relation.primal
            )));
        }
        let mut positions: Vec<u32> = Vec::new();
        for selected in &relation.selected_inputs {
            if positions.contains(&selected.position) {
                return Err(wire_invalid(format!(
                    "relation row for primal {} repeats selected-input position {}",
                    relation.primal, selected.position
                )));
            }
            positions.push(selected.position);
        }
        let mut output_positions: Vec<u32> = Vec::new();
        for selected in &relation.selected_outputs {
            if output_positions.contains(&selected.position) {
                return Err(wire_invalid(format!(
                    "relation row for primal {} repeats selected-output position {}",
                    relation.primal, selected.position
                )));
            }
            output_positions.push(selected.position);
        }
    }
    for relation in &wire.relations {
        if wire
            .relations
            .iter()
            .filter(|candidate| candidate.primal == relation.primal)
            .count()
            > 1
        {
            return Err(wire_invalid(format!(
                "relation rows for primal {} are duplicate or contradictory",
                relation.primal
            )));
        }
    }
    Ok(())
}

/// Initialization facts agree per buffer (an independent axis); every
/// observation names a real launch; results are declared observation
/// points — every result row carries an explicit observation fact whose
/// boundary is the producing launch (a result whose observation contradicts
/// its producer is "without an explicit observation fact" and fails
/// closed).
fn validate_wire_axes(
    wire: &WireDeviceProgram,
    launches: &[u32],
) -> Result<(), crate::error::FmirImageError> {
    // The init axis is a single fact per buffer, never derived from role
    // or lifetime.
    for resource in wire
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
    {
        let policy = resource.initialization;
        if wire_buffer_init_policy(wire, resource.buffer.id).is_some_and(|first| first != policy) {
            return Err(wire_invalid(format!(
                "buffer {} declares conflicting initialization policies",
                resource.buffer.id
            )));
        }
    }
    for result in &wire.results {
        if !launches.contains(&result.observation.at_launch) {
            return Err(wire_invalid(format!(
                "result on buffer {} names observation launch {}, which does not exist",
                result.buffer.id, result.observation.at_launch
            )));
        }
        // A result whose observation contradicts its producer is a
        // writable intermediate exposed without an explicit observation
        // fact.
        if result.observation.at_launch != result.produced_by {
            return Err(wire_invalid(format!(
                "result on buffer {} names producing launch {}, but its observation fact names launch {}; a result is a declared observation point at its producing launch",
                result.buffer.id, result.produced_by, result.observation.at_launch
            )));
        }
        // Declared cadence is the only authority for readback timing.
        // PerStep names an ObservationPoint; EndOfRun names PerStep or
        // PerProgram. Never infer timing from shape or role.
        match result.observation.cadence {
            WireObservationCadence::PerStep
                if result.buffer.lifetime != WireBufferLifetime::ObservationPoint =>
            {
                return Err(wire_invalid(format!(
                    "result on buffer {} declares a per-step observation cadence, but the buffer's lifetime class is {}; a per-step readback names an observation-point buffer",
                    result.buffer.id,
                    result.buffer.lifetime.spelling()
                )));
            }
            WireObservationCadence::EndOfRun
                if !matches!(
                    result.buffer.lifetime,
                    WireBufferLifetime::PerStep | WireBufferLifetime::PerProgram
                ) =>
            {
                return Err(wire_invalid(format!(
                    "result on buffer {} declares an end-of-run observation cadence, but the buffer's lifetime class is {}; an end-of-run readback names a per-step or per-program buffer",
                    result.buffer.id,
                    result.buffer.lifetime.spelling()
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// The distinct buffers referenced by the program, in first-reference order.
fn wire_buffers(wire: &WireDeviceProgram) -> Vec<WireBufferIdentity> {
    let mut buffers: Vec<WireBufferIdentity> = Vec::new();
    for kernel in &wire.kernels {
        for resource in &kernel.resources {
            if !buffers.iter().any(|buffer| buffer.id == resource.buffer.id) {
                buffers.push(resource.buffer.clone());
            }
        }
    }
    for result in &wire.results {
        if !buffers.iter().any(|buffer| buffer.id == result.buffer.id) {
            buffers.push(result.buffer.clone());
        }
    }
    buffers
}

/// The first initialization policy declared for a buffer, if any.
fn wire_buffer_init_policy(
    wire: &WireDeviceProgram,
    buffer: u32,
) -> Option<WireInitializationPolicy> {
    wire.kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .find(|resource| resource.buffer.id == buffer)
        .map(|resource| resource.initialization)
}

/// Wrap a broken-rule detail as the structured wire-program diagnostic.
fn wire_invalid(detail: String) -> crate::error::FmirImageError {
    crate::error::FmirImageError::WireProgramInvalid { detail }
}

/// A valid feature this crate has not implemented yet.
///
/// The detail is a rendered argument of the wire-program diagnostic, so the
/// `_not_yet` suffix is appended to it: a consumer reading the `detail` fact
/// can tell the gap from a broken-rule refusal.
fn not_yet(detail: String) -> crate::error::FmirImageError {
    wire_invalid(format!("{detail}_not_yet"))
}

// ---------------------------------------------------------------------------
// Distributed section
// ---------------------------------------------------------------------------

/// Admit the optional distributed section against the carried
/// single-device program: every placement names a declared semantic value
/// and a referenced buffer, every byte contract is positive, and the
/// logical-plan hash uses the canonical `sha256:<64-hex>` spelling.
pub(crate) fn validate_wire_distributed_section(
    section: &FmirDistributedExecutionSection,
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    if !section
        .logical_distributed_plan_hash
        .starts_with(SHA256_IDENTITY_PREFIX)
    {
        return Err(distributed_invalid(format!(
            "distributed section declares a logical-plan hash without the `{SHA256_IDENTITY_PREFIX}` prefix ({}); the hash spelling is frozen (MD2-H1)",
            section.logical_distributed_plan_hash
        )));
    }
    let digest = &section.logical_distributed_plan_hash[SHA256_IDENTITY_PREFIX.len()..];
    if digest.len() != 64 || !digest.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(distributed_invalid(format!(
            "distributed section declares a logical-plan hash with a non-canonical digest ({}); expected `sha256:` + 64 hex digits",
            section.logical_distributed_plan_hash
        )));
    }

    let buffers = wire_buffers(wire);
    for fact in &section.declared_placement {
        if !wire
            .semantic_values
            .iter()
            .any(|value| value.id == fact.value)
        {
            return Err(distributed_invalid(format!(
                "declared placement fact names semantic value {}, which the single-device program never declares (F1)",
                fact.value
            )));
        }
        if !buffers.iter().any(|buffer| buffer.id == fact.buffer) {
            return Err(distributed_invalid(format!(
                "declared placement fact names buffer {}, which the single-device program never references",
                fact.buffer
            )));
        }
        if fact.byte_count == 0 {
            return Err(distributed_invalid(format!(
                "declared placement fact for semantic value {} carries byte count 0 — no byte/shape contract (exit-gate bullet 2)",
                fact.value
            )));
        }
    }
    Ok(())
}

/// Wrap a broken-rule detail as the structured distributed-section
/// diagnostic.
fn distributed_invalid(detail: String) -> crate::error::FmirImageError {
    crate::error::FmirImageError::DistributedSectionInvalid { detail }
}

// ---------------------------------------------------------------------------
// Session section
// ---------------------------------------------------------------------------

/// Admit the optional cadence/session section against the carried
/// single-device program. Admission inspects the delivered session facts,
/// never a self-declared hash.
pub(crate) fn validate_wire_session_section(
    section: &FmirSessionSection,
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    let kv = &section.kv_layout;
    // Zero checks name the field and its spelled kind so each diagnostic
    // stays verbatim (`zero-slot`, `zero-context`, `zero-layer`, `zero-head`,
    // `zero-dim`).
    for (field, kind, value) in [
        ("slots", "slot", kv.slots),
        ("context_length", "context", kv.context_length),
        ("layer_count", "layer", kv.layer_count),
        ("kv_head_count", "head", kv.kv_head_count),
        ("head_dim", "dim", kv.head_dim),
    ] {
        if value == 0 {
            return Err(session_invalid(format!(
                "kv layout declares `{field}` 0; a zero-{kind} layout is not a layout (it would silently produce a zero-byte KV)"
            )));
        }
    }
    if !matches!(kv.dtype, WireKvCacheDtype::F32) {
        return Err(session_invalid(format!(
            "kv layout declares dtype {kv:?}; the dtype surface is closed to f32 (a dtype change is a contract revision, never a silent widening)"
        )));
    }
    validate_session_schedule(
        &section.inputs,
        &section.invocation_modes,
        section.observation_cadence,
        wire,
    )
}

/// Admit the session's workload schedule against the carried single-device
/// program: invocation modes are present and unique, input slots are unique
/// and resolve to declared buffers, each input's update cadence is
/// consistent with its buffer's lifetime and initialization policy, and a
/// scalar-decode mode forces per-invocation observation (its full-vocab
/// logits are sampled host-side on every invocation).
fn validate_session_schedule(
    inputs: &[WireSessionInput],
    invocation_modes: &[WireInvocationMode],
    observation_cadence: WireSessionObservationCadence,
    wire: &WireDeviceProgram,
) -> Result<(), crate::error::FmirImageError> {
    if invocation_modes.is_empty() {
        return Err(session_invalid(
            "session declares no invocation mode; a session that executes no workload mode is a contradiction"
                .to_owned(),
        ));
    }
    for (index, mode) in invocation_modes.iter().enumerate() {
        if invocation_modes[index + 1..].contains(mode) {
            return Err(session_invalid(format!(
                "session declares invocation mode {} more than once",
                mode.spelling()
            )));
        }
    }
    let buffers = wire_buffers(wire);
    for (index, input) in inputs.iter().enumerate() {
        if inputs[index + 1..]
            .iter()
            .any(|other| other.slot == input.slot)
        {
            return Err(session_invalid(format!(
                "session declares input slot {} more than once; one cadence per slot",
                input.slot
            )));
        }
        if !buffers.iter().any(|buffer| buffer.id == input.slot) {
            return Err(session_invalid(format!(
                "session input slot {} does not resolve against a buffer the carried single-device program declares",
                input.slot
            )));
        }
    }
    for input in inputs {
        let Some(buffer) = buffers.iter().find(|buffer| buffer.id == input.slot) else {
            continue;
        };
        match input.cadence {
            WireInputUpdateCadence::Resident
                if buffer.lifetime != WireBufferLifetime::PerProgram =>
            {
                return Err(session_invalid(format!(
                    "session input slot {} (buffer '{}') declares cadence resident, but the buffer is {}; a resident input is uploaded once at session creation and lives for the session (per-program)",
                    input.slot,
                    buffer.name,
                    buffer.lifetime.spelling()
                )));
            }
            WireInputUpdateCadence::PerInvocation
                if buffer.lifetime == WireBufferLifetime::PerProgram
                    && wire_buffer_init_policy(wire, buffer.id)
                        == Some(WireInitializationPolicy::HostProvided) =>
            {
                return Err(session_invalid(format!(
                    "session input slot {} (buffer '{}') declares cadence per_invocation, but the buffer is a once-init per-program host-provided buffer; a per-invocation cadence on a once-init buffer is the SingleRun re-copy semantic the GI4-1 discovery proved infeasible (weights would re-upload per invocation)",
                    input.slot, buffer.name
                )));
            }
            _ => {}
        }
    }
    if invocation_modes.contains(&WireInvocationMode::ScalarDecode)
        && observation_cadence != WireSessionObservationCadence::PerInvocation
    {
        return Err(session_invalid(format!(
            "session executes {} (a one-token decode step) but declares observation cadence {}; per-token decode reads back its observation per token (the full-vocab logits are sampled host-side on every invocation)",
            WireInvocationMode::ScalarDecode.spelling(),
            observation_cadence.spelling()
        )));
    }
    Ok(())
}

/// Wrap a broken-rule detail as the structured session-section diagnostic.
fn session_invalid(detail: String) -> crate::error::FmirImageError {
    crate::error::FmirImageError::SessionSectionInvalid { detail }
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;
