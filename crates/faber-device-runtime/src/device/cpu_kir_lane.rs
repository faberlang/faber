//! The CPU session's check of a lane kernel's stage bindings (design unit 9b).
//!
//! A lane-grid kernel launches on the CPU device through the same KIR program the GPUs launch
//! (`radix_kir_lower::lane`, printed with the Cranelift printer), bound by the session from the
//! call's shapes: the KIR stage binds only what its program reads (the parameters in binding
//! order, the extents it uses), and its dispatch record states its launch. Nothing about the
//! older chunk layout (the parameters, then an extent for every axis of every tensor, then the
//! fault record) is carried over; what the two paths share is the machine entry, the chunk
//! contract of `radix_device_cpu::native`, and the status words.
//!
//! A recoverable throw or a checked site reports its site: the stage binds the fault record the
//! session reserves (`BindingSource::FaultRecord`), its status names the site and the native
//! boundary writes the KIR record the session delivers from (`cpu_kir::signature_of`).

use super::element::resource_is_tensor;
use super::kir_target::lane_resource_elems;
use radix_kir::param::Param;
use radix_kir::types::{ElemType, ScalarType, Type as KirType};
use radix_kir_lower::KernelUnit;

/// Whether `binding` names a bit-packed tensor resource in
/// both `unit` and `signature`, whose KIR representation is a `u32` word
/// buffer and whose dispatcher representation is `ScalarKind::PackedWord`.
fn is_packed_tensor(
    unit: &KernelUnit,
    signature: &radix_mir::MirKernelSignature,
    types: &radix::module::semantic::TypeTable,
    binding: u32,
) -> bool {
    let Some(unit_resource) = unit
        .resources
        .iter()
        .find(|resource| resource.binding.binding == binding)
    else {
        return false;
    };
    let Some(sig_resource) = signature.resources_by_binding().find(|resource| {
        resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer
            && resource.binding == binding
    }) else {
        return false;
    };
    let unit_ty = unit_resource.version.element_ty.semantic_id();
    let sig_ty = sig_resource.element_ty.semantic_id();
    let same_int = radix_mir_values::dense::packed_int_of_type(types, unit_ty)
        .zip(radix_mir_values::dense::packed_int_of_type(types, sig_ty))
        .is_some_and(|(a, b)| a == b);
    let same_float = radix_mir_values::dense::packed_float_of_type(types, unit_ty)
        .zip(radix_mir_values::dense::packed_float_of_type(types, sig_ty))
        .is_some_and(|(a, b)| a == b);
    resource_is_tensor(unit_resource) && (same_int || same_float)
}

/// Verify that a bit-packed tensor buffer is strictly
/// read-only across the KIR parameter, the unit resource, and the MIR
/// signature resource.
fn check_packed_read_only(
    unit: &KernelUnit,
    signature: &radix_mir::MirKernelSignature,
    name: &str,
    binding: u32,
    access: radix_kir::param::Access,
) -> Result<(), String> {
    let unit_read_only = unit
        .resources
        .iter()
        .find(|resource| resource.binding.binding == binding)
        .is_some_and(|resource| resource.access == radix_mir::MirKernelResourceAccess::Read);
    let sig_read_only = signature
        .resources_by_binding()
        .find(|resource| {
            resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer
                && resource.binding == binding
        })
        .is_some_and(|resource| resource.access == radix_mir::MirKernelResourceAccess::Read);
    if access != radix_kir::param::Access::Read || !unit_read_only || !sig_read_only {
        return Err(format!("packed buffer `{name}` must be read-only"));
    }
    Ok(())
}

/// Check that the stage's parameters are the unit's resources, so the session can bind the stage
/// from the call: each names a resource by its MIR binding, and each buffer's cell is the one the
/// dispatcher binds for that resource.
pub fn check_bindings(
    unit: &KernelUnit,
    signature: &radix_mir::MirKernelSignature,
    program: &radix_kir::Program,
    types: &radix::module::semantic::TypeTable,
) -> Result<(), String> {
    let cells = lane_resource_elems(unit, types);
    let binding_of = |name: &str| -> Option<u32> {
        let binding: u32 = name.strip_prefix('b')?.parse().ok()?;
        unit.resources
            .iter()
            .any(|resource| resource.binding.binding == binding)
            .then_some(binding)
    };
    for stage in &program.stages {
        for param in stage.params() {
            match param {
                Param::Buffer {
                    name, elem, access, ..
                } => {
                    let binding = binding_of(name)
                        .ok_or_else(|| format!("buffer `{name}` is no resource of the unit"))?;
                    match elem {
                        ElemType::Value(KirType::Scalar(cell)) => {
                            if cells.get(&binding) != Some(cell) {
                                if *cell == ScalarType::U32
                                    && is_packed_tensor(unit, signature, types, binding)
                                {
                                    check_packed_read_only(
                                        unit, signature, name, binding, *access,
                                    )?;
                                } else {
                                    return Err(format!(
                                        "buffer `{name}` is a {cell} cell but the dispatcher binds {:?}",
                                        cells.get(&binding)
                                    ));
                                }
                            }
                        }
                        ElemType::Packed(_) => {
                            let Some(resource) = signature.resources_by_binding().find(|r| {
                                r.kind == radix_mir::MirKernelResourceKind::StorageBuffer
                                    && r.binding == binding
                            }) else {
                                return Err(format!(
                                    "packed buffer `{name}` has no storage resource in the unit"
                                ));
                            };
                            if *access != radix_kir::param::Access::Read
                                || resource.access != radix_mir::MirKernelResourceAccess::Read
                            {
                                return Err(format!("packed buffer `{name}` must be read-only"));
                            }
                            let mut elem_ty = resource.element_ty.semantic_id();
                            while let radix_types::Type::Alias(_, inner) = types.get(elem_ty) {
                                elem_ty = *inner;
                            }
                            if !matches!(types.get(elem_ty), radix_types::Type::Struct(_)) {
                                return Err(format!(
                                    "packed buffer `{name}` is not a record element"
                                ));
                            }
                        }
                        _ => return Err(format!("buffer `{name}` is not a scalar cell")),
                    }
                }
                // A record parameter is a genus argument of the call: one
                // argument holding the packed bytes of its layout.
                Param::Scalar {
                    name,
                    ty: KirType::Record(record),
                } => {
                    let binding: Option<u32> = name.strip_prefix('b').and_then(|n| n.parse().ok());
                    let genus = binding.and_then(|binding| {
                        signature.resources_by_binding().find(|resource| {
                            resource.binding == binding
                                && matches!(
                                    resource.kind,
                                    radix_mir::MirKernelResourceKind::StructParam { size_bytes }
                                        if size_bytes == record.size
                                )
                        })
                    });
                    if genus.is_none() {
                        return Err(format!(
                            "record `{name}` is no genus parameter of the unit, or its size differs"
                        ));
                    }
                }
                Param::Scalar { name, ty } => {
                    let binding = binding_of(name)
                        .ok_or_else(|| format!("scalar `{name}` is no resource of the unit"))?;
                    let KirType::Scalar(cell) = ty else {
                        return Err(format!("scalar `{name}` is not a scalar cell"));
                    };
                    if cells.get(&binding) != Some(cell) {
                        return Err(format!(
                            "scalar `{name}` is a {cell} but the dispatcher binds {:?}",
                            cells.get(&binding)
                        ));
                    }
                }
                Param::Extent { buffer, .. } => {
                    binding_of(buffer).ok_or_else(|| {
                        format!("extent of `{buffer}` is no resource of the unit")
                    })?;
                }
                Param::Range { name } => {
                    return Err(format!("it binds the window `{name}`"));
                }
                Param::SlabOrigin { buffer } => {
                    return Err(format!("it binds a slab origin for `{buffer}`"));
                }
                Param::Constants { slots, .. } => {
                    for slot in slots {
                        match slot {
                            radix_kir::param::ConstantSlot::Window(_) => {}
                            radix_kir::param::ConstantSlot::SlabOrigin { buffer } => {
                                binding_of(buffer).ok_or_else(|| {
                                    format!(
                                        "constants slot for `{buffer}`, which is no resource of the unit"
                                    )
                                })?;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
