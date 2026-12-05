//! Agreement checks for carried kernel plans and resource snapshots against freshly derived facts.
//!
//! The device-program constructor stores a recipe and buffer slots so later consumers need not
//! reconstruct program connectivity. These predicates compare that carried data to a plan or ABI
//! signature derived from the same typed MIR function. Derivation belongs to `mapping.rs` and
//! `radix_mir::abi`; reporting a disagreement belongs to the caller.
//!
//! Plan comparison is exact except for the explicitly admitted no-derived-recipe cases. Resource
//! comparison keys storage slots by `(group, binding)` and checks only the fields described on
//! [`carried_resources_agree`]. Supply coherent type/layout handle namespaces and unique bindings;
//! these predicates are not MIR, signature, or device-program validators. Library-dispatch mode
//! tolerates additional carried rows but does not validate their facts.
//!
//! Inputs are borrowed, results are booleans, and resource comparison allocates a temporary map.
//! No input is mutated, diagnostic emitted, device work submitted, or I/O performed. Use
//! [`crate::device_program::DeviceProgram::validate`] for base schema consistency and
//! [`dispatches_library_body`] to select the appropriate comparison policy; a `true` result here
//! is not proof of target-library availability or correct device execution.

use super::{RecipeKind, library_entry_for_kernel};
use crate::device_program::{BufferRole, DeviceResource, KernelUnit};
use crate::kernel_plan::CollectionKernelPlan;
use handroll::FxHashMap;
use radix_mir::abi::{MirKernelResource, MirKernelResourceKind, MirKernelSignature};

// ---------------------------------------------------------------------------
// CARRIED-FACT AGREEMENT
// ---------------------------------------------------------------------------

/// Whether a carried recipe matches the successful plan derivation for the same MIR body.
///
/// `Some(derived)` requires full plan equality, including recipe parameters. `None` means the
/// successful body scan found no collection recipe, not that derivation failed: it admits only
/// [`CollectionKernelPlan::Elementwise`], `LaneGrid`, `SingleLane`, and `GridReduce`. Structural
/// lane plans are selected elsewhere, so this predicate does not verify their domain fields or
/// that the body actually has that structural form.
///
/// Callers must propagate derivation errors before calling this function and separately validate
/// the carried plan. No recipe validation, MIR inspection, or diagnostic reporting occurs here.
#[must_use]
pub fn carried_plan_agrees(
    carried: &CollectionKernelPlan,
    derived: Option<&CollectionKernelPlan>,
) -> bool {
    match derived {
        // Structural plans are chosen outside the collection-op scan. Absence of a collection
        // recipe can agree with those plans, but cannot validate their structural parameters.
        None => matches!(
            carried,
            CollectionKernelPlan::Elementwise
                | CollectionKernelPlan::LaneGrid { .. }
                | CollectionKernelPlan::SingleLane
                | CollectionKernelPlan::GridReduce { .. }
        ),
        Some(derived) => derived == carried,
    }
}

/// Match carried rows to the signature's storage-buffer keys and require full key coverage.
///
/// The temporary map deliberately ignores extent channels and by-value resources: those are not
/// program buffers. Removing a matched key lets the final emptiness check detect omitted ABI
/// slots independent of carried order. Signature keys must be unique; insertion would otherwise
/// retain only the last signature row at that key.
///
/// Strict mode rejects every unmatched carried row, including a repeated key already consumed.
/// With `allow_extra`, unmatched rows are skipped without checking their facts; that includes
/// repeated carried keys, not just keys absent from the original signature. Callers must enforce
/// binding uniqueness separately before using the permissive policy.
fn carried_resources_agree_impl(
    carried: &[DeviceResource],
    signature: &MirKernelSignature,
    allow_extra: bool,
) -> bool {
    let mut expected: FxHashMap<(u32, u32), &MirKernelResource> = FxHashMap::default();
    for resource in signature
        .resources()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
    {
        expected.insert((resource.group, resource.binding), resource);
    }
    for resource in carried {
        let key = (resource.binding.group, resource.binding.binding);
        let Some(signature_resource) = expected.remove(&key) else {
            if !allow_extra {
                return false;
            }
            // The carrier ABI is only a subset of a library launch's binding surface. This
            // branch trusts prior uniqueness/admission checks; it does not inspect the extra row.
            continue;
        };
        if !carried_slot_agrees(resource, signature_resource) {
            return false;
        }
    }
    expected.is_empty()
}

/// Whether carried buffer slots cover exactly the signature's storage-buffer binding keys.
///
/// Order is irrelevant. Each storage slot must have a carried counterpart with the same full
/// `MirType` and flattened element count. Its ABI role/access pair must map to a coherent
/// [`BufferRole`]; the carried role must equal that role or be `InOut`. The latter admits a unified
/// intermediate whose producer is ABI output/write and whose consumer is ABI input/read.
///
/// A signature-supplied reduced projection must equal the carried version's projection. A missing
/// signature projection adds no constraint, because a consumer may inherit a producer's map from
/// another function. Missing or extra carried slots return `false`. Two empty storage-slot sets
/// agree, even if the signature has non-storage resources.
///
/// Supply unique signature bindings and matching type/layout namespaces. This check does not
/// compare `DeviceResource::access`, buffer ID/name/storage/lifetime, version number, literal axis
/// vectors, or source-local/name metadata. It neither validates role/access consistency on the
/// carried slot nor replaces program validation. `true` proves only the comparisons above.
#[must_use]
pub fn carried_resources_agree(carried: &[DeviceResource], signature: &MirKernelSignature) -> bool {
    carried_resources_agree_impl(carried, signature, false)
}

/// Whether all carrier storage slots agree, allowing additional host-library dispatch resources.
///
/// Use only when the caller has established that the launch dispatches a library body, for example
/// with [`dispatches_library_body`]. Shared slots use the same selected-field comparisons as
/// [`carried_resources_agree`], and no signature storage key may be missing. Empty carried input
/// agrees only when the signature has no storage slots; unmatched carried input is then tolerated.
///
/// Additional rows are not compared to any ABI slot or checked for coherence. Enforce unique
/// carried bindings through program validation first: after a key is consumed, this implementation
/// also treats further rows at that key as extras. This predicate does not prove that the library
/// requires, accepts, or can execute the complete carried resource set.
#[must_use]
pub fn carried_resources_agree_for_library_dispatch(
    carried: &[DeviceResource],
    signature: &MirKernelSignature,
) -> bool {
    carried_resources_agree_impl(carried, signature, true)
}

/// Compare the selected typed facts of one already key-matched storage slot.
///
/// Coherence is checked on the signature's role/access pair, not on `carried.access`. A carried
/// in-out role can unify otherwise coherent input and output roles. Type equality includes the
/// layout handle; comparing counts does not inspect axes or resolve a runtime-count marker.
/// A producer's explicit projection constrains the carried snapshot, while absence leaves it
/// unconstrained so a cross-function consumer can retain an inherited projection.
fn carried_slot_agrees(carried: &DeviceResource, signature: &MirKernelResource) -> bool {
    let Some(derived_role) = BufferRole::from_abi_role(signature.role, signature.access) else {
        return false;
    };
    (derived_role == carried.buffer.role || carried.buffer.role == BufferRole::InOut)
        && signature.element_ty == carried.version.element_ty
        && signature.element_count == carried.version.element_count
        // A consumer's body may not contain the reduction that defined this map. Only a
        // signature with its own producer projection can constrain the inherited carried fact.
        && (signature.reduced_projection.is_none()
            || signature.reduced_projection == carried.version.reduced_projection)
}

/// Whether executor-plan selection derives a host-library entry for this kernel's recipe facts.
///
/// Uses the same entry selection as launch planning, including packed-plan and compiler-selected
/// library-operation facts. `false` means that selection retains a generated kernel; a nondefault
/// `library_operation` field alone does not imply `true`. The predicate does not validate the
/// kernel, load a library, test target availability, or establish resource agreement. Its purpose
/// is to choose the strict or library-dispatch carried-resource comparison policy.
#[must_use]
pub fn dispatches_library_body(kernel: &KernelUnit) -> bool {
    library_entry_for_kernel(kernel, RecipeKind::from_plan(&kernel.plan)).is_some()
}
