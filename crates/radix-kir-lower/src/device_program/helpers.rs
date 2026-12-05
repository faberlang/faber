//! Shared buffer-consistency checks and registry insertion for device programs.
//!
//! `program.rs` supplies program-local identities and content versions; these helpers compare
//! repeated facts, check result writers, and append first-seen registry rows. Identity keys are
//! buffer IDs; version keys are `(buffer ID, content version)`, not semantic generations. Records
//! must come from one device program. Element types remain handles into its matching MIR
//! type/layout tables; no arena is consulted here.
//!
//! Identity and version checks return the first `DeviceProgramError` without replacing the original
//! fact. Registry insertion instead trusts prior validation and retains the first record for each
//! key in encounter order. Neither path merges conflicting facts, sorts versions, allocates device
//! storage, or establishes launch ordering. Only caller-owned vectors are mutated; diagnostics are
//! returned as data, with no I/O. The resulting registry is exposed by `registry.rs`; `program.rs`
//! owns validation order and uses the result-writer check after reconciling identities and shapes.

use super::error::DeviceProgramError;
use super::registry::{RegistryBuffer, RegistryVersion};
use super::types::{
    BufferId, BufferIdentity, BufferRole, BufferVersion, DeviceProgram, ResultBuffer,
};
use radix_mir::MirType;
use radix_mir::abi::MirKernelResourceAccess;

/// Whether a slot access is consistent with the buffer's program role.
///
/// Inputs are read-only; outputs are written (a read-write output slot is also coherent for an
/// in-place result); in-out intermediates may be read, written, or both. This tests role/access
/// compatibility only: accepting a read-write output does not establish initialization, lifetime,
/// or an observation policy. Those are independent checks in `program.rs`.
pub(super) fn role_permits_access(role: BufferRole, access: MirKernelResourceAccess) -> bool {
    match role {
        BufferRole::Input => access == MirKernelResourceAccess::Read,
        BufferRole::Output => matches!(
            access,
            MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
        ),
        BufferRole::InOut => true,
    }
}

/// Retain the first identity for each program-local buffer ID in `seen`.
///
/// Repeated references must agree on name, role, storage, and lifetime. An identical repeat is a
/// no-op; an unseen ID appends a clone, preserving encounter order. The caller supplies records
/// from one device program, not a mixture of independently allocated ID spaces.
///
/// # Errors
///
/// Returns `BufferIdentityConflict` for the first differing field in name/role/storage/lifetime
/// order, leaving `seen` unchanged. Previously recorded rows are not rolled back if a later call
/// fails; the caller owns the lifetime of this validation scratch vector.
pub(super) fn record_identity(
    seen: &mut Vec<BufferIdentity>,
    identity: &BufferIdentity,
) -> Result<(), DeviceProgramError> {
    let Some(first) = seen.iter().find(|first| first.id == identity.id) else {
        seen.push(identity.clone());
        return Ok(());
    };
    if first.name != identity.name {
        return Err(DeviceProgramError::BufferIdentityConflict {
            buffer: identity.id,
            field: "name",
            first: first.name.clone(),
            second: identity.name.clone(),
        });
    }
    if first.role != identity.role {
        return Err(DeviceProgramError::BufferIdentityConflict {
            buffer: identity.id,
            field: "role",
            first: first.role.spelling().to_owned(),
            second: identity.role.spelling().to_owned(),
        });
    }
    if first.storage != identity.storage {
        return Err(DeviceProgramError::BufferIdentityConflict {
            buffer: identity.id,
            field: "storage",
            first: format!("{:?}", first.storage),
            second: format!("{:?}", identity.storage),
        });
    }
    if first.lifetime != identity.lifetime {
        return Err(DeviceProgramError::BufferIdentityConflict {
            buffer: identity.id,
            field: "lifetime",
            first: first.lifetime.spelling().to_owned(),
            second: identity.lifetime.spelling().to_owned(),
        });
    }
    Ok(())
}

/// Reconcile element type, flattened count, and reduced projection for `(buffer, version)`.
///
/// A new key appends a snapshot; a repeat compares the full `MirType` (semantic and layout IDs),
/// count, and projection with that snapshot. This check does not compare `BufferVersion::shape`
/// axis vectors, require a nonzero version, or enforce numeric version ordering; callers perform
/// any additional checks. Equal flattened counts alone do not prove equal indexing.
///
/// # Errors
///
/// Returns `VersionShapeConflict` without updating `seen` when the recorded fields disagree.
/// Diagnostic shape descriptions show type and count, even when only the projection differs.
pub(super) fn record_shape(
    seen: &mut Vec<ShapeRecord>,
    buffer: BufferId,
    version: &BufferVersion,
) -> Result<(), DeviceProgramError> {
    if let Some(first) = seen
        .iter()
        .find(|seen| seen.buffer == buffer && seen.version == version.version)
    {
        if first.element_ty != version.element_ty
            || first.element_count != version.element_count
            // Equal element counts do not imply equal indexing: a keep-dimensions consumer must
            // use the same producer-defined projection as every other reference to this version.
            || first.reduced_projection != version.reduced_projection
        {
            return Err(DeviceProgramError::VersionShapeConflict {
                buffer,
                version: version.version,
                first: shape_description(first.element_ty, first.element_count),
                second: shape_description(version.element_ty, version.element_count),
            });
        }
    } else {
        seen.push(ShapeRecord {
            buffer,
            version: version.version,
            element_ty: version.element_ty,
            element_count: version.element_count,
            reduced_projection: version.reduced_projection,
        });
    }
    Ok(())
}

/// First-seen fields compared by `record_shape`, not a complete `BufferVersion` snapshot.
pub(super) struct ShapeRecord {
    /// Buffer ID in the program being checked.
    pub(super) buffer: BufferId,
    /// Content-version key; zero is rejected by the caller, not by this record.
    pub(super) version: u32,
    /// Element type, including any layout handle, in the program's companion tables.
    pub(super) element_ty: MirType,
    /// Flattened number of elements, independent of the unrecorded axis vector.
    pub(super) element_count: u64,
    /// Producer-defined reduction indexing, or `None` when no projection is carried.
    pub(super) reduced_projection: Option<radix_mir::abi::ReducedProjection>,
}

/// Compact diagnostic description using the semantic type ID, without consulting the type arena.
///
/// Layout IDs and reduced projections are intentionally absent from this rendering even though
/// `record_shape` compares them. Use the structured conflict to identify the buffer/version key.
fn shape_description(element_ty: MirType, element_count: u64) -> String {
    format!(
        "{element_count} elements of type {:?}",
        element_ty.semantic_id()
    )
}

/// Whether the named launch has a write or read-write slot for the result's buffer/version key.
///
/// The first matching launch ID is used; duplicate launch IDs must have been rejected upstream.
/// Missing launches or out-of-range kernel indices return `false`. This is a structural witness,
/// not a check that this is the last writer, that it executes before observation, or that its
/// shape matches the result; repeated identity/shape facts are checked separately.
pub(super) fn result_is_produced(program: &DeviceProgram, result: &ResultBuffer) -> bool {
    program
        .launches
        .iter()
        .find(|launch| launch.id == result.produced_by)
        .and_then(|launch| program.kernels.get(launch.kernel_index))
        .is_some_and(|kernel| {
            kernel.resources.iter().any(|resource| {
                resource.buffer.id == result.buffer.id
                    && resource.version.version == result.version.version
                    && matches!(
                        resource.access,
                        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                    )
            })
        })
}

/// Find or append a buffer row, retaining first-reference order and the first identity facts.
///
/// Existing rows are matched by ID alone; contradictory metadata is not diagnosed here. The
/// caller must validate the program before relying on the retained identity. A new row has no
/// versions until `registry_version_mut` adds them. The returned mutable borrow is tied to
/// `buffers`, not to the input identity; that identity is cloned only on insertion.
pub(super) fn registry_buffer_mut<'a>(
    buffers: &'a mut Vec<RegistryBuffer>,
    identity: &BufferIdentity,
) -> &'a mut RegistryBuffer {
    if let Some(index) = buffers
        .iter()
        .position(|entry| entry.identity.id == identity.id)
    {
        return &mut buffers[index];
    }
    buffers.push(RegistryBuffer {
        identity: identity.clone(),
        versions: Vec::new(),
    });
    let index = buffers.len() - 1;
    &mut buffers[index]
}

/// Find or append a version row within one buffer's registry entry.
///
/// Match only the numeric version, retaining the first snapshot without reconciling shape facts.
/// New rows have empty producer and consumer lists; callers append accesses in launch order.
/// `versions` must belong to a single buffer because no buffer ID participates in this lookup.
/// Existing rows keep their access lists; neither duplicate accesses nor an unset version are
/// rejected here. The returned row borrows `versions`, not the supplied snapshot.
pub(super) fn registry_version_mut<'a>(
    versions: &'a mut Vec<RegistryVersion>,
    version: &BufferVersion,
) -> &'a mut RegistryVersion {
    if let Some(index) = versions
        .iter()
        .position(|entry| entry.version.version == version.version)
    {
        return &mut versions[index];
    }
    versions.push(RegistryVersion {
        version: version.clone(),
        produced_by: Vec::new(),
        consumed_by: Vec::new(),
    });
    let index = versions.len() - 1;
    &mut versions[index]
}
