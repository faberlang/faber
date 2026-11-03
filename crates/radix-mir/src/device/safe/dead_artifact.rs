//! Unread array and tensor slots exempted from shared device classification.
//!
//! Static-shape folding can leave shape-list arrays and tensor seed constructs after their
//! consumers disappear. This module reads one MIR function and its matching type table and returns
//! function-local candidate slot sets; it does not remove declarations or statements. `safe` uses
//! them to bypass artifact type checks, while recorded readers keep aggregates on the normal
//! refusal path. Parameters remain live. Read detection and one-hop temporary forwarding come from
//! `read_analysis`, not a CFG liveness proof. The caller must preserve the lowered copy shape
//! described below; arbitrary MIR forwarding is not verified. No diagnostics, file accesses, or
//! process effects occur here. Slot eligibility is limited to array and tensor semantic types.

use crate::{MirFunction, MirLocalId, MirPlaceBase, MirTempId, MirType};
use handroll::FxHashSet;
use radix_types::{Type, TypeTable};

/// Candidate artifact destinations, separated by the function's local and temporary namespaces.
/// Empty sets mean no eligible unread slots. Membership alone does not classify a statement; `safe`
/// also checks its value type or aggregate kind before bypassing the artifact.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct FoldArtifactSlots {
    /// Unread non-parameter locals with an array or tensor semantic type.
    pub(super) locals: FxHashSet<MirLocalId>,
    /// Array or tensor temporaries with no direct reader and no known live forward target.
    pub(super) temps: FxHashSet<MirTempId>,
}

impl FoldArtifactSlots {
    /// Whether a place base is one of the dead fold-artifact slots.
    pub(super) fn contains(&self, base: &MirPlaceBase) -> bool {
        match base {
            MirPlaceBase::Local(local) => self.locals.contains(local),
            MirPlaceBase::Temp(temp) => self.temps.contains(temp),
        }
    }
}

/// Find unread array and tensor slots using the function's matching semantic type table.
///
/// Locals must not be parameters or appear in the whole-function read set. A temporary with a
/// direct statement or terminator reader is retained. If it has one pure `Local <- Temp` copy, its
/// target must also be unread and not a parameter; that local is considered independently by the
/// local scan above. A temporary with no forward target is collected. The local read set excludes
/// `TensorFill`'s shape-only first operand under `read_analysis`'s policy; the separate temporary
/// scanner counts that operand. Local reads in indirect callees and optional-chain links are not
/// collected by the local scanner; the temporary scanner does cover those positions. All stored
/// blocks count, regardless of reachability, and writes do not kill earlier reads. This scans slot
/// identities, not reaching definitions.
///
/// The assumption of at most one pure forward is not verified here. The `temp_forward_local`
/// helper in `read_analysis` returns `None` both for no forward and for multiple forwards; both
/// cases currently insert the temporary, even if one of multiple targets is live. This scan proves
/// neither fold origin nor RHS purity. It does not authorize arbitrary writes into a member slot.
///
/// # Panics
///
/// Panics if a local or temporary's semantic type ID is outside `types`. A foreign arena's in-range
/// IDs are not detected, so matching the function's type arena is a caller obligation.
pub(super) fn dead_fold_artifact_slots(
    function: &MirFunction,
    types: &TypeTable,
) -> FoldArtifactSlots {
    let read_locals = crate::read_analysis::function_read_locals(function);
    let mut dead = FoldArtifactSlots::default();
    for local in &function.locals {
        if is_fold_artifact_type(types, local.ty)
            && !function.params.iter().any(|param| param.local == local.id)
            && !read_locals.contains(&local.id)
        {
            dead.locals.insert(local.id);
        }
    }
    for temp in &function.temps {
        if !is_fold_artifact_type(types, temp.ty)
            || crate::read_analysis::temp_directly_read(function, temp.id)
        {
            continue;
        }
        // Only a single local forward can be traced. A Temp <- Temp chain remains a direct read,
        // so it receives no transitive exemption even when its final consumer is unread.
        match crate::read_analysis::temp_forward_local(function, temp.id) {
            None => {
                dead.temps.insert(temp.id);
            }
            Some(local)
                if !function.params.iter().any(|param| param.local == local)
                    && !read_locals.contains(&local) =>
            {
                dead.temps.insert(temp.id);
            }
            Some(_) => {}
        }
    }
    dead
}

/// Whether a semantic type is an array (including bounded and ranged arrays) or tensor.
///
/// Eligibility is deliberately limited to these non-scalar shapes. No layout lookup or alias
/// normalization is performed here, and type IDs must belong to `types`.
pub(super) fn is_fold_artifact_type(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(ty.semantic_id()),
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Tensor(_, _)
    )
}
