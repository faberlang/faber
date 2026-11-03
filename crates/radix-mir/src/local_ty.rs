//! Function-scoped storage and operand type lookup for MIR analyses.
//!
//! ABI resolution, kernel planning/decomposition, and shape folding use these read-only queries.
//! IDs must belong to the supplied function; returned `MirType`s retain their layout hints and
//! semantic IDs in that function's companion type arena. Parameters take precedence over locals.
//! Projected operands yield the storage-base type, not the projected value type; constants have
//! no answer here. Missing declarations/definitions return `None`, without diagnostics or I/O.
//!
//! These searches neither validate value-use ordering nor resolve projections. Validation owns
//! those checks. `MirTypeLookup`, re-exported through `crate::ty` and the crate root, lets
//! [`crate::ty::place_base_ty`] use consumer-owned local/temp tables for base-type resolution.

use crate::{
    MirFunction, MirLocalId, MirOperand, MirStatementKind, MirTempId, MirType, MirValueId,
};

/// Return the first matching parameter type, otherwise the first declared local type.
///
/// `local` is function-scoped, not a vector index. `None` means no matching declaration;
/// duplicate IDs are not diagnosed, and the returned semantic/layout handles are unchanged.
pub(crate) fn local_ty(function: &MirFunction, local: MirLocalId) -> Option<MirType> {
    function
        .params
        .iter()
        .find(|param| param.local == local)
        .map(|param| param.ty)
        .or_else(|| {
            function
                .locals
                .iter()
                .find(|entry| entry.id == local)
                .map(|entry| entry.ty)
        })
}

/// Return the storage type for a place operand whose base is a local.
///
/// Projections are ignored, so a local's indexed/field operand still yields the whole local's
/// type. Temps, value IDs, constants, and undeclared locals yield `None`. This deliberately
/// narrow query serves analyses that track source-local storage rather than computed results.
pub(crate) fn operand_local_ty(function: &MirFunction, operand: &MirOperand) -> Option<MirType> {
    let local = crate::read_analysis::operand_local(operand)?;
    local_ty(function, local)
}

/// Resolve an operand's storage-base or assignment-defined type without type inference.
///
/// Places ignore projections; local and temp operands use declaration types. Value IDs use the
/// first matching assignment across all blocks in storage order, without checking whether the
/// definition precedes the use in its block. Constants and missing declarations/definitions
/// yield `None`. Callers must not treat a successful lookup as proof of valid MIR value scope.
///
/// Kernel plan mapping needs this broader lookup for computed expressions such as a transpose,
/// whose result can be a `Value` rather than a source local. Constant typing and projection
/// resolution instead live in `crate::ty` and validation.
pub(crate) fn operand_ty(function: &MirFunction, operand: &MirOperand) -> Option<MirType> {
    match operand {
        MirOperand::Place(place) => match place.base {
            crate::MirPlaceBase::Local(local) => local_ty(function, local),
            crate::MirPlaceBase::Temp(temp) => function.temp_ty(temp),
        },
        MirOperand::Temp(temp) => function.temp_ty(*temp),
        MirOperand::Value(value) => value_ty(function, *value),
        MirOperand::Constant(_) => None,
    }
}

/// Find an assignment's recorded result type, not its destination's declared type.
/// The function-wide scan is a metadata query; block-local use legality is checked elsewhere.
fn value_ty(function: &MirFunction, value: MirValueId) -> Option<MirType> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let MirStatementKind::Assign { value: defined, .. } = &statement.kind else {
                return None;
            };
            (defined.id == value).then_some(defined.ty)
        })
}

/// Consumer-owned per-function storage type lookup for `crate::ty::place_base_ty`.
///
/// Implementations interpret IDs in one function's namespace and return declared base types,
/// including any layout hints; they must not apply projections or invent types for absent IDs.
/// `None` means the storage slot is unknown to that lookup. The shared place resolver turns it
/// into an undefined-local/temp error, without requiring a consumer-specific context type.
pub trait MirTypeLookup {
    /// Return a local's declared base type, or `None` if it has no entry in this function.
    /// Implementations backed by a `MirFunction` should include parameters as local storage.
    fn local_ty(&self, id: MirLocalId) -> Option<MirType>;
    /// Return a temporary's declared base type, or `None` if it has no entry in this function.
    /// The ID is a function-local identity, not necessarily a vector position.
    fn temp_ty(&self, id: MirTempId) -> Option<MirType>;
}
