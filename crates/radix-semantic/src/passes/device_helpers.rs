//! Shared type and method classification used by device-oriented semantic checks.
//!
//! This helper classifies tensor-family values without performing admission or lowering.

use crate::{Type, TypeId, TypeTable};

/// Whether the type is (or wraps) a device value: the tensor family whose
/// methods carry the approved intrinsic set.
pub(crate) fn is_device_value_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) | Type::Sparsa(_, _) => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => {
            is_device_value_type(*inner, types)
        }
        _ => false,
    }
}
