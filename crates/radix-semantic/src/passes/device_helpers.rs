//! Shared type and method classification used by device-oriented semantic checks.
//!
//! These helpers classify nominal struct receivers and tensor-family values, and expose the
//! device method vocabulary derived from the AIR tensor intrinsic rows. They do not perform
//! admission or lowering; callers apply their own checks around these shared facts.

use std::sync::LazyLock;

use crate::{Type, TypeId, TypeTable};
use radix_hir::DefId;

/// The struct definition a type names, peeling refs, applications and aliases.
/// `None` for every other type (a contract, a primitive, …).
pub(crate) fn struct_def_from_type(ty: TypeId, types: &TypeTable) -> Option<DefId> {
    match types.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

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

/// Tensor methods withheld from the device-method vocabulary: the reduction/arg-reduction
/// family and the higher-order combine family. The device set is derived from this list.
pub(crate) const DEVICE_EXCLUDED: &[&str] = &[
    "maxima",
    "minima",
    "argmaxima",
    "argminima",
    "reducta",
    "cumulata",
    "mappata",
    "filtrata",
];

/// Derived device-method admission set: AIR tensor intrinsics except `DEVICE_EXCLUDED`.
/// Computed once from the shared tensor rows, so there is no second literal list to drift.
static ALLOWED_DEVICE_METHODS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    super::air_tensor_intrinsics::allowed_tensor_intrinsics()
        .iter()
        .copied()
        .filter(|method| !DEVICE_EXCLUDED.contains(method))
        .collect()
});

/// Borrow the lazily initialized device-method name set.
///
/// This test-support surface lets intrinsic-bijection checks derive candidates from the same
/// table as device-method checking. Names come from the shared AIR tensor list with
/// `DEVICE_EXCLUDED` removed; ordering follows that list. Membership alone does not admit a
/// call: callers may also require a typed device receiver or other semantic evidence.
#[doc(hidden)]
#[must_use]
pub fn allowed_device_methods() -> &'static [&'static str] {
    ALLOWED_DEVICE_METHODS.as_slice()
}

/// Whether `method` is in the derived device-method set.
pub(crate) fn is_allowed_device_method(method: &str) -> bool {
    ALLOWED_DEVICE_METHODS.contains(&method)
}
