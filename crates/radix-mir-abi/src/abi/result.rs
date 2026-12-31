//! Explicit kernel result layout for whole-grid reductions.
//!
//! A public `GridReduce` kernel may return an optional scalar such as `i32 ∪ none`
//! from rank-one `argmax`/`argmin` or `f32 ∪ none` from `max`/`min`. The host must
//! know, without inspecting the device, whether a value is present and where the
//! value is read from. This module names those facts; it does not choose a device
//! cell, lower a kernel, or launch anything.
//!
//! Tensor reductions derive presence from the source extent. Virtual domains can
//! have holes, so their optional results use a device-written presence cell.
//!
//! These records are target-neutral data. Constructing one performs no I/O and
//! proves nothing about a device or a backend.

use std::collections::HashSet;

use crate::MirType;
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

/// How a consumer learns whether a kernel's optional result is present.
///
/// The variant describes the carrier, not the value: presence is a separate fact
/// from the scalar the kernel computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResultPresence {
    /// The host derives presence from the source extent before the launch.
    ///
    /// An empty source stores `none` without launching; a nonempty source always
    /// produces a value. No device cell is needed.
    SourceExtent,
    /// A device cell records presence alongside the value.
    ///
    /// Used when membership cannot be decided from the source extent.
    DeviceCell,
}

impl ResultPresence {
    /// Return the canonical lowercase spelling used by refusals and tests.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::SourceExtent => "source-extent",
            Self::DeviceCell => "device-cell",
        }
    }
}

/// How a kernel's result cells are shaped on the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MirKernelResultShape {
    /// One scalar cell of `value_ty`.
    Scalar,
    /// `arity` cells, each of the shared element type `value_ty`: the
    /// coordinates a rank-`arity` arg reduction returns.
    Tuple { arity: u8 },
}

/// Kernel result layout: the value element type, the result shape, and how
/// presence is carried.
///
/// `value_ty` is the scalar type for a [`MirKernelResultShape::Scalar`] result
/// and the shared element type of every cell for a [`MirKernelResultShape::Tuple`]
/// one. `presence` is `None` for an unconditional result. An optional result
/// records [`ResultPresence::SourceExtent`] for the admitted whole-grid reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirKernelResultLayout {
    /// Scalar value type, or the shared element type of a tuple result.
    pub value_ty: MirType,
    /// Presence carrier; `None` when the result is always present.
    pub presence: Option<ResultPresence>,
    /// How many cells of `value_ty` the host assembles.
    pub shape: MirKernelResultShape,
}

/// Named refusal for an optional result whose payload is not an admitted kernel scalar.
///
/// Presence is derived from the source extent, which only picks a scalar out of a
/// whole-grid reduction; an optional tensor or aggregate has no such cell.
pub const ERR_OPTIONAL_RESULT_NOT_SCALAR: &str = "mir_optional_result_not_scalar";

impl MirKernelResultLayout {
    /// Layout for an unconditional scalar result.
    #[must_use]
    pub const fn scalar(value_ty: MirType) -> Self {
        Self {
            value_ty,
            presence: None,
            shape: MirKernelResultShape::Scalar,
        }
    }

    /// Layout for an optional tuple result of `arity` identical `value_ty` cells.
    ///
    /// Presence follows the source extent, exactly as for a scalar whole-grid
    /// reduction: an empty source has no winning coordinates, so the host
    /// answers `none` from the extent without launching.
    #[must_use]
    pub const fn tuple(value_ty: MirType, arity: u8) -> Self {
        Self {
            value_ty,
            presence: Some(ResultPresence::SourceExtent),
            shape: MirKernelResultShape::Tuple { arity },
        }
    }

    /// Layout for an optional whole-grid reduction result.
    ///
    /// Presence follows the source extent for every admitted extent, including
    /// zero: the host answers `none` from the extent without launching, so an
    /// empty source does not need a second layout.
    #[must_use]
    pub const fn optional(value_ty: MirType, presence: ResultPresence) -> Self {
        Self {
            value_ty,
            presence: Some(presence),
            shape: MirKernelResultShape::Scalar,
        }
    }

    /// Whether the result may be absent.
    #[must_use]
    pub const fn is_optional(self) -> bool {
        self.presence.is_some()
    }

    /// Derive the result layout of an ungrouped whole-grid reduction returning `result_ty`.
    ///
    /// `op` is the reduction's operator and `source_rank` the source tensor's axis count.
    ///
    /// `Ok(None)` for a return that is not a scalar result: a tensor of buckets, the vacuum
    /// result of a reduction that stores through a `mut` parameter, or a scalar layout the
    /// kernel ABI does not admit. An optional scalar result is `T ∪ nihil` whose payload is an
    /// admitted kernel scalar; its presence comes from the source extent, so no device cell is
    /// needed. An optional payload that is neither such a scalar nor, for an arg reduction of
    /// rank r >= 2, a tuple of r coordinates, is refused by name.
    ///
    /// This resolves type and layout facts only; it admits no launch and reads no device.
    ///
    /// # Errors
    /// Returns [`ERR_OPTIONAL_RESULT_NOT_SCALAR`] when the result is optional but its payload
    /// has no admitted kernel scalar or coordinate-tuple layout.
    pub fn for_result_type(
        op: crate::MirReduceOp,
        source_rank: usize,
        result_ty: MirType,
        validation: &crate::MirValidationContext<'_>,
    ) -> Result<Option<Self>, crate::MirAbiError> {
        let admitted_scalar = |ty: MirType| {
            matches!(
                validation.layouts.layout_for_type(ty).map(|layout| layout.kind),
                Ok(crate::MirLayoutKind::Scalar(scalar))
                    if crate::tensor_type::is_kernel_element_layout(scalar)
            )
        };
        let nullable_payload = validation.types.nullable_inner(result_ty.semantic_id());
        let payload_id = nullable_payload.unwrap_or_else(|| result_ty.semantic_id());
        let Some(payload_id) = peel_alias(payload_id, &validation.types) else {
            return Ok(None);
        };
        let payload = MirType::semantic(payload_id);
        // A rank-r arg reduction's result is its winner's r coordinates: a tuple of
        // r copies of one sized integer. Every other payload keeps the scalar rule.
        if matches!(op, crate::MirReduceOp::ArgMax | crate::MirReduceOp::ArgMin)
            && let Some((element, arity)) =
                coordinate_tuple(payload, source_rank, &admitted_scalar, validation)
        {
            return Ok(Some(Self {
                value_ty: element,
                presence: nullable_payload.map(|_| ResultPresence::SourceExtent),
                shape: MirKernelResultShape::Tuple { arity },
            }));
        }
        let Some(nullable_payload) = nullable_payload else {
            return Ok(admitted_scalar(result_ty).then(|| Self::scalar(result_ty)));
        };
        let payload = MirType::semantic(nullable_payload);
        if !admitted_scalar(payload) {
            return Err(crate::MirAbiError::with_detail(
                "an optional kernel result must be a scalar",
                ERR_OPTIONAL_RESULT_NOT_SCALAR,
                "return",
            ));
        }
        Ok(Some(Self::optional(payload, ResultPresence::SourceExtent)))
    }

    /// Derive the result layout of a whole-grid reduction kernel.
    ///
    /// `Ok(None)` when the body has no grid-reduction node, or when the reduction is grouped:
    /// a grouped reduction returns a tensor of buckets rather than a kernel scalar result.
    ///
    /// # Errors
    /// As [`Self::for_result_type`].
    pub fn for_grid_reduce(
        function: &crate::MirFunction,
        validation: &crate::MirValidationContext<'_>,
    ) -> Result<Option<Self>, crate::MirAbiError> {
        let Some((thread, source)) = super::grid_reduce_node(function) else {
            return Ok(None);
        };
        if thread.group.is_some() {
            return Ok(None);
        }
        if thread.virtual_domain.is_some()
            && matches!(
                thread.op,
                crate::MirReduceOp::ArgMax | crate::MirReduceOp::ArgMin
            )
        {
            let optional = validation
                .types
                .nullable_inner(function.return_ty.semantic_id());
            let payload = optional.unwrap_or(function.return_ty.semantic_id());
            if peel_alias(payload, &validation.types)
                .is_some_and(|id| matches!(validation.types.get(id), Type::Point(_)))
            {
                return Ok(Some(Self {
                    value_ty: MirType::semantic(
                        validation.types.as_table().primitive(Primitive::Int),
                    ),
                    presence: optional.map(|_| ResultPresence::DeviceCell),
                    shape: MirKernelResultShape::Scalar,
                }));
            }
        }
        let source_rank = source
            .and_then(|source| local_type(function, source))
            .map_or_else(
                || {
                    thread
                        .virtual_domain
                        .as_ref()
                        .map_or(0, |domain| domain.extents.len())
                },
                |ty| tensor_rank(ty, validation),
            );
        let mut layout =
            Self::for_result_type(thread.op, source_rank, function.return_ty, validation)?;
        if thread
            .virtual_domain
            .as_ref()
            .is_some_and(|domain| domain.has_fallback)
            && layout.is_some_and(|layout| layout.presence.is_some())
        {
            return Err(crate::MirAbiError::new(
                "optional virtual result with coalesce is not supported",
            ));
        }
        if thread.virtual_domain.is_some()
            && let Some(layout) = &mut layout
            && layout.presence.is_some()
        {
            layout.presence = Some(ResultPresence::DeviceCell);
        }
        Ok(layout)
    }
}

/// The type of one parameter-or-local slot, `None` when no slot names it.
fn local_type(function: &crate::MirFunction, local: crate::MirLocalId) -> Option<MirType> {
    function
        .params
        .iter()
        .find(|param| param.local == local)
        .map(|param| param.ty)
        .or_else(|| {
            function
                .locals
                .iter()
                .find(|slot| slot.id == local)
                .map(|slot| slot.ty)
        })
}

/// Rank of a tensor type's shape: one extent per axis, a lone extent spelling rank one.
fn tensor_rank(ty: MirType, validation: &crate::MirValidationContext<'_>) -> usize {
    let Some(ty) = peel_alias(ty.semantic_id(), &validation.types) else {
        return 0;
    };
    match validation.types.get(ty) {
        Type::Tensor(_, shape) => match validation.types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims.len(),
            _ => 1,
        },
        _ => 0,
    }
}

/// Peel aliases without accepting a cyclic alias chain as a concrete type.
fn peel_alias(mut ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let mut seen = HashSet::new();
    loop {
        if !seen.insert(ty) {
            return None;
        }
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return Some(ty),
        }
    }
}

/// The coordinate tuple of a rank-r arg reduction: exactly `r` copies of one sized integer
/// the kernel ABI admits, as `(element, arity)`. `None` for any other tuple.
#[doc(hidden)]
pub fn coordinate_tuple(
    payload: MirType,
    source_rank: usize,
    admitted_scalar: &impl Fn(MirType) -> bool,
    validation: &crate::MirValidationContext<'_>,
) -> Option<(MirType, u8)> {
    let arity = u8::try_from(source_rank).ok()?;
    if arity < 2 {
        return None;
    }
    let Type::Tuple(elements) = validation.types.get(payload.semantic_id()) else {
        return None;
    };
    if elements.len() != usize::from(arity) {
        return None;
    }
    let first = peel_alias(*elements.first()?, &validation.types)?;
    if !elements
        .iter()
        .all(|element| peel_alias(*element, &validation.types) == Some(first))
    {
        return None;
    }
    if !matches!(
        validation.types.get(first),
        Type::SizedNumeric(Primitive::Int, _)
    ) {
        return None;
    }
    let element = MirType::semantic(first);
    admitted_scalar(element).then_some((element, arity))
}

/// Whether `ty` is an optional result: `T ∪ nihil`.
///
/// Uses the type table's canonical nullable query, so `Option`, a `nihil`
/// union, and an alias of either agree. This is a type-shape query, not an
/// admission decision.
#[must_use]
pub fn is_optional_result(types: &TypeTable, ty: TypeId) -> bool {
    types.nullable_inner(ty).is_some()
}

#[cfg(test)]
#[path = "result_test.rs"]
mod tests;
