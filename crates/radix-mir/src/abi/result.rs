//! Explicit kernel result layout for whole-grid reductions.
//!
//! A public `GridReduce` kernel may return an optional scalar such as `i32 ∪ none`
//! from rank-one `argmax`/`argmin` or `f32 ∪ none` from `max`/`min`. The host must
//! know, without inspecting the device, whether a value is present and where the
//! value is read from. This module names those facts; it does not choose a device
//! cell, lower a kernel, or launch anything.
//!
//! Presence is derived from the source extent: an empty source has no winner, so
//! the dispatcher answers `none` before any launch. [`ResultPresence`] stays an
//! enum so a device presence cell can be added later without changing a consumer's
//! match shape. A backend that cannot carry a layout refuses it by name; it never
//! guesses one.
//!
//! These records are target-neutral data. Constructing one performs no I/O and
//! proves nothing about a device or a backend.

use crate::MirType;
use radix_types::{TypeId, TypeTable};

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
    /// Reserved for a form whose presence cannot be decided from the source
    /// extent. No consumer constructs this yet.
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

/// Kernel result layout: the scalar value type and how presence is carried.
///
/// `presence` is `None` for an unconditional result. An optional result records
/// [`ResultPresence::SourceExtent`] for the admitted whole-grid reductions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirKernelResultLayout {
    /// Scalar value type returned to the host.
    pub value_ty: MirType,
    /// Presence carrier; `None` when the result is always present.
    pub presence: Option<ResultPresence>,
}

/// Named refusal for an optional result whose payload is not an admitted kernel scalar.
///
/// Presence is derived from the source extent, which only picks a scalar out of a
/// whole-grid reduction; an optional tensor or aggregate has no such cell.
pub const ERR_OPTIONAL_RESULT_NOT_SCALAR: &str = "mir_optional_result_not_scalar";

/// Named refusal for an optional whole-grid reduction result whose device form is not lowered.
///
/// The layout is derivable ([`MirKernelResultLayout::for_grid_reduce`]), but no KIR recipe,
/// backend or dispatcher carries presence and the value back to the host yet, so the signature
/// refuses the form instead of admitting a kernel nothing can launch.
pub const ERR_OPTIONAL_RESULT_NOT_YET: &str = "mir_optional_grid_reduce_result_not_yet";

impl MirKernelResultLayout {
    /// Layout for an unconditional scalar result.
    #[must_use]
    pub const fn scalar(value_ty: MirType) -> Self {
        Self {
            value_ty,
            presence: None,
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
        }
    }

    /// Whether the result may be absent.
    #[must_use]
    pub const fn is_optional(self) -> bool {
        self.presence.is_some()
    }

    /// Derive the result layout of an ungrouped whole-grid reduction returning `result_ty`.
    ///
    /// `Ok(None)` for a return that is not a scalar result: a tensor of buckets, the vacuum
    /// result of a reduction that stores through a `mut` parameter, or a scalar layout the
    /// kernel ABI does not admit. An optional scalar result is `T ∪ nihil` whose payload is an
    /// admitted kernel scalar; its presence comes from the source extent, so no device cell is
    /// needed. An optional payload that is not a scalar is refused by name.
    ///
    /// This resolves type and layout facts only; it admits no launch and reads no device.
    ///
    /// # Errors
    /// Returns [`ERR_OPTIONAL_RESULT_NOT_SCALAR`] when the result is optional but its payload
    /// has no admitted kernel scalar layout.
    pub fn for_result_type(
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
        let Some(payload) = validation.types.nullable_inner(result_ty.semantic_id()) else {
            return Ok(admitted_scalar(result_ty).then(|| Self::scalar(result_ty)));
        };
        let payload = MirType::semantic(payload);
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
        let Some((thread, _)) = super::grid_reduce_node(function) else {
            return Ok(None);
        };
        if thread.group.is_some() {
            return Ok(None);
        }
        Self::for_result_type(function.return_ty, validation)
    }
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
