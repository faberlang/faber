//! Shared tensor shape reading and scalar-buffer classification for kernel consumers.
//!
//! The ABI resolver, plan mapping, expansion analysis, and elementwise planning read the
//! same semantic tensor/index arena through `MirValidationContext`. These helpers preserve
//! axis order, distinguish literal extents from nonliteral tuple entries, and compute checked
//! element counts. They do not infer shapes, resolve aliases around tensors, or select a
//! target-specific storage encoding.
//!
//! Callers must supply valid type/index IDs. Failures are stable message strings, mapped by
//! each consumer to its own error type. In particular the nonliteral-dimension message lets
//! ABI/plan readers distinguish runtime-shaped counts from zero extents and overflow; those
//! latter failures must not become runtime-count sentinels. A returned dimension list alone
//! does not establish a valid buffer: callers must separately count it and classify its
//! element layout. No arena mutation, diagnostics, file access, or execution occurs here.
//! Target capability checks follow these shared facts.

use crate::{MirScalarLayout, MirType, MirValidationContext};
use radix_types::{IndexExpr, Type};

/// One tensor extent as seen by shape readers, without retaining its original index ID.
/// Nonliteral tuple entries are deliberately coarse: `Runtime` is not proof that a runtime
/// binding exists or that inference succeeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dim {
    /// Literal extent, including zero; positivity is checked separately when counting.
    Literal(u64),
    /// Any nonliteral tuple entry, including symbolic, inferred, or runtime-bound indices.
    /// The original expression/binding identity is discarded; this cannot bind launch arguments.
    Runtime,
}

impl Dim {
    /// Return `Some(extent)` for a literal, or `None` for a launch-bound extent.
    ///
    /// This accessor does not enforce positivity or any recipe's extent floor.
    #[must_use]
    pub const fn literal(self) -> Option<u64> {
        match self {
            Self::Literal(value) => Some(value),
            Self::Runtime => None,
        }
    }
}

/// The stable message a caller gets when a shape has a run-time extent where a
/// literal one is required. The ABI count reader matches on it to keep the
/// lane-form runtime-shaped marker.
pub const NON_LITERAL_DIM_MESSAGE: &str = "kernel collection op requires literal dimensions";
/// Refusal for a zero extent where an actual kernel buffer count is required.
pub const ZERO_LITERAL_DIM_MESSAGE: &str =
    "kernel tensor shape requires positive literal dimensions";
/// Refusal when the literal factors cannot be multiplied within `u64`.
pub const DIM_PRODUCT_OVERFLOW_MESSAGE: &str = "kernel tensor shape element count overflows";
/// Refusal when a literal product collides with the reserved run-time-shaped marker.
pub const DIM_PRODUCT_RUNTIME_MARKER_COLLISION_MESSAGE: &str =
    "kernel tensor shape element count collides with the runtime-shaped marker";

/// Read axis-ordered extents of a direct tensor type without evaluating index expressions.
///
/// A top-level literal or runtime extent is rank one; a tuple supplies its entries in order,
/// including an empty tuple for rank zero. Every nonliteral tuple entry becomes `Dim::Runtime`.
/// Literal zero and large values are retained: this reader alone proves neither positivity nor
/// count fit.
///
/// # Errors
/// Returns a stable message for a non-tensor type or a top-level shape that is neither a
/// literal, runtime extent, nor tuple. A top-level runtime extent is a rank-one dimension;
/// other symbolic expressions are not assumed to have a known rank. Tuple entries are
/// classified without recursion, so a nested tuple is nonliteral rather than extra axes.
///
/// # Panics
/// Panics when a type or referenced index ID is outside the supplied validation arenas.
pub fn tensor_dims(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<Vec<Dim>, &'static str> {
    let Type::Tensor(_, shape) = validation.types.get(ty.semantic_id()) else {
        return Err("kernel collection op requires tensor types");
    };
    match validation.types.get_index(*shape) {
        IndexExpr::Literal(count) => Ok(vec![Dim::Literal(*count)]),
        IndexExpr::Runtime(_) => Ok(vec![Dim::Runtime]),
        IndexExpr::Tuple(dims) => Ok(dims
            .iter()
            .map(|&dim| match validation.types.get_index(dim) {
                IndexExpr::Literal(count) => Dim::Literal(*count),
                _ => Dim::Runtime,
            })
            .collect()),
        _ => Err("kernel collection op requires static shape"),
    }
}

/// Read a tensor's literal extents in axis order, accepting an empty rank-zero shape.
/// Zero extents and products are not checked here; use `dims_product_checked` when counting.
///
/// # Errors
/// Propagates `tensor_dims` failures or returns `NON_LITERAL_DIM_MESSAGE` for any nonliteral
/// dimension, whether a top-level runtime extent or a nonliteral tuple entry. No symbolic
/// index arithmetic is evaluated.
///
/// # Panics
/// Panics under the same invalid-arena-ID conditions as `tensor_dims`.
pub fn tensor_literal_dims(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Result<Vec<u64>, &'static str> {
    tensor_dims(ty, validation)?
        .into_iter()
        .map(|dim| match dim {
            Dim::Literal(count) => Ok(count),
            Dim::Runtime => Err(NON_LITERAL_DIM_MESSAGE),
        })
        .collect()
}

/// Checked element count of a shape dim list. A run-time dim is a refusal, a
/// zero literal dim is a refusal (no empty kernel buffer), and a product that
/// overflows `u64` or collides with the reserved run-time marker is a refusal — never a saturated
/// count that downstream reads as a literal allocation size. An empty list has product one.
///
/// # Errors
/// Returns the zero/overflow message as soon as the corresponding literal factor is seen. When
/// there are no runtime entries, the marker-collision message follows a complete literal product.
/// Runtime entries are remembered but do not stop scanning: a later zero or overflowing literal
/// product takes precedence. Otherwise any runtime entry yields `NON_LITERAL_DIM_MESSAGE` rather
/// than a partial product.
pub fn dims_product_checked(dims: &[Dim]) -> Result<u64, &'static str> {
    let mut product: u64 = 1;
    let mut has_runtime_dim = false;
    // A runtime extent does not hide a known invalid literal extent. Scan all known factors
    // before returning the runtime refusal that ABI callers may convert into their sentinel.
    for dim in dims {
        match dim {
            Dim::Runtime => has_runtime_dim = true,
            Dim::Literal(0) => {
                return Err(ZERO_LITERAL_DIM_MESSAGE);
            }
            Dim::Literal(count) => {
                product = product
                    .checked_mul(*count)
                    .ok_or(DIM_PRODUCT_OVERFLOW_MESSAGE)?;
            }
        }
    }
    if has_runtime_dim {
        Err(NON_LITERAL_DIM_MESSAGE)
    } else if product == crate::abi::RUNTIME_SHAPED_ELEMENT_COUNT {
        Err(DIM_PRODUCT_RUNTIME_MARKER_COLLISION_MESSAGE)
    } else {
        Ok(product)
    }
}

/// Checked element count for a shape whose zero literal extents are permitted. A zero axis makes
/// the whole literal tensor empty; otherwise the ordinary runtime, overflow, and marker checks
/// apply. An empty axis list has product one.
pub fn dims_product_allow_empty(dims: &[Dim]) -> Result<u64, &'static str> {
    if dims.iter().any(|dim| matches!(dim, Dim::Literal(0))) {
        return Ok(0);
    }
    dims_product_checked(dims)
}

///
/// This is not a per-target capability check; consumers may impose narrower restrictions.
/// Booleans keep their one-bit value layout but use a canonical byte per device-buffer cell.
/// Returning true neither computes a byte stride nor allocates storage.
pub fn is_kernel_element_layout(layout: MirScalarLayout) -> bool {
    matches!(
        layout,
        MirScalarLayout::Bool
            | MirScalarLayout::F16
            | MirScalarLayout::Bf16
            | MirScalarLayout::F32
            | MirScalarLayout::F64
            | MirScalarLayout::I32
            | MirScalarLayout::U32
            | MirScalarLayout::I64
            | MirScalarLayout::U64
            | MirScalarLayout::D64
            | MirScalarLayout::I8
            | MirScalarLayout::U8
    )
}

/// Whether a scalar layout is admitted as the element of a device tensor view.
///
/// Explicit `f64` uses the same eight-byte cell representation as the shared scalar ABI. This is
/// target-neutral transport admission; selected backends still enforce their own native-width
/// capability and must refuse rather than narrow or emulate unsupported `f64`.
pub fn is_kernel_device_view_element_layout(layout: MirScalarLayout) -> bool {
    is_kernel_element_layout(layout)
        || matches!(layout, MirScalarLayout::I16 | MirScalarLayout::U16)
}

/// Whether a semantic type is the unsized `float` default, following aliases.
///
/// Its inferred `f64` layout is not an explicit f64 representation and must not
/// be treated as a supported kernel storage scalar. This follows aliases only; an explicitly
/// sized numeric type, option, or tensor containing `float` is not the bare default.
///
/// # Panics
/// Panics for type IDs outside the validation arena. Followed alias chains must terminate.
pub fn is_default_float_type(ty: MirType, validation: &MirValidationContext<'_>) -> bool {
    let mut semantic = ty.semantic_id();
    loop {
        match validation.types.get(semantic) {
            Type::Alias(_, target) => semantic = *target,
            Type::Primitive(radix_types::Primitive::Float) => return true,
            _ => return false,
        }
    }
}

#[cfg(test)]
#[path = "tensor_type_test.rs"]
mod tests;
