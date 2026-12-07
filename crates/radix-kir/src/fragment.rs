//! Matrix fragments: target-shaped register tiles.
//!
//! `FragFill` (an accumulator's initial value), `FragLoad` (with a `transpose`
//! flag), `FragStore` and `TileMma { a, b, acc }` work on fragments named by
//! [`FragId`]. A builder asks the target for its native fragment shape for an
//! element type and tier (see [`crate::target::Target::fragment`]) and tiles
//! around it. With no fragment for the request it writes a plain `Fma` tile,
//! visibly, in the IR.
//!
//! Matrix-tile accumulation order is target-defined, within the kernel
//! tolerance. The reduced-precision input paths ([`FragPrecision::Xf32`],
//! [`FragPrecision::Tf32`]) exist only at the `relaxed` tier and above.
//!
//! The target table's schema is `(element, bits, accumulator, tier, shape)`.
//! `bits` is the storage width of one input value: the element type's own
//! width for the float and `i8` entries, and 4 for a sub-byte entry, whose
//! `elem` is the 8-bit carrier its values are read through (`i8` for `s4`,
//! `u8` for `u4`). Integer entries accumulate in `i32` and are exact, so they
//! are available at every tier. A sub-byte entry serves only a request for its
//! `bits` ([`FragmentEntry::serves_bits`]); [`FragmentEntry::serves`] asks for
//! the element's own width. An entry is available at its own tier and every
//! tier above it.

use crate::types::ScalarType;
use radix_syntax::KernelTier;

/// A fragment register tile, unique within a kernel.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct FragId(pub u32);

/// The `m x n x k` shape of a matrix-multiply-accumulate fragment operation.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct FragShape {
    pub m: u8,
    pub n: u8,
    pub k: u8,
}

/// How the multiplier inputs are rounded before the product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FragPrecision {
    /// Inputs enter the product at their own precision (f32-exact for `f32`).
    Exact,
    /// AMD's reduced-precision `xf32` inputs.
    Xf32,
    /// NVIDIA's `tf32` inputs.
    Tf32,
}

impl FragPrecision {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Xf32 => "xf32",
            Self::Tf32 => "tf32",
        }
    }
}

/// What a fragment statement asks for: an input element type and a shape.
/// Narrow floating inputs accumulate in f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FragmentSpec {
    pub elem: ScalarType,
    pub shape: FragShape,
}

impl FragmentSpec {
    /// Accumulator element type for this input format.
    pub const fn accumulator(self) -> ScalarType {
        match self.elem {
            ScalarType::F16 | ScalarType::Bf16 => ScalarType::F32,
            other => other,
        }
    }
}

/// One row of a target's fragment table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentEntry {
    pub elem: ScalarType,
    /// Storage bits of one input value (see the module docs).
    pub bits: u8,
    /// The accumulator type (`f32`, or `i32` for the integer entries).
    pub acc: ScalarType,
    /// The lowest tier at which the entry is available.
    pub tier: KernelTier,
    pub shape: FragShape,
    pub precision: FragPrecision,
}

impl FragmentEntry {
    /// Whether the entry serves a request for `spec` at `tier`, with values
    /// of the element type's own width.
    pub fn serves(&self, spec: FragmentSpec, tier: KernelTier) -> bool {
        self.serves_bits(
            spec,
            u8::try_from(spec.elem.size_bytes() * 8).unwrap_or(u8::MAX),
            tier,
        )
    }

    /// Whether the entry serves a request for `spec` at `tier` with input
    /// values of `bits` storage bits (4 for a sub-byte request).
    pub fn serves_bits(&self, spec: FragmentSpec, bits: u8, tier: KernelTier) -> bool {
        self.elem == spec.elem && self.bits == bits && self.shape == spec.shape && self.tier <= tier
    }
}
