//! Internal typed carrier and reference contract for fused whole-shape comparisons.
//!
//! Operands borrow their storage; evaluation reduces directly to a scalar boolean
//! without constructing an intermediate boolean mask buffer. This carrier is shared
//! across HIR, MIR, and KIR; it is not yet exposed as a Faber language surface.

use crate::{IndexId, TypeId};
use serde::{Deserialize, Serialize};

/// The ordered element predicate used by an all-element comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapedCompareOp {
    Below,
    BelowEq,
    Above,
    AboveEq,
}

impl ShapedCompareOp {
    /// Canonical lowercase operation name for diagnostics, dumps, and stats.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Below => "below",
            Self::BelowEq => "beloweq",
            Self::Above => "above",
            Self::AboveEq => "aboveeq",
        }
    }

    /// Stable C-ABI code shared between CLIF codegen and runtime helpers.
    #[must_use]
    pub const fn code(self) -> i64 {
        match self {
            Self::Below => 0,
            Self::BelowEq => 1,
            Self::Above => 2,
            Self::AboveEq => 3,
        }
    }

    /// Decode a C-ABI operation code back to its comparison predicate.
    #[must_use]
    pub const fn from_code(code: i64) -> Option<Self> {
        match code {
            0 => Some(Self::Below),
            1 => Some(Self::BelowEq),
            2 => Some(Self::Above),
            3 => Some(Self::AboveEq),
            _ => None,
        }
    }
}

/// Aggregate family, kept distinct even when dimensions happen to agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapedFamily {
    Tensor,
    Vector,
    Matrix,
}

impl ShapedFamily {
    /// Canonical lowercase family name for dumps and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
        }
    }
}

/// Which operand position(s) carry a shaped aggregate versus a broadcast scalar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapedCompareBroadcast {
    /// Both operands are shaped aggregates of the same family and shape.
    Shapes,
    /// Left operand is shaped; right operand is a broadcast scalar.
    ShapeScalar,
    /// Left operand is a broadcast scalar; right operand is shaped.
    ScalarShape,
}

impl ShapedCompareBroadcast {
    /// Canonical lowercase broadcast mode name for dumps and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Shapes => "shapes",
            Self::ShapeScalar => "shape_scalar",
            Self::ScalarShape => "scalar_shape",
        }
    }
}

/// Shape and element type in the analysis-local type and index tables.
/// The producer must establish numeric elements and compatible operand shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShapedCompareType {
    pub family: ShapedFamily,
    pub element: TypeId,
    pub shape: IndexId,
}

/// Ordered operand handles. A scalar pair cannot represent a shaped comparison.
/// Both shaped operands in `Shapes` must have the type described by the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShapedCompareOperands<T> {
    Shapes { left: T, right: T },
    ShapeScalar { left: T, right: T },
    ScalarShape { left: T, right: T },
}

impl<T> ShapedCompareOperands<T> {
    /// Broadcast classification of this operand pair.
    #[must_use]
    pub const fn broadcast(&self) -> ShapedCompareBroadcast {
        match self {
            Self::Shapes { .. } => ShapedCompareBroadcast::Shapes,
            Self::ShapeScalar { .. } => ShapedCompareBroadcast::ShapeScalar,
            Self::ScalarShape { .. } => ShapedCompareBroadcast::ScalarShape,
        }
    }

    /// Left operand in source evaluation order.
    #[must_use]
    pub const fn left(&self) -> &T {
        match self {
            Self::Shapes { left, .. }
            | Self::ShapeScalar { left, .. }
            | Self::ScalarShape { left, .. } => left,
        }
    }

    /// Right operand in source evaluation order.
    #[must_use]
    pub const fn right(&self) -> &T {
        match self {
            Self::Shapes { right, .. }
            | Self::ShapeScalar { right, .. }
            | Self::ScalarShape { right, .. } => right,
        }
    }

    /// Mutable reference to the left operand in source evaluation order.
    #[must_use]
    pub const fn left_mut(&mut self) -> &mut T {
        match self {
            Self::Shapes { left, .. }
            | Self::ShapeScalar { left, .. }
            | Self::ScalarShape { left, .. } => left,
        }
    }

    /// Mutable reference to the right operand in source evaluation order.
    #[must_use]
    pub const fn right_mut(&mut self) -> &mut T {
        match self {
            Self::Shapes { right, .. }
            | Self::ShapeScalar { right, .. }
            | Self::ScalarShape { right, .. } => right,
        }
    }

    /// Mutable references to both operands in source evaluation order.
    #[must_use]
    pub const fn both_mut(&mut self) -> (&mut T, &mut T) {
        match self {
            Self::Shapes { left, right }
            | Self::ShapeScalar { left, right }
            | Self::ScalarShape { left, right } => (left, right),
        }
    }

    /// Consume into `(left, right)` in source evaluation order.
    #[must_use]
    pub fn into_pair(self) -> (T, T) {
        match self {
            Self::Shapes { left, right }
            | Self::ShapeScalar { left, right }
            | Self::ScalarShape { left, right } => (left, right),
        }
    }
}

/// Phase-independent carrier for a fused comparison, shared across IR phases.
/// Handles belong to the owning phase; the result is a scalar boolean, not a mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShapedCompare<T> {
    pub op: ShapedCompareOp,
    pub ty: ShapedCompareType,
    pub operands: ShapedCompareOperands<T>,
}

impl<T> ShapedCompare<T> {
    /// Broadcast classification of this comparison's operands.
    #[must_use]
    pub const fn broadcast(&self) -> ShapedCompareBroadcast {
        self.operands.broadcast()
    }

    /// Translate operands in evaluation order, stopping if lowering either operand fails.
    pub fn try_map_operands<U, E>(
        self,
        mut map: impl FnMut(T) -> Result<U, E>,
    ) -> Result<ShapedCompare<U>, E> {
        let operands = match self.operands {
            ShapedCompareOperands::Shapes { left, right } => ShapedCompareOperands::Shapes {
                left: map(left)?,
                right: map(right)?,
            },
            ShapedCompareOperands::ShapeScalar { left, right } => {
                ShapedCompareOperands::ShapeScalar {
                    left: map(left)?,
                    right: map(right)?,
                }
            }
            ShapedCompareOperands::ScalarShape { left, right } => {
                ShapedCompareOperands::ScalarShape {
                    left: map(left)?,
                    right: map(right)?,
                }
            }
        };
        Ok(ShapedCompare {
            op: self.op,
            ty: self.ty,
            operands,
        })
    }

    /// Translate phase-local operand handles without changing their order or broadcast side.
    pub fn map_operands<U>(self, mut map: impl FnMut(T) -> U) -> ShapedCompare<U> {
        let operands = match self.operands {
            ShapedCompareOperands::Shapes { left, right } => ShapedCompareOperands::Shapes {
                left: map(left),
                right: map(right),
            },
            ShapedCompareOperands::ShapeScalar { left, right } => {
                ShapedCompareOperands::ShapeScalar {
                    left: map(left),
                    right: map(right),
                }
            }
            ShapedCompareOperands::ScalarShape { left, right } => {
                ShapedCompareOperands::ScalarShape {
                    left: map(left),
                    right: map(right),
                }
            }
        };
        ShapedCompare {
            op: self.op,
            ty: self.ty,
            operands,
        }
    }
}

/// A scalar or contiguous row-major shaped operand.
#[derive(Debug, Clone, Copy)]
pub enum ShapedOperand<'a, T> {
    Scalar(&'a T),
    Shaped {
        family: ShapedFamily,
        shape: &'a [usize],
        values: &'a [T],
    },
}

/// Invalid operands for the reference comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedCompareError {
    ScalarPair,
    InvalidShape,
    ShapeMismatch,
}

fn validate<T>(operand: &ShapedOperand<'_, T>) -> Result<(), ShapedCompareError> {
    if let ShapedOperand::Shaped {
        family,
        shape,
        values,
    } = operand
    {
        if matches!(family, ShapedFamily::Vector) && shape.len() != 1
            || matches!(family, ShapedFamily::Matrix) && shape.len() != 2
        {
            return Err(ShapedCompareError::InvalidShape);
        }
        // A zero extent makes the product zero even when other extents would overflow.
        let count = if shape.contains(&0) {
            Some(0)
        } else {
            shape
                .iter()
                .try_fold(1usize, |n, extent| n.checked_mul(*extent))
        };
        if count != Some(values.len()) {
            return Err(ShapedCompareError::InvalidShape);
        }
    }
    Ok(())
}

/// Evaluate without allocating a mask, stopping at the first false comparison.
///
/// This reference implementation assumes `T` has numeric comparison semantics;
/// type checking must establish that before it is used. Unordered comparisons,
/// including floating-point NaNs, return false.
pub fn shaped_compare_all<T: PartialOrd>(
    op: ShapedCompareOp,
    left: ShapedOperand<'_, T>,
    right: ShapedOperand<'_, T>,
) -> Result<bool, ShapedCompareError> {
    validate(&left)?;
    validate(&right)?;
    let compare = |a: &T, b: &T| match op {
        ShapedCompareOp::Below => a < b,
        ShapedCompareOp::BelowEq => a <= b,
        ShapedCompareOp::Above => a > b,
        ShapedCompareOp::AboveEq => a >= b,
    };
    match (left, right) {
        (ShapedOperand::Scalar(_), ShapedOperand::Scalar(_)) => Err(ShapedCompareError::ScalarPair),
        (ShapedOperand::Shaped { values, .. }, ShapedOperand::Scalar(b)) => {
            Ok(values.iter().all(|a| compare(a, b)))
        }
        (ShapedOperand::Scalar(a), ShapedOperand::Shaped { values, .. }) => {
            Ok(values.iter().all(|b| compare(a, b)))
        }
        (
            ShapedOperand::Shaped {
                family: af,
                shape: ashape,
                values: a,
            },
            ShapedOperand::Shaped {
                family: bf,
                shape: bshape,
                values: b,
            },
        ) => {
            if af != bf || ashape != bshape {
                return Err(ShapedCompareError::ShapeMismatch);
            }
            Ok(a.iter().zip(b).all(|(a, b)| compare(a, b)))
        }
    }
}
