//! Internal reference contract for fused whole-shape comparisons.
//!
//! This is a building block, not a source-language operation or a lowering.
//! Operands borrow their storage; evaluation does not construct a boolean mask.

use crate::{IndexId, TypeId};

/// The ordered element predicate used by an all-element comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedCompareOp {
    Below,
    BelowEq,
    Above,
    AboveEq,
}

/// Aggregate family, kept distinct even when dimensions happen to agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedFamily {
    Tensor,
    Vector,
    Matrix,
}

/// Shape and element type in the analysis-local type and index tables.
/// The producer must establish numeric elements and compatible operand shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapedCompareType {
    pub family: ShapedFamily,
    pub element: TypeId,
    pub shape: IndexId,
}

/// Ordered operand handles. A scalar pair cannot represent a shaped comparison.
/// Both shaped operands in `Shapes` must have the type described by the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedCompareOperands<T> {
    Shapes { left: T, right: T },
    ShapeScalar { left: T, right: T },
    ScalarShape { left: T, right: T },
}

/// Phase-independent carrier for a fused comparison, before any IR integration.
/// Handles belong to the owning phase; the result is a scalar boolean, not a mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapedCompare<T> {
    pub op: ShapedCompareOp,
    pub ty: ShapedCompareType,
    pub operands: ShapedCompareOperands<T>,
}

impl<T> ShapedCompare<T> {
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
