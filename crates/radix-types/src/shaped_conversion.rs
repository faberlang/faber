//! Type facts shared by shaped element conversions and their consumers.

use crate::{IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapedFamily {
    Tensor,
    Vector,
    Matrix,
}

/// The family, scalar element and shape of a value, through aliases and access markers.
pub fn parts(types: &TypeTable, ty: TypeId) -> Option<(ShapedFamily, TypeId, IndexId)> {
    Some(match *types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(elem, shape) => (ShapedFamily::Tensor, elem, shape),
        Type::Vector(elem, shape) => (ShapedFamily::Vector, elem, shape),
        Type::Matrix(elem, shape) => (ShapedFamily::Matrix, elem, shape),
        _ => return None,
    })
}

/// Plain float formats with a non-failing lane conversion in either direction.
/// Policy floats can fail or clamp and do not belong to this subset.
pub fn lane_float(types: &TypeTable, elem: TypeId) -> bool {
    matches!(
        types.get(types.peel_access_marker(elem).1),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64
            )
    )
}

/// Compare the declared axes, recognizing literal arithmetic and the scalar
/// spelling of a one-axis shape. An unresolved extent is not shape evidence.
pub fn same_shape(types: &TypeTable, left: IndexId, right: IndexId) -> bool {
    use crate::IndexExpr;
    let axes = |root| match types.get_index(root) {
        IndexExpr::Tuple(axes) => axes.clone(),
        _ => vec![root],
    };
    let left = axes(left);
    let right = axes(right);
    left.len() == right.len()
        && left.into_iter().zip(right).all(|(left, right)| {
            if [left, right].into_iter().any(|id| {
                matches!(
                    types.get_index(id),
                    IndexExpr::Infer(_) | IndexExpr::Unspecified | IndexExpr::Tuple(_)
                )
            }) {
                return false;
            }
            match (
                crate::evaluate_index_dimension(left, types),
                crate::evaluate_index_dimension(right, types),
            ) {
                (Ok(Some(left)), Ok(Some(right))) => left == right,
                (Ok(None), Ok(None)) => types.index_equals(left, right),
                _ => false,
            }
        })
}

/// Contract for a policy-free cast and its transpose in AIR.
pub fn plain_float_tensor_cast(types: &TypeTable, source: TypeId, target: TypeId) -> bool {
    matches!((parts(types, source), parts(types, target)),
        (Some((ShapedFamily::Tensor, from, src)), Some((ShapedFamily::Tensor, to, dst)))
            if lane_float(types, from) && lane_float(types, to) && same_shape(types, src, dst))
}
