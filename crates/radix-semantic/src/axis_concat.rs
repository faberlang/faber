//! Internal axis-concatenation validation and result-shape computation.
//!
//! The checker consumes already checked peer tensor types and a statically resolved,
//! zero-based axis. It reads no source spelling, method admission, or lowering state, and
//! writes no diagnostic: rejection is a typed error the caller maps at its own seam.
//!
//! Peers must be dense tensors carrying one element type and one known positive rank, and
//! the axis must lie below that rank. Nothing is broadcast or coerced. Every non-concat
//! axis compares all statically known peer extents, including those after a dynamic peer;
//! the result keeps a common known extent, or a common symbolic term when every peer
//! states the same one, and otherwise carries a runtime witness read from the result
//! carrier. The concat axis is the checked sum in operand order, folding concrete terms
//! and keeping a representable symbolic sum; a runtime peer extent makes it a witness too.
//! An equality that cannot be proven between peers stays a runtime obligation: it is
//! neither reported nor turned into an inference equality.

use radix_types::{IndexArithmeticError, add_index_terms, evaluate_index_dimension};

use crate::{IndexExpr, IndexId, RuntimeExtentId, Type, TypeId, TypeTable};

/// Why a peer list is not a valid axis concatenation.
///
/// `peer` and `other` are zero-based operand indices; `axis` is a zero-based result axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisConcatError {
    /// Fewer than two peers were supplied.
    TooFewPeers,
    /// The peer is not a dense tensor.
    NotDenseTensor {
        /// Offending operand index.
        peer: usize,
    },
    /// The peer's element type differs from the first peer's.
    ElementMismatch {
        /// Offending operand index.
        peer: usize,
    },
    /// The peer's rank is not statically known or is zero.
    RankUnavailable {
        /// Offending operand index.
        peer: usize,
    },
    /// The peer's rank differs from the first peer's rank.
    RankMismatch {
        /// Offending operand index.
        peer: usize,
    },
    /// The axis is not below the common rank.
    AxisOutOfRange,
    /// Two peers declare different statically known extents on a non-concat axis.
    ExtentConflict {
        /// Zero-based result axis of the conflict.
        axis: usize,
        /// Operand stating a different known extent.
        peer: usize,
        /// Earlier operand that first stated the other known extent.
        other: usize,
    },
    /// A known peer extent, or the concat-axis sum, exceeds the natural carrier.
    ExtentOverflow {
        /// Zero-based axis whose extent is not representable.
        axis: usize,
    },
}

/// How one peer states one axis extent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stated {
    /// A statically evaluated natural.
    Known(u64),
    /// A symbolic term with no runtime or unresolved leaf.
    Symbolic(IndexId),
    /// Carries a runtime origin, an inference hole, or a range: only a witness names it.
    Runtime,
}

/// Compute the result shape of concatenating `peers` along `axis`.
///
/// Peers are resolved tensor types in `types`; inference holes are not solved here, and
/// access markers are only peeled. A bare scalar shape denotes rank one, and the result is
/// always a shape tuple. `expression` is the HIR identity of the result carrier, which the
/// runtime witnesses read. Interned terms belong to `types`.
///
/// # Errors
///
/// Returns the first [`AxisConcatError`] in check order: arity, dense tensor and element
/// identity, rank, axis range, every non-concat axis, then the concat-axis sum. A later
/// failure does not roll back terms interned by an earlier step.
pub fn axis_concat_result_shape(
    peers: &[TypeId],
    axis: usize,
    expression: u32,
    types: &mut TypeTable,
) -> Result<IndexId, AxisConcatError> {
    if peers.len() < 2 {
        return Err(AxisConcatError::TooFewPeers);
    }
    let (element, first_dims) = checked_peer(0, peers[0], types)?;
    let rank = first_dims.len();
    let mut shapes = vec![first_dims];
    for (peer, &ty) in peers[1..].iter().enumerate() {
        let (peer_element, dims) = checked_peer(peer + 1, ty, types)?;
        if !types.equals(element, peer_element) {
            return Err(AxisConcatError::ElementMismatch { peer: peer + 1 });
        }
        if dims.len() != rank {
            return Err(AxisConcatError::RankMismatch { peer: peer + 1 });
        }
        shapes.push(dims);
    }
    if axis >= rank {
        return Err(AxisConcatError::AxisOutOfRange);
    }
    let mut result = Vec::with_capacity(rank);
    for dim in 0..rank {
        let extent = if dim == axis {
            concat_extent(&shapes, dim, expression, types)?
        } else {
            shared_extent(&shapes, dim, expression, types)?
        };
        result.push(extent);
    }
    Ok(types.intern_index(IndexExpr::Tuple(result)))
}

/// Resolve one peer to its element type and ordered per-axis extent terms.
fn checked_peer(
    peer: usize,
    ty: TypeId,
    types: &TypeTable,
) -> Result<(TypeId, Vec<IndexId>), AxisConcatError> {
    let resolved = types.peel_access_marker(ty).1;
    let Type::Tensor(element, shape) = types.get(resolved) else {
        return Err(AxisConcatError::NotDenseTensor { peer });
    };
    match peer_dimensions(*shape, types) {
        Some(dims) if !dims.is_empty() => Ok((*element, dims)),
        _ => Err(AxisConcatError::RankUnavailable { peer }),
    }
}

/// A peer's ordered axis terms; a bare scalar shape is rank one.
///
/// Returns `None` when the rank is not statically known: an omitted shape, a whole-shape
/// hole, or a length range.
fn peer_dimensions(shape: IndexId, types: &TypeTable) -> Option<Vec<IndexId>> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => Some(dims.clone()),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(vec![shape]),
        IndexExpr::LengthRange { .. } | IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
    }
}

/// The merged non-concat extent on axis `dim`: the common known natural, else the common
/// symbolic term, else a runtime witness.
fn shared_extent(
    shapes: &[Vec<IndexId>],
    dim: usize,
    expression: u32,
    types: &mut TypeTable,
) -> Result<IndexId, AxisConcatError> {
    let mut known: Option<(usize, u64)> = None;
    let mut symbolic: Option<IndexId> = None;
    let mut symbolic_live = true;
    for (peer, dims) in shapes.iter().enumerate() {
        match stated(dims[dim], types).map_err(|_| AxisConcatError::ExtentOverflow { axis: dim })? {
            Stated::Known(value) => match known {
                None => known = Some((peer, value)),
                Some((other, first)) if first != value => {
                    return Err(AxisConcatError::ExtentConflict {
                        axis: dim,
                        peer,
                        other,
                    });
                }
                Some(_) => {}
            },
            Stated::Symbolic(term) => match symbolic {
                None if symbolic_live => symbolic = Some(term),
                Some(first)
                    if symbolic_live
                        && !radix_types::index_terms_linear_equal(first, term, types) =>
                {
                    symbolic_live = false;
                }
                _ => {}
            },
            Stated::Runtime => symbolic_live = false,
        }
    }
    if let Some((_, value)) = known {
        return Ok(types.intern_index(IndexExpr::Literal(value)));
    }
    if let (true, Some(term)) = (symbolic_live, symbolic) {
        return Ok(term);
    }
    witness(dim, expression).map(|expr| types.intern_index(expr))
}

/// The concat-axis extent: the checked sum in operand order, or a runtime witness when any
/// peer extent is itself a runtime carrier.
fn concat_extent(
    shapes: &[Vec<IndexId>],
    dim: usize,
    expression: u32,
    types: &mut TypeTable,
) -> Result<IndexId, AxisConcatError> {
    let Some((first, rest)) = shapes.split_first() else {
        return Err(AxisConcatError::TooFewPeers);
    };
    let overflow = |_| AxisConcatError::ExtentOverflow { axis: dim };
    if is_runtime_extent(first, dim, types).map_err(overflow)? {
        return witness(dim, expression).map(|expr| types.intern_index(expr));
    }
    let mut sum = first[dim];
    for dims in rest {
        if is_runtime_extent(dims, dim, types).map_err(overflow)? {
            return witness(dim, expression).map(|expr| types.intern_index(expr));
        }
        sum = add_index_terms(types, sum, dims[dim]).map_err(overflow)?;
    }
    Ok(sum)
}

/// Whether the peer's extent on `dim` is a runtime carrier.
fn is_runtime_extent(
    dims: &[IndexId],
    dim: usize,
    types: &TypeTable,
) -> Result<bool, IndexArithmeticError> {
    Ok(stated(dims[dim], types)? == Stated::Runtime)
}

/// How a peer states one extent.
fn stated(term: IndexId, types: &TypeTable) -> Result<Stated, IndexArithmeticError> {
    if carries_runtime_leaf(term, types) {
        return Ok(Stated::Runtime);
    }
    match evaluate_index_dimension(term, types)? {
        Some(value) => Ok(Stated::Known(value)),
        None => Ok(Stated::Symbolic(term)),
    }
}

/// A runtime witness reading axis `dim` of the result carrier `expression`.
fn witness(dim: usize, expression: u32) -> Result<IndexExpr, AxisConcatError> {
    let axis = u32::try_from(dim).map_err(|_| AxisConcatError::AxisOutOfRange)?;
    Ok(IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
        expression,
        axis,
    }))
}

/// Whether an extent term has a leaf that only a runtime witness can name.
fn carries_runtime_leaf(term: IndexId, types: &TypeTable) -> bool {
    match types.get_index(term) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) => false,
        IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
        | IndexExpr::Tuple(_) => true,
        IndexExpr::Affine { base, .. }
        | IndexExpr::Divide {
            numerator: base, ..
        }
        | IndexExpr::Scale { base, .. } => carries_runtime_leaf(*base, types),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            carries_runtime_leaf(*lhs, types) || carries_runtime_leaf(*rhs, types)
        }
    }
}
