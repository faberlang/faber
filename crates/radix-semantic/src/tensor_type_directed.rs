//! Recognition of statically complete tensor types for construction and reshape checks.
//!
//! Given a type ID and its arena, this module exposes the tensor payload and concrete shape
//! without changing HIR or resolving inference. Aliases and at most one access marker are peeled;
//! IDs must be valid in the supplied table, with acyclic type/index references. Success preserves
//! the original element/shape identities and adds an owned axis-ordered extent vector; it does
//! not create a new semantic type. Unavailable, invalid, or unrepresentable dimensions return
//! `None`, not diagnostics, so callers needing a specific failure reason must inspect separately.
//!
//! `passes::typecheck::tensor_type_directed` and `passes::typecheck::intrinsics` own argument
//! validation and diagnostic emission. Runtime-shape receiver operations are distinct from
//! the static type-argument forms recognized here. A recognized tensor can still be incomplete:
//! use `is_tensor_type` for carrier identity and `complete_tensor_type` only when concrete
//! extents are required. These helpers do no I/O or construction of tensor values; the returned
//! IDs still borrow their meaning from the caller's arena.

use super::{Type, TypeId, TypeTable, i64s_from_literal_index};

/// Tensor payload with dimensions evaluated to nonnegative `i64` values.
///
/// `complete_tensor_type` constructs coherent rows; public fields do not enforce coherence
/// if callers assemble a row themselves. Completeness concerns the shape, not whether the
/// element type is inferred or legal for a particular operation. Cloning a row copies the
/// extent vector but does not clone the type/index arena: its IDs retain their original scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompleteTensorType {
    /// Element type in the input type table; no element admissibility check is implied.
    pub elem: TypeId,
    /// Original tensor shape index in that table, before dimension evaluation. A scalar shape
    /// yields one axis in `dims`; a tuple shape yields one axis per tuple child.
    pub shape: super::index::IndexId,
    /// Evaluated extents in axis order. An empty vector is a rank-zero tuple shape;
    /// zero extents are retained, and no total element-count/product check is performed.
    pub dims: Vec<i64>,
}

/// Explanation when an operation requires a tensor type with fully concrete dimensions.
pub const TENSOR_TYPE_ARG_INCOMPLETE_MSG: &str = "tensor type argument must be a complete tensor type such as tf32[2, 2] or tensor<numerus, [4]>";
/// Migration explanation for the removed module-level `structa_forma` spelling.
pub const TENSOR_STRUCTA_FORMA_OLD_FORM_MSG: &str =
    "tensor.structa_forma was removed; use tensor.structa<CompleteTensorType>(data)";
/// Explanation directing type arguments from receiver `creata` to module construction.
pub const TENSOR_RECEIVER_CREATA_TYPE_ARGS_MSG: &str = "tensor receiver creata does not accept type arguments; use tensor.creata<CompleteTensorType>(fill)";
/// Migration explanation for retired receiver `structa` calls.
pub const TENSOR_STRUCTA_RENAMED_MSG: &str =
    "tensor receiver method structa is retired; use the data ↦ tensor conversion";
/// Explanation when static reshape would change the tensor's element type.
pub const TENSOR_FORMA_TYPE_ARG_ELEMENT_MSG: &str =
    "formata target element type must match the receiver element type";
/// Explanation separating static `formata` type arguments from runtime `forma` values.
pub const TENSOR_FORMA_VALUE_ARGS_MSG: &str =
    "formata does not accept value arguments; use grid.forma(shape) for runtime reshape";

/// Borrow the carrier after alias and single access-marker peeling, without inference
/// substitution. Any alias exposed by normalization is followed before returning the payload.
pub(crate) fn normalized_type(ty: TypeId, types: &TypeTable) -> &Type {
    // Peel aliases and the declared access marker (`ref`/`mut`/`own`/`copy`)
    // so a copy-marked tensor local still normalizes to its tensor payload.
    let (_, payload) = types.peel_access_marker(ty);
    match types.get(payload) {
        Type::Alias(_, inner) => normalized_type(*inner, types),
        other => other,
    }
}

/// Extract a tensor payload whose shape can be evaluated into `i64` extents.
///
/// Accepts literal dimensions and fully concrete affine/exact-division terms, including a
/// scalar shape as one axis and an empty tuple as rank zero. Returns `None` for non-tensors,
/// symbolic/runtime/inference/unspecified dimensions, invalid arithmetic, or values above
/// `i64::MAX`. One failing axis rejects the whole shape; there is no partial extent vector.
/// It neither substitutes inferred types nor validates or dereferences the element type.
/// A zero extent or rank-zero shape is complete here, even if an operation disallows it.
/// Nested tuple axes are refused rather than flattened: each axis must evaluate as one scalar.
/// For example, tuple extents `[2, 0]` produce `Some` with `dims == [2, 0]`; an axis containing
/// another tuple produces `None`. Failure leaves the type/index arena unchanged and does not
/// distinguish a non-tensor from an unavailable dimension.
///
/// # Panics
/// Panics on out-of-range type or index IDs. References must belong to `types` and be acyclic.
#[must_use]
pub fn complete_tensor_type(ty: TypeId, types: &TypeTable) -> Option<CompleteTensorType> {
    let Type::Tensor(elem, shape) = normalized_type(ty, types) else {
        return None;
    };
    let dims = i64s_from_literal_index(*shape, types)?;
    Some(CompleteTensorType {
        elem: *elem,
        shape: *shape,
        dims,
    })
}

/// Recognize a tensor through aliases and at most one access-marker wrapper.
///
/// Returns `true` even for a symbolic, inferred, or unspecified shape, without resolving a
/// type inference hole to a tensor. Nested access markers beyond the first return `false`.
/// Unlike `complete_tensor_type`, this query never visits the shape index or the element.
/// `ty` and aliases traversed during normalization must be valid and acyclic in `types`.
///
/// # Panics
/// Panics on an out-of-range type ID encountered during normalization.
#[must_use]
pub fn is_tensor_type(ty: TypeId, types: &TypeTable) -> bool {
    matches!(normalized_type(ty, types), Type::Tensor(_, _))
}

/// A normalized product of literal extents and declared size parameters.
/// Parameter identities belong to the type table's interner and are sorted by symbol.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CountTerm {
    /// Product of literal axes; one for a rank-zero or all-symbolic shape.
    pub coefficient: u64,
    /// Declared size parameters, including repeated factors.
    pub factors: Vec<radix_lexer::Symbol>,
}

/// Build a count term from a scalar or tuple shape, without assuming unknown extents.
///
/// Only literals and declared size parameters are accepted. Unsupported axes and
/// literal overflow return `None`; a literal zero makes every otherwise valid
/// product zero, even if the other literal factors would overflow.
#[must_use]
pub fn count_term(shape: super::index::IndexId, types: &TypeTable) -> Option<CountTerm> {
    use super::index::IndexExpr;
    let axes = match types.get_index(shape) {
        IndexExpr::Tuple(axes) => axes.as_slice(),
        _ => std::slice::from_ref(&shape),
    };
    let mut literals = Vec::new();
    let mut factors = Vec::new();
    for axis in axes {
        match types.get_index(*axis) {
            IndexExpr::Literal(value) => literals.push(*value),
            IndexExpr::Param(symbol) => factors.push(*symbol),
            _ => return None,
        }
    }
    if literals.contains(&0) {
        return Some(CountTerm {
            coefficient: 0,
            factors: Vec::new(),
        });
    }
    let coefficient = literals.into_iter().try_fold(1_u64, u64::checked_mul)?;
    factors.sort_unstable_by_key(|symbol| symbol.0);
    Some(CountTerm {
        coefficient,
        factors,
    })
}

/// Origin of a count equality proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountProof {
    /// Both normalized products are identical.
    Static,
    /// A dominating assertion establishes the equality.
    Fact,
}
