//! Width-expression lowering and limited shape recognition for `vector<T, size N>`.
//!
//! Widths share the type table's index arena with tensor shapes but denote a single dimension.
//! Lowering delegates `ShapeExpr` terms after unwrapping a one-element outer surface tuple,
//! using the caller's resolver and extending its type table. Syntax symbols must share that
//! resolver's interner; returned IDs belong to the supplied table. Only the outer tuple arity
//! is checked here, not every nested term's scalar shape. Errors carry an issue plus explanatory
//! message; this module does not emit diagnostics or roll back arena allocations on failure.
//!
//! Read-only queries require valid, acyclic index references from the supplied table and
//! separate shape recognition from concrete `u8` extraction. Neither establishes a positive
//! width or target-supported lane count. Type lowering/checking must enforce those additional
//! constraints. General shape arithmetic and name resolution live in `figura`/`radix-types`;
//! these helpers perform no file access, tool invocation, or runtime evaluation. Resolution in
//! `passes::resolve` uses this lowerer; HIR type lowering in `lower::types` has an extent-context
//! lowerer of its own. Do not assume changing this helper alone changes every width entry path.
//! The three operations are deliberately weaker than full type admission: lowering constructs
//! an index, shape recognition admits a symbolic form, and literal extraction obtains a small
//! concrete count. A caller requiring a usable static lane count must not substitute one
//! operation's success for another's.

use super::index::{IndexExpr, IndexId};
use super::{Resolver, TypeTable};
use radix_syntax::ShapeExpr;

/// Explanation for a vector type missing its complete element/width argument form.
pub const VECTOR_INCOMPLETE_MSG: &str =
    "vector requires element type and width; use vector<T, size N>";
/// Explanation for an omitted vector width, including generic and shorthand spellings.
pub const VECTOR_MISSING_WIDTH_MSG: &str =
    "vector requires a width; use vector<T, size 4> or vf32[4]";
/// Explanation for an empty or multi-axis surface tuple used as a vector width.
pub const VECTOR_WIDTH_SINGLE_DIM_MSG: &str = "vector width must be a single dimension";
/// Stable diagnostic issue paired with `VECTOR_WIDTH_SINGLE_DIM_MSG`.
pub const VECTOR_WIDTH_SINGLE_DIM_ISSUE: &str = "vector_width_single_dim";

/// Failure to lower a surface width, ready for a caller to attach a diagnostic span.
///
/// `issue` is the machine-facing identity; `message` preserves the shared shape-lowering
/// explanation. No source span is retained and constructing this value emits nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorWidthError {
    /// Stable issue slug, or `unknown_vector_width_error` for an unmapped shared message.
    pub issue: &'static str,
    /// Explanatory text from width validation or the delegated `Figura` lowerer. Preserve this
    /// alongside `issue`: arithmetic failures share one issue, while the message distinguishes
    /// causes such as division by zero and a negative concrete extent.
    pub message: &'static str,
}

impl VectorWidthError {
    /// Preserve an explicitly paired width issue and explanation.
    const fn new(issue: &'static str, message: &'static str) -> Self {
        Self { issue, message }
    }

    /// Adapt the message-only shared lowerer: arithmetic failures share an issue, known name
    /// failures retain distinct identities, and unknown text remains visible with a fallback slug.
    fn from_message(message: &'static str) -> Self {
        let issue = if crate::shape::figura_arithmetic_reason(message).is_some() {
            "figura_arithmetic_invalid"
        } else {
            match message {
                crate::FIGURA_NOT_INDEX_PARAM_MSG => "figura_not_index_param",
                crate::FIGURA_TYPE_PARAM_IN_INDEX_MSG => "figura_type_param_in_index",
                crate::FIGURA_UNKNOWN_INDEX_MSG => "figura_unknown_index",
                _ => "unknown_vector_width_error",
            }
        };
        Self { issue, message }
    }
}

/// Lower surface width syntax into `types` without final scalar or lane-count validation.
///
/// A one-element tuple is unwrapped once; the resulting expression is delegated to the
/// shared `Figura` lowerer with `resolver`. The returned ID belongs to `types`. This is not
/// a final scalar-shape or lane-count check: zero, symbolic dimensions, and nested tuples
/// can lower successfully. A tuple exposed after unwrapping is handled by the general shape
/// lowerer, not recursively unwrapped by this helper. Syntax names must share the resolver's
/// symbol context. Arena allocations already made by delegated lowering remain on failure.
/// Every `_` lowered by the shared helper creates a fresh inference variable; successful
/// repeated lowering is not an identity-preserving lookup. The returned index can therefore
/// require subsequent inference even though width syntax was accepted.
///
/// # Errors
/// Returns `VectorWidthError` for an outer tuple with other than one element, unresolved or
/// non-size names, type parameters used as sizes, unsupported lifted shape forms, or invalid
/// concrete shape arithmetic. Unmapped delegated messages use the fallback issue slug.
pub fn lower_vector_width_expr(
    width: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<IndexId, VectorWidthError> {
    match width {
        ShapeExpr::Tuple(dims) if dims.len() == 1 => {
            crate::lower_figura_expr(&dims[0], resolver, types)
                .map_err(VectorWidthError::from_message)
        }
        ShapeExpr::Tuple(_) => Err(VectorWidthError::new(
            VECTOR_WIDTH_SINGLE_DIM_ISSUE,
            VECTOR_WIDTH_SINGLE_DIM_MSG,
        )),
        other => {
            crate::lower_figura_expr(other, resolver, types).map_err(VectorWidthError::from_message)
        }
    }
}

/// Evaluate a scalar width, or the child of a one-element tuple, if it fits in `u8`.
///
/// Literal, concrete affine, and exact-division terms can succeed, including zero. Returns
/// `None` for symbolic/runtime/inference/unspecified terms, non-scalar tuples, invalid
/// arithmetic, or values above 255. A nested tuple child fails scalar evaluation rather than
/// being recursively unwrapped. No inference substitution or target-width check is done.
/// An arithmetic term with an unknown parameter returns `None` even when its eventual value
/// could fit. A literal 256 also returns `None`, but remains a scalar index; callers needing
/// to distinguish these causes must inspect or evaluate the term separately.
///
/// # Panics
/// Panics on an out-of-range index ID; all traversed IDs must belong to `types` and be acyclic.
#[must_use]
pub fn literal_vector_width(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => index_literal_u8(index_id, types),
        IndexExpr::Tuple(dims) if dims.len() == 1 => index_literal_u8(dims[0], types),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified
        | IndexExpr::Tuple(_) => None,
    }
}

/// Collapse evaluator errors, unknown values, and `u8` overflow into the query's `None`.
fn index_literal_u8(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    let value = radix_types::evaluate_index_dimension(index_id, types).ok()??;
    u8::try_from(value).ok()
}

/// Recognize the index forms admitted by this width-shape predicate.
///
/// Bare literals, parameters, and inference holes are accepted. Affine/division terms must
/// have no concrete evaluation error and be rooted in a literal or parameter, not a runtime
/// extent or inference hole. A tuple is checked only for length one, without inspecting its
/// child; runtime and unspecified terms are otherwise refused. For example, a one-child
/// tuple containing an unspecified term passes this predicate but fails `literal_vector_width`.
/// Thus `true` is not a proof of a scalar, concrete, positive, or target-supported lane count.
/// For arithmetic over a parameter, evaluation can be `Ok(None)`: this admits an unresolved
/// obligation, not a guarantee that every later substitution is nonnegative and exact.
/// Neither this predicate nor `literal_vector_width` updates inference substitutions.
///
/// # Panics
/// Panics on out-of-range traversed IDs; references must belong to `types` and be acyclic.
#[must_use]
pub fn is_vector_width_shape(index_id: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) | IndexExpr::Infer(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*numerator, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*lhs, types)
                && is_static_width_term(*rhs, types)
        }
        // This branch recognizes the width container only. Evaluating its child is a
        // separate query, so callers must not treat this result as a usable lane count.
        IndexExpr::Tuple(dims) => dims.len() == 1,
        IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } | IndexExpr::Unspecified => false,
    }
}

/// Reject runtime/inferred leaves inside arithmetic even though a bare inference hole is
/// allowed by the outer shape predicate. Unknown parameter values remain admissible here.
fn is_static_width_term(index_id: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*numerator, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*lhs, types)
                && is_static_width_term(*rhs, types)
        }
        IndexExpr::Tuple(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}
