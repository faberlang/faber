//! Width-expression lowering and limited shape recognition for `vector<T, size N>`.
//!
//! Widths share the type table's index arena with tensor shapes but denote a single dimension.
//! Lowering accepts a scalar `FiguraExpr` or unwraps a one-element surface tuple, using the
//! caller's resolver and extending its type table. Errors carry an issue plus explanatory
//! message; this module does not emit diagnostics or roll back arena allocations on failure.
//!
//! Read-only queries require valid, acyclic index references from the supplied table and
//! separate shape recognition from concrete `u8` extraction. Neither establishes a positive
//! width or target-supported lane count. Type lowering/checking must enforce those additional
//! constraints. General shape arithmetic and name resolution live in `figura`/`radix-types`;
//! these helpers perform no file access, tool invocation, or runtime evaluation.

use super::index::{IndexExpr, IndexId};
use super::{Resolver, TypeTable};
use radix_syntax::FiguraExpr;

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
    /// Explanatory text from width validation or the delegated `Figura` lowerer.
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
        let issue = if crate::figura::figura_arithmetic_reason(message).is_some() {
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

/// Lower a surface scalar width into the index arena owned by `types`.
///
/// A one-element tuple is unwrapped once; the resulting expression is delegated to the
/// shared `Figura` lowerer with `resolver`. The returned ID belongs to `types`. This is not
/// a final lane-count check: zero and symbolic dimensions can lower successfully. Arena
/// allocations already made by delegated lowering remain on failure.
///
/// # Errors
/// Returns `VectorWidthError` for an outer tuple with other than one element, unresolved or
/// non-size names, type parameters used as sizes, unsupported lifted shape forms, or invalid
/// concrete shape arithmetic. Unmapped delegated messages use the fallback issue slug.
pub fn lower_vector_width_expr(
    width: &FiguraExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<IndexId, VectorWidthError> {
    match width {
        FiguraExpr::Tuple(dims) if dims.len() == 1 => {
            crate::lower_figura_expr(&dims[0], resolver, types)
                .map_err(VectorWidthError::from_message)
        }
        FiguraExpr::Tuple(_) => Err(VectorWidthError::new(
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
/// arithmetic, or values above 255. No inference substitution or target-width check is done.
///
/// # Panics
/// Panics on an out-of-range index ID; all traversed IDs must belong to `types` and be acyclic.
#[must_use]
pub fn literal_vector_width(index_id: IndexId, types: &TypeTable) -> Option<u8> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Affine { .. } | IndexExpr::Divide { .. } => {
            index_literal_u8(index_id, types)
        }
        IndexExpr::Tuple(dims) if dims.len() == 1 => index_literal_u8(dims[0], types),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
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
/// child; runtime and unspecified terms are otherwise refused. Thus `true` is not a proof
/// of a concrete, positive, or target-supported lane count.
///
/// # Panics
/// Panics on out-of-range traversed IDs; references must belong to `types` and be acyclic.
#[must_use]
pub fn is_vector_width_shape(index_id: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) | IndexExpr::Infer(_) => true,
        IndexExpr::Affine { base, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*numerator, types)
        }
        IndexExpr::Tuple(dims) => dims.len() == 1,
        IndexExpr::Runtime(_) | IndexExpr::Unspecified => false,
    }
}

/// Reject runtime/inferred leaves inside arithmetic even though a bare inference hole is
/// allowed by the outer shape predicate. Unknown parameter values remain admissible here.
fn is_static_width_term(index_id: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index_id) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) => true,
        IndexExpr::Affine { base, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(index_id, types).is_ok()
                && is_static_width_term(*numerator, types)
        }
        IndexExpr::Tuple(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}
