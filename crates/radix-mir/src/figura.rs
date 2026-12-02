//! Read-only index-shape queries and diagnostic rendering within MIR.
//!
//! This MIR-local facade delegates concrete dimension evaluation to `radix_types`; it owns only
//! the inspection formatter, not index construction, inference, runtime extent checks, or layout.
//! Callers supply table-local [`IndexId`]s and, for rendering, the matching symbol interner. Every
//! visited node must belong to a valid acyclic graph. Queries return owned dimensions or display
//! text without changing arenas, emitting diagnostics, doing I/O, or launching processes. Invalid
//! arena handles can panic; unresolved or invalid concrete dimensions instead return `None`.
//!
//! `crate::list_tensor_conversion`, `crate::static_shape_fold`,
//! `crate::literal_indexed_access`, and `crate::cost_analysis` consume dimensions, applying
//! their own conversion, indexing, or count rules. The formatter has no callers in this crate and
//! is display-only, not a source serializer or an equality test for symbolic shapes.

use radix_lexer::Interner;
use radix_types::{IndexExpr, IndexId, TypeTable};

/// Resolve a scalar index or a flat tuple of indices into compile-time `i64` dimensions.
///
/// Delegates to [`radix_types::i64s_from_literal_index`], including evaluation of concrete affine
/// offsets and exact division, preserving tuple axis order. A scalar term yields one axis; an
/// empty tuple yields `Some(vec![])` (known rank zero), distinct from an unspecified shape.
/// Every returned extent lies in `0..=i64::MAX`. Zero dimensions are allowed; this does not prove
/// positive allocation extents, a representable element count, or any target's shape support.
///
/// Returns `None` for the entire shape if any axis is a parameter, runtime extent, inference hole,
/// unspecified term, nested tuple, outside `i64`, or has invalid concrete arithmetic (negative or
/// overflowing values, zero or non-exact division). No partial prefix of known axes is returned.
/// This collapses failure reasons and is not a diagnostic-producing shape validator; callers that
/// need arithmetic error details should use `radix_types::evaluate_index_dimension` per axis.
///
/// # Panics
///
/// Panics if `index_id` or a referenced child is out of range in `types`. The caller must supply
/// an acyclic index graph belonging to that table; indices from another arena are not portable.
pub fn i64s_from_literal_index(index_id: IndexId, types: &TypeTable) -> Option<Vec<i64>> {
    radix_types::i64s_from_literal_index(index_id, types)
}

/// Render an index expression for inspection without resolving symbolic dimensions.
///
/// `types` must own the complete acyclic graph rooted at `index_id`, and `interner` must own every
/// parameter symbol in it. Literals are decimal, tuples use brackets (`[]` for rank zero), and
/// affine/divide terms use precedence-aware parentheses; zero affine offsets are omitted. Runtime
/// extents use `<runtime:...>` with their debug identity; inference holes and unspecified shapes
/// both display as `_`, so this text is neither an identity key nor a source round-trip format.
///
/// Arithmetic validity is not checked: for example, a zero divisor is displayed, not evaluated.
/// Nested tuples are rendered recursively even though the concrete-dimension query refuses them
/// as axes. Symbols retain their interned text without source escaping; arithmetic is not evaluated
/// and terms are not normalized beyond omitting zero offsets. The returned string is owned; both
/// arenas are only read.
///
/// Illustrative display forms, not a parseable source or MIR wire grammar:
///
/// ```text
/// [4, N + 2, (N + 2) / 2]
/// <runtime:ScalarParameter { parameter: 0 }>
/// ```
///
/// # Panics
///
/// Panics on out-of-range index IDs or parameter symbols. Validity and acyclicity are caller
/// obligations; there is no error channel or cycle guard in the recursive renderer.
#[allow(dead_code)]
pub fn format_figura(index_id: IndexId, types: &TypeTable, interner: &Interner) -> String {
    format_figura_at_precedence(index_id, types, interner, 0).0
}

/// Render one node in its enclosing arithmetic context and return its intrinsic precedence.
/// Atoms/tuples have precedence 3, division 2, affine offsets 1; the root/tuple elements use 0.
/// The returned precedence remains the node's own even when parentheses were added around it.
/// Keeping the context structural avoids guessing grouping from already-rendered strings. A
/// zero-offset affine node still reports precedence 1, so redundant parentheses can remain around
/// its base in a division; the formatter preserves a readable view, not a normalized term.
fn format_figura_at_precedence(
    index_id: IndexId,
    types: &TypeTable,
    interner: &Interner,
    parent_precedence: u8,
) -> (String, u8) {
    match types.get_index(index_id) {
        IndexExpr::Literal(value) => (value.to_string(), 3),
        IndexExpr::Param(symbol) => (interner.resolve(*symbol).to_owned(), 3),
        IndexExpr::Runtime(source) => (format!("<runtime:{source:?}>"), 3),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => {
            let glyph = if *inclusive { "…" } else { "‥" };
            let high = max.map_or_else(
                || "∞".to_owned(),
                |value| (if *inclusive { value } else { value + 1 }).to_string(),
            );
            (format!("{min} {glyph} {high}"), 3)
        }
        IndexExpr::Affine { base, offset } => {
            let (base, _) = format_figura_at_precedence(*base, types, interner, 1);
            let text = match (*offset).cmp(&0) {
                // `unsigned_abs` also handles the minimum signed offset without negation overflow.
                std::cmp::Ordering::Less => format!("{base} - {}", offset.unsigned_abs()),
                std::cmp::Ordering::Greater => format!("{base} + {offset}"),
                std::cmp::Ordering::Equal => base,
            };
            parenthesize_figura(text, 1, parent_precedence)
        }
        IndexExpr::Scale { base, factor } => {
            let (base, _) = format_figura_at_precedence(*base, types, interner, 2);
            parenthesize_figura(format!("{base} * {factor}"), 2, parent_precedence)
        }
        IndexExpr::Divide { numerator, divisor } => {
            let (numerator, _) = format_figura_at_precedence(*numerator, types, interner, 2);
            parenthesize_figura(format!("{numerator} / {divisor}"), 2, parent_precedence)
        }
        IndexExpr::Add { lhs, rhs } => {
            let (lhs, _) = format_figura_at_precedence(*lhs, types, interner, 1);
            let (rhs, _) = format_figura_at_precedence(*rhs, types, interner, 1);
            parenthesize_figura(format!("{lhs} + {rhs}"), 1, parent_precedence)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let (lhs, _) = format_figura_at_precedence(*lhs, types, interner, 1);
            let (rhs, _) = format_figura_at_precedence(*rhs, types, interner, 2);
            parenthesize_figura(format!("{lhs} - {rhs}"), 1, parent_precedence)
        }
        IndexExpr::Tuple(dims) if dims.is_empty() => ("[]".to_owned(), 3),
        IndexExpr::Tuple(dims) => {
            // Brackets and commas isolate tuple elements, so no enclosing arithmetic precedence
            // needs to propagate into them. This also permits display of non-scalar nested tuples.
            let parts = dims
                .iter()
                .map(|dim| format_figura_at_precedence(*dim, types, interner, 0).0)
                .collect::<Vec<_>>()
                .join(", ");
            (format!("[{parts}]"), 3)
        }
        // Both are unknown for display purposes, but their identities and solving roles differ.
        // Collapsing them here must not be used as structural equality or an inference result.
        IndexExpr::Infer(_) | IndexExpr::Unspecified => ("_".to_owned(), 3),
    }
}

/// Preserve grouping only when a child binds less tightly than its enclosing operator.
/// Equal precedence stays unparenthesized because the supported affine/divide chains are rendered
/// with their recursively nested base or numerator on the left, matching left-associative display.
fn parenthesize_figura(text: String, precedence: u8, parent_precedence: u8) -> (String, u8) {
    if precedence < parent_precedence {
        (format!("({text})"), precedence)
    } else {
        (text, precedence)
    }
}
