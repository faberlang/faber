//! Evidence-only shape comparison for tensor lockstep heads.
//!
//! `lockstep.rs` supplies checked tensor shape handles and their source spans in
//! source order. Terms must be acyclic and belong to the checker's index arena.
//! Canonicalization follows existing substitutions and may intern folded terms;
//! it never equates holes, broadcasts axes, or records runtime obligations in
//! the shape side table. Equal element counts are not equal shapes.
//!
//! Pairwise comparison returns a reason; `check_tensor_shapes` appends one type
//! diagnostic at each later source whose shape cannot be proved equal to the
//! first. Failure does not roll back canonicalization or stop later comparisons.
//! No HIR is rewritten and no I/O occurs. Success is only shape evidence; the
//! caller also requires storage independence before admitting a tensor carrier,
//! and executable lowering remains a separate obligation.

use super::{IndexExpr, IndexId, SemanticErrorKind, TypeChecker};
use radix_lexer::Span;

/// Diagnostic issue for both known shape contradictions and insufficient evidence.
const ISSUE_TENSOR_SHAPE_UNPROVEN: &str = "itera_lockstep_tensor_shape_unproven";

/// Why equal rank and per-axis extents could not be proved.
///
/// Unknown cases are refusals to infer equality, not proof of inequality. The
/// comparison reports the first failure in rank-then-axis order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShapeFailure {
    /// At least one whole-shape term is an unsolved hole or omitted-shape sentinel.
    UnknownRank,
    /// Both ranks are known and their axis counts differ.
    RankMismatch,
    /// An axis is invalid, unresolved, or lacks matching symbolic evidence.
    UnknownExtent,
    /// Corresponding concrete literal extents differ after canonicalization.
    ExtentMismatch,
}

impl ShapeFailure {
    /// Stable diagnostic argument separating lack of proof from a known mismatch.
    pub(super) fn reason(self) -> &'static str {
        match self {
            Self::UnknownRank => "unproven_rank",
            Self::RankMismatch => "rank_mismatch",
            Self::UnknownExtent => "unproven_extent",
            Self::ExtentMismatch => "extent_mismatch",
        }
    }
}

/// Compare every tensor source with the first, diagnosing at the later source.
///
/// Inputs follow `prove_equal_shapes`'s arena and acyclicity requirements. Empty
/// and singleton slices do nothing, including no independent validation of the
/// first shape. Each later failure appends a type-mismatch issue with a `reason`
/// argument; later comparisons still run. Non-tensor admission belongs to the
/// caller. Existing index substitutions may be compressed and terms allocated.
pub(super) fn check_tensor_shapes(checker: &mut TypeChecker<'_>, shapes: &[(IndexId, Span)]) {
    let Some((first, _)) = shapes.first() else {
        return;
    };
    for (shape, span) in shapes.iter().skip(1) {
        if let Err(failure) = prove_equal_shapes(checker, *first, *shape) {
            checker.error_issue_with_args(
                SemanticErrorKind::TypeMismatch,
                ISSUE_TENSOR_SHAPE_UNPROVEN,
                *span,
                &[("reason", failure.reason().to_owned())],
            );
        }
    }
}

/// Prove equality without manufacturing the evidence the loop requires.
///
/// Inputs must be valid acyclic terms in the checker's index arena. Scalar
/// shapes normalize to rank one, while an empty tuple remains rank zero.
/// Unspecified shapes and unsolved holes never prove equality, even to
/// themselves. Rigid parameters and runtime origins can witness equality only
/// by identity; independent runtime extents are not assumed equal. Arithmetic
/// is compared structurally after canonicalization, not by a general algebraic
/// solver. No new equalities or runtime shape obligations are imposed.
///
/// # Errors
/// Returns the first `ShapeFailure`: unknown rank, unequal known ranks, then an
/// invalid/unproven axis or unequal literal extents. Symbolic disagreement is
/// unproven rather than a known extent mismatch. Two rank-zero tuples succeed.
///
/// # Panics
/// Panics on invalid arena handles or an arena count that cannot fit `u32`
/// during canonicalization. Cyclic terms are not detected.
pub(super) fn prove_equal_shapes(
    checker: &mut TypeChecker<'_>,
    left: IndexId,
    right: IndexId,
) -> Result<(), ShapeFailure> {
    let left = checker.canonicalize_index(left);
    let right = checker.canonicalize_index(right);
    let left = axes(checker, left)?;
    let right = axes(checker, right)?;
    if left.len() != right.len() {
        return Err(ShapeFailure::RankMismatch);
    }
    for (left, right) in left.into_iter().zip(right) {
        // Structural equality alone accepts identical holes and invalid terms.
        // Require admissible extent evidence before taking that fast path.
        if !definite_extent(checker, left) || !definite_extent(checker, right) {
            return Err(ShapeFailure::UnknownExtent);
        }
        if !checker.types.index_equals(left, right) {
            return Err(
                match (
                    checker.types.get_index(left),
                    checker.types.get_index(right),
                ) {
                    (IndexExpr::Literal(_), IndexExpr::Literal(_)) => ShapeFailure::ExtentMismatch,
                    _ => ShapeFailure::UnknownExtent,
                },
            );
        }
    }
    Ok(())
}

/// Expose known-rank axes without inventing dimensions for a whole-shape hole.
///
/// Tuples retain order (including an empty rank-zero shape); other non-hole
/// root forms become one axis. Root holes and omitted shapes return unknown rank.
/// This does not validate individual axes; `definite_extent` owns that check.
fn axes(checker: &TypeChecker<'_>, shape: IndexId) -> Result<Vec<IndexId>, ShapeFailure> {
    match checker.types.get_index(shape) {
        IndexExpr::Tuple(dims) => Ok(dims.clone()),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => Err(ShapeFailure::UnknownRank),
        _ => Ok(vec![shape]),
    }
}

/// Whether an axis supplies concrete or rigid symbolic evidence for comparison.
///
/// Structural identity alone is insufficient: the same hole, unspecified
/// sentinel, or invalid arithmetic term must not become its own witness.
/// Evaluation rejects known arithmetic faults before the recursive leaf check;
/// symbolic affine/division terms are allowed when their base is definite.
/// This does not prove natural range or exact division for every future symbolic
/// instantiation, whose values are not available here.
fn definite_extent(checker: &TypeChecker<'_>, extent: IndexId) -> bool {
    if radix_types::evaluate_index_dimension(extent, checker.types).is_err() {
        return false;
    }
    match checker.types.get_index(extent) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Affine { base, .. } => definite_extent(checker, *base),
        IndexExpr::Divide { numerator, divisor } => {
            *divisor != 0 && definite_extent(checker, *numerator)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            definite_extent(checker, *lhs) && definite_extent(checker, *rhs)
        }
        IndexExpr::Tuple(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}
