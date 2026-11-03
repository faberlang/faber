//! Evidence-only shape comparison for tensor lockstep heads.
//!
//! This gate consumes already-checked tensor shape terms. It resolves existing
//! substitutions but never equates holes, broadcasts axes, or installs runtime
//! equality obligations. Equal element counts are not equal shapes. Success is
//! only shape evidence, not admission: storage independence and executable
//! tensor lockstep lowering remain separate obligations.

use super::{IndexExpr, IndexId, SemanticErrorKind, TypeChecker};
use radix_lexer::Span;

const ISSUE_TENSOR_SHAPE_UNPROVEN: &str = "itera_lockstep_tensor_shape_unproven";

/// Why equal rank and per-axis extents could not be proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ShapeFailure {
    UnknownRank,
    RankMismatch,
    UnknownExtent,
    ExtentMismatch,
}

impl ShapeFailure {
    fn reason(self) -> &'static str {
        match self {
            Self::UnknownRank => "unproven_rank",
            Self::RankMismatch => "rank_mismatch",
            Self::UnknownExtent => "unproven_extent",
            Self::ExtentMismatch => "extent_mismatch",
        }
    }
}

/// Compare every tensor source with the first, diagnosing at the later source.
/// Non-tensor source admission is the caller's responsibility.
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
/// by identity; independent runtime extents are not assumed equal.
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

fn axes(checker: &TypeChecker<'_>, shape: IndexId) -> Result<Vec<IndexId>, ShapeFailure> {
    match checker.types.get_index(shape) {
        IndexExpr::Tuple(dims) => Ok(dims.clone()),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => Err(ShapeFailure::UnknownRank),
        _ => Ok(vec![shape]),
    }
}

/// Structural identity alone is insufficient: the same hole, unspecified
/// sentinel, or invalid arithmetic term must not become its own witness.
fn definite_extent(checker: &TypeChecker<'_>, extent: IndexId) -> bool {
    if radix_types::evaluate_index_dimension(extent, checker.types).is_err() {
        return false;
    }
    match checker.types.get_index(extent) {
        IndexExpr::Literal(_) | IndexExpr::Param(_) | IndexExpr::Runtime(_) => true,
        IndexExpr::Affine { base, .. } => definite_extent(checker, *base),
        IndexExpr::Divide { numerator, divisor } => {
            *divisor != 0 && definite_extent(checker, *numerator)
        }
        IndexExpr::Tuple(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}
