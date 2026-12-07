//! Shape evidence tests deliberately construct HIR/index terms, independently
//! of the reader's loop-head representation. No shape proof admits storage.

use super::lockstep_shape::{ShapeFailure, check_tensor_shapes, prove_equal_shapes};
use super::*;
use crate::index::RuntimeExtentId;
use radix_lexer::Span;

fn with_checker(test: impl FnOnce(&mut TypeChecker<'_>)) {
    let resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
    test(&mut checker);
}

fn shape(checker: &mut TypeChecker<'_>, dims: &[u64]) -> IndexId {
    let dims = dims
        .iter()
        .map(|dim| checker.types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    checker.types.intern_index(IndexExpr::Tuple(dims))
}

#[test]
fn equal_shapes_do_not_require_shared_arena_handles() {
    with_checker(|checker| {
        for dims in [&[][..], &[0][..], &[4][..], &[2, 3, 4][..]] {
            let left = shape(checker, dims);
            let right = shape(checker, dims);
            assert_ne!(left, right);
            assert_eq!(prove_equal_shapes(checker, left, right), Ok(()));
        }
    });
}

#[test]
fn equal_element_counts_do_not_prove_rank_or_axis_equality() {
    with_checker(|checker| {
        let flat = shape(checker, &[6]);
        let matrix = shape(checker, &[2, 3]);
        let transposed = shape(checker, &[3, 2]);
        assert_eq!(
            prove_equal_shapes(checker, flat, matrix),
            Err(ShapeFailure::RankMismatch)
        );
        assert_eq!(
            prove_equal_shapes(checker, matrix, transposed),
            Err(ShapeFailure::ExtentMismatch)
        );
        let empty_left = shape(checker, &[0, 2]);
        let empty_right = shape(checker, &[0, 3]);
        assert_eq!(
            prove_equal_shapes(checker, empty_left, empty_right),
            Err(ShapeFailure::ExtentMismatch)
        );
    });
}

#[test]
fn scalar_shape_normalizes_to_one_axis_not_rank_zero() {
    with_checker(|checker| {
        let scalar = checker.types.intern_index(IndexExpr::Literal(4));
        let tuple = shape(checker, &[4]);
        let rank_zero = shape(checker, &[]);
        assert_eq!(prove_equal_shapes(checker, scalar, tuple), Ok(()));
        assert_eq!(
            prove_equal_shapes(checker, scalar, rank_zero),
            Err(ShapeFailure::RankMismatch)
        );
    });
}

#[test]
fn unknown_rank_is_not_its_own_witness() {
    with_checker(|checker| {
        let hole = checker.fresh_index_hole();
        let unspecified = checker.types.unspecified_shape();
        for unknown in [hole, unspecified] {
            assert_eq!(
                prove_equal_shapes(checker, unknown, unknown),
                Err(ShapeFailure::UnknownRank)
            );
        }
        assert!(checker.is_unresolved_index_hole(hole));
    });
}

#[test]
fn nested_holes_cannot_be_solved_by_the_walk() {
    with_checker(|checker| {
        let hole = checker.fresh_index_hole();
        let unknown = checker.types.intern_index(IndexExpr::Tuple(vec![hole]));
        let known = shape(checker, &[4]);
        assert_eq!(
            prove_equal_shapes(checker, unknown, unknown),
            Err(ShapeFailure::UnknownExtent)
        );
        assert_eq!(
            prove_equal_shapes(checker, unknown, known),
            Err(ShapeFailure::UnknownExtent)
        );
        assert!(checker.is_unresolved_index_hole(hole));
        let axis = known_axis(checker, known);
        checker.constrain_index_equal(hole, axis, Span::default());
        assert_eq!(prove_equal_shapes(checker, unknown, known), Ok(()));
    });
}

fn known_axis(checker: &TypeChecker<'_>, shape: IndexId) -> IndexId {
    let IndexExpr::Tuple(dims) = checker.types.get_index(shape) else {
        panic!("test shape must be a tuple");
    };
    dims[0]
}

#[test]
fn rigid_parameters_and_runtime_origins_need_identity() {
    with_checker(|checker| {
        let parameter = checker.types.intern_index(IndexExpr::Param(Symbol(0)));
        let same_parameter = checker.types.intern_index(IndexExpr::Param(Symbol(0)));
        let other_parameter = checker.types.intern_index(IndexExpr::Param(Symbol(1)));
        let runtime = checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(1))));
        let same_runtime = checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(1))));
        let other_runtime = checker
            .types
            .intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(2))));
        assert_eq!(
            prove_equal_shapes(checker, parameter, same_parameter),
            Ok(())
        );
        assert_eq!(prove_equal_shapes(checker, runtime, same_runtime), Ok(()));
        for (left, right) in [(parameter, other_parameter), (runtime, other_runtime)] {
            assert_eq!(
                prove_equal_shapes(checker, left, right),
                Err(ShapeFailure::UnknownExtent)
            );
        }
        assert!(checker.shape_obligations.calls.is_empty());
        assert!(checker.shape_obligations.functions.is_empty());
    });
}

#[test]
fn arithmetic_is_resolved_but_invalid_terms_are_not_evidence() {
    with_checker(|checker| {
        let four = checker.types.intern_index(IndexExpr::Literal(4));
        let six = checker.types.intern_index(IndexExpr::Affine {
            base: four,
            offset: 2,
        });
        let three = checker.types.intern_index(IndexExpr::Divide {
            numerator: six,
            divisor: 2,
        });
        let literal_three = checker.types.intern_index(IndexExpr::Literal(3));
        assert_eq!(prove_equal_shapes(checker, three, literal_three), Ok(()));
        for invalid in [
            IndexExpr::Divide {
                numerator: four,
                divisor: 0,
            },
            IndexExpr::Divide {
                numerator: four,
                divisor: 3,
            },
            IndexExpr::Affine {
                base: four,
                offset: -5,
            },
        ] {
            let invalid = checker.types.intern_index(invalid);
            assert_eq!(
                prove_equal_shapes(checker, invalid, invalid),
                Err(ShapeFailure::UnknownExtent)
            );
        }
    });
}

#[test]
fn every_later_tensor_is_checked_at_its_source_span() {
    with_checker(|checker| {
        let first = shape(checker, &[2, 3]);
        let equal = shape(checker, &[2, 3]);
        let wrong_rank = shape(checker, &[6]);
        let wrong_extent = shape(checker, &[2, 4]);
        let rank_span = Span::new(20, 25);
        let extent_span = Span::new(30, 35);
        check_tensor_shapes(
            checker,
            &[
                (first, Span::new(0, 5)),
                (equal, Span::new(10, 15)),
                (wrong_rank, rank_span),
                (wrong_extent, extent_span),
            ],
        );
        assert_eq!(checker.errors.len(), 2);
        for (error, span, reason) in [
            (&checker.errors[0], rank_span, "rank_mismatch"),
            (&checker.errors[1], extent_span, "extent_mismatch"),
        ] {
            assert_eq!(error.kind, SemanticErrorKind::TypeMismatch);
            assert_eq!(
                error.diagnostic_id,
                Some(radix_diagnostics::DiagnosticId::ForLoopLockstepTensorShapeUnproven)
            );
            assert_eq!(error.span, span);
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "reason" && arg.value == reason)
            );
        }
    });
}

#[test]
fn tensor_shape_preflight_admits_extent_four_but_rejects_five() {
    for extent in [4, 5] {
        with_checker(|checker| {
            let first = shape(checker, &[4]);
            let second = shape(checker, &[extent]);
            let element = checker.number_type();
            let first = checker.types.tensor_with_shape(element, first);
            let second = checker.types.tensor_with_shape(element, second);
            // `insert_binding` installs into the innermost scope and records
            // nothing without one, so the paths resolve to the error type and
            // never reach the tensor preflight under test.
            checker.push_scope();
            let mut sources = [first, second]
                .into_iter()
                .enumerate()
                .map(|(index, ty)| {
                    let index = u32::try_from(index).expect("two test sources");
                    let def = DefId(index);
                    checker.insert_binding(def, ty);
                    HirExpression {
                        id: HirId(index),
                        kind: HirExpressionKind::Path(def),
                        ty: None,
                        span: Span::new(index * 10, index * 10 + 5),
                    }
                })
                .collect::<Vec<_>>();
            let mut body = HirBlock::simple(Vec::new(), None, Span::default());
            super::lockstep::check_lockstep_expr(
                checker,
                &mut sources,
                &[],
                &[(DefId(2), Symbol(0)), (DefId(3), Symbol(1))],
                false,
                0,
                false,
                false,
                None,
                None,
                &mut body,
                Span::default(),
            );
            assert_eq!(
                checker
                    .errors
                    .iter()
                    .filter(|error| error.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepSourceRequiresList))
                    .count(),
                if extent == 4 { 0 } else { 2 }
            );
            assert_eq!(
                checker.errors.iter().any(|error| error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ForLoopLockstepTensorShapeUnproven)),
                extent != 4,
            );
        });
    }
}
