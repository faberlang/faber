use crate::shaped_compare::*;
use std::cell::Cell;
use std::cmp::Ordering;

#[test]
fn shaped_compare_carrier_maps_order_and_broadcast_side() {
    let ty = ShapedCompareType {
        family: ShapedFamily::Matrix,
        element: crate::TypeId(7),
        shape: crate::IndexId(9),
    };
    for op in [
        ShapedCompareOp::Below,
        ShapedCompareOp::BelowEq,
        ShapedCompareOp::Above,
        ShapedCompareOp::AboveEq,
    ] {
        for (operands, expected) in [
            (
                ShapedCompareOperands::Shapes { left: 1, right: 2 },
                ShapedCompareOperands::Shapes {
                    left: "1".to_owned(),
                    right: "2".to_owned(),
                },
            ),
            (
                ShapedCompareOperands::ShapeScalar { left: 1, right: 2 },
                ShapedCompareOperands::ShapeScalar {
                    left: "1".to_owned(),
                    right: "2".to_owned(),
                },
            ),
            (
                ShapedCompareOperands::ScalarShape { left: 1, right: 2 },
                ShapedCompareOperands::ScalarShape {
                    left: "1".to_owned(),
                    right: "2".to_owned(),
                },
            ),
        ] {
            let mut visited = Vec::new();
            let mapped = ShapedCompare { op, ty, operands }.map_operands(|n| {
                visited.push(n);
                n.to_string()
            });
            assert_eq!(visited, [1, 2]);
            assert_eq!(
                mapped,
                ShapedCompare {
                    op,
                    ty,
                    operands: expected
                }
            );
        }
    }
}

#[test]
fn shaped_compare_carrier_fallible_mapping_preserves_order_and_errors() {
    let ty = ShapedCompareType {
        family: ShapedFamily::Vector,
        element: crate::TypeId(7),
        shape: crate::IndexId(9),
    };
    for operands in [
        ShapedCompareOperands::Shapes { left: 1, right: 2 },
        ShapedCompareOperands::ShapeScalar { left: 1, right: 2 },
        ShapedCompareOperands::ScalarShape { left: 1, right: 2 },
    ] {
        let comparison = ShapedCompare {
            op: ShapedCompareOp::AboveEq,
            ty,
            operands,
        };
        let mut seen = Vec::new();
        let mapped = comparison.try_map_operands(|n| {
            seen.push(n);
            Ok::<_, ()>(n + 10)
        });
        assert_eq!(seen, [1, 2]);
        assert_eq!(mapped, Ok(comparison.map_operands(|n| n + 10)));
        for failing in [1, 2] {
            let mut seen = Vec::new();
            let result = comparison.try_map_operands(|n| {
                seen.push(n);
                if n == failing { Err(n) } else { Ok(n) }
            });
            assert_eq!(result, Err(failing));
            assert_eq!(seen, if failing == 1 { vec![1] } else { vec![1, 2] });
        }
    }
}

fn vector<'a, T>(values: &'a [T], shape: &'a [usize]) -> ShapedOperand<'a, T> {
    ShapedOperand::Shaped {
        family: ShapedFamily::Vector,
        shape,
        values,
    }
}

#[test]
fn shaped_compare_predicates_broadcast_nan_and_empty() {
    let a = [1.0, 2.0];
    let b = [2.0, 3.0];
    let shape = [2];
    for (op, expected) in [
        (ShapedCompareOp::Below, true),
        (ShapedCompareOp::BelowEq, true),
        (ShapedCompareOp::Above, false),
        (ShapedCompareOp::AboveEq, false),
    ] {
        assert_eq!(
            shaped_compare_all(op, vector(&a, &shape), vector(&b, &shape)),
            Ok(expected)
        );
        assert_eq!(
            shaped_compare_all(op, vector(&b, &shape), vector(&a, &shape)),
            Ok(!expected)
        );
        assert_eq!(
            shaped_compare_all(op, vector(&a, &shape), vector(&a, &shape)),
            Ok(matches!(
                op,
                ShapedCompareOp::BelowEq | ShapedCompareOp::AboveEq
            ))
        );
        let nan = [f64::NAN];
        assert_eq!(
            shaped_compare_all(op, vector(&nan, &[1]), ShapedOperand::Scalar(&1.0)),
            Ok(false)
        );
        assert_eq!(
            shaped_compare_all(op, ShapedOperand::Scalar(&1.0), vector(&nan, &[1])),
            Ok(false)
        );
        assert_eq!(
            shaped_compare_all(op, vector::<f64>(&[], &[0]), ShapedOperand::Scalar(&1.0)),
            Ok(true)
        );
        assert_eq!(
            shaped_compare_all(op, ShapedOperand::Scalar(&1.0), vector::<f64>(&[], &[0])),
            Ok(true)
        );
    }
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            ShapedOperand::Scalar(&0.0),
            vector(&a, &shape)
        ),
        Ok(true)
    );
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Above,
            vector(&a, &shape),
            ShapedOperand::Scalar(&0.0)
        ),
        Ok(true)
    );
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            vector(&a, &shape),
            vector(&[2.0, 2.0], &shape)
        ),
        Ok(false)
    );
}

#[test]
fn shaped_compare_rejects_invalid_operands_before_comparing() {
    let a = [1, 2];
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            ShapedOperand::Scalar(&1),
            ShapedOperand::Scalar(&2)
        ),
        Err(ShapedCompareError::ScalarPair)
    );
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            vector(&a, &[1]),
            ShapedOperand::Scalar(&0)
        ),
        Err(ShapedCompareError::InvalidShape)
    );
    let matrix = ShapedOperand::Shaped {
        family: ShapedFamily::Matrix,
        shape: &[1, 2],
        values: &a,
    };
    assert_eq!(
        shaped_compare_all(ShapedCompareOp::Below, vector(&a, &[2]), matrix),
        Err(ShapedCompareError::ShapeMismatch)
    );
    let tensor_a = ShapedOperand::Shaped {
        family: ShapedFamily::Tensor,
        shape: &[2, 1],
        values: &a,
    };
    let tensor_b = ShapedOperand::Shaped {
        family: ShapedFamily::Tensor,
        shape: &[1, 2],
        values: &a,
    };
    assert_eq!(
        shaped_compare_all(ShapedCompareOp::Below, tensor_a, tensor_b),
        Err(ShapedCompareError::ShapeMismatch)
    );
    let matrix_bad = ShapedOperand::Shaped {
        family: ShapedFamily::Matrix,
        shape: &[2],
        values: &a,
    };
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            matrix_bad,
            ShapedOperand::Scalar(&0)
        ),
        Err(ShapedCompareError::InvalidShape)
    );
    let empty = ShapedOperand::Shaped {
        family: ShapedFamily::Tensor,
        shape: &[usize::MAX, 2, 0],
        values: &[] as &[i32],
    };
    assert_eq!(
        shaped_compare_all(ShapedCompareOp::Below, empty, ShapedOperand::Scalar(&0)),
        Ok(true)
    );
    let overflow = ShapedOperand::Shaped {
        family: ShapedFamily::Tensor,
        shape: &[usize::MAX, 2],
        values: &[] as &[i32],
    };
    assert_eq!(
        shaped_compare_all(ShapedCompareOp::Below, overflow, ShapedOperand::Scalar(&0)),
        Err(ShapedCompareError::InvalidShape)
    );
}

#[test]
fn shaped_compare_short_circuits() {
    #[derive(Debug)]
    struct Counted<'a>(i32, &'a Cell<usize>);
    impl PartialEq for Counted<'_> {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
    impl PartialOrd for Counted<'_> {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            self.1.set(self.1.get() + 1);
            self.0.partial_cmp(&other.0)
        }
    }
    let count = Cell::new(0);
    let values = [Counted(2, &count), Counted(0, &count)];
    let scalar = Counted(1, &count);
    assert_eq!(
        shaped_compare_all(
            ShapedCompareOp::Below,
            vector(&values, &[2]),
            ShapedOperand::Scalar(&scalar)
        ),
        Ok(false)
    );
    assert_eq!(count.get(), 1);
}
