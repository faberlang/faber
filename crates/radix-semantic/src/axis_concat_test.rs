//! Internal coverage for axis-concatenation validation and result-shape computation.
//!
//! Peers are constructed directly in a type table: the checker has no source spelling yet.

use radix_lexer::Symbol;
use radix_types::index_terms_linear_equal;

use crate::axis_concat::{AxisConcatError as Error, axis_concat_result_shape};
use crate::{
    AccessMarker, IndexExpr, IndexId, IndexVar, NumericWidth, Primitive, RuntimeExtentId, Type,
    TypeId, TypeTable,
};

/// HIR identity of the result carrier that runtime witnesses read.
const EXPRESSION: u32 = 7;

fn lit(types: &mut TypeTable, value: u64) -> IndexId {
    types.intern_index(IndexExpr::Literal(value))
}

fn param(types: &mut TypeTable, name: u32) -> IndexId {
    types.intern_index(IndexExpr::Param(Symbol(name)))
}

fn shape(types: &mut TypeTable, dims: &[IndexId]) -> IndexId {
    types.intern_index(IndexExpr::Tuple(dims.to_vec()))
}

fn float_tensor(types: &mut TypeTable, width: NumericWidth, shape: IndexId) -> TypeId {
    let elem = types.sized_numeric(Primitive::Float, width);
    types.tensor_with_shape(elem, shape)
}

/// A concrete shape tuple.
fn concrete(types: &mut TypeTable, dims: &[u64]) -> IndexId {
    let terms: Vec<_> = dims.iter().map(|&value| lit(types, value)).collect();
    shape(types, &terms)
}

/// An `f32` tensor with concrete extents.
fn tensor(types: &mut TypeTable, dims: &[u64]) -> TypeId {
    let dims = concrete(types, dims);
    float_tensor(types, NumericWidth::F32, dims)
}

/// Run the checker and return the result's axis terms.
fn check(types: &mut TypeTable, peers: &[TypeId], axis: usize) -> Result<Vec<IndexExpr>, Error> {
    let result = axis_concat_result_shape(peers, axis, EXPRESSION, types)?;
    match types.get_index(result) {
        IndexExpr::Tuple(dims) => Ok(dims
            .iter()
            .map(|&dim| types.get_index(dim).clone())
            .collect()),
        _ => panic!("concat result must be a shape tuple"),
    }
}

fn literal(value: u64) -> IndexExpr {
    IndexExpr::Literal(value)
}

/// The result-carrier witness the checker must produce for `axis`.
fn witness(axis: u32) -> IndexExpr {
    IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
        expression: EXPRESSION,
        axis,
    })
}

#[test]
fn axis_concat_rejects_invalid_arity() {
    let mut types = TypeTable::new();
    let peer = tensor(&mut types, &[2, 3]);
    assert_eq!(check(&mut types, &[], 1), Err(Error::TooFewPeers));
    assert_eq!(check(&mut types, &[peer], 1), Err(Error::TooFewPeers));
}

#[test]
fn axis_concat_rejects_non_dense_peer() {
    let mut types = TypeTable::new();
    let peer = tensor(&mut types, &[2, 3]);
    let scalar = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    assert_eq!(
        check(&mut types, &[scalar, peer], 1),
        Err(Error::NotDenseTensor { peer: 0 })
    );
    assert_eq!(
        check(&mut types, &[peer, scalar], 1),
        Err(Error::NotDenseTensor { peer: 1 })
    );
    // A matrix is a shaped family, not a dense tensor peer.
    let dims = concrete(&mut types, &[2, 3]);
    let elem = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let matrix = types.intern(Type::Matrix(elem, dims));
    assert_eq!(
        check(&mut types, &[peer, matrix], 1),
        Err(Error::NotDenseTensor { peer: 1 })
    );
}

#[test]
fn axis_concat_rejects_element_type_mismatch_without_coercion() {
    let mut types = TypeTable::new();
    let dims = concrete(&mut types, &[2, 3]);
    let peer = float_tensor(&mut types, NumericWidth::F32, dims);
    let wider = float_tensor(&mut types, NumericWidth::F64, dims);
    assert_eq!(
        check(&mut types, &[peer, wider], 1),
        Err(Error::ElementMismatch { peer: 1 })
    );
    let int_elem = types.primitive(Primitive::Int);
    let ints = types.tensor_with_shape(int_elem, dims);
    assert_eq!(
        check(&mut types, &[peer, peer, ints], 0),
        Err(Error::ElementMismatch { peer: 2 })
    );
}

#[test]
fn axis_concat_rejects_rank_mismatch_and_unavailable_rank() {
    let mut types = TypeTable::new();
    let matrix = tensor(&mut types, &[2, 3]);
    let vector = tensor(&mut types, &[2]);
    assert_eq!(
        check(&mut types, &[matrix, vector], 0),
        Err(Error::RankMismatch { peer: 1 })
    );
    assert_eq!(
        check(&mut types, &[vector, matrix, matrix], 0),
        Err(Error::RankMismatch { peer: 1 })
    );
    let omitted = types.intern_index(IndexExpr::Unspecified);
    let unspecified = float_tensor(&mut types, NumericWidth::F32, omitted);
    assert_eq!(
        check(&mut types, &[unspecified, matrix], 0),
        Err(Error::RankUnavailable { peer: 0 })
    );
    let empty = shape(&mut types, &[]);
    let empty = float_tensor(&mut types, NumericWidth::F32, empty);
    assert_eq!(
        check(&mut types, &[matrix, empty], 0),
        Err(Error::RankUnavailable { peer: 1 })
    );
    let hole = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let whole_hole = float_tensor(&mut types, NumericWidth::F32, hole);
    assert_eq!(
        check(&mut types, &[matrix, whole_hole], 0),
        Err(Error::RankUnavailable { peer: 1 })
    );
}

#[test]
fn axis_concat_rejects_axis_outside_common_rank() {
    let mut types = TypeTable::new();
    let peers = [tensor(&mut types, &[2, 3]), tensor(&mut types, &[2, 5])];
    assert_eq!(check(&mut types, &peers, 2), Err(Error::AxisOutOfRange));
    assert_eq!(
        check(&mut types, &peers, usize::MAX),
        Err(Error::AxisOutOfRange)
    );
}

#[test]
fn axis_concat_rejects_conflicting_known_extents_on_every_non_concat_axis() {
    let mut types = TypeTable::new();
    let peers = [
        tensor(&mut types, &[2, 3, 5]),
        tensor(&mut types, &[2, 4, 5]),
        tensor(&mut types, &[2, 6, 4]),
    ];
    assert_eq!(
        check(&mut types, &peers, 1),
        Err(Error::ExtentConflict {
            axis: 2,
            peer: 2,
            other: 0
        })
    );
    // The leading non-concat axis is compared even when a later one also conflicts.
    let peers = [
        tensor(&mut types, &[2, 3]),
        tensor(&mut types, &[2, 4]),
        tensor(&mut types, &[8, 4]),
    ];
    assert_eq!(
        check(&mut types, &peers, 1),
        Err(Error::ExtentConflict {
            axis: 0,
            peer: 2,
            other: 0
        })
    );
}

#[test]
fn axis_concat_rejects_static_conflict_behind_a_dynamic_peer() {
    let mut types = TypeTable::new();
    let runtime = types.intern_index(witness(0));
    let three = lit(&mut types, 3);
    let rows = shape(&mut types, &[runtime, three]);
    let dynamic = float_tensor(&mut types, NumericWidth::F32, rows);
    let two = tensor(&mut types, &[2, 3]);
    let four = tensor(&mut types, &[4, 3]);
    // A dynamic first peer must not hide the conflict between two later static peers.
    assert_eq!(
        check(&mut types, &[dynamic, two, four], 1),
        Err(Error::ExtentConflict {
            axis: 0,
            peer: 2,
            other: 1
        })
    );
    assert_eq!(
        check(&mut types, &[dynamic, four, two], 1),
        Err(Error::ExtentConflict {
            axis: 0,
            peer: 2,
            other: 1
        })
    );
    // A dynamic extent that a static peer pins is a runtime obligation, not an error:
    // the result keeps the static extent and the concat axis is the checked sum.
    assert_eq!(
        check(&mut types, &[dynamic, two], 1),
        Ok(vec![literal(2), literal(6)])
    );
    assert_eq!(
        check(&mut types, &[two, dynamic, two], 1),
        Ok(vec![literal(2), literal(9)])
    );
}

#[test]
fn axis_concat_rejects_checked_sum_overflow() {
    let mut types = TypeTable::new();
    let peers = [
        tensor(&mut types, &[2, u64::MAX]),
        tensor(&mut types, &[2, 1]),
    ];
    assert_eq!(
        check(&mut types, &peers, 1),
        Err(Error::ExtentOverflow { axis: 1 })
    );
    // An authored non-representable extent on a non-concat axis is refused too.
    let max = lit(&mut types, u64::MAX);
    let over = types.intern_index(IndexExpr::Affine {
        base: max,
        offset: 1,
    });
    let three = lit(&mut types, 3);
    let dims = shape(&mut types, &[over, three]);
    let broken = float_tensor(&mut types, NumericWidth::F32, dims);
    assert_eq!(
        check(&mut types, &[broken, peers[1]], 1),
        Err(Error::ExtentOverflow { axis: 0 })
    );
}

#[test]
fn axis_concat_sums_concrete_axis_and_preserves_known_extents() {
    let mut types = TypeTable::new();
    let peers = [
        tensor(&mut types, &[2, 3, 5]),
        tensor(&mut types, &[2, 4, 5]),
        tensor(&mut types, &[2, 0, 5]),
    ];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![literal(2), literal(7), literal(5)])
    );
    let leading = [
        tensor(&mut types, &[2, 3]),
        tensor(&mut types, &[4, 3]),
        tensor(&mut types, &[1, 3]),
    ];
    assert_eq!(
        check(&mut types, &leading, 0),
        Ok(vec![literal(7), literal(3)])
    );
    let inner = [
        tensor(&mut types, &[2, 3]),
        tensor(&mut types, &[2, 0]),
        tensor(&mut types, &[2, 6]),
    ];
    assert_eq!(
        check(&mut types, &inner, 1),
        Ok(vec![literal(2), literal(9)])
    );
}

#[test]
fn axis_concat_keeps_representable_symbolic_axis_sum() {
    let mut types = TypeTable::new();
    let size_m = param(&mut types, 1);
    let n = param(&mut types, 2);
    let k = param(&mut types, 3);
    let with_cols = |types: &mut TypeTable, cols: IndexId| {
        let dims = shape(types, &[size_m, cols]);
        float_tensor(types, NumericWidth::F32, dims)
    };

    // Concrete widths fold onto a symbolic peer shape.
    let three = lit(&mut types, 3);
    let four = lit(&mut types, 4);
    let peers = [with_cols(&mut types, three), with_cols(&mut types, four)];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![IndexExpr::Param(Symbol(1)), literal(7)])
    );

    // Distinct parameters keep an ordered symbolic sum.
    let peers = [with_cols(&mut types, n), with_cols(&mut types, k)];
    let expected = radix_types::add_index_terms(&mut types, n, k).unwrap();
    let Ok(dims) = check(&mut types, &peers, 1) else {
        panic!("symbolic sum must be representable");
    };
    assert_eq!(dims[0], IndexExpr::Param(Symbol(1)));
    assert_eq!(dims[1], types.get_index(expected).clone());

    // A zero-width peer contributes nothing.
    let zero = lit(&mut types, 0);
    let peers = [with_cols(&mut types, zero), with_cols(&mut types, n)];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![
            IndexExpr::Param(Symbol(1)),
            IndexExpr::Param(Symbol(2))
        ])
    );

    // Symbolic affine widths fold additively: 2*M followed by 3*M is 5*M.
    let twice = types.intern_index(IndexExpr::Scale {
        base: size_m,
        factor: 2,
    });
    let thrice = types.intern_index(IndexExpr::Scale {
        base: size_m,
        factor: 3,
    });
    let peers = [with_cols(&mut types, twice), with_cols(&mut types, thrice)];
    let Ok(dims) = check(&mut types, &peers, 1) else {
        panic!("affine symbolic sum must be representable");
    };
    let summed = types.intern_index(dims[1].clone());
    let five_m = types.intern_index(IndexExpr::Scale {
        base: size_m,
        factor: 5,
    });
    assert!(index_terms_linear_equal(summed, five_m, &types));
}

#[test]
fn axis_concat_preserves_common_symbolic_and_known_non_concat_extents() {
    let mut types = TypeTable::new();
    let size_m = param(&mut types, 1);
    let n = param(&mut types, 2);
    let three = lit(&mut types, 3);
    let with_rows = |types: &mut TypeTable, rows: IndexId| {
        let dims = shape(types, &[rows, three]);
        float_tensor(types, NumericWidth::F32, dims)
    };

    // Every peer states the same symbolic extent: the result keeps it.
    let peers = [with_rows(&mut types, size_m), with_rows(&mut types, size_m)];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![IndexExpr::Param(Symbol(1)), literal(6)])
    );

    // A known extent that no other known extent contradicts is preserved.
    let peers = [with_rows(&mut types, size_m), tensor(&mut types, &[4, 3])];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![literal(4), literal(6)])
    );

    // Distinct symbolic extents are not proven equal: the result axis is witnessed.
    let peers = [with_rows(&mut types, size_m), with_rows(&mut types, n)];
    assert_eq!(
        check(&mut types, &peers, 1),
        Ok(vec![witness(0), literal(6)])
    );
}

#[test]
fn axis_concat_witnesses_unresolved_dynamic_extents() {
    let mut types = TypeTable::new();
    let runtime = types.intern_index(witness(0));
    let three = lit(&mut types, 3);
    let two = lit(&mut types, 2);

    // Non-concat axis: the static peer's extent pins the result; the dynamic peer's
    // agreement is a runtime obligation.
    let rows = shape(&mut types, &[runtime, three]);
    let dynamic_rows = float_tensor(&mut types, NumericWidth::F32, rows);
    let static_rows = tensor(&mut types, &[2, 4]);
    assert_eq!(
        check(&mut types, &[dynamic_rows, static_rows], 1),
        Ok(vec![literal(2), literal(7)])
    );
    // With no static peer, the same axis is read from the result carrier.
    let other_rows = tensor(&mut types, &[2, 6]);
    assert_eq!(
        check(&mut types, &[dynamic_rows, dynamic_rows, other_rows], 1),
        Ok(vec![literal(2), literal(12)])
    );

    // Concat axis: a runtime peer width makes the sum a result-carrier witness.
    let cols = shape(&mut types, &[two, runtime]);
    let dynamic_cols = float_tensor(&mut types, NumericWidth::F32, cols);
    assert_eq!(
        check(&mut types, &[static_rows, dynamic_cols], 1),
        Ok(vec![literal(2), witness(1)])
    );

    // When no peer states a static extent on either axis, only witnesses name the result.
    let both = shape(&mut types, &[runtime, runtime]);
    let dynamic_both = float_tensor(&mut types, NumericWidth::F32, both);
    assert_eq!(
        check(&mut types, &[dynamic_rows, dynamic_both], 1),
        Ok(vec![witness(0), witness(1)])
    );

    // An inference hole inside a tuple is unresolved, not a symbolic parameter.
    let hole = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let holed_dims = shape(&mut types, &[two, hole]);
    let holed = float_tensor(&mut types, NumericWidth::F32, holed_dims);
    assert_eq!(
        check(&mut types, &[holed, static_rows], 1),
        Ok(vec![literal(2), witness(1)])
    );
}

#[test]
fn axis_concat_accepts_rank_one_scalar_shape_and_access_markers() {
    let mut types = TypeTable::new();
    // `tensor<f32, 3>` and `tensor<f32, [3]>` carry the same rank; the result is a tuple.
    let three = lit(&mut types, 3);
    let scalar_form = float_tensor(&mut types, NumericWidth::F32, three);
    let tuple_form = tensor(&mut types, &[4]);
    assert_eq!(
        check(&mut types, &[scalar_form, tuple_form], 0),
        Ok(vec![literal(7)])
    );

    let first = tensor(&mut types, &[2, 3]);
    let marked = types.access_marker(AccessMarker::Ref, first);
    let peer = tensor(&mut types, &[2, 5]);
    assert_eq!(
        check(&mut types, &[marked, peer], 1),
        Ok(vec![literal(2), literal(8)])
    );
}
