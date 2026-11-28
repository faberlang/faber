use crate::axis_correspondence::{
    Axis, AxisPermutation, AxisPermutationError as Error, resolve_axis_correspondence,
};
use radix_hir::DefId;

fn axis(size: Option<u32>, extent: Option<u64>) -> Axis {
    Axis {
        size: size.map(DefId),
        extent,
    }
}

#[test]
fn axis_correspondence_identity_and_static() {
    let source = [
        axis(Some(1), None),
        axis(Some(2), None),
        axis(None, Some(4)),
    ];
    let target = [source[1], source[0], source[2]];
    let map = resolve_axis_correspondence(&source, &target).unwrap();
    assert_eq!(map.as_slice(), &[1, 0, 2]);
    // Substitution can make both symbolic extents equal; the already resolved map stays put.
    let specialized = [axis(None, Some(3)), axis(None, Some(3)), source[2]];
    assert_eq!(
        resolve_axis_correspondence(&specialized, &specialized)
            .unwrap()
            .as_slice(),
        &[0, 1, 2]
    );
    assert_eq!(map.as_slice(), &[1, 0, 2]);
    let equal = [axis(Some(1), Some(3)), axis(Some(2), Some(3))];
    assert_eq!(
        resolve_axis_correspondence(&equal, &[equal[1], equal[0]])
            .unwrap()
            .as_slice(),
        &[1, 0]
    );
    let a = [axis(None, Some(2)), axis(None, Some(3))];
    assert_eq!(
        resolve_axis_correspondence(&a, &[a[1], a[0]])
            .unwrap()
            .as_slice(),
        &[1, 0]
    );
}

#[test]
fn axis_correspondence_rejects_invalid_and_ambiguous() {
    let a = [
        axis(None, Some(2)),
        axis(None, Some(2)),
        axis(None, Some(3)),
        axis(None, Some(3)),
    ];
    assert_eq!(
        resolve_axis_correspondence(&a, &[a[2], a[3], a[0], a[1]]),
        Err(Error::Ambiguous)
    );
    assert_eq!(
        resolve_axis_correspondence(&a, &a[..3]),
        Err(Error::InvalidPermutation)
    );
    assert_eq!(
        resolve_axis_correspondence(&[axis(None, None)], &[axis(None, None)]),
        Err(Error::Unmatched)
    );
    assert_eq!(
        AxisPermutation::new(vec![0, 0]),
        Err(Error::InvalidPermutation)
    );
    assert_eq!(
        AxisPermutation::new(vec![0, 2]),
        Err(Error::InvalidPermutation)
    );
    assert_eq!(AxisPermutation::transpose(2, 0, 2), Err(Error::InvalidAxis));
    assert_eq!(
        AxisPermutation::transpose(2, 0, 1).unwrap().as_slice(),
        &[1, 0]
    );
}

#[test]
fn axis_correspondence_tensor_types() {
    use super::axis_correspondence::resolve_tensor_axis_correspondence;
    use crate::{IndexExpr, Primitive, TypeTable};
    use radix_lexer::Symbol;

    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Numerus);
    let other = types.primitive(Primitive::Fractus);
    let n = types.intern_index(IndexExpr::Param(Symbol(1)));
    let m = types.intern_index(IndexExpr::Param(Symbol(2)));
    let source_shape = types.intern_index(IndexExpr::Tuple(vec![n, m]));
    let target_shape = types.intern_index(IndexExpr::Tuple(vec![m, n]));
    let source = types.tensor_with_shape(elem, source_shape);
    let target = types.tensor_with_shape(elem, target_shape);
    let wrong_element = types.tensor_with_shape(other, target_shape);
    let resolve = |id| {
        if id == n {
            Some(DefId(1))
        } else {
            Some(DefId(2))
        }
    };
    let map = resolve_tensor_axis_correspondence(source, target, &types, resolve, resolve).unwrap();
    assert_eq!(map.as_slice(), &[1, 0]);
    assert_eq!(
        resolve_tensor_axis_correspondence(source, elem, &types, resolve, resolve),
        Err(Error::InvalidType)
    );
    assert_eq!(
        resolve_tensor_axis_correspondence(source, wrong_element, &types, resolve, resolve),
        Err(Error::InvalidType)
    );
    assert_eq!(
        resolve_tensor_axis_correspondence(source, target, &types, resolve, |_| None),
        Err(Error::Unmatched)
    );
}

#[test]
fn axis_correspondence_tensor_static_and_invalid_shapes() {
    use super::axis_correspondence::resolve_tensor_axis_correspondence as resolve;
    use crate::{IndexExpr, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Numerus);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let s = types.intern_index(IndexExpr::Tuple(vec![two, two, three, three]));
    let t = types.intern_index(IndexExpr::Tuple(vec![three, three, two, two]));
    let src = types.tensor_with_shape(elem, s);
    let dst = types.tensor_with_shape(elem, t);
    let none = |_| None;
    assert_eq!(resolve(src, dst, &types, none, none), Err(Error::Ambiguous));
    assert_eq!(
        resolve(src, src, &types, none, none).unwrap().as_slice(),
        &[0, 1, 2, 3]
    );
    let nested = types.intern_index(IndexExpr::Tuple(vec![s]));
    let bad = types.tensor_with_shape(elem, nested);
    assert_eq!(
        resolve(src, bad, &types, none, none),
        Err(Error::InvalidType)
    );
    let invalid = types.intern_index(IndexExpr::Divide {
        numerator: two,
        divisor: 0,
    });
    let bad = types.tensor_with_shape(elem, invalid);
    assert_eq!(
        resolve(src, bad, &types, none, none),
        Err(Error::InvalidType)
    );
    let rank_one = types.tensor_with_shape(elem, two);
    assert_eq!(
        resolve(src, rank_one, &types, none, none),
        Err(Error::InvalidPermutation)
    );
}
