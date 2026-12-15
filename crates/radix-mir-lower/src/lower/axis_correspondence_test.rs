use super::*;
use radix_semantic::Primitive;

#[test]
fn axis_correspondence_scoped_sizes_and_preserved_axes() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let b = types.intern_index(IndexExpr::Param(Symbol(1)));
    let n = types.intern_index(IndexExpr::Param(Symbol(2)));
    let m = types.intern_index(IndexExpr::Param(Symbol(3)));
    let src_shape = types.intern_index(IndexExpr::Tuple(vec![b, n, m]));
    let dst_shape = types.intern_index(IndexExpr::Tuple(vec![b, m, n]));
    let source = types.tensor_with_shape(elem, src_shape);
    let target = types.tensor_with_shape(elem, dst_shape);
    let sizes = FxHashMap::from_iter([(DefId(1), Symbol(1)), (DefId(2), Symbol(2)), (DefId(3), Symbol(3))]);
    let map = resolve_scoped_tensor_axis_correspondence(source, target, &types, &sizes, &sizes).unwrap();
    assert_eq!(map.as_slice(), &[0, 2, 1]);
    let other_scope = FxHashMap::from_iter([(DefId(1), Symbol(1)), (DefId(4), Symbol(2)), (DefId(5), Symbol(3))]);
    assert_eq!(
        resolve_scoped_tensor_axis_correspondence(source, target, &types, &sizes, &other_scope),
        Err(AxisPermutationError::Unmatched)
    );
    let mut duplicate = sizes.clone();
    duplicate.insert(DefId(9), Symbol(2));
    assert_eq!(
        resolve_scoped_tensor_axis_correspondence(source, target, &types, &duplicate, &duplicate),
        Err(AxisPermutationError::Unmatched)
    );
}

#[test]
fn axis_correspondence_propagates_invalid_and_ambiguous() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let other = types.primitive(Primitive::Float);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let s = types.intern_index(IndexExpr::Tuple(vec![two, two, three, three]));
    let t = types.intern_index(IndexExpr::Tuple(vec![three, three, two, two]));
    let short = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let src = types.tensor_with_shape(elem, s);
    let dst = types.tensor_with_shape(elem, t);
    let wrong = types.tensor_with_shape(other, t);
    let rank = types.tensor_with_shape(elem, short);
    let sizes = FxHashMap::default();
    let resolve = |a, b| resolve_scoped_tensor_axis_correspondence(a, b, &types, &sizes, &sizes);
    assert_eq!(
        resolve(src, dst),
        Err(AxisPermutationError::Ambiguous { extent: Some("3".to_owned()) })
    );
    assert_eq!(resolve(src, wrong), Err(AxisPermutationError::InvalidType));
    assert_eq!(resolve(src, rank), Err(AxisPermutationError::InvalidPermutation));
    assert_eq!(resolve(src, elem), Err(AxisPermutationError::InvalidType));
}

#[test]
fn axis_correspondence_pre_substitution_swap_is_not_recomputed() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Int);
    let n = types.intern_index(IndexExpr::Param(Symbol(1)));
    let m = types.intern_index(IndexExpr::Param(Symbol(2)));
    let nm = types.intern_index(IndexExpr::Tuple(vec![n, m]));
    let mn = types.intern_index(IndexExpr::Tuple(vec![m, n]));
    let four = types.intern_index(IndexExpr::Literal(4));
    let equal = types.intern_index(IndexExpr::Tuple(vec![four, four]));
    let source = types.tensor_with_shape(elem, nm);
    let target = types.tensor_with_shape(elem, mn);
    let specialized = types.tensor_with_shape(elem, equal);
    let sizes = FxHashMap::from_iter([(DefId(1), Symbol(1)), (DefId(2), Symbol(2))]);
    let map = resolve_scoped_tensor_axis_correspondence(source, target, &types, &sizes, &sizes).unwrap();
    let recomputed =
        resolve_scoped_tensor_axis_correspondence(specialized, specialized, &types, &sizes, &sizes).unwrap();
    assert_eq!(map.as_slice(), &[1, 0]);
    assert_eq!(recomputed.as_slice(), &[0, 1]);
    assert_eq!(map.as_slice(), &[1, 0]);
}

#[test]
fn axis_correspondence_error_preserves_category_and_span() {
    let span = Span::new(10, 20);
    for (error, issue) in [
        (
            AxisPermutationError::InvalidPermutation,
            "mir_axis_correspondence_invalid_permutation",
        ),
        (AxisPermutationError::InvalidAxis, "mir_axis_correspondence_invalid_axis"),
        (AxisPermutationError::InvalidType, "mir_axis_correspondence_invalid_type"),
        (AxisPermutationError::Unmatched, "mir_axis_correspondence_unmatched"),
        (
            AxisPermutationError::Ambiguous { extent: Some("2".to_owned()) },
            "mir_axis_correspondence_ambiguous",
        ),
    ] {
        let result = axis_correspondence_error(error, span);
        assert_eq!(result.issue, issue);
        assert_eq!(result.span, span);
        assert_eq!(result.definition_span, None);
    }
}
