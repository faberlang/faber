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
