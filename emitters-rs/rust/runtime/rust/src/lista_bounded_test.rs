use super::{ListaN, ListaNOverflow, PUSH_PAST_CAPACITY};
use crate::FaberZero;

#[test]
fn push_reports_the_stable_capacity_text_and_preserves_prefix() {
    let mut lista = ListaN::<i64, 1>::empty();
    lista.push(1).unwrap();

    let error = lista
        .push(2)
        .expect_err("second element must exceed lista<i64, magnitudo 1>");
    assert_eq!(error, PUSH_PAST_CAPACITY);
    assert_eq!(lista.as_slice(), &[1]);
}

#[test]
fn empty_lista_has_no_readable_spare_slots() {
    let lista = ListaN::<i64, 8>::empty();
    assert!(lista.vacua());
    assert_eq!(lista.len(), 0);
    assert_eq!(lista.longitudo(), 0);
    assert_eq!(lista.get(0), None);
    assert_eq!(lista.get(7), None);
    assert!(lista.as_slice().is_empty());
}

#[test]
fn initialized_prefix_is_readable_and_spare_slots_are_not() {
    let mut lista = ListaN::<i64, 8>::empty();
    lista.appende(11).unwrap();
    lista.appende(22).unwrap();

    assert_eq!(lista.len(), 2);
    assert_eq!(lista.longitudo(), 2);
    assert!(!lista.vacua());
    assert_eq!(lista.as_slice(), &[11, 22]);
    assert_eq!(lista.get(0), Some(&11));
    assert_eq!(lista.get(1), Some(&22));
    assert_eq!(lista.get(2), None);
    assert_eq!(lista.get(7), None);

    *lista.get_mut(1).unwrap() = 33;
    assert_eq!(lista.get(1), Some(&33));
    assert_eq!(lista.get_mut(2), None);
    assert_eq!(lista.get_mut(7), None);
}

#[test]
fn mutable_slice_is_limited_to_the_initialized_prefix() {
    let mut lista = ListaN::<i64, 4>::try_from_vec(vec![1, 2]).unwrap();
    lista.as_mut_slice().reverse();

    assert_eq!(lista.as_slice(), &[2, 1]);
    assert_eq!(lista.spare, vec![0, 0]);
}

#[test]
fn append_overflow_is_recoverable_and_preserves_prefix() {
    let mut lista = ListaN::<i64, 2>::empty();
    lista.appende(1).unwrap();
    lista.appende(2).unwrap();

    let error = lista
        .appende(3)
        .expect_err("third element must exceed lista<i64, magnitudo 2>");
    assert_eq!(
        error,
        ListaNOverflow {
            capacity: 2,
            attempted: 3,
        }
    );
    assert_eq!(lista.as_slice(), &[1, 2]);
}

#[test]
fn is_empty_matches_vacua() {
    let empty = ListaN::<i64, 8>::empty();
    assert_eq!(empty.is_empty(), empty.vacua());
    assert!(empty.is_empty());
    let mut filled = ListaN::<i64, 8>::empty();
    filled.appende(1).unwrap();
    assert_eq!(filled.is_empty(), filled.vacua());
    assert!(!filled.is_empty());
}

#[test]
fn zero_capacity_is_empty_only() {
    let mut lista = ListaN::<i64, 0>::empty();
    assert!(lista.vacua());
    assert_eq!(lista.get(0), None);
    let error = lista
        .appende(1)
        .expect_err("any element must exceed lista<i64, magnitudo 0>");
    assert_eq!(
        error,
        ListaNOverflow {
            capacity: 0,
            attempted: 1,
        }
    );
    assert!(lista.vacua());
}

#[test]
fn vec_conversions_copy_and_move_only_the_prefix() {
    let bounded = ListaN::<i32, 4>::try_from(vec![3, 5, 8]).unwrap();
    let copied: Vec<_> = (&bounded).into();
    assert_eq!(copied, vec![3, 5, 8]);
    assert_eq!(bounded.to_lista(), vec![3, 5, 8]);
    assert_eq!(bounded.to_vec(), vec![3, 5, 8]);

    let from_slice = ListaN::<i32, 4>::try_from_lista(&copied).unwrap();
    assert_eq!(from_slice, bounded);
    let via_slice: ListaN<_, 4> = copied.as_slice().try_into().unwrap();
    assert_eq!(via_slice, bounded);
    let via_vec_ref: ListaN<_, 4> = (&copied).try_into().unwrap();
    assert_eq!(via_vec_ref, bounded);

    let moved: Vec<_> = bounded.into();
    assert_eq!(moved, vec![3, 5, 8]);

    let round_trip: ListaN<_, 4> = moved.try_into().unwrap();
    assert_eq!(round_trip.as_slice(), &[3, 5, 8]);
}

#[test]
fn vec_conversion_overflow_fails_closed() {
    let error = ListaN::<i32, 2>::try_from(vec![1, 2, 3])
        .expect_err("Vec longer than N must not be truncated");
    assert_eq!(
        error,
        ListaNOverflow {
            capacity: 2,
            attempted: 3,
        }
    );
}

#[test]
fn typed_zero_initializes_spare_slots_even_without_default() {
    struct NoDefault(i32);

    impl FaberZero for NoDefault {
        fn faber_zero() -> Self {
            Self(-1)
        }
    }

    let mut lista = ListaN::<NoDefault, 2>::empty();
    assert_eq!(lista.spare[0].0, -1);
    assert_eq!(lista.spare[1].0, -1);

    lista.appende(NoDefault(7)).unwrap();
    assert_eq!(lista.get(0).map(|value| value.0), Some(7));
    assert!(lista.get(1).is_none());
    assert_eq!(lista.spare[0].0, -1);

    assert_eq!(lista.pop().map(|value| value.0), Some(7));
    assert_eq!(lista.len(), 0);
    assert_eq!(
        lista
            .live
            .iter()
            .chain(&lista.spare)
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [-1, -1]
    );

    lista.appende(NoDefault(9)).unwrap();
    lista.clear();
    assert_eq!(
        lista
            .live
            .iter()
            .chain(&lista.spare)
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [-1, -1]
    );
}

#[test]
fn remove_pop_and_clear_restore_typed_zero_slots() {
    let mut lista = ListaN::<i64, 5>::empty();
    assert_eq!(
        [lista.live.as_slice(), lista.spare.as_slice()].concat(),
        [0; 5]
    );

    for value in [10, 20, 30, 40] {
        lista.appende(value).unwrap();
    }
    assert_eq!(lista.remove_first(), Some(10));
    assert_eq!(lista.as_slice(), &[20, 30, 40]);
    assert_eq!(
        [lista.live.as_slice(), lista.spare.as_slice()].concat(),
        [20, 30, 40, 0, 0]
    );

    assert_eq!(lista.remove(1), Some(30));
    assert_eq!(lista.as_slice(), &[20, 40]);
    assert_eq!(
        [lista.live.as_slice(), lista.spare.as_slice()].concat(),
        [20, 40, 0, 0, 0]
    );

    assert_eq!(lista.pop(), Some(40));
    assert_eq!(lista.as_slice(), &[20]);
    assert_eq!(
        [lista.live.as_slice(), lista.spare.as_slice()].concat(),
        [20, 0, 0, 0, 0]
    );

    lista.clear();
    assert!(lista.as_slice().is_empty());
    assert_eq!(
        [lista.live.as_slice(), lista.spare.as_slice()].concat(),
        [0; 5]
    );
    assert_eq!(lista.pop(), None);
    assert_eq!(lista.remove_first(), None);
}

#[test]
fn recursive_bounded_zero_terminates_without_building_unreachable_elements() {
    struct Node {
        children: ListaN<Node, 1>,
    }
    impl FaberZero for Node {
        fn faber_zero() -> Self {
            Self {
                children: ListaN::empty_uninitialized(),
            }
        }
    }

    let node = Node::faber_zero();
    assert!(node.children.is_empty());
    assert!(node.children.spare.is_empty());
}

#[test]
fn custom_spare_factory_preserves_tensor_shape() {
    let values = ListaN::<crate::Tensor<i64>, 2>::empty_with(|| {
        crate::Tensor::crea(&[2, 3], 0).expect("declared shape")
    });
    assert_eq!(values.spare[0].magnitudines(), [2, 3]);
    assert_eq!(values.spare[1].magnitudines(), [2, 3]);
}

#[test]
fn construction_clone_and_clear_do_not_zero_live_or_existing_spare_slots() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static ZEROES: AtomicUsize = AtomicUsize::new(0);
    #[derive(Clone)]
    struct Counted(u8);
    impl FaberZero for Counted {
        fn faber_zero() -> Self {
            ZEROES.fetch_add(1, Ordering::SeqCst);
            Self(0)
        }
    }

    ZEROES.store(0, Ordering::SeqCst);
    let mut values =
        ListaN::<Counted, 5>::try_from_vec(vec![Counted(1), Counted(2)]).expect("two values fit");
    assert_eq!(
        ZEROES.load(Ordering::SeqCst),
        3,
        "only the spare suffix is zeroed"
    );
    assert_eq!(
        values
            .as_slice()
            .iter()
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [1, 2]
    );

    let clone = values.clone();
    assert_eq!(
        ZEROES.load(Ordering::SeqCst),
        3,
        "clone preserves the spare suffix"
    );
    assert_eq!(
        clone
            .as_slice()
            .iter()
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [1, 2]
    );

    values.clear();
    assert_eq!(
        ZEROES.load(Ordering::SeqCst),
        5,
        "clear zeros only its two live slots"
    );
    assert_eq!(values.spare.len(), 5);

    ZEROES.store(0, Ordering::SeqCst);
    let borrowed = [Counted(3), Counted(4)];
    let copied = ListaN::<Counted, 5>::try_from_lista(&borrowed).expect("two values fit");
    assert_eq!(
        ZEROES.load(Ordering::SeqCst),
        3,
        "slice construction zeroes only its spare suffix"
    );
    assert_eq!(
        copied
            .as_slice()
            .iter()
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [3, 4]
    );
}

#[test]
fn clone_and_equality_use_only_initialized_prefix() {
    let mut lista = ListaN::<i32, 4>::empty();
    lista.appende(13).unwrap();
    let clone = lista.clone();
    assert_eq!(clone, lista);
    assert_eq!(format!("{lista:?}"), "ListaN { n: 4, len: 1, items: [13] }");
}
