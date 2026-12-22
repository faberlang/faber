use super::{
    Disciplina, Fenestra, Fifo, Infinita, Lifo, Queue, QueueN, QueueStackError, QueueStackOverflow,
    Stack, StackN,
};

/// Both disciplines run this one body; only the removal end differs.
fn drain<D: Disciplina>() -> Vec<i64> {
    let mut carrier: Fenestra<i64, D, Infinita> = Fenestra::<i64, D, Infinita>::empty();
    for value in [1, 2, 3] {
        carrier.appende(value);
    }
    let mut popped = Vec::new();
    while let Some(value) = carrier.pop() {
        popped.push(value);
    }
    popped
}

#[test]
fn one_shared_body_serves_fifo_and_lifo() {
    assert_eq!(drain::<Fifo>(), vec![1, 2, 3]);
    assert_eq!(drain::<Lifo>(), vec![3, 2, 1]);
}

#[test]
fn bounded_queue_construction_and_clear_zero_only_the_spare_and_live_windows() {
    use crate::FaberZero;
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
    let mut queue =
        QueueN::<Counted, 5>::try_from_vec(vec![Counted(1), Counted(2)]).expect("two values fit");
    assert_eq!(ZEROES.load(Ordering::SeqCst), 3);
    let cloned = queue.clone();
    assert_eq!(ZEROES.load(Ordering::SeqCst), 3);
    assert_eq!(
        cloned
            .to_vec()
            .iter()
            .map(|value| value.0)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    queue.clear();
    assert_eq!(ZEROES.load(Ordering::SeqCst), 5);
}

#[test]
fn queue_pops_oldest_first_and_tracks_the_live_window() {
    let mut queue: Queue<i64> = Queue::from(vec![1, 2, 3]);
    assert_eq!(queue.decapita(), Some(1));
    assert_eq!(queue.decapita(), Some(2));
    assert_eq!(queue.len(), 1);
    assert_eq!(queue.longitudo(), 1);
    assert_eq!(queue.decapita(), Some(3));
    assert!(queue.vacua());
    assert_eq!(queue.capacitas(), None);
}

#[test]
fn stack_pops_newest_first() {
    let mut stack: Stack<i64> = Stack::from(vec![1, 2, 3]);
    assert_eq!(stack.detrahe(), Some(3));
    assert_eq!(stack.detrahe(), Some(2));
    assert_eq!(stack.detrahe(), Some(1));
    assert_eq!(stack.detrahe(), None);
}

#[test]
fn empty_pop_is_none_on_every_shape() {
    assert_eq!(Queue::<i64>::empty().decapita(), None);
    assert_eq!(Stack::<i64>::empty().detrahe(), None);
    assert_eq!(QueueN::<i64, 4>::empty().decapita(), None);
    assert_eq!(StackN::<i64, 4>::empty().detrahe(), None);
}

#[test]
fn bounded_queue_ring_spares_stay_typed_zero_across_pop_clear_and_wrap() {
    let mut queue = QueueN::<i64, 4>::try_from_vec(vec![1, 2, 3]).unwrap();
    let slots = |queue: &QueueN<i64, 4>| match &queue.storage {
        super::Storage::Bounded { slots, .. } => slots.clone(),
        super::Storage::Unbounded(_) => panic!("bounded queue uses fixed storage"),
    };
    assert_eq!(slots(&queue), [1, 2, 3, 0]);

    assert_eq!(queue.decapita(), Some(1));
    assert_eq!(slots(&queue), [0, 2, 3, 0]);
    queue.appende(4).unwrap();
    queue.appende(5).unwrap();
    assert_eq!(queue.to_vec(), [2, 3, 4, 5]);
    assert_eq!(slots(&queue), [5, 2, 3, 4]);

    assert_eq!(queue.decapita(), Some(2));
    assert_eq!(slots(&queue), [5, 0, 3, 4]);
    queue.clear();
    assert_eq!(queue.len(), 0);
    assert_eq!(slots(&queue), [0; 4]);
}

#[test]
fn bounded_stack_pop_zeros_the_removed_slot() {
    let mut stack = StackN::<i64, 3>::try_from_vec(vec![6, 7]).unwrap();
    assert_eq!(stack.pop(), Some(7));
    assert_eq!(stack.iter().copied().collect::<Vec<_>>(), [6]);
    assert!(matches!(
        &stack.storage,
        super::Storage::Bounded { slots, head: 0, len: 1 } if slots == &[6, 0, 0]
    ));
    stack.clear();
    assert!(matches!(
        &stack.storage,
        super::Storage::Bounded { slots, head: 0, len: 0 } if slots == &[0, 0, 0]
    ));
}

#[test]
fn bounded_append_overflow_uses_the_error_channel() {
    let mut queue: QueueN<i64, 2> = QueueN::empty();
    queue.appende(7).unwrap();
    queue.appende(8).unwrap();
    let error = queue
        .appende(9)
        .expect_err("third element must exceed queue<i64, 2>");
    assert_eq!(
        error,
        QueueStackOverflow {
            capacity: 2,
            attempted: 3,
        }
    );
    assert_eq!(queue.to_vec(), vec![7, 8]);

    let mut stack: StackN<i64, 2> = StackN::empty();
    stack.appende(1).unwrap();
    stack.appende(2).unwrap();
    assert_eq!(
        stack.appende(3),
        Err(QueueStackOverflow {
            capacity: 2,
            attempted: 3,
        })
    );
    assert_eq!(stack.to_vec(), vec![1, 2]);

    let mut zero: StackN<i64, 0> = StackN::empty();
    assert_eq!(
        zero.appende(1),
        Err(QueueStackOverflow {
            capacity: 0,
            attempted: 1,
        })
    );
    assert!(zero.vacua());
}

#[test]
fn unbounded_append_has_no_overflow_channel() {
    let mut queue: Queue<u8> = Queue::empty();
    let mut stack: Stack<u8> = Stack::empty();
    for value in 0..=u8::MAX {
        queue.appende(value);
        stack.appende(value);
    }
    assert_eq!(queue.longitudo(), 256);
    assert_eq!(stack.longitudo(), 256);
    assert_eq!(queue.capacitas(), None);
}

#[test]
fn bounded_construction_fails_closed_past_n() {
    assert_eq!(
        QueueN::<i64, 2>::try_from_vec(vec![1, 2, 3]),
        Err(QueueStackOverflow {
            capacity: 2,
            attempted: 3,
        })
    );
    let sized = QueueN::<i64, 2>::try_from_vec(vec![1, 2]).unwrap();
    assert_eq!(sized.to_vec(), vec![1, 2]);
    assert_eq!(sized.capacitas(), Some(2));
    assert_eq!(StackN::<i64, 0>::try_from_vec(Vec::new()).unwrap().len(), 0);
}

#[test]
fn broadcast_applies_the_scalar_on_either_side() {
    let queue: Queue<i64> = Queue::from(vec![1, 2, 3]);
    let scaled: Queue<i64> = queue.sparge(&10, |value, scalar| value * scalar);
    assert_eq!(scaled.to_vec(), vec![10, 20, 30]);
    let from_left: Queue<i64> = Queue::sparge_sinistra(&10, &queue, |scalar, value| scalar - value);
    assert_eq!(from_left.to_vec(), vec![9, 8, 7]);

    let stack: Stack<i64> = Stack::from(vec![1, 2, 3]);
    let scaled: Stack<i64> = stack.sparge(&2, |value, scalar| value + scalar);
    assert_eq!(scaled.to_vec(), vec![3, 4, 5]);

    let bounded: QueueN<i64, 4> = QueueN::try_from_vec(vec![1, 2, 3]).unwrap();
    let scaled: QueueN<i64, 4> = bounded.sparge(&3, |value, scalar| value * scalar);
    assert_eq!(scaled.capacitas(), Some(4));
    assert_eq!(scaled.to_vec(), vec![3, 6, 9]);

    let bounded: StackN<i64, 4> = StackN::try_from_vec(vec![1, 2, 3]).unwrap();
    let scaled: StackN<i64, 4> =
        StackN::sparge_sinistra(&3, &bounded, |scalar, value| scalar * value);
    assert_eq!(scaled.capacitas(), Some(4));
    assert_eq!(scaled.to_vec(), vec![3, 6, 9]);
}

#[test]
fn same_length_arithmetic_pairs_the_live_window() {
    let left: Queue<i64> = Queue::from(vec![1, 2, 3]);
    let right: Queue<i64> = Queue::from(vec![10, 20, 30]);
    let sum: Queue<i64> = left
        .combina(&right, |a, b| a + b)
        .expect("equal live windows");
    assert_eq!(sum.to_vec(), vec![11, 22, 33]);

    let left: StackN<i64, 4> = StackN::try_from_vec(vec![4, 5]).unwrap();
    let right: StackN<i64, 4> = StackN::try_from_vec(vec![6, 7]).unwrap();
    let difference: StackN<i64, 4> = left
        .combina(&right, |a, b| a - b)
        .expect("equal live windows");
    assert_eq!(difference.to_vec(), vec![-2, -2]);
}

#[test]
fn elementwise_length_mismatch_is_a_law_error() {
    let left: Queue<i64> = Queue::from(vec![1, 2, 3]);
    let shorter: Queue<i64> = Queue::from(vec![1, 2]);
    let mismatch: Result<Queue<i64>, _> = left.combina(&shorter, |a, b| a + b);
    assert_eq!(
        mismatch,
        Err(QueueStackError::Longitudo { left: 3, right: 2 })
    );
}

#[test]
fn elementwise_preserves_kind_and_narrows_to_min_capacity() {
    let wide: QueueN<i64, 8> = QueueN::try_from_vec(vec![1, 2, 3]).unwrap();
    let narrow: QueueN<i64, 3> = QueueN::try_from_vec(vec![10, 20, 30]).unwrap();

    let sum: QueueN<i64, 3> = wide
        .combina(&narrow, |a, b| a + b)
        .expect("min(8, 3) is the result capacity");
    assert_eq!(sum.capacitas(), Some(3));
    assert_eq!(sum.longitudo(), 3);
    assert_eq!(sum.to_vec(), vec![11, 22, 33]);

    // A declared result capacity that is not `min(N1, N2)` is a law
    // violation, even though the values would fit.
    let widened: Result<QueueN<i64, 8>, _> = wide.combina(&narrow, |a, b| a + b);
    assert_eq!(
        widened,
        Err(QueueStackError::Capacitas {
            expected: Some(3),
            declared: Some(8),
        })
    );

    // Mixed bounded/unbounded takes the bounded posture as the minimum.
    let unbounded: Queue<i64> = Queue::from(vec![4, 5, 6]);
    let mixed: QueueN<i64, 3> = narrow
        .combina(&unbounded, |a, b| a + b)
        .expect("min(3, unbounded) is 3");
    assert_eq!(mixed.capacitas(), Some(3));

    // Kind preservation is the carrier type: a queue result stays a queue,
    // a stack result stays a stack.
    let wide: StackN<i64, 8> = StackN::try_from_vec(vec![1, 2, 3]).unwrap();
    let narrow: StackN<i64, 3> = StackN::try_from_vec(vec![10, 20, 30]).unwrap();
    let product: StackN<i64, 3> = wide
        .combina(&narrow, |a, b| a * b)
        .expect("min(8, 3) is the result capacity");
    assert_eq!(product.to_vec(), vec![10, 40, 90]);
}

#[test]
fn iteration_follows_the_access_discipline() {
    let queue: Queue<i64> = Queue::from(vec![1, 2, 3]);
    assert_eq!(queue.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(
        (&queue).into_iter().copied().collect::<Vec<_>>(),
        vec![1, 2, 3]
    );

    let stack: Stack<i64> = Stack::from(vec![1, 2, 3]);
    assert_eq!(stack.iter().copied().collect::<Vec<_>>(), vec![3, 2, 1]);
    assert_eq!(stack.get(0), Some(&1));
}

#[test]
fn carriers_compare_clone_and_render() {
    let queue: QueueN<i64, 4> = QueueN::try_from_vec(vec![1, 2]).unwrap();
    assert_eq!(queue, queue.clone());
    assert_ne!(queue, QueueN::<i64, 4>::try_from_vec(vec![1]).unwrap());
    assert_eq!(
        format!("{queue:?}"),
        "Fenestra { disciplina: \"fifo\", capacitas: Some(4), len: 2, items: [1, 2] }"
    );
    assert_eq!(queue.iter().len(), 2);
}
