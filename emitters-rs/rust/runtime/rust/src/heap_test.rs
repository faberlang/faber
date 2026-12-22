use super::{Heap, HeapN};
use crate::queue_stack::{QueueN, QueueStackOverflow};

#[test]
fn heap_orders_and_interleaves_both_directions() {
    fn exercise<const DESC: bool>(first: i64, last: i64) {
        let mut heap = Heap::<_, DESC>::empty();
        assert!(heap.is_empty());
        assert_eq!(heap.peek(), None);
        assert_eq!(heap.pop(), None);
        heap.push(2);
        heap.push(first);
        assert_eq!(heap.peek(), Some(&first));
        assert_eq!(heap.peek(), Some(&first));
        assert_eq!(heap.len(), 2);
        assert_eq!(heap.pop(), Some(first));
        heap.push(last);
        assert_eq!(heap.pop(), Some(2));
        assert_eq!(heap.pop(), Some(last));
        assert!(heap.is_empty());
    }
    exercise::<false>(1, 3);
    exercise::<true>(3, 1);
}

#[test]
fn heap_uses_queue_overflow_error() {
    let mut queue = QueueN::<i64, 1>::empty();
    let mut heap = HeapN::<i64, 1, false>::empty();
    queue.appende(1).unwrap();
    heap.try_push(1).unwrap();
    assert_eq!(heap.try_push(2), queue.appende(2));
    assert_eq!(heap.pop(), queue.pop());
}

#[test]
fn heap_overflow_preserves_contents_including_zero_capacity() {
    fn exercise<const DESC: bool>(first: i64, last: i64) {
        let mut empty = HeapN::<i64, 0, DESC>::empty();
        assert_eq!(
            empty.try_push(7),
            Err(QueueStackOverflow {
                capacity: 0,
                attempted: 1
            })
        );
        assert!(empty.is_empty());
        assert_eq!(empty.pop(), None);

        let mut heap = HeapN::<i64, 2, DESC>::empty();
        heap.try_push(1).unwrap();
        heap.try_push(3).unwrap();
        assert_eq!(
            heap.try_push(2),
            Err(QueueStackOverflow {
                capacity: 2,
                attempted: 3
            })
        );
        assert_eq!(heap.peek(), Some(&first));
        assert_eq!(heap.len(), 2);
        assert_eq!(heap.pop(), Some(first));
        heap.try_push(2).unwrap();
        assert_eq!(heap.pop(), Some(2));
        assert_eq!(heap.pop(), Some(last));
    }
    exercise::<false>(1, 3);
    exercise::<true>(3, 1);
}

#[test]
fn heap_matches_sorted_model_over_mixed_operations() {
    fn exercise<const DESC: bool>() {
        let mut heap = HeapN::<_, 5, DESC>::empty();
        let mut model = Vec::new();
        for step in 0..300 {
            if step % 4 == 0 {
                model.sort_unstable();
                let expected = if DESC {
                    model.pop()
                } else if model.is_empty() {
                    None
                } else {
                    Some(model.remove(0))
                };
                assert_eq!(heap.peek().copied(), expected);
                assert_eq!(heap.pop(), expected);
            } else {
                let value = (step * 17 % 11) - 5;
                let result = heap.try_push(value);
                if model.len() == 5 {
                    assert_eq!(
                        result,
                        Err(QueueStackOverflow {
                            capacity: 5,
                            attempted: 6
                        })
                    );
                } else {
                    result.unwrap();
                    model.push(value);
                }
            }
            assert_eq!(heap.len(), model.len());
        }
    }
    exercise::<false>();
    exercise::<true>();
}

#[test]
fn heap_compares_ascii_text_and_fractional_values() {
    let mut words = Heap::<crate::Ascii, false>::empty();
    words.push(crate::Ascii::new("beta"));
    words.push(crate::Ascii::new("alpha"));
    assert_eq!(words.pop(), Some(crate::Ascii::new("alpha")));
    let mut scores = Heap::<f64, true>::empty();
    scores.push(1.25);
    scores.push(2.5);
    assert_eq!(scores.pop(), Some(2.5));
}
