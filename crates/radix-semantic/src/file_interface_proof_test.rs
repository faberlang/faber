use super::{ReturnTransition, ReturnWrapper, return_shape_transition};
use std::collections::VecDeque;

#[test]
fn return_shape_bounded_reachability() {
    for is_async in [false, true] {
        for is_generator in [false, true] {
            for initial in [
                ReturnWrapper::AsyncCursor,
                ReturnWrapper::Promise,
                ReturnWrapper::Array,
                ReturnWrapper::Other,
            ] {
                for has_error in [false, true] {
                    let mut queue = VecDeque::from([(initial, has_error, 0)]);
                    while let Some((wrapper, error, depth)) = queue.pop_front() {
                        let transition = return_shape_transition(is_async, is_generator, wrapper);
                        let (next, next_error) = match transition {
                            ReturnTransition::Keep => (wrapper, error),
                            ReturnTransition::AsyncCursor => (ReturnWrapper::AsyncCursor, false),
                            ReturnTransition::Promise => (ReturnWrapper::Promise, false),
                            ReturnTransition::Array => (ReturnWrapper::Array, error),
                        };
                        let expected = match (is_async, is_generator) {
                            (true, true) => ReturnWrapper::AsyncCursor,
                            (true, false) => ReturnWrapper::Promise,
                            (false, true) => ReturnWrapper::Array,
                            (false, false) => wrapper,
                        };
                        assert_eq!(next, expected);
                        assert_eq!(
                            return_shape_transition(is_async, is_generator, next),
                            ReturnTransition::Keep
                        );
                        if is_async && transition != ReturnTransition::Keep {
                            assert!(!next_error);
                        }
                        if !is_async || transition == ReturnTransition::Keep {
                            assert_eq!(error, next_error);
                        }
                        if depth < 2 {
                            queue.push_back((next, next_error, depth + 1));
                        }
                    }
                }
            }
        }
    }
}
