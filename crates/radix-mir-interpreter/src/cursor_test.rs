use super::*;
use crate::cursor::{CursorState, GeneratorCursor};
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn raised_error_is_handed_out_once() {
    let cursor = GeneratorCursor(Rc::new(RefCell::new(CursorState {
        frame: None,
        sermo: None,
        current: None,
        pulled: 0,
        read: 0,
        raised: Some(Value::Str("nulla".into())),
    })));
    assert_eq!(cursor.take_raised(), Some(Value::Str("nulla".into())));
    assert_eq!(cursor.take_raised(), None);
}
