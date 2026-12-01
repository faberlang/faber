//! Tensor display at the host-value boundary, independent of kernel execution.

use super::{FieldOrder, StructFieldOrder, TensorValue, Value};
use radix_lexer::{Interner, Span};
use std::{cell::RefCell, rc::Rc};

#[test]
fn rank_two_shifted_result_displays_as_flat_row_major_cells() {
    let interner = Interner::new();
    let order = StructFieldOrder::default();
    for (shape, cells, expected) in [
        (
            vec![2, 3],
            vec![21.0, 22.0, 99.0, 99.0, 99.0, 99.0],
            "[21.0, 22.0, 99.0, 99.0, 99.0, 99.0]",
        ),
        (vec![2, 0], vec![], "[]"),
    ] {
        let values = cells.into_iter().map(Value::Float).collect();
        let tensor = Value::Tensor(Rc::new(RefCell::new(TensorValue::contiguous(
            values, shape,
        ))));
        assert_eq!(
            tensor
                .display(&interner, FieldOrder::new(&order, &order), Span::default())
                .unwrap(),
            expected
        );
    }
}
