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

#[test]
fn declared_float_width_display_distinguishes_integral_and_fractional_cells() {
    use super::display_float_at_width;
    use radix_types::NumericWidth;

    let f32_width = Some(NumericWidth::F32);
    assert_eq!(display_float_at_width(-1.0, f32_width), "-1.0");
    assert_eq!(display_float_at_width(2.0, f32_width), "2.0");
    assert_eq!(
        display_float_at_width(0.761_594_155_955_764_9, f32_width),
        "0.7615942"
    );
    assert_eq!(
        display_float_at_width(-1.0, Some(NumericWidth::F64)),
        "-1.0"
    );
    assert_eq!(display_float_at_width(2.0, None), "2.0");
}
