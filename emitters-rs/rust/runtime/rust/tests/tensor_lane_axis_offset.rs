use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

use faber::tensor::{Tensor, TensorLoopAccess};

const ERR_LANE_INDEX_OUTSIDE_SHAPE: &str =
    "tensor lane index outside the admitted loop shape (compiler bug)";

fn panic_message(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&'static str>().copied())
}

#[test]
fn shifted_rank_two_lane_coordinate_is_rejected_in_all_build_modes() {
    let source = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 6], &[2, 3]).expect("destination shape");

    let fault = catch_unwind(AssertUnwindSafe(|| {
        assert!(TensorLoopAccess::try_with(
            &source,
            &mut destination,
            |access| {
                std::hint::black_box(access.source_get_lane_axis_offset(&[1, 2], 1, 1));
            }
        ));
    }))
    .expect_err("the shifted coordinate [1, 3] must panic instead of reading past the tensor");

    assert_eq!(
        panic_message(fault.as_ref()),
        Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
    );
}
