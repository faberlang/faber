use super::*;
use radix_kir::ir::{ArithOp, Constant};

fn integer(expr: &Expr) -> i128 {
    match expr {
        Expr::Const(Constant::Int { value, .. }) => *value,
        Expr::Arith(ArithOp::Mul | ArithOp::WrapMul, left, right) => integer(left) * integer(right),
        Expr::Arith(ArithOp::Add | ArithOp::WrapAdd, left, right) => integer(left) + integer(right),
        other => panic!("unexpected cell-index expression: {other:?}"),
    }
}

#[test]
fn vec3_tensor_lane_l_reads_scalar_cell_three_k_plus_l() {
    for (row_index, lane) in [(0_i64, 0_i64), (1, 2), (7, 1)] {
        let row = super::super::Val {
            expr: int_const(row_index),
            carrier: Carrier::Int,
        };
        let index = Body::cell_index(&row, 3, int_const(lane), false);
        assert_eq!(
            integer(&index),
            3 * i128::from(row_index) + i128::from(lane)
        );
        // A row inside the buffer's cell count scales by wrapping: the value
        // is the same, and no target needs a carrier wider than the index.
        let inside = Body::cell_index(&row, 3, int_const(lane), true);
        assert_eq!(integer(&inside), integer(&index));
        assert!(
            matches!(inside, Expr::Arith(ArithOp::WrapAdd, _, _)),
            "an in-domain cell index wraps: {inside:?}"
        );
    }
}
