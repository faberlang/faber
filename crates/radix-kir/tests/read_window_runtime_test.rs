use super::*;

#[test]
fn runtime_extent_checked_tiled_windows() {
    let signed = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value,
        })
    };
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let block = Expr::Convert {
        value: Box::new(Expr::ScalarOf("index".into())),
        to: ScalarType::I32,
        policy: StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: 0,
            hi: 63,
        },
        rounding: Rounding::NearestEven,
    };
    let make_index = |mul, add_op, policy| {
        let cast = Expr::Convert {
            value: Box::new(lane_index()),
            to: ScalarType::I32,
            policy,
            rounding: Rounding::NearestEven,
        };
        let base = Expr::arith(
            mul,
            Expr::arith(ArithOp::Div, cast, signed(32)),
            signed(4096),
        );
        Expr::arith(
            add_op,
            add(base, Expr::arith(ArithOp::Mul, block.clone(), signed(64))),
            Expr::arith(ArithOp::BitAnd, lane.clone(), signed(31)),
        )
    };
    for (mul, add_op, policy, expected) in [
        (ArithOp::Mul, ArithOp::Add, StorePolicy::Plain, true),
        (ArithOp::WrapMul, ArithOp::Add, StorePolicy::Plain, false),
        (ArithOp::Mul, ArithOp::WrapAdd, StorePolicy::Plain, false),
        (ArithOp::Mul, ArithOp::Add, StorePolicy::Wrapping, false),
    ] {
        let mut p = split_program(
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("u", make_index(mul, add_op, policy)),
            }],
            true,
            vec![],
        );
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        let relative = reads.first().and_then(|r| r.relative.as_ref());
        assert_eq!(
            relative.is_some(),
            expected,
            "{mul:?} {add_op:?} {policy:?}: {reads:?}"
        );
        if let Some(r) = relative {
            assert_eq!(
                (
                    bytes(&r.bytes_per_unit),
                    bytes(&r.before_bytes),
                    bytes(&r.after_bytes),
                    r.align_rows
                ),
                (512, 0, 0, 32)
            );
        }
    }
}

#[test]
fn runtime_extent_partial_tile_and_wrapping_intermediates() {
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let signed = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value,
        })
    };
    let base = Expr::arith(
        ArithOp::Mul,
        Expr::arith(ArithOp::Div, lane.clone(), signed(32)),
        signed(512),
    );
    let offset = Expr::arith(ArithOp::BitAnd, lane, signed(31));
    let indices = [
        (add(base.clone(), offset.clone()), true),
        (
            add(
                Expr::arith(ArithOp::WrapSub, base.clone(), signed(1)),
                offset.clone(),
            ),
            false,
        ),
        (
            add(
                Expr::Convert {
                    value: Box::new(base.clone()),
                    to: ScalarType::I32,
                    policy: StorePolicy::Wrapping,
                    rounding: Rounding::NearestEven,
                },
                offset,
            ),
            false,
        ),
    ];
    for (index, expected) in indices {
        let mut p = split_program(
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("u", index),
            }],
            false,
            vec![],
        );
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        let relative = reads.first().and_then(|r| r.relative.as_ref());
        assert_eq!(relative.is_some(), expected, "{reads:?}");
        if let Some(r) = relative {
            assert_eq!((bytes(&r.bytes_per_unit), r.align_rows), (64, 32));
        }
    }
}
