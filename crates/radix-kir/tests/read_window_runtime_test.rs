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

#[test]
fn lowered_quotient_and_guarded_counter_require_exact_operations() {
    let int = |ty, value| Expr::Const(Constant::Int { ty, value });
    let cast = |value, to, policy| Expr::Convert {
        value: Box::new(value),
        to,
        policy,
        rounding: Rounding::NearestEven,
    };
    for (policy, quotient_ty, increment, limit, counter_ty, expected) in [
        (
            StorePolicy::Plain,
            ScalarType::I64,
            ArithOp::Add,
            16,
            ScalarType::I64,
            true,
        ),
        (
            StorePolicy::Wrapping,
            ScalarType::I64,
            ArithOp::Add,
            16,
            ScalarType::I64,
            false,
        ),
        (
            StorePolicy::Plain,
            ScalarType::U8,
            ArithOp::Add,
            16,
            ScalarType::I64,
            false,
        ),
        (
            StorePolicy::Plain,
            ScalarType::I64,
            ArithOp::WrapAdd,
            16,
            ScalarType::I64,
            false,
        ),
        (
            StorePolicy::Plain,
            ScalarType::I64,
            ArithOp::Add,
            255,
            ScalarType::U8,
            false,
        ),
    ] {
        let lane = cast(lane_index(), ScalarType::I64, StorePolicy::Plain);
        let quotient = cast(
            Expr::arith(
                ArithOp::Shr,
                cast(lane.clone(), ScalarType::U32, StorePolicy::Plain),
                int(ScalarType::U32, 5),
            ),
            quotient_ty,
            policy,
        );
        let quotient = if quotient_ty == ScalarType::U8 {
            cast(quotient, ScalarType::I64, StorePolicy::Plain)
        } else {
            quotient
        };
        let index = add(
            add(
                Expr::arith(ArithOp::Mul, quotient, int(ScalarType::I64, 512)),
                Expr::arith(ArithOp::BitAnd, lane, int(ScalarType::I64, 31)),
            ),
            Expr::arith(
                ArithOp::Mul,
                cast(Expr::Var(v(10)), ScalarType::I64, StorePolicy::Plain),
                int(ScalarType::I64, 32),
            ),
        );
        let body = vec![
            Stmt::Var {
                var: v(10),
                ty: counter_ty.into(),
            },
            Stmt::Assign {
                var: v(10),
                value: int(counter_ty, 0),
            },
            Stmt::Loop {
                body: vec![Stmt::If {
                    cond: Expr::Compare(
                        CompareOp::Lt,
                        Box::new(Expr::Var(v(10))),
                        Box::new(int(counter_ty, limit)),
                    ),
                    then_block: vec![
                        Stmt::Let {
                            var: v(11),
                            value: load_f32("u", index),
                        },
                        Stmt::Assign {
                            var: v(10),
                            value: Expr::arith(increment, Expr::Var(v(10)), int(counter_ty, 1)),
                        },
                    ],
                    else_block: vec![Stmt::Break],
                }],
            },
        ];
        let mut p = split_program(body, false, vec![]);
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        let relative = reads.first().and_then(|r| r.relative.as_ref());
        assert_eq!(
            relative.is_some(),
            expected,
            "{policy:?} {quotient_ty:?} {increment:?} {counter_ty:?}: {reads:?}"
        );
        if let Some(r) = relative {
            assert_eq!(
                (
                    bytes(&r.bytes_per_unit),
                    bytes(&r.before_bytes),
                    bytes(&r.after_bytes),
                    r.align_rows
                ),
                (64, 0, 0, 32)
            );
        }
    }
}

#[test]
fn loop_guards_do_not_bound_unbounded_or_reassigned_offsets() {
    let int = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value,
        })
    };
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    for stale in [false, true] {
        let index = add(
            add(
                Expr::arith(
                    ArithOp::Mul,
                    Expr::arith(ArithOp::Div, lane.clone(), int(32)),
                    int(512),
                ),
                Expr::arith(ArithOp::BitAnd, lane.clone(), int(31)),
            ),
            Expr::arith(ArithOp::Mul, Expr::Var(v(10)), int(32)),
        );
        let limit = if stale {
            int(16)
        } else {
            Expr::ScalarOf("index".into())
        };
        let mut then_block = Vec::new();
        if stale {
            then_block.push(Stmt::Assign {
                var: v(10),
                value: int(100),
            });
        }
        then_block.push(Stmt::Let {
            var: v(11),
            value: load_f32("u", index),
        });
        then_block.push(Stmt::Assign {
            var: v(10),
            value: add(Expr::Var(v(10)), int(1)),
        });
        let mut p = split_program(
            vec![
                Stmt::Var {
                    var: v(10),
                    ty: ScalarType::I64.into(),
                },
                Stmt::Assign {
                    var: v(10),
                    value: int(0),
                },
                Stmt::Loop {
                    body: vec![Stmt::If {
                        cond: Expr::Compare(
                            CompareOp::Lt,
                            Box::new(Expr::Var(v(10))),
                            Box::new(limit),
                        ),
                        then_block,
                        else_block: vec![Stmt::Break],
                    }],
                },
            ],
            true,
            vec![],
        );
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        assert!(
            reads.first().and_then(|r| r.relative.as_ref()).is_none(),
            "{stale}: {reads:?}"
        );
    }
}

#[test]
fn guarded_counter_step_must_fit_its_declared_type() {
    let int = |ty, value| Expr::Const(Constant::Int { ty, value });
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    for (ty, expected) in [(ScalarType::I64, true), (ScalarType::U8, false)] {
        let counter = Expr::Convert {
            value: Box::new(Expr::Var(v(10))),
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        };
        let offset = Expr::arith(
            ArithOp::Mul,
            Expr::arith(ArithOp::Sub, counter, int(ScalarType::I64, 250)),
            int(ScalarType::I64, 32),
        );
        let index = add(
            add(
                Expr::arith(
                    ArithOp::Mul,
                    Expr::arith(ArithOp::Div, lane.clone(), int(ScalarType::I64, 32)),
                    int(ScalarType::I64, 512),
                ),
                Expr::arith(ArithOp::BitAnd, lane.clone(), int(ScalarType::I64, 31)),
            ),
            offset,
        );
        let mut p = split_program(
            vec![
                Stmt::Var {
                    var: v(10),
                    ty: ty.into(),
                },
                Stmt::Assign {
                    var: v(10),
                    value: int(ty, 250),
                },
                Stmt::Loop {
                    body: vec![Stmt::If {
                        cond: Expr::Compare(
                            CompareOp::Lt,
                            Box::new(Expr::Var(v(10))),
                            Box::new(int(ty, 255)),
                        ),
                        then_block: vec![
                            Stmt::Let {
                                var: v(11),
                                value: load_f32("u", index),
                            },
                            Stmt::Assign {
                                var: v(10),
                                value: Expr::arith(ArithOp::Add, Expr::Var(v(10)), int(ty, 2)),
                            },
                        ],
                        else_block: vec![Stmt::Break],
                    }],
                },
            ],
            false,
            vec![],
        );
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        assert_eq!(
            reads.first().and_then(|r| r.relative.as_ref()).is_some(),
            expected,
            "{ty:?}: {reads:?}"
        );
    }
}

#[test]
fn captured_counter_alias_is_not_rebound_after_assignment() {
    let int = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value,
        })
    };
    let lane = Expr::Convert {
        value: Box::new(lane_index()),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let index = add(
        add(
            Expr::arith(
                ArithOp::Mul,
                Expr::arith(ArithOp::Div, lane.clone(), int(32)),
                int(512),
            ),
            Expr::arith(ArithOp::BitAnd, lane, int(31)),
        ),
        Expr::arith(ArithOp::Mul, Expr::Var(v(11)), int(32)),
    );
    let mut p = split_program(
        vec![
            Stmt::Var {
                var: v(10),
                ty: ScalarType::I64.into(),
            },
            Stmt::Var {
                var: v(11),
                ty: ScalarType::I64.into(),
            },
            Stmt::Assign {
                var: v(10),
                value: int(100),
            },
            Stmt::Loop {
                body: vec![
                    Stmt::Assign {
                        var: v(11),
                        value: Expr::Var(v(10)),
                    },
                    Stmt::Assign {
                        var: v(10),
                        value: int(0),
                    },
                    Stmt::If {
                        cond: Expr::Compare(
                            CompareOp::Lt,
                            Box::new(Expr::Var(v(10))),
                            Box::new(int(16)),
                        ),
                        then_block: vec![
                            Stmt::Let {
                                var: v(12),
                                value: load_f32("u", index),
                            },
                            Stmt::Assign {
                                var: v(10),
                                value: add(Expr::Var(v(10)), int(1)),
                            },
                        ],
                        else_block: vec![Stmt::Break],
                    },
                ],
            },
        ],
        false,
        vec![],
    );
    if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
        *lanes = Size::extent("u", 0);
    }
    let reads = lane_read_windows(&p.stages[0]);
    assert!(
        reads.first().and_then(|r| r.relative.as_ref()).is_none(),
        "{reads:?}"
    );
}

#[test]
fn wrapping_offset_conversion_is_not_treated_as_exact() {
    let int = |value| {
        Expr::Const(Constant::Int {
            ty: ScalarType::I32,
            value,
        })
    };
    let cast = |value, policy| Expr::Convert {
        value: Box::new(value),
        to: ScalarType::I32,
        policy,
        rounding: Rounding::NearestEven,
    };
    let lane = cast(lane_index(), StorePolicy::Plain);
    let bounded = cast(
        Expr::ScalarOf("index".into()),
        StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: 0,
            hi: 15,
        },
    );
    for (policy, expected) in [(StorePolicy::Plain, true), (StorePolicy::Wrapping, false)] {
        let index = add(
            add(
                Expr::arith(
                    ArithOp::Mul,
                    Expr::arith(ArithOp::Div, lane.clone(), int(32)),
                    int(8192),
                ),
                Expr::arith(ArithOp::BitAnd, lane.clone(), int(31)),
            ),
            Expr::arith(
                ArithOp::Mul,
                cast(
                    Expr::Convert {
                        value: Box::new(bounded.clone()),
                        to: ScalarType::U8,
                        policy,
                        rounding: Rounding::NearestEven,
                    },
                    StorePolicy::Plain,
                ),
                int(32),
            ),
        );
        let mut p = split_program(
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("u", index),
            }],
            true,
            vec![],
        );
        if let StageSpan::SplitLanes { lanes, .. } = &mut p.stages[0].span {
            *lanes = Size::extent("u", 0);
        }
        let reads = lane_read_windows(&p.stages[0]);
        assert_eq!(
            reads.first().and_then(|r| r.relative.as_ref()).is_some(),
            expected,
            "{policy:?}: {reads:?}"
        );
    }
}
