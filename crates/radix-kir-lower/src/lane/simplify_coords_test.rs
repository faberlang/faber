use super::*;
use radix_kir::Size;
use radix_kir::build::expr;
use radix_kir::param::Access;
use radix_kir::types::{AccessWidth, ElemType, Type};

fn lane() -> Expr {
    Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            expr::convert(expr::group_x(), ScalarType::U64),
            expr::convert(expr::group_size_x(), ScalarType::U64),
        ),
        expr::convert(expr::thread_x(), ScalarType::U64),
    )
}
fn int(value: i128) -> Expr {
    expr::lit_int(ScalarType::I64, value)
}
fn to_i64(value: Expr) -> Expr {
    expr::convert(value, ScalarType::I64)
}
fn params() -> Vec<Param> {
    vec![Param::buffer(
        "b2",
        ElemType::Value(Type::Scalar(ScalarType::I64)),
        Access::Write,
    )]
}
fn store(buffer: &str, index: Expr, value: Expr) -> Stmt {
    Stmt::Store {
        target: Place::Buffer {
            param: buffer.to_owned(),
            index: Box::new(index),
        },
        value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}
const LANE_WORKGROUP: u64 = 32;

#[test]
fn lane_coordinates_stay_outside_inner_loop() {
    let row = VarId(100);
    let part = VarId(101);
    let gid = to_i64(lane());
    let body = vec![
        Stmt::Let {
            var: row,
            value: Expr::arith(ArithOp::Div, gid.clone(), int(16)),
        },
        Stmt::Let {
            var: part,
            value: Expr::arith(ArithOp::Rem, gid, int(16)),
        },
        Stmt::For {
            var: VarId(102),
            from: int(0),
            to: int(16),
            step: Size::lit(1),
            law: None,
            body: vec![store(
                "b2",
                int(0),
                Expr::arith(ArithOp::Add, Expr::Var(row), Expr::Var(part)),
            )],
        },
    ];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(2));
    let simplified = simplify(body, &params(), Some(&launch));
    assert!(
        simplified
            .iter()
            .any(|s| matches!(s, Stmt::Let { var, .. } if *var == row)),
        "{simplified:#?}"
    );
    assert!(
        simplified
            .iter()
            .any(|s| matches!(s, Stmt::Let { var, .. } if *var == part)),
        "{simplified:#?}"
    );
    let loop_body = simplified
        .iter()
        .find_map(|s| {
            if let Stmt::For { body, .. } = s {
                Some(body)
            } else {
                None
            }
        })
        .unwrap();
    assert!(
        read_vars(loop_body).contains(&row) && read_vars(loop_body).contains(&part),
        "{simplified:#?}"
    );
}

#[test]
fn power_of_two_lane_coordinates_keep_results_and_emit_shift_mask() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::printer::Printer;
    use radix_kir::{KernelTier, Target};
    use radix_kir_msl::kir::MetalPrinter;
    use radix_kir_oracle::{Buffer, Memory};
    use radix_kir_ptx::PtxPrinter;

    let row = VarId(100);
    let part = VarId(101);
    let gid = to_i64(lane());
    let gid_var = VarId(103);
    for inside in [false, true] {
        let body = if inside {
            vec![Stmt::For {
                var: VarId(102),
                from: int(0),
                to: int(2),
                step: Size::lit(1),
                law: None,
                body: vec![
                    Stmt::Let {
                        var: gid_var,
                        value: gid.clone(),
                    },
                    Stmt::Let {
                        var: row,
                        value: Expr::arith(ArithOp::Div, Expr::Var(gid_var), int(16)),
                    },
                    Stmt::Let {
                        var: part,
                        value: Expr::arith(ArithOp::Rem, Expr::Var(gid_var), int(16)),
                    },
                    store(
                        "b2",
                        gid.clone(),
                        Expr::arith(ArithOp::Add, Expr::Var(row), Expr::Var(part)),
                    ),
                ],
            }]
        } else {
            vec![
                Stmt::Let {
                    var: row,
                    value: Expr::arith(ArithOp::Div, gid.clone(), int(16)),
                },
                Stmt::Let {
                    var: part,
                    value: Expr::arith(ArithOp::Rem, gid.clone(), int(16)),
                },
                Stmt::For {
                    var: VarId(102),
                    from: int(0),
                    to: int(2),
                    step: Size::lit(1),
                    law: None,
                    body: vec![store(
                        "b2",
                        gid.clone(),
                        Expr::arith(ArithOp::Add, Expr::Var(row), Expr::Var(part)),
                    )],
                },
            ]
        };
        let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(2));
        let optimized = simplify(body.clone(), &params(), Some(&launch));
        assert!(
            optimized
                .iter()
                .any(|s| matches!(s, Stmt::Let { var, .. } if *var == row)),
            "{optimized:#?}"
        );
        assert!(
            optimized
                .iter()
                .any(|s| matches!(s, Stmt::Let { var, .. } if *var == part)),
            "{optimized:#?}"
        );
        let build = |target: &Target, body: Block| {
            let mut k = KernelBuilder::new("coords");
            for p in params() {
                k.param(p);
            }
            for stmt in body {
                k.push(stmt);
            }
            let mut p = ProgramBuilder::new("coords", target, KernelTier::Unsafe);
            p.stage(k.finish(), launch.clone());
            p.build()
        };
        let target = Target::metal();
        let execute = |body| {
            let mut memory = Memory::new().with_buffer("b2", Buffer::zeroed(ScalarType::I64, 64));
            radix_kir_oracle::run(&build(&target, body), &mut memory).unwrap();
            (0..64)
                .map(|i| memory.buffer("b2").unwrap().read(i).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(execute(body), execute(optimized.clone()));
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let p = build(&target, optimized.clone());
            let text = if target == Target::metal() {
                MetalPrinter
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            } else {
                PtxPrinter::nvptx()
                    .print(&p, &target)
                    .unwrap()
                    .artifact
                    .text()
                    .unwrap()
                    .to_owned()
            };
            if target == Target::metal() {
                let before_loop = text.split("for (long v102").next().unwrap();
                assert!(text.contains("for (long v102"), "{text}");
                assert!(
                    before_loop.contains(" >> ") && before_loop.contains(" & "),
                    "{text}"
                );
                let loop_and_after = text.split("for (long v102").nth(1).unwrap();
                assert!(
                    !loop_and_after.contains(" >> ") && !loop_and_after.contains(" & "),
                    "{text}"
                );
            } else {
                let before_loop = text.split("setp.lt.s64").next().unwrap();
                assert!(text.contains("setp.lt.s64"), "{text}");
                assert!(
                    before_loop.contains("shr.u32") && before_loop.contains("and.b32"),
                    "{text}"
                );
                let loop_and_after = text.split("setp.lt.s64").nth(1).unwrap();
                assert!(
                    !loop_and_after.contains("shr.u32") && !loop_and_after.contains("and.b32"),
                    "{text}"
                );
                assert!(
                    !text.contains("div.u32") && !text.contains("rem.u32"),
                    "{text}"
                );
            }
        }
    }
}

#[test]
fn lane_hoisting_respects_guards_and_loop_dependencies() {
    let gid = to_i64(lane());
    let row = VarId(110);
    let part = VarId(111);
    let dependent = VarId(112);
    let loop_var = VarId(113);
    let guarded = VarId(114);
    let body = vec![Stmt::For {
        var: loop_var,
        from: int(0),
        to: int(0),
        step: Size::lit(1),
        law: None,
        body: vec![
            Stmt::Let {
                var: row,
                value: Expr::arith(ArithOp::Div, gid.clone(), int(16)),
            },
            Stmt::Let {
                var: part,
                value: Expr::arith(ArithOp::Div, gid.clone(), int(0)),
            },
            Stmt::Let {
                var: dependent,
                value: Expr::arith(
                    ArithOp::Div,
                    Expr::arith(ArithOp::Add, gid.clone(), Expr::Var(loop_var)),
                    int(16),
                ),
            },
            Stmt::If {
                cond: Expr::Compare(
                    CompareOp::Eq,
                    Box::new(Expr::Var(loop_var)),
                    Box::new(int(1)),
                ),
                then_block: vec![Stmt::Let {
                    var: guarded,
                    value: Expr::arith(ArithOp::Div, gid, int(16)),
                }],
                else_block: vec![],
            },
        ],
    }];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(2));
    let mut facts = Facts::analyze_without_checks(&body, &params(), Some(&launch));
    let mut counts = HashMap::new();
    collect_definitions(&body, &mut counts, &mut HashMap::new(), &mut HashMap::new());
    let result = hoist_lane_coordinates(body, &mut facts, &counts);
    assert!(matches!(&result[0], Stmt::Let { var, .. } if *var == row));
    let Stmt::For { body, .. } = &result[1] else {
        panic!("{result:#?}")
    };
    assert!(matches!(&body[0], Stmt::Let { var, .. } if *var == part));
    assert!(matches!(&body[1], Stmt::Let { var, .. } if *var == dependent));
    assert!(
        matches!(&body[2], Stmt::If { then_block, .. } if matches!(&then_block[0], Stmt::Let { var, .. } if *var == guarded))
    );
}

#[test]
fn lane_coordinates_hoisted_within_their_enclosing_guard() {
    let row = VarId(120);
    let body = vec![Stmt::If {
        cond: Expr::compare(CompareOp::Lt, to_i64(expr::thread_x()), int(4)),
        then_block: vec![Stmt::For {
            var: VarId(121),
            from: int(0),
            to: int(2),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Let {
                    var: row,
                    value: Expr::arith(ArithOp::Div, to_i64(lane()), int(16)),
                },
                store("b2", int(0), Expr::Var(row)),
            ],
        }],
        else_block: vec![],
    }];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(2));
    let result = simplify(body, &params(), Some(&launch));
    let Stmt::If { then_block, .. } = &result[0] else {
        panic!("{result:#?}")
    };
    assert!(
        matches!(&then_block[0], Stmt::Let { var, .. } if *var == row),
        "{result:#?}"
    );
    assert!(
        matches!(&then_block[1], Stmt::For { body, .. } if read_vars(body).contains(&row)),
        "{result:#?}"
    );
}

#[test]
fn bounded_global_lane_addition_moves_out_of_the_counted_loop() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{KernelTier, Target};
    use radix_kir_oracle::{Buffer, Memory};

    let lane_var = VarId(200);
    let counter = VarId(201);
    let body = vec![Stmt::For {
        var: counter,
        from: int(0),
        to: int(2),
        step: Size::lit(1),
        law: None,
        body: vec![
            Stmt::Let {
                var: lane_var,
                value: to_i64(lane()),
            },
            store("b2", Expr::Var(lane_var), Expr::Var(lane_var)),
        ],
    }];
    let launch = Launch::linear(Size::lit(32), Size::lit(2));
    let optimized = simplify(body.clone(), &params(), Some(&launch));
    assert!(
        matches!(optimized.first(), Some(Stmt::Let { var, .. }) if *var == lane_var),
        "{optimized:#?}"
    );
    let loop_body = optimized
        .iter()
        .find_map(|s| match s {
            Stmt::For { body, .. } => Some(body),
            _ => None,
        })
        .unwrap();
    assert!(
        !loop_body
            .iter()
            .any(|s| matches!(s, Stmt::Let { var, .. } if *var == lane_var)),
        "{optimized:#?}"
    );
    let run_body = |body: Block| {
        let target = Target::metal();
        let mut k = KernelBuilder::new("lane_hoist");
        for param in params() {
            k.param(param);
        }
        for stmt in body {
            k.push(stmt);
        }
        let mut p = ProgramBuilder::new("lane_hoist", &target, KernelTier::Unsafe);
        p.stage(k.finish(), launch.clone());
        let mut memory = Memory::new().with_buffer("b2", Buffer::zeroed(ScalarType::I64, 64));
        let result = radix_kir_oracle::run(&p.build(), &mut memory).unwrap();
        assert!(result.fault.is_none());
        (0..64)
            .map(|i| memory.buffer("b2").unwrap().read(i).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(run_body(body), run_body(optimized));
}

#[test]
fn unsafe_loop_range_fault_is_removed_only_for_proven_counter_bounds() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::printer::Printer;
    use radix_kir::{FAULT_FATAL_ARITHMETIC, KernelTier, Target};
    use radix_kir_msl::kir::MetalPrinter;

    for bounded in [true, false] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("counter_check");
        let end = k.scalar("end", ScalarType::I64);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        k.for_range(
            int(0),
            if bounded { int(64) } else { end },
            Size::lit(1),
            |k, i| {
                let outside = Expr::arith(
                    ArithOp::Or,
                    Expr::compare(CompareOp::Lt, i.clone(), int(i32::MIN.into())),
                    Expr::compare(CompareOp::Gt, i.clone(), int(i32::MAX.into())),
                );
                k.if_then(outside, |k| k.fault(FAULT_FATAL_ARITHMETIC, None));
                k.store(out.at(expr::thread_x()), i);
            },
        );
        let mut kernel = k.finish();
        let launch = Launch::linear(Size::lit(1), Size::lit(1));
        kernel.body = simplify(kernel.body, &kernel.params, Some(&launch));
        let mut p = ProgramBuilder::new("counter_check", &target, KernelTier::Unsafe);
        p.stage(kernel, launch);
        let printed = MetalPrinter.print(&p.build(), &target).expect("prints");
        let text = printed.artifact.text().unwrap();
        assert_eq!(
            text.contains("kir_fault_write(kir_fault"),
            !bounded,
            "{text}"
        );
    }
}

#[test]
fn masked_lane_binding_moves_out_of_loop_without_moving_varying_work() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::printer::Printer;
    use radix_kir::{KernelTier, Target};
    use radix_kir_oracle::{Buffer, Memory};
    use radix_kir_ptx::PtxPrinter;

    let coord = VarId(130);
    let counter = VarId(131);
    let varying = VarId(132);
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(2));
    for end in [0, 3] {
        let body = vec![Stmt::For {
            var: counter,
            from: int(0),
            to: int(end),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Let {
                    var: coord,
                    value: Expr::arith(ArithOp::BitAnd, to_i64(lane()), int(15)),
                },
                Stmt::Let {
                    var: varying,
                    value: Expr::arith(ArithOp::Add, Expr::Var(coord), Expr::Var(counter)),
                },
                store("b2", to_i64(lane()), Expr::Var(varying)),
            ],
        }];
        let optimized = simplify(body.clone(), &params(), Some(&launch));
        assert!(
            matches!(&optimized[0], Stmt::Let { var, .. } if *var == coord),
            "{optimized:#?}"
        );
        let Stmt::For { body: inner, .. } = &optimized[1] else {
            panic!("{optimized:#?}")
        };
        assert!(read_vars(inner).contains(&counter));
        let target = Target::nvptx_sm80();
        let build = |body: Block| {
            let mut k = KernelBuilder::new("masked_lane");
            for p in params() {
                k.param(p);
            }
            for stmt in body {
                k.push(stmt);
            }
            let mut p = ProgramBuilder::new("masked_lane", &target, KernelTier::Unsafe);
            p.stage(k.finish(), launch.clone());
            p.build()
        };
        let execute = |body| {
            let mut memory = Memory::new().with_buffer("b2", Buffer::zeroed(ScalarType::I64, 64));
            radix_kir_oracle::run(&build(body), &mut memory).unwrap();
            (0..64)
                .map(|i| memory.buffer("b2").unwrap().read(i).unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(execute(body), execute(optimized.clone()));
        let text = PtxPrinter::nvptx()
            .print(&build(optimized), &target)
            .unwrap()
            .artifact
            .text()
            .unwrap()
            .to_owned();
        let (before, after) = text.split_once("setp.lt.s64").unwrap();
        assert!(before.contains("and.b64"), "{text}");
        assert!(!after.contains("and.b64"), "{text}");
    }
}
