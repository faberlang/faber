use super::simplify;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::ir::{ArithOp, CompareOp, Expr, Stmt};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};
use radix_kir_msl::kir::MetalPrinter;
use radix_kir_ptx::PtxPrinter;

fn chain(unsafe_arm: bool, extra_cost: bool) -> radix_kir::program::Kernel {
    let mut k = KernelBuilder::new("nested_select");
    let q = k.scalar("q", ScalarType::I64);
    let acc = k.scalar("acc", ScalarType::F32);
    let x = k.scalar("x", ScalarType::F32);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let result = k.declare(ScalarType::F32);
    let assign = |value| Stmt::Assign {
        var: result.id(),
        value,
    };
    let mut inner_value = Expr::arith(
        if unsafe_arm {
            ArithOp::Div
        } else {
            ArithOp::Sub
        },
        acc.clone(),
        x.clone(),
    );
    if extra_cost {
        for _ in 0..9 {
            inner_value = Expr::arith(ArithOp::Mul, inner_value, x.clone());
        }
    }
    k.push(Stmt::If {
        cond: Expr::compare(CompareOp::Eq, q.clone(), expr::lit_int(ScalarType::I64, 2)),
        then_block: vec![assign(Expr::arith(ArithOp::Add, acc.clone(), x))],
        else_block: vec![Stmt::If {
            cond: Expr::compare(CompareOp::Eq, q, expr::lit_int(ScalarType::I64, 0)),
            then_block: vec![assign(inner_value)],
            else_block: vec![assign(acc)],
        }],
    });
    k.store(out.at(expr::lit_u32(0)), result.get());
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    kernel
}

#[test]
fn nested_if_conversion_reaches_metal_and_ptx() {
    let kernel = chain(false, false);
    let debug = format!("{:#?}", kernel.body);
    assert!(!debug.contains("If {"), "{debug}");
    assert_eq!(debug.matches("Select {").count(), 2, "{debug}");
    let target = Target::metal();
    let mut p = ProgramBuilder::new("nested_select", &target, KernelTier::Unsafe);
    p.stage(kernel.clone(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = p.build();
    for (q, expected) in [(0, 7.0), (1, 10.0), (2, 13.0), (3, 10.0)] {
        use radix_kir_oracle::{Buffer, Memory, Value};
        let mut memory = Memory::new()
            .with_scalar("q", Value::Int(q))
            .with_scalar("acc", Value::F32(10.0))
            .with_scalar("x", Value::F32(3.0))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1));
        radix_kir_oracle::run(&program, &mut memory).unwrap();
        assert_eq!(
            memory.buffer("out").unwrap().read(0).unwrap(),
            Value::F32(expected)
        );
    }
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let mut p = ProgramBuilder::new("nested_select", &target, KernelTier::Unsafe);
        p.stage(kernel.clone(), Launch::linear(Size::lit(1), Size::lit(1)));
        let program = p.build();
        let printed = if target == Target::metal() {
            MetalPrinter.print(&program, &target).unwrap()
        } else {
            PtxPrinter::nvptx().print(&program, &target).unwrap()
        };
        let text = printed.artifact.text().unwrap();
        if target == Target::metal() {
            assert_eq!(text.matches(" ? ").count(), 2, "{text}");
            assert!(!text.contains("if ("), "{text}");
        } else {
            assert_eq!(text.matches("selp.").count(), 2, "{text}");
            assert!(!text.contains("bra "), "{text}");
        }
    }
}

#[test]
fn nested_if_conversion_keeps_unsafe_and_expensive_arms_guarded() {
    for (unsafe_arm, extra_cost) in [(true, false), (false, true)] {
        let kernel = chain(unsafe_arm, extra_cost);
        let debug = format!("{:#?}", kernel.body);
        assert!(debug.contains("If {"), "{debug}");
    }
}

#[test]
fn nested_if_conversion_checks_select_children_and_total_cost() {
    for case in 0..4 {
        let mut k = KernelBuilder::new("guarded_select");
        let q = k.scalar("q", ScalarType::I64);
        let x = k.scalar("x", ScalarType::F32);
        let input = k.buffer("input", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::F32, Access::Write);
        let result = k.declare(ScalarType::F32);
        let cond = Expr::compare(CompareOp::Eq, q, expr::lit_int(ScalarType::I64, 0));
        let mut inner = x.clone();
        if case == 0 {
            inner = Expr::arith(ArithOp::Div, x.clone(), x.clone());
        } else if case == 1 {
            inner = input.load(expr::lit_u32(0));
        } else if case == 2 {
            // The inner select is safe, but its work plus the other arm exceeds MAX_COST.
            for _ in 0..5 {
                inner = Expr::arith(ArithOp::Mul, inner, x.clone());
            }
        }
        let select_cond = if case == 3 {
            Expr::compare(CompareOp::Gt, input.load(expr::lit_u32(0)), x.clone())
        } else {
            cond.clone()
        };
        let select = expr::select(select_cond, inner, x.clone());
        let mut other = x.clone();
        if case == 2 {
            for _ in 0..3 {
                other = Expr::arith(ArithOp::Add, other, x.clone());
            }
        }
        k.push(Stmt::If {
            cond,
            then_block: vec![Stmt::Assign {
                var: result.id(),
                value: select,
            }],
            else_block: vec![Stmt::Assign {
                var: result.id(),
                value: other,
            }],
        });
        k.store(out.at(expr::lit_u32(0)), result.get());
        let mut kernel = k.finish();
        kernel.body = simplify(kernel.body, &kernel.params, None);
        let debug = format!("{:#?}", kernel.body);
        assert!(debug.contains("If {"), "case {case}: {debug}");
    }
}

#[test]
fn nested_if_conversion_flattens_three_levels() {
    let mut k = KernelBuilder::new("three_levels");
    let q = k.scalar("q", ScalarType::I64);
    let x = k.scalar("x", ScalarType::F32);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let result = k.declare(ScalarType::F32);
    let assign = |value| Stmt::Assign {
        var: result.id(),
        value,
    };
    let mut branch = vec![assign(x.clone())];
    for n in 0..3 {
        branch = vec![Stmt::If {
            cond: Expr::compare(CompareOp::Eq, q.clone(), expr::lit_int(ScalarType::I64, n)),
            then_block: vec![assign(Expr::arith(
                ArithOp::Add,
                x.clone(),
                expr::lit_f32(n as f32),
            ))],
            else_block: branch,
        }];
    }
    for stmt in branch {
        k.push(stmt);
    }
    k.store(out.at(expr::lit_u32(0)), result.get());
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let debug = format!("{:#?}", kernel.body);
    assert!(!debug.contains("If {"), "{debug}");
    assert_eq!(debug.matches("Select {").count(), 3, "{debug}");
}

#[test]
fn nested_if_conversion_hoists_branch_local_condition() {
    use radix_kir::ir::VarId;
    let mut k = KernelBuilder::new("local_condition");
    let q = k.scalar("q", ScalarType::I64);
    let acc = k.scalar("acc", ScalarType::F32);
    let x = k.scalar("x", ScalarType::F32);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let result = k.declare(ScalarType::F32);
    let inner_cond = VarId(42);
    let assign = |value| Stmt::Assign {
        var: result.id(),
        value,
    };
    k.push(Stmt::If {
        cond: Expr::compare(CompareOp::Eq, q.clone(), expr::lit_int(ScalarType::I64, 2)),
        then_block: vec![assign(Expr::arith(ArithOp::Add, acc.clone(), x.clone()))],
        else_block: vec![
            Stmt::Let {
                var: inner_cond,
                value: Expr::compare(CompareOp::Eq, q, expr::lit_int(ScalarType::I64, 0)),
            },
            Stmt::If {
                cond: Expr::Var(inner_cond),
                then_block: vec![assign(Expr::arith(ArithOp::Sub, acc.clone(), x))],
                else_block: vec![assign(acc)],
            },
        ],
    });
    k.store(out.at(expr::lit_u32(0)), result.get());
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let debug = format!("{:#?}", kernel.body);
    assert!(!debug.contains("If {"), "{debug}");
    assert_eq!(debug.matches("Select {").count(), 2, "{debug}");
}

#[test]
fn nested_if_conversion_flattens_scale_decode_special_values() {
    let mut k = KernelBuilder::new("scale_decode");
    let e = k.scalar("e", ScalarType::U32);
    let normal = k.scalar("normal", ScalarType::F32);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let result = k.declare(ScalarType::F32);
    let assign = |value| Stmt::Assign {
        var: result.id(),
        value,
    };
    k.push(Stmt::If {
        cond: Expr::compare(CompareOp::Eq, e.clone(), expr::lit_u32(255)),
        then_block: vec![assign(expr::lit_f32(f32::NAN))],
        else_block: vec![Stmt::If {
            cond: Expr::compare(CompareOp::Eq, e, expr::lit_u32(0)),
            then_block: vec![assign(expr::lit_f32(f32::from_bits(0x00400000)))],
            else_block: vec![assign(normal)],
        }],
    });
    k.store(out.at(expr::lit_u32(0)), result.get());
    let mut kernel = k.finish();
    kernel.body = simplify(kernel.body, &kernel.params, None);
    let debug = format!("{:#?}", kernel.body);
    assert!(!debug.contains("If {"), "{debug}");
    assert_eq!(debug.matches("Select {").count(), 2, "{debug}");
}
