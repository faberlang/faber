//! Exercise the vectorization pass and compare execution with scalar KIR.
use super::*;
use radix_kir::param::Access;
use radix_kir::program::KernelDomain;
use radix_kir::{Kernel, KernelTier, Launch, Program, Size, Target};
use radix_kir_oracle::{Buffer, Memory, Value};

fn var(n: u32) -> Expr {
    Expr::Var(VarId(n))
}
fn lit(n: i128) -> Expr {
    expr::lit_int(ScalarType::I64, n)
}
fn params(align: AlignFact) -> Vec<Param> {
    vec![
        Param::Buffer {
            name: "src".into(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align,
        },
        Param::buffer("out", ScalarType::F32, Access::Write),
    ]
}
fn fixture(count: u32) -> (Block, ReadFacts) {
    let mut body = vec![];
    let mut facts = ReadFacts::default();
    // All index calculations dominate the reads; the loop-carried word
    // offset has the packed-word form 4 * word.
    body.push(Stmt::Let {
        var: VarId(1),
        value: expr::mul(lit(0), lit(4)),
    });
    for i in 0..count {
        body.push(Stmt::Let {
            var: VarId(10 + i),
            value: expr::add(var(1), lit(i as i128)),
        });
        facts.record("src", &var(10 + i), true);
    }
    for i in 0..count {
        body.push(Stmt::Let {
            var: VarId(100 + i),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "src".into(),
                    index: Box::new(var(10 + i)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        });
    }
    for i in 0..count {
        body.push(Stmt::Store {
            target: Place::Buffer {
                param: "out".into(),
                index: Box::new(lit(i as i128)),
            },
            value: var(100 + i),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        });
    }
    (body, facts)
}
fn wide(body: &Block) -> Vec<AlignFact> {
    let mut result = vec![];
    radix_kir::for_each_expr_in_block(body, &mut |e| {
        if let Expr::Load {
            width: AccessWidth::W4,
            align,
            ..
        } = e
        {
            result.push(*align)
        }
    });
    result
}
fn run(body: Block, n: usize) -> Vec<u8> {
    let params = params(AlignFact::Bytes(16));
    let kernel = Kernel {
        signature: params.clone(),
        params,
        domain: KernelDomain::Cooperative,
        name: "slp".into(),
        shared: vec![],
        private: vec![],
        body,
        assumptions: vec![],
    };
    let mut builder =
        radix_kir::build::ProgramBuilder::new("slp", &Target::metal(), KernelTier::Default);
    builder.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    let program: Program = builder.build();
    let mut src = Buffer::zeroed(ScalarType::F32, n);
    for i in 0..n {
        src.write(
            i as i128,
            &Value::F32(i as f32 * 1.25 - 3.0),
            StorePolicy::Plain,
        )
        .unwrap();
    }
    let mut memory = Memory::new()
        .with_buffer("src", src)
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, n));
    radix_kir_oracle::run(&program, &mut memory).unwrap();
    memory.buffers["out"].bytes().to_vec()
}
#[test]
fn slp_coalesces_four_and_sixteen_preserving_lanes() {
    for count in [4, 16] {
        let (body, facts) = fixture(count);
        let result = vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16)));
        assert_eq!(
            wide(&result),
            vec![AlignFact::Bytes(16); count as usize / 4]
        );
        assert_eq!(run(body, count as usize), run(result, count as usize));
    }
}
#[test]
fn slp_refuses_unproven_bounds_and_alignment() {
    let (body, mut facts) = fixture(4);
    let unaligned = vectorize(body.clone(), &facts, &params(AlignFact::Element));
    assert_eq!(unaligned, body);
    assert_eq!(run(body.clone(), 4), run(unaligned, 4));
    facts.record("src", &var(12), false);
    let unproven = vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16)));
    assert_eq!(unproven, body);
    assert_eq!(run(body.clone(), 4), run(unproven, 4));
    let (mut body, facts) = fixture(4);
    if let Stmt::Let { value, .. } = &mut body[0] {
        *value = lit(1);
    }
    assert_eq!(
        vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16))),
        body
    );
}
#[test]
fn slp_refuses_intervening_store_and_control_flow() {
    let (body, facts) = fixture(4);
    let first_load = 5;
    let store = Stmt::Store {
        target: Place::Buffer {
            param: "src".into(),
            index: Box::new(lit(2)),
        },
        value: Expr::f32(42.0),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: AlignFact::Element,
    };
    let alias_store = Stmt::Store {
        target: Place::Buffer {
            param: "out".into(),
            index: Box::new(lit(2)),
        },
        value: Expr::f32(42.0),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: AlignFact::Element,
    };
    for barrier in [
        store,
        alias_store,
        Stmt::If {
            cond: expr::eq(lit(1), lit(1)),
            then_block: vec![Stmt::Return],
            else_block: vec![],
        },
    ] {
        let mut input = body.clone();
        input.insert(first_load + 2, barrier);
        let result = vectorize(input.clone(), &facts, &params(AlignFact::Bytes(16)));
        assert!(wide(&result).is_empty());
        assert_eq!(run(input, 4), run(result, 4));
    }
}

#[test]
fn slp_coalesces_interleaved_wrapping_index_calculations() {
    for count in [4, 16] {
        for wrapping in [false, true] {
            let (mut body, facts) = fixture(count);
            let defs: Vec<_> = body.drain(1..1 + count as usize).collect();
            for (i, def) in defs.into_iter().enumerate() {
                let Stmt::Let { var, .. } = def else {
                    panic!("expected index definition")
                };
                let index = if wrapping {
                    expr::wrap_add(Expr::Var(VarId(1)), lit(i as i128))
                } else {
                    expr::add(Expr::Var(VarId(1)), lit(i as i128))
                };
                body.insert(1 + i * 2, Stmt::Let { var, value: index });
            }
            let result = vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16)));
            assert_eq!(
                wide(&result),
                vec![AlignFact::Bytes(16); count as usize / 4]
            );
            assert_eq!(run(body, count as usize), run(result, count as usize));
        }
    }
}

#[test]
fn slp_does_not_cross_exact_arithmetic_or_a_changed_base() {
    let (body, facts) = fixture(4);
    let mut exact = body.clone();
    exact.insert(
        7,
        Stmt::Let {
            var: VarId(200),
            value: expr::add(lit(i128::MAX), lit(1)),
        },
    );
    assert!(wide(&vectorize(exact, &facts, &params(AlignFact::Bytes(16)))).is_empty());
    let mut changed = body.clone();
    changed.insert(
        7,
        Stmt::Assign {
            var: VarId(1),
            value: lit(4),
        },
    );
    // The indices were already computed, so this write does not change them;
    // use an interleaved index derived from that changed base instead.
    changed[4] = Stmt::Let {
        var: VarId(13),
        value: lit(3),
    };
    changed.insert(
        8,
        Stmt::Assign {
            var: VarId(13),
            value: expr::wrap_add(var(1), lit(3)),
        },
    );
    assert!(wide(&vectorize(changed, &facts, &params(AlignFact::Bytes(16)))).is_empty());
}

#[test]
fn slp_accepts_a_proven_aligned_access_without_a_base_fact() {
    let (mut body, facts) = fixture(4);
    if let Stmt::Let {
        value: Expr::Load { align, .. },
        ..
    } = &mut body[5]
    {
        *align = AlignFact::Bytes(16);
    } else {
        panic!("expected scalar load");
    }
    let result = vectorize(body.clone(), &facts, &params(AlignFact::Element));
    assert_eq!(wide(&result), vec![AlignFact::Bytes(16)]);
    assert_eq!(run(body, 4), run(result, 4));
}

#[test]
fn slp_nested_packed_words_and_interleaved_alu() {
    use radix_kir::printer::Printer;
    for scalar in [ScalarType::U32, ScalarType::F32] {
        let (mut body, facts) = fixture(4);
        // row*512 + (word*4 + lane), with both terms aligned.
        body[0] = Stmt::Let {
            var: VarId(1),
            value: expr::mul(lit(0), lit(4)),
        };
        for i in 0..4 {
            body[1 + i] = Stmt::Let {
                var: VarId(10 + i as u32),
                value: expr::add(
                    expr::mul(lit(0), lit(512)),
                    expr::add(var(1), lit(i as i128)),
                ),
            };
        }
        // A fused operation and bit manipulation between the loads may use an
        // earlier load, but do not affect the later addresses or memory.
        body.insert(
            7,
            Stmt::Let {
                var: VarId(200),
                value: Expr::Arith(
                    ArithOp::BitAnd,
                    Box::new(if scalar == ScalarType::U32 {
                        var(100)
                    } else {
                        lit(7)
                    }),
                    Box::new(if scalar == ScalarType::U32 {
                        expr::lit_int(ScalarType::U32, 3)
                    } else {
                        lit(3)
                    }),
                ),
            },
        );
        body.insert(
            9,
            Stmt::Let {
                var: VarId(201),
                value: Expr::Fma(
                    Box::new(if scalar == ScalarType::F32 {
                        var(100)
                    } else {
                        Expr::f32(2.0)
                    }),
                    Box::new(Expr::f32(3.0)),
                    Box::new(Expr::f32(4.0)),
                ),
            },
        );
        if scalar == ScalarType::F32 {
            body.insert(
                10,
                Stmt::Let {
                    var: VarId(202),
                    value: expr::mul(var(100), Expr::f32(2.0)),
                },
            );
        }
        body.insert(
            10,
            Stmt::Let {
                var: VarId(203),
                value: Expr::Arith(
                    ArithOp::Shr,
                    Box::new(if scalar == ScalarType::U32 {
                        var(100)
                    } else {
                        lit(128)
                    }),
                    Box::new(lit(1)),
                ),
            },
        );
        for stmt in &mut body {
            if let Stmt::Store {
                target: Place::Buffer { index, .. },
                value,
                ..
            } = stmt
            {
                if **index == lit(0) {
                    *value = var(if scalar == ScalarType::F32 { 201 } else { 200 });
                }
                if **index == lit(1) {
                    *value = var(if scalar == ScalarType::F32 { 202 } else { 203 });
                }
            }
        }
        let ps = vec![
            Param::Buffer {
                name: "src".into(),
                elem: ElemType::Value(Type::Scalar(scalar)),
                access: Access::ReadWrite,
                align: AlignFact::Bytes(16),
            },
            Param::buffer("out", scalar, Access::Write),
        ];
        let result = vectorize(body.clone(), &facts, &ps);
        assert_eq!(wide(&result), vec![AlignFact::Bytes(16)], "{scalar:?}");
        let mut unproven = ReadFacts::default();
        for i in 0..3 {
            unproven.record("src", &var(10 + i), true);
        }
        assert!(wide(&vectorize(body.clone(), &unproven, &ps)).is_empty());
        let mut unaligned = ps.clone();
        if let Param::Buffer { align, .. } = &mut unaligned[0] {
            *align = AlignFact::Element;
        }
        assert!(wide(&vectorize(body.clone(), &facts, &unaligned)).is_empty());
        let program = |body, target: &Target| {
            let kernel = Kernel {
                signature: ps.clone(),
                params: ps.clone(),
                domain: KernelDomain::Cooperative,
                name: "slp".into(),
                shared: vec![],
                private: vec![],
                body,
                assumptions: vec![],
            };
            let mut builder =
                radix_kir::build::ProgramBuilder::new("slp", target, KernelTier::Default);
            builder.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
            builder.build()
        };
        let execute = |body| {
            let mut src = Buffer::zeroed(scalar, 4);
            for i in 0..4 {
                let value = if scalar == ScalarType::F32 {
                    Value::F32(i as f32 + 0.25)
                } else {
                    Value::Int((i * 17) as i128)
                };
                src.write(i as i128, &value, StorePolicy::Plain).unwrap();
            }
            let mut memory = Memory::new()
                .with_buffer("src", src)
                .with_buffer("out", Buffer::zeroed(scalar, 4));
            radix_kir_oracle::run(&program(body, &Target::metal()), &mut memory).unwrap();
            memory.buffers["out"].bytes().to_vec()
        };
        assert_eq!(execute(body), execute(result.clone()));
        radix_kir::validate(&program(result.clone(), &Target::metal()), &Target::metal()).unwrap();
        let printed = radix_kir_msl::kir::MetalPrinter
            .print(&program(result.clone(), &Target::metal()), &Target::metal())
            .unwrap();
        let text = printed.artifact.text().unwrap();
        let vector = if scalar == ScalarType::U32 {
            "uint4"
        } else {
            "float4"
        };
        assert!(
            text.contains(&format!("device const packed_{vector}*")),
            "{text}"
        );
        let ptx = radix_kir_ptx::PtxPrinter
            .print(
                &program(result, &Target::nvptx_sm80()),
                &Target::nvptx_sm80(),
            )
            .unwrap();
        let text = ptx.artifact.text().unwrap();
        let vector = if scalar == ScalarType::U32 {
            "ld.global.v4.u32"
        } else {
            "ld.global.v4.f32"
        };
        assert!(text.contains(vector), "{text}");
    }
}

#[test]
fn slp_nested_rejects_mixed_arithmetic_and_faulting_alu() {
    let (mut body, facts) = fixture(4);
    for i in 0..4 {
        body[1 + i] = Stmt::Let {
            var: VarId(10 + i as u32),
            value: expr::add(
                expr::mul(lit(0), lit(512)),
                expr::wrap_add(var(1), lit(i as i128)),
            ),
        };
    }
    assert!(wide(&vectorize(body, &facts, &params(AlignFact::Bytes(16)))).is_empty());
    let (mut mixed, facts) = fixture(4);
    mixed[1] = Stmt::Let {
        var: VarId(10),
        value: expr::wrap_add(var(1), lit(0)),
    };
    assert!(wide(&vectorize(mixed, &facts, &params(AlignFact::Bytes(16)))).is_empty());
    let (mut body, facts) = fixture(4);
    body.insert(
        7,
        Stmt::Let {
            var: VarId(200),
            value: Expr::Arith(ArithOp::Shr, Box::new(lit(1)), Box::new(lit(-1))),
        },
    );
    assert!(wide(&vectorize(body, &facts, &params(AlignFact::Bytes(16)))).is_empty());
    let (mut body, facts) = fixture(4);
    body.insert(
        0,
        Stmt::Let {
            var: VarId(210),
            value: expr::add(
                expr::lit_int(ScalarType::U32, u32::MAX as i128),
                expr::lit_int(ScalarType::U32, 1),
            ),
        },
    );
    body.insert(
        8,
        Stmt::Let {
            var: VarId(211),
            value: Expr::Bitcast {
                value: Box::new(var(210)),
                to: ScalarType::F32,
            },
        },
    );
    assert!(wide(&vectorize(body, &facts, &params(AlignFact::Bytes(16)))).is_empty());
}

#[test]
fn slp_crosses_only_proven_lookup_reads() {
    let (mut body, mut facts) = fixture(4);
    body.insert(
        0,
        Stmt::Let {
            var: VarId(210),
            value: lit(0),
        },
    );
    body.insert(
        7,
        Stmt::Let {
            var: VarId(211),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "lut".into(),
                    index: Box::new(var(210)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        },
    );
    let mut ps = params(AlignFact::Bytes(16));
    ps.push(Param::buffer("lut", ScalarType::U8, Access::Read));
    assert!(wide(&vectorize(body.clone(), &facts, &ps)).is_empty());
    facts.record("lut", &var(210), true);
    assert_eq!(
        wide(&vectorize(body, &facts, &ps)),
        vec![AlignFact::Bytes(16)]
    );
}

#[test]
fn slp_coalesces_nested_indices_computed_between_reads() {
    let (mut body, facts) = fixture(4);
    body.drain(1..5);
    body[0] = Stmt::Let {
        var: VarId(1),
        value: expr::mul(lit(1), lit(4)),
    };
    body.insert(
        1,
        Stmt::Let {
            var: VarId(2),
            value: expr::mul(lit(1), lit(512)),
        },
    );
    for i in 0..4 {
        let pos = 2 + i * 3;
        body.insert(
            pos,
            Stmt::Let {
                var: VarId(20 + i as u32),
                value: expr::add(var(1), lit(i as i128)),
            },
        );
        body.insert(
            pos + 1,
            Stmt::Let {
                var: VarId(10 + i as u32),
                value: expr::add(var(2), var(20 + i as u32)),
            },
        );
    }
    let result = vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16)));
    assert_eq!(wide(&result), vec![AlignFact::Bytes(16)]);
    assert_eq!(run(body, 520), run(result, 520));
}

#[test]
fn slp_does_not_speculate_indices_depending_on_a_load() {
    let (mut body, facts) = fixture(4);
    // The third address is not available until the first word is read.
    body.remove(3);
    body.insert(
        6,
        Stmt::Let {
            var: VarId(12),
            value: expr::convert(var(100), ScalarType::I64),
        },
    );
    let mut ps = params(AlignFact::Bytes(16));
    for param in &mut ps {
        if let Param::Buffer { elem, .. } = param {
            *elem = ElemType::Value(Type::Scalar(ScalarType::U32));
        }
    }
    assert!(wide(&vectorize(body, &facts, &ps)).is_empty());
}

#[test]
fn slp_coalesces_across_bounded_swar_and_loop_outer_aligned_base() {
    use radix_kir::ir::{Rounding, UnaryOp};
    let mut facts = ReadFacts::default();
    let acc = VarId(1);
    let outer = VarId(2);
    let inner_base = VarId(3);
    let mut loop_body = vec![Stmt::Let {
        var: inner_base,
        value: expr::add(var(2), expr::mul(lit(0), lit(16))),
    }];
    for i in 0..4u32 {
        let idx = VarId(10 + i);
        loop_body.push(Stmt::Let {
            var: idx,
            value: if i == 0 {
                var(3)
            } else {
                expr::add(var(3), lit(i128::from(i)))
            },
        });
        facts.record("src", &var(10 + i), true);
    }
    for i in 0..4u32 {
        let base = 100 + i * 10;
        loop_body.push(Stmt::Let {
            var: VarId(base),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "src".into(),
                    index: Box::new(var(10 + i)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        });
        loop_body.push(Stmt::Let {
            var: VarId(base + 1),
            value: Expr::Arith(
                ArithOp::BitAnd,
                Box::new(lit(0x00ff_00ff)),
                Box::new(lit(0x00ff_00ff)),
            ),
        });
        loop_body.push(Stmt::Let {
            var: VarId(base + 2),
            value: expr::add(var(base + 1), lit(1_258_291_200)),
        });
        loop_body.push(Stmt::Let {
            var: VarId(base + 3),
            value: Expr::Bitcast {
                value: Box::new(Expr::Convert {
                    value: Box::new(var(base + 2)),
                    to: ScalarType::U32,
                    policy: StorePolicy::Plain,
                    rounding: Rounding::NearestEven,
                }),
                to: ScalarType::F32,
            },
        });
        loop_body.push(Stmt::Let {
            var: VarId(base + 4),
            value: Expr::Unary(UnaryOp::Neg, Box::new(expr::lit_f32(1.0))),
        });
        loop_body.push(Stmt::Assign {
            var: acc,
            value: expr::add(
                var(1),
                expr::mul(var(base), expr::add(var(base + 3), var(base + 4))),
            ),
        });
    }
    loop_body.push(Stmt::Break);
    let body = vec![
        Stmt::Var {
            var: acc,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: acc,
            value: expr::lit_f32(0.0),
        },
        Stmt::Let {
            var: outer,
            value: expr::mul(
                Expr::Arith(
                    ArithOp::BitAnd,
                    Box::new(Expr::ThreadId(radix_kir::ir::Axis::X)),
                    Box::new(lit(15)),
                ),
                lit(1024),
            ),
        },
        Stmt::Loop { body: loop_body },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".into(),
                index: Box::new(lit(0)),
            },
            value: var(1),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        },
    ];
    let result = vectorize(body.clone(), &facts, &params(AlignFact::Bytes(16)));
    assert_eq!(wide(&result), vec![AlignFact::Bytes(16)]);

    // Reassigning `outer` inside the loop must drop its outer multiple-of-4 proof.
    let mut mutated_body = body;
    if let Stmt::Loop { body } = &mut mutated_body[3] {
        body.push(Stmt::Assign {
            var: outer,
            value: lit(1),
        });
    }
    assert!(
        wide(&vectorize(
            mutated_body,
            &facts,
            &params(AlignFact::Bytes(16))
        ))
        .is_empty()
    );

    // Mutating an outer aligned variable inside a `Stmt::For` must invalidate
    // its alignment proof for reads that follow the loop.
    let mut for_facts = ReadFacts::default();
    let idx_base = VarId(50);
    let mut after_for = vec![
        Stmt::Var {
            var: idx_base,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: idx_base,
            value: expr::mul(lit(1), lit(4)),
        },
        Stmt::For {
            var: VarId(51),
            from: lit(0),
            to: lit(1),
            step: radix_kir::Size::lit(1),
            body: vec![Stmt::Assign {
                var: idx_base,
                value: lit(1),
            }],
            law: None,
        },
    ];
    for i in 0..4u32 {
        let idx = VarId(60 + i);
        after_for.push(Stmt::Let {
            var: idx,
            value: if i == 0 {
                var(50)
            } else {
                expr::add(var(50), lit(i128::from(i)))
            },
        });
        for_facts.record("src", &var(60 + i), true);
        after_for.push(Stmt::Let {
            var: VarId(70 + i),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "src".into(),
                    index: Box::new(var(60 + i)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        });
    }
    assert!(
        wide(&vectorize(
            after_for,
            &for_facts,
            &params(AlignFact::Bytes(16))
        ))
        .is_empty()
    );

    // Wrapping conversions must not propagate multiple-of-4 alignment.
    let mut wrap_facts = ReadFacts::default();
    let wrap_base = VarId(80);
    let mut wrap_body = vec![Stmt::Let {
        var: wrap_base,
        value: Expr::Convert {
            value: Box::new(expr::mul(Expr::ThreadId(radix_kir::ir::Axis::X), lit(4))),
            to: ScalarType::U32,
            policy: StorePolicy::Wrapping,
            rounding: Rounding::NearestEven,
        },
    }];
    for i in 0..4u32 {
        let idx = VarId(90 + i);
        wrap_body.push(Stmt::Let {
            var: idx,
            value: if i == 0 {
                var(80)
            } else {
                expr::add(var(80), lit(i128::from(i)))
            },
        });
        wrap_facts.record("src", &var(90 + i), true);
        wrap_body.push(Stmt::Let {
            var: VarId(100 + i),
            value: Expr::Load {
                from: Place::Buffer {
                    param: "src".into(),
                    index: Box::new(var(90 + i)),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            },
        });
    }
    assert!(
        wide(&vectorize(
            wrap_body,
            &wrap_facts,
            &params(AlignFact::Bytes(16))
        ))
        .is_empty()
    );
}

#[test]
fn slp_spanned_slab_loads_coalesce_only_for_proven_zero_origins() {
    use super::vectorize_with_zero_slab_origins;
    use std::collections::HashSet;

    let slab_origin_i64 = || Expr::Convert {
        value: Box::new(Expr::Extract {
            vector: Box::new(Expr::SlabOriginOf("src".into())),
            lane: 0,
        }),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    let build = |mix_unshifted: bool| {
        let mut facts = ReadFacts::default();
        let mut body = vec![Stmt::Let {
            var: VarId(1),
            value: expr::mul(expr::convert(expr::thread_x(), ScalarType::I64), lit(4)),
        }];
        for i in 0..4u32 {
            let idx = VarId(10 + i);
            body.push(Stmt::Let {
                var: idx,
                value: if i == 0 {
                    var(1)
                } else {
                    expr::add(var(1), lit(i128::from(i)))
                },
            });
            facts.record("src", &var(10 + i), true);
            let load_idx = if mix_unshifted && i == 2 {
                var(10 + i)
            } else {
                Expr::arith(ArithOp::WrapSub, var(10 + i), slab_origin_i64())
            };
            body.push(Stmt::Let {
                var: VarId(20 + i),
                value: Expr::Load {
                    from: Place::Buffer {
                        param: "src".into(),
                        index: Box::new(load_idx),
                    },
                    width: AccessWidth::W1,
                    align: AlignFact::Element,
                },
            });
        }
        (body, facts)
    };

    let (body, facts) = build(false);
    let zero_origins = HashSet::from(["src".to_owned()]);
    let coalesced = vectorize_with_zero_slab_origins(
        body.clone(),
        &facts,
        &params(AlignFact::Bytes(16)),
        &zero_origins,
    );
    let wides = wide(&coalesced);
    assert_eq!(wides, vec![AlignFact::Bytes(16)], "{coalesced:#?}");
    assert!(
        coalesced.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                value: Expr::Load {
                    from: Place::Buffer { index, .. },
                    width: AccessWidth::W4,
                    align: AlignFact::Bytes(16),
                },
                ..
            } if matches!(index.as_ref(), Expr::Arith(ArithOp::WrapSub, _, _))
        )),
        "{coalesced:#?}"
    );

    // Negative 1: without a proven zero origin, WrapSub slab loads must not claim 16-byte alignment.
    let unaligned_origin = vectorize_with_zero_slab_origins(
        body,
        &facts,
        &params(AlignFact::Bytes(16)),
        &HashSet::new(),
    );
    assert!(wide(&unaligned_origin).is_empty(), "{unaligned_origin:#?}");

    // Negative 2: never group slab-shifted and unshifted reads of the same buffer together.
    let (mixed_body, mixed_facts) = build(true);
    let mixed = vectorize_with_zero_slab_origins(
        mixed_body,
        &mixed_facts,
        &params(AlignFact::Bytes(16)),
        &zero_origins,
    );
    assert!(wide(&mixed).is_empty(), "{mixed:#?}");
}
