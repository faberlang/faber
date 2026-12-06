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
    for barrier in [
        store,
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
