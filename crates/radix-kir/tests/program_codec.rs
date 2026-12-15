use crate::common::{kernel_mut, program};
use radix_kir::ir::{Constant, Expr, Stmt};
use radix_kir::program::{PrivateArray, StageWork};
use radix_kir::program_codec::{decode_program, encode_program};
use radix_kir::{ScalarType, Size, Target, Type, VarId};

#[test]
fn program_codec_roundtrip_literal_bits_and_lut() {
    let target = Target::cranelift();
    let mut p = program(
        &target,
        vec![],
        vec![Stmt::Let {
            var: VarId(0),
            value: Expr::Const(Constant::Int {
                ty: ScalarType::I64,
                value: i64::MIN as i128,
            }),
        }],
    );
    let kernel = kernel_mut(&mut p.stages[0]);
    let bits = [
        0x8000_0000_0000_0000,
        0x7ff8_0000_0000_1234,
        0x7ff0_0000_0000_0000,
    ];
    kernel.private.push(PrivateArray {
        name: "lut".into(),
        elem: Type::Scalar(ScalarType::F64),
        len: Size::lit(3),
        max_len: None,
        init: Some(
            bits.into_iter()
                .map(|bits| Constant::Float {
                    ty: ScalarType::F64,
                    value: f64::from_bits(bits),
                })
                .collect(),
        ),
    });
    let text = encode_program(&p, &target).unwrap();
    let (decoded, decoded_target) = decode_program(&text).unwrap();
    assert_eq!(target, decoded_target);
    assert_eq!(text, encode_program(&decoded, &target).unwrap());
    let StageWork::Kernel(kernel) = &decoded.stages[0].work else {
        panic!()
    };
    let actual: Vec<_> = kernel.private[0]
        .init
        .as_ref()
        .unwrap()
        .iter()
        .map(|c| match c {
            Constant::Float { value, .. } => value.to_bits(),
            _ => panic!(),
        })
        .collect();
    assert_eq!(actual, bits);
    assert!(
        matches!(kernel.body[0], Stmt::Let { value: Expr::Const(Constant::Int { value, .. }), .. } if value == i64::MIN as i128)
    );
}

#[test]
fn program_codec_rejects_invalid_structure_and_syntax() {
    let target = Target::metal();
    let p = program(&target, vec![], vec![]);
    let text = encode_program(&p, &target).unwrap();
    assert!(decode_program(&format!("{text} garbage")).is_err());
    let duplicate = text.replace(
        "(\"schema\" (number 1))",
        "(\"schema\" (number 1)) (\"schema\" (number 1))",
    );
    assert_ne!(duplicate, text);
    assert!(decode_program(&duplicate).is_err());
    let mut bad = p.clone();
    kernel_mut(&mut bad.stages[0])
        .signature
        .push(radix_kir::Param::Scalar {
            name: "x".into(),
            ty: ScalarType::U32.into(),
        });
    assert!(encode_program(&bad, &target).is_err());
    let mut bad = p;
    bad.stages.clear();
    assert!(encode_program(&bad, &target).is_err());
    let wrong = text.replace("(\"schema\" (number 1))", "(\"schema\" (number 2))");
    assert_ne!(wrong, text);
    assert!(decode_program(&wrong).is_err());
}

fn assert_roundtrip(p: &radix_kir::Program, target: &Target) {
    let text = encode_program(p, target).unwrap();
    let (decoded, got_target) = decode_program(&text).unwrap();
    assert_eq!(decoded, *p);
    assert_eq!(got_target, *target);
    assert_eq!(encode_program(&decoded, &got_target).unwrap(), text);
}

#[test]
fn program_codec_roundtrip_stages_lane_fold_tile_scan_and_traps() {
    use crate::common::{buf, io_params, load_f32, softmax, store_f32, thread_x, v, var};
    use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
    use radix_kir::fold::{Domain, FoldScope, SlotOrder};
    use radix_kir::fragment::{FragShape, FragmentSpec};
    use radix_kir::ir::{DecimalOp, MathFn, StorePolicy};
    use radix_kir::param::Access;
    use radix_kir::program::{ClassPredicate, KernelDomain, StageSpan};
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    use radix_kir::types::AccessWidth;
    use radix_kir::{KernelTier, Launch, Param, ScratchInit};

    let target = Target::metal();
    let mut lane = program(
        &target,
        io_params(),
        vec![store_f32("out", thread_x(), Expr::f32(1.0))],
    );
    kernel_mut(&mut lane.stages[0]).domain = KernelDomain::Lane;
    assert_roundtrip(&lane, &target);
    let mut folded = softmax(&target, FoldScope::Workgroup);
    folded.name = "softmax \"α\"\n".into();
    folded.extent_map = radix_kir::ExtentMap::default()
        .identity("in", 0)
        .remapped(("in", 1), ("in", 0));
    folded.selection = Some(ClassPredicate::Compare {
        lhs: Size::extent("in", 1),
        op: radix_kir::ir::CompareOp::Gt,
        rhs: Size::lit(0),
    });
    kernel_mut(&mut folded.stages[0])
        .assumptions
        .push(Expr::compare(
            radix_kir::ir::CompareOp::Gt,
            expr::extent_of("in", 1),
            Expr::u32(0),
        ));
    assert_roundtrip(&folded, &target);

    let mut k = KernelBuilder::new("tile");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let fa = k.frag_load(spec, a.at(expr::lit_u32(0)), expr::lit_u32(8), false);
    let fb = k.frag_load(spec, b.at(expr::lit_u32(0)), expr::lit_u32(8), true);
    let acc = k.frag_fill(spec, expr::lit_f32(0.0));
    k.tile_mma(spec, fa, fb, acc);
    k.frag_store(acc, out.at(expr::lit_u32(0)), expr::lit_u32(8));
    let mut p = ProgramBuilder::new("tile", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    assert_roundtrip(&p.build(), &target);

    let scan = Stmt::Scan(Scan {
        op: ScanOp::Sum,
        total: ScanTotal::Inclusive,
        domain: Domain {
            count: Size::lit(4),
            index: v(1),
            elem: Box::new(load_f32("in", var(1))),
        },
        order: ScanOrder::TwoLevel {
            block: Size::lit(4),
            group: Size::lit(2),
            carry_order: SlotOrder::Ascending,
        },
        output: buf("out", var(1)),
    });
    let mut staged = program(&target, io_params(), vec![scan]);
    let second = program(
        &target,
        io_params(),
        vec![Stmt::Let {
            var: v(0),
            value: Expr::math(MathFn::Sqrt, vec![Expr::f32(4.0)]),
        }],
    );
    staged.stages.push(second.stages[0].clone());
    staged.stages[1].span = StageSpan::Replicate;
    staged.selection = Some(ClassPredicate::Always);
    staged.scratch.push(radix_kir::Scratch {
        name: "tmp".into(),
        elem: ScalarType::U32.into(),
        len: Size::lit(9),
        init: ScratchInit::Zero,
    });
    assert_roundtrip(&staged, &target);

    let mut params = io_params();
    params.push(Param::buffer("narrow", ScalarType::U8, Access::Write));
    let trap = Stmt::Store {
        target: buf("narrow", thread_x()),
        value: thread_x(),
        width: AccessWidth::W1,
        policy: StorePolicy::Trapping,
        align: radix_kir::AlignFact::Element,
    };
    assert_roundtrip(
        &program(&target, params, vec![Stmt::Barrier, trap]),
        &target,
    );

    let decimal = Expr::Decimal {
        op: DecimalOp::FromInt,
        args: vec![expr::lit_int(ScalarType::I64, 42)],
    };
    assert_roundtrip(
        &program(
            &Target::cranelift(),
            vec![],
            vec![Stmt::Let {
                var: v(0),
                value: decimal,
            }],
        ),
        &Target::cranelift(),
    );
}

#[test]
fn program_codec_roundtrip_large_integer_and_ranged_policy() {
    use crate::common::{buf, v};
    use radix_kir::Param;
    use radix_kir::ir::{RangeStorePolicy, StorePolicy};
    use radix_kir::param::Access;
    use radix_kir::types::AccessWidth;
    let target = Target::cranelift();
    let p = program(
        &target,
        vec![Param::buffer("out", ScalarType::U64, Access::Write)],
        vec![
            Stmt::Store {
                target: buf("out", Expr::u32(0)),
                value: Expr::Const(Constant::Int {
                    ty: ScalarType::U64,
                    value: i128::from(u64::MAX),
                }),
                width: AccessWidth::W1,
                policy: StorePolicy::Ranged {
                    policy: RangeStorePolicy::Saturating,
                    lo: i128::MIN,
                    hi: i128::MAX,
                },
                align: radix_kir::AlignFact::Element,
            },
            Stmt::Let {
                var: v(1),
                value: Expr::Const(Constant::Int {
                    ty: ScalarType::I64,
                    value: i128::from(i64::MIN),
                }),
            },
        ],
    );
    assert_roundtrip(&p, &target);
}

#[test]
fn program_codec_roundtrip_routine_stage() {
    use radix_kir::build::ProgramBuilder;
    use radix_kir::param::Access;
    use radix_kir::program::{RoutineCall, RoutineOp};
    use radix_kir::target::accelerate_routines;
    use radix_kir::{KernelTier, Launch, Param};
    let mut target = Target::cranelift();
    target.routines = accelerate_routines();
    let call = RoutineCall {
        name: "gemm_f32".into(),
        params: vec![
            Param::buffer("a", ScalarType::F32, Access::Read),
            Param::buffer("b", ScalarType::F32, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "a".into(),
            right: "b".into(),
            out: "out".into(),
            m: Size::lit(3),
            k: Size::lit(4),
            n: Size::lit(5),
        },
    };
    let mut builder = ProgramBuilder::new("gemm", &target, KernelTier::Default);
    builder.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    assert_roundtrip(&builder.build(), &target);
}

#[test]
fn program_codec_roundtrip_deep_expressions() {
    use radix_kir::ir::UnaryOp;
    let target = Target::cranelift();
    let mut expr = Expr::u32(1);
    for _ in 0..75 {
        expr = Expr::Unary(UnaryOp::BitNot, Box::new(expr));
    }
    let p = program(
        &target,
        vec![],
        vec![Stmt::Let {
            var: VarId(0),
            value: expr,
        }],
    );
    assert_roundtrip(&p, &target);
}

#[test]
fn program_codec_collection_roundtrip_and_refusals() {
    use radix_kir::program_codec::{decode_programs, encode_programs};
    let metal = Target::metal();
    let cpu = Target::cranelift();
    let programs = vec![
        (program(&metal, vec![], vec![]), metal),
        (program(&cpu, vec![], vec![]), cpu),
    ];
    let text = encode_programs(&programs).unwrap();
    assert_eq!(decode_programs(&text).unwrap(), programs);
    assert_eq!(
        encode_programs(&decode_programs(&text).unwrap()).unwrap(),
        text
    );
    assert!(decode_program(&text).is_err());
    assert!(decode_programs(&format!("{text} trailing")).is_err());
    assert!(decode_programs("(kir-programs)").is_err());
    assert!(encode_programs(&[]).is_err());
    assert!(decode_programs(&text.replace("(number 1)", "(number 2)")).is_err());
}
