use crate::lower::lower;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_llvm::LlvmPrinter;

fn lane_add() -> Program {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("k");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let z = k.buffer("z", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::F32, Access::Write);
    k.store(
        y.at(expr::thread_x()),
        expr::add(x.load(expr::thread_x()), z.load(expr::thread_x())),
    );
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

#[test]
fn lane_add_verified_golden() {
    let target = Target::amdgcn_gfx942();
    let program = lane_add();
    let (plans, module) = lower(&program, &target).unwrap();
    radix_amd::verify::verify(&module).unwrap();
    assert_eq!(
        plans[0].printed_stage(),
        LlvmPrinter::amdgcn_gfx942()
            .print(&program, &target)
            .unwrap()
            .stages[0]
    );
    assert_eq!(
        radix_amd::sexp::dump(&module),
        include_str!("lane_add.sexp")
    );
}

#[test]
fn deterministic_add_disables_contraction() {
    let target = Target::amdgcn_gfx942();
    let mut p = lane_add();
    p.determinism = radix_kir::program::Determinism::Deterministic;
    let (_, module) = lower(&p, &target).unwrap();
    assert!(radix_amd::sexp::dump(&module).contains("(float-add contract=false)"));
}

fn assert_not_yet(p: &Program, feature: &str) {
    let err = lower(p, &Target::amdgcn_gfx942()).unwrap_err();
    match err {
        radix_kir::printer::PrintError::NotImplemented {
            feature: actual,
            class,
            ..
        } => {
            assert!(
                actual.contains(feature),
                "{actual:?} does not name {feature:?}"
            );
            assert_eq!(class, radix_kir::printer::RefusalClass::NotYet);
        }
        other => panic!("expected {feature}: {other:?}"),
    }
}

fn with_kernel(f: impl FnOnce(&mut KernelBuilder)) -> Program {
    let target = Target::amdgcn_gfx942();
    let mut k = KernelBuilder::new("refusal");
    f(&mut k);
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    p.build()
}

#[test]
fn named_statement_refusals() {
    use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
    let p = with_kernel(|k| {
        use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};
        let x = k.buffer("x", ScalarType::U32, Access::ReadWrite);
        k.atomic(
            AtomicOp::Add,
            x.at(expr::thread_x()),
            expr::lit_u32(1),
            Scope::Device,
            MemoryOrder::Relaxed,
        );
    });
    assert_not_yet(&p, "Atomic");
    let p = with_kernel(|k| k.barrier());
    assert_not_yet(&p, "Barrier");
    let p = with_kernel(|k| k.fault(1, None));
    assert_not_yet(&p, "Fault");
    let p = with_kernel(|k| {
        k.fold(
            FoldOp::Sum,
            ScalarType::F32,
            FoldScope::Workgroup,
            FoldOrder::defined(64),
            Size::lit(64),
            |_| expr::lit_f32(1.0),
        );
    });
    assert_not_yet(&p, "Fold");
}

#[test]
fn named_math_refusals() {
    use radix_kir::ir::MathFn;
    for func in [MathFn::Hypot, MathFn::Ldexp] {
        let p = with_kernel(|k| {
            let x = k.buffer("x", ScalarType::F32, Access::Read);
            let y = k.buffer("y", ScalarType::F32, Access::Write);
            let second = if func == MathFn::Ldexp {
                expr::lit_i32(1)
            } else {
                x.load(expr::thread_x())
            };
            k.store(
                y.at(expr::thread_x()),
                expr::math2(func, x.load(expr::thread_x()), second),
            );
        });
        assert_not_yet(&p, &format!("{func:?}"));
    }
}

#[test]
fn named_tile_mma_refusal() {
    use radix_kir::fragment::{FragShape, FragmentSpec};
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 16, n: 16, k: 4 },
    };
    let p = with_kernel(|k| {
        let input = k.buffer("input", ScalarType::F32, Access::Read);
        let acc = k.frag_fill(spec, expr::lit_f32(0.0));
        let a = k.frag_load(spec, input.at(expr::lit_u32(0)), expr::lit_u32(8), false);
        let b = k.frag_load(spec, input.at(expr::lit_u32(0)), expr::lit_u32(8), false);
        k.tile_mma(spec, a, b, acc);
    });
    assert_not_yet(&p, "TileMma");
}

#[test]
fn routine_stage_refusal_preserves_identity() {
    use radix_kir::printer::PrintError;
    use radix_kir::program::{RoutineCall, RoutineOp};
    let mut target = Target::amdgcn_gfx942();
    target.routines = radix_kir::target::accelerate_routines();
    let mut p = ProgramBuilder::new("routine", &target, KernelTier::Default);
    p.routine(
        RoutineCall {
            name: "gemm_f32".into(),
            params: vec![
                radix_kir::Param::buffer("left", ScalarType::F32, Access::Read),
                radix_kir::Param::buffer("right", ScalarType::F32, Access::Read),
                radix_kir::Param::buffer("out", ScalarType::F32, Access::Write),
            ],
            op: RoutineOp::Gemm {
                left: "left".into(),
                right: "right".into(),
                out: "out".into(),
                m: Size::lit(4),
                k: Size::lit(4),
                n: Size::lit(4),
            },
        },
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    assert!(
        matches!(lower(&p.build(), &target), Err(PrintError::RoutineStage { stage: 1, routine, .. }) if routine == "gemm_f32")
    );
}

#[test]
fn semantic_operands_are_verified() {
    let (_, module) = lower(&lane_add(), &Target::amdgcn_gfx942()).unwrap();
    let mut bad = module.clone();
    bad.kernels[0].blocks[0].instructions[0].op = radix_amd::ir::Op::KernargPointer { offset: 4 };
    assert_eq!(
        radix_amd::verify::verify(&bad).unwrap_err().kind,
        "kernarg-alignment"
    );
    let mut bad = module;
    let inst = bad.kernels[0].blocks[0]
        .instructions
        .iter_mut()
        .find(|i| matches!(i.op, radix_amd::ir::Op::FloatAdd { .. }))
        .unwrap();
    inst.operands.pop();
    assert_eq!(
        radix_amd::verify::verify(&bad).unwrap_err().kind,
        "semantic-operands"
    );
}

#[test]
fn let_binding_and_store_policy() {
    use radix_kir::ir::StorePolicy;
    use radix_kir::types::AccessWidth;
    let p = with_kernel(|k| {
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let y = k.buffer("y", ScalarType::F32, Access::Write);
        let index = k.bind(expr::thread_x());
        let value = k.bind(x.load(index.clone()));
        k.store(y.at(index), value);
    });
    let (_, module) = lower(&p, &Target::amdgcn_gfx942()).unwrap();
    radix_amd::verify::verify(&module).unwrap();
    let p = with_kernel(|k| {
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let y = k.buffer("y", ScalarType::F32, Access::Write);
        k.store_with(
            y.at(expr::thread_x()),
            x.load(expr::thread_x()),
            AccessWidth::W1,
            StorePolicy::Saturating,
        );
    });
    assert_not_yet(&p, "Store width or policy");
}

#[test]
fn group_builtins_are_lowered_as_indices() {
    use radix_kir::ir::{Axis, Expr};
    let p = with_kernel(|k| {
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let y = k.buffer("y", ScalarType::F32, Access::Write);
        k.store(
            y.at(Expr::GroupId(Axis::X)),
            x.load(Expr::GroupSize(Axis::X)),
        );
    });
    let (_, module) = lower(&p, &Target::amdgcn_gfx942()).unwrap();
    let dump = radix_amd::sexp::dump(&module);
    assert!(dump.contains("group-id-x"));
    assert!(dump.contains("(constant 64)"));
    // Even wave-uniform addresses are emitted as EXEC-predicated vector stores.
    let store = module.kernels[0].blocks[0]
        .instructions
        .iter()
        .find(|inst| {
            matches!(
                inst.op,
                radix_amd::ir::Op::Memory {
                    effect: radix_amd::ir::MemoryEffect::Write,
                    ..
                }
            )
        })
        .unwrap();
    assert!(store.operands.iter().all(|operand| matches!(
        operand.ty,
        radix_amd::reg::Type::Reg {
            bank: radix_amd::reg::Bank::Vector,
            ..
        }
    )));
}

#[test]
fn unsupported_element_and_subgroup_width_are_refused() {
    let p = with_kernel(|k| {
        let x = k.buffer("x", ScalarType::U32, Access::Read);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    });
    assert_not_yet(&p, "parameter type");
    let mut target = Target::amdgcn_gfx942();
    target.subgroup_width = 32;
    let err = lower(&lane_add(), &target).unwrap_err();
    assert!(
        matches!(err, radix_kir::printer::PrintError::NotImplemented { feature, class: radix_kir::printer::RefusalClass::NotYet, .. } if feature.contains("subgroup width"))
    );
}

#[test]
fn aliasing_store_completes_before_later_load() {
    use radix_amd::ir::{AddressSpace, Completion, MemoryEffect, Op};
    let p = with_kernel(|k| {
        let x = k.buffer("x", ScalarType::F32, Access::ReadWrite);
        let y = k.buffer("y", ScalarType::F32, Access::Write);
        k.store(x.at(expr::thread_x()), x.load(expr::thread_x()));
        k.store(y.at(expr::thread_x()), x.load(expr::thread_x()));
    });
    let (_, m) = lower(&p, &Target::amdgcn_gfx942()).unwrap();
    let inst = &m.kernels[0].blocks[0].instructions;
    let store = inst
        .iter()
        .position(|i| {
            matches!(
                i.op,
                Op::Memory {
                    effect: MemoryEffect::Write,
                    ..
                }
            )
        })
        .unwrap();
    assert!(matches!(
        inst[store + 1].op,
        Op::Wait {
            completion: Completion::Stores,
            space: AddressSpace::Global
        }
    ));
    assert!(inst[store + 2..].iter().any(|i| matches!(
        i.op,
        Op::Memory {
            effect: MemoryEffect::Read,
            ..
        }
    )));
}
