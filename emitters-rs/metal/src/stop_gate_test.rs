//! MSL code generation for early-exit device stop-predicate guards:
//! - Leading pure early-return guard emits BEFORE private-array zero-init,
//!   keeping `threadgroup` declarations at kernel scope.
//! - Single-workgroup `ReadWrite` stop-predicate guard validates and prints
//!   when every write to that buffer follows a workgroup barrier.
//! - Single-workgroup `ReadWrite` stop-predicate guard is refused when a write
//!   to the flag precedes the first barrier (intra-workgroup simdgroup race).
//! - Multi-workgroup `ReadWrite` stop-predicate guard before a barrier is
//!   refused by validation (cross-workgroup race).

use crate::kir::MetalPrinter;
use radix_kir::build::expr::{eq, lit_f32, lit_u32, ne};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{Axis, CompareOp, Constant, Expr, Place, Stmt};
use radix_kir::param::{Access, AlignFact};
use radix_kir::printer::Printer;
use radix_kir::types::{AccessWidth, ScalarType};
use radix_kir::{KernelTier, Launch, Size, Target, validate};

#[test]
fn early_return_stop_guard_precedes_private_array_zero_init() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("gated_private");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let flag = k.buffer("kir_stop_flag", ScalarType::U32, Access::Read);
    let shared = k.shared("sh", ScalarType::F32, Size::lit(32));
    let priv_arr = k.private("acc", ScalarType::F32, Size::lit(16));

    k.if_then(ne(flag.load(lit_u32(0)), lit_u32(0)), |b| {
        b.return_();
    });
    k.store(shared.at(lit_u32(0)), lit_f32(1.0));
    k.barrier();
    k.store(priv_arr.at(lit_u32(0)), lit_f32(2.0));
    k.store(out.at(lit_u32(0)), priv_arr.load(lit_u32(0)));

    let mut p = ProgramBuilder::new("gated_private", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(4)));
    let program = p.build();

    let printed = MetalPrinter
        .print(&program, &target)
        .expect("prints valid MSL");
    let text = printed.artifact.text().expect("MSL text");

    let shared_pos = text
        .find("threadgroup float sh_sh[32];")
        .expect("threadgroup declaration");
    let guard_pos = text
        .find("if ((b_kir_stop_flag[0u] != 0u)) {\n        return;\n    }")
        .expect("entry stop guard");
    let priv_pos = text
        .find("float p_acc[16] = {};")
        .expect("private array zero-init");
    let store_pos = text.find("b_out[0u] =").expect("output store");

    assert!(
        shared_pos < guard_pos,
        "threadgroup decl stays at top:\n{text}"
    );
    assert!(
        guard_pos < priv_pos,
        "early-return guard must precede private array zero-init:\n{text}"
    );
    assert!(priv_pos < store_pos, "private decl precedes use:\n{text}");
}

#[test]
fn single_workgroup_readwrite_stop_guard_before_barrier_validates_and_prints() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("step_end_rw");
    let state = k.buffer("state", ScalarType::U32, Access::ReadWrite);
    let shared = k.shared("sh", ScalarType::U32, Size::lit(32));

    k.push(Stmt::If {
        cond: Expr::Compare(
            CompareOp::Ne,
            Box::new(Expr::Load {
                from: Place::Buffer {
                    param: "state".to_owned(),
                    index: Box::new(Expr::Const(Constant::Int {
                        ty: ScalarType::U32,
                        value: 1,
                    })),
                },
                width: AccessWidth::W1,
                align: AlignFact::Element,
            }),
            Box::new(Expr::Const(Constant::Int {
                ty: ScalarType::U32,
                value: 0,
            })),
        ),
        then_block: vec![Stmt::Return],
        else_block: Vec::new(),
    });
    k.store(shared.at(lit_u32(0)), state.load(lit_u32(0)));
    k.barrier();
    k.store(state.at(lit_u32(1)), lit_u32(1));

    let mut p = ProgramBuilder::new("step_end_rw", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = p.build();

    validate(&program, &target).expect("single-workgroup entry guard is uniform");
    let printed = MetalPrinter
        .print(&program, &target)
        .expect("prints valid MSL");
    let text = printed.artifact.text().expect("MSL text");
    assert!(
        text.contains("device uint* b_state [[buffer(0)]]"),
        "{text}"
    );
    assert!(
        text.contains("if ((b_state[1u] != 0u)) {\n        return;\n    }"),
        "{text}"
    );
}

#[test]
fn multi_workgroup_readwrite_stop_guard_before_barrier_is_refused() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("multi_wg_rw");
    let state = k.buffer("state", ScalarType::U32, Access::ReadWrite);
    let shared = k.shared("sh", ScalarType::U32, Size::lit(32));

    k.if_then(ne(state.load(lit_u32(1)), lit_u32(0)), |b| {
        b.return_();
    });
    k.store(shared.at(lit_u32(0)), lit_u32(7));
    k.barrier();
    k.store(state.at(lit_u32(1)), lit_u32(1));

    let mut p = ProgramBuilder::new("multi_wg_rw", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(2)));
    let program = p.build();

    assert!(
        validate(&program, &target).is_err(),
        "multi-workgroup read-write guard before a barrier must not be treated as uniform"
    );
}

#[test]
fn single_workgroup_readwrite_stop_guard_refused_when_flag_written_before_barrier() {
    // Lane 0 can raise `state[1]` before the barrier while a slower simdgroup
    // is still evaluating the entry guard — that makes the barrier divergent.
    let target = Target::metal();
    let mut k = KernelBuilder::new("pre_barrier_rw");
    let state = k.buffer("state", ScalarType::U32, Access::ReadWrite);
    let shared = k.shared("sh", ScalarType::U32, Size::lit(32));

    k.if_then(ne(state.load(lit_u32(1)), lit_u32(0)), |b| {
        b.return_();
    });
    k.if_then(eq(Expr::ThreadId(Axis::X), lit_u32(0)), |b| {
        b.store(state.at(lit_u32(1)), lit_u32(1));
    });
    k.store(shared.at(lit_u32(0)), lit_u32(7));
    k.barrier();

    let mut p = ProgramBuilder::new("pre_barrier_rw", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = p.build();

    assert!(
        validate(&program, &target).is_err(),
        "pre-barrier write of the entry-guard flag must not be treated as uniform"
    );
}
