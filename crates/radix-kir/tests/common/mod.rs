//! Shared fixtures for the integration tests, written with the program
//! builder. Raw `Stmt` bodies appear only where a test needs an invalid
//! program on purpose (they go in through the builder's `push` escape hatch).
#![allow(dead_code, unused_imports)]

use radix_kir::build::expr::{div, load, math1, mul, sub};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{MathFn, StorePolicy};
use radix_kir::param::Access;
use radix_kir::types::AccessWidth;
use radix_kir::{
    Block, Expr, Launch, Param, Place, Program, ScalarType, Size, Stmt, Target, VarId,
};
use radix_syntax::KernelTier;

pub use radix_kir::build::expr::{add, eq, group_x, lt, thread_x};

pub fn v(id: u32) -> VarId {
    VarId(id)
}

pub fn var(id: u32) -> Expr {
    Expr::var(VarId(id))
}

pub fn lit(value: u32) -> Expr {
    Expr::u32(value)
}

pub fn buf(name: &str, index: Expr) -> Place {
    radix_kir::build::expr::buffer_at(name, index)
}

pub fn load_f32(name: &str, index: Expr) -> Expr {
    load(buf(name, index))
}

pub fn store_f32(name: &str, index: Expr, value: Expr) -> Stmt {
    Stmt::Store {
        target: buf(name, index),
        value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}

/// A raw fold statement with hand-numbered variables, for invalid-program tests.
pub fn fold(
    op: FoldOp,
    ty: ScalarType,
    scope: FoldScope,
    order: FoldOrder,
    (result, index): (u32, u32),
    count: Size,
    elem: Expr,
) -> Stmt {
    Stmt::Fold(Fold {
        op,
        ty,
        domain: Domain {
            count,
            index: v(index),
            elem: Box::new(elem),
        },
        scope,
        order,
        result: v(result),
    })
}

/// A one-stage program for `target` with the given parameters and a raw body:
/// a 64-thread workgroup and a one-workgroup grid.
pub fn program(target: &Target, params: Vec<Param>, body: Block) -> Program {
    program_with_launch(
        target,
        params,
        body,
        Launch::linear(Size::lit(64), Size::lit(1)),
    )
}

pub fn program_with_launch(
    target: &Target,
    params: Vec<Param>,
    body: Block,
    launch: Launch,
) -> Program {
    let mut kernel = KernelBuilder::new("k");
    for param in params {
        kernel.param(param);
    }
    for stmt in body {
        kernel.push(stmt);
    }
    let mut program = ProgramBuilder::new("t", target, KernelTier::Default);
    program.stage(kernel.finish(), launch);
    program.build()
}

/// The default parameter list of a small kernel: an input and an output buffer.
pub fn io_params() -> Vec<Param> {
    vec![
        Param::buffer("in", ScalarType::F32, Access::Read),
        Param::buffer("out", ScalarType::F32, Access::Write),
    ]
}

/// The row-statistics softmax shape, written with the builder: one workgroup
/// (or subgroup) per row, a 128-partial defined fold for the max, then the
/// sum, then a store per element. `scope` is `Subgroup` (32 lanes, one SIMD
/// group per row) or `Workgroup` (128 lanes).
pub fn softmax(target: &Target, scope: FoldScope) -> Program {
    let lanes: u64 = if scope == FoldScope::Subgroup {
        32
    } else {
        128
    };
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let _rows = k.extent(&input, 0);
    let cols_extent = k.extent(&input, 1);
    let group = k.bind(group_x());
    let cols = k.bind(cols_extent);
    let base = k.bind(mul(group, cols.clone()));
    let count = || Size::extent("in", 1);
    let max = k.fold(
        FoldOp::Max,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        count(),
        |i| input.load(add(base.clone(), i)),
    );
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        FoldOrder::defined(128),
        count(),
        |i| {
            math1(
                MathFn::Exp,
                sub(input.load(add(base.clone(), i)), max.clone()),
            )
        },
    );
    k.for_range(thread_x(), cols, Size::lit(lanes), |k, i| {
        let element = input.load(add(base.clone(), i.clone()));
        k.store(
            out.at(add(base.clone(), i)),
            div(math1(MathFn::Exp, sub(element, max.clone())), sum.clone()),
        );
    });
    let mut program = ProgramBuilder::new("row_softmax", target, KernelTier::Default);
    program.stage(
        k.finish(),
        Launch::linear(Size::lit(lanes), Size::extent("in", 0)),
    );
    program.build()
}

/// The stage's kernel body, for a fixture that only builds kernel stages.
pub fn kernel_mut(stage: &mut radix_kir::Stage) -> &mut radix_kir::Kernel {
    match &mut stage.work {
        radix_kir::StageWork::Kernel(kernel) => kernel,
        radix_kir::StageWork::Routine(_) => unreachable!("fixtures build kernel stages"),
    }
}
