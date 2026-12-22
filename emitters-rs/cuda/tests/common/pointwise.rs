//! Small hand-written programs: one thread per element, `y[i] = f(x[i], z[i])`.

use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::{Access, Determinism, Expr, KernelTier, Launch, Program, ScalarType, Size, Target};

/// `y[tid] = body(x[tid], z[tid])` over one workgroup of 64 lanes.
pub fn pointwise(
    tier: KernelTier,
    determinism: Determinism,
    body: impl FnOnce(Expr, Expr) -> Expr,
) -> Program {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("pointwise");
    let x = kernel.buffer("x", ScalarType::F32, Access::Read);
    let z = kernel.buffer("z", ScalarType::F32, Access::Read);
    let y = kernel.buffer("y", ScalarType::F32, Access::Write);
    let tid = expr::thread_x();
    let value = body(x.load(tid.clone()), z.load(tid.clone()));
    kernel.store(y.at(tid), value);
    let mut program = ProgramBuilder::new("pointwise", &target, tier);
    program.determinism(determinism);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    program.build()
}
