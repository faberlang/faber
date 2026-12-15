//! `d64` in a user lane kernel: the decimal operations the lane lowering
//! writes (`Widen`, `Mul`, `Add`, `Div`, `Store`, `Mantissa`, `ToInt`,
//! `Compare`, `IsBad`) over stored cells (`i64` mantissas at scale 8). The
//! oracle does not run decimal arithmetic, so the expected cells come from the
//! reference meaning (`radix_kir::decimal`); the Metal artifact runs on a
//! physical device and must write the same words, and the LLVM printer prints
//! for NVPTX and AMDGCN (both compile with `llc`); the direct PTX printer refuses
//! decimal arithmetic by name (tested in its own crate).
use radix_kir::build::expr::{
    add, convert, decimal, ge, group_size_x, group_x, lit_int, mul, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::decimal::DecimalRounding;
use radix_kir::ir::{CompareOp, DecimalOp};
use radix_kir::{Access, KernelTier, Launch, Program, ScalarType, Size, Target};

const LANES: usize = 12;
const WORKGROUP: u64 = 8;

fn i64_lit(value: i128) -> radix_kir::Expr {
    lit_int(ScalarType::I64, value)
}

fn lane() -> radix_kir::Expr {
    convert(
        add(mul(group_x(), group_size_x()), thread_x()),
        ScalarType::I64,
    )
}

fn wide(op: DecimalOp, args: Vec<radix_kir::Expr>) -> radix_kir::Expr {
    decimal(op, args)
}

fn widen(stored: radix_kir::Expr) -> radix_kir::Expr {
    wide(DecimalOp::Widen, vec![stored])
}

/// `out[i]  = store((a + b * c) / d)` (`-1` when the lane's value is bad),
/// `rounded[i] = round_half_even(a + b * c)` as an integer (`-1` when bad),
/// `less[i] = a < b`.
fn program(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("decimal", target, KernelTier::Default);
    let mut k = KernelBuilder::new("decimal");
    let a = k.buffer("a", ScalarType::I64, Access::Read);
    let b = k.buffer("b", ScalarType::I64, Access::Read);
    let c = k.buffer("c", ScalarType::I64, Access::Read);
    let d = k.buffer("d", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let rounded = k.buffer("rounded", ScalarType::I64, Access::Write);
    let less = k.buffer("less", ScalarType::Bool, Access::Write);
    let i = k.bind(lane());
    k.if_then(ge(i.clone(), i64_lit(LANES as i128)), |k| k.return_());
    let wa = k.bind(widen(a.load(i.clone())));
    let wb = k.bind(widen(b.load(i.clone())));
    let wc = k.bind(widen(c.load(i.clone())));
    let wd = k.bind(widen(d.load(i.clone())));
    let product = k.bind(wide(DecimalOp::Mul, vec![wb.clone(), wc]));
    let sum = k.bind(wide(DecimalOp::Add, vec![wa.clone(), product]));
    let quotient = k.bind(wide(DecimalOp::Div, vec![sum.clone(), wd]));
    let stored = k.bind(wide(DecimalOp::Store, vec![quotient]));
    k.store(
        out.at(i.clone()),
        select(
            wide(DecimalOp::IsBad, vec![stored.clone()]),
            i64_lit(-1),
            wide(DecimalOp::Mantissa(ScalarType::I64), vec![stored]),
        ),
    );
    let whole = k.bind(wide(
        DecimalOp::ToInt {
            mode: DecimalRounding::HalfEven,
            to: ScalarType::I64,
        },
        vec![sum],
    ));
    k.store(
        rounded.at(i.clone()),
        select(
            wide(DecimalOp::IsBad, vec![whole.clone()]),
            i64_lit(-1),
            wide(DecimalOp::Mantissa(ScalarType::I64), vec![whole]),
        ),
    );
    k.store(
        less.at(i),
        wide(DecimalOp::Compare(CompareOp::Lt), vec![wa, wb]),
    );
    p.stage(
        k.finish(),
        Launch::linear(
            Size::lit(WORKGROUP),
            Size::lit((LANES as u64).div_ceil(WORKGROUP)),
        ),
    );
    p.build()
}

#[test]
fn the_gpu_targets_validate_decimal_lane_arithmetic() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        radix_kir::validate(&program(&target), &target)
            .unwrap_or_else(|e| panic!("decimal on {}: {e:?}", target.id));
    }
}
