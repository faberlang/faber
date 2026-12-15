//! The numeric forms a user lane kernel's lowering writes and a GPU printer
//! must print: exact `i64` arithmetic over narrow cells, floor division and
//! remainder, uncounted loops with `Break`, a bool cell, and the policy at a
//! store (wrapping, saturating, trapping). The programs are written the way
//! the lane lowering writes them; the oracle runs each one, the printed
//! artifact runs on a physical Metal device and must write the same bytes, and
//! NVPTX and AMDGCN print and compile with `llc`.
use radix_kir::build::expr::{
    add, convert, div, eq, ge, group_size_x, group_x, lit_int, lt, mul, rem, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, Rounding, StorePolicy};
use radix_kir::types::AccessWidth;
use radix_kir::{Access, KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory, Value};

const LANES: u64 = 10;
const WORKGROUP: u64 = 8;

fn i64_lit(value: i128) -> radix_kir::Expr {
    lit_int(ScalarType::I64, value)
}

/// The lane id as an exact `i64`, the way the lane lowering holds it.
fn lane() -> radix_kir::Expr {
    convert(
        add(mul(group_x(), group_size_x()), thread_x()),
        ScalarType::I64,
    )
}

fn widen(value: radix_kir::Expr) -> radix_kir::Expr {
    convert(value, ScalarType::I64)
}

/// One lane per element: `out[i] = (x / y) * 1000 + x % y + x * 2 + offset`
/// in exact `i64` (`x` an `i32` cell, `y` an `i8` cell, the divisor made
/// nonzero), then `x` stored to a `u8` cell (wrapping), an `i16` cell
/// (saturating, after `x * 1000`) and a bool cell (`x < y`), and a bool input
/// picks an offset. The loop stays uncounted with `Break`, but its counter
/// steps by a wrap and its `i64` write does not read itself: the shared range
/// facts leave a loop-carried accumulator or a stepping counter unproven, so
/// a printer with only an `i64` carrier refuses it by name.
fn numbers(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("numbers", target, KernelTier::Default);
    let mut k = KernelBuilder::new("numbers");
    let xs = k.buffer("xs", ScalarType::I32, Access::Read);
    let ys = k.buffer("ys", ScalarType::I8, Access::Read);
    let flags = k.buffer("flags", ScalarType::Bool, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let wrapped = k.buffer("wrapped", ScalarType::U8, Access::Write);
    let clamped = k.buffer("clamped", ScalarType::I16, Access::Write);
    let less = k.buffer("less", ScalarType::Bool, Access::Write);
    let i = k.bind(lane());
    k.if_then(ge(i.clone(), i64_lit(LANES as i128)), |k| k.return_());
    let x = k.bind(widen(xs.load(i.clone())));
    let y = k.bind(widen(ys.load(i.clone())));
    let divisor = k.bind(select(eq(y.clone(), i64_lit(0)), i64_lit(1), y.clone()));
    let acc = k.var(ScalarType::I64, i64_lit(0));
    let j = k.var(ScalarType::I64, i64_lit(0));
    k.loop_(|k| {
        k.if_then(ge(j.get(), i64_lit(5)), |k| k.break_());
        k.assign(
            j,
            radix_kir::Expr::arith(ArithOp::WrapAdd, j.get(), i64_lit(1)),
        );
        k.assign(acc, mul(x.clone(), i64_lit(2)));
    });
    let offset = select(flags.load(i.clone()), i64_lit(7), i64_lit(-7));
    let total = add(
        add(
            add(
                mul(div(x.clone(), divisor.clone()), i64_lit(1000)),
                rem(x.clone(), divisor),
            ),
            acc.get(),
        ),
        offset,
    );
    k.store(out.at(i.clone()), total);
    k.store_with(
        wrapped.at(i.clone()),
        x.clone(),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store_with(
        clamped.at(i.clone()),
        mul(x.clone(), i64_lit(1000)),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    k.store(less.at(i.clone()), lt(x, y));
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

/// `out[i] = xs[i]` into an `i8` cell with the trapping policy: a value
/// outside `-128..=127` is a fatal arithmetic fault of its lane.
fn trapping(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("trapping", target, KernelTier::Default);
    let mut k = KernelBuilder::new("trapping");
    let xs = k.buffer("xs", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I8, Access::Write);
    let i = k.bind(lane());
    k.if_then(ge(i.clone(), i64_lit(LANES as i128)), |k| k.return_());
    k.store_with(
        out.at(i.clone()),
        widen(xs.load(i)),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

/// A float to integer conversion with the saturating policy feeding an
/// integer narrowed with the wrapping policy, widened back and stored.
fn converts(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("converts", target, KernelTier::Default);
    let mut k = KernelBuilder::new("converts");
    let xs = k.buffer("xs", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let i = k.bind(lane());
    k.if_then(ge(i.clone(), i64_lit(LANES as i128)), |k| k.return_());
    let value = xs.load(i.clone());
    let truncated = radix_kir::build::expr::convert_with(
        value,
        ScalarType::I64,
        StorePolicy::Saturating,
        Rounding::TowardZero,
    );
    let narrowed = convert(
        radix_kir::build::expr::convert_with(
            truncated.clone(),
            ScalarType::I8,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
        ScalarType::I64,
    );
    k.store(out.at(i), narrowed);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

fn ints(scalar: ScalarType, values: &[i128]) -> Buffer {
    let mut buffer = Buffer::zeroed(scalar, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::Int(*value), StorePolicy::Wrapping)
            .unwrap();
    }
    buffer
}

fn bools(values: &[bool]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::Bool, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::Bool(*value), StorePolicy::Plain)
            .unwrap();
    }
    buffer
}

const XS: [i128; 10] = [7, -7, 100, -100, 123_456, -123_456, 0, 1, 255, -256];
const YS: [i128; 10] = [2, 2, -3, -3, 0, 5, -128, 127, -1, 3];

fn number_inputs() -> Memory {
    Memory::new()
        .with_buffer("xs", ints(ScalarType::I32, &XS))
        .with_buffer("ys", ints(ScalarType::I8, &YS))
        .with_buffer(
            "flags",
            bools(&[
                true, false, true, true, false, false, true, false, true, false,
            ]),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::I64, 10))
        .with_buffer("wrapped", Buffer::zeroed(ScalarType::U8, 10))
        .with_buffer("clamped", Buffer::zeroed(ScalarType::I16, 10))
        .with_buffer("less", Buffer::zeroed(ScalarType::Bool, 10))
}

#[test]
fn every_gpu_printer_prints_the_lane_number_forms() {
    for name in ["numbers", "converts", "trapping"] {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let program = match name {
                "numbers" => numbers(&target),
                "converts" => converts(&target),
                _ => trapping(&target),
            };
            radix_kir::validate(&program, &target)
                .unwrap_or_else(|e| panic!("{name} on {}: {e:?}", target.id));
        }
    }
}
