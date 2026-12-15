//! Integer-envelope programs shared with the legalization differential table.
use radix_kir::build::expr::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::MathFn;
use radix_kir::param::Access;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

fn stored(ty: ScalarType, value: radix_kir::Expr) -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", ty, Access::Write);
    kernel.store(out.at(lit_u32(0)), value);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ty, 1)),
    )
}

pub fn outside_envelope_cases() -> Vec<(&'static str, Program, Memory)> {
    let min = big(ScalarType::I64, i128::from(i64::MIN));
    let max = big(ScalarType::U64, i128::from(u64::MAX));
    vec![
        (
            "i64_min_minus_one",
            stored(ScalarType::U64, sub(min, big(ScalarType::I64, 1))).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
        ),
        (
            "u64_max_plus_one",
            stored(ScalarType::U64, add(max.clone(), big(ScalarType::U64, 1))).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
        ),
        (
            "u64_max_times_two",
            stored(ScalarType::U64, mul(max.clone(), big(ScalarType::U64, 2))).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
        ),
        (
            "negative_u64_max",
            stored(ScalarType::U64, neg(max.clone())).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
        ),
        (
            "not_u64_max_to_u64",
            stored(ScalarType::U64, bit_not(max.clone())).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
        ),
        (
            "not_u64_max_to_i64",
            stored(ScalarType::I64, bit_not(max)).0,
            Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1)),
        ),
    ]
}

pub fn zero_shift_to_i32() -> (Program, Memory) {
    stored(
        ScalarType::I32,
        shl(big(ScalarType::I32, 0), big(ScalarType::I32, 200)),
    )
}

pub fn ordinary_shift_to_i32() -> (Program, Memory) {
    stored(
        ScalarType::I32,
        shl(big(ScalarType::I32, 5), big(ScalarType::I32, 4)),
    )
}

pub fn overflowing_shift_three() -> (Program, Memory) {
    stored(
        ScalarType::I64,
        shl(big(ScalarType::U64, 3), big(ScalarType::U64, 63)),
    )
}

pub fn negative_shift(op: radix_kir::ir::ArithOp) -> (Program, Memory) {
    stored(
        ScalarType::I32,
        radix_kir::Expr::arith(op, big(ScalarType::I32, 1), big(ScalarType::I32, -1)),
    )
}

pub fn finished_lane_loop() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let from = select(
        eq(thread_x(), lit_u32(0)),
        big(ScalarType::U64, i128::from(u64::MAX)),
        big(ScalarType::U64, 0),
    );
    k.for_range(
        from,
        big(ScalarType::I64, 4),
        Size::lit(u64::MAX),
        |k, _| {
            k.store(out.at(thread_x()), lit_i32(7));
        },
    );
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(2), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I32, 2)),
    )
}

pub fn scan_highest_var_id() -> (Program, Memory) {
    use radix_kir::scan::{ScanOp, ScanTotal};
    use radix_kir::{Expr, Stmt, VarId};
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let held = VarId(u32::MAX);
    k.push(Stmt::Let {
        var: held,
        value: lit_u32(0),
    });
    k.scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Size::lit(4),
        Size::lit(2),
        radix_kir::fold::SlotOrder::Ascending,
        |_| Expr::f32(1.0),
        |i| out.at(add(i, Expr::var(held))),
    );
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn cooperative_fold(lane_dependent: bool) -> (Program, Memory) {
    use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(2),
        Size::lit(4),
        |i| {
            if lane_dependent {
                radix_kir::build::expr::convert(thread_x(), ScalarType::F32)
            } else {
                radix_kir::build::expr::convert(i, ScalarType::F32)
            }
        },
    );
    k.store(out.at(thread_x()), sum);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn reference_sum(values: &[f64]) -> (Program, Memory) {
    use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F64, Access::Read);
    let out = k.buffer("out", ScalarType::F64, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        ScalarType::F64,
        FoldScope::Serial,
        FoldOrder::Target,
        Size::lit(values.len() as u64),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_bytes(ScalarType::F64, bytes))
            .with_buffer("out", Buffer::zeroed(ScalarType::F64, 1)),
    )
}

pub fn int_fold(
    op: radix_kir::fold::FoldOp,
    elem: ScalarType,
    output: ScalarType,
    values: &[u64],
) -> (Program, Memory) {
    use radix_kir::fold::{FoldOrder, FoldScope};
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", elem, Access::Read);
    let out = k.buffer("out", output, Access::Write);
    let total = k.fold(
        op,
        elem,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(values.len() as u64),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), total);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let width = elem.size_bytes() as usize;
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes()[..width].to_vec())
        .collect();
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_bytes(elem, bytes))
            .with_buffer("out", Buffer::zeroed(output, 1)),
    )
}

pub fn bf16_local() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let _out = k.buffer("out", ScalarType::F32, Access::Write);
    k.declare(ScalarType::Bf16);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (builder.build(), Memory::new())
}

pub fn arg_extremum(op: radix_kir::fold::FoldOp) -> (Program, Memory) {
    use radix_kir::fold::{FoldOrder, FoldScope};
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let at = k.fold(
        op,
        ScalarType::U32,
        FoldScope::Serial,
        FoldOrder::defined(2),
        Size::lit(4),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), at);
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_i32(&[-3, 9, 9, -3]))
            .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1)),
    )
}

pub fn index_domain() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(lit_u32(0)), input.load(lit_u32(0)));
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::zeroed(ScalarType::F32, 1))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 1))
            .with_extent("in", 0, 65536)
            .with_extent("in", 1, 65536),
    )
}

pub fn negative_packed_load() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let bytes = k.buffer(
        "bytes",
        radix_kir::types::ElemType::Packed(radix_kir::types::Packed { bits: 8, block: 1 }),
        Access::Read,
    );
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        bytes.packed_load(
            lit_int(ScalarType::I32, -4),
            radix_kir::types::AccessWidth::W4,
        ),
    );
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("bytes", Buffer::from_bytes(ScalarType::U8, vec![0; 16]))
            .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1)),
    )
}

pub fn unknown_target() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_u32(1));
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let mut p = builder.build();
    p.target = radix_kir::TargetId::new("not-a-target");
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, 1)),
    )
}

fn big(ty: ScalarType, value: i128) -> radix_kir::Expr {
    lit_int(ty, value)
}

pub fn not_u64_max_i64() -> (Program, Memory) {
    stored(
        ScalarType::I64,
        bit_not(big(ScalarType::U64, i128::from(u64::MAX))),
    )
}

pub fn absolute_u64_maximum() -> (Program, Memory) {
    stored(
        ScalarType::U64,
        math1(MathFn::Abs, big(ScalarType::U64, i128::from(u64::MAX))),
    )
}

pub fn absolute_u64_loaded_value() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let input = kernel.buffer("in", ScalarType::U64, Access::Read);
    let out = kernel.buffer("out", ScalarType::U64, Access::Write);
    kernel.store(
        out.at(lit_u32(0)),
        math1(MathFn::Abs, input.load(lit_u32(0))),
    );
    let mut builder = ProgramBuilder::new("limits", &Target::nvptx_sm80(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer(
                "in",
                Buffer::from_bytes(ScalarType::U64, u64::MAX.to_le_bytes().to_vec()),
            )
            .with_buffer("out", Buffer::zeroed(ScalarType::U64, 1)),
    )
}

/// The `2^63` intermediate in `(i64::MAX + 1) / 2`.
pub fn sum_above_i64_max_divided_by_two() -> (Program, Memory) {
    let sum = add(
        big(ScalarType::I64, i128::from(i64::MAX)),
        big(ScalarType::I64, 1),
    );
    stored(ScalarType::I64, div(sum, big(ScalarType::I64, 2)))
}

pub fn envelope_minimum() -> (Program, Memory) {
    stored(ScalarType::I64, big(ScalarType::I64, i128::from(i64::MIN)))
}

pub fn envelope_maximum() -> (Program, Memory) {
    stored(ScalarType::U64, big(ScalarType::U64, i128::from(u64::MAX)))
}

pub fn complement_envelope_minimum_to_i32() -> (Program, Memory) {
    let value = bit_not(big(ScalarType::I64, i128::from(i64::MIN)));
    stored(ScalarType::I32, value)
}

pub fn absolute_envelope_minimum() -> (Program, Memory) {
    stored(
        ScalarType::U64,
        math1(MathFn::Abs, big(ScalarType::I64, i128::from(i64::MIN))),
    )
}

pub fn overflowing_unsigned_shift() -> (Program, Memory) {
    stored(
        ScalarType::I64,
        shl(big(ScalarType::U64, 1), big(ScalarType::U64, 64)),
    )
}

pub fn shifted_signed_edge_to_i32() -> (Program, Memory) {
    stored(
        ScalarType::I32,
        shl(big(ScalarType::I32, -1), big(ScalarType::I32, 63)),
    )
}

pub fn negative_shift_count() -> (Program, Memory) {
    stored(
        ScalarType::I32,
        shl(big(ScalarType::I32, 1), big(ScalarType::I32, -1)),
    )
}

pub fn i64_min_divided_by_negative_one() -> (Program, Memory) {
    stored(
        ScalarType::I64,
        div(
            big(ScalarType::I64, i128::from(i64::MIN)),
            big(ScalarType::I64, -1),
        ),
    )
}
