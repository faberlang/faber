//! Oracle corpus fixtures shared with the legalization differential table.
#![allow(
    dead_code,
    reason = "each integration test uses a different subset of fixtures"
)]

use super::{
    blocked_scan, destination_policies, one_past_i64_max, trapping_conversion,
    trapping_store_lowest_lane,
};
use radix_kir::build::expr::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{ArithOp, AtomicOp, Constant, Expr, MemoryOrder, Scope, StorePolicy};
use radix_kir::param::Access;
use radix_kir::scan::{ScanOp, ScanTotal};
use radix_kir::{KernelTier, Launch, Program, ScalarType as S, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

pub fn destination_policies_case() -> (Program, Memory) {
    (
        destination_policies(),
        Memory::new()
            .with_buffer("wrap", Buffer::zeroed(S::U8, 3))
            .with_buffer("sat", Buffer::zeroed(S::U8, 3)),
    )
}

pub fn trapping_store_lowest_lane_case() -> (Program, Memory) {
    (
        trapping_store_lowest_lane(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U8, 12)),
    )
}

pub fn trapping_conversion_case() -> (Program, Memory) {
    (
        trapping_conversion(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn one_past_i64_max_case() -> (Program, Memory) {
    (
        one_past_i64_max(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I64, 1)),
    )
}

pub fn blocked_scan_case(
    op: ScanOp,
    total: ScanTotal,
    carry: radix_kir::fold::SlotOrder,
) -> (Program, Memory) {
    (
        blocked_scan(op, total, carry),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, 7)),
    )
}

pub fn trapping_lane_inputs() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("trapping_lanes");
    let input = kernel.buffer("in", S::I64, Access::Read);
    let out = kernel.buffer("out", S::U8, Access::Write);
    let finished = kernel.buffer("finished", S::U8, Access::Write);
    let lane = thread_x();
    kernel.store_with(
        out.at(lane.clone()),
        input.load(lane.clone()),
        radix_kir::types::AccessWidth::W1,
        StorePolicy::Trapping,
    );
    kernel.store(finished.at(lane), lit_int(S::U8, 1));
    let mut builder = ProgramBuilder::new("traps", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(6), Size::lit(1)));
    let bytes = [0i64, 1, 255, 300, -1, 400]
        .into_iter()
        .flat_map(i64::to_le_bytes)
        .collect();
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_bytes(S::I64, bytes))
            .with_buffer("out", Buffer::zeroed(S::U8, 6))
            .with_buffer("finished", Buffer::zeroed(S::U8, 6)),
    )
}

pub fn unsupported_constructs() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let _out = k.buffer("out", S::F32, Access::ReadWrite);
    k.barrier();
    k.fence(Scope::Workgroup, MemoryOrder::Release);
    k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(8),
        Size::lit(8),
        |_| lit_f32(1.0),
    );
    k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Subgroup,
        FoldOrder::Target,
        Size::lit(8),
        |_| lit_f32(1.0),
    );
    k.bind(subgroup_broadcast(lit_f32(1.0), lit_u32(0)));
    k.bind(subgroup_shuffle(lit_f32(1.0), lit_u32(0)));
    k.bind(subgroup_lane());
    k.bind(dot(
        lit_f32(1.0),
        lit_f32(1.0),
        radix_kir::types::AccessWidth::W4,
    ));
    k.bind(convert(lit_f32(1.0), S::Bf16));
    k.shared("tile", S::F32, Size::lit(4));
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, 1)),
    )
}

pub fn atomic_tickets() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("tickets");
    let tickets = kernel.buffer("tickets", S::U32, Access::ReadWrite);
    let out = kernel.buffer("out", S::U32, Access::Write);
    let lock = kernel.buffer("lock", S::U32, Access::ReadWrite);
    let flag = kernel.buffer("flag", S::U32, Access::Write);
    let guard = kernel.buffer("guard", S::U32, Access::ReadWrite);
    let seq = kernel.buffer("seq", S::U32, Access::Write);
    let lane = thread_x();
    let ticket = kernel.atomic_fetch(
        AtomicOp::Add,
        tickets.at(lit_u32(0)),
        lit_u32(1),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(out.at(ticket.clone()), ticket);
    let winner = kernel.compare_exchange(
        lock.at(lit_u32(0)),
        lit_u32(0),
        lit_u32(1),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(flag.at(winner), lit_u32(1));
    let old = kernel.atomic_fetch(
        AtomicOp::Exchange,
        guard.at(lit_u32(0)),
        lane,
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(seq.at(old.clone()), old);
    let mut builder = ProgramBuilder::new("atomic_tickets", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(8), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("tickets", Buffer::zeroed(S::U32, 1))
            .with_buffer("out", Buffer::zeroed(S::U32, 8))
            .with_buffer("lock", Buffer::zeroed(S::U32, 1))
            .with_buffer("flag", Buffer::zeroed(S::U32, 2))
            .with_buffer("guard", Buffer::zeroed(S::U32, 1))
            .with_buffer("seq", Buffer::zeroed(S::U32, 8)),
    )
}

pub fn atomic_scalar_ops() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("scalar_ops");
    let acc = kernel.buffer("acc", S::I32, Access::ReadWrite);
    let out = kernel.buffer("out", S::I32, Access::Write);
    let min_old = kernel.atomic_fetch(
        AtomicOp::Min,
        acc.at(lit_u32(0)),
        lit_int(S::I32, 4),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(out.at(lit_u32(0)), min_old);
    let max_old = kernel.atomic_fetch(
        AtomicOp::Max,
        acc.at(lit_u32(1)),
        lit_int(S::I32, 7),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(out.at(lit_u32(1)), max_old);
    let and_old = kernel.atomic_fetch(
        AtomicOp::And,
        acc.at(lit_u32(2)),
        lit_int(S::I32, 10),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(out.at(lit_u32(2)), and_old);
    let xor_old = kernel.atomic_fetch(
        AtomicOp::Xor,
        acc.at(lit_u32(3)),
        lit_int(S::I32, 6),
        Scope::Device,
        MemoryOrder::Relaxed,
    );
    kernel.store(out.at(lit_u32(3)), xor_old);
    let mut builder =
        ProgramBuilder::new("atomic_scalar_ops", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("acc", Buffer::from_i32(&[9, -3, 5, 12]))
            .with_buffer("out", Buffer::zeroed(S::I32, 4)),
    )
}

pub fn unsupported_fragments() -> (Program, Memory) {
    use radix_kir::ScratchInit;
    use radix_kir::fragment::{FragShape, FragmentSpec};

    let spec = FragmentSpec {
        elem: S::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let mut p = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    let partials = p.scratch("partials", S::F32, Size::lit(4), ScratchInit::Zero);
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::F32, Access::ReadWrite);
    k.range("lanes");
    k.scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Size::lit(4),
        Size::lit(4),
        radix_kir::fold::SlotOrder::Ascending,
        |_| lit_f32(1.0),
        |i| out.at(i),
    );
    let acc = k.frag_fill(spec, lit_f32(0.0));
    k.frag_store(acc, out.at(lit_u32(0)), lit_u32(8));
    k.bind(partials.load(lit_u32(0)));
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.stage(
        KernelBuilder::new("second").finish(),
        Launch::linear(Size::lit(1), Size::lit(1)),
    );
    (
        p.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, 1)),
    )
}

pub fn float_conversion_corpus() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("float_conversion_corpus");
    let floats = kernel.buffer("floats", S::F32, Access::Write);
    kernel.store(floats.at(lit_u32(0)), add(lit_f32(1.25), lit_f32(2.5)));
    let integers = kernel.buffer("integers", S::I32, Access::Write);
    kernel.store(
        integers.at(lit_u32(0)),
        convert_with(
            lit_f32(42.5),
            S::I32,
            StorePolicy::Saturating,
            radix_kir::ir::Rounding::NearestEven,
        ),
    );
    let mut builder = ProgramBuilder::new(
        "float_conversion_corpus",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("floats", Buffer::zeroed(S::F32, 1))
            .with_buffer("integers", Buffer::zeroed(S::I32, 1)),
    )
}

pub fn serial_fold_corpus() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("serial_fold_corpus");
    let out = kernel.buffer("out", S::I64, Access::Write);
    let sum = kernel.fold(
        FoldOp::Sum,
        S::I64,
        FoldScope::Serial,
        FoldOrder::defined(2),
        Size::lit(4),
        |_| lit_int(S::I64, 3),
    );
    kernel.store(out.at(lit_u32(0)), sum);
    let mut builder =
        ProgramBuilder::new("serial_fold_corpus", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I64, 1)),
    )
}

pub fn oracle_arithmetic_corpus() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("arithmetic_corpus");
    let out = kernel.buffer("out", S::I64, Access::Write);
    let cases = [
        Expr::arith(ArithOp::Add, lit_int(S::I32, 17), lit_int(S::I32, 5)),
        Expr::arith(ArithOp::Sub, lit_int(S::I32, 17), lit_int(S::I32, 5)),
        Expr::arith(ArithOp::Mul, lit_int(S::I32, 7), lit_int(S::I32, 5)),
        Expr::arith(ArithOp::Div, lit_int(S::I32, 17), lit_int(S::I32, 5)),
        Expr::arith(ArithOp::Rem, lit_int(S::I32, 17), lit_int(S::I32, 5)),
        Expr::arith(ArithOp::BitAnd, lit_int(S::I32, 13), lit_int(S::I32, 7)),
        Expr::arith(ArithOp::BitOr, lit_int(S::I32, 13), lit_int(S::I32, 7)),
        Expr::arith(ArithOp::BitXor, lit_int(S::I32, 13), lit_int(S::I32, 7)),
        Expr::arith(ArithOp::Shl, lit_int(S::I32, 3), lit_int(S::I32, 2)),
        Expr::arith(ArithOp::Shr, lit_int(S::I32, 12), lit_int(S::I32, 2)),
    ];
    for (index, value) in cases.into_iter().enumerate() {
        kernel.store(
            out.at(lit_u32(u32::try_from(index).expect("ten entries"))),
            value,
        );
    }
    let mut builder = ProgramBuilder::new(
        "oracle_arithmetic_corpus",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I64, 10)),
    )
}

pub fn oracle_control_corpus() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("mutable_control_corpus");
    let out = kernel.buffer("out", S::I32, Access::Write);
    let local = kernel.var(S::I32, lit_int(S::I32, 0));
    kernel.if_then(Expr::Const(Constant::Bool(true)), |kernel| {
        kernel.assign(local, lit_int(S::I32, 19));
    });
    kernel.store(out.at(lit_u32(0)), local.get());
    let mut builder = ProgramBuilder::new(
        "oracle_control_corpus",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I32, 1)),
    )
}

pub fn supported_program() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(out.at(lit_u32(0)), extent_of("out", 0));
    k.extent(&out, 0);
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 1))
            .with_extent("out", 0, 1),
    )
}

pub fn guarded_tail() -> (Program, Memory) {
    let mut k = KernelBuilder::new("copy");
    let input = k.buffer("in", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    let n = k.extent(&out, 0);
    let i = k.bind(add(mul(group_x(), group_size_x()), thread_x()));
    k.if_then(lt(i.clone(), n), |k| {
        k.store(out.at(i.clone()), input.load(i));
    });
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(
        k.finish(),
        Launch::linear(Size::lit(4), Size::extent("out", 0).div_ceil(Size::lit(4))),
    );
    let data: Vec<f32> = (0..10).map(|v| v as f32 + 0.5).collect();
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&data))
            .with_buffer("out", Buffer::from_bytes(S::F32, vec![0xaa; 40]))
            .with_extent("out", 0, 10),
    )
}

pub fn thread_group_ids() -> (Program, Memory) {
    let mut k = KernelBuilder::new("ids");
    let out = k.buffer("out", S::U32, Access::Write);
    let tx = k.bind(thread_x());
    let ty = k.bind(thread_id(radix_kir::ir::Axis::Y));
    let tz = k.bind(thread_id(radix_kir::ir::Axis::Z));
    let gx = k.bind(group_id(radix_kir::ir::Axis::X));
    let gz = k.bind(group_id(radix_kir::ir::Axis::Z));
    let size_y = k.bind(group_size(radix_kir::ir::Axis::Y));
    let thread_linear = k.bind(add(tx, mul(lit_u32(3), add(ty.clone(), mul(size_y, tz)))));
    let group_linear = k.bind(add(gx, mul(lit_u32(2), gz)));
    let lane = k.bind(add(mul(group_linear, lit_u32(12)), thread_linear));
    k.store(out.at(lane.clone()), lane);
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(
        k.finish(),
        Launch {
            workgroup: [Size::lit(3), Size::lit(2), Size::lit(2)],
            grid: [Size::lit(2), Size::lit(1), Size::lit(2)],
        },
    );
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 48)),
    )
}

pub fn scalar_parameters_and_extents() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    let rows = k.extent(&a, 0);
    let cols = k.extent(&a, 1);
    let scale = k.scalar("scale", S::U32);
    k.store(
        out.at(lit_u32(0)),
        add(mul(rows, lit_u32(1000)), mul(cols, scale)),
    );
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("a", Buffer::from_u32(&[]))
            .with_buffer("out", Buffer::zeroed(S::U32, 1))
            .with_extent("a", 0, 7)
            .with_extent("a", 1, 5)
            .with_scalar("scale", radix_kir_oracle::Value::Int(3)),
    )
}

pub fn var_assign_if_return() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    let acc = k.var(S::U32, lit_u32(0));
    k.for_range(lit_u32(0), lit_u32(10), Size::lit(3), |k, i| {
        k.assign(acc, add(acc.get(), i));
    });
    k.store(out.at(lit_u32(0)), acc.get());
    k.if_else(
        gt(acc.get(), lit_u32(10)),
        |k| k.store(out.at(lit_u32(1)), lit_u32(1)),
        |k| k.store(out.at(lit_u32(1)), lit_u32(2)),
    );
    k.if_then(eq(acc.get(), lit_u32(18)), KernelBuilder::return_);
    k.store(out.at(lit_u32(2)), lit_u32(99));
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 3)),
    )
}

pub fn loop_break() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    let n = k.var(S::U32, lit_u32(1));
    k.loop_(|k| {
        k.assign(n, mul(n.get(), lit_u32(2)));
        k.if_then(ge(n.get(), lit_u32(100)), KernelBuilder::break_);
    });
    k.store(out.at(lit_u32(0)), n.get());
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn integer_divide_by_zero() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::I32, Access::Write);
    kernel.store(out.at(lit_u32(0)), lit_i32(1));
    kernel.store(out.at(lit_u32(1)), div(lit_i32(1), lit_i32(0)));
    kernel.store(out.at(lit_u32(2)), lit_i32(3)); // not reached
    let mut builder = ProgramBuilder::new(
        "integer_divide_by_zero",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I32, 3)),
    )
}

pub fn integer_u8_exact_arithmetic() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::U8, Access::Write);
    let sum = kernel.bind(add(lit_int(S::U8, 200), lit_int(S::U8, 100)));
    kernel.store_with(
        out.at(lit_u32(0)),
        div(sum.clone(), lit_int(S::U8, 2)),
        radix_kir::types::AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    kernel.store_with(
        out.at(lit_u32(1)),
        sum,
        radix_kir::types::AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    let mut builder = ProgramBuilder::new(
        "integer_u8_exact_arithmetic",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U8, 2)),
    )
}

pub fn float_arithmetic_nan() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::F32, Access::Write);
    let flags = kernel.buffer("flags", S::U32, Access::Write);
    kernel.store(out.at(lit_u32(0)), div(lit_f32(1.0), lit_f32(3.0)));
    kernel.store(out.at(lit_u32(1)), div(lit_f32(1.0), lit_f32(0.0)));
    let nan = kernel.bind(sub(lit_f32(f32::INFINITY), lit_f32(f32::INFINITY)));
    for (slot, cond) in [
        eq(nan.clone(), nan.clone()),
        ne(nan.clone(), nan.clone()),
        lt(nan.clone(), lit_f32(1.0)),
        ge(nan.clone(), lit_f32(1.0)),
    ]
    .into_iter()
    .enumerate()
    {
        kernel.store(
            flags.at(lit_u32(slot as u32)),
            select(cond, lit_u32(1), lit_u32(0)),
        );
    }
    let mut builder = ProgramBuilder::new(
        "float_arithmetic_nan",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::F32, 2))
            .with_buffer("flags", Buffer::zeroed(S::U32, 4)),
    )
}

pub fn fma_rounding_case() -> (Program, Memory) {
    let a = 1.0f32 + 2f32.powi(-12);
    let c = -(1.0f32 + 2f32.powi(-11));
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::F32, Access::Write);
    kernel.store(out.at(lit_u32(0)), fma(lit_f32(a), lit_f32(a), lit_f32(c)));
    kernel.store(
        out.at(lit_u32(1)),
        add(mul(lit_f32(a), lit_f32(a)), lit_f32(c)),
    );
    let mut builder =
        ProgramBuilder::new("fma_rounding_case", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, 2)),
    )
}

pub fn reference_fma_and_sqrt() -> (Program, Memory) {
    let a = 1.0f32 + 2f32.powi(-12);
    let c = -(1.0f32 + 2f32.powi(-11));
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::F32, Access::Write);
    kernel.store(
        out.at(lit_u32(0)),
        add(mul(lit_f32(a), lit_f32(a)), lit_f32(c)),
    );
    kernel.store(
        out.at(lit_u32(1)),
        math1(radix_kir::ir::MathFn::Sqrt, lit_f32(2.0)),
    );
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, 2)),
    )
}

pub fn envelope_signed_division() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("envelope_signed_division");
    let out = kernel.buffer("out", S::U64, Access::Write);
    kernel.store(
        out.at(lit_u32(0)),
        convert(
            div(lit_int(S::I64, i128::from(i64::MIN)), lit_int(S::I64, -1)),
            S::U64,
        ),
    );
    let mut builder = ProgramBuilder::new(
        "envelope_signed_division",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U64, 1)),
    )
}

pub fn conversion_policy_rounding() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let ints = kernel.buffer("ints", S::I32, Access::Write);
    let floats = kernel.buffer("floats", S::F32, Access::Write);
    kernel.store(ints.at(lit_u32(0)), convert(lit_f32(-2.9), S::I32));
    kernel.store(
        ints.at(lit_u32(1)),
        convert_with(
            lit_f32(1.0e20),
            S::I32,
            StorePolicy::Saturating,
            radix_kir::ir::Rounding::NearestEven,
        ),
    );
    kernel.store(
        ints.at(lit_u32(2)),
        convert_with(
            lit_f32(f32::NAN),
            S::I32,
            StorePolicy::Saturating,
            radix_kir::ir::Rounding::NearestEven,
        ),
    );
    kernel.store(
        floats.at(lit_u32(0)),
        convert_with(
            lit_int(S::I32, (1 << 24) + 3),
            S::F32,
            StorePolicy::Plain,
            radix_kir::ir::Rounding::NearestEven,
        ),
    );
    kernel.store(
        floats.at(lit_u32(1)),
        convert_with(
            lit_int(S::I32, (1 << 24) + 3),
            S::F32,
            StorePolicy::Plain,
            radix_kir::ir::Rounding::TowardZero,
        ),
    );
    kernel.store(
        floats.at(lit_u32(2)),
        convert_with(
            lit_f64(1.0 + 2f64.powi(-24) + 2f64.powi(-40)),
            S::F32,
            StorePolicy::Plain,
            radix_kir::ir::Rounding::TowardZero,
        ),
    );
    let mut builder = ProgramBuilder::new(
        "conversion_policy_rounding",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("ints", Buffer::zeroed(S::I32, 3))
            .with_buffer("floats", Buffer::zeroed(S::F32, 3)),
    )
}

pub fn plain_store_u8_overflow() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::U8, Access::Write);
    kernel.store(out.at(lit_u32(0)), lit_int(S::I32, 300));
    let mut builder = ProgramBuilder::new(
        "plain_store_u8_overflow",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U8, 1)),
    )
}

pub fn reference_atomic_adds() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("reference_atomic_adds");
    let acc = kernel.buffer("acc", S::F32, Access::ReadWrite);
    let old = kernel.buffer("old", S::F32, Access::Write);
    kernel.store(acc.at(lit_u32(0)), lit_f32(3.0));
    for i in 0..2 {
        let value = kernel.atomic_fetch(
            AtomicOp::Add,
            acc.at(lit_u32(0)),
            lit_f32(0.5),
            Scope::Device,
            MemoryOrder::Relaxed,
        );
        kernel.store(old.at(lit_u32(i)), value);
    }
    let mut builder = ProgramBuilder::new(
        "reference_atomic_adds",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("acc", Buffer::from_f32(&[99.0]))
            .with_buffer("old", Buffer::zeroed(S::F32, 2)),
    )
}

pub fn reference_chain_loads() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let input = kernel.buffer("in", S::F32, Access::Read);
    let out = kernel.buffer("out", S::F32, Access::ReadWrite);
    let x = input.load(lit_u32(0));
    kernel.store(out.at(lit_u32(0)), div(lit_f32(1.0), x));
    kernel.store(out.at(lit_u32(1)), mul(out.load(lit_u32(0)), lit_f32(3.0)));
    let mut builder = ProgramBuilder::new(
        "reference_chain_loads",
        &Target::metal(),
        KernelTier::Default,
    );
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&[3.0]))
            .with_buffer("out", Buffer::zeroed(S::F32, 2)),
    )
}

pub fn reference_fence() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("k");
    let out = kernel.buffer("out", S::U32, Access::ReadWrite);
    kernel.store(out.at(lit_u32(0)), lit_u32(42));
    kernel.fence(Scope::Device, MemoryOrder::Acquire);
    kernel.store(out.at(lit_u32(1)), out.load(lit_u32(0)));
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 2)),
    )
}

pub fn blocked_scan_cases() -> Vec<(Program, Memory)> {
    [ScanOp::Sum, ScanOp::Product]
        .into_iter()
        .flat_map(|op| {
            [ScanTotal::Inclusive, ScanTotal::Exclusive]
                .into_iter()
                .flat_map(move |total| {
                    [
                        radix_kir::fold::SlotOrder::Ascending,
                        radix_kir::fold::SlotOrder::Halving,
                    ]
                    .into_iter()
                    .map(move |carry| blocked_scan_case(op, total, carry))
                })
        })
        .collect()
}

fn single_stage(kernel: radix_kir::Kernel, launch: Launch) -> Program {
    let mut builder = ProgramBuilder::new("t", &Target::metal(), KernelTier::Default);
    builder.stage(kernel, launch);
    builder.build()
}

fn single_lane() -> Launch {
    Launch::linear(Size::lit(1), Size::lit(1))
}

pub fn loop_without_end() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    k.loop_(|k| {
        k.bind(lit_u32(1));
    });
    (single_stage(k.finish(), single_lane()), Memory::new())
}

pub fn for_step_zero() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    k.for_range(lit_u32(0), lit_u32(4), Size::lit(0), |_, _| {});
    (single_stage(k.finish(), single_lane()), Memory::new())
}

pub fn int_binary(
    values: &[(i32, i32)],
    op: fn(radix_kir::Expr, radix_kir::Expr) -> radix_kir::Expr,
) -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::I32, Access::Write);
    for (index, (a, b)) in values.iter().enumerate() {
        k.store(out.at(lit_u32(index as u32)), op(lit_i32(*a), lit_i32(*b)));
    }
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I32, values.len())),
    )
}

pub fn int_binary_cases() -> Vec<(&'static str, Program, Memory)> {
    use radix_kir::build::expr::{bit_and, bit_or, bit_xor, div, rem, shl, shr};
    vec![
        {
            let (p, m) = int_binary(&[(7, 2), (-7, 2), (7, -2), (-7, -2)], div);
            ("int_div", p, m)
        },
        {
            let (p, m) = int_binary(&[(7, 2), (-7, 2), (7, -2), (-7, -2)], rem);
            ("int_rem", p, m)
        },
        {
            let (p, m) = int_binary(&[(3, 4)], shl);
            ("int_shl", p, m)
        },
        {
            let (p, m) = int_binary(&[(-48, 4), (-1, 100), (5, 100)], shr);
            ("int_shr", p, m)
        },
        {
            let (p, m) = int_binary(&[(0b1100, 0b1010)], bit_and);
            ("int_and", p, m)
        },
        {
            let (p, m) = int_binary(&[(0b1100, 0b1010)], bit_or);
            ("int_or", p, m)
        },
        {
            let (p, m) = int_binary(&[(0b1100, 0b1010)], bit_xor);
            ("int_xor", p, m)
        },
    ]
}

pub fn bit_not_and_neg() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::I32, Access::Write);
    k.store(out.at(lit_u32(0)), bit_not(lit_i32(250)));
    k.store(out.at(lit_u32(1)), neg(lit_i32(5)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::I32, 2)),
    )
}

pub fn math_host_std() -> (Program, Memory) {
    use radix_kir::ir::MathFn;
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::F32, Access::Write);
    let cases = [
        (MathFn::Abs, -2.5f32),
        (MathFn::Floor, -2.5),
        (MathFn::Ceil, -2.5),
        (MathFn::Trunc, -2.5),
        (MathFn::Sqrt, 2.0),
        (MathFn::Rsqrt, 4.0),
        (MathFn::Exp, 1.0),
        (MathFn::Exp2, 3.0),
        (MathFn::Log, 10.0),
        (MathFn::Log2, 8.0),
        (MathFn::Sin, 1.0),
        (MathFn::Cos, 1.0),
        (MathFn::Tanh, 0.5),
    ];
    for (slot, (func, x)) in cases.iter().enumerate() {
        k.store(out.at(lit_u32(slot as u32)), math1(*func, lit_f32(*x)));
    }
    k.store(
        out.at(lit_u32(cases.len() as u32)),
        math2(MathFn::Pow, lit_f32(2.0), lit_f32(10.0)),
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::F32, cases.len() + 1)),
    )
}

pub fn bf16_widen_round() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::Bf16, Access::Read);
    let wide = k.buffer("wide", S::F32, Access::Write);
    let narrow = k.buffer("narrow", S::Bf16, Access::Write);
    k.store(wide.at(lit_u32(0)), input.load(lit_u32(0)));
    k.store(narrow.at(lit_u32(0)), lit_f32(f32::from_bits(0x3f81_8000)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_bytes(S::Bf16, vec![0x80, 0x3f]))
            .with_buffer("wide", Buffer::zeroed(S::F32, 1))
            .with_buffer("narrow", Buffer::zeroed(S::Bf16, 1)),
    )
}

pub fn raw_bits_width() -> (Program, Memory) {
    let b8 = |v: i128| lit_int(S::B8, v);
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::B8, Access::Write);
    let flags = k.buffer("flags", S::U32, Access::Write);
    k.store(out.at(lit_u32(0)), shl(b8(0b1100_0001), lit_i32(1)));
    k.store(out.at(lit_u32(1)), shl(b8(0xff), lit_i32(8)));
    k.store(out.at(lit_u32(2)), shr(b8(0x80), lit_i32(7)));
    k.store(out.at(lit_u32(3)), bit_not(b8(5)));
    k.store(out.at(lit_u32(4)), bit_xor(b8(0xff), b8(0x0f)));
    k.store(
        flags.at(lit_u32(0)),
        select(gt(b8(0x80), b8(0x7f)), lit_u32(1), lit_u32(0)),
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::B8, 5))
            .with_buffer("flags", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn raw_bits_add() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::B8, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        add(lit_int(S::B8, 1), lit_int(S::B8, 1)),
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::B8, 1)),
    )
}

pub fn raw_bits_negative_shift() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::B8, Access::Write);
    k.store(out.at(lit_u32(0)), shl(lit_int(S::B8, 1), lit_i32(-1)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::B8, 1)),
    )
}

pub fn select_short_circuit() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        select(lit_bool(false), input.load(lit_u32(9)), lit_u32(5)),
    );
    let guarded = and(
        lt(lit_u32(9), lit_u32(2)),
        eq(input.load(lit_u32(9)), lit_u32(0)),
    );
    k.store(out.at(lit_u32(1)), select(guarded, lit_u32(1), lit_u32(2)));
    let either = or(lit_bool(true), eq(input.load(lit_u32(9)), lit_u32(0)));
    k.store(out.at(lit_u32(2)), select(either, lit_u32(3), lit_u32(4)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 3))
            .with_buffer("in", Buffer::from_u32(&[1, 2])),
    )
}

pub fn wide_load_store() -> (Program, Memory) {
    use radix_kir::param::AlignFact;
    use radix_kir::types::AccessWidth;
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    let quad = k.bind(load_wide(
        input.at(lit_u32(4)),
        AccessWidth::W4,
        AlignFact::Bytes(16),
    ));
    k.store(out.at(lit_u32(0)), extract(quad.clone(), 2));
    k.store_with(
        out.at(lit_u32(1)),
        quad,
        AccessWidth::W4,
        StorePolicy::Plain,
    );
    let data: Vec<f32> = (0..8).map(|v| v as f32).collect();
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&data))
            .with_buffer("out", Buffer::zeroed(S::F32, 5)),
    )
}

pub fn out_of_bounds_read() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(out.at(lit_u32(0)), input.load(lit_u32(2)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 1))
            .with_buffer("in", Buffer::from_u32(&[1, 2])),
    )
}

pub fn out_of_bounds_negative_index() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(out.at(lit_i32(-1)), lit_u32(1));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn missing_extent() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    let n = k.extent(&a, 0);
    k.store(out.at(lit_u32(0)), n);
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn missing_scalar() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    k.buffer("out", S::U32, Access::Write);
    let s = k.scalar("s", S::U32);
    k.bind(s);
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn unknown_buffer() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(out.at(lit_u32(0)), lit_u32(1));
    (single_stage(k.finish(), single_lane()), Memory::new())
}

pub fn fault_lowest_lane() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    let lane = k.bind(thread_x());
    k.store(out.at(lane.clone()), lit_u32(1));
    k.if_then(ge(lane.clone(), lit_u32(2)), |k| {
        k.fault(9, Some(lane.clone()))
    });
    k.store(out.at(add(lane, lit_u32(4))), lit_u32(2));
    (
        single_stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1))),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 8)),
    )
}

pub fn windowed_lane_fault(first_half: bool) -> (Program, Memory) {
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    let window = k.range("lanes");
    let first = extract(window, 0);
    let local = k.bind(thread_x());
    let lane = k.bind(add(first, local));
    k.store(out.at(lane.clone()), lit_u32(1));
    k.if_then(ge(lane.clone(), lit_u32(5)), |k| {
        k.fault(9, Some(lane.clone()))
    });
    let mut p = single_stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    p.stages[0].span = StageSpan::SplitLanes {
        range: "lanes".into(),
        lanes: Size::lit(8),
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(32),
        }],
        reads: Vec::new(),
    };
    let (first, count) = if first_half { (0, 4) } else { (4, 8) };
    (
        p,
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 8))
            .with_range("lanes", first, count),
    )
}

pub fn defined_order_not_left_to_right() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(2),
        Size::lit(4),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&[1.0e8, 1.0, -1.0e8, 1.0]))
            .with_buffer("out", Buffer::zeroed(S::F32, 1)),
    )
}

pub fn exact_f64_sum() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::F64, Access::Write);
    let values: [f64; 4] = [1.0e16, 1.0, -1.0e16, 1.0];
    let input = k.buffer("in", S::F64, Access::Read);
    let sum = k.fold(
        FoldOp::Sum,
        S::F64,
        FoldScope::Serial,
        FoldOrder::defined(1),
        Size::lit(4),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_bytes(S::F64, bytes))
            .with_buffer("out", Buffer::zeroed(S::F64, 1)),
    )
}

pub fn reference_integer_buffers() -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    k.store(out.at(lit_u32(0)), add(lit_u32(40), lit_u32(2)));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new().with_buffer("out", Buffer::zeroed(S::U32, 1)),
    )
}

pub fn mul_hi_i64_u64() -> (Program, Memory) {
    let mut k = KernelBuilder::new("mulhi");
    let out_s = k.buffer("out_s", S::I64, Access::Write);
    let out_u = k.buffer("out_u", S::U64, Access::Write);
    k.store(
        out_s.at(lit_u32(0)),
        mul_hi(lit_int(S::I64, -1), lit_int(S::I64, 1)),
    );
    k.store(
        out_s.at(lit_u32(1)),
        mul_hi(
            lit_int(S::I64, i128::from(i64::MIN)),
            lit_int(S::I64, i128::from(i64::MIN)),
        ),
    );
    k.store(
        out_s.at(lit_u32(2)),
        mul_hi(lit_int(S::I64, i128::from(i64::MIN)), lit_int(S::I64, 2)),
    );
    k.store(
        out_u.at(lit_u32(0)),
        mul_hi(
            lit_int(S::U64, i128::from(u64::MAX)),
            lit_int(S::U64, i128::from(u64::MAX)),
        ),
    );
    k.store(
        out_u.at(lit_u32(1)),
        mul_hi(lit_int(S::U64, i128::from(u64::MAX)), lit_int(S::U64, 2)),
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out_s", Buffer::zeroed(S::I64, 3))
            .with_buffer("out_u", Buffer::zeroed(S::U64, 2)),
    )
}

pub fn constants_block(block: bool) -> (Program, Memory) {
    use radix_kir::ir::Expr;
    use radix_kir::param::{ConstantSlot, Param};
    let mut k = KernelBuilder::new("constant_equivalence");
    k.buffer("a", S::U32, Access::Read);
    k.buffer("b", S::U32, Access::Read);
    k.buffer("c", S::U32, Access::Read);
    let out = k.buffer("out", S::U32, Access::Write);
    if block {
        k.param(Param::Constants {
            name: "cfg".into(),
            slots: vec![
                ConstantSlot::Window("window".into()),
                ConstantSlot::SlabOrigin { buffer: "a".into() },
                ConstantSlot::SlabOrigin { buffer: "b".into() },
                ConstantSlot::SlabOrigin { buffer: "c".into() },
            ],
        });
    } else {
        k.range("window");
        k.slab_origin("a");
        k.slab_origin("b");
        k.slab_origin("c");
    }
    let vectors = [
        Expr::RangeOf("window".into()),
        Expr::SlabOriginOf("a".into()),
        Expr::SlabOriginOf("b".into()),
        Expr::SlabOriginOf("c".into()),
    ];
    for (i, v) in vectors.into_iter().enumerate() {
        k.store(
            out.at(lit_u32(i as u32)),
            radix_kir::build::expr::convert(
                Expr::Extract {
                    vector: Box::new(v),
                    lane: 0,
                },
                radix_kir::ScalarType::U32,
            ),
        );
    }
    let mem = if block {
        let mut bytes = Vec::new();
        for w in [5u32, 7, 11, 0, 13, 0, 17, 0, 19, 0, 23, 0, 29, 0] {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 4))
            .with_constants("cfg", bytes)
    } else {
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 4))
            .with_range("window", 5, 7)
            .with_slab_origin("a", 11, 13)
            .with_slab_origin("b", 17, 19)
            .with_slab_origin("c", 23, 29)
    };
    (single_stage(k.finish(), single_lane()), mem)
}

pub fn serial_fold_defined_order() -> (Program, Memory) {
    let data: Vec<f32> = (0..300)
        .map(|i| (i as f32 * 0.37).sin() * 1.0e3 + 0.1)
        .collect();
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    k.extent(&input, 0);
    let count = Size::extent("in", 0);
    let sum = k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(128),
        count.clone(),
        |i| input.load(i),
    );
    let product = k.fold(
        FoldOp::Product,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(5),
        |i| add(lit_f32(1.0), mul(lit_f32(0.01), convert(i, S::F32))),
    );
    let max = k.fold(
        FoldOp::Max,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(8),
        count.clone(),
        |i| input.load(i),
    );
    let arg = k.fold(
        FoldOp::ArgMax,
        S::U32,
        FoldScope::Serial,
        FoldOrder::defined(8),
        count,
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    k.store(out.at(lit_u32(1)), product);
    k.store(out.at(lit_u32(2)), max);
    k.store(out.at(lit_u32(3)), convert(arg, S::F32));
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&data))
            .with_buffer("out", Buffer::zeroed(S::F32, 4))
            .with_extent("in", 0, 300),
    )
}

pub fn reference_fold(partials: u32) -> (Program, Memory) {
    let mut k = KernelBuilder::new("k");
    let input = k.buffer("in", S::F32, Access::Read);
    let out = k.buffer("out", S::F32, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(partials),
        Size::lit(7),
        |i| input.load(i),
    );
    let max = k.fold(
        FoldOp::Max,
        S::F32,
        FoldScope::Serial,
        FoldOrder::defined(partials),
        Size::lit(7),
        |i| input.load(i),
    );
    let arg = k.fold(
        FoldOp::ArgMin,
        S::U32,
        FoldScope::Serial,
        FoldOrder::defined(partials),
        Size::lit(7),
        |i| input.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    k.store(out.at(lit_u32(1)), max);
    k.store(out.at(lit_u32(2)), convert(arg, S::F32));
    let data = [1.0e8f32, 1.0, -1.0e8, 1.0, 0.25, -0.25, 1.0e-3];
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("in", Buffer::from_f32(&data))
            .with_buffer("out", Buffer::zeroed(S::F32, 3)),
    )
}

pub fn reference_fold_cases() -> Vec<(&'static str, Program, Memory)> {
    [1, 2, 4, 128]
        .into_iter()
        .map(|p| {
            let (program, memory) = reference_fold(p);
            let name = match p {
                1 => "reference_fold_1",
                2 => "reference_fold_2",
                4 => "reference_fold_4",
                _ => "reference_fold_128",
            };
            (name, program, memory)
        })
        .collect()
}

pub fn integer_folds() -> (Program, Memory) {
    let mut k = KernelBuilder::new("ifold");
    let xs = k.buffer("xs", S::I32, Access::Read);
    let out = k.buffer("out", S::I64, Access::Write);
    let sum = k.fold(
        FoldOp::Sum,
        S::I64,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(5),
        |i| xs.load(i),
    );
    let prod = k.fold(
        FoldOp::Product,
        S::I64,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(5),
        |i| xs.load(i),
    );
    let max = k.fold(
        FoldOp::Max,
        S::I32,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(5),
        |i| xs.load(i),
    );
    let min = k.fold(
        FoldOp::Min,
        S::I32,
        FoldScope::Serial,
        FoldOrder::defined(4),
        Size::lit(5),
        |i| xs.load(i),
    );
    k.store(out.at(lit_u32(0)), sum);
    k.store(out.at(lit_u32(1)), prod);
    k.store(out.at(lit_u32(2)), max);
    k.store(out.at(lit_u32(3)), min);
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("xs", Buffer::from_i32(&[-3, 2, 5, -1, 4]))
            .with_buffer("out", Buffer::zeroed(S::I64, 4)),
    )
}

pub fn word_and_overflow_nodes() -> (Program, Memory) {
    use radix_kir::build::expr::{overflows, word};
    use radix_kir::ir::WordOp;
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", S::U32, Access::Write);
    let flag = k.buffer("flag", S::Bool, Access::Write);
    k.store(
        out.at(lit_u32(0)),
        word(WordOp::Add, S::U32, lit_u32(u32::MAX), lit_u32(2)),
    );
    k.store(
        flag.at(lit_u32(0)),
        overflows(
            WordOp::Mul,
            S::I64,
            lit_int(S::I64, i128::from(i64::MIN)),
            lit_int(S::I64, 2),
        ),
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::U32, 1))
            .with_buffer("flag", Buffer::zeroed(S::Bool, 1)),
    )
}

pub fn decimal_arithmetic() -> (Program, Memory) {
    use radix_kir::decimal::DecimalRounding;
    use radix_kir::ir::{CompareOp, DecimalOp, Expr};
    let mut k = KernelBuilder::new("dec");
    let out = k.buffer("out", S::I64, Access::Write);
    let flags = k.buffer("flags", S::Bool, Access::Write);
    let a = k.bind(Expr::Decimal {
        op: DecimalOp::Widen,
        args: vec![lit_int(S::I64, 150_000_000)],
    });
    let b = k.bind(Expr::Decimal {
        op: DecimalOp::Widen,
        args: vec![lit_int(S::I64, 225_000_000)],
    });
    let acc = k.var(
        radix_kir::types::Type::Decimal128,
        Expr::Decimal {
            op: DecimalOp::Add,
            args: vec![a, b],
        },
    );
    let two = k.bind(Expr::Decimal {
        op: DecimalOp::FromInt,
        args: vec![lit_int(S::I64, 2)],
    });
    k.assign(
        acc,
        Expr::Decimal {
            op: DecimalOp::Mul,
            args: vec![acc.get(), two.clone()],
        },
    );
    let stored = k.bind(Expr::Decimal {
        op: DecimalOp::Store,
        args: vec![acc.get()],
    });
    k.store(
        out.at(lit_u32(0)),
        Expr::Decimal {
            op: DecimalOp::Mantissa(S::I64),
            args: vec![stored.clone()],
        },
    );
    let rounded = k.bind(Expr::Decimal {
        op: DecimalOp::ToInt {
            mode: DecimalRounding::HalfEven,
            to: S::I64,
        },
        args: vec![acc.get()],
    });
    k.store(
        out.at(lit_u32(1)),
        Expr::Decimal {
            op: DecimalOp::Mantissa(S::I64),
            args: vec![rounded],
        },
    );
    let zero = k.bind(Expr::Decimal {
        op: DecimalOp::FromInt,
        args: vec![lit_int(S::I64, 0)],
    });
    let div_zero = k.bind(Expr::Decimal {
        op: DecimalOp::Div,
        args: vec![acc.get(), zero],
    });
    k.store(
        flags.at(lit_u32(0)),
        Expr::Decimal {
            op: DecimalOp::IsBad,
            args: vec![stored],
        },
    );
    k.store(
        flags.at(lit_u32(1)),
        Expr::Decimal {
            op: DecimalOp::IsBad,
            args: vec![div_zero],
        },
    );
    k.store(
        flags.at(lit_u32(2)),
        Expr::Decimal {
            op: DecimalOp::Compare(CompareOp::Gt),
            args: vec![acc.get(), two],
        },
    );
    (
        single_stage(k.finish(), single_lane()),
        Memory::new()
            .with_buffer("out", Buffer::zeroed(S::I64, 2))
            .with_buffer("flags", Buffer::zeroed(S::Bool, 3)),
    )
}
