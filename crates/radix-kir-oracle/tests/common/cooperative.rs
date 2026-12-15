//! Cooperative-program fixtures shared with the legalization differential table.
use radix_kir::build::expr::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::{FoldOp, FoldScope, SlotOrder};
use radix_kir::param::Access;
use radix_kir::scan::{ScanOp, ScanTotal};
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

pub fn routine_stage() -> (Program, Memory) {
    use radix_kir::program::{RoutineCall, RoutineOp, StageSpan};
    let call = RoutineCall {
        name: "gemm_f32".into(),
        params: vec![
            radix_kir::param::Param::buffer("left", ScalarType::F32, Access::Read),
            radix_kir::param::Param::buffer("right", ScalarType::F32, Access::Read),
            radix_kir::param::Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "left".into(),
            right: "right".into(),
            out: "out".into(),
            m: Size::lit(4),
            k: Size::lit(4),
            n: Size::lit(4),
        },
    };
    let mut builder = ProgramBuilder::new("gemm", &Target::metal(), KernelTier::Default);
    builder.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    builder.span(StageSpan::default());
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 16)),
    )
}

fn blocked(op: ScanOp, total: ScanTotal, carry: SlotOrder) -> (Program, Memory) {
    crate::common::oracle::blocked_scan_case(op, total, carry)
}

pub fn blocked_sum_inclusive_ascending() -> (Program, Memory) {
    blocked(ScanOp::Sum, ScanTotal::Inclusive, SlotOrder::Ascending)
}
pub fn blocked_sum_inclusive_halving() -> (Program, Memory) {
    blocked(ScanOp::Sum, ScanTotal::Inclusive, SlotOrder::Halving)
}
pub fn blocked_sum_exclusive_ascending() -> (Program, Memory) {
    blocked(ScanOp::Sum, ScanTotal::Exclusive, SlotOrder::Ascending)
}
pub fn blocked_sum_exclusive_halving() -> (Program, Memory) {
    blocked(ScanOp::Sum, ScanTotal::Exclusive, SlotOrder::Halving)
}
pub fn blocked_product_inclusive_ascending() -> (Program, Memory) {
    blocked(ScanOp::Product, ScanTotal::Inclusive, SlotOrder::Ascending)
}
pub fn blocked_product_inclusive_halving() -> (Program, Memory) {
    blocked(ScanOp::Product, ScanTotal::Inclusive, SlotOrder::Halving)
}
pub fn blocked_product_exclusive_ascending() -> (Program, Memory) {
    blocked(ScanOp::Product, ScanTotal::Exclusive, SlotOrder::Ascending)
}
pub fn blocked_product_exclusive_halving() -> (Program, Memory) {
    blocked(ScanOp::Product, ScanTotal::Exclusive, SlotOrder::Halving)
}

pub fn cooperative_defined_fold() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("fold");
    let out = kernel.buffer("out", ScalarType::F32, Access::Write);
    let data = kernel.shared("input", ScalarType::F32, Size::lit(4));
    kernel.store(
        data.at(thread_x()),
        select(
            eq(thread_x(), lit_u32(0)),
            lit_f32(1.0e8),
            select(eq(thread_x(), lit_u32(2)), lit_f32(-1.0e8), lit_f32(1.0)),
        ),
    );
    kernel.barrier();
    let sum = kernel.fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Workgroup,
        radix_kir::fold::FoldOrder::defined(2),
        Size::lit(4),
        |i| data.load(i),
    );
    kernel.store(out.at(thread_x()), sum);
    let mut builder = ProgramBuilder::new("cooperative", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn shared_barrier_publish() -> (Program, Memory) {
    let mut kernel = KernelBuilder::new("shared_barrier");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let tile = kernel.shared("tile", ScalarType::U32, Size::lit(4));
    kernel.store(tile.at(thread_x()), thread_x());
    kernel.barrier();
    kernel.store(out.at(thread_x()), tile.load(thread_x()));
    let mut builder = ProgramBuilder::new("cooperative", &Target::metal(), KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, 4)),
    )
}

fn program(kernel: radix_kir::Kernel, threads: u64, groups: u64) -> (Program, Memory) {
    let mut builder = ProgramBuilder::new("cooperative", &Target::metal(), KernelTier::Default);
    builder.stage(
        kernel,
        Launch::linear(Size::lit(threads), Size::lit(groups)),
    );
    (builder.build(), Memory::new())
}

pub fn nested_loop_barriers() -> (Program, Memory) {
    let mut k = KernelBuilder::new("rotate");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let tile = k.shared("tile", ScalarType::F32, Size::lit(4));
    let private = k.private("tile", ScalarType::F32, Size::lit(1));
    k.store(private.at(lit_u32(0)), convert(thread_x(), ScalarType::F32));
    let round = k.var(ScalarType::U32, lit_u32(0));
    k.loop_(|k| {
        k.for_range(lit_u32(0), lit_u32(2), Size::lit(1), |k, _| {
            k.store(
                tile.at(thread_x()),
                add(
                    private.load(lit_u32(0)),
                    convert(group_x(), ScalarType::F32),
                ),
            );
            k.barrier();
            k.store(
                private.at(lit_u32(0)),
                tile.load(rem(add(thread_x(), lit_u32(1)), lit_u32(4))),
            );
            k.barrier();
        });
        k.assign(round, add(round.get(), lit_u32(1)));
        k.if_then(eq(round.get(), lit_u32(2)), KernelBuilder::break_);
    });
    k.store(
        out.at(add(mul(group_x(), lit_u32(4)), thread_x())),
        private.load(lit_u32(0)),
    );
    let (p, _) = program(k.finish(), 4, 2);
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 8)),
    )
}

pub fn defined_fold_scope(scope: FoldScope) -> (Program, Memory) {
    let mut k = KernelBuilder::new("fold");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let data = k.shared("input", ScalarType::F32, Size::lit(4));
    k.store(
        data.at(thread_x()),
        select(
            eq(thread_x(), lit_u32(0)),
            lit_f32(1.0e8),
            select(eq(thread_x(), lit_u32(2)), lit_f32(-1.0e8), lit_f32(1.0)),
        ),
    );
    k.barrier();
    let result = k.fold(
        FoldOp::Sum,
        ScalarType::F32,
        scope,
        radix_kir::fold::FoldOrder::defined(2),
        Size::lit(4),
        |i| data.load(i),
    );
    k.store(out.at(thread_x()), result);
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn scratch_rounding() -> (Program, Memory) {
    use radix_kir::ScratchInit;
    let mut builder = ProgramBuilder::new("stages", &Target::metal(), KernelTier::Default);
    let tmp = builder.scratch("out", ScalarType::F32, Size::lit(1), ScratchInit::Zero);
    let mut first = KernelBuilder::new("first");
    first.store(
        tmp.at(lit_u32(0)),
        add(add(tmp.load(lit_u32(0)), lit_f32(1.0e8)), lit_f32(1.0)),
    );
    builder.stage(first.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let mut second = KernelBuilder::new("second");
    let out = second.buffer("out", ScalarType::F32, Access::Write);
    second.store(
        out.at(lit_u32(0)),
        sub(tmp.load(lit_u32(0)), lit_f32(1.0e8)),
    );
    builder.stage(second.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 1)),
    )
}

/// Two-stage I64 scratch: one stage read-modify-write adds 41 to the zeroed
/// scratch slot, the next loads it into `out`. Integer counterpart of
/// `scratch_rounding`, covering integer scratch legalization parity.
pub fn scratch_corpus() -> (Program, Memory) {
    use radix_kir::ScratchInit;
    let mut builder = ProgramBuilder::new("scratch_corpus", &Target::metal(), KernelTier::Default);
    let scratch = builder.scratch("tmp", ScalarType::I64, Size::lit(1), ScratchInit::Zero);
    let mut first = KernelBuilder::new("scratch_first");
    first.store(
        scratch.at(lit_u32(0)),
        add(scratch.load(lit_u32(0)), lit_int(ScalarType::I64, 41)),
    );
    builder.stage(first.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let mut second = KernelBuilder::new("scratch_second");
    let out = second.buffer("out", ScalarType::I64, Access::Write);
    second.store(out.at(lit_u32(0)), scratch.load(lit_u32(0)));
    builder.stage(second.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    (
        builder.build(),
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1)),
    )
}

pub fn divergent_barrier() -> (Program, Memory) {
    let mut k = KernelBuilder::new("bad");
    k.if_then(eq(thread_x(), lit_u32(0)), KernelBuilder::barrier);
    let (p, _) = program(k.finish(), 4, 1);
    (p, Memory::new())
}

pub fn uninitialized_private() -> (Program, Memory) {
    let mut k = KernelBuilder::new("bad_private");
    let a = k.private("a", ScalarType::F32, Size::lit(1));
    k.bind(a.load(lit_u32(0)));
    let (p, _) = program(k.finish(), 1, 1);
    (p, Memory::new())
}

pub fn unsupported_second_stage() -> (Program, Memory) {
    let (mut p, _) = program(KernelBuilder::new("first").finish(), 1, 1);
    let mut k = KernelBuilder::new("unsupported_second");
    k.bind(subgroup_lane());
    p.stages.push(radix_kir::Stage {
        wide_buffers: Vec::new(),
        work: radix_kir::StageWork::Kernel(k.finish()),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: radix_kir::StageSpan::default(),
    });
    (p, Memory::new())
}

pub fn empty_counted_loop() -> (Program, Memory) {
    let mut k = KernelBuilder::new("empty");
    k.for_range(lit_u32(0), lit_u32(100), Size::lit(1), |_, _| {});
    let (p, _) = program(k.finish(), 1, 1);
    (p, Memory::new())
}

pub fn blocked_scan_cancellation() -> (Program, Memory) {
    let mut k = KernelBuilder::new("scan_cancellation");
    let data = k.buffer("data", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Size::lit(5),
        Size::lit(2),
        SlotOrder::Ascending,
        |i| data.load(i),
        |i| out.at(i),
    );
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new()
            .with_buffer("data", Buffer::from_f32(&[1.0e8, 1.0, -1.0e8, 1.0, 1.0]))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 5)),
    )
}

pub fn integer_scan_in_place() -> (Program, Memory) {
    let mut k = KernelBuilder::new("integer_scan");
    let data = k.buffer("data", ScalarType::I32, Access::ReadWrite);
    k.scan(
        ScanOp::Sum,
        ScanTotal::Exclusive,
        Size::lit(5),
        Size::lit(2),
        SlotOrder::Halving,
        |i| data.load(i),
        |i| data.at(i),
    );
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new().with_buffer("data", Buffer::from_i32(&[1, 2, 3, 4, 5])),
    )
}

pub fn early_exit_before_barrier(fault: bool) -> (Program, Memory) {
    let mut k = KernelBuilder::new("exit_before_barrier");
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        if fault { k.fault(9, None) } else { k.return_() }
    });
    k.barrier();
    program(k.finish(), 4, 1)
}

pub fn uninitialized_shared_or_private(private: bool) -> (Program, Memory) {
    let mut k = KernelBuilder::new("isolation");
    let a = if private {
        k.private("a", ScalarType::F32, Size::lit(1))
    } else {
        k.shared("a", ScalarType::F32, Size::lit(1))
    };
    if private {
        k.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.store(a.at(lit_u32(0)), lit_f32(3.0));
        });
    } else {
        k.if_then(eq(group_x(), lit_u32(0)), |k| {
            k.store(a.at(lit_u32(0)), lit_f32(3.0));
        });
    }
    k.bind(a.load(lit_u32(0)));
    program(k.finish(), 2, 2)
}

pub fn lane_dependent_scan() -> (Program, Memory) {
    let mut k = KernelBuilder::new("varying_scan");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scan(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Size::lit(4),
        Size::lit(2),
        SlotOrder::Ascending,
        |_| convert(thread_x(), ScalarType::F32),
        |i| out.at(i),
    );
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn counted_loop_break() -> (Program, Memory) {
    let mut k = KernelBuilder::new("counted_break");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let count = k.var(ScalarType::F32, lit_f32(0.0));
    k.for_range(lit_u32(0), lit_u32(2), Size::lit(1), |k, _| {
        k.for_range(lit_u32(0), lit_u32(4), Size::lit(1), |k, i| {
            k.if_then(eq(i, thread_x()), KernelBuilder::break_);
            k.assign(count, add(count.get(), lit_f32(1.0)));
        });
        k.assign(count, add(count.get(), lit_f32(10.0)));
    });
    k.barrier();
    k.store(out.at(thread_x()), count.get());
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::F32, 4)),
    )
}

pub fn integer_scan_case(
    op: ScanOp,
    total: ScanTotal,
    order: radix_kir::scan::ScanOrder,
    values: &[i32],
) -> (Program, Memory) {
    let len = values.len();
    let mut k = KernelBuilder::new("scan");
    let data = k.buffer("data", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    k.scan(
        op,
        total,
        Size::lit(u64::try_from(len).expect("test length fits")),
        Size::lit(1),
        SlotOrder::Ascending,
        |i| data.load(i),
        |i| out.at(i),
    );
    let mut kernel = k.finish();
    match kernel.body.last_mut() {
        Some(radix_kir::Stmt::Scan(scan)) => scan.order = order,
        _ => panic!("the scan is the kernel's last statement"),
    }
    let (p, _) = program(kernel, 4, 1);
    (
        p,
        Memory::new()
            .with_buffer("data", Buffer::from_i32(values))
            .with_buffer("out", Buffer::zeroed(ScalarType::I32, len)),
    )
}

pub fn float_scan_case(
    op: ScanOp,
    total: ScanTotal,
    order: radix_kir::scan::ScanOrder,
    values: &[f32],
) -> (Program, Memory) {
    let len = values.len();
    let mut k = KernelBuilder::new("scan");
    let data = k.buffer("data", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scan(
        op,
        total,
        Size::lit(u64::try_from(len).expect("test length fits")),
        Size::lit(1),
        SlotOrder::Ascending,
        |i| data.load(i),
        |i| out.at(i),
    );
    let mut kernel = k.finish();
    match kernel.body.last_mut() {
        Some(radix_kir::Stmt::Scan(scan)) => scan.order = order,
        _ => panic!("the scan is the kernel's last statement"),
    }
    let (p, _) = program(kernel, 4, 1);
    (
        p,
        Memory::new()
            .with_buffer("data", Buffer::from_f32(values))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, len)),
    )
}

pub fn workgroup_broadcast() -> (Program, Memory) {
    let mut k = KernelBuilder::new("broadcast");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let flag = k.shared("flag", ScalarType::U32, Size::lit(1));
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        k.store(flag.at(lit_u32(0)), lit_u32(7));
    });
    k.barrier();
    let value = k.bind(radix_kir::build::expr::workgroup_broadcast(
        flag.load(lit_u32(0)),
    ));
    k.store(out.at(thread_x()), value);
    let (p, _) = program(k.finish(), 4, 1);
    (
        p,
        Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, 4)),
    )
}
