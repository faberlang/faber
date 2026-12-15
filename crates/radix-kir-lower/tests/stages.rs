//! Program scratch shared by stages, and the `Range` window, through the
//! printers and (on a physical Metal device) against the oracle.
use radix_kir::build::expr::{add, eq, index, lit_u32, lt, mul, select, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::Expr;
use radix_kir::{
    Access, KernelTier, Launch, OwnedWrite, Program, ScalarType, ScratchInit, Size, StageSpan,
    Target, WriteTarget, validate,
};
use radix_kir_oracle::{Buffer, Memory, run};

const GROUPS: u32 = 8;
const PER_GROUP: u32 = 64;

/// validation step 1: thread 0 of workgroup `g` sums its 64 elements into scratch
/// `partials[g]`. validation step 2: one thread sums the partials into `out[0]`.
fn two_stage(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("staged_sum", target, KernelTier::Default);
    let partials = p.scratch(
        "partials",
        ScalarType::U32,
        Size::lit(u64::from(GROUPS)),
        ScratchInit::Zero,
    );
    let mut k = KernelBuilder::new("partials");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    k.if_then(eq(thread_x(), lit_u32(0)), |k| {
        let acc = k.var(ScalarType::U32, lit_u32(0));
        let group = radix_kir::build::expr::group_x();
        k.for_range(lit_u32(0), lit_u32(PER_GROUP), Size::lit(1), |k, i| {
            let at = index(add(mul(group.clone(), lit_u32(PER_GROUP)), i));
            k.assign(acc, index(add(acc.get(), x.load(at))));
        });
        k.store(partials.at(group), acc.get());
    });
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(32), Size::lit(u64::from(GROUPS))),
    );
    let mut k = KernelBuilder::new("total");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let acc = k.var(ScalarType::U32, lit_u32(0));
    k.for_range(lit_u32(0), lit_u32(GROUPS), Size::lit(1), |k, g| {
        k.assign(acc, index(add(acc.get(), partials.load(g))));
    });
    k.store(out.at(lit_u32(0)), acc.get());
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

/// Workgroup unit `first + group` writes `out[unit] = 2 * unit` when it is
/// below `min(end, count)`: the runtime's window contract.
fn windowed(target: &Target, count: u32) -> Program {
    let mut p = ProgramBuilder::new("windowed", target, KernelTier::Default);
    let mut k = KernelBuilder::new("windowed");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let window = k.range("window");
    let lane = |n| Expr::Extract {
        vector: Box::new(window.clone()),
        lane: n,
    };
    let unit = k.bind(index(add(lane(0), radix_kir::build::expr::group_x())));
    let end = k.bind(select(lt(lane(1), lit_u32(count)), lane(1), lit_u32(count)));
    k.if_then(lt(unit.clone(), end), |k| {
        k.if_then(eq(thread_x(), lit_u32(0)), |k| {
            k.store(out.at(unit.clone()), index(mul(unit, lit_u32(2))));
        });
    });
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(32), Size::lit(u64::from(count))),
    );
    p.span(StageSpan::SplitWorkgroups {
        range: "window".into(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target: WriteTarget::Buffer("out".into()),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(u64::from(count) * 4),
        }],
        reads: Vec::new(),
    });
    p.build()
}

fn staged_inputs() -> Memory {
    let x: Vec<u32> = (0..GROUPS * PER_GROUP).map(|i| i % 97).collect();
    let bytes = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    Memory::new()
        .with_buffer("x", Buffer::from_bytes(ScalarType::U32, bytes))
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 1))
}

#[test]
fn scratch_and_window_programs_validate_on_every_gpu_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let staged = two_stage(&target);
        assert_eq!(staged.scratch.len(), 1);
        validate(&staged, &target).unwrap();
        validate(&windowed(&target, 9), &target).unwrap();
    }
}

#[test]
fn the_oracle_sums_through_scratch_and_honours_the_window() {
    let mut m = staged_inputs();
    run(&two_stage(&Target::metal()), &mut m).unwrap();
    let want: u32 = (0..GROUPS * PER_GROUP).map(|i| i % 97).sum();
    assert_eq!(m.buffer("out").unwrap().bytes(), want.to_le_bytes());

    let mut m = Memory::new()
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 9))
        .with_range("window", 3, 7);
    run(&windowed(&Target::metal(), 9), &mut m).unwrap();
    let got: Vec<u32> = m
        .buffer("out")
        .unwrap()
        .bytes()
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, vec![0, 0, 0, 6, 8, 10, 12, 0, 0]);
}

#[test]
fn a_cooperative_split_is_reported_as_asserted() {
    let report = validate(&windowed(&Target::metal(), 9), &Target::metal()).unwrap();
    assert_eq!(report.asserted.len(), 1, "{report:?}");
}
