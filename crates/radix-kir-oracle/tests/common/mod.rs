//! Program constructors shared by the raw-oracle and legalization tests.
#![allow(
    dead_code,
    reason = "each integration test uses a different subset of fixtures"
)]

pub mod cooperative;
pub mod limits;
pub mod oracle;

use radix_kir::build::expr::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::SlotOrder;
use radix_kir::ir::{Rounding, StorePolicy};
use radix_kir::param::Access;
use radix_kir::scan::{ScanOp, ScanTotal};
use radix_kir::types::AccessWidth;
use radix_kir::{KernelTier, Launch, Program, ScalarType, Size, Target};

fn one_stage(kernel: radix_kir::Kernel, target: &Target, threads: u64) -> Program {
    let mut builder = ProgramBuilder::new("t", target, KernelTier::Default);
    builder.stage(kernel, Launch::linear(Size::lit(threads), Size::lit(1)));
    builder.build()
}

pub fn destination_policies() -> Program {
    let mut k = KernelBuilder::new("k");
    let wrap = k.buffer("wrap", ScalarType::U8, Access::Write);
    let sat = k.buffer("sat", ScalarType::U8, Access::Write);
    for (slot, value) in [300i128, -1, 255].into_iter().enumerate() {
        k.store_with(
            wrap.at(lit_u32(u32::try_from(slot).expect("three slots"))),
            lit_int(ScalarType::I32, value),
            AccessWidth::W1,
            StorePolicy::Wrapping,
        );
        k.store_with(
            sat.at(lit_u32(u32::try_from(slot).expect("three slots"))),
            lit_int(ScalarType::I32, value),
            AccessWidth::W1,
            StorePolicy::Saturating,
        );
    }
    one_stage(k.finish(), &Target::metal(), 1)
}

pub fn trapping_store_lowest_lane() -> Program {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U8, Access::Write);
    let lane = k.bind(thread_x());
    // Lanes 0..=2 fit; lanes 3 and 4 do not (300 + lane), lane 5 would not either but runs later.
    let value = k.bind(select(
        lt(lane.clone(), lit_u32(3)),
        lane.clone(),
        add(lit_u32(300), lane.clone()),
    ));
    k.store_with(
        out.at(lane.clone()),
        value,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    k.store(out.at(add(lane, lit_u32(6))), lit_u32(7));
    one_stage(k.finish(), &Target::metal(), 6)
}

pub fn trapping_conversion() -> Program {
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let narrow = k.bind(convert_with(
        lit_i32(300),
        ScalarType::U8,
        StorePolicy::Trapping,
        Rounding::NearestEven,
    ));
    k.store(out.at(lit_u32(0)), narrow);
    one_stage(k.finish(), &Target::metal(), 1)
}

pub fn one_past_i64_max() -> Program {
    let sum = add(
        lit_int(ScalarType::I64, i128::from(i64::MAX)),
        lit_int(ScalarType::I64, 1),
    );
    let mut k = KernelBuilder::new("k");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store_with(
        out.at(lit_u32(0)),
        sum,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    one_stage(k.finish(), &Target::nvptx_sm80(), 1)
}

pub fn blocked_scan(op: ScanOp, total: ScanTotal, carry: SlotOrder) -> Program {
    let mut k = KernelBuilder::new("scan");
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.scan(
        op,
        total,
        Size::lit(7),
        Size::lit(2),
        carry,
        |_| lit_f32(2.0),
        |i| out.at(i),
    );
    let mut builder = ProgramBuilder::new("cooperative", &Target::metal(), KernelTier::Default);
    builder.stage(k.finish(), Launch::linear(Size::lit(4), Size::lit(1)));
    builder.build()
}
