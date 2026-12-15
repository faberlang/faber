//! The device fault record: `Fault` through the GPU printers and (on a physical
//! Metal device) against the oracle. The programs state the bounds check a GPU
//! lane kernel's lowering writes: an index outside its buffer is
//! [`FAULT_FATAL_BOUNDS`] with the index as detail, the lowest faulting lane
//! wins the record, and a lane below the fault stores normally.
use radix_kir::build::expr::{add, ge, group_size_x, group_x, index, lit_u32, mul, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, FAULT_FATAL_BOUNDS, KernelTier, Launch, Program, ScalarType, Size, Target,
};
use radix_kir_oracle::{Buffer, FaultKind, Memory, Value, run};

const COUNT: u32 = 10;
const GROUPS: u64 = 3;
const WORKGROUP: u64 = 8;

/// `out[lane] = 2 * lane`, after `if lane >= COUNT { fault }`, over 24 lanes.
fn guarded_store(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("guarded_store", target, KernelTier::Default);
    let mut k = KernelBuilder::new("guarded_store");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let lane = index(add(mul(group_x(), group_size_x()), thread_x()));
    k.if_then(ge(lane.clone(), lit_u32(COUNT)), |k| {
        k.fault(FAULT_FATAL_BOUNDS, Some(lane.clone()));
    });
    k.store(out.at(lane.clone()), index(mul(lane, lit_u32(2))));
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(GROUPS)),
    );
    p.build()
}

/// A constant store at index 12 of a buffer of four cells, after its check:
/// every lane faults, and the lowest wins.
fn constant_store(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("constant_store", target, KernelTier::Default);
    let mut k = KernelBuilder::new("constant_store");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    k.if_then(ge(lit_u32(12), lit_u32(4)), |k| {
        k.fault(FAULT_FATAL_BOUNDS, Some(lit_u32(12)));
    });
    k.store(out.at(lit_u32(12)), lit_u32(7));
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(GROUPS)),
    );
    p.build()
}

fn out(cells: u32) -> Memory {
    Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, cells as usize))
}

#[test]
fn the_oracle_reports_the_lowest_faulting_lane() {
    let mut memory = out(COUNT);
    let execution = run(&guarded_store(&Target::metal()), &mut memory).unwrap();
    let fault = execution.fault.expect("lane 10 faults");
    assert_eq!(fault.lane, u64::from(COUNT));
    assert_eq!(
        fault.kind,
        FaultKind::Explicit {
            code: FAULT_FATAL_BOUNDS,
            detail: Some(Value::Int(i128::from(COUNT))),
        }
    );
    let mut memory = out(4);
    let execution = run(&constant_store(&Target::metal()), &mut memory).unwrap();
    assert_eq!(execution.fault.expect("every lane faults").lane, 0);
}

#[test]
fn every_gpu_target_validates_the_fault_record_program() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        radix_kir::validate(&guarded_store(&target), &target).unwrap();
    }
}
