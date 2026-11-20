//! Records, `Decimal128` and program scratch. The oracle runs scalar buffers
//! only (it refuses "non-scalar buffer elements" by name), so these compare
//! the bytes the programs must produce.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    reason = "test data over small, known element counts"
)]

use super::lane_tests::{grid, lane_count, native, one_stage};
use crate::kernel::abi;
use radix_kir::build::expr::{
    self, add, bit_and, eq, group_size_x, lit_f32, lit_u32, lt, mul, sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::Place;
use radix_kir::param::Access;
use radix_kir::types::{DECIMAL128_BYTES, ElemType, Field, Record, Type};
use radix_kir::{KernelTier, ScalarType, ScratchInit, Size, Target};
use radix_kir_oracle::{Buffer, Memory};

fn row() -> Record {
    let field = |name: &str, offset, ty| Field {
        name: name.to_owned(),
        offset,
        ty: Type::Scalar(ty),
    };
    Record {
        name: "row".to_owned(),
        size: 12,
        align: 4,
        fields: vec![
            field("weight", 0, ScalarType::F32),
            field("count", 4, ScalarType::I32),
            field("flags", 8, ScalarType::U32),
        ],
    }
}

fn rows(count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|i| {
            let mut bytes = (i as f32 + 0.5).to_le_bytes().to_vec();
            bytes.extend((i as i32 * -3).to_le_bytes());
            bytes.extend((0xa0 + i as u32).to_le_bytes());
            bytes
        })
        .collect()
}

#[test]
fn record_cells_copy_through_locals_selects_and_assignments() {
    let ty = Type::Record(row());
    let mut k = KernelBuilder::new("rows");
    k.lane_domain();
    let input = k.buffer("in", ElemType::Value(ty.clone()), Access::Read);
    let out = k.buffer("out", ElemType::Value(ty.clone()), Access::Write);
    let swapped = k.buffer("swapped", ElemType::Value(ty.clone()), Access::Write);
    let i = k.bind(add(mul(expr::group_x(), group_size_x()), thread_x()));
    // Odd lanes take the previous lane's record; even lanes keep their own.
    let current = k.var(ty.clone(), input.load(i.clone()));
    let odd = eq(bit_and(i.clone(), lit_u32(1)), lit_u32(1));
    k.if_then(odd.clone(), |k| {
        k.assign(current, input.load(sub(i.clone(), lit_u32(1))));
    });
    k.store(out.at(i.clone()), current.get());
    // A select between two cells of the whole record, taking one arm per lane.
    let pick = expr::select(
        lt(i.clone(), lit_u32(4)),
        input.load(i.clone()),
        input.load(sub(lit_u32(7), i.clone())),
    );
    k.store(swapped.at(i), pick);
    let program = one_stage(k.finish(), grid(8));
    let memory = Memory::new()
        .with_buffer("in", Buffer::from_bytes(ScalarType::B8, rows(8)))
        .with_buffer("out", Buffer::from_bytes(ScalarType::B8, vec![0; 96]))
        .with_buffer("swapped", Buffer::from_bytes(ScalarType::B8, vec![0; 96]));
    let got = native(&program, &memory, &[(0, 3), (3, lane_count(&program))]);
    assert_eq!(
        got.status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "{:?}",
        got.status
    );
    let source = rows(8);
    let cell = |bytes: &[u8], at: usize| bytes[at * 12..at * 12 + 12].to_vec();
    for lane in 0..8usize {
        let from = if lane % 2 == 1 { lane - 1 } else { lane };
        assert_eq!(
            cell(&got.buffers["out"], lane),
            cell(&source, from),
            "out {lane}"
        );
        let from = if lane < 4 { lane } else { 7 - lane };
        assert_eq!(
            cell(&got.buffers["swapped"], lane),
            cell(&source, from),
            "swapped {lane}"
        );
    }
}

/// A `Decimal128` cell: the 128-bit value, the scale, the sticky flag.
fn decimal(low: u64, high: u64, scale: u32, bad: u32) -> Vec<u8> {
    let mut bytes = low.to_le_bytes().to_vec();
    bytes.extend(high.to_le_bytes());
    bytes.extend(scale.to_le_bytes());
    bytes.extend(bad.to_le_bytes());
    assert_eq!(bytes.len() as u32, DECIMAL128_BYTES);
    bytes
}

fn decimal_copy() -> radix_kir::Program {
    let mut k = KernelBuilder::new("decimals");
    k.lane_domain();
    let input = k.buffer("in", ElemType::Value(Type::Decimal128), Access::Read);
    let out = k.buffer("out", ElemType::Value(Type::Decimal128), Access::Write);
    let i = k.bind(add(mul(expr::group_x(), group_size_x()), thread_x()));
    let held = k.var(Type::Decimal128, input.load(i.clone()));
    k.store(out.at(i), held.get());
    one_stage(k.finish(), grid(4))
}

#[test]
fn decimal128_cells_copy_exactly() {
    let program = decimal_copy();
    let cells: Vec<u8> = (0..4u64)
        .flat_map(|i| decimal(i * 1_000_003, i, 8, 0))
        .collect();
    let memory = Memory::new()
        .with_buffer("in", Buffer::from_bytes(ScalarType::B8, cells.clone()))
        .with_buffer("out", Buffer::from_bytes(ScalarType::B8, vec![0; 96]));
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(
        got.status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "{:?}",
        got.status
    );
    assert_eq!(got.buffers["out"], cells);
}

#[test]
fn a_decimal128_with_the_sticky_bad_flag_faults_at_the_store() {
    let program = decimal_copy();
    let cells: Vec<u8> = [(1, 0), (2, 0), (3, 1), (4, 0)]
        .iter()
        .flat_map(|(value, bad)| decimal(*value, 0, 8, *bad))
        .collect();
    let memory = Memory::new()
        .with_buffer("in", Buffer::from_bytes(ScalarType::B8, cells.clone()))
        .with_buffer("out", Buffer::from_bytes(ScalarType::B8, vec![0; 96]));
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(got.status, [abi::STATUS_FATAL, 2, abi::FATAL_ARITHMETIC]);
    // The lanes before it landed; the faulting lane and later ones did not.
    assert_eq!(&got.buffers["out"][..48], &cells[..48]);
    assert_eq!(&got.buffers["out"][48..], &[0u8; 48]);
}

#[test]
fn program_scratch_is_a_binding_after_the_parameters() {
    let mut k = KernelBuilder::new("staged");
    k.lane_domain();
    let input = k.buffer("in", ScalarType::F32, Access::Read);
    let i = k.bind(add(mul(expr::group_x(), group_size_x()), thread_x()));
    k.store(
        Place::Scratch {
            name: "doubled".into(),
            index: Box::new(i.clone()),
        },
        mul(input.load(i), lit_f32(2.0)),
    );
    let target = Target::cranelift();
    let mut p = ProgramBuilder::new("t", &target, KernelTier::Default);
    p.scratch("doubled", ScalarType::F32, Size::lit(4), ScratchInit::Zero);
    p.stage(k.finish(), grid(4));
    let program = p.build();
    let memory = Memory::new()
        .with_buffer("in", Buffer::from_f32(&[1.0, 2.0, 3.5, -4.0]))
        .with_buffer("doubled", Buffer::zeroed(ScalarType::F32, 4));
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(
        got.status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "{:?}",
        got.status
    );
    let doubled: Vec<f32> = got.buffers["doubled"]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(doubled, [2.0, 4.0, 7.0, -8.0]);
}
