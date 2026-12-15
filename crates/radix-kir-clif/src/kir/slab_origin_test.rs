//! A slab origin is an unsigned `u64` word in the Cranelift printer: the
//! partition-local address a split lowering forms by selecting a live row's
//! global offset or the origin, then subtracting the origin (the GEMV and
//! product recipes' weight address) joins two unsigned words, never an
//! unsigned word with a signed one. JIT-compiled and run against
//! `radix-kir-oracle`.

use super::lane_tests::{assert_matches_oracle, grid, native, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{
    add, convert, extract, lit_u32, lit_u64, lt, mul, select, sub, thread_x,
};
use radix_kir::param::Access;
use radix_kir_oracle::{Buffer, Memory};

/// The weight slab's partition starts at element 24 (row 3 of a `[rows, 8]`
/// weight) and spans 64 elements.
const ORIGIN: u64 = 24;
const STRIDE: u64 = 64;

/// Four lanes over rows 3..6: the first two rows are live, the other two fold
/// row 0 of the slab. The address is `select(live, row * 8, origin) - origin`.
fn address(k: &mut KernelBuilder, origin: radix_kir::Expr, out: radix_kir::build::BufferRef) {
    let row = k.bind(convert(
        add(thread_x(), lit_u32(3)),
        radix_kir::ScalarType::U64,
    ));
    let live = lt(thread_x(), lit_u32(2));
    let base = k.bind(mul(row, lit_u64(8)));
    let origin = k.bind(extract(origin, 0));
    let global = k.bind(select(live, base, origin.clone()));
    let local = sub(global, origin);
    k.store(out.at(thread_x()), local);
}

fn memory() -> Memory {
    Memory::new()
        .with_buffer("w", Buffer::zeroed(radix_kir::ScalarType::F32, 32))
        .with_buffer("out", Buffer::zeroed(radix_kir::ScalarType::U64, 4))
}

fn assert_partition_local_addresses(program: &radix_kir::Program) {
    assert_matches_oracle(
        program,
        &memory().with_slab_origin("w", ORIGIN, STRIDE),
        &[(0, 4)],
    );
    let got = native(
        program,
        &memory().with_slab_origin("w", ORIGIN, STRIDE),
        &[(0, 4)],
    );
    let words: Vec<u64> = got.buffers["out"]
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(words, [0, 8, 0, 0]);
}

#[test]
fn a_slab_origin_parameter_joins_an_unsigned_word_in_a_selection() {
    let mut k = KernelBuilder::new("slab_address");
    k.lane_domain();
    k.buffer("w", radix_kir::ScalarType::F32, Access::Read);
    let out = k.buffer("out", radix_kir::ScalarType::U64, Access::Write);
    let origin = k.slab_origin("w");
    address(&mut k, origin, out);
    assert_partition_local_addresses(&one_stage(k.finish(), grid(4)));
}

#[test]
fn a_constants_block_slab_origin_slot_joins_an_unsigned_word_in_a_selection() {
    use radix_kir::param::ConstantSlot;

    let mut k = KernelBuilder::new("slab_address_block");
    k.lane_domain();
    k.buffer("w", radix_kir::ScalarType::F32, Access::Read);
    let out = k.buffer("out", radix_kir::ScalarType::U64, Access::Write);
    k.param(radix_kir::Param::Constants {
        name: "cfg".into(),
        slots: vec![ConstantSlot::SlabOrigin { buffer: "w".into() }],
    });
    address(&mut k, radix_kir::build::expr::slab_origin_of("w"), out);
    let program = one_stage(k.finish(), grid(4));
    let packed: Vec<u8> = [ORIGIN.to_le_bytes(), STRIDE.to_le_bytes()].concat();
    assert_matches_oracle(
        &program,
        &memory().with_constants("cfg", packed.clone()),
        &[(0, 4)],
    );
    let got = native(&program, &memory().with_constants("cfg", packed), &[(0, 4)]);
    let words: Vec<u64> = got.buffers["out"]
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(words, [0, 8, 0, 0]);
}
