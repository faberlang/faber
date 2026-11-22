//! Counted loops at the edges of their counter: JIT-compiled through the
//! Cranelift printer and run against `radix-kir-oracle` in its exact mode.

use super::lane_tests::{assert_matches_oracle, native, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{lit_int, lit_u32, lit_u64};
use radix_kir::param::Access;
use radix_kir::{Launch, ScalarType, Size};
use radix_kir_oracle::{Buffer, Memory};

/// A counted loop whose last increment leaves `i64` ends there: the index
/// past the top is past every bound (the oracle saturates it), so the loop
/// finishes cleanly instead of faulting arithmetic.
#[test]
fn a_loop_whose_last_increment_leaves_i64_ends_like_the_oracle() {
    let mut k = KernelBuilder::new("past_i64");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    // MAX-5 and MAX-1 run; MAX-1 + 4 leaves `i64`.
    k.for_range(
        lit_int(ScalarType::I64, i128::from(i64::MAX - 5)),
        lit_int(ScalarType::I64, i128::from(i64::MAX)),
        Size::lit(4),
        |k, j| k.store(out.at(lit_u32(0)), j),
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
    let got = native(&program, &memory, &[(0, 1)]);
    let last = i64::from_le_bytes(got.buffers["out"][..8].try_into().unwrap());
    assert_eq!(last, i64::MAX - 1);
}

/// The same edge over a `u64` counter: the increment that carries past
/// `2^64` ends the loop, exactly as the oracle's saturating index does.
#[test]
fn a_u64_loop_counter_that_carries_past_its_top_ends_like_the_oracle() {
    let mut k = KernelBuilder::new("past_u64");
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    // MAX-10, MAX-6 and MAX-2 run; MAX-2 + 4 carries.
    k.for_range(
        lit_u64(u64::MAX - 10),
        lit_u64(u64::MAX),
        Size::lit(4),
        |k, j| k.store(out.at(lit_u32(0)), j),
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 1));
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
    let got = native(&program, &memory, &[(0, 1)]);
    let last = u64::from_le_bytes(got.buffers["out"][..8].try_into().unwrap());
    assert_eq!(last, u64::MAX - 2);
}

/// A step of `2^63` or more has no signed carrier, so exactly one iteration
/// runs and the loop ends. A signed add of the step's pattern would count the
/// loop down instead, a direction the oracle never takes.
#[test]
fn a_step_past_the_signed_carrier_runs_one_iteration_like_the_oracle() {
    let mut k = KernelBuilder::new("huge_step");
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    k.store(out.at(lit_u32(0)), lit_int(ScalarType::I64, -1));
    k.for_range(
        lit_int(ScalarType::I64, 0),
        lit_int(ScalarType::I64, 3),
        Size::lit(1 << 63 | 1),
        |k, j| k.store(out.at(lit_u32(0)), j),
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::I64, 1));
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
    let got = native(&program, &memory, &[(0, 1)]);
    let last = i64::from_le_bytes(got.buffers["out"][..8].try_into().unwrap());
    assert_eq!(last, 0);
}

/// A `u64` lower bound beside a signed upper bound decides exactly: `5..-3`
/// runs nothing, where the signed bound's pattern read unsigned would enter
/// the loop and store past the buffer.
#[test]
fn u64_and_signed_loop_bounds_decide_like_the_oracle() {
    let mut k = KernelBuilder::new("mixed_bounds");
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    k.for_range(
        lit_u64(5),
        lit_int(ScalarType::I64, -3),
        Size::lit(1),
        |k, j| {
            k.store(out.at(j.clone()), j);
        },
    );
    let program = one_stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U64, 4));
    assert_matches_oracle(&program, &memory, &[(0, 1)]);
}
