//! The exact product of two loaded `u32` operands is an unsigned 64-bit word
//! in the Cranelift printer: bit 63 is a value bit, and the word keeps its
//! interpretation through addition, comparison, mutable joins, loop back
//! edges and the landing policies. JIT-compiled and run against
//! `radix-kir-oracle` in its exact mode.

use super::lane_tests::{assert_matches_oracle, grid, native, one_stage};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{add, convert, gt, lit_u32, mul, select, sub};
use radix_kir::ir::StorePolicy;
use radix_kir::param::Access;
use radix_kir::types::AccessWidth;
use radix_kir::{ScalarType, Size};
use radix_kir_oracle::{Buffer, Memory};

const MAX: u32 = u32::MAX;
/// `(2^32 - 1)^2`, the exact product of the two largest loaded `u32` values.
const MAX_SQUARED: u64 = u64::MAX - (1 << 33) + 2;

fn u32_at(bytes: &[u8], lane: usize) -> u32 {
    u32::from_le_bytes(bytes[lane * 4..lane * 4 + 4].try_into().unwrap())
}

fn max_operands(out: u32) -> Memory {
    Memory::new()
        .with_buffer("a", Buffer::from_u32(&[MAX, MAX, MAX, MAX]))
        .with_buffer("b", Buffer::from_u32(&[MAX, MAX, MAX, MAX]))
        .with_buffer("out", Buffer::from_u32(&[out; 4]))
        .with_buffer("sat", Buffer::from_u32(&[out; 4]))
        .with_buffer("wrapped", Buffer::from_u32(&[out; 4]))
        .with_buffer("wide", Buffer::zeroed(ScalarType::U64, 4))
        .with_buffer("negative", Buffer::from_i32(&[0; 4]))
        .with_buffer("sum", Buffer::from_u32(&[out; 4]))
        .with_buffer("bigger", Buffer::from_u32(&[out; 4]))
}

/// `u32::MAX * u32::MAX` saturates to `u32::MAX`, wraps to `1`, is exact as a
/// `u64`, and an ordinary `0u32 - 1u32` is still `-1` before it lands.
#[test]
fn exact_u32_product_of_loaded_max_operands_lands_by_each_policy() {
    let mut k = KernelBuilder::new("product_policies");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let sat = k.buffer("sat", ScalarType::U32, Access::Write);
    let wrapped = k.buffer("wrapped", ScalarType::U32, Access::Write);
    let wide = k.buffer("wide", ScalarType::U64, Access::Write);
    let negative = k.buffer("negative", ScalarType::I32, Access::Write);
    let i = k.bind(add(
        mul(
            radix_kir::build::expr::group_x(),
            radix_kir::build::expr::group_size_x(),
        ),
        radix_kir::build::expr::thread_x(),
    ));
    let product = mul(a.load(i.clone()), b.load(i.clone()));
    k.store_with(
        sat.at(i.clone()),
        product.clone(),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    k.store_with(
        wrapped.at(i.clone()),
        product.clone(),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store(wide.at(i.clone()), convert(product, ScalarType::U64));
    k.store(
        negative.at(i),
        convert(sub(lit_u32(0), lit_u32(1)), ScalarType::I32),
    );
    let program = one_stage(k.finish(), grid(4));
    let memory = max_operands(0);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(got.buffers["sat"], Buffer::from_u32(&[MAX; 4]).bytes());
    assert_eq!(got.buffers["wrapped"], Buffer::from_u32(&[1; 4]).bytes());
    assert_eq!(got.buffers["wide"], MAX_SQUARED.to_le_bytes().repeat(4));
    assert_eq!(got.buffers["negative"], Buffer::from_i32(&[-1; 4]).bytes());
}

/// A top-bit product trapped by a plain destination faults at the store, as
/// the oracle's arithmetic status, and never at the multiplication.
#[test]
fn exact_u32_product_traps_at_the_destination_not_at_the_multiplication() {
    let mut k = KernelBuilder::new("product_trap");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = k.bind(add(
        mul(
            radix_kir::build::expr::group_x(),
            radix_kir::build::expr::group_size_x(),
        ),
        radix_kir::build::expr::thread_x(),
    ));
    k.store(out.at(i.clone()), mul(a.load(i.clone()), b.load(i)));
    let program = one_stage(k.finish(), grid(4));
    let memory = max_operands(7);
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(
        got.status[super::super::abi::STATUS_KIND],
        super::super::abi::STATUS_FATAL
    );
}

/// The word feeds an unsigned checked addition and a comparison with a
/// possibly negative signed word of the same type.
#[test]
fn exact_u32_product_feeds_addition_and_a_mixed_comparison() {
    let mut k = KernelBuilder::new("product_consumers");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let sum = k.buffer("sum", ScalarType::U32, Access::Write);
    let bigger = k.buffer("bigger", ScalarType::U32, Access::Write);
    let i = k.bind(add(
        mul(
            radix_kir::build::expr::group_x(),
            radix_kir::build::expr::group_size_x(),
        ),
        radix_kir::build::expr::thread_x(),
    ));
    let product = mul(a.load(i.clone()), b.load(i.clone()));
    k.store_with(
        sum.at(i.clone()),
        add(product.clone(), lit_u32(1)),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    let compared = gt(product, sub(lit_u32(0), lit_u32(1)));
    k.store(bigger.at(i), select(compared, lit_u32(1), lit_u32(0)));
    let program = one_stage(k.finish(), grid(4));
    let memory = max_operands(0);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(got.buffers["sum"], Buffer::from_u32(&[MAX; 4]).bytes());
    assert_eq!(got.buffers["bigger"], Buffer::from_u32(&[1; 4]).bytes());
}

/// A mutable accumulator joined across a loop back edge, both arms of an `If`,
/// and a narrow countdown: zero and four iterations agree with the oracle.
#[test]
fn exact_u32_product_joins_a_mutable_accumulator_a_loop_and_both_branch_arms() {
    let mut k = KernelBuilder::new("product_joins");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let arms = k.buffer("arms", ScalarType::U64, Access::Write);
    let count = k.buffer("count", ScalarType::U32, Access::Write);
    let i = k.bind(add(
        mul(
            radix_kir::build::expr::group_x(),
            radix_kir::build::expr::group_size_x(),
        ),
        radix_kir::build::expr::thread_x(),
    ));
    let n = k.extent(&a, 0);
    let total = k.var(ScalarType::U64, radix_kir::build::expr::lit_u64(0));
    k.for_range(lit_u32(0), n, Size::lit(1), |k, j| {
        let term = convert(mul(a.load(j.clone()), b.load(j)), ScalarType::U64);
        k.assign(total, add(total.get(), term));
    });
    k.store(
        out.at(i.clone()),
        radix_kir::build::expr::convert_with(
            total.get(),
            ScalarType::U32,
            StorePolicy::Saturating,
            radix_kir::ir::Rounding::NearestEven,
        ),
    );
    let picked = k.var(ScalarType::U64, radix_kir::build::expr::lit_u64(0));
    k.if_else(
        radix_kir::build::expr::lt(i.clone(), lit_u32(2)),
        |k| {
            let product = convert(mul(a.load(i.clone()), b.load(i.clone())), ScalarType::U64);
            k.assign(picked, product);
        },
        |k| k.assign(picked, radix_kir::build::expr::lit_u64(4)),
    );
    k.store(
        arms.at(i.clone()),
        add(picked.get(), radix_kir::build::expr::lit_u64(1)),
    );
    let x = k.var(ScalarType::U32, lit_u32(5));
    k.loop_(|k| {
        k.assign(x, sub(x.get(), lit_u32(1)));
        k.if_then(
            radix_kir::build::expr::eq(x.get(), lit_u32(0)),
            KernelBuilder::break_,
        );
    });
    k.store(count.at(i), x.get());
    let program = one_stage(k.finish(), grid(4));
    for iterations in [0u64, 4] {
        let memory = Memory::new()
            .with_buffer("a", Buffer::from_u32(&[MAX, 0, 0, 0]))
            .with_buffer("b", Buffer::from_u32(&[MAX, 0, 0, 0]))
            .with_buffer("out", Buffer::from_u32(&[9; 4]))
            .with_buffer("arms", Buffer::zeroed(ScalarType::U64, 4))
            .with_buffer("count", Buffer::from_u32(&[9; 4]))
            .with_extent("a", 0, iterations);
        assert_matches_oracle(&program, &memory, &[(0, 4)]);
        let got = native(&program, &memory, &[(0, 4)]);
        let first = if iterations == 0 { 0 } else { MAX };
        assert_eq!(
            u32_at(&got.buffers["out"], 0),
            first,
            "{iterations} iterations"
        );
        assert_eq!(
            u32_at(&got.buffers["out"], 3),
            first,
            "{iterations} iterations"
        );
        // Lane 0 takes the product arm, lanes 2 and 3 the literal arm.
        let u64_at = |bytes: &[u8], lane: usize| {
            u64::from_le_bytes(bytes[lane * 8..lane * 8 + 8].try_into().unwrap())
        };
        assert_eq!(
            (
                u64_at(&got.buffers["arms"], 0),
                u64_at(&got.buffers["arms"], 3)
            ),
            (MAX_SQUARED + 1, 5)
        );
        assert_eq!(got.buffers["count"], Buffer::from_u32(&[0; 4]).bytes());
    }
}

#[test]
fn exact_u32_product_refuses_reverse_select_mixed_join() {
    let mut k = KernelBuilder::new("reverse_select_mixed");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let prod = mul(a.load(i.clone()), b.load(i.clone()));
    let neg = sub(lit_u32(0), lit_u32(1));
    let joined = select(radix_kir::build::expr::eq(i.clone(), lit_u32(0)), neg, prod);
    k.store_with(out.at(i), joined, AccessWidth::W1, StorePolicy::Saturating);
    let program = one_stage(k.finish(), grid(4));
    assert!(
        super::compile_lane_stage(&program, &radix_kir::Target::cranelift(), 0).is_err(),
        "reverse-order select joining signed and unsigned words must be refused"
    );
}

#[test]
fn exact_u32_product_refuses_subtraction_and_mixed_mutable_join() {
    // Subtraction fed by an unsigned product.
    let mut k = KernelBuilder::new("product_sub");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let diff = sub(
        mul(a.load(i.clone()), b.load(i.clone())),
        sub(lit_u32(0), lit_u32(1)),
    );
    k.store_with(out.at(i), diff, AccessWidth::W1, StorePolicy::Saturating);
    let sub_program = one_stage(k.finish(), grid(4));
    assert!(
        super::compile_lane_stage(&sub_program, &radix_kir::Target::cranelift(), 0).is_err(),
        "product-fed subtraction must be refused"
    );

    // Mutable local joining an unsigned product and a possibly negative difference.
    let mut k = KernelBuilder::new("mixed_mutable_join");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let acc = k.var(ScalarType::U32, sub(lit_u32(0), lit_u32(1)));
    k.if_then(radix_kir::build::expr::eq(i.clone(), lit_u32(0)), |k| {
        k.assign(acc, mul(a.load(i.clone()), b.load(i.clone())));
    });
    k.store_with(
        out.at(i),
        acc.get(),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    let join_program = one_stage(k.finish(), grid(4));
    assert!(
        super::compile_lane_stage(&join_program, &radix_kir::Target::cranelift(), 0).is_err(),
        "mutable join of unsigned product and signed difference must be refused"
    );
}

#[test]
fn exact_u32_product_with_scalar_and_converted_operands_saturates() {
    let mut k = KernelBuilder::new("scalar_and_convert_product");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let s = k.scalar("s", ScalarType::U32);
    let out_scalar = k.buffer("out_scalar", ScalarType::U32, Access::Write);
    let out_conv = k.buffer("out_conv", ScalarType::U32, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let from_scalar = mul(s, a.load(i.clone()));
    k.store_with(
        out_scalar.at(i.clone()),
        from_scalar,
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    let converted = convert(a.load(i.clone()), ScalarType::U32);
    let from_conv = mul(converted, a.load(i.clone()));
    k.store_with(
        out_conv.at(i),
        from_conv,
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_u32(&[MAX; 4]))
        .with_scalar("s", radix_kir_oracle::Value::Int(i128::from(MAX)))
        .with_buffer("out_scalar", Buffer::zeroed(ScalarType::U32, 4))
        .with_buffer("out_conv", Buffer::zeroed(ScalarType::U32, 4));
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    assert_eq!(
        got.buffers["out_scalar"],
        Buffer::from_u32(&[MAX; 4]).bytes()
    );
    assert_eq!(got.buffers["out_conv"], Buffer::from_u32(&[MAX; 4]).bytes());
}

#[test]
fn exact_u32_product_wraps_ranged_above_i64_max_to_non_u64() {
    let mut k = KernelBuilder::new("ranged_wrap_u32");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let prod = mul(a.load(i.clone()), b.load(i.clone()));
    let wrapped = radix_kir::Expr::Convert {
        value: Box::new(prod),
        to: ScalarType::U32,
        policy: StorePolicy::Ranged {
            lo: 10,
            hi: 20,
            policy: radix_kir::ir::RangeStorePolicy::Wrapping,
        },
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    k.store(out.at(i), wrapped);
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("b", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("out", Buffer::zeroed(ScalarType::U32, 4));
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    let expected = (10 + ((MAX_SQUARED - 10) % 11)) as u32;
    assert_eq!(got.buffers["out"], Buffer::from_u32(&[expected; 4]).bytes());
}

/// A wide product divided by a nonnegative index-domain divisor (a quotient of
/// a runtime extent), and a selection joining a `u64` sum with a converted
/// `u32` literal: each keeps its unsigned word instead of being refused as a
/// signed consumer or a mixed join.
#[test]
fn exact_u32_product_divides_by_an_extent_quotient_and_joins_u64_sums() {
    let mut k = KernelBuilder::new("product_over_extent");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let quotients = k.buffer("quotients", ScalarType::U64, Access::Write);
    let sums = k.buffer("sums", ScalarType::U64, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let n = k.extent(&a, 0);
    let first_half = radix_kir::build::expr::lt(i.clone(), lit_u32(2));
    let half = k.bind(radix_kir::build::expr::div(n.clone(), lit_u32(2)));
    let divisor = k.bind(select(first_half.clone(), lit_u32(1), half));
    let product = mul(a.load(i.clone()), b.load(i.clone()));
    k.store(
        quotients.at(i.clone()),
        radix_kir::build::expr::div(product, divisor),
    );
    let sum = radix_kir::build::expr::wrap_add(
        convert(a.load(i.clone()), ScalarType::U64),
        convert(n, ScalarType::U64),
    );
    let picked = k.bind(select(
        first_half,
        sum,
        convert(lit_u32(7), ScalarType::U64),
    ));
    k.store(sums.at(i), picked);
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("b", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("quotients", Buffer::zeroed(ScalarType::U64, 4))
        .with_buffer("sums", Buffer::zeroed(ScalarType::U64, 4))
        .with_extent("a", 0, 4);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    let u64_at = |bytes: &[u8], lane: usize| {
        u64::from_le_bytes(bytes[lane * 8..lane * 8 + 8].try_into().unwrap())
    };
    assert_eq!(
        (
            u64_at(&got.buffers["quotients"], 0),
            u64_at(&got.buffers["quotients"], 3)
        ),
        (MAX_SQUARED, MAX_SQUARED / 2)
    );
    assert_eq!(
        (
            u64_at(&got.buffers["sums"], 0),
            u64_at(&got.buffers["sums"], 3)
        ),
        (u64::from(MAX) + 4, 7)
    );
}

#[test]
fn mutable_u64_local_assigned_u64_sub_joins_through_select_above_i64_max() {
    let mut k = KernelBuilder::new("mutable_u64_sub_select");
    k.lane_domain();
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let i = radix_kir::build::expr::thread_x();
    let prod = mul(
        convert(a.load(i.clone()), ScalarType::U64),
        convert(b.load(i.clone()), ScalarType::U64),
    );
    let acc = k.var(ScalarType::U64, radix_kir::build::expr::lit_u64(0));
    k.assign(
        acc,
        radix_kir::build::expr::sub(prod, convert(lit_u32(1), ScalarType::U64)),
    );
    let picked = k.bind(select(
        radix_kir::build::expr::lt(i.clone(), lit_u32(1)),
        acc.get(),
        convert(lit_u32(7), ScalarType::U64),
    ));
    k.store(out.at(i), picked);
    let program = one_stage(k.finish(), grid(4));
    let memory = Memory::new()
        .with_buffer("a", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("b", Buffer::from_u32(&[MAX; 4]))
        .with_buffer("out", Buffer::zeroed(ScalarType::U64, 4));
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    let got = native(&program, &memory, &[(0, 4)]);
    let u64_at = |bytes: &[u8], lane: usize| {
        u64::from_le_bytes(bytes[lane * 8..lane * 8 + 8].try_into().unwrap())
    };
    assert!(u64_at(&got.buffers["out"], 0) > i64::MAX as u64);
    assert_eq!(
        (
            u64_at(&got.buffers["out"], 0),
            u64_at(&got.buffers["out"], 1)
        ),
        (MAX_SQUARED - 1, 7)
    );
}
