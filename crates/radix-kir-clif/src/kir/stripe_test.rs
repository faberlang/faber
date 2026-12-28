//! Tests for rank-N runtime row-stripe certification and assumption-based extent equivalence.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    reason = "small test shapes in the kernel-builder idiom"
)]

use super::lane_tests::{assert_matches_oracle, f32_buffer, grid, native, one_stage};
use super::stripe::{runtime_row_stripe_specs, runtime_row_stripes};
use radix_kir::build::KernelBuilder;
use radix_kir::build::expr::{
    self, add, convert, eq, ge, lit_f32, lit_int, lit_u32, lt, mul, thread_x,
};
use radix_kir::ir::{ArithOp, Expr, MemorySpace};
use radix_kir::param::Access;
use radix_kir::{ScalarType, Size};
use radix_kir_oracle::Memory;

fn lit_i64(v: i64) -> radix_kir::Expr {
    lit_int(ScalarType::I64, i128::from(v))
}

fn linear_lane_i64() -> radix_kir::Expr {
    convert(
        add(mul(expr::group_x(), expr::group_size_x()), thread_x()),
        ScalarType::I64,
    )
}

/// Rank-3 buffer `[Tiles, 2, Beam]` written via `((lane * 2) * Beam) + bi` (omitted `+ 0`)
/// and `((lane * 2 + 1) * Beam) + bi`, then read back across both halves on CPU KIR.
#[test]
fn runtime_row_stripe_certifies_rank3_constant_middle_axis() {
    let mut k = KernelBuilder::new("rank3_const_mid");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let beam = convert(k.extent(&buf, 2), ScalarType::I64);
    let bi = k.declare(ScalarType::I64);

    // Phase 1: buf[[tid, 0, bi]] = 1.5 (simplified as (tid * 2) * beam + bi)
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                let idx = add(mul(mul(tid.get(), lit_i64(2)), beam.clone()), bi.get());
                k.store(buf.at(idx), lit_f32(1.5));
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Phase 2: buf[[tid, 1, bi]] = buf[[tid, 0, bi]] + 2.0
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                let idx0 = add(mul(mul(tid.get(), lit_i64(2)), beam.clone()), bi.get());
                let idx1 = add(
                    mul(add(mul(tid.get(), lit_i64(2)), lit_i64(1)), beam.clone()),
                    bi.get(),
                );
                let val = add(buf.load(idx0), lit_f32(2.0));
                k.store(buf.at(idx1), val);
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Phase 3: sum buf[[tid, 1, bi]] into out[[tid]]
    let acc = k.declare(ScalarType::F32);
    k.assign(acc, lit_f32(0.0));
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                let idx1 = add(
                    mul(add(mul(tid.get(), lit_i64(2)), lit_i64(1)), beam.clone()),
                    bi.get(),
                );
                k.assign(acc, add(acc.get(), buf.load(idx1)));
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });
    k.store(out.at(tid.get()), acc.get());

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(MemorySpace::Global, "buf".into())),
        Some(&Size::lit(2).times(Size::extent("buf", 2))),
        "rank-3 constant-middle runtime stripe must be certified: {stripes:?}"
    );

    let memory = Memory::new()
        .with_buffer("buf", f32_buffer(&[0.0; 4 * 2 * 6]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("buf", 2, 6);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    assert_matches_oracle(&program, &memory, &[(0, 2), (2, 4)]);
}

/// Rank-3 buffer `[Tiles, 4, Beam]` whose inner loop is bounded by another buffer's extent
/// `ExtentOf(a, 1)` while indexing multiplies by `ExtentOf(b, 2)`, connected by a symbolic
/// equality assumption `ExtentOf(b, 2) == ExtentOf(a, 1)`.
#[test]
fn runtime_row_stripe_certifies_rank3_with_symbolic_assumption_equality() {
    let mut k = KernelBuilder::new("rank3_symbolic_eq");
    let a = k.buffer("a", ScalarType::F32, Access::ReadWrite);
    let b = k.buffer("b", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let ext_a = k.extent(&a, 1);
    let ext_b = k.extent(&b, 2);
    k.assumptions(vec![eq(ext_b.clone(), ext_a.clone())]);

    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let beam_a = convert(ext_a, ScalarType::I64);
    let beam_b = convert(ext_b, ScalarType::I64);
    let s = k.declare(ScalarType::I64);
    let bi = k.declare(ScalarType::I64);

    // Write `a[[tid, bi]] = tid + 1`
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam_a.clone()),
            |k| {
                let idx = add(mul(tid.get(), beam_a.clone()), bi.get());
                k.store(
                    a.at(idx),
                    add(convert(tid.get(), ScalarType::F32), lit_f32(1.0)),
                );
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Write `b[[tid, s, bi]] = a[[tid, bi]] + s` (loop bound is `beam_a`, index stride is `beam_b`)
    k.assign(s, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(s.get(), lit_i64(4)),
            |k| {
                k.assign(bi, lit_i64(0));
                k.loop_(|k| {
                    k.if_else(
                        lt(bi.get(), beam_a.clone()),
                        |k| {
                            let idx_a = add(mul(tid.get(), beam_a.clone()), bi.get());
                            let idx_b = add(
                                mul(add(mul(tid.get(), lit_i64(4)), s.get()), beam_b.clone()),
                                bi.get(),
                            );
                            let val = add(a.load(idx_a), convert(s.get(), ScalarType::F32));
                            k.store(b.at(idx_b), val);
                            k.assign(bi, add(bi.get(), lit_i64(1)));
                        },
                        |k| k.break_(),
                    );
                });
                k.assign(s, add(s.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Read back all `b[[tid, s, bi]]` into `out[[tid]]`
    let sum = k.declare(ScalarType::F32);
    k.assign(sum, lit_f32(0.0));
    k.assign(s, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(s.get(), lit_i64(4)),
            |k| {
                k.assign(bi, lit_i64(0));
                k.loop_(|k| {
                    k.if_else(
                        lt(bi.get(), beam_a.clone()),
                        |k| {
                            let idx_b = add(
                                mul(add(mul(tid.get(), lit_i64(4)), s.get()), beam_b.clone()),
                                bi.get(),
                            );
                            k.assign(sum, add(sum.get(), b.load(idx_b)));
                            k.assign(bi, add(bi.get(), lit_i64(1)));
                        },
                        |k| k.break_(),
                    );
                });
                k.assign(s, add(s.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });
    k.store(out.at(tid.get()), sum.get());

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(MemorySpace::Global, "a".into())),
        Some(&Size::extent("a", 1)),
        "{stripes:?}"
    );
    assert_eq!(
        stripes.get(&(MemorySpace::Global, "b".into())),
        Some(&Size::lit(4).times(Size::extent("b", 2))),
        "{stripes:?}"
    );

    let memory = Memory::new()
        .with_buffer("a", f32_buffer(&[0.0; 4 * 5]))
        .with_buffer("b", f32_buffer(&[0.0; 4 * 4 * 5]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("a", 1, 5)
        .with_extent("b", 2, 5);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    assert_matches_oracle(&program, &memory, &[(0, 2), (2, 4)]);
}

/// Transitive constant assumptions (`ExtentOf(a, 1) == 6` and `ExtentOf(b, 2) == 6`, without a
/// direct `a.1 == b.2` equation) also equate the two extents for rank-3 stripe certification.
#[test]
fn runtime_row_stripe_certifies_transitive_constant_assumption_equality() {
    let mut k = KernelBuilder::new("rank3_const_eq");
    let a = k.buffer("a", ScalarType::F32, Access::ReadWrite);
    let b = k.buffer("b", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let ext_a = k.extent(&a, 1);
    let ext_b = k.extent(&b, 2);
    k.assumptions(vec![
        eq(ext_a.clone(), lit_i64(6)),
        eq(ext_b.clone(), lit_i64(6)),
    ]);

    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let beam_a = convert(ext_a, ScalarType::I64);
    let beam_b = convert(ext_b, ScalarType::I64);
    let s = k.declare(ScalarType::I64);
    let bi = k.declare(ScalarType::I64);

    k.assign(s, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(s.get(), lit_i64(3)),
            |k| {
                k.assign(bi, lit_i64(0));
                k.loop_(|k| {
                    k.if_else(
                        lt(bi.get(), beam_a.clone()),
                        |k| {
                            let idx_b = add(
                                mul(add(mul(tid.get(), lit_i64(3)), s.get()), beam_b.clone()),
                                bi.get(),
                            );
                            k.store(b.at(idx_b), lit_f32(2.0));
                            k.assign(bi, add(bi.get(), lit_i64(1)));
                        },
                        |k| k.break_(),
                    );
                });
                k.assign(s, add(s.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Read back b[[tid, 2, 5]] into out[[tid]]
    let read_idx = add(
        mul(add(mul(tid.get(), lit_i64(3)), lit_i64(2)), beam_b),
        lit_i64(5),
    );
    k.store(out.at(tid.get()), b.load(read_idx));

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert_eq!(
        stripes.get(&(MemorySpace::Global, "b".into())),
        Some(&Size::lit(3).times(Size::extent("b", 2))),
        "{stripes:?}"
    );

    let memory = Memory::new()
        .with_buffer("a", f32_buffer(&[0.0; 4 * 6]))
        .with_buffer("b", f32_buffer(&[0.0; 4 * 3 * 6]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("a", 1, 6)
        .with_extent("b", 2, 6);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    assert_matches_oracle(&program, &memory, &[(0, 2), (2, 4)]);
}

/// Without an equality assumption connecting `ExtentOf(a, 1)` and `ExtentOf(b, 2)`, a loop bounded
/// by `a.1` writing at stride `b.2` must NOT certify a stripe (it could write into another lane).
#[test]
fn unrelated_extents_without_assumption_do_not_certify_a_stripe() {
    let mut k = KernelBuilder::new("unrelated_extents");
    let a = k.buffer("a", ScalarType::F32, Access::Read);
    let b = k.buffer("b", ScalarType::F32, Access::ReadWrite);
    let beam_a = convert(k.extent(&a, 1), ScalarType::I64);
    let beam_b = convert(k.extent(&b, 2), ScalarType::I64);
    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let bi = k.declare(ScalarType::I64);

    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam_a.clone()),
            |k| {
                let idx = add(mul(mul(tid.get(), lit_i64(2)), beam_b.clone()), bi.get());
                k.store(b.at(idx), lit_f32(1.0));
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(MemorySpace::Global, "b".into())),
        "unrelated loop extent and stride extent must not certify a stripe: {stripes:?}"
    );
}

/// An out-of-range middle constant (`c == D1`) in `((tid * D1) + c) * Beam + bi` overflows into
/// the next lane's stripe and must NOT be certified.
#[test]
fn out_of_range_middle_constant_does_not_certify_a_stripe() {
    let mut k = KernelBuilder::new("oob_middle_const");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let beam = convert(k.extent(&buf, 2), ScalarType::I64);
    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let bi = k.declare(ScalarType::I64);

    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                // Middle axis is 2, but offset is 2 -> spills into lane + 1!
                let idx = add(
                    mul(add(mul(tid.get(), lit_i64(2)), lit_i64(2)), beam.clone()),
                    bi.get(),
                );
                k.store(buf.at(idx), lit_f32(1.0));
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(MemorySpace::Global, "buf".into())),
        "middle constant >= D1 must not certify a stripe: {stripes:?}"
    );
}

/// Storing at `lane * D` (omitted `+ 0`) requires `D >= 1`; an unguarded runtime extent `D` that
/// could be zero at runtime must NOT certify a stripe, whereas `assumptions: [D >= 1]` may.
#[test]
fn unguarded_zero_offset_runtime_extent_requires_positivity_assumption() {
    let make_program = |with_positive: bool| {
        let mut k = KernelBuilder::new("zero_off_extent");
        let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
        let ext = k.extent(&buf, 1);
        if with_positive {
            k.assumptions(vec![ge(ext.clone(), lit_i64(1))]);
        }
        let tid = k.declare(ScalarType::I64);
        k.assign(tid, linear_lane_i64());
        let idx = mul(tid.get(), convert(ext, ScalarType::I64));
        k.store(buf.at(idx), lit_f32(1.0));
        one_stage(k.finish(), grid(4))
    };

    let unguarded = make_program(false);
    let stripes = runtime_row_stripes(&unguarded.stages[0]);
    assert!(
        !stripes.contains_key(&(MemorySpace::Global, "buf".into())),
        "unguarded `tid * extent` without positivity must not certify: {stripes:?}"
    );

    let guarded = make_program(true);
    let stripes = runtime_row_stripes(&guarded.stages[0]);
    assert_eq!(
        stripes.get(&(MemorySpace::Global, "buf".into())),
        Some(&Size::extent("buf", 1)),
        "guarded `tid * extent` with `extent >= 1` should certify: {stripes:?}"
    );
}

/// Conflicting constant assumptions (`ExtentOf == 4` and `ExtentOf == 8`) must not equate an
/// extent to a constant or certify a constant-offset store.
#[test]
fn conflicting_constant_assumptions_do_not_certify_constant_offset() {
    let mut k = KernelBuilder::new("conflicting_assumptions");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let ext = k.extent(&buf, 1);
    k.assumptions(vec![
        eq(ext.clone(), lit_i64(4)),
        eq(ext.clone(), lit_i64(8)),
    ]);
    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let idx = add(mul(tid.get(), convert(ext, ScalarType::I64)), lit_i64(2));
    k.store(buf.at(idx), lit_f32(1.0));

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(MemorySpace::Global, "buf".into())),
        "conflicting constant assumptions must not certify a stripe: {stripes:?}"
    );
}

/// 64-bit `WrapMul`/`WrapAdd` emitted by `proven_index` for dynamic-extent rank-3 indexing
/// certifies a runtime stripe with `requires_no_wrap = true` and matches the oracle across chunks.
#[test]
fn runtime_row_stripe_certifies_64bit_proven_index_wrap_arithmetic() {
    let wrap_add = |a, b| Expr::Arith(ArithOp::WrapAdd, Box::new(a), Box::new(b));
    let wrap_mul = |a, b| Expr::Arith(ArithOp::WrapMul, Box::new(a), Box::new(b));

    let mut k = KernelBuilder::new("rank3_i64_wrap");
    let a = k.buffer("a", ScalarType::F32, Access::ReadWrite);
    let b = k.buffer("b", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let ext_a = k.extent(&a, 1);
    let ext_b = k.extent(&b, 2);
    k.assumptions(vec![eq(ext_b.clone(), ext_a.clone())]);

    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let beam_a = convert(ext_a, ScalarType::I64);
    let beam_b = convert(ext_b, ScalarType::I64);
    let s = k.declare(ScalarType::I64);
    let bi = k.declare(ScalarType::I64);

    // Write `a[[tid, bi]] = tid + 1` with 64-bit wrapping index arithmetic.
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam_a.clone()),
            |k| {
                let idx = wrap_add(wrap_mul(tid.get(), beam_a.clone()), bi.get());
                k.store(
                    a.at(idx),
                    add(convert(tid.get(), ScalarType::F32), lit_f32(1.0)),
                );
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Write `b[[tid, s, bi]] = a[[tid, bi]] + s` with 64-bit wrapping index arithmetic.
    k.assign(s, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(s.get(), lit_i64(4)),
            |k| {
                k.assign(bi, lit_i64(0));
                k.loop_(|k| {
                    k.if_else(
                        lt(bi.get(), beam_a.clone()),
                        |k| {
                            let idx_a = wrap_add(wrap_mul(tid.get(), beam_a.clone()), bi.get());
                            let idx_b = wrap_add(
                                wrap_mul(add(mul(tid.get(), lit_i64(4)), s.get()), beam_b.clone()),
                                bi.get(),
                            );
                            let val = add(a.load(idx_a), convert(s.get(), ScalarType::F32));
                            k.store(b.at(idx_b), val);
                            k.assign(bi, add(bi.get(), lit_i64(1)));
                        },
                        |k| k.break_(),
                    );
                });
                k.assign(s, add(s.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Sum `b[[tid, s, bi]]` into `out[[tid]]`.
    let sum = k.declare(ScalarType::F32);
    k.assign(sum, lit_f32(0.0));
    k.assign(s, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(s.get(), lit_i64(4)),
            |k| {
                k.assign(bi, lit_i64(0));
                k.loop_(|k| {
                    k.if_else(
                        lt(bi.get(), beam_a.clone()),
                        |k| {
                            let idx_b = wrap_add(
                                wrap_mul(add(mul(tid.get(), lit_i64(4)), s.get()), beam_b.clone()),
                                bi.get(),
                            );
                            k.assign(sum, add(sum.get(), b.load(idx_b)));
                            k.assign(bi, add(bi.get(), lit_i64(1)));
                        },
                        |k| k.break_(),
                    );
                });
                k.assign(s, add(s.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });
    k.store(out.at(tid.get()), sum.get());

    let program = one_stage(k.finish(), grid(4));
    let specs = runtime_row_stripe_specs(&program.stages[0]);
    let spec_a = specs.get(&(MemorySpace::Global, "a".into()));
    let spec_b = specs.get(&(MemorySpace::Global, "b".into()));
    assert!(
        spec_a.is_some_and(|s| s.stride == Size::extent("a", 1) && s.requires_no_wrap),
        "{specs:?}"
    );
    assert!(
        spec_b.is_some_and(
            |s| s.stride == Size::lit(4).times(Size::extent("b", 2)) && s.requires_no_wrap
        ),
        "{specs:?}"
    );

    let memory = Memory::new()
        .with_buffer("a", f32_buffer(&[0.0; 4 * 5]))
        .with_buffer("b", f32_buffer(&[0.0; 4 * 4 * 5]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("a", 1, 5)
        .with_extent("b", 2, 5);
    assert_matches_oracle(&program, &memory, &[(0, 4)]);
    assert_matches_oracle(&program, &memory, &[(0, 2), (2, 4)]);
}

/// 32-bit `WrapMul`/`WrapAdd` can wrap modulo `2^32` even when `total_lanes * stride < 2^64`,
/// so it must never certify a runtime stripe (even if widened to `i64` afterward).
#[test]
fn narrow_u32_wrapping_index_does_not_certify_runtime_stripe() {
    let wrap_add = |a, b| Expr::Arith(ArithOp::WrapAdd, Box::new(a), Box::new(b));
    let wrap_mul = |a, b| Expr::Arith(ArithOp::WrapMul, Box::new(a), Box::new(b));

    let mut k = KernelBuilder::new("u32_wrap_rejected");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let beam = k.extent(&buf, 1);
    let tid = k.declare(ScalarType::U32);
    k.assign(
        tid,
        add(mul(expr::group_x(), expr::group_size_x()), thread_x()),
    );
    let bi = k.declare(ScalarType::U32);
    k.assign(bi, lit_u32(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                let idx = convert(
                    wrap_add(wrap_mul(tid.get(), beam.clone()), bi.get()),
                    ScalarType::I64,
                );
                k.store(buf.at(idx), lit_f32(1.0));
                k.assign(bi, add(bi.get(), lit_u32(1)));
            },
            |k| k.break_(),
        );
    });

    let program = one_stage(k.finish(), grid(4));
    let stripes = runtime_row_stripes(&program.stages[0]);
    assert!(
        !stripes.contains_key(&(MemorySpace::Global, "buf".into())),
        "32-bit wrapping arithmetic must not certify a runtime stripe: {stripes:?}"
    );
}

/// When a 64-bit wrapping runtime stripe's `total_lanes * stride` overflows `u64`, the runtime
/// `no_wrap` guard must disable scratch reads so a wrapped write from another lane cannot alias.
#[test]
fn overflowing_64bit_wrap_stripe_falls_back_to_snapshot_at_runtime() {
    let wrap_add = |a, b| Expr::Arith(ArithOp::WrapAdd, Box::new(a), Box::new(b));
    let wrap_mul = |a, b| Expr::Arith(ArithOp::WrapMul, Box::new(a), Box::new(b));

    let mut k = KernelBuilder::new("u64_wrap_runtime_guard");
    let buf = k.buffer("buf", ScalarType::F32, Access::ReadWrite);
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let ext = k.extent(&buf, 1);
    let beam = convert(ext, ScalarType::I64);
    let tid = k.declare(ScalarType::I64);
    k.assign(tid, linear_lane_i64());
    let bi = k.declare(ScalarType::I64);

    // Store at `((tid * 2^62) * ext) + bi` with `ext = 2`: stride = 2^63, so for grid(4),
    // lane 0 writes cell 0 and lane 2 wraps `2 * 2^63 == 0 (mod 2^64)` into cell 0!
    // Only lanes 0 and 2 store (at bi == 0), then every lane loads cell 0 via a distinct expr.
    k.assign(bi, lit_i64(0));
    k.loop_(|k| {
        k.if_else(
            lt(bi.get(), beam.clone()),
            |k| {
                k.if_then(eq(bi.get(), lit_i64(0)), |k| {
                    k.if_then(
                        eq(
                            Expr::Arith(ArithOp::BitAnd, Box::new(tid.get()), Box::new(lit_i64(1))),
                            lit_i64(0),
                        ),
                        |k| {
                            let idx = wrap_add(
                                wrap_mul(wrap_mul(tid.get(), lit_i64(1_i64 << 62)), beam.clone()),
                                bi.get(),
                            );
                            k.store(
                                buf.at(idx),
                                add(lit_f32(10.0), convert(tid.get(), ScalarType::F32)),
                            );
                        },
                    );
                });
                k.assign(bi, add(bi.get(), lit_i64(1)));
            },
            |k| k.break_(),
        );
    });

    // Load cell 0 through a non-`owns_cell` expression: because `4 * 2^63` overflows `u64`,
    // `no_wrap` is false and every lane must read the seeded snapshot `5.0`, never scratch.
    k.store(out.at(tid.get()), buf.load(lit_i64(0)));

    let program = one_stage(k.finish(), grid(4));
    let specs = runtime_row_stripe_specs(&program.stages[0]);
    assert!(
        specs
            .get(&(MemorySpace::Global, "buf".into()))
            .is_some_and(|s| s.requires_no_wrap),
        "{specs:?}"
    );

    let memory = Memory::new()
        .with_buffer("buf", f32_buffer(&[5.0; 4]))
        .with_buffer("out", f32_buffer(&[0.0; 4]))
        .with_extent("buf", 1, 2);
    let result = native(&program, &memory, &[(0, 4)]);
    assert_eq!(result.status[0], 0, "status={:?}", result.status);
    let out_floats: Vec<f32> = result.buffers["out"]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        out_floats,
        vec![5.0, 5.0, 5.0, 5.0],
        "overflowing 64-bit wrap stripe must fall back to snapshot, never aliased scratch"
    );
}
