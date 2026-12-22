//! Lane-kernel LLVM IR assertions migrated from `crates/radix-kir-lower` tests
//! (`tensor_test`, `vectorize_test`, `lane_bits`, `lane_decimal`, `lane_f16_fma`,
//! `lane_import_call`, `lane_numbers`, `lane_packed`, `lane_records`,
//! `lane_rounding_default`, `tensor_runtime`).

use crate::{llvm_targets, print_llvm};
use radix_kir::build::expr::{
    add, bit_and, bit_xor, bitcast, convert, convert_with, decimal, div, eq, float_from_bits,
    float_to_bits, fma, ge, group_size_x, group_x, lit_int, lit_u64, load_wide, lt, math, mul, neg,
    rem, select, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::decimal::DecimalRounding;
use radix_kir::ir::{
    ArithOp, CompareOp, DecimalOp, Expr, FloatBits, MathFn, Rounding, StorePolicy,
};
use radix_kir::printer::Printer;
use radix_kir::types::AccessWidth;
use radix_kir::{
    Access, AlignFact, KernelTier, Launch, Program, ScalarType, Size, Target, validate,
};
use radix_kir_llvm::LlvmPrinter;

const LANES: u64 = 10;
const WORKGROUP: u64 = 8;

fn i64_lit(value: i128) -> Expr {
    lit_int(ScalarType::I64, value)
}

fn lane_i64() -> Expr {
    convert(
        add(mul(group_x(), group_size_x()), thread_x()),
        ScalarType::I64,
    )
}

/// Migrated from `lane/tensor_test.rs::the_packed_computed_store_prints_as_one_vector_store`.
#[test]
fn packed_computed_f32_store_prints_as_vector_store_on_llvm() {
    for count in [4u64, 256] {
        for (printer, target, _) in llvm_targets() {
            let mut k = KernelBuilder::new("neg_vec4");
            let src = k.buffer("b0", ScalarType::F32, Access::Read);
            let dst = k.buffer("b1", ScalarType::F32, Access::Write);
            let base = k.bind(mul(lane_i64(), i64_lit(4)));
            k.if_then(lt(base.clone(), i64_lit(i128::from(count))), |k| {
                let packed = k.bind(load_wide(
                    src.at(base.clone()),
                    AccessWidth::W4,
                    AlignFact::Bytes(16),
                ));
                let negated = Expr::Pack {
                    lanes: (0..4u8)
                        .map(|lane| {
                            neg(Expr::Extract {
                                vector: Box::new(packed.clone()),
                                lane,
                            })
                        })
                        .collect(),
                };
                k.store_with(dst.at(base), negated, AccessWidth::W4, StorePolicy::Plain);
            });
            let mut p = ProgramBuilder::new("neg_vec4", &target, KernelTier::Default);
            p.stage(
                k.finish(),
                Launch::linear(Size::lit(64), Size::lit((count / 4).div_ceil(64))),
            );
            let printed = print_llvm(&printer, &p.build(), &target);
            let llvm = printed.artifact.text().expect("LLVM text");
            assert!(
                llvm.contains("store <4 x float>"),
                "count {count} {}: {llvm}",
                target.id
            );
        }
    }
}

/// Migrated from `lane/tensor_test.rs::the_i32_elementwise_kernel_prints_s32_wide_loads_and_scalar_stores`.
#[test]
fn i32_elementwise_wide_loads_with_scalar_stores_avoid_vector_store_on_llvm() {
    for count in [4u64, 256] {
        for (printer, target, _) in llvm_targets() {
            let mut k = KernelBuilder::new("xor_i32");
            let src = k.buffer("b0", ScalarType::I32, Access::Read);
            let dst = k.buffer("b1", ScalarType::I32, Access::Write);
            let base = k.bind(mul(lane_i64(), i64_lit(4)));
            k.if_then(lt(base.clone(), i64_lit(i128::from(count))), |k| {
                let wide = k.bind(load_wide(
                    src.at(base.clone()),
                    AccessWidth::W4,
                    AlignFact::Bytes(16),
                ));
                for lane in 0..4u8 {
                    let elem = Expr::Extract {
                        vector: Box::new(wide.clone()),
                        lane,
                    };
                    let val = bit_xor(elem, lit_int(ScalarType::I32, 0x55));
                    k.store(dst.at(add(base.clone(), i64_lit(i128::from(lane)))), val);
                }
            });
            let mut p = ProgramBuilder::new("xor_i32", &target, KernelTier::Default);
            p.stage(
                k.finish(),
                Launch::linear(Size::lit(64), Size::lit((count / 4).div_ceil(64))),
            );
            let printed = print_llvm(&printer, &p.build(), &target);
            let llvm = printed.artifact.text().expect("LLVM text");
            assert!(
                !llvm.contains("store <4 x"),
                "count {count} {}: no computed integer pack stores: {llvm}",
                target.id
            );
        }
    }
}

/// Migrated from `lane/vectorize_test.rs`: aligned vector loads (W2 and W4 across
/// scalar types including narrow ints, half floats, and 64-bit scalars) vs unaligned
/// scalar fallback on NVPTX and AMDGCN LLVM.
#[test]
fn vectorized_walk_prints_aligned_vector_load_and_unaligned_scalar_loads_on_llvm() {
    for (scalar, width, llvm_ty) in [
        (ScalarType::F32, AccessWidth::W4, "<4 x float>"),
        (ScalarType::F32, AccessWidth::W2, "<2 x float>"),
        (ScalarType::I32, AccessWidth::W4, "<4 x i32>"),
        (ScalarType::I32, AccessWidth::W2, "<2 x i32>"),
        (ScalarType::U32, AccessWidth::W4, "<4 x i32>"),
        (ScalarType::U8, AccessWidth::W4, "<4 x i8>"),
        (ScalarType::I8, AccessWidth::W4, "<4 x i8>"),
        (ScalarType::I16, AccessWidth::W4, "<4 x i16>"),
        (ScalarType::U16, AccessWidth::W4, "<4 x i16>"),
        (ScalarType::F16, AccessWidth::W4, "<4 x half>"),
        (ScalarType::Bf16, AccessWidth::W4, "<4 x bfloat>"),
        (ScalarType::I64, AccessWidth::W2, "<2 x i64>"),
        (ScalarType::U64, AccessWidth::W2, "<2 x i64>"),
        (ScalarType::F64, AccessWidth::W2, "<2 x double>"),
    ] {
        let lanes = match width {
            AccessWidth::W2 => 2u32,
            AccessWidth::W4 => 4u32,
            _ => unreachable!(),
        };
        let aligned_bytes = lanes * scalar.size_bytes();
        for (printer, target, _) in llvm_targets() {
            if scalar == ScalarType::F64 && target == Target::amdgcn_gfx942() {
                continue;
            }
            let build = |row_width: i128, align: AlignFact| {
                let mut k = KernelBuilder::new("walk");
                let src = k.buffer("src", scalar, Access::Read);
                let dst = k.buffer("dst", scalar, Access::Write);
                let row = k.bind(lane_i64());
                let base = k.bind(mul(row.clone(), i64_lit(row_width)));
                let load = load_wide(src.at(base), width, align);
                let val = k.bind(load);
                let lane0 = Expr::Extract {
                    vector: Box::new(val),
                    lane: 0,
                };
                k.store(dst.at(row), lane0);
                let mut p = ProgramBuilder::new("walk", &target, KernelTier::Default);
                p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
                p.build()
            };

            let aligned = print_llvm(
                &printer,
                &build(8, AlignFact::Bytes(aligned_bytes)),
                &target,
            )
            .artifact
            .text()
            .unwrap()
            .to_owned();
            assert_eq!(
                aligned.matches(&format!("load {llvm_ty}")).count(),
                1,
                "{} {scalar:?} {width:?} aligned:\n{aligned}",
                target.id
            );

            // Unaligned row width (11): scalar loads, no vector load.
            let unaligned = print_llvm(&printer, &build(11, AlignFact::Element), &target)
                .artifact
                .text()
                .unwrap()
                .to_owned();
            assert!(
                !unaligned.contains(&format!("load {llvm_ty}")),
                "{} {scalar:?} {width:?} unaligned:\n{unaligned}",
                target.id
            );
        }
    }
}

/// Migrated from `tests/lane_bits.rs`.
#[test]
fn lane_bits_shift_guard_and_bitcast_print_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        let mut p = ProgramBuilder::new("bits", &target, KernelTier::Default);
        let mut k = KernelBuilder::new("bits");
        let xs = k.buffer("xs", ScalarType::U32, Access::Read);
        let counts = k.buffer("counts", ScalarType::I64, Access::Read);
        let floats = k.buffer("floats", ScalarType::F32, Access::Read);
        let shl = k.buffer("shl", ScalarType::U32, Access::Write);
        let shr = k.buffer("shr", ScalarType::U32, Access::Write);
        let not = k.buffer("not", ScalarType::U32, Access::Write);
        let pattern = k.buffer("pattern", ScalarType::U32, Access::Write);
        let back = k.buffer("back", ScalarType::F32, Access::Write);
        let i = k.bind(lane_i64());
        let x = k.bind(convert(xs.load(i.clone()), ScalarType::U64));
        let count = k.bind(convert(counts.load(i.clone()), ScalarType::U64));
        let mask = lit_u64(0xffff_ffff);
        k.store(
            shl.at(i.clone()),
            convert(
                bit_and(
                    Expr::arith(ArithOp::WrapShl, x.clone(), count.clone()),
                    mask.clone(),
                ),
                ScalarType::U32,
            ),
        );
        k.store(
            shr.at(i.clone()),
            convert(Expr::arith(ArithOp::Shr, x.clone(), count), ScalarType::U32),
        );
        k.store(
            not.at(i.clone()),
            convert(bit_xor(x, mask), ScalarType::U32),
        );
        let value = k.bind(floats.load(i.clone()));
        let bits = k.bind(convert(bitcast(value, ScalarType::U32), ScalarType::U64));
        k.store(
            pattern.at(i.clone()),
            convert(bits.clone(), ScalarType::U32),
        );
        k.store(
            back.at(i),
            bitcast(convert(bits, ScalarType::U32), ScalarType::F32),
        );
        p.stage(
            k.finish(),
            Launch::linear(Size::lit(WORKGROUP), Size::lit(1)),
        );
        let text = print_llvm(&printer, &p.build(), &target)
            .artifact
            .text()
            .unwrap()
            .to_owned();
        assert!(text.contains("icmp uge i64"), "{}: {text}", target.id);
        assert!(text.contains("bitcast float"), "{}: {text}", target.id);
    }
}

/// Migrated from `tests/lane_bits.rs` half-float bit conversions on AMDGCN/NVPTX.
#[test]
fn lane_half_float_bit_conversions_print_on_llvm() {
    for (half, format) in [
        (ScalarType::F16, FloatBits::Half),
        (ScalarType::Bf16, FloatBits::Brain),
    ] {
        for (printer, target, _) in llvm_targets() {
            let mut p = ProgramBuilder::new("half_bits", &target, KernelTier::Default);
            let mut k = KernelBuilder::new("half_bits");
            let raw = k.buffer("raw", ScalarType::U16, Access::Read);
            let out_f32 = k.buffer("out_f32", ScalarType::F32, Access::Write);
            let out_half = k.buffer("out_half", half, Access::Write);
            let out_u16 = k.buffer("out_u16", ScalarType::U16, Access::Write);
            let i = k.bind(lane_i64());
            let word = convert(raw.load(i.clone()), ScalarType::U32);
            let f = k.bind(float_from_bits(word, format));
            k.store(out_f32.at(i.clone()), f.clone());
            k.store(out_half.at(i.clone()), f.clone());
            k.store(
                out_u16.at(i),
                convert(float_to_bits(f, format), ScalarType::U16),
            );
            p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(1)));
            print_llvm(&printer, &p.build(), &target);
        }
    }
}

/// Migrated from `tests/lane_f16_fma.rs`: native `f16` `Expr::Fma` is refused on AMDGCN.
#[test]
fn f16_fma_is_refused_on_amdgcn_llvm() {
    let target = Target::amdgcn_gfx942();
    let mut p = ProgramBuilder::new("f16_fma", &target, KernelTier::Default);
    let mut k = KernelBuilder::new("f16_fma");
    let x = k.buffer("x", ScalarType::F16, Access::Read);
    let y = k.buffer("y", ScalarType::F16, Access::Write);
    let i = k.bind(lane_i64());
    let v = k.bind(x.load(i.clone()));
    let half_v = || convert(v.clone(), ScalarType::F16);
    k.store(
        y.at(i),
        convert(fma(half_v(), half_v(), half_v()), ScalarType::F32),
    );
    p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(1)));
    let program = p.build();
    validate(&program, &target).expect("KIR validates");
    assert!(
        LlvmPrinter::amdgcn_gfx942()
            .print(&program, &target)
            .is_err(),
        "unsupported f16 FMA on AMDGCN must refuse"
    );
}

/// Migrated from `tests/lane_decimal.rs` & `tests/lane_rounding_default.rs`.
#[test]
fn lane_decimal_arithmetic_floor_and_sqrt_print_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        let mut p = ProgramBuilder::new("decimal", &target, KernelTier::Default);
        let mut k = KernelBuilder::new("decimal");
        let a = k.buffer("a", ScalarType::I64, Access::Read);
        let b = k.buffer("b", ScalarType::I64, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let rounded = k.buffer("rounded", ScalarType::I32, Access::Write);
        let root_out = k.buffer("root_out", ScalarType::I64, Access::Write);
        let less = k.buffer("less", ScalarType::Bool, Access::Write);
        let i = k.bind(lane_i64());
        k.if_then(ge(i.clone(), i64_lit(12)), |k| k.return_());
        let wa = k.bind(decimal(DecimalOp::Widen, vec![a.load(i.clone())]));
        let wb = k.bind(decimal(DecimalOp::Widen, vec![b.load(i.clone())]));
        let sum = k.bind(decimal(DecimalOp::Add, vec![wa.clone(), wb.clone()]));
        let stored = k.bind(decimal(DecimalOp::Store, vec![sum.clone()]));
        k.store(
            out.at(i.clone()),
            select(
                decimal(DecimalOp::IsBad, vec![stored.clone()]),
                i64_lit(-1),
                decimal(DecimalOp::Mantissa(ScalarType::I64), vec![stored]),
            ),
        );
        let floored = k.bind(decimal(
            DecimalOp::ToInt {
                mode: DecimalRounding::Floor,
                to: ScalarType::I64,
            },
            vec![sum],
        ));
        k.store_with(
            rounded.at(i.clone()),
            select(
                decimal(DecimalOp::IsBad, vec![floored.clone()]),
                i64_lit(-99),
                decimal(DecimalOp::Mantissa(ScalarType::I64), vec![floored]),
            ),
            AccessWidth::W1,
            StorePolicy::Saturating,
        );
        let root = k.bind(decimal(DecimalOp::Sqrt, vec![wa.clone()]));
        let root_stored = k.bind(decimal(DecimalOp::Store, vec![root]));
        k.store(
            root_out.at(i.clone()),
            decimal(DecimalOp::Mantissa(ScalarType::I64), vec![root_stored]),
        );
        k.store(
            less.at(i),
            decimal(DecimalOp::Compare(CompareOp::Lt), vec![wa, wb]),
        );
        p.stage(
            k.finish(),
            Launch::linear(Size::lit(WORKGROUP), Size::lit(2)),
        );
        let printed = print_llvm(&printer, &p.build(), &target);
        let text = printed.artifact.text().unwrap();
        assert!(
            text.contains("call %kir.d @kir.dec.sqrt("),
            "{}: {text}",
            target.id
        );
    }
}

/// Migrated from `tests/lane_rounding_default.rs::f32_floor_i64_boundaries_and_target_printers`.
#[test]
fn f32_floor_to_i64_prints_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        let mut p = ProgramBuilder::new("f32_floor_i64", &target, KernelTier::Default);
        let mut k = KernelBuilder::new("f32_floor_i64");
        let xs = k.buffer("xs", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let i = k.bind(lane_i64());
        let floored = math(MathFn::Floor, vec![xs.load(i.clone())]);
        let conv = convert_with(
            floored,
            ScalarType::I64,
            StorePolicy::Saturating,
            Rounding::TowardZero,
        );
        k.store(out.at(i), conv);
        p.stage(k.finish(), Launch::linear(Size::lit(8), Size::lit(1)));
        print_llvm(&printer, &p.build(), &target);
    }
}

pub fn numbers_program(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("numbers", target, KernelTier::Default);
    let mut k = KernelBuilder::new("numbers");
    let xs = k.buffer("xs", ScalarType::I32, Access::Read);
    let ys = k.buffer("ys", ScalarType::I8, Access::Read);
    let flags = k.buffer("flags", ScalarType::Bool, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let wrapped = k.buffer("wrapped", ScalarType::U8, Access::Write);
    let clamped = k.buffer("clamped", ScalarType::I16, Access::Write);
    let less = k.buffer("less", ScalarType::Bool, Access::Write);
    let i = k.bind(lane_i64());
    k.if_then(ge(i.clone(), i64_lit(i128::from(LANES))), |k| k.return_());
    let x = k.bind(convert(xs.load(i.clone()), ScalarType::I64));
    let y = k.bind(convert(ys.load(i.clone()), ScalarType::I64));
    let divisor = k.bind(select(eq(y.clone(), i64_lit(0)), i64_lit(1), y.clone()));
    let acc = k.var(ScalarType::I64, i64_lit(0));
    let j = k.var(ScalarType::I64, i64_lit(0));
    k.loop_(|k| {
        k.if_then(ge(j.get(), i64_lit(5)), |k| k.break_());
        k.assign(j, Expr::arith(ArithOp::WrapAdd, j.get(), i64_lit(1)));
        k.assign(acc, mul(x.clone(), i64_lit(2)));
    });
    let offset = select(flags.load(i.clone()), i64_lit(7), i64_lit(-7));
    let total = add(
        add(
            add(
                mul(div(x.clone(), divisor.clone()), i64_lit(1000)),
                rem(x.clone(), divisor),
            ),
            acc.get(),
        ),
        offset,
    );
    k.store(out.at(i.clone()), total);
    k.store_with(
        wrapped.at(i.clone()),
        x.clone(),
        AccessWidth::W1,
        StorePolicy::Wrapping,
    );
    k.store_with(
        clamped.at(i.clone()),
        mul(x.clone(), i64_lit(1000)),
        AccessWidth::W1,
        StorePolicy::Saturating,
    );
    k.store(less.at(i.clone()), lt(x, y));
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

pub fn trapping_program(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("trapping", target, KernelTier::Default);
    let mut k = KernelBuilder::new("trapping");
    let xs = k.buffer("xs", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I8, Access::Write);
    let i = k.bind(lane_i64());
    k.if_then(ge(i.clone(), i64_lit(i128::from(LANES))), |k| k.return_());
    k.store_with(
        out.at(i.clone()),
        convert(xs.load(i), ScalarType::I64),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

pub fn converts_program(target: &Target) -> Program {
    let mut p = ProgramBuilder::new("converts", target, KernelTier::Default);
    let mut k = KernelBuilder::new("converts");
    let xs = k.buffer("xs", ScalarType::F32, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let i = k.bind(lane_i64());
    k.if_then(ge(i.clone(), i64_lit(i128::from(LANES))), |k| k.return_());
    let truncated = convert_with(
        xs.load(i.clone()),
        ScalarType::I64,
        StorePolicy::Saturating,
        Rounding::TowardZero,
    );
    let narrowed = convert(
        convert_with(
            truncated,
            ScalarType::I8,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
        ScalarType::I64,
    );
    k.store(out.at(i), narrowed);
    p.stage(
        k.finish(),
        Launch::linear(Size::lit(WORKGROUP), Size::lit(LANES.div_ceil(WORKGROUP))),
    );
    p.build()
}

/// Migrated from `tests/lane_numbers.rs`.
#[test]
fn lane_numbers_converts_and_trapping_print_on_llvm() {
    for (printer, target, _) in llvm_targets() {
        for program in [
            numbers_program(&target),
            converts_program(&target),
            trapping_program(&target),
        ] {
            print_llvm(&printer, &program, &target);
        }
    }
}

/// Migrated from `tests/lane_packed.rs`: bitfield decode (4, 6, 34, 63 bits) on LLVM.
#[test]
fn bit_packed_decode_prints_on_llvm() {
    for (bits, signed) in [
        (4_u32, false),
        (6_u32, false),
        (34_u32, false),
        (63_u32, true),
    ] {
        for (printer, target, _) in llvm_targets() {
            let mut p = ProgramBuilder::new("packed_decode", &target, KernelTier::Default);
            let mut k = KernelBuilder::new("packed_decode");
            let words = k.buffer("words", ScalarType::U32, Access::Read);
            let out = k.buffer(
                "out",
                if signed {
                    ScalarType::I64
                } else {
                    ScalarType::U64
                },
                Access::Write,
            );
            let i = k.bind(lane_i64());
            let bit_pos = k.bind(mul(i.clone(), i64_lit(i128::from(bits))));
            let word_idx = k.bind(div(bit_pos.clone(), i64_lit(32)));
            let bit_off = k.bind(convert(rem(bit_pos, i64_lit(32)), ScalarType::U64));
            let lo = convert(words.load(word_idx.clone()), ScalarType::U64);
            let hi = convert(words.load(add(word_idx, i64_lit(1))), ScalarType::U64);
            let shifted = Expr::arith(ArithOp::Shr, lo, bit_off.clone());
            let combined = Expr::arith(
                ArithOp::BitOr,
                shifted,
                Expr::arith(
                    ArithOp::WrapShl,
                    hi,
                    Expr::arith(ArithOp::WrapSub, lit_u64(32), bit_off),
                ),
            );
            let mask = lit_u64(if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            });
            let masked = bit_and(combined, mask);
            let value = if signed {
                convert(masked, ScalarType::I64)
            } else {
                masked
            };
            k.store(out.at(i), value);
            p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
            print_llvm(&printer, &p.build(), &target);
        }
    }
}

#[path = "lane_import_records_test.rs"]
mod lane_import_records_test;
