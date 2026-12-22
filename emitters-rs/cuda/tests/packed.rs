//! Packed buffers, `IntDot`, `FloatFromBits`, and `MulHi` printed and linted
//! through the PTX printer.

use crate::common::lint::lint;
use crate::common::recipes::nvptx;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{
    add, convert, float_from_bits, float_to_bits, int_dot, lit_i32, lit_int, lit_u64, mul_hi,
    thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::FloatBits;
use radix_kir::printer::Printer;
use radix_kir::types::{AccessWidth, ElemType, Packed};
use radix_kir::{Access, AlignFact, KernelTier, Launch, ScalarType, Size, validate};

#[test]
fn packed_load_int_dot_and_float_from_bits_print_and_lint() {
    let target = nvptx();
    let mut k = KernelBuilder::new("packed_ops");
    let w = k.buffer(
        "w",
        ElemType::Packed(Packed { bits: 8, block: 32 }),
        Access::Read,
    );
    let out_i = k.buffer("out_i", ScalarType::I32, Access::Write);
    let out_f = k.buffer("out_f", ScalarType::F32, Access::Write);
    let tid = thread_x();
    let b1 = k.bind(w.packed_load(tid.clone(), AccessWidth::W1));
    let b2 = w.packed_load(tid.clone(), AccessWidth::W2);
    let b4 = k.bind(w.packed_load(tid.clone(), AccessWidth::W4));
    let d_ss = int_dot(b4.clone(), b4.clone(), lit_i32(0), true, true);
    let d_su = int_dot(b4.clone(), b1.clone(), d_ss, true, false);
    let d_us = int_dot(b1.clone(), b4.clone(), d_su, false, true);
    let d_uu = int_dot(b1, b4, d_us, false, false);
    k.store(out_i.at(tid.clone()), d_uu);
    let h = float_from_bits(b2.clone(), FloatBits::Half);
    let bf = float_from_bits(b2, FloatBits::Brain);
    k.store(out_f.at(tid), add(h, bf));

    let mut program = ProgramBuilder::new("packed_ops", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    // The two bound packed loads must feed the correct signedness positions,
    // and every accumulator must be the preceding dot (not another input).
    let before_dot = text.split("dp4a.").next().unwrap();
    let destination = |line: &str| {
        line.split_once(' ')
            .unwrap()
            .1
            .split(',')
            .next()
            .unwrap()
            .to_owned()
    };
    let w1 = destination(
        before_dot
            .lines()
            .find(|l| l.trim_start().starts_with("ld.global.u8 "))
            .unwrap()
            .trim(),
    );
    let w4 = destination(
        before_dot
            .lines()
            .filter(|l| l.trim_start().starts_with("or.b32 "))
            .last()
            .unwrap()
            .trim(),
    );
    let zero = destination(
        before_dot
            .lines()
            .find(|l| l.trim_start().starts_with("mov.s32 ") && l.trim_end().ends_with(", 0;"))
            .unwrap()
            .trim(),
    );
    let dots: Vec<_> = text
        .lines()
        .map(str::trim)
        .filter(|l| l.starts_with("dp4a."))
        .collect();
    assert_eq!(dots.len(), 4, "{text}");
    let mut acc = zero;
    for (line, (op, a, b)) in dots.iter().zip([
        ("dp4a.s32.s32", &w4, &w4),
        ("dp4a.s32.u32", &w4, &w1),
        ("dp4a.u32.s32", &w1, &w4),
        ("dp4a.u32.u32", &w1, &w4),
    ]) {
        let (opcode, args) = line.split_once(' ').unwrap();
        let args: Vec<_> = args.trim_end_matches(';').split(", ").collect();
        assert_eq!(opcode, op, "{text}");
        assert_eq!(args.len(), 4, "{text}");
        assert_eq!(&args[1..], [a.as_str(), b.as_str(), acc.as_str()], "{text}");
        acc = args[0].to_owned();
    }
    assert!(
        text.lines()
            .any(|l| l.trim().starts_with("st.global.s32 ")
                && l.trim().ends_with(&format!(", {acc};"))),
        "{text}"
    );
    for needle in [
        "ld.global.u8 ",
        "dp4a.s32.s32 ",
        "dp4a.s32.u32 ",
        "dp4a.u32.s32 ",
        "dp4a.u32.u32 ",
        "cvt.f32.f16 ",
    ] {
        assert!(text.contains(needle), "missing `{needle}`:\n{text}");
    }
}

#[test]
fn aligned_packed_loads_use_wide_instructions_and_unaligned_ones_use_bytes() {
    let target = nvptx();
    let mut k = KernelBuilder::new("packed_alignment");
    let packed = k.buffer(
        "packed",
        ElemType::Packed(Packed { bits: 8, block: 1 }),
        Access::Read,
    );
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let loads = [
        packed.packed_load_aligned(lit_u64(0), AccessWidth::W2, AlignFact::Bytes(2)),
        packed.packed_load_aligned(lit_u64(4), AccessWidth::W4, AlignFact::Bytes(4)),
        packed.packed_load_aligned(lit_u64(1), AccessWidth::W2, AlignFact::Bytes(1)),
        packed.packed_load_aligned(lit_u64(2), AccessWidth::W4, AlignFact::Bytes(2)),
    ];
    for (index, value) in loads.into_iter().enumerate() {
        k.store(out.at(lit_u64(index as u64)), value);
    }
    let mut program = ProgramBuilder::new("packed_alignment", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(text.contains("ld.global.u16 "), "{text}");
    assert!(text.contains("ld.global.u32 "), "{text}");
    assert_eq!(text.matches("ld.global.u8 ").count(), 6, "{text}");
}

/// A 64-bit packed byte offset narrows to `mad.wide.u32` when the range facts
/// prove it is in `[0, u32::MAX]`; an unproven one keeps the 64-bit `mad.lo`.
#[test]
fn a_proven_packed_offset_narrows_and_an_unproven_one_stays_wide() {
    let target = nvptx();
    let mut k = KernelBuilder::new("packed_index");
    let packed = k.buffer(
        "packed",
        ElemType::Packed(Packed { bits: 8, block: 1 }),
        Access::Read,
    );
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let proven = convert(thread_x(), ScalarType::U64);
    let unproven = k.scalar("n", ScalarType::U64);
    let a = packed.packed_load(proven, AccessWidth::W1);
    let b = packed.packed_load(unproven, AccessWidth::W1);
    k.store(out.at(thread_x()), add(a, b));
    let mut program = ProgramBuilder::new("packed_index", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("cvt.u32.u64"),
        "missing the narrowing conversion:\n{text}"
    );
    assert!(
        text.contains("mad.wide.u32"),
        "proven offset did not narrow:\n{text}"
    );
    assert!(
        text.contains("mad.lo.u64"),
        "unproven offset narrowed:\n{text}"
    );
}

#[test]
fn mul_hi_prints_and_lints_for_signed_and_unsigned() {
    let target = nvptx();
    let mut k = KernelBuilder::new("mulhi");
    let out_s = k.buffer("out_s", ScalarType::I64, Access::Write);
    let out_u = k.buffer("out_u", ScalarType::U64, Access::Write);
    let tid = thread_x();
    k.store(
        out_s.at(tid.clone()),
        mul_hi(lit_int(ScalarType::I64, -3), lit_int(ScalarType::I64, 7)),
    );
    k.store(out_u.at(tid), mul_hi(lit_u64(u64::MAX), lit_u64(3)));
    let mut program = ProgramBuilder::new("mulhi", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(text.contains("mul.hi.s64 "), "{text}");
    assert!(text.contains("mul.hi.u64 "), "{text}");
}

#[test]
fn float_to_bits_half_and_brain_print_and_lint() {
    let target = nvptx();
    let mut k = KernelBuilder::new("float_to_bits");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let out_h = k.buffer("out_h", ScalarType::U32, Access::Write);
    let out_b = k.buffer("out_b", ScalarType::U32, Access::Write);
    let tid = thread_x();
    let v = k.bind(x.load(tid.clone()));
    k.store(
        out_h.at(tid.clone()),
        float_to_bits(v.clone(), FloatBits::Half),
    );
    k.store(out_b.at(tid), float_to_bits(v, FloatBits::Brain));

    let mut program = ProgramBuilder::new("float_to_bits", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let program = program.build();
    validate(&program, &target).expect("validates");
    let printed = PtxPrinter::nvptx()
        .print(&program, &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    for needle in ["cvt.rn.f16.f32 ", "cvt.rn.bf16.f32 ", "cvt.u32.u16 "] {
        assert!(text.contains(needle), "missing `{needle}`:\n{text}");
    }
}

#[test]
fn packed_and_float_bits_word_shifts() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for kind in 0..5 {
        let target = nvptx();
        let mut k = KernelBuilder::new("word_shift");
        let packed = k.buffer(
            "packed",
            ElemType::Packed(Packed { bits: 8, block: 32 }),
            Access::Read,
        );
        let floats = k.buffer("floats", ScalarType::F32, Access::Read);
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let leaf = match kind {
            0 => packed.packed_load(thread_x(), AccessWidth::W1),
            1 => packed.packed_load(thread_x(), AccessWidth::W2),
            2 => packed.packed_load(thread_x(), AccessWidth::W4),
            3 => float_to_bits(floats.load(thread_x()), FloatBits::Half),
            _ => float_to_bits(floats.load(thread_x()), FloatBits::Brain),
        };
        let bits = k.bind(Expr::arith(
            ArithOp::BitXor,
            convert(leaf, ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        ));
        let shifted = k.bind(shr(bits.clone(), lit_int(ScalarType::I64, 24)));
        let left = Expr::arith(ArithOp::WrapShl, bits, lit_int(ScalarType::I64, 20));
        k.store(out.at(thread_x()), convert(left, ScalarType::U32));
        k.store(out.at(thread_x()), convert(shifted, ScalarType::U32));
        let mut p = ProgramBuilder::new("word_shift", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
        let program = p.build();
        validate(&program, &target).expect("validates");
        let printed = PtxPrinter::nvptx()
            .print(&program, &target)
            .expect("prints");
        let text = printed.artifact.text().expect("text");
        lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert!(
            text.contains("xor.b32")
                && text.contains("shr.u32")
                && text.contains("shl.b32")
                && !text.contains("cvt.u64.u32"),
            "{text}"
        );
    }
}

#[test]
fn half_bits_roundtrip_stays_in_half_register() {
    let target = nvptx();
    let mut k = KernelBuilder::new("half_roundtrip");
    let input = k.buffer("input", ScalarType::F32, Access::Read);
    let output = k.buffer("output", ScalarType::F32, Access::Write);
    let bits_out = k.buffer("bits", ScalarType::U32, Access::Write);
    let bits = k.bind(float_to_bits(input.load(thread_x()), FloatBits::Half));
    let bits = k.bind(bits);
    k.store(
        output.at(thread_x()),
        float_from_bits(bits.clone(), FloatBits::Half),
    );
    k.store(bits_out.at(thread_x()), bits);
    let mut program = ProgramBuilder::new("half_roundtrip", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().expect("text");
    lint(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert_eq!(text.matches("cvt.rn.f16.f32").count(), 1, "{text}");
    assert_eq!(text.matches("cvt.f32.f16").count(), 1, "{text}");
    assert_eq!(text.matches("cvt.u32.u16").count(), 1, "{text}");
    assert!(!text.contains("cvt.u16.u32"), "{text}");
}
