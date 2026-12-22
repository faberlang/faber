//! Reduced wrapping arithmetic in the PTX printer.

use crate::common::lint::lint;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{convert, convert_with, lit_int, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, Expr, Rounding, StorePolicy};
use radix_kir::printer::Printer;
use radix_kir::{Access, KernelTier, Launch, ScalarType, Size, Target};

#[test]
fn reduced_wrapping_arithmetic_prints_word_operations() {
    for policy in [StorePolicy::Plain, StorePolicy::Wrapping] {
        for ty in [ScalarType::U32, ScalarType::I32] {
            let target = Target::nvptx_sm80();
            let mut k = KernelBuilder::new("reduced_ring");
            let y = k.buffer("y", ty, Access::Write);
            for (slot, op) in [ArithOp::WrapAdd, ArithOp::WrapSub, ArithOp::WrapMul]
                .into_iter()
                .enumerate()
            {
                // Both negative and high-bit operands exercise low-word reduction.
                let value = Expr::arith(
                    op,
                    convert(thread_x(), ScalarType::U64),
                    lit_int(ScalarType::I64, -4294967297),
                );
                k.store(
                    y.at(lit_int(ScalarType::U32, slot as i128)),
                    convert_with(value, ty, policy, Rounding::NearestEven),
                );
            }
            let mut program = ProgramBuilder::new("ring", &target, KernelTier::Default);
            program.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
            let printed = PtxPrinter::nvptx()
                .print(&program.build(), &target)
                .expect("prints");
            let text = printed.artifact.text().unwrap();
            lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
            for instruction in ["add.u32 ", "sub.u32 ", "mul.lo.u32 "] {
                assert_eq!(
                    text.matches(instruction).count(),
                    1,
                    "{instruction}\n{text}"
                );
            }
            for instruction in [
                "add.s64 ",
                "sub.s64 ",
                "mul.lo.s64 ",
                "add.u64 ",
                "sub.u64 ",
                "mul.lo.u64 ",
            ] {
                assert!(!text.contains(instruction), "{instruction}\n{text}");
            }
        }
    }
}

#[test]
fn reduced_wrapping_nested_and_wide_uses() {
    let target = Target::nvptx_sm80();
    let mut k = KernelBuilder::new("ring_uses");
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let ring = |op, a, b| Expr::arith(op, a, b);
    let wide = k.bind(ring(
        ArithOp::WrapMul,
        convert(thread_x(), ScalarType::U64),
        lit_int(ScalarType::U64, 0x1_0000_0001),
    ));
    // A binding may also be observed at full width: do not truncate it.
    k.store(y.at(lit_int(ScalarType::U32, 0)), wide.clone());
    k.store(
        y.at(lit_int(ScalarType::U32, 1)),
        convert(wide, ScalarType::U32),
    );
    let nested = ring(
        ArithOp::WrapSub,
        ring(
            ArithOp::WrapMul,
            convert(thread_x(), ScalarType::I64),
            lit_int(ScalarType::I64, -1),
        ),
        ring(
            ArithOp::WrapAdd,
            convert(thread_x(), ScalarType::I64),
            lit_int(ScalarType::I64, 0x1_0000_0000),
        ),
    );
    k.store(
        y.at(lit_int(ScalarType::U32, 3)),
        convert_with(
            nested,
            ScalarType::U32,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
    );
    let mut program = ProgramBuilder::new("ring_uses", &target, KernelTier::Default);
    program.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for instruction in ["mul.lo.u64 ", "mul.lo.u32 ", "add.u32 ", "sub.u32 "] {
        assert_eq!(
            text.matches(instruction).count(),
            1,
            "{instruction}\n{text}"
        );
    }
}
