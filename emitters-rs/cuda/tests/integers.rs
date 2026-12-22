//! Integers are exact in the ether: `i64` values, and operands of different
//! integer types meeting at the type that holds both.

use crate::common::lint::lint;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{add, convert, div, ge, lit_int, lt, rem, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::printer::{PrintError, Printer};
use radix_kir::{Access, FAULT_FATAL_BOUNDS, KernelTier, Launch, ScalarType, Size, Target};

fn print(kernel: KernelBuilder) -> Result<String, PrintError> {
    let target = Target::nvptx_sm80();
    let mut program = ProgramBuilder::new("ints", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&program.build(), &target)?;
    Ok(printed.artifact.text().unwrap().to_owned())
}

/// The lane lowering's bounds check: a `u64` lane index compared with `i64`
/// bounds, a fault for an index outside them, and an `i64` store index.
#[test]
fn a_u64_index_checked_against_i64_bounds_prints_exactly() {
    let mut kernel = KernelBuilder::new("checked");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    let index = convert(convert(thread_x(), ScalarType::I64), ScalarType::U64);
    for bound in [
        lt(index.clone(), lit_int(ScalarType::I64, 0)),
        ge(index.clone(), lit_int(ScalarType::I64, 48)),
    ] {
        kernel.if_then(bound, |then| {
            then.fault(FAULT_FATAL_BOUNDS, Some(index.clone()));
        });
    }
    kernel.store(y.at(convert(index, ScalarType::I64)), thread_x());
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    // The lane id widens without a sign, the bounds are `i64`, and a
    // negative bound decides the comparison before the unsigned compare. The
    // index is nevertheless proven in `u32` range, so its address narrows.
    for needle in [
        "cvt.s64.u32",
        "mov.s64",
        "setp.lt.s64",
        "setp.lt.u64",
        "setp.ge.u64",
        "cvt.u32.u64",
        "mad.wide.u32",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

/// Mixed `u32` and `i32` arithmetic meets at `i64`.
#[test]
fn mixed_32_bit_integers_meet_at_i64() {
    let mut kernel = KernelBuilder::new("mixed");
    let y = kernel.buffer("y", ScalarType::U32, Access::Write);
    let sum = add(thread_x(), lit_int(ScalarType::I32, -1));
    kernel.if_then(ge(sum, lit_int(ScalarType::I32, 0)), |then| {
        then.store(y.at(thread_x()), thread_x());
    });
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(
        text.contains("cvt.s64.u32") && text.contains("cvt.s64.s32"),
        "{text}"
    );
    assert!(
        text.contains("add.s64") && text.contains("setp.ge.s64"),
        "{text}"
    );
}

/// A `u64` does not fit the `i64` arithmetic widens to: refused by name.
#[test]
fn u64_arithmetic_with_a_signed_operand_is_refused_by_name() {
    let mut kernel = KernelBuilder::new("wide");
    let y = kernel.buffer("y", ScalarType::U64, Access::Write);
    let index = convert(thread_x(), ScalarType::U64);
    kernel.store(y.at(thread_x()), add(index, lit_int(ScalarType::I64, -1)));
    let Err(PrintError::NotImplemented { feature, .. }) = print(kernel) else {
        panic!("expected a refusal");
    };
    assert!(feature.contains("does not fit the i64"), "{feature}");
}

/// Integer division and remainder print for every width and signedness. A
/// signed one is floor division (the divisor's sign); a divisor not proven
/// nonzero prints too, because the lane lowering writes the fault ahead of it.
#[test]
fn integer_division_and_remainder_print_for_each_type() {
    let mut kernel = KernelBuilder::new("divide");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    let n = kernel.extent("y", 0);
    let signed_64 = convert(n.clone(), ScalarType::I64);
    let signed_32 = convert(n.clone(), ScalarType::I32);
    let unsigned_64 = convert(n.clone(), ScalarType::U64);
    for (slot, value) in [
        (
            0,
            convert(
                div(lit_int(ScalarType::I64, -7), signed_64.clone()),
                ScalarType::I64,
            ),
        ),
        (1, rem(lit_int(ScalarType::I64, -7), signed_64)),
        (
            2,
            convert(
                div(lit_int(ScalarType::I32, -7), signed_32.clone()),
                ScalarType::I64,
            ),
        ),
        (
            3,
            convert(
                rem(lit_int(ScalarType::I32, -7), signed_32),
                ScalarType::I64,
            ),
        ),
        (
            4,
            convert(div(lit_int(ScalarType::U32, 7), n.clone()), ScalarType::I64),
        ),
        (
            5,
            convert(
                rem(lit_int(ScalarType::U64, 7), unsigned_64),
                ScalarType::I64,
            ),
        ),
    ] {
        kernel.store(y.at(lit_int(ScalarType::U32, slot)), value);
    }
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for needle in [
        "div.s64",
        "rem.s64",
        "mul.lo.s64",
        "rem.s32",
        "div.s32",
        "mul.lo.s32",
        "neg.s64",
        "div.u32",
        "rem.u64",
        "selp.s64",
        "setp.le.u64",
        "setp.le.u32",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
    // Each signed quotient and remainder uses exactly one operation at its width.
    assert_eq!(text.matches("div.s64 ").count(), 1, "{text}");
    assert_eq!(text.matches("rem.s64 ").count(), 1, "{text}");
    assert_eq!(text.matches("rem.s32 ").count(), 1, "{text}");
    assert_eq!(text.matches("div.s32 ").count(), 1, "{text}");
}

/// A ring add, subtract and multiply run on the 64-bit word (a narrower
/// operand widens first), and a wrapping conversion between integers keeps
/// the value modulo the narrower width.
#[test]
fn ring_arithmetic_and_wrapping_integer_conversions_print() {
    use radix_kir::build::expr::convert_with;
    use radix_kir::ir::{ArithOp, Expr, Rounding, StorePolicy};
    let mut kernel = KernelBuilder::new("ring");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    let z = convert(thread_x(), ScalarType::I64);
    for (slot, op) in [
        (0, ArithOp::WrapAdd),
        (1, ArithOp::WrapSub),
        (2, ArithOp::WrapMul),
    ] {
        kernel.store(
            y.at(lit_int(ScalarType::U32, slot)),
            Expr::arith(op, z.clone(), lit_int(ScalarType::I64, 3)),
        );
    }
    kernel.store(
        y.at(lit_int(ScalarType::U32, 3)),
        Expr::arith(ArithOp::WrapMul, thread_x(), thread_x()),
    );
    kernel.store(
        y.at(lit_int(ScalarType::U32, 4)),
        convert_with(
            convert_with(
                z,
                ScalarType::U32,
                StorePolicy::Wrapping,
                Rounding::NearestEven,
            ),
            ScalarType::I64,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
    );
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for needle in [
        "add.s64",
        "sub.s64",
        "mul.lo.s64",
        "cvt.s64.u32",
        "cvt.u32.s64",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

/// A wrapping conversion of a float to an integer stays refused by name.
#[test]
fn a_wrapping_float_to_integer_conversion_is_refused_by_name() {
    use radix_kir::build::expr::{convert_with, lit_f32};
    use radix_kir::ir::{Rounding, StorePolicy};
    let mut kernel = KernelBuilder::new("wrap");
    let y = kernel.buffer("y", ScalarType::I32, Access::Write);
    kernel.store(
        y.at(thread_x()),
        convert_with(
            lit_f32(1.0),
            ScalarType::I32,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
    );
    let Err(PrintError::NotImplemented { feature, .. }) = print(kernel) else {
        panic!("expected a refusal");
    };
    assert!(feature.contains("wrapping policy"), "{feature}");
}

/// A shift keeps its left operand's type whatever the count's type is.
#[test]
fn a_shift_does_not_unify_its_operand_with_its_count() {
    use radix_kir::build::expr::{lit_u64, shr};
    use radix_kir::ir::{ArithOp, Expr};
    let word = convert(thread_x(), ScalarType::U64);
    let count = lit_int(ScalarType::I32, 3);
    let wide_count = convert(thread_x(), ScalarType::I64);
    for (value, op, needle) in [
        // A u64 shifted by an i32 or an i64 count.
        (shr(word.clone(), count.clone()), "shr", "shr.u32"),
        (shr(word, wide_count.clone()), "shr", "shr.u64"),
        // An i64 shifted by a u64 count.
        (shr(wide_count.clone(), lit_u64(1 << 63)), "shr", "shr.s64"),
        // A 32-bit word stays 32 bits.
        (shr(thread_x(), count.clone()), "shr", "shr.u32"),
        // A wrapping left shift is the 64-bit ring, a 32-bit word widens first.
        (
            Expr::arith(ArithOp::WrapShl, thread_x(), count),
            "wrap_shl",
            "shl.b64",
        ),
    ] {
        let mut kernel = KernelBuilder::new("shifts");
        let y = kernel.buffer("y", ScalarType::I64, Access::Write);
        kernel.store(y.at(thread_x()), convert(value, ScalarType::I64));
        let text = print(kernel).unwrap_or_else(|error| panic!("{op}: {error}"));
        lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
        assert!(text.contains(needle), "{op} {needle}\n{text}");
    }
}

/// A zero divisor and `MIN / -1` are faults the lane lowering writes ahead of
/// the division; the printed quotient is `0` for both, as on Metal and LLVM.
#[test]
fn a_signed_quotient_with_no_i64_result_is_zero() {
    let mut kernel = KernelBuilder::new("divide");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    let n = convert(kernel.extent("y", 0), ScalarType::I64);
    kernel.store(
        y.at(lit_int(ScalarType::U32, 0)),
        div(lit_int(ScalarType::I64, i64::MIN.into()), n),
    );
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    let zero_selects = text
        .lines()
        .filter(|line| line.trim().starts_with("selp.s64 ") && line.contains(", 0, "))
        .count();
    // One for `-x` leaving 64 bits, one for the zero divisor.
    assert_eq!(zero_selects, 2, "{text}");
}

/// `div_ceil(a, b)` is `a / b` and one for a remainder: `a + b - 1` would wrap
/// for an extent within `b` of 2^32.
#[test]
fn a_ceiling_division_of_sizes_does_not_add_its_operands() {
    for (divisor, shift, mask) in [
        (Size::lit(4), Some(2), Some(3)),
        (Size::lit(1), Some(0), Some(0)),
        (Size::lit(3), None, None),
        (Size::extent("y", 0), None, None),
    ] {
        let mut kernel = KernelBuilder::new("ceil");
        let y = kernel.buffer("y", ScalarType::U32, Access::Write);
        kernel.extent("y", 0);
        let steps = Size::extent("y", 0).div_ceil(divisor);
        kernel.for_range(
            lit_int(ScalarType::U32, 0),
            lit_int(ScalarType::U32, 100),
            steps,
            |k, i| {
                k.store(y.at(i.clone()), i);
            },
        );
        let text = print(kernel).expect("prints");
        lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
        assert!(!text.contains("rem.u32"), "{text}");
        assert!(text.contains("setp.ne.u32"), "{text}");
        if let (Some(shift), Some(mask)) = (shift, mask) {
            assert!(
                text.lines()
                    .any(|l| l.contains("shr.u32") && l.ends_with(&format!(", {shift};"))),
                "{text}"
            );
            assert!(
                text.lines()
                    .any(|l| l.contains("and.b32") && l.ends_with(&format!(", {mask};"))),
                "{text}"
            );
            assert_eq!(text.matches("div.u32 ").count(), 0, "{text}");
        } else {
            assert_eq!(text.matches("div.u32 ").count(), 1, "{text}");
            assert!(text.contains("mul.lo.u32"), "{text}");
            assert!(text.contains("sub.u32"), "{text}");
        }
    }
}

/// A signed 64-bit `+`, `-` or `*` checks the signed word and takes the fatal
/// arithmetic fault instead of wrapping.
#[test]
fn signed_64_arithmetic_takes_the_fatal_arithmetic_fault_on_overflow() {
    use radix_kir::ir::{ArithOp, Expr, StorePolicy};
    let mut kernel = KernelBuilder::new("checked");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    // An unconstrained word can actually overflow; a widened thread id
    // multiplied by one is range-proven safe and needs no fault check.
    let x = kernel.scalar("x", ScalarType::I64);
    for (slot, op) in [(0, ArithOp::Add), (1, ArithOp::Sub), (2, ArithOp::Mul)] {
        kernel.store_with(
            y.at(lit_int(ScalarType::U32, slot)),
            Expr::arith(op, x.clone(), lit_int(ScalarType::I64, 2)),
            radix_kir::types::AccessWidth::W1,
            StorePolicy::Trapping,
        );
    }
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for needle in [
        "xor.pred",
        "not.pred",
        "mul.hi.s64",
        "setp.ne.s64",
        "2147483650",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

#[test]
fn signed_i32_floor_paths_simulate_edge_cases() {
    use crate::common::ptx_sim::Module;
    let mut kernel = KernelBuilder::new("floor_sim");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    let b = convert(kernel.extent("y", 0), ScalarType::I32);
    for (slot, value) in [
        div(lit_int(ScalarType::I32, -7), b.clone()),
        rem(lit_int(ScalarType::I32, -7), b),
    ]
    .into_iter()
    .enumerate()
    {
        kernel.store(
            y.at(lit_int(ScalarType::U32, slot as i128)),
            convert(value, ScalarType::I64),
        );
    }
    let text = print(kernel).unwrap();
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    for (quotient, instruction) in [(true, "div.s32 "), (false, "rem.s32 ")] {
        let at = lines
            .iter()
            .position(|l| l.starts_with(instruction))
            .unwrap();
        let start = at - 4;
        fn operands(line: &str) -> Vec<&str> {
            line.split_once(' ')
                .unwrap()
                .1
                .trim_end_matches(';')
                .split(", ")
                .collect()
        }
        let a = operands(lines[at])[1];
        let b = operands(lines[start + 1])[1];
        let end = if quotient {
            let zero = (at..lines.len())
                .find(|&i| lines[i].starts_with("setp.eq.s32 ") && lines[i].ends_with(", 0;"))
                .unwrap();
            zero + 1
        } else {
            (at..lines.len())
                .find(|&i| lines[i].starts_with("selp.s32 "))
                .unwrap()
        };
        let result = operands(lines[end])[0];
        let width = if quotient { "64" } else { "32" };
        let function = format!(
            ".func (\n) floor(\n)\n{{\nld.param.b32 {a}, [a];\nld.param.b32 {b}, [b];\n{}\nst.param.b{width} [ret], {result};\nret;\n}}\n",
            lines[start..=end].join("\n")
        );
        let module = Module::parse(&function);
        let values = [i32::MIN, i32::MIN + 1, -7, -1, 0, 1, 2, 7, i32::MAX];
        for a in values {
            for b in values {
                let out = module.call(
                    "floor",
                    &[
                        ("a", a.to_le_bytes().to_vec()),
                        ("b", b.to_le_bytes().to_vec()),
                    ],
                );
                let actual = if quotient {
                    i64::from_le_bytes(out[..8].try_into().unwrap())
                } else {
                    i64::from(i32::from_le_bytes(out[..4].try_into().unwrap()))
                };
                let (mut q, mut r) = if b == 0 {
                    (0, 0)
                } else {
                    (i64::from(a) / i64::from(b), i64::from(a) % i64::from(b))
                };
                if r != 0 && (r < 0) != (b < 0) {
                    q -= 1;
                    r += i64::from(b);
                }
                assert_eq!(
                    actual,
                    if quotient { q } else { r },
                    "{a} / {b}\n{function}"
                );
            }
        }
    }
}

#[test]
fn literal_safe_signed_product_needs_no_fault_record_but_neighbor_does() {
    use radix_kir::build::expr::mul;
    for (factor, checked) in [(1, false), (2, true)] {
        let mut kernel = KernelBuilder::new("literal_product");
        let x = kernel.buffer("x", ScalarType::I64, Access::Read);
        let y = kernel.buffer("y", ScalarType::I64, Access::Write);
        kernel.store(
            y.at(thread_x()),
            mul(x.load(thread_x()), lit_int(ScalarType::I64, factor)),
        );
        let text = print(kernel).expect("prints");
        lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
        assert_eq!(text.contains("mul.hi.s64"), checked, "{text}");
    }
}

/// An unsigned division or remainder by a compile-time power of two is a
/// shift right or a mask, by an immediate: the divisor is never moved into a
/// register, and no `div`/`rem` prints. A divisor that is not a power of two,
/// keep the division the target provides; a proven nonnegative signed value
/// also uses the range-based optimization.
#[test]
fn unsigned_power_of_two_division_strength_reduces() {
    use radix_kir::build::expr::{lit_i32, lit_u32, lit_u64};
    let mut kernel = KernelBuilder::new("power_divide");
    let y = kernel.buffer("y", ScalarType::U64, Access::Write);
    let wide = convert(thread_x(), ScalarType::U64);
    for (slot, value) in [
        (0, convert(div(thread_x(), lit_u32(256)), ScalarType::U64)),
        (1, convert(rem(thread_x(), lit_u32(32)), ScalarType::U64)),
        (2, div(wide.clone(), lit_u64(1 << 40))),
        (3, rem(wide, lit_u64(4))),
        // The divisor of a `u32` division is often a widened literal.
        (
            4,
            convert(
                div(
                    thread_x(),
                    convert(lit_int(ScalarType::I64, 16), ScalarType::U32),
                ),
                ScalarType::U64,
            ),
        ),
        // Neither of these is strength-reduced.
        (5, convert(div(thread_x(), lit_u32(3)), ScalarType::U64)),
        (6, convert(rem(thread_x(), lit_u32(10)), ScalarType::U64)),
        (
            7,
            convert(
                div(convert(thread_x(), ScalarType::I32), lit_i32(4)),
                ScalarType::U64,
            ),
        ),
    ] {
        kernel.store(y.at(lit_u32(slot)), value);
    }
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    // In the order the slots are computed: `j / 256`, `j % 32`, `k / 2^40`,
    // `k % 4`, `j / 16` through a conversion, and nonnegative signed `j / 4`.
    let reduced: Vec<(String, String)> = text
        .lines()
        .map(str::trim)
        .filter(|line| {
            ["shr.u32 ", "shr.u64 ", "and.b32 ", "and.b64 "]
                .iter()
                .any(|opcode| line.starts_with(opcode))
        })
        .map(|line| {
            let (opcode, operands) = line.split_once(' ').unwrap();
            let immediate = operands.trim_end_matches(';').rsplit(", ").next().unwrap();
            (opcode.to_owned(), immediate.to_owned())
        })
        .collect();
    assert_eq!(
        reduced,
        [
            ("shr.u32", "8"),
            ("and.b32", "31"),
            ("shr.u64", "40"),
            ("and.b64", "3"),
            ("shr.u32", "4"),
            ("shr.u32", "2"),
        ]
        .map(|(opcode, immediate)| (opcode.to_owned(), immediate.to_owned()))
        .to_vec(),
        "{text}"
    );
    // A `256` divisor would print as `mov.u32 ..., 256` if it were moved in.
    assert!(!text.contains("256"), "{text}");
    // The divisors that are not powers of two still divide.
    assert_eq!(text.matches("div.u32 ").count(), 1, "{text}");
    assert_eq!(text.matches("rem.u32 ").count(), 1, "{text}");
    assert_eq!(text.matches("div.s32 ").count(), 0, "{text}");
    assert_eq!(text.matches("rem.u64 ").count(), 0, "{text}");
    assert_eq!(text.matches("div.u64 ").count(), 0, "{text}");
}

#[test]
fn negative_wrapping_divisors_use_unsigned_residues() {
    use radix_kir::build::expr::{convert_with, lit_u32};
    use radix_kir::ir::{Rounding, StorePolicy};
    let mut kernel = KernelBuilder::new("negative_divisors");
    let y = kernel.buffer("y", ScalarType::U64, Access::Write);
    let wrap = |value, to| {
        convert_with(
            lit_int(ScalarType::I64, value),
            to,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        )
    };
    let wide = convert(thread_x(), ScalarType::U64);
    for (slot, value) in [
        (
            0,
            div(wide.clone(), wrap(i64::MIN as i128, ScalarType::U64)),
        ),
        (
            1,
            rem(wide.clone(), wrap(i64::MIN as i128, ScalarType::U64)),
        ),
        (
            2,
            convert(
                div(thread_x(), wrap(i32::MIN as i128, ScalarType::U32)),
                ScalarType::U64,
            ),
        ),
        (
            3,
            convert(
                rem(thread_x(), wrap(i32::MIN as i128, ScalarType::U32)),
                ScalarType::U64,
            ),
        ),
        (4, div(wide, wrap(-3, ScalarType::U64))),
    ] {
        kernel.store(y.at(lit_u32(slot)), value);
    }
    let text = print(kernel).expect("prints");
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for (opcode, immediate) in [
        ("shr.u64", "63"),
        ("and.b64", "9223372036854775807"),
        ("shr.u32", "31"),
        ("and.b32", "2147483647"),
    ] {
        assert!(
            text.lines().any(|line| line.trim().starts_with(opcode)
                && line.ends_with(&format!(", {immediate};"))),
            "{text}"
        );
    }
    assert_eq!(text.matches("div.u64 ").count(), 1, "{text}");
    assert!(
        !text.contains("rem.u64 ") && !text.contains("div.u32 ") && !text.contains("rem.u32 "),
        "{text}"
    );
    assert!(
        !text.contains("-9223372036854775808") && !text.contains("-2147483648"),
        "{text}"
    );
}

#[test]
fn positive_signed_division_uses_unsigned_operations() {
    let mut kernel = KernelBuilder::new("positive_division");
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    for (slot, ty) in [(0, ScalarType::I32), (3, ScalarType::I64)] {
        let a = lit_int(ty, 100);
        kernel.store(
            out.at(lit_int(ScalarType::U32, slot)),
            div(a.clone(), lit_int(ty, 4)),
        );
        kernel.store(
            out.at(lit_int(ScalarType::U32, slot + 1)),
            rem(a.clone(), lit_int(ty, 4)),
        );
        kernel.store(
            out.at(lit_int(ScalarType::U32, slot + 2)),
            div(a, lit_int(ty, 3)),
        );
    }
    let n = kernel.extent("out", 0);
    for (slot, ty) in [(6, ScalarType::I32), (8, ScalarType::I64)] {
        let a = convert(thread_x(), ty);
        let b = convert(n.clone(), ty);
        kernel.store(
            out.at(lit_int(ScalarType::U32, slot)),
            div(a.clone(), b.clone()),
        );
        kernel.store(out.at(lit_int(ScalarType::U32, slot + 1)), rem(a, b));
    }
    let text = print(kernel).unwrap();
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    for needle in [
        "shr.u32", "shr.u64", "and.b32", "and.b64", "div.u32", "div.u64", "rem.u32", "rem.u64",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
    assert!(!text.contains("div.s"), "{text}");
}

#[test]
fn immediate_32_bit_shifts() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for count in [0, 8, 16, 20, 23, 24, 31] {
        let mut kernel = KernelBuilder::new("immediate");
        let y = kernel.buffer("y", ScalarType::U32, Access::Write);
        let input = kernel.buffer("input", ScalarType::U32, Access::Read);
        let x = input.load(thread_x());
        let right = shr(x.clone(), lit_int(ScalarType::I64, count));
        let left = Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(
                ArithOp::WrapShl,
                convert(x, ScalarType::U64),
                lit_int(ScalarType::U64, count),
            ),
            lit_int(ScalarType::U64, 0xffff_ffff),
        );
        kernel.store(y.at(thread_x()), right);
        kernel.store(y.at(thread_x()), convert(left, ScalarType::U32));
        let text = print(kernel).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        for op in ["shr.u32", "shl.b32"] {
            assert!(
                text.lines()
                    .any(|l| l.contains(op) && l.ends_with(&format!(", {count};"))),
                "{text}"
            );
        }
        assert!(!text.contains("and.b64"), "{text}");
        assert!(
            !text.contains("cvt.u64.u32") && !text.contains("cvt.u32.u64"),
            "{text}"
        );
    }
}

#[test]
fn immediate_32_bit_shifts_preserve_boundaries() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for count in [32, 63, 64, -1] {
        let mut k = KernelBuilder::new("boundary");
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let x = k.buffer("x", ScalarType::U64, Access::Read);
        let shift = Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(
                ArithOp::WrapShl,
                x.load(thread_x()),
                lit_int(ScalarType::I64, count),
            ),
            lit_int(ScalarType::U64, 0xffff_ffff),
        );
        k.store(y.at(thread_x()), convert(shift, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert!(
            text.contains("shl.b64") && text.contains("and.b64"),
            "{count}\n{text}"
        );
    }
    let mut k = KernelBuilder::new("wide");
    let x = k.buffer("x", ScalarType::U64, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    k.store(
        y.at(thread_x()),
        shr(x.load(thread_x()), lit_int(ScalarType::I64, 8)),
    );
    let text = print(k).expect("prints");
    assert!(text.contains("shr.u64"), "{text}");
    assert!(!text.contains("shr.u32"), "{text}");

    let mut k = KernelBuilder::new("signed");
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let y = k.buffer("y", ScalarType::I32, Access::Write);
    k.store(
        y.at(thread_x()),
        shr(x.load(thread_x()), lit_int(ScalarType::I64, 31)),
    );
    let text = print(k).expect("prints");
    assert!(
        text.lines()
            .any(|l| l.contains("shr.s32") && l.ends_with(", 31;")),
        "{text}"
    );
}

#[test]
fn immediate_32_bit_shifts_of_widened_word() {
    use radix_kir::build::expr::shr;
    let mut k = KernelBuilder::new("wide_word");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let value = k.bind(convert(x.load(thread_x()), ScalarType::U64));
    k.store(y.at(thread_x()), shr(value, lit_int(ScalarType::I64, 8)));
    let text = print(k).expect("prints");
    assert!(
        text.lines()
            .any(|l| l.contains("shr.u32") && l.ends_with(", 8;")),
        "{text}"
    );
}

#[test]
fn immediate_shift_count_conversions_and_dynamic_counts() {
    use radix_kir::build::expr::shr;
    let mut k = KernelBuilder::new("counts");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let counts = k.buffer("counts", ScalarType::U64, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let converted_count = convert(lit_int(ScalarType::I64, 16), ScalarType::U64);
    k.store(y.at(thread_x()), shr(x.load(thread_x()), converted_count));
    k.store(
        y.at(thread_x()),
        shr(x.load(thread_x()), counts.load(thread_x())),
    );
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.lines()
            .any(|l| l.contains("shr.u32") && l.ends_with(", 16;")),
        "{text}"
    );
    assert!(text.contains("min.u64"), "{text}");
}

#[test]
fn immediate_shift_reduced_to_word_avoids_wide_roundtrip() {
    use radix_kir::build::expr::shr;
    for carrier in [ScalarType::I64, ScalarType::U64] {
        let mut k = KernelBuilder::new("reduced");
        let x = k.buffer("x", ScalarType::U32, Access::Read);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let value = shr(
            convert(x.load(thread_x()), carrier),
            lit_int(ScalarType::I64, 16),
        );
        k.store(y.at(thread_x()), convert(value, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert!(
            text.lines()
                .any(|l| l.contains("shr.u32") && l.ends_with(", 16;")),
            "{text}"
        );
        assert!(
            !text.contains("cvt.s64.u32")
                && !text.contains("cvt.u64.u32")
                && !text.contains("cvt.u32.u64"),
            "{text}"
        );
    }
}

#[test]
fn immediate_wide_shifts_keep_the_full_word() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for count in [0, 31, 32, 63] {
        let mut k = KernelBuilder::new("wide_count");
        let x = k.buffer("x", ScalarType::U64, Access::Read);
        let y = k.buffer("y", ScalarType::U64, Access::Write);
        k.store(
            y.at(thread_x()),
            shr(x.load(thread_x()), lit_int(ScalarType::I64, count)),
        );
        k.store(
            y.at(thread_x()),
            Expr::arith(
                ArithOp::WrapShl,
                x.load(thread_x()),
                lit_int(ScalarType::I64, count),
            ),
        );
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        for op in ["shr.u64", "shl.b64"] {
            assert!(
                text.lines()
                    .any(|l| l.contains(op) && l.ends_with(&format!(", {count};"))),
                "{text}"
            );
        }
        assert!(!text.contains("min.u64"), "{text}");
    }
}

#[test]
fn masked_immediate_shift_keeps_mixed_carrier_refusal() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("mixed_shift");
    let x = k.buffer("x", ScalarType::I64, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let shift = Expr::arith(
        ArithOp::WrapShl,
        x.load(thread_x()),
        lit_int(ScalarType::I64, 8),
    );
    k.store(
        y.at(thread_x()),
        Expr::arith(
            ArithOp::BitAnd,
            shift,
            lit_int(ScalarType::U64, 0xffff_ffff),
        ),
    );
    let Err(PrintError::NotImplemented { feature, .. }) = print(k) else {
        panic!("expected refusal");
    };
    assert!(
        feature.contains("bitand between a u64 and i64"),
        "{feature}"
    );
}

#[path = "division_flow.rs"]
mod division_flow;
#[test]
fn immediate_shift_reduced_to_word_without_mask() {
    use radix_kir::ir::{ArithOp, Expr};
    for count in [0, 24, 31, 32] {
        let mut k = KernelBuilder::new("reduced_left");
        let x = k.buffer("x", ScalarType::U32, Access::Read);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let shift = Expr::arith(
            ArithOp::WrapShl,
            convert(x.load(thread_x()), ScalarType::U64),
            lit_int(ScalarType::I64, count),
        );
        k.store(y.at(thread_x()), convert(shift, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if count < 32 {
            assert!(
                text.lines()
                    .any(|l| l.contains("shl.b32") && l.ends_with(&format!(", {count};"))),
                "{text}"
            );
            assert!(
                !text.contains("cvt.u64.u32") && !text.contains("cvt.u32.u64"),
                "{text}"
            );
        } else {
            assert!(text.contains("shl.b64"), "{text}");
        }
    }
}

#[test]
fn immediate_shifts_keep_bound_widened_word_in_32_bit_registers() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("bound_word");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let word = k.bind(convert(x.load(thread_x()), ScalarType::U64));
    let right = convert(
        shr(word.clone(), lit_int(ScalarType::I64, 8)),
        ScalarType::U32,
    );
    let left = convert(
        Expr::arith(
            ArithOp::BitAnd,
            Expr::arith(ArithOp::WrapShl, word, lit_int(ScalarType::I64, 24)),
            lit_int(ScalarType::U64, 0xffff_ffff),
        ),
        ScalarType::U32,
    );
    k.store(y.at(thread_x()), right);
    k.store(y.at(thread_x()), left);
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("shr.u32") && text.contains("shl.b32"),
        "{text}"
    );
    assert!(
        !text.contains("cvt.u64.u32") && !text.contains("cvt.u32.u64"),
        "{text}"
    );
}

#[test]
fn bound_widened_word_is_materialized_for_wide_use() {
    let mut k = KernelBuilder::new("wide_use");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let word = k.bind(convert(x.load(thread_x()), ScalarType::U64));
    k.store(y.at(thread_x()), word);
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(text.contains("cvt.u64.u32"), "{text}");
    assert!(text.contains("st.global.u64"), "{text}");
}

#[test]
fn immediate_shift_of_unproven_bitcast_word() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::Expr;
    for carrier in [ScalarType::U64, ScalarType::I64] {
        let mut k = KernelBuilder::new("bitcast_word");
        let x = k.buffer("x", ScalarType::F32, Access::Read);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let bits = Expr::Bitcast {
            value: Box::new(x.load(thread_x())),
            to: ScalarType::U32,
        };
        let shifted = shr(convert(bits, carrier), lit_int(ScalarType::I64, 8));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert!(
            text.contains("shr.u32") && !text.contains("shr.u64") && !text.contains("shr.s64"),
            "{text}"
        );
        assert!(
            !text.contains("cvt.u64.u32") && !text.contains("cvt.s64.u32"),
            "{text}"
        );
    }
}

#[test]
fn reduced_signed_widened_shift_keeps_sign() {
    use radix_kir::build::expr::shr;
    let mut k = KernelBuilder::new("signed_word");
    let x = k.buffer("x", ScalarType::I32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let shifted = shr(
        convert(x.load(thread_x()), ScalarType::I64),
        lit_int(ScalarType::I64, 8),
    );
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("shr.s64") && !text.contains("shr.u32"),
        "{text}"
    );
}

#[test]
fn bound_masked_shift_feeds_immediate_shift_without_widening() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("bound_shift");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let left = Expr::arith(
        ArithOp::BitAnd,
        Expr::arith(
            ArithOp::WrapShl,
            convert(x.load(thread_x()), ScalarType::U64),
            lit_int(ScalarType::I64, 24),
        ),
        lit_int(ScalarType::U64, 0xffff_ffff),
    );
    let word = k.bind(left);
    let byte = k.bind(shr(word, lit_int(ScalarType::I64, 8)));
    k.store(y.at(thread_x()), convert(byte, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("shl.b32") && text.contains("shr.u32"),
        "{text}"
    );
    assert!(
        !text.contains("cvt.u64.u32") && !text.contains("cvt.u32.u64") && !text.contains("and.b64"),
        "{text}"
    );
}

#[test]
fn bound_widened_mutable_word_is_a_snapshot() {
    let mut k = KernelBuilder::new("snapshot");
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let mutable = k.var(ScalarType::U32, lit_int(ScalarType::U32, 7));
    let word = k.bind(convert(mutable.get(), ScalarType::U64));
    k.assign(mutable, lit_int(ScalarType::U32, 9));
    k.store(y.at(thread_x()), word);
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("mov.u32") && text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn bound_word_bitwise_chain_feeds_immediate_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("bitwise_word");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let word = k.bind(convert(x.load(thread_x()), ScalarType::U64));
    let bits = k.bind(Expr::arith(
        ArithOp::BitXor,
        Expr::arith(ArithOp::BitOr, word, lit_int(ScalarType::U64, 0x80000000)),
        lit_int(ScalarType::U64, 0xffffffff),
    ));
    let byte = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
    k.store(y.at(thread_x()), convert(byte, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("or.b32") && text.contains("xor.b32") && text.contains("shr.u32"),
        "{text}"
    );
    assert!(
        !text.contains("or.b64")
            && !text.contains("xor.b64")
            && !text.contains("cvt.u64.u32")
            && !text.contains("cvt.u32.u64"),
        "{text}"
    );
}

#[test]
fn bound_word_bitwise_keeps_wide_constants_and_counts() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("wide_bitwise");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let word = k.bind(convert(x.load(thread_x()), ScalarType::U64));
    let wide = k.bind(Expr::arith(
        ArithOp::BitOr,
        word.clone(),
        lit_int(ScalarType::U64, 0x1_0000_0000),
    ));
    k.store(y.at(thread_x()), wide);
    k.store(y.at(thread_x()), shr(word, lit_int(ScalarType::I64, 32)));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("or.b64") && text.contains("shr.u64"),
        "{text}"
    );
}

#[test]
fn unbound_bitcast_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("bitcast_bits");
    let x = k.buffer("x", ScalarType::F32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = Expr::Bitcast {
        value: Box::new(x.load(thread_x())),
        to: ScalarType::U32,
    };
    let bits = k.bind(Expr::arith(
        ArithOp::BitXor,
        convert(bits, ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    ));
    let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn unbound_loaded_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("load_bits");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = k.bind(Expr::arith(
        ArithOp::BitXor,
        convert(x.load(thread_x()), ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    ));
    let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn scalar_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for kind in 0..4 {
        let ty = if kind == 1 {
            ScalarType::U64
        } else {
            ScalarType::U32
        };
        let mut k = KernelBuilder::new("scalar_bits");
        let x = match kind {
            2 => thread_x(),
            3 => k.bind(thread_x()),
            _ => k.scalar("x", ty),
        };
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let bits = k.bind(Expr::arith(
            ArithOp::BitXor,
            convert(x, ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        ));
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if ty == ScalarType::U32 {
            assert!(
                text.contains("xor.b32")
                    && text.contains("shr.u32")
                    && !text.contains("cvt.u64.u32"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("xor.b64") && text.contains("shr.u64"),
                "{text}"
            );
        }
    }
}

#[test]
fn unbound_scalar_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for ty in [ScalarType::U32, ScalarType::U64] {
        let mut k = KernelBuilder::new("scalar_bits");
        let x = k.scalar("x", ty);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let bits = Expr::arith(
            ArithOp::BitXor,
            convert(x, ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        );
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if ty == ScalarType::U32 {
            assert!(
                text.contains("xor.b32")
                    && text.contains("shr.u32")
                    && !text.contains("cvt.u64.u32"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("xor.b64") && text.contains("shr.u64"),
                "{text}"
            );
        }
    }
}

#[test]
fn scalar_bitwise_left_shift_reduced_to_word() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("left_bits");
    let x = k.scalar("x", ScalarType::U32);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = Expr::arith(
        ArithOp::BitXor,
        convert(x, ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    );
    let shifted = Expr::arith(ArithOp::WrapShl, bits, lit_int(ScalarType::I64, 24));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32")
            && text.contains("shl.b32")
            && !text.contains("cvt.u64.u32")
            && !text.contains("and.b64"),
        "{text}"
    );
}

#[test]
fn scalar_bitwise_right_shift_reduced_to_word() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("right_bits");
    let x = k.scalar("x", ScalarType::U32);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = Expr::arith(
        ArithOp::BitXor,
        convert(x, ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    );
    k.store(
        y.at(thread_x()),
        convert(shr(bits, lit_int(ScalarType::I64, 24)), ScalarType::U32),
    );
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn nested_word_shifts_stay_narrow() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for count in [31, 32] {
        let mut k = KernelBuilder::new("nested_bits");
        let x = k.scalar("x", ScalarType::U32);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let first = shr(convert(x, ScalarType::U64), lit_int(ScalarType::I64, count));
        let bits = Expr::arith(ArithOp::BitXor, first, lit_int(ScalarType::U64, 0xffffffff));
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 16)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if count == 31 {
            assert_eq!(text.matches("shr.u32").count(), 2, "{text}");
            assert!(
                text.contains("xor.b32") && !text.contains("cvt.u64.u32"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("shr.u64") && text.contains("xor.b64"),
                "{text}"
            );
        }
    }
}

#[test]
fn selected_word_bitwise_shift() {
    use radix_kir::build::expr::{eq, select, shr};
    use radix_kir::ir::{ArithOp, Expr};
    for ty in [ScalarType::U32, ScalarType::U64] {
        let mut k = KernelBuilder::new("selected_bits");
        let x = k.scalar("x", ty);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let selected = select(
            eq(thread_x(), lit_int(ScalarType::U32, 0)),
            x,
            lit_int(ty, 1),
        );
        let bits = Expr::arith(
            ArithOp::BitXor,
            convert(selected, ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        );
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if ty == ScalarType::U32 {
            assert!(
                text.contains("xor.b32")
                    && text.contains("shr.u32")
                    && !text.contains("cvt.u64.u32"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("xor.b64") && text.contains("shr.u64"),
                "{text}"
            );
        }
    }
}

#[test]
fn unbound_native_bitwise_word_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("native_bits");
    let x = k.scalar("x", ScalarType::U32);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let native = Expr::arith(ArithOp::BitXor, x, lit_int(ScalarType::U32, 255));
    let wide = Expr::arith(
        ArithOp::BitOr,
        convert(native, ScalarType::U64),
        lit_int(ScalarType::U64, 256),
    );
    let shifted = k.bind(shr(wide, lit_int(ScalarType::I64, 8)));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32")
            && text.contains("or.b32")
            && text.contains("shr.u32")
            && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn unsigned_division_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::{ArithOp, Expr};
    for op in [ArithOp::Div, ArithOp::Rem] {
        let mut k = KernelBuilder::new("div_bits");
        let x = k.scalar("x", ScalarType::U32);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let div = Expr::arith(op, x, lit_int(ScalarType::U32, 2));
        let bits = Expr::arith(
            ArithOp::BitXor,
            convert(div, ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        );
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        assert!(
            text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
            "{text}"
        );
    }
}

#[test]
fn record_field_word_bitwise_shift() {
    use radix_kir::build::expr::{field_of, shr};
    use radix_kir::ir::{ArithOp, Expr};
    use radix_kir::types::{Field, Record, Type};
    for ty in [ScalarType::U32, ScalarType::U64] {
        let mut k = KernelBuilder::new("field_bits");
        let size = ty.size_bytes();
        k.scalar(
            "p",
            Type::Record(Record {
                name: "r".into(),
                size,
                align: size,
                fields: vec![Field {
                    name: "x".into(),
                    offset: 0,
                    ty: Type::Scalar(ty),
                }],
            }),
        );
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let bits = Expr::arith(
            ArithOp::BitXor,
            convert(field_of("p", "x"), ScalarType::U64),
            lit_int(ScalarType::U64, 0xffffffff),
        );
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let text = print(k).expect("prints");
        lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if ty == ScalarType::U32 {
            assert!(
                text.contains("xor.b32")
                    && text.contains("shr.u32")
                    && !text.contains("cvt.u64.u32"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("xor.b64") && text.contains("shr.u64"),
                "{text}"
            );
        }
    }
}

#[test]
fn range_word_bitwise_shift() {
    use radix_kir::build::expr::{extract, shr};
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("range_bits");
    let range = k.range("bounds");
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = Expr::arith(
        ArithOp::BitXor,
        convert(extract(range, 0), ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    );
    let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[test]
fn vector_field_word_bitwise_shift() {
    use radix_kir::build::expr::{extract, field_of, shr};
    use radix_kir::ir::{ArithOp, Expr};
    use radix_kir::types::{Field, Record, Type, VectorWidth};
    let mut k = KernelBuilder::new("vector_bits");
    k.scalar(
        "p",
        Type::Record(Record {
            name: "r".into(),
            size: 8,
            align: 8,
            fields: vec![Field {
                name: "x".into(),
                offset: 0,
                ty: Type::Vector {
                    elem: ScalarType::U32,
                    width: VectorWidth::W2,
                },
            }],
        }),
    );
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let bits = Expr::arith(
        ArithOp::BitXor,
        convert(extract(field_of("p", "x"), 1), ScalarType::U64),
        lit_int(ScalarType::U64, 0xffffffff),
    );
    let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 24)));
    k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
    let text = print(k).expect("prints");
    lint(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(
        text.contains("xor.b32") && text.contains("shr.u32") && !text.contains("cvt.u64.u32"),
        "{text}"
    );
}

#[path = "word_widen_test.rs"]
mod word_widen_test;

#[test]
fn shifted_u64_product_simulates_wrapping_boundaries() {
    use crate::common::ptx_sim::Module;
    use radix_kir::ir::{ArithOp, Expr};
    let mut kernel = KernelBuilder::new("unsigned_shift_product");
    let x = kernel.scalar("x", ScalarType::U64);
    let out = kernel.buffer("out", ScalarType::U64, Access::Write);
    kernel.store(
        out.at(lit_int(ScalarType::U32, 0)),
        Expr::arith(ArithOp::Mul, x, lit_int(ScalarType::U64, 256)),
    );
    let text = print(kernel).unwrap();
    let shift = text
        .lines()
        .map(str::trim)
        .find(|l| l.starts_with("shl.b64 "))
        .unwrap();
    let args: Vec<_> = shift
        .split_once(' ')
        .unwrap()
        .1
        .trim_end_matches(';')
        .split(", ")
        .collect();
    let function = format!(
        ".func (\n) product(\n)\n{{\nld.param.b64 {}, [a];\n{shift}\nst.param.b64 [ret], {};\nret;\n}}\n",
        args[1], args[0]
    );
    let module = Module::parse(&function);
    for x in [0_u64, 1, u64::MAX / 256, u64::MAX] {
        let out = module.call("product", &[("a", x.to_le_bytes().to_vec())]);
        assert_eq!(
            u64::from_le_bytes(out[..8].try_into().unwrap()),
            x.wrapping_mul(256)
        );
    }
}

#[test]
fn shifted_i32_product_simulates_signed_boundaries() {
    use crate::common::ptx_sim::Module;
    use radix_kir::ir::{ArithOp, Expr};
    let mut kernel = KernelBuilder::new("shift_product");
    let x = kernel.scalar("x", ScalarType::I32);
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    kernel.store(
        out.at(lit_int(ScalarType::U32, 0)),
        Expr::arith(ArithOp::Mul, lit_int(ScalarType::I32, 8), x),
    );
    let text = print(kernel).unwrap();
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    let convert = *lines
        .iter()
        .find(|l| l.starts_with("cvt.s64.s32 "))
        .unwrap();
    let shift = *lines.iter().find(|l| l.starts_with("shl.b64 ")).unwrap();
    let args = |line: &str| -> Vec<String> {
        line.split_once(' ')
            .unwrap()
            .1
            .trim_end_matches(';')
            .split(", ")
            .map(str::to_owned)
            .collect()
    };
    let input = args(convert)[1].clone();
    let result = args(shift)[0].clone();
    let function = format!(
        ".func (\n) product(\n)\n{{\nld.param.b32 {input}, [a];\n{convert}\n{shift}\nst.param.b64 [ret], {result};\nret;\n}}\n"
    );
    let module = Module::parse(&function);
    for x in [i32::MIN, -1, 0, 1, i32::MAX] {
        let out = module.call("product", &[("a", x.to_le_bytes().to_vec())]);
        assert_eq!(
            i64::from_le_bytes(out[..8].try_into().unwrap()),
            i64::from(x) * 8
        );
    }
}
