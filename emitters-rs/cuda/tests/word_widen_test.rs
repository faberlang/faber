use super::*;

#[test]
fn signed_widened_words_stay_narrow_and_materialize_signed() {
    use radix_kir::build::expr::{bit_and, bit_or, bit_xor, shr};
    let mut k = KernelBuilder::new("signed_words");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let wide = k.buffer("wide", ScalarType::I64, Access::Write);
    let value = k.bind(convert(x.load(thread_x()), ScalarType::I64));
    let mask = lit_int(ScalarType::I64, 0x00ff00ff);
    let a = k.bind(bit_and(value.clone(), mask.clone()));
    let b = k.bind(bit_and(
        shr(value.clone(), lit_int(ScalarType::I64, 8)),
        mask,
    ));
    let sum = k.bind(add(a.clone(), b.clone()));
    let or = k.bind(bit_or(a, b));
    let result = k.bind(bit_xor(sum, or));
    k.store(y.at(thread_x()), convert(result.clone(), ScalarType::U32));
    k.store(wide.at(thread_x()), result);
    let text = print(k).expect("prints");
    for op in [
        "and.b32",
        "or.b32",
        "xor.b32",
        "shr.u32",
        "add.u32",
        "cvt.s64.u32",
    ] {
        assert!(text.contains(op), "missing {op}:\n{text}");
    }
    for op in ["and.b64", "or.b64", "xor.b64", "add.u64"] {
        assert!(!text.contains(op), "unexpected {op}:\n{text}");
    }
    assert_eq!(text.matches("cvt.s64.u32").count(), 1, "{text}");
}

#[test]
fn wrapping_word_conversion_follows_single_use_copy_chain() {
    use radix_kir::build::expr::convert_with;
    use radix_kir::ir::{ArithOp, Expr, Rounding, StorePolicy};
    for (op, dest) in [ArithOp::WrapAdd, ArithOp::WrapSub, ArithOp::WrapMul]
        .into_iter()
        .flat_map(|op| [ScalarType::U32, ScalarType::I32].map(|dest| (op, dest)))
    {
        let mut k = KernelBuilder::new("word_chain");
        let x = k.scalar("x", ScalarType::I64);
        let out = k.buffer("out", dest, Access::Write);
        let value = k.bind(Expr::arith(op, x, lit_int(ScalarType::I64, 2212286765)));
        let value = k.bind(value);
        k.store(
            out.at(thread_x()),
            convert_with(value, dest, StorePolicy::Wrapping, Rounding::NearestEven),
        );
        let text = print(k).expect("prints");
        let word = match op {
            ArithOp::WrapAdd => "add.u32",
            ArithOp::WrapSub => "sub.u32",
            _ => "mul.lo.u32",
        };
        assert!(text.contains(word), "{text}");
        assert!(!text.contains("mul.lo.s64"), "{text}");
    }
    let mut k = KernelBuilder::new("wide_use");
    let x = k.scalar("x", ScalarType::I64);
    let narrow = k.buffer("narrow", ScalarType::U32, Access::Write);
    let wide = k.buffer("wide", ScalarType::I64, Access::Write);
    let value = k.bind(Expr::arith(
        ArithOp::WrapMul,
        x,
        lit_int(ScalarType::I64, 65537),
    ));
    k.store(wide.at(thread_x()), value.clone());
    k.store(
        narrow.at(thread_x()),
        convert_with(
            value,
            ScalarType::U32,
            StorePolicy::Wrapping,
            Rounding::NearestEven,
        ),
    );
    let text = print(k).expect("prints");
    assert!(text.contains("mul.lo.s64"), "{text}");
}

#[test]
fn signed_word_add_without_word_range_stays_wide() {
    let mut k = KernelBuilder::new("wide_sum");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::I64, Access::Write);
    let value = k.bind(convert(x.load(thread_x()), ScalarType::I64));
    let sum = k.bind(add(value.clone(), value));
    k.store(y.at(thread_x()), sum);
    let text = print(k).expect("prints");
    assert!(text.contains("add.s64"), "{text}");
    assert!(!text.contains("add.u32"), "{text}");
}

#[test]
fn proven_add_of_wide_locals_stays_word_backed() {
    let mut k = KernelBuilder::new("proven_sum");
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let x = k.bind(lit_int(ScalarType::I64, 100));
    let y = k.bind(lit_int(ScalarType::I64, 200));
    let sum = k.bind(add(x, y));
    k.store(out.at(thread_x()), convert(sum, ScalarType::U32));
    let text = print(k).expect("prints");
    assert!(text.contains("add.u32"), "{text}");
    assert!(!text.contains("add.s64"), "{text}");
}

#[test]
fn proven_word_subtractions_remain_narrow() {
    use radix_kir::ir::{ArithOp, Expr};
    for op in [ArithOp::Sub, ArithOp::WrapSub, ArithOp::WrapAdd] {
        let mut k = KernelBuilder::new("proven_arithmetic");
        let out = k.buffer("out", ScalarType::U32, Access::Write);
        let x = k.bind(lit_int(ScalarType::I64, 100));
        let y = k.bind(lit_int(ScalarType::I64, 10));
        let value = k.bind(Expr::arith(op, x, y));
        k.store(out.at(thread_x()), convert(value, ScalarType::U32));
        let text = print(k).expect("prints");
        let instruction = if op == ArithOp::WrapAdd {
            "add.u32"
        } else {
            "sub.u32"
        };
        assert!(text.contains(instruction), "{text}");
        assert!(!text.contains("sub.s64"), "{text}");
    }
}

#[test]
fn signed_word_masked_by_unsigned_wide_still_refuses() {
    use radix_kir::ir::{ArithOp, Expr};
    let mut k = KernelBuilder::new("mixed_word_shift");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U64, Access::Write);
    let value = k.bind(convert(x.load(thread_x()), ScalarType::I64));
    let shifted = Expr::arith(ArithOp::WrapShl, value, lit_int(ScalarType::I64, 8));
    k.store(
        out.at(thread_x()),
        Expr::arith(
            ArithOp::BitAnd,
            shifted,
            lit_int(ScalarType::U64, 0xffff_ffff),
        ),
    );
    let Err(PrintError::NotImplemented { feature, .. }) = print(k) else {
        panic!("expected refusal")
    };
    assert!(
        feature.contains("bitand between a u64 and i64"),
        "{feature}"
    );
}

#[test]
fn signed_bitwise_masks_outside_word_range_stay_wide() {
    use radix_kir::build::expr::bit_and;
    for mask in [-1, i128::from(u32::MAX) + 1] {
        let mut k = KernelBuilder::new("wide_mask");
        let x = k.buffer("x", ScalarType::U32, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let word = k.bind(convert(x.load(thread_x()), ScalarType::I64));
        let masked = k.bind(bit_and(word, lit_int(ScalarType::I64, mask)));
        k.store(out.at(thread_x()), masked);
        let text = print(k).expect("prints");
        assert!(text.contains("and.b64"), "{mask}: {text}");
    }
}
