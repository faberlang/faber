//! 32-bit integer arithmetic on Metal is exact in the ether: a sum, difference,
//! product, negation or quotient of `i32` or `u32` values is computed at 64
//! bits, so it cannot overflow in the shader language (where signed overflow is
//! undefined), and the width of a cell applies only where the value is stored
//! or converted. A program that means a 32-bit index says so with a conversion
//! to a 32-bit type, and the arithmetic under it runs at 32 bits. The printed
//! text is checked here; the device is not needed.

use faber_emit_metal::kir::MetalPrinter;
use radix_kir::build::expr::{
    add, convert, div, group_size_x, group_x, index, lit_int, mul, neg, sub, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::StorePolicy;
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::types::AccessWidth;
use radix_kir::validate::validate;
use radix_kir::{Expr, KernelTier, Launch, Program, ScalarType, Size, Target};

/// `out[i] = op(a[i], b[i])` into a cell of `out_ty` under `policy`.
fn program(
    elem: ScalarType,
    out_ty: ScalarType,
    policy: StorePolicy,
    op: impl FnOnce(Expr, Expr) -> Expr,
) -> Program {
    let target = Target::metal();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", elem, Access::Read);
    let b = k.buffer("b", elem, Access::Read);
    let out = k.buffer("out", out_ty, Access::Write);
    let i = k.bind(index(add(mul(group_x(), group_size_x()), thread_x())));
    let value = op(a.load(i.clone()), b.load(i.clone()));
    k.store_with(out.at(i), value, AccessWidth::W1, policy);
    let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    p.build()
}

fn msl(program: &Program) -> Result<String, String> {
    let target = Target::metal();
    validate(program, &target).map_err(|error| format!("{error:?}"))?;
    let printed = MetalPrinter
        .print(program, &target)
        .map_err(|error| error.to_string())?;
    Ok(printed.artifact.text().expect("MSL is text").to_owned())
}

#[test]
fn an_i32_sum_is_computed_at_64_bits_and_checked_at_a_trapping_store() {
    let text = msl(&program(
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Trapping,
        add,
    ))
    .expect("prints");
    assert!(text.contains("(long)"), "{text}");
    assert!(
        text.contains("kir_s"),
        "the trapping store checks its range: {text}"
    );
}

#[test]
fn a_u32_product_is_computed_at_64_bits_and_clamped_at_a_saturating_store() {
    let text = msl(&program(
        ScalarType::U32,
        ScalarType::U32,
        StorePolicy::Saturating,
        mul,
    ))
    .expect("prints");
    // A `u32` product can pass `i64::MAX`, so it runs on the unsigned word.
    assert!(text.contains("(ulong)"), "{text}");
    assert!(
        text.contains(") > 4294967295ul) ? 4294967295ul :")
            && text.contains("((ulong)b_a[v0]) * ((ulong)b_b[v0])"),
        "the legalized clamp bounds the exact ulong product to the u32 range: {text}"
    );
}

/// A `u32` product that lands directly in a conversion to `u64` keeps the
/// unsigned word too, so a product past `i64::MAX` is not a signed overflow.
#[test]
fn a_u32_product_converted_to_u64_holds_the_unsigned_word() {
    let text = msl(&program(
        ScalarType::U32,
        ScalarType::U64,
        StorePolicy::Plain,
        |a, b| convert(mul(a, b), ScalarType::U64),
    ))
    .expect("prints");
    assert!(text.contains("(ulong)"), "{text}");
    assert!(!text.contains("kir_mul_overflows"), "{text}");
}

#[test]
fn an_i32_difference_into_a_wider_cell_is_exact() {
    let text = msl(&program(
        ScalarType::I32,
        ScalarType::I64,
        StorePolicy::Trapping,
        sub,
    ))
    .expect("prints");
    assert!(text.contains("(long)"), "{text}");
}

#[test]
fn the_negation_of_an_i32_is_computed_at_64_bits() {
    let text = msl(&program(
        ScalarType::I32,
        ScalarType::I64,
        StorePolicy::Trapping,
        |a, _| neg(a),
    ))
    .expect("prints");
    assert!(text.contains("(-(long)"), "{text}");
}

#[test]
fn an_i32_quotient_is_not_narrowed_back_to_32_bits() {
    let text = msl(&program(
        ScalarType::I32,
        ScalarType::I64,
        StorePolicy::Trapping,
        div,
    ))
    .expect("prints");
    assert!(!text.contains("(int)kir_floor_div"), "{text}");
}

/// A value is exact wherever it goes: a plain store of a sum into a cell of
/// the operands' own width has no fault to write when the sum does not fit, so
/// the program says what becomes of it.
#[test]
fn a_plain_store_of_an_exact_sum_is_refused_until_the_narrowing_is_stated() {
    let error = msl(&program(
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Plain,
        add,
    ))
    .expect_err("an exact sum may not fit");
    assert!(error.contains("plain store"), "{error}");
    let text = msl(&program(
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Plain,
        |a, b| convert(add(a, b), ScalarType::I32),
    ))
    .expect("prints");
    // The conversion reduces the exact sum, so it runs at 32 bits.
    assert!(!text.contains("(long)"), "{text}");
    assert!(
        text.contains("(uint)((int)b_a[v0]) + (uint)((int)b_b[v0])"),
        "the legalized word computes the narrowed sum on the uint carrier: {text}"
    );
}

/// A 32-bit index is stated, not assumed: a conversion to `u32` around the
/// index arithmetic computes it at 32 bits, where the same arithmetic without
/// one is exact at 64.
#[test]
fn an_index_stated_as_a_conversion_is_computed_at_32_bits() {
    let target = Target::metal();
    let print_index = |stated: bool| {
        let mut k = KernelBuilder::new("k");
        let a = k.buffer("a", ScalarType::I32, Access::Read);
        let out = k.buffer("out", ScalarType::I32, Access::Write);
        let index = |value: Expr| {
            if stated {
                convert(value, ScalarType::U32)
            } else {
                value
            }
        };
        let i = k.bind(index(add(mul(group_x(), group_size_x()), thread_x())));
        let moved = index(add(i.clone(), lit_int(ScalarType::U32, 1)));
        k.store_with(
            out.at(i),
            a.load(moved),
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
        let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        msl(&p.build()).expect("prints")
    };
    let stated = print_index(true);
    assert!(
        stated.contains("((uint)((uint)v0) + (uint)1u)"),
        "the legalized index word adds on the u32 carrier: {stated}"
    );
    assert!(!stated.contains("(long)"), "{stated}");
    let exact = print_index(false);
    // The unstated product feeds more arithmetic, so it keeps the signed word
    // and its overflow check.
    assert!(exact.contains("const long v0 ="), "{exact}");
}

/// A product that feeds a difference keeps the signed word, so a negative
/// exact difference stays negative and a saturating store clamps it to zero;
/// on the unsigned word it would wrap and clamp to the cell's maximum.
#[test]
fn a_u32_product_under_a_difference_does_not_wrap_on_the_unsigned_word() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = k.bind(index(add(mul(group_x(), group_size_x()), thread_x())));
    let product = mul(a.load(i.clone()), b.load(i.clone()));
    let value = sub(product, lit_int(ScalarType::U32, 10));
    k.store_with(out.at(i), value, AccessWidth::W1, StorePolicy::Saturating);
    let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        !text.contains("(ulong)b_"),
        "the product under a difference keeps the signed word: {text}"
    );
    assert!(
        text.contains("if (kir_sub_overflows"),
        "the difference checks the signed word: {text}"
    );
    assert!(
        text.contains("((v3 - v4) < 0l) ? 0l") && text.contains(") > 4294967295l) ? 4294967295l :"),
        "the legalized saturating store clamps the signed result at both u32 bounds: {text}"
    );
}

/// A product of products keeps the signed word too, so an exact result that
/// leaves it takes the arithmetic fault instead of wrapping on the unsigned
/// word with no check.
#[test]
fn a_u32_product_under_a_product_checks_the_signed_word() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::U32, Access::Read);
    let b = k.buffer("b", ScalarType::U32, Access::Read);
    let c = k.buffer("c", ScalarType::U32, Access::Read);
    let out = k.buffer("out", ScalarType::U32, Access::Write);
    let i = k.bind(index(add(mul(group_x(), group_size_x()), thread_x())));
    let inner = mul(a.load(i.clone()), b.load(i.clone()));
    let value = mul(inner, c.load(i.clone()));
    k.store_with(out.at(i), value, AccessWidth::W1, StorePolicy::Saturating);
    let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        !text.contains("(ulong)b_"),
        "the products keep the signed word: {text}"
    );
    assert_eq!(
        text.matches("if (kir_mul_overflows").count(),
        2,
        "both products check the signed word: {text}"
    );
}

/// The arithmetic is exact wherever the value goes, not only to a store with a
/// policy: a sum that is compared, or bound and stored through a conversion
/// that applies the cell's width, is computed at 64 bits too.
#[test]
fn a_sum_is_exact_when_it_is_bound_or_compared() {
    use radix_kir::build::expr::{lit_i32, lt};
    let target = Target::metal();
    let mut k = KernelBuilder::new("k");
    let a = k.buffer("a", ScalarType::I32, Access::Read);
    let out = k.buffer("out", ScalarType::I32, Access::Write);
    let sum = k.bind(add(a.load(thread_x()), a.load(lit_int(ScalarType::U32, 1))));
    let fits = lt(sum.clone(), lit_i32(0));
    k.if_then(fits, |k| {
        k.store_with(
            out.at(thread_x()),
            sum,
            AccessWidth::W1,
            StorePolicy::Trapping,
        );
    });
    let mut p = ProgramBuilder::new("k", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const long v0 = (((long)b_a[kir_tid.x]) + ((long)b_a[1u]));"),
        "{text}"
    );
}

#[test]
fn immediate_32_bit_shifts() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for count in [0, 8, 16, 20, 23, 24, 31] {
        let right = program(
            ScalarType::U32,
            ScalarType::U32,
            StorePolicy::Plain,
            |a, _| shr(a, lit_int(ScalarType::I64, count)),
        );
        let text = msl(&right).expect("prints");
        assert!(text.contains(&format!(" >> {count})")), "{text}");
        assert!(!text.contains("min(((ulong)"), "{text}");
        let left = program(
            ScalarType::U32,
            ScalarType::U32,
            StorePolicy::Wrapping,
            |a, _| {
                Expr::arith(
                    ArithOp::BitAnd,
                    Expr::arith(
                        ArithOp::WrapShl,
                        convert(a, ScalarType::U64),
                        lit_int(ScalarType::U64, count),
                    ),
                    lit_int(ScalarType::U64, 0xffff_ffff),
                )
            },
        );
        let text = msl(&left).expect("prints");
        assert!(text.contains(&format!(" << {count})")), "{text}");
        assert!(!text.contains("4294967295ul"), "{text}");
    }
}

#[test]
fn immediate_32_bit_shifts_preserve_boundaries() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for count in [32, 63, 64, -1] {
        let p = program(
            ScalarType::U64,
            ScalarType::U32,
            StorePolicy::Wrapping,
            |a, _| {
                Expr::arith(
                    ArithOp::BitAnd,
                    Expr::arith(ArithOp::WrapShl, a, lit_int(ScalarType::I64, count)),
                    lit_int(ScalarType::U64, 0xffff_ffff),
                )
            },
        );
        let text = msl(&p).expect("prints");
        assert!(text.contains("4294967295ul"), "{count}\n{text}");
        if count >= 64 || count < 0 {
            assert!(text.contains(" >= 64ul"), "{count}\n{text}");
        }
    }
    let p = program(
        ScalarType::U64,
        ScalarType::U64,
        StorePolicy::Plain,
        |a, _| shr(a, lit_int(ScalarType::I64, 8)),
    );
    let text = msl(&p).expect("prints");
    assert!(!text.contains("(uint)b_a"), "{text}");
    let p = program(
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Plain,
        |a, _| shr(a, lit_int(ScalarType::I64, 31)),
    );
    let text = msl(&p).expect("prints");
    assert!(text.contains(" >> 31)"), "{text}");
}

#[test]
fn immediate_32_bit_shifts_of_widened_word() {
    use radix_kir::build::expr::shr;
    let p = program(
        ScalarType::U32,
        ScalarType::U64,
        StorePolicy::Plain,
        |a, _| shr(convert(a, ScalarType::U64), lit_int(ScalarType::I64, 8)),
    );
    let text = msl(&p).expect("prints");
    assert!(text.contains(" >> 8)"), "{text}");
    assert!(!text.contains("min(((ulong)"), "{text}");
}

#[test]
fn immediate_shift_count_conversions_and_dynamic_counts() {
    use radix_kir::build::expr::shr;
    let p = program(
        ScalarType::U32,
        ScalarType::U32,
        StorePolicy::Plain,
        |a, _| shr(a, convert(lit_int(ScalarType::I64, 16), ScalarType::U64)),
    );
    let text = msl(&p).expect("prints");
    assert!(text.contains(" >> 16)"), "{text}");
    let p = program(
        ScalarType::U32,
        ScalarType::U32,
        StorePolicy::Plain,
        |a, b| shr(a, convert(b, ScalarType::U64)),
    );
    let text = msl(&p).expect("prints");
    assert!(text.contains(" >= 32ul"), "{text}");
    let p = program(
        ScalarType::I32,
        ScalarType::I32,
        StorePolicy::Plain,
        |a, _| shr(a, lit_int(ScalarType::I64, 32)),
    );
    let text = msl(&p).expect("prints");
    assert!(text.contains("min(((ulong)32l), 31ul)"), "{text}");
}

#[test]
fn immediate_wide_shifts_keep_the_full_word() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for count in [0, 31, 32, 63] {
        let p = program(
            ScalarType::U64,
            ScalarType::U64,
            StorePolicy::Plain,
            |a, _| shr(a, lit_int(ScalarType::I64, count)),
        );
        let text = msl(&p).expect("prints");
        assert!(
            text.contains(&format!(" >> {count})")) && !text.contains("min(((ulong)"),
            "{text}"
        );
        let p = program(
            ScalarType::U64,
            ScalarType::U64,
            StorePolicy::Plain,
            |a, _| Expr::arith(ArithOp::WrapShl, a, lit_int(ScalarType::I64, count)),
        );
        let text = msl(&p).expect("prints");
        assert!(
            text.contains(&format!(" << {count})")) && !text.contains(" >= 64ul"),
            "{text}"
        );
    }
}

#[test]
fn immediate_shift_reduced_to_word_without_mask() {
    use radix_kir::ir::ArithOp;
    for count in [0, 24, 31, 32] {
        let p = program(
            ScalarType::U64,
            ScalarType::U32,
            StorePolicy::Plain,
            |a, _| {
                convert(
                    Expr::arith(ArithOp::WrapShl, a, lit_int(ScalarType::I64, count)),
                    ScalarType::U32,
                )
            },
        );
        let text = msl(&p).expect("prints");
        if count < 32 {
            assert!(
                text.contains(&format!("(uint)b_a[")) && text.contains(&format!(" << {count})")),
                "{text}"
            );
            assert!(!text.contains("(ulong)b_a["), "{text}");
        } else {
            assert!(text.contains("(ulong)b_a["), "{text}");
        }
    }
}

#[test]
fn immediate_shifts_keep_bound_widened_word_in_32_bit_registers() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
    let mut k = KernelBuilder::new("bound_word");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U32, Access::Write);
    let input = k.bind(x.load(thread_x()));
    let word = k.bind(convert(input, ScalarType::U64));
    k.store(
        y.at(thread_x()),
        convert(
            shr(word.clone(), lit_int(ScalarType::I64, 8)),
            ScalarType::U32,
        ),
    );
    let left = Expr::arith(
        ArithOp::BitAnd,
        Expr::arith(ArithOp::WrapShl, word, lit_int(ScalarType::I64, 24)),
        lit_int(ScalarType::U64, 0xffff_ffff),
    );
    k.store(y.at(thread_x()), convert(left, ScalarType::U32));
    let mut p = ProgramBuilder::new("bound_word", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(text.contains("const uint v1 = v0;"), "{text}");
    assert!(
        text.contains("v1 >> 8") && text.contains("v1 << 24"),
        "{text}"
    );
    assert!(!text.contains("const ulong v1"), "{text}");
}

#[test]
fn bound_widened_word_is_materialized_for_wide_use() {
    let target = Target::metal();
    let mut k = KernelBuilder::new("wide_use");
    let x = k.buffer("x", ScalarType::U32, Access::Read);
    let y = k.buffer("y", ScalarType::U64, Access::Write);
    let input = k.bind(x.load(thread_x()));
    let word = k.bind(convert(input, ScalarType::U64));
    k.store(y.at(thread_x()), word);
    let mut p = ProgramBuilder::new("wide_use", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(text.contains("((ulong)v1)"), "{text}");
}

#[test]
fn immediate_shift_of_unproven_bitcast_word() {
    use radix_kir::build::expr::shr;
    for carrier in [ScalarType::U64, ScalarType::I64] {
        let p = program(
            ScalarType::F32,
            ScalarType::U32,
            StorePolicy::Plain,
            |a, _| {
                let bits = Expr::Bitcast {
                    value: Box::new(a),
                    to: ScalarType::U32,
                };
                convert(
                    shr(convert(bits, carrier), lit_int(ScalarType::I64, 8)),
                    ScalarType::U32,
                )
            },
        );
        let text = msl(&p).expect("prints");
        assert!(
            text.contains("as_type<uint>(") && text.contains(" >> 8)"),
            "{text}"
        );
        assert!(
            !text.contains("(ulong)as_type<uint>") && !text.contains("(long)as_type<uint>"),
            "{text}"
        );
    }
}

#[test]
fn bound_masked_shift_feeds_immediate_shift_without_widening() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("bound_shift", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0") && text.contains("v0 >> 8") && text.contains(" << 24"),
        "{text}"
    );
    assert!(
        !text.contains("const ulong v0") && !text.contains("4294967295ul"),
        "{text}"
    );
}

#[test]
fn bound_word_bitwise_chain_feeds_immediate_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("bitwise_word", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v1 = ((v0 | 2147483648u) ^ 4294967295u)")
            && text.contains("v1 >> 24"),
        "{text}"
    );
    assert!(!text.contains("const ulong v"), "{text}");
}

#[test]
fn bound_word_bitwise_keeps_wide_constants_and_counts() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("wide_bitwise", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const ulong v1")
            && text.contains("4294967296ul")
            && text.contains("((ulong)v0) >> 32"),
        "{text}"
    );
}

#[test]
fn unbound_bitcast_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("bitcast_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0 = (as_type<uint>(")
            && text.contains("v0 >> 24")
            && !text.contains("const ulong v"),
        "{text}"
    );
}

#[test]
fn unbound_loaded_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("load_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0")
            && text.contains("v0 >> 24")
            && !text.contains("const ulong v"),
        "{text}"
    );
}

#[test]
fn scalar_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for kind in 0..4 {
        let ty = if kind == 1 {
            ScalarType::U64
        } else {
            ScalarType::U32
        };
        let target = Target::metal();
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
        let mut p = ProgramBuilder::new("scalar_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if ty == ScalarType::U32 {
            assert!(
                text.contains("const uint v0")
                    && text.contains(if kind == 3 { "v1 >> 24" } else { "v0 >> 24" })
                    && !text.contains("const ulong v"),
                "{text}"
            );
        } else {
            assert!(text.contains("const ulong v0"), "{text}");
        }
    }
}

#[test]
fn unbound_scalar_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for ty in [ScalarType::U32, ScalarType::U64] {
        let target = Target::metal();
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
        let mut p = ProgramBuilder::new("scalar_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if ty == ScalarType::U32 {
            assert!(
                text.contains("const uint v0")
                    && text.contains(">> 24")
                    && !text.contains("const ulong v"),
                "{text}"
            );
        } else {
            assert!(text.contains("const ulong v0"), "{text}");
        }
    }
}

#[test]
fn scalar_bitwise_left_shift_reduced_to_word() {
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("left_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("^ 4294967295u") && text.contains("<< 24") && !text.contains("(ulong)"),
        "{text}"
    );
}

#[test]
fn scalar_bitwise_right_shift_reduced_to_word() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("right_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("^ 4294967295u") && text.contains(">> 24") && !text.contains("(ulong)"),
        "{text}"
    );
}

#[test]
fn nested_word_shifts_stay_narrow() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for count in [31, 32] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("nested_bits");
        let x = k.scalar("x", ScalarType::U32);
        let y = k.buffer("y", ScalarType::U32, Access::Write);
        let first = shr(convert(x, ScalarType::U64), lit_int(ScalarType::I64, count));
        let bits = Expr::arith(ArithOp::BitXor, first, lit_int(ScalarType::U64, 0xffffffff));
        let shifted = k.bind(shr(bits, lit_int(ScalarType::I64, 16)));
        k.store(y.at(thread_x()), convert(shifted, ScalarType::U32));
        let mut p = ProgramBuilder::new("nested_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if count == 31 {
            assert!(
                text.contains(" >> 31")
                    && text.contains(" >> 16")
                    && text.contains("^ 4294967295u")
                    && !text.contains("const ulong v"),
                "{text}"
            );
        } else {
            assert!(
                text.contains("const ulong v") && text.contains(" >> 32"),
                "{text}"
            );
        }
    }
}

#[test]
fn selected_word_bitwise_shift() {
    use radix_kir::build::expr::{eq, select, shr};
    use radix_kir::ir::ArithOp;
    for ty in [ScalarType::U32, ScalarType::U64] {
        let target = Target::metal();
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
        let mut p = ProgramBuilder::new("selected_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if ty == ScalarType::U32 {
            assert!(
                text.contains("const uint v0")
                    && text.contains(" >> 24")
                    && !text.contains("const ulong v"),
                "{text}"
            );
        } else {
            assert!(text.contains("const ulong v0"), "{text}");
        }
    }
}

#[test]
fn unbound_native_bitwise_word_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("native_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0")
            && text.contains(" ^ 255u")
            && text.contains(" >> 8")
            && !text.contains("const ulong v"),
        "{text}"
    );
}

#[test]
fn unsigned_division_word_bitwise_shift() {
    use radix_kir::build::expr::shr;
    use radix_kir::ir::ArithOp;
    for op in [ArithOp::Div, ArithOp::Rem] {
        let target = Target::metal();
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
        let mut p = ProgramBuilder::new("div_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        assert!(
            text.contains("const uint v0")
                && text.contains(" >> 24")
                && !text.contains("const ulong v"),
            "{text}"
        );
    }
}

#[test]
fn record_field_word_bitwise_shift() {
    use radix_kir::build::expr::{field_of, shr};
    use radix_kir::ir::ArithOp;
    use radix_kir::types::{Field, Record, Type};
    for ty in [ScalarType::U32, ScalarType::U64] {
        let target = Target::metal();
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
        let mut p = ProgramBuilder::new("field_bits", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if ty == ScalarType::U32 {
            assert!(
                text.contains("const uint v0")
                    && text.contains(" >> 24")
                    && !text.contains("const ulong v"),
                "{text}"
            );
        } else {
            assert!(text.contains("const ulong v0"), "{text}");
        }
    }
}

#[test]
fn range_word_bitwise_shift() {
    use radix_kir::build::expr::{extract, shr};
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("range_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0")
            && text.contains(" >> 24")
            && !text.contains("const ulong v"),
        "{text}"
    );
}

#[test]
fn vector_field_word_bitwise_shift() {
    use radix_kir::build::expr::{extract, field_of, shr};
    use radix_kir::ir::ArithOp;
    use radix_kir::types::{Field, Record, Type, VectorWidth};
    let target = Target::metal();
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
    let mut p = ProgramBuilder::new("vector_bits", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(
        text.contains("const uint v0")
            && text.contains(" >> 24")
            && !text.contains("const ulong v"),
        "{text}"
    );
}

#[test]
fn packed_and_float_bits_word_shifts() {
    use radix_kir::build::expr::{float_to_bits, shr};
    use radix_kir::ir::{ArithOp, FloatBits};
    use radix_kir::types::{ElemType, Packed};
    for kind in 0..5 {
        let target = Target::metal();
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
        let text = msl(&p.build()).expect("prints");
        assert!(
            text.contains("const uint v0 = ")
                && text.contains(" ^ 4294967295u)")
                && text.contains("v0 >> 24"),
            "{text}"
        );
        assert!(
            !text.contains("const ulong v0") && text.contains("<< 20"),
            "{text}"
        );
    }
}

#[test]
fn signed_loop_minimum_narrows_only_with_an_inductive_bound() {
    use radix_kir::build::expr::{lit_i32, lt, select};

    for unsafe_write in [false, true] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("min_loop");
        let input = k.buffer("input", ScalarType::I32, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let acc = k.var(ScalarType::I64, lit_int(ScalarType::I64, 2147483647));
        k.for_range(lit_i32(0), lit_i32(4), Size::lit(1), |k, i| {
            let candidate = k.bind(convert(input.load(i), ScalarType::I64));
            let min = k.bind(select(
                lt(candidate.clone(), acc.get()),
                candidate,
                acc.get(),
            ));
            k.assign(acc, min);
            if unsafe_write {
                k.assign(acc, lit_int(ScalarType::I64, 2147483648));
            }
        });
        k.store(out.at(lit_i32(0)), acc.get());
        let mut p = ProgramBuilder::new("min_loop", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        if unsafe_write {
            assert!(!text.contains("((int)(v"), "{text}");
        } else {
            assert!(text.contains("((int)(v"), "{text}");
        }
    }
}

#[test]
fn a_wide_range_fault_guard_is_not_narrowed_by_its_own_check() {
    use radix_kir::build::expr::{gt, lit_i32, lt};
    let target = Target::metal();
    let mut k = KernelBuilder::new("wide_guard");
    let input = k.buffer("input", ScalarType::I64, Access::Read);
    let value = k.bind(input.load(lit_i32(0)));
    k.if_then(
        lt(
            value.clone(),
            lit_int(ScalarType::I64, i128::from(i32::MIN)),
        ),
        |k| k.fault(1, Some(value.clone())),
    );
    k.if_then(
        gt(value, lit_int(ScalarType::I64, i128::from(i32::MAX))),
        |k| k.fault(2, None),
    );
    let mut p = ProgramBuilder::new("wide_guard", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(text.contains("< (-2147483648l)"), "{text}");
    assert!(text.contains("ulong(v0)"), "{text}");
    assert!(text.contains("> 2147483647l"), "{text}");
    assert!(!text.contains("((int)(v"), "{text}");
}

#[test]
fn loop_minimum_requires_guard_to_exit_before_using_wide_candidate() {
    use radix_kir::build::expr::{gt, lit_i32, lt, select};
    for exits in [true, false] {
        let target = Target::metal();
        let mut k = KernelBuilder::new("guarded_min");
        let input = k.buffer("input", ScalarType::I64, Access::Read);
        let out = k.buffer("out", ScalarType::I64, Access::Write);
        let acc = k.var(
            ScalarType::I64,
            lit_int(ScalarType::I64, i128::from(i32::MAX)),
        );
        k.for_range(lit_i32(0), lit_i32(4), Size::lit(1), |k, i| {
            let value = k.bind(input.load(i));
            let below = lt(
                value.clone(),
                lit_int(ScalarType::I64, i128::from(i32::MIN)),
            );
            let above = gt(
                value.clone(),
                lit_int(ScalarType::I64, i128::from(i32::MAX)),
            );
            k.if_then(below, |k| {
                if exits {
                    k.fault(1, None)
                }
            });
            k.if_then(above, |k| {
                if exits {
                    k.fault(2, None)
                }
            });
            let selected = k.bind(select(lt(value.clone(), acc.get()), value, acc.get()));
            k.assign(acc, selected);
        });
        k.store(out.at(lit_i32(0)), acc.get());
        let mut p = ProgramBuilder::new("guarded_min", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        assert_eq!(text.contains("((int)(v"), exits, "{text}");
    }
}

#[test]
fn loop_invariant_does_not_reuse_a_guard_after_its_operand_is_overwritten() {
    use radix_kir::build::expr::{gt, lit_i32, lt, select};
    let target = Target::metal();
    let mut k = KernelBuilder::new("overwritten_guard");
    let input = k.buffer("input", ScalarType::I64, Access::Read);
    let out = k.buffer("out", ScalarType::I64, Access::Write);
    let acc = k.var(ScalarType::I64, lit_int(ScalarType::I64, 0));
    k.for_range(lit_i32(0), lit_i32(4), Size::lit(1), |k, i| {
        let value = k.var(ScalarType::I64, input.load(i));
        k.if_then(
            lt(value.get(), lit_int(ScalarType::I64, i128::from(i32::MIN))),
            |k| k.fault(1, None),
        );
        k.if_else(
            gt(value.get(), lit_int(ScalarType::I64, i128::from(i32::MAX))),
            |k| k.fault(2, None),
            |k| k.assign(value, lit_int(ScalarType::I64, i128::from(i32::MAX) + 1)),
        );
        let selected = k.bind(select(lt(value.get(), acc.get()), value.get(), acc.get()));
        k.assign(acc, selected);
    });
    k.store(out.at(lit_i32(0)), acc.get());
    let mut p = ProgramBuilder::new("overwritten_guard", &target, KernelTier::Default);
    p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let text = msl(&p.build()).expect("prints");
    assert!(!text.contains("((int)(v"), "{text}");
}

#[test]
fn exact_i32_range_fault_uses_unsigned_bias_without_changing_boundaries() {
    use radix_kir::build::expr::{gt, lit_i32, lt, or};
    for value in [
        i64::MIN,
        i64::from(i32::MIN) - 1,
        i64::from(i32::MIN),
        -1,
        0,
        i64::from(i32::MAX),
        i64::from(i32::MAX) + 1,
        i64::MAX,
    ] {
        let biased = (value as u64).wrapping_add(0x8000_0000) >> 32 != 0;
        assert_eq!(
            biased,
            value < i64::from(i32::MIN) || value > i64::from(i32::MAX)
        );
    }
    for mode in 0..4 {
        let target = Target::metal();
        let mut k = KernelBuilder::new("range_fault");
        let input = k.buffer("input", ScalarType::I64, Access::Read);
        let value = k.bind(input.load(lit_i32(0)));
        let other = k.bind(input.load(lit_i32(1)));
        let lhs = if mode == 3 {
            input.load(lit_i32(0))
        } else {
            value.clone()
        };
        let rhs = if mode == 1 {
            other
        } else if mode == 3 {
            input.load(lit_i32(0))
        } else {
            value.clone()
        };
        let max = if mode == 2 {
            i128::from(i32::MAX) - 1
        } else {
            i128::from(i32::MAX)
        };
        k.if_then(
            or(
                lt(lhs, lit_int(ScalarType::I64, i128::from(i32::MIN))),
                gt(rhs, lit_int(ScalarType::I64, max)),
            ),
            |k| k.fault(3, None),
        );
        let mut p = ProgramBuilder::new("range_fault", &target, KernelTier::Default);
        p.stage(k.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let text = msl(&p.build()).expect("prints");
        assert_eq!(text.contains("0x80000000ul"), mode == 0, "{text}");
    }
}
