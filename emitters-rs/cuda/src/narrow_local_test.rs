use super::PtxPrinter;
use radix_kir::build::expr::{self, lit_int, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, CompareOp, Expr};
use radix_kir::param::Access;
use radix_kir::printer::Printer;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target};

fn print(kernel: KernelBuilder) -> String {
    let target = Target::nvptx_sm80();
    let mut program = ProgramBuilder::new("narrow", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    PtxPrinter
        .print(&program.build(), &target)
        .expect("print")
        .artifact
        .text()
        .expect("text")
        .to_owned()
}

#[test]
fn a_proven_local_add_stays_in_a_32_bit_register() {
    let mut unsigned = KernelBuilder::new("unsigned_local");
    let out = unsigned.buffer("out", ScalarType::U32, Access::Write);
    let local = unsigned.var(ScalarType::I64, lit_int(ScalarType::I64, 1));
    unsigned.assign(
        local,
        Expr::arith(ArithOp::Add, local.get(), lit_int(ScalarType::I64, 1)),
    );
    unsigned.store(out.at(lit_u32(0)), local.get());
    let text = print(unsigned);
    assert!(text.contains("add.u32"), "{text}");
    assert!(!text.contains("cvt.s64.u32"), "{text}");
    assert!(!text.contains("cvt.u32.u64"), "{text}");

    let mut signed = KernelBuilder::new("signed_local");
    let out = signed.buffer("out", ScalarType::I32, Access::Write);
    let local = signed.var(ScalarType::I64, lit_int(ScalarType::I64, -2));
    signed.assign(
        local,
        Expr::arith(ArithOp::Add, local.get(), lit_int(ScalarType::I64, -1)),
    );
    signed.store(out.at(lit_u32(0)), local.get());
    let text = print(signed);
    assert!(text.contains("add.s32"), "{text}");
    assert!(!text.contains("cvt.s64.s32"), "{text}");
    assert!(!text.contains("cvt.s32.s64"), "{text}");
    assert!(!text.contains("cvt.u32.u64"), "{text}");
}

/// `u32 * u32` can leave `i64`. Assigning it to a mutable `u32` local still
/// takes the widened checked product, and the overflow fault is emitted
/// before the result is narrowed into the local. A proven-safe add of the
/// same shape keeps the 32-bit instruction.
#[test]
fn a_checked_u32_product_faults_before_the_local_is_narrowed() {
    let mut kernel = KernelBuilder::new("u32_product");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let a = kernel.scalar("a", ScalarType::U32);
    let b = kernel.scalar("b", ScalarType::U32);
    let local = kernel.declare(ScalarType::U32);
    kernel.assign(local, Expr::arith(ArithOp::Mul, a, b));
    kernel.store(out.at(lit_u32(0)), local.get());
    let text = print(kernel);
    let fault = text
        .find("setp.ne.s64")
        .expect("signed product overflow check");
    let narrow = text
        .find("cvt.u32.s64")
        .expect("narrow the checked product into the local");
    assert!(fault < narrow, "{text}");
    assert!(text.contains("mul.lo.s64"), "{text}");
    assert!(text.contains("mul.hi.s64"), "{text}");
    assert!(!text.contains("mul.lo.u32"), "{text}");

    let mut kernel = KernelBuilder::new("u32_sum");
    let out = kernel.buffer("out", ScalarType::U32, Access::Write);
    let a = kernel.scalar("a", ScalarType::U32);
    let b = kernel.scalar("b", ScalarType::U32);
    let local = kernel.declare(ScalarType::U32);
    kernel.assign(local, Expr::arith(ArithOp::Add, a, b));
    kernel.store(out.at(lit_u32(0)), local.get());
    let text = print(kernel);
    assert!(text.contains("add.u32"), "{text}");
    assert!(!text.contains("add.s64"), "{text}");
    assert!(!text.contains("setp.ne.s64"), "{text}");
}

/// `select(neg(select(flag, 1, 2)) == -1, 2, 1)` has result range `[1, 2]`,
/// so the local may narrow to `u32`. The negation's operands stay signed:
/// retyping them to `u32` makes `neg` unprintable. True yields 2, false yields 1.
#[test]
fn a_dynamic_select_under_negation_keeps_a_signed_neg_and_both_results() {
    let mut kernel = KernelBuilder::new("signed_neg_select");
    let out = kernel.buffer("out", ScalarType::I64, Access::Write);
    let flag = Expr::compare(
        CompareOp::Ne,
        kernel.scalar("flag", ScalarType::U32),
        lit_u32(0),
    );
    let inner = expr::select(
        flag,
        lit_int(ScalarType::I64, 1),
        lit_int(ScalarType::I64, 2),
    );
    let value = expr::select(
        Expr::compare(
            CompareOp::Eq,
            expr::neg(inner),
            lit_int(ScalarType::I64, -1),
        ),
        lit_int(ScalarType::I64, 2),
        lit_int(ScalarType::I64, 1),
    );
    let local = kernel.var(ScalarType::I64, value);
    kernel.store(out.at(lit_u32(0)), local.get());
    let text = print(kernel);
    assert!(text.contains("neg.s64"), "{text}");
    assert!(text.contains("selp.s64"), "{text}");
    assert!(!text.contains("neg.u32"), "{text}");
    let result = text
        .lines()
        .find(|line| line.contains("selp.u32"))
        .expect("narrowed result select");
    let parts: Vec<_> = result
        .split(|c: char| c == ' ' || c == ',' || c == ';')
        .filter(|part| !part.is_empty())
        .collect();
    let arm = |reg: &str| {
        let marker = format!("mov.u32 {reg}, ");
        text.lines().find_map(|line| {
            line.find(&marker).map(|at| {
                line[at + marker.len()..]
                    .trim_end_matches(';')
                    .trim()
                    .to_owned()
            })
        })
    };
    assert_eq!(
        (arm(parts[2]), arm(parts[3])),
        (Some("2".to_owned()), Some("1".to_owned())),
        "{text}"
    );
}

#[test]
fn narrow_integer_scalar_constants_print_ptx() {
    let mut k = KernelBuilder::new("narrow_consts");
    let out_i8 = k.buffer("out_i8", ScalarType::I8, Access::Write);
    let out_u8 = k.buffer("out_u8", ScalarType::U8, Access::Write);
    let out_i16 = k.buffer("out_i16", ScalarType::I16, Access::Write);
    let out_u16 = k.buffer("out_u16", ScalarType::U16, Access::Write);

    k.store(out_i8.at(lit_u32(0)), lit_int(ScalarType::I8, -128));
    k.store(out_i8.at(lit_u32(1)), lit_int(ScalarType::I8, -1));
    k.store(out_i8.at(lit_u32(2)), lit_int(ScalarType::I8, 0));
    k.store(out_i8.at(lit_u32(3)), lit_int(ScalarType::I8, 127));
    k.store(out_u8.at(lit_u32(0)), lit_int(ScalarType::U8, 0));
    k.store(out_u8.at(lit_u32(1)), lit_int(ScalarType::U8, 255));
    k.store(out_i16.at(lit_u32(0)), lit_int(ScalarType::I16, -32768));
    k.store(out_i16.at(lit_u32(1)), lit_int(ScalarType::I16, -1));
    k.store(out_i16.at(lit_u32(2)), lit_int(ScalarType::I16, 0));
    k.store(out_i16.at(lit_u32(3)), lit_int(ScalarType::I16, 32767));
    k.store(out_u16.at(lit_u32(0)), lit_int(ScalarType::U16, 0));
    k.store(out_u16.at(lit_u32(1)), lit_int(ScalarType::U16, 65535));

    let text = print(k);
    for needle in [
        "mov.s32",
        ", -128;",
        ", -1;",
        ", 0;",
        ", 127;",
        "mov.u32",
        ", 255;",
        ", -32768;",
        ", 32767;",
        ", 65535;",
        "st.global.s8",
        "st.global.u8",
        "st.global.s16",
        "st.global.u16",
    ] {
        assert!(text.contains(needle), "missing `{needle}`:\n{text}");
    }
}
