//! Unit tests for mutable and constant private arrays in the PTX printer.

use crate::PtxPrinter;
use radix_kir::build::expr::{
    self, add, convert, lit_bool, lit_f32, lit_f64, lit_i32, lit_u32, lit_u64, rem, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::Constant;
use radix_kir::param::Access;
use radix_kir::printer::{PrintError, Printer, RefusalClass};
use radix_kir::program::PrivateArray;
use radix_kir::types::AccessWidth;
use radix_kir::{KernelTier, Launch, ScalarType, Size, Target, Type};

fn print(kernel: KernelBuilder) -> Result<String, PrintError> {
    let target = Target::nvptx_sm80();
    let mut program = ProgramBuilder::new("private_arrays", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&program.build(), &target)?;
    Ok(printed
        .artifact
        .text()
        .expect("PTX printer emits text")
        .to_owned())
}

#[test]
fn a_wide_bf16_load_widens_each_lane() {
    let mut k = KernelBuilder::new("bf16_wide");
    let input = k.buffer("input", ScalarType::Bf16, Access::Read);
    let _output = k.buffer("output", ScalarType::F32, Access::Write);
    let wide = expr::load_wide(
        input.at(lit_u32(0)),
        AccessWidth::W4,
        radix_kir::AlignFact::Element,
    );
    k.bind(wide);
    let ptx = print(k).unwrap();
    assert_eq!(ptx.matches("ld.global.b16").count(), 4, "{ptx}");
    assert_eq!(ptx.matches("shl.b32").count(), 4, "{ptx}");
}

#[test]
fn mutable_private_array_prints_in_local_space_with_load_and_store() {
    let mut k = KernelBuilder::new("accum");
    let acc = k.private("acc", ScalarType::F32, Size::lit(4));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    let idx = rem(thread_x(), lit_u32(4));
    k.store(acc.at(lit_u32(0)), lit_f32(1.0));
    k.store(acc.at(idx.clone()), add(acc.load(lit_u32(0)), lit_f32(2.0)));
    k.store(out.at(thread_x()), acc.load(idx));

    let ptx = print(k).expect("mutable private array prints");
    assert!(
        ptx.contains(".local .align 4 .b8 kir_accum_pr_acc[16];"),
        "missing .local array declaration:\n{ptx}"
    );
    assert!(
        !ptx.contains(".const "),
        "mutable private array should not emit .const:\n{ptx}"
    );
    assert!(
        ptx.contains("mov.u64 %rd") && ptx.contains(", kir_accum_pr_acc;"),
        "missing 64-bit .local base move:\n{ptx}"
    );
    assert!(
        ptx.contains("mad.wide.u32 %rd"),
        "missing element offset calculation:\n{ptx}"
    );
    assert!(
        ptx.contains("st.local.f32 [%rd"),
        "missing local store:\n{ptx}"
    );
    assert!(
        ptx.contains("ld.local.f32 %f"),
        "missing local load:\n{ptx}"
    );
    assert!(
        ptx.contains("st.global.f32 [%rd"),
        "missing global store:\n{ptx}"
    );
}

#[test]
fn mutable_private_array_supports_multiple_types_and_disambiguates_names() {
    let mut k = KernelBuilder::new("types");
    let f64_arr = k.private("a.b", ScalarType::F64, Size::lit(3));
    let i32_arr = k.private("a_b", ScalarType::I32, Size::lit(2));
    let bool_arr = k.private("flags", ScalarType::Bool, Size::lit(2));
    let f16_arr = k.private("halves", ScalarType::F16, Size::lit(2));
    let out_f64 = k.buffer("out_f64", ScalarType::F64, Access::Write);
    let out_i32 = k.buffer("out_i32", ScalarType::I32, Access::Write);
    let out_bool = k.buffer("out_bool", ScalarType::Bool, Access::Write);
    let out_f32 = k.buffer("out_f32", ScalarType::F32, Access::Write);

    let wide_idx = convert(rem(thread_x(), lit_u32(2)), ScalarType::I64);
    k.store(f64_arr.at(wide_idx.clone()), lit_f64(3.5));
    k.store(out_f64.at(thread_x()), f64_arr.load(wide_idx));

    k.store(i32_arr.at(lit_u32(1)), lit_i32(7));
    k.store(out_i32.at(thread_x()), i32_arr.load(lit_u32(1)));

    k.store(bool_arr.at(lit_u32(0)), lit_bool(true));
    k.store(out_bool.at(thread_x()), bool_arr.load(lit_u32(0)));

    k.store(f16_arr.at(lit_u32(0)), lit_f32(1.5));
    k.store(out_f32.at(thread_x()), f16_arr.load(lit_u32(0)));

    let ptx = print(k).expect("typed mutable private arrays print");
    for needle in [
        ".local .align 8 .b8 kir_types_pr_a_b[24];",
        ".local .align 4 .b8 kir_types_pr_a_b_2[8];",
        ".local .align 1 .b8 kir_types_pr_flags[2];",
        ".local .align 2 .b8 kir_types_pr_halves[4];",
        "mad.lo.s64 %rd",
        "st.local.f64 [%rd",
        "ld.local.f64 %fd",
        "st.local.s32 [%rd",
        "ld.local.s32 %r",
        "st.local.u8 [%rd",
        "ld.local.u8 %r",
        "st.local.b16 [%rd",
        "ld.local.b16 %h",
    ] {
        assert!(ptx.contains(needle), "missing `{needle}`:\n{ptx}");
    }
}

#[test]
fn mutable_private_array_refuses_unsupported_element_types_and_shapes() {
    let mut bf16_kernel = KernelBuilder::new("bf16_priv");
    let bf16_arr = bf16_kernel.private("acc", ScalarType::Bf16, Size::lit(2));
    let out_bf16 = bf16_kernel.buffer("out", ScalarType::F32, Access::Write);
    bf16_kernel.store(bf16_arr.at(lit_u32(0)), lit_f32(1.0));
    bf16_kernel.store(out_bf16.at(thread_x()), bf16_arr.load(lit_u32(0)));
    match print(bf16_kernel) {
        Err(PrintError::NotImplemented {
            class: RefusalClass::NotYet,
            feature,
            ..
        }) => assert!(feature.contains("bf16"), "{feature}"),
        other => panic!("expected bf16 not-yet refusal, got {other:?}"),
    }

    let mut dec_kernel = KernelBuilder::new("dec_priv");
    dec_kernel.private_array(PrivateArray {
        name: "acc".to_owned(),
        elem: Type::Decimal128,
        len: Size::lit(2),
        max_len: None,
        init: None,
    });
    let out_dec = dec_kernel.buffer("out", ScalarType::I32, Access::Write);
    dec_kernel.store(out_dec.at(lit_u32(0)), lit_i32(0));
    match print(dec_kernel) {
        Err(PrintError::NotImplemented {
            class: RefusalClass::NotYet,
            feature,
            ..
        }) => assert!(feature.contains("decimal128"), "{feature}"),
        other => panic!("expected decimal128 not-yet refusal, got {other:?}"),
    }

    let mut zero_kernel = KernelBuilder::new("zero_priv");
    zero_kernel.private("acc", ScalarType::F32, Size::lit(0));
    let out_zero = zero_kernel.buffer("out", ScalarType::F32, Access::Write);
    zero_kernel.store(out_zero.at(thread_x()), lit_f32(0.0));
    match print(zero_kernel) {
        Err(PrintError::NotImplemented {
            class: RefusalClass::NotYet,
            feature,
            ..
        }) => assert!(feature.contains("zero-length"), "{feature}"),
        other => panic!("expected zero-length not-yet refusal, got {other:?}"),
    }

    let mut dyn_kernel = KernelBuilder::new("dyn_priv");
    let out_dyn = dyn_kernel.buffer("out", ScalarType::F32, Access::Write);
    dyn_kernel.extent(&out_dyn, 0);
    dyn_kernel.private_array(PrivateArray {
        name: "acc".to_owned(),
        elem: Type::Scalar(ScalarType::F32),
        len: Size::extent("out", 0),
        max_len: Some(8),
        init: None,
    });
    dyn_kernel.store(out_dyn.at(thread_x()), lit_f32(0.0));
    match print(dyn_kernel) {
        Err(PrintError::NotImplemented {
            class: RefusalClass::NotYet,
            feature,
            ..
        }) => assert!(feature.contains("not a literal"), "{feature}"),
        other => panic!("expected non-literal not-yet refusal, got {other:?}"),
    }
}

#[test]
fn constant_private_array_still_prints_in_const_space() {
    let mut k = KernelBuilder::new("lut");
    let lut = k.const_array(
        "lut",
        ScalarType::F32,
        [0.5, 1.5]
            .into_iter()
            .map(|value| Constant::Float {
                ty: ScalarType::F32,
                value,
            })
            .collect(),
    );
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(thread_x()), lut.load(rem(thread_x(), lit_u32(2))));

    let ptx = print(k).expect("const private array prints");
    assert!(
        ptx.contains(".const .align 4 .f32 kir_lut_c_lut[2] = {"),
        "missing .const array:\n{ptx}"
    );
    assert!(
        !ptx.contains(".local "),
        "const private array should not emit .local:\n{ptx}"
    );
    assert!(ptx.contains("ld.const.f32 %f"), "missing ld.const:\n{ptx}");
}

#[test]
fn a_constant_f16_private_array_prints_half_bits_in_const_space() {
    let mut k = KernelBuilder::new("lut");
    let lut = k.const_array(
        "halves",
        ScalarType::F16,
        [0.5, 1.5]
            .into_iter()
            .map(|value| Constant::Float {
                ty: ScalarType::F32,
                value,
            })
            .collect(),
    );
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.store(out.at(thread_x()), lut.load(rem(thread_x(), lit_u32(2))));

    let ptx = print(k).expect("const f16 private array prints");
    assert!(
        ptx.contains(".const .align 2 .b16 kir_lut_c_halves[2] = { 0x3800, 0x3E00 };"),
        "missing f16 .const array:\n{ptx}"
    );
    assert!(
        ptx.contains("ld.const.b16 %h"),
        "missing ld.const.b16:\n{ptx}"
    );
    assert!(
        ptx.contains("cvt.f32.f16 %f"),
        "an f16 load should widen to f32:\n{ptx}"
    );
}

/// A counted loop whose bounds are 64-bit words prints a 64-bit counter: the
/// lane-local accumulator recipe reads extents as U64, so `for exclusive M`
/// over a shape parameter lowers to a U64-bounded loop, and the printer takes
/// it like the CPU route does.
#[test]
fn a_counted_loop_with_word_bounds_prints_a_64_bit_counter() {
    let mut k = KernelBuilder::new("wide_loop");
    let acc = k.private("acc", ScalarType::F32, Size::lit(4));
    let out = k.buffer("out", ScalarType::F32, Access::Write);
    k.for_range(lit_u64(0), lit_u64(4), Size::lit(1), |k, i| {
        k.store(acc.at(i.clone()), lit_f32(1.0));
    });
    k.store(out.at(thread_x()), acc.load(lit_u32(0)));

    let ptx = print(k).expect("a 64-bit-bounded counted loop prints");
    assert!(ptx.contains("setp.lt.u64"), "64-bit compare:\n{ptx}");
    assert!(ptx.contains("add.u64"), "64-bit increment:\n{ptx}");
    // target: the step is a 32-bit size register, widened before the add
    assert!(ptx.contains("cvt.u64.u32"), "widened step:\n{ptx}");
}
