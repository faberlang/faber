//! Trapping stores: the range check and the fatal arithmetic fault.

use crate::common::lint::lint;
use faber_emit_cuda::PtxPrinter;
use radix_kir::build::expr::{convert, lit_int, thread_x};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::StorePolicy;
use radix_kir::printer::{BindingSource, PrintError, Printer};
use radix_kir::types::AccessWidth;
use radix_kir::{Access, FAULT_FATAL_ARITHMETIC, KernelTier, Launch, ScalarType, Size, Target};

fn store_into(
    cell: ScalarType,
    value: radix_kir::Expr,
    policy: StorePolicy,
) -> Result<String, PrintError> {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("trap");
    let y = kernel.buffer("y", cell, Access::Write);
    kernel.store_with(y.at(thread_x()), value, AccessWidth::W1, policy);
    let mut program = ProgramBuilder::new("trap", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx().print(&program.build(), &target)?;
    let text = printed.artifact.text().unwrap().to_owned();
    lint(&text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    if let Some(dir) = std::env::var_os("KIR_DECIMAL_GPU_DIR") {
        // For `ptxas -arch=sm_80` as the syntax check.
        let name = format!("trap_{}_{}.ptx", cell.name(), policy.name());
        std::fs::write(std::path::Path::new(&dir).join(name), &text).unwrap();
    }
    let stage = &printed.stages[0];
    assert_eq!(
        stage
            .bindings
            .last()
            .map(|b| b.source == BindingSource::FaultRecord),
        Some(policy == StorePolicy::Trapping && text.contains("atom.acquire")),
        "{text}"
    );
    Ok(text)
}

/// A wider value into an `i32` cell: both bounds checked, then the fault.
#[test]
fn a_trapping_store_checks_both_bounds_and_faults() {
    let value = lit_int(ScalarType::I64, -1);
    let text = store_into(ScalarType::I32, value, StorePolicy::Trapping).expect("prints");
    let code = format!(", {FAULT_FATAL_ARITHMETIC};");
    for needle in [
        "setp.lt.s64",
        "-2147483648",
        "setp.gt.s64",
        "2147483647",
        "or.pred",
        "atom.acquire.gpu.global.cas.b64",
        code.as_str(),
        "cvt.u32.u64",
        "st.global.s32",
    ] {
        assert!(text.contains(needle), "{needle}\n{text}");
    }
}

/// A signed value into an unsigned cell of the same width: only the sign.
#[test]
fn a_signed_value_into_an_unsigned_cell_checks_the_sign() {
    let text = store_into(
        ScalarType::U32,
        convert(thread_x(), ScalarType::I32),
        StorePolicy::Trapping,
    )
    .expect("prints");
    assert!(text.contains("setp.lt.s64"), "{text}");
    assert!(!text.contains("setp.gt.s64"), "{text}");
    assert!(text.contains("st.global.u32"), "{text}");
}

/// A value whose whole range fits needs no check and no fault record.
#[test]
fn a_value_that_always_fits_stores_without_a_check() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("fits");
    let y = kernel.buffer("y", ScalarType::I64, Access::Write);
    kernel.store_with(
        y.at(thread_x()),
        convert(thread_x(), ScalarType::I32),
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let mut program = ProgramBuilder::new("fits", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(!text.contains("setp.lt.s64"), "{text}");
    assert!(text.contains("cvt.s64.s32"), "{text}");
}

/// A `u64` value into a narrower cell: only the upper bound.
#[test]
fn a_u64_value_into_a_narrow_cell_checks_the_upper_bound() {
    let text = store_into(
        ScalarType::I32,
        convert(convert(thread_x(), ScalarType::I64), ScalarType::U64),
        StorePolicy::Trapping,
    )
    .expect("prints");
    assert!(text.contains("setp.gt.u64"), "{text}");
}

/// Float and `bf16` trapping stores check finiteness after rounding to the
/// cell's format and take the fatal arithmetic fault when non-finite.
#[test]
fn trapping_float_and_bf16_stores_check_finiteness_and_fault() {
    let f32_val = convert(thread_x(), ScalarType::F32);
    let f64_val = convert(thread_x(), ScalarType::F64);

    let f32_to_f32 = store_into(ScalarType::F32, f32_val.clone(), StorePolicy::Trapping)
        .expect("f32 -> f32 prints");
    assert!(f32_to_f32.contains("testp.finite.f32"), "{f32_to_f32}");
    assert!(f32_to_f32.contains("st.global.f32"), "{f32_to_f32}");

    let f64_to_f64 = store_into(ScalarType::F64, f64_val.clone(), StorePolicy::Trapping)
        .expect("f64 -> f64 prints");
    assert!(f64_to_f64.contains("testp.finite.f64"), "{f64_to_f64}");
    assert!(f64_to_f64.contains("st.global.f64"), "{f64_to_f64}");

    let f32_to_f64 = store_into(ScalarType::F64, f32_val.clone(), StorePolicy::Trapping)
        .expect("f32 -> f64 prints");
    assert!(f32_to_f64.contains("cvt.f64.f32"), "{f32_to_f64}");
    assert!(f32_to_f64.contains("testp.finite.f64"), "{f32_to_f64}");

    let f64_to_f32 =
        store_into(ScalarType::F32, f64_val, StorePolicy::Trapping).expect("f64 -> f32 prints");
    assert!(f64_to_f32.contains("cvt.rn.f32.f64"), "{f64_to_f32}");
    assert!(f64_to_f32.contains("testp.finite.f32"), "{f64_to_f32}");

    let f32_to_bf16 =
        store_into(ScalarType::Bf16, f32_val, StorePolicy::Trapping).expect("f32 -> bf16 prints");
    assert!(f32_to_bf16.contains("cvt.rn.bf16.f32"), "{f32_to_bf16}");
    assert!(f32_to_bf16.contains("0x7f80"), "{f32_to_bf16}");
    assert!(f32_to_bf16.contains("st.global.b16"), "{f32_to_bf16}");
}

#[test]
fn f16_load_plain_store_and_trapping_store_print_ptx() {
    let target = Target::nvptx_sm80();
    let mut kernel = KernelBuilder::new("half_cells");
    let x = kernel.buffer("x", ScalarType::F16, Access::Read);
    let plain = kernel.buffer("plain", ScalarType::F16, Access::Write);
    let trap = kernel.buffer("trap", ScalarType::F16, Access::Write);
    let val = kernel.bind(x.load(thread_x()));
    kernel.store_with(
        plain.at(thread_x()),
        val.clone(),
        AccessWidth::W1,
        StorePolicy::Plain,
    );
    kernel.store_with(
        trap.at(thread_x()),
        val,
        AccessWidth::W1,
        StorePolicy::Trapping,
    );
    let mut program = ProgramBuilder::new("half_cells", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let printed = PtxPrinter::nvptx()
        .print(&program.build(), &target)
        .expect("prints");
    let text = printed.artifact.text().unwrap();
    lint(text).unwrap_or_else(|error| panic!("{error}\n{text}"));
    assert!(text.contains("ld.global.b16"), "{text}");
    assert!(text.contains("cvt.f32.f16"), "{text}");
    assert!(text.contains("cvt.rn.f16.f32"), "{text}");
    assert!(text.contains("0x7c00"), "{text}");
    assert!(text.contains("st.global.b16"), "{text}");
}
