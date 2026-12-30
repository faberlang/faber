//! Index arithmetic stays at the width the recipe states. Integer arithmetic is
//! exact, so the Metal printer (and the LLVM printer, checked in its own
//! crate) computes a sum or product of 32-bit
//! values at 64 bits unless the program says the value is a 32-bit index (a
//! conversion to `u32`, `radix_kir::build::expr::index`). The recipes state
//! it for every index inside their loops, so a memory access in the printed
//! kernels computes its address at 32 bits and widens only the final offset.
//! A product tile's offsets within a matrix and a GEMV row's element offsets
//! are such indexes; the flat base of a batch or row is 64 bits on purpose.
use faber_emit_metal::kir::MetalPrinter;
use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec};
use radix_kir_lower::product::{ProductSpec, RightLayout};

fn product(layout: RightLayout, target: &Target) -> Program {
    let spec = ProductSpec {
        name: "product".into(),
        left: ("a".into(), ScalarType::F32),
        right: ("w".into(), ScalarType::F32),
        output: ("y".into(), ScalarType::F32),
        m: Size::extent("a", 0),
        k: Size::extent("a", 1),
        n: Size::extent("y", 1),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    };
    radix_kir_lower::product::build_tile(&spec, target, KernelTier::Default).unwrap()
}

fn gemv(target: &Target) -> Program {
    let spec = GemvSpec {
        name: "gemv".into(),
        input: ("x".into(), ScalarType::F32),
        width: Size::extent("w0", 1),
        products: vec![GemvProduct {
            weight: ("w0".into(), ScalarType::F32),
            output: ("y0".into(), ScalarType::F32),
            rows: Size::extent("w0", 0),
        }],
        cross_lane: CrossLaneFold::Defined,
        determinism: Determinism::Bounded,
        scaled: None,
    };
    radix_kir_lower::gemv::build(&spec, target, KernelTier::Default).unwrap()
}

/// The lines of `text` that read or write memory (a buffer or a threadgroup
/// array) and compute any part of the address at 64 bits signed.
fn wide_accesses(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|line| (line.contains("b_") || line.contains("sh_")) && line.contains("(long)"))
        .collect()
}

#[test]
fn metal_memory_accesses_compute_their_index_at_32_bits() {
    let target = Target::metal();
    let programs = [
        product(RightLayout::RowMajor, &target),
        product(RightLayout::OutIn, &target),
        gemv(&target),
    ];
    for program in programs {
        validate(&program, &target).unwrap();
        let printed = MetalPrinter.print(&program, &target).unwrap();
        let text = printed.artifact.text().unwrap();
        assert!(
            wide_accesses(text).is_empty(),
            "{}: {:#?}",
            program.stages[0].name().to_owned(),
            wide_accesses(text)
        );
    }
}
