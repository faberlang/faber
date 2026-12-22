use crate::kir::{MetalModule, MetalPrinter};
use radix_kir::build::expr::{lit_f32, lit_u32};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::printer::Printer;
use radix_kir::{
    Access, Artifact, Determinism, KernelTier, Launch, ScalarType, Size, SpanReason, StageSpan,
    Target,
};

fn sample_matmul2d_program(
    target: &Target,
    tile_m: u16,
    tile_n: u16,
    simdgroups: u8,
    transpose_right: bool,
    out_elem: ScalarType,
    m: u32,
    n: u32,
    k: u32,
) -> radix_kir::Program {
    let mut kb = KernelBuilder::new("gemm.matmul2d");
    let a = kb.buffer("a", ScalarType::F16, Access::Read);
    let b = kb.buffer("b", ScalarType::F16, Access::Read);
    let c = kb.buffer("c", out_elem, Access::Write);
    kb.matmul2d(
        tile_m,
        tile_n,
        simdgroups,
        transpose_right,
        ScalarType::F16,
        ScalarType::F32,
        out_elem,
        a.at(lit_u32(0)),
        b.at(lit_u32(0)),
        c.at(lit_u32(0)),
        lit_u32(m),
        lit_u32(n),
        lit_u32(k),
        lit_u32(0),
        lit_u32(0),
    );
    let mut pb = ProgramBuilder::new("gemm", target, KernelTier::Default);
    pb.determinism(Determinism::Bounded);
    pb.stage(
        kb.finish(),
        Launch::linear(Size::lit(u64::from(simdgroups) * 32), Size::lit(1)),
    );
    pb.span(StageSpan::First {
        reason: SpanReason::Recipe,
    });
    pb.build()
}

#[test]
fn prints_metal4_matmul2d_nt_and_nn_with_conditional_mpp_header() {
    let target = Target::metal4();

    // NT, f32 output, M = 138 regime (32x64, 4 simdgroups)
    let nt = sample_matmul2d_program(&target, 32, 64, 4, true, ScalarType::F32, 138, 2304, 768);
    let printed_nt = MetalPrinter.print(&nt, &target).expect("print NT matmul2d");
    let Artifact::Text(msl_nt) = printed_nt.artifact else {
        panic!("expected text artifact");
    };
    assert!(msl_nt.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"));
    assert!(msl_nt.contains(
        "mpp::tensor_ops::matmul2d<matmul2d_descriptor(32, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>"
    ));
    assert!(msl_nt.contains("tensor<device const half, dextents<int, 2>, tensor_inline>"));
    assert!(msl_nt.contains("tensor<device float, dextents<int, 2>, tensor_inline>"));
    assert!(msl_nt.contains("kir_mm_acc.store(kir_mm_c_tile);"));

    // NN, f16 output, M = 397 regime (64x64, 4 simdgroups)
    let nn = sample_matmul2d_program(&target, 64, 64, 4, false, ScalarType::F16, 397, 2304, 768);
    let printed_nn = MetalPrinter.print(&nn, &target).expect("print NN matmul2d");
    let Artifact::Text(msl_nn) = printed_nn.artifact else {
        panic!("expected text artifact");
    };
    assert!(msl_nn.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"));
    assert!(msl_nn.contains(
        "mpp::tensor_ops::matmul2d<matmul2d_descriptor(64, 64, dynamic_extent, false, false, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>>"
    ));
    assert!(msl_nn.contains("tensor<device half, dextents<int, 2>, tensor_inline>"));
}

#[test]
fn omits_mpp_header_for_non_matmul2d_kernels_and_refuses_pre_metal4() {
    // Plain Metal kernel must NOT include MetalPerformancePrimitives.h.
    let metal = Target::metal();
    let mut kb = KernelBuilder::new("plain");
    let out = kb.buffer("out", ScalarType::F32, Access::Write);
    kb.store(out.at(lit_u32(0)), lit_f32(1.0));
    let mut pb = ProgramBuilder::new("plain", &metal, KernelTier::Default);
    pb.stage(kb.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    let plain_prog = pb.build();

    let mut module = MetalModule::default();
    MetalPrinter
        .print_into(&mut module, &plain_prog, &metal)
        .expect("print plain kernel");
    let plain_msl = module.text_of(0..1);
    assert!(
        !plain_msl.contains("MetalPerformancePrimitives.h"),
        "pre-Metal-4 MSL must omit MetalPerformancePrimitives.h"
    );

    // Printing a Matmul2d program against Target::metal() must fail validation/capability check.
    let bad = sample_matmul2d_program(&metal, 32, 64, 4, true, ScalarType::F32, 65, 128, 64);
    assert!(
        MetalPrinter.print(&bad, &metal).is_err(),
        "Target::metal() must reject Stmt::Matmul2d"
    );
}
