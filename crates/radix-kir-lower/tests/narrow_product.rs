//! Mixed-input products through the real product class builder and printers.
use radix_kir::{Determinism, KernelTier, Param, ScalarType, Size, Target};
use radix_kir_lower::product::{ProductSpec, RightLayout, build_mixed_classes};

fn spec(elem: ScalarType) -> ProductSpec {
    ProductSpec {
        name: "mixed".into(),
        left: ("a".into(), elem),
        right: ("b".into(), elem),
        output: ("c".into(), ScalarType::F32),
        m: Size::lit(32),
        n: Size::lit(16),
        k: Size::lit(32),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    }
}

#[test]
fn narrow_product_metal_and_cuda_use_input_width_without_scratch() {
    for (target, elem) in [
        (Target::metal(), ScalarType::F16),
        (Target::nvptx_sm80(), ScalarType::F16),
        (Target::nvptx_sm80(), ScalarType::Bf16),
    ] {
        for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
            let mut spec = spec(elem);
            spec.layout = layout;
            let programs = build_mixed_classes(&spec, &target, KernelTier::Default).unwrap();
            assert_eq!(programs.len(), 1);
            let program = &programs[0];
            radix_kir::validate(program, &target).unwrap();
            assert!(program.scratch.is_empty());
            let kernel = program.stages[0].kernel().unwrap();
            assert!(kernel.shared.is_empty());
            let buffers: Vec<_> = kernel
                .params
                .iter()
                .filter_map(|p| match p {
                    Param::Buffer { name, elem, .. } => Some((name.as_str(), elem.clone())),
                    _ => None,
                })
                .collect();
            assert_eq!(
                buffers,
                [
                    ("a", elem.into()),
                    ("b", elem.into()),
                    ("c", ScalarType::F32.into())
                ]
            );
        }
    }
}

#[test]
fn narrow_product_falls_back_for_edges_and_determinism() {
    for target in [Target::metal(), Target::nvptx_sm80()] {
        for elem in [ScalarType::F16, ScalarType::Bf16] {
            for deterministic in [false, true] {
                let mut spec = spec(elem);
                if deterministic {
                    spec.determinism = Determinism::Deterministic;
                } else {
                    spec.k = Size::lit(31);
                }
                let programs = build_mixed_classes(&spec, &target, KernelTier::Relaxed).unwrap();
                for program in programs {
                    radix_kir::validate(&program, &target).unwrap();
                }
            }
        }
    }
}

#[test]
fn narrow_product_fallback_computes_half_inputs() {
    use radix_kir_oracle::{Buffer, Memory, run};
    let target = Target::nvptx_sm80();
    let mut product = spec(ScalarType::F16);
    product.m = Size::lit(2);
    product.k = Size::lit(3);
    product.n = Size::lit(4);
    let programs = build_mixed_classes(&product, &target, KernelTier::Default).unwrap();
    let program = programs.last().unwrap();
    let half = |bits: u16, count: usize| bits.to_le_bytes().repeat(count);
    let mut memory = Memory::new()
        .with_buffer("a", Buffer::from_bytes(ScalarType::F16, half(0x3c00, 6)))
        .with_buffer("b", Buffer::from_bytes(ScalarType::F16, half(0x4000, 12)))
        .with_buffer("c", Buffer::zeroed(ScalarType::F32, 8));
    run(program, &mut memory).unwrap();
    for bytes in memory.buffer("c").unwrap().bytes().chunks_exact(4) {
        assert_eq!(f32::from_le_bytes(bytes.try_into().unwrap()), 6.0);
    }
}
