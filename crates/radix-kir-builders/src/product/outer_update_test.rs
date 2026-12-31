use super::*;

fn outer_spec(m: u64, n: u64, layout: RightLayout) -> ProductSpec {
    ProductSpec {
        name: "outer".into(),
        left: ("a".into(), ScalarType::F32),
        right: ("b".into(), ScalarType::F32),
        output: ("y".into(), ScalarType::F32),
        m: Size::lit(m),
        k: Size::lit(1),
        n: Size::lit(n),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    }
}

#[test]
fn literal_rank_one_products_build_outer_update_on_cpu_metal_and_cuda() {
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        for spec in [
            outer_spec(4, 16, RightLayout::RowMajor),
            outer_spec(1, 4, RightLayout::OutIn),
        ] {
            let classes = build_classes(&spec, &target, KernelTier::Default).unwrap();
            assert_eq!(classes.len(), 1);
            assert_eq!(classes[0].name, "outer.outer_update");
            assert_eq!(classes[0].stages.len(), 1);
        }
    }
    let mut bf16 = outer_spec(4, 16, RightLayout::RowMajor);
    bf16.left.1 = ScalarType::Bf16;
    bf16.right.1 = ScalarType::Bf16;
    bf16.output.1 = ScalarType::Bf16;
    assert_eq!(
        build_classes(&bf16, &Target::metal(), KernelTier::Default).unwrap()[0].name,
        "outer.outer_update"
    );
}

#[test]
fn k_one_outer_update_does_not_replace_one_row_classification() {
    let mut spec = outer_spec(1, 16, RightLayout::RowMajor);
    spec.k = Size::lit(4);
    let classes = build_classes(&spec, &Target::metal(), KernelTier::Default).unwrap();
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].name, "outer.one_row");
}

#[test]
fn outer_update_rejects_non_rank_one_spec_when_built_directly() {
    let spec = outer_spec(4, 16, RightLayout::RowMajor);
    let mut ordinary = spec;
    ordinary.k = Size::lit(2);
    assert!(matches!(
        build_outer_update(&ordinary, &Target::cranelift(), KernelTier::Default),
        Err(LowerError::Shape {
            reason: "an outer-update product whose K is not one",
            ..
        })
    ));
}

#[test]
fn outer_update_prints_through_cranelift_without_unsigned_signed_consumer_error() {
    use radix_kir::printer::Printer;
    let target = Target::cranelift();
    let spec = outer_spec(4, 16, RightLayout::RowMajor);
    let classes = build_classes(&spec, &target, KernelTier::Default).unwrap();
    let kir = &classes[0];
    let printed = radix_kir_clif::kir::ClifPrinter
        .print(kir, &target)
        .expect("outer_update must print cleanly through Cranelift KIR");
    for index in 0..printed.stages.len() {
        radix_kir_clif::kir::compile_lane_stage(kir, &target, index)
            .expect("outer_update must compile cleanly through Cranelift KIR");
    }
}
