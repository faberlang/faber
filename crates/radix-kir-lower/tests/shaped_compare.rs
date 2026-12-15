//! End-to-end Metal and CUDA KIR lowering and structure validation tests
//! for fused shaped-comparison reductions.

use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};
use radix_kir_lower::shaped_compare::{
    ShapedCompareBroadcast, ShapedCompareOp, ShapedCompareSpec, build,
};

const ALL_OPS: [ShapedCompareOp; 4] = [
    ShapedCompareOp::Below,
    ShapedCompareOp::BelowEq,
    ShapedCompareOp::Above,
    ShapedCompareOp::AboveEq,
];

const ALL_BROADCASTS: [ShapedCompareBroadcast; 3] = [
    ShapedCompareBroadcast::Shapes,
    ShapedCompareBroadcast::ShapeScalar,
    ShapedCompareBroadcast::ScalarShape,
];

fn spec(
    name: &str,
    op: ShapedCompareOp,
    broadcast: ShapedCompareBroadcast,
    elem: ScalarType,
    count: Size,
    extents: Vec<(String, u8)>,
) -> ShapedCompareSpec {
    ShapedCompareSpec {
        name: name.to_owned(),
        op,
        broadcast,
        elem,
        count,
        left: "left".to_owned(),
        right: "right".to_owned(),
        output: "out".to_owned(),
        extents,
        determinism: Determinism::Bounded,
    }
}

#[test]
fn metal_and_cuda_lower_fused_all_reductions_without_mask_buffers() {
    let metal = Target::metal();
    let cuda = Target::nvptx_sm80();

    for op in ALL_OPS {
        for broadcast in ALL_BROADCASTS {
            // Small static count (<= 32) -> subgroup reduction.
            let small = spec(
                "small_f32",
                op,
                broadcast,
                ScalarType::F32,
                Size::lit(16),
                Vec::new(),
            );
            let m_prog = build(&small, &metal, KernelTier::Default).expect("metal small");
            validate(&m_prog, &metal).expect("metal small validates");
            assert!(m_prog.scratch.is_empty());

            let c_prog = build(&small, &cuda, KernelTier::Default).expect("cuda small");
            validate(&c_prog, &cuda).expect("cuda small validates");
            assert!(c_prog.scratch.is_empty());

            // Large static count (> 32) -> workgroup reduction.
            let large = spec(
                "large_f32",
                op,
                broadcast,
                ScalarType::F32,
                Size::lit(256),
                Vec::new(),
            );
            let m_large = build(&large, &metal, KernelTier::Default).expect("metal large");
            validate(&m_large, &metal).expect("metal large validates");
            assert!(m_large.scratch.is_empty());

            let c_large = build(&large, &cuda, KernelTier::Default).expect("cuda large");
            validate(&c_large, &cuda).expect("cuda large validates");
            assert!(c_large.scratch.is_empty());
        }
    }
}

#[test]
fn metal_and_cuda_validate_empty_and_runtime_extent_and_signed_unsigned_and_f64_cuda() {
    let metal = Target::metal();
    let cuda = Target::nvptx_sm80();

    // Empty reduction (count == 0) emits vacuous true identity.
    let empty = spec(
        "empty",
        ShapedCompareOp::Below,
        ShapedCompareBroadcast::Shapes,
        ScalarType::F32,
        Size::lit(0),
        Vec::new(),
    );
    validate(
        &build(&empty, &metal, KernelTier::Default).expect("metal empty"),
        &metal,
    )
    .expect("metal empty validates");
    validate(
        &build(&empty, &cuda, KernelTier::Default).expect("cuda empty"),
        &cuda,
    )
    .expect("cuda empty validates");

    // Runtime-extent 2D shape uses workgroup fold on both Metal and CUDA.
    let runtime = spec(
        "runtime_2d",
        ShapedCompareOp::AboveEq,
        ShapedCompareBroadcast::ShapeScalar,
        ScalarType::I64,
        Size::Mul(
            Box::new(Size::extent("left", 0)),
            Box::new(Size::extent("left", 1)),
        ),
        vec![("left".to_owned(), 0), ("left".to_owned(), 1)],
    );
    validate(
        &build(&runtime, &metal, KernelTier::Default).expect("metal runtime"),
        &metal,
    )
    .expect("metal runtime validates");
    validate(
        &build(&runtime, &cuda, KernelTier::Default).expect("cuda runtime"),
        &cuda,
    )
    .expect("cuda runtime validates");

    // Unsigned u64 and f64 on CUDA.
    let u64_spec = spec(
        "u64_cmp",
        ShapedCompareOp::Above,
        ShapedCompareBroadcast::ScalarShape,
        ScalarType::U64,
        Size::lit(64),
        Vec::new(),
    );
    validate(
        &build(&u64_spec, &cuda, KernelTier::Default).expect("cuda u64"),
        &cuda,
    )
    .expect("cuda u64 validates");

    let f64_spec = spec(
        "f64_cmp",
        ShapedCompareOp::BelowEq,
        ShapedCompareBroadcast::ShapeScalar,
        ScalarType::F64,
        Size::lit(128),
        Vec::new(),
    );
    validate(
        &build(&f64_spec, &cuda, KernelTier::Default).expect("cuda f64"),
        &cuda,
    )
    .expect("cuda f64 validates");
}
