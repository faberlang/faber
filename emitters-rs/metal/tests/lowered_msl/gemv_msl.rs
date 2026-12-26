//! The Metal text of a lowered GEMV: one kernel and one launch (no Split-K
//! buffer, no combine dispatch), a subgroup reduction, sixteen-byte weight
//! and activation loads where they are proven, and the scalar fallback where
//! they are not.

use faber_emit_metal::kir::{MetalModule, MetalPrinter};
use radix_kir::program::StageWork;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Size, Target, validate};
use radix_kir_lower::LowerError;
use radix_kir_lower::gemv::{CrossLaneFold, GemvProduct, GemvSpec, build, build_classes};

/// The scalar product of the `K % 4` tail: one weight and one activation
/// element, read by their address alone.
const SCALAR_TAIL: &str = " * b_x[((ulong)v";

fn metal() -> Target {
    Target::metal()
}

fn msl(program: &Program) -> String {
    validate(program, &metal()).expect("valid Metal KIR");
    let mut module = MetalModule::default();
    MetalPrinter::default()
        .print_into(&mut module, program, &metal())
        .expect("emit MSL");
    module.text()
}

fn spec(
    name: &str,
    width: Size,
    elem: ScalarType,
    cross_lane: CrossLaneFold,
    determinism: Determinism,
) -> GemvSpec {
    GemvSpec {
        name: name.to_owned(),
        input: ("x".to_owned(), elem),
        width,
        products: vec![GemvProduct {
            weight: ("w".to_owned(), elem),
            output: ("out".to_owned(), ScalarType::F32),
            rows: Size::lit(4096),
        }],
        cross_lane,
        determinism,
        scaled: None,
    }
}

fn buffer_names(program: &Program) -> Vec<String> {
    let [stage] = program.stages.as_slice() else {
        panic!("one stage, got {}", program.stages.len());
    };
    let StageWork::Kernel(kernel) = &stage.work else {
        panic!("a kernel stage");
    };
    kernel
        .params
        .iter()
        .filter_map(|param| match param {
            radix_kir::Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_gemv_is_one_kernel_and_one_launch_with_a_subgroup_reduction() {
    for cross_lane in [CrossLaneFold::Defined, CrossLaneFold::Target] {
        let program = build(
            &spec(
                "gemv",
                Size::lit(1024),
                ScalarType::F32,
                cross_lane,
                Determinism::Bounded,
            ),
            &metal(),
            KernelTier::Default,
        )
        .expect("lowers");
        assert_eq!(program.stages.len(), 1, "{cross_lane:?}");
        assert!(program.scratch.is_empty(), "{cross_lane:?}");
        // The kernel binds exactly the vector, the weight and the output
        // (plus the rows window range): no intermediate partials buffer.
        assert_eq!(buffer_names(&program), ["x", "w", "out"], "{cross_lane:?}");
        let text = msl(&program);
        assert_eq!(text.matches("kernel void").count(), 1, "{text}");
        assert!(!text.contains("combine"), "{text}");
        assert!(text.contains("+ kir_sl"), "{text}");
        match cross_lane {
            // The hardware order: one register per lane and `simd_sum`; no
            // threadgroup memory and no barrier.
            CrossLaneFold::Target => {
                assert!(text.contains("simd_sum("), "{text}");
                for decl in [
                    "threadgroup int",
                    "threadgroup uint",
                    "threadgroup float",
                    "threadgroup_barrier",
                ] {
                    assert!(!text.contains(decl), "{decl}: {text}");
                }
                assert!(!text.contains("simd_shuffle_down"), "{text}");
                assert!(!text.contains("simd_broadcast"), "{text}");
            }
            // The defined order: the SIMD group's register shuffles.
            CrossLaneFold::Defined => {
                assert!(text.contains("simd_shuffle_down"), "{text}");
                assert!(!text.contains("simd_sum"), "{text}");
            }
        }
    }
}

#[test]
fn an_eligible_gemv_prints_sixteen_byte_weight_and_activation_loads() {
    for elem in [ScalarType::F32, ScalarType::F16, ScalarType::Bf16] {
        let program = build(
            &spec(
                "gemv",
                Size::lit(1024),
                elem,
                CrossLaneFold::Target,
                Determinism::Bounded,
            ),
            &metal(),
            KernelTier::Default,
        )
        .expect("lowers");
        let text = msl(&program);
        let (packed, weight_prefix, activation_prefix) = match elem {
            ScalarType::F32 => (
                "packed_float4",
                "float4(*(device const packed_float4*)(&b_w[",
                "float4(*(device const packed_float4*)(&b_x[",
            ),
            ScalarType::F16 => (
                "packed_half4",
                "float4(*(device const packed_half4*)(&b_w[",
                "float4(*(device const packed_half4*)(&b_x[",
            ),
            ScalarType::Bf16 => (
                "packed_ushort4",
                "kir_bf16x4_to_f32(ushort4(*(device const packed_ushort4*)(&b_w[",
                "kir_bf16x4_to_f32(ushort4(*(device const packed_ushort4*)(&b_x[",
            ),
            _ => unreachable!(),
        };
        assert!(text.contains(weight_prefix), "{elem}: {text}");
        assert!(text.contains(activation_prefix), "{elem}: {text}");
        assert!(text.contains("dot("), "{elem}: {text}");
        if elem == ScalarType::Bf16 {
            assert!(!text.contains("packed_bfloat4"), "{elem}: {text}");
        }
        // Exactly the weight and the activation load as sixteen-byte
        // vectors, and no scalar tail: every whole block is proven aligned.
        assert_eq!(
            text.matches(&format!("{packed}*)")).count(),
            2,
            "{elem}: {text}"
        );
        assert!(!text.contains(SCALAR_TAIL), "{elem}: {text}");
    }
}

#[test]
fn an_unaligned_width_keeps_the_block_loads_and_adds_a_scalar_tail() {
    for width in [1025u64, 1027] {
        let program = build(
            &spec(
                "gemv",
                Size::lit(width),
                ScalarType::F32,
                CrossLaneFold::Target,
                Determinism::Bounded,
            ),
            &metal(),
            KernelTier::Default,
        )
        .expect("lowers");
        let text = msl(&program);
        assert!(text.contains("packed_float4"), "{width}: {text}");
        // The `K % 4` elements after the whole blocks: scalar products,
        // added by the first lane only.
        assert!(text.contains(SCALAR_TAIL), "{width}: {text}");
    }
    // A width below one block folds nothing and adds every element.
    for width in [2u64, 3] {
        let program = build(
            &spec(
                "gemv",
                Size::lit(width),
                ScalarType::F32,
                CrossLaneFold::Target,
                Determinism::Bounded,
            ),
            &metal(),
            KernelTier::Default,
        )
        .expect("lowers");
        let text = msl(&program);
        assert!(text.contains("simd_sum("), "{width}: {text}");
        // The tail starts at the first element after zero whole blocks.
        assert!(text.contains(SCALAR_TAIL), "{width}: {text}");
    }
}

#[test]
fn an_unproven_vector_access_keeps_the_scalar_fallback() {
    // A deterministic program folds the single products: no `Dot`, no
    // vector load, no hardware-ordered reduction.
    let program = build(
        &spec(
            "gemv",
            Size::lit(1024),
            ScalarType::F32,
            CrossLaneFold::Defined,
            Determinism::Deterministic,
        ),
        &metal(),
        KernelTier::Default,
    )
    .expect("lowers");
    let text = msl(&program);
    assert!(!text.contains("packed_"), "{text}");
    assert!(!text.contains("dot("), "{text}");
    assert!(!text.contains("simd_sum"), "{text}");
    assert!(text.contains("b_w["), "{text}");
    assert!(text.contains("b_x["), "{text}");
    assert_eq!(program.determinism, Determinism::Deterministic);

    // A run-time width selects a class per call: the aligned class carries
    // the `round_down(K, 4) == K` predicate and no tail; the fallback keeps
    // the block loads and the scalar tail.
    let width = Size::Extent {
        buffer: "x".to_owned(),
        axis: 0,
    };
    let classes = build_classes(
        &spec(
            "gemv",
            width,
            ScalarType::F32,
            CrossLaneFold::Target,
            Determinism::Bounded,
        ),
        &metal(),
        KernelTier::Default,
    )
    .expect("lowers");
    assert_eq!(classes.len(), 2);
    assert!(
        classes[0].selection.is_some(),
        "the aligned class is selected"
    );
    assert!(
        classes[1].selection.is_none(),
        "the fallback is unconditional"
    );
    let aligned = msl(&classes[0]);
    let fallback = msl(&classes[1]);
    assert!(!aligned.contains(SCALAR_TAIL), "{aligned}");
    assert!(fallback.contains(SCALAR_TAIL), "{fallback}");
    for text in [&aligned, &fallback] {
        assert!(text.matches("kernel void").count() == 1, "{text}");
        assert!(text.contains("simd_sum("), "{text}");
        assert!(text.contains("packed_float4"), "{text}");
    }
}

#[test]
fn an_ineligible_gemv_is_refused_by_name() {
    let shape = |result: Result<Program, LowerError>, reason: &str| {
        let Err(LowerError::Shape { reason: found, .. }) = result else {
            panic!("expected a shape refusal for {reason}");
        };
        assert_eq!(found, reason);
    };
    let mut no_product = spec(
        "gemv",
        Size::lit(1024),
        ScalarType::F32,
        CrossLaneFold::Target,
        Determinism::Bounded,
    );
    no_product.products.clear();
    shape(
        build(&no_product, &metal(), KernelTier::Default),
        "a gemv with no product",
    );

    let mut shared = spec(
        "gemv",
        Size::lit(1024),
        ScalarType::F32,
        CrossLaneFold::Target,
        Determinism::Bounded,
    );
    shared.products[0].weight.0 = "x".to_owned();
    shape(
        build(&shared, &metal(), KernelTier::Default),
        "a gemv whose operands share a buffer",
    );

    let mut packed = spec(
        "gemv",
        Size::lit(1024),
        ScalarType::F32,
        CrossLaneFold::Target,
        Determinism::Bounded,
    );
    packed.products[0].weight.1 = ScalarType::U8;
    shape(
        build(&packed, &metal(), KernelTier::Default),
        "a gemv operand that is not f32, f16 or bf16",
    );

    // A target whose subgroup width does not split the 128-lane workgroup.
    let mut wide = metal();
    wide.subgroup_width = 48;
    shape(
        build(
            &spec(
                "gemv",
                Size::lit(1024),
                ScalarType::F32,
                CrossLaneFold::Target,
                Determinism::Bounded,
            ),
            &wide,
            KernelTier::Default,
        ),
        "a subgroup width that does not divide the workgroup",
    );
}
