//! Quantized products through KIR: every layout the Metal bodies implement,
//! built, validated, printed for Metal, NVPTX and AMDGCN, run on the
//! independent oracle against an `f64` closed form written from the format
//! reference, and (on hardware, `--ignored`) run on Metal.
#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test arithmetic over small shapes"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use common::quant::{Rng, random_weights};
use radix_kir::ir::{ArithOp, Constant, Expr, Place, Stmt};
use radix_kir::types::AccessWidth;
use radix_kir::{Determinism, KernelTier, Program, ScalarType, Target, validate};
use radix_kir_lower::LowerError;
use radix_kir_lower::quantized::{QuantizedSpec, build};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_mir::abi::PackedStorageLayout as Layout;

const LAYOUTS: [Layout; 7] = [
    Layout::Q8_0,
    Layout::Q5_0,
    Layout::Q4_K,
    Layout::Q5_K,
    Layout::Q6_K,
    Layout::F16,
    Layout::Bf16,
];

/// A shape of `layout`: whole blocks for the block layouts, an odd `K` for the
/// 16-bit ones.
fn shape(layout: Layout) -> (u64, u64, u64) {
    match layout {
        Layout::F16 | Layout::Bf16 => (3, 70, 5),
        Layout::Q8_0 | Layout::Q5_0 => (3, 160, 5),
        _ => (3, 512, 5),
    }
}

fn spec(layout: Layout, (m, k, n): (u64, u64, u64), determinism: Determinism) -> QuantizedSpec {
    QuantizedSpec {
        name: "q".into(),
        layout,
        m,
        k,
        n,
        left: ("x".into(), ScalarType::F32),
        right: "w".into(),
        output: ("y".into(), ScalarType::F32),
        determinism,
    }
}

fn program(layout: Layout, target: &Target) -> Program {
    build(
        &spec(layout, shape(layout), Determinism::Bounded),
        target,
        KernelTier::Default,
    )
    .unwrap_or_else(|e| panic!("{layout:?} on {}: {e}", target.id))
}

/// Inputs and the `f64` closed form: `y[m, n] = sum over k of x[m, k] *
/// w[n, k]`, and the sum of the magnitudes it was computed from.
struct Case {
    memory: Memory,
    closed: Vec<f64>,
    magnitude: Vec<f64>,
}

fn case(layout: Layout, seed: u64) -> Case {
    let (m, k, n) = shape(layout);
    let (m, k, n) = (m as usize, k as usize, n as usize);
    let mut rng = Rng(seed);
    let (bytes, weights) = random_weights(layout, n, k, &mut rng);
    let x: Vec<f32> = (0..m * k).map(|_| rng.unit() * 4.0).collect();
    let mut closed = vec![0.0; m * n];
    let mut magnitude = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            for j in 0..k {
                let term = f64::from(x[row * k + j]) * weights[col * k + j];
                closed[row * n + col] += term;
                magnitude[row * n + col] += term.abs();
            }
        }
    }
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&x))
        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, bytes))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, m * n));
    Case {
        memory,
        closed,
        magnitude,
    }
}

/// Dequantizing a K-quant subtracts two rounded terms, and the old bodies'
/// formula rounds each against the larger one: the bound's magnitude carries
/// this factor, as the row-statistics tests carry theirs.
const SLACK: f64 = 16.0;

fn targets() -> [Target; 3] {
    [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ]
}

#[test]
fn packed_load_alignment_does_not_assume_a_packed_buffer_base() {
    let target = Target::nvptx_sm80();
    for layout in LAYOUTS {
        let p = program(layout, &target);
        let dump = radix_kir::dump::dump(&p);
        assert!(dump.contains("bytes=2, align=1"), "{layout:?}: {dump}");
        if matches!(layout, Layout::Q5_0 | Layout::Q8_0) {
            assert!(dump.contains("bytes=4, align=1"), "{dump}");
        }
        assert!(!dump.contains("bytes=2, align=2"), "{layout:?}: {dump}");
        assert!(!dump.contains("bytes=4, align=2"), "{layout:?}: {dump}");
        assert!(!dump.contains("bytes=4, align=4"), "{layout:?}: {dump}");
        validate(&p, &target).unwrap();
    }
}

#[test]
fn every_layout_validates_and_prints_on_every_gpu_target() {
    for layout in LAYOUTS {
        for target in targets() {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                let p = build(
                    &spec(layout, shape(layout), determinism),
                    &target,
                    KernelTier::Default,
                )
                .unwrap();
                validate(&p, &target)
                    .unwrap_or_else(|e| panic!("{layout:?} on {}: {e:?}", target.id));
                assert!(
                    p.stages[0]
                        .kernel()
                        .unwrap()
                        .params
                        .iter()
                        .any(|param| matches!(
                            param,
                            radix_kir::Param::Buffer {
                                name,
                                elem: radix_kir::ElemType::Packed(_),
                                ..
                            } if name == "w"
                        )),
                    "{layout:?} on {}",
                    target.id
                );
            }
        }
    }
}

#[test]
fn every_layout_validates_and_prints_on_ptx() {
    let target = Target::nvptx_sm80();
    for layout in LAYOUTS {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let p = build(
                &spec(layout, shape(layout), determinism),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            validate(&p, &target).unwrap_or_else(|e| panic!("{layout:?} on {}: {e:?}", target.id));
            assert!(
                p.stages[0]
                    .kernel()
                    .unwrap()
                    .params
                    .iter()
                    .any(|param| matches!(
                        param,
                        radix_kir::Param::Buffer {
                            name,
                            elem: radix_kir::ElemType::Packed(_),
                            ..
                        } if name == "w"
                    )),
                "{layout:?} on NVPTX"
            );
        }
    }
}

#[test]
fn q8_words_preserve_each_signed_byte_across_unaligned_blocks() {
    let target = Target::metal();
    let p = build(
        &spec(Layout::Q8_0, (32, 32, 2), Determinism::Deterministic),
        &target,
        KernelTier::Default,
    )
    .unwrap();
    let mut x = vec![0.0; 32 * 32];
    for i in 0..32 {
        x[i * 32 + i] = 1.0;
    }
    let mut weights = Vec::new();
    for col in 0..2 {
        weights.extend_from_slice(&[0x00, 0x3c]); // half 1.0
        for i in 0..32 {
            weights.push(((i * 37 + col * 113) & 255) as u8);
        }
    }
    let mut memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&x))
        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, weights))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, 64));
    run(&p, &mut memory).unwrap();
    let y = memory.buffer("y").unwrap().f32s();
    for i in 0..32 {
        for col in 0..2 {
            let byte = ((i * 37 + col * 113) & 255) as u8;
            assert_eq!(
                y[i * 2 + col],
                f32::from(byte as i8),
                "row {i}, column {col}"
            );
        }
    }
}

#[test]
fn k_words_decode_every_value_through_the_last_block_byte() {
    let target = Target::metal();
    for layout in [Layout::Q4_K, Layout::Q5_K, Layout::Q6_K] {
        let p = build(
            &spec(layout, (256, 256, 1), Determinism::Deterministic),
            &target,
            KernelTier::Default,
        )
        .unwrap();
        let mut rng = Rng(0x53ab_1921);
        let (weights, reference) = random_weights(layout, 1, 256, &mut rng);
        let mut x = vec![0.0; 256 * 256];
        for i in 0..256 {
            x[i * 256 + i] = 1.0;
        }
        let mut memory = Memory::new()
            .with_buffer("x", Buffer::from_f32(&x))
            .with_buffer("w", Buffer::from_bytes(ScalarType::U8, weights))
            .with_buffer("y", Buffer::zeroed(ScalarType::F32, 256));
        run(&p, &mut memory).unwrap();
        for (i, (&got, &want)) in memory
            .buffer("y")
            .unwrap()
            .f32s()
            .iter()
            .zip(&reference)
            .enumerate()
        {
            assert_eq!(got, want as f32, "{layout:?} value {i}");
        }
    }
}

#[test]
fn k_words_decode_across_superblock_and_column_boundaries() {
    for layout in [Layout::Q4_K, Layout::Q5_K, Layout::Q6_K] {
        let indices = [0, 15, 31, 127, 255, 256, 271, 480, 511];
        let mut rng = Rng(0x91ab_2345);
        let (weights, reference) = random_weights(layout, 2, 512, &mut rng);
        let mut x = vec![0.0; indices.len() * 512];
        for (row, &index) in indices.iter().enumerate() {
            x[row * 512 + index] = 1.0;
        }
        for target in targets() {
            let p = build(
                &spec(
                    layout,
                    (indices.len() as u64, 512, 2),
                    Determinism::Deterministic,
                ),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            let mut memory = Memory::new()
                .with_buffer("x", Buffer::from_f32(&x))
                .with_buffer("w", Buffer::from_bytes(ScalarType::U8, weights.clone()))
                .with_buffer("y", Buffer::zeroed(ScalarType::F32, indices.len() * 2));
            run(&p, &mut memory).unwrap();
            let y = memory.buffer("y").unwrap().f32s();
            for (row, &index) in indices.iter().enumerate() {
                for col in 0..2 {
                    assert_eq!(
                        y[row * 2 + col],
                        reference[col * 512 + index] as f32,
                        "{layout:?} {} row {row} column {col}",
                        target.id
                    );
                }
            }
        }
    }
}

#[test]
fn the_oracle_matches_the_closed_form_of_every_layout() {
    for layout in LAYOUTS {
        for (seed, target) in (1u64..).zip(targets()) {
            let p = program(layout, &target);
            let case = case(layout, 0x9e37_79b9 * seed);
            let (_, k, _) = shape(layout);
            let mut memory = case.memory.clone();
            run(&p, &mut memory).unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            let y = memory.buffer("y").unwrap().f32s();
            for (i, (&got, (&want, &mag))) in y
                .iter()
                .zip(case.closed.iter().zip(&case.magnitude))
                .enumerate()
            {
                assert!(
                    radix_kir_oracle::reduction_within_bound(got, want, k as usize, SLACK * mag),
                    "{layout:?} on {} output {i}: {got} against {want} (magnitude {mag})",
                    target.id
                );
            }
        }
    }
}

#[test]
fn a_deterministic_program_is_launch_independent_on_the_oracle() {
    // The defined order's bits do not depend on how the outputs split: the
    // whole window and a split window give the same bytes.
    let layout = Layout::Q4_K;
    let p = build(
        &spec(layout, shape(layout), Determinism::Deterministic),
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap();
    let case = case(layout, 11);
    let mut whole = case.memory.clone();
    run(&p, &mut whole).unwrap();
    let mut split = case.memory.clone();
    for (first, end) in [(0, 1), (1, 2), (2, 4)] {
        let mut part = split.clone().with_range("outs", first, end);
        run(&p, &mut part).unwrap();
        // Each part wrote only its own workgroups' outputs.
        let part_y = part.buffer("y").unwrap().bytes().to_vec();
        let whole_y = whole.buffer("y").unwrap().bytes();
        for (byte, (&actual, &expected)) in part_y.iter().zip(whole_y).enumerate() {
            let element = byte / 4;
            let column = element % 5;
            let owner = column / 4;
            if first as usize <= owner && owner < end as usize {
                assert_eq!(actual, expected, "window {first}..{end}, byte {byte}");
            } else {
                assert_eq!(actual, 0, "window {first}..{end}, byte {byte}");
            }
        }
        split = case.memory.clone();
    }
}

#[test]
fn layouts_outside_the_bodies_are_refused_by_name() {
    for (layout, named) in [(Layout::MXFP4, "MXFP4"), (Layout::F32, "F32")] {
        let error = build(
            &spec(layout, (2, 64, 2), Determinism::Bounded),
            &Target::metal(),
            KernelTier::Default,
        )
        .unwrap_err();
        assert!(
            matches!(error, LowerError::NotYet { recipe } if recipe.contains(named)),
            "{error}"
        );
    }
    let refuse = |change: &dyn Fn(&mut QuantizedSpec)| {
        let mut s = spec(Layout::Q8_0, (2, 64, 2), Determinism::Bounded);
        change(&mut s);
        build(&s, &Target::metal(), KernelTier::Default).unwrap_err()
    };
    assert!(matches!(refuse(&|s| s.k = 48), LowerError::Shape { .. }));
    assert!(matches!(refuse(&|s| s.m = 0), LowerError::Shape { .. }));
    assert!(matches!(
        refuse(&|s| s.left.1 = ScalarType::I32),
        LowerError::Shape { .. }
    ));
    assert!(matches!(
        refuse(&|s| s.output.1 = ScalarType::F64),
        LowerError::Shape { .. }
    ));
}

#[test]
fn the_program_states_its_launch_and_a_split_over_its_outputs() {
    let p = program(Layout::Q8_0, &Target::metal());
    // 15 outputs, four per 128-lane workgroup of 32-lane subgroups.
    let (workgroup, grid) = p.stages[0]
        .launch
        .eval(&radix_kir::NamedExtents::new())
        .unwrap();
    assert_eq!((workgroup, grid), ([128, 1, 1], [2, 1, 1]));
    assert!(matches!(
        p.stages[0].span,
        radix_kir::StageSpan::SplitWorkgroupsTiled { ref tile, .. } if tile.rows == 4 && tile.columns == 2 && tile.stride_bytes == radix_kir::Size::lit(20)
    ));
    let amd = program(Layout::Q8_0, &Target::amdgcn_gfx942());
    let (_, grid) = amd.stages[0]
        .launch
        .eval(&radix_kir::NamedExtents::new())
        .unwrap();
    // Two outputs per workgroup of 64-lane subgroups.
    assert_eq!(grid, [3, 1, 1]);
    let single = build(
        &spec(Layout::Q8_0, (1, 64, 5), Determinism::Bounded),
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap();
    assert!(matches!(
        single.stages[0].span,
        radix_kir::StageSpan::SplitWorkgroups { .. }
    ));
    assert_eq!(
        single.stages[0]
            .launch
            .eval(&radix_kir::NamedExtents::new())
            .unwrap()
            .1,
        [2, 1, 1]
    );
}

/// The oracle `y` outputs of every layout, as u32 bit patterns, for both
/// determinism values (outer) times the three `targets()` (inner: metal,
/// nvptx, amdgcn), over the fixed inputs of [`golden_case`]. Generated on the
/// base this table was committed on; later commits must leave it unedited and
/// passing: a change to the body's arithmetic, its byte decoding or its
/// element association changes bits and fails here first.
static ORACLE_BITS: [[&[u32]; 6]; 7] = [
    [
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
        &[
            0x483ad99f, 0x4717f9a3, 0xc8a5d61a, 0xc901d4b1, 0xc682a65f, 0x4850d7e7, 0x46531e7c,
            0x4887baac, 0xc9b6c4a3, 0xc6b1f1ec, 0x47f5dad6, 0xc73647a0, 0x4810e503, 0xc82c78cf,
            0xc57e4d57,
        ],
    ],
    [
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
        &[
            0x47755a07, 0x45a63326, 0xc565bc76, 0x46ef0928, 0x46a76353, 0xc621a650, 0x4633bf5b,
            0xc5f2b3d9, 0xc7088e6f, 0x45eaa89b, 0x46a32ff8, 0xc5ddbcaa, 0xc64e8b85, 0x4714e405,
            0x46d0da7e,
        ],
    ],
    [
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
        &[
            0xcb9f3b73, 0x482a2d52, 0x4a7f095b, 0xca9166ba, 0xc9abb9be, 0xcbb5a602, 0x481a039a,
            0xcb225a97, 0xca735903, 0xc9932e19, 0xcb9c5d52, 0x482f73a2, 0xca70e466, 0xca867b2b,
            0xc9a1d145,
        ],
    ],
    [
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
        &[
            0x4b1d3636, 0xca4cf8c0, 0x48e3bec8, 0x49ed0767, 0x49e70cb4, 0x4b1d2884, 0xca6440f0,
            0x494515ad, 0xc8bbd684, 0x4a002b34, 0x4b0dc69e, 0xca590df4, 0x48dd8f56, 0x49d13d8b,
            0x49c6fb11,
        ],
    ],
    [
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
        &[
            0xc8039770, 0x4c056e8a, 0x47c87388, 0x4a5e9026, 0xcae9727e, 0xc7f93b02, 0x4c338a1e,
            0x4807a2d4, 0xc9c0b978, 0xcac38bfe, 0xc8fdb5fe, 0x4c3f5d3a, 0x47bcdfc3, 0x4b0b5e5a,
            0xcae07a2d,
        ],
    ],
    [
        &[
            0x44e576d5, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f7, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
        &[
            0x44e576d5, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f7, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
        &[
            0x44e576d7, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f6, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
        &[
            0x44e576d5, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f7, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
        &[
            0x44e576d5, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f7, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
        &[
            0x44e576d7, 0xc3acf274, 0xc4803f99, 0x44a2411a, 0x413fd880, 0xc4b3c62d, 0xc4c7083c,
            0xc56a59f6, 0xc5216ace, 0x44d66447, 0x454b10f3, 0xc29a3530, 0xc5306c54, 0xc571ec0c,
            0xc4a03a71,
        ],
    ],
    [
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3eb, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252458,
        ],
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3eb, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252458,
        ],
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3ec, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252457,
        ],
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3eb, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252458,
        ],
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3eb, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252458,
        ],
        &[
            0x442849f8, 0x43ee0eb8, 0x43d2b3ec, 0x43c66822, 0x44134de4, 0x4441f3cd, 0x4427a5ae,
            0x445c5321, 0x44037bbb, 0x443e43d6, 0x44429790, 0x44144387, 0x444e0ec2, 0x44114cb9,
            0x44252457,
        ],
    ],
];

/// The fixed inputs the [`ORACLE_BITS`] table was generated from.
fn golden_case(layout: Layout) -> Memory {
    let (m, k, n) = shape(layout);
    let (m, k, n) = (m as usize, k as usize, n as usize);
    let mut rng = Rng(0x9e37_79b9);
    let (bytes, _) = random_weights(layout, n, k, &mut rng);
    let x: Vec<f32> = (0..m * k).map(|_| rng.unit() * 4.0).collect();
    Memory::new()
        .with_buffer("x", Buffer::from_f32(&x))
        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, bytes))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, m * n))
}

#[test]
fn oracle_bits_are_unchanged() {
    for (layout_index, (layout, rows)) in LAYOUTS.iter().zip(ORACLE_BITS.iter()).enumerate() {
        let mut row = 0;
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            for target in targets() {
                let p = build(
                    &spec(*layout, shape(*layout), determinism),
                    &target,
                    KernelTier::Default,
                )
                .unwrap_or_else(|e| panic!("{layout:?} on {}: {e}", target.id));
                let mut memory = golden_case(*layout);
                run(&p, &mut memory)
                    .unwrap_or_else(|e| panic!("{layout:?} {determinism:?} on {}: {e}", target.id));
                let y = memory.buffer("y").unwrap().f32s();
                assert_eq!(y.len(), rows[row].len(), "{layout:?} {determinism:?}");
                for (element, (bits, &expected)) in y
                    .iter()
                    .map(|f| f.to_bits())
                    .zip(rows[row].iter())
                    .enumerate()
                {
                    assert_eq!(
                        bits, expected,
                        "{layout:?} {determinism:?} layout {layout_index} row {row} element {element}: {bits:#010x}"
                    );
                }
                row += 1;
            }
        }
    }
}

/// `PackedLoad` sites by width under `stmts` and everything nested in them.
fn packed_loads(stmts: &[Stmt], widths: &mut [u64; 3]) {
    fn expr(e: &Expr, widths: &mut [u64; 3]) {
        if let Expr::PackedLoad { width, .. } = e {
            widths[match width {
                AccessWidth::W1 => 0,
                AccessWidth::W2 => 1,
                AccessWidth::W4 => 2,
            }] += 1;
        }
        for child in e.children() {
            expr(child, widths);
        }
    }
    fn place(place: &Place, widths: &mut [u64; 3]) {
        expr(place.index(), widths);
    }
    fn block(stmts: &[Stmt], widths: &mut [u64; 3]) {
        for stmt in stmts {
            match stmt {
                Stmt::Let { value, .. } | Stmt::Assign { value, .. } => expr(value, widths),
                Stmt::Store { target, value, .. } => {
                    place(target, widths);
                    expr(value, widths);
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    expr(cond, widths);
                    block(then_block, widths);
                    block(else_block, widths);
                }
                Stmt::For { from, to, body, .. } => {
                    expr(from, widths);
                    expr(to, widths);
                    block(body, widths);
                }
                Stmt::Loop { body } => block(body, widths),
                Stmt::Atomic { target, value, .. } => {
                    place(target, widths);
                    expr(value, widths);
                }
                Stmt::Fold(fold) => expr(&fold.domain.elem, widths),
                Stmt::Scan(scan) => {
                    expr(&scan.domain.elem, widths);
                    place(&scan.output, widths);
                }
                Stmt::FragFill { value, .. } => expr(value, widths),
                Stmt::FragLoad { from, pitch, .. } => {
                    place(from, widths);
                    expr(pitch, widths);
                }
                Stmt::FragStore { to, pitch, .. } => {
                    place(to, widths);
                    expr(pitch, widths);
                }
                _ => {}
            }
        }
    }
    block(stmts, widths);
}

/// Every `ArithOp::Div`/`Rem` whose divisor is a literal power of two, under
/// `expr`.
fn power_of_two_div_rem(e: &Expr, found: &mut Vec<(&'static str, u128)>) {
    if let Expr::Arith(op @ (ArithOp::Div | ArithOp::Rem), _, rhs) = e {
        if let Expr::Const(Constant::Int { value, .. }) = rhs.as_ref() {
            if *value > 1 && value.unsigned_abs().is_power_of_two() {
                found.push((
                    match op {
                        ArithOp::Div => "div",
                        _ => "rem",
                    },
                    value.unsigned_abs(),
                ));
            }
        }
    }
    for child in e.children() {
        power_of_two_div_rem(child, found);
    }
}

fn power_of_two_div_rem_in(stmts: &[Stmt], found: &mut Vec<(&'static str, u128)>) {
    fn exprs_of(stmt: &Stmt) -> Vec<Expr> {
        let mut exprs = Vec::new();
        fn walk(e: &Expr, exprs: &mut Vec<Expr>) {
            exprs.push(e.clone());
            for child in e.children() {
                walk(child, exprs);
            }
        }
        fn places(place: &Place, exprs: &mut Vec<Expr>) {
            walk(place.index(), exprs);
        }
        fn block(stmts: &[Stmt], exprs: &mut Vec<Expr>) {
            for stmt in stmts {
                match stmt {
                    Stmt::Let { value, .. } | Stmt::Assign { value, .. } => walk(value, exprs),
                    Stmt::Store { target, value, .. } => {
                        places(target, exprs);
                        walk(value, exprs);
                    }
                    Stmt::If {
                        cond,
                        then_block,
                        else_block,
                        ..
                    } => {
                        walk(cond, exprs);
                        block(then_block, exprs);
                        block(else_block, exprs);
                    }
                    Stmt::For { from, to, body, .. } => {
                        walk(from, exprs);
                        walk(to, exprs);
                        block(body, exprs);
                    }
                    Stmt::Loop { body } => block(body, exprs),
                    Stmt::Atomic { target, value, .. } => {
                        places(target, exprs);
                        walk(value, exprs);
                    }
                    Stmt::Fold(fold) => walk(&fold.domain.elem, exprs),
                    Stmt::Scan(scan) => {
                        walk(&scan.domain.elem, exprs);
                        places(&scan.output, exprs);
                    }
                    Stmt::FragFill { value, .. } => walk(value, exprs),
                    Stmt::FragLoad { from, pitch, .. } => {
                        places(from, exprs);
                        walk(pitch, exprs);
                    }
                    Stmt::FragStore { to, pitch, .. } => {
                        places(to, exprs);
                        walk(pitch, exprs);
                    }
                    _ => {}
                }
            }
        }
        block(std::slice::from_ref(stmt), &mut exprs);
        exprs
    }
    for stmt in stmts {
        for expr in exprs_of(stmt) {
            power_of_two_div_rem(&expr, found);
        }
    }
}

/// The `For` statement of a quantized program: the reduction loop.
fn reduction_for(program: &Program) -> &Stmt {
    program.stages[0]
        .kernel()
        .expect("kernel stage")
        .body
        .iter()
        .find(|stmt| matches!(stmt, Stmt::For { .. }))
        .expect("a reduction loop")
}

/// Per unit, the body holds one bound site per packed word it reads: the
/// recomputed counts below. Before the binding, repeated subterms were cloned
/// per use site (Q8_0: 128 sites, Q5_0: 96, Q4_K: 320, Q5_K: 352, Q6_K: 320,
/// F16/Bf16: 1); the printed Metal body carries one `kir_packed` call per
/// site, so the same bounds hold there.
#[test]
fn packed_loads_per_unit_are_bounded() {
    const SITES: [(u64, u64, u64); 7] = [
        (0, 1, 8),  // Q8_0: eight value words + d
        (0, 1, 5),  // Q5_0: four value words + d + qh
        (0, 2, 11), // Q4_K: three scale words and eight nibble words
        (0, 2, 19), // Q5_K: Q4_K plus eight high-bit words
        (0, 2, 16), // Q6_K: eight ql and eight qh words, scale pair and d
        (0, 1, 0),  // F16: the value
        (0, 1, 0),  // Bf16: the value
    ];
    for (layout, &(w1, w2, w4)) in LAYOUTS.iter().zip(SITES.iter()) {
        let p = program(*layout, &Target::metal());
        let mut widths = [0u64; 3];
        packed_loads(std::slice::from_ref(reduction_for(&p)), &mut widths);
        assert_eq!(
            (widths[0], widths[1], widths[2]),
            (w1, w2, w4),
            "{layout:?} packed-load sites in the For body"
        );
        let (_, k, n) = shape(*layout);
        for m in [1, 9] {
            let other = build(
                &spec(*layout, (m, k, n), Determinism::Bounded),
                &Target::metal(),
                KernelTier::Default,
            )
            .unwrap();
            let mut other_widths = [0; 3];
            packed_loads(
                std::slice::from_ref(reduction_for(&other)),
                &mut other_widths,
            );
            assert_eq!(
                other_widths, widths,
                "{layout:?} M={m}: decode must be shared across rows"
            );
        }
    }
}

/// A power-of-two division or remainder by a literal in the reduction loop is
/// an unlowered shift or mask: the body states them as `shr`/`bit_and`.
#[test]
fn no_power_of_two_div_or_rem_in_the_for_body() {
    for layout in LAYOUTS {
        let p = program(layout, &Target::metal());
        let mut found = Vec::new();
        power_of_two_div_rem_in(std::slice::from_ref(reduction_for(&p)), &mut found);
        assert!(
            found.is_empty(),
            "{layout:?}: power-of-two div/rem in the For body: {found:?}"
        );
    }
}

/// A `K` whose last in-range reduction index plus the subgroup width passes
/// `u32::MAX` would wrap the `u32` loop counter on the device and the lane
/// would never leave the loop; the builder refuses the extent instead. Only
/// the 16-bit layouts divide `K` by less than the subgroup width, so only
/// they reach the bound.
#[test]
fn a_reduction_index_that_would_wrap_is_refused() {
    let target = Target::metal();
    for layout in [Layout::F16, Layout::Bf16] {
        let mut s = spec(layout, shape(layout), Determinism::Bounded);
        s.k = u64::from(u32::MAX);
        let error = build(&s, &target, KernelTier::Default).unwrap_err();
        assert!(matches!(error, LowerError::Shape { .. }), "{error}");
    }
    // The boundary extent still builds: its last in-range index plus the
    // step is exactly `u32::MAX`, so the loop leaves; one past it wraps.
    let mut s = spec(Layout::F16, shape(Layout::F16), Determinism::Bounded);
    s.k = u64::from(u32::MAX) + 1 - u64::from(target.subgroup_width);
    build(&s, &target, KernelTier::Default)
        .unwrap_or_else(|e| panic!("the boundary extent builds: {e}"));
    s.k += 1;
    let error = build(&s, &target, KernelTier::Default).unwrap_err();
    assert!(matches!(error, LowerError::Shape { .. }), "{error}");
}

/// Baseline oracle bits for the plain path and a partial second four-row tile.
const TILE_ORACLE_BITS: [&[u32]; 24] = [
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[3416210291, 1210723666, 1249839451, 3398526650, 3383474622],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[
        3416210291, 1210723666, 1249839451, 3398526650, 3383474622, 3417679362, 1209664410,
        3408026263, 3396557059, 3381866009, 3416022354, 1211069346, 3396396134, 3397810987,
        3382825285, 3415655458, 1210608152, 3399064336, 3395669365, 3381284120, 3414586984,
        1209123322, 1247142094, 3398885660, 3383466475, 3415460108, 1210982195, 3390672028,
        3397586114, 3382825493, 3416314790, 1211236208, 3397845486, 3397800062, 3383174552,
        3417035664, 1211618709, 3403219354, 3398296957, 3383818580, 3415458354, 1210308042,
        3398577564, 3398858238, 3383329232,
    ],
    &[1155888853, 3282891380, 3296739225, 1151484186, 1094703232],
    &[1155888853, 3282891380, 3296739225, 1151484186, 1094703232],
    &[1155888855, 3282891380, 3296739225, 1151484186, 1094703232],
    &[1155888853, 3282891380, 3296739225, 1151484186, 1094703232],
    &[1155888853, 3282891380, 3296739225, 1151484186, 1094703232],
    &[1155888855, 3282891380, 3296739225, 1151484186, 1094703232],
    &[
        1155888853, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081399, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199952, 3314054014, 3304056329, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274297,
        1164662062, 1151948394, 3301596840, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
    &[
        1155888853, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081399, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199952, 3314054014, 3304056329, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274297,
        1164662062, 1151948394, 3301596840, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
    &[
        1155888855, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081398, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199954, 3314054014, 3304056328, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274295,
        1164662062, 1151948394, 3301596839, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
    &[
        1155888853, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081399, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199952, 3314054014, 3304056329, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274297,
        1164662062, 1151948394, 3301596840, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
    &[
        1155888853, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081399, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199952, 3314054014, 3304056329, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274297,
        1164662062, 1151948394, 3301596840, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
    &[
        1155888855, 3282891380, 3296739225, 1151484186, 1094703232, 3300116013, 3301378108,
        3312081398, 3307301582, 1154901063, 1162547443, 3264886064, 3308285012, 3312577548,
        3298835057, 1162585374, 3291199954, 3314054014, 3304056328, 3301154363, 1163643442,
        3286348346, 3287522560, 3285797449, 1160200470, 1156497840, 3310242667, 3300687908,
        3306825984, 1161949512, 1157890584, 1153539804, 3305205374, 3315749181, 1148274295,
        1164662062, 1151948394, 3301596839, 3299320320, 3302619806, 1170065658, 1153751951,
        3309485273, 3311893964, 1149571987,
    ],
];

#[test]
fn oracle_bits_for_single_and_multiple_tile_rows() {
    for layout in [Layout::Q4_K, Layout::F16] {
        for m in [1, 3, 8, 9] {
            let (_, k, n) = shape(layout);
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                for (target_index, target) in targets().into_iter().enumerate() {
                    let p = build(
                        &spec(layout, (m, k, n), determinism),
                        &target,
                        KernelTier::Default,
                    )
                    .unwrap();
                    let mut rng = Rng(0x9e37_79b9);
                    let (bytes, _) = random_weights(layout, n as usize, k as usize, &mut rng);
                    let x: Vec<f32> = (0..m * k).map(|_| rng.unit() * 4.0).collect();
                    let mut memory = Memory::new()
                        .with_buffer("x", Buffer::from_f32(&x))
                        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, bytes.clone()))
                        .with_buffer("y", Buffer::zeroed(ScalarType::F32, (m * n) as usize));
                    run(&p, &mut memory).unwrap();
                    let actual: Vec<_> = memory
                        .buffer("y")
                        .unwrap()
                        .f32s()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    // Run each activation row through the original M=1 path,
                    // independently of the tiled lowering, with identical weights.
                    let single = build(
                        &spec(layout, (1, k, n), determinism),
                        &target,
                        KernelTier::Default,
                    )
                    .unwrap();
                    let mut baseline = Vec::new();
                    for input_row in x.chunks_exact(k as usize) {
                        let mut single_memory = Memory::new()
                            .with_buffer("x", Buffer::from_f32(input_row))
                            .with_buffer("w", Buffer::from_bytes(ScalarType::U8, bytes.clone()))
                            .with_buffer("y", Buffer::zeroed(ScalarType::F32, n as usize));
                        run(&single, &mut single_memory).unwrap();
                        baseline.extend(
                            single_memory
                                .buffer("y")
                                .unwrap()
                                .f32s()
                                .iter()
                                .map(|v| v.to_bits()),
                        );
                    }
                    assert_eq!(
                        actual, baseline,
                        "{layout:?} M={m} {determinism:?} {}",
                        target.id
                    );
                    let layout_index = usize::from(layout == Layout::F16);
                    let shape_index = usize::from(m != 1);
                    let golden_index = layout_index * 12
                        + shape_index * 6
                        + usize::from(determinism == Determinism::Deterministic) * 3
                        + target_index;
                    assert_eq!(
                        actual,
                        TILE_ORACLE_BITS[golden_index][..(m * n) as usize],
                        "{layout:?} M={m} {determinism:?} {}",
                        target.id
                    );
                }
            }
        }
    }
}

#[test]
fn tiled_windows_cover_only_owned_rows_and_columns() {
    let layout = Layout::Q4_K;
    let (_, k, n) = shape(layout);
    let m = 9;
    let p = build(
        &spec(layout, (m, k, n), Determinism::Deterministic),
        &Target::metal(),
        KernelTier::Default,
    )
    .unwrap();
    let mut rng = Rng(0x9e37_79b9);
    let (bytes, _) = random_weights(layout, n as usize, k as usize, &mut rng);
    let x: Vec<f32> = (0..m * k).map(|_| rng.unit() * 4.0).collect();
    let memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&x))
        .with_buffer("w", Buffer::from_bytes(ScalarType::U8, bytes))
        .with_buffer("y", Buffer::zeroed(ScalarType::F32, (m * n) as usize));
    let mut whole = memory.clone();
    run(&p, &mut whole).unwrap();
    let expected = whole.buffer("y").unwrap().bytes();
    for (first, end) in [(0, 1), (1, 3), (3, 5), (5, 6)] {
        let mut part = memory.clone().with_range("outs", first, end);
        run(&p, &mut part).unwrap();
        for (byte, (&got, &want)) in part
            .buffer("y")
            .unwrap()
            .bytes()
            .iter()
            .zip(expected)
            .enumerate()
        {
            let element = byte / 4;
            let owner = (element / 5 / 4) * 2 + (element % 5 / 4);
            assert_eq!(
                got,
                if (first as usize..end as usize).contains(&owner) {
                    want
                } else {
                    0
                },
                "window {first}..{end}, byte {byte}"
            );
        }
    }
}
