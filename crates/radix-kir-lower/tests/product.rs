//! Matrix products through KIR: build, validate, print for every target and
//! tier, and run against the independent oracle's f64 reference.
//!
//! The oracle refuses matrix fragments by name, so a fragment program is
//! checked in two steps: the same product built for a target with no
//! fragments is a plain `Fma` tile, which the oracle runs; the fragment
//! program runs on physical Metal and is held to the same reduction bound.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; exact compares are intended"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use radix_kir::ir::{Expr, Place, Stmt};
use radix_kir::{
    Determinism, KernelTier, NamedExtents, Program, ScalarType, Size, Target, validate,
};
use radix_kir_lower::product::{
    COLUMN_LANES, ProductSpec, RightLayout, TileCore, TileGeometry, build_classes, build_cpu_row,
    build_tile, tile_core, tile_geometry,
};
use radix_kir_oracle::{Buffer, Memory, run, run_reference};

const F32: ScalarType = ScalarType::F32;
const BF16: ScalarType = ScalarType::Bf16;
const F16: ScalarType = ScalarType::F16;

/// One product case: the spec and the shapes it runs at.
#[derive(Clone)]
struct Case {
    spec: ProductSpec,
    batch: usize,
    right_batch: usize,
    m: usize,
    k: usize,
    n: usize,
    runtime: bool,
}

struct Shape {
    batch: usize,
    right_batch: usize,
    m: usize,
    k: usize,
    n: usize,
}

fn case(
    shape: Shape,
    layout: RightLayout,
    elems: (ScalarType, ScalarType, ScalarType),
    runtime: bool,
) -> Case {
    let Shape {
        batch,
        right_batch,
        m,
        k,
        n,
    } = shape;
    let lit = |v: usize| Size::lit(v as u64);
    let (left_elem, right_elem, out_elem) = elems;
    // A run-time product reads its extents from the operands: rank 2 when
    // unbatched, otherwise the left is `[batch, M, K]` and the right
    // `[right_batch, K, N]`.
    let (sm, sk, sn, sb, srb) = if runtime {
        let ranked = batch > 1;
        let left_axis = |axis: u8| Size::extent("a", axis + u8::from(ranked));
        let right_n = match layout {
            RightLayout::RowMajor => Size::extent("w", u8::from(ranked) + 1),
            RightLayout::OutIn => Size::extent("w", 0),
            RightLayout::Strided { .. } => unreachable!("dynamic strided case"),
        };
        let one = Size::lit(1);
        (
            left_axis(0),
            left_axis(1),
            right_n,
            if ranked {
                Size::extent("a", 0)
            } else {
                one.clone()
            },
            if ranked { Size::extent("w", 0) } else { one },
        )
    } else {
        (lit(m), lit(k), lit(n), lit(batch), lit(right_batch))
    };
    // The host-routine ABI binds the operands' last axes; the case family is
    // rank 2 unbatched and rank 3 with a leading batch axis.
    let gemm_extents = match layout {
        RightLayout::RowMajor => {
            let ranked = batch > 1;
            Some((
                ("a".into(), u8::from(ranked)),
                ("a".into(), u8::from(ranked) + 1),
                ("w".into(), u8::from(ranked) + 1),
            ))
        }
        RightLayout::OutIn | RightLayout::Strided { .. } => None,
    };
    Case {
        spec: ProductSpec {
            name: "product".into(),
            left: ("a".into(), left_elem),
            right: ("w".into(), right_elem),
            output: ("y".into(), out_elem),
            m: sm,
            k: sk,
            n: sn,
            left_batch: sb.clone(),
            batch: sb,
            right_batch: srb,
            layout,
            determinism: Determinism::Bounded,
            gemm_extents,
            scaled: None,
            bias: None,
        },
        batch,
        right_batch,
        m,
        k,
        n,
        runtime,
    }
}

fn shape(batch: usize, right_batch: usize, m: usize, k: usize, n: usize) -> Shape {
    Shape {
        batch,
        right_batch,
        m,
        k,
        n,
    }
}

fn cases() -> Vec<Case> {
    use RightLayout::{OutIn, RowMajor};
    let f = (F32, F32, F32);
    vec![
        // The tile, whole and ragged.
        case(shape(1, 1, 32, 16, 16), RowMajor, f, false),
        case(shape(1, 1, 33, 20, 17), RowMajor, f, false),
        case(shape(1, 1, 5, 7, 3), RowMajor, f, false),
        case(shape(1, 1, 70, 48, 40), RowMajor, f, false),
        case(shape(1, 1, 9, 130, 33), OutIn, f, false),
        case(shape(1, 1, 33, 20, 17), OutIn, f, false),
        // The aligned tile class: tile-multiple extents are whole tiles.
        case(shape(1, 1, 32, 16, 64), OutIn, f, false),
        // The aligned tile class at a partial `M`: the left rows at or past
        // `M` stage zeros, and `K` and `N` divide their tiles.
        case(shape(1, 1, 33, 16, 64), RowMajor, f, false),
        case(shape(1, 1, 33, 16, 64), OutIn, f, false),
        // A run-time `M` that is not a tile multiple: the aligned predicate
        // reads `K` and `N` only, so it holds and the left rows guard.
        case(shape(2, 1, 33, 16, 64), RowMajor, f, true),
        // A bf16 read operand takes the aligned class where the target
        // widens a wide bf16 load (Metal, the CPU row) and the guarded
        // scalar tile where the printer refuses the construct (LLVM). Both
        // read-operand positions, and both together.
        case(shape(1, 1, 32, 16, 64), RowMajor, (BF16, F32, F32), false),
        case(shape(1, 1, 32, 16, 64), RowMajor, (F32, BF16, F32), false),
        case(shape(1, 1, 32, 16, 64), RowMajor, (BF16, BF16, F32), false),
        case(shape(1, 1, 32, 16, 64), RowMajor, (BF16, BF16, BF16), false),
        // An `f16` read operand pairs with `f32` the same way, in either
        // position, and both together.
        case(shape(1, 1, 32, 16, 64), RowMajor, (F16, F32, F32), false),
        case(shape(1, 1, 32, 16, 64), RowMajor, (F32, F16, F32), false),
        case(shape(1, 1, 32, 16, 64), RowMajor, (F16, F16, F32), false),
        // The unaligned tile: a `K % 4` tail over a mixed pair.
        case(shape(1, 1, 33, 20, 17), RowMajor, (F16, F32, F32), false),
        case(shape(1, 1, 33, 20, 17), RowMajor, (F32, F16, F32), false),
        // A run-time bf16 product: the aligned predicate reads `K` and `N`
        // only, so it leads at tile-multiple extents where admitted.
        case(shape(2, 1, 64, 32, 64), RowMajor, (BF16, BF16, F32), true),
        // Run-time extents the aligned class predicate holds at.
        case(shape(2, 1, 64, 32, 64), RowMajor, f, true),
        // Batched, and the grouped-query share.
        case(shape(3, 3, 9, 33, 18), RowMajor, f, false),
        case(shape(6, 2, 5, 24, 20), RowMajor, f, false),
        case(shape(4, 1, 34, 17, 16), RowMajor, f, false),
        // The one-row class carries every batch as the outer grid axis,
        // including the grouped-query share and an out-major right operand.
        case(shape(4, 2, 1, 64, 16), RowMajor, f, false),
        case(shape(3, 1, 1, 33, 7), RowMajor, f, false),
        case(shape(3, 1, 1, 65, 33), OutIn, f, false),
        case(shape(4, 2, 1, 33, 7), RowMajor, f, true),
        // bf16 operands widen exactly; a bf16 output narrows at the store.
        case(shape(1, 1, 33, 20, 17), RowMajor, (BF16, F32, F32), false),
        case(shape(1, 1, 33, 20, 17), RowMajor, (F32, BF16, F32), false),
        case(shape(1, 1, 33, 20, 17), RowMajor, (F32, F32, BF16), false),
        // The one-row class: a GEMV-class body for either layout.
        case(shape(1, 1, 1, 960, 130), RowMajor, f, false),
        case(shape(1, 1, 1, 33, 7), RowMajor, f, false),
        case(shape(1, 1, 1, 130, 33), OutIn, f, false),
        case(shape(1, 1, 1, 64, 40), RowMajor, (F32, BF16, F32), false),
        // Run-time shapes: the one-row class is selected at M = 1.
        case(shape(1, 1, 33, 20, 17), RowMajor, f, true),
        case(shape(1, 1, 1, 20, 17), RowMajor, f, true),
        case(shape(1, 1, 1, 130, 33), OutIn, f, true),
        case(shape(1, 1, 9, 130, 33), OutIn, f, true),
        case(shape(6, 2, 5, 24, 20), RowMajor, f, true),
    ]
}

#[test]
fn cpu_row_binds_the_left_load_outside_inner_group_loops() {
    fn has_left_load(expr: &Expr) -> bool {
        matches!(
            expr,
            Expr::Load {
                from: Place::Buffer { param, .. },
                ..
            } if param == "a"
        ) || expr.children().into_iter().any(has_left_load)
    }

    let spec = case(
        shape(1, 1, 5, 7, 5),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let program = build_cpu_row(&spec.spec, &Target::cranelift(), KernelTier::Default)
        .expect("the CPU-row product builds");
    let kernel = program.stages[0].kernel().expect("kernel stage");
    let k_body = kernel
        .body
        .iter()
        .find_map(|stmt| {
            let Stmt::For { body, .. } = stmt else {
                return None;
            };
            body.iter()
                .any(|stmt| {
                    matches!(
                        stmt,
                        Stmt::For { body, .. }
                            if body.iter().any(|stmt| matches!(
                                stmt,
                                Stmt::Store {
                                    value: Expr::Fma(..),
                                    ..
                                }
                            ))
                    )
                })
                .then_some(body)
        })
        .expect("the K loop contains a four-column group loop");
    assert!(
        k_body.iter().any(|stmt| matches!(
            stmt,
            Stmt::Let {
                value: Expr::Load {
                    from: Place::Buffer { param, .. },
                    ..
                },
                ..
            } if param == "a"
        )),
        "the left load is bound in the K-loop body"
    );
    let group_body = k_body
        .iter()
        .find_map(|stmt| {
            let Stmt::For { body, .. } = stmt else {
                return None;
            };
            body.iter()
                .any(|stmt| {
                    matches!(
                        stmt,
                        Stmt::Store {
                            value: Expr::Fma(..),
                            ..
                        }
                    )
                })
                .then_some(body)
        })
        .expect("the four-column group loop is present");
    let expressions: Vec<&Expr> = group_body
        .iter()
        .flat_map(|stmt| match stmt {
            Stmt::Let { value, .. } | Stmt::Assign { value, .. } => vec![value],
            Stmt::Store { target, value, .. } => vec![target.index(), value],
            _ => Vec::new(),
        })
        .collect();
    assert!(
        !expressions.into_iter().any(has_left_load),
        "the inner group loop reuses the bound left value, not a left-buffer load"
    );
}

fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

fn buffer(values: &[f32], elem: ScalarType) -> Buffer {
    if elem == ScalarType::Bf16 {
        let bits: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        Buffer::from_bytes(ScalarType::Bf16, bits)
    } else if elem == ScalarType::F16 {
        let bits: Vec<u8> = values
            .iter()
            .flat_map(|v| {
                radix_kir::semantics::f32_to_f16(*v, radix_kir::ir::Rounding::NearestEven)
                    .to_le_bytes()
            })
            .collect();
        Buffer::from_bytes(ScalarType::F16, bits)
    } else {
        Buffer::from_f32(values)
    }
}

fn f32s(buffer: &Buffer) -> Vec<f32> {
    if buffer.elem() == ScalarType::Bf16 {
        buffer
            .bytes()
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect()
    } else if buffer.elem() == ScalarType::F16 {
        buffer
            .bytes()
            .chunks_exact(2)
            .map(|c| radix_kir::semantics::half_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    } else {
        buffer.f32s()
    }
}

fn memory(case: &Case) -> Memory {
    let (batch, rb, m, k, n) = (case.batch, case.right_batch, case.m, case.k, case.n);
    let mut memory = Memory::new()
        .with_buffer("a", buffer(&data(3, batch * m * k, 2.0), case.spec.left.1))
        .with_buffer("w", buffer(&data(5, rb * k * n, 2.0), case.spec.right.1))
        .with_buffer("y", Buffer::zeroed(case.spec.output.1, batch * m * n));
    if case.runtime {
        if batch > 1 {
            memory = memory
                .with_extent("a", 0, batch as u64)
                .with_extent("a", 1, m as u64)
                .with_extent("a", 2, k as u64)
                .with_extent("w", 0, rb as u64)
                .with_extent("w", 1, k as u64)
                .with_extent("w", 2, n as u64);
        } else {
            let (w0, w1) = match case.spec.layout {
                RightLayout::RowMajor => (k, n),
                RightLayout::OutIn => (n, k),
                RightLayout::Strided { .. } => unreachable!("strided case uses its backing shape"),
            };
            memory = memory
                .with_extent("a", 0, m as u64)
                .with_extent("a", 1, k as u64)
                .with_extent("w", 0, w0 as u64)
                .with_extent("w", 1, w1 as u64);
        }
    }
    memory
}

/// The per-element bound `sqrt(K) * 2^-24 * sum(|a * w|)` of the dot product.
fn bound(case: &Case, inputs: &Memory, index: usize) -> f64 {
    let (m, k, n) = (case.m, case.k, case.n);
    let a = f32s(inputs.buffer("a").unwrap());
    let w = f32s(inputs.buffer("w").unwrap());
    let share = case.batch / case.right_batch;
    let (b, rest) = (index / (m * n), index % (m * n));
    let (i, j) = (rest / n, rest % n);
    let rb = b / share;
    let sum_abs: f64 = (0..k)
        .map(|p| {
            let wv = match case.spec.layout {
                RightLayout::RowMajor => w[rb * k * n + p * n + j],
                RightLayout::OutIn => w[j * k + p],
                RightLayout::Strided { .. } => unreachable!("strided case has a dense reference"),
            };
            f64::from((a[b * m * k + i * k + p] * wv).abs())
        })
        .sum();
    (k as f64).sqrt() * 2f64.powi(-24) * sum_abs
}

/// A target with no fragments, so the same builder writes the plain `Fma`
/// tile the oracle can run.
fn without_fragments(target: &Target) -> Target {
    let mut target = target.clone();
    target.fragments.clear();
    target
}

/// The extents of `case` as the class predicates read them, bound the way
/// `memory` binds them.
fn extents(case: &Case) -> NamedExtents {
    let (batch, rb, m, k, n) = (case.batch, case.right_batch, case.m, case.k, case.n);
    if batch > 1 {
        NamedExtents::new()
            .with("a", 0, batch as u64)
            .with("a", 1, m as u64)
            .with("a", 2, k as u64)
            .with("w", 0, rb as u64)
            .with("w", 1, k as u64)
            .with("w", 2, n as u64)
    } else {
        let (w0, w1) = match case.spec.layout {
            RightLayout::RowMajor => (k, n),
            RightLayout::OutIn => (n, k),
            RightLayout::Strided { .. } => unreachable!("strided case uses its backing shape"),
        };
        NamedExtents::new()
            .with("a", 0, m as u64)
            .with("a", 1, k as u64)
            .with("w", 0, w0 as u64)
            .with("w", 1, w1 as u64)
    }
}

/// The class of `programs` the extents select: the first whose predicate
/// holds, else the last (the `Always` fallback).
fn selected<'a>(programs: &'a [Program], case: &Case) -> &'a Program {
    let extents = extents(case);
    let index = programs
        .iter()
        .position(|program| {
            program
                .selection
                .as_ref()
                .is_none_or(|selection| selection.eval(&extents).unwrap())
        })
        .unwrap_or(programs.len() - 1);
    &programs[index]
}

const TIERS: [KernelTier; 2] = [KernelTier::Default, KernelTier::Relaxed];

#[test]
fn self_products_share_one_read_binding_and_match_the_oracle() {
    let mut cases = vec![
        // Rectangular Gram products exercise guarded and aligned transposed views.
        case(
            shape(1, 1, 5, 7, 5),
            RightLayout::OutIn,
            (F32, F32, F32),
            false,
        ),
        case(
            shape(1, 1, 32, 16, 32),
            RightLayout::OutIn,
            (F32, F32, F32),
            false,
        ),
        // A nonsymmetric square matrix catches accidental transpose of A ⋅ A.
        case(
            shape(1, 1, 7, 7, 7),
            RightLayout::RowMajor,
            (F32, F32, F32),
            false,
        ),
        // Shared OutIn one-row products must use the deduplicated column body, not GEMV.
        case(
            shape(1, 1, 1, 33, 1),
            RightLayout::OutIn,
            (F32, F32, F32),
            false,
        ),
    ];
    let mut runtime_xxt = case(
        shape(1, 1, 5, 7, 5),
        RightLayout::OutIn,
        (F32, F32, F32),
        true,
    );
    runtime_xxt.spec.m = Size::extent("a", 0);
    runtime_xxt.spec.k = Size::extent("a", 1);
    runtime_xxt.spec.n = Size::extent("a", 0);
    cases.push(runtime_xxt);
    for product in &mut cases {
        product.spec.right.0 = "a".into();
    }

    for product in &cases {
        let values = data(31, product.m * product.k, 1.0);
        let mut inputs = Memory::new()
            .with_buffer("a", Buffer::from_f32(&values))
            .with_buffer(
                "y",
                Buffer::zeroed(F32, product.batch * product.m * product.n),
            );
        if product.runtime {
            inputs =
                inputs
                    .with_extent("a", 0, product.m as u64)
                    .with_extent("a", 1, product.k as u64);
        }
        for (target, metal) in [
            (Target::cranelift(), false),
            (without_fragments(&Target::metal()), true),
        ] {
            for tier in TIERS {
                let programs = build_classes(&product.spec, &target, tier).unwrap();
                let selected = selected(&programs, product);
                validate(selected, &target).unwrap();
                let kernel = selected.stages[0].kernel().unwrap();
                assert_eq!(
                    kernel
                        .params
                        .iter()
                        .filter(|param| matches!(param, radix_kir::Param::Buffer { name, .. } if name == "a"))
                        .count(),
                    1,
                    "{} declares the shared physical read buffer once",
                    selected.name
                );
                if metal {
                    validate(selected, &target).unwrap();
                }
                if product.m == 1 && !selected.name.ends_with(".cpu") {
                    assert!(selected.name.ends_with(".one_row"), "{}", selected.name);
                }
                let mut actual = inputs.clone();
                run(selected, &mut actual)
                    .unwrap_or_else(|error| panic!("{}: {error}", selected.name));
                let mut reference = inputs.clone();
                run_reference(selected, &mut reference).unwrap();
                let expected = reference.reference("y").unwrap();
                let got = actual.buffer("y").unwrap().f32s();
                for (index, (&got, &want)) in got.iter().zip(expected).enumerate() {
                    assert!(
                        (f64::from(got) - want).abs() <= 1e-5 + 1e-5 * want.abs(),
                        "{} y[{index}]: {got} against {want}",
                        selected.name
                    );
                }
            }
        }
    }
}

#[test]
fn self_products_still_refuse_output_aliases_and_mismatched_types() {
    let mut spec = case(
        shape(1, 1, 4, 4, 4),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    )
    .spec;
    spec.right.0 = spec.left.0.clone();
    spec.output.0 = spec.left.0.clone();
    assert!(build_classes(&spec, &Target::metal(), KernelTier::Default).is_err());
    spec.output.0 = "y".into();
    spec.right.0 = "w".into();
    spec.output.0 = spec.left.0.clone();
    assert!(build_classes(&spec, &Target::metal(), KernelTier::Default).is_err());
    spec.output.0 = spec.right.0.clone();
    assert!(build_classes(&spec, &Target::metal(), KernelTier::Default).is_err());
    spec.right.0 = spec.left.0.clone();
    spec.output.0 = "y".into();
    spec.right.1 = BF16;
    let error = build_classes(&spec, &Target::metal(), KernelTier::Default).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("shared product operands with different element types")
    );
}

fn classes(case: &Case, target: &Target, tier: KernelTier) -> Vec<Program> {
    build_classes(&case.spec, target, tier).unwrap_or_else(|e| {
        panic!(
            "{} {tier:?} {}x{}x{}x{}: {e}",
            target.id, case.batch, case.m, case.k, case.n
        )
    })
}

#[test]
fn the_target_table_picks_the_core() {
    let geometry = TileGeometry {
        m: 64,
        n: 64,
        k: 16,
        subgroups: 4,
        fma_lanes: 128,
    };
    let core = |target: &Target, tier| tile_core(target, tier, &geometry).unwrap();
    let shape = |m, n, k| TileCore::Fragment(radix_kir::FragShape { m, n, k });
    assert_eq!(core(&Target::metal(), KernelTier::Default), shape(8, 8, 8));
    assert_eq!(core(&Target::metal(), KernelTier::Relaxed), shape(8, 8, 8));
    // NVIDIA default-tier f32 uses no tensor core; tf32 is relaxed only.
    assert_eq!(
        core(&Target::nvptx_sm80(), KernelTier::Default),
        TileCore::Fma
    );
    assert_eq!(
        core(&Target::nvptx_sm80(), KernelTier::Relaxed),
        shape(16, 8, 8)
    );
    // AMD: MFMA f32 16x16x4, xf32 16x16x8 under relaxed.
    assert_eq!(
        core(&Target::amdgcn_gfx942(), KernelTier::Default),
        shape(16, 16, 4)
    );
    assert_eq!(
        core(&Target::amdgcn_gfx942(), KernelTier::Relaxed),
        shape(16, 16, 8)
    );
    assert_eq!(
        core(&Target::cranelift(), KernelTier::Relaxed),
        TileCore::Fma
    );
}

#[test]
fn an_fma_tile_says_so_in_the_ir_and_a_fragment_tile_uses_fragments() {
    let case = &cases()[1];
    let nvidia = build_tile(&case.spec, &Target::nvptx_sm80(), KernelTier::Default).unwrap();
    let dump = radix_kir::dump::dump(&nvidia);
    assert!(dump.contains("fma"), "{dump}");
    assert!(!dump.contains("tile_mma"), "{dump}");
    let tf32 = build_tile(&case.spec, &Target::nvptx_sm80(), KernelTier::Relaxed).unwrap();
    assert!(radix_kir::dump::dump(&tf32).contains("tile_mma f32 16x8x8"));
    let metal = build_tile(&case.spec, &Target::metal(), KernelTier::Default).unwrap();
    assert!(radix_kir::dump::dump(&metal).contains("tile_mma f32 8x8x8"));
}

#[test]
fn a_deterministic_product_has_no_target_ordered_dot_or_fragment() {
    // Metal has an f32 fragment at the default tier and a native `dot`; a
    // deterministic program may use neither, so the recipes pick the explicit
    // `Fma` tile and the single-product one-row body, and validation passes.
    let metal = Target::metal();
    for case in cases() {
        let mut spec = case.spec.clone();
        spec.determinism = Determinism::Deterministic;
        for tier in [KernelTier::Default, KernelTier::Relaxed] {
            let Ok(programs) = build_classes(&spec, &metal, tier) else {
                continue;
            };
            for program in programs {
                validate(&program, &metal)
                    .unwrap_or_else(|errors| panic!("{} {tier:?}: {errors:?}", program.name));
            }
        }
    }
}

#[test]
fn a_product_with_no_right_batch_or_more_right_batches_than_left_is_refused_by_name() {
    let f = (F32, F32, F32);
    for (batch, right_batch, reason) in [(2, 0, "no right batch"), (2, 3, "more right batches")] {
        let mut spec = case(shape(batch, 1, 5, 7, 3), RightLayout::RowMajor, f, false).spec;
        spec.right_batch = Size::lit(right_batch);
        let error = build_classes(&spec, &Target::metal(), KernelTier::Default).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn a_batched_one_row_product_launches_one_column_tile_per_batch() {
    let case = case(
        shape(4, 2, 1, 64, 16),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let programs = classes(&case, &target, KernelTier::Default);
        assert_eq!(programs.len(), 1, "{}", target.id);
        let program = &programs[0];
        assert!(program.name.ends_with(".one_row"), "{}", program.name);
        validate(program, &target).unwrap();
        assert_eq!(
            program.stages[0].launch.grid[0],
            Size::Mul(
                Box::new(Size::lit(4)),
                Box::new(Size::DivCeil(
                    Box::new(Size::lit(16)),
                    Box::new(Size::lit(u64::from(COLUMN_LANES))),
                )),
            ),
            "{}",
            target.id
        );
    }
}

#[test]
fn every_case_validates_and_prints_on_every_target_and_tier() {
    for case in cases() {
        for tier in TIERS {
            for target in [
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ] {
                for program in classes(&case, &target, tier) {
                    validate(&program, &target).unwrap_or_else(|e| {
                        panic!("{} {tier:?} {}: {e:?}", target.id, program.name)
                    });
                }
            }
        }
    }
}

#[test]
fn the_aligned_tile_class_is_selected_by_extents() {
    let metal = Target::metal();
    // A literal tile-multiple product is the aligned class alone.
    let aligned = case(
        shape(1, 1, 64, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let list = classes(&aligned, &metal, KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile_aligned"), "{}", list[0].name);
    // A literal `M` that is not a tile multiple keeps the aligned class
    // when `K` and `N` divide: the predicate has no `M` term, so the class
    // is alone and unselected.
    let partial = case(
        shape(1, 1, 33, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let list = classes(&partial, &metal, KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile_aligned"), "{}", list[0].name);
    assert!(list[0].selection.is_none());
    // Ragged extents keep the guarded scalar tile alone.
    let ragged = case(
        shape(1, 1, 33, 20, 17),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let list = classes(&ragged, &metal, KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile"), "{}", list[0].name);
    // A run-time product offers both tiles; the predicate selects by extents.
    let runtime = case(
        shape(2, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&runtime, &metal, KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(list[1].name.ends_with(".tile_aligned"), "{}", list[1].name);
    assert!(list[2].name.ends_with(".tile") && list[2].selection.is_none());
    assert!(
        list[1]
            .selection
            .as_ref()
            .unwrap()
            .eval(&extents(&runtime))
            .unwrap()
    );
    // A run-time `M` that is not a tile multiple: the predicate reads only
    // `K` and `N`, so it holds and the aligned class leads.
    let partial_runtime = case(
        shape(2, 1, 33, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&partial_runtime, &metal, KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(list[1].name.ends_with(".tile_aligned"), "{}", list[1].name);
    assert!(
        list[1]
            .selection
            .as_ref()
            .unwrap()
            .eval(&extents(&partial_runtime))
            .unwrap()
    );
    // The same predicate refuses extents that are not tile multiples.
    let ragged_runtime = case(
        shape(2, 1, 33, 20, 17),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&ragged_runtime, &metal, KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(
        !list[1]
            .selection
            .as_ref()
            .unwrap()
            .eval(&extents(&ragged_runtime))
            .unwrap()
    );
    // A bf16 read operand takes the aligned class where the target widens a
    // wide bf16 load: Metal alone offers the class at literal tile-multiple
    // extents, and the run-time predicate leads there too.
    let bf16 = case(
        shape(1, 1, 64, 16, 64),
        RightLayout::RowMajor,
        (BF16, BF16, F32),
        false,
    );
    let list = classes(&bf16, &metal, KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile_aligned"), "{}", list[0].name);
    // Where the printer refuses a wide bf16 load, the guarded scalar tile
    // stays the only class.
    let list = classes(&bf16, &Target::nvptx_sm80(), KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile") && !list[0].name.ends_with("_aligned"));
    let runtime_bf16 = case(
        shape(2, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (BF16, BF16, F32),
        true,
    );
    let list = classes(&runtime_bf16, &metal, KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(list[1].name.ends_with(".tile_aligned"), "{}", list[1].name);
    assert!(
        list[1]
            .selection
            .as_ref()
            .unwrap()
            .eval(&extents(&runtime_bf16))
            .unwrap()
    );
    // AMD's wave64 stacks four subgroups into 256 lanes, and the `16 x 64`
    // right tile has 256 four-element groups, so the aligned class is
    // admitted there too.
    let amd = Target::amdgcn_gfx942();
    let list = classes(&aligned, &amd, KernelTier::Default);
    assert_eq!(list.len(), 1);
    assert!(list[0].name.ends_with(".tile_aligned"), "{}", list[0].name);
}

/// The aligned class stages with whole-group W4 stores into the shared
/// arrays; the right tile is unguarded (the `OutIn` right layout transposes,
/// so its groups store lane by lane) and the left tile's groups are the only
/// guards — one row guard per group, whose else branch stores the group's
/// four zeros one element each. The scalar class stores lane by lane under a
/// guard at every step. Asserted on the IR: the shared-array stores and the
/// ifs that wrap them are the staging; the output stores target buffers and
/// keep their guard in every class.
#[test]
fn the_aligned_class_stages_whole_groups_and_the_scalar_class_does_not() {
    use radix_kir::ir::{Expr, Place, Stmt};
    use radix_kir::types::AccessWidth;

    #[derive(Default)]
    struct Staging {
        wide_loads: usize,
        wide_stores: usize,
        scalar_stores: usize,
        ifs: usize,
        ifs_over_shared: usize,
    }
    fn has_shared_store(block: &[Stmt]) -> bool {
        block.iter().any(|stmt| {
            matches!(
                stmt,
                Stmt::Store {
                    target: Place::Shared { .. },
                    ..
                }
            )
        })
    }
    fn walk(block: &[Stmt], seen: &mut Staging) {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    value: Expr::Load { width, .. },
                    ..
                } if *width != AccessWidth::W1 => seen.wide_loads += 1,
                Stmt::Store { target, width, .. } if matches!(target, Place::Shared { .. }) => {
                    if *width == AccessWidth::W1 {
                        seen.scalar_stores += 1;
                    } else {
                        seen.wide_stores += 1;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    seen.ifs += 1;
                    if has_shared_store(then_block) || has_shared_store(else_block) {
                        seen.ifs_over_shared += 1;
                    }
                    walk(then_block, seen);
                    walk(else_block, seen);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => walk(body, seen),
                _ => {}
            }
        }
    }

    let metal = Target::metal();
    // The Metal fragment workgroup: four 32-lane subgroups, so the staged
    // tiles divide into this many four-element groups per step set.
    let lanes = 128u32;
    let left_groups = (64 * 16 / 4 / lanes) as usize;
    let right_groups = (16 * 64 / 4 / lanes) as usize;
    let row_major = case(
        shape(2, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&row_major, &metal, KernelTier::Default);
    let aligned = &list[1];
    assert!(aligned.name.ends_with(".tile_aligned"), "{}", aligned.name);
    let mut seen = Staging::default();
    walk(
        &aligned.stages[0].kernel().expect("kernel stage").body,
        &mut seen,
    );
    assert!(seen.wide_loads > 0, "the class stages with wide loads");
    assert_eq!(
        seen.wide_stores, seen.wide_loads,
        "one whole-group store per staged group"
    );
    // The prologue and the in-loop prefetch each stage once, so the left
    // tile's row guards appear twice; the prologue's `K > 0` guard and the
    // fragment epilogue's staged-output branch each add one. Each row guard's
    // else branch stores four zeros.
    assert_eq!(seen.ifs_over_shared, 2 * left_groups + 2);
    assert_eq!(seen.scalar_stores, 8 * left_groups);
    let scalar = &list[2];
    assert!(scalar.name.ends_with(".tile") && scalar.selection.is_none());
    let mut seen = Staging::default();
    walk(
        &scalar.stages[0].kernel().expect("kernel stage").body,
        &mut seen,
    );
    assert_eq!(seen.wide_stores, 0);
    assert_eq!(seen.wide_loads, 0);
    assert!(seen.scalar_stores > 0);
    assert!(seen.ifs_over_shared > 0, "every step is guarded");
    // `OutIn` transposes: a staged group's lanes land `B_PITCH` apart, so
    // the right tile's stores stay scalar while its loads stay wide, and
    // its groups take no row guard (`K` and `N` divide their tiles).
    let out_in = case(
        shape(2, 1, 64, 32, 64),
        RightLayout::OutIn,
        (F32, F32, F32),
        true,
    );
    let list = classes(&out_in, &metal, KernelTier::Default);
    let aligned = &list[1];
    assert!(aligned.name.ends_with(".tile_aligned"), "{}", aligned.name);
    let mut seen = Staging::default();
    walk(
        &aligned.stages[0].kernel().expect("kernel stage").body,
        &mut seen,
    );
    assert_eq!(seen.wide_loads, 2 * (left_groups + right_groups));
    assert_eq!(
        seen.wide_stores,
        2 * left_groups,
        "only the left tile's groups store whole"
    );
    assert_eq!(
        seen.scalar_stores,
        8 * (left_groups + right_groups),
        "the row guards' zeros plus the transposed right tile"
    );
    assert_eq!(seen.ifs_over_shared, 2 * left_groups + 2);
    // A literal partial `M` keeps the same shape: an unselected class whose
    // left rows are guarded.
    let partial = case(
        shape(1, 1, 33, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let list = classes(&partial, &metal, KernelTier::Default);
    let aligned = &list[0];
    assert!(aligned.name.ends_with(".tile_aligned"), "{}", aligned.name);
    let mut seen = Staging::default();
    walk(
        &aligned.stages[0].kernel().expect("kernel stage").body,
        &mut seen,
    );
    assert_eq!(seen.ifs_over_shared, 2 * left_groups + 2);
    assert_eq!(seen.scalar_stores, 8 * left_groups);
    assert_eq!(seen.wide_stores, seen.wide_loads);
}

/// The aligned class states each staged group's own alignment: 16 bytes of
/// `f32`, 8 bytes of `bf16`, on the four-wide load of every staged group.
#[test]
fn the_aligned_class_states_the_operand_group_alignment() {
    use radix_kir::ir::{Expr, Stmt};
    use radix_kir::param::AlignFact;
    use radix_kir::types::AccessWidth;

    fn wide_load_aligns(block: &[Stmt], aligns: &mut Vec<AlignFact>) {
        for stmt in block {
            match stmt {
                Stmt::Let {
                    value:
                        Expr::Load {
                            width: AccessWidth::W4,
                            align,
                            ..
                        },
                    ..
                } => aligns.push(*align),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    wide_load_aligns(then_block, aligns);
                    wide_load_aligns(else_block, aligns);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => wide_load_aligns(body, aligns),
                _ => {}
            }
        }
    }

    let metal = Target::metal();
    let f32_case = case(
        shape(1, 1, 64, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let list = classes(&f32_case, &metal, KernelTier::Default);
    let mut aligns = Vec::new();
    wide_load_aligns(
        &list[0].stages[0].kernel().expect("kernel stage").body,
        &mut aligns,
    );
    assert!(!aligns.is_empty(), "the f32 class stages with wide loads");
    assert!(aligns.iter().all(|align| *align == AlignFact::Bytes(16)));

    let bf16_case = case(
        shape(1, 1, 64, 16, 64),
        RightLayout::RowMajor,
        (BF16, BF16, F32),
        false,
    );
    let list = classes(&bf16_case, &metal, KernelTier::Default);
    let mut aligns = Vec::new();
    wide_load_aligns(
        &list[0].stages[0].kernel().expect("kernel stage").body,
        &mut aligns,
    );
    assert!(!aligns.is_empty(), "the bf16 class stages with wide loads");
    assert!(aligns.iter().all(|align| *align == AlignFact::Bytes(8)));
}

/// The aligned class states the proven alignment of each whole-group arena
/// store it writes: the group's four-element offsets and the padded pitch
/// make the effective destination 16 bytes aligned. The accumulator (a
/// private array whose declaration states element alignment) and the output
/// (runtime row pitch `n`) keep element alignment.
#[test]
fn the_aligned_class_states_the_proven_arena_store_alignment() {
    use radix_kir::ir::MemorySpace;
    use radix_kir::types::AccessWidth;

    fn wide_stores(block: &[Stmt], out: &mut Vec<(Place, radix_kir::AlignFact)>) {
        for stmt in block {
            match stmt {
                Stmt::Store {
                    target,
                    width: AccessWidth::W4,
                    align,
                    ..
                } => out.push((target.clone(), *align)),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    wide_stores(then_block, out);
                    wide_stores(else_block, out);
                }
                Stmt::For { body, .. } | Stmt::Loop { body } => wide_stores(body, out),
                _ => {}
            }
        }
    }

    let metal = Target::metal();
    let mut staged = 0;
    for m in [32, 33, 64] {
        let case = case(
            shape(1, 1, m, 16, 64),
            RightLayout::RowMajor,
            (F32, F32, F32),
            false,
        );
        for program in classes(&case, &metal, KernelTier::Default) {
            let mut stores = Vec::new();
            wide_stores(
                &program.stages[0].kernel().expect("kernel stage").body,
                &mut stores,
            );
            for (place, align) in stores {
                if place.space() == MemorySpace::Shared {
                    staged += 1;
                    assert_eq!(
                        align,
                        radix_kir::AlignFact::Bytes(16),
                        "a shared whole-group store without its proven alignment"
                    );
                } else {
                    assert_eq!(
                        align,
                        radix_kir::AlignFact::Element,
                        "a four-wide store into {:?} claims alignment it does not prove",
                        place.space()
                    );
                }
            }
        }
    }
    assert!(staged > 0, "no aligned class staged a whole group");
}

/// The bf16 aligned class on the fragment-free Metal row: whole tiles and
/// row-guarded partial `M` alike, the oracle runs the wide-staged body
/// within the f64 bound of its reference.
#[test]
fn bf16_aligned_oracle_on_metal_without_fragments() {
    for layout in [RightLayout::RowMajor, RightLayout::OutIn] {
        for m in [32, 33, 64] {
            let case = case(shape(1, 1, m, 16, 64), layout, (BF16, BF16, F32), false);
            let target = without_fragments(&Target::metal());
            let programs = classes(&case, &target, KernelTier::Default);
            assert_eq!(programs.len(), 1, "{layout:?} m={m}");
            let program = &programs[0];
            assert!(
                program.name.ends_with(".tile_aligned"),
                "{layout:?} m={m}: {}",
                program.name
            );
            let inputs = memory(&case);
            let mut exact = inputs.clone();
            run(program, &mut exact).unwrap_or_else(|e| panic!("{}: {e}", program.name));
            let mut reference = inputs.clone();
            run_reference(program, &mut reference).unwrap();
            let want = reference.reference("y").unwrap();
            let got = f32s(exact.buffer("y").unwrap());
            for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (f64::from(g) - w).abs() <= bound(&case, &inputs, index) + 1e-12,
                    "{layout:?} m={m} y[{index}]: {g} against {w}"
                );
            }
        }
    }
}

#[test]
fn cpu_accelerate_routine_is_first_unless_a_shape_guard_fails() {
    let mut target = Target::cranelift();
    target.routines = radix_kir::target::accelerate_routines();
    let mut candidate = case(
        shape(1, 1, 17, 33, 65),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    let fallback = classes(&candidate, &target, KernelTier::Default);
    assert!(
        !fallback.last().unwrap().stages[0]
            .kernel()
            .unwrap()
            .faults()
    );
    assert!(fallback[0].name.ends_with(".routine_gemm"));

    let mut excluded = Vec::new();
    let mut deterministic = candidate.clone();
    deterministic.spec.determinism = Determinism::Deterministic;
    excluded.push(deterministic);
    excluded.push(case(
        shape(1, 1, 17, 33, 65),
        RightLayout::OutIn,
        (F32, F32, F32),
        false,
    ));
    excluded.push(case(
        shape(1, 1, 17, 33, 65),
        RightLayout::RowMajor,
        (BF16, F32, F32),
        false,
    ));
    excluded.push(case(
        shape(2, 2, 17, 33, 65),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    ));
    for excluded_case in excluded {
        let built = classes(&excluded_case, &target, KernelTier::Default);
        assert!(
            built
                .iter()
                .all(|program| !program.name.ends_with(".routine_gemm"))
        );
    }
    let empty = Target::cranelift();
    assert!(
        classes(&candidate, &empty, KernelTier::Default)
            .iter()
            .all(|program| !program.name.ends_with(".routine_gemm"))
    );
    target.routines[0].min_work = 1_000_000;
    candidate.spec.determinism = Determinism::Bounded;
    assert!(
        classes(&candidate, &target, KernelTier::Default)
            .iter()
            .all(|program| !program.name.ends_with(".routine_gemm"))
    );
}

#[test]
fn class_lists_end_in_always_and_one_row_selects_at_m_equal_one() {
    let runtime = case(
        shape(1, 1, 9, 20, 17),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&runtime, &Target::metal(), KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(list[0].name.ends_with(".one_row") && list[0].selection.is_some());
    assert!(list[1].name.ends_with(".tile_aligned") && list[1].selection.is_some());
    assert!(list[2].name.ends_with(".tile") && list[2].selection.is_none());
    let literal = case(
        shape(1, 1, 9, 20, 17),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    assert_eq!(
        classes(&literal, &Target::metal(), KernelTier::Default).len(),
        1
    );
    // A run-time row in a batched product still offers the one-row class.
    let batched = case(
        shape(4, 2, 1, 33, 7),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    let list = classes(&batched, &Target::metal(), KernelTier::Default);
    assert_eq!(list.len(), 3);
    assert!(list[0].name.ends_with(".one_row") && list[0].selection.is_some());
    assert!(list[1].name.ends_with(".tile_aligned") && list[1].selection.is_some());
    assert!(list[2].name.ends_with(".tile") && list[2].selection.is_none());
}

/// Run `case`'s selected class against the f64 reference within its bound.
fn assert_case_within_bound(case: &Case, expect_aligned: bool) {
    let target = Target::nvptx_sm80();
    let inputs = memory(case);
    let programs = classes(case, &target, KernelTier::Default);
    // A run-time class list selects the class its extents pick: the
    // one-row body at M = 1, the aligned tile at tile-multiple extents,
    // else the guarded scalar tile.
    let program = selected(&programs, case);
    if expect_aligned {
        assert!(
            program.name.ends_with(".tile_aligned"),
            "partial-M case selected {}",
            program.name
        );
    }
    let mut exact = inputs.clone();
    run(program, &mut exact).unwrap_or_else(|e| panic!("{}: {e}", program.name));
    let mut reference = inputs.clone();
    run_reference(program, &mut reference).unwrap();
    let want = reference.reference("y").unwrap();
    let got = f32s(exact.buffer("y").unwrap());
    assert_eq!(got.len(), want.len());
    for (index, (&g, &w)) in got.iter().zip(want).enumerate() {
        let narrow = case.spec.output.1 == BF16;
        let slack = if narrow { w.abs() * 2f64.powi(-8) } else { 0.0 };
        assert!(
            (f64::from(g) - w).abs() <= bound(case, &inputs, index) + slack + 1e-12,
            "{} {}x{}x{}x{} y[{index}]: {g} against {w}",
            program.name,
            case.batch,
            case.m,
            case.k,
            case.n
        );
    }
}

/// The oracle runs every case's selected class within the bound of its f64
/// reference.
#[test]
fn the_oracle_runs_every_case_within_the_bound() {
    for case in cases() {
        assert_case_within_bound(&case, false);
    }
}

#[test]
fn partial_m_oracle_literal_row_major() {
    let case = case(
        shape(1, 1, 33, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    assert_case_within_bound(&case, true);
}

#[test]
fn partial_m_oracle_literal_out_in() {
    let case = case(
        shape(1, 1, 33, 16, 64),
        RightLayout::OutIn,
        (F32, F32, F32),
        false,
    );
    assert_case_within_bound(&case, true);
}

#[test]
fn partial_m_oracle_runtime_batched_row_major() {
    let case = case(
        shape(2, 1, 33, 16, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        true,
    );
    assert_case_within_bound(&case, true);
}

/// Every K-slice body has exactly one workgroup barrier: the slice it
/// computes and the slice it prefetches share it.
#[test]
fn the_tile_stages_ping_pong_with_one_barrier_per_slice() {
    let case = case(
        shape(1, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let program = build_tile(&case.spec, &target, KernelTier::Default).unwrap();
        let body = &program.stages[0].kernel().expect("kernel stage").body;
        let k_loop = body
            .iter()
            .find_map(|stmt| match stmt {
                Stmt::For { body, .. } if body.iter().any(|s| matches!(s, Stmt::Barrier)) => {
                    Some(body)
                }
                _ => None,
            })
            .expect("the tile has a K-slice loop");
        let barriers = k_loop
            .iter()
            .filter(|stmt| matches!(stmt, Stmt::Barrier))
            .count();
        assert_eq!(barriers, 1, "{}: one barrier per K slice", target.id);
        assert!(
            k_loop.iter().any(|stmt| matches!(stmt, Stmt::If { .. })),
            "{}: the next slice is prefetched in the loop",
            target.id
        );
    }
}

/// One K-loop statement's own read of the staged arena.
fn reads_arena(stmt: &Stmt) -> bool {
    let shared = |place: &Place| matches!(place, Place::Shared { array, .. } if array == "arena");
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => {
            matches!(value, Expr::Load { from, .. } if shared(from))
                || value
                    .children()
                    .into_iter()
                    .any(|expr| matches!(expr, Expr::Load { from, .. } if shared(from)))
        }
        Stmt::FragLoad { from, .. } => shared(from),
        _ => false,
    }
}

/// Whether an expression loads either global operand.
fn operand_load(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Load {
            from: Place::Buffer { param, .. },
            ..
        } if param == "a" || param == "w"
    ) || expr.children().into_iter().any(operand_load)
}

/// Whether a block reads either global operand at any depth.
fn reads_operand(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::Store { value, .. } => {
            operand_load(value)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => reads_operand(then_block) || reads_operand(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => reads_operand(body),
        _ => false,
    })
}

/// Whether a block loads a global operand outside any guard (`If`, `For` or
/// `Loop`): such a load runs on every lane.
fn unguarded_operand_load(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } | Stmt::Store { value, .. } => {
            operand_load(value)
        }
        _ => false,
    })
}

/// The next slice is staged before the current one is multiplied: the K
/// loop's prefetch reads the global operands ahead of the loop's first read
/// of the staged arena, so the loads overlap the multiplies.
#[test]
fn the_tile_prefetches_the_next_slice_ahead_of_the_compute() {
    let case = case(
        shape(1, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [Target::metal(), Target::nvptx_sm80(), Target::wgsl()] {
        let program = build_tile(&case.spec, &target, KernelTier::Default).unwrap();
        let body = &program.stages[0].kernel().expect("kernel stage").body;
        let k_loop = body
            .iter()
            .find_map(|stmt| match stmt {
                Stmt::For { body, .. } if body.iter().any(|s| matches!(s, Stmt::Barrier)) => {
                    Some(body)
                }
                _ => None,
            })
            .expect("the tile has a K-slice loop");
        let prefetch = k_loop
            .iter()
            .position(
                |stmt| matches!(stmt, Stmt::If { then_block, .. } if reads_operand(then_block)),
            )
            .unwrap_or_else(|| panic!("{}: the next slice is staged in the loop", target.id));
        let compute = k_loop
            .iter()
            .position(reads_arena)
            .unwrap_or_else(|| panic!("{}: the loop computes from the staged arena", target.id));
        assert!(
            prefetch < compute,
            "{}: the prefetch at {prefetch} must precede the compute at {compute}",
            target.id
        );
    }
}

/// An empty `K` is a tile multiple, so it selects the aligned class, which
/// has no slice to stage: the prologue stages only when `K > 0`, so a zero-K
/// product loads neither operand and stores zeros.
#[test]
fn the_aligned_tile_stages_nothing_when_k_is_zero() {
    let case = case(
        shape(1, 1, 64, 0, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [Target::metal(), Target::nvptx_sm80(), Target::wgsl()] {
        let programs = classes(&case, &target, KernelTier::Default);
        let aligned = programs
            .iter()
            .find(|program| program.name.ends_with(".tile_aligned"))
            .unwrap_or_else(|| panic!("{}: zero K takes the aligned class", target.id));
        validate(aligned, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
        let body = &aligned.stages[0].kernel().expect("kernel stage").body;
        let loop_at = body
            .iter()
            .position(|stmt| matches!(stmt, Stmt::For { .. }))
            .expect("the tile has a K-slice loop");
        let prologue = &body[..loop_at];
        assert!(
            prologue.iter().any(|stmt| matches!(stmt, Stmt::If { .. })),
            "{}: the prologue guards its staging on K > 0",
            target.id
        );
        assert!(
            !unguarded_operand_load(prologue),
            "{}: the zero-K prologue loads no operand",
            target.id
        );
    }
}

/// The tile stages all four ping-pong buffers in one shared arena and never
/// allocates a separate output staging array.
#[test]
fn the_tile_uses_one_arena_and_no_separate_output_stage() {
    let case = case(
        shape(1, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let (_, geometry, _) = tile_geometry(&case.spec, &target, KernelTier::Default).unwrap();
        let program = build_tile(&case.spec, &target, KernelTier::Default).unwrap();
        let kernel = program.stages[0].kernel().expect("kernel stage");
        assert_eq!(kernel.shared.len(), 1, "{}: one shared arena", target.id);
        assert_eq!(kernel.shared[0].name, "arena", "{}", target.id);
        assert!(
            kernel.shared.iter().all(|array| array.name != "stage_out"),
            "{}: no separate output staging array",
            target.id
        );
        assert_eq!(
            kernel.shared[0].len.literal().ok().flatten(),
            Some(u64::from(geometry.arena_len())),
            "{}: the arena holds both ping-pong operand buffers",
            target.id
        );
    }
}

/// Each target's chosen geometry fits its shared memory and workgroup, and
/// the built tile validates against that row.
#[test]
fn tile_geometry_fits_every_target() {
    let case = case(
        shape(1, 1, 64, 32, 64),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::wgsl(),
    ] {
        for tier in [KernelTier::Default, KernelTier::Relaxed] {
            let (core, geometry, lanes) =
                tile_geometry(&case.spec, &target, tier).unwrap_or_else(|e| {
                    panic!("{} {tier:?}: {e}", target.id);
                });
            assert!(
                geometry.shared_bytes() <= target.shared_bytes,
                "{} {tier:?}: {} shared bytes over {}",
                target.id,
                geometry.shared_bytes(),
                target.shared_bytes
            );
            assert!(
                lanes <= target.max_workgroup,
                "{} {tier:?}: {lanes} lanes over {}",
                target.id,
                target.max_workgroup
            );
            assert_eq!(lanes, geometry.lanes(core, &target));
            let program = build_tile(&case.spec, &target, tier).unwrap();
            validate(&program, &target).unwrap_or_else(|e| {
                panic!("{} {tier:?}: {e:?}", target.id);
            });
            if target.id == Target::wgsl().id {
                assert_eq!(geometry.m, 32, "WGSL takes the smaller tile");
                assert_eq!(geometry.n, 32, "WGSL takes the smaller tile");
            } else {
                assert_eq!(geometry.m, 64, "{} takes the large tile", target.id);
                assert_eq!(geometry.n, 64, "{} takes the large tile", target.id);
            }
        }
    }
}

/// Runtime-shaped `[M, K] * [K] -> [M]` products lower through the direct GEMV
/// classes: `K % 4 == 0` selects `.gemv_aligned` (vector-aligned loads, no tail
/// loop) while ragged widths select `.gemv`, and every shape (including `M = 0`,
/// `M = 1`, `K = 0`, `K < 4`, ragged and aligned) matches the oracle's f64
/// reference and prints cleanly for Metal and LLVM.
#[test]
fn runtime_direct_gemv_selects_aligned_or_fallback_and_matches_oracle() {
    let base = ProductSpec {
        name: "gemv_rt".into(),
        left: ("a".into(), F32),
        right: ("w".into(), F32),
        output: ("y".into(), F32),
        m: Size::extent("a", 0),
        k: Size::extent("a", 1),
        n: Size::lit(1),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        layout: RightLayout::RowMajor,
        determinism: Determinism::Bounded,
        gemm_extents: None,
        scaled: None,
        bias: None,
    };

    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
        Target::cranelift(),
    ] {
        let programs = build_classes(&base, &target, KernelTier::Default)
            .unwrap_or_else(|error| panic!("{}: {error}", target.id));
        assert_eq!(programs.len(), 2, "{}", target.id);
        for program in &programs {
            validate(program, &target)
                .unwrap_or_else(|error| panic!("{} {}: {error:?}", target.id, program.name));
        }
    }

    let metal = Target::metal();
    let programs = build_classes(&base, &metal, KernelTier::Default).unwrap();
    for (m, k, expect_aligned) in [
        (0usize, 16usize, true),
        (5, 0, true),
        (1, 33, false),
        (5, 3, false),
        (33, 407, false),
        (33, 128, true),
    ] {
        let extents = NamedExtents::new()
            .with("a", 0, m as u64)
            .with("a", 1, k as u64);
        let picked = programs
            .iter()
            .position(|program| {
                program
                    .selection
                    .as_ref()
                    .is_none_or(|selection| selection.eval(&extents).unwrap())
            })
            .expect("a GEMV class admits every runtime shape");
        let chosen = &programs[picked];
        assert_eq!(
            chosen.name.ends_with(".gemv_aligned"),
            expect_aligned,
            "m={m} k={k}: got {}",
            chosen.name
        );

        let a_vals = data(13 + m as u64, m * k, 1.0);
        let w_vals = data(29 + k as u64, k, 1.0);
        let mut memory = Memory::new()
            .with_buffer("a", Buffer::from_f32(&a_vals))
            .with_buffer("w", Buffer::from_f32(&w_vals))
            .with_buffer("y", Buffer::zeroed(F32, m))
            .with_extent("a", 0, m as u64)
            .with_extent("a", 1, k as u64);
        let mut reference = memory.clone();
        run(chosen, &mut memory).unwrap_or_else(|error| panic!("m={m} k={k}: {error}"));
        run_reference(chosen, &mut reference)
            .unwrap_or_else(|error| panic!("m={m} k={k} ref: {error}"));
        let actual = f32s(memory.buffer("y").unwrap());
        let expected = reference.reference("y").unwrap();
        assert_eq!(actual.len(), m);
        for (row, (&got, &want)) in actual.iter().zip(expected).enumerate() {
            let err = (f64::from(got) - want).abs();
            assert!(
                err <= 1e-4 * want.abs().max(1.0),
                "m={m} k={k} row={row}: got {got}, expected {want} (err {err})"
            );
        }
    }
}

#[test]
fn strided_product_uses_offset_and_grouped_batch_in_every_scalar_class() {
    let mut cpu = Target::cranelift();
    cpu.routines = radix_kir::target::accelerate_routines();
    let gpu = without_fragments(&Target::metal());
    for (target, batch, rb, m, k, n, class) in [
        (&cpu, 4, 2, 3, 5, 7, "cpu"),
        (&gpu, 4, 2, 1, 5, 7, "one_row"),
        (&gpu, 4, 2, 3, 1, 7, "outer_update"),
        // K and N are aligned: a dense operand could choose wide staging.
        (&gpu, 4, 2, 3, 16, 64, "tile"),
        // A dense N == 1, unbatched operand could choose direct GEMV.
        (&gpu, 1, 1, 3, 5, 1, "tile"),
        // In-range M/K/N and a small workload are not a CPU-row or GEMM proof.
        (&cpu, 1, 1, 3, 8, 8, "cpu"),
    ] {
        // Dense backing [slab, N, K, right_batch]. Read slab 1 as [right_batch, K, N].
        let slab = n * k * rb;
        let layout = RightLayout::Strided {
            stride_batch: 1,
            stride_k: rb as u64,
            stride_n: (k * rb) as u64,
            offset: slab as u64,
        };
        let mut strided = case(shape(batch, rb, m, k, n), layout, (F32, F32, F32), false);
        // Even if the caller supplies GEMM extent channels, the layout must exclude it.
        strided.spec.gemm_extents = Some((("a".into(), 0), ("a".into(), 1), ("w".into(), 1)));
        let left: Vec<_> = (0..batch * m * k).map(|i| (i % 11 + 1) as f32).collect();
        let backing: Vec<_> = (0..2 * slab).map(|i| (i + 1) as f32).collect();
        let dense: Vec<_> = (0..rb)
            .flat_map(|b| {
                (0..k).flat_map(move |p| (0..n).map(move |j| slab + (j * k + p) * rb + b))
            })
            .map(|i| backing[i])
            .collect();
        let mut expected = vec![0.0; batch * m * n];
        for b in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    expected[(b * m + i) * n + j] = (0..k)
                        .map(|p| {
                            left[(b * m + i) * k + p] * dense[((b / (batch / rb)) * k + p) * n + j]
                        })
                        .sum();
                }
            }
        }
        let programs = build_classes(&strided.spec, target, KernelTier::Default).unwrap();
        let [program] = programs.as_slice() else {
            panic!("unexpected classes: {programs:?}")
        };
        assert_eq!(program.name, format!("product.{class}"));
        assert!(program.scratch.is_empty());
        let [stage] = program.stages.as_slice() else {
            panic!("unexpected copy stage")
        };
        let kernel = stage.kernel().unwrap();
        assert_eq!(
            kernel
                .params
                .iter()
                .map(|p| match p {
                    radix_kir::Param::Buffer { name, .. } => name.as_str(),
                    _ => panic!("unexpected non-buffer parameter"),
                })
                .collect::<Vec<_>>(),
            ["a", "w", "y"]
        );
        validate(program, target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("a", Buffer::from_f32(&left))
            .with_buffer("w", Buffer::from_f32(&backing))
            .with_buffer("y", Buffer::zeroed(F32, expected.len()));
        run(program, &mut memory).unwrap();
        assert_eq!(memory.buffer("y").unwrap().f32s(), expected, "{class}");
    }
}

#[test]
fn strided_product_refuses_nonliteral_or_unrepresentable_addresses() {
    let mut spec = case(
        shape(4, 2, 3, 1 << 31, 2),
        RightLayout::Strided {
            stride_batch: 1,
            stride_k: 4,
            stride_n: 2,
            offset: 0,
        },
        (F32, F32, F32),
        false,
    )
    .spec;
    let target = Target::cranelift();
    let refused = |spec: &ProductSpec| {
        assert!(matches!(
            build_classes(spec, &target, KernelTier::Default),
            Err(radix_kir_lower::LowerError::NotYet {
                recipe: "a strided right operand whose address leaves the index domain"
            })
        ))
    };
    // Every literal fits u32; the reachable index does not.
    refused(&spec);
    spec.k = Size::lit(u64::MAX);
    refused(&spec);
    spec.k = Size::extent("a", 2);
    refused(&spec);
    spec.k = Size::lit(2);
    spec.layout = RightLayout::Strided {
        stride_batch: 1,
        stride_k: u64::from(u32::MAX) - 7,
        stride_n: 4,
        offset: 4,
    };
    // Both products fit; only the sum including the offset goes out of range.
    refused(&spec);
    spec.layout = RightLayout::Strided {
        stride_batch: u64::from(u32::MAX) + 1,
        stride_k: 4,
        stride_n: 2,
        offset: 0,
    };
    refused(&spec);
    // Empty K has no right reads and must not underflow the reachability check.
    spec.k = Size::lit(0);
    spec.layout = RightLayout::Strided {
        stride_batch: 1,
        stride_k: 4,
        stride_n: 2,
        offset: u64::from(u32::MAX),
    };
    assert!(build_classes(&spec, &target, KernelTier::Default).is_ok());
}

#[test]
fn same_shape_bias_epilogue_matches_reference_and_preserves_order() {
    use radix_kir::ir::ArithOp;
    use radix_kir_lower::product::{BiasKind, BiasOrder, ProductBias};

    fn find_bias_add_orders(stmts: &[Stmt], bias_name: &str, out: &mut Vec<BiasOrder>) {
        fn check_expr(expr: &Expr, bias_name: &str, out: &mut Vec<BiasOrder>) {
            if let Expr::Arith(ArithOp::Add, lhs, rhs) = expr {
                let is_bias = |e: &Expr| matches!(e, Expr::Load { from: Place::Buffer { param, .. }, .. } if param == bias_name);
                if is_bias(rhs) && !is_bias(lhs) {
                    out.push(BiasOrder::ProductFirst);
                } else if is_bias(lhs) && !is_bias(rhs) {
                    out.push(BiasOrder::BiasFirst);
                }
            }
        }
        for stmt in stmts {
            match stmt {
                Stmt::Store { value, .. } => check_expr(value, bias_name, out),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    find_bias_add_orders(then_block, bias_name, out);
                    find_bias_add_orders(else_block, bias_name, out);
                }
                Stmt::For { body, .. } => find_bias_add_orders(body, bias_name, out),
                _ => {}
            }
        }
    }

    let configs = [
        // Non-square odd/non-tile-multiple shapes in both operand orders.
        (
            shape(1, 1, 17, 13, 29),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(1, 1, 17, 13, 29),
            RightLayout::RowMajor,
            BiasOrder::BiasFirst,
            "b",
        ),
        // Transposed right operand.
        (
            shape(1, 1, 9, 13, 17),
            RightLayout::OutIn,
            BiasOrder::BiasFirst,
            "b",
        ),
        // One-row (build_column).
        (
            shape(1, 1, 1, 19, 11),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        // Outer update (k == 1).
        (
            shape(1, 1, 7, 1, 11),
            RightLayout::RowMajor,
            BiasOrder::BiasFirst,
            "b",
        ),
        // Empty contraction (k == 0): output equals bias verbatim.
        (
            shape(1, 1, 5, 0, 7),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        // Batched with broadcast right batch.
        (
            shape(2, 1, 5, 7, 9),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        // Bias aliasing left read buffer.
        (
            shape(1, 1, 5, 5, 5),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "a",
        ),
    ];

    for (sh, layout, order, bias_name) in configs {
        let mut c = case(sh, layout, (F32, F32, F32), false);
        c.spec.bias = Some(ProductBias {
            buffer: (bias_name.into(), F32),
            kind: BiasKind::SameShape,
            order,
        });

        let a: Vec<f32> = (0..c.batch * c.m * c.k)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..c.right_batch * c.k * c.n)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
            .collect();
        let bias: Vec<f32> = (0..c.batch * c.m * c.n)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.5)
            .collect();
        let bias_vals = if bias_name == "a" { &a } else { &bias };

        // Reference calculation in f64 + f32 bias.
        let share = c.batch / c.right_batch;
        let mut expected = vec![0.0f32; c.batch * c.m * c.n];
        for b in 0..c.batch {
            let rb = b / share;
            for i in 0..c.m {
                for j in 0..c.n {
                    let mut sum = 0.0f64;
                    for kk in 0..c.k {
                        let av = a[(b * c.m + i) * c.k + kk] as f64;
                        let wv = match layout {
                            RightLayout::RowMajor => w[(rb * c.k + kk) * c.n + j] as f64,
                            RightLayout::OutIn => w[(rb * c.n + j) * c.k + kk] as f64,
                            RightLayout::Strided { .. } => unreachable!(),
                        };
                        sum += av * wv;
                    }
                    let idx = (b * c.m + i) * c.n + j;
                    expected[idx] = (sum as f32) + bias_vals[idx];
                }
            }
        }

        // Metal and CUDA fragment targets validate cleanly and never emit FragEpilogue.
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let tier = if target.kind == radix_kir::TargetKind::Nvptx {
                KernelTier::Relaxed
            } else {
                KernelTier::Default
            };
            let programs = build_classes(&c.spec, &target, tier)
                .expect("biased product lowers for GPU fragment target");
            for program in &programs {
                validate(program, &target).expect("valid GPU KIR");
                let mut orders = Vec::new();
                for stage in &program.stages {
                    if let Some(kernel) = stage.kernel() {
                        find_bias_add_orders(&kernel.body, bias_name, &mut orders);
                    }
                }
                assert!(
                    !orders.is_empty() && orders.iter().all(|o| *o == order),
                    "expected bias add order {order:?} for {bias_name}, got {orders:?}"
                );
            }
        }

        // Oracle execution on plain FMA tile (NVIDIA default tier) and Cranelift CPU.
        for target in [Target::nvptx_sm80(), Target::cranelift()] {
            let programs = build_classes(&c.spec, &target, KernelTier::Default)
                .expect("biased product lowers for oracle target");
            let program = programs.last().unwrap();
            validate(program, &target).expect("valid oracle KIR");
            let mut mem = Memory::new()
                .with_buffer("a", Buffer::from_f32(&a))
                .with_buffer("w", Buffer::from_f32(&w))
                .with_buffer("y", Buffer::from_f32(&vec![f32::NAN; expected.len()]));
            if bias_name != "a" {
                mem = mem.with_buffer("b", Buffer::from_f32(&bias));
            }
            run(program, &mut mem).expect("oracle run succeeds");
            let got = mem.buffer("y").expect("y buffer").f32s();
            assert_eq!(got.len(), expected.len());
            for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4,
                    "mismatch at {idx} target={:?} m={} k={} n={} order={order:?}: got {g} expected {e}",
                    target.kind,
                    c.m,
                    c.k,
                    c.n
                );
            }
        }
    }

    // Negative: bias aliasing output buffer is refused.
    let mut alias_out = case(
        shape(1, 1, 5, 7, 9),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    alias_out.spec.bias = Some(ProductBias {
        buffer: ("y".into(), F32),
        kind: BiasKind::SameShape,
        order: BiasOrder::ProductFirst,
    });
    assert!(build_classes(&alias_out.spec, &Target::metal(), KernelTier::Default).is_err());
}

#[test]
fn column_bias_epilogue_emits_frag_epilogue_and_matches_reference() {
    use radix_kir::FragEpilogue;
    use radix_kir::ir::ArithOp;
    use radix_kir_lower::product::{BiasKind, BiasOrder, ProductBias};

    fn collect_frag_epilogues(stmts: &[Stmt], bias_name: &str, found: &mut Vec<bool>) {
        for stmt in stmts {
            match stmt {
                Stmt::FragStore {
                    epilogue:
                        Some(FragEpilogue::Bias {
                            place: Place::Buffer { param, .. },
                        }),
                    ..
                } => found.push(param == bias_name),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    collect_frag_epilogues(then_block, bias_name, found);
                    collect_frag_epilogues(else_block, bias_name, found);
                }
                Stmt::For { body, .. } => collect_frag_epilogues(body, bias_name, found),
                _ => {}
            }
        }
    }

    fn find_bias_add_orders(stmts: &[Stmt], bias_name: &str, out: &mut Vec<BiasOrder>) {
        fn check_expr(expr: &Expr, bias_name: &str, out: &mut Vec<BiasOrder>) {
            if let Expr::Arith(ArithOp::Add, lhs, rhs) = expr {
                let is_bias = |e: &Expr| matches!(e, Expr::Load { from: Place::Buffer { param, .. }, .. } if param == bias_name);
                if is_bias(rhs) && !is_bias(lhs) {
                    out.push(BiasOrder::ProductFirst);
                } else if is_bias(lhs) && !is_bias(rhs) {
                    out.push(BiasOrder::BiasFirst);
                }
            }
        }
        for stmt in stmts {
            match stmt {
                Stmt::Store { value, .. } => check_expr(value, bias_name, out),
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    find_bias_add_orders(then_block, bias_name, out);
                    find_bias_add_orders(else_block, bias_name, out);
                }
                Stmt::For { body, .. } => find_bias_add_orders(body, bias_name, out),
                _ => {}
            }
        }
    }

    // Validate GPU fragment epilogue emission on interior, mixed, and BiasFirst tiles.
    for (m, k, n, order, expect_frag_epilogue) in [
        (64, 16, 64, BiasOrder::ProductFirst, true),
        (80, 16, 80, BiasOrder::ProductFirst, true),
        (64, 16, 64, BiasOrder::BiasFirst, false),
    ] {
        let mut c = case(
            shape(1, 1, m, k, n),
            RightLayout::RowMajor,
            (F32, F32, F32),
            false,
        );
        c.spec.bias = Some(ProductBias {
            buffer: ("b".into(), F32),
            kind: BiasKind::Column,
            order,
        });
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let tier = if target.kind == radix_kir::TargetKind::Nvptx {
                KernelTier::Relaxed
            } else {
                KernelTier::Default
            };
            let programs =
                build_classes(&c.spec, &target, tier).expect("column-biased product lowers");
            for program in &programs {
                validate(program, &target).expect("valid GPU KIR");
                let mut frag_biases = Vec::new();
                let mut store_orders = Vec::new();
                for stage in &program.stages {
                    if let Some(kernel) = stage.kernel() {
                        collect_frag_epilogues(&kernel.body, "b", &mut frag_biases);
                        find_bias_add_orders(&kernel.body, "b", &mut store_orders);
                    }
                }
                if expect_frag_epilogue {
                    assert!(
                        !frag_biases.is_empty() && frag_biases.iter().all(|m| *m),
                        "expected FragEpilogue::Bias bound to `b` for target={:?} {m}x{k}x{n}, got {frag_biases:?}",
                        target.kind
                    );
                } else {
                    assert!(
                        frag_biases.is_empty(),
                        "expected BiasFirst to avoid FragEpilogue::Bias for target={:?}, got {frag_biases:?}",
                        target.kind
                    );
                }
                assert!(
                    !store_orders.is_empty() && store_orders.iter().all(|o| *o == order),
                    "expected staged bias add order {order:?} for target={:?}, got {store_orders:?}",
                    target.kind
                );
            }
        }
    }

    // Oracle parity across non-tile-multiple shapes, transposed right, one-row,
    // outer update, empty K, batched broadcast, and left alias.
    let configs = [
        (
            shape(1, 1, 17, 13, 29),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(1, 1, 17, 13, 29),
            RightLayout::RowMajor,
            BiasOrder::BiasFirst,
            "b",
        ),
        (
            shape(1, 1, 9, 13, 17),
            RightLayout::OutIn,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(1, 1, 1, 19, 11),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(1, 1, 7, 1, 11),
            RightLayout::RowMajor,
            BiasOrder::BiasFirst,
            "b",
        ),
        (
            shape(1, 1, 5, 0, 7),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(2, 1, 5, 7, 9),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "b",
        ),
        (
            shape(1, 1, 5, 5, 5),
            RightLayout::RowMajor,
            BiasOrder::ProductFirst,
            "a",
        ),
    ];

    for (sh, layout, order, bias_name) in configs {
        let mut c = case(sh, layout, (F32, F32, F32), false);
        c.spec.bias = Some(ProductBias {
            buffer: (bias_name.into(), F32),
            kind: BiasKind::Column,
            order,
        });

        let a: Vec<f32> = (0..c.batch * c.m * c.k)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..c.right_batch * c.k * c.n)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.125)
            .collect();
        let bias: Vec<f32> = (0..c.n).map(|i| ((i % 17) as f32 - 8.0) * 0.5).collect();
        let bias_vals = if bias_name == "a" { &a } else { &bias };

        let share = c.batch / c.right_batch;
        let mut expected = vec![0.0f32; c.batch * c.m * c.n];
        for b in 0..c.batch {
            let rb = b / share;
            for i in 0..c.m {
                for j in 0..c.n {
                    let mut sum = 0.0f64;
                    for kk in 0..c.k {
                        let av = a[(b * c.m + i) * c.k + kk] as f64;
                        let wv = match layout {
                            RightLayout::RowMajor => w[(rb * c.k + kk) * c.n + j] as f64,
                            RightLayout::OutIn => w[(rb * c.n + j) * c.k + kk] as f64,
                            RightLayout::Strided { .. } => unreachable!(),
                        };
                        sum += av * wv;
                    }
                    expected[(b * c.m + i) * c.n + j] = (sum as f32) + bias_vals[j];
                }
            }
        }

        for target in [Target::metal(), Target::nvptx_sm80()] {
            let tier = if target.kind == radix_kir::TargetKind::Nvptx {
                KernelTier::Relaxed
            } else {
                KernelTier::Default
            };
            let programs = build_classes(&c.spec, &target, tier)
                .expect("column-biased product lowers for GPU target");
            for program in &programs {
                validate(program, &target).expect("valid GPU KIR");
            }
        }

        for target in [Target::nvptx_sm80(), Target::cranelift()] {
            let programs = build_classes(&c.spec, &target, KernelTier::Default)
                .expect("column-biased product lowers for oracle target");
            let program = programs.last().unwrap();
            validate(program, &target).expect("valid oracle KIR");
            let mut mem = Memory::new()
                .with_buffer("a", Buffer::from_f32(&a))
                .with_buffer("w", Buffer::from_f32(&w))
                .with_buffer("y", Buffer::from_f32(&vec![f32::NAN; expected.len()]));
            if bias_name != "a" {
                mem = mem.with_buffer("b", Buffer::from_f32(&bias));
            }
            run(program, &mut mem).expect("oracle run succeeds");
            let got = mem.buffer("y").expect("y buffer").f32s();
            assert_eq!(got.len(), expected.len());
            for (idx, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() <= 1e-4,
                    "mismatch at {idx} target={:?} m={} k={} n={} order={order:?}: got {g} expected {e}",
                    target.kind,
                    c.m,
                    c.k,
                    c.n
                );
            }
        }
    }

    // Negative: column bias aliasing output buffer is refused.
    let mut alias_out = case(
        shape(1, 1, 5, 7, 9),
        RightLayout::RowMajor,
        (F32, F32, F32),
        false,
    );
    alias_out.spec.bias = Some(ProductBias {
        buffer: ("y".into(), F32),
        kind: BiasKind::Column,
        order: BiasOrder::ProductFirst,
    });
    assert!(build_classes(&alias_out.spec, &Target::metal(), KernelTier::Default).is_err());
}
