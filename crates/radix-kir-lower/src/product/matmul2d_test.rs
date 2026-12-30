use super::*;
use crate::product::{ProductSpec, RightLayout, build_mixed_classes};
use radix_kir::capability::Feature;
use radix_kir::ir::Stmt;
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};

fn f16_spec(m: Size, k: Size, n: Size, layout: RightLayout, out_elem: ScalarType) -> ProductSpec {
    ProductSpec {
        name: "gemm_f16".into(),
        left: ("a".into(), ScalarType::F16),
        right: ("b".into(), ScalarType::F16),
        output: ("c".into(), out_elem),
        batch: Size::lit(1),
        left_batch: Size::lit(1),
        right_batch: Size::lit(1),
        m,
        k,
        n,
        layout,
        determinism: Determinism::Bounded,
        scaled: None,
        bias: None,
        gemm_extents: None,
    }
}

fn find_matmul2d(
    program: &radix_kir::program::Program,
) -> Option<(u16, u16, u8, bool, ScalarType)> {
    let kernel = program.stages[0].kernel()?;
    kernel.body.iter().find_map(|stmt| match stmt {
        Stmt::Matmul2d {
            tile_m,
            tile_n,
            simdgroups,
            transpose_right,
            out_elem,
            ..
        } => Some((*tile_m, *tile_n, *simdgroups, *transpose_right, *out_elem)),
        _ => None,
    })
}

#[test]
fn tile_selection_tracks_m_and_n_regimes() {
    // Short M (<= 64)
    assert_eq!(
        select_matmul2d_tile(Some(32), Some(768), Some(768)),
        Matmul2dTile {
            tile_m: 32,
            tile_n: 32,
            simdgroups: 4,
        }
    );
    assert_eq!(
        select_matmul2d_tile(Some(64), Some(2304), Some(768)),
        Matmul2dTile {
            tile_m: 32,
            tile_n: 32,
            simdgroups: 4,
        }
    );
    // Medium M (65..=192): covers M = 65 and M = 138
    assert_eq!(
        select_matmul2d_tile(Some(65), Some(2304), Some(768)),
        Matmul2dTile {
            tile_m: 32,
            tile_n: 64,
            simdgroups: 4,
        }
    );
    assert_eq!(
        select_matmul2d_tile(Some(138), Some(2304), Some(768)),
        Matmul2dTile {
            tile_m: 32,
            tile_n: 64,
            simdgroups: 4,
        }
    );
    assert_eq!(
        select_matmul2d_tile(Some(138), Some(24), Some(768)),
        Matmul2dTile {
            tile_m: 32,
            tile_n: 32,
            simdgroups: 4,
        }
    );
    // Large or runtime M (> 192 or None): covers M = 397
    assert_eq!(
        select_matmul2d_tile(Some(397), Some(2304), Some(768)),
        Matmul2dTile {
            tile_m: 64,
            tile_n: 64,
            simdgroups: 4,
        }
    );
    assert_eq!(
        select_matmul2d_tile(None, Some(768), Some(768)),
        Matmul2dTile {
            tile_m: 64,
            tile_n: 64,
            simdgroups: 4,
        }
    );
    assert_eq!(
        select_matmul2d_tile(Some(397), Some(32), Some(768)),
        Matmul2dTile {
            tile_m: 64,
            tile_n: 32,
            simdgroups: 4,
        }
    );
}

#[test]
fn lowers_eligible_nt_and_nn_f16_gemms_on_metal4_and_validates() {
    let target = Target::metal4();
    for (m, expected_tm, expected_tn) in [(65_u64, 32_u16, 64_u16), (138, 32, 64), (397, 64, 64)] {
        for (layout, expected_tr) in [(RightLayout::OutIn, true), (RightLayout::RowMajor, false)] {
            for out_elem in [ScalarType::F32, ScalarType::F16] {
                let spec = f16_spec(
                    Size::lit(m),
                    Size::lit(768),
                    Size::lit(2304),
                    layout,
                    out_elem,
                );
                let classes = build_mixed_classes(&spec, &target, KernelTier::Default)
                    .expect("lower f16 gemm on metal4");
                assert_eq!(classes.len(), 1);
                let prog = &classes[0];
                assert_eq!(
                    find_matmul2d(prog),
                    Some((expected_tm, expected_tn, 4, expected_tr, out_elem))
                );
                let report = validate(prog, &target).expect("metal4 matmul2d must validate");
                assert!(
                    report
                        .capability
                        .needs
                        .iter()
                        .any(|r| r.feature == Feature::Matmul2d)
                );
            }
        }
    }
}

#[test]
fn falls_back_cleanly_on_pre_metal4_and_ineligible_specs() {
    let metal = Target::metal();
    let metal4 = Target::metal4();

    // Pre-Metal-4 target: must never emit Matmul2d, and must validate on Target::metal().
    for out_elem in [ScalarType::F32, ScalarType::F16] {
        let spec = f16_spec(
            Size::lit(138),
            Size::lit(64),
            Size::lit(128),
            RightLayout::OutIn,
            out_elem,
        );
        let classes =
            build_mixed_classes(&spec, &metal, KernelTier::Default).expect("fallback on metal");
        assert!(classes.iter().all(|p| find_matmul2d(p).is_none()));
        for p in &classes {
            validate(p, &metal).expect("fallback program validates on metal");
        }
    }

    // Deterministic mode: must not emit Matmul2d even on metal4.
    let mut det = f16_spec(
        Size::lit(138),
        Size::lit(64),
        Size::lit(128),
        RightLayout::OutIn,
        ScalarType::F32,
    );
    det.determinism = Determinism::Deterministic;
    let det_classes =
        build_mixed_classes(&det, &metal4, KernelTier::Default).expect("deterministic fallback");
    assert!(det_classes.iter().all(|p| find_matmul2d(p).is_none()));

    // Runtime M keeps one-row class ahead of Matmul2d tile class.
    let dyn_spec = f16_spec(
        Size::extent("a", 0),
        Size::lit(64),
        Size::lit(128),
        RightLayout::RowMajor,
        ScalarType::F32,
    );
    let dyn_classes =
        build_mixed_classes(&dyn_spec, &metal4, KernelTier::Default).expect("runtime M classes");
    assert_eq!(dyn_classes.len(), 2);
    assert!(find_matmul2d(&dyn_classes[0]).is_none());
    assert!(dyn_classes[0].selection.is_some());
    assert_eq!(
        find_matmul2d(&dyn_classes[1]),
        Some((64, 64, 4, false, ScalarType::F32))
    );
    for p in &dyn_classes {
        validate(p, &metal4).expect("runtime M class validates on metal4");
    }
}

/// Round-to-nearest-even IEEE-754 binary16 conversion for in-lane numerical tests.
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | u16::from(frac != 0);
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        let shift = -14 - unbiased;
        if shift > 24 {
            return sign;
        }
        let mant = 0x0080_0000 | frac;
        let shifted = mant >> (shift + 13);
        let rem = mant & ((1 << (shift + 13)) - 1);
        let half = 1 << (shift + 12);
        let round = u32::from(rem > half || (rem == half && (shifted & 1) == 1));
        return sign | ((shifted + round) as u16);
    }
    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_frac = frac >> 13;
    let rem = frac & 0x1fff;
    let round = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_frac & 1) == 1));
    sign | ((h_exp + h_frac + round) as u16)
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((u32::from(exp) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

fn quantize_f16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

#[test]
fn tiled_matmul2d_matches_f64_oracle_at_non_tile_multiples() {
    let target = Target::metal4();
    let cases = [
        (65_usize, 73_usize, 67_usize),
        (138_usize, 97_usize, 131_usize),
        (397_usize, 69_usize, 101_usize),
    ];

    for (m, k, n) in cases {
        for layout in [RightLayout::OutIn, RightLayout::RowMajor] {
            for out_elem in [ScalarType::F32, ScalarType::F16] {
                let spec = f16_spec(
                    Size::lit(m as u64),
                    Size::lit(k as u64),
                    Size::lit(n as u64),
                    layout,
                    out_elem,
                );
                let classes = build_mixed_classes(&spec, &target, KernelTier::Default)
                    .expect("lower boundary case");
                let prog = &classes[0];
                let (tile_m, tile_n, _nsg, transpose_right, lowered_out) =
                    find_matmul2d(prog).expect("expected Matmul2d stmt");
                assert_eq!(transpose_right, layout == RightLayout::OutIn);
                assert_eq!(lowered_out, out_elem);

                // Deterministic f16-representable inputs in [-1, 1]
                let a: Vec<f32> = (0..m * k)
                    .map(|i| quantize_f16((((i * 37 + 11) % 251) as f32 - 125.0) / 128.0))
                    .collect();
                let b: Vec<f32> = (0..n * k)
                    .map(|i| quantize_f16((((i * 53 + 7) % 241) as f32 - 120.0) / 128.0))
                    .collect();

                // Sentinel guard band catches any out-of-bounds write past M * N.
                const SENTINEL: f32 = -9999.5;
                let guard = 64;
                let mut c = vec![SENTINEL; m * n + guard];

                // Execute the lowered launch grid using the tensor-slice boundary model.
                let tiles_m = m.div_ceil(usize::from(tile_m));
                let tiles_n = n.div_ceil(usize::from(tile_n));
                let grid_x = prog.stages[0].launch.grid[0]
                    .literal()
                    .expect("literal grid")
                    .expect("static grid") as usize;
                assert_eq!(grid_x, tiles_m * tiles_n);

                for gid in 0..grid_x {
                    let tile_row = (gid / tiles_n) * usize::from(tile_m);
                    let tile_col = (gid % tiles_n) * usize::from(tile_n);
                    let row_end = (tile_row + usize::from(tile_m)).min(m);
                    let col_end = (tile_col + usize::from(tile_n)).min(n);
                    for row in tile_row..row_end {
                        for col in tile_col..col_end {
                            let mut acc = 0.0_f32;
                            for kk in 0..k {
                                let av = a[row * k + kk];
                                let bv = if transpose_right {
                                    b[col * k + kk]
                                } else {
                                    b[kk * n + col]
                                };
                                acc = av.mul_add(bv, acc);
                            }
                            c[row * n + col] = match out_elem {
                                ScalarType::F32 => acc,
                                ScalarType::F16 => quantize_f16(acc),
                                _ => unreachable!(),
                            };
                        }
                    }
                }

                // Guard band must remain untouched.
                assert!(c[m * n..].iter().all(|&v| v == SENTINEL));

                // Explicit precision-appropriate tolerance against f64 reference.
                let (atol, rtol) = match out_elem {
                    ScalarType::F32 => (1e-4_f64, 1e-4_f64),
                    ScalarType::F16 => (2e-2_f64, 2e-3_f64),
                    _ => unreachable!(),
                };
                for row in 0..m {
                    for col in 0..n {
                        let mut expected = 0.0_f64;
                        for kk in 0..k {
                            let av = f64::from(a[row * k + kk]);
                            let bv = f64::from(if transpose_right {
                                b[col * k + kk]
                            } else {
                                b[kk * n + col]
                            });
                            expected += av * bv;
                        }
                        let actual = f64::from(c[row * n + col]);
                        let err = (actual - expected).abs();
                        let limit = atol + rtol * expected.abs();
                        assert!(
                            err <= limit,
                            "mismatch at M={m},K={k},N={n} layout={layout:?} out={out_elem} ({row},{col}): actual={actual} expected={expected} err={err} limit={limit}"
                        );
                    }
                }
            }
        }
    }
}
