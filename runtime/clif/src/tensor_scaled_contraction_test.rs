//! Runtime execution tests for `__faber_clif_v1_tensor_scaled_contraction`.

use super::__faber_clif_v1_tensor_scaled_contraction;
use crate::tensor::{
    __faber_clif_v1_packed_tensor_from_flat, __faber_clif_v1_tensor_from_flat,
    __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_matmul, __faber_clif_v1_tensor_transpose,
    host,
};
use crate::{Arena, List, list_new_from, test_arena_ptr};
use radix_runtime_contract::scaled_contraction::{QUOTIENT_GROUP_WIDTH, ScaledOrientationCode};

const TAG_INT: i32 = 0;
const TAG_FLOAT: i32 = 1;

fn arena() -> *const Arena {
    test_arena_ptr()
}

fn shape_list(arena: *const Arena, extents: &[i64]) -> *mut List {
    let cells: Vec<(i32, i64)> = extents.iter().map(|&extent| (TAG_INT, extent)).collect();
    list_new_from(arena, &cells)
}

fn float_tensor(arena: *const Arena, kind: i64, values: &[f64], shape: &[i64]) -> i64 {
    let cells: Vec<(i32, i64)> = values
        .iter()
        .map(|&v| (TAG_FLOAT, v.to_bits() as i64))
        .collect();
    let list = list_new_from(arena, &cells);
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list,
            shape_list(arena, shape),
            kind,
            TAG_FLOAT,
            0,
            0,
        )
    }
}

fn int_tensor(arena: *const Arena, kind: i64, values: &[i64], shape: &[i64]) -> i64 {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    let list = list_new_from(arena, &cells);
    unsafe {
        __faber_clif_v1_tensor_from_flat(arena, list, shape_list(arena, shape), kind, TAG_INT, 0, 0)
    }
}

fn packed_tensor(
    arena: *const Arena,
    values: &[i64],
    shape: &[i64],
    width: i64,
    signed: i32,
) -> i64 {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    let list = list_new_from(arena, &cells);
    unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            list,
            shape_list(arena, shape),
            width,
            signed,
        )
    }
}

fn read_flat_floats(arena: *const Arena, handle: i64, shape: &[i64]) -> Vec<f64> {
    let actual_shape = unsafe { host(arena).get(handle).shape.to_vec() };
    assert_eq!(actual_shape, shape);
    match shape {
        [n] => (0..*n)
            .map(|i| {
                let idx = list_new_from(arena, &[(TAG_INT, i)]);
                let bits = unsafe { __faber_clif_v1_tensor_get(arena, handle, idx) };
                f64::from_bits(bits as u64)
            })
            .collect(),
        [r, c] => {
            let mut out = Vec::with_capacity((*r * *c) as usize);
            for i in 0..*r {
                for j in 0..*c {
                    let idx = list_new_from(arena, &[(TAG_INT, i), (TAG_INT, j)]);
                    let bits = unsafe { __faber_clif_v1_tensor_get(arena, handle, idx) };
                    out.push(f64::from_bits(bits as u64));
                }
            }
            out
        }
        _ => panic!("expected rank 1 or 2 shape"),
    }
}

fn independent_reference(
    orientation: ScaledOrientationCode,
    n_dim: usize,
    k_dim: usize,
    g_dim: usize,
    weights: &[f64],
    scales: &[f64],
    biases: Option<&[f64]>,
    peer_shape: &[usize],
    peer: &[f64],
) -> Vec<f64> {
    let gw = k_dim / g_dim;
    let dequant = |n: usize, k: usize| {
        let g = k / gw;
        let base = weights[n * k_dim + k] * scales[n * g_dim + g];
        match biases {
            Some(b) => base + b[n * g_dim + g],
            None => base,
        }
    };
    match (orientation, peer_shape) {
        (ScaledOrientationCode::Left, &[_]) => (0..n_dim)
            .map(|n| (0..k_dim).map(|k| dequant(n, k) * peer[k]).sum())
            .collect(),
        (ScaledOrientationCode::Left, &[_, p_dim]) => {
            let mut out = vec![0.0; n_dim * p_dim];
            for n in 0..n_dim {
                for p in 0..p_dim {
                    for k in 0..k_dim {
                        out[n * p_dim + p] += dequant(n, k) * peer[k * p_dim + p];
                    }
                }
            }
            out
        }
        (ScaledOrientationCode::TransposedLeft, &[_]) => (0..k_dim)
            .map(|k| (0..n_dim).map(|n| dequant(n, k) * peer[n]).sum())
            .collect(),
        (ScaledOrientationCode::TransposedLeft, &[_, p_dim]) => {
            let mut out = vec![0.0; k_dim * p_dim];
            for k in 0..k_dim {
                for p in 0..p_dim {
                    for n in 0..n_dim {
                        out[k * p_dim + p] += dequant(n, k) * peer[n * p_dim + p];
                    }
                }
            }
            out
        }
        (ScaledOrientationCode::TransposedRight, &[_]) => (0..n_dim)
            .map(|n| (0..k_dim).map(|k| peer[k] * dequant(n, k)).sum())
            .collect(),
        (ScaledOrientationCode::TransposedRight, &[m_dim, _]) => {
            let mut out = vec![0.0; m_dim * n_dim];
            for m in 0..m_dim {
                for n in 0..n_dim {
                    for k in 0..k_dim {
                        out[m * n_dim + n] += peer[m * k_dim + k] * dequant(n, k);
                    }
                }
            }
            out
        }
        (ScaledOrientationCode::UntransposedRight, &[_]) => (0..k_dim)
            .map(|k| (0..n_dim).map(|n| peer[n] * dequant(n, k)).sum())
            .collect(),
        (ScaledOrientationCode::UntransposedRight, &[m_dim, _]) => {
            let mut out = vec![0.0; m_dim * k_dim];
            for m in 0..m_dim {
                for k in 0..k_dim {
                    for n in 0..n_dim {
                        out[m * k_dim + k] += peer[m * n_dim + n] * dequant(n, k);
                    }
                }
            }
            out
        }
        _ => panic!("expected rank 1 or 2 peer"),
    }
}

#[test]
fn scaled_contraction_runtime_matches_literal_groups_execute_fixture() {
    let arena = arena();
    // Signed i8 weights travel under widened i64 backing (kind 10 / 3).
    let w = int_tensor(arena, 10, &[1, 2, 3, 4, -1, 2, -3, 4], &[2, 4]);
    let s = float_tensor(arena, 0, &[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b = float_tensor(arena, 0, &[1.0, -1.0, 2.0, -2.0], &[2, 2]);
    let x = float_tensor(arena, 0, &[1.0, 2.0, 3.0, 4.0], &[4]);

    let plain = unsafe {
        __faber_clif_v1_tensor_scaled_contraction(
            arena,
            x,
            w,
            s,
            0,
            ScaledOrientationCode::Left.as_i64(),
            2,
            2,
            0,
        )
    };
    assert_eq!(read_flat_floats(arena, plain, &[2]), vec![55.0, 37.0]);

    let biased = unsafe {
        __faber_clif_v1_tensor_scaled_contraction(
            arena,
            x,
            w,
            s,
            b,
            ScaledOrientationCode::Left.as_i64(),
            2,
            2,
            0,
        )
    };
    assert_eq!(read_flat_floats(arena, biased, &[2]), vec![51.0, 29.0]);
}

#[test]
fn scaled_contraction_runtime_all_orientations_non_square_and_quotient() {
    let arena = arena();
    let weights_vals: [i64; 12] = [-5, 3, -2, 7, 1, -4, 6, -1, 4, -3, 2, 5];
    let weights_f64: Vec<f64> = weights_vals.iter().map(|&w| w as f64).collect();
    let scales_vals: [f64; 6] = [0.5, -1.0, 2.0, -0.25, 1.5, 0.75];
    let biases_vals: [f64; 6] = [1.0, -0.5, 0.25, -1.5, 0.5, -0.75];

    let w = int_tensor(arena, 10, &weights_vals, &[2, 6]);
    let s = float_tensor(arena, 1, &scales_vals, &[2, 3]);
    let b = float_tensor(arena, 1, &biases_vals, &[2, 3]);

    for (orientation, peer_shape, expected_shape) in [
        (ScaledOrientationCode::Left, vec![6_i64], vec![2_i64]),
        (ScaledOrientationCode::Left, vec![6, 3], vec![2, 3]),
        (ScaledOrientationCode::TransposedLeft, vec![2], vec![6]),
        (
            ScaledOrientationCode::TransposedLeft,
            vec![2, 3],
            vec![6, 3],
        ),
        (ScaledOrientationCode::TransposedRight, vec![6], vec![2]),
        (
            ScaledOrientationCode::TransposedRight,
            vec![5, 6],
            vec![5, 2],
        ),
        (ScaledOrientationCode::UntransposedRight, vec![2], vec![6]),
        (
            ScaledOrientationCode::UntransposedRight,
            vec![5, 2],
            vec![5, 6],
        ),
    ] {
        let peer_usize: Vec<usize> = peer_shape.iter().map(|&d| d as usize).collect();
        let peer_len: usize = peer_usize.iter().product();
        let peer_vals: Vec<f64> = (0..peer_len).map(|i| (i as f64 - 2.0) * 0.5).collect();
        let peer = float_tensor(arena, 1, &peer_vals, &peer_shape);

        for with_bias in [false, true] {
            let actual_handle = unsafe {
                __faber_clif_v1_tensor_scaled_contraction(
                    arena,
                    peer,
                    w,
                    s,
                    if with_bias { b } else { 0 },
                    orientation.as_i64(),
                    3,
                    QUOTIENT_GROUP_WIDTH,
                    1,
                )
            };
            let actual = read_flat_floats(arena, actual_handle, &expected_shape);
            let expected = independent_reference(
                orientation,
                2,
                6,
                3,
                &weights_f64,
                &scales_vals,
                with_bias.then_some(&biases_vals[..]),
                &peer_usize,
                &peer_vals,
            );
            assert_eq!(
                actual, expected,
                "runtime mismatch for {orientation:?} peer={peer_shape:?} bias={with_bias}"
            );
        }
    }
}

#[test]
fn scaled_contraction_runtime_handles_packed_i4_u8_transposed_views_and_aliasing() {
    let arena = arena();
    // Packed signed 4-bit weights [-8..=7], shape [2, 4], G = 2.
    let w_i4_vals: [i64; 8] = [-8, 3, -2, 7, 1, -4, 5, -1];
    let w_i4_f64: Vec<f64> = w_i4_vals.iter().map(|&v| v as f64).collect();
    let w_i4 = packed_tensor(arena, &w_i4_vals, &[2, 4], 4, 1);
    let s_vals: [f64; 4] = [0.5, 2.0, -1.0, 0.25];
    let s = float_tensor(arena, 1, &s_vals, &[2, 2]);
    let x_vals: [f64; 4] = [2.0, -1.0, 3.0, 4.0];
    let x = float_tensor(arena, 1, &x_vals, &[4]);

    // Alias scales as biases too (`w.scaled(s, s)`).
    let aliased = unsafe {
        __faber_clif_v1_tensor_scaled_contraction(
            arena,
            x,
            w_i4,
            s,
            s,
            ScaledOrientationCode::Left.as_i64(),
            2,
            2,
            1,
        )
    };
    let expected = independent_reference(
        ScaledOrientationCode::Left,
        2,
        4,
        2,
        &w_i4_f64,
        &s_vals,
        Some(&s_vals),
        &[4],
        &x_vals,
    );
    assert_eq!(read_flat_floats(arena, aliased, &[2]), expected);

    // Transposed u8 weights view (`[4, 2]T` -> `[2, 4]`) exercises strided reads.
    let w_u8_src = int_tensor(arena, 4, &[1, 5, 2, 6, 3, 7, 4, 8], &[4, 2]);
    let w_u8_t = unsafe { __faber_clif_v1_tensor_transpose(arena, w_u8_src) };
    let w_u8_logical: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let out_u8 = unsafe {
        __faber_clif_v1_tensor_scaled_contraction(
            arena,
            x,
            w_u8_t,
            s,
            0,
            ScaledOrientationCode::Left.as_i64(),
            2,
            2,
            1,
        )
    };
    let expected_u8 = independent_reference(
        ScaledOrientationCode::Left,
        2,
        4,
        2,
        &w_u8_logical,
        &s_vals,
        None,
        &[4],
        &x_vals,
    );
    assert_eq!(read_flat_floats(arena, out_u8, &[2]), expected_u8);

    // Ordinary tensor matmul remains unchanged.
    let a = float_tensor(arena, 0, &[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let rhs = float_tensor(arena, 0, &[5.0, 6.0], &[2]);
    let ordinary = unsafe { __faber_clif_v1_tensor_matmul(arena, a, rhs, 0) };
    assert_eq!(read_flat_floats(arena, ordinary, &[2]), vec![17.0, 39.0]);
}
