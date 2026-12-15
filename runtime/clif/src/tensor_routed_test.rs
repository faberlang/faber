use super::__faber_clif_v1_tensor_routed_contraction;
use crate::tensor::{__faber_clif_v1_tensor_from_flat, __faber_clif_v1_tensor_get};
use crate::{Arena, List, list_new_from, test_arena_ptr};

fn tensor(arena: *const Arena, kind: i64, shape: &[i64], values: &[(i32, i64)]) -> i64 {
    let shape: Vec<_> = shape.iter().map(|&n| (0, n)).collect();
    let shape: *mut List = list_new_from(arena, &shape);
    let values = list_new_from(arena, values);
    // SAFETY: lists and arena are live for the call.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            values,
            shape,
            kind,
            if kind < 2 { 1 } else { 0 },
            0,
            0,
        )
    }
}

#[test]
fn routed_contraction_archive_executes_both_precisions_and_id_carriers() {
    let arena = test_arena_ptr();
    let floats = |values: &[f64]| {
        values
            .iter()
            .map(|n| (1, n.to_bits() as i64))
            .collect::<Vec<_>>()
    };
    for kind in [0, 1] {
        for id_kind in [2, 5] {
            let bank = tensor(
                arena,
                kind,
                &[2, 2, 2],
                &floats(&[4., 4.5, 12., 4., 0., 0., 0., 0.]),
            );
            let ids = tensor(arena, id_kind, &[2, 1], &[(0, 0), (0, 0)]);
            let gates = tensor(arena, kind, &[2, 1], &floats(&[1., 1.]));
            let x = tensor(arena, kind, &[2, 2], &floats(&[1., 0., 0., 1.]));
            // SAFETY: tensors and arena are live and have compatible shapes.
            let out = unsafe {
                __faber_clif_v1_tensor_routed_contraction(arena, bank, ids, gates, x, kind)
            };
            for (i, expected) in [4., 12., 4.5, 4.].into_iter().enumerate() {
                let indices = list_new_from(arena, &[(0, (i / 2) as i64), (0, (i % 2) as i64)]);
                // SAFETY: the result and its index list are live.
                let bits = unsafe { __faber_clif_v1_tensor_get(arena, out, indices) };
                assert_eq!(f64::from_bits(bits as u64), expected);
            }
        }
    }
}

#[test]
fn routed_f32_rounds_each_accumulation() {
    let arena = test_arena_ptr();
    let floats = |values: &[f64]| {
        values
            .iter()
            .map(|n| (1, n.to_bits() as i64))
            .collect::<Vec<_>>()
    };
    let bank = tensor(arena, 0, &[1, 1, 3], &floats(&[16777216., 1., -16777216.]));
    let ids = tensor(arena, 2, &[1, 1], &[(0, 0)]);
    let gates = tensor(arena, 0, &[1, 1], &floats(&[1.]));
    let x = tensor(arena, 0, &[1, 3], &floats(&[1., 1., 1.]));
    // SAFETY: tensors and arena are live and have compatible shapes.
    let out = unsafe { __faber_clif_v1_tensor_routed_contraction(arena, bank, ids, gates, x, 0) };
    let indices = list_new_from(arena, &[(0, 0), (0, 0)]);
    // SAFETY: the result and its index list are live.
    let bits = unsafe { __faber_clif_v1_tensor_get(arena, out, indices) };
    assert_eq!(f64::from_bits(bits as u64), 0.);

    // Repeated expert IDs also accumulate in the result precision across slots.
    for (kind, expected) in [(0, 0.), (1, 1.)] {
        let bank = tensor(arena, kind, &[1, 1, 1], &floats(&[1.]));
        let ids = tensor(arena, 2, &[1, 3], &[(0, 0), (0, 0), (0, 0)]);
        let gates = tensor(arena, kind, &[1, 3], &floats(&[16777216., 1., -16777216.]));
        let x = tensor(arena, kind, &[1, 1], &floats(&[1.]));
        // SAFETY: tensors and arena are live and have compatible shapes.
        let out =
            unsafe { __faber_clif_v1_tensor_routed_contraction(arena, bank, ids, gates, x, kind) };
        let indices = list_new_from(arena, &[(0, 0), (0, 0)]);
        // SAFETY: the result and its index list are live.
        let bits = unsafe { __faber_clif_v1_tensor_get(arena, out, indices) };
        assert_eq!(f64::from_bits(bits as u64), expected);
    }
}
