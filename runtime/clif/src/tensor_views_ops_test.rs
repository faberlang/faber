//! Unit tests for CLIF AOT tensor view, query, edge-shift, select, arithmetic,
//! method-lift, and elementary map exports.

use super::{
    __faber_clif_v1_compact_field_failure, __faber_clif_v1_masked_field_failure,
    __faber_clif_v1_sparse_nonzero_count, __faber_clif_v1_tensor_arithmetic,
    __faber_clif_v1_tensor_copy_into, __faber_clif_v1_tensor_create, __faber_clif_v1_tensor_expand,
    __faber_clif_v1_tensor_flatten, __faber_clif_v1_tensor_from_flat, __faber_clif_v1_tensor_get,
    __faber_clif_v1_tensor_limes_builtin, __faber_clif_v1_tensor_map,
    __faber_clif_v1_tensor_materialize, __faber_clif_v1_tensor_method, __faber_clif_v1_tensor_rank,
    __faber_clif_v1_tensor_reshape, __faber_clif_v1_tensor_select, __faber_clif_v1_tensor_shape,
    __faber_clif_v1_tensor_shift, __faber_clif_v1_tensor_slice, __faber_clif_v1_tensor_slice_nd,
    __faber_clif_v1_tensor_validate_compact_field, __faber_clif_v1_tensor_validate_masked_field,
    __faber_clif_v1_tensor_whole_eq, TAG_BOOL, TAG_FLOAT, TAG_FLOAT32, TAG_INT,
};
use crate::{Arena, List, TAG_TENSOR, list_new_from, list_ref};

fn arena() -> &'static Arena {
    Box::leak(Box::new(Arena::new()))
}

fn int_list(arena: *const Arena, values: &[i64]) -> *mut List {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    list_new_from(arena, &cells)
}

fn cells_of(list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: live arena list for the duration of the test.
    unsafe { list_ref(list).items.as_slice() }.to_vec()
}

fn f32_tensor(arena: *const Arena, shape: &[i64], values: &[f32]) -> i64 {
    let cells: Vec<(i32, i64)> = values
        .iter()
        .map(|&v| (TAG_FLOAT, f64::from(v).to_bits() as i64))
        .collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            int_list(arena, shape),
            0,
            TAG_FLOAT,
            0,
            0,
        )
    }
}

fn i64_tensor(arena: *const Arena, shape: &[i64], values: &[i64]) -> i64 {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            int_list(arena, shape),
            3,
            TAG_INT,
            0,
            0,
        )
    }
}

fn bool_tensor(arena: *const Arena, shape: &[i64], values: &[bool]) -> i64 {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_BOOL, i64::from(v))).collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            int_list(arena, shape),
            7,
            TAG_BOOL,
            0,
            0,
        )
    }
}

fn flatten_i64(arena: *const Arena, handle: i64) -> Vec<i64> {
    // SAFETY: live arena and registered tensor handle.
    let list = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, TAG_INT) };
    cells_of(list).into_iter().map(|(_, bits)| bits).collect()
}

fn flatten_f64(arena: *const Arena, handle: i64) -> Vec<f64> {
    // SAFETY: live arena and registered tensor handle.
    let list = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, TAG_FLOAT) };
    cells_of(list)
        .into_iter()
        .map(|(_, bits)| f64::from_bits(bits as u64))
        .collect()
}

#[test]
fn rank_nonzero_and_whole_eq_cover_dense_tensors() {
    let arena = arena();
    let a = i64_tensor(arena, &[2, 3], &[0, 4, 0, -2, 5, 0]);
    let b = i64_tensor(arena, &[2, 3], &[0, 4, 0, -2, 5, 0]);
    let c = i64_tensor(arena, &[3, 2], &[0, 4, 0, -2, 5, 0]);
    // SAFETY: live arena and registered tensor handles.
    unsafe {
        assert_eq!(__faber_clif_v1_tensor_rank(arena, a), 2);
        assert_eq!(__faber_clif_v1_sparse_nonzero_count(arena, a), 3);
        assert_eq!(__faber_clif_v1_tensor_whole_eq(arena, a, b), 1);
        assert_eq!(__faber_clif_v1_tensor_whole_eq(arena, a, c), 0);
    }
}

#[test]
fn reshape_expand_slice_and_materialize_preserve_logical_elements() {
    let arena = arena();
    let base = i64_tensor(arena, &[2, 3], &[10, 20, 30, 40, 50, 60]);
    // SAFETY: live arena and registered tensor handles.
    unsafe {
        let reshaped = __faber_clif_v1_tensor_reshape(arena, base, int_list(arena, &[3, 2]));
        assert_eq!(flatten_i64(arena, reshaped), vec![10, 20, 30, 40, 50, 60]);
        let shape: Vec<i64> = cells_of(__faber_clif_v1_tensor_shape(arena, reshaped))
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        assert_eq!(shape, vec![3, 2]);

        let row = i64_tensor(arena, &[3], &[1, 2, 3]);
        let expanded = __faber_clif_v1_tensor_expand(arena, row, int_list(arena, &[2, 3]));
        assert_eq!(flatten_i64(arena, expanded), vec![1, 2, 3, 1, 2, 3]);
        let materialized = __faber_clif_v1_tensor_materialize(arena, expanded);
        assert_eq!(flatten_i64(arena, materialized), vec![1, 2, 3, 1, 2, 3]);

        let sliced_1d = __faber_clif_v1_tensor_slice(arena, base, 1, 2, 1);
        assert_eq!(flatten_i64(arena, sliced_1d), vec![40, 50, 60]);

        let bool_list = |values: &[bool]| -> *mut List {
            let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_BOOL, i64::from(v))).collect();
            list_new_from(arena, &cells)
        };
        let sliced_nd = __faber_clif_v1_tensor_slice_nd(
            arena,
            base,
            int_list(arena, &[0, 1]),
            int_list(arena, &[2, 3]),
            int_list(arena, &[1, 1]),
            bool_list(&[true, true]),
            bool_list(&[false, false]),
        );
        assert_eq!(flatten_i64(arena, sliced_nd), vec![20, 30, 50, 60]);
    }
}

#[test]
fn shift_limes_builtin_and_coalesce_cover_edge_policies() {
    let arena = arena();
    let v = i64_tensor(arena, &[4], &[10, 20, 30, 40]);
    // SAFETY: live arena and registered tensor handles.
    unsafe {
        let shifted = __faber_clif_v1_tensor_shift(arena, v, int_list(arena, &[-1]));
        let clamped = __faber_clif_v1_tensor_limes_builtin(arena, shifted, 0);
        let reflected = __faber_clif_v1_tensor_limes_builtin(arena, shifted, 1);
        let wrapped = __faber_clif_v1_tensor_limes_builtin(arena, shifted, 2);
        assert_eq!(flatten_i64(arena, clamped), vec![10, 10, 20, 30]);
        assert_eq!(flatten_i64(arena, reflected), vec![20, 10, 20, 30]);
        assert_eq!(flatten_i64(arena, wrapped), vec![40, 10, 20, 30]);

        let coalesced =
            __faber_clif_v1_tensor_arithmetic(arena, 20, TAG_TENSOR, shifted, TAG_INT, 99, 3);
        assert_eq!(flatten_i64(arena, coalesced), vec![99, 10, 20, 30]);
    }
}

#[test]
fn select_arithmetic_method_and_elementary_map_agree_with_jit_carrier_rules() {
    let arena = arena();
    let mask = bool_tensor(arena, &[4], &[true, false, true, false]);
    let then_t = i64_tensor(arena, &[4], &[1, 2, 3, 4]);
    // SAFETY: live arena and registered tensor handles.
    unsafe {
        let selected = __faber_clif_v1_tensor_select(
            arena, TAG_TENSOR, mask, TAG_TENSOR, then_t, TAG_INT, -1, 3,
        );
        assert_eq!(flatten_i64(arena, selected), vec![1, -1, 3, -1]);

        let xs = f32_tensor(arena, &[2, 2], &[1.0, 4.0, 9.0, 16.0]);
        let bias = f32_tensor(arena, &[2], &[0.5, 1.5]);
        let added = __faber_clif_v1_tensor_method(arena, 0, TAG_TENSOR, xs, TAG_TENSOR, bias, 0);
        assert_eq!(flatten_f64(arena, added), vec![1.5, 5.5, 9.5, 17.5]);

        // Elementary map reads `f32` cells through `cell_f64` without truncating bits.
        let roots = __faber_clif_v1_tensor_map(arena, xs, 1, 0);
        assert_eq!(flatten_f64(arena, roots), vec![1.0, 2.0, 3.0, 4.0]);

        // Copying a binary64-carrier `tensor_method` result into a dense `f32` target narrows cleanly.
        let dest = __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT32,
            0.0_f64.to_bits() as i64,
            int_list(arena, &[2, 2]),
            0,
        );
        __faber_clif_v1_tensor_copy_into(arena, dest, added);
        let cell = f64::from_bits(
            __faber_clif_v1_tensor_get(arena, dest, int_list(arena, &[1, 1])) as u64,
        );
        assert_eq!(cell, 17.5);
    }
}

#[test]
fn compact_field_validator_checks_reuse_zero_kind_length_and_overflow() {
    let arena = arena();
    let f32_buf = f32_tensor(arena, &[2], &[0.0, 30.5]);
    let empty_buf = f32_tensor(arena, &[0], &[]);
    let i64_buf = i64_tensor(arena, &[2], &[0, 30]);
    let rank2_buf = f32_tensor(arena, &[1, 2], &[0.0, 30.5]);

    // SAFETY: live arena and registered tensor handles.
    unsafe {
        // Zero-copy backing reuse: validator returns the exact same handle.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, 2, 4, 4, 0),
            f32_buf
        );
        // Valid zero in slot 0 reads back as 0.0 (not treated as hole/uninitialized).
        assert_eq!(
            f64::from_bits(
                __faber_clif_v1_tensor_get(arena, f32_buf, int_list(arena, &[0])) as u64
            ),
            0.0
        );
        // Empty domain compact view (length 0) succeeds.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, empty_buf, 0, 0, 4, 4, 0),
            empty_buf
        );
        // Matching i64 dense scalar view succeeds.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, i64_buf, 3, 2, 8, 8, 0),
            i64_buf
        );

        // Mutating through the returned view handle updates the backing tensor directly.
        super::__faber_clif_v1_tensor_set_index_unchecked(
            arena,
            f32_buf,
            1,
            99.25_f64.to_bits() as i64,
        );
        assert_eq!(
            f64::from_bits(
                __faber_clif_v1_tensor_get(arena, f32_buf, int_list(arena, &[1])) as u64
            ),
            99.25
        );

        // Refuse uninitialized/invalid handle (0 and bogus generation).
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, 0, 0, 2, 4, 4, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, 0x00ff_ffff, 0, 2, 4, 4, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);

        // Refuse wrong element kind (i64 tensor when f32 expected).
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, i64_buf, 0, 2, 4, 4, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);

        // Refuse invalid length and rank != 1.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, 3, 4, 4, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, rank2_buf, 0, 2, 4, 4, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);

        // Refuse negative length, byte-count overflow, invalid element size, and bad alignment.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, -1, 4, 4, 0),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, i64::MAX, 8, 8, 0),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, 2, 0, 4, 0),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, 2, 4, 3, 0),
            0
        );

        // Refuse invalid bool byte value (2).
        let bad_bool_cells = [(TAG_BOOL, 0), (TAG_BOOL, 1)];
        let bool_buf = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &bad_bool_cells),
            int_list(arena, &[2]),
            7,
            TAG_BOOL,
            0,
            0,
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, bool_buf, 7, 2, 1, 1, 0),
            bool_buf
        );
        if let super::TensorSlot::Dense(tensor) = super::host(arena).slot(bool_buf) {
            if let super::Cells::Bool(values, _) = &mut *tensor.cells.borrow_mut() {
                values[1] = 2;
            }
        }
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, bool_buf, 7, 2, 1, 1, 0),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);

        // Refuse nonzero cardinality limit on non-unsigned backing kinds (f32, bool).
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, f32_buf, 0, 2, 4, 4, 2),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, bool_buf, 7, 2, 1, 1, 2),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
    }
}

#[test]
fn tensor_validate_masked_field_checks_shape_mask_kinds_and_alignment() {
    let arena = arena();
    let val_cells = [
        (TAG_INT, 0), // real zero (admitted!)
        (TAG_INT, 12),
        (TAG_INT, 16),
        (TAG_INT, 16),
        (TAG_INT, 0), // excluded hole
        (TAG_INT, 64),
        (TAG_INT, 64),
        (TAG_INT, 192),
        (TAG_INT, 256),
    ];
    let valid_cells = [
        (TAG_BOOL, 1), // admitted real zero
        (TAG_BOOL, 1),
        (TAG_BOOL, 1),
        (TAG_BOOL, 1),
        (TAG_BOOL, 0), // hole at [1, 1] (dense pos 4)
        (TAG_BOOL, 1),
        (TAG_BOOL, 1),
        (TAG_BOOL, 1),
        (TAG_BOOL, 1),
    ];
    // 9 positions, bit 4 cleared -> byte 0 = 0b1110_1111 = 0xef, byte 1 = 0x01
    let expected_mask = [0xef_u8, 0x01_u8];
    let shape_3x3 = [3_i64, 3_i64];
    let shape_2x3 = [2_i64, 3_i64];
    let shape_3x2 = [3_i64, 2_i64];
    // SAFETY: live arena for the duration of the test.
    unsafe {
        let values = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &val_cells),
            int_list(arena, &[3, 3]),
            3, // I64
            TAG_INT,
            0,
            0,
        );
        let valid = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &valid_cells),
            int_list(arena, &[3, 3]),
            7, // Bool
            TAG_BOOL,
            0,
            0,
        );
        // Valid 3x3 masked backing with real zero at [0, 0] and hole at [1, 1].
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                values,
                valid,
                3,
                8,
                8,
                shape_3x3.as_ptr(),
                2,
                expected_mask.as_ptr(),
                2,
            ),
            1
        );
        // Incompatible mask: hole marked valid.
        let wrong_mask = [0xff_u8, 0x01_u8];
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                values,
                valid,
                3,
                8,
                8,
                shape_3x3.as_ptr(),
                2,
                wrong_mask.as_ptr(),
                2,
            ),
            0
        );
        assert_ne!(__faber_clif_v1_masked_field_failure(arena), 0);
        // Wrong shape order ([2, 3] vs [3, 2], same capacity 6).
        let six_vals = &val_cells[..6];
        let six_valid = &valid_cells[..6];
        let v_3x2 = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, six_vals),
            int_list(arena, &[3, 2]),
            3,
            TAG_INT,
            0,
            0,
        );
        let m_3x2 = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, six_valid),
            int_list(arena, &[3, 2]),
            7,
            TAG_BOOL,
            0,
            0,
        );
        let mask_6 = [0xef_u8];
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                v_3x2,
                m_3x2,
                3,
                8,
                8,
                shape_2x3.as_ptr(),
                2,
                mask_6.as_ptr(),
                1,
            ),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                v_3x2,
                m_3x2,
                3,
                8,
                8,
                shape_3x2.as_ptr(),
                2,
                mask_6.as_ptr(),
                1,
            ),
            1
        );
        // Wrong values kind (expect f32 = 0 when i64 = 3).
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                values,
                valid,
                0,
                4,
                4,
                shape_3x3.as_ptr(),
                2,
                expected_mask.as_ptr(),
                2,
            ),
            0
        );
        // Zero-length axis shape [0] with empty mask.
        let empty_shape = [0_i64];
        let empty_v = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &[]),
            int_list(arena, &[0]),
            3,
            TAG_INT,
            0,
            0,
        );
        let empty_m = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &[]),
            int_list(arena, &[0]),
            7,
            TAG_BOOL,
            0,
            0,
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                empty_v,
                empty_m,
                3,
                8,
                8,
                empty_shape.as_ptr(),
                1,
                std::ptr::null(),
                0,
            ),
            1
        );
        // Noncanonical bool byte (2) rejected.
        if let super::TensorSlot::Dense(tensor) = super::host(arena).slot(valid) {
            if let super::Cells::Bool(values, _) = &mut *tensor.cells.borrow_mut() {
                values[4] = 2;
            }
        }
        assert_eq!(
            __faber_clif_v1_tensor_validate_masked_field(
                arena,
                values,
                valid,
                3,
                8,
                8,
                shape_3x3.as_ptr(),
                2,
                expected_mask.as_ptr(),
                2,
            ),
            0
        );
        assert_ne!(__faber_clif_v1_masked_field_failure(arena), 0);
    }
}

#[test]
fn compact_field_validator_checks_canonical_mapping_cardinality_limits() {
    let arena = arena();
    unsafe {
        let u8_cells = [(TAG_INT, 0), (TAG_INT, 26), (TAG_INT, 27)];
        let u8_buf = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &u8_cells),
            int_list(arena, &[3]),
            4, // DENSE_KIND_U8
            TAG_INT,
            0,
            0,
        );
        // Full u8 (limit=0) accepts all bytes including 27.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, u8_buf, 4, 3, 1, 1, 0),
            u8_buf
        );
        // Cardinality 27 rejects element 27.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, u8_buf, 4, 3, 1, 1, 27),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        // Cardinality 28 accepts 0, 26, and 27.
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, u8_buf, 4, 3, 1, 1, 28),
            u8_buf
        );

        let u32_cells = [(TAG_INT, 0), (TAG_INT, 511), (TAG_INT, 512)];
        let u32_buf = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &u32_cells),
            int_list(arena, &[3]),
            5, // DENSE_KIND_U32
            TAG_INT,
            0,
            0,
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, u32_buf, 5, 3, 4, 4, 512),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(arena, u32_buf, 5, 3, 4, 4, 513),
            u32_buf
        );

        // u64 cardinality limit > i64::MAX compares as unsigned.
        let high_val = (1_u64 << 63) + 10;
        let u64_cells = [(super::TAG_U64, 0), (super::TAG_U64, high_val as i64)];
        let u64_buf = __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &u64_cells),
            int_list(arena, &[2]),
            6, // DENSE_KIND_U64
            super::TAG_U64,
            0,
            0,
        );
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(
                arena,
                u64_buf,
                6,
                2,
                8,
                8,
                high_val as i64
            ),
            0
        );
        assert_ne!(__faber_clif_v1_compact_field_failure(arena), 0);
        assert_eq!(
            __faber_clif_v1_tensor_validate_compact_field(
                arena,
                u64_buf,
                6,
                2,
                8,
                8,
                (high_val + 1) as i64
            ),
            u64_buf
        );
    }
}
