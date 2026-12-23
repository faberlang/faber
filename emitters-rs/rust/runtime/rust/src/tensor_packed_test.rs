//! Tests for the bit-packed `tensor<uK|iK, …>` carrier: LSB-first 32-bit
//! words, row padding, sign extension, trailing-pad zeroing, the zero-copy
//! view contract and the words/bytes export routes.

use crate::tensor_packed::{PackedNative, TensorPacked};

#[test]
fn word_count_matches_packed_tensor_word_count() {
    // One word, two words and three words per element, row-padded.
    assert_eq!(TensorPacked::word_count(&[4], 1).unwrap(), 1);
    assert_eq!(TensorPacked::word_count(&[2, 8], 6).unwrap(), 4);
    assert_eq!(TensorPacked::word_count(&[3], 24).unwrap(), 3);
    assert_eq!(TensorPacked::word_count(&[2, 3], 48).unwrap(), 10);
    assert_eq!(TensorPacked::word_count(&[2, 3], 63).unwrap(), 12);
    assert_eq!(TensorPacked::word_count(&[2, 0], 63).unwrap(), 0);
    assert!(TensorPacked::word_count(&[1], 63).is_ok());
}

#[test]
fn zeros_and_index_round_trip_small_widths() {
    let mut t = TensorPacked::zeros(6, &[2, 8]).unwrap();
    assert_eq!(t.element_count(), 16);
    assert_eq!(t.bits(), 6);
    t.index_set::<u8>(&[0, 1], 42);
    t.index_set::<u8>(&[1, 7], 63);
    assert_eq!(t.index_get::<u8>(&[0, 1]), 42);
    assert_eq!(t.index_get::<u8>(&[1, 7]), 63);
    assert_eq!(t.index_get::<u8>(&[0, 0]), 0);
    assert_eq!(t.accipe::<u8>(&[1, 7]).unwrap(), Some(63u8));
    assert_eq!(t.accipe_checked::<u8>(&[1, 7]).unwrap(), Some(63u8));
}

#[test]
fn signed_widths_sign_extend_on_read() {
    let mut t = TensorPacked::zeros(2, &[3]).unwrap();
    t.index_set::<i8>(&[0], -2);
    t.index_set::<i8>(&[2], 1);
    assert_eq!(t.index_get::<i8>(&[0]), -2);
    assert_eq!(t.index_get::<i8>(&[2]), 1);
    assert_eq!(t.index_get::<i8>(&[1]), 0);

    let mut wide = TensorPacked::zeros(48, &[2, 3]).unwrap();
    wide.index_set::<i64>(&[0, 2], -140_737_488_355_328);
    wide.index_set::<i64>(&[1, 0], 140_737_488_355_327);
    assert_eq!(wide.index_get::<i64>(&[0, 2]), -140_737_488_355_328);
    assert_eq!(wide.index_get::<i64>(&[1, 0]), 140_737_488_355_327);
}

#[test]
fn wide_widths_pack_and_unpack_across_word_boundaries() {
    // 63-bit elements straddle three words: [2, 3] rows of 189 bits pad to
    // six words each.
    let mut t = TensorPacked::zeros(63, &[2, 3]).unwrap();
    assert_eq!(TensorPacked::word_count(&[2, 3], 63).unwrap(), 12);
    t.index_set::<u64>(&[0, 0], u64::from(u32::MAX) | (1u64 << 62));
    t.index_set::<u64>(&[0, 1], (1u64 << 62) | 1);
    t.index_set::<u64>(&[1, 2], 9_223_372_036_854_775_807);
    assert_eq!(
        t.index_get::<u64>(&[0, 0]),
        u64::from(u32::MAX) | (1u64 << 62)
    );
    assert_eq!(t.index_get::<u64>(&[0, 1]), (1u64 << 62) | 1);
    assert_eq!(t.index_get::<u64>(&[1, 2]), 9_223_372_036_854_775_807);
    assert_eq!(t.index_get::<u64>(&[1, 0]), 0);

    // A 34-bit width crosses one word boundary mid-element.
    let mut mid = TensorPacked::zeros(34, &[4]).unwrap();
    for column in 0..4u64 {
        mid.index_set::<u64>(&[column as i64], (1u64 << 33) | column);
    }
    for column in 0..4u64 {
        assert_eq!(
            mid.index_get::<u64>(&[column as i64]),
            (1u64 << 33) | column
        );
    }
}

#[test]
fn from_flat_builds_rows_and_trailing_padding_stays_zero() {
    let data = [63u8; 16];
    let t = TensorPacked::from_flat(6, &data, &[2, 8]).unwrap();
    let words = t.to_words().unwrap();
    // Row 0: bits 0..48 all ones; the pad bits 48..63 of word 1 are zero.
    assert_eq!(
        words,
        vec![0xFFFF_FFFF, 0x0000_FFFF, 0xFFFF_FFFF, 0x0000_FFFF]
    );
    assert_eq!(t.index_get::<u8>(&[1, 7]), 63);
}

#[test]
fn from_words_masks_row_padding_bits() {
    let words = vec![0xFFFF_FFFF; 4];
    let t = TensorPacked::from_words(words, 6, false, &[2, 8]).unwrap();
    let exported = t.to_words().unwrap();
    // The dirty pad bits of each row's last word are zeroed on construction.
    assert_eq!(
        exported,
        vec![0xFFFF_FFFF, 0x0000_FFFF, 0xFFFF_FFFF, 0x0000_FFFF]
    );
    assert!(TensorPacked::from_words(vec![0; 3], 6, false, &[2, 8]).is_err());
}

#[test]
fn to_b8_bytes_and_from_b8_bytes_round_trip_per_word_endian() {
    let mut t = TensorPacked::zeros(6, &[2, 8]).unwrap();
    t.index_set::<u8>(&[0, 1], 42);
    t.index_set::<u8>(&[1, 7], 63);
    let le = t.to_b8_bytes(false).unwrap();
    let be = t.to_b8_bytes(true).unwrap();
    assert_eq!(le.len(), 16);
    assert_ne!(le, be);
    let back_le = TensorPacked::from_b8_bytes(&le, 6, false, &[2, 8], false).unwrap();
    assert_eq!(back_le.index_get::<u8>(&[0, 1]), 42);
    assert_eq!(back_le.index_get::<u8>(&[1, 7]), 63);
    let back_be = TensorPacked::from_b8_bytes(&be, 6, false, &[2, 8], true).unwrap();
    assert_eq!(back_be.index_get::<u8>(&[0, 1]), 42);
    assert_eq!(back_be.index_get::<u8>(&[1, 7]), 63);
    assert!(TensorPacked::from_b8_bytes(&le[..15], 6, false, &[2, 8], false).is_err());
}

#[test]
fn planata_flattens_in_row_major_order() {
    let mut t = TensorPacked::zeros(4, &[2, 3]).unwrap();
    for row in 0..2i64 {
        for column in 0..3i64 {
            t.index_set::<u8>(&[row, column], (row * 3 + column) as u8 + 1);
        }
    }
    assert_eq!(t.planata::<u8>().unwrap(), vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn crea_fills_and_zeros_zero_extent_shapes() {
    let filled = TensorPacked::crea::<u8>(6, &[2, 3], 42).unwrap();
    for row in 0..2i64 {
        for column in 0..3i64 {
            assert_eq!(filled.index_get::<u8>(&[row, column]), 42);
        }
    }
    let zero_extent = TensorPacked::zeros(63, &[2, 0]).unwrap();
    assert_eq!(zero_extent.element_count(), 0);
    assert_eq!(zero_extent.to_words().unwrap(), Vec::<u32>::new());
    assert_eq!(zero_extent.planata::<u64>().unwrap(), Vec::<u64>::new());
    let filled_zero_extent = TensorPacked::crea::<u8>(6, &[0, 8], 7).unwrap();
    assert_eq!(filled_zero_extent.to_words().unwrap(), Vec::<u32>::new());
}

#[test]
fn reshape_keeps_inner_extent_zero_copy_and_refuses_layout_changes() {
    let mut src = TensorPacked::zeros(6, &[2, 2, 8]).unwrap();
    src.index_set::<u8>(&[1, 0, 3], 42);
    let view = src.reshape(&[1, 4, 8]).unwrap();
    assert_eq!(view.index_get::<u8>(&[0, 2, 3]), 42);
    // The view shares the word stream: a later write through the source is
    // visible through the view.
    src.index_set::<u8>(&[0, 0, 0], 9);
    assert_eq!(view.index_get::<u8>(&[0, 0, 0]), 9);

    // Same element count, different inner extent: refused, never repacked.
    let error = src.reshape(&[8, 2, 2]).unwrap_err();
    assert_eq!(error, "tensor reshape requires a layout-preserving view");
    // A rank change that keeps the inner extent is the same zero-copy rule.
    let two_d = src.reshape(&[4, 8]).unwrap();
    assert_eq!(two_d.index_get::<u8>(&[2, 3]), 42);
    // Count mismatch reports the count fault.
    assert_eq!(
        src.reshape(&[1, 2, 8]).unwrap_err(),
        crate::contract::tensor::ERR_FORMA_RESHAPE_COUNT
    );
}

#[test]
fn reshape_with_holes_resolves_one_extent() {
    let mut src = TensorPacked::zeros(6, &[2, 2, 8]).unwrap();
    src.index_set::<u8>(&[1, 0, 3], 42);
    let view = src.reshape_with_holes(&[Some(1), None, Some(8)]).unwrap();
    assert_eq!(view.magnitudines(), vec![1, 4, 8]);
    assert_eq!(view.index_get::<u8>(&[0, 2, 3]), 42);
}

#[test]
fn sectio_slices_outer_axes_zero_copy() {
    let mut src = TensorPacked::zeros(6, &[4, 8]).unwrap();
    src.index_set::<u8>(&[1, 3], 42);
    src.index_set::<u8>(&[2, 0], 7);
    let half = src.sectio(0, 2).unwrap();
    assert_eq!(half.magnitudines(), vec![2, 8]);
    assert_eq!(half.index_get::<u8>(&[1, 3]), 42);
    let strided = src.sectio_strided(0, 4, 2).unwrap();
    assert_eq!(strided.magnitudines(), vec![2, 8]);
    assert_eq!(strided.index_get::<u8>(&[1, 0]), 7);
    // Writes stay refused through views, like the dense carrier.
    let mut mutable_half = half;
    assert!(mutable_half.ponde::<u8>(&[0, 0], 1).is_err());
    assert!(src.sectio(2, 5).is_err());
    assert!(src.sectio_strided(0, 2, 0).is_err());
}

#[test]
fn sectio_nd_refuses_partial_inner_axis_slices() {
    let src = TensorPacked::zeros(6, &[2, 8]).unwrap();
    let error = src
        .sectio_nd_strided(&[0, 0], &[2, 4], &[1, 1], &[true, true], &[false, false])
        .unwrap_err();
    assert_eq!(
        error,
        crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
    // A rank disagreement refuses by name.
    assert!(
        src.sectio_nd_strided(&[0], &[2], &[1], &[true], &[false])
            .is_err()
    );
}

#[test]
fn transpose_rank2_is_refused() {
    let t = TensorPacked::zeros(6, &[2, 8]).unwrap();
    assert_eq!(
        t.transpose_rank2().unwrap_err(),
        "tensor transpose view is invalid"
    );
}

#[test]
fn invalid_indices_refuse_with_the_shared_faults() {
    let mut t = TensorPacked::zeros(6, &[2, 8]).unwrap();
    assert!(t.accipe::<u8>(&[-1, 0]).is_err());
    assert!(t.accipe::<u8>(&[0]).is_err());
    assert!(t.accipe::<u8>(&[2, 0]).is_err());
    assert!(t.ponde::<u8>(&[0, 8], 1).is_err());
    assert!(t.ponde::<u8>(&[0, -1], 1).is_err());
}

#[test]
fn dense_read_decodes_a_fresh_native_copy() {
    let mut t = TensorPacked::zeros(6, &[2, 8]).unwrap();
    t.index_set::<u8>(&[1, 2], 42);
    let read = t.dense_read::<u8>().expect("dense read");
    assert_eq!(read.shape(), &[2, 8]);
    assert_eq!(read.at(10), 42);
}

#[test]
fn packed_native_carriers_cover_every_band() {
    assert!(!u8::SIGNED && !u16::SIGNED && !u32::SIGNED && !u64::SIGNED);
    assert!(i8::SIGNED && i16::SIGNED && i32::SIGNED && i64::SIGNED);
    assert_eq!(u8::from_exact(63), 63);
    assert_eq!(i8::from_exact(-32), -32);
    assert_eq!(u8::to_exact(42), 42);
    assert_eq!(i64::to_exact(-1), -1);
}

#[test]
fn ponde_overwrites_replace_the_old_bits() {
    // Overwriting a nonzero cell must replace its bits, not OR onto them.
    let mut t = TensorPacked::crea::<u8>(6, &[2, 3], 42).unwrap();
    t.index_set::<u8>(&[0, 1], 1);
    assert_eq!(t.index_get::<u8>(&[0, 1]), 1);
    t.index_set::<u8>(&[1, 2], 63);
    t.index_set::<u8>(&[1, 2], 0);
    assert_eq!(t.index_get::<u8>(&[1, 2]), 0);
    // from_flat-built words overwrite the same way.
    let mut flat = TensorPacked::from_flat::<u8>(6, &[7, 7, 7, 7, 7, 7], &[2, 3]).unwrap();
    flat.index_set::<u8>(&[0, 0], 1);
    assert_eq!(flat.planata::<u8>().unwrap(), vec![1, 7, 7, 7, 7, 7]);

    // Widths above one word clear every spanned word, upper words included.
    let mut wide = TensorPacked::from_flat::<u64>(40, &[5, 40, 41, 42], &[1, 4]).unwrap();
    wide.index_set::<u64>(&[0, 1], 0);
    assert_eq!(wide.planata::<u64>().unwrap(), vec![5, 0, 41, 42]);
    wide.index_set::<u64>(&[0, 2], (1 << 39) + 3);
    assert_eq!(
        wide.planata::<u64>().unwrap(),
        vec![5, 0, (1 << 39) + 3, 42]
    );
    assert_eq!(wide.index_get::<u64>(&[0, 2]), (1 << 39) + 3);
    // A second overwrite of the same wide cell replaces it.
    wide.index_set::<u64>(&[0, 2], 9);
    assert_eq!(wide.planata::<u64>().unwrap(), vec![5, 0, 9, 42]);
}

#[test]
fn sectio_maps_outer_axes_by_row_major_strides() {
    let mut t = TensorPacked::zeros(6, &[4, 2, 8]).unwrap();
    for i in 0..4i64 {
        for j in 0..2i64 {
            for k in 0..8i64 {
                t.index_set::<u8>(&[i, j, k], (i * 16 + j * 8 + k) as u8);
            }
        }
    }
    // A rank-3 slice maps its outer axes by row strides, not by one row each.
    let v = t.sectio(1, 4).unwrap();
    assert_eq!(v.magnitudines(), vec![3, 2, 8]);
    for i in 0..3i64 {
        for j in 0..2i64 {
            for k in 0..8i64 {
                assert_eq!(
                    v.index_get::<u8>(&[i, j, k]),
                    t.index_get::<u8>(&[1 + i, j, k])
                );
            }
        }
    }
    assert_ne!(v.index_get::<u8>(&[0, 1, 0]), v.index_get::<u8>(&[1, 0, 0]));
    // A strided axis-0 slice composes its step through the same stride.
    let s = t.sectio_strided(1, 4, 2).unwrap();
    assert_eq!(s.magnitudines(), vec![2, 2, 8]);
    for i in 0..2i64 {
        for j in 0..2i64 {
            for k in 0..8i64 {
                assert_eq!(
                    s.index_get::<u8>(&[i, j, k]),
                    t.index_get::<u8>(&[1 + 2 * i, j, k])
                );
            }
        }
    }
    // Rank 4: the outermost stride is the product of the inner outer extents.
    let data: Vec<u8> = (0..48u8).collect();
    let t4 = TensorPacked::from_flat::<u8>(8, &data, &[2, 3, 2, 4]).unwrap();
    let v4 = t4.sectio(1, 2).unwrap();
    assert_eq!(v4.magnitudines(), vec![1, 3, 2, 4]);
    for b in 0..3i64 {
        for c in 0..2i64 {
            for d in 0..4i64 {
                assert_eq!(
                    v4.index_get::<u8>(&[0, b, c, d]),
                    t4.index_get::<u8>(&[1, b, c, d])
                );
            }
        }
    }
}

#[test]
fn reshape_of_a_view_refuses_outer_regrouping() {
    let mut src = TensorPacked::zeros(6, &[4, 2, 8]).unwrap();
    src.index_set::<u8>(&[1, 1, 0], 42);
    let view = src.sectio(0, 2).unwrap();
    // Its own shape back is the admitted no-op.
    let same = view.reshape(&[2, 2, 8]).unwrap();
    assert_eq!(same.index_get::<u8>(&[1, 1, 0]), 42);
    // Regrouping the outer axes would desync the view's axes: refused.
    assert_eq!(
        view.reshape(&[4, 8]).unwrap_err(),
        "tensor reshape requires a layout-preserving view"
    );
    assert_eq!(
        view.reshape(&[1, 2, 2, 8]).unwrap_err(),
        "tensor reshape requires a layout-preserving view"
    );
}

#[test]
fn sectio_nd_drops_axes_like_the_dense_carrier() {
    let data: Vec<u8> = (0..64u8).collect();
    let t = TensorPacked::from_flat::<u8>(6, &data, &[4, 2, 8]).unwrap();
    // A dropped non-leading outer axis fixes its start as a constant row
    // offset instead of being silently ignored.
    let v = t
        .sectio_nd_strided(
            &[0, 1, 0],
            &[2, 2, 8],
            &[1, 1, 1],
            &[true, false, true],
            &[false, false, false],
        )
        .unwrap();
    assert_eq!(v.magnitudines(), vec![2, 8]);
    for i in 0..2i64 {
        for k in 0..8i64 {
            assert_eq!(v.index_get::<u8>(&[i, k]), t.index_get::<u8>(&[i, 1, k]));
        }
    }

    let flat: Vec<u8> = (0..32u8).collect();
    let t2 = TensorPacked::from_flat::<u8>(6, &flat, &[4, 8]).unwrap();
    // The inclusive end of a kept axis 0 counts, like the dense carrier.
    let inc = t2
        .sectio_nd_strided(&[1, 0], &[2, 8], &[1, 1], &[true, true], &[true, false])
        .unwrap();
    assert_eq!(inc.magnitudines(), vec![2, 8]);
    for i in 0..2i64 {
        for k in 0..8i64 {
            assert_eq!(
                inc.index_get::<u8>(&[i, k]),
                t2.index_get::<u8>(&[1 + i, k])
            );
        }
    }
    // A dropped axis 0 leaves rank 1 like the dense carrier, not a
    // length-1 axis.
    let dropped = t2
        .sectio_nd_strided(&[1, 0], &[2, 8], &[1, 1], &[false, true], &[false, false])
        .unwrap();
    assert_eq!(dropped.magnitudines(), vec![8]);
    for k in 0..8i64 {
        assert_eq!(dropped.index_get::<u8>(&[k]), t2.index_get::<u8>(&[1, k]));
    }
    // Dropping the inner axis changes the row layout: refused.
    let err = t2
        .sectio_nd_strided(&[0, 2], &[4, 3], &[1, 1], &[true, false], &[false, false])
        .unwrap_err();
    assert_eq!(err, crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE);
    // A full-range strided inner slice is refused too, not just a partial one.
    let strided_err = t2
        .sectio_nd_strided(&[0, 0], &[4, 8], &[1, 2], &[true, true], &[false, false])
        .unwrap_err();
    assert_eq!(
        strided_err,
        crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
    // A kept non-leading outer axis stays refused, as before.
    let kept_err = t
        .sectio_nd_strided(
            &[0, 0, 0],
            &[2, 2, 8],
            &[1, 1, 1],
            &[true, true, true],
            &[false, false, false],
        )
        .unwrap_err();
    assert_eq!(
        kept_err,
        crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
}

#[test]
fn sectio_of_rank_one_refuses_partial_inner_slices() {
    let data: Vec<u8> = (0..8u8).collect();
    let t = TensorPacked::from_flat::<u8>(6, &data, &[8]).unwrap();
    // The whole axis is the only rank-1 row-layout no-op.
    let whole = t.sectio(0, 8).unwrap();
    assert_eq!(whole.magnitudines(), vec![8]);
    assert_eq!(whole.index_get::<u8>(&[5]), 5);
    assert_eq!(
        t.sectio(0, 4).unwrap_err(),
        crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
    assert_eq!(
        t.sectio_strided(0, 8, 2).unwrap_err(),
        crate::contract::tensor::ERR_FORMA_LAYOUT_NOT_VIEWABLE
    );
}

#[test]
fn from_flat_and_hole_solvers_accept_zero_inner_extents() {
    // A zero inner extent is a valid zero-extent shape, not a chunks(0) panic.
    let zero_inner = TensorPacked::from_flat::<u8>(6, &[], &[2, 0]).unwrap();
    assert_eq!(zero_inner.element_count(), 0);
    assert_eq!(zero_inner.planata::<u8>().unwrap(), Vec::<u8>::new());
    let zero_rows = TensorPacked::from_flat::<u8>(6, &[], &[0, 5]).unwrap();
    assert_eq!(zero_rows.element_count(), 0);
    // A hole on the inner axis is solved from the element count.
    let holed =
        TensorPacked::from_flat_with_holes::<u8>(6, &[1, 2, 3, 4, 5, 6, 7, 8], &[Some(2), None])
            .unwrap();
    assert_eq!(holed.magnitudines(), vec![2, 4]);
    assert_eq!(holed.planata::<u8>().unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    // An inner hole with no elements resolves to a zero extent.
    let empty = TensorPacked::from_flat_with_holes::<u8>(6, &[], &[Some(2), None]).unwrap();
    assert_eq!(empty.magnitudines(), vec![2, 0]);
    // The reshape hole solver takes inner holes too.
    let reshaped = zero_inner.reshape_with_holes(&[Some(2), None]).unwrap();
    assert_eq!(reshaped.magnitudines(), vec![2, 0]);
    let flat_hole = holed.reshape_with_holes(&[None, Some(4)]).unwrap();
    assert_eq!(flat_hole.magnitudines(), vec![2, 4]);
    assert_eq!(flat_hole.index_get::<u8>(&[1, 3]), 8);
    // An outer hole resolves from the element count as before.
    let data: Vec<u8> = (0..32u8).collect();
    let outer_hole = TensorPacked::from_flat_with_holes::<u8>(6, &data, &[None, Some(8)]).unwrap();
    assert_eq!(outer_hole.magnitudines(), vec![4, 8]);
    assert_eq!(outer_hole.index_get::<u8>(&[3, 7]), 31);
}

#[test]
fn index_slice_nd_views_outer_slices_and_traps_by_fault_class() {
    let data: Vec<u8> = (0..24u8).collect();
    let t = TensorPacked::from_flat::<u8>(8, &data, &[4, 6]).unwrap();
    // A kept leading outer slice: zero copy, row view, sharing storage.
    let view = t.index_slice_nd(&[1, 0], &[3, 6], &[1, 1], &[true, true], &[false, false]);
    assert_eq!(view.magnitudines(), vec![2, 6]);
    assert!(view.shares_storage_with(&t));
    assert_eq!(view.index_get::<u8>(&[0, 0]), 6);
    assert_eq!(view.index_get::<u8>(&[1, 5]), 17);
    // A step advances the row map.
    let strided = t.index_slice_nd(&[0, 0], &[4, 6], &[2, 1], &[true, true], &[false, false]);
    assert_eq!(strided.magnitudines(), vec![2, 6]);
    assert_eq!(strided.index_get::<u8>(&[1, 0]), 12);
    // A dropped leading axis fixes its start and leaves a rank-1 row.
    let dropped = t.index_slice_nd(&[3, 0], &[4, 6], &[1, 1], &[false, true], &[false, false]);
    assert_eq!(dropped.magnitudines(), vec![6]);
    assert_eq!(dropped.index_get::<u8>(&[0]), 18);
    assert_eq!(dropped.index_get::<u8>(&[5]), 23);
    let bounds_text = crate::contract::tensor::ERR_SECTIO_INVALID_SLICE_BOUNDS;
    let index_text = crate::contract::tensor::ERR_INDEX_OUT_OF_BOUNDS;
    let layout_text = "tensor slice view crosses packed row padding";
    // A formatted panic carries a `String` payload.
    let trap_text = |panic: Box<dyn std::any::Any + Send>| {
        if let Some(text) = panic.downcast_ref::<String>() {
            text.clone()
        } else {
            panic
                .downcast_ref::<&str>()
                .copied()
                .expect("traps carry str text")
                .to_owned()
        }
    };
    // Rank mismatch traps with the slice-bounds text.
    let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = t.index_slice_nd(&[0], &[4], &[1], &[true], &[false]);
    }))
    .err()
    .expect("rank mismatch traps");
    assert_eq!(trap_text(mismatch), bounds_text);
    // Out-of-range and reversed bounds trap with the index text.
    for (starts, ends) in [(&[0, 0][..], &[5, 6][..]), (&[2, 0][..], &[1, 6][..])] {
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = t.index_slice_nd(starts, ends, &[1, 1], &[true, true], &[false, false]);
        }))
        .err()
        .expect("bad bounds trap");
        assert_eq!(trap_text(panic), index_text);
    }
    // A partial inner-axis slice is a layout refusal with its own text.
    let layout = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = t.index_slice_nd(&[0, 0], &[4, 3], &[1, 1], &[true, true], &[false, false]);
    }))
    .err()
    .expect("inner-axis repack traps");
    assert_eq!(trap_text(layout), layout_text);
    // Dropping the packed inner axis must fail with the same slice fault.
    let dropped_inner = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = t.index_slice_nd(&[0, 0], &[4, 1], &[1, 1], &[true, false], &[false, false]);
    }))
    .err()
    .expect("dropping inner axis traps");
    assert_eq!(trap_text(dropped_inner), layout_text);
}

#[test]
fn reple_fills_every_row_and_keeps_padding_zeroed() {
    // 5 columns of 6 bits fill 30 of a row word's 32 bits; the top padding
    // bits must stay zero after the fill.
    let mut t = TensorPacked::zeros(6, &[3, 5]).unwrap();
    t.reple::<u8>(63).unwrap();
    assert_eq!(t.to_words().unwrap(), vec![0x3FFF_FFFF; 3]);
    assert_eq!(t.planata::<u8>().unwrap(), vec![63u8; 15]);
    // A signed fill packs its two's-complement pattern.
    let mut signed = TensorPacked::zeros(8, &[2, 2]).unwrap();
    signed.reple::<i8>(-1).unwrap();
    assert_eq!(signed.planata::<i8>().unwrap(), vec![-1i8; 4]);
    // A view receiver is read-only, like the dense carrier.
    let base = TensorPacked::from_flat::<u8>(8, &[1, 2, 3, 4], &[2, 2]).unwrap();
    let mut view = base.sectio(0, 1).unwrap();
    assert_eq!(
        view.reple::<u8>(9),
        Err(crate::contract::tensor::ERR_TENSOR_EDGE_READ_ONLY)
    );
    // The base storage is untouched by the refused fill.
    assert_eq!(base.planata::<u8>().unwrap(), vec![1, 2, 3, 4]);
}

#[test]
fn dense_sum_exact_folds_signed_and_unsigned_widths_exactly() {
    // Signed widths sign-extend at the unpack: negatives fold negative.
    let signed = TensorPacked::from_flat::<i8>(8, &[-3i8, 5, -120, 118], &[2, 2]).unwrap();
    assert_eq!(signed.dense_sum_exact(), Ok(0));
    assert_eq!(signed.summa_exacta(), Ok(0));
    // Unsigned widths fold into the ether above i64::MAX.
    let unsigned = TensorPacked::from_flat::<u64>(64, &[u64::MAX, 0, 0, 0], &[2, 2]).unwrap();
    assert_eq!(unsigned.dense_sum_exact(), Ok(i128::from(u64::MAX)));
    // The empty tensor sums to zero.
    let empty = TensorPacked::zeros(8, &[0, 3]).unwrap();
    assert_eq!(empty.summa_exacta(), Ok(0));
    // A view receiver reads its own rows only, mapped through the view.
    let base = TensorPacked::from_flat::<i8>(8, &[1i8, 2, 3, 4], &[2, 2]).unwrap();
    let view = base.sectio(1, 2).unwrap();
    assert_eq!(view.dense_sum_exact(), Ok(7));
    // A partial beyond the ether traps `integer overflow`, as the emitted
    // exact loop does.
    let wide = TensorPacked::from_flat::<u64>(64, &[u64::MAX, u64::MAX], &[2]).unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = wide.summa_exacta();
    }))
    .err()
    .expect("ether overflow traps");
    let text = if let Some(text) = panic.downcast_ref::<String>() {
        text.clone()
    } else {
        panic
            .downcast_ref::<&str>()
            .copied()
            .expect("traps carry str text")
            .to_owned()
    };
    assert_eq!(text, "integer overflow");
}

#[test]
fn snapshot_flat_matches_index_get_for_every_position() {
    let data: Vec<u8> = (0..24u8).collect();
    let t = TensorPacked::from_flat::<u8>(8, &data, &[4, 6]).unwrap();
    let flat = t.snapshot_flat::<u8>().expect("unviewed tensor snapshots");
    assert_eq!(flat, data);
    for row in 0..4i64 {
        for column in 0..6i64 {
            let flat_index = (row * 6 + column) as usize;
            assert_eq!(flat[flat_index], t.index_get::<u8>(&[row, column]));
        }
    }
    // A view snapshots its own logical order through the row map.
    let strided = t.sectio_strided(0, 4, 2).unwrap();
    let view_flat = strided.snapshot_flat::<u8>().expect("views snapshot");
    assert_eq!(view_flat, vec![0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]);
}

#[test]
fn shares_storage_with_distinguishes_clones_from_copies() {
    let t = TensorPacked::from_flat::<u8>(8, &[1, 2, 3, 4], &[2, 2]).unwrap();
    // A clone shares the word stream; a fresh tensor never does.
    assert!(t.shares_storage_with(&t.clone()));
    assert!(t.shares_storage_with(&t.reshape(&[2, 2]).unwrap()));
    assert!(!t.shares_storage_with(&TensorPacked::zeros(8, &[2, 2]).unwrap()));
    // A view keeps sharing its base's words.
    let view = t.sectio(0, 1).unwrap();
    assert!(view.shares_storage_with(&t));
}

#[test]
fn expanded_composes_row_slices_and_rejects_inner_broadcast() {
    let mut base = TensorPacked::zeros(6, &[2, 3]).unwrap();
    base.index_set::<u8>(&[1, 2], 42);
    let slice = base.sectio(1, 2).unwrap();
    let wide = slice.expanded(&[4, 3]).unwrap();
    assert!(wide.shares_storage_with(&base));
    assert_eq!(wide.index_get::<u8>(&[3, 2]), 42);
    base.index_set::<u8>(&[1, 2], 9);
    assert_eq!(wide.index_get::<u8>(&[0, 2]), 9);
    assert!(slice.expanded(&[4, 4]).is_err());
    let scalar_row = TensorPacked::zeros(6, &[1]).unwrap();
    assert!(scalar_row.expanded(&[3]).is_err());
}
