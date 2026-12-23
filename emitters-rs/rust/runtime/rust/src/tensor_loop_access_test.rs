use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use super::{
    ERR_ACCIPE_INVALID_INDEX, ERR_PONDE_INVALID_INDEX, Tensor, TensorEdgePolicy, TensorLaneSet,
    TensorLoopAccess,
};

/// The lane accessors' debug-assert text: an out-of-range lane index is a
/// compiler bug in the admitting loop, never a user fault.
const ERR_LANE_INDEX_OUTSIDE_SHAPE: &str = crate::tensor_loop_access::ERR_LANE_INDEX_OUTSIDE_SHAPE;

#[test]
fn split_rank_two_returns_shape_truncated_row_slices_and_writes_land() {
    let source = Tensor::structa(vec![3_i32, 5, 8, 13, 21, 34], &[2, 3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 6], &[2, 3]).expect("destination shape");
    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            let (src, dst, w) = access.split_rank_two();
            assert_eq!(w, 3);
            assert_eq!(src, &[3, 5, 8, 13, 21, 34]);
            // Row slices index as `&src[row * w..][..w]`; a store through the
            // destination slice lands in the underlying tensor.
            let down = &src[1 * w..][..w];
            let out = &mut dst[0 * w..][..w];
            out[2] = down[1];
        }
    ));
    assert_eq!(
        destination.planata().expect("dense result"),
        vec![0, 0, 21, 0, 0, 0]
    );
}

#[test]
fn split_rank_two_panics_with_the_lane_fault_outside_rank_two() {
    let source = Tensor::structa(vec![3_i32, 5, 8, 13], &[4]).expect("source shape");
    let mut destination = Tensor::structa(vec![1_i32; 4], &[4]).expect("destination shape");
    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            let fault = catch_unwind(AssertUnwindSafe(|| {
                let _ = access.split_rank_two();
            }))
            .expect_err("rank one must panic");
            let message = if let Some(text) = fault.downcast_ref::<String>() {
                text.clone()
            } else if let Some(text) = fault.downcast_ref::<&str>() {
                (*text).to_owned()
            } else {
                panic!("panic carries text");
            };
            assert_eq!(message, ERR_LANE_INDEX_OUTSIDE_SHAPE);
        }
    ));
}

#[test]
fn dense_rank_one_loop_maps_and_copies_exact_typed_values() {
    let source = Tensor::structa(vec![3_i32, 5, 8, 13], &[4]).expect("source shape");
    let mut destination = Tensor::structa(vec![1_i32; 4], &[4]).expect("destination shape");
    let mut calls = 0;

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            assert_eq!(access.shape(), &[4]);
            for index in 0..access.shape()[0] {
                let index = i64::try_from(index).expect("small index");
                access.destination_set(
                    &[index],
                    access.source_get(&[index]) * 2 + access.destination_get(&[index]),
                );
                calls += 1;
            }
        }
    ));

    assert_eq!(calls, 4);
    assert_eq!(
        destination.planata().expect("dense result"),
        vec![7, 11, 17, 27]
    );
    assert_eq!(
        source.planata().expect("source remains unchanged"),
        vec![3, 5, 8, 13]
    );
}

#[test]
fn dense_rank_two_loop_copies_by_coordinates() {
    let source = Tensor::structa(vec![1_u16, 2, 3, 4, 5, 6], &[2, 3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_u16; 6], &[2, 3]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            assert_eq!(access.shape(), &[2, 3]);
            for row in 0..2 {
                for column in 0..3 {
                    let index = [row, column];
                    access.destination_set(&index, access.source_get(&index));
                }
            }
        }
    ));

    assert_eq!(
        destination.planata().expect("dense result"),
        vec![1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn shared_storage_declines_without_running_or_changing_the_body() {
    let source = Tensor::structa(vec![2_i32, 4, 6], &[3]).expect("source shape");
    let mut destination = source.clone();
    let mut called = false;

    assert!(!TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            called = true;
            access.destination_set(&[0], 99);
        }
    ));

    assert!(!called);
    assert_eq!(
        source.planata().expect("shared data unchanged"),
        vec![2, 4, 6]
    );
}

#[test]
fn shape_mismatch_declines_without_modifying_destination() {
    let source = Tensor::structa(vec![1_i32, 2, 3], &[3]).expect("source shape");
    let mut destination = Tensor::structa(vec![7_i32, 8], &[2]).expect("destination shape");
    let mut called = false;

    assert!(!TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |_| called = true
    ));

    assert!(!called);
    assert_eq!(
        destination.planata().expect("destination unchanged"),
        vec![7, 8]
    );
}

#[test]
fn shifted_permuted_expanded_and_offset_views_decline_and_keep_index_semantics() {
    let base = Tensor::structa(vec![10_i32, 20, 30], &[3]).expect("base shape");
    let shifted = base.shift(&[1]).expect("shifted view");
    let mut same_shape = Tensor::structa(vec![0_i32; 3], &[3]).expect("destination shape");
    assert_declines(&shifted, &mut same_shape);
    assert_eq!(shifted.index_get(&[0]), 20);
    assert_eq!(shifted.index_get(&[1]), 30);

    let matrix = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("matrix shape");
    let transposed = matrix.transpose_rank2().expect("transposed view");
    let mut transposed_shape = Tensor::structa(vec![0_i32; 6], &[3, 2]).expect("destination shape");
    assert_declines(&transposed, &mut transposed_shape);
    assert_eq!(transposed.index_get(&[0, 1]), 4);

    let singleton = Tensor::structa(vec![7_i32], &[1]).expect("singleton shape");
    let expanded = singleton.expanded(&[3]).expect("expanded view");
    let mut expanded_shape = Tensor::structa(vec![0_i32; 3], &[3]).expect("destination shape");
    assert_declines(&expanded, &mut expanded_shape);
    assert_eq!(expanded.index_get(&[0]), 7);
    assert_eq!(expanded.index_get(&[2]), 7);

    let logical = matrix
        .shift(&[1, 0])
        .expect("shifted view")
        .limes(TensorEdgePolicy::Wrap)
        .expect("resolved logical view");
    let mut logical_shape = Tensor::structa(vec![0_i32; 6], &[2, 3]).expect("destination shape");
    assert_declines(&logical, &mut logical_shape);
    assert_eq!(logical.index_get(&[0, 0]), 4);

    let offset = base.sectio(1, 3).expect("offset slice");
    let mut offset_shape = Tensor::structa(vec![0_i32; 2], &[2]).expect("destination shape");
    assert_declines(&offset, &mut offset_shape);
    assert_eq!(offset.index_get(&[0]), 20);
}

#[test]
fn destination_views_decline_and_keep_existing_store_behavior() {
    let source = Tensor::structa(vec![9_i32, 8, 7, 6], &[2, 2]).expect("source shape");
    let backing = Tensor::structa(vec![0_i32; 4], &[2, 2]).expect("backing shape");
    let mut destination = backing.transpose_rank2().expect("destination view");

    assert_declines(&source, &mut destination);
    destination.index_set(&[0, 1], 5);
    assert_eq!(backing.index_get(&[1, 0]), 5);
}

#[test]
fn invalid_indices_keep_index_get_and_index_set_fatal_faults() {
    let source = Tensor::structa(vec![1_i32, 2, 3], &[3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 3], &[3]).expect("destination shape");

    for index in [&[-1_i64][..], &[3_i64][..], &[0_i64, 0][..]] {
        let access_fault = catch_unwind(AssertUnwindSafe(|| {
            TensorLoopAccess::try_with(&source, &mut destination, |access| {
                let _ = access.source_get(index);
            })
        }))
        .expect_err("invalid source index must panic");
        assert_eq!(
            panic_message(access_fault.as_ref()),
            Some(ERR_ACCIPE_INVALID_INDEX)
        );

        let regular_fault = catch_unwind(AssertUnwindSafe(|| source.index_get(index)))
            .expect_err("regular source index must panic");
        assert_eq!(
            panic_message(regular_fault.as_ref()),
            Some(ERR_ACCIPE_INVALID_INDEX)
        );
    }

    for index in [&[-1_i64][..], &[3_i64][..], &[0_i64, 0][..]] {
        let access_fault = catch_unwind(AssertUnwindSafe(|| {
            TensorLoopAccess::try_with(&source, &mut destination, |access| {
                access.destination_set(index, 7);
            })
        }))
        .expect_err("invalid destination index must panic");
        assert_eq!(
            panic_message(access_fault.as_ref()),
            Some(ERR_PONDE_INVALID_INDEX)
        );

        let mut regular_destination = Tensor::structa(vec![0_i32; 3], &[3]).expect("shape");
        let regular_fault = catch_unwind(AssertUnwindSafe(|| {
            regular_destination.index_set(index, 7);
        }))
        .expect_err("regular destination index must panic");
        assert_eq!(
            panic_message(regular_fault.as_ref()),
            Some(ERR_PONDE_INVALID_INDEX)
        );
    }
}

#[test]
fn second_lock_contention_declines_promptly_without_calling_body() {
    let source = Tensor::structa(vec![1_i32, 2], &[2]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 2], &[2]).expect("destination shape");
    let destination_storage = Arc::clone(&destination.data);
    let (held_sender, held_receiver) = mpsc::channel();
    let (release_sender, release_receiver) = mpsc::channel();
    let holder = thread::spawn(move || {
        let _guard = destination_storage.lock().expect("destination lock");
        held_sender.send(()).expect("signal held lock");
        release_receiver.recv().expect("release held lock");
    });
    held_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("holder acquired destination lock");

    let (result_sender, result_receiver) = mpsc::channel();
    let attempt = thread::spawn(move || {
        let mut called = false;
        let admitted = TensorLoopAccess::try_with(&source, &mut destination, |_| {
            called = true;
        });
        result_sender
            .send((admitted, called))
            .expect("send attempt result");
    });
    let first_result = result_receiver.recv_timeout(Duration::from_secs(1));
    release_sender.send(()).expect("release destination lock");
    holder.join().expect("holder completes");
    let result = first_result.unwrap_or_else(|_| {
        result_receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("attempt completes after contention is released")
    });
    attempt.join().expect("attempt thread completes");

    assert_eq!(result, (false, false));
}

#[test]
fn poisoned_storage_is_recovered_and_callback_prefix_writes_remain() {
    let source = Tensor::structa(vec![4_i32, 5], &[2]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 2], &[2]).expect("destination shape");

    let panic = catch_unwind(AssertUnwindSafe(|| {
        TensorLoopAccess::try_with(&source, &mut destination, |access| {
            access.destination_set(&[0], 91);
            panic!("body panic after prefix write");
        });
    }));
    assert!(panic.is_err());
    assert_eq!(destination.index_get(&[0]), 91);
    assert_eq!(source.index_get(&[0]), 4);

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| access.destination_set(&[1], access.source_get(&[1]))
    ));
    assert_eq!(
        destination.planata().expect("poison recovery result"),
        vec![91, 5]
    );
}

#[test]
fn destination_only_initialization_matches_element_wise_index_set() {
    let mut field = Tensor::structa((0..8_i32).collect(), &[8]).expect("field shape");
    let mut reference = Tensor::structa((0..8_i32).collect(), &[8]).expect("reference shape");

    let admitted = TensorLoopAccess::try_with_destination(&mut field, |access| {
        assert_eq!(access.shape(), &[8]);
        for index in 0..access.shape()[0] {
            let index = i64::try_from(index).expect("small index");
            let value = initialization_value(index, 7);
            access.destination_set(&[index], value);
        }
    });

    assert!(admitted);
    for index in 0..8_i64 {
        reference.index_set(&[index], initialization_value(index, 7));
    }
    assert_eq!(
        field.planata().expect("dense result"),
        reference.planata().expect("reference result"),
        "the guarded fast path and the element-wise index_set path agree"
    );
}

/// The `initialize` kernel's per-lane value: edges zero, interior the pinned
/// `(17*i + 3) % 256` pattern.
fn initialization_value(index: i64, last: i64) -> i32 {
    if index == 0 || index == last {
        0
    } else {
        i32::try_from((17 * index + 3) % 256).expect("pattern stays in i32")
    }
}

#[test]
fn tensor_entry_try_with_destination_admits_dense_writes() {
    let mut field = Tensor::structa(vec![1_i32, 2, 3], &[3]).expect("field shape");

    assert!(Tensor::try_with_destination(&mut field, |access| {
        access.destination_set(&[2], 40);
    }));
    assert_eq!(field.index_get(&[2]), 40);
}

#[test]
fn destination_only_views_offsets_and_strides_decline_without_running_body() {
    let base = Tensor::structa(vec![10_i32, 20, 30], &[3]).expect("base shape");
    let mut shifted = base.shift(&[1]).expect("shifted view");
    assert_destination_declines(&mut shifted);
    assert_eq!(shifted.index_get(&[0]), 20);

    let matrix = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("matrix shape");
    let mut transposed = matrix.transpose_rank2().expect("transposed view");
    assert_destination_declines(&mut transposed);
    transposed.index_set(&[0, 1], 9);
    assert_eq!(matrix.index_get(&[1, 0]), 9);

    let mut offset = base.sectio(1, 3).expect("offset slice");
    assert_destination_declines(&mut offset);
    assert_eq!(offset.index_get(&[0]), 20);
}

#[test]
fn destination_only_panic_releases_guard_and_keeps_completed_prefix() {
    let mut field = Tensor::structa(vec![0_i32; 4], &[4]).expect("field shape");

    let panic = catch_unwind(AssertUnwindSafe(|| {
        TensorLoopAccess::try_with_destination(&mut field, |access| {
            access.destination_set(&[0], 91);
            panic!("body panic after prefix write");
        });
    }));
    assert!(panic.is_err());
    assert_eq!(field.index_get(&[0]), 91);

    field.index_set(&[1], 7);
    assert_eq!(field.index_get(&[1]), 7);
}

#[test]
fn destination_only_repeated_reads_see_earlier_writes() {
    let mut field = Tensor::structa(vec![0_i32; 3], &[3]).expect("field shape");

    assert!(TensorLoopAccess::try_with_destination(
        &mut field,
        |access| {
            access.destination_set(&[1], 44);
            assert_eq!(access.destination_get(&[1]), 44);
            access.destination_set(&[1], access.destination_get(&[1]) + 1);
        }
    ));
    assert_eq!(field.index_get(&[1]), 45);
}

fn assert_declines<T: Clone>(source: &Tensor<T>, destination: &mut Tensor<T>) {
    let mut called = false;
    assert!(!TensorLoopAccess::try_with(source, destination, |_| {
        called = true
    }));
    assert!(!called);
}

fn assert_destination_declines<T: Clone>(destination: &mut Tensor<T>) {
    let mut called = false;
    assert!(!TensorLoopAccess::try_with_destination(destination, |_| {
        called = true
    }));
    assert!(!called);
}

fn panic_message(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&'static str>().copied())
}

#[test]
fn lane_accessors_read_and_write_seeded_tensors_element_wise() {
    let source = Tensor::structa(vec![3_i32, 5, 8, 13], &[4]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 4], &[4]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            for index in 0..access.shape()[0] {
                let index = i64::try_from(index).expect("small index");
                let read = access.source_get_lane(&[index]);
                access.destination_set_lane(&[index], read * 2);
            }
            assert_eq!(access.source_get_lane(&[2]), 8);
            assert_eq!(access.destination_get_lane(&[2]), 16);
        }
    ));

    assert_eq!(
        destination.planata().expect("dense result"),
        vec![6, 10, 16, 26]
    );
    assert_eq!(
        source.planata().expect("source remains unchanged"),
        vec![3, 5, 8, 13]
    );
}

#[test]
fn lane_accessors_cover_rank_two_coordinates() {
    let source = Tensor::structa(vec![1_i64, 2, 3, 4, 5, 6], &[2, 3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i64; 6], &[2, 3]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            for row in 0..access.shape()[0] {
                for column in 0..access.shape()[1] {
                    let index = [
                        i64::try_from(row).expect("small row"),
                        i64::try_from(column).expect("small column"),
                    ];
                    let read = access.source_get_lane(&index);
                    access.destination_set_lane(&index, read + 10 * index[0] + index[1]);
                }
            }
        }
    ));

    assert_eq!(
        destination.planata().expect("dense result"),
        vec![1, 3, 5, 14, 16, 18]
    );
}

#[test]
fn rank_two_axis_offsets_match_checked_access_at_rectangular_boundaries() {
    for (rows, columns) in [(3_usize, 5_usize), (5, 3)] {
        let values = (0..rows * columns)
            .map(|value| i64::try_from(value + 11).expect("small test value"))
            .collect::<Vec<_>>();
        let shape = [
            i64::try_from(rows).expect("small row extent"),
            i64::try_from(columns).expect("small column extent"),
        ];
        let source = Tensor::structa(values.clone(), &shape).expect("source shape");
        let sentinel = -1_i64;
        let mut fast = Tensor::structa(vec![sentinel; rows * columns], &shape)
            .expect("fast destination shape");
        let mut checked = Tensor::structa(vec![sentinel; rows * columns], &shape)
            .expect("checked destination shape");

        assert!(TensorLoopAccess::try_with(&source, &mut fast, |access| {
            assert_eq!(access.shape(), &[rows, columns]);
            for row in 1..rows - 1 {
                for column in 1..columns - 1 {
                    let index = [
                        i64::try_from(row).expect("small row"),
                        i64::try_from(column).expect("small column"),
                    ];
                    let up = access.source_get_lane_axis_offset(&index, 0, -1);
                    let down = access.source_get_lane_axis_offset(&index, 0, 1);
                    let left = access.source_get_lane_axis_offset(&index, 1, -1);
                    let right = access.source_get_lane_axis_offset(&index, 1, 1);
                    // Every offset includes an interior lane adjacent to each
                    // rectangle edge; compare with the known row-major source
                    // before using the values in the result.
                    assert_eq!(up, values[(row - 1) * columns + column]);
                    assert_eq!(down, values[(row + 1) * columns + column]);
                    assert_eq!(left, values[row * columns + column - 1]);
                    assert_eq!(right, values[row * columns + column + 1]);
                    let center = access.source_get_lane(&index);
                    access.destination_set_lane(&index, up + down + left + right + center);
                }
            }
        }));

        for row in 1..rows - 1 {
            for column in 1..columns - 1 {
                let index = [
                    i64::try_from(row).expect("small row"),
                    i64::try_from(column).expect("small column"),
                ];
                let value = source.index_get(&[index[0] - 1, index[1]])
                    + source.index_get(&[index[0] + 1, index[1]])
                    + source.index_get(&[index[0], index[1] - 1])
                    + source.index_get(&[index[0], index[1] + 1])
                    + source.index_get(&index);
                checked.index_set(&index, value);
            }
        }

        assert_eq!(
            fast.planata().expect("fast result"),
            checked.planata().expect("checked result"),
            "fast and checked rank-two results agree for {rows}x{columns}"
        );
        assert_eq!(
            fast.planata().expect("fast result"),
            (0..rows * columns)
                .map(|flat| {
                    if flat / columns == 0
                        || flat / columns + 1 == rows
                        || flat % columns == 0
                        || flat % columns + 1 == columns
                    {
                        sentinel
                    } else {
                        let row = flat / columns;
                        let column = flat % columns;
                        values[(row - 1) * columns + column]
                            + values[(row + 1) * columns + column]
                            + values[row * columns + column - 1]
                            + values[row * columns + column + 1]
                            + values[flat]
                    }
                })
                .collect::<Vec<_>>(),
            "interior results are exact and every border remains untouched"
        );
    }
}

// A neighbor-shaped lane window over `[4]`: the interior lanes are 1 and 2,
// so `i-1` reaches `[0, 1]` and `i+1` reaches `[2, 3]` — every
// boundary-adjacent element is covered by some (interior lane, offset) pair.
#[test]
fn lane_offset_reads_return_boundary_adjacent_neighbors_and_agree_with_checked() {
    let source = Tensor::structa(vec![3_i32, 5, 8, 13], &[4]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 4], &[4]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            assert_eq!(
                access.source_get_lane_offset(&[1], -1),
                3,
                "i-1 at the first interior lane reaches lane 0"
            );
            assert_eq!(
                access.source_get_lane_offset(&[2], -1),
                5,
                "i-1 at the last interior lane reaches lane 1"
            );
            assert_eq!(
                access.source_get_lane_offset(&[1], 1),
                8,
                "i+1 at the first interior lane reaches lane 2"
            );
            assert_eq!(
                access.source_get_lane_offset(&[2], 1),
                13,
                "i+1 at the last interior lane reaches the final lane"
            );
            for index in 1..3_i64 {
                for offset in [-1_i64, 1] {
                    assert_eq!(
                        access.source_get_lane_offset(&[index], offset),
                        access.source_get(&[index + offset]),
                        "the unchecked offset read agrees with the checked accessor"
                    );
                }
            }
        }
    ));

    assert_eq!(
        destination.planata().expect("destination untouched"),
        vec![0, 0, 0, 0]
    );
    assert_eq!(
        source.planata().expect("source remains unchanged"),
        vec![3, 5, 8, 13]
    );
}

#[test]
fn wild_lane_offsets_panic_when_the_neighbor_is_outside_the_shape() {
    let source = Tensor::structa(vec![1_i32, 2, 3, 4], &[4]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 4], &[4]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            let below_fault =
                catch_unwind(AssertUnwindSafe(|| access.source_get_lane_offset(&[0], -1)))
                    .expect_err("an offset that leaves the shape below must trip the debug assert");
            assert_eq!(
                panic_message(below_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );

            let above_fault =
                catch_unwind(AssertUnwindSafe(|| access.source_get_lane_offset(&[3], 1)))
                    .expect_err("an offset that leaves the shape above must trip the debug assert");
            assert_eq!(
                panic_message(above_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );
        }
    ));
}

#[test]
fn wild_rank_two_axis_offsets_panic_when_outside_the_shape() {
    let source = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 6], &[2, 3]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            for (index, axis, offset) in [([0, 1], 0, -1), ([1, 2], 1, 1)] {
                let fault = catch_unwind(AssertUnwindSafe(|| {
                    access.source_get_lane_axis_offset(&index, axis, offset)
                }))
                .expect_err("an axis offset outside the shape must panic");
                assert_eq!(
                    panic_message(fault.as_ref()),
                    Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
                );
            }
        }
    ));
}

#[test]
fn lane_accessors_agree_with_the_checked_accessors_per_element() {
    let source = Tensor::structa(vec![2_i32, 4, 6], &[3]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 3], &[3]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            for index in 0..access.shape()[0] {
                let index = i64::try_from(index).expect("small index");
                assert_eq!(
                    access.source_get_lane(&[index]),
                    access.source_get(&[index])
                );
                access.destination_set_lane(&[index], i32::try_from(index).expect("fits i32"));
                assert_eq!(
                    access.destination_get_lane(&[index]),
                    access.destination_get(&[index])
                );
            }
        }
    ));

    assert_eq!(destination.planata().expect("dense result"), vec![0, 1, 2]);
}

#[test]
fn destination_only_lane_accessors_round_trip() {
    let mut field = Tensor::structa(vec![0_i32; 3], &[3]).expect("field shape");

    assert!(TensorLoopAccess::try_with_destination(
        &mut field,
        |access| {
            for index in 0..access.shape()[0] {
                let index = i64::try_from(index).expect("small index");
                access.destination_set_lane(&[index], i32::try_from(index * 7).expect("fits"));
            }
            assert_eq!(access.destination_get_lane(&[1]), 7);
        }
    ));
    assert_eq!(field.planata().expect("dense result"), vec![0, 7, 14]);
}

#[test]
fn safe_lane_accessors_reject_out_of_shape_coordinates_in_all_builds() {
    let source = Tensor::structa(vec![17_i32], &[1]).expect("source shape");
    let mut destination = Tensor::structa(vec![23_i32], &[1]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            let read_fault = catch_unwind(AssertUnwindSafe(|| access.source_get_lane(&[1])))
                .expect_err("an out-of-shape lane read must panic, including in release builds");
            assert_eq!(
                panic_message(read_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );

            let destination_read_fault =
                catch_unwind(AssertUnwindSafe(|| access.destination_get_lane(&[1])))
                    .expect_err("an out-of-shape destination read must panic");
            assert_eq!(
                panic_message(destination_read_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );

            let write_fault = catch_unwind(AssertUnwindSafe(|| {
                access.destination_set_lane(&[1], 99);
            }))
            .expect_err("an out-of-shape lane write must panic before touching storage");
            assert_eq!(
                panic_message(write_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );
        }
    ));
    assert_eq!(
        destination.planata().expect("destination remains intact"),
        vec![23]
    );

    let mut destination_only = Tensor::structa(vec![31_i32], &[1]).expect("shape");
    assert!(TensorLoopAccess::try_with_destination(
        &mut destination_only,
        |access| {
            let write_fault = catch_unwind(AssertUnwindSafe(|| {
                access.destination_set_lane(&[1], 99);
            }))
            .expect_err("destination-only lane writes must also validate coordinates");
            assert_eq!(
                panic_message(write_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );
        }
    ));
    assert_eq!(
        destination_only
            .planata()
            .expect("destination remains intact"),
        vec![31]
    );
}

#[test]
fn out_of_range_lane_indices_panic_for_reads_and_writes() {
    let source = Tensor::structa(vec![1_i32, 2], &[2]).expect("source shape");
    let mut destination = Tensor::structa(vec![0_i32; 2], &[2]).expect("destination shape");

    assert!(TensorLoopAccess::try_with(
        &source,
        &mut destination,
        |access| {
            let read_fault = catch_unwind(AssertUnwindSafe(|| access.source_get_lane(&[2])))
                .expect_err("an out-of-range lane read must trip the debug assert");
            assert_eq!(
                panic_message(read_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );

            let write_fault =
                catch_unwind(AssertUnwindSafe(|| access.destination_set_lane(&[5], 9)))
                    .expect_err("an out-of-range lane write must trip the debug assert");
            assert_eq!(
                panic_message(write_fault.as_ref()),
                Some(ERR_LANE_INDEX_OUTSIDE_SHAPE)
            );
        }
    ));
}

fn lane_set_grid(values: Vec<i32>) -> Tensor<i32> {
    Tensor::structa(values, &[2, 3]).expect("grid shape")
}

#[test]
fn lane_set_reads_several_tensors_and_writes_several_in_one_pass() {
    let first = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let second = lane_set_grid(vec![10, 20, 30, 40, 50, 60]);
    let mut sum = lane_set_grid(vec![0; 6]);
    let mut product = lane_set_grid(vec![0; 6]);
    let mut calls = 0;

    assert!(TensorLaneSet::try_with(
        [&first, &second],
        [&mut sum, &mut product],
        |[a, b], [mut total, mut times]| {
            assert_eq!(a.shape(), &[2, 3]);
            for row in 0..2 {
                for column in 0..3 {
                    let at = [row, column];
                    total
                        .destination_set_lane(&at, a.source_get_lane(&at) + b.source_get_lane(&at));
                    // A written slot reads back what the loop already stored.
                    times.destination_set(&at, a.source_get(&at) * b.source_get(&at));
                    assert_eq!(
                        total.destination_get_lane(&at),
                        a.source_get(&at) + b.source_get(&at)
                    );
                    calls += 1;
                }
            }
        }
    ));

    assert_eq!(calls, 6);
    assert_eq!(sum.planata().unwrap(), vec![11, 22, 33, 44, 55, 66]);
    assert_eq!(product.planata().unwrap(), vec![10, 40, 90, 160, 250, 360]);
    // Every storage guard is released when the loop ends.
    assert_eq!(first.planata().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    sum.ponde(&[0, 0], 99)
        .expect("destination is writable again");
}

#[test]
fn plain_lane_accessors_address_slots_through_one_linear_index() {
    let first = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let second = lane_set_grid(vec![10, 20, 30, 40, 50, 60]);
    let mut sum = lane_set_grid(vec![0; 6]);

    assert!(TensorLaneSet::try_with(
        [&first, &second],
        [&mut sum],
        |[a, b], [mut total]| {
            for row in 0..2 {
                for column in 0..3 {
                    // The row-major linear index of the loop's own
                    // coordinates, computed once per iteration.
                    let linear = row * 3 + column;
                    total.set_lane_at(linear, a.lane_at(linear) + b.lane_at(linear));
                }
            }
        }
    ));

    assert_eq!(sum.planata().unwrap(), vec![11, 22, 33, 44, 55, 66]);
    assert_eq!(first.planata().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(second.planata().unwrap(), vec![10, 20, 30, 40, 50, 60]);
}

#[test]
fn lane_set_snapshots_a_read_view_that_no_store_reaches() {
    let field = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let below = field
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let mut out = lane_set_grid(vec![0; 6]);

    assert!(TensorLaneSet::try_with(
        [&field, &below],
        [&mut out],
        |[centre, neighbour], [mut out]| {
            for row in 0..2 {
                for column in 0..3 {
                    let at = [row, column];
                    out.destination_set_lane(
                        &at,
                        centre.source_get_lane(&at) * 100 + neighbour.source_get_lane(&at),
                    );
                }
            }
        }
    ));

    // The row below, wrapped: row 0 sees row 1 and row 1 sees row 0.
    assert_eq!(out.planata().unwrap(), vec![104, 205, 306, 401, 502, 603]);
}

#[test]
fn lane_set_declines_when_storage_is_shared_with_a_write() {
    let mut field = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let alias = field.clone();
    let view_of_field = field
        .shift(&[1, 0])
        .unwrap()
        .limes(TensorEdgePolicy::Wrap)
        .unwrap();
    let other = lane_set_grid(vec![7; 6]);
    let mut called = false;

    // A read of the written tensor itself, and a view over its storage: a
    // snapshot would hide the loop's own stores, so both decline.
    assert!(!TensorLaneSet::try_with(
        [&other, &alias],
        [&mut field],
        |_, _| called = true
    ));
    let mut written = field.clone();
    assert!(!TensorLaneSet::try_with(
        [&other, &view_of_field],
        [&mut written],
        |_, _| called = true
    ));
    // Two written slots over one storage.
    let mut first_write = lane_set_grid(vec![0; 6]);
    let mut second_write = first_write.clone();
    assert!(!TensorLaneSet::try_with(
        [&other],
        [&mut first_write, &mut second_write],
        |_, _| called = true
    ));
    // Two dense reads over one storage.
    let mut out = lane_set_grid(vec![0; 6]);
    let twin = other.clone();
    assert!(!TensorLaneSet::try_with(
        [&other, &twin],
        [&mut out],
        |_, _| called = true
    ));

    assert!(!called);
    assert_eq!(field.planata().unwrap(), vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn lane_set_declines_shape_mismatch_and_non_dense_writes() {
    let grid = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let mut flat = Tensor::structa(vec![0_i32; 6], &[6]).unwrap();
    let mut called = false;
    assert!(!TensorLaneSet::try_with([&grid], [&mut flat], |_, _| {
        called = true
    }));

    let mut transposed = lane_set_grid(vec![0; 6]).transpose_rank2().unwrap();
    let square = Tensor::structa(vec![0_i32; 6], &[3, 2]).unwrap();
    assert!(!TensorLaneSet::try_with(
        [&square],
        [&mut transposed],
        |_, _| called = true
    ));

    // An unresolved shifted read has no readable value to snapshot.
    let unresolved = grid.shift(&[1, 0]).unwrap();
    let mut out = lane_set_grid(vec![0; 6]);
    assert!(!TensorLaneSet::try_with(
        [&unresolved],
        [&mut out],
        |_, _| called = true
    ));
    assert!(!called);
}

#[test]
fn lane_set_contention_declines_without_running_the_body() {
    let source = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let mut destination = lane_set_grid(vec![0; 6]);
    let held_storage = Arc::clone(&source.data);
    let (held_sender, held_receiver) = mpsc::channel();
    let (release_sender, release_receiver) = mpsc::channel();
    let holder = thread::spawn(move || {
        let _guard = held_storage.lock().expect("source lock");
        held_sender.send(()).expect("signal held lock");
        release_receiver.recv().expect("release held lock");
    });
    held_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("holder acquired the source lock");

    let (result_sender, result_receiver) = mpsc::channel();
    let attempt = thread::spawn(move || {
        let mut called = false;
        let admitted = TensorLaneSet::try_with([&source], [&mut destination], |_, _| called = true);
        result_sender
            .send((admitted, called))
            .expect("send attempt result");
    });
    let first_result = result_receiver.recv_timeout(Duration::from_secs(1));
    release_sender.send(()).expect("release the source lock");
    holder.join().expect("holder completes");
    let result = first_result.unwrap_or_else(|_| {
        result_receiver
            .recv_timeout(Duration::from_secs(1))
            .expect("attempt completes after contention is released")
    });
    attempt.join().expect("attempt thread completes");

    assert_eq!(result, (false, false));
}

#[test]
fn lane_set_invalid_indices_keep_the_fatal_index_faults() {
    let source = lane_set_grid(vec![1, 2, 3, 4, 5, 6]);
    let mut destination = lane_set_grid(vec![0; 6]);
    let read = catch_unwind(AssertUnwindSafe(|| {
        TensorLaneSet::try_with([&source], [&mut destination], |[a], _| {
            let _ = a.source_get(&[2, 0]);
        })
    }))
    .expect_err("an out-of-shape read faults");
    assert_eq!(panic_message(read.as_ref()), Some(ERR_ACCIPE_INVALID_INDEX));
    let write = catch_unwind(AssertUnwindSafe(|| {
        TensorLaneSet::try_with([&source], [&mut destination], |_, [mut out]| {
            out.destination_set(&[0, 3], 1);
        })
    }))
    .expect_err("an out-of-shape write faults");
    assert_eq!(panic_message(write.as_ref()), Some(ERR_PONDE_INVALID_INDEX));
    // The faulting loop released its guards.
    assert_eq!(destination.planata().unwrap(), vec![0; 6]);
}

#[test]
fn try_read_dense_borrows_a_dense_tensor_and_reads_through_at() {
    let tensor = Tensor::structa(vec![10_i32, 20, 30, 40, 50, 60], &[2, 3]).expect("shape");
    let read = tensor.try_read_dense().expect("dense tensor admits");
    assert_eq!(read.shape(), &[2, 3]);
    assert_eq!(read.at(0), 10);
    assert_eq!(read.at(4), 50);
    // A guard is held, not copied: the reads see the tensor's own storage.
    assert_eq!(read.at_checked(&[1, 2], &[2, 3], &[false, false]), 60);
}

#[test]
fn try_read_dense_declines_a_non_row_major_view() {
    let matrix = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("matrix shape");
    let transposed = matrix.transpose_rank2().expect("transposed view");
    assert!(transposed.try_read_dense().is_none());
    let base = Tensor::structa(vec![10_i32, 20, 30], &[3]).expect("base shape");
    let offset = base.sectio(1, 3).expect("offset slice");
    assert!(offset.try_read_dense().is_none());
}

#[test]
fn try_read_dense_declines_on_lock_contention() {
    let tensor = Tensor::structa(vec![1_i32, 2], &[2]).expect("shape");
    let storage = Arc::clone(&tensor.data);
    let (held_sender, held_receiver) = mpsc::channel();
    let (release_sender, release_receiver) = mpsc::channel();
    let holder = thread::spawn(move || {
        let _guard = storage.lock().expect("storage lock");
        held_sender.send(()).expect("signal held lock");
        release_receiver.recv().expect("release held lock");
    });
    held_receiver
        .recv_timeout(Duration::from_secs(1))
        .expect("holder acquired the storage lock");
    let declined = thread::spawn(move || tensor.try_read_dense().is_none());
    let result = declined.join().expect("attempt thread completes");
    release_sender.send(()).expect("release storage lock");
    holder.join().expect("holder completes");
    assert!(result, "a held storage lock declines instead of waiting");
}

#[test]
fn try_read_dense_declines_a_short_backing_store() {
    // More elements admitted by the shape than the backing store holds.
    let short = Tensor::from_contiguous(vec![1_i32, 2], vec![2, 3]);
    assert!(short.try_read_dense().is_none());
}

#[test]
fn dense_read_at_checked_traps_with_the_index_get_fault_text() {
    let tensor = Tensor::structa(vec![1_i32, 2, 3, 4, 5, 6], &[2, 3]).expect("shape");
    let read = tensor.try_read_dense().expect("dense tensor admits");
    for (indices, unproven) in [
        (&[-1_i64, 0][..], &[true, false][..]),
        (&[2_i64, 0][..], &[true, false][..]),
        (&[0_i64, 3][..], &[false, true][..]),
    ] {
        let fault = catch_unwind(AssertUnwindSafe(|| {
            read.at_checked(indices, &[2, 3], unproven)
        }))
        .expect_err("an out-of-shape read faults");
        assert_eq!(
            panic_message(fault.as_ref()),
            Some(ERR_ACCIPE_INVALID_INDEX)
        );
    }
}
