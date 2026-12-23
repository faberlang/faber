use super::lane_launch::{self, LaneLaunchError, LaneResult, LaneWrite};

fn flattened(chunks: &[Vec<LaneWrite>]) -> Vec<LaneWrite> {
    chunks.iter().flatten().cloned().collect()
}

fn write(lane: usize, start: usize) -> LaneWrite {
    LaneWrite {
        buffer: 7,
        start,
        bytes: vec![u8::try_from(lane).expect("test lane fits")],
    }
}

#[test]
fn host_lane_chunks_write_disjoint_views_and_reuse_the_process_pool() {
    let mut expected = None;
    let mut pool_identity = None;
    for chunks in [1, 2, 7, 16] {
        let mut output = vec![0_usize; 257];
        lane_launch::run_host_forced_chunks(257, chunks, &mut output, |range, view| {
            assert_eq!(view.len(), range.len());
            for (offset, lane) in range.enumerate() {
                view[offset] = lane * 3 + 1;
            }
        });
        let pool = lane_launch::host_pool() as *const _ as usize;
        assert_eq!(pool_identity.get_or_insert(pool), &pool);
        assert_eq!(
            output,
            (0..257).map(|lane| lane * 3 + 1).collect::<Vec<_>>()
        );
        if let Some(expected) = &expected {
            assert_eq!(&output, expected);
        } else {
            expected = Some(output);
        }
    }
}

#[test]
fn host_lane_chunks_resume_the_panic_from_the_lowest_lane() {
    for chunks in [1, 2, 7, 16] {
        let mut output = vec![0_usize; 257];
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            lane_launch::run_host_forced_chunks(257, chunks, &mut output, |range, _view| {
                if range.contains(&31) {
                    panic!("lowest-lane-panic");
                }
                if range.contains(&190) {
                    panic!("higher-lane-panic");
                }
            });
        }))
        .expect_err("a chunk panics");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"lowest-lane-panic"));
    }
}

#[test]
fn host_lane_probe_dispatch_uses_global_ranges() {
    let mut output = vec![0; 257];
    let ranges = std::sync::Mutex::new(Vec::new());
    lane_launch::run_host(257, 2, 1, &mut output, |range, view| {
        if range.start == 0 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        ranges.lock().unwrap().push(range.clone());
        for (slot, lane) in view.iter_mut().zip(range) {
            *slot = lane + 1;
        }
    });
    let ranges = ranges.into_inner().unwrap();
    assert_eq!(ranges.iter().filter(|r| r.start == 0).count(), 1);
    assert!(ranges.len() > 2, "probe must dispatch multiple chunks");
    assert_eq!(output, (1..=257).collect::<Vec<_>>());
}

#[test]
fn host_lane_probe_dispatch_resumes_lowest_global_panic() {
    let mut output = vec![0; 257];
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lane_launch::run_host(257, 2, 1, &mut output, |range, _| {
            if range.start == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            } else if range.contains(&64) {
                panic!("lowest-dispatched-panic");
            } else if range.contains(&200) {
                panic!("higher-dispatched-panic");
            }
        });
    }))
    .expect_err("dispatched chunks panic");
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"lowest-dispatched-panic")
    );
}

#[test]
fn host_lane_single_worker_runs_inline_and_handles_empty_output() {
    let mut output = vec![0; 257];
    lane_launch::run_host(257, 1, 2, &mut output, |range, view| {
        for (offset, lane) in range.enumerate() {
            view[offset] = lane + 1;
        }
    });
    assert_eq!(output, (1..=257).collect::<Vec<_>>());
    lane_launch::run_host::<usize, _>(0, 4, 1, &mut [], |_, _| unreachable!());
}

#[test]
fn lane_launch_typed_writes_publish_in_chunk_order_and_keep_snapshot_reads() {
    let snapshot = vec![5_i32; 8];
    let chunks = lane_launch::run_typed(8, 2, &snapshot, |lane, launch_start, writes| {
        assert_eq!(launch_start[lane], 5);
        writes.push(lane_launch::TensorWrite {
            buffer: 1,
            index: lane,
            value: i32::try_from(lane).unwrap(),
        });
        lane_launch::TensorLaneResult::<()>::Complete
    })
    .expect("one disjoint output per lane");
    assert_eq!(chunks.len(), 8);
    assert_eq!(
        chunks
            .into_iter()
            .flatten()
            .map(|write| write.value)
            .collect::<Vec<_>>(),
        (0..8).collect::<Vec<_>>()
    );
}

#[test]
fn lane_launch_typed_zero_lanes_never_calls_the_body() {
    let chunks = lane_launch::run_typed::<(), u8, (), _>(0, 4, &(), |_lane, (), _writes| {
        panic!("a zero-lane launch has no body call")
    })
    .expect("an empty launch succeeds");
    assert!(chunks.is_empty());
}

#[test]
fn lane_launch_typed_reuses_one_pool_per_worker_count() {
    let mut reused = Vec::new();
    for _ in 0..3 {
        lane_launch::run_typed(8, 2, &(), |lane, (), writes| {
            writes.push(lane_launch::TensorWrite {
                buffer: 1,
                index: lane,
                value: lane,
            });
            lane_launch::TensorLaneResult::<()>::Complete
        })
        .expect("disjoint writes succeed");
        reused.push(std::sync::Arc::as_ptr(&lane_launch::lane_pool(2)) as usize);
    }
    assert!(
        reused.windows(2).all(|pair| pair[0] == pair[1]),
        "a launch must reuse the pool for its worker count: {reused:?}"
    );
    assert_ne!(
        reused[0],
        std::sync::Arc::as_ptr(&lane_launch::lane_pool(3)) as usize,
        "a different worker count takes a different pool"
    );
}

#[test]
fn lane_launch_typed_fault_keeps_the_faulting_lane_prefix_writes() {
    let result = lane_launch::run_typed(6, 1, &(), |lane, (), writes| {
        writes.push(lane_launch::TensorWrite {
            buffer: 3,
            index: lane,
            value: lane,
        });
        if lane == 3 {
            writes.push(lane_launch::TensorWrite {
                buffer: 3,
                index: 100 + lane,
                value: lane,
            });
            return lane_launch::TensorLaneResult::Fault { error: lane };
        }
        lane_launch::TensorLaneResult::Complete
    });
    match result {
        Err(lane_launch::TensorLaneLaunchError::Fault {
            lane,
            error,
            writes,
        }) => {
            assert_eq!(lane, 3);
            assert_eq!(error, 3);
            assert_eq!(
                writes
                    .into_iter()
                    .flatten()
                    .map(|write| write.index)
                    .collect::<Vec<_>>(),
                vec![0, 1, 2, 3, 103]
            );
        }
        other => panic!(
            "expected typed prefix fault, got {}",
            if other.is_ok() { "success" } else { "overlap" }
        ),
    }
}

#[test]
fn lane_launch_typed_zero_sized_writes_publish_no_bytes_and_never_overlap() {
    let chunks = lane_launch::run_typed(8, 1, &(), |_lane, (), writes| {
        writes.push(lane_launch::TensorWrite {
            buffer: 4,
            index: 0,
            value: (),
        });
        lane_launch::TensorLaneResult::<()>::Complete
    })
    .expect("an empty byte span cannot overlap another chunk");
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks.into_iter().flatten().count(), 8);
}

#[test]
fn lane_launch_typed_fault_keeps_the_lowest_lane_prefix() {
    let result = lane_launch::run_typed(12, 1, &(), |lane, (), writes| {
        writes.push(lane_launch::TensorWrite {
            buffer: 2,
            index: lane,
            value: lane,
        });
        if lane == 2 || lane == 9 {
            lane_launch::TensorLaneResult::Fault { error: lane }
        } else {
            lane_launch::TensorLaneResult::Complete
        }
    });
    match result {
        Err(lane_launch::TensorLaneLaunchError::Fault {
            lane,
            error,
            writes,
        }) => {
            assert_eq!(lane, 2);
            assert_eq!(error, 2);
            assert_eq!(
                writes
                    .into_iter()
                    .flatten()
                    .map(|write| write.index)
                    .collect::<Vec<_>>(),
                vec![0, 1, 2]
            );
        }
        other => panic!(
            "expected typed prefix fault, got {}",
            if other.is_ok() { "success" } else { "overlap" }
        ),
    }
}

#[test]
fn lane_launch_typed_overlap_uses_byte_offsets() {
    let result = lane_launch::run_typed(4, 1, &(), |lane, (), writes| {
        writes.push(lane_launch::TensorWrite {
            buffer: 9,
            index: 0,
            value: u32::try_from(lane).unwrap(),
        });
        lane_launch::TensorLaneResult::<()>::Complete
    });
    assert!(
        matches!(result, Err(lane_launch::TensorLaneLaunchError::Overlap { message })
        if message == "buffer 9: chunks 0 and 1 both write bytes 0..4 (lanes must write disjoint ranges)")
    );
}

#[test]
fn lane_launch_chunk_count_and_ranges_are_contiguous() {
    assert_eq!(lane_launch::chunk_count(0, 8), 0);
    assert_eq!(lane_launch::chunk_count(3, 8), 3);
    assert_eq!(lane_launch::chunk_count(100, 2), 8);
    assert_eq!(
        lane_launch::chunk_ranges(17, 2),
        vec![0..3, 3..5, 5..7, 7..9, 9..11, 11..13, 13..15, 15..17]
    );
    for pair in lane_launch::chunk_ranges(37, 3).windows(2) {
        assert_eq!(pair[0].end, pair[1].start);
    }
}

#[test]
fn lane_launch_results_match_at_all_worker_counts() {
    // More lanes than 16 workers x 4 chunks, so the contiguous chunk boundaries
    // move as the worker count changes, and each lane reads a neighbour from
    // the launch-start snapshot across a chunk boundary.
    let lanes = 96;
    let snapshot = (0..lanes)
        .map(|lane| u8::try_from(lane).expect("lane fits"))
        .collect::<Vec<_>>();
    let mut reference = None;
    for workers in 1..=16 {
        let chunks = lane_launch::run(lanes, workers, &snapshot, |lane, launch_start| {
            let value = launch_start[lane];
            let neighbour = launch_start[(lane + lanes - 1) % lanes];
            LaneResult::<()>::Complete(vec![LaneWrite {
                buffer: 7,
                start: lane,
                bytes: vec![value.wrapping_add(neighbour)],
            }])
        })
        .expect("disjoint writes succeed");
        let output = flattened(&chunks);
        let expected = (0..lanes)
            .map(|lane| LaneWrite {
                buffer: 7,
                start: lane,
                bytes: vec![snapshot[lane].wrapping_add(snapshot[(lane + lanes - 1) % lanes])],
            })
            .collect::<Vec<_>>();
        assert_eq!(
            output, expected,
            "snapshot values at worker count {workers}"
        );
        // Publishing each write immediately and reading the previous live lane
        // would cascade, unlike the launch-start snapshot above.
        let mut live = snapshot.clone();
        for lane in 0..lanes {
            live[lane] = live[lane].wrapping_add(live[(lane + lanes - 1) % lanes]);
        }
        assert_ne!(
            output
                .iter()
                .map(|write| write.bytes[0])
                .collect::<Vec<_>>(),
            live
        );
        if let Some(reference) = &reference {
            assert_eq!(&output, reference, "worker count {workers}");
        } else {
            reference = Some(output);
        }
    }
}

#[test]
fn lane_launch_typed_destination_neighbour_reads_use_the_launch_start_snapshot() {
    // More lanes than 16 workers x 4 chunks, so the contiguous chunk boundaries
    // move as the worker count changes, and each lane reads the next lane's
    // destination element (a neighbour across the chunk boundary) through the
    // same `LaneAccess` calls the emitted Rust lane body uses.
    let lanes = 96;
    let initial = (0..lanes)
        .map(|lane| 1000 + u32::try_from(lane).expect("lane fits"))
        .collect::<Vec<_>>();
    let mut reference = None;
    for workers in 1..=16 {
        let chunks =
            lane_launch::run_typed(lanes, workers, &initial, |lane, launch_start, writes| {
                let shape = [lanes];
                {
                    let mut access = lane_launch::LaneAccess::new(
                        launch_start,
                        launch_start,
                        &shape,
                        writes,
                        1u64,
                    );
                    let value =
                        access.destination_get_lane(&[i64::try_from(lane).expect("lane fits")]);
                    let neighbour = (lane + 1) % lanes;
                    let next = access
                        .destination_get_lane(&[i64::try_from(neighbour).expect("lane fits")]);
                    access.destination_set_lane(
                        &[i64::try_from(lane).expect("lane fits")],
                        value + next,
                    );
                }
                lane_launch::TensorLaneResult::<()>::Complete
            })
            .expect("disjoint writes succeed");
        let published = chunks
            .into_iter()
            .flatten()
            .map(|write| (write.index, write.value))
            .collect::<Vec<_>>();
        let expected = (0..lanes)
            .map(|lane| (lane, initial[lane] + initial[(lane + 1) % lanes]))
            .collect::<Vec<_>>();
        assert_eq!(
            published, expected,
            "destination snapshot values at worker count {workers}"
        );
        // Publishing each write immediately and reading the next live lane
        // would change the wrapping lane, unlike the launch-start snapshot.
        let mut live = initial.clone();
        for lane in 0..lanes {
            live[lane] = live[lane] + live[(lane + 1) % lanes];
        }
        assert_ne!(
            published
                .iter()
                .map(|(_, value)| *value)
                .collect::<Vec<_>>(),
            live
        );
        if let Some(reference) = &reference {
            assert_eq!(&published, reference, "worker count {workers}");
        } else {
            reference = Some(published);
        }
    }
}

#[test]
fn lane_launch_reads_share_the_launch_start_snapshot() {
    let snapshot = vec![3_i32, 5, 8, 13];
    let chunks = lane_launch::run(4, 3, &snapshot, |lane, launch_start| {
        let value = launch_start[lane];
        LaneResult::<()>::Complete(vec![LaneWrite {
            buffer: 1,
            start: lane * std::mem::size_of::<i32>(),
            bytes: value.to_le_bytes().to_vec(),
        }])
    })
    .expect("one disjoint output per lane");
    let observed = flattened(&chunks)
        .iter()
        .map(|write| i32::from_le_bytes(write.bytes.clone().try_into().expect("four bytes")))
        .collect::<Vec<_>>();
    assert_eq!(observed, snapshot);
}

#[test]
fn lane_launch_rejects_cross_chunk_overlaps_with_device_text() {
    let result = lane_launch::run(4, 1, &(), |lane, ()| {
        LaneResult::<()>::Complete(vec![write(lane, 0)])
    });
    match result {
        Err(LaneLaunchError::Overlap { message }) => assert_eq!(
            message,
            "buffer 7: chunks 0 and 1 both write bytes 0..1 (lanes must write disjoint ranges)"
        ),
        other => panic!(
            "expected overlap failure, got {}",
            if other.is_ok() {
                "success"
            } else {
                "other error"
            }
        ),
    }
}

#[test]
fn lane_launch_fault_keeps_only_prefix_and_reports_lowest_lane() {
    let result = lane_launch::run(12, 1, &(), |lane, ()| {
        if lane == 2 || lane == 9 {
            LaneResult::Fault {
                writes: vec![write(lane, lane)],
                error: lane,
            }
        } else {
            LaneResult::Complete(vec![write(lane, lane)])
        }
    });
    match result {
        Err(LaneLaunchError::Fault {
            lane,
            error,
            writes,
        }) => {
            assert_eq!(lane, 2);
            assert_eq!(error, 2);
            assert_eq!(writes.len(), 1);
            assert_eq!(
                flattened(&writes)
                    .iter()
                    .map(|item| item.start)
                    .collect::<Vec<_>>(),
                vec![0, 1, 2]
            );
        }
        Err(LaneLaunchError::Overlap { message }) => panic!("unexpected overlap: {message}"),
        Ok(_) => panic!("expected recoverable fault"),
    }
}

#[test]
fn lane_launch_allows_overlapping_writes_within_one_chunk() {
    let chunks = lane_launch::run(8, 1, &(), |lane, ()| {
        let chunk = lane / 2;
        LaneResult::<()>::Complete(vec![write(lane, chunk), write(lane, chunk)])
    })
    .expect("repeated writes inside each chunk are permitted");
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks.iter().map(Vec::len).collect::<Vec<_>>(), vec![4; 4]);
}
