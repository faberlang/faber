use super::super::tests::local_runtime;
use super::*;
use radix_device_core::runtime::DeviceRuntime;

#[test]
fn private_lane_bindings_trim_reused_halos_to_current_radius() {
    let mut runtime = local_runtime();
    let handle = runtime.alloc(48).expect("logical tensor");
    runtime
        .materialize(handle.id, 4, 12, true, 2, false)
        .expect("allocate the widest private windows once");
    let physical = runtime.buffers[&handle.id]
        .distributed
        .as_ref()
        .expect("distributed")
        .physical
        .clone();
    assert_eq!(
        physical.iter().map(|store| store.bytes).collect::<Vec<_>>(),
        vec![24, 32, 24]
    );

    let owned_windows = [(0, 16, 0), (8, 16, 16), (8, 16, 32)];
    for (radius, boundary_windows, moved_bytes) in [
        (1, [(0, 20, 0), (4, 24, 12), (4, 20, 28)], 16),
        (0, owned_windows, 0),
        (2, [(0, 24, 0), (0, 32, 8), (0, 24, 24)], 32),
    ] {
        // A producer advances owned cells but leaves the old allocation's halos stale.
        let values: Vec<_> = (0..12i32)
            .flat_map(|element| (element + 100).to_le_bytes())
            .collect();
        runtime
            .write(handle.clone(), 0, &values)
            .expect("advance owned versions");
        let args = [Arg::Buffer {
            id: handle.id,
            offset_bytes: 0,
            span_bytes: 48,
        }];
        let fields = runtime
            .prepare_lane_fields(
                &args,
                12,
                &[PartitionBinding {
                    argument: 0,
                    origin_argument: None,
                    element_bytes: 4,
                    elements: 12,
                    read_offsets: Some((-radius, radius)),
                    written: false,
                }],
                None,
            )
            .expect("reuse the allocation with the current radius");
        let moved_before = runtime.stats.span.as_ref().expect("traffic").moved_bytes;
        let mut jobs = runtime.lane_halos(&fields).expect("current halo jobs");
        runtime.begin_halos(&mut jobs, false).expect("copy halos");
        runtime.finish_halos(&jobs).expect("publish halo versions");
        assert_eq!(
            runtime.stats.span.as_ref().expect("traffic").moved_bytes - moved_before,
            moved_bytes,
            "do not refresh unused parts of a wider allocation"
        );
        let radius = u64::try_from(radius).expect("nonnegative radius");
        let (interiors, boundaries) = runtime
            .lane_slices(12, radius, radius > 0)
            .expect("lane slices");
        for written in [false, true] {
            let mut fields = fields.clone();
            fields.get_mut(&0).expect("field").1.written = written;
            for slice in interiors.iter().chain(&boundaries) {
                let (resources, _, _) = runtime
                    .lane_resources(&args, &fields, slice, None, false)
                    .expect("current launch resources");
                let binding = &resources[0];
                let partition = usize::try_from(slice.partition).expect("partition index");
                let expected = if slice.interior {
                    owned_windows[partition]
                } else {
                    boundary_windows[partition]
                };
                assert_eq!(
                    (binding.byte_offset, binding.byte_len, binding.origin_bytes),
                    expected,
                    "only the current footprint is visible to the worker"
                );
                assert_eq!(binding.logical_bytes, 48);
                assert_eq!(binding.handle, physical[partition].remote);
                assert_eq!(binding.writable, written);
                assert_eq!(
                    binding.write_bytes,
                    written.then_some(wire::GlobalRange {
                        start: slice.range.start() * 4 - binding.origin_bytes,
                        len: slice.range.len() * 4,
                    })
                );
                let bytes = runtime.endpoints[physical[partition].worker]
                    .read(
                        binding.handle,
                        binding.byte_offset,
                        binding.byte_len,
                        binding.version.0,
                        physical[partition].after,
                    )
                    .expect("every exposed byte has the worker's expected version");
                let start = usize::try_from(binding.origin_bytes).expect("small origin");
                assert_eq!(bytes, values[start..start + bytes.len()]);
            }
        }
    }
    for endpoint in &mut runtime.endpoints {
        assert_eq!(
            endpoint
                .inspect()
                .expect("allocation receipt")
                .allocation_calls,
            1,
            "radius changes reuse the original allocation"
        );
    }
}

#[test]
fn private_lane_relayout_grows_reused_halos_to_a_wider_proven_radius() {
    let mut runtime = local_runtime();
    let handle = runtime.alloc(48).expect("logical tensor");
    runtime
        .materialize(handle.id, 4, 12, true, 1, false)
        .expect("narrow private windows from a write-only producer");
    let values: Vec<_> = (0..12i32)
        .flat_map(|element| (element + 7).to_le_bytes())
        .collect();
    runtime
        .write(handle.clone(), 0, &values)
        .expect("owned producer advances versions");
    runtime
        .materialize(handle.id, 4, 12, true, 13, false)
        .expect("grow to a radius wider than the established layout");
    let physical = runtime.buffers[&handle.id]
        .distributed
        .as_ref()
        .expect("distributed")
        .physical
        .clone();
    assert_eq!(
        physical.iter().map(|store| store.bytes).collect::<Vec<_>>(),
        vec![48, 48, 48],
        "every window spans the whole logical domain at radius 13"
    );
    for store in &physical {
        let bytes = runtime.endpoints[store.worker]
            .read(
                store.remote,
                store.owned.start - store.origin,
                store.owned.end - store.owned.start,
                store.version,
                store.after,
            )
            .expect("owned bytes survive the re-layout");
        let start = usize::try_from(store.owned.start).expect("small offsets");
        assert_eq!(bytes, values[start..start + bytes.len()]);
        assert_eq!(store.after, 0, "the copied owned bytes are current");
    }
    let args = [Arg::Buffer {
        id: handle.id,
        offset_bytes: 0,
        span_bytes: 48,
    }];
    let fields = runtime
        .prepare_lane_fields(
            &args,
            12,
            &[PartitionBinding {
                argument: 0,
                origin_argument: None,
                element_bytes: 4,
                elements: 12,
                read_offsets: Some((-13, 13)),
                written: false,
            }],
            None,
        )
        .expect("reuse the grown layout at the proven radius");
    let mut jobs = runtime.lane_halos(&fields).expect("full-radius halo jobs");
    runtime.begin_halos(&mut jobs, false).expect("copy halos");
    runtime.finish_halos(&jobs).expect("publish halo versions");
    let (interiors, boundaries) = runtime.lane_slices(12, 13, true).expect("lane slices");
    assert!(
        interiors.is_empty(),
        "no owner is longer than twice the halo"
    );
    for slice in &boundaries {
        let (resources, _, _) = runtime
            .lane_resources(&args, &fields, slice, None, false)
            .expect("current launch resources");
        let binding = &resources[0];
        let partition = usize::try_from(slice.partition).expect("partition index");
        assert_eq!(
            (binding.byte_offset, binding.byte_len, binding.origin_bytes),
            (0, 48, 0),
            "the widened window exposes the whole logical domain to boundary slices"
        );
        assert_eq!(binding.logical_bytes, 48);
        assert_eq!(binding.handle, physical[partition].remote);
        let bytes = runtime.endpoints[physical[partition].worker]
            .read(
                binding.handle,
                binding.byte_offset,
                binding.byte_len,
                binding.version.0,
                physical[partition].after,
            )
            .expect("every exposed byte is at the current version");
        assert_eq!(bytes, values, "refilled halos match the owned contents");
    }
    for radius in [13, 2] {
        runtime
            .materialize(handle.id, 4, 12, true, radius, false)
            .expect("reuse at an equal or narrower radius");
    }
    for endpoint in &mut runtime.endpoints {
        assert_eq!(
            endpoint
                .inspect()
                .expect("allocation receipt")
                .allocation_calls,
            2,
            "growth allocates once; equal or narrower reuse allocates nothing"
        );
    }
    runtime.release(handle).expect("release the grown windows");
}

#[test]
fn private_lane_relayout_refuses_growth_that_exceeds_the_partition_budget() {
    let mut runtime = local_runtime();
    let handle = runtime.alloc(48).expect("logical tensor");
    runtime
        .materialize(handle.id, 4, 12, true, 1, false)
        .expect("narrow private windows");
    runtime
        .write(
            handle.clone(),
            0,
            &(0..12i32).flat_map(i32::to_le_bytes).collect::<Vec<_>>(),
        )
        .expect("owned producer");
    runtime.config.workers[0].partitions[0].budget_bytes = 24;
    let error = runtime
        .materialize(handle.id, 4, 12, true, 13, false)
        .expect_err("the peak footprint exceeds the shrunken budget");
    assert_eq!(error.code, radix_device_core::error::E_DEVICE_OUT_OF_MEMORY);
    let distributed = runtime.buffers[&handle.id]
        .distributed
        .as_ref()
        .expect("distributed");
    assert_eq!(distributed.radius, 1, "the established radius is unchanged");
    assert_eq!(
        distributed.version, 1,
        "the authoritative version is unchanged"
    );
    assert_eq!(
        distributed
            .physical
            .iter()
            .map(|store| store.bytes)
            .collect::<Vec<_>>(),
        vec![20, 24, 20],
        "the established windows are unchanged"
    );
    for endpoint in &mut runtime.endpoints {
        assert_eq!(
            endpoint
                .inspect()
                .expect("allocation receipt")
                .allocation_calls,
            1,
            "a refused growth allocates nothing"
        );
    }
    runtime
        .materialize(handle.id, 4, 12, true, 1, false)
        .expect("narrow reuse still works after the refusal");
    runtime
        .release(handle)
        .expect("release the untouched windows");
}
