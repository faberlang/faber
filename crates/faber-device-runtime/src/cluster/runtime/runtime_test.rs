#![cfg(feature = "private-tests")]
use super::*;
use crate::cluster::config::{
    ClusterWorkerConfig, IdentityFiles, MemberConfig, PartitionConfig, WorkerDeviceKind,
};
use radix_device_core::{
    policy::BudgetRequest,
    registry::{DeviceRegistry, DeviceSelection},
};
use std::num::NonZeroU32;

pub(super) fn local_runtime() -> ClusterRuntime {
    let identity = IdentityFiles {
        certificate: "unused.der".into(),
        key: "unused-key.der".into(),
        ca: "unused-ca.der".into(),
        inline: None,
    };
    let members: Vec<_> = (0..4u8)
        .map(|index| MemberConfig {
            worker: wire::WorkerId(u64::from(index)),
            incarnation: wire::Incarnation([index; 16]),
            endpoint: if index == 0 {
                String::new()
            } else {
                format!("127.0.0.1:{}", 19000u16 + u16::from(index))
            },
            certificate_sha256: wire::Digest([index; 32]),
            server_name: None,
        })
        .collect();
    let workers = (1..4u8)
        .map(|index| ClusterWorkerConfig {
            job: wire::JobId([1; 16]),
            session: wire::SessionId([2; 16]),
            worker: wire::WorkerId(u64::from(index)),
            incarnation: wire::Incarnation([index; 16]),
            endpoint: format!("127.0.0.1:{}", 19000u16 + u16::from(index)),
            device: WorkerDeviceKind::Cpu,
            partitions: vec![PartitionConfig {
                id: u32::from(index - 1),
                threads: 1,
                budget_bytes: 4096,
                device_ordinal: None,
            }],
            identity: identity.clone(),
            members: members.clone(),
            allow_non_loopback: false,
            timeout_ms: 30000,
        })
        .collect();
    let config = ClusterConfig {
        coordinator: identity,
        workers,
        spawn_local: false,
        local: true,
        colocated_worker: None,
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
        Arc::new(radix_device_cpu::ClosureEngine::new()),
        NonZeroUsize::new(3).expect("three threads"),
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(12288),
            NonZeroU32::new(3),
            NonZeroU32::new(3).expect("three partitions"),
        )
        .expect("CPU admission");
    let partitions = opened.partitions().cloned().collect::<Vec<_>>();
    drop(opened);
    let mut runtime = ClusterRuntime::new(config).expect("cluster runtime");
    runtime
        .open_partitions(&partitions)
        .expect("open local private stores");
    runtime
}

#[test]
fn private_runtime_coheres_only_missing_halos_and_gathers_owned_ranges() {
    let mut runtime = local_runtime();
    let handle = runtime.alloc(48).expect("logical tensor");
    let initial: Vec<_> = (0..12i32).flat_map(i32::to_le_bytes).collect();
    runtime
        .write(handle.clone(), 0, &initial)
        .expect("initial host upload");
    runtime
        .materialize(handle.id, 4, 12, true, 1, false)
        .expect("three private windows");
    let physical = runtime.buffers[&handle.id]
        .distributed()
        .expect("distributed")
        .physical
        .clone();
    assert_eq!(
        physical
            .iter()
            .map(|physical| physical.bytes)
            .collect::<Vec<_>>(),
        vec![20, 24, 20]
    );
    for physical in &physical {
        let values: Vec<_> = (physical.owned.start / 4..physical.owned.end / 4)
            .flat_map(|element| {
                i32::try_from(element * 10)
                    .expect("small value")
                    .to_le_bytes()
            })
            .collect();
        runtime.endpoints[physical.worker]
            .write(
                physical.remote,
                physical.owned.start - physical.origin,
                1,
                &values,
            )
            .expect("owned producer");
    }
    let mut buffer = runtime.buffers.remove(&handle.id).expect("buffer");
    let distributed = buffer.distributed_mut().expect("distributed");
    distributed.version = 1;
    for physical in &mut distributed.physical {
        physical.version = 1;
    }
    distributed.valid = runtime
        .owned_valid_ranges(distributed)
        .expect("owned validity");
    runtime.buffers.insert(handle.id, buffer);
    runtime
        .cohere(handle.id, 1)
        .expect("refresh four boundary words");
    assert_eq!(
        runtime.stats.span.as_ref().expect("traffic").moved_bytes,
        16
    );
    for physical in &physical {
        let bytes = runtime.endpoints[physical.worker]
            .read(physical.remote, 0, physical.bytes, 1, 0)
            .expect("whole private window now current");
        let expected: Vec<_> = (physical.origin / 4..(physical.origin + physical.bytes) / 4)
            .flat_map(|element| {
                i32::try_from(element * 10)
                    .expect("small value")
                    .to_le_bytes()
            })
            .collect();
        assert_eq!(bytes, expected);
    }
    runtime.cohere(handle.id, 1).expect("already valid halos");
    assert_eq!(
        runtime.stats.span.as_ref().expect("traffic").moved_bytes,
        16,
        "valid halo copies are retained"
    );
    let expected: Vec<_> = (0..12i32)
        .flat_map(|element| (element * 10).to_le_bytes())
        .collect();
    assert_eq!(
        runtime.read(handle.clone(), 0, 48).expect("owned gather"),
        expected
    );
    runtime
        .release(handle)
        .expect("release every private allocation");
}

#[test]
fn private_runtime_reduces_owned_i32_cells_with_one_checked_result_store() {
    let mut runtime = local_runtime();
    let source = runtime.alloc(48).expect("field");
    let destination = runtime.alloc(4).expect("scalar result");
    let values: Vec<_> = (0..12i32).flat_map(i32::to_le_bytes).collect();
    runtime
        .write(source.clone(), 0, &values)
        .expect("initial field");
    let args = [
        Arg::Buffer {
            id: source.id,
            offset_bytes: 0,
            span_bytes: 48,
        },
        Arg::Buffer {
            id: destination.id,
            offset_bytes: 0,
            span_bytes: 4,
        },
    ];
    runtime
        .launch_sum(&args, 0, 1, 12)
        .expect("distributed partials");
    assert_eq!(
        runtime
            .read(destination, 0, 4)
            .expect("one scalar observation"),
        66i32.to_le_bytes()
    );
    runtime.sync().expect("final worker metric observation");
    assert_eq!(
        runtime
            .receipts
            .iter()
            .map(|receipt| receipt.reduction_bytes)
            .sum::<u64>(),
        48
    );
}

#[test]
fn private_fault_arena_keeps_unused_bytes_at_their_own_versions() {
    let mut runtime = local_runtime();
    let arena = runtime.alloc(1024).expect("fault arena");
    runtime
        .materialize(arena.id, 1, 1024, false, 0, true)
        .expect("private replicas");
    // Reproduce a kernel stamping only its active record in a much larger arena.
    let physical = runtime.buffers[&arena.id]
        .distributed()
        .expect("replicas")
        .physical
        .clone();
    for physical in &physical {
        runtime.endpoints[physical.worker]
            .write(physical.remote, 0, 1, &[0; 16])
            .expect("first kernel record");
    }
    {
        let distributed = runtime
            .buffers
            .get_mut(&arena.id)
            .expect("arena")
            .distributed_mut()
            .expect("replicas");
        distributed.version = 1;
        for physical in &mut distributed.physical {
            physical.version = 1;
            physical
                .set_version(0..16, 1)
                .expect("first record metadata");
        }
    }
    assert_eq!(
        runtime
            .read(arena.clone(), 0, 16)
            .expect("observe first record"),
        vec![0; 16]
    );
    runtime
        .write(arena.clone(), 0, &[0; 16])
        .expect("clear only the used record");
    for physical in &physical {
        assert_eq!(
            runtime.endpoints[physical.worker]
                .read(physical.remote, 16, 16, 0, 0)
                .expect("unused tail stayed at version zero"),
            vec![0; 16]
        );
    }
    // A later record can have a different version within the same observation.
    for physical in &physical {
        runtime.endpoints[physical.worker]
            .write(physical.remote, 16, 3, &[0; 16])
            .expect("second kernel record");
    }
    {
        let distributed = runtime
            .buffers
            .get_mut(&arena.id)
            .expect("arena")
            .distributed_mut()
            .expect("replicas");
        distributed.version = 3;
        for physical in &mut distributed.physical {
            physical.version = 3;
            physical
                .set_version(16..32, 3)
                .expect("second record metadata");
        }
    }
    assert_eq!(
        runtime
            .read(arena.clone(), 0, 32)
            .expect("mixed-version used prefix"),
        vec![0; 32]
    );
    runtime
        .write(arena.clone(), 0, &[0; 32])
        .expect("clear the used prefix without reading unused capacity");
    let distributed = runtime.buffers[&arena.id].distributed().expect("replicas");
    for physical in &distributed.physical {
        assert_eq!(physical.version_for(0..32).expect("cleared prefix"), 4);
        assert_eq!(physical.version_for(32..1024).expect("unused capacity"), 0);
    }
}

#[test]
fn private_runtime_retires_only_at_an_acknowledged_ready_barrier() {
    let mut runtime = local_runtime();
    let source = runtime.alloc(48).expect("field");
    let destination = runtime.alloc(4).expect("result");
    let values: Vec<_> = (0..12i32).flat_map(i32::to_le_bytes).collect();
    runtime
        .write(source.clone(), 0, &values)
        .expect("initial values");
    runtime
        .materialize(source.id, 4, 12, true, 1, false)
        .expect("private windows");
    runtime.next = 1025;
    runtime
        .retire_quiescent()
        .expect("all stores acknowledge readiness");
    assert_eq!(runtime.retired_through, 1024);
    assert!(
        runtime.buffers[&source.id]
            .distributed()
            .expect("distributed")
            .physical
            .iter()
            .all(|physical| physical.after == 0 && physical.halo_waits.is_empty())
    );
    let args = [
        Arg::Buffer {
            id: source.id,
            offset_bytes: 0,
            span_bytes: 48,
        },
        Arg::Buffer {
            id: destination.id,
            offset_bytes: 0,
            span_bytes: 4,
        },
    ];
    runtime
        .launch_sum(&args, 0, 1, 12)
        .expect("new completions beyond retired floor");
    assert_eq!(
        runtime
            .read(destination, 0, 4)
            .expect("data versions survived retirement"),
        66i32.to_le_bytes()
    );
}

#[test]
fn private_runtime_failed_cleanup_is_idempotent_and_preserves_the_first_error() {
    let mut runtime = local_runtime();
    let buffer = runtime.alloc(48).expect("logical field");
    runtime
        .materialize(buffer.id, 4, 12, true, 1, false)
        .expect("private owners");
    let original = HostError::internal("planted worker disconnect");
    assert_eq!(runtime.mark_failed(original.clone()), original);
    assert!(runtime.endpoints.is_empty());
    runtime
        .release(buffer.clone())
        .expect("failed job cleanup drops local metadata without indexing disconnected endpoints");
    runtime
        .release(buffer)
        .expect("repeated failed cleanup is safe");
    assert_eq!(
        runtime.sync().expect_err("failed job stays failed"),
        original
    );
    assert_eq!(
        runtime.mark_failed(HostError::internal("secondary cleanup fault")),
        original
    );
    assert!(runtime.buffers.is_empty());
}

#[test]
fn private_runtime_preflights_every_partition_before_any_native_allocation() {
    let mut runtime = local_runtime();
    runtime.config.workers[0].partitions[0].budget_bytes = 1;
    let handle = runtime
        .alloc(48)
        .expect("aggregate logical budget still admits the field");
    let error = runtime
        .materialize(handle.id, 4, 12, true, 1, false)
        .expect_err("one private store cannot hold its proven window");
    assert_eq!(error.code, radix_device_core::error::E_DEVICE_OUT_OF_MEMORY);
    for endpoint in &mut runtime.endpoints {
        assert_eq!(
            endpoint
                .inspect()
                .expect("real allocator receipt")
                .allocation_calls,
            0
        );
    }
}

#[test]
fn private_runtime_logical_call_ids_ignore_resources_and_collective_stages() {
    let mut runtime = local_runtime();
    let source = runtime.alloc(48).expect("field");
    let destination = runtime.alloc(4).expect("result");
    runtime
        .write(
            source.clone(),
            0,
            &(0..12i32).flat_map(i32::to_le_bytes).collect::<Vec<_>>(),
        )
        .expect("upload");
    let module = ModuleId::new(900);
    runtime.modules.insert(
        module.get(),
        Module {
            entries: BTreeMap::from([("sum".to_owned(), 0), ("combined".to_owned(), 1)]),
            artifact: wire::ArtifactId(900),
        },
    );
    let args = [
        Arg::Buffer {
            id: source.id,
            offset_bytes: 0,
            span_bytes: 48,
        },
        Arg::Buffer {
            id: destination.id,
            offset_bytes: 0,
            span_bytes: 4,
        },
    ];
    for stage in [false, true, false] {
        let (entry, operation) = if stage {
            (
                "combined",
                PartitionOperation::CompletedStage {
                    producer_entry: "sum".to_owned(),
                },
            )
        } else {
            (
                "sum",
                PartitionOperation::SumI32 {
                    source: 0,
                    destination: 1,
                    elements: 12,
                },
            )
        };
        runtime
            .configure_partitioned_launch(module, entry, operation)
            .expect("typed operation");
        runtime
            .launch(
                module,
                entry,
                &args,
                LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
            )
            .expect("real effects or justified completed stage");
    }
    assert_eq!(runtime.completed_logical_calls, 2);
    assert_eq!(runtime.next_logical_call, 3);
    assert_eq!(runtime.stats.cpu_launch_count, 3);
    assert_eq!(runtime.stats.gpu_launch_count, 0);
    assert_eq!(runtime.stats.launch_count, 3);
    runtime.sync().expect("actual worker receipts");
    assert_eq!(
        runtime
            .stats
            .cluster
            .as_ref()
            .expect("cluster counters")
            .completed_logical_calls,
        2
    );
    assert_eq!(
        runtime
            .receipts
            .iter()
            .map(|receipt| receipt.completed_reductions)
            .sum::<u64>(),
        6
    );
    runtime
        .configure_partitioned_launch(
            module,
            "combined",
            PartitionOperation::CompletedStage {
                producer_entry: "sum".to_owned(),
            },
        )
        .expect("matching stage");
    runtime
        .launch(
            module,
            "combined",
            &args,
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("consume completed producer");
    runtime
        .configure_partitioned_launch(
            module,
            "combined",
            PartitionOperation::CompletedStage {
                producer_entry: "sum".to_owned(),
            },
        )
        .expect("stage metadata is well formed");
    assert!(
        runtime
            .launch(
                module,
                "combined",
                &args,
                LaunchGeometry::new([1, 1, 1], [1, 1, 1])
            )
            .is_err(),
        "a completed producer cannot be consumed twice"
    );
}
