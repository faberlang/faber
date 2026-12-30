use super::*;
use crate::artifact::ArtifactAssembler;
use crate::protocol::*;

fn identity() -> Identity {
    Identity {
        worker: WorkerId(3),
        incarnation: Incarnation([7; 16]),
        role: ChannelRole::Worker,
    }
}
fn handle() -> RemoteHandle {
    RemoteHandle {
        worker: WorkerId(3),
        incarnation: Incarnation([7; 16]),
        id: 4,
        generation: 1,
    }
}

#[test]
fn protocol_resource_identity_generation_and_budgets_precede_allocation() {
    let mut table =
        ResourceTable::new(JobId([1; 16]), SessionId([2; 16]), identity(), 8, 2).unwrap();
    table.allocate(handle(), 8, || Ok(vec![0_u8; 8])).unwrap();
    assert_eq!(table.get(handle(), 7, 2), Err(ProtocolError::Range));
    let mut stale = handle();
    stale.incarnation = Incarnation([9; 16]);
    assert_eq!(table.get(stale, 0, 1), Err(ProtocolError::StaleHandle));
    assert_eq!(
        table.allocate(RemoteHandle { id: 5, ..handle() }, 1, || panic!(
            "over-budget allocation ran"
        )),
        Err(ProtocolError::Budget)
    );
    assert!(table.release(handle()).unwrap().is_some());
    assert!(table.release(handle()).unwrap().is_none());
    assert_eq!(table.get(handle(), 0, 1), Err(ProtocolError::StaleHandle));
    let newer = RemoteHandle {
        generation: 2,
        ..handle()
    };
    table.allocate(newer, 8, || Ok(vec![1_u8; 8])).unwrap();
    assert_eq!(table.release(handle()), Err(ProtocolError::StaleHandle));
    assert_eq!(table.cancel().len(), 1);
    assert_eq!(table.cancel(), Vec::<Vec<u8>>::new());
    assert_eq!(table.used_bytes(), 0);
}

#[test]
fn protocol_resource_table_survives_more_than_max_collection_items_alloc_release_cycles() {
    // 1. Small table: verify live-only count enforcement on both fresh IDs and slot reuse,
    //    strict O(max_handles) memory, factory-error atomicity, and stale-handle rejection.
    let mut small =
        ResourceTable::new(JobId([1; 16]), SessionId([2; 16]), identity(), 1024, 2).unwrap();
    for id in 1..=32u64 {
        let h = RemoteHandle { id, ..handle() };
        small.allocate(h, 8, || Ok(id)).unwrap();
        assert_eq!(small.entries.len(), 1);
        assert!(small.recent_releases.len() <= 2);
        assert_eq!(small.release(h).unwrap(), Some(id));
        assert_eq!(small.entries.len(), 0);
        assert_eq!(small.used_bytes(), 0);
        assert!(small.recent_releases.len() <= 2);
        assert_eq!(
            small.recent_releases.len(),
            small.recent_release_order.len()
        );
    }
    let first_retired = RemoteHandle { id: 1, ..handle() };
    assert_eq!(
        small.get(first_retired, 0, 1),
        Err(ProtocolError::StaleHandle)
    );
    assert_eq!(
        small.allocate(first_retired, 8, || panic!("retired gen 1 resurrected")),
        Err(ProtocolError::Duplicate)
    );
    assert_eq!(
        small.allocate(
            RemoteHandle {
                id: 1,
                generation: 0,
                ..handle()
            },
            8,
            || panic!("lower retired gen resurrected"),
        ),
        Err(ProtocolError::Duplicate)
    );

    // Failing factory must not advance high_water_id or max_generation.
    let reused_first = RemoteHandle {
        id: 1,
        generation: 2,
        ..handle()
    };
    assert_eq!(
        small.allocate(reused_first, 8, || Err(ProtocolError::Malformed)),
        Err(ProtocolError::Malformed)
    );
    assert_eq!(small.high_water_id, Some(32));
    assert_eq!(small.max_generation, 1);

    // Succeeding reuse with generation > max_generation raises max_generation and rejects stale gen 1.
    small.allocate(reused_first, 8, || Ok(999)).unwrap();
    assert_eq!(small.max_generation, 2);
    assert_eq!(
        small.get(first_retired, 0, 1),
        Err(ProtocolError::StaleHandle)
    );
    assert_eq!(
        small.release(first_retired),
        Err(ProtocolError::StaleHandle)
    );
    assert_eq!(small.release(reused_first).unwrap(), Some(999));

    // Live budget applies equally to fresh IDs and slot reuse.
    let live_a = RemoteHandle {
        id: 100,
        generation: 1,
        ..handle()
    };
    let live_b = RemoteHandle {
        id: 101,
        generation: 1,
        ..handle()
    };
    small.allocate(live_a, 8, || Ok(100)).unwrap();
    small.allocate(live_b, 8, || Ok(101)).unwrap();
    let recent_next_gen = RemoteHandle {
        id: 32,
        generation: 3,
        ..handle()
    };
    assert_eq!(
        small.allocate(recent_next_gen, 8, || panic!("live budget exceeded")),
        Err(ProtocolError::Budget)
    );
    small.release(live_a).unwrap();
    small.allocate(recent_next_gen, 8, || Ok(32)).unwrap();
    assert_eq!(small.entries.len(), 2);

    // 2. Full-scale regression for F-01: > MAX_COLLECTION_ITEMS (16,384) cumulative alloc+release
    //    cycles stay strictly O(max_handles) in memory with zero false Budget errors.
    let mut table = ResourceTable::new(
        JobId([1; 16]),
        SessionId([2; 16]),
        identity(),
        1024 * 1024,
        1,
    )
    .unwrap();
    let total_cycles = (MAX_COLLECTION_ITEMS as u64) + 4_000;
    for id in 1..=total_cycles {
        let h = RemoteHandle { id, ..handle() };
        table.allocate(h, 64, || Ok(id)).unwrap();
        assert_eq!(table.release(h).unwrap(), Some(id));
    }
    assert_eq!(table.entries.len(), 0);
    assert_eq!(table.used_bytes(), 0);
    assert!(table.recent_releases.len() <= 1);
    assert_eq!(
        table.recent_release_order.len(),
        table.recent_releases.len()
    );
    assert_eq!(table.high_water_id, Some(total_cycles));
    assert_eq!(table.max_generation, 1);
}

#[test]
fn protocol_resource_table_enforces_uniform_monotonic_id_and_generation_invariant() {
    // 1. Fresh IDs must start at generation == 1 and be strictly monotonic; failing factory
    //    leaves high_water_id and max_generation unchanged.
    let mut table =
        ResourceTable::new(JobId([1; 16]), SessionId([2; 16]), identity(), 1024, 1).unwrap();
    let bad_fresh_gen = RemoteHandle {
        id: 200,
        generation: 2,
        ..handle()
    };
    assert_eq!(
        table.allocate(bad_fresh_gen, 8, || panic!("fresh gen != 1 allocated")),
        Err(ProtocolError::Duplicate)
    );
    assert_eq!(table.high_water_id, None);
    assert_eq!(table.max_generation, 0);

    let h100 = RemoteHandle {
        id: 100,
        generation: 1,
        ..handle()
    };
    assert_eq!(
        table.allocate(h100, 8, || Err(ProtocolError::Malformed)),
        Err(ProtocolError::Malformed)
    );
    assert_eq!(table.high_water_id, None);
    assert_eq!(table.max_generation, 0);

    table.allocate(h100, 8, || Ok(100)).unwrap();
    assert_eq!(table.release(h100).unwrap(), Some(100));

    // Out-of-order fresh ID below high_water_id at generation 1 is rejected uniformly.
    let h50 = RemoteHandle {
        id: 50,
        generation: 1,
        ..handle()
    };
    assert_eq!(
        table.allocate(h50, 8, || panic!("out-of-order fresh ID allocated")),
        Err(ProtocolError::Duplicate)
    );

    // 2. Sparse monotonic IDs (2, 4, ..., 100 @ gen 1) with max_handles = 1 all succeed with
    //    strictly O(max_handles) memory; reuse requires strictly increasing generation > max_generation.
    let mut sparse =
        ResourceTable::new(JobId([1; 16]), SessionId([2; 16]), identity(), 1024, 1).unwrap();
    for step in 1..=50u64 {
        let h = RemoteHandle {
            id: step * 2,
            generation: 1,
            ..handle()
        };
        sparse.allocate(h, 8, || Ok(step)).unwrap();
        assert_eq!(sparse.release(h).unwrap(), Some(step));
        assert!(sparse.recent_releases.len() <= 1);
        assert_eq!(
            sparse.recent_release_order.len(),
            sparse.recent_releases.len()
        );
    }
    let stale_two_g1 = RemoteHandle {
        id: 2,
        generation: 1,
        ..handle()
    };
    assert_eq!(
        sparse.allocate(stale_two_g1, 8, || panic!("stale ID 2 gen 1 resurrected")),
        Err(ProtocolError::Duplicate)
    );
    let reuse_two_g2 = RemoteHandle {
        id: 2,
        generation: 2,
        ..handle()
    };
    sparse.allocate(reuse_two_g2, 8, || Ok(202)).unwrap();
    assert_eq!(sparse.max_generation, 2);
    assert_eq!(
        sparse.get(stale_two_g1, 0, 8),
        Err(ProtocolError::StaleHandle)
    );
    assert_eq!(sparse.get(reuse_two_g2, 0, 8), Ok(&202));
    assert_eq!(sparse.release(reuse_two_g2).unwrap(), Some(202));

    // Uniform invariant: once max_generation == 2, both ID 2 @ gen 2 and ID 4 @ gen 2 fail as
    // Duplicate, while ID 4 @ gen 3 succeeds and advances max_generation to 3.
    assert_eq!(
        sparse.allocate(reuse_two_g2, 8, || panic!("stale ID 2 gen 2 resurrected")),
        Err(ProtocolError::Duplicate)
    );
    let reuse_four_g2 = RemoteHandle {
        id: 4,
        generation: 2,
        ..handle()
    };
    assert_eq!(
        sparse.allocate(reuse_four_g2, 8, || panic!("gen <= max_generation allowed")),
        Err(ProtocolError::Duplicate)
    );
    let reuse_four_g3 = RemoteHandle {
        id: 4,
        generation: 3,
        ..handle()
    };
    sparse.allocate(reuse_four_g3, 8, || Ok(403)).unwrap();
    assert_eq!(sparse.max_generation, 3);
    assert_eq!(sparse.get(reuse_four_g3, 0, 8), Ok(&403));
    assert_eq!(sparse.release(reuse_four_g3).unwrap(), Some(403));

    // Fresh monotonic ID > high_water_id still starts cleanly at gen 1, and rejects gen != 1.
    let fresh_bad_gen = RemoteHandle {
        id: 200,
        generation: 4,
        ..handle()
    };
    assert_eq!(
        sparse.allocate(fresh_bad_gen, 8, || panic!("fresh ID gen != 1 allowed")),
        Err(ProtocolError::Duplicate)
    );
    let fresh_ok = RemoteHandle {
        id: 200,
        generation: 1,
        ..handle()
    };
    sparse.allocate(fresh_ok, 8, || Ok(200)).unwrap();
    assert_eq!(sparse.high_water_id, Some(200));
    assert_eq!(sparse.max_generation, 3);
    assert_eq!(sparse.release(fresh_ok).unwrap(), Some(200));
}

#[test]
fn protocol_artifact_chunks_are_ordered_bounded_and_digest_checked() {
    let spec = ArtifactSpec {
        id: ArtifactId(1),
        abi: ARTIFACT_ABI,
        kind: ArtifactKind::CpuImage,
        bytes: 6,
        digest: Digest::of(b"abcdef"),
        entries: Vec::new(),
    };
    let mut artifact = ArtifactAssembler::new(spec.clone(), &Limits::default()).unwrap();
    assert_eq!(artifact.push(spec.id, 1, b"abc"), Err(ProtocolError::Range));
    artifact.push(spec.id, 0, b"abc").unwrap();
    assert_eq!(artifact.push(spec.id, 0, b"abc"), Err(ProtocolError::Range));
    artifact.push(spec.id, 3, b"def").unwrap();
    assert_eq!(artifact.finish().unwrap(), b"abcdef");
    let mut artifact = ArtifactAssembler::new(spec, &Limits::default()).unwrap();
    artifact.push(ArtifactId(1), 0, b"abcdeg").unwrap();
    assert_eq!(artifact.finish(), Err(ProtocolError::Digest));
}

#[test]
fn protocol_accepted_is_not_completed_and_loss_closes_ledger() {
    let mut ledger = SubmissionLedger::new(Limits {
        max_inflight_bytes: 4,
        ..Limits::default()
    })
    .unwrap();
    ledger
        .accept(RequestId(1), CompletionId(1), 4, &[])
        .unwrap();
    assert!(!ledger.dependencies_complete(&[CompletionId(1)]));
    assert_eq!(
        ledger.accept(RequestId(2), CompletionId(2), 1, &[]),
        Err(ProtocolError::Budget)
    );
    assert_eq!(
        ledger.accept(RequestId(2), CompletionId(2), 0, &[CompletionId(9)]),
        Err(ProtocolError::Dependency)
    );
    assert_eq!(ledger.complete(CompletionId(1)), Ok(RequestId(1)));
    assert!(ledger.dependencies_complete(&[CompletionId(1)]));
    ledger
        .accept(RequestId(2), CompletionId(2), 4, &[CompletionId(1)])
        .unwrap();
    ledger.cancel();
    assert_eq!(ledger.complete(CompletionId(2)), Err(ProtocolError::Closed));
    assert_eq!(ledger.inflight_bytes(), 0);
}

#[test]
fn protocol_global_window_and_chunk_ranges_fail_closed() {
    assert_eq!(
        GlobalRange {
            start: u64::MAX,
            len: 2
        }
        .end(),
        Err(ProtocolError::Range)
    );
    assert_eq!(
        GlobalRange { start: 10, len: 1 }.contains(GlobalRange {
            start: u64::MAX,
            len: 1,
        }),
        Err(ProtocolError::Range)
    );
    assert!(
        LaunchWindow {
            global: GlobalRange {
                start: 100,
                len: 10
            },
            allocation_origin: 99,
            allocation_len: 12
        }
        .validate()
        .is_ok()
    );
    assert_eq!(
        LaunchWindow {
            global: GlobalRange {
                start: 100,
                len: 10
            },
            allocation_origin: 101,
            allocation_len: 12
        }
        .validate(),
        Err(ProtocolError::Range)
    );
    let envelope = Envelope {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        request: RequestId(1),
        message: Message::Write {
            handle: handle(),
            offset: u64::MAX,
            version: Version(1),
            data: vec![1],
            last: true,
            ack: true,
        },
    };
    assert_eq!(
        envelope.validate(&Limits::default()),
        Err(ProtocolError::Range)
    );
}

#[test]
fn protocol_dependency_completion_and_retirement_cannot_publish_early() {
    let mut ledger = SubmissionLedger::new(Limits::default()).unwrap();
    ledger
        .accept(RequestId(1), CompletionId(1), 0, &[])
        .unwrap();
    ledger
        .accept(RequestId(2), CompletionId(2), 0, &[CompletionId(1)])
        .unwrap();
    assert_eq!(
        ledger.complete(CompletionId(2)),
        Err(ProtocolError::Dependency)
    );
    ledger.complete(CompletionId(1)).unwrap();
    assert_eq!(
        ledger.retire_completion(CompletionId(1)),
        Err(ProtocolError::Dependency)
    );
    ledger.complete(CompletionId(2)).unwrap();
    ledger.retire_completion(CompletionId(1)).unwrap();
    assert_eq!(
        ledger.accept(RequestId(3), CompletionId(1), 0, &[]),
        Err(ProtocolError::Duplicate)
    );
}

fn wrap(message: Message) -> Envelope {
    Envelope {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        request: RequestId(7),
        message,
    }
}

fn gpu_descriptor(id: u32) -> PartitionDescriptor {
    PartitionDescriptor {
        id,
        memory_bytes: 16 * 1024 * 1024 * 1024,
        compute_major: 10,
        compute_minor: 0,
        sm_count: 148,
        max_threads_per_workgroup: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 232_448,
        collective_width: 32,
        unified_memory: false,
        supports_fp16: true,
        supports_bf16: true,
        supports_fp64: true,
    }
}

#[test]
fn protocol_gpu_messages_roundtrip_and_validate_bounds() {
    let limits = Limits::default();
    let h0 = handle();
    let h1 = RemoteHandle { id: 5, ..handle() };
    let remote_node_a = RemoteHandle {
        worker: WorkerId(9),
        id: 10,
        ..handle()
    };
    let remote_node_b = RemoteHandle {
        worker: WorkerId(9),
        id: 11,
        ..handle()
    };

    let valid_messages = vec![
        Message::Prepare(ArtifactSpec {
            id: ArtifactId(2),
            abi: ARTIFACT_ABI,
            kind: ArtifactKind::ModuleSource,
            bytes: 128,
            digest: Digest::of(b".version 8.0"),
            entries: vec!["entry_a".to_owned(), "entry_b".to_owned()],
        }),
        Message::AllocZeroed {
            partition: 0,
            handle: h0,
            bytes: 4096,
            alignment: 256,
        },
        Message::ClearRange {
            handle: h0,
            offset: 64,
            bytes: 128,
            version: Version(2),
        },
        Message::Write {
            handle: h0,
            offset: 0,
            version: Version(3),
            data: vec![1, 2, 3, 4],
            last: false,
            ack: false,
        },
        Message::Write {
            handle: h0,
            offset: 4,
            version: Version(3),
            data: vec![5, 6, 7, 8],
            last: true,
            ack: false,
        },
        Message::SubmitGpuBatch {
            launches: vec![GpuLaunch {
                artifact: ArtifactId(2),
                entry: "entry_a".to_owned(),
                logical_call: 1,
                partition: 0,
                grid: [4, 1, 1],
                block: [256, 1, 1],
                args: vec![
                    GpuArg::Buffer {
                        handle: h0,
                        offset_bytes: 0,
                        span_bytes: 4096,
                        write_version: Some(Version(2)),
                    },
                    GpuArg::Bytes(vec![0, 0, 0, 0, 16, 0, 0, 0]),
                ],
                waits: vec![CompletionId(1)],
                completion: CompletionId(2),
            }],
        },
        Message::Sync {
            partition: 0,
            completion: CompletionId(3),
        },
        Message::SetGpuTiming { enabled: true },
        Message::LocalPeerCopy {
            source: h0,
            destination: h1,
            source_byte_offset: 0,
            destination_byte_offset: 64,
            bytes: 256,
            version: Version(4),
            completion: CompletionId(4),
        },
        Message::BeginBroadcastPeer(BroadcastPeerRange {
            source: h0,
            source_byte_offset: 0,
            destinations: vec![
                PeerTarget {
                    handle: remote_node_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: remote_node_b,
                    byte_offset: 64,
                },
            ],
            bytes: 512,
            version: Version(5),
            produced: CompletionId(2),
            completion: CompletionId(5),
        }),
        Message::PeerBroadcastChunk {
            transfer: CompletionId(5),
            destinations: vec![
                PeerTarget {
                    handle: remote_node_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: remote_node_b,
                    byte_offset: 64,
                },
            ],
            chunk_offset: 0,
            version: Version(5),
            data: vec![7; 64],
            last: true,
        },
        Message::Fault {
            code: FaultCode::ContextLost,
            logical_call: Some(1),
            lane: None,
        },
    ];

    for message in valid_messages {
        let env = wrap(message);
        env.validate(&limits).expect("valid gpu envelope");
        let bytes = postcard::to_allocvec(&env).expect("serialize");
        let decoded: Envelope = postcard::from_bytes(&bytes).expect("deserialize");
        assert_eq!(decoded, env);
    }

    // Invalid ModuleSource specs: empty entries, unsorted/duplicate entries, or CpuImage with entries.
    assert_eq!(
        wrap(Message::Prepare(ArtifactSpec {
            id: ArtifactId(2),
            abi: ARTIFACT_ABI,
            kind: ArtifactKind::ModuleSource,
            bytes: 16,
            digest: Digest::of(b"ptx"),
            entries: Vec::new(),
        }))
        .validate(&limits),
        Err(ProtocolError::Budget)
    );
    assert_eq!(
        wrap(Message::Prepare(ArtifactSpec {
            id: ArtifactId(2),
            abi: ARTIFACT_ABI,
            kind: ArtifactKind::ModuleSource,
            bytes: 16,
            digest: Digest::of(b"ptx"),
            entries: vec!["z".to_owned(), "a".to_owned()],
        }))
        .validate(&limits),
        Err(ProtocolError::Malformed)
    );
    assert_eq!(
        wrap(Message::Prepare(ArtifactSpec {
            id: ArtifactId(2),
            abi: ARTIFACT_ABI,
            kind: ArtifactKind::CpuImage,
            bytes: 16,
            digest: Digest::of(b"cpu"),
            entries: vec!["unexpected".to_owned()],
        }))
        .validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Invalid AllocZeroed / ClearRange / SubmitGpuBatch / LocalPeerCopy / BeginBroadcastPeer.
    assert_eq!(
        wrap(Message::AllocZeroed {
            partition: 0,
            handle: h0,
            bytes: 0,
            alignment: 16,
        })
        .validate(&limits),
        Err(ProtocolError::Range)
    );
    assert_eq!(
        wrap(Message::ClearRange {
            handle: h0,
            offset: u64::MAX,
            bytes: 4,
            version: Version(1),
        })
        .validate(&limits),
        Err(ProtocolError::Range)
    );
    assert_eq!(
        wrap(Message::SubmitGpuBatch {
            launches: Vec::new()
        })
        .validate(&limits),
        Err(ProtocolError::Budget)
    );
    assert_eq!(
        wrap(Message::SubmitGpuBatch {
            launches: vec![GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k".to_owned(),
                logical_call: 1,
                partition: 0,
                grid: [1, 0, 1],
                block: [1, 1, 1],
                args: Vec::new(),
                waits: Vec::new(),
                completion: CompletionId(1),
            }]
        })
        .validate(&limits),
        Err(ProtocolError::Range)
    );
    // Zero-length or overflowing GPU buffer arguments fail closed.
    assert_eq!(
        wrap(Message::SubmitGpuBatch {
            launches: vec![GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k".to_owned(),
                logical_call: 1,
                partition: 0,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                args: vec![GpuArg::Buffer {
                    handle: h0,
                    offset_bytes: 0,
                    span_bytes: 0,
                    write_version: None,
                }],
                waits: Vec::new(),
                completion: CompletionId(1),
            }]
        })
        .validate(&limits),
        Err(ProtocolError::Range)
    );
    assert_eq!(
        wrap(Message::SubmitGpuBatch {
            launches: vec![GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k".to_owned(),
                logical_call: 1,
                partition: 0,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                args: vec![GpuArg::Buffer {
                    handle: h0,
                    offset_bytes: u64::MAX,
                    span_bytes: 4,
                    write_version: None,
                }],
                waits: Vec::new(),
                completion: CompletionId(1),
            }]
        })
        .validate(&limits),
        Err(ProtocolError::Range)
    );
    assert_eq!(
        wrap(Message::LocalPeerCopy {
            source: h0,
            destination: remote_node_a,
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 16,
            version: Version(1),
            completion: CompletionId(1),
        })
        .validate(&limits),
        Err(ProtocolError::Identity)
    );
    assert_eq!(
        wrap(Message::BeginBroadcastPeer(BroadcastPeerRange {
            source: h0,
            source_byte_offset: 0,
            destinations: vec![
                PeerTarget {
                    handle: remote_node_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: h1,
                    byte_offset: 0,
                },
            ],
            bytes: 16,
            version: Version(1),
            produced: CompletionId(1),
            completion: CompletionId(2),
        }))
        .validate(&limits),
        Err(ProtocolError::Identity)
    );
}

#[test]
fn protocol_gpu_admission_validates_partition_descriptors_and_zero_threads() {
    let available = Admission {
        protocol: PROTOCOL_VERSION,
        artifact_abi: ARTIFACT_ABI,
        build: Digest::of(b"gpu-build"),
        identity: identity(),
        device: DeviceClass::Cuda,
        partitions: 2,
        memory_bytes: 32 * 1024 * 1024 * 1024,
        threads: 0,
        features: FEATURE_GPU_ASYNC | FEATURE_PEER_FANOUT,
        limits: Limits::default(),
        partition_descriptors: vec![gpu_descriptor(0), gpu_descriptor(1)],
        non_peer_pairs: Vec::new(),
    };
    let requested = Admission {
        identity: Identity {
            worker: WorkerId(0),
            incarnation: Incarnation([1; 16]),
            role: ChannelRole::Coordinator,
        },
        partition_descriptors: Vec::new(),
        non_peer_pairs: Vec::new(),
        ..available.clone()
    };
    requested
        .validate_against(&available)
        .expect("CUDA coordinator request accepts threads == 0 and omitted descriptors");

    // Valid non_peer_pairs referencing declared descriptors pass validation.
    let host_staged = Admission {
        non_peer_pairs: vec![(0, 1), (1, 0)],
        ..available.clone()
    };
    host_staged
        .validate_self()
        .expect("valid non_peer_pairs pass validation");
    requested
        .validate_against(&host_staged)
        .expect("coordinator admits worker with non_peer_pairs");

    // Self-pair, duplicate pair, and unknown partition in non_peer_pairs fail closed.
    let self_pair = Admission {
        non_peer_pairs: vec![(0, 0)],
        ..available.clone()
    };
    assert_eq!(self_pair.validate_self(), Err(ProtocolError::Malformed));
    let dup_pair = Admission {
        non_peer_pairs: vec![(0, 1), (0, 1)],
        ..available.clone()
    };
    assert_eq!(dup_pair.validate_self(), Err(ProtocolError::Duplicate));
    let unknown_pair = Admission {
        non_peer_pairs: vec![(0, 99)],
        ..available.clone()
    };
    assert_eq!(unknown_pair.validate_self(), Err(ProtocolError::Malformed));

    // GPU worker admission must report one descriptor per partition (empty fails closed).
    let missing_worker_descriptors = Admission {
        partition_descriptors: Vec::new(),
        ..available.clone()
    };
    assert_eq!(
        missing_worker_descriptors.validate_self(),
        Err(ProtocolError::Budget)
    );
    assert_eq!(
        wrap(Message::Admitted(missing_worker_descriptors)).validate(&Limits::default()),
        Err(ProtocolError::Budget)
    );

    // Duplicate partition descriptor id fails closed.
    let dup = Admission {
        partition_descriptors: vec![gpu_descriptor(0), gpu_descriptor(0)],
        ..available.clone()
    };
    assert_eq!(dup.validate_self(), Err(ProtocolError::Duplicate));

    // Descriptor count mismatch with partitions fails closed.
    let mismatch = Admission {
        partition_descriptors: vec![gpu_descriptor(0)],
        ..available.clone()
    };
    assert_eq!(mismatch.validate_self(), Err(ProtocolError::Budget));

    // Inverted shared memory bounds fail closed.
    let mut bad_desc = gpu_descriptor(0);
    bad_desc.shared_memory_min_bytes = 64;
    bad_desc.shared_memory_max_bytes = 32;
    assert_eq!(bad_desc.validate(), Err(ProtocolError::Budget));

    // CPU admission still rejects threads == 0.
    let cpu = Admission {
        device: DeviceClass::Cpu,
        threads: 0,
        partition_descriptors: Vec::new(),
        ..available
    };
    assert_eq!(cpu.validate_against(&cpu), Err(ProtocolError::Budget));
}

#[test]
fn digest_of_file_matches_in_memory_digest() {
    let base = std::env::temp_dir().join(format!(
        "radix-device-cluster-digest-test-{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&base);
    let cases: [&[u8]; 3] = [
        b"",
        b"faber-cluster-build-identity",
        &vec![0x5a_u8; 200_000],
    ];
    for (idx, payload) in cases.iter().enumerate() {
        let path = base.join(format!("sample-{idx}.bin"));
        std::fs::write(&path, payload).expect("write digest fixture");
        let streamed = Digest::of_file(&path).expect("stream digest");
        assert_eq!(streamed, Digest::of(payload), "mismatch on case {idx}");
        let _ = std::fs::remove_file(&path);
    }
    let _ = std::fs::remove_dir(&base);
}

#[test]
fn begin_collective_plan_validation_checks_completion_steps_and_targets() {
    let wrap = |message| Envelope {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        request: RequestId(7),
        message,
    };
    let limits = Limits::default();
    let dst_w4 = RemoteHandle {
        worker: WorkerId(4),
        incarnation: Incarnation([8; 16]),
        id: 10,
        generation: 1,
    };
    let dst_w5 = RemoteHandle {
        worker: WorkerId(5),
        incarnation: Incarnation([9; 16]),
        id: 11,
        generation: 1,
    };
    let valid_send = BroadcastPeerRange {
        source: handle(),
        source_byte_offset: 0,
        destinations: vec![PeerTarget {
            handle: dst_w4,
            byte_offset: 64,
        }],
        bytes: 128,
        version: Version(0),
        produced: CompletionId(0),
        completion: CompletionId(12),
    };

    // Valid multi-step plan with waits and final_waits.
    let valid_plan = CollectivePlan {
        completion: CompletionId(100),
        steps: vec![CollectiveStep {
            wait_completions: vec![CompletionId(11)],
            sends: vec![valid_send.clone()],
        }],
        final_waits: vec![CompletionId(13)],
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(valid_plan.clone())).validate(&limits),
        Ok(())
    );

    // Valid leaf-only plan (no sends, waits for incoming transfer).
    let leaf_plan = CollectivePlan {
        completion: CompletionId(101),
        steps: Vec::new(),
        final_waits: vec![CompletionId(12)],
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(leaf_plan)).validate(&limits),
        Ok(())
    );

    // Completion zero is rejected.
    let mut zero_completion = valid_plan.clone();
    zero_completion.completion = CompletionId(0);
    assert_eq!(
        wrap(Message::BeginCollectivePlan(zero_completion)).validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Completely empty plan is rejected.
    let empty_plan = CollectivePlan {
        completion: CompletionId(102),
        steps: Vec::new(),
        final_waits: Vec::new(),
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(empty_plan)).validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Step with no sends is rejected.
    let empty_step_plan = CollectivePlan {
        completion: CompletionId(103),
        steps: vec![CollectiveStep {
            wait_completions: vec![CompletionId(11)],
            sends: Vec::new(),
        }],
        final_waits: Vec::new(),
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(empty_step_plan)).validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Send targeting mixed destination workers is rejected.
    let mut mixed_dests = valid_send.clone();
    mixed_dests.destinations.push(PeerTarget {
        handle: dst_w5,
        byte_offset: 64,
    });
    let mixed_plan = CollectivePlan {
        completion: CompletionId(104),
        steps: vec![CollectiveStep {
            wait_completions: Vec::new(),
            sends: vec![mixed_dests],
        }],
        final_waits: Vec::new(),
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(mixed_plan)).validate(&limits),
        Err(ProtocolError::Identity)
    );

    // Zero-byte send is rejected.
    let mut zero_bytes = valid_send;
    zero_bytes.bytes = 0;
    let zero_bytes_plan = CollectivePlan {
        completion: CompletionId(105),
        steps: vec![CollectiveStep {
            wait_completions: Vec::new(),
            sends: vec![zero_bytes],
        }],
        final_waits: Vec::new(),
    };
    assert_eq!(
        wrap(Message::BeginCollectivePlan(zero_bytes_plan)).validate(&limits),
        Err(ProtocolError::Range)
    );
}

#[test]
fn subcluster_admission_slab_window_and_subspan_messages_validate() {
    let limits = Limits::default();

    // Sub-cluster controller reporting 512 leaf partitions with 1 representative descriptor.
    let sub_admission = Admission {
        protocol: PROTOCOL_VERSION,
        artifact_abi: ARTIFACT_ABI,
        build: Digest([9; 32]),
        identity: Identity {
            worker: WorkerId(1),
            incarnation: Incarnation([1; 16]),
            role: ChannelRole::Worker,
        },
        device: DeviceClass::Cuda,
        partitions: 512,
        memory_bytes: 512 * 1024 * 1024,
        threads: 0,
        features: FEATURE_GPU_ASYNC
            | FEATURE_PEER_FANOUT
            | FEATURE_AXIS_COLLECTIVE
            | FEATURE_SUBCLUSTER,
        limits: limits.clone(),
        partition_descriptors: vec![gpu_descriptor(0)],
        non_peer_pairs: Vec::new(),
    };
    sub_admission
        .validate_self()
        .expect("valid sub-cluster admission");

    // Valid AllocSlabWindow round-trips and passes validation.
    let slab_msg = Message::AllocSlabWindow {
        handle: handle(),
        global_len_bytes: 4096,
        spec: WireSlabSpec {
            row_bytes: 4,
            align_rows: 1,
            halo_bytes: 4,
        },
        owned_lo: 1024,
        owned_hi: 2048,
        extent_lo: 1020,
        extent_hi: 2052,
        zeroed: true,
    };
    wrap(slab_msg.clone())
        .validate(&limits)
        .expect("valid AllocSlabWindow");
    let encoded = postcard::to_allocvec(&slab_msg).expect("encode");
    let decoded: Message = postcard::from_bytes(&encoded).expect("decode");
    assert_eq!(decoded, slab_msg);

    // Inverted slab window is rejected.
    let bad_slab = Message::AllocSlabWindow {
        handle: handle(),
        global_len_bytes: 4096,
        spec: WireSlabSpec {
            row_bytes: 4,
            align_rows: 1,
            halo_bytes: 4,
        },
        owned_lo: 2048,
        owned_hi: 1024,
        extent_lo: 1020,
        extent_hi: 2052,
        zeroed: false,
    };
    assert_eq!(wrap(bad_slab).validate(&limits), Err(ProtocolError::Range));

    // Valid SubmitSubSpan passes validation; inverted unit range is rejected.
    let sub_launch = SubSpanLaunch {
        artifact: ArtifactId(1),
        entry: "smooth_slab".to_owned(),
        logical_call: 3,
        grid: [16, 1, 1],
        block: [32, 1, 1],
        args: vec![GpuArg::Buffer {
            handle: handle(),
            offset_bytes: 0,
            span_bytes: 1032,
            write_version: None,
        }],
        span: WireLaunchSpan::Split {
            lane_range_arg: WireInlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            lanes: 512,
            own_writes: vec![WireUnitWrite {
                argument: 0,
                base_bytes: 0,
                bytes_per_unit: 4,
                extent: WireUnitExtent::Whole,
            }],
            min_nonzero_u32: Vec::new(),
            fault_records: Vec::new(),
            slab_bindings: Vec::new(),
        },
        unit_start: 128,
        unit_end: 256,
        completion: CompletionId(7),
    };
    wrap(Message::SubmitSubSpan(sub_launch.clone()))
        .validate(&limits)
        .expect("valid SubmitSubSpan");

    let mut bad_sub = sub_launch;
    bad_sub.unit_start = 300;
    bad_sub.unit_end = 256;
    assert_eq!(
        wrap(Message::SubmitSubSpan(bad_sub)).validate(&limits),
        Err(ProtocolError::Range)
    );
}

#[test]
fn worker_stats_sub_leaf_peak_bytes_round_trips_and_validates_cardinality() {
    let limits = Limits::default();

    // Asymmetric per-leaf peaks round-trip in partition order with aggregate max kept separate.
    let asymmetric = WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100, 1],
        ..WorkerStats::default()
    };
    let msg = Message::Stats(asymmetric.clone());
    wrap(msg.clone())
        .validate(&limits)
        .expect("valid asymmetric leaf peaks");
    let encoded = postcard::to_allocvec(&msg).expect("encode Stats");
    let decoded: Message = postcard::from_bytes(&encoded).expect("decode Stats");
    assert_eq!(decoded, msg);
    let Message::Stats(decoded_stats) = decoded else {
        panic!("expected Message::Stats");
    };
    assert_eq!(decoded_stats.sub_leaf_peak_bytes, vec![100, 1]);
    assert_eq!(decoded_stats.sub_max_partition_peak_bytes, 100);

    // Missing per-leaf peaks (empty vector) remain valid and never manufacture entries.
    let missing = WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: Vec::new(),
        ..WorkerStats::default()
    };
    let missing_msg = Message::Stats(missing.clone());
    wrap(missing_msg.clone())
        .validate(&limits)
        .expect("empty leaf peaks indicate missing telemetry");
    let decoded_missing: Message =
        postcard::from_bytes(&postcard::to_allocvec(&missing_msg).expect("encode"))
            .expect("decode");
    assert_eq!(decoded_missing, missing_msg);

    // Truncated non-empty leaf peak vector is rejected as malformed.
    let truncated = WorkerStats {
        sub_global_partitions: 2,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100],
        ..WorkerStats::default()
    };
    assert_eq!(
        wrap(Message::Stats(truncated)).validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Non-empty leaf peaks with zero global partitions are rejected as malformed.
    let zero_global = WorkerStats {
        sub_global_partitions: 0,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100, 1],
        ..WorkerStats::default()
    };
    assert_eq!(
        wrap(Message::Stats(zero_global)).validate(&limits),
        Err(ProtocolError::Malformed)
    );

    // Over-limit leaf peaks are rejected by both validate() and bounded_vec deserialization.
    let oversized = WorkerStats {
        sub_global_partitions: (MAX_COLLECTION_ITEMS + 1) as u64,
        sub_max_partition_peak_bytes: 100,
        sub_leaf_peak_bytes: vec![100; MAX_COLLECTION_ITEMS + 1],
        ..WorkerStats::default()
    };
    assert_eq!(
        wrap(Message::Stats(oversized.clone())).validate(&limits),
        Err(ProtocolError::Budget)
    );
    let oversized_bytes = postcard::to_allocvec(&Message::Stats(oversized)).expect("encode");
    assert!(postcard::from_bytes::<Message>(&oversized_bytes).is_err());
}
