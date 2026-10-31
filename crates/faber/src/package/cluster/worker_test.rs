use super::super::config::{IdentityFiles, MemberConfig, PartitionConfig};
use super::*;
use wire::{Incarnation, JobId, SessionId, WorkerId};

fn state() -> WorkerState {
    let incarnation = Incarnation([1; 16]);
    WorkerState::new(ClusterWorkerConfig {
        job: JobId([1; 16]),
        session: SessionId([2; 16]),
        worker: WorkerId(1),
        incarnation,
        endpoint: "127.0.0.1:19001".to_owned(),
        partitions: vec![PartitionConfig {
            id: 7,
            threads: 2,
            budget_bytes: 1024,
        }],
        identity: IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
        },
        members: vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation,
                endpoint: "127.0.0.1:19001".to_owned(),
                certificate_sha256: Digest([1; 32]),
            },
        ],
        allow_non_loopback: false,
        timeout_ms: 30_000,
    })
    .expect("worker state")
}
fn handle(_state: &WorkerState, id: u64) -> RemoteHandle {
    RemoteHandle {
        worker: WorkerId(1),
        incarnation: Incarnation([1; 16]),
        id,
        generation: 1,
    }
}
fn allocate(state: &mut WorkerState, handle: RemoteHandle, bytes: u64) {
    dispatch(
        state,
        RequestId(1),
        Message::Allocate {
            partition: 7,
            handle,
            bytes,
            alignment: 16,
        },
    )
    .expect("allocate private store");
}

#[test]
fn worker_private_store_tracks_versions_by_byte_range_and_rejects_rollback() {
    let mut state = state();
    let handle = handle(&state, 1);
    allocate(&mut state, handle, 16);
    state
        .write(handle, 0, Version(1), &[1; 16])
        .expect("initial version");
    state
        .write(handle, 4, Version(2), &[2; 4])
        .expect("halo advances independently");
    assert_eq!(
        state.read(handle, 4, 4, Version(2)).expect("new range"),
        vec![2; 4]
    );
    assert!(state.read(handle, 0, 16, Version(1)).is_err());
    assert_eq!(
        state
            .read(handle, 8, 8, Version(1))
            .expect("unmodified owned range"),
        vec![1; 8]
    );
    assert!(state.write(handle, 4, Version(1), &[9; 4]).is_err());
    assert_eq!(
        state
            .read(handle, 4, 4, Version(2))
            .expect("rollback wrote nothing"),
        vec![2; 4]
    );
}

#[test]
fn worker_exact_i32_reduction_reads_only_the_declared_resident_range() {
    let mut state = state();
    let handle = handle(&state, 2);
    allocate(&mut state, handle, 16);
    let data: Vec<u8> = [99i32, i32::MAX, -4, 99]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    state.write(handle, 0, Version(3), &data).expect("upload");
    let messages = dispatch(
        &mut state,
        RequestId(2),
        Message::ReduceI32 {
            handle,
            offset_bytes: 4,
            elements: 2,
            version: Version(3),
            after: CompletionId(0),
            completion: CompletionId(17),
        },
    )
    .expect("partial reduction");
    assert_eq!(
        messages,
        vec![Message::ReducedI64 {
            completion: CompletionId(17),
            value: i64::from(i32::MAX) - 4
        }]
    );
    assert!(state.completed.contains(&CompletionId(17)));
}

#[test]
fn worker_peer_chunks_require_contiguous_offsets_and_publish_only_on_final_chunk() {
    let mut state = state();
    let handle = handle(&state, 3);
    allocate(&mut state, handle, 16);
    let first = Message::PeerChunk {
        transfer: CompletionId(8),
        destination: handle,
        offset: 4,
        version: Version(2),
        data: vec![1; 4],
        last: false,
    };
    assert!(
        dispatch(&mut state, RequestId(1), first)
            .expect("first chunk")
            .is_empty()
    );
    assert!(!state.completed.contains(&CompletionId(8)));
    let bad = Message::PeerChunk {
        transfer: CompletionId(8),
        destination: handle,
        offset: 4,
        version: Version(2),
        data: vec![2; 4],
        last: true,
    };
    assert!(dispatch(&mut state, RequestId(2), bad).is_err());
    let last = Message::PeerChunk {
        transfer: CompletionId(8),
        destination: handle,
        offset: 8,
        version: Version(2),
        data: vec![2; 4],
        last: true,
    };
    assert_eq!(
        dispatch(&mut state, RequestId(3), last).expect("final chunk"),
        vec![Message::Completed {
            completion: CompletionId(8)
        }]
    );
    assert_eq!(
        state.read(handle, 4, 8, Version(2)).expect("peer range"),
        vec![1, 1, 1, 1, 2, 2, 2, 2]
    );
}

#[test]
fn worker_resource_admission_rejects_before_native_allocation() {
    let mut state = state();
    let original = handle(&state, 1);
    allocate(&mut state, original, 16);
    let before = state.snapshot();
    let duplicate = dispatch(
        &mut state,
        RequestId(2),
        Message::Allocate {
            partition: 7,
            handle: original,
            bytes: 16,
            alignment: 16,
        },
    )
    .expect_err("repeated resource handle");
    assert_eq!(duplicate.protocol, Some(wire::ProtocolError::Duplicate));
    assert_eq!(
        duplicate.fault_code(FaultCode::Execution),
        FaultCode::Malformed
    );
    assert_eq!(state.snapshot().allocation_calls, before.allocation_calls);
    assert_eq!(state.snapshot().resource_bytes, before.resource_bytes);
    let too_big = handle(&state, 2);
    let over_budget = dispatch(
        &mut state,
        RequestId(3),
        Message::Allocate {
            partition: 7,
            handle: too_big,
            bytes: 2048,
            alignment: 16,
        },
    )
    .expect_err("allocation exceeds worker budget");
    assert_eq!(over_budget.protocol, Some(wire::ProtocolError::Budget));
    assert_eq!(
        over_budget.fault_code(FaultCode::Execution),
        FaultCode::Budget
    );
    assert_eq!(state.snapshot().allocation_calls, before.allocation_calls);
    assert_eq!(
        state.read(original, 0, 16, Version(0)).unwrap(),
        vec![0; 16]
    );
}

#[test]
fn worker_verified_write_bytes_exclude_untouched_halos() {
    let mut state = state();
    let buffer = handle(&state, 1);
    allocate(&mut state, buffer, 16);
    state.write(buffer, 4, Version(1), &[7; 8]).unwrap();
    let binding = wire::BufferBinding {
        slot: 0,
        handle: buffer,
        byte_offset: 0,
        byte_len: 16,
        logical_bytes: 16,
        origin_bytes: 0,
        version: Version(1),
        writable: true,
        write_bytes: Some(wire::GlobalRange { start: 4, len: 8 }),
        write_version: Version(2),
    };
    let (offset, bytes) = binding_version_range(&binding).unwrap();
    assert_eq!((offset, bytes), (4, 8));
    state
        .allocation(buffer, offset, bytes)
        .unwrap()
        .require_version(offset, bytes, Version(1))
        .unwrap();
    state
        .resources
        .get_mut(buffer, offset, bytes)
        .unwrap()
        .set_version(offset, bytes, Version(2))
        .unwrap();
    assert!(state.read(buffer, 0, 4, Version(0)).is_ok());
    assert!(state.read(buffer, 4, 8, Version(2)).is_ok());
    assert!(state.read(buffer, 12, 4, Version(0)).is_ok());
    assert!(state.read(buffer, 0, 16, Version(2)).is_err());
}

#[test]
fn worker_batch_runs_two_three_thread_partitions_concurrently_without_state_lock() {
    use radix::module::{lexer::Interner, semantic::TypeTable};
    use radix_mir::{MirInterner, MirProgram, MirValidationContext, ValidatedMir};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;
    let mut config = state().config.clone();
    config.partitions = vec![
        PartitionConfig {
            id: 7,
            threads: 3,
            budget_bytes: 1024,
        },
        PartitionConfig {
            id: 8,
            threads: 3,
            budget_bytes: 1024,
        },
    ];
    let mut state = WorkerState::new(config).unwrap();
    let gate = Arc::new((Mutex::new((0usize, false, BTreeSet::new())), Condvar::new()));
    let seen = gate.clone();
    let engine = Arc::new(radix_device_cpu::ClosureEngine::new().with_kernel(
        "rendezvous",
        move |_| {
            let (lock, ready) = &*seen;
            let mut progress = lock.lock().unwrap();
            progress.0 += 1;
            progress
                .2
                .insert(format!("{:?}", std::thread::current().id()));
            ready.notify_all();
            let (progress, timeout) = ready
                .wait_timeout_while(progress, Duration::from_secs(2), |progress| !progress.1)
                .unwrap();
            if timeout.timed_out() && !progress.1 {
                return Err("private partition pools did not overlap".to_owned());
            }
            Ok(())
        },
    ));
    let source = ModuleSource::new(
        b"concurrent-worker-test".to_vec(),
        vec!["rendezvous".to_owned()],
    );
    let mut modules = BTreeMap::new();
    for partition in [7, 8] {
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
            engine.clone(),
            NonZeroUsize::new(3).unwrap(),
        )));
        let mut runtime = registry
            .open_workers(
                DeviceSelection::Class(DeviceClass::Cpu),
                BudgetRequest::Declared(1024),
                NonZeroU32::new(3),
            )
            .unwrap()
            .runtime;
        modules.insert(partition, runtime.compile(&source).unwrap());
        state.runtimes.insert(partition, runtime);
    }
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Owned(Arc::new(interner.clone()));
    let validated = ValidatedMir::new(MirProgram { functions: vec![] }, context).unwrap();
    let image = Arc::new(
        crate::package::device::cpu_engine::cpu_image(&validated, vec![], interner).unwrap(),
    );
    state.prepared.insert(
        ArtifactId(1),
        Prepared {
            _image: image,
            entries: vec!["rendezvous".to_owned()],
            modules,
        },
    );
    let state = Arc::new(Mutex::new(state));
    let launches: Vec<_> = [7, 8]
        .into_iter()
        .enumerate()
        .map(|(index, partition)| wire::Launch {
            artifact: ArtifactId(1),
            entry: 0,
            logical_call: 1,
            partition,
            window: wire::LaunchWindow {
                global: wire::GlobalRange { start: 0, len: 192 },
                allocation_origin: 0,
                allocation_len: 192,
            },
            bindings: vec![],
            scalars: vec![wire::InlineBinding {
                slot: 0,
                data: vec![0],
            }],
            waits: vec![],
            completion: CompletionId(index as u64 + 1),
        })
        .collect();
    let running = state.clone();
    let executor = std::thread::spawn(move || execute_batch(&running, launches));
    let (lock, ready) = &*gate;
    let progress = lock.lock().unwrap();
    let (mut progress, timeout) = ready
        .wait_timeout_while(progress, Duration::from_secs(2), |progress| progress.0 < 6)
        .unwrap();
    let count = progress.0;
    let threads = progress.2.len();
    let unlocked = state.try_lock().is_ok();
    progress.1 = true;
    ready.notify_all();
    drop(progress);
    let completed = executor
        .join()
        .unwrap()
        .map_err(|error| error.error.message)
        .unwrap();
    assert!(
        !timeout.timed_out(),
        "both three-thread pools must make progress together"
    );
    assert_eq!(count, 6);
    assert_eq!(threads, 6);
    assert!(unlocked, "compute must not own the worker state mutex");
    assert_eq!(completed, vec![CompletionId(1), CompletionId(2)]);
    let stats = state.lock().unwrap().snapshot();
    assert_eq!(stats.runtime_threads, 6);
    assert_eq!(stats.completed_launches, 2);
}

#[test]
fn worker_transfer_snapshot_is_bounded_and_retains_each_source_lease_until_ack() {
    let mut resident = state();
    resident.config.members.push(MemberConfig {
        worker: WorkerId(2),
        incarnation: Incarnation([2; 16]),
        endpoint: "127.0.0.1:19002".to_owned(),
        certificate_sha256: Digest([2; 32]),
    });
    let config = resident.config.clone();
    let source = handle(&resident, 1);
    allocate(&mut resident, source, 16);
    resident.write(source, 0, Version(1), &[7; 16]).unwrap();
    let resident = Arc::new(Mutex::new(resident));
    let transfer = wire::PeerRange {
        source,
        destination: RemoteHandle {
            worker: WorkerId(2),
            incarnation: Incarnation([2; 16]),
            id: 2,
            generation: 1,
        },
        source_byte_offset: 0,
        destination_byte_offset: 0,
        bytes: 4,
        version: Version(1),
        produced: CompletionId(0),
        consumers: vec![],
        completion: CompletionId(8),
    };
    let (first, lease1) = snapshot_transfer(&resident, &config, &transfer).unwrap();
    let mut second_transfer = transfer.clone();
    second_transfer.completion = CompletionId(9);
    second_transfer.source_byte_offset = 4;
    let (second, lease2) = snapshot_transfer(&resident, &config, &second_transfer).unwrap();
    assert_eq!(first, vec![7; 4]);
    assert_eq!(second, vec![7; 4]);
    assert_eq!(resident.lock().unwrap().inflight_snapshot_bytes, 8);
    assert!(snapshot_transfer(&resident, &config, &transfer).is_err());
    drop(lease1);
    assert_eq!(resident.lock().unwrap().inflight_snapshot_bytes, 4);
    assert!(
        resident
            .lock()
            .unwrap()
            .write(source, 4, Version(2), &[9; 4])
            .is_err()
    );
    drop(lease2);
    assert_eq!(resident.lock().unwrap().inflight_snapshot_bytes, 0);
    resident
        .lock()
        .unwrap()
        .write(source, 0, Version(2), &[9; 4])
        .unwrap();
}

#[test]
fn worker_retirement_clears_history_but_never_satisfies_unknown_dependencies() {
    let mut resident = state();
    let buffer = handle(&resident, 1);
    allocate(&mut resident, buffer, 4);
    resident.write(buffer, 0, Version(3), &[9; 4]).unwrap();
    resident.reserve_completion(CompletionId(7)).unwrap();
    assert!(resident.retire_completed(CompletionId(7)).is_err());
    resident.complete(CompletionId(7)).unwrap();
    resident.retire_completed(CompletionId(7)).unwrap();
    assert_eq!(resident.completed, BTreeSet::from([CompletionId(0)]));
    assert_eq!(resident.used_completions.len(), 0);
    assert!(resident.wait_for(&[CompletionId(7)]).is_err());
    assert!(resident.wait_for(&[CompletionId(0)]).is_ok());
    assert!(resident.reserve_completion(CompletionId(7)).is_err());
    resident.reserve_completion(CompletionId(8)).unwrap();
    resident.complete(CompletionId(8)).unwrap();
    assert!(resident.retire_completed(CompletionId(7)).is_err());
    resident.retire_completed(CompletionId(8)).unwrap();
    assert_eq!(resident.read(buffer, 0, 4, Version(3)).unwrap(), vec![9; 4]);
}

#[test]
fn worker_bidirectional_tls_halos_can_write_disjoint_ranges_of_leased_inputs() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
    };
    let left_listener = wire::Listener::loopback(0).unwrap();
    let right_listener = wire::Listener::loopback(0).unwrap();
    let left_address = left_listener.local_addr().unwrap().to_string();
    let right_address = right_listener.local_addr().unwrap().to_string();
    let mut left_config = state().config.clone();
    left_config.endpoint = left_address.clone();
    left_config.identity = identity_files("worker");
    left_config.timeout_ms = 2000;
    let left_fingerprint = Digest::of(&std::fs::read(&left_config.identity.certificate).unwrap());
    let right_identity = identity_files("worker2");
    let right_fingerprint = Digest::of(&std::fs::read(&right_identity.certificate).unwrap());
    left_config.members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: Digest([0; 32]),
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: Incarnation([1; 16]),
            endpoint: left_address,
            certificate_sha256: left_fingerprint,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: Incarnation([2; 16]),
            endpoint: right_address.clone(),
            certificate_sha256: right_fingerprint,
        },
    ];
    let mut right_config = left_config.clone();
    right_config.worker = WorkerId(2);
    right_config.incarnation = Incarnation([2; 16]);
    right_config.endpoint = right_address;
    right_config.identity = right_identity;
    let mut left = WorkerState::new(left_config.clone()).unwrap();
    let mut right = WorkerState::new(right_config.clone()).unwrap();
    let left_handle = handle(&left, 1);
    let right_handle = RemoteHandle {
        worker: WorkerId(2),
        incarnation: Incarnation([2; 16]),
        id: 1,
        generation: 1,
    };
    allocate(&mut left, left_handle, 16);
    allocate(&mut right, right_handle, 16);
    left.write(left_handle, 4, Version(1), &[11; 8]).unwrap();
    right.write(right_handle, 4, Version(1), &[22; 8]).unwrap();
    let left = Arc::new(Mutex::new(left));
    let right = Arc::new(Mutex::new(right));
    let forward = wire::PeerRange {
        source: left_handle,
        destination: right_handle,
        source_byte_offset: 8,
        destination_byte_offset: 12,
        bytes: 4,
        version: Version(1),
        produced: CompletionId(0),
        consumers: vec![],
        completion: CompletionId(8),
    };
    let reverse = wire::PeerRange {
        source: right_handle,
        destination: left_handle,
        source_byte_offset: 4,
        destination_byte_offset: 0,
        bytes: 4,
        version: Version(1),
        produced: CompletionId(0),
        consumers: vec![],
        completion: CompletionId(9),
    };
    let (left_snapshot, left_lease) = snapshot_transfer(&left, &left_config, &forward).unwrap();
    let (right_snapshot, right_lease) = snapshot_transfer(&right, &right_config, &reverse).unwrap();
    assert!(
        left.lock()
            .unwrap()
            .write(left_handle, 8, Version(2), &[99; 4])
            .is_err()
    );
    assert!(
        right
            .lock()
            .unwrap()
            .write(right_handle, 4, Version(2), &[99; 4])
            .is_err()
    );
    let build = Digest::of(b"bidirectional-halo-test");
    std::thread::scope(|scope| {
        let left_server = scope.spawn(|| {
            let channel = left_listener
                .accept(
                    &left_config.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(2),
                )
                .unwrap();
            serve_channel(
                channel,
                left_config.clone(),
                build,
                left.clone(),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        });
        let right_server = scope.spawn(|| {
            let channel = right_listener
                .accept(
                    &right_config.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(2),
                )
                .unwrap();
            serve_channel(
                channel,
                right_config.clone(),
                build,
                right.clone(),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        });
        let send_left = scope
            .spawn(|| send_snapshot_to_peer(&left, &left_config, build, &forward, &left_snapshot));
        let send_right = scope.spawn(|| {
            send_snapshot_to_peer(&right, &right_config, build, &reverse, &right_snapshot)
        });
        send_left.join().unwrap().unwrap();
        send_right.join().unwrap().unwrap();
        left_server.join().unwrap();
        right_server.join().unwrap();
    });
    drop(left_lease);
    drop(right_lease);
    assert_eq!(
        left.lock()
            .unwrap()
            .read(left_handle, 0, 4, Version(1))
            .unwrap(),
        vec![22; 4]
    );
    assert_eq!(
        right
            .lock()
            .unwrap()
            .read(right_handle, 12, 4, Version(1))
            .unwrap(),
        vec![11; 4]
    );
}

#[test]
fn worker_channel_reports_typed_stale_handle_faults_and_cleans_up() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
    };
    let listener = wire::Listener::loopback(0).unwrap();
    let address = listener.local_addr().unwrap();
    let mut config = state().config.clone();
    config.endpoint = address.to_string();
    config.identity = identity_files("worker");
    let worker_certificate = Digest::of(&std::fs::read(&config.identity.certificate).unwrap());
    let coordinator_files = identity_files("coordinator");
    let coordinator_certificate =
        Digest::of(&std::fs::read(&coordinator_files.certificate).unwrap());
    config.members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coordinator_certificate,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: config.incarnation,
            endpoint: address.to_string(),
            certificate_sha256: worker_certificate,
        },
    ];
    let server_tls = config.server_tls().unwrap();
    let server_config = config.clone();
    let state = Arc::new(Mutex::new(WorkerState::new(config.clone()).unwrap()));
    let stop = Arc::new(AtomicBool::new(false));
    let build = Digest::of(b"worker-stale-handle-protocol-test");
    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let channel = listener
                .accept(&server_tls, wire::Limits::default(), Duration::from_secs(2))
                .unwrap();
            serve_channel(channel, server_config, build, state.clone(), stop.clone()).unwrap();
        });
        let client_tls = wire::TlsClientConfig::new(
            coordinator_files.credentials().unwrap(),
            [worker_certificate],
        )
        .unwrap();
        let mut channel = Channel::connect(
            address,
            "localhost",
            &client_tls,
            wire::Limits::default(),
            Duration::from_secs(2),
        )
        .unwrap();
        let coordinator = config.member_identity(WorkerId(0), Incarnation([0; 16]));
        let worker = config.identity();
        channel
            .authorize(PeerAuthorization {
                job: config.job,
                session: config.session,
                identity: worker,
                certificate: worker_certificate,
                capabilities: config.admission(worker, build).unwrap(),
            })
            .unwrap();
        let send = |channel: &mut Channel, request, message| {
            channel
                .send(&response(&config, RequestId(request), message))
                .unwrap();
            channel.receive().unwrap().message
        };
        assert!(matches!(
            send(
                &mut channel,
                1,
                Message::Admit(config.admission(coordinator, build).unwrap())
            ),
            Message::Admitted(_)
        ));
        let wrong_incarnation = RemoteHandle {
            worker: WorkerId(1),
            incarnation: Incarnation([9; 16]),
            id: 41,
            generation: 1,
        };
        assert!(matches!(
            send(
                &mut channel,
                2,
                Message::Allocate {
                    partition: 7,
                    handle: wrong_incarnation,
                    bytes: 16,
                    alignment: 16,
                }
            ),
            Message::Fault {
                code: FaultCode::StaleHandle,
                logical_call: None,
                lane: None,
            }
        ));
        let handle = RemoteHandle {
            worker: WorkerId(1),
            incarnation: config.incarnation,
            id: 42,
            generation: 1,
        };
        assert!(matches!(
            send(
                &mut channel,
                3,
                Message::Allocate {
                    partition: 7,
                    handle,
                    bytes: 16,
                    alignment: 16,
                }
            ),
            Message::Allocated { handle: allocated } if allocated == handle
        ));
        assert!(matches!(
            send(
                &mut channel,
                4,
                Message::Read {
                    handle: RemoteHandle {
                        generation: 2,
                        ..handle
                    },
                    offset: 0,
                    bytes: 1,
                    version: Version(0),
                    after: CompletionId(0),
                }
            ),
            Message::Fault {
                code: FaultCode::StaleHandle,
                logical_call: None,
                lane: None,
            }
        ));
        assert!(matches!(
            send(&mut channel, 5, Message::Release { handle }),
            Message::Released { handle: released } if released == handle
        ));
        assert!(matches!(
            send(
                &mut channel,
                6,
                Message::Read {
                    handle,
                    offset: 0,
                    bytes: 1,
                    version: Version(0),
                    after: CompletionId(0),
                }
            ),
            Message::Fault {
                code: FaultCode::StaleHandle,
                logical_call: None,
                lane: None,
            }
        ));
        assert!(matches!(
            send(&mut channel, 7, Message::Inspect),
            Message::Stats(stats) if stats.resource_bytes == 0
        ));
        let pending_cleanup = RemoteHandle { id: 43, ..handle };
        assert!(matches!(
            send(
                &mut channel,
                8,
                Message::Allocate {
                    partition: 7,
                    handle: pending_cleanup,
                    bytes: 16,
                    alignment: 16,
                }
            ),
            Message::Allocated { handle: allocated } if allocated == pending_cleanup
        ));
        assert!(matches!(
            send(&mut channel, 9, Message::Close),
            Message::Closed
        ));
        server.join().unwrap();
    });
    let locked = state.lock().unwrap();
    assert!(locked.closed);
    assert_eq!(locked.resources.used_bytes(), 0);
}
