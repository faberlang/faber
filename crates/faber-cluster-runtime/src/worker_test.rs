#![cfg(feature = "private-tests")]
use super::super::config::{IdentityFiles, MemberConfig, PartitionConfig, WorkerDeviceKind};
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
        device: WorkerDeviceKind::Cpu,
        partitions: vec![PartitionConfig {
            id: 7,
            threads: 2,
            budget_bytes: 1024,
            device_ordinal: None,
        }],
        identity: IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        members: vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation,
                endpoint: "127.0.0.1:19001".to_owned(),
                certificate_sha256: Digest([1; 32]),
                server_name: None,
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
    use radix_lexer::Interner;
    use radix_mir::{MirInterner, MirProgram, MirValidationContext, ValidatedMir};
    use radix_types::TypeTable;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;
    let mut config = state().config.clone();
    config.partitions = vec![
        PartitionConfig {
            id: 7,
            threads: 3,
            budget_bytes: 1024,
            device_ordinal: None,
        },
        PartitionConfig {
            id: 8,
            threads: 3,
            budget_bytes: 1024,
            device_ordinal: None,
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
        state.runtimes.insert_idle(partition, runtime);
    }
    let types = TypeTable::new();
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Owned(Arc::new(interner.clone()));
    let validated = ValidatedMir::new(MirProgram { functions: vec![] }, context).unwrap();
    let image = Arc::new(
        faber_device_runtime::device::cpu_engine::cpu_image(&validated, vec![], interner).unwrap(),
    );
    state.prepared.insert(
        ArtifactId(1),
        Prepared {
            _image: Some(image),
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
        server_name: None,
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
        inline: None,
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
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: Incarnation([1; 16]),
            endpoint: left_address,
            certificate_sha256: left_fingerprint,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: Incarnation([2; 16]),
            endpoint: right_address.clone(),
            certificate_sha256: right_fingerprint,
            server_name: None,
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
                &left_config,
                build,
                &left,
                &Arc::new(AtomicBool::new(false)),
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
                &right_config,
                build,
                &right,
                &Arc::new(AtomicBool::new(false)),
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
        close_peer_channels(&left);
        close_peer_channels(&right);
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
        inline: None,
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
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: config.incarnation,
            endpoint: address.to_string(),
            certificate_sha256: worker_certificate,
            server_name: None,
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
            serve_channel(channel, &server_config, build, &state, &stop).unwrap();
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

const FAKE_PTX: &str = "\
.version 8.0
.target sm_80
.address_size 64
.visible .entry k_add(
    .param .u64 p_buf,
    .param .u64 p_range
) {
    ret;
}
";

fn fake_cuda_worker_config(
    worker_id: u64,
    incarnation: Incarnation,
    endpoint: String,
    partitions: Vec<PartitionConfig>,
    identity: IdentityFiles,
    members: Vec<MemberConfig>,
) -> ClusterWorkerConfig {
    ClusterWorkerConfig {
        job: JobId([9; 16]),
        session: SessionId([8; 16]),
        worker: WorkerId(worker_id),
        incarnation,
        endpoint,
        device: WorkerDeviceKind::FakeCuda,
        partitions,
        identity,
        members,
        allow_non_loopback: false,
        timeout_ms: 5_000,
    }
}

#[test]
fn worker_fake_cuda_pipelines_gpu_launches_and_executes_local_peer_copy_over_fabric() {
    let incarnation = Incarnation([4; 16]);
    let config = fake_cuda_worker_config(
        1,
        incarnation,
        "127.0.0.1:19101".to_owned(),
        vec![
            PartitionConfig {
                id: 0,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation,
                endpoint: "127.0.0.1:19101".to_owned(),
                certificate_sha256: Digest([4; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(config).expect("fake cuda worker state");
    // Real discovered PartitionDescriptors are populated for all local partitions.
    let admission = state
        .admission_for(state.config.identity(), Digest::of(b"fake-cuda-build"))
        .expect("admission");
    assert_eq!(admission.device, wire::DeviceClass::Cuda);
    assert_eq!(admission.partition_descriptors.len(), 2);
    assert_eq!(admission.partition_descriptors[0].compute_major, 9);
    // Intra-worker link between ordinals 0 and 1 uses Peer over FakeCudaDriver FABRIC.
    assert_eq!(state.local_links.get(&(0, 1)), Some(&PeerLinkClass::Peer));
    assert_eq!(state.local_links.get(&(1, 0)), Some(&PeerLinkClass::Peer));

    // Prepare PTX ModuleSource once for all local partitions.
    let ptx_bytes = FAKE_PTX.as_bytes().to_vec();
    dispatch(
        &mut state,
        RequestId(1),
        Message::Prepare(wire::ArtifactSpec {
            id: ArtifactId(1),
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::ModuleSource,
            bytes: ptx_bytes.len() as u64,
            digest: Digest::of(&ptx_bytes),
            entries: vec!["k_add".to_owned()],
        }),
    )
    .expect("prepare");
    let prepared = dispatch(
        &mut state,
        RequestId(1),
        Message::ArtifactChunk {
            artifact: ArtifactId(1),
            offset: 0,
            data: ptx_bytes,
        },
    )
    .expect("artifact chunk");
    assert_eq!(
        prepared,
        vec![Message::Prepared {
            artifact: ArtifactId(1)
        }]
    );

    let h0 = RemoteHandle {
        worker: WorkerId(1),
        incarnation,
        id: 1,
        generation: 1,
    };
    let h1 = RemoteHandle {
        worker: WorkerId(1),
        incarnation,
        id: 2,
        generation: 1,
    };
    dispatch(
        &mut state,
        RequestId(2),
        Message::AllocZeroed {
            partition: 0,
            handle: h0,
            bytes: 64,
            alignment: 256,
        },
    )
    .expect("alloc zeroed p0");
    dispatch(
        &mut state,
        RequestId(3),
        Message::AllocZeroed {
            partition: 1,
            handle: h1,
            bytes: 64,
            alignment: 256,
        },
    )
    .expect("alloc zeroed p1");

    // Streaming write (last: true, ack: false) + clear_range + multi-launch SubmitGpuBatch without per-launch sync.
    let write_reply = dispatch(
        &mut state,
        RequestId(4),
        Message::Write {
            handle: h0,
            offset: 0,
            version: Version(1),
            data: vec![0xAB; 64],
            last: true,
            ack: false,
        },
    )
    .expect("streamed write");
    assert!(write_reply.is_empty());
    let clear_reply = dispatch(
        &mut state,
        RequestId(5),
        Message::ClearRange {
            handle: h0,
            offset: 16,
            bytes: 16,
            version: Version(2),
        },
    )
    .expect("clear range");
    assert!(clear_reply.is_empty());

    let launches: Vec<wire::GpuLaunch> = (1..=5u64)
        .map(|seq| wire::GpuLaunch {
            artifact: ArtifactId(1),
            entry: "k_add".to_owned(),
            logical_call: seq,
            partition: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            args: vec![
                wire::GpuArg::Buffer {
                    handle: h0,
                    offset_bytes: 0,
                    span_bytes: 64,
                    write_version: if seq == 5 { Some(Version(3)) } else { None },
                },
                wire::GpuArg::Bytes(vec![0; 8]),
            ],
            waits: Vec::new(),
            completion: CompletionId(seq),
        })
        .collect();
    let batch_reply = dispatch(
        &mut state,
        RequestId(6),
        Message::SubmitGpuBatch { launches },
    )
    .expect("gpu batch");
    assert!(batch_reply.is_empty());

    // GPU launch write_version=3 published on h0: stale Version(2) read and rollback fail.
    assert!(state.read(h0, 0, 64, Version(2)).is_err());
    let rollback_launch = dispatch(
        &mut state,
        RequestId(7),
        Message::SubmitGpuBatch {
            launches: vec![wire::GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k_add".to_owned(),
                logical_call: 6,
                partition: 0,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: vec![wire::GpuArg::Buffer {
                    handle: h0,
                    offset_bytes: 0,
                    span_bytes: 64,
                    write_version: Some(Version(2)),
                }],
                waits: Vec::new(),
                completion: CompletionId(6),
            }],
        },
    );
    assert!(rollback_launch.is_err());

    // Conflicting overlapping write versions within one launch (version 4 then 3) must fail
    // before enqueueing anything.
    let conflicting_overlap = dispatch(
        &mut state,
        RequestId(8),
        Message::SubmitGpuBatch {
            launches: vec![wire::GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k_add".to_owned(),
                logical_call: 60,
                partition: 0,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: vec![
                    wire::GpuArg::Buffer {
                        handle: h0,
                        offset_bytes: 0,
                        span_bytes: 64,
                        write_version: Some(Version(4)),
                    },
                    wire::GpuArg::Buffer {
                        handle: h0,
                        offset_bytes: 0,
                        span_bytes: 32,
                        write_version: Some(Version(3)),
                    },
                ],
                waits: Vec::new(),
                completion: CompletionId(60),
            }],
        },
    );
    assert!(conflicting_overlap.is_err());
    assert!(state.read(h0, 0, 64, Version(4)).is_err());

    // Cross-partition GPU dependency: partition 1 waits on partition 0's CompletionId(5)
    // via stream event without forcing a host sync on partition 0.
    let cross_stream_reply = dispatch(
        &mut state,
        RequestId(8),
        Message::SubmitGpuBatch {
            launches: vec![wire::GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k_add".to_owned(),
                logical_call: 7,
                partition: 1,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: vec![
                    wire::GpuArg::Buffer {
                        handle: h1,
                        offset_bytes: 0,
                        span_bytes: 64,
                        write_version: Some(Version(1)),
                    },
                    wire::GpuArg::Bytes(vec![0; 8]),
                ],
                waits: vec![CompletionId(5)],
                completion: CompletionId(7),
            }],
        },
    )
    .expect("cross-partition stream wait");
    assert!(cross_stream_reply.is_empty());

    // Explicit Sync commits the 5 queued launches in 1 command_submit_count on partition 0.
    let sync_reply = dispatch(
        &mut state,
        RequestId(9),
        Message::Sync {
            partition: 0,
            completion: CompletionId(10),
        },
    )
    .expect("sync");
    assert_eq!(
        sync_reply,
        vec![Message::Completed {
            completion: CompletionId(10)
        }]
    );
    let stats = state.snapshot();
    assert_eq!(stats.command_submit_count, 1);
    assert_eq!(stats.completed_launches, 6);

    // Intra-worker LocalPeerCopy copies [0..32) from partition 0 to partition 1 over FABRIC.
    let copy_reply = dispatch(
        &mut state,
        RequestId(10),
        Message::LocalPeerCopy {
            source: h0,
            destination: h1,
            source_byte_offset: 0,
            destination_byte_offset: 8,
            bytes: 32,
            version: Version(3),
            completion: CompletionId(11),
        },
    )
    .expect("local peer copy");
    assert!(copy_reply.is_empty());

    let dst_bytes = state.read(h1, 8, 32, Version(3)).expect("read p1");
    assert_eq!(&dst_bytes[0..16], &[0xAB; 16]);
    assert_eq!(&dst_bytes[16..32], &[0u8; 16]);
}

#[test]
fn worker_persistent_peer_pool_reuses_channel_across_steps_and_fans_out_broadcasts() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let dst_listener = wire::Listener::loopback(0).unwrap();
    let dst_addr = dst_listener.local_addr().unwrap().to_string();
    let src_id = identity_files("worker");
    let dst_id = identity_files("worker2");
    let src_fp = Digest::of(&std::fs::read(&src_id.certificate).unwrap());
    let dst_fp = Digest::of(&std::fs::read(&dst_id.certificate).unwrap());
    let src_inc = Incarnation([1; 16]);
    let dst_inc = Incarnation([2; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: Digest([0; 32]),
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: src_inc,
            endpoint: "127.0.0.1:19201".to_owned(),
            certificate_sha256: src_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: dst_inc,
            endpoint: dst_addr.clone(),
            certificate_sha256: dst_fp,
            server_name: None,
        },
    ];
    let src_cfg = fake_cuda_worker_config(
        1,
        src_inc,
        "127.0.0.1:19201".to_owned(),
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        src_id,
        members.clone(),
    );
    let dst_cfg = fake_cuda_worker_config(
        2,
        dst_inc,
        dst_addr,
        vec![
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 2,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
        dst_id,
        members,
    );
    let mut src_state = WorkerState::new(src_cfg.clone()).unwrap();
    let mut dst_state = WorkerState::new(dst_cfg.clone()).unwrap();
    let src_h = RemoteHandle {
        worker: WorkerId(1),
        incarnation: src_inc,
        id: 1,
        generation: 1,
    };
    let dst_h0 = RemoteHandle {
        worker: WorkerId(2),
        incarnation: dst_inc,
        id: 1,
        generation: 1,
    };
    let dst_h1 = RemoteHandle {
        worker: WorkerId(2),
        incarnation: dst_inc,
        id: 2,
        generation: 1,
    };
    dispatch(
        &mut src_state,
        RequestId(1),
        Message::AllocZeroed {
            partition: 0,
            handle: src_h,
            bytes: 32,
            alignment: 256,
        },
    )
    .unwrap();
    for (part, h) in [(1, dst_h0), (2, dst_h1)] {
        dispatch(
            &mut dst_state,
            RequestId(1),
            Message::AllocZeroed {
                partition: part,
                handle: h,
                bytes: 32,
                alignment: 256,
            },
        )
        .unwrap();
    }
    let src = Arc::new(Mutex::new(src_state));
    let dst = Arc::new(Mutex::new(dst_state));
    let build = Digest::of(b"pooled-peer-broadcast-test");

    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let channel = dst_listener
                .accept(
                    &dst_cfg.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(3),
                )
                .unwrap();
            serve_channel(
                channel,
                &dst_cfg,
                build,
                &dst,
                &Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
        });

        // Perform 3 consecutive cross-node broadcasts (each fanning out to BOTH dst GPUs)
        // and verify only ONE mTLS handshake occurs across all 3 steps.
        for step in 1u64..=3 {
            let payload = vec![u8::try_from(step * 17).unwrap(); 32];
            src.lock()
                .unwrap()
                .write(src_h, 0, Version(step), &payload)
                .unwrap();
            let broadcast = wire::BroadcastPeerRange {
                source: src_h,
                source_byte_offset: 0,
                destinations: vec![
                    PeerTarget {
                        handle: dst_h0,
                        byte_offset: 0,
                    },
                    PeerTarget {
                        handle: dst_h1,
                        byte_offset: 0,
                    },
                ],
                bytes: 32,
                version: Version(step),
                produced: CompletionId(0),
                completion: CompletionId(100 + step),
            };
            let (snap, lease) = snapshot_broadcast_transfer(&src, &src_cfg, &broadcast).unwrap();
            send_broadcast_to_peer(&src, &src_cfg, build, &broadcast, &snap).unwrap();
            drop(lease);
        }
        assert_eq!(
            src.lock().unwrap().peer_pool.connect_count(),
            1,
            "persistent peer pool must reuse one mTLS channel across all steps"
        );
        close_peer_channels(&src);
        server.join().unwrap();
    });

    // Both destination GPUs received step 3's bytes; network bytes counted once per step (96 B).
    let expected = vec![51u8; 32];
    assert_eq!(
        dst.lock().unwrap().read(dst_h0, 0, 32, Version(3)).unwrap(),
        expected
    );
    assert_eq!(
        dst.lock().unwrap().read(dst_h1, 0, 32, Version(3)).unwrap(),
        expected
    );
    let dst_stats = dst.lock().unwrap().snapshot();
    assert_eq!(dst_stats.peer_received_bytes, 3 * 32);
    assert_eq!(dst_stats.local_transfer_bytes, 3 * 32);
}

#[test]
fn worker_subprocess_helper() {
    let Ok(config_path) = std::env::var("FABER_TEST_WORKER_CONFIG") else {
        return;
    };
    let cfg = ClusterWorkerConfig::read(std::path::Path::new(&config_path))
        .expect("read test worker config");
    run_worker(&cfg).expect("run test worker service");
}

fn connect_test_coordinator(
    cfg: &ClusterWorkerConfig,
    coord_id: &IdentityFiles,
    build: Digest,
) -> (Channel, wire::Admission) {
    let endpoint = cfg.endpoint.parse().expect("valid test endpoint");
    let peer = cfg
        .members
        .iter()
        .find(|m| m.worker == cfg.worker)
        .expect("worker member");
    let own = cfg
        .members
        .iter()
        .find(|m| m.worker.0 == 0)
        .expect("coordinator member");
    let tls = wire::TlsClientConfig::new(
        coord_id.credentials().expect("coordinator creds"),
        [peer.certificate_sha256],
    )
    .expect("coordinator tls");
    let server_name = peer.tls_server_name();
    let started = std::time::Instant::now();
    let budget = Duration::from_secs(10);
    let mut channel = loop {
        match Channel::connect(
            endpoint,
            &server_name,
            &tls,
            wire::Limits::default(),
            Duration::from_secs(2),
        ) {
            Ok(ch) => break ch,
            Err(wire::transport::TransportError::Io(err))
                if err.kind() == std::io::ErrorKind::ConnectionRefused
                    && started.elapsed() < budget =>
            {
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(err) => panic!("connect to worker {} failed: {err:?}", cfg.worker.0),
        }
    };
    channel
        .authorize(PeerAuthorization {
            job: cfg.job,
            session: cfg.session,
            identity: cfg.identity(),
            certificate: peer.certificate_sha256,
            capabilities: cfg.admission(cfg.identity(), build).expect("worker caps"),
        })
        .expect("authorize coordinator channel");
    let admit_id = cfg.member_identity(own.worker, own.incarnation);
    channel
        .send(&Envelope {
            job: cfg.job,
            session: cfg.session,
            request: RequestId(1),
            message: Message::Admit(cfg.admission(admit_id, build).expect("coord admit")),
        })
        .expect("send admit");
    let Envelope { message: reply, .. } = channel.receive().expect("receive admitted");
    let Message::Admitted(admitted) = reply else {
        panic!("expected Admitted, got {reply:?}");
    };
    (channel, admitted)
}

#[test]
fn worker_multiprocess_fake_cuda_reuses_pooled_peer_channel_and_fans_out_broadcasts() {
    if std::env::var_os("FABER_TEST_WORKER_CONFIG").is_some() {
        return;
    }
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let coord_id = identity_files("coordinator");
    let w1_id = identity_files("worker");
    let w2_id = identity_files("worker2");
    let coord_fp = Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let w1_fp = Digest::of(&std::fs::read(&w1_id.certificate).unwrap());
    let w2_fp = Digest::of(&std::fs::read(&w2_id.certificate).unwrap());

    let l1 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let w1_addr = l1.local_addr().unwrap().to_string();
    let w2_addr = l2.local_addr().unwrap().to_string();
    drop(l1);
    drop(l2);

    let w1_inc = Incarnation([11; 16]);
    let w2_inc = Incarnation([22; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coord_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: w1_inc,
            endpoint: w1_addr.clone(),
            certificate_sha256: w1_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: w2_inc,
            endpoint: w2_addr.clone(),
            certificate_sha256: w2_fp,
            server_name: None,
        },
    ];
    let w1_cfg = fake_cuda_worker_config(
        1,
        w1_inc,
        w1_addr,
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        w1_id,
        members.clone(),
    );
    let w2_cfg = fake_cuda_worker_config(
        2,
        w2_inc,
        w2_addr,
        vec![
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 2,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
        w2_id,
        members,
    );

    let dir = tempfile::tempdir().unwrap();
    let w1_path = dir.path().join("w1.json");
    let w2_path = dir.path().join("w2.json");
    std::fs::write(&w1_path, serde_json::to_vec(&w1_cfg).unwrap()).unwrap();
    std::fs::write(&w2_path, serde_json::to_vec(&w2_cfg).unwrap()).unwrap();

    let exe = std::env::current_exe().unwrap();
    let spawn_worker = |path: &std::path::Path| {
        std::process::Command::new(&exe)
            .args([
                "--exact",
                "cluster::worker::tests::worker_subprocess_helper",
                "--nocapture",
            ])
            .env("FABER_TEST_WORKER_CONFIG", path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn worker subprocess")
    };
    struct ChildGuard(Option<std::process::Child>);
    impl ChildGuard {
        fn wait_success(&mut self) {
            if let Some(mut child) = self.0.take() {
                assert!(child.wait().unwrap().success());
            }
        }
    }
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    let mut child1 = ChildGuard(Some(spawn_worker(&w1_path)));
    let mut child2 = ChildGuard(Some(spawn_worker(&w2_path)));

    let build = executable_digest().unwrap();
    let (mut ch1, adm1) = connect_test_coordinator(&w1_cfg, &coord_id, build);
    let (mut ch2, adm2) = connect_test_coordinator(&w2_cfg, &coord_id, build);
    assert_eq!(adm1.partition_descriptors.len(), 1);
    assert_eq!(adm2.partition_descriptors.len(), 2);

    let mut req1 = 1u64;
    let mut req2 = 1u64;
    let send_w1 = |ch: &mut Channel, seq: &mut u64, message: Message| {
        *seq += 1;
        ch.send(&Envelope {
            job: w1_cfg.job,
            session: w1_cfg.session,
            request: RequestId(*seq),
            message,
        })
        .unwrap();
    };
    let send_w2 = |ch: &mut Channel, seq: &mut u64, message: Message| {
        *seq += 1;
        ch.send(&Envelope {
            job: w2_cfg.job,
            session: w2_cfg.session,
            request: RequestId(*seq),
            message,
        })
        .unwrap();
    };

    let src_h = RemoteHandle {
        worker: WorkerId(1),
        incarnation: w1_inc,
        id: 1,
        generation: 1,
    };
    let dst_h0 = RemoteHandle {
        worker: WorkerId(2),
        incarnation: w2_inc,
        id: 1,
        generation: 1,
    };
    let dst_h1 = RemoteHandle {
        worker: WorkerId(2),
        incarnation: w2_inc,
        id: 2,
        generation: 1,
    };

    send_w1(
        &mut ch1,
        &mut req1,
        Message::AllocZeroed {
            partition: 0,
            handle: src_h,
            bytes: 32,
            alignment: 256,
        },
    );
    let Envelope { message: m, .. } = ch1.receive().unwrap();
    assert!(matches!(m, Message::Allocated { handle } if handle == src_h));

    for (part, h) in [(1, dst_h0), (2, dst_h1)] {
        send_w2(
            &mut ch2,
            &mut req2,
            Message::AllocZeroed {
                partition: part,
                handle: h,
                bytes: 32,
                alignment: 256,
            },
        );
        let Envelope { message: m, .. } = ch2.receive().unwrap();
        assert!(matches!(m, Message::Allocated { handle } if handle == h));
    }

    // Prepare a ModuleSource artifact on worker 1 so GPU launch write_version is also exercised
    // over the wire before cross-process broadcast transfers.
    let ptx = b".version 8.0\n.target sm_80\n.visible .entry k_noop(.param .u64 p0) { ret; }\n";
    send_w1(
        &mut ch1,
        &mut req1,
        Message::Prepare(wire::ArtifactSpec {
            id: ArtifactId(1),
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::ModuleSource,
            bytes: ptx.len() as u64,
            digest: Digest::of(ptx),
            entries: vec!["k_noop".to_owned()],
        }),
    );
    let Envelope { message: m, .. } = ch1.receive().unwrap();
    assert!(matches!(m, Message::Accepted { .. }));
    send_w1(
        &mut ch1,
        &mut req1,
        Message::ArtifactChunk {
            artifact: ArtifactId(1),
            offset: 0,
            data: ptx.to_vec(),
        },
    );
    let Envelope { message: m, .. } = ch1.receive().unwrap();
    assert!(matches!(m, Message::Prepared { artifact } if artifact == ArtifactId(1)));

    // Run 3 cross-process BeginBroadcastPeer transfers from worker 1 -> worker 2 (2 GPUs).
    for step in 1u64..=3 {
        let payload = vec![u8::try_from(step * 19).unwrap(); 32];
        send_w1(
            &mut ch1,
            &mut req1,
            Message::Write {
                handle: src_h,
                offset: 0,
                version: Version(step * 2 - 1),
                data: payload,
                last: true,
                ack: false,
            },
        );
        let launch_completion = CompletionId(step * 10);
        let produced_version = Version(step * 2);
        send_w1(
            &mut ch1,
            &mut req1,
            Message::SubmitGpuBatch {
                launches: vec![wire::GpuLaunch {
                    artifact: ArtifactId(1),
                    entry: "k_noop".to_owned(),
                    logical_call: step,
                    partition: 0,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    args: vec![wire::GpuArg::Buffer {
                        handle: src_h,
                        offset_bytes: 0,
                        span_bytes: 32,
                        write_version: Some(produced_version),
                    }],
                    waits: Vec::new(),
                    completion: launch_completion,
                }],
            },
        );
        let xfer_completion = CompletionId(100 + step);
        send_w1(
            &mut ch1,
            &mut req1,
            Message::BeginBroadcastPeer(wire::BroadcastPeerRange {
                source: src_h,
                source_byte_offset: 0,
                destinations: vec![
                    PeerTarget {
                        handle: dst_h0,
                        byte_offset: 0,
                    },
                    PeerTarget {
                        handle: dst_h1,
                        byte_offset: 0,
                    },
                ],
                bytes: 32,
                version: produced_version,
                produced: launch_completion,
                completion: xfer_completion,
            }),
        );
        let Envelope { message: acc, .. } = ch1.receive().unwrap();
        assert!(matches!(acc, Message::Accepted { .. }));
        let Envelope { message: done, .. } = ch1.receive().unwrap();
        assert!(matches!(done, Message::Completed { completion } if completion == xfer_completion));
    }

    // Inspect both worker processes: distinct OS PIDs, exactly 1 outbound mTLS peer handshake!
    send_w1(&mut ch1, &mut req1, Message::Inspect);
    let Envelope { message: s1, .. } = ch1.receive().unwrap();
    let Message::Stats(stats1) = s1 else {
        panic!("expected worker 1 stats, got {s1:?}");
    };
    send_w2(&mut ch2, &mut req2, Message::Inspect);
    let Envelope { message: s2, .. } = ch2.receive().unwrap();
    let Message::Stats(stats2) = s2 else {
        panic!("expected worker 2 stats, got {s2:?}");
    };
    assert_ne!(stats1.process_id, stats2.process_id);
    assert_ne!(stats1.process_id, std::process::id());
    assert_ne!(stats2.process_id, std::process::id());
    assert_eq!(
        stats1.peer_connections, 1,
        "worker 1 must reuse one mTLS peer connection across all 3 cross-process broadcasts"
    );
    assert_eq!(stats1.peer_sent_bytes, 3 * 32);
    assert_eq!(stats2.peer_received_bytes, 3 * 32);
    assert_eq!(stats2.local_transfer_bytes, 3 * 32);

    // Read both destination GPUs on worker 2 at step 3's published GPU version (Version(6)).
    let expected = vec![57u8; 32];
    for h in [dst_h0, dst_h1] {
        send_w2(
            &mut ch2,
            &mut req2,
            Message::Read {
                handle: h,
                offset: 0,
                bytes: 32,
                version: Version(6),
                after: CompletionId(0),
            },
        );
        let Envelope { message: r, .. } = ch2.receive().unwrap();
        let Message::ReadChunk { data, last, .. } = r else {
            panic!("expected ReadChunk, got {r:?}");
        };
        assert!(last);
        assert_eq!(data, expected);
    }

    // Cleanly close both worker processes.
    send_w1(&mut ch1, &mut req1, Message::Close);
    let Envelope { message: c1, .. } = ch1.receive().unwrap();
    assert!(matches!(c1, Message::Closed));
    send_w2(&mut ch2, &mut req2, Message::Close);
    let Envelope { message: c2, .. } = ch2.receive().unwrap();
    assert!(matches!(c2, Message::Closed));

    child1.wait_success();
    child2.wait_success();
}

#[test]
fn worker_close_is_deadlock_free_under_simultaneous_bidirectional_peer_shutdown() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let left_listener = wire::Listener::loopback(0).unwrap();
    let right_listener = wire::Listener::loopback(0).unwrap();
    let left_addr = left_listener.local_addr().unwrap().to_string();
    let right_addr = right_listener.local_addr().unwrap().to_string();
    let left_id = identity_files("worker");
    let right_id = identity_files("worker2");
    let left_fp = Digest::of(&std::fs::read(&left_id.certificate).unwrap());
    let right_fp = Digest::of(&std::fs::read(&right_id.certificate).unwrap());
    let left_inc = Incarnation([1; 16]);
    let right_inc = Incarnation([2; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: Digest([0; 32]),
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: left_inc,
            endpoint: left_addr.clone(),
            certificate_sha256: left_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: right_inc,
            endpoint: right_addr.clone(),
            certificate_sha256: right_fp,
            server_name: None,
        },
    ];
    let left_cfg = fake_cuda_worker_config(
        1,
        left_inc,
        left_addr,
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        left_id,
        members.clone(),
    );
    let right_cfg = fake_cuda_worker_config(
        2,
        right_inc,
        right_addr,
        vec![PartitionConfig {
            id: 1,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        right_id,
        members,
    );
    let mut left_state = WorkerState::new(left_cfg.clone()).unwrap();
    let mut right_state = WorkerState::new(right_cfg.clone()).unwrap();
    let left_h = RemoteHandle {
        worker: WorkerId(1),
        incarnation: left_inc,
        id: 1,
        generation: 1,
    };
    let right_h = RemoteHandle {
        worker: WorkerId(2),
        incarnation: right_inc,
        id: 1,
        generation: 1,
    };
    dispatch(
        &mut left_state,
        RequestId(1),
        Message::AllocZeroed {
            partition: 0,
            handle: left_h,
            bytes: 16,
            alignment: 256,
        },
    )
    .unwrap();
    dispatch(
        &mut right_state,
        RequestId(1),
        Message::AllocZeroed {
            partition: 1,
            handle: right_h,
            bytes: 16,
            alignment: 256,
        },
    )
    .unwrap();
    left_state.write(left_h, 0, Version(1), &[1; 16]).unwrap();
    right_state.write(right_h, 0, Version(1), &[2; 16]).unwrap();
    let left = Arc::new(Mutex::new(left_state));
    let right = Arc::new(Mutex::new(right_state));
    let build = Digest::of(b"simultaneous-close-deadlock-test");
    let stop_left = Arc::new(AtomicBool::new(false));
    let stop_right = Arc::new(AtomicBool::new(false));
    // Establish bidirectional pooled peer channels.
    let fwd = wire::PeerRange {
        source: left_h,
        destination: right_h,
        source_byte_offset: 0,
        destination_byte_offset: 8,
        bytes: 8,
        version: Version(1),
        produced: CompletionId(0),
        consumers: vec![],
        completion: CompletionId(10),
    };
    let rev = wire::PeerRange {
        source: right_h,
        destination: left_h,
        source_byte_offset: 0,
        destination_byte_offset: 8,
        bytes: 8,
        version: Version(1),
        produced: CompletionId(0),
        consumers: vec![],
        completion: CompletionId(11),
    };
    let (s1, l1) = snapshot_transfer(&left, &left_cfg, &fwd).unwrap();
    let (s2, l2) = snapshot_transfer(&right, &right_cfg, &rev).unwrap();
    let started = std::time::Instant::now();

    std::thread::scope(|scope| {
        let left_srv = scope.spawn(|| {
            let ch = left_listener
                .accept(
                    &left_cfg.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(2),
                )
                .unwrap();
            serve_channel(ch, &left_cfg, build, &left, &stop_left).unwrap();
        });
        let right_srv = scope.spawn(|| {
            let ch = right_listener
                .accept(
                    &right_cfg.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(2),
                )
                .unwrap();
            serve_channel(ch, &right_cfg, build, &right, &stop_right).unwrap();
        });
        let t1 = scope.spawn(|| send_snapshot_to_peer(&left, &left_cfg, build, &fwd, &s1));
        let t2 = scope.spawn(|| send_snapshot_to_peer(&right, &right_cfg, build, &rev, &s2));
        t1.join().unwrap().unwrap();
        t2.join().unwrap().unwrap();

        // Simultaneously close BOTH workers; must not AB-BA deadlock across peer_pool.close_all().
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b1 = barrier.clone();
        let b2 = barrier;
        let left_close = left.clone();
        let right_close = right.clone();
        let stop_left_close = stop_left.clone();
        let stop_right_close = stop_right.clone();
        let c1 = scope.spawn(move || {
            b1.wait();
            close_worker_state(&left_close);
            stop_left_close.store(true, Ordering::Release);
        });
        let c2 = scope.spawn(move || {
            b2.wait();
            close_worker_state(&right_close);
            stop_right_close.store(true, Ordering::Release);
        });
        c1.join().unwrap();
        c2.join().unwrap();
        left_srv.join().unwrap();
        right_srv.join().unwrap();
    });
    drop(l1);
    drop(l2);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "simultaneous bidirectional worker close must complete without deadlock"
    );
}

#[test]
fn worker_write_async_final_chunk_clears_continuing_write_and_survives_idle_pause() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let listener = wire::Listener::loopback(0).unwrap();
    let addr = listener.local_addr().unwrap();
    let coord_id = identity_files("coordinator");
    let worker_id = identity_files("worker");
    let coord_fp = Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let worker_fp = Digest::of(&std::fs::read(&worker_id.certificate).unwrap());
    let inc = Incarnation([5; 16]);
    let mut cfg = fake_cuda_worker_config(
        1,
        inc,
        addr.to_string(),
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        worker_id,
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: coord_fp,
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: addr.to_string(),
                certificate_sha256: worker_fp,
                server_name: None,
            },
        ],
    );
    // Short timeout so a stuck `continuing_write = true` would fail in 400ms.
    cfg.timeout_ms = 400;
    let build = Digest::of(b"write-async-idle-pause-test");
    let state = Arc::new(Mutex::new(WorkerState::new(cfg.clone()).unwrap()));
    let stop = Arc::new(AtomicBool::new(false));
    let server_tls = cfg.server_tls().unwrap();

    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut ch = listener
                .accept(&server_tls, wire::Limits::default(), Duration::from_secs(2))
                .unwrap();
            ch.set_timeout(Duration::from_millis(cfg.timeout_ms))
                .unwrap();
            serve_channel(ch, &cfg, build, &state, &stop).unwrap();
        });
        let (mut ch, _) = connect_test_coordinator(&cfg, &coord_id, build);
        let h = RemoteHandle {
            worker: WorkerId(1),
            incarnation: inc,
            id: 1,
            generation: 1,
        };
        let send = |ch: &mut Channel, req: u64, message: Message| {
            ch.send(&response(&cfg, RequestId(req), message)).unwrap();
        };
        let recv = |ch: &mut Channel| -> Message {
            let Envelope { message: reply, .. } = ch.receive().unwrap();
            reply
        };
        send(
            &mut ch,
            2,
            Message::AllocZeroed {
                partition: 0,
                handle: h,
                bytes: 64,
                alignment: 256,
            },
        );
        assert!(matches!(
            recv(&mut ch),
            Message::Allocated { handle } if handle == h
        ));
        // Multi-chunk write_async: first chunk sets continuing_write=true, final chunk has
        // last: true, ack: false — clearing continuing_write without emitting an ACK.
        send(
            &mut ch,
            3,
            Message::Write {
                handle: h,
                offset: 0,
                version: Version(1),
                data: vec![0xAA; 32],
                last: false,
                ack: false,
            },
        );
        send(
            &mut ch,
            3,
            Message::Write {
                handle: h,
                offset: 32,
                version: Version(1),
                data: vec![0xBB; 32],
                last: true,
                ack: false,
            },
        );
        // Pause longer than cfg.timeout_ms (400ms); worker must stay in receive_idle!
        std::thread::sleep(Duration::from_millis(650));

        send(
            &mut ch,
            4,
            Message::Read {
                handle: h,
                offset: 0,
                bytes: 64,
                version: Version(1),
                after: CompletionId(0),
            },
        );
        let Message::ReadChunk { data, last, .. } = recv(&mut ch) else {
            panic!("expected ReadChunk after idle pause");
        };
        assert!(last);
        assert_eq!(&data[0..32], &[0xAA; 32]);
        assert_eq!(&data[32..64], &[0xBB; 32]);

        send(&mut ch, 5, Message::Close);
        assert!(matches!(recv(&mut ch), Message::Closed));
        server.join().unwrap();
    });
}

#[test]
fn worker_pre_execution_oom_and_stale_handle_faults_do_not_poison_retire_completed() {
    let inc = Incarnation([6; 16]);
    let cfg = fake_cuda_worker_config(
        1,
        inc,
        "127.0.0.1:19301".to_owned(),
        vec![
            PartitionConfig {
                id: 0,
                threads: 0,
                budget_bytes: 32,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 32,
                device_ordinal: Some(1),
            },
        ],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: "127.0.0.1:19301".to_owned(),
                certificate_sha256: Digest([6; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(2),
                incarnation: Incarnation([7; 16]),
                endpoint: "127.0.0.1:19302".to_owned(),
                certificate_sha256: Digest([7; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(cfg.clone()).unwrap();
    let ptx = FAKE_PTX.as_bytes().to_vec();
    dispatch(
        &mut state,
        RequestId(1),
        Message::Prepare(wire::ArtifactSpec {
            id: ArtifactId(1),
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::ModuleSource,
            bytes: ptx.len() as u64,
            digest: Digest::of(&ptx),
            entries: vec!["k_add".to_owned()],
        }),
    )
    .unwrap();
    dispatch(
        &mut state,
        RequestId(1),
        Message::ArtifactChunk {
            artifact: ArtifactId(1),
            offset: 0,
            data: ptx,
        },
    )
    .unwrap();

    let h0 = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 1,
        generation: 1,
    };
    let h1 = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 2,
        generation: 1,
    };
    let h_oom = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 3,
        generation: 1,
    };
    dispatch(
        &mut state,
        RequestId(2),
        Message::AllocZeroed {
            partition: 0,
            handle: h0,
            bytes: 32,
            alignment: 256,
        },
    )
    .unwrap();
    dispatch(
        &mut state,
        RequestId(3),
        Message::AllocZeroed {
            partition: 1,
            handle: h1,
            bytes: 32,
            alignment: 256,
        },
    )
    .unwrap();
    // Recoverable OOM on h_oom (exceeds total 64 B budget).
    let oom_err = dispatch(
        &mut state,
        RequestId(4),
        Message::AllocZeroed {
            partition: 0,
            handle: h_oom,
            bytes: 32,
            alignment: 256,
        },
    )
    .expect_err("over-budget alloc must fail");
    assert_eq!(oom_err.fault_code(FaultCode::Execution), FaultCode::Budget);

    // Every pre-execution StaleHandle failure must leave used_completions clean.
    let launch_err = dispatch(
        &mut state,
        RequestId(5),
        Message::SubmitGpuBatch {
            launches: vec![wire::GpuLaunch {
                artifact: ArtifactId(1),
                entry: "k_add".to_owned(),
                logical_call: 42,
                partition: 0,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: vec![wire::GpuArg::Buffer {
                    handle: h_oom,
                    offset_bytes: 0,
                    span_bytes: 32,
                    write_version: None,
                }],
                waits: Vec::new(),
                completion: CompletionId(10),
            }],
        },
    )
    .expect_err("stale launch must fail");
    assert_eq!(
        launch_err.fault_code(FaultCode::Execution),
        FaultCode::StaleHandle
    );
    assert_eq!(launch_err.logical_call, Some(42));

    let copy_err = dispatch(
        &mut state,
        RequestId(6),
        Message::LocalPeerCopy {
            source: h0,
            destination: h_oom,
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 16,
            version: Version(1),
            completion: CompletionId(11),
        },
    )
    .expect_err("stale local peer copy must fail");
    assert_eq!(
        copy_err.fault_code(FaultCode::Execution),
        FaultCode::StaleHandle
    );

    let bcast_err = dispatch(
        &mut state,
        RequestId(7),
        Message::PeerBroadcastChunk {
            transfer: CompletionId(12),
            destinations: vec![
                PeerTarget {
                    handle: h0,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: h_oom,
                    byte_offset: 0,
                },
            ],
            chunk_offset: 0,
            version: Version(1),
            data: vec![0x11; 16],
            last: true,
        },
    )
    .expect_err("stale broadcast chunk must fail");
    assert_eq!(
        bcast_err.fault_code(FaultCode::Execution),
        FaultCode::StaleHandle
    );

    let shared = Arc::new(Mutex::new(state));
    let snap_err = snapshot_broadcast_transfer(
        &shared,
        &cfg,
        &wire::BroadcastPeerRange {
            source: h_oom,
            source_byte_offset: 0,
            destinations: vec![PeerTarget {
                handle: RemoteHandle {
                    worker: WorkerId(2),
                    incarnation: Incarnation([7; 16]),
                    id: 9,
                    generation: 1,
                },
                byte_offset: 0,
            }],
            bytes: 16,
            version: Version(0),
            produced: CompletionId(0),
            completion: CompletionId(13),
        },
    )
    .err()
    .expect("stale snapshot must fail");
    assert_eq!(
        snap_err.fault_code(FaultCode::Dependency),
        FaultCode::StaleHandle
    );

    // RetireCompleted must succeed cleanly without being poisoned by CompletionIds 10..=13.
    let retired = dispatch(
        &mut shared.lock().unwrap(),
        RequestId(8),
        Message::RetireCompleted {
            through: CompletionId(100),
        },
    )
    .expect("RetireCompleted must succeed after recoverable pre-execution faults");
    assert_eq!(
        retired,
        vec![Message::Retired {
            through: CompletionId(100)
        }]
    );
}

#[test]
fn worker_gpu_snapshot_forwards_exact_timed_launches_and_read_releases_events() {
    let inc = Incarnation([8; 16]);
    let cfg = fake_cuda_worker_config(
        1,
        inc,
        "127.0.0.1:19401".to_owned(),
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: "127.0.0.1:19401".to_owned(),
                certificate_sha256: Digest([8; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(cfg).unwrap();
    let ptx = FAKE_PTX.as_bytes().to_vec();
    dispatch(
        &mut state,
        RequestId(1),
        Message::Prepare(wire::ArtifactSpec {
            id: ArtifactId(1),
            abi: wire::ARTIFACT_ABI,
            kind: wire::ArtifactKind::ModuleSource,
            bytes: ptx.len() as u64,
            digest: Digest::of(&ptx),
            entries: vec!["k_add".to_owned()],
        }),
    )
    .unwrap();
    dispatch(
        &mut state,
        RequestId(1),
        Message::ArtifactChunk {
            artifact: ArtifactId(1),
            offset: 0,
            data: ptx,
        },
    )
    .unwrap();
    let h0 = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 1,
        generation: 1,
    };
    dispatch(
        &mut state,
        RequestId(2),
        Message::AllocZeroed {
            partition: 0,
            handle: h0,
            bytes: 64,
            alignment: 256,
        },
    )
    .unwrap();
    // Disable GPU timing: 2 launches must report timed_launches == 0, NOT launches (2)!
    dispatch(
        &mut state,
        RequestId(3),
        Message::SetGpuTiming { enabled: false },
    )
    .unwrap();
    let make_launch = |seq: u64| wire::GpuLaunch {
        artifact: ArtifactId(1),
        entry: "k_add".to_owned(),
        logical_call: seq,
        partition: 0,
        grid: [1, 1, 1],
        block: [32, 1, 1],
        args: vec![
            wire::GpuArg::Buffer {
                handle: h0,
                offset_bytes: 0,
                span_bytes: 64,
                write_version: None,
            },
            wire::GpuArg::Bytes(vec![0; 8]),
        ],
        waits: Vec::new(),
        completion: CompletionId(seq),
    };
    dispatch(
        &mut state,
        RequestId(4),
        Message::SubmitGpuBatch {
            launches: vec![make_launch(1), make_launch(2)],
        },
    )
    .unwrap();
    // Lazy event recording: zero CUevents allocated for unwaited pipelined launches.
    assert!(state.pending_gpu_events.is_empty());
    assert_eq!(state.gpu_completion_partitions.len(), 2);

    // Message::Read with after == CompletionId(0) syncs partition 0 and clears its tracked completions.
    let read_msgs = dispatch(
        &mut state,
        RequestId(5),
        Message::Read {
            handle: h0,
            offset: 0,
            bytes: 64,
            version: Version(0),
            after: CompletionId(0),
        },
    )
    .unwrap();
    assert_eq!(read_msgs.len(), 1);
    assert!(
        state.gpu_completion_partitions.is_empty(),
        "Message::Read with after=0 must clear partition completion tracking"
    );

    let snap_untimed = state.snapshot();
    assert_eq!(snap_untimed.partitions[0].gpu_launch_count, 2);
    assert_eq!(snap_untimed.partitions[0].timed_launch_count, 0);
    assert_eq!(snap_untimed.partitions[0].untimed_launch_count, 2);
    let eg_untimed = snap_untimed
        .entry_gpu
        .iter()
        .find(|e| e.entry == "k_add")
        .expect("entry_gpu record for k_add");
    assert_eq!(eg_untimed.launches, 2);
    assert_eq!(
        eg_untimed.timed_launches, 0,
        "untimed launches must not be fabricated as timed_launches"
    );
    assert_eq!(eg_untimed.gpu_busy_ns, 0);

    // Now enable GPU timing and run 1 more launch; timed_launches must be 1 (not 3).
    dispatch(
        &mut state,
        RequestId(6),
        Message::SetGpuTiming { enabled: true },
    )
    .unwrap();
    dispatch(
        &mut state,
        RequestId(7),
        Message::SubmitGpuBatch {
            launches: vec![make_launch(3)],
        },
    )
    .unwrap();
    dispatch(
        &mut state,
        RequestId(8),
        Message::Sync {
            partition: 0,
            completion: CompletionId(4),
        },
    )
    .unwrap();
    let snap_timed = state.snapshot();
    let eg_timed = snap_timed
        .entry_gpu
        .iter()
        .find(|e| e.entry == "k_add")
        .expect("entry_gpu record after timed launch");
    assert_eq!(eg_timed.launches, 3);
    assert_eq!(
        eg_timed.timed_launches,
        snap_timed.partitions[0].timed_launch_count
    );
}

#[test]
fn worker_broadcast_host_staged_bypasses_d2h_nvlink_coalesces_multichunk_and_same_device_d2d() {
    let inc = Incarnation([10; 16]);
    let cfg = fake_cuda_worker_config(
        1,
        inc,
        "127.0.0.1:19501".to_owned(),
        vec![
            PartitionConfig {
                id: 0,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: "127.0.0.1:19501".to_owned(),
                certificate_sha256: Digest([10; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(cfg).unwrap();
    // Full-mesh FakeCuda reports empty non_peer_pairs.
    let full_mesh_adm = state
        .admission_for(state.config.identity(), Digest::of(b"mesh"))
        .unwrap();
    assert!(full_mesh_adm.non_peer_pairs.is_empty());

    let p0_a = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 1,
        generation: 1,
    };
    let p0_b = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 2,
        generation: 1,
    };
    let p1_a = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 3,
        generation: 1,
    };
    for (part, h) in [(0, p0_a), (0, p0_b), (1, p1_a)] {
        dispatch(
            &mut state,
            RequestId(1),
            Message::AllocZeroed {
                partition: part,
                handle: h,
                bytes: 128,
                alignment: 256,
            },
        )
        .unwrap();
    }

    // 1. SameDevice copy (part 0 -> part 0) stays D2D with zero host read bounce.
    state.write(p0_a, 0, Version(1), &[0x42; 64]).unwrap();
    dispatch(
        &mut state,
        RequestId(2),
        Message::LocalPeerCopy {
            source: p0_a,
            destination: p0_b,
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 64,
            version: Version(1),
            completion: CompletionId(1),
        },
    )
    .unwrap();
    assert_eq!(
        state.stats.read_bytes, 0,
        "SameDevice LocalPeerCopy must not bounce through host read"
    );
    assert_eq!(
        state.snapshot().blocking_wait_count,
        0,
        "SameDevice LocalPeerCopy must not force a host sync"
    );
    assert_eq!(state.read(p0_b, 0, 64, Version(1)).unwrap(), vec![0x42; 64]);

    // 2. Multi-chunk Peer (NVLink) broadcast coalesces local_peer_copy_gpu onto last == true.
    let before_local_bytes = state.stats.local_transfer_bytes;
    let chunk0 = dispatch(
        &mut state,
        RequestId(3),
        Message::PeerBroadcastChunk {
            transfer: CompletionId(2),
            destinations: vec![
                PeerTarget {
                    handle: p0_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: p1_a,
                    byte_offset: 0,
                },
            ],
            chunk_offset: 0,
            version: Version(2),
            data: vec![0xAA; 64],
            last: false,
        },
    )
    .unwrap();
    assert!(chunk0.is_empty());
    assert_eq!(
        state.stats.local_transfer_bytes, before_local_bytes,
        "NVLink fan-out must defer until final chunk"
    );
    let chunk1 = dispatch(
        &mut state,
        RequestId(3),
        Message::PeerBroadcastChunk {
            transfer: CompletionId(2),
            destinations: vec![
                PeerTarget {
                    handle: p0_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: p1_a,
                    byte_offset: 0,
                },
            ],
            chunk_offset: 64,
            version: Version(2),
            data: vec![0xBB; 64],
            last: true,
        },
    )
    .unwrap();
    assert_eq!(
        chunk1,
        vec![Message::Completed {
            completion: CompletionId(2)
        }]
    );
    assert_eq!(state.stats.local_transfer_bytes, before_local_bytes + 128);
    let mut expected = vec![0xAA; 64];
    expected.extend_from_slice(&[0xBB; 64]);
    assert_eq!(state.read(p0_a, 0, 128, Version(2)).unwrap(), expected);
    assert_eq!(state.read(p1_a, 0, 128, Version(2)).unwrap(), expected);

    // 3. HostStaged link reports non_peer_pairs in Admission and writes &data directly (0 D2H reads).
    state.local_links.insert((0, 1), PeerLinkClass::HostStaged);
    state.local_links.insert((1, 0), PeerLinkClass::HostStaged);
    let host_staged_adm = state
        .admission_for(state.config.identity(), Digest::of(b"host-staged"))
        .unwrap();
    assert_eq!(host_staged_adm.non_peer_pairs, vec![(0, 1), (1, 0)]);

    let reads_before = state.stats.read_bytes;
    let hs_reply = dispatch(
        &mut state,
        RequestId(4),
        Message::PeerBroadcastChunk {
            transfer: CompletionId(3),
            destinations: vec![
                PeerTarget {
                    handle: p0_a,
                    byte_offset: 0,
                },
                PeerTarget {
                    handle: p1_a,
                    byte_offset: 0,
                },
            ],
            chunk_offset: 0,
            version: Version(3),
            data: vec![0x55; 64],
            last: true,
        },
    )
    .unwrap();
    assert_eq!(
        hs_reply,
        vec![Message::Completed {
            completion: CompletionId(3)
        }]
    );
    assert_eq!(
        state.stats.read_bytes, reads_before,
        "HostStaged broadcast must write host payload directly without D2H bounce"
    );
    assert_eq!(state.read(p0_a, 0, 64, Version(3)).unwrap(), vec![0x55; 64]);
    assert_eq!(state.read(p1_a, 0, 64, Version(3)).unwrap(), vec![0x55; 64]);
}

#[test]
fn worker_preserves_remote_peer_fault_code_and_survives_aux_channel_drop() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let src_listener = wire::Listener::loopback(0).unwrap();
    let dst_listener = wire::Listener::loopback(0).unwrap();
    let src_addr = src_listener.local_addr().unwrap().to_string();
    let dst_addr = dst_listener.local_addr().unwrap().to_string();
    let coord_id = identity_files("coordinator");
    let src_id = identity_files("worker");
    let dst_id = identity_files("worker2");
    let coord_fp = Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let src_fp = Digest::of(&std::fs::read(&src_id.certificate).unwrap());
    let dst_fp = Digest::of(&std::fs::read(&dst_id.certificate).unwrap());
    let src_inc = Incarnation([12; 16]);
    let dst_inc = Incarnation([13; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coord_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: src_inc,
            endpoint: src_addr.clone(),
            certificate_sha256: src_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: dst_inc,
            endpoint: dst_addr.clone(),
            certificate_sha256: dst_fp,
            server_name: None,
        },
    ];
    let src_cfg = fake_cuda_worker_config(
        1,
        src_inc,
        src_addr,
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        src_id,
        members.clone(),
    );
    let dst_cfg = fake_cuda_worker_config(
        2,
        dst_inc,
        dst_addr,
        vec![PartitionConfig {
            id: 1,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        dst_id,
        members,
    );
    let build = executable_digest().unwrap();
    let stop_src = Arc::new(AtomicBool::new(false));
    let stop_dst = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        let src_thread = scope.spawn(|| {
            run_worker_with_listener(&src_cfg, Some(src_listener), Some(stop_src.clone()), None)
                .unwrap();
        });
        let dst_thread = scope.spawn(|| {
            run_worker_with_listener(&dst_cfg, Some(dst_listener), Some(stop_dst.clone()), None)
                .unwrap();
        });
        let (mut ch_src, _) = connect_test_coordinator(&src_cfg, &coord_id, build);
        let (mut ch_dst, _) = connect_test_coordinator(&dst_cfg, &coord_id, build);
        // Open an auxiliary coordinator channel to src and drop it abruptly; src must stay alive!
        let (mut aux_src, _) = connect_test_coordinator(&src_cfg, &coord_id, build);
        aux_src.abort();
        drop(aux_src);

        let src_h = RemoteHandle {
            worker: WorkerId(1),
            incarnation: src_inc,
            id: 1,
            generation: 1,
        };
        let dst_missing = RemoteHandle {
            worker: WorkerId(2),
            incarnation: dst_inc,
            id: 99,
            generation: 1,
        };
        let send = |ch: &mut Channel, cfg: &ClusterWorkerConfig, req: u64, message: Message| {
            ch.send(&response(cfg, RequestId(req), message)).unwrap();
        };
        let recv = |ch: &mut Channel| -> Message {
            let Envelope { message: reply, .. } = ch.receive().unwrap();
            reply
        };
        send(
            &mut ch_src,
            &src_cfg,
            2,
            Message::AllocZeroed {
                partition: 0,
                handle: src_h,
                bytes: 32,
                alignment: 256,
            },
        );
        assert!(matches!(
            recv(&mut ch_src),
            Message::Allocated { handle } if handle == src_h
        ));

        // 1. SubmitGpuBatch fault preserves logical_call over the wire.
        send(
            &mut ch_src,
            &src_cfg,
            3,
            Message::SubmitGpuBatch {
                launches: vec![wire::GpuLaunch {
                    artifact: ArtifactId(999),
                    entry: "missing".to_owned(),
                    logical_call: 777,
                    partition: 0,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    args: Vec::new(),
                    waits: Vec::new(),
                    completion: CompletionId(50),
                }],
            },
        );
        assert!(matches!(
            recv(&mut ch_src),
            Message::Fault {
                logical_call: Some(777),
                ..
            }
        ));

        // 2. BeginBroadcastPeer targeting an unallocated handle on dst preserves dst's
        //    FaultCode::StaleHandle (not collapsed to FaultCode::Dependency) AND leaves src alive.
        send(
            &mut ch_src,
            &src_cfg,
            4,
            Message::BeginBroadcastPeer(wire::BroadcastPeerRange {
                source: src_h,
                source_byte_offset: 0,
                destinations: vec![PeerTarget {
                    handle: dst_missing,
                    byte_offset: 0,
                }],
                bytes: 32,
                version: Version(0),
                produced: CompletionId(0),
                completion: CompletionId(51),
            }),
        );
        assert!(matches!(recv(&mut ch_src), Message::Accepted { .. }));
        assert!(matches!(
            recv(&mut ch_src),
            Message::Fault {
                code: FaultCode::StaleHandle,
                ..
            }
        ));

        // Source worker is still healthy and RetireCompleted is not poisoned!
        send(
            &mut ch_src,
            &src_cfg,
            5,
            Message::RetireCompleted {
                through: CompletionId(60),
            },
        );
        assert!(matches!(
            recv(&mut ch_src),
            Message::Retired {
                through: CompletionId(60)
            }
        ));
        send(&mut ch_src, &src_cfg, 6, Message::Inspect);
        assert!(matches!(recv(&mut ch_src), Message::Stats(_)));

        // Clean shutdown of both workers; run_worker_with_listener joins all serving threads.
        send(&mut ch_src, &src_cfg, 7, Message::Close);
        assert!(matches!(recv(&mut ch_src), Message::Closed));
        send(&mut ch_dst, &dst_cfg, 2, Message::Close);
        assert!(matches!(recv(&mut ch_dst), Message::Closed));

        src_thread.join().unwrap();
        dst_thread.join().unwrap();
    });
}

#[test]
fn worker_peer_pool_close_all_bounds_wait_on_occupied_slot_and_closes_on_return() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let dst_listener = wire::Listener::loopback(0).unwrap();
    let dst_addr = dst_listener.local_addr().unwrap().to_string();
    let src_id = identity_files("worker");
    let dst_id = identity_files("worker2");
    let src_fp = Digest::of(&std::fs::read(&src_id.certificate).unwrap());
    let dst_fp = Digest::of(&std::fs::read(&dst_id.certificate).unwrap());
    let src_inc = Incarnation([21; 16]);
    let dst_inc = Incarnation([22; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: Digest([0; 32]),
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: src_inc,
            endpoint: "127.0.0.1:19601".to_owned(),
            certificate_sha256: src_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(2),
            incarnation: dst_inc,
            endpoint: dst_addr.clone(),
            certificate_sha256: dst_fp,
            server_name: None,
        },
    ];
    let mut src_cfg = fake_cuda_worker_config(
        1,
        src_inc,
        "127.0.0.1:19601".to_owned(),
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        src_id,
        members.clone(),
    );
    src_cfg.timeout_ms = 200;
    let dst_cfg = fake_cuda_worker_config(
        2,
        dst_inc,
        dst_addr,
        vec![PartitionConfig {
            id: 1,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        dst_id,
        members,
    );
    let dst_state = Arc::new(Mutex::new(WorkerState::new(dst_cfg.clone()).unwrap()));
    let stop_dst = Arc::new(AtomicBool::new(false));
    let build = Digest::of(b"peer-pool-bounded-close-test");
    let pool = Arc::new(PeerChannelPool::default());
    let dst_member = src_cfg
        .members
        .iter()
        .find(|m| m.worker == WorkerId(2))
        .unwrap()
        .clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();

    std::thread::scope(|scope| {
        let dst_srv = scope.spawn(|| {
            let ch = dst_listener
                .accept(
                    &dst_cfg.server_tls().unwrap(),
                    wire::Limits::default(),
                    Duration::from_secs(2),
                )
                .unwrap();
            let _ = serve_channel(ch, &dst_cfg, build, &dst_state, &stop_dst);
        });
        let pool_in_flight = pool.clone();
        let cfg_in_flight = src_cfg.clone();
        let member_in_flight = dst_member.clone();
        let inflight = scope.spawn(move || {
            pool_in_flight
                .with_channel(&cfg_in_flight, &member_in_flight, build, |_pooled| {
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(())
                })
                .unwrap();
        });
        // Wait until the transfer has connected and is actively holding the peer slot mutex.
        entered_rx.recv().unwrap();

        let started = std::time::Instant::now();
        pool.close_all(&src_cfg);
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(600),
            "close_all must finish within bounded shutdown timeout even when slot is occupied (took {elapsed:?})"
        );

        // Release the in-flight transfer; on return it must observe `closed` and close the channel.
        release_tx.send(()).unwrap();
        inflight.join().unwrap();
        assert!(
            pool.slot(WorkerId(2)).lock().unwrap().is_none(),
            "returning in-flight transfer must close and drop its channel after close_all"
        );
        assert!(
            pool.with_channel(&src_cfg, &dst_member, build, |_| Ok(()))
                .is_err(),
            "closed pool must reject subsequent channel acquisitions"
        );
        stop_dst.store(true, Ordering::Release);
        dst_srv.join().unwrap();
    });
}

#[test]
fn worker_multichunk_peer_and_broadcast_chunk_failure_rolls_back_for_retire_completed() {
    let inc = Incarnation([23; 16]);
    let cfg = fake_cuda_worker_config(
        1,
        inc,
        "127.0.0.1:19701".to_owned(),
        vec![
            PartitionConfig {
                id: 0,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(0),
            },
            PartitionConfig {
                id: 1,
                threads: 0,
                budget_bytes: 1 << 20,
                device_ordinal: Some(1),
            },
        ],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: "127.0.0.1:19701".to_owned(),
                certificate_sha256: Digest([23; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(cfg).unwrap();
    let h0 = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 1,
        generation: 1,
    };
    let h1 = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 2,
        generation: 1,
    };
    for (part, h) in [(0, h0), (1, h1)] {
        dispatch(
            &mut state,
            RequestId(1),
            Message::AllocZeroed {
                partition: part,
                handle: h,
                bytes: 64,
                alignment: 256,
            },
        )
        .unwrap();
    }

    // 1. Two-chunk PeerChunk: chunk 0 succeeds, chunk 1 fails range validation -> rolled back.
    assert!(
        dispatch(
            &mut state,
            RequestId(2),
            Message::PeerChunk {
                transfer: CompletionId(10),
                destination: h0,
                offset: 0,
                version: Version(1),
                data: vec![0xAA; 32],
                last: false,
            },
        )
        .unwrap()
        .is_empty()
    );
    assert!(state.peer_uploads.contains_key(&CompletionId(10)));
    assert!(
        dispatch(
            &mut state,
            RequestId(2),
            Message::PeerChunk {
                transfer: CompletionId(10),
                destination: h0,
                offset: 32,
                version: Version(1),
                data: vec![0xBB; 64],
                last: true,
            },
        )
        .is_err()
    );
    assert!(state.peer_uploads.is_empty());
    assert!(!state.used_completions.contains(&CompletionId(10)));
    assert_eq!(
        dispatch(
            &mut state,
            RequestId(3),
            Message::RetireCompleted {
                through: CompletionId(20),
            },
        )
        .unwrap(),
        vec![Message::Retired {
            through: CompletionId(20)
        }]
    );

    // 2. Two-chunk PeerBroadcastChunk: chunk 0 succeeds, chunk 1 fails range validation -> rolled back.
    let targets = vec![
        PeerTarget {
            handle: h0,
            byte_offset: 0,
        },
        PeerTarget {
            handle: h1,
            byte_offset: 0,
        },
    ];
    assert!(
        dispatch(
            &mut state,
            RequestId(4),
            Message::PeerBroadcastChunk {
                transfer: CompletionId(21),
                destinations: targets.clone(),
                chunk_offset: 0,
                version: Version(2),
                data: vec![0xCC; 32],
                last: false,
            },
        )
        .unwrap()
        .is_empty()
    );
    assert!(state.broadcast_peer_uploads.contains_key(&CompletionId(21)));
    assert!(
        dispatch(
            &mut state,
            RequestId(4),
            Message::PeerBroadcastChunk {
                transfer: CompletionId(21),
                destinations: targets.clone(),
                chunk_offset: 32,
                version: Version(2),
                data: vec![0xDD; 64],
                last: true,
            },
        )
        .is_err()
    );
    assert!(state.broadcast_peer_uploads.is_empty());
    assert!(!state.used_completions.contains(&CompletionId(21)));

    // 3. Two-chunk PeerBroadcastChunk: chunk 1 mismatches version -> rolled back cleanly too.
    assert!(
        dispatch(
            &mut state,
            RequestId(5),
            Message::PeerBroadcastChunk {
                transfer: CompletionId(22),
                destinations: targets.clone(),
                chunk_offset: 0,
                version: Version(3),
                data: vec![0xEE; 32],
                last: false,
            },
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        dispatch(
            &mut state,
            RequestId(5),
            Message::PeerBroadcastChunk {
                transfer: CompletionId(22),
                destinations: targets,
                chunk_offset: 32,
                version: Version(4),
                data: vec![0xFF; 32],
                last: true,
            },
        )
        .is_err()
    );
    assert!(state.broadcast_peer_uploads.is_empty());
    assert!(!state.used_completions.contains(&CompletionId(22)));
    assert_eq!(
        dispatch(
            &mut state,
            RequestId(6),
            Message::RetireCompleted {
                through: CompletionId(30),
            },
        )
        .unwrap(),
        vec![Message::Retired {
            through: CompletionId(30)
        }]
    );
}

#[test]
fn worker_invalid_peer_transfer_and_broadcast_destinations_do_not_poison_retire_completed() {
    let inc = Incarnation([24; 16]);
    let peer_inc = Incarnation([25; 16]);
    let cfg = fake_cuda_worker_config(
        1,
        inc,
        "127.0.0.1:19801".to_owned(),
        vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused-key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        vec![
            MemberConfig {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(1),
                incarnation: inc,
                endpoint: "127.0.0.1:19801".to_owned(),
                certificate_sha256: Digest([24; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: WorkerId(2),
                incarnation: peer_inc,
                endpoint: "127.0.0.1:19802".to_owned(),
                certificate_sha256: Digest([25; 32]),
                server_name: None,
            },
        ],
    );
    let mut state = WorkerState::new(cfg.clone()).unwrap();
    let src_h = RemoteHandle {
        worker: WorkerId(1),
        incarnation: inc,
        id: 1,
        generation: 1,
    };
    dispatch(
        &mut state,
        RequestId(1),
        Message::AllocZeroed {
            partition: 0,
            handle: src_h,
            bytes: 32,
            alignment: 256,
        },
    )
    .unwrap();
    let shared = Arc::new(Mutex::new(state));
    let build = Digest::of(b"invalid-dest-rollback-test");

    let unknown_dest = RemoteHandle {
        worker: WorkerId(99),
        incarnation: Incarnation([99; 16]),
        id: 1,
        generation: 1,
    };
    let coord_dest = RemoteHandle {
        worker: WorkerId(0),
        incarnation: Incarnation([0; 16]),
        id: 1,
        generation: 1,
    };
    let mixed_peer_dest = RemoteHandle {
        worker: WorkerId(2),
        incarnation: peer_inc,
        id: 1,
        generation: 1,
    };

    // 1. snapshot_transfer rejects invalid destinations before reserving completion.
    let bad_transfer = wire::PeerRange {
        source: src_h,
        destination: unknown_dest,
        source_byte_offset: 0,
        destination_byte_offset: 0,
        bytes: 16,
        version: Version(0),
        produced: CompletionId(0),
        consumers: Vec::new(),
        completion: CompletionId(10),
    };
    assert!(snapshot_transfer(&shared, &cfg, &bad_transfer).is_err());

    // 2. snapshot_broadcast_transfer rejects unknown, coordinator, and mixed-worker destinations.
    let bad_broadcast = wire::BroadcastPeerRange {
        source: src_h,
        source_byte_offset: 0,
        destinations: vec![
            PeerTarget {
                handle: mixed_peer_dest,
                byte_offset: 0,
            },
            PeerTarget {
                handle: unknown_dest,
                byte_offset: 0,
            },
        ],
        bytes: 16,
        version: Version(0),
        produced: CompletionId(0),
        completion: CompletionId(11),
    };
    assert!(snapshot_broadcast_transfer(&shared, &cfg, &bad_broadcast).is_err());

    // 3. Even if a completion is already reserved before send_*_to_peer hits a destination error,
    //    both send_snapshot_to_peer and send_broadcast_to_peer roll back the reservation.
    shared
        .lock()
        .unwrap()
        .reserve_completion(CompletionId(12))
        .unwrap();
    let coord_transfer = wire::PeerRange {
        destination: coord_dest,
        completion: CompletionId(12),
        ..bad_transfer
    };
    assert!(send_snapshot_to_peer(&shared, &cfg, build, &coord_transfer, &[0u8; 16]).is_err());
    assert!(
        !shared
            .lock()
            .unwrap()
            .used_completions
            .contains(&CompletionId(12))
    );

    shared
        .lock()
        .unwrap()
        .reserve_completion(CompletionId(13))
        .unwrap();
    let empty_broadcast = wire::BroadcastPeerRange {
        destinations: Vec::new(),
        completion: CompletionId(13),
        ..bad_broadcast
    };
    assert!(send_broadcast_to_peer(&shared, &cfg, build, &empty_broadcast, &[0u8; 16]).is_err());
    assert!(
        !shared
            .lock()
            .unwrap()
            .used_completions
            .contains(&CompletionId(13))
    );

    // RetireCompleted succeeds with zero poisoned completions.
    assert_eq!(
        dispatch(
            &mut shared.lock().unwrap(),
            RequestId(2),
            Message::RetireCompleted {
                through: CompletionId(50),
            },
        )
        .unwrap(),
        vec![Message::Retired {
            through: CompletionId(50)
        }]
    );
}

#[test]
fn worker_exits_promptly_when_primary_coordinator_closes_channel_with_clean_eof() {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-device-cluster/tests/fixtures");
    let identity_files = |name: &str| IdentityFiles {
        certificate: fixtures.join(format!("{name}.cert.der")),
        key: fixtures.join(format!("{name}.key.der")),
        ca: fixtures.join("ca.cert.der"),
        inline: None,
    };
    let listener = wire::Listener::loopback(0).unwrap();
    let addr = listener.local_addr().unwrap();
    let coord_id = identity_files("coordinator");
    let worker_id = identity_files("worker");
    let coord_fp = Digest::of(&std::fs::read(&coord_id.certificate).unwrap());
    let worker_fp = Digest::of(&std::fs::read(&worker_id.certificate).unwrap());
    let worker_inc = Incarnation([9; 16]);
    let job = JobId([91; 16]);
    let session = SessionId([92; 16]);
    let members = vec![
        MemberConfig {
            worker: WorkerId(0),
            incarnation: Incarnation([0; 16]),
            endpoint: String::new(),
            certificate_sha256: coord_fp,
            server_name: None,
        },
        MemberConfig {
            worker: WorkerId(1),
            incarnation: worker_inc,
            endpoint: addr.to_string(),
            certificate_sha256: worker_fp,
            server_name: None,
        },
    ];
    let cfg = ClusterWorkerConfig {
        job,
        session,
        worker: WorkerId(1),
        incarnation: worker_inc,
        device: WorkerDeviceKind::FakeCuda,
        endpoint: addr.to_string(),
        allow_non_loopback: false,
        timeout_ms: 5_000,
        partitions: vec![PartitionConfig {
            id: 0,
            threads: 0,
            budget_bytes: 1 << 20,
            device_ordinal: Some(0),
        }],
        identity: worker_id,
        members,
    };
    let worker_cfg = cfg.clone();
    let worker_thread = std::thread::spawn(move || {
        run_worker_with_listener(
            &worker_cfg,
            Some(listener),
            None,
            Some(Duration::from_secs(5)),
        )
    });

    // Connect and admit as primary coordinator, then send clean TLS close_notify without
    // sending Message::Close: the worker must still stop promptly rather than looping forever.
    let tls = wire::TlsClientConfig::new(coord_id.credentials().unwrap(), [worker_fp]).unwrap();
    let mut channel = Channel::connect(
        addr,
        "localhost",
        &tls,
        wire::Limits::default(),
        Duration::from_secs(5),
    )
    .unwrap();
    let build = executable_digest().unwrap();
    let mut worker_caps = cfg
        .admission(
            Identity {
                worker: WorkerId(1),
                incarnation: worker_inc,
                role: ChannelRole::Worker,
            },
            build,
        )
        .unwrap();
    worker_caps.partition_descriptors = vec![wire::PartitionDescriptor {
        id: 0,
        memory_bytes: 1 << 20,
        compute_major: 9,
        compute_minor: 0,
        sm_count: 132,
        max_threads_per_workgroup: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 232_448,
        collective_width: 32,
        unified_memory: false,
        supports_fp16: true,
        supports_bf16: true,
        supports_fp64: true,
    }];
    channel
        .authorize(wire::transport::PeerAuthorization {
            job,
            session,
            identity: Identity {
                worker: WorkerId(1),
                incarnation: worker_inc,
                role: ChannelRole::Worker,
            },
            certificate: worker_fp,
            capabilities: worker_caps,
        })
        .unwrap();
    let coord_admit = cfg
        .admission(
            Identity {
                worker: WorkerId(0),
                incarnation: Incarnation([0; 16]),
                role: ChannelRole::Coordinator,
            },
            build,
        )
        .unwrap();
    channel
        .send(&Envelope {
            job,
            session,
            request: RequestId(1),
            message: Message::Admit(coord_admit),
        })
        .unwrap();
    let admitted = channel.receive().unwrap();
    assert!(matches!(admitted.message, Message::Admitted(_)));
    channel.close();

    let result = worker_thread.join().expect("worker thread exits cleanly");
    assert_eq!(result, Ok(()));
}

#[path = "worker_metal_submit_test.rs"]
mod metal_submit_tests;
