use super::*;
use crate::package::cluster::config::{
    IdentityFiles, MemberConfig, PartitionConfig, WorkerDeviceKind,
};

fn config() -> ClusterWorkerConfig {
    ClusterWorkerConfig {
        job: wire::JobId([1; 16]),
        session: wire::SessionId([2; 16]),
        worker: wire::WorkerId(1),
        incarnation: wire::Incarnation([3; 16]),
        endpoint: "127.0.0.1:19001".to_owned(),
        device: WorkerDeviceKind::Cpu,
        partitions: vec![
            PartitionConfig {
                id: 7,
                threads: 1,
                budget_bytes: 1024,
                device_ordinal: None,
            },
            PartitionConfig {
                id: 8,
                threads: 1,
                budget_bytes: 1024,
                device_ordinal: None,
            },
        ],
        identity: IdentityFiles {
            certificate: "unused.der".into(),
            key: "unused.key.der".into(),
            ca: "unused-ca.der".into(),
            inline: None,
        },
        members: vec![
            MemberConfig {
                worker: wire::WorkerId(0),
                incarnation: wire::Incarnation([0; 16]),
                endpoint: String::new(),
                certificate_sha256: wire::Digest([0; 32]),
                server_name: None,
            },
            MemberConfig {
                worker: wire::WorkerId(1),
                incarnation: wire::Incarnation([3; 16]),
                endpoint: "127.0.0.1:19001".to_owned(),
                certificate_sha256: wire::Digest([1; 32]),
                server_name: None,
            },
        ],
        allow_non_loopback: false,
        timeout_ms: 1000,
    }
}

fn handle(id: u64) -> wire::RemoteHandle {
    wire::RemoteHandle {
        worker: wire::WorkerId(1),
        incarnation: wire::Incarnation([3; 16]),
        id,
        generation: 1,
    }
}

#[test]
fn local_private_endpoints_copy_exact_ranges_and_report_real_runtime_stats() {
    let mut client = LocalClient::new(config()).unwrap();
    client.allocate(7, handle(1), 16).unwrap();
    client.allocate(8, handle(2), 16).unwrap();
    assert_eq!(client.read(handle(2), 0, 16, 0, 0).unwrap(), vec![0; 16]);
    let data: Vec<_> = [99i32, i32::MAX, -4, 99]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    client.write(handle(1), 0, 3, &data).unwrap();
    client
        .transfer(wire::PeerRange {
            source: handle(1),
            destination: handle(2),
            source_byte_offset: 4,
            destination_byte_offset: 4,
            bytes: 8,
            version: wire::Version(3),
            produced: CompletionId(0),
            consumers: vec![],
            completion: CompletionId(17),
        })
        .unwrap();
    assert_eq!(client.read(handle(2), 4, 8, 3, 17).unwrap(), data[4..12]);
    assert_eq!(
        client.reduce(handle(2), 4, 2, 3, 17, 18).unwrap(),
        i64::from(i32::MAX) - 4
    );
    let stats = client.inspect().unwrap();
    assert_eq!(stats.process_id, std::process::id());
    assert_eq!(stats.configured_threads, 2);
    assert_eq!(stats.runtime_threads, 2);
    assert_eq!(stats.resource_bytes, 32);
    assert_eq!(stats.allocation_calls, 2);
    assert_eq!(stats.local_transfer_bytes, 8);
    assert_eq!(stats.reduction_bytes, 8);
    assert_eq!(stats.peer_sent_bytes, 0);
    assert_eq!(client.inspect().unwrap(), stats);
    client.release(handle(1)).unwrap();
    client.release(handle(1)).unwrap();
    assert_eq!(client.inspect().unwrap().resource_bytes, 16);
    client.close().unwrap();
    client.close().unwrap();
    assert!(client.read(handle(2), 0, 1, 0, 0).is_err());
}

#[test]
fn local_completion_api_never_invents_missing_execution() {
    let mut client = LocalClient::new(config()).unwrap();
    assert!(client.complete(&[CompletionId(99)]).is_err());
    assert!(client.submit(vec![]).is_err());
}

#[test]
fn local_begin_transfer_retains_a_distinct_completion_receipt() {
    let mut client = LocalClient::new(config()).unwrap();
    client.allocate(7, handle(1), 4).unwrap();
    client.allocate(8, handle(2), 4).unwrap();
    client.write(handle(1), 0, 1, &42i32.to_le_bytes()).unwrap();
    client
        .begin_transfer(wire::PeerRange {
            source: handle(1),
            destination: handle(2),
            source_byte_offset: 0,
            destination_byte_offset: 0,
            bytes: 4,
            version: wire::Version(1),
            produced: CompletionId(0),
            consumers: vec![],
            completion: CompletionId(1),
        })
        .unwrap();
    client.finish_transfers(&[CompletionId(1)]).unwrap();
    assert_eq!(
        client.read(handle(2), 0, 4, 1, 1).unwrap(),
        42i32.to_le_bytes()
    );
    assert!(client.finish_transfers(&[CompletionId(1)]).is_err());
}
