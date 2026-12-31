use super::*;
use faber_leaf::{Arg, Reply};

fn sample_capability() -> TargetCapability {
    TargetCapability {
        target: "wasm".to_owned(),
        tiers: vec![Tier::Check, Tier::Run],
        toolchain_id: "node-22".to_owned(),
        max_payload_bytes: 1024 * 1024,
    }
}

fn sample_register(kind: WorkerKind, worker_id: &str) -> RegisterRequest {
    RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: worker_id.to_owned(),
        node_id: "node-0".to_owned(),
        route: kind.expected_route(worker_id),
        kind,
        slots: 4,
        max_inflight_bytes: 8 * 1024 * 1024,
        capabilities: vec![sample_capability()],
    }
}

#[test]
fn route_helpers_build_worker_unique_routes() {
    assert_eq!(COORD_REGISTER_ROUTE, "corpus:coord/register");
    assert_eq!(COORD_DRAIN_ROUTE, "corpus:coord/drain");
    assert_eq!(worker_route("w0"), "corpus:w/w0");
    assert_eq!(compile_worker_route("c1"), "corpus:compile/c1");
    assert_ne!(worker_route("a"), worker_route("b"));
    assert_ne!(worker_route("a"), compile_worker_route("a"));
}

#[test]
fn register_and_ack_round_trip_reply_arg_and_json() {
    for kind in [WorkerKind::Target, WorkerKind::Compile] {
        let req = sample_register(kind, "worker-01.local_a");
        let reply = req.encode_reply().unwrap();
        assert_eq!(RegisterRequest::decode_reply(&reply).unwrap(), req);
        let arg = req.encode_arg().unwrap();
        assert_eq!(RegisterRequest::decode_arg(&arg).unwrap(), req);
        let json = serde_json::to_string(&req).unwrap();
        assert_eq!(serde_json::from_str::<RegisterRequest>(&json).unwrap(), req);
    }

    for ack in [
        RegisterAck {
            accepted: true,
            reason: None,
        },
        RegisterAck {
            accepted: false,
            reason: Some("capacity full".to_owned()),
        },
    ] {
        let reply = ack.encode_reply().unwrap();
        assert_eq!(RegisterAck::decode_reply(&reply).unwrap(), ack);
        let arg = ack.encode_arg().unwrap();
        assert_eq!(RegisterAck::decode_arg(&arg).unwrap(), ack);
        let json = serde_json::to_string(&ack).unwrap();
        assert_eq!(serde_json::from_str::<RegisterAck>(&json).unwrap(), ack);
    }
}

#[test]
fn drain_notice_round_trips_and_rejects_bad_worker_ids() {
    let notice = DrainNotice {
        worker_id: "w-2".to_owned(),
        reason: "rolling restart".to_owned(),
    };
    let reply = notice.encode_reply().unwrap();
    assert_eq!(DrainNotice::decode_reply(&reply).unwrap(), notice);
    let arg = notice.encode_arg().unwrap();
    assert_eq!(DrainNotice::decode_arg(&arg).unwrap(), notice);

    for bad in ["", "a/b", "bad id", &"x".repeat(129)] {
        let invalid = DrainNotice {
            worker_id: bad.to_owned(),
            reason: "stop".to_owned(),
        };
        assert!(matches!(
            invalid.encode_reply(),
            Err(ProtocolError::InvalidWorkerId { .. })
        ));
    }
}

#[test]
fn compile_case_messages_round_trip_with_binary_artifacts() {
    let req = CompileCaseRequest {
        job_id: "job-1".to_owned(),
        case_id: "corpus/reference/hello.fab".to_owned(),
        input_path: "corpus/reference/hello.fab".to_owned(),
        targets: vec!["isa".to_owned(), "wasm".to_owned()],
        tier: Tier::Check,
        timeout_ms: 5_000,
    };
    let req_reply = req.encode_reply().unwrap();
    assert_eq!(CompileCaseRequest::decode_reply(&req_reply).unwrap(), req);
    assert_eq!(
        CompileCaseRequest::decode_arg(&req.encode_arg().unwrap()).unwrap(),
        req
    );

    let wasm_bytes = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0xff];
    let resp = CompileCaseResponse {
        job_id: "job-1".to_owned(),
        case_id: "corpus/reference/hello.fab".to_owned(),
        artifacts: vec![
            TargetArtifactSet {
                target: "wasm".to_owned(),
                entry: "out.wasm".to_owned(),
                files: vec![ArtifactFile {
                    path: "out.wasm".to_owned(),
                    content: ArtifactContent::Bytes(wasm_bytes.clone()),
                }],
            },
            TargetArtifactSet {
                target: "c".to_owned(),
                entry: "main.c".to_owned(),
                files: vec![ArtifactFile {
                    path: "main.c".to_owned(),
                    content: ArtifactContent::Text("int main(void) { return 0; }\n".to_owned()),
                }],
            },
        ],
        outcomes: vec![PreJudgedOutcome {
            target: "clif-jit".to_owned(),
            ok: true,
            phase: "check".to_owned(),
            refusal_class: None,
            refusal_feature: None,
            diagnostics: String::new(),
            timing_ms: 12,
        }],
        frontend_analyses: 1,
        shared_mir_lowerings: 1,
        cache_hit: true,
        timing_ms: 34,
    };
    let resp_reply = resp.encode_reply().unwrap();
    assert_eq!(
        CompileCaseResponse::decode_reply(&resp_reply).unwrap(),
        resp
    );
    let resp_arg = resp.encode_arg().unwrap();
    assert_eq!(CompileCaseResponse::decode_arg(&resp_arg).unwrap(), resp);
    let json = serde_json::to_string(&resp).unwrap();
    let decoded_json: CompileCaseResponse = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded_json, resp);
    assert_eq!(
        decoded_json.artifacts[0].files[0].content.as_bytes(),
        wasm_bytes.as_slice()
    );
}

#[test]
fn target_job_messages_round_trip_binary_payloads_and_nil_optionals() {
    let obj_bytes = vec![0xcf, 0xfa, 0xed, 0xfe, 0x0c, 0x00, 0x00, 0x01];
    let req = TargetJobRequest {
        job_id: "j-42".to_owned(),
        case_id: "corpus/behavior/bin.fab".to_owned(),
        target: "isa".to_owned(),
        tier: Tier::Run,
        entry: "main.o".to_owned(),
        files: vec![
            ArtifactFile {
                path: "main.o".to_owned(),
                content: ArtifactContent::Bytes(obj_bytes),
            },
            ArtifactFile {
                path: "note.txt".to_owned(),
                content: ArtifactContent::Text("hello".to_owned()),
            },
        ],
        args: vec!["--flag".to_owned(), "val".to_owned()],
        stdin: Some(ArtifactContent::Bytes(vec![0, 1, 2, 255])),
        timeout_ms: 10_000,
    };
    assert_eq!(
        TargetJobRequest::decode_reply(&req.encode_reply().unwrap()).unwrap(),
        req
    );
    assert_eq!(
        TargetJobRequest::decode_arg(&req.encode_arg().unwrap()).unwrap(),
        req
    );
    let mut no_stdin = req;
    no_stdin.stdin = None;
    assert_eq!(
        TargetJobRequest::decode_reply(&no_stdin.encode_reply().unwrap()).unwrap(),
        no_stdin
    );

    let resp = TargetJobResponse {
        job_id: "j-42".to_owned(),
        ok: false,
        phase: "emit".to_owned(),
        refusal_class: Some("not-yet".to_owned()),
        refusal_feature: Some("lir:async".to_owned()),
        diagnostics: "error: unsupported MIR feature `async` in fn main".to_owned(),
        exit_code: None,
        stdout: vec![0x00, 0xff, 0x41],
        stderr: b"raw\xfeerr".to_vec(),
        files: vec![ArtifactFile {
            path: "out.bin".to_owned(),
            content: ArtifactContent::Bytes(vec![9, 8, 7]),
        }],
        timing_ms: 99,
    };
    assert_eq!(
        TargetJobResponse::decode_reply(&resp.encode_reply().unwrap()).unwrap(),
        resp
    );
    assert_eq!(
        TargetJobResponse::decode_arg(&resp.encode_arg().unwrap()).unwrap(),
        resp
    );
    let json = serde_json::to_string(&resp).unwrap();
    assert_eq!(
        serde_json::from_str::<TargetJobResponse>(&json).unwrap(),
        resp
    );
}

#[test]
fn rejects_bad_version_non_unique_route_and_zero_slots() {
    let mut bad_ver = sample_register(WorkerKind::Target, "w0");
    bad_ver.protocol_version = 99;
    assert!(matches!(
        bad_ver.encode_reply(),
        Err(ProtocolError::UnsupportedVersion {
            expected: 1,
            actual: 99
        })
    ));

    let mut bad_route = sample_register(WorkerKind::Target, "w0");
    bad_route.route = "corpus:w/shared".to_owned();
    assert!(matches!(
        bad_route.encode_reply(),
        Err(ProtocolError::InvalidRoute { .. })
    ));

    let mut wrong_prefix = sample_register(WorkerKind::Compile, "c0");
    wrong_prefix.route = worker_route("c0");
    assert!(matches!(
        wrong_prefix.encode_reply(),
        Err(ProtocolError::InvalidRoute { .. })
    ));

    let mut zero_slots = sample_register(WorkerKind::Target, "w0");
    zero_slots.slots = 0;
    assert!(matches!(
        zero_slots.encode_reply(),
        Err(ProtocolError::IntegerOutOfRange { field: "slots", .. })
    ));
}

#[test]
fn rejects_oversized_payloads_and_malformed_replies() {
    let huge = vec![0u8; MAX_WIRE_PAYLOAD_BYTES + 1];
    let bad_resp = TargetJobResponse {
        job_id: "j-big".to_owned(),
        ok: true,
        phase: "run".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        exit_code: Some(0),
        stdout: huge,
        stderr: Vec::new(),
        files: Vec::new(),
        timing_ms: 1,
    };
    assert!(matches!(
        bad_resp.encode_reply(),
        Err(ProtocolError::PayloadTooLarge {
            field: "stdout",
            ..
        })
    ));

    let half = MAX_WIRE_PAYLOAD_BYTES / 2 + 1;
    let combined_big = TargetJobResponse {
        job_id: "j-comb".to_owned(),
        ok: true,
        phase: "run".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        exit_code: Some(0),
        stdout: vec![1u8; half],
        stderr: vec![2u8; half],
        files: Vec::new(),
        timing_ms: 1,
    };
    assert!(matches!(
        combined_big.encode_reply(),
        Err(ProtocolError::PayloadTooLarge {
            field: "response",
            ..
        })
    ));

    let mut cap = sample_capability();
    cap.max_payload_bytes = (MAX_WIRE_PAYLOAD_BYTES as u64) + 1;
    assert!(matches!(
        cap.encode_reply(),
        Err(ProtocolError::PayloadTooLarge { .. })
    ));

    assert!(matches!(
        RegisterRequest::decode_reply(&Reply::Unit),
        Err(ProtocolError::InvalidShape(_))
    ));
    assert!(matches!(
        RegisterRequest::decode_reply(&Reply::Map(vec![])),
        Err(ProtocolError::MissingField {
            field: "protocol_version",
            ..
        })
    ));
    assert!(matches!(
        RegisterAck::decode_reply(&Reply::Map(vec![
            ("accepted".to_owned(), Reply::Str("yes".to_owned())),
            ("reason".to_owned(), Reply::Nil),
        ])),
        Err(ProtocolError::UnexpectedType {
            field: "accepted",
            ..
        })
    ));
    assert!(matches!(
        reply_to_arg(Reply::Unit),
        Err(ProtocolError::UnexpectedType { .. })
    ));
    assert_eq!(
        RegisterAck::decode_arg(&Arg::Map(vec![
            ("accepted".to_owned(), Arg::Bool(true)),
            ("reason".to_owned(), Arg::Nil),
        ]))
        .unwrap()
        .accepted,
        true
    );
}

#[test]
fn rejects_negative_integers_and_invalid_enum_strings() {
    let mut bad_req = sample_register(WorkerKind::Target, "w0");
    let Reply::Map(mut entries) = bad_req.encode_reply().unwrap() else {
        panic!("expected map");
    };
    for (k, v) in &mut entries {
        if k == "kind" {
            *v = Reply::Str("coordinator".to_owned());
        }
    }
    assert!(matches!(
        RegisterRequest::decode_reply(&Reply::Map(entries)),
        Err(ProtocolError::InvalidEnum { field: "kind", .. })
    ));

    bad_req.slots = 1;
    let bad_tier = CompileCaseRequest {
        job_id: "j".to_owned(),
        case_id: "c".to_owned(),
        input_path: "c.fab".to_owned(),
        targets: vec!["isa".to_owned()],
        tier: Tier::Check,
        timeout_ms: 1,
    };
    let Reply::Map(mut entries) = bad_tier.encode_reply().unwrap() else {
        panic!("expected map");
    };
    for (k, v) in &mut entries {
        if k == "timeout_ms" {
            *v = Reply::Int(-5);
        }
    }
    assert!(matches!(
        CompileCaseRequest::decode_reply(&Reply::Map(entries)),
        Err(ProtocolError::IntegerOutOfRange {
            field: "timeout_ms",
            value: -5
        })
    ));
}

#[test]
fn decodes_string_and_tier_lists_from_mesh_wire_reply_lists() {
    let reg = sample_register(WorkerKind::Target, "w-wire");
    let Reply::Map(mut entries) = reg.encode_reply().unwrap() else {
        panic!("expected map");
    };
    for (k, v) in &mut entries {
        if k == "capabilities" {
            let Reply::List(caps) = v else {
                panic!("expected capability list");
            };
            let Reply::Map(cap_entries) = &mut caps[0] else {
                panic!("expected capability map");
            };
            for (ck, cv) in cap_entries {
                if ck == "tiers" {
                    *cv = Reply::List(vec![
                        Reply::Str("check".to_owned()),
                        Reply::Str("run".to_owned()),
                    ]);
                }
            }
        }
    }
    assert_eq!(
        RegisterRequest::decode_reply(&Reply::Map(entries)).unwrap(),
        reg
    );

    let compile_req = CompileCaseRequest {
        job_id: "j-wire".to_owned(),
        case_id: "c-wire".to_owned(),
        input_path: "c.fab".to_owned(),
        targets: vec!["isa".to_owned(), "wasm".to_owned()],
        tier: Tier::Check,
        timeout_ms: 500,
    };
    let Reply::Map(mut centries) = compile_req.encode_reply().unwrap() else {
        panic!("expected map");
    };
    for (k, v) in &mut centries {
        if k == "targets" {
            *v = Reply::List(vec![
                Reply::Str("isa".to_owned()),
                Reply::Str("wasm".to_owned()),
            ]);
        }
    }
    assert_eq!(
        CompileCaseRequest::decode_reply(&Reply::Map(centries)).unwrap(),
        compile_req
    );

    let mut bad_targets = Vec::new();
    let Reply::Map(orig) = compile_req.encode_reply().unwrap() else {
        panic!("expected map");
    };
    for (k, v) in orig {
        if k == "targets" {
            bad_targets.push((k, Reply::List(vec![Reply::Int(1)])));
        } else {
            bad_targets.push((k, v));
        }
    }
    assert!(matches!(
        CompileCaseRequest::decode_reply(&Reply::Map(bad_targets)),
        Err(ProtocolError::UnexpectedType {
            field: "targets",
            ..
        })
    ));
}
