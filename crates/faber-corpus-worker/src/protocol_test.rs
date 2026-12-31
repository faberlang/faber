use super::*;

fn sample_cap(target: &str) -> TargetCapability {
    TargetCapability {
        target: target.to_owned(),
        tiers: vec![Tier::Check],
        toolchain_id: "test-1.0".to_owned(),
        max_payload_bytes: 64 * 1024,
    }
}

#[test]
fn register_request_round_trips_and_enforces_unique_route() {
    let req = RegisterRequest {
        protocol_version: PROTOCOL_VERSION,
        worker_id: "w-alpha.1".to_owned(),
        node_id: "1".to_owned(),
        route: worker_route("w-alpha.1"),
        kind: WorkerKind::Target,
        slots: 4,
        max_inflight_bytes: 1024 * 1024,
        capabilities: vec![sample_cap("rust"), sample_cap("c")],
    };
    let arg = req.encode_arg().unwrap();
    assert_eq!(RegisterRequest::decode_arg(&arg).unwrap(), req);

    let mut bad_route = req.clone();
    bad_route.route = "corpus:w/other".to_owned();
    assert!(matches!(
        bad_route.validate(),
        Err(ProtocolError::InvalidRoute { .. })
    ));

    let mut bad_ver = req;
    bad_ver.protocol_version = 99;
    assert!(matches!(
        bad_ver.validate(),
        Err(ProtocolError::UnsupportedVersion {
            expected: 1,
            actual: 99
        })
    ));
}

#[test]
fn worker_id_validation_rejects_bad_chars_and_empty() {
    assert!(validate_worker_id("ok_id-1.2").is_ok());
    assert!(validate_worker_id("").is_err());
    assert!(validate_worker_id("bad/slash").is_err());
    assert!(validate_worker_id(&"a".repeat(129)).is_err());
}

#[test]
fn job_request_and_response_round_trip_with_binary_content() {
    let req = TargetJobRequest {
        job_id: "j-1".to_owned(),
        case_id: "case-1".to_owned(),
        target: "c".to_owned(),
        tier: Tier::Check,
        entry: "main.c".to_owned(),
        files: vec![ArtifactFile {
            path: "main.c".to_owned(),
            content: ArtifactContent::Text("int main(void) { return 0; }\n".to_owned()),
        }],
        args: vec!["-Wall".to_owned()],
        stdin: Some(ArtifactContent::Bytes(vec![1, 2, 3])),
        timeout_ms: 5_000,
    };
    let reply = req.encode_reply().unwrap();
    let decoded = TargetJobRequest::decode_reply(&reply).unwrap();
    assert_eq!(decoded.job_id, "j-1");
    assert_eq!(
        decoded.files[0].content.as_bytes(),
        b"int main(void) { return 0; }\n"
    );
    assert_eq!(decoded.stdin.unwrap().as_bytes(), &[1, 2, 3]);

    let resp = TargetJobResponse {
        job_id: "j-1".to_owned(),
        ok: true,
        phase: "check".to_owned(),
        refusal_class: None,
        refusal_feature: None,
        diagnostics: String::new(),
        exit_code: Some(0),
        stdout: b"ok".to_vec(),
        stderr: Vec::new(),
        files: Vec::new(),
        timing_ms: 12,
    };
    assert_eq!(
        TargetJobResponse::decode_reply(&resp.encode_reply().unwrap()).unwrap(),
        resp
    );
}
