use super::*;

fn address(runtime: &str, raw: u32) -> AgentAddress {
    AgentAddress::new(
        RuntimeId::parse(runtime).unwrap(),
        AgentHandle::try_from(raw).unwrap(),
    )
    .unwrap()
}

fn fixture() -> (AgentEnvelope, PeerGrant) {
    let a = address("00000000-0000-4000-8000-000000000001", 0x6100_0001);
    let b = address("00000000-0000-4000-8000-000000000002", 0x6100_0001);
    let grant = PeerGrant {
        local_runtime: b.runtime.clone(),
        origins: vec![a.clone()],
        destinations: vec![b.clone()],
    };
    (
        AgentEnvelope {
            origin: a,
            destination: b,
            conversation: "conversation".into(),
            request: "transport-42".into(),
            kind: MessageKind::Request,
            tool_call_id: Some("provider-call-7".into()),
            payload: json!({"text":"hello"}),
        },
        grant,
    )
}

#[test]
fn address_regression() {
    let generated = RuntimeId::generate().expect("OS runtime ID");
    assert_eq!(RuntimeId::parse(generated.as_str()).unwrap(), generated);
    let (envelope, mut grant) = fixture();
    assert_eq!(std::mem::size_of::<AgentHandle>(), 4);
    assert_eq!(envelope.origin.handle, envelope.destination.handle);
    let wire = envelope.encode().unwrap();
    let wire_value: Value = serde_json::from_slice(&wire).unwrap();
    assert_eq!(wire_value["tool_call_id"], "provider-call-7");
    assert_eq!(wire_value["request"], "transport-42");
    assert_eq!(
        AgentEnvelope::decode_for_delivery(&wire, &grant).unwrap(),
        envelope
    );
    grant.origins.clear();
    assert!(AgentEnvelope::decode_for_delivery(&wire, &grant).is_err());
    grant.origins.push(envelope.origin.clone());
    grant.destinations.clear();
    assert!(AgentEnvelope::decode_for_delivery(&wire, &grant).is_err());
    grant.destinations.push(envelope.destination.clone());
    grant.local_runtime = RuntimeId::parse("00000000-0000-4000-8000-000000000003").unwrap();
    assert!(AgentEnvelope::decode_for_delivery(&wire, &grant).is_err());
    for kind in [MessageKind::Reply, MessageKind::Cancel] {
        let mut reply = envelope.clone();
        reply.kind = kind;
        grant.local_runtime = reply.destination.runtime.clone();
        assert_eq!(
            AgentEnvelope::decode_for_delivery(&reply.encode().unwrap(), &grant).unwrap(),
            reply
        );
    }
    address_rejects_invalid_envelopes();
}

fn address_rejects_invalid_envelopes() {
    let (envelope, grant) = fixture();
    let wire = envelope.encode().unwrap();
    let mut value: Value = serde_json::from_slice(&wire).unwrap();
    value["version"] = json!(2);
    assert!(
        AgentEnvelope::decode_for_delivery(&serde_json::to_vec(&value).unwrap(), &grant).is_err()
    );
    value["version"] = json!(ENVELOPE_VERSION);
    value["origin"]["handle"] = json!(0x7400_0001_u32);
    assert!(
        AgentEnvelope::decode_for_delivery(&serde_json::to_vec(&value).unwrap(), &grant).is_err()
    );
    value["origin"]["handle"] = json!(0x6100_0000_u32);
    assert!(
        AgentEnvelope::decode_for_delivery(&serde_json::to_vec(&value).unwrap(), &grant).is_err()
    );
    value["origin"]["handle"] = json!(0x6100_0001_u32);
    value.as_object_mut().unwrap().remove("request");
    assert!(
        AgentEnvelope::decode_for_delivery(&serde_json::to_vec(&value).unwrap(), &grant).is_err()
    );
    assert!(AgentEnvelope::decode_for_delivery(b"{", &grant).is_err());
    assert!(
        AgentEnvelope::decode_for_delivery(&vec![b' '; MAX_ENVELOPE_BYTES + 1], &grant).is_err()
    );
    let mut oversized = envelope;
    oversized.payload = json!("");
    let overhead = oversized.encode().unwrap().len();
    oversized.payload = json!("x".repeat(MAX_ENVELOPE_BYTES - overhead));
    let boundary = oversized.encode().unwrap();
    assert_eq!(boundary.len(), MAX_ENVELOPE_BYTES);
    assert_eq!(
        AgentEnvelope::decode_for_delivery(&boundary, &grant).unwrap(),
        oversized
    );
    oversized.payload = json!("x".repeat(MAX_ENVELOPE_BYTES));
    assert!(oversized.encode().is_err());
}
