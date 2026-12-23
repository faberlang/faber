use super::*;

struct MockEmitter;

impl InProcessEmitter for MockEmitter {
    fn target(&self) -> &'static str {
        "mock-test"
    }

    fn capabilities_json(&self) -> Result<String, EmitterError> {
        Ok(r#"{"protocol_version":1,"target":"mock-test"}"#.to_owned())
    }

    fn supports_sealed_ir(&self) -> bool {
        true
    }

    fn execute(&self, request: EmitterRequest<'_>) -> Result<EmitterPayload, EmitterError> {
        match (request.verb, request.input) {
            (EmitterVerb::Emit, EmitterInput::Document(doc)) => {
                Ok(EmitterPayload::text(doc.to_owned()))
            }
            (EmitterVerb::Emit, EmitterInput::SealedIr(ir)) => {
                let value = ir
                    .downcast_ref::<u64>()
                    .ok_or_else(|| EmitterError::usage("mock-test", "expected u64 sealed IR"))?;
                Ok(EmitterPayload::text(format!("sealed:{value}")))
            }
            _ => Err(EmitterError::usage("mock-test", "unsupported request")),
        }
    }
}

static MOCK: MockEmitter = MockEmitter;

#[test]
fn register_lookup_and_execute_round_trip() {
    register(&MOCK);
    let emitter = get("mock-test").expect("registered mock emitter");
    assert!(registered_targets().contains(&"mock-test"));

    let caps = emitter.capabilities_json().expect("capabilities");
    assert!(caps.contains("\"mock-test\""));

    let out = emitter
        .execute(EmitterRequest::emit_document("hello in-process"))
        .expect("emit succeeds");
    assert_eq!(out.bytes, b"hello in-process");
    assert!(!out.executable);

    assert!(emitter.supports_sealed_ir());
    let sealed_value = 42u64;
    let sealed = emitter
        .execute(EmitterRequest::emit_sealed_ir(&sealed_value))
        .expect("sealed IR succeeds");
    assert_eq!(sealed.bytes, b"sealed:42");

    let err = emitter
        .execute(EmitterRequest::build_document(""))
        .expect_err("build refused");
    assert_eq!(err.status(), 64);
    let stderr = String::from_utf8(err.to_stderr_bytes()).expect("utf8 stderr");
    assert!(stderr.contains("\"kind\":\"refusal\""));
    assert!(stderr.contains("\"category\":\"usage\""));
}

#[test]
fn fab_document_emitter_helper_maps_ok_refusal_and_trap() {
    let ok = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |doc| (true, 0, format!("out:{doc}"), String::new()),
        |r| r,
    )
    .expect("ok");
    assert_eq!(ok.bytes, b"out:doc");

    let refused = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |_| (false, 2, String::new(), r#"{"kind":"refusal"}"#.to_owned()),
        |r| r,
    )
    .expect_err("refusal");
    assert_eq!(refused.status(), 2);
    assert_eq!(refused.to_stderr_bytes(), b"{\"kind\":\"refusal\"}\n");

    let trapped = execute_fab_document_emitter(
        "demo",
        EmitterRequest::emit_document("doc"),
        |_| -> (bool, i64, String, String) { panic!("boom") },
        |r| r,
    )
    .expect_err("trap");
    assert_eq!(trapped.status(), 1);
    assert!(
        String::from_utf8(trapped.to_stderr_bytes())
            .unwrap()
            .contains("internal demo emitter trap: boom")
    );
}
