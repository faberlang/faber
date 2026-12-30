use faber_emitter_api::{EmitterError, EmitterRequest, InProcessEmitter};
use faber_gen_evm::Emitter;

#[test]
fn missing_stage1_reports_evm_refusal() {
    assert_eq!(Emitter.target(), "evm");
    if faber_gen_evm::is_available() {
        return;
    }

    let Err(EmitterError::RawRefusalJson { status, json_line }) = Emitter.capabilities_json()
    else {
        panic!("missing Stage-1 emitter must return a structured refusal");
    };
    assert_eq!(status, 69);
    assert_eq!(
        json_line,
        r#"{"kind":"refusal","category":"unavailable","issue":"missing_stage1_emitter","target":"evm","shape":"build","message":"evm emitter was built without Stage-1 generation; run `./scripta/generate-fab-emitters evm`"}"#
    );
}

#[test]
fn garbage_document_returns_structured_refusal() {
    if !faber_gen_evm::is_available() {
        return;
    }

    let Err(EmitterError::RawRefusalJson { status, json_line }) = Emitter.execute(
        EmitterRequest::emit_document("not a hir mir document"),
    ) else {
        panic!("garbage document must return a structured refusal");
    };
    assert_eq!(status, 65);
    assert!(
        json_line.contains(r#""target":"evm""#),
        "refusal must name evm: {json_line}"
    );
}

#[test]
fn capabilities_name_evm_target() {
    if !faber_gen_evm::is_available() {
        return;
    }

    let json = Emitter
        .capabilities_json()
        .expect("generated evm emitter must report capabilities");
    assert!(json.contains(r#""target": "evm""#), "{json}");
    assert!(json.contains(r#""output_extension": "bin""#), "{json}");
}
