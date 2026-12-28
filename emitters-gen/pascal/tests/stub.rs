use faber_emitter_api::{EmitterError, InProcessEmitter};
use faber_gen_pascal::Emitter;

#[test]
fn missing_stage1_reports_pascal_refusal() {
    assert_eq!(Emitter.target(), "pascal");
    if faber_gen_pascal::is_available() {
        return;
    }

    let Err(EmitterError::RawRefusalJson { status, json_line }) = Emitter.capabilities_json()
    else {
        panic!("missing Stage-1 emitter must return a structured refusal");
    };
    assert_eq!(status, 69);
    assert_eq!(
        json_line,
        r#"{"kind":"refusal","category":"unavailable","issue":"missing_stage1_emitter","target":"pascal","shape":"build","message":"pascal emitter was built without Stage-1 generation; run `./scripta/generate-fab-emitters pascal`"}"#
    );
}
