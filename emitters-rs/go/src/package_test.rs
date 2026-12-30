use super::*;
use crate::protocol::Refusal;

#[test]
fn carried_provider_is_structured_capability_refusal_but_bad_entry_is_codec_error() {
    let mut package: EmitterPackage = serde_json::from_str(r#"{
        "version": 1, "manifest": null, "entry": "main.fab", "device": null,
        "modules": [
            {"source":"main.fab", "segments":[], "document":"main.hir", "imports":[{"binding":"helper", "source":"helper.fab"}],
             "providers":[{"binding":"ext", "selective":false, "provider":"ext", "module":["lib"], "visibility":"private"}]},
            {"source":"helper.fab", "segments":[], "document":"helper.hir", "imports":[], "providers":[]}
        ]
    }"#).expect("package");
    let error = emit_package_plan_units(&package, Vec::new()).expect_err("provider refused");
    let (refusal, _) = Refusal::from_emit_error(&error);
    assert_eq!(refusal.category, "not_yet");
    assert_eq!(refusal.issue, "go_standalone_import_unsupported");

    package.entry = Some("missing.fab".into());
    let error = emit_package_plan_units(&package, Vec::new()).expect_err("missing entry");
    let (refusal, _) = Refusal::from_emit_error(&error);
    assert_eq!(refusal.category, "hir_codec");
}
