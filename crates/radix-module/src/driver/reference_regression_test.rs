use crate::driver::{AnalyzeRequest, DeviceMode, analyze_source};

fn check_case(case: &str) {
    let body = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ ")
        .unwrap()
        .0;
    let locale = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = crate::driver::Session::new(
        crate::driver::Config::default()
            .with_target(crate::codegen::Target::MirClif)
            .with_resolved_locale_pack(locale),
    );
    let mut analysis = analyze_source(&session, "reference.fab", body, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("analysis: {diagnostics:?}"));
    super::prepare_mir_lowering_interner(&mut analysis);
    super::lower_mir_with_context_for_target(&mut analysis, false, DeviceMode::default())
        .unwrap_or_else(|error| panic!("MIR: {}", error.message));
}

#[test]
fn reference_family_record_variant() {
    check_case(include_str!(
        "../../../../corpus/reference/keyword/discerne/family-record-variant.fab"
    ));
}

#[test]
fn reference_filum_lockstep_head() {
    check_case(include_str!(
        "../../../../corpus/reference/keyword/itera/filum-lockstep-head.fab"
    ));
}
