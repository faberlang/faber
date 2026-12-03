use super::*;
use radix::module::diagnostics::{DiagnosticId, Severity};

fn arg<'a>(diagnostic: &'a Diagnostic, name: &str) -> Option<&'a str> {
    diagnostic
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn one_line_keeps_the_first_line_and_drops_the_generic_envelopes() {
    assert_eq!(
        one_line(
            "code generation failed: clif target declines: optional parameter omission\nsecond line"
        ),
        "optional parameter omission"
    );
    assert_eq!(one_line("  spaced \t out   words \n"), "spaced out words");
    assert_eq!(one_line(""), "");
}

#[test]
fn one_line_cuts_a_long_decline_with_an_ellipsis() {
    let long = "x".repeat(MAX_DETAIL_CHARS + 50);
    let cut = one_line(&long);
    assert_eq!(cut.chars().count(), MAX_DETAIL_CHARS + 3);
    assert!(cut.ends_with("..."));
}

#[test]
fn every_host_fallback_has_a_distinct_one_line_detail() {
    let reasons = [
        HostFallback::NoJitInBuild,
        HostFallback::Stats,
        HostFallback::ShuffleSeed,
        HostFallback::Archive,
        HostFallback::CliEntry,
        HostFallback::FileImports,
        HostFallback::Cluster,
        HostFallback::NoDeviceRuntime,
        HostFallback::JitDeclined("runtime call X\nmore".to_owned()),
        HostFallback::KernelHostDeclined("provider call Y".to_owned()),
        HostFallback::Unrequested,
        HostFallback::Script,
        HostFallback::FmirImage,
    ];
    let details: Vec<String> = reasons.iter().map(HostFallback::detail).collect();
    for detail in &details {
        assert!(!detail.is_empty() && !detail.contains('\n'), "{detail:?}");
    }
    let distinct: std::collections::BTreeSet<_> = details.iter().collect();
    assert_eq!(distinct.len(), details.len());
    assert!(details[8].ends_with("runtime call X"));
}

#[test]
fn every_host_route_to_the_interpreter_is_refused_with_reference_guidance() {
    for reason in [
        HostFallback::NoJitInBuild,
        HostFallback::Stats,
        HostFallback::ShuffleSeed,
        HostFallback::Archive,
        HostFallback::CliEntry,
        HostFallback::FileImports,
        HostFallback::Cluster,
        HostFallback::NoDeviceRuntime,
        HostFallback::JitDeclined("optional parameter omission".to_owned()),
        HostFallback::KernelHostDeclined("unsupported host call".to_owned()),
        HostFallback::Unrequested,
        HostFallback::Script,
        HostFallback::FmirImage,
    ] {
        let refusal = host_interpreter_diagnostic(&reason);
        assert_eq!(refusal.severity, Severity::Error);
        assert_eq!(refusal.diagnostic_id, Some(DiagnosticId::EngineRefused));
        assert_eq!(arg(&refusal, "detail"), Some(reason.detail().as_str()));
        // Reference guidance is the renderer's contract; code, issue and detail identify
        // this refusal independently of the diagnostic wording.
        assert_eq!(
            exit_status::status_for_run_diagnostic(&refusal),
            exit_status::UNAVAILABLE
        );
    }
}

#[test]
fn host_interpreter_guidance_matches_build_features() {
    let expected = if cfg!(feature = "interpreter") {
        "pass `--device interpreter` to run on the interpreter"
    } else {
        "this faber build has no interpreter; rebuild with feature `interpreter`"
    };
    assert_eq!(host_interpreter_guidance(), expected);
}

#[test]
fn a_declined_lane_kernel_is_refused_naming_the_kernel_and_the_decline() {
    let lane = lane_interpreter_diagnostic("step", "kernel body runtime call");
    assert_eq!(lane.severity, Severity::Error);
    assert_eq!(lane.diagnostic_id, Some(DiagnosticId::EngineRefused002));
    assert_eq!(arg(&lane, "kernel"), Some("step"));
    assert_eq!(arg(&lane, "detail"), Some("kernel body runtime call"));
    assert_eq!(
        exit_status::status_for_run_diagnostic(&lane),
        exit_status::UNAVAILABLE
    );
}

#[test]
fn rendered_host_refusals_use_build_guidance_in_every_locale() {
    for locale in ["en", "la", "fr"] {
        let pack = crate::package::embedded_conversion_locale_pack(locale).expect("locale");
        for reason in [
            HostFallback::JitDeclined("external definition call".to_owned()),
            HostFallback::KernelHostDeclined("tensor display".to_owned()),
        ] {
            let rendered = render_with_pack(&host_interpreter_diagnostic(&reason), &pack)
                .expect("rendered refusal");
            assert!(rendered.contains(&reason.detail()), "{locale}: {rendered}");
            assert!(
                rendered.contains(host_interpreter_guidance()),
                "{locale}: {rendered}"
            );
            if !cfg!(feature = "interpreter") {
                assert!(
                    !rendered.contains("--device interpreter"),
                    "{locale}: {rendered}"
                );
            }
        }
    }
}

#[test]
fn missing_host_template_falls_back_and_lane_help_is_unchanged() {
    let mut pack = crate::package::embedded_conversion_locale_pack("en").expect("locale");
    pack.diagnostics.remove("E0051");
    let host = host_interpreter_diagnostic(&HostFallback::JitDeclined("invalid MIR".into()));
    assert!(render_with_pack(&host, &pack).is_none());
    let lane = lane_interpreter_diagnostic("step", "unsupported");
    assert_eq!(
        render_with_pack(&lane, &pack),
        radix::module::diagnostics::render_plain_with_pack(&lane, &pack).ok()
    );
}
