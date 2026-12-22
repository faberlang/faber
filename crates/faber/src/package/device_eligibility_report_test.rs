use super::*;
use radix::module::driver::{AnalyzeRequest, Config, DeviceMode, Session, analyze_source};

const SOURCE: &str = r#"+++
locale = "en"
+++
fn leaf(f32 value) → f32 { return value * 2.0 }
fn caller(f32 value) → f32 { return leaf(value) }
fn effect(f32 value) → f32 { print value
    return value }
fn wide(signed value) → signed { return value }
fn generic<T>(f32 value) → f32 { return value }
"#;

fn analyze(mode: DeviceMode) -> AnalyzedModule {
    analyze_source(
        &Session::new(Config::default().with_device_mode(mode)),
        "report.fab",
        SOURCE,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diagnostics| panic!("report fixture: {diagnostics:?}"))
}

#[test]
fn device_eligibility_report_status_reasons_dependencies_and_mode_independence() {
    let explicit = rows(&analyze(DeviceMode::Explicit), Path::new("report.fab"));
    let eligible = rows(&analyze(DeviceMode::Eligible), Path::new("report.fab"));
    assert_eq!(
        explicit, eligible,
        "admission policy must not change proof facts"
    );
    let find = |name| {
        explicit
            .iter()
            .find(|row| row.callable.name == name)
            .expect("named row")
    };
    assert_eq!(find("leaf").status, "proven");
    assert_eq!(find("caller").dependencies, [find("leaf").callable.clone()]);
    assert_eq!(find("effect").status, "rejected");
    assert!(
        find("effect")
            .reasons
            .iter()
            .any(|reason| reason.rule == "legality"
                && reason.code.as_deref() == Some("E0678")
                && reason.issue.is_none())
    );
    assert_eq!(find("wide").status, "unproven");
    assert_eq!(find("generic").status, "conditional");
    for row in &explicit {
        let diagnostic = row.diagnostic();
        assert_eq!(
            diagnostic.diagnostic_id,
            Some(radix::module::diagnostics::DiagnosticId::DeviceEligibility)
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "function_id" && arg.value == row.callable.id.to_string())
        );
    }
}

#[test]
fn device_eligibility_report_is_deterministic_across_hash_and_reason_order() {
    let mut analysis = analyze(DeviceMode::Eligible);
    let expected = rows(&analysis, Path::new("report.fab"));
    let mut reversed: Vec<_> = analysis.kernel_eligibility.functions.drain().collect();
    reversed.reverse();
    for (id, mut proof) in reversed {
        proof.reasons.reverse();
        proof.dependencies.reverse();
        analysis.kernel_eligibility.functions.insert(id, proof);
    }
    let actual = rows(&analysis, Path::new("report.fab"));
    assert_eq!(
        serde_json::to_vec(&expected).expect("expected JSON"),
        serde_json::to_vec(&actual).expect("actual JSON")
    );
}

#[test]
fn device_eligibility_report_templates_render_english_and_latin() {
    let diagnostic = rows(&analyze(DeviceMode::Explicit), Path::new("report.fab"))
        .remove(0)
        .diagnostic();
    assert_eq!(
        diagnostic.diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceEligibility)
    );
    for locale in ["en", "la"] {
        let pack = crate::package::embedded_conversion_locale_pack(locale).expect("locale");
        let text = pack
            .render_diagnostic_text(&diagnostic)
            .expect("template placeholders")
            .expect("template");
        assert!(!text.message.is_empty());
        assert!(
            pack.diagnostics
                .contains_key(radix::module::diagnostics::DiagnosticId::DeviceEligibility.code())
        );
    }
}

#[test]
fn device_eligibility_report_preserves_legality_args_and_dependency_reason_identity() {
    use radix::module::semantic::passes::kernel_eligibility::{
        EligibilityDiagnostic, EligibilityStatus,
    };
    let mut analysis = analyze(DeviceMode::Explicit);
    let before = rows(&analysis, Path::new("report.fab"));
    let leaf = before
        .iter()
        .find(|row| row.callable.name == "leaf")
        .expect("leaf")
        .callable
        .clone();
    let caller = before
        .iter()
        .find(|row| row.callable.name == "caller")
        .expect("caller")
        .callable
        .clone();
    let proof = analysis
        .kernel_eligibility
        .functions
        .get_mut(&radix::hir::DefId(caller.id))
        .expect("caller proof");
    proof.status = EligibilityStatus::Unproven;
    proof.reasons = vec![
        EligibilityReason::Dependency(radix::hir::DefId(leaf.id)),
        EligibilityReason::UnresolvedDependency(radix::hir::DefId(999999)),
        EligibilityReason::MissingAnalysis,
        EligibilityReason::Legality(EligibilityDiagnostic {
            code: "SEM008".to_owned(),
            issue: Some("nucleum_host_call".to_owned()),
            span: radix::module::lexer::Span { start: 10, end: 20 },
            args: vec![
                ("callee".to_owned(), "leaf".to_owned()),
                ("reason".to_owned(), "host_effect".to_owned()),
            ],
        }),
    ];
    let after = rows(&analysis, Path::new("report.fab"));
    let row = after
        .iter()
        .find(|row| row.callable.id == caller.id)
        .expect("caller row");
    let dependency = row
        .reasons
        .iter()
        .find(|reason| reason.rule == "dependency")
        .expect("dependency reason");
    assert_eq!(dependency.dependency, Some(leaf));
    let unresolved = row
        .reasons
        .iter()
        .find(|reason| reason.rule == "unresolved_dependency")
        .expect("unresolved reason");
    assert_eq!(
        unresolved
            .dependency
            .as_ref()
            .expect("definition identity")
            .id,
        999999
    );
    let legality = row
        .reasons
        .iter()
        .find(|reason| reason.rule == "legality")
        .expect("legality reason");
    assert_eq!(legality.code.as_deref(), Some("SEM008"));
    assert_eq!(legality.issue.as_deref(), Some("nucleum_host_call"));
    assert_eq!(legality.args["callee"], "leaf");
    assert_eq!(legality.args["reason"], "host_effect");
    assert_eq!(legality.span, Some(Span { start: 10, end: 20 }));
}
