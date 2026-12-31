//! Panic isolation of the parent-side `faber test` routing pre-pass.

use super::*;

/// A classifier that panics the way a routing-analysis bug would inside the pre-pass.
fn panicking_classifier(
    _validated: &radix_mir::ValidatedMir<'_>,
    _interner: &radix::module::lexer::Interner,
    _cpu_declares_kernels: bool,
    _function: MirFunctionId,
) -> Option<CaseRouteBucket> {
    panic!("route pre-pass panic");
}

#[test]
fn a_panicking_route_classification_excludes_the_case_not_the_run() {
    let source = "probandum \"suite\" {\n    proba \"ok\" {\n        adfirma 1 ≡ 1\n    }\n}\n";
    let session = radix::module::driver::Session::new(
        radix::module::driver::Config::default().with_latin_locale(),
    );
    let mut unit =
        radix::program::analyze_prepared_program_name(&session, "plain-case.fab", source)
            .expect("analyze case");
    let cases = proba::inventory_cases(&unit.hir, &unit.interner);
    assert_eq!(cases.len(), 1);
    radix::module::mir::prepare_mir_lowering_interner(&mut unit.interner);
    let lowered = radix::module::mir::lower_analyzed_unit(
        unit.application_view(),
        radix::module::mir::MirLoweringOptions::default(),
    )
    .expect("lower case");
    let validated = &lowered.validated;
    let interner = validated.validation().interner.as_interner().unwrap();
    let function = validated
        .program()
        .functions
        .iter()
        .find(|f| f.source == Some(cases[0].def_id))
        .map(|f| f.id)
        .expect("case function");
    let cases_with_attempts = [(function, 2)];

    // The panicking classification must exclude the case (no shared bundle, per-child fallback)
    // rather than unwind out of the pre-pass and abort the whole `faber test` run.
    let excluded = UnitJitPlan::prepare_with(
        validated,
        interner,
        &CaseDeviceSession::Absent,
        &cases_with_attempts,
        panicking_classifier,
    );
    assert!(
        excluded.plain_host.is_none()
            && excluded.host_tensors.is_none()
            && excluded.cpu_session.is_none(),
        "the panicking case is excluded from every shared bundle"
    );

    // Control: the production classifier routes the same case into the plain host bundle.
    let control = UnitJitPlan::prepare(
        validated,
        interner,
        &CaseDeviceSession::Absent,
        &cases_with_attempts,
    );
    assert!(
        control.plain_host.is_some(),
        "the same case without a panic shares the plain host bundle"
    );
    // SAFETY: no forked child ever used this plan.
    unsafe { control.free_memory() };
}
