//! Public case execution through analysis, MIR lowering, and the host tensor bridge.

use super::*;
use proba::{CaseRunOptions, TestSelection, run_proba_cases};
use std::path::Path;

#[test]
fn host_tensor_case_runs_without_device_runtime() {
    let fixture = include_str!("../../../../corpus/reference/case/tensor/host-tensor-test.fab");
    let source = fixture.split_once("+++ faber test\n").unwrap().1;
    let la_pack = super::super::embedded_locale::load_embedded_locale_pack("la")
        .expect("load embedded la locale pack");
    let session = radix::module::driver::Session::new(
        radix::module::driver::Config::default().with_locale_pack(la_pack),
    );
    let mut unit =
        radix::program::analyze_prepared_program_name(&session, "host-tensor.fab", source)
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
    let mut executor = super::super::clif_cases::JitCaseExecutor::new(
        |case| {
            validated
                .program()
                .functions
                .iter()
                .find(|f| f.source == Some(case.def_id))
                .map(|f| f.id)
        },
        |function| run_test_case(validated, interner, function, &CaseDeviceSession::Absent),
    );
    let report = run_proba_cases(
        Path::new("host-tensor.fab"),
        &cases,
        &CaseRunOptions {
            selection: &TestSelection::default(),
            harness_filter: None,
            exact: false,
            include_ignored: false,
            default_timeout_secs: None,
        },
        &mut executor,
    );
    assert_eq!(report.passed(), 1, "{report:?}");
    assert_eq!(report.failed(), 0, "{report:?}");
}
