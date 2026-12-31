//! Edge dispatch for `faber test`: IR cache hook installation, phase accounting, and host-only
//! plugin forwarding.
//!
//! Shared CLI validation, discovery, selection, execution, reporting, and package orchestration
//! live in `crate::test_command`, `crate::test_discovery`, `crate::test_selection`,
//! `crate::test_execution`, and `crate::test_report`. When `device-runtime` is enabled, this
//! entry point delegates directly to `faber_cli::device_cli::test_cmd::cmd_test`; otherwise it
//! executes through [`HostTestBackend`] (`CaseDeviceSession::Absent`) and forwards explicit CPU
//! requests to the external `faber-device-cpu` plugin.

use crate::cli::TestArgs;
#[cfg(any(not(feature = "device-runtime"), test))]
pub(crate) use crate::test_command::partition_selection_refusal;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use crate::test_command::{PackageAnalysisFailure, TestBackend};
#[cfg(test)]
use crate::test_command::{
    SourceRunError, default_test_jobs_for_cpus, device_selection_refusal, empty_run_detail,
    empty_run_exit_code, render_package_analysis_diagnostics,
};
#[cfg(test)]
use crate::test_discovery::{list_report, unmatched_include_filter};
#[cfg(test)]
use crate::test_execution::resolve_parallel_cpu_workers;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use crate::test_execution::{
    UnitFailure, UnitJitSession, run_package_test_unit_with_options as run_shared_package_test_unit,
};
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use crate::test_report::RunMetadata;
#[cfg(test)]
use crate::test_report::{blocking_gap, json_report_value, result_is_failure};
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
pub(super) use crate::test_selection::TestRunOptions;
#[cfg(test)]
use crate::test_selection::{case_matches_options, case_query_matches};
#[cfg(feature = "hir-fhir")]
use faber_cli::exit_status;
#[cfg(any(
    feature = "hir-fhir",
    not(feature = "device-runtime"),
    test,
    feature = "test-support"
))]
use faber_cli::package;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use faber_cli::package::{CaseDeviceSession, UnitJitPlan};
#[cfg(test)]
use proba::CaseResult;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use proba::ProbaReport;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use radix::module::driver::Config;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use radix::program::mir::DeviceSelection;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use radix::program::test_source_filter::TestSourceFilter;
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
use std::path::Path;

/// Host-only pre-fork JIT session adapter over `package::UnitJitPlan`.
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
#[allow(dead_code)]
struct HostUnitJitSession<'v, 'mir, 'i, 's, 'sa, 'sm> {
    plan: UnitJitPlan,
    validated: &'v radix::module::mir::ValidatedMir<'mir>,
    interner: &'i radix::module::lexer::Interner,
    session: &'s CaseDeviceSession<'sa, 'sm>,
}

#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
#[allow(dead_code)]
impl<'v, 'mir, 'i, 's, 'sa, 'sm> HostUnitJitSession<'v, 'mir, 'i, 's, 'sa, 'sm> {
    fn prepare(
        validated: &'v radix::module::mir::ValidatedMir<'mir>,
        interner: &'i radix::module::lexer::Interner,
        session: &'s CaseDeviceSession<'sa, 'sm>,
        planned_runs: &[(radix::module::mir::MirFunctionId, usize)],
    ) -> Self {
        Self {
            plan: UnitJitPlan::prepare(validated, interner, session, planned_runs),
            validated,
            interner,
            session,
        }
    }
}

#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
impl UnitJitSession for HostUnitJitSession<'_, '_, '_, '_, '_, '_> {
    fn run_case(&self, function: radix::module::mir::MirFunctionId) -> std::convert::Infallible {
        self.plan
            .run_test_case(self.validated, self.interner, function, self.session)
    }

    unsafe fn free_memory(self) {
        // SAFETY: caller guarantees every forked child has exited and been reaped.
        unsafe { self.plan.free_memory() };
    }
}

/// Host-only backend adapter supplying plugin forwarding and `CaseDeviceSession::Absent`.
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
#[allow(dead_code)]
struct HostTestBackend;

#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
impl TestBackend for HostTestBackend {
    type DeviceSession = ();

    fn maybe_forward_device_plugin(&self, args: &TestArgs, input_path: &Path) {
        if crate::test_command::is_explicit_cpu_request(args, input_path) {
            super::device_plugin::forward_to_device_plugin(
                Some("cpu"),
                &super::device_plugin::raw_cli_args(),
            );
        }
    }

    fn resolve_device_session(
        &self,
        _selection: DeviceSelection,
        _cpu_workers: Option<std::num::NonZeroU32>,
        _cpu_partitions: Option<std::num::NonZeroU32>,
        _jobs: usize,
        _available_cpus: usize,
    ) -> Self::DeviceSession {
    }

    fn run_package_test_unit(
        &self,
        config: &Config,
        _input: &Path,
        analyzed: &radix::program::analyze::AnalyzedProgram,
        unit_path: &Path,
        options: &TestRunOptions,
        _device: Self::DeviceSession,
        include_ignored: bool,
        focused: bool,
        metadata: &mut RunMetadata,
    ) -> Result<ProbaReport, UnitFailure> {
        run_shared_package_test_unit(
            analyzed,
            unit_path,
            options,
            include_ignored,
            focused,
            metadata,
            |package, scope, runner| {
                package::mir::with_linked_test_package_mir(
                    package,
                    scope,
                    config,
                    |validated, function_ids| {
                        let session = CaseDeviceSession::Absent;
                        runner.run_with_session(validated, function_ids, |interner, plan_runner| {
                            let jit = HostUnitJitSession::prepare(
                                validated,
                                interner,
                                &session,
                                plan_runner.planned_runs(),
                            );
                            plan_runner.run(jit)
                        })
                    },
                )
            },
        )
    }

    fn run_lowered_source_cases(
        &self,
        _session: &radix::module::driver::Session,
        name: &str,
        lowered: &radix::module::mir::LoweredMirUnit<'_>,
        interner: &radix::module::lexer::Interner,
        cases: &[proba::TestCase],
        options: &TestRunOptions,
        _device: Self::DeviceSession,
        include_ignored: bool,
        metadata: &mut RunMetadata,
    ) -> ProbaReport {
        let validated = &lowered.validated;
        let session = CaseDeviceSession::Absent;
        // Single-module MIR keeps each function's original source definition.
        crate::test_execution::run_unit_cases_with_shared_jit(
            Path::new(name),
            cases,
            options,
            include_ignored,
            |case| {
                validated
                    .program()
                    .functions
                    .iter()
                    .find(|function| function.source == Some(case.def_id))
                    .map(|function| function.id)
            },
            |planned_runs| HostUnitJitSession::prepare(validated, interner, &session, planned_runs),
            metadata,
        )
    }
}

/// Resolve CLI policy, discover/select cases, execute or list them, then terminate the process.
///
/// Installs the package IR cache preflight hook and CLI phase accounting once per invocation,
/// then dispatches to the in-tree device-runtime adapter or the host-only backend.
pub(super) fn cmd_test(
    args: &TestArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    #[cfg(feature = "hir-fhir")]
    install_test_ir_cache(args, ir_cache_mode);
    #[cfg(feature = "device-runtime")]
    {
        crate::device_hook::run_cmd_test(args);
    }
    #[cfg(not(feature = "device-runtime"))]
    {
        cmd_test_host_only(args);
    }
}

#[cfg(feature = "hir-fhir")]
fn install_test_ir_cache(
    args: &TestArgs,
    ir_cache_mode: Option<radix::program::ir_cache::CacheControlMode>,
) {
    let input_path = package::absolutize_path(&args.path);
    let Some(cache_mode) = super::test_ir_cache::test_cache_mode(ir_cache_mode, args, &input_path)
    else {
        return;
    };
    super::phase_counts::begin_from_env("test", "clif");
    super::phase_counts::set_package_mode(true);
    super::phase_counts::set_ir_cache_enabled(true);
    exit_status::set_before_exit_hook(super::phase_counts::finish_if_active);
    package::set_test_preflight_hook(move |config, input, proba_filter, analyze| {
        if cache_mode == radix::program::ir_cache::CacheControlMode::Bypass {
            super::phase_counts::record_ir_cache_miss("bypassed");
            return super::phase_counts::measure_preflight(analyze);
        }
        super::test_ir_cache::run_test_package_preflight_cached(
            config,
            input,
            proba_filter,
            analyze,
        )
    });
}

#[cfg(not(feature = "device-runtime"))]
fn cmd_test_host_only(args: &TestArgs) {
    crate::test_command::run_test_command(args, &HostTestBackend);
}

/// List or execute one standalone `--no-package` file through the host-only backend.
#[cfg(test)]
pub(super) fn run_no_package_file_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), PackageAnalysisFailure> {
    crate::test_command::run_no_package_file_with_options(
        config,
        input,
        options,
        (),
        include_ignored,
        focused,
        &HostTestBackend,
    )
}

/// Analyze and run an in-memory source document through the host-only backend.
#[cfg(test)]
pub(super) fn run_source_with_options(
    session: &radix::module::driver::Session,
    name: &str,
    source: &str,
    options: &TestRunOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), SourceRunError> {
    crate::test_command::run_source_with_options(
        session,
        name,
        source,
        options,
        (),
        include_ignored,
        focused,
        &HostTestBackend,
    )
}

/// Analyze and run a package through the host-only backend.
#[cfg(any(not(feature = "device-runtime"), test, feature = "test-support"))]
#[doc(hidden)]
pub fn run_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    crate::test_command::run_package_with_options(
        config,
        input,
        options,
        (),
        proba_filter,
        include_ignored,
        focused,
        &HostTestBackend,
    )
}

#[cfg(test)]
#[path = "test_test.rs"]
mod tests;

#[cfg(test)]
#[path = "test_selection_test.rs"]
mod test_selection_tests;
