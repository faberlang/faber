//! Device-runtime adapter for `faber test`: CPU device session setup and JIT unit execution.
//!
//! Shared CLI validation, discovery, selection, execution, reporting, and package orchestration
//! live in `crate::test_command`, `crate::test_discovery`, `crate::test_selection`,
//! `crate::test_execution`, and `crate::test_report`. This module supplies [`DeviceTestBackend`]
//! and [`DeviceUnitJitSession`] for `CaseDeviceSession::Cpu` and `CaseDeviceSession::Absent`.

use crate::cli_surface::TestArgs;
use crate::device_cli::clif_device::{CaseDeviceSession, UnitJitPlan};
use crate::package;
#[cfg(test)]
use crate::test_command::PackageAnalysisFailure;
use crate::test_command::TestBackend;
#[cfg(test)]
use crate::test_discovery::effective_test_scope;
use crate::test_execution::{
    UnitFailure, UnitJitSession, resolve_parallel_cpu_workers,
    run_package_test_unit_with_options as run_shared_package_test_unit,
};
use crate::test_report::RunMetadata;
#[cfg(test)]
use crate::test_report::result_key;
use crate::test_selection::TestRunOptions;
#[cfg(test)]
use crate::test_selection::case_matches_options;
use proba::ProbaReport;
#[cfg(test)]
use proba::{CaseOutcome, CaseResult, inventory_cases};
use radix::module::driver::Config;
#[cfg(test)]
use radix::module::driver::Session;
use radix::program::mir::DeviceSelection;
#[cfg(test)]
use radix::program::test_source_filter::TestSourceFilter;
use std::path::Path;

/// Device-runtime pre-fork JIT session adapter over `device_cli::clif_device::UnitJitPlan`.
struct DeviceUnitJitSession<'v, 'mir, 'i, 's, 'sa, 'sm> {
    plan: UnitJitPlan,
    validated: &'v radix::module::mir::ValidatedMir<'mir>,
    interner: &'i radix::module::lexer::Interner,
    session: &'s CaseDeviceSession<'sa, 'sm>,
}

impl<'v, 'mir, 'i, 's, 'sa, 'sm> DeviceUnitJitSession<'v, 'mir, 'i, 's, 'sa, 'sm> {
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

impl UnitJitSession for DeviceUnitJitSession<'_, '_, '_, '_, '_, '_> {
    fn run_case(&self, function: radix::module::mir::MirFunctionId) -> std::convert::Infallible {
        self.plan
            .run_test_case(self.validated, self.interner, function, self.session)
    }

    unsafe fn free_memory(self) {
        // SAFETY: caller guarantees every forked child has exited and been reaped.
        unsafe { self.plan.free_memory() };
    }
}

/// CPU device-session policy kept on the device adapter rather than shared `TestRunOptions`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DeviceSessionOptions {
    /// Dispatch kernels through a CPU device session; enabled by `--device cpu`. Without it a case
    /// that reaches a kernel is refused by name.
    cpu_session: bool,
    /// CPU device worker count: CLI `--threads` overrides manifest `[device] threads`.
    /// `None` delegates to the runtime default; only the CPU session consumes this value.
    cpu_workers: Option<std::num::NonZeroU32>,
    /// CPU device logical partition count: CLI `--partitions`; `None` defaults to 1.
    cpu_partitions: Option<std::num::NonZeroU32>,
}

#[cfg(test)]
impl DeviceSessionOptions {
    /// Construct an explicit CPU device-session configuration for crate-local tests.
    pub(crate) fn cpu(workers: Option<std::num::NonZeroU32>) -> Self {
        Self {
            cpu_session: true,
            cpu_workers: workers,
            cpu_partitions: None,
        }
    }
}

/// In-tree device-runtime backend adapter (`CaseDeviceSession::Cpu` when enabled, else `Absent`).
struct DeviceTestBackend;

impl TestBackend for DeviceTestBackend {
    type DeviceSession = DeviceSessionOptions;

    fn resolve_device_session(
        &self,
        selection: DeviceSelection,
        cpu_workers: Option<std::num::NonZeroU32>,
        cpu_partitions: Option<std::num::NonZeroU32>,
        jobs: usize,
        available_cpus: usize,
    ) -> Self::DeviceSession {
        let cpu_workers = if selection == DeviceSelection::Cpu {
            resolve_parallel_cpu_workers(cpu_workers, jobs, available_cpus)
        } else {
            cpu_workers
        };
        DeviceSessionOptions {
            cpu_session: selection == DeviceSelection::Cpu,
            cpu_workers,
            cpu_partitions,
        }
    }

    fn run_package_test_unit(
        &self,
        config: &Config,
        input: &Path,
        analyzed: &radix::program::analyze::AnalyzedProgram,
        unit_path: &Path,
        options: &TestRunOptions,
        device: Self::DeviceSession,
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
                if device.cpu_session {
                    crate::device_cli::cpu_proba::with_linked_test_package_lowered_mir(
                        package,
                        scope,
                        config,
                        |lowered, function_ids| {
                            let session = CaseDeviceSession::Cpu {
                                input,
                                lowered,
                                workers: device.cpu_workers,
                                deterministic_kernels: config.deterministic_kernels,
                                providers_none: config.providers_none,
                                partitions: device
                                    .cpu_partitions
                                    .unwrap_or(std::num::NonZeroU32::MIN),
                            };
                            runner.run_with_session(
                                &lowered.validated,
                                function_ids,
                                |interner, plan_runner| {
                                    let jit = DeviceUnitJitSession::prepare(
                                        &lowered.validated,
                                        interner,
                                        &session,
                                        plan_runner.planned_runs(),
                                    );
                                    plan_runner.run(jit)
                                },
                            )
                        },
                    )
                } else {
                    package::mir::with_linked_test_package_mir(
                        package,
                        scope,
                        config,
                        |validated, function_ids| {
                            let session = CaseDeviceSession::Absent;
                            runner.run_with_session(
                                validated,
                                function_ids,
                                |interner, plan_runner| {
                                    let jit = DeviceUnitJitSession::prepare(
                                        validated,
                                        interner,
                                        &session,
                                        plan_runner.planned_runs(),
                                    );
                                    plan_runner.run(jit)
                                },
                            )
                        },
                    )
                }
            },
        )
    }

    #[cfg(test)]
    fn run_lowered_source_cases(
        &self,
        session: &Session,
        name: &str,
        lowered: &radix::module::mir::LoweredMirUnit<'_>,
        interner: &radix::module::lexer::Interner,
        cases: &[proba::TestCase],
        options: &TestRunOptions,
        device: Self::DeviceSession,
        include_ignored: bool,
        metadata: &mut RunMetadata,
    ) -> ProbaReport {
        let validated = &lowered.validated;
        let device_session = if device.cpu_session {
            CaseDeviceSession::Cpu {
                input: Path::new(name),
                lowered,
                workers: device.cpu_workers,
                deterministic_kernels: session.config.deterministic_kernels,
                providers_none: session.config.providers_none,
                partitions: device.cpu_partitions.unwrap_or(std::num::NonZeroU32::MIN),
            }
        } else {
            CaseDeviceSession::Absent
        };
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
            |planned_runs| {
                DeviceUnitJitSession::prepare(validated, interner, &device_session, planned_runs)
            },
            metadata,
        )
    }
}

/// Resolve CLI policy, discover/select cases, execute or list them, then terminate the process.
///
/// The command passes clap-validated arguments, notably a positive default timeout when present.
/// All shared validation, discovery, reporting, and exit-status handling live in `test_command`.
pub fn cmd_test(args: &TestArgs) {
    crate::test_command::run_test_command(args, &DeviceTestBackend);
}

/// List or execute one standalone `--no-package` file through the device-runtime backend.
#[cfg(test)]
pub(super) fn run_no_package_file_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    device: DeviceSessionOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), PackageAnalysisFailure> {
    crate::test_command::run_no_package_file_with_options(
        config,
        input,
        options,
        device,
        include_ignored,
        focused,
        &DeviceTestBackend,
    )
}

/// Analyze and run an in-memory source document through the device-runtime backend.
#[cfg(test)]
pub(super) fn run_source_with_options(
    session: &Session,
    name: &str,
    source: &str,
    options: &TestRunOptions,
    device: DeviceSessionOptions,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, RunMetadata), crate::test_command::SourceRunError> {
    crate::test_command::run_source_with_options(
        session,
        name,
        source,
        options,
        device,
        include_ignored,
        focused,
        &DeviceTestBackend,
    )
}

/// Analyze the package once, establish package-wide focus, then list or run its test units.
#[cfg(test)]
pub(crate) fn run_package_with_options(
    config: &Config,
    input: &Path,
    options: &TestRunOptions,
    device: DeviceSessionOptions,
    proba_filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
) -> Result<(ProbaReport, bool, RunMetadata), PackageAnalysisFailure> {
    crate::test_command::run_package_with_options(
        config,
        input,
        options,
        device,
        proba_filter,
        include_ignored,
        focused,
        &DeviceTestBackend,
    )
}

#[cfg(test)]
use crate::test_command::SourceRunError;

#[cfg(test)]
#[path = "test_device_selection_test.rs"]
mod test_device_selection_tests;

#[cfg(test)]
#[path = "test_cmd_scope_list_test.rs"]
mod test_cmd_scope_list_tests;
