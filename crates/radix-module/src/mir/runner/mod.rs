//! Analyze/lower orchestration for in-process execution, plus runner API re-exports.
//!
//! `radix-mir-runner` owns frames, values, intrinsic execution, hosts, and runtime failures.
//! This adapter owns `run_source` and the analyzed-unit routes: prepare import contracts when
//! starting from source, enforce interpreter target contracts, prepare optional backward-device
//! data, lower to validated MIR, apply that data, then execute the explicit entry. There is no
//! emitted target code or external compiler step between lowering and interpretation.
//!
//! An analyzed input must retain its coherent HIR, resolver, arenas, and semantic side tables.
//! Lowering builds owned MIR state; with the `device` feature, backward preparation/application
//! can also mutate the analyzed carrier. Invoked device-form kernels are refused by these routes;
//! explicit host lowering selects sequential execution, not GPU dispatch or parallel equivalence.
//! Successful analysis/lowering does not imply an explicit entry exists: the runner checks for
//! its interner and named entry before creating the entry frame.
//!
//! Front-end/contract failures are diagnostics on the source route; analyzed routes translate
//! contract failures into structured runner errors. Lowering and backward-preparation failures
//! become internal runner errors using their span/message; their original issue is not retained.
//! The MIR entry starts only after preparation succeeds; runtime failure does not undo host
//! effects. Source preparation can read package/import/locale data, use session caches, and
//! evaluate build-time constants during analysis. Only a normal signed-integer return carrier
//! invokes `Host::exit`; other carriers are discarded. Execution can perform I/O or launch
//! processes through the chosen host/routes. These APIs neither catch host panics nor install
//! step budgets/deadlines. Use re-exported bounded function APIs when limits are needed; those
//! limits do not preempt arbitrary host work. Use the module driver for analysis without entry
//! execution.

/// Runtime execution, classification, host, value, and statistics APIs owned by `radix-mir-runner`.
///
/// Execution entry points borrow validated MIR, not analyzed source. Structural classification
/// is distinct from `classify_run_tier`, which performs a bounded behavioral probe. State-reset
/// and shuffle-configuration helpers retain their original scope and effects.
pub use radix_mir_runner::{
    BufferHost, Host, RUNNER_KERNEL_REFUSED_ISSUE, RunnerDispatchStatus, RunnerError, RunnerKernelPolicy,
    RunnerRunOutcome, RunnerStats, StdioHost, Value, classify_run_tier, classify_runner_lowerability,
    configure_shuffle_seed, reset_execution_state, run_entry, run_entry_with_kernel_policy,
    run_entry_with_process_exit, run_entry_with_stats, run_entry_with_stats_and_kernel_policy, run_function,
    run_function_with_kernel_policy, run_function_with_limits, run_function_with_limits_and_kernel_policy,
    run_function_with_stats_and_limits, run_function_with_stats_and_limits_and_kernel_policy,
    run_function_with_step_budget, runner_dispatch_status, serve_route,
};

#[cfg(test)]
#[path = "ad_close_test.rs"]
mod ad_close_tests;

#[cfg(test)]
#[path = "air_backward_run_test.rs"]
mod air_backward_run_tests;

#[cfg(test)]
#[path = "ad_serve_test.rs"]
mod ad_serve_tests;

#[cfg(test)]
#[path = "itera_inf_test.rs"]
mod itera_inf_tests;

#[cfg(test)]
#[path = "entry_exit_test.rs"]
mod entry_exit_tests;

#[cfg(test)]
#[path = "route_serve_test.rs"]
mod route_serve_tests;

#[cfg(test)]
#[path = "sermo_fault_test.rs"]
mod sermo_fault_tests;

#[cfg(test)]
#[path = "http_route_test.rs"]
mod http_route_tests;

#[cfg(test)]
#[path = "range_step_test.rs"]
mod range_step_tests;

#[cfg(test)]
#[path = "sink_into_test.rs"]
mod sink_into_tests;

#[cfg(test)]
#[path = "creo_hook_test.rs"]
mod creo_hook_tests;

#[cfg(test)]
#[path = "call_depth_test.rs"]
mod call_depth_tests;

#[cfg(test)]
#[path = "display_tokens_run_test.rs"]
mod display_tokens_run_tests;

#[cfg(test)]
#[path = "kernel_ban_test.rs"]
mod kernel_ban_tests;

#[cfg(test)]
#[path = "lazy_cursor_test.rs"]
mod lazy_cursor_tests;

#[cfg(test)]
#[path = "lege_read_test.rs"]
mod lege_read_tests;

#[cfg(test)]
#[path = "vector_matrix_test.rs"]
mod vector_matrix_tests;

#[cfg(test)]
#[path = "option_chain_call_test.rs"]
mod option_chain_call_tests;

#[cfg(test)]
#[path = "rounding_conversio_run_test.rs"]
mod rounding_conversio_run_tests;

#[cfg(test)]
#[path = "collection_lowering_decision_test.rs"]
mod collection_lowering_decision_tests;

#[cfg(test)]
#[path = "contract_environment_test.rs"]
mod contract_environment_tests;

use crate::diagnostics::Diagnostic;
use crate::driver::{AnalyzedModule, Session};
use crate::mir::{KernelLowering, lower_analyzed_unit};
use crate::program::analyze_prepared_program_name;

/// Failure transport for source execution, before caller-owned diagnostic rendering.
///
/// These entry points use `Frontend` for preparation/analysis/target admission and `Stepper`
/// for MIR preparation or execution. `Mir` remains a carrier for callers reporting raw lowerer
/// failures; no function in this module constructs it. Vectors preserve their producer's order.
#[derive(Debug)]
pub enum RunSourceError {
    /// Source preparation, semantic analysis, or source-route execution-target rejection.
    /// Diagnostics retain available file/span context; no interpretation has begun.
    Frontend(Vec<Diagnostic>),
    /// Raw lowering failures supplied by a caller; not produced by this module's run functions.
    Mir(Vec<crate::mir::MirError>),
    /// Contract rejection on an analyzed route, preparation/lowering failure, or runtime error.
    /// Runtime failures can follow externally visible effects; this is not a rollback guarantee.
    Stepper(Vec<RunnerError>),
}

/// Prepare, analyze, lower, and interpret `source` under the session's kernel-lowering policy.
///
/// `name` supplies diagnostic context and, if it names an existing file, program-contract/import
/// discovery context; `source` is still the supplied source text. A non-file name uses an empty
/// import contract rather than discovering imports relative to the working directory. Preparation
/// may read package, import, embed, and locale data, populate session caches, and evaluate build-time
/// constants. The session's target does not replace the explicit interpreter execution-target gate.
/// Defaults refuse invoked device-form kernels; host lowering uses sequential host kernels instead.
///
/// Normal completion without a signed-integer return carrier yields `Ok(())`, not the entry's value.
/// A normal `Value::Int` return invokes nonreturning `host.exit`, truncating its `i64` value to `i32`.
/// Execution has no step budget or deadline and may perform host effects; they are not undone on
/// failure. A returned runner error bypasses normal return-to-exit translation.
///
/// # Errors
/// Returns `RunSourceError::Frontend` for preparation/analysis or the initial contract gate,
/// with source context attached to that gate's diagnostic. Returns `RunSourceError::Stepper`
/// for analyzed-route preparation/lowering/execution failures; never returns the `Mir` variant.
/// The initial contract diagnostic uses its body-relative span against raw `source` without
/// compensating for a frontmatter prefix.
///
/// # Panics
/// Host panics propagate. In particular, `BufferHost` implements exit/abort by panicking, so
/// a normal signed-integer entry return does not become `Ok(())` with that host.
pub fn run_source<H: Host + ?Sized>(
    session: &Session,
    name: &str,
    source: &str,
    host: &mut H,
) -> Result<(), RunSourceError> {
    let mut analysis = analyze_prepared_program_name(session, name, source).map_err(RunSourceError::Frontend)?;
    // Keep this first gate on the source route so the refusal remains a diagnostic, rather than
    // a runner error. The analyzed route repeats admission for callers bypassing preparation.
    crate::driver::require_contract_execution_target(&analysis, crate::codegen::Target::MirStepper).map_err(
        |diagnostic| {
            let diagnostic = *diagnostic;
            let diagnostic = match diagnostic.span {
                Some(span) => diagnostic.with_source_context(name, source, span),
                None => diagnostic.with_file(name),
            };
            RunSourceError::Frontend(vec![diagnostic])
        },
    )?;
    run_analyzed_with_kernel_lowering(&mut analysis, session.config.kernel_lowering, host)
        .map_err(RunSourceError::Stepper)
}

/// Execute an already-analyzed unit with device-form kernels refused.
///
/// Delegates to `run_analyzed_with_kernel_lowering` with `KernelLowering::Device`, regardless
/// of the session originally used for analysis. The analyzed arenas and side tables must be
/// coherent: this wrapper does not rerun semantic analysis or repair edited public fields.
/// Preparation can mutate `unit`; execution is unbounded and can perform host effects. Normal
/// signed-integer entry returns call `host.exit`; other carriers are discarded as in `run_source`.
///
/// # Errors
/// Returns runner errors for target-contract rejection, backward preparation/application,
/// lowering/validation, or execution, including refusal of an invoked device-form kernel.
/// Lowering/preparation span and message are retained as internal runner errors, not raw MIR issues.
///
/// # Panics
/// Host panics propagate, including `BufferHost` exit/abort panics.
pub fn run_analyzed<H: Host + ?Sized>(unit: &mut AnalyzedModule, host: &mut H) -> Result<(), Vec<RunnerError>> {
    run_analyzed_with_kernel_lowering(unit, KernelLowering::Device, host)
}

/// Lower and execute a coherent analyzed unit under an explicit kernel representation policy.
///
/// `Device` keeps device-form kernels and selects `RunnerKernelPolicy::Refuse`; `Host` lowers
/// them as ordinary functions and selects `Execute` for sequential reference execution. This
/// route installs no GPU dispatcher. Under `device`, backward-bundle preparation/application
/// may mutate `unit` before execution; lowering itself uses owned arena extensions. No rollback
/// of preparation mutations or runtime host effects is promised on failure.
///
/// Executes the explicit entry with no arguments and no step budget/deadline; a declaration-only
/// module with no explicit entry is an error, not a successful no-op. Normal completion discards
/// the return carrier except `Value::Int`, which invokes nonreturning `host.exit` after truncation
/// to `i32`. The wrapper does not reset execution state or configure the shuffle seed between runs;
/// callers sharing process/runtime state must manage those separately.
///
/// # Errors
/// Returns structured runner errors for execution-target contract mismatch, backward-bundle
/// failure, unsupported/malformed lowering, invalid MIR, and runtime failures. Contract issue
/// and arguments survive translation; lowering/bundle errors are reduced to internal span/message
/// errors. Missing explicit entry/interner context is a runner setup error. Entry execution starts
/// only after preparation succeeds; source-analysis build-time evaluation is a separate effect.
///
/// # Panics
/// Host panics propagate. `BufferHost` exit/abort calls panic rather than returning an error.
pub fn run_analyzed_with_kernel_lowering<H: Host + ?Sized>(
    unit: &mut AnalyzedModule,
    kernel_lowering: KernelLowering,
    host: &mut H,
) -> Result<(), Vec<RunnerError>> {
    // An analyzed carrier can come from another output route. Enforce its contract before any
    // backward transformation or lowering rather than assuming successful analysis admitted execution.
    crate::driver::require_contract_execution_target(unit, crate::codegen::Target::MirStepper).map_err(
        |diagnostic| {
            let diagnostic = *diagnostic;
            let issue = diagnostic
                .issue()
                .unwrap_or("contract_target_mismatch")
                .to_owned();
            vec![RunnerError {
                code: diagnostic.code.unwrap_or("PKG001"),
                issue,
                span: diagnostic.span.unwrap_or_default(),
                message: diagnostic.message,
                args: diagnostic
                    .args
                    .into_iter()
                    .map(|arg| (arg.name.to_owned(), arg.value))
                    .collect(),
            }]
        },
    )?;
    let options = crate::mir::MirLoweringOptions { kernel_lowering, ..Default::default() };
    // Prepare against analyzed identities before MIR construction; apply only after the lowerer
    // has produced its validation token, so transformed output crosses validation again.
    #[cfg(feature = "device")]
    let bundle = crate::driver::prepare_air_backward_bundle(unit)
        .map_err(|error| vec![RunnerError::internal(error.span.unwrap_or_default(), error.message)])?;
    let lowered = lower_analyzed_unit(unit.application_view(), options).map_err(|errors| {
        errors
            .into_iter()
            .map(|error| RunnerError::internal(error.span, error.message))
            .collect::<Vec<_>>()
    })?;
    #[cfg(feature = "device")]
    let lowered = if let Some(bundle) = bundle {
        crate::driver::apply_air_backward_bundle(lowered, bundle, unit, false)
            .map_err(|error| vec![RunnerError::internal(error.span.unwrap_or_default(), error.message)])?
    } else {
        lowered
    };
    // Keep execution permission coupled to the representation choice: device-form kernels must
    // not accidentally execute as ordinary host functions on this no-dispatcher route.
    let policy = match kernel_lowering {
        KernelLowering::Device => RunnerKernelPolicy::Refuse,
        KernelLowering::Host => RunnerKernelPolicy::Execute,
    };
    // The entry wrapper, not lowering, enforces explicit-entry presence and translates only a
    // normal signed-integer result into host exit. Errors must bypass that exit translation.
    run_entry_with_process_exit(&lowered.validated, host, policy)
}
