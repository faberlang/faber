//! Product policy and scoped MIR adapters for package compilation and execution.
//!
//! `radix::program::mir` owns package analysis, linking, arena/identity merging, lowering,
//! validation, and portable FMIR image construction. This module supplies those operations with
//! product callbacks and exposes scoped probes. Device-session admission and execution live in
//! the external `faber-device-*` runtime plugin (`device/faber-device-cli/`).
#![allow(dead_code)] // Binary and library targets exercise different package runner surfaces.

#[cfg(any(feature = "run", feature = "mir-clif"))]
mod manifest;

#[cfg(any(feature = "run", feature = "mir-clif"))]
use radix::module::diagnostics::Diagnostic;
#[cfg(any(feature = "run", feature = "mir-clif"))]
use radix::module::driver::Config;
#[cfg(feature = "run")]
use radix::program::mir::mir_diag;
#[cfg(any(feature = "run", feature = "mir-clif"))]
use std::path::Path;

/// Construct the product callbacks consumed by `radix::program::mir`.
///
/// Supplies analysis policy, execution-target resolution, library-cache configuration, manifest
/// device projection, host-only device-section stub, and this binary's package version.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn faber_mir_seams() -> radix::program::mir::MirSeams {
    radix::program::mir::MirSeams {
        analysis: super::faber_analysis_seams(),
        executed_lane_target: super::executed_lane_analysis_target,
        library_cache_for_config: super::library_cache_with_config,
        device_config_for_input: manifest::manifest_device_config,
        device_section_builder,
        toolchain_version: env!("CARGO_PKG_VERSION"),
    }
}

/// Supply no device payload in the public compiler crate; device payload assembly lives in
/// `faber-device-cli`.
#[cfg(any(feature = "run", feature = "mir-clif"))]
fn device_section_builder(
    _prepared: &radix::program::mir::PreparedPackageMir<'_>,
    _lowered: &radix::module::mir::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

/// Analyze and lower a source package for an external-target inspection callback.
///
/// # Errors
/// Returns analysis, qualification, CLI planning, linking, specialization, lowering, validation,
/// or manifest device-configuration diagnostics before invoking `run`.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

#[cfg(any(feature = "run", feature = "mir-clif"))]
pub use radix::program::mir::{
    SpaceOptAlgebraicStatus, SpaceOptCostStatus, SpaceOptDeclineCategory, SpaceOptFactorSourceKind,
    SpaceOptNumericProofStatus, SpaceOptPendingRuntimeGuard, SpaceOptPlanInspection,
    SpaceOptRouteKind,
};

/// Analyze and lower a source package for an external-target inspection callback while also
/// collecting read-only compile-time space-optimization plan inspections.
///
/// # Errors
/// Returns analysis, qualification, CLI planning, linking, specialization, lowering, validation,
/// or manifest device-configuration diagnostics before invoking `run`.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_lowered_package_mir_and_space_opt<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>, &[SpaceOptPlanInspection]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_lowered_package_mir_and_space_opt(
        config,
        input,
        &faber_mir_seams(),
        run,
    )
}

/// Inspect validated source-package MIR with external library bodies linked for interpretation.
///
/// # Errors
/// Returns preparation or target diagnostics before `run`.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_interpreted_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_interpreted_lowered_package_mir(
        config,
        input,
        &faber_mir_seams(),
        run,
    )
}

/// Inspect validated source-package MIR in native-process CLI mode with linked library bodies,
/// also lending the entry's generated `--help` text when present and the non-error diagnostics
/// retained by package analysis.
///
/// # Errors
/// Returns preparation or target diagnostics before `run`.
#[cfg(any(feature = "run", feature = "mir-clif"))]
pub fn with_native_lowered_package_mir_and_help<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>, Option<&str>, &[Diagnostic]) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_native_lowered_package_mir_and_help(
        config,
        input,
        &faber_mir_seams(),
        run,
    )
}

/// Inspect interpreted package lowering without requiring runtime CLI operand values.
///
/// # Errors
/// Returns preparation diagnostics without calling `run`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub fn with_check_lowered_package_mir<R>(
    config: &Config,
    input: &Path,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_check_lowered_package_mir(config, input, &faber_mir_seams(), run)
}

/// Inspect interpreted package lowering from an already-analyzed and already-qualified package.
///
/// # Errors
/// Returns preparation diagnostics without calling `run`.
#[cfg(feature = "run")]
#[doc(hidden)]
pub fn with_check_lowered_package_mir_qualified<R>(
    config: &Config,
    package: radix::program::analyze::AnalyzedProgram,
    analysis_library_cache: Option<radix::program::library::LibraryInterfaceCache>,
    run: impl for<'a> FnOnce(&radix::module::mir::LoweredMirUnit<'a>) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_check_lowered_package_mir_qualified(
        config,
        package,
        analysis_library_cache,
        &faber_mir_seams(),
        run,
    )
}

/// Link an analyzed package's explicit test roots and lend validated MIR plus test identities.
///
/// # Errors
/// Returns existing package errors, execution-contract mismatches, invalid root/anchor scope,
/// linking/lowering/validation failures, or missing/ambiguous requested test identities.
#[cfg(feature = "run")]
pub fn with_linked_test_package_mir<R>(
    package: radix::program::analyze::AnalyzedProgram,
    scope: &radix::program::mir::TestPackageScope,
    config: &Config,
    run: impl for<'a> FnOnce(
        &radix::module::mir::ValidatedMir<'a>,
        &radix::program::mir::TestFunctionIds,
    ) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_linked_test_package_mir(
        package,
        scope,
        config,
        &faber_mir_seams(),
        run,
    )
}

/// Link analyzed test roots and lend the full lowering result to a test consumer.
///
/// # Errors
/// Returns existing package errors, execution-contract mismatches, invalid root/anchor scope,
/// library linking, specialization, lowering, validation, or missing/ambiguous requested
/// function diagnostics.
#[cfg(feature = "run")]
#[doc(hidden)]
pub fn with_linked_test_package_lowered_mir<R>(
    package: radix::program::analyze::AnalyzedProgram,
    scope: &radix::program::mir::TestPackageScope,
    config: &Config,
    run: impl for<'a> FnOnce(
        &radix::module::mir::LoweredMirUnit<'a>,
        &radix::program::mir::TestFunctionIds,
    ) -> R,
) -> Result<R, Vec<Diagnostic>> {
    radix::program::mir::with_linked_test_package_lowered_mir(
        package,
        scope,
        config,
        &faber_mir_seams(),
        run,
    )
}

/// Construct a package-MIR diagnostic at `path` with a stable named `issue` argument.
#[cfg(feature = "run")]
#[doc(hidden)]
pub fn mir_issue_diag(path: &Path, issue: &'static str, message: impl Into<String>) -> Diagnostic {
    mir_diag(path, message).with_arg("issue", issue)
}

/// Calls of one kernel that KIR launched through one class program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KirLaunch {
    /// The kernel's entry.
    pub entry: String,
    /// The class program the calls selected.
    pub class: String,
    /// The KIR target the program was printed for.
    pub target: String,
    /// How many calls launched it.
    pub calls: u64,
}

/// One audit explanation of avoidable synchronization for an emitted kernel entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanAvoidable {
    /// Emitted entry symbol used by the dispatcher audit.
    pub entry: String,
    /// Sync-category spelling.
    pub kind: &'static str,
    /// Reason spelling.
    pub avoidable: &'static str,
    /// Class-specific explanation or related entry/binding names.
    pub detail: Option<String>,
}

/// Probe whether host-form package MIR contains a compute-stage function.
///
/// # Errors
/// Returns host-form target/preparation/CLI/link/lowering/validation or device-configuration
/// diagnostics.
#[cfg(feature = "run")]
pub fn package_declares_kernels(config: &Config, input: &Path) -> Result<bool, Vec<Diagnostic>> {
    let host_form = config.clone().with_host_kernels();
    with_interpreted_lowered_package_mir(&host_form, input, lowered_declares_kernels)
}

/// Whether a lowered unit contains a compute-shader function. The lowered
/// `shader_stage` is the one authority for "declares a kernel"; no attribute
/// scan answers it.
#[cfg(feature = "run")]
#[doc(hidden)]
pub fn lowered_declares_kernels(lowered: &radix::module::mir::LoweredMirUnit<'_>) -> bool {
    lowered
        .validated
        .program()
        .functions
        .iter()
        .any(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
}

/// Worker and partition request passed to device admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuDeviceShape {
    /// Total CPU workers across partitions; `None` leaves route/runtime defaults in force.
    pub workers: Option<std::num::NonZeroU32>,
    /// Requested logical partition count.
    pub partitions: std::num::NonZeroU32,
}

impl Default for CpuDeviceShape {
    fn default() -> Self {
        Self {
            workers: None,
            partitions: std::num::NonZeroU32::MIN,
        }
    }
}
