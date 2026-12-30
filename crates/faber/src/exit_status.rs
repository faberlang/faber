//! Process exit statuses of the `faber` tool.
//!
//! Converts structured diagnostics into the tool's `sysexits.h`-style failure classes. Compiler
//! phases supply source failures; product callers attach `exit_class` arguments for usage,
//! configuration, availability, output-write, and internal failures. No localized message text is
//! inspected. Single-diagnostic classifiers assume failure; collection classifiers filter to error
//! severity and are not success predicates.
//!
//! | Status | Name | Meaning |
//! | --- | --- | --- |
//! | 0 | success | the command did what was asked (warnings alone are success) |
//! | 1 | `FAILURE` | a failure with no known class |
//! | 64 | `USAGE` | bad command-line arguments (`EX_USAGE`) |
//! | 65 | `DATA_ERROR` | source/compile error or target/KIR/device capability refusal (`EX_DATAERR`) |
//! | 66 | `NO_INPUT` | an input file or path is missing or unreadable, or stdin cannot be read (`EX_NOINPUT`) |
//! | 69 | `UNAVAILABLE` | unavailable feature, runner/engine, target, or device runtime (`EX_UNAVAILABLE`) |
//! | 70 | `SOFTWARE` | internal compiler/serialization/render error or program runtime trap (`EX_SOFTWARE`) |
//! | 73 | `CANT_CREATE` | an output file or directory cannot be written (`EX_CANTCREAT`) |
//! | 78 | `CONFIG` | bad `faber.toml` manifest key, invalid frontmatter locale, or locale pack load failure (`EX_CONFIG`) |
//!
//! A status that reports an outcome rather than a failure keeps its documented meaning: `faber
//! test` exits 1 when a case fails, `faber format --check` exits 1 on drift, and `faber update
//! --check` exits 1 when an update is available and 2 when the lookup fails.
//!
//! These are the tool's own outcome statuses. What a compiled or interpreted Faber program exits
//! with when it traps or calls `exitus` is the program's status and passes through unchanged; the
//! numeric values can overlap with tool classes. A parseable diagnostic `exit_status` argument
//! takes precedence over tool classification.
//!
//! Classification and diagnostic construction perform no I/O. The `exit_*` wrappers terminate the
//! process without unwinding or printing; callers must render diagnostics first. `parse_cli` also
//! prints clap help/errors before terminating when parsing does not produce a value. Command
//! handlers decide when to call these helpers; this module does not impose policy on every route.
//! Choose the compile classifier for refused compilation, and the run classifier for failures that
//! may describe executing the program: the same MIR/codegen phase tag has different meanings there.

use radix::module::diagnostics::{Diagnostic, DiagnosticPhase};

/// A failure with no known class.
pub const FAILURE: i32 = 1;

/// Bad command-line arguments (`EX_USAGE`).
pub const USAGE: i32 = 64;

/// Source/compile error or target/KIR/device capability refusal (`EX_DATAERR`).
pub const DATA_ERROR: i32 = 65;

/// An input file or path is missing or unreadable, or stdin cannot be read (`EX_NOINPUT`).
pub const NO_INPUT: i32 = 66;

/// A feature, runner/engine, target, or device runtime unavailable in this build or environment (`EX_UNAVAILABLE`).
pub const UNAVAILABLE: i32 = 69;

/// An internal serialization, render, or compiler consistency failure, or a program runtime trap (`EX_SOFTWARE`).
pub const SOFTWARE: i32 = 70;

/// An output file or directory cannot be written (`EX_CANTCREAT`).
pub const CANT_CREATE: i32 = 73;

/// A bad `faber.toml` manifest key, invalid frontmatter locale, or locale pack that fails to load (`EX_CONFIG`).
pub const CONFIG: i32 = 78;

/// Diagnostic argument name carrying the selected device spelling.
pub const DEVICE_ARG: &str = "device";

/// Diagnostic argument name carrying one of this module's `CLASS_*` string values.
///
/// The first argument with this name is considered. Unknown values fall through to issue, file, and
/// phase classification; a parseable `exit_status` argument takes precedence.
pub const CLASS_ARG: &str = "exit_class";
/// Diagnostic arg the runner sets to a trap's sysexits class (see `radix_runtime_contract::trap`).
const TRAP_STATUS_ARG: &str = "exit_status";

/// [`CLASS_ARG`] value for a manifest or locale-pack failure.
pub const CLASS_CONFIG: &str = "config";

/// [`CLASS_ARG`] value for a bad-argument failure.
pub const CLASS_USAGE: &str = "usage";

/// [`CLASS_ARG`] value for a source, compile, or target/KIR/device capability refusal.
pub const CLASS_DATA_ERROR: &str = "data_error";

/// [`CLASS_ARG`] value for an output file or directory that cannot be written.
pub const CLASS_CANT_CREATE: &str = "cant_create";

/// [`CLASS_ARG`] value for a feature or target this binary was not built with.
pub const CLASS_UNAVAILABLE: &str = "unavailable";

/// [`CLASS_ARG`] value for an internal serialization or render failure.
pub const CLASS_SOFTWARE: &str = "software";

/// [`CLASS_ARG`] value for an internal consistency failure, such as a KIR refusal that reports
/// the compiler reached an inconsistent state rather than an unsupported operation.
pub const CLASS_INTERNAL: &str = "internal";

/// Build a `PKG001` diagnostic for a bad manifest key or a locale pack that fails to load.
///
/// Constructs an error-severity tool diagnostic with [`CLASS_CONFIG`]; does not render or exit.
pub fn config_diagnostic_error(message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg(CLASS_ARG, CLASS_CONFIG)
}

/// Build a `PKG001` diagnostic for a bad command-line argument.
///
/// Constructs an error-severity tool diagnostic with [`CLASS_USAGE`]; does not render or exit.
pub fn usage_diagnostic_error(message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg(CLASS_ARG, CLASS_USAGE)
}

/// Build the diagnostic for a failed write of `path`: an output file, a generated workspace file or
/// a directory that could not be created.
///
/// `Diagnostic::io_error` is the read-side diagnostic (its message says "cannot read"); a write
/// failure carries its own message and the [`CANT_CREATE`] class. Retains the read-side
/// constructor's I/O phase, path, artifact arguments, and code, but replaces its message and adds
/// the write class. Does not retry or write `path`.
pub fn write_diagnostic_error(path: &std::path::Path, err: &std::io::Error) -> Diagnostic {
    let mut diag = Diagnostic::io_error(path, err);
    let artifact = diag
        .args
        .iter()
        .find(|arg| arg.name == "artifact")
        .map_or("file", |arg| arg.value.as_str())
        .to_owned();
    diag.message = format!("cannot write {artifact} '{}': {err}", path.display());
    diag.with_arg(CLASS_ARG, CLASS_CANT_CREATE)
}

/// The exit status a failure diagnostic maps to.
///
/// - The first `exit_status` argument, if parseable as `i32`, wins without range validation.
/// - Otherwise a recognized [`CLASS_ARG`] value takes that class.
/// - A known unavailable-target issue takes [`UNAVAILABLE`].
/// - A diagnostic whose file is a `faber.toml` manifest is [`CONFIG`]; the
///   compiler-side manifest reader tags nothing, it names the file.
/// - A diagnostic from a compiler phase (lex through codegen) is
///   [`DATA_ERROR`]: the source is the input that failed.
/// - A filesystem read failure (the `Io` phase, which `Diagnostic::io_error`
///   and the stdin reader produce) is [`NO_INPUT`]; a write failure is tagged
///   [`CLASS_CANT_CREATE`] by [`write_diagnostic_error`].
/// - Anything else (tool failures) is [`FAILURE`].
///
/// Does not inspect severity: use [`status_for_diagnostics`] to ignore warnings in a collection.
/// This returns a failure classification, not zero for a successful command. Duplicate argument
/// names are not merged: an invalid first `exit_status` does not cause later copies to be tried,
/// and only the first `exit_class` participates in classification.
#[must_use]
pub fn status_for_diagnostic(diag: &Diagnostic) -> i32 {
    classify(diag, true)
}

/// [`status_for_diagnostic`] for a failure that may come from running the program: a MIR or codegen
/// phase diagnostic can be a run-time fault the runner reported (a program's own trap keeps the
/// program's status), so only the front-end phases count as [`DATA_ERROR`] here. Untagged
/// MIR/codegen failures fall back to [`FAILURE`]; trap-status arguments, known classes, issues, and
/// manifest filenames still win. Does not inspect severity or infer a successful run from the
/// absence of source errors.
#[must_use]
pub fn status_for_run_diagnostic(diag: &Diagnostic) -> i32 {
    classify(diag, false)
}

/// Diagnostic `issue` values that say the requested target or feature is not compiled into this
/// build: the compiler's `target_unavailable`, the package layer's `package_target_unavailable` and
/// the build gate's `target_not_in_this_build`.
const UNAVAILABLE_ISSUES: [&str; 3] = [
    "target_unavailable",
    "package_target_unavailable",
    "target_not_in_this_build",
];

/// Diagnostic `issue` values for invalid or missing locale configuration.
const CONFIG_ISSUES: [&str; 2] = ["frontmatter_locale_type", "locale_pack_missing"];

/// Whether an envelope diagnostic issue names a compile-time MIR/AIR refusal rather than a
/// runtime execution trap.
fn is_compile_refusal_issue(issue: &str) -> bool {
    issue.starts_with("unsupported_mir_lowering")
        || issue.starts_with("invalid_mir_")
        || issue.starts_with("mir_validation_")
        || issue.starts_with("reverse_ad_")
        || issue.starts_with("record_gradient_")
        || issue.starts_with("air_")
        || issue.ends_with("_not_yet")
}

/// Apply structured overrides before filename/phase rules; `back_end_is_source` separates compile
/// failures from faults reported after execution has begun. Unknown tags are not fatal.
fn classify(diag: &Diagnostic, back_end_is_source: bool) -> i32 {
    use radix::module::diagnostics::DiagnosticId;

    // A run-time trap carries the class the shared trap table chose for it
    // (radix-runtime-contract); that wins over the tool's own phase rules.
    if let Some(status) = diag
        .args
        .iter()
        .find(|arg| arg.name == TRAP_STATUS_ARG)
        .and_then(|arg| arg.value.parse::<i32>().ok())
    {
        return status;
    }
    let tagged = diag.args.iter().find(|arg| arg.name == CLASS_ARG);
    match tagged.map(|arg| arg.value.as_str()) {
        Some(CLASS_CONFIG) => return CONFIG,
        Some(CLASS_USAGE) => return USAGE,
        Some(CLASS_DATA_ERROR) => return DATA_ERROR,
        Some(CLASS_CANT_CREATE) => return CANT_CREATE,
        Some(CLASS_UNAVAILABLE) => return UNAVAILABLE,
        Some(CLASS_SOFTWARE) => return SOFTWARE,
        Some(CLASS_INTERNAL) => return SOFTWARE,
        _ => {}
    }
    if matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::LibraryLocalePackLoadFailed
                | DiagnosticId::InvalidId
                | DiagnosticId::LoadFailed
                | DiagnosticId::NoRoot
                | DiagnosticId::NotAString
                | DiagnosticId::OutsideRoot
                | DiagnosticId::Unresolved
                | DiagnosticId::ClusterConfigurationInvalid
        )
    ) || diag
        .issue()
        .is_some_and(|issue| CONFIG_ISSUES.contains(&issue))
    {
        return CONFIG;
    }
    if matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::CodegenTargetUnavailable
                | DiagnosticId::TargetNotInThisBuild
                | DiagnosticId::TargetUnavailable
                | DiagnosticId::DeviceUnavailable
                | DiagnosticId::DeviceNoneAdmitted
                | DiagnosticId::CCompilerUnavailable
                | DiagnosticId::CRuntimeUnavailable
        )
    ) || diag
        .issue()
        .is_some_and(|issue| UNAVAILABLE_ISSUES.contains(&issue))
    {
        return UNAVAILABLE;
    }
    if matches!(diag.diagnostic_id(), Some(DiagnosticId::DeviceInternal)) {
        return SOFTWARE;
    }
    if matches!(
        diag.diagnostic_id(),
        Some(
            DiagnosticId::CodegenUnsupportedNotYet
                | DiagnosticId::PackageFeatureNotYet
                | DiagnosticId::DeviceUnsupported
                | DiagnosticId::DeviceUnsupportedNotYet
                | DiagnosticId::DeviceDescriptorInvalid
                | DiagnosticId::TrainingRecordGradientSlotNotYet
                | DiagnosticId::KernelTargetRequirementsNotMet
                | DiagnosticId::DeviceKernelAbiUnsupported
                | DiagnosticId::DeviceKernelDecompositionUnsupported
                | DiagnosticId::DeviceTargetLimit
                | DiagnosticId::PackageTargetUnsupported
                | DiagnosticId::ContractTargetMismatch
                | DiagnosticId::EvmUnsupported
        )
    ) {
        return DATA_ERROR;
    }
    if matches!(
        diag.diagnostic_id(),
        Some(DiagnosticId::CodegenSourceReemissionFailed | DiagnosticId::PackageBuildFailed)
    ) && diag.issue().is_some_and(is_compile_refusal_issue)
    {
        return DATA_ERROR;
    }
    if std::path::Path::new(&diag.file)
        .file_name()
        .is_some_and(|name| name == "faber.toml")
    {
        return CONFIG;
    }
    match diag.phase {
        DiagnosticPhase::Io => NO_INPUT,
        DiagnosticPhase::Tool => FAILURE,
        DiagnosticPhase::Mir | DiagnosticPhase::Codegen if !back_end_is_source => FAILURE,
        DiagnosticPhase::Lex
        | DiagnosticPhase::Parse
        | DiagnosticPhase::Resolve
        | DiagnosticPhase::Lower
        | DiagnosticPhase::Typecheck
        | DiagnosticPhase::Analysis
        | DiagnosticPhase::Mir
        | DiagnosticPhase::Codegen => DATA_ERROR,
    }
}

/// Fold failure statuses, preferring usage/config/source errors over other classes. Remaining
/// non-generic statuses keep input order; an empty set is still a generic failure.
fn fold(statuses: &[i32]) -> i32 {
    // The tool's own classes first (usage, config, source data), then any other class a diagnostic
    // carried — a run-time trap's sysexits class.
    [USAGE, CONFIG, DATA_ERROR]
        .into_iter()
        .find(|class| statuses.contains(class))
        .or_else(|| statuses.iter().copied().find(|status| *status != FAILURE))
        .unwrap_or(FAILURE)
}

/// The exit status for a set of failure diagnostics: the first class found among the error
/// diagnostics, in the order usage, config, source data; then the first other non-[`FAILURE`]
/// status in input order.
///
/// Warnings and notes are ignored. Empty input, warnings alone, and only unclassified errors yield
/// [`FAILURE`], not success: call this only after deciding the operation failed. Numeric trap
/// statuses participate in the same priority rule, including any value supplied by the producer.
#[must_use]
pub fn status_for_diagnostics(diagnostics: &[Diagnostic]) -> i32 {
    let statuses: Vec<i32> = diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(status_for_diagnostic)
        .collect();
    fold(&statuses)
}

/// Fold error-severity run diagnostics with the same precedence as [`status_for_diagnostics`].
///
/// Uses [`status_for_run_diagnostic`] so untagged MIR/codegen faults do not imply a source failure.
/// Empty input and warnings alone still yield [`FAILURE`], not a successful program exit.
#[must_use]
pub fn status_for_run_diagnostics(diagnostics: &[Diagnostic]) -> i32 {
    let statuses: Vec<i32> = diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(status_for_run_diagnostic)
        .collect();
    fold(&statuses)
}

/// The exit status for a compile that produced no output: the class the error diagnostics carry,
/// else [`DATA_ERROR`]. The compile refused, so the source is the input that failed even when no
/// diagnostic names a phase. The caller must establish that compilation produced no usable output;
/// empty diagnostics alone do not establish that fact. The fallback replaces any final
/// [`FAILURE`] classification, including an explicit program-status argument equal to 1.
#[must_use]
pub fn status_for_compile_failure(diagnostics: &[Diagnostic]) -> i32 {
    match status_for_diagnostics(diagnostics) {
        FAILURE => DATA_ERROR,
        class => class,
    }
}

thread_local! {
    static BEFORE_EXIT_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce(i32) -> i32>>> =
        const { std::cell::RefCell::new(None) };
}

/// Register a one-shot callback invoked immediately before process termination via `exit_status`
/// or execution entry points (used to flush opt-in `FABER_PHASE_COUNTS_PATH` records).
pub fn set_before_exit_hook(hook: impl FnOnce(i32) -> i32 + 'static) {
    BEFORE_EXIT_HOOK.with(|cell| {
        *cell.borrow_mut() = Some(Box::new(hook));
    });
}

/// Invoke and clear the registered before-exit hook, if any, returning the (possibly adjusted)
/// exit status.
#[must_use]
pub fn notify_before_exit(status: i32) -> i32 {
    let hook = BEFORE_EXIT_HOOK.with(|cell| cell.borrow_mut().take());
    match hook {
        Some(hook) => hook(status),
        None => status,
    }
}

/// Terminate the process with `status` after invoking any registered before-exit hook.
pub fn exit_with(status: i32) -> ! {
    std::process::exit(notify_before_exit(status));
}

/// Terminate with [`status_for_compile_failure`], without printing or unwinding.
///
/// The caller must have established compilation failure and already reported its diagnostics.
pub fn exit_for_compile_failure(diagnostics: &[Diagnostic]) -> ! {
    exit_with(status_for_compile_failure(diagnostics));
}

/// Terminate with [`USAGE`], without printing or unwinding.
pub fn exit_usage() -> ! {
    exit_with(USAGE);
}

/// Terminate with [`DATA_ERROR`], without printing or unwinding.
pub fn exit_data_error() -> ! {
    exit_with(DATA_ERROR);
}

/// Terminate with [`NO_INPUT`], without printing or unwinding.
pub fn exit_no_input() -> ! {
    exit_with(NO_INPUT);
}

/// Terminate with [`UNAVAILABLE`], without printing or unwinding.
pub fn exit_unavailable() -> ! {
    exit_with(UNAVAILABLE);
}

/// Terminate with [`SOFTWARE`], without printing or unwinding.
pub fn exit_software() -> ! {
    exit_with(SOFTWARE);
}

/// Terminate with [`CANT_CREATE`], without printing or unwinding.
pub fn exit_cant_create() -> ! {
    exit_with(CANT_CREATE);
}

/// Terminate with [`CONFIG`], without printing or unwinding.
pub fn exit_config() -> ! {
    exit_with(CONFIG);
}

/// Terminate with the status [`status_for_diagnostic`] gives `diag`.
///
/// Does not filter severity, print the diagnostic, or unwind; the caller owns failure detection
/// and reporting.
pub fn exit_for_diagnostic(diag: &Diagnostic) -> ! {
    exit_with(status_for_diagnostic(diag));
}

/// Terminate with the status [`status_for_diagnostics`] gives `diagnostics`.
///
/// Does not print or unwind. Empty input and warnings alone still terminate with [`FAILURE`],
/// so the caller must establish failure independently.
pub fn exit_for_diagnostics(diagnostics: &[Diagnostic]) -> ! {
    exit_with(status_for_diagnostics(diagnostics));
}

/// Terminate with the status [`status_for_run_diagnostic`] gives `diag`.
///
/// Does not filter severity, print the diagnostic, or unwind; use only after detecting a failed
/// run.
pub fn exit_for_run_diagnostic(diag: &Diagnostic) -> ! {
    exit_with(status_for_run_diagnostic(diag));
}

/// Terminate with the status [`status_for_run_diagnostics`] gives `diagnostics`.
///
/// Does not print or unwind, and an empty slice is still a failure. A successful program's return
/// status must be handled by the execution caller rather than inferred from this diagnostic list.
pub fn exit_for_run_diagnostics(diagnostics: &[Diagnostic]) -> ! {
    exit_with(status_for_run_diagnostics(diagnostics));
}

/// Parse the tool's command line, exiting [`USAGE`] on a bad argument.
///
/// `--help` and `--version` keep clap's success exit. clap's own default for a usage error is 2;
/// the tool's class is 64. Reads process arguments and returns only a parsed value. Error/help
/// printing failures are ignored; exit does not unwind or run destructors.
pub fn parse_cli<T: clap::Parser>() -> T {
    parse_cli_from(std::env::args_os())
}

/// Parse an explicit OS argument vector with the same exit and printing policy as [`parse_cli`].
/// The first element is the program name, following clap's `try_parse_from` convention.
pub fn parse_cli_from<T, I, A>(args: I) -> T
where
    T: clap::Parser,
    I: IntoIterator<Item = A>,
    A: Into<std::ffi::OsString> + Clone,
{
    T::try_parse_from(args).unwrap_or_else(|err| {
        let usage_error = err.use_stderr();
        err.print().ok();
        std::process::exit(if usage_error { USAGE } else { 0 });
    })
}

#[cfg(test)]
#[path = "exit_status_test.rs"]
mod tests;
