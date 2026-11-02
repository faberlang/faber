//! Interpreter-backed script orchestration for the `faber` binary's inline and file routes.
//!
//! With `runner` enabled, callers supply UTF-8 source, a diagnostic/path identity, a session,
//! and a mutable host. This module chooses single-source or package execution and translates
//! interpreted exit/abort into a process-style status. The module/program services behind
//! `radix` own analysis, coherent HIR and side tables, MIR lowering/validation, and interpretation;
//! none of those representations escapes through this interface. JIT selection and command-line
//! policy live in `commands::run`, not here. No target source is emitted by this adapter.
//!
//! Top-level non-kernel imports or `@ cli` annotations select package linking and CLI planning.
//! Probes use the product default reader pack, not session/frontmatter locale, and are not an
//! admission check. The package route rereads an existing named file; otherwise it writes the
//! supplied text to a temporary `main.fab`. The plain route always interprets the supplied text.
//! Scratch cleanup is best-effort on return/unwind; analysis may read libraries, manifests, and
//! locale data and populate caches. The selected execution service still validates its input.
//!
//! `trap` converts only adapter-owned exit/abort unwinds to statuses; other panics propagate.
//! `Ok(status)` includes nonzero exits and aborts, whereas `Err` carries preparation/runtime
//! failures for caller-owned reporting. Abort attempts to report its reason through the host
//! first. Ordinary host methods are forwarded, but shared native routes bypass the inner host's
//! custom route policy and can affect real resources. Nothing rolls back effects or imposes an
//! execution timeout/step budget. Only reporting/exiting helpers print errors or terminate the
//! process deliberately; this interface is not a sandbox.

#[cfg(feature = "runner")]
mod trap;

#[cfg(feature = "runner")]
use radix::module::codegen::Target;
#[cfg(feature = "runner")]
use radix::module::driver::Session;
#[cfg(feature = "runner")]
use radix::module::mir::run_source as radix_run_source;
#[cfg(feature = "runner")]
use radix::program::mir::DeviceSelection;
#[cfg(feature = "runner")]
use std::panic::AssertUnwindSafe;
#[cfg(feature = "runner")]
use std::process::ExitCode;

#[cfg(all(test, feature = "runner"))]
/// Runner-provided buffered host for focused script tests; exit/abort are intercepted by the
/// script adapter rather than using this host's ordinary panic behavior.
pub use radix::module::mir::BufferHost;
#[cfg(feature = "runner")]
/// Host interfaces and execution-error transport owned by `radix::module::mir`. Script
/// wrappers preserve that error type; package-route diagnostics use its `Frontend` variant.
pub use radix::module::mir::{Host, RunSourceError, StdioHost};
#[cfg(feature = "runner")]
/// Convert a returned process-style status into the integer expected by process exit.
/// The implementation lives with the script exit/abort trap.
pub use trap::raw_exit_code;

/// Default diagnostic identity for [`run_source`].
///
/// Used when callers omit a path identity. Normally this is not an existing file, so a
/// package-routed in-memory script receives a scratch entry rather than disk-file context.
/// The label is not reserved: an actual file with that name still follows normal path checks.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub const EMBED_SOURCE_NAME: &str = "<source>";

/// Analyze, lower, and interpret Faber source; return a process-style exit code.
///
/// Normal unit completion yields [`ExitCode::SUCCESS`]. Explicit
/// `process.exit_process(code)` (or the `exi` builtin) yields the low eight bits of its signed
/// process status, matching common Unix status encoding, including for negative inputs. An abort
/// yields the runtime contract's reason-based exit class (70 for an ordinary program abort).
/// A normal signed integer entry result is truncated to `i32` by the runner and takes the same
/// host-exit path. The entry value is not otherwise returned.
///
/// A nonzero status is still `Ok`, not a `RunSourceError`. No separate error diagnostic is
/// printed; abort reporting is an attempted `abort: <reason>` host stderr scribe, whose returned
/// write error is ignored. The wrapper does not call the inner host's exit/abort methods.
///
/// Uses the default configuration and diagnostic identity. Host I/O/native effects and package
/// scratch/cache writes may occur; no timeout or rollback is provided. An empty source has no
/// executable entry and fails through the runner rather than becoming an empty successful run.
///
/// # Errors
/// Returns [`RunSourceError`] for configuration, frontend, lowering, or execution failure,
/// without printing the error or deliberately exiting the embedding process. Package-route
/// errors are wrapped as `Frontend`, including diagnostics from execution.
///
/// # Panics
/// Propagates panics other than the adapter's own interpreted exit/abort traps. Trapping
/// requires unwinding; it cannot recover from process aborts or arbitrary host termination.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub fn run_source(source: &str, host: &mut dyn Host) -> Result<ExitCode, RunSourceError> {
    run_named(EMBED_SOURCE_NAME, source, host)
}

/// Like [`run_source`], but uses `name` as the unit identity in diagnostics
/// and as the entry path when the source routes through the package runner.
/// The session installs a default TypeScript target configuration and probes for a development
/// locale root when available; this does not emit TypeScript or select a TypeScript runtime.
/// Callers that own configuration and device policy use [`run_with_session`]. This convenience
/// route supplies `DeviceSelection::Auto`, without constructing a device dispatcher.
///
/// If `name` names an existing file and a package route is selected, that route reads the
/// file instead of `source`; callers should keep both consistent. Otherwise a package-routed
/// source is written to a scratch entry, whose diagnostic path can differ from `name`. A
/// plain source uses `name` as context while still interpreting the supplied text.
///
/// # Errors
/// Returns `Frontend` on default-configuration failure, or the error from `run_with_session`.
///
/// # Panics
/// Non-trap panics propagate as in `run_with_session`; execution may leave host effects.
#[cfg(feature = "runner")]
pub fn run_named(
    name: &str,
    source: &str,
    host: &mut dyn Host,
) -> Result<ExitCode, RunSourceError> {
    let config = faber_cli::package::default_config_with_locale(Target::HirTypeScript)
        .map_err(|diagnostic| RunSourceError::Frontend(vec![*diagnostic]))?
        .with_dev_locale_root();
    let session = Session::new(config);
    run_with_session(&session, name, source, host, DeviceSelection::Auto)
}

/// Interpret source with a caller-owned [`Session`] (target and policy reuse).
///
/// Top-level non-kernel imports or an `@ cli` annotation select the package route. Detection
/// peels frontmatter but uses the product default reader pack independently of the session,
/// so this is not a locale-aware semantic admission check. Package execution reads `name`
/// when it is an existing file, otherwise writes `source` into a scratch entry. Plain execution
/// always uses `source`, with `name` supplying diagnostic/import context.
///
/// `selection` is forwarded only to the package route. Reference/CPU selections there request
/// host-form kernel lowering; the package runner's admission checks still refuse GPU execution.
/// Plain execution uses the session's kernel-lowering policy; this adapter does not reconcile
/// that policy with `selection`. Callers needing host kernels on both routes must configure the
/// session as well as the selection.
///
/// The host is borrowed only for this call. Ordinary methods forward to it, but interpreted
/// exit/abort become private unwind payloads and raw native routes use the wrapper's shared
/// dispatcher, not the inner host's route override. A restrictive inner host is therefore not a
/// capability boundary for raw native routes. The package route also requires `Host::argumenta`
/// for CLI planning, even if the script consumes no arguments; an empty argument slice is valid.
/// Success returns a status (including nonzero), not a value. Host effects and session caches
/// can change even if a later error is returned.
///
/// # Errors
/// Plain execution preserves the module runner's error variant: `Frontend` for preparation,
/// analysis, or target admission, and `Stepper` for analyzed execution/lowering failures.
/// Package preparation, scratch I/O, and execution diagnostics are all wrapped as
/// `RunSourceError::Frontend`; that variant does not imply that execution has not started on
/// this route. No error diagnostics are printed here; abort attempts a host stderr scribe.
///
/// # Panics
/// Only adapter-owned exit/abort payloads are converted to statuses. Other panics are resumed,
/// not swallowed; trapping requires panic unwinding and does not restore mutated host state.
#[cfg(feature = "runner")]
pub fn run_with_session(
    session: &Session,
    name: &str,
    source: &str,
    host: &mut dyn Host,
    selection: DeviceSelection,
) -> Result<ExitCode, RunSourceError> {
    let mut trap_host = trap::TrapHost { inner: host };
    let mut run_error = None::<RunSourceError>;

    // The trap boundary accepts a unit-returning closure, so preserve ordinary Result errors
    // separately. Catching an exit/abort must not turn a returned execution error into success.
    // AssertUnwindSafe permits observing the stopped run; it promises no rollback of host state.
    let exit_result = trap::run_trapped(AssertUnwindSafe(|| {
        // Non-kernel imports need package linking for local/provider bodies. CLI entries
        // also need package argument planning rather than a plain single-source invocation.
        let result = if source_declares_non_kernel_import(name, source)
            || source_declares_cli_entry(name, source)
        {
            run_as_package_source(session, name, source, &mut trap_host, selection)
        } else {
            radix_run_source(session, name, source, &mut trap_host)
        };
        if let Err(error) = result {
            run_error = Some(error);
        }
    }));

    if let Some(error) = run_error {
        return Err(error);
    }

    match exit_result {
        Ok(code) => Ok(code),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Best-effort cleanup guard for a scratch package directory.
///
/// Directory-name collisions return before a guard is constructed, avoiding reuse of another
/// run's scratch tree. Covers write/preparation failures and the `HostTrap` unwind as well as
/// normal return, but not process termination or panic abort.
#[cfg(feature = "runner")]
struct ScratchPackageDir(std::path::PathBuf);

#[cfg(feature = "runner")]
impl Drop for ScratchPackageDir {
    fn drop(&mut self) {
        // Best effort: a leftover scratch directory must not mask the run result.
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Run `source` through the package route so imported library bodies link.
///
/// An existing file named by `name` is used as the entry directly, ignoring `source`; any other
/// name gets a scratch directory holding `main.fab`. Exclusive directory creation reports
/// collisions instead of reusing a preexisting tree. The guard attempts removal on ordinary
/// return and trap unwind. Relative imports in scratch source resolve from the temporary
/// entry, not from `name` or the caller's working directory.
///
/// # Errors
///
/// [`RunSourceError::Frontend`] for scratch-directory creation/write failures or any package
/// runner diagnostic, including host-argument reads, analysis/linking/lowering, device admission,
/// and runtime failures. The directory guard attempts cleanup even if entry-file writing fails.
#[cfg(feature = "runner")]
fn run_as_package_source(
    session: &Session,
    name: &str,
    source: &str,
    host: &mut dyn Host,
    selection: DeviceSelection,
) -> Result<(), RunSourceError> {
    let path = std::path::Path::new(name);
    if path.is_file() {
        return radix::program::mir::run_package_mir_with_selection(
            &session.config,
            path,
            selection,
            &faber_cli::package::mir::faber_mir_seams(),
            host,
        )
        .map_err(RunSourceError::Frontend);
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let dir = std::env::temp_dir().join(format!("faber-script-{}-{}", std::process::id(), nanos));
    std::fs::create_dir(&dir).map_err(|err| {
        RunSourceError::Frontend(vec![faber_cli::exit_status::write_diagnostic_error(
            &dir, &err,
        )])
    })?;
    let scratch = ScratchPackageDir(dir);
    let entry = scratch.0.join("main.fab");
    std::fs::write(&entry, source).map_err(|err| {
        RunSourceError::Frontend(vec![faber_cli::exit_status::write_diagnostic_error(
            &entry, &err,
        )])
    })?;
    radix::program::mir::run_package_mir_with_selection(
        &session.config,
        &entry,
        selection,
        &faber_cli::package::mir::faber_mir_seams(),
        host,
    )
    .map_err(RunSourceError::Frontend)
    // `scratch` drops here (or while unwinding a `HostTrap`), removing `dir`.
}

/// Whether `source` declares an import outside the kernel namespace: such a
/// unit needs local/provider module bodies, which only the package route links.
/// Peeling failure, an unavailable default pack, or no recovered parse program returns false;
/// parse/lex diagnostics themselves are not checked. Only top-level imports are examined.
/// The probe does not use a session or the peeled source's locale metadata, and it does not
/// return diagnostics. Thus `false` is not proof that imports are absent under the source's
/// actual reader locale. The actual runner remains responsible for analysis and reporting.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub(crate) fn source_declares_non_kernel_import(name: &str, source: &str) -> bool {
    let Ok(peeled) = radix::module::driver::peel_raw_source(name, source) else {
        return false;
    };
    // The no-locale default is `en`; a default pack that fails to load is a
    // failed read, not a Latin fallback.
    let Some(code_pack) =
        faber_cli::package::default_config_with_locale(radix::module::Target::HirTypeScript)
            .ok()
            .and_then(|config| config.locale_pack)
    else {
        return false;
    };
    let lex = radix::module::lexer::lex_with_locale_pack(peeled.body, &code_pack);
    let parse = radix::module::parser::parse(lex);
    let Some(program) = parse.program else {
        return false;
    };
    program.statements.iter().any(|statement| {
        let radix::module::syntax::StmtKind::Import(import) = &statement.kind else {
            return false;
        };
        !radix::module::kernel::is_kernel_import_path(parse.interner.resolve(import.path))
    })
}

/// Detect a top-level `@ cli` annotation that requires package CLI argument planning.
///
/// A single-source CLI program needs the same operand/option binding as a package entry; plain
/// interpretation does not install that package CLI plan. The predicate gates only on the `cli`
/// root, matching semantic CLI discovery, rather than treating a stray `option` or `operand`
/// annotation as sufficient to select the route.
///
/// Only top-level statements are scanned, including parser-canonicalized braced `cli`
/// annotations. Like the import probe, this uses the default pack, not source/session locale,
/// and returns false for peeling/pack failure or no recovered program. `false` therefore does
/// not prove the source lacks a CLI entry under its actual reader locale. Parse diagnostics are
/// not an admission check here; the chosen execution route reports them.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub(crate) fn source_declares_cli_entry(name: &str, source: &str) -> bool {
    let Ok(peeled) = radix::module::driver::peel_raw_source(name, source) else {
        return false;
    };
    // The no-locale default is `en`; a default pack that fails to load is a
    // failed read, not a Latin fallback.
    let Some(code_pack) =
        faber_cli::package::default_config_with_locale(radix::module::Target::HirTypeScript)
            .ok()
            .and_then(|config| config.locale_pack)
    else {
        return false;
    };
    let lex = radix::module::lexer::lex_with_locale_pack(peeled.body, &code_pack);
    let parse = radix::module::parser::parse(lex);
    let Some(program) = parse.program else {
        return false;
    };
    program.statements.iter().any(|statement| {
        statement.annotations.iter().any(|annotation| {
            match &annotation.kind {
                radix::module::syntax::AnnotationKind::Cli(_) => true,
                // Braced names use the parser's canonical annotation identity rather than
                // the authored spelling, matching the dedicated Cli variant above.
                radix::module::syntax::AnnotationKind::Braced(braced) => {
                    parse.interner.resolve(braced.name.name) == "cli"
                }
                _ => false,
            }
        })
    })
}

/// Print [`RunSourceError`] diagnostics to stderr. Front-end diagnostics use
/// the same renderer as `faber check`, with LOCALE002 notes normalized to one
/// per file ahead of the errors they explain; MIR and stepper errors print only their message
/// text prefixed with `error:`, not their structured issue/span/arguments. The caller retains
/// ownership and chooses exit status separately; no process exit or locale-pack loading occurs.
/// Empty error vectors print nothing.
#[cfg(feature = "runner")]
pub fn print_run_source_error(error: &RunSourceError) {
    match error {
        RunSourceError::Frontend(diagnostics) => {
            // Same renderer as `faber check`, so a coded advisory such as
            // LOCALE002 shows its code and issue instead of bare message text.
            // One LOCALE002 per file, ahead of the errors it explains.
            let ordered = radix::services::normalize_locale002_notes(diagnostics.clone());
            for diag in &ordered {
                eprintln!("{}", radix::module::diagnostics::render_plain(diag));
            }
        }
        RunSourceError::Mir(errors) => {
            for error in errors {
                eprintln!("error: {}", error.message);
            }
        }
        RunSourceError::Stepper(errors) => {
            for error in errors {
                eprintln!("error: {}", error.message);
            }
        }
    }
}

/// Analyze, lower, and interpret Faber source on the runner, discarding the
/// program's exit code. Embedders that need the code call [`run_named`]
/// directly. Any successful status, including a trapped nonzero exit or abort, becomes `Ok(())`.
/// Host effects, path routing, and scratch behavior are the same as `run_named`.
///
/// # Errors
/// Returns `run_named` failures unchanged without printing them.
///
/// # Panics
/// Propagates non-trap panics as `run_named` does.
#[cfg(feature = "runner")]
pub fn interpret_source<H: Host>(
    name: &str,
    source: &str,
    host: &mut H,
) -> Result<(), RunSourceError> {
    run_named(name, source, host).map(|_| ())
}

/// The tool's exit status for a run that failed before or while running.
///
/// `Frontend` delegates to the product compile-diagnostic classifier, including any explicit
/// `exit_status` or failure-class argument carried by a package-route diagnostic. Empty or
/// warning-only diagnostic vectors still yield failure status 1, not success. `Stepper` uses
/// the first runner error's runtime exit class, or status 1 for an empty vector. `Mir` always
/// uses status 1. Later runner errors do not influence this choice. This is a pure classifier:
/// it neither prints nor terminates, and it does not classify successful interpreted statuses.
#[cfg(feature = "runner")]
pub fn status_for_run_source_error(error: &RunSourceError) -> i32 {
    match error {
        RunSourceError::Frontend(diagnostics) => {
            faber_cli::exit_status::status_for_diagnostics(diagnostics)
        }
        // A runner trap carries its class from the shared trap table.
        RunSourceError::Stepper(errors) => errors
            .first()
            .map_or(faber_cli::exit_status::FAILURE, |error| error.exit_status()),
        RunSourceError::Mir(_) => faber_cli::exit_status::FAILURE,
    }
}

/// Run source via the runner, printing errors and exiting the process on
/// failure. A successful run whose program exited non-zero exits the `faber`
/// process with that program's own status, so a `-c` one-liner or REPL entry
/// behaves like the process it stands in for. Zero completion returns normally. Ordinary
/// failures are printed, classified, and passed to `std::process::exit`; this bypasses Rust
/// destructors in the caller. Non-trap panics propagate instead of being converted to statuses.
#[cfg(feature = "runner")]
pub fn interpret_source_or_exit(name: &str, source: &str, host: &mut StdioHost) {
    match run_named(name, source, host) {
        Ok(status) => {
            if status != ExitCode::SUCCESS {
                std::process::exit(raw_exit_code(status));
            }
        }
        Err(error) => {
            print_run_source_error(&error);
            std::process::exit(status_for_run_source_error(&error));
        }
    }
}
