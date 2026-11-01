//! In-process script orchestration for the interpreter-backed CLI routes.
//!
//! With `runner` enabled, source text, a diagnostic/path identity, a session, and a host enter
//! here. The module/program services own analysis, coherent analyzed HIR, MIR lowering/validation,
//! and interpretation; this adapter chooses a route and converts interpreted exit/abort control
//! flow to a process-style status. It does not select JIT execution or emit target source.
//!
//! Top-level non-kernel imports or `@ cli` annotations select package linking. That route rereads
//! an existing named file; otherwise it writes the supplied text to a temporary `main.fab`. Route
//! probes use the product default reader pack, not the supplied session or frontmatter locale.
//! The plain route interprets supplied text directly. Package scratch cleanup is best-effort on
//! return/unwind; analysis may also read library/locale data and populate caches.
//!
//! The `trap` adapter catches only its own exit/abort unwind payloads. Abort reports its reason
//! through the host before becoming a status. Other panics propagate, and prior host effects
//! are not rolled back. Execution has no timeout or step budget here.
//! Fallible wrappers return errors/statuses without printing them; explicitly named reporting
//! and exiting helpers add those process effects. This is not a sandbox for untrusted code.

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
/// Normal completion yields [`ExitCode::SUCCESS`]. Explicit
/// `process.exit_process(code)` (or the `exi` builtin) yields `code` masked
/// to eight bits, matching common Unix status encoding. An abort yields the
/// exit class the runtime contract gives the abort's reason (70,
/// `EX_SOFTWARE`, for the program's own abort). A normal integer entry result can also become
/// a status through the runner's host-exit path; the entry value is not returned separately.
///
/// Uses the default configuration and diagnostic identity. Host I/O/native effects and package
/// scratch/cache writes may occur; no timeout or rollback is provided.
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
/// The session is a default TypeScript-target one with the development
/// locale root attached; callers that own the config use
/// [`run_with_session`].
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
/// `selection` is forwarded only to the package route. Plain execution uses the session's
/// kernel-lowering policy; this adapter does not reconcile that policy with `selection`.
/// The host is wrapped to trap interpreted exit/abort and to serve native routes through that
/// wrapper, rather than the inner host's custom route method. Success returns a status, not a
/// value. Host effects and session caches can change even if a later error is returned.
///
/// # Errors
/// Plain execution preserves the module runner's error variant. Package preparation, scratch
/// I/O, and execution diagnostics are all wrapped as `RunSourceError::Frontend`. No error
/// diagnostics are printed here; an interpreted abort does write its reason through the host.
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

/// Removes a scratch package directory when its run ends, including on the
/// `HostTrap` unwind raised by an interpreted `process.exit_process`.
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
/// [`RunSourceError::Frontend`] when the scratch directory cannot be created
/// or written, or whatever the package runner reports for the source.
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
/// return diagnostics. The actual runner remains responsible for analysis and reporting.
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

/// Whether `source` declares an `@ cli` entry annotation: such a unit is a CLI
/// program whose operands and options only the package route plans. A
/// single-file `@ cli` program therefore binds its operands through the same
/// CLI analysis the package route uses; running it on the plain single-source
/// route would leave operands unbound and print placeholder values for
/// arguments the user actually passed.
///
/// The predicate deliberately gates only on the `@ cli` root: semantic CLI
/// analysis (`radix_semantic::cli::find_cli_stmt`) requires that annotation to
/// enter any `CliMode`, so a file carrying stray `@ option`/`@ operand`
/// annotations without `@ cli` stays a plain unit on both routes.
///
/// Only top-level statements are scanned, including parser-canonicalized braced `cli`
/// annotations. Like the import probe, this uses the default pack, not source/session locale,
/// and returns false for peeling/pack failure or no recovered program. Parse diagnostics are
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
/// per file ahead of the errors they explain; MIR and stepper errors print
/// their own messages. The caller retains ownership and chooses exit status separately; no
/// process exit or locale-pack loading occurs. Empty error vectors print nothing.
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
/// `Frontend` delegates to the product diagnostic classifier, including any explicit failure
/// class carried by a package-route diagnostic. `Stepper` uses the first runner error's runtime
/// exit class, or `exit_status::FAILURE` for an empty vector. `Mir` always uses that failure
/// status. Later runner errors do not influence this choice. This is a pure classifier: it
/// neither prints nor terminates, and it does not classify successful interpreted exit codes.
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
