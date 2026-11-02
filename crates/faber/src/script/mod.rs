//! Product adapter for in-process, interpreter-backed script execution (`runner` feature).
//!
//! Inputs are raw UTF-8 source, a diagnostic/path identity, a host, and optionally a caller-owned
//! session and device selection. Outputs are process-style statuses or `RunSourceError` values,
//! not entry values or emitted code. No HIR arenas or semantic side tables cross this API: the
//! module/program services own analysis, coherent analyzed HIR, MIR lowering, and validation
//! before interpretation. JIT selection belongs to `commands::run`, not this adapter.
//!
//! Top-level non-kernel imports or `@ cli` annotations select the package route for linking and
//! argument planning. That route rereads an existing named file; other names get a temporary
//! `main.fab` containing the supplied text. The plain route always uses the supplied text. The
//! routing probes use the product-default English reader, not the execution session's reader or
//! frontmatter locale, and recovered syntax is not proof of successful analysis. Callers must
//! keep named-file contents consistent with the text used for routing.
//!
//! `trap` converts only its typed exit/abort unwinds to statuses; unrelated panics propagate.
//! An abort attempts to report its reason through the host before unwinding. Returned compiler
//! and runner errors are not printed until a reporting helper is called, and only the exiting
//! helper deliberately terminates the embedding process. Analysis can read library/locale data
//! and populate caches; package scratch cleanup is best-effort on return/unwind. Host operations
//! and native routes can perform I/O or launch processes, with no rollback, deadline, or step
//! budget. This boundary is not a sandbox.
//!
//! Follow `radix::module::mir::run_source` for single-source execution and
//! `radix::program::mir::run_package_mir_with_selection` for package preparation and execution.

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
/// Buffered test host owned by `radix::module::mir`.
///
/// Script wrappers intercept exit/abort instead of invoking this host's panic-based methods;
/// in particular, an intercepted abort does not populate its `last_abort` field. Native routes
/// still use the shared dispatcher, not this host's custom buffering or virtual process state.
pub use radix::module::mir::BufferHost;
#[cfg(feature = "runner")]
/// Host interfaces and execution-error transport owned by `radix::module::mir`.
///
/// The script adapter preserves the error type, but wraps all package-route diagnostics in
/// `RunSourceError::Frontend`, even after execution starts. `StdioHost` exposes real process
/// effects; the adapter intercepts only its nonreturning exit/abort calls.
pub use radix::module::mir::{Host, RunSourceError, StdioHost};
#[cfg(feature = "runner")]
/// Convert a returned process-style status into the integer expected by process exit.
/// The implementation lives with the script exit/abort trap.
pub use trap::raw_exit_code;

/// Diagnostic/path identity used by [`run_source`] when the caller supplies only source text.
///
/// Normally this is not an existing file, so a package-routed in-memory script receives a
/// scratch entry rather than disk-file context. The label is not reserved: an actual file with
/// this name can be read instead of the supplied text when the package route is selected.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub const EMBED_SOURCE_NAME: &str = "<source>";

/// Analyze, lower, and interpret Faber source; return a process-style exit code.
///
/// Completion without a host exit yields [`ExitCode::SUCCESS`]. An interpreted exit request
/// yields its signed status masked to eight bits, matching common Unix status encoding. An
/// abort yields the runtime contract's class for its reason: ordinary program aborts use 70
/// (`EX_SOFTWARE`), while recognized fault-code prefixes select the fault's class. A normal
/// integer entry result also becomes a status through the runner's host-exit path; the entry
/// value is not returned separately. A nonzero status, including an abort, is still `Ok`.
///
/// Delegates to [`run_named`] with [`EMBED_SOURCE_NAME`], the default configuration, and automatic
/// device selection. Empty source is passed to analysis, not treated as an empty successful run.
/// Host I/O/native effects and package scratch/cache writes may occur; there is no timeout or
/// rollback. The host's custom route handler is bypassed as described in [`run_with_session`].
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

/// Interpret source using `name` as its diagnostic identity and possible package entry path.
///
/// Creates a fresh [`Session`] with the product-default English reader, the frontmatter pack
/// loader, and a discovered development locale root when available. Its configured target is
/// `HirTypeScript`, but execution still follows the MIR interpreter, not a TypeScript emitter.
/// Callers supplying their own configuration or device selection use [`run_with_session`].
///
/// Routing examines `source`. If `name` names an existing file and the package route is selected,
/// execution reads that file instead; callers must keep both consistent. Otherwise a
/// package-routed source is written to a scratch entry, whose diagnostic path can differ from
/// `name` and whose directory supplies relative-import context. A plain source uses `name` as
/// context while still interpreting the supplied text. The name need not exist or end in `.fab`.
/// Returns a status with [`run_source`]'s exit/abort semantics. Host arguments come from
/// `Host::argumenta`, not from this function's parameters.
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

/// Interpret source with caller-owned configuration and return its process-style status.
///
/// Top-level non-kernel imports or an `@ cli` annotation select the package route. Detection
/// peels frontmatter but uses the product-default English reader independently of the session;
/// it ignores lex/parse diagnostics when a recovered program exists. This is a routing hint,
/// not a locale-aware semantic admission check. Package execution reads `name` when it names
/// an existing file, otherwise writes `source` into a scratch entry. Plain execution always
/// uses `source`, with `name` supplying diagnostic/import context. Keep disk and supplied text
/// consistent when naming a real file; a scratch entry does not preserve `name`'s import base.
///
/// `selection` is forwarded only to the package route, which receives `session.config`, not
/// the caller's session caches. That route also requires `Host::argumenta` for argument planning,
/// even if no arguments were supplied. Plain execution reuses the session and its kernel-lowering
/// policy; this adapter does not reconcile that policy with `selection`. Selecting a device here
/// does not install a GPU dispatcher or select JIT execution.
///
/// The host is borrowed for this call and wrapped to trap interpreted exit/abort. Native routes
/// use the shared dispatcher on the wrapper rather than the inner host's custom route method,
/// so buffering or refusing direct host operations is not a sandbox for native effects. A
/// successful result follows [`run_source`]'s status rules, including `Ok` for nonzero exits and
/// aborts. Host effects and caches can change even if a later error is returned.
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

    // The closure exclusively borrows the host and error slot. An exit/abort abandons this
    // invocation rather than continuing partially executed interpreter frames; foreign panics
    // are resumed below. This assertion does not promise reusable or rolled-back host state.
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

    // The trapped closure returns unit even when its runner returns Err. Keep that failure
    // separate so ordinary completion of the closure cannot turn it into a successful status.
    if let Some(error) = run_error {
        return Err(error);
    }

    match exit_result {
        Ok(code) => Ok(code),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Owns a newly created scratch package directory until package execution returns or unwinds.
///
/// Constructed immediately after exclusive creation, before writing the entry, so write and
/// execution errors also attempt cleanup. Cleanup failure is ignored; process termination or
/// abort without unwinding cannot run this guard.
#[cfg(feature = "runner")]
struct ScratchPackageDir(std::path::PathBuf);

#[cfg(feature = "runner")]
impl Drop for ScratchPackageDir {
    fn drop(&mut self) {
        // Best effort: a leftover scratch directory must not mask the run result.
        std::fs::remove_dir_all(&self.0).ok();
    }
}

/// Execute a package entry with product linking seams and CLI argument planning.
///
/// An existing file named by `name` is used directly, ignoring `source`; any other name gets a
/// scratch directory holding `main.fab`. Relative imports in scratch source resolve from that
/// temporary entry, not from `name` or the caller's working directory. Only `session.config`
/// crosses the package boundary. `host` must support argument reads and should already be the
/// trapping wrapper when an embedding caller wants returned exit/abort statuses.
///
/// Scratch directory names combine process ID and wall-clock nanoseconds (zero if the clock
/// predates the epoch); exclusive creation reports collisions without retrying. The guard
/// attempts removal after entry-write failure, normal return, or panic unwind, but cleanup is
/// neither guaranteed nor reported as a run error.
///
/// # Errors
/// Returns `RunSourceError::Frontend` for directory/entry writes and all package diagnostics,
/// including host-argument reads, analysis, linking, lowering, admission, and runtime failures.
/// Write diagnostics carry the product's output-creation class. No diagnostics are printed here.
///
/// # Panics
/// Host and package panics propagate; the caller's trap boundary handles interpreted exit/abort.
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
    // Never reuse an existing tree: the guard will remove everything under the directory it
    // owns. A timestamp collision must therefore fail instead of adopting someone else's files.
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
    // Keep the guard alive until the package has finished reading entry/import files; an
    // exit/abort unwind also passes through its best-effort cleanup.
}

/// Probe supplied text for a top-level import requiring package linking.
///
/// Returns true when any recovered import path fails `is_kernel_import_path`: both local paths
/// and `norma:` imports select the package route; kernel-only `faber:` imports do not. Paths are
/// resolved through this parse's own interner, without filesystem or import-body discovery.
/// `name` labels peeling errors only; its contents are never read by this probe.
///
/// False means no matching recovered import, failed frontmatter peeling, unavailable default
/// pack, or no recovered program. Lex/parse diagnostics do not veto a recovered match and are
/// not returned. The probe uses the product-default reader, ignoring source/session locale;
/// false is not proof that execution under another reader needs no linking. The selected runner
/// remains responsible for analysis and diagnostics. Default-pack loading can populate a cache.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub(crate) fn source_declares_non_kernel_import(name: &str, source: &str) -> bool {
    let Ok(peeled) = radix::module::driver::peel_raw_source(name, source) else {
        return false;
    };
    // Routing uses the product default, not the peeled locale. If the pack is unavailable,
    // do not guess a fallback spelling; the execution path still owns the actual diagnostic.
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

/// Probe supplied text for a top-level `@ cli` annotation requiring package argument planning.
///
/// Recognizes dedicated `Cli` syntax and braced annotations whose parser-canonicalized name is
/// `cli`; a textual mention in a comment is not enough. It scans annotations on any top-level
/// statement, without checking that the annotation is on a valid entry. The package analyzer
/// owns that validation and binds operands/options from the host arguments.
///
/// Root CLI analysis requires `@ cli`, so stray `@ option`/`@ operand` annotations alone do not
/// select this route. This predicate does not discover mounted command surfaces on its own.
///
/// Like the import probe, it uses the product-default reader, not source/session locale, and
/// returns false for peeling/pack failure or no recovered program. A recovered match is accepted
/// despite lex/parse diagnostics; false does not establish absence under another reader. `name`
/// labels peeling only, no source file is read, and only default-pack caches may be populated.
#[cfg_attr(not(test), allow(dead_code))]
#[cfg(feature = "runner")]
pub(crate) fn source_declares_cli_entry(name: &str, source: &str) -> bool {
    let Ok(peeled) = radix::module::driver::peel_raw_source(name, source) else {
        return false;
    };
    // Routing uses the product default, not the peeled locale. If the pack is unavailable,
    // do not guess a fallback spelling; the execution path still owns the actual diagnostic.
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

/// Borrow and print [`RunSourceError`] diagnostics to the real process stderr.
///
/// `Frontend` diagnostics are cloned, normalized to one LOCALE002 record per file ahead of
/// other diagnostics, and passed to the plain renderer used by `faber check`. Relative order
/// within retained notes and within other diagnostics is preserved. MIR and stepper errors
/// print only `error: ` followed by their message, in producer order, not the full structured
/// diagnostic. Empty vectors print nothing.
///
/// This does not write through the script host, load a message locale, mutate the supplied
/// error, classify status, or exit. The caller chooses whether and how to terminate.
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

/// Classify a failed run as an integer process status, without printing or terminating.
///
/// `Frontend` uses the product diagnostic classifier: only error-severity diagnostics count;
/// usage, configuration, and source-data classes take priority over other classes, including
/// explicit statuses carried by package runtime diagnostics. Empty or warning-only vectors
/// still yield `exit_status::FAILURE` (1), since this function classifies failure, not success.
/// `Stepper` uses only the first runner error's runtime exit class, or 1 for an empty vector.
/// `Mir` always yields 1, regardless of vector contents.
///
/// This does not classify successful interpreted exits; convert those with [`raw_exit_code`].
/// Diagnostic classification and rendering are separate and need not inspect the same order.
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

/// Interpret named source with real stdio, returning only for a successful zero status.
///
/// Uses [`run_named`]'s default session and routing rules. A returned nonzero program status
/// (including an abort) terminates the embedding process with that status; it is not printed
/// as a `RunSourceError`. An ordinary execution error is printed by [`print_run_source_error`]
/// and passed through [`status_for_run_source_error`] to `std::process::exit`. This is the
/// command-line evaluation policy; the REPL instead uses [`interpret_source`] to discard statuses.
///
/// Process exit bypasses Rust destructors in the caller. Package scratch guards have already
/// run while returning/unwinding out of `run_named`. There is no execution deadline or rollback.
///
/// # Panics
/// Propagates non-trap panics as `run_named` does rather than converting them to process statuses.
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
