//! Interpreter-backed orchestration for inline and named source in the `faber` binary.
//!
//! Under `runner`, this adapter takes UTF-8 source, a diagnostic/path identity, a session, and a
//! mutable host; it returns a process-style status or `RunSourceError`. The module/program APIs
//! exposed through `radix` own analysis, coherent HIR and its side tables, MIR lowering and
//! validation, and interpretation. No IR escapes here, and no target source is emitted. Command
//! policy and JIT selection live in `commands::run`; exit/abort interception lives in `trap`.
//!
//! Routing probes parse the supplied text with the product-default reader, independently of
//! session/frontmatter locale. A detected top-level non-kernel import or `@ cli` root selects
//! package linking and CLI planning. The package route rereads an existing named file, otherwise
//! writes the supplied text to a temporary `main.fab`; the plain route always uses the supplied
//! text. Callers naming an existing file must keep its contents consistent with `source`.
//! Probes are hints, not admission checks: the selected service still analyzes and validates.
//!
//! `Ok(status)` includes nonzero program exits and aborts. Ordinary preparation/runtime failures
//! return `Err` without printing, while non-trap panics resume unwinding. Abort first attempts a
//! host stderr report. Scratch cleanup is best-effort on return/unwind; preparation can read
//! libraries, manifests, and locale data and populate caches. Host effects are not rolled back.
//! Native routes use the shared dispatcher rather than the inner host's route override and may
//! affect real resources, so this is not a sandbox. No execution budget is installed. The explicit
//! reporting/exiting helpers additionally write stderr or terminate the embedding process.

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
/// `StdioHost` exposes real process effects; this adapter wraps a host to intercept nonreturning
/// exit/abort calls, not to restrict its other effects. Plain-route failures preserve the module
/// runner's error variant. All package-route diagnostics become `RunSourceError::Frontend`, even
/// for execution failures, so that variant alone is not proof that nothing ran.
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
/// Normal unit completion yields [`ExitCode::SUCCESS`]. Explicit
/// `process.exit_process(code)` (or the `exi` builtin) yields the low eight bits of its signed
/// process status, including for negative inputs. An abort yields the runtime contract's
/// reason-based exit class (70 for an ordinary program abort). A normal signed integer entry
/// result is truncated to `i32` by the runner and takes the same host-exit path. On the package
/// route, a declared CLI exit status applies after a non-integer entry result; an integer return
/// takes priority over it. No entry value is otherwise returned.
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

/// Like [`run_source`], but with a caller-supplied diagnostic identity and possible entry path.
///
/// Creates a fresh [`Session`] with the product-default English reader, the frontmatter pack
/// loader, and a discovered development locale root when available. Its configured target is
/// `HirTypeScript`, but execution still follows the MIR interpreter, not a TypeScript emitter.
/// Callers supplying their own configuration or device policy use [`run_with_session`]. This
/// convenience route passes `DeviceSelection::Auto` without constructing a device dispatcher.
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
/// `selection` is forwarded only to the package route. Reference/CPU selections there request
/// host-form kernel lowering; the package runner's admission checks still refuse GPU execution.
/// Plain execution uses the session's kernel-lowering policy; this adapter does not reconcile
/// that policy with `selection`. Callers needing host kernels on both routes must configure the
/// session as well as the selection. Only `session.config` crosses the package boundary: that
/// route does not reuse the supplied session's analysis/import caches.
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

    // Runner errors return normally from the closure; only exit/abort unwinds produce a trapped
    // status. Preserve the error path before accepting the catcher's normal-completion status.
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

/// Print [`RunSourceError`] diagnostics to stderr. Front-end diagnostics use
/// the same renderer as `faber check`, with LOCALE002 notes normalized to one
/// per file ahead of the errors they explain; MIR and stepper errors print only their message
/// text prefixed with `error:`, not their structured issue/span/arguments. The caller retains
/// ownership and chooses exit status separately; no process exit or locale-pack loading occurs.
/// Empty error vectors print nothing.
///
/// # Panics
/// Standard stderr printing can panic if writing fails; no fallback renderer is installed.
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

/// Interpret named source, deliberately discarding every successful process-style status.
///
/// Embedders that need the status call [`run_named`] directly. Any successful status, including a
/// trapped nonzero exit or abort, becomes `Ok(())`; only `Err` remains a failure on this interface.
/// The REPL uses this policy so a script exit does not exit the interactive process. Each call
/// still analyzes and executes the whole source afresh; it supplies no persistent interpreter
/// environment. Host effects, path routing, and scratch behavior are the same as `run_named`.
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
/// In particular, this is not a library-safe error handler: even an error classified with an
/// explicit zero `exit_status` terminates the process through the error arm.
///
/// # Panics
/// Propagates non-trap panics as `run_named` does; diagnostic stderr printing can also panic.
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
