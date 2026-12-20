//! Product-side rewriting/writing of compiler artifacts and presentation of diagnostics.
//!
//! Compiler services supply `Output`, target identity, and diagnostics. Callers must establish
//! compilation success and pair source with its actual target: these helpers neither analyze
//! HIR, lower MIR, nor check target availability. Formatting then linting can replace text,
//! but this module does not re-analyze those replacements. `commands::emit` and package command
//! adapters decide whether to request these optional effects and what to do with the result.
//!
//! Rewriting is best effort: tool failures warn on stderr and retain the last successful source.
//! Direct formatter/linter APIs instead return errors. Tools use literal argv and the ambient
//! environment/configuration, not a shell or sandbox; Rust linting creates a temporary Cargo
//! project. Tool execution has no deadline or output bound and may block; best effort describes
//! error recovery, not a time limit. Artifact writers create parents and overwrite without
//! rollback, exiting on I/O failure except for broken pipes. Binary EVM output has a separate
//! verbatim write path.
//!
//! Diagnostic helpers write stderr without changing diagnostic severity or choosing a command's
//! final exit status. Locale-note suppression may read current source files. Expanded rendering
//! can exit on a bad supplied pack, and the explain footer has a process-wide one-print latch.
//! Callers supply the rendering pack after resolving message-locale policy. Footer eligibility
//! separately probes the embedded English diagnostic help, not the supplied rendering pack.

use radix::module::Output;
use radix::module::codegen::Target;
use radix::services::DiagnosticMode;
use std::path::Path;
use std::{fs, io};

/// Run Faber-owned post-processing over emitted target source: formatting
/// first, then linting, so the linter sees formatted code.
///
/// Both steps are best effort. A tool that is missing, cannot be spawned, or
/// exits non-zero prints a warning on stderr and leaves the code as it was;
/// targets with no tool configured pass through unchanged. A failed lint preserves successful
/// formatting, rather than restoring the original input. With both flags false the input is
/// returned untouched. Tool output is not semantically validated; the eslint fallback only
/// validates its JSON wrapper before using the replacement. A successful empty replacement is
/// accepted, so these flags must not be treated as a fail-closed artifact check. `target` must
/// identify the source's actual language; no source/target consistency or backend-availability
/// check occurs here. A tool can block indefinitely even though reported failures are nonfatal.
#[must_use]
pub fn postprocess_code(mut code: String, target: Target, format: bool, linter: bool) -> String {
    if format {
        match format_generated_code(target, &code) {
            Ok(formatted) => code = formatted,
            Err(err) => {
                eprintln!("warning: formatting failed: {err}");
            }
        }
    }

    if linter {
        match lint_generated_code(target, &code) {
            Ok(fixed) => code = fixed,
            Err(err) => {
                eprintln!("warning: linter failed: {err}");
            }
        }
    }

    code
}

/// Write an emitted artifact, applying Faber-owned post-processing for text
/// outputs when requested.
///
/// Terminates the process (`exit_cant_create`) when the artifact's directories
/// cannot be created or the file cannot be written. Broken-pipe writes are
/// ignored. Existing files are overwritten without an atomic replacement or
/// rollback guarantee.
///
/// `target` selects tools and must agree with `output`; no agreement check is made.
/// Conversion uses `radix::services::output_code`. In particular, Cranelift
/// object/JIT outputs convert to empty text, so callers must handle those payloads elsewhere.
/// Parent directories are created before postprocessing, even if a later tool attempt fails;
/// with both rewrite flags false no external formatter/linter is invoked.
pub fn write_output_artifact(
    path: &Path,
    output: Output,
    target: Target,
    format: bool,
    linter: bool,
) {
    ensure_artifact_parent(path);

    let code = postprocess_code(radix::services::output_code(output), target, format, linter);
    write_artifact_contents(path, code);
}

/// Drop LOCALE002 wrong-locale notes for sources that declare a locale.
///
/// WHY: the package and eval routes assemble their diagnostics inside the
/// compiler driver, whose per-module analysis sees only the peeled body — the
/// `+++` frontmatter is gone by the time the note is produced, so a source
/// that declares `locale` can still draw a note claiming it has none. The
/// note is advisory and the SEM errors already report the misread symbols, so
/// suppression is the honest fix. A locale selected only by manifest or
/// `--locale` (invisible in the file) is not detected here and keeps the note.
///
/// Only the exact code/issue pair is considered. Each distinct diagnostic file name is probed
/// at most once per call, using its current disk contents rather than any compiled snapshot.
/// Unreadable/non-file labels retain their notes. Other diagnostics and their order are unchanged.
/// This is separate from deduplicating LOCALE002 notes: it does not collapse repeated notes for
/// an undeclared file or change the locale used to compile any source. Declaration is a
/// frontmatter fact: even an invalid-typed or unavailable locale value counts when the key is
/// present in parseable frontmatter; this does not prove the declared pack can be loaded.
#[must_use]
pub fn drop_declared_locale002_notes(
    diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
) -> Vec<radix::module::diagnostics::Diagnostic> {
    let mut checked_files: std::collections::BTreeMap<String, bool> =
        std::collections::BTreeMap::new();
    diagnostics
        .into_iter()
        .filter(|diagnostic| {
            let is_wrong_locale_note = diagnostic.diagnostic_id()
                == Some(radix::module::diagnostics::DiagnosticId::SourceReadsAsOtherLocale)
                || (diagnostic.code == Some("LOCALE002")
                    && diagnostic.issue() == Some("source_reads_as_other_locale"));
            if !is_wrong_locale_note {
                return true;
            }
            let declares = checked_files
                .entry(diagnostic.file.clone())
                .or_insert_with(|| file_declares_locale(&diagnostic.file));
            !*declares
        })
        .collect()
}

/// Whether the file on disk declares a reader locale in its frontmatter. A
/// path that is not a readable file answers `false`, so its note is kept
/// rather than suppressed on a guess. A successfully peeled, parseable `locale` key suffices;
/// its value need not name a loadable pack or even have string type.
fn file_declares_locale(file: &str) -> bool {
    let path = std::path::Path::new(file);
    if !path.is_file() {
        return false;
    }
    std::fs::read_to_string(path)
        .is_ok_and(|source| radix::services::source_declares_locale(file, &source))
}

/// One diagnostic in normal mode: a compact identity, except that a package
/// (`PKG001`) refusal renders its reader-pack row, so the cause and the next
/// action (tool, path, tool output) reach the user instead of a bare issue
/// name. A `PKG001` diagnostic without a row for its issue stays compact, and
/// every other coded diagnostic keeps the compact identity. Any pack-rendering error is ignored
/// in favor of the compact renderer; normal-mode presentation must not hide the diagnostic
/// merely because a localized row cannot be rendered.
/// Whether `diag` belongs to the package diagnostic family.
pub fn is_package_diagnostic(diag: &radix::module::diagnostics::Diagnostic) -> bool {
    diag.diagnostic_id()
        .is_some_and(radix::module::diagnostics::DiagnosticId::is_package_diagnostic)
}

fn is_host_refusal(diag: &radix::module::diagnostics::Diagnostic) -> bool {
    diag.diagnostic_id() == Some(radix::module::diagnostics::DiagnosticId::EngineRefused)
}

pub(crate) fn render_normal(
    diag: &radix::module::diagnostics::Diagnostic,
    pack: Option<&radix::module::locale::LocalePack>,
) -> String {
    if is_host_refusal(diag) {
        return pack
            .and_then(|pack| crate::engine_route::render_with_pack(diag, pack))
            .unwrap_or_else(|| crate::engine_route::render(diag));
    }
    if let Some(pack) = pack
        && is_package_diagnostic(diag)
        && let Ok(rendered) = radix::module::diagnostics::render_plain_with_pack(diag, pack)
    {
        return rendered;
    }
    radix::module::diagnostics::render_plain(diag)
}

/// One host refusal in diagnostics mode: the expanded developer record (phase, file, span, and
/// fix ownership) with the pack's static help replaced by guidance for the binary actually
/// rendering them. Without a supplied pack the embedded English pack renders it, mirroring the
/// compact engine-route fallback. A pack without the host row keeps the compact rendering
/// rather than dropping the refusal detail.
pub fn render_expanded_host_refusal(
    diag: &radix::module::diagnostics::Diagnostic,
    pack: Option<&radix::module::locale::LocalePack>,
) -> String {
    let expanded = match pack {
        Some(pack) => crate::engine_route::render_expanded_with_pack(diag, pack),
        None => crate::package::embedded_conversion_locale_pack("en")
            .ok()
            .and_then(|pack| crate::engine_route::render_expanded_with_pack(diag, &pack)),
    };
    expanded.unwrap_or_else(|| render_normal(diag, pack))
}

/// Print diagnostics using Faber-owned presentation.
///
/// Writes stderr in input order. Normal mode uses compact identities, except package refusals
/// whose issue can be rendered with the supplied diagnostic locale pack. `None` uses the shared
/// renderer without a pack; no rendering locale is selected from the environment or package.
/// Footer eligibility independently consults embedded English diagnostic help. This does not
/// choose a final exit status or apply a warning policy. Callers that need LOCALE002 suppression
/// must do it before printing; this function neither filters nor deduplicates its input.
///
/// Expanded mode renders the batch, then considers its first error for an explain footer. At
/// most one footer is printed per process, not per invocation. An empty batch prints nothing.
/// A host refusal in the batch renders as the expanded engine-route record (embedded English
/// pack when none is supplied, feature-aware help); the rest of the batch keeps the expanded
/// rendering above. A supplied pack that fails expanded rendering prints an error and terminates
/// the process (`exit_software`); normal rendering falls back to compact text instead.
pub fn print_diagnostics(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    mode: DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) {
    if mode == DiagnosticMode::Diagnostics && diagnostics.iter().any(is_host_refusal) {
        for diag in diagnostics {
            if is_host_refusal(diag) {
                eprintln!(
                    "{}",
                    render_expanded_host_refusal(diag, diagnostics_locale_pack)
                );
            } else {
                print_diagnostics(std::slice::from_ref(diag), mode, diagnostics_locale_pack);
            }
        }
        return;
    }
    if mode != DiagnosticMode::Diagnostics {
        for diag in diagnostics {
            eprintln!("{}", render_normal(diag, diagnostics_locale_pack));
        }
        return;
    }
    if diagnostics.is_empty() {
        return;
    }
    match diagnostics_locale_pack {
        Some(pack) => match radix::module::diagnostics::render_expanded_diagnostics_with_pack(
            diagnostics,
            pack,
        ) {
            Ok(rendered) => eprintln!("{rendered}"),
            Err(err) => {
                eprintln!("error: failed to render reader-pack diagnostics: {err}");
                crate::exit_status::exit_software();
            }
        },
        None => eprintln!(
            "{}",
            radix::module::diagnostics::render_expanded_diagnostics(diagnostics)
        ),
    }
    print_explain_footer(diagnostics);
}

/// Render a pure warning-only diagnostic batch into the exact stderr string produced by
/// [`print_diagnostics`] (including trailing newline), returning `None` for empty, error-bearing,
/// fix-carrying, or host-refusal batches so L1 replay fails closed.
pub fn render_warning_replay_text(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    mode: DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) -> Option<String> {
    if diagnostics.is_empty()
        || diagnostics.iter().any(|diag| {
            diag.is_error()
                || diag.severity != radix::module::diagnostics::Severity::Warning
                || !diag.fixes.is_empty()
                || is_host_refusal(diag)
        })
    {
        return None;
    }
    if mode != DiagnosticMode::Diagnostics {
        let mut out = String::new();
        for diag in diagnostics {
            out.push_str(&render_normal(diag, diagnostics_locale_pack));
            out.push('\n');
        }
        return Some(out);
    }
    let mut rendered = match diagnostics_locale_pack {
        Some(pack) => {
            radix::module::diagnostics::render_expanded_diagnostics_with_pack(diagnostics, pack)
                .ok()?
        }
        None => radix::module::diagnostics::render_expanded_diagnostics(diagnostics),
    };
    rendered.push('\n');
    Some(rendered)
}

/// Whether `diag` is a package refusal (`PKG001` with an issue) that has no
/// reader-pack row. The shared expanded renderer prints no message for it, so
/// its own message is the report.
pub(crate) fn package_refusal_without_row(
    diag: &radix::module::diagnostics::Diagnostic,
    pack: Option<&radix::module::locale::LocalePack>,
) -> bool {
    if !is_package_diagnostic(diag) {
        return false;
    }
    let is_envelope = matches!(
        diag.diagnostic_id(),
        Some(
            radix::module::diagnostics::DiagnosticId::PackageBuildFailed
                | radix::module::diagnostics::DiagnosticId::PackageFeatureNotYet
        )
    );
    if is_envelope {
        // Issue-less package build failures already keep their prose in render_plain;
        // issue-bearing envelope refusals lack a dedicated pack row and rely on compact prose.
        return diag.issue().is_some();
    }
    !pack.is_some_and(|pack| {
        diag.diagnostic_id()
            .is_some_and(|id| pack.diagnostics.contains_key(id.code()))
    })
}

/// Print diagnostics for a command whose compact form already carries the
/// message of every diagnostic (`compact`). In expanded mode the shared
/// renderer prints what it can; the package refusals it prints no message for
/// go through `compact` instead, so the message is never lost.
///
/// The callback is invoked once in either mode, even for an empty slice. In expanded mode it
/// receives only rowless package refusals, after the expanded batch and any explain footer;
/// order is stable within each partition, not across them. The callback owns its output/effects.
/// Pack loading and expanded-render failure behavior are the same as `print_diagnostics`.
/// `None` treats every package diagnostic carrying an issue as rowless; the callback must
/// preserve its message if compact coded identities would otherwise omit it.
pub fn print_diagnostics_or_compact(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    mode: DiagnosticMode,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
    compact: impl Fn(&[radix::module::diagnostics::Diagnostic]),
) {
    if mode != DiagnosticMode::Diagnostics {
        compact(diagnostics);
        return;
    }
    // Only issue-bearing package refusals need the compact callback's message fallback.
    // Keep the other diagnostics together so expanded rendering and its footer remain one batch.
    let (message_only, expanded): (Vec<_>, Vec<_>) = diagnostics
        .iter()
        .cloned()
        .partition(|diag| package_refusal_without_row(diag, diagnostics_locale_pack));
    print_diagnostics(&expanded, mode, diagnostics_locale_pack);
    // Write rowless refusals separately rather than rendering their coded identity twice. Their
    // relative order is retained, but they move after the expanded batch and its optional footer.
    compact(&message_only);
}

/// Process-wide footer latch; later command/report batches do not reset it.
static EXPLAIN_FOOTER_PRINTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The `faber explain` query for the first error in `diagnostics`: its
/// `CODE.issue`, or its `CODE` when the issue has no row of its own. `None`
/// when `faber explain` has nothing to say about it. The first candidate
/// with an embedded explain row wins, so the footer never names a query that
/// would answer "unknown diagnostic". This probes the embedded default (`en`) pack even if
/// diagnostics were rendered with another pack; lookup/load errors suppress the candidate.
fn explain_footer_query(diagnostics: &[radix::module::diagnostics::Diagnostic]) -> Option<String> {
    let first_error = diagnostics.iter().find(|diag| diag.is_error())?;
    let code = first_error.effective_code()?;
    if radix::module::diagnostics::is_flat_diagnostic_code(code) {
        return matches!(
            crate::diagnostic_explain::lookup_embedded_diagnostic(code, None),
            Ok(Some(_))
        )
        .then(|| code.to_owned());
    }
    let issue_query = first_error.issue().map(|issue| format!("{code}.{issue}"));
    [issue_query, Some(code.to_owned())]
        .into_iter()
        .flatten()
        .find(|query| {
            matches!(
                crate::diagnostic_explain::lookup_embedded_diagnostic(query, None),
                Ok(Some(_))
            )
        })
}

/// Print `explain: faber explain <CODE>.<issue>` for the first error, once
/// per process, on stderr. Only the first error is considered, with issue-specific help tried
/// before code-level help. An unexplainable first error leaves the latch clear for a later
/// batch; this does not search later errors in the current batch.
pub(crate) fn print_explain_footer(diagnostics: &[radix::module::diagnostics::Diagnostic]) {
    let Some(query) = explain_footer_query(diagnostics) else {
        return;
    };
    if !EXPLAIN_FOOTER_PRINTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        eprintln!("explain: faber explain {query}");
    }
}

/// Failure before or during emission of a MIR document.
#[cfg(feature = "run")]
#[derive(Debug)]
pub enum MirDocumentEmitError {
    /// Source preparation, lowering, validation, or encoding failed.
    Source(Vec<String>),
    /// The document could not be written to its sink.
    Output(io::Error),
}

/// Lower a source document and write its canonical MIR section to the selected sink.
///
/// # Errors
/// Returns source diagnostics or an output I/O error; source errors write nothing.
#[cfg(feature = "run")]
pub fn emit_mir_document(
    name: &str,
    source: &str,
    config: radix::module::Config,
    path: Option<&Path>,
    stdout: &mut impl io::Write,
) -> Result<(), MirDocumentEmitError> {
    emit_mir_document_with_options(name, source, config, path, false, stdout)
}

/// Emit canonical validated MIR with optional self-contained arena encoding.
#[cfg(feature = "run")]
pub fn emit_mir_document_with_options(
    name: &str,
    source: &str,
    config: radix::module::Config,
    path: Option<&Path>,
    arena: bool,
    stdout: &mut impl io::Write,
) -> Result<(), MirDocumentEmitError> {
    let text = radix::services::mir_output_for_source_with_arena(name, source, config, arena)
        .map_err(MirDocumentEmitError::Source)?;
    write_document_artifact(path, stdout, &text).map_err(MirDocumentEmitError::Output)
}

/// Write an already-rendered document to a file or to the supplied stdout sink.
///
/// # Errors
/// Returns an I/O error if a directory or output cannot be written.
#[cfg(feature = "run")]
fn write_document_artifact(
    path: Option<&Path>,
    stdout: &mut impl io::Write,
    text: &str,
) -> io::Result<()> {
    match path {
        Some(path) => {
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, text)
        }
        None => stdout.write_all(text.as_bytes()),
    }
}

/// Write a text artifact, creating parent directories as needed. Terminates
/// the process (`exit_cant_create`) when a directory cannot be created or the
/// file cannot be written, except that broken pipes are ignored. Writes the supplied UTF-8
/// bytes exactly, with no postprocessing or newline insertion. Existing files are overwritten;
/// neither replacement atomicity nor recovery of previous contents is guaranteed. This sink is
/// suitable for reflection JSON and other already-rendered text, not only generated source.
pub fn write_text_artifact(path: &Path, text: &str) {
    ensure_artifact_parent(path);
    write_artifact_contents(path, text);
}

/// Create the artifact's parent directories. An artifact that cannot be
/// placed has no fallback location, so failure exits the process.
fn ensure_artifact_parent(path: &Path) {
    if let Some(parent) = path.parent() {
        if parent.as_os_str().is_empty() {
            return;
        }
        fs::create_dir_all(parent).unwrap_or_else(|err| {
            eprintln!(
                "error: failed to create output directory '{}': {}",
                parent.display(),
                err
            );
            crate::exit_status::exit_cant_create();
        });
    }
}

/// Write the bytes, exiting the process on failure. A broken pipe is not a
/// failure: it means the reader of the stream went away (an artifact written
/// to a pipe such as `/dev/stdout` piped into `head`), and there is nothing
/// further to report.
fn write_artifact_contents(path: &Path, contents: impl AsRef<[u8]>) {
    match fs::write(path, contents) {
        Ok(()) => {}
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {}
        Err(err) => {
            eprintln!("error: failed to write '{}': {}", path.display(), err);
            crate::exit_status::exit_cant_create();
        }
    }
}

/// Run the appropriate formatter for generated target code, if available.
///
/// Rust source goes through `rustfmt`, Go through `gofmt`, and TypeScript
/// through `prettier` (or `deno fmt` after any prettier failure). Every other
/// target passes through unchanged: no formatter is wired up for it, so the
/// emitter's own layout is the shipped layout. Tools receive source on stdin and run with
/// the caller's working directory/environment; successful stdout is decoded lossily as UTF-8.
/// A successful empty stdout is accepted as empty source.
///
/// # Errors
///
/// Returns a string for spawn, stdin, wait, or nonzero-exit failure. TypeScript discards the
/// prettier error before trying Deno, so only the fallback's error is returned if both fail.
/// Tool stderr on success is discarded, and there is no timeout or output-size limit.
pub fn format_generated_code(target: Target, code: &str) -> Result<String, String> {
    match target {
        Target::HirRust => run_formatter("rustfmt", &["--edition", "2021"], code),
        Target::HirGo => run_formatter("gofmt", &[], code),
        Target::HirFaber
        | Target::HirSwift
        | Target::HirPython
        | Target::HirC
        | Target::HirFhir
        | Target::MirStepper
        | Target::MirWasm
        | Target::MirClif
        | Target::MirMetal
        | Target::MirScena
        | Target::MirAmd => Ok(code.to_string()),
        Target::HirTypeScript => format_typescript_code(code),
    }
}

/// Run a linter with auto-fix on generated target code where possible.
///
/// Rust source goes through `cargo clippy --fix` in a throwaway Cargo project, and TypeScript
/// through `biome` or, when Biome fails, `eslint --fix-dry-run`. Every other target passes
/// through unchanged: no linter is wired up for it. Commands inherit the caller's environment
/// and may consult tool configuration. Rust's temporary crate has no generated-program
/// dependencies, so a dependency-bearing artifact can fail there even if its real build passed.
/// Linting is an optional rewrite, not a compiler correctness check.
///
/// # Errors
///
/// Returns a string for process/pipe failures, a nonzero tool status, Rust temporary-project
/// creation/read failures, or unusable eslint JSON. A failed Biome attempt is discarded before
/// eslint is tried; cleanup failures only warn when cleanup is attempted.
pub fn lint_generated_code(target: Target, code: &str) -> Result<String, String> {
    match target {
        Target::HirRust => lint_rust_code(code),
        Target::HirFaber
        | Target::HirGo
        | Target::HirSwift
        | Target::HirPython
        | Target::HirC
        | Target::HirFhir
        | Target::MirStepper
        | Target::MirWasm
        | Target::MirClif
        | Target::MirMetal
        | Target::MirScena
        | Target::MirAmd => Ok(code.to_string()),
        Target::HirTypeScript => lint_typescript_code(code),
    }
}

/// Prefer prettier, then try Deno after any error, including nonzero status or pipe failure.
/// The first successful stdout wins; the fallback masks prettier's error if both fail.
fn format_typescript_code(code: &str) -> Result<String, String> {
    if let Ok(formatted) = run_formatter("prettier", &["--parser", "typescript"], code) {
        return Ok(formatted);
    }
    run_formatter("deno", &["fmt", "--ext", "ts", "-"], code)
}

/// Prefer Biome stdout, falling back to eslint after any failed Biome invocation. Eslint
/// reports JSON instead of source, so its successful output still needs schema checks before
/// it can replace the artifact. Neither route writes a generated source file directly.
fn lint_typescript_code(code: &str) -> Result<String, String> {
    if let Ok(fixed) = run_formatter(
        "biome",
        &["check", "--apply", "--stdin-file-path", "main.ts"],
        code,
    ) {
        return Ok(fixed);
    }

    let eslint_output = run_formatter(
        "eslint",
        &[
            "--fix-dry-run",
            "--stdin",
            "--stdin-filename",
            "main.ts",
            "--format",
            "json",
        ],
        code,
    )?;

    parse_eslint_output(code, &eslint_output)
}

/// Unwrap eslint's `--format json` reply for one stdin file into the fixed
/// source. Exactly one object result is required because exactly one source was piped in.
/// Missing `output` means no fix and retains `code`; present non-string output is an error.
/// This validates only the wrapper shape, not eslint messages or the replacement source.
fn parse_eslint_output(code: &str, eslint_output: &str) -> Result<String, String> {
    let results = serde_json::from_str::<serde_json::Value>(eslint_output.trim())
        .map_err(|err| format!("eslint returned invalid JSON: {err}"))?;
    let results = results
        .as_array()
        .ok_or_else(|| "eslint JSON output must be an array".to_string())?;
    let result = match results.as_slice() {
        [] => return Err("eslint JSON output contained no file result".to_string()),
        [result] => result,
        _ => {
            return Err(format!(
                "eslint JSON output contained {} file results; expected exactly one",
                results.len()
            ));
        }
    };
    let result = result
        .as_object()
        .ok_or_else(|| "eslint JSON file result must be an object".to_string())?;

    // Do not fall back to the original source for malformed tool output: that would report
    // success despite an unusable reply. Only an absent `output` has eslint's no-fix meaning.
    match result.get("output") {
        Some(output) => output
            .as_str()
            .map(ToOwned::to_owned)
            .ok_or_else(|| "eslint JSON output field was not a string".to_string()),
        // ESLint omits `output` when --fix-dry-run made no changes. In that
        // case the original source is already the fixed source.
        None => Ok(code.to_owned()),
    }
}

/// Lint Rust by letting `cargo clippy --fix` rewrite a throwaway cargo
/// project that holds the generated code: clippy fixes only within a crate,
/// so the code becomes one for the duration of the lint and the fixed
/// `main.rs` is read back. Cleanup is attempted after process failure and after a successful
/// read, but setup failures or a failed read can leave temporary output behind.
fn lint_rust_code(code: &str) -> Result<String, String> {
    use std::process::Command;

    let (temp_dir, main_rs) = write_temp_rust_project_in(&std::env::temp_dir(), code)?;

    let output = Command::new("cargo")
        .args([
            "clippy",
            "--fix",
            "--allow-dirty",
            "--allow-staged",
            "--allow-no-vcs",
            "--quiet",
            "--",
            "-D",
            "warnings",
        ])
        .current_dir(&temp_dir)
        .output();

    match output {
        Ok(output) if output.status.success() => {
            let fixed = std::fs::read_to_string(&main_rs)
                .map_err(|e| format!("failed to read fixed code: {e}"))?;
            cleanup_temp_dir(&temp_dir);
            Ok(fixed)
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
            cleanup_temp_dir(&temp_dir);
            Err(format!(
                "cargo clippy --fix exited with status {}: {stderr}",
                output.status
            ))
        }
        Err(e) => {
            cleanup_temp_dir(&temp_dir);
            Err(format!(
                "failed to run cargo clippy: {e} (is clippy installed?)"
            ))
        }
    }
}

/// Create the lint temp root through the shared exclusive-create retry
/// mechanism — never `create_dir_all` on a predictable name, so a preplanted
/// directory or symlink at a candidate name is neither written through nor
/// clobbered. Returns the owned root and its `src/main.rs` path. This creates a bare 2021
/// binary crate with no dependencies, and does not remove a partial tree on setup failure.
fn write_temp_rust_project_in(
    parent: &std::path::Path,
    code: &str,
) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    use std::fs;

    let temp_dir = crate::package::unique_temp_sibling(parent, "faber-lint")
        .map_err(|err| format!("failed to create temp src dir: {}", err.message))?;
    let src_dir = temp_dir.join("src");

    fs::create_dir(&src_dir).map_err(|e| format!("failed to create temp src dir: {e}"))?;

    let main_rs = src_dir.join("main.rs");
    fs::write(&main_rs, code).map_err(|e| format!("failed to write temp main.rs: {e}"))?;

    let cargo_toml = temp_dir.join("Cargo.toml");
    fs::write(
        &cargo_toml,
        "[package]\nname = \"lint-target\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
    )
    .map_err(|e| format!("failed to write Cargo.toml: {e}"))?;

    Ok((temp_dir, main_rs))
}

/// Remove the lint project. A failure to clean up is only warned about: the
/// lint result is already decided, and a leftover temp directory must not
/// change it.
fn cleanup_temp_dir(path: &std::path::Path) {
    if let Err(err) = std::fs::remove_dir_all(path) {
        eprintln!(
            "warning: failed to remove temporary lint directory '{}': {err}",
            path.display()
        );
    }
}

/// Pipe `input` through one formatter command and return its stdout. The
/// child's stderr is captured so a failing tool can say why, and the error
/// message names the command so a missing tool explains itself. Commands use ambient tool
/// lookup/configuration with literal argv and no shell. Stdin is closed after the write so
/// tools that wait for EOF can finish; successful stdout uses lossy UTF-8 decoding. There is
/// no timeout or output-size limit, and input is written synchronously before stdout/stderr are
/// drained, so this is not a streaming protocol and does not provide a general guarantee against
/// pipe backpressure. If writing stdin fails, the child is killed and reaped before returning.
fn run_formatter(cmd: &str, args: &[&str], input: &str) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not spawn {cmd}: {e} (is it installed?)"))?;

    {
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open stdin".to_string())?;
        let write_result = stdin.write_all(input.as_bytes());
        drop(stdin);
        if let Err(err) = write_result {
            // The child may still be running after closing stdin (or may be blocked writing
            // output). Stop and reap it before returning the pipe error.
            drop(child.kill());
            drop(child.wait());
            return Err(format!("failed to write to {cmd} stdin: {err}"));
        }
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed to wait for {cmd}: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{cmd} failed: {}", stderr.trim()));
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
#[path = "postprocess_test.rs"]
mod tests;
