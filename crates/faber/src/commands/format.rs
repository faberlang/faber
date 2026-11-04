//! Product workflow for `faber format` and shared source-rewrite policy.
//!
//! The driver `reemit_faber` owns analysis, coherent HIR/presentation handling, source re-emission,
//! and its preservation checks. This module supplies paths, reader sessions, optional wrap width,
//! original frontmatter, and command modes. Formatting retains each file's reader surface:
//! frontmatter, then package locale, then product default `en`. Explicit reader conversion is
//! dispatched by `commands/convert.rs`, which shares the single-document and reporting helpers
//! here.
//!
//! Inputs are complete UTF-8 documents and optional filesystem context. Successful helpers return
//! complete documents ready for comparison/write/stdout, not just emitted bodies. The compiler
//! driver keeps HIR, presentation, and semantic arenas coherent internally; this layer never
//! recombines them. Formatting keeps the raw frontmatter prefix — re-labelling a legacy bare
//! `+++` pair only when stream sections follow it; conversion updates its locale to
//! match the output surface. Changed width wrapping is accepted only if another re-emission
//! produces the same canonical body. This equality check is the implemented guard, not a general
//! proof of semantic equivalence for arbitrary text.
//!
//! Default/check mode reports drift and writes nothing; stdout/stdin modes emit one document.
//! Write mode applies only successfully rewritten, changed files via direct writes, not atomic
//! replacement or a batch transaction. Diagnostics go to stderr; per-file failures are counted
//! while later files continue. Refusal status wins over drift or write-failure status. Each file
//! also reconfigures ambient library-home policy so earlier inputs cannot choose its import
//! environment. Without `hir-faber`, single-document helpers print unavailability and return its
//! status. Path discovery and reporting are also reused by `field_modifier_codemod`, whose
//! insertion-only service does not use the HIR emitter.

use faber_cli::exit_status;
use radix::module::codegen::Target;
use radix::module::driver::{Config, Session, peel_raw_source, split_frontmatter};
use std::fs;
use std::io::Read;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// Normalized formatter inputs; callers should preserve clap's exclusive mode constraints.
///
/// With no mode flag, the command reports files that would change and exits 1 on drift. Direct
/// callers that bypass clap get stdin first, then stdout; otherwise `check` or an unset `write`
/// selects report-only mode. The record itself does not enforce exclusivity.
#[derive(Debug, Clone)]
pub struct FormatCommand {
    /// Select compact or expanded compiler diagnostics; does not change the source reader locale.
    pub diagnostic_mode: radix::services::DiagnosticMode,
    /// Files/directories to format; empty uses the current directory unless `stdin` is selected.
    pub paths: Vec<PathBuf>,
    /// Explicit report-only mode; does not write successfully formatted output.
    pub check: bool,
    /// Print one resolved file with no report summary; multiple files are refused.
    pub stdout: bool,
    /// Write changed files in place; false defaults to reporting rather than mutation.
    pub write: bool,
    /// Read one document from stdin, print it, and ignore path discovery and package width.
    pub stdin: bool,
    /// Positive display-column limit, including indentation; wins over manifest `[format] width`.
    /// `None` uses the manifest, or disables wrapping if that is absent too. Protected tokens/spans
    /// can exceed the limit; it is not a maximum byte or character count.
    pub width: Option<NonZeroU32>,
    /// `--normalize-kernel-heads`: re-emit every kernel with the keyword
    /// declaration head instead of its authored `@ kernel fn` form.
    pub normalize_kernel_heads: bool,
}

/// Effective wrap width for one file: `--width` > manifest `[format] width` > none.
///
/// The path supplies manifest context; the stdin route deliberately bypasses this helper. A found
/// manifest is read and its width validated even when the CLI width takes precedence, so an invalid
/// package setting cannot be hidden by passing a flag.
///
/// # Errors
///
/// Prints an invalid/unreadable manifest-width diagnostic in the requested mode and returns its
/// classified exit status. `Ok(None)` means wrapping is disabled, not that resolution failed.
pub(super) fn effective_width(
    command: &FormatCommand,
    path: &Path,
) -> Result<Option<NonZeroU32>, i32> {
    faber_cli::package::resolve_format_width(command.width, path).map_err(|diagnostic| {
        faber_cli::postprocess::print_diagnostics(
            &[(*diagnostic).clone()],
            command.diagnostic_mode,
            None,
        );
        exit_status::status_for_diagnostic(&diagnostic)
    })
}

/// Format resolved files or one stdin document according to the selected output mode.
///
/// Reads source/package/locale context, prints diagnostics, and may update ambient library-home
/// selection per file. Stdout never rewrites files; write mode skips byte-identical results and
/// writes changed ones directly. No files exits with `NO_INPUT`; multiple stdout files with
/// `USAGE`. Per-file failures do not stop later files. A classed refusal takes final precedence,
/// followed by drift (report mode, exit 1) or write failure (`CANT_CREATE`). Stdin/stdout success
/// prints only the document, without a summary. Invalid input is reported rather than returned as
/// a `Result`; this command can terminate the process through the exit-status helpers.
pub fn cmd_format(command: &FormatCommand) {
    // Stdin bypasses filesystem discovery and manifest width. The CLI rules out paths and other
    // modes here, so the output is one document rather than a concatenated report.
    if command.stdin {
        let mut source = String::new();
        if let Err(err) = std::io::stdin().read_to_string(&mut source) {
            eprintln!("error: failed to read <stdin>: {err}");
            exit_status::exit_no_input();
        }
        let path = Path::new("<stdin>");
        // No package context on stdin: only the flag applies.
        match format_single_doc(
            path,
            &source,
            command.width,
            command.diagnostic_mode,
            command.normalize_kernel_heads,
        ) {
            Ok(formatted) => {
                print!("{formatted}");
                return;
            }
            Err(status) => std::process::exit(status),
        }
    }

    let files = match resolve_format_paths(&command.paths) {
        Ok(files) => files,
        Err((status, message)) => {
            eprintln!("error: {message}");
            std::process::exit(status);
        }
    };

    if files.is_empty() {
        eprintln!("error: no .fab files found to format");
        exit_status::exit_no_input();
    }

    // `--stdout` is tightened to EXACTLY ONE input file. Multiple files with
    // `--stdout` fail clearly instead of concatenating.
    if command.stdout && files.len() > 1 {
        eprintln!(
            "error: --stdout accepts exactly one input file, found {}; use --check or --write for multiple files",
            files.len()
        );
        exit_status::exit_usage();
    }

    // Modes (mutually exclusive at the CLI parse boundary): `--stdout` prints
    // one file; `--write` rewrites changed files; everything else (the
    // default, spelled `--check`) reports drift and writes nothing.
    let report_only = command.check || !command.write;
    let mut tally = RewriteTally::new(RewriteVerb::FORMAT);

    for path in &files {
        // Each file resolves its own library home: several inputs may sit
        // under different manifests whose `[paths] library_home` values
        // disagree, and the process-wide setting installed by dispatch (the
        // first input's) must not decide a later file's imports. Format is a
        // gated command, so a file whose manifest selects no home keeps the
        // embedded Norma home a single-input run would use.
        faber_cli::library::reconfigure_library_home_for_input(path, true);
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(exit_status::NO_INPUT);
                continue;
            }
        };

        let width = match effective_width(command, path) {
            Ok(width) => width,
            Err(status) => {
                tally.refuse(status);
                continue;
            }
        };
        let formatted = match format_single_doc(
            path,
            &source,
            width,
            command.diagnostic_mode,
            command.normalize_kernel_heads,
        ) {
            Ok(formatted) => formatted,
            Err(status) => {
                tally.refuse(status);
                continue;
            }
        };

        if command.stdout {
            // Exactly one file here (multi-file `--stdout` rejected above).
            print!("{formatted}");
            continue;
        }

        // Compare complete documents: dropping frontmatter or normalizing the baseline would hide
        // real byte changes from both report-only and write mode.
        if formatted == source_for_compare(path, &source) {
            continue;
        }

        if report_only {
            println!("{}", tally.would_line(path));
            tally.changed += 1;
        } else if fs::write(path, &formatted).is_ok() {
            println!("{}", tally.applied_line(path));
            tally.changed += 1;
        } else {
            eprintln!("error: failed to write '{}'", path.display());
            tally.write_failed += 1;
        }
    }

    if command.stdout {
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status);
        }
        return;
    }

    let total = files.len();
    if report_only {
        println!("{}", tally.report_summary(total));
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status);
        }
        if tally.changed > 0 {
            // Drift is a report, not a classed failure.
            std::process::exit(exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status);
    }
    if tally.write_failed > 0 {
        exit_status::exit_cant_create();
    }
}

/// The words one in-place rewriter uses in its report and `--write` lines.
#[derive(Debug, Clone, Copy)]
pub(super) struct RewriteVerb {
    /// Per-file report line: `would <imperative> <path>`.
    pub(super) imperative: &'static str,
    /// Report summary: `N of M files would be <past>` (and the nothing-to-do
    /// line `M files already <applied>`).
    pub(super) past: &'static str,
    /// `--write` lines: `<applied> <path>` and `<applied> N of M files`.
    pub(super) applied: &'static str,
}

impl RewriteVerb {
    /// Report vocabulary for canonical formatting.
    pub(super) const FORMAT: Self = Self {
        imperative: "reformat",
        past: "reformatted",
        applied: "formatted",
    };
    /// Report vocabulary for explicit reader-locale conversion.
    pub(super) const CONVERT: Self = Self {
        imperative: "convert",
        past: "converted",
        applied: "converted",
    };
    /// Report vocabulary for insertion-only field rewriting.
    pub(super) const CODEMOD: Self = Self {
        imperative: "codemod",
        past: "codemodded",
        applied: "codemodded",
    };
}

/// Per-run counters and summary lines shared by the three in-place rewriters
/// (`format`, `convert`, `field-modifier-codemod`):
/// report by default, `--write` applies.
///
/// Callers increment changed/write-failure counters only after the corresponding comparison/write.
/// Summaries do not choose or perform process exits, and refused files are never counted as
/// changed.
#[derive(Debug)]
pub(super) struct RewriteTally {
    /// Formatting/conversion/codemod vocabulary; does not affect status classification.
    verb: RewriteVerb,
    /// Files whose bytes would change (report) or were written (`--write`).
    pub(super) changed: usize,
    /// Files refused during reading/configuration/rewriting; never written by the caller.
    pub(super) refused: usize,
    /// Exit status for the refusals: the first classed refusal's status, else
    /// `exit_status::FAILURE` (the unclassed refusal sentinel).
    pub(super) refusal_status: i32,
    /// Files that rewrote but could not be written.
    pub(super) write_failed: usize,
}

impl RewriteTally {
    /// Start an empty tally with an unclassed refusal status; no files have been processed yet.
    pub(super) fn new(verb: RewriteVerb) -> Self {
        Self {
            verb,
            changed: 0,
            refused: 0,
            refusal_status: exit_status::FAILURE,
            write_failed: 0,
        }
    }

    /// Count one refusal, retaining the first status other than the `FAILURE` sentinel.
    /// Passing `FAILURE` leaves a later classed refusal free to choose the final status.
    pub(super) fn refuse(&mut self, status: i32) {
        self.refused += 1;
        if self.refusal_status == exit_status::FAILURE {
            self.refusal_status = status;
        }
    }

    /// Per-file stdout line for a file that would change (report mode).
    pub(super) fn would_line(&self, path: &Path) -> String {
        format!("would {} {}", self.verb.imperative, path.display())
    }

    /// Per-file stdout line for a file that was written (`--write`).
    pub(super) fn applied_line(&self, path: &Path) -> String {
        format!("{} {}", self.verb.applied, path.display())
    }

    /// Add refusal context without implying successfully changed files were rolled back.
    fn refused_clause(&self) -> String {
        if self.refused == 0 {
            String::new()
        } else {
            format!(", {} refused (nothing written)", self.refused)
        }
    }

    /// Describe drift/refusals over the caller's total input count, including unchanged files.
    /// Does not mutate counts or decide an exit status.
    pub(super) fn report_summary(&self, total: usize) -> String {
        if self.changed > 0 {
            format!(
                "{} of {total} files would be {}; rerun with --write to apply{}",
                self.changed,
                self.verb.past,
                self.refused_clause()
            )
        } else if self.refused > 0 {
            format!("{} refused (nothing written)", self.refused)
        } else {
            format!("{total} files already {}", self.verb.applied)
        }
    }

    /// Describe successful writes and both failure counts; no exit or write is performed here.
    pub(super) fn write_summary(&self, total: usize) -> String {
        let failed = if self.write_failed == 0 {
            String::new()
        } else {
            format!(", {} failed to write", self.write_failed)
        };
        format!(
            "{} {} of {total} files{}{failed}",
            self.verb.applied,
            self.changed,
            self.refused_clause()
        )
    }
}

/// Re-emit one complete source document in an explicitly selected target reader locale.
///
/// `path` supplies import/package context; `source` is authoritative document text. `from == None`
/// selects frontmatter, manifest, then product default; an explicit override wins over frontmatter.
/// The target must resolve to an embedded conversion pack. Success returns the canonical body with
/// updated/inserted locale frontmatter and normalized final newline, without writing it. Unlike
/// formatting, this route does not preserve imported parameter access markers.
///
/// # Errors
///
/// Prints diagnostics and returns their classified status for session/target-pack failures; absent
/// emission output or failed frontmatter reconstruction returns `DATA_ERROR`. Re-emission warnings
/// are printed but do not themselves prevent output.
#[cfg(feature = "hir-faber")]
pub(super) fn convert_single_doc(
    path: &Path,
    to: &str,
    from: Option<&str>,
    source: &str,
    diagnostic_mode: radix::services::DiagnosticMode,
    normalize_kernel_heads: bool,
) -> Result<String, i32> {
    let name = path.display().to_string();
    let mut session = match format_session(path, from, source) {
        Ok(session) => session,
        Err(diagnostic) => {
            faber_cli::postprocess::print_diagnostics(
                &[(*diagnostic).clone()],
                diagnostic_mode,
                None,
            );
            return Err(exit_status::status_for_diagnostic(&diagnostic));
        }
    };
    // Conversion remains a file-at-a-time operation: it does not claim the
    // whole-package import contract that `check` has. Keep its established
    // refusal for imported kernel calls whose mutability is only known from
    // the sibling declaration. Formatter re-emission opts into those access
    // markers separately, because it must validate and preserve source calls.
    session.config.preserve_imported_param_access_markers = false;
    if normalize_kernel_heads {
        session.config.normalize_kernel_heads = true;
    }
    let emit_pack = match faber_cli::package::embedded_conversion_locale_pack(to) {
        Ok(pack) => pack,
        Err(diagnostic) => {
            faber_cli::postprocess::print_diagnostics(
                &[(*diagnostic).clone()],
                diagnostic_mode,
                None,
            );
            return Err(exit_status::status_for_diagnostic(&diagnostic));
        }
    };
    let result = radix::module::driver::reemit_faber(&session, &emit_pack, &name, source);
    let had_error = result
        .diagnostics
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error);
    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        diagnostic_mode,
        session.config.locale_pack.as_ref(),
    );
    if had_error {
        eprintln!(
            "conversion failed while reading {} as locale '{}' and emitting locale '{}'",
            path.display(),
            source_locale_id(&session),
            emit_pack.metadata.id,
        );
    }
    let Some(output) = result.output else {
        if !had_error {
            eprintln!("error: {}: conversion failed", path.display());
        }
        return Err(exit_status::DATA_ERROR);
    };
    match converted_source_for_write(path, source, &output.code, to) {
        Ok(converted) => Ok(converted),
        Err(message) => {
            eprintln!("error: {message}");
            Err(exit_status::DATA_ERROR)
        }
    }
}

/// Refuse formatting when the Faber source emitter is not compiled in.
///
/// # Errors
///
/// Always prints the missing-feature message and returns `UNAVAILABLE`; performs no source I/O.
#[cfg(not(feature = "hir-faber"))]
pub(super) fn format_single_doc(
    _path: &Path,
    _source: &str,
    _width: Option<NonZeroU32>,
    _diagnostic_mode: radix::services::DiagnosticMode,
    _normalize_kernel_heads: bool,
) -> Result<String, i32> {
    eprintln!("error: formatting requires a faber build with feature `hir-faber`");
    Err(exit_status::UNAVAILABLE)
}

/// Refuse locale conversion without the Faber source emitter.
///
/// # Errors
///
/// Always prints the missing-feature message and returns `UNAVAILABLE`; performs no source I/O.
#[cfg(not(feature = "hir-faber"))]
pub(super) fn convert_single_doc(
    _path: &Path,
    _to: &str,
    _from: Option<&str>,
    _source: &str,
    _diagnostic_mode: radix::services::DiagnosticMode,
    _normalize_kernel_heads: bool,
) -> Result<String, i32> {
    eprintln!("error: reader-locale conversion requires a faber build with feature `hir-faber`");
    Err(exit_status::UNAVAILABLE)
}

/// Re-emit one complete document at its resolved source locale, without writing it.
///
/// Uses the source file's package/import context when it exists, or an in-memory name for stdin.
/// Frontmatter stays byte-identical and the emitted body gets a normalized trailing newline.
/// With `width`, `radix_hir_faber::wrap_faber_source` wraps legal token breaks, allowing protected
/// spans to overflow. Changed wrapping must pass the canonical re-emission equality guard before
/// output is returned. `None` width leaves the emitted body unwrapped. `normalize_kernel_heads`
/// explicitly opts out of retaining authored annotation-style kernel heads. Neither this helper nor
/// the wrap guard writes the supplied path; the caller decides whether to persist a replacement.
///
/// # Errors
///
/// Prints diagnostics and returns a classified session failure, `SOFTWARE` for an unexpectedly
/// absent reader pack, or `DATA_ERROR` for missing emission output, failed wrap validation, or
/// frontmatter reconstruction. These refusals return no replacement document to the write loop.
#[cfg(feature = "hir-faber")]
pub(super) fn format_single_doc(
    path: &Path,
    source: &str,
    width: Option<NonZeroU32>,
    diagnostic_mode: radix::services::DiagnosticMode,
    normalize_kernel_heads: bool,
) -> Result<String, i32> {
    let name = path.display().to_string();
    let context_path = format_context_path(path);
    let context_name = context_path.display().to_string();
    let mut session = match format_session(&context_path, None, source) {
        Ok(session) => session,
        Err(diagnostic) => {
            faber_cli::postprocess::print_diagnostics(
                &[(*diagnostic).clone()],
                diagnostic_mode,
                None,
            );
            return Err(exit_status::status_for_diagnostic(&diagnostic));
        }
    };
    // Formatter re-emission checks imported calls against their producer's
    // parameter access markers; omitting them turns valid `mut` calls into
    // read-only refusals.
    session.config.preserve_imported_param_access_markers = true;
    if normalize_kernel_heads {
        session.config.normalize_kernel_heads = true;
    }
    let Some(emit_pack) = session.config.locale_pack.as_ref() else {
        // format_session always installs a resolved reader pack; reaching this
        // means the session invariant broke, so fail closed as a diagnostic.
        faber_cli::postprocess::print_diagnostics(
            &[radix::module::diagnostics::Diagnostic::error(
                "format session did not resolve a source locale pack",
            )
            .with_code("LOCALE003")
            .with_arg("issue", "unresolved")
            .with_file(name)],
            diagnostic_mode,
            None,
        );
        return Err(exit_status::SOFTWARE);
    };
    let result = radix::module::driver::reemit_faber(&session, emit_pack, &context_name, source);

    let had_error = result
        .diagnostics
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error);
    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        diagnostic_mode,
        Some(emit_pack),
    );

    let Some(output) = result.output else {
        if !had_error {
            eprintln!("error: {}: format failed", path.display());
        }
        return Err(exit_status::DATA_ERROR);
    };

    // Wrapping runs after the driver's preservation checks and can change token adjacency.
    // Re-emit changed text against the unwrapped canonical body before allowing it to escape.
    let body = match width {
        None => output.code,
        Some(width) => {
            let wrapped = radix_hir_faber::wrap_faber_source(
                &output.code,
                width.get() as usize,
                Some(emit_pack),
            );
            if wrapped != output.code
                && !wrap_preserves_program(
                    &context_path,
                    source,
                    &session,
                    emit_pack,
                    &output.code,
                    &wrapped,
                )
            {
                eprintln!(
                    "error: {}: wrapping at width {width} would change the program; nothing formatted",
                    path.display()
                );
                return Err(exit_status::DATA_ERROR);
            }
            wrapped
        }
    };

    match formatted_source_for_write(path, source, &body) {
        Ok(formatted) => Ok(formatted),
        Err(message) => {
            eprintln!("error: {message}");
            Err(exit_status::DATA_ERROR)
        }
    }
}

/// Test the wrap guard using the same session/reader pack and the original frontmatter prefix.
///
/// Reconstruction failure, absent output, or a different canonical body returns false. Secondary
/// diagnostics are not printed here; the caller reports one wrapping refusal. This checks emitted
/// equality, not an independent equivalence relation over all source programs. `session` and
/// `emit_pack` must be the same source/target reader pair that produced `canonical`; using another
/// pair would test a different transformation.
#[cfg(feature = "hir-faber")]
fn wrap_preserves_program(
    path: &Path,
    source: &str,
    session: &Session,
    emit_pack: &radix::module::locale::LocalePack,
    canonical: &str,
    wrapped: &str,
) -> bool {
    let context_path = format_context_path(path);
    let Ok(wrapped_source) = formatted_source_for_write(path, source, wrapped) else {
        return false;
    };
    let name = context_path.display().to_string();
    let again = radix::module::driver::reemit_faber(session, emit_pack, &name, &wrapped_source);
    again.output.is_some_and(|output| output.code == canonical)
}

/// Resolve an existing relative input against the CLI's working directory
/// before package/import discovery. Discovery needs an absolute path to locate
/// the package root; passing `src/main.fab` directly loses that context and
/// silently treats relative imports as unresolved. Absolute and non-file labels pass through;
/// failure to obtain the working directory also keeps the original path. This is lexical joining,
/// not symlink canonicalization.
#[cfg(feature = "hir-faber")]
fn format_context_path(path: &Path) -> PathBuf {
    if path.is_absolute() || !path.is_file() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// Resolve the reader of one complete document and construct its Faber-target session.
///
/// `source_override` is an explicit source locale, not an output-locale choice. Without it, a
/// string frontmatter locale wins; existing paths then use package/default policy, while in-memory
/// paths use embedded packs and default `en`. Success installs a resolved, explicit reader pack
/// and an embedded loader for imports. Reads package/pack context but does not analyze `source`.
/// Peeling still runs before applying an override: a source override can bypass a non-string
/// locale value, but cannot repair malformed frontmatter delimiters or invalid TOML.
///
/// # Errors
///
/// Returns boxed diagnostics without printing for source peeling, malformed locale frontmatter
/// (unless overridden), package/pack loading, or unresolved reader selection.
pub(super) fn format_session(
    path: &Path,
    source_override: Option<&str>,
    source: &str,
) -> Result<Session, Box<radix::module::diagnostics::Diagnostic>> {
    let name = path.display().to_string();
    let peeled = peel_raw_source(&name, source)
        .map_err(|error| Box::new(radix::module::driver::source_load_diagnostic(&name, &error)))?;
    let frontmatter_locale = match peeled
        .frontmatter
        .as_ref()
        .and_then(|frontmatter| frontmatter.locale_result())
    {
        Some(Ok(locale)) => Some(locale.to_owned()),
        Some(Err(())) if source_override.is_none() => {
            return Err(Box::new(
                radix::module::diagnostics::Diagnostic::error(
                    "frontmatter 'locale' key must be a string",
                )
                .with_phase(radix::module::diagnostics::DiagnosticPhase::Lex)
                .with_code("LOCALE003")
                .with_arg("issue", "not_a_string")
                .with_file(name),
            ));
        }
        Some(Err(())) => None,
        None => None,
    };
    let selected_locale = source_override.or(frontmatter_locale.as_deref());
    let pack = if path.is_file() {
        faber_cli::package::load_locale_pack_for_input(path, selected_locale)?
    } else {
        faber_cli::package::locale_pack_for_emit_with_diagnostic(
            &[],
            Some(selected_locale.unwrap_or(faber_cli::package::DEFAULT_CODE_LOCALE)),
        )?
    }
    .ok_or_else(|| {
        Box::new(
            radix::module::diagnostics::Diagnostic::error("reader locale did not resolve")
                .with_code("LOCALE003")
                .with_arg("issue", "unresolved")
                .with_file(name),
        )
    })?;

    Ok(Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_resolved_locale_pack(pack)
            // Import targets resolve their own frontmatter/manifest locales
            // through this session; the embedded reader packs keep that
            // resolution working on an installed binary with no workspace
            // `locale/` tree.
            .with_locale_pack_loader(faber_cli::package::embedded_locale_pack_loader())
            .with_dev_locale_root(),
    ))
}

/// Diagnostic-only reader label; the sentinel exposes a missing session pack rather than guessing.
fn source_locale_id(session: &Session) -> &str {
    session
        .config
        .locale_pack
        .as_ref()
        .map_or("<unresolved>", |pack| pack.metadata.id.as_str())
}

/// Splice a canonical program into the original document, keeping every other section's bytes.
///
/// The raw bytes before the program (header, earlier sections, the `+++ faber` line) and after it
/// (later sections) are kept exactly and in order; the formatter never reorders sections. One
/// exception, from the corpus layout ruling (2026-11-04): a legacy bare `+++` … `+++` header is
/// re-labelled `+++ toml` … `+++ faber` when the document also carries stream sections, because
/// the bare pair is only for header-only files. Unmarked input returns only the normalized body.
/// This function never writes despite its name. Callers must supply a body emitted from this
/// document, not section-inclusive output.
/// Empty/newline-only bodies normalize to empty; nonempty bodies end with exactly one `\n`.
/// This normalizes LF bytes only: trailing spaces and CR bytes remain part of the body.
///
/// # Errors
///
/// Returns a path-prefixed message when the raw sections cannot be split; prints nothing.
pub(super) fn formatted_source_for_write(
    path: &Path,
    raw: &str,
    formatted_body: &str,
) -> Result<String, String> {
    let name = path.display().to_string();
    let split = split_frontmatter(raw).map_err(|error| format!("{name}: {error}"))?;
    let body = normalize_trailing_newline(formatted_body);

    // The splitter supplies byte coordinates in this exact raw document. Taking the surrounding
    // bytes from raw, rather than serializing parsed sections, preserves markers and line endings.
    let body_start = split.body_byte_offset as usize;
    let body_end = body_start + split.body.len();
    let prefix = relabel_legacy_header_prefix(&raw[..body_start], split.frontmatter_text, !split.sections.is_empty());
    let suffix = &raw[body_end..];
    // WHY: blank lines between sections are free, so a program followed by a section is
    // normalized to end with exactly one blank line before the next marker.
    let separator = if suffix.is_empty() || body.is_empty() {
        ""
    } else {
        "\n"
    };
    Ok(format!("{prefix}{body}{separator}{suffix}"))
}

/// Re-label a legacy bare `+++` … `+++` header pair as `+++ toml` … `+++ faber`
/// when the document carries other sections.
///
/// Layout ruling 5 of the corpus-extraction handoff (2026-11-04): the bare pair
/// is the header form of header-only files, so a header that precedes stream
/// sections gets the labelled markers. Only the two marker words change: the
/// header's TOML bytes, its line endings (LF or CRLF), and everything after the
/// prefix are preserved exactly. Any other shape — a labelled `+++ toml`
/// header, a code-first file, or a legacy pair in a header-only document —
/// returns the prefix unchanged, and the TOML region is cross-checked against
/// the splitter's own slice so a mismatch keeps the original bytes. The
/// rewritten document re-splits as a labelled header, so the rewrite happens at
/// most once per file (idempotent).
fn relabel_legacy_header_prefix(
    prefix: &str,
    frontmatter_text: Option<&str>,
    has_sections: bool,
) -> String {
    if !has_sections {
        return prefix.to_owned();
    }
    let Some(toml) = frontmatter_text else {
        return prefix.to_owned();
    };
    // The legacy opener is exactly `+++` on line 1; a labelled header starts `+++ toml`.
    let opener_ending = if prefix.starts_with("+++\r\n") {
        "\r\n"
    } else if prefix.starts_with("+++\n") {
        "\n"
    } else {
        return prefix.to_owned();
    };
    // The closing bare `+++` is the prefix's final line: the program starts right
    // after it, so a document with sections always ends the prefix with a line break.
    let close_ending = if prefix.ends_with("\r\n") {
        "\r\n"
    } else if prefix.ends_with('\n') {
        "\n"
    } else {
        return prefix.to_owned();
    };
    let toml_start = 3 + opener_ending.len();
    let close_start = prefix.len() - close_ending.len() - 3;
    if close_start < toml_start || prefix.get(toml_start..close_start) != Some(toml) {
        return prefix.to_owned();
    }
    let mut rewritten = String::with_capacity(prefix.len() + 6);
    rewritten.push_str("+++ toml");
    rewritten.push_str(opener_ending);
    rewritten.push_str(toml);
    rewritten.push_str("+++ faber");
    rewritten.push_str(close_ending);
    rewritten
}

/// Reconstruct converted text with a locale matching its target body surface, without writing it.
///
/// Ordinary `format` preserves the source prefix. Conversion instead sets a frontmatter locale
/// matching its target body surface and creates a frontmatter block when none exists.
///
/// `target_locale` must already be a validated reader ID suitable for a quoted TOML value; this
/// helper interpolates it without escaping. No file is written.
///
/// # Errors
///
/// Returns reconstruction/splitting messages without printing if frontmatter is malformed.
pub(super) fn converted_source_for_write(
    path: &Path,
    raw: &str,
    formatted_body: &str,
    target_locale: &str,
) -> Result<String, String> {
    let formatted = formatted_source_for_write(path, raw, formatted_body)?;
    rewrite_frontmatter_locale(&formatted, target_locale)
}

/// Textually replace top-level-looking `locale =` lines, or insert a locale line/block.
///
/// Preserves other lines, indentation of replaced keys, and their CRLF endings. This is not a TOML
/// serializer: callers supply a validated locale ID, and key recognition is line-based rather than
/// table-aware: a matching key inside a table is also replaced, and a missing key is appended at
/// the end of the frontmatter regardless of the active table. Returns splitting errors or an
/// unterminated opening-delimiter message.
fn rewrite_frontmatter_locale(source: &str, locale: &str) -> Result<String, String> {
    let split = split_frontmatter(source).map_err(|error| error.to_string())?;
    let Some(frontmatter) = split.frontmatter_text else {
        // EDGE: a file that opens with a section marker has no code prefix to put after a bare
        // header pair, so it gets a labelled header instead.
        if source.starts_with("+++ ") {
            return Ok(format!("+++ toml\nlocale = \"{locale}\"\n\n{source}"));
        }
        return Ok(format!("+++\nlocale = \"{locale}\"\n+++\n{source}"));
    };

    let mut updated = String::with_capacity(frontmatter.len());
    let mut found = false;
    for line in frontmatter.split_inclusive('\n') {
        let line_without_newline = line.strip_suffix('\n').unwrap_or(line);
        let content = line_without_newline
            .strip_suffix('\r')
            .unwrap_or(line_without_newline);
        let trimmed = content.trim_start();
        let is_locale_key = trimmed
            .strip_prefix("locale")
            .is_some_and(|rest| rest.trim_start().starts_with('='));
        if is_locale_key {
            let indent_len = content.len() - trimmed.len();
            updated.push_str(&content[..indent_len]);
            updated.push_str("locale = \"");
            updated.push_str(locale);
            updated.push('"');
            if line_without_newline.ends_with('\r') {
                updated.push('\r');
            }
            if line.ends_with('\n') {
                updated.push('\n');
            }
            found = true;
        } else {
            updated.push_str(line);
        }
    }

    if !found {
        if !updated.ends_with('\n') {
            updated.push('\n');
        }
        updated.push_str("locale = \"");
        updated.push_str(locale);
        updated.push_str("\"\n");
    }

    let frontmatter_start = source
        .find('\n')
        .map(|index| index + 1)
        .ok_or_else(|| "frontmatter opening delimiter is unterminated".to_owned())?;
    let frontmatter_end = frontmatter_start + frontmatter.len();
    let body_start = split.body_byte_offset as usize;
    Ok(format!(
        "{}{}{}{}",
        &source[..frontmatter_start],
        updated,
        &source[frontmatter_end..body_start],
        &source[body_start..]
    ))
}

/// Keep the complete authored document as the drift baseline, including frontmatter and newlines.
/// The path is intentionally unused; no normalization or I/O occurs.
pub(super) fn source_for_compare(_path: &Path, raw: &str) -> String {
    raw.to_owned()
}

/// Remove trailing LF bytes only, then add one LF for a nonempty remainder.
/// Spaces and CR bytes are preserved; empty or all-LF text returns an empty string.
pub(super) fn normalize_trailing_newline(text: &str) -> String {
    let trimmed = text.trim_end_matches('\n');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}

/// A path argument that cannot be resolved to `.fab` files: the exit status
/// that names the class (a path that does not exist is `NO_INPUT`; a file that
/// is not a `.fab` file is a `USAGE` error) and the message.
pub(super) type PathError = (i32, String);

/// Share the formatter's sorted, lexically deduplicated `.fab` discovery with other rewriters.
///
/// # Errors
///
/// Returns a classified status and message for invalid explicit roots or current-directory failure.
/// Recursive directory-entry failures are skipped; this function does not print diagnostics.
pub(super) fn resolve_convert_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, PathError> {
    resolve_format_paths(paths)
}

/// Resolve roots before rewriting anything; an invalid explicit root rejects the entire list.
/// An empty root list means the current directory. Deduplication compares path spellings, not file
/// identity.
fn resolve_format_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, PathError> {
    let roots: Vec<PathBuf> = if paths.is_empty() {
        vec![std::env::current_dir().map_err(|err| (exit_status::NO_INPUT, err.to_string()))?]
    } else {
        paths.to_vec()
    };

    let mut files = Vec::new();
    for root in roots {
        if root.is_file() {
            if is_fab_file(&root) {
                files.push(root);
            } else {
                return Err((
                    exit_status::USAGE,
                    format!("'{}' is not a .fab file", root.display()),
                ));
            }
        } else if root.is_dir() {
            collect_fab_files(&root, &mut files);
        } else {
            return Err((
                exit_status::NO_INPUT,
                format!("'{}' does not exist", root.display()),
            ));
        }
    }

    files.sort();
    files.dedup();
    Ok(files)
}

/// Recurse best-effort, skipping build/VCS/dependency directories encountered beneath a root.
///
/// Unreadable entries are ignored. `is_dir` follows directory symlinks, with no visited-directory
/// set or canonical containment check. Explicit roots are not subject to the skip-name filter.
fn collect_fab_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if should_skip_dir(&path) {
                continue;
            }
            collect_fab_files(&path, out);
        } else if is_fab_file(&path) {
            out.push(path);
        }
    }
}

/// Avoid common generated/dependency trees without imposing a general hidden-directory rule.
fn should_skip_dir(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| matches!(name, "target" | ".git" | "node_modules"))
}

/// Match the exact lowercase extension; recursive callers rely on this rather than parsing content.
fn is_fab_file(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()) == Some("fab")
}
