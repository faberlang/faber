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
//! recombines them. Formatting canonicalizes the header's blank lines, then writes sections in
//! `toml`, `faber`, `faber test`, then stdin/stdout/stderr fixture order (fixture format does not
//! affect stream position). Every section boundary has one empty separator line; further blank
//! lines remain in the section above. Header TOML bytes are otherwise preserved; conversion updates its locale to
//! match the output surface. A program section the re-emitter refuses does not refuse the file:
//! its header is still canonicalized and the program bytes kept identical, while an invalid TOML
//! header refuses the whole file. Changed width wrapping is accepted only if another re-emission
//! produces the same canonical body. This equality check is the implemented guard, not a general
//! proof of semantic equivalence for arbitrary text.
//!
//! Default/check mode reports drift and writes nothing; stdout/stdin modes emit one document.
//! Write mode applies only successfully rewritten, changed files via direct writes, not atomic
//! replacement or a batch transaction. Diagnostics go to stderr; per-file failures are counted
//! while later files continue. Refusal status wins over drift or write-failure status. Each file
//! also reconfigures ambient library-home policy so earlier inputs cannot choose its import
//! environment. Without `hir-faber`, single-document helpers print unavailability and return its
//! status.

use faber_cli::exit_status;
use radix::module::codegen::Target;
use radix::module::driver::{Session, peel_raw_source, split_frontmatter};
use std::fs;
use std::io::Read;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

/// One file's format outcome (operator ruling 2026-11-04: a refused program does
/// not refuse the file).
#[derive(Debug)]
pub(crate) enum FormatDoc {
    /// Complete re-emission of the document at its source locale, ready for compare/write.
    Full(String),
    /// The program section was refused (analysis-rejected reject programs, import-context
    /// refusals). `document` carries the canonical-blank-line header with every other byte
    /// identical, and `reason` names the program's refusal for the per-file report.
    HeaderOnly { document: String, reason: String },
}

impl FormatDoc {
    /// The complete document this outcome carries, whatever its class.
    #[allow(dead_code)]
    pub(super) fn into_document(self) -> String {
        match self {
            Self::Full(document) | Self::HeaderOnly { document, .. } => document,
        }
    }
}

/// Normalized formatter inputs; callers should preserve clap's exclusive mode constraints.
///
/// With no mode flag, the command reports files that would change and exits 1 on drift. Direct
/// callers that bypass clap get stdin first, then stdout; otherwise `check` or an unset `write`
/// selects report-only mode. The record itself does not enforce exclusivity.
#[derive(Debug, Clone)]
pub struct FormatCommand {
    /// Select compact or expanded compiler diagnostics; does not change the source reader locale.
    pub diagnostic_mode: radix::services::DiagnosticMode,
    /// Explicit diagnostic message locale, independent of code reader locale.
    pub diagnostics_locale: Option<String>,
    /// Tri-state diagnostic policy (`--allow`, `--warn`, `--deny`, `--deny-warnings`,
    /// `--deny-deprecated`).
    pub diagnostic_policy: radix::module::driver::DiagnosticPolicy,
    /// Files/directories to format; empty uses the current directory unless `stdin` is selected.
    pub paths: Vec<PathBuf>,
    /// Explicit `--library-home` override; `Some` wins over per-file manifest
    /// `[paths] library_home`, while `None` lets each file resolve its own manifest.
    pub library_home: Option<PathBuf>,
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
    /// Explicit CLI surface style (`--canonical` / `--compact` / `--common`); `None` defers to
    /// manifest `[format] style` and then [`radix::module::driver::FormatStyle::Preserve`].
    pub style: Option<radix::module::driver::FormatStyle>,
}

/// Effective surface style for one file: CLI `--canonical` / `--compact` / `--common` > manifest
/// `[format] style` > `Preserve`.
///
/// # Errors
///
/// Prints an invalid/unreadable manifest-style diagnostic in the requested mode and returns its
/// classified exit status.
pub(super) fn effective_style(
    command: &FormatCommand,
    path: &Path,
) -> Result<radix::module::driver::FormatStyle, i32> {
    faber_cli::package::resolve_format_style(command.style, path).map_err(|diagnostic| {
        faber_cli::postprocess::print_diagnostics(
            &[(*diagnostic).clone()],
            command.diagnostic_mode,
            None,
        );
        exit_status::status_for_diagnostic(&diagnostic)
    })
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
/// `USAGE`. Per-file failures do not stop later files. The first refusal status takes final precedence,
/// followed by drift (report mode, exit 1) or write failure (`CANT_CREATE`). Stdin/stdout success
/// prints only the document, without a summary. Invalid input is reported rather than returned as
/// a `Result`; this command can terminate the process through the exit-status helpers.
/// Load an optional diagnostic-message locale pack for format/convert error rendering.
pub(super) fn load_diagnostics_locale_pack_for_path(
    path: &Path,
    diagnostics_locale: Option<&str>,
    diagnostic_mode: radix::services::DiagnosticMode,
) -> Option<radix::module::locale::LocalePack> {
    let locale = diagnostics_locale?;
    let input_path = if path == Path::new("<stdin>") {
        Path::new(".")
    } else {
        path
    };
    match faber_cli::package::load_locale_pack_for_input(input_path, Some(locale)) {
        Ok(pack) => pack,
        Err(diagnostic) => {
            let diagnostic = *diagnostic;
            faber_cli::postprocess::print_diagnostics(
                std::slice::from_ref(&diagnostic),
                diagnostic_mode,
                None,
            );
            exit_status::exit_for_diagnostic(&diagnostic);
        }
    }
}

pub fn cmd_format(command: &FormatCommand) {
    // Stdin bypasses filesystem discovery and manifest width. The CLI rules out paths and other
    // modes here, so the output is one document rather than a concatenated report.
    if command.stdin {
        let mut source = String::new();
        if let Err(err) = std::io::stdin().read_to_string(&mut source) {
            eprintln!("error: failed to read <stdin>: {err}");
            exit_status::exit_no_input();
        }
        if let Some(flag) = command.library_home.as_deref() {
            faber_cli::library::configure_library_home(Some(flag), None);
        }
        super::configure_embedded_library_fallback_if_needed(true);
        let path = Path::new("<stdin>");
        let diagnostics_pack = load_diagnostics_locale_pack_for_path(
            path,
            command.diagnostics_locale.as_deref(),
            command.diagnostic_mode,
        );
        // No package context on stdin: only the CLI flags apply.
        match format_single_doc_with_style(
            path,
            &source,
            command.width,
            command.style.unwrap_or_default(),
            command.diagnostic_mode,
            diagnostics_pack.as_ref(),
            &command.diagnostic_policy,
            false,
        ) {
            Ok(FormatDoc::Full(formatted)) => {
                print!("{formatted}");
                return;
            }
            // Stdout and stdin carry only fully formatted documents; a refused
            // program keeps the refusal contract (nothing printed, refusal status).
            Ok(FormatDoc::HeaderOnly { .. }) => std::process::exit(exit_status::DATA_ERROR),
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
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(exit_status::NO_INPUT);
                continue;
            }
        };
        // Each admitted file resolves its own library home (unless `--library-home` overrides).
        // This happens only after discovery and source I/O succeeded, so invalid roots and
        // unreadable files do not extract the fallback.
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            command.library_home.as_deref(),
            path,
            true,
        );

        let width = match effective_width(command, path) {
            Ok(width) => width,
            Err(status) => {
                tally.refuse(status);
                continue;
            }
        };
        let style = match effective_style(command, path) {
            Ok(style) => style,
            Err(status) => {
                tally.refuse(status);
                continue;
            }
        };
        let diagnostics_pack = load_diagnostics_locale_pack_for_path(
            path,
            command.diagnostics_locale.as_deref(),
            command.diagnostic_mode,
        );
        let formatted = match format_single_doc_with_style(
            path,
            &source,
            width,
            style,
            command.diagnostic_mode,
            diagnostics_pack.as_ref(),
            &command.diagnostic_policy,
            false,
        ) {
            Ok(FormatDoc::Full(formatted)) => formatted,
            Ok(FormatDoc::HeaderOnly { document, reason }) => {
                // The program was refused; the header still formats. `--stdout` carries
                // only fully formatted documents, so it keeps the refusal contract:
                // nothing printed, refusal status.
                if command.stdout {
                    tally.note_header_only();
                    continue;
                }
                if document == source {
                    tally.note_header_only();
                    continue;
                }
                if report_only {
                    println!(
                        "would reformat header of {} (program refused: {reason})",
                        path.display()
                    );
                } else if fs::write(path, &document).is_ok() {
                    println!(
                        "formatted header of {} (program refused: {reason})",
                        path.display()
                    );
                } else {
                    eprintln!("error: failed to write '{}'", path.display());
                    tally.write_failed += 1;
                    tally.note_header_only();
                    continue;
                }
                tally.changed += 1;
                tally.note_header_only();
                continue;
            }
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
        if formatted == source {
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
        if tally.refused > 0 || tally.header_only > 0 {
            std::process::exit(tally.refusal_status());
        }
        return;
    }

    let total = files.len();
    if report_only {
        println!("{}", tally.report_summary(total));
        if tally.refused > 0 || tally.header_only > 0 {
            std::process::exit(tally.refusal_status());
        }
        if tally.changed > 0 {
            // Drift is a report, not a classed failure.
            std::process::exit(exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 || tally.header_only > 0 {
        std::process::exit(tally.refusal_status());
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
    /// Report vocabulary for source migrations (`faber migrate`).
    pub(super) const MIGRATE: Self = Self {
        imperative: "migrate",
        past: "migrated",
        applied: "migrated",
    };
}

/// Per-run counters and summary lines shared by the in-place rewriters (`format`, `convert`):
/// report by default, `--write` applies.
///
/// Callers increment changed/write-failure counters only after the corresponding comparison/write.
/// Summaries do not choose or perform process exits, and refused files are never counted as
/// changed. `format` additionally counts header-only outcomes (program refused, header
/// formatted), which the summary reports separately; only `format` uses that counter.
#[derive(Debug)]
pub(super) struct RewriteTally {
    /// Formatting/conversion/codemod vocabulary; does not affect status classification.
    verb: RewriteVerb,
    /// Files whose bytes would change (report) or were written (`--write`).
    pub(super) changed: usize,
    /// Files refused during reading/configuration/rewriting; never written by the caller.
    pub(super) refused: usize,
    /// Exit status of the first refusal or header-only outcome, or `exit_status::FAILURE` when
    /// neither has been recorded.
    refusal_status: Option<i32>,
    /// Files that rewrote but could not be written.
    pub(super) write_failed: usize,
    /// Files whose program section was refused while their header was formatted (or was
    /// already canonical). These are partial outcomes: the counter feeds its own summary
    /// clause and, like refusals, an exit status (`DATA_ERROR` unless an earlier refusal
    /// already chose one).
    pub(super) header_only: usize,
}

impl RewriteTally {
    /// Start an empty tally with no refusal status; no files have been processed yet.
    pub(super) fn new(verb: RewriteVerb) -> Self {
        Self {
            verb,
            changed: 0,
            refused: 0,
            refusal_status: None,
            write_failed: 0,
            header_only: 0,
        }
    }

    /// Return the first refusal/header-only status, or `FAILURE` when neither was recorded.
    pub(super) fn refusal_status(&self) -> i32 {
        self.refusal_status.unwrap_or(exit_status::FAILURE)
    }

    /// Count one refusal, retaining its status if this is the first refusal, even when it is
    /// `FAILURE`.
    pub(super) fn refuse(&mut self, status: i32) {
        self.refused += 1;
        if self.refusal_status.is_none() {
            self.refusal_status = Some(status);
        }
    }

    /// Count one header-only outcome (program refused, header formatted). Like a refusal
    /// this is a partial outcome, so it claims the classed exit status (`DATA_ERROR`)
    /// when no status has yet; a later refusal cannot override it.
    pub(super) fn note_header_only(&mut self) {
        self.header_only += 1;
        if self.refusal_status.is_none() {
            self.refusal_status = Some(exit_status::DATA_ERROR);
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

    /// Header-only context for `format`: program refused, header formatted (or already canonical).
    fn header_only_clause(&self) -> String {
        if self.header_only == 0 {
            String::new()
        } else {
            format!(", {} header-formatted (program refused)", self.header_only)
        }
    }

    /// Describe drift/refusals over the caller's total input count, including unchanged files.
    /// Does not mutate counts or decide an exit status.
    pub(super) fn report_summary(&self, total: usize) -> String {
        if self.changed > 0 {
            format!(
                "{} of {total} files would be {}; rerun with --write to apply{}{}",
                self.changed,
                self.verb.past,
                self.header_only_clause(),
                self.refused_clause()
            )
        } else if self.refused > 0 || self.header_only > 0 {
            format!(
                "0 of {total} files would be {}{}{}",
                self.verb.past,
                self.header_only_clause(),
                self.refused_clause()
            )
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
            "{} {} of {total} files{}{}{failed}",
            self.verb.applied,
            self.changed,
            self.header_only_clause(),
            self.refused_clause()
        )
    }
}

/// Re-emit one complete source document in an explicitly selected target reader locale.
///
/// `path` supplies import/package context; `source` is authoritative document text. `from == None`
/// selects frontmatter, manifest, then product default; an explicit override wins over frontmatter.
/// The target must resolve to an embedded conversion pack. Success returns the canonical body with
/// updated/inserted locale frontmatter and normalized final newline, without writing it. Imported
/// parameter access markers are retained during analysis so calls are checked against the
/// producer's declared mutability, matching formatting and checking behavior.
///
/// # Errors
///
/// Prints diagnostics and returns their classified status for session/target-pack failures; absent
/// emission output or failed frontmatter reconstruction returns `DATA_ERROR`. Re-emission warnings
/// are printed but do not themselves prevent output.
#[cfg(feature = "hir-faber")]
#[allow(dead_code)]
pub(super) fn convert_single_doc(
    path: &Path,
    to: &str,
    from: Option<&str>,
    source: &str,
    diagnostic_mode: radix::services::DiagnosticMode,
    normalize_kernel_heads: bool,
) -> Result<String, i32> {
    convert_single_doc_with_pack(
        path,
        to,
        from,
        source,
        diagnostic_mode,
        None,
        &radix::module::driver::DiagnosticPolicy::default(),
        normalize_kernel_heads,
    )
}

#[cfg(feature = "hir-faber")]
pub fn convert_single_doc_with_pack(
    path: &Path,
    to: &str,
    from: Option<&str>,
    source: &str,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    normalize_kernel_heads: bool,
) -> Result<String, i32> {
    let name = path.display().to_string();
    if split_frontmatter(source).is_ok_and(|split| split.is_ir_only()) {
        eprintln!("error: {name}: cannot convert an IR-only document");
        return Err(exit_status::DATA_ERROR);
    }
    let effective_policy = if path == Path::new("<stdin>") {
        diagnostic_policy.clone()
    } else {
        match faber_cli::package::resolve_diagnostic_policy(
            diagnostic_policy,
            &format_context_path(path),
        ) {
            Ok(policy) => policy,
            Err(diagnostic) => {
                faber_cli::postprocess::print_diagnostics(
                    &[(*diagnostic).clone()],
                    diagnostic_mode,
                    diagnostics_pack,
                );
                return Err(exit_status::status_for_diagnostic(&diagnostic));
            }
        }
    };
    let mut session = match format_session(path, from, source) {
        Ok(session) => session,
        Err(diagnostic) => {
            faber_cli::postprocess::print_diagnostics(
                &[(*diagnostic).clone()],
                diagnostic_mode,
                diagnostics_pack,
            );
            return Err(exit_status::status_for_diagnostic(&diagnostic));
        }
    };
    // A file inside a package converts with that package's import-template
    // names: `§name/…` imports validate against the manifest [paths] table
    // exactly as the package check route resolves them. Without this, the
    // isolated per-file analysis rejects every template-form import.
    if let Ok(spec) = faber_cli::package::discover_package(&format_context_path(path))
        && !spec.templates.is_empty()
    {
        let mut templates = std::collections::BTreeMap::new();
        for (name, target) in &spec.templates {
            templates.insert(name.clone(), target.display().to_string());
        }
        session.config.import_path_templates = Some(templates);
    }
    // Imported signatures carry the producer's parameter access markers. Keep
    // them during conversion just as formatting and checking do, so call-marked
    // mutable arguments are analyzed against the imported callee's real mode.
    if normalize_kernel_heads {
        session
            .config
            .normalize
            .insert(radix::diagnostics::MIGRATION_NORMALIZE_KERNEL_HEADS);
    }
    session.config = session
        .config
        .with_diagnostic_policy(effective_policy.clone());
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
    let split = match split_frontmatter(source) {
        Ok(split) => split,
        Err(error) => {
            eprintln!("error: {name}: {error}");
            return Err(exit_status::DATA_ERROR);
        }
    };
    let converted_body =
        if split.has_program || split.test.is_none() || !split.ir_sections().is_empty() {
            let result = radix::module::driver::reemit_faber(&session, &emit_pack, &name, source);
            Some(accept_conversion_reemit(
                path,
                &session,
                &emit_pack,
                result,
                diagnostic_mode,
                diagnostics_pack,
                &effective_policy,
            )?)
        } else {
            None
        };
    let converted_test = if split.test.is_some() {
        let Some(test_result) =
            radix::module::driver::reemit_faber_test_section(&session, &emit_pack, &name, source)
        else {
            eprintln!(
                "error: {}: conversion failed on test section",
                path.display()
            );
            return Err(exit_status::DATA_ERROR);
        };
        Some(accept_conversion_reemit(
            path,
            &session,
            &emit_pack,
            test_result,
            diagnostic_mode,
            diagnostics_pack,
            &effective_policy,
        )?)
    } else {
        None
    };
    match converted_source_for_write_with_sections_and_diagnostics(
        path,
        source,
        converted_body.as_deref(),
        converted_test.as_deref(),
        to,
    ) {
        Ok((converted, mut warnings)) => {
            radix::module::apply_diagnostic_policy(&mut warnings, &effective_policy);
            faber_cli::postprocess::print_diagnostics(&warnings, diagnostic_mode, diagnostics_pack);
            if warnings
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error)
            {
                return Err(exit_status::status_for_diagnostics(&warnings));
            }
            Ok(converted)
        }
        Err(message) => {
            eprintln!("error: {message}");
            Err(exit_status::DATA_ERROR)
        }
    }
}

/// Apply diagnostic policy, report diagnostics, and require checked output from one converted
/// section (`+++ faber` or `+++ faber test`), failing closed on any error or absent output.
#[cfg(feature = "hir-faber")]
fn accept_conversion_reemit(
    path: &Path,
    session: &Session,
    emit_pack: &radix::module::locale::LocalePack,
    mut result: radix::module::driver::FaberReemitResult,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    effective_policy: &radix::module::driver::DiagnosticPolicy,
) -> Result<String, i32> {
    radix::module::apply_diagnostic_policy(&mut result.diagnostics, effective_policy);
    let had_error = result
        .diagnostics
        .iter()
        .any(radix::module::diagnostics::Diagnostic::is_error);
    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        diagnostic_mode,
        diagnostics_pack.or(session.config.locale_pack.as_ref()),
    );
    if had_error {
        eprintln!(
            "conversion failed while reading {} as locale '{}' and emitting locale '{}'",
            path.display(),
            source_locale_id(session),
            emit_pack.metadata.id,
        );
        return Err(exit_status::status_for_diagnostics(&result.diagnostics));
    }
    let Some(output) = result.output else {
        eprintln!("error: {}: conversion failed", path.display());
        return Err(exit_status::DATA_ERROR);
    };
    Ok(output.code)
}

/// Refuse formatting when the Faber source emitter is not compiled in.
///
/// # Errors
///
/// Always prints the missing-feature message and returns `UNAVAILABLE`; performs no source I/O.
#[cfg(not(feature = "hir-faber"))]
pub(super) fn format_single_doc_with_pack(
    path: &Path,
    source: &str,
    width: Option<NonZeroU32>,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
    format_single_doc_with_style(
        path,
        source,
        width,
        radix::module::driver::FormatStyle::Preserve,
        diagnostic_mode,
        diagnostics_pack,
        diagnostic_policy,
        normalize_kernel_heads,
    )
}

#[cfg(not(feature = "hir-faber"))]
pub(crate) fn format_single_doc_with_style(
    _path: &Path,
    _source: &str,
    _width: Option<NonZeroU32>,
    _style: radix::module::driver::FormatStyle,
    _diagnostic_mode: radix::services::DiagnosticMode,
    _diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    _diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    _normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
    eprintln!("error: `faber format` is not compiled into this binary");
    Err(exit_status::UNAVAILABLE)
}

#[cfg(not(feature = "hir-faber"))]
pub fn convert_single_doc_with_pack(
    _path: &Path,
    _to: &str,
    _from: Option<&str>,
    _source: &str,
    _diagnostic_mode: radix::services::DiagnosticMode,
    _diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    _diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    _normalize_kernel_heads: bool,
) -> Result<String, i32> {
    eprintln!("error: `faber convert` is not compiled into this binary");
    Err(exit_status::UNAVAILABLE)
}

#[cfg(not(feature = "hir-faber"))]
pub(super) fn format_single_doc(
    _path: &Path,
    _source: &str,
    _width: Option<NonZeroU32>,
    _diagnostic_mode: radix::services::DiagnosticMode,
    _normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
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
/// Frontmatter keeps its bytes except the canonical blank-line treatment and legacy re-labelling;
/// the emitted body gets a normalized trailing newline.
/// With `width`, `radix_hir_faber::wrap_faber_source` wraps legal token breaks, allowing protected
/// spans to overflow. Changed wrapping must pass the canonical re-emission equality guard before
/// output is returned. `None` width leaves the emitted body unwrapped. `normalize_kernel_heads`
/// explicitly opts out of retaining authored annotation-style kernel heads. Neither this helper nor
/// the wrap guard writes the supplied path; the caller decides whether to persist a replacement.
///
/// A program section the re-emitter refuses yields [`FormatDoc::HeaderOnly`] instead of an error:
/// the original program bytes stay identical while the header and section layout are
/// canonicalized.
///
/// # Errors
///
/// Prints diagnostics and returns a classified session failure, `SOFTWARE` for an unexpectedly
/// absent reader pack, or `DATA_ERROR` for a header that is not valid TOML, failed wrap
/// validation, or frontmatter reconstruction. These refusals return no replacement document to
/// the write loop.
#[cfg(feature = "hir-faber")]
#[allow(dead_code)]
pub(super) fn format_single_doc(
    path: &Path,
    source: &str,
    width: Option<NonZeroU32>,
    diagnostic_mode: radix::services::DiagnosticMode,
    normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
    format_single_doc_with_pack(
        path,
        source,
        width,
        diagnostic_mode,
        None,
        &radix::module::driver::DiagnosticPolicy::default(),
        normalize_kernel_heads,
    )
}

#[cfg(feature = "hir-faber")]
pub(crate) fn format_single_doc_with_pack(
    path: &Path,
    source: &str,
    width: Option<NonZeroU32>,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
    format_single_doc_with_style(
        path,
        source,
        width,
        radix::module::driver::FormatStyle::Preserve,
        diagnostic_mode,
        diagnostics_pack,
        diagnostic_policy,
        normalize_kernel_heads,
    )
}

#[cfg(feature = "hir-faber")]
pub(crate) fn format_single_doc_with_style(
    path: &Path,
    source: &str,
    width: Option<NonZeroU32>,
    style: radix::module::driver::FormatStyle,
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
    diagnostic_policy: &radix::module::driver::DiagnosticPolicy,
    normalize_kernel_heads: bool,
) -> Result<FormatDoc, i32> {
    let name = path.display().to_string();
    let effective_policy = if path == Path::new("<stdin>") {
        diagnostic_policy.clone()
    } else {
        match faber_cli::package::resolve_diagnostic_policy(
            diagnostic_policy,
            &format_context_path(path),
        ) {
            Ok(policy) => policy,
            Err(diagnostic) => {
                faber_cli::postprocess::print_diagnostics(
                    &[(*diagnostic).clone()],
                    diagnostic_mode,
                    diagnostics_pack,
                );
                return Err(exit_status::status_for_diagnostic(&diagnostic));
            }
        }
    };
    if let Err(error) = split_frontmatter(source)
        && let Some(recovered) = super::format_sections::recover_section_layout(
            &name,
            source,
            &error,
            &effective_policy,
            diagnostic_mode,
            diagnostics_pack,
        )
    {
        return recovered.map(FormatDoc::Full);
    }
    if split_frontmatter(source).is_ok_and(|split| split.is_ir_only()) {
        return Ok(FormatDoc::HeaderOnly {
            document: source.to_owned(),
            reason: "IR-only document has no source program to format".to_owned(),
        });
    }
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
            match header_only_source_for_write_checked(path, source) {
                Ok(document) => {
                    return Ok(FormatDoc::HeaderOnly {
                        document,
                        reason: diagnostic.message.clone(),
                    });
                }
                Err(error) => {
                    return Err(super::format_sections::report_write_error(
                        error,
                        diagnostic_mode,
                        diagnostics_pack,
                        exit_status::status_for_diagnostic(&diagnostic),
                    ));
                }
            }
        }
    };
    // parameter access markers; omitting them turns valid `mut` calls into
    // read-only refusals.
    session.config.preserve_imported_param_access_markers = true;
    session.config.format_style = style;
    session.config.format_width = width.map(|width| width.get() as usize);
    if normalize_kernel_heads {
        session
            .config
            .normalize
            .insert(radix::diagnostics::MIGRATION_NORMALIZE_KERNEL_HEADS);
    }
    session.config = session
        .config
        .with_diagnostic_policy(effective_policy.clone());
    // A file inside a package formats with that package's import-template
    // names: `§name/…` imports validate against the manifest [paths] table
    // exactly as the package check route resolves them. Without this, the
    // isolated per-file analysis rejects every template-form import.
    if let Ok(spec) = faber_cli::package::discover_package(path)
        && !spec.templates.is_empty()
    {
        let mut templates = std::collections::BTreeMap::new();
        for (name, target) in &spec.templates {
            templates.insert(name.clone(), target.display().to_string());
        }
        session.config.import_path_templates = Some(templates);
    }
    let Some(emit_pack) = session.config.locale_pack.as_ref() else {
        // format_session always installs a resolved reader pack; reaching this
        // means the session invariant broke, so fail closed as a diagnostic.
        faber_cli::postprocess::print_diagnostics(
            &[
                radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix::module::diagnostics::DiagnosticId::Unresolved,
                    "format session did not resolve a source locale pack",
                )
                .with_file(name),
            ],
            diagnostic_mode,
            None,
        );
        return Err(exit_status::SOFTWARE);
    };
    let mut result =
        radix::module::driver::reemit_faber(&session, emit_pack, &context_name, source);
    let pre_policy_error_count = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .count();
    radix::module::apply_diagnostic_policy(&mut result.diagnostics, &effective_policy);

    let post_policy_error_count = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .count();
    let had_error = post_policy_error_count > 0;
    let promoted_warning = post_policy_error_count > pre_policy_error_count;
    faber_cli::postprocess::print_diagnostics(
        &result.diagnostics,
        diagnostic_mode,
        diagnostics_pack.or(Some(emit_pack)),
    );
    if promoted_warning {
        return Err(exit_status::status_for_diagnostics(&result.diagnostics));
    }
    let Some(output) = result.output else {
        if !had_error {
            eprintln!("error: {}: format failed", path.display());
        }
        return header_only_outcome(
            path,
            source,
            &result.diagnostics,
            diagnostic_mode,
            diagnostics_pack,
        );
    };
    if had_error {
        return Err(exit_status::status_for_diagnostics(&result.diagnostics));
    }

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

    match formatted_source_for_write_impl(path, source, &body, true) {
        Ok((formatted, mut warnings)) => {
            radix::module::apply_diagnostic_policy(&mut warnings, &effective_policy);
            faber_cli::postprocess::print_diagnostics(&warnings, diagnostic_mode, diagnostics_pack);
            if warnings
                .iter()
                .any(radix::module::diagnostics::Diagnostic::is_error)
            {
                return Err(exit_status::status_for_diagnostics(&warnings));
            }
            Ok(FormatDoc::Full(formatted))
        }
        Err(error) => Err(super::format_sections::report_write_error(
            error,
            diagnostic_mode,
            diagnostics_pack,
            exit_status::DATA_ERROR,
        )),
    }
}

/// Fall back to a layout-only rewrite when the program section was refused.
///
/// Program bytes stay identical, while the header and section layout are canonicalized. A
/// non-TOML header still refuses the whole file with the parse problem named.
#[cfg(feature = "hir-faber")]
fn header_only_outcome(
    path: &Path,
    source: &str,
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    diagnostic_mode: radix::services::DiagnosticMode,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<FormatDoc, i32> {
    let reason = diagnostics
        .iter()
        .find(|diagnostic| diagnostic.is_error())
        .map_or_else(
            || "re-emission produced no output".to_owned(),
            |diagnostic| match diagnostic.code {
                Some(code) => format!("{code}: {}", diagnostic.message),
                None => diagnostic.message.clone(),
            },
        );
    match header_only_source_for_write_checked(path, source) {
        Ok(document) => Ok(FormatDoc::HeaderOnly { document, reason }),
        Err(error) => Err(super::format_sections::report_write_error(
            error,
            diagnostic_mode,
            diagnostics_pack,
            exit_status::DATA_ERROR,
        )),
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
    let Ok((wrapped_source, _)) = formatted_source_for_write_impl(path, source, wrapped, false)
    else {
        return false;
    };
    let name = context_path.display().to_string();
    let again = radix::module::driver::reemit_faber(session, emit_pack, &name, &wrapped_source);
    again.output.is_some_and(|output| output.code == canonical)
}

/// Prepared single-module same-locale format session for batch callers.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
pub struct PreparedFormatSession {
    /// Context path resolved against the working directory for package/import discovery.
    pub context_path: PathBuf,
    /// Isolated per-file session configured for `Target::HirFaber`, `FormatStyle::Preserve`,
    /// `format_width = None`, preserved parameter access markers, and package templates.
    pub session: Session,
}

/// Prepare an isolated same-locale `format_session` using the same path resolution, package
/// import templates, and parameter-access-marker setup as `faber format`.
///
/// # Errors
///
/// Returns boxed diagnostics from source peeling, frontmatter locale validation, package/pack
/// loading, or unresolved reader locale selection.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
pub fn prepare_format_session(
    path: &Path,
    source: &str,
) -> Result<PreparedFormatSession, Box<radix::module::diagnostics::Diagnostic>> {
    let context_path = format_context_path(path);
    let mut session = format_session(&context_path, None, source)?;
    session.config.preserve_imported_param_access_markers = true;
    session.config.format_style = radix::module::driver::FormatStyle::Preserve;
    session.config.format_width = None;
    if let Ok(spec) = faber_cli::package::discover_package(&context_path)
        && !spec.templates.is_empty()
    {
        let mut templates = std::collections::BTreeMap::new();
        for (name, target) in &spec.templates {
            templates.insert(name.clone(), target.display().to_string());
        }
        session.config.import_path_templates = Some(templates);
    }
    Ok(PreparedFormatSession {
        context_path,
        session,
    })
}

/// Resolve an existing relative input against the CLI's working directory
/// before package/import discovery. Discovery needs an absolute path to locate
/// the package root; passing `src/main.fab` directly loses that context and
/// silently treats relative imports as unresolved. Absolute and non-file labels pass through;
/// failure to obtain the working directory also keeps the original path. This is lexical joining,
/// not symlink canonicalization.
#[cfg(feature = "hir-faber")]
pub(super) fn format_context_path(path: &Path) -> PathBuf {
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
                radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix::module::diagnostics::DiagnosticId::NotAString,
                    "frontmatter 'locale' key must be a string",
                )
                .with_phase(radix::module::diagnostics::DiagnosticPhase::Lex)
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
            radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                radix::module::diagnostics::DiagnosticId::Unresolved,
                "reader locale did not resolve",
            )
            .with_file(name),
        )
    })?;

    let mut config = faber_cli::package::product_locale_base()
        .with_target(Target::HirFaber)
        .with_resolved_locale_pack(pack);
    if path.is_file() {
        let route_aliases = faber_cli::package::resolve_manifest_route_aliases(path)?;
        if !route_aliases.is_empty() {
            config = config.with_route_aliases(route_aliases);
        }
        config = faber_cli::package::apply_manifest_check_budgets(config, path, None, None);
    }

    Ok(Session::new(config))
}

/// Diagnostic-only reader label; the sentinel exposes a missing session pack rather than guessing.
fn source_locale_id(session: &Session) -> &str {
    session
        .config
        .locale_pack
        .as_ref()
        .map_or("<unresolved>", |pack| pack.metadata.id.as_str())
}

/// Splice a canonical program into the original document, then sort the opaque section blocks.
///
/// The reader's `body` excludes its separator line; the final section pass restores one empty
/// line before every following marker and orders recognized sections canonically. Section payload
/// bytes are retained unchanged by that pass. The existing header-specific blank-line treatment
/// and legacy-header relabelling run before section ordering.
/// This function never writes despite its name. Callers must supply a body emitted from this
/// document, not section-inclusive output.
/// Empty/newline-only bodies normalize to empty; nonempty bodies end with exactly one `\n`.
/// This normalizes LF bytes only: trailing spaces and CR bytes remain part of the body.
///
/// # Errors
///
/// Returns a path-prefixed message when the raw sections cannot be split; prints nothing.
#[allow(dead_code)]
pub(super) fn formatted_source_for_write(
    path: &Path,
    raw: &str,
    formatted_body: &str,
) -> Result<String, String> {
    formatted_source_for_write_with_diagnostics(path, raw, formatted_body)
        .map(|(document, _)| document)
}

/// [`formatted_source_for_write`] keeping the section diagnostics it raised.
///
/// # Errors
///
/// Same splitting contract as [`formatted_source_for_write`]; also returns the
/// stale-IR drop warning so the caller can apply diagnostic policy before writing.
pub(super) fn formatted_source_for_write_with_diagnostics(
    path: &Path,
    raw: &str,
    formatted_body: &str,
) -> Result<(String, Vec<radix::module::diagnostics::Diagnostic>), String> {
    formatted_source_for_write_impl(path, raw, formatted_body, true)
        .map_err(super::format_sections::WriteAssembleError::into_message)
}

fn formatted_source_for_write_impl(
    path: &Path,
    raw: &str,
    formatted_body: &str,
    report: bool,
) -> Result<
    (String, Vec<radix::module::diagnostics::Diagnostic>),
    super::format_sections::WriteAssembleError,
> {
    use super::format_sections::check_signed_document_unchanged;
    let name = path.display().to_string();
    let (document, warnings, unknown) =
        formatted_source_for_write_core(path, raw, formatted_body, report)?;
    if report {
        let split = split_frontmatter(raw).map_err(|error| {
            super::format_sections::WriteAssembleError::Message(format!("{name}: {error}"))
        })?;
        check_signed_document_unchanged(&name, &split, raw, &document)?;
    }
    for marker in unknown.into_iter().filter(|_| report) {
        eprintln!(
            "warning: {name}: formatter does not know section kind `{marker}`; leaving it in place"
        );
    }
    Ok((document, warnings))
}

fn formatted_source_for_write_core(
    path: &Path,
    raw: &str,
    formatted_body: &str,
    collect_warnings: bool,
) -> Result<
    (
        String,
        Vec<radix::module::diagnostics::Diagnostic>,
        Vec<String>,
    ),
    super::format_sections::WriteAssembleError,
> {
    use super::format_sections::WriteAssembleError;
    let name = path.display().to_string();
    let split = split_frontmatter(raw)
        .map_err(|error| WriteAssembleError::Message(format!("{name}: {error}")))?;
    let body = normalize_trailing_newline(formatted_body);

    // The splitter supplies byte coordinates in this exact raw document. Taking the surrounding
    // bytes from raw, rather than serializing parsed sections, preserves markers and line endings.
    let body_start = split.body_byte_offset as usize;
    let body_end = body_start + split.body.len();
    let prefix = rewrite_header_prefix(&raw[..body_start], split.frontmatter_text);
    let suffix = &raw[body_end..];
    // Rebuild the complete document first; the sibling section writer then canonicalizes every
    // boundary and orders opaque section blocks without changing their payload bytes.
    let document = format!("{prefix}{body}{suffix}");
    let mut warnings = Vec::new();
    let document = if body != split.body && !split.ir_sections().is_empty() {
        if collect_warnings {
            warnings.push(
                radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
                    radix::module::diagnostics::DiagnosticId::FormatterSectionWarning,
                    format!(
                        "{name}: dropping stale S-expression IR sections because the program changed"
                    ),
                )
                .with_phase(radix::module::diagnostics::DiagnosticPhase::Parse)
                .with_file(name.clone()),
            );
        }
        super::format_sections::drop_ir_sections(&document)
    } else {
        document
    };
    let (document, unknown) = super::format_sections::canonicalize_sections(&document);
    Ok((document, warnings, unknown))
}

/// Re-label a legacy bare `+++` … `+++` header pair as `+++ toml` … `+++ faber`.
///
/// The labelled header is the one canonical form (operator direction 2026-11-05, superseding
/// layout ruling 5 of the corpus-extraction handoff, which kept the bare pair for header-only
/// files). Only the two marker words change: the header's TOML bytes, its line endings (LF or
/// CRLF), and everything after the prefix are preserved exactly. Any other shape — a labelled
/// `+++ toml` header or a code-first file — returns the prefix unchanged, and the TOML region is
/// cross-checked against the splitter's own slice so a mismatch keeps the original bytes. The
/// rewritten document re-splits as a labelled header, so the rewrite happens at most once per
/// file (idempotent).
fn relabel_legacy_header_prefix(prefix: &str, frontmatter_text: Option<&str>) -> String {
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

/// Rewrite a program's byte prefix: the legacy re-labelling, then the canonical header
/// blank-line placement. Both rulings hook in here because both own the same region — the bytes
/// before the program — and both read the splitter's frontmatter slice as the header's source of
/// truth.
fn rewrite_header_prefix(prefix: &str, frontmatter_text: Option<&str>) -> String {
    if prefix.starts_with("#!") {
        let shebang_end = prefix.find('\n').map_or(prefix.len(), |index| index + 1);
        let rest = canonical_header_prefix(
            &relabel_legacy_header_prefix(&prefix[shebang_end..], frontmatter_text),
            frontmatter_text,
        );
        return format!("{}{rest}", &prefix[..shebang_end]);
    }
    canonical_header_prefix(
        &relabel_legacy_header_prefix(prefix, frontmatter_text),
        frontmatter_text,
    )
}

/// The prefix split at its header landmarks when it is exactly: the opening marker line
/// (`+++ toml` or a legacy bare `+++`), the splitter's TOML slice, optional intermediate bytes
/// (a stream section sitting between the header and the program), and the program's opening
/// marker line as the prefix's last line.
struct HeaderPrefixShape<'a> {
    /// `+++` for the legacy pair, `+++ toml` for the labelled header (already re-labelled
    /// by the time this parses).
    opener_word: &'a str,
    /// The opener line's own line ending, preserved.
    opener_ending: &'a str,
    /// The header TOML bytes, cross-checked against the splitter's slice.
    toml: &'a str,
    /// Bytes between the TOML region and the program's marker line (stream sections); left
    /// untouched by blank-line placement.
    rest: &'a str,
    /// The program's opening marker word (`+++ faber`, or `+++` for the legacy pair).
    close_word: &'a str,
    /// The marker line's own line ending, preserved.
    close_ending: &'a str,
}

impl<'a> HeaderPrefixShape<'a> {
    /// Parse the prefix against the splitter's frontmatter slice. `None` for any other shape
    /// (code before the first marker, a mismatched TOML slice): those keep their bytes.
    fn parse(prefix: &'a str, frontmatter_text: Option<&'a str>) -> Option<Self> {
        let toml = frontmatter_text?;
        let (opener_word, opener_ending) = if prefix.starts_with("+++ toml\r\n") {
            ("+++ toml", "\r\n")
        } else if prefix.starts_with("+++ toml\n") {
            ("+++ toml", "\n")
        } else if prefix.starts_with("+++\r\n") {
            ("+++", "\r\n")
        } else if prefix.starts_with("+++\n") {
            ("+++", "\n")
        } else {
            return None;
        };
        let after_opener = opener_word.len() + opener_ending.len();
        let close_ending = if prefix.ends_with("\r\n") {
            "\r\n"
        } else if prefix.ends_with('\n') {
            "\n"
        } else {
            return None;
        };
        // A bare opener closes with a bare `+++`; a labelled header closes with `+++ faber`.
        let close_word: &str = if opener_word == "+++" {
            "+++"
        } else {
            "+++ faber"
        };
        let close_start = prefix.len() - close_ending.len() - close_word.len();
        if close_start < after_opener
            || prefix.get(close_start..close_start + close_word.len()) != Some(close_word)
            // The marker line must start at a line boundary: either right after the opener
            // (empty TOML, no rest) or after a newline.
            || (close_start > after_opener && prefix.as_bytes().get(close_start - 1) != Some(&b'\n'))
        {
            return None;
        }
        let toml_end = after_opener + toml.len();
        if toml_end > close_start || &prefix[after_opener..toml_end] != toml {
            return None;
        }
        let mut rest = &prefix[toml_end..close_start];
        // The splitter excludes the one separator line from `toml`; it therefore sits at the
        // beginning of this raw remainder. The header writer will recreate that separator.
        rest = rest
            .strip_prefix("\r\n")
            .or_else(|| rest.strip_prefix('\n'))
            .unwrap_or(rest);
        Some(Self {
            opener_word,
            opener_ending,
            toml,
            rest,
            close_word,
            close_ending,
        })
    }
}

/// Canonicalize the header's blank lines (operator ruling, 2026-11-04): exactly one blank line
/// between top-level TOML tables and before the marker that follows the header; every other
/// header byte — keys, order, comments, values, line endings — preserved. A bare pair that the
/// re-labelling left alone (its TOML slice did not cross-check) keeps its exact bytes.
/// Blank lines inside the intermediate `rest` region are stream-section payload territory and
/// stay untouched: inserting there could change a `base64` section's digest or a text payload.
fn canonical_header_prefix(prefix: &str, frontmatter_text: Option<&str>) -> String {
    let Some(shape) = HeaderPrefixShape::parse(prefix, frontmatter_text) else {
        return prefix.to_owned();
    };
    if shape.opener_word == "+++" {
        return prefix.to_owned();
    }
    let toml = classify_header_toml_lines(shape.toml)
        .map(|kinds| canonical_header_blank_lines(shape.toml, &kinds))
        .unwrap_or_else(|| shape.toml.to_owned());
    let mut out = String::with_capacity(prefix.len() + 4);
    out.push_str(shape.opener_word);
    out.push_str(shape.opener_ending);
    out.push_str(&toml);
    out.push_str(shape.rest);
    out.push_str(shape.close_word);
    out.push_str(shape.close_ending);
    out
}

/// How blank-line placement sees one physical line of the header TOML.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderLineKind {
    /// Empty or whitespace-only line outside any value: eligible gap material.
    Blank,
    /// First line of a top-level `[table]` / `[[table]]` header.
    TableStart,
    /// Any other line: key, comment, or content inside a value.
    Other,
}

/// A physical line's content: the line without its `\n` and optional `\r`.
fn header_line_content(line: &str) -> &str {
    let without_lf = line.strip_suffix('\n').unwrap_or(line);
    without_lf.strip_suffix('\r').unwrap_or(without_lf)
}

/// The line ending a line carries (`"\r\n"`, `"\n"`), defaulting to `"\n"` for a final line
/// that has none.
fn header_line_ending(line: &str) -> &str {
    if line.ends_with("\r\n") { "\r\n" } else { "\n" }
}

/// True when a header line is blank for placement purposes: empty or whitespace-only content.
/// Only called on lines the scanner placed outside values; a blank line inside a multi-line
/// string can never reach a gap run, because the string's closing delimiter line stands between.
fn is_header_gap_text(line: &str) -> bool {
    header_line_content(line).trim().is_empty()
}

/// Classify every physical line of a header TOML region for blank-line placement.
///
/// Table-header recognition needs TOML context, not line shape alone: a line starting with `[`
/// inside a multi-line array or between a multi-line string's delimiters is value content, not a
/// table. The scan walks the region once, tracking string delimiters (single- and multi-line,
/// basic and literal), comments, and value nesting, and classifies each line by the state at its
/// start. `None` means the region uses a construct the scan cannot place with certainty
/// (unterminated strings, unbalanced brackets); the caller then keeps its bytes rather than
/// guessing. Blank lines inside a multi-line string classify as `Other`, keeping them out of
/// every gap.
fn classify_header_toml_lines(toml: &str) -> Option<Vec<HeaderLineKind>> {
    let mut kinds = Vec::new();
    let mut ml_basic = false;
    let mut ml_literal = false;
    let mut depth = 0usize;
    // A backslash survives across lines only inside a multi-line basic string (its
    // line-ending-backslash continuation); everywhere else a new line clears it.
    let mut escape = false;
    for line in toml.split_inclusive('\n') {
        let content = header_line_content(line);
        if !ml_basic {
            escape = false;
        }
        let kind = if ml_basic || ml_literal {
            HeaderLineKind::Other
        } else if content.trim().is_empty() {
            HeaderLineKind::Blank
        } else if depth == 0 && content.trim_start().starts_with('[') {
            HeaderLineKind::TableStart
        } else {
            HeaderLineKind::Other
        };
        kinds.push(kind);

        // Carry string/nesting state across the line so the next line classifies correctly.
        // The walk is byte-wise on purpose: headers carry non-ASCII text, and quote
        // delimiters are ASCII, so byte comparison never splits a character.
        let mut in_basic = false;
        let mut in_literal = false;
        let bytes = content.as_bytes();
        let mut j = 0;
        while j < bytes.len() {
            let byte = bytes[j];
            let quote_run = |needle: &[u8; 3]| bytes[j..].starts_with(needle);
            if ml_basic {
                if escape {
                    escape = false;
                } else if byte == b'\\' {
                    escape = true;
                } else if quote_run(b"\"\"\"") {
                    ml_basic = false;
                    j += 3;
                    // Up to two quotes may hug the closing delimiter as content.
                    for _ in 0..2 {
                        if bytes.get(j) == Some(&b'"') {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    continue;
                }
            } else if ml_literal {
                if quote_run(b"'''") {
                    ml_literal = false;
                    j += 3;
                    for _ in 0..2 {
                        if bytes.get(j) == Some(&b'\'') {
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    continue;
                }
            } else if in_basic {
                if escape {
                    escape = false;
                } else if byte == b'\\' {
                    escape = true;
                } else if byte == b'"' {
                    in_basic = false;
                }
            } else if in_literal {
                if byte == b'\'' {
                    in_literal = false;
                }
            } else {
                match byte {
                    b'"' => {
                        if quote_run(b"\"\"\"") {
                            ml_basic = true;
                            escape = false;
                            j += 3;
                            continue;
                        }
                        in_basic = true;
                    }
                    b'\'' => {
                        if quote_run(b"'''") {
                            ml_literal = true;
                            j += 3;
                            continue;
                        }
                        in_literal = true;
                    }
                    b'#' => break, // a comment runs to the end of its line
                    b'[' | b'{' => depth += 1,
                    b']' | b'}' => {
                        if depth == 0 {
                            return None; // closes nothing this scan opened
                        }
                        depth -= 1;
                    }
                    _ => {}
                }
            }
            j += 1;
        }
        if in_basic || in_literal {
            return None; // a single-line string never closed: not a region this scan trusts
        }
    }
    if ml_basic || ml_literal || depth != 0 {
        return None; // a value is still open at the region's end
    }
    Some(kinds)
}

/// Place the header's blank lines canonically (operator ruling, 2026-11-04):
///
/// - the gap immediately before a top-level table header is exactly one empty line — doubled
///   blanks collapse, a missing blank is inserted;
/// - a comment directly above a table (no blank between them) belongs to that table and keeps
///   the gap as authored, as does any gap the region opens with;
/// - the trailing gap before the marker that follows the header is exactly one empty line when
///   the region has content, and untouched when it has none;
/// - every other byte is preserved.
fn canonical_header_blank_lines(toml: &str, kinds: &[HeaderLineKind]) -> String {
    let lines: Vec<&str> = toml.split_inclusive('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    for (line, kind) in lines.iter().zip(kinds) {
        if *kind == HeaderLineKind::TableStart && !out.is_empty() {
            // The gap run immediately before this table, if any.
            let mut run = 0;
            while run < out.len() && is_header_gap_text(&out[out.len() - 1 - run]) {
                run += 1;
            }
            let only_gap_so_far = out.len() == run;
            let attached_comment = out
                .len()
                .checked_sub(run + 1)
                .is_some_and(|k| header_line_content(&out[k]).trim_start().starts_with('#'));
            if !only_gap_so_far && !attached_comment {
                let separator_ending = if run > 0 {
                    header_line_ending(&out[out.len() - run]).to_owned()
                } else {
                    header_line_ending(out.last().map_or("", |line| line)).to_owned()
                };
                if run > 0 {
                    out.truncate(out.len() - run);
                }
                out.push(separator_ending);
            }
        }
        out.push((*line).to_owned());
    }

    // The trailing gap: the header's content and the marker that follows it are separated by
    // exactly one empty line. A region with no content keeps its bytes.
    let mut run = 0;
    while run < out.len() && is_header_gap_text(&out[out.len() - 1 - run]) {
        run += 1;
    }
    if run < out.len() && !(run == 1 && header_line_content(&out[out.len() - 1]).is_empty()) {
        let ending = header_line_ending(&out[out.len() - 1 - run]).to_owned();
        out.truncate(out.len() - run);
        if out.last().is_some_and(|last| !last.ends_with('\n')) {
            // A final content line without its own ending: give it one before the blank.
            out.push("\n".to_owned());
        }
        out.push(ending);
    }
    out.concat()
}

/// Rewrite only a refused document's header, keeping every other byte identical.
///
/// When the program section cannot be re-emitted, the header still gets the canonical blank-line
/// treatment (operator ruling, 2026-11-04), and the program section and stream sections keep
/// their bytes exactly. The header must be valid TOML regardless of the program: one that does
/// not parse refuses the whole file with the TOML problem named.
///
/// # Errors
///
/// Returns a path-prefixed message when the document cannot be split or the header is not valid
/// TOML; prints nothing.
#[cfg(test)]
pub(super) fn header_only_source_for_write(path: &Path, raw: &str) -> Result<String, String> {
    header_only_source_for_write_checked(path, raw)
        .map_err(super::format_sections::WriteAssembleError::into_message)
}

fn header_only_source_for_write_checked(
    path: &Path,
    raw: &str,
) -> Result<String, super::format_sections::WriteAssembleError> {
    use super::format_sections::{WriteAssembleError, check_signed_document_unchanged};
    let name = path.display().to_string();
    let split = split_frontmatter(raw)
        .map_err(|error| WriteAssembleError::Message(format!("{name}: {error}")))?;
    let document = if let Some(toml) = split.frontmatter_text {
        radix::module::driver::parse_file_frontmatter(toml).map_err(|error| {
            WriteAssembleError::Message(format!("{name}: header is not valid TOML: {error}"))
        })?;
        let body_start = split.body_byte_offset as usize;
        let prefix = rewrite_header_prefix(&raw[..body_start], split.frontmatter_text);
        format!("{prefix}{}", &raw[body_start..])
    } else {
        raw.to_owned()
    };
    let (document, unknown) = super::format_sections::canonicalize_sections(&document);
    check_signed_document_unchanged(&name, &split, raw, &document)?;
    for marker in unknown {
        eprintln!(
            "warning: {name}: formatter does not know section kind `{marker}`; leaving it in place"
        );
    }
    Ok(document)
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
#[allow(dead_code)]
pub(super) fn converted_source_for_write(
    path: &Path,
    raw: &str,
    formatted_body: &str,
    target_locale: &str,
) -> Result<String, String> {
    converted_source_for_write_with_diagnostics(path, raw, formatted_body, target_locale)
        .map(|(document, _)| document)
}

/// [`converted_source_for_write`] keeping the section diagnostics it raised.
///
/// # Errors
///
/// Same splitting contract as [`converted_source_for_write`]; also returns the
/// stale-IR drop warning so the caller can apply diagnostic policy before writing.
#[allow(dead_code)]
pub(super) fn converted_source_for_write_with_diagnostics(
    path: &Path,
    raw: &str,
    formatted_body: &str,
    target_locale: &str,
) -> Result<(String, Vec<radix::module::diagnostics::Diagnostic>), String> {
    converted_source_for_write_with_sections_and_diagnostics(
        path,
        raw,
        Some(formatted_body),
        None,
        target_locale,
    )
}

/// Reconstruct a converted document with optional converted program and `+++ faber test` sections,
/// preserving non-Faber sections (`+++ toml`, stream fixtures) and rewriting `locale`.
///
/// # Errors
///
/// Returns a path-prefixed message when frontmatter or section splitting fails.
fn converted_source_for_write_with_sections_and_diagnostics(
    path: &Path,
    raw: &str,
    formatted_body: Option<&str>,
    formatted_test: Option<&str>,
    target_locale: &str,
) -> Result<(String, Vec<radix::module::diagnostics::Diagnostic>), String> {
    let staged = match formatted_test {
        Some(test_body) => splice_test_section_for_write(path, raw, test_body)?,
        None => raw.to_owned(),
    };
    let (formatted, warnings) = match formatted_body {
        Some(body) => formatted_source_for_write_with_diagnostics(path, &staged, body)?,
        None => {
            let (document, unknown) = super::format_sections::canonicalize_sections(&staged);
            let name = path.display().to_string();
            for marker in unknown {
                eprintln!(
                    "warning: {name}: formatter does not know section kind `{marker}`; leaving it in place"
                );
            }
            (document, Vec::new())
        }
    };
    let converted = rewrite_frontmatter_locale(&formatted, target_locale)?;
    Ok((converted, warnings))
}

/// Replace the `+++ faber test` payload bytes inside `raw`, leaving all other sections intact.
fn splice_test_section_for_write(
    path: &Path,
    raw: &str,
    formatted_test: &str,
) -> Result<String, String> {
    let name = path.display().to_string();
    let split = split_frontmatter(raw).map_err(|error| format!("{name}: {error}"))?;
    let Some(test) = split.test else {
        return Err(format!(
            "{name}: document has no `+++ faber test` section to replace"
        ));
    };
    let test_start = test.byte_offset as usize;
    let test_end = test_start + test.content.len();
    let test_body = normalize_trailing_newline(formatted_test);
    Ok(format!(
        "{}{test_body}{}",
        &raw[..test_start],
        &raw[test_end..]
    ))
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
    let shebang = split.shebang.unwrap_or("");
    let after_shebang = &source[shebang.len()..];
    let Some(frontmatter) = split.frontmatter_text else {
        // EDGE: a file that opens with a section marker already labels its program, so the new
        // header goes in front of it; a marker-free file gets the header and a `+++ faber` marker.
        if after_shebang.starts_with("+++ ") {
            return Ok(format!(
                "{shebang}+++ toml\nlocale = \"{locale}\"\n\n{after_shebang}"
            ));
        }
        return Ok(format!(
            "{shebang}+++ toml\nlocale = \"{locale}\"\n\n+++ faber\n{after_shebang}"
        ));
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

    let frontmatter_start = after_shebang
        .find('\n')
        .map(|index| shebang.len() + index + 1)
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

/// Format one in-memory `.fab` document for `faber mcp serve` without touching disk
/// or printing diagnostics to stdout/stderr.
///
/// # Errors
///
/// Returns a human-readable error message when formatting is unavailable or the
/// source cannot be formatted cleanly.
#[cfg(feature = "hir-faber")]
pub(super) fn format_in_memory_for_mcp(
    name: &str,
    source: &str,
    diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<String, String> {
    let virtual_path = Path::new("<stdin>");
    let mut session = format_session(virtual_path, None, source).map_err(|diag| {
        radix::module::diagnostics::render_message_with_pack(&diag, diagnostics_pack)
    })?;
    session.config.preserve_imported_param_access_markers = true;
    let Some(emit_pack) = session.config.locale_pack.as_ref() else {
        return Err("format session did not resolve a source locale pack".to_owned());
    };
    let result = radix::module::driver::reemit_faber(&session, emit_pack, name, source);
    let errors: Vec<String> = result
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .map(|diag| radix::module::diagnostics::render_message_with_pack(diag, diagnostics_pack))
        .collect();
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    let Some(output) = result.output else {
        return Err(format!("{name}: formatter produced no output"));
    };
    let (document, _) =
        formatted_source_for_write_with_diagnostics(Path::new(name), source, &output.code)?;
    Ok(document)
}

#[cfg(not(feature = "hir-faber"))]
pub(super) fn format_in_memory_for_mcp(
    _name: &str,
    _source: &str,
    _diagnostics_pack: Option<&radix::module::locale::LocalePack>,
) -> Result<String, String> {
    Err("formatting is not enabled in this build (missing hir-faber feature)".to_owned())
}

/// Match the exact lowercase extension; recursive callers rely on this rather than parsing content.
fn is_fab_file(path: &Path) -> bool {
    path.extension().and_then(|ext| ext.to_str()) == Some("fab")
}

/// Assembled complete document and non-fatal section metadata returned by batch reconstruction.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
#[derive(Debug)]
pub struct BatchReconstructResult {
    /// Complete reconstructed UTF-8 document.
    pub document: String,
    /// Structured formatter warnings (for example stale S-expression IR sections dropped).
    pub warnings: Vec<radix::module::diagnostics::Diagnostic>,
    /// Unknown section markers retained verbatim as anchors.
    pub unknown_sections: Vec<String>,
}

/// Structured failure returned by [`reconstruct_document_for_batch`] without printing to stderr.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
#[derive(Debug)]
pub enum BatchReconstructError {
    /// Frontmatter or section syntax is invalid.
    InvalidSections { reason: String },
    /// A requested target section (`faber` or `faber test`) is absent from the original document.
    MissingSection {
        section: &'static str,
        reason: String,
    },
    /// A Faber section present in the original document was omitted from reconstruction.
    MissingEmittedBody {
        section: &'static str,
        reason: String,
    },
    /// Reconstruction would mutate a signed/protected document (`E1978`).
    ProtectedContent {
        reason: String,
        diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
    },
}

/// Splice emitted `+++ faber` and/or `+++ faber test` bodies back into `raw_original`'s non-Faber
/// structure (header, comments, licenses, `latex explain`, expected streams, `lean`, etc.) in
/// canonical section order without printing warnings or errors to stderr.
///
/// Every Faber section present in `raw_original` (`+++ faber` and/or `+++ faber test`) MUST have
/// a corresponding `Some(...)` emitted body supplied; omitting a present section fails closed with
/// [`BatchReconstructError::MissingEmittedBody`] rather than silently preserving original bytes.
///
/// # Errors
///
/// Returns [`BatchReconstructError`] when frontmatter/sections are invalid, a requested target
/// section is absent, a present Faber section's emitted body is omitted, no Faber section exists
/// in `raw_original`, or reconstruction would mutate a signed/protected document.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
pub fn reconstruct_document_for_batch(
    path: &Path,
    raw_original: &str,
    emitted_program_body: Option<&str>,
    emitted_test_body: Option<&str>,
) -> Result<BatchReconstructResult, BatchReconstructError> {
    use super::format_sections::{WriteAssembleError, check_signed_document_unchanged};

    let name = path.display().to_string();
    let original_split = split_frontmatter(raw_original).map_err(|error| {
        BatchReconstructError::InvalidSections {
            reason: format!("{name}: {error}"),
        }
    })?;
    if emitted_program_body.is_some() && !original_split.has_program {
        return Err(BatchReconstructError::MissingSection {
            section: "faber",
            reason: format!("{name}: document has no `+++ faber` program section to replace"),
        });
    }
    if emitted_test_body.is_some() && original_split.test.is_none() {
        return Err(BatchReconstructError::MissingSection {
            section: "faber test",
            reason: format!("{name}: document has no `+++ faber test` section to replace"),
        });
    }
    if !original_split.has_program && original_split.test.is_none() {
        return Err(BatchReconstructError::MissingSection {
            section: "faber",
            reason: format!(
                "{name}: document has neither a `+++ faber` program nor a `+++ faber test` section to reconstruct"
            ),
        });
    }
    if original_split.has_program && emitted_program_body.is_none() {
        return Err(BatchReconstructError::MissingEmittedBody {
            section: "faber",
            reason: format!(
                "{name}: emitted `+++ faber` program body is required to reconstruct this document"
            ),
        });
    }
    if original_split.test.is_some() && emitted_test_body.is_none() {
        return Err(BatchReconstructError::MissingEmittedBody {
            section: "faber test",
            reason: format!(
                "{name}: emitted `+++ faber test` body is required to reconstruct this document"
            ),
        });
    }

    let staged = match emitted_test_body {
        Some(test_body) => splice_test_section_for_write(path, raw_original, test_body)
            .map_err(|reason| BatchReconstructError::InvalidSections { reason })?,
        None => raw_original.to_owned(),
    };

    let (document, warnings, unknown_sections) = match emitted_program_body {
        Some(program_body) => formatted_source_for_write_core(path, &staged, program_body, true)
            .map_err(|error| match error {
                WriteAssembleError::Diagnostic(diag) => BatchReconstructError::ProtectedContent {
                    reason: format_batch_diagnostic_reason(&diag),
                    diagnostics: vec![diag],
                },
                WriteAssembleError::Message(reason) => {
                    BatchReconstructError::InvalidSections { reason }
                }
            })?,
        None => {
            let (document, unknown_sections) =
                super::format_sections::canonicalize_sections(&staged);
            (document, Vec::new(), unknown_sections)
        }
    };

    if let Err(WriteAssembleError::Diagnostic(diag)) =
        check_signed_document_unchanged(&name, &original_split, raw_original, &document)
    {
        return Err(BatchReconstructError::ProtectedContent {
            reason: format_batch_diagnostic_reason(&diag),
            diagnostics: vec![diag],
        });
    }

    Ok(BatchReconstructResult {
        document,
        warnings,
        unknown_sections,
    })
}

/// Fail-closed outcome of pinning `FormatStyle::Canonical`, `width = None`, and same source
/// locale on one complete document.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
#[derive(Debug)]
pub enum BatchFormatOutcome {
    /// Every present Faber section (`+++ faber` and/or `+++ faber test`) genuinely re-emitted
    /// and revalidated with zero error diagnostics, and the complete document reassembled cleanly.
    Full {
        document: String,
        warnings: Vec<radix::module::diagnostics::Diagnostic>,
        unknown_sections: Vec<String>,
        program_reemitted: bool,
        test_reemitted: bool,
        source_diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
        post_source_diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
    },
    /// Document requires a header-only fallback (for example IR-only), which is refused.
    HeaderOnlyRefused {
        reason: String,
        diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
    },
    /// `split_frontmatter` failed with a layout error that CLI formatting would try to recover
    /// via `recover_section_layout`; refused for batch canonicalization.
    RecoveryRefused { reason: String },
    /// Frontmatter or section structure is invalid or a target section disappeared.
    InvalidSections { reason: String },
    /// Canonicalization would mutate a signed/protected document (`E1978`).
    ProtectedContent {
        reason: String,
        diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
    },
    /// Preparation, analysis, emission, comment preservation, or revalidation failed.
    Failed {
        stage: radix::module::driver::faber_format::FaberReemitStage,
        analysis_ran: bool,
        generator_invoked: bool,
        reanalysis_ran: bool,
        reanalysis_passed: bool,
        source_diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
        post_source_diagnostics: Vec<radix::module::diagnostics::Diagnostic>,
    },
}

/// Canonicalize one complete UTF-8 document under pinned `FormatStyle::Canonical`, `width = None`,
/// and the document's own source locale (no locale translation), failing closed on header-only
/// fallbacks, layout-only recovery, invalid sections, protected content, or any program/test
/// re-emission failure.
///
/// **Full-section canonical formatter contract:**
/// - Program-only documents match `faber format --canonical --stdout`
///   (`format_single_doc_with_style(..., FormatStyle::Canonical, ...)`) byte-for-byte on identical
///   input.
/// - Test-bearing documents (mixed and test-only) canonicalize BOTH `+++ faber` (when present) and
///   `+++ faber test` via `reemit_faber_test_section_staged(..., FormatStyle::Canonical)`, whereas
///   the existing `faber format` CLI leaves `+++ faber test` verbatim (CLI defaults remain
///   unchanged).
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
#[must_use]
pub fn canonicalize_document_for_batch(path: &Path, document: &str) -> BatchFormatOutcome {
    use radix::module::driver::faber_format::{
        FaberReemitStage, reemit_faber_staged, reemit_faber_test_section_staged,
    };

    let name = path.display().to_string();
    let split = match split_frontmatter(document) {
        Ok(split) => split,
        Err(error) => {
            let reason = format!("{name}: {error}");
            if is_recoverable_section_layout_error(document, &error) {
                return BatchFormatOutcome::RecoveryRefused { reason };
            }
            return BatchFormatOutcome::InvalidSections { reason };
        }
    };
    if split.is_ir_only() {
        return BatchFormatOutcome::HeaderOnlyRefused {
            reason: "IR-only document has no source program to format".to_owned(),
            diagnostics: Vec::new(),
        };
    }
    if !split.has_program && split.test.is_none() {
        return BatchFormatOutcome::HeaderOnlyRefused {
            reason: "document has neither a Faber program nor a `+++ faber test` section"
                .to_owned(),
            diagnostics: Vec::new(),
        };
    }

    let mut prepared = match prepare_format_session(path, document) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return BatchFormatOutcome::Failed {
                stage: FaberReemitStage::Prepare,
                analysis_ran: false,
                generator_invoked: false,
                reanalysis_ran: false,
                reanalysis_passed: false,
                source_diagnostics: vec![*diagnostic],
                post_source_diagnostics: Vec::new(),
            };
        }
    };
    prepared.session.config.format_style = radix::module::driver::FormatStyle::Canonical;
    prepared.session.config.format_width = None;
    let Some(emit_pack) = prepared.session.config.locale_pack.clone() else {
        let diag = radix::module::diagnostics::Diagnostic::from_id_bridged_with_message(
            radix::module::diagnostics::DiagnosticId::Unresolved,
            "format session did not resolve a source locale pack",
        )
        .with_phase(radix::module::diagnostics::DiagnosticPhase::Lex)
        .with_file(name);
        return BatchFormatOutcome::Failed {
            stage: FaberReemitStage::Prepare,
            analysis_ran: false,
            generator_invoked: false,
            reanalysis_ran: false,
            reanalysis_passed: false,
            source_diagnostics: vec![diag],
            post_source_diagnostics: Vec::new(),
        };
    };

    let context_name = prepared.context_path.display().to_string();
    let mut source_diagnostics = Vec::new();
    let mut post_source_diagnostics = Vec::new();

    let emitted_program = if split.has_program {
        let staged = reemit_faber_staged(&prepared.session, &emit_pack, &context_name, document);
        let ok = staged.success()
            && staged.analysis_ran
            && staged.generator_invoked
            && staged.reanalysis_ran
            && staged.reanalysis_passed;
        if !ok {
            return BatchFormatOutcome::Failed {
                stage: staged.stage,
                analysis_ran: staged.analysis_ran,
                generator_invoked: staged.generator_invoked,
                reanalysis_ran: staged.reanalysis_ran,
                reanalysis_passed: staged.reanalysis_passed,
                source_diagnostics: staged.source_diagnostics,
                post_source_diagnostics: staged.post_source_diagnostics,
            };
        }
        source_diagnostics.extend(staged.source_diagnostics);
        post_source_diagnostics.extend(staged.post_source_diagnostics);
        staged.output.map(|output| output.code)
    } else {
        None
    };

    let emitted_test = if split.test.is_some() {
        let Some(staged) = reemit_faber_test_section_staged(
            &prepared.session,
            &emit_pack,
            &context_name,
            document,
        ) else {
            return BatchFormatOutcome::InvalidSections {
                reason: format!(
                    "{name}: expected `+++ faber test` section disappeared during re-emission"
                ),
            };
        };
        let ok = staged.success()
            && staged.analysis_ran
            && staged.generator_invoked
            && staged.reanalysis_ran
            && staged.reanalysis_passed;
        if !ok {
            return BatchFormatOutcome::Failed {
                stage: staged.stage,
                analysis_ran: staged.analysis_ran,
                generator_invoked: staged.generator_invoked,
                reanalysis_ran: staged.reanalysis_ran,
                reanalysis_passed: staged.reanalysis_passed,
                source_diagnostics: staged.source_diagnostics,
                post_source_diagnostics: staged.post_source_diagnostics,
            };
        }
        source_diagnostics.extend(staged.source_diagnostics);
        post_source_diagnostics.extend(staged.post_source_diagnostics);
        staged.output.map(|output| output.code)
    } else {
        None
    };

    let program_reemitted = emitted_program.is_some();
    let test_reemitted = emitted_test.is_some();
    match reconstruct_document_for_batch(
        path,
        document,
        emitted_program.as_deref(),
        emitted_test.as_deref(),
    ) {
        Ok(reconstructed) => BatchFormatOutcome::Full {
            document: reconstructed.document,
            warnings: reconstructed.warnings,
            unknown_sections: reconstructed.unknown_sections,
            program_reemitted,
            test_reemitted,
            source_diagnostics,
            post_source_diagnostics,
        },
        Err(BatchReconstructError::InvalidSections { reason })
        | Err(BatchReconstructError::MissingSection { reason, .. })
        | Err(BatchReconstructError::MissingEmittedBody { reason, .. }) => {
            BatchFormatOutcome::InvalidSections { reason }
        }
        Err(BatchReconstructError::ProtectedContent {
            reason,
            diagnostics,
        }) => BatchFormatOutcome::ProtectedContent {
            reason,
            diagnostics,
        },
    }
}

/// Thin probe result mirroring [`FormatDoc`] from `format_single_doc_with_style`.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
#[derive(Debug)]
pub enum BatchSingleDocProbe {
    /// Full canonical document returned by `format_single_doc_with_style`.
    Full(String),
    /// Header-only fallback returned by `format_single_doc_with_style`.
    HeaderOnly { document: String, reason: String },
}

/// Invoke `format_single_doc_with_style` directly with `FormatStyle::Canonical` and `width = None`
/// so batch tests can verify byte-for-byte parity and `FormatDoc::HeaderOnly` refusal detection.
///
/// # Errors
///
/// Returns the classified exit status produced by `format_single_doc_with_style`.
#[cfg(feature = "hir-faber")]
#[doc(hidden)]
pub fn probe_single_doc_canonical(path: &Path, source: &str) -> Result<BatchSingleDocProbe, i32> {
    format_single_doc_with_style(
        path,
        source,
        None,
        radix::module::driver::FormatStyle::Canonical,
        radix::services::DiagnosticMode::Normal,
        None,
        &radix::module::driver::DiagnosticPolicy::default(),
        false,
    )
    .map(|doc| match doc {
        FormatDoc::Full(document) => BatchSingleDocProbe::Full(document),
        FormatDoc::HeaderOnly { document, reason } => {
            BatchSingleDocProbe::HeaderOnly { document, reason }
        }
    })
}

#[cfg(feature = "hir-faber")]
fn is_recoverable_section_layout_error(
    source: &str,
    error: &radix::module::driver::FrontmatterError,
) -> bool {
    use radix::module::driver::FrontmatterError;
    let has_ir = source.lines().any(|line| {
        let line = line.trim_end_matches('\r');
        line == "+++ sexp" || line.starts_with("+++ sexp ")
    });
    if has_ir || super::format_sections::has_signature_marker(source) {
        return false;
    }
    matches!(
        error,
        FrontmatterError::UnknownFormat { .. }
            | FrontmatterError::UnknownName { .. }
            | FrontmatterError::EmptyTest { .. }
            | FrontmatterError::DuplicateSection { .. }
    )
}

#[cfg(feature = "hir-faber")]
fn format_batch_diagnostic_reason(diag: &radix::module::diagnostics::Diagnostic) -> String {
    match diag.code {
        Some(code) => format!("{code}: {}", diag.message),
        None => diag.message.clone(),
    }
}
