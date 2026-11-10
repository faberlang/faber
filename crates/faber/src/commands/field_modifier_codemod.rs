//! `faber field-modifier-codemod` — insert `varia` (en `var`) before every
//! unmarked field of a top-level `genus` declaration.
//!
//! The rewrite is span-based (`radix::services::insert_field_modifiers`): each
//! file gets its own reader pack's spelling and every other byte stays
//! identical. Modifier selection, field-span discovery, and reparsing belong to the compiler
//! service; file discovery, reader-session selection, mode handling, and reporting live here.
//! Union and variant payload fields are outside this rewrite. HIR re-emission is deliberately not
//! used: it would normalize unrelated source bytes and obscure the insertion-only diff.
//!
//! Sources and locale/package context are read before rewriting. Shared path discovery and status
//! accounting live in `format`. There is no stdin route. A refused file is never written; write
//! mode applies each successful file directly, with no batch rollback or atomic replacement.
//! Report/stdout modes write no source files. Diagnostics go to stderr, reports to stdout; refusals
//! take precedence over drift (exit 1) or write failures when choosing the final status. Usage:
//!
//! ```text
//! faber field-modifier-codemod <PATH>...           # report only (default), exit 1 on drift
//! faber field-modifier-codemod --check <PATH>...   # explicit spelling of the default
//! faber field-modifier-codemod --write <PATH>...   # rewrite changed files in place
//! faber field-modifier-codemod --stdout <FILE>     # print one rewritten file
//! ```

use super::format::{RewriteTally, RewriteVerb};
use std::fs;
use std::path::{Path, PathBuf};

/// Select inputs and one rewrite mode; clap enforces mutually exclusive check/stdout/write flags.
///
/// Files/directories are resolved before any rewrite. With no mode flag the command reports drift
/// without writing. If built without clap validation, stdout takes precedence over mutation;
/// otherwise `check` or an unset `write` selects report-only mode.
#[derive(Debug, Clone)]
pub struct FieldModifierCodemodCommand {
    /// Files/directories to search recursively for lowercase `.fab`; empty uses the current
    /// directory. Paths are sorted/deduplicated lexically, not by canonical filesystem identity.
    pub paths: Vec<PathBuf>,
    /// Explicit report-only mode; changed files cause exit 1 after the summary.
    pub check: bool,
    /// Print one rewritten document with no summary; requires exactly one resolved file.
    pub stdout: bool,
    /// Overwrite changed files after a successful rewrite; false defaults to report-only.
    pub write: bool,
}

/// Rewrite one complete UTF-8 document using its resolved reader pack, without writing it.
///
/// `path` supplies package/locale context; its contents need not equal `source`. The actual input
/// includes optional frontmatter. Formatting session selection gives frontmatter priority, then
/// package locale and the product default. Success carries the rewritten source and insertion
/// count; zero insertions returns identical bytes. Existing field modifiers and annotations are
/// retained. No semantic/type analysis is performed, and success does not certify that the source
/// will compile.
///
/// # Errors
///
/// Returns a message for invalid frontmatter, package/locale resolution failure, or refusal by the
/// span rewriter. The service permits the recoverable `field_modifier_missing` parse diagnostic it
/// repairs, but refuses other lexical/parse failures or a failed reparse of the rewritten body.
pub fn codemod_field_modifiers(
    path: &Path,
    source: &str,
) -> Result<radix::services::FieldModifierCodemod, String> {
    let session = super::format::format_session(path, None, source)
        .map_err(|diagnostic| diagnostic.message.clone())?;
    let pack = session
        .config
        .locale_pack
        .as_ref()
        .ok_or_else(|| "reader locale did not resolve".to_owned())?;
    radix::services::insert_field_modifiers(pack, source)
}

/// Run the codemod over files and directories, matching `faber format`'s
/// report/`--write`/stdout contract: report-only by default; report and
/// summary lines go to stdout, diagnostics to stderr.
///
/// Callers should supply clap-validated mode flags. Discovery produces sorted/deduplicated paths;
/// no files exits with `NO_INPUT`, and multi-file stdout exits with `USAGE`. Processing continues
/// after per-file read, rewrite, or write failures. The first refusal determines the final
/// refusal status (including an unclassified `FAILURE` status); otherwise report drift exits 1 and
/// write failures exit with `CANT_CREATE`. Stdout mode returns success even when its emitted bytes
/// differ from the input.
pub fn cmd_field_modifier_codemod(command: &FieldModifierCodemodCommand) {
    let files = match super::format::resolve_convert_paths(&command.paths) {
        Ok(files) => files,
        Err((status, message)) => {
            eprintln!("error: {message}");
            std::process::exit(status);
        }
    };
    if files.is_empty() {
        eprintln!("error: no .fab files found for field-modifier codemod");
        faber_cli::exit_status::exit_no_input();
    }
    if command.stdout && files.len() > 1 {
        eprintln!(
            "error: --stdout accepts exactly one input file, found {}; use --check or --write for multiple files",
            files.len()
        );
        faber_cli::exit_status::exit_usage();
    }

    let report_only = command.check || !command.write;
    let mut tally = RewriteTally::new(RewriteVerb::CODEMOD);
    for path in &files {
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(faber_cli::exit_status::NO_INPUT);
                continue;
            }
        };
        let result = match codemod_field_modifiers(path, &source) {
            Ok(result) => result,
            Err(message) => {
                eprintln!("error: {}: {message}", path.display());
                tally.refuse(faber_cli::exit_status::DATA_ERROR);
                continue;
            }
        };
        if command.stdout {
            print!("{}", result.source);
            continue;
        }
        // Count byte drift, not the service's insertion count, so reporting and mutation use the
        // same predicate even if the service's result representation changes.
        if result.source == source {
            continue;
        }
        if report_only {
            println!("{}", tally.would_line(path));
            tally.changed += 1;
        } else if fs::write(path, &result.source).is_ok() {
            println!("{}", tally.applied_line(path));
            tally.changed += 1;
        } else {
            eprintln!("error: failed to write '{}'", path.display());
            tally.write_failed += 1;
        }
    }

    if command.stdout {
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status());
        }
        return;
    }
    let total = files.len();
    if report_only {
        println!("{}", tally.report_summary(total));
        if tally.refused > 0 {
            std::process::exit(tally.refusal_status());
        }
        if tally.changed > 0 {
            // Drift is a report, not a classed failure.
            std::process::exit(faber_cli::exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status());
    }
    if tally.write_failed > 0 {
        faber_cli::exit_status::exit_cant_create();
    }
}

#[cfg(all(test, feature = "hir-faber"))]
#[path = "field_modifier_codemod_test.rs"]
mod tests;
