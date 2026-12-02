//! `faber migrate` — unified two-tier source migration runner.
//!
//! Replaces one-off CLI codemod subcommands and per-feature `--normalize-*` flags with one
//! composable, multi-section-aware command backed by [`radix::services::migrate_source`]:
//!
//! ```text
//! faber migrate <PATH>...                      # report only (default), exit 1 on drift
//! faber migrate --check <PATH>...              # explicit report-only spelling
//! faber migrate --list                         # list registered migrations, tiers, and editions
//! faber migrate --id <migration> <PATH>...     # run one named migration
//! faber migrate --to-edition <name> <PATH>...  # migrate and verify for target edition
//! faber migrate --write <PATH>...              # write only verified changed files in place
//! faber migrate --stdout <FILE>                # print one migrated file without writing
//! ```

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use faber_cli::exit_status;
use radix::diagnostics::Edition;
use radix::services::{
    MigrateOptions, MigrateResult, MigrationSelection, lookup_migration, migrate_source,
    registered_migrations,
};

use super::format::{RewriteTally, RewriteVerb, format_context_path, format_session};

/// Parsed, command-layer configuration for `faber migrate`.
#[derive(Debug, Clone)]
pub struct MigrateCommand {
    /// Files or directories to search recursively for lowercase `.fab` files.
    pub paths: Vec<PathBuf>,
    /// Optional library-home override for package/import resolution.
    pub library_home: Option<PathBuf>,
    /// List registered migrations, tiers, and target editions, then exit 0.
    pub list: bool,
    /// Run a single named migration (`--id <migration>`).
    pub id: Option<String>,
    /// Run all migrations required to reach the target edition (`--to-edition <name>`).
    pub to_edition: Option<String>,
    /// Explicit report-only mode; exit 1 on drift.
    pub check: bool,
    /// Print one migrated document to stdout without writing.
    pub stdout: bool,
    /// Overwrite only verified changed files in place (refused files are never written).
    pub write: bool,
}

/// Resolve CLI selection flags (`--id` / `--to-edition` / default) into a [`MigrationSelection`].
///
/// # Errors
/// Returns a user-facing error message for an unknown migration ID or unsupported edition name.
pub fn resolve_migration_selection(
    id: Option<&str>,
    to_edition: Option<&str>,
) -> Result<MigrationSelection, String> {
    if let Some(id_raw) = id {
        let entry = lookup_migration(id_raw).ok_or_else(|| {
            let known = registered_migrations()
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            format!("unknown migration '{id_raw}'; run `faber migrate --list` (available: {known})")
        })?;
        return Ok(MigrationSelection::Single(entry.id));
    }
    if let Some(ed_raw) = to_edition {
        let edition = Edition::parse(ed_raw.trim()).ok_or_else(|| {
            format!(
                "unsupported edition '{}'; expected one of: {}",
                ed_raw.trim(),
                Edition::accepted_names()
            )
        })?;
        return Ok(MigrationSelection::ToEdition(edition));
    }
    Ok(MigrationSelection::AllTextEdits)
}

/// Format the `--list` table describing every registered migration, its tier, and target edition.
#[must_use]
pub fn format_migration_list() -> String {
    let mut out = String::new();
    for entry in registered_migrations() {
        let edition = entry
            .target_edition
            .map_or_else(|| "-".to_owned(), |ed| ed.name().to_owned());
        out.push_str(&format!(
            "{:<24} {:<14} {:<10} {}\n",
            entry.id.as_str(),
            entry.tier.as_str(),
            edition,
            entry.summary
        ));
    }
    out
}

/// Run the selected migration(s) over one complete UTF-8 `.fab` document in memory.
///
/// # Errors
/// Returns an error string when session resolution, migration, re-lex/re-parse, `--to-edition`
/// target checking, or fixed-point verification fails.
pub fn migrate_document(
    path: &Path,
    source: &str,
    selection: MigrationSelection,
) -> Result<MigrateResult, String> {
    let context_path = format_context_path(path);
    let context_name = context_path.display().to_string();
    let mut session =
        format_session(&context_path, None, source).map_err(|diag| diag.message.clone())?;
    session.config.preserve_imported_param_access_markers = true;
    if let Ok(spec) = faber_cli::package::discover_package(&context_path) {
        if !spec.templates.is_empty() {
            let mut templates = BTreeMap::new();
            for (name, target) in &spec.templates {
                templates.insert(name.clone(), target.display().to_string());
            }
            session.config.import_path_templates = Some(templates);
        }
        if !session.config.edition_explicit {
            let manifest_path = spec.package_root.join("faber.toml");
            if let Ok(manifest) = radix::program::manifest::read_manifest(&manifest_path)
                && let Ok(edition) = radix::program::manifest::manifest_edition(
                    &manifest.package.edition,
                    &manifest_path,
                )
            {
                session.config.edition = edition;
            }
        }
    }
    migrate_source(
        &session,
        &context_name,
        source,
        MigrateOptions {
            selection,
            ..MigrateOptions::default()
        },
    )
}

/// Execute `faber migrate` with report-only default, `--list`, `--id`, `--to-edition`,
/// `--write`, and `--stdout`.
pub fn cmd_migrate(command: &MigrateCommand) {
    if command.list {
        print!("{}", format_migration_list());
        return;
    }

    let selection =
        match resolve_migration_selection(command.id.as_deref(), command.to_edition.as_deref()) {
            Ok(selection) => selection,
            Err(message) => {
                eprintln!("error: {message}");
                exit_status::exit_usage();
            }
        };

    let files = match super::format::resolve_convert_paths(&command.paths) {
        Ok(files) => files,
        Err((status, message)) => {
            eprintln!("error: {message}");
            std::process::exit(status);
        }
    };
    if files.is_empty() {
        eprintln!("error: no .fab files found to migrate");
        exit_status::exit_no_input();
    }
    if command.stdout && files.len() > 1 {
        eprintln!(
            "error: --stdout accepts exactly one input file, found {}; use --check or --write for multiple files",
            files.len()
        );
        exit_status::exit_usage();
    }

    let report_only = command.check || !command.write;
    let mut tally = RewriteTally::new(RewriteVerb::MIGRATE);
    for path in &files {
        let source = match fs::read_to_string(path) {
            Ok(source) => source,
            Err(err) => {
                eprintln!("error: failed to read '{}': {err}", path.display());
                tally.refuse(exit_status::NO_INPUT);
                continue;
            }
        };
        faber_cli::library::reconfigure_library_home_for_input_with_override(
            command.library_home.as_deref(),
            path,
            true,
        );
        let result = match migrate_document(path, &source, selection) {
            Ok(result) => result,
            Err(message) => {
                eprintln!("error: {}: {message}", path.display());
                tally.refuse(exit_status::DATA_ERROR);
                continue;
            }
        };
        if command.stdout {
            print!("{}", result.source);
            continue;
        }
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
            std::process::exit(exit_status::FAILURE);
        }
        return;
    }
    println!("{}", tally.write_summary(total));
    if tally.refused > 0 {
        std::process::exit(tally.refusal_status());
    }
    if tally.write_failed > 0 {
        exit_status::exit_cant_create();
    }
}

#[cfg(test)]
#[path = "migrate_test.rs"]
mod tests;
