//! Unified two-tier source migration engine (`faber migrate`).
//!
//! Replaces one-off CLI codemod subcommands and per-feature `--normalize-*` booleans with one
//! composable, multi-section-aware migration harness:
//!
//! - **Tier 1 (`MigrationTier::TextEdit`, default):** Minimal byte-preserving diffs assembled from
//!   `MachineApplicable` `DiagnosticFix` edits emitted by frontend/semantic analysis plus any
//!   registered custom AST/token-span [`MigrationPassFn`] passes. Preserves `#!` shebangs,
//!   `+++ toml` frontmatter, `+++ faber test` sections, stream fixtures, comments, and formatting.
//! - **Tier 2 (`MigrationTier::HirNormalize`):** HIR-backed structural normalizers keyed by
//!   `MigrationId` (such as `normalize-kernel-heads`) consumed by `FaberCodegen` and gated by
//!   `reemit_faber`'s semantic-preservation revalidation across both program and `+++ faber test`
//!   sections.
//!
//! Sibling modules own each concern separately:
//! - [`registry`]: migration catalog, selection, options, and result carriers
//! - [`splice`]: multi-section splitting, non-overlapping byte-span splicing, and sibling test
//!   self-import contract assembly
//! - [`tier1`]: analysis-driven `MachineApplicable` fix harvesting and custom span passes
//! - [`tier2`]: HIR-backed structural normalizers across program and test sections
//! - [`verify`]: post-rewrite re-lex, re-parse, target-edition semantic verification (for both
//!   program and `+++ faber test` sections), and fixed-point confirmation

mod norma_to_faber;
mod registry;
mod splice;
mod tier1;
mod tier2;
mod verify;

use std::collections::BTreeSet;

use radix_diagnostics::MigrationId;

use crate::driver::{Session, split_frontmatter};

pub use registry::{
    MigrateOptions, MigrateResult, MigrationEntry, MigrationPassFn, MigrationSectionContext,
    MigrationSelection, MigrationTier, REGISTERED_MIGRATIONS, lookup_migration,
    migrations_for_edition, registered_migrations,
};
pub use splice::splice_text_edits;

/// Run the selected migrations over one complete UTF-8 `.fab` document in memory.
///
/// The document may contain a `#!` shebang, `+++ toml` frontmatter, a program body, a
/// `+++ faber test` section, and trailing/interleaved stream fixture sections. Refused documents
/// return `Err(reason)` without modifying any files on disk.
///
/// # Errors
/// Returns an error string when frontmatter is invalid, an unknown migration ID is requested,
/// edits overlap, Tier-2 HIR re-emission fails semantic-preservation revalidation, re-lex/re-parse
/// fails, `--to-edition` target verification fails (on either the program or `+++ faber test`
/// section), or edits fail to reach a fixed point.
pub fn migrate_source(
    session: &Session,
    name: &str,
    source: &str,
    options: MigrateOptions,
) -> Result<MigrateResult, String> {
    let selected = registry::resolve_selected_migrations(options.selection)?;
    let text_entries: Vec<&'static MigrationEntry> = selected
        .iter()
        .copied()
        .filter(|entry| entry.tier == MigrationTier::TextEdit)
        .collect();
    let hir_entries: Vec<&'static MigrationEntry> = selected
        .iter()
        .copied()
        .filter(|entry| entry.tier == MigrationTier::HirNormalize)
        .collect();

    // Validate frontmatter upfront before touching anything.
    split_frontmatter(source).map_err(|err| format!("invalid frontmatter: {err}"))?;

    let mut current = source.to_owned();
    let mut total_edits = 0usize;
    let mut applied_set: BTreeSet<MigrationId> = BTreeSet::new();
    let max_passes = options.max_passes.max(1);

    // Tier 1: Span-based TextEdit loop until fixed point (bounded by `max_passes`).
    if !text_entries.is_empty() {
        let mut converged = false;
        for _ in 0..max_passes {
            let (edits, triggered_ids) =
                tier1::collect_tier1_edits(session, name, &current, &text_entries)?;
            if edits.is_empty() {
                converged = true;
                break;
            }
            let (next_source, count) = splice::splice_text_edits(&current, &edits)?;
            if next_source == current {
                converged = true;
                break;
            }
            current = next_source;
            total_edits += count;
            applied_set.extend(triggered_ids);
        }
        if !converged {
            let (remaining, _) =
                tier1::collect_tier1_edits(session, name, &current, &text_entries)?;
            if !remaining.is_empty() {
                return Err(format!(
                    "migration did not reach a fixed point after {max_passes} pass(es) ({} edit(s) remaining)",
                    remaining.len()
                ));
            }
        }
    }

    // Tier 2: HIR-backed structural normalizers across both program body and `+++ faber test`.
    if !hir_entries.is_empty() {
        let (next_source, normalized_ids) =
            tier2::apply_tier2_normalizers(session, name, &current, &hir_entries)?;
        if next_source != current {
            current = next_source;
            total_edits += normalized_ids.len();
            applied_set.extend(normalized_ids);
        }
    }

    // Shared post-rewrite verification gate: re-lex, re-parse, (and re-check semantics under
    // target edition for `--to-edition`, covering both program and `+++ faber test` sections),
    // plus fixed-point confirmation.
    let verify_edition = match options.selection {
        MigrationSelection::ToEdition(target) => target,
        MigrationSelection::AllTextEdits | MigrationSelection::Single(_) => session.config.edition,
    };
    verify::verify_migrated_document(
        session,
        name,
        &current,
        verify_edition,
        matches!(options.selection, MigrationSelection::ToEdition(_)),
        &text_entries,
        &hir_entries,
    )?;

    Ok(MigrateResult {
        source: current,
        edits_applied: total_edits,
        applied_migrations: applied_set.into_iter().collect(),
    })
}

#[cfg(test)]
#[path = "migrate_test.rs"]
mod tests;
