//! Built-in migration catalog, selection modes, options, and result types for `faber migrate`.

use radix_diagnostics::{
    DiagnosticId, Edition, MIGRATION_DEPRECATED_SPELLINGS, MIGRATION_DIAGNOSTIC_FIXES,
    MIGRATION_INT_TO_SIGNED, MIGRATION_NORMA_TO_FABER, MIGRATION_NORMALIZE_KERNEL_HEADS,
    MIGRATION_RADIX_TO_FABER, MIGRATION_RETIRED_GLYPHS, MigrationId, TextEdit,
};

use crate::locale::LocalePack;

/// Execution tier of a registered migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MigrationTier {
    /// Span-based `TextEdit` rewrite (minimal byte-preserving diff).
    TextEdit,
    /// HIR-backed structural re-emission gated by `reemit_faber` semantic preservation.
    HirNormalize,
}

impl MigrationTier {
    /// Canonical lowercase CLI label for `--list` output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TextEdit => "text-edit",
            Self::HirNormalize => "hir-normalize",
        }
    }
}

/// Read-only per-section context supplied to a custom Tier-1 [`MigrationPassFn`].
pub struct MigrationSectionContext<'a> {
    /// Raw UTF-8 text of one Faber code section (`body` or `+++ faber test`), 0-based offsets.
    pub source: &'a str,
    /// Resolved reader locale pack, if any.
    pub locale_pack: Option<&'a LocalePack>,
    /// Active source edition before migration.
    pub edition: Edition,
}

/// Custom Tier-1 AST/token-span migration pass returning section-local [`TextEdit`]s.
pub type MigrationPassFn = fn(&MigrationSectionContext<'_>) -> Result<Vec<TextEdit>, String>;

/// Static registry entry describing one named `faber migrate` pass.
pub struct MigrationEntry {
    /// Stable lowercase kebab-case identifier (`faber migrate --id <id>`).
    pub id: MigrationId,
    /// Execution tier (`TextEdit` vs `HirNormalize`).
    pub tier: MigrationTier,
    /// Edition transition requiring this migration, or `None` for edition-independent cleanups.
    pub target_edition: Option<Edition>,
    /// Concise human-readable description printed by `faber migrate --list`.
    pub summary: &'static str,
    /// Diagnostic IDs whose `MachineApplicable` fixes this pass harvests; empty slice with
    /// `id == MIGRATION_DIAGNOSTIC_FIXES` harvests all `MachineApplicable` diagnostic fixes.
    pub diagnostic_ids: &'static [DiagnosticId],
    /// Optional custom AST/token-span Tier-1 pass invoked on each Faber section.
    pub custom_pass: Option<MigrationPassFn>,
}

const RADIX_TO_FABER_DIAGNOSTICS: &[DiagnosticId] = &[DiagnosticId::RadixAnnotationDeprecated];

const DEPRECATED_SPELLING_DIAGNOSTICS: &[DiagnosticId] = &[DiagnosticId::LocaleSpellingDeprecated];

const RETIRED_GLYPH_DIAGNOSTICS: &[DiagnosticId] = &[
    DiagnosticId::DotGlyphRetired,
    DiagnosticId::ExtremaGlyphRetired,
    DiagnosticId::TransposeGlyphRetired,
    DiagnosticId::NeqGlyphRetired,
    DiagnosticId::OrderingGlyphRetired,
];

const INT_TO_SIGNED_DIAGNOSTICS: &[DiagnosticId] = &[DiagnosticId::IntTypeSpellingRetired];

/// Built-in migrations available through `faber migrate`.
pub const REGISTERED_MIGRATIONS: &[MigrationEntry] = &[
    MigrationEntry {
        id: MIGRATION_NORMA_TO_FABER,
        tier: MigrationTier::TextEdit,
        target_edition: None,
        summary: "Rewrite stdlib import paths from norma: to faber:",
        diagnostic_ids: &[],
        custom_pass: Some(super::norma_to_faber::rewrite),
    },
    MigrationEntry {
        id: MIGRATION_DIAGNOSTIC_FIXES,
        tier: MigrationTier::TextEdit,
        target_edition: None,
        summary: "Apply all machine-applicable diagnostic fixes (glyphs, spellings, intrinsics, annotations)",
        diagnostic_ids: &[],
        custom_pass: None,
    },
    MigrationEntry {
        id: MIGRATION_RADIX_TO_FABER,
        tier: MigrationTier::TextEdit,
        target_edition: Some(Edition::Hyginus),
        summary: "Rewrite deprecated `@ radix` annotation heads to `@ faber`",
        diagnostic_ids: RADIX_TO_FABER_DIAGNOSTICS,
        custom_pass: None,
    },
    MigrationEntry {
        id: MIGRATION_DEPRECATED_SPELLINGS,
        tier: MigrationTier::TextEdit,
        target_edition: None,
        summary: "Rewrite deprecated locale keyword, type, intrinsic, and member spellings",
        diagnostic_ids: DEPRECATED_SPELLING_DIAGNOSTICS,
        custom_pass: None,
    },
    MigrationEntry {
        id: MIGRATION_RETIRED_GLYPHS,
        tier: MigrationTier::TextEdit,
        target_edition: Some(Edition::Hyginus),
        summary: "Rewrite deprecated and retired operator glyphs to canonical Unicode glyphs",
        diagnostic_ids: RETIRED_GLYPH_DIAGNOSTICS,
        custom_pass: None,
    },
    MigrationEntry {
        id: MIGRATION_NORMALIZE_KERNEL_HEADS,
        tier: MigrationTier::HirNormalize,
        target_edition: Some(Edition::Hyginus),
        summary: "Normalize legacy `@ kernel fn` heads to the `kernel` declaration head",
        diagnostic_ids: &[],
        custom_pass: None,
    },
    MigrationEntry {
        id: MIGRATION_INT_TO_SIGNED,
        tier: MigrationTier::TextEdit,
        target_edition: None,
        summary: "Rewrite retired `int`/`numerus` integer type spellings to `signed`/`signatus`",
        diagnostic_ids: INT_TO_SIGNED_DIAGNOSTICS,
        custom_pass: None,
    },
];

/// Return all registered built-in migrations in deterministic display order.
#[must_use]
pub const fn registered_migrations() -> &'static [MigrationEntry] {
    REGISTERED_MIGRATIONS
}

/// Look up a registered migration by its kebab-case identifier string.
#[must_use]
pub fn lookup_migration(id: &str) -> Option<&'static MigrationEntry> {
    REGISTERED_MIGRATIONS
        .iter()
        .find(|entry| entry.id.as_str() == id)
}

/// Return all migrations required to reach `target` edition.
#[must_use]
pub fn migrations_for_edition(target: Edition) -> Vec<&'static MigrationEntry> {
    REGISTERED_MIGRATIONS
        .iter()
        .filter(|entry| {
            entry
                .target_edition
                .is_some_and(|ed| ed.ordinal() <= target.ordinal())
        })
        .collect()
}

/// Which migrations to execute in one [`super::migrate_source`] invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MigrationSelection {
    /// Default mode: apply all `MachineApplicable` Tier-1 diagnostic fixes without reformatting.
    AllTextEdits,
    /// Run one explicitly named migration (`--id <migration>`).
    Single(MigrationId),
    /// Run all Tier-1 and Tier-2 migrations required to reach `Edition` (`--to-edition <name>`).
    ToEdition(Edition),
}

/// Configuration for [`super::migrate_source`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MigrateOptions {
    /// Which migration set to run.
    pub selection: MigrationSelection,
    /// Maximum Tier-1 fixed-point iterations before refusing non-convergence.
    pub max_passes: usize,
}

impl Default for MigrateOptions {
    fn default() -> Self {
        Self {
            selection: MigrationSelection::AllTextEdits,
            max_passes: 4,
        }
    }
}

/// Verified outcome of migrating one UTF-8 source document in memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrateResult {
    /// Rewritten full document text (identical to input when no drift occurred).
    pub source: String,
    /// Number of span edits / HIR normalizations applied.
    pub edits_applied: usize,
    /// Ordered, deduplicated list of migrations that modified this document.
    pub applied_migrations: Vec<MigrationId>,
}

pub(super) fn resolve_selected_migrations(
    selection: MigrationSelection,
) -> Result<Vec<&'static MigrationEntry>, String> {
    match selection {
        MigrationSelection::AllTextEdits => Ok(vec![
            lookup_migration(MIGRATION_DIAGNOSTIC_FIXES.as_str())
                .ok_or_else(|| "built-in diagnostic-fixes migration missing".to_owned())?,
        ]),
        MigrationSelection::Single(id) => {
            let entry = lookup_migration(id.as_str())
                .ok_or_else(|| format!("unknown migration '{}'", id.as_str()))?;
            Ok(vec![entry])
        }
        MigrationSelection::ToEdition(target) => {
            let mut entries = vec![
                lookup_migration(MIGRATION_DIAGNOSTIC_FIXES.as_str())
                    .ok_or_else(|| "built-in diagnostic-fixes migration missing".to_owned())?,
            ];
            for entry in migrations_for_edition(target) {
                if !entries.iter().any(|existing| existing.id == entry.id) {
                    entries.push(entry);
                }
            }
            Ok(entries)
        }
    }
}
