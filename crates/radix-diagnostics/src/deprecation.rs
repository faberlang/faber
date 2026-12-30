//! Diagnostic warning groups and deprecation lifecycle metadata.
//!
//! Group membership and deprecation schedules live as static metadata on
//! [`crate::DiagnosticEntry`] rather than being encoded in diagnostic code
//! prefixes or numeric ranges. Every deprecated construct owns one registered
//! flat `[EWI]nnnn` code in [`crate::DIAGNOSTIC_CODES`].
//!
//! Per the Faber deprecation severity policy, soft deprecations default to
//! [`Severity::Info`] (`DeprecationOutcome::Info`) until promoted by
//! `--deny-deprecated` or explicit policy overrides; once the active [`Edition`]
//! reaches [`DeprecationSpec::retired`], the diagnostic becomes an unsuppressible
//! [`Severity::Error`] (`DeprecationOutcome::Error`).

use std::fmt;
use std::ops::{BitAnd, BitOr};

use crate::{DiagnosticEntry, DiagnosticId, Edition, Severity};

/// Bitset of named diagnostic policy groups attached to a [`crate::DiagnosticEntry`].
///
/// Group membership controls bulk policy operations (for example `--warn`, `--deny`,
/// `--allow`, `faber.toml [diagnostics]`, and `@ faber allow/warn/deny(...)`).
/// Groups are strictly registry metadata and never change a diagnostic's flat code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct DiagnosticGroups(u8);

impl DiagnosticGroups {
    /// Wildcard bit carried by [`Self::ALL`] to include ungrouped non-error diagnostics.
    const ALL_WILDCARD_BIT: u8 = 1 << 4;

    /// Empty group set (belongs to no named group).
    pub const NONE: Self = Self(0);

    /// Diagnostics for deprecated syntax, glyphs, spellings, intrinsics, APIs, or CLI/manifest keys.
    pub const DEPRECATED: Self = Self(1 << 0);

    /// Diagnostics warning about constructs that become hard errors in a future edition.
    pub const FUTURE_INCOMPAT: Self = Self(1 << 1);

    /// Performance diagnostics (superseding standalone `PERFORMANCE_WARNINGS` lists).
    pub const PERF: Self = Self(1 << 2);

    /// Stylistic and readability lints.
    pub const STYLE: Self = Self(1 << 3);

    /// Wildcard group (`"all"`): every named group plus all ungrouped warning and info diagnostics.
    pub const ALL: Self = Self(
        Self::DEPRECATED.0
            | Self::FUTURE_INCOMPAT.0
            | Self::PERF.0
            | Self::STYLE.0
            | Self::ALL_WILDCARD_BIT,
    );

    /// Canonical lowercase CLI/config group spellings recognized by [`Self::parse_group`].
    pub const ALL_GROUP_NAMES: &'static [&'static str] =
        &["deprecated", "future-incompat", "perf", "style", "all"];

    /// Return the raw underlying bitmask.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Return whether this set contains zero group flags.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Return the bitwise union of `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Return whether every flag in `other` is set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Return whether at least one flag in `other` is set in `self`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Return whether `entry` matches this group selector.
    ///
    /// [`Self::ALL`] matches every non-error diagnostic (including ungrouped warnings and
    /// informational advisories) as well as any explicitly grouped entry. Other selectors match
    /// entries whose [`DiagnosticEntry::groups`] intersect `self`.
    #[must_use]
    pub const fn matches_entry(self, entry: &DiagnosticEntry) -> bool {
        if (self.0 & Self::ALL_WILDCARD_BIT) != 0 && !matches!(entry.severity, Severity::Error) {
            return true;
        }
        entry.groups.intersects(self)
    }

    /// Parse a canonical lowercase group name (`"deprecated"`, `"future-incompat"`,
    /// `"perf"`, `"style"`, or `"all"`).
    #[must_use]
    pub fn parse_group(name: &str) -> Option<Self> {
        match name {
            "deprecated" => Some(Self::DEPRECATED),
            "future-incompat" => Some(Self::FUTURE_INCOMPAT),
            "perf" => Some(Self::PERF),
            "style" => Some(Self::STYLE),
            "all" => Some(Self::ALL),
            _ => None,
        }
    }
}

impl BitOr for DiagnosticGroups {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitAnd for DiagnosticGroups {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Compiler surface category of a deprecated construct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeprecationCategory {
    /// Deprecated grammar form or statement/expression syntax.
    Syntax,
    /// Deprecated Unicode operator or punctuation glyph.
    Glyph,
    /// Deprecated locale keyword, type, or intrinsic spelling.
    Spelling,
    /// Deprecated semantic or runtime behavior.
    Behavior,
    /// Deprecated compiler-owned intrinsic.
    Intrinsic,
    /// Deprecated standard library or declaration-level API.
    Api,
    /// Deprecated `faber.toml` manifest key or CLI flag/option.
    ManifestCli,
}

/// Stable identifier linking a [`DeprecationSpec`] to a `faber migrate --id <id>` pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MigrationId(pub &'static str);

/// Apply all `MachineApplicable` `DiagnosticFix` edits emitted by frontend/semantic analysis.
pub const MIGRATION_DIAGNOSTIC_FIXES: MigrationId = MigrationId("diagnostic-fixes");

/// Rewrite deprecated `@ radix` annotation heads to `@ faber`.
pub const MIGRATION_RADIX_TO_FABER: MigrationId = MigrationId("radix-to-faber");

/// Rewrite deprecated locale keyword, type, intrinsic, and member spellings to canonical surfaces.
pub const MIGRATION_DEPRECATED_SPELLINGS: MigrationId = MigrationId("deprecated-spellings");

/// Rewrite deprecated and retired operator glyphs to their canonical Unicode glyphs.
pub const MIGRATION_RETIRED_GLYPHS: MigrationId = MigrationId("retired-glyphs");

/// Rewrite retired `int`/`numerus` integer type spellings to `signed`/`signatus`.
pub const MIGRATION_INT_TO_SIGNED: MigrationId = MigrationId("int-to-signed");

/// Opt-in rewrite of stdlib import provider spelling.
pub const MIGRATION_NORMA_TO_FABER: MigrationId = MigrationId("norma-to-faber");

/// Tier-2 HIR normalizer rewriting legacy `@ kernel fn` heads to the `kernel` keyword head.
pub const MIGRATION_NORMALIZE_KERNEL_HEADS: MigrationId = MigrationId("normalize-kernel-heads");

impl MigrationId {
    /// Return the underlying lowercase kebab-case migration identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for MigrationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Effective diagnostic emission outcome for a [`DeprecationSpec`] in a given [`Edition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeprecationOutcome {
    /// Soft deprecation: emitted at [`Severity::Info`] by default and suppressible/promotable via
    /// `--deny-deprecated`, `--allow`/`--warn`/`--deny`, `faber.toml`, or `@ faber`.
    Info,
    /// Hard retirement (`edition >= retired`): emitted as an unsuppressible [`Severity::Error`].
    Error,
}

impl DeprecationOutcome {
    /// Return the default [`Severity`] for this deprecation outcome.
    #[must_use]
    pub const fn default_severity(self) -> Severity {
        match self {
            Self::Info => Severity::Info,
            Self::Error => Severity::Error,
        }
    }

    /// Return whether policy controls (`--allow`, `@ faber allow(...)`) may suppress this outcome.
    #[must_use]
    pub const fn is_suppressible(self) -> bool {
        matches!(self, Self::Info)
    }
}

/// Four-stage lifecycle state of a construct in a given [`Edition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeprecationLifecycle {
    /// Construct is active (not deprecated).
    Active,
    /// Construct is soft-deprecated (`edition < retired`, or `retired` is `None`).
    Deprecated,
    /// Construct is retired (`edition >= retired` and `edition < purged` / `purged` is `None`).
    Retired,
    /// Tombstone window has elapsed (`edition >= purged`): recognizer must be removed and the
    /// code moved to [`crate::RETIRED_DIAGNOSTIC_CODES`].
    Purged,
}

/// Declarative deprecation and retirement schedule anchored to a [`crate::DiagnosticEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeprecationSpec {
    /// Registered flat `[EWI]nnnn` diagnostic code owned by this deprecation.
    pub diagnostic: DiagnosticId,
    /// Compiler surface category of the deprecated construct.
    pub category: DeprecationCategory,
    /// Release version when deprecation began (for example `"1.28"` or `"2.1"`).
    pub since: &'static str,
    /// Edition at which the deprecation becomes an unsuppressible [`Severity::Error`], or `None`
    /// for indefinite soft deprecation.
    pub retired: Option<Edition>,
    /// Edition at which the recognizer must be deleted and the code moved to
    /// [`crate::RETIRED_DIAGNOSTIC_CODES`], or `None` if no purge window is scheduled yet.
    pub purged: Option<Edition>,
    /// Optional automated migration pass identifier (`faber migrate --id ...`).
    pub migration: Option<MigrationId>,
}

impl DeprecationSpec {
    /// Compute the emission outcome (`Info` vs unsuppressible `Error`) for `edition`.
    #[must_use]
    pub const fn outcome(&self, edition: Edition) -> DeprecationOutcome {
        match self.retired {
            Some(retired) if edition.ordinal() >= retired.ordinal() => DeprecationOutcome::Error,
            _ => DeprecationOutcome::Info,
        }
    }

    /// Compute the lifecycle stage (`Deprecated`, `Retired`, or `Purged`) for `edition`.
    #[must_use]
    pub const fn lifecycle(&self, edition: Edition) -> DeprecationLifecycle {
        if let Some(purged) = self.purged
            && edition.ordinal() >= purged.ordinal()
        {
            return DeprecationLifecycle::Purged;
        }
        if let Some(retired) = self.retired
            && edition.ordinal() >= retired.ordinal()
        {
            return DeprecationLifecycle::Retired;
        }
        DeprecationLifecycle::Deprecated
    }

    /// Return whether `latest` has reached or passed [`Self::purged`] (the sunset ratchet trigger).
    #[must_use]
    pub const fn is_purged_due(&self, latest: Edition) -> bool {
        matches!(self.purged, Some(purged) if latest.ordinal() >= purged.ordinal())
    }
}

/// Pure helper mapping `(spec, edition)` to [`DeprecationOutcome`].
#[must_use]
pub const fn deprecation_outcome(spec: &DeprecationSpec, edition: Edition) -> DeprecationOutcome {
    spec.outcome(edition)
}

/// Pure helper mapping `(Option<&DeprecationSpec>, edition)` across all four lifecycle states
/// (`Active`, `Deprecated`, `Retired`, `Purged`).
#[must_use]
pub const fn deprecation_lifecycle(
    spec: Option<&DeprecationSpec>,
    edition: Edition,
) -> DeprecationLifecycle {
    match spec {
        None => DeprecationLifecycle::Active,
        Some(spec) => spec.lifecycle(edition),
    }
}
