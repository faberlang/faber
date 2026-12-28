//! Import declarations and the owner-indexed [`DependencyFactTable`].
//!
//! Keeping import declarations in [`DependencyFactTable::imports`] ensures an
//! unused import never becomes a dependency edge on any owner.

use super::types::{DependencyEdgeKind, DependencyModuleKey, DependencyOwner, OwnerDependencyRow};
use radix_hir::DefId;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// How an import declaration introduces names into a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ImportBindingKind {
    /// Whole-module namespace binding.
    Namespace,
    /// Selective member binding.
    Selective,
    /// Explicit re-export recorded in `LibraryRegistry::reexports`.
    Reexport,
}

/// Import declaration recorded separately from owner body dependencies.
///
/// Merely declaring an import creates an [`ImportDeclarationFact`] and never
/// creates a dependency edge on any owner.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImportDeclarationFact {
    /// Canonical identity of the source (or re-exported target) module.
    pub source_module: DependencyModuleKey,
    /// Raw import specifier or re-export module target string.
    pub specifier: String,
    /// Whether this declaration is a namespace, selective binding, or re-export.
    pub binding_kind: ImportBindingKind,
    /// Local binding ID introduced in the importing module, when present.
    pub local_def: Option<DefId>,
    /// Exported member name before local aliasing (or namespace name).
    pub exported_name: String,
    /// Local alias spelling when renamed.
    pub local_alias: Option<String>,
    /// Portable qualified display key when known.
    pub portable_key: Option<String>,
    /// Target word for target-native imports (`import python ...`).
    pub target_native: Option<String>,
}

impl Ord for ImportDeclarationFact {
    fn cmp(&self, other: &Self) -> Ordering {
        self.source_module
            .cmp(&other.source_module)
            .then_with(|| self.binding_kind.cmp(&other.binding_kind))
            .then_with(|| self.exported_name.cmp(&other.exported_name))
            .then_with(|| self.local_alias.cmp(&other.local_alias))
            .then_with(|| self.specifier.cmp(&other.specifier))
            .then_with(|| self.portable_key.cmp(&other.portable_key))
            .then_with(|| self.target_native.cmp(&other.target_native))
            .then_with(|| {
                self.local_def
                    .map(|d| d.0)
                    .cmp(&other.local_def.map(|d| d.0))
            })
    }
}

impl PartialOrd for ImportDeclarationFact {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Deterministic, owner-indexed direct dependency table for one analyzed unit.
///
/// Absent owner rows (`get(owner) == None`) represent missing evidence and must
/// not authorize pruning. Only present rows marked
/// [`super::types::EvidenceStatus::Complete`] with empty edge sets are verified
/// empty for the analyzed aspects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyFactTable {
    /// Canonical module identity of the analyzed unit itself.
    pub unit_module: DependencyModuleKey,
    /// Per-owner rows in deterministic [`DependencyOwner`] order.
    pub rows: BTreeMap<DependencyOwner, OwnerDependencyRow>,
    /// Import declarations kept strictly separate from owner uses.
    pub imports: BTreeSet<ImportDeclarationFact>,
}

impl DependencyFactTable {
    /// Construct an empty table for `unit_module`.
    #[must_use]
    pub fn new(unit_module: DependencyModuleKey) -> Self {
        Self {
            unit_module,
            rows: BTreeMap::new(),
            imports: BTreeSet::new(),
        }
    }

    /// Look up the dependency row for `owner`.
    ///
    /// `None` means no evidence exists for `owner` and MUST NOT be treated as
    /// verified empty.
    #[must_use]
    pub fn get(&self, owner: &DependencyOwner) -> Option<&OwnerDependencyRow> {
        self.rows.get(owner)
    }

    /// Return a mutable reference to an existing owner row, or `None` if absent.
    #[must_use]
    pub fn get_mut(&mut self, owner: &DependencyOwner) -> Option<&mut OwnerDependencyRow> {
        self.rows.get_mut(owner)
    }

    /// Ensure an owner row exists (initialized as `Complete` empty) and return it mutably.
    pub fn entry_row(&mut self, owner: DependencyOwner) -> &mut OwnerDependencyRow {
        self.rows
            .entry(owner)
            .or_insert_with(OwnerDependencyRow::complete_empty)
    }

    /// Iterate all owner rows in deterministic order.
    pub fn iter(&self) -> impl Iterator<Item = (&DependencyOwner, &OwnerDependencyRow)> {
        self.rows.iter()
    }

    /// Iterate all import declaration facts in deterministic order.
    pub fn imports(&self) -> impl Iterator<Item = &ImportDeclarationFact> {
        self.imports.iter()
    }

    /// Number of recorded owner rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether no owner rows and no import declarations exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.imports.is_empty()
    }

    /// Return `true` only when `owner` has a present row, `EvidenceStatus::Complete`,
    /// and zero recorded direct edges. Missing rows return `false`.
    #[must_use]
    pub fn is_verified_empty(&self, owner: &DependencyOwner) -> bool {
        self.rows
            .get(owner)
            .is_some_and(OwnerDependencyRow::is_verified_empty)
    }

    /// Return `true` only when `owner` has a present row marked `EvidenceStatus::Complete`.
    #[must_use]
    pub fn is_complete(&self, owner: &DependencyOwner) -> bool {
        self.rows
            .get(owner)
            .is_some_and(OwnerDependencyRow::is_complete)
    }

    /// Return declared imports that no owner references with an `ImportedMemberUse` edge.
    ///
    /// Read-only query: does not mutate or prune imports.
    #[must_use]
    pub fn unused_imports(&self) -> Vec<&ImportDeclarationFact> {
        self.imports
            .iter()
            .filter(|decl| !self.import_is_used(decl))
            .collect()
    }

    fn import_is_used(&self, decl: &ImportDeclarationFact) -> bool {
        self.rows.values().any(|row| match decl.binding_kind {
            ImportBindingKind::Namespace => decl.local_def.map_or_else(
                || {
                    row.edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
                        .any(|(edge, _)| edge.target.module == decl.source_module)
                },
                |ns_def| row.uses_namespace_binding(ns_def),
            ),
            ImportBindingKind::Selective => row
                .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
                .any(|(edge, _)| match decl.local_def {
                    Some(local_def) => edge.target.local_def == Some(local_def),
                    None => {
                        decl.portable_key.is_some() && edge.target.portable_key == decl.portable_key
                    }
                }),
            ImportBindingKind::Reexport => {
                let binding_matches = decl
                    .local_def
                    .is_none_or(|ns_def| row.uses_namespace_binding(ns_def));
                binding_matches
                    && row
                        .edges_of_kind(DependencyEdgeKind::ImportedMemberUse)
                        .any(|(edge, _)| {
                            edge.target.module == decl.source_module
                                && edge.target.member_name.as_deref() == Some(&decl.exported_name)
                        })
            }
        })
    }
}
