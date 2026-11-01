//! Portable declaration names and their mapping to analysis-local definitions.
//!
//! `LibraryRegistry` provenance supplies provider, package, module path, and original
//! export spelling. This module copies those strings into target-neutral identities;
//! it neither resolves imports nor checks export visibility. `DefId` keys belong to
//! the registry's analysis, not to a portable identity or another module's arena.
//!
//! `build_qualified_identities` feeds the analyzed application carrier and the
//! resolved-use index in `resolved_use`. Missing provenance produces no entry, not
//! a diagnostic. Construction is in memory only, with no file or process effects.
//! Reverse lookups use display strings rather than full structural identities;
//! callers must account for the collision and replacement rules on the table. Strings are
//! copied verbatim: no path normalization, source authentication, or version/content identity
//! is established. Locally declared definitions without library provenance have no automatic
//! row; consumers such as `resolved_use` keep using their local IDs.

use handroll::FxHashMap;
use radix_hir::{DefId, LibraryIdentity, LibraryItemKind, LibraryProvider, LibraryRegistry};
use radix_lexer::Interner;
use std::collections::BTreeMap;

/// Semantic category of the declaration named by a portable identity.
///
/// This participates in structural identity equality, but not in its display key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QualifiedDeclKind {
    /// A callable declaration exported by its provider.
    Function,
    /// An exported type alias, distinct from a nominal type declaration.
    TypeAlias,
    /// A nominal record or class declaration.
    Struct,
    /// A nominal enum declaration, not an individual variant.
    Enum,
    /// An interface declaration; also the category used for namespace bindings.
    Interface,
    /// An exported constant value.
    Const,
    /// An annotation contract identified independently of its local binding.
    AnnotationContract,
}

/// Preserve the library declaration category without inferring an annotation-contract role.
///
/// `LibraryItemKind` has no annotation-contract category; that qualified kind is available
/// only to callers constructing an identity explicitly.
impl From<LibraryItemKind> for QualifiedDeclKind {
    fn from(kind: LibraryItemKind) -> Self {
        match kind {
            LibraryItemKind::Function => Self::Function,
            LibraryItemKind::TypeAlias => Self::TypeAlias,
            LibraryItemKind::Struct => Self::Struct,
            LibraryItemKind::Enum => Self::Enum,
            LibraryItemKind::Interface => Self::Interface,
            LibraryItemKind::Const => Self::Const,
        }
    }
}

/// Target-neutral portable identity for one export or import binding.
///
/// No `DefId` field is carried. Library item aliases retain the provider's export
/// name; namespace fallbacks are described on `build_qualified_identities`.
/// Fields are owned strings, so the value needs no interner to travel between
/// analyses. Public fields are not validated here; producers must supply a
/// coherent provenance tuple. This names a declaration by provenance and spelling, not a
/// particular revision of its implementation, so equality alone is not a cache-validity proof.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct QualifiedIdentity {
    /// Provider tag: constructed as `builtin:<name>` or `package` for libraries.
    pub provider: String,
    /// Package name for a package provider; `None` for a built-in provider.
    pub package: Option<String>,
    /// Ordered provider-relative module segments; empty means no module prefix.
    pub module_path: Vec<String>,
    /// Original exported declaration name, not the consumer's local alias.
    pub export_name: String,
    /// Declaration category; omitted from the human-readable display key.
    pub kind: QualifiedDeclKind,
}

impl QualifiedIdentity {
    /// Copy library provenance and attach the caller's original export name and kind.
    ///
    /// Built-in providers encode their name in `provider` and have no package;
    /// package providers use the `package` tag and retain their package name.
    /// Neither the export spelling nor its membership in the library is checked. Empty strings
    /// and module segments are preserved, including an empty package name as `Some("")`.
    pub fn from_library_identity(
        identity: &LibraryIdentity,
        export_name: impl Into<String>,
        kind: QualifiedDeclKind,
    ) -> Self {
        let (provider, package) = match &identity.provider {
            LibraryProvider::Builtin(name) => (format!("builtin:{name}"), None),
            LibraryProvider::Package(name) => ("package".to_owned(), Some(name.clone())),
        };
        Self {
            provider,
            package,
            module_path: identity.module_path.clone(),
            export_name: export_name.into(),
            kind,
        }
    }

    /// Join provider, optional package, module segments, and export with `::`.
    ///
    /// No interner is required. The kind is omitted and segments are not escaped,
    /// so this is a readable lookup key, not an injective encoding of the full
    /// identity. Distinct kinds or strings containing `::` can share a key. Empty segments
    /// are also retained; callers must not treat this output as a normalized filesystem path.
    #[must_use]
    pub fn display_key(&self) -> String {
        let mut parts = Vec::new();
        parts.push(self.provider.clone());
        if let Some(package) = &self.package {
            parts.push(package.clone());
        }
        parts.extend(self.module_path.iter().cloned());
        parts.push(self.export_name.clone());
        parts.join("::")
    }
}

/// Side table mapping analysis-local definitions to portable identities.
///
/// Forward entries are keyed by `DefId`; reverse entries by `display_key()`.
/// Several locals may share an identity, but reverse lookup retains only the
/// last insertion for a key. This is not a bijection or a uniqueness validator. The default
/// table is empty; cloning copies both maps, including any stale reverse entries from rebinding.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QualifiedIdentityTable {
    // Keep full identities for consumers that need more than a printable name.
    by_local_def: FxHashMap<DefId, QualifiedIdentity>,
    // A key can name several aliases; only the last inserted local is retained.
    by_identity: BTreeMap<String, DefId>,
}

impl QualifiedIdentityTable {
    /// Create an empty table with neither forward nor reverse entries.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record an identity for a definition from this table's analysis.
    ///
    /// Replaces the forward entry for `local_def` and the reverse entry for the
    /// new display key without reporting collisions. If the local previously
    /// had a different key, its old reverse entry is not removed. Callers needing
    /// coherent reverse lookup should not rebind a local to a different key.
    pub fn insert(&mut self, local_def: DefId, identity: QualifiedIdentity) {
        let key = identity.display_key();
        self.by_identity.insert(key, local_def);
        self.by_local_def.insert(local_def, identity);
    }

    /// Borrow a local definition's identity, or `None` if it has no forward entry.
    #[must_use]
    pub fn get(&self, local_def: DefId) -> Option<&QualifiedIdentity> {
        self.by_local_def.get(&local_def)
    }

    /// Return the last local inserted for an exact display key, or `None` if absent.
    ///
    /// The result belongs to this analysis. It is not necessarily the only alias
    /// of the identity, nor proof that its current forward entry still has this key.
    #[must_use]
    pub fn local_for_key(&self, key: &str) -> Option<DefId> {
        self.by_identity.get(key).copied()
    }

    /// Borrow all forward entries in unspecified hash-map order.
    ///
    /// Each local appears once; equal portable identities may appear repeatedly.
    pub fn iter(&self) -> impl Iterator<Item = (DefId, &QualifiedIdentity)> {
        self.by_local_def.iter().map(|(def, id)| (*def, id))
    }

    /// Number of forward entries, not the number of distinct display keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.by_local_def.len()
    }

    /// Whether no local definitions have forward entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_local_def.is_empty()
    }
}

/// Build a table from one analysis's library items and namespace bindings.
///
/// Items use their provider's exported name and declaration kind. A binding
/// without an item entry uses its last module segment, or `binding-<DefId>`
/// when the path is empty, and is categorized as an interface. That fallback
/// includes a local ID and is not a stable cross-analysis name.
///
/// Items take precedence over bindings with the same local definition. Reverse
/// key collisions follow `insert`; the source maps do not establish a stable
/// winner order. Empty registries yield empty tables. `_interner` is unused:
/// all names come from provenance, not local symbol spellings. The registry map keys supply
/// the local IDs; redundant IDs inside the item/binding records are not cross-checked.
/// Registry export filters and re-export maps are not consulted, so a row does not establish
/// that another module is permitted to import the declaration.
#[must_use]
pub fn build_qualified_identities(
    libraries: &LibraryRegistry,
    _interner: &Interner,
) -> QualifiedIdentityTable {
    let mut table = QualifiedIdentityTable::new();

    for (def_id, item) in &libraries.items {
        let identity = QualifiedIdentity::from_library_identity(
            &item.identity,
            item.exported_name.clone(),
            item.kind.clone().into(),
        );
        table.insert(*def_id, identity);
    }

    for (def_id, binding) in &libraries.bindings {
        // Namespace bindings have no item export name. Keep the module's final
        // segment when available; the ID-based fallback only distinguishes locals.
        let export_name = binding
            .identity
            .module_path
            .last()
            .cloned()
            .unwrap_or_else(|| format!("binding-{}", def_id.0));
        let identity = QualifiedIdentity::from_library_identity(
            &binding.identity,
            export_name,
            QualifiedDeclKind::Interface,
        );
        if table.get(*def_id).is_none() {
            table.insert(*def_id, identity);
        }
    }

    table
}
