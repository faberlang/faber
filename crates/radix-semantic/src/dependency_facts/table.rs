//! Import declarations and the owner-indexed [`DependencyFactTable`].
//!
//! Keeping import declarations in [`DependencyFactTable::imports`] ensures an
//! unused import never becomes a dependency edge on any owner.

use super::routes::{HostContractFact, LocalHandlerDeclaration, RouteEvidence};
use super::types::{
    DependencyEdgeKind, DependencyEdgeProvenance, DependencyModuleKey, DependencyOwner,
    DependencyTarget, OwnerDependencyRow,
};
use radix_hir::DefId;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Structured classification of an open or partially resolved callable target.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpenCallableKind {
    /// Method dispatch through an interface receiver (`Type::Interface`).
    InterfaceDispatch {
        /// Definition ID of the interface type.
        interface_def: DefId,
        /// Requested method name.
        method_name: String,
    },
    /// Method dispatch through a union or intersection receiver type.
    AggregateReceiverDispatch {
        /// Receiver shape label (`"union"` or `"intersection"`).
        shape: String,
        /// Requested method name.
        method_name: String,
    },
    /// Method dispatch through an unsubstituted generic type parameter.
    TypeParamDispatch {
        /// Generic parameter spelling.
        param_name: String,
        /// Requested method name.
        method_name: String,
    },
    /// Method dispatch whose receiver type was missing, inferred, or unmatched.
    UnresolvedReceiverMethod {
        /// Requested method name.
        method_name: String,
    },
    /// Call through a local binding, parameter, or dynamic expression.
    DynamicFunctionValue {
        /// Local binding ID when the callee is a direct `Path(def_id)`.
        binding: Option<DefId>,
    },
    /// Implicit `SinkInto` whose sink receiver type or method could not be resolved.
    UnresolvedSinkMethod {
        /// Sink nominal `DefId`, when known.
        sink_type: Option<DefId>,
        /// Expected sinking method name (`radix_contract::SINKING_METHOD`).
        method_name: String,
    },
}

impl OpenCallableKind {
    fn sort_key(&self) -> (u8, Option<u32>, &str, &str) {
        match self {
            Self::InterfaceDispatch {
                interface_def,
                method_name,
            } => (0, Some(interface_def.0), method_name, ""),
            Self::AggregateReceiverDispatch { shape, method_name } => (1, None, shape, method_name),
            Self::TypeParamDispatch {
                param_name,
                method_name,
            } => (2, None, param_name, method_name),
            Self::UnresolvedReceiverMethod { method_name } => (3, None, method_name, ""),
            Self::DynamicFunctionValue { binding } => (4, binding.map(|d| d.0), "", ""),
            Self::UnresolvedSinkMethod {
                sink_type,
                method_name,
            } => (5, sink_type.map(|d| d.0), method_name, ""),
        }
    }
}

impl Ord for OpenCallableKind {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for OpenCallableKind {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Explicit record of a call site whose full target set remains open or uncertain.
///
/// Specifies which callable set remains open, why it cannot be closed, and any
/// finite candidate targets discovered from typed structure.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct OpenCallableSet {
    /// Kind of open callable dispatch.
    pub kind: OpenCallableKind,
    /// Human-readable reason the target set cannot be closed.
    pub reason: String,
    /// Finite candidate targets discovered from typed structure, when any.
    pub candidates: Vec<DependencyTarget>,
    /// Whether the call site appeared inside a failure-containment region.
    pub inside_handled_region: bool,
}

/// Metadata for a nested closure callable owner (`DependencyOwner::NestedCallable`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NestedCallableMetadata {
    /// Enclosing owner that constructs this nested callable.
    pub parent: DependencyOwner,
    /// Zero-based deterministic ordinal within `parent`.
    pub ordinal: u32,
    /// Enclosing local, parameter, or loop bindings captured by the closure environment,
    /// sorted by `DefId`. Excludes module-level items and closure-local binders.
    pub captured_bindings: Vec<DefId>,
    /// Whether the closure value escapes immediate invocation.
    pub escapes_immediate_call: bool,
}

/// Record of a resolved built-in receiver intrinsic call (not a user method edge).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct IntrinsicCallFact {
    /// Canonical intrinsic receiver family name.
    pub family: String,
    /// Canonical intrinsic method name.
    pub method_name: String,
}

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
    /// Declared local `answer` / `@ ad` route handlers kept separate from calls.
    pub local_handlers: BTreeSet<LocalHandlerDeclaration>,
    /// Declared host / external route contracts kept separate from calls.
    pub host_contracts: BTreeSet<HostContractFact>,
}

impl DependencyFactTable {
    /// Construct an empty table for `unit_module`.
    #[must_use]
    pub fn new(unit_module: DependencyModuleKey) -> Self {
        Self {
            unit_module,
            rows: BTreeMap::new(),
            imports: BTreeSet::new(),
            local_handlers: BTreeSet::new(),
            host_contracts: BTreeSet::new(),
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

    /// Whether no owner rows, imports, handlers, or host contracts exist.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
            && self.imports.is_empty()
            && self.local_handlers.is_empty()
            && self.host_contracts.is_empty()
    }

    /// Iterate all local route handler declarations in deterministic order.
    pub fn local_handlers(&self) -> impl Iterator<Item = &LocalHandlerDeclaration> {
        self.local_handlers.iter()
    }

    /// Iterate all host / external route contracts in deterministic order.
    pub fn host_contracts(&self) -> impl Iterator<Item = &HostContractFact> {
        self.host_contracts.iter()
    }

    /// Iterate local handler declarations matching a canonical or authored route string.
    pub fn handlers_for_route<'a>(
        &'a self,
        route: &'a str,
    ) -> impl Iterator<Item = &'a LocalHandlerDeclaration> + 'a {
        self.local_handlers
            .iter()
            .filter(move |decl| decl.route.canonical == route || decl.route.authored == route)
    }

    /// Iterate host contracts matching a canonical or authored route string.
    pub fn host_contracts_for_route<'a>(
        &'a self,
        route: &'a str,
    ) -> impl Iterator<Item = &'a HostContractFact> + 'a {
        self.host_contracts
            .iter()
            .filter(move |fact| fact.route.canonical == route || fact.route.authored == route)
    }

    /// Iterate all `(owner, evidence, provenance)` route entries in deterministic order.
    pub fn iter_routes(
        &self,
    ) -> impl Iterator<Item = (&DependencyOwner, &RouteEvidence, DependencyEdgeProvenance)> {
        self.rows
            .iter()
            .flat_map(|(owner, row)| row.iter_routes().map(move |(ev, prov)| (owner, ev, prov)))
    }

    /// Iterate recorded route evidence attributed directly to `owner`.
    pub fn routes_for_owner(
        &self,
        owner: &DependencyOwner,
    ) -> impl Iterator<Item = (&RouteEvidence, DependencyEdgeProvenance)> {
        self.rows
            .get(owner)
            .into_iter()
            .flat_map(OwnerDependencyRow::iter_routes)
    }

    /// Return `true` only when `owner` has a present row, `EvidenceStatus::Complete`,
    /// and zero recorded direct edges, namespace binding uses, routes, type demands,
    /// open calls, intrinsic calls, or callable values. Missing rows return `false`.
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

    /// Return declared imports that no owner references via an import-member or type-demand edge.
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
            ImportBindingKind::Selective => row.iter_edges().any(|(edge, _)| {
                is_member_or_type_edge(edge.kind)
                    && match decl.local_def {
                        Some(local_def) => edge.target.local_def == Some(local_def),
                        None => {
                            decl.portable_key.is_some()
                                && edge.target.portable_key == decl.portable_key
                        }
                    }
            }),
            ImportBindingKind::Reexport => {
                let binding_matches = decl
                    .local_def
                    .is_none_or(|ns_def| row.uses_namespace_binding(ns_def));
                binding_matches
                    && row.iter_edges().any(|(edge, _)| {
                        is_member_or_type_edge(edge.kind)
                            && edge.target.module == decl.source_module
                            && edge.target.member_name.as_deref() == Some(&decl.exported_name)
                    })
            }
        })
    }
}

const fn is_member_or_type_edge(kind: DependencyEdgeKind) -> bool {
    matches!(
        kind,
        DependencyEdgeKind::ImportedMemberUse
            | DependencyEdgeKind::TypeRef
            | DependencyEdgeKind::TypeLayout
            | DependencyEdgeKind::TypeMetadata
    )
}
