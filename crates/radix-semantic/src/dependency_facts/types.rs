//! Data model for owner-indexed direct dependency facts.
//!
//! These types are intentionally target-neutral, deterministically ordered, and
//! structured so downstream passes (type/layout demand, method/closure/conversion
//! resolution, route indexing, reload validation, and cross-module closure) can
//! add rows, edges, or incompleteness reasons without changing table keys.

use super::routes::RouteEvidence;
use super::table::{IntrinsicCallFact, NestedCallableMetadata, OpenCallableSet};
use super::type_refs::{TypeDemandRole, TypeDependencyFact};
use crate::analyzed_application::PackageImportIdentities;
use crate::file_interface::InterfaceLibraryIdentity;
use crate::qualified_identity::{QualifiedDeclKind, QualifiedIdentity};
use radix_hir::{DefId, LibraryIdentity, LibraryProvider};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Canonical identity of the module that owns a declaration or target.
///
/// Pairing every [`DependencyTarget`] with its owning module keeps two modules
/// distinguishable even when their local numeric [`DefId`]s collide.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DependencyModuleKey {
    /// The analyzed unit itself when no package or library identity was supplied.
    LocalUnit,
    /// A user-code package module identified by product name and normalized segments.
    Package {
        /// Package or product name.
        product: String,
        /// Canonical module path segments (empty denotes the package root).
        module_path: Vec<String>,
    },
    /// A library module identified by provider tag, optional package, and module path.
    Library {
        /// Provider tag (`builtin:<name>` or `package`).
        provider: String,
        /// Package name for package providers; `None` for built-in providers.
        package: Option<String>,
        /// Ordered provider-relative module path segments.
        module_path: Vec<String>,
    },
    /// A raw import specifier or re-export module identity string.
    Specifier(String),
}

impl DependencyModuleKey {
    /// Build a module key from [`LibraryIdentity`] provenance.
    #[must_use]
    pub fn from_library_identity(identity: &LibraryIdentity) -> Self {
        let (provider, package) = match &identity.provider {
            LibraryProvider::Builtin(name) => (format!("builtin:{name}"), None),
            LibraryProvider::Package(name) => ("package".to_owned(), Some(name.clone())),
        };
        Self::Library {
            provider,
            package,
            module_path: identity.module_path.clone(),
        }
    }

    /// Build a module key from a [`QualifiedIdentity`].
    #[must_use]
    pub fn from_qualified_identity(identity: &QualifiedIdentity) -> Self {
        Self::Library {
            provider: identity.provider.clone(),
            package: identity.package.clone(),
            module_path: identity.module_path.clone(),
        }
    }

    /// Build a module key from an [`InterfaceLibraryIdentity`].
    #[must_use]
    pub fn from_interface_identity(identity: &InterfaceLibraryIdentity) -> Self {
        Self::Library {
            provider: identity.provider.clone(),
            package: identity.package.clone(),
            module_path: identity.module_path.clone(),
        }
    }

    /// Build a module key for the analyzed unit from package metadata.
    #[must_use]
    pub fn from_package_unit(identities: &PackageImportIdentities) -> Self {
        Self::Package {
            product: identities.product.clone(),
            module_path: identities.module_segments.clone(),
        }
    }

    /// Human-readable display key for diagnostics and member key composition.
    ///
    /// Structural equality and ordering always compare every field; do not treat
    /// this string alone as an injective encoding for arbitrary unescaped text.
    #[must_use]
    pub fn display_key(&self) -> String {
        match self {
            Self::LocalUnit => "local".to_owned(),
            Self::Package {
                product,
                module_path,
            } => {
                let mut key = format!("package::{product}");
                for segment in module_path {
                    key.push_str("::");
                    key.push_str(segment);
                }
                key
            }
            Self::Library {
                provider,
                package,
                module_path,
            } => {
                let mut key = provider.clone();
                if let Some(pkg) = package {
                    key.push_str("::");
                    key.push_str(pkg);
                }
                for segment in module_path {
                    key.push_str("::");
                    key.push_str(segment);
                }
                key
            }
            Self::Specifier(spec) => format!("spec::{spec}"),
        }
    }
}

/// Distinct owner to which direct dependency edges are attributed.
///
/// Functions, struct methods, constant initializers, module entry, and nested
/// callables each have separate keys so edges never migrate between owners.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DependencyOwner {
    /// Top-level function declaration.
    Function(DefId),
    /// Method declared on a nominal type.
    Method {
        /// Enclosing nominal type definition ID.
        owner_type: DefId,
        /// Method definition ID.
        method: DefId,
    },
    /// Top-level constant declaration initializer.
    Constant(DefId),
    /// Synthetic module entry body.
    Entry,
    /// Nested callable (e.g., closure) identified under its enclosing owner.
    ///
    /// Provided so downstream collectors can represent closure owners directly
    /// without redesigning the table key.
    NestedCallable {
        /// Enclosing owner that lexically contains the nested callable.
        parent: Box<DependencyOwner>,
        /// Zero-based structural ordinal within `parent`.
        ordinal: u32,
    },
    /// Type, interface, alias, schema, or space declaration header/fields/defaults.
    Declaration(DefId),
}

impl DependencyOwner {
    const fn rank(&self) -> u8 {
        match self {
            Self::Function(_) => 0,
            Self::Method { .. } => 1,
            Self::Constant(_) => 2,
            Self::Entry => 3,
            Self::NestedCallable { .. } => 4,
            Self::Declaration(_) => 5,
        }
    }
}

impl Ord for DependencyOwner {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Function(a), Self::Function(b))
            | (Self::Constant(a), Self::Constant(b))
            | (Self::Declaration(a), Self::Declaration(b)) => a.0.cmp(&b.0),
            (
                Self::Method {
                    owner_type: a_owner,
                    method: a_method,
                },
                Self::Method {
                    owner_type: b_owner,
                    method: b_method,
                },
            ) => a_owner
                .0
                .cmp(&b_owner.0)
                .then_with(|| a_method.0.cmp(&b_method.0)),
            (Self::Entry, Self::Entry) => Ordering::Equal,
            (
                Self::NestedCallable {
                    parent: a_parent,
                    ordinal: a_ord,
                },
                Self::NestedCallable {
                    parent: b_parent,
                    ordinal: b_ord,
                },
            ) => a_parent.cmp(b_parent).then_with(|| a_ord.cmp(b_ord)),
            _ => self.rank().cmp(&other.rank()),
        }
    }
}

impl PartialOrd for DependencyOwner {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Demand phase distinguishing compile-time evaluation from runtime demand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DependencyPhase {
    /// Required during compile-time evaluation, constant folding, or sizing.
    CompileTime,
    /// Required by executable body or initializer code at runtime.
    Runtime,
}

/// Reason a direct dependency edge was recorded under an owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DependencyEdgeKind {
    /// Direct resolved value/path reference.
    ValueRef,
    /// Direct call to a resolved callee (including inside handled regions).
    DirectCall,
    /// Reference to an imported binding or imported namespace member.
    ImportedMemberUse,
    /// Reference to a module-level constant.
    ConstantRef,
    /// Reference to an enum or union variant in an expression or pattern.
    VariantRef,
    /// Explicit struct literal construction.
    StructConstruct,
    /// Registered conversion-route function selected by typecheck.
    ConversionCall,
    /// Compile-time type signature, alias, bound, or explicit type-argument reference.
    TypeRef,
    /// Runtime storage, aggregate layout, or field-default type demand.
    TypeLayout,
    /// Runtime type check, tag test, or dynamic type metadata demand.
    TypeMetadata,
    /// Implicit `sink` method call lowered from `SinkInto`.
    ImplicitSinkCall,
    /// Construction of a nested closure value (environment creation without invocation).
    ClosureConstruct,
    /// Invocation of a known nested closure owner.
    ClosureInvoke,
}

/// Target identity carried by one dependency edge.
///
/// Retains the owning module key, optional local binding ID, and optional
/// portable identity so colliding local [`DefId`]s across modules never merge.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DependencyTarget {
    /// Canonical identity of the module owning this target.
    pub module: DependencyModuleKey,
    /// Local binding ID in the analyzed module, when one exists.
    pub local_def: Option<DefId>,
    /// Portable qualified display key or canonical member key, when available.
    pub portable_key: Option<String>,
    /// Declaration kind label from qualified provenance, when known.
    pub decl_kind: Option<String>,
    /// Canonical exported member name for import/member targets, when known.
    pub member_name: Option<String>,
    /// Originating namespace import binding ID for namespace member edges.
    ///
    /// Keeps two aliased namespace imports of the same module distinct even
    /// when `module` and `portable_key` match.
    pub namespace_binding: Option<DefId>,
}

impl Ord for DependencyTarget {
    fn cmp(&self, other: &Self) -> Ordering {
        self.module
            .cmp(&other.module)
            .then_with(|| self.portable_key.cmp(&other.portable_key))
            .then_with(|| self.member_name.cmp(&other.member_name))
            .then_with(|| self.decl_kind.cmp(&other.decl_kind))
            .then_with(|| {
                self.local_def
                    .map(|d| d.0)
                    .cmp(&other.local_def.map(|d| d.0))
            })
            .then_with(|| {
                self.namespace_binding
                    .map(|d| d.0)
                    .cmp(&other.namespace_binding.map(|d| d.0))
            })
    }
}

impl PartialOrd for DependencyTarget {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Human-readable label for a [`QualifiedDeclKind`].
#[must_use]
pub(crate) const fn decl_kind_label(kind: QualifiedDeclKind) -> &'static str {
    match kind {
        QualifiedDeclKind::Function => "function",
        QualifiedDeclKind::TypeAlias => "type_alias",
        QualifiedDeclKind::Struct => "struct",
        QualifiedDeclKind::Enum => "enum",
        QualifiedDeclKind::Interface => "interface",
        QualifiedDeclKind::Const => "const",
        QualifiedDeclKind::AnnotationContract => "annotation_contract",
    }
}

/// One deduplicated direct dependency edge owned by a [`DependencyOwner`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DependencyEdge {
    /// Target referenced by the owner.
    pub target: DependencyTarget,
    /// Classification of the dependency.
    pub kind: DependencyEdgeKind,
    /// Compile-time vs runtime demand phase.
    pub phase: DependencyPhase,
}

/// Occurrence provenance merged across duplicate sightings of one edge.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DependencyEdgeProvenance {
    /// Seen at least once outside failure-containment boundaries.
    pub outside_handled_region: bool,
    /// Seen at least once inside a failure-containment boundary.
    pub inside_handled_region: bool,
}

impl DependencyEdgeProvenance {
    /// Merge one observation into this provenance record.
    pub fn record(&mut self, in_handled_region: bool) {
        if in_handled_region {
            self.inside_handled_region = true;
        } else {
            self.outside_handled_region = true;
        }
    }
}

/// Structured reason an owner's dependency evidence is incomplete.
///
/// Any owner carrying at least one reason must fail closed against pruning.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum IncompleteEvidenceReason {
    /// Call callee was not a directly resolved path or namespace member.
    IndirectCall,
    /// Method call receiver or method target could not be resolved directly.
    UnresolvedMethodCall,
    /// Dynamic, invalid, or unclassified route target whose destination family is unknown.
    DynamicRoute,
    /// Statically known route whose opener or operand shape could not be fully analyzed
    /// (for example a non-array transport opener, spread/infer/error operand, or missing slot).
    UnresolvedRouteOperand,
    /// Imported member reference lacked module/import identity metadata.
    UnresolvedImportMember,
    /// Expression or declaration form skipped or deferred to a later collector.
    SkippedForm(String),
    /// Nested callable body was walked inline rather than resolved separately.
    UnanalyzedNestedCallable,
    /// Missing type metadata prevented full inspection.
    MissingTypeMetadata,
}

/// Completeness status for an owner's recorded dependency row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvidenceStatus {
    /// All aspects covered by the collector were inspected completely.
    Complete,
    /// At least one construct could not be fully resolved; do not prune.
    Incomplete(BTreeSet<IncompleteEvidenceReason>),
}

impl Default for EvidenceStatus {
    fn default() -> Self {
        Self::Complete
    }
}

/// Per-owner direct dependency row.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnerDependencyRow {
    /// Completeness status for this row.
    pub status: EvidenceStatus,
    /// Deduplicated, deterministically ordered direct edges with provenance.
    pub edges: BTreeMap<DependencyEdge, DependencyEdgeProvenance>,
    /// Local `DefId::0` values of namespace import bindings used by this owner,
    /// including uses routed through re-exports or aliased imports of one module.
    pub used_namespace_bindings: BTreeSet<u32>,
    /// Deduplicated direct route evidence with handled-region provenance.
    pub routes: BTreeMap<RouteEvidence, DependencyEdgeProvenance>,
    /// Deduplicated type-dependency facts preserving role granularity.
    pub type_demands: BTreeSet<TypeDependencyFact>,
    /// Open or partially resolved call sites owned by this body.
    pub open_callables: BTreeSet<OpenCallableSet>,
    /// Resolved built-in receiver intrinsics (separate from user method edges).
    pub intrinsic_calls: BTreeSet<IntrinsicCallFact>,
    /// Metadata present when this row belongs to a `DependencyOwner::NestedCallable`.
    pub nested_callable: Option<NestedCallableMetadata>,
    /// Declared functions/methods referenced as values (address-taken / callback),
    /// kept distinct from `DirectCall` and preserving F01 `ValueRef` edge counts.
    pub callable_values: BTreeMap<DependencyTarget, DependencyEdgeProvenance>,
}

impl OwnerDependencyRow {
    /// Construct an empty row marked [`EvidenceStatus::Complete`].
    #[must_use]
    pub fn complete_empty() -> Self {
        Self {
            status: EvidenceStatus::Complete,
            edges: BTreeMap::new(),
            used_namespace_bindings: BTreeSet::new(),
            routes: BTreeMap::new(),
            type_demands: BTreeSet::new(),
            open_callables: BTreeSet::new(),
            intrinsic_calls: BTreeSet::new(),
            nested_callable: None,
            callable_values: BTreeMap::new(),
        }
    }

    /// Record an address-taken / callback callable value reference.
    pub fn record_callable_value(&mut self, target: DependencyTarget, in_handled_region: bool) {
        self.callable_values
            .entry(target)
            .or_default()
            .record(in_handled_region);
    }

    /// Record one edge observation, deduplicating by `(target, kind, phase)`.
    pub fn insert_edge(&mut self, edge: DependencyEdge, in_handled_region: bool) {
        self.edges
            .entry(edge)
            .or_default()
            .record(in_handled_region);
    }

    /// Record one route evidence observation with handled-region provenance.
    pub fn insert_route(&mut self, evidence: RouteEvidence, in_handled_region: bool) {
        self.routes
            .entry(evidence)
            .or_default()
            .record(in_handled_region);
    }

    /// Record one type-dependency fact, deduplicating by `(target, role, phase)`.
    pub fn insert_type_demand(&mut self, fact: TypeDependencyFact) {
        self.type_demands.insert(fact);
    }

    /// Record a use through a specific namespace import binding.
    pub fn record_namespace_binding_use(&mut self, ns_def: DefId) {
        self.used_namespace_bindings.insert(ns_def.0);
    }

    /// Whether this owner used members through the given namespace import binding.
    #[must_use]
    pub fn uses_namespace_binding(&self, ns_def: DefId) -> bool {
        self.used_namespace_bindings.contains(&ns_def.0)
    }

    /// Mark this row incomplete with a structured reason.
    pub fn mark_incomplete(&mut self, reason: IncompleteEvidenceReason) {
        match &mut self.status {
            EvidenceStatus::Complete => {
                let mut reasons = BTreeSet::new();
                reasons.insert(reason);
                self.status = EvidenceStatus::Incomplete(reasons);
            }
            EvidenceStatus::Incomplete(reasons) => {
                reasons.insert(reason);
            }
        }
    }

    /// Whether all analyzed aspects completed without uncertainty.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self.status, EvidenceStatus::Complete)
    }

    /// Whether this row is verified empty (`Complete` with zero edges, binding uses,
    /// routes, type demands, open calls, intrinsic calls, or address-taken callable values).
    #[must_use]
    pub fn is_verified_empty(&self) -> bool {
        self.is_complete()
            && self.edges.is_empty()
            && self.used_namespace_bindings.is_empty()
            && self.routes.is_empty()
            && self.type_demands.is_empty()
            && self.open_callables.is_empty()
            && self.intrinsic_calls.is_empty()
            && self.callable_values.is_empty()
    }

    /// Iterate recorded route evidence in deterministic sorted order.
    pub fn iter_routes(&self) -> impl Iterator<Item = (&RouteEvidence, DependencyEdgeProvenance)> {
        self.routes.iter().map(|(evidence, prov)| (evidence, *prov))
    }

    /// Iterate recorded type-dependency facts in deterministic sorted order.
    pub fn iter_type_demands(&self) -> impl Iterator<Item = &TypeDependencyFact> {
        self.type_demands.iter()
    }

    /// Iterate only type-dependency facts matching `role`.
    pub fn type_demands_with_role(
        &self,
        role: TypeDemandRole,
    ) -> impl Iterator<Item = &TypeDependencyFact> {
        self.type_demands.iter().filter(move |f| f.role == role)
    }

    /// Iterate recorded edges in deterministic sorted order.
    pub fn iter_edges(&self) -> impl Iterator<Item = (&DependencyEdge, DependencyEdgeProvenance)> {
        self.edges.iter().map(|(edge, prov)| (edge, *prov))
    }

    /// Iterate only edges matching `kind`.
    pub fn edges_of_kind(
        &self,
        kind: DependencyEdgeKind,
    ) -> impl Iterator<Item = (&DependencyEdge, DependencyEdgeProvenance)> {
        self.iter_edges().filter(move |(edge, _)| edge.kind == kind)
    }

    /// Iterate only edges matching `phase`.
    pub fn edges_of_phase(
        &self,
        phase: DependencyPhase,
    ) -> impl Iterator<Item = (&DependencyEdge, DependencyEdgeProvenance)> {
        self.iter_edges()
            .filter(move |(edge, _)| edge.phase == phase)
    }
}
