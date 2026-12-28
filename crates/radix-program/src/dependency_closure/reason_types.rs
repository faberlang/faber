//! Predecessor reason and translation-provenance types for closure queries.

use radix_semantic::dependency_facts::{
    DependencyEdgeKind, DependencyModuleKey, DependencyPhase, TypeDemandRole,
};

use super::types::{ClosureNode, ClosureOwnerKey};
use super::uncertainty_types::UncertaintySource;
use crate::analyze::ModuleId;

/// One hop along a transitive import or re-export chain.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReexportHop {
    /// Module containing the import or re-export binding.
    pub from_module: ModuleId,
    /// Local binding or namespace alias used in `from_module`.
    pub binding: String,
    /// Target module resolved by this hop.
    pub to_module: ModuleId,
}

/// Provenance explaining how a local or cross-module reference was translated.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TranslationProvenance {
    /// Intra-module direct reference (same module).
    Local,
    /// Cross-module reference resolved through a namespace import alias.
    AliasImport {
        /// Local alias spelling in the referencing module.
        alias: String,
        /// Resolved target module.
        target_module: ModuleId,
        /// Exported member name in the target module.
        exported_name: String,
    },
    /// Cross-module reference resolved through a selective import binding.
    SelectiveImport {
        /// Optional local alias spelling in the referencing module.
        local_alias: Option<String>,
        /// Exported member name in the target module.
        exported_name: String,
        /// Resolved target module.
        target_module: ModuleId,
    },
    /// Cross-module reference resolved through one or more re-export hops.
    ReexportChain {
        /// Ordered hops from referencing module to defining module.
        hops: Vec<ReexportHop>,
        /// Exported member name in the defining module.
        exported_name: String,
    },
    /// Method call resolved onto a concrete nominal type method.
    MethodDispatch {
        /// Defining type name when known.
        receiver_type: String,
        /// Method name.
        method_name: String,
    },
    /// Nested closure created or invoked under its enclosing owner.
    NestedClosure {
        /// Zero-based closure ordinal within its parent owner.
        ordinal: u32,
    },
    /// Implicit callback discovered via side-table metadata.
    ImplicitCallback {
        /// Role label (`"remap"`, `"transform"`, etc.).
        role: String,
    },
    /// Target pointing outside analyzed package tables.
    External {
        /// External or missing module key.
        target_module: DependencyModuleKey,
        /// Optional member or alias hint.
        binding: Option<String>,
    },
}

/// Single predecessor edge step explaining why a [`ClosureNode`] is reachable.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReachabilityReason {
    /// Directly seeded as a query root.
    Root {
        /// The selected root.
        root: super::types::ClosureRoot,
        /// Short human-readable label.
        detail: String,
    },
    /// Reached through a direct dependency edge on `from`.
    Edge {
        /// Predecessor owner.
        from: ClosureOwnerKey,
        /// Edge kind (`DirectCall`, `ConstantRef`, `TypeRef`, etc.).
        edge_kind: DependencyEdgeKind,
        /// Phase propagated along this edge.
        phase: DependencyPhase,
        /// Cross-module translation provenance (including alias / re-export hops).
        translation: TranslationProvenance,
        /// Whether observed inside a failure-containment region.
        inside_handled_region: bool,
    },
    /// Reached through a typed demand fact (`TypeSignature`, `CompileTimeType`, etc.).
    TypeDemand {
        /// Predecessor owner.
        from: ClosureOwnerKey,
        /// Type demand role.
        role: TypeDemandRole,
        /// Compile-time vs runtime phase.
        phase: DependencyPhase,
        /// Cross-module translation provenance.
        translation: TranslationProvenance,
    },
    /// Reached through an address-taken / callback callable value reference.
    CallableValue {
        /// Predecessor owner.
        from: ClosureOwnerKey,
        /// Cross-module translation provenance.
        translation: TranslationProvenance,
        /// Whether observed inside a failure-containment region.
        inside_handled_region: bool,
    },
    /// Reached as a finite candidate of an open callable call site.
    OpenCallableCandidate {
        /// Predecessor owner.
        from: ClosureOwnerKey,
        /// Open callable classification label.
        kind: String,
        /// Cross-module translation provenance.
        translation: TranslationProvenance,
        /// Whether observed inside a failure-containment region.
        inside_handled_region: bool,
    },
    /// Route or leaf-service demand emitted by a reachable owner.
    RouteDemand {
        /// Predecessor owner.
        from: ClosureOwnerKey,
        /// Canonical route string.
        route: String,
        /// Leaf service family, when recognized.
        leaf_family: Option<String>,
        /// Classification label (`"builtin"`, `"static_lookup"`, `"scoped_external"`, etc.).
        kind: String,
        /// Whether observed inside a failure-containment region.
        inside_handled_region: bool,
    },
    /// Module marked reachable because it owns a reachable node.
    ModuleMembership {
        /// Reachable owner residing in this module.
        owner: ClosureOwnerKey,
    },
    /// Conservatively retained because evidence was incomplete or absent.
    FailClosedUncertainty {
        /// Source of the uncertainty.
        source: UncertaintySource,
        /// Explanation of why the node was conservatively retained.
        detail: String,
    },
}

impl ReachabilityReason {
    /// Return the predecessor node in the closure graph, or `None` for a root.
    #[must_use]
    pub fn predecessor(&self) -> Option<ClosureNode> {
        match self {
            Self::Root { .. } => None,
            Self::Edge { from, .. }
            | Self::TypeDemand { from, .. }
            | Self::CallableValue { from, .. }
            | Self::OpenCallableCandidate { from, .. }
            | Self::RouteDemand { from, .. } => Some(ClosureNode::Owner(from.clone())),
            Self::ModuleMembership { owner } => Some(ClosureNode::Owner(owner.clone())),
            Self::FailClosedUncertainty { source, .. } => match source {
                UncertaintySource::Owner(owner) => Some(ClosureNode::Owner(owner.clone())),
                UncertaintySource::Module(module) => Some(ClosureNode::Module(module.clone())),
                UncertaintySource::ExternalModule(key) => Some(ClosureNode::ExternalTarget {
                    module: key.clone(),
                    symbol: None,
                }),
            },
        }
    }
}
