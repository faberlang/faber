//! HIR nodes, visitors, and neutral fact carriers (foundation crate).
//!
//! This crate owns the high-level intermediate representation as data: the
//! node definitions (in the private `nodes` module, re-exported at the crate
//! root), the traversal walkers in [`visit`], the structural enumerators in
//! [`tails`], and the side-table carriers that semantic analysis fills and
//! backends read ([`capture`], [`failable`], [`tensor_edge_policy`]). No
//! compiler phase lives here: AST-to-HIR lowering and typechecking are
//! `radix-semantic`, module sequencing is `radix-module`, and HIR-to-MIR
//! lowering is `radix-mir-lower`.
//!
//! Boundary and effects: the crate constructs and traverses data. It reads
//! no files, launches no tools, mutates no shared state, and emits no
//! diagnostics; the analyses here are pure walks that return facts, and an
//! absent fact is an empty table, never an error.
//!
//! Identity invariants: `DefId`, `HirId`, `TypeId`, and `Symbol` values are
//! references into the definition, type, and interner arenas of the module
//! that produced them. Facts keyed by those IDs are meaningful only beside
//! the matching arenas; they are not portable across independently analyzed
//! units.
//!
//! Navigation: `radix-module` re-exports this crate's nodes under its `hir`
//! module — which the `radix` facade forwards as `radix::hir` — beside
//! `radix-semantic`'s lowering entry points, so the established `hir::*`
//! public paths keep one spelling.

pub mod capture;
pub mod comparable_keys;
pub mod failable;
/// Shared list-to-tensor admission facts.
pub mod list_tensor;
/// Conservative proof for closure-backed finite mapping points.
pub mod mapping_closure;
mod nodes;
#[cfg(test)]
mod nodes_test;
mod presentation;
#[cfg(test)]
mod presentation_proof_test;
#[cfg(test)]
mod presentation_test;
/// Runtime shape obligations and proven index accesses.
pub mod shape_obligations;
pub mod tails;
pub mod tensor_edge_policy;
mod unavailable;
pub mod visit;
pub mod word_policy;
pub mod word_route;

use handroll::{FxHashMap, FxHashSet};
/// The HIR node model: modules, items, statements, expressions, patterns,
/// and library import registries. The module is private; this re-export makes
/// the crate root the node namespace.
pub use nodes::*;
/// The serializable presentation sidecar, trivia anchors, and surface-syntax
/// witnesses. Re-exported at the crate root beside the node vocabulary.
pub use presentation::*;
/// Kernel permission tier carried by HIR annotations, defined in
/// `radix-syntax` and re-exported because device and codegen consumers read
/// it from annotated nodes (`HirAnnotation::kernel_tier` in the node model).
pub use radix_syntax::KernelTier;
/// Semantic definition and type identities, defined in `radix-types` and
/// re-exported so the historical `hir::DefId` and `hir::TypeId` paths keep
/// resolving for consumers of this crate.
pub use radix_types::{DefId, TypeId};
/// Resolved tensor edge-policy facts and the analyzed sidecar that carries
/// them; see [`tensor_edge_policy`] for the producer and consumers.
pub use tensor_edge_policy::{
    ResolvedTensorEdgePolicy, TensorEdgePolicyProviderImpl, TensorEdgePolicyRequirement,
    TensorEdgePolicyTable, TensorShiftContext,
};
pub use word_policy::{WordPolicySlot, module_word_policy_params, word_policy_params};
pub use word_route::{WordDivisionPolicy, WordRouteFact, word_route_for_binary};

/// Resolved `ordo` order rows for enum ordering comparisons.
///
/// The ordering operators `≺ ≻ ≼ ≽` order two values of one `ordo` by their
/// declared discriminants, not by declaration position. Typecheck resolves
/// each member's discriminant — an explicit value, otherwise the preceding
/// member's value plus one starting at zero — and records one row per member
/// keyed by the comparison's left-operand `HirId`. Consumers lower the same
/// decision from these rows (MIR lowering compares the integer
/// discriminants), so every backend agrees without re-deriving the order.
///
/// The rows travel inside [`TensorEdgePolicyTable`] (its `ordo_order`
/// field), the analyzed sidecar threaded from typecheck through MIR lowering
/// and analyzed-artifact round trips. An empty table is valid: it means no
/// `ordo` comparison was admitted for this unit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OrdoOrderTable {
    /// Ordered `(variant, declared discriminant)` rows per comparison site:
    /// one row per `ordo` member in declaration order, keyed by the left
    /// operand's `HirId`. An absent key means that comparison was not
    /// admitted as an `ordo` ordering.
    pub comparisons: FxHashMap<HirId, Vec<(DefId, i64)>>,
}

/// Function facts installed by the module dispatch layer into HIR backends.
///
/// Every non-Rust HIR backend consumes the same semantic fact surface at the
/// code-generation boundary: shared dispatch converts the analyzed
/// function-fact table (owned by `radix-semantic`) into this neutral carrier
/// once, and each leaf backend's `set_failable_facts` installs it, so no leaf
/// depends on the semantic crate and none invents a nominally different
/// wrapper for the same table. The values are copies of the analyzed rows,
/// keyed by this module's definition IDs.
///
/// The default value is the empty carrier, not a claim that nothing is
/// failable: an uninstalled table carries no facts, and a consumer that
/// needs the real sets must receive the installed one.
#[derive(Default, Clone)]
pub struct FailableFacts {
    /// Definitions whose return carries an alternate exit: a declared `⇥`
    /// channel, an unsuppressed throw, a transitively failable callee, or a
    /// direct host materialization. The set arrives already transitive —
    /// propagation happened in analysis, not in this carrier.
    pub failable: FxHashSet<DefId>,
    /// Declared alternate-exit type per definition. A key is present only
    /// for definitions that declared `⇥ E`; an absent key means no declared
    /// channel, not that the function is non-failable.
    pub err_tys: FxHashMap<DefId, TypeId>,
    /// Definitions whose analyzed row declares async posture or requires an
    /// await.
    pub async_defs: FxHashSet<DefId>,
}
