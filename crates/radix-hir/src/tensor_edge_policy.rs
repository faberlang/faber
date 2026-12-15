//! Analyzed tensor edge-policy dispatch and shifted-view provenance.
//!
//! `radix-semantic` typechecking produces these facts for `disloco` and `limes`;
//! HIR emitters, kernel analyses, and `radix-mir-lower` consume them alongside the
//! same HIR and type arena. Policy selection and callback validation live in
//! semantic analysis; runtime remapping and callback execution live downstream.
//!
//! `HirId` keys name nodes in that HIR, `DefId` values name resolved definitions,
//! and `TypeId`/`IndexId` values require its matching `radix_types::TypeTable`.
//! These are not portable identities. Rewrites or module linking must preserve
//! or remap the table with the tree and arenas. Shift provenance distinguishes
//! an unresolved edge view from an ordinary tensor of optional elements.
//!
//! These public data carriers do not enforce validity, emit diagnostics, or
//! perform I/O. Empty/default tables mean no recorded facts, not successful
//! analysis or an implicit policy. Missing dispatch facts are refused by MIR
//! lowering, and deferred selectors still require specialization. Enum ordering
//! rows share this analyzed sidecar but do not describe tensor policies.

use crate::{DefId, HirId};
use handroll::{FxHashMap, FxHashSet};
use radix_types::{BuiltinTensorEdgePolicy, IndexId, TypeId};

/// Statically selected dispatch for one shifted tensor view's `limes` call.
///
/// Semantic checking constructs a builtin selector, checks custom callback
/// signatures against the site's element type and rank, or retains a bounded
/// generic policy parameter. Construction of this enum alone proves none of
/// those checks; consumers require the accompanying analyzed HIR and arenas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedTensorEdgePolicy {
    /// Compiler-owned selector for clamp, reflection, or wrapping behavior.
    ///
    /// The payload is a policy identity, not a user callback definition.
    Builtin(BuiltinTensorEdgePolicy),
    /// Checked ordinary methods on a nominal policy class with no instance fields.
    ///
    /// Applied class arguments are checked by the producer; the definition IDs
    /// here identify the class and methods rather than a runtime policy object.
    Custom {
        /// Definition of the policy class that owns the checked callbacks.
        policy_def: DefId,
        /// Required coordinate-remapping method, checked for the site's element type and rank.
        remap: DefId,
        /// Optional element-transform method with the same coordinate type as `remap`.
        ///
        /// `None` means no transform callback is supplied, not unresolved lookup.
        transform: Option<DefId>,
    },
    /// Generic selector whose concrete dispatch must be resolved at specialization.
    ///
    /// `policy_type` is the formal policy parameter's identity in the matching
    /// type arena. It is not a fallback builtin or a concrete provider; MIR
    /// specialization requires a unique checked provider for the substituted
    /// policy type, element type, and rank.
    Deferred { policy_type: radix_types::TypeId },
}

/// Original shape and displacement expression retained for an unresolved shifted view.
///
/// This records where the shift came from, including through local bindings;
/// it does not contain evaluated offsets. Kernel analyses use the original
/// shape and expression to reason about edge callbacks at a later `limes` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorShiftContext {
    /// Shape before the shift, in the matching type table's index-expression arena.
    ///
    /// The handle describes extents symbolically where necessary; it is neither
    /// a rank nor a runtime tensor allocation.
    pub source_shape: IndexId,
    /// Identity of the exact offset-list expression passed to `disloco` in this HIR.
    ///
    /// Consumers must retain access to that expression; the ID is not its value.
    pub shift_expression: HirId,
}

/// Provider obligation carried by a generic function and its generic forwarders.
///
/// Semantic checking substitutes call-site type arguments while forwarding
/// these rows, then validates concrete providers at instantiation sites. The
/// policy type, element type, and rank together distinguish obligations; no
/// runtime extents or callback implementations are stored in this row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorEdgePolicyRequirement {
    /// Formal or concrete policy identity in the matching type arena.
    pub policy_type: TypeId,
    /// Tensor element type before the shift's optional layer, in that same arena.
    pub element_type: TypeId,
    /// Statically known number of tensor dimensions, not their extents.
    ///
    /// Zero denotes an empty dimension tuple; it is not an unknown-rank sentinel.
    pub rank: usize,
}

/// Checked provider dispatch available to downstream emission and MIR specialization.
///
/// The producer records builtin or validated custom dispatch and deduplicates
/// equal rows. MIR specialization matches the policy type, element type, and
/// rank, requiring a unique match. A provider row is not proof that a particular
/// target can emit or execute its callbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorEdgePolicyProviderImpl {
    /// Concrete policy identity in the matching type arena, including applied arguments.
    pub policy_type: TypeId,
    /// Element type accepted by the checked provider methods, in that same arena.
    pub element_type: TypeId,
    /// Statically known dimension count; zero is an empty shape, not unknown rank.
    pub rank: usize,
    /// Builtin or checked custom dispatch for this policy/element/rank combination.
    ///
    /// Semantic production does not put deferred selectors in the concrete
    /// catalog. MIR specialization refuses a matching row that remains deferred.
    pub policy: ResolvedTensorEdgePolicy,
}

/// Per-call dispatch, shifted-view provenance, and forwarded provider obligations.
///
/// Semantic analysis owns population; this crate owns the neutral carrier so
/// consumers need not repeat policy resolution. A shifted marker alone is not
/// enough for `limes`: typechecking also requires its source provenance. A
/// checked `limes` site records both dispatch and context without removing the
/// source view's marker, since other expressions may still refer to that view.
///
/// All keys belong to the accompanying HIR and semantic identities. Public
/// mutation is unchecked, and partial analysis can leave partial facts. Absence
/// means no fact was recorded, not permission to infer dispatch from names or
/// optional-element types. Empty collections are valid when no such facts occur.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TensorEdgePolicyTable {
    /// Dispatch keyed by the outer `limes` call expression's `HirId`, not its receiver.
    ///
    /// A row may remain deferred in a generic body. A missing row is not a default
    /// policy; MIR lowering reports missing semantic resolution when it needs one.
    pub calls: FxHashMap<HirId, ResolvedTensorEdgePolicy>,
    /// Expressions recorded as carrying unresolved shifted tensor views.
    ///
    /// Markers propagate through recorded local bindings to their path uses, so
    /// a tensor with optional elements is not mistaken for an edge view by type alone.
    pub shifted_expressions: FxHashSet<HirId>,
    /// Original shift context keyed by the expression carrying the shifted view.
    ///
    /// Keys can name later path uses as well as the original shift call. A
    /// shifted marker without a context is insufficient for `limes` admission.
    pub shifted_view_expressions: FxHashMap<HirId, TensorShiftContext>,
    /// Local definitions recorded as carrying unresolved shifted views during checking.
    ///
    /// Initializers and assignments propagate this mark; assigning an unshifted
    /// value to a local clears its mark. This is not a runtime binding-state map.
    pub shifted_bindings: FxHashSet<DefId>,
    /// Original shift context propagated to local definitions alongside their markers.
    ///
    /// Later path expressions copy this context. An assignment of an unshifted
    /// value clears the binding's context along with its marker.
    pub shifted_view_bindings: FxHashMap<DefId, TensorShiftContext>,
    /// Pre-shift shape and exact offset-expression identity keyed by checked `limes` calls.
    ///
    /// This relates the resolution site to its source shift even when a local
    /// binding separates them. It is not keyed by the `disloco` call itself.
    pub limes_contexts: FxHashMap<HirId, TensorShiftContext>,
    /// Provider obligations keyed by the generic function or method definition.
    ///
    /// Semantic production deduplicates equal rows and forwards obligations
    /// through generic callers. Multiple policy/element/rank combinations are
    /// valid; absent keys or empty rows carry no recorded obligations. Row order
    /// is not a dispatch priority.
    pub function_requirements: FxHashMap<DefId, Vec<TensorEdgePolicyRequirement>>,
    /// Concrete checked providers collected from direct calls and generic instantiations.
    ///
    /// Equal rows are deduplicated by the producer, not by this carrier. The
    /// vector is a catalog, not an ordered fallback list; empty means no providers
    /// were recorded, not that every deferred call can be specialized.
    pub provider_impls: Vec<TensorEdgePolicyProviderImpl>,
    /// Resolved `ordo` variant/discriminant rows for enum ordering comparisons.
    ///
    /// Comparison keys are the left operand's `HirId`, unlike `calls` above.
    /// These independent ordering facts travel through the same analyzed boundary
    /// to MIR lowering; a missing entry is not an ordering decision.
    pub ordo_order: crate::OrdoOrderTable,
    /// Word-origin division/remainder policy keyed by the enclosing binary expression ID.
    ///
    /// Semantic checking records this after both operands are typed. The width and policy remain
    /// available even if range-based result typing erases the modular-word result type.
    pub word_routes: FxHashMap<HirId, crate::word_route::WordRouteFact>,
}
