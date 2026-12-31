//! Shape equalities, generic size witnesses, bounds proofs, and exact host integer intervals
//! retained by typechecking.
//!
//! `passes::typecheck::index_infer` records equalities that cannot be discharged statically;
//! `passes::typecheck::flow_range_index` records accesses whose bounds are proven. This file
//! owns only the carriers, not inference, runtime checks, or diagnostic emission.
//!
//! Keep these tables with the HIR and `TypeTable` from the same analysis: HIR/definition keys
//! and index-arena references are local identities, not persistent source IDs. Runtime extent
//! provenance lives in the referenced index terms, allowing lowering to query already-evaluated
//! arguments or results rather than evaluate source expressions again. Equalities constrain
//! extents; size bindings supply generic values and can exist without any equality row. Bounds
//! proofs are a third, independent fact: they authorize omitting a check for one index access,
//! not omitting shape checks for the containing tensor.
//!
//! Missing equality/witness rows mean no retained obligation, not a general shape proof.
//! A missing bounds-proof row conservatively preserves the check. HIR rewrites must preserve
//! these identities and their evidence or rebuild the affected facts before lowering.
//!
//! MIR lowering consumes the tables through the analyzed-application view and emits checks at
//! the recorded boundaries, rejecting witnesses it cannot lower. Constructing these public
//! records neither validates their identities nor performs I/O or executes checks.

use crate::{DefId, HirId};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Span;
use radix_types::numeric_range::ExactRange;
use radix_types::{IndexId, SpaceRef, TypeId};

/// Checked destination-membership obligation recorded for an individual point store
/// whose source and destination spaces are compatible but whose membership could not
/// be proven statically (Ruling 4).
///
/// Consumed by host lowering (`#4479`) to enforce membership once at runtime with
/// trapping semantics. Until implemented, MIR lowering refuses execution explicitly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointStoreObligation {
    /// Destination space whose membership invariant must hold at runtime.
    pub destination: SpaceRef,
    /// Semantic `Type::Point(destination)` type ID for the destination store boundary.
    pub destination_ty: TypeId,
    /// Source span of the stored point expression.
    pub span: Span,
}

/// Checked domain-to-layout translation fact for a field index read or write.
///
/// Keyed by the enclosing `HirExpressionKind::Index` expression's `HirId`.
/// Preserves the key domain, receiving field domain, static layout, write flag,
/// and statically translated [`radix_types::FieldAddress`] when key coordinates
/// are known at compile time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldAccessFact {
    /// Static domain carried by the key expression (`point<key_domain>`).
    pub key_domain: SpaceRef,
    /// Receiving field domain (`field<field_domain, T, via layout>`).
    pub field_domain: SpaceRef,
    /// Backing layout of the field.
    pub layout: radix_types::FieldLayout,
    /// `true` when this index expression is an assignment place (write).
    pub is_write: bool,
    /// Statically translated target address inside `field_domain`, when known.
    pub translated_address: Option<radix_types::FieldAddress>,
}

/// Proven lane-to-storage disjointness certificate for a field access inside
/// a `thread lane` loop (`#4458`).
///
/// Carries only domain/layout metadata and physical write-unit evidence — never
/// live backing handles or pointers (`#4445`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLaneProof {
    /// Iteration domain of the enclosing `thread lane` space loop.
    pub loop_domain: SpaceRef,
    /// Receiving field domain (`field<field_domain, T, via layout>`).
    pub field_domain: SpaceRef,
    /// Static backing layout (`Compact` vs `Masked`).
    pub layout: radix_types::FieldLayout,
    /// `true` when the access is a proven-disjoint lane write.
    pub is_write: bool,
    /// `true` when each element occupies an independent physical storage cell;
    /// `false` for bit-packed storage proven to touch distinct 32-bit words.
    pub independent_element: bool,
    /// Element bit width for packed storage, or `None` for independent cells.
    pub packed_bits: Option<u8>,
}

/// Equality required between two dimension expressions at a runtime boundary.
///
/// Both IDs must belong to the accompanying type table's index arena. This is an obligation,
/// not evidence that equality holds; `boundary` determines when lowering must check it.
/// Operand order is retained as supplied, without algebraic normalization: `(a, b)` and
/// `(b, a)` are distinct records even though they express the same mathematical equality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShapeRelation {
    /// Left dimension in the shared semantic index arena.
    pub left: IndexId,
    /// Right dimension in the shared semantic index arena.
    pub right: IndexId,
    /// Source byte span that introduced this boundary relation. MIR lowering groups relations
    /// into a boundary check and uses the first retained relation's span for that check.
    pub span: Span,
    /// Boundary where this equation is checked.
    pub boundary: ShapeRelationBoundary,
}

/// Runtime source for one generic size parameter, kept separate from the
/// generic instance key. The key uses the formal parameter identity; this row
/// tells lowering where that parameter's value comes from for this invocation.
/// For example, a formal size witnessed by a tensor argument's axis can be bound even when
/// no second axis needs an equality check. The witness is an index expression, not a cached
/// integer: consumers still have to lower its runtime provenance at the appropriate boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeSizeBinding {
    /// Zero-based ordinal in the complete generic descriptor list, including type parameters.
    /// For function bindings on methods, method descriptors precede unshadowed class
    /// descriptors. This selects a size parameter, not a value-argument slot.
    /// Producers use `u32::MAX` if
    /// the descriptor ordinal cannot be represented; that sentinel is not a usable ordinal.
    pub parameter: u32,
    /// Runtime-origin dimension expression in the accompanying type table's index arena.
    /// Its provenance tells lowering which already-evaluated carrier to query. Repeated uses
    /// of a size parameter must agree through relations, not by replacing this first witness.
    pub witness: IndexId,
    /// Declaration/call site that provides the witness.
    pub span: Span,
}

/// Runtime location for a retained shape equality.
///
/// A relation's boundary must match the table collection carrying it. Function rows may mix
/// entry and return relations; lowering filters them by boundary and, for returns, by the
/// expression named in their runtime provenance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeRelationBoundary {
    /// Before entering the callee, after evaluating call arguments.
    Call,
    /// At function entry, against formal carrier axes.
    FunctionEntry,
    /// Before returning an expression-produced value.
    FunctionReturn,
    /// At a declaration store pinning opaque initializer axes to the
    /// annotation's named size terms.
    Store,
}

/// Runtime obligations and proven index accesses produced by one typechecking run.
///
/// Call/store keys are expression `HirId`s; function keys are owning declaration `DefId`s.
/// Field/record axis provenance is encoded in the referenced `IndexExpr::Runtime` terms,
/// not in a separate key namespace. Function rows distinguish entry and return via each
/// relation's boundary. Vectors retain producer order; hash-map iteration is not source order.
/// Call relations deduplicate by resolved operands and boundary, ignoring span, and retain the
/// first span. Other relations use exact row equality. Size bindings keep the first witness for
/// each generic ordinal. Direct field mutation bypasses these guarantees.
///
/// Default construction leaves every collection empty. An absent key or empty vector carries
/// no retained check/binding, not a proof that arbitrary shapes agree. Public fields permit
/// assembly but do not check coherence with HIR or the index arena.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShapeObligationTable {
    /// Relations checked before a call is entered, keyed by its call-expression identity.
    /// A missing row does not imply that `call_size_bindings` is also absent.
    pub calls: FxHashMap<HirId, Vec<ShapeRelation>>,
    /// Per-call runtime witnesses for generic size parameters, keyed by call expression.
    /// The checker retains at most one witness per descriptor ordinal in each vector.
    pub call_size_bindings: FxHashMap<HirId, Vec<RuntimeSizeBinding>>,
    /// Relations checked at function entry or before returning a value, keyed by the owning
    /// function definition. A single vector can contain both boundary kinds; consumers must
    /// select the applicable kind rather than check every row at every exit.
    pub functions: FxHashMap<DefId, Vec<ShapeRelation>>,
    /// Relations checked when a declaration store pins opaque initializer
    /// axes to the annotation's size terms; keyed by initializer expression.
    pub stores: FxHashMap<HirId, Vec<ShapeRelation>>,
    /// Callable size values witnessed by formal tensor/record axes, keyed by function or method.
    /// Method ordinals append unshadowed class parameters after method parameters.
    /// The checker retains at most one witness per descriptor ordinal in each vector.
    pub function_size_bindings: FxHashMap<DefId, Vec<RuntimeSizeBinding>>,
    /// `Index` expression IDs whose every component was proven `0 <= i < bound` against
    /// its own container or tensor axis. Reads use facts at evaluation; store targets use
    /// facts after checking the right-hand side, which may invalidate earlier bounds.
    /// Absence preserves the runtime check. Lowering carries membership as a proven
    /// projection, so a producer must not insert partial proofs or reuse IDs after a rewrite
    /// that invalidates the evidence.
    pub proven_indexes: FxHashSet<HirId>,
    /// `MethodCall` expression IDs for `sectio`/`slice` whose bounds `0 <= start <= end <= len`
    /// were statically proven by `flow_range_access`.
    pub proven_slices: FxHashSet<HirId>,
    /// `MethodCall` expression IDs for `apud`/`at` whose index `0 <= i < len`
    /// was statically proven by `flow_range_access`.
    pub proven_ats: FxHashSet<HirId>,
    /// `MethodCall` expression IDs for text `sectio`/`slice` whose end argument is a pure
    /// `s.length()` on the same unmodified binding `s` (`s.slice(start, s.length())`).
    pub suffix_slices: FxHashSet<HirId>,
    /// Exact mathematical intervals retained in memory for host expressions.
    ///
    /// Not serialized in the portable `radix-hir-fhir` wire schema; wire decode
    /// leaves this empty, which consumers treat conservatively as unknown.
    pub exact_host_exprs: FxHashMap<HirId, ExactRange>,
    /// Exact mathematical intervals retained in memory for immutable inferred host locals.
    ///
    /// Not serialized in the portable `radix-hir-fhir` wire schema; wire decode
    /// leaves this empty, which consumers treat conservatively as unknown.
    pub exact_host_locals: FxHashMap<DefId, ExactRange>,
    /// Unresolved compatible point-store membership obligations keyed by the stored
    /// expression's `HirId` (Ruling 4).
    ///
    /// Not yet serialized in the portable `radix-hir-fhir` wire schema (persistence
    /// tracked in `#4410`); wire decode leaves this empty.
    pub point_membership_checks: FxHashMap<HirId, PointStoreObligation>,
    /// Checked field indexing/write translation facts keyed by the `Index`
    /// expression's `HirId` (`#4441`).
    ///
    /// Consumed by field lowering (`#4442`); wire decode leaves this empty.
    pub field_accesses: FxHashMap<HirId, FieldAccessFact>,
    /// Lane-to-storage disjointness proofs for field accesses inside `thread lane`
    /// loops, keyed by the `Index` expression's `HirId` (`#4458`).
    ///
    /// Populated by `thread_independence` and carried into MIR lowering while
    /// device session ABI binding remains deferred to `#4459`. Wire decode leaves
    /// this empty.
    pub field_lane_proofs: FxHashMap<HirId, FieldLaneProof>,
}
