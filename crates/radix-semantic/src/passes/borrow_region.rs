//! HIR-hosted borrow-region inference and reduction to function provenance.
//!
//! The semantic coordinator supplies typed HIR, its matching type arena and interner, and the
//! shared `AccessFactTable` after HIR rewrites. `borrow_region_cfg` supplies executable locations
//! and edges; this module collects local borrow candidates, path uses, and dead-source events, then
//! solves backward may-liveness. It does not mutate those inputs or issue borrow-conflict
//! diagnostics: `borrow.rs` consumes the resulting regions and remains the diagnostic authority for
//! those checks.
//!
//! `RegionFacts` owns its CFG. Node IDs and source identities must be interpreted with that same
//! graph and analysis run; there is no cross-run identity validation here. Each inferred region has
//! sorted, unique live-node IDs and source-ordered use locations. The solver retains every recorded
//! use, including unreachable uses; it does not filter by entry reachability or prove dominance of
//! the binding. A tensor view can contribute several regions for one borrower when its expression
//! may retain several storage roots. Separate closure and lane components retain their own uses,
//! with enclosing-site anchors for captured names.
//!
//! CFG errors and unlocatable borrow starts return `RegionError`, not partial facts. The
//! coordinator uses `fail_closed_diagnostic` to report engine gaps; invalid loop transfers defer to
//! resolver diagnostics. `reduce` later constructs function provenance for the analyzed-application
//! boundary without rerunning inference or exporting the CFG. All construction is in memory, with
//! no file or process effects. This engine does not itself validate types, prove borrow legality,
//! or model calls interprocedurally. Type IDs must be valid in the supplied arena, with acyclic
//! wrapper chains; arena coherence is assumed, not checked as a `RegionError`.

use super::borrow_region_cfg::{CfgError, CfgLocation, CfgNodeId, HirCfg, build_cfg};
use crate::{AccessFactTable, AccessMarker, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLocal, HirModule,
    HirParam, HirStatement, HirStatementKind,
};
use radix_intrinsics::lookup_method_for_type_id;
use radix_lexer::Interner;
use radix_lexer::Span;
use radix_types::{RegionRelationship, ReturnedBorrowProvenance};
use std::collections::VecDeque;

pub(super) fn tracked_ref_view(types: &TypeTable, ty: radix_types::TypeId) -> bool {
    types.is_ref_view(ty)
        && (types.is_bounded_buffer(ty)
            || types.is_bounded_text(ty)
            || unbounded_byte_ref(types, ty))
}

pub(super) fn unbounded_byte_ref(types: &TypeTable, ty: radix_types::TypeId) -> bool {
    let (marker, inner) = types.peel_access_marker(ty);
    marker == Some(radix_types::AccessMarker::Ref)
        && matches!(types.get(inner), crate::Type::Array(element)
            if matches!(types.get(*element), crate::Type::Bits(radix_types::BitsWidth::B8)))
}

fn tracked_text_ref(types: &TypeTable, ty: radix_types::TypeId) -> bool {
    if !types.is_ref_view(ty) {
        return false;
    }
    let (_, inner) = types.peel_access_marker(ty);
    matches!(
        types.get(inner),
        radix_types::Type::Primitive(
            radix_types::Primitive::String | radix_types::Primitive::Ascii
        ) | radix_types::Type::BoundedString { .. }
            | radix_types::Type::BoundedAscii { .. }
    )
}

/// SEM008 `region_facts_not_built`: the region engine rejected a shape whose
/// borrow decisions it owns, so the pipeline fails closed with a named
/// diagnostic instead of silently keeping the block-scope approximation.
pub const ISSUE_REGION_FACTS_NOT_BUILT: &str = "region_facts_not_built";

/// Construct the SEM008 diagnostic used when required region facts cannot be built.
///
/// `construct` is the descriptive HIR shape or missing-location site; `span` is its source range.
/// The returned error owns those diagnostic arguments. This helper does not emit or store it.
#[must_use]
pub fn region_facts_unavailable_error(construct: &str, span: Span) -> crate::SemanticError {
    crate::SemanticError::from_id(
        radix_diagnostics::DiagnosticId::RegionFactsNotBuilt,
        radix_diagnostics::SemanticErrorKind::LoweringError,
        span,
    )
    .with_arg("construct", construct)
    .with_arg("context", "borrow-region inference")
}

/// Map one engine failure to its fail-closed outcome: the named diagnostic
/// when the engine owns the shape, or `None` when the resolver's own named
/// rejection (SEM030/SEM031, a transfer outside its scope) already covers
/// the construct and a second diagnostic would only duplicate it. The caller must retain the
/// resolver's diagnostics; `None` does not mean that the erroneous transfer is supported.
#[must_use]
pub fn fail_closed_diagnostic(error: &RegionError) -> Option<crate::SemanticError> {
    match error {
        RegionError::Cfg(CfgError::UnsupportedShape { construct, span }) => {
            Some(region_facts_unavailable_error(construct, *span))
        }
        RegionError::MissingLocation { span, .. } => Some(region_facts_unavailable_error(
            "borrow-region start location",
            *span,
        )),
        RegionError::Cfg(CfgError::TransferOutsideLoop { .. }) => None,
    }
}

/// Borrow flavor tracked by a region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionBorrowKind {
    /// Shared access, including the aliasing storage retained by recognized tensor views.
    Shared,
    /// Exclusive mutable access inferred from a marked type or an explicit mutable reference.
    Mutable,
}

/// Liveness of one local borrower relative to one source storage root.
///
/// Inference may produce several regions for a borrower. All node IDs refer to the owning
/// `RegionFacts` CFG; an empty live set means no uses seeded this region, not a failed analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BorrowRegion {
    /// Local definition receiving the borrowed value, in this HIR module's definition namespace.
    pub borrower: DefId,
    /// Root definition whose storage is retained; projections are reduced to their root name.
    pub source: DefId,
    /// Field path on `source` when the borrow is a pure field projection (`[]` for whole-root).
    pub source_path: Vec<radix_lexer::Symbol>,
    /// Access flavor of this borrow, not a separate validation of exclusivity.
    pub kind: RegionBorrowKind,
    /// Binding statement location, or initializer location when no statement node was found.
    pub start: CfgLocation,
    /// All recorded borrower uses that belong to the solved live set, deduplicated and sorted by
    /// span start, span end, then HIR ID (`None` sorts as zero). Despite the name, this is not a
    /// control-flow frontier of final uses; mutually exclusive branches may contribute locations.
    pub last_uses: Vec<CfgLocation>,
    /// Sorted and deduplicated CFG indices, kept private to preserve binary-search membership.
    live_nodes: Vec<CfgNodeId>,
}

impl BorrowRegion {
    /// Test membership in this region's live-node set without mutating it.
    ///
    /// Supply a node from the owning CFG. An absent or out-of-range index returns false; a numeric
    /// index from a different CFG is not detected as foreign and must not be used.
    #[must_use]
    pub fn is_live_at(&self, node: CfgNodeId) -> bool {
        self.live_nodes.binary_search(&node).is_ok()
    }

    /// Return the last source-ordered recorded use, or `None` when no uses were recorded.
    ///
    /// This is a deterministic summary location, not necessarily the last use on an execution path.
    #[must_use]
    pub fn last_use(&self) -> Option<CfgLocation> {
        self.last_uses.last().copied()
    }

    /// Borrow the sorted unique live-node indices in the owning CFG; unused borrows return empty.
    #[must_use]
    pub fn live_nodes(&self) -> &[CfgNodeId] {
        &self.live_nodes
    }
}

/// A call's candidate parameter positions and whether they cover only proven origins.
#[derive(Debug, Clone)]
pub(super) struct BoundedCallSources {
    indexes: FxHashSet<usize>,
    complete: bool,
}

/// Proven direct-call and statically resolved local-method sources.
#[derive(Debug, Clone, Default)]
pub(super) struct BoundedCalls {
    functions: FxHashMap<DefId, BoundedCallSources>,
    methods: FxHashMap<HirId, BoundedCallSources>,
    /// Opaque typed calls exclude by-value scalar arguments from conservative roots.
    opaque_args: FxHashMap<HirId, FxHashSet<usize>>,
    /// Method calls that retain receiver storage (slice and other view intrinsics).
    view_methods: FxHashSet<HirId>,
}

/// Owned CFG and inferred local-borrow liveness for one semantic analysis run.
///
/// Keep this with the HIR and arenas used to construct it. It is transient analysis state rather
/// than the function-provenance representation produced by `reduce`. An empty region list means
/// no local borrow candidates were recognized, not that all expressions own their storage.
#[derive(Debug, Clone)]
pub struct RegionFacts {
    /// Location namespace and transfer relation used for every contained live-node set.
    cfg: HirCfg,
    /// One solved row per collected local/source pair; a borrower may appear more than once.
    regions: Vec<BorrowRegion>,
    /// Parameter positions proven to supply bounded ref returns of local functions.
    pub(super) bounded_call_sources: BoundedCalls,
    /// Views whose provenance includes an unclassified temporary source.
    unknown_bounded_views: FxHashSet<DefId>,
    /// Re-point acquisitions proven not to carry a live view past the source scope.
    scoped_repoints: FxHashSet<(CfgNodeId, DefId, DefId)>,
    /// Accounting counter: dead-source row count plus two fact lookups per initialized local.
    /// The initializer and binding classifications are read but do not currently select candidates.
    fact_reads: usize,
}

impl RegionFacts {
    /// Borrow the graph whose node namespace is used by every contained region.
    #[must_use]
    pub fn cfg(&self) -> &HirCfg {
        &self.cfg
    }

    /// Borrow candidates in collection order; no candidates yields an empty slice.
    ///
    /// Multiple-source view roots come from a hash set, so ordering among those sibling regions
    /// is not a source-order guarantee. Use borrower/source identities rather than stable indices.
    #[must_use]
    pub fn regions(&self) -> &[BorrowRegion] {
        &self.regions
    }

    /// Return the fact-consumption accounting counter, not the number of useful classifications.
    ///
    /// Includes every supplied dead-source row, even one without a matching CFG node.
    #[must_use]
    pub fn fact_reads(&self) -> usize {
        self.fact_reads
    }

    /// Return the first collected region for `borrower`, or `None` if it has no candidate.
    ///
    /// This is not necessarily the borrower's only storage root; use `regions_for` for complete
    /// coverage of a view whose initializer can choose among several roots.
    #[must_use]
    pub fn region_for(&self, borrower: DefId) -> Option<&BorrowRegion> {
        self.regions
            .iter()
            .find(|region| region.borrower == borrower)
    }

    /// Iterate all regions for a borrower in collection order; an unknown borrower yields none.
    pub fn regions_for(&self, borrower: DefId) -> impl Iterator<Item = &BorrowRegion> {
        self.regions
            .iter()
            .filter(move |region| region.borrower == borrower)
    }

    pub(super) fn bounded_places(
        &self,
        expr: &HirExpression,
        partial: bool,
    ) -> Option<Vec<(DefId, Vec<radix_lexer::Symbol>)>> {
        bounded_places_with_calls(expr, &self.bounded_call_sources, partial)
    }

    /// Whether a bounded view may refer to storage whose lifetime is not known.
    pub(super) fn has_unknown_bounded_origin(&self, borrower: DefId) -> bool {
        self.unknown_bounded_views.contains(&borrower)
    }

    pub(super) fn repoint_stays_in_scope(
        &self,
        at: CfgNodeId,
        borrower: DefId,
        source: DefId,
    ) -> bool {
        self.scoped_repoints.contains(&(at, borrower, source))
    }

    /// Test whether two indices into `regions()` name the same root and share a live node.
    ///
    /// Invalid indices return false rather than panicking. Borrow flavor is irrelevant to this
    /// predicate; it does not by itself establish a conflict or compare aliased but distinct roots.
    #[must_use]
    pub fn overlaps(&self, left: usize, right: usize) -> bool {
        let Some(left) = self.regions.get(left) else {
            return false;
        };
        let Some(right) = self.regions.get(right) else {
            return false;
        };
        left.source == right.source && left.live_nodes.iter().any(|node| right.is_live_at(*node))
    }
}

/// Fail-closed region-engine error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionError {
    /// Graph construction failed; no inference result is returned.
    Cfg(CfgError),
    /// A borrow candidate could not be anchored in the graph.
    ///
    /// `hir_id` is the initializer identity requested for diagnostic context, even when the
    /// statement identity was tried first. `span` is the initializer's source byte range. Both
    /// describe the input HIR; no partial `RegionFacts` accompanies this failure.
    MissingLocation { hir_id: HirId, span: Span },
}

impl std::fmt::Display for RegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cfg(error) => error.fmt(f),
            Self::MissingLocation { hir_id, .. } => {
                write!(
                    f,
                    "borrow-region CFG has no location for HirId({})",
                    hir_id.0
                )
            }
        }
    }
}

impl std::error::Error for RegionError {}

impl From<CfgError> for RegionError {
    fn from(error: CfgError) -> Self {
        Self::Cfg(error)
    }
}

// Durable provenance reduction keeps graph internals out of function summaries.

/// Fail-closed reduction failure for one function boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceError {
    /// A borrow-returning function needs a region-derived summary, but region
    /// facts are unavailable (unsupported CFG shape or absent engine run).
    /// `function` identifies the function or method whose explicit value returns require facts.
    Unavailable { function: DefId },
    /// The accumulated return summary disagrees with a region-backed return, or a returned value
    /// has no root recoverable as a region borrower or parameter.
    ///
    /// `function` identifies the function or method whose explicit value-return summary failed.
    /// Direct parameter fallback overwrites the summary without an agreement check, so absence of
    /// this error is not a guarantee that all direct parameter returns have the same provenance.
    Incoherent { function: DefId },
}

impl std::fmt::Display for ProvenanceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable { function } => write!(
                f,
                "borrow-returning function DefId({}) has no region facts to reduce",
                function.0
            ),
            Self::Incoherent { function } => write!(
                f,
                "borrow-returning function DefId({}) has incoherent provenance",
                function.0
            ),
        }
    }
}

impl std::error::Error for ProvenanceError {}

/// Reduce transient region facts to per-function provenance and local last-use summaries.
///
/// `hir`, `types`, and any supplied `regions` must come from the same analyzed snapshot; numeric
/// identities alone cannot verify that precondition. Only top-level functions and struct methods
/// with bodies receive rows, not the module entry or closure definitions. Region relationships are
/// sorted and deduplicated; the CFG itself is neither returned nor serialized by this operation.
///
/// Only functions whose declared return type has a `ref` or `mut` marker need returned-borrow
/// provenance. Their explicit `redde value` statements are inspected recursively, excluding closure
/// bodies. Each region-backed return is compared against the accumulated source, classified as a
/// parameter, a borrowed receiver, or another definition. Bounded `ref` returns union parameter
/// and receiver origins; conflicting local origins still fail closed. For other return types, a
/// direct parameter return without a matching region overwrites the accumulator.
/// Required relationships contain the immediate source-to-borrower pairs, not a transitive closure
/// through chains of borrowing locals.
///
/// `regions == None` is an absent engine result, not an empty successful analysis. It is an error
/// only when a borrow-returning function has explicit value returns; otherwise the returned-borrow
/// summary stays `None`. Local last-use facts are empty without regions. With regions, each
/// body-local region contributes at most one source-ordered use with a HIR ID; these rows are not
/// deduplicated across a multi-root borrower. This reduction does not establish return-path
/// completeness or prove that returned storage outlives its caller. The analyzed-application
/// builder consumes this table and maps reduction failures to application-construction errors.
///
/// # Errors
///
/// Returns `ProvenanceError::Unavailable` when explicit borrow returns require absent
/// facts, or `ProvenanceError::Incoherent` when a return has no recognized root, no matching region
/// or parameter, or disagrees with the accumulator at a region-backed return. No partial table is
/// returned on error.
///
/// # Panics
///
/// Panics through type-arena lookup if a traversed return type or wrapper refers outside `types`.
/// Alias/access-wrapper chains must be acyclic; this operation does not detect cycles.
pub fn reduce(
    hir: &HirModule,
    types: &TypeTable,
    regions: Option<&RegionFacts>,
) -> Result<crate::capability::FunctionProvenanceTable, ProvenanceError> {
    let mut rows = Vec::new();
    for (def_id, function, body, params, receiver) in functions_with_bodies(hir) {
        let ret_marker = function
            .ret_ty
            .and_then(|ty| types.peel_access_marker(ty).0);
        let returns_borrow = matches!(ret_marker, Some(AccessMarker::Ref | AccessMarker::Mut));
        let bounded_ref_return = ret_marker == Some(AccessMarker::Ref)
            && function
                .ret_ty
                .is_some_and(|ty| tracked_ref_view(types, ty));

        let mut returned_borrow = ReturnedBorrowProvenance::None;
        let mut required_regions: Vec<RegionRelationship> = Vec::new();
        if returns_borrow {
            let include_tail = function
                .ret_ty
                .is_some_and(|ty| unbounded_byte_ref(types, ty));
            let returns = collect_returns(body, bounded_ref_return, include_tail, regions);
            if regions.is_none() && !returns.is_empty() {
                // The engine did not run (or rejected the CFG): a required
                // provenance summary is absent, not merely unmatched.
                return Err(ProvenanceError::Unavailable { function: def_id });
            }
            for root in returns {
                let Some(root) = root else {
                    return Err(ProvenanceError::Incoherent { function: def_id });
                };
                if regions.is_some_and(|facts| facts.unknown_bounded_views.contains(&root)) {
                    return Err(ProvenanceError::Incoherent { function: def_id });
                }
                let is_returnable_param = |id: DefId| {
                    params.iter().any(|param| {
                        param.def_id == id
                            && (!bounded_ref_return
                                || matches!(param.mode, radix_hir::HirParamMode::Ref)
                                || types.is_ref_view(param.ty))
                    })
                };
                let mut region_found = false;
                for region in regions
                    .into_iter()
                    .flat_map(|facts| facts.regions_for(root))
                {
                    region_found = true;
                    let provenance = if is_returnable_param(region.source) {
                        ReturnedBorrowProvenance::Parameter(region.source)
                    } else if bounded_ref_return && receiver == Some(region.source) {
                        ReturnedBorrowProvenance::Receiver(region.source)
                    } else {
                        ReturnedBorrowProvenance::Definition(region.source)
                    };
                    merge_returned_borrow(&mut returned_borrow, provenance, bounded_ref_return)
                        .ok_or(ProvenanceError::Incoherent { function: def_id })?;
                    required_regions.push(RegionRelationship {
                        from: region.source,
                        to: region.borrower,
                    });
                }
                if !region_found {
                    if is_returnable_param(root) {
                        // Returning a borrow-typed parameter re-exports the caller's borrow;
                        // no intra-body region is created. Bounded ref origins are merged;
                        // other boundaries retain the existing replacement behavior.
                        if bounded_ref_return {
                            merge_returned_borrow(
                                &mut returned_borrow,
                                ReturnedBorrowProvenance::Parameter(root),
                                true,
                            )
                            .ok_or(ProvenanceError::Incoherent { function: def_id })?;
                        } else {
                            returned_borrow = ReturnedBorrowProvenance::Parameter(root);
                        }
                    } else if bounded_ref_return && receiver == Some(root) {
                        merge_returned_borrow(
                            &mut returned_borrow,
                            ReturnedBorrowProvenance::Receiver(root),
                            true,
                        )
                        .ok_or(ProvenanceError::Incoherent { function: def_id })?;
                    } else {
                        return Err(ProvenanceError::Incoherent { function: def_id });
                    }
                }
            }
        }
        required_regions.sort_by_key(|row| (row.from.0, row.to.0));
        required_regions.dedup();

        // Persist a compact source-location summary rather than the graph. Multiple source
        // regions for one local can contribute duplicate last-use rows; no set is built here.
        let locals = body_locals(body);
        let last_uses = regions
            .map(|facts| {
                facts
                    .regions()
                    .iter()
                    .filter(|region| locals.contains(&region.borrower))
                    .filter_map(|region| {
                        region
                            .last_use()
                            .and_then(|location| location.hir_id)
                            .map(|site| crate::capability::LastUseFact {
                                borrower: region.borrower,
                                site,
                            })
                    })
                    .collect()
            })
            .unwrap_or_default();

        rows.push(crate::capability::FunctionProvenanceSummary {
            function: def_id,
            returned_borrow,
            required_regions,
            last_uses,
        });
    }
    Ok(crate::capability::FunctionProvenanceTable::from_rows(rows))
}

/// Enumerate top-level functions and struct methods with bodies, preserving module order.
///
/// The tuple carries the parameter slice and borrowed receiver owner for the reducer; declarations
/// without bodies, closure expressions, and the module entry acquire no function summary rows here.
fn functions_with_bodies(
    hir: &HirModule,
) -> Vec<(
    DefId,
    &radix_hir::HirFunction,
    &radix_hir::HirBlock,
    &[radix_hir::HirParam],
    Option<DefId>,
)> {
    let mut out = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !function.field_walk_template => {
                if let Some(body) = function.body.as_ref() {
                    out.push((
                        item.def_id,
                        function.as_ref(),
                        body,
                        function.params.as_slice(),
                        None,
                    ));
                }
            }
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    if let Some(body) = method.func.body.as_ref() {
                        out.push((
                            method.def_id,
                            &method.func,
                            body,
                            method.func.params.as_slice(),
                            (!method.func.is_static
                                && method.receiver != radix_hir::HirReceiver::Owned)
                                .then_some(item.def_id),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Merge possible parameter and receiver origins without discarding alternatives. Other conflicting
/// origins still fail closed, and non-bounded boundaries keep their existing policy.
fn merge_returned_borrow(
    current: &mut ReturnedBorrowProvenance,
    next: ReturnedBorrowProvenance,
    allow_multiple_origins: bool,
) -> Option<()> {
    if *current == ReturnedBorrowProvenance::None {
        *current = next;
        return Some(());
    }
    if *current == next {
        return Some(());
    }
    if allow_multiple_origins {
        let mut parameters = match current {
            ReturnedBorrowProvenance::Parameter(id) => vec![*id],
            ReturnedBorrowProvenance::Parameters(ids) => ids.clone(),
            ReturnedBorrowProvenance::Receiver(_) => Vec::new(),
            ReturnedBorrowProvenance::ReceiverAndParameters { parameters, .. } => {
                parameters.clone()
            }
            _ => return None,
        };
        let mut receiver = match current {
            ReturnedBorrowProvenance::Receiver(id) => Some(*id),
            ReturnedBorrowProvenance::ReceiverAndParameters { receiver, .. } => Some(*receiver),
            _ => None,
        };
        match next {
            ReturnedBorrowProvenance::Parameter(id) => parameters.push(id),
            ReturnedBorrowProvenance::Receiver(id)
                if receiver.is_none_or(|existing| existing == id) =>
            {
                receiver = Some(id)
            }
            _ => return None,
        }
        parameters.sort_unstable_by_key(|id| id.0);
        parameters.dedup();
        *current = match (receiver, parameters.len()) {
            (Some(receiver), 0) => ReturnedBorrowProvenance::Receiver(receiver),
            (Some(receiver), _) => ReturnedBorrowProvenance::ReceiverAndParameters {
                receiver,
                parameters,
            },
            (None, 1) => ReturnedBorrowProvenance::Parameter(parameters[0]),
            (None, _) => ReturnedBorrowProvenance::Parameters(parameters),
        };
        return Some(());
    }
    None
}

/// Root definition of every `redde value` in the function body, including
/// those nested in `si`, `custodi`, loops, and handlers. `None` marks a
/// returned value with no definition root.
///
/// A closure's `redde` returns from the closure, not the function, so closure bodies are not
/// entered. For byte-list references the outermost tail is also a value return.
/// Bare returns and thread returns do not add roots.
fn collect_returns(
    block: &HirBlock,
    bounded_ref_return: bool,
    include_tail: bool,
    regions: Option<&RegionFacts>,
) -> Vec<Option<DefId>> {
    let mut collector = ReturnCollector {
        roots: Vec::new(),
        bounded_ref_return,
        regions,
    };
    collector.visit_block(block);
    if include_tail && let Some(tail) = &block.expr {
        collector.collect_value(tail);
    }
    collector.roots
}

/// Explicit value-return roots in traversal order, keeping unrecognized expressions as `None`.
struct ReturnCollector<'a> {
    /// One entry per explicit value return; `None` preserves an unrepresentable return as an error.
    roots: Vec<Option<DefId>>,
    bounded_ref_return: bool,
    regions: Option<&'a RegionFacts>,
}

impl ReturnCollector<'_> {
    fn collect_value(&mut self, value: &HirExpression) {
        if self.bounded_ref_return {
            if let Some(places) = self
                .regions
                .and_then(|facts| facts.bounded_places(value, false))
                .or_else(|| bounded_ref_places(value))
            {
                self.roots
                    .extend(places.into_iter().map(|(root, _)| Some(root)));
            } else {
                self.roots.push(None);
            }
        } else {
            self.roots.push(root_def_id(value));
        }
    }
}

impl HirVisitor for ReturnCollector<'_> {
    /// Retain returns nested in ordinary control flow instead of inspecting only the outer block.
    fn visit_stmt(&mut self, statement: &HirStatement) {
        if let HirStatementKind::Return(Some(value)) = &statement.kind {
            self.collect_value(value);
        }
        walk_stmt(self, statement);
    }

    /// Closure returns belong to another function boundary and must not affect this summary.
    fn visit_expr(&mut self, expression: &HirExpression) {
        if matches!(expression.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        walk_expr(self, expression);
    }
}

/// Gather statement-local IDs below a body for filtering region last-use summaries.
///
/// This uses the ordinary HIR walker, including nested closure bodies; parameters and iteration
/// binders are not added because only `HirStatementKind::Local` is selected.
fn body_locals(body: &HirBlock) -> FxHashSet<DefId> {
    let mut locals = FxHashSet::default();
    let mut collector = LocalCollector {
        locals: &mut locals,
    };
    collector.visit_block(body);
    locals
}

/// Local-ID set populated by statement traversal rather than name or scope reconstruction.
struct LocalCollector<'m> {
    /// Caller-owned set; lexical names and iteration binders are deliberately not reconstructed.
    locals: &'m mut FxHashSet<DefId>,
}

impl HirVisitor for LocalCollector<'_> {
    /// Include nested statement-local definitions, matching the reducer's syntactic body filter.
    fn visit_stmt(&mut self, statement: &HirStatement) {
        if let HirStatementKind::Local(local) = &statement.kind {
            self.locals.insert(local.def_id);
        }
        walk_stmt(self, statement);
    }
}

/// Infer local borrow regions without consulting the module's symbol interner.
///
/// Inputs must be typed HIR, its matching type arena, and the access facts derived from that same
/// tree. This compatibility entry point supplies an empty interner: explicit references and marked
/// local types are covered, but method names cannot identify tensor-view intrinsics. Production
/// callers needing view inference should use `analyze_with_interner` with the matching interner.
/// Inputs are read-only and no borrow-conflict diagnostic is emitted here.
///
/// # Errors
///
/// Returns `RegionError` if CFG construction fails or a collected borrow has no start location.
///
/// # Panics
///
/// Has the type-arena lookup and acyclic-wrapper requirements of `analyze_with_interner`.
pub fn analyze(
    hir: &HirModule,
    types: &TypeTable,
    access_facts: &AccessFactTable,
) -> Result<RegionFacts, RegionError> {
    analyze_with_interner(hir, types, access_facts, &Interner::new())
}

/// Infer local borrow liveness using canonical intrinsic lookup for tensor-view methods.
///
/// All inputs must describe one typed-HIR snapshot. The supplied access table is borrowed, not
/// rebuilt or cloned: located dead-source rows supply kills, while local candidates come from
/// marked types, explicit references, and recognized view roots. An absent or unlocatable death
/// site is not a kill; the engine does not synthesize one at an enclosing statement. Initializer
/// and binding freshness queries are counted but do not currently affect candidate selection.
/// Unsupported or unrooted initializer expressions can produce no candidate; this is not a
/// validator for every possible borrowed expression.
///
/// For each candidate, borrower path uses seed a backward may-live worklist. Propagation stops at
/// the binding or a dead-source predecessor. Uses in separate components also receive
/// definition-site anchors in the enclosing flow. The returned facts own the graph and sorted live
/// sets; no input is mutated and all borrow-conflict decisions remain with the consuming checker.
///
/// # Errors
///
/// Returns `RegionError::Cfg` on graph-construction failure, or
/// `RegionError::MissingLocation` when a collected borrow cannot be anchored. A failure discards
/// the whole result, not just that borrow.
///
/// # Panics
///
/// Panics through type-arena lookup if a traversed type or wrapper ID is out of range. Alias/access
/// wrapper chains must be acyclic; neither this pass nor intrinsic lookup detects those cycles.
pub fn analyze_with_interner(
    hir: &HirModule,
    types: &TypeTable,
    access_facts: &AccessFactTable,
    interner: &Interner,
) -> Result<RegionFacts, RegionError> {
    let cfg = build_cfg(hir)?;
    let functions: Vec<_> = functions_with_bodies(hir)
        .into_iter()
        .filter(|(_, function, _, _, _)| {
            function
                .ret_ty
                .is_some_and(|ty| tracked_ref_view(types, ty))
        })
        .collect();
    // Resolve only concrete local struct methods; contracts, namespace calls and
    // missing bodies do not establish a return-source proof.
    let mut method_defs = FxHashMap::default();
    let mut interface_args = FxHashMap::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    method_defs.insert((item.def_id, method.func.name), method.def_id);
                }
            }
            HirItemKind::Interface(interface) => {
                for method in &interface.methods {
                    let candidates = method
                        .params
                        .iter()
                        .enumerate()
                        .filter_map(|(index, param)| {
                            (!(param.mode == radix_hir::HirParamMode::Owned
                                && types.is_scalar_for_access_marker(param.ty)))
                            .then_some(index)
                        })
                        .collect();
                    interface_args.insert((item.def_id, method.name), candidates);
                }
            }
            _ => {}
        }
    }
    fn interface_def(types: &TypeTable, ty: radix_types::TypeId) -> Option<DefId> {
        match types.get(ty) {
            crate::Type::Interface(def) => Some(*def),
            crate::Type::Ref(_, inner) | crate::Type::Alias(_, inner) => {
                interface_def(types, *inner)
            }
            crate::Type::Applied(base, _) => interface_def(types, *base),
            _ => None,
        }
    }
    struct MethodSites<'a> {
        types: &'a TypeTable,
        interner: &'a Interner,
        defs: &'a FxHashMap<(DefId, radix_lexer::Symbol), DefId>,
        interface_args: &'a FxHashMap<(DefId, radix_lexer::Symbol), FxHashSet<usize>>,
        sites: FxHashMap<HirId, DefId>,
        opaque_args: FxHashMap<HirId, FxHashSet<usize>>,
        view_methods: FxHashSet<HirId>,
    }
    impl HirVisitor for MethodSites<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let Some(ty) = callee.ty
            {
                let mut ty = ty;
                while let crate::Type::Alias(_, inner) = self.types.get(ty) {
                    ty = *inner;
                }
                if let crate::Type::Func(sig) = self.types.get(ty) {
                    let candidates = sig
                        .params
                        .iter()
                        .enumerate()
                        .filter_map(|(index, param)| {
                            (!(param.mode == crate::SemanticParamMode::Owned
                                && self.types.is_scalar_for_access_marker(param.ty)))
                            .then_some(index)
                        })
                        .collect();
                    self.opaque_args.insert(expr.id, candidates);
                }
            }
            if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind {
                if let Some(owner) = receiver.ty.and_then(|ty| interface_def(self.types, ty))
                    && let Some(args) = self.interface_args.get(&(owner, *method))
                {
                    self.opaque_args.insert(expr.id, args.clone());
                }
                if let Some(owner) = receiver
                    .ty
                    .and_then(|ty| super::method_receiver_mutation::class_def(self.types, ty))
                    && let Some(def) = self.defs.get(&(owner, *method))
                {
                    self.sites.insert(expr.id, *def);
                }
                if super::borrow::method_retains_receiver_storage(
                    receiver,
                    *method,
                    args.len(),
                    self.types,
                    self.interner,
                ) {
                    self.view_methods.insert(expr.id);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut sites = MethodSites {
        types,
        interner,
        defs: &method_defs,
        interface_args: &interface_args,
        sites: FxHashMap::default(),
        opaque_args: FxHashMap::default(),
        view_methods: FxHashSet::default(),
    };
    sites.visit_program(hir);
    let method_sites = sites.sites;
    let opaque_args = sites.opaque_args;
    let view_methods = sites.view_methods;
    let mut proven_call_sources: FxHashMap<DefId, FxHashSet<usize>> = FxHashMap::default();
    // Only proven summaries enter the fixed point; recursive or opaque calls stay unknown.
    loop {
        let mut changed = false;
        for (id, function, _, _, receiver) in &functions {
            if proven_call_sources.contains_key(id) {
                continue;
            }
            let Some(indexes) = super::borrow::returned_parameter_indexes_with_calls(
                function,
                *receiver,
                &proven_call_sources,
                &method_sites,
                types,
                interner,
                function
                    .ret_ty
                    .is_some_and(|ty| unbounded_byte_ref(types, ty)),
            ) else {
                continue;
            };
            if !indexes.is_empty()
                && indexes.iter().all(|&i| {
                    (i == super::borrow::RECEIVER_ORIGIN && receiver.is_some())
                        || function.params.get(i).is_some_and(|p| {
                            matches!(p.mode, radix_hir::HirParamMode::Ref)
                                || types.is_ref_view(p.ty)
                        })
                })
            {
                proven_call_sources.insert(*id, indexes);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut bounded_call_sources: FxHashMap<DefId, BoundedCallSources> = proven_call_sources
        .into_iter()
        .map(|(id, indexes)| {
            (
                id,
                BoundedCallSources {
                    indexes,
                    complete: true,
                },
            )
        })
        .collect();
    // Unresolved bodies still freeze borrowed arguments. A bounded field can
    // come from a borrowed aggregate, not just a bounded argument itself.
    for (id, function, _, _, _) in &functions {
        if bounded_call_sources.contains_key(id) {
            continue;
        }
        let indexes = function
            .params
            .iter()
            .enumerate()
            .filter_map(|(i, param)| {
                (matches!(param.mode, radix_hir::HirParamMode::Ref) || types.is_ref_view(param.ty))
                    .then_some(i)
            })
            .collect();
        bounded_call_sources.insert(
            *id,
            BoundedCallSources {
                indexes,
                complete: false,
            },
        );
    }
    let methods = method_sites
        .iter()
        .filter_map(|(&site, def)| {
            bounded_call_sources
                .get(def)
                .cloned()
                .map(|summary| (site, summary))
        })
        .collect();
    let calls = BoundedCalls {
        functions: bounded_call_sources,
        methods,
        opaque_args,
        view_methods,
    };
    let mut collector = EventCollector::new(&cfg, types, access_facts, interner, calls);
    collector.visit_program(hir);
    if let Some(error) = collector.missing_location {
        // A borrow bound at a site the CFG builder did not cover is a named
        // engine gap: fail closed rather than approximate.
        return Err(error);
    }

    let borrows = std::mem::take(&mut collector.borrows);
    let mut borrower_defs = collector.repoint_sites.clone();
    for borrow in &borrows {
        if let Some(defs) = borrower_defs.get_mut(&borrow.borrower) {
            defs.insert(borrow.start);
        }
    }
    let mut scoped_repoints = FxHashSet::default();
    let mut regions = Vec::with_capacity(borrows.len());
    for borrow in borrows {
        if collector.unknown_bounded_origins.contains(&borrow.source) {
            continue;
        }
        let start = cfg
            .nodes()
            .get(borrow.start.0)
            .map(|node| node.location)
            .ok_or(RegionError::MissingLocation {
                hir_id: borrow.hir_id,
                span: borrow.span,
            })?;
        let uses = collector
            .uses
            .get(&borrow.borrower)
            .cloned()
            .unwrap_or_default();
        let source_kills = collector
            .source_kills
            .get(&borrow.source)
            .cloned()
            .unwrap_or_default();
        let live_nodes = if let Some(defs) = borrower_defs.get(&borrow.borrower) {
            if collector.repoint_sites[&borrow.borrower].contains(&borrow.start)
                && let Some(scope) = cfg.local_scope(borrow.source)
                && !cfg
                    .local_scope(borrow.borrower)
                    .is_some_and(|dest| scope.start <= dest.start && dest.end <= scope.end)
                && !repoint_crosses_source_scope(&cfg, borrow.start, &uses, defs, scope)
            {
                scoped_repoints.insert((borrow.start, borrow.borrower, borrow.source));
            }
            solve_live_nodes_repointed(&cfg, borrow.start, &uses, &source_kills, defs)
        } else {
            solve_live_nodes(&cfg, borrow.start, &uses, &source_kills)
        };
        // Keep source-ordered use locations for deterministic summaries; CFG allocation order is
        // not source order (notably for post-test loops) and there may be several branch-local
        // uses.
        let mut last_uses: Vec<_> = uses
            .into_iter()
            .filter(|node| live_nodes.binary_search(node).is_ok())
            .filter_map(|node| cfg.nodes().get(node.0).map(|cfg_node| cfg_node.location))
            .collect();
        last_uses.sort_by_key(|location| {
            (
                location.span.start,
                location.span.end,
                location.hir_id.map_or(0, |id| id.0),
            )
        });
        last_uses.dedup();

        regions.push(BorrowRegion {
            borrower: borrow.borrower,
            source: borrow.source,
            source_path: borrow.source_path,
            kind: borrow.kind,
            start,
            last_uses,
            live_nodes,
        });
    }
    let fact_reads = collector.fact_reads;
    let unknown_bounded_views = collector
        .bounded_view_roots
        .iter()
        .filter(|(_, roots)| {
            roots
                .iter()
                .any(|root| collector.unknown_bounded_origins.contains(root))
        })
        .map(|(&view, _)| view)
        .collect();
    let bounded_call_sources = std::mem::take(&mut collector.bounded_call_sources);
    drop(collector);

    Ok(RegionFacts {
        bounded_call_sources,
        cfg,
        regions,
        unknown_bounded_views,
        scoped_repoints,
        fact_reads,
    })
}

/// One local/source pair awaiting liveness solving, with initializer context for failures.
#[derive(Debug, Clone)]
struct BorrowCandidate {
    /// Local binding that retains the borrow, not the HIR ID of its binding statement.
    borrower: DefId,
    /// Immediate named storage root, without transitive non-view alias resolution.
    source: DefId,
    /// Field path on `source` (`[]` for whole-root or non-field projections).
    source_path: Vec<radix_lexer::Symbol>,
    /// Inferred access flavor; legality is checked later by `borrow.rs`.
    kind: RegionBorrowKind,
    /// Binding or initializer index in the collector's graph.
    start: CfgNodeId,
    /// Initializer identity retained for a missing-location error.
    hir_id: HirId,
    /// Initializer byte range, also used if its start cannot be recovered.
    span: Span,
}

/// Canonical intrinsic names whose results retain tensor storage instead of materializing it.
/// Callers must resolve the receiver's intrinsic row first; matching a source spelling is not
/// enough.
fn is_tensor_view_method(name: &str) -> bool {
    name == "__faber_glyph_transpose"
        || matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(name),
            Some(
                radix_intrinsics::IntrinsicId::Slice
                    | radix_intrinsics::IntrinsicId::Shift
                    | radix_intrinsics::IntrinsicId::Transpose
                    | radix_intrinsics::IntrinsicId::Reshape
                    | radix_intrinsics::IntrinsicId::Expanded
                    | radix_intrinsics::IntrinsicId::Edge
            )
        )
}

/// Test the analyzed outer value type after peeling an access marker; absent types are not views.
fn has_tensor_value_type(expression: &HirExpression, types: &TypeTable) -> bool {
    expression.ty.is_some_and(|ty| {
        let (_, inner) = types.peel_access_marker(ty);
        matches!(
            types.get(inner),
            crate::Type::Tensor(_, _) | crate::Type::Matrix(_, _)
        )
    })
}

/// Recognize view-producing intrinsic calls, recorded aliases, and supported value wrappers.
///
/// Branches and defaults use a may-alias rule: one view-valued alternative suffices. Most wrappers
/// require a tensor/matrix result type so unrelated operations do not inherit view behavior.
fn is_tensor_view_expr(
    expression: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
    aliases: &FxHashMap<DefId, FxHashSet<DefId>>,
) -> bool {
    if super::tensor_window::leading_axis_receiver(expression, types).is_some()
        || super::tensor_window::sized_slice_receiver(expression, types, interner).is_some()
    {
        return true;
    }
    match &expression.kind {
        HirExpressionKind::Path(def_id) => aliases.contains_key(def_id),
        HirExpressionKind::MethodCall(receiver, method, _, args, _) => receiver
            .ty
            .zip(interner.strings().get(method.0 as usize))
            .and_then(|(ty, name)| lookup_method_for_type_id(ty, types, name, args.len()))
            .is_some_and(|entry| is_tensor_view_method(entry.faber_name)),
        HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
            if has_tensor_value_type(expression, types) =>
        {
            is_tensor_view_expr(object, types, interner, aliases)
        }
        HirExpressionKind::Block(block) if has_tensor_value_type(expression, types) => block
            .expr
            .as_deref()
            .is_some_and(|expr| is_tensor_view_expr(expr, types, interner, aliases)),
        HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right)
            if has_tensor_value_type(expression, types) =>
        {
            is_tensor_view_expr(left, types, interner, aliases)
                || is_tensor_view_expr(right, types, interner, aliases)
        }
        HirExpressionKind::If {
            then_block,
            else_block,
            ..
        } if has_tensor_value_type(expression, types) => {
            then_block
                .expr
                .as_deref()
                .is_some_and(|expr| is_tensor_view_expr(expr, types, interner, aliases))
                || else_block.as_ref().is_some_and(|block| {
                    block
                        .expr
                        .as_deref()
                        .is_some_and(|expr| is_tensor_view_expr(expr, types, interner, aliases))
                })
        }
        HirExpressionKind::CallDefault { body, default, .. }
            if has_tensor_value_type(expression, types) =>
        {
            body.expr
                .as_deref()
                .is_some_and(|expr| is_tensor_view_expr(expr, types, interner, aliases))
                || is_tensor_view_expr(default, types, interner, aliases)
        }
        HirExpressionKind::Ascribe { source, .. }
        | HirExpressionKind::Conversion { source, .. }
            if has_tensor_value_type(expression, types) =>
        {
            is_tensor_view_expr(source, types, interner, aliases)
        }
        _ => false,
    }
}

/// Collect possible retained storage roots, unioning branch alternatives and following aliases.
///
/// A view call with no earlier alias root falls back to its receiver's definition root. An empty
/// set means no root was recovered, not proof that the expression owns fresh storage.
fn tensor_view_roots(
    expression: &HirExpression,
    types: &TypeTable,
    interner: &Interner,
    aliases: &FxHashMap<DefId, FxHashSet<DefId>>,
) -> FxHashSet<DefId> {
    match &expression.kind {
        HirExpressionKind::Path(def_id) => aliases.get(def_id).cloned().unwrap_or_default(),
        HirExpressionKind::MethodCall(receiver, _, _, _, _)
        | HirExpressionKind::Index(receiver, _)
            if is_tensor_view_expr(expression, types, interner, aliases) =>
        {
            let mut roots = tensor_view_roots(receiver, types, interner, aliases);
            if roots.is_empty()
                && let Some(root) = root_def_id(receiver)
            {
                roots.insert(root);
            }
            roots
        }
        HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value)
        | HirExpressionKind::Block(HirBlock {
            expr: Some(object), ..
        }) => tensor_view_roots(object, types, interner, aliases),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object)
        | HirExpressionKind::NonNull(object, _) => {
            tensor_view_roots(object, types, interner, aliases)
        }
        HirExpressionKind::Binary(radix_hir::HirBinOp::Coalesce, left, right) => {
            let mut roots = tensor_view_roots(left, types, interner, aliases);
            roots.extend(tensor_view_roots(right, types, interner, aliases));
            roots
        }
        HirExpressionKind::If {
            then_block,
            else_block,
            ..
        } => {
            let mut roots = then_block
                .expr
                .as_deref()
                .map(|expr| tensor_view_roots(expr, types, interner, aliases))
                .unwrap_or_default();
            if let Some(expr) = else_block.as_ref().and_then(|block| block.expr.as_deref()) {
                roots.extend(tensor_view_roots(expr, types, interner, aliases));
            }
            roots
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            let mut roots = body
                .expr
                .as_deref()
                .map(|expr| tensor_view_roots(expr, types, interner, aliases))
                .unwrap_or_default();
            roots.extend(tensor_view_roots(default, types, interner, aliases));
            roots
        }
        HirExpressionKind::Ascribe { source, .. }
        | HirExpressionKind::Conversion { source, .. } => {
            tensor_view_roots(source, types, interner, aliases)
        }
        _ => FxHashSet::default(),
    }
}

/// The body of an expression that runs as its own CFG component, plus the
/// operand expressions that still evaluate in the enclosing flow.
///
/// The body runs outside the surrounding expression's ordinary sequencing. Its path references
/// still receive a use anchor at the definition site, while operand expressions retain their
/// enclosing-flow evaluation locations. The CFG builder must classify the same component shapes.
struct SeparateComponent<'a> {
    /// Operands in source evaluation order; empty for closures and compile-time bodies.
    operands: Vec<&'a HirExpression>,
    /// Executable subtree whose uses need both their own locations and an enclosing anchor.
    body: ComponentBody<'a>,
}

/// Borrowed body shape used to reuse the HIR visitor without copying executable trees.
enum ComponentBody<'a> {
    /// Closure or compile-time expression body, including any nested blocks.
    Expr(&'a HirExpression),
    /// Statement-bearing reduction, scan, or sort lane body.
    Block(&'a HirBlock),
}

/// Separate deferred/lane bodies from operands evaluated at the enclosing definition site.
fn separate_component(kind: &HirExpressionKind) -> Option<SeparateComponent<'_>> {
    match kind {
        HirExpressionKind::Closure(_, _, _, body) | HirExpressionKind::Comptime(body) => {
            Some(SeparateComponent {
                operands: Vec::new(),
                body: ComponentBody::Expr(body),
            })
        }
        HirExpressionKind::Reduction {
            source,
            lockstep,
            group,
            body: Some(body),
            identity,
            ..
        } => {
            let mut operands = vec![&**source];
            operands.extend(lockstep.iter().map(|extra| &extra.source));
            if let Some(group) = group {
                operands.push(group);
            }
            if let Some(identity) = identity {
                operands.push(identity);
            }
            Some(SeparateComponent {
                operands,
                body: ComponentBody::Block(body),
            })
        }
        HirExpressionKind::Scan {
            source,
            group,
            body,
            ..
        } => {
            let mut operands = vec![&**source];
            if let Some(group) = group {
                operands.push(group);
            }
            Some(SeparateComponent {
                operands,
                body: ComponentBody::Block(body),
            })
        }
        HirExpressionKind::Sort {
            source,
            body: Some(body),
            ..
        } => Some(SeparateComponent {
            operands: vec![&**source],
            body: ComponentBody::Block(body),
        }),
        _ => None,
    }
}

/// Translate HIR traversal into borrow starts, definition uses, and per-source kill locations.
///
/// The location stack supplies ambient nodes for value subexpressions coalesced by the CFG builder.
/// Tensor aliases are recorded as locals are visited; this is not a separate alias-flow fixpoint.
struct EventCollector<'a> {
    cfg: &'a HirCfg,
    types: &'a TypeTable,
    access_facts: &'a AccessFactTable,
    interner: &'a Interner,
    bounded_call_sources: BoundedCalls,
    /// Previously encountered view-valued locals mapped to every recovered storage root.
    tensor_view_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Bounded reference views and their original storage roots.
    bounded_view_roots: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Synthetic local origins represent temporary alternatives, not storage borrows.
    unknown_bounded_origins: FxHashSet<DefId>,
    /// Whole assignments that overwrite a bounded view, including ones with no known source.
    repoint_sites: FxHashMap<DefId, FxHashSet<CfgNodeId>>,
    /// Nesting depth inside branching or looping control flow (`0` for straight-line statements).
    control_depth: u32,
    /// One pending region per local/source pair, including multiple roots for a conditional view.
    borrows: Vec<BorrowCandidate>,
    /// Path references and enclosing-site anchors, not restricted to definitions that borrow.
    uses: FxHashMap<DefId, Vec<CfgNodeId>>,
    /// Located dead-source events; each source's node list is sorted and deduplicated at creation.
    source_kills: FxHashMap<DefId, Vec<CfgNodeId>>,
    /// Ambient graph locations for value subexpressions that do not have dedicated nodes.
    locations: Vec<CfgNodeId>,
    /// Dead-source row count plus two freshness queries per initialized local, even non-borrowers.
    fact_reads: usize,
    /// First borrow candidate whose start had no CFG location, kept to fail
    /// the whole run closed (SEM008) instead of dropping the candidate.
    missing_location: Option<RegionError>,
}

impl<'a> EventCollector<'a> {
    /// Index only dead-source events with explicit HIR sites that the graph can locate. Scope-end
    /// rows lack such an ID and do not become kills; all rows still count in `fact_reads`.
    fn new(
        cfg: &'a HirCfg,
        types: &'a TypeTable,
        access_facts: &'a AccessFactTable,
        interner: &'a Interner,
        bounded_call_sources: BoundedCalls,
    ) -> Self {
        let mut source_kills: FxHashMap<DefId, Vec<CfgNodeId>> = FxHashMap::default();
        for fact in access_facts.dead_sources() {
            if let Some(site) = fact.site
                && let Some(node) = cfg.node_for_hir_id(site)
            {
                source_kills.entry(fact.source).or_default().push(node);
            }
        }
        for nodes in source_kills.values_mut() {
            nodes.sort_unstable();
            nodes.dedup();
        }
        Self {
            cfg,
            types,
            access_facts,
            interner,
            bounded_call_sources,
            tensor_view_roots: FxHashMap::default(),
            bounded_view_roots: FxHashMap::default(),
            unknown_bounded_origins: FxHashSet::default(),
            repoint_sites: FxHashMap::default(),
            control_depth: 0,
            borrows: Vec::new(),
            uses: FxHashMap::default(),
            source_kills,
            locations: Vec::new(),
            fact_reads: access_facts.dead_source_count(),
            missing_location: None,
        }
    }

    /// Walk a separate-component body (a closure or lane body), then anchor
    /// every name it used at the component's definition site.
    ///
    /// The component's uses live in a separately constructed part of the CFG, so a borrow used
    /// only inside it would otherwise look dead in the enclosing flow between its binding and
    /// this site. Anchoring a use at creation keeps that part of the region live without inventing
    /// interprocedural execution edges. This anchor alone does not track the value after creation
    /// or extend a capture's lifetime through later calls.
    ///
    /// The anchor applies to every name whose use count grew, including one
    /// whose first recorded use is inside the component: without that, a
    /// first-use-in-component borrower kept no use in the enclosing flow and
    /// a conflicting write between its bind and the capture passed silently.
    fn visit_separate_component(
        &mut self,
        component: SeparateComponent<'_>,
        site: Option<CfgNodeId>,
    ) {
        for operand in component.operands {
            self.visit_expr(operand);
        }
        let before: FxHashMap<DefId, usize> = self
            .uses
            .iter()
            .map(|(def_id, nodes)| (*def_id, nodes.len()))
            .collect();
        match component.body {
            ComponentBody::Expr(body) => self.visit_expr(body),
            ComponentBody::Block(body) => self.visit_block(body),
        }
        let Some(site) = site else {
            return;
        };
        let anchored: Vec<DefId> = self
            .uses
            .iter()
            .filter(|(def_id, nodes)| nodes.len() > before.get(*def_id).copied().unwrap_or(0))
            .map(|(&def_id, _)| def_id)
            .collect();
        for def_id in anchored {
            self.uses.entry(def_id).or_default().push(site);
        }
    }

    /// Derive zero or more local/source borrow candidates before visiting the initializer's uses.
    ///
    /// Uninitialized locals and unrooted marked initializers have no candidate. View roots take
    /// shared-borrow precedence over a marked local type; otherwise the type precedes an explicit
    /// reference flavor. Failure to locate a recognized candidate is retained for whole-run
    /// refusal.
    fn collect_local(&mut self, statement: &HirStatement, local: &HirLocal) {
        let Some(init) = &local.init else {
            return;
        };
        self.fact_reads += 2;
        let _initializer_fact = self.access_facts.expression(init.id);
        let _binding_fact = self.access_facts.binding(local.def_id);

        let bounded_roots = local
            .ty
            .filter(|ty| {
                self.types.is_bounded_buffer(*ty)
                    || tracked_ref_view(self.types, *ty)
                    || tracked_text_ref(self.types, *ty)
            })
            .and_then(|ty| {
                let is_ref = self.types.is_ref_view(ty);
                let places = if is_ref {
                    bounded_places_with_calls(init, &self.bounded_call_sources, true)
                        .unwrap_or_default()
                } else {
                    bounded_places_with_calls(init, &self.bounded_call_sources, false)?
                };
                let mut roots = FxHashSet::default();
                if is_ref
                    && bounded_places_with_calls(init, &self.bounded_call_sources, false).is_none()
                {
                    self.unknown_bounded_origins.insert(local.def_id);
                    roots.insert(local.def_id);
                }
                for (root, _) in places {
                    if let Some(inherited) = self.bounded_view_roots.get(&root) {
                        roots.extend(inherited.iter().copied());
                    } else if is_ref {
                        roots.insert(root);
                    } else {
                        return None;
                    }
                }
                if is_ref || (!local.mutable && self.types.peel_access_marker(ty).0.is_none()) {
                    Some(roots)
                } else {
                    None
                }
            });
        if let Some(roots) = &bounded_roots {
            self.bounded_view_roots.insert(local.def_id, roots.clone());
        }

        let view_roots =
            if is_tensor_view_expr(init, self.types, self.interner, &self.tensor_view_roots) {
                tensor_view_roots(init, self.types, self.interner, &self.tensor_view_roots)
            } else {
                FxHashSet::default()
            };
        if !view_roots.is_empty() {
            self.tensor_view_roots
                .insert(local.def_id, view_roots.clone());
        }
        let direct_bounded_source = bounded_roots.as_ref().and_then(|roots| {
            let source = root_place(init).or_else(|| {
                if !local
                    .ty
                    .is_some_and(|ty| unbounded_byte_ref(self.types, ty))
                {
                    return None;
                }
                let places = bounded_places_with_calls(init, &self.bounded_call_sources, false)?;
                let [place] = places.try_into().ok()?;
                Some(place)
            })?;
            (roots.len() == 1 && roots.contains(&source.0)).then_some(source)
        });
        let view_roots = bounded_roots.unwrap_or(view_roots);
        let kind = (!view_roots.is_empty())
            .then_some(RegionBorrowKind::Shared)
            .or_else(|| {
                local
                    .ty
                    .and_then(|ty| self.types.peel_access_marker(ty).0)
                    .and_then(region_kind)
            });
        let explicit_kind = match &init.kind {
            HirExpressionKind::Ref(ref_kind, _) => Some(match ref_kind {
                radix_hir::HirRefKind::Shared => RegionBorrowKind::Shared,
                radix_hir::HirRefKind::Mutable => RegionBorrowKind::Mutable,
            }),
            _ => None,
        };
        let Some(kind) = kind.or(explicit_kind) else {
            return;
        };
        let sources: Vec<(DefId, Vec<radix_lexer::Symbol>)> =
            if let Some(source) = direct_bounded_source {
                vec![source]
            } else if view_roots.is_empty() {
                let Some(source) = root_place(init) else {
                    return;
                };
                vec![source]
            } else {
                view_roots
                    .into_iter()
                    .map(|root| (root, Vec::new()))
                    .collect()
            };
        let start = self
            .cfg
            .node_for_hir_id(statement.id)
            .or_else(|| self.cfg.node_for_hir_id(init.id));
        let Some(start) = start else {
            // Fail closed: a borrow the engine cannot anchor must not lose
            // its facts silently. Recording the gap makes the whole run
            // return `RegionError::MissingLocation`, which the driver maps
            // to the named SEM008 `region_facts_not_built` diagnostic
            // instead of quietly keeping the block-scope approximation.
            if self.missing_location.is_none() {
                self.missing_location = Some(RegionError::MissingLocation {
                    hir_id: init.id,
                    span: init.span,
                });
            }
            return;
        };
        for (source, source_path) in sources {
            if self.unknown_bounded_origins.contains(&source) {
                continue;
            }
            self.borrows.push(BorrowCandidate {
                borrower: local.def_id,
                source,
                source_path,
                kind,
                start,
                hir_id: init.id,
                span: init.span,
            });
        }
    }

    /// Recognize a whole-binding target whose type is a bounded-buffer `ref` view.
    ///
    /// Gated on bounded buffers so genus and unbounded `ref` cursors keep their existing behavior.
    fn bounded_ref_assign_target(&self, target: &HirExpression) -> Option<DefId> {
        let HirExpressionKind::Path(def_id) = &target.kind else {
            return None;
        };
        let ty = target.ty?;
        tracked_ref_view(self.types, ty).then_some(*def_id)
    }

    /// Record assignment-created shared borrow candidates when re-pointing a bounded `ref` view.
    ///
    /// Inherits `bounded_view_roots` when `value` is itself a bounded `ref` view, updates
    /// `bounded_view_roots` (replacing straight-line or unioning under nested control flow), and
    /// records `start` as a re-point node for `borrower`.
    fn collect_bounded_ref_assign(
        &mut self,
        expression: &HirExpression,
        borrower: DefId,
        value: &HirExpression,
        node: Option<CfgNodeId>,
    ) {
        let places =
            bounded_places_with_calls(value, &self.bounded_call_sources, true).unwrap_or_default();
        let Some(start) = node else {
            if self.missing_location.is_none() {
                self.missing_location = Some(RegionError::MissingLocation {
                    hir_id: expression.id,
                    span: expression.span,
                });
            }
            return;
        };
        let mut roots = FxHashSet::default();
        if bounded_places_with_calls(value, &self.bounded_call_sources, false).is_none() {
            self.unknown_bounded_origins.insert(borrower);
            roots.insert(borrower);
        }
        let mut sources = Vec::new();
        for (root, path) in places {
            if let Some(inherited) = self.bounded_view_roots.get(&root) {
                for &source in inherited {
                    roots.insert(source);
                    sources.push((source, Vec::new()));
                }
            } else {
                roots.insert(root);
                sources.push((root, path));
            }
        }
        if self.control_depth == 0 {
            self.bounded_view_roots.insert(borrower, roots.clone());
        } else {
            self.bounded_view_roots
                .entry(borrower)
                .or_default()
                .extend(roots.iter().copied());
        }
        sources.sort_unstable_by_key(|(source, _)| source.0);
        sources.dedup();
        self.repoint_sites
            .entry(borrower)
            .or_default()
            .insert(start);
        for (source, source_path) in sources {
            if self.unknown_bounded_origins.contains(&source) {
                continue;
            }
            self.borrows.push(BorrowCandidate {
                borrower,
                source,
                source_path,
                kind: RegionBorrowKind::Shared,
                start,
                hir_id: expression.id,
                span: expression.span,
            });
        }
    }

    /// Seed bounded-buffer `ref` parameters so loop-carried root propagation retains the
    /// parameter's own root when a loop re-points it alongside another view.
    fn seed_bounded_ref_param(&mut self, param: &HirParam) {
        if tracked_ref_view(self.types, param.ty) {
            self.bounded_view_roots
                .entry(param.def_id)
                .or_default()
                .insert(param.def_id);
        }
    }
}

/// One bounded-view root transfer inside a loop body, from either a local binding or a whole
/// assignment targeting a bounded `ref` view.
struct BoundedViewTransfer {
    dest: DefId,
    source: DefId,
    source_path: Vec<radix_lexer::Symbol>,
    explicit_ref: bool,
    unknown: bool,
}

/// Collect bounded-view root transfers inside a loop body without descending into separate
/// closure or comptime components.
struct BoundedViewTransferCollector<'a> {
    types: &'a TypeTable,
    calls: Option<&'a BoundedCalls>,
    transfers: Vec<BoundedViewTransfer>,
}

impl BoundedViewTransferCollector<'_> {
    fn places(
        &self,
        expr: &HirExpression,
        partial: bool,
    ) -> Option<Vec<(DefId, Vec<radix_lexer::Symbol>)>> {
        if let Some(calls) = self.calls {
            bounded_places_with_calls(expr, calls, partial)
        } else if partial {
            bounded_ref_known_places(expr)
        } else {
            bounded_ref_places(expr)
        }
    }
}

impl HirVisitor for BoundedViewTransferCollector<'_> {
    fn visit_stmt(&mut self, statement: &HirStatement) {
        if let HirStatementKind::Local(local) = &statement.kind
            && let Some(init) = &local.init
            && let Some(ty) = local.ty.filter(|ty| {
                self.types.is_bounded_buffer(*ty)
                    || tracked_ref_view(self.types, *ty)
                    || tracked_text_ref(self.types, *ty)
            })
        {
            let places = if self.types.is_ref_view(ty) {
                self.places(init, true)
            } else {
                self.places(init, false)
            }
            .unwrap_or_default();
            let explicit_ref = self.types.is_ref_view(ty);
            let unmarked_immutable =
                !local.mutable && self.types.peel_access_marker(ty).0.is_none();
            if explicit_ref || unmarked_immutable {
                if explicit_ref && self.places(init, false).is_none() {
                    self.transfers.push(BoundedViewTransfer {
                        dest: local.def_id,
                        source: local.def_id,
                        source_path: Vec::new(),
                        explicit_ref: true,
                        unknown: true,
                    });
                }
                for (source, source_path) in places {
                    self.transfers.push(BoundedViewTransfer {
                        dest: local.def_id,
                        source,
                        source_path,
                        explicit_ref,
                        unknown: false,
                    });
                }
            }
        }
        walk_stmt(self, statement);
    }

    fn visit_expr(&mut self, expression: &HirExpression) {
        if matches!(
            expression.kind,
            HirExpressionKind::Closure(..) | HirExpressionKind::Comptime(..)
        ) {
            return;
        }
        if let HirExpressionKind::Assign(target, value) = &expression.kind
            && let HirExpressionKind::Path(dest) = &target.kind
            && target.ty.is_some_and(|ty| tracked_ref_view(self.types, ty))
        {
            let places = self.places(value, true).unwrap_or_default();
            if self.places(value, false).is_none() {
                self.transfers.push(BoundedViewTransfer {
                    dest: *dest,
                    source: *dest,
                    source_path: Vec::new(),
                    explicit_ref: true,
                    unknown: true,
                });
            }
            for (source, source_path) in places {
                self.transfers.push(BoundedViewTransfer {
                    dest: *dest,
                    source,
                    source_path,
                    explicit_ref: true,
                    unknown: false,
                });
            }
        }
        walk_expr(self, expression);
    }
}

/// Propagate `bounded_view_roots` across loop iterations to a monotone fixpoint.
///
/// A single source-order walk misses loop-carried re-points such as `v ← cur; cur ← b`: on
/// iteration 2, `v` can inherit `b` from `cur`. Running this fixpoint before traversing a loop
/// body ensures both region candidate collection and the borrow checker's mirrored alias table
/// observe every root reachable across iterations.
///
/// Returns the newly added `(borrower, source, source_path)` pairs in deterministic order so the
/// borrow checker can pre-register loop-carried borrows for outer-scoped bindings.
pub(super) fn propagate_loop_bounded_view_roots(
    body: &HirBlock,
    types: &TypeTable,
    bounded_view_roots: &mut FxHashMap<DefId, FxHashSet<DefId>>,
    calls: Option<&BoundedCalls>,
) -> Vec<(DefId, DefId, Vec<radix_lexer::Symbol>)> {
    let mut collector = BoundedViewTransferCollector {
        types,
        calls,
        transfers: Vec::new(),
    };
    collector.visit_block(body);
    if collector.transfers.is_empty() {
        return Vec::new();
    }

    let unknown_origins: FxHashSet<_> = collector
        .transfers
        .iter()
        .filter(|transfer| transfer.unknown)
        .map(|transfer| transfer.dest)
        .collect();
    let mut added: Vec<(DefId, DefId, Vec<radix_lexer::Symbol>)> = Vec::new();
    loop {
        let mut changed = false;
        for transfer in &collector.transfers {
            let propagated: Vec<(DefId, Vec<radix_lexer::Symbol>)> = if transfer.unknown {
                vec![(transfer.dest, Vec::new())]
            } else if let Some(inherited) = bounded_view_roots.get(&transfer.source) {
                let mut roots: Vec<DefId> = inherited.iter().copied().collect();
                roots.sort_unstable_by_key(|def_id| def_id.0);
                roots.into_iter().map(|root| (root, Vec::new())).collect()
            } else if transfer.explicit_ref {
                vec![(transfer.source, transfer.source_path.clone())]
            } else {
                continue;
            };
            let entry = bounded_view_roots.entry(transfer.dest).or_default();
            for (root, path) in propagated {
                if entry.insert(root) {
                    if !unknown_origins.contains(&root) {
                        added.push((transfer.dest, root, path));
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    added
}

/// Whether `kind` introduces conditional or repeated execution where an inner assignment may not
/// execute on every path.
fn is_branching_expr(kind: &HirExpressionKind) -> bool {
    matches!(
        kind,
        HirExpressionKind::If { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(..)
            | HirExpressionKind::CallDefault { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::MapFields { .. }
    )
}

impl HirVisitor for EventCollector<'_> {
    fn visit_param(&mut self, param: &HirParam) {
        self.seed_bounded_ref_param(param);
        self.visit_def(param.def_id, param.name);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    /// Establish candidates before walking initializer uses, then provide the statement as the
    /// ambient location for children whose value evaluation has been coalesced by the CFG.
    fn visit_stmt(&mut self, statement: &HirStatement) {
        if let HirStatementKind::Local(local) = &statement.kind {
            self.collect_local(statement, local);
        }
        let nested_guard = matches!(statement.kind, HirStatementKind::Guard(_));
        if nested_guard {
            self.control_depth += 1;
        }
        if let Some(node) = self.cfg.node_for_hir_id(statement.id) {
            self.locations.push(node);
            walk_stmt(self, statement);
            self.locations.pop();
        } else {
            walk_stmt(self, statement);
        }
        if nested_guard {
            self.control_depth -= 1;
        }
    }

    /// Prefer an expression's own graph location; a missing value-child node inherits the stack's
    /// nearest location. Separate components need capture anchoring instead of an ordinary walk.
    fn visit_expr(&mut self, expression: &HirExpression) {
        let node = self
            .cfg
            .node_for_hir_id(expression.id)
            .or_else(|| self.locations.last().copied());
        if let HirExpressionKind::Closure(params, _, _, _) = &expression.kind {
            for param in params {
                self.seed_bounded_ref_param(param);
            }
        }
        if let Some(component) = separate_component(&expression.kind) {
            self.visit_separate_component(component, node);
            return;
        }
        // Whole assignment to a bounded `ref` view re-points the binding without reading its
        // previous target: skip recording the overwritten LHS path as a read use while walking the
        // RHS normally (so `cur ← cur` still records the RHS read).
        if let HirExpressionKind::Assign(target, value) = &expression.kind
            && let Some(borrower) = self.bounded_ref_assign_target(target)
        {
            self.collect_bounded_ref_assign(expression, borrower, value, node);
            if let Some(node) = node {
                self.locations.push(node);
                self.visit_expr(value);
                self.locations.pop();
            } else {
                self.visit_expr(value);
            }
            return;
        }
        let loop_body = match &expression.kind {
            HirExpressionKind::For { body, .. }
            | HirExpressionKind::ForLockstep { body, .. }
            | HirExpressionKind::ForRange { body, .. } => Some(body),
            _ => None,
        };
        if let Some(body) = loop_body {
            propagate_loop_bounded_view_roots(
                body,
                self.types,
                &mut self.bounded_view_roots,
                Some(&self.bounded_call_sources),
            );
        }
        // A source loop re-enters its header every iteration to fetch the
        // next element from each source, so a borrower named in a source
        // stays live across the whole body: anchor a use of each source's
        // root at the loop header (the loop expression's first graph node).
        // Without it, a write to the borrowed source inside the body sees no
        // later use and passes even though the iteration still reads through
        // the view. The header is the first node carrying the loop's HIR id.
        let header_uses: Vec<DefId> = match &expression.kind {
            HirExpressionKind::For { iter, .. } => root_def_id(iter).into_iter().collect(),
            HirExpressionKind::ForLockstep { sources, .. }
            | HirExpressionKind::ForRange {
                ranges: sources, ..
            } => sources.iter().filter_map(root_def_id).collect(),
            _ => Vec::new(),
        };
        if let Some(header) = self.cfg.node_for_hir_id(expression.id) {
            for def_id in header_uses {
                self.uses.entry(def_id).or_default().push(header);
            }
        }
        if let HirExpressionKind::Path(def_id) = &expression.kind
            && let Some(node) = node
        {
            self.uses.entry(*def_id).or_default().push(node);
        }
        let branching = is_branching_expr(&expression.kind);
        if branching {
            self.control_depth += 1;
        }
        if let Some(node) = node {
            self.locations.push(node);
            walk_expr(self, expression);
            self.locations.pop();
        } else {
            walk_expr(self, expression);
        }
        if branching {
            self.control_depth -= 1;
        }
    }
}

/// Backward may-live fixpoint from the borrower's uses.
///
/// A node is live when a use is reachable from it without re-entering the
/// binding statement (each re-entry re-establishes the borrow, killing the
/// previous region) and without passing a dead-source kill. Loop back-edges
/// therefore keep a condition-resident borrow live around the cycle while a
/// body-local borrow released before a back-edge stays dead at later writes.
///
/// All edge kinds participate. Cutoffs apply to predecessors, not to use seeds: a use at a kill
/// node is retained, and the binding cutoff takes precedence over a kill at that same node. There
/// is no reachability or dominance filter. With a finite graph, each non-start node is queued at
/// most once after its initial use seeds, and the result is sorted for membership queries.
fn solve_live_nodes(
    cfg: &HirCfg,
    start: CfgNodeId,
    uses: &[CfgNodeId],
    source_kills: &[CfgNodeId],
) -> Vec<CfgNodeId> {
    let kills: FxHashSet<CfgNodeId> = source_kills.iter().copied().collect();
    // The seeds are uses, not the binding: an unused borrow has an empty live set. Every use is
    // retained, including those in separate components; propagation can only follow actual edges.
    let mut live: FxHashSet<CfgNodeId> = uses.iter().copied().collect();
    let mut queue: VecDeque<_> = uses.iter().copied().collect();

    while let Some(node) = queue.pop_front() {
        for edge in cfg.predecessors(node) {
            let predecessor = edge.from;
            if predecessor == start {
                // The binding re-establishes the borrow: live at the binding,
                // but its predecessors (the previous iteration) are not.
                live.insert(start);
                continue;
            }
            if kills.contains(&predecessor) || !live.insert(predecessor) {
                continue;
            }
            queue.push_back(predecessor);
        }
    }

    let mut nodes: Vec<_> = live.into_iter().collect();
    nodes.sort_unstable();
    nodes
}

/// Whether this definition can reach a use after crossing the source's scope boundary.
///
/// Check the reaching value independently of dead-source kills: ending the backing storage does
/// not make a later read legal. Once outside the scope, re-entering it (e.g. on a loop back edge)
/// cannot revive the previous instance of the source. A rebind kills the old value after its RHS.
fn repoint_crosses_source_scope(
    cfg: &HirCfg,
    start: CfgNodeId,
    uses: &[CfgNodeId],
    defs: &FxHashSet<CfgNodeId>,
    scope: &std::ops::Range<usize>,
) -> bool {
    let mut seen = FxHashSet::default();
    let mut pending = vec![(start, !scope.contains(&start.0))];
    while let Some((node, exited)) = pending.pop() {
        for edge in cfg.successors(node) {
            let next = edge.to;
            let exited = exited || !scope.contains(&next.0);
            if exited && uses.contains(&next) {
                return true;
            }
            if !defs.contains(&next) && seen.insert((next, exited)) {
                pending.push((next, exited));
            }
        }
    }
    false
}

/// Reaching-definition-scoped backward may-live fixpoint for a re-pointable borrower.
///
/// Intersects forward reachability from `start` (stopping after any other definition in
/// `borrower_defs` or any dead-source kill) with backward may-liveness from the uses reached by
/// `start`. Uses evaluated at an overwriting node itself (such as `cur` on the RHS of `cur ← cur`)
/// remain reachable for the prior definition without leaking past the overwrite.
fn solve_live_nodes_repointed(
    cfg: &HirCfg,
    start: CfgNodeId,
    uses: &[CfgNodeId],
    source_kills: &[CfgNodeId],
    borrower_defs: &FxHashSet<CfgNodeId>,
) -> Vec<CfgNodeId> {
    let kills: FxHashSet<CfgNodeId> = source_kills.iter().copied().collect();
    let mut reachable: FxHashSet<CfgNodeId> = FxHashSet::default();
    let mut forward = VecDeque::new();
    reachable.insert(start);
    forward.push_back(start);

    while let Some(node) = forward.pop_front() {
        for edge in cfg.successors(node) {
            let succ = edge.to;
            if !reachable.insert(succ) {
                continue;
            }
            if (succ != start && borrower_defs.contains(&succ)) || kills.contains(&succ) {
                continue;
            }
            forward.push_back(succ);
        }
    }

    let active_uses: Vec<CfgNodeId> = uses
        .iter()
        .copied()
        .filter(|node| reachable.contains(node))
        .collect();
    let mut live: FxHashSet<CfgNodeId> = active_uses.iter().copied().collect();
    let mut queue: VecDeque<_> = active_uses.into_iter().collect();

    while let Some(node) = queue.pop_front() {
        for edge in cfg.predecessors(node) {
            let predecessor = edge.from;
            if predecessor == start {
                live.insert(start);
                continue;
            }
            if !reachable.contains(&predecessor)
                || borrower_defs.contains(&predecessor)
                || kills.contains(&predecessor)
                || !live.insert(predecessor)
            {
                continue;
            }
            queue.push_back(predecessor);
        }
    }

    let mut nodes: Vec<_> = live.into_iter().collect();
    nodes.sort_unstable();
    nodes
}

/// Only `ref` and `mut` access markers introduce borrowed regions; ownership markers do not.
fn region_kind(marker: AccessMarker) -> Option<RegionBorrowKind> {
    match marker {
        AccessMarker::Ref => Some(RegionBorrowKind::Shared),
        AccessMarker::Mut => Some(RegionBorrowKind::Mutable),
        AccessMarker::Own | AccessMarker::Copy => None,
    }
}

fn strict_place_key(expression: &HirExpression) -> Option<(DefId, Vec<radix_lexer::Symbol>)> {
    match &expression.kind {
        HirExpressionKind::Path(def_id) => Some((*def_id, Vec::new())),
        HirExpressionKind::Field(object, name) => {
            let (root, mut path) = strict_place_key(object)?;
            path.push(*name);
            Some((root, path))
        }
        HirExpressionKind::Ref(_, object) => strict_place_key(object),
        _ => None,
    }
}

/// Map an origin summary onto the actual inputs. An omitted optional input
/// supplies no caller place; it must not hide the other inputs in a partial
/// summary. Complete escape proof still requires every origin to resolve.
fn bounded_call_actuals<'a>(
    summary: &BoundedCallSources,
    args: &'a [radix_hir::HirCallArg],
    receiver: Option<&'a HirExpression>,
    partial: bool,
) -> Option<Vec<&'a HirExpression>> {
    if !summary.complete && !partial {
        return None;
    }
    let mut ordered: Vec<_> = summary.indexes.iter().copied().collect();
    ordered.sort_unstable();
    let mut places = Vec::new();
    for index in ordered {
        let actual = if index == super::borrow::RECEIVER_ORIGIN {
            receiver
        } else {
            args.get(index).map(|arg| &arg.expr)
        };
        match actual {
            Some(actual) => places.push(actual),
            None if partial => {}
            None => return None,
        }
    }
    if !summary.complete {
        places.extend(receiver);
    }
    Some(places)
}

/// Resolve place alternatives, including proven local ref-returning calls. Incomplete
/// alternatives are retained only for freezing named sources, never for escape proof.
fn bounded_places_with_calls(
    expression: &HirExpression,
    calls: &BoundedCalls,
    partial: bool,
) -> Option<Vec<(DefId, Vec<radix_lexer::Symbol>)>> {
    if let Some(place) = root_place(expression) {
        return Some(vec![place]);
    }
    let children: Vec<&HirExpression> = match &expression.kind {
        HirExpressionKind::Call(callee, _, args, _) => {
            if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
                // Without a reliable positional mapping, every argument might
                // supply the result. These are freezes, never escape proof.
                if !partial {
                    return None;
                }
                args.iter().map(|arg| &arg.expr).collect()
            } else {
                let summary = match &callee.kind {
                    HirExpressionKind::Path(id) => calls.functions.get(id),
                    _ => None,
                };
                if let Some(summary) = summary {
                    bounded_call_actuals(summary, args, None, partial)?
                } else if partial {
                    // An indirect or opaque callee may return any borrowed actual.
                    // Keep their storage frozen, but do not use this as escape proof.
                    args.iter()
                        .enumerate()
                        .filter(|(index, _)| {
                            calls
                                .opaque_args
                                .get(&expression.id)
                                .is_none_or(|indices| indices.contains(index))
                        })
                        .map(|(_, arg)| &arg.expr)
                        .collect()
                } else {
                    return None;
                }
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            let summary = calls.methods.get(&expression.id);
            let named = args.iter().any(|arg| arg.spread || arg.name.is_some());
            if let Some(summary) = summary.filter(|_| !named) {
                bounded_call_actuals(summary, args, Some(receiver), partial)?
            } else if calls.view_methods.contains(&expression.id) {
                // Slice and other view intrinsics retain the receiver only.
                vec![receiver.as_ref()]
            } else if named || summary.is_none() {
                if !partial {
                    return None;
                }
                std::iter::once(receiver.as_ref())
                    .chain(
                        args.iter()
                            .enumerate()
                            .filter(|(index, _)| {
                                named
                                    || calls
                                        .opaque_args
                                        .get(&expression.id)
                                        .is_none_or(|indices| indices.contains(index))
                            })
                            .map(|(_, arg)| &arg.expr),
                    )
                    .collect()
            } else {
                return None;
            }
        }
        HirExpressionKind::CallDefault { body, default, .. }
            if body
                .statements
                .iter()
                .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass)) =>
        {
            let mut children = Vec::new();
            if let Some(expr) = body.expr.as_deref() {
                children.push(expr);
            }
            children.push(default);
            children
        }
        HirExpressionKind::Block(block)
            if block
                .statements
                .iter()
                .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass)) =>
        {
            vec![block.expr.as_deref()?]
        }
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(other),
            ..
        } if then_block
            .statements
            .iter()
            .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass))
            && other
                .statements
                .iter()
                .all(|stmt| matches!(stmt.kind, HirStatementKind::Pass)) =>
        {
            vec![then_block.expr.as_deref()?, other.expr.as_deref()?]
        }
        HirExpressionKind::Match { arms, .. } if !arms.is_empty() => {
            arms.iter().map(|arm| &arm.body).collect()
        }
        _ => return None,
    };
    let mut places = Vec::new();
    for child in children {
        match bounded_places_with_calls(child, calls, partial) {
            Some(found) => places.extend(found),
            None if partial => {}
            None => return None,
        }
    }
    (!places.is_empty()).then_some(places)
}

/// Collect known place alternatives without assigning a lifetime to temporary alternatives.
/// This preserves source freezes even when another conditional arm is not a place.
pub(super) fn bounded_ref_known_places(
    expression: &HirExpression,
) -> Option<Vec<(DefId, Vec<radix_lexer::Symbol>)>> {
    if let Some(places) = bounded_ref_places(expression) {
        return Some(places);
    }
    let mut places = Vec::new();
    match &expression.kind {
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(other),
            ..
        } => {
            for expr in [then_block.expr.as_deref(), other.expr.as_deref()]
                .into_iter()
                .flatten()
            {
                places.extend(bounded_ref_known_places(expr).unwrap_or_default());
            }
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            if let Some(expr) = body.expr.as_deref() {
                places.extend(bounded_ref_known_places(expr).unwrap_or_default());
            }
            places.extend(bounded_ref_known_places(default).unwrap_or_default());
        }
        HirExpressionKind::Block(block) => {
            places.extend(bounded_ref_known_places(block.expr.as_deref()?).unwrap_or_default());
        }
        HirExpressionKind::Match { arms, .. } => {
            for arm in arms {
                places.extend(bounded_ref_known_places(&arm.body).unwrap_or_default());
            }
        }
        _ => {}
    }
    (!places.is_empty()).then_some(places)
}

/// Named places selected by a bounded ref expression; conditions are not sources.
pub(super) fn bounded_ref_places(
    expression: &HirExpression,
) -> Option<Vec<(DefId, Vec<radix_lexer::Symbol>)>> {
    if let Some(place) = root_place(expression) {
        return Some(vec![place]);
    }
    match &expression.kind {
        HirExpressionKind::Block(block) => bounded_ref_places(block.expr.as_deref()?),
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(other),
            ..
        } => {
            let mut places = bounded_ref_places(then_block.expr.as_deref()?)?;
            places.extend(bounded_ref_places(other.expr.as_deref()?)?);
            Some(places)
        }
        HirExpressionKind::Match { arms, .. } if !arms.is_empty() => {
            let mut places = Vec::new();
            for arm in arms {
                places.extend(bounded_ref_places(&arm.body)?);
            }
            Some(places)
        }
        _ => None,
    }
}

fn root_place(expression: &HirExpression) -> Option<(DefId, Vec<radix_lexer::Symbol>)> {
    strict_place_key(expression).or_else(|| root_def_id(expression).map(|root| (root, Vec::new())))
}

/// Peel supported place/reference wrappers to one named storage root.
///
/// Calls, value blocks, optional suffixes, and other computed expressions return `None`; this
/// helper does not infer their provenance from types or callee signatures.
fn root_def_id(expression: &HirExpression) -> Option<DefId> {
    match &expression.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(object, _)
        | HirExpressionKind::Index(object, _)
        | HirExpressionKind::Deref(object)
        | HirExpressionKind::Ref(_, object) => root_def_id(object),
        _ => None,
    }
}
