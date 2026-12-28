//! Direct route, handler declaration, host contract, and transport operand facts.
//!
//! Keeps all five route/handler evidence roles explicitly distinct for downstream
//! reachability and pruning classification:
//! 1. Local `answer` / `@ ad` handler declarations (explicit registration, local
//!    override, or external-contract implementation, with declaring `DefId`).
//! 2. Host / external route contracts (kept strictly separate from executable calls).
//! 3. Static local-handler lookups (`runtime:invoke_static_route`,
//!    `runtime:has_static_route`), distinguishing literal vs runtime targets without
//!    implying arbitrary built-ins.
//! 4. Built-in operations (preserving authored spelling and normalized identity).
//! 5. Scoped external destinations (`@owner/pkg:...`) and transport destination
//!    operands passed to `faber:channel/call`, `faber:channel/open`, and
//!    `faber:mesh/call_async` (transport payload, not dynamic built-in selection).
//!
//! Ordinary string literals outside `HirExpressionKind::Route` never produce route
//! evidence. Unsupported or unestablished `Route` targets and operand forms emit
//! [`RouteEvidenceKind::Unresolved`] and mark [`IncompleteEvidenceReason::DynamicRoute`].

use super::routes_classify::{
    classify_route_expr, legacy_leaf_family, normalize_builtin_route, transport_destination_slots,
};
use super::table::DependencyFactTable;
use super::types::{
    DependencyEdgeProvenance, DependencyOwner, IncompleteEvidenceReason, OwnerDependencyRow,
};
use crate::Resolver;
use crate::file_interface::RouteHandlerKind;
use radix_hir::{
    DefId, HirAnnotation, HirExpression, HirId, HirItemKind, HirModule, HirPresentation,
};
use radix_lexer::{Interner, Symbol};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Canonical and authored spelling of a route, plus optional built-in leaf family.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RouteIdentity {
    /// Original authored route spelling (pre-alias expansion when available).
    pub authored: String,
    /// Alias-expanded or normalized canonical route identity.
    pub canonical: String,
    /// Built-in leaf family label (`"fs"`, `"stdio"`, `"channel"`, `"mesh"`, etc.)
    /// from [`radix_target::Leaf::from_route`], when recognized as a leaf built-in.
    pub leaf_family: Option<String>,
}

impl RouteIdentity {
    /// Build a route identity from authored and expanded route spellings.
    #[must_use]
    pub fn from_spellings(authored: &str, expanded: &str) -> Self {
        let leaf_family = radix_target::Leaf::from_route(expanded)
            .or_else(|| radix_target::Leaf::from_route(authored))
            .map(|leaf| leaf.as_str().to_owned())
            .or_else(|| legacy_leaf_family(expanded))
            .or_else(|| legacy_leaf_family(authored));
        let canonical = normalize_builtin_route(expanded).unwrap_or_else(|| expanded.to_owned());
        Self {
            authored: authored.to_owned(),
            canonical,
            leaf_family,
        }
    }
}

/// Classification of a local bodied `answer` / `@ ad` handler declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LocalHandlerRegistration {
    /// Explicit local bodied handler with no matching external contract or import.
    ExplicitRegistration,
    /// Local bodied handler overriding a same-file `external` contract or an
    /// imported non-external handler for the same canonical route.
    LocalOverride,
    /// Local bodied handler implementing an imported `external` host contract.
    ExternalContractImplementation,
}

/// Declared local `answer` / `@ ad` handler fact, indexed separately from calls.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LocalHandlerDeclaration {
    /// Owning callable key (always [`DependencyOwner::Function`]).
    pub owner: DependencyOwner,
    /// Local definition ID of the declaring handler function.
    pub def_id: DefId,
    /// Route identity (authored, canonical, and optional leaf family).
    pub route: RouteIdentity,
    /// Registration / override / external-implementation distinction.
    pub registration: LocalHandlerRegistration,
    /// Whether authored with `answer '<route>' (...)` head syntax.
    pub head_form: bool,
    /// Whether the handler is declared `async`.
    pub is_async: bool,
    /// Whether the handler is a generator / cursor.
    pub is_generator: bool,
    /// Whether this handler overrides a same-file `external` declaration.
    pub overrides_local_external: bool,
    /// Whether this handler implements an imported `external` host contract.
    pub implements_imported_external: bool,
}

impl Ord for LocalHandlerDeclaration {
    fn cmp(&self, other: &Self) -> Ordering {
        self.route
            .cmp(&other.route)
            .then_with(|| self.def_id.0.cmp(&other.def_id.0))
            .then_with(|| self.owner.cmp(&other.owner))
            .then_with(|| self.registration.cmp(&other.registration))
            .then_with(|| self.head_form.cmp(&other.head_form))
            .then_with(|| self.is_async.cmp(&other.is_async))
            .then_with(|| self.is_generator.cmp(&other.is_generator))
            .then_with(|| {
                self.overrides_local_external
                    .cmp(&other.overrides_local_external)
            })
            .then_with(|| {
                self.implements_imported_external
                    .cmp(&other.implements_imported_external)
            })
    }
}

impl PartialOrd for LocalHandlerDeclaration {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Origin of a declared host / external route contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HostContractOrigin {
    /// Declared in this module via bodiless `answer '<route>' (...) external`.
    LocalExternalDeclaration,
    /// Imported from a dependency interface with `external == true`.
    ImportedExternalContract,
}

/// Declared host / external route contract kept separate from executable calls.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HostContractFact {
    /// Route identity (authored, canonical, and optional leaf family).
    pub route: RouteIdentity,
    /// Local external declaration vs imported external contract.
    pub origin: HostContractOrigin,
    /// Declaring local `DefId` when declared locally; `None` when imported.
    pub declaring_def: Option<DefId>,
    /// Whether a local bodied handler overrides or implements this contract.
    pub overridden_locally: bool,
    /// Whether declared `async`.
    pub is_async: bool,
    /// Whether declared as a generator / cursor.
    pub is_generator: bool,
    /// Whether an explicit error channel was declared.
    pub has_error_channel: bool,
}

impl Ord for HostContractFact {
    fn cmp(&self, other: &Self) -> Ordering {
        self.route
            .cmp(&other.route)
            .then_with(|| self.origin.cmp(&other.origin))
            .then_with(|| {
                self.declaring_def
                    .map(|d| d.0)
                    .cmp(&other.declaring_def.map(|d| d.0))
            })
            .then_with(|| self.overridden_locally.cmp(&other.overridden_locally))
            .then_with(|| self.is_async.cmp(&other.is_async))
            .then_with(|| self.is_generator.cmp(&other.is_generator))
            .then_with(|| self.has_error_channel.cmp(&other.has_error_channel))
    }
}

impl PartialOrd for HostContractFact {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Static local-handler runtime lookup operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StaticHandlerOp {
    /// `runtime:invoke_static_route`.
    Invoke,
    /// `runtime:has_static_route`.
    Has,
}

/// Semantic role of one operand passed to a route expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RouteOperandRole {
    /// Runtime or literal peer/route destination passed to transport ops
    /// (`faber:channel/call`, `faber:channel/open`, `faber:mesh/call_async`).
    /// Never treated as dynamic built-in selection.
    TransportDestinationPayload,
    /// Target route operand passed to `runtime:invoke_static_route` or
    /// `runtime:has_static_route`. Retains local handlers, not arbitrary built-ins.
    LocalHandlerTarget,
    /// Ordinary opener/data argument payload.
    OpenerPayload,
}

/// Static knowledge of a route operand value.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RouteOperandValue {
    /// Literal string operand known at analysis time.
    LiteralString(String),
    /// Runtime-computed or non-string operand expression.
    Dynamic,
    /// Expected operand slot was absent.
    Missing,
}

/// One classified operand attached to a [`RouteEvidence`] entry.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RouteOperandEvidence {
    /// Zero-based argument slot in the opener or argument array.
    pub index: u32,
    /// Role played by this operand.
    pub role: RouteOperandRole,
    /// Literal vs dynamic vs missing operand value.
    pub value: RouteOperandValue,
}

/// Classification of one executable route expression occurrence.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RouteEvidenceKind {
    /// Known built-in runtime/leaf operation (including transport ops).
    BuiltinOperation,
    /// Local static-handler lookup (`runtime:invoke_static_route` / `has_static_route`).
    StaticHandlerLookup {
        /// Whether this lookup invokes or queries static local handlers.
        op: StaticHandlerOp,
        /// `true` when the target handler name is computed at runtime.
        dynamic_target: bool,
    },
    /// Scoped external route destination (`@owner/pkg:...`).
    ScopedExternalDestination,
    /// Route target or operand form could not be statically established.
    Unresolved {
        /// Structured reason describing the uncertainty.
        reason: String,
    },
}

/// Deduplicated executable route evidence item owned by a [`DependencyOwner`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RouteEvidence {
    /// Route identity (authored spelling, canonical identity, optional leaf family).
    pub route: RouteIdentity,
    /// Role classification distinguishing built-ins, static lookups, external routes, and unresolved.
    pub kind: RouteEvidenceKind,
    /// Classified operands (transport destinations, local handler targets, opener payloads).
    pub operands: Vec<RouteOperandEvidence>,
}

impl RouteEvidence {
    /// Whether this evidence records a built-in operation.
    #[must_use]
    pub const fn is_builtin(&self) -> bool {
        matches!(self.kind, RouteEvidenceKind::BuiltinOperation)
    }

    /// Whether this evidence records a `runtime:invoke_static_route` or `has_static_route` lookup.
    #[must_use]
    pub const fn is_static_handler_lookup(&self) -> bool {
        matches!(self.kind, RouteEvidenceKind::StaticHandlerLookup { .. })
    }

    /// Whether this evidence records a scoped external `@owner/pkg:...` destination.
    #[must_use]
    pub const fn is_scoped_external(&self) -> bool {
        matches!(self.kind, RouteEvidenceKind::ScopedExternalDestination)
    }

    /// Whether this evidence is unresolved.
    #[must_use]
    pub const fn is_unresolved(&self) -> bool {
        matches!(self.kind, RouteEvidenceKind::Unresolved { .. })
    }

    /// Whether any operand is classified as a transport destination payload.
    #[must_use]
    pub fn has_transport_destination_payload(&self) -> bool {
        self.operands
            .iter()
            .any(|op| op.role == RouteOperandRole::TransportDestinationPayload)
    }

    /// Whether this evidence is a known transport operation (`channel/call`, `channel/open`,
    /// or `mesh/call_async`).
    #[must_use]
    pub fn is_transport_operation(&self) -> bool {
        self.is_builtin() && transport_destination_slots(&self.route.canonical).is_some()
    }
}

/// Side collector for route evidence discovered inside nested closures.
#[derive(Default)]
pub(super) struct NestedRouteBuffer {
    rows: BTreeMap<DependencyOwner, (BTreeMap<RouteEvidence, DependencyEdgeProvenance>, bool)>,
}

impl NestedRouteBuffer {
    pub(super) fn record(
        &mut self,
        owner: DependencyOwner,
        evidence: RouteEvidence,
        in_handled_region: bool,
        dynamic_route_incomplete: bool,
    ) {
        let entry = self.rows.entry(owner).or_default();
        entry
            .0
            .entry(evidence)
            .or_default()
            .record(in_handled_region);
        if dynamic_route_incomplete {
            entry.1 = true;
        }
    }

    pub(super) fn flush_into(self, table: &mut DependencyFactTable) {
        for (owner, (routes, dynamic_incomplete)) in self.rows {
            let row = table.entry_row(owner);
            // Non-route edges inside closure bodies are currently attributed to `root_owner`.
            row.mark_incomplete(IncompleteEvidenceReason::UnanalyzedNestedCallable);
            merge_routes_into_row(row, routes, dynamic_incomplete);
        }
    }
}

/// Active route/closure attribution context shared while walking one owner body.
pub(super) struct RouteWalkState<'input, 'routes> {
    pub(super) root_owner: DependencyOwner,
    pub(super) route_owner: DependencyOwner,
    closure_ordinals: Vec<u32>,
    interner: &'input Interner,
    presentation: Option<&'input HirPresentation>,
    nested_routes: &'routes mut NestedRouteBuffer,
}

impl<'input, 'routes> RouteWalkState<'input, 'routes> {
    pub(super) fn new(
        owner: DependencyOwner,
        interner: &'input Interner,
        presentation: Option<&'input HirPresentation>,
        nested_routes: &'routes mut NestedRouteBuffer,
    ) -> Self {
        Self {
            root_owner: owner.clone(),
            route_owner: owner,
            closure_ordinals: vec![0],
            interner,
            presentation,
            nested_routes,
        }
    }

    pub(super) fn push_closure(&mut self) -> DependencyOwner {
        let ordinal = self.closure_ordinals.last().copied().unwrap_or(0);
        if let Some(last) = self.closure_ordinals.last_mut() {
            *last = last.saturating_add(1);
        }
        let next = DependencyOwner::NestedCallable {
            parent: Box::new(self.route_owner.clone()),
            ordinal,
        };
        self.closure_ordinals.push(0);
        std::mem::replace(&mut self.route_owner, next)
    }

    pub(super) fn pop_closure(&mut self, prev: DependencyOwner) {
        self.closure_ordinals.pop();
        self.route_owner = prev;
    }

    pub(super) fn record_route(
        &mut self,
        row: &mut OwnerDependencyRow,
        expr_id: HirId,
        route: Symbol,
        opener: Option<&HirExpression>,
        in_handled_region: bool,
    ) {
        let classified =
            classify_route_expr(expr_id, route, opener, self.interner, self.presentation);
        if self.route_owner == self.root_owner {
            for evidence in classified.evidence {
                row.insert_route(evidence, in_handled_region);
            }
            if classified.dynamic_route_incomplete {
                row.mark_incomplete(IncompleteEvidenceReason::DynamicRoute);
            }
        } else {
            for evidence in classified.evidence {
                self.nested_routes.record(
                    self.route_owner.clone(),
                    evidence,
                    in_handled_region,
                    classified.dynamic_route_incomplete,
                );
            }
        }
    }
}

fn merge_routes_into_row(
    row: &mut OwnerDependencyRow,
    routes: BTreeMap<RouteEvidence, DependencyEdgeProvenance>,
    dynamic_incomplete: bool,
) {
    for (evidence, prov) in routes {
        let slot = row.routes.entry(evidence).or_default();
        slot.outside_handled_region |= prov.outside_handled_region;
        slot.inside_handled_region |= prov.inside_handled_region;
    }
    if dynamic_incomplete {
        row.mark_incomplete(IncompleteEvidenceReason::DynamicRoute);
    }
}

/// Collect local `answer` handler declarations and host / external contracts.
pub(super) fn collect_route_declarations(
    hir: &HirModule,
    resolver: &Resolver,
    interner: &Interner,
    table: &mut DependencyFactTable,
) {
    let mut local_external_routes = BTreeSet::new();
    let mut local_bodied_routes = BTreeSet::new();

    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some((ann, route_sym)) = first_ad_annotation(item, interner) else {
            continue;
        };
        let canonical = route_identity_from_annotation(ann, route_sym, interner).canonical;
        if ann.is_route_external(interner) {
            local_external_routes.insert(canonical);
        } else if func.body.is_some() {
            local_bodied_routes.insert(canonical);
        }
    }

    let mut imported_external_routes = BTreeSet::new();
    let mut imported_bodied_routes = BTreeSet::new();

    for imported in resolver.imported_ad_routes() {
        let raw = interner.resolve(imported.route);
        let route = RouteIdentity::from_spellings(raw, raw);
        if imported.external {
            imported_external_routes.insert(route.canonical.clone());
            table.host_contracts.insert(HostContractFact {
                overridden_locally: local_bodied_routes.contains(&route.canonical),
                route,
                origin: HostContractOrigin::ImportedExternalContract,
                declaring_def: None,
                is_async: matches!(
                    imported.kind,
                    RouteHandlerKind::Async | RouteHandlerKind::AsyncCursor
                ),
                is_generator: matches!(
                    imported.kind,
                    RouteHandlerKind::Cursor | RouteHandlerKind::AsyncCursor
                ),
                has_error_channel: imported.error.is_some(),
            });
        } else {
            imported_bodied_routes.insert(route.canonical);
        }
    }

    for item in &hir.items {
        let HirItemKind::Function(func) = &item.kind else {
            continue;
        };
        let Some((ann, route_sym)) = first_ad_annotation(item, interner) else {
            continue;
        };
        let route = route_identity_from_annotation(ann, route_sym, interner);
        if ann.is_route_external(interner) {
            table.host_contracts.insert(HostContractFact {
                overridden_locally: local_bodied_routes.contains(&route.canonical),
                route,
                origin: HostContractOrigin::LocalExternalDeclaration,
                declaring_def: Some(item.def_id),
                is_async: func.is_async,
                is_generator: func.is_generator,
                has_error_channel: func.err_ty.is_some(),
            });
            continue;
        }
        let overrides_local_external = local_external_routes.contains(&route.canonical);
        let implements_imported_external = imported_external_routes.contains(&route.canonical);
        let overrides_imported_bodied = imported_bodied_routes.contains(&route.canonical);
        let registration = if overrides_local_external || overrides_imported_bodied {
            LocalHandlerRegistration::LocalOverride
        } else if implements_imported_external {
            LocalHandlerRegistration::ExternalContractImplementation
        } else {
            LocalHandlerRegistration::ExplicitRegistration
        };
        table.local_handlers.insert(LocalHandlerDeclaration {
            owner: DependencyOwner::Function(item.def_id),
            def_id: item.def_id,
            route,
            registration,
            head_form: ann.is_route_head_form(interner),
            is_async: func.is_async,
            is_generator: func.is_generator,
            overrides_local_external,
            implements_imported_external,
        });
    }
}

fn first_ad_annotation<'a>(
    item: &'a radix_hir::HirItem,
    interner: &Interner,
) -> Option<(&'a HirAnnotation, Symbol)> {
    item.annotations
        .iter()
        .find_map(|ann| ann.ad_route(interner).map(|sym| (ann, sym)))
}

fn route_identity_from_annotation(
    ann: &HirAnnotation,
    route_sym: Symbol,
    interner: &Interner,
) -> RouteIdentity {
    let expanded = interner.resolve(route_sym);
    let authored = ann
        .authored_ad_route(interner)
        .map_or(expanded, |sym| interner.resolve(sym));
    RouteIdentity::from_spellings(authored, expanded)
}
