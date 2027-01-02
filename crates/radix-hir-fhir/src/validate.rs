//! In-memory integrity checks for decoded analyzed-HIR snapshots, before live reconstruction.
//!
//! The postcard and S-expression unit decoders supply a borrowed [`HirArtifact`]
//! plus its type/interner lengths after wire-header checks and payload deserialization. This
//! module checks HIR, type/index snapshots, resolver exports, semantic side tables, carried
//! providers, and selected presentation records together. Byte decoding, schema/shape
//! compatibility, source identity, package linkage, and reconstruction into live analyzed
//! state belong to the codecs and driver, not this walk.
//!
//! On entry, every table must accompany the HIR and arenas that gave its IDs meaning; the
//! caller-supplied lengths must be the artifact's actual lengths. Dense `Symbol`, `TypeId`,
//! and `IndexId` references use bounds. Sparse `DefId` and `HirId` references use collected
//! membership sets, with separate rules for builtin and synthesized companion definitions.
//! Presentation anchors have their own namespace. Provider HIR, types, extents, and symbols
//! are checked in fresh provider-local contexts, not in the consumer's arenas.
//!
//! Registries precede reference checks so declarations need not precede uses. Duplicate
//! interner strings and cycles along alias/reference/applied-base chains are refused before
//! authored type forms are matched to their semantic witnesses. Selected keyed side tables
//! also enforce uniqueness and cross-row requirements so reconstruction cannot discard facts.
//!
//! Validation allocates local registries without mutating the artifact, reading files,
//! launching processes, or emitting diagnostics. The first detected violation returns
//! [`HirArtifactError`]; codecs propagate or wrap it rather than returning that artifact.
//! A carried provider's `Failed` marker is retained data, not itself an integrity error.
//! Success returns only `()`, not a durable proof token or a repeat of semantic analysis.
//! It does not establish complete field coverage, definition uniqueness, target eligibility,
//! or general graph acyclicity. Optional expression types may remain absent and HIR recovery
//! expressions are accepted. Recursive walks have no depth/resource limit.
//!
//! After codec acceptance, `radix-module/src/hir/artifact.rs` rebuilds analyzed state for HIR
//! consumers or subsequent HIR-to-MIR lowering, each of which still applies its own admission
//! checks. A wire-field change needs review of both registry collection and validation here.

use crate::artifact::HirArtifact;
use crate::error::HirArtifactError;
use handroll::{FxHashMap, FxHashSet};

mod definitions;
mod hir_registry;
mod hir_walk;
mod provider_walk;
mod snapshot_walk;
#[path = "type_form_validation.rs"]
mod type_form_validation;
use definitions::*;
pub(crate) use hir_registry::collect_hir_registry_for_hir;
use hir_walk::*;
use provider_walk::*;
use snapshot_walk::*;
#[cfg(test)]
use type_form_validation::{
    collect_generic_alias_params, generic_alias_body_matches, transparent_generic_alias_witness,
};

/// Expected declaration category for an explicitly verified external `DefId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExternalDefKind {
    /// Exported struct (`genus`) declaration.
    Struct,
    /// Exported enum or union (`ordo` / `discretio`) declaration.
    Enum,
    /// Variant constructor of an enum or union.
    Variant,
    /// Exported interface/contract (`implendum`) declaration.
    Interface,
    /// Exported computational space (`spatium`) declaration.
    Space,
    /// Coordinate axis declared on a computational space.
    Axis,
    /// Exported free function or callable declaration.
    Function,
    /// Method declared on a struct, enum, or interface.
    Method,
    /// Exported constant / `praefixum` binding.
    Const,
    /// Exported transparent type alias (`typus`).
    TypeAlias,
    /// Field on a struct, shared union section, or enum variant.
    Field,
    /// Served `@ ad` route entry.
    Route,
    /// Compiler-synthesized declaration with an explicit verified identity.
    Synthetic,
}

/// Verified expectation for one external `DefId` referenced by a package-scoped artifact.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalDefExpectation {
    /// Expected declaration kind recorded by the owning provider.
    pub kind: ExternalDefKind,
    /// Canonical owning provider identifier (for example `pkg::module`).
    pub provider: String,
    /// Canonical declaration/member label inside `provider`.
    pub target: String,
}

/// Explicit per-reference table of verified external `DefId`s for package-scoped HIR validation.
///
/// Each entry pins one specific `DefId` to its owning provider, canonical target label, and
/// expected [`ExternalDefKind`]. Sentinel IDs (`DefId(0)`, `DefId::INVALID`), builtin IDs, empty
/// metadata, and conflicting duplicate entries are rejected. Unlike carried provider registries,
/// this map never unions unrelated provider `DefId` sets.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalDefinitionMap {
    entries: std::collections::BTreeMap<u32, ExternalDefExpectation>,
}

impl ExternalDefinitionMap {
    /// Create an empty external-definition map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one verified external `DefId` with its expected provider, target label, and kind.
    ///
    /// Re-inserting an identical expectation for the same `DefId` is idempotent. Re-inserting a
    /// conflicting expectation for the same `DefId` is rejected as ambiguous.
    ///
    /// # Errors
    ///
    /// Returns [`HirArtifactError::MalformedSnapshot`] for sentinel/builtin `DefId`s, empty or
    /// NUL-containing provider/target metadata, or conflicting duplicate entries.
    pub fn insert(
        &mut self,
        def_id: radix_types::DefId,
        expectation: ExternalDefExpectation,
    ) -> Result<(), HirArtifactError> {
        validate_external_def_entry(def_id, &expectation)?;
        if let Some(existing) = self.entries.get(&def_id.0)
            && existing != &expectation
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "external definitions",
                detail: format!(
                    "ambiguous external DefId({}): conflicts between `{}`:`{}` ({:?}) and `{}`:`{}` ({:?})",
                    def_id.0,
                    existing.provider,
                    existing.target,
                    existing.kind,
                    expectation.provider,
                    expectation.target,
                    expectation.kind,
                ),
            });
        }
        self.entries.insert(def_id.0, expectation);
        Ok(())
    }

    /// Look up the verified expectation for `def_id`.
    #[must_use]
    pub fn get(&self, def_id: radix_types::DefId) -> Option<&ExternalDefExpectation> {
        self.entries.get(&def_id.0)
    }

    /// Number of recorded external `DefId` entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no external `DefId` entries are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over recorded `(DefId, ExternalDefExpectation)` entries in sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (radix_types::DefId, &ExternalDefExpectation)> {
        self.entries
            .iter()
            .map(|(&id, exp)| (radix_types::DefId(id), exp))
    }

    /// Validate all recorded entries against sentinel/builtin and non-empty metadata invariants.
    ///
    /// # Errors
    ///
    /// Returns [`HirArtifactError::MalformedSnapshot`] if any recorded entry is invalid.
    pub fn validate(&self) -> Result<(), HirArtifactError> {
        for (&id, expectation) in &self.entries {
            validate_external_def_entry(radix_types::DefId(id), expectation)?;
        }
        Ok(())
    }
}

fn validate_external_def_entry(
    def_id: radix_types::DefId,
    expectation: &ExternalDefExpectation,
) -> Result<(), HirArtifactError> {
    if def_id.0 == 0 || def_id == radix_types::DefId::INVALID {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            detail: format!("invalid sentinel external DefId({})", def_id.0),
        });
    }
    if def_id.is_builtin() {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            detail: format!(
                "builtin DefId({}) cannot appear in external definition map",
                def_id.0
            ),
        });
    }
    if expectation.provider.is_empty() || expectation.target.is_empty() {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            detail: format!(
                "external DefId({}) must have non-empty provider and target labels",
                def_id.0
            ),
        });
    }
    if expectation.provider.contains('\0') || expectation.target.contains('\0') {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            detail: format!(
                "external DefId({}) provider and target labels must not contain NUL bytes",
                def_id.0
            ),
        });
    }
    Ok(())
}

/// Inventory complete yield-await runs and all path uses, including nested scopes.
#[derive(Default)]
struct YieldAwaitInventory {
    runs: FxHashMap<radix_types::DefId, radix_lexer::Symbol>,
    uses: FxHashMap<radix_types::DefId, usize>,
    definitions: FxHashMap<radix_types::DefId, usize>,
}

impl radix_hir::visit::HirVisitor for YieldAwaitInventory {
    fn visit_block(&mut self, block: &radix_hir::HirBlock) {
        use radix_hir::{HirExpressionKind as E, HirStatementKind as S};
        for pair in block.statements.windows(2) {
            if let (S::Local(local), S::Expr(expr)) = (&pair[0].kind, &pair[1].kind)
                && local.is_await
                && !local.mutable
                && !local.runtime_provided
                && local.await_store.is_none()
                && local.init.is_some()
                && pair[0].span == pair[1].span
                && pair[1].span == expr.span
                && matches!(local.size, radix_hir::HirLocalSize::None)
                && let E::Yield(value) = &expr.kind
                && matches!(value.kind, E::Path(id) if id == local.def_id)
            {
                self.runs.insert(local.def_id, local.name);
            }
        }
        radix_hir::visit::walk_block(self, block);
    }

    fn visit_def(&mut self, id: radix_types::DefId, _name: radix_lexer::Symbol) {
        *self.definitions.entry(id).or_default() += 1;
    }

    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        use radix_hir::{HirConversionRoute, HirExpressionKind as E};
        match &expr.kind {
            E::Path(id) | E::Struct(id, _) => *self.uses.entry(*id).or_default() += 1,
            E::Call(_, _, _, Some(id)) | E::MethodCall(_, _, _, _, Some(id)) => {
                *self.uses.entry(*id).or_default() += 1;
            }
            E::Conversion {
                route: Some(HirConversionRoute::Function { def_id, .. }),
                ..
            } => {
                *self.uses.entry(*def_id).or_default() += 1;
            }
            E::Conversion {
                route: Some(HirConversionRoute::Enum { members, .. }),
                ..
            } => {
                for member in members {
                    *self.uses.entry(member.variant).or_default() += 1;
                }
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
    }

    fn visit_pattern(&mut self, pattern: &radix_hir::HirPattern) {
        match pattern {
            radix_hir::HirPattern::Variant(id, _)
            | radix_hir::HirPattern::TypeTest {
                candidate: Some(id),
                ..
            } => {
                *self.uses.entry(*id).or_default() += 1;
            }
            _ => {}
        }
        radix_hir::visit::walk_pattern(self, pattern);
    }
}

/// Find awaited constant/local definitions eligible for await-assignment witnesses.
#[derive(Default)]
struct AwaitBindingCollector {
    /// Only declarations with `is_await` set, not all definitions containing awaits.
    defs: FxHashSet<radix_types::DefId>,
}

impl radix_hir::visit::HirVisitor for AwaitBindingCollector {
    /// Include awaited constants while retaining traversal into nested declarations.
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        if let radix_hir::HirItemKind::Constant(constant) = &item.kind
            && constant.is_await
        {
            self.defs.insert(item.def_id);
        }
        radix_hir::visit::walk_item(self, item);
    }

    /// Include awaited locals without treating other await expressions as bindings.
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if local.is_await {
            self.defs.insert(local.def_id);
        }
        radix_hir::visit::walk_local(self, local);
    }
}

/// Require every implied-start interval to carry the literal zero lower endpoint.
fn validate_implied_range_starts(
    artifact: &HirArtifact,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    #[derive(Default)]
    struct Collector(Vec<(radix_hir::HirId, bool, bool)>);
    impl radix_hir::visit::HirVisitor for Collector {
        fn visit_item(&mut self, item: &radix_hir::HirItem) {
            // The generic item walker omits associated-size annotations.
            if let radix_hir::HirItemKind::Interface(interface) = &item.kind {
                for size in &interface.sizes {
                    for annotation in &size.annotations {
                        self.visit_annotation(annotation);
                    }
                }
            }
            radix_hir::visit::walk_item(self, item);
        }

        fn visit_method(&mut self, method: &radix_hir::HirMethod) {
            for annotation in &method.annotations {
                self.visit_annotation(annotation);
            }
            radix_hir::visit::walk_method(self, method);
        }

        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Range {
                start,
                implied_start,
                descending,
                ..
            } = &expr.kind
            {
                self.0.push((
                    expr.id,
                    (!*implied_start
                        || matches!(
                            &start.kind,
                            radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0))
                        )),
                    !*descending || !*implied_start,
                ));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut collector = Collector::default();
    radix_hir::visit::walk_program(&mut collector, &artifact.hir);
    // Folded module constants keep their authored body for source re-emission.
    // Validate implied starts in that retained tree as well.
    for item in &artifact.hir.items {
        if let radix_hir::HirItemKind::Constant(constant) = &item.kind
            && let Some(authored) = constant
                .statica
                .as_ref()
                .and_then(|statica| statica.authored.as_deref())
        {
            radix_hir::visit::HirVisitor::visit_expr(&mut collector, authored);
        }
    }
    for hook in &artifact.presentation.test_hooks {
        radix_hir::visit::HirVisitor::visit_block(&mut collector, &hook.body);
    }
    for (id, starts_at_zero, direction_valid) in collector.0 {
        checks.check_hir(id)?;
        if !starts_at_zero || !direction_valid {
            return Err(HirArtifactError::InvalidPresentation {
                issue: if !direction_valid {
                    "range_direction_requires_explicit_start"
                } else {
                    "implied_range_start_not_zero"
                },
                anchor: id.0,
            });
        }
    }
    Ok(())
}

/// Occurrence-aware inventory used only by the reduction-prelude witness checks.
///
/// The general registry is a membership set, so it cannot tell one occurrence from two. This
/// inventory counts every serialized item, statement, and expression id across the module and
/// its test-hook bodies, and records each `Reduction`'s prelude shape in visit order. Unrelated
/// duplicate ids are left alone; only ids named by a witness are required to occur exactly once.
/// Reduction facts are kept per occurrence rather than keyed by id, so a later empty-prelude
/// reduction cannot hide an earlier nonempty one that still requires a witness.
#[derive(Default)]
struct ReductionWitnessInventory {
    occurrences: FxHashMap<radix_hir::HirId, usize>,
    reductions: Vec<(radix_hir::HirId, ReductionPreludeFacts)>,
}

/// One reduction's prelude facts, independent of the sidecar witness record.
struct ReductionPreludeFacts {
    prelude: Vec<ReductionPreludeStatement>,
    binding: Option<radix_types::DefId>,
    raw_binding: Option<radix_types::DefId>,
    lockstep: Vec<(radix_types::DefId, Option<radix_types::DefId>)>,
    has_body: bool,
}

/// One prelude statement's identity, local definition, and initialization state.
struct ReductionPreludeStatement {
    id: radix_hir::HirId,
    local: Option<(radix_types::DefId, bool)>,
}

impl ReductionWitnessInventory {
    /// Count one serialized node occurrence.
    fn record(&mut self, id: radix_hir::HirId) {
        *self.occurrences.entry(id).or_insert(0) += 1;
    }

    /// Every reduction occurrence recorded for `id`, in visit order. Multiplicity is kept, so
    /// one call can see a repeated id instead of only the last facts stored for it.
    fn reductions_named(
        &self,
        id: radix_hir::HirId,
    ) -> impl Iterator<Item = &ReductionPreludeFacts> {
        self.reductions
            .iter()
            .filter(move |(owner, _)| *owner == id)
            .map(|(_, facts)| facts)
    }
}

impl radix_hir::visit::HirVisitor for ReductionWitnessInventory {
    fn visit_item(&mut self, item: &radix_hir::HirItem) {
        self.record(item.id);
        radix_hir::visit::walk_item(self, item);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        self.record(stmt.id);
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        self.record(expr.id);
        if let radix_hir::HirExpressionKind::Reduction {
            lockstep,
            prelude,
            binding,
            raw_binding,
            body,
            ..
        } = &expr.kind
        {
            let prelude = prelude
                .iter()
                .map(|stmt| ReductionPreludeStatement {
                    id: stmt.id,
                    local: match &stmt.kind {
                        radix_hir::HirStatementKind::Local(local) => {
                            Some((local.def_id, local.init.is_some()))
                        }
                        _ => None,
                    },
                })
                .collect();
            let lockstep = lockstep
                .iter()
                .map(|extra| (extra.binding.0, extra.raw_binding.map(|(id, _)| id)))
                .collect();
            self.reductions.push((
                expr.id,
                ReductionPreludeFacts {
                    prelude,
                    binding: binding.map(|(id, _)| id),
                    raw_binding: raw_binding.map(|(id, _)| id),
                    lockstep,
                    has_body: body.is_some(),
                },
            ));
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

/// Reject cycles made only of `Applied` base, `Ref`, and `Alias` edges.
///
/// Run before authored-form helpers follow those chains. Completed paths are
/// memoized across starts; an out-of-range target stops this walk and is left
/// to the bounds checks. Other type children are not traversed, so success is
/// not a general acyclicity proof for the type graph. Nominal recursion ends
/// at a struct or enum identity rather than expanding its declaration.
fn validate_type_chains(types: &radix_types::TypeTableSnapshot) -> Result<(), HirArtifactError> {
    let mut done = vec![false; types.type_count()];
    for start in 0..done.len() {
        let mut path = Vec::new();
        let mut visiting = FxHashSet::default();
        let mut current = start;
        while current < done.len() && !done[current] {
            if !visiting.insert(current) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "types",
                    detail: format!("cyclic type chain at TypeId({current})"),
                });
            }
            path.push(current);
            current = match &types.types()[current] {
                radix_types::Type::Applied(base, _)
                | radix_types::Type::Ref(_, base)
                | radix_types::Type::Alias(_, base) => base.0 as usize,
                _ => break,
            };
        }
        for index in path {
            done[index] = true;
        }
    }
    Ok(())
}

/// Reject duplicate strings whose indices would collapse when re-interned.
///
/// `Interner::from_string_table` rebuilds by raw interning, which deduplicates
/// repeated rows and shifts later symbol indices. This must precede live
/// reconstruction; an in-bounds symbol alone cannot detect that identity loss.
/// Byte equality is sufficient here: identifier normalization already belongs
/// to the producer, while literal and comment payloads must remain byte-exact.
/// An empty snapshot is allowed here; any symbol use must still pass bounds checks.
fn validate_interner(rows: &[String]) -> Result<(), HirArtifactError> {
    let mut seen = FxHashSet::default();
    for row in rows {
        if !seen.insert(row) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "interner",
                detail: "duplicate string row".to_owned(),
            });
        }
    }
    Ok(())
}

/// Read-only reference context for exactly one artifact or provider namespace.
///
/// Dense arenas use lengths; sparse identities use membership. `arena_size` in
/// missing-definition/node errors is the set's cardinality, not an upper ID bound.
/// The caller must keep `types` and `type_count` coherent and supply the matching
/// symbol/extent lengths; bounds checks do not establish arena provenance.
struct IntegrityChecks<'a> {
    /// Declarations in this unit, for contextual aggregate field types.
    hir: &'a radix_hir::HirModule,
    /// Matching type slots, used when a check must inspect a signature's scalar carrier.
    types: &'a [radix_types::Type],
    /// Accepted local/imported identities, plus carried definitions in the root context.
    def_registry: &'a FxHashSet<radix_types::DefId>,
    /// Variant identities proven by a local enum or a carried imported-enum export.
    variant_registry: &'a FxHashSet<radix_types::DefId>,
    /// Node membership for this HIR tree alone, with allocation gaps preserved.
    hir_registry: &'a FxHashSet<radix_hir::HirId>,
    /// Number of dense type slots in the matching snapshot.
    type_count: usize,
    /// Number of ordered string rows; symbols must index this exact interner.
    interner_len: usize,
    /// Number of dense symbolic-extent slots in the matching type snapshot.
    index_count: usize,
    /// Optional explicit per-reference external definitions for package-scoped validation.
    /// Always `None` during standalone validation (`validate_hir_artifact` / `decode_sexp`).
    external_defs: Option<&'a ExternalDefinitionMap>,
    /// True while validating a non-executable `ForFields`/`MapFields` authored body.
    /// Pre-specialization authored bodies retain unpruned family patterns whose
    /// closed-set member is only resolved on the checked `steps` clones.
    allow_unresolved_family_patterns: std::cell::Cell<bool>,
}

impl IntegrityChecks<'_> {
    fn with_unresolved_family_patterns<T>(&self, f: impl FnOnce() -> T) -> T {
        let previous = self.allow_unresolved_family_patterns.replace(true);
        let result = f();
        self.allow_unresolved_family_patterns.set(previous);
        result
    }

    /// Check only the dense symbol bound, not spelling or normalization.
    fn check_symbol(&self, sym: radix_lexer::Symbol) -> Result<(), HirArtifactError> {
        let idx = sym.0 as usize;
        if idx >= self.interner_len {
            return Err(HirArtifactError::DanglingIndex {
                kind: "Symbol",
                index: sym.0,
                arena_size: self.interner_len,
            });
        }
        Ok(())
    }

    /// Accept builtin-range IDs or registry members, without checking definition kind.
    fn check_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        self.check_def_with_kinds(def_id, &[], "definition reference")
    }

    /// Check a `DefId` reference where an external definition must match one of `expected_kinds`.
    /// When `expected_kinds` is empty, any recorded external kind is accepted.
    fn check_def_with_kinds(
        &self,
        def_id: radix_types::DefId,
        expected_kinds: &[ExternalDefKind],
        context: &'static str,
    ) -> Result<(), HirArtifactError> {
        if self.external_defs.is_some() && (def_id.0 == 0 || def_id == radix_types::DefId::INVALID)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "external definitions",
                detail: format!("invalid sentinel DefId({}) in {context}", def_id.0),
            });
        }
        if def_id.is_builtin() {
            return Ok(());
        }
        if let Some(external_defs) = self.external_defs
            && let Some(expectation) = external_defs.get(def_id)
        {
            if !expected_kinds.is_empty() && !expected_kinds.contains(&expectation.kind) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "external definitions",
                    detail: format!(
                        "external DefId({}) from `{}` (`{}`) has kind {:?}, expected {:?} in {context}",
                        def_id.0,
                        expectation.provider,
                        expectation.target,
                        expectation.kind,
                        expected_kinds,
                    ),
                });
            }
            return Ok(());
        }
        if !self.def_registry.contains(&def_id) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "DefId",
                index: def_id.0,
                arena_size: self.def_registry.len(),
            });
        }
        Ok(())
    }

    /// Check that a variant identity has a local, carried, or explicitly verified external enum
    /// variant declaration.
    fn check_variant_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        if self.external_defs.is_some() && (def_id.0 == 0 || def_id == radix_types::DefId::INVALID)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "external definitions",
                detail: format!("invalid sentinel variant DefId({})", def_id.0),
            });
        }
        if def_id.is_builtin() {
            return Ok(());
        }
        if let Some(external_defs) = self.external_defs
            && let Some(expectation) = external_defs.get(def_id)
        {
            if expectation.kind == ExternalDefKind::Variant {
                return Ok(());
            }
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "external definitions",
                detail: format!(
                    "external DefId({}) from `{}` (`{}`) has kind {:?}, expected [Variant] in variant pattern",
                    def_id.0, expectation.provider, expectation.target, expectation.kind,
                ),
            });
        }
        if self.variant_registry.contains(&def_id) {
            return Ok(());
        }
        Err(HirArtifactError::MalformedSnapshot {
            kind: "resolver",
            detail: format!(
                "variant definition id {} has no local or imported enum declaration",
                def_id.0
            ),
        })
    }

    /// A backward companion identity is synthesized in the companion `DefId`
    /// family and names a function the reverse-AD transform generates later.
    /// Its identity is carried by lane metadata rather than a HIR item; this
    /// check enforces the reserved family. It does not check allocation,
    /// uniqueness, or exclusion of the invalid-definition sentinel.
    fn check_companion_def(&self, def_id: radix_types::DefId) -> Result<(), HirArtifactError> {
        if def_id.is_companion() {
            return Ok(());
        }
        Err(HirArtifactError::DanglingIndex {
            kind: "DefId",
            index: def_id.0,
            arena_size: self.def_registry.len(),
        })
    }

    /// Require actual node membership; a small number alone does not establish a node.
    fn check_hir(&self, hir_id: radix_hir::HirId) -> Result<(), HirArtifactError> {
        if !self.hir_registry.contains(&hir_id) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirId",
                index: hir_id.0,
                arena_size: self.hir_registry.len(),
            });
        }
        Ok(())
    }

    /// Check a type slot's bound; its contents are validated by the separate arena walk.
    fn check_type(&self, ty: radix_types::TypeId) -> Result<(), HirArtifactError> {
        let idx = ty.0 as usize;
        if idx >= self.type_count {
            return Err(HirArtifactError::DanglingIndex {
                kind: "TypeId",
                index: ty.0,
                arena_size: self.type_count,
            });
        }
        Ok(())
    }

    /// Check an extent slot's bound without evaluating or traversing the expression.
    fn check_index(&self, index: radix_types::IndexId) -> Result<(), HirArtifactError> {
        let idx = index.0 as usize;
        if idx >= self.index_count {
            return Err(HirArtifactError::DanglingIndex {
                kind: "IndexId",
                index: index.0,
                arena_size: self.index_count,
            });
        }
        Ok(())
    }
}

/// Check custom callback identities or a deferred policy's type reference.
///
/// Builtin tags carry no references; an absent custom transform is permitted.
/// This does not inspect callback signatures or prove that a policy is admitted.
fn validate_resolved_tensor_edge_policy(
    policy: &crate::artifact::ResolvedTensorEdgePolicyWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    match policy {
        crate::artifact::ResolvedTensorEdgePolicyWire::Builtin(_) => Ok(()),
        crate::artifact::ResolvedTensorEdgePolicyWire::Custom {
            policy_def,
            remap,
            transform,
        } => {
            checks.check_def(*policy_def)?;
            checks.check_def(*remap)?;
            if let Some(transform) = transform {
                checks.check_def(*transform)?;
            }
            Ok(())
        }
        crate::artifact::ResolvedTensorEdgePolicyWire::Deferred { policy_type } => {
            checks.check_type(*policy_type)
        }
    }
}

/// Check the source-shape and shift-expression references of one provenance context.
fn validate_tensor_shift_context(
    context: crate::artifact::TensorShiftContextWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    checks.check_index(context.source_shape)?;
    checks.check_hir(context.shift_expression)
}

/// Validate sparse site/member references and unique left-operand keys for `ordo` rows.
///
/// Rebuilding the live table keys it by the left operand, so duplicate keys would
/// overwrite an earlier comparison. Member IDs pass ordinary definition membership;
/// their variant kind, ordering values, and correspondence to the comparison are
/// not checked. Empty member rows are permitted.
fn validate_ordo_order_rows(
    table: &crate::artifact::TensorEdgePolicyTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut sites = FxHashSet::default();
    for comparison in &table.ordo_order {
        checks.check_hir(comparison.lhs)?;
        if !sites.insert(comparison.lhs) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate ordo order row for HirId({})", comparison.lhs.0),
            });
        }
        for (variant, _) in &comparison.rows {
            checks.check_def_with_kinds(*variant, &[ExternalDefKind::Variant], "ordo order row")?;
        }
    }
    Ok(())
}

fn validate_word_route_rows(
    table: &crate::artifact::TensorEdgePolicyTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut sites = FxHashSet::default();
    for row in &table.word_routes {
        checks.check_hir(row.site)?;
        if !sites.insert(row.site) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate word route row for HirId({})", row.site.0),
            });
        }
    }
    Ok(())
}

/// Check references in a carried provider's edge-policy table.
///
/// Unlike the top-level walk, this does not check most duplicate keys, required
/// limes/provenance partners, or the absence of deferred concrete providers.
/// `ordo` row uniqueness is checked by the shared helper.
fn validate_tensor_edge_policy_ids(
    table: &crate::artifact::TensorEdgePolicyTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    for row in &table.calls {
        checks.check_hir(row.call)?;
        validate_resolved_tensor_edge_policy(&row.policy, checks)?;
    }
    for expression in &table.shifted_expressions {
        checks.check_hir(*expression)?;
    }
    for (expression, context) in &table.shifted_view_expressions {
        checks.check_hir(*expression)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for binding in &table.shifted_bindings {
        checks.check_def(*binding)?;
    }
    for (binding, context) in &table.shifted_view_bindings {
        checks.check_def(*binding)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for (call, context) in &table.limes_contexts {
        checks.check_hir(*call)?;
        validate_tensor_shift_context(*context, checks)?;
    }
    for row in &table.function_requirements {
        checks.check_def_with_kinds(
            row.function,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "tensor edge policy function requirement",
        )?;
        for requirement in &row.requirements {
            checks.check_type(requirement.policy_type)?;
            checks.check_type(requirement.element_type)?;
        }
    }
    for provider in &table.provider_impls {
        checks.check_type(provider.policy_type)?;
        checks.check_type(provider.element_type)?;
        validate_resolved_tensor_edge_policy(&provider.policy, checks)?;
    }
    validate_ordo_order_rows(table, checks)?;
    validate_word_route_rows(table, checks)
}

/// Check shape-table keys, extent witnesses, and relation boundary tags.
///
/// Uniqueness is per row family, so one call/function may occur in distinct
/// families. Calls accept only call relations, stores only store relations, and
/// function rows neither. The families are not required to contain matching key
/// sets, and duplicate `proven_indexes` entries are accepted. A site's membership
/// does not prove it has the node kind suggested by the row's name. Success
/// preserves references and classification, not proof that runtime shape relations hold.
fn validate_shape_obligation_table(
    table: &crate::artifact::ShapeObligationTableWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    let mut seen = FxHashSet::default();
    for row in &table.calls {
        if !seen.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate calls row".to_owned(),
            });
        }
        checks.check_hir(row.call)?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if relation.boundary != crate::artifact::ShapeRelationBoundaryWire::Call {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "call row contains a non-call relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.call_size_bindings {
        if !seen.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate call_size_bindings row".to_owned(),
            });
        }
        checks.check_hir(row.call)?;
        for binding in &row.bindings {
            checks.check_index(binding.witness)?;
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.functions {
        if !seen.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate functions row".to_owned(),
            });
        }
        checks.check_def_with_kinds(
            row.function,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "shape obligation function",
        )?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if matches!(
                relation.boundary,
                crate::artifact::ShapeRelationBoundaryWire::Call
                    | crate::artifact::ShapeRelationBoundaryWire::Store
            ) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "function row contains a call or store relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.stores {
        if !seen.insert(row.initializer) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate stores row".to_owned(),
            });
        }
        checks.check_hir(row.initializer)?;
        for relation in &row.relations {
            checks.check_index(relation.left)?;
            checks.check_index(relation.right)?;
            if relation.boundary != crate::artifact::ShapeRelationBoundaryWire::Store {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "shape obligations",
                    detail: "store row contains a non-store relation".to_owned(),
                });
            }
        }
    }
    let mut seen = FxHashSet::default();
    for row in &table.function_size_bindings {
        if !seen.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "shape obligations",
                detail: "duplicate function_size_bindings row".to_owned(),
            });
        }
        checks.check_def_with_kinds(
            row.function,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "shape obligation function size binding",
        )?;
        for binding in &row.bindings {
            checks.check_index(binding.witness)?;
        }
    }
    for access in &table.proven_indexes {
        checks.check_hir(*access)?;
    }
    for access in &table.proven_slices {
        checks.check_hir(*access)?;
    }
    for access in &table.proven_ats {
        checks.check_hir(*access)?;
    }
    for access in &table.suffix_slices {
        checks.check_hir(*access)?;
    }
    Ok(())
}

/// Check shape references in both symbolic endpoints, without evaluating the range.
///
/// Parameter-definition terms are not checked by this walker; no ordering,
/// arithmetic-domain, or kernel-admission property is established here.
fn validate_kernel_value_range(
    range: &crate::artifact::KernelValueRangeWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    /// Recurse through symbolic arithmetic solely to reach its shape-index leaves.
    fn validate_expression(
        expression: &crate::artifact::KernelRangeExprWire,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::KernelRangeExprWire as Range;
        match expression {
            Range::Shape(index) => checks.check_index(*index),
            Range::Add(lhs, rhs)
            | Range::Subtract(lhs, rhs)
            | Range::Multiply(lhs, rhs)
            | Range::FloorDivide(lhs, rhs)
            | Range::Minimum(lhs, rhs)
            | Range::Maximum(lhs, rhs) => {
                validate_expression(lhs, checks)?;
                validate_expression(rhs, checks)
            }
            // Only shape terms are checked here; constant values and parameter
            // definition identities pass through without further validation.
            Range::Constant(_) | Range::Parameter(_) => Ok(()),
        }
    }

    validate_expression(&range.minimum, checks)?;
    validate_expression(&range.maximum, checks)
}

/// Validate an in-memory [`HirArtifact`] against the same schema, wire-shape,
/// type-table reconstruction, and referential-integrity gates enforced by
/// [`crate::decode_sexp`], without encoding or reparsing S-expression text.
///
/// The root type table and every retained carried provider unit's type table
/// are checked before the referential-integrity walk runs, matching
/// [`crate::decode_sexp`]'s gate order. Nested providers are validated in
/// fresh provider-local contexts.
///
/// # Errors
///
/// Returns [`HirArtifactError::UnsupportedSchemaVersion`] for a schema mismatch,
/// [`HirArtifactError::UnsupportedWireShape`] for a wire-shape mismatch,
/// [`HirArtifactError::MalformedSnapshot`] for invalid type-table metadata or
/// structural defects, [`HirArtifactError::DanglingIndex`] for unresolved
/// references, or [`HirArtifactError::InvalidPresentation`] for inconsistent
/// authored forms/anchors.
pub fn validate_hir_artifact(artifact: &HirArtifact) -> Result<(), HirArtifactError> {
    validate_hir_artifact_inner(artifact, None)
}

/// Validate a reduced package-scoped [`HirArtifact`] against an explicit per-reference
/// [`ExternalDefinitionMap`].
///
/// Preserves every schema, wire-shape, type-table reconstruction, interner-bounds, and local-arena
/// gate enforced by [`validate_hir_artifact`]. Only out-of-local-bounds `DefId`s explicitly
/// recorded in `external_defs` with a matching [`ExternalDefKind`] are accepted. Carried provider
/// units are still validated in fresh provider-local contexts without borrowing `external_defs`.
///
/// Standalone [`validate_hir_artifact`] and [`crate::decode_sexp`] remain strict and never consult
/// external definitions.
///
/// # Errors
///
/// Returns [`HirArtifactError`] on schema/shape mismatches, invalid external-definition entries,
/// wrong-kind external references, sentinel IDs, unrecorded dangling references, or malformed
/// snapshots/presentation.
pub fn validate_hir_artifact_with_external_defs(
    artifact: &HirArtifact,
    external_defs: &ExternalDefinitionMap,
) -> Result<(), HirArtifactError> {
    external_defs.validate()?;
    validate_hir_artifact_inner(artifact, Some(external_defs))
}

fn validate_hir_artifact_inner(
    artifact: &HirArtifact,
    external_defs: Option<&ExternalDefinitionMap>,
) -> Result<(), HirArtifactError> {
    if artifact.schema_version != crate::SCHEMA_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: artifact.schema_version,
            expected: crate::SCHEMA_VERSION,
        });
    }
    let expected = crate::wire_shape_hash();
    if artifact.shape_hash != expected {
        return Err(HirArtifactError::UnsupportedWireShape {
            found: artifact.shape_hash,
            expected,
        });
    }
    validate_type_table_snapshot(&artifact.types)?;
    validate_provider_type_tables(&artifact.provider_units)?;
    validate_referential_integrity_inner(
        artifact,
        artifact.types.type_count(),
        artifact.interner.len(),
        external_defs,
        &[],
    )
}

fn validate_provider_type_tables(
    units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
) -> Result<(), HirArtifactError> {
    for entry in units.values() {
        if let crate::artifact::ProviderCarriageEntryWire::Unit(provider) = entry {
            validate_type_table_snapshot(&provider.types)?;
            validate_provider_type_tables(&provider.nested)?;
        }
    }
    Ok(())
}

fn validate_type_table_snapshot(
    snapshot: &radix_types::TypeTableSnapshot,
) -> Result<(), HirArtifactError> {
    let invalid = |detail: &str| HirArtifactError::MalformedSnapshot {
        kind: "sexp",
        detail: detail.to_owned(),
    };
    if snapshot.indices().iter().any(
        |expr| matches!(expr, radix_types::IndexExpr::Infer(var) if var.0 >= snapshot.next_index_var()),
    ) {
        return Err(invalid("next index variable is not fresh"));
    }
    let mut seen_sites = FxHashSet::default();
    for (site_id, words) in snapshot.forwarded_builtin_policy_words() {
        if !seen_sites.insert(*site_id) {
            return Err(invalid("duplicate policy site"));
        }
        let mut seen_words = FxHashSet::default();
        for (authored, _) in words {
            if !seen_words.insert(authored.as_str()) {
                return Err(invalid("duplicate policy word"));
            }
        }
    }
    radix_types::TypeTable::from_snapshot(snapshot.clone()).map_err(|detail| invalid(&detail))?;
    Ok(())
}

/// Check decoded HIR, snapshots, semantic facts, and presentation before reconstruction.
///
/// `type_count` and `interner_len` must equal this artifact's snapshot lengths;
/// callers derive them from `artifact.types.type_count()` and `artifact.interner.len()`.
/// Index bounds come directly from the artifact. These supplied counts are used
/// as bounds without checking their equality to the snapshots. No live type table
/// or interner is needed, and no artifact data is changed. Empty tables and missing
/// optional HIR fields are allowed unless a checked reference requires their contents.
/// Header version/shape and source-identity checks are the caller's responsibility;
/// calling this function directly does not apply either codec's wire gates.
/// Reconstruction additionally requires seeded primitives and a valid
/// unspecified-shape cache, checked by `TypeTable::from_snapshot` rather than here.
///
/// Registries are collected before references are checked, so forward references
/// and gaps in allocated IDs are allowed. Interner uniqueness and transparent
/// type-chain checks precede presentation matching. Nested providers receive
/// separate checking contexts rather than borrowing the consumer's arenas.
/// Success covers the implemented walks, not full typing, definition uniqueness,
/// node-kind correctness for every side-table key, or general graph acyclicity.
///
/// # Errors
///
/// Returns the first detected `HirArtifactError::DanglingIndex` for a missing
/// reference, `HirArtifactError::InvalidPresentation` for inconsistent authored
/// forms/anchors, or `HirArtifactError::MalformedSnapshot` for structural defects
/// such as duplicate interner strings, cyclic transparent chains, duplicate
/// checked table keys, or unsupported imported field initializers. Errors are
/// values for the codec to propagate or wrap; no diagnostics are emitted here.
/// The order of checks is an implementation detail, not a stable error-priority
/// contract when an artifact contains several independent defects.
///
/// # Panics
///
/// There is no deliberate panic path when the companion snapshots are coherent.
/// Recursive tree, type-form, and eligibility-graph walks have no depth limit;
/// this is not a resource-exhaustion guard for arbitrary input.
#[cfg(test)]
pub(crate) fn validate_referential_integrity(
    artifact: &HirArtifact,
    type_count: usize,
    interner_len: usize,
) -> Result<(), HirArtifactError> {
    validate_referential_integrity_inner(artifact, type_count, interner_len, None, &[])
}

pub(crate) fn validate_referential_integrity_with_kernel_facts(
    artifact: &HirArtifact,
    type_count: usize,
    interner_len: usize,
    external_defs: Option<&ExternalDefinitionMap>,
    neutral_kernel_facts: &[crate::KernelNeutralFactsWire],
) -> Result<(), HirArtifactError> {
    if let Some(defs) = external_defs {
        defs.validate()?;
    }
    validate_referential_integrity_inner(
        artifact,
        type_count,
        interner_len,
        external_defs,
        neutral_kernel_facts,
    )
}

fn validate_referential_integrity_inner(
    artifact: &HirArtifact,
    type_count: usize,
    interner_len: usize,
    external_defs: Option<&ExternalDefinitionMap>,
    neutral_kernel_facts: &[crate::KernelNeutralFactsWire],
) -> Result<(), HirArtifactError> {
    // Collect identities before checking uses: declarations need not precede
    // references in serialized order.
    let mut def_registry = collect_def_registry(artifact);
    register_assoc_size_paths(&artifact.types, &mut def_registry, &artifact.interner)?;
    register_query_presentation_defs(artifact, &mut def_registry)?;
    collect_carried_provider_defs(&artifact.provider_units, &mut def_registry);

    // Reject external definitions that collide with locally declared HIR DefIds.
    if let Some(ext_defs) = external_defs {
        let local_defs = collect_local_hir_defs(artifact);
        for (ext_id, expectation) in ext_defs.iter() {
            if local_defs.contains(&ext_id) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "external definitions",
                    detail: format!(
                        "external DefId({}) from `{}` (`{}`) collides with local HIR declaration",
                        ext_id.0, expectation.provider, expectation.target,
                    ),
                });
            }
        }
    }

    // HirId registry: collect every HirId-bearing node in the tree (items +
    // statements + expressions) into a membership-test set. HirIds are
    // allocated by a monotonic counter in the lowerer, but error recovery
    // discards partially-constructed nodes, leaving gaps in the ID space.
    // A count-based bound would false-positive on those gaps; only a
    // membership test is correct.
    let hir_registry = collect_hir_registry(artifact);

    let variant_registry = collect_variant_registry(&artifact.hir, &artifact.resolver);
    let checks = IntegrityChecks {
        hir: &artifact.hir,
        types: artifact.types.types(),
        def_registry: &def_registry,
        variant_registry: &variant_registry,
        hir_registry: &hir_registry,
        type_count,
        interner_len,
        index_count: artifact.types.indices().len(),
        external_defs,
        allow_unresolved_family_patterns: std::cell::Cell::new(false),
    };

    // ── Top-level validation ───────────────────────────────────────────

    validate_interner(&artifact.interner)?;
    validate_type_chains(&artifact.types)?;

    // The HIR walk checks references, not whether analysis completed successfully.
    validate_deprecation_table(&artifact.deprecations, &checks)?;
    validate_items(&artifact.hir.items, &checks)?;
    if let Some(ref entry) = artifact.hir.entry {
        validate_block(entry, &checks)?;
    }
    for ann in &artifact.hir.entry_annotations {
        validate_annotation(ann, &checks)?;
    }
    if let Some(sym) = artifact.hir.entry_args_name {
        checks.check_symbol(sym)?;
    }

    let mut discard_ids = FxHashSet::default();
    for id in &artifact.discard_binding_exprs {
        checks.check_hir(*id)?;
        if !discard_ids.insert(*id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "discard bindings",
                detail: format!("duplicate expression id {}", id.0),
            });
        }
    }

    // Builtin-role tags are carried facts; membership does not recompute their roles.
    for (def_id, _) in &artifact.gpu_builtins {
        checks.check_def(*def_id)?;
    }

    // Facts must keep their callable/capture/type references through reconstruction.
    // Entry facts have no callable key; neither branch recomputes effects or captures.
    let mut seen_fact_defs = FxHashSet::default();
    for (def_id, fact) in &artifact.function_facts.entries {
        if !seen_fact_defs.insert(*def_id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "function facts",
                detail: format!("duplicate function facts row for DefId({})", def_id.0),
            });
        }
        checks.check_def_with_kinds(
            *def_id,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "function facts entry",
        )?;
        for edge in &fact.call_edges {
            checks.check_def_with_kinds(
                *edge,
                &[
                    ExternalDefKind::Function,
                    ExternalDefKind::Method,
                    ExternalDefKind::Variant,
                    ExternalDefKind::Struct,
                ],
                "function facts call edge",
            )?;
        }
        for capture in &fact.captures {
            checks.check_def(capture.def_id)?;
        }
        for (pd, _mode) in &fact.param_modes {
            checks.check_def(*pd)?;
        }
        if let Some(ty) = fact.err_ty {
            checks.check_type(ty)?;
        }
    }
    if let Some(ref entry_fact) = artifact.function_facts.entry {
        for edge in &entry_fact.call_edges {
            checks.check_def_with_kinds(
                *edge,
                &[
                    ExternalDefKind::Function,
                    ExternalDefKind::Method,
                    ExternalDefKind::Variant,
                    ExternalDefKind::Struct,
                ],
                "entry function facts call edge",
            )?;
        }
        for capture in &entry_fact.captures {
            checks.check_def(capture.def_id)?;
        }
        for (pd, _mode) in &entry_fact.param_modes {
            checks.check_def(*pd)?;
        }
        if let Some(ty) = entry_fact.err_ty {
            checks.check_type(ty)?;
        }
    }

    crate::callable_discipline::validate(artifact)?;
    validate_kernel_eligibility(&artifact.hir, &artifact.kernel_eligibility, &checks)?;

    // Only local identities have numeric membership here; qualified names remain
    // wire strings rather than triggering cross-module resolution during validation.
    for use_wire in &artifact.resolved_uses {
        if let crate::artifact::ResolvedUseKeyWire::Local(def_id) = use_wire.key {
            checks.check_def(def_id)?;
        }
        if let Some(enclosing) = use_wire.enclosing {
            checks.check_def(enclosing)?;
        }
        if let Some(local) = use_wire.local {
            checks.check_def(local)?;
        }
    }

    // Library entries also supply registry membership, so these checks alone
    // do not establish that an exported definition has an in-tree declaration.
    for def_id in artifact.libraries.bindings.keys() {
        checks.check_def(*def_id)?;
    }
    for binding in artifact.libraries.bindings.values() {
        checks.check_def(binding.local_def_id)?;
    }
    for def_id in artifact.libraries.items.keys() {
        checks.check_def(*def_id)?;
    }
    for item in artifact.libraries.items.values() {
        checks.check_def(item.def_id)?;
    }
    for def_id in artifact.libraries.exports.keys() {
        checks.check_def(*def_id)?;
    }
    for (pair, _) in artifact.libraries.reexports.keys() {
        checks.check_def(*pair)?;
    }

    // CLI binding symbols become keys in the argument record. Validate all scopes,
    // including global and per-command groups, against this exact interner.
    if let Some(program) = &artifact.cli_program {
        let check_cli_symbol = |symbol, spelling: &str| -> Result<(), HirArtifactError> {
            checks.check_symbol(symbol)?;
            if artifact.interner[symbol.0 as usize] != spelling {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "CLI symbol",
                    detail: format!("symbol does not match spelling {spelling:?}"),
                });
            }
            Ok(())
        };
        for command in &program.commands {
            check_cli_symbol(command.function_symbol, &command.function)?;
        }
        let groups = std::iter::once((&program.global_options, &program.global_operands))
            .chain(std::iter::once((&program.options, &program.operands)))
            .chain(
                program
                    .commands
                    .iter()
                    .map(|command| (&command.options, &command.operands)),
            );
        for (options, operands) in groups {
            for option in options {
                check_cli_symbol(option.binding_symbol, &option.binding)?;
            }
            for operand in operands {
                check_cli_symbol(operand.binding_symbol, &operand.binding)?;
            }
        }
    }

    // Conversion rows are uses of existing definitions, not declarations
    // that can establish their own membership in the registry.
    validate_resolver(&artifact.resolver, &checks)?;

    // Visit even unused arena slots: reconstruction retains the full snapshot, not
    // just the subset reachable from an expression's optional type.
    for ty in artifact.types.types() {
        validate_type(ty, &checks)?;
    }
    validate_indices(&artifact.types, &checks)?;

    // Persisted runtime guards keep their original sites and extent witnesses;
    // membership/boundary checks do not replace evaluating the guards at runtime.
    validate_shape_obligation_table(&artifact.shape_obligations, &checks)?;
    // Role IDs are carried selections, not roles rederived from declaration names.
    // None records no selected contract; binding vectors require membership only,
    // without checking uniqueness or whether each binding implements that role.
    {
        let roles = &artifact.contract_roles;
        for def_id in [roles.ordering, roles.closing, roles.sinking]
            .into_iter()
            .flatten()
        {
            checks.check_def_with_kinds(def_id, &[ExternalDefKind::Interface], "contract role")?;
        }
        for def_id in roles
            .ordering_bindings
            .iter()
            .chain(&roles.sinking_bindings)
        {
            checks.check_def_with_kinds(
                *def_id,
                &[ExternalDefKind::Interface],
                "contract role binding",
            )?;
        }
    }

    fn validate_kernel_row_header(
        def_id: radix_types::DefId,
        carried: &[radix_hir::HirId],
        seen: &mut FxHashSet<radix_types::DefId>,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_def_with_kinds(
            def_id,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "kernel requirement",
        )?;
        // Block-level range bindings have no HIR node; the producer reserves this
        // sentinel for their diagnostic-only reports. All other sites must exist.
        for &site in carried {
            if site != radix_hir::HirId(u32::MAX - 2) {
                checks.check_hir(site)?;
            }
        }
        if !seen.insert(def_id) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "kernel requirements",
                detail: format!("duplicate kernel row for DefId({})", def_id.0),
            });
        }
        Ok(())
    }

    fn validate_kernel_report_refs(
        callees: &[radix_types::DefId],
        extent_conditions: &[crate::artifact::KernelExtentConditionWire],
        failures: &[crate::artifact::KernelRequirementFailureWire],
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::KernelRequirementFailureWire as F;
        let kinds = &[
            ExternalDefKind::Function,
            ExternalDefKind::Method,
            ExternalDefKind::Variant,
            ExternalDefKind::Struct,
        ];
        for callee in callees {
            checks.check_def_with_kinds(*callee, kinds, "kernel requirement callee")?;
        }
        for condition in extent_conditions {
            validate_kernel_value_range(&condition.range, checks)?;
        }
        for failure in failures {
            match failure {
                F::CalleeNotAdmitted { callee } => {
                    checks.check_def_with_kinds(
                        *callee,
                        kinds,
                        "kernel requirement unadmitted callee",
                    )?;
                }
                F::IntermediateOutOfRange { range, .. } | F::StoreOutOfRange { range, .. } => {
                    validate_kernel_value_range(range, checks)?;
                }
                F::RecursiveCall
                | F::UnsupportedIntegerWidth { .. }
                | F::UnsupportedFloatWidth { .. }
                | F::UnsupportedIntegerRange { .. }
                | F::DivideByZeroPossible { .. }
                | F::NegativeShiftCountPossible { .. }
                | F::TensorEdgePolicyDeferred { .. }
                | F::CheckedStoreLoweringUnsupported { .. }
                | F::SaturatingLoweringDeferred { .. } => {}
            }
        }
        Ok(())
    }

    // Kernel/target keys must be unique to preserve reports during rebuilding.
    // Callees and shape terms are checked here; reports are not recomputed and
    // parameter terms in symbolic ranges are not membership-checked.
    let mut requirement_kernels = FxHashSet::default();
    for kernel in &artifact.kernel_requirements.kernels {
        validate_kernel_row_header(
            kernel.def_id,
            &kernel.carried_intermediates,
            &mut requirement_kernels,
            &checks,
        )?;
        let mut targets = FxHashSet::default();
        for report in &kernel.target_reports {
            if !targets.insert(report.target) {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "kernel requirements",
                    detail: format!("duplicate target row for DefId({})", kernel.def_id.0),
                });
            }
            validate_kernel_report_refs(
                &report.callees,
                &report.extent_conditions,
                &report.failures,
                &checks,
            )?;
        }
    }
    let mut neutral_kernels = FxHashSet::default();
    for facts in neutral_kernel_facts {
        validate_kernel_row_header(
            facts.def_id,
            &facts.carried_intermediates,
            &mut neutral_kernels,
            &checks,
        )?;
        validate_kernel_report_refs(
            &facts.callees,
            &facts.extent_conditions,
            &facts.failures,
            &checks,
        )?;
    }

    // Root policy tables rebuild keyed maps and sets, so duplicate identities
    // would silently discard facts. Dispatch calls require limes contexts, and
    // shifted markers require provenance; the reverse directions are not required.
    // Carried providers use the narrower reference-only helper above instead.
    let edge_policies = &artifact.tensor_edge_policies;
    let mut policy_calls = FxHashSet::default();
    for row in &edge_policies.calls {
        checks.check_hir(row.call)?;
        if !policy_calls.insert(row.call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate call row for HirId({})", row.call.0),
            });
        }
        validate_resolved_tensor_edge_policy(&row.policy, &checks)?;
        if !edge_policies
            .limes_contexts
            .iter()
            .any(|(call, _)| *call == row.call)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "call row for HirId({}) has no edge-policy context",
                    row.call.0
                ),
            });
        }
    }
    let mut shifted_expressions = FxHashSet::default();
    for expression in &edge_policies.shifted_expressions {
        checks.check_hir(*expression)?;
        if !shifted_expressions.insert(*expression) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted expression HirId({})", expression.0),
            });
        }
        if !edge_policies
            .shifted_view_expressions
            .iter()
            .any(|(id, _)| id == expression)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "shifted expression HirId({}) has no provenance",
                    expression.0
                ),
            });
        }
    }
    let mut shifted_view_expressions = FxHashSet::default();
    for (expression, context) in &edge_policies.shifted_view_expressions {
        checks.check_hir(*expression)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !shifted_view_expressions.insert(*expression) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted-view expression HirId({})", expression.0),
            });
        }
    }
    let mut shifted_bindings = FxHashSet::default();
    for binding in &edge_policies.shifted_bindings {
        checks.check_def(*binding)?;
        if !shifted_bindings.insert(*binding) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted binding DefId({})", binding.0),
            });
        }
        if !edge_policies
            .shifted_view_bindings
            .iter()
            .any(|(id, _)| id == binding)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("shifted binding DefId({}) has no provenance", binding.0),
            });
        }
    }
    let mut shifted_view_bindings = FxHashSet::default();
    for (binding, context) in &edge_policies.shifted_view_bindings {
        checks.check_def(*binding)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !shifted_view_bindings.insert(*binding) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate shifted-view binding DefId({})", binding.0),
            });
        }
    }
    let mut limes_contexts = FxHashSet::default();
    for (call, context) in &edge_policies.limes_contexts {
        checks.check_hir(*call)?;
        validate_tensor_shift_context(*context, &checks)?;
        if !limes_contexts.insert(*call) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!("duplicate edge-policy context HirId({})", call.0),
            });
        }
    }
    let mut functions = FxHashSet::default();
    for row in &edge_policies.function_requirements {
        checks.check_def(row.function)?;
        if !functions.insert(row.function) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: format!(
                    "duplicate function requirement row for DefId({})",
                    row.function.0
                ),
            });
        }
        for requirement in &row.requirements {
            checks.check_type(requirement.policy_type)?;
            checks.check_type(requirement.element_type)?;
        }
    }
    let mut providers = FxHashSet::default();
    for provider in &edge_policies.provider_impls {
        checks.check_type(provider.policy_type)?;
        checks.check_type(provider.element_type)?;
        if !providers.insert((provider.policy_type, provider.element_type, provider.rank)) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: "duplicate concrete provider identity".to_owned(),
            });
        }
        validate_resolved_tensor_edge_policy(&provider.policy, &checks)?;
        if matches!(
            provider.policy,
            crate::artifact::ResolvedTensorEdgePolicyWire::Deferred { .. }
        ) {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "tensor edge policies",
                detail: "concrete provider catalog contains a deferred policy".to_owned(),
            });
        }
    }
    validate_ordo_order_rows(edge_policies, &checks)?;
    validate_word_route_rows(edge_policies, &checks)?;
    validate_local_constant_facts(&artifact.hir, &artifact.local_constant_facts)?;
    validate_nested_providers(&artifact.provider_units)?;

    // Presentation matching follows type-chain validation because authored
    // named forms may follow alias, reference, and application chains.
    for hook in &artifact.presentation.test_hooks {
        validate_block(&hook.body, &checks)?;
    }
    validate_presentation(artifact, &artifact.presentation, &checks)?;

    // Provenance identities must survive loading; these checks do not rerun
    // borrow analysis or prove the truth of the recorded region relationships.
    for row in &artifact.capability_provenance.functions {
        checks.check_def(row.function)?;
        match &row.returned_borrow {
            crate::artifact::ReturnedBorrowWire::None => {}
            crate::artifact::ReturnedBorrowWire::Parameters(def_ids) => {
                for &def_id in def_ids {
                    checks.check_def(def_id)?;
                }
            }
            crate::artifact::ReturnedBorrowWire::ReceiverAndParameters {
                receiver,
                parameters,
            } => {
                checks.check_def(*receiver)?;
                for &def_id in parameters {
                    checks.check_def(def_id)?;
                }
            }
            crate::artifact::ReturnedBorrowWire::Parameter(def_id)
            | crate::artifact::ReturnedBorrowWire::Receiver(def_id)
            | crate::artifact::ReturnedBorrowWire::Definition(def_id) => {
                checks.check_def(*def_id)?;
            }
        }
        for relationship in &row.required_regions {
            checks.check_def(relationship.from)?;
            checks.check_def(relationship.to)?;
        }
        for last_use in &row.last_uses {
            checks.check_def(last_use.borrower)?;
            checks.check_hir(last_use.site)?;
        }
    }

    // Generic witnesses retain their kind; a size ID must not be interpreted as a
    // type ID merely because the two dense arenas happen to have similar lengths.
    validate_generic_calls(&artifact.resolved_generic_calls, &checks)?;
    crate::conversion_policy::validate(&artifact.hir, &artifact.conversion_policy_verdicts)?;

    // Backward companions are generated later, so their reserved identity
    // family, rather than an in-tree HIR declaration, is the acceptance
    // criterion. Their declared lane metadata also makes the identity available
    // to ordinary references. Selected parameter symbols, lane/companion
    // compatibility, and duplicate primal rows are not checked by this loop.
    for entry in &artifact.radix_lanes {
        checks.check_def_with_kinds(
            entry.def_id,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "radix lane entry",
        )?;
        if let Some(backward) = &entry.backward {
            checks.check_symbol(backward.companion_name)?;
            checks.check_companion_def(backward.companion_def_id)?;
            if let Some(saved) = &backward.forward_saved {
                checks.check_symbol(saved.companion_name)?;
                checks.check_companion_def(saved.companion_def_id)?;
                checks.check_companion_def(saved.saves_def_id)?;
                if let Some(saves_type) = saved.saves_type {
                    checks.check_symbol(saves_type)?;
                }
            }
        }
    }

    Ok(())
}

/// Check reduction-prelude witnesses against the serialized reduction trees.
///
mod reduction_preludes;
use reduction_preludes::*;

/// Collect every `DefId` referenced or declared anywhere in `artifact` for fresh-ID collision checks.
pub(crate) fn collect_all_def_ids_for_pass(
    artifact: &HirArtifact,
) -> FxHashSet<radix_types::DefId> {
    let mut defs = collect_def_registry(artifact);
    collect_carried_provider_defs(&artifact.provider_units, &mut defs);
    for &(path, base, _) in artifact.types.assoc_size_value_indices() {
        defs.insert(path);
        defs.insert(base);
    }
    for coord in &artifact.presentation.loops.labeled_coordinates {
        if coord.stmt_id.is_none() {
            defs.insert(coord.label_local);
        }
    }
    for candidate in &artifact.presentation.loops.group_key_candidates {
        defs.insert(candidate.def_id);
    }
    for index in artifact.types.indices() {
        if let radix_types::IndexExpr::Runtime(source) = index {
            match source {
                radix_types::RuntimeExtentId::ScalarBinding(id)
                | radix_types::RuntimeExtentId::TensorBindingElementAxis { binding: id, .. }
                | radix_types::RuntimeExtentId::TensorBindingAxis { binding: id, .. }
                | radix_types::RuntimeExtentId::TensorFieldAxis { binding: id, .. } => {
                    defs.insert(*id);
                }
                _ => {}
            }
        }
    }
    for row in &artifact.resolved_generic_calls {
        if let Some(callee) = row.callee {
            defs.insert(callee);
        }
    }
    for row in &artifact.resolver.conversion_rows {
        if let Some(fn_def) = row.fn_def_id {
            defs.insert(fn_def);
        }
    }
    for (def_id, _) in &artifact.resolver.module_bindings {
        defs.insert(*def_id);
    }
    for (def_id, _) in &artifact.resolver.selective_shader_contract_roles {
        defs.insert(*def_id);
    }
    for (def_id, fact) in &artifact.function_facts.entries {
        defs.insert(*def_id);
        defs.extend(fact.call_edges.iter().copied());
        defs.extend(fact.captures.iter().map(|c| c.def_id));
        defs.extend(fact.param_modes.iter().map(|(id, _)| *id));
    }
    if let Some(entry) = &artifact.function_facts.entry {
        defs.extend(entry.call_edges.iter().copied());
        defs.extend(entry.captures.iter().map(|c| c.def_id));
        defs.extend(entry.param_modes.iter().map(|(id, _)| *id));
    }
    for (def_id, row) in &artifact.kernel_eligibility.functions {
        defs.insert(*def_id);
        defs.extend(row.dependencies.iter().copied());
        for reason in &row.reasons {
            match reason {
                crate::artifact::EligibilityReasonWire::Dependency(id)
                | crate::artifact::EligibilityReasonWire::UnresolvedDependency(id) => {
                    defs.insert(*id);
                }
                _ => {}
            }
        }
    }
    for kernel in &artifact.kernel_requirements.kernels {
        defs.insert(kernel.def_id);
        for report in &kernel.target_reports {
            defs.extend(report.callees.iter().copied());
        }
    }
    for row in &artifact.capability_provenance.functions {
        defs.insert(row.function);
        for rel in &row.required_regions {
            defs.insert(rel.from);
            defs.insert(rel.to);
        }
        for last in &row.last_uses {
            defs.insert(last.borrower);
        }
    }
    for entry in &artifact.radix_lanes {
        defs.insert(entry.def_id);
    }
    for (def_id, _) in &artifact.gpu_builtins {
        defs.insert(*def_id);
    }
    for u in &artifact.resolved_uses {
        if let crate::artifact::ResolvedUseKeyWire::Local(id) = u.key {
            defs.insert(id);
        }
        if let Some(id) = u.enclosing {
            defs.insert(id);
        }
        if let Some(id) = u.local {
            defs.insert(id);
        }
    }
    for fact in &artifact.local_constant_facts {
        defs.insert(fact.owner);
        defs.insert(fact.local);
        defs.extend(fact.dependencies.iter().copied());
    }
    for row in &artifact.shape_obligations.functions {
        defs.insert(row.function);
    }
    for row in &artifact.shape_obligations.function_size_bindings {
        defs.insert(row.function);
    }
    for row in &artifact.tensor_edge_policies.function_requirements {
        defs.insert(row.function);
    }
    defs.extend(
        artifact
            .tensor_edge_policies
            .shifted_bindings
            .iter()
            .copied(),
    );
    defs.extend(
        artifact
            .tensor_edge_policies
            .shifted_view_bindings
            .iter()
            .map(|(id, _)| *id),
    );
    let roles = &artifact.contract_roles;
    for id in [roles.ordering, roles.closing, roles.sinking]
        .into_iter()
        .flatten()
    {
        defs.insert(id);
    }
    defs.extend(roles.ordering_bindings.iter().copied());
    defs.extend(roles.sinking_bindings.iter().copied());
    defs.extend(artifact.deprecations.defs.iter().map(|(id, _)| *id));
    defs.extend(
        artifact
            .deprecations
            .members
            .iter()
            .map(|(owner, _, _)| *owner),
    );
    if let Some(ctor) = artifact.conversation_constructor {
        defs.insert(ctor);
    }
    for mark in &artifact.presentation.decls.marks {
        defs.insert(mark.def_id());
    }
    for binding in &artifact.presentation.bindings.function_modifiers {
        defs.insert(binding.local);
    }
    for owner in &artifact.presentation.trivia.owners {
        if let Some(radix_hir::HirOwnerRef::Def(id)) = owner.semantic {
            defs.insert(id);
        }
    }
    for row in &artifact.callable_discipline {
        match row.key {
            crate::CallableDisciplineKeyWire::Function(id)
            | crate::CallableDisciplineKeyWire::Method(id, _)
            | crate::CallableDisciplineKeyWire::InterfaceMethod(id, _) => {
                defs.insert(id);
            }
            crate::CallableDisciplineKeyWire::Closure(_) => {}
        }
    }
    defs
}

/// Collect every `HirId` referenced or declared anywhere in `artifact` for fresh-ID collision checks.
pub(crate) fn collect_all_hir_ids_for_pass(artifact: &HirArtifact) -> FxHashSet<radix_hir::HirId> {
    let mut ids = collect_hir_registry(artifact);
    ids.extend(artifact.discard_binding_exprs.iter().copied());
    for row in &artifact.resolved_generic_calls {
        if let Some(id) = row.call_id {
            ids.insert(id);
        }
    }
    for row in &artifact.shape_obligations.calls {
        ids.insert(row.call);
    }
    for row in &artifact.shape_obligations.call_size_bindings {
        ids.insert(row.call);
    }
    for row in &artifact.shape_obligations.stores {
        ids.insert(row.initializer);
    }
    ids.extend(artifact.shape_obligations.proven_indexes.iter().copied());
    ids.extend(artifact.shape_obligations.proven_slices.iter().copied());
    ids.extend(artifact.shape_obligations.proven_ats.iter().copied());
    ids.extend(artifact.shape_obligations.suffix_slices.iter().copied());
    for row in &artifact.tensor_edge_policies.calls {
        ids.insert(row.call);
    }
    ids.extend(
        artifact
            .tensor_edge_policies
            .shifted_expressions
            .iter()
            .copied(),
    );
    for (id, ctx) in &artifact.tensor_edge_policies.shifted_view_expressions {
        ids.insert(*id);
        ids.insert(ctx.shift_expression);
    }
    for (id, ctx) in &artifact.tensor_edge_policies.limes_contexts {
        ids.insert(*id);
        ids.insert(ctx.shift_expression);
    }
    for row in &artifact.tensor_edge_policies.ordo_order {
        ids.insert(row.lhs);
    }
    for row in &artifact.tensor_edge_policies.word_routes {
        ids.insert(row.site);
    }
    for row in &artifact.capability_provenance.functions {
        for last in &row.last_uses {
            ids.insert(last.site);
        }
    }
    for kernel in &artifact.kernel_requirements.kernels {
        ids.extend(kernel.carried_intermediates.iter().copied());
    }
    for row in &artifact.callable_discipline {
        if let crate::CallableDisciplineKeyWire::Closure(id) = row.key {
            ids.insert(id);
        }
    }
    for (id, _) in &artifact.conversion_policy_verdicts {
        ids.insert(*id);
    }
    for payload in &artifact.presentation.exprs.payloads {
        ids.insert(payload.expr_id());
    }
    for mark in &artifact.presentation.exprs.marks {
        ids.insert(mark.id());
    }
    for owner in &artifact.presentation.trivia.owners {
        if let Some(radix_hir::HirOwnerRef::Hir(id)) = owner.semantic {
            ids.insert(id);
        }
    }
    for index in artifact.types.indices() {
        if let radix_types::IndexExpr::Runtime(
            radix_types::RuntimeExtentId::ScalarExpression { expression }
            | radix_types::RuntimeExtentId::ExpressionAxis { expression, .. }
            | radix_types::RuntimeExtentId::ExpressionFieldAxis { expression, .. },
        ) = index
        {
            ids.insert(radix_hir::HirId(*expression));
        }
    }
    ids
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;
