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

#[path = "type_form_validation.rs"]
mod type_form_validation;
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

/// Collect definitions declared locally by this artifact's own HIR (items, entry block,
/// presentation test hooks, and generated backward companions), excluding imported resolver
/// interfaces and carried provider units.
fn collect_local_hir_defs(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut registry = FxHashSet::default();
    collect_item_defs(&artifact.hir.items, &mut registry);
    if let Some(ref entry) = artifact.hir.entry {
        collect_block_defs(entry, &mut registry);
    }
    for hook in &artifact.presentation.test_hooks {
        collect_block_defs(&hook.body, &mut registry);
    }
    for entry in &artifact.radix_lanes {
        if let Some(backward) = &entry.backward {
            registry.insert(backward.companion_def_id);
            if let Some(saved) = &backward.forward_saved {
                registry.insert(saved.companion_def_id);
                registry.insert(saved.saves_def_id);
            }
        }
    }
    registry
}

// ---------------------------------------------------------------------------
// Referential integrity validation
// ---------------------------------------------------------------------------

/// Collect the artifact's local accepted identities and generated backward companions.
///
/// HIR declarations, selected binding sites, library entries, and imported
/// nominal exports supply membership. Provider definitions are added separately after
/// local projection identities are registered. Backward companions have no HIR item, but their lane
/// metadata declares the identities that generated function references resolve to.
/// This set does not prove uniqueness or definition kind. Ordinary references
/// pass if present here or if `is_builtin` accepts them.
fn collect_def_registry(artifact: &HirArtifact) -> FxHashSet<radix_types::DefId> {
    let mut registry =
        collect_def_registry_for_parts(&artifact.hir, &artifact.libraries, &artifact.resolver);
    for hook in &artifact.presentation.test_hooks {
        collect_block_defs(&hook.body, &mut registry);
    }
    for entry in &artifact.radix_lanes {
        if let Some(backward) = &entry.backward {
            registry.insert(backward.companion_def_id);
            if let Some(saved) = &backward.forward_saved {
                registry.insert(saved.companion_def_id);
                registry.insert(saved.saves_def_id);
            }
        }
    }
    registry
}

/// Register synthetic size-read paths only after validating their projection rows.
fn register_assoc_size_paths(
    types: &radix_types::TypeTableSnapshot,
    registry: &mut FxHashSet<radix_types::DefId>,
    interner: &[String],
) -> Result<(), HirArtifactError> {
    let mut paths = FxHashSet::default();
    for &(path, base, index) in types.assoc_size_value_indices() {
        let valid_base = !base.is_builtin() && registry.contains(&base);
        let valid_index = match types.indices().get(index.0 as usize) {
            Some(radix_types::IndexExpr::Param(symbol)) => interner
                .get(symbol.0 as usize)
                .is_some_and(|name| radix_types::parse_assoc_size(name).is_some()),
            _ => false,
        };
        if !valid_base
            || !valid_index
            || path.is_builtin()
            || path == radix_types::DefId::INVALID
            || registry.contains(&path)
            || !paths.insert(path)
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "associated-size value projections",
                detail: "invalid projection identity, base, or index".to_owned(),
            });
        }
    }
    registry.extend(paths);
    Ok(())
}

/// Add the definition sites owned by provider-carried units to the
/// consumer's registry. A consumer's library-call signatures legitimately
/// name nominal defs owned by a provider (for example `fault.IoFault` in the
/// `err_ty` of an imported `fs` function), and those defs are absent from the
/// consumer's own arenas and resolver snapshot. Without them the referential
/// walk rejects valid consumer tables with a false `DanglingIndex`.
fn collect_carried_provider_defs(
    units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use crate::artifact::ProviderCarriageEntryWire;

    for entry in units.values() {
        let ProviderCarriageEntryWire::Unit(provider) = entry else {
            continue;
        };
        registry.extend(collect_def_registry_for_parts(
            &provider.hir,
            &radix_hir::LibraryRegistry::default(),
            &provider.resolver,
        ));
        for entry in &provider.radix_lanes {
            if let Some(backward) = &entry.backward {
                registry.insert(backward.companion_def_id);
                if let Some(saved) = &backward.forward_saved {
                    registry.insert(saved.companion_def_id);
                    registry.insert(saved.saves_def_id);
                }
            }
        }
        collect_carried_provider_defs(&provider.nested, registry);
    }
}

/// Gather identities accepted for one HIR/library/resolver combination.
///
/// Library identities and imported nominal/method exports stand in for declarations
/// absent from local HIR. Type-arena references and conversion-row function uses do
/// not create membership. A set records existence, not duplicate-definition errors.
/// Entry-annotation contract IDs establish membership here, unlike item-annotation contracts;
/// pattern constructor references are validated against enum declarations separately.
fn collect_def_registry_for_parts(
    hir: &radix_hir::HirModule,
    libraries: &radix_hir::LibraryRegistry,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut registry = FxHashSet::default();

    collect_item_defs(&hir.items, &mut registry);

    if let Some(ref entry) = hir.entry {
        collect_block_defs(entry, &mut registry);
    }

    // Entry contracts also establish membership here, unlike item-annotation
    // contracts. Their later membership check is not independent evidence of
    // a declaration; expression payloads can contribute actual binding sites.
    for ann in &hir.entry_annotations {
        if let Some(def_id) = ann.contract_id {
            registry.insert(def_id);
        }
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr_defs(e, &mut registry);
            }
        }
    }

    // Imported library identities can lack local HIR declarations. Both keys
    // and payload IDs are accepted; collection does not prove they agree.
    for def_id in libraries.bindings.keys() {
        registry.insert(*def_id);
    }
    for binding in libraries.bindings.values() {
        registry.insert(binding.local_def_id);
    }
    for def_id in libraries.items.keys() {
        registry.insert(*def_id);
    }
    for item in libraries.items.values() {
        registry.insert(item.def_id);
    }
    for def_id in libraries.exports.keys() {
        registry.insert(*def_id);
    }
    for (pair, _) in libraries.reexports.keys() {
        registry.insert(*pair);
    }
    // Registry conversion rows name ordinary in-tree functions; their def
    // sites come from the HIR walk above, so a row naming any other def
    // fails the membership check below instead of self-blessing here.

    // Imported-nominal def sites from the resolver snapshot. The resolver
    // allocates imported nominal types (structs, enums, interfaces) as fresh
    // unit-local DefIds and carries each one as a file-interface export
    // identity (`Struct` exports and `Type` exports with `Some(def_id)`); the
    // definition site lives only in the resolver snapshot on the wire, not
    // in a serialized resolver symbol map. Without collecting these sites,
    // valid imported nominal references would fail membership checks. The
    // type arena uses the same identities for Struct/Enum/Interface; a def
    // mentioned only by that arena does not establish its own membership.
    for (_, iface) in &resolver.file_interfaces {
        for (_, export) in &iface.exports {
            match export {
                crate::artifact::FileExportSnapshot::Struct {
                    def_id, methods, ..
                } => {
                    registry.insert(*def_id);
                    for method in methods {
                        registry.insert(method.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Enum {
                    def_id, variants, ..
                } => {
                    registry.insert(*def_id);
                    for variant in variants {
                        registry.insert(variant.def_id);
                    }
                }
                crate::artifact::FileExportSnapshot::Space {
                    def_id,
                    axes,
                    methods,
                    ..
                } => {
                    registry.insert(*def_id);
                    for (_, axis_def) in axes {
                        registry.insert(*axis_def);
                    }
                    for (_, method_def) in methods {
                        registry.insert(*method_def);
                    }
                }
                crate::artifact::FileExportSnapshot::Type {
                    def_id: Some(d), ..
                } => {
                    registry.insert(*d);
                }
                crate::artifact::FileExportSnapshot::Type { def_id: None, .. }
                | crate::artifact::FileExportSnapshot::Function(_) => {}
            }
        }
    }

    registry
}

/// Collect only variant identities backed by a declaration, not arbitrary pattern references.
fn collect_variant_registry(
    hir: &radix_hir::HirModule,
    resolver: &crate::artifact::ResolverSnapshot,
) -> FxHashSet<radix_types::DefId> {
    let mut variants = FxHashSet::default();
    for item in &hir.items {
        if let radix_hir::HirItemKind::Enum(decl) = &item.kind {
            variants.extend(decl.variants.iter().map(|variant| variant.def_id));
        }
    }
    for (_, interface) in &resolver.file_interfaces {
        for (_, export) in &interface.exports {
            if let crate::artifact::FileExportSnapshot::Enum { variants: rows, .. } = export {
                variants.extend(rows.iter().map(|variant| variant.def_id));
            }
        }
    }
    variants
}

/// Register item-owned identities and bindings reachable from their payloads.
///
/// Folded constants retain authored subtrees on the wire; those subtrees contribute
/// identities too. Imported declarations are represented by the import's local IDs.
fn collect_item_defs(items: &[radix_hir::HirItem], registry: &mut FxHashSet<radix_types::DefId>) {
    use radix_hir::HirItemKind;

    for item in items {
        registry.insert(item.def_id);
        for ann in &item.annotations {
            collect_annotation_defs(ann, registry);
        }
        match &item.kind {
            HirItemKind::Function(func) => {
                collect_function_defs(func, registry);
            }
            HirItemKind::Struct(s) => {
                for tp in &s.type_params {
                    registry.insert(tp.def_id);
                }
                for field in &s.fields {
                    registry.insert(field.def_id);
                    for ann in &field.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr_defs(init, registry);
                    }
                }
                for method in &s.methods {
                    registry.insert(method.def_id);
                    for ann in &method.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_function_defs(&method.func, registry);
                }
            }
            HirItemKind::Enum(e) => {
                for tp in &e.type_params {
                    registry.insert(tp.def_id);
                }
                for variant in &e.variants {
                    registry.insert(variant.def_id);
                }
            }
            HirItemKind::Interface(iface) => {
                for tp in &iface.type_params {
                    registry.insert(tp.def_id);
                }
                for size in &iface.sizes {
                    registry.insert(size.def_id);
                    for ann in &size.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                }
                // A required signature is a definition site on the wire: its
                // def_id is the identity member trivia and a type-parameter
                // bound call target. Struct methods register above; without
                // this row the validator rejects those keys as dangling.
                for method in &iface.methods {
                    registry.insert(method.def_id);
                    for param in &method.params {
                        collect_param_defs(param, registry);
                    }
                }
            }
            HirItemKind::TypeAlias(a) => {
                for tp in &a.type_params {
                    registry.insert(tp.def_id);
                }
            }
            HirItemKind::Schema(_schema) => {
                // The item def_id is registered above; schema columns carry
                // symbols and type ids, never def ids of their own.
            }
            HirItemKind::Constant(c) => {
                collect_expr_defs(&c.value, registry);
                // A `comptime { … }` initializer keeps its authored body in
                // `statica.authored` after folding replaced `value`; that body
                // is still on the wire, so its defs must be registered too.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr_defs(authored, registry);
                }
            }
            HirItemKind::Import(imp) => {
                for ii in &imp.items {
                    registry.insert(ii.def_id);
                }
            }
            HirItemKind::Space(space) => {
                for tp in &space.type_params {
                    registry.insert(tp.def_id);
                }
                for axis in &space.axes {
                    registry.insert(axis.def_id);
                    for ann in &axis.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&axis.domain, registry);
                }
                if let Some(derived) = &space.derived {
                    collect_space_expr_defs(derived, registry);
                }
                for constraint in &space.constraints {
                    for ann in &constraint.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&constraint.predicate, registry);
                }
                for method in &space.methods {
                    registry.insert(method.def_id);
                    for ann in &method.annotations {
                        collect_annotation_defs(ann, registry);
                    }
                    collect_expr_defs(&method.body, registry);
                }
            }
        }
    }
}

fn collect_space_expr_defs(
    space: &radix_hir::HirSpaceExpr,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    match &space.kind {
        radix_hir::HirSpaceExprKind::Named { .. } => {}
        radix_hir::HirSpaceExprKind::Paren(inner)
        | radix_hir::HirSpaceExprKind::Specialize { base: inner, .. } => {
            collect_space_expr_defs(inner, registry);
        }
        radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
            collect_space_expr_defs(base, registry);
            for constraint in constraints {
                for ann in &constraint.annotations {
                    collect_annotation_defs(ann, registry);
                }
                collect_expr_defs(&constraint.predicate, registry);
            }
        }
        radix_hir::HirSpaceExprKind::Binary { left, right, .. } => {
            collect_space_expr_defs(left, registry);
            collect_space_expr_defs(right, registry);
        }
    }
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

/// Register generic parameters, value parameters, and nested sites in defaults
/// or the body; the caller registers the function and its annotations. Defaults
/// can introduce closures, `itera` bindings, and `cape` bindings; skipping them
/// false-rejects a valid artifact at `check_def`.
fn collect_function_defs(
    func: &radix_hir::HirFunction,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for tp in &func.type_params {
        registry.insert(tp.def_id);
    }
    for param in &func.params {
        collect_param_defs(param, registry);
    }
    if let Some(ref cli) = func.cli_args {
        collect_param_defs(cli, registry);
    }
    if let Some(ref body) = func.body {
        collect_block_defs(body, registry);
    }
}

/// Register a parameter and any binding sites nested in its optional default.
fn collect_param_defs(param: &radix_hir::HirParam, registry: &mut FxHashSet<radix_types::DefId>) {
    registry.insert(param.def_id);
    if let Some(ref init) = param.default {
        collect_expr_defs(init, registry);
    }
}

/// Collect definition-site `DefIds` from a HIR block, recursing into
/// statements and expressions.
fn collect_block_defs(block: &radix_hir::HirBlock, registry: &mut FxHashSet<radix_types::DefId>) {
    use radix_hir::HirStatementKind;

    for stmt in &block.statements {
        if let HirStatementKind::Local(local) = &stmt.kind {
            registry.insert(local.def_id);
        }
        collect_stmt_expr_defs(&stmt.kind, registry);
    }
    if let Some(ref expr) = block.expr {
        collect_expr_defs(expr, registry);
    }
}

/// Collect bindings nested in a statement's executable expression/block payloads.
///
/// The caller registers the local statement's own definition; this helper reaches
/// any further definitions introduced inside its initializer or guarded bodies.
fn collect_stmt_expr_defs(
    kind: &radix_hir::HirStatementKind,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirStatementKind;
    match kind {
        HirStatementKind::Local(local) => {
            if let Some(ref init) = local.init {
                collect_expr_defs(init, registry);
            }
        }
        HirStatementKind::Expr(expr)
        | HirStatementKind::Return(Some(expr))
        | HirStatementKind::ReturnThread(Some(expr))
        | HirStatementKind::ReduceNext(expr) => {
            collect_expr_defs(expr, registry);
        }
        HirStatementKind::IncDec(inc) => {
            collect_expr_defs(&inc.target, registry);
        }
        HirStatementKind::Guard(cust) => {
            for clause in &cust.clauses {
                collect_expr_defs(&clause.cond, registry);
                collect_block_defs(&clause.body, registry);
            }
        }
        HirStatementKind::Break
        | HirStatementKind::Continue
        | HirStatementKind::Pass
        | HirStatementKind::Return(None)
        | HirStatementKind::ReturnThread(None)
        | HirStatementKind::ReduceStop
        | HirStatementKind::UnsupportedReduceStop => {}
    }
}

/// Collect definition-site `DefIds` from annotation expression payloads.
///
/// Annotation expressions may introduce bindings just like body expressions.
/// Contract IDs are references, not declarations, and are not registered here.
fn collect_annotation_defs(
    ann: &radix_hir::HirAnnotation,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    for field in &ann.fields {
        if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
            collect_expr_defs(e, registry);
        }
    }
}

/// Collect inline binding sites and their descendants from an expression tree.
///
/// Loops, closures, reductions, and catches introduce definitions without a local
/// statement. Ordinary `Path` and variant-pattern references do not create membership, so a
/// dangling definition cannot validate itself merely by appearing in the HIR tree.
fn collect_expr_defs(
    expr: &radix_hir::HirExpression,
    registry: &mut FxHashSet<radix_types::DefId>,
) {
    use radix_hir::HirExpressionKind;
    use radix_hir::HirStatementKind;

    match &expr.kind {
        HirExpressionKind::Path(_)
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Embed(_)
        | HirExpressionKind::Empty
        | HirExpressionKind::ReadLine
        | HirExpressionKind::Error => {}
        HirExpressionKind::Marked { expr, .. } => collect_expr_defs(expr, registry),
        HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            binding,
            filter,
            body,
            identity,
            prelude,
            raw_binding,
            ..
        } => {
            collect_expr_defs(source, registry);
            for extra in lockstep {
                collect_expr_defs(&extra.source, registry);
                registry.insert(extra.binding.0);
                if let Some((id, _)) = extra.raw_binding {
                    registry.insert(id);
                }
            }
            for (id, _) in coordinates.iter().chain(walk_coordinates) {
                registry.insert(*id);
            }
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some((id, _)) = raw_binding {
                registry.insert(*id);
            }
            for stmt in prelude {
                if let HirStatementKind::Local(local) = &stmt.kind {
                    registry.insert(local.def_id);
                }
                collect_stmt_expr_defs(&stmt.kind, registry);
            }
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
            if let Some(identity) = identity {
                collect_expr_defs(identity, registry);
            }
        }
        HirExpressionKind::CarriedReduction { init, carry, walk } => {
            collect_expr_defs(init, registry);
            registry.insert(carry.0);
            collect_expr_defs(walk, registry);
        }
        HirExpressionKind::CarriedReduce {
            init, carry, nest, ..
        } => {
            collect_expr_defs(init, registry);
            registry.insert(carry.0);
            collect_expr_defs(nest, registry);
        }
        HirExpressionKind::Scan {
            source,
            coordinates,
            group,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            for (id, _) in coordinates {
                registry.insert(*id);
            }
            registry.insert(binding.0);
            if let Some(group) = group {
                collect_expr_defs(group, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Sort {
            source,
            binding,
            body,
            ..
        } => {
            collect_expr_defs(source, registry);
            if let Some((id, _)) = binding {
                registry.insert(*id);
            }
            if let Some(body) = body {
                collect_block_defs(body, registry);
            }
        }
        HirExpressionKind::ShapedCompare(compare) => {
            collect_expr_defs(compare.operands.left(), registry);
            collect_expr_defs(compare.operands.right(), registry);
        }
        HirExpressionKind::Comptime(inner)
        | HirExpressionKind::Format { value: inner, .. }
        | HirExpressionKind::Unary(_, inner)
        | HirExpressionKind::Ref(_, inner)
        | HirExpressionKind::Deref(inner) => {
            collect_expr_defs(inner, registry);
        }
        HirExpressionKind::CopyInto { target, value } => {
            collect_expr_defs(target, registry);
            collect_expr_defs(value, registry);
        }
        HirExpressionKind::SinkInto { sink, item } => {
            collect_expr_defs(sink, registry);
            collect_expr_defs(item, registry);
        }
        HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            collect_expr_defs(lhs, registry);
            collect_expr_defs(rhs, registry);
        }
        HirExpressionKind::Call(callee, _, args, _) => {
            collect_expr_defs(callee, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Gradient {
            call,
            selected_arguments,
        } => {
            collect_expr_defs(call, registry);
            for selector in selected_arguments {
                collect_expr_defs(selector, registry);
            }
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            collect_expr_defs(receiver, registry);
            for arg in args {
                collect_expr_defs(&arg.expr, registry);
            }
        }
        HirExpressionKind::Field(target, _) => {
            collect_expr_defs(target, registry);
        }
        HirExpressionKind::Index(target, index) => {
            collect_expr_defs(target, registry);
            collect_expr_defs(index, registry);
        }
        HirExpressionKind::OptionalChain(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirOptionalChainKind::Member(_) => {}
                radix_hir::HirOptionalChainKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirOptionalChainKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::NonNull(base, chain) => {
            collect_expr_defs(base, registry);
            match chain {
                radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                radix_hir::HirNonNullKind::Index(e) => collect_expr_defs(e, registry),
                radix_hir::HirNonNullKind::Call(args) => {
                    for arg in args {
                        collect_expr_defs(&arg.expr, registry);
                    }
                }
            }
        }
        HirExpressionKind::Block(block) => collect_block_defs(block, registry),
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => {
            collect_expr_defs(cond, registry);
            collect_block_defs(then_block, registry);
            if let Some(cape) = then_catch {
                registry.insert(cape.binding_def_id);
                collect_block_defs(&cape.body, registry);
            }
            if let Some(else_block) = else_block {
                collect_block_defs(else_block, registry);
            }
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => {
            for s in scrutinees {
                collect_expr_defs(s, registry);
            }
            for arm in arms {
                for pat in &arm.patterns {
                    collect_pattern_defs(pat, registry);
                }
                collect_expr_defs(&arm.body, registry);
            }
        }
        HirExpressionKind::PolicyDispatch { arms, .. } => {
            for arm in arms {
                collect_expr_defs(&arm.body, registry);
            }
        }
        HirExpressionKind::PolicyTest { .. } => {}
        HirExpressionKind::For {
            coordinates,
            binding: def_id,
            iter: iterable,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            registry.insert(*def_id);
            collect_expr_defs(iterable, registry);
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard,
            filter,
            body,
            ..
        } => {
            for (coordinate_def_id, _) in coordinates {
                registry.insert(*coordinate_def_id);
            }
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for source in sources {
                collect_expr_defs(source, registry);
            }
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(body, registry);
        }
        // Field-walk binders are definition sites recorded on the node with
        // their source spellings.
        HirExpressionKind::ForFields {
            source,
            name_binding,
            value_binding,
            guard,
            filter,
            authored_body,
            steps,
            ..
        } => {
            registry.insert(*name_binding);
            registry.insert(*value_binding);
            collect_expr_defs(source, registry);
            if let Some(guard) = guard {
                collect_expr_defs(&guard.cond, registry);
            }
            if let Some(filter) = filter {
                collect_expr_defs(filter, registry);
            }
            collect_block_defs(authored_body, registry);
            for step in steps {
                collect_block_defs(&step.body, registry);
            }
        }
        // A field map's binder is a definition site recorded on the node.
        HirExpressionKind::MapFields {
            source,
            binder,
            additional,
            name_binding,
            authored_body,
            steps,
            ..
        } => {
            registry.insert(*binder);
            for (source, def, _) in additional {
                registry.insert(*def);
                collect_expr_defs(source, registry);
            }
            if let Some((def, _)) = name_binding {
                registry.insert(*def);
            }
            collect_expr_defs(source, registry);
            collect_block_defs(authored_body, registry);
            for step in steps {
                collect_block_defs(&step.body, registry);
            }
        }
        // Range-product binders are definition sites, so paths in the body
        // must be able to resolve them even though no local statement declares them.
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            ..
        } => {
            for (binding_def_id, _) in bindings {
                registry.insert(*binding_def_id);
            }
            for range in ranges {
                collect_expr_defs(range, registry);
            }
            collect_block_defs(body, registry);
        }
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            collect_expr_defs(start, registry);
            collect_expr_defs(end, registry);
            if let Some(s) = step {
                collect_expr_defs(s, registry);
            }
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        }
        | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
            target,
            source,
            recovery,
            ..
        }) => {
            collect_expr_defs(target, registry);
            collect_expr_defs(source, registry);
            if let Some(recovery) = recovery {
                collect_expr_defs(recovery, registry);
            }
        }
        HirExpressionKind::Array(elements) => {
            for elem in elements {
                match elem {
                    radix_hir::HirArrayElement::Expr(e) | radix_hir::HirArrayElement::Spread(e) => {
                        collect_expr_defs(e, registry);
                    }
                    radix_hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        HirExpressionKind::Struct(_, fields) => {
            for (_, e) in fields {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::Tuple(elements, _) => {
            for e in elements {
                collect_expr_defs(e, registry);
            }
        }
        HirExpressionKind::FormatCall(_, args) => {
            for a in args {
                collect_expr_defs(a, registry);
            }
        }
        HirExpressionKind::Assert(expr, msg) => {
            collect_expr_defs(expr, registry);
            if let Some(m) = msg {
                collect_expr_defs(m, registry);
            }
        }
        HirExpressionKind::Panic(expr)
        | HirExpressionKind::Throw(expr)
        | HirExpressionKind::TypeCheck { expr, .. } => {
            collect_expr_defs(expr, registry);
        }
        HirExpressionKind::Handled { body, catch } => {
            collect_block_defs(body, registry);
            registry.insert(catch.binding_def_id);
            collect_block_defs(&catch.body, registry);
        }
        HirExpressionKind::Trap(body) => {
            collect_block_defs(body, registry);
        }
        HirExpressionKind::CallDefault { body, default, .. } => {
            collect_block_defs(body, registry);
            collect_expr_defs(default, registry);
        }
        HirExpressionKind::Closure(params, _, _, body) => {
            for param in params {
                collect_param_defs(param, registry);
            }
            collect_expr_defs(body, registry);
        }
        HirExpressionKind::LegacySuspend(inner)
        | HirExpressionKind::ReturnAwait(inner)
        | HirExpressionKind::Await(inner)
        | HirExpressionKind::Yield(inner) => collect_expr_defs(inner, registry),
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            collect_expr_defs(source, registry);
            if let Some(entries) = entries {
                for entry in entries {
                    if let radix_hir::HirObjectKey::Computed(ref e)
                    | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                    {
                        collect_expr_defs(e, registry);
                    }
                    if let Some(ref v) = entry.value {
                        collect_expr_defs(v, registry);
                    }
                }
            }
        }
        HirExpressionKind::PointConstruct { space, fields, .. } => {
            collect_space_expr_defs(space, registry);
            for entry in fields {
                if let radix_hir::HirObjectKey::Computed(ref e)
                | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                {
                    collect_expr_defs(e, registry);
                }
                if let Some(ref v) = entry.value {
                    collect_expr_defs(v, registry);
                }
            }
        }
        HirExpressionKind::Conversion {
            source, recovery, ..
        }
        | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
            source,
            recovery,
            ..
        }) => {
            collect_expr_defs(source, registry);
            if let Some(r) = recovery {
                collect_expr_defs(r, registry);
            }
        }
        HirExpressionKind::Widen { operand, .. } => collect_expr_defs(operand, registry),
        HirExpressionKind::Route { opener, .. } => {
            if let Some(o) = opener {
                collect_expr_defs(o, registry);
            }
        }
    }
}

/// Collect binding sites from a pattern. Variant constructors are references, not declarations;
/// their identities must come from local enum HIR, a carried imported enum export, or the builtin
/// identity namespace.
fn collect_pattern_defs(pat: &radix_hir::HirPattern, registry: &mut FxHashSet<radix_types::DefId>) {
    match pat {
        radix_hir::HirPattern::Binding(def_id, _) | radix_hir::HirPattern::Alias(def_id, _, _) => {
            registry.insert(*def_id);
        }
        radix_hir::HirPattern::Variant(_, subpatterns) => {
            for pattern in subpatterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::TypeTest { binding, .. }
        | radix_hir::HirPattern::Family { binding, .. } => {
            if let Some((def_id, _)) = binding {
                registry.insert(*def_id);
            }
        }
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_pattern_defs(pattern, registry);
            }
        }
        radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::Wildcard => {}
    }
    if let radix_hir::HirPattern::Alias(_, _, inner) = pat {
        collect_pattern_defs(inner, registry);
    }
    if let radix_hir::HirPattern::Variant(_, sub_patterns) = pat {
        for sp in sub_patterns {
            collect_pattern_defs(sp, registry);
        }
    }
}

/// Collect sparse `HirId` membership for all serialized consumer trees.
///
/// In addition to the main HIR module, test-hook bodies are serialized under
/// presentation and retain their own IDs for carried side-table references.
/// Counting nodes or using the largest observed allocation as a dense bound
/// would not prove that a referenced node actually survived lowering.
fn collect_hir_registry(artifact: &HirArtifact) -> FxHashSet<radix_hir::HirId> {
    collect_hir_registry_for_hir(
        &artifact.hir,
        artifact
            .presentation
            .test_hooks
            .iter()
            .map(|hook| &hook.body),
    )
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

/// Gather sparse node membership for the module and additional serialized blocks.
///
/// Items, nested statements, and expressions all contribute IDs. Blocks and
/// patterns do not add independent IDs. Defaults, annotations, retained
/// authored constant bodies, and extra sidecar blocks are included. Repeated
/// IDs collapse in the set rather than causing an error.
pub(crate) fn collect_hir_registry_for_hir<'a>(
    hir: &radix_hir::HirModule,
    additional_blocks: impl IntoIterator<Item = &'a radix_hir::HirBlock>,
) -> FxHashSet<radix_hir::HirId> {
    use radix_hir::{HirExpressionKind, HirStatementKind};

    /// Include statement IDs as well as expressions, since side tables can name either.
    fn collect_stmt(stmt: &radix_hir::HirStatement, registry: &mut FxHashSet<radix_hir::HirId>) {
        registry.insert(stmt.id);
        match &stmt.kind {
            HirStatementKind::Expr(expr)
            | HirStatementKind::Return(Some(expr))
            | HirStatementKind::ReturnThread(Some(expr))
            | HirStatementKind::ReduceNext(expr) => {
                collect_expr(expr, registry);
            }
            HirStatementKind::IncDec(inc) => collect_expr(&inc.target, registry),
            HirStatementKind::Local(local) => {
                if let Some(ref init) = local.init {
                    collect_expr(init, registry);
                }
            }
            HirStatementKind::Guard(cust) => {
                for clause in &cust.clauses {
                    collect_expr(&clause.cond, registry);
                    collect_block(&clause.body, registry);
                }
            }
            HirStatementKind::Break
            | HirStatementKind::Continue
            | HirStatementKind::Pass
            | HirStatementKind::Return(None)
            | HirStatementKind::ReturnThread(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop => {}
        }
    }

    fn collect_block(block: &radix_hir::HirBlock, registry: &mut FxHashSet<radix_hir::HirId>) {
        for stmt in &block.statements {
            collect_stmt(stmt, registry);
        }
        if let Some(ref expr) = block.expr {
            collect_expr(expr, registry);
        }
    }

    /// Follow semantic expression children, including defaults and conversion entries.
    fn collect_expr(expr: &radix_hir::HirExpression, registry: &mut FxHashSet<radix_hir::HirId>) {
        registry.insert(expr.id);
        match &expr.kind {
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                filter,
                body,
                identity,
                prelude,
                ..
            } => {
                collect_expr(source, registry);
                for extra in lockstep {
                    collect_expr(&extra.source, registry);
                }
                for stmt in prelude {
                    collect_stmt(stmt, registry);
                }
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                if let Some(body) = body {
                    collect_block(body, registry);
                }
                if let Some(identity) = identity {
                    collect_expr(identity, registry);
                }
            }
            HirExpressionKind::CarriedReduction { init, walk, .. } => {
                collect_expr(init, registry);
                collect_expr(walk, registry);
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                collect_expr(init, registry);
                collect_expr(nest, registry);
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(group) = group {
                    collect_expr(group, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::Sort { source, body, .. } => {
                collect_expr(source, registry);
                if let Some(body) = body {
                    collect_block(body, registry);
                }
            }
            HirExpressionKind::ShapedCompare(compare) => {
                collect_expr(compare.operands.left(), registry);
                collect_expr(compare.operands.right(), registry);
            }
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                collect_expr(lhs, registry);
                collect_expr(rhs, registry);
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Comptime(inner)
            | HirExpressionKind::Format { value: inner, .. } => {
                collect_expr(inner, registry);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                collect_expr(callee, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                collect_expr(target, registry);
                collect_expr(value, registry);
            }
            HirExpressionKind::SinkInto { sink, item } => {
                collect_expr(sink, registry);
                collect_expr(item, registry);
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                collect_expr(call, registry);
                for selector in selected_arguments {
                    collect_expr(selector, registry);
                }
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                collect_expr(receiver, registry);
                for arg in args {
                    collect_expr(&arg.expr, registry);
                }
            }
            HirExpressionKind::Field(target, _) => {
                collect_expr(target, registry);
            }
            HirExpressionKind::Index(target, index) => {
                collect_expr(target, registry);
                collect_expr(index, registry);
            }
            HirExpressionKind::OptionalChain(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirOptionalChainKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirOptionalChainKind::Member(_) => {}
                }
            }
            HirExpressionKind::Marked { expr, .. }
            | HirExpressionKind::TypeCheck { expr, .. }
            | HirExpressionKind::Panic(expr)
            | HirExpressionKind::Throw(expr)
            | HirExpressionKind::LegacySuspend(expr)
            | HirExpressionKind::ReturnAwait(expr)
            | HirExpressionKind::Await(expr)
            | HirExpressionKind::Yield(expr) => {
                collect_expr(expr, registry);
            }
            HirExpressionKind::NonNull(base, chain) => {
                collect_expr(base, registry);
                match chain {
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            collect_expr(&arg.expr, registry);
                        }
                    }
                    radix_hir::HirNonNullKind::Index(e) => collect_expr(e, registry),
                    radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
                }
            }
            HirExpressionKind::Block(block) => collect_block(block, registry),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                collect_expr(cond, registry);
                collect_block(then_block, registry);
                if let Some(cape) = then_catch {
                    collect_block(&cape.body, registry);
                }
                if let Some(else_block) = else_block {
                    collect_block(else_block, registry);
                }
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for s in scrutinees {
                    collect_expr(s, registry);
                }
                for arm in arms {
                    collect_expr(&arm.body, registry);
                }
            }
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                for arm in arms {
                    collect_expr(&arm.body, registry);
                }
            }
            HirExpressionKind::PolicyTest { .. } => {}
            HirExpressionKind::For {
                iter: iterable,
                guard,
                filter,
                body,
                ..
            } => {
                collect_expr(iterable, registry);
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ForLockstep {
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    collect_expr(source, registry);
                }
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ForFields {
                source,
                guard,
                filter,
                authored_body,
                steps,
                ..
            } => {
                collect_expr(source, registry);
                if let Some(guard) = guard {
                    collect_expr(&guard.cond, registry);
                }
                if let Some(filter) = filter {
                    collect_expr(filter, registry);
                }
                collect_block(authored_body, registry);
                for step in steps {
                    collect_block(&step.body, registry);
                }
            }
            HirExpressionKind::MapFields {
                source,
                additional,
                authored_body,
                steps,
                ..
            } => {
                collect_expr(source, registry);
                for (source, _, _) in additional {
                    collect_expr(source, registry);
                }
                collect_block(authored_body, registry);
                for step in steps {
                    collect_block(&step.body, registry);
                }
            }
            // Range expressions can own side-table sites independently of the body.
            HirExpressionKind::ForRange { ranges, body, .. } => {
                for range in ranges {
                    collect_expr(range, registry);
                }
                collect_block(body, registry);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            }
            | HirExpressionKind::ShapedConversionAssign(radix_hir::HirShapedConversionAssign {
                target,
                source,
                recovery,
                ..
            }) => {
                collect_expr(target, registry);
                collect_expr(source, registry);
                if let Some(recovery) = recovery {
                    collect_expr(recovery, registry);
                }
            }
            HirExpressionKind::Array(elements) => {
                for elem in elements {
                    match elem {
                        radix_hir::HirArrayElement::Expr(e)
                        | radix_hir::HirArrayElement::Spread(e) => {
                            collect_expr(e, registry);
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(_, fields) => {
                for (_, e) in fields {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::Tuple(elements, _) => {
                for e in elements {
                    collect_expr(e, registry);
                }
            }
            HirExpressionKind::FormatCall(_, args) => {
                for a in args {
                    collect_expr(a, registry);
                }
            }
            HirExpressionKind::Assert(expr, msg) => {
                collect_expr(expr, registry);
                if let Some(m) = msg {
                    collect_expr(m, registry);
                }
            }
            HirExpressionKind::Handled { body, catch } => {
                collect_block(body, registry);
                collect_block(&catch.body, registry);
            }
            HirExpressionKind::Trap(body) => {
                collect_block(body, registry);
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                collect_block(body, registry);
                collect_expr(default, registry);
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                for param in params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, registry);
                    }
                }
                collect_expr(body, registry);
            }
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                collect_expr(source, registry);
                if let Some(entries) = entries {
                    for entry in entries {
                        if let radix_hir::HirObjectKey::Computed(ref e)
                        | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                        {
                            collect_expr(e, registry);
                        }
                        if let Some(ref v) = entry.value {
                            collect_expr(v, registry);
                        }
                    }
                }
            }
            HirExpressionKind::PointConstruct { space, fields, .. } => {
                collect_space_expr_ids(space, registry);
                for entry in fields {
                    if let radix_hir::HirObjectKey::Computed(ref e)
                    | radix_hir::HirObjectKey::Spread(ref e) = entry.key
                    {
                        collect_expr(e, registry);
                    }
                    if let Some(ref v) = entry.value {
                        collect_expr(v, registry);
                    }
                }
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            }
            | HirExpressionKind::ShapedConversion(radix_hir::HirShapedConversion {
                source,
                recovery,
                ..
            }) => {
                collect_expr(source, registry);
                if let Some(r) = recovery {
                    collect_expr(r, registry);
                }
            }
            HirExpressionKind::Widen { operand, .. } => collect_expr(operand, registry),
            HirExpressionKind::Route { opener, .. } => {
                if let Some(o) = opener {
                    collect_expr(o, registry);
                }
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                collect_expr(start, registry);
                collect_expr(end, registry);
                if let Some(s) = step {
                    collect_expr(s, registry);
                }
            }
            HirExpressionKind::Path(_)
            | HirExpressionKind::Literal(_)
            | HirExpressionKind::Embed(_)
            | HirExpressionKind::Empty
            | HirExpressionKind::ReadLine
            | HirExpressionKind::Error => {}
        }
    }

    /// Annotation payloads can own HIR sites even when no executable body uses them.
    fn collect_annotation(
        ann: &radix_hir::HirAnnotation,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        for field in &ann.fields {
            if let radix_hir::HirAnnotationValue::Expr(ref e) = field.value {
                collect_expr(e, registry);
            }
        }
    }

    fn collect_space_expr_ids(
        space: &radix_hir::HirSpaceExpr,
        registry: &mut FxHashSet<radix_hir::HirId>,
    ) {
        registry.insert(space.id);
        match &space.kind {
            radix_hir::HirSpaceExprKind::Named { .. } => {}
            radix_hir::HirSpaceExprKind::Paren(inner)
            | radix_hir::HirSpaceExprKind::Specialize { base: inner, .. } => {
                collect_space_expr_ids(inner, registry);
            }
            radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
                collect_space_expr_ids(base, registry);
                for constraint in constraints {
                    for ann in &constraint.annotations {
                        collect_annotation(ann, registry);
                    }
                    collect_expr(&constraint.predicate, registry);
                }
            }
            radix_hir::HirSpaceExprKind::Binary { left, right, .. } => {
                collect_space_expr_ids(left, registry);
                collect_space_expr_ids(right, registry);
            }
        }
    }

    let mut registry = FxHashSet::default();

    for item in &hir.items {
        registry.insert(item.id);
        for ann in &item.annotations {
            collect_annotation(ann, &mut registry);
        }
        match &item.kind {
            radix_hir::HirItemKind::Function(func) => {
                for param in &func.params {
                    if let Some(ref init) = param.default {
                        collect_expr(init, &mut registry);
                    }
                }
                if let Some(cli_args) = &func.cli_args
                    && let Some(default) = &cli_args.default
                {
                    collect_expr(default, &mut registry);
                }
                if let Some(ref body) = func.body {
                    collect_block(body, &mut registry);
                }
            }
            radix_hir::HirItemKind::Struct(s) => {
                for field in &s.fields {
                    for ann in &field.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    if let Some(ref init) = field.init {
                        collect_expr(init, &mut registry);
                    }
                }
                for method in &s.methods {
                    for ann in &method.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    for param in &method.func.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                    if let Some(cli_args) = &method.func.cli_args
                        && let Some(default) = &cli_args.default
                    {
                        collect_expr(default, &mut registry);
                    }
                    if let Some(ref body) = method.func.body {
                        collect_block(body, &mut registry);
                    }
                }
            }
            radix_hir::HirItemKind::Interface(iface) => {
                for size in &iface.sizes {
                    for ann in &size.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                }
                for method in &iface.methods {
                    for param in &method.params {
                        if let Some(ref init) = param.default {
                            collect_expr(init, &mut registry);
                        }
                    }
                }
            }
            radix_hir::HirItemKind::Constant(c) => {
                collect_expr(&c.value, &mut registry);
                // The authored `comptime { … }` body survives folding in
                // `statica.authored`; walk it so its HirIds stay resolvable.
                if let Some(statica) = &c.statica
                    && let Some(authored) = &statica.authored
                {
                    collect_expr(authored, &mut registry);
                }
            }
            radix_hir::HirItemKind::Space(space) => {
                if let Some(derived) = &space.derived {
                    collect_space_expr_ids(derived, &mut registry);
                }
                for axis in &space.axes {
                    for ann in &axis.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&axis.domain, &mut registry);
                }
                for constraint in &space.constraints {
                    for ann in &constraint.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&constraint.predicate, &mut registry);
                }
                for method in &space.methods {
                    for ann in &method.annotations {
                        collect_annotation(ann, &mut registry);
                    }
                    collect_expr(&method.body, &mut registry);
                }
            }
            _ => {}
        }
    }
    if let Some(ref entry) = hir.entry {
        collect_block(entry, &mut registry);
    }
    // Entry annotations can own side-table sites without an executable entry block.
    for ann in &hir.entry_annotations {
        collect_annotation(ann, &mut registry);
    }
    for block in additional_blocks {
        collect_block(block, &mut registry);
    }

    registry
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
}

impl IntegrityChecks<'_> {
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
    use radix_hir::{HirExpressionKind, HirItemKind, HirStatementKind};

    /// Check the type witness of a generic default when present.
    ///
    /// `None` is no default; a `Magnitudo` default is a literal with no arena edge.
    fn validate_type_param_default(
        default: Option<&radix_types::SemanticGenericParamDefault>,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match default {
            Some(radix_types::SemanticGenericParamDefault::Type(ty)) => checks.check_type(*ty)?,
            Some(radix_types::SemanticGenericParamDefault::Size(_))
            | Some(radix_types::SemanticGenericParamDefault::PolicyName(_))
            | Some(radix_types::SemanticGenericParamDefault::Policy(_))
            | None => {}
        }
        Ok(())
    }

    /// Check a HIR generic parameter's identity, name, constraint, and optional default.
    ///
    /// Definition membership was collected from the owner; this does not prove
    /// default compatibility or satisfaction of the declared constraint.
    fn validate_type_param(
        tp: &radix_hir::HirTypeParam,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_def(tp.def_id)?;
        checks.check_symbol(tp.name)?;
        if let Some(domain) = &tp.domain {
            match domain {
                radix_hir::HirTypeParamDomain::Named {
                    enum_name, members, ..
                } => {
                    checks.check_symbol(*enum_name)?;
                    for member in members {
                        checks.check_symbol(*member)?;
                    }
                }
                radix_hir::HirTypeParamDomain::Members(members) => {
                    for member in members {
                        checks.check_symbol(*member)?;
                    }
                }
            }
        }
        match &tp.constraint {
            radix_hir::HirTypeParamConstraint::Any => {}
            radix_hir::HirTypeParamConstraint::OneOf(tys) => {
                for ty in tys {
                    checks.check_type(*ty)?;
                }
            }
            radix_hir::HirTypeParamConstraint::Implements(bounds) => {
                for bound in bounds {
                    checks.check_def_with_kinds(
                        bound.contract,
                        &[ExternalDefKind::Interface],
                        "type param contract bound",
                    )?;
                    for ty in &bound.args {
                        checks.check_type(*ty)?;
                    }
                }
            }
            radix_hir::HirTypeParamConstraint::Float
            | radix_hir::HirTypeParamConstraint::Signed
            | radix_hir::HirTypeParamConstraint::Unsigned
            | radix_hir::HirTypeParamConstraint::Bits
            | radix_hir::HirTypeParamConstraint::Word
            | radix_hir::HirTypeParamConstraint::Page
            | radix_hir::HirTypeParamConstraint::Decimal => {}
        }
        validate_type_param_default(tp.default.as_ref(), checks)
    }

    /// Check constraint references in type-arena and exported function signatures.
    ///
    /// `Any` and empty constraint lists add no references. Contract membership and
    /// type bounds do not establish that a bound is satisfied or names an interface.
    fn validate_generic_param_constraint(
        constraint: &radix_types::TypeParamConstraint,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match constraint {
            radix_types::TypeParamConstraint::Any => {}
            radix_types::TypeParamConstraint::OneOf(tys) => {
                for ty in tys {
                    checks.check_type(*ty)?;
                }
            }
            radix_types::TypeParamConstraint::Implements(bounds) => {
                for bound in bounds {
                    checks.check_def_with_kinds(
                        bound.contract,
                        &[ExternalDefKind::Interface],
                        "generic param contract bound",
                    )?;
                    for ty in &bound.args {
                        checks.check_type(*ty)?;
                    }
                }
            }
            radix_types::TypeParamConstraint::Float
            | radix_types::TypeParamConstraint::Signed
            | radix_types::TypeParamConstraint::Unsigned
            | radix_types::TypeParamConstraint::Bits
            | radix_types::TypeParamConstraint::Word
            | radix_types::TypeParamConstraint::Page
            | radix_types::TypeParamConstraint::Decimal => {}
        }
        Ok(())
    }

    fn validate_generic_param_domain(
        param: &radix_types::GenericParamDescriptor,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        if let Some(domain) = &param.domain {
            for member in &domain.members {
                checks.check_symbol(*member)?;
            }
        }
        Ok(())
    }

    /// Validate optional deprecation symbols against the artifact's interner.
    fn validate_deprecation(
        deprecation: Option<&radix_hir::HirDeprecation>,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        if let Some(dep) = deprecation {
            if let Some(s) = dep.since {
                checks.check_symbol(s)?;
            }
            if let Some(s) = dep.note {
                checks.check_symbol(s)?;
            }
            if let Some(s) = dep.replace {
                checks.check_symbol(s)?;
            }
            if let Some(s) = dep.retired {
                checks.check_symbol(s)?;
            }
        }
        Ok(())
    }

    /// Validate all symbols and definition IDs in a module's deprecation table.
    fn validate_deprecation_table(
        table: &radix_hir::HirDeprecationTable,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        validate_deprecation(table.module.as_ref(), checks)?;
        for policy in &table.module_policies {
            for target in &policy.targets {
                checks.check_symbol(*target)?;
            }
        }
        for (def_id, dep) in &table.defs {
            checks.check_def(*def_id)?;
            validate_deprecation(Some(dep), checks)?;
        }
        for (owner_def, member, dep) in &table.members {
            checks.check_def(*owner_def)?;
            checks.check_symbol(*member)?;
            validate_deprecation(Some(dep), checks)?;
        }
        Ok(())
    }

    /// Validate each item's IDs and annotations before its variant-specific payload.
    fn validate_items(
        items: &[radix_hir::HirItem],
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for item in items {
            checks.check_hir(item.id)?;
            checks.check_def(item.def_id)?;
            for ann in &item.annotations {
                validate_annotation(ann, checks)?;
            }
            validate_item_kind(&item.kind, checks)?;
        }
        Ok(())
    }

    /// Check callable types, names, defaults, optional body, and test-metadata symbols.
    ///
    /// Missing return/error annotations or bodies are allowed; this is not a
    /// declaration-completeness check or a requirement that every function be executable.
    fn validate_function(
        func: &radix_hir::HirFunction,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(func.name)?;
        for tp in &func.type_params {
            validate_type_param(tp, checks)?;
        }
        for param in &func.params {
            checks.check_def(param.def_id)?;
            checks.check_symbol(param.name)?;
            checks.check_type(param.ty)?;
            if let Some(ref init) = param.default {
                validate_expr(init, checks)?;
            }
        }
        if let Some(ref cli_args) = func.cli_args {
            checks.check_def(cli_args.def_id)?;
            checks.check_symbol(cli_args.name)?;
            checks.check_type(cli_args.ty)?;
            if let Some(ref init) = cli_args.default {
                validate_expr(init, checks)?;
            }
        }
        if let Some(ty) = func.ret_ty {
            checks.check_type(ty)?;
        }
        if let Some(ty) = func.err_ty {
            checks.check_type(ty)?;
        }
        if !func.field_walk_template
            && let Some(ref body) = func.body
        {
            validate_block(body, checks)?;
        }
        if let Some(ref test_meta) = func.test {
            let len = func.body.as_ref().map_or(0, |body| body.statements.len());
            let valid = |range: &radix_hir::HirTestBodyBoundary| {
                range.start <= range.end && usize::try_from(range.end).is_ok_and(|end| end <= len)
            };
            if test_meta
                .case_body
                .as_ref()
                .is_some_and(|range| !valid(range))
                || test_meta.hook_bodies.iter().any(|(range, _)| !valid(range))
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "test body",
                    detail: "invalid statement boundary".to_owned(),
                });
            }
            checks.check_symbol(test_meta.name)?;
            for sym in &test_meta.suite_path {
                checks.check_symbol(*sym)?;
            }
            for m in &test_meta.modifiers {
                match m {
                    radix_hir::HirTestModifier::Skip(s)
                    | radix_hir::HirTestModifier::Future(s)
                    | radix_hir::HirTestModifier::Tag(s)
                    | radix_hir::HirTestModifier::OnlyIn(s) => checks.check_symbol(*s)?,
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Dispatch declaration payload checks without resolving imports or evaluating constants.
    ///
    /// Constants are checked through their current `value` only. The registries
    /// also include `statica.authored`, but this validation walk does not inspect
    /// that retained pre-folding subtree's symbol/type/reference payloads.
    fn validate_item_kind(
        kind: &HirItemKind,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match kind {
            HirItemKind::Function(func) => {
                validate_function(func, checks)?;
            }
            HirItemKind::Struct(s) => {
                validate_struct_item(s, checks)?;
            }
            HirItemKind::Enum(e) => {
                validate_enum_item(e, checks)?;
            }
            HirItemKind::Interface(iface) => {
                validate_interface_item(iface, checks)?;
            }
            HirItemKind::TypeAlias(a) => {
                checks.check_symbol(a.name)?;
                for tp in &a.type_params {
                    validate_type_param(tp, checks)?;
                }
                checks.check_type(a.ty)?;
            }
            HirItemKind::Schema(schema) => {
                checks.check_symbol(schema.name)?;
                for col in &schema.columns {
                    checks.check_symbol(col.name)?;
                    checks.check_symbol(col.source)?;
                    checks.check_type(col.ty)?;
                }
            }
            HirItemKind::Constant(c) => {
                checks.check_symbol(c.name)?;
                if let Some(ty) = c.ty {
                    checks.check_type(ty)?;
                }
                validate_expr(&c.value, checks)?;
            }
            HirItemKind::Import(imp) => {
                checks.check_symbol(imp.path)?;
                for item in &imp.items {
                    checks.check_def(item.def_id)?;
                    checks.check_symbol(item.name)?;
                    if let Some(a) = item.alias {
                        checks.check_symbol(a)?;
                    }
                }
            }
            HirItemKind::Space(space) => {
                checks.check_symbol(space.name)?;
                for tp in &space.type_params {
                    validate_type_param(tp, checks)?;
                }
                if let Some(derived) = &space.derived {
                    validate_space_expr(derived, checks)?;
                }
                for (idx, axis) in space.axes.iter().enumerate() {
                    checks.check_def(axis.def_id)?;
                    checks.check_symbol(axis.name)?;
                    checks.check_type(axis.ty)?;
                    if axis.order as usize != idx {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "hir",
                            detail: format!(
                                "space axis order {} does not match declaration index {}",
                                axis.order, idx
                            ),
                        });
                    }
                    if space.axis_lookup.get(&axis.name) != Some(&axis.def_id) {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "hir",
                            detail: "space axis_lookup does not match declared axes".to_owned(),
                        });
                    }
                    for ann in &axis.annotations {
                        validate_annotation(ann, checks)?;
                    }
                    validate_expr(&axis.domain, checks)?;
                }
                if space.axis_lookup.len() != space.axes.len() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space axis_lookup count does not match declared axes".to_owned(),
                    });
                }
                for constraint in &space.constraints {
                    for ann in &constraint.annotations {
                        validate_annotation(ann, checks)?;
                    }
                    validate_expr(&constraint.predicate, checks)?;
                }
                for method in &space.methods {
                    checks.check_def(method.def_id)?;
                    checks.check_symbol(method.name)?;
                    checks.check_type(method.ret_ty)?;
                    for &dep in &method.axis_deps {
                        checks.check_def(dep)?;
                    }
                    if space.method_lookup.get(&method.name) != Some(&method.def_id) {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "hir",
                            detail: "space method_lookup does not match declared methods"
                                .to_owned(),
                        });
                    }
                    for ann in &method.annotations {
                        validate_annotation(ann, checks)?;
                    }
                    validate_expr(&method.body, checks)?;
                }
                if space.method_lookup.len() != space.methods.len() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space method_lookup count does not match declared methods"
                            .to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    fn validate_space_expr(
        space: &radix_hir::HirSpaceExpr,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_hir(space.id)?;
        match &space.kind {
            radix_hir::HirSpaceExprKind::Named { def_id, path } => {
                if path.is_empty() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "space named reference path must not be empty".to_owned(),
                    });
                }
                if let Some(def_id) = def_id {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Space],
                        "space reference",
                    )?;
                }
                for sym in path {
                    checks.check_symbol(*sym)?;
                }
            }
            radix_hir::HirSpaceExprKind::Paren(inner) => {
                validate_space_expr(inner, checks)?;
            }
            radix_hir::HirSpaceExprKind::Specialize { base, args } => {
                validate_space_expr(base, checks)?;
                for arg in args {
                    match arg {
                        radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                        radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                        radix_types::AppliedArg::Policy(
                            radix_types::GenericPolicyArg::Policy(sym)
                            | radix_types::GenericPolicyArg::Param(sym),
                        ) => checks.check_symbol(*sym)?,
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => {
                            return Err(HirArtifactError::MalformedSnapshot {
                                kind: "types",
                                detail: "unsolved policy hole in space specialization".to_owned(),
                            });
                        }
                    }
                }
            }
            radix_hir::HirSpaceExprKind::Refine { base, constraints } => {
                validate_space_expr(base, checks)?;
                for constraint in constraints {
                    for ann in &constraint.annotations {
                        validate_annotation(ann, checks)?;
                    }
                    validate_expr(&constraint.predicate, checks)?;
                }
            }
            radix_hir::HirSpaceExprKind::Binary { left, right, .. } => {
                validate_space_expr(left, checks)?;
                validate_space_expr(right, checks)?;
            }
        }
        Ok(())
    }

    /// Check local fields, methods, and implemented-contract references in one context.
    fn validate_struct_item(
        item: &radix_hir::HirStruct,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for field in &item.fields {
            checks.check_def(field.def_id)?;
            checks.check_symbol(field.name)?;
            checks.check_type(field.ty)?;
            for ann in &field.annotations {
                validate_annotation(ann, checks)?;
            }
            if let Some(ref init) = field.init {
                validate_expr(init, checks)?;
            }
        }
        for method in &item.methods {
            checks.check_def(method.def_id)?;
            for ann in &method.annotations {
                validate_annotation(ann, checks)?;
            }
            validate_function(&method.func, checks)?;
        }
        for contract in &item.implements {
            checks.check_def_with_kinds(
                contract.contract,
                &[ExternalDefKind::Interface],
                "struct implements contract",
            )?;
            for arg in &contract.args {
                checks.check_type(*arg)?;
            }
        }
        Ok(())
    }

    /// Check enum variants and both shared and variant-specific field types/names.
    fn validate_enum_item(
        item: &radix_hir::HirEnum,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for field in &item.commune_fields {
            checks.check_symbol(field.name)?;
            checks.check_type(field.ty)?;
        }
        for variant in &item.variants {
            checks.check_def(variant.def_id)?;
            checks.check_symbol(variant.name)?;
            for field in &variant.fields {
                checks.check_symbol(field.name)?;
                checks.check_type(field.ty)?;
            }
        }
        Ok(())
    }

    /// Check required signatures and availability text, without validating implementations.
    fn validate_interface_item(
        item: &radix_hir::HirInterface,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(item.name)?;
        for tp in &item.type_params {
            validate_type_param(tp, checks)?;
        }
        for size in &item.sizes {
            checks.check_def(size.def_id)?;
            checks.check_symbol(size.name)?;
            for annotation in &size.annotations {
                validate_annotation(annotation, checks)?;
            }
        }
        for method in &item.methods {
            for a in &method.availability {
                let radix_hir::HirAvailability::NotYet { target, reason } = a;
                if let Some(t) = target {
                    checks.check_symbol(*t)?;
                }
                if let Some(r) = reason {
                    checks.check_symbol(*r)?;
                }
            }
            checks.check_symbol(method.name)?;
            for param in &method.params {
                checks.check_def(param.def_id)?;
                checks.check_symbol(param.name)?;
                checks.check_type(param.ty)?;
                if let Some(ref init) = param.default {
                    validate_expr(init, checks)?;
                }
            }
            if let Some(ty) = method.ret_ty {
                checks.check_type(ty)?;
            }
            if let Some(ty) = method.err_ty {
                checks.check_type(ty)?;
            }
        }
        Ok(())
    }

    /// Check statements and the optional tail; absent local types/initializers are legal.
    fn validate_block(
        block: &radix_hir::HirBlock,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for stmt in &block.statements {
            validate_stmt(stmt, checks)?;
        }
        if let Some(ref expr) = block.expr {
            validate_expr(expr, checks)?;
        }
        Ok(())
    }

    /// Check one statement's identity and its payload's references.
    fn validate_stmt(
        stmt: &radix_hir::HirStatement,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_hir(stmt.id)?;
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                checks.check_def(local.def_id)?;
                checks.check_symbol(local.name)?;
                if let Some(site) = &local.await_store
                    && let Some(slot) = site.slot
                {
                    checks.check_symbol(slot)?;
                }
                if let Some(ty) = local.ty {
                    checks.check_type(ty)?;
                }
                if let Some(ref init) = local.init {
                    validate_expr(init, checks)?;
                }
            }
            HirStatementKind::Expr(expr)
            | HirStatementKind::Return(Some(expr))
            | HirStatementKind::ReturnThread(Some(expr))
            | HirStatementKind::ReduceNext(expr) => {
                validate_expr(expr, checks)?;
            }
            HirStatementKind::IncDec(inc) => {
                validate_expr(&inc.target, checks)?;
            }
            HirStatementKind::Guard(cust) => {
                for clause in &cust.clauses {
                    validate_expr(&clause.cond, checks)?;
                    validate_block(&clause.body, checks)?;
                }
            }
            HirStatementKind::Break
            | HirStatementKind::Continue
            | HirStatementKind::Pass
            | HirStatementKind::Return(None)
            | HirStatementKind::ReturnThread(None)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop => {}
        }
        Ok(())
    }

    /// Check the expression's identity, optional type, and references in the listed arms.
    ///
    /// Optional fields are checked when present, not required to be populated.
    /// Recovery expressions are accepted here; rejection before emission belongs
    /// to semantic/consumer gates, not this representation-integrity walk. Literal
    /// checks cover string, ASCII, octet, and regex symbols, but do not currently
    /// inspect the exact-decimal `FloatText::text` symbol.
    fn validate_expr(
        expr: &radix_hir::HirExpression,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_hir(expr.id)?;
        if let Some(ty) = expr.ty {
            checks.check_type(ty)?;
        }
        match &expr.kind {
            HirExpressionKind::Reduction {
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                binding,
                filter,
                body,
                identity,
                prelude,
                raw_binding,
                ..
            } => {
                validate_expr(source, checks)?;
                for extra in lockstep {
                    validate_expr(&extra.source, checks)?;
                    checks.check_def(extra.binding.0)?;
                    checks.check_symbol(extra.binding.1)?;
                    if let Some((id, name)) = extra.raw_binding {
                        checks.check_def(id)?;
                        checks.check_symbol(name)?;
                    }
                }
                for (id, name) in coordinates.iter().chain(walk_coordinates) {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some((id, name)) = binding {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some((id, name)) = raw_binding {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                for stmt in prelude {
                    validate_stmt(stmt, checks)?;
                }
                if let Some(group) = group {
                    validate_expr(group, checks)?;
                }
                if let Some(filter) = filter {
                    validate_expr(filter, checks)?;
                }
                if let Some(body) = body {
                    validate_block(body, checks)?;
                }
                if let Some(identity) = identity {
                    validate_expr(identity, checks)?;
                }
            }
            HirExpressionKind::CarriedReduction { init, carry, walk } => {
                validate_expr(init, checks)?;
                checks.check_def(carry.0)?;
                checks.check_symbol(carry.1)?;
                validate_expr(walk, checks)?;
            }
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                state_ty,
                nest,
                ..
            } => {
                validate_expr(init, checks)?;
                checks.check_def(carry.0)?;
                checks.check_symbol(carry.1)?;
                if let Some(ty) = state_ty {
                    checks.check_type(*ty)?;
                }
                validate_expr(nest, checks)?;
            }
            HirExpressionKind::Scan {
                source,
                coordinates,
                group,
                binding,
                body,
                ..
            } => {
                validate_expr(source, checks)?;
                for (id, name) in coordinates {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                checks.check_def(binding.0)?;
                checks.check_symbol(binding.1)?;
                if let Some(group) = group {
                    validate_expr(group, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::Sort {
                source,
                binding,
                body,
                ..
            } => {
                validate_expr(source, checks)?;
                if let Some((id, name)) = binding {
                    checks.check_def(*id)?;
                    checks.check_symbol(*name)?;
                }
                if let Some(body) = body {
                    validate_block(body, checks)?;
                }
            }
            HirExpressionKind::ShapedConversion(conversion) => {
                checks.check_type(conversion.target_element)?;
                for param in &conversion.params {
                    checks.check_symbol(*param)?;
                }
                validate_expr(&conversion.source, checks)?;
                if let Some(recovery) = &conversion.recovery {
                    validate_expr(recovery, checks)?;
                }
            }
            HirExpressionKind::ShapedConversionAssign(assignment) => {
                for param in &assignment.params {
                    checks.check_symbol(*param)?;
                }
                validate_expr(&assignment.target, checks)?;
                validate_expr(&assignment.source, checks)?;
                if let Some(recovery) = &assignment.recovery {
                    validate_expr(recovery, checks)?;
                }
            }
            HirExpressionKind::ShapedCompare(compare) => {
                checks.check_type(compare.ty.element)?;
                checks.check_index(compare.ty.shape)?;
                validate_expr(compare.operands.left(), checks)?;
                validate_expr(compare.operands.right(), checks)?;
            }
            HirExpressionKind::Path(def_id) => checks.check_def(*def_id)?,
            HirExpressionKind::Literal(lit) => match lit {
                radix_hir::HirLiteral::String(s)
                | radix_hir::HirLiteral::Ascii(s)
                | radix_hir::HirLiteral::Bytes(s)
                | radix_hir::HirLiteral::Regex(s, None) => checks.check_symbol(*s)?,
                radix_hir::HirLiteral::Regex(s, Some(f)) => {
                    checks.check_symbol(*s)?;
                    checks.check_symbol(*f)?;
                }
                _ => {}
            },
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                validate_expr(lhs, checks)?;
                validate_expr(rhs, checks)?;
            }
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::LegacySuspend(inner)
            | HirExpressionKind::ReturnAwait(inner)
            | HirExpressionKind::Await(inner)
            | HirExpressionKind::Yield(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Comptime(inner) => {
                validate_expr(inner, checks)?;
            }
            HirExpressionKind::Call(callee, type_args, args, resolved_def_id) => {
                if checks.external_defs.is_some()
                    && let Some(def_id) = resolved_def_id
                {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[
                            ExternalDefKind::Function,
                            ExternalDefKind::Method,
                            ExternalDefKind::Variant,
                            ExternalDefKind::Struct,
                        ],
                        "call target",
                    )?;
                }
                validate_expr(callee, checks)?;
                for ty in type_args {
                    checks.check_type(*ty)?;
                }
                for arg in args {
                    if let Some(n) = arg.name {
                        checks.check_symbol(n)?;
                    }
                    validate_expr(&arg.expr, checks)?;
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                validate_expr(target, checks)?;
                validate_expr(value, checks)?;
            }
            HirExpressionKind::SinkInto { sink, item } => {
                validate_expr(sink, checks)?;
                validate_expr(item, checks)?;
            }
            HirExpressionKind::Gradient {
                call,
                selected_arguments,
            } => {
                validate_expr(call, checks)?;
                for selector in selected_arguments {
                    validate_expr(selector, checks)?;
                }
            }
            HirExpressionKind::MethodCall(receiver, method, type_args, args, resolved_def_id) => {
                if checks.external_defs.is_some()
                    && let Some(def_id) = resolved_def_id
                {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Method],
                        "method call target",
                    )?;
                }
                validate_expr(receiver, checks)?;
                checks.check_symbol(*method)?;
                for ty in type_args {
                    checks.check_type(*ty)?;
                }
                for arg in args {
                    if let Some(n) = arg.name {
                        checks.check_symbol(n)?;
                    }
                    validate_expr(&arg.expr, checks)?;
                }
            }
            HirExpressionKind::Field(target, field) => {
                validate_expr(target, checks)?;
                checks.check_symbol(*field)?;
            }
            HirExpressionKind::Index(target, index) => {
                validate_expr(target, checks)?;
                validate_expr(index, checks)?;
            }
            HirExpressionKind::OptionalChain(base, chain) => {
                validate_expr(base, checks)?;
                match chain {
                    radix_hir::HirOptionalChainKind::Member(s) => checks.check_symbol(*s)?,
                    radix_hir::HirOptionalChainKind::Index(e) => {
                        validate_expr(e, checks)?;
                    }
                    radix_hir::HirOptionalChainKind::Call(args) => {
                        for arg in args {
                            if let Some(n) = arg.name {
                                checks.check_symbol(n)?;
                            }
                            validate_expr(&arg.expr, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::Marked { expr, .. } => validate_expr(expr, checks)?,
            HirExpressionKind::NonNull(base, chain) => {
                validate_expr(base, checks)?;
                match chain {
                    radix_hir::HirNonNullKind::Value => {}
                    radix_hir::HirNonNullKind::Member(s) => checks.check_symbol(*s)?,
                    radix_hir::HirNonNullKind::Index(e) => {
                        validate_expr(e, checks)?;
                    }
                    radix_hir::HirNonNullKind::Call(args) => {
                        for arg in args {
                            if let Some(n) = arg.name {
                                checks.check_symbol(n)?;
                            }
                            validate_expr(&arg.expr, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::Block(block) => {
                validate_block(block, checks)?;
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                validate_expr(cond, checks)?;
                validate_block(then_block, checks)?;
                if let Some(cape) = then_catch {
                    checks.check_def(cape.binding_def_id)?;
                    checks.check_symbol(cape.binding_name)?;
                    if let Some(ty) = cape.binding_ty {
                        checks.check_type(ty)?;
                    }
                    validate_block(&cape.body, checks)?;
                }
                if let Some(else_block) = else_block {
                    validate_block(else_block, checks)?;
                }
            }
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => {
                for s in scrutinees {
                    validate_expr(s, checks)?;
                }
                for arm in arms {
                    for pat in &arm.patterns {
                        validate_pattern(pat, checks)?;
                    }
                    validate_expr(&arm.body, checks)?;
                }
            }
            HirExpressionKind::PolicyDispatch { param, arms, .. } => {
                checks.check_symbol(*param)?;
                for arm in arms {
                    validate_policy_pattern(&arm.pattern, checks)?;
                    validate_expr(&arm.body, checks)?;
                }
            }
            HirExpressionKind::PolicyTest { param, member, .. } => {
                checks.check_symbol(*param)?;
                checks.check_symbol(*member)?;
            }
            HirExpressionKind::For {
                coordinates,
                binding: def_id,
                binding_name: sym,
                iter: iterable,
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            } => {
                if *guard_prelude_len > body.statements.len() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "for loop guard_prelude_len exceeds body statement count"
                            .to_owned(),
                    });
                }
                for (coordinate_def_id, coordinate_name) in coordinates {
                    checks.check_def(*coordinate_def_id)?;
                    checks.check_symbol(*coordinate_name)?;
                }
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
                validate_expr(iterable, checks)?;
                if let Some(guard) = guard {
                    validate_expr(&guard.cond, checks)?;
                }
                if let Some(filter) = filter {
                    validate_expr(filter, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::ForLockstep {
                sources,
                coordinates,
                bindings,
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            } => {
                if *guard_prelude_len > body.statements.len() {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "lockstep loop guard_prelude_len exceeds body statement count"
                            .to_owned(),
                    });
                }
                if sources.len() < 2 || sources.len() != bindings.len() || coordinates.len() > 1 {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "hir",
                        detail: "lockstep walk requires at least two sources, one binder per source, and at most one coordinate".to_owned(),
                    });
                }
                for (coordinate_def_id, coordinate_name) in coordinates {
                    checks.check_def(*coordinate_def_id)?;
                    checks.check_symbol(*coordinate_name)?;
                }
                for (binding_def_id, binding_name) in bindings {
                    checks.check_def(*binding_def_id)?;
                    checks.check_symbol(*binding_name)?;
                }
                for source in sources {
                    validate_expr(source, checks)?;
                }
                if let Some(guard) = guard {
                    validate_expr(&guard.cond, checks)?;
                }
                if let Some(filter) = filter {
                    validate_expr(filter, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::ForFields {
                source,
                name_binding,
                name_binding_name,
                value_binding,
                value_binding_name,
                guard,
                filter,
                authored_body,
                steps,
            } => {
                checks.check_def(*name_binding)?;
                checks.check_symbol(*name_binding_name)?;
                checks.check_def(*value_binding)?;
                checks.check_symbol(*value_binding_name)?;
                validate_expr(source, checks)?;
                if let Some(guard) = guard {
                    validate_expr(&guard.cond, checks)?;
                }
                if let Some(filter) = filter {
                    validate_expr(filter, checks)?;
                }
                validate_block(authored_body, checks)?;
                for step in steps {
                    checks.check_symbol(step.name)?;
                    validate_block(&step.body, checks)?;
                }
            }
            HirExpressionKind::MapFields {
                source,
                binder,
                binder_name,
                additional,
                name_binding,
                conversion,
                authored_body,
                steps,
            } => {
                for (source, def, name) in additional {
                    checks.check_def(*def)?;
                    checks.check_symbol(*name)?;
                    validate_expr(source, checks)?;
                }
                if let Some((def, name)) = name_binding {
                    checks.check_def(*def)?;
                    checks.check_symbol(*name)?;
                }
                checks.check_def(*binder)?;
                checks.check_symbol(*binder_name)?;
                if let Some(ty) = conversion {
                    checks.check_type(*ty)?;
                }
                validate_expr(source, checks)?;
                validate_block(authored_body, checks)?;
                for step in steps {
                    checks.check_symbol(step.name)?;
                    validate_block(&step.body, checks)?;
                }
            }
            // Product binders are declared by this expression rather than local
            // statements, but their names still belong to the same interner.
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                ..
            } => {
                for (binding_def_id, binding_name) in bindings {
                    checks.check_def(*binding_def_id)?;
                    checks.check_symbol(*binding_name)?;
                }
                for range in ranges {
                    validate_expr(range, checks)?;
                }
                validate_block(body, checks)?;
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                validate_expr(start, checks)?;
                validate_expr(end, checks)?;
                if let Some(s) = step {
                    validate_expr(s, checks)?;
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                validate_expr(target, checks)?;
                validate_expr(source, checks)?;
                if let Some(recovery) = recovery {
                    validate_expr(recovery, checks)?;
                }
            }
            HirExpressionKind::Array(elements) => {
                for elem in elements {
                    match elem {
                        radix_hir::HirArrayElement::Expr(e)
                        | radix_hir::HirArrayElement::Spread(e) => {
                            validate_expr(e, checks)?;
                        }
                        radix_hir::HirArrayElement::Infer(_) => {}
                    }
                }
            }
            HirExpressionKind::Struct(def_id, fields) => {
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Struct],
                    "struct literal",
                )?;
                for (sym, e) in fields {
                    checks.check_symbol(*sym)?;
                    validate_expr(e, checks)?;
                }
            }
            HirExpressionKind::Tuple(elements, type_args) => {
                for e in elements {
                    validate_expr(e, checks)?;
                }
                if let Some(tas) = type_args {
                    for ty in tas {
                        checks.check_type(*ty)?;
                    }
                }
            }
            HirExpressionKind::FormatCall(template, args) => {
                checks.check_symbol(*template)?;
                for a in args {
                    validate_expr(a, checks)?;
                }
            }
            HirExpressionKind::Assert(expr, msg) => {
                validate_expr(expr, checks)?;
                if let Some(m) = msg {
                    validate_expr(m, checks)?;
                }
            }
            HirExpressionKind::Panic(expr) | HirExpressionKind::Throw(expr) => {
                validate_expr(expr, checks)?;
            }
            HirExpressionKind::Handled { body, catch } => {
                validate_block(body, checks)?;
                checks.check_def(catch.binding_def_id)?;
                checks.check_symbol(catch.binding_name)?;
                if let Some(ty) = catch.binding_ty {
                    checks.check_type(ty)?;
                }
                validate_block(&catch.body, checks)?;
            }
            HirExpressionKind::Trap(body) => {
                validate_block(body, checks)?;
            }
            HirExpressionKind::CallDefault {
                body,
                default,
                err_ty,
            } => {
                validate_block(body, checks)?;
                validate_expr(default, checks)?;
                if let Some(ty) = err_ty {
                    checks.check_type(*ty)?;
                }
            }
            HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
                for param in params {
                    checks.check_def(param.def_id)?;
                    checks.check_symbol(param.name)?;
                    checks.check_type(param.ty)?;
                    if let Some(ref init) = param.default {
                        validate_expr(init, checks)?;
                    }
                }
                if let Some(ty) = ret_ty {
                    checks.check_type(*ty)?;
                }
                if let Some(ty) = err_ty {
                    checks.check_type(*ty)?;
                }
                validate_expr(body, checks)?;
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                validate_expr(source, checks)?;
                checks.check_type(*target)?;
                if let Some(entries) = entries {
                    for entry in entries {
                        match &entry.key {
                            radix_hir::HirObjectKey::Ident(s)
                            | radix_hir::HirObjectKey::String(s) => checks.check_symbol(*s)?,
                            radix_hir::HirObjectKey::Computed(e)
                            | radix_hir::HirObjectKey::Spread(e) => {
                                validate_expr(e, checks)?;
                            }
                        }
                        if let Some(ref v) = entry.value {
                            validate_expr(v, checks)?;
                        }
                    }
                }
            }
            HirExpressionKind::PointConstruct {
                space,
                target,
                fields,
            } => {
                validate_space_expr(space, checks)?;
                checks.check_type(*target)?;
                for entry in fields {
                    match &entry.key {
                        radix_hir::HirObjectKey::Ident(s) | radix_hir::HirObjectKey::String(s) => {
                            checks.check_symbol(*s)?
                        }
                        radix_hir::HirObjectKey::Computed(e)
                        | radix_hir::HirObjectKey::Spread(e) => {
                            validate_expr(e, checks)?;
                        }
                    }
                    if let Some(ref v) = entry.value {
                        validate_expr(v, checks)?;
                    }
                }
            }
            HirExpressionKind::Conversion {
                route,
                source,
                target,
                params,
                recovery,
                implicit,
            } => {
                match route {
                    Some(radix_hir::HirConversionRoute::Function { def_id, .. }) => {
                        checks.check_def_with_kinds(
                            *def_id,
                            &[ExternalDefKind::Function, ExternalDefKind::Method],
                            "conversion function",
                        )?;
                    }
                    Some(radix_hir::HirConversionRoute::Enum { members, .. }) => {
                        for member in members {
                            checks.check_def_with_kinds(
                                member.variant,
                                &[ExternalDefKind::Variant],
                                "enum conversion variant",
                            )?;
                            checks.check_symbol(member.name)?;
                        }
                    }
                    None => {}
                }
                if let Some(site) = implicit
                    && let Some(slot) = site.slot
                {
                    checks.check_symbol(slot)?;
                }
                validate_expr(source, checks)?;
                let radix_hir::HirConversionTarget::Type(ty) = target;
                checks.check_type(*ty)?;
                for sym in params {
                    checks.check_symbol(*sym)?;
                }
                if let Some(r) = recovery {
                    validate_expr(r, checks)?;
                }
            }
            HirExpressionKind::Widen { operand, from, to } => {
                validate_expr(operand, checks)?;
                checks.check_type(*from)?;
                checks.check_type(*to)?;
            }
            HirExpressionKind::Route { route, opener } => {
                checks.check_symbol(*route)?;
                if let Some(o) = opener {
                    validate_expr(o, checks)?;
                }
            }
            HirExpressionKind::TypeCheck { expr, ty, .. } => {
                validate_expr(expr, checks)?;
                checks.check_type(*ty)?;
            }
            HirExpressionKind::Format { value, spec } => {
                checks.check_symbol(*spec)?;
                validate_expr(value, checks)?;
            }
            HirExpressionKind::Embed(path) => {
                checks.check_symbol(*path)?;
            }
            HirExpressionKind::Empty | HirExpressionKind::ReadLine | HirExpressionKind::Error => {}
        }
        Ok(())
    }

    /// Recurse through binding/variant patterns and check selected IDs and literal symbols.
    ///
    /// A type-test's optional binding is checked, but its tested type and candidate
    /// variant are not. Literal checks use the same string/regex subset as the
    /// expression walker and do not inspect `FloatText::text`. Pattern constructor
    /// membership is not independent evidence of a declaration, because collection
    /// accepts variant-pattern IDs into the registry.
    fn validate_policy_pattern(
        pat: &radix_hir::HirPolicyPattern,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match pat {
            radix_hir::HirPolicyPattern::Member(symbol) => checks.check_symbol(*symbol),
            radix_hir::HirPolicyPattern::Wildcard => Ok(()),
            radix_hir::HirPolicyPattern::Or(alternatives) => {
                for alternative in alternatives {
                    validate_policy_pattern(alternative, checks)?;
                }
                Ok(())
            }
        }
    }

    fn validate_pattern(
        pat: &radix_hir::HirPattern,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        fn family_pattern_type_matches(
            types: &[radix_types::Type],
            ty: radix_types::TypeId,
            family: radix_hir::HirPatternFamily,
        ) -> bool {
            match &types[ty.0 as usize] {
                radix_types::Type::Record(_) => family == radix_hir::HirPatternFamily::Record,
                radix_types::Type::Tensor(_, _) => family == radix_hir::HirPatternFamily::Tensor,
                radix_types::Type::Alias(_, inner)
                | radix_types::Type::Ref(_, inner)
                | radix_types::Type::Applied(inner, _) => {
                    family_pattern_type_matches(types, *inner, family)
                }
                _ => false,
            }
        }
        match pat {
            radix_hir::HirPattern::Binding(def_id, sym) => {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
            }
            radix_hir::HirPattern::Alias(def_id, sym, inner) => {
                checks.check_def(*def_id)?;
                checks.check_symbol(*sym)?;
                validate_pattern(inner, checks)?;
            }
            radix_hir::HirPattern::Variant(def_id, subpatterns) => {
                checks.check_variant_def(*def_id)?;
                checks.check_def_with_kinds(
                    *def_id,
                    &[ExternalDefKind::Variant],
                    "variant pattern",
                )?;
                for sp in subpatterns {
                    validate_pattern(sp, checks)?;
                }
            }
            radix_hir::HirPattern::Literal(lit) | radix_hir::HirPattern::NegatedLiteral(lit) => {
                match lit {
                    radix_hir::HirLiteral::IntText { text: s, .. }
                    | radix_hir::HirLiteral::String(s)
                    | radix_hir::HirLiteral::Ascii(s)
                    | radix_hir::HirLiteral::Bytes(s)
                    | radix_hir::HirLiteral::Regex(s, None) => checks.check_symbol(*s)?,
                    radix_hir::HirLiteral::Regex(s, Some(f)) => {
                        checks.check_symbol(*s)?;
                        checks.check_symbol(*f)?;
                    }
                    _ => {}
                }
            }
            radix_hir::HirPattern::TypeTest {
                candidate, binding, ..
            } => {
                if let Some(def_id) = candidate {
                    checks.check_variant_def(*def_id)?;
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Variant],
                        "type-test pattern candidate",
                    )?;
                }
                if let Some((def_id, sym)) = binding {
                    checks.check_def(*def_id)?;
                    checks.check_symbol(*sym)?;
                }
            }
            radix_hir::HirPattern::Family {
                family,
                resolved,
                binding,
            } => {
                let Some(ty) = resolved else {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "family pattern",
                        detail: "family pattern has no resolved closed-set member".to_owned(),
                    });
                };
                checks.check_type(*ty)?;
                if !family_pattern_type_matches(checks.types, *ty, *family) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "family pattern",
                        detail: "resolved type does not belong to the recorded family".to_owned(),
                    });
                }
                if let Some((def_id, sym)) = binding {
                    checks.check_def(*def_id)?;
                    checks.check_symbol(*sym)?;
                }
            }
            radix_hir::HirPattern::Or(patterns) => {
                for pattern in patterns {
                    validate_pattern(pattern, checks)?;
                }
            }
            radix_hir::HirPattern::Wildcard => {}
        }
        Ok(())
    }

    /// Check annotation text, optional contract identity, and referenced field payloads.
    ///
    /// Numeric/boolean constants and `Nihil` need no lookup; expression values
    /// use the same HIR context as the annotation's owner.
    fn validate_annotation(
        ann: &radix_hir::HirAnnotation,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        checks.check_symbol(ann.family)?;
        if let Some(def_id) = ann.contract_id {
            checks.check_def(def_id)?;
        }
        for field in &ann.fields {
            checks.check_symbol(field.name)?;
            match &field.value {
                radix_hir::HirAnnotationValue::Expr(e) => {
                    validate_expr(e, checks)?;
                }
                radix_hir::HirAnnotationValue::Type(ty) => checks.check_type(*ty)?,
                radix_hir::HirAnnotationValue::Symbol(s)
                | radix_hir::HirAnnotationValue::String(s) => checks.check_symbol(*s)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// Check owner/attachment coherence and selected authored-form witnesses.
    ///
    /// Source anchors are independent of semantic `HirId`s. An owner's absent
    /// semantic link is legal, but a present one must resolve. Await-assignment
    /// records must name awaited declarations, and repeated checked witness keys
    /// are refused so reconstruction cannot silently overwrite them. Missing
    /// authored type records are allowed; present ones must agree with HIR.
    /// Other presentation families are only partially covered: this function is
    /// not an exhaustive validation of every witness vector in `HirPresentation`.
    /// It does not require spans or anchors to describe actual source bytes;
    /// no source buffer is available to establish that relationship.
    fn validate_presentation(
        artifact: &HirArtifact,
        presentation: &radix_hir::HirPresentation,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        // Owner anchor ids must be unique. Each owner's semantic back-ref,
        // when present, must resolve to an in-tree node (HirId) or a known
        // definition (DefId); a dangling back-ref is a sidecar corruption.
        let mut owner_ids: FxHashSet<u32> = FxHashSet::default();
        for owner in &presentation.trivia.owners {
            if !owner_ids.insert(owner.id.0) {
                return Err(HirArtifactError::InvalidPresentation {
                    issue: "duplicate_owner_anchor",
                    anchor: owner.id.0,
                });
            }
            match &owner.semantic {
                Some(radix_hir::HirOwnerRef::Hir(id)) => checks.check_hir(*id)?,
                Some(radix_hir::HirOwnerRef::Def(def_id)) => checks.check_def(*def_id)?,
                None => {}
            }
        }

        let mut await_bindings = AwaitBindingCollector::default();
        radix_hir::visit::walk_program(&mut await_bindings, &artifact.hir);
        let mut yield_await_inventory = YieldAwaitInventory::default();
        radix_hir::visit::walk_program(&mut yield_await_inventory, &artifact.hir);
        let mut await_assignment_defs = FxHashSet::default();
        let mut yield_await_defs = FxHashSet::default();
        for mark in &presentation.decls.marks {
            let def_id = mark.def_id();
            checks.check_def(def_id)?;
            match mark {
                radix_hir::HirDefMark::AwaitAssignment(_) => {
                    if !await_bindings.defs.contains(&def_id) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "await_assignment_binding_not_awaited",
                            anchor: def_id.0,
                        });
                    }
                    if !await_assignment_defs.insert(def_id) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_await_assignment_binding",
                            anchor: def_id.0,
                        });
                    }
                }
                radix_hir::HirDefMark::YieldAwait(_) => {
                    if !await_bindings.defs.contains(&def_id) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "yield_await_binding_not_awaited",
                            anchor: def_id.0,
                        });
                    }
                    if !yield_await_defs.insert(def_id) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_yield_await_binding",
                            anchor: def_id.0,
                        });
                    }
                    let name_is_synthetic = yield_await_inventory
                        .runs
                        .get(&def_id)
                        .and_then(|name| artifact.interner.get(name.0 as usize))
                        .is_some_and(|name| {
                            name.strip_prefix(&format!("__yield_await_{}", def_id.0))
                                .is_some_and(|suffix| suffix.bytes().all(|b| b == b'_'))
                        });
                    if !name_is_synthetic
                        || yield_await_inventory.definitions.get(&def_id) != Some(&1)
                        || yield_await_inventory.uses.get(&def_id) != Some(&1)
                    {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "invalid_yield_await_expansion",
                            anchor: def_id.0,
                        });
                    }
                }
                radix_hir::HirDefMark::CompileTimeLocal(_)
                | radix_hir::HirDefMark::KernelHead(_)
                | radix_hir::HirDefMark::AssociatedSize(_) => {}
            }
        }
        for binding in &presentation.bindings.function_modifiers {
            checks.check_def(binding.local)?;
        }
        validate_presentation_attachments(presentation, &owner_ids, checks)?;
        validate_reduction_preludes(artifact, presentation, checks)?;
        validate_converted_binders(artifact, presentation, checks)?;
        validate_implied_range_starts(artifact, checks)?;

        validate_presentation_structural_ends(presentation)?;

        let check_symbol = |sym| checks.check_symbol(sym);
        let check_hir = |hir_id| checks.check_hir(hir_id);
        let check_def = |def_id| checks.check_def(def_id);
        let check_type = |ty| checks.check_type(ty);
        let check_index = |index| checks.check_index(index);
        type_form_validation::validate_authored_type_records(
            artifact,
            presentation,
            &check_symbol,
            &check_hir,
            &check_def,
            &check_type,
            &check_index,
        )?;
        let check_constructor_def = |def_id| {
            checks.check_def_with_kinds(
                def_id,
                &[ExternalDefKind::Struct],
                "conversation constructor",
            )
        };
        type_form_validation::validate_conversation_constructor(artifact, &check_constructor_def)?;

        // Each by-label `iuncta` read and each template-holes record annotates at most one
        // expression node. A dangling or duplicated id is a producer defect.
        let mut label_access_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        let mut template_hole_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        let mut int_literal_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        let mut route_text_ids: FxHashSet<radix_hir::HirId> = FxHashSet::default();
        for payload in &presentation.exprs.payloads {
            match payload {
                radix_hir::HirExprPayload::TupleLabel(access) => {
                    checks.check_symbol(access.label)?;
                    checks.check_hir(access.expr_id)?;
                    if !label_access_ids.insert(access.expr_id) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_tuple_label_access",
                            anchor: access.expr_id.0,
                        });
                    }
                }
                radix_hir::HirExprPayload::TemplateHoles(holes) => {
                    checks.check_symbol(holes.template)?;
                    checks.check_hir(holes.expr)?;
                    for (label, _) in &holes.labeled_actuals {
                        checks.check_symbol(*label)?;
                    }
                    if !template_hole_ids.insert(holes.expr) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_template_holes",
                            anchor: holes.expr.0,
                        });
                    }
                }
                radix_hir::HirExprPayload::IntLiteralText(lit) => {
                    checks.check_symbol(lit.text)?;
                    checks.check_hir(lit.expr)?;
                    if !int_literal_ids.insert(lit.expr) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_int_literal_text",
                            anchor: lit.expr.0,
                        });
                    }
                }
                radix_hir::HirExprPayload::RouteText(route) => {
                    checks.check_symbol(route.text)?;
                    checks.check_hir(route.expr)?;
                    if !route_text_ids.insert(route.expr) {
                        return Err(HirArtifactError::InvalidPresentation {
                            issue: "duplicate_route_text",
                            anchor: route.expr.0,
                        });
                    }
                }
                radix_hir::HirExprPayload::Embed(_) => {}
            }
        }

        Ok(())
    }

    // ── Type arena walk helper ──────────────────────────────────────────

    /// Check immediate references stored in a type slot, not recursive type equivalence.
    ///
    /// Every slot is visited separately by the caller, avoiding recursive expansion
    /// of nominal definitions. Scalar widths, inference markers, and error sentinels
    /// have no checked references here and are not rejected for their semantic state.
    fn validate_type(
        ty: &radix_types::Type,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        match ty {
            radix_types::Type::Rational
            | radix_types::Type::Primitive(_)
            | radix_types::Type::TensorEdgePolicy(_)
            | radix_types::Type::SizedNumeric(_, _)
            | radix_types::Type::ModularWord(_)
            | radix_types::Type::Bits(_)
            | radix_types::Type::SaturatingWord(_)
            | radix_types::Type::RangedInt { .. }
            | radix_types::Type::WitnessRangedInt { .. }
            | radix_types::Type::PolicyFloat(_, _)
            | radix_types::Type::RangedFloat { .. }
            | radix_types::Type::SizedInstant(_)
            | radix_types::Type::Infer(_)
            | radix_types::Type::InferUnion(_)
            | radix_types::Type::MarkerHole { .. }
            | radix_types::Type::Error => {}
            radix_types::Type::Array(t)
            | radix_types::Type::Set(t)
            | radix_types::Type::Promise(t)
            | radix_types::Type::Cursor(t)
            | radix_types::Type::Queue(t)
            | radix_types::Type::Stack(t)
            | radix_types::Type::Atomic(t)
            | radix_types::Type::Complex(t)
            | radix_types::Type::Range(t, _)
            | radix_types::Type::Option(t)
            | radix_types::Type::Ref(_, t) => {
                checks.check_type(*t)?;
            }
            radix_types::Type::PromiseFailable(t, e) | radix_types::Type::AsyncCursor(t, e) => {
                checks.check_type(*t)?;
                checks.check_type(*e)?;
            }
            radix_types::Type::Map(k, v) | radix_types::Type::Ledger(k, v) => {
                checks.check_type(*k)?;
                checks.check_type(*v)?;
            }
            radix_types::Type::Record(fields) => {
                for (&sym, &tid) in fields {
                    checks.check_symbol(sym)?;
                    checks.check_type(tid)?;
                }
            }
            radix_types::Type::RangedArray { element, .. } => {
                checks.check_type(*element)?;
            }
            radix_types::Type::Tensor(t, i)
            | radix_types::Type::Vector(t, i)
            | radix_types::Type::Matrix(t, i)
            | radix_types::Type::Sparse(t, i)
            | radix_types::Type::BoundedArray {
                element: t,
                capacity: i,
            }
            | radix_types::Type::BoundedQueue {
                element: t,
                capacity: i,
            }
            | radix_types::Type::BoundedStack {
                element: t,
                capacity: i,
            } => {
                checks.check_type(*t)?;
                checks.check_index(*i)?;
            }
            radix_types::Type::Heap {
                element, capacity, ..
            } => {
                checks.check_type(*element)?;
                if let Some(capacity) = capacity {
                    checks.check_index(*capacity)?;
                }
            }
            radix_types::Type::BoundedString { capacity }
            | radix_types::Type::BoundedAscii { capacity }
            | radix_types::Type::BoundedBytes { capacity }
            | radix_types::Type::Pages { count: capacity } => {
                checks.check_index(*capacity)?;
            }
            radix_types::Type::SymbolicFloat { sign, exp, mant } => {
                checks.check_index(*sign)?;
                checks.check_index(*exp)?;
                checks.check_index(*mant)?;
            }
            radix_types::Type::SymbolicSigned { width }
            | radix_types::Type::SymbolicUnsigned { width }
            | radix_types::Type::SymbolicBits { width } => {
                checks.check_index(*width)?;
            }
            radix_types::Type::SymbolicDecimal { width, scale } => {
                checks.check_index(*width)?;
                checks.check_index(*scale)?;
            }
            radix_types::Type::Struct(d) => {
                checks.check_def_with_kinds(*d, &[ExternalDefKind::Struct], "type struct")?;
            }
            radix_types::Type::Enum(d) => {
                checks.check_def_with_kinds(*d, &[ExternalDefKind::Enum], "type enum")?;
            }
            radix_types::Type::Interface(d) => {
                checks.check_def_with_kinds(*d, &[ExternalDefKind::Interface], "type interface")?;
            }
            radix_types::Type::Alias(d, t) => {
                checks.check_def_with_kinds(*d, &[ExternalDefKind::TypeAlias], "type alias")?;
                checks.check_type(*t)?;
            }
            radix_types::Type::Func(sig) => {
                checks.check_type(sig.ret)?;
                if let Some(et) = sig.err {
                    checks.check_type(et)?;
                }
                for param in &sig.type_params {
                    validate_generic_param_constraint(&param.constraint, checks)?;
                    validate_generic_param_domain(param, checks)?;
                    if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) = param.default
                    {
                        checks.check_type(ty)?;
                    }
                    checks.check_symbol(param.name)?;
                }
                for pt in &sig.params {
                    checks.check_type(pt.ty)?;
                }
            }
            radix_types::Type::Param(name) => {
                checks.check_symbol(*name)?;
            }
            radix_types::Type::Applied(base, args) => {
                checks.check_type(*base)?;
                for arg in args {
                    match arg {
                        radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                        radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                        radix_types::AppliedArg::Policy(
                            radix_types::GenericPolicyArg::Policy(sym)
                            | radix_types::GenericPolicyArg::Param(sym),
                        ) => checks.check_symbol(*sym)?,
                        // An unsolved `via _` hole must never reach a serialized artifact.
                        radix_types::AppliedArg::Policy(radix_types::GenericPolicyArg::Infer(
                            _,
                        )) => {
                            return Err(HirArtifactError::MalformedSnapshot {
                                kind: "types",
                                detail: "unsolved policy hole in applied type".to_owned(),
                            });
                        }
                    }
                }
            }
            radix_types::Type::Union(members)
            | radix_types::Type::Intersection(members)
            | radix_types::Type::Tuple(members) => {
                for m in members {
                    checks.check_type(*m)?;
                }
            }
            radix_types::Type::Space(def_id) => {
                checks.check_def_with_kinds(*def_id, &[ExternalDefKind::Space], "type space")?;
            }
            radix_types::Type::Point(space) => {
                fn check_space_ref(
                    space: &radix_types::SpaceRef,
                    checks: &IntegrityChecks<'_>,
                ) -> Result<(), HirArtifactError> {
                    match space {
                        radix_types::SpaceRef::Named(def_id) => checks.check_def_with_kinds(
                            *def_id,
                            &[ExternalDefKind::Space],
                            "point space",
                        ),
                        radix_types::SpaceRef::Specialize { base, args } => {
                            check_space_ref(base, checks)?;
                            for arg in args {
                                match arg {
                                    radix_types::AppliedArg::Type(id) => checks.check_type(*id)?,
                                    radix_types::AppliedArg::Size(id) => checks.check_index(*id)?,
                                    radix_types::AppliedArg::Policy(
                                        radix_types::GenericPolicyArg::Policy(sym)
                                        | radix_types::GenericPolicyArg::Param(sym),
                                    ) => checks.check_symbol(*sym)?,
                                    radix_types::AppliedArg::Policy(
                                        radix_types::GenericPolicyArg::Infer(_),
                                    ) => {
                                        return Err(HirArtifactError::MalformedSnapshot {
                                            kind: "types",
                                            detail: "unsolved policy hole in space point type"
                                                .to_owned(),
                                        });
                                    }
                                }
                            }
                            Ok(())
                        }
                        radix_types::SpaceRef::Refine { base, .. } => check_space_ref(base, checks),
                        radix_types::SpaceRef::Binary { left, right, .. } => {
                            check_space_ref(left, checks)?;
                            check_space_ref(right, checks)
                        }
                    }
                }
                check_space_ref(space, checks)?;
            }
        }
        Ok(())
    }

    // ── Resolver snapshot walk helper ───────────────────────────────────

    /// Field initializers cross the interface as a restricted expression tree.
    ///
    /// Symbols and types have already been mapped to the importer's arenas, but
    /// `HirId`s still belong to the exporter and are deliberately not checked.
    /// Literals, `Vacua`, unary/binary expressions, arrays, tuples, `Scriptum`, and
    /// `Verte` recurse through this same allowlist. Inferred array elements and all
    /// other expression forms return `MalformedSnapshot`, even if their references
    /// would be in bounds. This prevents foreign definition uses from being treated
    /// as valid local HIR; it does not evaluate an initializer or typecheck operators.
    fn validate_field_init(
        expr: &radix_hir::HirExpression,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use radix_hir::{HirArrayElement, HirLiteral, HirObjectKey};
        if let Some(ty) = expr.ty {
            checks.check_type(ty)?;
        }
        match &expr.kind {
            HirExpressionKind::Literal(literal) => match literal {
                HirLiteral::String(sym) | HirLiteral::Ascii(sym) | HirLiteral::Bytes(sym) => {
                    checks.check_symbol(*sym)
                }
                HirLiteral::IntText { text, .. } | HirLiteral::FloatText { text, .. } => {
                    checks.check_symbol(*text)
                }
                HirLiteral::Regex(pattern, flags) => {
                    checks.check_symbol(*pattern)?;
                    flags.map_or(Ok(()), |flags| checks.check_symbol(flags))
                }
                _ => Ok(()),
            },
            HirExpressionKind::Empty => Ok(()),
            HirExpressionKind::Unary(_, inner) => validate_field_init(inner, checks),
            HirExpressionKind::Binary(_, left, right) => {
                validate_field_init(left, checks)?;
                validate_field_init(right, checks)
            }
            HirExpressionKind::Array(items) => {
                for item in items {
                    match item {
                        HirArrayElement::Expr(inner) | HirArrayElement::Spread(inner) => {
                            validate_field_init(inner, checks)?;
                        }
                        HirArrayElement::Infer(_) => return Err(unsupported_field_init()),
                    }
                }
                Ok(())
            }
            HirExpressionKind::Tuple(items, arguments) => {
                for item in items {
                    validate_field_init(item, checks)?;
                }
                for argument in arguments.iter().flatten() {
                    checks.check_type(*argument)?;
                }
                Ok(())
            }
            HirExpressionKind::FormatCall(template, items) => {
                checks.check_symbol(*template)?;
                for item in items {
                    validate_field_init(item, checks)?;
                }
                Ok(())
            }
            HirExpressionKind::Ascribe {
                source,
                target,
                entries,
            } => {
                checks.check_type(*target)?;
                validate_field_init(source, checks)?;
                for entry in entries.iter().flatten() {
                    match &entry.key {
                        HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                            checks.check_symbol(*name)?;
                        }
                        HirObjectKey::Computed(inner) | HirObjectKey::Spread(inner) => {
                            validate_field_init(inner, checks)?;
                        }
                    }
                    if let Some(value) = &entry.value {
                        validate_field_init(value, checks)?;
                    }
                }
                Ok(())
            }
            _ => Err(unsupported_field_init()),
        }
    }

    /// Keep unsupported initializer syntax distinct from an individual dangling reference.
    fn unsupported_field_init() -> HirArtifactError {
        HirArtifactError::MalformedSnapshot {
            kind: "file interface field initializer",
            detail: "expression form is outside the definition-free initializer surface".to_owned(),
        }
    }

    /// Check exported signatures, nominal payloads, and imported proof/body contracts.
    ///
    /// All checked symbols, types, and nominal definitions use the importing
    /// context. A missing library identity is legal; a present one needs a nonempty
    /// provider string and module-path vector, not necessarily nonempty segments.
    /// Field initializers use the restricted walker because their node IDs still
    /// belong to the exporter.
    ///
    /// Eligibility and device member keys must each be unique within their own
    /// contract list and name a function export. `ScalarF32V1` requires a source
    /// body channel and a nongeneric, synchronous, nongenerator, nonfailable f32
    /// signature with owned, required, non-`sponte` f32 parameters. Zero parameters
    /// are allowed. `PureStaticV1` requires a source channel, pure/static flags and
    /// fixed-width leaves with owned required parameters. This is a signature/tag check,
    /// not validation of a source body. Device contracts accept source or missing bodies; canonical bodies need
    /// nonempty template bytes; template validity and device-mode compatibility
    /// are not verified here.
    /// Ordinary export-name uniqueness and export-kind consistency beyond these
    /// checks are not established by this walk. Availability and folded-constant
    /// payload vectors are not inspected. Imported struct implementation rows
    /// check argument types but not the implemented contract's definition ID.
    fn validate_file_interface_snapshot(
        iface: &crate::artifact::FileInterfaceSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::{DeviceBodyChannelWire, FileExportSnapshot};

        let mut device_members = std::collections::BTreeSet::new();
        let mut eligibility_members = std::collections::BTreeSet::new();
        // An ordinary eligibility proof is independent of an authored device role.
        // Check its source/signature surface rather than requiring a device-contract row.
        for (member, contract) in &iface.eligibility_contracts {
            checks.check_symbol(*member)?;
            let signature = iface.exports.iter().find_map(|(name, export)| {
                if name != member {
                    return None;
                }
                match export {
                    FileExportSnapshot::Function(sig) => Some(sig),
                    _ => None,
                }
            });
            // Inspect the stored carrier directly: aliases and other wrappers do
            // not establish the concrete scalar signature this proof tag requires.
            let scalar = |ty: radix_types::TypeId| {
                matches!(
                    checks.types.get(ty.0 as usize),
                    Some(radix_types::Type::SizedNumeric(
                        radix_types::Primitive::Float,
                        radix_types::NumericWidth::F32
                    ))
                )
            };
            let signature_valid = signature.is_some_and(|sig| {
                sig.type_params.is_empty()
                    && !sig.is_async
                    && !sig.is_generator
                    && sig.err.is_none()
                    && scalar(sig.ret)
                    && sig.params.iter().all(|param| {
                        scalar(param.ty)
                            && param.mode == radix_types::SemanticParamMode::Owned
                            && !param.optional
                            && !param.sponte
                    })
            });
            let leaf = |ty: radix_types::TypeId| {
                matches!(
                    checks.types.get(ty.0 as usize),
                    Some(
                        radix_types::Type::SizedNumeric(..)
                            | radix_types::Type::Bits(..)
                            | radix_types::Type::Vector(..)
                            | radix_types::Type::Struct(..)
                            | radix_types::Type::Enum(..)
                    )
                )
            };
            let pure_static_valid = signature.is_some_and(|sig| {
                sig.is_pure
                    && sig.is_static
                    && !sig.is_capturing
                    && sig.type_params.is_empty()
                    && !sig.is_async
                    && !sig.is_generator
                    && sig.err.is_none()
                    && (leaf(sig.ret)
                        || matches!(
                            checks.types.get(sig.ret.0 as usize),
                            Some(radix_types::Type::Primitive(radix_types::Primitive::Void))
                        ))
                    && sig.params.iter().all(|p| {
                        leaf(p.ty)
                            && p.mode == radix_types::SemanticParamMode::Owned
                            && !p.optional
                            && !p.sponte
                    })
            });
            let proof_valid = match contract.proof {
                crate::artifact::EligibilityProofWire::PureStaticV1 => {
                    matches!(contract.body, DeviceBodyChannelWire::Source) && pure_static_valid
                }
                crate::artifact::EligibilityProofWire::ScalarF32V1 => {
                    matches!(contract.body, DeviceBodyChannelWire::Source) && signature_valid
                }
            };
            if !eligibility_members.insert(member.0) || !proof_valid {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "EligibilityContract",
                    detail: "eligibility proof must name a valid source callable".to_owned(),
                });
            }
        }
        for (member, contract) in &iface.device_contracts {
            checks.check_symbol(*member)?;
            if !device_members.insert(member.0)
                || !iface.exports.iter().any(|(name, export)| {
                    name == member && matches!(export, FileExportSnapshot::Function(_))
                })
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "DeviceContract",
                    detail: "device contract must name one exported function".to_owned(),
                });
            }
            if matches!(&contract.body, DeviceBodyChannelWire::Canonical { template, .. } if template.is_empty())
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "DeviceContract",
                    detail: "canonical device body must have template bytes".to_owned(),
                });
            }
        }
        let mut policy_members = FxHashSet::default();
        for (member, row) in &iface.tensor_edge_policy_requirements {
            checks.check_symbol(*member)?;
            let signature = iface
                .exports
                .iter()
                .find_map(|(name, export)| match export {
                    FileExportSnapshot::Function(sig) if name == member => Some(sig),
                    _ => None,
                });
            if !policy_members.insert(*member)
                || !row.function.is_builtin()
                || row.requirements.is_empty()
                || signature.is_none()
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "resolver",
                    detail: "invalid imported tensor edge-policy requirements row".to_owned(),
                });
            }
            for requirement in &row.requirements {
                checks.check_type(requirement.policy_type)?;
                checks.check_type(requirement.element_type)?;
                if !signature.is_some_and(|signature| {
                    let radix_types::Type::Param(name) =
                        &checks.types[requirement.policy_type.0 as usize]
                    else {
                        return false;
                    };
                    signature.type_params.iter().any(|param| {
                        param.name == *name
                            && matches!(
                                param.sort,
                                radix_types::GenericParamSort::Type
                                    | radix_types::GenericParamSort::Policy
                            )
                    })
                }) {
                    return Err(HirArtifactError::MalformedSnapshot {
                        kind: "resolver",
                        detail: "imported tensor edge policy must name an exported function type parameter".to_owned(),
                    });
                }
            }
        }
        let mut field_walk_members = std::collections::BTreeSet::new();
        for member in &iface.field_walk_templates {
            checks.check_symbol(*member)?;
            if !field_walk_members.insert(member.0)
                || !iface.exports.iter().any(|(name, export)| {
                    name == member && matches!(export, FileExportSnapshot::Function(_))
                })
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "FieldWalkTemplate",
                    detail: "field-walk template must name one exported function".to_owned(),
                });
            }
        }
        let mut air_members = std::collections::BTreeSet::new();
        for member in &iface.air_callables {
            checks.check_symbol(*member)?;
            if !air_members.insert(member.0)
                || !iface.exports.iter().any(|(name, export)| {
                    name == member && matches!(export, FileExportSnapshot::Function(_))
                })
            {
                return Err(HirArtifactError::MalformedSnapshot {
                    kind: "AirCallable",
                    detail: "AIR callable must name one exported function".to_owned(),
                });
            }
        }
        for member in &iface.const_members {
            checks.check_symbol(*member)?;
        }
        for (member, _) in &iface.deprecated {
            checks.check_symbol(*member)?;
        }
        for ((owner, member), _) in &iface.deprecated_members {
            checks.check_symbol(*owner)?;
            checks.check_symbol(*member)?;
        }
        for (canonical, projected) in &iface.canonical_exports {
            checks.check_symbol(*canonical)?;
            checks.check_symbol(*projected)?;
        }
        if let Some(identity) = &iface.identity
            && (identity.provider.is_empty() || identity.module_path.is_empty())
        {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "file interface identity",
                detail: "a library identity names a provider and a module path".to_owned(),
            });
        }
        for (sym, export) in &iface.exports {
            checks.check_symbol(*sym)?;
            match export {
                FileExportSnapshot::Function(sig) => {
                    checks.check_type(sig.ret)?;
                    if let Some(et) = sig.err {
                        checks.check_type(et)?;
                    }
                    for param in &sig.type_params {
                        checks.check_symbol(param.name)?;
                        validate_generic_param_constraint(&param.constraint, checks)?;
                        validate_generic_param_domain(param, checks)?;
                        if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) =
                            param.default
                        {
                            checks.check_type(ty)?;
                        }
                    }
                    for pt in &sig.params {
                        checks.check_type(pt.ty)?;
                    }
                }
                FileExportSnapshot::Type { ty, def_id } => {
                    checks.check_type(*ty)?;
                    if let Some(d) = def_id {
                        checks.check_def_with_kinds(
                            *d,
                            &[
                                ExternalDefKind::Struct,
                                ExternalDefKind::Enum,
                                ExternalDefKind::Interface,
                                ExternalDefKind::TypeAlias,
                                ExternalDefKind::Const,
                                ExternalDefKind::Space,
                            ],
                            "file export type",
                        )?;
                    }
                }
                FileExportSnapshot::Enum {
                    def_id,
                    ty,
                    variants,
                    shared_fields,
                } => {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Enum],
                        "file export enum",
                    )?;
                    checks.check_type(*ty)?;
                    if !matches!(
                        checks.types.get(ty.0 as usize),
                        Some(radix_types::Type::Enum(type_def)) if type_def == def_id
                    ) {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "resolver",
                            detail: format!(
                                "enum export definition id {} does not match its enum type",
                                def_id.0
                            ),
                        });
                    }
                    for field in shared_fields {
                        checks.check_symbol(field.name)?;
                        checks.check_type(field.ty)?;
                        if let Some(init) = &field.init {
                            validate_field_init(init, checks)?;
                        }
                    }
                    for variant in variants {
                        checks.check_def_with_kinds(
                            variant.def_id,
                            &[ExternalDefKind::Variant],
                            "file export enum variant",
                        )?;
                        checks.check_symbol(variant.name)?;
                        for field in &variant.fields {
                            checks.check_symbol(field.name)?;
                            checks.check_type(field.ty)?;
                            if let Some(init) = &field.init {
                                validate_field_init(init, checks)?;
                            }
                        }
                    }
                }
                FileExportSnapshot::Struct {
                    def_id,
                    ty,
                    type_params,
                    fields,
                    methods,
                    implements,
                    ..
                } => {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Struct],
                        "file export struct",
                    )?;
                    checks.check_type(*ty)?;
                    for param in type_params {
                        checks.check_symbol(*param)?;
                    }
                    for field in fields {
                        checks.check_symbol(field.name)?;
                        checks.check_type(field.ty)?;
                        if let Some(init) = &field.init {
                            validate_field_init(init, checks)?;
                        }
                    }
                    for contract in implements {
                        for arg in &contract.args {
                            checks.check_type(*arg)?;
                        }
                    }
                    for method in methods {
                        checks.check_def_with_kinds(
                            method.def_id,
                            &[ExternalDefKind::Method],
                            "file export struct method",
                        )?;
                        checks.check_symbol(method.name)?;
                        checks.check_symbol(method.surface_name)?;
                        checks.check_type(method.sig.ret)?;
                        if let Some(error_ty) = method.sig.err {
                            checks.check_type(error_ty)?;
                        }
                        for param in &method.sig.type_params {
                            checks.check_symbol(param.name)?;
                            validate_generic_param_constraint(&param.constraint, checks)?;
                            validate_generic_param_domain(param, checks)?;
                            if let Some(radix_types::SemanticGenericParamDefault::Type(ty)) =
                                param.default
                            {
                                checks.check_type(ty)?;
                            }
                        }
                        for param in &method.sig.params {
                            checks.check_type(param.ty)?;
                        }
                    }
                }
                FileExportSnapshot::Space {
                    def_id,
                    ty,
                    axes,
                    methods,
                } => {
                    checks.check_def_with_kinds(
                        *def_id,
                        &[ExternalDefKind::Space],
                        "file export space",
                    )?;
                    checks.check_type(*ty)?;
                    if !matches!(
                        checks.types.get(ty.0 as usize),
                        Some(radix_types::Type::Space(type_def)) if type_def == def_id
                    ) {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "resolver",
                            detail: format!(
                                "space export definition id {} does not match its space type",
                                def_id.0
                            ),
                        });
                    }
                    for (axis_name, axis_def) in axes {
                        checks.check_symbol(*axis_name)?;
                        checks.check_def_with_kinds(
                            *axis_def,
                            &[ExternalDefKind::Axis],
                            "file export space axis",
                        )?;
                    }
                    for (method_name, method_def) in methods {
                        checks.check_symbol(*method_name)?;
                        checks.check_def_with_kinds(
                            *method_def,
                            &[ExternalDefKind::Method],
                            "file export space method",
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    // The implicit console has no import item. Carried units omit the root
    // library registry, so require a unique synthetic namespace declaration
    // and its own console interface. Do not admit arbitrary module references.
    fn register_implicit_console(
        provider: &crate::artifact::ProviderUnitWire,
        registry: &mut FxHashSet<radix_types::DefId>,
    ) -> Result<(), HirArtifactError> {
        let mut bindings = provider
            .resolver
            .module_bindings
            .iter()
            .filter(|(_, name)| {
                provider.interner.get(name.0 as usize).map(String::as_str)
                    == Some("norma:console#deprecated-io")
            });
        let Some((id, symbol)) = bindings.next() else {
            return Ok(());
        };
        if bindings.next().is_some() {
            return Err(HirArtifactError::MalformedSnapshot {
                kind: "module bindings",
                detail: "duplicate implicit console namespace".to_owned(),
            });
        }
        // Standalone and package loaders encode the same library with
        // different provider coordinates.
        let declared = provider
            .resolver
            .file_interfaces
            .iter()
            .any(|(name, interface)| {
                name == symbol
                    && interface.identity.as_ref().is_some_and(|identity| {
                        matches!(
                            (identity.provider.as_str(), identity.package.as_deref()),
                            ("norma", None) | ("package", Some("norma"))
                        ) && identity.module_path == ["console"]
                    })
            });
        if declared {
            registry.insert(*id);
        }
        Ok(())
    }

    /// Recurse into embedded provider units with fresh local checking contexts.
    ///
    /// Each unit supplies its own snapshots, resolver, HIR, generic calls, and
    /// shape/policy facts; consumer arena lengths cannot validate these references.
    /// `Failed` markers carry no unit to inspect and are skipped without turning
    /// that recorded provider failure into an error from this integrity walk.
    /// Map keys and failure messages are opaque strings, not resolved import paths
    /// or evidence that a provider can be loaded or executed.
    /// Providers have no presentation sidecar or consumer-only top-level tables.
    /// Their definition registry is built from that provider's HIR and resolver
    /// with an empty library registry; unlike the root registry, it is not extended
    /// with definitions from nested providers. Nested units are then checked in
    /// turn, and a failure in any unit aborts the enclosing artifact's validation.
    fn validate_nested_providers(
        units: &std::collections::BTreeMap<String, crate::artifact::ProviderCarriageEntryWire>,
    ) -> Result<(), HirArtifactError> {
        use crate::artifact::ProviderCarriageEntryWire;

        for entry in units.values() {
            let ProviderCarriageEntryWire::Unit(provider) = entry else {
                continue;
            };
            let provider = provider.as_ref();
            let libraries = radix_hir::LibraryRegistry::default();
            let mut def_registry =
                collect_def_registry_for_parts(&provider.hir, &libraries, &provider.resolver);
            def_registry.extend(
                provider
                    .radix_lanes
                    .iter()
                    .filter_map(|lane| lane.backward.as_ref().map(|b| b.companion_def_id)),
            );
            register_implicit_console(provider, &mut def_registry)?;
            register_assoc_size_paths(&provider.types, &mut def_registry, &provider.interner)?;
            let hir_registry = collect_hir_registry_for_hir(&provider.hir, std::iter::empty());
            let variant_registry = collect_variant_registry(&provider.hir, &provider.resolver);
            let checks = IntegrityChecks {
                types: provider.types.types(),
                def_registry: &def_registry,
                variant_registry: &variant_registry,
                hir_registry: &hir_registry,
                type_count: provider.types.type_count(),
                interner_len: provider.interner.len(),
                index_count: provider.types.indices().len(),
                external_defs: None,
            };
            validate_interner(&provider.interner)?;
            validate_type_chains(&provider.types)?;
            validate_items(&provider.hir.items, &checks)?;
            if let Some(entry) = &provider.hir.entry {
                validate_block(entry, &checks)?;
            }
            for annotation in &provider.hir.entry_annotations {
                validate_annotation(annotation, &checks)?;
            }
            if let Some(name) = provider.hir.entry_args_name {
                checks.check_symbol(name)?;
            }
            for ty in provider.types.types() {
                validate_type(ty, &checks)?;
            }
            validate_indices(&provider.types, &checks)?;
            if let Some(def_id) = provider.conversation_constructor {
                checks.check_def(def_id)?;
                if !provider
                    .types
                    .types()
                    .iter()
                    .any(|ty| matches!(ty, radix_types::Type::Struct(def) if *def == def_id))
                {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "conversation_constructor_not_carrier",
                        anchor: def_id.0,
                    });
                }
            }
            validate_resolver(&provider.resolver, &checks)?;
            validate_generic_calls(&provider.resolved_generic_calls, &checks)?;
            crate::conversion_policy::validate(
                &provider.hir,
                &provider.conversion_policy_verdicts,
            )?;
            validate_tensor_edge_policy_ids(&provider.tensor_edge_policies, &checks)?;
            validate_shape_obligation_table(&provider.shape_obligations, &checks)?;
            for entry in &provider.radix_lanes {
                checks.check_def(entry.def_id)?;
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
            validate_kernel_eligibility(&provider.hir, &provider.kernel_eligibility, &checks)?;
            validate_local_constant_facts(&provider.hir, &provider.local_constant_facts)?;
            validate_nested_providers(&provider.nested)?;
        }
        Ok(())
    }

    /// Validate the identities and dependency edges of each carried template closure.
    fn validate_local_constant_facts(
        hir: &radix_hir::HirModule,
        facts: &[crate::artifact::LocalConstantFactWire],
    ) -> Result<(), HirArtifactError> {
        use radix_hir::visit::HirVisitor;
        use radix_hir::{HirExpression, HirExpressionKind, HirItemKind, HirTypeParamConstraint};
        use radix_types::DefId;
        if facts.is_empty() {
            return Ok(());
        }
        let malformed = |detail: String| HirArtifactError::MalformedSnapshot {
            kind: "local constant facts",
            detail,
        };
        #[derive(Default)]
        struct Reads(FxHashSet<DefId>);
        impl HirVisitor for Reads {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if let HirExpressionKind::Path(def) = expr.kind {
                    self.0.insert(def);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        #[derive(Default)]
        struct Initialized(FxHashMap<DefId, FxHashSet<DefId>>);
        impl HirVisitor for Initialized {
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                if let Some(init) = &local.init
                    && local.ty.is_some()
                {
                    let mut reads = Reads::default();
                    reads.visit_expr(init);
                    self.0.insert(local.def_id, reads.0);
                }
                radix_hir::visit::walk_local(self, local);
            }
        }
        let owners: FxHashSet<_> = facts.iter().map(|fact| fact.owner).collect();
        let mut initialized = FxHashMap::default();
        for item in &hir.items {
            if owners.contains(&item.def_id)
                && let HirItemKind::Function(function) = &item.kind
                && function.type_params.iter().any(|param| {
                    matches!(
                        param.constraint,
                        HirTypeParamConstraint::Signed
                            | HirTypeParamConstraint::Unsigned
                            | HirTypeParamConstraint::Float
                    )
                })
            {
                let mut locals = Initialized::default();
                locals.visit_function(function);
                initialized.insert(item.def_id, locals.0);
            }
        }
        let mut marked = FxHashMap::default();
        for fact in facts {
            if marked.insert(fact.local, fact.owner).is_some() {
                return Err(malformed(format!(
                    "duplicate local DefId({})",
                    fact.local.0
                )));
            }
            if !initialized
                .get(&fact.owner)
                .is_some_and(|locals| locals.contains_key(&fact.local))
            {
                return Err(malformed(format!(
                    "local DefId({}) is not an initialized local of template DefId({})",
                    fact.local.0, fact.owner.0,
                )));
            }
        }
        for fact in facts {
            let reads = &initialized[&fact.owner][&fact.local];
            let mut listed = FxHashSet::default();
            for dependency in &fact.dependencies {
                if marked.get(dependency) != Some(&fact.owner) {
                    return Err(malformed(format!(
                        "dependency DefId({}) is not a marked local of owner DefId({})",
                        dependency.0, fact.owner.0,
                    )));
                }
                if !reads.contains(dependency) || !listed.insert(*dependency) {
                    return Err(malformed(format!(
                        "spurious or duplicate dependency of local DefId({})",
                        fact.local.0
                    )));
                }
            }
            if reads
                .iter()
                .any(|def| marked.get(def) == Some(&fact.owner) && !listed.contains(def))
            {
                return Err(malformed(format!(
                    "missing dependency of local DefId({})",
                    fact.local.0
                )));
            }
        }
        Ok(())
    }

    /// Check the serialized resolver subset, not resolution or namespace lookup.
    ///
    /// Imported nominal exports supply registry identities; conversion rows merely
    /// reference existing functions. `fn_def_id == None` adds no function-reference
    /// check; both source and destination types are still checked. Qualified-name
    /// strings are not re-resolved, and list order/duplicate keys are not checked.
    /// Namespace-export binding keys are checked, but their member-symbol lists
    /// and the ambiguous-imported-nominal name list are not inspected.
    /// Unserialized resolver state is rebuilt by the module driver.
    fn validate_resolver(
        resolver: &crate::artifact::ResolverSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for (sym, _) in &resolver.namespace_exports {
            checks.check_symbol(*sym)?;
        }
        for (sym, iface) in &resolver.file_interfaces {
            checks.check_symbol(*sym)?;
            validate_file_interface_snapshot(iface, checks)?;
        }
        for sym in &resolver.used_namespaces {
            checks.check_symbol(*sym)?;
        }
        for (def_id, _) in &resolver.selective_shader_contract_roles {
            checks.check_def(*def_id)?;
        }
        for (def_id, sym) in &resolver.module_bindings {
            checks.check_def(*def_id)?;
            checks.check_symbol(*sym)?;
        }
        for ((_, sym), ty) in &resolver.imported_nominal_types {
            checks.check_symbol(*sym)?;
            checks.check_type(*ty)?;
        }
        for row in &resolver.conversion_rows {
            if let Some(fn_def_id) = row.fn_def_id {
                checks.check_def(fn_def_id)?;
            }
            checks.check_type(row.source)?;
            checks.check_type(row.destination)?;
        }

        Ok(())
    }

    /// Check immediate extent-expression edges and runtime source identities.
    ///
    /// Positional parameter/argument sources contain no checked arena references.
    /// Binding/expression sources use sparse membership; field paths use symbols.
    /// `Literal`, `Infer`, and `Unspecified` add no references and are accepted;
    /// this is not a requirement that every extent be solved before transport.
    /// No extent arithmetic, axis-range, or index-graph acyclicity is proved here.
    fn validate_indices(
        types: &radix_types::TypeTableSnapshot,
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for index in types.indices() {
            match index {
                radix_types::IndexExpr::Tuple(children) => {
                    for child in children {
                        checks.check_index(*child)?;
                    }
                }
                radix_types::IndexExpr::Param(symbol) => checks.check_symbol(*symbol)?,
                radix_types::IndexExpr::Affine { base, .. }
                | radix_types::IndexExpr::Scale { base, .. } => checks.check_index(*base)?,
                radix_types::IndexExpr::Add { lhs, rhs }
                | radix_types::IndexExpr::Subtract { lhs, rhs } => {
                    checks.check_index(*lhs)?;
                    checks.check_index(*rhs)?;
                }
                radix_types::IndexExpr::Divide { numerator, .. } => {
                    checks.check_index(*numerator)?;
                }
                radix_types::IndexExpr::Runtime(source) => match source {
                    radix_types::RuntimeExtentId::ScalarBinding(binding)
                    | radix_types::RuntimeExtentId::TensorBindingElementAxis { binding, .. }
                    | radix_types::RuntimeExtentId::TensorBindingAxis { binding, .. } => {
                        checks.check_def(*binding)?;
                    }
                    radix_types::RuntimeExtentId::TensorFieldAxis {
                        binding, fields, ..
                    } => {
                        checks.check_def(*binding)?;
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::FunctionParameterFieldAxis { fields, .. }
                    | radix_types::RuntimeExtentId::CallArgumentFieldAxis { fields, .. } => {
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::ExpressionFieldAxis {
                        expression,
                        fields,
                        ..
                    } => {
                        checks.check_hir(radix_hir::HirId(*expression))?;
                        for field in fields {
                            checks.check_symbol(*field)?;
                        }
                    }
                    radix_types::RuntimeExtentId::ScalarExpression { expression }
                    | radix_types::RuntimeExtentId::ExpressionAxis { expression, .. } => {
                        checks.check_hir(radix_hir::HirId(*expression))?;
                    }
                    radix_types::RuntimeExtentId::ScalarParameter { .. }
                    | radix_types::RuntimeExtentId::CallArgumentAxis { .. }
                    | radix_types::RuntimeExtentId::CallArgumentElementAxis { .. }
                    | radix_types::RuntimeExtentId::FunctionParameterElementAxis { .. }
                    | radix_types::RuntimeExtentId::FunctionParameterAxis { .. } => {}
                },
                radix_types::IndexExpr::Literal(_)
                | radix_types::IndexExpr::LengthRange { .. }
                | radix_types::IndexExpr::Infer(_)
                | radix_types::IndexExpr::Unspecified => {}
            }
        }

        Ok(())
    }

    /// Check generic binding names, kind-tagged type/size witnesses, and the
    /// recorded call identity.
    ///
    /// A row's `call_id` must name a node of this artifact's HIR tree, so a row
    /// cannot point at a call site the decoded unit does not contain. A row
    /// without an id (written before ids were recorded) is skipped rather than
    /// refused. The optional callee identity, call span, binding order, and
    /// duplicate rows are not checked here; empty bindings need no arena data.
    fn validate_generic_calls(
        calls: &[radix_types::ResolvedGenericCall],
        checks: &IntegrityChecks<'_>,
    ) -> Result<(), HirArtifactError> {
        for row in calls {
            if let Some(call_id) = row.call_id {
                checks.check_hir(call_id)?;
            }
            for binding in &row.bindings {
                checks.check_symbol(binding.name)?;
                match binding.witness {
                    radix_types::GenericWitness::Type(ty) => checks.check_type(ty)?,
                    radix_types::GenericWitness::Size(xi) => checks.check_index(xi)?,
                    radix_types::GenericWitness::Policy(
                        radix_types::GenericPolicyArg::Policy(sym)
                        | radix_types::GenericPolicyArg::Param(sym),
                    ) => checks.check_symbol(sym)?,
                    // An unsolved `via _` hole must never reach a serialized call.
                    radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Infer(
                        _,
                    )) => {
                        return Err(HirArtifactError::MalformedSnapshot {
                            kind: "generic calls",
                            detail: "unsolved policy hole in generic call witness".to_owned(),
                        });
                    }
                }
            }
        }

        Ok(())
    }

    // Collect identities before checking uses: declarations need not precede
    // references in serialized order.
    let mut def_registry = collect_def_registry(artifact);
    register_assoc_size_paths(&artifact.types, &mut def_registry, &artifact.interner)?;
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
        types: artifact.types.types(),
        def_registry: &def_registry,
        variant_registry: &variant_registry,
        hir_registry: &hir_registry,
        type_count,
        interner_len,
        index_count: artifact.types.indices().len(),
        external_defs,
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
    for (def_id, fact) in &artifact.function_facts.entries {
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
/// There is exactly one witness for every nonempty-prelude `Reduction` and none for an empty
/// prelude. A witness owner must name a reduction that occurs once; each listed statement must
/// be that reduction's prelude `Local`, occur once, and appear in stored order. Only ids named by
/// a witness are required to be unique, so unrelated duplicate ids elsewhere are not rejected.
/// Nonempty preludes must carry an authored binder, a term body, a distinct raw-element binder,
/// initialized local statements, and a final local that defines the authored binder.
fn validate_reduction_preludes(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use radix_hir::visit::HirVisitor;

    let mut inventory = ReductionWitnessInventory::default();
    inventory.visit_program(&artifact.hir);
    for hook in &presentation.test_hooks {
        inventory.visit_block(&hook.body);
    }

    let invalid =
        |issue: &'static str, anchor: u32| HirArtifactError::InvalidPresentation { issue, anchor };
    let mut witnessed = FxHashSet::default();
    for witness in &presentation.reduction_preludes {
        checks.check_hir(witness.reduction)?;
        let mut occurrences = inventory.reductions_named(witness.reduction);
        let Some(facts) = occurrences.next() else {
            return Err(invalid(
                "reduction_prelude_witness_owner_not_reduction",
                witness.reduction.0,
            ));
        };
        // A repeated owner id is ambiguous even when every occurrence has a nonempty prelude.
        if occurrences.next().is_some() {
            return Err(invalid(
                "reduction_prelude_witness_owner_collision",
                witness.reduction.0,
            ));
        }
        if facts.prelude.is_empty() {
            return Err(invalid(
                "reduction_prelude_witness_empty_prelude",
                witness.reduction.0,
            ));
        }
        if !witnessed.insert(witness.reduction) {
            return Err(invalid(
                "duplicate_reduction_prelude_witness",
                witness.reduction.0,
            ));
        }
        if inventory.occurrences.get(&witness.reduction).copied() != Some(1) {
            return Err(invalid(
                "reduction_prelude_witness_owner_collision",
                witness.reduction.0,
            ));
        }
        let expected: Vec<_> = facts.prelude.iter().map(|stmt| stmt.id).collect();
        let mut locals = FxHashSet::default();
        for id in &witness.locals {
            checks.check_hir(*id)?;
            if !locals.insert(*id) {
                return Err(invalid("duplicate_reduction_prelude_local", id.0));
            }
            if inventory.occurrences.get(id).copied() != Some(1) {
                return Err(invalid("reduction_prelude_local_collision", id.0));
            }
        }
        if witness.locals != expected {
            return Err(invalid(
                "reduction_prelude_witness_mismatch",
                witness.reduction.0,
            ));
        }
    }

    for (reduction, facts) in &inventory.reductions {
        if facts.prelude.is_empty() {
            continue;
        }
        if !witnessed.contains(reduction) {
            return Err(invalid("missing_reduction_prelude_witness", reduction.0));
        }
        if facts.binding.is_none() || !facts.has_body {
            return Err(invalid("reduction_prelude_requires_term", reduction.0));
        }
        let mut authored_binders = Vec::with_capacity(1 + facts.lockstep.len());
        if let Some(primary) = facts.binding {
            authored_binders.push(primary);
        }
        authored_binders.extend(facts.lockstep.iter().map(|(def_id, _)| *def_id));

        let mut converted_slots = Vec::new();
        if let (Some(primary), Some(raw)) = (facts.binding, facts.raw_binding) {
            converted_slots.push((primary, raw));
        }
        for &(extra_def, extra_raw) in &facts.lockstep {
            if let Some(raw) = extra_raw {
                converted_slots.push((extra_def, raw));
            }
        }
        if converted_slots.is_empty() {
            return Err(invalid(
                "reduction_prelude_requires_raw_binding",
                reduction.0,
            ));
        }
        let mut seen_raws = FxHashSet::default();
        for &(_, raw) in &converted_slots {
            if authored_binders.contains(&raw) || !seen_raws.insert(raw) {
                return Err(invalid(
                    "reduction_prelude_raw_binding_aliases_authored",
                    reduction.0,
                ));
            }
        }
        let mut next_slot = 0usize;
        for stmt in &facts.prelude {
            let Some((def_id, initialized)) = stmt.local else {
                return Err(invalid(
                    "reduction_prelude_requires_local_statement",
                    stmt.id.0,
                ));
            };
            if !initialized {
                return Err(invalid(
                    "reduction_prelude_requires_initialized_local",
                    stmt.id.0,
                ));
            }
            checks.check_def(def_id)?;
            let is_converted = converted_slots
                .iter()
                .any(|&(authored, _)| authored == def_id);
            if authored_binders.contains(&def_id) && !is_converted {
                return Err(invalid(
                    "reduction_prelude_requires_raw_binding",
                    reduction.0,
                ));
            }
            if next_slot < converted_slots.len() && converted_slots[next_slot].0 == def_id {
                next_slot += 1;
            }
        }
        let final_def = facts
            .prelude
            .last()
            .and_then(|stmt| stmt.local)
            .map(|(id, _)| id);
        let expected_final = converted_slots.last().map(|(id, _)| *id);
        if next_slot != converted_slots.len() || final_def != expected_final {
            return Err(invalid(
                "reduction_prelude_requires_authored_final_binder",
                reduction.0,
            ));
        }
    }

    Ok(())
}

/// Validate loop-head conversion witnesses against their owning loop body.
fn validate_converted_binders(
    artifact: &HirArtifact,
    presentation: &radix_hir::HirPresentation,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use radix_hir::visit::HirVisitor;
    use radix_hir::{HirExpressionKind as E, HirStatementKind as S};

    if presentation.loops.converted_binders.is_empty() {
        return Ok(());
    }

    enum StatementKind {
        Other,
        Local,
        Conversion,
    }
    #[derive(Default)]
    struct Inventory {
        loops: Vec<(
            radix_hir::HirId,
            Vec<radix_types::DefId>,
            Vec<(radix_hir::HirId, StatementKind)>,
        )>,
    }
    impl HirVisitor for Inventory {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            let facts = match &expr.kind {
                E::For { binding, body, .. } => Some((vec![*binding], body)),
                E::ForLockstep { bindings, body, .. } | E::ForRange { bindings, body, .. } => {
                    Some((bindings.iter().map(|(id, _)| *id).collect(), body))
                }
                _ => None,
            };
            if let Some((binders, body)) = facts {
                let statements = body
                    .statements
                    .iter()
                    .map(|stmt| {
                        let kind = match &stmt.kind {
                            S::Local(local)
                                if matches!(
                                    local.init.as_ref().map(|init| &init.kind),
                                    Some(E::Conversion { .. })
                                ) =>
                            {
                                StatementKind::Conversion
                            }
                            S::Local(_) => StatementKind::Local,
                            _ => StatementKind::Other,
                        };
                        (stmt.id, kind)
                    })
                    .collect();
                self.loops.push((expr.id, binders, statements));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut inventory = Inventory::default();
    inventory.visit_program(&artifact.hir);
    for hook in &presentation.test_hooks {
        inventory.visit_block(&hook.body);
    }
    let invalid = |issue, anchor| HirArtifactError::InvalidPresentation { issue, anchor };
    let mut seen = FxHashSet::default();
    for record in &presentation.loops.converted_binders {
        checks
            .check_hir(record.expr)
            .map_err(|_| invalid("converted_binder_missing_owner", record.expr.0))?;
        checks
            .check_hir(record.local_stmt)
            .map_err(|_| invalid("converted_binder_missing_local", record.local_stmt.0))?;
        checks
            .check_def(record.binder)
            .map_err(|_| invalid("converted_binder_missing_def", record.binder.0))?;
        if !seen.insert((record.expr, record.binder)) {
            return Err(invalid("duplicate_converted_binder", record.expr.0));
        }
        let mut owners = inventory
            .loops
            .iter()
            .filter(|(id, _, _)| *id == record.expr);
        let Some((_, binders, statements)) = owners.next() else {
            return Err(invalid("converted_binder_owner_not_loop", record.expr.0));
        };
        if owners.next().is_some() {
            return Err(invalid("converted_binder_owner_collision", record.expr.0));
        }
        if !binders.contains(&record.binder) {
            return Err(invalid("converted_binder_not_head", record.binder.0));
        }
        let mut matching = statements.iter().filter(|(id, _)| *id == record.local_stmt);
        let Some((_, kind)) = matching.next() else {
            return Err(invalid(
                "converted_binder_local_not_in_body",
                record.local_stmt.0,
            ));
        };
        if matching.next().is_some() {
            return Err(invalid(
                "converted_binder_local_collision",
                record.local_stmt.0,
            ));
        }
        match kind {
            StatementKind::Other => {
                return Err(invalid(
                    "converted_binder_statement_not_local",
                    record.local_stmt.0,
                ));
            }
            StatementKind::Local => {
                return Err(invalid(
                    "converted_binder_local_not_conversion",
                    record.local_stmt.0,
                ));
            }
            StatementKind::Conversion => {}
        }
    }
    Ok(())
}

/// Check attachment ownership, comment symbols, and optional entry/region anchors.
///
/// `owner_ids` must come from the already uniqueness-checked owner inventory.
/// Owners may have no attachment; attachments may not share or invent an owner.
/// Empty leading-trivia lists are legal. This checks ownership and symbol bounds,
/// not trivia ordering, source-span containment, or the anchor's owner kind.
fn validate_presentation_attachments(
    presentation: &radix_hir::HirPresentation,
    owner_ids: &FxHashSet<u32>,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    // Prevent reconstruction from overwriting one owner's trivia with another
    // attachment; comment text must still resolve in the same interner.
    let mut attached_anchors: FxHashSet<u32> = FxHashSet::default();
    for attachment in &presentation.trivia.attachments {
        if !owner_ids.contains(&attachment.anchor.0) {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: attachment.anchor.0,
                arena_size: owner_ids.len(),
            });
        }
        if !attached_anchors.insert(attachment.anchor.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_attachment_owner",
                anchor: attachment.anchor.0,
            });
        }
        for trivia in &attachment.leading {
            if let radix_hir::HirTrivia::CommentLine { text, .. } = trivia {
                checks.check_symbol(*text)?;
            }
        }
    }

    // The entry-start anchor, when present, must name a registered owner.
    if let Some(anchor) = presentation.trivia.entry.start_anchor()
        && !owner_ids.contains(&anchor.0)
    {
        return Err(HirArtifactError::DanglingIndex {
            kind: "HirSourceAnchorId",
            index: anchor.0,
            arena_size: owner_ids.len(),
        });
    }

    // Region text shares the artifact interner; its optional anchor shares
    // the presentation owner namespace rather than the semantic ID namespace.
    if let Some(region) = presentation.trivia.region.as_ref() {
        checks.check_symbol(region.name)?;
        for line in &region.doc {
            checks.check_symbol(*line)?;
        }
        if let Some(anchor) = region.anchor.as_ref()
            && !owner_ids.contains(&anchor.0)
        {
            return Err(HirArtifactError::DanglingIndex {
                kind: "HirSourceAnchorId",
                index: anchor.0,
                arena_size: owner_ids.len(),
            });
        }
    }

    Ok(())
}

/// Check uniqueness and owner consistency of block/program end anchors.
///
/// Ends without trivia need no owner record. Owner uniqueness is checked by the
/// caller; this helper checks collisions and the end-kind relationships below.
/// `BlockEnd` owners need membership in the combined block/program end set, while
/// `ProgramEnd` owners must match the program end exactly. Matching these records
/// to the HIR blocks' own `end` fields or to source spans is not checked here.
fn validate_presentation_structural_ends(
    presentation: &radix_hir::HirPresentation,
) -> Result<(), HirArtifactError> {
    // Lowering allocates all anchors from one arena; only ends with trivia
    // are registered as owners.
    let mut end_ids: FxHashSet<u32> = FxHashSet::default();
    for end in &presentation.trivia.block_ends {
        if !end_ids.insert(end.id.0) {
            return Err(HirArtifactError::InvalidPresentation {
                issue: "duplicate_block_end_anchor",
                anchor: end.id.0,
            });
        }
    }
    if !end_ids.insert(presentation.trivia.program_end.id.0) {
        return Err(HirArtifactError::InvalidPresentation {
            issue: "program_end_collides_with_block_end",
            anchor: presentation.trivia.program_end.id.0,
        });
    }
    for owner in &presentation.trivia.owners {
        match owner.kind {
            radix_hir::HirTriviaOwnerKind::BlockEnd => {
                if !end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "block_end_owner_without_end",
                        anchor: owner.id.0,
                    });
                }
            }
            radix_hir::HirTriviaOwnerKind::ProgramEnd => {
                if owner.id != presentation.trivia.program_end.id {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "program_end_owner_mismatch",
                        anchor: owner.id.0,
                    });
                }
            }
            radix_hir::HirTriviaOwnerKind::Item
            | radix_hir::HirTriviaOwnerKind::Statement
            | radix_hir::HirTriviaOwnerKind::Member
            | radix_hir::HirTriviaOwnerKind::UnionSharedField { .. }
            | radix_hir::HirTriviaOwnerKind::Entry
            | radix_hir::HirTriviaOwnerKind::Region
            | radix_hir::HirTriviaOwnerKind::Continuation => {
                if end_ids.contains(&owner.id.0) {
                    return Err(HirArtifactError::InvalidPresentation {
                        issue: "end_anchor_reused_as_owner",
                        anchor: owner.id.0,
                    });
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[path = "validate_test.rs"]
mod tests;

/// Check completeness and internal consistency of the root unit's eligibility report.
///
/// Each function item, struct method, and required interface method needs exactly
/// one keyed row. Extra rows are accepted if their IDs pass ordinary membership;
/// no entry-body row is required. This check does not run for carried providers,
/// whose persisted subset has no eligibility report.
///
/// `Proven` rows have no reasons. `Conditional` rows have a nonempty list containing
/// only `Generic` reasons; every other nonproven row also needs a reason. Both
/// proven and conditional rows may depend only on proven rows, and neither may
/// belong to a recursive dependency component or have a self-edge. Other statuses
/// can retain recursive or unresolved dependencies as explicit nonproof facts.
///
/// A dependency with no report row needs a matching `UnresolvedDependency` reason;
/// that target is intentionally not required to be a registered definition. Such
/// reasons must name actual dependency edges. `Dependency` reasons use ordinary
/// definition membership, and legality reasons need a nonempty diagnostic code.
/// The report's body analysis, dependency completeness, and diagnostic contents
/// are not verified here. Any inconsistency detected below returns
/// `HirArtifactError::MalformedSnapshot`; definition membership failures propagate
/// `HirArtifactError::DanglingIndex`. The artifact is never changed.
fn validate_kernel_eligibility(
    hir: &radix_hir::HirModule,
    eligibility: &crate::artifact::KernelEligibilityWire,
    checks: &IntegrityChecks<'_>,
) -> Result<(), HirArtifactError> {
    use crate::artifact::{EligibilityReasonWire as R, EligibilityStatusWire as S};
    let malformed = |detail: String| HirArtifactError::MalformedSnapshot {
        kind: "kernel eligibility",
        detail,
    };
    // Build the complete row map before checking dependencies: serialized order
    // is not a call-graph ordering, and forward edges must remain valid.
    let mut rows = FxHashMap::default();
    for (id, row) in &eligibility.functions {
        checks.check_def_with_kinds(
            *id,
            &[ExternalDefKind::Function, ExternalDefKind::Method],
            "kernel eligibility function",
        )?;
        if rows.insert(*id, row).is_some() {
            return Err(malformed(format!("duplicate callable DefId({})", id.0)));
        }
    }
    // Required interface signatures are callable identities even without a body.
    // The report must retain their nonproof state rather than treating absence as success.
    let mut required = Vec::new();
    for item in &hir.items {
        match &item.kind {
            radix_hir::HirItemKind::Function(_) => required.push(item.def_id),
            radix_hir::HirItemKind::Struct(strukt) => {
                required.extend(strukt.methods.iter().map(|method| method.def_id));
            }
            radix_hir::HirItemKind::Interface(interface) => {
                required.extend(interface.methods.iter().map(|method| method.def_id));
            }
            _ => {}
        }
    }
    for id in required {
        if !rows.contains_key(&id) {
            return Err(malformed(format!("missing callable DefId({})", id.0)));
        }
    }
    for (id, row) in &eligibility.functions {
        if row.status == S::Proven && !row.reasons.is_empty() {
            return Err(malformed(format!(
                "proven callable DefId({}) has missing proofs",
                id.0
            )));
        }
        if row.status == S::Conditional
            && (row.reasons.is_empty()
                || !row
                    .reasons
                    .iter()
                    .all(|reason| matches!(reason, R::Generic)))
        {
            return Err(malformed(format!(
                "conditional callable DefId({}) has no generic condition",
                id.0
            )));
        }
        if row.status != S::Proven && row.reasons.is_empty() {
            return Err(malformed(format!(
                "nonproven callable DefId({}) has no reason",
                id.0
            )));
        }
        // Conditional means only generic work remains; it cannot hide a missing
        // callee proof. Rejected/unproven rows may keep unresolved targets explicitly.
        for dependency in &row.dependencies {
            if !rows.contains_key(dependency) && !row.reasons.iter().any(|reason| matches!(reason, R::UnresolvedDependency(target) if target == dependency)) {
                return Err(malformed(format!("call edge DefId({}) has no proof or unresolved reason", dependency.0)));
            }
            if matches!(row.status, S::Proven | S::Conditional)
                && !rows
                    .get(dependency)
                    .is_some_and(|callee| callee.status == S::Proven)
            {
                return Err(malformed(format!(
                    "proven callable DefId({}) has unproven dependency",
                    id.0
                )));
            }
        }
        for reason in &row.reasons {
            match reason {
                R::Dependency(target) => {
                    checks.check_def_with_kinds(
                        *target,
                        &[ExternalDefKind::Function, ExternalDefKind::Method],
                        "kernel eligibility dependency",
                    )?;
                }
                R::UnresolvedDependency(target) if !row.dependencies.contains(target) => {
                    return Err(malformed(format!(
                        "unresolved DefId({}) is not a call edge",
                        target.0
                    )));
                }
                R::Legality(error) if error.code.is_empty() => {
                    return Err(malformed(
                        "legality reason has no diagnostic code".to_owned(),
                    ));
                }
                _ => {}
            }
        }
    }
    // Status/reason checks alone could accept a cycle of mutually proven rows.
    // SCCs expose mutual recursion; singleton components still need a self-edge
    // check. Missing-row successors are graph leaves, not newly established proofs.
    let nodes = rows.keys().copied().collect();
    let edges: FxHashMap<_, _> = rows
        .iter()
        .map(|(id, row)| (*id, row.dependencies.clone()))
        .collect();
    let components = radix_types::type_graph::strongly_connected_components(&nodes, &edges);
    let mut sizes = FxHashMap::<usize, usize>::default();
    for component in components.values() {
        *sizes.entry(*component).or_default() += 1;
    }
    for (id, row) in rows {
        let recursive = sizes[&components[&id]] > 1 || row.dependencies.contains(&id);
        if matches!(row.status, S::Proven | S::Conditional) && recursive {
            return Err(malformed(format!(
                "proven callable DefId({}) has recursive dependency",
                id.0
            )));
        }
    }
    Ok(())
}
