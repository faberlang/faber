//! Target-neutral definition references and import-binding facts collected from HIR.
//!
//! `analyze_resolved_uses` borrows typed HIR, its `TypeTable`, and qualified identities from
//! the same analysis. Definition and type IDs are local to that analysis; a qualified display
//! key does not replace a use site's local binding ID. The result owns an insertion-ordered
//! record vector and local/portable lookup maps. Snapshots carry only the vector and rebuild
//! those maps on load. Import members are recorded first as declarations, not local references.
//!
//! This is a reference inventory, not a complete call graph, liveness analysis, or validator.
//! Expression records can repeat, while type-arena expansion is deduplicated module-wide:
//! a type reference's owner is the first declaration or body to reach that type. Method calls
//! expose expression children but no resolved method identity. Tuple children, explicit call
//! type arguments, and some declaration metadata are not traversed; coverage details belong
//! to `analyze_resolved_uses` and its visitor rather than being implied by a nonempty index.
//!
//! Missing optional types are skipped and absent qualified rows select local keys, without
//! diagnostics. Out-of-range type IDs panic through `TypeTable::get`; definition IDs are not
//! validated. Inputs are not mutated, no symbols are resolved through an interner, and no
//! files or processes are used. Qualified keys are copied, not checked for uniqueness.
//!
//! `analyzed_application::AnalyzedApplication::build` carries the index into its snapshot.
//! `def_id_closure` and emission consumers compare the recorded locals with definitions an
//! emitter can name; they must not equate an absent record with proof of no dependency.
//! Rewriting HIR or remapping definitions/types requires rebuilding or coherently remapping
//! the records and lookup maps: the index is not a live view of HIR.

use crate::qualified_identity::QualifiedIdentityTable;
use crate::{Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_pattern};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirItemKind, HirLocal, HirModule, HirParam, HirPattern,
};
use serde::{Deserialize, Serialize};

/// Lookup identity for a definition reference or an import declaration.
///
/// Analysis uses a portable key whenever the qualified-identity table has a row for the
/// definition, otherwise a local key. A portable key can still have an associated local
/// binding in [`ResolvedUse::local`]; it is not a replacement for that binding's identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedUseKey {
    /// Definition in the analyzed module's ID namespace, with no qualified identity available.
    Local(DefId),
    /// Exact `QualifiedIdentity::display_key` string, independent of a local import alias.
    ///
    /// Lookup uses string equality; this module does not parse, normalize, or validate the key.
    /// Display keys omit declaration kind and do not escape separators, so equal keys need
    /// not mean structurally equal qualified identities.
    Portable(String),
}

/// Why a reference was recorded, rather than an exclusive classification of a source site.
///
/// A direct path call contributes both `Call` and `Path` records. Consumers counting
/// dependencies should deduplicate identities instead of treating record count as site count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedUseKind {
    /// Resolved expression path or enum/union variant pattern, including a direct call's callee.
    Path,
    /// Direct path callee or registered function selected by a conversion route.
    ///
    /// Calls through other expression shapes do not get a callee identity from this analysis.
    Call,
    /// Method-call identity category retained in snapshots; the current analyzer never emits it.
    MethodCall,
    /// Nominal type or alias reached through type traversal, or an explicit struct constructor.
    ///
    /// Type traversal is deduplicated by `TypeId` module-wide; explicit constructors can
    /// add further records for the same definition.
    TypeRef,
    /// One member in `HirImport::items`, even if never referenced by an expression or type.
    ///
    /// Namespace bindings outside that member list do not produce a separate record here.
    /// Direct analysis leaves `local` unset so declaring an import does not mark it used.
    ImportBinding,
}

/// One reference or import-declaration fact retained in analyzed-HIR snapshots.
///
/// Records carry no source span or HIR node ID and are not unique source-site identities.
/// The key can be portable while `local` still names the importing module's binding, allowing
/// emitters to match imported paths to HIR without resolving names again. Deserialization
/// alone does not validate that the key, local binding, kind, and enclosing owner agree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedUse {
    /// Definition or qualified display key used for identity-based lookup.
    pub key: ResolvedUseKey,
    /// Reason this record exists; several kinds can describe the same source expression.
    pub kind: ResolvedUseKind,
    /// Traversal owner in the analyzed module's definition namespace, not necessarily a function.
    ///
    /// Functions and struct methods use their own IDs, including for signatures and defaults.
    /// Struct fields, enum variants, interface signatures, aliases, and schema columns use
    /// the enclosing item's ID. Closures inherit the current owner. Import declarations,
    /// constants, and module entry use `None`. A deduplicated type record retains only the
    /// owner that first reached that `TypeId`, not every owner that mentions the type.
    pub enclosing: Option<DefId>,
    /// Local binding referenced by the site, even when `key` is portable.
    ///
    /// Direct analysis sets this for references but leaves it `None` for `ImportBinding`
    /// records, which are declaration facts rather than evidence of use. A restored portable
    /// record with `None` has no local association; a non-binding local key can supply the
    /// fallback association when [`ResolvedUseIndex::from_snapshot`] rebuilds the lookup maps.
    pub local: Option<DefId>,
}

/// Owned reference records and derived lookup maps for one analyzed module.
///
/// The default is empty. Records retain insertion order and duplicates, not a sorted source
/// order; each lookup follows the same relative order as [`Self::uses`]. Index positions
/// always refer into that vector because construction and insertion build both together.
/// No public mutation can invalidate the maps. IDs must still be interpreted with the
/// original module or remapped together with its HIR when composing modules. Derived equality
/// compares stored vectors and lookup maps, not unordered dependency sets: traversal order and
/// duplicate records matter even if `locals_used()` would return the same set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolvedUseIndex {
    /// Canonical stored records; snapshots copy this vector, not the lookup maps.
    uses: Vec<ResolvedUse>,
    /// Local binding to record positions; direct analysis excludes import declarations.
    by_local: FxHashMap<DefId, Vec<usize>>,
    /// Exact display key to record positions, including portable import declarations.
    by_portable: FxHashMap<String, Vec<usize>>,
}

impl ResolvedUseIndex {
    /// Borrow all records in insertion order, including declarations and duplicates.
    ///
    /// An empty slice means no records were collected or restored, not proof that HIR was valid.
    #[must_use]
    pub fn uses(&self) -> &[ResolvedUse] {
        &self.uses
    }

    /// Borrow records associated with a local definition, in insertion order.
    ///
    /// The ID must belong to this module. Both local-keyed and portable-keyed references
    /// can match; import declarations from direct analysis do not. An unknown ID yields
    /// an empty iterator rather than an error. Absence is relative to the collector's traversal
    /// coverage; it is not a proof that the HIR never mentions the definition.
    pub fn uses_of_local(&self, def_id: DefId) -> impl Iterator<Item = &ResolvedUse> {
        self.by_local
            .get(&def_id)
            .into_iter()
            .flat_map(|idxs| idxs.iter().map(|&i| &self.uses[i]))
    }

    /// Borrow records with this exact qualified display key, in insertion order.
    ///
    /// Includes `ImportBinding` records, so a nonempty result does not prove an import is
    /// referenced. Local-only keys are not searched; an absent string yields no records.
    pub fn uses_of_portable(&self, key: &str) -> impl Iterator<Item = &ResolvedUse> {
        self.by_portable
            .get(key)
            .into_iter()
            .flat_map(|idxs| idxs.iter().map(|&i| &self.uses[i]))
    }

    /// Collect the local lookup's distinct definition IDs into a new, unordered set.
    ///
    /// For direct analysis these are references, not import declarations. Portable-keyed
    /// references still contribute their local binding, allowing emitters to match HIR imports.
    /// An empty local lookup yields an empty set. Restored data must follow the same
    /// non-binding association convention to retain this meaning.
    #[must_use]
    pub fn locals_used(&self) -> FxHashSet<DefId> {
        self.by_local.keys().copied().collect()
    }

    /// Count stored records, including import declarations and repeated identities.
    ///
    /// This is neither the number of unique definitions nor the number of source sites.
    #[must_use]
    pub fn len(&self) -> usize {
        self.uses.len()
    }

    /// Whether the stored record vector is empty, regardless of semantic validity or coverage.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.uses.is_empty()
    }

    /// Take ownership of snapshot records and rebuild both lookup maps without validation.
    ///
    /// Order and duplicates are preserved; an empty vector produces an empty index. Every
    /// portable key enters the portable lookup. For local lookup, an explicit `local` wins;
    /// otherwise a non-binding `Local` key supplies the definition. This fallback supports
    /// local-keyed snapshots that did not carry the separate association field.
    ///
    /// Callers must supply coherent IDs/keys and leave import declarations' `local` unset.
    /// An explicit `local` is indexed even on an `ImportBinding` record; no kind/identity
    /// consistency check or remapping occurs. The records themselves are stored unchanged,
    /// so a fallback lookup association does not fill the record's `local` field.
    #[must_use]
    pub fn from_snapshot(uses: Vec<ResolvedUse>) -> Self {
        let mut by_local: FxHashMap<DefId, Vec<usize>> = FxHashMap::default();
        let mut by_portable: FxHashMap<String, Vec<usize>> = FxHashMap::default();

        for (idx, use_site) in uses.iter().enumerate() {
            if let ResolvedUseKey::Portable(key) = &use_site.key {
                by_portable.entry(key.clone()).or_default().push(idx);
            }
            // The explicit association is authoritative, even for a declaration in a malformed
            // snapshot. Kind filtering applies only to the fallback for older local-key records;
            // loading builds indexes but deliberately does not validate snapshot semantics.
            let local = use_site.local.or(match &use_site.key {
                ResolvedUseKey::Local(def) if use_site.kind != ResolvedUseKind::ImportBinding => {
                    Some(*def)
                }
                _ => None,
            });
            if let Some(def) = local {
                by_local.entry(def).or_default().push(idx);
            }
        }

        Self {
            uses,
            by_local,
            by_portable,
        }
    }

    /// Clone the record vector for serialization, preserving its order and duplicates.
    ///
    /// Derived lookup maps are omitted and rebuilt by [`Self::from_snapshot`]. This performs
    /// no I/O and does not make local definition IDs portable or validate their namespace.
    #[must_use]
    pub fn to_snapshot(&self) -> Vec<ResolvedUse> {
        self.uses.clone()
    }

    /// Append a declaration record with no local-use association, even for a local key.
    fn push(&mut self, use_site: ResolvedUse) {
        self.push_with_local(None, use_site);
    }

    /// Append a reference with its local binding independently of the key's portability.
    fn push_local(&mut self, local_def: DefId, use_site: ResolvedUse) {
        self.push_with_local(Some(local_def), use_site);
    }

    /// Append one record and index its position, overwriting the carried local association.
    ///
    /// Centralizing the stamp keeps snapshot reconstruction equivalent to live collection;
    /// the optional argument is authoritative rather than inferred from the identity key.
    fn push_with_local(&mut self, local_def: Option<DefId>, use_site: ResolvedUse) {
        let idx = self.uses.len();
        // `push` only receives `ImportBinding` uses and `push_local` always
        // supplies a `DefId`, so the caller's value is authoritative: a
        // binding site is never itself a local use.
        if let Some(def) = local_def {
            self.by_local.entry(def).or_default().push(idx);
        }
        if let ResolvedUseKey::Portable(key) = &use_site.key {
            self.by_portable.entry(key.clone()).or_default().push(idx);
        }
        let mut use_site = use_site;
        use_site.local = local_def;
        self.uses.push(use_site);
    }
}

/// Build reference and import-declaration facts from typed HIR and qualified identities.
///
/// `hir`, `types`, and `qualified` must share one analysis's ID namespaces. The type table
/// must contain every referenced `TypeId`; missing qualified rows instead select local keys.
/// Imports are recorded first, then item signatures, defaults, initializers, bodies, and
/// module entry are traversed. Unset optional type fields are skipped without diagnostics,
/// so a result does not certify that typechecking ran or that every dependency was found.
/// The generic HIR walker visits executable children, not arbitrary type metadata. Explicit
/// call/method type arguments, pattern type-test targets, generic bounds, enum common-field
/// declarations, and raw annotation payloads are not independently inventoried. A type named
/// only there is not guaranteed a record, though another visited occurrence can expose it.
///
/// Direct path calls record both `Call` and `Path`; registered conversion functions record
/// `Call`. Method identities are not resolved here. Nominal and alias types are followed
/// through the supported type constructors, but tuple types are currently leaves. Each
/// `TypeId` is expanded only once module-wide, so `enclosing` is not an exhaustive per-owner
/// dependency relation. Records have traversal order, not canonical or source-position order.
/// Inputs are borrowed without mutation; the returned index owns all its records and keys.
/// Traversal includes bodies regardless of reachability and does not follow calls into other
/// declarations. This is a syntactic/semantic reference inventory, not a liveness analysis.
///
/// # Panics
///
/// Panics if a visited `TypeId`, including a recursively reached child, is outside `types`.
/// Definition IDs and qualified keys are not checked for validity or namespace agreement.
#[must_use]
pub fn analyze_resolved_uses(
    hir: &HirModule,
    types: &TypeTable,
    qualified: &QualifiedIdentityTable,
) -> ResolvedUseIndex {
    let mut index = ResolvedUseIndex::default();

    // Keep declarations visible for portable lookup without inserting them into the local
    // reference set: merely importing a member must not count as using its binding.
    for item in &hir.items {
        if let HirItemKind::Import(import) = &item.kind {
            for import_item in &import.items {
                let key = match qualified.get(import_item.def_id) {
                    Some(identity) => ResolvedUseKey::Portable(identity.display_key()),
                    None => ResolvedUseKey::Local(import_item.def_id),
                };
                index.push(ResolvedUse {
                    key,
                    kind: ResolvedUseKind::ImportBinding,
                    enclosing: None,
                    local: None,
                });
            }
        }
    }

    let mut visitor = UseVisitor {
        index: &mut index,
        enclosing: None,
        qualified,
        types,
        visited_types: FxHashSet::default(),
    };

    // Item-specific traversal supplies type references the generic HIR walker cannot see.
    // Keep each signature/default and its body under the same owner; constants and entry
    // deliberately have no enclosing declaration in this index.
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => {
                visitor.enclosing = Some(item.def_id);
                visitor.record_function_signature(func);
                if let Some(body) = &func.body {
                    visitor.visit_block(body);
                }
            }
            HirItemKind::Struct(strukt) => {
                visitor.enclosing = Some(item.def_id);
                for field in &strukt.fields {
                    visitor.record_type(field.ty);
                    if let Some(init) = &field.init {
                        visitor.visit_expr(init);
                    }
                }
                for method in &strukt.methods {
                    visitor.enclosing = Some(method.def_id);
                    visitor.record_function_signature(&method.func);
                    if let Some(body) = &method.func.body {
                        visitor.visit_block(body);
                    }
                }
            }
            HirItemKind::Enum(enum_item) => {
                // Common-field declarations are not inventoried here. A use found in a variant
                // cannot be taken as exhaustive dependency coverage for the enclosing enum.
                visitor.enclosing = Some(item.def_id);
                for variant in &enum_item.variants {
                    for field in &variant.fields {
                        visitor.record_type(field.ty);
                    }
                }
            }
            HirItemKind::Interface(interface) => {
                visitor.enclosing = Some(item.def_id);
                for method in &interface.methods {
                    for param in &method.params {
                        visitor.visit_param(param);
                    }
                    if let Some(ret) = method.ret_ty {
                        visitor.record_type(ret);
                    }
                    if let Some(err) = method.err_ty {
                        visitor.record_type(err);
                    }
                }
            }
            HirItemKind::TypeAlias(alias) => {
                visitor.enclosing = Some(item.def_id);
                visitor.record_type(alias.ty);
            }
            HirItemKind::Schema(schema) => {
                visitor.enclosing = Some(item.def_id);
                for column in &schema.columns {
                    visitor.record_type(column.ty);
                }
            }
            HirItemKind::Constant(konst) => {
                visitor.enclosing = None;
                if let Some(ty) = konst.ty {
                    visitor.record_type(ty);
                }
                visitor.visit_expr(&konst.value);
            }
            HirItemKind::Space(space) => {
                for tp in &space.type_params {
                    if let Some(crate::SemanticGenericParamDefault::Type(ty)) = tp.default {
                        visitor.record_type(ty);
                    }
                    if let radix_hir::HirTypeParamConstraint::OneOf(members) = &tp.constraint {
                        for ty in members {
                            visitor.record_type(*ty);
                        }
                    }
                    if let radix_hir::HirTypeParamConstraint::Implements(contracts) = &tp.constraint
                    {
                        for contract in contracts {
                            for arg in &contract.args {
                                visitor.record_type(*arg);
                            }
                        }
                    }
                }
                for axis in &space.axes {
                    visitor.record_type(axis.ty);
                    visitor.visit_expr(&axis.domain);
                }
                for constraint in &space.constraints {
                    visitor.visit_expr(&constraint.predicate);
                }
                for method in &space.methods {
                    visitor.record_type(method.ret_ty);
                    visitor.visit_expr(&method.body);
                }
                if let Some(derived) = &space.derived {
                    visitor.visit_space_expr(derived);
                }
            }
            HirItemKind::Import(_) => {}
        }
    }

    if let Some(entry) = &hir.entry {
        visitor.enclosing = None;
        visitor.visit_block(entry);
    }

    index
}

/// Traverse HIR children and separately expand type-arena edges using one shared type-visit set.
///
/// The two traversals have different multiplicity: every expression occurrence is visited,
/// but a shared `TypeId` expands under only its first owner. Resetting the set per function
/// would change both record counts and the meaning of `enclosing` in stored snapshots.
struct UseVisitor<'a> {
    /// Output accumulator; all insertion paths keep its lookup maps synchronized.
    index: &'a mut ResolvedUseIndex,
    /// Current item or method; nested closures inherit this context.
    enclosing: Option<DefId>,
    /// Definition-to-portable-key mapping from the same analyzed module.
    qualified: &'a QualifiedIdentityTable,
    /// Arena owning every type handle encountered in HIR or another type.
    types: &'a TypeTable,
    /// Module-wide expansion guard, not reset when `enclosing` changes.
    visited_types: FxHashSet<TypeId>,
}

impl UseVisitor<'_> {
    /// Prefer the qualified display key while retaining the local binding for emitter lookup.
    ///
    /// No existence check occurs here: HIR resolution is responsible for definition validity.
    fn record_local(&mut self, def_id: DefId, kind: ResolvedUseKind) {
        let key = match self.qualified.get(def_id) {
            Some(identity) => ResolvedUseKey::Portable(identity.display_key()),
            None => ResolvedUseKey::Local(def_id),
        };
        self.index.push_local(
            def_id,
            ResolvedUse {
                key,
                kind,
                enclosing: self.enclosing,
                // `push_with_local` stamps the local def; a portable key
                // still names this unit-local binding.
                local: None,
            },
        );
    }

    /// Include ordinary and CLI parameters, their defaults, and normal/alternate result types.
    ///
    /// Bodyless declarations still have dependencies through these signature types.
    fn record_function_signature(&mut self, function: &radix_hir::HirFunction) {
        for param in &function.params {
            self.visit_param(param);
        }
        if let Some(cli_args) = &function.cli_args {
            self.visit_param(cli_args);
        }
        if let Some(ret) = function.ret_ty {
            self.record_type(ret);
        }
        if let Some(err) = function.err_ty {
            self.record_type(err);
        }
    }

    /// Expand supported type children once and record nominal and alias definition references.
    ///
    /// Primitive, tuple, parameter, inference, marker, and error forms terminate this traversal;
    /// size/index arguments do not contribute definition references here. The visit set also
    /// bounds recursive type-arena cycles; it does not diagnose them or validate their legality.
    fn record_type(&mut self, ty: TypeId) {
        // Mark before recursion to bound shared/cyclic arena traversal. This also means that
        // repeated mentions in another function do not add a new owner-specific type record.
        if !self.visited_types.insert(ty) {
            return;
        }

        // Own the child handles before recursive calls borrow the visitor mutably. Nominal
        // declarations are recorded by ID, not expanded through their declaration bodies.
        let children = match self.types.get(ty).clone() {
            Type::Struct(def_id)
            | Type::Enum(def_id)
            | Type::Interface(def_id)
            | Type::Space(def_id) => {
                self.record_local(def_id, ResolvedUseKind::TypeRef);
                Vec::new()
            }
            Type::Point(space) | Type::Field { domain: space, .. } => {
                fn collect_space_defs(
                    space: &radix_types::SpaceRef,
                    collector: &mut UseVisitor<'_>,
                    children: &mut Vec<TypeId>,
                ) {
                    match space {
                        radix_types::SpaceRef::Named(def_id) => {
                            collector.record_local(*def_id, ResolvedUseKind::TypeRef);
                        }
                        radix_types::SpaceRef::Specialize { base, args } => {
                            collect_space_defs(base, collector, children);
                            for arg in args {
                                if let radix_types::AppliedArg::Type(id) = arg {
                                    children.push(*id);
                                }
                            }
                        }
                        radix_types::SpaceRef::Refine { base, .. } | radix_types::SpaceRef::Apply { base, .. } => {
                            collect_space_defs(base, collector, children);
                        }
                        radix_types::SpaceRef::Mapping { domain: left, codomain: right } | radix_types::SpaceRef::Binder { domain: left, body: right, .. } | radix_types::SpaceRef::Binary { left, right, .. } | radix_types::SpaceRef::Relation { left, right } => {
                            collect_space_defs(left, collector, children);
                            collect_space_defs(right, collector, children);
                        }
                    }
                }
                let mut children = Vec::new();
                collect_space_defs(&space, self, &mut children);
                if let Type::Field { element, .. } = self.types.get(ty) { children.push(*element); }
                children
            }
            Type::Alias(def_id, inner) => {
                self.record_local(def_id, ResolvedUseKind::TypeRef);
                vec![inner]
            }
            Type::Array(inner)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Atomic(inner)
            | Type::Complex(inner)
            | Type::Range(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner) => vec![inner],
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::Heap { element, .. } => vec![element],
            Type::PromiseFailable(success, alternate) | Type::AsyncCursor(success, alternate) => {
                vec![success, alternate]
            }
            Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => {
                vec![inner]
            }
            Type::Map(key, value) | Type::Ledger(key, value) => vec![key, value],
            Type::Record(fields) => fields.into_values().collect(),
            Type::Func(sig) => {
                let mut children = sig
                    .params
                    .into_iter()
                    .map(|param| param.ty)
                    .collect::<Vec<_>>();
                children.push(sig.ret);
                if let Some(err) = sig.err {
                    children.push(err);
                }
                children
            }
            Type::Applied(base, args) => {
                let mut children = vec![base];
                children.extend(args.into_iter().filter_map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => Some(id),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                }));
                children
            }
            Type::Union(members) | Type::Intersection(members) => members,
            Type::Primitive(_)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::SizedInstant(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Pages { .. }
            | Type::TensorEdgePolicy(_)
            // Tuple elements are not expanded by this match. This is a coverage limitation
            // of the inventory, not evidence that tuple elements cannot name types.
            | Type::Tuple(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Rational
            | Type::Error => Vec::new(),
        };

        for child in children {
            self.record_type(child);
        }
    }
}

impl HirVisitor for UseVisitor<'_> {
    /// Parameters contribute type-arena edges as well as dependencies in default expressions.
    fn visit_param(&mut self, param: &HirParam) {
        self.record_type(param.ty);
        if let Some(default) = &param.default {
            self.visit_expr(default);
        }
    }

    /// Add the local's optional type edge; the HIR walker handles bindings and initializers only.
    fn visit_local(&mut self, local: &HirLocal) {
        if let Some(ty) = local.ty {
            self.record_type(ty);
        }
        walk_local(self, local);
    }

    /// Collect attached types and explicit semantic operands before walking expression children.
    ///
    /// The generic walker cannot follow semantic side tables, so these hooks supplement it
    /// rather than replace recursive traversal of executable subexpressions. Explicit call
    /// type arguments are metadata ignored by `walk_expr`, so they do not gain type records
    /// merely because this hook continues walking the call.
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let Some(ty) = expr.ty {
            self.record_type(ty);
        }
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.record_local(*def_id, ResolvedUseKind::Path);
                walk_expr(self, expr);
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if let HirExpressionKind::Path(def_id) = &callee.kind {
                    self.record_local(*def_id, ResolvedUseKind::Call);
                }
                // Keep walking the callee: a direct call is both an invocation and a path
                // dependency, and nested arguments may introduce unrelated references.
                walk_expr(self, expr);
            }
            HirExpressionKind::MethodCall(_, _, _, _, _) => {
                // This expression carries no resolved method DefId. Do not infer one from
                // its name; receiver and argument dependencies are still discoverable.
                walk_expr(self, expr);
            }
            HirExpressionKind::Struct(def_id, fields) => {
                self.record_local(*def_id, ResolvedUseKind::TypeRef);
                for (_, field_expr) in fields {
                    self.visit_expr(field_expr);
                }
            }
            HirExpressionKind::Ascribe { target, .. } => {
                self.record_type(*target);
                walk_expr(self, expr);
            }
            HirExpressionKind::Conversion { target, route, .. } => {
                let radix_hir::HirConversionTarget::Type(target) = target;
                self.record_type(*target);
                // A registered conversion function is a real call dependency even though
                // the source expression is not an ordinary Call node.
                if let Some(radix_hir::HirConversionRoute::Function { def_id, .. }) = route {
                    self.record_local(*def_id, ResolvedUseKind::Call);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::TypeCheck {
                expr: source, ty, ..
            } => {
                self.record_type(*ty);
                self.visit_expr(source);
            }
            _ => walk_expr(self, expr),
        }
    }

    /// Treat resolved variant patterns as path dependencies, then visit nested patterns.
    ///
    /// Binding patterns introduce definitions rather than reference them; type-test targets
    /// are not recorded by this hook or the generic pattern walker.
    fn visit_pattern(&mut self, pattern: &HirPattern) {
        if let HirPattern::Variant(def_id, _) = pattern {
            // Pattern-only variants may never appear as expression paths. Retain them so
            // emitters can register their importer-local identities before rendering names.
            self.record_local(*def_id, ResolvedUseKind::Path);
        }
        walk_pattern(self, pattern);
    }
}
