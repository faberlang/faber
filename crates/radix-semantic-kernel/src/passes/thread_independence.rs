//! Read-only admission of iteration-independent `filum` bodies in typed HIR.
//!
//! This module tracks possible storage roots through aliases and views, records lane reads and
//! writes, and compares their physical affine coordinates. Each outer lane nest is proved
//! separately: shared writes need lane ownership, and reads of written storage must name a
//! recorded write coordinate or stay inside the lane-owned row that every write to the root
//! proved. Counted-loop bounds cannot read that written storage at all.
//! Sequential loops alone need no independence proof, but loops inside a lane affect its accesses.
//! This is a conservative admission check, not a general dependence solver: absent provenance,
//! unsupported effects, or exhausted budgets cannot provide evidence a shared access requires.
//!
//! `check` receives a successfully typechecked module with the type arena and interner from that
//! analysis. Definition, type, and symbol IDs remain in those analysis-local namespaces. It builds
//! private alias, helper-call, and access tables; HIR stays unchanged and no proof token or side
//! table is exported. Empty diagnostics mean only that this pass's rules found no refusal, not
//! that borrow separation, kernel legality, scheduling, or target support has been established.
//!
//! `calls.rs` owns the module-local helper index, argument/receiver substitution, bounded call-body
//! analysis, and reduction/scan helper-effect checks. `ends.rs` rejects whole-loop exits from a
//! lane; it does not refuse `iace`, because an error that escapes a lane is admitted. Escaping
//! lane errors follow the kernel fault rule instead — the lowest failing lane's first throw site
//! in program order wins, identical at every thread count, delivered at loop completion to the
//! enclosing handler or caller, or inside `fac gregatim` at the next host read or its handler;
//! writes from other lanes on a failing loop are unspecified. This pass states no part of that
//! rule; the corpus reference and behavior cases pin it for every backend.
//! This file also checks `redde filum` placement across the module, including outside lanes.
//! Typechecking, the later borrow checks, and `kernel_legality` retain their own obligations;
//! parameter-root separation here relies on the call-site rules enforced by `borrow.rs`.
//!
//! The coordinator in `crate::analyze_with_cli` runs this gate for every target only when earlier
//! diagnostics have no errors, before module-constant folding and target-sensitive HIR rewrites.
//! When helper inference is enabled, its proof-only HIR clone marks eligible helpers as kernels
//! without changing their authored roles in retained HIR. Findings are hard `TypeMismatch`
//! diagnostics, normally with issue `thread_independence_unproven` and a reason; reduction effects,
//! invalid exits, and operations whose lowering is not implemented use distinct issues. A refusal
//! prevents later error-gated phases from running. Inputs stay immutable; only temporary state and
//! a thread-local coordinate-work counter change. No files are read or written, no processes are
//! launched, and no source program is executed.

mod calls;
mod ends;
mod ownership;

#[doc(hidden)]
pub use ownership::WrittenAccesses;
use ownership::{
    FieldAccessInfo, FieldStorageUnit, FieldWriteVerdict, InterleavedContext, RowOwnership,
    classify_field_lane_write, classify_row, field_storage_unit, lane_invariant, lane_terms_only,
    read_in_certified_field, read_in_certified_row,
};

use crate::{SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
/// Share the helper-call eligibility predicate with typechecking's callable collection.
/// Its implementation and callable-posture rules live in `calls.rs`.
pub use calls::is_inlinable_kernel;
use calls::{EffectScan, Frame, Module, Receiver};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirConversionTarget, HirExpression,
    HirExpressionKind, HirFunction, HirLocal, HirModule, HirObjectKey, HirParam, HirParamMode,
    HirRangeKind, HirStatement, HirStatementKind, HirTypeParam, HirTypeParamConstraint, HirUnOp,
};
use radix_intrinsics::{IntrinsicReceiver, IntrinsicReturnKind};
use radix_lexer::{Interner, Span, Symbol};
use radix_target::Target;

use radix_diagnostics::DiagnosticId;

/// Default diagnostic ID for a lane whose independence cannot be established.
const ISSUE: DiagnosticId = DiagnosticId::LaneIndependenceUnproven;

/// One view operation, retained in construction order and undone by `mapped` at an access.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum Transform {
    /// Exchange the trailing two axes; fewer than two coordinates cannot be mapped.
    Transpose,
    /// First-axis origin and nonzero step, both constant integers.
    Slice(i128, i128),
    /// Storage identity is known, but the view's coordinate relation is not certifiable here.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub enum Root {
    Def(DefId),
    ParamField(DefId, Symbol),
}

pub(super) struct StructTensorField {
    pub(super) name: Symbol,
    pub(super) ty: TypeId,
    pub(super) mutable: bool,
}

pub(super) fn is_owned_root(owned: &FxHashSet<DefId>, root: Root) -> bool {
    matches!(root, Root::Def(def) if owned.contains(&def))
}

/// One possible backing allocation or conservative parameter-alias class.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct Storage {
    /// Module-local definition or parameter-field identity, not a runtime pointer.
    #[doc(hidden)]
    pub root: Root,
    /// Empty for direct storage; view operations preserve the root and extend this chain.
    #[doc(hidden)]
    pub transforms: Vec<Transform>,
}

/// Flow-insensitive alternatives for storage reached by an expression.
///
/// The default empty, known set is the propagation seed, not a guarantee of fresh storage.
/// Admission explicitly rejects an empty set where a concrete storage identity is required.
/// Roots are possibilities, not a chosen execution path: every alternative must satisfy the
/// relevant access rule, and an `unknown` flag cannot be canceled by finding one known root.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub struct Facts {
    /// Deduplicated possibilities; differing view transforms of the same root remain distinct.
    #[doc(hidden)]
    pub storage: Vec<Storage>,
    /// Additional untracked provenance may exist, even if `storage` is nonempty.
    #[doc(hidden)]
    pub unknown: bool,
}

impl Facts {
    /// Start a direct-storage identity for an allocation, value copy, or parameter class.
    #[doc(hidden)]
    pub fn fresh(root: Root) -> Self {
        Self {
            storage: vec![Storage {
                root,
                transforms: Vec::new(),
            }],
            unknown: false,
        }
    }

    /// Keep no usable identity and mark that the missing provenance is not merely a seed.
    fn unknown() -> Self {
        Self {
            storage: Vec::new(),
            unknown: true,
        }
    }

    /// Monotonically union alternatives without losing an earlier unknown flag.
    fn merge(&mut self, other: Self) {
        self.merge_changed(other);
    }

    fn merge_changed(&mut self, other: Self) -> bool {
        let mut changed = other.unknown && !self.unknown;
        self.unknown |= other.unknown;
        for storage in other.storage {
            if !self.storage.contains(&storage) {
                self.storage.push(storage);
                changed = true;
            }
        }
        changed
    }
}

/// Resolve a field from each possible parent, refusing invalidated or missing roots.
fn field_facts(
    parent: Facts,
    field: Symbol,
    fields: &FxHashMap<(Root, Symbol), Facts>,
    poisoned: &FxHashSet<Root>,
) -> Facts {
    let mut result = Facts {
        unknown: parent.unknown,
        storage: Vec::new(),
    };
    for storage in parent.storage {
        if poisoned.contains(&storage.root) {
            result.unknown = true;
        } else {
            result.merge(
                fields
                    .get(&(storage.root, field))
                    .cloned()
                    .unwrap_or_else(Facts::unknown),
            );
        }
    }
    result
}

/// Translate helper-local roots into caller storage while preserving unknown
/// provenance, local roots and the order of composed view transforms.
#[doc(hidden)]
pub fn substitute_roots(facts: Facts, roots: &FxHashMap<Root, Facts>) -> Facts {
    let mut resolved = Facts {
        unknown: facts.unknown,
        storage: Vec::new(),
    };
    for storage in facts.storage {
        let Some(argument) = roots.get(&storage.root) else {
            // A helper-local root: iteration-local, owned by the loop.
            // No mapping exists because the callee minted it inside the
            // body — its storage cannot reach the caller's.
            resolved.merge(Facts {
                storage: vec![storage],
                unknown: false,
            });
            continue;
        };
        resolved.unknown |= argument.unknown;
        for base in &argument.storage {
            let mut transforms = base.transforms.clone();
            transforms.extend(storage.transforms.iter().cloned());
            resolved.merge(Facts {
                storage: vec![Storage {
                    root: base.root,
                    transforms,
                }],
                unknown: false,
            });
        }
    }
    resolved
}

/// How the parameters of the analysed function get storage roots.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamRoots {
    /// The caller-side rule of `parameter_roots`: `ref` and unmarked tensor
    /// parameters share one class root.
    Classes,
    /// A helper being analysed as inlined: eligible tensor parameters keep their
    /// own roots, which the call maps to the arguments' storage. The caller's
    /// roots carry any overlap between arguments; `own` parameters remain unproved.
    PerParam,
}

/// Flow-insensitive unions intentionally include stores after reads and every
/// branch. Rebinding cannot make an earlier alias disappear from the proof.
///
/// A call outside every `filum` body is an effect the facts must survive. Known inert helpers
/// preserve them. Other named calls without callbacks poison argument variables and the field
/// facts reachable from their roots. Closure-valued callees, callbacks, unrecognized methods, and
/// opaque operations make the whole body `uncertain`; `calls::EffectScan` owns that distinction.
/// Effects inside a `filum` body need no poison: the proof inlines or declines each one.
#[derive(Default)]
#[doc(hidden)]
pub struct Aliases {
    /// Cloned declarations supplying initializer equations and binding mutability.
    #[doc(hidden)]
    pub bindings: Vec<HirLocal>,
    /// Assignment equations as (target, source), independent of control-flow order.
    #[doc(hidden)]
    pub stores: Vec<(HirExpression, HirExpression)>,
    /// Possible storage for each bound definition; absent paths initially yield empty facts.
    #[doc(hidden)]
    pub values: FxHashMap<DefId, Facts>,
    /// Declared type of each possible storage root, used only for proofs that need physical shape.
    root_types: FxHashMap<Root, TypeId>,
    /// Field storage by backing root and field symbol, so aliases share field facts too.
    fields: FxHashMap<(Root, Symbol), Facts>,
    /// Initializers of the immutable locals of the analysed body: an affine
    /// address or a constant bound may resolve through them, because an
    /// immutable local keeps its initializer's value for its whole life.
    /// Mutable, awaited and runtime-provided bindings are excluded: their
    /// value is not their initializer.
    inits: FxHashMap<DefId, HirExpression>,
    /// The affine coordinate each immutable local's initializer resolves to,
    /// computed once per body and memoized here. A local resolves only when
    /// every binding its initializer names is value-stable (see
    /// `InitCoords`); anything else keeps the local an opaque variable.
    init_coords: FxHashMap<DefId, Coordinate>,
    /// Variables a call may rebind (the call's argument variables).
    poisoned_vars: FxHashSet<DefId>,
    /// Roots whose field facts a call may rewrite.
    poisoned_roots: FxHashSet<Root>,
    /// Numeric-constrained generic parameters of the enclosing function.
    numeric_params: FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Whole-body loss of trust: opaque effects or failure to settle the bounded equations.
    uncertain: bool,
    /// Module-level `const` definitions (immutable read-only storage).
    constants: FxHashSet<DefId>,
    /// Calls whose policy dispatch typechecking resolved to a builtin.
    builtin_edges: FxHashSet<radix_hir::HirId>,
}

/// Monotone transitive invalidation, independent of HIR and storage handles.
/// Already-invalid roots need no revisit: their outgoing edges were traversed
/// when they were first invalidated, just as in the caller's fixed-point scan.
fn invalidate_reachable<T: Copy + Eq + std::hash::Hash>(
    invalid: &mut FxHashSet<T>,
    root: T,
    successors: &impl Fn(&T) -> Vec<T>,
) {
    if invalid.insert(root) {
        for next in successors(&root) {
            invalidate_reachable(invalid, next, successors);
        }
    }
}

#[doc(hidden)]
pub fn copy_view_defs(bindings: &[HirLocal], types: &TypeTable) -> FxHashSet<DefId> {
    bindings
        .iter()
        .filter(|local| local.ty.is_some_and(|ty| types.is_copy_view(ty)))
        .map(|local| local.def_id)
        .collect()
}

/// Inputs for one alias-equation build: the analysed body plus the shared
/// analysis environment that reads it.
struct AliasInput<'a, 'm> {
    params: &'a [HirParam],
    body: &'a HirBlock,
    types: &'a TypeTable,
    interner: &'a Interner,
    mode: ParamRoots,
    scan: Option<&'a Module<'m>>,
    receiver: Option<&'a Receiver>,
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    constants: &'a FxHashSet<DefId>,
    struct_fields: Option<&'a FxHashMap<DefId, Vec<StructTensorField>>>,
    builtin_edges: &'a FxHashSet<radix_hir::HirId>,
}

impl Aliases {
    /// Build storage equations to a bounded fixed point, then resolve stable affine initializers.
    /// All inputs must share the typed body's definition/type/symbol namespaces.
    ///
    /// `scan` is `None` for a helper body: every effect in it runs inside the
    /// caller's `filum` body, where the proof inlines or declines it.
    ///
    /// `receiver` is set for an instance-method body: `ego` and each tensor
    /// field of it get roots of their own, which a call maps to the storage of
    /// the receiver expression.
    fn build(input: AliasInput<'_, '_>) -> Self {
        let mut result = Self::build_aliases(input);
        result.init_coords =
            InitCoords::resolve(&result.inits, &result.bindings, &result.poisoned_vars);
        result
    }

    /// The alias equations of the body, without the initializer-coordinate
    /// memo (which needs the settled poison sets of `Aliases::build`).
    ///
    /// First propagate aliases, then discover which facts calls invalidate, and repeat until
    /// neither changes. Poisoning can reveal another reachable field root on the next pass.
    /// Either fixed-point budget expiring makes every later provenance query unknown.
    fn build_aliases(input: AliasInput<'_, '_>) -> Self {
        let AliasInput {
            params,
            body,
            types,
            interner,
            mode,
            scan,
            receiver,
            numeric_params,
            constants,
            struct_fields,
            builtin_edges,
        } = input;
        let mut declarations = Declarations::default();
        declarations.visit_block(body);
        let locals: FxHashSet<DefId> = params
            .iter()
            .map(|param| param.def_id)
            .chain(declarations.bindings.iter().map(|local| local.def_id))
            .collect();
        let mut effects = EffectScan::new(scan, types, interner, &locals, numeric_params);
        if scan.is_some() {
            effects.visit_block(body);
        }
        let inits = declarations
            .bindings
            .iter()
            .filter(|local| !local.mutable && !local.is_await && !local.runtime_provided)
            .filter_map(|local| local.init.clone().map(|init| (local.def_id, init)))
            .collect();
        let mut root_types = params
            .iter()
            .map(|param| (Root::Def(param.def_id), param.ty))
            .collect::<FxHashMap<_, _>>();
        for local in &declarations.bindings {
            if let Some(ty) = local.ty {
                root_types.entry(Root::Def(local.def_id)).or_insert(ty);
            }
        }
        let (values, fields, field_types) = parameter_roots(params, types, mode, struct_fields);
        root_types.extend(field_types);
        let mut result = Self {
            bindings: declarations.bindings,
            stores: declarations.stores,
            values,
            root_types,
            fields,
            inits,
            numeric_params: numeric_params.clone(),
            constants: constants.clone(),
            builtin_edges: builtin_edges.clone(),
            init_coords: FxHashMap::default(),
            poisoned_vars: FxHashSet::default(),
            poisoned_roots: FxHashSet::default(),
            uncertain: false,
        };
        if let Some(receiver) = receiver {
            result
                .values
                .insert(receiver.ego, Facts::fresh(Root::Def(receiver.ego)));
            for (name, field) in &receiver.fields {
                result.fields.insert(
                    (Root::Def(receiver.ego), *name),
                    Facts::fresh(Root::Def(*field)),
                );
            }
        }
        let copy_views = copy_view_defs(&result.bindings, types);
        // Each poison round only grows the poisoned sets, so a few rounds per
        // call and binding settle it; anything longer is declined as unknown.
        let rounds = result.bindings.len() + result.stores.len() + effects.calls.len() + 2;
        for _ in 0..rounds {
            if !result.propagate(&copy_views, types, interner) {
                result.uncertain = true;
                return result;
            }
            if !result.poison(&effects.calls, types, interner) {
                result.uncertain |= effects.opaque;
                return result;
            }
        }
        result.uncertain = true;
        result
    }

    /// Acyclic propagation needs at most one round per equation. A cycle that
    /// keeps transforming views has no finite address certificate. Returns
    /// whether the facts settled.
    #[doc(hidden)]
    pub fn propagate(
        &mut self,
        copy_views: &FxHashSet<DefId>,
        types: &TypeTable,
        interner: &Interner,
    ) -> bool {
        let rounds = 2 * (self.bindings.len() + self.stores.len() + 1);
        let bindings = std::mem::take(&mut self.bindings);
        let stores = std::mem::take(&mut self.stores);
        let mut settled = false;
        for _ in 0..rounds {
            let mut changed = false;
            // Copies sever storage aliasing, but ordinary rebinding must union old and new
            // provenance: access collection later ignores statement and branch order.
            for local in &bindings {
                work::equation();
                let facts = if local.ty.is_some_and(|ty| types.is_copy_view(ty)) {
                    Facts::fresh(Root::Def(local.def_id))
                } else if let Some(init) = &local.init {
                    self.initializer(init, local.def_id, types, interner)
                } else {
                    Facts::unknown()
                };
                changed |= !self.values.contains_key(&local.def_id);
                changed |= self
                    .values
                    .entry(local.def_id)
                    .or_default()
                    .merge_changed(facts);
            }
            for (target, source) in &stores {
                work::equation();
                let facts = self.facts(source, types, interner);
                match &target.kind {
                    HirExpressionKind::Path(def) => {
                        let copied = copy_views.contains(def);
                        changed |= !self.values.contains_key(def);
                        changed |= self
                            .values
                            .entry(*def)
                            .or_default()
                            .merge_changed(if copied {
                                Facts::fresh(Root::Def(*def))
                            } else {
                                facts
                            });
                    }
                    HirExpressionKind::Field(object, field) => {
                        for storage in self.facts(object, types, interner).storage {
                            let key = (storage.root, *field);
                            changed |= !self.fields.contains_key(&key);
                            changed |= self
                                .fields
                                .entry(key)
                                .or_default()
                                .merge_changed(facts.clone());
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                settled = true;
                break;
            }
        }
        self.bindings = bindings;
        self.stores = stores;
        settled
    }

    /// Grow the poisoned sets from the arguments of the named calls. Returns
    /// whether anything new was poisoned.
    fn poison(&mut self, calls: &[HirExpression], types: &TypeTable, interner: &Interner) -> bool {
        let before = (self.poisoned_vars.len(), self.poisoned_roots.len());
        for arg in calls {
            self.poison_argument(arg, types, interner);
        }
        before != (self.poisoned_vars.len(), self.poisoned_roots.len())
    }

    /// Invalidate an argument's reachable field graph and any exposed binding it could rebind.
    /// Transparent place wrappers must not hide the variable from this invalidation.
    fn poison_argument(&mut self, arg: &HirExpression, types: &TypeTable, interner: &Interner) {
        let facts = self.facts(arg, types, interner);
        for storage in facts.storage {
            self.poison_root(storage.root);
        }
        match &arg.kind {
            HirExpressionKind::Path(def) => {
                self.poisoned_vars.insert(*def);
            }
            HirExpressionKind::Field(object, _) => self.poison_argument(object, types, interner),
            HirExpressionKind::NonNull(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Ascribe {
                source: inner,
                entries: None,
                ..
            } => self.poison_argument(inner, types, interner),
            _ => {}
        }
    }

    /// A root and every root reachable through its recorded fields.
    fn poison_root(&mut self, root: Root) {
        let fields = &self.fields;
        invalidate_reachable(&mut self.poisoned_roots, root, &|root| {
            fields
                .iter()
                .filter(|((owner, _), _)| owner == root)
                .flat_map(|(_, facts)| facts.storage.iter().map(|storage| storage.root))
                .collect()
        });
    }

    /// Recognize allocating initializers and record aggregate field aliases under the new root.
    /// Everything else inherits expression provenance; a conversion is fresh only for the exact
    /// list-to-tensor shapes whose lowering constructs a new aggregate.
    fn initializer(
        &mut self,
        expr: &HirExpression,
        root: DefId,
        types: &TypeTable,
        interner: &Interner,
    ) -> Facts {
        let root_def = root;
        let root = Root::Def(root);
        match &expr.kind {
            HirExpressionKind::Empty | HirExpressionKind::Array(_) => Facts::fresh(root),
            // Factory initialization needs its own root rather than the receiver's aliases.
            // Typed-zero construction arrives as a synthesized `crea` on a typed `Vacua`
            // receiver (`lower_construct`). `collection_method_op` in
            // `radix-mir-lower/src/lower/runtime.rs` lowers that shape to TensorCreate; the
            // direct shape predicate is needed because there is no ordinary receiver row.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if matches!(
                    radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(*name)),
                    Some(
                        radix_intrinsics::IntrinsicId::Create
                            | radix_intrinsics::IntrinsicId::Build
                    )
                ) && (is_access_intrinsic(
                    receiver,
                    *name,
                    args.len(),
                    types,
                    interner,
                    &self.numeric_params,
                ) || is_construct_call(receiver, *name, args.len(), interner)) =>
            {
                Facts::fresh(root)
            }
            // The `↦` tensor conversion mints the same fresh storage: its
            // lowering is the `TensorFromFlat` collection op shared with
            // explicit tensor construction (`lower_list_to_tensor_conversion`).
            // Fresh storage at creation is a property of the lowering, not
            // the spelling, so the fact shape mirrors the factories' above.
            // Only the flat-list sources prove: the three `lower_conversion`
            // arms that lower through a fresh tensor aggregate. A tensor
            // source converts by sharing its buffer, and a routed row or `⊥`
            // recovery can yield an aliased value: unknown decline.
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target),
                route: None,
                recovery: None,
                implicit: None,
                ..
            } if source.ty.is_some_and(|source_ty| {
                lowers_list_to_fresh_tensor(source, source_ty, *target, types)
            }) =>
            {
                Facts::fresh(root)
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery: None,
                params,
            } if params.is_empty()
                && matches!(target.kind, HirExpressionKind::Path(def) if def == root_def)
                && expr.ty.is_some_and(|target_ty| {
                    source.ty.is_some_and(|source_ty| {
                        lowers_list_to_fresh_tensor(source, source_ty, target_ty, types)
                    })
                }) =>
            {
                Facts::fresh(root)
            }
            // A kernel range bracket is an alias of its base, not fresh
            // storage. A single kept axis with literal bounds maps its
            // coordinate through `Transform::Slice`; every other slot list
            // composes a row-major address this model cannot express, so the
            // view stays unknown and a written base still needs an address
            // proof.
            HirExpressionKind::Index(object, index) if index_has_slice_range(index) => {
                let mut facts = self.facts(object, types, interner);
                let transform = bracket_slice_transform(index);
                for storage in &mut facts.storage {
                    storage.transforms.push(transform.clone());
                }
                facts
            }
            HirExpressionKind::Struct(_, fields) => {
                for (name, value) in fields {
                    let facts = self.facts(value, types, interner);
                    self.fields.entry((root, *name)).or_default().merge(facts);
                }
                Facts::fresh(root)
            }
            HirExpressionKind::Ascribe {
                entries: Some(entries),
                ..
            } => {
                for entry in entries {
                    let HirObjectKey::Ident(name) = entry.key else {
                        return Facts::unknown();
                    };
                    let Some(value) = &entry.value else {
                        return Facts::unknown();
                    };
                    let facts = self.facts(value, types, interner);
                    self.fields.entry((root, name)).or_default().merge(facts);
                }
                Facts::fresh(root)
            }
            _ => self.facts(expr, types, interner),
        }
    }

    /// Query settled provenance, preserving roots through transparent wrappers and known views.
    /// Unknown view maps may still certify reads from storage that is never written. Unrecognized
    /// expression forms, poisoned fields, or whole-body uncertainty cannot certify an address.
    fn facts(&self, expr: &HirExpression, types: &TypeTable, interner: &Interner) -> Facts {
        if self.uncertain {
            return Facts::unknown();
        }
        match &expr.kind {
            HirExpressionKind::Path(def) if self.constants.contains(def) => {
                Facts::fresh(Root::Def(*def))
            }
            HirExpressionKind::Path(def) if self.poisoned_vars.contains(def) => Facts::unknown(),
            HirExpressionKind::Path(def) => self.values.get(def).cloned().unwrap_or_default(),
            HirExpressionKind::Field(object, field) => field_facts(
                self.facts(object, types, interner),
                *field,
                &self.fields,
                &self.poisoned_roots,
            ),
            HirExpressionKind::NonNull(inner, _)
            | HirExpressionKind::Deref(inner)
            | HirExpressionKind::Ref(_, inner)
            | HirExpressionKind::Ascribe {
                source: inner,
                entries: None,
                ..
            } => self.facts(inner, types, interner),
            // Zero-copy field views (`tensor<T, [N]> ↦ field<D, T>`) share their
            // backing tensor's storage root so aliased views collide under the
            // same root (`#4458`).
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(target),
                route: None,
                recovery: None,
                implicit: None,
                ..
            } if matches!(
                types.get(types.peel_access_marker(*target).1),
                Type::Field { .. }
            ) =>
            {
                self.facts(source, types, interner)
            }
            // A range bracket names its base storage through the kept window, so a store
            // through it (`scratch[[0 ‥ 8]][[2]] ← x`) proves the same address as a direct
            // base store. A view this model cannot express stays unknown, refusing the write.
            HirExpressionKind::Index(object, index) => {
                if !index_has_slice_range(index) {
                    return Facts::unknown();
                }
                let mut facts = self.facts(object, types, interner);
                let transform = bracket_slice_transform(index);
                for storage in &mut facts.storage {
                    storage.transforms.push(transform.clone());
                }
                facts
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                if !is_access_intrinsic(
                    receiver,
                    *name,
                    args.len(),
                    types,
                    interner,
                    &self.numeric_params,
                ) {
                    return Facts::unknown();
                }
                let method = interner.resolve(*name);
                let id = if method == "__faber_glyph_transpose" {
                    Some(radix_intrinsics::IntrinsicId::Transpose)
                } else {
                    radix_intrinsics::IntrinsicId::from_canonical_key(method)
                };
                let transform = match id {
                    // A shifted, reshaped or edge-policy view reads another
                    // coordinate of its parent, so its map is unknown: it
                    // certifies a read of storage the body never writes, and
                    // nothing else.
                    Some(
                        radix_intrinsics::IntrinsicId::Shift
                        | radix_intrinsics::IntrinsicId::Reshape
                        | radix_intrinsics::IntrinsicId::Expanded,
                    ) => Transform::Unknown,
                    Some(radix_intrinsics::IntrinsicId::Edge)
                        if self.builtin_edges.contains(&expr.id) =>
                    {
                        Transform::Unknown
                    }
                    Some(radix_intrinsics::IntrinsicId::Transpose) => Transform::Transpose,
                    Some(radix_intrinsics::IntrinsicId::Slice) if args.len() >= 2 => {
                        let start = super::const_int_value(&args[0].expr);
                        let step = args
                            .get(2)
                            .map_or(Some(1), |arg| super::const_int_value(&arg.expr));
                        match (start, step) {
                            (Some(start), Some(step)) if step != 0 => Transform::Slice(start, step),
                            _ => Transform::Unknown,
                        }
                    }
                    _ => return Facts::unknown(),
                };
                let mut result = self.facts(receiver, types, interner);
                for storage in &mut result.storage {
                    storage.transforms.push(transform.clone());
                }
                result
            }
            _ => Facts::unknown(),
        }
    }
}

/// Storage roots of the tensor parameters of the function that owns the body.
///
/// The call-site borrow check (`borrow.rs`, `borrow_arg_storage`) judges
/// overlap on storage: a `mut` argument cannot name the same tensor as any
/// other argument, by name, `←` alias or view. So within the body:
/// - a `mut` parameter, and a `copy` parameter (duplicated at the call), each
///   own a root distinct from every other parameter;
/// - `ref` and unmarked parameters may name one another's tensor, so they share
///   one root class, represented by its first member. An unmarked parameter is
///   writable, which keeps a write through it checked against reads through
///   its siblings;
/// - an `own` parameter gets no root: the call site registers no borrow for a
///   non-exclusive argument passed to it, so `k(own a, mut b)` may overlap;
/// - a genus parameter with tensor fields gets a root per field via the
///   module struct-field table, so a write through it is judged at the
///   lane's own coordinate; list, map, optional, `own` and tensor-field-free
///   genus parameters get no root, and their accesses retain the
///   unknown-identity decline.
///
/// The shared class intentionally over-approximates aliasing: distinct runtime tensors passed
/// through shared or unmarked parameters still compare as one root. Independence is therefore
/// not proved merely because two parameter definitions differ. This routine assumes the later
/// Roots, shared-pair facts, and per-root element types gathered for one call's parameters.
type ParameterRootFacts = (
    FxHashMap<DefId, Facts>,
    FxHashMap<(Root, Symbol), Facts>,
    FxHashMap<Root, TypeId>,
);

/// borrow checks will reject calls violating the distinctness used for `mut` and `copy` roots.
fn parameter_roots(
    params: &[HirParam],
    types: &TypeTable,
    mode: ParamRoots,
    struct_fields: Option<&FxHashMap<DefId, Vec<StructTensorField>>>,
) -> ParameterRootFacts {
    let mut roots = FxHashMap::default();
    let mut fields = FxHashMap::default();
    let mut field_types = FxHashMap::default();
    let mut shared: Option<Root> = None;
    for param in params {
        if let Some(root) = param_root(param, types, mode, &mut shared) {
            roots.insert(param.def_id, Facts::fresh(root));
            continue;
        }
        let own = matches!(param.mode, HirParamMode::From) || types.is_own_view(param.ty);
        if own {
            continue;
        }
        let Some(struct_def) = super::kernel_legality::struct_def_from_type(param.ty, types) else {
            continue;
        };
        let Some(tensor_fields) = struct_fields.and_then(|map| map.get(&struct_def)) else {
            continue;
        };
        if tensor_fields.is_empty() {
            continue;
        }
        let param_root_id = Root::Def(param.def_id);
        roots.insert(param.def_id, Facts::fresh(param_root_id));
        let param_exclusive = matches!(param.mode, HirParamMode::Mut)
            || types.is_mut_view(param.ty)
            || types.is_copy_view(param.ty);
        for field in tensor_fields {
            let root = if mode == ParamRoots::PerParam || (param_exclusive && field.mutable) {
                Root::ParamField(param.def_id, field.name)
            } else {
                *shared.get_or_insert(Root::ParamField(param.def_id, field.name))
            };
            field_types.insert(root, field.ty);
            fields.insert((param_root_id, field.name), Facts::fresh(root));
        }
    }
    (roots, fields, field_types)
}

/// The root a tensor parameter reads and writes through, if it has one. In
/// `ParamRoots::PerParam` mode `ref` and unmarked parameters keep a root of
/// their own instead of the shared class root.
fn param_root(
    param: &HirParam,
    types: &TypeTable,
    mode: ParamRoots,
    shared: &mut Option<Root>,
) -> Option<Root> {
    let (_, inner) = types.peel_access_marker(param.ty);
    if !matches!(types.get(inner), Type::Tensor(_, _) | Type::Field { .. }) {
        return None;
    }
    let own = matches!(param.mode, HirParamMode::From) || types.is_own_view(param.ty);
    let mutable = matches!(param.mode, HirParamMode::Mut) || types.is_mut_view(param.ty);
    if types.is_copy_view(param.ty) || mutable || mode == ParamRoots::PerParam && !own {
        Some(Root::Def(param.def_id))
    } else if own {
        None
    } else {
        Some(*shared.get_or_insert(Root::Def(param.def_id)))
    }
}

/// Whether this conversion yields storage no other root names: one of the
/// `lower_conversion` arms that constructs a fresh tensor aggregate and fills
/// it through `TensorFromFlat` (the padded bounded-list snapshot, the flat
/// list, or the rectangular list literal; the same predicates the lowering
/// arm dispatches on), or a list literal whose untyped constants adopt the
/// tensor element.
///
/// The adopted literal is admitted by the typechecker's `literal_padded_shape`
/// although its element type is not the tensor's, so the strict padded
/// predicate no longer names it. Its source is a list built in place,
/// which no existing tensor can alias, so the conversion result is fresh
/// whichever lowering arm builds it.
fn lowers_list_to_fresh_tensor(
    source: &HirExpression,
    source_ty: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> bool {
    crate::lista_tensor_conversio::resolve_bounded_lista_padded_shape(source_ty, target, types)
        .is_some()
        || crate::lista_tensor_conversio::validate_lista_to_tensor_source(source_ty, target, types)
            .is_ok()
        || crate::lista_tensor_conversio::analyze_rectangular_lista_literal(source, target, types)
            .is_ok()
        || (matches!(source.kind, HirExpressionKind::Array(_))
            && crate::lista_tensor_conversio::padded_literal_facts(source_ty, target, types)
                .is_some())
}

/// Require the typed receiver and argument count to select a compiler-known intrinsic row.
/// Name spelling alone is insufficient: an identically named user method may have effects.
fn is_access_intrinsic(
    receiver: &HirExpression,
    name: Symbol,
    argc: usize,
    types: &TypeTable,
    interner: &Interner,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
) -> bool {
    let raw_name = interner.resolve(name);
    if raw_name == "__faber_glyph_imaginary" {
        return argc == 0;
    }
    let lookup_name = raw_name
        .strip_prefix("__faber_glyph_round:")
        .unwrap_or(raw_name);
    receiver.ty.is_some_and(|ty| {
        lookup_method_with_numeric_params(ty, types, lookup_name, argc, numeric_params).is_some()
    })
}

fn lookup_method_with_numeric_params(
    ty: TypeId,
    types: &TypeTable,
    lookup_name: &str,
    argc: usize,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
) -> Option<&'static radix_intrinsics::MethodIntrinsic> {
    let (_, peeled) = types.peel_access_marker(ty);
    if let Type::Param(sym) = types.get(peeled)
        && let Some(&kind) = numeric_params.get(sym)
    {
        let proxy = match kind {
            radix_syntax::NumericParamKind::Float => Type::Primitive(crate::Primitive::Float),
            radix_syntax::NumericParamKind::Signed | radix_syntax::NumericParamKind::Unsigned => {
                Type::Primitive(crate::Primitive::Int)
            }
            radix_syntax::NumericParamKind::Bits | radix_syntax::NumericParamKind::Word => {
                Type::Bits(radix_types::BitsWidth::B64)
            }
            radix_syntax::NumericParamKind::Page => Type::Pages {
                count: radix_types::IndexId(0),
            },
            radix_syntax::NumericParamKind::Decimal => {
                Type::SizedNumeric(crate::Primitive::Int, radix_types::NumericWidth::D64)
            }
        };
        return radix_intrinsics::lookup_method_for_type(&proxy, lookup_name, argc);
    }
    radix_intrinsics::lookup_method_for_type_id(ty, types, lookup_name, argc)
}

/// The type-expression constructor synthesizes a `crea` call on a vacua
/// receiver pre-typed with the claimed type (`lower_construct`; typechecking rewrites its
/// symbol to the canonical spelling). There is no receiver registry row for this shape, so the
/// predicate recognizes `Vacua`, canonical `crea`, and two arguments directly. It deliberately
/// does not inspect the receiver type or argument contents; callers rely on prior typechecking.
pub(super) fn is_construct_call(
    receiver: &HirExpression,
    name: Symbol,
    argc: usize,
    interner: &Interner,
) -> bool {
    matches!(receiver.kind, HirExpressionKind::Empty)
        && radix_intrinsics::IntrinsicId::from_canonical_key(interner.resolve(name))
            == Some(radix_intrinsics::IntrinsicId::Create)
        && argc == 2
}

/// A value-returning method of a scalar or register-class receiver. It reads
/// its receiver and arguments and writes nothing: the in-place numeric twins
/// were desugared to stores before this pass, and none of these value methods
/// returns `vacuum`. A failable intrinsic is admitted only inside its
/// `CallDefault` handler (or for the existing rounding-glyph special case);
/// typechecking still validates the error conversion and default.
fn is_pure_value_method(
    receiver: &HirExpression,
    name: Symbol,
    argc: usize,
    types: &TypeTable,
    interner: &Interner,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    failable_intrinsic_is_handled: bool,
) -> bool {
    let raw_name = interner.resolve(name);
    if raw_name == "__faber_glyph_imaginary" {
        return argc == 0;
    }
    let is_rounding_glyph = raw_name.starts_with("__faber_glyph_round:");
    let is_power_glyph = raw_name == radix_semantic_core::passes::shared::GLYPH_POWER_MARKER;
    let lookup_name = if is_power_glyph {
        "power"
    } else {
        raw_name
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(raw_name)
    };
    receiver
        .ty
        .and_then(|ty| {
            lookup_method_with_numeric_params(ty, types, lookup_name, argc, numeric_params)
        })
        .is_some_and(|entry| {
            let is_direct_numeric_power = is_power_glyph
                && entry.receiver == IntrinsicReceiver::Numeric
                && radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name)
                    == Some(radix_intrinsics::IntrinsicId::Power);
            (!entry.failable
                || failable_intrinsic_is_handled
                || is_rounding_glyph
                || is_direct_numeric_power)
                && matches!(
                    entry.receiver,
                    IntrinsicReceiver::Numeric
                        | IntrinsicReceiver::WordBits
                        | IntrinsicReceiver::Float
                        | IntrinsicReceiver::Decimal
                        | IntrinsicReceiver::Vector
                        | IntrinsicReceiver::Matrix
                        | IntrinsicReceiver::Range
                )
                && entry.return_kind != IntrinsicReturnKind::Void
        })
}

/// Numeric-constrained generic parameters (`float F`, `signed I`, `unsigned U`, `bits B`)
/// are always scalar values, never aliasing storage aggregates.
fn numeric_type_params(
    type_params: &[HirTypeParam],
) -> FxHashMap<Symbol, radix_syntax::NumericParamKind> {
    type_params
        .iter()
        .filter_map(|param| match param.constraint {
            HirTypeParamConstraint::Float => {
                Some((param.name, radix_syntax::NumericParamKind::Float))
            }
            HirTypeParamConstraint::Signed => {
                Some((param.name, radix_syntax::NumericParamKind::Signed))
            }
            HirTypeParamConstraint::Unsigned => {
                Some((param.name, radix_syntax::NumericParamKind::Unsigned))
            }
            HirTypeParamConstraint::Bits => {
                Some((param.name, radix_syntax::NumericParamKind::Bits))
            }
            HirTypeParamConstraint::Word => {
                Some((param.name, radix_syntax::NumericParamKind::Word))
            }
            HirTypeParamConstraint::Page => {
                Some((param.name, radix_syntax::NumericParamKind::Page))
            }
            HirTypeParamConstraint::Decimal => {
                Some((param.name, radix_syntax::NumericParamKind::Decimal))
            }
            HirTypeParamConstraint::Any
            | HirTypeParamConstraint::OneOf(_)
            | HirTypeParamConstraint::Implements(_) => None,
        })
        .collect()
}

/// A type whose values can alias other storage or hide a handle to it.
fn is_aggregate(
    types: &TypeTable,
    ty: TypeId,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
) -> bool {
    let (_, ty) = types.peel_access_marker(ty);
    if let Type::Param(sym) = types.get(ty)
        && numeric_params
            .get(sym)
            .is_some_and(|kind| *kind != radix_syntax::NumericParamKind::Page)
    {
        return false;
    }
    types.binds_by_sharing(ty)
        || matches!(
            types.get(ty),
            Type::Field { .. }
                | Type::Struct(_)
                | Type::Interface(_)
                | Type::Applied(..)
                | Type::Param(_)
                | Type::Record(_)
                | Type::Tuple(_)
                | Type::Option(_)
                | Type::Union(_)
                | Type::Primitive(
                    crate::Primitive::Unknown | crate::Primitive::Value | crate::Primitive::Json
                )
        )
}

/// Vectors, matrices and by-value scalar float pairs do not alias tensors. Extracting a
/// component reads the already-produced value, so it must not invent another backing-storage read.
fn is_register_value(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        if types.binary_float_pair_member(ty).is_some() {
            return true;
        }
        let (_, ty) = types.peel_access_marker(ty);
        matches!(types.get(ty), Type::Vector(..) | Type::Matrix(..))
    })
}

/// A fixed-array (`list<T, size N>`) field of a genus value: `record.field`.
/// The array lives inline in the record, so indexing it reads the record's own
/// bytes (the record is the storage the enclosing access already recorded).
fn is_record_array_field(expr: &HirExpression, types: &TypeTable) -> bool {
    let HirExpressionKind::Field(parent, _) = &expr.kind else {
        return false;
    };
    let peeled = |ty: Option<TypeId>| ty.map(|ty| types.peel_access_marker(ty).1);
    matches!(
        peeled(expr.ty).map(|ty| types.get(ty)),
        Some(Type::BoundedArray { .. })
    ) && matches!(
        peeled(parent.ty).map(|ty| types.get(ty)),
        Some(Type::Struct(_))
    )
}

/// Collect the whole body's alias equations without selecting a branch or execution order.
/// Stores and declarations are cloned because propagation revisits them while mutating facts.
#[derive(Default)]
struct Declarations {
    /// Initializer equations, including declarations in branches and nested bodies.
    bindings: Vec<HirLocal>,
    /// Plain and conversion assignments; other mutation forms are not storage-alias equations.
    stores: Vec<(HirExpression, HirExpression)>,
}

impl HirVisitor for Declarations {
    fn visit_local(&mut self, local: &HirLocal) {
        self.bindings.push(local.clone());
        if let Some(init) = &local.init
            && let HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } = &init.kind
            && matches!(target.kind, HirExpressionKind::Path(def) if def == local.def_id)
        {
            self.visit_def(local.def_id, local.name);
            self.visit_expr(source);
            if let Some(recovery) = recovery {
                self.visit_expr(recovery);
            }
            return;
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Assign(target, source)
        | HirExpressionKind::ConversionAssign { target, source, .. } = &expr.kind
        {
            self.stores.push(((**target).clone(), (**source).clone()));
        }
        walk_expr(self, expr);
    }
}

/// One storage coordinate as an affine address `Σ coefficient · variable +
/// offset`, each variable named at most once and never with a zero
/// coefficient. A constant address names no variable.
///
/// Terms retain construction order rather than being sorted by definition. Derived equality
/// therefore recognizes identical stored forms, not every algebraically equivalent affine sum;
/// different term orders can conservatively lose an otherwise valid coordinate proof.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct Coordinate {
    /// Definition/coefficient pairs in first-contribution order, with cancellations removed.
    terms: Vec<(DefId, i128)>,
    /// Constant displacement, using checked arithmetic just like the coefficients.
    offset: i128,
}

impl Coordinate {
    /// An address independent of all definition values.
    #[doc(hidden)]
    pub fn constant(offset: i128) -> Self {
        Self {
            terms: Vec::new(),
            offset,
        }
    }

    /// A stable definition identity, initially opaque unless an initializer later resolves it.
    fn variable(def: DefId) -> Self {
        Self {
            terms: vec![(def, 1)],
            offset: 0,
        }
    }

    /// The variable the coordinate names exactly: coefficient one, no
    /// offset, no other term. The lane coordinates of a loop are exactly
    /// this shape.
    fn plain_variable(&self) -> Option<DefId> {
        match self.terms.as_slice() {
            [(def, 1)] if self.offset == 0 => Some(*def),
            _ => None,
        }
    }

    /// Whether the coordinate names `def` with any coefficient.
    fn names(&self, def: DefId) -> bool {
        self.terms.iter().any(|(variable, _)| *variable == def)
    }

    /// The coefficient of `def`, or `None` when the coordinate does not
    /// name it.
    fn coefficient(&self, def: DefId) -> Option<i128> {
        self.terms
            .iter()
            .find(|(variable, _)| *variable == def)
            .map(|(_, coefficient)| *coefficient)
    }

    /// The coordinate without the term of `def`: the residual beside a
    /// lane's own term.
    fn without(mut self, def: DefId) -> Self {
        self.terms.retain(|(variable, _)| *variable != def);
        self
    }

    /// `self + other`, one term per variable; cancelled terms fold away.
    /// Checked coefficient/offset overflow returns `None`, losing the proof rather than wrapping.
    fn plus(self, other: &Self) -> Option<Self> {
        let mut terms = self.terms;
        for (variable, coefficient) in &other.terms {
            if let Some(slot) = terms.iter_mut().find(|(v, _)| v == variable) {
                slot.1 = slot.1.checked_add(*coefficient)?;
            } else {
                terms.push((*variable, *coefficient));
            }
        }
        terms.retain(|(_, coefficient)| *coefficient != 0);
        Some(Self {
            terms,
            offset: self.offset.checked_add(other.offset)?,
        })
    }

    /// `self - other`; checked negation or addition overflow returns `None`.
    fn minus(self, other: &Self) -> Option<Self> {
        self.plus(&other.clone().scaled(-1)?)
    }

    /// `self * scale`; a zero scale is the constant zero, and checked overflow returns `None`.
    fn scaled(mut self, scale: i128) -> Option<Self> {
        for (_, coefficient) in &mut self.terms {
            *coefficient = coefficient.checked_mul(scale)?;
        }
        self.terms.retain(|(_, coefficient)| *coefficient != 0);
        self.offset = self.offset.checked_mul(scale)?;
        Some(self)
    }

    /// The value interval of the coordinate over the loop binders with
    /// proven constant ranges; `None` when a term names a variable without
    /// one, or when checked arithmetic overflows. The interval safely sums
    /// each term's extremes without assuming correlations between variables; a negative
    /// coefficient exchanges which bound contributes to the minimum and maximum.
    fn interval(&self, ranges: &[(DefId, (i128, i128))]) -> Option<(i128, i128)> {
        let mut lo = self.offset;
        let mut hi = self.offset;
        for (variable, coefficient) in &self.terms {
            let (bound_lo, bound_hi) = ranges
                .iter()
                .find(|(def, _)| def == variable)
                .map(|(_, range)| *range)?;
            let (term_lo, term_hi) = if *coefficient >= 0 {
                (
                    coefficient.checked_mul(bound_lo)?,
                    coefficient.checked_mul(bound_hi)?,
                )
            } else {
                (
                    coefficient.checked_mul(bound_hi)?,
                    coefficient.checked_mul(bound_lo)?,
                )
            };
            lo = lo.checked_add(term_lo)?;
            hi = hi.checked_add(term_hi)?;
        }
        Some((lo, hi))
    }
}

/// Resolution of an immutable local's initializer to the affine coordinate
/// the local keeps for its whole life. A local resolves only when every
/// binding its initializer names is value-stable across that life: a def no
/// store, call or rebind of the body can change — a parameter, a loop
/// binder, a module constant, or another immutable local whose own
/// initializer is value-stable. An initializer that names a mutable or
/// call-poisoned binding reads a value later stores may change, so the local
/// keeps its own opaque variable instead of the source's live identity.
///
/// Each initializer is walked once and memoized, so a chain that names a
/// local twice (`a₁ ← a₀ + a₀`, …) costs one walk per local instead of
/// doubling with the chain. A total node budget bounds the whole map:
/// when it runs out, the locals still unresolved keep the opaque-variable
/// decline, which loses proofs but proves nothing false.
struct InitCoords;

/// Total initializer nodes one body may expand across all its locals.
const INIT_COORDINATE_BUDGET: u64 = 8192;

impl InitCoords {
    /// Resolve locals in definition order for a deterministic shared-budget cutoff.
    /// Mutable and call-poisoned dependencies prevent substitution of a snapshot's live source.
    fn resolve(
        inits: &FxHashMap<DefId, HirExpression>,
        bindings: &[HirLocal],
        poisoned: &FxHashSet<DefId>,
    ) -> FxHashMap<DefId, Coordinate> {
        let mut unstable: FxHashSet<DefId> = poisoned.iter().copied().collect();
        unstable.extend(
            bindings
                .iter()
                .filter(|local| local.mutable)
                .map(|local| local.def_id),
        );
        let mut resolver = Resolver {
            inits,
            unstable,
            memo: FxHashMap::default(),
            visiting: Vec::new(),
            budget: INIT_COORDINATE_BUDGET,
        };
        // Sorted for a deterministic budget cutoff: hash-map order would
        // decide which locals keep their proofs when the budget runs out.
        let mut defs: Vec<DefId> = inits.keys().copied().collect();
        defs.sort_unstable_by_key(|def| def.0);
        for def in defs {
            resolver.of(def);
        }
        resolver.memo
    }
}

/// Memoized initializer expansion with a recursion stack for cycles and a shared node budget.
/// Failed expansions are memoized as the local's own variable, not as a constant or source alias.
struct Resolver<'a> {
    /// Immutable initializer candidates from this body's alias scope.
    inits: &'a FxHashMap<DefId, HirExpression>,
    /// Mutable or call-poisoned definitions whose live identities cannot replace snapshots.
    unstable: FxHashSet<DefId>,
    /// Successful expansions and opaque-variable fallbacks, reused at every subsequent access.
    memo: FxHashMap<DefId, Coordinate>,
    /// Current expansion chain; revisiting a definition refuses recursive substitution.
    visiting: Vec<DefId>,
    /// Remaining initializer expression visits, shared across the body rather than per local.
    budget: u64,
}

impl Resolver<'_> {
    /// The coordinate accesses through `def` name: its initializer's
    /// coordinate when that is value-stable, `def` as an opaque variable
    /// otherwise.
    fn of(&mut self, def: DefId) -> Coordinate {
        if let Some(resolved) = self.memo.get(&def) {
            return resolved.clone();
        }
        if self.visiting.contains(&def) {
            // A cycle of initializers is a malformed tree; the local keeps
            // its own opaque variable.
            return Coordinate::variable(def);
        }
        let Some(init) = self.inits.get(&def) else {
            return Coordinate::variable(def);
        };
        self.visiting.push(def);
        let resolved = self.expr(init);
        self.visiting.pop();
        let resolved = resolved.unwrap_or_else(|| Coordinate::variable(def));
        self.memo.insert(def, resolved.clone());
        resolved
    }

    /// Accept affine arithmetic and transparent numeric wrappers only. `None` means unsupported
    /// syntax, an unstable dependency, overflow, or budget exhaustion; it is not a source error.
    fn expr(&mut self, expr: &HirExpression) -> Option<Coordinate> {
        work::count(1);
        if self.budget == 0 {
            return None;
        }
        self.budget -= 1;
        if let Some(offset) = super::const_int_value(expr) {
            return Some(Coordinate::constant(offset));
        }
        match &expr.kind {
            HirExpressionKind::Path(def) => {
                if self.unstable.contains(def) {
                    // A mutable or call-poisoned source changes after the
                    // snapshot; the local is not its live alias.
                    return None;
                }
                Some(self.of(*def))
            }
            HirExpressionKind::Widen { operand, .. } => self.expr(operand),
            HirExpressionKind::Conversion {
                source,
                implicit: Some(_),
                ..
            } => self.expr(source),
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
                self.expr(lhs)?.plus(&self.expr(rhs)?)
            }
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
                self.expr(lhs)?.minus(&self.expr(rhs)?)
            }
            HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
                let lhs = self.expr(lhs)?;
                let rhs = self.expr(rhs)?;
                // A product of two variables is not affine: no coefficient.
                if lhs.terms.is_empty() {
                    rhs.scaled(lhs.offset)
                } else if rhs.terms.is_empty() {
                    lhs.scaled(rhs.offset)
                } else {
                    None
                }
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) => self.expr(operand)?.scaled(-1),
            _ => None,
        }
    }
}

/// Operation counter of the coordinate walk, so tests assert expansion work
/// as a count of visited nodes instead of a timing. The counter is thread-local, persists across
/// checks until `take`, and counts instrumented coordinate work rather than all analysis work.
pub mod work {
    use std::cell::Cell;

    thread_local! {
        static NODES: Cell<u64> = const { Cell::new(0) };
        static EQUATIONS: Cell<u64> = const { Cell::new(0) };
    }

    pub fn equation() {
        EQUATIONS.with(|counter| counter.set(counter.get() + 1));
    }

    #[doc(hidden)]
    pub fn take_equations() -> u64 {
        EQUATIONS.with(|counter| counter.replace(0))
    }

    /// Record `nodes` visited expression nodes.
    pub fn count(nodes: u64) {
        NODES.with(|counter| counter.set(counter.get() + nodes));
    }

    /// Take the recorded node count, resetting the counter.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn take() -> u64 {
        NODES.with(|counter| counter.replace(0))
    }
}

/// Interpret a scalar index as one component, or a tuple/list literal as several components.
/// Any unsupported component or list spread makes the entire coordinate vector unknown (`None`);
/// an empty literal yields a known empty vector, not a missing coordinate.
fn coordinates(aliases: &Aliases, expr: &HirExpression) -> Option<Vec<Coordinate>> {
    match &expr.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .map(|element| match element {
                HirArrayElement::Expr(expr) => coordinate(aliases, expr),
                _ => None,
            })
            .collect(),
        HirExpressionKind::Tuple(elements, _) => elements
            .iter()
            .map(|expr| coordinate(aliases, expr))
            .collect(),
        _ => Some(vec![coordinate(aliases, expr)?]),
    }
}

/// The affine address of one index expression: a constant, a variable, or a
/// sum, difference or constant product of those. An immutable local
/// resolves to the coordinate its initializer proved at alias-build time
/// (`InitCoords`): its own opaque variable when the initializer is not an
/// address or its dependencies are not value-stable. Anything else is not
/// an address the proof can name.
fn coordinate(aliases: &Aliases, expr: &HirExpression) -> Option<Coordinate> {
    coordinate_at(aliases, expr, 0)
}

/// Expand one index expression using memoized initializer coordinates and checked arithmetic.
/// Recursive descent increments depth; the `depth > 64` guard declines excessively nested
/// expressions rather than allowing an unbounded walk over a deeply nested HIR tree.
fn coordinate_at(aliases: &Aliases, expr: &HirExpression, depth: usize) -> Option<Coordinate> {
    if depth > 64 {
        return None;
    }
    work::count(1);
    if let Some(offset) = super::const_int_value(expr) {
        return Some(Coordinate::constant(offset));
    }
    match &expr.kind {
        HirExpressionKind::Path(def) => Some(
            aliases
                .init_coords
                .get(def)
                .cloned()
                .unwrap_or_else(|| Coordinate::variable(*def)),
        ),
        HirExpressionKind::Widen { operand, .. } => coordinate_at(aliases, operand, depth + 1),
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } => coordinate_at(aliases, source, depth + 1),
        HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
            coordinate_at(aliases, lhs, depth + 1)?.plus(&coordinate_at(aliases, rhs, depth + 1)?)
        }
        HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
            coordinate_at(aliases, lhs, depth + 1)?.minus(&coordinate_at(aliases, rhs, depth + 1)?)
        }
        HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) => {
            let lhs = coordinate_at(aliases, lhs, depth + 1)?;
            let rhs = coordinate_at(aliases, rhs, depth + 1)?;
            // A product of two variables is not affine: no coefficient.
            if lhs.terms.is_empty() {
                rhs.scaled(lhs.offset)
            } else if rhs.terms.is_empty() {
                lhs.scaled(rhs.offset)
            } else {
                None
            }
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            coordinate_at(aliases, operand, depth + 1)?.scaled(-1)
        }
        _ => None,
    }
}

/// A constant integer through immutable locals: the shared folding of
/// `super::const_int_value` plus resolution of a path to an immutable
/// local's constant initializer. This uses `inits`, not `init_coords`: it does not apply the
/// memoized coordinate resolver's unstable-dependency, cycle, or node-budget checks. It expects
/// well-formed initializer chains and returns `None` for unrecognized expression shapes.
fn const_int_through(aliases: &Aliases, expr: &HirExpression) -> Option<i128> {
    if let Some(value) = super::const_int_value(expr) {
        return Some(value);
    }
    match &expr.kind {
        HirExpressionKind::Path(def) => aliases
            .inits
            .get(def)
            .and_then(|init| const_int_through(aliases, init)),
        HirExpressionKind::Widen { operand, .. } => const_int_through(aliases, operand),
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } => const_int_through(aliases, source),
        _ => None,
    }
}

/// The proven value range `[lo, hi]` (inclusive) of an immutable counted-loop
/// binder, when both bounds and the step are constants through immutable
/// locals and the step is positive. The loop yields `lo, lo + step, ..` up to
/// its end (excluded or included), so every value lies in that interval. A
/// mutable binder may be reassigned inside the body, and a negative step or a
/// non-constant bound proves nothing. Empty intervals and checked overflow also return `None`.
/// The upper bound need not be yielded when the step exceeds one; this interval is an
/// over-approximation used only to keep a flattened-row residual within its pitch.
fn counted_range(
    aliases: &Aliases,
    binding: DefId,
    mutable: bool,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
) -> Option<(DefId, (i128, i128))> {
    if mutable {
        return None;
    }
    let lo = const_int_through(aliases, start)?;
    let end = const_int_through(aliases, end)?;
    let step = step.map_or(Some(1), |step| const_int_through(aliases, step))?;
    if step < 1 {
        return None;
    }
    let hi = match kind {
        // The last yielded value is below an excluded end.
        HirRangeKind::Exclusive => end.checked_sub(1)?,
        HirRangeKind::Inclusive => end,
    };
    if lo > hi {
        return None;
    }
    Some((binding, (lo, hi)))
}

fn static_two_axis_extents(ty: TypeId, types: &TypeTable) -> Option<(i128, i128)> {
    let dims = tensor_shape_dims(ty, types)?;
    let [d0, d1] = dims.as_slice() else {
        return None;
    };
    let e0 = match types.get_index(*d0) {
        radix_types::IndexExpr::Literal(n) => i128::from(*n),
        _ => return None,
    };
    let e1 = match types.get_index(*d1) {
        radix_types::IndexExpr::Literal(n) => i128::from(*n),
        _ => return None,
    };
    (e0 >= 1 && e1 >= 1).then_some((e0, e1))
}

fn int_type_bounds(ty: TypeId, types: &TypeTable) -> Option<(i128, i128)> {
    use radix_types::numeric_range::ExactRange;
    use radix_types::{NumericWidth, Primitive};
    match types.get(ty) {
        Type::Alias(_, target) => int_type_bounds(*target, types),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            ExactRange::from_width(NumericWidth::I64)?.to_int_range()
        }
        Type::Primitive(Primitive::Unsigned) => {
            ExactRange::from_width(NumericWidth::U64)?.to_int_range()
        }
        Type::SizedNumeric(_, width) => ExactRange::from_width(*width)?.to_int_range(),
        _ => None,
    }
}

/// Propagate a counted-loop range across a value-preserving head conversion
/// local (such as `for exclusive 4 let w ↦ i32`).
fn range_conversion_binder(
    body: &HirBlock,
    source_binder: DefId,
    (lo, hi): (i128, i128),
    types: &TypeTable,
) -> Option<DefId> {
    let HirStatementKind::Local(local) = &body.statements.first()?.kind else {
        return None;
    };
    if local.mutable || local.is_await || local.runtime_provided {
        return None;
    }
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        recovery: None,
        ..
    } = &local.init.as_ref()?.kind
    else {
        return None;
    };
    if !matches!(source.kind, HirExpressionKind::Path(def) if def == source_binder) {
        return None;
    }
    let (ty_lo, ty_hi) = int_type_bounds(*target, types)?;
    (lo >= ty_lo && hi <= ty_hi).then_some(local.def_id)
}

fn tensor_shape_dims(ty: TypeId, types: &TypeTable) -> Option<Vec<radix_types::IndexId>> {
    let mut ty = types.peel_access_marker(ty).1;
    loop {
        match types.get(ty) {
            Type::Alias(_, target) => ty = *target,
            Type::Tensor(_, shape) => {
                return match types.get_index(*shape) {
                    radix_types::IndexExpr::Tuple(dims) => Some(dims.clone()),
                    _ => None,
                };
            }
            _ => return None,
        }
    }
}

/// The physical grid for a space uses axis positions, not the coordinate values.
fn lane_domain_dims(
    source: &HirExpression,
    types: &TypeTable,
) -> Option<Vec<radix_types::IndexId>> {
    if let HirExpressionKind::SpaceSpecialize { space } = &source.kind {
        let space_ref = space.to_space_ref()?;
        return Some(
            types
                .resolve_space_ref_domain_readonly(&space_ref)
                .ok()??
                .extents(),
        );
    }
    let mut ty = types.peel_access_marker(source.ty?).1;
    loop {
        match types.get(ty) {
            Type::Alias(_, target) => ty = *target,
            Type::Space(space) => return Some(types.space_domain(*space)?.extents()),
            Type::Tensor(..) => return tensor_shape_dims(ty, types),
            _ => return None,
        }
    }
}

/// The binder at each physical axis when the address is exactly a permutation of the lane's bare
/// coordinates. This shape-only fact is also recorded for legacy-accepted identity stores, so a
/// second write cannot silently use a different permutation just because that write used the
/// pre-existing exact-coordinate rule rather than the shape-checked amendment.
fn lane_coordinate_permutation(
    physical: &[Coordinate],
    composed: &[Coordinate],
) -> Option<Vec<DefId>> {
    if physical.len() != composed.len() || physical.len() < 2 {
        return None;
    }
    let binders = composed
        .iter()
        .map(Coordinate::plain_variable)
        .collect::<Option<Vec<_>>>()?;
    let mut seen = vec![false; binders.len()];
    let mut permutation = Vec::with_capacity(physical.len());
    for coordinate in physical {
        let binder = coordinate.plain_variable()?;
        let domain_axis = binders.iter().position(|candidate| *candidate == binder)?;
        if seen[domain_axis] {
            return None;
        }
        seen[domain_axis] = true;
        permutation.push(binder);
    }
    seen.into_iter().all(|axis| axis).then_some(permutation)
}

/// Whether a physical-coordinate permutation has destination axes carrying the matching
/// source-domain size terms, with the tuple length equal to the domain rank.
fn permuted_lane_store(
    permutation: &[DefId],
    composed: &[Coordinate],
    root: Root,
    source: &HirExpression,
    aliases: &Aliases,
    types: &TypeTable,
) -> bool {
    if permutation.len() != composed.len() || permutation.len() < 2 {
        return false;
    }
    let Some(domain) = lane_domain_dims(source, types) else {
        return false;
    };
    let Some(root_ty) = aliases.root_types.get(&root).copied() else {
        return false;
    };
    let Some(destination) = tensor_shape_dims(root_ty, types) else {
        return false;
    };
    if domain.len() != composed.len() || destination.len() != domain.len() {
        return false;
    }
    let Some(binders) = composed
        .iter()
        .map(Coordinate::plain_variable)
        .collect::<Option<Vec<_>>>()
    else {
        return false;
    };
    permutation.iter().enumerate().all(|(axis, binder)| {
        binders
            .iter()
            .position(|candidate| candidate == binder)
            .is_some_and(|domain_axis| types.index_equals(destination[axis], domain[domain_axis]))
    })
}

/// Whether a bracket index contains a range slot or is itself a range.
fn index_has_slice_range(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Expr(expr)
                    if matches!(expr.kind, HirExpressionKind::Range { ..})
            )
        }),
        _ => false,
    }
}

/// The view transform of a bracket slice that keeps exactly one axis with literal bounds.
///
/// The sliced coordinate `k` reads base coordinate `start + k*step`, which
/// `Transform::Slice` already models for `sectio`. A slot list with several slots, a
/// dropped coordinate or a non-literal bound composes a row-major address this model
/// does not express, so it declines to `Transform::Unknown`.
fn bracket_slice_transform(index: &HirExpression) -> Transform {
    let slot = match &index.kind {
        HirExpressionKind::Range { .. } => index,
        HirExpressionKind::Array(elements) => match elements.as_slice() {
            [HirArrayElement::Expr(slot)]
                if matches!(slot.kind, HirExpressionKind::Range { .. }) =>
            {
                slot
            }
            _ => return Transform::Unknown,
        },
        _ => return Transform::Unknown,
    };
    let HirExpressionKind::Range { start, step, .. } = &slot.kind else {
        return Transform::Unknown;
    };
    let Some(start) = super::const_int_value(start) else {
        return Transform::Unknown;
    };
    let step = match step.as_deref().map_or(Some(1), super::const_int_value) {
        Some(step) if step != 0 => step,
        _ => return Transform::Unknown,
    };
    Transform::Slice(start, step)
}

/// Convert view-local components to root-storage coordinates; `None` means an unknown transform,
/// insufficient axes, or checked arithmetic overflow. With no transforms, preserve even an empty
/// coordinate vector. Later checks use exact vector equality, not general affine equivalence.
fn mapped(storage: &Storage, mut coords: Vec<Coordinate>) -> Option<Vec<Coordinate>> {
    // A view maps local coordinates back through each parent, in reverse
    // construction order. Transpose swaps only the trailing pair of axes.
    for transform in storage.transforms.iter().rev() {
        match transform {
            Transform::Transpose if coords.len() >= 2 => {
                let n = coords.len();
                coords.swap(n - 2, n - 1);
            }
            Transform::Slice(start, step) if !coords.is_empty() => {
                coords[0] = coords[0]
                    .clone()
                    .scaled(*step)?
                    .plus(&Coordinate::constant(*start))?;
            }
            Transform::Transpose | Transform::Slice(..) | Transform::Unknown => return None,
        }
    }
    Some(coords)
}

/// One `filum` loop of a nest: its own coordinates, the defs its body owns,
/// and the storage its element fetch reads.
struct LoopCtx {
    /// Lane coordinate variables in declared axis order; empty means no named coordinates.
    coords: Vec<Coordinate>,
    /// Definitions introduced by the body and its element binding, extended for inlined helpers.
    owned: FxHashSet<DefId>,
    /// Provenance of the element source, used to compare writes against the implicit fetch.
    source: Facts,
    /// When this lane iterates over a `spatium` domain, its point binder and domain identity.
    space_binder: Option<(DefId, radix_types::SpaceRef)>,
}

/// Resolve a `SpaceRef` directly from a loop source expression (named or specialized).
fn space_ref_from_source(
    source: &HirExpression,
    types: &TypeTable,
) -> Option<radix_types::SpaceRef> {
    if let HirExpressionKind::SpaceSpecialize { space } = &source.kind {
        return space.to_space_ref();
    }
    let mut ty = types.peel_access_marker(source.ty?).1;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = types.peel_access_marker(*inner).1,
            Type::Space(def) => return Some(radix_types::SpaceRef::Named(*def)),
            _ => return None,
        }
    }
}

/// Whether `ty` refers to a `spatium` domain value (immutable metadata, not mutable storage).
fn is_space_object(ty: Option<TypeId>, types: &TypeTable) -> bool {
    let Some(ty) = ty else {
        return false;
    };
    let mut current = types.peel_access_marker(ty).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Space(_) => return true,
            _ => return false,
        }
    }
}

/// Extract static domain/layout/element metadata when `ty` is a `Type::Field`.
fn field_access_info(ty: Option<TypeId>, types: &TypeTable) -> Option<FieldAccessInfo> {
    let mut current = types.peel_access_marker(ty?).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Field {
                domain,
                element,
                layout,
            } => {
                return Some(FieldAccessInfo {
                    field_domain: domain.clone(),
                    layout: *layout,
                    element: *element,
                });
            }
            _ => return None,
        }
    }
}

/// One access snapshot; later checks must use the loop/range context at the access, not at exit.
struct Access {
    /// Source HIR node ID of the index expression, when known (used for `FieldLaneProof` keys).
    hir_id: Option<radix_hir::HirId>,
    /// Field metadata when this access indexes a `Type::Field`.
    field_info: Option<FieldAccessInfo>,
    /// Possible backing roots, already substituted through any helper-call frame.
    facts: Facts,
    /// Components in caller terms before view transforms. `None` includes a whole-storage read
    /// with no index, as well as an unsupported index or failed argument-coordinate substitution.
    coords: Option<Vec<Coordinate>>,
    /// Separates the write-discovery pass from reads checked against all discovered writes.
    write: bool,
    /// Source location for any decline; no synthetic target-code location is introduced.
    span: Span,
    /// Innermost enclosing `filum` loop (index into `BodyProof::loops`).
    owner: usize,
    /// Complete enclosing `filum` loop chain (outermost first) at the access.
    stack: Vec<usize>,
    /// Enclosing `filum` loop count; the coordinates of the whole chain,
    /// outermost first, form the one coordinate an iteration of the innermost
    /// loop owns.
    depth: usize,
    /// All enclosing lane axes, outermost first, in their declaration order.
    composed: Vec<Coordinate>,
    /// Prevents a nested coordinate-less lane loop from disappearing during composition.
    every_loop_has_coordinates: bool,
    /// Read inside a range-loop bound: a bound is evaluated once per lane
    /// and must read nothing the lanes write, at any coordinate.
    bound: bool,
    /// The counted-loop binder ranges in scope at the access: they bound the
    /// residual of a flattened lane row.
    ranges: Vec<(DefId, (i128, i128))>,
    /// Binders of enclosing sequential `for range` loops in scope at the access.
    serial_binders: Vec<DefId>,
}

/// Nested read policies: each child explicitly chooses its policy; leaving it reveals
/// the caller's policy. The empty stack is the ordinary read-tracking context.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ReadScopes(Vec<bool>);

impl ReadScopes {
    fn suppressed(&self) -> bool {
        self.0.last().copied().unwrap_or(false)
    }

    fn enter(&mut self, suppressed: bool) {
        self.0.push(suppressed);
    }

    fn exit(&mut self) {
        self.0.pop();
    }
}

/// Helper frames select callee aliases while their bodies reset read suppression.
/// Other body state remains shared with the caller; read-only alias tables and
/// numeric parameters are selected by the active frame, not copied or mutated.
#[derive(Clone, Debug)]
struct ScopeState<F> {
    frames: Vec<F>,
    reads: ReadScopes,
}

impl<F> ScopeState<F> {
    fn new() -> Self {
        Self {
            frames: Vec::new(),
            reads: ReadScopes::default(),
        }
    }

    fn current(&self) -> Option<&F> {
        self.frames.last()
    }

    fn enter_helper(&mut self, frame: F) {
        self.frames.push(frame);
        self.reads.enter(false);
    }

    fn exit_helper(&mut self) {
        self.reads.exit();
        self.frames.pop();
    }
}

/// Access collector shared by lane proofs and helper-effect checks in reduction/scan terms.
///
/// `stack` must be nonempty during access collection. Loop entries outlive their stack membership
/// because recorded accesses retain indices into `loops`. Alias tables and helper frames preserve
/// module-local identities; only call parameters are substituted, never freshly renumbered here.
struct BodyProof<'a> {
    /// Alias scope owning the outer loop; a helper frame temporarily selects its callee's scope.
    aliases: &'a Aliases,
    /// Read-only helper index, shared by all nests in this module.
    module: &'a Module<'a>,
    /// Type arena used to recognize supported storage types and intrinsic receiver families.
    types: &'a TypeTable,
    /// Interner paired with the typed HIR; no spellings are interned by the proof.
    interner: &'a Interner,
    /// Numeric-constrained type parameters (`float F`, `signed I`, `unsigned U`) of the
    /// enclosing function, which are scalar values rather than aliasing aggregates.
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Every `filum` loop met so far; `stack` is the chain around the cursor.
    loops: Vec<LoopCtx>,
    /// Indices of the enclosing lane chain, innermost last.
    stack: Vec<usize>,
    /// Proven constant value ranges of the immutable binders of counted
    /// loops around the cursor, innermost last.
    range_stack: Vec<(DefId, (i128, i128))>,
    /// Binders of active sequential `for range` loops around the cursor.
    serial_binders: Vec<DefId>,
    /// Helper calls being analysed as inlined, innermost last, and the nested
    /// read policy. The helper stack is empty in the body that owns the loop.
    /// Address receivers suppress whole-storage reads; arguments restore them.
    scope: ScopeState<Frame<'a>>,
    /// Accesses in visitation order, independent of whether an earlier statement already declined.
    accesses: Vec<Access>,
    /// Traversal refusals first, followed by write and read validation findings in `prove`.
    errors: Vec<SemanticError>,
    /// Depth of range-loop bounds around the cursor.
    bound_depth: usize,
    /// Diagnostic ID named by a decline: this pass's, or a reduction body's.
    issue: DiagnosticId,
    /// Arguments of an inlined call are not visited (a reduction body's
    /// own checks already own them).
    skip_arguments: bool,
    /// Depth of `CallDefault` bodies protecting failable intrinsic calls.
    failable_intrinsic_handler_depth: usize,
}

/// Preserve the declared axis order when turning HIR coordinate bindings into affine variables.
fn coordinates_of(defs: &[(DefId, Symbol)]) -> Vec<Coordinate> {
    defs.iter()
        .map(|(def, _)| Coordinate::variable(*def))
        .collect()
}

/// Range-lane binders are their own coordinate when no explicit `apud` axes exist.
fn lane_axes(
    coordinates: &[(DefId, Symbol)],
    binding: DefId,
    iter: &HirExpression,
) -> Vec<Coordinate> {
    let coordinates = coordinates_of(coordinates);
    if coordinates.is_empty() && matches!(&iter.kind, HirExpressionKind::Range { .. }) {
        vec![Coordinate::variable(binding)]
    } else {
        coordinates
    }
}

impl<'a> BodyProof<'a> {
    /// Create an empty proof cursor reporting declines under `issue`.
    ///
    /// Alias and helper tables must describe the same typed module and outlive
    /// the cursor. No active loop is installed: the caller must populate `loops`
    /// and `stack` before visiting accesses or inlining a helper. Frames, accesses,
    /// and errors start empty; ordinary reads and argument visits start enabled.
    fn new(
        aliases: &'a Aliases,
        module: &'a Module<'a>,
        types: &'a TypeTable,
        interner: &'a Interner,
        numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
        issue: DiagnosticId,
    ) -> Self {
        Self {
            aliases,
            module,
            types,
            interner,
            numeric_params,
            loops: Vec::new(),
            stack: Vec::new(),
            range_stack: Vec::new(),
            serial_binders: Vec::new(),
            scope: ScopeState::new(),
            accesses: Vec::new(),
            errors: Vec::new(),
            bound_depth: 0,
            issue,
            skip_arguments: false,
            failable_intrinsic_handler_depth: 0,
        }
    }
}

impl BodyProof<'_> {
    /// Scope only read suppression; all alias, loop, frame, access and diagnostic state
    /// is shared with the caller, just as it is during ordinary recursive visitation.
    fn with_read_scope(&mut self, suppressed: bool, visit: impl FnOnce(&mut Self)) {
        self.scope.reads.enter(suppressed);
        visit(self);
        self.scope.reads.exit();
    }

    /// Index of the innermost `filum` loop around the cursor; the proof only
    /// records accesses with the loop being proved on the stack.
    /// Panics if a caller violates that internal nonempty-stack invariant.
    fn current_loop(&self) -> usize {
        *self.stack.last().expect("inside a filum loop")
    }

    /// The context whose owned definitions govern a write at the cursor.
    fn owner(&self) -> &LoopCtx {
        &self.loops[self.current_loop()]
    }

    /// Freeze loop composition, counted-loop bounds, and helper-coordinate substitution now.
    /// View-to-storage mapping waits until each possible root is considered separately.
    fn push_access(
        &mut self,
        hir_id: Option<radix_hir::HirId>,
        field_info: Option<FieldAccessInfo>,
        facts: Facts,
        coords: Option<Vec<Coordinate>>,
        write: bool,
        span: Span,
    ) {
        let composed: Vec<Coordinate> = self
            .stack
            .iter()
            .flat_map(|&index| self.loops[index].coords.clone())
            .collect();
        // Reads alone may keep a helper-local counted suffix (a live serial
        // binder absent from the frame) beside the substituted caller
        // coordinates; writes keep the fail-closed mapping, and the later
        // certified-row check still decides whether the read stays inside
        // the lane-owned row.
        let coords = coords.and_then(|coords| {
            if write {
                self.map_coords(coords)
            } else {
                let lane_vars: Vec<DefId> = composed
                    .iter()
                    .filter_map(Coordinate::plain_variable)
                    .collect();
                self.map_read_coords(coords, &self.serial_binders, &lane_vars)
            }
        });
        self.accesses.push(Access {
            hir_id,
            field_info,
            facts,
            coords,
            write,
            span,
            owner: self.current_loop(),
            stack: self.stack.clone(),
            depth: self.stack.len(),
            composed,
            every_loop_has_coordinates: self
                .stack
                .iter()
                .all(|&index| !self.loops[index].coords.is_empty()),
            bound: self.bound_depth > 0,
            ranges: self.range_stack.clone(),
            serial_binders: self.serial_binders.clone(),
        });
    }

    /// An iteration's element fetch reads its source at the loop's own
    /// coordinates, even when the binder is unused.
    fn fetch(&mut self, source: &HirExpression, coords: Vec<Coordinate>) {
        let facts = self.facts_of(source);
        self.push_access(None, None, facts, Some(coords), false, source.span);
    }

    /// A nested `filum` loop composes its coordinates after the enclosing
    /// chain and owns the locals its body declares; a plain nested loop is
    /// sequential inside the iteration and owns nothing new.
    fn nested_loop(
        &mut self,
        thread: bool,
        coordinates: &[(DefId, Symbol)],
        binding: DefId,
        mutable: bool,
        source: &HirExpression,
        body: &HirBlock,
    ) {
        let coords = coordinates_of(coordinates);
        if let (
            false,
            HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                ..
            },
        ) = (thread, &source.kind)
        {
            // A counted range yields values, not storage elements: only its
            // bounds read, once, before the first iteration.
            self.bounds(
                std::iter::once(&**start)
                    .chain(std::iter::once(&**end))
                    .chain(step.as_deref()),
            );
            // An immutable binder with constant bounds keeps its proven
            // value range for the whole body: a flattened lane row's
            // residual is bounded by it.
            self.serial_binders.push(binding);
            if let Some(range) = counted_range(
                self.current(),
                binding,
                mutable,
                start,
                end,
                step.as_deref(),
                *kind,
            ) {
                let converted = range_conversion_binder(body, binding, range.1, self.types);
                self.range_stack.push(range);
                if let Some(converted) = converted {
                    self.serial_binders.push(converted);
                    self.range_stack.push((converted, range.1));
                }
                self.visit_block(body);
                if converted.is_some() {
                    self.range_stack.pop();
                    self.serial_binders.pop();
                }
                self.range_stack.pop();
            } else {
                self.visit_block(body);
            }
            self.serial_binders.pop();
            return;
        }
        if thread
            && let HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                ..
            } = &source.kind
        {
            let axes = lane_axes(coordinates, binding, source);
            self.enter_loop(axes, binding, source, body);
            self.bounds(
                std::iter::once(&**start)
                    .chain(std::iter::once(&**end))
                    .chain(step.as_deref()),
            );
            if let Some(range) = counted_range(
                self.current(),
                binding,
                mutable,
                start,
                end,
                step.as_deref(),
                *kind,
            ) {
                self.range_stack.push(range);
                self.visit_block(body);
                self.range_stack.pop();
            } else {
                self.visit_block(body);
            }
            self.stack.pop();
            return;
        }
        if source
            .ty
            .is_some_and(|ty| matches!(self.types.get(ty), Type::Space(_)))
        {
            if thread {
                self.enter_loop(coords, binding, source, body);
                self.visit_block(body);
                self.stack.pop();
            } else {
                self.visit_block(body);
            }
            return;
        }
        self.fetch(source, coords.clone());
        self.receiver(source);
        if !thread {
            self.visit_block(body);
            return;
        }
        self.enter_loop(coords, binding, source, body);
        self.visit_block(body);
        self.stack.pop();
    }

    /// The bounds of a counted loop are evaluated once per lane before the
    /// loop runs, so they may read lane-invariant data and the lane's own
    /// locals, never storage a lane writes.
    fn bounds<'e>(&mut self, bounds: impl Iterator<Item = &'e HirExpression>) {
        self.bound_depth += 1;
        for bound in bounds {
            self.visit_expr(bound);
        }
        self.bound_depth -= 1;
    }

    /// Create a persistent context, then put it on the active chain before recording body accesses.
    /// Body-local definitions are lane-private for direct writes; aliases to outer roots are not.
    fn enter_loop(
        &mut self,
        coords: Vec<Coordinate>,
        binding: DefId,
        source: &HirExpression,
        body: &HirBlock,
    ) {
        let mut owned = Owned::default();
        owned.visit_block(body);
        owned.defs.insert(binding);
        let space_binder = space_ref_from_source(source, self.types).map(|space| (binding, space));
        self.loops.push(LoopCtx {
            coords,
            owned: owned.defs,
            source: self.facts_of(source),
            space_binder,
        });
        self.stack.push(self.loops.len() - 1);
    }

    /// Accumulate a refusal without aborting traversal, preserving other independent findings.
    fn decline(&mut self, span: Span, reason: &str) {
        self.errors.push(issue(self.issue, span, reason));
    }

    /// Select values that can hide backing storage; absent types and register values are excluded.
    /// Successful typechecking is required so a missing type cannot hide a real storage access.
    fn is_storage(&self, ty: Option<TypeId>) -> bool {
        let numeric_params = self
            .scope
            .frames
            .last()
            .map_or(self.numeric_params, |frame| frame.numeric_params);
        ty.is_some_and(|ty| {
            !is_register_value(Some(ty), self.types) && is_aggregate(self.types, ty, numeric_params)
        })
    }

    /// Record a storage operation; no index is a whole-value access, not the lane's own index.
    fn access(
        &mut self,
        hir_id: Option<radix_hir::HirId>,
        object: &HirExpression,
        index: Option<&HirExpression>,
        write: bool,
        span: Span,
    ) {
        let facts = self.facts_of(object);
        let field_info = if index.is_some() {
            field_access_info(object.ty, self.types)
        } else {
            None
        };
        let coords = index.and_then(|index| coordinates(self.current(), index));
        self.push_access(hir_id, field_info, facts, coords, write, span);
    }

    /// Visit address construction for nested indices/effects without a spurious whole-value read.
    /// Restoring the previous flag matters when receiver expressions themselves contain receivers.
    fn receiver(&mut self, object: &HirExpression) {
        self.with_read_scope(true, |proof| proof.visit_expr(object));
    }

    /// Classify a store by its actual target: indexed storage is deferred to coordinate checks,
    /// while direct local/field mutation must remain within the innermost lane's owned roots.
    /// Borrowed lane-local bindings do not make their outer backing storage private.
    fn write(&mut self, target: &HirExpression) {
        match &target.kind {
            // A lane store on a register-class value (`s[1] ← x` on a vector)
            // rewrites the value it indexes: the same rules as storing that
            // value whole, so a lane's own local is free and an outer one is
            // `outer_local_mutation`.
            HirExpressionKind::Index(object, index) if is_register_value(object.ty, self.types) => {
                self.write(object);
                self.visit_expr(index);
            }
            HirExpressionKind::Index(object, index) => {
                // Record the store once; address construction may still contain reads of other
                // indexed storage, and evaluating the index may itself have effects.
                self.access(Some(target.id), object, Some(index), true, target.span);
                self.receiver(object);
                self.visit_expr(index);
            }
            HirExpressionKind::Path(def) => {
                let borrowed = self.current().bindings.iter().any(|local| {
                    local.def_id == *def
                        && local.ty.is_some_and(|ty| {
                            self.types.is_mut_view(ty) || self.types.is_ref_view(ty)
                        })
                });
                let facts = self.facts_of(target);
                let owned = &self.owner().owned;
                if !owned.contains(def)
                    || borrowed
                        && (facts.unknown
                            || facts.storage.is_empty()
                            || facts.storage.iter().any(|s| !is_owned_root(owned, s.root)))
                {
                    self.decline(target.span, "outer_local_mutation");
                }
            }
            HirExpressionKind::Field(object, _) => {
                let facts = self.facts_of(object);
                let owned = &self.owner().owned;
                if facts.unknown
                    || facts.storage.is_empty()
                    || facts.storage.iter().any(|s| !is_owned_root(owned, s.root))
                {
                    self.decline(target.span, "outer_storage_mutation");
                }
                self.receiver(object);
            }
            // Typecheck's `check_lvalue_place` admits only Path, Field, and Index stores, and the
            // semantic coordinator skips this pass after any such lvalue error. No Faber source
            // can therefore reach this defensive arm; the direct-HIR test pins its fallback.
            _ => self.decline(target.span, "unknown_write_address"),
        }
    }

    /// An access-intrinsic or pure value-method call: record the storage
    /// access it names, then read the receiver and the arguments.
    fn intrinsic_method(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) {
        let method = self.interner.resolve(name);
        let id = if method == "__faber_glyph_transpose" {
            Some(radix_intrinsics::IntrinsicId::Transpose)
        } else {
            radix_intrinsics::IntrinsicId::from_canonical_key(method)
        };
        match id {
            Some(radix_intrinsics::IntrinsicId::Get) if args.len() == 1 => {
                self.access(
                    Some(expr.id),
                    receiver,
                    Some(&args[0].expr),
                    false,
                    expr.span,
                );
            }
            Some(radix_intrinsics::IntrinsicId::Set) if args.len() == 2 => {
                self.access(
                    Some(expr.id),
                    receiver,
                    Some(&args[0].expr),
                    true,
                    expr.span,
                );
            }
            Some(
                radix_intrinsics::IntrinsicId::Transpose
                | radix_intrinsics::IntrinsicId::Slice
                | radix_intrinsics::IntrinsicId::Reshape
                | radix_intrinsics::IntrinsicId::Expanded
                | radix_intrinsics::IntrinsicId::Shift,
            ) => {}
            Some(radix_intrinsics::IntrinsicId::Edge)
                if self.module.builtin_edges.contains(&expr.id) => {}
            _ if is_pure_value_method(
                receiver,
                name,
                args.len(),
                self.types,
                self.interner,
                self.scope
                    .current()
                    .map_or(self.numeric_params, |f| f.numeric_params),
                self.failable_intrinsic_handler_depth > 0,
            ) => {}
            _ => self.decline(expr.span, "unproved_call_effect"),
        }
        // A receiver's aggregate identity is not a read of all its elements. Arguments are
        // ordinary evaluated expressions, however, even when this call builds a view.
        self.receiver(receiver);
        self.with_read_scope(false, |proof| {
            for arg in args {
                proof.visit_expr(&arg.expr);
            }
        });
    }
}

impl HirVisitor for BodyProof<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        walk_local(self, local);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc) = &stmt.kind {
            self.write(&inc.target);
            self.visit_expr(&inc.target);
        } else {
            walk_stmt(self, stmt);
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, source) => {
                self.write(target);
                self.visit_expr(source);
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                params,
            } => {
                self.write(target);
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
                // A literal's elements have already been checked as vector elements;
                // visiting them above still checks their reads and calls. Other
                // conversion assignments need their own effect proof.
                let register_vector_literal =
                    target.ty.is_some_and(|ty| {
                        let (_, ty) = self.types.peel_access_marker(ty);
                        matches!(self.types.get(ty), Type::Vector(..))
                    }) && matches!(target.kind, HirExpressionKind::Path(_))
                        && matches!(source.kind, HirExpressionKind::Array(_))
                        && recovery.is_none()
                        && params.is_empty();
                // The same-width unsigned unwrap is a pure, infallible value conversion.
                // Keep writes and source reads above subject to the normal lane proof.
                let wrapping_u32_value = matches!(target.kind, HirExpressionKind::Path(_))
                    && recovery.is_none()
                    && params.is_empty()
                    && matches!(
                        source.ty.map(|ty| self.types.get(ty)),
                        Some(Type::ModularWord(radix_types::NumericWidth::U32))
                    )
                    && matches!(
                        target.ty.map(|ty| self.types.get(ty)),
                        Some(Type::SizedNumeric(
                            crate::Primitive::Int,
                            radix_types::NumericWidth::U32
                        ))
                    );
                if !register_vector_literal && !wrapping_u32_value {
                    self.decline(expr.span, "unproved_conversion_effect");
                }
            }
            HirExpressionKind::Index(object, index) => {
                // A component of a register-class value is no storage access,
                // nor is an element of a fixed-array field of a record: the
                // array is part of the record's own bytes, read as a value.
                // Domain lookups (`D[k]`) read immutable space metadata, not storage.
                if !is_register_value(object.ty, self.types)
                    && !is_record_array_field(object, self.types)
                    && !is_space_object(object.ty, self.types)
                {
                    self.access(Some(expr.id), object, Some(index), false, expr.span);
                }
                self.receiver(object);
                self.visit_expr(index);
            }
            HirExpressionKind::Path(_) | HirExpressionKind::Field(_, _)
                if !self.scope.reads.suppressed() && self.is_storage(expr.ty) =>
            {
                self.access(Some(expr.id), expr, None, false, expr.span);
                if let HirExpressionKind::Field(object, _) = &expr.kind {
                    self.receiver(object);
                }
            }
            // A scalar or register-class field is a value: reading it does not
            // read the storage of the object that holds it.
            HirExpressionKind::Field(object, _) => self.receiver(object),
            // The typed zero `Type {}` (and the `empty` the checker rewrites
            // into it) allocates fresh storage, as the bare `vacua` did: it
            // writes nothing, so only its fill and extent arguments are read.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if is_construct_call(receiver, *name, args.len(), self.interner) =>
            {
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
            }
            // Space methods are statically checked expressions over point
            // coordinates, not arbitrary user methods with unknown effects.
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if args.is_empty()
                    && receiver.ty.is_some_and(|ty| {
                        let ty = self.types.peel_access_marker(ty).1;
                        let Type::Point(space) = self.types.get(ty) else {
                            return false;
                        };
                        self.types
                            .resolve_space_ref_domain_readonly(space)
                            .ok()
                            .flatten()
                            .is_some_and(|domain| domain.method(*name).is_some())
                    }) =>
            {
                self.receiver(receiver);
            }
            HirExpressionKind::MethodCall(receiver, name, _, args, _) => {
                if is_access_intrinsic(
                    receiver,
                    *name,
                    args.len(),
                    self.types,
                    self.interner,
                    self.scope
                        .frames
                        .last()
                        .map_or(self.numeric_params, |f| f.numeric_params),
                ) {
                    self.intrinsic_method(expr, receiver, *name, args);
                } else {
                    self.method_call(expr, receiver, *name, args);
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => self.call(expr, callee, args),
            // A host write is an effect however it was spelled: the bare form
            // (`Output`) and a sink write (`console.out ⇇ …`), which is also the
            // shape a deprecated print takes once the console is linked.
            HirExpressionKind::SinkInto { .. } if !self.stack.is_empty() => {
                self.decline(expr.span, "unproved_call_effect");
                walk_expr(self, expr);
            }
            HirExpressionKind::Route { .. }
            | HirExpressionKind::CopyInto { .. }
            | HirExpressionKind::Gradient { .. }
            | HirExpressionKind::ReturnAwait(_)
            | HirExpressionKind::Await(_)
            | HirExpressionKind::LegacySuspend(_)
            | HirExpressionKind::Yield(_)
            | HirExpressionKind::Conversion { route: Some(_), .. } => {
                self.decline(expr.span, "unproved_call_effect");
                walk_expr(self, expr);
            }
            HirExpressionKind::For {
                filum: thread,
                coordinates,
                binding,
                mutable,
                iter,
                body,
                ..
            } if thread.is_some() && !self.scope.frames.is_empty() => {
                // A parallel loop inside a helper would nest under the call.
                self.decline(expr.span, "unproved_loop_form");
            }
            HirExpressionKind::For {
                filum: thread,
                coordinates,
                binding,
                mutable,
                iter,
                body,
                ..
            } => self.nested_loop(
                thread.is_some(),
                coordinates,
                *binding,
                *mutable,
                iter,
                body,
            ),
            // A reduction folds inside the iteration: its accumulator is not
            // loop-carried state, and its pure term reads the source at the
            // reduction's own coordinates, so a written source still fails.
            // A range source yields values, not storage: its term body runs as a sequential
            // counted loop inside the lane, exactly as `for range` does.
            HirExpressionKind::Reduction {
                source,
                lockstep,
                filum: None,
                binding: Some((binding, _)),
                body: Some(body),
                identity,
                ..
            } if matches!(source.kind, HirExpressionKind::Range { .. }) => {
                self.nested_loop(false, &[], *binding, false, source, body);
                for extra in lockstep {
                    self.fetch(&extra.source, Vec::new());
                    self.receiver(&extra.source);
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                coordinates,
                walk_coordinates,
                group,
                body,
                identity,
                ..
            } => {
                let coordinates: Vec<_> = coordinates
                    .iter()
                    .chain(walk_coordinates)
                    .copied()
                    .collect();
                self.fetch(source, coordinates_of(&coordinates));
                self.receiver(source);
                for extra in lockstep {
                    self.fetch(&extra.source, coordinates_of(&coordinates));
                    self.receiver(&extra.source);
                }
                for part in group.iter().chain(identity.iter()) {
                    self.visit_expr(part);
                }
                if let Some(body) = body {
                    self.visit_block(body);
                }
            }
            HirExpressionKind::Scan {
                source,
                coordinates,
                group,
                body,
                ..
            } => {
                self.fetch(source, coordinates_of(coordinates));
                self.receiver(source);
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                self.visit_block(body);
            }
            HirExpressionKind::CarriedReduce { .. } => {
                self.decline(expr.span, "unproved_body_form");
            }
            // The range product walks counted ranges sequentially inside the
            // iteration, like nested `while` loops: bounds are read once, the
            // binders are iteration-local, and the body meets the same rules.
            HirExpressionKind::ForRange {
                ranges,
                bindings,
                body,
                ..
            } => {
                self.bounds(ranges.iter());
                let before = self.serial_binders.len();
                self.serial_binders
                    .extend(bindings.iter().map(|(def, _)| *def));
                self.visit_block(body);
                self.serial_binders.truncate(before);
            }
            // A threaded lockstep clause nested in a lane is one more axis of
            // the chain: every aligned source is read at its own coordinate,
            // which composes after the enclosing loops like an ordinary nest.
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                coordinates,
                bindings,
                body,
                guard,
                filter,
                ..
            } if !sources.is_empty() && !bindings.is_empty() && self.scope.frames.is_empty() => {
                let coords = coordinates_of(coordinates);
                self.enter_loop(coords.clone(), bindings[0].0, &sources[0], body);
                for source in sources {
                    self.fetch(source, coords.clone());
                    self.receiver(source);
                }
                let owner = self.loops.len() - 1;
                self.loops[owner]
                    .owned
                    .extend(bindings[1..].iter().map(|(def, _)| *def));
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.visit_block(body);
                self.stack.pop();
            }
            HirExpressionKind::ForLockstep { .. } | HirExpressionKind::ForFields { .. } => {
                self.decline(expr.span, "unproved_loop_form");
            }
            // A field map has no bounds to prove, but its per-field bodies are
            // not yet a lowered form; stay declined until they are.
            HirExpressionKind::MapFields { .. } => {
                self.decline(expr.span, "unproved_loop_form");
            }
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.failable_intrinsic_handler_depth += 1;
                self.visit_block(body);
                self.failable_intrinsic_handler_depth -= 1;
                self.visit_expr(default);
            }
            HirExpressionKind::Closure(..)
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::OptionalChain(..) => {
                self.decline(expr.span, "unproved_body_form");
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Definitions introduced anywhere under a body, including nested binders seen by `visit_def`.
/// This is lexical ownership for the proof, not an allocation or borrow-lifetime analysis.
#[derive(Default)]
struct Owned {
    /// Lexical definitions, not backing roots reached through a borrowed local.
    defs: FxHashSet<DefId>,
}
impl HirVisitor for Owned {
    fn visit_def(&mut self, def: DefId, _: Symbol) {
        self.defs.insert(def);
    }
}

/// Collect a complete outer lane nest, then validate shared writes before shared reads.
///
/// Fresh lane-owned roots bypass shared-write coordinate checks. Shared roots need a known physical
/// address that distinguishes lanes; distinct writes to one root may share a common one-dimensional
/// row certificate. Reads are checked against the complete set of written physical addresses.
/// Empty output means this conservative proof found no refusal, not that arbitrary disjoint
/// addresses were solved: unsupported maps, unknown identities, and incompatible writes decline.
/// The initial element fetch is included even if its binding is unused. No relation is inferred
/// between separate outer nests, and no runtime synchronization is inserted.
/// Inputs for one lane nest, grouped with the analysis environment that owns it.
struct ProveInput<'a, 'm> {
    body: &'a HirBlock,
    source: &'a HirExpression,
    /// Further aligned sources of a lockstep lane, fetched at the same coordinate.
    aligned: &'a [HirExpression],
    /// Element bindings of the aligned sources, lane-private like the first.
    extra_bindings: &'a [DefId],
    guard: Option<&'a HirExpression>,
    filter: Option<&'a HirExpression>,
    coords: &'a [(DefId, Symbol)],
    binding: DefId,
    mutable: bool,
    aliases: &'a Aliases,
    module: &'a Module<'m>,
    types: &'a TypeTable,
    interner: &'a Interner,
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
}

fn prove(
    input: ProveInput<'_, '_>,
) -> (
    Vec<SemanticError>,
    FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
) {
    let mut proof = BodyProof::new(
        input.aliases,
        input.module,
        input.types,
        input.interner,
        input.numeric_params,
        ISSUE,
    );
    collect_accesses(&mut proof, &input);
    let (writes, mut field_lane_proofs) = discover_writes(&mut proof, &input);
    validate_reads(&mut proof, &writes, &mut field_lane_proofs);
    (proof.errors, field_lane_proofs)
}

fn collect_accesses(proof: &mut BodyProof<'_>, input: &ProveInput<'_, '_>) {
    let ProveInput {
        body,
        source,
        aligned,
        extra_bindings,
        guard,
        filter,
        coords,
        binding,
        mutable,
        ..
    } = *input;
    // A lockstep lane is one axis: every aligned source is read at the lane's
    // own coordinate and every element binding is lane-private.
    if !aligned.is_empty() {
        let own = coordinates_of(coords);
        proof.enter_loop(own.clone(), binding, source, body);
        let owner = proof.loops.len() - 1;
        proof.loops[owner]
            .owned
            .extend(extra_bindings.iter().copied());
        for extra in aligned {
            proof.fetch(extra, own.clone());
            proof.receiver(extra);
        }
        proof.fetch(source, own);
        proof.receiver(source);
        if let Some(guard) = guard {
            proof.visit_expr(guard);
        }
        if let Some(filter) = filter {
            proof.visit_expr(filter);
        }
        proof.visit_block(body);
        proof.stack.pop();
        return;
    }
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &source.kind
    {
        let axes = lane_axes(coords, binding, source);
        proof.enter_loop(axes, binding, source, body);
        proof.bounds(
            std::iter::once(&**start)
                .chain(std::iter::once(&**end))
                .chain(step.as_deref()),
        );
        if let Some(range) = counted_range(
            proof.current(),
            binding,
            mutable,
            start,
            end,
            step.as_deref(),
            *kind,
        ) {
            proof.range_stack.push(range);
            if let Some(filter) = filter {
                proof.visit_expr(filter);
            }
            proof.visit_block(body);
            proof.range_stack.pop();
        } else {
            if let Some(filter) = filter {
                proof.visit_expr(filter);
            }
            proof.visit_block(body);
        }
    } else {
        let own = coordinates_of(coords);
        proof.enter_loop(own.clone(), binding, source, body);
        if !source
            .ty
            .is_some_and(|ty| matches!(proof.types.get(ty), Type::Space(_)))
        {
            proof.fetch(source, own);
        }
        if let Some(filter) = filter {
            proof.visit_expr(filter);
        }
        proof.visit_block(body);
    }
}

fn discover_writes(
    proof: &mut BodyProof<'_>,
    input: &ProveInput<'_, '_>,
) -> (
    FxHashMap<Root, WrittenAccesses>,
    FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
) {
    let ProveInput {
        source,
        aliases,
        types,
        ..
    } = *input;
    // Discover every shared write before checking reads: a read can precede a conflicting store,
    // or sit in a different branch, and still interfere with another concurrently running lane.
    let mut writes: FxHashMap<Root, WrittenAccesses> = FxHashMap::default();
    let mut field_write_candidates: Vec<(
        Root,
        radix_hir::HirId,
        radix_hir::shape_obligations::FieldLaneProof,
    )> = Vec::new();
    let mut invalid_field_hirs: FxHashSet<radix_hir::HirId> = FxHashSet::default();
    let mut conflicted_roots: FxHashSet<Root> = FxHashSet::default();
    for access in proof.accesses.iter().filter(|a| a.write) {
        if access.facts.unknown || access.facts.storage.is_empty() {
            if let Some(hir_id) = access.hir_id {
                invalid_field_hirs.insert(hir_id);
            }
            proof
                .errors
                .push(issue(ISSUE, access.span, "unknown_storage_identity"));
        }
        let owner = &proof.loops[access.owner];
        for storage in &access.facts.storage {
            if is_owned_root(&owner.owned, storage.root) {
                continue;
            }
            let physical = access
                .coords
                .clone()
                .and_then(|coords| mapped(storage, coords));
            if let Some(field_info) = access.field_info.as_ref() {
                let (ownership, valid, packed_conflict) = match classify_field_lane_write(
                    &proof.loops,
                    access,
                    field_info,
                    physical.as_deref(),
                    types,
                ) {
                    FieldWriteVerdict::Certified(cert) => {
                        if let Some(hir_id) = access.hir_id {
                            field_write_candidates.push((
                                storage.root,
                                hir_id,
                                cert.to_hir_proof(true),
                            ));
                        }
                        (Some(RowOwnership::FieldKey(cert)), true, false)
                    }
                    FieldWriteVerdict::PackedWordConflict => (None, false, true),
                    FieldWriteVerdict::NotOwnCoordinate => (None, false, false),
                };
                if packed_conflict {
                    if let Some(hir_id) = access.hir_id {
                        invalid_field_hirs.insert(hir_id);
                    }
                    conflicted_roots.insert(storage.root);
                    proof
                        .errors
                        .push(issue(ISSUE, access.span, "packed_word_rmw_conflict"));
                } else if !valid {
                    if let Some(hir_id) = access.hir_id {
                        invalid_field_hirs.insert(hir_id);
                    }
                    conflicted_roots.insert(storage.root);
                    proof
                        .errors
                        .push(issue(ISSUE, access.span, "write_not_own_coordinate"));
                }
                if let Some(physical) = physical {
                    let writes_for_root = writes.entry(storage.root).or_default();
                    if writes_for_root.record(physical, ownership, None) {
                        if let Some(hir_id) = access.hir_id {
                            invalid_field_hirs.insert(hir_id);
                        }
                        conflicted_roots.insert(storage.root);
                        proof.errors.push(issue(
                            ISSUE,
                            access.span,
                            "inconsistent_written_coordinate",
                        ));
                    }
                } else if let Some(hir_id) = access.hir_id {
                    invalid_field_hirs.insert(hir_id);
                    conflicted_roots.insert(storage.root);
                }
                continue;
            }
            // Components every lane shares do not tell lanes apart; within the
            // remaining components, lane-invariant offsets shift every lane by
            // the same amount (preserving injectivity), so the lane-varying
            // terms must be exactly the lanes' own coordinates.
            let lane_part = physical.as_ref().map(|coords| {
                coords
                    .iter()
                    .filter(|c| !lane_invariant(&proof.loops, c))
                    .map(|c| lane_terms_only(&proof.loops, c))
                    .collect::<Vec<_>>()
            });
            let source_facts = &owner.source;
            let writes_source = access.stack.iter().any(|&loop_index| {
                proof.loops[loop_index]
                    .source
                    .storage
                    .iter()
                    .any(|source_storage| source_storage.root == storage.root)
            });
            let interleaved_ctx = if access.depth == 1
                && !writes_source
                && storage.transforms.is_empty()
                && !source_facts.unknown
                && !source_facts.storage.is_empty()
                && source_facts.storage.iter().all(|s| s.transforms.is_empty())
            {
                let src_dims = source.ty.and_then(|ty| static_two_axis_extents(ty, types));
                let dst_dims = aliases
                    .root_types
                    .get(&storage.root)
                    .copied()
                    .and_then(|ty| static_two_axis_extents(ty, types));
                src_dims
                    .zip(dst_dims)
                    .map(
                        |((src_rows, lane_extent), (dst_rows, dst_cols))| InterleavedContext {
                            src_rows,
                            lane_extent,
                            dst_rows,
                            dst_cols,
                        },
                    )
            } else {
                None
            };
            let classification = classify_row(
                &proof.loops,
                access,
                physical.as_deref(),
                writes_source,
                interleaved_ctx,
            );
            let axis_owned = classification.axis_owned;
            let flattened_lane_row = classification.flattened_lane_row;
            let interleaved_row = classification.interleaved_row;
            let ownership = classification.ownership;
            let has_serial_channel = classification.has_serial_channel;
            let permuted_prefix = classification.permuted_prefix;
            let has_inner_prefix = classification.has_inner_prefix;
            let lane_permutation = if access.depth == 1 && !writes_source {
                physical
                    .as_ref()
                    .and_then(|physical| lane_coordinate_permutation(physical, &access.composed))
            } else {
                None
            };
            let permuted_store = lane_permutation.as_ref().is_some_and(|permutation| {
                permuted_lane_store(
                    permutation,
                    &access.composed,
                    storage.root,
                    source,
                    aliases,
                    types,
                )
            });
            // One loop keeps its element fetch as the expected address (a write
            // into the storage the loop reads takes no invariant components).
            // In a nest the address must be the whole chain's composed
            // coordinate, so no inner iteration repeats a cell an outer one
            // also writes.
            let valid = if access.depth == 1 {
                let expected: Vec<_> = source_facts
                    .storage
                    .iter()
                    .filter(|s| s.root == storage.root)
                    .map(|s| mapped(s, access.composed.clone()))
                    .collect();
                !access.composed.is_empty()
                    && lane_part.is_some()
                    && (permuted_store
                        || axis_owned
                        || flattened_lane_row
                        || interleaved_row
                        || if expected.is_empty() {
                            lane_part.as_ref() == Some(&access.composed)
                        } else {
                            !source_facts.unknown
                                && expected.iter().all(|e| e.is_some() && *e == physical)
                        })
            } else {
                access.every_loop_has_coordinates
                    && (axis_owned || lane_part.as_ref() == Some(&access.composed))
            };
            if !valid {
                proof
                    .errors
                    .push(issue(ISSUE, access.span, "write_not_own_coordinate"));
            }
            if let Some(physical) = physical {
                let writes_for_root = writes.entry(storage.root).or_default();
                if writes_for_root.record(physical, ownership, lane_permutation) {
                    conflicted_roots.insert(storage.root);
                    proof
                        .errors
                        .push(issue(ISSUE, access.span, "inconsistent_written_coordinate"));
                }
                writes_for_root.record_channel_write(has_serial_channel, access.span);
                writes_for_root.record_prefix_write(permuted_prefix, has_inner_prefix, access.span);
            }
        }
    }
    for written in writes.values_mut() {
        if let Some(span) = written.finalize_channel_writes() {
            proof
                .errors
                .push(issue(ISSUE, span, "inconsistent_written_coordinate"));
        }
        if let Some(span) = written.finalize_prefix_writes() {
            proof
                .errors
                .push(issue(ISSUE, span, "write_not_own_coordinate"));
        }
    }
    let mut field_lane_proofs = FxHashMap::default();
    for (root, hir_id, lane_proof) in field_write_candidates {
        if invalid_field_hirs.contains(&hir_id) || conflicted_roots.contains(&root) {
            continue;
        }
        if matches!(
            writes.get(&root).and_then(|w| w.ownership.as_ref()),
            Some(RowOwnership::FieldKey(_))
        ) {
            field_lane_proofs.insert(hir_id, lane_proof);
        }
    }
    (writes, field_lane_proofs)
}

fn validate_reads(
    proof: &mut BodyProof<'_>,
    writes: &FxHashMap<Root, WrittenAccesses>,
    field_lane_proofs: &mut FxHashMap<
        radix_hir::HirId,
        radix_hir::shape_obligations::FieldLaneProof,
    >,
) {
    // With no shared writes, unknown read provenance cannot introduce a read/write conflict.
    // Once a shared root is written, all reads of that root must agree with its recorded address;
    // reads used as counted-loop bounds are stricter because they select lane control flow.
    for access in proof.accesses.iter().filter(|a| !a.write) {
        let mut field_read_ok = access.field_info.is_some()
            && !access.facts.unknown
            && !access.facts.storage.is_empty();
        if writes.is_empty() {
            if field_read_ok
                && let Some(field_info) = access.field_info.as_ref()
                && let Some(hir_id) = access.hir_id
                && let Some((_, loop_domain)) = proof
                    .loops
                    .get(access.owner)
                    .and_then(|ctx| ctx.space_binder.as_ref())
            {
                let (independent_element, packed_bits) =
                    match field_storage_unit(proof.types, field_info.element) {
                        FieldStorageUnit::IndependentElement => (true, None),
                        FieldStorageUnit::PackedWordRmw { bits } => (false, Some(bits)),
                    };
                field_lane_proofs.insert(
                    hir_id,
                    radix_hir::shape_obligations::FieldLaneProof {
                        loop_domain: loop_domain.clone(),
                        field_domain: field_info.field_domain.clone(),
                        layout: field_info.layout,
                        is_write: false,
                        independent_element,
                        packed_bits,
                    },
                );
            }
            continue;
        }
        if access.facts.unknown || access.facts.storage.is_empty() {
            field_read_ok = false;
            proof
                .errors
                .push(issue(ISSUE, access.span, "unknown_read_storage_identity"));
        }
        for storage in &access.facts.storage {
            if access.bound && writes.contains_key(&storage.root) {
                field_read_ok = false;
                proof
                    .errors
                    .push(issue(ISSUE, access.span, "written_storage_neighbor_read"));
                continue;
            }
            if let Some(written) = writes.get(&storage.root) {
                let physical = access
                    .coords
                    .clone()
                    .and_then(|coords| mapped(storage, coords));
                if let Some(RowOwnership::FieldKey(cert)) = &written.ownership {
                    // For a field-certified written root, NEVER fall back to raw
                    // `written.coordinates.contains(physical)`: a raw backing read
                    // (`buf[p]`) or shifted view read (`other_view[p]`) shares the
                    // same root and must fail closed.
                    if !read_in_certified_field(
                        cert,
                        access.field_info.as_ref(),
                        physical.as_deref(),
                        proof.types,
                    ) {
                        field_read_ok = false;
                        proof.errors.push(issue(
                            ISSUE,
                            access.span,
                            "written_storage_neighbor_read",
                        ));
                    }
                    continue;
                }
                if access.field_info.is_some() {
                    field_read_ok = false;
                }
                let recorded = physical
                    .as_ref()
                    .is_some_and(|physical| written.coordinates.contains(physical));
                // A read may also stay inside the lane-owned row the write group proved: every
                // write to the root names the certificate's lane the same way, so the row is
                // this lane's alone and the read depends only on the lane's own execution.
                // Each possibly written root must prove it; an uncertified or differently
                // certified root keeps the exact-coordinate requirement.
                let certified = !recorded
                    && physical.as_ref().is_some_and(|physical| {
                        written.ownership.as_ref().is_some_and(|certificate| {
                            read_in_certified_row(
                                &proof.loops,
                                certificate,
                                physical,
                                &access.ranges,
                                &access.serial_binders,
                                written.has_serial_channel,
                            )
                        })
                    });
                if !recorded && !certified {
                    field_read_ok = false;
                    proof
                        .errors
                        .push(issue(ISSUE, access.span, "written_storage_neighbor_read"));
                }
            }
        }
        if field_read_ok
            && let Some(field_info) = access.field_info.as_ref()
            && let Some(hir_id) = access.hir_id
            && let Some((_, loop_domain)) = proof
                .loops
                .get(access.owner)
                .and_then(|ctx| ctx.space_binder.as_ref())
        {
            let (independent_element, packed_bits) =
                match field_storage_unit(proof.types, field_info.element) {
                    FieldStorageUnit::IndependentElement => (true, None),
                    FieldStorageUnit::PackedWordRmw { bits } => (false, Some(bits)),
                };
            field_lane_proofs.insert(
                hir_id,
                radix_hir::shape_obligations::FieldLaneProof {
                    loop_domain: loop_domain.clone(),
                    field_domain: field_info.field_domain.clone(),
                    layout: field_info.layout,
                    is_write: false,
                    independent_element,
                    packed_bits,
                },
            );
        }
    }
}

/// The one diagnostic shape of this pass: a structured type mismatch naming
/// the issue and the reason. The issue is this pass's, or a reduction body's.
fn issue(id: DiagnosticId, span: Span, reason: &str) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::TypeMismatch, span).with_arg("reason", reason)
}

/// Find outer `filum` loops under one alias scope. `prove` handles the whole nested lane chain,
/// so this visitor does not walk a proved body again; exit checks use their own traversal.
struct Loops<'a> {
    /// Settled facts for the entire enclosing body, not recomputed at each loop entry.
    aliases: &'a Aliases,
    /// Module helper index and its matching type/symbol lookup inputs.
    module: &'a Module<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Independence findings for each nest, followed by that nest's statement-exit findings.
    errors: Vec<SemanticError>,
    /// Verified lane-to-storage disjointness proofs for field accesses (`#4458`).
    field_lane_proofs: FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
}
impl HirVisitor for Loops<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        // A lockstep lane is one axis of the head: every aligned source is
        // read at one coordinate and each element binding is lane-private.
        let lockstep = match &expr.kind {
            HirExpressionKind::ForLockstep {
                thread: Some(filum),
                sources,
                coordinates,
                bindings,
                body,
                mutable,
                guard,
                filter,
                ..
            } if !sources.is_empty() && !bindings.is_empty() => Some((
                filum,
                sources,
                coordinates,
                bindings,
                body,
                mutable,
                guard,
                filter,
            )),
            _ => None,
        };
        if let Some((filum, sources, coordinates, bindings, body, mutable, guard, filter)) =
            lockstep
        {
            let extra_bindings: Vec<DefId> = bindings[1..].iter().map(|(def, _)| *def).collect();
            let (errors, proofs) = prove(ProveInput {
                body,
                source: &sources[0],
                aligned: &sources[1..],
                extra_bindings: &extra_bindings,
                guard: guard.as_ref().map(|guard| guard.cond.as_ref()),
                filter: filter.as_deref(),
                coords: coordinates,
                binding: bindings[0].0,
                mutable: *mutable,
                aliases: self.aliases,
                module: self.module,
                types: self.types,
                interner: self.interner,
                numeric_params: self.numeric_params,
            });
            self.errors.extend(errors);
            self.field_lane_proofs.extend(proofs);
            let mut ends = ends::Ends::for_lane(expr.id, filum.domain);
            ends.visit_block(body);
            self.errors.extend(ends.errors);
        } else if let HirExpressionKind::For {
            filum: Some(filum),
            coordinates,
            binding,
            iter,
            body,
            mutable,
            filter,
            ..
        } = &expr.kind
        {
            let (errors, proofs) = prove(ProveInput {
                body,
                source: iter,
                aligned: &[],
                extra_bindings: &[],
                guard: None,
                filter: filter.as_deref(),
                coords: coordinates,
                binding: *binding,
                mutable: *mutable,
                aliases: self.aliases,
                module: self.module,
                types: self.types,
                interner: self.interner,
                numeric_params: self.numeric_params,
            });
            self.errors.extend(errors);
            self.field_lane_proofs.extend(proofs);
            let mut ends = ends::Ends::for_lane(expr.id, filum.domain);
            ends.visit_block(body);
            self.errors.extend(ends.errors);
        } else {
            walk_expr(self, expr);
        }
    }
}

/// Cheap existence query for a lane loop, a reduction term body, or a scan.
/// Once found, stop descending: callers only need to know whether building alias facts is useful.
#[derive(Default)]
struct NeedsProof(bool);
impl HirVisitor for NeedsProof {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(
            expr.kind,
            HirExpressionKind::For { filum: Some(_), .. }
                | HirExpressionKind::ForLockstep {
                    thread: Some(_),
                    ..
                }
                | HirExpressionKind::Reduction { body: Some(_), .. }
                | HirExpressionKind::CarriedReduce { .. }
                | HirExpressionKind::Scan { .. }
        ) {
            self.0 = true;
        }
        if !self.0 {
            walk_expr(self, expr);
        }
    }
}

/// Coordinate analysis at function, method, entry, and other visited block boundaries.
/// Function bodies retain their parameters; nested blocks are handled by that body's proof
/// visitors rather than rebuilding alias tables without the enclosing parameter roots.
struct Scopes<'a> {
    /// Shared helper analyses; body-specific alias tables are built only if `NeedsProof` succeeds.
    module: &'a Module<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    /// Body findings in declaration/entry traversal order; none of these are warnings.
    errors: Vec<SemanticError>,
    /// Verified lane-to-storage disjointness proofs for field accesses (`#4458`).
    field_lane_proofs: FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
}
impl Scopes<'_> {
    /// Build flow-insensitive aliases once for a relevant body, then check lane nests and helper
    /// calls in standalone reduction/scan terms with the same coherent facts.
    fn check_body(
        &mut self,
        params: &[HirParam],
        numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
        body: &HirBlock,
        device: bool,
    ) {
        let mut finder = NeedsProof::default();
        finder.visit_block(body);
        if !finder.0 {
            return;
        }
        let aliases = Aliases::build(AliasInput {
            params,
            body,
            types: self.types,
            interner: self.interner,
            mode: ParamRoots::Classes,
            scan: Some(self.module),
            receiver: None,
            numeric_params,
            constants: &self.module.constants,
            struct_fields: Some(&self.module.struct_tensor_fields),
            builtin_edges: &self.module.builtin_edges,
        });
        let mut loops = Loops {
            aliases: &aliases,
            module: self.module,
            types: self.types,
            interner: self.interner,
            numeric_params,
            errors: Vec::new(),
            field_lane_proofs: FxHashMap::default(),
        };
        loops.visit_block(body);
        self.errors.extend(loops.errors);
        self.field_lane_proofs.extend(loops.field_lane_proofs);
        self.errors.extend(calls::reduction_term_errors(
            body,
            &aliases,
            self.module,
            self.types,
            self.interner,
            numeric_params,
            device,
        ));
    }
}
impl HirVisitor for Scopes<'_> {
    fn visit_block(&mut self, body: &HirBlock) {
        // This hook starts a parameterless alias scope. `check_body` delegates nested traversal
        // to other visitors, so ordinary nested blocks do not lose their enclosing parameters.
        self.check_body(&[], &FxHashMap::default(), body, false);
    }

    fn visit_function(&mut self, function: &HirFunction) {
        // Defaults execute outside the callee body; a nested block there has its own scope.
        for param in &function.params {
            if let Some(default) = &param.default {
                self.visit_expr(default);
            }
        }
        if let Some(body) = &function.body {
            let numeric_params = numeric_type_params(&function.type_params);
            self.check_body(&function.params, &numeric_params, body, function.is_kernel);
        }
    }
}

/// Validates `redde filum` placement independently of the lane-independence proof.
/// A lane records the nested-body depth at its entry: closures and reduction
/// bodies nested inside that lane cannot target it, but a lane nested inside
/// such a body is itself a valid target.
#[derive(Default)]
struct ThreadReturns {
    /// Nested-body depths captured at active lane entries; last is the nearest candidate target.
    lane_nested_depths: Vec<u32>,
    /// Closure, reduction, scan, and sort body nesting, independent of sequential-loop nesting.
    nested_body_depth: u32,
    /// Placement errors appended after all scope-level independence and helper-effect findings.
    errors: Vec<SemanticError>,
}

impl ThreadReturns {
    /// Placement failures have dedicated diagnostic IDs and need no independence-proof reason.
    fn refuse(&mut self, id: DiagnosticId, stmt: &HirStatement) {
        self.errors.push(SemanticError::from_id(
            id,
            SemanticErrorKind::TypeMismatch,
            stmt.span,
        ));
    }
}

impl HirVisitor for ThreadReturns {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For {
                filum: Some(_),
                iter,
                body,
                ..
            } => {
                // The source executes before this lane exists, so it cannot return from it.
                self.visit_expr(iter);
                self.lane_nested_depths.push(self.nested_body_depth);
                self.visit_block(body);
                self.lane_nested_depths.pop();
            }
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                guard,
                filter,
                body,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                self.lane_nested_depths.push(self.nested_body_depth);
                if let Some(guard) = guard {
                    self.visit_expr(&guard.cond);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                self.visit_block(body);
                self.lane_nested_depths.pop();
            }
            HirExpressionKind::Closure(params, _, _, body) => {
                for param in params {
                    if let Some(default) = &param.default {
                        self.visit_expr(default);
                    }
                }
                self.nested_body_depth += 1;
                self.visit_expr(body);
                self.nested_body_depth -= 1;
            }
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                body,
                identity,
                ..
            } => {
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                if let Some(body) = body {
                    self.nested_body_depth += 1;
                    self.visit_block(body);
                    self.nested_body_depth -= 1;
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                self.visit_expr(source);
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                self.nested_body_depth += 1;
                self.visit_block(body);
                self.nested_body_depth -= 1;
            }
            HirExpressionKind::CarriedReduce { init, nest, .. } => {
                self.visit_expr(init);
                self.nested_body_depth += 1;
                self.visit_expr(nest);
                self.nested_body_depth -= 1;
            }
            HirExpressionKind::Sort { source, body, .. } => {
                self.visit_expr(source);
                if let Some(body) = body {
                    self.nested_body_depth += 1;
                    self.visit_block(body);
                    self.nested_body_depth -= 1;
                }
            }
            _ => walk_expr(self, expr),
        }
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::ReturnThread(value) = &stmt.kind {
            if value.is_some() {
                self.refuse(DiagnosticId::ReturnThreadWithValue, stmt);
            } else {
                match self.lane_nested_depths.last() {
                    Some(depth) if *depth == self.nested_body_depth => {}
                    Some(_) => self.refuse(DiagnosticId::ReturnThreadInNestedBody, stmt),
                    None => self.refuse(DiagnosticId::ReturnThreadOutsideLane, stmt),
                }
            }
        }
        // Even a forbidden value may contain nested bodies with their own placement errors.
        walk_stmt(self, stmt);
    }
}

/// Check lane independence, reduction/scan helper effects, and `redde filum` placement.
///
/// Call after successful typechecking and before target-sensitive rewrites, with the HIR's own
/// type arena and interner. The semantic coordinator invokes this for every target; it does not
/// consume a previous proof or modify HIR, type facts, or symbol facts. Alias/helper/access tables
/// are local to this call; coordinate instrumentation accumulates in `work` until reset.
///
/// Returns all structured findings, not a short-circuiting `Result`. An empty vector admits the
/// checked forms under this pass's rules. Unknown facts and bounded-analysis failure cannot
/// authorize an access that needs their evidence; unproved effects are refused. Kernel legality
/// and borrow checks remain separate. Thread-return placement is traversed even when there are
/// no lane proofs to build. Findings are grouped by traversal: body independence and helper effects first, then
/// module-wide thread-return placement. This is not a globally span-sorted
/// list, and one source construct may violate more than one rule.
///
/// # Panics
///
/// May panic if HIR type IDs do not belong to `types`. Internal access collection requires a
/// nonempty loop stack, established by the lane and reduction-term entry paths.
#[doc(hidden)]
pub fn check(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
) -> Vec<SemanticError> {
    check_with_resolver(hir, types, interner, target, None, None, None)
}

/// Refuse nested groups before dependence analysis, including loop sources and helpers.
#[derive(Default)]
struct NestedGroups {
    depth: u32,
    reported_domains: FxHashSet<u32>,
    errors: Vec<SemanticError>,
}
impl HirVisitor for NestedGroups {
    fn visit_expr(&mut self, expr: &HirExpression) {
        let filum = match &expr.kind {
            HirExpressionKind::For { filum, .. } => *filum,
            HirExpressionKind::ForLockstep { thread, .. } => *thread,
            _ => None,
        };
        if let Some(filum) = filum {
            if self.depth > 0
                && filum.mode == radix_hir::HirFilumMode::Group
                && self.reported_domains.insert(filum.domain)
            {
                self.errors.push(issue(
                    DiagnosticId::LaneGroupNested,
                    expr.span,
                    "nested_group",
                ));
            }
            self.depth += 1;
        }
        walk_expr(self, expr);
        if filum.is_some() {
            self.depth -= 1;
        }
    }
}

/// Output of [`check_with_proofs`]: diagnostics plus verified field-lane
/// disjointness proofs carried forward into MIR lowering (`#4458`).
pub struct ThreadIndependenceReport {
    pub errors: Vec<SemanticError>,
    pub field_lane_proofs:
        FxHashMap<radix_hir::HirId, radix_hir::shape_obligations::FieldLaneProof>,
}

pub fn check_with_resolver(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    target: Target,
    resolver: Option<&crate::scope::Resolver>,
    lanes: Option<&crate::RadixLaneMetadata>,
    edge_policies: Option<&radix_hir::TensorEdgePolicyTable>,
) -> Vec<SemanticError> {
    check_with_proofs(hir, types, interner, target, resolver, lanes, edge_policies).errors
}

pub fn check_with_proofs(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    _target: Target,
    resolver: Option<&crate::scope::Resolver>,
    lanes: Option<&crate::RadixLaneMetadata>,
    edge_policies: Option<&radix_hir::TensorEdgePolicyTable>,
) -> ThreadIndependenceReport {
    let mut nested_groups = NestedGroups::default();
    nested_groups.visit_program(hir);
    if !nested_groups.errors.is_empty() {
        return ThreadIndependenceReport {
            errors: nested_groups.errors,
            field_lane_proofs: FxHashMap::default(),
        };
    }
    let mut module = Module::build_with_resolver(hir, types, interner, resolver, edge_policies);
    if let Some(lanes) = lanes {
        module.companions.extend(
            lanes
                .iter_backward()
                .map(|(primal, backward)| (backward.companion_def_id, primal)),
        );
    }
    let mut scopes = Scopes {
        module: &module,
        types,
        interner,
        errors: Vec::new(),
        field_lane_proofs: FxHashMap::default(),
    };
    for item in &hir.items {
        scopes.visit_item(item);
    }
    if let Some(entry) = &hir.entry {
        scopes.check_body(&[], &FxHashMap::default(), entry, false);
    }
    let mut thread_returns = ThreadReturns::default();
    thread_returns.visit_program(hir);
    scopes.errors.extend(thread_returns.errors);
    ThreadIndependenceReport {
        errors: scopes.errors,
        field_lane_proofs: scopes.field_lane_proofs,
    }
}

#[cfg(test)]
#[path = "thread_independence_proof_test.rs"]
mod proof_test;
