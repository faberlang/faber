//! Call-body analysis and alias-effect scanning for lane independence.
//!
//! The parent `thread_independence` pass supplies typed HIR, its matching type arena and interner,
//! and flow-insensitive `Aliases`. This file builds a module-local helper index and analyzes
//! eligible calls as if the callee body occurred at the call site; it does not rewrite or inline
//! HIR. Tensor parameter roots and affine parameter coordinates map into the original caller's
//! terms, including through nested helper frames. All definition IDs retain their module scope.
//!
//! Helpers are synchronous, non-streaming `@ nucleum` functions or struct methods with bodies,
//! regardless of visibility or entry/fragment role. Same-module ordinary functions with bodies
//! are also candidates when called from a lane body; their bodies undergo exactly the same
//! caller-relative proof. This eligibility test does not prove kernel legality or validate an
//! error channel. The parent coordinator runs that separate legality check later. Foreign
//! `ignotum` callees, opaque calls, runtime-dispatched methods, recursion, unsupported argument
//! binding, and excessive inline depth produce named refusals rather than supplying missing proof
//! evidence. Declines accumulate in `BodyProof::errors`; accesses remain in its temporary access
//! table for the parent's storage/coordinate checks.
//!
//! Methods resolve by receiver struct and method name. A method frame maps `ego` and tensor
//! instance-field roots to the receiver and its held storage. Root overlap is checked explicitly
//! because a receiver field and a spelled argument can reach the same tensor even when their
//! source places differ. This is a conservative root test, not a proof of disjoint subviews.
//!
//! Standalone reduction and scan terms reuse the call analysis with their own binders and locals
//! as the owned set; the typechecker owns the rest of each term's effect rules. Outside lane
//! bodies, `EffectScan` instead identifies argument storage that a named call may disturb, or
//! marks opaque effects that invalidate whole-body alias trust. Helper inertness means only
//! preservation of alias facts, not absence of element writes or other device effects.
//!
//! Call/access collection requires an active loop context, supplied by the parent lane proof or
//! by the synthetic reduction-term context here. These routines update temporary proof state,
//! diagnostics, and the parent's coordinate-work instrumentation, with no file access or process
//! execution. Exit-statement rules live in `ends.rs`; final lane admission and alias propagation
//! remain in the parent module.

use super::{
    AliasInput, Aliases, BodyProof, Coordinate, Facts, LoopCtx, Owned, ParamRoots, Root,
    StructTensorField, coordinate, is_access_intrinsic, is_aggregate, is_owned_root,
    numeric_type_params, param_root,
};
use crate::passes::kernel_legality::struct_def_from_type;
use crate::{Primitive, SemanticError, SemanticErrorKind, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirItemKind,
    HirModule, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Symbol};

enum ImportedHelper {
    Proven(usize),
    Refused,
}

impl ImportedHelper {
    fn from_proof(proof: Option<&crate::file_interface::DeviceSourceHelper>) -> Self {
        proof.map_or(Self::Refused, |helper| Self::Proven(helper.depth()))
    }
}

fn ordinary_import_call(
    resolver: &crate::scope::Resolver,
    callee: &HirExpression,
) -> Option<ImportedHelper> {
    match &callee.kind {
        HirExpressionKind::Path(def) => {
            let (path, member) = resolver.selective_function_import(*def)?;
            resolver
                .namespace_file_device_contract_canonical(path, member)
                .is_none()
                .then(|| ImportedHelper::from_proof(resolver.selective_source_helper(*def)))
        }
        HirExpressionKind::Field(object, member) => {
            ordinary_import_method(resolver, object, *member)
        }
        _ => None,
    }
}

fn ordinary_import_method(
    resolver: &crate::scope::Resolver,
    receiver: &HirExpression,
    member: Symbol,
) -> Option<ImportedHelper> {
    let namespace = resolver.call_namespace(receiver)?;
    resolver
        .namespace_file_device_contract_canonical(namespace, member)
        .is_none()
        .then(|| ImportedHelper::from_proof(resolver.namespace_source_helper(namespace, member)))
}

/// Maximum number of simultaneously active helper frames in this proof.
/// A call that would exceed this depth reports `inline_depth_exceeded`;
/// this bound does not prescribe a backend's inlining policy.
pub(super) const MAX_INLINE_DEPTH: usize = 8;

/// The diagnostic ID a reduction term reports: the thread issue is about loops.
const REDUCTION_EFFECT_ISSUE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::ReductionBodyEffect;

/// What an instance-method callee takes from its receiver.
pub(super) struct Receiver {
    /// `ego` in the body is the path to the class definition.
    pub(super) ego: DefId,
    /// Tensor-typed instance fields, by name; the field definition is the
    /// root a body access through `ego.<field>` carries.
    pub(super) fields: Vec<(Symbol, DefId)>,
}

/// One inlinable callee and the facts its analysis reuses at every call.
pub(super) struct Helper<'a> {
    /// The callee's signature and body; a body is required for a helper to
    /// exist at all.
    function: &'a HirFunction,
    /// Set for an instance method.
    receiver: Option<Receiver>,
    /// The callee's own alias equations, built in per-parameter root mode.
    aliases: Aliases,
    /// Defs one call owns: body locals and non-aggregate parameters.
    owned: FxHashSet<DefId>,
    /// Numeric-constrained generic parameters (`float F`, `signed I`, `unsigned U`)
    /// of this helper, which are scalar values rather than aliasing aggregates.
    numeric_params: FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Whether a call can leave the caller's alias facts as they were: the
    /// body rebinds no parameter, stores into no field of parameter storage,
    /// and calls only inert helpers.
    inert: bool,
}

/// The inlinable callees of one module, keyed by definition.
pub(super) struct Module<'a> {
    /// Every inlinable callee by its definition; instance methods are
    /// reached through `methods` as well.
    helpers: FxHashMap<DefId, Helper<'a>>,
    /// Instance methods by (class, name): the static resolution of a method
    /// call, whether or not the method is a kernel.
    methods: FxHashMap<(DefId, Symbol), DefId>,
    /// Every top-level function in this module, for transitive host-callable purity checks.
    all_functions: FxHashMap<DefId, &'a HirFunction>,
    /// Generated companion identity to its local primal for conservative effect analysis.
    pub(super) companions: FxHashMap<DefId, DefId>,
    /// Every struct instance method in this module with its owning struct DefId.
    all_struct_methods: FxHashMap<DefId, (&'a HirFunction, DefId)>,
    /// Optional resolver from the same analysis, used to classify imports and builtins.
    resolver: Option<&'a crate::scope::Resolver>,
    /// Module-level `const` definitions (immutable read-only storage).
    pub(super) constants: FxHashSet<DefId>,
    /// Builtin policy calls from typechecking; custom and deferred calls remain unproved.
    pub(super) builtin_edges: FxHashSet<radix_hir::HirId>,
    /// Non-static tensor fields per struct definition (local and imported).
    pub(super) struct_tensor_fields: FxHashMap<DefId, Vec<StructTensorField>>,
}

impl<'a> Module<'a> {
    #[allow(dead_code)]
    pub(super) fn build(hir: &'a HirModule, types: &TypeTable, interner: &Interner) -> Self {
        Self::build_with_resolver(hir, types, interner, None, None)
    }

    /// Index eligible function items and struct methods from one typed module.
    ///
    /// HIR, `types`, and `interner` must share an analysis. Each helper borrows its
    /// body and owns its per-parameter alias equations and owned-def set. Method
    /// lookup also indexes non-helper methods so resolution can refuse them.
    /// Inertness is settled over direct helper calls before the table is returned;
    /// a module without eligible bodies yields an empty helper map. No HIR changes.
    ///
    /// # Panics
    ///
    /// May panic if a visited type or symbol ID is out of bounds in its arena.
    pub(super) fn build_with_resolver(
        hir: &'a HirModule,
        types: &TypeTable,
        interner: &Interner,
        resolver: Option<&'a crate::scope::Resolver>,
        edge_policies: Option<&radix_hir::TensorEdgePolicyTable>,
    ) -> Self {
        let builtin_edges: FxHashSet<_> = edge_policies
            .into_iter()
            .flat_map(|table| table.calls.iter())
            .filter_map(|(id, policy)| {
                matches!(policy, radix_hir::ResolvedTensorEdgePolicy::Builtin(_)).then_some(*id)
            })
            .collect();
        let mut helpers = FxHashMap::default();
        let mut methods = FxHashMap::default();
        let mut all_functions = FxHashMap::default();
        let mut all_struct_methods = FxHashMap::default();
        let constants: FxHashSet<DefId> = hir
            .items
            .iter()
            .filter_map(|item| match &item.kind {
                HirItemKind::Constant(konst) if konst.statica.is_some() => Some(item.def_id),
                _ => None,
            })
            .collect();
        let mut struct_tensor_fields = FxHashMap::default();
        for item in &hir.items {
            if let HirItemKind::Struct(strukt) = &item.kind {
                let fields: Vec<StructTensorField> = strukt
                    .fields
                    .iter()
                    .filter(|field| !field.is_static() && is_tensor_typed(types, field.ty))
                    .map(|field| StructTensorField {
                        name: field.name,
                        ty: field.ty,
                        mutable: field.modifier == Some(radix_syntax::FieldModifier::Mut)
                            || types.is_mut_view(field.ty),
                    })
                    .collect();
                if !fields.is_empty() {
                    struct_tensor_fields.insert(item.def_id, fields);
                }
            }
        }
        if let Some(resolver) = resolver {
            for (def_id, fields, _, _) in resolver.imported_file_structs() {
                let tensor_fields: Vec<StructTensorField> = fields
                    .iter()
                    .filter(|field| {
                        field.modifier != Some(radix_syntax::FieldModifier::Const)
                            && is_tensor_typed(types, field.ty)
                    })
                    .map(|field| StructTensorField {
                        name: field.name,
                        ty: field.ty,
                        mutable: field.modifier == Some(radix_syntax::FieldModifier::Mut)
                            || types.is_mut_view(field.ty),
                    })
                    .collect();
                if !tensor_fields.is_empty() {
                    struct_tensor_fields.insert(def_id, tensor_fields);
                }
            }
        }
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(function) => {
                    all_functions.insert(item.def_id, function.as_ref());
                    add_helper(
                        &mut helpers,
                        item.def_id,
                        function,
                        None,
                        true,
                        types,
                        interner,
                        &constants,
                        &struct_tensor_fields,
                        &builtin_edges,
                    );
                }
                HirItemKind::Struct(strukt) => {
                    for method in &strukt.methods {
                        // HIR carries no receiver mode (lowering leaves it `None`
                        // for every method): every genus method is an instance
                        // method, reached through its receiver.
                        methods.insert((item.def_id, method.func.name), method.def_id);
                        all_struct_methods.insert(method.def_id, (&method.func, item.def_id));
                        let receiver = Receiver {
                            ego: item.def_id,
                            fields: strukt
                                .fields
                                .iter()
                                .filter(|field| {
                                    !field.is_static() && is_tensor_typed(types, field.ty)
                                })
                                .map(|field| (field.name, field.def_id))
                                .collect(),
                        };
                        add_helper(
                            &mut helpers,
                            method.def_id,
                            &method.func,
                            Some(receiver),
                            false,
                            types,
                            interner,
                            &constants,
                            &struct_tensor_fields,
                            &builtin_edges,
                        );
                    }
                }
                _ => {}
            }
        }
        let calls = mark_inert(&mut helpers, types, interner);
        // Inertness is a whole-graph property: a helper that calls a
        // non-inert helper must itself become non-inert, transitively.
        settle_inert(&mut helpers, &calls);
        Self {
            helpers,
            methods,
            all_functions,
            companions: FxHashMap::default(),
            all_struct_methods,
            resolver,
            constants,
            builtin_edges,
            struct_tensor_fields,
        }
    }

    /// The method a call `receiver.name(..)` is statically bound to, or why
    /// it is not.
    fn resolve_method(
        &self,
        receiver: &HirExpression,
        name: Symbol,
        types: &TypeTable,
    ) -> Resolved<'_, 'a> {
        let Some(ty) = receiver.ty else {
            return Resolved::Opaque;
        };
        if is_dispatched_at_run_time(types, ty) {
            return Resolved::Dynamic;
        }
        let Some(def) = struct_def_from_type(ty, types)
            .and_then(|class| self.methods.get(&(class, name)))
            .copied()
        else {
            return Resolved::Opaque;
        };
        self.helpers
            .get(&def)
            .map_or(Resolved::Opaque, |helper| Resolved::Helper(def, helper))
    }

    /// Whether this module proved that `def` preserves caller alias facts.
    /// Missing definitions return `false`; `true` still permits tensor-element
    /// writes, which do not change which storage an alias denotes.
    pub(super) fn is_inert(&self, def: DefId) -> bool {
        self.helpers.get(&def).is_some_and(|helper| helper.inert)
    }
}

/// How a method call resolves.
enum Resolved<'m, 'a> {
    /// A module-local eligible body, borrowed together with its definition identity.
    Helper(DefId, &'m Helper<'a>),
    /// Dispatched on a contract or a type parameter: no one body to look through.
    Dynamic,
    /// Not a kernel method of this module (a host method, a function-valued
    /// field, an imported class).
    Opaque,
}

/// Register one callable as a helper if it qualifies: an inlinable kernel, or (for a top-level
/// function) a synchronous ordinary function, with a body. Its own locals and non-aggregate
/// parameters join the owned-def set (a call owns them for the loop it runs in), and its alias
/// equations are built in per-parameter root mode so a call site can map each parameter root to
/// an argument's storage.
#[allow(clippy::too_many_arguments)]
fn add_helper<'a>(
    helpers: &mut FxHashMap<DefId, Helper<'a>>,
    def: DefId,
    function: &'a HirFunction,
    receiver: Option<Receiver>,
    allow_ordinary: bool,
    types: &TypeTable,
    interner: &Interner,
    constants: &FxHashSet<DefId>,
    struct_tensor_fields: &FxHashMap<DefId, Vec<StructTensorField>>,
    builtin_edges: &FxHashSet<radix_hir::HirId>,
) {
    let Some(body) = &function.body else {
        // A declaration without a body (an extern, an imported shape) has
        // nothing to look through.
        return;
    };
    if !(is_inlinable_kernel(function) || allow_ordinary && is_inlinable_ordinary(function)) {
        return;
    }
    let mut owned = Owned::default();
    owned.visit_block(body);
    let numeric_params = numeric_type_params(&function.type_params);
    // Parameters of non-aggregate type join the owned set: their value is
    // the callee's own for the call. Aggregate parameters (tensors,
    // containers, genus) may alias caller storage and stay out.
    owned.defs.extend(
        function
            .params
            .iter()
            .filter(|param| !is_aggregate(types, param.ty, &numeric_params))
            .map(|param| param.def_id),
    );
    let aliases = Aliases::build(AliasInput {
        params: &function.params,
        body,
        types,
        interner,
        mode: ParamRoots::PerParam,
        scan: None,
        receiver: receiver.as_ref(),
        numeric_params: &numeric_params,
        constants,
        struct_fields: Some(struct_tensor_fields),
        builtin_edges,
    });
    helpers.insert(
        def,
        Helper {
            function,
            receiver,
            aliases,
            owned: owned.defs,
            numeric_params,
            inert: false,
        },
    );
}

/// Mark every helper whose own body cannot disturb its caller's alias facts
/// and return the helpers each one calls.
fn mark_inert(
    helpers: &mut FxHashMap<DefId, Helper<'_>>,
    types: &TypeTable,
    interner: &Interner,
) -> FxHashMap<DefId, Vec<DefId>> {
    let defs: FxHashSet<DefId> = helpers.keys().copied().collect();
    let mut calls = FxHashMap::default();
    for (def, helper) in helpers.iter_mut() {
        let Some(body) = &helper.function.body else {
            continue;
        };
        let mut reach = Reach {
            aliases: &helper.aliases,
            params: helper
                .function
                .params
                .iter()
                .map(|p| p.def_id)
                .chain(helper.receiver.iter().map(|receiver| receiver.ego))
                .collect(),
            helpers: &defs,
            types,
            interner,
            numeric_params: &helper.numeric_params,
            disturbs: false,
            calls: Vec::new(),
        };
        reach.visit_block(body);
        helper.inert = !reach.disturbs;
        calls.insert(*def, reach.calls);
    }
    calls
}

/// A helper that calls a non-inert helper is not inert; a cycle of inert
/// helpers stays inert (recursion is declined where it is analysed).
fn settle_inert(helpers: &mut FxHashMap<DefId, Helper<'_>>, calls: &FxHashMap<DefId, Vec<DefId>>) {
    loop {
        let stale: Vec<DefId> = calls
            .iter()
            .filter(|(def, called)| {
                helpers[*def].inert && called.iter().any(|callee| !helpers[callee].inert)
            })
            .map(|(def, _)| *def)
            .collect();
        if stale.is_empty() {
            return;
        }
        for def in stale {
            if let Some(helper) = helpers.get_mut(&def) {
                helper.inert = false;
            }
        }
    }
}

/// What a helper body can do to alias facts outside it.
struct Reach<'a> {
    /// The helper's own alias equations.
    aliases: &'a Aliases,
    /// The helper's parameters (and `ego` for a method): the definitions a
    /// store through which reaches the caller.
    params: FxHashSet<DefId>,
    /// The module's helper definitions, to tell helper calls from others.
    helpers: &'a FxHashSet<DefId>,
    types: &'a TypeTable,
    interner: &'a Interner,
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// Set once the body does anything the caller's facts would have to
    /// survive rather than recompute.
    disturbs: bool,
    /// Helper definitions the body calls (candidates for the inert graph).
    calls: Vec<DefId>,
}

impl Reach<'_> {
    /// Element stores change no alias fact. Rebinding a parameter writes
    /// through to the caller's variable; a field store changes the field
    /// facts of its object's roots, which only a helper-local root keeps
    /// out of the caller's reach.
    fn store(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Path(def) => self.disturbs |= self.params.contains(def),
            HirExpressionKind::Field(object, _) => {
                let facts = self.aliases.facts(object, self.types, self.interner);
                self.disturbs |= facts.unknown
                    || facts.storage.is_empty()
                    || facts.storage.iter().any(|storage| {
                        matches!(storage.root, Root::Def(def) if self.params.contains(&def))
                    });
            }
            _ => {}
        }
    }
}

impl HirVisitor for Reach<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc) = &stmt.kind {
            self.store(&inc.target);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. } => self.store(target),
            // A helper-to-helper call is inert iff the callee turns out
            // inert (settled later); any other callee is opaque here.
            HirExpressionKind::Call(callee, ..) => match &callee.kind {
                HirExpressionKind::Path(def) if self.helpers.contains(def) => self.calls.push(*def),
                _ => self.disturbs = true,
            },
            // Each of these can change alias facts the caller observes:
            // opening a conversation (`ad`), writing existing storage
            // (`⇇`), awaiting (`reddet`/`exspecta`), capturing a closure, or
            // a routed conversion. One is enough to forfeit inertness.
            HirExpressionKind::Route { .. }
            | HirExpressionKind::CopyInto { .. }
            | HirExpressionKind::ReturnAwait(_)
            | HirExpressionKind::Await(_)
            | HirExpressionKind::Closure(..)
            | HirExpressionKind::Conversion { route: Some(_), .. } => self.disturbs = true,
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if !is_access_intrinsic(
                    receiver,
                    *name,
                    args.len(),
                    self.types,
                    self.interner,
                    self.numeric_params,
                ) && !super::is_construct_call(receiver, *name, args.len(), self.interner) =>
            {
                self.disturbs = true;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Whether the callable's role and posture permit call-body analysis.
///
/// Requires the kernel bit and rejects both legacy async/generator flags and
/// async/stream postures. Visibility, body presence, parameter types, and error
/// channels are not checked here: `add_helper` requires a body, and typechecking
/// and kernel legality retain their own obligations. This predicate is also
/// reused by typechecking's callable collection; it is not a device-safety proof.
pub fn is_inlinable_kernel(function: &HirFunction) -> bool {
    function.is_kernel
        && !function.is_async
        && !function.posture.is_async()
        && !function.is_generator
        && !function.posture.is_stream()
}

/// Whether a top-level ordinary callable can be considered for caller-relative helper proof.
/// This deliberately admits only host-role functions with the same synchronous posture bounds
/// as kernel helpers; safety comes from analyzing the complete body at each call.
fn is_inlinable_ordinary(function: &HirFunction) -> bool {
    !function.is_kernel
        && !function.is_async
        && !function.posture.is_async()
        && !function.is_generator
        && !function.posture.is_stream()
}

/// A bare tensor or domain-indexed field (through an access marker): the field
/// types that carry a backing storage root of their own.
fn is_tensor_typed(types: &TypeTable, ty: TypeId) -> bool {
    let (_, inner) = types.peel_access_marker(ty);
    matches!(types.get(inner), Type::Tensor(_, _) | Type::Field { .. })
}

/// Whether the receiver's type is a foreign value (`ignotum`): a method called
/// on it is a host effect with no Faber body to look through.
fn is_foreign_callee(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| matches!(types.get(ty), Type::Primitive(Primitive::Unknown)))
}

/// A receiver typed by a contract or a type parameter: which body a call
/// reaches is decided at run time (or per instantiation), not here.
fn is_dispatched_at_run_time(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Interface(_) | Type::Param(_) => true,
        Type::Ref(_, inner) | Type::Alias(_, inner) => is_dispatched_at_run_time(types, *inner),
        Type::Applied(base, _) => is_dispatched_at_run_time(types, *base),
        _ => false,
    }
}

/// A helper being analysed as inlined at one call site.
pub(super) struct Frame<'a> {
    /// The inlined callee, for the recursion check.
    callee: DefId,
    /// The callee's own alias equations: the terms a body access starts
    /// from before `roots` maps it back into the caller's.
    aliases: &'a Aliases,
    /// Callee tensor parameter -> storage of the argument, already in the
    /// terms of the body that owns the loop.
    roots: FxHashMap<Root, Facts>,
    /// Callee parameter -> coordinate of its argument in the same terms;
    /// `None` when the argument is not a coordinate. Parameters are immutable,
    /// so a body never changes the value a parameter names.
    coords: FxHashMap<DefId, Option<Coordinate>>,
    /// Numeric-constrained generic parameters of the inlined callee.
    pub(super) numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
}

impl<'a> BodyProof<'a> {
    /// The helper frame resets read suppression; all other visitor state is shared.
    fn with_helper_scope(&mut self, frame: Frame<'a>, visit: impl FnOnce(&mut Self)) {
        self.scope.enter_helper(frame);
        visit(self);
        self.scope.exit_helper();
    }

    /// Borrow the innermost helper's alias equations, or the original body's
    /// equations when no call frame is active. These are callee-local facts;
    /// `facts_of` performs the additional mapping back to caller roots.
    pub(super) fn current(&self) -> &'a Aliases {
        self.scope
            .current()
            .map_or(self.aliases, |frame| frame.aliases)
    }

    /// Storage facts of `expr`, in the terms of the body that owns the loop:
    /// a helper's parameter roots become the storage of the arguments.
    pub(super) fn facts_of(&self, expr: &HirExpression) -> Facts {
        let Some(frame) = self.scope.current() else {
            return self.aliases.facts(expr, self.types, self.interner);
        };
        let facts = frame.aliases.facts(expr, self.types, self.interner);
        super::substitute_roots(facts, &frame.roots)
    }

    /// Map coordinate components into the original loop's terms.
    /// Returns `None` for an unmapped parameter, an unproved argument coordinate,
    /// or checked arithmetic overflow. With no active frame the vector is unchanged;
    /// an empty input succeeds as an empty vector even within a helper.
    pub(super) fn map_coords(&self, coords: Vec<Coordinate>) -> Option<Vec<Coordinate>> {
        let Some(frame) = self.scope.current() else {
            return Some(coords);
        };
        coords
            .into_iter()
            .map(|coord| substitute(frame, coord, &[], &[]))
            .collect()
    }

    /// Map a read's coordinate components into the original loop's terms,
    /// preserving a helper-local counted suffix: a term whose variable is
    /// absent from the frame (so not a parameter) survives with its
    /// coefficient iff it is a live serial binder in `preserved` and names
    /// neither an enclosing lane coordinate nor a caller variable already
    /// bound by an argument coordinate (`forbidden`). A parameter bound to
    /// no coordinate, a non-serial absent variable, a colliding preserved
    /// variable, or checked overflow still fails the whole vector closed.
    /// Writes and argument-coordinate mapping keep [`Self::map_coords`].
    pub(super) fn map_read_coords(
        &self,
        coords: Vec<Coordinate>,
        preserved: &[DefId],
        lane_vars: &[DefId],
    ) -> Option<Vec<Coordinate>> {
        let Some(frame) = self.scope.current() else {
            return Some(coords);
        };
        let mut forbidden: Vec<DefId> = lane_vars.to_vec();
        for argument in frame.coords.values().flatten() {
            for (variable, _) in &argument.terms {
                if !forbidden.contains(variable) {
                    forbidden.push(*variable);
                }
            }
        }
        coords
            .into_iter()
            .map(|coord| substitute(frame, coord, preserved, &forbidden))
            .collect()
    }

    /// A call in a body under proof. A helper is analysed as inlined; a
    /// foreign callee is a host effect; any other callee is an unproved
    /// effect. Declines are accumulated and children are still inspected.
    /// The caller must have installed an active loop context and supply the
    /// original call expression for refusal spans and fallback traversal.
    ///
    /// # Panics
    ///
    /// Panics if a successfully bound helper has no active loop context.
    pub(super) fn call(
        &mut self,
        expr: &HirExpression,
        callee: &HirExpression,
        args: &[HirCallArg],
    ) {
        let module = self.module;
        if is_foreign_callee(callee.ty, self.types) {
            return self.decline_call(expr, "foreign_call_effect");
        }
        if let Some(helper) = module
            .resolver
            .and_then(|resolver| ordinary_import_call(resolver, callee))
        {
            return self.check_imported_helper(expr, args, helper);
        }
        let helper = match &callee.kind {
            HirExpressionKind::Path(def) => module.helpers.get(def).map(|helper| (*def, helper)),
            _ => None,
        };
        let Some((def, helper)) = helper else {
            return self.decline_call(expr, "unproved_call_effect");
        };
        // A method is called through its receiver, never by path.
        if helper.receiver.is_some() {
            return self.decline_call(expr, "unproved_call_effect");
        }
        self.inline(expr, def, helper, None, args);
    }

    /// A method call in a body under proof. The receiver's type binds it to
    /// one method; that method is analysed as inlined with `ego` mapped to the
    /// receiver. A call that binds to no kernel method is an unproved effect;
    /// contract/type-parameter dispatch has the separate `dynamic_dispatch` reason.
    /// The active-loop and original-expression requirements are the same as for `call`.
    ///
    /// # Panics
    ///
    /// Panics if a successfully bound helper has no active loop context.
    pub(super) fn method_call(
        &mut self,
        expr: &HirExpression,
        receiver: &HirExpression,
        name: Symbol,
        args: &[HirCallArg],
    ) {
        let module = self.module;
        if is_foreign_callee(receiver.ty, self.types) {
            return self.decline_call(expr, "foreign_call_effect");
        }
        if let Some(helper) = module
            .resolver
            .and_then(|resolver| ordinary_import_method(resolver, receiver, name))
        {
            return self.check_imported_helper(expr, args, helper);
        }
        match module.resolve_method(receiver, name, self.types) {
            Resolved::Helper(def, helper) => self.inline(expr, def, helper, Some(receiver), args),
            Resolved::Dynamic => self.decline_call(expr, "dynamic_dispatch"),
            Resolved::Opaque => self.decline_call(expr, "unproved_call_effect"),
        }
    }

    fn check_imported_helper(
        &mut self,
        expr: &HirExpression,
        args: &[HirCallArg],
        helper: ImportedHelper,
    ) {
        match helper {
            ImportedHelper::Refused => self.decline_call(expr, "imported_helper_not_inlinable"),
            ImportedHelper::Proven(depth)
                if self.scope.frames.len() + depth
                    > crate::passes::kernel_eligibility::MAX_SOURCE_HELPER_FRAMES =>
            {
                self.decline_call(expr, "inline_depth_exceeded");
            }
            // A record value is passed as a binding, not a tensor read. Like local helper
            // arguments, its evaluating expressions (including index accesses) still run here.
            ImportedHelper::Proven(_) => self.visit_arguments(args),
        }
    }

    /// Whether the call `receiver.name(..)` resolves to a kernel method this
    /// pass looks through.
    pub(super) fn is_method_helper(&self, receiver: &HirExpression, name: Symbol) -> bool {
        matches!(
            self.module.resolve_method(receiver, name, self.types),
            Resolved::Helper(..)
        )
    }

    /// Analyse the call to helper `def` as if its body stood at `expr`:
    /// bind each parameter to its argument's facts, refuse the shapes the
    /// mapping cannot judge (arity mismatch, spread or named arguments,
    /// recursion, the depth bound, overlapping receiver roots), then walk
    /// the callee body under the caller's rules with reads recorded.
    fn inline(
        &mut self,
        expr: &HirExpression,
        def: DefId,
        helper: &'a Helper<'a>,
        receiver: Option<&HirExpression>,
        args: &[HirCallArg],
    ) {
        let function = helper.function;
        // Spread or named arguments defeat the positional parameter map.
        if args.len() != function.params.len()
            || args.iter().any(|arg| arg.spread || arg.name.is_some())
        {
            return self.decline_call(expr, "unproved_call_effect");
        }
        // The same callee already on the frame stack would inline its own
        // (still unfinished) body: that is recursion, not a bigger body.
        if self.scope.frames.iter().any(|frame| frame.callee == def) {
            return self.decline_call(expr, "recursive_call");
        }
        if self.scope.frames.len() >= MAX_INLINE_DEPTH {
            return self.decline_call(expr, "inline_depth_exceeded");
        }
        let frame = self.bind_arguments(def, helper, receiver, args);
        // A method call must also keep its receiver's roots disjoint from
        // its arguments': the body walk cannot see through the receiver's
        // fields the way it can see two spelled arguments.
        if receiver.is_some() && self.roots_overlap(helper, &frame) {
            return self.decline_call(expr, "overlapping_call_arguments");
        }
        if let Some(receiver) = receiver
            && !self.skip_arguments
        {
            self.receiver(receiver);
        }
        self.visit_arguments(args);
        let owner = *self.stack.last().expect("inside a filum loop");
        // The callee's owned defs (its locals, its non-aggregate
        // parameters) belong to the loop the call runs in, so its stores to
        // them stay free.
        self.loops[owner].owned.extend(helper.owned.iter().copied());
        // Alias and numeric-parameter selection follows the helper frame;
        // read suppression resets. Loops, bounds, ranges, module/type context,
        // argument policy, handler depth, accesses and diagnostics are shared.
        self.with_helper_scope(frame, |proof| {
            if let Some(body) = &function.body {
                proof.visit_block(body);
            }
        });
    }

    /// Record the decline for `reason`, then keep walking `expr`'s
    /// subexpressions: an unproved callee still has arguments whose own
    /// accesses need judging.
    fn decline_call(&mut self, expr: &HirExpression, reason: &str) {
        self.decline(expr.span, reason);
        walk_expr(self, expr);
    }

    /// Build the frame for one call: each tensor parameter root maps to its
    /// argument's storage facts, each parameter to its argument's coordinate,
    /// and for a method the receiver's `ego` and tensor fields map to the
    /// receiver expression and its projected fields.
    fn bind_arguments(
        &self,
        callee: DefId,
        helper: &'a Helper<'a>,
        receiver: Option<&HirExpression>,
        args: &[HirCallArg],
    ) -> Frame<'a> {
        let mut roots = FxHashMap::default();
        let mut coords = FxHashMap::default();
        let mut shared = None;
        for (param, arg) in helper.function.params.iter().zip(args) {
            if let Some(root) = param_root(param, self.types, ParamRoots::PerParam, &mut shared) {
                roots.insert(root, self.facts_of(&arg.expr));
            } else if !matches!(param.mode, HirParamMode::From)
                && !self.types.is_own_view(param.ty)
                && let Some(struct_def) = struct_def_from_type(param.ty, self.types)
                && let Some(tensor_fields) = self.module.struct_tensor_fields.get(&struct_def)
            {
                roots.insert(Root::Def(param.def_id), self.facts_of(&arg.expr));
                for field in tensor_fields {
                    let held = HirExpression {
                        id: arg.expr.id,
                        kind: HirExpressionKind::Field(Box::new(arg.expr.clone()), field.name),
                        ty: None,
                        span: arg.expr.span,
                    };
                    roots.insert(
                        Root::ParamField(param.def_id, field.name),
                        self.facts_of(&held),
                    );
                }
            }
            let coord = coordinate(self.current(), &arg.expr)
                .and_then(|coord| self.map_coords(vec![coord])?.pop());
            coords.insert(param.def_id, coord);
        }
        if let (Some(model), Some(receiver)) = (&helper.receiver, receiver) {
            roots.insert(Root::Def(model.ego), self.facts_of(receiver));
            for (name, field) in &model.fields {
                // Synthesize `receiver.<field>` to read the storage the
                // receiver holds in that field; the synthesized node keeps
                // the receiver's id and span so declines point somewhere.
                let held = HirExpression {
                    id: receiver.id,
                    kind: HirExpressionKind::Field(Box::new(receiver.clone()), *name),
                    ty: None,
                    span: receiver.span,
                };
                roots.insert(Root::Def(*field), self.facts_of(&held));
            }
        }
        Frame {
            callee,
            aliases: &helper.aliases,
            roots,
            coords,
            numeric_params: &helper.numeric_params,
        }
    }

    /// Two roots a method call receives name the same storage and one of them
    /// is writable: the receiver's tensor fields, and the tensor parameters
    /// that are not shared (`de`, `ref`). Unknown or empty facts do not count
    /// here; an access through them declines where it is analysed.
    fn roots_overlap(&self, helper: &Helper<'_>, frame: &Frame<'_>) -> bool {
        let mut roots: Vec<(&Facts, bool)> = Vec::new();
        if let Some(model) = &helper.receiver {
            for (_, field) in &model.fields {
                roots.extend(
                    frame
                        .roots
                        .get(&Root::Def(*field))
                        .map(|facts| (facts, true)),
                );
            }
        }
        for param in &helper.function.params {
            let shared =
                matches!(param.mode, HirParamMode::Ref) || self.types.is_ref_view(param.ty);
            if let Some(facts) = frame.roots.get(&Root::Def(param.def_id)) {
                roots.push((facts, !shared));
            }
            if let Some(struct_def) = struct_def_from_type(param.ty, self.types)
                && let Some(tensor_fields) = self.module.struct_tensor_fields.get(&struct_def)
            {
                for field in tensor_fields {
                    if let Some(facts) =
                        frame.roots.get(&Root::ParamField(param.def_id, field.name))
                    {
                        roots.push((facts, !shared && field.mutable));
                    }
                }
            }
        }
        roots
            .iter()
            .enumerate()
            .any(|(index, (left, left_writable))| {
                roots[index + 1..].iter().any(|(right, right_writable)| {
                    (*left_writable || *right_writable)
                        && left
                            .storage
                            .iter()
                            .any(|a| right.storage.iter().any(|b| a.root == b.root))
                })
            })
    }

    /// The argument expressions run in the caller before the body does. A
    /// storage-typed argument is a binding, not a read: the helper's own
    /// accesses through the parameter are the reads.
    fn visit_arguments(&mut self, args: &[HirCallArg]) {
        if self.skip_arguments {
            return;
        }
        for arg in args {
            let suppressed = self.is_storage(arg.expr.ty);
            self.with_read_scope(suppressed, |proof| proof.visit_expr(&arg.expr));
        }
    }
}

/// Each coordinate with its frame parameters replaced by the argument's
/// coordinate: `c · p + rest` becomes `c · (argument) + rest`, folding
/// constants into the offset. A term absent from the frame is kept as its
/// own scaled variable only when `preserved` names it (a live serial
/// binder, read path only) and `forbidden` does not; `map_coords` passes
/// both empty, so every absent variable fails there. Returns `None` for a
/// missing or unproved coordinate binding, a refused preserved variable,
/// or checked affine-arithmetic overflow; the enclosing proof decides the
/// refusal.
fn substitute(
    frame: &Frame<'_>,
    coord: Coordinate,
    preserved: &[DefId],
    forbidden: &[DefId],
) -> Option<Coordinate> {
    let mut result = Coordinate::constant(coord.offset);
    for (variable, coefficient) in coord.terms {
        match frame.coords.get(&variable) {
            Some(argument) => {
                let argument = argument.as_ref()?;
                result = result.plus(&argument.clone().scaled(coefficient)?)?;
            }
            None if preserved.contains(&variable) && !forbidden.contains(&variable) => {
                result = result.plus(&Coordinate::variable(variable).scaled(coefficient)?)?;
            }
            None => return None,
        }
    }
    Some(result)
}

// ---------------------------------------------------------------------------
// Reduction terms
// ---------------------------------------------------------------------------

/// Check helper effects in reduction and scan terms outside lane bodies.
///
/// The typechecker must already have checked each term's own effect rules.
/// `body`, `aliases`, `module`, `types`, and `interner` must share definition and
/// arena identities. Each term gets its binders and locals as owned definitions;
/// helper bodies may write only storage owned by that term. Lane bodies are left
/// to the parent's loop proof, but their iteration sources are still visited.
///
/// Returns accumulated `reducta_body_effect` errors, including bounded-call
/// refusals and `captured_mut_host` for unproved or non-owned helper writes.
/// Empty output means this supplementary check found no refusal, not that all
/// reduction typing or purity obligations have been checked here. No input changes.
pub(super) fn reduction_term_errors(
    body: &HirBlock,
    aliases: &Aliases,
    module: &Module<'_>,
    types: &TypeTable,
    interner: &Interner,
    numeric_params: &FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    device: bool,
) -> Vec<SemanticError> {
    let mut scan = ReductionTerms {
        aliases,
        module,
        types,
        interner,
        numeric_params,
        device,
        errors: Vec::new(),
    };
    scan.visit_block(body);
    scan.errors
}

/// Finds standalone term bodies while avoiding lane bodies owned by the parent proof.
struct ReductionTerms<'a> {
    /// Alias equations of the function whose body is scanned.
    aliases: &'a Aliases,
    /// The module's inlinable callees.
    module: &'a Module<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    device: bool,
    /// Accumulated call-analysis refusals and writes outside a term's owned storage.
    errors: Vec<SemanticError>,
}

impl HirVisitor for ReductionTerms<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // A thread body is the loop proof's: its reductions fold inside
            // the iteration and see their helper calls there.
            HirExpressionKind::For {
                filum: Some(_),
                iter,
                ..
            } => self.visit_expr(iter),
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                ..
            } => sources.iter().for_each(|source| self.visit_expr(source)),
            HirExpressionKind::Reduction {
                coordinates,
                walk_coordinates,
                binding,
                lockstep,
                body: Some(body),
                ..
            } => {
                walk_expr(self, expr);
                let mut owned = Owned::default();
                owned.visit_block(body);
                owned.defs.extend(
                    coordinates
                        .iter()
                        .chain(walk_coordinates.iter())
                        .map(|(def, _)| *def),
                );
                owned.defs.extend(binding.iter().map(|(def, _)| *def));
                owned
                    .defs
                    .extend(lockstep.iter().map(|extra| extra.binding.0));
                self.term(body, owned.defs);
            }
            HirExpressionKind::Scan {
                coordinates,
                binding,
                body,
                ..
            } => {
                walk_expr(self, expr);
                let mut owned = Owned::default();
                owned.visit_block(body);
                owned.defs.extend(coordinates.iter().map(|(def, _)| *def));
                owned.defs.extend([binding.0]);
                self.term(body, owned.defs);
            }
            HirExpressionKind::CarriedReduce {
                init,
                carry,
                levels,
                nest,
                state_ty,
            } => {
                self.visit_expr(init);
                self.check_carried_reduce(nest, *levels, carry.0, *state_ty);
            }
            _ => walk_expr(self, expr),
        }
    }
}

impl ReductionTerms<'_> {
    /// Prove one reduction term body: run the same inlined-call analysis over
    /// it with the reduction's own binders and locals as the owned set, then
    /// refuse every write whose storage the reduction does not own.
    fn term(&mut self, body: &HirBlock, owned: FxHashSet<DefId>) {
        let mut proof = BodyProof::new(
            self.aliases,
            self.module,
            self.types,
            self.interner,
            self.numeric_params,
            REDUCTION_EFFECT_ISSUE,
        );
        // The term body's own checks (typecheck's) already judge the
        // arguments; the inlined analysis only needs the callee bodies.
        proof.skip_arguments = true;
        proof.loops.push(LoopCtx {
            coords: Vec::new(),
            owned,
            source: Facts::default(),
            space_binder: None,
        });
        proof.stack.push(0);
        let mut calls = TermCalls { proof };
        calls.visit_block(body);
        let mut proof = calls.proof;
        for access in proof.accesses.iter().filter(|access| access.write) {
            let owned = &proof.loops[access.owner].owned;
            if access.facts.unknown
                || access.facts.storage.is_empty()
                || access
                    .facts
                    .storage
                    .iter()
                    .any(|s| !is_owned_root(owned, s.root))
            {
                proof.errors.push(
                    SemanticError::from_id(
                        REDUCTION_EFFECT_ISSUE,
                        SemanticErrorKind::TypeMismatch,
                        access.span,
                    )
                    .with_arg("reason", "captured_mut_host"),
                );
            }
        }
        self.errors.extend(proof.errors);
    }

    /// Check purity of a carried-state reduction body: no host effects (directly
    /// or transitively through called functions/methods) and no writes outside
    /// the body's own locals (`outer_write`).
    fn check_carried_reduce(
        &mut self,
        nest: &HirExpression,
        levels: usize,
        carry_def: DefId,
        state_ty: Option<TypeId>,
    ) {
        if let Some(state_ty) = state_ty
            && let Type::Record(fields) = self.types.get(state_ty)
        {
            let mut unbounded: Vec<_> = fields
                .iter()
                .filter(|(_, ty)| {
                    matches!(
                        self.types.get(**ty),
                        Type::Array(_) | Type::RangedArray { max: None, .. }
                    )
                })
                .collect();
            unbounded.sort_by_key(|(name, _)| self.interner.resolve(**name));
            for (name, _) in unbounded {
                self.errors.push(
                    SemanticError::from_id(
                        radix_diagnostics::DiagnosticId::ReductionCarryUnboundedTrace,
                        SemanticErrorKind::TypeMismatch,
                        nest.span,
                    )
                    .with_arg("field", self.interner.resolve(*name)),
                );
            }
        }
        if levels == 0 {
            return;
        }
        let mut head_owned = FxHashSet::default();
        head_owned.insert(carry_def);
        let mut current = nest;
        let mut remaining = levels;
        let body = loop {
            let block = match &current.kind {
                HirExpressionKind::For {
                    coordinates,
                    binding,
                    iter,
                    body,
                    ..
                } => {
                    self.visit_expr(iter);
                    head_owned.extend(coordinates.iter().map(|(d, _)| *d));
                    head_owned.insert(*binding);
                    body
                }
                HirExpressionKind::ForLockstep {
                    sources,
                    coordinates,
                    bindings,
                    body,
                    ..
                } => {
                    for source in sources {
                        self.visit_expr(source);
                    }
                    head_owned.extend(coordinates.iter().map(|(d, _)| *d));
                    head_owned.extend(bindings.iter().map(|(d, _)| *d));
                    body
                }
                HirExpressionKind::ForRange {
                    ranges,
                    bindings,
                    body,
                    ..
                } => {
                    for range in ranges {
                        self.visit_expr(range);
                    }
                    head_owned.extend(bindings.iter().map(|(d, _)| *d));
                    body
                }
                HirExpressionKind::ForFields {
                    source,
                    name_binding,
                    value_binding,
                    authored_body,
                    ..
                } => {
                    self.visit_expr(source);
                    head_owned.insert(*name_binding);
                    head_owned.insert(*value_binding);
                    authored_body
                }
                _ => return,
            };
            remaining -= 1;
            if remaining == 0 {
                break block;
            }
            let Some(next) = block
                .statements
                .iter()
                .rev()
                .find_map(|stmt| match &stmt.kind {
                    HirStatementKind::Expr(inner) => Some(inner),
                    _ => None,
                })
            else {
                return;
            };
            current = next;
        };

        // Visit any nested reductions/carried-reduces inside the body independently.
        self.visit_block(body);

        let mut owned = Owned::default();
        owned.visit_block(body);
        owned.defs.extend(head_owned);

        let mut purity = CarriedPurity {
            module: self.module,
            types: self.types,
            interner: self.interner,
            owned: owned.defs,
            device: self.device,
            errors: &mut self.errors,
        };
        purity.visit_block(body);
    }
}

/// Purity checker for carried-state reduction bodies, reusing `Module`'s callable
/// tables to check host callables transitively without forbidding ordinary pure calls.
struct CarriedPurity<'a, 'e> {
    module: &'a Module<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    owned: FxHashSet<DefId>,
    device: bool,
    errors: &'e mut Vec<SemanticError>,
}

impl CarriedPurity<'_, '_> {
    fn report(&mut self, span: radix_lexer::Span, reason: &'static str) {
        self.errors.push(
            SemanticError::from_id(
                REDUCTION_EFFECT_ISSUE,
                SemanticErrorKind::TypeMismatch,
                span,
            )
            .with_arg("reason", reason),
        );
    }

    fn place_root(expr: &HirExpression) -> Option<DefId> {
        let mut cur = expr;
        loop {
            match &cur.kind {
                HirExpressionKind::Path(def_id) => return Some(*def_id),
                HirExpressionKind::Field(inner, _)
                | HirExpressionKind::Index(inner, _)
                | HirExpressionKind::Deref(inner)
                | HirExpressionKind::Marked { expr: inner, .. }
                | HirExpressionKind::OptionalChain(inner, _)
                | HirExpressionKind::NonNull(inner, _) => cur = inner,
                _ => return None,
            }
        }
    }

    fn is_owned_place(&self, expr: &HirExpression) -> bool {
        Self::place_root(expr).is_some_and(|root| self.owned.contains(&root))
    }

    fn check_write_target(&mut self, target: &HirExpression, span: radix_lexer::Span) {
        if !self.is_owned_place(target) {
            self.report(span, "outer_write");
        }
    }

    fn func_sig_of(&self, mut ty: TypeId) -> Option<&crate::FuncSig> {
        loop {
            match self.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => ty = *inner,
                Type::Func(sig) => return Some(sig),
                _ => return None,
            }
        }
    }

    fn check_local_callable(
        &mut self,
        def_id: DefId,
        func: &HirFunction,
        receiver_struct: Option<(DefId, &HirExpression)>,
        args: &[HirCallArg],
        span: radix_lexer::Span,
    ) {
        if func.is_async || func.posture.is_async() {
            self.report(span, "async_posture");
            return;
        }
        if func.is_generator || func.posture.is_stream() {
            self.report(span, "generator_effect");
            return;
        }
        let summary = analyze_callable_effects(
            def_id,
            func,
            receiver_struct.map(|(struct_def, _)| struct_def),
            self.module,
            self.types,
            self.interner,
            self.device,
        );
        if let Some(reason) = summary.host_effect {
            self.report(span, reason);
        }
        if let Some((_, receiver)) = receiver_struct
            && summary.mutates_ego
            && !self.is_owned_place(receiver)
        {
            self.report(span, "outer_write");
        }
        for idx in 0..func.params.len() {
            if summary.mutated_params.contains(&idx)
                && let Some(arg) = args.get(idx)
                && !self.is_owned_place(&arg.expr)
            {
                self.report(span, "outer_write");
            }
        }
    }

    fn check_call(&mut self, callee: &HirExpression, args: &[HirCallArg], span: radix_lexer::Span) {
        if is_foreign_callee(callee.ty, self.types) {
            self.report(span, "foreign_call_effect");
            return;
        }
        if self.device
            && let Some(helper) = self
                .module
                .resolver
                .and_then(|r| ordinary_import_call(r, callee))
        {
            if matches!(helper, ImportedHelper::Refused) {
                self.report(span, "imported_helper_not_inlinable");
            }
            return;
        }
        if let HirExpressionKind::Path(def_id) = &callee.kind {
            let primal = self.module.companions.get(def_id).unwrap_or(def_id);
            if let Some(func) = self.module.all_functions.get(primal) {
                self.check_local_callable(*primal, func, None, args, span);
                return;
            }
            if self.owned.contains(def_id) {
                // Local closure/function variable bound inside the carried body:
                // its literal body is checked directly during the body walk.
                return;
            }
            if let Some(resolver) = self.module.resolver {
                if resolver.gpu_builtin(*def_id).is_some() {
                    return;
                }
                if let Some(sym) = resolver.get_symbol(*def_id)
                    && matches!(sym.kind, crate::SymbolKind::Variant)
                {
                    return;
                }
            }
            if let Some(ty) = callee.ty
                && let Some(sig) = self.func_sig_of(ty).cloned()
                && sig.is_pure
            {
                for (param, arg) in sig.params.iter().zip(args) {
                    if matches!(param.mode, crate::SemanticParamMode::MutRef)
                        && !self.is_owned_place(&arg.expr)
                    {
                        self.report(span, "outer_write");
                    }
                }
                return;
            }
            self.report(span, "host_effect");
            return;
        }
        if let Some(ty) = callee.ty
            && let Some(sig) = self.func_sig_of(ty)
            && sig.is_pure
        {
            return;
        }
        self.report(span, "unproved_call_effect");
    }

    fn check_method_call(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
        span: radix_lexer::Span,
    ) {
        if is_foreign_callee(receiver.ty, self.types) {
            self.report(span, "foreign_call_effect");
            return;
        }
        if super::is_construct_call(receiver, method, args.len(), self.interner) {
            return;
        }
        // Namespace-qualified call (`norma:console.print(...)`, imported pure fn, etc.).
        if let HirExpressionKind::Path(def_id) = &receiver.kind
            && let Some(resolver) = self.module.resolver
            && let Some(sym) = resolver.get_symbol(*def_id)
            && sym.kind == crate::SymbolKind::Module
        {
            if self.device
                && let Some(helper) = ordinary_import_method(resolver, receiver, method)
            {
                if matches!(helper, ImportedHelper::Refused) {
                    self.report(span, "imported_helper_not_inlinable");
                }
                return;
            }
            if resolver.namespace_export_is_pure(sym.name, method) == Some(true) {
                return;
            }
            self.report(span, "host_effect");
            return;
        }
        // Local struct method call.
        if let Some(ty) = receiver.ty
            && let Some(struct_def) = struct_def_from_type(ty, self.types)
            && let Some(&method_def) = self.module.methods.get(&(struct_def, method))
            && let Some((func, owner_struct)) = self.module.all_struct_methods.get(&method_def)
        {
            self.check_local_callable(
                method_def,
                func,
                Some((*owner_struct, receiver)),
                args,
                span,
            );
            return;
        }
        // Compiler-owned builtin intrinsic method (read-only vs mutating receiver).
        if let Some(ty) = receiver.ty {
            let resolved = self.types.peel_access_marker(ty).1;
            let spelling = self.interner.resolve(method);
            let spelling = radix_semantic_core::passes::shared::normalize_power_glyph_name(
                spelling
                    .strip_prefix("__faber_glyph_round:")
                    .unwrap_or(spelling),
            );
            if matches!(
                spelling,
                "__faber_glyph_transpose" | "__faber_glyph_imaginary"
            ) {
                return;
            }
            for family in radix_intrinsics::receivers_for_type_id(resolved, self.types) {
                if let Some(entry) = radix_intrinsics::lookup_method(*family, spelling, args.len())
                {
                    if radix_intrinsics::is_mutating_receiver(entry)
                        && !self.is_owned_place(receiver)
                    {
                        self.report(span, "outer_write");
                    }
                    return;
                }
            }
        }
        if receiver
            .ty
            .is_some_and(|ty| is_dispatched_at_run_time(self.types, ty))
        {
            self.report(span, "dynamic_dispatch");
            return;
        }
        self.report(span, "host_effect");
    }
}

impl HirVisitor for CarriedPurity<'_, '_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if let HirStatementKind::IncDec(inc) = &stmt.kind {
            self.check_write_target(&inc.target, stmt.span);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. } => {
                self.check_write_target(target, expr.span);
            }
            HirExpressionKind::ReadLine | HirExpressionKind::SinkInto { .. } => {
                self.report(expr.span, "host_io");
            }
            HirExpressionKind::Route { .. } => {
                self.report(expr.span, "host_runtime");
            }
            HirExpressionKind::Await(_) | HirExpressionKind::ReturnAwait(_) => {
                self.report(expr.span, "async_posture");
            }
            HirExpressionKind::LegacySuspend(_) | HirExpressionKind::Yield(_) => {
                self.report(expr.span, "generator_effect");
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.check_call(callee, args, expr.span);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                self.check_method_call(receiver, *method, args, expr.span);
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Transitive effect summary for a local function or struct method called from a carried body.
#[derive(Clone, Default, PartialEq, Eq)]
struct CallableEffectSummary {
    host_effect: Option<&'static str>,
    mutates_ego: bool,
    mutated_params: FxHashSet<usize>,
}

impl CallableEffectSummary {
    /// Monotonically join `other` into `self`, returning `true` iff any field grew.
    fn merge_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if self.host_effect.is_none() && other.host_effect.is_some() {
            self.host_effect = other.host_effect;
            changed = true;
        }
        if other.mutates_ego && !self.mutates_ego {
            self.mutates_ego = true;
            changed = true;
        }
        for &idx in &other.mutated_params {
            if self.mutated_params.insert(idx) {
                changed = true;
            }
        }
        changed
    }
}

/// Shared state for transitive callable-effect summarization.
struct EffectAnalysisCtx<'a> {
    module: &'a Module<'a>,
    types: &'a TypeTable,
    interner: &'a Interner,
    in_progress: FxHashSet<DefId>,
    memo: FxHashMap<DefId, CallableEffectSummary>,
    cycle_approx: FxHashMap<DefId, CallableEffectSummary>,
    device: bool,
}

/// Transitively inspect a local function or method body for host effects and mutations
/// of its parameters or `ego` receiver.
///
/// Non-cyclic callees are memoized by `DefId` so repeated call sites to the same callee
/// always observe its full summary rather than a dropped empty revisit. Recursive cycles
/// use `in_progress` to break back-edges and iterate monotonically to the exact fixed point
/// over the finite product lattice `(host_effect, mutates_ego, mutated_params)`.
fn analyze_callable_effects(
    def_id: DefId,
    func: &HirFunction,
    ego_struct: Option<DefId>,
    module: &Module<'_>,
    types: &TypeTable,
    interner: &Interner,
    device: bool,
) -> CallableEffectSummary {
    let mut ctx = EffectAnalysisCtx {
        module,
        types,
        interner,
        in_progress: FxHashSet::default(),
        memo: FxHashMap::default(),
        cycle_approx: FxHashMap::default(),
        device,
    };
    let mut prev = CallableEffectSummary::default();
    loop {
        ctx.in_progress.clear();
        let prev_approx = ctx.cycle_approx.clone();
        let mut hit_cycle = false;
        let next =
            analyze_callable_effects_inner(def_id, func, ego_struct, &mut ctx, &mut hit_cycle);
        let grew_prev = prev.merge_from(&next);
        if !hit_cycle {
            return prev;
        }
        let grew_entry = ctx
            .cycle_approx
            .entry(def_id)
            .or_default()
            .merge_from(&next);
        if !grew_prev && !grew_entry && ctx.cycle_approx == prev_approx {
            return prev;
        }
    }
}

fn analyze_callable_effects_inner(
    def_id: DefId,
    func: &HirFunction,
    ego_struct: Option<DefId>,
    ctx: &mut EffectAnalysisCtx<'_>,
    hit_cycle: &mut bool,
) -> CallableEffectSummary {
    if let Some(cached) = ctx.memo.get(&def_id) {
        return cached.clone();
    }
    if !ctx.in_progress.insert(def_id) {
        *hit_cycle = true;
        return ctx.cycle_approx.get(&def_id).cloned().unwrap_or_default();
    }
    let mut summary = CallableEffectSummary::default();
    if func.is_async || func.posture.is_async() {
        summary.host_effect = Some("async_posture");
        ctx.in_progress.remove(&def_id);
        ctx.memo.insert(def_id, summary.clone());
        return summary;
    }
    if func.is_generator || func.posture.is_stream() {
        summary.host_effect = Some("generator_effect");
        ctx.in_progress.remove(&def_id);
        ctx.memo.insert(def_id, summary.clone());
        return summary;
    }
    let Some(body) = &func.body else {
        summary.host_effect = Some("host_effect");
        ctx.in_progress.remove(&def_id);
        ctx.memo.insert(def_id, summary.clone());
        return summary;
    };
    let param_index: FxHashMap<DefId, usize> = func
        .params
        .iter()
        .enumerate()
        .map(|(i, p)| (p.def_id, i))
        .collect();
    let mut owned = Owned::default();
    owned.visit_block(body);

    struct CalleeScan<'a, 'b> {
        ctx: &'a mut EffectAnalysisCtx<'b>,
        ego_struct: Option<DefId>,
        param_index: FxHashMap<DefId, usize>,
        owned: FxHashSet<DefId>,
        child_hit_cycle: bool,
        summary: CallableEffectSummary,
    }

    impl CalleeScan<'_, '_> {
        fn record_write(&mut self, target: &HirExpression) {
            let Some(root) = CarriedPurity::place_root(target) else {
                return;
            };
            if self.ego_struct == Some(root) {
                self.summary.mutates_ego = true;
            } else if let Some(&idx) = self.param_index.get(&root) {
                // Rebinding a bare parameter name does not mutate caller storage,
                // unless it is a projected write (field/index/deref) or mut-ref/aggregate store.
                if !matches!(target.kind, HirExpressionKind::Path(_)) {
                    self.summary.mutated_params.insert(idx);
                }
            } else if !self.owned.contains(&root) && self.summary.host_effect.is_none() {
                self.summary.host_effect = Some("outer_write");
            }
        }

        fn record_mutating_arg(&mut self, expr: &HirExpression) {
            let Some(root) = CarriedPurity::place_root(expr) else {
                return;
            };
            if self.ego_struct == Some(root) {
                self.summary.mutates_ego = true;
            } else if let Some(&idx) = self.param_index.get(&root) {
                self.summary.mutated_params.insert(idx);
            }
        }

        fn set_effect(&mut self, reason: &'static str) {
            if self.summary.host_effect.is_none() {
                self.summary.host_effect = Some(reason);
            }
        }
    }

    impl HirVisitor for CalleeScan<'_, '_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::IncDec(inc) = &stmt.kind {
                self.record_write(&inc.target);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                | HirExpressionKind::CopyInto { target, .. } => {
                    self.record_write(target);
                }
                HirExpressionKind::ReadLine | HirExpressionKind::SinkInto { .. } => {
                    self.set_effect("host_io")
                }
                HirExpressionKind::Route { .. } => self.set_effect("host_runtime"),
                HirExpressionKind::Await(_) | HirExpressionKind::ReturnAwait(_) => {
                    self.set_effect("async_posture");
                }
                HirExpressionKind::LegacySuspend(_) | HirExpressionKind::Yield(_) => {
                    self.set_effect("generator_effect");
                }
                HirExpressionKind::Call(callee, _, args, _) => {
                    if is_foreign_callee(callee.ty, self.ctx.types) {
                        self.set_effect("foreign_call_effect");
                    } else if self.ctx.device
                        && let Some(helper) = self
                            .ctx
                            .module
                            .resolver
                            .and_then(|r| ordinary_import_call(r, callee))
                    {
                        if matches!(helper, ImportedHelper::Refused) {
                            self.set_effect("imported_helper_not_inlinable");
                        }
                    } else if let HirExpressionKind::Path(callee_def) = &callee.kind {
                        let primal = self
                            .ctx
                            .module
                            .companions
                            .get(callee_def)
                            .unwrap_or(callee_def);
                        if let Some(nested_func) = self.ctx.module.all_functions.get(primal) {
                            let nested = analyze_callable_effects_inner(
                                *primal,
                                nested_func,
                                None,
                                self.ctx,
                                &mut self.child_hit_cycle,
                            );
                            if let Some(reason) = nested.host_effect {
                                self.set_effect(reason);
                            }
                            for idx in nested.mutated_params {
                                if let Some(arg) = args.get(idx) {
                                    self.record_mutating_arg(&arg.expr);
                                }
                            }
                        } else if self.owned.contains(callee_def)
                            || self
                                .ctx
                                .module
                                .resolver
                                .is_some_and(|r| r.gpu_builtin(*callee_def).is_some())
                            || self
                                .ctx
                                .module
                                .resolver
                                .and_then(|r| r.get_symbol(*callee_def))
                                .is_some_and(|s| matches!(s.kind, crate::SymbolKind::Variant))
                        {
                            // Local closure / builtin / variant constructor.
                        } else if callee.ty.is_some_and(|ty| {
                            let mut t = ty;
                            loop {
                                match self.ctx.types.get(t) {
                                    Type::Alias(_, inner)
                                    | Type::Ref(_, inner)
                                    | Type::Option(inner) => t = *inner,
                                    Type::Func(sig) => break sig.is_pure,
                                    _ => break false,
                                }
                            }
                        }) {
                            // Explicitly pure callable.
                        } else {
                            self.set_effect("host_effect");
                        }
                    } else {
                        self.set_effect("unproved_call_effect");
                    }
                }
                HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                    if is_foreign_callee(receiver.ty, self.ctx.types) {
                        self.set_effect("foreign_call_effect");
                    } else if super::is_construct_call(
                        receiver,
                        *method,
                        args.len(),
                        self.ctx.interner,
                    ) {
                        // Type constructor.
                    } else if let HirExpressionKind::Path(rec_def) = &receiver.kind
                        && let Some(resolver) = self.ctx.module.resolver
                        && let Some(sym) = resolver.get_symbol(*rec_def)
                        && sym.kind == crate::SymbolKind::Module
                    {
                        if self.ctx.device
                            && let Some(helper) =
                                ordinary_import_method(resolver, receiver, *method)
                        {
                            if matches!(helper, ImportedHelper::Refused) {
                                self.set_effect("imported_helper_not_inlinable");
                            }
                        } else if resolver.namespace_export_is_pure(sym.name, *method) != Some(true)
                        {
                            self.set_effect("host_effect");
                        }
                    } else if let Some(ty) = receiver.ty
                        && let Some(struct_def) = struct_def_from_type(ty, self.ctx.types)
                        && let Some(&method_def) =
                            self.ctx.module.methods.get(&(struct_def, *method))
                        && let Some((nested_func, owner_struct)) =
                            self.ctx.module.all_struct_methods.get(&method_def)
                    {
                        let nested = analyze_callable_effects_inner(
                            method_def,
                            nested_func,
                            Some(*owner_struct),
                            self.ctx,
                            &mut self.child_hit_cycle,
                        );
                        if let Some(reason) = nested.host_effect {
                            self.set_effect(reason);
                        }
                        if nested.mutates_ego {
                            self.record_mutating_arg(receiver);
                        }
                        for idx in nested.mutated_params {
                            if let Some(arg) = args.get(idx) {
                                self.record_mutating_arg(&arg.expr);
                            }
                        }
                    } else if let Some(ty) = receiver.ty {
                        let resolved = self.ctx.types.peel_access_marker(ty).1;
                        let spelling = self.ctx.interner.resolve(*method);
                        let spelling =
                            radix_semantic_core::passes::shared::normalize_power_glyph_name(
                                spelling
                                    .strip_prefix("__faber_glyph_round:")
                                    .unwrap_or(spelling),
                            );
                        let mut matched_intrinsic = matches!(
                            spelling,
                            "__faber_glyph_transpose" | "__faber_glyph_imaginary"
                        );
                        if !matched_intrinsic {
                            for family in
                                radix_intrinsics::receivers_for_type_id(resolved, self.ctx.types)
                            {
                                if let Some(entry) =
                                    radix_intrinsics::lookup_method(*family, spelling, args.len())
                                {
                                    if radix_intrinsics::is_mutating_receiver(entry) {
                                        self.record_mutating_arg(receiver);
                                    }
                                    matched_intrinsic = true;
                                    break;
                                }
                            }
                        }
                        if !matched_intrinsic {
                            self.set_effect("host_effect");
                        }
                    } else {
                        self.set_effect("host_effect");
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut scan = CalleeScan {
        ctx,
        ego_struct,
        param_index,
        owned: owned.defs,
        child_hit_cycle: false,
        summary,
    };
    scan.visit_block(body);
    let summary = scan.summary;
    let saw_cycle = scan.child_hit_cycle;
    ctx.in_progress.remove(&def_id);
    if saw_cycle {
        *hit_cycle = true;
        ctx.cycle_approx
            .entry(def_id)
            .or_default()
            .merge_from(&summary);
    } else {
        ctx.memo.insert(def_id, summary.clone());
    }
    summary
}

/// Runs the inlined analysis on each helper call of a term, and nothing else:
/// the typechecker owns the rest of the term's body.
struct TermCalls<'a> {
    proof: BodyProof<'a>,
}

impl HirVisitor for TermCalls<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Call(callee, _, args, _) = &expr.kind
            && let HirExpressionKind::Path(def) = &callee.kind
            && self.proof.module.helpers.contains_key(def)
        {
            self.proof.call(expr, callee, args);
            for arg in args {
                self.visit_expr(&arg.expr);
            }
            return;
        }
        if let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind
            && self.proof.is_method_helper(receiver, *name)
        {
            self.proof.method_call(expr, receiver, *name, args);
            self.visit_expr(receiver);
            for arg in args {
                self.visit_expr(&arg.expr);
            }
            return;
        }
        walk_expr(self, expr);
    }
}

// ---------------------------------------------------------------------------
// Effects outside a thread body
// ---------------------------------------------------------------------------

/// Collects what the effects outside every `filum` body can disturb. A call
/// to a named function can reach only its arguments (and what they reach);
/// any other effect is opaque and poisons the whole function.
pub(super) struct EffectScan<'a> {
    /// Optional helper table for the inert-call shortcut. With `None`, named
    /// nonlocal calls still use argument reachability; none is proved inert here.
    module: Option<&'a Module<'a>>,
    types: &'a TypeTable,
    interner: &'a Interner,
    /// Params and locals of the analysed function: a call through one is a
    /// call through a closure value.
    locals: &'a FxHashSet<DefId>,
    /// Numeric-constrained generic parameters of the analysed function.
    numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    /// At least one effect cannot be bounded by named-call argument storage.
    /// The parent folds this into whole-body alias uncertainty; it never clears.
    pub(super) opaque: bool,
    /// Cloned argument expressions of non-inert named calls, in visit order.
    /// Empty does not imply safety when `opaque` is set; duplicates are retained.
    pub(super) calls: Vec<HirExpression>,
}

impl<'a> EffectScan<'a> {
    /// Create a scan with no effects recorded; the caller must visit the body.
    ///
    /// `locals` must contain the function's parameters and locals so calls through
    /// those definitions are recognized as opaque function-value calls. `module`
    /// optionally proves helper calls inert; omitting it disables only that shortcut.
    /// Types and symbols must use the scanned body's arenas. The parent alias
    /// builder currently skips the scan altogether when constructing helper facts.
    pub(super) fn new(
        module: Option<&'a Module<'a>>,
        types: &'a TypeTable,
        interner: &'a Interner,
        locals: &'a FxHashSet<DefId>,
        numeric_params: &'a FxHashMap<Symbol, radix_syntax::NumericParamKind>,
    ) -> Self {
        Self {
            module,
            types,
            interner,
            locals,
            numeric_params,
            opaque: false,
            calls: Vec::new(),
        }
    }

    /// Whether an argument carries a function value: a closure literal, or
    /// an expression of function type. Such an argument can hand the callee
    /// a callback, so the call is not confined to its arguments' storage.
    fn carries_function(&self, arg: &HirCallArg) -> bool {
        matches!(arg.expr.kind, HirExpressionKind::Closure(..))
            || arg.expr.ty.is_some_and(|ty| {
                let (_, ty) = self.types.peel_access_marker(ty);
                matches!(self.types.get(ty), Type::Func(_))
            })
    }
}

impl HirVisitor for EffectScan<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // The loop proof inlines or declines every effect in its body.
            HirExpressionKind::For {
                filum: Some(_),
                iter,
                ..
            } => {
                self.visit_expr(iter);
                return;
            }
            HirExpressionKind::ForLockstep {
                thread: Some(_),
                sources,
                ..
            } => {
                for source in sources {
                    self.visit_expr(source);
                }
                return;
            }
            HirExpressionKind::Call(callee, _, args, _) => match &callee.kind {
                // An inert helper leaves every alias fact as it was.
                HirExpressionKind::Path(def)
                    if self.module.is_some_and(|module| module.is_inert(*def)) => {}
                HirExpressionKind::Path(def)
                    if !self.locals.contains(def)
                        && !args.iter().any(|arg| self.carries_function(arg)) =>
                {
                    self.calls.extend(args.iter().map(|arg| arg.expr.clone()));
                }
                _ => self.opaque = true,
            },
            HirExpressionKind::Route { .. }
            | HirExpressionKind::CopyInto { .. }
            | HirExpressionKind::ReturnAwait(_)
            | HirExpressionKind::Await(_)
            | HirExpressionKind::Conversion { route: Some(_), .. } => self.opaque = true,
            HirExpressionKind::MethodCall(receiver, name, _, args, _)
                if !is_access_intrinsic(
                    receiver,
                    *name,
                    args.len(),
                    self.types,
                    self.interner,
                    self.numeric_params,
                ) && !super::is_construct_call(receiver, *name, args.len(), self.interner) =>
            {
                self.opaque = true;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}
