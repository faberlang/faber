//! Eligibility and dependency analysis for `praefixum { … }` build-time initializers.
//!
//! This pass discovers module constants, genus field defaults and block-local sites, checks
//! forbidden effects and dependence on enclosing bindings or type parameters, and orders sites by
//! their static reads. Lowering owns legal placement and body construction; typechecking owns the
//! result type. Execution and literal substitution live in
//! `crates/radix-module/src/driver/praefixum.rs`; its `praefixum_run.rs` companion owns MIR
//! lowering and runner invocation.
//!
//! The semantic coordinator calls [`check`] after typechecking and ordinary constant folding in
//! [`crate::passes::statica`]. Queries borrow resolved HIR and its matching `TypeTable`;
//! diagnostics and spelled call chains also require the matching `Interner`. Definition IDs must
//! be unique within the module, and type IDs and symbols must address those companion arenas.
//! These queries do not validate arena membership or repair missing type information.
//!
//! [`check`] returns SEM064 issues for effects, local captures and enclosing type parameters, plus
//! SEM007 `constant_cycle` for cyclic static dependencies reachable from a site. It accumulates
//! diagnostics rather than stopping analysis. [`evaluation_order`] returns only `praefixum` sites,
//! with their dependencies first, while following ordinary static initializers as intermediate
//! nodes. A containing function depends on each local site even if it never reads the local's name.
//!
//! The effect walk rejects `ad`, await forms, async functions, bodyless functions, input and output
//! in the bodies it inspects. It follows local named function references conservatively, including
//! function values, and recognizes nominal-struct methods through receiver types and aliases. It
//! does not resolve arbitrary dynamic-call targets. Imports are outside the local check:
//! [`imported_references`] exposes namespace members and foreign methods, and [`function_effect`]
//! incorporates answers from [`ImportedEffects`]. An unavailable answer stays unproven, never pure;
//! callers must supply cross-module admission before evaluating an imported dependency.
//!
//! All HIR, type and symbol inputs remain unchanged. Graphs, cloned local initializers and caches
//! are temporary to each query; errors are returned as data. This module performs no file I/O,
//! launches no processes and executes no initializer. Import callbacks may have their own effects.

use crate::{SemanticError, SemanticErrorKind, Type, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal, HirModule,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{AppliedArg, TypeId, TypeParamConstraint};
use std::borrow::Cow;
use std::collections::VecDeque;

// Stable issue arguments identify the failed rule independently of diagnostic locale.
const ISSUE_FORBIDDEN: &str = "praefixum_forbidden";
const ISSUE_CYCLE: &str = "constant_cycle";
const ISSUE_CAPTURES_LOCAL: &str = "praefixum_captures_local";
/// Canonical spelling of the receiver in a capture issue, as other fixed
/// keyword arguments here (`effect`) are canonical.
const RECEIVER_NAME: &str = "ego";
const ISSUE_TYPE_PARAMETER: &str = "praefixum_type_parameter";

/// Initializer storage category, used to locate a site for later literal substitution.
///
/// Each category has a definition ID in the same module; the category does not certify that its
/// initializer has passed effect, capture or cycle checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PraefixumSiteKind {
    /// A module constant: `fixum T X = praefixum { … }`.
    Constant,
    /// A genus field default (`fixum` constant, `sit` or `varia`).
    Field,
    /// A block-level constant inside a function, method, closure or entry block.
    /// Its initializer must stand alone because evaluation supplies no enclosing stack frame.
    Local,
}

/// Location and diagnostic identity of one initializer whose outer HIR node is `Praefixum`.
///
/// This is a descriptor, not an owned initializer or an admission result. Keep the source module
/// and its interner with it: definition IDs and name symbols are not cross-module identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PraefixumSite {
    /// The site's binding definition: the constant item, genus field or block-local binding.
    /// Later evaluation uses this ID, not the spelling, to find the initializer to replace.
    pub def_id: DefId,
    /// Binding name in the source module's interner, used for diagnostics.
    pub name: Symbol,
    /// Source byte range of the whole `Praefixum` initializer, not just the binding name.
    pub span: Span,
    /// Declaration category that owns the initializer identified by `def_id`.
    pub kind: PraefixumSiteKind,
}

/// Discover every initializer with an outer `Praefixum` node, without checking eligibility.
///
/// Module constants and genus field defaults come first in item/field order, followed by local
/// sites from declaration-body walks and then the entry block. Within a body, nested sites precede
/// the sites containing them. Closures are visited as part of their enclosing declaration body.
/// The returned vector is empty when there are no sites; it is discovery order, not dependency
/// order. Use [`evaluation_order`] before execution. The HIR is not modified.
#[must_use]
pub fn sites(hir: &HirModule) -> Vec<PraefixumSite> {
    let scan = scan_locals(hir);
    all_sites(hir, &scan)
}

/// Combine item sites with an existing local scan so checks share the same discovery order.
fn all_sites(hir: &HirModule, scan: &LocalScan) -> Vec<PraefixumSite> {
    let mut sites = item_sites(hir);
    sites.extend(scan.sites.iter().map(|local| local.site));
    sites
}

/// Discover only whole initializers of module constants and fields, retaining declaration order.
fn item_sites(hir: &HirModule) -> Vec<PraefixumSite> {
    let mut sites = Vec::new();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Constant(konst) if is_praefixum(&konst.value) => {
                sites.push(PraefixumSite {
                    def_id: item.def_id,
                    name: konst.name,
                    span: konst.value.span,
                    kind: PraefixumSiteKind::Constant,
                });
            }
            HirItemKind::Struct(strukt) => {
                for field in &strukt.fields {
                    if let Some(init) = &field.init
                        && is_praefixum(init)
                    {
                        sites.push(PraefixumSite {
                            def_id: field.def_id,
                            name: field.name,
                            span: init.span,
                            kind: PraefixumSiteKind::Field,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    sites
}

// LOCAL SITES

/// One enclosing declaration-body walk and the bindings a local site could capture.
///
/// This is not a lexical scope stack: resolved definition IDs distinguish bindings in nested
/// scopes, and each site's own declarations are subtracted later.
struct Root {
    /// All definitions introduced during the walk, including nested bodies and parameters.
    bindings: FxHashMap<DefId, Symbol>,
    /// Type parameters of the enclosing declaration(s); empty outside a generic declaration.
    type_params: Vec<Symbol>,
    /// Owning genus of a method root, or `None` for other roots. A genus has no static methods,
    /// so a path to the genus inside its method represents the receiver (`ego`).
    receiver: Option<DefId>,
}

/// A local site's descriptor and owned initializer, paired with its enclosing binding inventory.
struct LocalSite {
    site: PraefixumSite,
    /// The `Praefixum` initializer expression (cloned out of the module).
    init: HirExpression,
    /// Index into the `roots` vector of the same `LocalScan`.
    root: usize,
}

/// Shared capture context and post-order local sites; roots without sites are not retained.
#[derive(Default)]
struct LocalScan {
    roots: Vec<Root>,
    sites: Vec<LocalSite>,
}

/// Collects the bindings of one root and its local sites, innermost first.
struct RootWalk {
    bindings: FxHashMap<DefId, Symbol>,
    found: Vec<(PraefixumSite, HirExpression)>,
}

impl HirVisitor for RootWalk {
    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.bindings.insert(def_id, name);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        // Discover children before retaining this site, so a nested initializer is substituted
        // before evaluation can remove the enclosing initializer's subtree.
        walk_local(self, local);
        if let Some(init) = &local.init
            && is_praefixum(init)
        {
            self.found.push((
                PraefixumSite {
                    def_id: local.def_id,
                    name: local.name,
                    span: init.span,
                    kind: PraefixumSiteKind::Local,
                },
                init.clone(),
            ));
        }
    }
}

impl LocalScan {
    /// Retain one root only when its walk finds sites; all of them share its binding inventory.
    fn add_root(
        &mut self,
        type_params: Vec<Symbol>,
        receiver: Option<DefId>,
        walk: impl FnOnce(&mut RootWalk),
    ) {
        let mut root_walk = RootWalk {
            bindings: FxHashMap::default(),
            found: Vec::new(),
        };
        walk(&mut root_walk);
        if root_walk.found.is_empty() {
            return;
        }
        let root = self.roots.len();
        self.roots.push(Root {
            bindings: root_walk.bindings,
            type_params,
            receiver,
        });
        for (site, init) in root_walk.found {
            self.sites.push(LocalSite { site, init, root });
        }
    }
}

/// Scan functions, methods, field defaults, constant initializers and entry for local sites.
///
/// Methods inherit both genus and method type parameters, while fields inherit only the genus's.
/// Closures remain in the enclosing root so their parameters are also visible to capture checks.
fn scan_locals(hir: &HirModule) -> LocalScan {
    let mut scan = LocalScan::default();
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) => {
                let params = function
                    .type_params
                    .iter()
                    .map(|param| param.name)
                    .collect();
                scan.add_root(params, None, |walk| walk.visit_function(function));
            }
            HirItemKind::Struct(strukt) => {
                let owner: Vec<Symbol> =
                    strukt.type_params.iter().map(|param| param.name).collect();
                for method in &strukt.methods {
                    let mut params = owner.clone();
                    params.extend(method.func.type_params.iter().map(|param| param.name));
                    scan.add_root(params, Some(item.def_id), |walk| {
                        walk.visit_function(&method.func);
                    });
                }
                for field in &strukt.fields {
                    if let Some(init) = &field.init {
                        scan.add_root(owner.clone(), None, |walk| walk.visit_expr(init));
                    }
                }
            }
            HirItemKind::Constant(konst) => {
                scan.add_root(Vec::new(), None, |walk| walk.visit_expr(&konst.value));
            }
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        scan.add_root(Vec::new(), None, |walk| walk.visit_block(entry));
    }
    scan
}

/// Only the whole initializer form is a site; this does not search inside another expression.
fn is_praefixum(expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Praefixum(_))
}

/// Check local eligibility and static dependencies of every discovered `praefixum` site.
///
/// Supply resolved, typechecked HIR with its own type table and interner. The pass does not mutate
/// them. An empty result means no local violation was found (including when there are no sites),
/// not that imports were admitted, execution will terminate or the result has a literal form.
/// Imported bodies are not inspected; use [`imported_references`] and an import-effect resolver.
///
/// At most one `praefixum_forbidden` issue is returned per site, with `name`, `effect` and `chain`
/// arguments. A transitive violation is located at the call/reference in the site's initializer;
/// a direct violation keeps its expression span. `praefixum_captures_local` and
/// `praefixum_type_parameter` issues follow, at most one of each per checked body, then at most one
/// `constant_cycle` issue. Captures include earlier compile-time locals and the method receiver;
/// type checks also cover `praefixum` field defaults in generic genera. Diagnostics are returned,
/// not emitted.
///
/// # Panics
///
/// Panics if an inspected type ID or resolved symbol is outside its supplied arena.
#[must_use]
pub fn check(hir: &HirModule, types: &TypeTable, interner: &Interner) -> Vec<SemanticError> {
    let scan = scan_locals(hir);
    let sites = all_sites(hir, &scan);
    if sites.is_empty() {
        return Vec::new();
    }
    let mut graph = Graph::new(hir, types, &scan);
    let mut errors = Vec::new();
    for site in &sites {
        if let Some(violation) = graph.site_violation(site.def_id) {
            let mut chain = vec![interner.resolve(site.name).to_owned()];
            chain.extend(
                violation
                    .chain
                    .iter()
                    .map(|name| interner.resolve(*name).to_owned()),
            );
            errors.push(
                SemanticError::structured(SemanticErrorKind::PraefixumInvalid, violation.span)
                    .with_arg("issue", ISSUE_FORBIDDEN)
                    .with_arg("name", interner.resolve(site.name))
                    .with_arg("effect", violation.effect)
                    .with_arg("chain", chain.join(" → ")),
            );
        }
    }
    errors.extend(standalone_errors(hir, types, interner, &scan));
    if let Err(cycle) = graph.order(&sites) {
        errors.push(
            SemanticError::structured(SemanticErrorKind::CircularDependency, cycle.span)
                .with_arg("issue", ISSUE_CYCLE)
                .with_arg("name", interner.resolve(cycle.name)),
        );
    }
    errors
}

// STANDALONE BODIES

/// Collect definitions, value paths and enclosing type-parameter dependence within one initializer.
///
/// The full subtree is visited before comparing bindings, so its own declarations are not treated
/// as captures even when nested inside closures or other local sites.
struct BodyWalk<'a> {
    types: &'a TypeTable,
    /// Named function definitions whose signatures carry their own, not enclosing, parameters.
    functions: &'a FxHashSet<DefId>,
    /// Type parameters of the enclosing declarations.
    type_params: &'a [Symbol],
    /// Definitions introduced inside this initializer; excluded from enclosing-binding captures.
    declared: FxHashSet<DefId>,
    /// Resolved value references in visitor order, including any receiver path.
    paths: Vec<DefId>,
    /// First matching enclosing type parameter found; `None` means none found so far.
    param: Option<Symbol>,
}

impl BodyWalk<'_> {
    /// Keep the first enclosing parameter discovered; absent type annotations supply no evidence.
    fn note_type(&mut self, ty: Option<TypeId>) {
        if self.param.is_none()
            && let Some(ty) = ty
        {
            self.param = type_param_in(self.types, ty, self.type_params, &mut FxHashSet::default());
        }
    }
}

impl HirVisitor for BodyWalk<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.declared.insert(def_id);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        self.note_type(local.ty);
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.paths.push(*def_id);
                // A named function's type carries the callee's own
                // parameters, not the enclosing declaration's.
                if !self.functions.contains(def_id) {
                    self.note_type(expr.ty);
                }
            }
            HirExpressionKind::Call(_, type_args, ..)
            | HirExpressionKind::MethodCall(_, _, type_args, ..) => {
                // Type arguments can depend on the enclosing declaration even when the call's
                // result type does not, unlike the callee's own generic signature below it.
                for ty in type_args {
                    self.note_type(Some(*ty));
                }
                self.note_type(expr.ty);
            }
            _ => self.note_type(expr.ty),
        }
        walk_expr(self, expr);
    }
}

/// Diagnose environment dependence separately from effects, so both failures can be reported.
///
/// Local sites receive capture and type checks. Whole field initializers of generic genera have
/// no enclosing local inventory here, but still receive the genus type-parameter check.
fn standalone_errors(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    scan: &LocalScan,
) -> Vec<SemanticError> {
    let functions: FxHashSet<DefId> = hir
        .items
        .iter()
        .flat_map(|item| match &item.kind {
            HirItemKind::Function(_) => vec![item.def_id],
            HirItemKind::Struct(strukt) => {
                strukt.methods.iter().map(|method| method.def_id).collect()
            }
            _ => Vec::new(),
        })
        .collect();
    let mut errors = Vec::new();
    let mut check_body = |site: &PraefixumSite,
                          init: &HirExpression,
                          root: Option<&Root>,
                          type_params: &[Symbol]| {
        let mut walk = BodyWalk {
            types,
            functions: &functions,
            type_params,
            declared: FxHashSet::default(),
            paths: Vec::new(),
            param: None,
        };
        walk.visit_expr(init);
        let name = interner.resolve(site.name);
        if let Some(root) = root
            && let Some(captured) = captured_name(&walk, root, interner)
        {
            errors.push(
                SemanticError::structured(SemanticErrorKind::PraefixumInvalid, init.span)
                    .with_arg("issue", ISSUE_CAPTURES_LOCAL)
                    .with_arg("name", name)
                    .with_arg("captured", captured),
            );
        }
        if let Some(param) = walk.param {
            errors.push(
                SemanticError::structured(SemanticErrorKind::PraefixumInvalid, init.span)
                    .with_arg("issue", ISSUE_TYPE_PARAMETER)
                    .with_arg("name", name)
                    .with_arg("param", interner.resolve(param)),
            );
        }
    };
    for local in &scan.sites {
        let root = &scan.roots[local.root];
        check_body(&local.site, &local.init, Some(root), &root.type_params);
    }
    // A generic genus's field default runs once per genus, not per instance.
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        if strukt.type_params.is_empty() {
            continue;
        }
        let params: Vec<Symbol> = strukt.type_params.iter().map(|param| param.name).collect();
        for field in &strukt.fields {
            if let Some(init) = &field.init
                && is_praefixum(init)
            {
                let site = PraefixumSite {
                    def_id: field.def_id,
                    name: field.name,
                    span: init.span,
                    kind: PraefixumSiteKind::Field,
                };
                check_body(&site, init, None, &params);
            }
        }
    }
    errors
}

/// Choose the first enclosing parameter/local read in path order, before considering `ego`.
///
/// Bindings declared inside the initializer are exempt. The receiver is represented by the
/// owning genus's definition ID; `None` means neither an enclosing binding nor that owner is read.
fn captured_name(walk: &BodyWalk<'_>, root: &Root, interner: &Interner) -> Option<String> {
    let local = walk
        .paths
        .iter()
        .find(|def| root.bindings.contains_key(def) && !walk.declared.contains(def));
    if let Some(local) = local {
        return Some(interner.resolve(root.bindings[local]).to_owned());
    }
    let owner = root.receiver?;
    walk.paths
        .contains(&owner)
        .then(|| RECEIVER_NAME.to_owned())
}

/// Find the first matching enclosing parameter in the structural traversal of `ty`.
///
/// `params` restricts which parameter names count; it does not set search priority. Aliases,
/// containers, signatures (including `OneOf` constraints) and applied type arguments are searched;
/// size arguments and nominal declaration bodies are not. `seen` prevents revisiting shared or
/// recursive type nodes. `None` means no match in the inspected shapes.
fn type_param_in(
    types: &TypeTable,
    ty: TypeId,
    params: &[Symbol],
    seen: &mut FxHashSet<TypeId>,
) -> Option<Symbol> {
    if params.is_empty() || !seen.insert(ty) {
        return None;
    }
    let children: Vec<TypeId> = match types.get(ty) {
        Type::Param(name) => return params.contains(name).then_some(*name),
        Type::Array(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Promissum(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Intervallum(inner, _)
        | Type::Set(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Alias(_, inner)
        | Type::Tensor(inner, _)
        | Type::Vector(inner, _)
        | Type::Matrix(inner, _)
        | Type::Sparsa(inner, _) => vec![*inner],
        Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => vec![*element],
        Type::Map(key, value)
        | Type::PromissumFailable(key, value)
        | Type::AsyncCursor(key, value) => vec![*key, *value],
        Type::Func(sig) => {
            let mut kids: Vec<TypeId> = sig.params.iter().map(|param| param.ty).collect();
            kids.push(sig.ret);
            kids.extend(sig.err);
            for param in &sig.type_params {
                if let TypeParamConstraint::OneOf(members) = &param.constraint {
                    kids.extend(members.iter().copied());
                }
            }
            kids
        }
        Type::Applied(base, args) => {
            let mut kids = vec![*base];
            kids.extend(args.iter().filter_map(|arg| match arg {
                AppliedArg::Type(id) => Some(*id),
                AppliedArg::Size(_) => None,
            }));
            kids
        }
        Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
            members.clone()
        }
        Type::Record(fields) => fields.values().copied().collect(),
        _ => return None,
    };
    children
        .into_iter()
        .find_map(|child| type_param_in(types, child, params, seen))
}

/// A site from whose initializer a static-dependency cycle was reached.
///
/// This identifies the outer discovery-order site being ordered, not necessarily a member of the
/// cycle, and does not carry the full cycle path. Resolve its name with the originating interner.
#[derive(Debug, Clone, Copy)]
pub struct StaticCycle {
    /// Name of the `praefixum` site whose dependency traversal failed.
    pub name: Symbol,
    /// Source byte range of that site's initializer, used for the cycle diagnostic.
    pub span: Span,
}

/// Order all discovered `praefixum` sites so their static dependencies are evaluated first.
///
/// Supply resolved, typechecked HIR and its matching type table. Reads in local synchronous
/// callees are followed, as are intermediate ordinary static initializers. A function containing
/// a local site depends on it even without an explicit read. Only `praefixum` sites appear in the
/// result, each once; no sites produces an empty vector. Inputs remain unchanged.
///
/// The traversal starts in [`sites`] order and sorts each body's static dependencies by `DefId`.
/// This is a module-local order: imports are not ordered here. Success proves only absence of
/// cycles in the visited static graph, not effect or standalone eligibility; run [`check`] too.
///
/// # Errors
///
/// Returns the first discovery-order site whose dependency traversal encounters a cycle, even if
/// the cycle lies entirely in ordinary statics reached from that site. No partial order is
/// returned.
///
/// # Panics
///
/// Panics if a receiver type ID inspected while collecting dependencies is outside `types`.
pub fn evaluation_order(
    hir: &HirModule,
    types: &TypeTable,
) -> Result<Vec<PraefixumSite>, StaticCycle> {
    let scan = scan_locals(hir);
    let sites = all_sites(hir, &scan);
    Graph::new(hir, types, &scan).order(&sites)
}

/// Collect local function and method definitions needed to lower one initializer for evaluation.
///
/// `static_def` should identify a module constant, field initializer or local `praefixum` site in
/// `hir`; `types` must be that module's table. Named function references count even when used as
/// values, and local method calls are followed transitively. The unordered set contains only
/// synchronous functions with bodies: async and bodyless targets are classified as effects instead.
/// No input is modified.
///
/// Other static initializers and nested local sites are not traversed; dependency ordering and
/// substitution handle them separately. Imports and unresolved dynamic-call targets are excluded.
/// An unknown definition or a body with no recognized callees yields an empty set, not an error.
/// This query selects definitions; it does not establish their eligibility for execution.
///
/// # Panics
///
/// Panics if an inspected receiver type ID is outside `types`.
#[must_use]
pub fn reached_functions(
    hir: &HirModule,
    types: &TypeTable,
    static_def: DefId,
) -> FxHashSet<DefId> {
    let mut graph = Graph::new(hir, types, &scan_locals(hir));
    let mut reached = FxHashSet::default();
    let mut stack = vec![static_def];
    while let Some(next) = stack.pop() {
        for (callee, _) in graph.facts(next).callees.clone() {
            if reached.insert(callee) {
                stack.push(callee);
            }
        }
    }
    reached
}

/// Shape of a cross-module reference recognized by the body collector.
///
/// This determines whether `ImportedReference::namespace` names an import binding or a receiver's
/// struct definition; neither the kind nor discovery alone proves the member is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportedReferenceKind {
    /// A call through an import namespace, such as `ns.f()`, including namespace method-call HIR.
    Call,
    /// A member access through an import namespace, such as `ns.K`, not already recorded as a call.
    /// This describes syntax, not a guarantee that the member is a constant rather than a function.
    Value,
    /// A method call whose nominal receiver struct is not declared in this HIR module.
    Method,
}

/// One recognized cross-module use, ready for a caller-owned import resolver.
///
/// IDs and symbols belong to the referring module, not the imported module. Resolving the target
/// and switching to its HIR, type table and interner are the resolver's responsibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportedReference {
    /// Local import binding for `Call`/`Value`, or receiver struct definition for `Method`.
    /// A foreign struct's ID is the identity installed in the referring module's type table.
    pub namespace: DefId,
    /// Referenced member name in the referring module's interner.
    pub member: Symbol,
    /// Reference shape controlling how to interpret `namespace`.
    pub kind: ImportedReferenceKind,
    /// Source byte range of the call or member expression in the body that contains this use.
    pub span: Span,
}

/// Effect classification exchanged between a module walk and an import resolver.
///
/// This is not an execution result: even `Pure` says nothing about termination, MIR support or
/// whether evaluation can produce a representable literal. [`function_effect`] uses the same type
/// for its result; import resolvers use it for values as well as callees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportedCallee {
    /// No forbidden effect was found within the analysis and references that were resolved.
    Pure,
    /// A known forbidden effect, with an owned, already-spelled diagnostic call chain.
    Effect {
        /// Stable effect argument, such as `ad`, `await`, `async`, `externa`, `lege` or `scribe`.
        /// Consumers pass it through unchanged rather than localizing it here.
        effect: &'static str,
        /// Hops from the callee itself to the function performing the effect.
        /// The first hop is replaced with the referring module's import spelling when composed.
        /// An empty chain is allowed and adds no hops beyond that spelled import reference.
        chain: Vec<String>,
    },
    /// The resolver cannot establish the answer; callers must not treat this as permission to run.
    Unavailable,
}

/// Caller-supplied cross-module effect answers for the uses met by [`function_effect`].
///
/// Implementations interpret references in the current referring module's identity and symbol
/// context, then resolve the target in its own context. Missing bodies or unsupported lookups must
/// return `ImportedCallee::Unavailable`, not a guessed `Pure`. Queries may repeat, so any memo must
/// remain valid for the same analyzed inputs. This pass neither loads modules nor validates
/// answers.
pub trait ImportedEffects {
    /// Classify one namespace call, member value or foreign method reference.
    ///
    /// An effect chain begins at the target member, not at the referring function. Returned strings
    /// are owned because the target may use a different interner. The mutable receiver permits
    /// resolver caches or recursion guards. Callback effects and panics belong to the provider.
    fn callee(&mut self, reference: &ImportedReference) -> ImportedCallee;
}

/// List recognized import references in a definition and its reachable local callees.
///
/// `site` may identify a function, method or known static initializer in `hir`; `types` must belong
/// to that module. Bodies are visited breadth-first over local synchronous callees, each definition
/// once, with references in each body's visitor order. Other static initializers and nested local
/// sites are not followed. The inputs remain unchanged and no import resolver is called.
///
/// A namespace call's callee member is not also reported as a value access. Separate source uses
/// remain separate entries, even if they resolve to the same member. An empty vector means no
/// recognized references were found, also the result for an unknown definition; it is not a general
/// proof that arbitrary dynamic calls stay in the module. Selective imports are not namespace uses.
///
/// # Panics
///
/// Panics if an inspected receiver type ID is outside `types`.
#[must_use]
pub fn imported_references(
    hir: &HirModule,
    types: &TypeTable,
    site: DefId,
) -> Vec<ImportedReference> {
    let mut graph = Graph::new(hir, types, &scan_locals(hir));
    let mut references = Vec::new();
    let mut seen = FxHashSet::from_iter([site]);
    let mut queue = VecDeque::from([site]);
    while let Some(next) = queue.pop_front() {
        let facts = graph.facts(next);
        references.extend(facts.imports.iter().copied());
        for (callee, _) in facts.callees.clone() {
            if seen.insert(callee) {
                queue.push_back(callee);
            }
        }
    }
    references
}

/// Find a forbidden effect reachable from one local definition, consulting an import resolver.
///
/// Supply a known function, method or static initializer as `root`, its resolved/typechecked HIR,
/// the matching type table and interner, and `imports` scoped to that same referring module.
/// Search order per body is its own first effect, then local callees in collection order, then
/// import references. The first non-`Pure` answer wins, including `Unavailable`; later effects need
/// not be inspected. Recursion is guarded within the query.
///
/// An effect chain starts at `root`; namespace hops use `<binding>.<member>`, honoring aliases,
/// while foreign methods use the member name alone. Other static initializers and nested local
/// sites are not followed. An unknown root has empty facts and returns `Pure`, not `Unavailable`:
/// the caller must resolve definitions before using this query as an admission check.
///
/// HIR and arenas are unchanged; the resolver may mutate its own state. `Pure` only classifies the
/// recognized effect graph, not termination, dynamic-call targets or successful MIR evaluation.
///
/// # Panics
///
/// Panics if an inspected type ID or resolved symbol is outside its supplied arena. Panics from
/// `imports` are not caught.
#[must_use]
pub fn function_effect(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    root: DefId,
    imports: &mut dyn ImportedEffects,
) -> ImportedCallee {
    let mut graph = Graph::new(hir, types, &scan_locals(hir));
    let mut search = EffectSearch {
        interner,
        imports,
        memo: FxHashMap::default(),
    };
    search.run(&mut graph, root, &mut FxHashSet::default())
}

/// Per-query effect traversal with caller-owned import resolution and local definition memoization.
struct EffectSearch<'i> {
    interner: &'i Interner,
    imports: &'i mut dyn ImportedEffects,
    memo: FxHashMap<DefId, ImportedCallee>,
}

impl EffectSearch<'_> {
    /// Reuse completed answers and cut active recursion without treating recursion as an effect.
    fn run(
        &mut self,
        graph: &mut Graph<'_>,
        def_id: DefId,
        visiting: &mut FxHashSet<DefId>,
    ) -> ImportedCallee {
        if let Some(known) = self.memo.get(&def_id) {
            return known.clone();
        }
        if !visiting.insert(def_id) {
            // Cut the active back edge: its target is already being inspected by an outer frame.
            return ImportedCallee::Pure;
        }
        let found = self.search(graph, def_id, visiting);
        visiting.remove(&def_id);
        self.memo.insert(def_id, found.clone());
        found
    }

    /// Prefer a body's direct effect to longer chains, and local chains to imported ones.
    /// Snapshot the facts so recursive graph queries do not keep its lazy cache borrowed.
    fn search(
        &mut self,
        graph: &mut Graph<'_>,
        def_id: DefId,
        visiting: &mut FxHashSet<DefId>,
    ) -> ImportedCallee {
        let name = graph
            .name_of(def_id)
            .map_or_else(String::new, |name| self.interner.resolve(name).to_owned());
        let (effect, callees, references) = {
            let facts = graph.facts(def_id);
            (facts.effect, facts.callees.clone(), facts.imports.clone())
        };
        if let Some((effect, _)) = effect {
            return ImportedCallee::Effect {
                effect,
                chain: vec![name],
            };
        }
        for (callee, _) in callees {
            match self.run(graph, callee, visiting) {
                ImportedCallee::Pure => {}
                ImportedCallee::Effect { effect, mut chain } => {
                    chain.insert(0, name);
                    return ImportedCallee::Effect { effect, chain };
                }
                ImportedCallee::Unavailable => return ImportedCallee::Unavailable,
            }
        }
        for reference in references {
            match self.imports.callee(&reference) {
                ImportedCallee::Pure => {}
                ImportedCallee::Effect { effect, chain } => {
                    // The target's first hop names the same callee as our import spelling.
                    // Replacing it avoids a duplicated member and keeps the caller's alias.
                    let mut hops = vec![name, graph.spell(&reference, self.interner)];
                    hops.extend(chain.into_iter().skip(1));
                    return ImportedCallee::Effect {
                        effect,
                        chain: hops,
                    };
                }
                ImportedCallee::Unavailable => return ImportedCallee::Unavailable,
            }
        }
        ImportedCallee::Pure
    }
}

// GRAPH

/// A forbidden effect reached from a body, with a span rewritten at each caller boundary.
#[derive(Debug, Clone)]
struct Violation {
    /// Canonical diagnostic argument retained from the originating effect.
    effect: &'static str,
    /// Direct effect span, or the call/reference span in the current caller after propagation.
    span: Span,
    /// Callee names below the current body, ending at the function performing the effect.
    /// Empty for a direct effect; the site name is prepended only when forming its diagnostic.
    chain: Vec<Symbol>,
}

/// Direct observations of one function body or static initializer, not a transitive summary.
#[derive(Default)]
struct Facts {
    /// First forbidden effect in collection order; `None` means none was observed in this body.
    effect: Option<(&'static str, Span)>,
    /// Local synchronous functions with bodies, paired with their call or value-reference spans.
    /// Repeated references are retained in visitor order.
    callees: Vec<(DefId, Span)>,
    /// Known static reads and contained local-site dependencies, possibly repeated.
    statics: Vec<DefId>,
    /// Cross-module references in visitor order; not resolved by the collector.
    imports: Vec<ImportedReference>,
}

/// Module-local definition indexes with lazily collected body facts and local-effect results.
///
/// Ordinary statics are indexed too: dependency traversal must cross their initializers even though
/// evaluation returns only `praefixum` sites. Locals borrow no `LocalScan` storage; their cloned
/// initializers keep the graph independent of the temporary discovery scan.
struct Graph<'a> {
    /// Type arena paired with the borrowed HIR, used only to recognize receiver structs.
    types: &'a TypeTable,
    /// Free functions and struct methods, keyed by definition rather than spelling.
    functions: FxHashMap<DefId, &'a HirFunction>,
    /// Nominal local struct and member name to method definition.
    methods: FxHashMap<(DefId, Symbol), DefId>,
    /// Static definitions (top-level constants, genus fields, local
    /// `praefixum` constants) → initializer.
    statics: FxHashMap<DefId, (Symbol, Cow<'a, HirExpression>)>,
    /// Definitions collected so far; an absent entry has not yet been walked.
    facts: FxHashMap<DefId, Facts>,
    /// Local-effect query results; a stored `None` is reused as no violation found.
    violations: FxHashMap<DefId, Option<Violation>>,
    /// Namespace import bindings → the local name (alias, else exported name).
    namespaces: FxHashMap<DefId, Symbol>,
    /// Structs declared in this module.
    local_structs: FxHashSet<DefId>,
}

impl<'a> Graph<'a> {
    /// Index declarations without traversing bodies; only non-selective imports are namespaces.
    /// The supplied scan must have been collected from the same HIR.
    fn new(hir: &'a HirModule, types: &'a TypeTable, scan: &LocalScan) -> Self {
        let mut graph = Self {
            types,
            functions: FxHashMap::default(),
            methods: FxHashMap::default(),
            statics: FxHashMap::default(),
            facts: FxHashMap::default(),
            violations: FxHashMap::default(),
            namespaces: FxHashMap::default(),
            local_structs: FxHashSet::default(),
        };
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Import(import) if !import.selective => {
                    for bound in &import.items {
                        graph
                            .namespaces
                            .insert(bound.def_id, bound.alias.unwrap_or(bound.name));
                    }
                }
                HirItemKind::Function(function) => {
                    graph.functions.insert(item.def_id, function);
                }
                HirItemKind::Constant(konst) => {
                    graph
                        .statics
                        .insert(item.def_id, (konst.name, Cow::Borrowed(&konst.value)));
                }
                HirItemKind::Struct(strukt) => {
                    graph.local_structs.insert(item.def_id);
                    for method in &strukt.methods {
                        graph.functions.insert(method.def_id, &method.func);
                        graph
                            .methods
                            .insert((item.def_id, method.func.name), method.def_id);
                    }
                    for field in &strukt.fields {
                        if let Some(init) = &field.init {
                            graph
                                .statics
                                .insert(field.def_id, (field.name, Cow::Borrowed(init)));
                        }
                    }
                }
                _ => {}
            }
        }
        for local in &scan.sites {
            graph.statics.insert(
                local.site.def_id,
                (local.site.name, Cow::Owned(local.init.clone())),
            );
        }
        graph
    }

    /// Resolve a diagnostic name from this graph; unknown definitions have no name.
    fn name_of(&self, def_id: DefId) -> Option<Symbol> {
        self.functions
            .get(&def_id)
            .map(|function| function.name)
            .or_else(|| self.statics.get(&def_id).map(|(name, _)| *name))
    }

    /// `<binding>.<member>`; a method on a foreign struct has no binding and
    /// is spelled by its member alone.
    fn spell(&self, reference: &ImportedReference, interner: &Interner) -> String {
        let member = interner.resolve(reference.member);
        match self.namespaces.get(&reference.namespace) {
            Some(binding) => format!("{}.{member}", interner.resolve(*binding)),
            None => member.to_owned(),
        }
    }

    /// Collect a function body or static initializer once and return its direct observations.
    /// Unknown IDs receive empty facts rather than an unavailable/error classification.
    fn facts(&mut self, def_id: DefId) -> &Facts {
        if !self.facts.contains_key(&def_id) {
            let mut collector = Collector {
                graph: self,
                facts: Facts::default(),
                reported: FxHashSet::default(),
            };
            if let Some(function) = collector.graph.functions.get(&def_id).copied() {
                collector.function(function);
            } else if let Some((_, init)) = collector.graph.statics.get(&def_id) {
                collector.visit_expr(init);
            }
            let facts = collector.facts;
            self.facts.insert(def_id, facts);
        }
        &self.facts[&def_id]
    }

    /// Find a site's local effect without crossing reads of other static initializers or imports.
    fn site_violation(&mut self, def_id: DefId) -> Option<Violation> {
        self.violation(def_id, &mut FxHashSet::default())
    }

    /// Search direct effects before callees, memoizing results and cutting active call recursion.
    /// Call-edge spans are propagated outward so a site's diagnostic points inside that site.
    fn violation(&mut self, def_id: DefId, visiting: &mut FxHashSet<DefId>) -> Option<Violation> {
        if let Some(known) = self.violations.get(&def_id) {
            return known.clone();
        }
        if !visiting.insert(def_id) {
            // Cut the active back edge: its target is already being inspected by an outer frame.
            return None;
        }
        let (effect, callees) = {
            let facts = self.facts(def_id);
            (facts.effect, facts.callees.clone())
        };
        let mut found = effect.map(|(effect, span)| Violation {
            effect,
            span,
            chain: Vec::new(),
        });
        if found.is_none() {
            for (callee, span) in callees {
                if let Some(mut inner) = self.violation(callee, visiting) {
                    let name = self.functions[&callee].name;
                    inner.chain.insert(0, name);
                    // Keep the chain's cause, but locate the error where this caller reaches it.
                    inner.span = span;
                    found = Some(inner);
                    break;
                }
            }
        }
        visiting.remove(&def_id);
        self.violations.insert(def_id, found.clone());
        found
    }

    /// Collect statics reached through local callees, stopping at static-initializer boundaries.
    /// A separate traversal follows those initializers, keeping call recursion distinct from a
    /// static dependency cycle and ensuring contained local sites become ordering dependencies.
    fn static_reads(&mut self, def_id: DefId) -> FxHashSet<DefId> {
        let mut reads = FxHashSet::default();
        let mut seen = FxHashSet::default();
        let mut stack = vec![def_id];
        while let Some(next) = stack.pop() {
            if !seen.insert(next) {
                continue;
            }
            let facts = self.facts(next);
            reads.extend(facts.statics.iter().copied());
            stack.extend(facts.callees.iter().map(|(callee, _)| *callee));
        }
        reads
    }

    /// Traverse from each requested site, retaining only those sites in dependency post-order.
    /// On failure, identify the outer site being visited rather than reconstructing the cycle.
    fn order(&mut self, sites: &[PraefixumSite]) -> Result<Vec<PraefixumSite>, StaticCycle> {
        let by_def: FxHashMap<DefId, PraefixumSite> =
            sites.iter().map(|site| (site.def_id, *site)).collect();
        let mut state: FxHashMap<DefId, bool> = FxHashMap::default();
        let mut order = Vec::new();
        for site in sites {
            self.visit_static(site.def_id, &by_def, &mut state, &mut order)
                .map_err(|()| StaticCycle {
                    name: site.name,
                    span: site.span,
                })?;
        }
        Ok(order)
    }

    /// Depth-first post-order over static dependencies, including ordinary static intermediates.
    /// In `state`, absence means unvisited, `false` means active and `true` means complete. An
    /// edge back to an active static fails, whereas recursive calls alone do not form this cycle.
    fn visit_static(
        &mut self,
        def_id: DefId,
        sites: &FxHashMap<DefId, PraefixumSite>,
        state: &mut FxHashMap<DefId, bool>,
        order: &mut Vec<PraefixumSite>,
    ) -> Result<(), ()> {
        match state.get(&def_id) {
            Some(true) => return Ok(()),
            Some(false) => return Err(()),
            None => {}
        }
        state.insert(def_id, false);
        let mut reads: Vec<DefId> = self.static_reads(def_id).into_iter().collect();
        // Set iteration must not choose the dependency order or which cycle is encountered first.
        reads.sort_by_key(|def| def.0);
        for read in reads {
            if self.statics.contains_key(&read) {
                self.visit_static(read, sites, state, order)?;
            }
        }
        state.insert(def_id, true);
        if let Some(site) = sites.get(&def_id) {
            order.push(*site);
        }
        Ok(())
    }
}

/// Read-only body visitor that separates local calls, static dependencies and unresolved imports.
///
/// Collection is syntactic and conservative: branches and closure bodies are visited regardless of
/// runtime reachability, and named functions used as values count as potential callees. Nested
/// local sites form separate static dependencies instead of contributing their bodies to these
/// facts.
struct Collector<'g, 'a> {
    graph: &'g Graph<'a>,
    facts: Facts,
    /// Namespace callees already reported as a `Call`, so the walk into the callee does not report
    /// the same member again as a `Value`. Pointers identify nodes only during this immutable body
    /// walk; they are compared, never dereferenced or retained afterward.
    reported: FxHashSet<*const HirExpression>,
}

impl Collector<'_, '_> {
    /// Classify function-level restrictions before inspecting its body. Async/bodyless roots lack
    /// a call-site span here; callers that reach them supply their own reference span instead.
    fn function(&mut self, function: &HirFunction) {
        if function.is_async {
            self.effect("async", Span::default());
        }
        match &function.body {
            Some(body) => self.visit_block(body),
            None => self.effect("externa", Span::default()),
        }
    }

    /// Preserve the first effect so later observations cannot change the selected diagnostic.
    fn effect(&mut self, effect: &'static str, span: Span) {
        if self.facts.effect.is_none() {
            self.facts.effect = Some((effect, span));
        }
    }

    /// Classify known async/bodyless functions at the reference, otherwise add a traversable edge.
    /// Unknown definitions are ignored here; import namespace uses have a separate representation.
    fn call(&mut self, def_id: DefId, span: Span) {
        if let Some(function) = self.graph.functions.get(&def_id) {
            if function.is_async {
                self.effect("async", span);
            } else if function.body.is_none() {
                self.effect("externa", span);
            } else {
                self.facts.callees.push((def_id, span));
            }
        }
    }

    /// Recognize only a direct path to a non-selective import binding; wrappers are not resolved.
    fn namespace_of(&self, object: &HirExpression) -> Option<DefId> {
        match object.kind {
            HirExpressionKind::Path(def_id) if self.graph.namespaces.contains_key(&def_id) => {
                Some(def_id)
            }
            _ => None,
        }
    }

    /// Retain an unresolved use for the caller's module resolver, without assuming it is pure.
    fn import(
        &mut self,
        namespace: DefId,
        member: Symbol,
        kind: ImportedReferenceKind,
        span: Span,
    ) {
        self.facts.imports.push(ImportedReference {
            namespace,
            member,
            kind,
            span,
        });
    }

    /// Recognize namespace calls first, then nominal struct methods after stripping type aliases.
    /// Local structs use the method index; a nonlocal struct emits an import reference. Missing
    /// receiver types, other type shapes and absent methods on local structs contribute no edge.
    fn method(&mut self, receiver: &HirExpression, name: Symbol, span: Span) {
        if let Some(namespace) = self.namespace_of(receiver) {
            self.import(namespace, name, ImportedReferenceKind::Call, span);
            return;
        }
        let Some(mut ty) = receiver.ty else {
            return;
        };
        loop {
            match self.graph.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Struct(owner) => {
                    if let Some(method) = self.graph.methods.get(&(*owner, name)).copied() {
                        self.call(method, span);
                    } else if !self.graph.local_structs.contains(owner) {
                        self.import(*owner, name, ImportedReferenceKind::Method, span);
                    }
                    return;
                }
                _ => return,
            }
        }
    }
}

impl HirVisitor for Collector<'_, '_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if local.is_await {
            let span = local
                .init
                .as_ref()
                .map_or(Span::default(), |init| init.span);
            self.effect("await", span);
        }
        if local.init.as_ref().is_some_and(is_praefixum) {
            // A local `praefixum` is its own site. The body that contains it
            // reads its substituted value: callers wait for the site.
            self.facts.statics.push(local.def_id);
            return;
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Ad { .. } => self.effect("ad", expr.span),
            HirExpressionKind::Reddet(_)
            | HirExpressionKind::Tacebit(_)
            | HirExpressionKind::Cede(_) => self.effect("await", expr.span),
            HirExpressionKind::ReadLine(_) => self.effect("lege", expr.span),
            HirExpressionKind::Scribe(..) => self.effect("scribe", expr.span),
            HirExpressionKind::Path(def_id) => {
                if self.graph.statics.contains_key(def_id) {
                    self.facts.statics.push(*def_id);
                } else if self.graph.functions.contains_key(def_id) {
                    // A named function used as a value may be called later.
                    self.call(*def_id, expr.span);
                }
            }
            HirExpressionKind::MethodCall(receiver, name, ..) => {
                self.method(receiver, *name, expr.span);
            }
            HirExpressionKind::Call(callee, ..) => {
                if let HirExpressionKind::Field(object, member) = &callee.kind
                    && let Some(namespace) = self.namespace_of(object)
                {
                    // The field node is visited next as part of the callee subtree. Its identity
                    // distinguishes this call use from other accesses to the same namespace member.
                    self.reported.insert(std::ptr::from_ref(callee.as_ref()));
                    self.import(namespace, *member, ImportedReferenceKind::Call, expr.span);
                }
            }
            HirExpressionKind::Field(object, member) => {
                if !self.reported.contains(&std::ptr::from_ref(expr))
                    && let Some(namespace) = self.namespace_of(object)
                {
                    self.import(namespace, *member, ImportedReferenceKind::Value, expr.span);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}
