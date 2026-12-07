//! Declaration collection, constant initialization ordering, and file-scope C function emission.
//!
//! Receives analyzed HIR through an `Emitter` with the matching type arena, interner-backed name
//! catalog, and caller-supplied package facts. Class/enum layouts are collected first, callable
//! signatures next, dependency-ordered constants next, and function bodies last. This admits
//! forward calls, recursion, and constructors with method hooks without re-resolving names.
//! `genus.rs` and `enumeration.rs` own layout details; `expr.rs` and `stmt.rs` emit body contents.
//!
//! Constant ordering sees direct HIR references among this module's module/class constants, not
//! dependencies hidden inside called functions. Definition IDs must be unique and tables must
//! share the module's identity namespace. Signature parameter arrays remain parallel. Outputs
//! separate declarations, entry-time assignments, and function text without linkage prefixes.
//! `lib.rs` writes entry code and synthesized helpers before finalizing linkage, because later
//! calls can make an earlier function used. Layout emission also waits for genus-list discovery.
//!
//! C names are prefixed and claimed within scopes. Package exports require a fixed shared symbol
//! and reject local collisions; reached imports get prototypes rather than definitions. Import
//! paths are not opened or linked here: relative imports require caller-supplied package facts.
//! Unsupported declarations, missing semantic facts, and invalid signatures return `CodegenError`;
//! direct constant cycles return a named cycle error. Out-of-range types or symbols can panic
//! in arena lookup. The enclosing pass discards partial mutations on failure. No files are written,
//! diagnostics rendered, processes launched, or generated initializers executed during emission.

use crate::error::{constant_cycle, not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::names::Namer;
use crate::ty::{Inner, Ty, classify, returns};
use crate::{Emitter, Local};
use handroll::FxHashSet;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::ident::sanitize_ident;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirAnnotation, HirConst, HirExpression, HirExpressionKind, HirForMode, HirFunction,
    HirItem, HirItemKind, HirLiteral, HirModule, HirParamMode, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{Type, TypeTable};
use std::fmt::Write as _;

/// Checked direct-call surface of a same-module function or genus method.
///
/// Stored by function `DefId` before any body is written. `params`, `pointee`, and `omissions`
/// have equal lengths and declaration order; hidden arena/receiver/channel slots are not entries
/// in these arrays. The chosen arena ABI is held on `Emitter`, not this record. This does not
/// describe a first-class function pointer's type; that spelling comes from `Ty::Func`.
pub(crate) struct Function {
    /// Claimed C function symbol, without return type or linkage prefix.
    pub(crate) name: String,
    /// Storage classes of source parameters in declaration order, empty for no source parameters.
    pub(crate) params: Vec<Ty>,
    /// Per parameter, whether its C storage is a pointer to the caller's cell:
    /// a `ref`/`mut` scalar (or ref optional scalar) parameter. Parallel to
    /// `params`; the call site passes an address, and the body dereferences.
    pub(crate) pointee: Vec<bool>,
    /// Call-site behavior when an argument is absent, parallel to `params`.
    /// Default expressions are evaluated by the caller; plain optional slots receive none.
    pub(crate) omissions: Vec<Omission>,
    /// `None` for a function with no result (`void`).
    pub(crate) ret: Option<Ty>,
    /// The CLI argument-record parameter of an `@ command` function, rendered
    /// in C (`faber_cli_args_1 l_args`); `None` for ordinary signatures.
    pub(crate) cli_param: Option<String>,
    /// Alternate-exit payload class, or `None` for no error channel.
    /// Payloads require pointer representation because `faber_chan.value` is an unowned
    /// `const void *`; the channel itself is passed in a hidden final parameter.
    pub(crate) err: Option<Ty>,
    /// Owning genus for a method, or `None` for a top-level function.
    /// The receiver follows the hidden arena when enabled, otherwise it is the first parameter.
    pub(crate) receiver: Option<DefId>,
    /// Concrete instance layout a method copy belongs to, or `None` for an ordinary method.
    /// The receiver's C type is this layout, while `self` keeps its source identity.
    pub(crate) instance: Option<DefId>,
    /// Finite async functions use this same result ABI when an await-binding runs them to
    /// completion. The flag prevents an un-awaited call from being mistaken for its payload.
    pub(crate) is_async: bool,
    /// Whether the source declaration is a device kernel and must keep its kernel lane route.
    pub(crate) is_kernel: bool,
    /// Generators, sync or async, expose separate init/resume entry points rather than a C return value.
    pub(crate) generator: bool,
    /// Whether this function's body settled `static` (including an unmarked `@ public` export
    /// inferred `static`) and therefore lowers without `faber_a`.
    pub(crate) is_static_body: bool,
    /// Whether this function's C signature includes the hidden `faber_arena *` parameter.
    /// `false` when the module has no arena or when a settled-static function elides it.
    pub(crate) takes_arena: bool,
    /// Internal arena-elided C symbol for an unmarked `@ public` export that inferred `static`.
    /// When `Some`, the exported symbol `name` keeps `faber_arena *` to match `InterfaceCallable.is_static == false`
    /// and delegates to this internal `static` body; same-module direct calls and thunks target it directly.
    pub(crate) static_target: Option<String>,
    /// Caller-owned out-storage layout when a settled-static body returns a pointer-backed aggregate.
    pub(crate) sret: Option<crate::static_stack::StaticSret>,
}

impl Function {
    /// Target C symbol and arena flag for same-module direct calls and function-value thunks.
    pub(crate) fn direct_call_target(&self) -> (&str, bool) {
        match &self.static_target {
            Some(target) => (target.as_str(), false),
            None => (self.name.as_str(), self.takes_arena),
        }
    }
}

/// What fills an argument a call leaves out, per parameter.
#[derive(Debug, Clone)]
pub(crate) enum Omission {
    /// A call without this argument is rejected.
    Required,
    /// A bare optional slot receives the none representation of its optional storage class.
    Omitted,
    /// The analyzed default expression evaluated at each omitted call site, not in the callee.
    Default(Box<HirExpression>),
}

/// What a `return` in the body being written means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Returns {
    /// Entry-body returns use the process-success convention, rather than a source return type.
    Main,
    /// A function with no C result; return emission must not provide a value.
    Void,
    /// A function whose returns must settle to this storage class, including checked stores.
    /// This is the normal result only; the alternate-exit channel is tracked separately.
    Value(Ty),
    /// A generator body yields this element class and returns its continuation status.
    Generator(Ty),
}

/// One function's text before its storage class is known: whether it carries
/// `__attribute__((unused))` depends on calls written later (the entry block
/// and later functions), so the text is held without its `static` prefix.
pub(crate) struct FunctionText {
    /// Function identity used to decide whether any emitted call reaches this definition.
    pub(crate) def_id: DefId,
    /// `<ret> f_name(<unnamed params>)`, no terminator.
    prototype: String,
    /// `<ret> f_name(<named params>) {…}\n`.
    definition: String,
    /// Optional internal arena-elided `static` prototype emitted before an unmarked exported wrapper.
    static_prototype: Option<String>,
    /// Optional internal arena-elided `static` body emitted before an unmarked exported wrapper.
    static_definition: Option<String>,
    /// Another unit imports this function: it defines with external linkage
    /// so the importer's translation unit can call it.
    exported: bool,
    /// This entry contains paired init/resume declarations and definitions.
    generator: bool,
}

/// A borrowed declaration or collected class-constant key used after dependency ordering.
///
/// Module initializers retain their original item for storage qualifiers and definition identity;
/// class initializers use the already collected `Genus` record instead.
#[derive(Clone, Copy)]
enum ConstantSource<'a> {
    /// Original module item and its constant payload; both borrow the input HIR.
    Module(&'a HirItem, &'a HirConst),
    /// `(genus_definition, constant_field_definition)` in this module's ID namespace.
    Class(DefId, DefId),
}

/// One vertex in the module-wide constant graph, before any initializer is emitted.
///
/// Its vector position supplies deterministic traversal order, not a semantic identity.
struct ConstantNode<'a> {
    /// Unique constant definition ID, shared by the inventory and dependency indices.
    def_id: DefId,
    /// Source spelling, qualified by class name when applicable, for cycle diagnostics.
    label: String,
    /// Analyzed initializer whose direct constant references form outgoing dependency edges.
    value: &'a HirExpression,
    /// Class/member lookup key for a field read; `None` denotes a module constant.
    class_key: Option<(DefId, Symbol)>,
    /// How to find storage and emit this initializer after its dependencies.
    source: ConstantSource<'a>,
}

/// HIR-only dependency collector; it does not follow call targets or consult effect facts.
///
/// Walking all children includes syntactic references in conditional or nested expressions,
/// even if a particular execution would not evaluate them. Repeated references collapse.
struct ConstantDependencies<'a> {
    /// Definitions recognized when an initializer contains a resolved `Path`.
    module_constants: &'a handroll::FxHashSet<DefId>,
    /// Resolved type/member pairs recognized in `Field(Path(genus), name)` expressions.
    class_constants: &'a handroll::FxHashMap<(DefId, Symbol), DefId>,
    /// Borrowed result set for one initializer, containing only known constant definitions.
    found: &'a mut handroll::FxHashSet<DefId>,
}

impl HirVisitor for ConstantDependencies<'_> {
    /// Record recognized references, then continue into children without resolving names again.
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) if self.module_constants.contains(def_id) => {
                self.found.insert(*def_id);
            }
            HirExpressionKind::Field(base, name) => {
                if let HirExpressionKind::Path(genus_id) = &base.kind
                    && let Some(def_id) = self.class_constants.get(&(*genus_id, *name))
                {
                    self.found.insert(*def_id);
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

/// Collect function definitions referenced by any expression in the module.
///
/// This is intentionally syntactic, not an entry-reachability analysis: a reference from an
/// otherwise-unused function still prevents omission. That conservative rule lets executable
/// modules omit only declarations no HIR expression names at all, without overlooking function
/// values or calls hidden in nested blocks.
#[derive(Default)]
struct FunctionReferences(FxHashSet<DefId>);

impl HirVisitor for FunctionReferences {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def_id) = &expr.kind {
            self.0.insert(*def_id);
        }
        walk_expr(self, expr);
    }
}

/// Whether this expression is a direct call to one of the module's generators.
fn calls_local_generator(expr: &HirExpression, generators: &FxHashSet<DefId>) -> bool {
    let HirExpressionKind::Call(callee, ..) = &expr.kind else {
        return false;
    };
    let HirExpressionKind::Path(def_id) = &callee.kind else {
        return false;
    };
    generators.contains(def_id)
}

/// Find generator-body forms whose continuation or environment is not represented by this
/// backend. This scan runs before yield-shape admission so unsupported forms retain their identity.
fn generator_yield_refusal(
    body: Option<&radix_hir::HirBlock>,
    generators: &FxHashSet<DefId>,
) -> Option<&'static str> {
    struct HasYield(bool);
    impl HirVisitor for HasYield {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Yield(_)) {
                self.0 = true;
            } else {
                walk_expr(self, expr);
            }
        }
    }
    fn has_yield(expr: &HirExpression) -> bool {
        let mut found = HasYield(false);
        found.visit_expr(expr);
        found.0
    }
    fn statement_has_yield(statement: &radix_hir::HirStatement) -> bool {
        let mut found = HasYield(false);
        found.visit_stmt(statement);
        found.0
    }
    fn inspect_block(
        block: &radix_hir::HirBlock,
        generators: &FxHashSet<DefId>,
    ) -> Option<&'static str> {
        for statement in &block.statements {
            match &statement.kind {
                HirStatementKind::Expr(expr) => {
                    if let Some(refusal) = inspect_expr(expr, generators) {
                        return Some(refusal);
                    }
                }
                HirStatementKind::Local(local) if local.init.as_ref().is_some_and(has_yield) => {
                    return Some("yield inside local binding");
                }
                HirStatementKind::Return(value) if value.as_ref().is_some_and(has_yield) => {
                    return Some("yield inside return");
                }
                _ if statement_has_yield(statement) => return Some("yield inside statement"),
                _ => {}
            }
        }
        if block.expr.as_ref().is_some_and(|expr| has_yield(expr)) {
            return Some("yield inside block tail");
        }
        None
    }
    fn inspect_expr(expr: &HirExpression, generators: &FxHashSet<DefId>) -> Option<&'static str> {
        match &expr.kind {
            HirExpressionKind::Yield(value) => {
                has_yield(value).then_some("yield inside yield value")
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                let contains = has_yield(expr);
                if !contains {
                    return None;
                }
                if then_catch.is_some() {
                    return Some("yield inside conditional with catch");
                }
                if has_yield(cond) {
                    return Some("yield inside conditional condition");
                }
                if let Some(refusal) = inspect_block(then_block, generators) {
                    return Some(refusal);
                }
                if let Some(other) = else_block
                    && let Some(refusal) = inspect_block(other, generators)
                {
                    return Some(refusal);
                }
                None
            }
            HirExpressionKind::While(cond, block) => {
                if !has_yield(expr) {
                    return None;
                }
                if has_yield(cond) {
                    return Some("yield inside while condition");
                }
                inspect_block(block, generators)
            }
            HirExpressionKind::Loop(block) | HirExpressionKind::Block(block) => {
                if has_yield(expr) {
                    inspect_block(block, generators)
                } else {
                    None
                }
            }
            HirExpressionKind::For {
                mode: HirForMode::Range,
                iter,
                body,
                ..
            } if matches!(iter.kind, HirExpressionKind::Range { .. }) => {
                if !has_yield(expr) {
                    return None;
                }
                if has_yield(iter) {
                    return Some("yield inside range expression");
                }
                inspect_block(body, generators)
            }
            // A generator consumed by this one keeps its continuation in an embedded frame, so a
            // yield in the loop body (including inside a conditional) needs no C local across it.
            HirExpressionKind::For {
                mode: HirForMode::From,
                iter,
                body,
                ..
            } if calls_local_generator(iter, generators) => {
                if !has_yield(expr) {
                    return None;
                }
                if has_yield(iter) {
                    return Some("yield inside iteration expression");
                }
                inspect_block(body, generators)
            }
            other if has_yield(expr) => Some(match other {
                HirExpressionKind::Match { .. } => "yield inside match",
                HirExpressionKind::For { .. } | HirExpressionKind::ForRange { .. } => {
                    "yield inside iteration loop"
                }
                HirExpressionKind::Handled { .. } => "yield inside handled block",
                HirExpressionKind::Call(..) => "yield inside call",
                HirExpressionKind::Assign(..) => "yield inside assignment",
                _ => "yield inside expression",
            }),
            _ => None,
        }
    }
    body.and_then(|block| inspect_block(block, generators))
}

fn generator_body_refusal(body: Option<&radix_hir::HirBlock>) -> Option<&'static str> {
    struct Admission {
        match_depth: usize,
        refusal: Option<&'static str>,
    }

    impl HirVisitor for Admission {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.refusal.is_some() {
                return;
            }
            match &expr.kind {
                HirExpressionKind::Closure(..) => {
                    self.refusal = Some("closure in a generator body");
                    return;
                }
                HirExpressionKind::Yield(_) if self.match_depth > 0 => {
                    self.refusal = Some("yield inside match");
                    return;
                }
                HirExpressionKind::Match { .. } => {
                    self.match_depth += 1;
                    walk_expr(self, expr);
                    self.match_depth -= 1;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut admission = Admission {
        match_depth: 0,
        refusal: None,
    };
    if let Some(body) = body {
        admission.visit_block(body);
    }
    admission.refusal
}

/// Whether a function signature contains a deferred/stream carrier unsupported by C.
///
/// Aliases and ordinary containers are followed because `classify` reaches their element types
/// while deciding the C representation. Function-value signatures and unrelated unsupported
/// classes remain outside this predicate, so this never broadens omission beyond async/generator
/// declarations.
fn contains_deferred_type(types: &TypeTable, ty: radix_hir::TypeId) -> bool {
    match types.get(ty) {
        Type::Promise(_) | Type::PromiseFailable(..) | Type::Cursor(_) | Type::AsyncCursor(..) => {
            true
        }
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Array(inner)
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedArray { element: inner, .. }
        | Type::Option(inner)
        | Type::Set(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::BoundedStack { element: inner, .. } => contains_deferred_type(types, *inner),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            contains_deferred_type(types, *key) || contains_deferred_type(types, *value)
        }
        _ => false,
    }
}

/// A top-level declaration whose signature asks for C's unsupported deferred-call representation.
fn is_deferred_function(types: &TypeTable, function: &HirFunction) -> bool {
    function.is_async
        || function.is_generator
        || function
            .params
            .iter()
            .any(|param| contains_deferred_type(types, param.ty))
        || function
            .ret_ty
            .is_some_and(|ty| contains_deferred_type(types, ty))
        || function
            .err_ty
            .is_some_and(|ty| contains_deferred_type(types, ty))
}

/// File-scope fragments retained until entry emission finishes discovering calls and helpers.
///
/// Empty strings/vectors mean no declarations of that category, not failure. Function linkage is
/// applied only when rendering final prototypes and definitions from the complete called set.
#[derive(Default)]
pub(crate) struct Items {
    /// Genus declarations, filled by `program` after body emission discovers list-family needs.
    pub(crate) genera: String,
    /// Collected class/enum IDs in source order for deterministic declaration emission.
    pub(crate) genus_order: Vec<DefId>,
    /// Module and class constant storage declarations, preceding function text.
    pub(crate) constants: String,
    /// Generator frame typedefs in embedding order, emitted before prototypes that name them.
    pub(crate) frames: String,
    /// Assignments to module and class constants that cannot be initialized at file scope.
    /// They run in dependency order before entry, using its arena when allocation is required.
    /// Even non-allocating nonliteral expressions can take this path; module-only mode rejects it.
    pub(crate) initializers: String,
    /// Bodies and unnamed prototypes in collected function/method order.
    functions: Vec<FunctionText>,
}

impl Items {
    /// Render one prototype per collected function using the final emitted-call set.
    /// Uncalled private functions are marked unused so legal library declarations do not fail
    /// host warning-as-error builds. Exports always retain external linkage; empty input is empty.
    pub(crate) fn prototypes(&self, called: &FxHashSet<DefId>) -> String {
        let mut out = String::new();
        for function in &self.functions {
            if let Some(static_prototype) = &function.static_prototype {
                writeln!(out, "static {static_prototype};").ok();
            }
            let linkage = storage(called, function);
            if function.generator {
                if let Some((init, resume)) = function.prototype.split_once("\nint ") {
                    writeln!(out, "{linkage}{init};").ok();
                    writeln!(out, "{linkage}int {resume};").ok();
                }
            } else {
                writeln!(out, "{linkage}{};", function.prototype).ok();
            }
        }
        out
    }

    /// Render definitions in collection order with the same linkage policy as their prototypes.
    /// Supply the complete call set after entry and helper emission; no functions are removed.
    pub(crate) fn definitions(&self, called: &FxHashSet<DefId>) -> String {
        let mut out = String::new();
        for function in &self.functions {
            if let Some(static_definition) = &function.static_definition {
                writeln!(out, "static {static_definition}").ok();
            }
            let linkage = storage(called, function);
            if function.generator {
                if let Some((init, resume)) = function.definition.split_once("\nint ") {
                    writeln!(out, "{linkage}{init}").ok();
                    writeln!(out, "{linkage}int {resume}").ok();
                }
            } else {
                writeln!(out, "{linkage}{}", function.definition).ok();
            }
        }
        out
    }
}

/// Order inventory indices so each directly referenced constant precedes its consumer.
///
/// Definition IDs must be unique. Roots and each dependency list follow inventory order; hash
/// iteration cannot change the result or diagnostic path. Empty input returns an empty order.
/// This is a syntactic HIR dependency graph, not interprocedural initialization analysis: a call's
/// arguments are walked but its callee body is not. Both declarations and run-time assignments
/// use the resulting order, keeping dependencies available while later initializers are emitted.
///
/// # Errors
/// Returns `c_constant_initialization_cycle` with a closed source-name path when DFS reaches an
/// active vertex, including a self-reference. There is no partial successful order on failure.
fn constant_initialization_order(nodes: &[ConstantNode<'_>]) -> Result<Vec<usize>, CodegenError> {
    /// Postorder DFS: 0 is unseen, 1 is active on `stack`, and 2 is fully ordered.
    /// Every edge index must be valid for all parallel slices; construction below establishes it.
    /// The active stack also supplies the smallest closed suffix for this detected back edge.
    fn visit(
        index: usize,
        nodes: &[ConstantNode<'_>],
        edges: &[Vec<usize>],
        state: &mut [u8],
        stack: &mut Vec<usize>,
        order: &mut Vec<usize>,
    ) -> Result<(), CodegenError> {
        if state[index] == 2 {
            return Ok(());
        }
        if state[index] == 1 {
            let start = stack
                .iter()
                .position(|active| *active == index)
                .unwrap_or(0);
            let mut names: Vec<_> = stack[start..]
                .iter()
                .map(|active| nodes[*active].label.as_str())
                .collect();
            names.push(nodes[index].label.as_str());
            return Err(constant_cycle(&names.join(" -> ")));
        }
        // An initializer can only be emitted after the cells it reads have been registered.
        // Marking it complete after its dependencies gives that order without reversing edges.
        state[index] = 1;
        stack.push(index);
        for dependency in &edges[index] {
            visit(*dependency, nodes, edges, state, stack, order)?;
        }
        stack.pop();
        state[index] = 2;
        order.push(index);
        Ok(())
    }

    let indices: handroll::FxHashMap<_, _> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.def_id, index))
        .collect();
    let module_constants: handroll::FxHashSet<_> = nodes
        .iter()
        .filter_map(|node| matches!(node.source, ConstantSource::Module(..)).then_some(node.def_id))
        .collect();
    let class_constants: handroll::FxHashMap<_, _> = nodes
        .iter()
        .filter_map(|node| node.class_key.map(|key| (key, node.def_id)))
        .collect();
    let mut edges = vec![Vec::new(); nodes.len()];
    for (index, node) in nodes.iter().enumerate() {
        let mut found = handroll::FxHashSet::default();
        ConstantDependencies {
            module_constants: &module_constants,
            class_constants: &class_constants,
            found: &mut found,
        }
        .visit_expr(node.value);
        let mut dependencies: Vec<_> = found
            .into_iter()
            .filter_map(|def_id| indices.get(&def_id).copied())
            .collect();
        // Hash iteration is arbitrary; inventory order keeps emission and cycle paths repeatable.
        dependencies.sort_unstable();
        edges[index] = dependencies;
    }

    let mut state = vec![0; nodes.len()];
    let mut stack = Vec::new();
    let mut order = Vec::with_capacity(nodes.len());
    for index in 0..nodes.len() {
        visit(index, nodes, &edges, &mut state, &mut stack, &mut order)?;
    }
    Ok(order)
}

/// The C storage class of one function text. A function another unit imports
/// defines with external linkage; a called function is `static`; an uncalled
/// one is `static` and marked unused so `-Wunused-function` stays quiet.
fn storage(called: &FxHashSet<DefId>, function: &FunctionText) -> &'static str {
    if function.exported {
        ""
    } else if called.contains(&function.def_id) {
        "static "
    } else {
        "static __attribute__((unused)) "
    }
}

/// Derive the C symbol shared by a package function export and its importers.
///
/// Prepends `f_` and replaces each non-ASCII-identifier Unicode scalar with `_`, preserving
/// ASCII letters, digits, and underscores. Empty input produces `f_`. The prefix prevents a C
/// keyword or leading digit from becoming the whole identifier. This is a pure spelling policy:
/// it neither reserves the name nor distinguishes source names that sanitize alike. The package
/// caller must reject cross-module collisions, and exporter emission rejects local collisions.
#[must_use]
pub fn sanitize_export_name(export: &str) -> String {
    sanitize_ident(&format!("f_{export}"), "l_")
}

/// Decide whether an emitted initializer can be placed directly in file-scope static storage.
///
/// Accepts a recorded integer constant, or string/ASCII, boolean, float, float-text, or nil literal
/// HIR. Everything else takes the entry-assignment path, including
/// expressions that might happen to be valid C constant expressions. `value` must be the emitted
/// operand for `expr`; this is a narrow syntax/fold predicate, not a parser of the generated text.
pub(crate) fn file_scope_initializer(value: &Operand, expr: &HirExpression) -> bool {
    value.constant.is_some()
        || matches!(
            &expr.kind,
            HirExpressionKind::Literal(
                HirLiteral::String(_)
                    | HirLiteral::Ascii(_)
                    | HirLiteral::Bool(_)
                    | HirLiteral::Infinity
                    | HirLiteral::NaN
                    | HirLiteral::Float(_)
                    | HirLiteral::FloatText { .. }
                    | HirLiteral::Nil
            )
        )
}

impl Emitter<'_> {
    fn item_annotation_is_ignorable(&self, item: &HirItem, annotation: &HirAnnotation) -> bool {
        self.ignorable_annotation(annotation)
            || (matches!(&item.kind, HirItemKind::Struct(_))
                && self.names.resolve_symbol(annotation.family) == "json")
            || matches!(
                &item.kind,
                HirItemKind::Function(function)
                    if function.is_async
                        && !function.is_generator
                        && matches!(self.names.resolve_symbol(annotation.family), "futura" | "future")
            )
    }

    /// Collect declarations, register signatures/constants, and emit function bodies.
    ///
    /// Genus layouts precede signature lookup; all signatures precede constants and bodies.
    /// Test functions are skipped, generic top-level functions are recorded only for call-site
    /// refusal, and supported non-runtime declarations produce no text. Module constants and
    /// class constants share a dependency graph: inventory follows source item/field order, then
    /// each dependency precedes its consumer. Function/method order is preserved in returned text.
    ///
    /// # Errors
    /// Returns unsupported errors for non-ignorable annotations, imports without package
    /// admission, unsupported declarations/signatures, or failures in initializer/body emission.
    /// A direct constant cycle returns a named cycle error before any initializer is emitted.
    /// Mutations before an error are not rolled back; the enclosing pass must discard its state.
    ///
    /// # Panics
    /// Panics if classification, name lookup, or body emission visits an out-of-range type ID
    /// or symbol. In-range identities from unrelated arenas are not detected here.
    pub(crate) fn items(&mut self, hir: &HirModule) -> Result<Items, CodegenError> {
        let mut references = FunctionReferences::default();
        references.visit_program(hir);
        self.scalar_helpers.clear();
        for item in &hir.items {
            if let HirItemKind::Function(function) = &item.kind
                && crate::lane_kernel::scalar_helper_plan(self, function)?
            {
                self.scalar_helpers
                    .insert(item.def_id, function.err_ty.is_some());
            }
        }
        let mut order = Vec::new();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(genus) => {
                    let instantiated = self
                        .instances
                        .iter()
                        .any(|(_, key, _)| key.base == item.def_id);
                    if (genus.type_params.is_empty() || instantiated)
                        && let Some(annotation) = item.annotations.iter().find(|a| {
                            !self.ignorable_annotation(a)
                                && self.names.resolve_symbol(a.family) != "json"
                        })
                    {
                        return Err(self.annotation_refusal(annotation));
                    }
                    if genus.type_params.is_empty() {
                        self.collect_genus(item.def_id, genus, None)?;
                        order.push(item.def_id);
                    } else {
                        for (synthetic, key, subst) in self.instances.iter() {
                            if key.base == item.def_id {
                                self.collect_genus(
                                    item.def_id,
                                    genus,
                                    Some((synthetic, subst.to_vec())),
                                )?;
                                order.push(synthetic);
                            }
                        }
                    }
                }
                HirItemKind::Enum(declaration) => {
                    if let Some(annotation) = item
                        .annotations
                        .iter()
                        .find(|a| !self.ignorable_annotation(a))
                    {
                        return Err(self.annotation_refusal(annotation));
                    }
                    self.collect_enum(item.def_id, declaration)?;
                    order.push(item.def_id);
                }
                _ => {}
            }
        }
        let mut items = Items::default();
        let mut functions: Vec<(DefId, &HirFunction)> = Vec::new();
        // The CLI annotations (`@ command`, `@ alias`, ...) are the surface the
        // driver analyzed; on the CLI route they are ignorable like visibility.
        let cli_ignores_annotations = self.cli.is_some();
        for item in &hir.items {
            if let Some(annotation) = item
                .annotations
                .iter()
                .find(|a| !(self.item_annotation_is_ignorable(item, a) || cli_ignores_annotations))
            {
                return Err(self.annotation_refusal(annotation));
            }
            match &item.kind {
                // A test function is not part of the program: `faber run`
                // runs the entry block only, and `faber test` is another route.
                HirItemKind::Function(function)
                    if function.test.is_some() || function.field_walk_template => {}
                // A generic function has no C body until a supported direct
                // call instantiates it. A function whose parameters are all
                // compile-time sizes has one body. Tensor arguments witness sizes when
                // available; an entirely unwitnessed creator takes hidden size values.
                HirItemKind::Function(function) if !function.type_params.is_empty() => {
                    if all_size_params(function) {
                        self.signature(
                            item.def_id,
                            item.def_id,
                            function,
                            None,
                            None,
                            true,
                            false,
                        )?;
                        let axes = size_param_axes(function, self.types);
                        if axes.iter().all(Vec::is_empty) {
                            if self
                                .exported_functions
                                .contains(self.names.resolve_symbol(function.name))
                            {
                                return Err(not_yet("exported size creator"));
                            }
                            self.creator_sizes.insert(
                                item.def_id,
                                function.type_params.iter().map(|param| param.name).collect(),
                            );
                        }
                        self.size_param_axes.insert(item.def_id, axes);
                        functions.push((item.def_id, &**function));
                    } else {
                        self.generics.insert(item.def_id);
                        self.generic_functions.insert(item.def_id, (**function).clone());
                    }
                }
                HirItemKind::Function(function) => {
                    let raw = self.names.resolve_symbol(function.name);
                    let exported = self.exported_functions.contains(raw);
                    let cli_referenced = self.cli.as_ref().is_some_and(|plan| {
                        plan.commands
                            .iter()
                            .any(|command| command.def_id == item.def_id)
                    });
                    // `faber run` executes only the entry block. A top-level async/generator
                    // declaration with no expression or CLI-command reference cannot affect that
                    // program, so do not force the C backend to invent a deferred-value
                    // representation for dead source. Keep module units and exports complete, and
                    // retain every declaration that any HIR expression mentions (including
                    // references in unused bodies).
                    if !self.module_only
                        && !exported
                        && !cli_referenced
                        && !references.0.contains(&item.def_id)
                        && is_deferred_function(self.types, function)
                    {
                        continue;
                    }
                    self.signature(
                        item.def_id,
                        item.def_id,
                        function,
                        None,
                        None,
                        false,
                        false,
                    )?;
                    functions.push((item.def_id, &**function));
                }
                // Constants wait for every signature: a value built with a
                // genus's `creo` hook calls a method.
                HirItemKind::Constant(_)
                // Collected with the genera, whose types it shares.
                | HirItemKind::Enum(_)
                // An alias is resolved in the type table; a use of one that
                // names an unsupported type is rejected where it is used.
                | HirItemKind::TypeAlias(_)
                // A schema is an experimental application-owned heading with no
                // runtime effect; `faber run` declares it and runs the entry. A
                // use of the type is rejected where it is used.
                | HirItemKind::Schema(_) => {}
                HirItemKind::Struct(genus) => {
                    if genus.type_params.is_empty() {
                        for method in &genus.methods {
                            self.signature(
                                method.def_id,
                                method.def_id,
                                &method.func,
                                Some(item.def_id),
                                None,
                                false,
                                false,
                            )?;
                            functions.push((method.def_id, &method.func));
                        }
                    } else {
                        // One copy of every declared method per concrete layout, with
                        // its parameters and result classified under that substitution.
                        let layouts: Vec<DefId> = self
                            .instances
                            .iter()
                            .filter(|(_, key, _)| key.base == item.def_id)
                            .map(|(synthetic, _, _)| synthetic)
                            .collect();
                        for synthetic in layouts {
                            for method in &genus.methods {
                                let symbol = self
                                    .instances
                                    .method(method.def_id, synthetic)
                                    .ok_or_else(|| {
                                        unsupported(
                                            "generic genus method without a synthetic identity",
                                        )
                                    })?;
                                self.signature(
                                    symbol,
                                    method.def_id,
                                    &method.func,
                                    Some(item.def_id),
                                    Some(synthetic),
                                    false,
                                    false,
                                )?;
                                functions.push((symbol, &method.func));
                            }
                        }
                    }
                }
                // A contract is a name for what genera provide; a value typed
                // as one is rejected where its type is classified.
                HirItemKind::Interface(interface) => {
                    if !interface.type_params.is_empty() {
                        return Err(not_yet("generic interface declaration"));
                    }
                }
                HirItemKind::Import(import) => {
                    if let Some(rejection) = self.import_rejection(import) {
                        return Err(rejection);
                    }
                }
            }
        }
        // Class names have been claimed, but module constant cells do not yet exist. Sorting
        // both kinds together lets forward references register their storage before consumers;
        // sorting only the entry assignments would leave expression emission missing those cells.
        let constant_nodes = self.constant_nodes(hir);
        let init_order = constant_initialization_order(&constant_nodes)?;
        for index in init_order {
            let node = &constant_nodes[index];
            match node.source {
                ConstantSource::Module(item, constant) => {
                    let (declaration, initializer) = self.constant(item, constant)?;
                    items.constants.push_str(&declaration);
                    items.initializers.push_str(&initializer);
                }
                ConstantSource::Class(genus_id, constant_id) => {
                    let (declaration, initializer) = self.class_constants(genus_id, constant_id)?;
                    items.constants.push_str(&declaration);
                    items.initializers.push_str(&initializer);
                }
            }
        }
        items.genus_order = order;
        self.flush_function_instances(&mut items)?;
        for (def_id, function) in functions {
            let raw = self.names.resolve_symbol(function.name);
            let exported = self.exported_functions.contains(raw);
            let (static_definition, definition) = self.definition(def_id, function)?;
            let (static_prototype, prototype) = self.prototype(def_id)?;
            items.functions.push(FunctionText {
                def_id,
                prototype,
                definition,
                static_prototype,
                static_definition,
                exported,
                generator: function.is_generator,
            });
        }
        items.frames = crate::generator::order_frames(std::mem::take(&mut self.generator_frames))?;
        Ok(items)
    }

    /// Write the bodies of generic function instances discovered while other bodies were
    /// written, newest first for deterministic output.
    ///
    /// Each queued copy already has its signature record and substitution; its body is
    /// emitted like any other function's, and copies its body discovers drain in the same
    /// pass. Definition ids are unique, so a repeated call reuses its copy and the queue
    /// cannot repeat one.
    ///
    /// # Errors
    /// Propagates the first body emission error; the enclosing pass aborts.
    ///
    /// # Panics
    /// Panics if a queued body's emission visits an out-of-range type ID or symbol.
    pub(crate) fn flush_function_instances(
        &mut self,
        items: &mut Items,
    ) -> Result<(), CodegenError> {
        while let Some((synthetic, source)) = self.pending_function_instances.pop() {
            let function = self
                .generic_functions
                .get(&source)
                .cloned()
                .ok_or_else(|| unsupported("generic function instance without its declaration"))?;
            let raw = self.names.resolve_symbol(function.name);
            let exported = self.exported_functions.contains(raw);
            let (static_definition, definition) = self.definition(synthetic, &function)?;
            let (static_prototype, prototype) = self.prototype(synthetic)?;
            items.functions.push(FunctionText {
                def_id: synthetic,
                prototype,
                definition,
                static_prototype,
                static_definition,
                exported,
                generator: function.is_generator,
            });
        }
        Ok(())
    }

    /// Inventory module constants and initialized static class fields in source item/field order.
    ///
    /// Borrows initializer expressions from `hir`, not the clones in collected layouts. IDs and
    /// field symbols must match that HIR's existing collection. Missing class initializers are
    /// skipped here because `collect_genus` rejects them before this method is called. Inventory
    /// does not emit expressions or mutate storage; no eligible declarations means an empty list.
    fn constant_nodes<'a>(&self, hir: &'a HirModule) -> Vec<ConstantNode<'a>> {
        let mut nodes = Vec::new();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Constant(constant) => nodes.push(ConstantNode {
                    def_id: item.def_id,
                    label: self.names.resolve_symbol(constant.name).to_owned(),
                    value: &constant.value,
                    class_key: None,
                    source: ConstantSource::Module(item, constant),
                }),
                HirItemKind::Struct(genus) => {
                    let genus_name = self.names.resolve_symbol(genus.name);
                    for field in &genus.fields {
                        if field.is_static()
                            && let Some(value) = &field.init
                        {
                            nodes.push(ConstantNode {
                                def_id: field.def_id,
                                label: format!(
                                    "{}.{}",
                                    genus_name,
                                    self.names.resolve_symbol(field.name)
                                ),
                                value,
                                class_key: Some((item.def_id, field.name)),
                                source: ConstantSource::Class(item.def_id, field.def_id),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        nodes
    }

    /// Admit only untargeted relative imports in package mode.
    /// `None` means the declaration needs no emitted text because the caller supplies its call
    /// facts; it does not prove that every member was resolved. All other imports return a named
    /// rejection. Paths are checked textually for `./` or `../`, not opened or normalized.
    fn import_rejection(&self, import: &radix_hir::HirImport) -> Option<CodegenError> {
        if self.package_mode && import.target.is_none() {
            let path = self.names.resolve_symbol(import.path);
            if path.starts_with("./") || path.starts_with("../") {
                // A local package import: its call surface travels as facts.
                return None;
            }
        }
        Some(not_yet("import (library modules)"))
    }

    /// Emit external-linkage prototypes for imports reached by generated calls, in first-use order.
    /// The caller has already deduplicated by C symbol in `used_imports`. Hidden arena parameters
    /// follow this pass's ABI, and signatures with no slots use `void`. Definitions belong to
    /// exporting translation units, not this result. Empty reached-import facts yield empty text.
    ///
    /// # Errors
    /// Propagates storage-spelling failures for imported parameter and result classes.
    ///
    /// # Panics
    /// Panics if a function-valued parameter/result references an invalid type-arena ID.
    pub(crate) fn import_prototypes(&self) -> Result<String, CodegenError> {
        let mut out = String::new();
        for import in &self.used_imports {
            let ret = match &import.ret {
                Some(ty) => self.c_type(*ty)?,
                None => "void".to_owned(),
            };
            let mut slots = Vec::with_capacity(import.params.len() + 1);
            if import.takes_arena {
                slots.push("faber_arena *".to_owned());
            } else if let Some(sret) = &import.sret {
                slots.push(format!("{} *", sret.c_type()));
            }
            for (class, pointer) in &import.params {
                let c = self.c_type(*class)?;
                slots.push(if *pointer { format!("{c} *") } else { c });
            }
            let params = if slots.is_empty() {
                "void".to_owned()
            } else {
                slots.join(", ")
            };
            let space = if ret.ends_with('*') { "" } else { " " };
            writeln!(out, "{ret}{space}{}({params});", import.c_name).ok();
        }
        Ok(out)
    }

    /// Emit a module constant as `(storage_declaration, optional_entry_assignment)`.
    ///
    /// Requires a static, immutable, non-awaited declaration and a resolved declared or expression
    /// type. A present value is settled to its declared storage class before checking it;
    /// integer constants additionally require a recorded fold. File-scope initializers use immutable
    /// storage; other values use mutable statics assigned before entry execution. Registers storage
    /// under the item's `DefId` so later reads, including integer folding, can find it. `items` supplies dependency order;
    /// this method neither discovers dependencies nor supports reads of unregistered module cells.
    ///
    /// # Errors
    /// Returns unsupported errors for those precondition checks or initializer failures. An empty
    /// second string means no run-time assignment; it is not an uninitialized source constant.
    ///
    /// # Panics
    /// Panics if classification or name lookup visits a type ID or symbol outside its arena.
    fn constant(
        &mut self,
        item: &HirItem,
        constant: &HirConst,
    ) -> Result<(String, String), CodegenError> {
        if constant.statica.is_none() || constant.mutable || constant.is_await {
            return Err(not_yet("top-level store that is not a module constant"));
        }
        let Some(ty) = constant.ty.or(constant.value.ty) else {
            return Err(unsupported("module constant without a resolved type"));
        };
        let class = classify(self.type_view(), ty)?;
        let value = self.expr(&constant.value)?;
        let value = self.settle(value, class)?;
        if value.value != Value::from(class) || (class == Ty::Int && value.constant.is_none()) {
            return Err(not_yet("module constant without a folded value"));
        }
        self.need_class(class);
        let raw = self.names.resolve_symbol(constant.name);
        let name = self.items_scope.claim(&format!("k_{raw}"));
        let literal = file_scope_initializer(&value, &constant.value);
        let (declaration, initializer) = if literal {
            (
                format!(
                    "static {} = {};\n",
                    self.declare(class, &name, false)?,
                    value.text
                ),
                String::new(),
            )
        } else {
            (
                format!("static {};\n", self.declare(class, &name, true)?),
                format!("    {name} = {};\n", value.text),
            )
        };
        self.locals.insert(
            item.def_id,
            Local {
                name,
                ty: class,
                constant: value.constant,
            },
        );
        Ok((declaration, initializer))
    }

    /// Return a construct-specific refusal for annotations whose semantics cannot be emitted.
    fn annotation_refusal(&self, annotation: &HirAnnotation) -> CodegenError {
        let construct = match self.names.resolve_symbol(annotation.family) {
            "futura" | "future" => "futura annotation outside a finite async function",
            _ => "annotation",
        };
        not_yet(construct)
    }

    /// Validate a function's implemented C call surface and record it by definition ID.
    ///
    /// `receiver` is a previously collected genus for methods, otherwise `None`. Records header
    /// needs for signature-only types. Exported top-level names must claim their exact shared C
    /// symbol; private names can be suffixed. Success records arrays with one row per source
    /// parameter, including omissions and scalar-pointer posture. `substituted` admits a
    /// call-discovered generic function copy whose type parameters its call's concrete
    /// arguments replace.
    ///
    /// # Errors
    /// Rejects generic generators, async generator methods, failable async generators and unsupported generator constructs, async methods and failable async functions,
    /// graphics-stage functions, command/test functions, missing bodies or return types,
    /// unsupported parameter classes/modes, error-payload representations, and export collisions.
    ///
    /// # Panics
    /// Panics if a parameter, return, or error type references an invalid type-arena ID, or a
    /// function name lies outside the catalog's interner.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn signature(
        &mut self,
        def_id: DefId,
        origin_def_id: DefId,
        function: &HirFunction,
        receiver: Option<DefId>,
        instance: Option<DefId>,
        size_generic: bool,
        substituted: bool,
    ) -> Result<(), CodegenError> {
        // An instance method's parameters and result are declared under that
        // instance's substitution; every other signature clears it.
        self.enter_instance(instance);
        if function.is_generator {
            if receiver.is_some() {
                return Err(not_yet("generator method"));
            }
            if function.err_ty.is_some() {
                return Err(not_yet("failable generator"));
            }
            if !function.type_params.is_empty() {
                return Err(not_yet("generic generator function"));
            }
            if function
                .params
                .iter()
                .any(|param| matches!(param.mode, HirParamMode::Ref | HirParamMode::Mut))
            {
                return Err(not_yet("generator with a reference parameter"));
            }
            if let Some(construct) = generator_body_refusal(function.body.as_ref()) {
                return Err(not_yet(construct));
            }
            if let Some(construct) =
                generator_yield_refusal(function.body.as_ref(), &self.generator_functions)
            {
                return Err(not_yet(construct));
            }
        }
        // A substituted copy already carries concrete type arguments; its own
        // declaration's parameters are its substitution, not a refusal.
        if !substituted
            && !function.type_params.is_empty()
            && !(size_generic && all_size_params(function))
        {
            return Err(not_yet("generic function"));
        }
        if function.is_async && receiver.is_some() {
            return Err(not_yet("async method"));
        }
        if function.is_async && function.err_ty.is_some() {
            return Err(not_yet("failable async function"));
        }
        match crate::grid::classify_kernel(self, function)? {
            crate::grid::KernelPlan::GridReduction
            | crate::grid::KernelPlan::LaneLaunch
            | crate::grid::KernelPlan::ScalarHelper => {}
            crate::grid::KernelPlan::Refused(reason) => return Err(not_yet(reason)),
        };
        let err = if let Some(err_ty) = function.err_ty {
            if is_void_or_none(self.types, err_ty) {
                return Err(not_yet("void or none error channel type"));
            }
            let class = classify(self.type_view(), err_ty)?;
            if !self.c_type(class)?.ends_with('*') {
                return Err(not_yet("scalar error channel type"));
            }
            self.need_class(class);
            // The channel's carrier is declared in the runtime header.
            self.support.need(crate::helpers::Helper::Trap);
            Some(class)
        } else {
            None
        };
        if function.test.is_some() {
            return Err(not_yet("test function"));
        }
        // An `@ command` function carries its record parameter when the CLI
        // plan registered a surface for it; any other `argumenta` parameter
        // stays outside the C subset.
        let cli_param = if let Some(param) = &function.cli_args {
            let Some(plan) = &self.cli else {
                return Err(not_yet("command function"));
            };
            let Some(surface) = plan
                .commands
                .iter()
                .find(|command| command.def_id == def_id)
                .and_then(|command| command.surface.as_ref())
            else {
                return Err(not_yet("command function"));
            };
            let kind = self.names.binding_kind(param.def_id).ok_or_else(|| {
                unsupported("command parameter the name catalog does not classify")
            })?;
            let name = format!(
                "{}{}",
                match kind {
                    radix_codegen_shared::names::BindingKind::Param => "p_",
                    radix_codegen_shared::names::BindingKind::Local => "l_",
                },
                self.names.resolve_symbol(param.name)
            );
            Some(format!("{} {name}", surface.record))
        } else {
            None
        };
        if function.body.is_none() {
            return Err(not_yet("function without a body"));
        }
        let mut params = Vec::with_capacity(function.params.len());
        let mut pointees = Vec::with_capacity(function.params.len());
        let mut omissions = Vec::with_capacity(function.params.len());
        for param in &function.params {
            let (class, pointee, omission) = self.signature_parameter(param)?;
            omissions.push(omission);
            pointees.push(pointee);
            params.push(class);
        }
        let Some(ret_ty) = function.ret_ty else {
            return Err(unsupported("function without a resolved return type"));
        };
        let ret = returns(self.type_view(), ret_ty)?;
        // The result type is spelled in the prototype, so a program whose
        // only use of `bool` or `int64_t` is a signature still needs the header.
        if let Some(class) = ret {
            self.need_class(class);
        }
        let raw = self.names.resolve_symbol(function.name).to_owned();
        let exported = receiver.is_none() && self.exported_functions.contains(&raw);
        // An exported function's symbol is the name both sides agree on: the
        // package assembly derives `f_<export name>` for the importer's
        // prototype, so the definition must claim exactly that spelling.
        let name = if exported {
            let candidate = crate::items::sanitize_export_name(&raw);
            let claimed = self.items_scope.claim(&candidate);
            if claimed != candidate {
                return Err(not_yet("exported function whose C symbol collides"));
            }
            // External linkage always carries a prototype, and the
            // unused-function mark never applies.
            self.called.insert(def_id);
            claimed
        } else {
            let prefix = match receiver {
                Some(genus) => match self.genera.get(&instance.unwrap_or(genus)) {
                    Some(genus) => genus.c_name.clone(),
                    None => return Err(unsupported("method of a genus outside the program")),
                },
                None => "f".to_owned(),
            };
            self.items_scope.claim(&format!("{prefix}_{raw}"))
        };
        let cli_referenced = self
            .cli
            .as_ref()
            .is_some_and(|plan| plan.commands.iter().any(|command| command.def_id == def_id));
        let inferred_static = function.is_static || self.static_functions.contains(&origin_def_id);
        let settled_static = if exported {
            // Cross-module ABI follows the explicit `InterfaceCallable.is_static`
            // contract (authored `static`), never same-module body inference.
            function.is_static
        } else {
            inferred_static
        };
        let is_static_body = inferred_static;
        let sret = if is_static_body && !function.is_generator {
            self.static_sret_for_return(function.ret_ty, ret)?
        } else {
            None
        };
        let needs_arena_wrapper = (exported && !function.is_static) || cli_referenced;
        if needs_arena_wrapper && inferred_static && sret.is_some() {
            // An unmarked `@ public` export or CLI entry returning a pointer-backed aggregate
            // keeps an arena-taking wrapper so external/CLI callers never need `sret`.
            self.support.need(crate::helpers::Helper::Arena);
        }
        let takes_arena = self.arena && (!settled_static || cli_referenced);
        // An unmarked `@ public` export or CLI command that settled `static` keeps `faber_arena *`
        // on its external/CLI symbol, but emits its body in an internal arena-elided `static`
        // function so same-module direct calls and thunks never forward `faber_a`.
        let static_target =
            if self.arena && needs_arena_wrapper && inferred_static && !function.is_generator {
                Some(self.items_scope.claim(&format!("{name}_static")))
            } else {
                None
            };
        self.functions.insert(
            def_id,
            Function {
                name,
                params,
                pointee: pointees,
                omissions,
                ret,
                err,
                receiver,
                instance,
                is_async: function.is_async,
                is_kernel: function.is_kernel,
                generator: function.is_generator,
                cli_param,
                is_static_body,
                takes_arena,
                static_target,
                sret,
            },
        );
        self.subst = None;
        Ok(())
    }

    /// Return `(storage_class, pointer_to_caller_cell, omission_policy)` for one source parameter.
    ///
    /// A bare optional marker wraps storage; a defaulted optional keeps its payload class
    /// because the caller evaluates the default. Scalar reference storage is classified separately
    /// from already-shared list/genus/text pointers. Records signature header needs; it does not
    /// emit a parameter name. Optional/default flags are consumed as supplied, without checking
    /// default dependencies or rewriting their definition identities for the caller.
    ///
    /// # Errors
    /// Rejects unsupported optional payloads, types, or access modes. Default expressions are
    /// cloned but not emitted here, so their emission errors occur at reached call sites.
    ///
    /// # Panics
    /// Panics if classification visits a type ID outside the matching arena.
    fn signature_parameter(
        &mut self,
        param: &radix_hir::HirParam,
    ) -> Result<(Ty, bool, Omission), CodegenError> {
        // A `ref`/`mut` scalar parameter is a pointer to the caller's cell.
        let pointee = crate::ty::classify_ref(self.type_view(), param.ty)?;
        let class = match pointee {
            Some(class) => class,
            None => classify(self.type_view(), param.ty)?,
        };
        // Bare `optional` needs none-capable storage; a defaulted slot keeps payload storage
        // because emit_call fills it in the caller before the callee receives the argument.
        let class = match (param.optional, param.default.is_some()) {
            (true, false) => {
                // The C storage is the optional of the declared type; the
                // HIR type stays the payload, so a body read narrows only
                // where the typechecker proved it present.
                match Inner::from_ty(class) {
                    Some(inner) => Ty::Opt(inner),
                    None => {
                        return Err(not_yet("optional parameter of a sized integer or optional"));
                    }
                }
            }
            _ => class,
        };
        let omission = match (param.optional, &param.default) {
            (true, Some(default)) => Omission::Default(Box::new(default.clone())),
            (true, None) => Omission::Omitted,
            (false, _) => Omission::Required,
        };
        self.need_class(class);
        // `ref` / `mut` on a list or genus passes the caller's pointer,
        // which is what an unmarked one passes too. A scalar pointer is
        // the same idea for a cell. `ref string` is the identity pointer a
        // plain string already is; `mut string` would need a pointer to the
        // caller's pointer, which this subset does not emit.
        let shared = matches!(class, Ty::List(_) | Ty::Tensor(_) | Ty::Class(_));
        match param.mode {
            HirParamMode::Owned | HirParamMode::From => {}
            HirParamMode::Ref if shared || pointee.is_some() || class == Ty::Text => {}
            HirParamMode::Mut if shared || pointee.is_some() => {}
            HirParamMode::Ref | HirParamMode::Mut | HirParamMode::Axis => {
                return Err(not_yet("parameter access marker on a scalar, own, or axis"));
            }
        }
        Ok((class, pointee.is_some(), omission))
    }

    /// Format an unnamed prototype without linkage prefix or terminator.
    ///
    /// Hidden slots are arena first, method receiver next, error channel last. Empty signatures
    /// use `void`; source parameter names are claimed only for definitions. The stored signature
    /// must have aligned parameter/pointee arrays, or the zip would silently truncate.
    ///
    /// # Errors
    /// Rejects a missing recorded signature and propagates unsupported type spellings.
    ///
    /// # Panics
    /// Panics if a nested function-value signature references an invalid type-arena ID.
    fn prototype(&self, def_id: DefId) -> Result<(Option<String>, String), CodegenError> {
        let Some(function) = self.functions.get(&def_id) else {
            return Err(unsupported("function without a recorded signature"));
        };
        if function.generator {
            let frame = format!("{}_frame", function.name);
            let element = self.c_type(
                function
                    .ret
                    .ok_or_else(|| unsupported("generator without an element class"))?,
            )?;
            let mut init_slots = Vec::new();
            let mut resume_slots = Vec::new();
            if function.takes_arena {
                init_slots.push("faber_arena *".to_owned());
                resume_slots.push("faber_arena *".to_owned());
            }
            init_slots.push(format!("{frame} *"));
            resume_slots.push(format!("{frame} *"));
            resume_slots.push(format!("{element} *"));
            for (ty, pointer) in function.params.iter().zip(&function.pointee) {
                let c = self.c_type(*ty)?;
                init_slots.push(if *pointer { format!("{c} *") } else { c });
            }
            let init_params = if init_slots.is_empty() {
                "void".to_owned()
            } else {
                init_slots.join(", ")
            };
            let resume_params = resume_slots.join(", ");
            return Ok((
                None,
                format!(
                    "void {}_init({init_params})\nint {}_resume({resume_params})",
                    function.name, function.name
                ),
            ));
        }
        let ret = match function.ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        let mut base_slots = Vec::with_capacity(function.params.len() + 2);
        if let Some(sizes) = self.creator_sizes.get(&def_id) {
            base_slots.extend(sizes.iter().map(|_| "int64_t".to_owned()));
        }
        if let Some(genus) = function.receiver {
            base_slots.push(self.c_type(Ty::Class(function.instance.unwrap_or(genus)))?);
        }
        for (ty, pointer) in function.params.iter().zip(&function.pointee) {
            let c = self.c_type(*ty)?;
            base_slots.push(if *pointer { format!("{c} *") } else { c });
        }
        if function.err.is_some() {
            base_slots.push("faber_chan *".to_owned());
        }
        if let Some(cli_param) = &function.cli_param {
            base_slots.push(
                cli_param
                    .split_once(' ')
                    .map(|(record, _)| record.to_owned())
                    .unwrap_or_else(|| cli_param.clone()),
            );
        }
        let format_params = |slots: &[String]| {
            if slots.is_empty() {
                "void".to_owned()
            } else {
                slots.join(", ")
            }
        };
        let space = if ret.ends_with('*') { "" } else { " " };
        let static_prototype = function.static_target.as_ref().map(|target| {
            let mut static_slots = Vec::with_capacity(base_slots.len() + 1);
            if let Some(sret) = &function.sret {
                static_slots.push(format!("{} *", sret.c_type()));
            }
            static_slots.extend(base_slots.iter().cloned());
            format!("{ret}{space}{target}({})", format_params(&static_slots))
        });
        let mut slots = Vec::with_capacity(base_slots.len() + 1);
        if function.takes_arena {
            slots.push("faber_arena *".to_owned());
        } else if function.static_target.is_none()
            && let Some(sret) = &function.sret
        {
            slots.push(format!("{} *", sret.c_type()));
        }
        slots.extend(base_slots);
        Ok((
            static_prototype,
            format!("{ret}{space}{}({})", function.name, format_params(&slots)),
        ))
    }

    /// Write a function body and named signature after all call surfaces are collected.
    ///
    /// Resets per-function names, loop depth, active function, and return policy. Definition IDs
    /// are module-unique, so parameter/receiver entries join shared local tables rather than a
    /// text-name scope stack. Adds unused-parameter markers, a defensive missing-return trap,
    /// and channel failure epilogue as needed. Body and type errors abort the enclosing pass;
    /// this method does not restore the previous active-function context on failure. For a
    /// failable function the epilogue returns a placeholder; callers inspect its error channel
    /// before treating the normal result as a source value.
    ///
    /// # Errors
    /// Rejects a missing signature or body and propagates parameter, body, and result-spelling
    /// errors. A defensive missing-return trap is emitted text, not an emit-time diagnostic.
    fn definition(
        &mut self,
        def_id: DefId,
        function: &HirFunction,
    ) -> Result<(Option<String>, String), CodegenError> {
        let Some(signature) = self.functions.get(&def_id) else {
            return Err(unsupported("function without a recorded signature"));
        };
        let (
            name,
            param_types,
            pointees,
            ret,
            err,
            receiver,
            instance,
            cli_param,
            generator,
            takes_arena,
            static_target,
            sret,
        ) = (
            signature.name.clone(),
            signature.params.clone(),
            signature.pointee.clone(),
            signature.ret,
            signature.err,
            signature.receiver,
            signature.instance,
            signature.cli_param.clone(),
            signature.generator,
            signature.takes_arena,
            signature.static_target.clone(),
            signature.sret.clone(),
        );
        if generator {
            return Ok((
                None,
                self.generator_definition(
                    def_id,
                    function,
                    &name,
                    &param_types,
                    &pointees,
                    ret,
                    takes_arena,
                )?,
            ));
        }
        let body_takes_arena = takes_arena && static_target.is_none();
        let body_sret = if body_takes_arena { None } else { sret };
        self.enter_instance(instance);
        self.scope = Namer::program_scope();
        self.loops = 0;
        self.current = Some(def_id);
        self.returns = ret.map_or(Returns::Void, Returns::Value);
        let (mut params, mut param_names) = self.definition_parameters(
            function,
            &param_types,
            &pointees,
            receiver,
            instance,
            body_takes_arena,
        )?;
        if let Some(sizes) = self.creator_sizes.get(&def_id) {
            let offset = usize::from(body_takes_arena);
            for index in 0..sizes.len() {
                let name = format!("faber_size_{index}");
                params.insert(offset + index, format!("int64_t {name}"));
                self.locals.insert(
                    function.type_params[index].def_id,
                    Local {
                        name: name.clone(),
                        ty: Ty::Int,
                        constant: None,
                    },
                );
                param_names.insert(index, name);
            }
        }
        if let Some(sret) = &body_sret {
            params.insert(0, format!("{} *faber_sret", sret.c_type()));
        }
        // A CLI command's record parameter: claim the binding name and register
        // it so body field reads reach the parser's struct.
        let mut cli_param_name = None;
        if let Some(param) = &function.cli_args
            && let Some(cli_param) = &cli_param
        {
            let Some(plan) = &self.cli else {
                return Err(not_yet("command function"));
            };
            let Some(surface) = plan
                .commands
                .iter()
                .find(|command| command.def_id == def_id)
                .and_then(|command| command.surface.as_ref())
            else {
                return Err(not_yet("command function"));
            };
            let Some((_record, name)) = cli_param.split_once(' ') else {
                return Err(unsupported("command parameter without a name"));
            };
            params.push(cli_param.clone());
            cli_param_name = Some(name.to_owned());
            self.cli_bindings
                .insert(param.def_id, (surface.index, name.to_owned()));
        }
        if err.is_some() {
            params.push("faber_chan *faber_e".to_owned());
        }
        let mut body = String::new();
        // Snapshot the complete caller-owned graph before parameters can be rebound.
        if body_sret.is_some() {
            let mut inputs = Vec::new();
            if let Some(id) = receiver.map(|id| instance.unwrap_or(id)) {
                inputs.push((Ty::Class(id), "faber_self".to_owned()));
            }
            for ((param, ty), pointee) in function.params.iter().zip(&param_types).zip(&pointees) {
                let name = &self.locals[&param.def_id].name;
                let value = if *pointee {
                    format!("(*{name})")
                } else {
                    name.clone()
                };
                inputs.push((*ty, value));
            }
            writeln!(
                body,
                "    const void **faber_borrows __attribute__((cleanup(faber_borrow_free))) = NULL;"
            )
            .ok();
            writeln!(
                body,
                "    size_t faber_borrow_used = 0, faber_borrow_capacity = 0;"
            )
            .ok();
            for (ty, name) in &inputs {
                if let Some(call) = self.borrow_visit_call(
                    *ty,
                    name,
                    "&faber_borrows",
                    "&faber_borrow_used",
                    "&faber_borrow_capacity",
                )? {
                    writeln!(body, "    {call};").ok();
                }
            }
            writeln!(body, "    (void)faber_borrows; (void)faber_borrow_used;").ok();
        }
        let Some(block) = &function.body else {
            return Err(not_yet("function without a body"));
        };
        let non_cell_params: Vec<DefId> = function
            .params
            .iter()
            .zip(&pointees)
            .filter_map(|(param, is_cell)| (!*is_cell).then_some(param.def_id))
            .collect();
        let prev_allow_stack = self.allow_static_stack;
        let prev_sret = std::mem::replace(&mut self.current_sret, body_sret.clone());
        let saved_fn_decls = std::mem::take(&mut self.fn_stack_decls);
        self.allow_static_stack = self.current_is_static_body()
            && self.block_allows_static_stack(
                block,
                function.ret_ty,
                body_sret.is_some(),
                &non_cell_params,
            );
        let body_result = if function.is_kernel
            && matches!(
                crate::grid::classify_kernel(self, function)?,
                crate::grid::KernelPlan::LaneLaunch
            ) {
            // A lane kernel lowers as one launch over the chunk pool; the sole lane
            // loop never reaches the ordinary serial statement emitter.
            self.lane_launch_body(&mut body, function)
        } else {
            self.block(&mut body, block)
        };
        self.allow_static_stack = prev_allow_stack;
        self.current_sret = prev_sret;
        let fn_decls = std::mem::replace(&mut self.fn_stack_decls, saved_fn_decls);
        body_result?;
        if !fn_decls.is_empty() {
            let mut decl_prelude = String::new();
            for decl in fn_decls {
                decl_prelude.push_str("    ");
                decl_prelude.push_str(&decl);
                decl_prelude.push('\n');
            }
            body.insert_str(0, &decl_prelude);
        }
        // Under the arena ABI non-static functions keep the arena parameter; mark it used when
        // necessary without letting a string literal containing its spelling fool the test.
        if body_takes_arena && !crate::mentions_arena(&body) {
            body.insert_str(0, "    (void)faber_a;\n");
        }
        if body_sret.is_some() && !crate::mentions_name(&body, "faber_sret") {
            body.insert_str(0, "    (void)faber_sret;\n");
        }
        // A parameter the body never reads is still declared (an `optional`
        // slot a callee ignores is one); mark it used so
        // `-Werror=unused-parameter` stays quiet.
        for name in &param_names {
            if !crate::mentions_name(&body, name) {
                body.insert_str(0, &format!("    (void){name};\n"));
            }
        }
        if err.is_some() && !crate::mentions_name(&body, "faber_e") {
            body.insert_str(0, "    (void)faber_e;\n");
        }
        // The caller supplies return-checked HIR, but C cannot always infer termination from
        // nested control flow. A defensive trap avoids falling off a non-void C function and
        // keeps return-type warnings from rejecting an otherwise supported body.
        let ends_in_return = block
            .statements
            .last()
            .is_some_and(|statement| matches!(statement.kind, HirStatementKind::Return(_)));
        if ret.is_some() && !ends_in_return {
            self.support.need(crate::helpers::Helper::Trap);
            body.push_str(&format!(
                "    {};\n",
                crate::trap::c_trap_lit(
                    "function ended without a return",
                    radix_runtime_contract::trap::TrapKind::ProgramLogic,
                )
            ));
        }
        if err.is_some() && !crate::mentions_name(&body, "faber_fail") {
            // Keep the mandated failure label warning-free when the declared
            // channel has no throwing site in this body.
            body.push_str("    if (0) goto faber_fail;\n");
        }
        if err.is_some() {
            let failure_return = match ret {
                Some(class) => format!("return {};", zero_of(self, class)?),
                None => "return;".to_owned(),
            };
            write!(body, "faber_fail:\n    {failure_return}\n").ok();
        }
        let ret_text = match ret {
            Some(ty) => self.c_type(ty)?,
            None => "void".to_owned(),
        };
        let space = if ret_text.ends_with('*') { "" } else { " " };
        let body_params = if params.is_empty() {
            "void".to_owned()
        } else {
            params.join(", ")
        };
        self.subst = None;
        if let Some(static_name) = static_target {
            let static_def =
                format!("{ret_text}{space}{static_name}({body_params}) {{\n{body}}}\n");
            let mut wrapper_params = Vec::with_capacity(params.len() + 1);
            wrapper_params.push("faber_arena *faber_a".to_owned());
            wrapper_params.extend(params.into_iter().skip(usize::from(body_sret.is_some())));
            let mut forward = Vec::with_capacity(param_names.len() + 2);
            let arena_prelude = if let Some(sret) = &body_sret {
                self.support.need(crate::helpers::Helper::Arena);
                forward.push("faber_sret".to_owned());
                format!(
                    "    {} *faber_sret = faber_alloc(faber_a, sizeof *faber_sret);\n",
                    sret.c_type()
                )
            } else {
                "    (void)faber_a;\n".to_owned()
            };
            forward.extend(param_names);
            if let Some(cli_name) = cli_param_name {
                forward.push(cli_name);
            }
            if err.is_some() {
                forward.push("faber_e".to_owned());
            }
            let call = format!("{static_name}({})", forward.join(", "));
            let call_stmt = if ret.is_some() {
                format!("return {call};")
            } else {
                format!("{call};")
            };
            let wrapper_def = format!(
                "{ret_text}{space}{name}({}) {{\n{arena_prelude}    {call_stmt}\n}}\n",
                wrapper_params.join(", ")
            );
            Ok((Some(static_def), wrapper_def))
        } else {
            Ok((
                None,
                format!("{ret_text}{space}{name}({body_params}) {{\n{body}}}\n"),
            ))
        }
    }

    /// Emit a generator's frame typedef, initializer, and resumable switch body.
    #[allow(clippy::too_many_arguments)]
    fn generator_definition(
        &mut self,
        def_id: DefId,
        function: &HirFunction,
        name: &str,
        param_types: &[Ty],
        pointees: &[bool],
        ret: Option<Ty>,
        takes_arena: bool,
    ) -> Result<String, CodegenError> {
        let element = ret.ok_or_else(|| unsupported("generator without an element class"))?;
        let frame_name = format!("{name}_frame");
        let previous = self.frame.replace(crate::generator::GeneratorFrame {
            struct_name: frame_name.clone(),
            fields: Vec::new(),
            next_state: 1,
            initializers: Vec::new(),
            embeds: Vec::new(),
        });
        let result = (|| {
            self.enter_instance(None);
            self.scope = Namer::program_scope();
            self.loops = 0;
            self.current = Some(def_id);
            self.returns = Returns::Generator(element);
            let (params, _) = self.definition_parameters(
                function,
                param_types,
                pointees,
                None,
                None,
                takes_arena,
            )?;
            let block = function
                .body
                .as_ref()
                .ok_or_else(|| not_yet("function without a body"))?;
            let mut body = String::new();
            self.depth = 2;
            self.block(&mut body, block)?;
            self.depth = 0;
            let frame = self
                .frame
                .as_ref()
                .ok_or_else(|| unsupported("generator frame was lost"))?;
            let mut fields = String::from("    int32_t state;\n");
            fields.push_str(&frame.fields.join(""));
            let typedef = format!("typedef struct {{\n{fields}}} {};\n", frame.struct_name);
            self.generator_frames.push(crate::generator::FrameTypedef {
                struct_name: frame.struct_name.clone(),
                embeds: frame.embeds.clone(),
                text: typedef,
            });

            let mut init_slots = Vec::new();
            let mut resume_slots = Vec::new();
            if takes_arena {
                init_slots.push("faber_arena *faber_a".to_owned());
                resume_slots.push("faber_arena *faber_a".to_owned());
            }
            init_slots.push(format!("{frame_name} *faber_g"));
            resume_slots.push(format!("{frame_name} *faber_g"));
            resume_slots.push(format!("{} *faber_out", self.c_type(element)?));
            init_slots.extend(params.iter().skip(usize::from(takes_arena)).cloned());
            let params = if init_slots.is_empty() {
                "void".to_owned()
            } else {
                init_slots.join(", ")
            };
            let resume_params = resume_slots.join(", ");
            let initializers = self
                .frame
                .as_ref()
                .map(|frame| frame.initializers.join(""))
                .unwrap_or_default();
            let mut init_body = format!("    *faber_g = ({frame_name}){{0}};\n{initializers}");
            if takes_arena && !crate::mentions_arena(&init_body) {
                init_body.insert_str(0, "    (void)faber_a;\n");
            }
            let mut resume_body = String::from(
                "    switch (faber_g->state) {\n        default: return 0;\n        case 0:;\n",
            );
            resume_body.push_str(&body);
            resume_body.push_str("    }\n    faber_g->state = -1;\n    return 0;\n");
            if takes_arena && !crate::mentions_arena(&resume_body) {
                resume_body.insert_str(0, "    (void)faber_a;\n");
            }
            if !crate::mentions_name(&resume_body, "faber_out") {
                resume_body.insert_str(0, "    (void)faber_out;\n");
            }
            let definition = format!(
                "void {name}_init({params}) {{\n{init_body}}}\nint {name}_resume({resume_params}) {{\n{resume_body}}}\n"
            );
            self.subst = None;
            Ok(definition)
        })();
        self.frame = previous;
        result
    }

    /// Build `(C_parameter_declarations, names_to_check_for_unused)` for a definition.
    ///
    /// The class and pointee arrays must describe `function.params` in order, as constructed by
    /// `signature`; the zip would otherwise truncate and missing pointee rows default to false.
    /// Registers module-local parameter IDs, scalar-reference IDs, and a method receiver under
    /// the genus ID. The trailing error channel is added by `definition`, not this helper.
    ///
    /// # Errors
    /// Rejects binding IDs absent from the name catalog; propagates unsupported type spellings.
    fn definition_parameters(
        &mut self,
        function: &HirFunction,
        param_types: &[Ty],
        pointees: &[bool],
        receiver: Option<DefId>,
        instance: Option<DefId>,
        takes_arena: bool,
    ) -> Result<(Vec<String>, Vec<String>), CodegenError> {
        let mut params = Vec::with_capacity(function.params.len() + 2);
        let mut param_names = Vec::with_capacity(function.params.len());
        if takes_arena {
            params.push("faber_arena *faber_a".to_owned());
        }
        // `self` lowers to a path to the genus's own definition, while its storage
        // class is the concrete instance layout the method copy belongs to.
        if let Some(genus) = receiver {
            let layout = instance.unwrap_or(genus);
            params.push(self.declare(Ty::Class(layout), "faber_self", true)?);
            // A method body that never names `self` still declares the
            // receiver, so mark it used below like any other parameter.
            param_names.push("faber_self".to_owned());
            self.locals.insert(
                genus,
                Local {
                    name: "faber_self".to_owned(),
                    ty: Ty::Class(layout),
                    constant: None,
                },
            );
        }
        for (index, (param, ty)) in function
            .params
            .iter()
            .zip(param_types.iter().copied())
            .enumerate()
        {
            let Some(kind) = self.names.binding_kind(param.def_id) else {
                return Err(unsupported("parameter the name catalog does not classify"));
            };
            let raw = self.names.resolve_symbol(param.name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            self.need_class(ty);
            // A `ref`/`mut` scalar parameter is a pointer; the body read and
            // store go through it (`Emitter::path`/`Emitter::assign`).
            if pointees.get(index).copied().unwrap_or(false) {
                self.ref_params.insert(param.def_id);
                params.push(format!("{} *{c_name}", self.c_type(ty)?));
            } else {
                params.push(self.declare(ty, &c_name, true)?);
            }
            param_names.push(c_name.clone());
            let local_name =
                if self.frame.is_some() && !pointees.get(index).copied().unwrap_or(false) {
                    let held = self.hold(ty, &c_name, true)?;
                    if let Some(frame) = &mut self.frame {
                        frame
                            .initializers
                            .push(format!("    faber_g->{c_name} = {c_name};\n"));
                    }
                    held
                } else {
                    c_name
                };
            self.locals.insert(
                param.def_id,
                Local {
                    name: local_name,
                    ty,
                    constant: None,
                },
            );
        }
        Ok((params, param_names))
    }
}

/// Whether every generic parameter is a compile-time size, so one C body can
/// serve calls with tensor-axis witnesses or explicit creator size values.
fn all_size_params(function: &HirFunction) -> bool {
    !function.type_params.is_empty()
        && function
            .type_params
            .iter()
            .all(|param| param.kind == radix_syntax::GenericParamKind::Size)
}

/// Per size parameter, the `(argument, axis)` places whose tensor type names it.
/// A call compares the run-time extents at those places before it runs the callee.
fn size_param_axes(function: &HirFunction, types: &TypeTable) -> Vec<Vec<(usize, usize)>> {
    function
        .type_params
        .iter()
        .filter(|param| param.kind == radix_syntax::GenericParamKind::Size)
        .map(|param| {
            let mut places = Vec::new();
            for (argument, parameter) in function.params.iter().enumerate() {
                let Some(shape) = crate::tensor::tensor_shape_id(types, parameter.ty) else {
                    continue;
                };
                let axes = match types.get_index(shape) {
                    radix_types::IndexExpr::Tuple(axes) => axes.clone(),
                    _ => vec![shape],
                };
                for (axis, extent) in axes.into_iter().enumerate() {
                    if matches!(
                        types.get_index(extent),
                        radix_types::IndexExpr::Param(name) if *name == param.name
                    ) {
                        places.push((argument, axis));
                    }
                }
            }
            places
        })
        .collect()
}

/// Follow aliases to reject void, none, and never as error-channel payloads.
/// This check precedes ordinary classification so a void-like channel gets a specific refusal.
/// Assumes an acyclic alias chain from analysis; an out-of-arena type ID panics during lookup.
fn is_void_or_none(types: &radix_types::TypeTable, ty: radix_types::TypeId) -> bool {
    match types.get(ty) {
        radix_types::Type::Alias(_, inner) => is_void_or_none(types, *inner),
        radix_types::Type::Primitive(
            radix_types::Primitive::Void
            | radix_types::Primitive::None
            | radix_types::Primitive::Never,
        ) => true,
        _ => false,
    }
}

/// Build a C placeholder result for the alternate-exit epilogue, not a successful source value.
/// Callers inspect the channel before using this result. Pointer classes use `NULL`, supported
/// scalar classes use zero, and remaining value structs use zero initialization; spelling errors
/// propagate. This helper does not request headers or establish a source-level default value.
fn zero_of(emitter: &Emitter<'_>, class: Ty) -> Result<String, CodegenError> {
    let c_type = emitter.c_type(class)?;
    if c_type.ends_with('*') {
        Ok("NULL".to_owned())
    } else if class == Ty::Decimal {
        Ok("(faber_dec){0}".to_owned())
    } else if matches!(
        class,
        Ty::Int
            | Ty::Bool
            | Ty::Sized(_)
            | Ty::Modular(_)
            | Ty::Saturating(_)
            | Ty::Bits(_)
            | Ty::None
    ) {
        Ok("0".to_owned())
    } else {
        Ok(format!("({c_type}){{0}}"))
    }
}
