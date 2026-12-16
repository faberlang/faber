//! The single home of the standalone failable-closure fixed point over HIR.
//!
//! Backends consume [`derive_failable_defs`] instead of re-deriving the
//! transitive failable set from their own HIR walks at emit time. This is the
//! derivation for leaf backends that must stay `radix-semantic`-free;
//! `radix-semantic`'s function-fact table publishes the richer
//! analyzed-application surface over the same law, and module dispatch
//! converts that table into the neutral `crate::FailableFacts` carrier for
//! the codegen boundary.
//!
//! The law:
//! - Direct unsuppressed `iace` marks the enclosing function failable.
//! - A declared `err_ty` (`⇥ E`) marks the function failable even without
//!   throw evidence.
//! - Direct `ad` marks the defining function failable for codegen (host
//!   frame errors are catchable) but does not propagate through the call
//!   graph.
//! - Calls — including receiver-resolved method calls — to failable
//!   functions make callers failable, repeated to a fixed point.
//! - `Handled` bodies (the source `fac`/`cape` form), `capta` trap bodies,
//!   `call ⊥ default` bodies, locally recovered route materializations
//!   (`ad … ↦ T ⊥ default` and `dst ↤ ad … ⊥ default`), and the then-arm of an
//!   arm-attached `cape` are contained: their throws and failable calls do not
//!   escape.
//! - A closure body is not a boundary: a throw or failable call inside a
//!   closure marks the enclosing function failable, as in the semantic
//!   function-fact table; only the containment forms above suppress it.
//!
//! Effects: a pure walk over HIR plus an optional type arena. Nothing is
//! mutated, no diagnostics are emitted, and the derivation cannot fail — an
//! unresolvable call simply leaves no edge.

use crate::visit::{HirVisitor, walk_expr};
use crate::{DefId, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirModule};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId, TypeTable};

/// Per-function dependency evidence collected in one HIR walk.
///
/// `direct_throw` and `direct_ad` observe unsuppressed evidence; `calls`
/// records unsuppressed call edges (path callees and resolvable struct
/// methods). An empty `calls` set is not proof that the body calls nothing:
/// non-path callees and unresolved receivers leave no edge.
#[derive(Default)]
struct FnDeps {
    direct_throw: bool,
    direct_ad: bool,
    calls: FxHashSet<DefId>,
}

/// Derive the transitive set of failable definitions for one HIR module.
///
/// Returns the definition IDs of top-level functions and struct methods that
/// are failable under the module law above. The module entry block has no
/// definition and produces no row here; the semantic function-fact table is
/// the surface that also carries a synthetic entry row.
///
/// `types` enables receiver-typed method-call resolution; pass `None` only
/// before a type table exists. A missing table — or a receiver whose type is
/// not yet recorded — leaves the method-call edge unrecorded: direct evidence
/// still marks the method itself, and only the caller edge is lost.
#[must_use]
pub fn derive_failable_defs(hir: &HirModule, types: Option<&TypeTable>) -> FxHashSet<DefId> {
    let method_index = collect_struct_method_defs(hir);
    let (fn_deps, declared_err) = collect_function_dependencies(hir, &method_index, types);
    propagate_failable(&fn_deps, &declared_err)
}

/// Walk every function once, collecting its declared `⇥` plus its body's
/// throws, materializations, and unsuppressed call edges. A body-less
/// declaration (an interface method) yields empty evidence.
fn collect_function_dependencies(
    hir: &HirModule,
    method_index: &MethodDefIndex,
    types: Option<&TypeTable>,
) -> (FxHashMap<DefId, FnDeps>, FxHashSet<DefId>) {
    let mut fn_deps = FxHashMap::default();
    let mut declared_err = FxHashSet::default();

    for_each_hir_function(hir, |def_id, func| {
        if func.err_ty.is_some() {
            declared_err.insert(def_id);
        }

        let mut visitor = DependencyVisitor {
            deps: FnDeps::default(),
            suppressed: false,
            method_index,
            types,
        };
        if let Some(body) = &func.body {
            visitor.visit_block(body);
        }
        fn_deps.insert(def_id, visitor.deps);
    });

    (fn_deps, declared_err)
}

/// Fixed point of the failable law: seed from direct throws and declared
/// channels, propagate along reverse call edges, then add `ad` definitions
/// without propagating them.
fn propagate_failable(
    fn_deps: &FxHashMap<DefId, FnDeps>,
    declared_err: &FxHashSet<DefId>,
) -> FxHashSet<DefId> {
    // Reverse edges: callee → callers. Worklist visits each edge once (O(N+E))
    // instead of rescanning the full map each fixed-point iteration (O(D×N)).
    let mut callers: FxHashMap<DefId, Vec<DefId>> = FxHashMap::default();
    for (def_id, deps) in fn_deps {
        for &callee in &deps.calls {
            callers.entry(callee).or_default().push(*def_id);
        }
    }

    let mut failable = FxHashSet::default();
    let mut worklist: Vec<DefId> = Vec::new();
    for (def_id, deps) in fn_deps {
        if (deps.direct_throw || declared_err.contains(def_id)) && failable.insert(*def_id) {
            worklist.push(*def_id);
        }
    }
    while let Some(callee) = worklist.pop() {
        let Some(cs) = callers.get(&callee) else {
            continue;
        };
        for &caller in cs {
            if failable.insert(caller) {
                worklist.push(caller);
            }
        }
    }
    // Host `ad` materialize is fallible at the defining function only so
    // fac/cape can catch FrameError without forcing every caller to declare ⇥.
    for (def_id, deps) in fn_deps {
        if deps.direct_ad {
            failable.insert(*def_id);
        }
    }
    failable
}

/// Maps `(struct_def_id, method_symbol)` to the method's [`DefId`].
type MethodDefIndex = FxHashMap<(DefId, Symbol), DefId>;

/// Index the module's own struct methods by `(struct definition, method
/// name)`. Structs from other modules are absent, so their calls resolve to
/// no edge here.
fn collect_struct_method_defs(hir: &HirModule) -> MethodDefIndex {
    let mut index = MethodDefIndex::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            index.insert((item.def_id, method.func.name), method.def_id);
        }
    }
    index
}

/// Resolve a method call's receiver type and method name to a [`DefId`].
///
/// Resolution needs the receiver's checked type; a receiver without one, or
/// whose type unwraps to a non-struct, yields `None` and no edge forms.
fn resolve_method_call_def(
    method_index: &MethodDefIndex,
    receiver: &HirExpression,
    method: Symbol,
    types: Option<&TypeTable>,
) -> Option<DefId> {
    let receiver_ty = receiver.ty?;
    let struct_def = struct_def_from_type(receiver_ty, types)?;
    method_index.get(&(struct_def, method)).copied()
}

/// Walk through type wrappers to find the underlying struct definition.
/// `Ref`, `Applied`, and `Alias` wrappers carry the struct underneath; every
/// other type is not a method receiver this walk can resolve.
fn struct_def_from_type(ty: TypeId, types: Option<&TypeTable>) -> Option<DefId> {
    match types?.get(ty) {
        Type::Struct(def) => Some(*def),
        Type::Ref(_, inner) | Type::Applied(inner, _) | Type::Alias(_, inner) => {
            struct_def_from_type(*inner, types)
        }
        _ => None,
    }
}

/// Walks one function body, recording dependency evidence unless the walk
/// is currently inside a containing boundary.
struct DependencyVisitor<'a> {
    deps: FnDeps,
    suppressed: bool,
    method_index: &'a MethodDefIndex,
    types: Option<&'a TypeTable>,
}

impl DependencyVisitor<'_> {
    /// Run `f` with containment active, restoring the previous state after:
    /// containment applies to exactly the contained subtree, never to the
    /// code around it.
    fn with_suppressed(&mut self, suppressed: bool, f: impl FnOnce(&mut Self)) {
        let previous = self.suppressed;
        self.suppressed = suppressed;
        f(self);
        self.suppressed = previous;
    }

    /// Record a call edge unless the call sits inside a containing boundary.
    fn note_call(&mut self, callee: DefId) {
        if !self.suppressed {
            self.deps.calls.insert(callee);
        }
    }

    /// Visit the source operand of a `↦` / `↤` conversion that carries an
    /// inline `⊥ recovery`.
    ///
    /// WHY: `ad '<route>' [(opener)] ↦ T ⊥ fallback` (and `dst ↤ ad … ⊥ fallback`)
    /// catches its own route/materialization failure locally, so the `Route`
    /// node itself does not escape as `direct_ad`; any unrecovered throw or
    /// failable call inside `opener` still executes before conversion and is
    /// visited at the current suppression level.
    fn visit_recovered_conversion_source(&mut self, source: &HirExpression) {
        match &source.kind {
            HirExpressionKind::Route { opener, .. } => {
                if let Some(opener) = opener {
                    self.visit_expr(opener);
                }
            }
            _ => self.visit_expr(source),
        }
    }
}

impl HirVisitor for DependencyVisitor<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Throw(_) => {
                if !self.suppressed {
                    self.deps.direct_throw = true;
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Route { .. } => {
                if !self.suppressed {
                    self.deps.direct_ad = true;
                }
                walk_expr(self, expr);
            }
            // Only path callees give an edge; an indirect callee is
            // invisible to this fixed point.
            HirExpressionKind::Call(callee, _, _, _) => {
                if let HirExpressionKind::Path(def_id) = &callee.kind {
                    self.note_call(*def_id);
                }
                walk_expr(self, expr);
            }
            // Receiver-resolved method calls propagate failable-ness to the
            // caller exactly like path calls; an unresolved receiver leaves
            // no edge.
            HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
                if let Some(method_def) =
                    resolve_method_call_def(self.method_index, receiver, *method, self.types)
                {
                    self.note_call(method_def);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Handled { body, catch } => {
                // The handler body is not contained: a throw inside the
                // catch still escapes the function.
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
                self.visit_block(&catch.body);
            }
            // A `capta` trap captures every alternate exit inside its body
            // into the trap value — the enclosing function stays
            // non-failable.
            HirExpressionKind::Trap(body) => {
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
            }
            // `call ⊥ default` contains the call's failure; the default is
            // evaluated outside the boundary, so its own throws still
            // escape.
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.with_suppressed(true, |visitor| visitor.visit_block(body));
                self.visit_expr(default);
            }
            HirExpressionKind::Conversion {
                source, recovery, ..
            } => {
                if let Some(recovery) = recovery {
                    self.visit_recovered_conversion_source(source);
                    self.visit_expr(recovery);
                } else {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                if let Some(recovery) = recovery {
                    self.visit_expr(target);
                    self.visit_recovered_conversion_source(source);
                    self.visit_expr(recovery);
                } else {
                    walk_expr(self, expr);
                }
            }
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                self.visit_expr(cond);
                if let Some(catch) = then_catch {
                    // The attached `cape` owns throw sites in its then arm;
                    // only the catch and the else arm remain enclosing code.
                    self.with_suppressed(true, |visitor| visitor.visit_block(then_block));
                    self.visit_block(&catch.body);
                } else {
                    self.visit_block(then_block);
                }
                if let Some(else_block) = else_block {
                    self.visit_block(else_block);
                }
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Visit every top-level function and every struct method with its
/// definition ID. Other item kinds carry no callable body, and the module
/// entry block is not a function item, so it yields no row here.
fn for_each_hir_function<'a, F>(hir: &'a HirModule, mut visit: F)
where
    F: FnMut(DefId, &'a HirFunction),
{
    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(func) => visit(item.def_id, func),
            HirItemKind::Struct(strukt) => {
                for method in &strukt.methods {
                    visit(method.def_id, &method.func);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "failable_test.rs"]
mod tests;
