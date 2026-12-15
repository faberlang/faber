//! Closure capture facts for by-reference capture.
//!
//! An unmarked Faber closure shares its enclosing scope: a captured name IS
//! the enclosing binding. A backend needs real shared storage for a binding
//! only when that sharing is observable — when the binding is rebound after
//! its declaration, anywhere in the body, inside or outside a closure. A
//! binding that is never rebound can be copied at capture with identical
//! behavior, so it keeps the cheap value capture.
//!
//! Scope of the facts: locals (`const` and `var`) declared in the walked
//! body, including locals declared inside nested closures. Parameters,
//! module items and loop bindings are not tracked in these sets: an
//! `itera … sit i` binding is fresh per iteration and never rebound, so a
//! closure created in a loop sees its own `i`.
//!
//! Consumers: backends whose aggregates are reference carriers (the MIR
//! runner) only need [`CaptureFacts::shared`], and MIR lowering installs
//! exactly that set. Backends with value-semantics carriers (Rust
//! `Vec`/`String`) also consult [`CaptureFacts::content_mutated`]: a
//! captured aggregate whose content is mutated in place must share storage
//! too, because a copy taken at capture would never see the mutation. A
//! `mut` binder of an iteration loop (`For`, lockstep, or range) is the one
//! loop binding a closure may rebind; its capture is a value, so such a store
//! is reported apart, in [`CaptureFacts::rebound_in_closure`], and never as
//! shared storage.
//!
//! This module is a pure walk over HIR: it reads the tree, mutates nothing,
//! emits no diagnostics, and cannot fail.

use crate::nodes::{
    HirArgMarker, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirLocal, HirModule,
    HirParam, HirStatement, HirStatementKind,
};
use crate::visit::{HirVisitor, walk_expr, walk_local, walk_stmt};
use handroll::{FxHashMap, FxHashSet};
use radix_types::DefId;

/// Capture facts for one callable body (or a whole module).
///
/// The first three sets contain definition IDs of tracked locals only, and
/// `shared` and `content_mutated` are subsets of `captured`: a local is
/// reported only when some reference to it sits inside a closure nested
/// deeper than its declaration.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CaptureFacts {
    /// Locals (`const` or `var`) referenced from inside a closure nested
    /// deeper than the declaration. Capture alone does not force shared
    /// storage: an unrebound captured local may be copied.
    pub captured: FxHashSet<DefId>,
    /// Captured `var` locals that are also rebound somewhere in the walked
    /// body — a bare-name `←` or `↤` target, or `↑`/`↓` on the bare name.
    /// Rebinding is what makes by-reference sharing observable, so these
    /// need shared-cell storage.
    pub shared: FxHashSet<DefId>,
    /// Captured locals that are the root of an in-place content mutation: a
    /// method-call receiver (`xs.append(…)`), a field/index assignment
    /// target (`xs[0] ← …`), or a `⇇` copy-into target (`xs ⇇ ys`).
    /// Conservative: any method call counts, including read-only methods,
    /// because per-method effects are not consulted here.
    pub content_mutated: FxHashSet<DefId>,
    /// `mut` binders of an iteration loop (`for from … let mut x`, lockstep,
    /// or range) that a closure nested deeper than the loop rebinds — a
    /// bare-name `←` or `↤` target, or `↑`/`↓` on the bare name, inside that
    /// closure. The binder is fresh per iteration and the closure holds its
    /// value at creation, so the store is private to the closure and persists
    /// across its calls: a backend gives the capture closure-private mutable
    /// storage, never a cell shared with the enclosing binder. Loop binders
    /// stay out of the other three sets.
    pub rebound_in_closure: FxHashSet<DefId>,
}

impl CaptureFacts {
    /// Facts for one callable body block, closures nested inside it
    /// included. References outside the block are not seen, so the facts are
    /// complete only for locals that this block declares.
    #[must_use]
    pub fn for_block(block: &HirBlock) -> Self {
        let mut collector = CaptureCollector::default();
        collector.visit_block(block);
        collector.finish()
    }

    /// Facts for an arbitrary expression body — the shape closure lowering
    /// uses, where there is no enclosing statement list to walk.
    #[must_use]
    pub fn for_expr(expr: &HirExpression) -> Self {
        let mut collector = CaptureCollector::default();
        collector.visit_expr(expr);
        collector.finish()
    }

    /// Facts for every callable body plus the module entry block, merged
    /// into one fact set per definition. A definition's sets then reflect
    /// all of its uses module-wide, which is what whole-module backends
    /// need.
    #[must_use]
    pub fn for_module(module: &HirModule) -> Self {
        let mut collector = CaptureCollector::default();
        collector.visit_program(module);
        collector.finish()
    }

    /// Whether `def_id` needs shared-cell storage — membership in
    /// [`CaptureFacts::shared`].
    #[must_use]
    pub fn is_shared(&self, def_id: DefId) -> bool {
        self.shared.contains(&def_id)
    }
}

/// One walk's accumulator: records each tracked local's declaration depth
/// and the deepest closure depth that references it, so `finish` can
/// separate a capture from an ordinary same-scope use.
#[derive(Default)]
struct CaptureCollector {
    /// Current closure nesting depth; zero outside every closure body.
    depth: u32,
    /// Closure depth at which each tracked local is declared.
    declared: FxHashMap<DefId, u32>,
    /// Tracked locals declared `var`.
    mutable: FxHashSet<DefId>,
    /// Deepest closure depth at which each def is referenced.
    deepest_use: FxHashMap<DefId, u32>,
    /// Locals rebound somewhere in the walked body (bare-name targets).
    rebound: FxHashSet<DefId>,
    /// Locals that are the root place of an in-place content mutation.
    content_mutated: FxHashSet<DefId>,
    /// `mut` loop binders, at the closure depth of their loop.
    mutable_loop_binders: FxHashMap<DefId, u32>,
    /// Deepest closure depth at which each def is the bare-name target of a
    /// rebind.
    deepest_rebind: FxHashMap<DefId, u32>,
}

impl CaptureCollector {
    /// Derive the public sets from the walk. A local is captured when its
    /// deepest reference is strictly deeper than its declaration; `shared`
    /// additionally requires `var` and a rebind, and `content_mutated` is
    /// intersected with capture so only captured locals are reported.
    fn finish(self) -> CaptureFacts {
        let captured: FxHashSet<DefId> = self
            .declared
            .iter()
            .filter(|(def_id, depth)| {
                self.deepest_use
                    .get(def_id)
                    .is_some_and(|used| used > depth)
            })
            .map(|(def_id, _)| *def_id)
            .collect();
        let shared = captured
            .iter()
            .copied()
            .filter(|def_id| self.mutable.contains(def_id) && self.rebound.contains(def_id))
            .collect();
        let content_mutated = captured
            .iter()
            .copied()
            .filter(|def_id| self.content_mutated.contains(def_id))
            .collect();
        // A loop binder is captured by value: only a rebind inside a closure
        // nested deeper than the loop is a store the closure must keep.
        let rebound_in_closure = self
            .mutable_loop_binders
            .iter()
            .filter(|(def_id, depth)| {
                self.deepest_rebind
                    .get(def_id)
                    .is_some_and(|rebound| rebound > *depth)
            })
            .map(|(def_id, _)| *def_id)
            .collect();
        CaptureFacts {
            captured,
            shared,
            content_mutated,
            rebound_in_closure,
        }
    }

    /// Classify an assignment-like target: a bare name rebinds the binding,
    /// while a field or index target instead mutates the content at the root
    /// of the place (`←` rebinds names only, never places).
    fn note_rebind(&mut self, target: &HirExpression) {
        match &target.kind {
            HirExpressionKind::Path(def_id) => {
                self.rebound.insert(*def_id);
                let deepest = self.deepest_rebind.entry(*def_id).or_insert(self.depth);
                *deepest = (*deepest).max(self.depth);
            }
            HirExpressionKind::Field(base, _) | HirExpressionKind::Index(base, _) => {
                self.note_content_mutation(base);
            }
            _ => {}
        }
    }

    /// Descend through field and index projections to the root name — the
    /// binding whose stored content changes — and record it.
    fn note_content_mutation(&mut self, place: &HirExpression) {
        match &place.kind {
            HirExpressionKind::Path(def_id) => {
                self.content_mutated.insert(*def_id);
            }
            HirExpressionKind::Field(base, _) | HirExpressionKind::Index(base, _) => {
                self.note_content_mutation(base);
            }
            _ => {}
        }
    }

    /// Classify each `mut` argument's place like an assignment target.
    fn note_mut_args(&mut self, args: &[HirCallArg]) {
        for arg in args {
            if arg.marker == Some(HirArgMarker::Mut) {
                self.note_rebind(&arg.expr);
            }
        }
    }

    /// Walk a closure's parameters and body one nesting level deeper. The
    /// caller returns without the default expression walk, so these nodes
    /// are visited exactly once.
    fn visit_closure(&mut self, params: &[HirParam], body: &HirExpression) {
        self.depth += 1;
        for param in params {
            self.visit_param(param);
        }
        self.visit_expr(body);
        self.depth -= 1;
    }
}

impl HirVisitor for CaptureCollector {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        // `place ↑` / `place ↓` follows the assignment-target law: a bare
        // name rebinds, a field or index place mutates the root content.
        if let HirStatementKind::IncDec(inc_dec) = &stmt.kind {
            self.note_rebind(&inc_dec.target);
        }
        walk_stmt(self, stmt);
    }

    fn visit_local(&mut self, local: &HirLocal) {
        // Record the declaration at the current closure depth. Only
        // `HirLocal` statements are tracked: parameters and loop binders
        // never enter `declared`, so they can never be reported captured.
        // The initializer is walked at the same depth, so a use there alone
        // cannot make the local captured.
        self.declared.insert(local.def_id, self.depth);
        if local.mutable {
            self.mutable.insert(local.def_id);
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            // Track the deepest referencing depth; a use at the declaration's
            // own depth is an ordinary scope use, not a capture.
            HirExpressionKind::Path(def_id) => {
                let deepest = self.deepest_use.entry(*def_id).or_insert(self.depth);
                *deepest = (*deepest).max(self.depth);
            }
            // Only the target is classified; the assigned value stays an
            // ordinary read.
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::ShapedConversionAssign(crate::HirShapedConversionAssign {
                target,
                ..
            }) => {
                self.note_rebind(target);
            }
            // A `mut` argument is a store to its place: the callee's copy-out
            // is written back, so a bare name rebinds and a field or index
            // place mutates the root content, as for an assignment target.
            HirExpressionKind::Call(_, _, args, ..) => self.note_mut_args(args),
            // Conservative: every method call counts as a content mutation
            // of its receiver, because the walk does not consult
            // per-method effects.
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.note_content_mutation(receiver);
                self.note_mut_args(args);
            }
            // The `⇇` target and the `⇇` sink are mutated in place; their
            // operands stay reads.
            HirExpressionKind::CopyInto { target, .. } => self.note_content_mutation(target),
            HirExpressionKind::SinkInto { sink, .. } => self.note_content_mutation(sink),
            // A `mut` loop binder is recorded at its loop's closure depth;
            // the body is walked at that same depth, so only a closure
            // inside the body rebinds it deeper. Only `mutable` binders can
            // be rebound. Lockstep and range walks carry the same flag over
            // every binder. The default walk visits the loop like any other
            // expression.
            HirExpressionKind::For {
                binding,
                mutable: true,
                ..
            } => {
                self.mutable_loop_binders.insert(*binding, self.depth);
            }
            HirExpressionKind::ForLockstep {
                bindings,
                mutable: true,
                ..
            }
            | HirExpressionKind::ForRange {
                bindings,
                mutable: true,
                ..
            } => {
                for (binding, _) in bindings {
                    self.mutable_loop_binders.insert(*binding, self.depth);
                }
            }
            // The depth counter must bracket exactly the parameters and
            // body, so the closure is walked here and the default walk is
            // skipped by returning below.
            HirExpressionKind::Closure(params, _, _, body) => {
                self.visit_closure(params, body);
                return;
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

#[cfg(test)]
#[path = "capture_test.rs"]
mod capture_tests;
