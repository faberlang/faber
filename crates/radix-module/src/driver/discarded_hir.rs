//! Keep analyzed side tables coherent when an executable subtree is discarded.
//! Only definitions introduced by the subtree die. A path referencing a retained
//! declaration must never cause the declaration or its facts to be removed.

use super::AnalyzedModule;
use crate::semantic;
use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirEntryPresentation, HirExpression, HirId, HirSourceAnchorId, HirStatement, HirTriviaOwnerKind,
};
use radix_lexer::Symbol;

#[derive(Default)]
struct DeadNodes {
    hirs: FxHashSet<HirId>,
    defs: FxHashSet<DefId>,
    block_ends: FxHashSet<HirSourceAnchorId>,
}

impl radix_hir::visit::HirVisitor for DeadNodes {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.defs.insert(def_id);
    }
    fn visit_block(&mut self, block: &HirBlock) {
        if let Some(end) = &block.end {
            self.block_ends.insert(end.id.clone());
        }
        radix_hir::visit::walk_block(self, block);
    }
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.hirs.insert(stmt.id);
        walk_stmt(self, stmt);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.hirs.insert(expr.id);
        walk_expr(self, expr);
    }
}

impl AnalyzedModule {
    /// Remove the executable body of an imported source module before transport.
    /// Module annotations and the separately analyzed CLI plan remain available
    /// for mounted commands.
    pub fn discard_imported_entry(&mut self) {
        let Some(entry) = self.hir.entry.take() else { return };
        let mut dead = DeadNodes::default();
        dead.visit_block(&entry);
        let trivia = &mut self.presentation.trivia;
        trivia.entry = HirEntryPresentation::Implicit;
        trivia
            .owners
            .retain(|owner| owner.kind != HirTriviaOwnerKind::Entry);
        self.presentation
            .reduction_preludes
            .retain(|prelude| !dead.hirs.contains(&prelude.reduction));
        self.discard_binding_exprs
            .retain(|id| !dead.hirs.contains(id));
        self.local_constant_facts
            .retain(|fact| !dead.defs.contains(&fact.local));
        self.prune_discarded_nodes(&dead);
    }

    /// Drop side-table references after a build-time initializer was replaced.
    #[cfg(feature = "mir-clif")]
    pub(super) fn prune_removed_expression(&mut self, expression: &HirExpression) {
        let mut dead = DeadNodes::default();
        dead.visit_expr(expression);
        self.prune_discarded_nodes(&dead);
    }

    fn prune_discarded_nodes(&mut self, dead: &DeadNodes) {
        self.presentation
            .prune_removed_nodes(&dead.hirs, &dead.defs, &dead.block_ends);
        // Generic witnesses describe live call sites. Their evidence must not outlive their HirIds.
        self.types
            .resolved_generic_calls
            .retain(|call| !call.call_id.is_some_and(|id| dead.hirs.contains(&id)));
        // Resolved-use facts recorded for the same body name locals that just
        // left the live HIR; a stale record fails `check_def` at FHIR load.
        let uses: Vec<semantic::ResolvedUse> = self
            .resolved_uses
            .to_snapshot()
            .into_iter()
            .filter(|use_site| {
                let local = use_site.local.or(match &use_site.key {
                    semantic::ResolvedUseKey::Local(def_id) => Some(*def_id),
                    semantic::ResolvedUseKey::Portable(_) => None,
                });
                !local.is_some_and(|def_id| dead.defs.contains(&def_id))
                    && !use_site
                        .enclosing
                        .is_some_and(|def_id| dead.defs.contains(&def_id))
            })
            .collect();
        self.resolved_uses = semantic::ResolvedUseIndex::from_snapshot(uses);
        self.invalidate_dependency_facts();
    }
}
