//! Reachable ordinary calls that may execute under an authored eligible scope.

use super::*;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local};

pub(super) fn requested(unit: AnalyzedModuleApplicationView<'_>) -> FxHashSet<DefId> {
    let functions: FxHashMap<_, _> = unit
        .hir
        .items
        .iter()
        .filter_map(|item| {
            if let HirItemKind::Function(function) = &item.kind {
                Some((item.def_id, function.as_ref()))
            } else {
                None
            }
        })
        .collect();
    let mut scan = Calls::new(false);
    if let Some(entry) = &unit.hir.entry {
        scan.visit_block(entry);
    }
    let mut pending = scan.calls;
    let mut visited = FxHashSet::default();
    let mut requested = FxHashSet::default();
    while let Some((id, inherited)) = pending.pop() {
        let Some(function) = functions.get(&id) else { continue };
        if function.nucleum_role().is_some() {
            continue;
        }
        let active = inherited && !function.is_async && !function.is_generator;
        if !visited.insert((id, active)) {
            continue;
        }
        if active {
            requested.insert(id);
        }
        if let Some(body) = &function.body {
            let mut scan = Calls::new(active);
            scan.visit_block(body);
            pending.extend(scan.calls);
        }
    }
    requested
}

struct Calls {
    active: bool,
    calls: Vec<(DefId, bool)>,
    closures: FxHashMap<DefId, Box<HirExpression>>,
    visited_closures: FxHashSet<(DefId, bool)>,
}

impl Calls {
    fn new(active: bool) -> Self {
        Self { active, calls: Vec::new(), closures: FxHashMap::default(), visited_closures: FxHashSet::default() }
    }
}

impl HirVisitor for Calls {
    fn visit_block(&mut self, block: &HirBlock) {
        let before = self.active;
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region)
        {
            self.active = true;
        }
        walk_block(self, block);
        self.active = before;
    }

    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        if let Some(init) = &local.init {
            let body = match &init.kind {
                HirExpressionKind::Clausura(_, _, _, body) => Some(body.clone()),
                HirExpressionKind::Path(id) => self.closures.get(id).cloned(),
                _ => None,
            };
            if let Some(body) = body {
                self.closures.insert(local.def_id, body);
            }
        }
        walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Block(block) | HirExpressionKind::Loop(block)
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_eligibility_region) =>
            {
                let before = self.active;
                self.active = true;
                if block
                    .breakable
                    .is_some_and(radix_hir::HirBreakableKind::is_loop_marker)
                {
                    if let Some((body, test, _)) = block.fac_dum_parts() {
                        for statement in body {
                            self.visit_stmt(statement);
                        }
                        self.active = before;
                        self.visit_stmt(test);
                    }
                } else {
                    self.visit_block(block);
                }
                self.active = before;
            }
            HirExpressionKind::Call(callee, _, _, _) => {
                if let HirExpressionKind::Path(id) = callee.kind {
                    self.calls.push((id, self.active));
                    if self.visited_closures.insert((id, self.active))
                        && let Some(body) = self.closures.get(&id).cloned()
                    {
                        self.visit_expr(&body);
                    }
                }
                // A directly invoked closure follows the caller's active
                // permission. Creating a closure alone does not execute it.
                if let HirExpressionKind::Clausura(_, _, _, body) = &callee.kind {
                    self.visit_expr(body);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::Clausura(..) => {}
            _ => walk_expr(self, expr),
        }
    }
}
