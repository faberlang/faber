//! Reachable ordinary calls that may execute under an authored eligible scope.

use super::*;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local};

pub(super) fn requested(unit: AnalyzedModuleApplicationView<'_>) -> FxHashSet<DefId> {
    requested_hir(unit.hir)
}

fn requested_hir(hir: &radix_hir::HirModule) -> FxHashSet<DefId> {
    let functions: FxHashMap<_, _> = hir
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
    if let Some(entry) = &hir.entry {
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

    fn invoke_closure(&mut self, expression: &HirExpression) {
        match &expression.kind {
            HirExpressionKind::Clausura(_, _, _, body) => self.visit_expr(body),
            HirExpressionKind::Path(id)
                if self.visited_closures.insert((*id, self.active))
                    && let Some(body) = self.closures.get(id).cloned() =>
            {
                self.visit_expr(&body);
            }
            _ => {}
        }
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
            HirExpressionKind::Call(callee, _, args, _) => {
                if let HirExpressionKind::Path(id) = callee.kind {
                    self.calls.push((id, self.active));
                }
                // Invoking a closure-valued callee or passing one to a
                // callback position can execute the body; merely creating
                // the same closure elsewhere cannot.
                self.invoke_closure(callee);
                for argument in args {
                    self.invoke_closure(&argument.expr);
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                // A closure-valued receiver and closure arguments are both
                // callback positions. Normal receiver/argument expressions
                // are still visited by the standard HIR walk below.
                self.invoke_closure(receiver);
                for argument in args {
                    self.invoke_closure(&argument.expr);
                }
                walk_expr(self, expr);
            }
            // Closure creation does not itself execute its body.
            HirExpressionKind::Clausura(..) => {}
            _ => walk_expr(self, expr),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use radix_hir::{DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirLocal};
    use radix_lexer::{Interner, Span};

    fn path(id: DefId) -> HirExpression {
        HirExpression { id: HirId(0), kind: HirExpressionKind::Path(id), ty: None, span: Span::default() }
    }

    fn helper_call(helper: DefId) -> HirExpression {
        HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Call(Box::new(path(helper)), Vec::new(), Vec::new(), None),
            ty: None,
            span: Span::default(),
        }
    }

    #[test]
    fn host_roots_argument_closure_requests_helper_but_creation_stays_inert() {
        let helper = DefId(41);
        let closure = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Clausura(Vec::new(), None, None, Box::new(helper_call(helper))),
            ty: None,
            span: Span::default(),
        };
        let mut calls = Calls::new(true);
        calls.visit_expr(&closure);
        assert!(calls.calls.is_empty(), "creating a closure does not execute its body");

        let argument = HirCallArg { name: None, spread: false, marker: None, expr: closure, span: Span::default() };
        let call = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Call(Box::new(path(DefId(50))), Vec::new(), vec![argument], None),
            ty: None,
            span: Span::default(),
        };
        calls.visit_expr(&call);
        assert!(calls.calls.contains(&(helper, true)));
    }

    #[test]
    fn host_roots_method_receiver_expands_local_closure_alias() {
        let helper = DefId(41);
        let alias = DefId(42);
        let mut calls = Calls::new(true);
        calls.visit_local(&HirLocal {
            def_id: alias,
            name: Interner::new().intern("callback"),
            ty: None,
            init: Some(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::Clausura(Vec::new(), None, None, Box::new(helper_call(helper))),
                ty: None,
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size_decl: false,
            size_static: false,
        });
        let method = HirExpression {
            id: HirId(4),
            kind: HirExpressionKind::MethodCall(
                Box::new(path(alias)),
                Interner::new().intern("invoke"),
                Vec::new(),
                Vec::new(),
                None,
            ),
            ty: None,
            span: Span::default(),
        };
        calls.visit_expr(&method);
        assert!(calls.calls.contains(&(helper, true)));
    }
}
