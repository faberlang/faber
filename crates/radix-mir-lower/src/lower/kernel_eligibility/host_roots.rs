//! HIR reachability used to request optional device entries from ordinary host calls.
//!
//! Starting at the module entry, this scan follows local free-function path calls and propagates
//! whether they may execute inside an authored eligibility region. It returns source `DefId`s,
//! not MIR IDs or eligibility proofs; the parent module intersects demand with semantic and MIR
//! admission. Imports, methods as named targets, and authored device functions are not traversed
//! as ordinary free functions. With no entry or reachable active calls, the result is empty.
//!
//! The HIR must have resolved definition/node identities from the same analyzed unit. The walk
//! distinguishes active and inactive visits, treats async/generator boundaries as inactive, and
//! expands syntactically known closures only at possible invocation sites. It is a conservative
//! syntax scan, not execution, alias analysis, or proof that a callback is actually invoked. All
//! state is local: no HIR mutation, diagnostics, file access, or tool execution occurs here.

use super::{
    AnalyzedModuleApplicationView, DefId, FxHashMap, FxHashSet, HirBlock, HirExpression, HirExpressionKind, HirItemKind,
};
#[cfg(test)]
use CallScan as Calls;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local};

/// Return ordinary source functions reachable under an eligibility region in this unit's entry.
///
/// The result is unordered and may include unproven or bodyless functions. Absence means the
/// bounded HIR scan did not find active reachability, not that the function is ineligible. No
/// eligibility side tables are read here; callers must enforce admission separately.
pub(super) fn requested(unit: AnalyzedModuleApplicationView<'_>) -> FxHashSet<DefId> {
    requested_hir(unit.hir)
}

/// Trace local free-function calls from entry, visiting each inherited activity state once.
///
/// Calls to IDs absent from the top-level function index are ignored. Function bodies are scanned
/// even when reached inactive so a region inside them can start new active demand. Authored device
/// bodies are excluded because their required dependencies are collected from MIR elsewhere.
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
    let mut scan = CallScan::new(false);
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
        // A first inactive visit must not suppress a later active call to the same helper. The
        // pair also bounds recursive call graphs without treating recursion as eligibility proof.
        if !visited.insert((id, active)) {
            continue;
        }
        if active {
            requested.insert(id);
        }
        if let Some(body) = &function.body {
            let mut scan = CallScan::new(active);
            scan.visit_block(body);
            pending.extend(scan.calls);
        }
    }
    requested
}

/// Per-body syntax walk carrying eligible-scope activity and locally recognized closure bodies.
struct CallScan {
    /// Whether calls at the current syntax position inherit an authored eligibility region.
    active: bool,
    /// Direct path calls paired with their activity; duplicates are harmless to the outer worklist.
    calls: Vec<(DefId, bool)>,
    /// Closure bodies introduced by local initializers, including simple path aliases only.
    closures: FxHashMap<DefId, Box<HirExpression>>,
    /// Closure aliases already expanded in each activity state, bounding repeated/self expansion.
    visited_closures: FxHashSet<(DefId, bool)>,
}

impl CallScan {
    /// Start a body scan with inherited activity and no closure or call history.
    fn new(active: bool) -> Self {
        Self { active, calls: Vec::new(), closures: FxHashMap::default(), visited_closures: FxHashSet::default() }
    }

    /// Expand a literal closure or recognized local alias at a possible invocation position.
    ///
    /// Unknown values do nothing. Alias bodies are cloned to let recursive visitation mutate the
    /// walk's maps; this does not resolve arbitrary assignments, parameters, or returned closures.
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

impl HirVisitor for CallScan {
    /// Activate an authored eligibility block lexically, restoring inherited activity on exit.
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

    /// Remember closure initializers and simple aliases without executing their bodies.
    fn visit_local(&mut self, local: &radix_hir::HirLocal) {
        // This is intentionally not an assignment-sensitive closure environment. Only the
        // initializer shapes below supply bodies; the ordinary walk still visits other effects.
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

    /// Distinguish region execution and possible callbacks from inert closure construction.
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
                    // The lowered post-test loop packages its test with the body. Only the
                    // body inherits this loop marker's eligibility; the test retains the
                    // enclosing scope's activity rather than silently widening the region.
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
#[path = "host_roots_test.rs"]
mod tests;
