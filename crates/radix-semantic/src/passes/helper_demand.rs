//! HIR call-graph demand for device callables: which ordinary functions a device body may run.
//!
//! Float widening must keep per-operation rounding for a function that may be lowered as a device
//! callable, and must widen a host-only function so its narrow-float trees compute in `f64` and
//! round once at the store. Admission alone does not divide them: a proven eligible helper is
//! materialized as a device variant only where something demands it. This pass reports the demand
//! side of that law from HIR alone.
//!
//! Demand has two sources. A device body executes on a device whatever its host caller does, so
//! every function reachable from a kernel entry, a caller-supplied device root (a manifest-bound
//! graphics stage or an AIR-lane body), or an authored eligibility region in the entry is
//! demanded. Everything else is a host-only function and belongs to the widened set.
//!
//! The scan is the conservative syntax walk used to request optional device entries from ordinary
//! host calls: it follows local free-function path calls, expands syntactically known closures
//! only at possible invocation sites, treats async/generator boundaries as inactive, and expands
//! an authored eligibility region lexically. It reads no eligibility proof and mutates nothing, so
//! callers must intersect the result with the helpers they admit; absence means the scan found no
//! demand, not that a function is illegal on a device.
//!
//! The result covers only this HIR reachability half of MIR demand. MIR additionally applies its
//! representation guard, so a demanded-but-guarded function still has no device variant; a caller
//! that keeps such a function at device width accepts that residual rather than guessing the
//! guard here. A unit with no entry has no host-scope root: only device-body callees are demanded,
//! and callers decide whether an entry-less unit's exported helpers may be demanded by a consumer.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_local};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal,
    HirModule,
};

/// Return the ordinary functions this module may execute inside a device body.
///
/// `device_roots` are definitions the driver knows lower for a device but that HIR cannot
/// recognize on its own (manifest-bound graphics stages and AIR-lane bodies); kernel entries are
/// taken from the function flags. The result is unordered, may include unproven or bodyless
/// functions, and always includes the roots themselves.
pub fn demanded(hir: &HirModule, device_roots: &FxHashSet<DefId>) -> FxHashSet<DefId> {
    demanded_with_imports(hir, device_roots).0
}

/// Return device demand and active imported calls (binding and optional namespace member).
pub fn demanded_with_imports(
    hir: &HirModule,
    device_roots: &FxHashSet<DefId>,
) -> (FxHashSet<DefId>, Vec<(DefId, Option<radix_lexer::Symbol>)>) {
    let functions: FxHashMap<DefId, &HirFunction> = hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            HirItemKind::Function(function) => Some((item.def_id, function.as_ref())),
            _ => None,
        })
        .collect();
    let mut demanded = FxHashSet::default();
    let mut pending: Vec<(DefId, bool)> = Vec::new();
    let mut imports = Vec::new();
    // A device body runs on the device whatever its host caller does, so its callees inherit
    // device execution rather than the enclosing host scope's activity.
    for (id, function) in &functions {
        if !function.is_kernel && !device_roots.contains(id) {
            continue;
        }
        demanded.insert(*id);
        if let Some(body) = &function.body {
            scan_calls(body, true, &mut pending, &mut imports);
        }
    }
    if let Some(entry) = &hir.entry {
        scan_calls(entry, false, &mut pending, &mut imports);
    }
    let mut visited: FxHashSet<(DefId, bool)> = FxHashSet::default();
    while let Some((id, inherited)) = pending.pop() {
        let Some(function) = functions.get(&id) else {
            if inherited {
                imports.push((id, None));
            }
            continue;
        };
        // Reaching a kernel from host code is a launch, not a call this scan follows.
        if function.is_kernel {
            continue;
        }
        let active = inherited && !function.is_async && !function.is_generator;
        // A first inactive visit must not suppress a later active call to the same helper. The
        // pair also bounds recursive call graphs without treating recursion as demand proof.
        if !visited.insert((id, active)) {
            continue;
        }
        if active {
            demanded.insert(id);
        }
        if let Some(body) = &function.body {
            scan_calls(body, active, &mut pending, &mut imports);
        }
    }
    (demanded, imports)
}

fn scan_calls(
    body: &HirBlock,
    active: bool,
    calls: &mut Vec<(DefId, bool)>,
    imports: &mut Vec<(DefId, Option<radix_lexer::Symbol>)>,
) {
    let mut scan = CallScan::new(active);
    scan.visit_block(body);
    calls.extend(scan.calls);
    imports.extend(scan.imports);
}

/// Per-body syntax walk carrying eligible-scope activity and locally recognized closure bodies.
struct CallScan {
    /// Whether calls at the current syntax position inherit device execution.
    active: bool,
    /// Direct path calls paired with their activity; duplicates are harmless to the outer worklist.
    calls: Vec<(DefId, bool)>,
    imports: Vec<(DefId, Option<radix_lexer::Symbol>)>,
    /// Closure bodies introduced by local initializers, including simple path aliases only.
    closures: FxHashMap<DefId, Box<HirExpression>>,
    /// Closure aliases already expanded in each activity state, bounding repeated/self expansion.
    visited_closures: FxHashSet<(DefId, bool)>,
}

impl CallScan {
    /// Start a body scan with inherited activity and no closure or call history.
    fn new(active: bool) -> Self {
        Self {
            active,
            calls: Vec::new(),
            imports: Vec::new(),
            closures: FxHashMap::default(),
            visited_closures: FxHashSet::default(),
        }
    }

    /// Expand a literal closure or recognized local alias at a possible invocation position.
    ///
    /// Unknown values do nothing. Alias bodies are cloned to let recursive visitation mutate the
    /// walk's maps; this does not resolve arbitrary assignments, parameters, or returned closures.
    fn invoke_closure(&mut self, expression: &HirExpression) {
        match &expression.kind {
            HirExpressionKind::Closure(_, _, _, body) => self.visit_expr(body),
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
    fn visit_local(&mut self, local: &HirLocal) {
        // This is intentionally not an assignment-sensitive closure environment. Only the
        // initializer shapes below supply bodies; the ordinary walk still visits other effects.
        if let Some(init) = &local.init {
            let body = match &init.kind {
                HirExpressionKind::Closure(_, _, _, body) => Some(body.clone()),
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
                if self.active
                    && let HirExpressionKind::Field(receiver, member) = &callee.kind
                    && let HirExpressionKind::Path(id) = receiver.kind
                {
                    self.imports.push((id, Some(*member)));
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
            HirExpressionKind::MethodCall(receiver, member, _, args, _) => {
                if self.active
                    && let HirExpressionKind::Path(id) = receiver.kind
                {
                    self.imports.push((id, Some(*member)));
                }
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
            HirExpressionKind::Closure(..) => {}
            _ => walk_expr(self, expr),
        }
    }
}

#[cfg(test)]
#[path = "helper_demand_test.rs"]
mod tests;
