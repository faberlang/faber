//! Breakable-block text frames and pass-through continue routing.
//!
//! Source emitters supply HIR blocks, a `CodeWriter`, and a body callback. This
//! module chooses braces or a one-shot loop for the selected syntax style and
//! returns whether the block is a breakable scope. It does not emit body semantics,
//! validate control flow, or typecheck the resulting target text. Failable callers
//! must place success/result glue after the wrapper, not before its exit.
//!
//! A `perge` in a plain `fac` targets the enclosing real loop. A synthetic wrapper
//! would capture a bare `continue`, so `PergeRoutes` assigns a flag/label index to
//! sites that must leave the wrapper and reissue the continue afterward. HIR IDs
//! must be unique within the emission session and blocks must not move while a
//! route is open: wrapper lookup uses their addresses, without dereferencing them.
//!
//! Effects are limited to caller-owned output, route bookkeeping through interior
//! mutability, and callback effects. Routes require explicit close; there is no
//! RAII cleanup or diagnostic channel. `hygiene::perge_route` provides spellings;
//! the emitter remains responsible for labels, flag declarations, and reissue code.

use crate::CodeWriter;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirStatement, HirStatementKind,
};
use std::cell::{Cell, RefCell};

/// Breakable-scope loop shape for each C-family backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakableLoopStyle {
    /// `loop` wrapper and lifetime-style labels; retain even an exit-free shell.
    Rust,
    /// `for` wrapper; use a bare block when no wrapper exit is detected.
    Go,
    /// `while (true)` wrapper; use a bare block when no wrapper exit is detected.
    TypeScript,
    /// `repeat`/`while true` wrapper, no semicolon on break, and inline plain blocks.
    Swift,
}

impl BreakableLoopStyle {
    /// Label prefix for a labeled wrapper loop (`'k0: loop {`, `k0: for {`).
    fn label_prefix(self, label: &str) -> String {
        match self {
            Self::Rust => format!("'{label}: "),
            _ => format!("{label}: "),
        }
    }

    /// Opening text only; a routed label is composed separately.
    fn header(self) -> &'static str {
        match self {
            Self::Rust => "loop {",
            Self::Go => "for {",
            Self::TypeScript => "while (true) {",
            Self::Swift => "repeat {",
        }
    }

    /// Closing text, including the condition required by Swift's repeat form.
    fn footer(self) -> &'static str {
        match self {
            Self::Swift => "} while true",
            _ => "}",
        }
    }

    /// Whether this backend drops the one-shot loop from a breakable block
    /// that cannot leave early (see [`block_may_exit_early`]).
    fn drops_dead_shell(self) -> bool {
        matches!(self, Self::TypeScript | Self::Go)
    }

    /// Swift statements carry no terminating `;`.
    fn break_stmt(self) -> &'static str {
        match self {
            Self::Swift => "break",
            _ => "break;",
        }
    }

    /// Close the loop. Swift needs `} while true` on its own line; the other
    /// targets close with a bare `}` glued to the caller's next text.
    fn write_footer(self, writer: &mut CodeWriter) {
        if self == Self::Swift {
            writer.writeln(self.footer());
        } else {
            writer.write(self.footer());
        }
    }
}

/// Whether the block carries a breakable *scope* marker.
///
/// A present non-scope marker, such as a lowered post-test loop, returns false;
/// mere presence of `HirBlock::breakable` is not sufficient.
#[must_use]
pub fn is_breakable(block: &HirBlock) -> bool {
    block
        .breakable
        .is_some_and(radix_hir::HirBreakableKind::is_scope)
}

/// Whether the block is exactly one top-level `rumpe` (fallthrough `break` would be unreachable).
#[must_use]
pub fn block_is_immediate_rumpe(block: &HirBlock) -> bool {
    block.statements.len() == 1
        && matches!(block.statements[0].kind, HirStatementKind::Break)
        && block.expr.is_none()
}

/// Whether the HIR visitor encounters any `rumpe` in the block subtree.
///
/// This is conservative: it also descends into nested loops and closures, and
/// does not prove that a found break targets this block or is reachable.
#[must_use]
pub fn block_contains_rumpe(block: &HirBlock) -> bool {
    struct RumpeFinder {
        found: bool,
    }

    impl HirVisitor for RumpeFinder {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::Break) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }

    let mut finder = RumpeFinder { found: false };
    finder.visit_block(block);
    finder.found
}

/// Whether a possible break or routed continue requires a wrapper exit path.
///
/// Combines the conservative [`block_contains_rumpe`] search with pass-through
/// sites. This is a syntax-based emission heuristic, not general control-flow
/// reachability; post-wrapper glue must remain available when it returns true.
#[must_use]
pub fn block_may_exit_early(block: &HirBlock) -> bool {
    block_contains_rumpe(block) || !passthrough_perge_sites(block).is_empty()
}

/// Body of a plain `fac` expression (with or without `cape`): a breakable
/// block, possibly wrapped as the effective body of a handled expression.
///
/// Recognizes a direct scope, a handled scope body, or a handled body with no
/// statements and one scope-block tail. Returns `None` for other shapes without
/// looking through arbitrary expression wrappers.
#[must_use]
pub fn fac_expr_body(expr: &HirExpression) -> Option<&HirBlock> {
    match &expr.kind {
        HirExpressionKind::Block(block) if is_breakable(block) => Some(block),
        HirExpressionKind::Handled { body, .. } => {
            if is_breakable(body) {
                return Some(body);
            }
            if body.statements.is_empty()
                && let Some(inner) = body.expr.as_deref()
                && let HirExpressionKind::Block(block) = &inner.kind
                && is_breakable(block)
            {
                return Some(block);
            }
            None
        }
        _ => None,
    }
}

/// Apply [`fac_expr_body`] to an expression statement, otherwise return `None`.
///
/// The returned body is borrowed from the original statement, not a clone.
#[must_use]
pub fn fac_statement_body(stmt: &HirStatement) -> Option<&HirBlock> {
    match &stmt.kind {
        HirStatementKind::Expr(expr) => fac_expr_body(expr),
        _ => None,
    }
}

/// Statements whose `perge` passes through this `fac` body to an enclosing loop.
///
/// Returns the ids of `perge` statements, plus nested `fac` statements that
/// re-issue a pass-through `perge` after their own wrapper. The search stops
/// at loops (they own their `perge`) and closures (`perge` never crosses one).
/// IDs are from the input HIR, in visitor order; an empty vector means no sites
/// were found. This assumes control-flow legality was established upstream.
#[must_use]
pub fn passthrough_perge_sites(body: &HirBlock) -> Vec<HirId> {
    perge_sites(&body.statements, body.expr.as_deref())
}

/// Whether a `fac … dum` body (the statements before its synthesized test,
/// see [`HirBlock::fac_dum_parts`]) has a `perge` that continues this loop,
/// directly or through nested `fac` blocks.
///
/// Such a body needs a loop shape whose `continue` evaluates the condition;
/// the C-family `loop { body; if !c { break } }` form would restart the body.
#[must_use]
pub fn fac_dum_body_has_perge(body: &[HirStatement]) -> bool {
    !perge_sites(body, None).is_empty()
}

/// Find routing sites without crossing a construct that owns its own continue.
///
/// Nested scope statements become reissue sites rather than exposing their
/// internal sites to the outer wrapper; their catch bodies still run outside
/// the nested wrapper and must remain in the outer search.
fn perge_sites(statements: &[HirStatement], tail: Option<&HirExpression>) -> Vec<HirId> {
    struct PergeSites {
        sites: Vec<HirId>,
    }

    impl HirVisitor for PergeSites {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if matches!(stmt.kind, HirStatementKind::Continue) {
                self.sites.push(stmt.id);
                return;
            }
            if let Some(inner) = fac_statement_body(stmt)
                && !passthrough_perge_sites(inner).is_empty()
            {
                // The nested `fac` routes its own body; its re-issue and its
                // `cape` arm run in this body.
                self.sites.push(stmt.id);
                if let HirStatementKind::Expr(expr) = &stmt.kind
                    && let HirExpressionKind::Handled { catch, .. } = &expr.kind
                {
                    self.visit_block(&catch.body);
                }
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Loop(_)
                    | HirExpressionKind::While(..)
                    | HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForFields { .. }
                    | HirExpressionKind::MapFields { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::Reduction { .. }
                    | HirExpressionKind::CarriedReduce { .. }
                    | HirExpressionKind::Scan { .. }
                    | HirExpressionKind::Route { .. }
                    | HirExpressionKind::Closure(..)
            ) {
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut finder = PergeSites { sites: Vec::new() };
    for stmt in statements {
        finder.visit_stmt(stmt);
    }
    if let Some(expr) = tail {
        finder.visit_expr(expr);
    }
    finder.sites
}

/// Per-emission routing state for `perge` through `fac` bodies.
///
/// [`PergeRoutes::open`] claims a `fac` statement with a pass-through
/// `perge` and returns its route index; the backend then emits the flag
/// declaration, the statement (its wrapper labeled via
/// [`PergeRoutes::wrapper`], each routed `perge` lowered as "set flag; break
/// wrapper"). It closes the route even if body emission returned an error,
/// then emits the reissue in the enclosing context. Closing before the reissue
/// ensures subsequent lookup observes the enclosing route, not this wrapper.
///
/// Default construction starts the shared route/condition-flag counter at zero.
/// Close nested routes before their parents. Keep HIR storage stable and use
/// IDs from only one coherent HIR namespace while routes are live.
#[derive(Debug, Default)]
pub struct PergeRoutes {
    next: Cell<u32>,
    sites: RefCell<FxHashMap<HirId, u32>>,
    wrappers: RefCell<FxHashMap<usize, u32>>,
    opened: RefCell<FxHashSet<HirId>>,
    owned: RefCell<FxHashMap<u32, OpenRoute>>,
}

/// What one open route claimed: the `fac` statement, its wrapper body key,
/// and its pass-through sites.
#[derive(Debug)]
struct OpenRoute {
    stmt_id: HirId,
    wrapper_key: usize,
    sites: Vec<HirId>,
}

impl PergeRoutes {
    /// Claim `stmt` when it is a `fac` statement whose body a `perge`
    /// passes through. Returns `None` for every other statement, and for a
    /// statement already open (the backend's re-entrant emission call).
    /// Successful calls register statement IDs and the body's address until
    /// [`Self::close`]; the numeric index is local to this routing instance.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if the shared `u32` index is exhausted.
    pub fn open(&self, stmt: &HirStatement) -> Option<u32> {
        if self.opened.borrow().contains(&stmt.id) {
            return None;
        }
        let body = fac_statement_body(stmt)?;
        let sites = passthrough_perge_sites(body);
        if sites.is_empty() {
            return None;
        }
        let route = self.next.get();
        self.next.set(route + 1);
        let key = std::ptr::from_ref(body) as usize;
        self.opened.borrow_mut().insert(stmt.id);
        self.wrappers.borrow_mut().insert(key, route);
        {
            let mut map = self.sites.borrow_mut();
            for site in &sites {
                map.insert(*site, route);
            }
        }
        self.owned.borrow_mut().insert(
            route,
            OpenRoute {
                stmt_id: stmt.id,
                wrapper_key: key,
                sites,
            },
        );
        Some(route)
    }

    /// Claim a fresh hygiene index for a `fac … dum` condition flag. It
    /// shares the route counter, so the flag name never collides with a
    /// route flag or label ([`crate::hygiene::perge_route`]). This only allocates
    /// an index; it does not register an open wrapper or emit a declaration.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if the shared `u32` index is exhausted.
    pub fn fac_dum_flag(&self) -> u32 {
        let index = self.next.get();
        self.next.set(index + 1);
        index
    }

    /// Release a route opened by [`PergeRoutes::open`], without reusing its index.
    ///
    /// Unknown or already-closed indices are ignored. Site entries are removed
    /// only if still owned by this route, so another route's mapping is not erased.
    pub fn close(&self, route: u32) {
        let Some(OpenRoute {
            stmt_id,
            wrapper_key: key,
            sites,
        }) = self.owned.borrow_mut().remove(&route)
        else {
            return;
        };
        self.opened.borrow_mut().remove(&stmt_id);
        self.wrappers.borrow_mut().remove(&key);
        let mut map = self.sites.borrow_mut();
        for site in sites {
            if map.get(&site) == Some(&route) {
                map.remove(&site);
            }
        }
    }

    /// Route for a `perge` (or a nested `fac` re-issue): `Some(route)` when
    /// it exits an open `fac` wrapper, `None` when a plain `continue` works.
    #[must_use]
    pub fn route(&self, stmt_id: HirId) -> Option<u32> {
        self.sites.borrow().get(&stmt_id).copied()
    }

    /// Look up the open wrapper route by the original block's address.
    ///
    /// Returns `None` when that address is not registered. A moved or cloned
    /// block is not the registered wrapper even if its contents match. Keep
    /// the original block at a stable address from `open` through `close`.
    #[must_use]
    pub fn wrapper(&self, block: &HirBlock) -> Option<u32> {
        self.wrappers
            .borrow()
            .get(&(std::ptr::from_ref(block) as usize))
            .copied()
    }
}

/// Whether the wrapper needs a synthetic fallthrough `break` after its body.
///
/// A sole top-level `rumpe` needs none. A possible early wrapper exit keeps the
/// fallthrough break; otherwise a top-level `redde` with a value suppresses it
/// so a handled closure does not gain dead return glue. Valueless returns and
/// nested returns are not recognized here. This is not a termination analysis.
#[must_use]
pub fn block_needs_fallthrough_break(block: &HirBlock) -> bool {
    if block_is_immediate_rumpe(block) {
        return false;
    }
    if block_may_exit_early(block) {
        return true;
    }
    if block
        .statements
        .iter()
        .any(|stmt| matches!(stmt.kind, HirStatementKind::Return(Some(_))))
    {
        return false;
    }
    true
}

/// Emit a breakable loop or plain block around `emit_inner`.
///
/// Returns `true` when a breakable scope was emitted (a loop, or on a backend
/// that drops the dead shell, the bare block standing in for it) so callers
/// can append success/return glue after it. Swift has no bare block expression, so
/// its plain blocks emit inline instead of becoming unused closures.
///
/// Calls `emit_inner` exactly once. Framed bodies get one extra indentation
/// level; inline Swift bodies do not. The callback should finish its statement
/// lines before the generated footer. This mutates only `writer` plus callback
/// effects and does not catch callback panics.
pub fn write_breakable_scope<F>(
    block: &HirBlock,
    writer: &mut CodeWriter,
    loop_style: BreakableLoopStyle,
    emit_inner: F,
) -> bool
where
    F: FnOnce(&mut CodeWriter),
{
    write_labeled_breakable_scope(block, writer, loop_style, None, emit_inner)
}

/// [`write_breakable_scope`] with an optional wrapper-loop label.
///
/// Callers normally supply a label only for a routed `fac` body (see
/// [`PergeRoutes::wrapper`]). `None` leaves the wrapper unlabeled; provided
/// labels must already be valid for the selected syntax. Labels are ignored
/// for plain blocks and dropped shells. Return and callback contracts match
/// [`write_breakable_scope`]; routing flags and reissue text are not emitted here.
pub fn write_labeled_breakable_scope<F>(
    block: &HirBlock,
    writer: &mut CodeWriter,
    loop_style: BreakableLoopStyle,
    label: Option<&str>,
    emit_inner: F,
) -> bool
where
    F: FnOnce(&mut CodeWriter),
{
    if is_breakable(block) {
        if loop_style.drops_dead_shell() && !block_may_exit_early(block) {
            // No `rumpe` and no routed `perge`: the loop would run once and
            // `break` at its end. Keep the braces (they scope the body's
            // locals) and the caller's after-the-scope glue; drop the loop.
            writer.writeln("{");
            writer.indented(emit_inner);
            writer.ensure_line_start();
            loop_style.write_footer(writer);
            return true;
        }
        if let Some(label) = label {
            writer.write(&loop_style.label_prefix(label));
        }
        writer.writeln(loop_style.header());
        writer.indented(emit_inner);
        if block_needs_fallthrough_break(block) {
            writer.writeln(loop_style.break_stmt());
        }
        loop_style.write_footer(writer);
        true
    } else if loop_style == BreakableLoopStyle::Swift {
        emit_inner(writer);
        false
    } else {
        writer.writeln("{");
        writer.indented(emit_inner);
        loop_style.write_footer(writer);
        false
    }
}

#[cfg(test)]
#[path = "breakable_test.rs"]
mod tests;
