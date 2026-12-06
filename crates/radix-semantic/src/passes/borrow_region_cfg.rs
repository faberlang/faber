//! HIR control-flow construction for borrow-region inference, independent of MIR lowering.
//!
//! `build_cfg` reads a resolved HIR module without changing it. Functions, methods, the optional
//! module entry, module/field initializers, closures, compile-time expressions, and lane bodies get
//! synthetic entry/exit pairs. Nested bodies get their own components rather than call edges;
//! their operands still sequence through the enclosing flow. `borrow_region.rs` adds captured-use
//! anchors and solves liveness over this graph. This adapter owns neither typechecking nor borrow
//! diagnostics, and it does not establish that every source path or expression is valid.
//!
//! Node IDs are append-only, dense indices local to the returned graph. Edges reference those
//! indices, and parallel entry/exit lists identify components in creation order, including empty
//! bodies. HIR IDs must be unique for the input tree, but one expression may label several graph
//! nodes; lookup deliberately selects the first. Synthetic nodes need not have a HIR identity. This
//! is not a MIR CFG: plain value expressions can share one location, and error edges intentionally
//! overapproximate transfer points, including transfers from nested-component nodes allocated
//! within a protected body. Component entry/exit pairs therefore describe construction boundaries,
//! not a guarantee that no edge crosses between them. Extending these edges can lengthen the
//! downstream backward may-live sets. Conditional value operands can also be sequenced
//! conservatively without a dedicated short-circuit branch.
//!
//! Invalid break/continue contexts and explicit unsupported cases return `CfgError` and discard the
//! graph. The builder performs no exhaustive grammar-coverage validation: control constructs and
//! traversed value operands must be maintained in the dedicated matches below. There are no emitted
//! diagnostics, shared-state mutations, file operations, or external tools; the semantic
//! coordinator maps failures through `borrow_region::fail_closed_diagnostic` before borrow checking
//! continues.

use handroll::FxHashMap;
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirId, HirItemKind, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use std::ops::Range;

/// Dense zero-based index of a node in one `HirCfg`, stable only for that graph's lifetime.
///
/// The public tuple field `.0` is the zero-based index into `nodes()`, not a HIR ID or portable
/// identity. Callers can construct arbitrary values; query methods do not validate their graph of
/// origin. Zero names the first node when present and is not a missing-node sentinel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CfgNodeId(pub usize);

/// The edge vocabulary retained for graph inspection and control-flow assertions.
///
/// Region solving treats every variant as a possible transfer; these labels do not independently
/// constrain propagation or prove that a branch or error is reachable at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CfgEdgeKind {
    /// Ordinary fall-through or expression sequencing.
    Next,
    /// True branch of a condition or loop header.
    BranchTrue,
    /// False branch of a condition or loop header.
    BranchFalse,
    /// Back-edge to the next loop test or header, including an empty-body cycle.
    LoopBack,
    /// Iterator exhaustion edge from its header to the loop join; explicit breaks use `Break`.
    LoopExit,
    /// Explicit `perge` transfer to the active loop's continue point: the
    /// condition for `dum` and `fac … dum`, the next iteration for `itera`.
    Continue,
    /// Explicit `rumpe` transfer to the innermost loop or breakable-block exit.
    Break,
    /// Transfer from a protected body to its error handler (a `cape` catch
    /// or the `⊥` default of `call ⊥ default`).
    ///
    /// The adapter does not classify individual failable operations. Edges from every allocated
    /// body node avoid shortening liveness merely because a possible error transfer was omitted.
    Error,
}

/// The kind of executable point represented by a graph node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CfgNodeKind {
    /// Synthetic component entry, with no associated HIR or definition ID.
    Entry,
    /// Synthetic normal-completion endpoint; return statements need not connect to it.
    Exit,
    /// Statement site, including bindings and explicit control transfers.
    Statement,
    /// Coalesced value-evaluation site; inner uses may share its location.
    Expression,
    /// Conditional dispatch, including loop tests and pattern dispatch.
    Condition,
    /// Repetition point for unconditional or source-driven loops.
    LoopHeader,
    /// Merge or break target after a branch, handled body, loop, or breakable block.
    Join,
}

/// Source context retained by a graph node, including nodes with no direct HIR counterpart.
///
/// IDs belong to the input HIR and its definition namespace. A location is diagnostic context, not
/// a unique graph key: a loop header and its join may carry the same expression identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfgLocation {
    /// Source statement/expression identity, or `None` for synthetic entry, exit, and scope joins.
    pub hir_id: Option<HirId>,
    /// Definition introduced at a local binding statement; `None` at other graph points.
    pub def_id: Option<DefId>,
    /// Source byte range of the construct, also retained on synthetic nodes for context.
    pub span: Span,
}

/// One graph point in deterministic builder insertion order, not necessarily execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfgNode {
    /// Dense index equal to this node's position in the owning graph's node slice.
    pub id: CfgNodeId,
    /// Control-flow role used to describe this point, independent of its source syntax.
    pub kind: CfgNodeKind,
    /// HIR and source context; synthetic nodes may lack both identity fields.
    pub location: CfgLocation,
}

/// One directed graph edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CfgEdge {
    /// Predecessor index in the owning graph.
    pub from: CfgNodeId,
    /// Successor index in the same graph; slice adjacency alone never implies this transfer.
    pub to: CfgNodeId,
    /// Transfer reason; the region solver traverses all kinds as possible control flow.
    pub kind: CfgEdgeKind,
}

/// Fail-closed CFG construction error.
///
/// Explicit failure cases prevent returning partial facts for an invalid transfer or an
/// unrepresentable post-test loop. Unmatched expression kinds otherwise use the value-expression
/// path; this error type does not itself guarantee exhaustive coverage of future HIR additions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfgError {
    /// A required control-flow fragment could not be represented.
    ///
    /// `construct` is a static description of the gap, not a source spelling or diagnostic code.
    /// `span` is the source byte range to blame. Currently used when a post-test loop lacks a test
    /// entry; additional unhandled value kinds do not automatically produce this error.
    UnsupportedShape { construct: &'static str, span: Span },
    /// An explicit transfer has no applicable active target in its current component.
    ///
    /// `transfer` is the static spelling `rumpe` or `perge`, not the reader-localized spelling.
    /// `span` is the transfer statement's source byte range. Despite the variant's name, a break
    /// can target a non-loop breakable scope, and a continue there can target an outer loop.
    TransferOutsideLoop { transfer: &'static str, span: Span },
}

impl std::fmt::Display for CfgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedShape { construct, .. } => {
                write!(
                    f,
                    "borrow-region CFG does not support HIR shape `{construct}`"
                )
            }
            Self::TransferOutsideLoop { transfer, .. } => {
                write!(f, "borrow-region CFG found `{transfer}` outside a loop")
            }
        }
    }
}

impl std::error::Error for CfgError {}

/// Borrow-analysis graph with independently built executable components and entry/exit pairs.
///
/// `Default` is an empty graph with no components. Successful construction gives every body a pair,
/// even when empty; synthetic exits represent normal completion, not a universal return sink.
/// Nodes and edges retain builder insertion order, which is not source order for post-test loops.
/// Components have no call edges; conservative handler ranges can include nested-component nodes.
#[derive(Debug, Clone, Default)]
pub struct HirCfg {
    /// Append-only node arena; each stored ID equals its vector index.
    nodes: Vec<CfgNode>,
    /// Explicit transfers, including duplicates and conservative handler edges.
    edges: Vec<CfgEdge>,
    /// Synthetic starts in component creation order, paired with `exits`.
    entries: Vec<CfgNodeId>,
    /// Synthetic normal endpoints, including unreachable ones, paired with `entries`.
    exits: Vec<CfgNodeId>,
    /// Allocation intervals for local storage scopes, independent of source spans.
    local_scopes: FxHashMap<DefId, Range<usize>>,
}

/// Short alias for callers that use the generic CFG vocabulary.
pub type Cfg = HirCfg;

impl HirCfg {
    /// Borrow nodes in dense index order; an empty module or default graph can have none.
    #[must_use]
    pub fn nodes(&self) -> &[CfgNode] {
        &self.nodes
    }

    /// Borrow edges in insertion order, retaining duplicate and conservative transfer edges.
    ///
    /// There is no implicit edge between consecutive nodes, nor a sorted adjacency index.
    #[must_use]
    pub fn edges(&self) -> &[CfgEdge] {
        &self.edges
    }

    /// Borrow component entries in creation order, paired by position with `exits()`.
    ///
    /// Nested components appear independently; this list does not imply calls from their parents.
    #[must_use]
    pub fn entries(&self) -> &[CfgNodeId] {
        &self.entries
    }

    /// Borrow synthetic component exits, paired by position with `entries()`; may be unreachable.
    #[must_use]
    pub fn exits(&self) -> &[CfgNodeId] {
        &self.exits
    }

    /// Find the first inserted node carrying `hir_id`, or `None` when no node carries it.
    ///
    /// Multiple nodes can share an expression ID; coalesced child expressions may have no node.
    /// Callers needing an ambient location must supply that fallback themselves.
    #[must_use]
    pub fn node_for_hir_id(&self, hir_id: HirId) -> Option<CfgNodeId> {
        self.nodes
            .iter()
            .find(|node| node.location.hir_id == Some(hir_id))
            .map(|node| node.id)
    }

    /// CFG nodes allocated inside the local's lexical storage scope.
    pub(super) fn local_scope(&self, local: DefId) -> Option<&Range<usize>> {
        self.local_scopes.get(&local)
    }

    /// Scan all edges for outgoing transfers in insertion order.
    ///
    /// An unused index yields an empty iterator. The caller must use this graph's node namespace;
    /// a numerically matching index from another graph cannot be distinguished.
    pub fn successors(&self, node: CfgNodeId) -> impl Iterator<Item = CfgEdge> + '_ {
        self.edges
            .iter()
            .copied()
            .filter(move |edge| edge.from == node)
    }

    /// Scan all edges for incoming transfers in insertion order, without deduplicating them.
    ///
    /// An unused index yields none rather than panicking. Supply IDs from this graph only.
    pub fn predecessors(&self, node: CfgNodeId) -> impl Iterator<Item = CfgEdge> + '_ {
        self.edges
            .iter()
            .copied()
            .filter(move |edge| edge.to == node)
    }

    /// Allocate the next dense graph index without requiring a source HIR identity.
    fn add_node(&mut self, kind: CfgNodeKind, location: CfgLocation) -> CfgNodeId {
        let id = CfgNodeId(self.nodes.len());
        self.nodes.push(CfgNode { id, kind, location });
        id
    }

    /// Append a transfer between builder-owned nodes; endpoints are trusted and not revalidated.
    /// Keeping duplicate edges is harmless to the set-based liveness worklist.
    fn add_edge(&mut self, from: CfgNodeId, to: CfgNodeId, kind: CfgEdgeKind) {
        self.edges.push(CfgEdge { from, to, kind });
    }
}

/// Build a borrow-analysis CFG for the executable bodies and initializers in `hir`.
///
/// The caller supplies resolved HIR with coherent, unique node identities; types are not consulted.
/// Traversal covers function/method bodies, struct field initializers, module constants, the
/// optional entry block, and nested separate-component bodies encountered within those roots.
/// Declarations without bodies add no components. Empty executable bodies still receive entry/exit
/// pairs.
///
/// The graph and its identities are owned by the result; the input is unchanged. This is a
/// conservative analysis adapter, not a replacement for MIR's execution-shaped lowering. Other
/// consumers must not infer interprocedural call edges or type correctness from successful return.
/// HIR spans provide diagnostic context but are not used to order nodes or validate source ranges.
/// `IncDec` targets are currently represented only by their statement node; nested executable
/// constructs inside such a target are not traversed by this builder. Region collection can detect
/// an unlocatable borrow in that position, but graph construction alone does not reject it.
///
/// # Errors
///
/// Returns `CfgError::TransferOutsideLoop` when a break or continue lacks a target in its
/// component, or `CfgError::UnsupportedShape` when the post-test loop adapter cannot find a test
/// entry. No partial graph or diagnostic is returned alongside the error.
pub fn build_cfg(hir: &HirModule) -> Result<HirCfg, CfgError> {
    let mut builder = Builder {
        cfg: HirCfg::default(),
        scopes: Vec::new(),
    };

    for item in &hir.items {
        match &item.kind {
            HirItemKind::Function(function) if !function.field_walk_template => {
                if let Some(body) = &function.body {
                    builder.add_block_component(body)?;
                }
            }
            HirItemKind::Struct(strukt) => {
                for field in &strukt.fields {
                    // A field initializer (a class `fixum` constant's
                    // `praefixum { … }` body is the statement-bearing case)
                    // evaluates in its own context like a module constant.
                    if let Some(init) = &field.init {
                        builder.add_expr_component(init)?;
                    }
                }
                for method in &strukt.methods {
                    if let Some(body) = &method.func.body {
                        builder.add_block_component(body)?;
                    }
                }
            }
            // A module constant's initializer (a `praefixum { … }` block is
            // the statement-bearing case) evaluates in its own compile-time
            // context; it becomes one more disconnected component so its
            // statements keep real locations.
            HirItemKind::Constant(constant) => builder.add_expr_component(&constant.value)?,
            _ => {}
        }
    }
    if let Some(entry) = &hir.entry {
        builder.add_block_component(entry)?;
    }

    Ok(builder.cfg)
}

/// Innermost break/continue targets, following the corresponding MIR control-flow shape.
///
/// Loops supply both targets. A breakable block supplies its own exit and copies the surrounding
/// continue point so `perge` still reaches the enclosing loop. A post-test loop temporarily leaves
/// `continue_to` absent while constructing its synthesized test, then installs the test entry.
#[derive(Clone, Copy)]
struct Scope {
    /// Target for `rumpe` in this scope, whether the scope is a loop or only breakable.
    break_to: CfgNodeId,
    /// Applicable loop continuation, or `None` when no such target has been established.
    continue_to: Option<CfgNodeId>,
}

/// Composable control-flow subgraph: an optional entry and the points still able to fall through.
///
/// `entry == None` represents an empty identity fragment. A present entry with no normal points
/// represents terminated flow. Builders can allocate unreachable nodes without attaching them here.
struct Fragment {
    /// First executable point, absent for an empty fragment.
    entry: Option<CfgNodeId>,
    /// Open normal exits to connect when sequencing; empty after explicit transfers.
    normal: Vec<CfgNodeId>,
}

impl Fragment {
    /// Identity for sequencing: no executable point and no termination of preceding flow.
    fn empty() -> Self {
        Self {
            entry: None,
            normal: Vec::new(),
        }
    }

    /// A single normal-completing point, not a control-flow terminator despite the helper name.
    fn terminal(entry: CfgNodeId) -> Self {
        Self {
            entry: Some(entry),
            normal: vec![entry],
        }
    }

    /// A fragment with a distinct first point and one normal-completion endpoint.
    fn terminal_with_entry(entry: CfgNodeId, exit: CfgNodeId) -> Self {
        Self {
            entry: Some(entry),
            normal: vec![exit],
        }
    }
}

/// Append-only graph construction with component-local transfer targets.
struct Builder {
    cfg: HirCfg,
    /// Active break/continue scopes; empty inside a fresh component (a
    /// function, closure or lane body owns no ambient loop), exactly as the
    /// resolver's scope chain stops at `ScopeKind::Function`.
    scopes: Vec<Scope>,
}

/// Associate pattern-bound storage with its match arm, including nested bindings.
struct PatternScopes<'a> {
    locals: &'a mut FxHashMap<DefId, Range<usize>>,
    scope: Range<usize>,
}

impl HirVisitor for PatternScopes<'_> {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.locals.insert(def_id, self.scope.clone());
    }
}

impl Builder {
    /// One disconnected component whose body is a block (a function, a
    /// method, the module entry).
    fn add_block_component(&mut self, block: &HirBlock) -> Result<(), CfgError> {
        self.isolated_component(block.span, |builder| builder.build_block(block))
    }

    /// One disconnected component whose body is a single expression (a
    /// closure body, compile-time expression, field initializer, or module constant initializer).
    fn add_expr_component(&mut self, body: &HirExpression) -> Result<(), CfgError> {
        let span = body.span;
        self.isolated_component(span, |builder| builder.build_expression(body))
    }

    /// Build a fresh entry/exit pair around `build`, wire the fragment in,
    /// and build with no ambient break/continue scopes. Restore the caller's scopes on either
    /// outcome; allocated nodes are not rolled back on error because the public builder discards
    /// the whole graph when construction fails.
    fn isolated_component(
        &mut self,
        span: Span,
        build: impl FnOnce(&mut Self) -> Result<Fragment, CfgError>,
    ) -> Result<(), CfgError> {
        let entry = self
            .cfg
            .add_node(CfgNodeKind::Entry, location(None, None, span));
        let exit = self
            .cfg
            .add_node(CfgNodeKind::Exit, location(None, None, span));
        self.cfg.entries.push(entry);
        self.cfg.exits.push(exit);

        // A component owns no ambient loop: transfers inside it must resolve
        // within it or fail closed, never silently borrow the caller's flow.
        let outer = std::mem::take(&mut self.scopes);
        let fragment = build(self);
        self.scopes = outer;

        let fragment = fragment?;
        if let Some(fragment_entry) = fragment.entry {
            self.cfg.add_edge(entry, fragment_entry, CfgEdgeKind::Next);
        } else {
            self.cfg.add_edge(entry, exit, CfgEdgeKind::Next);
        }
        for normal in fragment.normal {
            self.cfg.add_edge(normal, exit, CfgEdgeKind::Next);
        }
        Ok(())
    }

    /// Wrap breakable scopes in one shared fall-through/break join without intercepting continue.
    fn build_block(&mut self, block: &HirBlock) -> Result<Fragment, CfgError> {
        // A breakable block (`fac { … }`, the try body of `fac … cape`) is not a loop.
        // Body fall-through and every `rumpe` land on one after-join; `perge` passes through
        // to the enclosing loop. Both exits share the node, as in MIR lowering, so a `rumpe`
        // skips the rest of the body without entering a `cape` handler.
        if block
            .breakable
            .is_some_and(radix_hir::HirBreakableKind::is_scope)
        {
            let after = self
                .cfg
                .add_node(CfgNodeKind::Join, location(None, None, block.span));
            self.scopes.push(Scope {
                break_to: after,
                continue_to: self.scopes.last().and_then(|scope| scope.continue_to),
            });
            let fragment = self.build_block_inner(block);
            self.scopes.pop();
            let fragment = fragment?;
            self.connect_normals(&fragment, after, CfgEdgeKind::Next);
            return Ok(Fragment {
                entry: fragment.entry.or(Some(after)),
                normal: vec![after],
            });
        }
        self.build_block_inner(block)
    }

    /// Sequence statements and the optional tail; a preceding terminated fragment stays terminated.
    fn build_block_inner(&mut self, block: &HirBlock) -> Result<Fragment, CfgError> {
        let scope_start = self.cfg.nodes.len();
        let mut result = Fragment::empty();
        for statement in &block.statements {
            let next = self.build_statement(statement)?;
            self.sequence(&mut result, next);
        }
        if let Some(expr) = &block.expr {
            let next = self.build_expression(expr)?;
            self.sequence(&mut result, next);
        }
        self.record_local_scopes(&block.statements, scope_start);
        Ok(result)
    }

    fn record_local_scopes(&mut self, statements: &[HirStatement], start: usize) {
        let end = self.cfg.nodes.len();
        for statement in statements {
            if let HirStatementKind::Local(local) = &statement.kind {
                self.cfg.local_scopes.insert(local.def_id, start..end);
            }
        }
    }

    /// Preserve statement identities for borrow sites even when their values have separate nodes.
    /// Explicit returns have no normal endpoint; break/continue connect directly to the active
    /// scope. Normal endpoints allocated after a terminated initializer or expression can be
    /// unreachable; their existence does not prove that execution reaches the statement's end.
    fn build_statement(&mut self, statement: &HirStatement) -> Result<Fragment, CfgError> {
        match &statement.kind {
            HirStatementKind::Local(local) => {
                let binding = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), Some(local.def_id), statement.span),
                );
                let mut fragment = Fragment::empty();
                if let Some(init) = &local.init {
                    if is_control_expression(init) {
                        // The initializer decides control flow; build it into
                        // the flow before the binding's own node.
                        let next = self.build_expression(init)?;
                        self.sequence(&mut fragment, next);
                    } else {
                        // A plain initializer has no control flow of its own,
                        // but it may still host separate components (a
                        // reduction or closure value) whose statements need
                        // locations and whose operands run before the bind.
                        self.build_nested_components(init, &mut fragment)?;
                    }
                }
                self.connect_normals(&fragment, binding, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(binding);
                fragment.normal = vec![binding];
                Ok(fragment)
            }
            HirStatementKind::Expr(expr) => {
                let mut fragment = self.build_expression(expr)?;
                let statement_node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                self.connect_normals(&fragment, statement_node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(statement_node);
                fragment.normal = vec![statement_node];
                Ok(fragment)
            }
            HirStatementKind::Return(value) | HirStatementKind::ReturnThread(value) => {
                // The statement keeps its own node even with a value: a
                // borrow decision keyed at the `redde` site (a returned view)
                // needs a location, and the value's nodes alone would leave
                // none.
                let mut fragment = if let Some(value) = value {
                    self.build_expression(value)?
                } else {
                    Fragment::empty()
                };
                let node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                // A `redde` terminates the flow; there is no fall-through.
                fragment.normal = Vec::new();
                Ok(fragment)
            }
            HirStatementKind::ReduceNext(value) => {
                let mut fragment = self.build_expression(value)?;
                let node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = Vec::new();
                Ok(fragment)
            }
            HirStatementKind::ReduceStop | HirStatementKind::UnsupportedReduceStop => {
                let node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                let mut fragment = Fragment::empty();
                fragment.entry = Some(node);
                Ok(fragment)
            }
            HirStatementKind::Break => {
                let node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                let Some(scope) = self.scopes.last().copied() else {
                    return Err(CfgError::TransferOutsideLoop {
                        transfer: "rumpe",
                        span: statement.span,
                    });
                };
                self.cfg.add_edge(node, scope.break_to, CfgEdgeKind::Break);
                Ok(Fragment {
                    entry: Some(node),
                    normal: Vec::new(),
                })
            }
            HirStatementKind::Continue => {
                let node = self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                );
                let Some(continue_to) = self.scopes.last().and_then(|scope| scope.continue_to)
                else {
                    return Err(CfgError::TransferOutsideLoop {
                        transfer: "perge",
                        span: statement.span,
                    });
                };
                self.cfg.add_edge(node, continue_to, CfgEdgeKind::Continue);
                Ok(Fragment {
                    entry: Some(node),
                    normal: Vec::new(),
                })
            }
            HirStatementKind::Pass | HirStatementKind::IncDec(_) => {
                // IncDec's target is coalesced into this statement without recursively building
                // its value children. The event collector still walks that target and may refuse
                // a nested borrow whose binding therefore has no graph location.
                Ok(Fragment::terminal(self.cfg.add_node(
                    CfgNodeKind::Statement,
                    location(Some(statement.id), None, statement.span),
                )))
            }
            HirStatementKind::Guard(custodi) => self.build_custodi(statement, custodi),
        }
    }

    /// A guard section is a chain of early-exit clauses.  Each clause's
    /// condition falls to the next clause when false; a clause body that
    /// completes normally continues at the next clause's condition (mirroring
    /// the MIR lowering, which emits one `si` per clause), and the last
    /// fall-through lands on the section's join.
    fn build_custodi(
        &mut self,
        statement: &HirStatement,
        custodi: &radix_hir::HirGuard,
    ) -> Result<Fragment, CfgError> {
        let mut clauses = Vec::new();
        for clause in &custodi.clauses {
            // Each clause condition's operand chain runs ahead of its own
            // condition node, in clause order (see `build_si`).
            let mut cond_fragment = Fragment::empty();
            self.build_nested_components(&clause.cond, &mut cond_fragment)?;
            let condition = self.cfg.add_node(
                CfgNodeKind::Condition,
                location(Some(clause.cond.id), None, clause.cond.span),
            );
            self.connect_normals(&cond_fragment, condition, CfgEdgeKind::Next);
            let cond_entry = cond_fragment.entry.unwrap_or(condition);
            let body = self.build_block(&clause.body)?;
            clauses.push((condition, cond_entry, body));
        }
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(statement.id), None, statement.span),
        );
        for (index, (condition, _cond_entry, body)) in clauses.iter().enumerate() {
            let successor = clauses
                .get(index + 1)
                .map_or(join, |(_, next_entry, _)| *next_entry);
            self.cfg
                .add_edge(*condition, successor, CfgEdgeKind::BranchFalse);
            self.connect_branch(*condition, body, successor, CfgEdgeKind::BranchTrue);
            self.connect_normals(body, successor, CfgEdgeKind::Next);
        }
        let entry = clauses
            .first()
            .map_or(join, |(_, cond_entry, _)| *cond_entry);
        Ok(Fragment::terminal_with_entry(entry, join))
    }

    /// Select structural control-flow lowering or coalesce a plain value expression into one site.
    /// Deferred/lane bodies get independent components rather than invented call-site transfers.
    fn build_expression(&mut self, expression: &HirExpression) -> Result<Fragment, CfgError> {
        match &expression.kind {
            HirExpressionKind::Block(block) => self.build_block(block),
            HirExpressionKind::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => self.build_si(
                expression,
                cond,
                then_block,
                then_catch.as_deref(),
                else_block.as_ref(),
            ),
            HirExpressionKind::While(cond, body) => self.build_dum(expression, cond, body),
            HirExpressionKind::Loop(body) => self.build_loop(expression, body),
            HirExpressionKind::For {
                iter: source,
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            } => self.build_source_loop(
                expression,
                std::slice::from_ref(&**source),
                *guard_prelude_len,
                guard.as_ref().map(|g| &*g.cond),
                filter.as_deref(),
                body,
            ),
            HirExpressionKind::ForLockstep {
                sources: iterables,
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            } => self.build_source_loop(
                expression,
                iterables,
                *guard_prelude_len,
                guard.as_ref().map(|g| &*g.cond),
                filter.as_deref(),
                body,
            ),
            HirExpressionKind::ForRange {
                ranges: iterables,
                body,
                ..
            } => self.build_source_loop(expression, iterables, 0, None, None, body),
            HirExpressionKind::Match {
                scrutinees, arms, ..
            } => self.build_discerne(expression, scrutinees, arms),
            HirExpressionKind::PolicyDispatch { arms, .. } => {
                self.build_policy_dispatch(expression, arms)
            }
            HirExpressionKind::Handled { body, catch } => {
                self.build_handled(expression, body, catch)
            }
            HirExpressionKind::Trap(body) => self.build_trap(expression, body),
            HirExpressionKind::CallDefault { body, default, .. } => {
                self.build_call_default(expression, body, default)
            }
            // Closures execute later on call; `praefixum` executes at build time.
            // Both bodies are disconnected components with real locations and no
            // invented call-site edges.
            HirExpressionKind::Closure(_, _, _, body) | HirExpressionKind::Comptime(body) => {
                self.add_expr_component(body)?;
                Ok(self.leaf_fragment(expression))
            }
            // A reduction lane body is evaluated per element by the
            // operator; the operand, group, and identity expressions are the
            // only parts that run in the enclosing flow.
            HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                body: Some(body),
                identity,
                ..
            } => {
                let mut operands: Vec<Option<&HirExpression>> =
                    vec![Some(&**source), group.as_deref(), identity.as_deref()];
                operands.extend(lockstep.iter().map(|extra| Some(&extra.source)));
                let mut fragment = self.build_operand_chain(&operands)?;
                self.add_block_component(body)?;
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
            HirExpressionKind::Scan {
                source,
                group,
                body,
                ..
            } => {
                let operands = [Some(&**source), group.as_deref()];
                let mut fragment = self.build_operand_chain(&operands)?;
                self.add_block_component(body)?;
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
            HirExpressionKind::Sort {
                source,
                body: Some(body),
                ..
            } => {
                let operands = [Some(&**source)];
                let mut fragment = self.build_operand_chain(&operands)?;
                self.add_block_component(body)?;
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
            // A concrete field walk runs one checked step body per field after the
            // subject is evaluated. Each step is its own component; the walk never
            // contributes its authored body, which is re-emission data only.
            HirExpressionKind::ForFields { source, steps, .. } => {
                let operands = [Some(&**source)];
                let mut fragment = self.build_operand_chain(&operands)?;
                for step in steps {
                    self.add_block_component(&step.body)?;
                }
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
            // A concrete field map runs one checked step body per field after
            // the source is evaluated, with the same authored-body exclusion.
            HirExpressionKind::MapFields {
                source,
                additional,
                steps,
                ..
            } => {
                let operands: Vec<_> = std::iter::once(Some(&**source))
                    .chain(additional.iter().map(|(source, _, _)| Some(source)))
                    .collect();
                let mut fragment = self.build_operand_chain(&operands)?;
                for step in steps {
                    self.add_block_component(&step.body)?;
                }
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
            // The fallback treats the expression itself as one value-evaluation site;
            // control flow recognized in its value children is built separately below.
            // Inner uses without their own nodes key to the ambient location. A closure or
            // lane body nested in a call argument, conversion, or initializer still gets its
            // own component, with its operands evaluated before this value site. New kinds
            // with internal control flow need a dedicated arm rather than this fallback.
            _ => {
                let mut fragment = Fragment::empty();
                self.build_nested_components(expression, &mut fragment)?;
                let node = self.leaf_node(expression);
                self.connect_normals(&fragment, node, CfgEdgeKind::Next);
                fragment.entry.get_or_insert(node);
                fragment.normal = vec![node];
                Ok(fragment)
            }
        }
    }

    /// Walk a value expression and give every statement-bearing construct
    /// in it graph locations and, where appropriate, separate components: the expression itself
    /// when it is one (a local initializer may be a whole closure or reduction value), otherwise
    /// its value children in structural operand order. Plain value children recurse
    /// without nodes (their uses key to the ambient location); component
    /// constructs and nested control expressions are built through
    /// `build_expression` so their operand chains, bodies, conditions
    /// and site nodes all exist and sequence into `fragment` — folding a
    /// control expression here would leave its branches without locations.
    fn build_nested_components(
        &mut self,
        expression: &HirExpression,
        fragment: &mut Fragment,
    ) -> Result<(), CfgError> {
        if is_separate_component(&expression.kind) || is_control_expression(expression) {
            let next = self.build_expression(expression)?;
            self.sequence(fragment, next);
            return Ok(());
        }
        for child in value_children(&expression.kind) {
            if is_separate_component(&child.kind) || is_control_expression(child) {
                let next = self.build_expression(child)?;
                self.sequence(fragment, next);
            } else {
                self.build_nested_components(child, fragment)?;
            }
        }
        Ok(())
    }

    /// Build both branch alternatives and route protected then-arm nodes into the optional catch.
    /// Condition operand nodes are constructed before the protected allocation interval.
    fn build_si(
        &mut self,
        expression: &HirExpression,
        cond: &HirExpression,
        then_block: &HirBlock,
        then_catch: Option<&HirCatch>,
        else_block: Option<&HirBlock>,
    ) -> Result<Fragment, CfgError> {
        // The condition's own operand chain (a closure or nested control
        // expression written inside it) evaluates before the branch, so it
        // sequences into the flow ahead of the condition node instead of
        // silently keying its uses to the ambient location.
        let mut cond_fragment = Fragment::empty();
        self.build_nested_components(cond, &mut cond_fragment)?;
        let condition = self.cfg.add_node(
            CfgNodeKind::Condition,
            location(Some(cond.id), None, cond.span),
        );
        self.connect_normals(&cond_fragment, condition, CfgEdgeKind::Next);
        let cond_entry = cond_fragment.entry.unwrap_or(condition);
        let then_watermark = self.cfg.nodes.len();
        let then_fragment = self.build_block(then_block)?;
        let then_end = self.cfg.nodes.len();
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        if let Some(catch) = then_catch {
            // `si cond { … } cape e { … } [secus { … }]`: errors inside the
            // then-arm transfer to the catch from any point; the false edge
            // runs the else arm when present (leaving the handled region —
            // it never enters the catch) and otherwise skips straight to the
            // join. The catch interval below covers the then arm, not the condition operands.
            self.connect_branch(condition, &then_fragment, join, CfgEdgeKind::BranchTrue);
            self.connect_normals(&then_fragment, join, CfgEdgeKind::Next);
            let catch_fragment = self.build_catch(catch)?;
            self.connect_error_edges(
                then_watermark,
                then_end,
                catch_fragment.entry.unwrap_or(join),
            );
            self.connect_normals(&catch_fragment, join, CfgEdgeKind::Next);
            let else_fragment = if let Some(else_block) = else_block {
                self.build_block(else_block)?
            } else {
                Fragment::empty()
            };
            self.connect_branch(condition, &else_fragment, join, CfgEdgeKind::BranchFalse);
            self.connect_normals(&else_fragment, join, CfgEdgeKind::Next);
            return Ok(Fragment::terminal_with_entry(cond_entry, join));
        }
        let else_fragment = if let Some(else_block) = else_block {
            self.build_block(else_block)?
        } else {
            Fragment::empty()
        };
        self.connect_branch(condition, &then_fragment, join, CfgEdgeKind::BranchTrue);
        self.connect_branch(condition, &else_fragment, join, CfgEdgeKind::BranchFalse);
        self.connect_normals(&then_fragment, join, CfgEdgeKind::Next);
        self.connect_normals(&else_fragment, join, CfgEdgeKind::Next);
        Ok(Fragment::terminal_with_entry(cond_entry, join))
    }

    /// Keep condition operands on the repeated cycle, including explicit continue edges.
    fn build_dum(
        &mut self,
        expression: &HirExpression,
        cond: &HirExpression,
        body: &HirBlock,
    ) -> Result<Fragment, CfgError> {
        // The condition re-evaluates every iteration, so its operand chain
        // (a closure or nested control expression written inside it) sits on
        // the loop cycle: entry and every back edge re-enter it before the
        // header. Keeping the chain off the cycle would shorten anchored
        // regions below their true liveness across the body.
        let mut cond_fragment = Fragment::empty();
        self.build_nested_components(cond, &mut cond_fragment)?;
        let header = self.cfg.add_node(
            CfgNodeKind::Condition,
            location(Some(cond.id), None, cond.span),
        );
        let exit = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        let cond_entry = cond_fragment.entry.unwrap_or(header);
        self.connect_normals(&cond_fragment, header, CfgEdgeKind::Next);
        self.scopes.push(Scope {
            break_to: exit,
            continue_to: Some(cond_entry),
        });
        let body_fragment = self.build_block(body);
        self.scopes.pop();
        let body_fragment = body_fragment?;
        if let Some(body_entry) = body_fragment.entry {
            self.cfg
                .add_edge(header, body_entry, CfgEdgeKind::BranchTrue);
        } else {
            self.cfg.add_edge(header, cond_entry, CfgEdgeKind::LoopBack);
        }
        self.cfg.add_edge(header, exit, CfgEdgeKind::BranchFalse);
        self.connect_normals(&body_fragment, cond_entry, CfgEdgeKind::LoopBack);
        Ok(Fragment::terminal_with_entry(cond_entry, exit))
    }

    /// Build an unconditional cycle, or recognize the lowered post-test-loop body shape.
    /// The exit is an explicit break target, not an exhaustion edge from the header.
    fn build_loop(
        &mut self,
        expression: &HirExpression,
        body: &HirBlock,
    ) -> Result<Fragment, CfgError> {
        let header = self.cfg.add_node(
            CfgNodeKind::LoopHeader,
            location(Some(expression.id), None, expression.span),
        );
        let exit = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        if let Some((statements, test, _)) = body.fac_dum_parts() {
            return self.build_fac_dum(header, exit, statements, test);
        }
        self.scopes.push(Scope {
            break_to: exit,
            continue_to: Some(header),
        });
        let body_fragment = self.build_block(body);
        self.scopes.pop();
        let body_fragment = body_fragment?;
        if let Some(body_entry) = body_fragment.entry {
            self.cfg.add_edge(header, body_entry, CfgEdgeKind::Next);
        } else {
            self.cfg.add_edge(header, header, CfgEdgeKind::LoopBack);
        }
        if body_fragment.normal.is_empty() {
            self.cfg.add_edge(header, header, CfgEdgeKind::LoopBack);
        } else {
            self.connect_normals(&body_fragment, header, CfgEdgeKind::LoopBack);
        }
        Ok(Fragment::terminal_with_entry(header, exit))
    }

    /// The shared shape of `itera`, `itera ex`, and `itera in …` loops:
    /// operand expressions run first in the enclosing flow, then a loop
    /// header whose body cycles back and whose exit is the loop value.
    fn build_source_loop(
        &mut self,
        expression: &HirExpression,
        sources: &[HirExpression],
        guard_prelude_len: usize,
        guard_cond: Option<&HirExpression>,
        filter: Option<&HirExpression>,
        body: &HirBlock,
    ) -> Result<Fragment, CfgError> {
        let mut source_fragment = Fragment::empty();
        for source in sources {
            let next = self.build_expression(source)?;
            self.sequence(&mut source_fragment, next);
        }
        let header = self.cfg.add_node(
            CfgNodeKind::LoopHeader,
            location(Some(expression.id), None, expression.span),
        );
        let exit = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        self.scopes.push(Scope {
            break_to: exit,
            continue_to: Some(header),
        });
        let body_start = self.cfg.nodes.len();
        let body_fragment = if guard_cond.is_none() && filter.is_none() {
            self.build_block(body)
        } else {
            let prelude_end = guard_prelude_len.min(body.statements.len());
            let mut combined = Fragment::empty();
            let mut ok = Ok(());
            for stmt in &body.statements[..prelude_end] {
                match self.build_statement(stmt) {
                    Ok(next) => self.sequence(&mut combined, next),
                    Err(err) => {
                        ok = Err(err);
                        break;
                    }
                }
            }
            if ok.is_ok()
                && let Some(guard_expr) = guard_cond
            {
                match self.build_expression(guard_expr) {
                    Ok(guard_frag) => {
                        self.sequence(&mut combined, guard_frag);
                        // When the termination guard fires (`while` false or `until` true),
                        // control exits the loop directly.
                        self.connect_normals(&combined, exit, CfgEdgeKind::LoopExit);
                    }
                    Err(err) => ok = Err(err),
                }
            }
            if ok.is_ok()
                && let Some(filter_expr) = filter
            {
                match self.build_expression(filter_expr) {
                    Ok(filter_frag) => {
                        self.sequence(&mut combined, filter_frag);
                        // When `filter` is false, control skips to the next iteration.
                        self.connect_normals(&combined, header, CfgEdgeKind::LoopBack);
                    }
                    Err(err) => ok = Err(err),
                }
            }
            if ok.is_ok() {
                for stmt in &body.statements[prelude_end..] {
                    match self.build_statement(stmt) {
                        Ok(next) => self.sequence(&mut combined, next),
                        Err(err) => {
                            ok = Err(err);
                            break;
                        }
                    }
                }
            }
            if ok.is_ok()
                && let Some(tail) = &body.expr
            {
                match self.build_expression(tail) {
                    Ok(next) => self.sequence(&mut combined, next),
                    Err(err) => ok = Err(err),
                }
            }
            self.record_local_scopes(&body.statements, body_start);
            ok.map(|()| combined)
        };
        self.scopes.pop();
        let body_fragment = body_fragment?;
        let body_scope = body_start..self.cfg.nodes.len();
        match &expression.kind {
            HirExpressionKind::For { binding, .. } => {
                self.cfg.local_scopes.insert(*binding, body_scope);
            }
            HirExpressionKind::ForLockstep { bindings, .. } => {
                for (binding, _) in bindings {
                    self.cfg.local_scopes.insert(*binding, body_scope.clone());
                }
            }
            _ => {}
        }
        self.connect_normals(&source_fragment, header, CfgEdgeKind::Next);
        if let Some(body_entry) = body_fragment.entry {
            self.cfg
                .add_edge(header, body_entry, CfgEdgeKind::BranchTrue);
        } else {
            self.cfg.add_edge(header, header, CfgEdgeKind::LoopBack);
        }
        self.cfg.add_edge(header, exit, CfgEdgeKind::LoopExit);
        self.connect_normals(&body_fragment, header, CfgEdgeKind::LoopBack);
        Ok(Fragment::terminal_with_entry(
            source_fragment.entry.unwrap_or(header),
            exit,
        ))
    }

    /// A `discerne` evaluates its scrutinees in order, then dispatches to one
    /// arm.  Every arm is reachable from the dispatch (each arm may run), the
    /// no-arm fall-through goes to the join, and each arm's normal completion
    /// joins the expression value.
    fn build_discerne(
        &mut self,
        expression: &HirExpression,
        scrutinees: &[HirExpression],
        arms: &[radix_hir::HirMatchArm],
    ) -> Result<Fragment, CfgError> {
        let mut scrutinee_fragment = Fragment::empty();
        for scrutinee in scrutinees {
            let next = self.build_expression(scrutinee)?;
            self.sequence(&mut scrutinee_fragment, next);
        }
        let dispatch = self.cfg.add_node(
            CfgNodeKind::Condition,
            location(Some(expression.id), None, expression.span),
        );
        self.connect_normals(&scrutinee_fragment, dispatch, CfgEdgeKind::Next);
        let mut arm_fragments = Vec::with_capacity(arms.len());
        for arm in arms {
            let start = self.cfg.nodes.len();
            arm_fragments.push(self.build_expression(&arm.body)?);
            let mut scopes = PatternScopes {
                scope: start..self.cfg.nodes.len(),
                locals: &mut self.cfg.local_scopes,
            };
            for pattern in &arm.patterns {
                scopes.visit_pattern(pattern);
            }
        }
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        self.cfg.add_edge(dispatch, join, CfgEdgeKind::BranchFalse);
        for fragment in &arm_fragments {
            self.connect_branch(dispatch, fragment, join, CfgEdgeKind::BranchTrue);
            self.connect_normals(fragment, join, CfgEdgeKind::Next);
        }
        Ok(Fragment::terminal_with_entry(
            scrutinee_fragment.entry.unwrap_or(dispatch),
            join,
        ))
    }

    /// Compile-time `discerne P` dispatch: each arm branches independently from the dispatch
    /// point and rejoins at the expression value.
    fn build_policy_dispatch(
        &mut self,
        expression: &HirExpression,
        arms: &[radix_hir::HirPolicyDispatchArm],
    ) -> Result<Fragment, CfgError> {
        let dispatch = self.cfg.add_node(
            CfgNodeKind::Condition,
            location(Some(expression.id), None, expression.span),
        );
        let mut arm_fragments = Vec::with_capacity(arms.len());
        for arm in arms {
            arm_fragments.push(self.build_expression(&arm.body)?);
        }
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        self.cfg.add_edge(dispatch, join, CfgEdgeKind::BranchFalse);
        for fragment in &arm_fragments {
            self.connect_branch(dispatch, fragment, join, CfgEdgeKind::BranchTrue);
            self.connect_normals(fragment, join, CfgEdgeKind::Next);
        }
        Ok(Fragment::terminal_with_entry(dispatch, join))
    }

    /// A `cape`-handled body: the body runs; any allocated point inside it may conservatively
    /// transfer to the catch, without checking whether that point is failable. Both the body's
    /// normal completion and the catch's completion join at the expression value.
    fn build_handled(
        &mut self,
        expression: &HirExpression,
        body: &HirBlock,
        catch: &HirCatch,
    ) -> Result<Fragment, CfgError> {
        let watermark = self.cfg.nodes.len();
        let body_fragment = self.build_block(body)?;
        let body_end = self.cfg.nodes.len();
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        let catch_fragment = self.build_catch(catch)?;
        self.connect_error_edges(watermark, body_end, catch_fragment.entry.unwrap_or(join));
        self.connect_normals(&body_fragment, join, CfgEdgeKind::Next);
        self.connect_normals(&catch_fragment, join, CfgEdgeKind::Next);
        Ok(Fragment::terminal_with_entry(
            body_fragment.entry.unwrap_or(join),
            join,
        ))
    }

    fn build_catch(&mut self, catch: &HirCatch) -> Result<Fragment, CfgError> {
        let start = self.cfg.nodes.len();
        let fragment = self.build_block(&catch.body)?;
        self.cfg
            .local_scopes
            .insert(catch.binding_def_id, start..self.cfg.nodes.len());
        Ok(fragment)
    }

    /// Model a `capta` capture boundary as its sequential body followed by one value join.
    ///
    /// Unlike catch/default forms, this construct has no separate handler expression to visit.
    /// Internal failure-to-join paths are not represented by additional error edges here.
    fn build_trap(
        &mut self,
        expression: &HirExpression,
        body: &HirBlock,
    ) -> Result<Fragment, CfgError> {
        let body_fragment = self.build_block(body)?;
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        self.connect_normals(&body_fragment, join, CfgEdgeKind::Next);
        Ok(Fragment::terminal_with_entry(
            body_fragment.entry.unwrap_or(join),
            join,
        ))
    }

    /// Model `call ⊥ default` with the default on error edges rather than the normal body path.
    /// Every allocated body node gets such an edge, whether or not it can fail, to avoid dropping
    /// possible handler liveness. Normal body completion bypasses the default and reaches the join.
    fn build_call_default(
        &mut self,
        expression: &HirExpression,
        body: &HirBlock,
        default: &HirExpression,
    ) -> Result<Fragment, CfgError> {
        let watermark = self.cfg.nodes.len();
        let body_fragment = self.build_block(body)?;
        let body_end = self.cfg.nodes.len();
        let default_fragment = self.build_expression(default)?;
        let join = self.cfg.add_node(
            CfgNodeKind::Join,
            location(Some(expression.id), None, expression.span),
        );
        self.connect_error_edges(watermark, body_end, default_fragment.entry.unwrap_or(join));
        self.connect_normals(&body_fragment, join, CfgEdgeKind::Next);
        self.connect_normals(&default_fragment, join, CfgEdgeKind::Next);
        Ok(Fragment::terminal_with_entry(
            body_fragment.entry.unwrap_or(join),
            join,
        ))
    }

    /// Sequence the non-`None` operand expressions of a lane operator.
    fn build_operand_chain(
        &mut self,
        operands: &[Option<&HirExpression>],
    ) -> Result<Fragment, CfgError> {
        let mut fragment = Fragment::empty();
        for operand in operands.iter().flatten() {
            let next = self.build_expression(operand)?;
            self.sequence(&mut fragment, next);
        }
        Ok(fragment)
    }

    /// `perge` lands at the end of a `fac … dum` body, so the
    /// synthesized `si non c { rumpe }` test runs next. The test is built
    /// first so a user `perge` in the body can name its entry; body
    /// fallthrough and every `perge` edge into the test; the test's own
    /// `rumpe` leaves the loop and its fallthrough returns to the header.
    /// Mirrors MIR `lower_loop_expr`.
    fn build_fac_dum(
        &mut self,
        header: CfgNodeId,
        exit: CfgNodeId,
        statements: &[HirStatement],
        test: &HirStatement,
    ) -> Result<Fragment, CfgError> {
        self.scopes.push(Scope {
            break_to: exit,
            continue_to: None,
        });
        let built = self.build_fac_dum_inner(header, exit, statements, test);
        self.scopes.pop();
        built
    }

    /// Install the test entry as continue target before constructing the user body.
    fn build_fac_dum_inner(
        &mut self,
        header: CfgNodeId,
        exit: CfgNodeId,
        statements: &[HirStatement],
        test: &HirStatement,
    ) -> Result<Fragment, CfgError> {
        let scope_start = self.cfg.nodes.len();
        let test_fragment = self.build_statement(test)?;
        let test_entry = test_fragment.entry.ok_or(CfgError::UnsupportedShape {
            construct: "fac dum test without a condition entry",
            span: test.span,
        })?;
        // With the test's entry known, a `perge` in the body names it.
        if let Some(scope) = self.scopes.last_mut() {
            scope.continue_to = Some(test_entry);
        }
        let mut body_fragment = Fragment::empty();
        for statement in statements {
            let next = self.build_statement(statement)?;
            self.sequence(&mut body_fragment, next);
        }
        self.record_local_scopes(statements, scope_start);
        let body_entry = body_fragment.entry.unwrap_or(test_entry);
        self.cfg.add_edge(header, body_entry, CfgEdgeKind::Next);
        self.connect_normals(&body_fragment, test_entry, CfgEdgeKind::Next);
        self.connect_normals(&test_fragment, header, CfgEdgeKind::LoopBack);
        Ok(Fragment::terminal_with_entry(header, exit))
    }

    /// Give a coalesced value expression a source-keyed location in the current component.
    fn leaf_node(&mut self, expression: &HirExpression) -> CfgNodeId {
        self.cfg.add_node(
            CfgNodeKind::Expression,
            location(Some(expression.id), None, expression.span),
        )
    }

    /// Treat the value site as normal-completing for sequencing, with no extra transfer edges.
    fn leaf_fragment(&mut self, expression: &HirExpression) -> Fragment {
        Fragment::terminal(self.leaf_node(expression))
    }

    /// Conservatively attach handler transfers to every node allocated in `start..end`.
    /// This allocation interval is used instead of testing each node for a failable operation.
    /// It includes nested-component nodes allocated with the body; there is no component filter.
    /// Callers capture `end` before constructing the handler so these edges cannot accidentally
    /// protect the handler itself or a subsequently allocated else/default branch.
    fn connect_error_edges(&mut self, start: usize, end: usize, handler: CfgNodeId) {
        for index in start..end {
            self.cfg
                .add_edge(CfgNodeId(index), handler, CfgEdgeKind::Error);
        }
    }

    /// Compose fragments through normal exits, keeping empty fragments as identities.
    /// A terminated prefix admits no later normal flow even if the later nodes were already built.
    fn sequence(&mut self, previous: &mut Fragment, next: Fragment) {
        if previous.entry.is_none() {
            *previous = next;
            return;
        }
        if previous.normal.is_empty() {
            return;
        }
        // An empty fragment (an empty block) has no node to enter and
        // nothing to fall out of; it is the identity, not a terminator.
        let Some(next_entry) = next.entry else {
            return;
        };
        self.connect_normals(previous, next_entry, CfgEdgeKind::Next);
        previous.normal = next.normal;
    }

    /// Attach only open normal exits; explicit transfer nodes have none to reconnect.
    fn connect_normals(&mut self, fragment: &Fragment, target: CfgNodeId, kind: CfgEdgeKind) {
        for from in &fragment.normal {
            self.cfg.add_edge(*from, target, kind);
        }
    }

    /// Connect a branch to its fragment, or to `empty_target` when the
    /// fragment has no node (an empty block or expression). Empty branches
    /// still represent reachable control flow and must not disappear.
    fn connect_branch(
        &mut self,
        from: CfgNodeId,
        fragment: &Fragment,
        empty_target: CfgNodeId,
        kind: CfgEdgeKind,
    ) {
        self.cfg
            .add_edge(from, fragment.entry.unwrap_or(empty_target), kind);
    }
}

/// Whether an expression kind has a body built as its own CFG component, with operand expressions
/// in the enclosing flow. Handler-range edges can still leave the separate body conservatively.
/// Keep this classification in step with `build_expression` and the region collector's
/// `separate_component`; disagreement can leave nested borrows unlocated or omit capture anchors.
fn is_separate_component(kind: &HirExpressionKind) -> bool {
    matches!(
        kind,
        HirExpressionKind::Closure(..)
            | HirExpressionKind::Comptime(_)
            | HirExpressionKind::Reduction { body: Some(_), .. }
            | HirExpressionKind::Scan { .. }
            | HirExpressionKind::Sort { body: Some(_), .. }
    )
}

/// The direct value-position children of a value expression, in structural operand order.
///
/// This list drives discovery of nested control flow and separate components; it is not a complete
/// execution model. Both binary operands and optional-suffix payloads can be visited without a
/// short-circuit branch, conservatively keeping their nested uses in the graph. Component kinds
/// with bodies are intercepted before this helper; body-less reductions and sorts expose their
/// operands here. A kind not matched below has no traversed value children, so new HIR operand
/// shapes must be added explicitly rather than relying on the generic HIR visitor.
pub(super) fn value_children(kind: &HirExpressionKind) -> Vec<&HirExpression> {
    use HirExpressionKind as K;
    let mut children: Vec<&HirExpression> = Vec::new();

    match kind {
        K::Binary(_, left, right)
        | K::Assign(left, right)
        | K::CopyInto {
            target: left,
            value: right,
        }
        | K::SinkInto {
            sink: left,
            item: right,
        }
        | K::CarriedReduce {
            init: left,
            nest: right,
            ..
        } => {
            children.extend([left.as_ref(), right.as_ref()]);
        }
        K::Unary(_, child) | K::Field(child, _) | K::Marked { expr: child, .. } => {
            children.push(child);
        }
        K::Call(callee, _, args, _) | K::MethodCall(callee, _, _, args, _) => {
            children.push(callee);
            children.extend(args.iter().map(|arg| &arg.expr));
        }
        K::Gradient {
            call,
            selected_arguments,
        } => {
            children.push(call);
            children.extend(selected_arguments.iter());
        }
        K::Index(object, index) => children.extend([object.as_ref(), index.as_ref()]),
        K::OptionalChain(object, kind) => {
            children.push(object);
            optional_payload(kind, &mut children);
        }
        K::NonNull(object, kind) => {
            children.push(object);
            non_null_payload(kind, &mut children);
        }
        K::Range {
            start, end, step, ..
        } => {
            children.extend([start.as_ref(), end.as_ref()]);
            if let Some(step) = step {
                children.push(step);
            }
        }
        K::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            children.extend([target.as_ref(), source.as_ref()]);
            if let Some(recovery) = recovery {
                children.push(recovery);
            }
        }
        K::Array(elements) => {
            for element in elements {
                match element {
                    radix_hir::HirArrayElement::Expr(expr)
                    | radix_hir::HirArrayElement::Spread(expr) => children.push(expr),
                    radix_hir::HirArrayElement::Infer(_) => {}
                }
            }
        }
        K::Struct(_, fields) => children.extend(fields.iter().map(|(_, value)| value)),
        K::Tuple(elements, _) => children.extend(elements.iter()),
        K::Output(_, args) => children.extend(args.iter()),
        K::FormatCall(_, parts) => children.extend(parts.iter()),
        K::Assert(condition, message)
        | K::Conversion {
            source: condition,
            recovery: message,
            ..
        } => {
            children.push(condition);
            if let Some(message) = message {
                children.push(message);
            }
        }
        K::Panic(value)
        | K::Throw(value)
        | K::LegacySuspend(value)
        | K::ReturnAwait(value)
        | K::Await(value)
        | K::Yield(value)
        | K::Format { value, .. } => children.push(value),
        K::Ascribe {
            source, entries, ..
        } => {
            children.push(source);
            if let Some(entries) = entries {
                children.extend(entries.iter().filter_map(|field| field.value.as_ref()));
            }
        }
        K::Widen { operand, .. } | K::TypeCheck { expr: operand, .. } => children.push(operand),
        K::Route {
            opener: Some(opener),
            ..
        } => children.push(opener),
        K::Ref(_, object) | K::Deref(object) => children.push(object),
        K::Reduction {
            source,
            lockstep,
            group,
            identity,
            body: None,
            ..
        } => {
            children.push(source);
            children.extend(lockstep.iter().map(|extra| &extra.source));
            if let Some(group) = group {
                children.push(group);
            }
            if let Some(identity) = identity {
                children.push(identity);
            }
        }
        K::Sort {
            source, body: None, ..
        } => children.push(source),
        _ => {}
    }
    children
}

/// The value-position payload of a null-safe suffix: its index operand or call arguments belong
/// to the enclosing component, not a separate deferred body. Nested control expressions and
/// components must therefore reach the builder even though this adapter does not branch on null.
fn optional_payload<'a>(
    kind: &'a radix_hir::HirOptionalChainKind,
    children: &mut Vec<&'a HirExpression>,
) {
    match kind {
        radix_hir::HirOptionalChainKind::Member(_) => {}
        radix_hir::HirOptionalChainKind::Index(index) => children.push(index),
        radix_hir::HirOptionalChainKind::Call(args) => {
            children.extend(args.iter().map(|arg| &arg.expr));
        }
    }
}

/// The value-position payload of a non-null suffix, same rule as
/// `optional_payload`.
fn non_null_payload<'a>(
    kind: &'a radix_hir::HirNonNullKind,
    children: &mut Vec<&'a HirExpression>,
) {
    match kind {
        radix_hir::HirNonNullKind::Value | radix_hir::HirNonNullKind::Member(_) => {}
        radix_hir::HirNonNullKind::Index(index) => children.push(index),
        radix_hir::HirNonNullKind::Call(args) => {
            children.extend(args.iter().map(|arg| &arg.expr));
        }
    }
}

/// Whether an initializer needs structural control-flow construction before its binding node.
///
/// Other value expressions still pass through nested-component discovery; false does not mean the
/// entire subtree has no executable statements. Keep this aligned with the structural builder arms.
fn is_control_expression(expression: &HirExpression) -> bool {
    matches!(
        expression.kind,
        HirExpressionKind::Block(_)
            | HirExpressionKind::If { .. }
            | HirExpressionKind::While(_, _)
            | HirExpressionKind::Loop(_)
            | HirExpressionKind::For { .. }
            | HirExpressionKind::ForLockstep { .. }
            | HirExpressionKind::ForFields { .. }
            | HirExpressionKind::MapFields { .. }
            | HirExpressionKind::ForRange { .. }
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::PolicyDispatch { .. }
            | HirExpressionKind::Handled { .. }
            | HirExpressionKind::Trap(_)
            | HirExpressionKind::CallDefault { .. }
    )
}

/// Assemble optional source identities without allocating or synthesizing a HIR ID.
fn location(hir_id: Option<HirId>, def_id: Option<DefId>, span: Span) -> CfgLocation {
    CfgLocation {
        hir_id,
        def_id,
        span,
    }
}
