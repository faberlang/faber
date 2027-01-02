//! Read-only axis-dependency tracking for whole-space extremum reductions.
//!
//! Tracks exact dependencies of reduction terms and filters through locals, field/index
//! projections, inner row-index reductions, zero-argument space methods, and statically
//! resolved pure local helpers while keeping free space axes, bound row variables, and
//! externally captured inputs strictly separated.

use super::super::ReductionExpr;
use super::candidate::{SpaceExtremumCandidate, body_has_effects};
use crate::lower::FunctionBuilder;
use crate::lower::context::FrozenDeclarationMaps;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBlock, HirCallArg, HirConversionRoute, HirExpression, HirExpressionKind,
    HirFunction, HirId, HirParamMode, HirRefKind, HirStatement, HirStatementKind,
};
use radix_types::SpaceDomainSpec;
use std::collections::BTreeSet;

/// Exact dependency lattice distinguishing free space axes, bound row variables, and captured inputs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DependencySet {
    pub axes: BTreeSet<usize>,
    pub row_vars: FxHashSet<DefId>,
    pub captured_inputs: FxHashSet<DefId>,
}

impl DependencySet {
    #[allow(dead_code)] // Public lattice constructor consumed by downstream units and tests.
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_axis(axis_index: usize) -> Self {
        Self { axes: BTreeSet::from([axis_index]), ..Self::default() }
    }

    pub fn from_row_var(def_id: DefId) -> Self {
        Self { row_vars: FxHashSet::from_iter([def_id]), ..Self::default() }
    }

    pub fn from_captured(def_id: DefId) -> Self {
        Self { captured_inputs: FxHashSet::from_iter([def_id]), ..Self::default() }
    }

    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn union(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.merge(other);
        out
    }

    pub fn merge(&mut self, other: &Self) {
        self.axes.extend(other.axes.iter().copied());
        self.row_vars.extend(other.row_vars.iter().copied());
        self.captured_inputs
            .extend(other.captured_inputs.iter().copied());
    }

    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn is_axis_invariant(&self) -> bool {
        self.axes.is_empty()
    }

    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub fn axis_def_ids(&self, candidate: &SpaceExtremumCandidate) -> Vec<DefId> {
        self.axes
            .iter()
            .filter_map(|&idx| candidate.axes.get(idx).map(|axis| axis.def_id))
            .collect()
    }
}

/// Traversal budgets preventing runaway expression or helper-call analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DependencyBudget {
    pub max_nodes: usize,
    pub max_expr_depth: usize,
    pub max_call_depth: usize,
}

impl Default for DependencyBudget {
    fn default() -> Self {
        Self { max_nodes: 2048, max_expr_depth: 64, max_call_depth: 4 }
    }
}

/// Which traversal budget was exceeded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependencyBudgetKind {
    Nodes,
    ExprDepth,
    CallDepth,
}

/// Parameterized dependency summary for expressions inside a pure helper function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParamDepSet {
    pub params: BTreeSet<usize>,
    pub row_vars: FxHashSet<DefId>,
    pub captured_inputs: FxHashSet<DefId>,
}

impl ParamDepSet {
    pub fn from_param(index: usize) -> Self {
        Self { params: BTreeSet::from([index]), ..Self::default() }
    }

    /// Instantiate parameter indices against concrete caller argument dependencies.
    pub fn instantiate(&self, arg_deps: &[DependencySet]) -> DependencySet {
        let mut out = DependencySet {
            axes: BTreeSet::new(),
            row_vars: self.row_vars.clone(),
            captured_inputs: self.captured_inputs.clone(),
        };
        instantiate_into(&self.params, arg_deps, &mut out);
        out
    }

    fn instantiate_params(&self, arg_deps: &[Self]) -> Self {
        let mut out = Self {
            params: BTreeSet::new(),
            row_vars: self.row_vars.clone(),
            captured_inputs: self.captured_inputs.clone(),
        };
        instantiate_into(&self.params, arg_deps, &mut out);
        out
    }
}

fn instantiate_into<D: DepLattice>(params: &BTreeSet<usize>, arg_deps: &[D], out: &mut D) {
    for &param_idx in params {
        if let Some(arg) = arg_deps.get(param_idx) {
            out.merge(arg);
        }
    }
}

/// Reusable call-site-independent summary of a statically resolved pure helper function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelperSummary {
    pub callee: DefId,
    pub param_defs: Vec<DefId>,
    pub return_deps: ParamDepSet,
    pub local_deps: FxHashMap<DefId, ParamDepSet>,
    pub expr_deps: FxHashMap<HirId, ParamDepSet>,
}

impl HelperSummary {
    /// Instantiate this summary for one callsite's concrete argument dependencies.
    pub fn instantiate_call(&self, arg_deps: &[DependencySet]) -> InstantiatedHelperDeps {
        let instantiate_map = |map: &FxHashMap<_, ParamDepSet>| -> FxHashMap<_, DependencySet> {
            map.iter()
                .map(|(&k, v)| (k, v.instantiate(arg_deps)))
                .collect()
        };
        InstantiatedHelperDeps {
            callee: self.callee,
            return_deps: self.return_deps.instantiate(arg_deps),
            local_deps: self
                .local_deps
                .iter()
                .map(|(&k, v)| (k, v.instantiate(arg_deps)))
                .collect(),
            expr_deps: instantiate_map(&self.expr_deps),
        }
    }
}

/// Callsite-specific instantiated helper dependencies in terms of the caller's space axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstantiatedHelperDeps {
    pub callee: DefId,
    pub return_deps: DependencySet,
    pub local_deps: FxHashMap<DefId, DependencySet>,
    pub expr_deps: FxHashMap<HirId, DependencySet>,
}

/// Complete dependency table produced for an eligible whole-space extremum reduction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceExprDependencies {
    pub root_deps: DependencySet,
    pub filter_deps: Option<DependencySet>,
    pub expr_deps: FxHashMap<HirId, DependencySet>,
    pub local_deps: FxHashMap<DefId, DependencySet>,
    pub helper_summaries: FxHashMap<DefId, HelperSummary>,
    pub helper_calls: FxHashMap<HirId, InstantiatedHelperDeps>,
}

/// Conservative reason dependency analysis declined a reduction body or helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependencyDecline {
    UnknownCall(Option<DefId>),
    CyclicCall(DefId),
    EffectfulHelper(DefId),
    DynamicAlias(DefId),
    UnsupportedExpression,
    BudgetExceeded(DependencyBudgetKind),
    MissingReturnTerm,
    UnresolvedSpaceDomain,
}

trait DepLattice: Clone + Default {
    fn from_row_var(def_id: DefId) -> Self;
    fn from_captured(def_id: DefId) -> Self;
    fn from_axis(axis_index: usize) -> Self;
    fn all_axes(axis_count: usize) -> Self;
    fn merge(&mut self, other: &Self);
    fn remove_row_vars(&mut self, vars: &[DefId]);
    fn instantiate_call(
        summary: &HelperSummary,
        arg_deps: &[Self],
        call_id: HirId,
        helper_calls: &mut FxHashMap<HirId, InstantiatedHelperDeps>,
    ) -> Self;
}

impl DepLattice for DependencySet {
    fn from_row_var(def_id: DefId) -> Self {
        Self::from_row_var(def_id)
    }
    fn from_captured(def_id: DefId) -> Self {
        Self::from_captured(def_id)
    }
    fn from_axis(axis_index: usize) -> Self {
        Self::from_axis(axis_index)
    }
    fn all_axes(axis_count: usize) -> Self {
        Self { axes: (0..axis_count).collect(), ..Self::default() }
    }
    fn merge(&mut self, other: &Self) {
        DependencySet::merge(self, other);
    }
    fn remove_row_vars(&mut self, vars: &[DefId]) {
        for var in vars {
            self.row_vars.remove(var);
        }
    }
    fn instantiate_call(
        summary: &HelperSummary,
        arg_deps: &[Self],
        call_id: HirId,
        helper_calls: &mut FxHashMap<HirId, InstantiatedHelperDeps>,
    ) -> Self {
        let instantiated = summary.instantiate_call(arg_deps);
        let return_deps = instantiated.return_deps.clone();
        helper_calls.insert(call_id, instantiated);
        return_deps
    }
}

impl DepLattice for ParamDepSet {
    fn from_row_var(def_id: DefId) -> Self {
        Self { row_vars: FxHashSet::from_iter([def_id]), ..Self::default() }
    }
    fn from_captured(def_id: DefId) -> Self {
        Self { captured_inputs: FxHashSet::from_iter([def_id]), ..Self::default() }
    }
    fn from_axis(_axis_index: usize) -> Self {
        Self::default()
    }
    fn all_axes(_axis_count: usize) -> Self {
        Self::default()
    }
    fn merge(&mut self, other: &Self) {
        self.params.extend(other.params.iter().copied());
        self.row_vars.extend(other.row_vars.iter().copied());
        self.captured_inputs
            .extend(other.captured_inputs.iter().copied());
    }
    fn remove_row_vars(&mut self, vars: &[DefId]) {
        for var in vars {
            self.row_vars.remove(var);
        }
    }
    fn instantiate_call(
        summary: &HelperSummary,
        arg_deps: &[Self],
        _call_id: HirId,
        _helper_calls: &mut FxHashMap<HirId, InstantiatedHelperDeps>,
    ) -> Self {
        summary.return_deps.instantiate_params(arg_deps)
    }
}

#[derive(Clone)]
enum ScopeBinding<D> {
    Point,
    Deps(D),
}

struct ScopeState<D> {
    scopes: Vec<FxHashMap<DefId, ScopeBinding<D>>>,
    local_deps: FxHashMap<DefId, D>,
    expr_deps: FxHashMap<HirId, D>,
    collected_returns: Option<D>,
    active_conds: Vec<D>,
}

impl<D: DepLattice> ScopeState<D> {
    fn new(root: FxHashMap<DefId, ScopeBinding<D>>) -> Self {
        Self {
            scopes: vec![root],
            local_deps: FxHashMap::default(),
            expr_deps: FxHashMap::default(),
            collected_returns: None,
            active_conds: Vec::new(),
        }
    }

    fn bind_deps(&mut self, def_id: DefId, deps: D) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(def_id, ScopeBinding::Deps(deps));
        }
    }

    fn lookup(&self, def_id: DefId) -> Option<&ScopeBinding<D>> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&def_id))
    }

    fn record_return(&mut self, mut deps: D) {
        for cond in &self.active_conds {
            deps.merge(cond);
        }
        match &mut self.collected_returns {
            Some(existing) => existing.merge(&deps),
            None => self.collected_returns = Some(deps),
        }
    }
}

fn combine_body_return<D: DepLattice>(collected: Option<D>, tail: Option<D>) -> Result<D, DependencyDecline> {
    match (collected, tail) {
        (Some(mut rets), Some(t)) => {
            rets.merge(&t);
            Ok(rets)
        }
        (Some(v), None) | (None, Some(v)) => Ok(v),
        (None, None) => Err(DependencyDecline::MissingReturnTerm),
    }
}

struct DepAnalyzer<'a> {
    frozen: &'a FrozenDeclarationMaps<'a>,
    budget: DependencyBudget,
    nodes_visited: usize,
    active_callees: Vec<DefId>,
    helper_summaries: FxHashMap<DefId, HelperSummary>,
    helper_calls: FxHashMap<HirId, InstantiatedHelperDeps>,
}

type PointCtx<'a> = Option<(&'a SpaceExtremumCandidate, &'a SpaceDomainSpec)>;

impl<'a> DepAnalyzer<'a> {
    fn new(frozen: &'a FrozenDeclarationMaps<'a>, budget: DependencyBudget) -> Self {
        Self {
            frozen,
            budget,
            nodes_visited: 0,
            active_callees: Vec::new(),
            helper_summaries: FxHashMap::default(),
            helper_calls: FxHashMap::default(),
        }
    }

    fn count_node(&mut self, expr_depth: usize) -> Result<(), DependencyDecline> {
        self.nodes_visited += 1;
        if self.nodes_visited > self.budget.max_nodes {
            return Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::Nodes));
        }
        if expr_depth > self.budget.max_expr_depth {
            return Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::ExprDepth));
        }
        Ok(())
    }

    fn eval_body<D: DepLattice>(
        &mut self,
        body: &HirBlock,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
    ) -> Result<D, DependencyDecline> {
        let tail = self.eval_block(body, state, point_ctx, call_depth, 0)?;
        combine_body_return(state.collected_returns.take(), tail)
    }

    fn eval_block<D: DepLattice>(
        &mut self,
        block: &HirBlock,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<Option<D>, DependencyDecline> {
        state.scopes.push(FxHashMap::default());
        let res = (|| {
            for stmt in &block.statements {
                self.eval_stmt(stmt, state, point_ctx, call_depth, expr_depth)?;
            }
            match &block.expr {
                Some(tail) => Ok(Some(self.eval_expr(tail, state, point_ctx, call_depth, expr_depth)?)),
                None => Ok(None),
            }
        })();
        state.scopes.pop();
        res
    }

    fn eval_stmt<D: DepLattice>(
        &mut self,
        stmt: &HirStatement,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<(), DependencyDecline> {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if local.is_await || local.await_store.is_some() {
                    return Err(DependencyDecline::UnsupportedExpression);
                }
                let Some(init) = local.init.as_ref() else {
                    return Err(DependencyDecline::UnsupportedExpression);
                };
                let init_deps = self.eval_expr(init, state, point_ctx, call_depth, expr_depth)?;
                state.bind_deps(local.def_id, init_deps.clone());
                state.local_deps.insert(local.def_id, init_deps);
                Ok(())
            }
            HirStatementKind::Expr(expr) => self
                .eval_expr(expr, state, point_ctx, call_depth, expr_depth)
                .map(|_| ()),
            HirStatementKind::Return(Some(expr)) => {
                let ret_deps = self.eval_expr(expr, state, point_ctx, call_depth, expr_depth)?;
                state.record_return(ret_deps);
                Ok(())
            }
            HirStatementKind::Return(None) => Err(DependencyDecline::MissingReturnTerm),
            HirStatementKind::Pass => Ok(()),
            HirStatementKind::IncDec(inc_dec) => Err(mutation_decline(&inc_dec.target)),
            HirStatementKind::Break(_)
            | HirStatementKind::Continue(_)
            | HirStatementKind::ReturnThread(_)
            | HirStatementKind::ReduceNext(_)
            | HirStatementKind::ReduceStop
            | HirStatementKind::UnsupportedReduceStop
            | HirStatementKind::Guard(_) => Err(DependencyDecline::UnsupportedExpression),
        }
    }

    fn eval_expr_list<'e, D: DepLattice>(
        &mut self,
        exprs: impl IntoIterator<Item = &'e HirExpression>,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        depth: usize,
    ) -> Result<D, DependencyDecline> {
        let mut acc = D::default();
        for item in exprs {
            let item_deps = self.eval_expr(item, state, point_ctx, call_depth, depth)?;
            acc.merge(&item_deps);
        }
        Ok(acc)
    }

    fn eval_expr<D: DepLattice>(
        &mut self,
        expr: &HirExpression,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        expr_depth: usize,
    ) -> Result<D, DependencyDecline> {
        let next = expr_depth + 1;
        self.count_node(next)?;

        let deps = match &expr.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Empty => D::default(),
            HirExpressionKind::Path(def_id) => match state.lookup(*def_id) {
                Some(ScopeBinding::Point) => {
                    point_ctx.map_or_else(|| D::from_captured(*def_id), |(cand, _)| D::all_axes(cand.axes.len()))
                }
                Some(ScopeBinding::Deps(bound)) => bound.clone(),
                None => D::from_captured(*def_id),
            },
            HirExpressionKind::Unary(_, inner)
            | HirExpressionKind::Widen { operand: inner, .. }
            | HirExpressionKind::Ascribe { source: inner, entries: None, .. } => {
                self.eval_expr(inner, state, point_ctx, call_depth, next)?
            }
            HirExpressionKind::Marked { marker, expr: inner } => {
                if matches!(marker, HirArgMarker::Mut | HirArgMarker::Own) {
                    return Err(mutation_decline(inner));
                }
                self.eval_expr(inner, state, point_ctx, call_depth, next)?
            }
            HirExpressionKind::Conversion { source, recovery, route, .. } => {
                if let Some(HirConversionRoute::Function { def_id, .. }) = route {
                    return Err(DependencyDecline::UnknownCall(Some(*def_id)));
                }
                self.eval_expr_list(
                    std::iter::once(source.as_ref()).chain(recovery.as_deref()),
                    state,
                    point_ctx,
                    call_depth,
                    next,
                )?
            }
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Index(lhs, rhs) => {
                self.eval_expr_list([lhs.as_ref(), rhs.as_ref()], state, point_ctx, call_depth, next)?
            }
            HirExpressionKind::Field(object, name) => {
                if let Some((cand, spec)) = point_ctx
                    && let HirExpressionKind::Path(obj_id) = object.kind
                    && matches!(state.lookup(obj_id), Some(ScopeBinding::Point))
                    && let Some(axis_idx) = resolve_spec_axis_index(cand, spec, *name)
                {
                    D::from_axis(axis_idx)
                } else {
                    self.eval_expr(object, state, point_ctx, call_depth, next)?
                }
            }
            HirExpressionKind::Tuple(elems, _) => self.eval_expr_list(elems, state, point_ctx, call_depth, next)?,
            HirExpressionKind::Array(elems) => {
                let mut acc = D::default();
                for elem in elems {
                    let inner = match elem {
                        HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => e,
                        HirArrayElement::Infer(_) => return Err(DependencyDecline::UnsupportedExpression),
                    };
                    acc.merge(&self.eval_expr(inner, state, point_ctx, call_depth, next)?);
                }
                acc
            }
            HirExpressionKind::Range { start, end, step, .. } => self.eval_expr_list(
                [start.as_ref(), end.as_ref()]
                    .into_iter()
                    .chain(step.as_deref()),
                state,
                point_ctx,
                call_depth,
                next,
            )?,
            HirExpressionKind::Block(block) => self
                .eval_block(block, state, point_ctx, call_depth, next)?
                .unwrap_or_default(),
            HirExpressionKind::If { cond, then_block, then_catch, else_block } => {
                if then_catch.is_some() {
                    return Err(DependencyDecline::UnsupportedExpression);
                }
                self.eval_if(cond, then_block, else_block.as_ref(), state, point_ctx, call_depth, next)?
            }
            HirExpressionKind::Reduction { .. } => self.eval_reduction(expr, state, point_ctx, call_depth, next)?,
            HirExpressionKind::MethodCall(receiver, name, generics, args, err_conv) => {
                self.eval_space_method(receiver, *name, generics, args, *err_conv, state, point_ctx)?
            }
            HirExpressionKind::Call(callee, generics, args, err_conv) => {
                self.eval_call(expr.id, callee, generics, args, *err_conv, state, point_ctx, call_depth, next)?
            }
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::CopyInto { target, .. } => return Err(mutation_decline(target)),
            HirExpressionKind::Deref(inner) | HirExpressionKind::Ref(HirRefKind::Mutable, inner) => {
                return Err(mutation_decline(inner));
            }
            _ => return Err(DependencyDecline::UnsupportedExpression),
        };

        state.expr_deps.insert(expr.id, deps.clone());
        Ok(deps)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_if<D: DepLattice>(
        &mut self,
        cond: &HirExpression,
        then_block: &HirBlock,
        else_block: Option<&HirBlock>,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        depth: usize,
    ) -> Result<D, DependencyDecline> {
        let cond_deps = self.eval_expr(cond, state, point_ctx, call_depth, depth)?;
        state.active_conds.push(cond_deps.clone());
        let res = (|| {
            let mut out = cond_deps;
            if let Some(t) = self.eval_block(then_block, state, point_ctx, call_depth, depth)? {
                out.merge(&t);
            }
            if let Some(else_blk) = else_block
                && let Some(e) = self.eval_block(else_blk, state, point_ctx, call_depth, depth)?
            {
                out.merge(&e);
            }
            Ok(out)
        })();
        state.active_conds.pop();
        res
    }

    fn eval_reduction<D: DepLattice>(
        &mut self,
        expr: &HirExpression,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        depth: usize,
    ) -> Result<D, DependencyDecline> {
        let HirExpressionKind::Reduction {
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
            ..
        } = &expr.kind
        else {
            return Err(DependencyDecline::UnsupportedExpression);
        };
        if filum.is_some()
            || group.is_some()
            || !lockstep.is_empty()
            || *mutable
            || !prelude.is_empty()
            || raw_binding.is_some()
        {
            return Err(DependencyDecline::UnsupportedExpression);
        }
        let mut outer_deps = self.eval_expr_list(
            std::iter::once(source.as_ref()).chain(identity.as_deref()),
            state,
            point_ctx,
            call_depth,
            depth,
        )?;
        let Some(inner_body) = body else {
            return if filter.is_some() {
                Err(DependencyDecline::UnsupportedExpression)
            } else {
                Ok(outer_deps)
            };
        };
        if body_has_effects(inner_body, filter.as_deref()) {
            return Err(DependencyDecline::UnsupportedExpression);
        }
        let saved_returns = state.collected_returns.take();
        let saved_conds = std::mem::take(&mut state.active_conds);
        state.scopes.push(FxHashMap::default());
        let mut bound_row_vars = Vec::new();
        for (row_id, _) in binding
            .iter()
            .chain(coordinates.iter())
            .chain(walk_coordinates.iter())
        {
            state.bind_deps(*row_id, D::from_row_var(*row_id));
            bound_row_vars.push(*row_id);
        }
        let inner_res = (|| {
            let mut inner_acc = match filter.as_deref() {
                Some(f_expr) => self.eval_expr(f_expr, state, point_ctx, call_depth, depth)?,
                None => D::default(),
            };
            let tail = self.eval_block(inner_body, state, point_ctx, call_depth, depth)?;
            inner_acc.merge(&combine_body_return(state.collected_returns.take(), tail)?);
            inner_acc.remove_row_vars(&bound_row_vars);
            Ok(inner_acc)
        })();
        state.scopes.pop();
        state.collected_returns = saved_returns;
        state.active_conds = saved_conds;
        outer_deps.merge(&inner_res?);
        Ok(outer_deps)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_space_method<D: DepLattice>(
        &self,
        receiver: &HirExpression,
        name: radix_lexer::Symbol,
        generics: &[radix_types::TypeId],
        args: &[HirCallArg],
        error_conversion: Option<DefId>,
        state: &ScopeState<D>,
        point_ctx: PointCtx<'_>,
    ) -> Result<D, DependencyDecline> {
        let Some((cand, spec)) = point_ctx else {
            return Err(DependencyDecline::UnknownCall(None));
        };
        if !generics.is_empty() || !args.is_empty() || error_conversion.is_some() {
            return Err(DependencyDecline::UnknownCall(None));
        }
        let HirExpressionKind::Path(recv_id) = receiver.kind else {
            return Err(DependencyDecline::UnknownCall(None));
        };
        if !matches!(state.lookup(recv_id), Some(ScopeBinding::Point)) {
            return Err(DependencyDecline::UnknownCall(None));
        }
        let Some(method_spec) = spec.method(name) else {
            return Err(DependencyDecline::UnknownCall(None));
        };
        let mut out = D::default();
        for axis_def_id in &method_spec.axis_deps {
            let Some(axis_idx) = cand
                .axes
                .iter()
                .position(|axis| axis.def_id == *axis_def_id)
            else {
                return Err(DependencyDecline::UnresolvedSpaceDomain);
            };
            out.merge(&D::from_axis(axis_idx));
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_call<D: DepLattice>(
        &mut self,
        call_id: HirId,
        callee_expr: &HirExpression,
        generics: &[radix_types::TypeId],
        args: &[HirCallArg],
        error_conversion: Option<DefId>,
        state: &mut ScopeState<D>,
        point_ctx: PointCtx<'_>,
        call_depth: usize,
        depth: usize,
    ) -> Result<D, DependencyDecline> {
        let HirExpressionKind::Path(callee_def) = callee_expr.kind else {
            return Err(DependencyDecline::UnknownCall(None));
        };
        if !generics.is_empty() || state.lookup(callee_def).is_some() {
            return Err(DependencyDecline::UnknownCall(Some(callee_def)));
        }
        let Some(function) = self.frozen.local_function(callee_def) else {
            return Err(DependencyDecline::UnknownCall(Some(callee_def)));
        };
        if error_conversion.is_some() {
            return Err(DependencyDecline::EffectfulHelper(callee_def));
        }
        let fn_body = validate_helper(callee_def, function, args)?;
        let mut arg_deps = Vec::with_capacity(args.len());
        for arg in args {
            arg_deps.push(self.eval_expr(&arg.expr, state, point_ctx, call_depth, depth)?);
        }
        if self.active_callees.contains(&callee_def) {
            return Err(DependencyDecline::CyclicCall(callee_def));
        }
        let next_call_depth = call_depth + 1;
        if next_call_depth > self.budget.max_call_depth {
            return Err(DependencyDecline::BudgetExceeded(DependencyBudgetKind::CallDepth));
        }
        self.summarize_helper(callee_def, function, fn_body, next_call_depth)?;
        let Some(summary) = self.helper_summaries.get(&callee_def) else {
            return Err(DependencyDecline::UnknownCall(Some(callee_def)));
        };
        Ok(D::instantiate_call(summary, &arg_deps, call_id, &mut self.helper_calls))
    }

    fn summarize_helper(
        &mut self,
        callee: DefId,
        function: &HirFunction,
        body: &HirBlock,
        call_depth: usize,
    ) -> Result<(), DependencyDecline> {
        if self.helper_summaries.contains_key(&callee) {
            return Ok(());
        }
        let mut root = FxHashMap::default();
        let mut param_defs = Vec::with_capacity(function.params.len());
        for (idx, param) in function.params.iter().enumerate() {
            param_defs.push(param.def_id);
            root.insert(param.def_id, ScopeBinding::Deps(ParamDepSet::from_param(idx)));
        }
        let mut helper_state = ScopeState::new(root);
        self.active_callees.push(callee);
        let return_res = self.eval_body(body, &mut helper_state, None, call_depth);
        self.active_callees.pop();
        let return_deps = return_res?;
        self.helper_summaries.insert(
            callee,
            HelperSummary {
                callee,
                param_defs,
                return_deps,
                local_deps: helper_state.local_deps,
                expr_deps: helper_state.expr_deps,
            },
        );
        Ok(())
    }
}

fn resolve_spec_axis_index(
    candidate: &SpaceExtremumCandidate,
    spec: &SpaceDomainSpec,
    name: radix_lexer::Symbol,
) -> Option<usize> {
    let axis_def_id = spec
        .axes
        .iter()
        .find(|axis| axis.name == name)
        .map(|axis| axis.def_id)?;
    candidate
        .axes
        .iter()
        .position(|axis| axis.def_id == axis_def_id)
}

fn mutation_target_root(mut expr: &HirExpression) -> Option<DefId> {
    loop {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => return Some(*def_id),
            HirExpressionKind::Field(base, _)
            | HirExpressionKind::Index(base, _)
            | HirExpressionKind::Deref(base)
            | HirExpressionKind::Marked { expr: base, .. }
            | HirExpressionKind::OptionalChain(base, _)
            | HirExpressionKind::NonNull(base, _) => expr = base,
            _ => return None,
        }
    }
}

fn mutation_decline(target: &HirExpression) -> DependencyDecline {
    match mutation_target_root(target) {
        Some(def_id) => DependencyDecline::DynamicAlias(def_id),
        None => DependencyDecline::UnsupportedExpression,
    }
}

fn validate_helper<'a>(
    callee: DefId,
    function: &'a HirFunction,
    args: &[HirCallArg],
) -> Result<&'a HirBlock, DependencyDecline> {
    let Some(body) = function.body.as_ref() else {
        return Err(DependencyDecline::EffectfulHelper(callee));
    };
    if function.is_async
        || function.is_generator
        || function.is_kernel
        || function.is_capturing
        || function.err_ty.is_some()
        || !function.type_params.is_empty()
        || function.cli_args.is_some()
        || function.field_walk_template
        || function.field_walk_instance
        || function.params.len() != args.len()
        || function
            .params
            .iter()
            .any(|p| matches!(p.mode, HirParamMode::Mut | HirParamMode::From))
        || args
            .iter()
            .any(|a| a.spread || a.name.is_some() || matches!(a.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)))
        || body_has_effects(body, None)
    {
        return Err(DependencyDecline::EffectfulHelper(callee));
    }
    Ok(body)
}

/// Analyze exact axis, row-variable, and captured-input dependencies for a reduction body and optional filter.
///
/// # Errors
/// Returns [`DependencyDecline`] when an unknown call, cyclic call, effectful helper, dynamic
/// alias, unsupported expression, missing return term, or budget limit prevents sound tracking.
pub(crate) fn analyze_reduction_dependencies(
    candidate: &SpaceExtremumCandidate,
    spec: &SpaceDomainSpec,
    body: &HirBlock,
    filter: Option<&HirExpression>,
    frozen: &FrozenDeclarationMaps<'_>,
    budget: DependencyBudget,
) -> Result<SpaceExprDependencies, DependencyDecline> {
    let mut root = FxHashMap::default();
    root.insert(candidate.binders.point_binding, ScopeBinding::Point);
    for (axis_index, coord) in candidate.binders.coordinate_bindings.iter().enumerate() {
        if let Some(coord_def) = coord {
            root.insert(*coord_def, ScopeBinding::Deps(DependencySet::from_axis(axis_index)));
        }
    }
    for binding in &candidate.binders.destructured_axes {
        root.insert(
            binding.local_def_id,
            ScopeBinding::Deps(DependencySet::from_axis(binding.axis_index)),
        );
    }

    let mut state = ScopeState::new(root);
    let mut analyzer = DepAnalyzer::new(frozen, budget);
    let point_ctx = Some((candidate, spec));
    let filter_deps = match filter {
        Some(filter_expr) => Some(analyzer.eval_expr(filter_expr, &mut state, point_ctx, 0, 0)?),
        None => None,
    };
    let root_deps = analyzer.eval_body(body, &mut state, point_ctx, 0)?;

    Ok(SpaceExprDependencies {
        root_deps,
        filter_deps,
        expr_deps: state.expr_deps,
        local_deps: state.local_deps,
        helper_summaries: analyzer.helper_summaries,
        helper_calls: analyzer.helper_calls,
    })
}

impl FunctionBuilder<'_> {
    /// Read-only dependency analysis entry point for a discovered whole-space extremum candidate.
    ///
    /// Never mutates builder state or `self.errors`.
    ///
    /// # Errors
    /// Returns [`DependencyDecline`] when dependency tracking declines or the space domain cannot
    /// be resolved in `self.types`.
    #[allow(dead_code)] // Consumed by downstream optimization units and tests.
    pub(in crate::lower) fn analyze_space_extremum_dependencies(
        &self,
        candidate: &SpaceExtremumCandidate,
        reduction: ReductionExpr<'_>,
        budget: DependencyBudget,
    ) -> Result<SpaceExprDependencies, DependencyDecline> {
        let Some(spec) = self.types.space_domain(candidate.space_def_id) else {
            return Err(DependencyDecline::UnresolvedSpaceDomain);
        };
        let Some(body) = reduction.body else {
            return Err(DependencyDecline::MissingReturnTerm);
        };
        analyze_reduction_dependencies(candidate, spec, body, reduction.filter, self.context.frozen.as_ref(), budget)
    }
}
