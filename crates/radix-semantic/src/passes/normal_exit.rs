//! Destination-relative exits from evaluated HIR. A handler consumes only the
//! protected region's error edge; a loop consumes only its own jumps.

use super::exhaustive::{discerne_definitely_covered, policy_dispatch_definitely_covered};
use super::return_path::contains_rumpe_block_for;
use crate::{Primitive, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{
    ControlTargetId, DefId, HirArrayElement, HirBinOp, HirBlock, HirExpression,
    HirExpressionKind as Expr, HirId, HirStatement, HirStatementKind as Stmt,
};
use radix_lexer::Symbol;

/// Owning HIR expression ID for any logical control-flow destination.
pub(crate) fn control_target_owner(id: ControlTargetId) -> HirId {
    match id {
        ControlTargetId::Sequential(owner, _)
        | ControlTargetId::Lane(owner)
        | ControlTargetId::Breakable(owner) => owner,
    }
}

#[derive(Clone, Default)]
pub(super) struct Exits {
    flags: u8,
    targeted_breaks: Vec<ControlTargetId>,
    targeted_continues: Vec<ControlTargetId>,
}

impl Exits {
    pub(super) const NORMAL: Self = Self::from_flag(1);
    pub(super) const ERROR: Self = Self::from_flag(2);
    pub(super) const RETURN: Self = Self::from_flag(4);
    pub(super) const REDUCE: Self = Self::from_flag(8);
    pub(super) const BREAK: Self = Self::from_flag(16);
    pub(super) const CONTINUE: Self = Self::from_flag(32);
    pub(super) const LANE: Self = Self::from_flag(64);
    const NEVER: Self = Self::from_flag(0);

    const fn from_flag(flags: u8) -> Self {
        Self {
            flags,
            targeted_breaks: Vec::new(),
            targeted_continues: Vec::new(),
        }
    }

    pub(super) fn targeted_break(target: ControlTargetId) -> Self {
        Self {
            flags: 0,
            targeted_breaks: vec![target],
            targeted_continues: Vec::new(),
        }
    }

    pub(super) fn targeted_continue(target: ControlTargetId) -> Self {
        Self {
            flags: 0,
            targeted_breaks: Vec::new(),
            targeted_continues: vec![target],
        }
    }

    pub(super) fn has(&self, exits: Self) -> bool {
        self.flags & exits.flags != 0
    }

    #[cfg(test)]
    pub(super) fn has_targeted_break_for(&self, owner: HirId) -> bool {
        self.targeted_breaks
            .iter()
            .any(|id| control_target_owner(*id) == owner)
    }

    #[cfg(test)]
    pub(super) fn has_targeted_continue_for(&self, owner: HirId) -> bool {
        self.targeted_continues
            .iter()
            .any(|id| control_target_owner(*id) == owner)
    }

    pub(super) fn has_any_targeted_continue(&self) -> bool {
        !self.targeted_continues.is_empty()
    }

    pub(super) fn has_any_targeted_jump(&self) -> bool {
        !self.targeted_breaks.is_empty() || !self.targeted_continues.is_empty()
    }

    pub(super) fn or(mut self, exits: Self) -> Self {
        self.flags |= exits.flags;
        for id in exits.targeted_breaks {
            if !self.targeted_breaks.contains(&id) {
                self.targeted_breaks.push(id);
            }
        }
        for id in exits.targeted_continues {
            if !self.targeted_continues.contains(&id) {
                self.targeted_continues.push(id);
            }
        }
        self
    }

    fn without(mut self, exits: Self) -> Self {
        self.flags &= !exits.flags;
        self
    }

    fn then(self, next: Self) -> Self {
        if self.has(Self::NORMAL) {
            self.without(Self::NORMAL).or(next)
        } else {
            self
        }
    }

    pub(super) fn handled_by(self, handler: Self) -> Self {
        if self.has(Self::ERROR) {
            self.without(Self::ERROR).or(handler)
        } else {
            self
        }
    }

    fn consume_targeted_breaks_for(&mut self, owner: HirId) -> bool {
        let before = self.targeted_breaks.len();
        self.targeted_breaks
            .retain(|id| control_target_owner(*id) != owner);
        self.targeted_breaks.len() != before
    }

    fn loop_body_for(mut self, owner: HirId, may_finish: bool) -> Self {
        let had_break = self.has(Self::BREAK) || self.consume_targeted_breaks_for(owner);
        self.flags &=
            !(Self::NORMAL.flags | Self::BREAK.flags | Self::CONTINUE.flags | Self::LANE.flags);
        self.targeted_continues
            .retain(|id| control_target_owner(*id) != owner);
        if may_finish || had_break {
            self.flags |= Self::NORMAL.flags;
        }
        self
    }

    fn propagate_outer_targeted_from(mut self, mut inner: Self, owner: HirId) -> Self {
        inner.consume_targeted_breaks_for(owner);
        inner
            .targeted_continues
            .retain(|id| control_target_owner(*id) != owner);
        for id in inner.targeted_breaks {
            if !self.targeted_breaks.contains(&id) {
                self.targeted_breaks.push(id);
            }
        }
        for id in inner.targeted_continues {
            if !self.targeted_continues.contains(&id) {
                self.targeted_continues.push(id);
            }
        }
        self
    }
}

pub(super) struct ExitAnalysis<'a> {
    types: &'a TypeTable,
    variants: Option<&'a FxHashMap<DefId, Vec<DefId>>>,
    policies: Option<&'a FxHashMap<Symbol, Vec<Symbol>>>,
    throw_sites: Option<&'a FxHashSet<HirId>>,
}

impl<'a> ExitAnalysis<'a> {
    pub(super) fn new(types: &'a TypeTable) -> Self {
        Self {
            types,
            variants: None,
            policies: None,
            throw_sites: None,
        }
    }

    pub(super) fn with_coverage(
        mut self,
        variants: &'a FxHashMap<DefId, Vec<DefId>>,
        policies: &'a FxHashMap<Symbol, Vec<Symbol>>,
    ) -> Self {
        self.variants = Some(variants);
        self.policies = Some(policies);
        self
    }

    pub(super) fn with_throw_sites(mut self, sites: &'a FxHashSet<HirId>) -> Self {
        self.throw_sites = Some(sites);
        self
    }

    fn ty(&self, ty: TypeId) -> &Type {
        let mut ty = ty;
        while let Type::Alias(_, inner) = self.types.get(ty) {
            ty = *inner;
        }
        self.types.get(ty)
    }

    fn is_bottom(&self, ty: TypeId) -> bool {
        matches!(self.ty(ty), Type::Primitive(Primitive::Never))
    }

    pub(super) fn with_optional_throw_sites(mut self, sites: Option<&'a FxHashSet<HirId>>) -> Self {
        self.throw_sites = sites;
        self
    }

    /// Does this operation itself have an alternate error exit (excluding its operands)?
    pub(super) fn is_implicit_throw_site(&self, expr: &HirExpression) -> bool {
        if let Some(sites) = self.throw_sites {
            return sites.contains(&expr.id);
        }
        match &expr.kind {
            Expr::Call(callee, ..) => match callee.ty.map(|ty| self.ty(ty)) {
                Some(Type::Func(sig)) => {
                    !sig.is_async
                        && !sig.is_generator
                        && sig.err.is_some_and(|ty| !self.is_bottom(ty))
                }
                _ => true,
            },
            // Without typecheck's site set, the receiver alone cannot determine the channel.
            Expr::MethodCall(..) => true,
            _ => false,
        }
    }

    pub(super) fn await_can_throw(&self, value: &HirExpression) -> bool {
        matches!(
            value.ty.map(|ty| self.ty(ty)),
            Some(Type::PromiseFailable(..))
        ) && self.expr(value).has(Exits::NORMAL)
    }

    fn await_promise(&self, value: &HirExpression, completes: Exits) -> Exits {
        let after = match value.ty.map(|ty| self.ty(ty)) {
            Some(Type::Promise(success)) if self.is_bottom(*success) => Exits::NEVER,
            Some(Type::Promise(_)) => completes,
            Some(Type::PromiseFailable(success, _)) if self.is_bottom(*success) => Exits::ERROR,
            _ => completes.or(Exits::ERROR),
        };
        self.expr(value).then(after)
    }

    pub(super) fn block(&self, block: &HirBlock) -> Exits {
        let exits = self.sequence(
            block
                .statements
                .iter()
                .map(|stmt| self.stmt(stmt))
                .chain(block.expr.iter().map(|expr| self.expr(expr))),
        );
        if block.breakable.is_some() && exits.has(Exits::BREAK) {
            exits.without(Exits::BREAK).or(Exits::NORMAL)
        } else {
            exits
        }
    }

    pub(super) fn stmt(&self, stmt: &HirStatement) -> Exits {
        let optional =
            |expr: Option<&HirExpression>| expr.map_or(Exits::NORMAL, |expr| self.expr(expr));
        match &stmt.kind {
            Stmt::Local(local) if local.is_await => {
                local.init.as_ref().map_or(Exits::NORMAL, |init| {
                    self.await_promise(init, Exits::NORMAL)
                })
            }
            Stmt::Local(local) => optional(local.init.as_ref()),
            Stmt::Expr(expr) => self.expr(expr),
            Stmt::Return(expr) => optional(expr.as_ref()).then(Exits::RETURN),
            Stmt::ReturnThread(expr) => optional(expr.as_ref()).then(Exits::LANE),
            Stmt::ReduceNext(expr) => self.expr(expr).then(Exits::REDUCE),
            Stmt::ReduceStop | Stmt::UnsupportedReduceStop => Exits::REDUCE,
            Stmt::Break(None) => Exits::BREAK,
            Stmt::Break(Some(target)) => {
                target.target_id.map_or(Exits::NEVER, Exits::targeted_break)
            }
            Stmt::Continue(None) => Exits::CONTINUE,
            Stmt::Continue(Some(target)) => target
                .target_id
                .map_or(Exits::NEVER, Exits::targeted_continue),
            Stmt::IncDec(inc) => self.expr(&inc.target),
            Stmt::Guard(guard) => self.sequence(guard.clauses.iter().map(|clause| {
                self.expr(&clause.cond)
                    .then(self.block(&clause.body).or(Exits::NORMAL))
            })),
            Stmt::Pass => Exits::NORMAL,
        }
    }

    fn sequence(&self, children: impl IntoIterator<Item = Exits>) -> Exits {
        let mut exits = Exits::NORMAL;
        for child in children {
            exits = exits.then(child);
            if !exits.has(Exits::NORMAL) {
                break;
            }
        }
        exits
    }

    pub(super) fn expr(&self, expr: &HirExpression) -> Exits {
        use Exits as E;
        match &expr.kind {
            Expr::Throw(value) => self.expr(value).then(E::ERROR),
            Expr::Panic(value) => self.expr(value).then(E::NEVER),
            Expr::Await(value) => self.await_promise(value, E::NORMAL),
            Expr::ReturnAwait(value) => self.await_promise(value, E::RETURN),
            Expr::Closure(..)
            | Expr::Path(_)
            | Expr::Literal(_)
            | Expr::Empty
            | Expr::PolicyTest { .. } => E::NORMAL,
            Expr::Call(callee, _, args, _) | Expr::MethodCall(callee, _, _, args, _) => {
                let mut call = if expr.ty.is_some_and(|ty| self.is_bottom(ty)) {
                    E::NEVER
                } else {
                    E::NORMAL
                };
                if self.is_implicit_throw_site(expr) {
                    call = call.or(E::ERROR);
                }
                self.sequence(
                    std::iter::once(self.expr(callee))
                        .chain(args.iter().map(|arg| self.expr(&arg.expr))),
                )
                .then(call)
            }
            Expr::Block(block) => {
                let mut exits = self.block(block);
                if block.breakable.is_some() && exits.consume_targeted_breaks_for(expr.id) {
                    exits = exits.or(E::NORMAL);
                }
                exits
            }
            Expr::Handled { body, catch } => self.block(body).handled_by(self.block(&catch.body)),
            Expr::Trap(body) => self.block(body).handled_by(E::NORMAL),
            Expr::CallDefault { body, default, .. } => {
                self.block(body).handled_by(self.expr(default))
            }
            Expr::If {
                cond,
                then_block,
                then_catch,
                else_block,
            } => {
                let mut then = self.block(then_block);
                if let Some(catch) = then_catch {
                    then = then.handled_by(self.block(&catch.body));
                }
                let other = else_block
                    .as_ref()
                    .map_or(E::NORMAL, |block| self.block(block));
                let branches = if cond
                    .ty
                    .is_some_and(|ty| matches!(self.ty(ty), Type::Tensor(..)))
                {
                    then.then(other)
                } else {
                    then.or(other)
                };
                self.expr(cond).then(branches)
            }
            Expr::Match {
                scrutinees, arms, ..
            } => {
                let mut branches = E::NEVER;
                let mut total = false;
                for arm in arms {
                    branches = branches.or(self.expr(&arm.body));
                    if !arm.patterns.is_empty() && arm.patterns.iter().all(catchall_pattern) {
                        total = true;
                        break;
                    }
                }
                total |= self.variants.is_some_and(|variants| {
                    discerne_definitely_covered(scrutinees, arms, self.types, variants)
                });
                if !total {
                    branches = branches.or(E::NORMAL);
                }
                self.sequence(scrutinees.iter().map(|value| self.expr(value)))
                    .then(branches)
            }
            Expr::PolicyDispatch { param, arms, .. } => {
                let mut exits = E::NEVER;
                for arm in arms {
                    exits = exits.or(self.expr(&arm.body));
                    if arm.pattern.is_catchall() {
                        return exits;
                    }
                }
                if self.policies.is_some_and(|policies| {
                    policy_dispatch_definitely_covered(*param, arms, policies, self.types)
                }) {
                    exits
                } else {
                    exits.or(E::NORMAL)
                }
            }
            Expr::For {
                iter,
                guard,
                filter,
                body,
                ..
            } => {
                let mut iteration = self.block(body);
                if let Some(guard) = guard {
                    iteration = self.expr(&guard.cond).then(iteration.or(E::BREAK));
                }
                if let Some(filter) = filter {
                    iteration = iteration.or(self.expr(filter));
                }
                self.expr(iter).then(iteration.loop_body_for(
                    expr.id,
                    !radix_hir::is_unbounded_intervallum(iter)
                        || guard.is_some()
                        || contains_rumpe_block_for(body, Some(expr.id)),
                ))
            }
            Expr::ForLockstep { body, .. } | Expr::ForRange { body, .. } => {
                let inner = self.block(body);
                E::NORMAL
                    .or(E::ERROR)
                    .propagate_outer_targeted_from(inner, expr.id)
            }
            Expr::ForFields { steps, .. } => {
                let mut exits = E::NORMAL.or(E::ERROR);
                for step in steps {
                    exits = exits.propagate_outer_targeted_from(self.block(&step.body), expr.id);
                }
                exits
            }
            Expr::Binary(op, left, right) => {
                let right = self.expr(right);
                let right = if matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce) {
                    right.or(E::NORMAL)
                } else {
                    right
                };
                self.expr(left).then(right)
            }
            Expr::Unary(_, value)
            | Expr::Field(value, _)
            | Expr::Marked { expr: value, .. }
            | Expr::Ref(_, value) => self.expr(value),
            Expr::Index(left, right) => self.expr(left).then(self.expr(right)),
            Expr::Assign(target, value) | Expr::CopyInto { target, value } => {
                self.expr(value).then(self.expr(target))
            }
            Expr::FormatCall(_, args) | Expr::Tuple(args, _) => {
                self.sequence(args.iter().map(|arg| self.expr(arg)))
            }
            Expr::Struct(_, fields) => {
                self.sequence(fields.iter().map(|(_, value)| self.expr(value)))
            }
            Expr::Array(elements) => self.sequence(elements.iter().map(|element| match element {
                HirArrayElement::Expr(value) | HirArrayElement::Spread(value) => self.expr(value),
                HirArrayElement::Infer(_) => E::NORMAL,
            })),
            // Forms with their own evaluation protocol keep a conservative
            // continuation until modeled here, rather than treating all visitor
            // children (such as lazy defaults) as eagerly executed.
            _ => E::NORMAL.or(E::ERROR),
        }
    }
}

fn catchall_pattern(pattern: &radix_hir::HirPattern) -> bool {
    use radix_hir::HirPattern as P;
    match pattern {
        P::Wildcard | P::Binding(..) => true,
        P::Alias(_, _, inner) => catchall_pattern(inner),
        P::Or(alternatives) => alternatives.iter().any(catchall_pattern),
        _ => false,
    }
}
