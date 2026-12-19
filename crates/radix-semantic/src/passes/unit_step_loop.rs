//! Advisory W0072: a `for ∞` loop that is a bounded unit-step counter walk.
//!
//! Faber keeps `for ∞` for genuinely unbounded or variable-stride iteration;
//! a bounded range can be unrolled and spread across kernel thread lanes. This
//! pass recognizes the one shape whose rewrite is mechanical:
//!
//! ```text
//! mut int j ← start
//! for ∞ while j ≺ end {   // or ≼, or the mirrored/`until` spellings
//!     …                   // never writes `j` or `end`, never `continue`s
//!     j ↑                 // or `j ← j + 1`, as the last statement
//! }
//! ```
//!
//! and suggests `for range start ‥ end let j` (`…` for an inclusive end, and
//! `for exclusive end let j` / `for inclusive end let j` from a literal `0`)
//! spelled in the reader locale. The counter must be declared in the same
//! block as the loop, and the statements between the two must neither mention
//! the counter nor write a name the start reads. Start and end are limited to
//! integer literals, names, and `+`/`-` chains of those, so the suggestion is a
//! faithful rendering and the end is loop-invariant once the body writes none
//! of its names. Any other shape (a variable stride, a write elsewhere in the
//! body, a counter declared in an outer scope) stays silent.
//!
//! The pass reads typechecked HIR and never rewrites it. Write detection is
//! structural (assignment, `↑`/`↓`, `ref`, and `mut` argument positions), so
//! silence is not a proof that no loop could be bounded.

use crate::locale::LocalePack;
use crate::{SemanticError, SemanticErrorKind, Type, TypeTable, error::WarningKind};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind,
    HirIncDecOp, HirLiteral, HirLoopGuard, HirLoopGuardPolarity, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Symbol};

/// Warn on every unit-step `for ∞` counter loop in `hir`.
///
/// `locale_pack` spells the suggested loop head in the reader locale; `None`
/// uses the canonical Latin keywords.
pub(crate) fn check(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    locale_pack: Option<&LocalePack>,
) -> Vec<SemanticError> {
    let mut pass = UnitStepLoops {
        types,
        interner,
        locale_pack,
        names: FxHashMap::default(),
        findings: Vec::new(),
    };
    pass.visit_program(hir);
    pass.findings
}

struct UnitStepLoops<'a> {
    types: &'a TypeTable,
    interner: &'a Interner,
    locale_pack: Option<&'a LocalePack>,
    /// Declaration spellings, so start and end render back to source names.
    names: FxHashMap<DefId, Symbol>,
    findings: Vec<SemanticError>,
}

impl HirVisitor for UnitStepLoops<'_> {
    fn visit_block(&mut self, block: &HirBlock) {
        // Walk first so every local this block declares has a recorded name.
        walk_block(self, block);
        for (index, stmt) in block.statements.iter().enumerate() {
            if let Some(finding) = self.finding_at(&block.statements, index, stmt) {
                self.findings.push(finding);
            }
        }
    }

    fn visit_def(&mut self, def_id: DefId, name: Symbol) {
        self.names.insert(def_id, name);
    }
}

/// The bound a `for ∞` head guard places on its counter.
struct CounterBound<'h> {
    counter: DefId,
    end: &'h HirExpression,
    inclusive: bool,
}

impl UnitStepLoops<'_> {
    /// Build the W0072 finding when `statements[index]` is a unit-step `for ∞`
    /// loop over a counter declared earlier in the same statement run.
    fn finding_at(
        &self,
        statements: &[HirStatement],
        index: usize,
        stmt: &HirStatement,
    ) -> Option<SemanticError> {
        let HirStatementKind::Expr(expr) = &stmt.kind else {
            return None;
        };
        let HirExpressionKind::For {
            filum: None,
            binding,
            iter,
            guard_prelude_len: 0,
            guard: Some(guard),
            filter: None,
            body,
            ..
        } = &expr.kind
        else {
            return None;
        };
        if !is_plain_unbounded_range(iter) {
            return None;
        }
        let bound = counter_bound(guard)?;
        let (decl_index, start) = self.counter_declaration(statements, index, bound.counter)?;
        let end_names = self.renderable_names(bound.end)?;
        let start_names = self.renderable_names(start)?;
        // WHY: the end may be a widened arithmetic result (`n - 1` is `i128`
        // under the host widening law), so only its shape is checked.
        if end_names.contains(&bound.counter) {
            return None;
        }

        let (last, rest) = body.statements.split_last()?;
        if body.expr.is_some() || !is_unit_increment(last, bound.counter) {
            return None;
        }
        let mut body_effects = Effects::new(self.types);
        for stmt in rest {
            body_effects.visit_stmt(stmt);
        }
        if body_effects.continues
            || body_effects.written.contains(&bound.counter)
            || body_effects.mentioned.contains(binding)
            || end_names
                .iter()
                .any(|name| body_effects.written.contains(name))
        {
            return None;
        }

        let mut between = Effects::new(self.types);
        for stmt in &statements[decl_index + 1..index] {
            between.visit_stmt(stmt);
        }
        if between.mentioned.contains(&bound.counter)
            || start_names
                .iter()
                .any(|name| between.written.contains(name))
        {
            return None;
        }

        let counter = self.interner.resolve(*self.names.get(&bound.counter)?);
        let suggestion = self.render_suggestion(counter, start, &bound)?;
        Some(
            SemanticError::from_id(
                DiagnosticId::UnitStepUnboundedLoop,
                SemanticErrorKind::Warning(WarningKind::UnitStepUnboundedLoop),
                stmt.span,
            )
            .with_arg("counter", counter)
            .with_arg("suggestion", suggestion),
        )
    }

    /// The initializer of the `mut` integer local `counter`, declared in
    /// `statements` before `loop_index`, with its statement index.
    fn counter_declaration<'s>(
        &self,
        statements: &'s [HirStatement],
        loop_index: usize,
        counter: DefId,
    ) -> Option<(usize, &'s HirExpression)> {
        statements[..loop_index]
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, stmt)| match &stmt.kind {
                HirStatementKind::Local(local) if local.def_id == counter => {
                    let init = local.init.as_ref()?;
                    let ty = local.ty.or(init.ty)?;
                    (local.mutable && radix_types::is_integer_index_scalar(self.types, ty))
                        .then_some((index, init))
                }
                _ => None,
            })
    }

    /// The names a start or end operand reads, or `None` when the operand is
    /// not an integer literal, a name, or a left-leaning `+`/`-` chain of those.
    fn renderable_names(&self, expr: &HirExpression) -> Option<Vec<DefId>> {
        let mut names = Vec::new();
        self.collect_renderable_names(expr, &mut names)?;
        Some(names)
    }

    fn collect_renderable_names(&self, expr: &HirExpression, names: &mut Vec<DefId>) -> Option<()> {
        match &peel_implicit(expr).kind {
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::IntText { .. }) => Some(()),
            HirExpressionKind::Path(def_id) if self.names.contains_key(def_id) => {
                names.push(*def_id);
                Some(())
            }
            HirExpressionKind::Binary(HirBinOp::Add | HirBinOp::Sub, lhs, rhs)
                if !matches!(peel_implicit(rhs).kind, HirExpressionKind::Binary(..)) =>
            {
                self.collect_renderable_names(lhs, names)?;
                self.collect_renderable_names(rhs, names)
            }
            _ => None,
        }
    }

    fn render_operand(&self, expr: &HirExpression) -> Option<String> {
        match &peel_implicit(expr).kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(value.to_string()),
            HirExpressionKind::Literal(HirLiteral::IntText { text, .. }) => {
                Some(self.interner.resolve(*text).to_owned())
            }
            HirExpressionKind::Path(def_id) => {
                Some(self.interner.resolve(*self.names.get(def_id)?).to_owned())
            }
            HirExpressionKind::Binary(op @ (HirBinOp::Add | HirBinOp::Sub), lhs, rhs) => {
                let glyph = if *op == HirBinOp::Add { "+" } else { "-" };
                Some(format!(
                    "{} {glyph} {}",
                    self.render_operand(lhs)?,
                    self.render_operand(rhs)?
                ))
            }
            _ => None,
        }
    }

    /// Render the bounded loop head in the reader locale: `for range s ‥ e let j`,
    /// or `for exclusive e let j` when the start is the literal `0`.
    fn render_suggestion(
        &self,
        counter: &str,
        start: &HirExpression,
        bound: &CounterBound<'_>,
    ) -> Option<String> {
        let itera = self.keyword("itera");
        let sit = self.keyword("sit");
        let end = self.render_operand(bound.end)?;
        if matches!(
            peel_implicit(start).kind,
            HirExpressionKind::Literal(HirLiteral::Int(0))
        ) {
            let implied = self.keyword(if bound.inclusive { "usque" } else { "ante" });
            return Some(format!("{itera} {implied} {end} {sit} {counter}"));
        }
        let ab = self.keyword("ab");
        let glyph = if bound.inclusive { "…" } else { "‥" };
        let start = self.render_operand(start)?;
        Some(format!(
            "{itera} {ab} {start} {glyph} {end} {sit} {counter}"
        ))
    }

    fn keyword(&self, latin_key: &'static str) -> &str {
        self.locale_pack
            .map_or(latin_key, |pack| pack.contextual_keyword_surface(latin_key))
    }
}

/// An ascending `∞` head with no authored step.
fn is_plain_unbounded_range(iter: &HirExpression) -> bool {
    matches!(
        &iter.kind,
        HirExpressionKind::Range { end, step: None, .. }
            if radix_hir::unbounded_range_direction(end)
                == Some(radix_hir::HirUnboundedRangeDirection::Ascending)
    )
}

/// Normalize `while j ≺ e` / `while j ≼ e` and their mirrored and `until`
/// spellings to the counter, its end, and whether the end is inclusive.
fn counter_bound(guard: &HirLoopGuard) -> Option<CounterBound<'_>> {
    let HirExpressionKind::Binary(op, lhs, rhs) = &peel_implicit(&guard.cond).kind else {
        return None;
    };
    // Each arm: (counter on the left, inclusive end) for `while`.
    let (counter_left, inclusive) = match (guard.polarity, op) {
        (HirLoopGuardPolarity::While, HirBinOp::Lt)
        | (HirLoopGuardPolarity::Until, HirBinOp::GtEq) => (true, false),
        (HirLoopGuardPolarity::While, HirBinOp::LtEq)
        | (HirLoopGuardPolarity::Until, HirBinOp::Gt) => (true, true),
        (HirLoopGuardPolarity::While, HirBinOp::Gt)
        | (HirLoopGuardPolarity::Until, HirBinOp::LtEq) => (false, false),
        (HirLoopGuardPolarity::While, HirBinOp::GtEq)
        | (HirLoopGuardPolarity::Until, HirBinOp::Lt) => (false, true),
        _ => return None,
    };
    let (counter, end) = if counter_left { (lhs, rhs) } else { (rhs, lhs) };
    let HirExpressionKind::Path(counter) = peel_implicit(counter).kind else {
        return None;
    };
    Some(CounterBound {
        counter,
        end,
        inclusive,
    })
}

/// `j ↑` or `j ← j + 1` (either operand order).
fn is_unit_increment(stmt: &HirStatement, counter: DefId) -> bool {
    let is_counter = |expr: &HirExpression| matches!(peel_implicit(expr).kind, HirExpressionKind::Path(id) if id == counter);
    let is_one = |expr: &HirExpression| {
        matches!(
            peel_implicit(expr).kind,
            HirExpressionKind::Literal(HirLiteral::Int(1) | HirLiteral::IntText { value: 1, .. })
        )
    };
    match &stmt.kind {
        HirStatementKind::IncDec(inc_dec) => {
            inc_dec.op == HirIncDecOp::Inc && is_counter(&inc_dec.target)
        }
        HirStatementKind::Expr(expr) => match &expr.kind {
            HirExpressionKind::Assign(target, value) if is_counter(target) => matches!(
                &peel_implicit(value).kind,
                HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs)
                    if (is_counter(lhs) && is_one(rhs)) || (is_one(lhs) && is_counter(rhs))
            ),
            _ => false,
        },
        _ => false,
    }
}

/// Names a statement run mentions and writes, and whether it continues the
/// enclosing loop. Nested loops and closures own their `continue`s.
struct Effects<'a> {
    types: &'a TypeTable,
    mentioned: FxHashSet<DefId>,
    written: FxHashSet<DefId>,
    continues: bool,
    nested_loops: u32,
}

impl<'a> Effects<'a> {
    fn new(types: &'a TypeTable) -> Self {
        Self {
            types,
            mentioned: FxHashSet::default(),
            written: FxHashSet::default(),
            continues: false,
            nested_loops: 0,
        }
    }

    fn write(&mut self, place: &HirExpression) {
        if let Some(root) = place_root(place) {
            self.written.insert(root);
        }
    }

    /// `mut` markers and `mut` parameter positions write their argument place.
    fn write_mut_args(&mut self, callee_ty: Option<crate::TypeId>, args: &[HirCallArg]) {
        let mut_params: Vec<bool> = match callee_ty.map(|ty| self.types.get(ty)) {
            Some(Type::Func(sig)) => sig
                .params
                .iter()
                .map(|param| param.mode == crate::SemanticParamMode::MutRef)
                .collect(),
            _ => Vec::new(),
        };
        for (position, arg) in args.iter().enumerate() {
            let mut_param = mut_params.get(position).copied().unwrap_or(false);
            if mut_param || arg.marker == Some(HirArgMarker::Mut) {
                self.write(&arg.expr);
            }
        }
    }
}

impl HirVisitor for Effects<'_> {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::IncDec(inc_dec) => self.write(&inc_dec.target),
            HirStatementKind::Continue if self.nested_loops == 0 => self.continues = true,
            _ => {}
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Path(def_id) => {
                self.mentioned.insert(*def_id);
            }
            HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. }
            | HirExpressionKind::Ref(_, target) => self.write(target),
            HirExpressionKind::ShapedConversionAssign(assign) => self.write(&assign.target),
            HirExpressionKind::Call(callee, _, args, _) => self.write_mut_args(callee.ty, args),
            HirExpressionKind::MethodCall(_, _, _, args, _) => self.write_mut_args(None, args),
            _ => {}
        }
        let owns_continue = matches!(
            expr.kind,
            HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForFields { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::Closure(..)
        );
        self.nested_loops += u32::from(owns_continue);
        walk_expr(self, expr);
        self.nested_loops -= u32::from(owns_continue);
    }
}

/// Strip the carriers typecheck inserts around operands: lossless widening and
/// the implicit store conversion where an integer value lands in a slot.
fn peel_implicit(expr: &HirExpression) -> &HirExpression {
    match &expr.kind {
        HirExpressionKind::Widen { operand, .. } => peel_implicit(operand),
        HirExpressionKind::Conversion {
            source,
            implicit: Some(_),
            ..
        } => peel_implicit(source),
        _ => expr,
    }
}

fn place_root(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Field(base, _)
        | HirExpressionKind::Deref(base)
        | HirExpressionKind::Index(base, _)
        | HirExpressionKind::OptionalChain(base, _)
        | HirExpressionKind::NonNull(base, _) => place_root(base),
        _ => None,
    }
}
