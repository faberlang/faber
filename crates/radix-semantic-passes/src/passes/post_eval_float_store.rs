//! Recheck policy stores fed directly by successfully evaluated comptime bindings.

use super::*;
use radix_hir::visit::walk_local;
use radix_hir::{
    HirConversionTarget, HirDefMarkKind, HirExprMarkKind, HirField, HirId, HirItem, HirLocal,
    HirMethod, HirPresentation,
};

/// Validate stores fed by installed comptime values. Unsupported expressions remain unknown.
pub fn check(
    hir: &HirModule,
    presentation: &HirPresentation,
    types: &TypeTable,
    interner: &Interner,
    evaluated: &[DefId],
    scalars: &[(DefId, f64)],
) -> Vec<SemanticError> {
    if evaluated.is_empty() {
        return Vec::new();
    }
    let marked: FxHashSet<_> = presentation
        .decls
        .ids_with_mark(HirDefMarkKind::CompileTimeLocal)
        .collect();
    let field_equals = presentation
        .exprs
        .ids_with_mark(HirExprMarkKind::FieldEquals)
        .collect();
    let mut inits = FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Constant(c) = &item.kind
            && c.statica.is_some()
        {
            inits.insert(item.def_id, (c.name, c.value.clone(), c.ty));
        }
    }
    struct Locals<'a> {
        marked: &'a FxHashSet<DefId>,
        inits: &'a mut FxHashMap<DefId, (Symbol, HirExpression, Option<TypeId>)>,
    }
    impl HirVisitor for Locals<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if self.marked.contains(&local.def_id)
                && let Some(init) = &local.init
            {
                self.inits
                    .insert(local.def_id, (local.name, init.clone(), local.ty));
            }
            walk_local(self, local);
        }
    }
    Locals {
        marked: &marked,
        inits: &mut inits,
    }
    .visit_program(hir);
    let evaluator = Evaluator {
        types,
        imports: None,
        inits,
        state: scalars
            .iter()
            .map(|(def, value)| (*def, State::Done(Ok(Value::Float(*value)))))
            .collect(),
        allow_nonfinite_float: true,
        width_params: None,
        width_owner: None,
        concrete_local_fold: false,
        round_float_ops: false,
    };
    let mut checker = Checker {
        evaluator,
        interner,
        evaluated,
        marked: &marked,
        field_equals: &field_equals,
        errors: Vec::new(),
        device: false,
        fact: false,
        device_callables: super::super::helper_demand::demanded(hir, &FxHashSet::default()),
    };
    checker.visit_program(hir);
    checker.errors
}

struct Checker<'a> {
    evaluator: Evaluator<'a>,
    interner: &'a Interner,
    evaluated: &'a [DefId],
    marked: &'a FxHashSet<DefId>,
    field_equals: &'a FxHashSet<HirId>,
    errors: Vec<SemanticError>,
    device: bool,
    fact: bool,
    device_callables: FxHashSet<DefId>,
}

impl Checker<'_> {
    // Follow pure expressions only; the evaluator rejects unsupported dependencies.
    fn reaches_evaluated(&self, expr: &HirExpression, seen: &mut FxHashSet<DefId>) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(def) if self.evaluated.contains(def) => true,
            HirExpressionKind::Path(def) if seen.insert(*def) => self
                .evaluator
                .inits
                .get(def)
                .is_some_and(|(_, init, _)| self.reaches_evaluated(init, seen)),
            HirExpressionKind::Unary(_, operand)
            | HirExpressionKind::Widen { operand, .. }
            | HirExpressionKind::Conversion {
                source: operand, ..
            } => self.reaches_evaluated(operand, seen),
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.reaches_evaluated(lhs, seen) || self.reaches_evaluated(rhs, seen)
            }
            _ => false,
        }
    }

    fn eval_dependent(&mut self, expr: &HirExpression) -> Result<Value, Fault> {
        self.eval_dependent_inner(expr, &mut FxHashSet::default(), false)
    }

    fn eval_dependent_inner(
        &mut self,
        expr: &HirExpression,
        seen: &mut FxHashSet<DefId>,
        widened: bool,
    ) -> Result<Value, Fault> {
        // Mirror the executable widening pass when checking pre-qualification HIR.
        // Already-widened trees carry f64 types and explicit conversions.
        let tree = super::super::float_widen::is_tree(expr, self.evaluator.types, self.interner);
        let widened = tree
            && (widened
                || (!self.device
                    && !self.fact
                    && super::super::float_widen::widens_store(
                        expr,
                        self.evaluator.types,
                        self.interner,
                    )));
        let value = match &expr.kind {
            // The recorded scalar is deliberately pre-store evidence. Consumers
            // of a successfully installed binding see its declared width instead.
            HirExpressionKind::Path(def) if self.evaluated.contains(def) => {
                self.evaluator.eval(expr, self.interner)?
            }
            HirExpressionKind::Path(def)
                if !self.evaluated.contains(def)
                    && self.reaches_evaluated(expr, &mut FxHashSet::default()) =>
            {
                if !seen.insert(*def) {
                    return Err(Fault::at(ISSUE_CYCLE, expr.span));
                }
                let (_, init, ty) = self.evaluator.inits[def].clone();
                // A constant's outer implicit conversion is its fact store, not
                // a runtime clamp. Check the original source against the domain.
                let source = match &init.kind {
                    HirExpressionKind::Conversion {
                        source,
                        implicit: Some(_),
                        ..
                    } => source.as_ref(),
                    _ => &init,
                };
                let previous_fact = self.fact;
                self.fact = true;
                let value = self.eval_dependent_inner(source, seen, false);
                self.fact = previous_fact;
                let value = value?;
                seen.remove(def);
                // The fact check does not round bare float slots. Continue through
                // the expression-width rounding below before consuming this alias.
                self.evaluator.fit_fact(value, ty, expr.span)?
            }
            HirExpressionKind::Unary(op, inner) => {
                let value = self.eval_dependent_inner(inner, seen, widened)?;
                unary(*op, value).ok_or(Fault::at(ISSUE_NOT_CONSTANT, expr.span))?
            }
            HirExpressionKind::Binary(op, left, right) => {
                let left = self.eval_dependent_inner(left, seen, widened)?;
                let right = self.eval_dependent_inner(right, seen, widened)?;
                // As in the early checker, these remainder inputs produce NaN
                // at every width.
                let invalid_remainder = match (&left, &right) {
                    (Value::Float(a), Value::Float(b)) => {
                        a.is_nan() || b.is_nan() || a.is_infinite() || *b == 0.0
                    }
                    (Value::Float(a), Value::Int(b)) => a.is_nan() || a.is_infinite() || *b == 0,
                    (Value::Int(_), Value::Float(b)) => b.is_nan() || *b == 0.0,
                    _ => false,
                };
                if *op == HirBinOp::Mod && invalid_remainder {
                    Value::Float(f64::NAN)
                } else if let (HirBinOp::Mod, Value::Float(a), Value::Float(b)) =
                    (*op, &left, &right)
                {
                    // Match the runtime's divisor-sign remainder, including signed zero.
                    let remainder = a % b;
                    Value::Float(if remainder == 0.0 {
                        0.0_f64.copysign(*b)
                    } else if (remainder < 0.0) != (*b < 0.0) {
                        remainder + b
                    } else {
                        remainder
                    })
                } else {
                    binary(*op, left, right, expr.span)?
                }
            }
            HirExpressionKind::Widen { operand, .. } => {
                self.eval_dependent_inner(operand, seen, false)?
            }
            HirExpressionKind::Conversion {
                source,
                target: HirConversionTarget::Type(ty),
                route: None,
                recovery: None,
                ..
            } => {
                let value = self.eval_dependent_inner(source, seen, false)?;
                self.evaluator.fit_slot(value, Some(*ty), expr.span)?
            }
            _ => return self.evaluator.eval(expr, self.interner),
        };
        match value {
            Value::Float(v) if widened => Ok(Value::Float(v)),
            Value::Float(v) => {
                let value = expr
                    .ty
                    .and_then(|ty| radix_types::effective_width(self.evaluator.types, ty))
                    .and_then(radix_types::NumericWidth::float_format)
                    .map_or(v, |format| format.round_f64(v));
                Ok(Value::Float(value))
            }
            value => Ok(value),
        }
    }

    fn store(&mut self, expr: &HirExpression, ty: TypeId, fact: bool) {
        if !self.reaches_evaluated(expr, &mut FxHashSet::default()) {
            return;
        }
        self.fact = fact;
        let result = self.eval_dependent(expr);
        self.fact = false;
        let Ok(Value::Float(value)) = result else {
            return;
        };
        let mut plain = self.evaluator.types.peel_access_marker(ty).1;
        while let Type::Alias(_, inner) = self.evaluator.types.get(plain) {
            plain = self.evaluator.types.peel_access_marker(*inner).1;
        }
        if matches!(
            self.evaluator.types.get(plain),
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
        ) && value.is_finite()
            && (value as f32).is_infinite()
        {
            self.errors.push(SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ExpressionTypeMismatch,
                SemanticErrorKind::TypeMismatch,
                expr.span,
            ));
            return;
        }
        if let Some(Err(slot)) = float_store_verdict(self.evaluator.types, ty, value, fact) {
            self.errors.push(float_store_error(value, slot, expr.span));
        }
    }
}

impl HirVisitor for Checker<'_> {
    fn visit_item(&mut self, item: &HirItem) {
        if let HirItemKind::Function(function) = &item.kind {
            let previous = self.device;
            self.device = function.is_kernel || self.device_callables.contains(&item.def_id);
            radix_hir::visit::walk_item(self, item);
            self.device = previous;
            return;
        }
        if let HirItemKind::Constant(c) = &item.kind
            && c.statica.is_some()
            && let Some(ty) = c.ty
        {
            if let HirExpressionKind::Conversion {
                source,
                implicit: Some(_),
                ..
            } = &c.value.kind
            {
                self.store(source, ty, true);
                self.visit_expr(source);
                return;
            }
            self.store(&c.value, ty, true);
        }
        radix_hir::visit::walk_item(self, item);
    }
    fn visit_method(&mut self, method: &HirMethod) {
        let previous = self.device;
        self.device = method.func.is_kernel || self.device_callables.contains(&method.def_id);
        radix_hir::visit::walk_method(self, method);
        self.device = previous;
    }
    fn visit_field(&mut self, field: &HirField) {
        if let Some(init) = &field.init {
            if let HirExpressionKind::Conversion {
                source,
                implicit: Some(_),
                ..
            } = &init.kind
            {
                self.store(source, field.ty, true);
                self.visit_expr(source);
                return;
            }
            self.store(init, field.ty, true);
        }
        radix_hir::visit::walk_field(self, field);
    }
    fn visit_local(&mut self, local: &HirLocal) {
        if let (Some(init), Some(ty)) = (&local.init, local.ty) {
            if self.marked.contains(&local.def_id)
                && let HirExpressionKind::Conversion {
                    source,
                    implicit: Some(_),
                    ..
                } = &init.kind
            {
                self.store(source, ty, true);
                self.visit_expr(source);
                return;
            }
            if !matches!(
                init.kind,
                HirExpressionKind::Conversion {
                    implicit: Some(_),
                    ..
                }
            ) {
                self.store(init, ty, self.marked.contains(&local.def_id));
            }
        }
        walk_local(self, local);
    }
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(ty),
            implicit: Some(_),
            ..
        } = &expr.kind
        {
            self.store(source, *ty, self.field_equals.contains(&source.id));
        }
        walk_expr(self, expr);
    }
}
