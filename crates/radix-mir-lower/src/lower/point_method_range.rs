//! Prove a finite unsigned point-method expression before selecting a lane carrier.
//!
//! Bounds cover the full declared axis rectangle, including excluded members.
//! Unsupported operations, unresolved axes, and any possible u64 overflow leave
//! the original typed expression untouched and therefore fail closed downstream.

use super::*;
use radix_hir::{HirBinOp, HirConversionTarget};
use radix_types::{SpaceAxisDomain, SpaceDomainSpec};

struct ProvenExpr {
    min: u64,
    max: u64,
    kind: ProvenKind,
}

enum ProvenKind {
    Axis(DefId),
    Constant(u64),
    Binary(MirBinOp, Box<ProvenExpr>, Box<ProvenExpr>),
}

fn axis_bounds(axis: &radix_types::SpaceAxisSpec, types: &TypeTable) -> Option<(u64, u64)> {
    match &axis.domain {
        SpaceAxisDomain::Values(values) => {
            let values = values
                .iter()
                .map(|v| u64::try_from(v.as_i128(types)?).ok())
                .collect::<Option<Vec<_>>>()?;
            Some((*values.iter().min()?, *values.iter().max()?))
        }
        SpaceAxisDomain::IntRange { start, end, inclusive, .. } => {
            let start = u64::try_from(start.as_i128(types)?).ok()?;
            let end = u64::try_from(end.as_i128(types)?).ok()?;
            let end = if *inclusive { end } else { end.checked_sub(1)? };
            (start <= end).then_some((start, end))
        }
        SpaceAxisDomain::Space(_) => None,
    }
}

fn prove(expr: &HirExpression, domain: &SpaceDomainSpec, types: &TypeTable) -> Option<ProvenExpr> {
    match &expr.kind {
        HirExpressionKind::Path(def) => {
            let axis = domain.axis_by_def(*def)?;
            if !matches!(types.get(axis.ty), Type::Primitive(Primitive::Unsigned)) {
                return None;
            }
            let (min, max) = axis_bounds(axis, types)?;
            Some(ProvenExpr { min, max, kind: ProvenKind::Axis(*def) })
        }
        HirExpressionKind::Literal(HirLiteral::Int(n) | HirLiteral::IntText { value: n, .. }) => {
            Some(ProvenExpr { min: *n, max: *n, kind: ProvenKind::Constant(*n) })
        }
        HirExpressionKind::Binary(op, left, right) => {
            let left = Box::new(prove(left, domain, types)?);
            let right = Box::new(prove(right, domain, types)?);
            let (op, min, max) = match op {
                HirBinOp::Add => (
                    MirBinOp::Add,
                    left.min.checked_add(right.min)?,
                    left.max.checked_add(right.max)?,
                ),
                HirBinOp::Sub => (
                    MirBinOp::Sub,
                    left.min.checked_sub(right.max)?,
                    left.max.checked_sub(right.min)?,
                ),
                HirBinOp::Mul => (
                    MirBinOp::Mul,
                    left.min.checked_mul(right.min)?,
                    left.max.checked_mul(right.max)?,
                ),
                _ => return None,
            };
            Some(ProvenExpr { min, max, kind: ProvenKind::Binary(op, left, right) })
        }
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            params,
            recovery,
            route,
            implicit: Some(_),
            ..
        } if params.is_empty()
            && recovery.is_none()
            && route.is_none()
            && matches!(types.get(*target), Type::Primitive(Primitive::Unsigned)) =>
        {
            prove(source, domain, types)
        }
        _ => None,
    }
}

impl FunctionBuilder<'_> {
    fn proven_point_expr_bound(&self, expr: &ProvenExpr) -> bool {
        match &expr.kind {
            ProvenKind::Axis(def) => self.bindings.contains_key(def),
            ProvenKind::Constant(_) => true,
            ProvenKind::Binary(_, left, right) => {
                self.proven_point_expr_bound(left) && self.proven_point_expr_bound(right)
            }
        }
    }
    fn emit_proven_point_expr(&mut self, expr: &ProvenExpr, span: Span) -> Option<MirOperand> {
        match &expr.kind {
            ProvenKind::Axis(def) => Some(MirOperand::Place(MirPlace::local(self.bindings.get(def)?.local))),
            ProvenKind::Constant(n) => Some(MirOperand::Constant(MirConstant::UInt(*n))),
            ProvenKind::Binary(op, left, right) => {
                let left = self.emit_proven_point_expr(left, span)?;
                let right = self.emit_proven_point_expr(right, span)?;
                let ty = MirType::semantic(self.types.primitive(Primitive::Unsigned));
                let result = self.binary_temp(*op, left, right, ty, span);
                if let MirOperand::Temp(temp) = result {
                    self.aux.proven_int_ranges.record_temp(
                        temp,
                        radix_mir::MirIntRange { min: i128::from(expr.min), max: i128::from(expr.max) },
                    );
                }
                Some(result)
            }
        }
    }

    pub(super) fn lower_proven_point_size_method(
        &mut self,
        body: &HirExpression,
        domain: &SpaceDomainSpec,
    ) -> Option<MirOperand> {
        let plan = prove(body, domain, self.types)?;
        if !self.proven_point_expr_bound(&plan) {
            return None;
        }
        self.emit_proven_point_expr(&plan, body.span)
    }
}
