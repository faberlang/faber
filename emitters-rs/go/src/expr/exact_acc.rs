//! Proven bounded multiply-add-modulo accumulator specialization for Go.
//!
//! A mutable trapping signed `i64` local whose initial value and every
//! assignment satisfy `acc ← (acc * k ± v) % d` (with a compile-time constant
//! `i64` divisor `d ∉ {0, -1}`) stays inside the hull of its initial range and
//! the floor-remainder range of `d`. When that invariant proves the entire
//! multiply and add/subtract fit inside signed `i64`, the update emits native
//! `int64` arithmetic with explicit floor-remainder adjustment instead of
//! escalating to `rt.Inf*` bignums. Every unproved case stays on the exact path.

use super::exact::{self, IntShape, Policy};
use super::{
    CodegenError, GoCodegen, HirExpression, HirExpressionKind, HirLiteral, Primitive, Type,
    generate_narrowed_use_expr, normalize_receiver_type,
};
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodeWriter;
use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirBlock, HirConversionTarget, HirId, HirLocal, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_types::{NumericWidth, TypeId};

type Range = (i128, i128);

const I64_MIN: i128 = i64::MIN as i128;
const I64_MAX: i128 = i64::MAX as i128;
const MAX_RANGE_DEPTH: usize = 16;

/// Verified plan for one `acc ← (acc * k ± v) % d` assignment RHS.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundedAccPlan {
    pub(crate) acc_def: DefId,
    pub(crate) divisor: i64,
    pub(crate) is_sub: bool,
    pub(crate) mul_on_left: bool,
    pub(crate) acc_on_left: bool,
}

fn fits_i64((lo, hi): Range) -> bool {
    lo >= I64_MIN && hi <= I64_MAX
}

fn hull(a: Range, b: Range) -> Range {
    (a.0.min(b.0), a.1.max(b.1))
}

fn intersect(a: Range, b: Range) -> Option<Range> {
    let lo = a.0.max(b.0);
    let hi = a.1.min(b.1);
    (lo <= hi).then_some((lo, hi))
}

fn add_range(a: Range, b: Range) -> Option<Range> {
    Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?))
}

fn sub_range(a: Range, b: Range) -> Option<Range> {
    Some((a.0.checked_sub(b.1)?, a.1.checked_sub(b.0)?))
}

fn mul_range(a: Range, b: Range) -> Option<Range> {
    let corners = [
        a.0.checked_mul(b.0)?,
        a.0.checked_mul(b.1)?,
        a.1.checked_mul(b.0)?,
        a.1.checked_mul(b.1)?,
    ];
    Some((
        corners.iter().copied().min()?,
        corners.iter().copied().max()?,
    ))
}

/// Floor-remainder interval for a constant non-zero divisor other than `-1`.
/// Excluding `0` avoids division-by-zero traps; excluding `-1` avoids Go's
/// `math.MinInt64 % -1` overflow trap.
fn rem_range_const(divisor: i64) -> Option<Range> {
    if divisor == 0 || divisor == -1 {
        return None;
    }
    if divisor > 0 {
        Some((0, i128::from(divisor) - 1))
    } else {
        Some((i128::from(divisor) + 1, 0))
    }
}

fn const_i64_literal(expr: &HirExpression) -> Option<i64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v)) => i64::try_from(*v).ok(),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            let HirExpressionKind::Literal(HirLiteral::Int(v)) = &inner.kind else {
                return None;
            };
            if *v == (1_u64 << 63) {
                Some(i64::MIN)
            } else {
                i64::try_from(*v).ok()?.checked_neg()
            }
        }
        _ => None,
    }
}

fn is_plain_trapping_i64(codegen: &GoCodegen<'_>, ty: TypeId) -> bool {
    exact::exact_ranged_none(codegen, ty)
        && exact::shape_of_type_id(codegen, ty).is_some_and(|shape| {
            shape.width == NumericWidth::I64 && shape.signed() && shape.policy == Policy::Trapping
        })
}

fn type_range(codegen: &GoCodegen<'_>, ty: TypeId) -> Option<Range> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some((I64_MIN, I64_MAX)),
        Type::Primitive(Primitive::Unsigned) => Some((0, i128::from(u64::MAX))),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::WitnessRangedInt { width, .. }
            if !width.is_wide_int() =>
        {
            width.integer_range()
        }
        Type::RangedInt { lo, hi, .. } => Some((*lo, *hi)),
        _ => None,
    }
}

fn expr_range(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    immut_ranges: &FxHashMap<DefId, Range>,
    depth: usize,
) -> Option<Range> {
    if depth == 0 {
        return None;
    }
    let next = depth - 1;
    let ty_range = expr.ty.and_then(|ty| type_range(codegen, ty));
    let computed = match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(v)) => Some((i128::from(*v), i128::from(*v))),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            let (lo, hi) = expr_range(codegen, inner, immut_ranges, next)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Path(def) => immut_ranges.get(def).copied().or(ty_range),
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target_ty),
            params,
            recovery,
            ..
        } => {
            let target_range = type_range(codegen, *target_ty)?;
            if recovery.is_some() || !params.is_empty() {
                return Some(target_range);
            }
            let target_trapping = exact::shape_of_type_id(codegen, *target_ty)
                .is_some_and(|shape| shape.policy == Policy::Trapping);
            if target_trapping && exact::is_int_operand(codegen, source) {
                let source_range = expr_range(codegen, source, immut_ranges, next);
                match source_range {
                    Some(src) => intersect(src, target_range),
                    None => Some(target_range),
                }
            } else {
                Some(target_range)
            }
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            if !exact::is_int_operand(codegen, lhs) || !exact::is_int_operand(codegen, rhs) {
                return None;
            }
            if *op == HirBinOp::Mod
                && let Some(divisor) = const_i64_literal(rhs)
            {
                return rem_range_const(divisor);
            }
            let l = expr_range(codegen, lhs, immut_ranges, next)?;
            let r = expr_range(codegen, rhs, immut_ranges, next)?;
            match op {
                HirBinOp::Add => add_range(l, r),
                HirBinOp::Sub => sub_range(l, r),
                HirBinOp::Mul => mul_range(l, r),
                _ => None,
            }
        }
        _ => ty_range,
    };
    match (computed, ty_range) {
        (Some(c), Some(t)) => intersect(c, t),
        (Some(c), None) => Some(c),
        (None, Some(t)) => Some(t),
        (None, None) => None,
    }
}

/// Strip a single implicit widening/trapping `i64` store wrapper when present.
fn peel_implicit_i64_store<'a>(
    codegen: &GoCodegen<'_>,
    expr: &'a HirExpression,
) -> &'a HirExpression {
    if let HirExpressionKind::Conversion {
        route: None,
        source,
        target: HirConversionTarget::Type(target_ty),
        params,
        recovery: None,
        implicit: Some(_),
    } = &expr.kind
        && params.is_empty()
        && is_plain_trapping_i64(codegen, *target_ty)
    {
        source
    } else {
        expr
    }
}

struct MatchedUpdate<'a> {
    mod_expr: &'a HirExpression,
    inner_expr: &'a HirExpression,
    mul_expr: &'a HirExpression,
    acc_expr: &'a HirExpression,
    k_expr: &'a HirExpression,
    v_expr: &'a HirExpression,
    plan: BoundedAccPlan,
}

fn match_mul_acc<'a>(
    acc_def: DefId,
    expr: &'a HirExpression,
) -> Option<(
    &'a HirExpression,
    &'a HirExpression,
    &'a HirExpression,
    bool,
)> {
    let HirExpressionKind::Binary(HirBinOp::Mul, lhs, rhs) = &expr.kind else {
        return None;
    };
    if matches!(&lhs.kind, HirExpressionKind::Path(def) if *def == acc_def) {
        Some((expr, lhs, rhs, true))
    } else if matches!(&rhs.kind, HirExpressionKind::Path(def) if *def == acc_def) {
        Some((expr, rhs, lhs, false))
    } else {
        None
    }
}

fn match_mul_add_mod<'a>(
    codegen: &GoCodegen<'_>,
    acc_def: DefId,
    rhs: &'a HirExpression,
) -> Option<MatchedUpdate<'a>> {
    let mod_expr = peel_implicit_i64_store(codegen, rhs);
    let HirExpressionKind::Binary(HirBinOp::Mod, inner_expr, div_expr) = &mod_expr.kind else {
        return None;
    };
    let divisor = const_i64_literal(div_expr)?;
    rem_range_const(divisor)?;
    let (mul_expr, acc_expr, k_expr, v_expr, is_sub, mul_on_left, acc_on_left) =
        match &inner_expr.kind {
            HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) => {
                if let Some((mul, acc, k, acc_on_left)) = match_mul_acc(acc_def, lhs) {
                    (mul, acc, k, rhs.as_ref(), false, true, acc_on_left)
                } else if let Some((mul, acc, k, acc_on_left)) = match_mul_acc(acc_def, rhs) {
                    (mul, acc, k, lhs.as_ref(), false, false, acc_on_left)
                } else {
                    return None;
                }
            }
            HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
                let (mul, acc, k, acc_on_left) = match_mul_acc(acc_def, lhs)?;
                (mul, acc, k, rhs.as_ref(), true, true, acc_on_left)
            }
            _ => return None,
        };
    if !exact::is_native_i64_operand(codegen, acc_expr)
        || !exact::is_native_i64_operand(codegen, k_expr)
        || !exact::is_native_i64_operand(codegen, v_expr)
    {
        return None;
    }
    if super::inf::uses_big_int(codegen, div_expr) {
        return None;
    }
    Some(MatchedUpdate {
        mod_expr,
        inner_expr,
        mul_expr,
        acc_expr,
        k_expr,
        v_expr,
        plan: BoundedAccPlan {
            acc_def,
            divisor,
            is_sub,
            mul_on_left,
            acc_on_left,
        },
    })
}

struct DisqualifyPaths<'a> {
    disqualified: &'a mut FxHashSet<DefId>,
}

impl HirVisitor for DisqualifyPaths<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Path(def) = expr.kind {
            self.disqualified.insert(def);
        }
        walk_expr(self, expr);
    }
}

struct Candidate {
    mod_id: HirId,
    k_range: Range,
    v_range: Range,
    plan: BoundedAccPlan,
}

struct AccCollector<'c, 'a> {
    codegen: &'c GoCodegen<'a>,
    immut_ranges: FxHashMap<DefId, Range>,
    mut_inits: FxHashMap<DefId, Range>,
    candidates: FxHashMap<DefId, Vec<Candidate>>,
    disqualified: FxHashSet<DefId>,
}

impl AccCollector<'_, '_> {
    fn disqualify_paths(&mut self, expr: &HirExpression) {
        let mut visitor = DisqualifyPaths {
            disqualified: &mut self.disqualified,
        };
        visitor.visit_expr(expr);
    }

    fn record_local(&mut self, local: &HirLocal) {
        if local.is_await || local.runtime_provided || local.size.is_decl() {
            self.disqualified.insert(local.def_id);
            return;
        }
        let Some(init) = &local.init else {
            self.disqualified.insert(local.def_id);
            return;
        };
        if !local.mutable {
            if let Some(range) = expr_range(self.codegen, init, &self.immut_ranges, MAX_RANGE_DEPTH)
            {
                let range = local
                    .ty
                    .and_then(|ty| type_range(self.codegen, ty))
                    .and_then(|ty_r| intersect(range, ty_r))
                    .unwrap_or(range);
                self.immut_ranges.insert(local.def_id, range);
            }
            return;
        }
        if let Some(ty) = local.ty
            && is_plain_trapping_i64(self.codegen, ty)
            && let Some(init_range) =
                expr_range(self.codegen, init, &self.immut_ranges, MAX_RANGE_DEPTH)
            && fits_i64(init_range)
        {
            self.mut_inits.insert(local.def_id, init_range);
        } else {
            self.disqualified.insert(local.def_id);
        }
    }
}

impl HirVisitor for AccCollector<'_, '_> {
    fn visit_block(&mut self, block: &HirBlock) {
        walk_block(self, block);
    }

    fn visit_stmt(&mut self, stmt: &HirStatement) {
        match &stmt.kind {
            HirStatementKind::Local(local) => {
                if let Some(init) = &local.init {
                    self.visit_expr(init);
                }
                self.record_local(local);
            }
            HirStatementKind::IncDec(inc_dec) => {
                self.disqualify_paths(&inc_dec.target);
                self.visit_expr(&inc_dec.target);
            }
            _ => walk_stmt(self, stmt),
        }
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::Assign(lhs, rhs) => {
                if let HirExpressionKind::Path(def) = lhs.kind {
                    if let Some(matched) = match_mul_add_mod(self.codegen, def, rhs)
                        && let Some(k_range) = expr_range(
                            self.codegen,
                            matched.k_expr,
                            &self.immut_ranges,
                            MAX_RANGE_DEPTH,
                        )
                        && let Some(v_range) = expr_range(
                            self.codegen,
                            matched.v_expr,
                            &self.immut_ranges,
                            MAX_RANGE_DEPTH,
                        )
                    {
                        self.candidates.entry(def).or_default().push(Candidate {
                            mod_id: matched.mod_expr.id,
                            k_range,
                            v_range,
                            plan: matched.plan,
                        });
                    } else {
                        self.disqualified.insert(def);
                    }
                    self.visit_expr(rhs);
                } else {
                    self.visit_expr(lhs);
                    self.visit_expr(rhs);
                }
            }
            HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } => {
                self.disqualify_paths(target);
                self.visit_expr(target);
                self.visit_expr(source);
                if let Some(recovery) = recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::ShapedConversionAssign(shaped) => {
                self.disqualify_paths(&shaped.target);
                self.visit_expr(&shaped.target);
                self.visit_expr(&shaped.source);
                if let Some(recovery) = &shaped.recovery {
                    self.visit_expr(recovery);
                }
            }
            HirExpressionKind::CopyInto { target, value } => {
                self.disqualify_paths(target);
                self.visit_expr(target);
                self.visit_expr(value);
            }
            HirExpressionKind::Ref(_, inner) => {
                self.disqualify_paths(inner);
                self.visit_expr(inner);
            }
            HirExpressionKind::Closure(..) => {
                self.disqualify_paths(expr);
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let sig = callee.ty.and_then(|ty| {
                    match normalize_receiver_type(self.codegen.types.get(ty), self.codegen.types) {
                        Type::Func(sig) => Some(sig),
                        _ => None,
                    }
                });
                for (idx, arg) in args.iter().enumerate() {
                    let mut_param = sig.is_some_and(|sig| {
                        sig.params
                            .get(idx)
                            .is_some_and(|param| self.codegen.is_mut_pointer_sig_param(param))
                    });
                    if mut_param
                        || matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own))
                    {
                        self.disqualify_paths(&arg.expr);
                    }
                }
                walk_expr(self, expr);
            }
            HirExpressionKind::MethodCall(recv, _, _, args, _) => {
                if matches!(recv.kind, HirExpressionKind::Path(_)) {
                    self.disqualify_paths(recv);
                }
                for arg in args {
                    if matches!(arg.marker, Some(HirArgMarker::Mut | HirArgMarker::Own)) {
                        self.disqualify_paths(&arg.expr);
                    }
                }
                walk_expr(self, expr);
            }
            _ => walk_expr(self, expr),
        }
    }
}

/// Analyze one function or entry block and return the `mod_expr` `HirId`s whose
/// multiply-add-modulo accumulator update is proven to stay in native `int64`.
pub(crate) fn analyze_block(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
) -> FxHashMap<HirId, BoundedAccPlan> {
    let mut collector = AccCollector {
        codegen,
        immut_ranges: FxHashMap::default(),
        mut_inits: FxHashMap::default(),
        candidates: FxHashMap::default(),
        disqualified: FxHashSet::default(),
    };
    collector.visit_block(block);

    let mut approved = FxHashMap::default();
    for (def, updates) in collector.candidates {
        if collector.disqualified.contains(&def) {
            continue;
        }
        let Some(&init_range) = collector.mut_inits.get(&def) else {
            continue;
        };
        let mut acc_range = init_range;
        for update in &updates {
            let Some(rem) = rem_range_const(update.plan.divisor) else {
                acc_range = (I64_MIN, I64_MAX);
                break;
            };
            acc_range = hull(acc_range, rem);
        }
        if !fits_i64(acc_range) {
            continue;
        }
        let all_fit = updates.iter().all(|update| {
            if !fits_i64(update.k_range) || !fits_i64(update.v_range) {
                return false;
            }
            let Some(prod) = mul_range(acc_range, update.k_range) else {
                return false;
            };
            if !fits_i64(prod) {
                return false;
            }
            let sum = if update.plan.is_sub {
                sub_range(prod, update.v_range)
            } else {
                add_range(prod, update.v_range)
            };
            sum.is_some_and(fits_i64)
        });
        if all_fit {
            for update in updates {
                approved.insert(update.mod_id, update.plan);
            }
        }
    }
    approved
}

fn format_i64_operand(value: i64) -> String {
    if value < 0 {
        format!("({value})")
    } else {
        value.to_string()
    }
}

/// Emit a proven bounded `acc ← (acc * k ± v) % d` assignment RHS in native
/// signed `int64` with floor remainder adjustment.
pub(crate) fn try_generate_assign_value(
    codegen: &GoCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Path(acc_def) = lhs.kind else {
        return Ok(false);
    };
    let Some(target_ty) = lhs.ty else {
        return Ok(false);
    };
    let Some(target) = exact::shape_of_type_id(codegen, target_ty).filter(|shape| {
        shape.width == NumericWidth::I64 && shape.signed() && shape.policy == Policy::Trapping
    }) else {
        return Ok(false);
    };
    let Some(plan) = codegen.bounded_acc_plan(rhs, acc_def) else {
        return Ok(false);
    };
    let mod_expr = peel_implicit_i64_store(codegen, rhs);
    let Some(matched) = match_mul_add_mod(codegen, acc_def, mod_expr) else {
        return Ok(false);
    };
    if codegen.hoisted_snapshot(rhs).is_some()
        || codegen.hoisted_snapshot(matched.mod_expr).is_some()
        || codegen.hoisted_snapshot(matched.inner_expr).is_some()
        || codegen.hoisted_snapshot(matched.mul_expr).is_some()
    {
        return Ok(false);
    }
    emit_bounded_mul_add_mod(codegen, &matched, target, plan, writer)?;
    Ok(true)
}

fn emit_bounded_mul_add_mod(
    codegen: &GoCodegen<'_>,
    matched: &MatchedUpdate<'_>,
    target: IntShape,
    plan: BoundedAccPlan,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ret_ty = target.go_type();
    writer.write(&format!("func() {ret_ty} {{ "));

    let k_const = const_i64_literal(matched.k_expr);
    let write_bind =
        |name: &str, expr: &HirExpression, w: &mut CodeWriter| -> Result<(), CodegenError> {
            w.write(&format!("{name} := int64("));
            generate_narrowed_use_expr(codegen, expr, w)?;
            w.write("); ");
            Ok(())
        };

    // Bind operands in exact source evaluation order.
    let k_term = match k_const {
        Some(value) => format_i64_operand(value),
        None => "__k".to_owned(),
    };
    if plan.mul_on_left {
        if plan.acc_on_left {
            write_bind("__a", matched.acc_expr, writer)?;
            if k_const.is_none() {
                write_bind("__k", matched.k_expr, writer)?;
            }
        } else {
            if k_const.is_none() {
                write_bind("__k", matched.k_expr, writer)?;
            }
            write_bind("__a", matched.acc_expr, writer)?;
        }
        write_bind("__v", matched.v_expr, writer)?;
    } else {
        write_bind("__v", matched.v_expr, writer)?;
        if plan.acc_on_left {
            write_bind("__a", matched.acc_expr, writer)?;
            if k_const.is_none() {
                write_bind("__k", matched.k_expr, writer)?;
            }
        } else {
            if k_const.is_none() {
                write_bind("__k", matched.k_expr, writer)?;
            }
            write_bind("__a", matched.acc_expr, writer)?;
        }
    }

    let prod = if plan.acc_on_left {
        format!("__a*{k_term}")
    } else {
        format!("{k_term}*__a")
    };
    let inner = match (plan.mul_on_left, plan.is_sub) {
        (true, false) => format!("{prod} + __v"),
        (true, true) => format!("{prod} - __v"),
        (false, false) => format!("__v + {prod}"),
        (false, true) => return Ok(()),
    };
    let d_lit = format_i64_operand(plan.divisor);
    let adjust = if plan.divisor > 0 {
        format!("if __r < 0 {{ __r += {d_lit} }}")
    } else {
        format!("if __r > 0 {{ __r += {d_lit} }}")
    };
    writer.write(&format!("__r := ({inner}) % {d_lit}; {adjust}; "));
    if target.bare {
        writer.write("return int(__r) }()");
    } else {
        writer.write("return __r }()");
    }
    Ok(())
}

/// Helper for `GoCodegen::bounded_acc_plan`.
pub(crate) fn unwrap_mod_id(codegen: &GoCodegen<'_>, rhs: &HirExpression) -> HirId {
    peel_implicit_i64_store(codegen, rhs).id
}
