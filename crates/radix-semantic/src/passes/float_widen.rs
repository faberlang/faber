//! Post-typecheck widening of narrow-float host arithmetic: compute in `f64`, round once at the store.
//!
//! Operator ruling 2026-11-21: on the host a float expression computes in `f64` and rounds once,
//! where its value lands in a typed slot. `f64` is the ceiling, so an `f64` expression still
//! rounds at `f64` after each operation and is never touched here. Kernels keep their declared
//! width after every operation; this pass never rewrites a kernel body.
//!
//! This pass owns the host rewrite for every executable route, so no backend repeats it. It reads
//! typed HIR and rewrites each maximal tree of narrow-float arithmetic (`f16`, `bf16`, `f32`):
//! binary `+ - * / % ÷`, unary negation, and the scalar math methods (`sqrt`, `exp`, `sin`, ...,
//! `atan2`). Inside a rewritten tree every node is typed `f64`, each leaf operand is lifted by an
//! exact `↦ f64` conversion, and the tree root is wrapped in one `↦ <declared type>` conversion.
//! That conversion is the store: the same HIR a user would write by hand, so every backend that
//! lowers an authored `↦` lowers the rewrite.
//!
//! What counts as a store is every position that consumes an `f32`-typed value: declarations,
//! assignments, field and element stores, call and method arguments, returns, `print` operands,
//! method receivers, conversions and any non-arithmetic parent. The one exception is an ordering
//! or equality comparison (`< > <= >= == !=`): its operands are compared as the exact `f64`
//! values, with no rounding step between the arithmetic and the comparison. Tolerance comparisons
//! (`≈`, `≅`) and range tests are ordinary consumers and round their operands first.
//!
//! A tree is rewritten only where rounding once differs from rounding per operation. A single
//! `+ - * / % ÷` is already identical in both models (binary64 carries a binary32, binary16 or
//! bfloat16 operation without double-rounding error), and every backend already computes a lone
//! math method on a narrow float in `f64` before rounding back, so those stay untouched and keep
//! their existing shape in every target. Two or more rounding operations (a math method counts
//! as one) are rewritten. Negation and `absolutum` are exact and never force a rewrite.
//!
//! Left alone by design: functions that may be lowered for a device (kernel entries, composition
//! fragments, shader stages, and the proven eligible helpers a device body demands) keep
//! per-operation rounding, because a device variant lowers its body at the declared width; trees
//! whose operands are `trapping`/`saturating`/`wrapping` float
//! cells; and callables generic over the float type, whose arithmetic is typed by a parameter here
//! and only becomes `f32` at instantiation. Callers decide which targets run the pass: Faber
//! re-emission and FHIR serialization keep authored expressions.

use handroll::FxHashSet;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_program};
use radix_hir::{
    DefId, HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirMethod, HirModule, HirUnOp,
};
use radix_lexer::Interner;
use radix_types::{MirMathFunction, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Rewrite narrow-float host arithmetic in `hir` to compute in `f64` and round once.
///
/// `device_callables` are definitions that may also be lowered as device callables: the proven
/// eligible helpers a device body demands, AIR-lane functions, and manifest-bound graphics stages
/// the driver resolves from the target's binding manifest. Their bodies keep per-operation
/// rounding; a proven helper no device body demands is widened like any host function, and a
/// helper MIR's representation guard leaves without a device variant keeps per-operation rounding
/// as the residual of this HIR-only view. This pass inspects no manifest; kernel entries are
/// recognized from
/// the function flags. The caller must supply successfully typechecked HIR with its own arenas,
/// and must not call this for
/// source-preserving targets. Only expression kinds change; ids of rewritten roots and operands
/// are kept, and new nodes take fresh ids above the module's high-water mark. Declined trees are
/// walked for nested trees. A second call finds only `f64`-typed arithmetic and changes nothing.
///
/// # Panics
///
/// May panic if a visited type is out of bounds in `types`.
pub fn widen(
    hir: &mut HirModule,
    types: &mut TypeTable,
    interner: &Interner,
    device_callables: &FxHashSet<DefId>,
) {
    let mut high_water = HighWater(0);
    walk_program(&mut high_water, hir);
    let wide = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let mut pass = Widen {
        types,
        interner,
        device_callables,
        wide,
        next_id: high_water.0.saturating_add(1),
    };
    pass.visit_program_mut(hir);
}

/// Largest ordinary expression id, ignoring the synthesized sentinels near `u32::MAX`.
struct HighWater(u32);

impl HighWater {
    fn note(&mut self, id: HirId) {
        if id.0 < SENTINEL_FLOOR {
            self.0 = self.0.max(id.0);
        }
    }
}

/// Ids at or above this value are sentinels, never produced by the lowering counter.
const SENTINEL_FLOOR: u32 = 0xF000_0000;

impl HirVisitor for HighWater {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.note(expr.id);
        walk_expr(self, expr);
    }
}

/// How many operations of a narrow-float arithmetic tree round: `+ - * / % ÷` and the math
/// methods count one each; negation and `absolutum` are exact and count none.
#[derive(Clone, Copy, Default)]
struct TreeInfo {
    operations: u32,
}

impl TreeInfo {
    /// Rounding once differs from rounding per operation only past one rounding operation.
    fn needs_store_rewrite(self) -> bool {
        self.operations >= 2
    }

    /// A comparison operand with any rounding operation compares unrounded.
    fn changes_comparison(self) -> bool {
        self.operations >= 1
    }

    fn join(self, other: Self) -> Self {
        Self {
            operations: self.operations + other.operations,
        }
    }
}

struct Widen<'a> {
    types: &'a mut TypeTable,
    interner: &'a Interner,
    device_callables: &'a FxHashSet<DefId>,
    /// The `f64` type every rewritten interior node carries.
    wide: TypeId,
    /// Next unused expression id.
    next_id: u32,
}

impl Widen<'_> {
    fn fresh_id(&mut self) -> HirId {
        let id = HirId(self.next_id);
        self.next_id += 1;
        id
    }

    /// The narrow float width of `ty` (`f16`, `bf16`, `f32`), `None` for `f64`, policy cells and
    /// every non-float type. Aliases and access markers are peeled.
    fn narrow_width(&self, ty: Option<TypeId>) -> Option<NumericWidth> {
        let (_, peeled) = self.types.peel_access_marker(ty?);
        match self.types.get(peeled) {
            Type::SizedNumeric(Primitive::Float, width)
                if matches!(
                    width,
                    NumericWidth::F16
                        | NumericWidth::BF16
                        | NumericWidth::F32
                        | NumericWidth::FloatBits(_)
                ) =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    fn is_narrow(&self, expr: &HirExpression) -> bool {
        self.narrow_width(expr.ty).is_some()
    }

    /// How many rounding operations a scalar math method counts: none for `absolutum`, one for
    /// every other recognized method, `None` for a method that is not scalar float math.
    fn math_operations(&self, name: radix_lexer::Symbol, argument_count: usize) -> Option<u32> {
        let name = self.interner.resolve(name);
        if matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(name),
            Some(
                radix_intrinsics::IntrinsicId::Atan2
                    | radix_intrinsics::IntrinsicId::Hypot
                    | radix_intrinsics::IntrinsicId::Ldexp
            )
        ) {
            return (argument_count == 1).then_some(1);
        }
        if matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(name),
            Some(radix_intrinsics::IntrinsicId::Fma)
        ) {
            return (argument_count == 2).then_some(1);
        }
        if argument_count != 0 {
            return None;
        }
        Some(match MirMathFunction::from_latin_name(name)? {
            MirMathFunction::Abs => 0,
            _ => 1,
        })
    }

    /// Cost of `expr` when it is a narrow-float arithmetic node whose operands are all narrow
    /// floats; `None` for a leaf (any other expression).
    fn tree_info(&self, expr: &HirExpression) -> Option<TreeInfo> {
        if !self.is_narrow(expr) {
            return None;
        }
        match &expr.kind {
            HirExpressionKind::Binary(
                HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod,
                lhs,
                rhs,
            ) if self.is_narrow(lhs) && self.is_narrow(rhs) => {
                let own = TreeInfo { operations: 1 };
                Some(own.join(self.child_info(lhs)).join(self.child_info(rhs)))
            }
            HirExpressionKind::Unary(HirUnOp::Neg, operand) if self.is_narrow(operand) => {
                Some(self.child_info(operand))
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if type_args.is_empty()
                    && self.is_narrow(receiver)
                    && args
                        .iter()
                        .all(|arg| self.is_narrow(&arg.expr) && !arg.spread) =>
            {
                let operations = self.math_operations(*name, args.len())?;
                let own = TreeInfo { operations };
                let mut info = own.join(self.child_info(receiver));
                for arg in args {
                    info = info.join(self.child_info(&arg.expr));
                }
                Some(info)
            }
            _ => None,
        }
    }

    /// A child contributes its tree, or nothing when it is a leaf.
    fn child_info(&self, expr: &HirExpression) -> TreeInfo {
        self.tree_info(expr).unwrap_or_default()
    }

    /// Wrap `expr` in a conversion to `target`, giving the wrapper a fresh id and leaving the
    /// wrapped node its own (the shape typecheck gives an implicit store node).
    fn convert(&mut self, expr: &mut HirExpression, target: TypeId) {
        let source = HirExpression {
            id: expr.id,
            kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
            ty: expr.ty,
            span: expr.span,
        };
        expr.id = self.fresh_id();
        expr.kind = HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        };
        expr.ty = Some(target);
    }

    /// Retype the arithmetic tree rooted at `expr` to `f64`, lifting every leaf operand exactly.
    fn widen_tree(&mut self, expr: &mut HirExpression) {
        match &mut expr.kind {
            HirExpressionKind::Binary(_, lhs, rhs) => {
                self.widen_operand(lhs);
                self.widen_operand(rhs);
            }
            HirExpressionKind::Unary(_, operand) => self.widen_operand(operand),
            HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
                self.widen_operand(receiver);
                for arg in args {
                    self.widen_operand(&mut arg.expr);
                }
            }
            _ => return,
        }
        expr.ty = Some(self.wide);
    }

    /// One operand of a widened node: a nested tree widens in place, a leaf is lifted to `f64`.
    fn widen_operand(&mut self, operand: &mut HirExpression) {
        if self.tree_info(operand).is_some() {
            self.widen_tree(operand);
        } else if self.is_narrow(operand) {
            let wide = self.wide;
            self.convert(operand, wide);
        }
    }

    /// Widen the tree at `expr` and round it once into the type it had.
    fn store_rewrite(&mut self, expr: &mut HirExpression) {
        let declared = expr.ty;
        self.widen_tree(expr);
        if let Some(declared) = declared {
            self.convert(expr, declared);
        }
    }

    /// The operands of an ordering or equality comparison, when one is a tree that rounds.
    fn rewrite_comparison(&mut self, expr: &mut HirExpression) -> bool {
        let HirExpressionKind::Binary(
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq,
            lhs,
            rhs,
        ) = &mut expr.kind
        else {
            return false;
        };
        let rounds = |this: &Self, operand: &HirExpression| {
            this.tree_info(operand)
                .is_some_and(TreeInfo::changes_comparison)
        };
        if !(rounds(self, lhs) || rounds(self, rhs)) {
            return false;
        }
        self.widen_operand(lhs);
        self.widen_operand(rhs);
        true
    }

    /// Whether a function body must keep kernel (per-operation) rounding.
    fn keeps_device_rounding(&self, def_id: DefId, function: &HirFunction) -> bool {
        function.is_kernel || self.device_callables.contains(&def_id)
    }
}

impl HirVisitorMut for Widen<'_> {
    fn visit_item_mut(&mut self, item: &mut HirItem) {
        if let HirItemKind::Function(function) = &item.kind
            && (function.field_walk_template || self.keeps_device_rounding(item.def_id, function))
        {
            return;
        }
        radix_hir::visit::walk_item_mut(self, item);
    }

    fn visit_method_mut(&mut self, method: &mut HirMethod) {
        if self.keeps_device_rounding(method.def_id, &method.func) {
            return;
        }
        radix_hir::visit::walk_method_mut(self, method);
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if !self.rewrite_comparison(expr)
            && self
                .tree_info(expr)
                .is_some_and(TreeInfo::needs_store_rewrite)
        {
            self.store_rewrite(expr);
        }
        walk_expr_mut(self, expr);
    }
}

#[cfg(test)]
#[path = "float_widen_test.rs"]
mod tests;
