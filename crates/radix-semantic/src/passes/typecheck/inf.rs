//! Recognition of unbounded integers and insertion of bounded-to-`inf` HIR widening.
//!
//! Expression and store checking supply a checked expression, its synthesized type, and a
//! destination slot from the checker's type arena. `inf` is represented as
//! `SizedNumeric(Numerus, Inf)`, not as a bounded interval. Range joins live in
//! `integer_range.rs`, store narrowing in `store.rs`, and explicit conversions in `convert.rs`.
//!
//! Widening preserves the original expression ID, span, and bounded type on the operand;
//! the new outer `Widen` gets a fresh module-local ID and the `inf` type. This makes the
//! source and target types explicit for later HIR consumers and MIR lowering, without a
//! conversion side table. Foldable integer constants instead take their slot's type by
//! exact value, and an existing `Widen` is never wrapped again here.
//!
//! These helpers assume coherent HIR and checker-local types. They mutate HIR and may
//! intern `inf` or advance the HIR ID allocator, but emit no diagnostics and do no I/O.
//! A non-applicable widening returns `None`; assignment checking remains the caller's job.

use super::TypeChecker;
use super::integer_range::const_int_exact;
use super::ops::IntFamily;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_types::{Type, TypeId};

impl TypeChecker<'_> {
    /// Recognize `inf` after resolving substitutions, aliases, and outer access markers.
    ///
    /// `ty` must belong to this checker's arena. An unresolved hole or any other type
    /// returns `false`; this query does not solve holes or report an error.
    pub(super) fn is_inf_type(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, resolved) = self.types.peel_access_marker(resolved);
        radix_types::numeric_width::is_unbounded_integer_type(self.types, resolved)
    }

    /// Recognize a direct `inf` slot or one outer `Option` whose payload is `inf`.
    ///
    /// Aliases, substitutions, and outer access markers are peeled as for `is_inf_type`.
    /// Arbitrary unions containing `inf` and nested optionals are not accepted here.
    fn is_inf_slot(&self, slot_ty: TypeId) -> bool {
        if self.is_inf_type(slot_ty) {
            return true;
        }
        let resolved = self.resolve_inferred_type(slot_ty);
        match self.types.get(self.types.peel_access_marker(resolved).1) {
            Type::Option(inner) => self.is_inf_type(*inner),
            _ => false,
        }
    }

    /// Select `inf` only for a bounded plain-integer source entering an `inf` slot.
    ///
    /// `store_int_slot` supplies the bounded-source test and excludes `inf` itself.
    /// Policy words, foldable integer constants, and existing widening nodes return
    /// `None`. A successful query interns the target type but does not change `expr`.
    fn inf_widening_target(
        &mut self,
        expr: &HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        if matches!(expr.kind, HirExpressionKind::Widen { .. }) || const_int_exact(expr).is_some() {
            return None;
        }
        let (_, source) = self.store_int_slot(ty)?;
        if source.family != IntFamily::Plain || !self.is_inf_slot(slot_ty) {
            return None;
        }
        Some(self.inf_type())
    }

    /// Make an applicable bounded-to-`inf` slot conversion explicit in checked HIR.
    ///
    /// The caller supplies the expression's synthesized type as `ty`, not the slot's
    /// unified type, and an initialized fresh-HIR-ID allocator for the same module.
    /// On `Some(inf)`, the operand retains the original ID and span, `operand.ty`
    /// equals `from`, and the fresh wrapper's type equals `to`. An optional `inf`
    /// slot still produces an `inf` wrapper, not an optional wrapper.
    ///
    /// `None` leaves `expr` unchanged and emits no diagnostic. Neither outcome proves
    /// that the surrounding store or access mode is legal; callers check those separately.
    pub(super) fn widen_into_inf(
        &mut self,
        expr: &mut HirExpression,
        ty: TypeId,
        slot_ty: TypeId,
    ) -> Option<TypeId> {
        let to = self.inf_widening_target(expr, ty, slot_ty)?;
        let from = self.resolve_inferred_type(ty);
        // Preserve the authored node's identity under the synthetic conversion. The
        // temporary recovery kind only makes moving the original kind out possible.
        let operand = HirExpression {
            id: expr.id,
            kind: std::mem::replace(&mut expr.kind, HirExpressionKind::Error),
            ty: Some(from),
            span: expr.span,
        };
        expr.id = self.fresh_hir_id();
        expr.kind = HirExpressionKind::Widen {
            operand: Box::new(operand),
            from,
            to,
        };
        expr.ty = Some(to);
        Some(to)
    }
}
