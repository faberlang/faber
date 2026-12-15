//! Operand literal shaping and peer-context propagation for operator checking.
//!
//! Arithmetic, bitwise/shift, and comparison checkers in `ops.rs` and `compare.rs` call
//! this module to typecheck operand pairs while preserving exact host integer constants,
//! shaping written numeric literals against typed peers, and filtering enclosing type
//! expectations by literal family.
//!
//! Inputs are mutable resolved-HIR operands and optional table-local expected/peer types.
//! Checking operands may annotate or recheck HIR nodes and bind inference variables, but
//! these helpers do not select operator result types or perform stores.

use super::numeric::{IntFamily, NumericShape};
use crate::passes::typecheck::{TypeChecker, integer_range};
use crate::{NumericWidth, Primitive, Type, TypeId};
use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral};

impl TypeChecker<'_> {
    /// Check `+ - * / % ÷` operands with exact host integer constants where possible.
    ///
    /// A trapping-integer peer does not force an exact integer constant to its width.
    /// Float, word, bit-word, and inference peers may supply literal context instead.
    /// Device functions use the peer-shaped path. `expected` is an optional enclosing
    /// hint; this returns operand types and annotations, not a validated result pair.
    pub(super) fn check_arithmetic_operands(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        if let Some(target) = expected.and_then(|ty| self.rational_slot(ty)) {
            let lhs_hint = (numeric_literal_family(lhs).is_some()
                || integer_range::is_const_int(lhs))
            .then_some(target);
            let rhs_hint = (numeric_literal_family(rhs).is_some()
                || integer_range::is_const_int(rhs))
            .then_some(target);
            return (
                self.check_expr_with_expected(lhs, lhs_hint),
                self.check_expr_with_expected(rhs, rhs_hint),
            );
        }
        if self.body.posture.is_device_function()
            || self.is_rounding_call_expr(lhs)
            || self.is_rounding_call_expr(rhs)
        {
            return self.check_arithmetic_operands_legacy(lhs, rhs, expected);
        }
        match (
            integer_range::is_const_int(lhs),
            integer_range::is_const_int(rhs),
        ) {
            (true, true) if self.const_pair_is_legacy(expected) => {
                self.check_arithmetic_operands_legacy(lhs, rhs, expected)
            }
            (true, true) => (self.check_const_operand(lhs), self.check_const_operand(rhs)),
            (true, false) => {
                let rhs_ty = self.check_expr(rhs);
                let lhs_ty = self.check_const_arithmetic_peer(lhs, rhs_ty, expected);
                (lhs_ty, rhs_ty)
            }
            (false, true) => {
                let lhs_ty = self.check_expr(lhs);
                let rhs_ty = self.check_const_arithmetic_peer(rhs, lhs_ty, expected);
                (lhs_ty, rhs_ty)
            }
            (false, false) => self.check_arithmetic_operands_legacy(lhs, rhs, expected),
        }
    }

    /// Typecheck an exact host integer constant beside an already-checked arithmetic peer.
    fn check_const_arithmetic_peer(
        &mut self,
        const_expr: &mut HirExpression,
        peer_ty: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        if let Some(ty) = self.bits_peer_literal(const_expr, peer_ty) {
            return ty;
        }
        if self.is_rational_type(peer_ty) {
            return self.check_expr_with_expected(const_expr, Some(peer_ty));
        }
        let peer = self.arith_peer_type(peer_ty);
        self.check_const_beside(const_expr, peer, expected)
    }

    /// Shape numeric literals from a typed peer or enclosing expectation.
    ///
    /// A lone non-literal is checked first so its type can guide the literal even
    /// when it is written on the right. Two literals use the left result to guide
    /// the right. This is typechecking order, not runtime evaluation order; two
    /// non-literals are checked left-to-right. Bit-word literal shaping takes
    /// precedence over generic numeric context.
    fn check_arithmetic_operands_legacy(
        &mut self,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        match (
            self.arithmetic_literal_family(lhs),
            self.arithmetic_literal_family(rhs),
        ) {
            (Some(_), Some(_)) => {
                // When a rounding expression sits beside a float literal (`⌊t⌉ * 2.0`),
                // check the float literal first so `ℤ ↪ ℝ` embeds the rounding call into float
                // rather than defaulting it to `signed` and failing on the float peer.
                if self.is_rounding_call_expr(lhs)
                    && float_literal_tree_family(rhs) == Some(Primitive::Float)
                {
                    let rhs_expected = self.arithmetic_literal_expected(rhs, expected);
                    let rhs_ty = self.check_expr_with_expected(rhs, rhs_expected);
                    let lhs_ty = self.check_legacy_literal_beside_peer(lhs, rhs_ty, expected);
                    return (lhs_ty, rhs_ty);
                }
                let lhs_expected = self.arithmetic_literal_expected(lhs, expected);
                let lhs_ty = self.check_expr_with_expected(lhs, lhs_expected);
                let rhs_ty = if self.is_rounding_call_expr(rhs) {
                    self.check_legacy_literal_beside_peer(rhs, lhs_ty, expected)
                } else {
                    let rhs_expected = self
                        .arithmetic_literal_expected_from_peer(rhs, lhs_ty)
                        .or_else(|| self.arithmetic_literal_expected(rhs, expected));
                    self.check_expr_with_expected(rhs, rhs_expected)
                };
                (lhs_ty, rhs_ty)
            }
            (Some(_), None) => {
                let rhs_ty = self.check_expr(rhs);
                let lhs_ty = self.check_legacy_literal_beside_peer(lhs, rhs_ty, expected);
                (lhs_ty, rhs_ty)
            }
            (None, Some(_)) => {
                let lhs_ty = self.check_expr(lhs);
                let rhs_ty = self.check_legacy_literal_beside_peer(rhs, lhs_ty, expected);
                (lhs_ty, rhs_ty)
            }
            (None, None) => (self.check_expr(lhs), self.check_expr(rhs)),
        }
    }

    /// Shape a written numeric literal (or pure float literal tree) from a
    /// non-literal arithmetic peer or enclosing hint.
    fn check_legacy_literal_beside_peer(
        &mut self,
        literal: &mut HirExpression,
        peer_ty: TypeId,
        expected: Option<TypeId>,
    ) -> TypeId {
        if let Some(ty) = self.bits_peer_literal(literal, peer_ty) {
            return ty;
        }
        let peer = self.arith_peer_type(peer_ty);
        let hint = self
            .arithmetic_literal_expected_from_peer(literal, peer)
            .or_else(|| self.arithmetic_literal_expected(literal, expected));
        let hint = if self.is_rounding_call_expr(literal) {
            self.shape_rounding_hint_for_receiver(literal, hint)
        } else {
            hint
        };
        self.check_expr_with_expected(literal, hint)
    }

    /// Adapt a scalar numeric peer hint to match a shaped rounding receiver's outer container
    /// (`Tensor`/`Vector`/`Matrix`), probing the receiver once (cached in `twin_probed_receiver`)
    /// so `finish_expr_check`'s `unify_expected` sees a matching container shape.
    fn shape_rounding_hint_for_receiver(
        &mut self,
        expr: &mut HirExpression,
        hint: Option<TypeId>,
    ) -> Option<TypeId> {
        let hint_ty = hint?;
        let hint_clean = self.numeric_expected_type(self.resolve_inferred_type(hint_ty));
        if matches!(
            self.types.get(hint_clean),
            Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..)
        ) {
            return Some(hint_ty);
        }
        let recv_ty = self.probe_rounding_receiver_type(expr)?;
        let recv_resolved = self.resolve_inferred_type(recv_ty);
        let (_, recv_payload) = self.types.peel_access_marker(recv_resolved);
        let recv_payload = self.peel_nominal_aliases(recv_payload);
        let target_elem = |recv_elem: TypeId| {
            let recv_elem = self.resolve_inferred_type(recv_elem);
            match self.types.get(hint_clean) {
                Type::Primitive(Primitive::Float)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. } => recv_elem,
                _ => hint_clean,
            }
        };
        match self.types.get(recv_payload).clone() {
            Type::Tensor(elem, shape) => {
                let elem = target_elem(elem);
                Some(self.types.intern(Type::Tensor(elem, shape)))
            }
            Type::Vector(elem, width) => {
                let elem = target_elem(elem);
                Some(self.types.intern(Type::Vector(elem, width)))
            }
            Type::Matrix(elem, shape) => {
                let elem = target_elem(elem);
                Some(self.types.intern(Type::Matrix(elem, shape)))
            }
            _ => Some(hint_ty),
        }
    }

    /// Probe the receiver of a rounding call once (caching in `twin_probed_receiver`) to learn
    /// whether the call is shaped before choosing an expected type.
    fn probe_rounding_receiver_type(&mut self, expr: &mut HirExpression) -> Option<TypeId> {
        match &mut expr.kind {
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                self.probe_rounding_receiver_type(inner)
            }
            HirExpressionKind::MethodCall(receiver, name, type_args, args, _)
                if type_args.is_empty()
                    && args.is_empty()
                    && super::super::intrinsics::is_rounding_method_symbol(self, *name) =>
            {
                let ty = receiver.ty.unwrap_or_else(|| {
                    let ty = self.check_expr(receiver);
                    self.expr_handoff.twin_probed_receiver = Some((receiver.id, ty));
                    ty
                });
                Some(ty)
            }
            _ => None,
        }
    }

    /// Check bitwise/shift operands before bit-word and integer-range admission.
    ///
    /// Host integer constants remain exact where possible, while typed peers can
    /// shape literals. Bit-word peers shape non-shift literals to their bit width;
    /// a bit-word shift count instead remains an integer, not another bit word.
    /// Device functions use the ordinary literal/peer path. `expected` is optional
    /// context, and the returned pair can carry diagnostics or error types.
    pub(super) fn check_integer_operands(
        &mut self,
        op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> (TypeId, TypeId) {
        // A shift count is an integer of any width, never a `bN`.
        let shift = matches!(op, HirBinOp::Shl | HirBinOp::Shr);
        if !self.body.posture.is_device_function()
            && let Some(pair) = self.check_host_integer_operands(shift, lhs, rhs, expected)
        {
            return pair;
        }
        if self.is_uncommitted_whole_number(lhs) && !self.is_uncommitted_whole_number(rhs) {
            let rhs_ty = self.check_expr(rhs);
            let lhs_ty = self.check_integer_literal_beside_peer(shift, lhs, rhs_ty);
            return (lhs_ty, rhs_ty);
        }

        let lhs_ty = self.check_expr(lhs);
        if !shift && let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
            return (lhs_ty, rhs_ty);
        }
        let rhs_ty = if self.is_uncommitted_whole_number(rhs) {
            self.check_integer_literal_with_peer_hint(rhs, lhs_ty)
        } else {
            self.check_expr(rhs)
        };
        (lhs_ty, rhs_ty)
    }

    /// Check host bitwise/shift operands when at least one side is an exact integer constant.
    fn check_host_integer_operands(
        &mut self,
        shift: bool,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> Option<(TypeId, TypeId)> {
        match (
            integer_range::is_const_int(lhs),
            integer_range::is_const_int(rhs),
        ) {
            (true, true) if !self.const_pair_is_legacy(expected) => {
                Some((self.check_const_operand(lhs), self.check_const_operand(rhs)))
            }
            (true, false) => {
                let rhs_ty = self.check_expr(rhs);
                if !shift && let Some(lhs_ty) = self.bits_peer_literal(lhs, rhs_ty) {
                    return Some((lhs_ty, rhs_ty));
                }
                Some((self.check_const_beside(lhs, rhs_ty, expected), rhs_ty))
            }
            (false, true) => {
                let lhs_ty = self.check_expr(lhs);
                let rhs_ty = self.check_host_integer_rhs_const(shift, lhs_ty, rhs, expected);
                Some((lhs_ty, rhs_ty))
            }
            _ => None,
        }
    }

    /// Check a right-hand host integer constant beside a non-constant bitwise/shift peer.
    fn check_host_integer_rhs_const(
        &mut self,
        shift: bool,
        lhs_ty: TypeId,
        rhs: &mut HirExpression,
        expected: Option<TypeId>,
    ) -> TypeId {
        if self.bits_key_of(lhs_ty).is_some() {
            if shift {
                return self.check_expr(rhs);
            }
            if let Some(rhs_ty) = self.bits_peer_literal(rhs, lhs_ty) {
                return rhs_ty;
            }
        }
        self.check_const_beside(rhs, lhs_ty, expected)
    }

    /// Check a numeric literal operand against a non-literal bitwise/shift peer.
    fn check_integer_literal_beside_peer(
        &mut self,
        shift: bool,
        literal: &mut HirExpression,
        peer_ty: TypeId,
    ) -> TypeId {
        if !shift && let Some(ty) = self.bits_peer_literal(literal, peer_ty) {
            return ty;
        }
        self.check_integer_literal_with_peer_hint(literal, peer_ty)
    }

    /// Check a numeric literal with `peer_ty` as hint when `peer_ty` has an integer shape.
    fn check_integer_literal_with_peer_hint(
        &mut self,
        literal: &mut HirExpression,
        peer_ty: TypeId,
    ) -> TypeId {
        if self
            .integer_shape(self.resolve_inferred_type(peer_ty))
            .is_some()
        {
            self.check_expr_with_expected(literal, Some(peer_ty))
        } else {
            self.check_expr(literal)
        }
    }

    /// Check a comparison constant against a decimal peer's exact decimal context.
    ///
    /// `None` means device context, a non-constant expression, a non-decimal peer, or an
    /// integer constant that overflows the peer's narrow decimal carrier (leaving it as an
    /// ordinary integer for exact cross-family comparison). `Some` carries the checked type,
    /// including recovery types accompanied by diagnostics such as decimal literal overflow.
    /// May recheck an already annotated operand to apply context.
    pub(in crate::passes::typecheck) fn check_constant_beside_decimal(
        &mut self,
        expr: &mut HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function()
            || !(is_numeric_literal(expr) || integer_range::is_const_int(expr))
        {
            return None;
        }
        let peer = self.resolve_inferred_type(peer);
        let decimal_ty = self.expected_decimal_slot_type(Some(peer))?;
        if integer_range::is_const_int(expr)
            && !self.const_int_expr_fits_decimal_slot(expr, decimal_ty)
        {
            return None;
        }
        Some(self.check_expr_with_expected(expr, Some(peer)))
    }

    /// Whether an integer-constant expression fits `decimal_ty`'s carrier at every literal
    /// leaf and folded value, so giving it `decimal_ty` as an expected slot will not emit a
    /// spurious decimal-range error when exact cross-family integer comparison applies.
    fn const_int_expr_fits_decimal_slot(&self, expr: &HirExpression, decimal_ty: TypeId) -> bool {
        let format = match self.types.get(decimal_ty) {
            Type::Primitive(Primitive::Decimal) => Some(radix_types::DecimalFormat::D64),
            Type::SizedNumeric(_, width) => width.decimal_format(),
            // A `decimal D` parameter validates literal range per concrete instantiation.
            Type::Param(sym) if self.is_decimal_param_symbol(*sym) => return true,
            _ => None,
        };
        let Some(fmt) = format else {
            return false;
        };
        const_int_fits_decimal_format(expr, fmt)
    }

    /// Check an untyped numeric literal beside a tensor, vector or matrix operand.
    ///
    /// The aggregate's element supplies the literal's expectation, subject to the same
    /// family rule as `literal_numeric_expected_from_peer`, so an integer literal never
    /// adopts a float element. The written value must also fit that element; otherwise
    /// `None` keeps the literal's ordinary typing and adds no diagnostic.
    ///
    /// Unlike `check_constant_beside_decimal`, this applies inside device functions: a
    /// relaxed lane kernel comparing a register against a written constant must type the
    /// constant at lane width rather than at the host default. `None` means no expression
    /// check was performed. May recheck an already annotated operand to apply context.
    pub(in crate::passes::typecheck) fn check_literal_beside_aggregate(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        if !is_numeric_literal(expr) {
            return None;
        }
        let elem = self.scalar_peer_element(peer_ty)?;
        let hint = self.literal_numeric_expected_from_peer(expr, elem)?;
        if !self.literal_value_fits(expr, hint) {
            return None;
        }
        Some(self.check_expr_with_expected(expr, Some(elem)))
    }

    /// Recheck an untyped numeric literal or constant integer beside a numeric-parameter peer.
    ///
    /// Allows `x < 1.0`, `1.0 < x`, `x == 0`, `x ≅ 1.0`, and `x ≈ 1.0` where `x: F`
    /// (`float F`) to adopt `F` and validate the constant against `F`'s admitted widths.
    /// Beside `signed I` / `unsigned U` an integer constant adopts the parameter: a
    /// comparison is not a store, so its value is not capped at definition time.
    pub(in crate::passes::typecheck) fn check_literal_beside_numeric_param(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        if !(is_numeric_literal(expr) || integer_range::is_const_int(expr)) {
            return None;
        }
        let peer_resolved = self.resolve_inferred_type(peer_ty);
        let integer_peer = self.is_integer_param_type(peer_resolved);
        if integer_peer && !integer_range::is_const_int(expr) {
            return None;
        }
        if !(integer_peer || self.is_float_param_type(peer_resolved)) {
            return None;
        }
        let hint = self.numeric_expected_type(peer_resolved);
        Some(self.check_expr_with_expected(expr, Some(hint)))
    }

    /// Recheck a written float literal beside a plain binary float peer.
    ///
    /// Exact equality compares operand types, so a literal such as `1.0` must adopt
    /// the peer's width (`f32`) rather than keep the default `f64`. Integer and
    /// decimal literals stay independent, preserving the cross-family refusals.
    /// A value that does not fit the peer's width keeps its ordinary typing.
    /// Device bodies keep their existing literal typing.
    pub(in crate::passes::typecheck) fn check_float_literal_beside_plain_float(
        &mut self,
        expr: &mut HirExpression,
        peer_ty: TypeId,
    ) -> Option<TypeId> {
        if self.body.posture.is_device_function() || !is_numeric_literal(expr) {
            return None;
        }
        let peer = self.resolve_inferred_type(peer_ty);
        let shape = self.numeric_shape(peer)?;
        if shape.prim != Primitive::Float || !matches!(shape.family, IntFamily::Plain) {
            return None;
        }
        let hint = self.literal_numeric_expected_from_peer(expr, peer)?;
        if !self.literal_value_fits(expr, hint) {
            return None;
        }
        Some(self.check_expr_with_expected(expr, Some(hint)))
    }

    /// Whether a written numeric literal's value fits `hint`'s numeric width.
    ///
    /// A float width rejects a magnitude that would round to infinity in that width. An
    /// integer width requires the folded constant to lie in its inclusive range; a value
    /// that cannot be folded as `i128` is not shown to fit. Unbounded and decimal widths
    /// accept the value. `hint` must already carry numeric shape; it must be resolved.
    fn literal_value_fits(&self, expr: &HirExpression, hint: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(hint);
        let Some(shape) = self.numeric_shape(resolved) else {
            return false;
        };
        if matches!(shape.family, IntFamily::FloatParam(_)) {
            return literal_fits_all_binary_floats(expr);
        }
        if matches!(shape.family, IntFamily::DecimalParam(_)) {
            return true;
        }
        let Some(width) = shape.width else {
            return false;
        };
        if width.is_float() {
            return static_float_literal_value(expr)
                .is_none_or(|value| !radix_types::numeric_width::float_overflows(width, value));
        }
        if !width.is_fixed_int() {
            return true;
        }
        integer_range::const_int_exact(expr).is_some_and(|value| width.contains_magnus(&value))
    }

    /// Filter an enclosing type hint for a numeric literal's family.
    ///
    /// `None` means no expectation, not a numeric literal, or no compatible numeric
    /// shape. Accepted hints are stripped of aliases/access markers; written fractional
    /// digits may take decimal context even though their initial family is `Float`.
    /// This does not check literal range or bind inference.
    pub(in crate::passes::typecheck) fn literal_numeric_expected(
        &self,
        expr: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        let expected = self.resolve_inferred_type(expected?);
        if self.is_rounding_call_expr(expr) {
            let clean = self.numeric_expected_type(expected);
            return self.rounding_expected_type(clean);
        }
        if numeric_literal_family(expr).is_some()
            && let Some(target) = self.rational_slot(expected)
        {
            return Some(target);
        }
        let family = numeric_literal_family(expr)?;
        self.numeric_shape(expected)
            .filter(|shape| literal_joins_shape(expr, family, *shape))
            .map(|_| self.numeric_expected_type(expected))
    }

    /// Derive a compatible numeric literal hint from an already-checked peer.
    ///
    /// Uses the same family test and carrier stripping as `literal_numeric_expected`.
    /// `None` means the peer cannot supply context, not an operand error. This query
    /// does not bind inference, although resolving an existing substitution can
    /// compress the checker's substitution chain.
    pub(in crate::passes::typecheck) fn literal_numeric_expected_from_peer(
        &self,
        expr: &HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        let peer = self.resolve_inferred_type(peer);
        if self.is_rounding_call_expr(expr) {
            let clean = self.numeric_expected_type(peer);
            return self.rounding_expected_type(clean);
        }
        if self.is_rational_type(peer) && numeric_literal_family(expr).is_some() {
            return Some(peer);
        }
        let family = numeric_literal_family(expr)?;
        self.numeric_shape(peer)
            .filter(|shape| literal_joins_shape(expr, family, *shape))
            .map(|_| self.numeric_expected_type(peer))
    }

    /// Accept a scalar numeric expectation or a shaped container with a numeric element
    /// as context for an uncommitted whole-number rounding expression.
    fn rounding_expected_type(&self, clean: TypeId) -> Option<TypeId> {
        if self.numeric_shape(clean).is_some()
            || matches!(
                self.types.get(clean),
                Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
            )
        {
            return Some(clean);
        }
        match self.types.get(clean) {
            Type::Tensor(elem, _) | Type::Vector(elem, _) | Type::Matrix(elem, _) => {
                let elem_clean = self.numeric_expected_type(self.resolve_inferred_type(*elem));
                if self.numeric_shape(elem_clean).is_some()
                    || matches!(
                        self.types.get(elem_clean),
                        Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
                    )
                {
                    Some(clean)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether `expr` is a rounding glyph or method call (scalar or shaped, including unary `-`).
    pub(in crate::passes::typecheck) fn is_rounding_call_expr(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::MethodCall(_, name, type_args, args, _)
                if type_args.is_empty() && args.is_empty() =>
            {
                super::super::intrinsics::is_rounding_method_symbol(self, *name)
            }
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                self.is_rounding_call_expr(inner)
            }
            _ => false,
        }
    }

    /// Whether `expr` behaves as an uncommitted whole number (`ℤ ↪ ℝ`): either a written
    /// numeric literal or a scalar rounding expression.
    pub(in crate::passes::typecheck) fn is_uncommitted_whole_number(
        &self,
        expr: &HirExpression,
    ) -> bool {
        is_numeric_literal(expr) || self.is_rounding_call_expr(expr)
    }

    /// Classify an uncommitted whole number, written numeric literal, or pure
    /// float literal tree (`lit + 0.0`, `-(lit + 0.0)`, …) for arithmetic
    /// contextual width propagation.
    fn arithmetic_literal_family(&self, expr: &HirExpression) -> Option<Primitive> {
        self.whole_or_literal_family(expr)
            .or_else(|| float_literal_tree_family(expr))
    }

    /// Filter an enclosing type hint for an arithmetic literal or pure float
    /// literal tree.
    ///
    /// Unwraps `Option(T)` for float literal trees (so `let f32 ∪ none x ← lit + 0.0 + 0.0`
    /// keeps `f32`) and unwraps `PolicyFloat` / `RangedFloat` to its bare float
    /// width for compound literal trees (whose arithmetic produces bare `W`
    /// before the outer store checks or clamps it).
    fn arithmetic_literal_expected(
        &mut self,
        expr: &HirExpression,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        if let Some(hint) = self.literal_numeric_expected(expr, expected) {
            return Some(hint);
        }
        let expected = self.resolve_inferred_type(expected?);
        let unwrapped = match self.types.get(expected) {
            Type::Option(inner) => self.resolve_inferred_type(*inner),
            _ => expected,
        };
        let family = float_literal_tree_family(expr)?;
        if self.is_rational_type(unwrapped) {
            return Some(unwrapped);
        }
        let shape = self
            .numeric_shape(unwrapped)
            .filter(|shape| literal_joins_shape(expr, family, *shape))?;
        let clean = self.numeric_expected_type(unwrapped);
        if !is_numeric_literal(expr)
            && matches!(
                self.types.get(clean),
                Type::PolicyFloat(_, _) | Type::RangedFloat { .. }
            )
            && let Some(width) = shape.width
        {
            return Some(self.bare_float_type(width));
        }
        Some(clean)
    }

    /// Derive a compatible arithmetic literal or pure float literal tree hint
    /// from an already-checked peer.
    fn arithmetic_literal_expected_from_peer(
        &mut self,
        expr: &HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        if let Some(hint) = self.literal_numeric_expected_from_peer(expr, peer) {
            return Some(hint);
        }
        self.arithmetic_literal_expected(expr, Some(peer))
    }

    /// Classify an uncommitted whole number or written numeric literal for peer propagation.
    fn whole_or_literal_family(&self, expr: &HirExpression) -> Option<Primitive> {
        if self.is_rounding_call_expr(expr) {
            Some(Primitive::Int)
        } else {
            numeric_literal_family(expr)
        }
    }

    /// Remove one access marker and surrounding aliases for numeric literal context.
    ///
    /// The caller must resolve substitutions first and decide whether the result is
    /// numeric; this function returns other carriers unchanged and binds no holes.
    pub(in crate::passes::typecheck) fn numeric_expected_type(&self, ty: TypeId) -> TypeId {
        // Numeric shape discovery accepts access-marked places, but literal
        // slot inference (for example, `expected_decimal_slot_type`) needs the
        // value type beneath a `mut`/`ref` parameter marker. Treat a parameter
        // place like a local of the same declared numeric type.
        let (_, ty) = self.types.peel_access_marker(ty);
        match self.types.get(ty) {
            Type::Alias(_, target) => self.numeric_expected_type(*target),
            _ => ty,
        }
    }
}

/// Whether a written literal fits every binary float width admitted by a `float F` param.
fn literal_fits_all_binary_floats(expr: &HirExpression) -> bool {
    const BINARY_FLOATS: [NumericWidth; 4] = [
        NumericWidth::F16,
        NumericWidth::BF16,
        NumericWidth::F32,
        NumericWidth::F64,
    ];
    if let Some(value) = static_float_literal_value(expr) {
        return BINARY_FLOATS
            .iter()
            .all(|&w| !radix_types::numeric_width::float_overflows(w, value));
    }
    if let Some(value) = integer_range::const_int_value(expr) {
        return BINARY_FLOATS
            .iter()
            .all(|&w| radix_types::float_holds_integer(w, value));
    }
    true
}

/// Recognize written integer/floating literals, including repeated unary negation.
///
/// Does not evaluate constant expressions or treat an ascription, conversion, path,
/// or other wrapper as a literal. Used for contextual typing, not constant folding.
pub(in crate::passes::typecheck) fn is_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::BigInt(_)
            | HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        // A negated literal (`-1.0`) is still a literal for propagation purposes.
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => is_numeric_literal(inner),
        _ => false,
    }
}

/// The value of a written float literal, folded through a leading minus.
///
/// `None` means the expression is not a syntactic float literal; infinite and NaN
/// literals reach the caller as values. Used only to decide whether a literal fits a
/// float element, not for general constant folding.
pub(super) fn static_float_literal_value(expr: &HirExpression) -> Option<f64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::INFINITY),
        HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::NEG_INFINITY),
            HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
            HirExpressionKind::Literal(
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
            ) => Some(-*value),
            _ => None,
        },
        _ => None,
    }
}

/// Test whether a numeric literal's family may take a peer/slot shape.
///
/// Written fractional digits may join a decimal by exact value; an already
/// binary floating literal cannot use that exception. This does not check range.
pub(super) fn literal_joins_shape(
    expr: &HirExpression,
    family: Primitive,
    shape: NumericShape,
) -> bool {
    shape.prim == family || (shape.is_decimal() && is_decimal_text_literal(expr))
}

/// A source-written fractional literal (`0.1`, `-2.5`) or pure fractional
/// literal arithmetic tree (`0.1 + 0.2`): every leaf carries exact digits.
fn is_decimal_text_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::FloatText { .. }) => true,
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => is_decimal_text_literal(inner),
        HirExpressionKind::Binary(
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod,
            lhs,
            rhs,
        ) => is_decimal_text_literal(lhs) && is_decimal_text_literal(rhs),
        _ => false,
    }
}

/// Classify a pure floating-point literal tree (`lit`, `-t`, or binary
/// `+ - * / % ÷` over pure float literal trees) for contextual width
/// propagation so `>= 2`-op literal trees inherit their enclosing float slot
/// instead of defaulting inner subtrees to `f64`.
fn float_literal_tree_family(expr: &HirExpression) -> Option<Primitive> {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => Some(Primitive::Float),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            float_literal_tree_family(inner)
        }
        HirExpressionKind::Binary(
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::TrueDiv
            | HirBinOp::Mod,
            lhs,
            rhs,
        ) => (float_literal_tree_family(lhs) == Some(Primitive::Float)
            && float_literal_tree_family(rhs) == Some(Primitive::Float))
        .then_some(Primitive::Float),
        _ => None,
    }
}

/// Classify written numeric literals for peer/context propagation.
///
/// Integers and big integers yield `Number`; binary floats, widthless non-finite
/// literals, and digit-preserving `FloatText` yield `Float`. Unary negation inherits
/// its operand's family. `None` means another expression shape, even a constant-valued
/// expression; decimal suitability is checked separately by `literal_joins_shape`.
pub(in crate::passes::typecheck) fn numeric_literal_family(
    expr: &HirExpression,
) -> Option<Primitive> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => {
            Some(Primitive::Int)
        }
        HirExpressionKind::Literal(
            HirLiteral::Infinity
            | HirLiteral::NaN
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => Some(Primitive::Float),
        // A negated literal (`-1.0`) inherits the inner literal's family so
        // that peer-type propagation in arithmetic recognizes it.
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => numeric_literal_family(inner),
        _ => None,
    }
}

/// Whether a constant integer expression fits `fmt`'s positive signed carrier cap
/// at every literal leaf and folded value.
fn const_int_fits_decimal_format(expr: &HirExpression, fmt: radix_types::DecimalFormat) -> bool {
    let (_, carrier_max) = fmt.carrier_range();
    let Some(factor) = 10_i128.checked_pow(fmt.scale_u32()) else {
        return false;
    };
    let fits_magnitude = |mag: i128| {
        mag.checked_mul(factor)
            .is_some_and(|carrier| carrier <= carrier_max)
    };
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => fits_magnitude(i128::from(*value)),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
            const_int_fits_decimal_format(inner, fmt)
        }
        HirExpressionKind::Binary(_, lhs, rhs) => {
            const_int_fits_decimal_format(lhs, fmt)
                && const_int_fits_decimal_format(rhs, fmt)
                && integer_range::const_int_value(expr)
                    .and_then(i128::checked_abs)
                    .is_some_and(fits_magnitude)
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "operands_test.rs"]
mod operands_test;
