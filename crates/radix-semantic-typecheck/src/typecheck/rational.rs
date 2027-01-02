//! Semantic typechecking for host-only exact rational values (`rational` / `rationalis`).
//!
//! Covers the phase-1 surface not already handled by literal shaping, exact-source widening,
//! `+ - * / ÷` arithmetic, text/ASCII conversions, and capability refusals:
//! - Braced construction (`rational { numerator ← ..., denominator ← ... }`, `rational {}`,
//!   and copy-with-changes `rational { numerator ← ... } from r`).
//! - Read-only `.numerator` / `.denominator` component projections (`inf`), rejecting writes
//!   with `AssignmentToConstField`.
//! - Refusal of modulo, bitwise, and shift operators (`RationalOperatorRefused`).
//! - Exact value methods, integer exponentiation (negative exponents included), rounding glyphs
//!   (`⌊r⌋`, `⌈r⌉`, `⌊r⌉`) and rounding method twins, and binary extrema (`⊓`, `⊔`).
//! - Strict, relative, and mixed cross-family mathematical comparisons.
//! - Explicit rounding conversions (`rational ↦ int|float|decimal via floor|ceil|trunc|half_even`),
//!   refusing bare narrowing conversions without a rounding hint.

use super::TypeChecker;
use super::ops::IntFamily;
use crate::{NumericWidth, Primitive, SemanticErrorKind, Type, TypeId};
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirBinOp, HirCallArg, HirExpression, HirObjectField, HirObjectKey};
use radix_intrinsics::{IntrinsicId, IntrinsicReceiver};
use radix_lexer::{Span, Symbol};

impl TypeChecker<'_> {
    /// Whether `ty` is an exact integer source accepted for rational components and exponents.
    ///
    /// Admits fixed-width integers, `inf`, `signed`/`unsigned`, modular/saturating words, and
    /// integer generic parameters. Rejects decimals, binary floats, and `rational` itself.
    pub(super) fn is_rational_integer_component(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        self.numeric_shape(peeled).is_some_and(|shape| {
            shape.prim == Primitive::Int
                && !shape.is_decimal()
                && (shape
                    .width
                    .is_some_and(|width| width.is_fixed_int() || width == NumericWidth::Inf)
                    || matches!(shape.family, IntFamily::IntegerParam(..)))
        })
    }

    /// Whether `ty` is a numeric scalar comparable mathematically against `rational`.
    fn is_rational_comparable_peer(&self, ty: TypeId, rational_ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        self.is_rational_type(peeled)
            || self.rational_widening(peeled, rational_ty)
            || self.is_float(peeled)
    }

    /// Whether `ty` is a binary floating-point scalar (including `float`-constrained params).
    fn is_rational_float_peer(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        self.is_float(peeled)
    }

    /// Checks braced rational construction: `rational { numerator ← ..., denominator ← ... }`,
    /// copy-with-changes `rational { numerator ← ... } from r`, and empty `rational {}`.
    pub(super) fn check_rational_object_fields(
        &mut self,
        entries: &mut [HirObjectField],
        _target: TypeId,
        span: Span,
    ) {
        if entries.is_empty() {
            return;
        }
        let inf_ty = self.inf_type();
        let mut saw_numerator = false;
        let mut saw_denominator = false;
        for field in entries.iter_mut() {
            match &mut field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let key_str = self.member_display_name(*name);
                    let error_span = field.value.as_ref().map_or(span, |expr| expr.span);
                    match key_str.as_str() {
                        "numerator" => {
                            if saw_numerator {
                                self.invalid_operand_types(
                                    DiagnosticId::DuplicateDefinition,
                                    error_span,
                                );
                            }
                            saw_numerator = true;
                        }
                        "denominator" => {
                            if saw_denominator {
                                self.invalid_operand_types(
                                    DiagnosticId::DuplicateDefinition,
                                    error_span,
                                );
                            }
                            saw_denominator = true;
                        }
                        _ => {
                            self.undefined_member(DiagnosticId::UnknownField, error_span);
                            if let Some(value) = &mut field.value {
                                self.check_expr(value);
                            }
                            continue;
                        }
                    }
                    let Some(value) = &mut field.value else {
                        self.invalid_operand_types(DiagnosticId::ObjectFieldRequiresValue, span);
                        continue;
                    };
                    let hint = super::integer_range::is_const_int(value).then_some(inf_ty);
                    let value_ty = self.check_expr_with_expected(value, hint);
                    if self.types.equals(value_ty, self.error_type) {
                        continue;
                    }
                    if !self.is_rational_integer_component(value_ty) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::FieldInitializerTypeMismatch,
                            value.span,
                        );
                        continue;
                    }
                    self.widen_into_inf(value, value_ty, inf_ty);
                }
                HirObjectKey::Computed(expr) => {
                    self.check_expr(expr);
                    self.undefined_member(DiagnosticId::UnknownField, expr.span);
                }
                HirObjectKey::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    if !self.is_rational_type(spread_ty)
                        && !self.types.equals(spread_ty, self.error_type)
                    {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::FieldInitializerTypeMismatch,
                            expr.span,
                        );
                    }
                    saw_numerator = true;
                    saw_denominator = true;
                }
            }
        }
        if !saw_numerator || !saw_denominator {
            self.undefined_member(DiagnosticId::MissingRequiredStructField, span);
        }
    }

    /// Checks read-only `.numerator` and `.denominator` field projections on `Type::Rational`.
    pub(super) fn check_rational_member(&mut self, name: Symbol, span: Span) -> TypeId {
        let field_name = self.member_display_name(name);
        if matches!(field_name.as_str(), "numerator" | "denominator") {
            return self.inf_type();
        }
        self.undefined_member(DiagnosticId::UnknownField, span);
        self.error_type
    }

    /// Rejects writes to `rational` component fields (`numerator`/`denominator`) or unknown fields.
    ///
    /// Returns `true` when `object_ty` is `Type::Rational` and the write has been handled.
    pub(super) fn check_rational_member_assign(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        span: Span,
    ) -> bool {
        if !self.is_rational_type(object_ty) {
            return false;
        }
        let field_name = self.member_display_name(name);
        if matches!(field_name.as_str(), "numerator" | "denominator") {
            self.immutable_assignment_with_args(
                DiagnosticId::AssignmentToConstField,
                span,
                &[("field", field_name)],
            );
        } else {
            self.undefined_member(DiagnosticId::UnknownField, span);
        }
        true
    }

    /// Checks binary operators when either operand is `Type::Rational`.
    ///
    /// Refuses modulo, bitwise, and shift families with `RationalOperatorRefused`.
    /// Admits strict, relative, fuzzy, and ordering comparisons against rational,
    /// exact-widening, and binary-float peers in either operand order.
    /// Returns `None` for `+ - * / ÷` (handled by `rational_arithmetic`) and non-rational pairs.
    pub(super) fn rational_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_rational = self.is_rational_type(lhs_ty);
        let rhs_rational = self.is_rational_type(rhs_ty);
        if !lhs_rational && !rhs_rational {
            return None;
        }
        let rational_ty = if lhs_rational { lhs_ty } else { rhs_ty };
        let either_error = self.types.equals(lhs_ty, self.error_type)
            || self.types.equals(rhs_ty, self.error_type);
        match op {
            HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => {
                if !either_error {
                    self.invalid_operand_types(DiagnosticId::RationalOperatorRefused, span);
                }
                Some(self.error_type)
            }
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                if !either_error
                    && !(self.is_rational_comparable_peer(lhs_ty, rational_ty)
                        && self.is_rational_comparable_peer(rhs_ty, rational_ty))
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        DiagnosticId::EqualityExactTypesRequired,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => {
                if !either_error
                    && !(self.is_rational_comparable_peer(lhs_ty, rational_ty)
                        && self.is_rational_comparable_peer(rhs_ty, rational_ty))
                {
                    self.invalid_operand_types(
                        DiagnosticId::NumericValueEqualityOperandsRequired,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                if !either_error
                    && !(self.is_rational_comparable_peer(lhs_ty, rational_ty)
                        && self.is_rational_comparable_peer(rhs_ty, rational_ty))
                {
                    self.invalid_operand_types(
                        DiagnosticId::SemanticNumericOperandsRequired011,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            _ => None,
        }
    }

    /// Resolves a method name on a `rational` receiver to its canonical intrinsic key.
    fn resolve_rational_method_canonical(&self, method_name: &str) -> Option<(String, bool)> {
        if let Some(stripped) = method_name.strip_prefix("__faber_glyph_round:") {
            return Some((stripped.to_owned(), true));
        }
        if method_name == radix_semantic_core::passes::shared::GLYPH_POWER_MARKER {
            return Some(("power".to_owned(), false));
        }
        if let Some(pack) = self.config.locale_pack {
            for family in [IntrinsicReceiver::Float, IntrinsicReceiver::Numeric] {
                if let Some(canonical) = pack.intrinsic_canonical(family, method_name) {
                    return Some((canonical.to_owned(), false));
                }
            }
            if pack.metadata.id == "la" {
                return Some((method_name.to_owned(), false));
            }
            return None;
        }
        Some((method_name.to_owned(), false))
    }

    /// Checks compiler-owned methods and rounding glyphs on `Type::Rational` receivers.
    ///
    /// Returns `None` when the receiver is not rational or the method name does not match
    /// a known rational/numeric/rounding method (leaving ordinary `UnknownMethod` dispatch).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_rational_method_call(
        &mut self,
        receiver_ty: TypeId,
        name: &mut Symbol,
        method_name: &str,
        explicit_type_args: &[TypeId],
        args: &mut [HirCallArg],
        span: Span,
    ) -> Option<TypeId> {
        if !self.is_rational_type(receiver_ty) {
            return None;
        }
        let resolved_ty = self.resolve_inferred_type(receiver_ty);
        let (_, rational_ty) = self.types.peel_access_marker(resolved_ty);
        let is_power_glyph = method_name == radix_semantic_core::passes::shared::GLYPH_POWER_MARKER;
        let Some((canonical, is_rounding_glyph)) =
            self.resolve_rational_method_canonical(method_name)
        else {
            return None;
        };
        let id = IntrinsicId::from_canonical_key(&canonical)?;

        match id {
            // Rounding glyphs (`⌊r⌋`, `⌈r⌉`, `⌊r⌉`) and their method twins return exact `inf`.
            IntrinsicId::Floor
            | IntrinsicId::Ceiling
            | IntrinsicId::Round
            | IntrinsicId::Truncate => {
                if !explicit_type_args.is_empty() || !args.is_empty() {
                    self.typecheck_call_arg_exprs(args);
                    self.invalid_operand_types(DiagnosticId::WrongNumberOfArguments, span);
                    return Some(self.error_type);
                }
                if !is_rounding_glyph
                    && let Some(interner) = self.interner
                    && let Some(marker) =
                        interner.lookup(&format!("__faber_glyph_round:{}", id.canonical_key()))
                {
                    *name = marker;
                }
                Some(self.inf_type())
            }
            // Zero-argument exact value methods returning `rational`.
            IntrinsicId::Abs | IntrinsicId::Sign | IntrinsicId::Negated => {
                if !explicit_type_args.is_empty() || !args.is_empty() {
                    self.typecheck_call_arg_exprs(args);
                    self.invalid_operand_types(DiagnosticId::WrongNumberOfArguments, span);
                    return Some(self.error_type);
                }
                if !is_power_glyph {
                    self.rewrite_rational_canonical_symbol(name, id.canonical_key());
                }
                Some(rational_ty)
            }
            // One-argument exact arithmetic and extrema methods (`⊔`, `⊓`, `.min()`, `.max()`).
            IntrinsicId::Added
            | IntrinsicId::Subtracted
            | IntrinsicId::Multiplied
            | IntrinsicId::Divided
            | IntrinsicId::Minimum
            | IntrinsicId::Maximum => {
                if !explicit_type_args.is_empty() || args.len() != 1 {
                    self.typecheck_call_arg_exprs(args);
                    self.invalid_operand_types(DiagnosticId::WrongNumberOfArguments, span);
                    return Some(self.error_type);
                }
                super::intrinsic_arg_markers::normalize_intrinsic_call_arg_markers(self, args);
                let arg_ty = self.check_expr_with_expected(&mut args[0].expr, Some(rational_ty));
                if !self.types.equals(arg_ty, self.error_type) {
                    if self.is_rational_type(arg_ty) {
                        // Exact rational peer.
                    } else if self.rational_widening(arg_ty, rational_ty) {
                        self.widen_into_rational(&mut args[0].expr, arg_ty, rational_ty);
                    } else {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::SemanticArgumentTypeMismatch,
                            args[0].span,
                        );
                        return Some(self.error_type);
                    }
                }
                if !is_power_glyph {
                    self.rewrite_rational_canonical_symbol(name, id.canonical_key());
                }
                Some(rational_ty)
            }
            // Exact integer exponentiation, including negative exponents.
            IntrinsicId::Power => {
                if !explicit_type_args.is_empty() || args.len() != 1 {
                    self.typecheck_call_arg_exprs(args);
                    self.invalid_operand_types(DiagnosticId::WrongNumberOfArguments, span);
                    return Some(self.error_type);
                }
                let inf_ty = self.inf_type();
                let hint = super::integer_range::is_const_int(&args[0].expr).then_some(inf_ty);
                super::intrinsic_arg_markers::normalize_intrinsic_call_arg_markers(self, args);
                let arg_ty = self.check_expr_with_expected(&mut args[0].expr, hint);
                if !self.types.equals(arg_ty, self.error_type) {
                    if !self.is_rational_integer_component(arg_ty) {
                        self.error_id(
                            SemanticErrorKind::TypeMismatch,
                            DiagnosticId::SemanticArgumentTypeMismatch,
                            args[0].span,
                        );
                        return Some(self.error_type);
                    }
                    self.widen_into_inf(&mut args[0].expr, arg_ty, inf_ty);
                }
                if !is_power_glyph {
                    self.rewrite_rational_canonical_symbol(name, id.canonical_key());
                }
                Some(rational_ty)
            }
            // Bitwise, shift, and modulo methods are refused as an operator family.
            IntrinsicId::BitAnd
            | IntrinsicId::BitAndAssign
            | IntrinsicId::BitOr
            | IntrinsicId::BitOrAssign
            | IntrinsicId::Flip
            | IntrinsicId::Flipped
            | IntrinsicId::Complement
            | IntrinsicId::Complemented
            | IntrinsicId::ShiftedLeft
            | IntrinsicId::ShiftLeft
            | IntrinsicId::ShiftedRight
            | IntrinsicId::ShiftRight
            | IntrinsicId::Modulo
            | IntrinsicId::ModuloAssign => {
                self.typecheck_call_arg_exprs(args);
                self.invalid_operand_types(DiagnosticId::RationalOperatorRefused, span);
                Some(self.error_type)
            }
            _ => None,
        }
    }

    fn rewrite_rational_canonical_symbol(&self, name: &mut Symbol, canonical: &str) {
        if let Some(interner) = self.interner
            && let Some(sym) = interner.lookup(canonical)
        {
            *name = sym;
        }
    }

    /// Checks explicit `↦` conversions involving `Type::Rational` (excluding text/JSON,
    /// which are handled before this hook in `convert.rs`).
    ///
    /// - Exact sources (`rational_widening`) convert losslessly with no `via` hint.
    /// - Binary floats convert to `rational` with no `via` hint (failable on NaN/±∞).
    /// - `rational` → integer / binary float / decimal requires `via floor|ceil|trunc|half_even`.
    /// - All other pairings refuse with `UnsupportedConversion`.
    pub(super) fn check_rational_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        mut recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> Option<TypeId> {
        let source_carrier = self.value_carrier_type(self.resolve_inferred_type(source_ty));
        let target_carrier = self.value_carrier_type(target_resolved);
        let source_rational = matches!(self.types.get(source_carrier), Type::Rational);
        let target_rational = matches!(self.types.get(target_carrier), Type::Rational);
        if !source_rational && !target_rational {
            return None;
        }

        // 1. Identity `rational ↦ rational`.
        if source_rational && target_rational {
            if !params.is_empty() {
                return Some(self.reject_conversion_via_hint_unsupported(params, span));
            }
            if let Some(recovery) = recovery.as_deref_mut() {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            return Some(target_resolved);
        }

        // 2. Into `rational`.
        if target_rational {
            if self.rational_widening(source_carrier, target_carrier) {
                if !params.is_empty() {
                    return Some(self.reject_conversion_via_hint_unsupported(params, span));
                }
                if let Some(recovery) = recovery.as_deref_mut() {
                    self.note_conversion_recovery_checked(recovery, target_resolved);
                }
                return Some(target_resolved);
            }
            if self.is_rational_float_peer(source_carrier) {
                if !params.is_empty() {
                    return Some(self.reject_conversion_via_hint_unsupported(params, span));
                }
                if let Some(recovery) = recovery.as_deref_mut() {
                    self.note_conversion_recovery_checked(recovery, target_resolved);
                } else {
                    self.check_conversion_failure_channel(source_ty, target_resolved, span);
                }
                return Some(target_resolved);
            }
            self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }

        // 3. Out of `rational` into integer, binary float, or decimal.
        let is_target_decimal = matches!(
            self.types.get(target_carrier),
            Type::Primitive(Primitive::Decimal)
        ) || matches!(
            self.types.get(target_carrier),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ) || self.is_decimal_param_type(target_carrier);
        let is_target_int = self.is_integer_conversion_operand(target_carrier);
        let is_target_float = self.is_rational_float_peer(target_carrier);
        if !is_target_int && !is_target_float && !is_target_decimal {
            self.invalid_conversion(DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }

        if params.is_empty() {
            self.invalid_conversion(DiagnosticId::FloatToIntegerRequiresRounding, span);
            return Some(target_resolved);
        }

        let valid_rounding = params.len() == 1
            && self.interner.is_some_and(|interner| {
                matches!(
                    interner.resolve(params[0]),
                    "floor" | "ceil" | "trunc" | "half_even"
                )
            });
        if !valid_rounding {
            let hint = self
                .interner
                .map(|interner| interner.resolve(params[0]).to_owned())
                .unwrap_or_default();
            self.errors.push(
                crate::SemanticError::from_id(
                    DiagnosticId::ConversionViaUnknownHint,
                    SemanticErrorKind::ConversionInvalid,
                    span,
                )
                .with_arg("hint", hint),
            );
            return Some(self.error_type);
        }

        if let Some(recovery) = recovery.as_deref_mut() {
            self.note_conversion_recovery_checked(recovery, target_resolved);
        } else {
            let is_infallible = self.is_inf_type(target_carrier)
                || is_target_float
                || self.is_policy_word(target_carrier);
            if !is_infallible {
                self.check_conversion_failure_channel(source_ty, target_resolved, span);
            }
        }
        Some(target_resolved)
    }
}
