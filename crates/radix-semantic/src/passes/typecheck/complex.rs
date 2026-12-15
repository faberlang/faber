//! Semantic typechecking for first-class complex values `complex<T>` (`cf32`, `cf64`).
//!
//! Covers:
//! - Braced (`complex<T> { re ← ..., im ← ... }`, `cf32 {}`) construction
//!   and tuple ascription (`iuncta<f32, f32> [re, im] ∷ cf32`).
//! - Component field access (`.re`, `.im`).
//! - Scalar arithmetic (`+`, `-`, `*`, `/` / `÷`, unary `-`), equality (`≡`, `≢`, `≅`, `≇`,
//!   `≈`, `≉`), and refusal of ordering (`≺`, `≻`, `≼`, `≽`), modulo (`%`), and bitwise ops.
//! - Explicit conversions (`↦`): `complex<A> ↦ complex<B>`, `float ↦ complex<B>`,
//!   `list<b8> ↔ complex<T> via le|be`, and `list<b8> ↔ list<complex<T>> via le|be`
//!   for byte-aligned signed IEEE float component formats (`8`, `16`, `32`, `64` bits).

use super::TypeChecker;
use super::store::StoreSite;
use crate::{GenericWitness, SemanticError, SemanticErrorKind};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::visit::{HirVisitor, walk_expr, walk_local};
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirFunction, HirItemKind, HirLocal,
    HirModule, HirObjectField, HirObjectKey, HirStoreKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{AppliedArg, BitsWidth, ComplexComponentIssue, FuncSig, Primitive, Type, TypeId};

/// Private parser method marker for postfix imaginary rotation (`x ⅈ`).
pub(super) const GLYPH_IMAGINARY_METHOD: &str = "__faber_glyph_imaginary";

/// Canonical `SEM011` issue key for an invalid postfix `ⅈ` operand or argument list.
pub(super) const ISSUE_GLYPH_IMAGINARY_OPERANDS_UNSUPPORTED: &str =
    "glyph_imaginary_operands_unsupported";

/// Canonical `SEM008` issue key for an invalid `complex<T>` component.
#[must_use]
pub(crate) fn complex_component_issue_name(issue: ComplexComponentIssue) -> &'static str {
    match issue {
        ComplexComponentIssue::UnsignedFloat => "complex_component_unsigned_float",
        ComplexComponentIssue::ExponentOnlyFloat => "complex_component_exponent_only_float",
        ComplexComponentIssue::PolicyFloat => "complex_component_policy_float",
        ComplexComponentIssue::NotBinaryFloat => "complex_component_not_binary_float",
    }
}

impl TypeChecker<'_> {
    /// Returns the component `TypeId` if `ty` resolves to `Type::Complex(component)`,
    /// peeling inference variables, access markers, and type aliases.
    pub(super) fn complex_component_of(&self, ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        self.types.complex_component(peeled)
    }

    /// Returns the peeled `Type::Complex` `TypeId` if `ty` resolves to a complex type.
    pub(super) fn complex_peeled_of(&self, ty: TypeId) -> Option<TypeId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        matches!(self.types.get(current), Type::Complex(_)).then_some(current)
    }

    /// Validate and type postfix `x ⅈ` (`__faber_glyph_imaginary`).
    ///
    /// Admits zero-argument calls on a signed binary float (`b ⅈ → complex<T>`) or
    /// an existing complex value (`z ⅈ → complex<T>`). Rejects explicit arguments or
    /// unsupported operand types with `E1822` (`GlyphImaginaryOperandsUnsupported`).
    pub(super) fn check_imaginary_glyph_call(
        &mut self,
        receiver_ty: TypeId,
        explicit_type_args: &[TypeId],
        args: &mut [radix_hir::HirCallArg],
        span: Span,
    ) -> TypeId {
        if !explicit_type_args.is_empty() || !args.is_empty() {
            self.typecheck_call_arg_exprs(args);
            self.invalid_operand_types_with_args(
                radix_diagnostics::DiagnosticId::GlyphImaginaryOperandsUnsupported,
                span,
                &[(
                    "issue",
                    ISSUE_GLYPH_IMAGINARY_OPERANDS_UNSUPPORTED.to_owned(),
                )],
            );
            return self.error_type;
        }
        if self.types.equals(receiver_ty, self.error_type) {
            return self.error_type;
        }
        if let Some(complex_ty) = self.complex_peeled_of(receiver_ty) {
            return complex_ty;
        }
        let resolved = self.resolve_inferred_type(receiver_ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        if radix_types::validate_complex_component(self.types, current).is_ok() {
            return self.types.complex(current);
        }
        self.invalid_operand_types_with_args(
            radix_diagnostics::DiagnosticId::GlyphImaginaryOperandsUnsupported,
            span,
            &[(
                "issue",
                ISSUE_GLYPH_IMAGINARY_OPERANDS_UNSUPPORTED.to_owned(),
            )],
        );
        self.error_type
    }

    /// Admits unary `-z` on `complex<T>`, returning `complex<T>`.
    pub(super) fn complex_negation(&mut self, operand_ty: TypeId, _span: Span) -> Option<TypeId> {
        self.complex_peeled_of(operand_ty)
    }

    /// Checks binary operations when either operand is `Type::Complex`.
    pub(super) fn complex_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_comp = self.complex_component_of(lhs_ty);
        let rhs_comp = self.complex_component_of(rhs_ty);
        if matches!(
            op,
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv
        ) && ((self.tensor_complex_component_of(lhs_ty).is_some() && rhs_comp.is_some())
            || (self.tensor_complex_component_of(rhs_ty).is_some() && lhs_comp.is_some()))
        {
            return None;
        }
        if lhs_comp.is_none() && rhs_comp.is_none() {
            return None;
        }
        let either_error = self.types.equals(lhs_ty, self.error_type)
            || self.types.equals(rhs_ty, self.error_type);
        let both_complex = lhs_comp.is_some() && rhs_comp.is_some();
        let same_component = match (lhs_comp, rhs_comp) {
            (Some(a), Some(b)) => self.types.equals(a, b),
            _ => false,
        };

        match op {
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::TrueDiv => {
                if either_error {
                    return Some(self.error_type);
                }
                let matching_real = match (lhs_comp, rhs_comp) {
                    (Some(component), None) => self.types.equals(component, self.peel_type(rhs_ty)),
                    (None, Some(component)) => self.types.equals(component, self.peel_type(lhs_ty)),
                    _ => false,
                };
                if !same_component && !matching_real {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ComplexOperandMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                Some(
                    self.complex_peeled_of(lhs_ty)
                        .or_else(|| self.complex_peeled_of(rhs_ty))
                        .unwrap_or(self.error_type),
                )
            }
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                if !either_error && !same_component {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ComplexOperandMismatch,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq => {
                if !either_error && !both_complex {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ComplexOperandMismatch,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ComplexOrderingRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::ComplexOperatorRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            _ => None,
        }
    }

    /// Checks `.re` and `.im` field reads on `Type::Complex(component)`.
    pub(super) fn check_complex_member(
        &mut self,
        component: TypeId,
        name: Symbol,
        span: Span,
    ) -> TypeId {
        let field_name = self.member_display_name(name);
        if matches!(field_name.as_str(), "re" | "im") {
            return component;
        }
        self.undefined_member(radix_diagnostics::DiagnosticId::ComplexFieldUnknown, span);
        self.error_type
    }

    /// Checks braced complex construction: `complex<T> { re = ..., im = ... }`,
    /// `cf32 { re = ..., im = ... }`, and empty zero construction `cf32 {}` / `complex<T> {}`.
    pub(super) fn check_complex_object_fields(
        &mut self,
        component: TypeId,
        entries: &mut [HirObjectField],
        target: TypeId,
        span: Span,
    ) {
        if entries.is_empty() {
            return;
        }
        let mut saw_re = false;
        let mut saw_im = false;
        for field in entries.iter_mut() {
            match &mut field.key {
                HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                    let key_str = self.member_display_name(*name);
                    let error_span = field.value.as_ref().map_or(span, |expr| expr.span);
                    match key_str.as_str() {
                        "re" => {
                            if saw_re {
                                self.invalid_operand_types(
                                    radix_diagnostics::DiagnosticId::ComplexFieldDuplicate,
                                    error_span,
                                );
                            }
                            saw_re = true;
                        }
                        "im" => {
                            if saw_im {
                                self.invalid_operand_types(
                                    radix_diagnostics::DiagnosticId::ComplexFieldDuplicate,
                                    error_span,
                                );
                            }
                            saw_im = true;
                        }
                        _ => {
                            self.undefined_member(
                                radix_diagnostics::DiagnosticId::ComplexFieldUnknown,
                                error_span,
                            );
                            if let Some(value) = &mut field.value {
                                self.check_expr(value);
                            }
                            continue;
                        }
                    }
                    let Some(value) = &mut field.value else {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ObjectFieldRequiresValue,
                            span,
                        );
                        continue;
                    };
                    // Float components round at the store, including fields spelled `=`.
                    let site = StoreSite::new(HirStoreKind::Field).named(*name);
                    let value_ty = self.check_store_expr(value, component, site);
                    self.unify_carrier_assign(
                        value_ty,
                        component,
                        value.span,
                        radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
                    );
                }
                HirObjectKey::Computed(expr) => {
                    self.check_expr(expr);
                    self.undefined_member(
                        radix_diagnostics::DiagnosticId::ComplexFieldUnknown,
                        expr.span,
                    );
                }
                HirObjectKey::Spread(expr) => {
                    let spread_ty = self.check_expr(expr);
                    if !self.types.equals(spread_ty, target)
                        && !self.types.equals(spread_ty, self.error_type)
                    {
                        self.invalid_operand_types(
                            radix_diagnostics::DiagnosticId::ComplexOperandMismatch,
                            expr.span,
                        );
                    }
                    saw_re = true;
                    saw_im = true;
                }
            }
        }
        if !saw_re || !saw_im {
            self.undefined_member(radix_diagnostics::DiagnosticId::ComplexFieldMissing, span);
        }
    }

    /// Checks tuple ascription to complex lowered as `Verte { source: Tuple([re, im]), target: Complex(T) }`.
    pub(super) fn check_complex_verte_tuple(
        &mut self,
        target_resolved: TypeId,
        source: &mut HirExpression,
        span: Span,
    ) -> Option<TypeId> {
        let component = self.complex_component_of(target_resolved)?;
        let HirExpressionKind::Tuple(elements, _) = &mut source.kind else {
            return None;
        };
        if elements.len() != 2 {
            for elem in elements.iter_mut() {
                self.check_expr(elem);
            }
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::ComplexConstructorArity,
                span,
            );
            return Some(target_resolved);
        }
        for elem in elements.iter_mut() {
            let site = StoreSite::new(HirStoreKind::ConversionDefault);
            let elem_ty = self.check_store_expr(elem, component, site);
            self.unify_carrier_assign(
                elem_ty,
                component,
                elem.span,
                radix_diagnostics::DiagnosticId::FieldInitializerTypeMismatch,
            );
        }
        source.ty = Some(self.types.tuple(vec![component, component]));
        Some(target_resolved)
    }

    /// Checks explicit `↦` conversions involving `Type::Complex` or `list<complex<T>>`.
    ///
    /// Admits:
    /// - `complex<A> ↦ complex<B>` (no `via` hints)
    /// - `float ↦ complex<B>` (real-to-complex with `im = 0.0`, no `via` hints)
    /// - `list<b8> ↦ complex<T> via le|be` and `complex<T> ↦ list<b8> via le|be` (byte-aligned `T`)
    /// - `list<b8> ↦ list<complex<T>> via le|be` and `list<complex<T>> ↦ list<b8> via le|be`
    ///   (byte-aligned `T`)
    /// - byte buffers ↔ `tensor<complex<T>, S>` via `le|be` (byte-aligned `T`)
    pub(super) fn check_complex_conversion(
        &mut self,
        source_ty: TypeId,
        target_ty: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> Option<TypeId> {
        let src_complex = self.complex_component_of(source_ty);
        let dst_complex = self.complex_component_of(target_ty);
        let src_complex_list = self.list_complex_component_of(source_ty);
        let dst_complex_list = self.list_complex_component_of(target_ty);
        let src_complex_tensor = self.tensor_complex_component_of(source_ty);
        let dst_complex_tensor = self.tensor_complex_component_of(target_ty);

        if src_complex.is_none()
            && dst_complex.is_none()
            && src_complex_list.is_none()
            && dst_complex_list.is_none()
            && src_complex_tensor.is_none()
            && dst_complex_tensor.is_none()
        {
            return None;
        }

        // 1. Scalar complex-to-complex or float-to-complex cast.
        if let Some(_dst_comp) = dst_complex {
            let src_is_float = self
                .types
                .binary_float_format(self.peel_type(source_ty))
                .is_some();
            if src_complex.is_some() || src_is_float {
                if !params.is_empty() {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::ComplexViaNotAllowed,
                        span,
                    );
                    return Some(self.error_type);
                }
                return Some(
                    self.finish_words_conversion(source_ty, target_ty, false, recovery, span),
                );
            }
        }

        // 2. Byte-buffer (`list<b8>` / `octeti`) ↔ scalar `complex<T>` via `le|be`.
        if let Some(dst_comp) = dst_complex
            && self.is_byte_buffer_type(source_ty)
        {
            if !self.has_valid_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.is_byte_aligned_complex_component(dst_comp) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target_ty, false, recovery, span));
        }
        if let Some(src_comp) = src_complex
            && self.is_byte_buffer_type(target_ty)
        {
            if !self.has_valid_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.is_byte_aligned_complex_component(src_comp) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target_ty, false, recovery, span));
        }

        // 3. Byte-buffer (`list<b8>` / `octeti`) ↔ `list<complex<T>>` via `le|be`.
        if let Some(dst_comp) = dst_complex_list
            && self.is_byte_buffer_type(source_ty)
        {
            if !self.has_valid_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.is_byte_aligned_complex_component(dst_comp) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target_ty, false, recovery, span));
        }
        if let Some(src_comp) = src_complex_list
            && self.is_byte_buffer_type(target_ty)
        {
            if !self.has_valid_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.is_byte_aligned_complex_component(src_comp) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target_ty, false, recovery, span));
        }

        // 4. Byte-buffer ↔ dense complex tensor via component-wise endianness.
        let tensor_component = if self.is_unbounded_byte_buffer_type(source_ty) {
            dst_complex_tensor
        } else if self.is_byte_buffer_type(target_ty)
            && !matches!(
                self.types.get(self.peel_type(target_ty)),
                Type::RangedArray { .. }
            )
        {
            src_complex_tensor
        } else {
            None
        };
        if let Some(component) = tensor_component {
            if !self.has_valid_endian_hint(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.is_byte_aligned_complex_component(component) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
                    span,
                );
                return Some(self.error_type);
            }
            let bounded_target = matches!(
                self.types.get(self.peel_type(target_ty)),
                Type::BoundedBytes { .. } | Type::BoundedArray { .. }
            );
            return Some(self.finish_words_conversion(
                source_ty,
                target_ty,
                bounded_target,
                recovery,
                span,
            ));
        }

        // 5. Non-byte-buffer collection conversions (`list<complex<T>> ↔ tensor<complex<T>, S>`,
        // bounded/ranged complex lists, etc.) delegate to the standard collection conversion rules.
        if src_complex.is_none()
            && dst_complex.is_none()
            && !self.is_byte_buffer_type(source_ty)
            && !self.is_byte_buffer_type(target_ty)
        {
            return None;
        }

        // 6. All other conversions involving complex are refused cleanly.
        self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
        Some(self.error_type)
    }

    fn peel_type(&self, ty: TypeId) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        let (_, mut current) = self.types.peel_access_marker(resolved);
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        current
    }

    fn tensor_complex_component_of(&self, ty: TypeId) -> Option<TypeId> {
        match self.types.get(self.peel_type(ty)) {
            Type::Tensor(element, _) => self.complex_component_of(*element),
            _ => None,
        }
    }

    fn list_complex_component_of(&self, ty: TypeId) -> Option<TypeId> {
        let peeled = self.peel_type(ty);
        let elem = match self.types.get(peeled) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => *elem,
            _ => return None,
        };
        self.complex_component_of(elem)
    }

    fn is_unbounded_byte_buffer_type(&self, ty: TypeId) -> bool {
        match self.types.get(self.peel_type(ty)) {
            Type::Primitive(Primitive::Bytes) => true,
            Type::Array(elem) => {
                matches!(
                    self.types.get(self.peel_type(*elem)),
                    Type::Bits(BitsWidth::B8)
                )
            }
            _ => false,
        }
    }

    fn is_byte_buffer_type(&self, ty: TypeId) -> bool {
        let peeled = self.peel_type(ty);
        match self.types.get(peeled) {
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => {
                matches!(
                    self.types.get(self.peel_type(*elem)),
                    Type::Bits(BitsWidth::B8)
                )
            }
            _ => false,
        }
    }

    fn has_valid_endian_hint(&self, params: &[Symbol]) -> bool {
        params.len() == 1
            && self
                .interner
                .is_some_and(|interner| matches!(interner.resolve(params[0]), "le" | "be"))
    }

    fn is_byte_aligned_complex_component(&self, component: TypeId) -> bool {
        self.types
            .binary_float_format(self.peel_type(component))
            .is_some_and(|fmt| matches!(fmt.total_bits(), 8 | 16 | 32 | 64))
    }

    /// Emit `SEM008` for an invalid specialized `complex<T>` component, deduplicated per `(span, issue)`.
    fn emit_complex_component_error(&mut self, issue: ComplexComponentIssue, span: Span) {
        let id = match issue {
            ComplexComponentIssue::UnsignedFloat => {
                radix_diagnostics::DiagnosticId::ComplexComponentUnsignedFloat
            }
            ComplexComponentIssue::ExponentOnlyFloat => {
                radix_diagnostics::DiagnosticId::ComplexComponentExponentOnlyFloat
            }
            ComplexComponentIssue::PolicyFloat => {
                radix_diagnostics::DiagnosticId::ComplexComponentPolicyFloat
            }
            ComplexComponentIssue::NotBinaryFloat => {
                radix_diagnostics::DiagnosticId::ComplexComponentNotBinaryFloat
            }
        };
        let duplicate = self.errors.iter().any(|existing| {
            existing.kind == SemanticErrorKind::LoweringError
                && existing.span == span
                && existing.diagnostic_id == Some(id)
        });
        if !duplicate {
            self.errors.push(SemanticError::from_id(
                id,
                SemanticErrorKind::LoweringError,
                span,
            ));
        }
    }

    /// Revalidate complex components and tensor-family elements reachable from `ty` after
    /// generic substitution or inference, including applied aliases and structs.
    /// Returns `true` if any invalid concrete type was diagnosed.
    pub(super) fn validate_complex_types_in(&mut self, ty: TypeId, span: Span) -> bool {
        let mut seen = FxHashSet::default();
        self.validate_complex_types_in_inner(ty, span, &mut seen)
    }

    fn validate_complex_types_in_inner(
        &mut self,
        ty: TypeId,
        span: Span,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        // Applied aliases must still expand; only nominal struct re-entry is a cycle.
        if let Type::Applied(base, _) = self.types.get(resolved)
            && matches!(self.types.get(self.resolve_inferred_type(*base)), Type::Struct(_))
            && seen.iter().any(|prior| {
                matches!(self.types.get(*prior), Type::Applied(prior_base, _) if self.resolve_inferred_type(*prior_base) == self.resolve_inferred_type(*base))
                    && self.types.equals(*prior, resolved)
            })
        {
            return false;
        }
        if !seen.insert(resolved) {
            return false;
        }
        let result = match self.types.get(resolved).clone() {
            Type::Complex(raw_component) => {
                let mut component = self.resolve_inferred_type(raw_component);
                component = self.normalize_applied_alias(component);
                if let Type::SymbolicFloat { sign, exp, mant } = self.types.get(component).clone() {
                    let sign = self.resolve_index(sign);
                    let exp = self.resolve_index(exp);
                    let mant = self.resolve_index(mant);
                    component = self.types.symbolic_float(sign, exp, mant);
                }
                if let Err(issue) = radix_types::validate_complex_component(self.types, component) {
                    self.emit_complex_component_error(issue, span);
                    true
                } else {
                    false
                }
            }
            Type::SymbolicDecimal { width, scale } => {
                let width = self.resolve_index(width);
                let scale = self.resolve_index(scale);
                if let Err(issue) = radix_types::NumericWidth::parameterized_decimal_indices(
                    width, scale, self.types,
                ) {
                    let id = match issue {
                        radix_types::WidthLowerIssue::ParamDecimalExtentNotStatic => {
                            radix_diagnostics::DiagnosticId::ParamDecimalExtentNotStatic
                        }
                        _ => radix_diagnostics::DiagnosticId::ParamDecimalInvalidFormat,
                    };
                    let duplicate = self.errors.iter().any(|existing| {
                        existing.kind == SemanticErrorKind::LoweringError
                            && existing.span == span
                            && existing.diagnostic_id == Some(id)
                    });
                    if !duplicate {
                        self.errors.push(SemanticError::from_id(
                            id,
                            SemanticErrorKind::LoweringError,
                            span,
                        ));
                    }
                    true
                } else {
                    false
                }
            }
            Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _) => {
                let element = self.normalize_applied_alias(self.resolve_inferred_type(inner));
                let element = self.peel_nominal_aliases(element);
                let id = if matches!(self.types.get(element), Type::Primitive(Primitive::Never)) {
                    Some(radix_diagnostics::DiagnosticId::TensorElementNever)
                } else if crate::numeric_width::contains_rational_with(
                    self.types,
                    element,
                    &|def| {
                        let mut fields: Vec<TypeId> = self
                            .nominals
                            .structs
                            .get(&def)
                            .into_iter()
                            .flat_map(|info| info.fields.values().map(|field| field.ty))
                            .collect();
                        for (variant, parent) in &self.variants.variant_parent {
                            if *parent == def {
                                fields.extend(
                                    self.variants
                                        .variant_fields
                                        .get(variant)
                                        .into_iter()
                                        .flatten()
                                        .copied(),
                                );
                            }
                        }
                        fields
                    },
                ) {
                    Some(radix_diagnostics::DiagnosticId::TensorElementRational)
                } else {
                    None
                };
                if let Some(id) = id {
                    if !self
                        .errors
                        .iter()
                        .any(|error| error.diagnostic_id == Some(id) && error.span == span)
                    {
                        self.errors.push(SemanticError::from_id(
                            id,
                            SemanticErrorKind::LoweringError,
                            span,
                        ));
                    }
                    true
                } else {
                    self.validate_complex_types_in_inner(inner, span, seen)
                }
            }
            Type::Heap {
                element, capacity, ..
            } => {
                let element = self.value_carrier_type(element);
                let invalid_element = !crate::heap_type::orderable(self.types, element);
                if invalid_element {
                    let id = radix_diagnostics::DiagnosticId::HeapElementUnordered;
                    if !self
                        .errors
                        .iter()
                        .any(|error| error.diagnostic_id == Some(id) && error.span == span)
                    {
                        self.invalid_operand_types_with_args(
                            id,
                            span,
                            &[("type", self.format_type_for_diagnostic(element))],
                        );
                    }
                }
                let invalid_capacity = capacity.is_some_and(|capacity| {
                    let capacity = self.canonicalize_index(capacity);
                    !matches!(
                        self.types.get_index(capacity),
                        radix_types::IndexExpr::Literal(_)
                            | radix_types::IndexExpr::Param(_)
                            | radix_types::IndexExpr::Infer(_)
                    )
                });
                if invalid_capacity {
                    let id = radix_diagnostics::DiagnosticId::BoundedCapacityNotNatural;
                    if !self
                        .errors
                        .iter()
                        .any(|error| error.diagnostic_id == Some(id) && error.span == span)
                    {
                        self.invalid_operand_types(id, span);
                    }
                }
                invalid_element || invalid_capacity
            }
            Type::Alias(_, inner)
            | Type::Array(inner)
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Option(inner)
            | Type::Ref(_, inner) => self.validate_complex_types_in_inner(inner, span, seen),
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => {
                let a_err = self.validate_complex_types_in_inner(a, span, seen);
                let b_err = self.validate_complex_types_in_inner(b, span, seen);
                a_err || b_err
            }
            Type::Record(fields) => {
                let mut err = false;
                for (_, field_ty) in fields {
                    err |= self.validate_complex_types_in_inner(field_ty, span, seen);
                }
                err
            }
            Type::Tuple(items) | Type::Union(items) => {
                let mut err = false;
                for item in items {
                    err |= self.validate_complex_types_in_inner(item, span, seen);
                }
                err
            }
            Type::Func(sig) => {
                let mut err = false;
                for param in sig.params {
                    err |= self.validate_complex_types_in_inner(param.ty, span, seen);
                }
                err |= self.validate_complex_types_in_inner(sig.ret, span, seen);
                if let Some(err_ty) = sig.err {
                    err |= self.validate_complex_types_in_inner(err_ty, span, seen);
                }
                err
            }
            Type::Applied(base, args) => {
                let mut err = false;
                // Distinct substitutions can grow forever (e.g. Carrier<array<T>>).
                // Bound repetitions of this genus on the path.
                const MAX_NOMINAL_REENTRIES: usize = 64;
                let reentries = seen.iter().filter(|prior| {
                    matches!(self.types.get(**prior), Type::Applied(prior_base, _)
                        if self.resolve_inferred_type(*prior_base) == self.resolve_inferred_type(base))
                }).count();
                let expanded = self.normalize_applied_alias(resolved);
                if expanded != resolved {
                    err |= self.validate_complex_types_in_inner(expanded, span, seen);
                } else if reentries > MAX_NOMINAL_REENTRIES
                    && matches!(self.types.get(self.resolve_inferred_type(base)), Type::Struct(_))
                {
                    // Do not silently accept fields we could not validate. MIR uses the
                    // same per-genus bound for applied-class field materialization.
                    let id = radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded;
                    if !self.errors.iter().any(|error| error.diagnostic_id == Some(id) && error.span == span) {
                        self.errors.push(SemanticError::from_id(id, SemanticErrorKind::LoweringError, span));
                    }
                    err = true;
                } else if self.errors.iter().any(|error| {
                    error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded)
                        && error.span == span
                }) {
                    // Once refused, do not expand sibling recursive branches exponentially.
                    err = true;
                } else if let Type::Struct(def) = self.types.get(self.resolve_inferred_type(base)) {
                    let def = *def;
                    err |= self.validate_applied_struct_complex_fields(def, &args, span, seen);
                }
                // A refused expansion can leave exponentially large substituted arguments
                // on every stack frame. Do not walk them while unwinding the refusal.
                let refused = self.errors.iter().any(|error| {
                    error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded)
                        && error.span == span
                });
                if !refused {
                    for arg in args {
                        if let AppliedArg::Type(arg_ty) = arg {
                            err |= self.validate_complex_types_in_inner(arg_ty, span, seen);
                        }
                    }
                }
                err
            }
            _ => false,
        };
        seen.remove(&resolved);
        result
    }

    fn validate_applied_struct_complex_fields(
        &mut self,
        def: DefId,
        args: &[AppliedArg],
        span: Span,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        let Some(info) = self.nominals.structs.get(&def) else {
            return false;
        };
        let fields: Vec<TypeId> = info.fields.values().map(|field| field.ty).collect();
        let params = self
            .nominals
            .type_params_by_def
            .get(&def)
            .cloned()
            .unwrap_or_default();
        if params.is_empty() {
            return false;
        }
        let mut vars = FxHashMap::default();
        let mut shape_vars = FxHashMap::default();
        for (param, arg) in params.iter().zip(args.iter()) {
            match arg {
                AppliedArg::Type(ty) => {
                    vars.insert(*param, *ty);
                }
                AppliedArg::Size(size) => {
                    shape_vars.insert(*param, *size);
                }
                AppliedArg::Policy(_) => {}
            }
        }
        let mut err = false;
        for field_ty in fields {
            let substituted = self.substitute_type_params(
                field_ty,
                &mut vars,
                (!shape_vars.is_empty()).then_some(&mut shape_vars),
            );
            err |= self.validate_complex_types_in_inner(substituted, span, seen);
        }
        err
    }

    /// Revalidate constrained carrier elements in an instantiated signature.
    pub(super) fn validate_complex_components_in_sig(&mut self, sig: &FuncSig, span: Span) -> bool {
        let mut err = false;
        for param in &sig.params {
            err |= self.validate_complex_types_in(param.ty, span);
        }
        err |= self.validate_complex_types_in(sig.ret, span);
        if let Some(err_ty) = sig.err {
            err |= self.validate_complex_types_in(err_ty, span);
        }
        err
    }

    /// Revalidate constrained carriers inside generic bodies for every
    /// recorded generic call site (including types absent from the signature).
    pub(super) fn validate_resolved_generic_call_bodies(&mut self, hir: &HirModule) {
        if self.types.resolved_generic_calls.is_empty() {
            return;
        }
        let mut body_complex_types: FxHashMap<DefId, Vec<TypeId>> = FxHashMap::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Function(func) if !func.type_params.is_empty() => {
                    let collected = collect_function_complex_types(func, self.types);
                    if !collected.is_empty() {
                        body_complex_types.insert(item.def_id, collected);
                    }
                }
                HirItemKind::Struct(struct_item) => {
                    for method in &struct_item.methods {
                        if !method.func.type_params.is_empty() {
                            let collected =
                                collect_function_complex_types(&method.func, self.types);
                            if !collected.is_empty() {
                                body_complex_types.insert(method.def_id, collected);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if body_complex_types.is_empty() {
            return;
        }
        let calls = self.types.resolved_generic_calls.clone();
        for call in calls {
            let Some(callee) = call.callee else {
                continue;
            };
            let Some(complex_tys) = body_complex_types.get(&callee) else {
                continue;
            };
            let mut vars = FxHashMap::default();
            let mut shape_vars = FxHashMap::default();
            let mut policy_vars = FxHashMap::default();
            for binding in &call.bindings {
                match binding.witness {
                    GenericWitness::Type(ty) => {
                        let resolved = self.canonicalize_type(ty);
                        vars.insert(binding.name, resolved);
                    }
                    GenericWitness::Size(size) => {
                        let resolved = self.canonicalize_index(size);
                        shape_vars.insert(binding.name, resolved);
                    }
                    GenericWitness::Policy(policy) => {
                        policy_vars.insert(binding.name, policy);
                    }
                }
            }
            for &ty in complex_tys {
                let substituted = self.substitute_type_params_with_policies(
                    ty,
                    &mut vars,
                    (!shape_vars.is_empty()).then_some(&mut shape_vars),
                    (!policy_vars.is_empty()).then_some(&policy_vars),
                );
                self.validate_complex_types_in(substituted, call.call_span);
            }
        }
    }
}

/// Collect types whose concrete components must be revalidated after substitution.
fn collect_function_complex_types(
    func: &HirFunction,
    types: &radix_types::TypeTable,
) -> Vec<TypeId> {
    struct ComplexCollector<'a> {
        types: &'a radix_types::TypeTable,
        out: Vec<TypeId>,
        seen: FxHashSet<TypeId>,
    }

    impl ComplexCollector<'_> {
        fn record(&mut self, ty: TypeId) {
            if self.seen.insert(ty)
                && type_mentions_complex(self.types, ty, &mut FxHashSet::default())
            {
                self.out.push(ty);
            }
        }
    }

    impl HirVisitor for ComplexCollector<'_> {
        fn visit_local(&mut self, local: &HirLocal) {
            if let Some(ty) = local.ty {
                self.record(ty);
            }
            walk_local(self, local);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if let Some(ty) = expr.ty {
                self.record(ty);
            }
            walk_expr(self, expr);
        }
    }

    let mut collector = ComplexCollector {
        types,
        out: Vec::new(),
        seen: FxHashSet::default(),
    };
    for param in &func.params {
        collector.record(param.ty);
    }
    if let Some(ret) = func.ret_ty {
        collector.record(ret);
    }
    if let Some(err) = func.err_ty {
        collector.record(err);
    }
    if let Some(body) = &func.body {
        collector.visit_block(body);
    }
    collector.out
}

fn type_mentions_complex(
    types: &radix_types::TypeTable,
    ty: TypeId,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    if !seen.insert(ty) {
        return false;
    }
    match types.get(ty) {
        Type::Complex(_)
        | Type::Heap { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Tensor(_, _)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::Sparse(_, _) => true,
        Type::Alias(_, inner)
        | Type::Array(inner)
        | Type::RangedArray { element: inner, .. }
        | Type::BoundedArray { element: inner, .. }
        | Type::Queue(inner)
        | Type::BoundedQueue { element: inner, .. }
        | Type::Stack(inner)
        | Type::BoundedStack { element: inner, .. }
        | Type::Atomic(inner)
        | Type::Range(inner, _)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Option(inner)
        | Type::Ref(_, inner) => type_mentions_complex(types, *inner, seen),
        Type::Map(a, b)
        | Type::Ledger(a, b)
        | Type::PromiseFailable(a, b)
        | Type::AsyncCursor(a, b) => {
            type_mentions_complex(types, *a, seen) || type_mentions_complex(types, *b, seen)
        }
        Type::Record(fields) => fields
            .iter()
            .any(|(_, f)| type_mentions_complex(types, *f, seen)),
        Type::Tuple(items) | Type::Union(items) => items
            .iter()
            .any(|item| type_mentions_complex(types, *item, seen)),
        Type::Func(sig) => {
            sig.params
                .iter()
                .any(|p| type_mentions_complex(types, p.ty, seen))
                || type_mentions_complex(types, sig.ret, seen)
                || sig
                    .err
                    .is_some_and(|e| type_mentions_complex(types, e, seen))
        }
        Type::Applied(base, args) => {
            type_mentions_complex(types, *base, seen)
                || args.iter().any(|arg| match arg {
                    AppliedArg::Type(id) => type_mentions_complex(types, *id, seen),
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => false,
                })
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "complex_generic_test.rs"]
mod complex_generic_test;

#[cfg(test)]
#[path = "complex_tensor_bytes_test.rs"]
mod complex_tensor_bytes_test;
