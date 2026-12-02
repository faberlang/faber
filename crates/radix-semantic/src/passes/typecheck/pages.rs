//! Semantic typechecking for the `p1`–`p32` / `paginae<magnitudo N>` 4 KiB page-aligned buffer family.
//!
//! Covers:
//! - Admitted whole-value equality (`≡`, `≢`) and word-wise bitwise ops (`∧`, `∨`, `⊻`, `¬`).
//! - Refused numeric arithmetic (`+`, `-`, `*`, `/`, `%`, `÷`, unary `-`),
//!   implicit ordering (`≺`, `≼`, `≻`, `≽`), and cross-word/cross-page shifts (`⇐`, `⇒`).
//! - Explicit conversions (`↦`) per `#2559` (amended `#2555`).

use super::TypeChecker;
use radix_hir::{HirBinOp, HirExpression};
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, IndexId, Type, TypeId};

#[derive(Clone, Copy)]
pub(super) enum PagesKey {
    /// A concrete `p1`..`p32` / `paginae<magnitudo N>`.
    Count(IndexId),
    /// A rigid `page P` parameter, whose page count is fixed only per instance.
    Param(Symbol),
}

impl TypeChecker<'_> {
    /// Returns the pages pairing key of `ty`, through outer inference, aliases, and access
    /// markers, including an active `page P` parameter.
    pub(super) fn pages_key_of(&self, ty: TypeId) -> Option<PagesKey> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        match self.types.get(current) {
            Type::Pages { count } => Some(PagesKey::Count(*count)),
            Type::Param(symbol)
                if self.numeric_param_family(*symbol)
                    == Some(radix_syntax::NumericParamKind::Page) =>
            {
                Some(PagesKey::Param(*symbol))
            }
            _ => None,
        }
    }

    fn pages_keys_equal(&self, a: PagesKey, b: PagesKey) -> bool {
        match (a, b) {
            (PagesKey::Count(ca), PagesKey::Count(cb)) => self.types.index_equals(ca, cb),
            (PagesKey::Param(pa), PagesKey::Param(pb)) => pa == pb,
            _ => false,
        }
    }

    /// Refuses unary negation `-x` on a `pN` or `page P` operand.
    pub(super) fn pages_negation(&mut self, operand_ty: TypeId, span: Span) -> Option<TypeId> {
        if self.pages_key_of(operand_ty).is_some() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::PagesArithmeticRefused,
                span,
            );
            return Some(self.error_type);
        }
        None
    }

    /// Checks binary operations when either operand is `Type::Pages` or `page P`.
    pub(super) fn pages_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_key = self.pages_key_of(lhs_ty);
        let rhs_key = self.pages_key_of(rhs_ty);
        if lhs_key.is_none() && rhs_key.is_none() {
            return None;
        }
        let either_error = self.types.equals(lhs_ty, self.error_type)
            || self.types.equals(rhs_ty, self.error_type);
        let same_width =
            matches!((lhs_key, rhs_key), (Some(a), Some(b)) if self.pages_keys_equal(a, b));

        match op {
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PagesArithmeticRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PagesOrderingRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Shl | HirBinOp::Shr => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PagesShiftRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                if !either_error && !same_width {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PagesOperandMismatch,
                        span,
                    );
                }
                Some(self.bool_type())
            }
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                if either_error {
                    return Some(self.error_type);
                }
                if !same_width {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::PagesOperandMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                let resolved = self.resolve_inferred_type(lhs_ty);
                let (_, peeled) = self.types.peel_access_marker(resolved);
                Some(peeled)
            }
            _ => None,
        }
    }

    fn is_w32_type(&mut self, ty: TypeId) -> bool {
        let Some(count) = self.words_count_of(ty) else {
            return false;
        };
        let resolved = self.resolve_index(count);
        matches!(self.types.get_index(resolved), IndexExpr::Literal(32))
    }

    fn is_unbounded_w32_list(&mut self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled).clone() {
            Type::Array(elem) => self.is_w32_type(elem),
            _ => false,
        }
    }

    fn bounded_w32_list_capacity(&mut self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled).clone() {
            Type::BoundedArray { element, capacity } if self.is_w32_type(element) => Some(capacity),
            _ => None,
        }
    }

    /// Checks explicit conversions (`↦`) involving `Type::Pages` or `page P`.
    ///
    /// Returns `None` when neither source nor target involves `Type::Pages` or `page P`.
    pub(super) fn check_pages_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> Option<TypeId> {
        let src_pages = self.pages_key_of(source_ty);
        let dst_pages = self.pages_key_of(target);

        if src_pages.is_none() && dst_pages.is_none() {
            return None;
        }

        // 1. pN ↔ pM (or P ↔ P)
        if let (Some(sc), Some(dc)) = (src_pages, dst_pages) {
            if !self.pages_keys_equal(sc, dc) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.check_words_via_none(params, span) {
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target, false, recovery, span));
        }

        // 2. pN / P ↔ peer
        let (key, from_pages, peer) = if let Some(sc) = src_pages {
            (sc, true, target)
        } else {
            (dst_pages?, false, source_ty)
        };

        // 2a. pN ↔ list<w32, size 32 * N> and checked pN ↔ list<w32> (no via)
        if let Some(cap) = self.bounded_w32_list_capacity(peer) {
            if let PagesKey::Count(count) = key
                && !self.words_scaled_index_matches(count, cap, 32)
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.check_words_via_none(params, span) {
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target, false, recovery, span));
        }
        if self.is_unbounded_w32_list(peer) {
            if !self.check_words_via_none(params, span) {
                return Some(self.error_type);
            }
            let failable = !from_pages;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 2b. pN ↔ list<b32, size 1024 * N> and checked pN ↔ list<b32> (no via)
        if let Some(cap) = self.bounded_b32_list_capacity(peer) {
            if let PagesKey::Count(count) = key
                && !self.words_scaled_index_matches(count, cap, 1024)
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.check_words_via_none(params, span) {
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target, false, recovery, span));
        }
        if self.is_unbounded_b32_list(peer) {
            if !self.check_words_via_none(params, span) {
                return Some(self.error_type);
            }
            let failable = !from_pages;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 2c. pN ↔ list<b8, size 4096 * N> and checked pN ↔ list<b8> (requires via le|be)
        if let Some(cap) = self.bounded_b8_list_capacity(peer) {
            if let PagesKey::Count(count) = key
                && !self.words_scaled_index_matches(count, cap, 4096)
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !self.check_words_via_endian(params, span) {
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target, false, recovery, span));
        }
        if self.is_unbounded_b8_list(peer) {
            if !self.check_words_via_endian(params, span) {
                return Some(self.error_type);
            }
            let failable = !from_pages;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // All other conversions (direct pN ↔ string, scalar or single wM ↔ pN,
        // pN ↔ list<b16|b64|u32>, pN ↔ tensor<…>) are refused per #2559.
        self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
        Some(self.error_type)
    }
}
