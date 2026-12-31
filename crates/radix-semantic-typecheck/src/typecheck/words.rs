//! Word-aligned raw-bits (`words[N]` ≡ `bits[32 * N]`, `w1`..`w32`, `<word W>`)
//! buffer and hex conversion helpers during HIR typechecking.
//!
//! All operators (equality, ordering, bitwise, masked shifts, arithmetic refusal)
//! and exact-width scalar bitcasts live in [`super::bits`], since `words[N]`
//! resolves directly to `bits[32 * N]`. This module owns only the word-aligned
//! buffer/hex rows (`list<b32>`, `list<b8>`, `ascii[8 * N] via hex`, `string ↦ … via hex`)
//! and shared page/word count helpers.

use super::TypeChecker;
use radix_hir::HirExpression;
use radix_lexer::{Span, Symbol};
use radix_types::{BitsWidth, IndexId, Primitive, Type, TypeId};

#[derive(Clone, Copy)]
pub(super) enum WordsKey {
    /// A concrete 32-bit-multiple `bits[32 * N]` with word count `N` (`1..=2047`).
    Fixed(u64),
    /// A symbolic `bits[32 * N]` whose bit-width index is a static multiple of 32.
    Symbolic(IndexId),
    /// A rigid `word W` parameter, whose word count is fixed only per instance.
    Param,
}

impl TypeChecker<'_> {
    /// Returns the word-aligned pairing key of `ty`, through outer inference, aliases,
    /// and access markers, including an active `word W` parameter.
    pub(super) fn words_key_of(&self, ty: TypeId) -> Option<WordsKey> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        match self.types.get(current) {
            Type::Bits(width) => width.word_count().map(|n| WordsKey::Fixed(u64::from(n))),
            Type::SymbolicBits { width }
                if radix_types::numeric_width::is_index_multiple_of_32(*width, self.types) =>
            {
                Some(WordsKey::Symbolic(*width))
            }
            Type::Param(symbol)
                if self.numeric_param_family(*symbol)
                    == Some(radix_syntax::NumericParamKind::Word) =>
            {
                Some(WordsKey::Param)
            }
            _ => None,
        }
    }

    fn conversion_is_hex(&self, params: &[Symbol]) -> bool {
        params.len() == 1
            && self
                .interner
                .is_some_and(|interner| interner.resolve(params[0]) == "hex")
    }

    fn index_literal(&mut self, index: IndexId) -> Option<u64> {
        let resolved = self.resolve_index(index);
        radix_types::evaluate_index_dimension(resolved, self.types)
            .ok()
            .flatten()
    }

    pub(super) fn words_scaled_index_matches(
        &mut self,
        count: IndexId,
        target_cap: IndexId,
        scale: u64,
    ) -> bool {
        let Some(n) = self.index_literal(count) else {
            return false;
        };
        let Some(expected) = n.checked_mul(scale) else {
            return false;
        };
        self.index_literal(target_cap) == Some(expected)
    }

    fn words_key_scaled_matches(&mut self, key: WordsKey, target_cap: IndexId, scale: u64) -> bool {
        match key {
            WordsKey::Fixed(n) => {
                let Some(expected) = n.checked_mul(scale) else {
                    return false;
                };
                self.index_literal(target_cap) == Some(expected)
            }
            WordsKey::Symbolic(bit_width) => {
                // `bit_width` is `32 * N`; check `bit_width * scale == 32 * target_cap`.
                let Ok(lhs) = radix_types::scale_index(self.types, bit_width, scale) else {
                    return false;
                };
                let resolved_cap = self.resolve_index(target_cap);
                let Ok(rhs) = radix_types::scale_index(self.types, resolved_cap, 32) else {
                    return false;
                };
                radix_types::index_terms_linear_equal(lhs, rhs, self.types)
            }
            WordsKey::Param => true,
        }
    }

    pub(super) fn finish_words_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        failable: bool,
        recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> TypeId {
        let result = self.resolve_inferred_type(target);
        if let Some(recovery) = recovery {
            self.note_conversion_recovery_checked(recovery, result);
        } else if failable {
            self.check_conversion_failure_channel(source_ty, result, span);
        }
        result
    }

    pub(super) fn check_words_via_none(&mut self, params: &[Symbol], span: Span) -> bool {
        if !params.is_empty() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return false;
        }
        true
    }

    pub(super) fn check_words_via_endian(&mut self, params: &[Symbol], span: Span) -> bool {
        if params.is_empty() {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::BitsViaClauseRequired, span);
            return false;
        }
        if !self.conversion_is_byte_order_only(params) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return false;
        }
        true
    }

    fn check_words_via_hex(&mut self, params: &[Symbol], span: Span) -> bool {
        if params.is_empty() {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::BitsViaClauseRequired, span);
            return false;
        }
        if !self.conversion_is_hex(params) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return false;
        }
        true
    }

    fn list_words_key(&self, ty: TypeId) -> Option<WordsKey> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        if let Type::Array(elem) = self.types.get(peeled) {
            self.words_key_of(*elem)
        } else {
            None
        }
    }

    pub(super) fn is_unbounded_b32_list(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        matches!(
            self.types.get(peeled),
            Type::Array(elem) if self.bits_width_of(*elem) == Some(BitsWidth::B32)
        )
    }

    pub(super) fn bounded_b32_list_capacity(&self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled) {
            Type::BoundedArray { element, capacity }
                if self.bits_width_of(*element) == Some(BitsWidth::B32) =>
            {
                Some(*capacity)
            }
            _ => None,
        }
    }

    pub(super) fn is_unbounded_b8_list(&self, ty: TypeId) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled) {
            Type::Primitive(Primitive::Bytes) => true,
            Type::Array(elem) => self.bits_width_of(*elem) == Some(BitsWidth::B8),
            _ => false,
        }
    }

    pub(super) fn bounded_b8_list_capacity(&self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled) {
            Type::BoundedBytes { capacity } => Some(*capacity),
            Type::BoundedArray { element, capacity }
                if self.bits_width_of(*element) == Some(BitsWidth::B8) =>
            {
                Some(*capacity)
            }
            _ => None,
        }
    }

    /// Checks word-aligned buffer and hex conversions (`↦`) involving `bits[32 * N]`
    /// (`words[N]` / `w1`..`w32`) or `word W`.
    ///
    /// Returns `None` for all scalar bitcasts and ordinary `list<bN>` conversions so
    /// [`super::bits`] handles them through the unified raw-bits conversion rules.
    pub(super) fn check_words_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> Option<TypeId> {
        let src_words = self.words_key_of(source_ty);
        let dst_words = self.words_key_of(target);
        let src_list_words = self.list_words_key(source_ty);
        let dst_list_words = self.list_words_key(target);

        if src_words.is_none()
            && dst_words.is_none()
            && src_list_words.is_none()
            && dst_list_words.is_none()
        {
            return None;
        }

        // 1. Multi-word list rows: `list<wN>` (N >= 2 or word W) ↔ `list<b32>` (no via),
        //    and wide/param `list<wN>` (N >= 3 or word W) ↔ `list<b8>` (via le|be).
        //    Single-word `list<b32>` and 64-bit `list<b64> ↔ list<b8>` stay in `bits.rs`.
        let src_multi = src_list_words.filter(|k| !matches!(k, WordsKey::Fixed(1)));
        let dst_multi = dst_list_words.filter(|k| !matches!(k, WordsKey::Fixed(1)));
        if src_multi.is_some() || dst_multi.is_some() {
            if src_multi.is_some() && dst_multi.is_some() {
                return None;
            }
            let (list_key, from_words_list, peer) = if let Some(k) = src_multi {
                (k, true, target)
            } else {
                (dst_multi?, false, source_ty)
            };
            let is_wide_or_param = !matches!(list_key, WordsKey::Fixed(1 | 2));
            if self.is_unbounded_b32_list(peer) {
                if !self.check_words_via_none(params, span) {
                    return Some(self.error_type);
                }
                let failable = !from_words_list;
                return Some(
                    self.finish_words_conversion(source_ty, target, failable, recovery, span),
                );
            }
            if is_wide_or_param && self.is_unbounded_b8_list(peer) {
                if !self.check_words_via_endian(params, span) {
                    return Some(self.error_type);
                }
                let failable = !from_words_list;
                return Some(
                    self.finish_words_conversion(source_ty, target, failable, recovery, span),
                );
            }
            return None;
        }

        // 2. Scalar-to-scalar rows belong to `bits.rs` (including `wN ↔ wM` and `wN ↔ scalar`).
        if src_words.is_some() && dst_words.is_some() {
            return None;
        }

        let (key, from_words, peer) = if let Some(sc) = src_words {
            (sc, true, target)
        } else {
            (dst_words?, false, source_ty)
        };

        // 2a. wN ↔ list<b32, [N]> and checked wN ↔ list<b32> (no via)
        if let Some(cap) = self.bounded_b32_list_capacity(peer) {
            if !self.words_key_scaled_matches(key, cap, 1) {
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
            let failable = !from_words;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 2b. wN ↔ list<b8, [4 * N]> and checked wN ↔ list<b8> (requires via le|be)
        if let Some(cap) = self.bounded_b8_list_capacity(peer) {
            if !self.words_key_scaled_matches(key, cap, 4) {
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
            let failable = !from_words;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 2c. Hex text: `string ↦ wN via hex` (failable) and `wN ↦ ascii[8 * N] via hex`
        let peer_resolved = self.resolve_inferred_type(peer);
        let (_, peer_peeled) = self.types.peel_access_marker(peer_resolved);
        match self.types.get(peer_peeled).clone() {
            Type::Primitive(Primitive::String) if !from_words => {
                if !self.check_words_via_hex(params, span) {
                    return Some(self.error_type);
                }
                return Some(self.finish_words_conversion(source_ty, target, true, recovery, span));
            }
            Type::BoundedAscii { capacity } if from_words => {
                if !self.check_words_via_hex(params, span) {
                    return Some(self.error_type);
                }
                if !self.words_key_scaled_matches(key, capacity, 8) {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                return Some(
                    self.finish_words_conversion(source_ty, target, false, recovery, span),
                );
            }
            _ => {}
        }

        // All scalar bitcasts and other rows delegate to `bits.rs` / general conversion dispatch.
        None
    }
}
