//! Semantic typechecking for the `w1`–`w32` / `verba<magnitudo N>` multi-word family.
//!
//! Covers:
//! - Admitted whole-value equality (`≡`, `≢`) and word-wise bitwise ops (`∧`, `∨`, `⊻`, `¬`).
//! - Refused numeric arithmetic (`+`, `-`, `*`, `/`, `%`, `÷`, unary `-`),
//!   implicit ordering (`≺`, `≼`, `≻`, `≽`), and cross-word shifts (`⇐`, `⇒`).
//! - Explicit conversions (`↦`) per `#2559` (amended `#2553`).

use super::TypeChecker;
use radix_hir::{HirBinOp, HirExpression};
use radix_lexer::{Span, Symbol};
use radix_types::{BitsWidth, IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId};

enum WordsScalarKind {
    Word32,
    Word64,
    Unsupported,
}

#[derive(Clone, Copy)]
pub(super) enum WordsKey {
    /// A concrete `w1`..`w32` / `verba<magnitudo N>`.
    Count(IndexId),
    /// A rigid `word W` parameter, whose word count is fixed only per instance.
    Param(Symbol),
}

impl TypeChecker<'_> {
    /// Returns the words pairing key of `ty`, through outer inference, aliases, and access
    /// markers, including an active `word W` parameter.
    pub(super) fn words_key_of(&self, ty: TypeId) -> Option<WordsKey> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        match self.types.get(current) {
            Type::Words { count } => Some(WordsKey::Count(*count)),
            Type::Param(symbol)
                if self.numeric_param_family(*symbol)
                    == Some(radix_syntax::NumericParamKind::Word) =>
            {
                Some(WordsKey::Param(*symbol))
            }
            _ => None,
        }
    }

    fn words_keys_equal(&self, a: WordsKey, b: WordsKey) -> bool {
        match (a, b) {
            (WordsKey::Count(ca), WordsKey::Count(cb)) => self.types.index_equals(ca, cb),
            (WordsKey::Param(pa), WordsKey::Param(pb)) => pa == pb,
            _ => false,
        }
    }

    /// Returns the word count `IndexId` if `ty` resolves to `Type::Words`.
    pub(super) fn words_count_of(&self, ty: TypeId) -> Option<IndexId> {
        match self.words_key_of(ty) {
            Some(WordsKey::Count(count)) => Some(count),
            _ => None,
        }
    }

    /// Refuses unary negation `-x` on a `wN` or `word W` operand.
    pub(super) fn words_negation(&mut self, operand_ty: TypeId, span: Span) -> Option<TypeId> {
        if self.words_key_of(operand_ty).is_some() {
            self.invalid_operand_types(
                radix_diagnostics::DiagnosticId::WordsArithmeticRefused,
                span,
            );
            return Some(self.error_type);
        }
        None
    }

    /// Checks binary operations when either operand is `Type::Words` or `word W`.
    pub(super) fn words_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_key = self.words_key_of(lhs_ty);
        let rhs_key = self.words_key_of(rhs_ty);
        if lhs_key.is_none() && rhs_key.is_none() {
            return None;
        }
        let either_error = self.types.equals(lhs_ty, self.error_type)
            || self.types.equals(rhs_ty, self.error_type);
        let same_width =
            matches!((lhs_key, rhs_key), (Some(a), Some(b)) if self.words_keys_equal(a, b));

        match op {
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WordsArithmeticRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WordsOrderingRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Shl | HirBinOp::Shr => {
                if !either_error {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WordsShiftRefused,
                        span,
                    );
                }
                Some(self.error_type)
            }
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                if !either_error && !same_width {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::WordsOperandMismatch,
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
                        radix_diagnostics::DiagnosticId::WordsOperandMismatch,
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

    fn conversion_is_hex(&self, params: &[Symbol]) -> bool {
        params.len() == 1
            && self
                .interner
                .is_some_and(|interner| interner.resolve(params[0]) == "hex")
    }

    fn words_literal_count(&mut self, count: IndexId) -> Option<u64> {
        let resolved = self.resolve_index(count);
        match self.types.get_index(resolved) {
            IndexExpr::Literal(n) => Some(*n),
            _ => None,
        }
    }

    pub(super) fn words_scaled_index_matches(
        &mut self,
        count: IndexId,
        target_cap: IndexId,
        scale: u64,
    ) -> bool {
        let Some(n) = self.words_literal_count(count) else {
            return false;
        };
        let Some(expected) = n.checked_mul(scale) else {
            return false;
        };
        let resolved_cap = self.resolve_index(target_cap);
        matches!(self.types.get_index(resolved_cap), IndexExpr::Literal(m) if *m == expected)
    }

    fn classify_words_scalar_peer(&self, ty: TypeId) -> Option<WordsScalarKind> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled) {
            Type::Bits(BitsWidth::B32) => Some(WordsScalarKind::Word32),
            Type::Bits(BitsWidth::B64) => Some(WordsScalarKind::Word64),
            Type::Bits(BitsWidth::B8 | BitsWidth::B16) => Some(WordsScalarKind::Unsupported),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
                Some(WordsScalarKind::Word32)
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::U64)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                Some(WordsScalarKind::Word64)
            }
            Type::SizedNumeric(..)
            | Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. } => Some(WordsScalarKind::Unsupported),
            _ => None,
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

    /// Checks explicit conversions (`↦`) involving `Type::Words`, `word W`, or `list<wN>` / `list<W>`.
    ///
    /// Returns `None` when neither source nor target involves `Type::Words` or `word W`.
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

        // 1. wN ↔ wM (including word W)
        if let (Some(sc), Some(dc)) = (src_words, dst_words) {
            if let (WordsKey::Count(sc_idx), WordsKey::Count(dc_idx)) = (sc, dc)
                && !self.types.index_equals(sc_idx, dc_idx)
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

        // 2. list<wN> ↔ list<b32> and list<wN> ↔ list<b8>
        if src_list_words.is_some() || dst_list_words.is_some() {
            let from_words_list = src_list_words.is_some();
            let peer = if from_words_list { target } else { source_ty };
            if self.is_unbounded_b32_list(peer) {
                if !self.check_words_via_none(params, span) {
                    return Some(self.error_type);
                }
                let failable = !from_words_list;
                return Some(
                    self.finish_words_conversion(source_ty, target, failable, recovery, span),
                );
            }
            if self.is_unbounded_b8_list(peer) {
                if !self.check_words_via_endian(params, span) {
                    return Some(self.error_type);
                }
                let failable = !from_words_list;
                return Some(
                    self.finish_words_conversion(source_ty, target, failable, recovery, span),
                );
            }
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }

        // 3. wN ↔ peer
        let (key, from_words, peer) = if let Some(sc) = src_words {
            (sc, true, target)
        } else {
            (dst_words?, false, source_ty)
        };

        // 3a. wN ↔ scalar
        if let Some(scalar) = self.classify_words_scalar_peer(peer) {
            match (scalar, key) {
                (WordsScalarKind::Unsupported, _) => {
                    self.invalid_conversion(
                        radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                (WordsScalarKind::Word32, WordsKey::Count(count)) => {
                    if self.words_literal_count(count) != Some(1) {
                        self.invalid_conversion(
                            radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                            span,
                        );
                        return Some(self.error_type);
                    }
                    if !self.check_words_via_none(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
                (WordsScalarKind::Word32, WordsKey::Param(_)) => {
                    if !self.check_words_via_none(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
                (WordsScalarKind::Word64, WordsKey::Count(count)) => {
                    if self.words_literal_count(count) != Some(2) {
                        self.invalid_conversion(
                            radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                            span,
                        );
                        return Some(self.error_type);
                    }
                    if !self.check_words_via_endian(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
                (WordsScalarKind::Word64, WordsKey::Param(_)) => {
                    if !self.check_words_via_endian(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
            }
        }
        let peer_numeric_resolved = self.numeric_expected_type(self.resolve_inferred_type(peer));
        if let Type::Param(sym) = self.types.get(peer_numeric_resolved)
            && let Some(family) = self.numeric_param_family(*sym)
            && family != radix_syntax::NumericParamKind::Word
        {
            if let WordsKey::Count(count) = key
                && !matches!(self.words_literal_count(count), Some(1 | 2))
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !params.is_empty() && !self.conversion_is_byte_order_only(params) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::UnsupportedConversion,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(self.finish_words_conversion(source_ty, target, false, recovery, span));
        }

        // 3b. wN ↔ list<b32, size N> and checked wN ↔ list<b32>
        if let Some(cap) = self.bounded_b32_list_capacity(peer) {
            if let WordsKey::Count(count) = key
                && !self.types.index_equals(count, cap)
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
            let failable = !from_words;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 3c. wN ↔ list<b8, size 4 * N> and checked wN ↔ list<b8>
        if let Some(cap) = self.bounded_b8_list_capacity(peer) {
            if let WordsKey::Count(count) = key
                && !self.words_scaled_index_matches(count, cap, 4)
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
            let failable = !from_words;
            return Some(self.finish_words_conversion(source_ty, target, failable, recovery, span));
        }

        // 3d. Hex text: string ↦ wN via hex (failable) and wN ↦ ascii<size 8 * N> via hex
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
                if let WordsKey::Count(count) = key
                    && !self.words_scaled_index_matches(count, capacity, 8)
                {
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

        self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
        Some(self.error_type)
    }
}
