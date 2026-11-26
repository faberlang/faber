//! Semantic typechecking for the `w1`–`w32` / `verba<magnitudo N>` multi-word family.
//!
//! Covers:
//! - Admitted whole-value equality (`≡`, `≢`) and word-wise bitwise ops (`∧`, `∨`, `⊻`, `¬`).
//! - Refused numeric arithmetic (`+`, `-`, `*`, `/`, `%`, `÷`, unary `-`),
//!   implicit ordering (`≺`, `≤`, `≻`, `≥`), and cross-word shifts (`⇐`, `⇒`).
//! - Explicit conversions (`↦`) per `#2559` (amended `#2553`).

use super::TypeChecker;
use radix_hir::{HirBinOp, HirExpression};
use radix_lexer::{Span, Symbol};
use radix_types::{BitsWidth, IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId};

const WORDS_ARITHMETIC_REFUSED: &str = "words_arithmetic_refused";
const WORDS_ORDERING_REFUSED: &str = "words_ordering_refused";
const WORDS_SHIFT_REFUSED: &str = "words_shift_refused";
const WORDS_OPERAND_MISMATCH: &str = "words_operand_mismatch";

const BITS_CONVERSION_WIDTH_MISMATCH: &str = "bits_conversion_width_mismatch";
const BITS_VIA_CLAUSE_NOT_ALLOWED: &str = "bits_via_clause_not_allowed";
const BITS_VIA_CLAUSE_REQUIRED: &str = "bits_via_clause_required";
const UNSUPPORTED_CONVERSIO: &str = "unsupported_conversio";

enum WordsScalarKind {
    Word32,
    Word64,
    Unsupported,
}

impl TypeChecker<'_> {
    /// Returns the word count `IndexId` if `ty` resolves to `Type::Words`.
    pub(super) fn words_count_of(&self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        let mut current = peeled;
        while let Type::Alias(_, inner) = self.types.get(current) {
            current = *inner;
        }
        match self.types.get(current) {
            Type::Words { count } => Some(*count),
            _ => None,
        }
    }

    /// Refuses unary negation `-x` on a `wN` operand.
    pub(super) fn words_negation(&mut self, operand_ty: TypeId, span: Span) -> Option<TypeId> {
        if self.words_count_of(operand_ty).is_some() {
            self.invalid_operand_types(WORDS_ARITHMETIC_REFUSED, span);
            return Some(self.error_type);
        }
        None
    }

    /// Checks binary operations when either operand is `Type::Words`.
    pub(super) fn words_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: Span,
    ) -> Option<TypeId> {
        let lhs_count = self.words_count_of(lhs_ty);
        let rhs_count = self.words_count_of(rhs_ty);
        if lhs_count.is_none() && rhs_count.is_none() {
            return None;
        }
        let either_error = self.types.equals(lhs_ty, self.error_type)
            || self.types.equals(rhs_ty, self.error_type);
        let same_width =
            matches!((lhs_count, rhs_count), (Some(a), Some(b)) if self.types.index_equals(a, b));

        match op {
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv => {
                if !either_error {
                    self.invalid_operand_types(WORDS_ARITHMETIC_REFUSED, span);
                }
                Some(self.error_type)
            }
            HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
                if !either_error {
                    self.invalid_operand_types(WORDS_ORDERING_REFUSED, span);
                }
                Some(self.error_type)
            }
            HirBinOp::Shl | HirBinOp::Shr => {
                if !either_error {
                    self.invalid_operand_types(WORDS_SHIFT_REFUSED, span);
                }
                Some(self.error_type)
            }
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq => {
                if !either_error && !same_width {
                    self.invalid_operand_types(WORDS_OPERAND_MISMATCH, span);
                }
                Some(self.bool_type())
            }
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                if either_error {
                    return Some(self.error_type);
                }
                if !same_width {
                    self.invalid_operand_types(WORDS_OPERAND_MISMATCH, span);
                    return Some(self.error_type);
                }
                Some(self.resolve_inferred_type(lhs_ty))
            }
            _ => None,
        }
    }

    fn conversion_is_hex(&self, params: &[Symbol]) -> bool {
        params.len() == 1
            && self
                .interner
                .is_some_and(|interner| matches!(interner.resolve(params[0]), "hex" | "Hex"))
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
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::I32 | NumericWidth::U32)
            | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32) => {
                Some(WordsScalarKind::Word32)
            }
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64 | NumericWidth::U64)
            | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => {
                Some(WordsScalarKind::Word64)
            }
            Type::SizedNumeric(..)
            | Type::Primitive(Primitive::Numerus | Primitive::Fractus)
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
            self.check_text_failure_channel(source_ty, result, span);
        }
        result
    }

    pub(super) fn check_words_via_none(&mut self, params: &[Symbol], span: Span) -> bool {
        if !params.is_empty() {
            self.invalid_conversion(BITS_VIA_CLAUSE_NOT_ALLOWED, span);
            return false;
        }
        true
    }

    pub(super) fn check_words_via_endian(&mut self, params: &[Symbol], span: Span) -> bool {
        if params.is_empty() {
            self.invalid_conversion(BITS_VIA_CLAUSE_REQUIRED, span);
            return false;
        }
        if !self.conversion_is_byte_order_only(params) {
            self.invalid_conversion(UNSUPPORTED_CONVERSIO, span);
            return false;
        }
        true
    }

    fn check_words_via_hex(&mut self, params: &[Symbol], span: Span) -> bool {
        if params.is_empty() {
            self.invalid_conversion(BITS_VIA_CLAUSE_REQUIRED, span);
            return false;
        }
        if !self.conversion_is_hex(params) {
            self.invalid_conversion(UNSUPPORTED_CONVERSIO, span);
            return false;
        }
        true
    }

    fn list_words_count(&self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        if let Type::Array(elem) = self.types.get(peeled) {
            self.words_count_of(*elem)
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
            Type::Primitive(Primitive::Octeti) => true,
            Type::Array(elem) => self.bits_width_of(*elem) == Some(BitsWidth::B8),
            _ => false,
        }
    }

    pub(super) fn bounded_b8_list_capacity(&self, ty: TypeId) -> Option<IndexId> {
        let resolved = self.resolve_inferred_type(ty);
        let (_, peeled) = self.types.peel_access_marker(resolved);
        match self.types.get(peeled) {
            Type::BoundedOcteti { capacity } => Some(*capacity),
            Type::BoundedArray { element, capacity }
                if self.bits_width_of(*element) == Some(BitsWidth::B8) =>
            {
                Some(*capacity)
            }
            _ => None,
        }
    }

    /// Checks explicit conversions (`↦`) involving `Type::Words` or `list<wN>`.
    ///
    /// Returns `None` when neither source nor target involves `Type::Words`.
    pub(super) fn check_words_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: Span,
    ) -> Option<TypeId> {
        let src_words = self.words_count_of(source_ty);
        let dst_words = self.words_count_of(target);
        let src_list_words = self.list_words_count(source_ty);
        let dst_list_words = self.list_words_count(target);

        if src_words.is_none()
            && dst_words.is_none()
            && src_list_words.is_none()
            && dst_list_words.is_none()
        {
            return None;
        }

        // 1. wN ↔ wM
        if let (Some(sc), Some(dc)) = (src_words, dst_words) {
            if !self.types.index_equals(sc, dc) {
                self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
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
            self.invalid_conversion(UNSUPPORTED_CONVERSIO, span);
            return Some(self.error_type);
        }

        // 3. wN ↔ peer
        let (count, from_words, peer) = if let Some(sc) = src_words {
            (sc, true, target)
        } else {
            (dst_words?, false, source_ty)
        };

        // 3a. wN ↔ scalar
        if let Some(scalar) = self.classify_words_scalar_peer(peer) {
            let literal_count = self.words_literal_count(count);
            match (scalar, literal_count) {
                (WordsScalarKind::Word32, Some(1)) => {
                    if !self.check_words_via_none(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
                (WordsScalarKind::Word64, Some(2)) => {
                    if !self.check_words_via_endian(params, span) {
                        return Some(self.error_type);
                    }
                    return Some(
                        self.finish_words_conversion(source_ty, target, false, recovery, span),
                    );
                }
                _ => {
                    self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
                    return Some(self.error_type);
                }
            }
        }

        // 3b. wN ↔ list<b32, size N> and checked wN ↔ list<b32>
        if let Some(cap) = self.bounded_b32_list_capacity(peer) {
            if !self.types.index_equals(count, cap) {
                self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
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
            if !self.words_scaled_index_matches(count, cap, 4) {
                self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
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
            Type::Primitive(Primitive::Textus) if !from_words => {
                if !self.check_words_via_hex(params, span) {
                    return Some(self.error_type);
                }
                return Some(self.finish_words_conversion(source_ty, target, true, recovery, span));
            }
            Type::BoundedAscii { capacity } if from_words => {
                if !self.check_words_via_hex(params, span) {
                    return Some(self.error_type);
                }
                if !self.words_scaled_index_matches(count, capacity, 8) {
                    self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
                    return Some(self.error_type);
                }
                return Some(
                    self.finish_words_conversion(source_ty, target, false, recovery, span),
                );
            }
            _ => {}
        }

        self.invalid_conversion(UNSUPPORTED_CONVERSIO, span);
        Some(self.error_type)
    }
}
