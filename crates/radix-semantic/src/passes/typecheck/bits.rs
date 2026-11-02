//! Type-checking rules for raw-bit scalars (`b8`, `b16`, `b32`, `b64`) and conversions.
//!
//! `lookup` delegates contextual integer literals here, `ops` delegates operator cases, and
//! `convert` delegates bits/number and bits-list/text conversions. Types must belong to the
//! checker's table; conversion hint symbols use its interner. Source conversion operands and
//! binary operands are already checked, except that written peer literals can be retyped with
//! bits context. These rules distinguish bit patterns from numeric values; they do not perform
//! conversions, decode text, or implement runtime bit operations. Unary complement stays in `ops`.
//!
//! Dispatch helpers return `None` when ordinary typing should continue and `Some(TypeId)` when
//! they own a result or refusal. `Some` is not proof of validity: errors append diagnostics,
//! usually return `error_type`, but retain a slot type for refused literals and a boolean for
//! invalid comparisons to limit cascades. Inference constraints and expression types may change
//! through delegated checks; returned handles remain local to this checker's type table.
//!
//! Only dynamic `Type::Array` carriers enter the list conversion rows here; bounded and ranged
//! lists are not unwrapped by these helpers. General conversion dispatch and failure-channel
//! policy live in `convert`; semantic finalization and later HIR consumers must still reject
//! error-bearing analysis. This module performs no file I/O and launches no processes.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_types::BitsWidth;

/// Diagnostic issue for arithmetic applied to raw bits instead of numbers.
const BITS_ARITHMETIC_REFUSED: &str = "bits_arithmetic_refused";
/// Diagnostic issue for mixed bits widths or a bits/non-bits operand pairing.
const BITS_OPERAND_MISMATCH: &str = "bits_operand_mismatch";
/// Diagnostic issue for a written integer outside a contextual bits slot's unsigned range.
pub(super) const BITS_LITERAL_OUT_OF_RANGE: &str = "bits_literal_out_of_range";
/// Diagnostic issue for a shift count that is not an integer.
const INTEGER_OPERANDS_REQUIRED: &str = "integer_operands_required";
/// Diagnostic issue for a conversion without a supported bits-width pairing.
const BITS_CONVERSION_WIDTH_MISMATCH: &str = "bits_conversion_width_mismatch";
/// Diagnostic issue for a hint on a bits conversion row that accepts no `via` clause.
pub(super) const BITS_VIA_CLAUSE_NOT_ALLOWED: &str = "bits_via_clause_not_allowed";
/// Diagnostic issue for a width-changing list conversion lacking a recognized endian hint.
const BITS_VIA_CLAUSE_REQUIRED: &str = "bits_via_clause_required";
/// Diagnostic issue for a numeric-list target with hints but no bits-list source.
const CONVERSIO_VIA_TARGET_TAKES_NO_HINT: &str = "conversio_via_target_takes_no_hint";

/// Classification of the scalar or list element opposite a bits type in a conversion.
///
/// Width matching selects bit-pattern reinterpretation rather than numeric value conversion.
/// Unsupported nonnumeric representations are excluded by `bits_conversio_peer` with `None`.
enum BitsConversioPeer {
    /// A bits, integer, or binary floating-point representation of the same width.
    /// The conversion keeps the pattern and interprets it as the target representation.
    SameWidth,
    /// A supported fixed binary representation with a different width. Only list-to-list
    /// conversion can regroup its storage, and that row requires an endian hint.
    OtherWidth,
    /// A numeric representation outside the fixed binary-width rows: unsized `numerus`,
    /// decimal `d64`, or arbitrary-precision `inf`. All are refused by these bits rows.
    Unsized,
}

impl TypeChecker<'_> {
    /// Returns the raw-bits width after resolving inference and peeling access markers/aliases.
    ///
    /// `ty` must belong to this checker's table. `None` means the normalized type is not
    /// `Type::Bits`, including an unresolved inference variable; this does not bind it.
    pub(super) fn bits_width_of(&self, ty: TypeId) -> Option<BitsWidth> {
        match self.types.get(self.bits_type_of(ty)) {
            Type::Bits(width) => Some(*width),
            _ => None,
        }
    }

    /// Normalizes a type for bits dispatch without requiring that it actually be a bits type.
    ///
    /// Resolves inference first, then uses the numeric slot normalizer to peel access markers
    /// and aliases. The same helper supplies an unaliased result type after width recognition.
    fn bits_type_of(&self, ty: TypeId) -> TypeId {
        self.numeric_expected_type(self.resolve_inferred_type(ty))
    }

    /// Returns the bits width requested by an optional expected slot.
    ///
    /// `None` means either no context was supplied or the slot does not normalize to bits;
    /// optional/union carriers are not searched for a bits member.
    pub(super) fn expected_bits_width(&self, expected: Option<TypeId>) -> Option<BitsWidth> {
        self.bits_width_of(expected?)
    }

    /// Recognizes an integer literal node, including any chain of unary negations.
    ///
    /// This is a syntax test, not constant evaluation: arithmetic expressions and named
    /// constants do not qualify even if they could evaluate to integers.
    fn is_written_integer(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) => true,
            HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner) => {
                Self::is_written_integer(inner)
            }
            _ => false,
        }
    }

    /// Checks a written integer using the normalized bits type of its already-typed peer.
    ///
    /// Returns `None` without changing `expr` when the peer is not bits or the syntax is not
    /// a written integer. Otherwise returns `Some` of the contextual expression check, which
    /// may mutate HIR and emit a literal-range diagnostic; the result is not a success flag.
    /// Shift counts must not use this helper: they remain integer values, not bit patterns.
    pub(super) fn bits_peer_literal(
        &mut self,
        expr: &mut HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        self.bits_width_of(peer)?;
        if !Self::is_written_integer(expr) {
            return None;
        }
        let peer = self.bits_type_of(peer);
        Some(self.check_expr_with_expected(expr, Some(peer)))
    }

    /// Validates an integer literal's magnitude for a bits slot, returning its normalized type.
    ///
    /// `slot` must normalize to a bits type of `width`. `Some(magnitude)` is a nonnegative
    /// value carried by the lexer; `None` denotes an integer beyond `u64`, which fits no
    /// supported width. Values must fit the unsigned N-bit range. The 64-bit case is handled
    /// separately so the check never shifts a `u64` by its entire width.
    ///
    /// An out-of-range magnitude appends `bits_literal_out_of_range` but still returns the
    /// slot type to suppress secondary store mismatches. Negative syntax is handled by
    /// `bits_negation`, not by passing a signed value or truncating its magnitude here.
    pub(super) fn bits_literal_type(
        &mut self,
        magnitude: Option<u64>,
        width: BitsWidth,
        slot: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let fits = magnitude.is_some_and(|value| width.bits() == 64 || value >> width.bits() == 0);
        if !fits {
            self.error_issue(
                SemanticErrorKind::TypeMismatch,
                BITS_LITERAL_OUT_OF_RANGE,
                span,
            );
        }
        // A refused literal still takes the cell's type, so the store checks
        // that follow do not pile mismatches on the named refusal.
        self.bits_type_of(slot)
    }

    /// Handles unary negation's bits-specific refusals before or after operand checking.
    ///
    /// `operand_ty == None` selects the pre-check: written integer syntax in an expected
    /// bits slot emits `bits_literal_out_of_range` and returns that slot type. This path does
    /// not visit the operand; the caller must still check it for its own diagnostics.
    /// `Some(ty)` selects the post-check: a bits operand emits `bits_arithmetic_refused` and
    /// returns `Some(error_type)`. Other cases return `None` for ordinary numeric negation.
    pub(super) fn bits_negation(
        &mut self,
        operand: &HirExpression,
        operand_ty: Option<TypeId>,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        match operand_ty {
            None => {
                // `-1` into a b8: a negative written integer fits no bN.
                if self.expected_bits_width(expected).is_some() && Self::is_written_integer(operand)
                {
                    self.error_issue(
                        SemanticErrorKind::TypeMismatch,
                        BITS_LITERAL_OUT_OF_RANGE,
                        operand.span,
                    );
                    return expected.map(|slot| self.bits_type_of(slot));
                }
                None
            }
            Some(ty) => {
                self.bits_width_of(ty)?;
                self.invalid_operand_types(BITS_ARITHMETIC_REFUSED, operand.span);
                Some(self.error_type)
            }
        }
    }

    /// Checks an already-typed binary operand pair using the raw-bits operator rules.
    ///
    /// Equal-width bits compare to boolean or combine bitwise to that bits type. Arithmetic
    /// is refused. Shifts require bits on the left and an integer count on the right; an open
    /// count variable is constrained to `numerus`, not to the left operand's bits width.
    /// `span` identifies the enclosing operand/operator site used for diagnostics.
    ///
    /// Returns `None` when neither operand is bits, or the operator has no rule in this
    /// helper, so callers must continue ordinary dispatch. A handled mismatch appends a named
    /// diagnostic: comparisons keep a boolean result for recovery, while arithmetic, bitwise,
    /// and invalid-shift cases return `Some(error_type)`. Existing error operands suppress
    /// secondary bits diagnostics. This helper binds count inference but does not visit HIR.
    pub(super) fn bits_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let lhs_width = self.bits_width_of(lhs_ty);
        let rhs_width = self.bits_width_of(rhs_ty);
        if lhs_width.is_none() && rhs_width.is_none() {
            return None;
        }
        let either_error = self.resolve_inferred_type(lhs_ty) == self.error_type
            || self.resolve_inferred_type(rhs_ty) == self.error_type;
        match op {
            HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::TrueDiv => {
                if either_error {
                    return Some(self.error_type);
                }
                self.invalid_operand_types(BITS_ARITHMETIC_REFUSED, span);
                Some(self.error_type)
            }
            HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Is
            | HirBinOp::IsNot
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq => {
                if !either_error && lhs_width != rhs_width {
                    self.invalid_operand_types(BITS_OPERAND_MISMATCH, span);
                }
                Some(self.bool_type())
            }
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                if either_error {
                    return Some(self.error_type);
                }
                if lhs_width != rhs_width {
                    self.invalid_operand_types(BITS_OPERAND_MISMATCH, span);
                    return Some(self.error_type);
                }
                Some(self.bits_type_of(lhs_ty))
            }
            HirBinOp::Shl | HirBinOp::Shr => {
                if either_error {
                    return Some(self.error_type);
                }
                // The count is an integer of any width; a `bN` count or a
                // `bN` shifted by a non-integer is a mix.
                if lhs_width.is_none() || rhs_width.is_some() {
                    self.invalid_operand_types(BITS_OPERAND_MISMATCH, span);
                    return Some(self.error_type);
                }
                let count = self.resolve_inferred_type(rhs_ty);
                if self.is_infer(count) {
                    let numerus = self.numerus_type();
                    self.unify_assign_issue(rhs_ty, numerus, span, INTEGER_OPERANDS_REQUIRED);
                } else if self.integer_shape(count).is_none() {
                    self.invalid_operand_types(INTEGER_OPERANDS_REQUIRED, span);
                    return Some(self.error_type);
                }
                Some(self.bits_type_of(lhs_ty))
            }
            _ => None,
        }
    }

    /// Selects the scalar representation compared in a bits conversion.
    ///
    /// If `listed` is true, peels exactly one dynamic `Type::Array` after resolving inference;
    /// otherwise returns the resolved type itself. A non-array is also returned unchanged,
    /// so callers must establish list-to-list shape before using the element result.
    fn bits_conversio_cell(&self, ty: TypeId, listed: bool) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        if listed && let Type::Array(elem) = self.types.get(resolved) {
            return *elem;
        }
        resolved
    }

    /// Classifies a conversion peer by its supported binary width relative to `width`.
    ///
    /// Access markers and aliases use numeric normalization. Sized integers and binary
    /// floats, including both 16-bit float formats, have fixed widths; primitive `fractus`
    /// is treated as 64-bit. Decimal and arbitrary-precision representations use `Unsized`
    /// even when their names contain a storage width. `None` means this peer is outside these
    /// rows and must be left to general conversion dispatch. Does not bind inference variables
    /// or emit diagnostics.
    fn bits_conversio_peer(&self, width: BitsWidth, other: TypeId) -> Option<BitsConversioPeer> {
        use radix_types::NumericWidth as W;
        let other = self.numeric_expected_type(self.resolve_inferred_type(other));
        let same = |bits: u32| {
            if bits == width.bits() {
                BitsConversioPeer::SameWidth
            } else {
                BitsConversioPeer::OtherWidth
            }
        };
        match self.types.get(other) {
            Type::Bits(peer) => Some(same(peer.bits())),
            Type::SizedNumeric(_, W::U8 | W::I8) => Some(same(8)),
            Type::SizedNumeric(_, W::U16 | W::I16 | W::F16 | W::BF16) => Some(same(16)),
            Type::SizedNumeric(_, W::U32 | W::I32 | W::F32) => Some(same(32)),
            Type::SizedNumeric(_, W::U64) => Some(same(64)),
            Type::SizedNumeric(_, W::I64 | W::F64) | Type::Primitive(Primitive::Fractus) => {
                Some(same(64))
            }
            Type::SizedNumeric(_, W::D64 | W::Inf) | Type::Primitive(Primitive::Numerus) => {
                Some(BitsConversioPeer::Unsized)
            }
            _ => None,
        }
    }

    /// Checks dynamic bits-list/text conversions and their recovery or failure-channel context.
    ///
    /// The source is already typed. `Type::Array` with bits elements of width 8, 16, or 32
    /// decodes UTF-8, UTF-16, or UTF-32 to `textus`; the reverse direction encodes infallibly.
    /// Other list elements, scalar bits, and bounded/ranged lists return `None` for general
    /// conversion dispatch. This helper checks types only, not the validity of encoded data.
    ///
    /// A recognized row returns `Some` of the resolved target. A supplied recovery expression
    /// is checked in place as a target-typed store in either direction; absent recovery on a
    /// decode delegates to `convert` for propagation-channel validation. Any diagnostics from
    /// these delegated checks do not replace the returned target type.
    ///
    /// Width 64 or any nonempty `params` emits a named conversion refusal and returns
    /// `Some(error_type)` before checking recovery. An empty hint list is required here;
    /// text encoding selects its code-unit width from the list element, not an endian hint.
    pub(super) fn check_bits_text_conversio(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let is_text = |this: &Self, ty: TypeId| {
            matches!(
                this.types.get(this.resolve_inferred_type(ty)),
                Type::Primitive(Primitive::Textus)
            )
        };
        let list_width =
            |this: &Self, ty: TypeId| match this.types.get(this.resolve_inferred_type(ty)) {
                Type::Array(elem) => this.bits_width_of(*elem),
                _ => None,
            };
        let (width, decode) = if is_text(self, target) && !is_text(self, source_ty) {
            (list_width(self, source_ty)?, true)
        } else if is_text(self, source_ty) && !is_text(self, target) {
            (list_width(self, target)?, false)
        } else {
            return None;
        };
        let result = self.resolve_inferred_type(target);
        if matches!(width, BitsWidth::B64) {
            self.invalid_conversion(BITS_CONVERSION_WIDTH_MISMATCH, span);
            return Some(self.error_type);
        }
        if !params.is_empty() {
            self.invalid_conversion(BITS_VIA_CLAUSE_NOT_ALLOWED, span);
            return Some(self.error_type);
        }
        if let Some(recovery) = recovery {
            self.note_conversio_recovery_checked(recovery, result);
        } else if decode {
            self.check_conversio_propagation_channel(source_ty, result, span);
        }
        Some(result)
    }

    /// Checks bits/numeric conversion rows for scalars and dynamic list elements.
    ///
    /// Both type handles must belong to this checker and the source must already be typed.
    /// Scalars or list elements at the same supported binary width reinterpret the pattern
    /// without hints. Scalar width changes and unsized/decimal peers emit a width mismatch.
    /// A width-changing list-to-list row instead requires a recognized endian hint in
    /// `params`, resolved with the checker's interner. This helper tests for the presence of
    /// such a hint; syntax and hint-name validation belong to parsing and lowering, not this
    /// width check. Without an interner, no endian hint is recognized.
    ///
    /// `Some(resolved_target)` means a row was accepted, and `Some(error_type)` means a named
    /// refusal was appended. `None` delegates unsupported peer shapes to ordinary conversion
    /// rules and also delegates an identity conversion with no hints. Identity and same-width
    /// bits conversions refuse any hint. As an additional guard, a hinted numeric-list target
    /// without a bits-list source is refused here even when neither side contains bits.
    ///
    /// Only `Type::Array` is unwrapped for list rows; bounded/ranged carriers are not treated
    /// as dynamic lists. No expressions are visited or rewritten here. The caller in `convert`
    /// checks a recovery expression after an accepted result and owns subsequent dispatch.
    pub(super) fn check_bits_conversio(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let has_hint = !params.is_empty();
        let scalar = (self.bits_width_of(source_ty), self.bits_width_of(target));
        let listed = |this: &Self, ty: TypeId| match this.types.get(this.resolve_inferred_type(ty))
        {
            Type::Array(elem) => this.bits_width_of(*elem).is_some(),
            _ => false,
        };
        let is_list = |this: &Self, ty: TypeId| {
            matches!(
                this.types.get(this.resolve_inferred_type(ty)),
                Type::Array(_)
            )
        };
        let lists = if scalar.0.is_some() || scalar.1.is_some() {
            false
        } else if (listed(self, source_ty) && is_list(self, target))
            || (listed(self, target) && is_list(self, source_ty))
        {
            true
        } else {
            // A numeric list target takes a `via` clause only from a bits
            // list (the lowering lets the clause through on any numeric list,
            // since only the checker sees the source).
            if has_hint
                && let Type::Array(elem) = self.types.get(self.resolve_inferred_type(target))
                && matches!(
                    self.types.get(self.numeric_expected_type(*elem)),
                    Type::SizedNumeric(..)
                        | Type::Primitive(Primitive::Numerus | Primitive::Fractus)
                )
            {
                self.invalid_conversion(CONVERSIO_VIA_TARGET_TAKES_NO_HINT, span);
                return Some(self.error_type);
            }
            return None;
        };
        let source_cell = self.bits_conversio_cell(source_ty, lists);
        let target_cell = self.bits_conversio_cell(target, lists);
        let (width, other) = match (
            self.bits_width_of(source_cell),
            self.bits_width_of(target_cell),
        ) {
            (Some(width), _) => (width, target_cell),
            (None, Some(width)) => (width, source_cell),
            (None, None) => return None,
        };
        // Let general conversion dispatch own identity conversions, but reject hints first:
        // otherwise its identity fast path would silently ignore an inapplicable clause.
        if self.types.equals(
            self.resolve_inferred_type(source_ty),
            self.resolve_inferred_type(target),
        ) {
            if has_hint {
                self.invalid_conversion(BITS_VIA_CLAUSE_NOT_ALLOWED, span);
                return Some(self.error_type);
            }
            return None;
        }
        let issue = match self.bits_conversio_peer(width, other)? {
            BitsConversioPeer::SameWidth if has_hint => BITS_VIA_CLAUSE_NOT_ALLOWED,
            BitsConversioPeer::SameWidth => return Some(self.resolve_inferred_type(target)),
            BitsConversioPeer::OtherWidth if lists && self.conversio_has_endian_hint(params) => {
                return Some(self.resolve_inferred_type(target));
            }
            BitsConversioPeer::OtherWidth if lists => BITS_VIA_CLAUSE_REQUIRED,
            BitsConversioPeer::OtherWidth | BitsConversioPeer::Unsized => {
                BITS_CONVERSION_WIDTH_MISMATCH
            }
        };
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }
}
