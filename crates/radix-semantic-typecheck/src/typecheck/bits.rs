//! Raw-bit scalar admission and explicit conversion rules during HIR typechecking.
//!
//! These rules distinguish `b8`, `b16`, `b32`, and `b64` bit patterns from numeric values.
//! `lookup::literal_type` supplies literal magnitudes and expected slots; `ops` and
//! `scalar_text` supply typed operands and peer context; `convert::check_conversion` supplies
//! typed sources, declared targets, hint symbols, and optional recovery expressions. Unary
//! complement remains in `ops`; this module neither executes bit operations nor converts data.
//!
//! Every `TypeId` must be valid in the checker's type table, with acyclic alias/substitution
//! chains. Hint symbols must belong to its interner when one is present. Binary operands and
//! conversion sources have already been checked; a written peer literal may be checked again
//! under bits context. Dynamic `Type::Array` carriers alone enter the list rows here. Other
//! carrier shapes and conversion rows remain the responsibility of `convert`.
//!
//! Dispatch helpers return `None` to continue ordinary typing and `Some(TypeId)` for a handled
//! case, including refusal. Diagnostics, not a returned type, determine acceptance: refused
//! literals retain their slot type, invalid comparisons retain boolean, and other refusals
//! normally return `error_type`. Diagnostics and delegated HIR/inference mutations are not
//! rolled back. Even read-only type queries may path-compress existing inference substitutions.
//!
//! `expr` records operator results on HIR after `ops` dispatch; `convert` coordinates
//! conversion recovery and failure-channel policy. `finalize` later resolves collected type
//! facts into HIR, and subsequent semantic analyses must still succeed before source emission
//! or HIR-to-MIR lowering. This module performs no file I/O, launches no processes, and provides
//! no runtime validation of shift counts, encoded text, or list regrouping.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_types::BitsWidth;

/// Classification of the scalar or list element opposite a bits type in a conversion.
///
/// Width matching selects bit-pattern reinterpretation rather than numeric value conversion.
/// This classifies representations only, not list lengths or runtime payload validity.
/// Unsupported peers, such as text and policy-wrapped numbers, are excluded by
/// `bits_conversion_peer` with `None` so that other conversion rules can consider them.
enum BitsConversionPeer {
    /// A bits, integer, or binary floating-point representation of the same width.
    /// The conversion keeps the pattern and interprets it as the target representation.
    SameWidth,
    /// A supported fixed binary representation with a different width. Only list-to-list
    /// conversion can regroup its storage, and that row requires an endian hint.
    OtherWidth,
    /// A numeric representation outside the fixed binary-width rows: unsized `numerus`
    /// or `fractus`, decimal `d64`, or arbitrary-precision `inf`. All are refused.
    Unsized,
    /// A policy-wrapped or ranged numeric representation (`wrapping<…>`, `saturating<…>`,
    /// `trapping<…>`, policy/ranged floats). All are refused as non-raw representations.
    NonRaw,
}

/// Pairing identity of a raw-bits operand: a concrete width, a `bits B` parameter,
/// or a symbolic parameterized `bits[W]` extent.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BitsKey {
    /// A concrete `bits[1]`..`bits[64]` (including `b8`..`b64`).
    Width(BitsWidth),
    /// A rigid `bits B` parameter, whose width is fixed only per instance.
    Param(radix_lexer::Symbol),
    /// A symbolic `bits[W]` whose width is an index expression over `size` parameters.
    Symbolic(radix_types::IndexId),
}

impl TypeChecker<'_> {
    /// Returns the bits pairing key of `ty`, through the same normalization as
    /// `bits_width_of`, including an active `bits B` parameter or symbolic `bits[W]`.
    pub(super) fn bits_key_of(&self, ty: TypeId) -> Option<BitsKey> {
        match self.types.get(self.bits_type_of(ty)) {
            Type::Bits(width) => Some(BitsKey::Width(*width)),
            Type::SymbolicBits { width } => Some(BitsKey::Symbolic(*width)),
            Type::Param(symbol)
                if matches!(
                    self.numeric_param_family(*symbol),
                    Some(
                        radix_syntax::NumericParamKind::Bits | radix_syntax::NumericParamKind::Word
                    )
                ) =>
            {
                Some(BitsKey::Param(*symbol))
            }
            _ => None,
        }
    }

    /// Whether two optional bits pairing keys denote the same width (up to linear
    /// index equivalence for symbolic widths such as `S + E + M` vs `M + E + S`).
    fn bits_keys_equal(&self, lhs: Option<BitsKey>, rhs: Option<BitsKey>) -> bool {
        match (lhs, rhs) {
            (Some(BitsKey::Width(a)), Some(BitsKey::Width(b))) => a == b,
            (Some(BitsKey::Param(a)), Some(BitsKey::Param(b))) => a == b,
            (Some(BitsKey::Symbolic(a)), Some(BitsKey::Symbolic(b))) => {
                radix_types::index_terms_linear_equal(a, b, self.types)
            }
            _ => false,
        }
    }

    /// Whether `ty` is an active `bits B` parameter.
    pub(super) fn is_bits_param_type(&self, ty: TypeId) -> bool {
        matches!(self.bits_key_of(ty), Some(BitsKey::Param(_)))
    }

    /// Whether `ty` is a `bits B` parameter or a symbolic `bits[W]` type whose
    /// concrete width is only known at specialization.
    pub(super) fn is_symbolic_or_param_bits_type(&self, ty: TypeId) -> bool {
        matches!(
            self.bits_key_of(ty),
            Some(BitsKey::Param(_) | BitsKey::Symbolic(_))
        )
    }

    /// Returns a raw-bits width through outer inference, aliases, and an access marker.
    ///
    /// `ty` must belong to this checker's table. `None` means the normalized type is not
    /// `Type::Bits`, including an unresolved inference variable. Does not bind an unknown
    /// variable or emit diagnostics, but resolution may path-compress existing substitutions.
    pub(super) fn bits_width_of(&self, ty: TypeId) -> Option<BitsWidth> {
        match self.types.get(self.bits_type_of(ty)) {
            Type::Bits(width) => Some(*width),
            _ => None,
        }
    }

    /// Normalizes a type for bits dispatch without requiring that it actually be a bits type.
    ///
    /// Resolves outer inference and aliases first, then uses `numeric_expected_type` to peel
    /// aliases and at most one access marker. This is not recursive structural normalization:
    /// applied alias bodies and optional/union members are not searched. The result need not
    /// be bits; callers establish that separately before using it as a bits result type.
    fn bits_type_of(&self, ty: TypeId) -> TypeId {
        self.numeric_expected_type(self.resolve_inferred_type(ty))
    }

    /// Recognizes an integer literal node, including any chain of unary negations.
    ///
    /// This is a syntax test, not constant evaluation: arithmetic expressions and named
    /// constants do not qualify even if they could evaluate to integers. Recognizing nested
    /// negations does not cancel their signs or establish that the expression fits a bits slot.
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
    /// a written integer. Otherwise checks under the peer's unaliased, access-free value type
    /// and returns `Some` of the contextual result. The delegated check records expression
    /// types and may rewrite HIR, constrain inference, or emit diagnostics; this is not merely
    /// a range predicate, and `Some` is not a success flag. The operand may already have been
    /// checked without bits context, as in `scalar_text`'s comparison dispatch.
    ///
    /// Shift counts must not use this helper: they remain integer values, not bit patterns.
    pub(super) fn bits_peer_literal(
        &mut self,
        expr: &mut HirExpression,
        peer: TypeId,
    ) -> Option<TypeId> {
        self.bits_key_of(peer)?;
        if !Self::is_written_integer(expr) {
            return None;
        }
        let peer = self.bits_type_of(peer);
        Some(self.check_expr_with_expected(expr, Some(peer)))
    }

    /// Validates an integer literal's magnitude for a bits slot, returning its normalized type.
    ///
    /// `slot` must normalize to a bits type of `width`; this relationship is supplied by
    /// `lookup::literal_type`, not checked again here. `Some(magnitude)` is a nonnegative
    /// value carried by the lexer; `None` denotes an integer beyond `u64`, which fits no
    /// supported width. Values must fit the unsigned N-bit range, including zero.
    ///
    /// An out-of-range magnitude appends a `TypeMismatch` with issue `bits_literal_out_of_range`
    /// at `span` but still returns the normalized slot type to suppress secondary store
    /// mismatches. It does not truncate the literal or annotate its HIR node; the expression
    /// checker records the result. Negative syntax is handled by `bits_negation`, not by
    /// passing a signed value or truncating its magnitude here.
    pub(super) fn bits_literal_type(
        &mut self,
        magnitude: Option<u64>,
        width: BitsWidth,
        slot: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        // Short-circuit widths >= 64: any u64 fits in 64+ bits.
        let fits = magnitude.is_some_and(|value| width.bits() >= 64 || value >> width.bits() == 0);
        if !fits {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::BitsLiteralOutOfRange,
                span,
            );
        }
        // A refused literal still takes the cell's type, so the store checks
        // that follow do not pile mismatches on the named refusal.
        self.bits_type_of(slot)
    }

    /// Validates an arbitrary-precision nonnegative literal for a wide `bits[W]` slot.
    pub(super) fn bits_big_literal_type(
        &mut self,
        digits: &str,
        width: BitsWidth,
        slot: TypeId,
        span: radix_lexer::Span,
    ) -> TypeId {
        let fits = radix_types::big_literal::parse_big_literal(digits).is_some_and(|value| {
            !value.is_negative() && value.bit_len() <= u64::from(width.bits_u16())
        });
        if !fits {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::BitsLiteralOutOfRange,
                span,
            );
        }
        self.bits_type_of(slot)
    }

    /// Handles unary negation's bits-specific refusals before or after operand checking.
    ///
    /// `operand_ty == None` selects the pre-check, not an unknown operand type: written
    /// integer syntax in an expected bits slot emits `bits_literal_out_of_range` at the
    /// operand span and returns that normalized slot type. This is a syntactic refusal even
    /// for zero or nested negations. It does not visit the operand; `ops::check_unary` still
    /// checks the operand without that expectation to retain its own diagnostics.
    ///
    /// `Some(ty)` selects the post-check: a bits operand emits `bits_arithmetic_refused` and
    /// returns `Some(error_type)`, regardless of `expected`. Other cases return `None` for
    /// ordinary numeric negation. Neither path annotates HIR or computes a negated value.
    pub(super) fn bits_negation(
        &mut self,
        operand: &HirExpression,
        operand_ty: Option<TypeId>,
        expected: Option<TypeId>,
    ) -> Option<TypeId> {
        match operand_ty {
            None => {
                // Test syntax before numeric typing, so even `-0` is refused as a written
                // negation rather than admitted by evaluating its magnitude.
                if expected.and_then(|slot| self.bits_key_of(slot)).is_some()
                    && Self::is_written_integer(operand)
                {
                    self.error_id(
                        SemanticErrorKind::TypeMismatch,
                        radix_diagnostics::DiagnosticId::BitsLiteralOutOfRange,
                        operand.span,
                    );
                    return expected.map(|slot| self.bits_type_of(slot));
                }
                None
            }
            Some(ty) => {
                self.bits_key_of(ty)?;
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::BitsArithmeticRefused,
                    operand.span,
                );
                Some(self.error_type)
            }
        }
    }

    /// Checks an already-typed binary operand pair using the raw-bits operator rules.
    ///
    /// Equal-width bits compare to boolean or combine bitwise to the normalized left bits
    /// type. Arithmetic is refused even at equal widths. Shifts require bits on the left;
    /// a bits count is a pairing mismatch. Other counts use `ops::integer_shape`, whose
    /// current `Number` classification includes decimal carriers as well as integers.
    /// A monomorphic count inference variable is constrained to `numerus`, not to the bits width.
    /// `span` is the diagnostic site chosen by the caller (normally the left operand).
    ///
    /// Returns `None` when neither operand is bits, or the operator has no rule here, so
    /// callers must continue ordinary dispatch. A handled mismatch appends an
    /// `OperandTypesInvalid` diagnostic: comparisons keep a boolean result for recovery,
    /// while arithmetic, bitwise, and invalid-shift cases return `Some(error_type)`.
    /// Existing error operands suppress secondary bits diagnostics; they do not change a
    /// comparison's boolean result. Apart from shift-count inference, unknown peers are not
    /// unified to a bits type.
    ///
    /// This helper does not visit HIR or validate the count's value. `ops` rejects foldable
    /// negative counts before dispatching here; this type result alone proves neither
    /// nonnegativity nor that the count is smaller than the bits width.
    pub(super) fn bits_binary(
        &mut self,
        op: HirBinOp,
        lhs_ty: TypeId,
        rhs_ty: TypeId,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let lhs_width = self.bits_key_of(lhs_ty);
        let rhs_width = self.bits_key_of(rhs_ty);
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
                self.invalid_operand_types(
                    radix_diagnostics::DiagnosticId::BitsArithmeticRefused,
                    span,
                );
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
                if !either_error && !self.bits_keys_equal(lhs_width, rhs_width) {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::BitsOperandMismatch,
                        span,
                    );
                }
                // Keep the predicate's type after a mismatch so enclosing conditions do not
                // add a boolean-store error to the operand diagnostic.
                Some(self.bool_type())
            }
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                if either_error {
                    return Some(self.error_type);
                }
                if !self.bits_keys_equal(lhs_width, rhs_width) {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::BitsOperandMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                Some(self.bits_type_of(lhs_ty))
            }
            HirBinOp::Shl | HirBinOp::Shr => {
                if either_error {
                    return Some(self.error_type);
                }
                // A bits pattern is not a count. Keep pairing errors separate from an
                // otherwise shaped count that fails the numeric-family check below.
                if lhs_width.is_none() || rhs_width.is_some() {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::BitsOperandMismatch,
                        span,
                    );
                    return Some(self.error_type);
                }
                let count = self.resolve_inferred_type(rhs_ty);
                if self.is_infer(count) {
                    let number = self.number_type();
                    self.unify_assign_issue(
                        rhs_ty,
                        number,
                        span,
                        radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired,
                    );
                } else if self.integer_shape(count).is_none() {
                    self.invalid_operand_types(
                        radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired011,
                        span,
                    );
                    return Some(self.error_type);
                }
                Some(self.bits_type_of(lhs_ty))
            }
            _ => None,
        }
    }

    /// Selects the scalar representation compared in a bits conversion.
    ///
    /// If `listed` is true, peels exactly one dynamic `Type::Array` after resolving outer
    /// inference and aliases; otherwise returns the resolved type itself. The extracted
    /// element is not further resolved here. A non-array is also returned unchanged, so
    /// callers must establish list-to-list shape before using the element result. Access
    /// markers on the carrier and bounded/ranged lists are not peeled.
    fn bits_conversion_cell(&self, ty: TypeId, listed: bool) -> TypeId {
        let resolved = self.resolve_inferred_type(ty);
        if listed && let Type::Array(elem) = self.types.get(resolved) {
            return *elem;
        }
        resolved
    }

    /// Classifies a conversion peer by its supported binary width relative to `width`.
    ///
    /// Access markers and aliases use numeric normalization. Sized integers and binary
    /// floats, including both 16-bit float formats, have fixed widths. Unsized `numerus`
    /// Unsized `numerus` and `fractus` and `inf` use `Unsized`. Fixed-width
    /// decimal `d64` has bit width 64 for scalar bitcasts and `NonRaw` for lists.
    /// Policy-wrapped and ranged numeric types use `NonRaw`. `None` means this
    /// peer is outside these rows and must be left to general conversion dispatch.
    /// Does not bind inference variables or emit diagnostics, though resolving
    /// existing substitutions may path-compress them.
    fn bits_conversion_peer(
        &self,
        width: BitsWidth,
        other: TypeId,
        lists: bool,
    ) -> Option<BitsConversionPeer> {
        use radix_types::NumericWidth as W;
        let other = self.numeric_expected_type(self.resolve_inferred_type(other));
        let same = |bits: u32| {
            if bits == width.bits() {
                BitsConversionPeer::SameWidth
            } else {
                BitsConversionPeer::OtherWidth
            }
        };
        match self.types.get(other) {
            Type::Bits(peer) => {
                if lists && (width.bits_u16() % 8 != 0 || peer.bits_u16() % 8 != 0) {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(peer.bits()))
                }
            }
            Type::SizedNumeric(Primitive::Int, w) if w.int_bit_width().is_some() => {
                let bits = u32::from(w.int_bit_width().unwrap_or(0));
                if lists && (w.is_non_native_int() || w.is_wide_int() || width.is_non_byte()) {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(bits))
                }
            }
            Type::SizedNumeric(Primitive::Float, W::F16 | W::BF16) => {
                if lists && width.is_non_byte() {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(16))
                }
            }
            Type::SizedNumeric(Primitive::Float, W::F32) => {
                if lists && width.is_non_byte() {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(32))
                }
            }
            Type::SizedNumeric(Primitive::Float, W::F64) => {
                if lists && width.is_non_byte() {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(64))
                }
            }
            Type::SizedNumeric(Primitive::Float, W::FloatBits(format)) => {
                let total = u32::from(format.total_bits());
                if lists && (!matches!(total, 8 | 16 | 32 | 64) || width.is_non_byte()) {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(total))
                }
            }
            Type::SizedNumeric(Primitive::Int, W::D64) => {
                if lists {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(64))
                }
            }
            Type::SizedNumeric(Primitive::Int, W::DecimalBits(format)) => {
                if lists {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(u32::from(format.bits())))
                }
            }
            Type::Primitive(Primitive::Float) if lists => {
                if width.is_non_byte() {
                    Some(BitsConversionPeer::NonRaw)
                } else {
                    Some(same(64))
                }
            }
            Type::SizedNumeric(_, W::Inf)
            | Type::Primitive(
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal,
            ) => Some(BitsConversionPeer::Unsized),
            Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(..)
            | Type::RangedFloat { .. } => Some(BitsConversionPeer::NonRaw),
            _ => None,
        }
    }

    /// Checks dynamic bits-list/text conversions and their recovery or failure-channel context.
    ///
    /// The source is already typed. Admits `Type::Array` with bits elements of width 8, 16,
    /// or 32 as UTF-8, UTF-16, or UTF-32 decoding rows to `textus`; the reverse direction is
    /// an infallible encoding row. This is type admission, not a check of encoded contents.
    /// Outer inference and aliases are resolved, but access markers on text/list carriers
    /// are not peeled. Non-bits elements, scalar bits, and bounded/ranged lists return
    /// `None` so general conversion dispatch can consider them.
    ///
    /// A recognized row returns `Some` of the resolved target. `Some(recovery)` supplies an
    /// inline default, checked in place as a target-typed store in either direction. Without
    /// recovery, only decode requests `check_conversion_propagation_channel` in `convert`.
    /// Its current failure classifier recognizes `b8` lists as octets, but not `b16`/`b32`
    /// lists, so that delegation does not validate channels for the latter decodes.
    /// Diagnostics from recovery/channel checks do not replace the returned target type.
    ///
    /// Width 64 emits `bits_conversion_width_mismatch`; otherwise any nonempty `params`
    /// emits `bits_via_clause_not_allowed`. Both are `ConversionInvalid` diagnostics at
    /// `span` and return `Some(error_type)` before checking recovery. Width is checked first
    /// so an unsupported text representation is not reported merely as a misplaced hint.
    /// An empty hint list is required: the element width selects the encoding, not byte order.
    pub(super) fn check_bits_text_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        // Carrier recognition is deliberately narrower than scalar width lookup: resolve
        // outer aliases/inference here, but leave non-array and access-marked carriers to
        // the general conversion dispatcher.
        let is_text = |this: &Self, ty: TypeId| {
            matches!(
                this.types.get(this.resolve_inferred_type(ty)),
                Type::Primitive(Primitive::String)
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
        if !matches!(width, BitsWidth::B8 | BitsWidth::B16 | BitsWidth::B32) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                span,
            );
            return Some(self.error_type);
        }
        if !params.is_empty() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return Some(self.error_type);
        }
        if let Some(recovery) = recovery {
            self.note_conversion_recovery_checked(recovery, result);
        } else if decode {
            self.check_conversion_propagation_channel(source_ty, result, span);
        }
        Some(result)
    }

    /// Checks a conversion with a `bits B` scalar or list-element side, once at definition.
    ///
    /// Width-independent refusals are reported here: an unsized peer other than scalar
    /// `bits B ↦ numerus`, or a decimal or `inf` peer
    /// (`bits_conversion_width_mismatch`), any `via` clause on a scalar or text row
    /// (`bits_via_clause_not_allowed`), any non-endian `via` clause on a list-to-list row,
    /// and any peer outside the fixed binary-width / bits-list-text rows
    /// (`unsupported_conversio`). Rows whose legality depends on `B`'s width (equal bit
    /// width, `via le|be` required or forbidden on list regrouping, `b64` text) are admitted
    /// here and judged per instance by `numeric_specialize`. `None` when neither side
    /// involves a `bits B` parameter.
    pub(super) fn check_bits_param_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let element = |this: &Self, ty: TypeId| match this.types.get(this.resolve_inferred_type(ty))
        {
            Type::Array(elem) => Some(*elem),
            _ => None,
        };
        let source_is_scalar_param = self.is_bits_param_type(source_ty);
        let target_is_scalar_param = self.is_bits_param_type(target);
        let scalar_param = source_is_scalar_param || target_is_scalar_param;
        let source_elem = element(self, source_ty);
        let target_elem = element(self, target);
        let source_is_list_param = source_elem.is_some_and(|e| self.is_bits_param_type(e));
        let target_is_list_param = target_elem.is_some_and(|e| self.is_bits_param_type(e));
        let list_param = source_is_list_param || target_is_list_param;
        if !scalar_param && !list_param {
            return None;
        }
        let result = self.resolve_inferred_type(target);
        let is_unsized_peer = |this: &Self, resolved: TypeId| match this.types.get(resolved) {
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float) => true,
            Type::SizedNumeric(_, width) => width.is_unbounded(),
            _ => false,
        };
        let is_fixed_binary_peer = |this: &Self, resolved: TypeId, in_list: bool| match this
            .types
            .get(resolved)
        {
            Type::Bits(_) => true,
            Type::SizedNumeric(_, width) => {
                !width.is_unbounded()
                    && !(in_list
                        && (width.is_decimal() || width.is_non_native_int() || width.is_wide_int()))
            }
            Type::Param(sym) => this.numeric_param_family(*sym).is_some(),
            _ => false,
        };

        if scalar_param {
            if list_param {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::UnsupportedConversion,
                    span,
                );
                return Some(self.error_type);
            }
            let other = if source_is_scalar_param {
                target
            } else {
                source_ty
            };
            let other_resolved = self.numeric_expected_type(self.resolve_inferred_type(other));
            if self.types.equals(other_resolved, self.error_type) {
                return Some(self.error_type);
            }
            // Its width and possible failure channel are decided on each concrete instance.
            let bits_to_int = source_is_scalar_param
                && matches!(
                    self.types.get(other_resolved),
                    Type::Primitive(Primitive::Int | Primitive::Signed)
                );
            if is_unsized_peer(self, other_resolved) && !bits_to_int {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            if !bits_to_int && !is_fixed_binary_peer(self, other_resolved, false) {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::UnsupportedConversion,
                    span,
                );
                return Some(self.error_type);
            }
            if !params.is_empty() {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(result);
        }

        let other = if source_is_list_param {
            target
        } else {
            source_ty
        };
        let other_resolved = self.resolve_inferred_type(other);
        if self.types.equals(other_resolved, self.error_type) {
            return Some(self.error_type);
        }
        if matches!(
            self.types.get(other_resolved),
            Type::Primitive(Primitive::String)
        ) {
            if !params.is_empty() {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                    span,
                );
                return Some(self.error_type);
            }
            return Some(result);
        }
        let (Some(src_elem), Some(dst_elem)) = (source_elem, target_elem) else {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        };
        let other_elem = if source_is_list_param {
            dst_elem
        } else {
            src_elem
        };
        let other_elem_resolved =
            self.numeric_expected_type(self.resolve_inferred_type(other_elem));
        if self.types.equals(other_elem_resolved, self.error_type) {
            return Some(self.error_type);
        }
        if is_unsized_peer(self, other_elem_resolved) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                span,
            );
            return Some(self.error_type);
        }
        if !is_fixed_binary_peer(self, other_elem_resolved, true) {
            self.invalid_conversion(radix_diagnostics::DiagnosticId::UnsupportedConversion, span);
            return Some(self.error_type);
        }
        if !params.is_empty() && !self.conversion_has_endian_hint(params) {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return Some(self.error_type);
        }
        Some(result)
    }

    /// Checks bits/numeric conversion rows for scalars and dynamic list elements.
    ///
    /// Both type handles must belong to this checker and the source must already be typed.
    /// `convert::check_conversion` tries the direct octet/numeric-list rows first, then calls
    /// this helper before bits-list/text decoding and the general identity fast path.
    /// Scalar bits take precedence over list recognition; mixed scalar/list shapes are not
    /// flattened into element conversions.
    ///
    /// Scalars or list elements at the same supported binary width reinterpret the pattern
    /// without hints. Scalar width changes and unsized/decimal peers emit a width mismatch.
    /// A width-changing list-to-list row instead requires a recognized endian hint in
    /// `params`, resolved with the checker's interner. `conversion_has_endian_hint` recognizes
    /// `be`, `Be`, `le`, or `Le`; this helper tests presence, not hint uniqueness or validity
    /// of every parameter. Parsing owns clause syntax; lowering checks known hint names and
    /// target-family eligibility. Without an interner, no endian hint is recognized, even
    /// when `params` is nonempty.
    ///
    /// `Some(resolved_target)` means this pairing was admitted, while `Some(error_type)`
    /// means a `ConversionInvalid` diagnostic was appended at `span`. Neither erases earlier
    /// source diagnostics. `None` delegates unsupported peer shapes to ordinary rules and
    /// also delegates an identity conversion with no hints. Identity and same-width bits
    /// conversions refuse any hint. As an additional guard, a hinted numeric-list target
    /// without a bits-list source is refused here even when neither side contains bits.
    ///
    /// Only an outer-alias/inference-resolved `Type::Array` is unwrapped for list rows;
    /// access-marked, bounded, and ranged carriers are not treated as dynamic lists.
    /// This checks representation widths, not list length/divisibility or runtime data.
    /// No expressions are visited or rewritten and no propagation channel is requested.
    /// After an admitted result, `convert` checks any supplied recovery expression; on a
    /// local refusal it returns immediately without that check.
    pub(super) fn check_bits_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let has_hint = !params.is_empty();
        if let Some(res) = self.check_symbolic_bits_conversion(source_ty, target, params, span) {
            return Some(res);
        }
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
        // An endian clause describes regrouping list storage, not a scalar width change.
        // Decide the outer shape before inspecting a single element from each list.
        let lists = if scalar.0.is_some() || scalar.1.is_some() {
            false
        } else if (listed(self, source_ty) && is_list(self, target))
            || (listed(self, target) && is_list(self, source_ty))
        {
            true
        } else {
            // Lowering admits the clause based on a numeric-list target alone. Only this
            // phase also knows whether the source is a bits list, which the row requires.
            if has_hint
                && let Type::Array(elem) = self.types.get(self.resolve_inferred_type(target))
                && matches!(
                    self.types.get(self.numeric_expected_type(*elem)),
                    Type::SizedNumeric(..)
                        | Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
                )
            {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint,
                    span,
                );
                return Some(self.error_type);
            }
            return None;
        };
        let source_cell = self.bits_conversion_cell(source_ty, lists);
        let target_cell = self.bits_conversion_cell(target, lists);
        let (width, other) = match (
            self.bits_width_of(source_cell),
            self.bits_width_of(target_cell),
        ) {
            (Some(width), _) => (width, target_cell),
            (None, Some(width)) => (width, source_cell),
            (None, None) => return None,
        };
        // A one-byte list element has no byte order, so a lone `via le` / `via be` on
        // `list<b8>` against `list<b8|u8|i8>` is an optional no-op (the 8-bit instance of
        // width-generic byte regrouping). Wider same-width rows and scalars still refuse it.
        let byte_order_noop =
            lists && width == BitsWidth::B8 && self.conversion_is_byte_order_only(params);
        // Let general conversion dispatch own identity conversions, but reject hints first:
        // otherwise its identity fast path would silently ignore an inapplicable clause.
        if self.types.equals(
            self.resolve_inferred_type(source_ty),
            self.resolve_inferred_type(target),
        ) {
            if has_hint && !byte_order_noop {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                    span,
                );
                return Some(self.error_type);
            }
            if byte_order_noop {
                return Some(self.resolve_inferred_type(target));
            }
            return None;
        }
        // Unrecognized representations belong to general conversion dispatch, not the
        // width-mismatch diagnostic shared by the fixed binary representations below.
        let issue = match self.bits_conversion_peer(width, other, lists)? {
            BitsConversionPeer::SameWidth if has_hint && !byte_order_noop => {
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed
            }
            BitsConversionPeer::SameWidth => return Some(self.resolve_inferred_type(target)),
            BitsConversionPeer::OtherWidth | BitsConversionPeer::Unsized
                if !lists
                    && has_hint
                    && self.bits_zero_extends(source_cell, target_cell, width) =>
            {
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed
            }
            BitsConversionPeer::OtherWidth | BitsConversionPeer::Unsized
                if !lists && self.bits_zero_extends(source_cell, target_cell, width) =>
            {
                return Some(self.resolve_inferred_type(target));
            }
            BitsConversionPeer::OtherWidth if lists && self.conversion_has_endian_hint(params) => {
                return Some(self.resolve_inferred_type(target));
            }
            BitsConversionPeer::OtherWidth if lists => {
                radix_diagnostics::DiagnosticId::BitsViaClauseRequired
            }
            BitsConversionPeer::OtherWidth | BitsConversionPeer::Unsized => {
                radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch
            }
            BitsConversionPeer::NonRaw => radix_diagnostics::DiagnosticId::UnsupportedConversion,
        };
        self.invalid_conversion(issue, span);
        Some(self.error_type)
    }

    /// Whether a scalar `bN ↦ uM` / `bN ↦ int` row is a lossless zero-extending
    /// value conversion: the source alone is bits, the target is an unsigned
    /// integer of width `M ≥ N` (native, non-native or wide) or bare `numerus`.
    /// The pattern is read as a nonnegative magnitude; `numerus` keeps the
    /// ordinary exact-conversion failure rule through the conversion channel.
    fn bits_zero_extends(
        &self,
        source_cell: TypeId,
        target_cell: TypeId,
        width: BitsWidth,
    ) -> bool {
        if self.bits_width_of(source_cell) != Some(width)
            || self.bits_width_of(target_cell).is_some()
        {
            return false;
        }
        match self
            .types
            .get(self.numeric_expected_type(self.resolve_inferred_type(target_cell)))
        {
            Type::SizedNumeric(_, w) if w.is_unsigned_int() => w
                .int_bit_width()
                .is_some_and(|target| u32::from(target) >= width.bits()),
            Type::Primitive(Primitive::Int | Primitive::Signed) => true,
            _ => false,
        }
    }

    /// Checks scalar bitcasts involving a symbolic `bits[W]` type (for example
    /// `float[S, E, M] ↔ bits[S + E + M]` or `signed[W] ↔ bits[W]`).
    fn check_symbolic_bits_conversion(
        &mut self,
        source_ty: TypeId,
        target: TypeId,
        params: &[Symbol],
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let src_sym = match self.bits_key_of(source_ty) {
            Some(BitsKey::Symbolic(w)) => Some(w),
            _ => None,
        };
        let dst_sym = match self.bits_key_of(target) {
            Some(BitsKey::Symbolic(w)) => Some(w),
            _ => None,
        };
        let (bits_width, other_ty) = match (src_sym, dst_sym) {
            (Some(w), _) => (w, target),
            (None, Some(w)) => (w, source_ty),
            (None, None) => return None,
        };
        let result = self.resolve_inferred_type(target);
        let other = self.numeric_expected_type(self.resolve_inferred_type(other_ty));
        if self.types.equals(other, self.error_type) {
            return Some(self.error_type);
        }
        if !params.is_empty() {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
                span,
            );
            return Some(self.error_type);
        }
        let peer_width_matches = match self.types.get(other).clone() {
            Type::SymbolicUnsigned { width } if src_sym.is_some() => {
                radix_types::index_terms_linear_const_delta(width, bits_width, self.types)
                    .is_some_and(|delta| delta >= 0)
            }
            Type::SymbolicBits { width }
            | Type::SymbolicSigned { width }
            | Type::SymbolicUnsigned { width }
            | Type::SymbolicDecimal { width, .. } => {
                radix_types::index_terms_linear_equal(bits_width, width, self.types)
            }
            Type::SymbolicFloat { sign, exp, mant } => {
                let sum_se = self.types.intern_index(radix_types::IndexExpr::Add {
                    lhs: sign,
                    rhs: exp,
                });
                let sum_sem = self.types.intern_index(radix_types::IndexExpr::Add {
                    lhs: sum_se,
                    rhs: mant,
                });
                radix_types::index_terms_linear_equal(bits_width, sum_sem, self.types)
            }
            Type::Bits(w) => {
                let lit = self
                    .types
                    .intern_index(radix_types::IndexExpr::Literal(u64::from(w.bits())));
                radix_types::index_terms_linear_equal(bits_width, lit, self.types)
            }
            Type::SizedNumeric(Primitive::Int, w) if src_sym.is_some() && w.is_unsigned_int() => {
                let lit = self
                    .types
                    .intern_index(radix_types::IndexExpr::Literal(u64::from(
                        w.int_bit_width().unwrap_or(0),
                    )));
                radix_types::index_terms_linear_const_delta(lit, bits_width, self.types)
                    .is_some_and(|delta| delta >= 0)
            }
            Type::SizedNumeric(Primitive::Int, w) if w.int_bit_width().is_some() => {
                let bits = u64::from(w.int_bit_width().unwrap_or(0));
                let lit = self
                    .types
                    .intern_index(radix_types::IndexExpr::Literal(bits));
                radix_types::index_terms_linear_equal(bits_width, lit, self.types)
            }
            Type::SizedNumeric(Primitive::Float, w) => {
                let bits = match w {
                    radix_types::NumericWidth::F16 | radix_types::NumericWidth::BF16 => 16,
                    radix_types::NumericWidth::F32 => 32,
                    radix_types::NumericWidth::F64 => 64,
                    radix_types::NumericWidth::FloatBits(f) => u64::from(f.total_bits()),
                    _ => 0,
                };
                if bits == 0 {
                    false
                } else {
                    let lit = self
                        .types
                        .intern_index(radix_types::IndexExpr::Literal(bits));
                    radix_types::index_terms_linear_equal(bits_width, lit, self.types)
                }
            }
            Type::SizedNumeric(Primitive::Int, w) if w.decimal_bit_width().is_some() => {
                let bits = u64::from(w.decimal_bit_width().unwrap_or(0));
                let lit = self
                    .types
                    .intern_index(radix_types::IndexExpr::Literal(bits));
                radix_types::index_terms_linear_equal(bits_width, lit, self.types)
            }
            Type::Primitive(Primitive::Int | Primitive::Signed) if src_sym.is_some() => true,
            Type::Param(sym) if self.numeric_param_family(sym).is_some() => true,
            Type::SizedNumeric(_, radix_types::NumericWidth::Inf)
            | Type::Primitive(
                Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal,
            ) => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                    span,
                );
                return Some(self.error_type);
            }
            _ => {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::UnsupportedConversion,
                    span,
                );
                return Some(self.error_type);
            }
        };
        if peer_width_matches {
            Some(result)
        } else {
            self.invalid_conversion(
                radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
                span,
            );
            Some(self.error_type)
        }
    }
}
