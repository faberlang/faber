//! Expression emission helpers for operators.

use super::*;

impl Emitter<'_> {
    /// Emit a regex literal as an arena-owned carrier. The literal retains its
    /// source pattern and trailing flags; scanning records translated text or a
    /// deferred diagnostic without rejecting malformed check-only literals.
    pub(super) fn regex_literal(
        &mut self,
        pattern: radix_lexer::Symbol,
        flags: Option<radix_lexer::Symbol>,
    ) -> Result<Operand, CodegenError> {
        let pattern = self.names.resolve_symbol(pattern);
        let flags = flags.map_or_else(String::new, |symbol| {
            self.names.resolve_symbol(symbol).to_owned()
        });
        let pattern = c_string(pattern)?;
        let flags = c_string(&flags)?;
        self.support.need(Helper::Regex);
        Ok(Operand::new(
            format!("faber_regex_literal(faber_a, {pattern}, {flags})"),
            Value::Regex,
        )
        .with_effect(true))
    }

    /// Emit an ordinary literal after type-specific cases have been handled.
    /// Text symbols use the matching name catalog's interner; decoded text goes through
    /// the static literal pool. Big integers and JSON values reject; regexes are
    /// handled by `regex_literal`, and embedded NULs reject.
    pub(super) fn literal(&mut self, literal: &HirLiteral) -> Result<Operand, CodegenError> {
        match literal {
            HirLiteral::Int(value) | HirLiteral::IntText { value, .. } => {
                self.int(i128::from(*value))
            }
            // `ascii` is an ASCII-only text; the bytes are the same counted
            // UTF-8 value a `string` literal is.
            HirLiteral::String(symbol) | HirLiteral::Ascii(symbol) => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                Ok(Operand::new(self.text_literal(&decoded)?, Value::Text))
            }
            // Every truth operand carries its own parentheses, so `if` and
            // `while` write it bare: `while (1)`, `if (a < b)`. Adding a second
            // pair would trip clang's `-Wparentheses-equality` on `((a == b))`.
            HirLiteral::Bool(value) => Ok(Operand::new(
                if *value { "(1)" } else { "(0)" }.to_owned(),
                Value::Truth,
            )),
            // ruling: integers are capped at 64 bits (ruling 17)
            HirLiteral::BigInt(_) => Err(impossible("integer literal beyond u64")),
            HirLiteral::Infinity => Ok(self.float_literal(f64::INFINITY)),
            HirLiteral::NaN => Ok(self.float_literal(f64::NAN)),
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => {
                Ok(self.float_literal(*value))
            }
            // `|de ad be ef|`: a byte-buffer literal. The front end already
            // validated the hex payload, so the bytes decode here and are
            // stored faithfully as a fresh byte list.
            HirLiteral::Bytes(symbol) => self.bytes_literal(*symbol),
            HirLiteral::JsonValue(_) => Err(not_yet("json literal")),
            HirLiteral::Regex(pattern, flags) => self.regex_literal(*pattern, *flags),
            // `null` against the `none` type: the only value, carried as a
            // dummy 0 that prints as the locale's none word.
            HirLiteral::Nil => Ok(Operand::new("(0)".to_owned(), Value::None)),
        }
    }

    /// Emit unary operations with carrier-specific overflow and width behavior.
    /// Raw-bits complement is width-preserving and handled before integer promotion;
    /// other raw-bits unary operations reject. Integer negation and complement fold when
    /// known, otherwise use capped or modular-wide helpers rather than signed C overflow.
    /// An out-of-cap constant complement reaches the helper too, so the runner's run-time
    /// `integer overflow` is not converted into an emission refusal. Decimal and float negation
    /// delegate to their carrier helpers. Logical negation requires a truth carrier. All
    /// successful runtime forms preserve the operand effect; bad carriers and unsupported bits
    /// operations reject.
    pub(super) fn unary(
        &mut self,
        op: HirUnOp,
        operand: &HirExpression,
        result_ty: Option<radix_types::TypeId>,
    ) -> Result<Operand, CodegenError> {
        let bits_width = operand
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        if let Some(width) = bits_width
            && op == HirUnOp::BitNot
        {
            let inner = self.expr(operand)?;
            let cell = int_width_of_bits(width).c_type();
            let text = format!("(({cell})(~({cell}){}))", inner.text);
            return Ok(Operand::new(text, Value::from(Ty::Bits(width))).with_effect(inner.effect));
        }
        // Negation remains refused: raw bits have no arithmetic, and the
        // existing construct name is retained for every unsupported unary op.
        crate::ty::refuse_bits_operand(self.types, operand.ty, "bitwise operator on raw bits")?;
        let plain_wide = self.plain_wide_exact_unary(op, operand)?;
        let wide = self.modular_mode == ModularMode::ExactWide
            || (self.modular_mode != ModularMode::CapCheck && self.has_modular_origin(operand))
            || self.has_wide_inferred_origin(operand)
            || plain_wide;
        let inner = if plain_wide {
            let previous = self.modular_mode;
            self.modular_mode = ModularMode::ExactWide;
            let result = self.expr(operand);
            self.modular_mode = previous;
            result?
        } else {
            self.expr(operand)?
        };
        if matches!(inner.value, Value::Tensor(_)) {
            return self.tensor_unary(op, operand, inner, result_ty);
        }
        if matches!(inner.value, Value::Vector(..)) {
            return self.vector_unary(op, operand, inner);
        }
        match op {
            HirUnOp::Neg if matches!(inner.value, Value::Float | Value::Float32) => {
                Ok(Self::float_negate(&inner))
            }
            HirUnOp::Neg if inner.value == Value::Decimal => Ok(self.decimal_negate(&inner)),
            HirUnOp::Neg if inner.value == Value::BigInt => {
                self.support.need(Helper::BigInt);
                Ok(
                    Operand::new(format!("faber_magnus_neg({})", inner.text), Value::BigInt)
                        .with_effect(inner.effect),
                )
            }
            HirUnOp::Neg if !inner.is_integer() => Err(unsupported("negation of a non-integer")),
            HirUnOp::Neg => {
                if let Some(value) = inner.constant
                    && (self.modular_mode != ModularMode::ExactWide
                        || (CAP_MIN..=CAP_MAX).contains(&-value))
                {
                    return self.int(-value);
                }
                if wide {
                    self.support.need(Helper::Wide);
                    return Ok(Operand::new(
                        format!(
                            "{}(0, {})",
                            if matches!(
                                self.modular_mode,
                                ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                            ) {
                                "faber_sub_exact_wide"
                            } else {
                                "faber_sub_wide"
                            },
                            inner.text
                        ),
                        Value::Exact,
                    )
                    .with_effect(inner.effect));
                }
                self.support.need(Helper::Sub);
                let narrow = inner
                    .narrow
                    .as_ref()
                    .map(|n| Narrow::join(Helper::SubO, &Narrow::leaf("INT64_C(0)"), n));
                let mut operand =
                    Operand::new(format!("faber_sub(0, {})", inner.text), Value::Exact)
                        .with_effect(inner.effect);
                operand.narrow = narrow;
                Ok(operand)
            }
            HirUnOp::Not if inner.value == Value::Truth => {
                Ok(Operand::new(format!("(!{})", inner.text), Value::Truth)
                    .with_effect(inner.effect))
            }
            HirUnOp::Not => Err(unsupported("logical not of a non-boolean")),
            HirUnOp::BitNot => {
                if !inner.is_integer() {
                    return Err(unsupported("bitwise not of a non-integer"));
                }
                if wide {
                    self.support.need(Helper::Wide);
                    return Ok(Operand::new(
                        format!("faber_bit_not_wide({})", inner.text),
                        Value::Exact,
                    )
                    .with_effect(inner.effect));
                }
                if let Some(value) = inner.constant {
                    let folded = !value;
                    if (CAP_MIN..=CAP_MAX).contains(&folded) {
                        return self.int(folded);
                    }
                    // The runner faults with `integer overflow` while evaluating
                    // an out-of-cap complement; preserve that run-time failure.
                }
                self.support.need(Helper::Bitwise);
                Ok(
                    Operand::new(format!("faber_bit_not({})", inner.text), Value::Exact)
                        .with_effect(inner.effect),
                )
            }
        }
    }

    // Comparisons read literal values without storing them in the contextual f32 cell.
    pub(super) fn exact_comparison_float_literal(
        &mut self,
        expr: &HirExpression,
    ) -> Option<Operand> {
        if !expr
            .ty
            .is_some_and(|ty| classify(self.type_view(), ty).ok() == Some(Ty::Float32))
        {
            return None;
        }
        let (literal, negative) = match &expr.kind {
            HirExpressionKind::Literal(literal) => (literal, false),
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
                HirExpressionKind::Literal(literal) => (literal, true),
                _ => return None,
            },
            _ => return None,
        };
        let value = match literal {
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. } => *value,
            _ => return None,
        };
        Some(self.float_literal(if negative { -value } else { value }))
    }

    /// Route a binary operator without losing lazy evaluation or operand-family facts.
    /// None tests, coalescing, ranges, and raw bits precede general operand emission;
    /// list, map, decimal, and float routes precede ordinary scalar integer handling.
    /// `ty` is the optional analyzed result type, used for list results and modular mode.
    pub(super) fn binary(
        &mut self,
        expression_id: radix_hir::HirId,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        ty: Option<radix_types::TypeId>,
    ) -> Result<Operand, CodegenError> {
        // `x ≡ null` and `null ≡ x` test for none like `x is none`.
        let equality = match op {
            HirBinOp::Is | HirBinOp::Eq | HirBinOp::StrictEq => Some(true),
            HirBinOp::IsNot | HirBinOp::NotEq | HirBinOp::StrictNotEq => Some(false),
            _ => None,
        };
        if let Some(is_none) = equality {
            if Self::is_none_literal(right) {
                return self.none_test(is_none, left);
            }
            if Self::is_none_literal(left) {
                return self.none_test(is_none, right);
            }
        }
        if op == HirBinOp::Coalesce {
            // A nullable-element tensor fills its none cells through the tensor
            // carrier; the scalar optional path never sees a tensor operand.
            if left.ty.is_some_and(|ty| {
                matches!(
                    crate::ty::classify(self.types, ty),
                    Ok(Ty::Tensor(TensorElem::Opt))
                )
            }) {
                return self.tensor_coalesce(left, right, ty);
            }
            return self.coalesce(left, right);
        }
        let left_instans = left
            .ty
            .and_then(|ty| crate::ty::instans_precision(self.types, ty));
        let right_instans = right
            .ty
            .and_then(|ty| crate::ty::instans_precision(self.types, ty));
        if left_instans.is_some() || right_instans.is_some() {
            let (Some(left_precision), Some(right_precision)) = (left_instans, right_instans)
            else {
                return Err(unsupported("comparison of an instant with a non-instant"));
            };
            return self.instans_binary(op, left, right, left_precision, right_precision);
        }
        // `x ∈ a‥b` / `x ∈ a…b`: range membership, before the range value is
        // evaluated as an expression.
        if matches!(op, HirBinOp::InRange | HirBinOp::NotInRange) {
            return self.range_membership(op == HirBinOp::NotInRange, left, right);
        }
        let left_bits = left
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        let right_bits = right
            .ty
            .and_then(|ty| match classify(self.type_view(), ty).ok()? {
                Ty::Bits(width) => Some(width),
                _ => None,
            });
        if left_bits.is_some() || right_bits.is_some() {
            return self.bits_binary(op, left, right, left_bits, right_bits);
        }
        let checked_operands = matches!(
            op,
            HirBinOp::Div
                | HirBinOp::Mod
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
        );
        let plain_wide = self.plain_wide_exact_binary(op, left, right)?;
        let l = if plain_wide
            || (op == HirBinOp::Mod
                && self.modular_mode == ModularMode::Plain
                && self.exact_i128_interval(left).is_some())
        {
            let previous = self.modular_mode;
            self.modular_mode = ModularMode::ExactWide;
            let result = self.expr(left);
            self.modular_mode = previous;
            result?
        } else if checked_operands {
            self.checked_expr(left)?
        } else {
            self.expr(left)?
        };
        let r = if plain_wide {
            let previous = self.modular_mode;
            self.modular_mode = ModularMode::ExactWide;
            let result = self.expr(right);
            self.modular_mode = previous;
            result?
        } else if checked_operands {
            self.checked_expr(right)?
        } else {
            self.expr(right)?
        };
        let (l, r) = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            (
                self.exact_comparison_float_literal(left).unwrap_or(l),
                self.exact_comparison_float_literal(right).unwrap_or(r),
            )
        } else {
            (l, r)
        };
        if matches!(l.value, Value::Matrix(..))
            || matches!(r.value, Value::Matrix(..))
            || (op == HirBinOp::TensorProduct
                && matches!(l.value, Value::Vector(..))
                && matches!(r.value, Value::Vector(..)))
        {
            return self.matrix_binary(op, ty, l, r);
        }
        if matches!(l.value, Value::Tensor(_)) || matches!(r.value, Value::Tensor(_)) {
            return self.tensor_binary(op, left, right, l, r, ty);
        }
        if matches!(l.value, Value::Vector(..)) || matches!(r.value, Value::Vector(..)) {
            return self.vector_binary(op, left, right, ty, l, r);
        }
        // `≈` / `≉` is tolerance equality over either family, never the C `==`
        // a float operand would make it.
        if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
            return self.fuzzy(op, l, r);
        }
        if self.list_element(left.ty).is_some() || self.list_element(right.ty).is_some() {
            return self.list_binary(op, left, right, ty, l, r);
        }
        // Sets use a list carrier too, but their runtime membership helper preserves the set's
        // indexed equality contract. Route them separately from list containment.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            match (self.set_element(left.ty), self.set_element(right.ty)) {
                (Some(elem), None) => {
                    return self.set_membership(op == HirBinOp::NotBetween, elem, true, l, r);
                }
                (None, Some(elem)) => {
                    return self.set_membership(op == HirBinOp::NotBetween, elem, false, l, r);
                }
                _ => {}
            }
        }
        // `k ∈ m` / `k ∉ m`: key membership. A map operand is not a list, so
        // this runs before the scalar paths reject the op.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween)
            && let Some((k, v)) = crate::map::map_class(self.types, left.ty)
                .or_else(|| crate::map::map_class(self.types, right.ty))
        {
            let map_is_left = crate::map::map_class(self.types, left.ty).is_some();
            return self.map_membership(op == HirBinOp::NotBetween, k, v, map_is_left, l, r);
        }
        if l.value == Value::Decimal || r.value == Value::Decimal {
            return self.decimal_binary(op, l, r);
        }
        let float_operand = matches!(l.value, Value::Float | Value::Float32)
            || matches!(r.value, Value::Float | Value::Float32);
        if float_operand || op == HirBinOp::TrueDiv {
            if op == HirBinOp::TrueDiv
                && matches!(
                    ty.and_then(|id| classify(self.type_view(), id).ok()),
                    Some(Ty::Float32)
                )
                && l.is_integer()
                && r.is_integer()
            {
                let result = self.float_binary(op, l, r)?;
                return Ok(
                    Operand::new(format!("((float)({}))", result.text), Value::Float32)
                        .with_effect(result.effect),
                );
            }
            return self.float_binary(op, l, r);
        }
        // A word operand runs in the modular ring, whose reduction is the
        // identity inside the exact window, so the helpers agree with the
        // ether there. Division and remainder must keep the modular helper even
        // when an unstored expression checks its result bounds: its zero divisor
        // must trap as the modular failure the runner reports.
        let modular = |t: Option<radix_types::TypeId>| {
            t.is_some_and(|t| matches!(classify(self.type_view(), t), Ok(Ty::Modular(_))))
        };
        let word_route = self.word_routes.get(&expression_id).copied();
        let modular_result = modular(ty);
        let modular_origin = modular_result
            || match op {
                HirBinOp::Div | HirBinOp::Mod => {
                    word_route.is_some_and(|route| {
                        matches!(route.policy, radix_hir::WordDivisionPolicy::Modular)
                    }) || self.has_nested_modular_origin(left)
                        || self.has_nested_modular_origin(right)
                }
                _ => {
                    modular(left.ty)
                        || modular(right.ty)
                        || self.has_modular_origin(left)
                        || self.has_modular_origin(right)
                }
            };
        // A wrapping-word origin keeps its exact wide value in an ordinary result and in a
        // reduce-admitted store tree; only a wrapping store the store cannot reduce asks
        // the exact helpers and their cap.
        let inferred_wide =
            self.has_wide_inferred_origin(left) || self.has_wide_inferred_origin(right);
        let wide = self.modular_mode == ModularMode::ExactWide
            || (self.modular_mode != ModularMode::CapCheck && modular_origin)
            || inferred_wide
            || plain_wide;
        if (inferred_wide || plain_wide || self.modular_mode == ModularMode::ExactWide)
            && !modular_origin
            && matches!(op, HirBinOp::Div | HirBinOp::Mod)
        {
            self.support.need(Helper::Wide);
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let name = if op == HirBinOp::Div {
                "faber_div_exact_wide"
            } else {
                "faber_rem"
            };
            return Ok(Operand::new(
                wrap(&prelude, &format!("{name}({}, {})", l.text, r.text)),
                Value::Exact,
            )
            .with_effect(effect));
        }
        match op {
            HirBinOp::Add if l.value == Value::Text && r.value == Value::Text => self.concat(l, r),
            HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul => self.arithmetic(op, l, r, wide),
            HirBinOp::Div | HirBinOp::Mod => self.arithmetic(op, l, r, wide || modular_origin),
            HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr => self.bitwise(op, l, r, wide),
            // `≅` / `≇` is exact value equality, including across families.
            HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq => self.comparison(op, l, r),
            HirBinOp::And | HirBinOp::Or => Self::logical(op, &l, &r),
            other => Err(not_yet(binary_name(other))),
        }
    }

    /// Preserve a wide inferred cell through ordinary arithmetic, without treating
    /// unrelated exact operands as wrapping-word arithmetic.
    pub(crate) fn has_wide_inferred_origin(&self, expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(id) => self
                .locals
                .get(id)
                .is_some_and(|local| local.ty == Ty::WideInt),
            HirExpressionKind::Binary(_, left, right) => {
                self.has_wide_inferred_origin(left) || self.has_wide_inferred_origin(right)
            }
            HirExpressionKind::Unary(_, inner) => self.has_wide_inferred_origin(inner),
            _ => false,
        }
    }

    /// Whether an expression's arithmetic tree contains a modular-typed value.
    /// An enclosing operator can have a widened ordinary type even though a nested
    /// operand still originates from a wrapping word; stores must retain the wide path
    /// through those parent operators as well. Calls, conversions, and unrelated compound
    /// forms are boundaries unless their own result type is modular.
    pub(crate) fn has_modular_origin(&self, expr: &HirExpression) -> bool {
        if expr
            .ty
            .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
        {
            return true;
        }
        self.has_nested_modular_origin(expr)
    }

    /// Search below an operand's root type for modular origins in its arithmetic tree.
    /// A direct `/` or `%` operand is classified by its semantic `WordRouteFact`; this walk
    /// preserves the older propagation for a modular value nested inside that operand.
    pub(super) fn has_nested_modular_origin(&self, expr: &HirExpression) -> bool {
        let nested = |expr: &HirExpression| {
            expr.ty
                .is_some_and(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::Modular(_))))
                || self.has_nested_modular_origin(expr)
        };
        match &expr.kind {
            HirExpressionKind::Binary(_, left, right) => nested(left) || nested(right),
            HirExpressionKind::Unary(_, operand) => nested(operand),
            _ => false,
        }
    }

    /// Compare instant epoch-nanosecond carriers at the coarser declared precision.
    ///
    /// The runtime comparison uses floor buckets, so pre-epoch instants follow the same
    /// Euclidean truncation rule as the shared instant contract. Both operands are sequenced
    /// before the helper call, preserving ordinary expression effects.
    pub(super) fn instans_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        left_precision: u8,
        right_precision: u8,
    ) -> Result<Operand, CodegenError> {
        let glyph = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
            other => return Err(not_yet(binary_name(other))),
        };
        let mut operands = [self.expr(left)?, self.expr(right)?];
        if operands.iter().any(|operand| operand.value != Value::Int) {
            return Err(not_yet("comparison of non-instant carriers"));
        }
        let effect = operands.iter().any(|operand| operand.effect);
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        self.support.need_ints();
        let text = format!(
            "(faber_instans_compare({}, {left_precision}, {}, {right_precision}) {glyph} 0)",
            l.text, r.text
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Emit width-preserving raw-bits logic, shifts, and unsigned comparisons.
    /// Non-shift operands must have the same bits width; shifts require a bits left
    /// operand and an integer count. Runtime shift helpers trap on negative counts and
    /// return zero for counts at least the bits width, avoiding undefined C shifts.
    /// Missing widths are represented by `None`; the caller enters this route only when
    /// at least one operand has a bits width. Arithmetic and other operators reject
    /// before entering ordinary integer handling. Results keep the bits read carrier,
    /// or a truth carrier for the supported unsigned comparisons.
    pub(super) fn bits_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        left_width: Option<BitsWidth>,
        right_width: Option<BitsWidth>,
    ) -> Result<Operand, CodegenError> {
        if matches!(
            op,
            HirBinOp::Add
                | HirBinOp::Sub
                | HirBinOp::Mul
                | HirBinOp::Div
                | HirBinOp::TrueDiv
                | HirBinOp::Mod
        ) {
            crate::ty::refuse_bits_operand(self.types, left.ty, "arithmetic on raw bits")?;
            crate::ty::refuse_bits_operand(self.types, right.ty, "arithmetic on raw bits")?;
            // language: bN has no arithmetic, and its operators take one width with no mixing
            return Err(impossible("arithmetic on raw bits"));
        }

        let shift = matches!(op, HirBinOp::Shl | HirBinOp::Shr);
        let width = if shift {
            match (left_width, right_width) {
                (Some(width), None) => {
                    let count_is_integer = right.ty.is_some_and(|ty| {
                        matches!(
                            classify(self.type_view(), ty),
                            Ok(Ty::Int | Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_))
                        )
                    });
                    if !count_is_integer {
                        // language: bN has no arithmetic, and its operators take one width with no mixing
                        return Err(impossible("bitwise operator on raw bits"));
                    }
                    width
                }
                // language: bN has no arithmetic, and its operators take one width with no mixing
                _ => return Err(impossible("bitwise operator on raw bits")),
            }
        } else {
            match (left_width, right_width) {
                (Some(left), Some(right)) if left == right => left,
                // language: bN has no arithmetic, and its operators take one width with no mixing
                _ => return Err(impossible("bitwise operator on raw bits")),
            }
        };

        let bitwise = matches!(op, HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor);
        let comparison = matches!(
            op,
            HirBinOp::Eq
                | HirBinOp::NotEq
                | HirBinOp::StrictEq
                | HirBinOp::StrictNotEq
                | HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
        );
        if !shift && !bitwise && !comparison {
            // language: bN has no arithmetic, and its operators take one width with no mixing
            return Err(impossible("bitwise operator on raw bits"));
        }

        let mut operands = [self.expr(left)?, self.expr(right)?];
        let prelude = self.sequence(&mut operands)?;
        let effect = operands.iter().any(|operand| operand.effect);
        let [l, r] = operands;
        let cell = int_width_of_bits(width).c_type();
        let body = match op {
            HirBinOp::BitAnd => format!("(({cell})({} & {}))", l.text, r.text),
            HirBinOp::BitOr => format!("(({cell})({} | {}))", l.text, r.text),
            HirBinOp::BitXor => format!("(({cell})({} ^ {}))", l.text, r.text),
            HirBinOp::Shl | HirBinOp::Shr => {
                let width_name = match width {
                    BitsWidth::B8 => "b8",
                    BitsWidth::B16 => "b16",
                    BitsWidth::B32 => "b32",
                    BitsWidth::B64 | BitsWidth::Width(_) => "b64",
                };
                let direction = if op == HirBinOp::Shl { "shl" } else { "shr" };
                format!(
                    "faber_bits_{direction}_{width_name}({}, {})",
                    l.text, r.text
                )
            }
            HirBinOp::Eq | HirBinOp::StrictEq => format!("({} == {})", l.text, r.text),
            HirBinOp::NotEq | HirBinOp::StrictNotEq => format!("({} != {})", l.text, r.text),
            HirBinOp::Lt => format!("({} < {})", l.text, r.text),
            HirBinOp::Gt => format!("({} > {})", l.text, r.text),
            HirBinOp::LtEq => format!("({} <= {})", l.text, r.text),
            HirBinOp::GtEq => format!("({} >= {})", l.text, r.text),
            _ => return Err(not_yet("bitwise operator on raw bits")),
        };
        let value = if comparison {
            Value::Truth
        } else {
            Value::from(Ty::Bits(width))
        };
        Ok(Operand::new(wrap(&prelude, &body), value).with_effect(effect))
    }

    /// Prove every node of a simple integer tree fits the signed i128 carrier.
    /// Calls and stores deliberately do not inherit this wider evaluation mode.
    pub(crate) fn exact_i128_interval(&self, expr: &HirExpression) -> Option<(i128, i128)> {
        self.exact_i128_interval_bounded(expr, &mut 128)
    }

    pub(super) fn exact_i128_interval_bounded(
        &self,
        expr: &HirExpression,
        budget: &mut usize,
    ) -> Option<(i128, i128)> {
        *budget = budget.checked_sub(1)?;
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => {
                Some((i128::from(*n), i128::from(*n)))
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(n)) => n.parse().ok().map(|n| (n, n)),
            HirExpressionKind::Path(id) => {
                if let Some(bounds) = self.range_bounds.get(id) {
                    return Some(*bounds);
                }
                let local = self.locals.get(id)?;
                if let Some(n) = local.constant {
                    return Some((n, n));
                }
                match local.ty {
                    Ty::Int => Some((i64::MIN as i128, i64::MAX as i128)),
                    // A `wrapping<u64>` read is its unsigned ring value.
                    Ty::Modular(IntWidth::U64) => Some((0, u64::MAX as i128)),
                    Ty::Sized(width) => Some(width.range()),
                    _ => None,
                }
            }
            HirExpressionKind::Binary(op, l, r) => {
                let (a, b) = self.exact_i128_interval_bounded(l, budget)?;
                let (c, d) = self.exact_i128_interval_bounded(r, budget)?;
                match op {
                    HirBinOp::Add => Some((a.checked_add(c)?, b.checked_add(d)?)),
                    HirBinOp::Sub => Some((a.checked_sub(d)?, b.checked_sub(c)?)),
                    HirBinOp::Mul => {
                        let products = [
                            a.checked_mul(c)?,
                            a.checked_mul(d)?,
                            b.checked_mul(c)?,
                            b.checked_mul(d)?,
                        ];
                        Some((*products.iter().min()?, *products.iter().max()?))
                    }
                    // A nonzero constant divisor: floor division is monotone in the
                    // dividend, so the endpoints bound the quotient.
                    HirBinOp::Div if c == d && c != 0 => {
                        let quotients = [floor_div(a, c)?, floor_div(b, c)?];
                        Some((*quotients.iter().min()?, *quotients.iter().max()?))
                    }
                    _ => None,
                }
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                let (lo, hi) = self.exact_i128_interval_bounded(inner, budget)?;
                Some((hi.checked_neg()?, lo.checked_neg()?))
            }
            _ => None,
        }
    }

    /// Fold integer arithmetic when both values are known, otherwise select runtime helpers.
    /// `wide` selects modular intermediate helpers on the runtime path; folded results
    /// still pass through `int` and its cap. With two constants, an `i128` overflow or
    /// result outside the cap goes through the runtime helper (and faults there for plain
    /// numerus); a zero divisor also reaches its runner-matching helper. Both operands must
    /// be integer carriers; earlier dispatch owns text concatenation, decimal operations,
    /// and float arithmetic.
    pub(crate) fn arithmetic(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            // language: text and truth have no arithmetic
            return Err(impossible("arithmetic on text or a boolean"));
        }
        if l.value == Value::BigInt || r.value == Value::BigInt {
            let name = match op {
                HirBinOp::Add => "faber_magnus_add",
                HirBinOp::Sub => "faber_magnus_sub",
                HirBinOp::Mul => "faber_magnus_mul",
                HirBinOp::Div => "faber_magnus_div",
                HirBinOp::Mod => "faber_magnus_rem",
                other => return Err(not_yet(binary_name(other))),
            };
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [left, right] = operands;
            let left = self.magnus_value(&left);
            let right = self.magnus_value(&right);
            self.support.need(Helper::BigInt);
            return Ok(Operand::new(
                wrap(&prelude, &format!("{name}(faber_a, {left}, {right})")),
                Value::BigInt,
            )
            .with_effect(effect));
        }
        let (fold, helper, name): (Fold, Helper, &str) = match op {
            HirBinOp::Add => (i128::checked_add, Helper::Add, "faber_add"),
            HirBinOp::Sub => (i128::checked_sub, Helper::Sub, "faber_sub"),
            HirBinOp::Mul => (i128::checked_mul, Helper::Mul, "faber_mul"),
            HirBinOp::Div => (floor_div, Helper::Div, "faber_div"),
            HirBinOp::Mod => (floor_mod, Helper::Rem, "faber_rem"),
            other => return Err(not_yet(binary_name(other))),
        };
        let (helper, name) = if wide {
            let name = match op {
                HirBinOp::Add
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_add_exact_wide"
                }
                HirBinOp::Sub
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_sub_exact_wide"
                }
                HirBinOp::Mul
                    if matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
                {
                    "faber_mul_exact_wide"
                }
                HirBinOp::Add => "faber_add_wide",
                HirBinOp::Sub => "faber_sub_wide",
                HirBinOp::Mul => "faber_mul_wide",
                HirBinOp::Div => "faber_div_wide",
                _ => "faber_rem_wide",
            };
            (Helper::Wide, name)
        } else {
            (helper, name)
        };
        let (Some(a), Some(b)) = (l.constant, r.constant) else {
            return self.runtime_arithmetic(op, helper, name, l, r, wide);
        };
        // A constant zero divisor still faults at run time: the runner runs
        // the division and reports it, so folding must not turn it into an
        // emission refusal. Send the pair through the runtime helper.
        if b == 0 && matches!(op, HirBinOp::Div | HirBinOp::Mod) {
            return self.runtime_arithmetic(op, helper, name, l, r, wide);
        }
        match fold(a, b) {
            Some(value) if (CAP_MIN..=CAP_MAX).contains(&value) => self.int(value),
            // The runner evaluates an exact overflow and faults with
            // `integer overflow`; folding must not turn that run-time behavior
            // into an emission refusal. This also preserves the modular-wide
            // path, where a later wrapping store may still produce a value.
            _ => self.runtime_arithmetic(op, helper, name, l, r, wide),
        }
    }

    /// `x ∈ a‥b` (end excluded) / `x ∈ a…b` (end included): an integer is in
    /// an integer range when `a <= x` and, per the range's kind, `x` is below
    /// or at most `b`. `∉` negates the whole test. Requires an `Intervallum` HIR node
    /// without a step and integer value/endpoints; other forms reject. The sequencing
    /// list places the tested value before the start and end expressions. The value text
    /// occurs in both comparisons unless sequencing binds it; this helper does not force
    /// a temporary when all operands lack effect flags.
    pub(super) fn range_membership(
        &mut self,
        negate: bool,
        value: &HirExpression,
        range: &HirExpression,
    ) -> Result<Operand, CodegenError> {
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } = &range.kind
        else {
            return Err(not_yet("membership over a value that is not a range"));
        };
        if step.is_some() {
            return Err(not_yet("range membership with a step"));
        }
        let mut operands = [self.expr(value)?, self.expr(start)?, self.expr(end)?];
        if operands
            .iter()
            .any(|operand| !matches!(operand.value, Value::Int | Value::Exact))
        {
            return Err(unsupported("range membership over a non-integer"));
        }
        let prelude = self.sequence(&mut operands)?;
        let effect = operands.iter().any(|operand| operand.effect);
        let [x, low, high] = operands;
        // Comparing endpoints directly avoids an overflowing range-length subtraction.
        let lower = format!("({} <= {})", low.text, x.text);
        let upper = match kind {
            radix_hir::HirRangeKind::Exclusive => format!("({} < {})", x.text, high.text),
            radix_hir::HirRangeKind::Inclusive => format!("({} <= {})", x.text, high.text),
        };
        let text = format!("({lower} && {upper})");
        let text = if negate { format!("(!{text})") } else { text };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Emit relative-tolerance equality (`≈` / `≉`), not exact value equality (`≅`).
    /// Integer pairs use the exact integer tolerance helper; float pairs use the left
    /// carrier's width, not a general promotion rule. Mixed integer/float pairs cast the
    /// integer to the float width. Analysis must already establish numeric operands:
    /// the mixed branch tests for an integer, not the other operand's float class.
    /// Helpers implement the relative `1e-9` rule; only `FuzzyNotEq` negates the result.
    pub(super) fn fuzzy(
        &mut self,
        op: HirBinOp,
        mut l: Operand,
        mut r: Operand,
    ) -> Result<Operand, CodegenError> {
        if l.value == Value::BigInt || r.value == Value::BigInt {
            if !l.is_integer() || !r.is_integer() {
                return Err(not_yet("approximate equality between inf and float"));
            }
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let left = self.magnus_value(&l);
            let right = self.magnus_value(&r);
            self.support.need(Helper::BigInt);
            self.support.need(Helper::Approx);
            let call = format!("faber_magnus_approx(faber_a, {left}, {right})");
            let text = if op == HirBinOp::FuzzyNotEq {
                format!("(!{call})")
            } else {
                call
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        let is_float = |value: Value| matches!(value, Value::Float | Value::Float32);
        let name = if l.is_integer() && r.is_integer() {
            "faber_approx_int"
        } else if is_float(l.value) && is_float(r.value) {
            if l.value == Value::Float32 {
                "faber_approx_f32"
            } else {
                "faber_approx_f64"
            }
        } else if l.is_integer() || r.is_integer() {
            // An integer against a float joins the float's width: the runner
            // converts the integer to the joined width before the rule.
            let is32 = (is_float(l.value) && l.value == Value::Float32)
                || (is_float(r.value) && r.value == Value::Float32);
            let cast = if is32 { "float" } else { "double" };
            if l.is_integer() {
                l.text = format!("(({cast}){})", l.text);
            }
            if r.is_integer() {
                r.text = format!("(({cast}){})", r.text);
            }
            if is32 {
                "faber_approx_f32"
            } else {
                "faber_approx_f64"
            }
        } else {
            return Err(not_yet("approximate equality between different classes"));
        };
        self.support.need(Helper::Approx);
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let call = format!("{name}({}, {})", l.text, r.text);
        let text = if op == HirBinOp::FuzzyNotEq {
            format!("(!{call})")
        } else {
            call
        };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Bitwise `∧ ∨ ⊻` and the shifts `⇐ ⇒`. All of them are exact and
    /// range-checked on the ordinary integer path, so there is no `int64_t` fast path:
    /// two's complement on the exact window can leave the cap. `wide` selects modular
    /// runtime helpers; a constant pair still folds through the capped backstop. A shift
    /// pair the folder cannot represent reaches the helper and keeps the runner's run-time
    /// fault; dynamic bad counts and out-of-cap ordinary results trap there too. Non-integer
    /// carriers and unrelated operators reject.
    pub(super) fn bitwise(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        if !l.is_integer() || !r.is_integer() {
            return Err(not_yet(binary_name(op)));
        }
        let name = match op {
            HirBinOp::BitAnd if wide => "faber_bit_and_wide",
            HirBinOp::BitOr if wide => "faber_bit_or_wide",
            HirBinOp::BitXor if wide => "faber_bit_xor_wide",
            HirBinOp::BitAnd => "faber_bit_and",
            HirBinOp::BitOr => "faber_bit_or",
            HirBinOp::BitXor => "faber_bit_xor",
            HirBinOp::Shl
                if wide
                    && matches!(
                        self.modular_mode,
                        ModularMode::Plain | ModularMode::ExactWide | ModularMode::CapCheck
                    ) =>
            {
                "faber_shl_exact_wide"
            }
            HirBinOp::Shl if wide => "faber_shl_wide",
            HirBinOp::Shr if wide => "faber_shr_wide",
            HirBinOp::Shl => "faber_shl",
            HirBinOp::Shr => "faber_shr",
            other => return Err(not_yet(binary_name(other))),
        };
        let (Some(a), Some(b)) = (l.constant, r.constant) else {
            self.support
                .need(if wide { Helper::Wide } else { Helper::Bitwise });
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
            return Ok(Operand::new(text, Value::Exact).with_effect(effect));
        };
        match fold_bitwise(op, a, b) {
            Some(value) => self.int(value),
            // A pair the folder cannot hold (a shift past the exact window, a
            // negative count) still runs: the runner evaluates it and faults,
            // so the pair reaches the same runtime helper a dynamic operand
            // pair takes.
            None => {
                self.support
                    .need(if wide { Helper::Wide } else { Helper::Bitwise });
                let effect = l.effect || r.effect;
                let mut operands = [l, r];
                let prelude = self.sequence(&mut operands)?;
                let [l, r] = operands;
                let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
                Ok(Operand::new(text, Value::Exact).with_effect(effect))
            }
        }
    }

    /// Arithmetic with at least one runtime operand. Division and remainder
    /// of an `int64_t` by a constant other than 0 and -1 stay in `int64_t`
    /// because neither a zero divisor nor `INT64_MIN / -1` can occur. Other exact
    /// operations carry a 64-bit fast form when both operands are pure narrow expressions.
    /// A variable remainder retries exactly for a zero divisor or `INT64_MIN % -1`;
    /// modular `wide` operations bypass both fast forms.
    pub(super) fn runtime_arithmetic(
        &mut self,
        op: HirBinOp,
        helper: Helper,
        name: &str,
        l: Operand,
        r: Operand,
        wide: bool,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        if wide {
            self.support.need(helper);
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
            return Ok(Operand::new(text, Value::Exact).with_effect(effect));
        }
        let floor = match op {
            HirBinOp::Div => Some(Helper::FdivI64),
            HirBinOp::Mod => Some(Helper::FmodI64),
            _ => None,
        };
        let safe_divisor = r
            .constant
            .is_some_and(|c| c != 0 && c != -1 && i64::try_from(c).is_ok());
        if let Some(floor) = floor
            && safe_divisor
            && l.value == Value::Int
        {
            self.support.need(floor);
            let text = Narrow::join(floor, &Narrow::leaf(&l.text), &Narrow::leaf(&r.text)).text;
            let narrow = match (&l.narrow, &r.narrow) {
                (Some(ln), Some(rn)) => Some(Narrow::join(floor, ln, rn)),
                _ => None,
            };
            let mut operand = Operand::new(text, Value::Int).with_effect(effect);
            operand.narrow = narrow;
            return Ok(operand);
        }
        self.support.need(helper);
        let fast = match op {
            HirBinOp::Add => Some(Helper::AddO),
            HirBinOp::Sub => Some(Helper::SubO),
            HirBinOp::Mul => Some(Helper::MulO),
            _ if safe_divisor => floor,
            HirBinOp::Mod => Some(Helper::FmodO),
            _ => None,
        };
        let narrow = match (fast, &l.narrow, &r.narrow) {
            (Some(fast), Some(ln), Some(rn)) if !effect => Some(Narrow::join(fast, ln, rn)),
            _ => None,
        };
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let text = wrap(&prelude, &format!("{name}({}, {})", l.text, r.text));
        let mut operand = Operand::new(text, Value::Exact).with_effect(effect);
        operand.narrow = narrow;
        Ok(operand)
    }

    /// Narrow an exact runtime value into an `int64_t` cell. With a fast form
    /// the value is computed in `int64_t` first, and a flagged retry re-evaluates
    /// it exactly through `faber_store_i64`; the expression is required to be pure
    /// whenever it carries `narrow`, so evaluating it twice cannot show.
    /// `value` must be an integer carrier; `at` is a C string expression naming the
    /// store in a runtime range failure. Requests store and fast-form helpers.
    pub(crate) fn store_exact(&mut self, value: &Operand, at: &str) -> String {
        self.support.need(Helper::StoreI64);
        let exact = format!("faber_store_i64({}, {at})", value.text);
        self.fast_or(value, exact)
    }

    /// An exact value that reached an `int` cell with no store node: narrow it
    /// to signed 64-bit range with `faber_fit_i64`. The caller must already know an
    /// `int` is required; this function does not inspect the expression's semantic type.
    /// Non-exact carriers pass through unchanged for the caller to validate.
    ///
    /// # Errors
    /// Rejects any exact constant rather than emitting a fit check for it; this path
    /// expects dynamic exact intermediates. Dynamic overflow is a generated runtime trap.
    pub(crate) fn fit(&mut self, value: Operand) -> Result<Operand, CodegenError> {
        if value.value == Value::BigInt {
            let exact = self.magnus_exact(&value);
            return self.fit(exact);
        }
        if value.value != Value::Exact {
            return Ok(value);
        }
        if value.constant.is_some() {
            // ruling: integers are capped at 64 bits (ruling 17)
            return Err(impossible("integer constant beyond i64"));
        }
        self.support.need(Helper::FitI64);
        let exact = format!("faber_fit_i64({})", value.text);
        let text = self.fast_or(&value, exact);
        Ok(Operand::new(text, Value::Int).with_effect(value.effect))
    }

    /// Evaluate a speculative `int64_t` form, using `exact` when a helper flags a retry.
    /// `exact` is already-emitted C source including the consumer's store or fit check.
    /// The local `faber_o` flag accumulates retries across the fast-form tree; the C
    /// conditional prevents eager evaluation of the fallback. This is safe only under
    /// the operand's no-visible-effects invariant, since flagged work is re-evaluated.
    /// Without a fast form, returns `exact` unchanged and requests no extra helpers.
    pub(super) fn fast_or(&mut self, value: &Operand, exact: String) -> String {
        let Some(narrow) = &value.narrow else {
            return exact;
        };
        for helper in &narrow.helpers {
            self.support.need(*helper);
        }
        format!(
            "(__extension__ ({{ int faber_o = 0; int64_t faber_r = {}; faber_o ? {exact} : faber_r; }}))",
            narrow.text
        )
    }

    /// Compare integer carriers, text, booleans, or a supported enumeration pair.
    /// C widens integer operands to `faber_i128` when needed; text uses `strcmp` and
    /// booleans admit only equality. Enumeration equality delegates to its own module.
    /// Unsupported class pairs and operators reject rather than compare pointer identities.
    pub(crate) fn comparison(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        if let (Value::Opt(a), Value::Opt(b)) = (l.value, r.value)
            && a == b
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            )
        {
            return self.optional_comparison(op, a, l, r);
        }
        if let (Value::Class(left), Value::Class(right)) = (l.value, r.value)
            && left == right
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            )
        {
            return self.enum_comparison(op, left, l, r);
        }
        let text_pair = l.value == Value::Text && r.value == Value::Text;
        let truth_pair = l.value == Value::Truth && r.value == Value::Truth;
        if !text_pair && !truth_pair && (!l.is_integer() || !r.is_integer()) {
            return Err(not_yet("comparison of values of different classes"));
        }
        let glyph = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
            other => return Err(not_yet(binary_name(other))),
        };
        if truth_pair && !matches!(glyph, "==" | "!=") {
            return Err(not_yet("ordering of booleans"));
        }
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        // Text orders by code point, which is the order of its UTF-8 bytes
        // read as unsigned: exactly what `strcmp` compares.
        let body = if text_pair {
            format!("(strcmp({}, {}) {glyph} 0)", l.text, r.text)
        } else if l.value == Value::BigInt || r.value == Value::BigInt {
            self.support.need(Helper::BigInt);
            let left = self.magnus_value(&l);
            let right = self.magnus_value(&r);
            format!("(faber_magnus_cmp({left}, {right}) {glyph} 0)")
        } else if truth_pair
            || (l.constant.is_some() && r.constant.is_some())
            || !Self::negative_constant(&l, &r)
        {
            format!("({} {glyph} {})", l.text, r.text)
        } else {
            // A helper hides the call-site width from `-Wtype-limits` while comparing
            // both values in the signed exact carrier, including a full-width `u64`.
            let helper = match op {
                HirBinOp::Lt => "faber_int_lt",
                HirBinOp::Gt => "faber_int_gt",
                HirBinOp::LtEq => "faber_int_le",
                HirBinOp::GtEq => "faber_int_ge",
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "faber_int_eq",
                _ => "faber_int_ne",
            };
            self.support.need(Helper::IntCmp);
            format!("({helper}({}, {}))", l.text, r.text)
        };
        let text = wrap(&prelude, &body);
        Ok(Operand::new(text, Value::Truth).with_effect(effect))
    }

    /// Whether one operand is a negative constant and the other is not a
    /// constant: the comparison could be provably constant for an unsigned
    /// read and trip `-Wtype-limits`, so it takes the helper form.
    pub(super) fn negative_constant(l: &Operand, r: &Operand) -> bool {
        match (l.constant, r.constant) {
            (Some(value), None) | (None, Some(value)) => value < 0,
            _ => false,
        }
    }

    /// Emit `And` or `Or` using C's lazy `&&` or `||` operator.
    /// The caller supplies one of those operators; any other tag would select `||`.
    /// Non-truth operands reject. C sequences the left before the conditional right,
    /// so eager sequencing temporaries would be incorrect. Effects include both sides.
    pub(super) fn logical(op: HirBinOp, l: &Operand, r: &Operand) -> Result<Operand, CodegenError> {
        if l.value != Value::Truth || r.value != Value::Truth {
            return Err(unsupported("logical operator on a non-boolean"));
        }
        let glyph = if op == HirBinOp::And { "&&" } else { "||" };
        Ok(
            Operand::new(format!("({} {glyph} {})", l.text, r.text), Value::Truth)
                .with_effect(l.effect || r.effect),
        )
    }
}
