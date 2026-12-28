//! Expression emission helpers for values.

use super::*;

impl Emitter<'_> {
    /// Emit an integer constant within the ordinary exact representation cap.
    /// Values in signed 64-bit range use an `int64_t` literal; larger values stay exact
    /// for subsequent arithmetic, comparison, display, or a suitable unsigned store.
    /// This records required runtime types and a fold fact, with a pure fast-form leaf
    /// only for the signed-width case. It performs no destination-specific store check.
    ///
    /// # Errors
    /// Rejects values outside the inclusive representation cap.
    pub(crate) fn int(&mut self, value: i128) -> Result<Operand, CodegenError> {
        if !(CAP_MIN..=CAP_MAX).contains(&value) {
            // ruling: integers are capped at 64 bits (ruling 17)
            return Err(impossible(
                "integer constant beyond the 64-bit representation cap",
            ));
        }
        // The literal spells `INT64_C` / `INT64_MIN` wherever it lands, so it
        // needs `<inttypes.h>` itself, not only when stored or printed.
        let (text, class) = if let Ok(narrow) = i64::try_from(value) {
            self.support.need_ints();
            (c_int64(narrow), Value::Int)
        } else {
            self.support.need(Helper::Types);
            (format!("((faber_i128)UINT64_C({value}))"), Value::Exact)
        };
        let narrow = (class == Value::Int).then(|| Narrow::leaf(&text));
        Ok(Operand {
            text,
            value: class,
            constant: Some(value),
            effect: false,
            narrow,
            stored: None,
        })
    }

    /// Build an arena-backed inf value from a source literal with unsigned-u64 magnitude.
    /// The literal's analyzed type must be `inf`; the runtime constructor copies it into the
    /// current program arena, which is guaranteed by the Magnus helper request.
    pub(super) fn inf_u64(&mut self, value: u64) -> Operand {
        self.support.need(Helper::BigInt);
        Operand::new(
            format!("faber_magnus_from_u64(faber_a, UINT64_C({value}))"),
            Value::BigInt,
        )
    }

    /// Parse the HIR's canonical decimal spelling of a literal larger than u64.
    /// The source parser has already validated the decimal digits, but the generated runtime
    /// status check keeps the C helper's success contract explicit.
    pub(super) fn inf_decimal_literal(&mut self, digits: &str) -> Operand {
        self.support.need(Helper::BigInt);
        self.support.need(Helper::Trap);
        let n = self.temps;
        self.temps += 1;
        Operand::new(
            format!(
                "(__extension__ ({{ bool faber_ok{n} = false; faber_magnus faber_v{n} = faber_magnus_parse(faber_a, \"{digits}\", 10, &faber_ok{n}); if (!faber_ok{n}) {{ faber_trap(\"invalid inf literal\"); }} faber_v{n}; }}))"
            ),
            Value::BigInt,
        )
    }

    /// Convert a bounded integer expression to the arena-backed carrier, or retain an existing
    /// inf value unchanged. `value` must be integer-like; callers establish that before use.
    pub(crate) fn magnus_value(&mut self, value: &Operand) -> String {
        self.support.need(Helper::BigInt);
        if value.value == Value::BigInt {
            value.text.clone()
        } else {
            format!(
                "faber_magnus_from_i128(faber_a, (faber_i128)({}))",
                value.text
            )
        }
    }

    /// Narrow an inf value to the emitter's i128 intermediate for a bounded store.
    /// Values outside that intermediate fail explicitly rather than wrapping before the
    /// destination's own width check runs.
    pub(crate) fn magnus_exact(&mut self, value: &Operand) -> Operand {
        self.support.need(Helper::BigInt);
        Operand::new(
            format!("faber_magnus_i128_or_trap({})", value.text),
            Value::Exact,
        )
        .with_effect(value.effect)
    }

    /// A `d64` integer literal: an exact carrier at scale 0, not yet a checked store.
    /// All `u64` payloads fit the decimal's `i128` intermediate; scale-eight storage
    /// range checks happen at a later decimal store rather than during this construction.
    pub(super) fn decimal_int_literal(&mut self, value: u64) -> Operand {
        self.support.need(Helper::Decimal);
        let text = if let Ok(narrow) = i64::try_from(value) {
            self.support.need_ints();
            c_int64(narrow)
        } else {
            self.support.need(Helper::Types);
            format!("(faber_i128)UINT64_C({value})")
        };
        Operand::new(format!("faber_dec_int({text})"), Value::Decimal)
    }

    /// Parse a `d64` literal's interned digit text directly into its scale-eight carrier.
    /// Rejects text the fixed-point parser cannot represent at `d64` width, without
    /// converting through the potentially rounded binary64 payload of the HIR literal.
    pub(super) fn decimal_text_literal(
        &mut self,
        symbol: radix_lexer::Symbol,
    ) -> Result<Operand, CodegenError> {
        let raw = self.names.resolve_symbol(symbol);
        let decoded = radix_codegen_shared::unescape_faber_text(raw);
        let Some(carrier) = radix_codegen_shared::decimal::decimal_text_to_carrier(
            &decoded,
            radix_types::NumericWidth::D64,
        ) else {
            // language: d64 is a 64-bit decimal with a fixed range
            return Err(impossible("decimal literal outside the d64 range"));
        };
        self.support.need(Helper::Decimal);
        self.support.need_ints();
        Ok(Operand::new(
            format!("faber_dec_of({})", c_int64(carrier)),
            Value::Decimal,
        ))
    }

    /// Negate an exact decimal carrier and preserve its effect flag.
    /// The caller must provide `Value::Decimal`; the runtime helper traps on `i128`
    /// negation overflow rather than overflowing signed C arithmetic.
    pub(super) fn decimal_negate(&mut self, value: &Operand) -> Operand {
        self.support.need(Helper::Decimal);
        Operand::new(format!("faber_dec_neg({})", value.text), Value::Decimal)
            .with_effect(value.effect)
    }

    /// Lift an integer arithmetic carrier to an exact decimal at scale zero.
    /// Decimal operands pass through unchanged. Integer fold, fast-form, and store facts
    /// are discarded, while effects are preserved; other carriers reject. This does not
    /// round or range-check a `d64` store.
    pub(super) fn as_decimal(&mut self, value: Operand) -> Result<Operand, CodegenError> {
        match value.value {
            Value::Decimal => Ok(value),
            Value::Int | Value::Exact => {
                self.support.need(Helper::Decimal);
                Ok(Operand::new(
                    format!("faber_dec_int((faber_i128){})", value.text),
                    Value::Decimal,
                )
                .with_effect(value.effect))
            }
            _ => Err(not_yet("decimal operation on a non-numeric value")),
        }
    }

    /// Emit decimal arithmetic and comparisons after lifting integer operands to scale zero.
    /// Helpers operate on integer carriers: division rounds half-even at the larger input
    /// scale, and a later decimal store rounds to scale eight. Comparison uses the runtime's
    /// three-way `faber_dec_cmp`, including its fallback when scale alignment exceeds `i128`.
    /// Non-numeric carriers and unsupported operators reject; carrier overflow traps at runtime.
    pub(super) fn decimal_binary(
        &mut self,
        op: HirBinOp,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let l = self.as_decimal(l)?;
        let r = self.as_decimal(r)?;
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        self.support.need(Helper::Decimal);
        let name = match op {
            HirBinOp::Add => "faber_dec_add",
            HirBinOp::Sub => "faber_dec_sub",
            HirBinOp::Mul => "faber_dec_mul",
            // Both division spellings use decimal division, not integer-to-float division.
            HirBinOp::Div | HirBinOp::TrueDiv => "faber_dec_div",
            HirBinOp::Mod => "faber_dec_rem",
            HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq => {
                let glyph = match op {
                    HirBinOp::Lt => "<",
                    HirBinOp::Gt => ">",
                    HirBinOp::LtEq => "<=",
                    HirBinOp::GtEq => ">=",
                    HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
                    _ => "!=",
                };
                let call = format!("(faber_dec_cmp({}, {}) {glyph} 0)", l.text, r.text);
                return Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(effect));
            }
            other => return Err(not_yet(binary_name(other))),
        };
        let call = format!("{name}({}, {})", l.text, r.text);
        Ok(Operand::new(wrap(&prelude, &call), Value::Decimal).with_effect(effect))
    }

    /// Emit list membership with operands still in their original source order.
    /// `left_is_list` identifies which already-emitted operand has the supplied element
    /// family. Sequencing happens before the operands are rearranged to the runtime's
    /// `(list, member)` call order. The member must match the element read carrier; classes,
    /// nested lists, and unsupported element suffixes reject. Enum elements compare with the
    /// enum's equality rule, rather than pointer identity for payload-bearing variants.
    /// `negated` complements the single truth result, not the element equality rule.
    pub(super) fn list_membership(
        &mut self,
        negated: bool,
        list_elem: Elem,
        left_is_list: bool,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let mut prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let (mut list, mut member) = if left_is_list { (l, r) } else { (r, l) };
        if member.value != Value::from(list_elem.ty()) {
            return Err(unsupported(
                "membership of a value of another element class",
            ));
        }
        if let Elem::Class(def_id) = list_elem {
            let is_enum = self
                .genera
                .get(&def_id)
                .is_some_and(|genus| matches!(&genus.shape, Shape::Enum { .. }));
            if !is_enum {
                return Err(not_yet("membership on a list of genus"));
            }
            self.need_class(Ty::List(list_elem));
            // The loop reads both operands repeatedly. Stabilize them even when their HIR
            // expressions are marked pure: constructing a list or enum payload may allocate.
            prelude.push_str(&self.bind(&mut list)?);
            prelude.push_str(&self.bind(&mut member)?);
            let index = self.temps;
            self.temps += 1;
            let position = format!("faber_i{index}");
            let found = format!("faber_v{index}");
            let item = format!("({})->items[{position}]", list.text);
            let equal = self.enum_equal(def_id, &item, &member.text)?;
            let condition = if equal.starts_with('(') {
                equal
            } else {
                format!("({equal})")
            };
            let call = format!(
                "(__extension__ ({{ bool {found} = false; int64_t {position}; for ({position} = 0; {position} < ({})->len; {position}++) {{ if {condition} {{ {found} = true; break; }} }} {found}; }}))",
                list.text
            );
            let text = if negated { format!("(!{call})") } else { call };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        if matches!(list_elem, Elem::Nested(_)) {
            return Err(not_yet("membership on a nested list"));
        }
        if matches!(list_elem, Elem::Tensor(_)) {
            return Err(not_yet("membership on a list of tensors"));
        }
        if list_elem == Elem::OptionalInt {
            return Err(not_yet("membership on a list of optionals"));
        }
        self.need_class(Ty::List(list_elem));
        let call = format!(
            "(faber_list_{}_contains({}, {}))",
            self.elem_suffix(list_elem)?,
            list.text,
            member.text
        );
        let text = if negated { format!("(!{call})") } else { call };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }

    /// Return the list element class; `None` covers a missing type, failed
    /// classification, or a supported non-list type. No diagnostic is emitted here.
    pub(super) fn list_element(&self, ty: Option<radix_types::TypeId>) -> Option<Elem> {
        match classify(self.type_view(), ty?).ok()? {
            Ty::List(elem) => Some(elem),
            _ => None,
        }
    }

    /// Return the set element class. No diagnostic is emitted for failed classification or
    /// for a supported non-set type.
    pub(super) fn set_element(&self, ty: Option<radix_types::TypeId>) -> Option<Elem> {
        match classify(self.type_view(), ty?).ok()? {
            Ty::Set(elem) => Some(elem),
            _ => None,
        }
    }

    /// The lifted list operators: `xs + ys`, `2 * xs`, `xs / 10`, the
    /// per-element comparisons `xs ≺ ys` / `xs ≼ 3`, and whole-list `≡`.
    /// Called only when at least one operand is a list; the source HIR types identify
    /// which side supplies the element family. `ty` distinguishes a scalar whole-list
    /// equality result from a lifted list of booleans; absent/unclassifiable result types
    /// are treated as non-list here. Except for membership, only integer and float lists
    /// are admitted. Analysis must already establish compatible element and scalar types;
    /// this path chooses helper families without rechecking every operand combination.
    pub(super) fn list_binary(
        &mut self,
        op: HirBinOp,
        left: &HirExpression,
        right: &HirExpression,
        ty: Option<radix_types::TypeId>,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let left_elem = self.list_element(left.ty);
        let right_elem = self.list_element(right.ty);
        // `x ∈ xs` / `x ∉ xs`: membership is the list family's `contains`, with
        // the member on the value side. The list element class picks the
        // family, so this runs before the numeric-only lift restriction.
        if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
            let (list_elem, left_is_list) = match (left_elem, right_elem) {
                (Some(elem), None) => (elem, true),
                (None, Some(elem)) => (elem, false),
                _ => return Err(not_yet("membership without one list operand")),
            };
            return self.list_membership(op == HirBinOp::NotBetween, list_elem, left_is_list, l, r);
        }
        let Some(elem) = left_elem.or(right_elem) else {
            return Err(not_yet("elementwise operator without a list operand"));
        };
        // Raw-bits lists are not numbers: they take no lifted arithmetic, only whole-list
        // equality, which compares their patterns.
        let bits_equality = matches!(elem, Elem::Bits(_))
            && matches!(
                op,
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
            );
        let suffix = match elem {
            Elem::Int => "i64".to_owned(),
            Elem::Float => "f64".to_owned(),
            Elem::Float32 => "f32".to_owned(),
            Elem::Bits(_) if bits_equality => self.elem_suffix(elem)?,
            _ => return Err(not_yet("elementwise operator on a non-numeric list")),
        };
        let suffix = suffix.as_str();
        let result_is_list = ty.is_some_and(|ty| {
            classify(self.type_view(), ty).is_ok_and(|class| matches!(class, Ty::List(_)))
        });
        // Whole-list equality is one `bool` over the element equality; the
        // lifted comparison is a list of `bool`.
        let whole_equality = matches!(
            op,
            HirBinOp::Eq
                | HirBinOp::StrictEq
                | HirBinOp::NotEq
                | HirBinOp::StrictNotEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) && !result_is_list
            && left_elem.is_some()
            && right_elem.is_some();
        if whole_equality {
            self.support.need(Helper::ListLift);
            let effect = l.effect || r.effect;
            let mut operands = [l, r];
            let prelude = self.sequence(&mut operands)?;
            let [l, r] = operands;
            let call = format!("faber_list_{suffix}_equal({}, {})", l.text, r.text);
            let negate = matches!(
                op,
                HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq
            );
            let text = if negate {
                format!("(!{call})")
            } else {
                format!("({call})")
            };
            return Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect));
        }
        let op_name = match op {
            HirBinOp::Add => "add",
            HirBinOp::Sub => "sub",
            HirBinOp::Mul => "mul",
            HirBinOp::Div => "div",
            HirBinOp::Lt => "lt",
            HirBinOp::Gt => "gt",
            HirBinOp::LtEq => "le",
            HirBinOp::GtEq => "ge",
            HirBinOp::ApproxEq => "eq",
            HirBinOp::ApproxNotEq => "ne",
            _ => return Err(not_yet(binary_name(op))),
        };
        let side = match (left_elem.is_some(), right_elem.is_some()) {
            (true, true) => "pair",
            (true, false) => "left",
            _ => "right",
        };
        self.support.need(Helper::ListLift);
        let effect = l.effect || r.effect;
        let mut operands = [l, r];
        let prelude = self.sequence(&mut operands)?;
        let [l, r] = operands;
        let call = format!(
            "faber_list_{suffix}_{op_name}_lift_{side}(faber_a, {}, {})",
            l.text, r.text
        );
        let value = if matches!(
            op,
            HirBinOp::Lt
                | HirBinOp::Gt
                | HirBinOp::LtEq
                | HirBinOp::GtEq
                | HirBinOp::ApproxEq
                | HirBinOp::ApproxNotEq
        ) {
            Value::List(Elem::Bool)
        } else {
            Value::List(elem)
        };
        Ok(Operand::new(wrap(&prelude, &call), value).with_effect(effect))
    }
}
