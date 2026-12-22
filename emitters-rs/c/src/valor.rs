//! Arena-backed tagged dynamic-value construction and strict extraction for C emission.
//!
//! JSON literals and scalar boxing build a single recursive runtime tree. Dynamic extraction
//! is intentionally type-directed: only a `numerus` tag supplies an integer, and aggregate
//! conversion validates every member before producing a typed list or table. JSON text parsing
//! and serialization remain outside this emitter surface.

use crate::Emitter;
use crate::error::{impossible, not_yet, unsupported};
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use crate::ty::{Elem, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::HirLiteral;
use radix_types::BitsWidth;
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Lower a compile-time JSON value to recursively arena-owned tagged nodes.
    ///
    /// Object order is retained for display and later conversion. String payloads are decoded
    /// with the active name catalog and copied into the normal C text literal pool; node and
    /// aggregate storage is allocated from `faber_a`.
    pub(crate) fn valor_json_literal(
        &mut self,
        value: &radix_syntax::JsonValue,
    ) -> Result<Operand, CodegenError> {
        use radix_syntax::JsonValue;
        self.support.need(Helper::Dynamic);
        let text = match value {
            JsonValue::Null => "faber_valor_nihil(faber_a)".to_owned(),
            JsonValue::Bool(value) => {
                format!(
                    "faber_valor_bivalens(faber_a, {})",
                    if *value { "true" } else { "false" }
                )
            }
            JsonValue::Int(value) => format!(
                "faber_valor_numerus(faber_a, {})",
                crate::expr::c_int64(*value)
            ),
            JsonValue::Float(value) => {
                let literal = self.float_literal(*value);
                format!("faber_valor_fractus(faber_a, {})", literal.text)
            }
            JsonValue::String(symbol) => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                format!(
                    "faber_valor_textus(faber_a, {})",
                    self.text_literal(&decoded)?
                )
            }
            JsonValue::Array(elements) => {
                let count = elements.len();
                let mut body = format!(
                    "faber_valor *faber_json = faber_valor_lista_new(faber_a, INT64_C({count})); "
                );
                for (index, element) in elements.iter().enumerate() {
                    let item = self.valor_json_literal(element)?;
                    body.push_str(&format!(
                        "faber_valor_lista_set(faber_json, INT64_C({index}), {}); ",
                        item.text
                    ));
                }
                format!("(__extension__ ({{ {body}faber_json; }}))")
            }
            JsonValue::Object(members) => {
                let count = members.len();
                let mut body = format!(
                    "faber_valor *faber_json = faber_valor_tabula_new(faber_a, INT64_C({count})); "
                );
                for member in members {
                    let raw = self.names.resolve_symbol(member.key);
                    let decoded = radix_codegen_shared::unescape_faber_text(raw);
                    let key = self.text_literal(&decoded)?;
                    let item = self.valor_json_literal(&member.value)?;
                    body.push_str(&format!(
                        "faber_valor_tabula_put(faber_json, {key}, {}); ",
                        item.text
                    ));
                }
                format!("(__extension__ ({{ {body}faber_json; }}))")
            }
        };
        Ok(Operand::new(text, Value::Dynamic).with_effect(true))
    }

    /// Lower an ordinary `lista<valor>` literal to one dynamic list node, boxing members
    /// individually in source order. Spread syntax remains unsupported for dynamic values.
    pub(crate) fn valor_array_literal(
        &mut self,
        elements: &[radix_hir::HirArrayElement],
    ) -> Result<Operand, CodegenError> {
        let count = elements.len();
        let temp = format!("faber_valor_list_{}", self.temps);
        self.temps += 1;
        self.support.need(Helper::Dynamic);
        let mut body =
            format!("faber_valor *{temp} = faber_valor_lista_new(faber_a, INT64_C({count})); ");
        for (index, element) in elements.iter().enumerate() {
            let radix_hir::HirArrayElement::Expr(expression) = element else {
                return Err(not_yet("spread in a valor list literal"));
            };
            let item = self.expr(expression)?;
            let source = expression
                .ty
                .map(|ty| crate::ty::classify(self.type_view(), ty))
                .transpose()?;
            let item = if item.value == Value::Dynamic {
                item
            } else {
                self.valor_box(item, source)?
            };
            body.push_str(&format!(
                "faber_valor_lista_set({temp}, INT64_C({index}), {}); ",
                item.text
            ));
        }
        Ok(Operand::new(
            format!("(__extension__ ({{ {body}{temp}; }}))"),
            Value::Dynamic,
        )
        .with_effect(true))
    }

    /// Box a contextual scalar literal into the dynamic tree representation.
    ///
    /// JSON literals recurse through `valor_json_literal`; ordinary Faber scalar literals use
    /// their already-decoded or analyzed payload. Other literal families remain refused.
    pub(crate) fn valor_typed_literal(
        &mut self,
        literal: &HirLiteral,
    ) -> Result<Operand, CodegenError> {
        use HirLiteral as L;
        self.support.need(Helper::Dynamic);
        let text = match literal {
            L::JsonValue(value) => return self.valor_json_literal(value),
            L::Int(value) | L::IntText { value, .. } => {
                let Ok(value) = i64::try_from(*value) else {
                    // ruling: integers are capped at 64 bits (ruling 17)
                    return Err(impossible("valor numerus outside signed 64-bit range"));
                };
                format!(
                    "faber_valor_numerus(faber_a, {})",
                    crate::expr::c_int64(value)
                )
            }
            L::Infinity => {
                let number = self.float_literal(f64::INFINITY);
                format!("faber_valor_fractus(faber_a, {})", number.text)
            }
            L::NaN => {
                let number = self.float_literal(f64::NAN);
                format!("faber_valor_fractus(faber_a, {})", number.text)
            }
            L::Float(value) | L::FloatText { value, .. } => {
                let number = self.float_literal(*value);
                format!("faber_valor_fractus(faber_a, {})", number.text)
            }
            L::String(symbol) | L::Ascii(symbol) => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                format!(
                    "faber_valor_textus(faber_a, {})",
                    self.text_literal(&decoded)?
                )
            }
            L::Bool(value) => format!(
                "faber_valor_bivalens(faber_a, {})",
                if *value { "true" } else { "false" }
            ),
            L::Nil => "faber_valor_nihil(faber_a)".to_owned(),
            // ruling: integers are capped at 64 bits (ruling 17)
            L::BigInt(_) => return Err(impossible("integer literal beyond u64")),
            L::Bytes(_) => return Err(not_yet("byte buffer literal as valor")),
            L::Regex(..) => return Err(not_yet("regex literal as valor")),
        };
        Ok(Operand::new(text, Value::Dynamic).with_effect(true))
    }

    /// Convert a dynamic value by strict tag extraction, or box the supported scalar source.
    ///
    /// Aggregate helpers return null on a wrong root tag or any wrong member. The caller's
    /// fallback is emitted only in that failure arm, preserving the runner's all-or-nothing
    /// conversion behavior. Without a fallback the same failed extraction traps.
    pub(crate) fn valor_conversion(
        &mut self,
        value: Operand,
        source: Option<Ty>,
        target: Ty,
        recovery: Option<&radix_hir::HirExpression>,
        allow_missing_defaults: bool,
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Dynamic);
        if target == Ty::Value && value.value == Value::Dynamic {
            return Ok(value);
        }
        if target == Ty::Value {
            return self.valor_box(value, source);
        }
        if value.value != Value::Dynamic {
            return Err(not_yet("conversion to valor from this value class"));
        }
        self.need_class(target);
        if let Ty::Class(def_id) = target {
            return self.valor_genus_conversion(&value, def_id, recovery, allow_missing_defaults);
        }
        let (extract, result_type, helper) = match target {
            Ty::Int => (
                "faber_valor_numerus_i64",
                "int64_t",
                "value to integer conversion failed",
            ),
            Ty::BigInt => {
                self.support.need(Helper::BigInt);
                (
                    "faber_valor_inf",
                    "faber_magnus",
                    "value to integer conversion failed",
                )
            }
            Ty::Float => (
                "faber_valor_numerus_f64",
                "double",
                "value to float conversion failed",
            ),
            Ty::List(Elem::Int) => (
                "faber_valor_lista_numerus",
                "faber_list_i64 *",
                "value to list conversion failed",
            ),
            Ty::Map(Elem::Text, Elem::Int) => (
                "faber_valor_tabula_numerus",
                "faber_map_text_i64 *",
                "value to map conversion failed",
            ),
            _ => return Err(not_yet("conversion from valor to this type")),
        };
        let temp = format!("faber_valor_result_{}", self.temps);
        self.temps += 1;
        let (declaration, success_expr) = match target {
            Ty::Int | Ty::Float | Ty::BigInt => (
                format!(
                    "{result_type} {temp} = {}; ",
                    if target == Ty::BigInt {
                        "(faber_magnus){0}"
                    } else {
                        "0"
                    }
                ),
                if target == Ty::BigInt {
                    format!("{extract}(faber_a, {}, &{temp})", value.text)
                } else {
                    format!("{extract}({}, &{temp})", value.text)
                },
            ),
            Ty::List(Elem::Int) | Ty::Map(Elem::Text, Elem::Int) => (
                format!(
                    "{result_type} {temp} = {extract}(faber_a, {}); ",
                    value.text
                ),
                format!("{temp} != NULL"),
            ),
            _ => return Err(not_yet("conversion from valor to this type")),
        };
        let (tail, effect) = if let Some(recovery) = recovery {
            let fallback = self.expr(recovery)?;
            if fallback.value != Value::from(target) {
                return Err(unsupported("recovery value of a different class"));
            }
            (
                format!("{success_expr} ? {temp} : {}", fallback.text),
                value.effect || fallback.effect,
            )
        } else {
            self.support.need(Helper::Trap);
            (
                format!(
                    "{success_expr} ? {temp} : ({trap}, {temp})",
                    trap = crate::trap::c_trap(
                        &format!("{helper:?}"),
                        radix_runtime_contract::trap::TrapKind::Conversion,
                    ),
                ),
                value.effect,
            )
        };
        Ok(Operand::new(
            format!("(__extension__ ({{ {declaration}{tail}; }}))"),
            Value::from(target),
        )
        .with_effect(effect))
    }

    /// Decode an object-shaped dynamic value into a class, consulting each field's JSON wire key.
    /// Valor-origin values may omit fields with a natural zero; JSON-origin values may not.
    fn valor_genus_conversion(
        &mut self,
        value: &Operand,
        def_id: radix_hir::DefId,
        recovery: Option<&radix_hir::HirExpression>,
        allow_missing_defaults: bool,
    ) -> Result<Operand, CodegenError> {
        let (c_name, fields) = {
            let genus = self
                .genera
                .get(&def_id)
                .ok_or_else(|| unsupported("genus outside the program"))?;
            if !matches!(genus.shape, crate::genus::Shape::Class) || genus.fields.is_empty() {
                return Err(not_yet("valor conversion to an empty or tagged genus"));
            }
            (genus.c_name.clone(), genus.fields.clone())
        };
        let input = format!("faber_valor_source_{}", self.temps);
        let output = format!("faber_valor_genus_{}", self.temps);
        let object = format!("faber_valor_object_{}", self.temps);
        self.temps += 1;
        let mut body = format!(
            "const faber_valor *{input} = {}; bool faber_valor_ok = {input} != NULL && {input}->tag == FABER_VALOR_TABULA; {c_name} *{object} = NULL; if (faber_valor_ok) {{ {object} = faber_alloc(faber_a, sizeof *{object}); ",
            value.text
        );
        for (index, field) in fields.iter().enumerate() {
            if matches!(field.ty, Ty::Opt(_) | Ty::None) {
                return Err(not_yet("optional genus field in valor conversion"));
            }
            let wire = format!("faber_valor_field_{index}");
            let key = crate::expr::c_string(&field.json_key)?;
            let destination = format!("{object}->{}", field.c_name);
            let field_type = self.c_type(field.ty)?;
            write!(
                body,
                "const faber_valor *{wire} = faber_valor_tabula_get({input}, {key}); if (faber_valor_ok && {wire} != NULL) {{ ",
            )
            .ok();
            match field.ty {
                Ty::Int => {
                    write!(
                        body,
                        "if (!faber_valor_numerus_i64({wire}, &{destination})) faber_valor_ok = false; "
                    )
                    .ok();
                }
                Ty::Sized(width) => {
                    let temp = format!("faber_valor_integer_{index}");
                    let (low, high) = width.range();
                    let low = i64::try_from(low.max(i128::from(i64::MIN)))
                        .map_err(|_| not_yet("sized genus field lower bound"))?;
                    let high = i64::try_from(high.min(i128::from(i64::MAX)))
                        .map_err(|_| not_yet("sized genus field upper bound"))?;
                    write!(
                        body,
                        "int64_t {temp} = 0; if (!faber_valor_numerus_i64({wire}, &{temp}) || {temp} < {} || {temp} > {}) faber_valor_ok = false; else {destination} = ({field_type}){temp}; ",
                        crate::expr::c_int64(low),
                        crate::expr::c_int64(high),
                    )
                    .ok();
                }
                Ty::Float => {
                    write!(
                        body,
                        "if (!faber_valor_numerus_f64({wire}, &{destination})) faber_valor_ok = false; "
                    )
                    .ok();
                }
                Ty::Float32 => {
                    let temp = format!("faber_valor_number_{index}");
                    write!(
                        body,
                        "double {temp} = 0.0; if (!faber_valor_numerus_f64({wire}, &{temp})) faber_valor_ok = false; else {destination} = ({field_type}){temp}; "
                    )
                    .ok();
                }
                Ty::Text => {
                    write!(
                        body,
                        "if (!faber_valor_textus_text({wire}, &{destination})) faber_valor_ok = false; "
                    )
                    .ok();
                }
                Ty::Bool => {
                    write!(
                        body,
                        "if (!faber_valor_bivalens_bool({wire}, &{destination})) faber_valor_ok = false; "
                    )
                    .ok();
                }
                _ => return Err(not_yet("genus field in valor conversion")),
            }
            body.push_str("} else if (faber_valor_ok) { ");
            if let Some(default) = &field.default {
                let fallback = self.field_value(default, field.ty)?;
                write!(body, "{destination} = {}; ", fallback.text).ok();
            } else if allow_missing_defaults {
                let natural = match field.ty {
                    Ty::Int | Ty::Sized(_) => "INT64_C(0)".to_owned(),
                    Ty::Float => "0.0".to_owned(),
                    Ty::Float32 => "0.0f".to_owned(),
                    Ty::Bool => "false".to_owned(),
                    Ty::Text => self.text_literal("")?,
                    _ => return Err(not_yet("genus field without a valor missing default")),
                };
                write!(body, "{destination} = {natural}; ").ok();
            } else {
                body.push_str("faber_valor_ok = false; ");
            }
            body.push_str("} ");
        }
        body.push_str("} ");
        let target_type = self.c_type(Ty::Class(def_id))?;
        let failure = if let Some(recovery) = recovery {
            let fallback = self.expr(recovery)?;
            if fallback.value != Value::Class(def_id) {
                return Err(unsupported("recovery value of a different class"));
            }
            format!(
                "if (!faber_valor_ok) {output} = {}; else {output} = {object}; ",
                fallback.text
            )
        } else {
            let route = self.fault_route("\"value to record conversion failed\"");
            format!("if (!faber_valor_ok) {{ {route} }} {output} = {object}; ")
        };
        let text = format!(
            "(__extension__ ({{ {body}{target_type}{output} = NULL; {failure}{output}; }}))"
        );
        let effect = value.effect || recovery.is_some();
        Ok(Operand::new(text, Value::Class(def_id)).with_effect(effect))
    }

    /// Box a statically typed scalar or byte list into a fresh dynamic node tree.
    fn valor_box(&mut self, value: Operand, source: Option<Ty>) -> Result<Operand, CodegenError> {
        let text = match (source, value.value) {
            (Some(Ty::BigInt), Value::BigInt) => {
                self.support.need(Helper::BigInt);
                format!("faber_valor_magnus(faber_a, {})", value.text)
            }
            (Some(Ty::Int | Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_)), Value::Int) => {
                format!("faber_valor_numerus(faber_a, (int64_t)({}))", value.text)
            }
            (Some(Ty::Int | Ty::Sized(_) | Ty::Modular(_) | Ty::Saturating(_)), Value::Exact) => {
                format!("faber_valor_numerus(faber_a, (int64_t)({}))", value.text)
            }
            (Some(Ty::Float), Value::Float) => {
                format!("faber_valor_fractus(faber_a, {})", value.text)
            }
            (Some(Ty::Float32), Value::Float32) => {
                format!("faber_valor_fractus(faber_a, (double)({}))", value.text)
            }
            (Some(Ty::Text), Value::Text) => {
                format!("faber_valor_textus(faber_a, {})", value.text)
            }
            (Some(Ty::Bool), Value::Truth) => {
                format!("faber_valor_bivalens(faber_a, {})", value.text)
            }
            (Some(Ty::None), Value::None) => "faber_valor_nihil(faber_a)".to_owned(),
            (Some(Ty::List(Elem::Bits(BitsWidth::B8))), Value::List(Elem::Bits(BitsWidth::B8))) => {
                let temp = format!("faber_valor_bytes_{}", self.temps);
                self.temps += 1;
                return Ok(Operand::new(
                    format!(
                        "(__extension__ ({{ faber_valor *{temp} = faber_valor_lista_new(faber_a, ({})->len); \\
                         for (int64_t faber_valor_i = 0; faber_valor_i < ({})->len; faber_valor_i++) {{ \\
                         faber_valor_lista_set({temp}, faber_valor_i, faber_valor_numerus(faber_a, \\
                         (int64_t)(({})->items[faber_valor_i]))); }} {temp}; }}))",
                        value.text, value.text, value.text
                    ),
                    Value::Dynamic,
                )
                .with_effect(true));
            }
            _ => return Err(not_yet("conversion to valor from this value class")),
        };
        Ok(Operand::new(text, Value::Dynamic).with_effect(true))
    }
}
