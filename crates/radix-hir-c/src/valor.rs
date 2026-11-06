//! Arena-backed tagged dynamic-value construction and strict extraction for C emission.
//!
//! JSON literals and scalar boxing build a single recursive runtime tree. Dynamic extraction
//! is intentionally type-directed: only a `numerus` tag supplies an integer, and aggregate
//! conversion validates every member before producing a typed list or table. JSON text parsing
//! and serialization remain outside this emitter surface.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use crate::ty::{Elem, Ty};
use radix_codegen_shared::CodegenError;
use radix_hir::HirLiteral;
use radix_types::BitsWidth;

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
        self.support.need(Helper::Valor);
        let text = match value {
            JsonValue::Null => "faber_valor_nihil(faber_a)".to_owned(),
            JsonValue::Bool(value) => {
                format!(
                    "faber_valor_bivalens(faber_a, {})",
                    if *value { "true" } else { "false" }
                )
            }
            JsonValue::Numerus(value) => format!(
                "faber_valor_numerus(faber_a, {})",
                crate::expr::c_int64(*value)
            ),
            JsonValue::Fractus(value) => {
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
        Ok(Operand::new(text, Value::Valor).with_effect(true))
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
        self.support.need(Helper::Valor);
        let mut body =
            format!("faber_valor *{temp} = faber_valor_lista_new(faber_a, INT64_C({count})); ");
        for (index, element) in elements.iter().enumerate() {
            let radix_hir::HirArrayElement::Expr(expression) = element else {
                return Err(unsupported("spread in a valor list literal"));
            };
            let item = self.expr(expression)?;
            let source = expression
                .ty
                .map(|ty| crate::ty::classify(self.types, ty))
                .transpose()?;
            let item = if item.value == Value::Valor {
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
            Value::Valor,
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
        self.support.need(Helper::Valor);
        let text = match literal {
            L::JsonValor(value) => return self.valor_json_literal(value),
            L::Int(value) => {
                let Ok(value) = i64::try_from(*value) else {
                    return Err(unsupported("valor numerus outside signed 64-bit range"));
                };
                format!(
                    "faber_valor_numerus(faber_a, {})",
                    crate::expr::c_int64(value)
                )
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
            L::BigInt(_) => return Err(unsupported("integer literal beyond u64")),
            L::Octeti(_) => return Err(unsupported("byte buffer literal as valor")),
            L::Regex(..) => return Err(unsupported("regex literal as valor")),
        };
        Ok(Operand::new(text, Value::Valor).with_effect(true))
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
    ) -> Result<Operand, CodegenError> {
        self.support.need(Helper::Valor);
        if target == Ty::Valor && value.value == Value::Valor {
            return Ok(value);
        }
        if target == Ty::Valor {
            return self.valor_box(value, source);
        }
        if value.value != Value::Valor {
            return Err(unsupported("conversion to valor from this value class"));
        }
        self.need_class(target);
        let (extract, result_type, helper) = match target {
            Ty::Int => (
                "faber_valor_numerus_i64",
                "int64_t",
                "valor to numerus conversion failed",
            ),
            Ty::Float => (
                "faber_valor_numerus_f64",
                "double",
                "valor to fractus conversion failed",
            ),
            Ty::List(Elem::Int) => (
                "faber_valor_lista_numerus",
                "faber_list_i64 *",
                "valor lista to numerus conversion failed",
            ),
            Ty::Map(Elem::Text, Elem::Int) => (
                "faber_valor_tabula_numerus",
                "faber_map_text_i64 *",
                "valor tabula to numerus conversion failed",
            ),
            _ => return Err(unsupported("conversion from valor to this type")),
        };
        let temp = format!("faber_valor_result_{}", self.temps);
        self.temps += 1;
        let (declaration, success_expr) = match target {
            Ty::Int | Ty::Float => (
                format!("{result_type} {temp} = 0; "),
                format!("{extract}({}, &{temp})", value.text),
            ),
            Ty::List(Elem::Int) | Ty::Map(Elem::Text, Elem::Int) => (
                format!(
                    "{result_type} {temp} = {extract}(faber_a, {}); ",
                    value.text
                ),
                format!("{temp} != NULL"),
            ),
            _ => return Err(unsupported("conversion from valor to this type")),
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

    /// Box a statically typed scalar or byte list into a fresh dynamic node tree.
    fn valor_box(&mut self, value: Operand, source: Option<Ty>) -> Result<Operand, CodegenError> {
        let text = match (source, value.value) {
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
                    Value::Valor,
                )
                .with_effect(true));
            }
            _ => return Err(unsupported("conversion to valor from this value class")),
        };
        Ok(Operand::new(text, Value::Valor).with_effect(true))
    }
}
