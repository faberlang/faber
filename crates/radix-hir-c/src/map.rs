//! HIR map literals, indexed access, membership, and receiver intrinsics for C output.
//!
//! `expr.rs` and `stmt.rs` dispatch analyzed HIR here with the emitter's matching type table
//! and name catalog. Map classes admitted by `ty.rs` have only integer or text keys and values.
//! These routines return C operands or statement text, allocate temporary names, and record
//! runtime requirements. Optional chaining belongs to `option.rs`; projection sorting belongs
//! to `list.rs`, and iteration to `stmt.rs`.
//!
//! A map is an arena pointer, so ordinary binding aliases it; null denotes optional absence, not
//! an empty map. `runtime/c/faber.h` owns parallel key/value lists and an open-addressing index.
//! The lists have equal live lengths and corresponding positions: deletion compacts both, while
//! replacing a key updates its value rather than adding a duplicate. Storage currently retains
//! insertion order, but callers must not rely on a map traversal order. Even an empty map allocates
//! an object, two list objects, and its index.
//!
//! Unsupported types, literal forms, and methods return `CodegenError`. Missing bracket keys
//! trap in generated code; optional reads return none instead. Emission mutates only local
//! emitter state and builds strings: no files are read or written and no tools are launched.
//! Partial helper requests and temporary claims survive an error inside the pass, so the caller
//! discards that pass. `lib.rs` assembles the translation unit and threads an arena when recorded
//! helpers allocate.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value, wrap};
use crate::helpers::{Helper, ListOp};
use crate::ty::{Elem, Inner, Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpression, HirObjectField, HirObjectKey};
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::MirCollectionOp;
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Compose runtime family suffixes in key/value order, such as `text_i64`.
    /// Callers must provide a pair admitted by map classification: this only asks `elem_suffix`
    /// to spell each class and does not check whether the combined map family exists.
    ///
    /// # Errors
    /// Propagates element-suffix errors, such as a genus absent from emitter metadata.
    pub(crate) fn map_suffix(&self, k: Elem, v: Elem) -> Result<String, CodegenError> {
        Ok(format!("{}_{}", self.elem_suffix(k)?, self.elem_suffix(v)?))
    }

    /// Spell the C pointer type for a classified map, such as `faber_map_i64_text *`.
    /// Requires a runtime-supported key/value pair as for `map_suffix`. Neither declares the
    /// struct nor records helper requirements.
    ///
    /// # Errors
    /// Propagates the element-spelling errors of `map_suffix`.
    pub(crate) fn map_c_type(&self, k: Elem, v: Elem) -> Result<String, CodegenError> {
        Ok(format!("faber_map_{} *", self.map_suffix(k, v)?))
    }

    /// Emit construction of a fresh empty map with its arena-owned object, lists, and index.
    /// The key/value classes must come from map classification. Records both list families and
    /// allocation support. Runtime allocation failures trap.
    ///
    /// # Errors
    /// Propagates family-spelling errors; supported map classes always have runtime families.
    pub(crate) fn empty_map(&mut self, k: Elem, v: Elem) -> Result<Operand, CodegenError> {
        self.need_class(Ty::Map(k, v));
        self.support.need(Helper::List(k, ListOp::New));
        self.support.need(Helper::List(v, ListOp::New));
        Ok(Operand::new(
            format!("faber_map_{}_new(faber_a)", self.map_suffix(k, v)?),
            Value::Map(k, v),
        ))
    }

    /// Emit a fresh map populated by one put statement per object entry, in entry order.
    /// Duplicate keys replace earlier values. Each entry needs an explicit value accepted by
    /// `element`. A computed key and its value are emitted directly as arguments of the same
    /// C call, without a sequencing prelude between them; their evaluation order is not established
    /// by entry ordering. The resulting GNU statement expression is marked effectful.
    ///
    /// # Errors
    /// Rejects shorthand values, spread keys, and class mismatches; key/value emission and
    /// helper-spelling errors propagate.
    pub(crate) fn map_entries(
        &mut self,
        k: Elem,
        v: Elem,
        entries: &[HirObjectField],
    ) -> Result<Operand, CodegenError> {
        let map = self.empty_map(k, v)?;
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body = format!("{} {target} = {}; ", self.map_c_type(k, v)?, map.text);
        for entry in entries {
            let key = self.map_key(&entry.key, k)?;
            let Some(value) = &entry.value else {
                return Err(unsupported("shorthand value in a map literal"));
            };
            let value = self.element(value, v)?;
            write!(
                body,
                "faber_map_{}_put(faber_a, {target}, {}, {}); ",
                self.map_suffix(k, v)?,
                key.text,
                value.text
            )
            .ok();
        }
        let text = format!("(__extension__ ({{ {body}{target}; }}))");
        Ok(Operand::new(text, Value::Map(k, v)).with_effect(true))
    }

    /// Emit a JSON-object literal whose analyzed type ascribes it to a map.
    /// Requires text keys and an object payload, with scalar members accepted by `json_value`.
    /// Keys are decoded through the emitter's interner and members are inserted in stored order;
    /// duplicate keys replace earlier values. Returns an effectful construction expression
    /// and records allocation support.
    ///
    /// # Errors
    /// Rejects non-text keys, non-object payloads, and nested/mismatched member values;
    /// literal-encoding and family-spelling errors propagate.
    pub(crate) fn map_json_literal(
        &mut self,
        k: Elem,
        v: Elem,
        value: &radix_syntax::JsonValue,
    ) -> Result<Operand, CodegenError> {
        if k != Elem::Text {
            return Err(unsupported("non-text key in a map literal"));
        }
        let radix_syntax::JsonValue::Object(members) = value else {
            return Err(unsupported("json literal that is not an object"));
        };
        let map = self.empty_map(k, v)?;
        let target = format!("faber_t{}", self.temps);
        self.temps += 1;
        let mut body = format!("{} {target} = {}; ", self.map_c_type(k, v)?, map.text);
        for member in members {
            let raw = self.names.resolve_symbol(member.key);
            let decoded = radix_codegen_shared::unescape_faber_text(raw);
            let key = self.text_literal(&decoded)?;
            let value = self.json_value(&member.value, v)?;
            write!(
                body,
                "faber_map_{}_put(faber_a, {target}, {key}, {}); ",
                self.map_suffix(k, v)?,
                value.text
            )
            .ok();
        }
        let text = format!("(__extension__ ({{ {body}{target}; }}))");
        Ok(Operand::new(text, Value::Map(k, v)).with_effect(true))
    }

    /// Emit a JSON scalar in exactly the requested map value class: integer or text.
    /// Strings resolve in this emitter's catalog and are unescaped before C literal creation.
    /// Other JSON forms/classes return a named rejection; literal validation errors propagate.
    fn json_value(
        &mut self,
        value: &radix_syntax::JsonValue,
        v: Elem,
    ) -> Result<Operand, CodegenError> {
        use radix_syntax::JsonValue;
        match (value, v) {
            (JsonValue::Numerus(n), Elem::Int) => self.int(i128::from(*n)),
            (JsonValue::String(symbol), Elem::Text) => {
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                Ok(Operand::new(self.text_literal(&decoded)?, Value::Text))
            }
            _ => Err(unsupported("json value outside the map value class")),
        }
    }

    /// Emit an object key in the map's key class.
    /// String and identifier keys require text and are unescaped as literal text, not resolved
    /// as bindings. Computed keys use `element` storage checks; spread keys reject. Symbols must
    /// belong to the catalog's interner. Unsupported key forms and literal/store errors propagate
    /// without returning a partially emitted key.
    fn map_key(&mut self, key: &HirObjectKey, k: Elem) -> Result<Operand, CodegenError> {
        match key {
            HirObjectKey::String(symbol) | HirObjectKey::Ident(symbol) => {
                if k != Elem::Text {
                    return Err(unsupported("non-text key in a map literal"));
                }
                let raw = self.names.resolve_symbol(*symbol);
                let decoded = radix_codegen_shared::unescape_faber_text(raw);
                Ok(Operand::new(self.text_literal(&decoded)?, Value::Text))
            }
            HirObjectKey::Computed(expr) => self.element(expr, k),
            HirObjectKey::Spread(_) => Err(unsupported("spread in a map literal")),
        }
    }

    /// Emit the failable map read `apud(key)`: the checked out-parameter
    /// lookup, faulting the channel with the at-report text on a missing key
    /// instead of trapping. Presence and the value read share one helper call,
    /// so the admitted path reads the value the lookup already found.
    ///
    /// # Errors
    /// Propagates key lowering, sequencing, and C-type/family errors.
    pub(crate) fn map_at_read(
        &mut self,
        map: Operand,
        k: Elem,
        v: Elem,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [key] = args else {
            return Err(unsupported("map read without one key"));
        };
        let key = self.element(&key.expr, k)?;
        let mut operands = [map, key];
        let prelude = self.sequence(&mut operands)?;
        let [map, key] = operands;
        let (map, key) = (map.text, key.text);
        self.need_class(Ty::Map(k, v));
        self.support.need(Helper::List(v, ListOp::New));
        let suffix = self.map_suffix(k, v)?;
        let slot = format!("faber_v{}", self.temps);
        self.temps += 1;
        let c_type = self.elem_c_type(v)?;
        let payload = self.text_literal(crate::expr::AT_OUT_OF_RANGE)?;
        let route = self.fault_route(&payload);
        let call = format!("faber_map_{suffix}_get({map}, {key}, &{slot})");
        let body = format!("{c_type} {slot} = 0; if (!{call}) {{ {route} }} {slot};");
        // A statement body is only an expression through the extension wrapper,
        // even when the sequencing prelude is empty.
        Ok(Operand::new(
            format!("(__extension__ ({{ {prelude}{body} }}))"),
            Value::from(v.ty()),
        )
        .with_effect(true))
    }

    /// Emit bracket access using a checked out-parameter lookup.
    /// The caller must supply the base's classified key/value pair; the key is checked through
    /// `element`, while the base class is not rechecked here. Receiver/key effects are sequenced.
    /// Generated code traps with `tabula missing key` on absence, otherwise yields the value's
    /// read form. Registers map support and conservatively marks the result effectful.
    ///
    /// # Errors
    /// Propagates receiver/key lowering, element-store, sequencing, and C-type/family errors;
    /// key read-form mismatches reject. Key absence is a runtime trap, not an emission error.
    pub(crate) fn map_read(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        k: Elem,
        v: Elem,
    ) -> Result<Operand, CodegenError> {
        let map = self.expr(base)?;
        let key = self.element(index, k)?;
        let mut operands = [map, key];
        let prelude = self.sequence(&mut operands)?;
        let [map, key] = operands;
        self.need_class(Ty::Map(k, v));
        self.support.need(Helper::List(v, ListOp::New));
        let suffix = self.map_suffix(k, v)?;
        let slot = format!("faber_v{}", self.temps);
        self.temps += 1;
        let c_type = self.elem_c_type(v)?;
        let call = format!(
            "faber_map_{suffix}_get({}, {}, &{slot})",
            map.text, key.text
        );
        let text = format!(
            "(__extension__ ({{ {c_type} {slot} = 0; if (!{call}) {{ {trap}; }} {slot}; }}))",
            trap = crate::trap::c_trap_lit(
                "tabula missing key",
                radix_runtime_contract::trap::TrapKind::ProgramLogic,
            ),
        );
        Ok(Operand::new(wrap(&prelude, &text), Value::from(v.ty())).with_effect(true))
    }

    /// Emit indexed map insertion or replacement as a semicolon-terminated statement.
    /// The caller supplies the base's map classes; key and value use `element` checks. Records
    /// allocation support because insertion may grow storage. Unlike `map_method`'s put path,
    /// this emits all three operands directly as C arguments without a sequencing prelude or
    /// rejecting multiple effects; it does not establish their source evaluation order. Duplicate
    /// keys replace values without changing the map's length.
    ///
    /// # Errors
    /// Propagates receiver/key/value lowering, element-store, and helper-spelling errors.
    pub(crate) fn map_write(
        &mut self,
        base: &HirExpression,
        index: &HirExpression,
        value: &HirExpression,
        k: Elem,
        v: Elem,
    ) -> Result<String, CodegenError> {
        let map = self.expr(base)?;
        let key = self.element(index, k)?;
        let value = self.element(value, v)?;
        self.support.need(Helper::List(k, ListOp::New));
        self.support.need(Helper::List(v, ListOp::New));
        Ok(format!(
            "faber_map_{}_put(faber_a, {}, {}, {});",
            self.map_suffix(k, v)?,
            map.text,
            key.text,
            value.text
        ))
    }

    /// Dispatch map length, emptiness, insertion, lookup, membership, and deletion intrinsics.
    /// Requires a resolved map receiver and catalog entry for the method symbol/arity.
    /// Length/emptiness carry receiver effects; helper-call paths sequence receiver and arguments
    /// and mark results effectful. Put returns void, get an optional value, and has/delete truth;
    /// deleting an absent key returns false rather than trapping. Delete changes shared map
    /// storage but needs no arena argument: compaction repairs the index without allocating.
    ///
    /// # Errors
    /// Rejects missing types, catalog misses, non-map receivers, named/spread/marked arguments,
    /// unsupported operations, bad arity, and class mismatches. Operand/spelling errors propagate.
    pub(crate) fn map_method(
        &mut self,
        receiver: &HirExpression,
        method: Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "method call on a value without a resolved type",
            ));
        };
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, &name, args.len())
        else {
            return Err(unsupported("method call"));
        };
        let map = self.expr(receiver)?;
        let Value::Map(k, v) = map.value else {
            return Err(unsupported("method call on a value that is not a map"));
        };
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(unsupported("named, spread, or marked argument"));
        }
        let suffix = self.map_suffix(k, v)?;
        match entry.mir_kind {
            IntrinsicMirKind::Collection(MirCollectionOp::Length) => {
                let text = format!("({})->keys->len", map.text);
                let narrow = (!map.effect).then(|| crate::expr::Narrow::leaf(&text));
                let mut operand = Operand::new(text, Value::Int).with_effect(map.effect);
                operand.narrow = narrow;
                Ok(operand)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::IsEmpty) => Ok(Operand::new(
                format!("(({})->keys->len == 0)", map.text),
                Value::Truth,
            )
            .with_effect(map.effect)),
            IntrinsicMirKind::Collection(MirCollectionOp::Put) => {
                let [key, value] = args else {
                    return Err(unsupported("map put without a key and a value"));
                };
                let key = self.element(&key.expr, k)?;
                let value = self.element(&value.expr, v)?;
                let mut operands = [map, key, value];
                let prelude = self.sequence(&mut operands)?;
                let [map, key, value] = operands;
                self.need_class(Ty::Map(k, v));
                let call = format!(
                    "faber_map_{suffix}_put(faber_a, {}, {}, {})",
                    map.text, key.text, value.text
                );
                Ok(Operand::new(wrap(&prelude, &call), Value::Void).with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Index) => {
                // The failable read faults the channel with the at-report
                // payload instead of trapping, exactly as the runner reports.
                if entry.failable && entry.faber_name == "apud" {
                    return self.map_at_read(map, k, v, args);
                }
                self.map_get(map, k, v, args)
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Contains) => {
                let [key] = args else {
                    return Err(unsupported("map has without one key"));
                };
                let key = self.element(&key.expr, k)?;
                let mut operands = [map, key];
                let prelude = self.sequence(&mut operands)?;
                let [map, key] = operands;
                let call = format!("(faber_map_{suffix}_has({}, {}))", map.text, key.text);
                Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(true))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Delete) => {
                let [key] = args else {
                    return Err(unsupported("map delete without one key"));
                };
                let key = self.element(&key.expr, k)?;
                let mut operands = [map, key];
                let prelude = self.sequence(&mut operands)?;
                let [map, key] = operands;
                let call = format!("(faber_map_{suffix}_delete({}, {}))", map.text, key.text);
                Ok(Operand::new(wrap(&prelude, &call), Value::Truth).with_effect(true))
            }
            _ => Err(unsupported("map method outside the subset")),
        }
    }

    /// Emit one-key lookup as an optional map value, with none for an absent key.
    /// Requires exactly one key and a value class with an optional form. Checks the key class,
    /// sequences the receiver and key, registers map support, and wraps the runtime out parameter
    /// with `optional_call`. Integer payload zero is distinct from absence through a presence flag;
    /// text payloads use null for absence. No missing-key trap is generated. Arity, class, or
    /// representation failures return `CodegenError`.
    fn map_get(
        &mut self,
        map: Operand,
        k: Elem,
        v: Elem,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [arg] = args else {
            return Err(unsupported("map get without one key"));
        };
        let key = self.element(&arg.expr, k)?;
        let mut operands = [map, key];
        let prelude = self.sequence(&mut operands)?;
        let [map, key] = operands;
        let inner = Inner::from_ty(v.ty())
            .ok_or_else(|| unsupported("map value without an optional form"))?;
        self.need_class(Ty::Map(k, v));
        self.support.need(Helper::List(v, ListOp::New));
        let slot = format!("faber_o{}", self.temps);
        let call = format!(
            "faber_map_{}_get({}, {}, &{slot})",
            self.map_suffix(k, v)?,
            map.text,
            key.text
        );
        let operand = self.optional_call(v, inner, &slot, &call)?;
        Ok(Operand::new(wrap(&prelude, &operand.text), operand.value).with_effect(true))
    }

    /// Emit key membership, negating the result when `negated` is true.
    /// `map_is_left` identifies which lowered operand is the map; the caller supplies its map
    /// classes. Operands are arranged map-first before `sequence`, irrespective of their source
    /// side, and the result carries their effect flags. Absence is false (true when negated),
    /// never a missing-key trap.
    ///
    /// # Errors
    /// Rejects a key read-form mismatch; propagates sequencing or helper-spelling errors.
    pub(crate) fn map_membership(
        &mut self,
        negated: bool,
        k: Elem,
        v: Elem,
        map_is_left: bool,
        l: Operand,
        r: Operand,
    ) -> Result<Operand, CodegenError> {
        let (map, key) = if map_is_left { (l, r) } else { (r, l) };
        if key.value != Value::from(k.ty()) {
            return Err(unsupported("map membership with a key of another class"));
        }
        let effect = map.effect || key.effect;
        let mut operands = [map, key];
        let prelude = self.sequence(&mut operands)?;
        let [map, key] = operands;
        self.need_class(Ty::Map(k, v));
        let call = format!(
            "(faber_map_{}_has({}, {}))",
            self.map_suffix(k, v)?,
            map.text,
            key.text
        );
        let text = if negated { format!("(!{call})") } else { call };
        Ok(Operand::new(wrap(&prelude, &text), Value::Truth).with_effect(effect))
    }
}

/// Probe an optional expression type for a supported map key/value pair.
/// `ty` must belong to `types`. `None` covers a missing type, a non-map class, or a classification
/// error: this dispatch probe deliberately suppresses diagnostics, so it is not validation.
/// Out-of-range IDs still panic in type-table lookup; `.ok()` only suppresses returned errors.
pub(crate) fn map_class(
    types: &radix_types::TypeTable,
    ty: Option<radix_types::TypeId>,
) -> Option<(Elem, Elem)> {
    match classify(types, ty?).ok()? {
        Ty::Map(k, v) => Some((k, v)),
        _ => None,
    }
}
