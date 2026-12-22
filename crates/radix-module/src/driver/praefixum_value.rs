//! Decode the runtime cell a `praefixum` evaluation returns into a MIR value.
//!
//! The Cranelift value shim hands back one tagged runtime cell (an `i64` tag, then the payload
//! bits). The runtime is self-describing for scalars, text, lists, tuples, maps and records, but a
//! record names its fields by text and carries no definition identity, so decoding is directed by
//! the function's declared MIR result type: it supplies struct definitions, field symbols and
//! element types, and the cell's tag decides integer carrier, float width and optional presence.
//! The result uses the validated program's symbols and definition identities, ready for
//! `praefixum_literal`.
//!
//! Anything without a literal form (closures, instants, decimals, tensors, enums, unions,
//! generic structs, handles) returns a reason naming the type, so the site is refused by name
//! rather than reconstructed wrongly. Decoding reads arena memory: call it only while the run's
//! root arena is alive, with a cell the shim just produced. It performs no I/O.

use crate::mir::{MirType, ValidatedMir};
use handroll::FxHashMap;
use radix_lexer::Symbol;
use radix_mir_clif::abi;
use radix_mir_values::{MapKey, Text, Value};
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

/// Decode the cell `(tag, bits)` of declared result type `ty`.
///
/// # Safety (of the cell)
///
/// The caller passes a cell produced by the value shim of an image whose root arena is still
/// alive; handle payloads are dereferenced.
///
/// # Errors
///
/// Returns the reason (a type with no literal form, a tag the type does not take, or a field the
/// definition lacks) for the site's unsupported-shape detail.
pub(super) fn decode(
    validated: &ValidatedMir<'_>,
    ty: MirType,
    tag: i64,
    bits: i64,
    host: &crate::ClifHostOps,
) -> Result<Value, String> {
    let reader = Reader { validated, table: validated.validation().types.as_table(), host };
    reader.cell(ty.semantic_id(), tag, bits)
}

/// Borrowed decoding context: the validated program and its type arena.
struct Reader<'a, 'v> {
    validated: &'a ValidatedMir<'v>,
    table: &'a TypeTable,
    host: &'a crate::ClifHostOps,
}

impl Reader<'_, '_> {
    /// Peel aliases and references; neither changes the runtime cell.
    fn resolve(&self, mut ty: TypeId) -> TypeId {
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.table.get(ty) {
            ty = *inner;
        }
        ty
    }

    fn unsupported(&self, ty: TypeId, tag: i64) -> String {
        format!(
            "result type {:?} (runtime cell tag {tag}) has no literal form on the JIT route",
            self.table.get(ty)
        )
    }

    /// Decode one cell at the declared type `ty`.
    fn cell(&self, ty: TypeId, tag: i64, bits: i64) -> Result<Value, String> {
        let ty = self.resolve(ty);
        if tag == abi::TAG_OPT {
            // SAFETY: an optional cell's payload is null or a live present-box handle.
            let present = unsafe { (self.host.optional_cell)(bits as *const std::ffi::c_void) };
            let Some((inner_tag, inner_bits)) = present else {
                return Ok(Value::Nil);
            };
            let inner = match self.table.get(ty) {
                Type::Option(inner) => *inner,
                _ => ty,
            };
            return self.cell(inner, i64::from(inner_tag), inner_bits);
        }
        match (self.table.get(ty), tag) {
            (
                Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _),
                abi::TAG_INT,
            ) => Ok(Value::Int(bits)),
            (
                Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _),
                abi::TAG_U64,
            ) => Ok(Value::UInt(u64::from_ne_bytes(bits.to_ne_bytes()))),
            (
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(..)
                | Type::RangedFloat { .. },
                abi::TAG_FLOAT | abi::TAG_FLOAT32,
            ) => Ok(Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))),
            (Type::Primitive(Primitive::Bool), abi::TAG_BOOL) => Ok(Value::Bool(bits != 0)),
            (Type::Primitive(Primitive::String), abi::TAG_TEXT) => {
                // SAFETY: a text cell's payload is a live text handle.
                Ok(Value::Str(Text::new(unsafe {
                    (self.host.text_string)(bits as *const std::ffi::c_void)
                })))
            }
            (Type::Array(element), abi::TAG_LIST) => {
                let element = *element;
                // SAFETY: a list cell's payload is a live list handle.
                let cells = unsafe { (self.host.list_cells)(bits as *const std::ffi::c_void) };
                let values = cells
                    .into_iter()
                    .map(|(tag, bits)| self.cell(element, i64::from(tag), bits))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Array(Rc::new(RefCell::new(values))))
            }
            (Type::Tuple(parts), abi::TAG_TUPLE) => {
                let parts = parts.clone();
                // SAFETY: a tuple cell's payload is a live list handle.
                let cells = unsafe { (self.host.list_cells)(bits as *const std::ffi::c_void) };
                if cells.len() != parts.len() {
                    return Err(self.unsupported(ty, tag));
                }
                let values = cells
                    .into_iter()
                    .zip(parts)
                    .map(|((tag, bits), part)| self.cell(part, i64::from(tag), bits))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Tuple(values))
            }
            (Type::Map(key_ty, value_ty), abi::TAG_MAP) => {
                let (key_ty, value_ty) = (*key_ty, *value_ty);
                // SAFETY: a map cell's payload is a live map handle.
                let entries = unsafe { (self.host.map_cells)(bits as *const std::ffi::c_void) };
                let mut map: FxHashMap<MapKey, Value> = FxHashMap::default();
                for (key_tag, key_bits, value_tag, value_bits) in entries {
                    let key = self.cell(key_ty, i64::from(key_tag), key_bits)?;
                    let key = key
                        .to_key(radix_lexer::Span::default())
                        .map_err(|error| error.message.clone())?;
                    map.insert(key, self.cell(value_ty, i64::from(value_tag), value_bits)?);
                }
                Ok(Value::Map(Rc::new(RefCell::new(map))))
            }
            (Type::Struct(def), abi::TAG_STRUCT) => {
                let def = *def;
                let context = self.validated.validation();
                let (Some(declared), Some(interner)) =
                    (context.struct_fields.get(&def), context.interner.as_interner())
                else {
                    return Err(self.unsupported(ty, tag));
                };
                // SAFETY: a struct cell's payload is a live record handle.
                let cells = unsafe { (self.host.record_cells)(bits as *const std::ffi::c_void) };
                let mut fields: FxHashMap<Symbol, Value> = FxHashMap::default();
                for (name, field_tag, field_bits) in cells {
                    let Some((symbol, field_ty)) = declared
                        .iter()
                        .find(|(symbol, _)| interner.resolve(**symbol) == name)
                    else {
                        return Err(format!("struct field {name} is not declared"));
                    };
                    fields.insert(*symbol, self.cell(field_ty.semantic_id(), i64::from(field_tag), field_bits)?);
                }
                Ok(Value::Struct(def, Rc::new(RefCell::new(fields))))
            }
            _ => Err(self.unsupported(ty, tag)),
        }
    }
}

/// Marker byte of a wire message carrying an encoded value.
pub(super) const WIRE_VALUE: u8 = 0;
/// Marker byte of a wire message carrying the decoder's refusal text.
pub(super) const WIRE_REFUSED: u8 = 1;

/// Encode `value` for the pipe from the isolated evaluation child. Only the shapes `decode`
/// produces are representable.
///
/// # Errors
///
/// Returns a description of a value without a wire form: a shape `decode` never produces, or a
/// collection whose length does not fit the wire's `u32` prefix.
pub(super) fn encode(value: &Value, out: &mut Vec<u8>) -> Result<(), String> {
    fn length(out: &mut Vec<u8>, len: usize) -> Result<(), String> {
        let len = u32::try_from(len).map_err(|_| format!("wire length {len} does not fit the wire format"))?;
        out.extend_from_slice(&len.to_le_bytes());
        Ok(())
    }
    match value {
        Value::Nil => out.push(0),
        Value::Int(v) => {
            out.push(1);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Value::UInt(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Value::Float(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Value::Bool(v) => {
            out.push(4);
            out.push(u8::from(*v));
        }
        Value::Str(text) => {
            out.push(5);
            length(out, text.as_str().len())?;
            out.extend_from_slice(text.as_str().as_bytes());
        }
        Value::Array(cells) => {
            out.push(6);
            let cells = cells.borrow();
            length(out, cells.len())?;
            for cell in cells.as_slice() {
                encode(cell, out)?;
            }
        }
        Value::Tuple(cells) => {
            out.push(7);
            length(out, cells.len())?;
            for cell in cells.as_slice() {
                encode(cell, out)?;
            }
        }
        Value::Map(entries) => {
            out.push(8);
            let entries = entries.borrow();
            length(out, entries.len())?;
            let entries: &FxHashMap<MapKey, Value> = &entries;
            for (key, value) in entries {
                encode(&key.to_value(), out)?;
                encode(value, out)?;
            }
        }
        Value::Struct(def, fields) => {
            out.push(9);
            out.extend_from_slice(&def.0.to_le_bytes());
            let fields = fields.borrow();
            length(out, fields.len())?;
            let fields: &FxHashMap<Symbol, Value> = &fields;
            for (symbol, value) in fields {
                out.extend_from_slice(&symbol.0.to_le_bytes());
                encode(value, out)?;
            }
        }
        other => return Err(format!("no wire form for {other:?}")),
    }
    Ok(())
}

/// Decode a value written by [`encode`].
///
/// # Errors
///
/// Returns a description of a truncated or unknown message.
pub(super) fn decode_wire(bytes: &[u8]) -> Result<Value, String> {
    let mut cursor = bytes;
    let value = read_wire(&mut cursor)?;
    if cursor.is_empty() {
        Ok(value)
    } else {
        Err("trailing bytes in the evaluation result".to_owned())
    }
}

fn take<'a>(cursor: &mut &'a [u8], count: usize) -> Result<&'a [u8], String> {
    if cursor.len() < count {
        return Err("truncated evaluation result".to_owned());
    }
    let (head, tail) = cursor.split_at(count);
    *cursor = tail;
    Ok(head)
}

fn take_array<const N: usize>(cursor: &mut &[u8]) -> Result<[u8; N], String> {
    let Some((head, tail)) = cursor.split_first_chunk::<N>() else {
        return Err("truncated evaluation result".to_owned());
    };
    *cursor = tail;
    Ok(*head)
}

fn take_u32(cursor: &mut &[u8]) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take_array(cursor)?))
}

fn take_u64(cursor: &mut &[u8]) -> Result<u64, String> {
    Ok(u64::from_le_bytes(take_array(cursor)?))
}

fn read_wire(cursor: &mut &[u8]) -> Result<Value, String> {
    let tag = take(cursor, 1)?[0];
    Ok(match tag {
        0 => Value::Nil,
        1 => Value::Int(i64::from_le_bytes(take_array(cursor)?)),
        2 => Value::UInt(take_u64(cursor)?),
        3 => Value::Float(f64::from_bits(take_u64(cursor)?)),
        4 => Value::Bool(take(cursor, 1)?[0] != 0),
        5 => {
            let len = take_u32(cursor)? as usize;
            let text = String::from_utf8(take(cursor, len)?.to_vec()).map_err(|error| error.to_string())?;
            Value::Str(Text::new(text))
        }
        6 | 7 => {
            let len = take_u32(cursor)? as usize;
            let cells = (0..len)
                .map(|_| read_wire(cursor))
                .collect::<Result<Vec<_>, _>>()?;
            if tag == 6 {
                Value::Array(Rc::new(RefCell::new(cells)))
            } else {
                Value::Tuple(cells)
            }
        }
        8 => {
            let len = take_u32(cursor)? as usize;
            let mut map: FxHashMap<MapKey, Value> = FxHashMap::default();
            for _ in 0..len {
                let key = read_wire(cursor)?
                    .to_key(radix_lexer::Span::default())
                    .map_err(|error| error.message.clone())?;
                map.insert(key, read_wire(cursor)?);
            }
            Value::Map(Rc::new(RefCell::new(map)))
        }
        9 => {
            let def = radix_types::DefId(take_u32(cursor)?);
            let len = take_u32(cursor)? as usize;
            let mut fields: FxHashMap<Symbol, Value> = FxHashMap::default();
            for _ in 0..len {
                let symbol = Symbol(take_u32(cursor)?);
                fields.insert(symbol, read_wire(cursor)?);
            }
            Value::Struct(def, Rc::new(RefCell::new(fields)))
        }
        other => return Err(format!("unknown evaluation result tag {other}")),
    })
}
