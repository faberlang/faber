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
pub(super) fn decode(validated: &ValidatedMir<'_>, ty: MirType, tag: i64, bits: i64) -> Result<Value, String> {
    let reader = Reader { validated, table: validated.validation().types.as_table() };
    reader.cell(ty.semantic_id(), tag, bits)
}

/// Borrowed decoding context: the validated program and its type arena.
struct Reader<'a, 'v> {
    validated: &'a ValidatedMir<'v>,
    table: &'a TypeTable,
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
            let present = unsafe { faber_rt_clif::optional_cell(bits as *const faber_rt_clif::Present) };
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
            (Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _), abi::TAG_INT) => {
                Ok(Value::Int(bits))
            }
            (Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _), abi::TAG_U64) => {
                Ok(Value::UInt(u64::from_ne_bytes(bits.to_ne_bytes())))
            }
            (
                Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _),
                abi::TAG_FLOAT | abi::TAG_FLOAT32,
            ) => Ok(Value::Float(f64::from_bits(u64::from_ne_bytes(bits.to_ne_bytes())))),
            (Type::Primitive(Primitive::Bivalens), abi::TAG_BOOL) => Ok(Value::Bool(bits != 0)),
            (Type::Primitive(Primitive::Textus), abi::TAG_TEXT) => {
                // SAFETY: a text cell's payload is a live text handle.
                Ok(Value::Str(Text::new(unsafe { faber_rt_clif::text_string(bits as *const u8) })))
            }
            (Type::Array(element), abi::TAG_LIST) => {
                let element = *element;
                // SAFETY: a list cell's payload is a live list handle.
                let cells = unsafe { faber_rt_clif::list_cells(bits as *const faber_rt_clif::List) };
                let values = cells
                    .into_iter()
                    .map(|(tag, bits)| self.cell(element, i64::from(tag), bits))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Array(Rc::new(RefCell::new(values))))
            }
            (Type::Tuple(parts), abi::TAG_TUPLE) => {
                let parts = parts.clone();
                // SAFETY: a tuple cell's payload is a live list handle.
                let cells = unsafe { faber_rt_clif::list_cells(bits as *const faber_rt_clif::List) };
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
                let entries = unsafe { faber_rt_clif::map_cells(bits as *const faber_rt_clif::Map) };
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
                let cells = unsafe { faber_rt_clif::record_cells(bits as *const faber_rt_clif::Record) };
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
