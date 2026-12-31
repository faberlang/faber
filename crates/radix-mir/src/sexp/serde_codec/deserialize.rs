use super::{CodecError, KeyFingerprint, KeyTracking, wire_variant};
use radix_sexp::sexp::Sexp;
use serde::de::{self, EnumAccess, IntoDeserializer, MapAccess, SeqAccess, VariantAccess, Visitor};

#[derive(Clone, Copy)]
pub(super) struct ReferenceBounds {
    pub(super) type_count: usize,
    pub(super) index_count: usize,
    pub(super) layout_count: usize,
    pub(super) symbol_count: Option<usize>,
}

pub(super) struct Deserializer {
    pub(super) value: Sexp,
    pub(super) root_struct: Option<std::rc::Rc<std::cell::Cell<u8>>>,
    pub(super) bounds: Option<ReferenceBounds>,
    pub(super) dynamic_integer: Option<std::rc::Rc<KeyTracking>>,
    // Child-index path of this node from the key root whose integers are tracked.
    pub(super) path: Vec<usize>,
}

fn child_path(path: &[usize], index: usize, tracked: bool) -> Vec<usize> {
    if !tracked {
        return Vec::new();
    }
    let mut next = Vec::with_capacity(path.len() + 1);
    next.extend_from_slice(path);
    next.push(index);
    next
}

fn expected(kind: &str) -> CodecError {
    CodecError {
        message: format!("expected {kind}"),
    }
}

fn int_value(value: &Sexp) -> Result<i128, CodecError> {
    match value {
        Sexp::Int(value) => Ok(*value),
        Sexp::Uint(value) => Ok(i128::from(*value)),
        _ => Err(expected("integer")),
    }
}

fn uint_value(value: &Sexp) -> Result<u64, CodecError> {
    match value {
        Sexp::Uint(value) => Ok(*value),
        Sexp::Int(value) => u64::try_from(*value).map_err(|_| expected("unsigned integer")),
        _ => Err(expected("unsigned integer")),
    }
}

fn float_value(value: &Sexp) -> Result<f64, CodecError> {
    match value {
        Sexp::Float(value) => Ok(*value),
        Sexp::List(items) => match items.as_slice() {
            [Sexp::Symbol(tag), bits] if tag == "f64-bits" => Ok(f64::from_bits(uint_value(bits)?)),
            _ => Err(expected("f64-bits node")),
        },
        _ => Err(expected("f64-bits node")),
    }
}

fn list(value: Sexp) -> Result<Vec<Sexp>, CodecError> {
    match value {
        Sexp::List(items) => Ok(items),
        _ => Err(expected("list")),
    }
}

impl<'de> de::Deserializer<'de> for Deserializer {
    type Error = CodecError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if let Some(dynamic) = &self.dynamic_integer {
            if matches!(&self.value, Sexp::Int(_) | Sexp::Uint(_)) {
                dynamic.record_dynamic_integer(&self.path);
            }
        }
        match self.value {
            Sexp::Bool(value) => visitor.visit_bool(value),
            Sexp::Int(value) => match i64::try_from(value) {
                Ok(v) => visitor.visit_i64(v),
                Err(_) => visitor.visit_i128(value),
            },
            Sexp::Uint(value) => visitor.visit_u64(value),
            Sexp::Float(value) => visitor.visit_f64(value),
            Sexp::Str(value) => visitor.visit_string(value),
            Sexp::Symbol(value) => visitor.visit_string(value),
            Sexp::Nil => visitor.visit_unit(),
            Sexp::ShortBool(value) => visitor.visit_bool(value),
            Sexp::List(items) => visitor.visit_seq(SeqDeserializer {
                bounds: self.bounds,
                dynamic_integer: self.dynamic_integer.clone(),
                path: self.path,
                next_index: 0,
                items: items.into_iter(),
            }),
        }
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Bool(value) => visitor.visit_bool(value),
            _ => Err(expected("boolean")),
        }
    }

    fn deserialize_i8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i8(i8::try_from(int_value(&self.value)?).map_err(|_| expected("i8"))?)
    }

    fn deserialize_i16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i16(i16::try_from(int_value(&self.value)?).map_err(|_| expected("i16"))?)
    }

    fn deserialize_i32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i32(i32::try_from(int_value(&self.value)?).map_err(|_| expected("i32"))?)
    }

    fn deserialize_i64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i64(i64::try_from(int_value(&self.value)?).map_err(|_| expected("i64"))?)
    }

    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_i128(int_value(&self.value)?)
    }

    fn deserialize_u8<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u8(u8::try_from(uint_value(&self.value)?).map_err(|_| expected("u8"))?)
    }

    fn deserialize_u16<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u16(u16::try_from(uint_value(&self.value)?).map_err(|_| expected("u16"))?)
    }

    fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u32(u32::try_from(uint_value(&self.value)?).map_err(|_| expected("u32"))?)
    }

    fn deserialize_u64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u64(uint_value(&self.value)?)
    }

    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_u128(u128::from(uint_value(&self.value)?))
    }

    fn deserialize_f32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if let Some(root) = &self.root_struct {
            root.set(6);
        }
        let value = float_value(&self.value)? as f32;
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_atom(
                &self.path,
                KeyFingerprint::Float(u64::from(value.to_bits())),
            );
        }
        visitor.visit_f32(value)
    }

    fn deserialize_f64<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if let Some(root) = &self.root_struct {
            root.set(7);
        }
        let value = float_value(&self.value)?;
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_atom(&self.path, KeyFingerprint::Float(value.to_bits()));
        }
        visitor.visit_f64(value)
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Str(value) => {
                let mut chars = value.chars();
                match (chars.next(), chars.next()) {
                    (Some(value), None) => visitor.visit_char(value),
                    _ => Err(expected("one-character string")),
                }
            }
            _ => Err(expected("string")),
        }
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_string(visitor)
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Str(value) => visitor.visit_string(value),
            _ => Err(expected("string")),
        }
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::List(items) => match items.split_first() {
                Some((Sexp::Symbol(tag), bytes)) if tag == "bytes" => {
                    let mut out = Vec::with_capacity(bytes.len());
                    for byte in bytes {
                        out.push(u8::try_from(uint_value(byte)?).map_err(|_| expected("byte"))?);
                    }
                    visitor.visit_byte_buf(out)
                }
                _ => Err(expected("bytes node")),
            },
            _ => Err(expected("bytes node")),
        }
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Nil => visitor.visit_none(),
            value => visitor.visit_some(Deserializer {
                root_struct: self.root_struct,
                value,
                bounds: self.bounds,
                dynamic_integer: self.dynamic_integer.clone(),
                path: self.path,
            }),
        }
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Nil => visitor.visit_unit(),
            _ => Err(expected("nil")),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if let Some(root_struct) = &self.root_struct {
            root_struct.set(3);
        }
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_atom(&self.path, KeyFingerprint::UnitStruct);
        }
        match self.value {
            Sexp::Nil => visitor.visit_unit(),
            Sexp::List(items) if items.len() == 1 => visitor.visit_unit(),
            _ => Err(expected("unit struct node")),
        }
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if let Some(bounds) = self.bounds {
            let limit = match name {
                "TypeId" => Some(("type", bounds.type_count)),
                "IndexId" => Some(("index", bounds.index_count)),
                "MirLayoutId" => Some(("layout", bounds.layout_count)),
                "Symbol" => bounds.symbol_count.map(|count| ("symbol", count)),
                _ => None,
            };
            if let Some((kind, count)) = limit {
                let id = uint_value(&self.value)?;
                if id >= count as u64 {
                    return Err(CodecError {
                        message: format!("{kind} ID {id} out of range ({kind} count {count})"),
                    });
                }
            }
        }
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_seq(SeqDeserializer {
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            path: self.path,
            next_index: 0,
            items: list(self.value)?.into_iter(),
        })
    }

    fn deserialize_tuple<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_map(&self.path);
        }
        if let Some(root_struct) = &self.root_struct {
            root_struct.set(5);
        }
        visitor.visit_map(MapDeserializer {
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            reject_duplicate_keys: true,
            seen_keys: std::collections::HashSet::new(),
            path: self.path,
            next_index: 0,
            value_path: Vec::new(),
            entries: list(self.value)?
                .into_iter()
                .map(|entry| match entry {
                    Sexp::List(parts) => match parts.as_slice() {
                        [key, value] => Ok((key.clone(), value.clone())),
                        _ => Err(expected("key value pair")),
                    },
                    _ => Err(expected("key value pair")),
                })
                .collect::<Result<Vec<_>, _>>()?
                .into_iter(),
            value: None,
        })
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if let Some(root_struct) = &self.root_struct {
            root_struct.set(1);
        }
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_struct(&self.path);
        }
        let entries = list(self.value)?
            .into_iter()
            .map(|field| match field {
                Sexp::List(parts) => match parts.split_first() {
                    Some((Sexp::Symbol(name), [value])) => {
                        if !fields.contains(&name.as_str()) {
                            return Err(CodecError {
                                message: format!("unknown field {name}"),
                            });
                        }
                        Ok((Sexp::Symbol(name.clone()), value.clone()))
                    }
                    _ => Err(expected("named field")),
                },
                _ => Err(expected("named field")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        visitor.visit_map(MapDeserializer {
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            reject_duplicate_keys: false,
            seen_keys: std::collections::HashSet::new(),
            path: self.path,
            next_index: 0,
            value_path: Vec::new(),
            entries: entries.into_iter(),
            value: None,
        })
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        let tracked = self.dynamic_integer.is_some();
        match self.value {
            Sexp::Symbol(variant) => visitor.visit_enum(EnumDeserializer {
                root_struct: self.root_struct,
                bounds: self.bounds,
                dynamic_integer: self.dynamic_integer.clone(),
                enum_path: self.path.clone(),
                path: self.path,
                variant: decode_variant(name, variants, variant)?,
                content: Sexp::Nil,
            }),
            Sexp::List(mut items) if !items.is_empty() => {
                let Sexp::Symbol(variant) = items.remove(0) else {
                    return Err(expected("enum variant symbol"));
                };
                let content = match items.as_slice() {
                    [content] => content.clone(),
                    _ => return Err(expected("one enum variant payload")),
                };
                visitor.visit_enum(EnumDeserializer {
                    root_struct: self.root_struct,
                    variant: decode_variant(name, variants, variant)?,
                    content,
                    bounds: self.bounds,
                    dynamic_integer: self.dynamic_integer.clone(),
                    enum_path: self.path.clone(),
                    path: child_path(&self.path, 1, tracked),
                })
            }
            _ => Err(expected("enum variant")),
        }
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        match self.value {
            Sexp::Symbol(value) | Sexp::Str(value) => visitor.visit_string(value),
            _ => Err(expected("identifier")),
        }
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_unit()
    }
}

struct SeqDeserializer {
    bounds: Option<ReferenceBounds>,
    dynamic_integer: Option<std::rc::Rc<KeyTracking>>,
    path: Vec<usize>,
    next_index: usize,
    items: std::vec::IntoIter<Sexp>,
}

impl<'de> SeqAccess<'de> for SeqDeserializer {
    type Error = CodecError;

    fn next_element_seed<T: de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        let index = self.next_index;
        self.next_index += 1;
        let tracked = self.dynamic_integer.is_some();
        self.items
            .next()
            .map(|value| {
                seed.deserialize(Deserializer {
                    root_struct: None,
                    value,
                    bounds: self.bounds,
                    dynamic_integer: self.dynamic_integer.clone(),
                    path: child_path(&self.path, index, tracked),
                })
            })
            .transpose()
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.items.len())
    }
}

struct MapDeserializer {
    bounds: Option<ReferenceBounds>,
    dynamic_integer: Option<std::rc::Rc<KeyTracking>>,
    reject_duplicate_keys: bool,
    seen_keys: std::collections::HashSet<KeyFingerprint>,
    path: Vec<usize>,
    next_index: usize,
    value_path: Vec<usize>,
    entries: std::vec::IntoIter<(Sexp, Sexp)>,
    value: Option<Sexp>,
}

impl<'de> MapAccess<'de> for MapDeserializer {
    type Error = CodecError;

    fn next_key_seed<K: de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Self::Error> {
        match self.entries.next() {
            Some((key, value)) => {
                let tracked = self.dynamic_integer.is_some();
                let entry = child_path(&self.path, self.next_index, tracked);
                self.next_index += 1;
                let key_path = child_path(&entry, 0, tracked);
                self.value_path = child_path(&entry, 1, tracked);
                if !self.reject_duplicate_keys {
                    self.value = Some(value);
                    return seed
                        .deserialize(Deserializer {
                            root_struct: None,
                            value: key,
                            bounds: self.bounds,
                            dynamic_integer: self.dynamic_integer.clone(),
                            path: key_path,
                        })
                        .map(Some);
                }
                // `deserialize_any` can distinguish signed and unsigned atoms, unlike
                // typed integer deserializers. Preserve that distinction for the atoms
                // themselves, so a typed integer in the same key still folds its spellings.
                let (dynamic, prefix) = match &self.dynamic_integer {
                    Some(dynamic) => (dynamic.clone(), key_path),
                    None => (std::rc::Rc::new(KeyTracking::default()), Vec::new()),
                };
                let root_struct = std::rc::Rc::new(std::cell::Cell::new(0));
                let decoded = seed.deserialize(Deserializer {
                    root_struct: Some(root_struct.clone()),
                    value: key.clone(),
                    bounds: self.bounds,
                    dynamic_integer: Some(dynamic.clone()),
                    path: prefix.clone(),
                })?;
                if !self.seen_keys.insert(match root_struct.get() {
                    3 => KeyFingerprint::UnitStruct,
                    6 => KeyFingerprint::Float(u64::from((float_value(&key)? as f32).to_bits())),
                    7 => KeyFingerprint::Float(float_value(&key)?.to_bits()),
                    5 => KeyFingerprint::map_key(&key, &dynamic, &prefix),
                    4 => match &key {
                        Sexp::List(items) => KeyFingerprint::new(
                            &items[0],
                            Some(&dynamic),
                            &child_path(&prefix, 0, true),
                            true,
                        ),
                        _ => KeyFingerprint::new(&key, Some(&dynamic), &prefix, true),
                    },
                    1 | 2 => {
                        KeyFingerprint::struct_key(&key, &dynamic, &prefix, root_struct.get() == 2)
                    }
                    _ => KeyFingerprint::new(&key, Some(&dynamic), &prefix, true),
                }) {
                    return Err(CodecError {
                        message: "duplicate map key".into(),
                    });
                }
                self.value = Some(value);
                Ok(Some(decoded))
            }
            None => Ok(None),
        }
    }

    fn next_value_seed<V: de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, Self::Error> {
        let value = self.value.take().ok_or_else(|| CodecError {
            message: "map value without a key".into(),
        })?;
        seed.deserialize(Deserializer {
            root_struct: None,
            value,
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            path: std::mem::take(&mut self.value_path),
        })
    }

    fn size_hint(&self) -> Option<usize> {
        Some(self.entries.len())
    }
}

fn decode_variant(name: &str, variants: &[&str], variant: String) -> Result<String, CodecError> {
    for (index, &original) in variants.iter().enumerate() {
        let wire = wire_variant(name, index as u32, original);
        if variant == wire {
            return Ok(original.to_owned());
        }
    }
    Err(CodecError {
        message: format!("unknown or non-canonical variant {variant}"),
    })
}

struct EnumDeserializer {
    enum_path: Vec<usize>,
    root_struct: Option<std::rc::Rc<std::cell::Cell<u8>>>,
    bounds: Option<ReferenceBounds>,
    dynamic_integer: Option<std::rc::Rc<KeyTracking>>,
    path: Vec<usize>,
    variant: String,
    content: Sexp,
}

impl<'de> EnumAccess<'de> for EnumDeserializer {
    type Error = CodecError;
    type Variant = VariantDeserializer;

    fn variant_seed<V: de::DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), Self::Error> {
        let variant = seed.deserialize(self.variant.into_deserializer())?;
        Ok((
            variant,
            VariantDeserializer {
                enum_path: self.enum_path,
                root_struct: self.root_struct,
                bounds: self.bounds,
                dynamic_integer: self.dynamic_integer.clone(),
                path: self.path,
                content: self.content,
            },
        ))
    }
}

struct VariantDeserializer {
    enum_path: Vec<usize>,
    root_struct: Option<std::rc::Rc<std::cell::Cell<u8>>>,
    bounds: Option<ReferenceBounds>,
    dynamic_integer: Option<std::rc::Rc<KeyTracking>>,
    // Child-index path of the variant content from the key root.
    path: Vec<usize>,
    content: Sexp,
}

fn tagged_items(content: Sexp, tag: &str) -> Result<Vec<Sexp>, CodecError> {
    match content {
        Sexp::List(mut items) if !items.is_empty() => {
            let Sexp::Symbol(actual) = items.remove(0) else {
                return Err(expected("variant content tag"));
            };
            if actual != tag {
                return Err(expected("variant content tag"));
            }
            Ok(items)
        }
        _ => Err(expected("variant content tag")),
    }
}

fn tagged_content(content: Sexp, tag: &str) -> Result<Sexp, CodecError> {
    match tagged_items(content, tag)?.as_slice() {
        [value] => Ok(value.clone()),
        _ => Err(expected("one variant payload")),
    }
}

impl<'de> VariantAccess<'de> for VariantDeserializer {
    type Error = CodecError;

    fn unit_variant(self) -> Result<(), Self::Error> {
        if let Some(root_struct) = &self.root_struct {
            root_struct.set(4);
        }
        if let Some(tracking) = &self.dynamic_integer {
            tracking.record_unit_variant(&self.enum_path);
        }
        match self.content {
            Sexp::Nil => Ok(()),
            _ => Err(expected("unit variant")),
        }
    }

    fn newtype_variant_seed<T: de::DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, Self::Error> {
        let tracked = self.dynamic_integer.is_some();
        let path = child_path(&self.path, 1, tracked);
        seed.deserialize(Deserializer {
            root_struct: None,
            value: tagged_content(self.content, "newtype")?,
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            path,
        })
    }

    fn tuple_variant<V: Visitor<'de>>(
        self,
        _len: usize,
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        visitor.visit_seq(SeqDeserializer {
            bounds: self.bounds,
            dynamic_integer: self.dynamic_integer.clone(),
            path: self.path,
            next_index: 1,
            items: tagged_items(self.content, "tuple")?.into_iter(),
        })
    }

    fn struct_variant<V: Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Self::Error> {
        if let Some(root_struct) = &self.root_struct {
            root_struct.set(2);
        }
        let tracked = self.dynamic_integer.is_some();
        let path = child_path(&self.path, 1, tracked);
        <Deserializer as de::Deserializer>::deserialize_struct(
            Deserializer {
                root_struct: None,
                value: tagged_content(self.content, "struct")?,
                bounds: self.bounds,
                dynamic_integer: self.dynamic_integer.clone(),
                path,
            },
            "",
            fields,
            visitor,
        )
    }
}
