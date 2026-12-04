use super::{CodecError, KeyFingerprint, wire_variant};
use handroll::sexp::Sexp;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};

pub(super) struct Serializer;

fn f64_node(value: f64) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("f64-bits".into()),
        Sexp::Uint(value.to_bits()),
    ])
}

impl ser::Serializer for Serializer {
    type Ok = Sexp;
    type Error = CodecError;
    type SerializeSeq = SeqSerializer;
    type SerializeTuple = SeqSerializer;
    type SerializeTupleStruct = SeqSerializer;
    type SerializeTupleVariant = TupleVariantSerializer;
    type SerializeMap = MapSerializer;
    type SerializeStruct = StructSerializer;
    type SerializeStructVariant = StructVariantSerializer;

    fn serialize_bool(self, value: bool) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Bool(value))
    }

    fn serialize_i8(self, value: i8) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Int(i128::from(value)))
    }

    fn serialize_i16(self, value: i16) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Int(i128::from(value)))
    }

    fn serialize_i32(self, value: i32) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Int(i128::from(value)))
    }

    fn serialize_i64(self, value: i64) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Int(i128::from(value)))
    }

    fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Int(value))
    }

    fn serialize_u8(self, value: u8) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Uint(u64::from(value)))
    }

    fn serialize_u16(self, value: u16) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Uint(u64::from(value)))
    }

    fn serialize_u32(self, value: u32) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Uint(u64::from(value)))
    }

    fn serialize_u64(self, value: u64) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Uint(value))
    }

    fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
        u64::try_from(value)
            .map(Sexp::Uint)
            .map_err(|_| CodecError {
                message: "u128 value does not fit u64".into(),
            })
    }

    fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
        Ok(f64_node(f64::from(value)))
    }

    fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
        Ok(f64_node(value))
    }

    fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Str(value.to_string()))
    }

    fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Str(value.to_owned()))
    }

    fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(
            std::iter::once(Sexp::Symbol("bytes".into()))
                .chain(value.iter().map(|byte| Sexp::Uint(u64::from(*byte))))
                .collect(),
        ))
    }

    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Nil)
    }

    fn serialize_some<T: serde::Serialize + ?Sized>(
        self,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Nil)
    }

    fn serialize_unit_struct(self, name: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(vec![Sexp::Symbol(name.into())]))
    }

    fn serialize_unit_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::Symbol(wire_variant(name, index, variant).into()))
    }

    fn serialize_newtype_struct<T: serde::Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: serde::Serialize + ?Sized>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(vec![
            Sexp::Symbol(wire_variant(name, index, variant).into()),
            Sexp::List(vec![
                Sexp::Symbol("newtype".into()),
                value.serialize(Serializer)?,
            ]),
        ]))
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(SeqSerializer { items: Vec::new() })
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(SeqSerializer { items: Vec::new() })
    }

    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(SeqSerializer { items: Vec::new() })
    }

    fn serialize_tuple_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(TupleVariantSerializer {
            variant: wire_variant(name, index, variant).into(),
            items: Vec::new(),
        })
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Ok(MapSerializer {
            entries: Vec::new(),
            key: None,
        })
    }

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(StructSerializer { fields: Vec::new() })
    }

    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(StructVariantSerializer {
            variant: wire_variant(name, index, variant).into(),
            fields: Vec::new(),
        })
    }
}

pub(super) struct SeqSerializer {
    items: Vec<Sexp>,
}

impl SerializeSeq for SeqSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_element<T: serde::Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.items.push(value.serialize(Serializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(self.items))
    }
}

impl SerializeTuple for SeqSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_element<T: serde::Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.items.push(value.serialize(Serializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(self.items))
    }
}

impl SerializeTupleStruct for SeqSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.items.push(value.serialize(Serializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(self.items))
    }
}

pub(super) struct TupleVariantSerializer {
    variant: String,
    items: Vec<Sexp>,
}

impl SerializeTupleVariant for TupleVariantSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.items.push(value.serialize(Serializer)?);
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Sexp::List(vec![
            Sexp::Symbol(self.variant),
            Sexp::List(
                std::iter::once(Sexp::Symbol("tuple".into()))
                    .chain(self.items)
                    .collect(),
            ),
        ]))
    }
}

pub(super) struct MapSerializer {
    entries: Vec<(Sexp, Sexp)>,
    key: Option<Sexp>,
}

impl SerializeMap for MapSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_key<T: serde::Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Self::Error> {
        if self.key.is_some() {
            return Err(CodecError {
                message: "map key without a value".into(),
            });
        }
        self.key = Some(key.serialize(Serializer)?);
        Ok(())
    }

    fn serialize_value<T: serde::Serialize + ?Sized>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        let key = self.key.take().ok_or_else(|| CodecError {
            message: "map value without a key".into(),
        })?;
        self.entries.push((key, value.serialize(Serializer)?));
        Ok(())
    }

    fn end(mut self) -> Result<Self::Ok, Self::Error> {
        if self.key.is_some() {
            return Err(CodecError {
                message: "map key without a value".into(),
            });
        }
        let mut keys = std::collections::HashSet::new();
        for (key, _) in &self.entries {
            if !keys.insert(KeyFingerprint::new(key, false, false)) {
                return Err(CodecError {
                    message: "duplicate map key".into(),
                });
            }
        }
        self.entries.sort_by_key(|(key, _)| key.to_string_compact());
        Ok(Sexp::List(
            self.entries
                .into_iter()
                .map(|(key, value)| Sexp::List(vec![key, value]))
                .collect(),
        ))
    }
}

pub(super) struct StructSerializer {
    fields: Vec<(&'static str, Sexp)>,
}

impl SerializeStruct for StructSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.fields.push((name, value.serialize(Serializer)?));
        Ok(())
    }

    fn end(mut self) -> Result<Self::Ok, Self::Error> {
        self.fields.sort_by_key(|(name, _)| *name);
        Ok(field_list(
            self.fields
                .into_iter()
                .map(|(name, value)| (name.to_owned(), value)),
        ))
    }
}

pub(super) struct StructVariantSerializer {
    variant: String,
    fields: Vec<(&'static str, Sexp)>,
}

impl SerializeStructVariant for StructVariantSerializer {
    type Ok = Sexp;
    type Error = CodecError;

    fn serialize_field<T: serde::Serialize + ?Sized>(
        &mut self,
        name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        self.fields.push((name, value.serialize(Serializer)?));
        Ok(())
    }

    fn end(mut self) -> Result<Self::Ok, Self::Error> {
        self.fields.sort_by_key(|(name, _)| *name);
        Ok(Sexp::List(vec![
            Sexp::Symbol(self.variant),
            Sexp::List(vec![
                Sexp::Symbol("struct".into()),
                field_list(
                    self.fields
                        .into_iter()
                        .map(|(name, value)| (name.to_owned(), value)),
                ),
            ]),
        ]))
    }
}

fn field_list(fields: impl Iterator<Item = (String, Sexp)>) -> Sexp {
    Sexp::List(
        fields
            .map(|(name, value)| Sexp::List(vec![Sexp::Symbol(name), value]))
            .collect(),
    )
}
