//! Zero-allocation bounds checker for MIR arena and symbol references.
//!
//! Walks any `serde::Serialize` value and verifies that every `TypeId`, `IndexId`,
//! `MirLayoutId`, and `Symbol` newtype struct stays within [`ReferenceBounds`].

use super::{CodecError, ReferenceBounds};
use serde::ser::{self, Serialize};

pub(super) fn check_bounds<T: Serialize + ?Sized>(
    value: &T,
    bounds: ReferenceBounds,
) -> Result<(), CodecError> {
    value.serialize(BoundsCheckSerializer { bounds })
}

struct BoundsCheckSerializer {
    bounds: ReferenceBounds,
}

#[derive(Clone, Copy)]
struct UintExtractor;

impl ser::Serializer for UintExtractor {
    type Ok = u64;
    type Error = CodecError;
    type SerializeSeq = ser::Impossible<u64, CodecError>;
    type SerializeTuple = ser::Impossible<u64, CodecError>;
    type SerializeTupleStruct = ser::Impossible<u64, CodecError>;
    type SerializeTupleVariant = ser::Impossible<u64, CodecError>;
    type SerializeMap = ser::Impossible<u64, CodecError>;
    type SerializeStruct = ser::Impossible<u64, CodecError>;
    type SerializeStructVariant = ser::Impossible<u64, CodecError>;

    fn serialize_bool(self, _: bool) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_i8(self, _: i8) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_i16(self, _: i16) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_i32(self, _: i32) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_i64(self, _: i64) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_u8(self, v: u8) -> Result<u64, CodecError> {
        Ok(u64::from(v))
    }
    fn serialize_u16(self, v: u16) -> Result<u64, CodecError> {
        Ok(u64::from(v))
    }
    fn serialize_u32(self, v: u32) -> Result<u64, CodecError> {
        Ok(u64::from(v))
    }
    fn serialize_u64(self, v: u64) -> Result<u64, CodecError> {
        Ok(v)
    }
    fn serialize_f32(self, _: f32) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_f64(self, _: f64) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_char(self, _: char) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_str(self, _: &str) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_none(self) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_unit(self) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<u64, CodecError> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<u64, CodecError> {
        Err(not_uint())
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, CodecError> {
        Err(not_uint())
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, CodecError> {
        Err(not_uint())
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, CodecError> {
        Err(not_uint())
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, CodecError> {
        Err(not_uint())
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, CodecError> {
        Err(not_uint())
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, CodecError> {
        Err(not_uint())
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, CodecError> {
        Err(not_uint())
    }
}

fn not_uint() -> CodecError {
    CodecError {
        message: "expected unsigned integer".into(),
    }
}

struct CompoundChecker {
    bounds: ReferenceBounds,
}

impl ser::Serializer for BoundsCheckSerializer {
    type Ok = ();
    type Error = CodecError;
    type SerializeSeq = CompoundChecker;
    type SerializeTuple = CompoundChecker;
    type SerializeTupleStruct = CompoundChecker;
    type SerializeTupleVariant = CompoundChecker;
    type SerializeMap = CompoundChecker;
    type SerializeStruct = CompoundChecker;
    type SerializeStructVariant = CompoundChecker;

    fn serialize_bool(self, _: bool) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_i8(self, _: i8) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_i16(self, _: i16) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_i32(self, _: i32) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_i64(self, _: i64) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_u8(self, _: u8) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_u16(self, _: u16) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_u32(self, _: u32) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_u64(self, _: u64) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_f32(self, _: f32) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_f64(self, _: f64) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_char(self, _: char) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_str(self, _: &str) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_none(self) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), CodecError> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<(), CodecError> {
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<(), CodecError> {
        let limit = match name {
            "TypeId" => Some(("type", self.bounds.type_count)),
            "IndexId" => Some(("index", self.bounds.index_count)),
            "MirLayoutId" => Some(("layout", self.bounds.layout_count)),
            "Symbol" => self.bounds.symbol_count.map(|count| ("symbol", count)),
            _ => None,
        };
        if let Some((kind, count)) = limit {
            let id = value.serialize(UintExtractor)?;
            if id >= count as u64 {
                return Err(CodecError {
                    message: format!("{kind} ID {id} out of range ({kind} count {count})"),
                });
            }
            return Ok(());
        }
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        value: &T,
    ) -> Result<(), CodecError> {
        value.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, CodecError> {
        Ok(CompoundChecker {
            bounds: self.bounds,
        })
    }
}

impl ser::SerializeSeq for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeTuple for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeTupleStruct for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeTupleVariant for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeMap for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), CodecError> {
        check_bounds(key, self.bounds)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeStruct for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _: &'static str,
        value: &T,
    ) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for CompoundChecker {
    type Ok = ();
    type Error = CodecError;
    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        _: &'static str,
        value: &T,
    ) -> Result<(), CodecError> {
        check_bounds(value, self.bounds)
    }
    fn end(self) -> Result<(), CodecError> {
        Ok(())
    }
}
