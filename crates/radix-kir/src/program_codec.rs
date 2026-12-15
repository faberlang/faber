//! Versioned S-expression codec for KIR programs and their target descriptor.
//!
//! A program root is `(kir VALUE)`; a collection is `(kir-programs (kir VALUE) ...)`.
//! Collections are non-empty and each member carries its own target descriptor.
//! Values are tagged `object`, `array`, `string`,
//! `number`, `bool`, or `null` lists; object entries are `(STRING VALUE)`.
//! Strings use JSON escaping, object keys are sorted, and the target is the
//! versioned JSON descriptor from `target_codec`. Integer literals and ranged
//! bounds are decimal strings; floating literals are their unsigned 64-bit bit
//! patterns. This representation does not normalize NaNs or signed zero.
//! Decoding refuses unknown or missing fields, duplicate keys, excessive
//! nesting, unsupported versions, and programs rejected by KIR validation.
//! Encoding measures the program's nesting with a depth-limited serializer
//! before the recursive clone, serialization and emission run, so an
//! over-nested in-memory program is refused instead of exhausting the stack.

use crate::program::Program;
use crate::target::Target;
use crate::target_codec::{decode_target, encode_target};
use serde::ser;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;

/// Schema version embedded in each encoded KIR program.
pub const SCHEMA_VERSION: u64 = 1;
// Bound hostile documents while leaving room for deeply nested KIR expressions.
const MAX_DEPTH: usize = 1024;
const CODEC_STACK: usize = 64 * 1024 * 1024;

/// A malformed document or a program rejected by the KIR validator.
#[derive(Debug)]
pub struct ProgramCodecError(pub String);
impl fmt::Display for ProgramCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ProgramCodecError {}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    schema: u64,
    target: String,
    program: Program,
}

/// Encode a program and its complete target description.
///
/// # Errors
/// Returns an error if the target or program is invalid or cannot be encoded.
pub fn encode_program(program: &Program, target: &Target) -> Result<String, ProgramCodecError> {
    stacker::maybe_grow(CODEC_STACK, CODEC_STACK, || {
        encode_program_inner(program, target)
    })
}

fn nesting_error() -> ProgramCodecError {
    ProgramCodecError(format!(
        "program nesting exceeds the codec limit of {MAX_DEPTH}"
    ))
}

/// The deepest container nesting the program reaches in its wire form.
///
/// Runs before any recursive clone, serialization or emission. The probe
/// serializer stops descending at [`MAX_DEPTH`], so measuring an arbitrarily
/// deep in-memory program cannot exhaust the codec stack itself.
fn nesting_depth(program: &Program) -> Result<usize, ProgramCodecError> {
    let mut probe = Nesting { depth: 0, max: 0 };
    program
        .serialize(&mut probe)
        .map(|()| probe.max)
        .map_err(|_| nesting_error())
}

fn encode_program_inner(program: &Program, target: &Target) -> Result<String, ProgramCodecError> {
    nesting_depth(program)?;
    let target = encode_target(target).map_err(|e| ProgramCodecError(e.to_string()))?;
    let wire = Wire {
        schema: SCHEMA_VERSION,
        target,
        program: program.clone(),
    };
    let value = serde_json::to_value(wire).map_err(|e| ProgramCodecError(e.to_string()))?;
    let mut out = String::from("(kir ");
    emit(&value, &mut out)?;
    out.push(')');
    // Encoding must not produce an artifact the decoder rejects.
    decode_program_inner(&out)?;
    Ok(out)
}

/// Decode and validate both the program and the embedded target.
///
/// # Errors
/// Returns an error for malformed, unsupported, incomplete or invalid input.
pub fn decode_program(text: &str) -> Result<(Program, Target), ProgramCodecError> {
    stacker::maybe_grow(CODEC_STACK, CODEC_STACK, || decode_program_inner(text))
}

/// Encode a non-empty collection of independently validated programs.
///
/// # Errors
/// Returns an error if the collection is empty or any program is invalid.
pub fn encode_programs(programs: &[(Program, Target)]) -> Result<String, ProgramCodecError> {
    if programs.is_empty() {
        return Err(ProgramCodecError("program collection is empty".into()));
    }
    let mut out = String::from("(kir-programs\n");
    for (program, target) in programs {
        out.push_str(&encode_program(program, target)?);
        out.push('\n');
    }
    out.push(')');
    Ok(out)
}

/// Decode a complete collection, validating each embedded program and target.
///
/// # Errors
/// Returns an error for an empty, malformed, trailing or invalid collection.
pub fn decode_programs(text: &str) -> Result<Vec<(Program, Target)>, ProgramCodecError> {
    stacker::maybe_grow(CODEC_STACK, CODEC_STACK, || {
        let mut parser = Parser {
            text,
            pos: 0,
            depth: 0,
        };
        parser.byte(b'(')?;
        if parser.token()? != "kir-programs" {
            return Err(parser.err());
        }
        let mut programs = Vec::new();
        loop {
            parser.ws();
            if parser.text.as_bytes().get(parser.pos) == Some(&b')') {
                break;
            }
            let start = parser.pos;
            parser.byte(b'(')?;
            if parser.token()? != "kir" {
                return Err(parser.err());
            }
            parser.value()?;
            parser.byte(b')')?;
            programs.push(decode_program_inner(&text[start..parser.pos])?);
        }
        parser.byte(b')')?;
        parser.ws();
        if parser.pos != text.len() {
            return Err(ProgramCodecError("trailing input".into()));
        }
        if programs.is_empty() {
            return Err(ProgramCodecError("program collection is empty".into()));
        }
        Ok(programs)
    })
}

// Schema 1 predates store alignment. Normalize only that missing field before
// the strict round-trip check, which must still reject other missing fields.
fn default_legacy_store_alignment(value: &mut Value) {
    match value {
        Value::Object(map) => {
            if let Some(Value::Object(store)) = map.get_mut("Store") {
                store
                    .entry("align")
                    .or_insert(Value::String("Element".into()));
            }
            for child in map.values_mut() {
                default_legacy_store_alignment(child);
            }
        }
        Value::Array(values) => values.iter_mut().for_each(default_legacy_store_alignment),
        _ => {}
    }
}

fn decode_program_inner(text: &str) -> Result<(Program, Target), ProgramCodecError> {
    let mut parser = Parser {
        text,
        pos: 0,
        depth: 0,
    };
    parser.byte(b'(')?;
    if parser.token()? != "kir" {
        return Err(parser.err());
    }
    let mut value = parser.value()?;
    parser.byte(b')')?;
    parser.ws();
    if parser.pos != text.len() {
        return Err(ProgramCodecError("trailing input".into()));
    }
    default_legacy_store_alignment(&mut value);
    let wire: Wire =
        serde_json::from_value(value.clone()).map_err(|e| ProgramCodecError(e.to_string()))?;
    if serde_json::to_value(&wire).map_err(|e| ProgramCodecError(e.to_string()))? != value {
        return Err(ProgramCodecError(
            "incomplete or unknown program fields".into(),
        ));
    }
    if wire.program.stages.is_empty() {
        return Err(ProgramCodecError("program has no stages".into()));
    }
    let mut extent_keys = std::collections::HashSet::new();
    for entry in &wire.program.extent_map.entries {
        if !extent_keys.insert((&entry.logical.0, entry.logical.1)) {
            return Err(ProgramCodecError("duplicate logical extent mapping".into()));
        }
    }
    if wire.schema != SCHEMA_VERSION {
        return Err(ProgramCodecError("unsupported program schema".into()));
    }
    let target = decode_target(&wire.target).map_err(|e| ProgramCodecError(e.to_string()))?;
    if crate::validate::validate(&wire.program, &target).is_err() {
        crate::validate::validate_mode(&wire.program, &target, crate::typing::TypingMode::Legal)
            .map_err(|e| ProgramCodecError(format!("invalid program: {e:?}")))?;
        crate::legalize::check_legal(&wire.program)
            .map_err(|e| ProgramCodecError(format!("illegal program: {e:?}")))?;
    } else {
        crate::validate::check_legal(&wire.program)
            .map_err(|e| ProgramCodecError(format!("illegal program: {e:?}")))?;
    }
    Ok((wire.program, target))
}

/// A serializer that only tracks container nesting: it keeps no values, so
/// walking a program costs no allocation, and it refuses to descend past
/// [`MAX_DEPTH`] containers.
struct Nesting {
    depth: usize,
    max: usize,
}

#[derive(Debug)]
struct TooDeep;

impl fmt::Display for TooDeep {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("nesting limit exceeded")
    }
}

impl std::error::Error for TooDeep {}

impl ser::Error for TooDeep {
    fn custom<T: fmt::Display>(_: T) -> Self {
        TooDeep
    }
}

impl Nesting {
    fn descend(&mut self) -> Result<(), TooDeep> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(TooDeep);
        }
        self.max = self.max.max(self.depth);
        Ok(())
    }
}

impl ser::Serializer for &mut Nesting {
    type Ok = ();
    type Error = TooDeep;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    fn serialize_bool(self, _: bool) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_i8(self, _: i8) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_i16(self, _: i16) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_i32(self, _: i32) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_i64(self, _: i64) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_i128(self, _: i128) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_u8(self, _: u8) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_u16(self, _: u16) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_u32(self, _: u32) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_u64(self, _: u64) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_u128(self, _: u128) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_f32(self, _: f32) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_f64(self, _: f64) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_char(self, _: char) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_str(self, _: &str) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_bytes(self, _: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_tuple_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_struct(
        self,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        self.descend()?;
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        self.descend()?;
        Ok(self)
    }
}

macro_rules! nested_sequence {
    ($trait:ident, $method:ident) => {
        impl ser::$trait for &mut Nesting {
            type Ok = ();
            type Error = TooDeep;
            fn $method<T: ?Sized + Serialize>(
                &mut self,
                value: &T,
            ) -> Result<Self::Ok, Self::Error> {
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<Self::Ok, Self::Error> {
                self.depth -= 1;
                Ok(())
            }
        }
    };
}

macro_rules! nested_fields {
    ($trait:ident) => {
        impl ser::$trait for &mut Nesting {
            type Ok = ();
            type Error = TooDeep;
            fn serialize_field<T: ?Sized + Serialize>(
                &mut self,
                _: &'static str,
                value: &T,
            ) -> Result<Self::Ok, Self::Error> {
                value.serialize(&mut **self)
            }
            fn end(self) -> Result<Self::Ok, Self::Error> {
                self.depth -= 1;
                Ok(())
            }
        }
    };
}

nested_sequence!(SerializeSeq, serialize_element);
nested_sequence!(SerializeTuple, serialize_element);
nested_sequence!(SerializeTupleStruct, serialize_field);
nested_sequence!(SerializeTupleVariant, serialize_field);
nested_fields!(SerializeStruct);
nested_fields!(SerializeStructVariant);

impl ser::SerializeMap for &mut Nesting {
    type Ok = ();
    type Error = TooDeep;
    fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), TooDeep> {
        key.serialize(&mut **self)
    }
    fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), TooDeep> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), TooDeep> {
        self.depth -= 1;
        Ok(())
    }
}

fn emit(v: &Value, out: &mut String) -> Result<(), ProgramCodecError> {
    match v {
        Value::Null => out.push_str("(null)"),
        Value::Bool(b) => out.push_str(if *b { "(bool true)" } else { "(bool false)" }),
        Value::Number(n) => {
            out.push_str("(number ");
            out.push_str(&n.to_string());
            out.push(')');
        }
        Value::String(s) => {
            out.push_str("(string ");
            out.push_str(&serde_json::to_string(s).map_err(|e| ProgramCodecError(e.to_string()))?);
            out.push(')');
        }
        Value::Array(a) => {
            out.push_str("(array");
            for v in a {
                out.push(' ');
                emit(v, out)?;
            }
            out.push(')');
        }
        Value::Object(m) => {
            out.push_str("(object");
            for (k, v) in m {
                out.push_str(" (");
                out.push_str(
                    &serde_json::to_string(k).map_err(|e| ProgramCodecError(e.to_string()))?,
                );
                out.push(' ');
                emit(v, out)?;
                out.push(')');
            }
            out.push(')');
        }
    }
    Ok(())
}

struct Parser<'a> {
    text: &'a str,
    pos: usize,
    depth: usize,
}
impl Parser<'_> {
    fn err(&self) -> ProgramCodecError {
        ProgramCodecError(format!("malformed S-expression at byte {}", self.pos))
    }
    fn ws(&mut self) {
        while self
            .text
            .as_bytes()
            .get(self.pos)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.pos += 1;
        }
    }
    fn byte(&mut self, b: u8) -> Result<(), ProgramCodecError> {
        self.ws();
        if self.text.as_bytes().get(self.pos) != Some(&b) {
            return Err(self.err());
        }
        self.pos += 1;
        Ok(())
    }
    fn token(&mut self) -> Result<&str, ProgramCodecError> {
        self.ws();
        let start = self.pos;
        while self
            .text
            .as_bytes()
            .get(self.pos)
            .is_some_and(|b| !b.is_ascii_whitespace() && *b != b')' && *b != b'(')
        {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(self.err());
        }
        Ok(&self.text[start..self.pos])
    }
    fn string(&mut self) -> Result<String, ProgramCodecError> {
        self.ws();
        let start = self.pos;
        self.byte(b'"')?;
        let mut escaped = false;
        while let Some(&b) = self.text.as_bytes().get(self.pos) {
            self.pos += 1;
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                return serde_json::from_str(&self.text[start..self.pos]).map_err(|_| self.err());
            }
        }
        Err(self.err())
    }
    fn value(&mut self) -> Result<Value, ProgramCodecError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.err());
        }
        self.depth += 1;
        let result = self.inner();
        self.depth -= 1;
        result
    }
    fn inner(&mut self) -> Result<Value, ProgramCodecError> {
        self.byte(b'(')?;
        let tag = self.token()?;
        let v = match tag {
            "null" => Value::Null,
            "bool" => match self.token()? {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                _ => return Err(self.err()),
            },
            "number" => {
                let token = self.token()?;
                Value::Number(token.parse().map_err(|_| self.err())?)
            }
            "string" => Value::String(self.string()?),
            "array" => {
                let mut a = Vec::new();
                loop {
                    self.ws();
                    if self.text.as_bytes().get(self.pos) == Some(&b')') {
                        break;
                    }
                    a.push(self.value()?);
                }
                Value::Array(a)
            }
            "object" => {
                let mut m = serde_json::Map::new();
                loop {
                    self.ws();
                    if self.text.as_bytes().get(self.pos) == Some(&b')') {
                        break;
                    }
                    self.byte(b'(')?;
                    let key = self.string()?;
                    let val = self.value()?;
                    self.byte(b')')?;
                    if m.insert(key, val).is_some() {
                        return Err(self.err());
                    }
                }
                Value::Object(m)
            }
            _ => return Err(self.err()),
        };
        self.byte(b')')?;
        Ok(v)
    }
}

pub(crate) mod int128 {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(v: &i128, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&v.to_string())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<i128, D::Error> {
        String::deserialize(d)?.parse().map_err(D::Error::custom)
    }
}
pub(crate) mod float64 {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(v.to_bits())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(f64::from_bits(u64::deserialize(d)?))
    }
}

#[cfg(test)]
#[path = "program_codec_test.rs"]
mod tests;
