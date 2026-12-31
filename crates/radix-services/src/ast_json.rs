//! Debug-only view of parsed syntax. Resolve the lexer's `Symbol(u32)` newtype
//! at the Serde boundary, including symbols in tokens, tuples and trivia.
//! Keep the interner local to this serialization. Ordinary serializers (in
//! particular the compiler's artifact codecs) still see numeric handles.

use serde::ser::{self, Error, Serialize, Serializer};

pub fn render(
    program: &radix_syntax::Program,
    interner: &radix_lexer::Interner,
) -> serde_json::Result<String> {
    serde_json::to_string(&WithSymbols(program, interner.strings()))
}

struct WithSymbols<'a, T: ?Sized>(&'a T, &'a [String]);

impl<T: ?Sized + Serialize> Serialize for WithSymbols<'_, T> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(Resolve(serializer, self.1))
    }
}

// Re-enter the adapter at each child. Delegating a whole container to the
// underlying serializer would erase newtype names before we could resolve them.
struct Resolve<'a, S>(S, &'a [String]);

macro_rules! forward {
    ($($method:ident($($arg:ident: $ty:ty),*);)*) => {$(
        fn $method(self, $($arg: $ty),*) -> Result<Self::Ok, Self::Error> {
            self.0.$method($($arg),*)
        }
    )*};
}

macro_rules! containers {
    ($($method:ident($($arg:ident: $ty:ty),*) -> $kind:ident;)*) => {$(
        type $kind = Resolve<'a, S::$kind>;
        fn $method(self, $($arg: $ty),*) -> Result<Self::$kind, Self::Error> {
            Ok(Resolve(self.0.$method($($arg),*)?, self.1))
        }
    )*};
}

impl<'a, S: Serializer> Serializer for Resolve<'a, S> {
    type Ok = S::Ok;
    type Error = S::Error;

    forward! {
        serialize_bool(v: bool);
        serialize_i8(v: i8);
        serialize_i16(v: i16);
        serialize_i32(v: i32);
        serialize_i64(v: i64);
        serialize_i128(v: i128);
        serialize_u8(v: u8);
        serialize_u16(v: u16);
        serialize_u32(v: u32);
        serialize_u64(v: u64);
        serialize_u128(v: u128);
        serialize_f32(v: f32);
        serialize_f64(v: f64);
        serialize_char(v: char);
        serialize_str(v: &str);
        serialize_bytes(v: &[u8]);
        serialize_none();
        serialize_unit();
        serialize_unit_struct(name: &'static str);
        serialize_unit_variant(name: &'static str, index: u32, variant: &'static str);
    }

    containers! {
        serialize_seq(len: Option<usize>) -> SerializeSeq;
        serialize_tuple(len: usize) -> SerializeTuple;
        serialize_tuple_struct(name: &'static str, len: usize) -> SerializeTupleStruct;
        serialize_tuple_variant(name: &'static str, index: u32, variant: &'static str, len: usize) -> SerializeTupleVariant;
        serialize_map(len: Option<usize>) -> SerializeMap;
        serialize_struct(name: &'static str, len: usize) -> SerializeStruct;
        serialize_struct_variant(name: &'static str, index: u32, variant: &'static str, len: usize) -> SerializeStructVariant;
    }

    fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<S::Ok, S::Error> {
        self.0.serialize_some(&WithSymbols(value, self.1))
    }

    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        if name == "Symbol" {
            let text = serde_json::to_value(value)
                .map_err(S::Error::custom)?
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| self.1.get(i))
                .ok_or_else(|| S::Error::custom("invalid symbol in parsed syntax"))?;
            return self.0.serialize_str(text);
        }
        self.0
            .serialize_newtype_struct(name, &WithSymbols(value, self.1))
    }

    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<S::Ok, S::Error> {
        self.0
            .serialize_newtype_variant(name, index, variant, &WithSymbols(value, self.1))
    }
}

macro_rules! children {
    ($kind:ident, $($method:ident($($key:ident: $ty:ty),*)),+) => {
        impl<S: ser::$kind> ser::$kind for Resolve<'_, S> {
            type Ok = S::Ok;
            type Error = S::Error;

            $(fn $method<T: ?Sized + Serialize>(&mut self, $($key: $ty,)* value: &T) -> Result<(), S::Error> {
                self.0.$method($($key,)* &WithSymbols(value, self.1))
            })+

            fn end(self) -> Result<S::Ok, S::Error> {
                self.0.end()
            }
        }
    };
}

children!(SerializeSeq, serialize_element());
children!(SerializeTuple, serialize_element());
children!(SerializeTupleStruct, serialize_field());
children!(SerializeTupleVariant, serialize_field());
children!(SerializeMap, serialize_key(), serialize_value());
children!(SerializeStruct, serialize_field(key: &'static str));
children!(SerializeStructVariant, serialize_field(key: &'static str));
