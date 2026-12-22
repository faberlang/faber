//! Classify semantic types into the C emitter's storage representations.
//!
//! Callers supply analyzed `TypeId`s and the matching `TypeTable`; aliases and
//! access wrappers are followed recursively. IDs and their referents must be valid
//! in that table, and recursive wrapper chains must terminate. Out-of-range IDs can
//! panic in `TypeTable::get`; this module does not validate arena integrity.
//!
//! `Ty` describes a stored cell, `Elem` a collection element family, and `Inner`
//! an optional payload representation. These are not expression carriers: `expr.rs`
//! widens integer reads and tracks exact intermediates separately. `genus.rs` owns
//! declaration-dependent C spellings, `option.rs` owns presence tests, and numeric
//! stores in `expr.rs` enforce range, wrapping, and saturating policies.
//!
//! Classification neither mutates the type arena nor requests runtime support.
//! A successful `classify` result identifies a representation, not a completed
//! declaration or a store check. Callers must still request its support facilities,
//! resolve declaration-dependent spellings, and enforce the destination's store rule.
//! Parameter signatures use `classify_ref` before `classify` to distinguish pointers
//! to caller cells from ordinary values; result signatures instead use `returns`.
//! Unsupported representations return named `CodegenError` values; predicate-style
//! probes explicitly use `None` or `false` instead. Accepting a type does not prove
//! every operation on it is implemented, or that a referenced genus was collected.
//! There is no file I/O, tool execution, or diagnostic rendering here.

use crate::error::{impossible, not_yet};
use crate::instance::{InstanceKey, InstanceTable, peel_alias};
use radix_codegen_shared::CodegenError;
use std::ops::Deref;
use std::sync::OnceLock;

/// Type arena plus concrete generic-genus identities and an active field substitution.
#[derive(Clone, Copy)]
pub(crate) struct TypeView<'a> {
    pub(crate) table: &'a TypeTable,
    pub(crate) instances: &'a InstanceTable,
    pub(crate) subst: Option<&'a [(radix_lexer::Symbol, TypeId)]>,
}

impl Deref for TypeView<'_> {
    type Target = TypeTable;
    fn deref(&self) -> &Self::Target {
        self.table
    }
}

pub(crate) trait IntoTypeView<'a> {
    fn into_type_view(self) -> TypeView<'a>;
}
impl<'a> IntoTypeView<'a> for TypeView<'a> {
    fn into_type_view(self) -> TypeView<'a> {
        self
    }
}
impl<'a> IntoTypeView<'a> for &'a TypeTable {
    fn into_type_view(self) -> TypeView<'a> {
        static EMPTY: OnceLock<InstanceTable> = OnceLock::new();
        TypeView {
            table: self,
            instances: EMPTY.get_or_init(InstanceTable::default),
            subst: None,
        }
    }
}
impl<'a> TypeView<'a> {
    pub(crate) fn new(table: &'a TypeTable, instances: &'a InstanceTable) -> Self {
        Self {
            table,
            instances,
            subst: None,
        }
    }
    pub(crate) fn substituted(mut self, subst: &'a [(radix_lexer::Symbol, TypeId)]) -> Self {
        self.subst = Some(subst);
        self
    }
}

use radix_types::{
    AppliedArg, BitsWidth, DefId, FuncSig, IndexExpr, IntPolicy, NumericWidth, Primitive,
    SemanticMutability, Type, TypeId, TypeTable,
};

/// Whether `ty`, aliases peeled, is a ranged integer cell (static or witness-ended).
///
/// A ranged cell is admitted only as a scalar slot: every store node that
/// lands in it applies the range. An aggregate element has no such node, so a
/// container of ranged cells refuses rather than store a bare width.
pub(crate) fn is_ranged(types: TypeView<'_>, ty: TypeId) -> bool {
    types.ranged_int_parts(ty).is_some() || types.witness_ranged_parts(ty).is_some()
}

/// Integer storage widths other than the signed 64-bit `Ty::Int` cell.
///
/// The same width can serve checked, modular, or saturating storage. Width alone
/// specifies the C cell and inclusive range, not the policy used to store into it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum IntWidth {
    /// Signed 8-bit cell.
    I8,
    /// Signed 16-bit cell.
    I16,
    /// Signed 32-bit cell.
    I32,
    /// Unsigned 8-bit cell.
    U8,
    /// Unsigned 16-bit cell.
    U16,
    /// Unsigned 32-bit cell.
    U32,
    /// Unsigned 64-bit cell; its full range needs an exact expression carrier.
    U64,
}

impl IntWidth {
    /// Return the width marker used in source types and runtime helper suffixes.
    ///
    /// For example, `u8` selects `faber_store_u8` on a checked-store path. This
    /// string does not select the checked, modular, or saturating store policy.
    pub(crate) fn marker(self) -> &'static str {
        match self {
            IntWidth::I8 => "i8",
            IntWidth::I16 => "i16",
            IntWidth::I32 => "i32",
            IntWidth::U8 => "u8",
            IntWidth::U16 => "u16",
            IntWidth::U32 => "u32",
            IntWidth::U64 => "u64",
        }
    }

    /// Return the fixed-width C integer typedef, without requesting its header.
    pub(crate) fn c_type(self) -> &'static str {
        match self {
            IntWidth::I8 => "int8_t",
            IntWidth::I16 => "int16_t",
            IntWidth::I32 => "int32_t",
            IntWidth::U8 => "uint8_t",
            IntWidth::U16 => "uint16_t",
            IntWidth::U32 => "uint32_t",
            IntWidth::U64 => "uint64_t",
        }
    }

    /// Return the number of bits in this cell, for modulo conversion.
    pub(crate) fn bits(self) -> u32 {
        match self {
            IntWidth::I8 | IntWidth::U8 => 8,
            IntWidth::I16 | IntWidth::U16 => 16,
            IntWidth::I32 | IntWidth::U32 => 32,
            IntWidth::U64 => 64,
        }
    }

    /// Return inclusive cell bounds as `i128`, including the full `u64` maximum.
    pub(crate) fn range(self) -> (i128, i128) {
        match self {
            IntWidth::I8 => (i128::from(i8::MIN), i128::from(i8::MAX)),
            IntWidth::I16 => (i128::from(i16::MIN), i128::from(i16::MAX)),
            IntWidth::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
            IntWidth::U8 => (0, i128::from(u8::MAX)),
            IntWidth::U16 => (0, i128::from(u16::MAX)),
            IntWidth::U32 => (0, i128::from(u32::MAX)),
            IntWidth::U64 => (0, i128::from(u64::MAX)),
        }
    }
}

/// Payload classes that have an optional (`T ∪ none`) representation.
///
/// Text, lists, genera, and maps are nullable pointers: `NULL` is absence, not an
/// empty value. Scalars use a presence flag plus a runtime struct payload. This
/// describes storage only; `option.rs` constructs and reads these representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Inner {
    /// Signed 64-bit integer in `faber_opt_i64`.
    Int,
    /// Checked fixed-width integer payload.
    Sized(IntWidth),
    /// Saturating fixed-width integer payload.
    Saturating(IntWidth),
    /// Unicode scalar value in the integer `faber_opt_i64` payload; the declared
    /// class stays `char`, so display renders the character rather than its number.
    Char,
    /// Nullable counted UTF-8 text pointer.
    Text,
    /// Nullable regex carrier pointer.
    Regex,
    /// Nullable regex match pointer retained by `find` or borrowed by replacement.
    Match,
    /// Truth value in `faber_opt_bool`.
    Bool,
    /// Binary64 payload in `faber_opt_f64`.
    Float,
    /// Binary32 payload sharing the binary64 `faber_opt_f64` slot; reads retain
    /// the binary32 expression value class despite the wider physical slot.
    Float32,
    /// `wrapping<W>`: a modular word, widened on read and reduced at the
    /// store. `u64` carries its value in a `uint64_t` optional slot.
    Modular(IntWidth),
    /// Raw bits, using a signed 64-bit optional slot below `b64`, unsigned at `b64`.
    Bits(BitsWidth),
    /// Nullable list pointer with the same element family as a present list.
    List(Elem),
    /// Nullable fixed-shape matrix pointer; null represents absence.
    Matrix(TensorElem, u8, u8),
    /// Nullable genus/enum pointer identified in the current module's `DefId` space.
    Class(DefId),
    /// A map (`tabula`) behind a pointer, so `NULL` is none.
    Map(Elem, Elem),
    /// A by-value stored interval (`intervallum<int>`): the `faber_range`
    /// struct with its bounds, stride, and far-bound tag. Classification
    /// restricts the element to the plain signed integer carrier.
    Range,
}

impl Inner {
    /// Return the present payload's stored-cell class, without its presence encoding.
    ///
    /// This is a total mapping, not a runtime unwrap or a proof of presence. For
    /// every `Inner`, `from_ty(inner.ty())` reconstructs that same payload class.
    pub(crate) fn ty(self) -> Ty {
        match self {
            Inner::Int => Ty::Int,
            Inner::Sized(width) => Ty::Sized(width),
            Inner::Saturating(width) => Ty::Saturating(width),
            Inner::Char => Ty::Char,
            Inner::Text => Ty::Text,
            Inner::Regex => Ty::Regex,
            Inner::Match => Ty::Match,
            Inner::Bool => Ty::Bool,
            Inner::Float => Ty::Float,
            Inner::Float32 => Ty::Float32,
            Inner::Modular(width) => Ty::Modular(width),
            Inner::Bits(width) => Ty::Bits(width),
            Inner::List(elem) => Ty::List(elem),
            Inner::Matrix(elem, rows, columns) => Ty::Matrix(elem, rows, columns),
            Inner::Class(def_id) => Ty::Class(def_id),
            Inner::Map(k, v) => Ty::Map(k, v),
            Inner::Range => Ty::Range,
        }
    }

    /// Select an optional payload representation for an already-classified cell.
    ///
    /// `None` means no representation is implemented here: nested optionals, bare none,
    /// decimals, sets, and functions are excluded. It does not mean that the type's only
    /// value is absent.
    pub(crate) fn from_ty(ty: Ty) -> Option<Inner> {
        match ty {
            Ty::WideInt => None,
            Ty::Int => Some(Inner::Int),
            Ty::Sized(width) => Some(Inner::Sized(width)),
            Ty::Saturating(width) => Some(Inner::Saturating(width)),
            Ty::Char => Some(Inner::Char),
            Ty::Text => Some(Inner::Text),
            Ty::Regex => Some(Inner::Regex),
            Ty::Match => Some(Inner::Match),
            Ty::Bool => Some(Inner::Bool),
            Ty::Float => Some(Inner::Float),
            Ty::Float32 => Some(Inner::Float32),
            Ty::Modular(width) => Some(Inner::Modular(width)),
            Ty::Bits(width) => Some(Inner::Bits(width)),
            Ty::List(elem) => Some(Inner::List(elem)),
            Ty::Matrix(elem, rows, columns) => Some(Inner::Matrix(elem, rows, columns)),
            Ty::Class(def_id) => Some(Inner::Class(def_id)),
            Ty::Map(k, v) => Some(Inner::Map(k, v)),
            Ty::Range => Some(Inner::Range),
            Ty::Opt(_)
            | Ty::Record(_)
            | Ty::None
            | Ty::Decimal
            | Ty::BigInt
            | Ty::Value
            | Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Set(_)
            | Ty::Func(_) => None,
        }
    }

    /// Test whether absence is represented by a null payload pointer.
    ///
    /// `false` selects a presence-bearing scalar struct, not a nonoptional value.
    /// A present empty text, list, or map still needs a non-null pointer.
    pub(crate) fn is_pointer(self) -> bool {
        matches!(
            self,
            Inner::Text
                | Inner::Regex
                | Inner::Match
                | Inner::List(_)
                | Inner::Class(_)
                | Inner::Map(..)
        )
    }

    /// Return the value-struct C type name for a non-pointer optional (`has` + `value`),
    /// or `None` for nullable pointers.
    pub(crate) fn value_opt_struct(self) -> Option<String> {
        if let Some(name) = self.scalar_struct() {
            return Some(name.to_owned());
        }
        match self {
            Inner::Matrix(elem, rows, columns) => {
                Some(crate::matrix::opt_carrier_name(elem, rows, columns))
            }
            Inner::Int
            | Inner::Char
            | Inner::Bool
            | Inner::Float
            | Inner::Float32
            | Inner::Range
            | Inner::Modular(_)
            | Inner::Sized(_)
            | Inner::Saturating(_)
            | Inner::Bits(_)
            | Inner::Text
            | Inner::Regex
            | Inner::Match
            | Inner::List(_)
            | Inner::Class(_)
            | Inner::Map(..) => None,
        }
    }

    /// Return the scalar option struct name, or `None` for nullable pointers.
    ///
    /// Checked and modular words and bits below 64 unsigned bits fit `faber_opt_i64`;
    /// `u64` and `b64` use `faber_opt_u64`. Binary32 shares the binary64 slot.
    pub(crate) fn scalar_struct(self) -> Option<&'static str> {
        match self {
            Inner::Sized(IntWidth::U64)
            | Inner::Saturating(IntWidth::U64)
            | Inner::Modular(IntWidth::U64)
            | Inner::Bits(BitsWidth::B64) => Some("faber_opt_u64"),
            Inner::Int
            | Inner::Sized(_)
            | Inner::Saturating(_)
            | Inner::Modular(_)
            | Inner::Bits(_) => Some("faber_opt_i64"),
            // A code point fits the signed payload, and display reads the class to
            // render a character rather than the integer.
            Inner::Char => Some("faber_opt_i64"),
            Inner::Bool => Some("faber_opt_bool"),
            Inner::Float | Inner::Float32 => Some("faber_opt_f64"),
            Inner::Range => Some("faber_opt_range"),
            Inner::Text
            | Inner::Regex
            | Inner::Match
            | Inner::List(_)
            | Inner::Matrix(..)
            | Inner::Class(_)
            | Inner::Map(..) => None,
        }
    }
}

/// Stored-cell classes accepted by `classify`, not a general C type system.
///
/// Aggregate payload IDs retain module/type-arena identity; classification alone
/// does not resolve their declarations. Pointer bindings normally alias existing
/// objects; an explicit copy is handled by the emitter rather than this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ty {
    /// Signed exact carrier for wide inferred integer bindings.
    WideInt,
    /// `T ∪ none` over a class that has one.
    Opt(Inner),
    /// Bare `int` (`i64`): C `int64_t`.
    Int,
    /// `inf`: an arena-backed arbitrary-precision signed integer.
    BigInt,
    /// `d64`: an exact decimal. A stored cell holds a `faber_dec` pair at
    /// scale 8; an unstored computation holds its own scale.
    Decimal,
    /// `i8`…`u64`: C `intN_t` / `uintN_t`, read as an `int64_t` (an exact
    /// value for `u64`, which does not fit one) and written only through a
    /// range-checked store.
    Sized(IntWidth),
    /// `wrapping<W>` (a `modulus<W>`): the plain C width, read widened, and
    /// written only through a store that reduces modulo 2^W.
    Modular(IntWidth),
    /// `saturating<W>`: the plain C width, read widened, and written only
    /// through a store that clamps to the width's ends.
    Saturating(IntWidth),
    /// `bN`: a raw-bits value, exactly N bits, stored in the same-width unsigned C
    /// cell (`uintN_t`). Reads use the shared integer/exact expression carriers,
    /// but that physical widening is not permission for numeric promotion or
    /// arithmetic: `expr.rs` uses the analyzed type to select width-aware operators
    /// and to reject uses outside the raw-bits domain.
    Bits(BitsWidth),
    /// `string`: a `const char *` into NUL-terminated UTF-8 bytes with a runtime
    /// count header immediately before them. Text literals containing NUL are
    /// rejected by `c_string` in `expr.rs`. This is not an arbitrary C string.
    Text,
    /// `valor`: a pointer to an arena-allocated dynamically tagged value tree.
    Value,
    /// `regex`: a pointer to an arena-owned pattern-and-flags carrier.
    Regex,
    /// An ephemeral match borrowed from a regex replacement callback.
    Match,
    /// `bool`: C `bool` from `<stdbool.h>`.
    Bool,
    /// `float` (binary64): C `double`.
    Float,
    /// Unicode scalar value, represented by its 32-bit code point.
    Char,
    /// `f32` (binary32): C `float`. Arithmetic and display round at the
    /// binary32 width; a literal is the front end's folded binary32 value.
    Float32,
    /// A pointer to an arena-allocated `faber_list_<elem>` family; ordinary
    /// bindings alias it. `Elem` retains the element's storage width and identity.
    List(Elem),
    /// A flat, shape-carrying tensor handle with an element-specific heap family.
    Tensor(TensorElem),
    /// A by-value fixed-lane vector struct; the width is part of its C carrier.
    Vector(TensorElem, u8),
    /// A pointer to a fixed-shape matrix carrier.
    Matrix(TensorElem, u8, u8),
    /// Set semantics over list-family storage (`add` unique, `delete` by value).
    /// Only the element classes accepted by the `Type::Set` classification apply.
    Set(Elem),
    /// Arena map pointer, with key and value classes in that order. Classification
    /// restricts both to integer or text and ordinary bindings alias the map.
    Map(Elem, Elem),
    /// Genus or enumeration pointer, keyed by its module-local declaration `DefId`.
    /// Ordinary bindings alias the arena object rather than copy its fields.
    Class(DefId),
    /// A by-value structural record identified by its table-local type ID.
    Record(u32),
    /// A by-value stored interval (`intervallum<int>`): a `faber_range` struct
    /// with held bounds, a positive stride, and the far-bound tag.
    Range,
    /// A bare `none` value (the type is `none`): the only value is `null`, and
    /// it prints as the locale's none word. C carries a dummy `int` 0.
    None,
    /// A function value: a C function pointer. The payload is the `Type::Func`
    /// [`TypeId`] stored as its raw `u32`, local to the current type arena. It is
    /// not a function's `DefId`; retaining signature identity lets the emitter
    /// reject a mismatched signature at a store without resolving a callee name.
    Func(u32),
}

/// Collection element storage families, also used when selecting runtime helpers.
///
/// An `Elem` can describe more families than a particular collection accepts;
/// `classify` applies the list/set/map-specific restrictions. Ordering groups
/// families first, then compares widths or genus IDs for deterministic helper sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elem {
    /// Signed 64-bit element cell.
    Int,
    /// Pointer to immutable counted UTF-8 text.
    Text,
    /// C `bool` cell.
    Bool,
    /// C `double` cell and binary64 helper family.
    Float,
    /// `f32`: the stored cell is a `float`, and its helpers are the f32 list
    /// family.
    Float32,
    /// `d64` decimal cell and display family.
    Decimal,
    /// An arena-backed arbitrary-precision integer cell.
    BigInt,
    /// A persistent regex-match pointer, used by `regex.find_all` results.
    Match,
    /// `i8`…`u64` (`trapping<W>`): the stored cell is the plain C width and
    /// its helpers are the `i8`…`u64` list families. The element store rule
    /// is the sized store: a value outside the width traps (the runner's
    /// element slot policy), so a store is never a silent truncation.
    Sized(IntWidth),
    /// `wrapping<W>`: the list stores the plain C width and its helpers are
    /// the `FABER_LIST_FAMILY`/`FABER_LIST_OPS` instantiations for that width.
    Modular(IntWidth),
    /// `saturating<W>`: the list stores the plain C width and clamps at each store.
    Saturating(IntWidth),
    /// Raw bits use a distinct `bN` family, separate from same-width words.
    Bits(BitsWidth),
    /// A nullable signed 64-bit integer stored in `faber_opt_i64`.
    OptionalInt,
    /// A concrete genus is stored as a pointer to its existing arena object.
    Class(DefId),
    /// A tensor handle stored by value: the cell is the family's
    /// `faber_tensor_<T>` struct, whose storage pointer is shared with the
    /// tensor it was built from. A store retains that storage; a read returns
    /// an ordinary handle that aliases it.
    Tensor(TensorElem),
    /// A nested list cell stores a pointer to the inner list family
    /// (`faber_list_<inner> *`); the outer family is a fresh instantiation of
    /// the same template over that pointer. The scalar families live in the
    /// runtime header, and a deeper nested family instantiates alongside this
    /// one. The payload packs the inner family (`Elem::pack`), so the cell
    /// fits the Copy storage classes (`Value`, `Helper`, `Inner`, `Ty`) that
    /// ride on `Elem`; one nesting level spends one payload byte, so the
    /// deepest instantiated carrier nests three lists over a base element.
    Nested(u32),
}

impl PartialOrd for Elem {
    /// Use the same total order as `Ord`; no element pair is incomparable.
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Elem {
    /// Order families explicitly, then distinguish payloads within each family.
    ///
    /// Genus IDs are compared only within the current emission's identity space;
    /// this is a stable traversal order, not a semantic or cross-module type order.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let tag = |elem: &Self| match elem {
            Self::Int => 0,
            Self::Text => 1,
            Self::Bool => 2,
            Self::Float => 3,
            Self::Float32 => 4,
            Self::Decimal => 11,
            Self::Match => 12,
            Self::BigInt => 13,
            Self::Sized(_) => 5,
            Self::Modular(_) => 6,
            Self::Saturating(_) => 7,
            Self::Bits(_) => 8,
            Self::OptionalInt => 9,
            Self::Class(_) => 10,
            Self::Tensor(_) => 14,
            // A nested family sorts after every base family, and two nested
            // families order by their packed payloads: the sort key must stay
            // distinct from a base tag even when the payload is zero, or a
            // `Nested` row would compare equal to the base family it nests
            // and a helper set would deduplicate it away.
            Self::Nested(packed) => Self::NESTED_BYTE.saturating_add(*packed),
        };
        match tag(self).cmp(&tag(other)) {
            Ordering::Equal => match (self, other) {
                (Self::Sized(left), Self::Sized(right))
                | (Self::Modular(left), Self::Modular(right))
                | (Self::Saturating(left), Self::Saturating(right)) => left.cmp(right),
                (Self::Bits(left), Self::Bits(right)) => left.cmp(right),
                (Self::Tensor(left), Self::Tensor(right)) => left.cmp(right),
                (Self::Class(left), Self::Class(right)) => left.0.cmp(&right.0),
                _ => Ordering::Equal,
            },
            ordering => ordering,
        }
    }
}

impl Elem {
    /// Return the element's stored-cell class, before expression-read widening.
    pub(crate) fn ty(self) -> Ty {
        match self {
            Elem::Int => Ty::Int,
            Elem::Text => Ty::Text,
            Elem::Bool => Ty::Bool,
            Elem::Float => Ty::Float,
            Elem::Float32 => Ty::Float32,
            Elem::Decimal => Ty::Decimal,
            Elem::BigInt => Ty::BigInt,
            Elem::Match => Ty::Match,
            Elem::Sized(width) => Ty::Sized(width),
            Elem::Modular(width) => Ty::Modular(width),
            Elem::Saturating(width) => Ty::Saturating(width),
            Elem::Bits(width) => Ty::Bits(width),
            Elem::OptionalInt => Ty::Opt(Inner::Int),
            Elem::Class(def_id) => Ty::Class(def_id),
            Elem::Tensor(element) => Ty::Tensor(element),
            // `pack` writes only the byte patterns `unpack` decodes, so every
            // stored payload decodes; the fallback keeps this mapping total
            // over a pattern no constructor writes.
            Elem::Nested(packed) => Ty::List(Elem::unpack(packed).unwrap_or(Elem::Int)),
        }
    }

    /// The byte each nesting level contributes to a packed `Nested` payload.
    const NESTED_BYTE: u32 = 0xA0;

    /// The low-byte family tag of the packed encoding.
    fn tag(&self) -> u32 {
        match self {
            Self::Int => 0,
            Self::Text => 1,
            Self::Bool => 2,
            Self::Float => 3,
            Self::Float32 => 4,
            Self::Decimal => 11,
            Self::Match => 12,
            Self::BigInt => 13,
            Self::Sized(_) => 5,
            Self::Modular(_) => 6,
            Self::Saturating(_) => 7,
            Self::Bits(_) => 8,
            Self::OptionalInt => 9,
            Self::Class(_) => 10,
            Self::Tensor(_) => 14,
            Self::Nested(_) => Self::NESTED_BYTE,
        }
    }

    /// The payload bits above the tag byte.
    fn payload(&self) -> u32 {
        match self {
            Self::Sized(width) | Self::Modular(width) | Self::Saturating(width) => {
                u32::from(*width as u8)
            }
            Self::Bits(width) => match width {
                BitsWidth::B8 => 0,
                BitsWidth::B16 => 1,
                BitsWidth::B32 => 2,
                BitsWidth::B64 | BitsWidth::Width(_) => 3,
            },
            Self::Class(def_id) => def_id.0,
            Self::Tensor(element) => element.code(),
            _ => 0,
        }
    }

    /// Pack an element family into a nested cell's payload: the innermost
    /// base tag in the low byte with its payload above it, one `NESTED_BYTE`
    /// per nesting level above that. `None` when another nesting level has no
    /// byte left or a payload does not fit under the nesting bytes — `classify`
    /// turns that into a named rejection.
    fn pack(self) -> Option<u32> {
        match self {
            Self::Nested(packed) => {
                if packed >> 24 != 0 {
                    return None;
                }
                Some((Self::NESTED_BYTE << 24) | packed)
            }
            base => {
                let payload = base.payload();
                if payload >> 16 != 0 {
                    return None;
                }
                Some(base.tag() | (payload << 8))
            }
        }
    }

    /// Wrap a base (or already nested) family into one more nesting level,
    /// as `classify` does when it reads a list of lists.
    ///
    /// # Errors
    /// Rejects a family whose packed form has no nesting byte left, naming
    /// the depth the C carrier instantiates.
    pub(crate) fn nested(elem: Elem) -> Result<Elem, CodegenError> {
        match elem.pack() {
            Some(packed) => Ok(Elem::Nested(packed)),
            None => Err(not_yet(
                "nested list type deeper than the C carrier instantiates",
            )),
        }
    }

    /// Unpack a payload [`Elem::pack`] produced. `None` on a byte pattern no
    /// constructor in this module writes.
    pub(crate) fn unpack(raw: u32) -> Option<Elem> {
        let (top, rest) = (raw >> 24, raw & 0x00FF_FFFF);
        if top == Self::NESTED_BYTE {
            return Some(Elem::Nested(rest));
        }
        let payload = rest >> 8;
        let base = match rest & 0xFF {
            0 => Elem::Int,
            1 => Elem::Text,
            2 => Elem::Bool,
            3 => Elem::Float,
            4 => Elem::Float32,
            5 => Elem::Sized(Self::width_from(payload)?),
            6 => Elem::Modular(Self::width_from(payload)?),
            7 => Elem::Saturating(Self::width_from(payload)?),
            8 => Elem::Bits(Self::bits_from(payload)?),
            9 => Elem::OptionalInt,
            10 => Elem::Class(DefId(payload)),
            11 => Elem::Decimal,
            12 => Elem::Match,
            13 => Elem::BigInt,
            14 => Elem::Tensor(TensorElem::from_code(payload)?),
            _ => return None,
        };
        Some(base)
    }

    fn width_from(raw: u32) -> Option<IntWidth> {
        match raw {
            0 => Some(IntWidth::I8),
            1 => Some(IntWidth::I16),
            2 => Some(IntWidth::I32),
            3 => Some(IntWidth::U8),
            4 => Some(IntWidth::U16),
            5 => Some(IntWidth::U32),
            6 => Some(IntWidth::U64),
            _ => None,
        }
    }

    fn bits_from(raw: u32) -> Option<BitsWidth> {
        match raw {
            0 => Some(BitsWidth::B8),
            1 => Some(BitsWidth::B16),
            2 => Some(BitsWidth::B32),
            3 => Some(BitsWidth::B64),
            _ => None,
        }
    }
}

impl Ty {
    /// Return a fixed C spelling when no emitter context is needed.
    ///
    /// `None` delegates to `Emitter::c_type` in `genus.rs`: genera, functions,
    /// lists/sets, and optional genera/lists need contextual spelling. Map families
    /// outside integer/text also return `None`, even if manually constructed.
    /// Scalar optionals use a runtime struct; pointer optionals reuse the inner
    /// spelling. This method does not request headers or check declarations.
    pub(crate) fn builtin_c_type(self) -> Option<&'static str> {
        match self {
            Ty::Int => Some("int64_t"),
            Ty::WideInt => Some("faber_i128"),
            Ty::BigInt => Some("faber_magnus"),
            Ty::Char => Some("uint32_t"),
            Ty::None => Some("int"),
            Ty::Sized(width) | Ty::Modular(width) | Ty::Saturating(width) => Some(width.c_type()),
            // Raw bits live in the unsigned C cell of their own width.
            Ty::Bits(width) => Some(int_width_of_bits(width).c_type()),
            Ty::Tensor(_)
            | Ty::Vector(..)
            | Ty::Matrix(..)
            | Ty::Opt(Inner::Class(_))
            | Ty::Class(_)
            | Ty::Record(_)
            | Ty::Func(_)
            | Ty::List(_)
            | Ty::Set(_) => None,
            Ty::Opt(inner) => inner
                .scalar_struct()
                .or_else(|| inner.ty().builtin_c_type()),
            Ty::Text => Some("const char *"),
            Ty::Value => Some("faber_valor *"),
            Ty::Regex => Some("faber_regex *"),
            Ty::Match => Some("faber_match *"),
            Ty::Bool => Some("bool"),
            Ty::Float => Some("double"),
            Ty::Float32 => Some("float"),
            Ty::Decimal => Some("faber_dec"),
            Ty::Range => Some("faber_range"),
            Ty::Map(k, v) => match (k, v) {
                (Elem::Int, Elem::Int) => Some("faber_map_i64_i64 *"),
                (Elem::Int, Elem::Text) => Some("faber_map_i64_text *"),
                (Elem::Text, Elem::Int) => Some("faber_map_text_i64 *"),
                (Elem::Text, Elem::Text) => Some("faber_map_text_text *"),
                _ => None,
            },
        }
    }
}

/// Test for a declared `copy` access wrapper, following aliases only.
///
/// A declaration initializer's copy marker is stored on its declared type; the
/// caller uses this result to request duplication before binding the value. Other
/// reference modes are not traversed and return `false`.
///
/// # Panics
/// Panics if a visited type ID is outside `types`; alias chains must terminate.
pub(crate) fn is_copy_marker(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Alias(_, inner) => is_copy_marker(types, *inner),
        Type::Ref(SemanticMutability::Copy, _) => true,
        _ => false,
    }
}

/// Convert an integer/word numeric-width marker to `IntWidth`.
///
/// `None` includes `i64` (represented by `Ty::Int` for ordinary integers) and all
/// floating, decimal, and unbounded widths; callers decide whether that is an error.
fn int_width(width: NumericWidth) -> Option<IntWidth> {
    match width {
        NumericWidth::I8 => Some(IntWidth::I8),
        NumericWidth::I16 => Some(IntWidth::I16),
        NumericWidth::I32 => Some(IntWidth::I32),
        NumericWidth::U8 => Some(IntWidth::U8),
        NumericWidth::U16 => Some(IntWidth::U16),
        NumericWidth::U32 => Some(IntWidth::U32),
        NumericWidth::U64 => Some(IntWidth::U64),
        _ => None,
    }
}

/// Return the same-width unsigned C cell for a raw-bits value.
///
/// `b8` through `b64` map to `uint8_t` through `uint64_t` with no storage widening.
/// Expression reads may still widen physically through `Value::from` in `expr.rs`;
/// the semantic raw-bits width remains in the analyzed type, not in `IntWidth` alone.
pub(crate) fn int_width_of_bits(width: BitsWidth) -> IntWidth {
    match width {
        BitsWidth::B8 => IntWidth::U8,
        BitsWidth::B16 => IntWidth::U16,
        BitsWidth::B32 => IntWidth::U32,
        BitsWidth::B64 | BitsWidth::Width(_) => IntWidth::U64,
    }
}

/// Reject a known raw-bits operand on a path without width-aware bit handling.
///
/// Missing type information and classification failures return `Ok(())`: this
/// guard is not a general type validator. Dedicated raw-bits operations in
/// `expr.rs` preserve width instead of using ordinary numeric promotion.
///
/// # Errors
/// Returns the caller's named `construct` rejection only when `ty` classifies as bits.
///
/// # Panics
/// Panics if a supplied or recursively visited type ID is outside `types`.
pub(crate) fn refuse_bits_operand(
    types: &TypeTable,
    ty: Option<TypeId>,
    construct: &str,
) -> Result<(), CodegenError> {
    if ty.is_some_and(|ty| matches!(classify(types, ty), Ok(Ty::Bits(_)))) {
        // language: bN has no arithmetic, and its operators take one width with no mixing
        return Err(impossible(construct));
    }
    Ok(())
}

/// The element class a map key or value may carry: `int` or `text`.
///
/// `None` is a representation refusal, including for other scalar classes; it is
/// not a missing key or an absent runtime value. No type arena lookup occurs here.
fn map_elem(ty: Ty) -> Option<Elem> {
    match ty {
        Ty::Int => Some(Elem::Int),
        Ty::Text => Some(Elem::Text),
        _ => None,
    }
}

/// Classify an analyzed semantic type into its C stored-cell class.
///
/// The ID and all referents must belong to `types`, with terminating wrapper
/// chains. Aliases and copy wrappers are transparent; noncopy references retain
/// only already-shared list/genus/text/tensor forms, including optional genera.
/// Scalar parameter references have a separate path through `classify_ref`, and so
/// does a `mut` tensor parameter, which is a pointer to the caller's handle while
/// every other tensor reference stays the by-value shared cell classified here.
/// Collection payloads and function signatures are recursively checked, but genus
/// declarations are not looked up. Bounded list/text capacities do not change the
/// cell class, and are not validated here. Genus and function identities remain
/// local to this module/type table even when their C spelling is chosen later.
///
/// # Errors
/// Returns a named unsupported-type rejection for unimplemented types, element or
/// optional payload classes, scalar references, or function-value signatures.
/// No fallback C type is invented for missing analysis or unsupported storage.
///
/// # Panics
/// Panics if any visited type ID is outside `types`.
pub(crate) fn classify<'a>(types: impl IntoTypeView<'a>, ty: TypeId) -> Result<Ty, CodegenError> {
    let types = types.into_type_view();
    match types.get(ty) {
        // A copy wrapper changes duplication at the binding/call site, not the
        // callee's stored class, so it can share alias unwrapping here.
        Type::Alias(_, inner) | Type::Ref(SemanticMutability::Copy, inner) => {
            classify(types, *inner)
        }
        // These reference forms already pass an object pointer. Scalar views and a
        // `mut` tensor view instead need a pointer to a cell or a caller handle,
        // handled only by `classify_ref` at signature boundaries; treating them as
        // values would lose writes or a rebind.
        Type::Ref(_, inner) => match classify(types, *inner)? {
            shared @ (Ty::List(_)
            | Ty::Class(_)
            | Ty::Opt(Inner::Class(_))
            | Ty::Text
            | Ty::Regex
            | Ty::Match
            | Ty::Tensor(_)) => Ok(shared),
            _ => Err(not_yet("ref or mut access to a scalar")),
        },
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), IndexExpr::Literal(1)) =>
        {
            Ok(Ty::Char)
        }
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Instant)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
        | Type::SizedInstant(_) => Ok(Ty::Int),
        Type::Primitive(Primitive::Unsigned) => Ok(Ty::Sized(IntWidth::U64)),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            NumericWidth::Inf => Ok(Ty::BigInt),
            NumericWidth::D64 => Ok(Ty::Decimal),
            NumericWidth::I8 => Ok(Ty::Sized(IntWidth::I8)),
            NumericWidth::I16 => Ok(Ty::Sized(IntWidth::I16)),
            NumericWidth::I32 => Ok(Ty::Sized(IntWidth::I32)),
            NumericWidth::U8 => Ok(Ty::Sized(IntWidth::U8)),
            NumericWidth::U16 => Ok(Ty::Sized(IntWidth::U16)),
            NumericWidth::U32 => Ok(Ty::Sized(IntWidth::U32)),
            NumericWidth::U64 => Ok(Ty::Sized(IntWidth::U64)),
            NumericWidth::SignedBits(128) => Ok(Ty::WideInt),
            _ => Err(not_yet(describe(types.get(ty)))),
        },
        Type::ModularWord(NumericWidth::Inf) | Type::SaturatingWord(NumericWidth::Inf) => {
            Ok(Ty::BigInt)
        }
        Type::ModularWord(width) => match int_width(*width) {
            Some(width) => Ok(Ty::Modular(width)),
            None => Err(not_yet(describe(types.get(ty)))),
        },
        Type::SaturatingWord(width) => match int_width(*width) {
            Some(width) => Ok(Ty::Saturating(width)),
            None => Err(not_yet(describe(types.get(ty)))),
        },
        // A ranged cell rides its width's carrier under its policy's read form:
        // a read is the plain (always in-range) width value, and the range
        // applies at the store (`expr::ranged_store`), never on a read. The
        // shared gate refuses a witness-ended range for this target by name.
        Type::RangedInt { policy, width, .. } => match (policy, int_width(*width)) {
            (IntPolicy::Trapping, Some(width)) => Ok(Ty::Sized(width)),
            (IntPolicy::Wrapping, Some(width)) => Ok(Ty::Modular(width)),
            (IntPolicy::Saturating, Some(width)) => Ok(Ty::Saturating(width)),
            (_, None) => Err(not_yet(describe(types.get(ty)))),
        },
        Type::WitnessRangedInt { .. } => Err(not_yet("range ended by a size witness")),
        Type::Bits(width) if width.is_non_byte() => Err(not_yet("non-byte-aligned raw-bits type")),
        Type::Bits(width) => Ok(Ty::Bits(*width)),
        Type::Primitive(Primitive::Json | Primitive::Value) => Ok(Ty::Value),
        Type::Primitive(Primitive::Regex) => Ok(Ty::Regex),
        Type::Primitive(Primitive::Match) => Ok(Ty::Match),
        // Capacity and ASCII restrictions do not select a different C cell;
        // conversion emission and the runtime own the checks on these texts.
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedAscii { .. }
        | Type::BoundedString { .. } => Ok(Ty::Text),
        // A bare `none` (`const none nothing ← null`): its only value is null.
        Type::Primitive(Primitive::None) => Ok(Ty::None),
        Type::Primitive(Primitive::Bool) => Ok(Ty::Bool),
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Ok(Ty::Float),
        // Keeping binary32 distinct lets arithmetic and display choose the
        // declared width rather than silently using the binary64 helpers.
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Ok(Ty::Float32),
        // `list<b8, size N>` is the bounded byte buffer, with the same C
        // carrier as `list<b8>`. Its bound is retained by the semantic type
        // for conversions and append checks, not by a distinct list family.
        Type::BoundedBytes { .. } => Ok(Ty::List(Elem::Bits(BitsWidth::B8))),
        Type::Array(inner) | Type::Queue(inner) | Type::BoundedArray { element: inner, .. }
            if is_ranged(types, *inner) =>
        {
            Err(not_yet("list of ranged integers"))
        }
        Type::Array(inner) | Type::Queue(inner) | Type::BoundedArray { element: inner, .. }
            if radix_types::effective_instans_precision(types.table, *inner).is_some() =>
        {
            Err(not_yet("list of instants"))
        }
        // A bounded array list uses the same class as an unbounded list, with
        // fixed storage carried by its runtime `fixed` flag. A list with dynamic-value elements
        // uses the tagged-tree carrier rather than a typed list family. An unbounded queue shares
        // the list carrier: it is appended at the back and drained from the front.
        Type::Array(inner) | Type::Queue(inner) | Type::BoundedArray { element: inner, .. } => {
            match classify(types, *inner)? {
                Ty::WideInt => Err(not_yet("list of wide inferred integers")),
                Ty::BigInt => Ok(Ty::List(Elem::BigInt)),
                Ty::Int => Ok(Ty::List(Elem::Int)),
                Ty::Char => Err(not_yet("list of characters")),
                Ty::Value => Ok(Ty::Value),
                Ty::Opt(Inner::Int) => Ok(Ty::List(Elem::OptionalInt)),
                // Genus optionals share the pointer cell family: NULL represents
                // absence both in a standalone optional and in an optional list cell.
                Ty::Opt(Inner::Class(def_id)) | Ty::Class(def_id) => {
                    Ok(Ty::List(Elem::Class(def_id)))
                }
                Ty::Opt(_) => Err(not_yet("list of optionals")),
                Ty::Text => Ok(Ty::List(Elem::Text)),
                Ty::Regex => Err(not_yet("list of regex values")),
                Ty::Match => Ok(Ty::List(Elem::Match)),
                Ty::Bool => Ok(Ty::List(Elem::Bool)),
                Ty::Float => Ok(Ty::List(Elem::Float)),
                Ty::Float32 => Ok(Ty::List(Elem::Float32)),
                Ty::Decimal => Ok(Ty::List(Elem::Decimal)),
                // A list of lists stores the inner family's pointer; the
                // inner list keeps its own carrier (a bounded inner list is
                // fixed, so its push traps at capacity).
                Ty::List(elem) => {
                    // A nested cell is a pointer to the inner list family; a
                    // tensor inner family would need its own handle declaration
                    // and a store that retains, which this carrier does not
                    // instantiate. Refuse rather than emit a missing family.
                    if matches!(elem, Elem::Tensor(_)) {
                        return Err(not_yet("list of lists of tensors"));
                    }
                    Ok(Ty::List(Elem::nested(elem)?))
                }
                Ty::Record(_) => Err(not_yet("list of structural records")),
                // A sized element keeps its store rule: every element store
                // is the range-checked sized store, never a widened element.
                Ty::Sized(width) => Ok(Ty::List(Elem::Sized(width))),
                Ty::Modular(width) => Ok(Ty::List(Elem::Modular(width))),
                Ty::Saturating(width) => Ok(Ty::List(Elem::Saturating(width))),
                Ty::Bits(width) => Ok(Ty::List(Elem::Bits(width))),
                Ty::None => Err(not_yet("list of none")),
                Ty::Set(_) => Err(not_yet("list of sets")),
                Ty::Map(..) => Err(not_yet("list of maps")),
                // A tensor element is the by-value family handle: the cell
                // shares the source tensor's storage and a store retains it.
                Ty::Tensor(element) => Ok(Ty::List(Elem::Tensor(element))),
                Ty::Vector(..) => Err(not_yet("list of vectors")),
                Ty::Matrix(..) => Err(not_yet("list of matrices")),
                Ty::Func(_) => Err(not_yet("list of function values")),
                Ty::Range => Err(not_yet("list of ranges")),
            }
        }
        // A set is the list storage under the set contract (`add` unique,
        // `delete` by value), so only a scalar element class is carried.
        Type::Set(inner) if is_ranged(types, *inner) => Err(not_yet("set of ranged integers")),
        Type::Set(inner) => match classify(types, *inner)? {
            Ty::WideInt => Err(not_yet("set of wide inferred integers")),
            Ty::BigInt => Err(not_yet("set of unbounded integers")),
            Ty::Int => Ok(Ty::Set(Elem::Int)),
            Ty::Char => Err(not_yet("set of characters")),
            Ty::Text => Ok(Ty::Set(Elem::Text)),
            Ty::Regex => Err(not_yet("set of regex values")),
            Ty::Match => Err(not_yet("set of regex match values")),
            Ty::Bool => Ok(Ty::Set(Elem::Bool)),
            Ty::Float => Ok(Ty::Set(Elem::Float)),
            Ty::Float32 => Err(not_yet("set of f32")),
            Ty::Modular(width) => Ok(Ty::Set(Elem::Modular(width))),
            Ty::Bits(_) => Err(not_yet("set of raw bits")),
            Ty::List(_) => Err(not_yet("set of lists")),
            Ty::Set(_) => Err(not_yet("set of sets")),
            Ty::Class(_) => Err(not_yet("set of genus")),
            Ty::Record(_) => Err(not_yet("set of structural records")),
            Ty::Sized(_) => Err(not_yet("set of sized integers")),
            Ty::Saturating(_) => Err(not_yet("set of saturating words")),
            Ty::Opt(_) => Err(not_yet("set of optionals")),
            Ty::Decimal => Err(not_yet("set of decimals")),
            Ty::None => Err(not_yet("set of none")),
            Ty::Map(..) => Err(not_yet("set of maps")),
            Ty::Tensor(_) => Err(not_yet("set of tensors")),
            Ty::Vector(..) => Err(not_yet("set of vectors")),
            Ty::Matrix(..) => Err(not_yet("set of matrices")),
            Ty::Func(_) => Err(not_yet("set of function values")),
            Ty::Range => Err(not_yet("set of ranges")),
            Ty::Value => Err(not_yet("set of valor values")),
        },
        // Text-keyed tables with dynamic values are represented by the tagged
        // tree itself; the static map families below continue to support int/text.
        Type::Map(key, value) if is_ranged(types, *key) || is_ranged(types, *value) => {
            Err(not_yet("map with a ranged integer key or value"))
        }
        Type::Map(key, value) => {
            let key_class = classify(types, *key)?;
            let value_class = classify(types, *value)?;
            if key_class == Ty::Text && value_class == Ty::Value {
                Ok(Ty::Value)
            } else {
                let k = map_elem(key_class)
                    .ok_or_else(|| not_yet("map with a key class outside int/text"))?;
                let v = map_elem(value_class)
                    .ok_or_else(|| not_yet("map with a value class outside int/text"))?;
                Ok(Ty::Map(k, v))
            }
        }
        Type::Tensor(element, _) if is_ranged(types, *element) => {
            Err(not_yet("tensor of ranged integers"))
        }
        Type::Tensor(element, _) => {
            let class = classify(types, *element)
                .map_err(|_| not_yet("tensor element type outside the C carrier family"))?;
            let element = if let Some(def_id) = struct_genus_id(types, *element) {
                (class == Ty::Class(def_id)).then_some(TensorElem::Class(def_id.0))
            } else {
                tensor_elem(class)
            }
            .ok_or_else(|| not_yet("tensor element type outside the C carrier family"))?;
            Ok(Ty::Tensor(element))
        }
        Type::Vector(element, width) if is_ranged(types, *element) => {
            Err(not_yet("vector of ranged integers"))
        }
        Type::Vector(element, width) => {
            let element = classify(types, *element)
                .ok()
                .and_then(vector_elem)
                .ok_or_else(|| not_yet("vector element type outside the C carrier family"))?;
            let width = vector_width(types.table, *width)
                .filter(|width| *width > 0)
                .ok_or_else(|| not_yet("vector width outside the fixed C carrier family"))?;
            Ok(Ty::Vector(element, width))
        }
        Type::Matrix(element, shape) if is_ranged(types, *element) => {
            Err(not_yet("matrix of ranged integers"))
        }
        Type::Matrix(element, shape) => {
            let element = classify(types, *element)
                .ok()
                .and_then(tensor_elem)
                .filter(|elem| matches!(elem, TensorElem::Float | TensorElem::Float32))
                .ok_or_else(|| not_yet("matrix element type outside the C carrier family"))?;
            let (rows, columns) = matrix_shape(types.table, *shape)
                .ok_or_else(|| not_yet("matrix shape outside the fixed C carrier family"))?;
            Ok(Ty::Matrix(element, rows, columns))
        }
        Type::Rational => Err(not_yet("rational type")),
        Type::Sparse(..) => Err(not_yet("sparsa type")),
        Type::TensorEdgePolicy(_) => Err(not_yet("tensor edge policy type")),
        // The stored interval is the by-value `faber_range` carrier, whose
        // cells are signed 64-bit, so only the plain integer element admits.
        Type::Range(element, _) if is_ranged(types, *element) => {
            Err(not_yet("range of ranged integers"))
        }
        Type::Range(element, _) => match classify(types, *element)? {
            Ty::Int => Ok(Ty::Range),
            _ => Err(not_yet("range element outside the C integer carrier")),
        },
        // An enumeration is a genus-shaped value: a tagged pointer.
        Type::Struct(def_id) | Type::Enum(def_id) => Ok(Ty::Class(*def_id)),
        Type::Record(fields) => {
            for field in fields.values() {
                if is_ranged(types, *field) {
                    return Err(not_yet("record field of ranged integers"));
                }
                classify(types, *field)?;
            }
            Ok(Ty::Record(ty.0))
        }
        Type::Union(members) if members.len() == 2 => {
            let none = members
                .iter()
                .copied()
                .find(|member| matches!(types.get(*member), Type::Primitive(Primitive::None)));
            if let Some(none) = none
                && let Some(value) = members.iter().copied().find(|member| *member != none)
                && let Some(inner) = Inner::from_ty(classify(types, value)?)
            {
                return Ok(Ty::Opt(inner));
            }
            Err(not_yet("union type"))
        }
        Type::Option(inner)
            if radix_types::effective_instans_precision(types.table, *inner).is_some() =>
        {
            Err(not_yet("optional instant type"))
        }
        Type::Option(inner) if is_ranged(types, *inner) => Err(not_yet("optional ranged integer")),
        Type::Option(inner) => match Inner::from_ty(classify(types, *inner)?) {
            Some(inner) => Ok(Ty::Opt(inner)),
            None => Err(not_yet("unsupported optional payload")),
        },
        // A function value is a C function pointer. Its signature is validated
        // now (the C spelling needs the emitter), and the id lets a mismatched
        // signature fail a store check.
        Type::Func(sig) => classify_func(types, sig, ty.0),
        Type::Param(symbol) => {
            if let Some((_, replacement)) = types
                .subst
                .and_then(|subst| subst.iter().find(|(name, _)| name == symbol))
            {
                classify(types, *replacement)
            } else {
                Err(not_yet("generic type"))
            }
        }
        Type::Applied(base, args) => {
            let base = peel_alias(types.table, *base);
            if let Type::Struct(base_id) = types.get(base)
                && types.instances.is_generic(*base_id)
            {
                let mut concrete = Vec::with_capacity(args.len());
                for arg in args {
                    let AppliedArg::Type(arg) = arg else {
                        return Err(not_yet("generic genus application"));
                    };
                    concrete.push(substitute_param(types, *arg));
                }
                let key = InstanceKey {
                    base: *base_id,
                    args: concrete,
                };
                return types
                    .instances
                    .get(&key)
                    .map(Ty::Class)
                    .ok_or_else(|| not_yet("generic genus application"));
            }
            Err(not_yet("generic type"))
        }
        other => Err(not_yet(describe(other))),
    }
}

/// Resolve one application argument under the active substitution.
///
/// Only a top-level type parameter is replaced, by an already existing arena ID; a
/// nested parameterized argument keeps its `Param` and so cannot match a recorded
/// instance. This neither interns nor rewrites semantic types.
fn substitute_param(types: TypeView<'_>, id: TypeId) -> TypeId {
    let id = peel_alias(types.table, id);
    match types.get(id) {
        Type::Param(symbol) => types
            .subst
            .and_then(|subst| subst.iter().find(|(name, _)| name == symbol))
            .map_or(id, |(_, replacement)| peel_alias(types.table, *replacement)),
        _ => id,
    }
}

/// Validate a function-value signature and retain its original `Type::Func` ID.
///
/// Generic, alternate-exit, async, and generator signatures are rejected. Parameter
/// and return representations must classify; hidden arena parameters and the final
/// C declarator are decided later by the emitter. The raw ID remains table-local.
/// Parameters go straight through `classify`, not `classify_ref`, so function values
/// do not inherit the separate scalar-reference parameter path used by declarations.
///
/// # Errors
/// Rejects unsupported signature effects and propagates parameter/result class
/// rejections. This helper does not check defaults, argument markers, or call arity.
fn classify_func<'a>(types: TypeView<'a>, sig: &FuncSig, id: u32) -> Result<Ty, CodegenError> {
    if !sig.type_params.is_empty() || sig.err.is_some() || sig.is_async || sig.is_generator {
        return Err(not_yet("function value outside the subset"));
    }
    for param in &sig.params {
        classify(types, param.ty)?;
    }
    returns(types, sig.ret)?;
    Ok(Ty::Func(id))
}

/// Determine whether a parameter needs a pointer to the caller's stored cell.
///
/// `Some(class)` describes the pointee, not the C pointer itself. `None` means an
/// ordinary/copy parameter, or a list/text/genus reference (including optional
/// genera) whose existing pointer already supplies its representation. A `mut`
/// tensor reference is `Some(Ty::Tensor(_))`: its handle is a by-value struct, so
/// the callee needs a pointer to the caller's handle for a whole rebind to reach
/// back. `ref` and `own` tensor references stay by value. Alias wrappers are
/// followed recursively.
/// This does not verify that a call supplies the required access marker, or request
/// a C declaration. It must precede ordinary classification at signature boundaries:
/// passing the same scalar reference straight to `classify` would reject it.
///
/// # Errors
/// Propagates classification failures for a noncopy reference's inner type.
///
/// # Panics
/// Panics if a visited type ID is outside `types`.
pub(crate) fn classify_ref<'a>(
    types: impl IntoTypeView<'a>,
    ty: TypeId,
) -> Result<Option<Ty>, CodegenError> {
    let types = types.into_type_view();
    match types.get(ty) {
        Type::Alias(_, inner) => classify_ref(types, *inner),
        Type::Ref(SemanticMutability::Copy, _) => Ok(None),
        Type::Ref(SemanticMutability::Mutable, inner) => match classify(types, *inner)? {
            // A `mut` tensor parameter points at the caller's handle, so a whole
            // rebind in the callee is visible there while old aliases keep the
            // storage they already named.
            tensor @ Ty::Tensor(_) => Ok(Some(tensor)),
            Ty::List(_)
            | Ty::Matrix(..)
            | Ty::Class(_)
            | Ty::Opt(Inner::Class(_))
            | Ty::Text
            | Ty::Regex => Ok(None),
            class => Ok(Some(class)),
        },
        Type::Ref(_, inner) => match classify(types, *inner)? {
            Ty::List(_)
            | Ty::Tensor(_)
            | Ty::Matrix(..)
            | Ty::Class(_)
            | Ty::Opt(Inner::Class(_))
            | Ty::Text
            | Ty::Regex => Ok(None),
            class => Ok(Some(class)),
        },
        _ => Ok(None),
    }
}

/// Probe the class of a read after removing aliases and all reference wrappers.
///
/// Used to compare a read's analyzed type with an optional's payload when analysis
/// has proved presence. This routine itself proves no guard: `None` merely means
/// classification failed, with its diagnostic intentionally discarded.
///
/// # Panics
/// Panics if a visited type ID is outside `types`.
pub(crate) fn read_class(types: &TypeTable, ty: TypeId) -> Option<Ty> {
    match types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => read_class(types, *inner),
        _ => classify(types, ty).ok(),
    }
}

/// Classify a function result, distinguishing no C result from a bare none value.
///
/// `Ok(None)` covers vacuum, nihil, and never after alias expansion; it selects a
/// C `void` result. A nihil *value* still has `Ty::None` when classified normally.
/// `Some` is the result's stored class, not evidence that a body actually returns.
///
/// # Errors
/// Propagates unsupported result-type classifications.
///
/// # Panics
/// Panics if a visited type ID is outside `types`.
pub(crate) fn returns<'a>(
    types: impl IntoTypeView<'a>,
    ty: TypeId,
) -> Result<Option<Ty>, CodegenError> {
    let types = types.into_type_view();
    match types.get(ty) {
        Type::Alias(_, inner) => returns(types, *inner),
        // `→ none` names a function that returns nothing, and `→ never` one
        // that does not return at all (its body panics or traps); a use of
        // either result as a value is rejected where it is used.
        Type::Primitive(Primitive::Void | Primitive::None | Primitive::Never) => Ok(None),
        _ => classify(types, ty).map(Some),
    }
}

/// Test whether a class directly contains a module-local genus declaration.
///
/// Covers genus cells and optional/collection payloads. Imported-call signature
/// checks use this to avoid naming a C struct absent from the importing translation
/// unit. Function signature IDs are not traversed here; `Ty::Func` returns `false`.
pub(crate) fn mentions_genus(class: Ty) -> bool {
    match class {
        Ty::WideInt => false,
        Ty::Class(_) => true,
        Ty::Opt(inner) => mentions_genus(inner.ty()),
        Ty::List(elem) | Ty::Set(elem) => elem_mentions_genus(elem),
        Ty::Map(key, value) => elem_mentions_genus(key) || elem_mentions_genus(value),
        Ty::Int
        | Ty::Char
        | Ty::Decimal
        | Ty::BigInt
        | Ty::Sized(_)
        | Ty::Modular(_)
        | Ty::Saturating(_)
        | Ty::Bits(_)
        | Ty::Text
        | Ty::Value
        | Ty::Regex
        | Ty::Match
        | Ty::Bool
        | Ty::Float
        | Ty::Float32
        | Ty::Tensor(_)
        | Ty::Vector(..)
        | Ty::Matrix(..)
        | Ty::Record(_)
        | Ty::None
        | Ty::Range
        | Ty::Func(_) => false,
    }
}

/// Whether an element class names a genus anywhere in its payload: a nested
/// list cell carries the inner family's pointer, so a genus beneath the
/// nesting still names a struct this translation unit must declare.
fn elem_mentions_genus(elem: Elem) -> bool {
    match elem {
        Elem::Class(_) => true,
        Elem::Nested(packed) => Elem::unpack(packed).is_some_and(elem_mentions_genus),
        _ => false,
    }
}

fn vector_width(types: &TypeTable, index: radix_types::IndexId) -> Option<u8> {
    let index = match types.get_index(index) {
        IndexExpr::Tuple(dimensions) if dimensions.len() == 1 => dimensions[0],
        IndexExpr::Tuple(_) | IndexExpr::Unspecified => return None,
        _ => index,
    };
    let width = radix_types::evaluate_index_dimension(index, types).ok()??;
    u8::try_from(width).ok()
}

fn matrix_shape(types: &TypeTable, shape: radix_types::IndexId) -> Option<(u8, u8)> {
    let IndexExpr::Tuple(axes) = types.get_index(shape) else {
        return None;
    };
    let [rows, columns] = axes.as_slice() else {
        return None;
    };
    let rows = radix_types::evaluate_index_dimension(*rows, types).ok()??;
    let columns = radix_types::evaluate_index_dimension(*columns, types).ok()??;
    let rows = u8::try_from(rows).ok()?;
    let columns = u8::try_from(columns).ok()?;
    let cells = usize::from(rows).checked_mul(usize::from(columns))?;
    (rows > 0 && columns > 0 && cells <= 256).then_some((rows, columns))
}

fn struct_genus_id(types: TypeView<'_>, mut type_id: TypeId) -> Option<DefId> {
    loop {
        match types.get(type_id) {
            Type::Alias(_, inner) => type_id = *inner,
            Type::Struct(def_id) => return Some(*def_id),
            _ => return None,
        }
    }
}

fn tensor_elem(class: Ty) -> Option<TensorElem> {
    match class {
        Ty::Bool => Some(TensorElem::Bool),
        Ty::Int => Some(TensorElem::Int),
        Ty::Float => Some(TensorElem::Float),
        Ty::Float32 => Some(TensorElem::Float32),
        Ty::Sized(width) => Some(TensorElem::Sized(width)),
        Ty::Modular(width) => Some(TensorElem::Modular(width)),
        Ty::Bits(width) => Some(TensorElem::Bits(width)),
        Ty::Opt(Inner::Int) => Some(TensorElem::Opt),
        _ => None,
    }
}

fn vector_elem(class: Ty) -> Option<TensorElem> {
    // Optional payloads have a tensor carrier family but no fixed vector one.
    match tensor_elem(class) {
        Some(TensorElem::Opt) => None,
        other => other,
    }
}

/// Element classes that have a concrete C tensor carrier family.
///
/// This is deliberately narrower than `Elem`: tensors do not inherit text or general genus
/// collection storage merely because those types have list families. A plain struct genus has its
/// own opaque pointer family for fixed-layout byte decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TensorElem {
    /// Boolean cell, stored as C `bool`.
    Bool,
    /// Signed 64-bit integer cell.
    Int,
    /// Binary64 float cell.
    Float,
    /// Binary32 float cell.
    Float32,
    /// Fixed-width checked integer cell.
    Sized(IntWidth),
    /// Fixed-width modular integer cell.
    Modular(IntWidth),
    /// Unsigned raw-bits cell.
    Bits(BitsWidth),
    /// Nullable signed 64-bit integer cell (`numerus ∪ nihil`), stored as the
    /// shared `faber_opt_i64` struct so every none cell is one absent flag.
    Opt,
    /// A plain fixed-layout genus pointer, admitted only for byte-decoded record tensors.
    Class(u32),
}

impl TensorElem {
    /// Canonical family identity for classes with the same C storage type and suffix.
    /// Checked and modular words share a family; their distinct store policy is not a carrier.
    pub(crate) fn family(self) -> Self {
        match self {
            Self::Modular(width) => Self::Sized(width),
            other => other,
        }
    }

    /// The semantic element class stored by this tensor carrier family.
    pub(crate) fn ty(self) -> Ty {
        match self {
            Self::Bool => Ty::Bool,
            Self::Int => Ty::Int,
            Self::Float => Ty::Float,
            Self::Float32 => Ty::Float32,
            Self::Sized(width) => Ty::Sized(width),
            Self::Modular(width) => Ty::Modular(width),
            Self::Bits(width) => Ty::Bits(width),
            Self::Opt => Ty::Opt(Inner::Int),
            Self::Class(def_id) => Ty::Class(DefId(def_id)),
        }
    }

    /// C family suffix matching the runtime's `FABER_TENSOR(NAME, ELEM)` invocation.
    pub(crate) fn marker(self) -> String {
        match self {
            Self::Bool => "bool".to_owned(),
            Self::Int => "i64".to_owned(),
            Self::Float => "f64".to_owned(),
            Self::Float32 => "f32".to_owned(),
            Self::Sized(width) | Self::Modular(width) => width.marker().to_owned(),
            Self::Bits(width) => width.faber_marker().into_owned(),
            Self::Opt => "opt_i64".to_owned(),
            Self::Class(def_id) => format!("genus_{def_id}"),
        }
    }

    /// Element C cell spelling used by the family macro.
    pub(crate) fn c_type(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int64_t",
            Self::Float => "double",
            Self::Float32 => "float",
            Self::Sized(width) | Self::Modular(width) => width.c_type(),
            Self::Bits(width) => int_width_of_bits(width).c_type(),
            // The optional-int struct shares the scalar-optional representation.
            Self::Opt => "faber_opt_i64",
            // The tensor helper is emitted before the genus forward declarations; `void *`
            // keeps the opaque row handle legal there and converts back at element reads.
            Self::Class(_) => "void *",
        }
    }

    /// A valid C zero value for one cell of this carrier family.
    ///
    /// A scalar cell zeroes as `0`; the optional struct needs a compound
    /// literal, because C has no cast from an integer to a struct type.
    pub(crate) fn zero_cell(self) -> &'static str {
        match self {
            Self::Opt => "(faber_opt_i64){0}",
            _ => "0",
        }
    }

    /// Encode this family into a list element's packed payload.
    ///
    /// The encoding keeps checked/modular/raw-bit widths distinct, so a
    /// decoded `Elem::Tensor` names the same read class it was built from.
    fn code(self) -> u32 {
        let width_code = |width: IntWidth| match width {
            IntWidth::I8 => 0,
            IntWidth::I16 => 1,
            IntWidth::I32 => 2,
            IntWidth::U8 => 3,
            IntWidth::U16 => 4,
            IntWidth::U32 => 5,
            IntWidth::U64 => 6,
        };
        let bits_code = |width: BitsWidth| match width {
            BitsWidth::B8 => 0,
            BitsWidth::B16 => 1,
            BitsWidth::B32 => 2,
            BitsWidth::B64 | BitsWidth::Width(_) => 3,
        };
        match self {
            Self::Bool => 0,
            Self::Int => 1,
            Self::Float => 2,
            Self::Float32 => 3,
            Self::Sized(width) => 4 + width_code(width),
            Self::Modular(width) => 11 + width_code(width),
            Self::Bits(width) => 18 + bits_code(width),
            Self::Opt => 22,
            Self::Class(def_id) => 23_u32.saturating_add(def_id),
        }
    }

    /// Decode a payload [`Self::code`] wrote. `None` on a byte pattern no
    /// constructor in this module writes.
    fn from_code(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Bool),
            1 => Some(Self::Int),
            2 => Some(Self::Float),
            3 => Some(Self::Float32),
            4..=10 => Elem::width_from(raw - 4).map(Self::Sized),
            11..=17 => Elem::width_from(raw - 11).map(Self::Modular),
            18..=21 => Elem::bits_from(raw - 18).map(Self::Bits),
            22 => Some(Self::Opt),
            genus if genus >= 23 => Some(Self::Class(genus - 23)),
            _ => None,
        }
    }
}

/// Return the storage precision rank for an instant type: seconds through nanoseconds.
///
/// The stored instant carrier is an epoch nanosecond count; the rank controls parsing and
/// coarser-precision comparisons. Type aliases are transparent by the shared type query.
pub(crate) fn instans_precision(types: &TypeTable, ty: TypeId) -> Option<u8> {
    use radix_types::InstansPrecisionRank;

    match radix_types::effective_instans_precision(types, ty)? {
        InstansPrecisionRank::Seconds => Some(0),
        InstansPrecisionRank::Millis => Some(1),
        InstansPrecisionRank::Micros => Some(2),
        InstansPrecisionRank::Nanos => Some(3),
    }
}

pub(crate) fn is_single_scalar_text(types: &TypeTable, ty: &Type) -> bool {
    matches!(
        ty,
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), IndexExpr::Literal(1))
    )
}

/// Choose a static construct label for a type rejected by classification.
///
/// This is diagnostic identity text, not a supported-type inventory: some cases
/// describe types that another, more specific classification branch accepts. The
/// labels are broad fallback descriptions, not localized messages or an exhaustive
/// explanation of which component of a compound type failed.
fn describe(ty: &Type) -> &'static str {
    match ty {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            "float width other than f64"
        }
        Type::Primitive(Primitive::Void) => "value-less type",
        Type::Primitive(Primitive::Match) => "regex match type",
        Type::Primitive(Primitive::Ascii) => "ascii text type",
        Type::Primitive(Primitive::Bytes) => "byte buffer type",
        Type::Primitive(Primitive::Json | Primitive::Value) => "json or data value type",
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => "time instant type",
        Type::Primitive(Primitive::Unknown) => "unknown (ignotum) type",
        Type::Primitive(Primitive::None | Primitive::Never) => "null or never type",
        // Unbounded integers need an arena-backed arbitrary-precision runtime
        // representation; the fixed-width exact carrier cannot stand in for one.
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => "unbounded integer type (inf)",
        Type::SizedNumeric(..) => "sized integer type",
        Type::ModularWord(_) | Type::SaturatingWord(_) | Type::PolicyFloat(..) => {
            "wrapping, saturating, or policy numeric type"
        }
        Type::Map(..) | Type::Ledger(..) => "map type",
        Type::Tensor(..) => "tensor type",
        Type::Vector(..) => "vector type",
        Type::Matrix(..) => "matrix type",
        Type::Sparse(..) => "sparsa type",
        Type::TensorEdgePolicy(_) => "tensor edge policy type",
        Type::BoundedString { .. } | Type::BoundedAscii { .. } => "bounded text type",
        Type::BoundedBytes { .. } => "bounded byte buffer type",
        Type::Record(_) => "record type",
        Type::Promise(_) | Type::PromiseFailable(..) | Type::Cursor(_) | Type::AsyncCursor(..) => {
            "async or generator type"
        }
        Type::Atomic(_) => "atomic type",
        Type::Bits(_) => "raw-bits type",
        Type::Intersection(_) => "intersection type",
        Type::Set(_) => "set type",
        Type::Queue(_) | Type::BoundedQueue { .. } | Type::Stack(_) | Type::BoundedStack { .. } => {
            "queue or stack type"
        }
        Type::Interface(_) => "interface type",
        Type::Option(_) => "optional (nullable) type",
        Type::Union(_) => "union type",
        Type::Tuple(_) => "tuple type",
        Type::Func(_) => "function value type",
        Type::Param(_) | Type::Applied(..) => "generic type",
        _ => "type outside the scalar subset",
    }
}

#[cfg(test)]
#[path = "ty_test.rs"]
mod ty_test;
