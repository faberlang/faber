//! Private representation classification, physical aggregate layouts, and neutral runtime imports.
//!
//! Layout metadata stays private to `radix-lir-lower`. The emitted [`radix_lir::Program`] carries
//! only schema-1 stack-slot sizes, alignments, byte offsets, and explicit `faber-rt-v1` imports.

use crate::{LowerError, ScalarInfo, ScalarPolicy, classify_scalar_type, refuse};
pub(crate) use radix_abi::{
    ARRAY_OPTION_ARG_MAX as RT_ARRAY_OPT_ARG_MAX, ARRAY_OPTION_ARG_MIN as RT_ARRAY_OPT_ARG_MIN,
    ARRAY_OPTION_FIRST as RT_ARRAY_OPT_FIRST, ARRAY_OPTION_INDEX as RT_ARRAY_OPT_INDEX,
    ARRAY_OPTION_LAST as RT_ARRAY_OPT_LAST, ARRAY_OPTION_REMOVE_FIRST as RT_ARRAY_OPT_REMOVE_FIRST,
    ARRAY_OPTION_REMOVE_LAST as RT_ARRAY_OPT_REMOVE_LAST,
    ARRAY_RANGE_DROP_FIRST as RT_ARRAY_RANGE_DROP_FIRST, ARRAY_RANGE_SLICE as RT_ARRAY_RANGE_SLICE,
    ARRAY_RANGE_TAKE as RT_ARRAY_RANGE_TAKE, ARRAY_RANGE_TAKE_LAST as RT_ARRAY_RANGE_TAKE_LAST,
};
use radix_abi::{
    SYMBOL_ARENA_ALLOC, SYMBOL_ARENA_DETACH, SYMBOL_ARENA_ENTER, SYMBOL_ARENA_PROMOTE,
    SYMBOL_ARENA_RELEASE, SYMBOL_ARGUMENTS, SYMBOL_ARRAY_APPEND_IMM, SYMBOL_ARRAY_COMPARE,
    SYMBOL_ARRAY_CONTAINS, SYMBOL_ARRAY_DUPLICATE, SYMBOL_ARRAY_EXTEND, SYMBOL_ARRAY_GET,
    SYMBOL_ARRAY_IS_EMPTY, SYMBOL_ARRAY_LENGTH, SYMBOL_ARRAY_NEW, SYMBOL_ARRAY_OPT_OUT,
    SYMBOL_ARRAY_PUSH, SYMBOL_ARRAY_RANGE, SYMBOL_ARRAY_REVERSE, SYMBOL_ARRAY_REVERSE_IN_PLACE,
    SYMBOL_ARRAY_SET, SYMBOL_ARRAY_SORT, SYMBOL_ARRAY_SORT_BY_KEYS, SYMBOL_ARRAY_SUM,
    SYMBOL_ARRAY_SUM_F64, SYMBOL_ARRAY_SUM_WIDE, SYMBOL_ASCII_EQ, SYMBOL_ASCII_FROM_TEXT,
    SYMBOL_ASCII_NE, SYMBOL_BOUNDED_ARRAY_TRAP, SYMBOL_BYTES_FROM_TEXT, SYMBOL_CALL_ENTER,
    SYMBOL_CALL_LEAVE, SYMBOL_CHAR_CLASS, SYMBOL_CLI_DISPATCH, SYMBOL_CLI_ENTRY_RECORD,
    SYMBOL_CLI_HELP, SYMBOL_CLI_RECORD_FIELD_ARRAY, SYMBOL_CLI_RECORD_FIELD_BITS,
    SYMBOL_CLI_RECORD_FIELD_BYTES, SYMBOL_CLI_RECORD_FIELD_OPT_BITS,
    SYMBOL_CLI_RECORD_FIELD_OPT_TAG, SYMBOL_CLI_RECORD_FIELD_TAG, SYMBOL_CLI_SUBCOMMAND_RECORD,
    SYMBOL_CONVERSION_FAULT_TEXT, SYMBOL_ELIGIBILITY_ENTER, SYMBOL_ELIGIBILITY_EXIT,
    SYMBOL_FORMAT_DEC_SPEC, SYMBOL_FORMAT_FLOAT_SPEC, SYMBOL_FORMAT_INF_SPEC,
    SYMBOL_FORMAT_INT_SPEC, SYMBOL_FORMAT_TEXT_SPEC, SYMBOL_LAST_REGEX_ERROR, SYMBOL_LEDGER_EQ,
    SYMBOL_LEDGER_NEW, SYMBOL_LIST_TO_SET, SYMBOL_MAP_CONTAINS, SYMBOL_MAP_DELETE,
    SYMBOL_MAP_DUPLICATE, SYMBOL_MAP_EQ, SYMBOL_MAP_GET, SYMBOL_MAP_GET_OPT_OUT,
    SYMBOL_MAP_IS_EMPTY, SYMBOL_MAP_KEYS, SYMBOL_MAP_LENGTH, SYMBOL_MAP_NEW, SYMBOL_MAP_PUT,
    SYMBOL_MAP_TEXT, SYMBOL_MAP_VALUES, SYMBOL_MATCH_END, SYMBOL_MATCH_GROUP, SYMBOL_MATCH_NAMED,
    SYMBOL_MATCH_START, SYMBOL_MATCH_TEXT, SYMBOL_PARSE_STATUS, SYMBOL_POW_F64,
    SYMBOL_PRODUCER_FAIL, SYMBOL_PRODUCER_FINISH, SYMBOL_PRODUCER_NEXT, SYMBOL_PRODUCER_START,
    SYMBOL_PRODUCER_YIELD, SYMBOL_PROVIDER_CALL, SYMBOL_PROVIDER_CALL_F64_OR,
    SYMBOL_PROVIDER_CALL_I1_OR, SYMBOL_PROVIDER_CALL_I64_OR, SYMBOL_PROVIDER_CALL_TEXT_OR,
    SYMBOL_READ_ALL, SYMBOL_REGEX_FIND, SYMBOL_REGEX_FIND_ALL, SYMBOL_REGEX_FROM_TEXT,
    SYMBOL_REGEX_GET_TEXT, SYMBOL_REGEX_LITERAL_1_PTR_TO_PTR, SYMBOL_REGEX_MATCHES,
    SYMBOL_REGEX_REPLACE, SYMBOL_REGEX_REPLACE_EACH, SYMBOL_REGEX_SPLIT, SYMBOL_SERMO_FAILED,
    SYMBOL_SERMO_FAULT_MESSAGE, SYMBOL_SERMO_FAULT_RECORD, SYMBOL_SERMO_INTEGER_STATUS,
    SYMBOL_SERMO_MATERIALIZE_INTEGER, SYMBOL_SERMO_MATERIALIZE_TEXT,
    SYMBOL_SERMO_MATERIALIZE_VALOR, SYMBOL_SERMO_OPEN, SYMBOL_SERMO_OPEN_HANDLER,
    SYMBOL_SERMO_RELEASE_STORAGE, SYMBOL_SERMO_SET_HANDLER_ERROR, SYMBOL_SERMO_SET_HANDLER_REPLY,
    SYMBOL_SERMO_SET_OPENER, SYMBOL_SERMO_TEXT, SYMBOL_SET_ADD, SYMBOL_SET_ALGEBRA,
    SYMBOL_SET_CONTAINS, SYMBOL_SET_DELETE, SYMBOL_SET_DISPLAY_TOKENS, SYMBOL_SET_DUPLICATE,
    SYMBOL_SET_NEW, SYMBOL_SET_SUBSET, SYMBOL_TEXT_BITS, SYMBOL_TEXT_BYTE_LEN,
    SYMBOL_TEXT_BYTES_LIST, SYMBOL_TEXT_CMP, SYMBOL_TEXT_CONCAT, SYMBOL_TEXT_CONTAINS,
    SYMBOL_TEXT_DEBUG, SYMBOL_TEXT_DUPLICATE, SYMBOL_TEXT_ENDS_WITH, SYMBOL_TEXT_EQ,
    SYMBOL_TEXT_ESCAPE, SYMBOL_TEXT_F32, SYMBOL_TEXT_F64, SYMBOL_TEXT_FIND, SYMBOL_TEXT_FROM_ASCII,
    SYMBOL_TEXT_FROM_BYTES, SYMBOL_TEXT_I1, SYMBOL_TEXT_I64, SYMBOL_TEXT_INDEX,
    SYMBOL_TEXT_INDEX_OPT, SYMBOL_TEXT_IS_EMPTY, SYMBOL_TEXT_JOIN_LIST, SYMBOL_TEXT_LENGTH,
    SYMBOL_TEXT_LOWERCASE, SYMBOL_TEXT_NE, SYMBOL_TEXT_NONE, SYMBOL_TEXT_PARSE_F64_STATUS,
    SYMBOL_TEXT_PARSE_I64_STATUS, SYMBOL_TEXT_PARSE_U64_STATUS, SYMBOL_TEXT_REPLACE,
    SYMBOL_TEXT_SLICE, SYMBOL_TEXT_SLICE_BYTES, SYMBOL_TEXT_SLICE_FROM, SYMBOL_TEXT_SPLIT,
    SYMBOL_TEXT_STARTS_WITH, SYMBOL_TEXT_TRIM, SYMBOL_TEXT_TUPLE_PREFIX, SYMBOL_TEXT_UPPERCASE,
    SYMBOL_TEXT_WIDE, SYMBOL_TRAP, SYMBOL_TRAP_CONVERSION_STATUS, SYMBOL_TRAP_FLOAT_STORE,
    SYMBOL_TRAP_STORE, SYMBOL_TRAP_STORE_WIDE, SYMBOL_VALOR_ARRAY, SYMBOL_VALOR_ASCII,
    SYMBOL_VALOR_DISPLAY, SYMBOL_VALOR_F64, SYMBOL_VALOR_GET_F64_OR, SYMBOL_VALOR_GET_I1_OR,
    SYMBOL_VALOR_GET_I64_OR, SYMBOL_VALOR_GET_MAP_OR, SYMBOL_VALOR_GET_TEXT_OR, SYMBOL_VALOR_I1,
    SYMBOL_VALOR_I64, SYMBOL_VALOR_IS, SYMBOL_VALOR_MAP, SYMBOL_VALOR_NIHIL, SYMBOL_VALOR_OCTETI,
    SYMBOL_VALOR_TEXT, SYMBOL_WIDE_BITS_BINOP, SYMBOL_WIDE_BITS_NOT, SYMBOL_WIDE_BITS_SHIFT,
    SYMBOL_WIDE_HI, SYMBOL_WIDE_LIMBS_BINOP, SYMBOL_WIDE_LIMBS_CMP, SYMBOL_WIDE_LIMBS_CMP_FLOAT,
    SYMBOL_WIDE_LIMBS_FORMAT, SYMBOL_WIDE_LIMBS_FROM_DEC, SYMBOL_WIDE_LIMBS_FROM_FLOAT,
    SYMBOL_WIDE_LIMBS_FROM_I64, SYMBOL_WIDE_LIMBS_FROM_I128, SYMBOL_WIDE_LIMBS_FROM_U64,
    SYMBOL_WIDE_LIMBS_PARSE, SYMBOL_WIDE_LIMBS_REINTERPRET, SYMBOL_WIDE_LIMBS_STORE,
    SYMBOL_WIDE_LIMBS_TEXT, SYMBOL_WIDE_LIMBS_TO_FLOAT, SYMBOL_WIDE_LIMBS_TO_NARROW_STORE,
    SYMBOL_WIDE_LIMBS_UNOP, VALUE_KIND_F32, VALUE_KIND_F64, VALUE_KIND_I1, VALUE_KIND_I8,
    VALUE_KIND_I16, VALUE_KIND_I32, VALUE_KIND_I64, VALUE_KIND_PTR, VALUE_KIND_TEXT, VALUE_KIND_U8,
    VALUE_KIND_U16, VALUE_KIND_U32, VALUE_KIND_U64, VALUE_KIND_VALOR,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_lir::{CallConv, DataId, DataObject, Import, ImportId, Sig, Ty};
use radix_mir::generic::{
    ExistingTypeIndex, MirGenericBindings, MirShapeBindings,
    instantiate_existing_generic_type_with_index,
};
use radix_mir::{
    MirIntrinsic, MirProgram, MirStatementKind, MirStructLayout, MirType, MirValidationContext,
    resolve_struct_layout,
};
use radix_types::{AppliedArg, IndexExpr, NumericWidth, Primitive, Type, TypeId};
use std::collections::{HashMap, HashSet};

/// Safety ceiling for a single inline physical stack layout (1 MiB).
pub(crate) const MAX_PHYSICAL_LAYOUT_BYTES: u32 = 1024 * 1024;

/// Maximum alias-peeling depth to guard against cyclic type aliases.
const MAX_ALIAS_DEPTH: usize = 64;

/// Static/runtime pointer-carried handle family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HandleKind {
    /// UTF-8 text handle pointing to `[len: i64 (LE), utf8_bytes...]`.
    Text,
    /// NUL-terminated ASCII payload pointer `[ascii_bytes..., 0u8]`.
    Ascii,
    /// Byte sequence handle pointing to `[len: i64 (LE), bytes...]`.
    Bytes,
    /// Opaque dynamic `value`/`json` runtime handle (`faber-rt-v1`).
    Value,
    /// Opaque runtime-owned `map<K, V>` handle (`faber-rt-v1`).
    Map,
    /// Opaque runtime-owned channel stream handle (`faber-rt-v1`).
    Channel,
    /// Opaque compiled regular expression handle (`faber-rt-v1`).
    Regex,
    /// Opaque regular expression match handle (`faber-rt-v1`).
    Match,
    /// Opaque runtime-owned `set<T>` handle (`faber-rt-v1`).
    Set,
    /// Opaque insertion-ordered `ledger<K, V>` handle (`faber-rt-v1`).
    Ledger,
    /// Arena-boxed recursive `struct` handle (`Ty::Ptr`).
    BoxedStruct(DefId),
    /// Arena-boxed recursive `enum`/`union` handle (`Ty::Ptr`).
    BoxedEnum(DefId),
    /// Arena-allocated closure object `[code_ptr: Ptr, env_ptr: Ptr]`.
    Closure,
    /// Internal arena-allocated closure capture environment record.
    ClosureEnv,
    /// Internal arena-allocated mutable shared capture cell.
    SharedCell,
    /// Opaque runtime-owned arbitrary-precision integer (`inf` / `Magnus`).
    Inf,
    /// Opaque runtime-owned exact decimal (`d64` / `decimal[W, S]`).
    Decimal,
    /// Opaque runtime-owned exact rational (`ℚ`).
    Rational,
    /// Opaque runtime-owned complex pair (`complex<T>`).
    Complex,
    /// Opaque runtime-owned integer interval (`range<T>` / `intervallum<T, S>`).
    Interval,
    /// Pointer to an addressable `atomic<T>` storage cell (`Ty::Ptr`).
    AtomicCell,
}

/// Lowering-private representation classification for a MIR type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ValueRepr {
    /// Semantic `vacuum`: erased from signatures, slots, and SSA values.
    Void,
    /// Semantic `nihil` (`Primitive::None`): zero-sized statically absent value.
    Nil,
    /// Uninhabited `numquam`: distinct from [`Self::Void`].
    Never,
    /// Machine scalar carried directly in an SSA [`Ty`].
    Scalar(ScalarInfo),
    /// Inline physical aggregate stored in a function-local stack slot.
    Physical(PhysicalLayout),
    /// Opaque runtime-owned growable array carried as a `Ty::Ptr` handle over `faber-rt-v1`.
    RuntimeArray(RuntimeArrayInfo),
    /// Pointer-carried text, ASCII, or byte sequence handle (`Ty::Ptr`).
    Handle(HandleKind),
}

impl ValueRepr {
    /// Byte size when stored inside a physical stack layout.
    pub(crate) const fn storage_size(&self) -> u32 {
        match self {
            Self::Void | Self::Nil | Self::Never => 0,
            Self::Scalar(info) => info.ty.canonical_byte_size(),
            Self::Physical(layout) => layout.size,
            Self::RuntimeArray(_) | Self::Handle(_) => Ty::Ptr.canonical_byte_size(),
        }
    }

    /// Required byte alignment when stored inside a physical stack layout (always power of two).
    pub(crate) const fn storage_align(&self) -> u32 {
        match self {
            Self::Void | Self::Nil | Self::Never => 1,
            Self::Scalar(info) => info.ty.canonical_byte_size(),
            Self::Physical(layout) => layout.align,
            Self::RuntimeArray(_) | Self::Handle(_) => Ty::Ptr.canonical_byte_size(),
        }
    }
}

/// Element carrier metadata for a runtime-backed `Type::Array(T)`.
///
/// Scalars (up to 64 bits), handles (`string`/`ascii`/`bytes`/`value`/`map`/`channel`),
/// and nested `RuntimeArray` handles live inline in the runtime list's 64-bit word.
/// Physical aggregates (`Struct`, `Enum`, `Option`, `Record`, `Tuple`, `BoundedArray`,
/// `Union`) and `i128`/`u128` scalars live in arena-allocated slots pointed to by the
/// 64-bit word (`VALUE_KIND_PTR`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RuntimeArrayInfo {
    pub(crate) elem: Box<ValueRepr>,
    pub(crate) value_kind: u32,
}

/// Resolved inline byte layout for a physical aggregate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PhysicalLayout {
    pub(crate) size: u32,
    pub(crate) align: u32,
    pub(crate) kind: AggregateLayoutKind,
}

/// Named field inside a structural record or nominal struct layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FieldLayout {
    pub(crate) name: Symbol,
    pub(crate) offset: u32,
    pub(crate) repr: ValueRepr,
}

/// Positional member inside a tuple layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TupleMemberLayout {
    pub(crate) offset: u32,
    pub(crate) repr: ValueRepr,
}

/// One variant of a nominal tagged `enum` / `discretio` layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VariantLayout {
    pub(crate) def: DefId,
    pub(crate) tag: i32,
    /// Variant payload fields in declaration order, with byte offsets relative to
    /// the start of the enclosing enum storage (always `>= payload_offset`).
    pub(crate) fields: Vec<FieldLayout>,
}

/// One member of a general tagged `union` (`A ∪ B ...`) layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnionMemberLayout {
    /// Semantic type of this union member, or `None` when synthesized for `Primitive::None`.
    pub(crate) ty: Option<TypeId>,
    pub(crate) tag: i32,
    pub(crate) repr: ValueRepr,
}

/// Structural shape of an inline physical aggregate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AggregateLayoutKind {
    /// Structural record with fields ordered lexically by interned label.
    Record(Vec<FieldLayout>),
    /// Nominal `genus` struct with fields in declaration order.
    Struct {
        def: DefId,
        fields: Vec<FieldLayout>,
    },
    /// Positional tuple with members in type-element order.
    Tuple(Vec<TupleMemberLayout>),
    /// Inline fixed-capacity array storing an `i64` live length at offset `0`
    /// followed by `capacity` contiguous elements starting at `data_offset`.
    BoundedArray {
        elem: Box<ValueRepr>,
        capacity: u32,
        elem_stride: u32,
        data_offset: u32,
    },
    /// Inline nullable value (`T ∪ none`): `i8` presence tag at offset `0`
    /// (`0` = absent / `none`, `1` = present / `some`) followed by the aligned
    /// payload at `payload_offset`.
    Option {
        payload_ty: TypeId,
        payload: Box<ValueRepr>,
        payload_offset: u32,
    },
    /// Nominal tagged `enum` / `discretio`: `i32` discriminant tag at offset `0`
    /// (`0..variants.len()` in declaration order) followed by the active variant's
    /// payload fields starting at `payload_offset`.
    Enum {
        def: DefId,
        payload_offset: u32,
        variants: Vec<VariantLayout>,
    },
    /// General inline tagged union (`A ∪ B ...`): `i32` member tag at offset `0`
    /// (`0..members.len()` in canonical order) followed by the active member's
    /// payload at `payload_offset`.
    Union {
        payload_offset: u32,
        members: Vec<UnionMemberLayout>,
    },
    /// Fixed-width inline limb slot (`signed[129..=65535]`, `unsigned[129..=65535]`,
    /// or `bits[65..=65535]`): `WideLimbsHeader` (8 bytes) followed by `ceil(bits / 64)`
    /// little-endian `u64` limbs.
    WideLimbs {
        bits: u16,
        signed: bool,
        is_bits: bool,
        policy: crate::wide::WideIntPolicy,
    },
}

/// Deduplication namespace for static read-only `DataObject` entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum DataKind {
    Text,
    Ascii,
    Bytes,
    RawUtf8,
}

/// Deduplicated program-level read-only data table (`Program.data`).
#[derive(Debug, Default)]
pub(crate) struct DataTable {
    objects: Vec<DataObject>,
    by_key: HashMap<(DataKind, Vec<u8>), DataId>,
}

impl DataTable {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn into_vec(self) -> Vec<DataObject> {
        self.objects
    }

    fn intern(&mut self, kind: DataKind, align: u32, bytes: Vec<u8>) -> DataId {
        let key = (kind, bytes);
        if let Some(&id) = self.by_key.get(&key) {
            return id;
        }
        let idx = u32::try_from(self.objects.len()).unwrap_or(u32::MAX);
        let id = DataId(idx);
        let prefix = match kind {
            DataKind::Text => "str",
            DataKind::Ascii => "ascii",
            DataKind::Bytes => "bytes",
            DataKind::RawUtf8 => "trap_suffix",
        };
        self.objects.push(DataObject {
            id,
            name: format!("__faber_{prefix}_{idx}"),
            align,
            readonly: true,
            section: None,
            bytes: key.1.clone(),
        });
        self.by_key.insert(key, id);
        id
    }

    /// Intern a UTF-8 text literal as `[len: i64 (LE), utf8_bytes...]` (8-byte aligned).
    pub(crate) fn intern_text(&mut self, text: &str) -> DataId {
        self.intern_length_prefixed(DataKind::Text, text.as_bytes())
    }

    /// Intern a byte literal as `[len: i64 (LE), raw_bytes...]` (8-byte aligned).
    pub(crate) fn intern_bytes(&mut self, raw: &[u8]) -> DataId {
        self.intern_length_prefixed(DataKind::Bytes, raw)
    }

    /// Intern an ASCII literal as a NUL-terminated byte sequence `[ascii_bytes..., 0u8]`.
    pub(crate) fn intern_ascii(&mut self, raw: &str) -> DataId {
        let mut buf = Vec::with_capacity(raw.len() + 1);
        buf.extend_from_slice(raw.as_bytes());
        buf.push(0);
        self.intern(DataKind::Ascii, 1, buf)
    }

    /// Intern raw UTF-8 bytes (no length prefix or NUL terminator, 1-byte aligned)
    /// for `(ptr, len)` diagnostic suffixes passed to `faber-rt-v1` store traps.
    pub(crate) fn intern_raw_utf8(&mut self, text: &str) -> DataId {
        self.intern(DataKind::RawUtf8, 1, text.as_bytes().to_vec())
    }

    fn intern_length_prefixed(&mut self, kind: DataKind, payload: &[u8]) -> DataId {
        let len = i64::try_from(payload.len()).unwrap_or(i64::MAX);
        let mut buf = Vec::with_capacity(8 + payload.len());
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(payload);
        self.intern(kind, 8, buf)
    }
}

/// Deduplicated program-level `faber-rt-v1` import table.
#[derive(Debug, Default)]
pub(crate) struct ImportTable {
    thread_arena: bool,
    imports: Vec<Import>,
    by_name: HashMap<String, ImportId>,
}

impl ImportTable {
    pub(crate) fn new(thread_arena: bool) -> Self {
        Self {
            thread_arena,
            imports: Vec::new(),
            by_name: HashMap::new(),
        }
    }

    pub(crate) fn into_vec(self) -> Vec<Import> {
        self.imports
    }

    pub(crate) fn intern(&mut self, name: &str, params: Vec<Ty>, rets: Vec<Ty>) -> ImportId {
        if let Some(&id) = self.by_name.get(name) {
            return id;
        }
        let mut full_params = Vec::with_capacity(params.len() + usize::from(self.thread_arena));
        if self.thread_arena {
            full_params.push(Ty::Ptr);
        }
        full_params.extend(params);
        let id = ImportId(u32::try_from(self.imports.len()).unwrap_or(u32::MAX));
        self.imports.push(Import {
            id,
            name: name.to_owned(),
            sig: Sig {
                params: full_params,
                rets,
                cc: CallConv::PlatformC,
            },
        });
        self.by_name.insert(name.to_owned(), id);
        id
    }

    /// `__faber_rt_v1_array_new([arena: ptr], elem_kind: i32) -> ptr`
    pub(crate) fn array_new(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_NEW, vec![Ty::I32], vec![Ty::Ptr])
    }

    /// `__faber_rt_v1_array_push([arena: ptr], handle: ptr, val: i64) -> ptr`
    pub(crate) fn array_push(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_PUSH, vec![Ty::Ptr, Ty::I64], vec![Ty::Ptr])
    }

    /// `__faber_rt_v1_array_length([arena: ptr], handle: ptr) -> i64`
    pub(crate) fn array_length(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_LENGTH, vec![Ty::Ptr], vec![Ty::I64])
    }

    /// `__faber_rt_v1_array_get([arena: ptr], handle: ptr, idx: i64) -> i64`
    pub(crate) fn array_get(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_GET, vec![Ty::Ptr, Ty::I64], vec![Ty::I64])
    }

    /// `__faber_rt_v1_array_set([arena: ptr], handle: ptr, idx: i64, val: i64)`
    pub(crate) fn array_set(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_SET, vec![Ty::Ptr, Ty::I64, Ty::I64], vec![])
    }

    /// `__faber_rt_v1_trap([arena: ptr], message: ptr, kind: i32)`
    pub(crate) fn trap(&mut self) -> ImportId {
        self.intern(SYMBOL_TRAP, vec![Ty::Ptr, Ty::I32], vec![])
    }

    /// `__faber_rt_v1_trap_conversion_status([arena: ptr], status: i32)`
    pub(crate) fn trap_conversion_status(&mut self) -> ImportId {
        self.intern(SYMBOL_TRAP_CONVERSION_STATUS, vec![Ty::I32], vec![])
    }

    /// `__faber_rt_v1_trap_store([arena: ptr], value: i64, suffix: ptr, length: i64, unsigned_slot: i8)`
    pub(crate) fn trap_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TRAP_STORE,
            vec![Ty::I64, Ty::Ptr, Ty::I64, Ty::I8],
            vec![],
        )
    }

    /// `__faber_rt_v1_trap_store_wide([arena: ptr], low: i64, high: i64, suffix: ptr, length: i64, unsigned_slot: i8)`
    pub(crate) fn trap_store_wide(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TRAP_STORE_WIDE,
            vec![Ty::I64, Ty::I64, Ty::Ptr, Ty::I64, Ty::I8],
            vec![],
        )
    }

    /// `__faber_rt_v1_trap_float_store([arena: ptr], value: f64, suffix: ptr, length: i64)`
    pub(crate) fn trap_float_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TRAP_FLOAT_STORE,
            vec![Ty::F64, Ty::Ptr, Ty::I64],
            vec![],
        )
    }

    pub(crate) fn text_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn text_ne(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_NE, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn ascii_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_ASCII_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn ascii_ne(&mut self) -> ImportId {
        self.intern(SYMBOL_ASCII_NE, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn text_concat(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_CONCAT, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_i64(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_I64, vec![Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn text_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_F64, vec![Ty::F64], vec![Ty::Ptr])
    }

    pub(crate) fn text_i1(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_I1, vec![Ty::I8], vec![Ty::Ptr])
    }

    pub(crate) fn text_bits(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_BITS, vec![Ty::I64, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn text_f32(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_F32, vec![Ty::F32], vec![Ty::Ptr])
    }

    pub(crate) fn text_none(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_NONE, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn text_tuple_prefix(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_TUPLE_PREFIX, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn text_debug(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_DEBUG, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn valor_display(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_DISPLAY, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn sermo_text(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn format_dec_spec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FORMAT_DEC_SPEC,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn format_inf_spec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FORMAT_INF_SPEC,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn conversion_fault_text(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CONVERSION_FAULT_TEXT,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn value_i64(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_I64, vec![Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn value_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_F64, vec![Ty::F64], vec![Ty::Ptr])
    }

    pub(crate) fn value_i1(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_I1, vec![Ty::I8], vec![Ty::Ptr])
    }

    pub(crate) fn value_text(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn value_ascii(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_ASCII, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn value_bytes(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_OCTETI, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn value_array(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_ARRAY, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn value_map(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_MAP, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn value_nil(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_NIHIL, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn value_is(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_IS,
            vec![Ty::Ptr, Ty::I32, Ty::I32],
            vec![Ty::I8],
        )
    }

    pub(crate) fn value_get_i64_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_I64_OR,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn value_get_f64_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_F64_OR,
            vec![Ty::Ptr, Ty::F64],
            vec![Ty::F64],
        )
    }

    pub(crate) fn value_get_i1_or(&mut self) -> ImportId {
        self.intern(SYMBOL_VALOR_GET_I1_OR, vec![Ty::Ptr, Ty::I8], vec![Ty::I8])
    }

    pub(crate) fn value_get_text_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_TEXT_OR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn value_get_map_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_VALOR_GET_MAP_OR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn map_new(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_NEW, vec![Ty::I32, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn map_put(&mut self) -> ImportId {
        self.intern(
            SYMBOL_MAP_PUT,
            vec![Ty::Ptr, Ty::I64, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn map_get(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_GET, vec![Ty::Ptr, Ty::I64], vec![Ty::I64])
    }

    pub(crate) fn channel_open(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_OPEN, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_open_handler(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_OPEN_HANDLER, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_set_opener(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_SET_OPENER, vec![Ty::Ptr, Ty::Ptr], vec![])
    }

    pub(crate) fn channel_set_handler_reply(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SERMO_SET_HANDLER_REPLY,
            vec![Ty::Ptr, Ty::Ptr],
            vec![],
        )
    }

    pub(crate) fn channel_set_handler_error(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SERMO_SET_HANDLER_ERROR,
            vec![Ty::Ptr, Ty::Ptr],
            vec![],
        )
    }

    pub(crate) fn channel_materialize_text(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_MATERIALIZE_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_materialize_value(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_MATERIALIZE_VALOR, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_materialize_integer(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SERMO_MATERIALIZE_INTEGER,
            vec![Ty::Ptr, Ty::I64, Ty::I64, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn channel_integer_status(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_INTEGER_STATUS, vec![Ty::Ptr], vec![Ty::I32])
    }

    pub(crate) fn channel_failed(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_FAILED, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn channel_fault_record(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_FAULT_RECORD, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_fault_message(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_FAULT_MESSAGE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_release_storage(&mut self) -> ImportId {
        self.intern(SYMBOL_SERMO_RELEASE_STORAGE, vec![Ty::Ptr], vec![])
    }

    pub(crate) fn arguments(&mut self) -> ImportId {
        self.intern(SYMBOL_ARGUMENTS, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn set_display_tokens(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SET_DISPLAY_TOKENS,
            vec![
                Ty::Ptr,
                Ty::I64,
                Ty::Ptr,
                Ty::I64,
                Ty::Ptr,
                Ty::I64,
                Ty::Ptr,
                Ty::I64,
            ],
            vec![],
        )
    }

    pub(crate) fn cli_help(&mut self) -> ImportId {
        self.intern(SYMBOL_CLI_HELP, vec![Ty::Ptr, Ty::I64], vec![Ty::I32])
    }

    pub(crate) fn cli_dispatch(&mut self) -> ImportId {
        self.intern(SYMBOL_CLI_DISPATCH, vec![Ty::Ptr, Ty::I64], vec![Ty::I64])
    }

    pub(crate) fn cli_entry_record(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_ENTRY_RECORD,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn cli_subcommand_record(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_SUBCOMMAND_RECORD,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    #[allow(dead_code)]
    pub(crate) fn cli_record_field_tag(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_TAG,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::I32],
        )
    }

    pub(crate) fn cli_record_field_bits(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_BITS,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn cli_record_field_opt_tag(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_OPT_TAG,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::I32],
        )
    }

    pub(crate) fn cli_record_field_opt_bits(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_OPT_BITS,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn cli_record_field_bytes(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_BYTES,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn cli_record_field_array(&mut self) -> ImportId {
        self.intern(
            SYMBOL_CLI_RECORD_FIELD_ARRAY,
            vec![Ty::Ptr, Ty::I64, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn provider_call(&mut self) -> ImportId {
        self.intern(SYMBOL_PROVIDER_CALL, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn provider_call_text_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PROVIDER_CALL_TEXT_OR,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn provider_call_i64_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PROVIDER_CALL_I64_OR,
            vec![Ty::Ptr, Ty::Ptr, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn provider_call_f64_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PROVIDER_CALL_F64_OR,
            vec![Ty::Ptr, Ty::Ptr, Ty::F64],
            vec![Ty::F64],
        )
    }

    pub(crate) fn provider_call_i1_or(&mut self) -> ImportId {
        self.intern(
            SYMBOL_PROVIDER_CALL_I1_OR,
            vec![Ty::Ptr, Ty::Ptr, Ty::I8],
            vec![Ty::I8],
        )
    }

    pub(crate) fn arena_alloc(&mut self) -> ImportId {
        self.intern(SYMBOL_ARENA_ALLOC, vec![Ty::I64, Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn text_duplicate(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_DUPLICATE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn array_duplicate(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_DUPLICATE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn map_duplicate(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_DUPLICATE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn array_append_imm(&mut self) -> ImportId {
        self.intern(
            SYMBOL_ARRAY_APPEND_IMM,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn array_extend(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_EXTEND, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn array_contains(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_CONTAINS, vec![Ty::Ptr, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn array_is_empty(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_IS_EMPTY, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn array_reverse(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_REVERSE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn array_reverse_in_place(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_REVERSE_IN_PLACE, vec![Ty::Ptr], vec![])
    }

    pub(crate) fn array_range(&mut self) -> ImportId {
        self.intern(
            SYMBOL_ARRAY_RANGE,
            vec![Ty::Ptr, Ty::I32, Ty::I64, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn array_sort(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_SORT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn array_sort_by_keys(&mut self) -> ImportId {
        self.intern(
            SYMBOL_ARRAY_SORT_BY_KEYS,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn array_sum(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_SUM, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn array_sum_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_SUM_F64, vec![Ty::Ptr], vec![Ty::F64])
    }

    /// `__faber_rt_v1_array_sum_wide([arena: ptr], handle: ptr, mode: i32) -> i64`
    pub(crate) fn array_sum_wide(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_SUM_WIDE, vec![Ty::Ptr, Ty::I32], vec![Ty::I64])
    }

    pub(crate) fn array_opt_out(&mut self) -> ImportId {
        self.intern(
            SYMBOL_ARRAY_OPT_OUT,
            vec![Ty::Ptr, Ty::I32, Ty::I64, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn array_compare(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_COMPARE, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn map_contains(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_CONTAINS, vec![Ty::Ptr, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn map_delete(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_DELETE, vec![Ty::Ptr, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn map_length(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_LENGTH, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn map_is_empty(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_IS_EMPTY, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn map_keys(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_KEYS, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn map_values(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_VALUES, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn map_get_opt_out(&mut self) -> ImportId {
        self.intern(
            SYMBOL_MAP_GET_OPT_OUT,
            vec![Ty::Ptr, Ty::I64, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_length(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_LENGTH, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn text_byte_len(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_BYTE_LEN, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn text_is_empty(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_IS_EMPTY, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn text_contains(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_CONTAINS, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn text_starts_with(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_STARTS_WITH,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_ends_with(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_ENDS_WITH, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn text_uppercase(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_UPPERCASE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_lowercase(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_LOWERCASE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_trim(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_TRIM, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_slice(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_SLICE,
            vec![Ty::Ptr, Ty::I64, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn text_slice_from(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_SLICE_FROM,
            vec![Ty::Ptr, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn text_slice_bytes(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_SLICE_BYTES,
            vec![Ty::Ptr, Ty::I64, Ty::I64],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn text_split(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_SPLIT, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_join_list(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_JOIN_LIST, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_replace(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_REPLACE,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn text_index(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_INDEX, vec![Ty::Ptr, Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn text_index_opt(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_INDEX_OPT, vec![Ty::Ptr, Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn text_find(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_FIND,
            vec![Ty::Ptr, Ty::Ptr, Ty::I64, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_cmp(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_CMP, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn text_bytes_list(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_BYTES_LIST, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_wide(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_WIDE,
            vec![Ty::I64, Ty::I64, Ty::I8],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn text_parse_i64_status(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_PARSE_I64_STATUS,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_parse_u64_status(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_PARSE_U64_STATUS,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_parse_f64_status(&mut self) -> ImportId {
        self.intern(
            SYMBOL_TEXT_PARSE_F64_STATUS,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn text_from_bytes(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_FROM_BYTES, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn bytes_from_text(&mut self) -> ImportId {
        self.intern(SYMBOL_BYTES_FROM_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_from_ascii(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_FROM_ASCII, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn ascii_from_text(&mut self) -> ImportId {
        self.intern(SYMBOL_ASCII_FROM_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn format_int_spec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FORMAT_INT_SPEC,
            vec![Ty::I64, Ty::I64, Ty::I8, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn format_float_spec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FORMAT_FLOAT_SPEC,
            vec![Ty::F64, Ty::I32, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn format_text_spec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_FORMAT_TEXT_SPEC,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn char_class(&mut self) -> ImportId {
        self.intern(SYMBOL_CHAR_CLASS, vec![Ty::Ptr, Ty::I32], vec![Ty::I8])
    }

    pub(crate) fn read_all(&mut self) -> ImportId {
        self.intern(SYMBOL_READ_ALL, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn pow_f64(&mut self) -> ImportId {
        self.intern(SYMBOL_POW_F64, vec![Ty::F64, Ty::F64], vec![Ty::F64])
    }

    pub(crate) fn regex_literal(&mut self) -> ImportId {
        self.intern(
            SYMBOL_REGEX_LITERAL_1_PTR_TO_PTR,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn regex_compile(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_FROM_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn regex_error(&mut self) -> ImportId {
        self.intern(SYMBOL_LAST_REGEX_ERROR, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn regex_matches(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_MATCHES, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn regex_find(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_FIND, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn regex_find_all(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_FIND_ALL, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn regex_split(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_SPLIT, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn regex_replace(&mut self) -> ImportId {
        self.intern(
            SYMBOL_REGEX_REPLACE,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn regex_replace_each(&mut self) -> ImportId {
        self.intern(
            SYMBOL_REGEX_REPLACE_EACH,
            vec![Ty::Ptr, Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn regex_text(&mut self) -> ImportId {
        self.intern(SYMBOL_REGEX_GET_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn text_escape(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_ESCAPE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn match_text(&mut self) -> ImportId {
        self.intern(SYMBOL_MATCH_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn match_start(&mut self) -> ImportId {
        self.intern(SYMBOL_MATCH_START, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn match_end(&mut self) -> ImportId {
        self.intern(SYMBOL_MATCH_END, vec![Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn match_group(&mut self) -> ImportId {
        self.intern(SYMBOL_MATCH_GROUP, vec![Ty::Ptr, Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn match_named(&mut self) -> ImportId {
        self.intern(SYMBOL_MATCH_NAMED, vec![Ty::Ptr, Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn set_new(&mut self) -> ImportId {
        self.intern(SYMBOL_SET_NEW, vec![Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn set_add(&mut self) -> ImportId {
        self.intern(SYMBOL_SET_ADD, vec![Ty::Ptr, Ty::I64], vec![Ty::Ptr])
    }

    pub(crate) fn set_contains(&mut self) -> ImportId {
        self.intern(SYMBOL_SET_CONTAINS, vec![Ty::Ptr, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn set_delete(&mut self) -> ImportId {
        self.intern(SYMBOL_SET_DELETE, vec![Ty::Ptr, Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn set_algebra(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SET_ALGEBRA,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn wide_limbs_from_i64(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FROM_I64,
            vec![Ty::Ptr, Ty::I64, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_from_u64(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FROM_U64,
            vec![Ty::Ptr, Ty::I64, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_from_i128(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FROM_I128,
            vec![Ty::Ptr, Ty::I64, Ty::I64, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_from_dec(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FROM_DEC,
            vec![Ty::Ptr, Ty::Ptr, Ty::I64, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_binop(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_BINOP,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr, Ty::Ptr, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_unop(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_UNOP,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_bits_binop(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_BITS_BINOP,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_bits_not(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_BITS_NOT,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_bits_shift(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_BITS_SHIFT,
            vec![Ty::Ptr, Ty::I32, Ty::Ptr, Ty::I64, Ty::I64, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_reinterpret(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_REINTERPRET,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_STORE,
            vec![
                Ty::Ptr,
                Ty::Ptr,
                Ty::I32,
                Ty::I32,
                Ty::I32,
                Ty::Ptr,
                Ty::I64,
            ],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_to_narrow_store(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_TO_NARROW_STORE,
            vec![
                Ty::Ptr,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I64,
                Ty::I32,
                Ty::Ptr,
                Ty::I64,
            ],
            vec![Ty::I64],
        )
    }

    pub(crate) fn wide_limbs_cmp(&mut self) -> ImportId {
        self.intern(SYMBOL_WIDE_LIMBS_CMP, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I32])
    }

    pub(crate) fn wide_limbs_cmp_float(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_CMP_FLOAT,
            vec![Ty::Ptr, Ty::F64],
            vec![Ty::I32],
        )
    }

    pub(crate) fn wide_limbs_text(&mut self) -> ImportId {
        self.intern(SYMBOL_WIDE_LIMBS_TEXT, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn wide_limbs_format(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FORMAT,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn set_subset(&mut self) -> ImportId {
        self.intern(
            SYMBOL_SET_SUBSET,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32],
            vec![Ty::I8],
        )
    }

    pub(crate) fn set_duplicate(&mut self) -> ImportId {
        self.intern(SYMBOL_SET_DUPLICATE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn ledger_new(&mut self) -> ImportId {
        self.intern(SYMBOL_LEDGER_NEW, vec![Ty::I32, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn map_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn ledger_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_LEDGER_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn map_text(&mut self) -> ImportId {
        self.intern(SYMBOL_MAP_TEXT, vec![Ty::Ptr, Ty::I32], vec![Ty::Ptr])
    }

    pub(crate) fn list_to_set(&mut self) -> ImportId {
        self.intern(SYMBOL_LIST_TO_SET, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn bounded_range_trap(&mut self) -> ImportId {
        self.intern(SYMBOL_BOUNDED_ARRAY_TRAP, vec![Ty::Ptr], vec![])
    }

    pub(crate) fn wide_limbs_to_float(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_TO_FLOAT,
            vec![Ty::Ptr, Ty::I32],
            vec![Ty::F64],
        )
    }

    pub(crate) fn wide_limbs_from_float(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_FROM_FLOAT,
            vec![Ty::Ptr, Ty::F64, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_limbs_parse(&mut self) -> ImportId {
        self.intern(
            SYMBOL_WIDE_LIMBS_PARSE,
            vec![Ty::Ptr, Ty::Ptr, Ty::I32, Ty::I32, Ty::I32],
            vec![],
        )
    }

    pub(crate) fn wide_hi(&mut self) -> ImportId {
        self.intern(SYMBOL_WIDE_HI, vec![], vec![Ty::I64])
    }

    pub(crate) fn parse_status(&mut self) -> ImportId {
        self.intern(SYMBOL_PARSE_STATUS, vec![], vec![Ty::I32])
    }

    pub(crate) fn call_enter(&mut self) -> ImportId {
        self.intern(SYMBOL_CALL_ENTER, vec![], vec![])
    }

    pub(crate) fn call_leave(&mut self) -> ImportId {
        self.intern(SYMBOL_CALL_LEAVE, vec![], vec![])
    }

    pub(crate) fn arena_enter(&mut self) -> ImportId {
        self.intern(SYMBOL_ARENA_ENTER, vec![], vec![Ty::Ptr])
    }

    pub(crate) fn arena_detach(&mut self) -> ImportId {
        self.intern(SYMBOL_ARENA_DETACH, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn arena_promote(&mut self) -> ImportId {
        self.intern(
            SYMBOL_ARENA_PROMOTE,
            vec![Ty::Ptr, Ty::I32, Ty::I64],
            vec![Ty::I64],
        )
    }

    pub(crate) fn arena_release(&mut self) -> ImportId {
        self.intern(SYMBOL_ARENA_RELEASE, vec![Ty::Ptr], vec![])
    }

    pub(crate) fn producer_start(&mut self) -> ImportId {
        self.intern(SYMBOL_PRODUCER_START, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I64])
    }

    pub(crate) fn producer_next(&mut self) -> ImportId {
        self.intern(SYMBOL_PRODUCER_NEXT, vec![Ty::I64, Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn producer_yield(&mut self) -> ImportId {
        self.intern(SYMBOL_PRODUCER_YIELD, vec![Ty::I64], vec![Ty::I8])
    }

    pub(crate) fn producer_fail(&mut self) -> ImportId {
        self.intern(SYMBOL_PRODUCER_FAIL, vec![Ty::I64], vec![])
    }

    pub(crate) fn producer_finish(&mut self) -> ImportId {
        self.intern(SYMBOL_PRODUCER_FINISH, vec![Ty::I64], vec![])
    }

    pub(crate) fn eligibility_enter(&mut self) -> ImportId {
        self.intern(SYMBOL_ELIGIBILITY_ENTER, vec![], vec![])
    }

    pub(crate) fn eligibility_exit(&mut self) -> ImportId {
        self.intern(SYMBOL_ELIGIBILITY_EXIT, vec![], vec![])
    }
}

/// Collect all peeled `TypeId`s produced by `MirIntrinsic::ChannelOpen` in `program`.
pub(crate) fn collect_channel_handle_types(
    program: &MirProgram,
    ctx: &MirValidationContext<'_>,
) -> HashSet<TypeId> {
    let mut handles = HashSet::new();
    for func in &program.functions {
        for block in &func.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                    && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                    && let Some(peeled) = peel_aliases(ctx, call.return_ty.semantic_id())
                {
                    handles.insert(peeled);
                }
            }
        }
    }
    handles
}

/// Map a MIR type into a `VALUE_KIND_*` code for runtime map/array creation.
pub(crate) fn repr_abi_value_kind(repr: &ValueRepr) -> u32 {
    match repr {
        ValueRepr::Scalar(info) => scalar_abi_value_kind(*info).unwrap_or(VALUE_KIND_PTR),
        ValueRepr::Handle(HandleKind::Text) => VALUE_KIND_TEXT,
        ValueRepr::Handle(HandleKind::Value) => VALUE_KIND_VALOR,
        ValueRepr::Handle(_) | ValueRepr::RuntimeArray(_) => VALUE_KIND_PTR,
        _ => VALUE_KIND_PTR,
    }
}

/// Classify a MIR type into its lowering-private [`ValueRepr`].
pub(crate) fn classify_repr(
    ctx: &MirValidationContext<'_>,
    mir_ty: MirType,
    context: &str,
) -> Result<ValueRepr, LowerError> {
    let empty = HashSet::new();
    classify_repr_with_channels(ctx, mir_ty, context, &empty)
}

/// Classify a MIR type into its lowering-private [`ValueRepr`], recognizing `channel_handles`.
pub(crate) fn classify_repr_with_channels(
    ctx: &MirValidationContext<'_>,
    mir_ty: MirType,
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let mut visiting = Vec::new();
    classify_type_id(
        ctx,
        mir_ty.semantic_id(),
        context,
        &mut visiting,
        channel_handles,
        false,
    )
}

/// Peel `Type::Alias` chains and one `Type::Applied(base, _)` wrapper over a nominal base.
pub(crate) fn peel_applied_nominal(ctx: &MirValidationContext<'_>, raw_ty: TypeId) -> TypeId {
    let Some(peeled) = peel_aliases(ctx, raw_ty) else {
        return raw_ty;
    };
    if let Type::Applied(base, _) = ctx.types.as_table().get(peeled) {
        peel_aliases(ctx, *base).unwrap_or(*base)
    } else {
        peeled
    }
}

/// Build generic type and shape binding maps for a nominal `Type::Applied` argument list.
fn build_applied_bindings(
    params: &[Symbol],
    args: &[AppliedArg],
    context: &str,
) -> Result<(MirGenericBindings, MirShapeBindings), LowerError> {
    if params.len() != args.len() {
        return Err(refuse("applied-type", context));
    }
    let mut bindings = MirGenericBindings::default();
    let mut shapes = MirShapeBindings::default();
    for (param, arg) in params.iter().zip(args) {
        match arg {
            AppliedArg::Type(id) => {
                bindings.insert(*param, MirType::semantic(*id));
            }
            AppliedArg::Size(index) => {
                shapes.insert(*param, *index);
            }
            AppliedArg::Policy(_) => {}
        }
    }
    Ok((bindings, shapes))
}

/// Substitute a single declared field type under a nominal `Type::Applied` argument list.
pub(crate) fn instantiate_applied_field(
    ctx: &MirValidationContext<'_>,
    params: &[Symbol],
    args: &[AppliedArg],
    field_ty: MirType,
    context: &str,
) -> Result<TypeId, LowerError> {
    let (bindings, shapes) = build_applied_bindings(params, args, context)?;
    let index = ExistingTypeIndex::build(ctx.types.as_table());
    instantiate_applied_field_with_index(ctx, &bindings, &shapes, &index, field_ty, context)
}

fn instantiate_applied_field_with_index(
    ctx: &MirValidationContext<'_>,
    bindings: &MirGenericBindings,
    shapes: &MirShapeBindings,
    index: &ExistingTypeIndex,
    field_ty: MirType,
    context: &str,
) -> Result<TypeId, LowerError> {
    instantiate_existing_generic_type_with_index(
        ctx.types.as_table(),
        field_ty,
        bindings,
        shapes,
        Span::default(),
        index,
    )
    .map(|mt| mt.semantic_id())
    .map_err(|_| refuse("applied-type", context))
}

/// Resolve a field's semantic `TypeId` on a `Struct`, `Enum`, or `Applied` nominal type.
pub(crate) fn resolve_nominal_field_ty(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    field: Symbol,
    context: &str,
) -> Result<Option<TypeId>, LowerError> {
    let Some(peeled) = peel_aliases(ctx, ty_id) else {
        return Err(refuse("recursive-type-alias", context));
    };
    let types = ctx.types.as_table();
    let (base_id, applied_args) = match types.get(peeled) {
        Type::Applied(base, args) => {
            let Some(b) = peel_aliases(ctx, *base) else {
                return Err(refuse("recursive-type-alias", context));
            };
            (b, Some(args.as_slice()))
        }
        _ => (peeled, None),
    };
    match types.get(base_id) {
        Type::Struct(def) => {
            let Some(&field_ty) = ctx.struct_fields.get(def).and_then(|m| m.get(&field)) else {
                return Ok(None);
            };
            if let Some(args) = applied_args {
                let Some(params) = ctx.struct_type_params.get(def) else {
                    return if args.is_empty() {
                        Ok(Some(field_ty.semantic_id()))
                    } else {
                        Err(refuse("applied-type", context))
                    };
                };
                instantiate_applied_field(ctx, params, args, field_ty, context).map(Some)
            } else {
                Ok(Some(field_ty.semantic_id()))
            }
        }
        Type::Enum(def) => {
            let Some(first_variant) = ctx.enum_variants.get(def).and_then(|vs| vs.first()) else {
                return Ok(None);
            };
            let Some(&field_ty) = ctx
                .variant_fields
                .get(first_variant)
                .and_then(|m| m.get(&field))
            else {
                return Ok(None);
            };
            if let Some(args) = applied_args {
                let Some(params) = ctx.enum_type_params.get(def) else {
                    return if args.is_empty() {
                        Ok(Some(field_ty.semantic_id()))
                    } else {
                        Err(refuse("applied-type", context))
                    };
                };
                instantiate_applied_field(ctx, params, args, field_ty, context).map(Some)
            } else {
                Ok(Some(field_ty.semantic_id()))
            }
        }
        _ => Ok(None),
    }
}

/// Resolve a variant field's semantic `TypeId` on an `Enum` or `Applied(Enum, args)`.
pub(crate) fn resolve_variant_field_ty(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    variant: DefId,
    field: Symbol,
    context: &str,
) -> Result<Option<TypeId>, LowerError> {
    let Some(peeled) = peel_aliases(ctx, ty_id) else {
        return Err(refuse("recursive-type-alias", context));
    };
    let types = ctx.types.as_table();
    let (base_id, applied_args) = match types.get(peeled) {
        Type::Applied(base, args) => {
            let Some(b) = peel_aliases(ctx, *base) else {
                return Err(refuse("recursive-type-alias", context));
            };
            (b, Some(args.as_slice()))
        }
        _ => (peeled, None),
    };
    let Type::Enum(def) = types.get(base_id) else {
        return Ok(None);
    };
    let Some(&field_ty) = ctx.variant_fields.get(&variant).and_then(|m| m.get(&field)) else {
        return Ok(None);
    };
    if let Some(args) = applied_args {
        let belongs = ctx
            .enum_variants
            .get(def)
            .is_some_and(|variants| variants.contains(&variant));
        if !belongs {
            return if matches!(types.get(field_ty.semantic_id()), Type::Param(_)) {
                Err(refuse("applied-type", context))
            } else {
                Ok(Some(field_ty.semantic_id()))
            };
        }
        let Some(params) = ctx.enum_type_params.get(def) else {
            return if args.is_empty() {
                Ok(Some(field_ty.semantic_id()))
            } else {
                Err(refuse("applied-type", context))
            };
        };
        instantiate_applied_field(ctx, params, args, field_ty, context).map(Some)
    } else {
        Ok(Some(field_ty.semantic_id()))
    }
}

/// Classify a nominal `struct` into its unboxed inline [`ValueRepr::Physical`] layout.
pub(crate) fn classify_struct_unboxed(
    ctx: &MirValidationContext<'_>,
    def: DefId,
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let Some(ty_id) = ctx.types.as_table().find_struct(def) else {
        return Err(refuse("unknown-struct-fields", context));
    };
    let mut visiting = Vec::new();
    classify_struct(
        ctx,
        ty_id,
        def,
        None,
        context,
        &mut visiting,
        channel_handles,
        false,
    )
}

/// Classify an applied generic `struct` into its unboxed inline [`ValueRepr::Physical`] layout.
pub(crate) fn classify_struct_unboxed_applied(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    def: DefId,
    applied_args: &[AppliedArg],
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let mut visiting = Vec::new();
    classify_struct(
        ctx,
        ty_id,
        def,
        Some(applied_args),
        context,
        &mut visiting,
        channel_handles,
        false,
    )
}

/// Classify a nominal `enum` into its unboxed inline [`ValueRepr::Physical`] layout.
pub(crate) fn classify_enum_unboxed(
    ctx: &MirValidationContext<'_>,
    def: DefId,
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let mut visiting = Vec::new();
    classify_enum(
        ctx,
        None,
        def,
        None,
        context,
        &mut visiting,
        channel_handles,
        false,
    )
}

/// Classify an applied generic `enum` into its unboxed inline [`ValueRepr::Physical`] layout.
pub(crate) fn classify_enum_unboxed_applied(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    def: DefId,
    applied_args: &[AppliedArg],
    context: &str,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let mut visiting = Vec::new();
    classify_enum(
        ctx,
        Some(ty_id),
        def,
        Some(applied_args),
        context,
        &mut visiting,
        channel_handles,
        false,
    )
}

/// Return `true` when nominal `struct`/`enum` `target` participates in a recursive type cycle
/// through aggregate fields, options, tuples, unions, or arrays (order-independent).
fn is_nominal_in_cycle(ctx: &MirValidationContext<'_>, target: DefId) -> bool {
    let mut stack = Vec::new();
    let mut visited = HashSet::new();
    push_nominal_deps(ctx, target, &mut stack);
    while let Some(ty_id) = stack.pop() {
        let Some(peeled) = peel_aliases(ctx, ty_id) else {
            continue;
        };
        if !visited.insert(peeled) {
            continue;
        }
        match ctx.types.as_table().get(peeled) {
            Type::Struct(def) if *def == target => return true,
            Type::Enum(def) if *def == target => return true,
            Type::Struct(def) | Type::Enum(def) => push_nominal_deps(ctx, *def, &mut stack),
            Type::Applied(base, args) => {
                stack.push(*base);
                for arg in args {
                    if let AppliedArg::Type(t) = arg {
                        stack.push(*t);
                    }
                }
            }
            Type::Record(fields) => {
                for &f in fields.values() {
                    stack.push(f);
                }
            }
            Type::Tuple(elems) => stack.extend(elems.iter().copied()),
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Array(element)
            | Type::Option(element) => stack.push(*element),
            Type::Union(members) => stack.extend(members.iter().copied()),
            _ => {}
        }
    }
    false
}

fn push_nominal_deps(ctx: &MirValidationContext<'_>, def: DefId, stack: &mut Vec<TypeId>) {
    if let Some(fields) = ctx.struct_fields.get(&def) {
        for &ft in fields.values() {
            stack.push(ft.semantic_id());
        }
    }
    if let Some(variants) = ctx.enum_variants.get(&def) {
        for &v in variants {
            if let Some(fields) = ctx.variant_fields.get(&v) {
                for &ft in fields.values() {
                    stack.push(ft.semantic_id());
                }
            }
        }
    }
}

/// Align `offset` up to `align` (power of two), returning `None` on overflow.
pub(crate) fn align_up(offset: u32, align: u32) -> Option<u32> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    offset.checked_add(mask).map(|v| v & !mask)
}

pub(crate) fn peel_aliases(ctx: &MirValidationContext<'_>, mut ty: TypeId) -> Option<TypeId> {
    let types = ctx.types.as_table();
    for _ in 0..MAX_ALIAS_DEPTH {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return Some(ty),
        }
    }
    None
}

fn classify_type_id(
    ctx: &MirValidationContext<'_>,
    raw_ty: TypeId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
    in_aggregate: bool,
) -> Result<ValueRepr, LowerError> {
    let Some(ty_id) = peel_aliases(ctx, raw_ty) else {
        return Err(refuse("recursive-type-alias", context));
    };
    if channel_handles.contains(&ty_id) {
        return Ok(ValueRepr::Handle(HandleKind::Channel));
    }
    let types = ctx.types.as_table();
    match types.get(ty_id) {
        Type::Primitive(Primitive::Void) => Ok(ValueRepr::Void),
        Type::Primitive(Primitive::None) => Ok(ValueRepr::Nil),
        Type::Primitive(Primitive::Never) => Ok(ValueRepr::Never),
        Type::Primitive(Primitive::String) => Ok(ValueRepr::Handle(HandleKind::Text)),
        Type::Primitive(Primitive::Ascii) => Ok(ValueRepr::Handle(HandleKind::Ascii)),
        Type::Primitive(Primitive::Bytes) => Ok(ValueRepr::Handle(HandleKind::Bytes)),
        Type::Primitive(Primitive::Regex) => Ok(ValueRepr::Handle(HandleKind::Regex)),
        Type::Primitive(Primitive::Match) => Ok(ValueRepr::Handle(HandleKind::Match)),
        Type::Primitive(Primitive::Value | Primitive::Json) => {
            Ok(ValueRepr::Handle(HandleKind::Value))
        }
        Type::Primitive(Primitive::Decimal) => Ok(ValueRepr::Handle(HandleKind::Decimal)),
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => {
            Ok(ValueRepr::Handle(HandleKind::Inf))
        }
        Type::SizedNumeric(_, NumericWidth::D64 | NumericWidth::DecimalBits(_)) => {
            Ok(ValueRepr::Handle(HandleKind::Decimal))
        }
        Type::Rational => Ok(ValueRepr::Handle(HandleKind::Rational)),
        Type::Complex(_) => Ok(ValueRepr::Handle(HandleKind::Complex)),
        Type::Range(_, _) => Ok(ValueRepr::Handle(HandleKind::Interval)),
        Type::Primitive(Primitive::Int | Primitive::Float | Primitive::Bool)
        | Type::SizedNumeric(_, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::RangedInt { .. }
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::Bits(_) => {
            if let Some(wide_repr) = crate::wide::classify_wide_type(types.get(ty_id)) {
                Ok(wide_repr)
            } else {
                let info = classify_scalar_type(types, ty_id, context)?;
                Ok(ValueRepr::Scalar(info))
            }
        }
        Type::Record(fields) => {
            classify_record(ctx, ty_id, fields, context, visiting, channel_handles)
        }
        Type::Struct(def) => classify_struct(
            ctx,
            ty_id,
            *def,
            None,
            context,
            visiting,
            channel_handles,
            in_aggregate,
        ),
        Type::Tuple(elems) => classify_tuple(ctx, elems, context, visiting, channel_handles),
        Type::BoundedArray { element, capacity } => {
            classify_bounded_array(ctx, *element, *capacity, context, visiting, channel_handles)
        }
        Type::Array(elem)
        | Type::RangedArray { element: elem, .. }
        | Type::Cursor(elem)
        | Type::AsyncCursor(elem, _) => {
            classify_runtime_array(ctx, *elem, context, visiting, channel_handles)
        }
        Type::Promise(inner) => classify_type_id(
            ctx,
            *inner,
            context,
            visiting,
            channel_handles,
            in_aggregate,
        ),
        Type::PromiseFailable(_, _) => Ok(ValueRepr::Handle(HandleKind::Closure)),
        Type::Atomic(elem) => {
            classify_scalar_type(types, *elem, context)?;
            Ok(ValueRepr::Handle(HandleKind::AtomicCell))
        }
        Type::Ref(radix_types::SemanticMutability::Immutable, inner) if matches!(types.get(*inner), Type::Array(elem) if matches!(types.get(*elem), Type::Bits(radix_types::BitsWidth::B8))) =>
        {
            let Type::Array(elem) = types.get(*inner) else {
                return Err(refuse("non-scalar-type", context));
            };
            classify_runtime_array(ctx, *elem, context, visiting, channel_handles)
        }
        Type::Option(inner) => classify_option(ctx, *inner, context, visiting, channel_handles),
        Type::Union(members) => classify_union(ctx, members, context, visiting, channel_handles),
        Type::Enum(def) => classify_enum(
            ctx,
            Some(ty_id),
            *def,
            None,
            context,
            visiting,
            channel_handles,
            in_aggregate,
        ),
        Type::Map(_, _) => Ok(ValueRepr::Handle(HandleKind::Map)),
        Type::Ledger(_, _) => Ok(ValueRepr::Handle(HandleKind::Ledger)),
        Type::Set(_) => Ok(ValueRepr::Handle(HandleKind::Set)),
        Type::BoundedString { .. } => Ok(ValueRepr::Handle(HandleKind::Text)),
        Type::BoundedAscii { .. } => Ok(ValueRepr::Handle(HandleKind::Ascii)),
        Type::Func(sig) if !sig.is_generator => Ok(ValueRepr::Handle(HandleKind::Closure)),
        Type::Applied(base, args) => {
            let Some(base_id) = peel_aliases(ctx, *base) else {
                return Err(refuse("recursive-type-alias", context));
            };
            match types.get(base_id) {
                Type::Struct(def) => classify_struct(
                    ctx,
                    ty_id,
                    *def,
                    Some(args),
                    context,
                    visiting,
                    channel_handles,
                    in_aggregate,
                ),
                Type::Enum(def) => classify_enum(
                    ctx,
                    Some(ty_id),
                    *def,
                    Some(args),
                    context,
                    visiting,
                    channel_handles,
                    in_aggregate,
                ),
                _ => Err(refuse("applied-type", context)),
            }
        }
        _ => Err(refuse("non-scalar-type", context)),
    }
}

fn classify_record<S>(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    fields: &HashMap<Symbol, TypeId, S>,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let Some(interner) = ctx.interner.as_interner() else {
        return Err(refuse("record-needs-interner", context));
    };
    // Lexical label order is the shared record ABI order (never HashMap iteration order).
    let mut ordered: Vec<(Symbol, &str, TypeId)> = fields
        .iter()
        .map(|(&sym, &field_ty)| (sym, interner.resolve(sym), field_ty))
        .collect();
    ordered.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.0.cmp(&b.0.0)));

    let shared = resolve_struct_layout(MirType::semantic(ty_id), ctx).ok();
    let mut resolved_fields = Vec::with_capacity(ordered.len());
    for (sym, _, field_ty) in ordered {
        let repr = classify_type_id(ctx, field_ty, context, visiting, channel_handles, true)?;
        if matches!(repr, ValueRepr::Never) {
            return Err(refuse("never-field", context));
        }
        resolved_fields.push((sym, repr));
    }
    let use_shared = shared
        .as_ref()
        .filter(|sl| shared_layout_compatible(sl, &resolved_fields));

    let mut field_layouts = Vec::with_capacity(resolved_fields.len());
    let mut cursor: u32 = 0;
    let mut max_align: u32 = 1;

    for (sym, repr) in resolved_fields {
        let f_align = repr.storage_align();
        let f_size = repr.storage_size();
        let offset = use_shared
            .and_then(|sl| find_shared_offset(sl, sym))
            .unwrap_or_else(|| align_up(cursor, f_align).unwrap_or(u32::MAX));
        if offset == u32::MAX {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        let end = offset
            .checked_add(f_size)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if end > MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        cursor = cursor.max(end);
        max_align = max_align.max(f_align);
        field_layouts.push(FieldLayout {
            name: sym,
            offset,
            repr,
        });
    }

    let (size, align) = if let Some(sl) = use_shared {
        (sl.size, sl.align.max(1))
    } else {
        let padded = align_up(cursor, max_align)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if padded > MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        (padded, max_align)
    };

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Record(field_layouts),
    }))
}

fn classify_struct(
    ctx: &MirValidationContext<'_>,
    ty_id: TypeId,
    def: DefId,
    applied_args: Option<&[AppliedArg]>,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
    in_aggregate: bool,
) -> Result<ValueRepr, LowerError> {
    if ctx.opaque_structs.contains(&def) {
        return Ok(ValueRepr::Handle(HandleKind::Channel));
    }
    if in_aggregate && (visiting.contains(&ty_id) || is_nominal_in_cycle(ctx, def)) {
        return Ok(ValueRepr::Handle(HandleKind::BoxedStruct(def)));
    }
    if visiting.contains(&ty_id) {
        return Ok(ValueRepr::Handle(HandleKind::BoxedStruct(def)));
    }
    if visiting.len() >= MAX_ALIAS_DEPTH {
        return Err(refuse("applied-type", context));
    }
    let Some(order) = ctx.struct_field_order.get(&def) else {
        return Err(refuse("unknown-struct-fields", context));
    };
    let Some(field_map) = ctx.struct_fields.get(&def) else {
        return Err(refuse("unknown-struct-fields", context));
    };
    let applied_env = match applied_args {
        Some(args) => match ctx.struct_type_params.get(&def) {
            Some(params) => {
                let (bindings, shapes) = build_applied_bindings(params, args, context)?;
                let index = ExistingTypeIndex::build(ctx.types.as_table());
                Some((bindings, shapes, index))
            }
            None if args.is_empty() => None,
            None => return Err(refuse("applied-type", context)),
        },
        None => None,
    };

    let shared = resolve_struct_layout(MirType::semantic(ty_id), ctx).ok();
    visiting.push(ty_id);

    let mut resolved_fields = Vec::with_capacity(order.len());
    for &sym in order {
        let Some(&field_ty) = field_map.get(&sym) else {
            visiting.pop();
            return Err(refuse("unknown-struct-fields", context));
        };
        let resolved_ty = match &applied_env {
            Some((bindings, shapes, index)) => match instantiate_applied_field_with_index(
                ctx, bindings, shapes, index, field_ty, context,
            ) {
                Ok(id) => id,
                Err(err) => {
                    visiting.pop();
                    return Err(err);
                }
            },
            None => field_ty.semantic_id(),
        };
        let repr =
            match classify_type_id(ctx, resolved_ty, context, visiting, channel_handles, true) {
                Ok(r) => r,
                Err(err) => {
                    visiting.pop();
                    return Err(err);
                }
            };
        if matches!(repr, ValueRepr::Never) {
            visiting.pop();
            return Err(refuse("never-field", context));
        }
        resolved_fields.push((sym, repr));
    }

    visiting.pop();

    let use_shared = shared
        .as_ref()
        .filter(|sl| shared_layout_compatible(sl, &resolved_fields));

    let mut field_layouts = Vec::with_capacity(resolved_fields.len());
    let mut cursor: u32 = 0;
    let mut max_align: u32 = 1;

    for (sym, repr) in resolved_fields {
        let f_align = repr.storage_align();
        let f_size = repr.storage_size();
        let offset = use_shared
            .and_then(|sl| find_shared_offset(sl, sym))
            .unwrap_or_else(|| align_up(cursor, f_align).unwrap_or(u32::MAX));
        if offset == u32::MAX {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        let end = offset
            .checked_add(f_size)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if end > MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        cursor = cursor.max(end);
        max_align = max_align.max(f_align);
        field_layouts.push(FieldLayout {
            name: sym,
            offset,
            repr,
        });
    }

    let (size, align) = if let Some(sl) = use_shared {
        (sl.size, sl.align.max(1))
    } else {
        let padded = align_up(cursor, max_align)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if padded > MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        (padded, max_align)
    };

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Struct {
            def,
            fields: field_layouts,
        },
    }))
}

fn shared_layout_compatible(shared: &MirStructLayout, fields: &[(Symbol, ValueRepr)]) -> bool {
    shared.fields.len() == fields.len()
        && shared.fields.iter().zip(fields).all(|(sf, (sym, repr))| {
            sf.name == *sym && sf.size == repr.storage_size() && sf.align == repr.storage_align()
        })
}

fn find_shared_offset(layout: &MirStructLayout, sym: Symbol) -> Option<u32> {
    layout
        .fields
        .iter()
        .find(|f| f.name == sym)
        .map(|f| f.offset)
}

fn classify_tuple(
    ctx: &MirValidationContext<'_>,
    elems: &[TypeId],
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let mut members = Vec::with_capacity(elems.len());
    let mut cursor: u32 = 0;
    let mut max_align: u32 = 1;

    for &elem_ty in elems {
        let repr = classify_type_id(ctx, elem_ty, context, visiting, channel_handles, true)?;
        if matches!(repr, ValueRepr::Never) {
            return Err(refuse("never-field", context));
        }
        let align = repr.storage_align();
        let size = repr.storage_size();
        let offset =
            align_up(cursor, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        let end = offset
            .checked_add(size)
            .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
        if end > MAX_PHYSICAL_LAYOUT_BYTES {
            return Err(refuse("aggregate-layout-overflow", context));
        }
        cursor = end;
        max_align = max_align.max(align);
        members.push(TupleMemberLayout { offset, repr });
    }

    let size =
        align_up(cursor, max_align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align: max_align,
        kind: AggregateLayoutKind::Tuple(members),
    }))
}

fn classify_bounded_array(
    ctx: &MirValidationContext<'_>,
    element: TypeId,
    capacity: radix_types::IndexId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let IndexExpr::Literal(raw_cap) = ctx.types.as_table().get_index(capacity) else {
        return Err(refuse("bounded-array-non-literal-capacity", context));
    };
    let cap =
        u32::try_from(*raw_cap).map_err(|_| refuse("bounded-array-capacity-overflow", context))?;

    let elem_repr = classify_type_id(ctx, element, context, visiting, channel_handles, true)?;
    if matches!(elem_repr, ValueRepr::Never) {
        return Err(refuse("never-element", context));
    }
    let elem_align = elem_repr.storage_align();
    let elem_size = elem_repr.storage_size();
    let elem_stride = align_up(elem_size, elem_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;

    // Header: 8-byte `i64` live length at offset 0 so capacity and live length stay distinct.
    let len_size: u32 = 8;
    let len_align: u32 = 8;
    let data_offset = align_up(len_size, elem_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let elem_bytes = cap
        .checked_mul(elem_stride)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let raw_size = data_offset
        .checked_add(elem_bytes)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let align = len_align.max(elem_align);
    let size =
        align_up(raw_size, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::BoundedArray {
            elem: Box::new(elem_repr),
            capacity: cap,
            elem_stride,
            data_offset,
        },
    }))
}

fn classify_option(
    ctx: &MirValidationContext<'_>,
    inner_raw: TypeId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let Some(payload_ty) = peel_aliases(ctx, inner_raw) else {
        return Err(refuse("recursive-type-alias", context));
    };
    let payload = classify_type_id(ctx, payload_ty, context, visiting, channel_handles, true)?;
    match &payload {
        ValueRepr::Never => return Err(refuse("never-option", context)),
        ValueRepr::Nil => return Err(refuse("nil-option", context)),
        ValueRepr::Physical(PhysicalLayout {
            kind: AggregateLayoutKind::Option { .. },
            ..
        }) => return Err(refuse("nested-option-type", context)),
        _ => {}
    }
    let payload_align = payload.storage_align();
    let payload_size = payload.storage_size();
    let payload_offset =
        align_up(1, payload_align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let raw_size = payload_offset
        .checked_add(payload_size)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let align = payload_align.max(1);
    let size =
        align_up(raw_size, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }
    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Option {
            payload_ty,
            payload: Box::new(payload),
            payload_offset,
        },
    }))
}

fn classify_enum(
    ctx: &MirValidationContext<'_>,
    ty_id: Option<TypeId>,
    def: DefId,
    applied_args: Option<&[AppliedArg]>,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
    in_aggregate: bool,
) -> Result<ValueRepr, LowerError> {
    let already_visiting = ty_id.is_some_and(|id| visiting.contains(&id));
    if in_aggregate && (already_visiting || is_nominal_in_cycle(ctx, def)) {
        return Ok(ValueRepr::Handle(HandleKind::BoxedEnum(def)));
    }
    if already_visiting {
        return Ok(ValueRepr::Handle(HandleKind::BoxedEnum(def)));
    }
    if visiting.len() >= MAX_ALIAS_DEPTH {
        return Err(refuse("applied-type", context));
    }
    let Some(variant_defs) = ctx.enum_variants.get(&def) else {
        return Err(refuse("unknown-enum-variants", context));
    };
    if variant_defs.is_empty() {
        return Err(refuse("empty-enum", context));
    }
    if i32::try_from(variant_defs.len()).is_err() {
        return Err(refuse("aggregate-layout-overflow", context));
    }
    let applied_env = match applied_args {
        Some(args) => match ctx.enum_type_params.get(&def) {
            Some(params) => {
                let (bindings, shapes) = build_applied_bindings(params, args, context)?;
                let index = ExistingTypeIndex::build(ctx.types.as_table());
                Some((bindings, shapes, index))
            }
            None if args.is_empty() => None,
            None => return Err(refuse("applied-type", context)),
        },
        None => None,
    };

    if let Some(id) = ty_id {
        visiting.push(id);
    }
    let mut raw_variants: Vec<(DefId, Vec<(Symbol, ValueRepr)>)> =
        Vec::with_capacity(variant_defs.len());
    let mut max_payload_align: u32 = 1;

    for &variant_def in variant_defs {
        let Some(order) = ctx.variant_field_order.get(&variant_def) else {
            if ty_id.is_some() {
                visiting.pop();
            }
            return Err(refuse("unknown-variant-fields", context));
        };
        let Some(field_map) = ctx.variant_fields.get(&variant_def) else {
            if ty_id.is_some() {
                visiting.pop();
            }
            return Err(refuse("unknown-variant-fields", context));
        };
        let mut fields = Vec::with_capacity(order.len());
        for &sym in order {
            let Some(&field_ty) = field_map.get(&sym) else {
                if ty_id.is_some() {
                    visiting.pop();
                }
                return Err(refuse("unknown-variant-fields", context));
            };
            let resolved_ty = match &applied_env {
                Some((bindings, shapes, index)) => match instantiate_applied_field_with_index(
                    ctx, bindings, shapes, index, field_ty, context,
                ) {
                    Ok(id) => id,
                    Err(err) => {
                        if ty_id.is_some() {
                            visiting.pop();
                        }
                        return Err(err);
                    }
                },
                None => field_ty.semantic_id(),
            };
            let repr = match classify_type_id(
                ctx,
                resolved_ty,
                context,
                visiting,
                channel_handles,
                true,
            ) {
                Ok(r) => r,
                Err(err) => {
                    if ty_id.is_some() {
                        visiting.pop();
                    }
                    return Err(err);
                }
            };
            if matches!(repr, ValueRepr::Never) {
                if ty_id.is_some() {
                    visiting.pop();
                }
                return Err(refuse("never-field", context));
            }
            max_payload_align = max_payload_align.max(repr.storage_align());
            fields.push((sym, repr));
        }
        raw_variants.push((variant_def, fields));
    }
    if ty_id.is_some() {
        visiting.pop();
    }

    let payload_offset = align_up(4, max_payload_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let mut max_end = payload_offset;
    let mut variants = Vec::with_capacity(raw_variants.len());

    for (idx, (variant_def, raw_fields)) in raw_variants.into_iter().enumerate() {
        let tag = i32::try_from(idx).map_err(|_| refuse("aggregate-layout-overflow", context))?;
        let mut cursor = payload_offset;
        let mut fields = Vec::with_capacity(raw_fields.len());
        for (sym, repr) in raw_fields {
            let f_align = repr.storage_align();
            let f_size = repr.storage_size();
            let offset = align_up(cursor, f_align)
                .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
            let end = offset
                .checked_add(f_size)
                .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
            if end > MAX_PHYSICAL_LAYOUT_BYTES {
                return Err(refuse("aggregate-layout-overflow", context));
            }
            cursor = end;
            fields.push(FieldLayout {
                name: sym,
                offset,
                repr,
            });
        }
        max_end = max_end.max(cursor);
        variants.push(VariantLayout {
            def: variant_def,
            tag,
            fields,
        });
    }

    let align = max_payload_align.max(4);
    let size =
        align_up(max_end, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }
    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Enum {
            def,
            payload_offset,
            variants,
        },
    }))
}

fn flatten_union_members(
    ctx: &MirValidationContext<'_>,
    members: &[TypeId],
    out: &mut Vec<Option<TypeId>>,
    context: &str,
) -> Result<(), LowerError> {
    let types = ctx.types.as_table();
    for &member in members {
        let Some(peeled) = peel_aliases(ctx, member) else {
            return Err(refuse("recursive-type-alias", context));
        };
        match types.get(peeled) {
            Type::Union(nested) => flatten_union_members(ctx, nested, out, context)?,
            Type::Option(inner) => {
                flatten_union_members(ctx, &[*inner], out, context)?;
                if !out.iter().any(|entry| match entry {
                    None => true,
                    Some(id) => matches!(types.get(*id), Type::Primitive(Primitive::None)),
                }) {
                    out.push(None);
                }
            }
            Type::Primitive(Primitive::None) => {
                if !out.iter().any(|entry| match entry {
                    None => true,
                    Some(id) => matches!(types.get(*id), Type::Primitive(Primitive::None)),
                }) {
                    out.push(Some(peeled));
                }
            }
            _ => {
                if !out.contains(&Some(peeled)) {
                    out.push(Some(peeled));
                }
            }
        }
    }
    Ok(())
}

fn classify_union(
    ctx: &MirValidationContext<'_>,
    members: &[TypeId],
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let types = ctx.types.as_table();
    let mut flat = Vec::new();
    flatten_union_members(ctx, members, &mut flat, context)?;

    let mut has_none = false;
    let mut non_none: Vec<TypeId> = Vec::new();
    for &entry in &flat {
        match entry {
            None => has_none = true,
            Some(ty_id) if matches!(types.get(ty_id), Type::Primitive(Primitive::None)) => {
                has_none = true;
            }
            Some(ty_id) => non_none.push(ty_id),
        }
    }
    if has_none && non_none.len() == 1 {
        return classify_option(ctx, non_none[0], context, visiting, channel_handles);
    }
    if flat.is_empty() {
        return Err(refuse("empty-union", context));
    }
    if flat.len() == 1 {
        return match flat[0] {
            None => Ok(ValueRepr::Nil),
            Some(ty_id) => classify_type_id(ctx, ty_id, context, visiting, channel_handles, false),
        };
    }
    if i32::try_from(flat.len()).is_err() {
        return Err(refuse("aggregate-layout-overflow", context));
    }

    let mut resolved = Vec::with_capacity(flat.len());
    let mut max_payload_align: u32 = 1;
    let mut max_payload_size: u32 = 0;

    for (idx, entry) in flat.into_iter().enumerate() {
        let repr = match entry {
            None => ValueRepr::Nil,
            Some(ty_id) => classify_type_id(ctx, ty_id, context, visiting, channel_handles, true)?,
        };
        if matches!(repr, ValueRepr::Never) {
            return Err(refuse("never-union-member", context));
        }
        let tag = i32::try_from(idx).map_err(|_| refuse("aggregate-layout-overflow", context))?;
        max_payload_align = max_payload_align.max(repr.storage_align());
        max_payload_size = max_payload_size.max(repr.storage_size());
        resolved.push(UnionMemberLayout {
            ty: entry,
            tag,
            repr,
        });
    }

    let payload_offset = align_up(4, max_payload_align)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let raw_size = payload_offset
        .checked_add(max_payload_size)
        .ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    let align = max_payload_align.max(4);
    let size =
        align_up(raw_size, align).ok_or_else(|| refuse("aggregate-layout-overflow", context))?;
    if size > MAX_PHYSICAL_LAYOUT_BYTES {
        return Err(refuse("aggregate-layout-overflow", context));
    }

    Ok(ValueRepr::Physical(PhysicalLayout {
        size,
        align,
        kind: AggregateLayoutKind::Union {
            payload_offset,
            members: resolved,
        },
    }))
}

fn classify_runtime_array(
    ctx: &MirValidationContext<'_>,
    elem_raw: TypeId,
    context: &str,
    visiting: &mut Vec<TypeId>,
    channel_handles: &HashSet<TypeId>,
) -> Result<ValueRepr, LowerError> {
    let elem = classify_type_id(ctx, elem_raw, context, visiting, channel_handles, true)?;
    if matches!(elem, ValueRepr::Never) {
        return Err(refuse("never-element", context));
    }
    let value_kind = repr_abi_value_kind(&elem);
    Ok(ValueRepr::RuntimeArray(RuntimeArrayInfo {
        elem: Box::new(elem),
        value_kind,
    }))
}

fn scalar_abi_value_kind(info: ScalarInfo) -> Option<u32> {
    match (info.policy, info.ty, info.bit_width) {
        (ScalarPolicy::Bool, Ty::I8, _) => Some(VALUE_KIND_I1),
        (ScalarPolicy::Float, Ty::F32, _) => Some(VALUE_KIND_F32),
        (ScalarPolicy::Float, Ty::F64, _) => Some(VALUE_KIND_F64),
        (
            ScalarPolicy::TrappingSigned
            | ScalarPolicy::WrappingSigned
            | ScalarPolicy::SaturatingSigned,
            Ty::I8,
            8,
        ) => Some(VALUE_KIND_I8),
        (
            ScalarPolicy::TrappingSigned
            | ScalarPolicy::WrappingSigned
            | ScalarPolicy::SaturatingSigned,
            Ty::I16,
            16,
        ) => Some(VALUE_KIND_I16),
        (
            ScalarPolicy::TrappingSigned
            | ScalarPolicy::WrappingSigned
            | ScalarPolicy::SaturatingSigned,
            Ty::I32,
            32,
        ) => Some(VALUE_KIND_I32),
        (
            ScalarPolicy::TrappingSigned
            | ScalarPolicy::WrappingSigned
            | ScalarPolicy::SaturatingSigned,
            Ty::I64,
            64,
        ) => Some(VALUE_KIND_I64),
        (
            ScalarPolicy::TrappingUnsigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::SaturatingUnsigned
            | ScalarPolicy::Bits,
            Ty::I8,
            8,
        ) => Some(VALUE_KIND_U8),
        (
            ScalarPolicy::TrappingUnsigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::SaturatingUnsigned
            | ScalarPolicy::Bits,
            Ty::I16,
            16,
        ) => Some(VALUE_KIND_U16),
        (
            ScalarPolicy::TrappingUnsigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::SaturatingUnsigned
            | ScalarPolicy::Bits,
            Ty::I32,
            32,
        ) => Some(VALUE_KIND_U32),
        (
            ScalarPolicy::TrappingUnsigned
            | ScalarPolicy::WrappingUnsigned
            | ScalarPolicy::SaturatingUnsigned
            | ScalarPolicy::Bits,
            Ty::I64,
            64,
        ) => Some(VALUE_KIND_U64),
        _ => None,
    }
}
