use super::*;

/// Builtin attention mask modes, shared by both source locales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinAttentionPolicy {
    /// Bidirectional attention (reserved until a kernel is available).
    Full,
    /// Attention restricted to the current and preceding positions.
    Causal,
}

impl BuiltinAttentionPolicy {
    /// Resolve a locale-independent policy word.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Self::Full),
            "causal" => Some(Self::Causal),
            _ => None,
        }
    }
}

/// Builtin tensor-edge policy identities. These markers are accepted as the
/// `limes` type argument and are never runtime values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinTensorEdgePolicy {
    /// Clamp out-of-range coordinates onto the nearest in-range edge.
    Clamp,
    /// Mirror coordinates across the edge without duplicating endpoints
    /// (period `2 * (extent - 1)`).
    Reflect,
    /// Fold coordinates back into the shape, modulo the extent.
    Wrap,
}

impl BuiltinTensorEdgePolicy {
    /// Every builtin policy, in declaration order; pack-completeness and
    /// locale walks visit this closed set.
    pub const ALL: [Self; 3] = [Self::Clamp, Self::Reflect, Self::Wrap];

    /// Canonical Latin source type spelling.
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Clamp => "clampa",
            Self::Reflect => "reflexa",
            Self::Wrap => "involuta",
        }
    }

    /// Compiler identity for a canonical Latin source type spelling.
    #[must_use]
    pub fn from_latin(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|policy| policy.latin() == text)
    }
}

/// Overflow policy of a [`Type::RangedInt`] cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntPolicy {
    /// `trapping<W, lo‥hi>`: a store outside the range traps.
    Trapping,
    /// `wrapping<W, lo‥hi>`: a store reduces modulo `hi - lo + 1`, offset by `lo`.
    Wrapping,
    /// `saturating<W, lo‥hi>`: a store clamps into the range.
    Saturating,
}

impl IntPolicy {
    /// Reduce `value` into the inclusive range `lo ‥ hi` of a wrapping cell
    /// (`lo <= hi`): the span and the offset from `lo` are exact as `u128`, and
    /// the difference is taken as a sign and a magnitude, so a value at either
    /// end of the `i128` carrier, or a span of 2^128 (the whole carrier), never
    /// overflows. The same reduction is `faber_ranged_wrapping` in the C runtime.
    #[must_use]
    pub fn wrap_range(value: i128, lo: i128, hi: i128) -> i128 {
        let span = (hi as u128).wrapping_sub(lo as u128);
        if span == u128::MAX {
            return value;
        }
        let span = span + 1;
        let offset = if value >= lo {
            (value as u128).wrapping_sub(lo as u128) % span
        } else {
            let below = span - (lo as u128).wrapping_sub(value as u128) % span;
            if below == span { 0 } else { below }
        };
        (lo as u128).wrapping_add(offset) as i128
    }

    /// Policy word used in diagnostics and pretty-print.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Trapping => "trapping",
            Self::Wrapping => "wrapping",
            Self::Saturating => "saturating",
        }
    }

    /// Canonical Latin identity of the policy word (`exactus`, `modulus`, `saturatus`).
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Trapping => "exactus",
            Self::Wrapping => "modulus",
            Self::Saturating => "saturatus",
        }
    }

    /// Resolve a canonical Latin integer-policy spelling to its [`IntPolicy`].
    #[must_use]
    pub fn from_latin(name: &str) -> Option<Self> {
        match name {
            "exactus" => Some(Self::Trapping),
            "modulus" => Some(Self::Wrapping),
            "saturatus" => Some(Self::Saturating),
            _ => None,
        }
    }
}

/// Overflow policy of a [`Type::PolicyFloat`] cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloatPolicy {
    /// `trapping<W>`: a non-finite value stored into the cell traps.
    Trapping,
    /// `saturating<W>`: evaluates as the bare float; the cell is a type identity.
    Saturating,
}

impl FloatPolicy {
    /// Policy word used in diagnostics and pretty-print (`trapping`/`saturating`).
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Trapping => "trapping",
            Self::Saturating => "saturating",
        }
    }
}

/// Display a ranged float's canonical endpoint spelling from rounded endpoint bits.
#[must_use]
pub fn ranged_float_range_display(lo: u64, hi: u64, hi_inclusive: bool) -> String {
    let bound = |bits| {
        let value = f64::from_bits(bits);
        if value == 0.0 {
            "0.0".to_owned()
        } else if value == f64::INFINITY {
            "∞".to_owned()
        } else if value == f64::NEG_INFINITY {
            "-∞".to_owned()
        } else {
            let text = value.to_string();
            if text.contains('.') || text.contains('e') || text.contains('E') {
                text
            } else {
                format!("{text}.0")
            }
        }
    };
    let glyph = if hi_inclusive { "…" } else { "‥" };
    format!("{} {glyph} {}", bound(lo), bound(hi))
}

/// Display a ranged float's canonical Faber type spelling from rounded endpoint bits.
#[must_use]
pub fn ranged_float_display(
    policy: FloatPolicy,
    width: NumericWidth,
    lo: u64,
    hi: u64,
    hi_inclusive: bool,
) -> String {
    let range = ranged_float_range_display(lo, hi, hi_inclusive);
    format!("{}<{}, {}>", policy.word(), width.faber_marker(), range)
}

/// Built-in primitive and special semantic types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Primitive {
    /// ASCII-only machine text.
    Ascii,

    /// Unicode text.
    String,

    /// Integer; the bare spelling defaults to the machine width (`i64`).
    Int,

    /// Floating-point; the bare spelling defaults to the machine width (`f64`).
    Float,

    /// Boolean.
    Bool,

    /// Null value; nullable slots are modeled with option/union types.
    None,

    /// The void type: an effect-only result carrying no value.
    Void,

    /// Never-returning control-flow type.
    Never,

    /// Unknown escape type for interop or intentionally unchecked values.
    Unknown,

    /// Raw byte buffer: the internal carrier of `lista<b8>`. It has no
    /// source-level type spelling (the `octeti`/`bytes` word is retired), so it
    /// has no `PrimitiveTypeSpec` row and no locale row.
    Bytes,

    /// Compiled regular expression.
    Regex,

    /// One successful regex match: internal only, with no source-level
    /// type spelling. It arises from a `regex` operation and is never named in
    /// a type position, so it has no `PrimitiveTypeSpec` row and no locale row.
    Match,

    /// Object-rooted JSON document, backed by `faber::Json`.
    Json,

    /// Canonical dynamic data value for data formats, backed by `faber::Valor`.
    Value,

    /// Absolute point-in-time (bare spelling = Unix seconds).
    Instant,

    /// Bare host-only signed integer (`signed`, `la`: `signatus`), defaulting to `i64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Signed,

    /// Bare host-only unsigned integer (`unsigned`, `la`: `insignatus`), defaulting to `u64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Unsigned,

    /// Bare host-only fixed-point decimal (`decimal`, `la`: `decimalis`), defaulting to `d64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Decimal,
}

impl Primitive {
    /// Resolve a source-level primitive spelling to its semantic primitive.
    ///
    /// `objectum` and `quidlibet` remain accepted aliases for the unknown
    /// escape type; they do not introduce separate semantic types.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_primitive_type_spec(name).map(|spec| spec.primitive)
    }

    /// Canonical Latin type spelling for this primitive, or its internal family
    /// display label for non-source carriers (`Octeti` → `"lista<b8>"`, `Match` → `"match"`).
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Ascii => "ascii",
            Self::String => "textus",
            Self::Int => "numerus", // Internal legacy conversion-fault label only.
            Self::Float => "fractus",
            Self::Bool => "bivalens",
            Self::None => "nihil",
            Self::Void => "vacuum",
            Self::Never => "numquam",
            Self::Unknown => "ignotum",
            Self::Bytes => "lista<b8>",
            Self::Regex => "regex",
            Self::Match => "match",
            Self::Json => "json",
            Self::Value => "valor",
            Self::Instant => "instans",
            Self::Signed => "signatus",
            Self::Unsigned => "insignatus",
            Self::Decimal => "decimalis",
        }
    }
}

/// Reader-surface row for one primitive type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrimitiveTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic primitive identity represented by this spelling.
    pub primitive: Primitive,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin primitive type surface used before TOML reader packs are loaded.
pub static PRIMITIVE_TYPE_SPECS: &[PrimitiveTypeSpec] = &[
    PrimitiveTypeSpec {
        text: "ascii",
        primitive: Primitive::Ascii,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "textus",
        primitive: Primitive::String,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "numerus", // Internal legacy registry row; formatters use signatus.
        primitive: Primitive::Int,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "fractus",
        primitive: Primitive::Float,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "bivalens",
        primitive: Primitive::Bool,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "nihil",
        primitive: Primitive::None,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "vacuum",
        primitive: Primitive::Void,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "numquam",
        primitive: Primitive::Never,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "ignotum",
        primitive: Primitive::Unknown,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "regex",
        primitive: Primitive::Regex,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "json",
        primitive: Primitive::Json,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "valor",
        primitive: Primitive::Value,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "instans",
        primitive: Primitive::Instant,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "objectum",
        primitive: Primitive::Unknown,
        canonical: false,
    },
    PrimitiveTypeSpec {
        text: "quidlibet",
        primitive: Primitive::Unknown,
        canonical: false,
    },
];

/// Return primitive type rows in deterministic declaration order.
#[must_use]
pub fn primitive_type_specs() -> &'static [PrimitiveTypeSpec] {
    PRIMITIVE_TYPE_SPECS
}

/// Look up a primitive type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_primitive_type_spec(text: &str) -> Option<&'static PrimitiveTypeSpec> {
    PRIMITIVE_TYPE_SPECS.iter().find(|spec| spec.text == text)
}

/// Pop order of a `heap<T, via asc | desc>` priority queue.
///
/// Ascending (`asc`, the default) pops the smallest element first; descending
/// (`desc`) pops the largest. The word is type identity: `heap<T>` and
/// `heap<T, via asc>` are one type, `heap<T, via desc>` is another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeapDirection {
    /// Smallest element pops first (the unwritten default).
    Ascending,
    /// Largest element pops first.
    Descending,
}

impl HeapDirection {
    /// Canonical surface word for this direction.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Ascending => "asc",
            Self::Descending => "desc",
        }
    }

    /// Resolve the parser’s canonical direction key.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match radix_lexer::KeywordId::from_canonical_key(name) {
            Some(radix_lexer::KeywordId::Ascendens) => Some(Self::Ascending),
            Some(radix_lexer::KeywordId::Descendens) => Some(Self::Descending),
            _ => None,
        }
    }
}

/// Source-level collection families with fixed generic arity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectionKind {
    /// `lista`: growable list.
    List,
    /// `tabula`: hash map.
    Map,
    /// The ledger: an insertion-ordered map. The spelling `tabulae` sits one
    /// letter from `tabula` on purpose ("two shades of the same thing"; Roman
    /// account books were called tabulae). It is not a typo; do not "fix" it.
    Ledger,
    /// `copia`: set.
    Set,
    /// `promissum`: async result handle.
    Promise,
    /// `cursor`: synchronous element stream.
    Cursor,
    /// `queue`: FIFO.
    Queue,
    /// `stack`: LIFO.
    Stack,
    /// `heap`: priority queue, optionally bounded and directional.
    Heap,
}

impl CollectionKind {
    /// Resolve a collection spelling to its family through the static Latin
    /// surface.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_collection_type_spec(name).map(|spec| spec.kind)
    }

    /// Canonical Latin type spelling for this collection family.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::List => "lista",
            Self::Map => "tabula",
            Self::Ledger => "tabulae",
            Self::Set => "copia",
            Self::Promise => "fiet",
            Self::Cursor => "fiunt",
            Self::Queue => "queue",
            Self::Stack => "stack",
            Self::Heap => "heap",
        }
    }

    /// Fixed generic arity: one element type, or key and value for the two
    /// map families.
    #[must_use]
    pub fn arity(self) -> usize {
        match self {
            Self::List | Self::Set | Self::Promise | Self::Cursor | Self::Queue | Self::Stack => 1,
            Self::Heap => 1,
            Self::Map | Self::Ledger => 2,
        }
    }

    /// Whether `n` is a legal applied-argument count for this family.
    ///
    /// `lista`, `queue`, and `stack` accept one type argument or a type plus a
    /// magnitudo capacity. Other families stay exact.
    #[must_use]
    pub fn accepts_arity(self, n: usize) -> bool {
        match self {
            Self::List | Self::Queue | Self::Stack => n == 1 || n == 2,
            Self::Heap => (1..=3).contains(&n),
            other => n == other.arity(),
        }
    }

    /// Structured semantic diagnostic issue ID for incorrect generic arity.
    #[must_use]
    pub const fn arity_issue(self) -> &'static str {
        match self {
            Self::List => "lista_arity",
            Self::Map => "tabula_arity",
            Self::Ledger => "tabulae_arity",
            Self::Set => "copia_arity",
            Self::Promise => "promissum_arity",
            Self::Cursor => "cursor_arity",
            Self::Queue => "queue_arity",
            Self::Stack => "stack_arity",
            Self::Heap => "heap_arity",
        }
    }

    /// Lower an applied collection family to its interned semantic type.
    ///
    /// `params` must supply exactly the family's arity many element types (a
    /// debug assertion checks it); capacity, range and shape arguments are
    /// lowered by their own paths, not here.
    pub fn lower(self, types: &mut TypeTable, params: &[TypeId]) -> TypeId {
        debug_assert_eq!(params.len(), self.arity());
        match self {
            Self::List => types.array(params[0]),
            Self::Map => types.map(params[0], params[1]),
            Self::Ledger => types.ledger(params[0], params[1]),
            Self::Set => types.set(params[0]),
            Self::Promise => types.promissum(params[0]),
            Self::Cursor => types.cursor(params[0]),
            Self::Queue => types.queue(params[0]),
            Self::Stack => types.stack(params[0]),
            // The heap's capacity and direction are lowered by their own path;
            // this unary constructor is the default ascending unbounded form.
            Self::Heap => types.heap(params[0], None, HeapDirection::Ascending),
        }
    }
}

/// Reader-surface row for one collection type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectionTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic collection family represented by this spelling.
    pub kind: CollectionKind,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin collection type surface used before TOML reader packs are loaded.
pub static COLLECTION_TYPE_SPECS: &[CollectionTypeSpec] = &[
    CollectionTypeSpec {
        text: "lista",
        kind: CollectionKind::List,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "tabula",
        kind: CollectionKind::Map,
        canonical: true,
    },
    // `tabulae` (ledger) is one letter from `tabula` (map) by design: "two
    // shades of the same thing" (see `CollectionKind::Ledger`).
    CollectionTypeSpec {
        text: "tabulae",
        kind: CollectionKind::Ledger,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "copia",
        kind: CollectionKind::Set,
        canonical: true,
    },
    CollectionTypeSpec {
        text: CollectionKind::Promise.canonical_name(),
        kind: CollectionKind::Promise,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "fiunt",
        kind: CollectionKind::Cursor,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "queue",
        kind: CollectionKind::Queue,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "stack",
        kind: CollectionKind::Stack,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "heap",
        kind: CollectionKind::Heap,
        canonical: true,
    },
];

/// Return collection type rows in deterministic declaration order.
#[must_use]
pub fn collection_type_specs() -> &'static [CollectionTypeSpec] {
    COLLECTION_TYPE_SPECS
}

/// Look up a collection type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_collection_type_spec(text: &str) -> Option<&'static CollectionTypeSpec> {
    COLLECTION_TYPE_SPECS.iter().find(|spec| spec.text == text)
}

/// Source-level tensor-family type identities with dedicated shape/width
/// lowering.
///
/// Parallel to [`CollectionKind`] but deliberately separate: collections lower
/// through `CollectionKind::lower(types, &[TypeId])`, while the tensor family
/// carries dedicated shape/width lowering (`Type::Tensor(elem, shape)`,
/// `Type::Vector(elem, width)`, …) that a flat type-argument list cannot
/// express. Pack completeness and `type_surface` need a closed kind set, so
/// the family gets its own explicit kind rather than free-form keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorFamilyKind {
    /// `tensor`: dense shaped container.
    Tensor,
    /// `vector`: register-class lane vector with one width dimension.
    Vector,
    /// `matrix`: register-class matrix with exactly two shape dimensions.
    Matrix,
    /// `sparsa`: sparse shaped container.
    Sparse,
    /// `atomic`: storage-sensitive cell.
    Atomic,
    /// `intervallum`: numeric interval with a compile-time step.
    Range,
}

/// Reader-surface row for one tensor-family type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorFamilyTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic tensor-family identity represented by this spelling.
    pub kind: TensorFamilyKind,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin tensor-family type surface used before TOML reader packs are loaded.
pub static TENSOR_FAMILY_TYPE_SPECS: &[TensorFamilyTypeSpec] = &[
    TensorFamilyTypeSpec {
        text: "tensor",
        kind: TensorFamilyKind::Tensor,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "vector",
        kind: TensorFamilyKind::Vector,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "matrix",
        kind: TensorFamilyKind::Matrix,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "sparsa",
        kind: TensorFamilyKind::Sparse,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "atomic",
        kind: TensorFamilyKind::Atomic,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "intervallum",
        kind: TensorFamilyKind::Range,
        canonical: true,
    },
];

/// Return tensor-family type rows in deterministic declaration order.
#[must_use]
pub fn tensor_family_type_specs() -> &'static [TensorFamilyTypeSpec] {
    TENSOR_FAMILY_TYPE_SPECS
}

/// Look up a tensor-family type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_tensor_family_type_spec(text: &str) -> Option<&'static TensorFamilyTypeSpec> {
    TENSOR_FAMILY_TYPE_SPECS
        .iter()
        .find(|spec| spec.text == text)
}

impl TensorFamilyKind {
    /// Resolve a tensor-family spelling through the static Latin surface.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_tensor_family_type_spec(name).map(|spec| spec.kind)
    }

    /// Canonical Latin type spelling for this tensor-family head.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
            Self::Sparse => "sparsa",
            Self::Atomic => "atomic",
            Self::Range => "intervallum",
        }
    }
}

/// Typed identity for every canonical compiler-owned type head.
///
/// Maps canonical Latin type-head spellings into a single pure-English enum so
/// parser, resolution, lowering, CLI, contract, and legality passes match on
/// typed variants rather than raw Latin string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltinTypeHead {
    /// Exact rational scalar.
    Rational,
    /// Core primitive (`ascii`, `textus`, `numerus`, `fractus`, `bivalens`, `nihil`, …).
    Primitive(Primitive),
    /// Built-in collection (`lista`, `tabula`, `tabulae`, `copia`, `promissum`, `cursor`, `queue`, `stack`).
    Collection(CollectionKind),
    /// Shaped tensor/vector/matrix/sparse/atomic/interval head.
    TensorFamily(TensorFamilyKind),
    /// Integer overflow policy wrapper (`exactus`, `modulus`, `saturatus`).
    IntPolicy(IntPolicy),
    /// Storage-word array (`verba`).
    Words,
    /// Storage-page array (`paginae`).
    Pages,
    /// Binary complex scalar (`complexus`).
    Complex,
    /// Monomorphic tuple (`iuncta`).
    Tuple,
    /// Labeled structural record (`ratio`).
    Record,
    /// Dynamic SQL row carrier (`series`).
    Series,
    /// Built-in error type (`erratum`).
    Error,
    /// Built-in trapped fault carrier (`trapped`).
    Trapped,
    /// Built-in string-template carrier (`forma`).
    Template,
    /// Parameterized signed integer head (`signatus`).
    Signed,
    /// Parameterized unsigned integer head (`insignatus`).
    Unsigned,
    /// Parameterized raw-bits head (`bits`).
    Bits,
    /// Parameterized fixed-point decimal head (`decimalis`).
    Decimal,
    /// Frame envelope carrier (`scrinium`).
    Frame,
    /// Frame lifecycle enum (`status`).
    Status,
    /// Frame conversation channel (`sermo`).
    Channel,
    /// Outbound directional half-stream view (`meus`).
    SendView,
    /// Inbound directional half-stream view (`tuus`).
    ReceiveView,
}

impl BuiltinTypeHead {
    /// Resolve a canonical Latin type-head spelling to its typed identity.
    #[must_use]
    pub fn from_canonical_name(name: &str) -> Option<Self> {
        if let Some(prim) = Primitive::from_name(name) {
            return Some(Self::Primitive(prim));
        }
        if let Some(collection) = CollectionKind::from_name(name) {
            return Some(Self::Collection(collection));
        }
        if let Some(family) = TensorFamilyKind::from_name(name) {
            return Some(Self::TensorFamily(family));
        }
        if let Some(policy) = IntPolicy::from_latin(name) {
            return Some(Self::IntPolicy(policy));
        }
        match name {
            radix_lexer::RATIONAL_TYPE_KEY => Some(Self::Rational),
            "verba" => Some(Self::Words),
            "paginae" => Some(Self::Pages),
            "complexus" => Some(Self::Complex),
            "iuncta" => Some(Self::Tuple),
            "ratio" => Some(Self::Record),
            "series" => Some(Self::Series),
            "erratum" => Some(Self::Error),
            "trapped" => Some(Self::Trapped),
            "forma" => Some(Self::Template),
            "signatus" => Some(Self::Signed),
            "insignatus" => Some(Self::Unsigned),
            "bits" => Some(Self::Bits),
            "decimalis" => Some(Self::Decimal),
            "scrinium" => Some(Self::Frame),
            "status" => Some(Self::Status),
            "sermo" => Some(Self::Channel),
            "meus" => Some(Self::SendView),
            "tuus" => Some(Self::ReceiveView),
            _ => None,
        }
    }

    /// Canonical Latin type-head spelling for this identity.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Primitive(prim) => prim.canonical_name(),
            Self::Collection(collection) => collection.canonical_name(),
            Self::TensorFamily(family) => family.canonical_name(),
            Self::IntPolicy(policy) => policy.latin(),
            Self::Rational => radix_lexer::RATIONAL_TYPE_KEY,
            Self::Words => "verba",
            Self::Pages => "paginae",
            Self::Complex => "complexus",
            Self::Tuple => "iuncta",
            Self::Record => "ratio",
            Self::Series => "series",
            Self::Error => "erratum",
            Self::Trapped => "trapped",
            Self::Template => "forma",
            Self::Signed => "signatus",
            Self::Unsigned => "insignatus",
            Self::Bits => "bits",
            Self::Decimal => "decimalis",
            Self::Frame => "scrinium",
            Self::Status => "status",
            Self::Channel => "sermo",
            Self::SendView => "meus",
            Self::ReceiveView => "tuus",
        }
    }

    /// Whether this head carries a type-surface capacity argument (`lista`, `queue`,
    /// `stack`, `textus`, `ascii`).
    #[must_use]
    pub const fn is_bounded_capacity_head(self) -> bool {
        matches!(
            self,
            Self::Collection(CollectionKind::List | CollectionKind::Queue | CollectionKind::Stack)
                | Self::Primitive(Primitive::String | Primitive::Ascii)
        )
    }

    /// Whether this head is admitted as a compiler-owned type head in resolution's
    /// name-availability allowlist without requiring a lexical declaration. Signed and
    /// unsigned integer heads are included; directional views are not.
    #[must_use]
    pub const fn is_resolvable_builtin_head(self) -> bool {
        !matches!(
            self,
            Self::SendView
                | Self::ReceiveView
                | Self::TensorFamily(TensorFamilyKind::Vector | TensorFamilyKind::Atomic)
        )
    }

    /// Whether this head names a compiler-owned frame/conversation carrier or directional view.
    #[must_use]
    pub const fn is_frame_carrier_or_view(self) -> bool {
        matches!(
            self,
            Self::Frame | Self::Channel | Self::SendView | Self::ReceiveView
        )
    }

    /// Project this semantic built-in type head onto the AST-level
    /// [`radix_syntax::SyntaxBuiltinTypeHead`] carried across the parser wall.
    #[must_use]
    pub const fn to_syntax(self) -> radix_syntax::SyntaxBuiltinTypeHead {
        use radix_syntax::SyntaxBuiltinTypeHead as Syntax;
        match self {
            Self::Rational => Syntax::Rational,
            Self::Primitive(Primitive::Ascii) => Syntax::Ascii,
            Self::Primitive(Primitive::String) => Syntax::Text,
            Self::Primitive(Primitive::Int) => Syntax::Integer,
            Self::Primitive(Primitive::Float) => Syntax::Float,
            Self::Primitive(Primitive::Bool) => Syntax::Boolean,
            Self::Primitive(Primitive::None) => Syntax::Null,
            Self::Primitive(Primitive::Void) => Syntax::Void,
            Self::Primitive(Primitive::Never) => Syntax::Never,
            Self::Primitive(Primitive::Unknown) => Syntax::Unknown,
            Self::Primitive(Primitive::Bytes) => Syntax::Bytes,
            Self::Primitive(Primitive::Regex) => Syntax::Regex,
            Self::Primitive(Primitive::Match) => Syntax::RegexMatch,
            Self::Primitive(Primitive::Json) => Syntax::Json,
            Self::Primitive(Primitive::Value) => Syntax::DynamicValue,
            Self::Primitive(Primitive::Instant) => Syntax::Instant,
            Self::Primitive(Primitive::Signed) => Syntax::Signed,
            Self::Primitive(Primitive::Unsigned) => Syntax::Unsigned,
            Self::Primitive(Primitive::Decimal) => Syntax::Decimal,
            Self::Collection(CollectionKind::List) => Syntax::List,
            Self::Collection(CollectionKind::Map) => Syntax::Map,
            Self::Collection(CollectionKind::Ledger) => Syntax::Ledger,
            Self::Collection(CollectionKind::Set) => Syntax::Set,
            Self::Collection(CollectionKind::Promise) => Syntax::Promise,
            Self::Collection(CollectionKind::Cursor) => Syntax::Stream,
            Self::Collection(CollectionKind::Queue) => Syntax::Queue,
            Self::Collection(CollectionKind::Stack) => Syntax::Stack,
            Self::Collection(CollectionKind::Heap) => Syntax::Heap,
            Self::TensorFamily(TensorFamilyKind::Tensor) => Syntax::Tensor,
            Self::TensorFamily(TensorFamilyKind::Vector) => Syntax::Vector,
            Self::TensorFamily(TensorFamilyKind::Matrix) => Syntax::Matrix,
            Self::TensorFamily(TensorFamilyKind::Sparse) => Syntax::Sparse,
            Self::TensorFamily(TensorFamilyKind::Atomic) => Syntax::Atomic,
            Self::TensorFamily(TensorFamilyKind::Range) => Syntax::Interval,
            Self::IntPolicy(IntPolicy::Trapping) => Syntax::Trapping,
            Self::IntPolicy(IntPolicy::Wrapping) => Syntax::Wrapping,
            Self::IntPolicy(IntPolicy::Saturating) => Syntax::Saturating,
            Self::Words => Syntax::Words,
            Self::Pages => Syntax::Pages,
            Self::Complex => Syntax::Complex,
            Self::Tuple => Syntax::Tuple,
            Self::Record => Syntax::Record,
            Self::Series => Syntax::Series,
            Self::Error => Syntax::Error,
            Self::Trapped => Syntax::Trapped,
            Self::Template => Syntax::Template,
            Self::Signed => Syntax::Signed,
            Self::Unsigned => Syntax::Unsigned,
            Self::Bits => Syntax::Bits,
            Self::Decimal => Syntax::Decimal,
            Self::Frame => Syntax::Frame,
            Self::Status => Syntax::Status,
            Self::Channel => Syntax::Channel,
            Self::SendView => Syntax::SendView,
            Self::ReceiveView => Syntax::ReceiveView,
        }
    }

    /// Recover the semantic [`BuiltinTypeHead`] from the typed AST head carried
    /// across the parser wall.
    #[must_use]
    pub const fn from_syntax(head: radix_syntax::SyntaxBuiltinTypeHead) -> Self {
        use radix_syntax::SyntaxBuiltinTypeHead as Syntax;
        match head {
            Syntax::Rational => Self::Rational,
            Syntax::Ascii => Self::Primitive(Primitive::Ascii),
            Syntax::Text => Self::Primitive(Primitive::String),
            Syntax::Integer => Self::Primitive(Primitive::Int),
            Syntax::Float => Self::Primitive(Primitive::Float),
            Syntax::Boolean => Self::Primitive(Primitive::Bool),
            Syntax::Null => Self::Primitive(Primitive::None),
            Syntax::Void => Self::Primitive(Primitive::Void),
            Syntax::Never => Self::Primitive(Primitive::Never),
            Syntax::Unknown => Self::Primitive(Primitive::Unknown),
            Syntax::Bytes => Self::Primitive(Primitive::Bytes),
            Syntax::Regex => Self::Primitive(Primitive::Regex),
            Syntax::RegexMatch => Self::Primitive(Primitive::Match),
            Syntax::Json => Self::Primitive(Primitive::Json),
            Syntax::DynamicValue => Self::Primitive(Primitive::Value),
            Syntax::Instant => Self::Primitive(Primitive::Instant),
            Syntax::List => Self::Collection(CollectionKind::List),
            Syntax::Map => Self::Collection(CollectionKind::Map),
            Syntax::Ledger => Self::Collection(CollectionKind::Ledger),
            Syntax::Set => Self::Collection(CollectionKind::Set),
            Syntax::Promise => Self::Collection(CollectionKind::Promise),
            Syntax::Stream => Self::Collection(CollectionKind::Cursor),
            Syntax::Queue => Self::Collection(CollectionKind::Queue),
            Syntax::Stack => Self::Collection(CollectionKind::Stack),
            Syntax::Heap => Self::Collection(CollectionKind::Heap),
            Syntax::Tensor => Self::TensorFamily(TensorFamilyKind::Tensor),
            Syntax::Vector => Self::TensorFamily(TensorFamilyKind::Vector),
            Syntax::Matrix => Self::TensorFamily(TensorFamilyKind::Matrix),
            Syntax::Sparse => Self::TensorFamily(TensorFamilyKind::Sparse),
            Syntax::Atomic => Self::TensorFamily(TensorFamilyKind::Atomic),
            Syntax::Interval => Self::TensorFamily(TensorFamilyKind::Range),
            Syntax::Trapping => Self::IntPolicy(IntPolicy::Trapping),
            Syntax::Wrapping => Self::IntPolicy(IntPolicy::Wrapping),
            Syntax::Saturating => Self::IntPolicy(IntPolicy::Saturating),
            Syntax::Words => Self::Words,
            Syntax::Pages => Self::Pages,
            Syntax::Complex => Self::Complex,
            Syntax::Tuple => Self::Tuple,
            Syntax::Record => Self::Record,
            Syntax::Series => Self::Series,
            Syntax::Error => Self::Error,
            Syntax::Trapped => Self::Trapped,
            Syntax::Template => Self::Template,
            Syntax::Signed => Self::Signed,
            Syntax::Unsigned => Self::Unsigned,
            Syntax::Bits => Self::Bits,
            Syntax::Decimal => Self::Decimal,
            Syntax::Frame => Self::Frame,
            Syntax::Status => Self::Status,
            Syntax::Channel => Self::Channel,
            Syntax::SendView => Self::SendView,
            Syntax::ReceiveView => Self::ReceiveView,
        }
    }
}

/// Whether `ty` is a numeric carrier shape: bare or sized `numerus`/`fractus`
/// plus the modular, saturating, ranged and policy-float cells — the shapes
/// the widening lattice applies to.
pub(super) fn is_numeric_carrier(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(
            Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal,
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
    )
}

/// Diagnostic when `intervallum<T>` is declared with an unsupported bound `T`.
pub const INTERVALLUM_BOUND_MSG: &str = "intervallum bound type must be signatus or instans";

/// v1 `intervallum<T>` bound types: `numerus` (default + sized) and `instans` (default + sized).
#[must_use]
pub fn is_intervallum_bound_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(
            Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Decimal
                | Primitive::Instant
        ) | Type::SizedNumeric(Primitive::Int, _)
            | Type::RangedInt {
                policy: IntPolicy::Trapping,
                ..
            }
            | Type::WitnessRangedInt {
                policy: IntPolicy::Trapping,
                ..
            }
            | Type::SizedInstant(_)
    )
}

/// Diagnostic when `atomic<T>` is declared with an unsupported element `T`.
pub const ATOMIC_ELEMENT_MSG: &str = "atomic element type must be i32 or u32";

/// v1 `atomic<T>` element types: storage-class signed and unsigned 32-bit integers.
#[must_use]
pub fn is_atomic_element_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
    )
}

/// Reason why a `complex<T>` component type is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexComponentIssue {
    /// Component is unsigned (`float[0, E, M]`): complex negation/conjugation requires a sign bit.
    UnsignedFloat,
    /// Component is exponent-only (`float[S, E, 0]`): complex values require a zero representation.
    ExponentOnlyFloat,
    /// Component carries a store policy or range wrapper (`trapping<...>`, `saturating<...>`).
    PolicyFloat,
    /// Component is not a binary floating-point type.
    NotBinaryFloat,
}

/// Validate a `complex<T>` component type.
///
/// Returns:
/// - `Ok(Some(format))` for any admitted concrete bare signed IEEE binary float (`S = 1, M >= 1`).
/// - `Ok(None)` for deferred generic/inference/symbolic-float/error placeholders (re-checked on
///   specialization once concrete).
/// - `Err(issue)` for disallowed concrete component types (unsigned floats, exponent-only floats,
///   policy/ranged floats, integers, decimals, non-numerics).
///
/// # Errors
///
/// Returns [`ComplexComponentIssue`] when `ty` is a concrete type disallowed as a complex component.
pub fn validate_complex_component(
    types: &TypeTable,
    ty: TypeId,
) -> Result<Option<crate::FloatFormat>, ComplexComponentIssue> {
    match types.get(ty) {
        Type::Alias(_, inner) => validate_complex_component(types, *inner),
        Type::Param(_) | Type::Infer(_) | Type::Error => Ok(None),
        Type::SymbolicFloat { sign, exp, mant } => {
            match types.get_index(*sign) {
                IndexExpr::Literal(0) => return Err(ComplexComponentIssue::UnsignedFloat),
                IndexExpr::Literal(v) if *v != 1 => {
                    return Err(ComplexComponentIssue::NotBinaryFloat);
                }
                _ => {}
            }
            if matches!(types.get_index(*mant), IndexExpr::Literal(0)) {
                return Err(ComplexComponentIssue::ExponentOnlyFloat);
            }
            if matches!(types.get_index(*exp), IndexExpr::Literal(e) if *e < 2) {
                return Err(ComplexComponentIssue::NotBinaryFloat);
            }
            if matches!(
                (
                    types.get_index(*sign),
                    types.get_index(*exp),
                    types.get_index(*mant),
                ),
                (
                    IndexExpr::Literal(_),
                    IndexExpr::Literal(_),
                    IndexExpr::Literal(_)
                )
            ) {
                return Err(ComplexComponentIssue::NotBinaryFloat);
            }
            Ok(None)
        }
        Type::Primitive(Primitive::Float) => Ok(Some(crate::FloatFormat::F64)),
        Type::SizedNumeric(Primitive::Float, width) => match width.float_format() {
            Some(fmt) if !fmt.is_signed() => Err(ComplexComponentIssue::UnsignedFloat),
            Some(fmt) if fmt.is_exponent_only() => Err(ComplexComponentIssue::ExponentOnlyFloat),
            Some(fmt) => Ok(Some(fmt)),
            None => Err(ComplexComponentIssue::NotBinaryFloat),
        },
        Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => {
            Err(ComplexComponentIssue::PolicyFloat)
        }
        _ => Err(ComplexComponentIssue::NotBinaryFloat),
    }
}

/// Whether `ty` is a time carrier: bare `instans` or `instans<N>`, the shapes
/// the precision widening lattice applies to.
pub(super) fn is_instans_carrier(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    )
}

/// Check that every `IndexId` embedded in an `IndexExpr` is within bounds.
///
/// Used by [`TypeTable::from_snapshot`] alongside [`type_refs_in_bounds`] so
/// that nested `IndexExpr::Tuple` children cannot smuggle dangling references
/// past the snapshot integrity check.
pub(super) fn index_refs_in_bounds(expr: &IndexExpr, indices_len: usize) -> bool {
    let index_in_bounds = |id: &IndexId| (id.0 as usize) < indices_len;
    match expr {
        IndexExpr::Tuple(dims) => dims.iter().all(index_in_bounds),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => index_in_bounds(base),
        IndexExpr::Divide { numerator, .. } => index_in_bounds(numerator),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_in_bounds(lhs) && index_in_bounds(rhs)
        }
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => true,
    }
}

/// Check that every `TypeId` and `IndexId` embedded in `ty` is within bounds.
///
/// Used by [`TypeTable::from_snapshot`] to reject corrupt snapshots that
/// reference entries beyond the serialized arena.
pub(super) fn type_refs_in_bounds(ty: &Type, types_len: usize, indices_len: usize) -> bool {
    let type_in_bounds = |id: &TypeId| (id.0 as usize) < types_len;
    let index_in_bounds = |id: &IndexId| (id.0 as usize) < indices_len;
    match ty {
        Type::Array(e)
        | Type::Set(e)
        | Type::Promise(e)
        | Type::Cursor(e)
        | Type::Queue(e)
        | Type::Stack(e)
        | Type::Option(e)
        | Type::Atomic(e)
        | Type::Complex(e)
        | Type::Ref(_, e)
        | Type::Alias(_, e) => type_in_bounds(e),
        Type::Heap {
            element, capacity, ..
        } => type_in_bounds(element) && capacity.is_none_or(|cap| index_in_bounds(&cap)),
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => type_in_bounds(k) && type_in_bounds(v),
        Type::Range(e, step) => type_in_bounds(e) && index_in_bounds(step),
        Type::Record(fields) => fields.values().all(type_in_bounds),
        Type::Tuple(elems) => elems.iter().all(type_in_bounds),
        Type::Union(members) | Type::Intersection(members) => members.iter().all(type_in_bounds),
        Type::Applied(base, args) => {
            type_in_bounds(base)
                && args.iter().all(|arg| match arg {
                    AppliedArg::Type(id) => type_in_bounds(id),
                    AppliedArg::Size(id) => index_in_bounds(id),
                    AppliedArg::Policy(_) => true,
                })
        }
        Type::Func(sig) => {
            sig.params.iter().all(|p| type_in_bounds(&p.ty))
                && type_in_bounds(&sig.ret)
                && sig.err.is_none_or(|e| type_in_bounds(&e))
                && sig.type_params.iter().all(|param| match &param.constraint {
                    TypeParamConstraint::Any
                    | TypeParamConstraint::Float
                    | TypeParamConstraint::Signed
                    | TypeParamConstraint::Unsigned
                    | TypeParamConstraint::Bits
                    | TypeParamConstraint::Word
                    | TypeParamConstraint::Page
                    | TypeParamConstraint::Decimal => true,
                    TypeParamConstraint::OneOf(ids) => ids.iter().all(type_in_bounds),
                    TypeParamConstraint::Implements(refs) => refs
                        .iter()
                        .all(|contract| contract.args.iter().all(type_in_bounds)),
                })
        }
        Type::Tensor(e, s) | Type::Vector(e, s) | Type::Matrix(e, s) | Type::Sparse(e, s) => {
            type_in_bounds(e) && index_in_bounds(s)
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            type_in_bounds(element) && index_in_bounds(capacity)
        }
        Type::RangedArray { element, .. } => type_in_bounds(element),
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => index_in_bounds(capacity),
        Type::SymbolicFloat { sign, exp, mant } => {
            index_in_bounds(sign) && index_in_bounds(exp) && index_in_bounds(mant)
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => index_in_bounds(width),
        Type::SymbolicDecimal { width, scale } => index_in_bounds(width) && index_in_bounds(scale),
        Type::Point(space) => space.refs_in_bounds(types_len, indices_len),
        Type::Field {
            domain, element, ..
        } => domain.refs_in_bounds(types_len, indices_len) && type_in_bounds(element),
        Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => true,
    }
}
