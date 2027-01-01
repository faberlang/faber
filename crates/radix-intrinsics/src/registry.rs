//! Immutable signature recipes for compiler-owned methods and constructors.
//!
//! Rows own canonical names, declared arities, parameter/result recipes, diagnostic issue
//! overrides, and lowering tags. They contain no arena-local type IDs: semantic analysis
//! interprets the recipes using the receiver's type components and its own inference state.
//! Directional conversation views have a separate name-only catalog because their typing is
//! bespoke. Locale spellings, final shape constraints, and target implementations live elsewhere.
//!
//! Method keys are `(receiver, name, generic count, value count)`; namespace keys substitute
//! an owner string for the receiver. Value counts exclude the receiver and generics, and
//! parameter recipes are in argument order. Catalog invariant tests check complete-key
//! uniqueness and require namespace rows to declare generics. Construction here does not
//! validate arbitrary public row values, emit diagnostics, access files, or launch processes.
//!
//! `lib.rs` owns indexes and lookup ambiguity policy. Semantic recipe interpretation lives in
//! `radix-semantic/src/passes/typecheck/intrinsics.rs`; namespace constructors are handled in
//! its neighbouring `call.rs` and `tensor_type_directed.rs`. Lowering tags guide consumers such
//! as `radix-mir-lower/src/lower/runtime.rs`, but a row is not a target-support guarantee.

use radix_types::{
    GenericParamSort, MirAtomicOp, MirBinaryMathFunction, MirCollectionOp, MirComplexOp,
    MirMathFunction, WordBitOp,
};

/// Canonical method-name identity, independent of receiver and overload.
///
/// A name alone does not prove that a method exists on a receiver or that its
/// signature is valid. Use the catalog lookup for those decisions.
macro_rules! intrinsic_ids {
    ($($variant:ident => $key:literal,)*) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum IntrinsicId {
            $(#[doc = concat!("Canonical method key `", $key, "`.")] $variant,)*
        }

        impl IntrinsicId {
            /// Return the canonical locale-pack key.
            #[must_use]
            pub const fn canonical_key(self) -> &'static str {
                match self { $(Self::$variant => $key,)* }
            }

            /// Recognize a canonical key; reader-locale aliases are not accepted.
            #[must_use]
            pub fn from_canonical_key(key: &str) -> Option<Self> {
                match key { $($key => Some(Self::$variant),)* _ => None }
            }
        }
    };
}

intrinsic_ids! {
    Clz => "clz",
    Ctz => "ctz",
    Ones => "ones",
    Rotl => "rotl",
    Rotr => "rotr",
    Bswap => "bswap",
    Attention => "attention",
    Scatter => "scatter",
    Scaled => "scaled",
    Routed => "routed",
    Build => "strue",
    TextBytes => "prospectus_octetorum",
    ActivationTanh => "activatio_tanh",
    SumAxis => "summa_axis",
    Abs => "abs",
    Detach => "detach",
    Get => "accipe",
    Above => "above",
    AboveEq => "aboveeq",
    Acos => "acos",
    Acosh => "acosh",
    Add => "adde",
    Added => "addita",
    AddedBias => "addita_bias",
    Flip => "alterna",
    Flipped => "alternata",
    Append => "appende",
    HeapPush => "inice",
    HeapPop => "exime",
    HeapPeek => "inspice",
    HeapIsEmpty => "inanis",
    Apply => "applica",
    Approx => "approximata",
    At => "apud",
    Argmax => "argmaxima",
    Argmin => "argminima",
    Argsort => "argsort",
    Ascii => "ascii",
    Asin => "asin",
    Asinh => "asinh",
    Atan => "atan",
    Atan2 => "atan2",
    Atanh => "atanh",
    Below => "below",
    BelowEq => "beloweq",
    Cbrt => "cbrt",
    Ceiling => "ceiling",
    Eq => "eq",
    Neq => "neq",
    Clamp => "clamp",
    Keys => "claves",
    Group => "coetus",
    FindAll => "collecta",
    CompareExchange => "compare_exchange",
    Complement => "complementa",
    Complemented => "complementata",
    BitAnd => "coniuncta",
    BitAndAssign => "coniunge",
    Conj => "conj",
    Matches => "consentit",
    Contains => "continet",
    Control => "control",
    Converse => "conversa",
    Cos => "cos",
    Cosh => "cosh",
    CountNonzero => "count_nonzero",
    Create => "crea",
    Cross => "cross",
    CrossEntropy => "cross_entropy",
    Cumulate => "cumulata",
    Iterator => "cursor",
    RemoveFirst => "decapita",
    Delete => "dele",
    Densify => "densata",
    RemoveLast => "detrahe",
    ShiftRight => "dextra",
    ShiftedRight => "dextrata",
    Difference => "differentia",
    Digit => "digit",
    BitOr => "disiuncta",
    BitOrAssign => "disiunge",
    Shift => "disloco",
    Divide => "divida",
    Split => "divide",
    Divided => "divisa",
    Dot => "dot",
    Dot4 => "dot4",
    Exchange => "exchange",
    Drain => "exhauri",
    Exp => "exp",
    Exp2 => "exp2",
    Expanded => "expande",
    Expm1 => "expm1",
    Extend => "extende",
    Filter => "filtrata",
    Finish => "fini",
    EndsWith => "finis",
    Finite => "finite",
    Flatten => "flatten",
    Floor => "floor",
    Fma => "fma",
    View => "formata",
    Gather => "gather",
    Gelu => "gelu",
    Has => "habet",
    Hypot => "hypot",
    Sink => "immerge",
    Infinite => "infinite",
    StartsWith => "initium",
    Intersect => "inter",
    Intersection => "intersectio",
    Join => "conglutina",
    Find => "inventa",
    TextFind => "reperi",
    Text => "inventum",
    Invert => "inversa",
    Determinant => "determinans",
    Reverse => "inverte",
    LayerNorm => "layer_norm",
    Ldexp => "ldexp",
    Lerp => "lerp",
    Letter => "letter",
    Edge => "limes",
    Ln => "ln",
    Load => "load",
    Log10 => "log10",
    Log1p => "log1p",
    Log2 => "log2",
    Length => "longitudo",
    Capacity => "capacitas",
    Ordinal => "ordinalis",
    Indices => "indices",
    Pairs => "paria",
    LeftFiber => "fibra_sinistra",
    RightFiber => "fibra_dextra",
    Compose => "compone",
    Lower => "lower",
    Greater => "maior",
    Uppercase => "maiuscula",
    Map => "mappata",
    Materialize => "materialize",
    Matmul => "matmul",
    Max => "maxima",
    AtLeast => "maxime",
    Maximum => "maximus",
    Mean => "mean",
    Min => "minima",
    AtMost => "minime",
    Minimum => "minimus",
    Less => "minor",
    Lowercase => "minuscula",
    ModuloAssign => "modula",
    Modulo => "modulata",
    Multiply => "multiplica",
    Multiplied => "multiplicata",
    Escape => "munita",
    Replace => "muta",
    Nan => "nan",
    Negate => "nega",
    Negated => "negativa",
    Named => "nominatus",
    Norm => "norm",
    Normalize => "normalize",
    Drop => "omissa",
    All => "omnia",
    Sort => "ordina",
    Sorted => "ordinata",
    Set => "ponde",
    Put => "pone",
    Power => "power",
    Take => "prima",
    First => "primus",
    TopK => "topk",
    Start => "principium",
    Any => "quilibet",
    Rank => "rank",
    Trim => "recide",
    Reduce => "reducta",
    Relu => "relu",
    FindMatching => "reperta",
    Bisect => "biseca",
    Commuta => "commuta",
    Position => "positio",
    Insere => "insere",
    Fill => "reple",
    Reshape => "reshape",
    RmsNorm => "rms_norm",
    Rope => "rope",
    RopeHalf => "rope_half",
    Round => "round",
    Slice => "sectio",
    Shape => "shape",
    Sigmoid => "sigmoid",
    Sign => "sign",
    Silu => "silu",
    Sin => "sin",
    SinCos => "sincos",
    Sinh => "sinh",
    ShiftLeft => "sinistra",
    ShiftedLeft => "sinistrata",
    LogSumExp => "logsumexp",
    Softmax => "softmax",
    SoftmaxCausal => "softmax_causal",
    Space => "space",
    Rsqrt => "rsqrt",
    Sqrt => "sqrt",
    Store => "store",
    Subset => "subset",
    Subseteq => "subseteq",
    Subtracted => "subtracta",
    Subtract => "subtrahe",
    Sum => "summa",
    Supset => "supset",
    Supseteq => "supseteq",
    DifferenceSymmetric => "symmetrica",
    Tan => "tan",
    Tanh => "tanh",
    End => "terminus",
    Transpose => "transpose",
    Permute => "permute",
    Concat => "concat",
    Truncate => "truncate",
    TakeLast => "ultima",
    Last => "ultimus",
    Union => "unio",
    UnionShared => "union",
    Upper => "upper",
    IsEmpty => "vacua",
    Values => "valores",
}

/// A dispatch family for compiler-owned receiver methods, not a complete semantic type.
///
/// Bounded forms and some distinct semantic types share a family. The ordered mapping is owned
/// by `receivers_for_type` in `lib.rs`; element, shape, access, and target restrictions remain
/// consumer checks. A family alone neither authorizes a source spelling nor proves a call valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntrinsicReceiver {
    /// Single-scalar text receiver family (`string[1]` and `ascii[1]`), reserved for scalar classification methods.
    ScalarText,
    /// List methods, also shared by byte buffers; capacity and length ranges stay in the type.
    List,
    /// Map methods parameterized by key and value types; callers adapt ledger receivers here.
    Map,
    /// Set methods parameterized by the element type.
    Set,
    /// Text methods, also used after the ASCII family for bounded ASCII receivers.
    String,
    /// ASCII cursor methods; bare ASCII uses only this family, not the text family.
    Ascii,
    /// Fixed-width integer and raw-bit methods.
    WordBits,
    /// Shared integer/float methods; float and modular-word restrictions are checked elsewhere.
    Numeric,
    /// Float-specific rounding and scalar math, tried before the shared numeric family.
    Float,
    /// Decimal-specific scalar math (`d64` and bare `decimal`), tried before shared numeric.
    Decimal,
    /// Tensor methods whose element/shape legality is established during semantic analysis.
    Tensor,
    /// Finite computational space introspection.
    Space,
    /// Point-receiver queries delegating to the point's declared domain.
    Point,
    /// Fixed-shape, rank-two register values; numeric element and shape rules are separate.
    Matrix,
    /// Sparse tensor methods; semantic analysis requires numeric elements.
    Sparse,
    /// Fixed-length register vectors; element and lane constraints are checked by consumers.
    Vector,
    /// Numeric interval queries and algebra; stride restrictions are not encoded here.
    Range,
    /// Atomic-cell operations; payload and storage support are not implied by this tag.
    Atomic,
    /// FIFO queue methods for plain and capacity-bounded receivers.
    Queue,
    /// LIFO stack methods for plain and capacity-bounded receivers.
    Stack,
    /// Priority queue, with optional static capacity.
    Heap,
    /// Compiled regex methods operating on text, including matching and replacement.
    Regex,
    /// Regex match accessors; the match type is reached through inference, not a source type name.
    Match,
    /// First-class complex numbers `complex<T>` (`cf32`, `cf64`, `complex<float[E, M]>`).
    Complex,
}

/// A value-parameter recipe interpreted in the receiver's semantic type context.
///
/// Recipes are not type IDs or runtime layouts. Element/key/value components must be available
/// where required; scalar `Inner` falls back to the receiver type. Callback and tensor recipes
/// need specialized inference or shape checks rather than a fixed monomorphic signature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicParamKind {
    /// A checked point belonging to the receiver space.
    SpacePoint,
    /// Receiver element type, or the whole receiver type for a scalar numeric method.
    Inner,
    /// Map key type `K`; requires keyed receiver context.
    Key,
    /// Map value type `V`; requires keyed receiver context.
    Value,
    /// A `numerus` index/count/axis slot; bounds and marker rules are checked separately.
    IntIndex,
    /// A text value, independent of the receiver element type.
    String,
    /// Regex replacement: text, or a syntactic one-argument match-to-text closure.
    /// The checker selects callback typing from the argument expression; this is not an
    /// ordinary union of text and function types.
    StringOrReplacer,
    /// A set of the receiver element type, for set algebra and subset tests.
    SetInner,
    /// A one-argument element-to-boolean callback for filtering, testing, or searching.
    Predicate,
    /// An element-to-inferred-result callback, also used to infer a sort key.
    Mapper,
    /// A two-argument `(accumulator, element) -> accumulator` callback.
    /// Specialized higher-order checking relates its accumulator type to the seed slot.
    Reducer,
    /// The seed value sharing the reducer accumulator type, not a receiver element by default.
    Accumulator,
    /// A numeric list used for shape, offset, or coordinate arguments.
    /// Tensor-family checking admits integer element widths structurally; rank, bounds, and
    /// allowed shape holes depend on the method rather than this recipe alone.
    IntArray,
    /// A list of the receiver element type, used for flat tensor data and list extension.
    ElementArray,
    /// A rank-one `u32` tensor of row IDs for `gather`, with an inferred extent `n`.
    /// The extent determines the result row count. A list is not interchangeable with this
    /// tensor operand; shape constraints relate the argument to the gather result.
    TensorIndexIds,
    /// A rank-one tensor of i32 or u32 IDs for static-axis indexed operations.
    /// Specialized checking must select the element type and relate the extent.
    TensorIntegerIds,
    /// The whole receiver type, used for interval and register-value operands.
    /// Specialized matrix/vector checking can refine this placeholder, for example to accept
    /// a vector in matrix `applica` or a scalar in vector multiplication.
    ReceiverSelf,
    /// A tensor with the receiver element type and an independent shape hole.
    /// Element compatibility is strict; broadcasting and method-specific shape constraints
    /// must be checked separately rather than forcing the peer shape equal to the receiver.
    TensorPeer,
    /// A same-element tensor with an independent shape hole for matrix contraction.
    /// The checker constrains rank two and matching inner dimensions, not broadcasting.
    TensorMatmulPeer,
    /// Exactly the atomic cell payload type; no scalar-receiver fallback applies.
    AtomicElement,
    /// Exponent argument for `.ldexp(k)`: any fixed-width scalar integer (signed or unsigned,
    /// including policy/ranged integer slots, excluding `d64`/`inf`), or for shaped receivers
    /// (`Tensor`, `Vector`, `Matrix`) an equal-shape fixed-integer container of the same family.
    LdexpExponent,
}

/// A result-type recipe, resolved during semantic analysis rather than by this catalog.
///
/// The receiver provides element/key/value types. Mapper and reducer results require callback
/// inference; shape-changing methods can refine nominally receiver-preserving recipes. These
/// tags describe value results, independently of a row's alternate-exit policy. Optional reads
/// use ordinary nullable types, not sentinel indices or an extra layer of optionality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicReturnKind {
    /// An immutable byte-list reference tied to the text receiver.
    TextBytesView,
    /// No value result (`vacuum`); the mutation classifier treats this as an in-place method.
    Void,
    /// A boolean predicate result.
    Bool,
    /// A shaped boolean mask (`tensor<bool, S>`, `vector<bool, [N]>`, `matrix<bool, [R, C]>`).
    ShapedBoolMask,
    /// A bare `numerus` result, commonly a length, count, rank, or match offset.
    Int,
    /// A text result, not the receiver element type.
    String,
    /// A single-scalar string result (`string[1]`).
    StringOne,
    /// A single-scalar string or `none` for an unavailable element read (`string[1] ∪ none`).
    OptionStringOne,
    /// A single-scalar ASCII result (`ascii[1]`).
    AsciiOne,
    /// A single-scalar ASCII or `none` for an unavailable element read (`ascii[1] ∪ none`).
    OptionAsciiOne,
    /// The receiver element or atomic payload type; sparse reads use zero for absent entries.
    Inner,
    /// The map value type `V`, used for the checked `tabula.apud` read.
    Value,
    /// The numeric receiver element type; nonnumeric elements are diagnosed by the checker.
    NumericInner,
    /// Numeric reduction total, using the same typing helper as the `summa` construct.
    /// Host bounded integers widen to signed/unsigned 64-bit totals; float, unbounded, and
    /// device-function elements retain their type. This is not a runtime overflow policy.
    NumericSum,
    /// An element or `nihil` when an optional read/removal/search finds nothing.
    /// Existing nullable elements are not wrapped again. The checker returns the element
    /// directly for list-end reads on length-ranged arrays; predicate searches stay nullable.
    OptionInner,
    /// A map value or `nihil` for a missing key; already-nullable values are not rewrapped.
    OptionValue,
    /// A list of receiver elements, normally unbounded.
    /// For tensor/sparse `magnitudines`, the checker instead produces numeric extents and
    /// bounds the list by rank when rank is statically known.
    ArrayInner,
    /// A list of bare `numerus` indices, as for a stable argsort permutation.
    ArrayInt,
    /// The `iuncta<lista<T>, lista<numerus>>` pair carrying a stable top-k selection's
    /// values and source indices.
    TopKPair,
    /// Ordered immutable list of `record<left: point<L>, right: point<R>>` true pairs of a
    /// binary relation point in canonical right-fastest order.
    RelationPairs,
    /// Ordered immutable list of opposite-endpoint points for a fixed-endpoint fiber of a
    /// binary relation or the inverse image (`right_fiber`) of a finite mapping.
    RelationFiber,
    /// The `iuncta<tensor<T, S'>, tensor<u32, S'>>` pair carrying per-slice tensor top-k
    /// values and zero-based axis-local `u32` indices, distinct from list [`Self::TopKPair`].
    TensorTopkPair,
    /// A list of map keys; iteration order is not specified by this result recipe.
    ArrayKey,
    /// A list of map values; iteration order is not specified by this result recipe.
    ArrayValue,
    /// A set of receiver elements, as for set filtering or algebra.
    SetInner,
    /// Same-width unsigned integer; raw-bit receivers retain their raw-bit type.
    SameWidthUnsigned,
    /// The receiver type unless specialized checking computes a changed shape.
    /// Shape-changing tensor methods use fresh shape inference; matrix transpose and matrix
    /// application also refine their result rather than copying the receiver type blindly.
    SameAsReceiver,
    /// A receiver-shaped result or `nihil`, for partial interval algebra or matrix inversion.
    OptionReceiver,
    /// A numeric extremum index, or `nihil` for an empty source; never a `-1` sentinel.
    /// Semantic analysis requires numeric elements. Tie and floating-point selection behavior
    /// belong to the `MirCollectionOp` extrema operations, not to this type recipe.
    OptionInt,
    /// Optional scalar index returned by text search.
    OptionTextIndex,
    /// The `iuncta<T, T>` pair carrying `(sin(x), cos(x))` of one scalar float receiver.
    SinCosPair,
    /// A bare `numerus` result for float rounding; the input float width is not preserved.
    IntFromFloat,
    /// Float mean result: `fractus<f64>` for integer elements, matching width for floats.
    /// Unsupported elements/widths are rejected by the checker rather than using integer division.
    FloatFromElement,
    /// A dense tensor retaining the sparse receiver element type and shape.
    DenseFromSparse,
    /// A tensor retaining the element type with gather-derived shape `[n, last extent]`.
    /// The result initially has a fresh shape hole; tensor constraints relate `n` to the
    /// rank-one ID tensor. This recipe alone does not validate row indices or dimensions.
    GatherShape,
    /// A list of the inferred mapper result type, resolved in the higher-order checker.
    MapperArray,
    /// A set of the inferred mapper result type, not a list (`copia.mappata`).
    MapperSet,
    /// The inferred accumulator type shared by the seed and reducer result.
    ReducerInfer,
    /// A list of inferred accumulator values for a serial prefix scan.
    /// The seed is not included: one updated value is appended per source element, so an empty
    /// source yields an empty list.
    ReducerArray,
    /// A list of text segments, as for text or regex splitting.
    StringArray,
    /// An inferred regex match or `nihil` when no match exists; no source type name is required.
    OptionMatch,
    /// A list of inferred regex matches; an empty list means no matches.
    MatchArray,
    /// Text or `nihil` for an unavailable read/capture.
    /// For capture groups, absence includes both a nonexistent group and a nonparticipating one.
    OptionString,
    /// A `cursor<string[1]>` for walking text scalars, not byte offsets.
    CursorStringOne,
    /// A `cursor<ascii[1]>` for walking ASCII scalars, not byte offsets.
    CursorAsciiOne,
    /// The type bound to the first declared type generic, validated as a tensor for `formata`.
    GenericType,
}

/// A dispatch tag for lowering, not a proof of target availability.
///
/// Direct operations can be extracted without interpretation. Higher-order and special tags
/// require dedicated lowering paths. `CodegenOnly` means no direct operation is recorded here;
/// it does not prohibit a MIR consumer from implementing a special expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicMirKind {
    /// A single-word bit operation awaiting its dedicated MIR owner.
    WordBit(WordBitOp),
    /// A direct collection/math operation; arguments and result still require validated types.
    Collection(MirCollectionOp),
    /// A direct atomic operation; receiver storage and payload legality are checked elsewhere.
    Atomic(MirAtomicOp),
    /// Short-circuit predicate conjunction over a list; empty input is true.
    HigherOrderAll,
    /// Short-circuit predicate disjunction over a list; empty input is false.
    HigherOrderAny,
    /// First list element satisfying the predicate, or `nihil`; stops at the first match.
    HigherOrderFind,
    /// First list index satisfying the predicate, or `nihil`; stops at the first match.
    HigherOrderPosition,
    /// Append each source element in order, in place, through a dedicated loop expansion.
    /// There is no callback and no single collection operation for the whole join.
    ListExtend,
    /// Checked in-place insertion, expanded to MIR control flow.
    ListInsert,
    /// Checked in-place exchange, expanded to MIR control flow.
    ListSwap,
    /// A checked, source-bound byte slice view, requiring specialized lowering.
    ByteSliceView,
    /// A zero-copy byte view of a text receiver.
    TextBytesView,
    /// A checked, source-bound contiguous tensor window; requires specialized lowering.
    TensorSliceView,
    /// A character classification predicate, returning a Boolean for one Unicode scalar.
    CharClassification(radix_types::CharClassification),
    /// A floating-point classification predicate, returning a Boolean for one float scalar.
    FloatClassification(radix_types::FloatClassification),
    /// Callback-based filtering of a list or set, preserving the collection family.
    HigherOrderFilter,
    /// Callback-based mapping with an inferred output element type for lists or sets.
    HigherOrderMap,
    /// Seeded serial fold with a shared accumulator type and one final result.
    HigherOrderReduce,
    /// Key-selector sorting, with numeric or text keys.
    /// The catalog retains both in-place and copy-result rows; current semantic checking
    /// accepts the in-place form and rejects keyed copy-sort as `sorted_key_retired`.
    HigherOrderSortBy,
    /// A scalar math function lifted over vector lanes or matrix cells by MIR
    /// expansion. The row carries the function itself; float-only classification
    /// follows [`MirMathFunction::float_only`], so absolute value admits integer
    /// elements.
    RegisterMath(MirMathFunction),
    /// Seeded serial prefix scan, expanded by MIR lowering into collection operations.
    HigherOrderScan,
    /// No direct MIR operation recorded in this row.
    /// Consumers may implement specialized lowering (for example numeric operators or `SiLU`)
    /// or refuse the method; this tag alone establishes neither support nor refusal.
    CodegenOnly,
    /// A tensor edge-policy operation requiring a resolved policy payload during MIR lowering.
    TensorEdgePolicy,
    /// A scalar complex operation (`conj`, `abs`, `norm`, `exp`, `ln`, `sqrt`, `sin`, `cos`).
    Complex(MirComplexOp),
}

/// An arena-independent default for a declared catalog generic.
///
/// Semantic analysis interns the represented type in its own arena before generic binding;
/// the catalog stores neither a type ID nor an inference variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogGenericDefault {
    /// The primitive `valor` payload default for an untyped conversation view.
    Value,
    /// A concrete compiler-owned policy word, such as `interleaved` or `full`.
    PolicyWord(&'static str),
}

/// An ordered generic declaration stored without arena-local symbols or types.
///
/// Semantic setup must intern the name before typechecking translates it to a descriptor and
/// uses the shared generic binder. This type stores declarations only: constructors do not
/// validate names or sort/default compatibility. An empty generic slice on a method row means
/// explicit angle-bracket arguments are not accepted by semantic checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogGenericParam {
    /// Canonical binder name, pre-interned by semantic setup; not a localized source spelling.
    pub name: &'static str,
    /// Whether binding supplies a type, a magnitude, or another supported generic sort.
    pub sort: GenericParamSort,
    /// Default when the caller omits this argument; `None` makes the declaration required.
    pub default: Option<CatalogGenericDefault>,
}

impl CatalogGenericParam {
    /// Declare a required type generic with `name` stored verbatim and no interning or validation.
    #[must_use]
    pub const fn typus(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Type,
            default: None,
        }
    }

    /// Declare a type generic defaulting to primitive `valor` when omitted.
    ///
    /// Stores `name` verbatim; semantic analysis resolves the default in its own type arena.
    #[must_use]
    pub const fn typus_default_valor(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Type,
            default: Some(CatalogGenericDefault::Value),
        }
    }

    /// Declare a required magnitude generic, such as a tensor rotation dimension.
    #[must_use]
    pub const fn magnitudo(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Size,
            default: None,
        }
    }

    /// Declare a required compile-time policy generic (`via V`).
    #[must_use]
    pub const fn via(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Policy,
            default: None,
        }
    }

    /// Declare a compile-time policy generic with a concrete default word and
    /// the words the row admits. The word list is stored on the owning row's
    /// `valid_via_words`; this constructor records only the declaration and
    /// default.
    #[must_use]
    pub const fn via_words(
        name: &'static str,
        default: &'static str,
        _words: &'static [&'static str],
    ) -> Self {
        Self {
            name,
            sort: GenericParamSort::Policy,
            default: Some(CatalogGenericDefault::PolicyWord(default)),
        }
    }
}

/// Lifecycle status of a compiler-owned intrinsic across language editions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicLifecycle {
    /// Active, supported intrinsic with no deprecation advisory.
    Active,
    /// Soft-deprecated intrinsic prior to retirement; `replacement` names the canonical
    /// Latin intrinsic key and is projected through `LocalePack::intrinsic_surface(...)`
    /// when emitting diagnostics and `MachineApplicable` `TextEdit` fixes.
    Deprecated {
        /// Registered diagnostic identity carrying any [`radix_diagnostics::DeprecationSpec`].
        diagnostic: radix_diagnostics::DiagnosticId,
        /// Optional canonical Latin replacement intrinsic key.
        replacement: Option<&'static str>,
    },
    /// Hard-retired intrinsic kept as a tombstone for clear migration diagnostics.
    Retired {
        /// Registered diagnostic identity reported at `Error` severity.
        diagnostic: radix_diagnostics::DiagnosticId,
    },
}

impl IntrinsicLifecycle {
    /// Return whether this row is active (neither deprecated nor retired).
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Return whether this row is a hard-retired tombstone.
    #[must_use]
    pub const fn is_retired(self) -> bool {
        matches!(self, Self::Retired { .. })
    }

    /// Return the associated [`radix_diagnostics::DiagnosticId`], if deprecated or retired.
    #[must_use]
    pub const fn diagnostic_id(self) -> Option<radix_diagnostics::DiagnosticId> {
        match self {
            Self::Active => None,
            Self::Deprecated { diagnostic, .. } | Self::Retired { diagnostic } => Some(diagnostic),
        }
    }
}

/// One compiler-owned receiver signature and its checking/lowering policy.
///
/// Catalog rows have `arg_count == params.len()`, ordered generic declarations, and a unique
/// complete lookup key `(receiver, faber_name, generic.len(), arg_count)`. Public fields allow
/// synthetic rows, so constructing this type does not enforce those invariants. Typechecking
/// interprets recipes and applies method-specific refinements; this is not a complete `FuncSig`
/// or a certificate that any source call or target implementation is valid.
#[derive(Debug, Clone, Copy)]
pub struct MethodIntrinsic {
    /// Family under which lookup indexes this row; concrete receiver type details live elsewhere.
    pub receiver: IntrinsicReceiver,
    /// Exact canonical method identity; reader packs authorize and translate source spellings.
    pub faber_name: &'static str,
    /// Ordered call-local generic declarations; an empty slice forbids explicit generics.
    /// Defaults reduce the required count but remain part of declared generic arity.
    pub generic: &'static [CatalogGenericParam],
    /// Concrete policy words admitted by this row; empty means no row-specific vocabulary.
    /// This metadata does not itself validate generic arguments.
    pub valid_via_words: &'static [&'static str],
    /// Number of value arguments, excluding the receiver and explicit generic arguments.
    pub arg_count: usize,
    /// One recipe per value argument in source order; empty exactly for a zero-value signature.
    pub params: &'static [IntrinsicParamKind],
    /// Value-result recipe, independent of the alternate-exit channel.
    pub return_kind: IntrinsicReturnKind,
    /// Lowering classification; not a guarantee of support on a particular target.
    pub mir_kind: IntrinsicMirKind,
    /// Diagnostic issue override for too few explicit generic arguments.
    /// `None` uses the checker's ordinary wrong-type-argument-count issue.
    pub missing_generic_issue: Option<&'static str>,
    /// Diagnostic issue override for too many explicit generic arguments.
    /// `None` uses the ordinary wrong-type-argument-count issue; strings are identities, not prose.
    pub excess_generic_issue: Option<&'static str>,
    /// Diagnostic issue override when a zero-value row receives value arguments.
    /// `None` uses ordinary wrong-arity reporting. Nonzero arity errors are checked later by
    /// signature-specific paths, not by this override alone.
    pub value_arity_issue: Option<&'static str>,
    /// Whether the row declares a `textus` alternate exit.
    /// Semantic checking requires a local handler, a permitted default, or compatible enclosing
    /// error propagation unless a static access proof removes failure. `false` is not a blanket
    /// infallibility guarantee: bounded growth and minimum-length removals add failure from the
    /// receiver type even when the shared row has no alternate exit.
    pub failable: bool,
    /// Zero-based index-vector argument considered for a static range proof on a failable row.
    /// A proven in-range tensor/matrix access needs no handler; proven out-of-range access
    /// reports `index_provably_out_of_bounds`. Unknown ranges retain the alternate-exit check.
    /// `None` means this row supplies no such index slot, not that all bounds are safe.
    pub range_checked_arg: Option<usize>,
    /// Zero-based argument position requiring the `axis` marker; `None` declares no axis slot.
    /// The checker requires the marker there and rejects it on any other argument. This field
    /// does not validate the axis value or rank, and must index `params` when present.
    pub axis_arg: Option<usize>,
    /// Edition lifecycle status (active, soft-deprecated with localized replacement, or retired).
    pub lifecycle: IntrinsicLifecycle,
}

impl MethodIntrinsic {
    /// Whether a concrete policy word satisfies this row's optional closed vocabulary.
    /// An empty vocabulary imposes no row-specific restriction.
    #[must_use]
    pub fn admits_via_word(&self, word: &str) -> bool {
        self.valid_via_words.is_empty() || self.valid_via_words.contains(&word)
    }

    /// Return the declared generic count, including defaults; zero denotes a nongeneric row.
    #[must_use]
    pub fn generic_arity(&self) -> usize {
        self.generic.len()
    }

    /// Canonical identity of this row's method name, for target-side dispatch.
    ///
    /// Every catalog row has an identity (`canonical_method_ids_cover_catalog_and_round_trip`),
    /// so a `None` here means the caller built a row outside the catalog.
    #[must_use]
    pub fn id(&self) -> Option<IntrinsicId> {
        IntrinsicId::from_canonical_key(self.faber_name)
    }

    /// Whether the canonical name is a first/last read or removal.
    ///
    /// Tests only `primus`, `ultimus`, `decapita`, and `detrahe`, not the family or signature.
    /// Semantic checking combines this with length-ranged list context to remove nullable
    /// end results; removal can still fail when it would violate the receiver's minimum.
    /// Predicate search is deliberately excluded because a nonempty list need not match.
    #[must_use]
    pub fn reads_list_end(&self) -> bool {
        matches!(
            IntrinsicId::from_canonical_key(self.faber_name),
            Some(
                IntrinsicId::First
                    | IntrinsicId::Last
                    | IntrinsicId::RemoveFirst
                    | IntrinsicId::RemoveLast
            )
        )
    }
}

/// Build a nongeneric row with no diagnostic overrides, alternate exit, range slot, or axis slot.
///
/// Keeping policy defaults in one place prevents classification-specific macro arms from
/// drifting. Rows needing exceptions use explicit fields plus struct update syntax.
macro_rules! intrinsic_row {
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, $mir_kind:expr) => {
        MethodIntrinsic {
            receiver: IntrinsicReceiver::$receiver,
            faber_name: $name,
            generic: &[],
            valid_via_words: &[],
            arg_count: $args,
            params: $params,
            return_kind: IntrinsicReturnKind::$ret,
            mir_kind: $mir_kind,
            missing_generic_issue: None,
            excess_generic_issue: None,
            value_arity_issue: None,
            failable: false,
            range_checked_arg: None,
            axis_arg: None,
            lifecycle: IntrinsicLifecycle::Active,
        }
    };
}

/// Translate compact catalog notation into a row with a fully typed lowering classification.
///
/// Scalar and tensor math use distinct operation wrappers even when the function is the same.
/// The supplied arity and parameter slice must agree; expansion does not check that invariant.
macro_rules! intrinsic {
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, word_bit $op:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::WordBit(WordBitOp::$op)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, collection $op:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Collection(MirCollectionOp::$op)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, scalar_math $function:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Collection(MirCollectionOp::ScalarMath(MirMathFunction::$function))
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, math $function:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Collection(MirCollectionOp::TensorMath(MirMathFunction::$function))
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, tensor_math2 $function:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Collection(MirCollectionOp::TensorMath2(
                MirBinaryMathFunction::$function
            ))
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, register_math $function:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::RegisterMath(MirMathFunction::$function)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, CodegenOnly) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::CodegenOnly
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, atomic $op:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Atomic(MirAtomicOp::$op)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, complex $op:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::Complex(MirComplexOp::$op)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, char_classification $predicate:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::CharClassification(radix_types::CharClassification::$predicate)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, float_classification $predicate:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::FloatClassification(radix_types::FloatClassification::$predicate)
        )
    };
    ($receiver:ident, $name:expr, $args:expr, $params:expr, $ret:ident, $mir:ident) => {
        intrinsic_row!(
            $receiver,
            $name,
            $args,
            $params,
            $ret,
            IntrinsicMirKind::$mir
        )
    };
}

/// An isolated signature recipe for type-expression tensor construction.
///
/// The two value slots describe initial data and a numeric shape, with a receiver-shaped
/// result and `TensorCreate` operation. Constructor adapters can reuse this classification
/// without registering `crea` as a tensor receiver method: the row is deliberately absent
/// from [`INTRINSICS`] and therefore cannot be found by ordinary method lookup.
pub static TENSOR_CONSTRUCTOR_ENTRY: MethodIntrinsic = intrinsic!(
    Tensor,
    "crea",
    2,
    &[IntrinsicParamKind::Inner, IntrinsicParamKind::IntArray],
    SameAsReceiver,
    collection TensorCreate
);

/// Static-axis gather signature.
pub const INDEXED_GATHER_ROW: MethodIntrinsic = MethodIntrinsic {
    axis_arg: Some(0),
    ..intrinsic!(
        Tensor,
        "gather",
        2,
        &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::TensorIntegerIds],
        GatherShape,
        collection TensorIndexedGather
    )
};

const SCATTER_REDUCTION_POLICIES: &[&str] = &[
    radix_lexer::KeywordId::Summa.canonical_key(),
    radix_lexer::KeywordId::Factum.canonical_key(),
    radix_lexer::KeywordId::Maxima.canonical_key(),
    radix_lexer::KeywordId::Minima.canonical_key(),
];

/// Static-axis scatter signature; overwrite is the implicit default.
pub const INDEXED_SCATTER_ROW: MethodIntrinsic = MethodIntrinsic {
    generic: &[CatalogGenericParam::via_words(
        "policy",
        "overwrite",
        SCATTER_REDUCTION_POLICIES,
    )],
    valid_via_words: SCATTER_REDUCTION_POLICIES,
    axis_arg: Some(0),
    ..intrinsic!(
        Tensor,
        "scatter",
        3,
        &[
            IntrinsicParamKind::IntIndex,
            IntrinsicParamKind::TensorIntegerIds,
            IntrinsicParamKind::TensorPeer,
        ],
        SameAsReceiver,
        CodegenOnly
    )
};

const ATTENTION_UNCACHED: MethodIntrinsic = MethodIntrinsic {
    receiver: IntrinsicReceiver::Tensor,
    faber_name: "attention",
    generic: &[CatalogGenericParam::via_words(
        "mask",
        "full",
        &["full", "causal"],
    )],
    valid_via_words: &["full", "causal"],
    arg_count: 3,
    params: &[
        IntrinsicParamKind::TensorPeer,
        IntrinsicParamKind::TensorPeer,
        IntrinsicParamKind::Inner,
    ],
    return_kind: IntrinsicReturnKind::SameAsReceiver,
    mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorBatchedAttention),
    missing_generic_issue: None,
    excess_generic_issue: None,
    value_arity_issue: None,
    failable: false,
    range_checked_arg: None,
    axis_arg: None,
    lifecycle: IntrinsicLifecycle::Active,
};

const LIST_SORT_DIRECTION_WORDS: &[&str] = &["ascendens", "descendens"];
const LIST_SORT_DIRECTION_GENERIC: &[CatalogGenericParam] = &[CatalogGenericParam::via_words(
    "direction",
    LIST_SORT_DIRECTION_WORDS[0],
    LIST_SORT_DIRECTION_WORDS,
)];
/// Bisect admits a lower-bound default and an explicit upper-bound direction.
const LIST_BISECT_DIRECTION_WORDS: &[&str] = &["inferior", "superior"];
const LIST_BISECT_DIRECTION_GENERIC: &[CatalogGenericParam] = &[CatalogGenericParam::via_words(
    "direction",
    LIST_BISECT_DIRECTION_WORDS[0],
    LIST_BISECT_DIRECTION_WORDS,
)];
/// Top-k defaults to descending; argsort defaults to ascending. Both share the
/// sort direction vocabulary.
const LIST_TOPK_DIRECTION_GENERIC: &[CatalogGenericParam] = &[CatalogGenericParam::via_words(
    "direction",
    LIST_SORT_DIRECTION_WORDS[1],
    LIST_SORT_DIRECTION_WORDS,
)];
/// Tensor top-k requires a compile-time `size K` before an optional sort direction policy
/// defaulting to descending (`descendens`).
const TENSOR_TOPK_GENERICS: &[CatalogGenericParam] = &[
    CatalogGenericParam::magnitudo("k"),
    CatalogGenericParam::via_words(
        "direction",
        LIST_SORT_DIRECTION_WORDS[1],
        LIST_SORT_DIRECTION_WORDS,
    ),
];

/// The cached decode form shares the uncached recipe except for its two runtime
/// position arguments. Its dedicated checker refuses it until cache execution lands.
const ATTENTION_CACHED: MethodIntrinsic = MethodIntrinsic {
    arg_count: 5,
    params: &[
        IntrinsicParamKind::TensorPeer,
        IntrinsicParamKind::TensorPeer,
        IntrinsicParamKind::Inner,
        IntrinsicParamKind::IntIndex,
        IntrinsicParamKind::IntIndex,
    ],
    ..ATTENTION_UNCACHED
};

/// The immutable catalog of compiler-owned receiver method signatures.
///
/// Rows are grouped by family for review, not sorted for lookup. Complete keys must be unique;
/// name-only and value-arity lookups can still be ambiguous across overloads. `lib.rs` preserves
/// row order within indexed buckets: exact generic lookup selects the first match, whereas
/// other lookups refuse duplicates. Changes here do not supply locale rows, argument checking,
/// or target implementations automatically; each consumer must interpret or reject the recipe.
pub static INTRINSICS: &[MethodIntrinsic] = &[
    intrinsic!(WordBits, "clz", 0, &[], SameWidthUnsigned, word_bit Clz),
    intrinsic!(WordBits, "ctz", 0, &[], SameWidthUnsigned, word_bit Ctz),
    intrinsic!(WordBits, "ones", 0, &[], SameWidthUnsigned, word_bit Ones),
    intrinsic!(WordBits, "rotl", 1, &[IntrinsicParamKind::IntIndex], SameAsReceiver, word_bit Rotl),
    intrinsic!(WordBits, "rotr", 1, &[IntrinsicParamKind::IntIndex], SameAsReceiver, word_bit Rotr),
    intrinsic!(WordBits, "bswap", 0, &[], SameAsReceiver, word_bit Bswap),
    intrinsic!(WordBits, IntrinsicId::Reverse.canonical_key(), 0, &[], SameAsReceiver, word_bit Reverse),
    INDEXED_GATHER_ROW,
    INDEXED_SCATTER_ROW,
    // atomic
    intrinsic!(
        Atomic,
        "compare_exchange",
        2,
        &[IntrinsicParamKind::AtomicElement, IntrinsicParamKind::AtomicElement],
        Bool,
        atomic CompareExchange
    ),
    intrinsic!(Atomic, "exchange", 1, &[IntrinsicParamKind::AtomicElement], Inner, atomic Exchange),
    intrinsic!(Atomic, "load", 0, &[], Inner, atomic Load),
    intrinsic!(Atomic, "store", 1, &[IntrinsicParamKind::AtomicElement], Void, atomic Store),
    // lista
    // A stable argsort permutation; the optional direction defaults to ascending.
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(List, "argsort", 0, &[], ArrayInt, collection Argsort)
    },
    // Stable top-k selection; the optional direction defaults to descending, and
    // the dynamic count is checked at run time.
    MethodIntrinsic {
        generic: LIST_TOPK_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(List, "topk", 1, &[IntrinsicParamKind::IntIndex], TopKPair, collection TopK)
    },
    intrinsic!(List, "accipe", 1, &[IntrinsicParamKind::IntIndex], OptionInner, collection Index),
    intrinsic!(List, "addita", 1, &[IntrinsicParamKind::Inner], ArrayInner, collection AppendImmutable),
    intrinsic!(List, "appende", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    // The sink method shares append's parameter, mutation, and lowering contract rather than
    // introducing a second storage operation.
    intrinsic!(List, "immerge", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    // Optional and checked reads share Index, but not their result/failure contracts. `apud`
    // returns the element directly and uses an alternate exit instead of nullable absence.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(List, "apud", 1, &[IntrinsicParamKind::IntIndex], Inner, collection Index)
    },
    // Extrema indices use ordinary nullable typing so empty input composes with coalescing.
    // Selection and tie behavior belong to MirCollectionOp::ArgMax/ArgMin, not another name table.
    intrinsic!(List, "argmaxima", 0, &[], OptionInt, collection ArgMax),
    intrinsic!(List, "argminima", 0, &[], OptionInt, collection ArgMin),
    // Lower-bound insertion index; `biseca<via upper>` selects the upper bound.
    MethodIntrinsic {
        generic: LIST_BISECT_DIRECTION_GENERIC,
        valid_via_words: LIST_BISECT_DIRECTION_WORDS,
        ..intrinsic!(
            List,
            "biseca",
            1,
            &[IntrinsicParamKind::Inner],
            Int,
            CodegenOnly
        )
    },
    intrinsic!(List, "continet", 1, &[IntrinsicParamKind::Inner], Bool, collection Contains),
    // Checked in-place element exchange: both indices are strict bounds
    // (`0 ≤ i, j < longitudo`), reported on the error channel with the list
    // unchanged.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            List,
            "commuta",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex],
            Void,
            ListSwap
        )
    },
    intrinsic!(
        List,
        "cumulata",
        2,
        &[IntrinsicParamKind::Reducer, IntrinsicParamKind::Accumulator],
        ReducerArray,
        HigherOrderScan
    ),
    intrinsic!(List, "decapita", 0, &[], OptionInner, collection RemoveFirst),
    intrinsic!(
        List,
        "filtrata",
        1,
        &[IntrinsicParamKind::Predicate],
        ArrayInner,
        HigherOrderFilter
    ),
    // A nonempty list does not guarantee a predicate match, so search cannot share the
    // nonnullable refinement used by unconditional first/last reads.
    intrinsic!(
        List,
        "reperta",
        1,
        &[IntrinsicParamKind::Predicate],
        OptionInner,
        HigherOrderFind
    ),
    // The index twin of `reperta`: the first matching position, or `nihil`.
    intrinsic!(
        List,
        "positio",
        1,
        &[IntrinsicParamKind::Predicate],
        OptionInt,
        HigherOrderPosition
    ),
    // Extension accepts a list, not one element. Its dedicated checker restricts the growing
    // receiver to an unbounded list/byte buffer; source lists can be bounded.
    intrinsic!(
        List,
        IntrinsicId::Extend.canonical_key(),
        1,
        &[IntrinsicParamKind::ElementArray],
        Void,
        ListExtend
    ),
    // Linear join of a text list with a separator: the separator is an ordinary
    // text argument, and the result is one text built in a single pass over the
    // receiver, not a left fold of pair concatenations. The receiver element type
    // is constrained to `textus` by the checker, which a recipe cannot express.
    intrinsic!(List, IntrinsicId::Join.canonical_key(), 1, &[IntrinsicParamKind::String], String, collection Join),
    intrinsic!(List, "inversa", 0, &[], ArrayInner, collection Reverse),
    // Checked in-place insertion at an index: the bounds are inclusive
    // (`0 ≤ i ≤ longitudo`), and the value evaluates once before the bounds
    // check.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            List,
            "insere",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::Inner],
            Void,
            ListInsert
        )
    },
    intrinsic!(List, "inverte", 0, &[], Void, collection ReverseInPlace),
    intrinsic!(List, IntrinsicId::Length.canonical_key(), 0, &[], Int, collection Length),
    intrinsic!(List, "maximus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Maximum),
    intrinsic!(List, "minimus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Minimum),
    intrinsic!(
        List,
        "mappata",
        1,
        &[IntrinsicParamKind::Mapper],
        MapperArray,
        HigherOrderMap
    ),
    // The 2026-11-25 ruling reports a negative or past-the-end count on `⇥`, not a
    // silent clamp; the row also serves byte lists, which share the Lista family.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(List, "omissa", 1, &[IntrinsicParamKind::IntIndex], ArrayInner, collection DropFirst)
    },
    intrinsic!(
        List,
        "omnia",
        1,
        &[IntrinsicParamKind::Predicate],
        Bool,
        HigherOrderAll
    ),
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(List, "ordina", 0, &[], Void, CodegenOnly)
    },
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(
            List,
            "ordina",
            1,
            &[IntrinsicParamKind::Mapper],
            Void,
            HigherOrderSortBy
        )
    },
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(List, "ordinata", 0, &[], ArrayInner, collection Sort)
    },
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(
            List,
            "ordinata",
            1,
            &[IntrinsicParamKind::Mapper],
            ArrayInner,
            HigherOrderSortBy
        )
    },
    // Taking too many elements is a recoverable bounds failure, not an implicit clamp.
    // The explicit policy override is needed even though Take is a shared collection op.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(List, "prima", 1, &[IntrinsicParamKind::IntIndex], ArrayInner, collection Take)
    },
    intrinsic!(List, "primus", 0, &[], OptionInner, collection First),
    intrinsic!(
        List,
        "quilibet",
        1,
        &[IntrinsicParamKind::Predicate],
        Bool,
        HigherOrderAny
    ),
    intrinsic!(
        List,
        "reducta",
        2,
        &[IntrinsicParamKind::Reducer, IntrinsicParamKind::Accumulator],
        ReducerInfer,
        HigherOrderReduce
    ),
    intrinsic!(List, "detrahe", 0, &[], OptionInner, collection RemoveLast),
    // List and text windows share a Slice op and an alternate-exit bounds contract. The row
    // must retain failability rather than silently returning a clamped window.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            List,
            "sectio",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex],
            ArrayInner,
            collection Slice
        )
    },
    // `lista<b8>.sectio<magnitudo N>(off)` is the checked, source-bound
    // zero-copy byte view. It shares the canonical spelling with the copy-out
    // window above but has its own generic/value arity and lowering tag.
    MethodIntrinsic {
        generic: &[CatalogGenericParam::magnitudo("N")],
        missing_generic_issue: Some("slice_view_size_required"),
        failable: true,
        ..intrinsic_row!(
            List,
            "sectio",
            1,
            &[IntrinsicParamKind::IntIndex],
            SameAsReceiver,
            IntrinsicMirKind::ByteSliceView
        )
    },
    intrinsic!(List, "summa", 0, &[], NumericSum, collection Sum),
    // The 2026-11-25 ruling reports a negative or past-the-end count on `⇥`, not a
    // silent clamp; the row also serves byte lists, which share the Lista family.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(List, "ultima", 1, &[IntrinsicParamKind::IntIndex], ArrayInner, collection TakeLast)
    },
    intrinsic!(List, "ultimus", 0, &[], OptionInner, collection Last),
    intrinsic!(List, "vacua", 0, &[], Bool, collection IsEmpty),
    // tabula
    intrinsic!(Map, "accipe", 1, &[IntrinsicParamKind::Key], OptionValue, collection Index),
    // A missing key is an alternate exit for this checked read, not the nullable result
    // carried by `accipe`, even though both rows classify as Index.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Map, "apud", 1, &[IntrinsicParamKind::Key], Value, collection Index)
    },
    intrinsic!(Map, "claves", 0, &[], ArrayKey, collection Keys),
    intrinsic!(Map, "dele", 1, &[IntrinsicParamKind::Key], Bool, collection Delete),
    intrinsic!(Map, "habet", 1, &[IntrinsicParamKind::Key], Bool, collection Contains),
    intrinsic!(Map, IntrinsicId::Length.canonical_key(), 0, &[], Int, collection Length),
    intrinsic!(
        Map,
        "pone",
        2,
        &[IntrinsicParamKind::Key, IntrinsicParamKind::Value],
        Void,
        collection Put
    ),
    intrinsic!(Map, "vacua", 0, &[], Bool, collection IsEmpty),
    intrinsic!(Map, "valores", 0, &[], ArrayValue, collection Values),
    // copia
    intrinsic!(Set, "adde", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    intrinsic!(Set, "immerge", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    intrinsic!(Set, "dele", 1, &[IntrinsicParamKind::Inner], Bool, collection Delete),
    intrinsic!(Set, "differentia", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Difference),
    intrinsic!(
        Set,
        "filtrata",
        1,
        &[IntrinsicParamKind::Predicate],
        SetInner,
        HigherOrderFilter
    ),
    intrinsic!(Set, "habet", 1, &[IntrinsicParamKind::Inner], Bool, collection Contains),
    intrinsic!(Set, "intersectio", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Intersection),
    intrinsic!(Set, "longitudo", 0, &[], Int, collection Length),
    intrinsic!(
        Set,
        "mappata",
        1,
        &[IntrinsicParamKind::Mapper],
        MapperSet,
        HigherOrderMap
    ),
    intrinsic!(Set, "subset", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsStrictSubset),
    intrinsic!(Set, "subseteq", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsSubset),
    intrinsic!(Set, "supset", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsStrictSuperset),
    intrinsic!(Set, "supseteq", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsSuperset),
    intrinsic!(Set, "symmetrica", 1, &[IntrinsicParamKind::SetInner], SetInner, collection SymmetricDifference),
    intrinsic!(Set, "unio", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Union),
    intrinsic!(Set, "vacua", 0, &[], Bool, collection IsEmpty),
    // scalar text (`string[1]` / `ascii[1]`) — scalar classifications are ordinary bool-returning methods.
    intrinsic!(ScalarText, "digit", 0, &[], Bool, char_classification Digit),
    intrinsic!(ScalarText, "letter", 0, &[], Bool, char_classification Letter),
    intrinsic!(ScalarText, "space", 0, &[], Bool, char_classification Space),
    intrinsic!(ScalarText, "upper", 0, &[], Bool, char_classification Upper),
    intrinsic!(ScalarText, "lower", 0, &[], Bool, char_classification Lower),
    intrinsic!(ScalarText, "control", 0, &[], Bool, char_classification Control),
    intrinsic!(ScalarText, "ascii", 0, &[], Bool, char_classification Ascii),
    // ascii
    intrinsic!(Ascii, IntrinsicId::Get.canonical_key(), 1, &[IntrinsicParamKind::IntIndex], OptionAsciiOne, collection Index),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Ascii, "apud", 1, &[IntrinsicParamKind::IntIndex], AsciiOne, collection Index)
    },
    intrinsic!(Ascii, "cursor", 0, &[], CursorAsciiOne, collection CordCursor),
    intrinsic!(
        Ascii,
        IntrinsicId::TextBytes.canonical_key(),
        0,
        &[],
        TextBytesView,
        TextBytesView
    ),
    // textus
    intrinsic!(
        String,
        IntrinsicId::TextBytes.canonical_key(),
        0,
        &[],
        TextBytesView,
        TextBytesView
    ),
    intrinsic!(String, IntrinsicId::Get.canonical_key(), 1, &[IntrinsicParamKind::IntIndex], OptionStringOne, collection Index),
    // Text follows the same optional/checked element read split as lists: both read a single
    // Unicode scalar (`string[1]`), while an out-of-range index uses the alternate exit.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(String, "apud", 1, &[IntrinsicParamKind::IntIndex], StringOne, collection Index)
    },
    intrinsic!(String, IntrinsicId::Contains.canonical_key(), 1, &[IntrinsicParamKind::String], Bool, collection Contains),
    intrinsic!(String, "cursor", 0, &[], CursorStringOne, collection CordCursor),
    intrinsic!(String, "divide", 1, &[IntrinsicParamKind::String], StringArray, collection Split),
    intrinsic!(String, IntrinsicId::EndsWith.canonical_key(), 1, &[IntrinsicParamKind::String], Bool, collection EndsWith),
    intrinsic!(String, IntrinsicId::StartsWith.canonical_key(), 1, &[IntrinsicParamKind::String], Bool, collection StartsWith),
    intrinsic!(String, "longitudo", 0, &[], Int, collection Length),
    intrinsic!(String, "maiuscula", 0, &[], String, collection Uppercase),
    intrinsic!(String, "minuscula", 0, &[], String, collection Lowercase),
    intrinsic!(String, "munita", 0, &[], String, collection TextEscape),
    intrinsic!(String, "muta", 2, &[IntrinsicParamKind::String, IntrinsicParamKind::String], String, collection Replace),
    intrinsic!(String, "recide", 0, &[], String, collection Trim),
    intrinsic!(String, "reperi", 1, &[IntrinsicParamKind::String], OptionTextIndex, collection Find),
    intrinsic!(String, "reperi", 2, &[IntrinsicParamKind::String, IntrinsicParamKind::IntIndex], OptionTextIndex, collection Find),
    // Text windows share the list `sectio` alternate-exit bounds contract (`failable: true`),
    // discharged by `flow_range` when `0 <= a <= b <= len` is proven.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            String,
            "sectio",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex],
            String,
            collection Slice
        )
    },
    intrinsic!(String, "vacua", 0, &[], Bool, collection IsEmpty),
    // queue (FIFO)
    intrinsic!(Queue, "appende", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    intrinsic!(Queue, "decapita", 0, &[], OptionInner, collection RemoveFirst),
    intrinsic!(Queue, IntrinsicId::Length.canonical_key(), 0, &[], Int, collection Length),
    // stack (LIFO)
    intrinsic!(Stack, "appende", 1, &[IntrinsicParamKind::Inner], Void, collection Append),
    intrinsic!(Stack, "detrahe", 0, &[], OptionInner, collection RemoveLast),
    intrinsic!(Stack, IntrinsicId::Length.canonical_key(), 0, &[], Int, collection Length),
    // priority queue
    intrinsic!(Heap, IntrinsicId::HeapPush.canonical_key(), 1, &[IntrinsicParamKind::Inner], Void, collection HeapPush),
    intrinsic!(Heap, IntrinsicId::HeapPop.canonical_key(), 0, &[], OptionInner, collection HeapPop),
    intrinsic!(Heap, IntrinsicId::HeapPeek.canonical_key(), 0, &[], OptionInner, collection HeapPeek),
    intrinsic!(Heap, IntrinsicId::Length.canonical_key(), 0, &[], Int, collection Length),
    intrinsic!(Heap, IntrinsicId::HeapIsEmpty.canonical_key(), 0, &[], Bool, collection IsEmpty),
    // numeric (numerus + fractus)
    intrinsic!(Numeric, "abs", 0, &[], SameAsReceiver, collection Absolute),
    intrinsic!(
        Numeric,
        "addita",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "adde",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "alterna",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "alternata",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(Numeric, "complementa", 0, &[], Void, CodegenOnly),
    intrinsic!(
        Numeric,
        "complementata",
        0,
        &[],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "coniuncta",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "coniunge",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "disiuncta",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "disiunge",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "dextra",
            1,
            &[IntrinsicParamKind::Inner],
            Void,
            CodegenOnly
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "dextrata",
            1,
            &[IntrinsicParamKind::Inner],
            SameAsReceiver,
            CodegenOnly
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "divida",
            1,
            &[IntrinsicParamKind::Inner],
            Void,
            CodegenOnly
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "divisa",
            1,
            &[IntrinsicParamKind::Inner],
            SameAsReceiver,
            CodegenOnly
        )
    },
    intrinsic!(
        Numeric,
        "maior",
        1,
        &[IntrinsicParamKind::Inner],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "maxime",
        1,
        &[IntrinsicParamKind::Inner],
        Bool,
        CodegenOnly
    ),
    intrinsic!(Numeric, "maximus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Maximum),
    intrinsic!(
        Numeric,
        "minime",
        1,
        &[IntrinsicParamKind::Inner],
        Bool,
        CodegenOnly
    ),
    intrinsic!(Numeric, "minimus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Minimum),
    intrinsic!(
        Numeric,
        "minor",
        1,
        &[IntrinsicParamKind::Inner],
        Bool,
        CodegenOnly
    ),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "modula",
            1,
            &[IntrinsicParamKind::Inner],
            Void,
            CodegenOnly
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "modulata",
            1,
            &[IntrinsicParamKind::Inner],
            SameAsReceiver,
            CodegenOnly
        )
    },
    intrinsic!(
        Numeric,
        "multiplica",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "multiplicata",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(Numeric, "nega", 0, &[], Void, CodegenOnly),
    intrinsic!(Numeric, "negativa", 0, &[], SameAsReceiver, CodegenOnly),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "power",
            1,
            &[IntrinsicParamKind::Inner],
            SameAsReceiver,
            CodegenOnly
        )
    },
    intrinsic!(Numeric, "sign", 0, &[], SameAsReceiver, collection Signum),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "sinistra",
            1,
            &[IntrinsicParamKind::Inner],
            Void,
            CodegenOnly
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "sinistrata",
            1,
            &[IntrinsicParamKind::Inner],
            SameAsReceiver,
            CodegenOnly
        )
    },
    intrinsic!(
        Numeric,
        "subtrahe",
        1,
        &[IntrinsicParamKind::Inner],
        Void,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "subtracta",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    // fractus-only
    intrinsic!(
        Float,
        "approximata",
        2,
        &[IntrinsicParamKind::Inner, IntrinsicParamKind::Inner],
        Bool,
        collection Approximate
    ),
    // IEEE-754 scalar float classifications — zero-argument bool predicates.
    intrinsic!(Float, "finite", 0, &[], Bool, float_classification Finite),
    intrinsic!(Float, "infinite", 0, &[], Bool, float_classification Infinite),
    intrinsic!(Float, "nan", 0, &[], Bool, float_classification Nan),
    // Rounding methods are the infallible twins of the glyphs (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`);
    // fault behavior belongs to the destination box.
    intrinsic!(Float, "floor", 0, &[], IntFromFloat, collection Floor),
    intrinsic!(Float, "round", 0, &[], IntFromFloat, collection Round),
    intrinsic!(Float, "ceiling", 0, &[], IntFromFloat, collection Ceiling),
    intrinsic!(Float, "truncate", 0, &[], IntFromFloat, collection Truncate),
    // Scalar float and lifted tensor math share function identities, but use distinct MIR
    // wrappers so a consumer can distinguish scalar evaluation from elementwise lifting.
    // Scalar absolute value already belongs to the shared Numeric family.
    intrinsic!(Float, "sqrt", 0, &[], SameAsReceiver, scalar_math Sqrt),
    // Exact half-even square root at the operand's own scale on `d64` / bare `decimal`;
    // negative inputs take the fatal arithmetic fault.
    intrinsic!(Decimal, "sqrt", 0, &[], SameAsReceiver, scalar_math Sqrt),
    intrinsic!(Float, "rsqrt", 0, &[], SameAsReceiver, scalar_math Rsqrt),
    intrinsic!(Float, "cbrt", 0, &[], SameAsReceiver, scalar_math Cbrt),
    intrinsic!(Float, "exp", 0, &[], SameAsReceiver, scalar_math Exp),
    intrinsic!(Float, "ln", 0, &[], SameAsReceiver, scalar_math Ln),
    intrinsic!(Float, "log10", 0, &[], SameAsReceiver, scalar_math Log10),
    intrinsic!(Float, "sin", 0, &[], SameAsReceiver, scalar_math Sin),
    intrinsic!(Float, "sincos", 0, &[], SinCosPair, CodegenOnly),
    intrinsic!(Float, "cos", 0, &[], SameAsReceiver, scalar_math Cos),
    intrinsic!(Float, "tan", 0, &[], SameAsReceiver, scalar_math Tan),
    intrinsic!(
        Float,
        "atan2",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        collection Atan2
    ),
    intrinsic!(
        Float,
        "hypot",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        collection Hypot
    ),
    intrinsic!(Float, "asin", 0, &[], SameAsReceiver, scalar_math Asin),
    intrinsic!(Float, "acos", 0, &[], SameAsReceiver, scalar_math Acos),
    intrinsic!(Float, "atan", 0, &[], SameAsReceiver, scalar_math Atan),
    intrinsic!(Float, "sinh", 0, &[], SameAsReceiver, scalar_math Sinh),
    intrinsic!(Float, "cosh", 0, &[], SameAsReceiver, scalar_math Cosh),
    intrinsic!(Float, "tanh", 0, &[], SameAsReceiver, scalar_math Tanh),
    intrinsic!(Float, "asinh", 0, &[], SameAsReceiver, scalar_math Asinh),
    intrinsic!(Float, "acosh", 0, &[], SameAsReceiver, scalar_math Acosh),
    intrinsic!(Float, "atanh", 0, &[], SameAsReceiver, scalar_math Atanh),
    intrinsic!(Float, "exp2", 0, &[], SameAsReceiver, scalar_math Exp2),
    intrinsic!(Float, "log2", 0, &[], SameAsReceiver, scalar_math Log2),
    intrinsic!(Float, "expm1", 0, &[], SameAsReceiver, scalar_math Expm1),
    intrinsic!(Float, "log1p", 0, &[], SameAsReceiver, scalar_math Log1p),
    intrinsic!(
        Float,
        "ldexp",
        1,
        &[IntrinsicParamKind::LdexpExponent],
        SameAsReceiver,
        collection Ldexp
    ),
    // Fused multiply-add computes `a * b + c` with a single rounding in the receiver's format.
    intrinsic!(
        Float,
        "fma",
        2,
        &[IntrinsicParamKind::Inner, IntrinsicParamKind::Inner],
        SameAsReceiver,
        collection Fma
    ),
    // These activations compose existing scalar ops in MIR, so CodegenOnly is not a support verdict.
    intrinsic!(Float, "sigmoid", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(Float, "gelu", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(Float, "silu", 0, &[], SameAsReceiver, CodegenOnly),
    // Stop-gradient: the forward value is the receiver itself (no runtime copy);
    // reverse-mode differentiation routes every cotangent around it.
    intrinsic!(Float, "detach", 0, &[], SameAsReceiver, CodegenOnly),
    // Linear interpolation composes `a + (b - a) * t` in MIR lowering, like SiLU.
    intrinsic!(
        Float,
        "lerp",
        2,
        &[IntrinsicParamKind::Inner, IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    // sparsa
    intrinsic!(Sparse, "accipe", 1, &[IntrinsicParamKind::IntArray], Inner, collection SparseGet),
    intrinsic!(Sparse, "densata", 0, &[], DenseFromSparse, collection SparseDensify),
    intrinsic!(Sparse, "longitudo", 0, &[], Int, collection Length),
    intrinsic!(Sparse, "shape", 0, &[], ArrayInner, collection TensorShape),
    intrinsic!(Sparse, "count_nonzero", 0, &[], Int, collection SparseNonzeroCount),
    intrinsic!(
        Sparse,
        "ponde",
        2,
        &[IntrinsicParamKind::IntArray, IntrinsicParamKind::Inner],
        Void,
        collection SparseSet
    ),
    // tensor
    // Length counts elements, not axes or Euclidean magnitude; rank and norm therefore need
    // separate identities and operations despite all three having no value arguments.
    intrinsic!(Tensor, "longitudo", 0, &[], Int, collection Length),
    intrinsic!(Tensor, "rank", 0, &[], Int, collection TensorRank),
    intrinsic!(Tensor, "norm", 0, &[], Inner, collection TensorNorm),
    intrinsic!(Tensor, "shape", 0, &[], ArrayInner, collection TensorShape),
    intrinsic!(Space, "longitudo", 0, &[], Int, collection Length),
    intrinsic!(Space, "rank", 0, &[], Int, collection TensorRank),
    intrinsic!(Space, "shape", 0, &[], ArrayInner, collection TensorShape),
    intrinsic!(Space, "capacitas", 0, &[], Int, CodegenOnly),
    intrinsic!(
        Space,
        "ordinalis",
        1,
        &[IntrinsicParamKind::SpacePoint],
        Int,
        CodegenOnly
    ),
    intrinsic!(
        Space,
        "indices",
        1,
        &[IntrinsicParamKind::SpacePoint],
        ArrayInner,
        CodegenOnly
    ),
    intrinsic!(Point, "ordinalis", 0, &[], Int, CodegenOnly),
    intrinsic!(Point, "indices", 0, &[], ArrayInner, CodegenOnly),
    intrinsic!(Point, "conversa", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(
        Point,
        "unio",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Point,
        "intersectio",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Point,
        "differentia",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(Point, "paria", 0, &[], RelationPairs, CodegenOnly),
    intrinsic!(
        Point,
        "fibra_sinistra",
        1,
        &[IntrinsicParamKind::SpacePoint],
        RelationFiber,
        CodegenOnly
    ),
    intrinsic!(
        Point,
        "fibra_dextra",
        1,
        &[IntrinsicParamKind::SpacePoint],
        RelationFiber,
        CodegenOnly
    ),
    intrinsic!(
        Point,
        "compone",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Point,
        "power",
        1,
        &[IntrinsicParamKind::IntIndex],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "reshape",
        1,
        &[IntrinsicParamKind::IntArray],
        SameAsReceiver,
        collection TensorReshape
    ),
    // Checked tensor reads return the element, not an option. The index-vector slot permits
    // static proof to remove failure; otherwise bounds errors use the alternate exit.
    MethodIntrinsic {
        failable: true,
        range_checked_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "accipe",
            1,
            &[IntrinsicParamKind::IntArray],
            Inner,
            collection TensorGet
        )
    },
    intrinsic!(
        Tensor,
        "addita",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        collection TensorAdd
    ),
    // Bias addition shares the TensorAdd operation and peer recipe with general addition.
    // Keep its distinct method identity for consumers that apply a narrower broadcast policy;
    // device-specific admission is not verified here by the catalog.
    intrinsic!(
        Tensor,
        "addita_bias",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        collection TensorAdd
    ),
    intrinsic!(
        Tensor,
        "subtracta",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        collection TensorSub
    ),
    intrinsic!(
        Tensor,
        "multiplicata",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        collection TensorMul
    ),
    intrinsic!(
        Tensor,
        "divisa",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        collection TensorDiv
    ),
    intrinsic!(
        Tensor,
        "nega",
        0,
        &[],
        SameAsReceiver,
        collection TensorNeg
    ),
    intrinsic!(
        Tensor,
        "matmul",
        1,
        &[IntrinsicParamKind::TensorMatmulPeer],
        SameAsReceiver,
        collection TensorMatMul
    ),
    intrinsic!(Tensor, "maximus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Maximum),
    intrinsic!(Tensor, "minimus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Minimum),
    intrinsic!(Tensor, "summa", 0, &[], NumericSum, collection Sum),
    intrinsic!(Tensor, "mean", 0, &[], FloatFromElement, collection TensorMean),
    // Whole-tensor extrema are optional unless the static shape proves non-empty;
    // the axis-call sugar below supplies a seed for empty output buckets.
    intrinsic!(Tensor, "maxima", 0, &[], OptionInner, collection TensorMax),
    intrinsic!(Tensor, "minima", 0, &[], OptionInner, collection TensorMin),
    // A store has no value result but can still fail. The same static index proof used by
    // checked reads controls whether a handler is required for this write.
    MethodIntrinsic {
        failable: true,
        range_checked_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "ponde",
            2,
            &[IntrinsicParamKind::IntArray, IntrinsicParamKind::Inner],
            Void,
            collection TensorSet
        )
    },
    intrinsic!(Tensor, "reple", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection TensorFill),
    // Attention has a computed result shape and f32-only operands, so its
    // dedicated checker refines these recipes after lookup.
    ATTENTION_UNCACHED,
    ATTENTION_CACHED,
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "formata",
        generic: &[CatalogGenericParam::typus("T")],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::GenericType,
        // A complete type argument supplies the target shape without a value argument.
        // MIR lowering synthesizes the shape operand from that result type; the shared reshape
        // operation still checks element count at runtime when it cannot be proven statically.
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorReshape),
        missing_generic_issue: Some("tensor_formata_complete_type_arg_required"),
        excess_generic_issue: None,
        value_arity_issue: Some("tensor_formata_forbids_value_args"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    intrinsic!(Tensor, "flatten", 0, &[], ArrayInner, collection TensorFlatten),
    // Gather derives a new shape from its ID tensor, whereas normalization/rotation keep the
    // receiver recipe and carry axis or magnitude policy. These tags alone do not establish
    // that a target implements the specialized operation.
    intrinsic!(
        Tensor,
        "gather",
        1,
        &[IntrinsicParamKind::TensorIndexIds],
        GatherShape,
        collection TensorGather
    ),
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "rms_norm",
            3,
            &[
                IntrinsicParamKind::IntIndex,
                IntrinsicParamKind::Inner,
                IntrinsicParamKind::TensorPeer,
            ],
            SameAsReceiver,
            collection TensorRmsNorm
        )
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "rope",
        generic: &[
            CatalogGenericParam::magnitudo("dim"),
            CatalogGenericParam::via_words("layout", "interleaved", &["interleaved", "half"]),
        ],
        valid_via_words: &["interleaved", "half"],
        arg_count: 2,
        params: &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::TensorPeer],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorRope),
        missing_generic_issue: Some("rope_dim_required"),
        excess_generic_issue: Some("rope_generic_arity"),
        value_arity_issue: Some("rope_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    // Tensor argsort reuses the tensor ordering recipe; semantic checking supplies
    // the full axis extent and returns only the index tensor.
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        ..intrinsic!(Tensor, "argsort", 0, &[], TensorTopkPair, collection TensorTopk)
    },
    MethodIntrinsic {
        generic: LIST_SORT_DIRECTION_GENERIC,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        axis_arg: Some(0),
        ..intrinsic!(Tensor, "argsort", 1, &[IntrinsicParamKind::IntIndex], TensorTopkPair, collection TensorTopk)
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "topk",
        generic: TENSOR_TOPK_GENERICS,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::TensorTopkPair,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorTopk),
        missing_generic_issue: Some("tensor_topk_size_required"),
        excess_generic_issue: Some("tensor_topk_generic_arity"),
        value_arity_issue: Some("tensor_topk_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "topk",
        generic: TENSOR_TOPK_GENERICS,
        valid_via_words: LIST_SORT_DIRECTION_WORDS,
        arg_count: 1,
        params: &[IntrinsicParamKind::IntIndex],
        return_kind: IntrinsicReturnKind::TensorTopkPair,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorTopk),
        missing_generic_issue: Some("tensor_topk_size_required"),
        excess_generic_issue: Some("tensor_topk_generic_arity"),
        value_arity_issue: Some("tensor_topk_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: Some(0),
        lifecycle: IntrinsicLifecycle::Active,
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "rope_half",
        generic: &[CatalogGenericParam::magnitudo("dim")],
        valid_via_words: &[],
        arg_count: 2,
        params: &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::TensorPeer],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorRopeHalf),
        missing_generic_issue: Some("rope_half_dim_required"),
        excess_generic_issue: Some("rope_half_generic_arity"),
        value_arity_issue: Some("rope_half_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Retired {
            diagnostic: radix_diagnostics::DiagnosticId::RopeHalfRetired,
        },
    },
    intrinsic!(
        Tensor,
        "gelu",
        0,
        &[],
        SameAsReceiver,
        collection TensorGelu
    ),
    // SiLU composes existing tensor operations as x / (1 + exp(-x)); it does not need a new
    // collection op. Its special MIR expansion is why CodegenOnly is not a support verdict.
    intrinsic!(Tensor, "silu", 0, &[], SameAsReceiver, CodegenOnly),
    // Logistic activation lifts elementwise from the same composition as the scalar row.
    intrinsic!(Tensor, "sigmoid", 0, &[], SameAsReceiver, CodegenOnly),
    // Stop-gradient on a tensor: same value, type and shape; no cotangent flows to the receiver.
    intrinsic!(Tensor, "detach", 0, &[], SameAsReceiver, CodegenOnly),
    // Linear interpolation composes `a + (b - a) * t` elementwise; a scalar `t`
    // broadcasts through the existing tensor multiply.
    intrinsic!(
        Tensor,
        "lerp",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    // Only cataloged built-in functions are lifted elementwise, not arbitrary user functions.
    // MirMathFunction owns their identities and float-only classification: absolute value
    // also permits integer elements, while the transcendental functions require floats.
    intrinsic!(Tensor, "abs", 0, &[], SameAsReceiver, math Abs),
    intrinsic!(Tensor, "sqrt", 0, &[], SameAsReceiver, math Sqrt),
    intrinsic!(Tensor, "rsqrt", 0, &[], SameAsReceiver, math Rsqrt),
    intrinsic!(Tensor, "sign", 0, &[], SameAsReceiver, math Sign),
    intrinsic!(Tensor, "floor", 0, &[], IntFromFloat, math Floor),
    intrinsic!(Tensor, "ceiling", 0, &[], IntFromFloat, math Ceiling),
    intrinsic!(Tensor, "round", 0, &[], IntFromFloat, math Round),
    intrinsic!(Tensor, "truncate", 0, &[], IntFromFloat, math Truncate),
    intrinsic!(Tensor, "cbrt", 0, &[], SameAsReceiver, math Cbrt),
    intrinsic!(Tensor, "exp", 0, &[], SameAsReceiver, math Exp),
    intrinsic!(Tensor, "ln", 0, &[], SameAsReceiver, math Ln),
    intrinsic!(Tensor, "log10", 0, &[], SameAsReceiver, math Log10),
    intrinsic!(Tensor, "sin", 0, &[], SameAsReceiver, math Sin),
    intrinsic!(Tensor, "cos", 0, &[], SameAsReceiver, math Cos),
    intrinsic!(Tensor, "tan", 0, &[], SameAsReceiver, math Tan),
    intrinsic!(Tensor, "asin", 0, &[], SameAsReceiver, math Asin),
    intrinsic!(Tensor, "acos", 0, &[], SameAsReceiver, math Acos),
    intrinsic!(Tensor, "atan", 0, &[], SameAsReceiver, math Atan),
    intrinsic!(Tensor, "sinh", 0, &[], SameAsReceiver, math Sinh),
    intrinsic!(Tensor, "cosh", 0, &[], SameAsReceiver, math Cosh),
    intrinsic!(Tensor, "tanh", 0, &[], SameAsReceiver, math Tanh),
    intrinsic!(Tensor, "asinh", 0, &[], SameAsReceiver, math Asinh),
    intrinsic!(Tensor, "acosh", 0, &[], SameAsReceiver, math Acosh),
    intrinsic!(Tensor, "atanh", 0, &[], SameAsReceiver, math Atanh),
    intrinsic!(Tensor, "exp2", 0, &[], SameAsReceiver, math Exp2),
    intrinsic!(Tensor, "log2", 0, &[], SameAsReceiver, math Log2),
    intrinsic!(Tensor, "expm1", 0, &[], SameAsReceiver, math Expm1),
    intrinsic!(Tensor, "log1p", 0, &[], SameAsReceiver, math Log1p),
    // Binary tensor lifts take a second tensor of the receiver's own shape: ReceiverSelf
    // keeps the operand equal-shaped, unlike TensorPeer, which broadcasts. Both functions
    // are float-only, like the unary transcendental lifts above.
    intrinsic!(Tensor, "atan2", 1, &[IntrinsicParamKind::ReceiverSelf], SameAsReceiver, tensor_math2 Atan2),
    intrinsic!(Tensor, "hypot", 1, &[IntrinsicParamKind::ReceiverSelf], SameAsReceiver, tensor_math2 Hypot),
    intrinsic!(Tensor, "ldexp", 1, &[IntrinsicParamKind::LdexpExponent], SameAsReceiver, collection TensorLdexp),
    intrinsic!(
        Tensor,
        "fma",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        collection TensorFma
    ),
    intrinsic!(
        Tensor,
        "relu",
        0,
        &[],
        SameAsReceiver,
        collection TensorRelu
    ),
    intrinsic!(
        Tensor,
        "cross_entropy",
        1,
        &[IntrinsicParamKind::TensorPeer],
        NumericInner,
        collection TensorCruxEntropia
    ),
    // Both arities typecheck the integer-ID overload (`i32`/`u32` class IDs,
    // optional row weights) into the distinct fused primal; the one-argument
    // entry keeps dense dispatch for a floating peer, selected by the resolved
    // argument type during AIR or MIR lowering.
    intrinsic!(
        Tensor,
        "cross_entropy",
        2,
        &[
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer
        ],
        NumericInner,
        collection TensorCruxEntropiaInteger
    ),
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "logsumexp",
            1,
            &[IntrinsicParamKind::IntIndex],
            SameAsReceiver,
            collection TensorLogSumExp
        )
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "softmax",
        generic: &[CatalogGenericParam::via_words(
            "mask",
            "full",
            &["full", "causal"],
        )],
        valid_via_words: &["full", "causal"],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorSoftmax),
        missing_generic_issue: None,
        excess_generic_issue: Some("softmax_generic_arity"),
        value_arity_issue: None,
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "softmax_causal",
        generic: &[],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorCausalMaskedSoftmax),
        missing_generic_issue: None,
        excess_generic_issue: None,
        value_arity_issue: None,
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Retired {
            diagnostic: radix_diagnostics::DiagnosticId::SoftmaxCausalRetired,
        },
    },
    intrinsic!(
        Tensor,
        "eq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "neq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    // Fused whole-aggregate ordered comparisons (`⊏`/`⊑`/`⊐`/`⊒`); typecheck validates
    // numeric equal-shape or scalar broadcast operands and rewrites directly into
    // `HirExpressionKind::ShapedCompare` returning scalar `bool`.
    intrinsic!(
        Tensor,
        "below",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "beloweq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "above",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "aboveeq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "transpose",
        0,
        &[],
        SameAsReceiver,
        collection TensorTranspose
    ),
    // Two-axis transpose `x.transpose(axis i, axis j)`: semantic and MIR lowering
    // special-case this row (both arguments carry the `axis` marker); the
    // zero-argument row above keeps its existing meaning.
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "transpose",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex],
            SameAsReceiver,
            CodegenOnly
        )
    },
    // Static target-type permutation `x.permute<Target>()`: semantic validates the
    // axis correspondence (E1914 on ambiguity) and MIR lowering emits
    // `TensorPermute` (or the rank-2 transpose recipe for a [1, 0] swap).
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "permute",
        generic: &[CatalogGenericParam::typus("T")],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::GenericType,
        mir_kind: IntrinsicMirKind::CodegenOnly,
        missing_generic_issue: None,
        excess_generic_issue: None,
        value_arity_issue: None,
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    intrinsic!(
        Tensor,
        "routed",
        3,
        &[
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer
        ],
        SameAsReceiver,
        CodegenOnly
    ),
    // Lazy block-scaled view `w.scaled(scales[, biases])`: the checker owns the
    // operand rules and `⋅` owns the contraction validation and fusion.
    intrinsic!(
        Tensor,
        "scaled",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Tensor,
        "scaled",
        2,
        &[
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer
        ],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "scaled",
        1,
        &[IntrinsicParamKind::TensorPeer],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "scaled",
        2,
        &[
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer
        ],
        SameAsReceiver,
        CodegenOnly
    ),
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "layer_norm",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::Inner],
            SameAsReceiver,
            collection TensorLayerNorm
        )
    },
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "layer_norm",
            3,
            &[
                IntrinsicParamKind::IntIndex,
                IntrinsicParamKind::Inner,
                IntrinsicParamKind::TensorPeer,
            ],
            SameAsReceiver,
            collection TensorLayerNorm
        )
    },
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "layer_norm",
            4,
            &[
                IntrinsicParamKind::IntIndex,
                IntrinsicParamKind::Inner,
                IntrinsicParamKind::TensorPeer,
                IntrinsicParamKind::TensorPeer,
            ],
            SameAsReceiver,
            collection TensorLayerNorm
        )
    },
    intrinsic!(
        Tensor,
        "materialize",
        0,
        &[],
        SameAsReceiver,
        collection TensorMaterialize
    ),
    // The sized leading-axis window has its own non-failable, trapping contract.
    MethodIntrinsic {
        generic: &[CatalogGenericParam::magnitudo("N")],
        missing_generic_issue: Some("slice_view_size_required"),
        ..intrinsic_row!(
            Tensor,
            "sectio",
            1,
            &[IntrinsicParamKind::IntIndex],
            SameAsReceiver,
            IntrinsicMirKind::TensorSliceView
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Tensor,
            "sectio",
            2,
            &[IntrinsicParamKind::IntIndex, IntrinsicParamKind::IntIndex],
            SameAsReceiver,
            collection TensorSlice
        )
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Tensor,
            "sectio",
            3,
            &[
                IntrinsicParamKind::IntIndex,
                IntrinsicParamKind::IntIndex,
                IntrinsicParamKind::IntIndex,
            ],
            SameAsReceiver,
            collection TensorSlice
        )
    },
    intrinsic!(
        Tensor,
        "expande",
        1,
        &[IntrinsicParamKind::IntArray],
        SameAsReceiver,
        collection TensorExpand
    ),
    intrinsic!(
        Tensor,
        "disloco",
        1,
        &[IntrinsicParamKind::IntArray],
        SameAsReceiver,
        collection TensorShift
    ),
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "limes",
        generic: &[CatalogGenericParam::via("Policy")],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::TensorEdgePolicy,
        missing_generic_issue: Some("tensor_limes_policy_required"),
        excess_generic_issue: Some("tensor_limes_policy_arity"),
        value_arity_issue: Some("tensor_limes_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        lifecycle: IntrinsicLifecycle::Active,
    },
    // matrix
    intrinsic!(
        Matrix,
        "addita",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "subtracta",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "multiplicata",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "divisa",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Matrix multiplication contracts the receiver's columns with the peer's rows, so
    // neither argument nor result is the receiver type. Its specialized checker replaces
    // these placeholder receiver recipes rather than admitting only a square product.
    intrinsic!(
        Matrix,
        "matmul",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Matrix application needs a vector peer/result derived from rows and columns. Its
    // specialized checker replaces these placeholder receiver recipes, rather than admitting
    // a matrix argument merely because ReceiverSelf appears in the row.
    intrinsic!(
        Matrix,
        "applica",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Inversion can be singular, so its value result is nullable independently of the
    // alternate-exit mechanism. Concrete shape support is a consumer restriction.
    intrinsic!(
        Matrix,
        IntrinsicId::Invert.canonical_key(),
        0,
        &[],
        OptionReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        IntrinsicId::Determinant.canonical_key(),
        0,
        &[],
        SameAsReceiver,
        CodegenOnly
    ),
    // Rank-2 transpose: [R, C] → [C, R]. The return type is specialized in
    // typecheck (SameAsReceiver would keep the receiver shape).
    intrinsic!(Matrix, "transpose", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(
        Matrix,
        "eq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "neq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "below",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "beloweq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "above",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "aboveeq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    // Cellwise extremum (`⊔`/`⊓`) against a scalar or a same-shape matrix.
    intrinsic!(
        Matrix,
        "maximus",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Matrix,
        "minimus",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Linear interpolation composes `a + (b - a) * t` in MIR lowering, like the tensor form;
    // the scalar weight broadcasts across every cell.
    intrinsic!(
        Matrix,
        "lerp",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    // Matrix length is rows times columns, not the number of rows or axes.
    intrinsic!(Matrix, "longitudo", 0, &[], Int, collection Length),
    // Matrix coordinate access reuses tensor operations. Optional `accipe` differs from the
    // checked `apud`/`ponde` contracts through its nullable result and absent alternate exit,
    // not through a different get operation.
    intrinsic!(
        Matrix,
        "accipe",
        1,
        &[IntrinsicParamKind::IntArray],
        OptionInner,
        collection TensorGet
    ),
    MethodIntrinsic {
        failable: true,
        range_checked_arg: Some(0),
        ..intrinsic!(
            Matrix,
            "apud",
            1,
            &[IntrinsicParamKind::IntArray],
            Inner,
            collection TensorGet
        )
    },
    MethodIntrinsic {
        failable: true,
        range_checked_arg: Some(0),
        ..intrinsic!(
            Matrix,
            "ponde",
            2,
            &[IntrinsicParamKind::IntArray, IntrinsicParamKind::Inner],
            Void,
            collection TensorSet
        )
    },
    // The cataloged unary scalar math functions lift over matrix cells cell by
    // cell: MIR lowering reads each cell, applies the scalar operation, and
    // assembles the result matrix. `MirMathFunction` owns float-only
    // classification, so `abs` also takes integer cells.
    intrinsic!(Matrix, "abs", 0, &[], SameAsReceiver, register_math Abs),
    intrinsic!(Matrix, "sqrt", 0, &[], SameAsReceiver, register_math Sqrt),
    intrinsic!(Matrix, "rsqrt", 0, &[], SameAsReceiver, register_math Rsqrt),
    intrinsic!(Matrix, "sign", 0, &[], SameAsReceiver, register_math Sign),
    intrinsic!(Matrix, "floor", 0, &[], IntFromFloat, register_math Floor),
    intrinsic!(Matrix, "ceiling", 0, &[], IntFromFloat, register_math Ceiling),
    intrinsic!(Matrix, "round", 0, &[], IntFromFloat, register_math Round),
    intrinsic!(Matrix, "truncate", 0, &[], IntFromFloat, register_math Truncate),
    intrinsic!(Matrix, "cbrt", 0, &[], SameAsReceiver, register_math Cbrt),
    intrinsic!(Matrix, "exp", 0, &[], SameAsReceiver, register_math Exp),
    intrinsic!(Matrix, "ln", 0, &[], SameAsReceiver, register_math Ln),
    intrinsic!(Matrix, "log10", 0, &[], SameAsReceiver, register_math Log10),
    intrinsic!(Matrix, "sin", 0, &[], SameAsReceiver, register_math Sin),
    intrinsic!(Matrix, "cos", 0, &[], SameAsReceiver, register_math Cos),
    intrinsic!(Matrix, "tan", 0, &[], SameAsReceiver, register_math Tan),
    intrinsic!(Matrix, "asin", 0, &[], SameAsReceiver, register_math Asin),
    intrinsic!(Matrix, "acos", 0, &[], SameAsReceiver, register_math Acos),
    intrinsic!(Matrix, "atan", 0, &[], SameAsReceiver, register_math Atan),
    intrinsic!(Matrix, "sinh", 0, &[], SameAsReceiver, register_math Sinh),
    intrinsic!(Matrix, "cosh", 0, &[], SameAsReceiver, register_math Cosh),
    intrinsic!(Matrix, "tanh", 0, &[], SameAsReceiver, register_math Tanh),
    intrinsic!(Matrix, "asinh", 0, &[], SameAsReceiver, register_math Asinh),
    intrinsic!(Matrix, "acosh", 0, &[], SameAsReceiver, register_math Acosh),
    intrinsic!(Matrix, "atanh", 0, &[], SameAsReceiver, register_math Atanh),
    intrinsic!(Matrix, "exp2", 0, &[], SameAsReceiver, register_math Exp2),
    intrinsic!(Matrix, "log2", 0, &[], SameAsReceiver, register_math Log2),
    intrinsic!(Matrix, "expm1", 0, &[], SameAsReceiver, register_math Expm1),
    intrinsic!(Matrix, "log1p", 0, &[], SameAsReceiver, register_math Log1p),
    intrinsic!(Matrix, "ldexp", 1, &[IntrinsicParamKind::LdexpExponent], SameAsReceiver, collection Ldexp),
    intrinsic!(
        Matrix,
        "fma",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        collection Fma
    ),
    // vector
    intrinsic!(
        Vector,
        "addita",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "subtracta",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "multiplicata",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "divisa",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "dot",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        Inner,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "dot4",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        Inner,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "cross",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Lanewise extremum (`⊔`/`⊓`) against a scalar or a same-shape vector;
    // typecheck owns the peer rule, MIR lowering unrolls the lanes.
    intrinsic!(
        Vector,
        "maximus",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "minimus",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        CodegenOnly
    ),
    // Linear interpolation composes `a + (b - a) * t` in MIR lowering, like the tensor form;
    // the scalar weight broadcasts across every lane.
    intrinsic!(
        Vector,
        "lerp",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::Inner],
        SameAsReceiver,
        CodegenOnly
    ),
    // Vector length is its lane count; a Euclidean norm must not share that identity.
    intrinsic!(Vector, "longitudo", 0, &[], Int, CodegenOnly),
    intrinsic!(Vector, "norm", 0, &[], Inner, CodegenOnly),
    intrinsic!(Vector, "normalize", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(Vector, "crea", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(
        Vector,
        "eq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "neq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        ShapedBoolMask,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "below",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "beloweq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "above",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    intrinsic!(
        Vector,
        "aboveeq",
        1,
        &[IntrinsicParamKind::TensorPeer],
        Bool,
        CodegenOnly
    ),
    // The cataloged unary scalar math functions lift over vector lanes lane by
    // lane: MIR expansion reads each lane, applies the scalar operation, and
    // assembles the result vector. `MirMathFunction` owns float-only classification.
    intrinsic!(Vector, "abs", 0, &[], SameAsReceiver, register_math Abs),
    intrinsic!(Vector, "sqrt", 0, &[], SameAsReceiver, register_math Sqrt),
    intrinsic!(Vector, "rsqrt", 0, &[], SameAsReceiver, register_math Rsqrt),
    intrinsic!(Vector, "sign", 0, &[], SameAsReceiver, register_math Sign),
    intrinsic!(Vector, "floor", 0, &[], IntFromFloat, register_math Floor),
    intrinsic!(Vector, "ceiling", 0, &[], IntFromFloat, register_math Ceiling),
    intrinsic!(Vector, "round", 0, &[], IntFromFloat, register_math Round),
    intrinsic!(Vector, "truncate", 0, &[], IntFromFloat, register_math Truncate),
    intrinsic!(Vector, "cbrt", 0, &[], SameAsReceiver, register_math Cbrt),
    intrinsic!(Vector, "exp", 0, &[], SameAsReceiver, register_math Exp),
    intrinsic!(Vector, "ln", 0, &[], SameAsReceiver, register_math Ln),
    intrinsic!(Vector, "log10", 0, &[], SameAsReceiver, register_math Log10),
    intrinsic!(Vector, "sin", 0, &[], SameAsReceiver, register_math Sin),
    intrinsic!(Vector, "cos", 0, &[], SameAsReceiver, register_math Cos),
    intrinsic!(Vector, "tan", 0, &[], SameAsReceiver, register_math Tan),
    intrinsic!(Vector, "asin", 0, &[], SameAsReceiver, register_math Asin),
    intrinsic!(Vector, "acos", 0, &[], SameAsReceiver, register_math Acos),
    intrinsic!(Vector, "atan", 0, &[], SameAsReceiver, register_math Atan),
    intrinsic!(Vector, "sinh", 0, &[], SameAsReceiver, register_math Sinh),
    intrinsic!(Vector, "cosh", 0, &[], SameAsReceiver, register_math Cosh),
    intrinsic!(Vector, "tanh", 0, &[], SameAsReceiver, register_math Tanh),
    intrinsic!(Vector, "asinh", 0, &[], SameAsReceiver, register_math Asinh),
    intrinsic!(Vector, "acosh", 0, &[], SameAsReceiver, register_math Acosh),
    intrinsic!(Vector, "atanh", 0, &[], SameAsReceiver, register_math Atanh),
    intrinsic!(Vector, "exp2", 0, &[], SameAsReceiver, register_math Exp2),
    intrinsic!(Vector, "log2", 0, &[], SameAsReceiver, register_math Log2),
    intrinsic!(Vector, "expm1", 0, &[], SameAsReceiver, register_math Expm1),
    intrinsic!(Vector, "log1p", 0, &[], SameAsReceiver, register_math Log1p),
    intrinsic!(Vector, "ldexp", 1, &[IntrinsicParamKind::LdexpExponent], SameAsReceiver, collection Ldexp),
    intrinsic!(
        Vector,
        "fma",
        2,
        &[IntrinsicParamKind::ReceiverSelf, IntrinsicParamKind::ReceiverSelf],
        SameAsReceiver,
        collection Fma
    ),
    // intervallum
    intrinsic!(Range, "clamp", 1, &[IntrinsicParamKind::ReceiverSelf], SameAsReceiver, collection IntervalClamp),
    intrinsic!(Range, "continet", 1, &[IntrinsicParamKind::Inner], Bool, collection IntervalContains),
    intrinsic!(
        Range,
        "inter",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        OptionReceiver,
        collection IntervalIntersect
    ),
    intrinsic!(
        Range,
        "union",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        OptionReceiver,
        collection IntervalUnion
    ),
    intrinsic!(Range, "longitudo", 0, &[], Int, collection IntervalLength),
    intrinsic!(Range, "subset", 1, &[IntrinsicParamKind::ReceiverSelf], Bool, collection IsStrictSubset),
    intrinsic!(Range, "subseteq", 1, &[IntrinsicParamKind::ReceiverSelf], Bool, collection IsSubset),
    intrinsic!(Range, "supset", 1, &[IntrinsicParamKind::ReceiverSelf], Bool, collection IsStrictSuperset),
    intrinsic!(Range, "supseteq", 1, &[IntrinsicParamKind::ReceiverSelf], Bool, collection IsSuperset),
    // regex
    // Matching a pattern produces a predicate, while finding retains a match object for
    // accessors. Keeping separate identities avoids discarding that result distinction.
    intrinsic!(Regex, "consentit", 1, &[IntrinsicParamKind::String], Bool, collection RegexMatches),
    intrinsic!(Regex, "inventa", 1, &[IntrinsicParamKind::String], OptionMatch, collection RegexFind),
    intrinsic!(Regex, "collecta", 1, &[IntrinsicParamKind::String], MatchArray, collection RegexFindAll),
    intrinsic!(Regex, "divide", 1, &[IntrinsicParamKind::String], StringArray, collection RegexSplit),
    // Literal and callback replacement share one row; syntax-directed checking chooses the
    // second slot's form. Text escaping is a text method, not a regex replacement mode.
    intrinsic!(Regex, "muta", 2, &[IntrinsicParamKind::String, IntrinsicParamKind::StringOrReplacer], String, collection RegexReplace),
    // match
    intrinsic!(Match, "inventum", 0, &[], String, collection MatchText),
    intrinsic!(Match, "principium", 0, &[], Int, collection MatchStart),
    intrinsic!(Match, "terminus", 0, &[], Int, collection MatchEnd),
    intrinsic!(Match, "coetus", 1, &[IntrinsicParamKind::IntIndex], OptionString, collection MatchGroup),
    intrinsic!(Match, "nominatus", 1, &[IntrinsicParamKind::String], OptionString, collection MatchNamed),
    // complex
    intrinsic!(Complex, "conj", 0, &[], SameAsReceiver, complex Conj),
    intrinsic!(Complex, "abs", 0, &[], Inner, complex Abs),
    intrinsic!(Complex, "norm", 0, &[], Inner, complex Abs),
    intrinsic!(Complex, "exp", 0, &[], SameAsReceiver, complex Exp),
    intrinsic!(Complex, "ln", 0, &[], SameAsReceiver, complex Ln),
    intrinsic!(Complex, "sqrt", 0, &[], SameAsReceiver, complex Sqrt),
    intrinsic!(Complex, "sin", 0, &[], SameAsReceiver, complex Sin),
    intrinsic!(Complex, "cos", 0, &[], SameAsReceiver, complex Cos),
];

/// A namespace/struct result recipe interpreted after generic binding.
///
/// These calls are separate from receiver-method lookup. A tensor constructor returns the
/// bound target type; conversation methods form a directional view of the bound payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceReturnKind {
    /// The first bound type argument, validated as the complete target tensor type.
    GenericType,
    /// An inbound `tuus<T>` conversation view with the bound or inferred payload type.
    ReceiveView,
    /// An outbound `meus<T>` conversation view with the bound or inferred payload type.
    SendView,
}

/// A constructor or conversation-view signature keyed by canonical owner and method name.
///
/// These rows share generic descriptors with [`MethodIntrinsic`] but have no ordinary receiver
/// parameter recipes or MIR tag. Consumers own value-argument checking and construction. The
/// static namespace catalog requires nonempty generic declarations and unique complete keys;
/// arbitrary public struct construction does not enforce either requirement.
#[derive(Debug, Clone, Copy)]
pub struct NamespaceIntrinsic {
    /// Canonical catalog owner (`tensor` or `sermo`), not an interned definition ID.
    pub namespace: &'static str,
    /// Canonical constructor/view identity; not necessarily the authored locale spelling.
    pub faber_name: &'static str,
    /// Ordered generic declarations, including defaults; must be nonempty in the static catalog.
    pub generic: &'static [CatalogGenericParam],
    /// Value-argument count excluding generics and, for conversation views, the receiver.
    pub arg_count: usize,
    /// Issue override for too few generics; `None` uses ordinary type-argument arity reporting.
    pub missing_generic_issue: Option<&'static str>,
    /// Issue override for too many generics; `None` uses ordinary type-argument arity reporting.
    pub excess_generic_issue: Option<&'static str>,
    /// Issue override for value arguments on a zero-value row; `None` uses ordinary arity
    /// reporting. Other value arities are checked by the constructor/view-specific checker.
    pub value_arity_issue: Option<&'static str>,
    /// Qualified method label used by selected arity diagnostics, not a lookup key.
    /// `None` omits the excess-generic diagnostic's method argument; conversation value-arity
    /// reporting falls back to `faber_name`.
    pub diagnostic_method: Option<&'static str>,
    /// How the bound generic type becomes the constructor result or directional view payload.
    pub return_kind: NamespaceReturnKind,
    /// Edition lifecycle status (active, soft-deprecated, or retired).
    pub lifecycle: IntrinsicLifecycle,
}

/// Direction of a conversation view, used to scope locale-projected method names.
///
/// This is a naming identity, not the nominal view type or its payload. Semantic analysis
/// keeps the corresponding type, route, and send/receive permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SermoViewKind {
    /// Outbound/send view (`meus`), whose projected catalog method closes the view.
    Send,
    /// Inbound/receive view (`tuus`), with receive, cursor, drain, and close method names.
    Receive,
}

/// A directional-view method identity participating in reader-locale projection.
///
/// The checker types these methods separately, so this row deliberately has no arity or type
/// recipes. Locale `[intrinsics]` rows use the canonical name; the view scopes reverse lookup.
/// The send verb `da` is absent from this table and is not projected through it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SermoViewMethod {
    /// Direction in which this canonical name is registered; identical names can occur in both.
    pub view: SermoViewKind,
    /// Canonical Latin identity used as the locale-pack key and canonicalized HIR method name.
    pub faber_name: &'static str,
}

/// Name-only catalog for locale-projected methods of directional conversation views.
///
/// The checker and Faber re-emitter share these identities with locale-pack validation and
/// reverse-name caches. Entries are scoped by view; they do not register generic namespace
/// constructors or replace the bespoke method signatures in semantic checking.
pub static SERMO_VIEW_METHODS: &[SermoViewMethod] = &[
    SermoViewMethod {
        view: SermoViewKind::Send,
        faber_name: "fini",
    },
    SermoViewMethod {
        view: SermoViewKind::Receive,
        faber_name: "accipe",
    },
    SermoViewMethod {
        view: SermoViewKind::Receive,
        faber_name: "cursor",
    },
    SermoViewMethod {
        view: SermoViewKind::Receive,
        faber_name: "exhauri",
    },
    SermoViewMethod {
        view: SermoViewKind::Receive,
        faber_name: "fini",
    },
];

/// Generic tensor constructors and conversation-view constructors, keyed by owner and name.
///
/// Each row must declare generics even when defaults allow an empty explicit argument list.
/// The invariant tests require unique complete keys, while namespace lookup in `lib.rs` ignores
/// generic count and returns only a unique matching row. No receiver-method index includes
/// these rows; the `sermo` owner routes conversation methods through the same descriptor shape.
pub static NAMESPACE_INTRINSICS: &[NamespaceIntrinsic] = &[
    NamespaceIntrinsic {
        namespace: "sermo",
        faber_name: "meus",
        generic: &[CatalogGenericParam::typus_default_valor("T")],
        arg_count: 0,
        missing_generic_issue: None,
        excess_generic_issue: Some("sermo_view_payload_type_arg_count"),
        value_arity_issue: None,
        diagnostic_method: Some("sermo.meus"),
        return_kind: NamespaceReturnKind::SendView,
        lifecycle: IntrinsicLifecycle::Active,
    },
    NamespaceIntrinsic {
        namespace: "sermo",
        faber_name: "tuus",
        generic: &[CatalogGenericParam::typus_default_valor("T")],
        arg_count: 0,
        missing_generic_issue: None,
        excess_generic_issue: Some("sermo_view_payload_type_arg_count"),
        value_arity_issue: None,
        diagnostic_method: Some("sermo.tuus"),
        return_kind: NamespaceReturnKind::ReceiveView,
        lifecycle: IntrinsicLifecycle::Active,
    },
    NamespaceIntrinsic {
        namespace: "tensor",
        faber_name: "creata",
        generic: &[CatalogGenericParam::typus("T")],
        arg_count: 1,
        missing_generic_issue: Some("tensor_creata_complete_type_arg_required"),
        excess_generic_issue: None,
        value_arity_issue: None,
        diagnostic_method: None,
        return_kind: NamespaceReturnKind::GenericType,
        lifecycle: IntrinsicLifecycle::Active,
    },
    NamespaceIntrinsic {
        namespace: "tensor",
        faber_name: "structa",
        generic: &[CatalogGenericParam::typus("T")],
        arg_count: 1,
        missing_generic_issue: None,
        excess_generic_issue: None,
        value_arity_issue: None,
        diagnostic_method: None,
        return_kind: NamespaceReturnKind::GenericType,
        lifecycle: IntrinsicLifecycle::Active,
    },
    NamespaceIntrinsic {
        namespace: "tensor",
        faber_name: "concat",
        generic: &[CatalogGenericParam::typus("T")],
        arg_count: 2,
        missing_generic_issue: None,
        excess_generic_issue: None,
        value_arity_issue: None,
        diagnostic_method: None,
        return_kind: NamespaceReturnKind::GenericType,
        lifecycle: IntrinsicLifecycle::Active,
    },
];
