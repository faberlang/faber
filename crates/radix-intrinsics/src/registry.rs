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
    MirMathFunction,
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
    Attention => "attention",
    Scatter => "scatter",
    Build => "strue",
    ActivationTanh => "activatio_tanh",
    SumAxis => "summa_axis",
    Abs => "abs",
    Get => "accipe",
    Acos => "acos",
    Acosh => "acosh",
    Add => "adde",
    Added => "addita",
    AddedBias => "addita_bias",
    Flip => "alterna",
    Flipped => "alternata",
    Append => "appende",
    Apply => "applica",
    Approx => "approximata",
    At => "apud",
    Argmax => "argmaxima",
    Argmin => "argminima",
    Ascii => "ascii",
    Asin => "asin",
    Asinh => "asinh",
    Atan => "atan",
    Atan2 => "atan2",
    Atanh => "atanh",
    Cbrt => "cbrt",
    Ceiling => "ceiling",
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
    Flatten => "flatten",
    Floor => "floor",
    View => "formata",
    Gather => "gather",
    Gelu => "gelu",
    Has => "habet",
    Hypot => "hypot",
    Sink => "immerge",
    StartsWith => "initium",
    Intersect => "inter",
    Intersection => "intersectio",
    Find => "inventa",
    Text => "inventum",
    Invert => "inversa",
    Reverse => "inverte",
    LayerNorm => "layer_norm",
    Ldexp => "ldexp",
    Letter => "letter",
    Edge => "limes",
    Ln => "ln",
    Load => "load",
    Log10 => "log10",
    Log1p => "log1p",
    Log2 => "log2",
    Length => "longitudo",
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
    Start => "principium",
    Any => "quilibet",
    Rank => "rank",
    Trim => "recide",
    Reduce => "reducta",
    Relu => "relu",
    FindMatching => "reperta",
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
    Sinh => "sinh",
    ShiftLeft => "sinistra",
    ShiftedLeft => "sinistrata",
    Softmax => "softmax",
    SoftmaxCausal => "softmax_causal",
    Space => "space",
    Sqrt => "sqrt",
    Store => "store",
    Subseteq => "subseteq",
    Subtracted => "subtracta",
    Subtract => "subtrahe",
    Sum => "summa",
    Supseteq => "supseteq",
    Swizzle => "swizzle",
    DifferenceSymmetric => "symmetrica",
    Tan => "tan",
    Tanh => "tanh",
    End => "terminus",
    Transpose => "transpose",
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
    /// Character receiver family, reserved for scalar classification methods.
    Littera,
    /// List methods, also shared by byte buffers; capacity and length ranges stay in the type.
    Lista,
    /// Map methods parameterized by key and value types; callers adapt ledger receivers here.
    Tabula,
    /// Set methods parameterized by the element type.
    Copia,
    /// Text methods, also used after the ASCII family for bounded ASCII receivers.
    Textus,
    /// ASCII cursor methods; bare ASCII uses only this family, not the text family.
    Ascii,
    /// Shared integer/float methods; float and modular-word restrictions are checked elsewhere.
    Numeric,
    /// Float-specific rounding and scalar math, tried before the shared numeric family.
    Fractus,
    /// Tensor methods whose element/shape legality is established during semantic analysis.
    Tensor,
    /// Fixed-shape, rank-two register values; numeric element and shape rules are separate.
    Matrix,
    /// Sparse tensor methods; semantic analysis requires numeric elements.
    Sparsa,
    /// Fixed-length register vectors; element and lane constraints are checked by consumers.
    Vector,
    /// Numeric interval queries and algebra; stride restrictions are not encoded here.
    Intervallum,
    /// Atomic-cell operations; payload and storage support are not implied by this tag.
    Atomic,
    /// FIFO queue methods for plain and capacity-bounded receivers.
    Queue,
    /// LIFO stack methods for plain and capacity-bounded receivers.
    Stack,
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
    /// Receiver element type, or the whole receiver type for a scalar numeric method.
    Inner,
    /// Map key type `K`; requires keyed receiver context.
    Key,
    /// Map value type `V`; requires keyed receiver context.
    Value,
    /// A `numerus` index/count/axis slot; bounds and marker rules are checked separately.
    NumerusIndex,
    /// A text value, independent of the receiver element type.
    Textus,
    /// Regex replacement: text, or a syntactic one-argument match-to-text closure.
    /// The checker selects callback typing from the argument expression; this is not an
    /// ordinary union of text and function types.
    TextusOrReplacer,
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
    NumerusArray,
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
    /// No value result (`vacuum`); the mutation classifier treats this as an in-place method.
    Vacuum,
    /// A boolean predicate result.
    Bool,
    /// A bare `numerus` result, commonly a length, count, rank, or match offset.
    Numerus,
    /// A text result, not the receiver element type.
    Textus,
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
    /// A list of map keys; iteration order is not specified by this result recipe.
    ArrayKey,
    /// A list of map values; iteration order is not specified by this result recipe.
    ArrayValue,
    /// A set of receiver elements, as for set filtering or algebra.
    SetInner,
    /// The receiver type unless specialized checking computes a changed shape.
    /// Shape-changing tensor methods use fresh shape inference; matrix transpose and matrix
    /// application also refine their result rather than copying the receiver type blindly.
    SameAsReceiver,
    /// A receiver-shaped result or `nihil`, for partial interval algebra or matrix inversion.
    OptionReceiver,
    /// A numeric extremum index, or `nihil` for an empty source; never a `-1` sentinel.
    /// Semantic analysis requires numeric elements. Tie and floating-point selection behavior
    /// belong to the `MirCollectionOp` extrema operations, not to this type recipe.
    OptionNumerus,
    /// A bare `numerus` result for float rounding; the input float width is not preserved.
    NumerusFromFractus,
    /// Float mean result: `fractus<f64>` for integer elements, matching width for floats.
    /// Unsupported elements/widths are rejected by the checker rather than using integer division.
    FractusFromElement,
    /// A dense tensor retaining the sparse receiver element type and shape.
    DenseFromSparsa,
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
    TextusArray,
    /// An inferred regex match or `nihil` when no match exists; no source type name is required.
    OptionMatch,
    /// A list of inferred regex matches; an empty list means no matches.
    MatchArray,
    /// Text or `nihil` for an unavailable read/capture.
    /// For capture groups, absence includes both a nonexistent group and a nonparticipating one.
    OptionTextus,
    /// A `cursor<littera>` for walking text or ASCII scalars, not byte offsets.
    CursorLittera,
    /// The type bound to the first declared type generic, validated as a tensor for `formata`.
    GenericTypus,
}

/// A dispatch tag for lowering, not a proof of target availability.
///
/// Direct operations can be extracted without interpretation. Higher-order and special tags
/// require dedicated lowering paths. `CodegenOnly` means no direct operation is recorded here;
/// it does not prohibit a MIR consumer from implementing a special expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntrinsicMirKind {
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
    /// Append each source element in order, in place, through a dedicated loop expansion.
    /// There is no callback and no single collection operation for the whole join.
    ListExtend,
    /// A checked, source-bound byte slice view, requiring specialized lowering.
    ByteSliceView,
    /// A character classification predicate, returning a Boolean for one Unicode scalar.
    CharClassification(radix_types::CharClassification),
    /// Callback-based filtering of a list or set, preserving the collection family.
    HigherOrderFiltrata,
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
    HigherOrderCumulata,
    /// No direct MIR operation recorded in this row.
    /// Consumers may implement specialized lowering (for example numeric operators or `SiLU`)
    /// or refuse the method; this tag alone establishes neither support nor refusal.
    CodegenOnly,
    /// A tensor edge-policy operation requiring a resolved policy payload during MIR lowering.
    TensorLimes,
    /// A scalar complex operation (`conj`, `abs`, `exp`, `ln`, `sqrt`, `sin`, `cos`).
    Complex(MirComplexOp),
}

/// An arena-independent default for a declared catalog generic.
///
/// Semantic analysis interns the represented type in its own arena before generic binding;
/// the catalog stores neither a type ID nor an inference variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogGenericDefault {
    /// The primitive `valor` payload default for an untyped conversation view.
    Valor,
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
            sort: GenericParamSort::Typus,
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
            sort: GenericParamSort::Typus,
            default: Some(CatalogGenericDefault::Valor),
        }
    }

    /// Declare a required magnitude generic, such as a tensor rotation dimension.
    #[must_use]
    pub const fn magnitudo(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Magnitudo,
            default: None,
        }
    }

    /// Declare a required compile-time policy generic (`via V`).
    #[must_use]
    pub const fn via(name: &'static str) -> Self {
        Self {
            name,
            sort: GenericParamSort::Via,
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
            sort: GenericParamSort::Via,
            default: Some(CatalogGenericDefault::PolicyWord(default)),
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
    /// Retirement diagnostic for a row kept only to answer an old spelling.
    /// `None` is a live row; `Some(issue)` makes typechecking refuse every call
    /// with that named issue before binding generics.
    pub retired_issue: Option<&'static str>,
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

    /// Whether the canonical name is a first/last read or removal.
    ///
    /// Tests only `primus`, `ultimus`, `decapita`, and `detrahe`, not the family or signature.
    /// Semantic checking combines this with length-ranged list context to remove nullable
    /// end results; removal can still fail when it would violate the receiver's minimum.
    /// Predicate search is deliberately excluded because a nonempty list need not match.
    #[must_use]
    pub fn reads_list_end(&self) -> bool {
        matches!(
            self.faber_name,
            "primus" | "ultimus" | "decapita" | "detrahe"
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
            retired_issue: None,
        }
    };
}

/// Translate compact catalog notation into a row with a fully typed lowering classification.
///
/// Scalar and tensor math use distinct operation wrappers even when the function is the same.
/// The supplied arity and parameter slice must agree; expansion does not check that invariant.
macro_rules! intrinsic {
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
    &[IntrinsicParamKind::Inner, IntrinsicParamKind::NumerusArray],
    SameAsReceiver,
    collection TensorCreate
);

/// Staged static-axis gather signature, excluded from method lookup until
/// semantic shape checking and AIR construction are connected.
pub const INDEXED_GATHER_ROW: MethodIntrinsic = MethodIntrinsic {
    axis_arg: Some(0),
    ..intrinsic!(
        Tensor,
        "gather",
        2,
        &[IntrinsicParamKind::NumerusIndex, IntrinsicParamKind::TensorIntegerIds],
        GatherShape,
        collection TensorGather
    )
};

/// Staged static-axis scatter signature. It is not in method lookup until
/// semantic checking and AIR construction are connected; overwrite is the
/// implicit default, not an explicit policy word.
pub const INDEXED_SCATTER_ROW: MethodIntrinsic = MethodIntrinsic {
    generic: &[CatalogGenericParam::via_words(
        "policy",
        "overwrite",
        &["sum", "product", "max", "min"],
    )],
    valid_via_words: &["sum", "product", "max", "min"],
    axis_arg: Some(0),
    ..intrinsic!(
        Tensor,
        "scatter",
        3,
        &[
            IntrinsicParamKind::NumerusIndex,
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
    retired_issue: None,
};

/// Staged attention signatures. These are not in `INTRINSICS`: source lookup must
/// remain closed until attention typechecking and lowering are connected. The checker
/// must refine the element and index recipes to f32 and i32, respectively.
pub const ATTENTION_ROWS: [MethodIntrinsic; 2] = [
    ATTENTION_UNCACHED,
    MethodIntrinsic {
        arg_count: 5,
        params: &[
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::TensorPeer,
            IntrinsicParamKind::Inner,
            IntrinsicParamKind::NumerusIndex,
            IntrinsicParamKind::NumerusIndex,
        ],
        ..ATTENTION_UNCACHED
    },
];

/// The immutable catalog of compiler-owned receiver method signatures.
///
/// Rows are grouped by family for review, not sorted for lookup. Complete keys must be unique;
/// name-only and value-arity lookups can still be ambiguous across overloads. `lib.rs` preserves
/// row order within indexed buckets: exact generic lookup selects the first match, whereas
/// other lookups refuse duplicates. Changes here do not supply locale rows, argument checking,
/// or target implementations automatically; each consumer must interpret or reject the recipe.
pub static INTRINSICS: &[MethodIntrinsic] = &[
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
    intrinsic!(Atomic, "store", 1, &[IntrinsicParamKind::AtomicElement], Vacuum, atomic Store),
    // lista
    intrinsic!(Lista, "accipe", 1, &[IntrinsicParamKind::NumerusIndex], OptionInner, collection Index),
    intrinsic!(Lista, "addita", 1, &[IntrinsicParamKind::Inner], ArrayInner, collection AppendImmutable),
    intrinsic!(Lista, "appende", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    // The sink method shares append's parameter, mutation, and lowering contract rather than
    // introducing a second storage operation.
    intrinsic!(Lista, "immerge", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    // Optional and checked reads share Index, but not their result/failure contracts. `apud`
    // returns the element directly and uses an alternate exit instead of nullable absence.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Lista, "apud", 1, &[IntrinsicParamKind::NumerusIndex], Inner, collection Index)
    },
    // Extrema indices use ordinary nullable typing so empty input composes with coalescing.
    // Selection and tie behavior belong to MirCollectionOp::ArgMax/ArgMin, not another name table.
    intrinsic!(Lista, "argmaxima", 0, &[], OptionNumerus, collection ArgMax),
    intrinsic!(Lista, "argminima", 0, &[], OptionNumerus, collection ArgMin),
    intrinsic!(Lista, "continet", 1, &[IntrinsicParamKind::Inner], Bool, collection Contains),
    intrinsic!(
        Lista,
        "cumulata",
        2,
        &[IntrinsicParamKind::Reducer, IntrinsicParamKind::Accumulator],
        ReducerArray,
        HigherOrderCumulata
    ),
    intrinsic!(Lista, "decapita", 0, &[], OptionInner, collection RemoveFirst),
    intrinsic!(
        Lista,
        "filtrata",
        1,
        &[IntrinsicParamKind::Predicate],
        ArrayInner,
        HigherOrderFiltrata
    ),
    // A nonempty list does not guarantee a predicate match, so search cannot share the
    // nonnullable refinement used by unconditional first/last reads.
    intrinsic!(
        Lista,
        "reperta",
        1,
        &[IntrinsicParamKind::Predicate],
        OptionInner,
        HigherOrderFind
    ),
    // Extension accepts a list, not one element. Its dedicated checker restricts the growing
    // receiver to an unbounded list/byte buffer; source lists can be bounded.
    intrinsic!(
        Lista,
        "extende",
        1,
        &[IntrinsicParamKind::ElementArray],
        Vacuum,
        ListExtend
    ),
    intrinsic!(Lista, "inversa", 0, &[], ArrayInner, collection Reverse),
    intrinsic!(Lista, "inverte", 0, &[], Vacuum, collection ReverseInPlace),
    intrinsic!(Lista, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(Lista, "maximus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Maximum),
    intrinsic!(Lista, "minimus", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection Minimum),
    intrinsic!(
        Lista,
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
        ..intrinsic!(Lista, "omissa", 1, &[IntrinsicParamKind::NumerusIndex], ArrayInner, collection DropFirst)
    },
    intrinsic!(
        Lista,
        "omnia",
        1,
        &[IntrinsicParamKind::Predicate],
        Bool,
        HigherOrderAll
    ),
    intrinsic!(Lista, "ordina", 0, &[], Vacuum, CodegenOnly),
    intrinsic!(
        Lista,
        "ordina",
        1,
        &[IntrinsicParamKind::Mapper],
        Vacuum,
        HigherOrderSortBy
    ),
    intrinsic!(Lista, "ordinata", 0, &[], ArrayInner, collection Sort),
    intrinsic!(
        Lista,
        "ordinata",
        1,
        &[IntrinsicParamKind::Mapper],
        ArrayInner,
        HigherOrderSortBy
    ),
    // Taking too many elements is a recoverable bounds failure, not an implicit clamp.
    // The explicit policy override is needed even though Take is a shared collection op.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Lista, "prima", 1, &[IntrinsicParamKind::NumerusIndex], ArrayInner, collection Take)
    },
    intrinsic!(Lista, "primus", 0, &[], OptionInner, collection First),
    intrinsic!(
        Lista,
        "quilibet",
        1,
        &[IntrinsicParamKind::Predicate],
        Bool,
        HigherOrderAny
    ),
    intrinsic!(
        Lista,
        "reducta",
        2,
        &[IntrinsicParamKind::Reducer, IntrinsicParamKind::Accumulator],
        ReducerInfer,
        HigherOrderReduce
    ),
    intrinsic!(Lista, "detrahe", 0, &[], OptionInner, collection RemoveLast),
    // List and text windows share a Slice op and an alternate-exit bounds contract. The row
    // must retain failability rather than silently returning a clamped window.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Lista,
            "sectio",
            2,
            &[IntrinsicParamKind::NumerusIndex, IntrinsicParamKind::NumerusIndex],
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
            Lista,
            "sectio",
            1,
            &[IntrinsicParamKind::NumerusIndex],
            SameAsReceiver,
            IntrinsicMirKind::ByteSliceView
        )
    },
    intrinsic!(Lista, "summa", 0, &[], NumericSum, collection Sum),
    // The 2026-11-25 ruling reports a negative or past-the-end count on `⇥`, not a
    // silent clamp; the row also serves byte lists, which share the Lista family.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Lista, "ultima", 1, &[IntrinsicParamKind::NumerusIndex], ArrayInner, collection TakeLast)
    },
    intrinsic!(Lista, "ultimus", 0, &[], OptionInner, collection Last),
    intrinsic!(Lista, "vacua", 0, &[], Bool, collection IsEmpty),
    // tabula
    intrinsic!(Tabula, "accipe", 1, &[IntrinsicParamKind::Key], OptionValue, collection Index),
    // A missing key is an alternate exit for this checked read, not the nullable result
    // carried by `accipe`, even though both rows classify as Index.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Tabula, "apud", 1, &[IntrinsicParamKind::Key], Value, collection Index)
    },
    intrinsic!(Tabula, "claves", 0, &[], ArrayKey, collection Keys),
    intrinsic!(Tabula, "dele", 1, &[IntrinsicParamKind::Key], Bool, collection Delete),
    intrinsic!(Tabula, "habet", 1, &[IntrinsicParamKind::Key], Bool, collection Contains),
    intrinsic!(Tabula, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(
        Tabula,
        "pone",
        2,
        &[IntrinsicParamKind::Key, IntrinsicParamKind::Value],
        Vacuum,
        collection Put
    ),
    intrinsic!(Tabula, "vacua", 0, &[], Bool, collection IsEmpty),
    intrinsic!(Tabula, "valores", 0, &[], ArrayValue, collection Values),
    // copia
    intrinsic!(Copia, "adde", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    intrinsic!(Copia, "immerge", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    intrinsic!(Copia, "dele", 1, &[IntrinsicParamKind::Inner], Bool, collection Delete),
    intrinsic!(Copia, "differentia", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Difference),
    intrinsic!(
        Copia,
        "filtrata",
        1,
        &[IntrinsicParamKind::Predicate],
        SetInner,
        HigherOrderFiltrata
    ),
    intrinsic!(Copia, "habet", 1, &[IntrinsicParamKind::Inner], Bool, collection Contains),
    intrinsic!(Copia, "intersectio", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Intersection),
    intrinsic!(Copia, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(
        Copia,
        "mappata",
        1,
        &[IntrinsicParamKind::Mapper],
        MapperSet,
        HigherOrderMap
    ),
    intrinsic!(Copia, "subseteq", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsSubset),
    intrinsic!(Copia, "supseteq", 1, &[IntrinsicParamKind::SetInner], Bool, collection IsSuperset),
    intrinsic!(Copia, "symmetrica", 1, &[IntrinsicParamKind::SetInner], SetInner, collection SymmetricDifference),
    intrinsic!(Copia, "unio", 1, &[IntrinsicParamKind::SetInner], SetInner, collection Union),
    intrinsic!(Copia, "vacua", 0, &[], Bool, collection IsEmpty),
    // littera — scalar classifications are ordinary bool-returning methods.
    intrinsic!(Littera, "digit", 0, &[], Bool, char_classification Digit),
    intrinsic!(Littera, "letter", 0, &[], Bool, char_classification Letter),
    intrinsic!(Littera, "space", 0, &[], Bool, char_classification Space),
    intrinsic!(Littera, "upper", 0, &[], Bool, char_classification Upper),
    intrinsic!(Littera, "lower", 0, &[], Bool, char_classification Lower),
    intrinsic!(Littera, "control", 0, &[], Bool, char_classification Control),
    intrinsic!(Littera, "ascii", 0, &[], Bool, char_classification Ascii),
    // ascii
    intrinsic!(Ascii, "cursor", 0, &[], CursorLittera, collection CordCursor),
    // textus
    intrinsic!(Textus, "accipe", 1, &[IntrinsicParamKind::NumerusIndex], OptionTextus, collection Index),
    // Text follows the same optional/checked read split as lists: a checked result is text,
    // while an out-of-range index uses the alternate exit.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Textus, "apud", 1, &[IntrinsicParamKind::NumerusIndex], Textus, collection Index)
    },
    intrinsic!(Textus, "continet", 1, &[IntrinsicParamKind::Textus], Bool, collection Contains),
    intrinsic!(Textus, "cursor", 0, &[], CursorLittera, collection CordCursor),
    intrinsic!(Textus, "divide", 1, &[IntrinsicParamKind::Textus], TextusArray, collection Split),
    intrinsic!(Textus, "finis", 1, &[IntrinsicParamKind::Textus], Bool, collection EndsWith),
    intrinsic!(Textus, "initium", 1, &[IntrinsicParamKind::Textus], Bool, collection StartsWith),
    intrinsic!(Textus, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(Textus, "maiuscula", 0, &[], Textus, collection Uppercase),
    intrinsic!(Textus, "minuscula", 0, &[], Textus, collection Lowercase),
    intrinsic!(Textus, "munita", 0, &[], Textus, collection TextEscape),
    intrinsic!(Textus, "muta", 2, &[IntrinsicParamKind::Textus, IntrinsicParamKind::Textus], Textus, collection Replace),
    intrinsic!(Textus, "recide", 0, &[], Textus, collection Trim),
    intrinsic!(
        Textus,
        "sectio",
        2,
        &[IntrinsicParamKind::NumerusIndex, IntrinsicParamKind::NumerusIndex],
        Textus,
        collection Slice
    ),
    intrinsic!(Textus, "vacua", 0, &[], Bool, collection IsEmpty),
    // queue (FIFO)
    intrinsic!(Queue, "appende", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    intrinsic!(Queue, "decapita", 0, &[], OptionInner, collection RemoveFirst),
    intrinsic!(Queue, "longitudo", 0, &[], Numerus, collection Length),
    // stack (LIFO)
    intrinsic!(Stack, "appende", 1, &[IntrinsicParamKind::Inner], Vacuum, collection Append),
    intrinsic!(Stack, "detrahe", 0, &[], OptionInner, collection RemoveLast),
    intrinsic!(Stack, "longitudo", 0, &[], Numerus, collection Length),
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
        Vacuum,
        CodegenOnly
    ),
    intrinsic!(
        Numeric,
        "alterna",
        1,
        &[IntrinsicParamKind::Inner],
        Vacuum,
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
    intrinsic!(Numeric, "complementa", 0, &[], Vacuum, CodegenOnly),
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
        Vacuum,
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
        Vacuum,
        CodegenOnly
    ),
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Numeric,
            "dextra",
            1,
            &[IntrinsicParamKind::Inner],
            Vacuum,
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
            Vacuum,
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
            Vacuum,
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
        Vacuum,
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
    intrinsic!(Numeric, "nega", 0, &[], Vacuum, CodegenOnly),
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
            Vacuum,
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
        Vacuum,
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
        Fractus,
        "approximata",
        2,
        &[IntrinsicParamKind::Inner, IntrinsicParamKind::Inner],
        Bool,
        collection Approximate
    ),
    // Rounding methods report NaN, ±∞, and out-of-i64-range inputs on `⇥ textus`,
    // while the glyph twins (`⌊x⌋`, `⌈x⌉`, `⌊x⌉`) keep trapping.
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Fractus, "floor", 0, &[], NumerusFromFractus, collection Floor)
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Fractus, "round", 0, &[], NumerusFromFractus, collection Round)
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Fractus, "ceiling", 0, &[], NumerusFromFractus, collection Ceiling)
    },
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(Fractus, "truncate", 0, &[], NumerusFromFractus, collection Truncate)
    },
    // Scalar float and lifted tensor math share function identities, but use distinct MIR
    // wrappers so a consumer can distinguish scalar evaluation from elementwise lifting.
    // Scalar absolute value already belongs to the shared Numeric family.
    intrinsic!(Fractus, "sqrt", 0, &[], SameAsReceiver, scalar_math Sqrt),
    intrinsic!(Fractus, "cbrt", 0, &[], SameAsReceiver, scalar_math Cbrt),
    intrinsic!(Fractus, "exp", 0, &[], SameAsReceiver, scalar_math Exp),
    intrinsic!(Fractus, "ln", 0, &[], SameAsReceiver, scalar_math Ln),
    intrinsic!(Fractus, "log10", 0, &[], SameAsReceiver, scalar_math Log10),
    intrinsic!(Fractus, "sin", 0, &[], SameAsReceiver, scalar_math Sin),
    intrinsic!(Fractus, "cos", 0, &[], SameAsReceiver, scalar_math Cos),
    intrinsic!(Fractus, "tan", 0, &[], SameAsReceiver, scalar_math Tan),
    intrinsic!(
        Fractus,
        "atan2",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        collection Atan2
    ),
    intrinsic!(
        Fractus,
        "hypot",
        1,
        &[IntrinsicParamKind::Inner],
        SameAsReceiver,
        collection Hypot
    ),
    intrinsic!(Fractus, "asin", 0, &[], SameAsReceiver, scalar_math Asin),
    intrinsic!(Fractus, "acos", 0, &[], SameAsReceiver, scalar_math Acos),
    intrinsic!(Fractus, "atan", 0, &[], SameAsReceiver, scalar_math Atan),
    intrinsic!(Fractus, "sinh", 0, &[], SameAsReceiver, scalar_math Sinh),
    intrinsic!(Fractus, "cosh", 0, &[], SameAsReceiver, scalar_math Cosh),
    intrinsic!(Fractus, "tanh", 0, &[], SameAsReceiver, scalar_math Tanh),
    intrinsic!(Fractus, "asinh", 0, &[], SameAsReceiver, scalar_math Asinh),
    intrinsic!(Fractus, "acosh", 0, &[], SameAsReceiver, scalar_math Acosh),
    intrinsic!(Fractus, "atanh", 0, &[], SameAsReceiver, scalar_math Atanh),
    intrinsic!(Fractus, "exp2", 0, &[], SameAsReceiver, scalar_math Exp2),
    intrinsic!(Fractus, "log2", 0, &[], SameAsReceiver, scalar_math Log2),
    intrinsic!(Fractus, "expm1", 0, &[], SameAsReceiver, scalar_math Expm1),
    intrinsic!(Fractus, "log1p", 0, &[], SameAsReceiver, scalar_math Log1p),
    intrinsic!(
        Fractus,
        "ldexp",
        1,
        &[IntrinsicParamKind::LdexpExponent],
        SameAsReceiver,
        collection Ldexp
    ),
    // The logistic activation composes existing scalar ops, like SiLU on tensors: its
    // special MIR expansion is why CodegenOnly is not a support verdict.
    intrinsic!(Fractus, "sigmoid", 0, &[], SameAsReceiver, CodegenOnly),
    // sparsa
    intrinsic!(Sparsa, "accipe", 1, &[IntrinsicParamKind::NumerusArray], Inner, collection SparseGet),
    intrinsic!(Sparsa, "densata", 0, &[], DenseFromSparsa, collection SparseDensify),
    intrinsic!(Sparsa, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(Sparsa, "shape", 0, &[], ArrayInner, collection TensorShape),
    intrinsic!(Sparsa, "count_nonzero", 0, &[], Numerus, collection SparseNonzeroCount),
    intrinsic!(
        Sparsa,
        "ponde",
        2,
        &[IntrinsicParamKind::NumerusArray, IntrinsicParamKind::Inner],
        Vacuum,
        collection SparseSet
    ),
    // tensor
    // Length counts elements, not axes or Euclidean magnitude; rank and norm therefore need
    // separate identities and operations despite all three having no value arguments.
    intrinsic!(Tensor, "longitudo", 0, &[], Numerus, collection Length),
    intrinsic!(Tensor, "rank", 0, &[], Numerus, collection TensorRank),
    intrinsic!(Tensor, "norm", 0, &[], Inner, collection TensorNorm),
    intrinsic!(Tensor, "shape", 0, &[], ArrayInner, collection TensorShape),
    intrinsic!(
        Tensor,
        "reshape",
        1,
        &[IntrinsicParamKind::NumerusArray],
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
            &[IntrinsicParamKind::NumerusArray],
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
    intrinsic!(Tensor, "mean", 0, &[], FractusFromElement, collection TensorMean),
    // Whole-tensor extrema use the same non-empty scalar result contract as tensor reductions;
    // the axis-call sugar below supplies a seed for empty output buckets.
    intrinsic!(Tensor, "maxima", 0, &[], Inner, collection TensorMax),
    intrinsic!(Tensor, "minima", 0, &[], Inner, collection TensorMin),
    // A store has no value result but can still fail. The same static index proof used by
    // checked reads controls whether a handler is required for this write.
    MethodIntrinsic {
        failable: true,
        range_checked_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "ponde",
            2,
            &[IntrinsicParamKind::NumerusArray, IntrinsicParamKind::Inner],
            Vacuum,
            collection TensorSet
        )
    },
    intrinsic!(Tensor, "reple", 1, &[IntrinsicParamKind::Inner], SameAsReceiver, collection TensorFill),
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "formata",
        generic: &[CatalogGenericParam::typus("T")],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::GenericTypus,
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
        retired_issue: None,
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
                IntrinsicParamKind::NumerusIndex,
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
        params: &[
            IntrinsicParamKind::NumerusIndex,
            IntrinsicParamKind::TensorPeer,
        ],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorRope),
        missing_generic_issue: Some("rope_dim_required"),
        excess_generic_issue: Some("rope_generic_arity"),
        value_arity_issue: Some("rope_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        retired_issue: None,
    },
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "rope_half",
        generic: &[CatalogGenericParam::magnitudo("dim")],
        valid_via_words: &[],
        arg_count: 2,
        params: &[
            IntrinsicParamKind::NumerusIndex,
            IntrinsicParamKind::TensorPeer,
        ],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::Collection(MirCollectionOp::TensorRopeHalf),
        missing_generic_issue: Some("rope_half_dim_required"),
        excess_generic_issue: Some("rope_half_generic_arity"),
        value_arity_issue: Some("rope_half_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        retired_issue: Some("rope_half_retired"),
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
    // Only cataloged built-in functions are lifted elementwise, not arbitrary user functions.
    // MirMathFunction owns their identities and float-only classification: absolute value
    // also permits integer elements, while the transcendental functions require floats.
    intrinsic!(Tensor, "abs", 0, &[], SameAsReceiver, math Abs),
    intrinsic!(Tensor, "sqrt", 0, &[], SameAsReceiver, math Sqrt),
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
        retired_issue: None,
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
        retired_issue: Some("softmax_causal_retired"),
    },
    intrinsic!(
        Tensor,
        "transpose",
        0,
        &[],
        SameAsReceiver,
        collection TensorTranspose
    ),
    MethodIntrinsic {
        axis_arg: Some(0),
        ..intrinsic!(
            Tensor,
            "layer_norm",
            2,
            &[IntrinsicParamKind::NumerusIndex, IntrinsicParamKind::Inner],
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
                IntrinsicParamKind::NumerusIndex,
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
                IntrinsicParamKind::NumerusIndex,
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
    MethodIntrinsic {
        failable: true,
        ..intrinsic!(
            Tensor,
            "sectio",
            2,
            &[IntrinsicParamKind::NumerusIndex, IntrinsicParamKind::NumerusIndex],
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
                IntrinsicParamKind::NumerusIndex,
                IntrinsicParamKind::NumerusIndex,
                IntrinsicParamKind::NumerusIndex,
            ],
            SameAsReceiver,
            collection TensorSlice
        )
    },
    intrinsic!(
        Tensor,
        "expande",
        1,
        &[IntrinsicParamKind::NumerusArray],
        SameAsReceiver,
        collection TensorExpand
    ),
    intrinsic!(
        Tensor,
        "disloco",
        1,
        &[IntrinsicParamKind::NumerusArray],
        SameAsReceiver,
        collection TensorShift
    ),
    MethodIntrinsic {
        receiver: IntrinsicReceiver::Tensor,
        faber_name: "limes",
        generic: &[CatalogGenericParam::typus("Policy")],
        valid_via_words: &[],
        arg_count: 0,
        params: &[],
        return_kind: IntrinsicReturnKind::SameAsReceiver,
        mir_kind: IntrinsicMirKind::TensorLimes,
        missing_generic_issue: Some("tensor_limes_policy_required"),
        excess_generic_issue: Some("tensor_limes_policy_arity"),
        value_arity_issue: Some("tensor_limes_value_arity"),
        failable: false,
        range_checked_arg: None,
        axis_arg: None,
        retired_issue: None,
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
    intrinsic!(Matrix, "inversa", 0, &[], OptionReceiver, CodegenOnly),
    // Rank-2 transpose: [R, C] → [C, R]. The return type is specialized in
    // typecheck (SameAsReceiver would keep the receiver shape).
    intrinsic!(Matrix, "transpose", 0, &[], SameAsReceiver, CodegenOnly),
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
    // Matrix length is rows times columns, not the number of rows or axes.
    intrinsic!(Matrix, "longitudo", 0, &[], Numerus, collection Length),
    // Matrix coordinate access reuses tensor operations. Optional `accipe` differs from the
    // checked `apud`/`ponde` contracts through its nullable result and absent alternate exit,
    // not through a different get operation.
    intrinsic!(
        Matrix,
        "accipe",
        1,
        &[IntrinsicParamKind::NumerusArray],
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
            &[IntrinsicParamKind::NumerusArray],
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
            &[IntrinsicParamKind::NumerusArray, IntrinsicParamKind::Inner],
            Vacuum,
            collection TensorSet
        )
    },
    // The cataloged unary scalar math functions lift over matrix cells cell by
    // cell: MIR lowering reads each cell, applies the scalar operation, and
    // assembles the result matrix. `MirMathFunction` owns float-only
    // classification, so `abs` also takes integer cells.
    intrinsic!(Matrix, "abs", 0, &[], SameAsReceiver, register_math Abs),
    intrinsic!(Matrix, "sqrt", 0, &[], SameAsReceiver, register_math Sqrt),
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
    // Vector length is its lane count; a Euclidean norm must not share that identity.
    intrinsic!(Vector, "longitudo", 0, &[], Numerus, CodegenOnly),
    intrinsic!(Vector, "norm", 0, &[], Inner, CodegenOnly),
    intrinsic!(Vector, "normalize", 0, &[], SameAsReceiver, CodegenOnly),
    intrinsic!(
        Vector,
        "swizzle",
        1,
        &[IntrinsicParamKind::Textus],
        SameAsReceiver,
        CodegenOnly
    ),
    intrinsic!(Vector, "crea", 0, &[], SameAsReceiver, CodegenOnly),
    // The cataloged unary scalar math functions lift over vector lanes lane by
    // lane: MIR expansion reads each lane, applies the scalar operation, and
    // assembles the result vector. `MirMathFunction` owns float-only classification.
    intrinsic!(Vector, "abs", 0, &[], SameAsReceiver, register_math Abs),
    intrinsic!(Vector, "sqrt", 0, &[], SameAsReceiver, register_math Sqrt),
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
    // intervallum
    intrinsic!(Intervallum, "clamp", 1, &[IntrinsicParamKind::ReceiverSelf], SameAsReceiver, collection IntervalClamp),
    intrinsic!(Intervallum, "continet", 1, &[IntrinsicParamKind::Inner], Bool, collection IntervalContains),
    intrinsic!(
        Intervallum,
        "inter",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        OptionReceiver,
        collection IntervalIntersect
    ),
    intrinsic!(
        Intervallum,
        "union",
        1,
        &[IntrinsicParamKind::ReceiverSelf],
        OptionReceiver,
        collection IntervalUnion
    ),
    intrinsic!(Intervallum, "longitudo", 0, &[], Numerus, collection IntervalLength),
    // regex
    // Matching a pattern produces a predicate, while finding retains a match object for
    // accessors. Keeping separate identities avoids discarding that result distinction.
    intrinsic!(Regex, "consentit", 1, &[IntrinsicParamKind::Textus], Bool, collection RegexMatches),
    intrinsic!(Regex, "inventa", 1, &[IntrinsicParamKind::Textus], OptionMatch, collection RegexFind),
    intrinsic!(Regex, "collecta", 1, &[IntrinsicParamKind::Textus], MatchArray, collection RegexFindAll),
    intrinsic!(Regex, "divide", 1, &[IntrinsicParamKind::Textus], TextusArray, collection RegexSplit),
    // Literal and callback replacement share one row; syntax-directed checking chooses the
    // second slot's form. Text escaping is a text method, not a regex replacement mode.
    intrinsic!(Regex, "muta", 2, &[IntrinsicParamKind::Textus, IntrinsicParamKind::TextusOrReplacer], Textus, collection RegexReplace),
    // match
    intrinsic!(Match, "inventum", 0, &[], Textus, collection MatchText),
    intrinsic!(Match, "principium", 0, &[], Numerus, collection MatchStart),
    intrinsic!(Match, "terminus", 0, &[], Numerus, collection MatchEnd),
    intrinsic!(Match, "coetus", 1, &[IntrinsicParamKind::NumerusIndex], OptionTextus, collection MatchGroup),
    intrinsic!(Match, "nominatus", 1, &[IntrinsicParamKind::Textus], OptionTextus, collection MatchNamed),
    // complex
    intrinsic!(Complex, "conj", 0, &[], SameAsReceiver, complex Conj),
    intrinsic!(Complex, "abs", 0, &[], Inner, complex Abs),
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
    GenericTypus,
    /// An inbound `tuus<T>` conversation view with the bound or inferred payload type.
    SermoTuus,
    /// An outbound `meus<T>` conversation view with the bound or inferred payload type.
    SermoMeus,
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
}

/// Direction of a conversation view, used to scope locale-projected method names.
///
/// This is a naming identity, not the nominal view type or its payload. Semantic analysis
/// keeps the corresponding type, route, and send/receive permissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SermoViewKind {
    /// Outbound/send view (`meus`), whose projected catalog method closes the view.
    Meus,
    /// Inbound/receive view (`tuus`), with receive, cursor, drain, and close method names.
    Tuus,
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
        view: SermoViewKind::Meus,
        faber_name: "fini",
    },
    SermoViewMethod {
        view: SermoViewKind::Tuus,
        faber_name: "accipe",
    },
    SermoViewMethod {
        view: SermoViewKind::Tuus,
        faber_name: "cursor",
    },
    SermoViewMethod {
        view: SermoViewKind::Tuus,
        faber_name: "exhauri",
    },
    SermoViewMethod {
        view: SermoViewKind::Tuus,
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
        return_kind: NamespaceReturnKind::SermoMeus,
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
        return_kind: NamespaceReturnKind::SermoTuus,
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
        return_kind: NamespaceReturnKind::GenericTypus,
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
        return_kind: NamespaceReturnKind::GenericTypus,
    },
];
