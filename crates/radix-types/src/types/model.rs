use super::*;

///
/// Type and compile-time index arguments remain distinct all the way through
/// the semantic arena. Unsupported consumers must reject `Size` explicitly
/// rather than manufacturing a `TypeId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppliedArg {
    /// A type argument (`lista<numerus>`).
    Type(TypeId),
    /// A compile-time size or shape argument (`tensor<T, [2, 3]>`).
    Size(IndexId),
    /// A compile-time policy argument (`via sum`, `via V`).
    Policy(GenericPolicyArg),
}

/// Semantic reference to a computational space domain inside [`Type::Point`].
///
/// Retains resolved declaration identities (`DefId`s), generic specializations,
/// binary domain algebra operands, and inline refinement source anchors without
/// expanding point combinations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceRef {
    /// Resolved named space declaration (`Patch` or `pkg.Patch`).
    Named(DefId),
    /// Postfix generic specialization (`Patch<size 8>`).
    Specialize {
        /// Base space reference being specialized.
        base: Box<SpaceRef>,
        /// Applied generic arguments in declaration order.
        args: Vec<AppliedArg>,
    },
    /// Postfix inline constraint refinement (`Patches { with edge <= 4 }`).
    Refine {
        /// Base space reference being refined.
        base: Box<SpaceRef>,
        /// Refinement block byte range `(start, end)` distinguishing distinct inline refinements.
        span: (u32, u32),
    },
    /// Total finite mappings from each admitted domain point to a codomain point.
    Mapping {
        /// Input space, ordered by its compact member ordinal.
        domain: Box<SpaceRef>,
        /// Output space.
        codomain: Box<SpaceRef>,
    },
    /// Binary set-algebra operation (`A × B`, `A ∩ B`, `A ∪ B`, `A ∖ B`).
    Binary {
        /// Left operand.
        left: Box<SpaceRef>,
        /// Binary space operator.
        op: radix_syntax::SpaceBinOp,
        /// Right operand.
        right: Box<SpaceRef>,
    },
    /// Directed relation domain with ordered endpoint identities.
    Relation {
        /// Left endpoint.
        left: Box<SpaceRef>,
        /// Right endpoint.
        right: Box<SpaceRef>,
    },
    /// Opaque source anchor for a value application. It is not domain-equality evidence.
    /// Scoped witness resolution and compatibility are deferred.
    Apply {
        /// Family being applied.
        base: Box<SpaceRef>,
        /// Source interval of the complete application.
        span: (u32, u32),
    },
    /// Opaque source anchor for a dependent sum or product binder
    /// (`∑ t ∈ Team { Roster(t) }`, `∏ t ∈ Team { Roster(t) }`).
    /// Typing, equivalence, and count lowering are deferred to #4425–#4427.
    Binder {
        /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
        op: radix_syntax::SpaceBinderOp,
        /// Base domain space reference.
        domain: Box<SpaceRef>,
        /// Fiber domain space reference.
        body: Box<SpaceRef>,
        /// Source interval of the complete binder expression.
        span: (u32, u32),
    },
}

impl SpaceRef {
    /// Whether this reference contains a dependent sum or product binder.
    #[must_use]
    pub fn has_binder(&self) -> bool {
        match self {
            Self::Binder { .. } => true,
            Self::Named(_) => false,
            Self::Specialize { base, .. }
            | Self::Refine { base, .. }
            | Self::Apply { base, .. } => base.has_binder(),
            Self::Mapping { domain, codomain } => domain.has_binder() || codomain.has_binder(),
            Self::Binary { left, right, .. } | Self::Relation { left, right } => {
                left.has_binder() || right.has_binder()
            }
        }
    }

    /// Whether this reference needs deferred family witness or binder resolution.
    #[must_use]
    pub fn has_application(&self) -> bool {
        match self {
            Self::Apply { .. } | Self::Binder { .. } => true,
            Self::Named(_) => false,
            Self::Specialize { base, .. } | Self::Refine { base, .. } => base.has_application(),
            Self::Mapping { domain, codomain } => {
                domain.has_application() || codomain.has_application()
            }
            Self::Binary { left, right, .. } | Self::Relation { left, right } => {
                left.has_application() || right.has_application()
            }
        }
    }
    /// Whether this reference mentions any `space` witness parameter in `witnesses`.
    #[must_use]
    pub fn contains_witness(&self, witnesses: &FxHashSet<DefId>) -> bool {
        if witnesses.is_empty() {
            return false;
        }
        match self {
            Self::Named(def_id) => witnesses.contains(def_id),
            Self::Specialize { base, .. }
            | Self::Refine { base, .. }
            | Self::Apply { base, .. } => base.contains_witness(witnesses),
            Self::Mapping {
                domain: left,
                codomain: right,
            }
            | Self::Binder {
                domain: left,
                body: right,
                ..
            }
            | Self::Binary { left, right, .. }
            | Self::Relation { left, right } => {
                left.contains_witness(witnesses) || right.contains_witness(witnesses)
            }
        }
    }

    /// Substitute `space` witness parameters (`DefId -> SpaceRef`), retaining the
    /// originating space reference structure. Does not touch `Type::Param` or
    /// `IndexId` slots; use [`TypeTable::substitute_space_ref_witnesses`] when
    /// nested `Specialize` type arguments must also be rewritten.
    #[must_use]
    pub fn substitute_witnesses(&self, witnesses: &FxHashMap<DefId, Self>) -> Self {
        if witnesses.is_empty() {
            return self.clone();
        }
        match self {
            Self::Named(def_id) => witnesses
                .get(def_id)
                .cloned()
                .unwrap_or_else(|| Self::Named(*def_id)),
            Self::Specialize { base, args } => Self::Specialize {
                base: Box::new(base.substitute_witnesses(witnesses)),
                args: args.clone(),
            },
            Self::Refine { base, span } => Self::Refine {
                base: Box::new(base.substitute_witnesses(witnesses)),
                span: *span,
            },
            Self::Apply { base, span } => Self::Apply {
                base: Box::new(base.substitute_witnesses(witnesses)),
                span: *span,
            },
            Self::Mapping { domain, codomain } => Self::Mapping {
                domain: Box::new(domain.substitute_witnesses(witnesses)),
                codomain: Box::new(codomain.substitute_witnesses(witnesses)),
            },
            Self::Binder {
                op,
                domain,
                body,
                span,
            } => Self::Binder {
                op: *op,
                domain: Box::new(domain.substitute_witnesses(witnesses)),
                body: Box::new(body.substitute_witnesses(witnesses)),
                span: *span,
            },
            Self::Binary { left, op, right } => Self::Binary {
                left: Box::new(left.substitute_witnesses(witnesses)),
                op: *op,
                right: Box::new(right.substitute_witnesses(witnesses)),
            },
            Self::Relation { left, right } => Self::Relation {
                left: Box::new(left.substitute_witnesses(witnesses)),
                right: Box::new(right.substitute_witnesses(witnesses)),
            },
        }
    }

    /// Check whether every `TypeId` and `IndexId` embedded in this space reference is in bounds.
    #[must_use]
    pub fn refs_in_bounds(&self, types_len: usize, indices_len: usize) -> bool {
        match self {
            Self::Named(_) => true,
            Self::Specialize { base, args } => {
                base.refs_in_bounds(types_len, indices_len)
                    && args.iter().all(|arg| match arg {
                        AppliedArg::Type(id) => (id.0 as usize) < types_len,
                        AppliedArg::Size(id) => (id.0 as usize) < indices_len,
                        AppliedArg::Policy(_) => true,
                    })
            }
            Self::Refine { base, .. } | Self::Apply { base, .. } => {
                base.refs_in_bounds(types_len, indices_len)
            }
            Self::Mapping {
                domain: left,
                codomain: right,
            }
            | Self::Binder {
                domain: left,
                body: right,
                ..
            }
            | Self::Binary { left, right, .. }
            | Self::Relation { left, right } => {
                left.refs_in_bounds(types_len, indices_len)
                    && right.refs_in_bounds(types_len, indices_len)
            }
        }
    }
}

/// Semantic type shapes understood by Radix after parsing.
///
/// Variants encode compiler meaning rather than one-to-one source spelling.
/// For example, collection names lower into structural collection variants,
/// and user-defined declarations are represented by `DefId` handles into the
/// resolver's symbol table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    /// A built-in scalar or special primitive; see the `Primitive` inventory.
    Primitive(Primitive),

    /// Compiler-owned type-only selector for `limes<Policy>()`.
    TensorEdgePolicy(BuiltinTensorEdgePolicy),

    /// `lista<T>` collection.
    Array(TypeId),

    /// `lista<T, magnitudo N>` bounded array. Distinct from unbounded [`Type::Array`].
    BoundedArray {
        element: TypeId,
        capacity: IndexId,
    },

    /// `lista<T, magnitudo lo‥hi>` / `lista<T, magnitudo lo…hi>` length range:
    /// the list's length stays inside `[min, max]` after every store. `max` is
    /// `None` for an unbounded top end (`lista<T, magnitudo 1…∞>`). `lista<T>` is the
    /// range `0…∞` and `lista<T, magnitudo N>` is `0…N`, so those two are interned as
    /// [`Type::Array`] and [`Type::BoundedArray`], never as this variant: it
    /// names only a range that is neither (see [`TypeTable::ranged_array`]).
    RangedArray {
        element: TypeId,
        min: u64,
        max: Option<u64>,
    },

    /// `queue<T>` FIFO collection.
    Queue(TypeId),

    /// `queue<T, N>` bounded FIFO collection. Distinct from [`Type::Queue`].
    BoundedQueue {
        element: TypeId,
        capacity: IndexId,
    },

    /// `stack<T>` LIFO collection.
    Stack(TypeId),

    /// `stack<T, N>` bounded LIFO collection. Distinct from [`Type::Stack`].
    BoundedStack {
        element: TypeId,
        capacity: IndexId,
    },

    /// `textus<N>` bounded Unicode buffer. Distinct from [`Primitive::Textus`].
    BoundedString {
        capacity: IndexId,
    },

    /// `ascii<N>` bounded ASCII buffer. Distinct from [`Primitive::Ascii`].
    BoundedAscii {
        capacity: IndexId,
    },

    /// `lista<b8, magnitudo N>` bounded byte buffer. Distinct from [`Primitive::Octeti`].
    BoundedBytes {
        capacity: IndexId,
    },

    /// `tabula<K, V>` collection.
    Map(TypeId, TypeId),

    /// `tabulae<K, V>` ledger: a map that keeps its entries in insertion order.
    Ledger(TypeId, TypeId),

    /// Structural record type used for compiler-synthesized contracts.
    Record(FxHashMap<LexSymbol, TypeId>),

    /// `copia<T>` collection.
    Set(TypeId),

    /// `promissum<T>` async result handle (infallible: alternate channel is numquam).
    Promise(TypeId),

    /// `promissum<T ⇥ E>` failable async result handle (two channels: success T, alternate E).
    PromiseFailable(TypeId, TypeId),

    /// `cursor<T>` synchronous iterator element stream.
    Cursor(TypeId),

    /// Async generator stream. Pulling yields a promised step with item and alternate channels.
    AsyncCursor(TypeId, TypeId),

    /// `tensor<T, Figura>` fixed-length container; element type unrestricted under indexed-types stance.
    Tensor(TypeId, IndexId),

    /// `vector<T, size N>` register-class numeric vector; width is a single dimension.
    Vector(TypeId, IndexId),

    /// `matrix<T, [R, C]>` register-class numeric matrix; shape is exactly two dimensions.
    Matrix(TypeId, IndexId),

    /// `sparsa<T, Figura>` sparse tensor; omitted coordinates equal zero; numeric-only in v1.
    Sparse(TypeId, IndexId),

    /// `atomic<T>` storage cell; V1 permits `i32` and `u32` elements only.
    Atomic(TypeId),

    /// `intervallum<T, S>` numeric interval (bounds share `T`).
    ///
    /// The second field is the compile-time integer step; the one-argument
    /// spelling `intervallum<T>` is step `Literal(1)`.
    Range(TypeId, IndexId),

    /// Sized `numerus<W>` or `fractus<W>` primitive.
    SizedNumeric(Primitive, NumericWidth),

    /// Raw bits `b8`..`b512` / `bits[W]` / `w1`..`w32` / `words[N]`: not a number, no widening to or
    /// from any numeric type or other width. Equal only to the same width.
    Bits(BitsWidth),

    /// 4 KiB page-aligned buffer family (`paginae[N]`, `p1`..`p32`).
    /// Buffer-class (aliasing container / bounded buffer), backed by `N` 4 KiB pages
    /// (`32 * N` `w32` blocks / `1024 * N` `b32` words / `4096 * N` bytes).
    Pages {
        count: IndexId,
    },

    /// Fixed-width unsigned modular word. The first supported width is `u32`.
    ModularWord(NumericWidth),

    /// Fixed-width saturating integer (`saturatus<W>`, en `saturating<W>`):
    /// arithmetic clamps at both ends of `W`. Signed or unsigned.
    SaturatingWord(NumericWidth),

    /// Ranged integer cell (`trapping|wrapping|saturating<W, lo‥hi>`): the
    /// width stays the representation, and the range is a refinement a store
    /// applies inside it. Both ends are finite and inclusive
    /// here (`lo…hi`; the half-open `lo‥hi` is stored as `lo…hi-1`), and the
    /// range is strictly inside the width: a range that is the whole width
    /// interns as the plain form (`u8`, `wrapping<u8>`, `saturating<u8>`), so
    /// each existing spelling is the one explicit ranged form it abbreviates.
    /// Constructible only through [`TypeTable::ranged_int`].
    RangedInt {
        policy: IntPolicy,
        width: NumericWidth,
        #[serde(with = "wide_bound")]
        lo: i128,
        #[serde(with = "wide_bound")]
        hi: i128,
    },

    /// Ranged integer cell whose ends name size witnesses instead of literal
    /// bounds (`trapping<i32, 0 ‥ A>`). The width stays the representation and
    /// the range is a refinement a store applies inside it. Ends are natural
    /// index terms and inclusive: the half-open `lo‥hi` is stored with `hi`
    /// as `Affine { base: hi, offset: -1 }`. A range whose ends both resolve
    /// to literals is the concrete [`Type::RangedInt`] instead. Constructible
    /// only through [`TypeTable::witness_ranged_int`].
    WitnessRangedInt {
        policy: IntPolicy,
        width: NumericWidth,
        lo: IndexId,
        hi: IndexId,
    },

    /// Policy-carrying float cell (`trapping<W>` or `saturating<W>` with `W`
    /// a float width). One variant for both policies: the policy is data. The
    /// width is always a float width. Constructible
    /// only through the type table.
    PolicyFloat(FloatPolicy, NumericWidth),

    /// Ranged float cell; bounds are rounded `f64` bit patterns with negative zero normalized.
    RangedFloat {
        policy: FloatPolicy,
        width: NumericWidth,
        lo: u64,
        hi: u64,
        hi_inclusive: bool,
    },

    /// Sized `instans<N>` primitive (`ms`, `us`, `ns`).
    SizedInstant(InstansPrecision),

    /// Optional value type written as `T ∪ nihil` in Faber type positions.
    Option(TypeId),

    /// An access-discipline wrapper: a `ref`/`mut`/`own`/`copy` fact around
    /// the inner type. Built by [`TypeTable::reference`] and
    /// [`TypeTable::access_marker`]; read back with
    /// [`TypeTable::peel_access_marker`].
    Ref(SemanticMutability, TypeId),

    /// A nominal `genus` declaration, by definition identity. Fields and
    /// methods stay with the declaration; this type carries identity only.
    Struct(DefId),

    /// A nominal `discretio` (enumerated) declaration, by definition
    /// identity. Variant constructors resolve to their parent through
    /// [`TypeTable::variant_parent`].
    Enum(DefId),

    /// An `implendum` contract declaration, by definition identity.
    Interface(DefId),

    /// Resolved `typus` alias: the declaration identity plus the resolved
    /// target. Equality peels aliases, so the alias is `equals`-equal to its
    /// target while keeping a distinct arena entry.
    Alias(DefId, TypeId),

    /// A callable's contract: parameters, return, optional alternate channel,
    /// and async/generator posture.
    Func(FuncSig),

    /// A declared generic parameter that has not been substituted, named by
    /// its declaration symbol.
    Param(LexSymbol),

    /// A generic applied to checked arguments: the base type plus one
    /// [`AppliedArg`] row per declared parameter, in declaration order.
    Applied(TypeId, Vec<AppliedArg>),

    /// A monomorphic inference hole (a `_` in type position), identified by
    /// its inference variable rather than any guessed shape.
    Infer(InferVar),

    /// Union-shaped inference hole written as a standalone `∪` in type
    /// position. Distinct from `Infer` (monomorphic hole) and `Union`
    /// (explicit member list): solving accumulates member types into the
    /// variable instead of binding one inhabitant.
    InferUnion(InferVar),

    /// Family-preserving marker hole: `modulus<_>`, `saturatus<_>`,
    /// `instans<_>`. The family is identity; only the marker is inferred.
    /// Distinct from [`Type::Infer`] so an unsolved hole cannot reach a
    /// width-position match.
    MarkerHole {
        family: MarkerFamily,
        var: InferVar,
    },

    // An explicit union of member types (`T ∪ U`). Members are unordered for
    // equality; interning sorts them by id ordinal so one member set shares
    // one arena entry. Plain comment rather than `///`: with a doc comment on
    // every variant, rustfmt switches this enum's layout and collapses the
    // multi-line struct variants above into one line each — a code reflow
    // this file avoids on purpose.
    Union(Vec<TypeId>),

    /// Nominal intersection: `Readable ∩ Seekable`. Members are canonicalized
    /// identically to [`Type::Union`] (sorted by `TypeId` ordinal,
    /// deduplicated, single-member degenerate collapsed at lowering). Operands
    /// are nominal-only (interfaces/structs); primitive meets are rejected at
    /// lowering, not modeled here.
    Intersection(Vec<TypeId>),

    /// Ordered positional aggregate (`iuncta`); element order is significant,
    /// unlike record fields.
    Tuple(Vec<TypeId>),

    /// Recovery sentinel substituted after an earlier type error so one
    /// mistake does not cascade; equal only to itself and assignable nowhere.
    Error,

    /// Parameterized binary float `float[S, E, M]` whose sign, exponent, or mantissa
    /// extent is a symbolic `size` term (generic `<size E, size M>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_float`].
    SymbolicFloat {
        sign: IndexId,
        exp: IndexId,
        mant: IndexId,
    },

    /// First-class complex value type `complex<T>` (`la`: `complexus<T>`), where `T`
    /// is a bare signed IEEE binary float (`f16`, `bf16`, `f32`, `f64`, or `float[E, M]`
    /// with `S = 1, M >= 1`), or a generic/symbolic float parameter before specialization.
    Complex(TypeId),

    /// Parameterized signed integer `signed[W]` (`la`: `signatus[W]`) whose width
    /// extent is a symbolic `size` term (generic `<size W>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_signed`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicSigned {
        width: IndexId,
    },

    /// Parameterized unsigned integer `unsigned[W]` (`la`: `insignatus[W]`) whose width
    /// extent is a symbolic `size` term (generic `<size W>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_unsigned`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicUnsigned {
        width: IndexId,
    },

    /// Parameterized raw bits `bits[W]` whose width extent is a symbolic `size` term
    /// (generic `<size W>` or arithmetic like `bits[S + E + M]`). Concrete literal
    /// extents in `1..=64` canonicalize to [`Type::Bits`] via [`TypeTable::symbolic_bits`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicBits {
        width: IndexId,
    },

    /// Parameterized fixed-point decimal `decimal[W, S]` (`la`: `decimalis[W, S]`) whose width
    /// or scale extent is a symbolic `size` term (generic `<size W, size S>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_decimal`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicDecimal {
        width: IndexId,
        scale: IndexId,
    },
    /// `heap<T>`, `heap<T, size N>`, `heap<T, via asc|desc>` priority queue.
    /// The ascending unbounded form is the family default, so a bare `heap<T>`
    /// and `heap<T, via asc>` share one identity. A descending or bounded form
    /// is a distinct type.
    Heap {
        element: TypeId,
        capacity: Option<IndexId>,
        direction: HeapDirection,
    },
    /// Host rational identity. Appended to preserve postcard discriminants of preceding variants.
    Rational,
    /// Computational space declaration (`spatium`), by definition identity.
    Space(DefId),
    /// Typed point in a computational space (`punctum<S>` / `point<S>`).
    Point(SpaceRef),
    /// A scalar field whose domain and layout are part of its identity.
    Field {
        /// Domain receiving keys.
        domain: SpaceRef,
        /// Scalar element type.
        element: TypeId,
        /// Static backing layout.
        layout: radix_syntax::FieldLayout,
    },
}

impl Hash for Type {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Primitive(p) => p.hash(state),
            Self::TensorEdgePolicy(policy) => policy.hash(state),
            Self::Array(t)
            | Self::Set(t)
            | Self::Promise(t)
            | Self::Cursor(t)
            | Self::Atomic(t)
            | Self::Option(t) => t.hash(state),
            Self::Range(t, step) => {
                t.hash(state);
                step.hash(state);
            }
            Self::PromiseFailable(t, e) | Self::AsyncCursor(t, e) => {
                t.hash(state);
                e.hash(state);
            }
            Self::Map(k, v) | Self::Ledger(k, v) => {
                k.hash(state);
                v.hash(state);
            }
            Self::Record(fields) => {
                // FxHashMap has no Hash; hash fields in sorted key order.
                let mut items: Vec<(LexSymbol, TypeId)> =
                    fields.iter().map(|(&k, &v)| (k, v)).collect();
                items.sort_unstable_by_key(|(k, _)| k.0);
                items.len().hash(state);
                for (k, v) in items {
                    k.hash(state);
                    v.hash(state);
                }
            }
            Self::Tensor(e, s) | Self::Vector(e, s) | Self::Matrix(e, s) | Self::Sparse(e, s) => {
                e.hash(state);
                s.hash(state);
            }
            Self::BoundedArray { element, capacity }
            | Self::BoundedQueue { element, capacity }
            | Self::BoundedStack { element, capacity } => {
                element.hash(state);
                capacity.hash(state);
            }
            Self::Heap {
                element,
                capacity,
                direction,
            } => {
                element.hash(state);
                capacity.hash(state);
                direction.hash(state);
            }
            Self::RangedArray { element, min, max } => {
                element.hash(state);
                min.hash(state);
                max.hash(state);
            }
            Self::Queue(element) | Self::Stack(element) => element.hash(state),
            Self::BoundedString { capacity }
            | Self::BoundedAscii { capacity }
            | Self::BoundedBytes { capacity } => capacity.hash(state),
            Self::SizedNumeric(p, w) => {
                p.hash(state);
                w.hash(state);
            }
            Self::Bits(w) => w.hash(state),
            Self::Pages { count } => count.hash(state),
            Self::ModularWord(w) | Self::SaturatingWord(w) => w.hash(state),
            Self::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
            }
            Self::WitnessRangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
            }
            Self::PolicyFloat(policy, w) => {
                policy.hash(state);
                w.hash(state);
            }
            Self::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
                hi_inclusive.hash(state);
            }
            Self::SizedInstant(p) => p.hash(state),
            Self::Ref(m, t) => {
                m.hash(state);
                t.hash(state);
            }
            Self::Struct(d) | Self::Enum(d) | Self::Interface(d) => d.hash(state),
            Self::Alias(d, t) => {
                d.hash(state);
                t.hash(state);
            }
            Self::Func(sig) => sig.hash(state),
            Self::Param(name) => name.hash(state),
            Self::Applied(base, args) => {
                base.hash(state);
                args.hash(state);
            }
            Self::Infer(v) | Self::InferUnion(v) => v.hash(state),
            Self::MarkerHole { family, var } => {
                family.hash(state);
                var.hash(state);
            }
            Self::Union(members) | Self::Tuple(members) | Self::Intersection(members) => {
                members.hash(state);
            }
            Self::SymbolicFloat { sign, exp, mant } => {
                sign.hash(state);
                exp.hash(state);
                mant.hash(state);
            }
            Self::SymbolicSigned { width }
            | Self::SymbolicUnsigned { width }
            | Self::SymbolicBits { width } => width.hash(state),
            Self::SymbolicDecimal { width, scale } => {
                width.hash(state);
                scale.hash(state);
            }
            Self::Complex(component) => component.hash(state),
            Self::Space(def_id) => def_id.hash(state),
            Self::Point(space) => space.hash(state),
            Self::Field {
                domain,
                element,
                layout,
            } => {
                domain.hash(state);
                element.hash(state);
                layout.hash(state);
            }
            Self::Error | Self::Rational => {}
        }
    }
}
/// Wire form of a ranged-integer end. The ends are `i128` in memory (a `u64`
/// width reaches `2^64 - 1`, past `i64`), but the msgpack envelope has no
/// 128-bit integer, so an end travels as its two 64-bit halves: the signed
/// high word, then the unsigned low word.
mod wide_bound {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(value: &i128, serializer: S) -> Result<S::Ok, S::Error> {
        let high = i64::try_from(*value >> 64).unwrap_or_default();
        let low = u64::try_from(*value & i128::from(u64::MAX)).unwrap_or_default();
        (high, low).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<i128, D::Error> {
        let (high, low) = <(i64, u64)>::deserialize(deserializer)?;
        Ok((i128::from(high) << 64) | i128::from(low))
    }
}
