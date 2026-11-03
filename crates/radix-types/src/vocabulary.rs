//! Language-surface vocabulary shared by the analysis and MIR layers.
//!
//! This module owns the names and categories of the compiler's public
//! operation surface: kernel builtin spellings, the two kernel lowering
//! forms, built-in collection and atomic operation categories, the lifted
//! math functions, pre-emission lowerability verdicts, and kernel module
//! identity. It is vocabulary in the strict sense — plain data and spelling
//! tables, nothing more. What deliberately lives elsewhere: the MIR nodes
//! that carry these categories and their validation (`radix-mir`), the
//! method catalog that decides which Faber method lowers to which category
//! (`radix-intrinsics`), and the capability classifiers that produce
//! `Lowerability` verdicts (`radix-mir-runner`, `radix-mir-clif`).
//!
//! The vocabulary lives here, below the MIR crate, so semantic analysis,
//! the intrinsic catalog, and MIR-free codegen routes can name these
//! categories without importing `radix-mir`; `radix-mir` re-exports the
//! same enums at its root for its own consumers.
//!
//! Invariants: every `spelling`/`name`/`latin_name` string is source
//! surface — renaming one changes what programs mean. The `ALL` and
//! `SCALAR` lists must stay exhaustive: they drive builtin registration and
//! name lookup, and a missing row makes a spelling unnameable. The
//! `Serialize`/`Deserialize` derives are wire format: these categories are
//! embedded in serialized MIR images, so a new variant is a format
//! addition that producers and consumers of those images must agree on.
//!
//! Failure policy and effects: nothing here reads files, launches tools,
//! diagnoses, or mutates shared state. The name lookups return `None` for
//! an unknown spelling; every other item is infallible and total.

use serde::{Deserialize, Serialize};

/// Kernel entry-point inputs the device ABI recognises by source name.
///
/// Two compiler surfaces share these spellings. The device kernel ABI reads
/// a parameter named after a spelling as a builtin input instead of a
/// buffer binding: the ABI contract resolves the parameter's name through
/// [`MirKernelBuiltin::from_spelling`]. Analysis setup additionally
/// registers each spelling as a zero-argument call symbol, so MIR lowering
/// recognizes a builtin call by definition identity rather than by name.
///
/// Neither surface is a user value: a thread-id builtin is the compiler's
/// raw lane id, kernel legality reports both a builtin-named parameter and
/// a direct call as such, and the parallel source pattern is a `filum`
/// loop. The strings are an interface: renaming one changes the source
/// surface.
///
/// Value types: the per-axis spellings denote scalar `numerus<u32>` lanes;
/// the three `*_id` spellings denote `numerus<u32>` vectors of
/// [`MirKernelBuiltin::VECTOR_WIDTH`] lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelBuiltin {
    /// `global_invocation_x`: the invocation's X coordinate in the launch grid.
    GlobalInvocationX,
    /// `global_invocation_y`: the invocation's Y coordinate in the launch grid.
    GlobalInvocationY,
    /// `global_invocation_z`: the invocation's Z coordinate in the launch grid.
    GlobalInvocationZ,
    /// `global_invocation_id`: the invocation's grid coordinates as one vector.
    GlobalInvocationId,
    /// `workgroup_id_x`: the invocation's workgroup X coordinate in the grid.
    WorkgroupIdX,
    /// `workgroup_id_y`: the invocation's workgroup Y coordinate in the grid.
    WorkgroupIdY,
    /// `workgroup_id_z`: the invocation's workgroup Z coordinate in the grid.
    WorkgroupIdZ,
    /// `workgroup_id`: the invocation's workgroup coordinates as one vector.
    WorkgroupId,
    /// `local_invocation_id_x`: the invocation's X coordinate within its workgroup.
    LocalInvocationIdX,
    /// `local_invocation_id_y`: the invocation's Y coordinate within its workgroup.
    LocalInvocationIdY,
    /// `local_invocation_id_z`: the invocation's Z coordinate within its workgroup.
    LocalInvocationIdZ,
    /// `local_invocation_id`: the invocation's coordinates within its workgroup,
    /// as one vector.
    LocalInvocationId,
    /// `workgroup_size_x`: the X extent of one workgroup in the launch.
    WorkgroupSizeX,
    /// `workgroup_size_y`: the Y extent of one workgroup in the launch.
    WorkgroupSizeY,
    /// `workgroup_size_z`: the Z extent of one workgroup in the launch.
    WorkgroupSizeZ,
}

/// How `@ kernel` (and nucleum fragment) functions lower.
///
/// `Device` is the form the device translators consume: device views for
/// tensors, device-checked arithmetic, `⇇` as the output-buffer store,
/// kernel-to-kernel calls composed (inlined) into their callers, and the
/// `filum` reduction recipe. `Host` lowers every kernel exactly as an
/// ordinary function: tensor brackets are `TensorGet`/`TensorSet`, integer
/// and vector-lane stores keep the host store checks, `⇇` keeps its
/// storage-preserving host copy, a call to a helper kernel stays a plain
/// call, and a `thread` reduction is the sequential fold. The CPU route
/// (`faber run --device cpu`) selects `Host`; the selection is a property of
/// the route, never of a source name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KernelLowering {
    /// Device-translatable form (the default, and the form a device route
    /// selects).
    #[default]
    Device,
    /// Ordinary host-function form, run by the MIR runner on the CPU. The
    /// module route layer turns it on with the host-kernels driver
    /// configuration; lane-form device lowering never runs under it.
    Host,
}

impl MirKernelBuiltin {
    /// Width of vector-valued builtins (`global_invocation_id`,
    /// `workgroup_id`, `local_invocation_id`).
    ///
    /// The semantic layer grants vector builtin calls this same width by
    /// reading this constant, so the type analysis grants and the MIR side
    /// assumes cannot drift apart.
    pub const VECTOR_WIDTH: u8 = 3;

    /// Every builtin in catalog order. Drives analysis-time registration of
    /// the builtin spellings and exhaustive iteration over them; keep in
    /// sync with the enum, because a variant missing here is unnameable.
    pub const ALL: [Self; 15] = [
        Self::GlobalInvocationX,
        Self::GlobalInvocationY,
        Self::GlobalInvocationZ,
        Self::GlobalInvocationId,
        Self::WorkgroupIdX,
        Self::WorkgroupIdY,
        Self::WorkgroupIdZ,
        Self::WorkgroupId,
        Self::LocalInvocationIdX,
        Self::LocalInvocationIdY,
        Self::LocalInvocationIdZ,
        Self::LocalInvocationId,
        Self::WorkgroupSizeX,
        Self::WorkgroupSizeY,
        Self::WorkgroupSizeZ,
    ];

    /// The builtin a source spelling names, or `None` when the string is not
    /// a builtin spelling. Exact, case-sensitive comparison with no
    /// normalization. Kernel legality uses it to flag builtin-named
    /// parameters, and the kernel ABI contract uses it to resolve a
    /// parameter's builtin identity.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|builtin| builtin.spelling() == spelling)
    }

    /// The source spelling matched by [`Self::from_spelling`]. Stable
    /// interface: renaming a spelling changes the source surface.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::GlobalInvocationX => "global_invocation_x",
            Self::GlobalInvocationY => "global_invocation_y",
            Self::GlobalInvocationZ => "global_invocation_z",
            Self::GlobalInvocationId => "global_invocation_id",
            Self::WorkgroupIdX => "workgroup_id_x",
            Self::WorkgroupIdY => "workgroup_id_y",
            Self::WorkgroupIdZ => "workgroup_id_z",
            Self::WorkgroupId => "workgroup_id",
            Self::LocalInvocationIdX => "local_invocation_id_x",
            Self::LocalInvocationIdY => "local_invocation_id_y",
            Self::LocalInvocationIdZ => "local_invocation_id_z",
            Self::LocalInvocationId => "local_invocation_id",
            Self::WorkgroupSizeX => "workgroup_size_x",
            Self::WorkgroupSizeY => "workgroup_size_y",
            Self::WorkgroupSizeZ => "workgroup_size_z",
        }
    }

    /// Whether the builtin's value is a width-[`Self::VECTOR_WIDTH`] vector.
    #[must_use]
    pub fn returns_vector(self) -> bool {
        matches!(
            self,
            Self::GlobalInvocationId | Self::LocalInvocationId | Self::WorkgroupId
        )
    }

    /// The axis of a per-axis builtin. The vector forms carry no single axis
    /// and report [`MirKernelAxis::X`]; consult [`Self::returns_vector`]
    /// before attributing meaning to the axis of a vector form. The device
    /// ABI's builtin-input reflection carries the result to say which axis
    /// coordinate a parameter supplies.
    #[must_use]
    pub fn axis(self) -> MirKernelAxis {
        match self {
            Self::GlobalInvocationX
            | Self::WorkgroupIdX
            | Self::LocalInvocationIdX
            | Self::WorkgroupSizeX => MirKernelAxis::X,
            Self::GlobalInvocationY
            | Self::WorkgroupIdY
            | Self::LocalInvocationIdY
            | Self::WorkgroupSizeY => MirKernelAxis::Y,
            Self::GlobalInvocationZ
            | Self::WorkgroupIdZ
            | Self::LocalInvocationIdZ
            | Self::WorkgroupSizeZ => MirKernelAxis::Z,
            Self::GlobalInvocationId | Self::WorkgroupId | Self::LocalInvocationId => {
                MirKernelAxis::X
            }
        }
    }
}

/// Axis label of a per-axis kernel builtin (`global_invocation_x`, …).
///
/// Produced by [`MirKernelBuiltin::axis`] and carried by the device ABI's
/// builtin-input reflection so an emitter knows which axis coordinate a
/// builtin parameter supplies without re-parsing its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelAxis {
    /// The first axis.
    X,
    /// The second axis.
    Y,
    /// The third axis.
    Z,
}

impl MirKernelAxis {
    /// The lowercase axis letter (`"x"`, `"y"`, `"z"`).
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
}

/// Compiler-owned atomic cell operation category.
///
/// The four operations on an `atomic<T>` cell (v1 admits `i32`/`u32`
/// elements): the cell is not interchangeable with its element type, and
/// every access goes through these receiver methods. The category travels
/// as the payload of `MirIntrinsic::Atomic` in a `MirRuntimeCall` (both in
/// `radix-mir`), with the cell as the leading operand; MIR validation fixes
/// each arity and result type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirAtomicOp {
    /// Read the cell's current value (`load`); no value argument.
    Load,
    /// Replace the cell's value (`store`); no result value.
    Store,
    /// Store the argument and yield the value it replaced (`exchange`).
    Exchange,
    /// Store the replacement only if the cell still holds the expected value
    /// (`compare_exchange`); operands `[cell, expected, replacement]`, and
    /// the `bivalens` result says whether the swap happened.
    CompareExchange,
}

impl MirAtomicOp {
    /// Stable lowercase name used in runner errors and intrinsic rows.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Store => "store",
            Self::Exchange => "exchange",
            Self::CompareExchange => "compare_exchange",
        }
    }
}

/// Built-in collection operation category.
///
/// One variant per compiler-owned runtime operation over the built-in
/// carriers: `lista`/`copia`/`tabula` collections and queues/stacks,
/// `textus` text, dense and sparse tensors, `intervallum`, regexes and
/// their matches, and the scalar/tensor math lifts. A category travels as
/// the payload of `MirIntrinsic::Collection` inside a `MirRuntimeCall`
/// (both in `radix-mir`). Operands are `[receiver, arguments…]` unless a
/// variant says otherwise, with trailing constant operands where noted.
/// Arity, operand types, and result types are enforced by MIR validation,
/// not here.
///
/// Producers: method-call lowering resolves a Faber method through the
/// `radix-intrinsics` catalog and maps it to a category, and operator
/// lowering builds the elementwise `Array*` forms directly. Consumers: the
/// MIR runner interprets every category; device translators and code
/// generators implement their subset and refuse the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirCollectionOp {
    /// Elementwise numeric arithmetic for array-backed collections. Dynamic
    /// live-window pairs are length-checked by the runner; scalar peers
    /// broadcast on either side. Queue/stack result kind follows the MIR type.
    ArrayAdd,
    /// Elementwise `-`; the family contract is on [`Self::ArrayAdd`].
    ArraySub,
    /// Elementwise `*`; the family contract is on [`Self::ArrayAdd`].
    ArrayMul,
    /// Elementwise `/`; the family contract is on [`Self::ArrayAdd`].
    ArrayDiv,
    /// Elementwise `%` over a `lista`: the scalar remainder per element.
    ArrayMod,
    /// Elementwise `÷` over a `lista`: integers convert to the result float
    /// first; the result element type is that float.
    ArrayTrueDiv,
    /// Elementwise unary `-` over a `lista`: one operand.
    ArrayNeg,
    /// Elementwise ordering over a numeric `lista` (`≺ ≻ ≤ ≥`): two operands,
    /// a list pair or a list and a scalar in either order; the result is a
    /// `lista<bivalens>` of the live length.
    ArrayLt,
    /// Elementwise `≻`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayGt,
    /// Elementwise `≤`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayLtEq,
    /// Elementwise `≥`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayGtEq,
    /// Elementwise value equality over a numeric `lista` (`≅ ≇`): the same
    /// pairing and result as the orderings.
    ArrayValueEq,
    /// Elementwise `≇`; the contract is on [`Self::ArrayValueEq`].
    ArrayValueNotEq,
    /// Elementwise `et` / `aut` over a `lista<bivalens>`: two operands, a
    /// list pair or a list and a scalar bool in either order; both sides are
    /// always evaluated.
    ArrayAnd,
    /// Elementwise `aut`; both sides are always evaluated, as with
    /// [`Self::ArrayAnd`].
    ArrayOr,
    /// Elementwise `non` over a `lista<bivalens>`: one operand.
    ArrayNot,
    /// Push one element onto the receiver's grow end (`appende`/`immerge`):
    /// a mutable `lista`, a queue's back, or a stack's top. Bounded
    /// receivers check their live-length limit before mutating. No result
    /// value.
    Append,
    /// Functional append (`addita`): a new `lista` carrying the receiver's
    /// elements plus one more; the receiver is unchanged.
    AppendImmutable,
    /// Insert or overwrite one key→value row of a `tabula` (`pone`);
    /// operands `[map, key, value]`, no result value.
    Put,
    /// Remove a `tabula` key or a `copia` element (`dele`); the `bivalens`
    /// result says whether a row was removed — an absent key or element is
    /// not an error.
    Delete,
    /// Positional read (`accipe`, `apud`) over a `lista`, `tabula`, or
    /// `textus`: operands `[receiver, index]`. `accipe` yields the element
    /// as an option (`nihil` when absent); `apud` yields the element
    /// directly and reports an out-of-range read through its own failure
    /// channel instead of nullable absence.
    Index,
    /// Whether the receiver has no elements (`vacua`).
    IsEmpty,
    /// Element count of any collection (`longitudo`), including the logical
    /// element count of a tensor or matrix; the result is `numerus`.
    /// Distinct from [`Self::TensorRank`], the axis count.
    Length,
    /// Membership test (`continet`/`habet`): whether the argument equals an
    /// element of a `lista` or `copia`, is a key of a `tabula`, or occurs in
    /// a `textus`.
    Contains,
    /// First element of a `lista` or `textus` (`primus`), as an option;
    /// `nihil` when empty.
    First,
    /// Last element of a `lista` or `textus` (`ultimus`), as an option;
    /// `nihil` when empty.
    Last,
    /// Remove and return the first element (`decapita`): a `lista`'s head or
    /// a queue's front, as an option. Bounded receivers check their
    /// live-length limit before mutating.
    RemoveFirst,
    /// Remove and return the last element (`detrahe`): a `lista`'s tail or a
    /// stack's top, as an option.
    RemoveLast,
    /// Reversed copy (`inversa`): a new `lista` with the receiver's elements
    /// in the opposite order; the receiver is unchanged.
    Reverse,
    /// Reverse the receiver in place (`inverte`); no result value.
    ReverseInPlace,
    /// Sorted copy (`ordinata`): a new `lista` with the receiver's elements
    /// in the value ordering's ascending order; the receiver is unchanged.
    Sort,
    /// Stable sort of a `lista` by a parallel `lista` of keys
    /// (`ordina(key)`): args `[receiver, keys]`, same length; keys are
    /// numbers or `textus`. Returns the reordered receiver elements.
    SortByKeys,
    /// Three-way compare through the ordering contract: args `[a, b]` of one
    /// conforming built-in or tuple type; returns `numerus` negative, zero,
    /// or positive. `fractus` uses IEEE 754 totalOrder, `textus` code-point
    /// order, tuples lexicographic order.
    Compare,
    /// Set union of two `copia` receivers (`unio`).
    Union,
    /// Set intersection of two `copia` receivers (`intersectio`).
    Intersection,
    /// Set difference of two `copia` receivers (`differentia`): the
    /// receiver's elements absent from the argument.
    Difference,
    /// Symmetric set difference of two `copia` receivers (`symmetrica`):
    /// the elements of exactly one side.
    SymmetricDifference,
    /// Whether the receiver is a subset of the argument `copia`
    /// (`subcopia`).
    IsSubset,
    /// Whether the receiver is a superset of the argument `copia`
    /// (`supercopia`).
    IsSuperset,
    /// Clamped sub-range copy (`sectio`) of a `lista` or `textus`: operands
    /// `[receiver, start, end]`, both bounds clamped to the receiver's
    /// length (`start` to `end`, `end` to the length).
    Slice,
    /// First `n` elements of a `lista` (`prima`), as a new list.
    Take,
    /// Last `n` elements of a `lista` (`ultima`), as a new list.
    TakeLast,
    /// All but the first `n` elements of a `lista` (`omissa`), as a new list.
    DropFirst,
    /// Whether a `textus` receiver begins with the argument (`initium`).
    StartsWith,
    /// Whether a `textus` receiver ends with the argument (`finis`).
    EndsWith,
    /// Uppercase mapping of a `textus` (`maiuscula`).
    Uppercase,
    /// Lowercase mapping of a `textus` (`minuscula`).
    Lowercase,
    /// A `textus` with leading and trailing whitespace removed (`recide`).
    Trim,
    /// Pieces of a `textus` between occurrences of a separator (`divide`),
    /// as a `lista<textus>`.
    Split,
    /// A `textus` with every occurrence of one text replaced by another
    /// (`muta`); operands `[receiver, pattern, replacement]`, both taken
    /// literally.
    Replace,
    /// Absolute value of a numeric receiver (`absolutum`); integer
    /// receivers stay exact.
    Absolute,
    /// Sign of a numeric receiver (`signum`): −1, 0, or +1 in the receiver's
    /// carrier.
    Signum,
    /// Extremum of two numeric operands (`minimus`): a scalar pair, or
    /// elementwise over `lista`/tensor peers. Arbitrary-precision operands
    /// are not rounded through a float on the way.
    Minimum,
    /// Extremum of two numeric operands (`maximus`): a scalar pair, or
    /// elementwise over `lista`/tensor peers. Arbitrary-precision operands
    /// are not rounded through a float on the way.
    Maximum,
    /// Fuzzy equality of two numbers (`approximata`). Three operands compare
    /// `|a − b| ≤ tolerance`; the five-operand form is
    /// `[a, b, rel_tol, abs_tol, negated]`, compares integer pairs exactly,
    /// and may negate the boolean result.
    Approximate,
    /// Sum of a `lista`'s or tensor's elements (`summa`) in the result
    /// numeric carrier.
    Sum,
    /// First-index argmax over an array-backed collection: the index of the
    /// maximal element, `nihil` when the source is empty — never a −1
    /// sentinel. One tie law serves host scan and device tree-combine:
    /// among equal values the least index wins, so partials combine as
    /// `(value desc, index asc)` pairs. NaN law is pinned to
    /// `TensorMax`'s implemented fold (`f64::max`, maxNum semantics): a NaN
    /// element never wins while any number participates; an all-NaN source
    /// yields index 0 carrying NaN, matching `max from`'s NaN result.
    ArgMax,
    /// First-index argmin — the exact mirror of [`Self::ArgMax`]: least
    /// value, least index, `nihil` on empty, NaN law pinned to `TensorMin`'s
    /// `f64::min` fold.
    ArgMin,
    /// Sum across a specific axis: `sum(x, axis)`. The axis is a trailing
    /// const operand (`MirConstant::Int`) in the `MirRuntimeCall::args`
    /// list. Result rank is input rank - 1.
    TensorSumAxis,
    /// Round a `fractus` receiver to the nearest integer, ties to even
    /// (`rotunda`).
    Round,
    /// Round a `fractus` receiver down toward negative infinity
    /// (`pavimentum`).
    Floor,
    /// Round a `fractus` receiver up toward positive infinity (`tectum`).
    Ceiling,
    /// Drop a `fractus` receiver's fractional part toward zero (`trunca`).
    Truncate,
    /// The receiver's extent list as a `lista<numerus>` (`magnitudines`), on
    /// dense and sparse tensors alike.
    TensorShape,
    /// The tensor's elements under a new extent list (`forma`); operands
    /// `[tensor, extents]`.
    TensorReshape,
    /// Read one element by its per-axis coordinates (`accipe`; `matrix`
    /// checked reads via `apud` share the category); operands
    /// `[tensor, coords]`.
    TensorGet,
    /// Store one element at per-axis coordinates (`ponde`); operands
    /// `[tensor, coords, value]`, no result value. A store can still fail:
    /// the same static index proof that governs checked reads decides
    /// whether this write requires a failure handler.
    TensorSet,
    /// A new tensor of the receiver's shape with every logical element set
    /// to one value (`reple`); a tensor value is tiled over the shape.
    TensorFill,
    /// Construct a tensor from a fill value and an extent list (`crea`);
    /// operands `[receiver, fill, shape]`.
    TensorCreate,
    /// Construct a tensor from a flat element list and extents; operands
    /// `[receiver, flat, shape]`, with an optional trailing fill operand for
    /// the padded form (cells beyond the list length take the fill).
    TensorFromFlat,
    /// The tensor's logical elements as a flat `lista` (`planata`); an
    /// unresolved edge shift is a runtime error, not a silent value.
    TensorFlatten,
    /// A materialized copy of a possibly-lazy tensor view (`materialize`);
    /// an unresolved edge shift is a runtime error.
    TensorMaterialize,
    /// Method-form single-axis slice of a tensor (`sectio`): operands
    /// `[tensor, start, end]` with an optional trailing `step`. Bounds are
    /// clamped to the axis extent, the step must be at least 1, and the
    /// result is a strided view of the same storage. Deliberately distinct
    /// from the bracket form [`Self::TensorSliceNd`], which traps instead of
    /// clamping.
    TensorSlice,
    /// Bracket-range multi-axis slice: the trapping multi-axis strided *view* of
    /// the receiver storage (a slice is a real view of the source storage, and
    /// an out-of-range bracket is a runtime death) — deliberately
    /// distinct from the method-form [`Self::TensorSlice`], which carries
    /// sectio's own clamp-or-report contract. Args `[receiver, starts, ends,
    /// steps, keeps, inclusives]`, one entry per receiver axis: `starts`/`ends`/
    /// `steps` are integer lists, `keeps`/`inclusives` are `bivalens` lists. A
    /// kept axis survives with extent `ceil((end_eff - start) / step)` and its
    /// stride multiplied by `step`. A dropped axis (bare integer slot, `NumPy`
    /// rule) is `keep = false` with `end_eff = start + 1`. An inclusive axis end
    /// raises the effective bound: `end_eff = end + 1`. Out-of-range or negative
    /// bounds and `step < 1` are runtime deaths, never clamps; the result aliases
    /// the receiver storage (a view, never a copy).
    TensorSliceNd,
    /// Number of extents (axes); distinct from `Length`, which is the element
    /// count on every collection.
    TensorRank,
    /// Euclidean norm sqrt(sum x^2) over the logical elements, in the
    /// receiver's element carrier.
    TensorNorm,
    /// Elementwise sum of two tensors or a tensor and a scalar (`addita`),
    /// the scalar broadcasting.
    TensorAdd,
    /// Elementwise difference of two tensors or a tensor and a scalar
    /// (`subtracta`), the scalar broadcasting.
    TensorSub,
    /// Elementwise product of two tensors or a tensor and a scalar
    /// (`multiplicata`), the scalar broadcasting.
    TensorMul,
    /// Matrix product (`matmul`); operands `[left, right]`.
    TensorMatMul,
    /// Arithmetic mean over all elements of the operand (`media`).
    TensorMean,
    /// Tensor maximum reduction over all elements of the operand.
    TensorMax,
    /// Tensor minimum reduction over all elements of the operand.
    TensorMin,
    /// Layer normalization: `(x - mean) / sqrt(var + eps)` with optional
    /// affine transform (gamma, beta). Axis and epsilon are trailing const
    /// operands in the `MirRuntimeCall::args` list, NOT a payload struct —
    /// `MirIntrinsic::Collection` is a bare discriminant.
    TensorLayerNorm,
    /// Root-mean-square normalization (the `rms_norm` source contract):
    /// `y = x·(1/sqrt(mean(x²)+eps))·gamma`,
    /// no mean subtraction, f64 sum-of-squares → f32 mean. Axis and epsilon
    /// are trailing const operands (`[x, axis, eps, gamma]`), gamma is the
    /// mandatory affine peer operand — mirroring `TensorLayerNorm`'s const
    /// layout without beta. Source-side axis-valid + gamma-width contract is
    /// enforced at the HIR→AIR construction site (fail-closed).
    TensorRmsNorm,
    /// llama-arch NORM consecutive-pair rotary position embedding (the
    /// `rope_norm` source contract): pairs `(x[2k], x[2k+1])` with
    /// `theta[k] = pos·freq_base^(−2k/dim)`, where `freq_base` is whatever
    /// the caller used to build the explicit rope table operand — the
    /// operand carries the base; the compiler holds no constant. `pos` +
    /// `dim` are trailing const operands and the caller-built
    /// `[rows, dim/2, 3]` (angle, cos, sin) table is the sole angle source
    /// (`[x, pos, dim, rope_table]`); elements beyond `dim` on the last
    /// axis are preserved. Odd/overlarge `dim` fail closed at the source
    /// surface.
    TensorRope,
    /// Qwen2 / GPT-NeoX `rotate_half` rotary embedding: pairs
    /// `(x[k], x[k + dim/2])` with the same `theta[k]` tables as
    /// [`Self::TensorRope`]. Same `[x, pos, dim]` const layout; llama
    /// pair-rotate callers stay on [`Self::TensorRope`].
    TensorRopeHalf,
    /// Row gather over the first axis (the `gather` source contract):
    /// `table[V,D]` + `ids[T]` → `[T,D]` with `out[t] = table[ids[t]]`,
    /// repeated/out-of-order ids preserved. The ids vector is a plain
    /// operand (`[x, ids]`); a packed form adds an optional trailing GGML
    /// type-id const. Out-of-range/negative *literal* ids fail closed at
    /// the source surface (no silent clamping), and the emitted kernel body
    /// bounds-checks a *runtime* token against the table row count (out of
    /// range ⇒ zero output, never an out-of-bounds table read).
    /// Shape-transforming — not `TensorGet`/`TensorSlice`.
    TensorGather,
    /// Zero-initialized row scatter-add, the reverse-mode autodiff Gather
    /// VJP: operands `[ids, updates]` with `ids: tensor<u32,[T]>` and
    /// `updates: tensor<f32,[T,D]>` → `result: tensor<f32,[V,D]>`,
    /// `result[ids[t]] += updates[t]`. The destination is implicit and
    /// starts at zero; repeated ids therefore accumulate. Shape-transforming
    /// — not `TensorSet`.
    TensorScatterAdd,
    /// Causal masked-row softmax: numerically stable row softmax over the
    /// causal attention scores with zero probability above the diagonal
    /// (`[x]` — the rank-2 causal score matrix; row `i` masks columns
    /// `j > i`). No mask tensor input (the causal structure is the recipe's
    /// semantics); the diagonal is included.
    TensorCausalMaskedSoftmax,
    /// Packed quantized GEMM. Operands are a rank-2 activation and a packed
    /// weight plus a trailing GGML type-id const (`[left, right,
    /// layout_id]`). In-kernel block dequant; f32 accumulate. No
    /// whole-model F32 expansion.
    TensorQuantizedMatMul,
    /// Grouped/segmented packed GEMM over rank-3 expert slices. Trailing
    /// GGML type-id const (`[left, right, layout_id]`).
    TensorGroupedMatMul,
    /// Internal head-batched attention primitive. This is compiler-owned,
    /// not a source intrinsic: the target-neutral contract resolves explicit
    /// group/head axes, GQA mapping, strides, dispatch, and layout. Tensor
    /// peers are followed by shape/layout constants; cache-aware
    /// projections may add rope, bias, cache, and cursor operands.
    TensorBatchedAttention,
    /// Hybrid SSM conv1d. Trailing GGML type-id const (`[input, kernel,
    /// layout_id]`).
    TensorSsmConv1d,
    /// Hybrid SSM linear-recurrence scan / state update. Trailing GGML
    /// type-id const (`[input, layout_id]`).
    TensorSsmScan,
    /// Elementwise quotient of two tensors or a tensor and a scalar
    /// (`divisa`), the scalar broadcasting.
    TensorDiv,
    /// Elementwise negation of a tensor (`nega`).
    TensorNeg,
    /// Elementwise built-in math function lifted over a tensor: `[x]` → a
    /// tensor of the receiver's shape. Each element is the scalar function
    /// of the same name. Values are IEEE 754 per element: a domain miss is
    /// NaN, an overflow is infinity, and the result is stored under the
    /// result element type. This is NOT the trapping device-domain policy
    /// of the MIR unary `Exp`/`Sqrt`/`Log` ops.
    TensorMath(MirMathFunction),
    /// Built-in math function on a scalar float (`x.sqrt()`, `x.sin()`):
    /// `[x]` → a float of the receiver's type. The function is the same
    /// [`MirMathFunction`] the tensor lift applies per element, with the same
    /// IEEE semantics (a domain miss is NaN, an overflow is infinity); the
    /// result is rounded to the result width only where it is stored. Scalar
    /// `abs` is the existing `Absolute` op, so `Abs` is never carried here.
    ScalarMath(MirMathFunction),
    /// Gaussian Error Linear Unit using the tanh approximation:
    /// 0.5*x*(1+tanh(√(2/π)*(x+0.044715*x³))). Error < 1e-6 vs exact Gelu.
    /// Elementwise unary activation on tensor values. All finite f32 inputs valid.
    TensorGelu,
    /// Rectified linear unit: max(0, x), elementwise unary activation on tensor
    /// values. All finite inputs valid; no domain constraints.
    TensorRelu,
    /// Softmax: `exp(x_i - max(x)) / sum(exp(x_j - max(x)))` with numerical
    /// stability. Operates on rank-1 (vector) or rank-2 (batched row-wise,
    /// axis 1 — the last axis) receivers. The MIR op itself is a forward
    /// collection op; the device recipe is `RowSoftmax`.
    TensorSoftmax,
    /// Transpose (`transpone`): a view of the receiver with the last two
    /// axes and their strides exchanged; rank < 2 passes the shape through.
    TensorTranspose,
    /// Categorical cross-entropy loss: forward-only. Takes (logits, targets)
    /// as 2-arg collection op and returns scalar f32 loss.
    TensorCruxEntropia,
    /// Number of explicitly stored nonzero entries in a sparse tensor.
    SparseNonzeroCount,
    /// Materialize a sparse tensor as a dense tensor with the same element and shape.
    SparseDensify,
    /// Read a sparse coordinate, returning the element zero when absent.
    SparseGet,
    /// Store or remove a sparse coordinate; storing zero removes it.
    SparseSet,
    /// Intersection of two `intervallum` values (`inter`), as an option —
    /// `nihil` when the intervals do not overlap.
    IntervalIntersect,
    /// Union hull of two `intervallum` values (`union`), as an option when
    /// the combination is not expressible as one interval.
    IntervalUnion,
    /// Number of members of an `intervallum` (`longitudo`), honoring its
    /// step and end inclusivity.
    IntervalLength,
    /// Whether a value lies inside an `intervallum` (`continet`).
    IntervalContains,
    /// Clamp a value into an `intervallum`'s bounds (`coercere`).
    IntervalClamp,
    /// Materialize an `intervallum`'s members — start, end, inclusivity,
    /// and step honored — as a `lista` or a rank-1 tensor of the result
    /// type.
    IntervalMaterialize,
    /// Map key snapshot used by `itera de` over `tabula<K,V>`.
    Keys,
    /// Map value snapshot used by `itera ex` over `tabula<K,V>`.
    Values,
    /// Regex `consentit`: whether the `regex` receiver's pattern matches a
    /// `textus` argument (the Rust `regex` crate `is_match` semantics).
    RegexMatches,
    /// Regex `inventa` (en `find`): the leftmost-first match of the `regex`
    /// receiver in a `textus` argument, as `match ∪ nihil`. Offsets are code
    /// points.
    RegexFind,
    /// Match `inventum` (en `text`): the matched text.
    MatchText,
    /// Match `principium` (en `start`): inclusive start, in code points.
    MatchStart,
    /// Match `terminus` (en `end`): exclusive end, in code points.
    MatchEnd,
    /// Match `coetus` (en `group`): capture group `n` text, `0` the whole
    /// match; `nihil` for a non-participating or out-of-range group.
    MatchGroup,
    /// Match `nominatus` (en `named`): text of a `(?P<name>…)` group; `nihil`
    /// for a non-participating or unknown name.
    MatchNamed,
    /// Regex `collecta` (en `find_all`): every non-overlapping match of the
    /// `regex` receiver in a `textus` argument, as `lista<match>`, in one pass
    /// with RE2's empty-match iteration rule.
    RegexFindAll,
    /// Regex `divide` (en `split`): the pieces of a `textus` argument between
    /// the iteration's matches, as `lista<textus>`; leading and trailing empty
    /// pieces are kept and capture groups are not spliced.
    RegexSplit,
    /// Regex `muta` (en `replace`): every non-overlapping match of the `regex`
    /// receiver in a `textus` argument replaced by a `textus` replacement taken
    /// literally (`$1`, `${name}` and `\1` stay text), as `textus`.
    RegexReplace,
    /// Text `munita` (en `escape`): the `textus` receiver as a pattern text that
    /// matches it literally, escaping exactly the dialect's metacharacters.
    TextEscape,
    /// Regex closure `muta`: operands `[regex, text, replacements]` where
    /// `replacements` is the `lista<textus>` of closure results, one per
    /// match of the receiver in the text in left-to-right order (the same
    /// iteration as `RegexFindAll`); returns the text with the i-th match
    /// replaced by the i-th replacement, each taken literally and never
    /// re-scanned. The closure itself runs in the lowered loop, not here.
    RegexReplaceEach,
    /// Cord walk: `ascii.cursor()` / later `textus.cursor()` → `cursor<ascii<1>>`.
    /// One buffer of one-byte ascii values; not a per-step heap slice.
    CordCursor,
    /// Explicit zero-copy tensor broadcast view. `args` are the source tensor
    /// followed by its target extents; axes map in order, with inserted or
    /// stretched size-one axes carried by zero strides.
    TensorExpand,
    /// Lazily shifted tensor edge view. `args` are `[source, offsets]`; an
    /// unresolvable read remains optional until `TensorLimes` or fused coalesce.
    TensorShift,
    /// `target ⇇ value` copy-into: `args` are `[dest, src]`, returns `vacuum`.
    /// Copies the logical values of `src` through the destination's strides
    /// into the destination's existing storage; the destination's storage
    /// identity is preserved. Receiver-mutating: neither `TensorSet` (one
    /// element) nor `TensorFill` (tiles, returns a new tensor) fits.
    TensorCopyInto,
}

/// The built-in unary math functions: methods on a scalar float and, lifted
/// elementwise, on a tensor. One member per function; the scalar meaning of
/// each is the per-element meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirMathFunction {
    /// `absolutum` (en `abs`): magnitude. Integer elements are exact.
    Abs,
    /// `radix` (en `sqrt`): square root. `sqrt(x < 0)` is NaN.
    Sqrt,
    /// `radix_cubica` (en cbrt): real cube root; cbrt(-8.0) is -2.0 (never pow(x, 1/3) NaN)
    Cbrt,
    /// `exponentia` (en `exp`): `e^x`. Overflow is infinity.
    Exp,
    /// `logarithmus` (en `ln`): natural logarithm. `ln(0)` is `-inf`,
    /// `ln(x < 0)` is NaN.
    Ln,
    /// `logarithmus_decimalis` (en `log10`): base-10 logarithm.
    Log10,
    /// `sinus` (en `sin`).
    Sin,
    /// `cosinus` (en `cos`).
    Cos,
    /// `tangens` (en `tan`).
    Tan,
}

impl MirMathFunction {
    /// Every lifted function, in catalog order. Keep in sync with the enum:
    /// a variant missing here is unnameable through the registries that
    /// iterate this list.
    pub const ALL: [Self; 9] = [
        Self::Abs,
        Self::Sqrt,
        Self::Cbrt,
        Self::Exp,
        Self::Ln,
        Self::Log10,
        Self::Sin,
        Self::Cos,
        Self::Tan,
    ];

    /// Stable lowercase name used in diagnostics and runtime messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Abs => "abs",
            Self::Sqrt => "sqrt",
            Self::Cbrt => "cbrt",
            Self::Exp => "exp",
            Self::Ln => "ln",
            Self::Log10 => "log10",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
        }
    }

    /// The canonical Latin method name of the function (the registry key).
    #[must_use]
    pub const fn latin_name(self) -> &'static str {
        match self {
            Self::Abs => "absolutum",
            Self::Sqrt => "radix",
            Self::Cbrt => "radix_cubica",
            Self::Exp => "exponentia",
            Self::Ln => "logarithmus",
            Self::Log10 => "logarithmus_decimalis",
            Self::Sin => "sinus",
            Self::Cos => "cosinus",
            Self::Tan => "tangens",
        }
    }

    /// The function a canonical Latin method name spells, if any. Exact,
    /// case-sensitive comparison with no normalization.
    #[must_use]
    pub fn from_latin_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|function| function.latin_name() == name)
    }

    /// The functions that are scalar float methods through
    /// [`MirCollectionOp::ScalarMath`]: everything except `Abs`, whose scalar
    /// form is the shared numeric `Absolute` op.
    pub const SCALAR: [Self; 8] = [
        Self::Sqrt,
        Self::Cbrt,
        Self::Exp,
        Self::Ln,
        Self::Log10,
        Self::Sin,
        Self::Cos,
        Self::Tan,
    ];

    /// Whether the function is defined only on floating-point elements
    /// (everything except `abs`, which also accepts integers).
    #[must_use]
    pub const fn float_only(self) -> bool {
        !matches!(self, Self::Abs)
    }
}

impl MirCollectionOp {
    /// Whether the op is one of the two rotary-embedding forms: llama
    /// pair-rotate (`TensorRope`) or Qwen/NeoX `rotate_half`
    /// (`TensorRopeHalf`). Same `[x, pos, dim]` const layout; the variant
    /// selects the pairing.
    #[must_use]
    pub const fn is_rope(self) -> bool {
        matches!(self, Self::TensorRope | Self::TensorRopeHalf)
    }
}

/// A classified reason a MIR-backed target cannot lower a shape.
///
/// One gap per rejection site: each variant names a distinct class of
/// missing fact or deliberate refusal, so a report can say not only that a
/// target refuses a shape but what would have to change to stop the
/// refusal. [`CapabilityGap::RuntimePanic`] is the exception: it reports a
/// crash in the classification run itself, not a verdict about the target.
/// Classifiers in `radix-mir-runner` and `radix-mir-clif` construct these;
/// every variant carries `shape` (human-readable text naming the rejected
/// construct) and `slug` (the stable kebab-case category key used for
/// machine filtering).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapabilityGap {
    /// A MIR shape the target does not print at all (e.g. indirect value
    /// callee): either the target's emitter coverage must grow or its
    /// policy must refuse the shape explicitly.
    UnsupportedMirShape { shape: String, slug: &'static str },
    /// The target needs a layout fact MIR does not yet carry (e.g. an
    /// unresolved `Type::Param`/`Infer`/`Error`, or a missing `MirLayoutId`).
    MissingLayoutFact { shape: String, slug: &'static str },
    /// The target needs a function/runtime ABI fact MIR does not yet carry
    /// (e.g. `try_call` failable CFG contract).
    MissingAbiFact { shape: String, slug: &'static str },
    /// The target needs a runtime-boundary classification (core semantics vs
    /// host integration vs device-forbidden) before it can emit the call; a
    /// gap here means a helper family lacks a classification.
    MissingRuntimeBoundary { shape: String, slug: &'static str },
    /// The target deliberately rejects a shape by policy (e.g. a
    /// device-subset target forbids host-integration helpers); widening
    /// emitter coverage is not the remedy, changing the policy is.
    TargetPolicyRejection { shape: String, slug: &'static str },
    /// The classification run crashed — the runner panicked with a payload
    /// that is not one of the harness's own traps. This is a defect signal:
    /// "this target broke", never "this target cannot do it". Consumers must
    /// fail the row rather than count it as a capability refusal.
    RuntimePanic { shape: String, slug: &'static str },
}

/// Pre-emission lowerability verdict for a MIR program against one target.
///
/// `Capable` means the target's classifier found no structural gap; deep emit
/// may still reject shapes the pre-pass does not enumerate (the deep-emit
/// `unsupported()` path remains the safety net, classified to the default
/// category). `Rejected` carries the classified gaps; the first gap drives the
/// diagnostic shape substring so corpus guards stay byte-stable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lowerability {
    /// No structural gap found by the classifier. This is not a promise of
    /// successful emission or execution; see the enum contract above.
    Capable,
    /// The classified gaps; [`Self::first_gap`] and [`Self::gaps`] read
    /// them.
    Rejected(Vec<CapabilityGap>),
}

impl CapabilityGap {
    /// Human-readable shape text, e.g. `"try_call"`. Stable enough for corpus
    /// guards; emitters format the final diagnostic by combining this with a
    /// target prefix.
    #[must_use]
    pub fn shape(&self) -> &str {
        match self {
            Self::UnsupportedMirShape { shape, .. }
            | Self::MissingLayoutFact { shape, .. }
            | Self::MissingAbiFact { shape, .. }
            | Self::MissingRuntimeBoundary { shape, .. }
            | Self::TargetPolicyRejection { shape, .. }
            | Self::RuntimePanic { shape, .. } => shape,
        }
    }

    /// Stable category slug for machine classification and filtering
    /// (e.g. device-subset queries). Matches the variant name in kebab-case.
    #[must_use]
    pub fn slug(&self) -> &'static str {
        match self {
            Self::UnsupportedMirShape { slug, .. }
            | Self::MissingLayoutFact { slug, .. }
            | Self::MissingAbiFact { slug, .. }
            | Self::MissingRuntimeBoundary { slug, .. }
            | Self::TargetPolicyRejection { slug, .. }
            | Self::RuntimePanic { slug, .. } => slug,
        }
    }

    /// Default slug for the catch-all deep-emit fallback category: a
    /// deep-emit `unsupported()` rejection the pre-emission pass did not
    /// enumerate is classified with this slug.
    pub const UNSUPPORTED_MIR_SHAPE_SLUG: &'static str = "unsupported-mir-shape";
}

impl Lowerability {
    /// `true` when the target reports no structural lowerability gap.
    #[must_use]
    pub fn is_capable(&self) -> bool {
        matches!(self, Self::Capable)
    }

    /// First gap, if any. Diagnostics use this for a stable shape substring.
    #[must_use]
    pub fn first_gap(&self) -> Option<&CapabilityGap> {
        match self {
            Self::Capable => None,
            Self::Rejected(gaps) => gaps.first(),
        }
    }

    /// All classified gaps when rejected; empty when capable.
    #[must_use]
    pub fn gaps(&self) -> &[CapabilityGap] {
        match self {
            Self::Capable => &[],
            Self::Rejected(gaps) => gaps.as_slice(),
        }
    }
}

/// Closed v1 kernel module identity carried on MIR providers.
///
/// Adding a variant is a wire-format addition: `KernelModule` is embedded in
/// `MirProviderKind::Kernel` inside `MirProvider` (both `Serialize`/
/// `Deserialize`), so new-binary ↔ old-binary image pairs must be
/// release-paired. The identities are retained for provider data even though
/// the semantic kernel manifest currently carries no row for any of them: a
/// variant says a module coordinate exists, never that a host implementation
/// is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelModule {
    /// The `solum` kernel module (import surface `faber:solum`).
    Solum,
    /// The `processus` kernel module (import surface `faber:processus`).
    Processus,
    /// The `aleator` kernel module (import surface `faber:aleator`).
    Aleator,
    /// The `json` kernel module (import surface `faber:json`).
    Json,
    /// The `consolum` kernel module (import surface `faber:consolum`).
    Consolum,
    /// The `toml` kernel module (import surface `faber:toml`).
    Toml,
}

impl KernelModule {
    /// Manifest short name, the key the kernel manifest is looked up by.
    /// Lookup is an exact string comparison with no normalization; a name
    /// that matches nothing finds no module.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Solum => "solum",
            Self::Processus => "processus",
            Self::Aleator => "aleator",
            Self::Json => "json",
            Self::Consolum => "consolum",
            Self::Toml => "toml",
        }
    }
}
