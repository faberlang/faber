//! Shared operation identities and target-verdict data for analysis and MIR consumers.
//!
//! This module owns spelling tables and untyped operation categories, not method resolution,
//! operand storage, validation, or execution. Keeping these values in `radix-types` lets semantic
//! analysis and the `radix-intrinsics` catalog use them without depending on MIR. `radix-mir`
//! carries the categories in runtime calls and provider metadata; `radix-mir-lower` constructs
//! those calls, and the runner and Cranelift backend produce the target verdicts defined here.
//!
//! Inputs are enum values, exact spelling queries, or caller-constructed verdict payloads;
//! outputs are static names, category queries, and borrowed verdict details. There are no local
//! IDs or arenas here. A category alone proves neither operand/result validity nor target
//! support: MIR consumers still need the program's matching type, layout, and symbol tables.
//!
//! Catalog maintenance must keep the `ALL` lists exhaustive; the scalar math list deliberately
//! excludes absolute value. Source spellings, diagnostic names, and Serde variant names are
//! distinct interfaces. The Serde-derived enums occur in MIR data, so changes to their serialized
//! representation require review in `radix-mir-fmir`, not just an update to a spelling table.
//!
//! Queries are total and have no deliberate panic paths, diagnostics, I/O, process execution,
//! or shared-state mutation. Unknown names return `None`. Public verdict constructors do not
//! enforce nonempty gaps or canonical slugs; the accessors preserve exactly what callers supply.

use serde::{Deserialize, Serialize};

/// Compiler-owned kernel inputs identified by exact, locale-independent source names.
///
/// Semantic builtin registration in `radix-semantic/src/builtins/gpu.rs` binds each
/// [`Self::ALL`] spelling as a zero-argument function and records its definition identity.
/// `radix-mir-lower` uses those identities for builtin calls; it does not re-resolve names.
/// Kernel legality checks use [`Self::from_spelling`] to reject raw lane-id plumbing, so
/// recognition here is not permission to use a builtin on every source or execution route.
///
/// Per-axis results have semantic type `numerus<u32>`; vector results contain
/// [`Self::VECTOR_WIDTH`] such lanes in X/Y/Z order. This enum does not carry a value, a type
/// handle, or device availability. Changing a spelling changes the recognized source interface.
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

/// Selects the device-oriented or ordinary host form when lowering kernel functions to MIR.
///
/// `radix-mir-lower` reads this route-level choice from its lowering context. Device form uses
/// device views, kernel-call composition, and lane/reduction lowering. Host form retains
/// ordinary calls, checked host tensor operations, storage-preserving copies, and sequential
/// reductions. The module driver's `with_host_kernels` configuration selects host form.
///
/// This value changes how kernels are represented, not whether a backend is compiled in or a
/// host permits their execution. Runner kernel-execution policy is a separate choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KernelLowering {
    /// Device-oriented MIR form, selected by default; not a device-support certificate.
    #[default]
    Device,
    /// Ordinary host-function form, with no lane-form device lowering. Execution still
    /// requires a consumer that admits kernel bodies; selecting this does not run them.
    Host,
}

/// Requested kernel execution posture, distinct from actual backend availability or admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceSelection {
    /// Defer backend choice to the consuming product's capability policy.
    Auto,
    /// Explicit sequential host reference execution, never an implicit fallback from a GPU.
    Interpreter,
    /// Explicit CPU request.
    Cpu,
    /// Explicit Metal request.
    Metal,
    /// Explicit CUDA request.
    Cuda,
    /// Explicit AMD request.
    Amd,
}

impl DeviceSelection {
    /// Parse a selection from its stable spelling (`auto` / `interpreter` /
    /// `cpu` / `metal` / `cuda` / `amd`).
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        match spelling {
            "auto" => Some(Self::Auto),
            "interpreter" => Some(Self::Interpreter),
            "cpu" => Some(Self::Cpu),
            "metal" => Some(Self::Metal),
            "cuda" => Some(Self::Cuda),
            "amd" => Some(Self::Amd),
            _ => None,
        }
    }

    /// Return the stable command/diagnostic spelling accepted by `from_spelling`.
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Interpreter => "interpreter",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Amd => "amd",
        }
    }

    /// Return the source-lowering posture associated with this request.
    #[must_use]
    pub const fn kernel_lowering(self) -> KernelLowering {
        match self {
            Self::Interpreter | Self::Cpu => KernelLowering::Host,
            Self::Auto | Self::Metal | Self::Cuda | Self::Amd => KernelLowering::Device,
        }
    }
}

impl MirKernelBuiltin {
    /// Lane count of vector-valued builtins (`global_invocation_id`, `workgroup_id`, and
    /// `local_invocation_id`), with components ordered X, Y, Z.
    ///
    /// Semantic builtin registration reads this same constant when constructing vector result
    /// types, keeping its granted width aligned with the MIR builtin contract.
    pub const VECTOR_WIDTH: u8 = 3;

    /// Every builtin once, in deterministic registration and lookup order.
    ///
    /// Keep this exhaustive with the enum: [`Self::from_spelling`] searches only this list,
    /// and semantic builtin registration iterates it. The order is not an ABI binding index.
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
    /// parameters.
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

    /// Whether the builtin returns an X/Y/Z vector of width [`Self::VECTOR_WIDTH`].
    ///
    /// `false` means a scalar coordinate or workgroup extent, not an unsupported builtin.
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
            // Vector inputs have no single axis; retain X as the reflection placeholder.
            // Consumers must inspect returns_vector before treating it as a component selector.
            Self::GlobalInvocationId | Self::WorkgroupId | Self::LocalInvocationId => {
                MirKernelAxis::X
            }
        }
    }
}

/// Axis label used in kernel-builtin reflection, not a numeric index or extent.
///
/// [`MirKernelBuiltin::axis`] produces this label for ABI consumers that select a component
/// without parsing names. Vector-valued builtins use X as a placeholder; the label is meaningful
/// as a component selector only when [`MirKernelBuiltin::returns_vector`] is false.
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

/// Compiler-owned operation on an `atomic<T>` cell, distinct from an ordinary `T` value.
///
/// The intrinsic catalog supplies these categories to `MirIntrinsic::Atomic` inside a
/// `MirRuntimeCall` in `radix-mir`. The receiver is always operand zero. MIR validation checks
/// arity, atomic layout, supplied element values, and the declared result; admitted element
/// types are `i32` and `u32`. This discriminant carries no memory-order argument and does not
/// itself perform synchronization or establish that a target supports atomics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirAtomicOp {
    /// Read the cell's current element value (`load`); operands `[cell]`.
    Load,
    /// Replace the cell's value (`store`); operands `[cell, value]`, result `vacuum`.
    Store,
    /// Replace the cell and return its previous element value (`exchange`);
    /// operands `[cell, value]`.
    Exchange,
    /// Store the replacement only if the cell still holds the expected value
    /// (`compare_exchange`); operands `[cell, expected, replacement]`, and
    /// the `bivalens` result says whether the swap happened.
    CompareExchange,
}

impl MirAtomicOp {
    /// Exact lowercase operation label used in runtime diagnostics, not a localized method name.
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

/// Identity of a Unicode scalar classification predicate.
///
/// This vocabulary does not by itself admit a method call or provide a MIR operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CharClassification {
    /// Unicode general category Decimal_Number (Nd).
    Digit,
    /// Unicode derived property Alphabetic.
    Letter,
    /// Unicode White_Space property.
    Space,
    /// Unicode derived property Uppercase.
    Upper,
    /// Unicode derived property Lowercase.
    Lower,
    /// Unicode general category Control (Cc).
    Control,
    /// ASCII U+0000 through U+007F.
    Ascii,
}

/// Identity of an IEEE-754 scalar floating-point classification predicate.
///
/// This vocabulary does not by itself admit a method call or provide a MIR operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloatClassification {
    /// Neither infinite nor NaN.
    Finite,
    /// Positive or negative infinity.
    Infinite,
    /// Quiet or signaling NaN.
    Nan,
}

/// Untyped identity of a compiler-owned collection, text, interval, or numeric operation.
///
/// Method-call lowering maps the `radix-intrinsics` catalog to these categories; operator and
/// compiler-generated lowering can construct them directly. `radix-mir` stores the identity
/// in `MirIntrinsic::Collection` inside a `MirRuntimeCall`, whose operands and declared result
/// carry the actual semantic types. Ordinarily operands are `[receiver, arguments...]`, but
/// binary operators and variants with explicit layouts below need not have a method receiver.
///
/// These variants describe operation meaning and operand conventions, not a checked signature.
/// `radix-mir/src/validate/intrinsic.rs` checks arity and selected type/shape requirements;
/// semantic analysis and the device ABI contracts supply further restrictions. Dynamic bounds,
/// lengths, and arithmetic failures remain the consumer's responsibility. In particular, a
/// discriminant does not prove that any backend implements it.
///
/// New variants are appended so the postcard discriminants of existing variants, which are
/// live wire data in FMIR artifacts, never move.
///
/// Unless stated otherwise, transforms produce a result without replacing receiver storage;
/// append, put, delete, removals, in-place reverse, and explicit stores/copies mutate it.
/// Nullable results use `nihil` for absence, not a negative index sentinel. Source method names
/// below are canonical catalog names; reader-locale aliases are resolved before this boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirCollectionOp {
    /// Elementwise `+` for array-backed collections, producing a new result. Dynamic
    /// live-window pairs must have equal lengths, checked by the runner; scalar peers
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
    /// Elementwise ordering over a numeric `lista` (`≺ ≻ ≼ ≽`): two operands,
    /// a list pair or a list and a scalar in either order; the result is a
    /// `lista<bivalens>` of the live length.
    ArrayLt,
    /// Elementwise `≻`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayGt,
    /// Elementwise `≼`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayLtEq,
    /// Elementwise `≽`; the pairing and result contract is on [`Self::ArrayLt`].
    ArrayGtEq,
    /// Elementwise value equality over a numeric `lista` (`≅`), with the pairing and
    /// `lista<bivalens>` result of [`Self::ArrayLt`].
    ArrayValueEq,
    /// Elementwise `≇`; the contract is on [`Self::ArrayValueEq`].
    ArrayValueNotEq,
    /// Elementwise `et` over a `lista<bivalens>`: two operands, either a list pair or a
    /// list and a scalar bool in either order. Both sides are evaluated, not short-circuited.
    ArrayAnd,
    /// Elementwise `aut`; both sides are always evaluated, as with
    /// [`Self::ArrayAnd`].
    ArrayOr,
    /// Elementwise `non` over a `lista<bivalens>`: one operand.
    ArrayNot,
    /// Push one element onto a mutable collection's grow end (`appende`/`immerge`): a
    /// `lista`'s tail, a queue's back, or a stack's top. Bounded receivers check capacity
    /// before mutating. Also inserts into a `copia` (`adde`/`immerge`), where duplicate
    /// insertion leaves membership unchanged. These mutations return `vacuum`.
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
    /// Element or keyed read (`accipe`, `apud`) over a `lista`, `tabula`, or `textus`:
    /// operands `[receiver, index_or_key]`. `accipe` has an optional result (`nihil` on
    /// absence); `apud` has a direct result and an alternate-exit failure channel. The
    /// result type and surrounding call lowering distinguish them, not this category alone.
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
    /// Remove and return the first element (`decapita`): a `lista`'s head or a queue's
    /// front. Returns `nihil` without mutation when empty, not a capacity failure.
    RemoveFirst,
    /// Remove and return the last element (`detrahe`): a `lista`'s tail or a stack's top.
    /// Returns `nihil` without mutation when empty.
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
    /// (`subseteq`).
    IsSubset,
    /// Whether the receiver is a superset of the argument `copia`
    /// (`supseteq`).
    IsSuperset,
    /// Clamped sub-range copy (`sectio`) of a `lista` or `textus`: operands
    /// `[receiver, start, end]`, both bounds clamped to the receiver's
    /// length (`start` to `end`, `end` to the length).
    Slice,
    /// First `n` elements of a `lista` (`prima`), as a new list; counts above its length
    /// take the whole list, and zero yields an empty list.
    Take,
    /// Last `n` elements of a `lista` (`ultima`), as a new list; counts above its length
    /// take the whole list, and zero yields an empty list.
    TakeLast,
    /// All but the first `n` elements of a `lista` (`omissa`), as a new list; counts at
    /// or above its length yield an empty list.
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
    /// Absolute value of a numeric receiver (`abs`); integer
    /// receivers stay exact.
    Absolute,
    /// Sign of a numeric receiver (`signum`) in its numeric carrier. Integer zero gives
    /// zero; the runner uses floating `signum` for floats, yielding signed one even for
    /// signed zero and propagating NaN.
    Signum,
    /// Extremum of two numeric operands (`minimus`): a scalar pair, or
    /// elementwise over `lista`/tensor peers. Arbitrary-precision operands
    /// are not rounded through a float on the way.
    Minimum,
    /// Extremum of two numeric operands (`maximus`): a scalar pair, or
    /// elementwise over `lista`/tensor peers. Arbitrary-precision operands
    /// are not rounded through a float on the way.
    Maximum,
    /// Fuzzy equality (`approximata`). Operands `[a, b, tolerance]` compare
    /// `|a - b| <= tolerance`; `[a, b, rel_tol, abs_tol, negated]` compare against
    /// `max(rel_tol * max(|a|, |b|), abs_tol)` and optionally negate the boolean.
    /// The runner uses exact integer-pair comparison for its default tolerances
    /// `(1e-9, 0)`; other tolerance/operand combinations take the floating path.
    Approximate,
    /// Sum of a `lista`'s or tensor's elements (`summa`) in the result
    /// numeric carrier.
    Sum,
    /// First-index argmax over an array-backed collection; `nihil` when empty, never a
    /// negative sentinel. Equal values keep the least index, including in device partial
    /// combines. Numbers beat NaN; an all-NaN input yields index zero. The result is only
    /// the optional index, not the winning value.
    ArgMax,
    /// First-index argmin, mirroring [`Self::ArgMax`]: least value, least index,
    /// `nihil` on empty, numbers before NaN, and index zero for an all-NaN input.
    ArgMin,
    /// Sum across a specific axis: operands `[tensor, axis]`, with the axis represented
    /// in the runtime call's argument list rather than in this discriminant. The result
    /// removes that axis, so its rank is the input rank minus one.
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
    /// Method-form axis-zero slice of a tensor (`sectio`): operands
    /// `[tensor, start, end]` with an optional trailing `step`. Bounds are
    /// clamped to the axis extent, the step must be at least 1, and the
    /// result is a strided view of the same storage. Deliberately distinct
    /// from the bracket form [`Self::TensorSliceNd`], which traps instead of
    /// clamping.
    TensorSlice,
    /// Bracket-range multi-axis strided view, aliasing the receiver's storage. Operands
    /// `[receiver, starts, ends, steps, keeps, inclusives]` contain one entry per axis:
    /// starts/ends/steps are integer lists, while keeps/inclusives are boolean lists.
    /// A kept axis has extent `ceil((end_eff - start) / step)` and stride multiplied by
    /// `step`; lowering encodes a bare integer index as a dropped axis (`keep = false`,
    /// `end_eff = start + 1`). Inclusive ends use `end_eff = end + 1`.
    /// Invalid bounds or `step < 1` fail at runtime rather than clamp as
    /// [`Self::TensorSlice`] does; the runner reports an error, not a partial view.
    TensorSliceNd,
    /// Number of extents (axes); distinct from `Length`, which is the element
    /// count on every collection.
    TensorRank,
    /// Euclidean norm `sqrt(sum(x^2))` over logical elements. The runner computes in f64
    /// and converts back to the receiver's numeric carrier, truncating integer results.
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
    /// Arithmetic mean over all logical elements (`media`). The runner accumulates in
    /// f64 and yields NaN for empty input.
    TensorMean,
    /// Tensor maximum over logical elements; operands `[tensor]` or `[tensor, identity]`.
    /// Integer cells are compared exactly; float cells use `f64::max`. Empty input yields
    /// the supplied identity, or `nihil` if none was supplied. The identity is not folded
    /// into nonempty input.
    TensorMax,
    /// Tensor minimum, with the operand and empty-input conventions of
    /// [`Self::TensorMax`]; float cells use `f64::min`.
    TensorMin,
    /// Layer normalization: `(x - mean) / sqrt(var + epsilon)`, optionally scaled by
    /// gamma and shifted by beta. Operands `[x, axis, epsilon, gamma?, beta?]` live in
    /// the runtime call, not a payload struct. The runner supports nonempty rank-one/two
    /// input normalized over the last axis; supplied affine peers match that axis.
    TensorLayerNorm,
    /// Root-mean-square normalization (`rms_norm`):
    /// `y = x * (1 / sqrt(mean(x^2) + epsilon)) * gamma`, without mean subtraction.
    /// Operands `[x, axis, epsilon, gamma]` require the affine peer. The runner supports
    /// nonempty rank-one/two input over the last axis with rank-one gamma matching its
    /// width; squares accumulate in f64, then mean and inverse-root scale use f32.
    /// MIR validation and device-plan construction check their respective axis/peer facts.
    TensorRmsNorm,
    /// Consecutive-pair rotary position embedding (`rope` with the default
    /// `via interleaved` layout): pairs `(x[2k], x[2k + 1])`. Operands `[x, position, dim, rope_table]` include an explicit
    /// `[rows, dim / 2, 3]` table of angle/cosine/sine entries, where rows is the product
    /// of leading extents. The table supplies the rotation; this category supplies no
    /// frequency base. In the runner, position is checked as an integer but does not
    /// index the table. `dim` must be positive, even, and no larger than the last-axis
    /// extent; later elements are preserved.
    TensorRope,
    /// Half-pair rotary embedding (`rope` with `<via half>`): pairs
    /// `(x[k], x[k + dim / 2])`. Uses the same `[x, position, dim, rope_table]`
    /// operands and table requirements as [`Self::TensorRope`]; only the pairing
    /// changes. The retired `.rope_half` spelling selects this operation.
    TensorRopeHalf,
    /// Row gather over the first axis (`gather`): `table[V, D]` and `ids[T]` produce
    /// `[T, D]`, preserving repeated and out-of-order IDs. Operands are `[table, ids]`,
    /// with an optional trailing GGML type-ID operand for packed device plans. The
    /// interpreter implements only the two-operand form and reports invalid row IDs as
    /// errors. This is a shape transform, not an element read or slice; device-plan
    /// admission and bounds behavior are defined by their own consumers.
    TensorGather,
    /// Zero-initialized row scatter-add used by gather's reverse-mode derivative.
    /// Operands `[ids, updates]` have rank-one `u32` IDs of length T and rank-two numeric
    /// updates `[T, D]`; the result type supplies `[V, D]` and must preserve the update
    /// element type. Repeated IDs accumulate into the implicit zero-filled destination,
    /// and untouched rows remain zero. Invalid row IDs are runner errors, not clamps.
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
    ///
    /// Scheduled for removal with its trailing GGML type-id: no compression
    /// format stays in the compiler, and the packed recipe leaves once a
    /// measured Gradus replacement runs within the campaign bound. No new
    /// packed layout, recipe or type id is admitted until then.
    TensorQuantizedMatMul,
    /// Grouped/segmented packed GEMM over rank-3 expert slices. Trailing
    /// GGML type-id const (`[left, right, layout_id]`).
    ///
    /// Scheduled for removal with its trailing GGML type-id: no compression
    /// format stays in the compiler, and the packed recipe leaves once a
    /// measured Gradus replacement runs within the campaign bound. No new
    /// packed layout, recipe or type id is admitted until then.
    TensorGroupedMatMul,
    /// Head-batched attention. Checked uncached causal `.attention` (same
    /// spelling in both locales) reaches this fused path. Internal device-plan
    /// forms also use this vocabulary. The receiver is the query tensor; the
    /// uncached form takes key and value peers plus an explicit f32 `scale`, the
    /// cached form adds `valid_len` and `query_pos` cursors. Its
    /// `<via full | causal>` policy selects the mask mode
    /// (`BuiltinAttentionPolicy`); `full` and an omitted policy fail closed.
    /// GQA group/head mapping is inferred from the operand shapes; rope and
    /// QK-norm remain separate pre-attention steps. The target-neutral
    /// contract resolves explicit group/head axes, strides, dispatch, and
    /// layout. Tensor peers are followed by shape/layout constants;
    /// cache-aware projections may add rope, bias, cache, and cursor
    /// operands.
    TensorBatchedAttention,
    /// Hybrid SSM conv1d. Trailing GGML type-id const (`[input, kernel,
    /// layout_id]`).
    ///
    /// Scheduled for removal with its trailing GGML type-id: no compression
    /// format stays in the compiler, and the packed recipe leaves once a
    /// measured Gradus replacement runs within the campaign bound. No new
    /// packed layout, recipe or type id is admitted until then.
    TensorSsmConv1d,
    /// Hybrid SSM linear-recurrence scan / state update. Trailing GGML
    /// type-id const (`[input, layout_id]`).
    ///
    /// Scheduled for removal with its trailing GGML type-id: no compression
    /// format stays in the compiler, and the packed recipe leaves once a
    /// measured Gradus replacement runs within the campaign bound. No new
    /// packed layout, recipe or type id is admitted until then.
    TensorSsmScan,
    /// Elementwise quotient of two tensors or a tensor and a scalar
    /// (`divisa`), the scalar broadcasting.
    TensorDiv,
    /// Elementwise negation of a tensor (`nega`).
    TensorNeg,
    /// Unary tensor lift of the payload [`MirMathFunction`], producing the receiver's
    /// shape. The runner evaluates floating elements with IEEE math (domain misses can
    /// yield NaN and overflow infinity), then applies result-element storage conversion.
    /// Integer `Abs` remains exact or reports overflow. This collection identity is distinct
    /// from MIR unary `Exp`/`Sqrt`/`Log`, whose device-domain checks are separate.
    TensorMath(MirMathFunction),
    /// Unary scalar-float call selected by the payload [`MirMathFunction`], using the
    /// same mathematical function as the tensor lift. The runner evaluates in f64 and
    /// rounds to the declared floating width; domain misses can yield NaN and overflow
    /// infinity. Catalog-produced scalar `abs` uses [`Self::Absolute`] instead, although
    /// this public enum does not itself prevent constructing `ScalarMath(Abs)`.
    ScalarMath(MirMathFunction),
    /// Gaussian Error Linear Unit using the tanh approximation:
    /// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
    /// One tensor operand produces an elementwise result of the same shape; this is not
    /// the exact error-function formulation, and no approximation-error bound is checked here.
    TensorGelu,
    /// Rectified linear unit: max(0, x), elementwise unary activation on tensor
    /// values. All finite inputs valid; no domain constraints.
    TensorRelu,
    /// Numerically stabilized softmax:
    /// `exp(x_i - max(x)) / sum(exp(x_j - max(x)))`, with one tensor operand.
    /// The runner normalizes each last-axis row of positive-rank, positive-extent input;
    /// leading axes form batches. Device recipe admission is separate from this identity.
    TensorSoftmax,
    /// Transpose (`transpone`): a view of the receiver with the last two
    /// axes and their strides exchanged; rank < 2 passes the shape through.
    TensorTranspose,
    /// Categorical cross-entropy loss: operands `[logits, targets]` yield a scalar loss.
    /// The runner requires matching positive rank-one/two shapes and averages
    /// `-sum(target * ((logit - row_max) - ln(sum(exp(logit - row_max)))))`
    /// by batch rows, without an epsilon bias.
    TensorCruxEntropia,
    /// Integer-target cross-entropy loss: operands `[logits, ids]` or
    /// `[logits, ids, weights]` yield a scalar loss. `ids` is a rank-one
    /// `i32`/`u32` class-ID tensor whose length is the logits batch; the optional
    /// rank-one `weights` hold one row weight per batch row. No dense target
    /// is materialized: the loss is the weighted mean of
    /// `logsumexp(logits_b) - logits[b, id_b]` over rows of positive weight.
    TensorCruxEntropiaInteger,
    /// Logits-only VJP of integer cross-entropy, with a trailing scalar upstream.
    TensorCruxEntropiaIntegerVjp,
    /// Number of nonzero entries in a sparse tensor; the runner counts nonzero logical
    /// cells in its dense backing representation, not separately stored sparse metadata.
    SparseNonzeroCount,
    /// Dense representation of a sparse tensor with unchanged element type and shape.
    /// The runner already uses a dense carrier and shares its storage rather than copying.
    SparseDensify,
    /// Read a sparse coordinate, returning the element zero when absent.
    SparseGet,
    /// Store or remove a sparse coordinate; storing zero removes it.
    SparseSet,
    /// Intersection of two `intervallum` bounds (`inter`), as an option; `nihil` when
    /// the bounds do not overlap. The runner discards input steps in the resulting interval.
    IntervalIntersect,
    /// Union of two `intervallum` bounds (`union`), as an option: `nihil` when a gap
    /// prevents representation by one interval. The runner discards input steps when
    /// constructing the merged bounds.
    IntervalUnion,
    /// Number of members of an `intervallum` (`longitudo`), honoring its
    /// step and end inclusivity.
    IntervalLength,
    /// Whether a value lies inside an `intervallum` (`continet`).
    IntervalContains,
    /// Clamp a value into an `intervallum`'s bounds (`coercere`); operands are
    /// `[value, interval]`, unlike the interval-receiver membership operation. The runner
    /// ignores step and leaves a value unchanged for an empty integer window. Its inclusive
    /// floating-bound path uses `f64::clamp`, which can panic for NaN or reversed bounds.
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
    /// Character cursor from `ascii.cursor()` or `textus.cursor()`, with element type
    /// `littera`. The runner snapshots characters into one array; it does not allocate
    /// a separate slice on each cursor step.
    CordCursor,
    /// Zero-copy tensor broadcast view: operands `[source, target_shape]`, with one
    /// shape-list or tensor-shape witness, not one operand per extent. Axes map in order;
    /// inserted or stretched size-one axes use zero strides.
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
    /// Quadrant-aware arctangent of two float operands (`atan2`,
    /// en `atan2`): operands `[y, x]` give the angle of the point `(x, y)` in
    /// `[-π, π]`, signed zeros and infinities as IEEE `atan2`.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirCollectionOp` variants in FMIR artifacts.
    Atan2,
    /// The Euclidean two-operand hypotenuse (`hypot`, en `hypot`): operands
    /// `[y, x]` give `sqrt(y² + x²)` without intermediate overflow or
    /// underflow, as IEEE/libm `hypot`. Appended to preserve the postcard
    /// discriminants of preceding `MirCollectionOp` variants in FMIR artifacts.
    Hypot,
    /// Binary tensor lift of the payload [`MirBinaryMathFunction`], consuming two
    /// tensor operands of equal shape — no broadcasting — and producing the receiver's
    /// shape. The runner evaluates floating elements with IEEE math (domain misses can
    /// yield NaN and overflow infinity), then applies result-element storage conversion.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirCollectionOp` variants in FMIR artifacts.
    TensorMath2(MirBinaryMathFunction),
    /// Scalar binary exponent scaling (`x.ldexp(k)`): operands `[float_x, int_k]`
    /// compute mathematical `x * 2^k` rounded once to the receiver's binary float format.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirCollectionOp` variants in FMIR artifacts.
    Ldexp,
    /// Tensor binary exponent scaling (`t.ldexp(k)`): operands `[float_tensor, int_or_int_tensor]`
    /// compute elementwise `x * 2^k` rounded once to the receiver's element float format,
    /// admitting either a scalar integer exponent or an equal-shape integer tensor.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirCollectionOp` variants in FMIR artifacts.
    TensorLdexp,
    /// Checked, read-only, source-bound zero-copy byte view
    /// (`sectio<magnitudo N>(off)`): operands `[receiver, offset]`, where the receiver is a
    /// byte list. The static length `N` stays in the result type (`ref list<b8, size N>`), so
    /// no watermark or allocation describes it at run time. Failable: an offset below zero or
    /// a window past the receiver's end takes the alternate exit instead of clamping. The
    /// result aliases the receiver's own storage; no byte copy is made. Appended to preserve
    /// the postcard discriminants of preceding `MirCollectionOp` variants in FMIR artifacts.
    ByteView,
    /// Prevalidated zero-copy sized byte-view constructor emitted only from the
    /// MIR-checked `push_byte_view_helper` success block.
    ByteViewChecked,
    /// Whether the receiver is a strict subset of the argument `copia` (`subset`):
    /// every element of the receiver lies in the argument and
    /// `receiver.length() < argument.length()`. Appended to preserve the postcard
    /// discriminants of preceding `MirCollectionOp` variants in FMIR artifacts.
    IsStrictSubset,
    /// Whether the receiver is a strict superset of the argument `copia` (`supset`):
    /// every element of the argument lies in the receiver and
    /// `receiver.length() > argument.length()`. Appended to preserve the postcard
    /// discriminants of preceding `MirCollectionOp` variants in FMIR artifacts.
    IsStrictSuperset,
    /// Scalar fused multiply-add (`a.fma(b, c)`): operands `[a, b, c]` compute
    /// `a * b + c` with a single rounding in the receiver's binary float format.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirCollectionOp` variants in FMIR artifacts.
    Fma,
    /// Elementwise tensor fused multiply-add (`a.fma(b, c)`): operands `[a, b, c]`
    /// (three equal-shape float tensors) compute elementwise `a * b + c` with a
    /// single rounding in the element's binary float format. Appended to preserve
    /// the postcard discriminants of preceding `MirCollectionOp` variants in FMIR
    /// artifacts.
    TensorFma,
    /// Static-axis gather: `[receiver, ids, axis]`.
    TensorIndexedGather,
    /// Static-axis scatter: `[destination, ids, updates, axis, policy]`. Policy is
    /// 0 for overwrite, 1 for sum, 2 for product, 3 for max, and 4 for min.
    TensorIndexedScatter,
    /// Character-indexed text search: [text, needle, offset], returning an optional index.
    /// A negative or past-end offset returns absence.
    Find,
    /// Linear join of a `lista<textus>` with a separator (`conglutina`): operands
    /// `[receiver, separator]`. The pieces are concatenated in list order with the
    /// separator between neighbours and none at either end; an empty list yields the
    /// empty text and an empty separator concatenates the pieces directly. The result
    /// is built in one pass, so its cost is `O(total_len)` rather than the quadratic
    /// cost of folding pair concatenations. Appended to preserve the postcard
    /// discriminants of preceding `MirCollectionOp` variants in FMIR artifacts.
    Join,
    /// Stable permutation of list indices ordered by their elements (`argsort`):
    /// operands `[receiver, descending]`; result `lista<numerus>`. Equal elements keep
    /// source order in both directions. Appended to preserve earlier postcard
    /// discriminants.
    Argsort,
    /// Stable top-`k` selection (`topk`): operands `[receiver, k, descending]`;
    /// result `iuncta<lista<T>, lista<numerus>>`. Equal elements keep source order
    /// in both directions, and `k` is clamped to the receiver's length. Appended to
    /// preserve earlier postcard discriminants.
    TopK,
    /// Scalar circular pair `[sin(x), cos(x)]`, with one range reduction.
    SinCos,
    /// Priority insertion into a heap. A bounded insertion must be capacity-checked first.
    HeapPush,
    /// Remove the heap's priority element, returning none if empty.
    HeapPop,
    /// Read the heap's priority element without mutation, returning none if empty.
    HeapPeek,
    /// Whether the bounded heap has no room for another element.
    HeapIsFull,
    /// Stable f32 tensor log-sum-exp over `[input, axis]`, with that axis removed.
    TensorLogSumExp,
    /// Reverse rule over `[original_input, reduced_upstream, axis]`, returning the original shape.
    TensorLogSumExpVjp,
    /// Allocating axis concatenation of two or more peer tensors. Operands
    /// `[axis, p0, …, pN]` (`N ≥ 1`): `axis` is a zero-based integer constant below the
    /// common rank. Peers share one rank and element type and agree on every other extent;
    /// the runner checks that before allocating. The result is fresh row-major storage with
    /// the checked sum of the peer extents on `axis`, peers copied in operand order within
    /// each outer slab. Zero-width peers are valid.
    ///
    /// Appended after `TensorLogSumExpVjp` so existing FMIR postcard discriminants never move.
    TensorConcat,
    /// Allocating per-input slice of an axis concatenation's cotangent. Operands
    /// `[axis, index, dy, p0, …, pN]`: `axis` and `index` are integer constants, the peers
    /// witness the concatenated axis widths (their sum is `dy`'s extent on `axis`), and the
    /// result copies `dy`'s half-open window `[sum(p0..p[index]), + p[index])` along `axis`
    /// into fresh row-major storage, keeping every other dimension.
    ///
    /// Appended after `TensorConcat` so existing FMIR postcard discriminants never move.
    TensorSliceAxis,
    /// The ruled direct encode `buf ⇇ (val ↦ list<b8, [K]> via le|be)`: operands
    /// `[receiver, scalar]` write the scalar's fixed-width encoded bytes, `big`
    /// selecting the byte order, straight onto a dynamic `list<b8>` receiver's grow
    /// end. The scalar operand's type fixes the width (2, 4 or 8 bytes), its
    /// signedness and whether it is a float; the result is `vacuum`. No intermediate
    /// encoded list exists: the consumer encodes each byte as it appends it, and a
    /// dynamic append never fails. Appended to preserve the postcard discriminants of
    /// preceding `MirCollectionOp` variants in FMIR artifacts.
    AppendEncodedBytes { big: bool },
    /// Contiguous leading-axis window copy-into (`base[i] ⇇ src`,
    /// `base.view<T>() ⇇ src`): operands `[base, leading index, leading extent, source]`,
    /// result `vacuum`. The window starts at the flat row-major offset of `leading index`
    /// and spans `leading extent` rows of `base`; the source's logical elements are written
    /// through `base`'s existing storage, preserving its identity. A window that does not
    /// lie inside `base`, or a source longer than the window, fails at runtime.
    ///
    /// Appended after `AppendEncodedBytes` so existing FMIR postcard discriminants never move.
    TensorSliceView,
    /// Per-slice top-`k` selection along one compile-time tensor axis (`topk<size K[, via asc|desc]>([axis k])`):
    /// operands `[receiver, k, axis, descending]` where `k` (`>= 0`), `axis` (`0 <= axis < rank`),
    /// and `descending` (`bool`) are resolved compile-time constants. Returns the ordered tuple
    /// `[values, indices]` with identical rank and extents except the selected extent replaced by `k`;
    /// values preserve the receiver's element type and indices are zero-based `u32` axis-local
    /// coordinates. NaNs follow all numeric values in both directions, and ties (including signed
    /// zeros and NaN ties) favor the lower source axis coordinate.
    ///
    /// Appended after `TensorSliceView` so existing FMIR postcard discriminants never move.
    TensorTopk,
    /// Suffix slice of a text/ASCII value (`s.slice(start, s.length())` -> `s[start..]`)
    /// with operands `[text_receiver, start]` returning `textus`.
    ///
    /// Appended after `TensorTopk` so existing FMIR postcard discriminants never move.
    SliceFrom,
    /// Direct byte-offset slice of a statically-known ASCII receiver with operands
    /// `[ascii_receiver, start, end]` returning `textus`.
    ///
    /// Appended after `SliceFrom` so existing FMIR postcard discriminants never move.
    TextSliceBytes,
    /// Byte length in O(1) of a statically-known ASCII receiver with operand
    /// `[ascii_receiver]` returning `numerus`.
    ///
    /// Appended after `TextSliceBytes` so existing FMIR postcard discriminants never move.
    TextByteLen,
    /// Kernel-only checked zero-copy rank-1 contiguous tensor slice load into a register vector:
    /// operands `[base, offset, extent]` where `base` is rank-1 `tensor<T, [M]>`, `offset` is an
    /// integer, and `extent` is a compile-time constant in `{2, 3, 4}`. Returns `vector<T, [extent]>`.
    ///
    /// Appended after `TextByteLen` so existing FMIR postcard discriminants never move.
    TensorSliceVectorLoad,
    /// Kernel-only checked zero-copy register vector store into a rank-1 contiguous tensor slice:
    /// operands `[base, offset, extent, value]` where `base` is rank-1 `tensor<T, [M]>`, `offset`
    /// is an integer, `extent` is a compile-time constant in `{2, 3, 4}`, and `value` is
    /// `vector<T, [extent]>`. Returns `vacuum`.
    ///
    /// Appended after `TensorSliceVectorLoad` so existing FMIR postcard discriminants never move.
    TensorSliceVectorStore,
}

/// Identity of a binary math function lifted over equal-shape tensors.
///
/// The payload of [`MirCollectionOp::TensorMath2`] chooses the function; the
/// surrounding call supplies two tensor operands and the result type. Both members
/// are float-only: integer elements are refused before lowering, like the
/// transcendental members of [`MirMathFunction`]. In the runner, floating evaluation
/// uses Rust f64 math functions followed by result-storage conversion; domain misses
/// yield IEEE values such as NaN, not an error returned by this vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirBinaryMathFunction {
    /// `atan2`: quadrant-aware arctangent of two float operands: the angle of the
    /// point `(x, y)` in `[-π, π]`, signed zeros and infinities as IEEE `atan2`.
    Atan2,
    /// `hypot`: the Euclidean two-operand hypotenuse `sqrt(y² + x²)` without
    /// intermediate overflow or underflow, as IEEE/libm `hypot`.
    Hypot,
}

impl MirBinaryMathFunction {
    /// Lowercase diagnostic/runtime label, not the canonical catalog key.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Atan2 => "atan2",
            Self::Hypot => "hypot",
        }
    }
}

/// Identity of a unary math function shared by scalar-float methods and tensor lifts.
///
/// The payload of [`MirCollectionOp::TensorMath`] or [`MirCollectionOp::ScalarMath`] chooses
/// the function; the surrounding call supplies operands and result type. Scalar absolute value
/// instead uses [`MirCollectionOp::Absolute`]. [`Self::float_only`] expresses the element
/// restriction, but this enum cannot check it. In the runner, floating evaluation uses Rust f64
/// math functions followed by result-storage conversion; domain misses yield IEEE values such
/// as NaN, not an error returned by this vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirMathFunction {
    /// `abs`: magnitude. Integer elements are exact.
    Abs,
    /// `sqrt`: square root. `sqrt(x < 0)` is NaN.
    Sqrt,
    /// `cbrt`: real cube root, including negative inputs;
    /// `cbrt(-8.0)` is `-2.0`, unlike a fractional-power approximation.
    Cbrt,
    /// `exp`: `e^x`. Overflow is infinity.
    Exp,
    /// `ln`: natural logarithm. `ln(0)` is `-inf`,
    /// `ln(x < 0)` is NaN.
    Ln,
    /// `log10`: base-10 logarithm; zero gives negative
    /// infinity and negative inputs give NaN.
    Log10,
    /// `sin`: sine of an angle in radians. The trigonometric family keeps the
    /// standard math names as its canonical keys, as `matmul` and `norm` do;
    /// every locale pack uses the standard spelling (operator ruling).
    Sin,
    /// `cos`: cosine of an angle in radians.
    Cos,
    /// `tan`: tangent of an angle in radians.
    Tan,
    /// `asin`: arcsine: the angle in `[-π/2, π/2]` whose sine is the operand. `|x| > 1` is NaN.
    Asin,
    /// `acos`: arccosine: the angle in `[0, π]` whose cosine is the operand. `|x| > 1` is NaN.
    Acos,
    /// `atan`: arctangent: the angle in `(-π/2, π/2)` whose tangent is the operand.
    Atan,
    /// `sinh`: hyperbolic sine. Overflow is infinity.
    Sinh,
    /// `cosh`: hyperbolic cosine. Overflow is infinity.
    Cosh,
    /// `tanh`: hyperbolic tangent, in `[-1, 1]`.
    Tanh,
    /// `asinh`: inverse hyperbolic sine.
    Asinh,
    /// `acosh`: inverse hyperbolic cosine. `x < 1` is NaN.
    Acosh,
    /// `atanh`: inverse hyperbolic tangent. `|x| = 1` is ±infinity and `|x| > 1` is NaN.
    Atanh,
    /// `exp2`: `2^x`. Overflow is infinity; `exp2(-inf)` is `0`.
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirMathFunction` variants in FMIR artifacts.
    Exp2,
    /// `log2`: base-2 logarithm. `log2(0)` is `-inf` and `log2(x < 0)` is NaN.
    Log2,
    /// `expm1`: `e^x - 1` computed as the libm `expm1`, exact near zero;
    /// `expm1(-inf)` is `-1` and overflow is infinity.
    Expm1,
    /// `log1p`: `ln(1 + x)` computed as the libm `log1p`, exact near zero;
    /// `log1p(-1)` is `-inf` and `log1p(x < -1)` is NaN.
    Log1p,
    /// `rsqrt`: reciprocal square root, `1 / sqrt(x)`. `rsqrt(0)` is
    /// `+inf`, `rsqrt(x < 0)` is NaN. Appended to preserve the postcard
    /// discriminants of preceding `MirMathFunction` variants in FMIR artifacts.
    Rsqrt,
    /// `sign`: signum (`-1`, `+1` by sign bit including `-0.0 -> -1.0`, `NaN -> NaN`).
    /// Appended to preserve the postcard discriminants of preceding
    /// `MirMathFunction` variants in FMIR artifacts.
    Sign,
    /// `floor`: elementwise largest integer not greater than `x`, kept as float.
    Floor,
    /// `ceiling`: elementwise smallest integer not less than `x`, kept as float.
    Ceiling,
    /// `round`: elementwise nearest integer, ties to even, kept as float.
    Round,
    /// `truncate`: elementwise integer part toward zero, kept as float.
    Truncate,
}

impl MirMathFunction {
    /// Every tensor-lifted function once, in catalog order.
    ///
    /// [`Self::from_latin_name`] searches this list. Keep it exhaustive with the enum;
    /// `radix-intrinsics/src/tensor_math_test.rs` checks it against the separately declared
    /// catalog rows, rather than generating those rows here.
    pub const ALL: [Self; 28] = [
        Self::Abs,
        Self::Sqrt,
        Self::Cbrt,
        Self::Exp,
        Self::Ln,
        Self::Log10,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Asin,
        Self::Acos,
        Self::Atan,
        Self::Sinh,
        Self::Cosh,
        Self::Tanh,
        Self::Asinh,
        Self::Acosh,
        Self::Atanh,
        Self::Exp2,
        Self::Log2,
        Self::Expm1,
        Self::Log1p,
        Self::Rsqrt,
        Self::Sign,
        Self::Floor,
        Self::Ceiling,
        Self::Round,
        Self::Truncate,
    ];

    /// Lowercase diagnostic/runtime label, not the canonical catalog key.
    ///
    /// For example, natural logarithm is `"ln"` both here and in
    /// [`Self::latin_name`]. This query neither parses names nor selects a locale.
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
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::Asinh => "asinh",
            Self::Acosh => "acosh",
            Self::Atanh => "atanh",
            Self::Exp2 => "exp2",
            Self::Log2 => "log2",
            Self::Expm1 => "expm1",
            Self::Log1p => "log1p",
            Self::Rsqrt => "rsqrt",
            Self::Sign => "sign",
            Self::Floor => "floor",
            Self::Ceiling => "ceiling",
            Self::Round => "round",
            Self::Truncate => "truncate",
        }
    }

    /// Canonical catalog key used by the intrinsic catalog.
    ///
    /// This is the inverse spelling of [`Self::from_latin_name`], not a reader-locale alias.
    #[must_use]
    pub const fn latin_name(self) -> &'static str {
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
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Sinh => "sinh",
            Self::Cosh => "cosh",
            Self::Tanh => "tanh",
            Self::Asinh => "asinh",
            Self::Acosh => "acosh",
            Self::Atanh => "atanh",
            Self::Exp2 => "exp2",
            Self::Log2 => "log2",
            Self::Expm1 => "expm1",
            Self::Log1p => "log1p",
            Self::Rsqrt => "rsqrt",
            Self::Sign => "sign",
            Self::Floor => "floor",
            Self::Ceiling => "ceiling",
            Self::Round => "round",
            Self::Truncate => "truncate",
        }
    }

    /// Resolve an exact canonical catalog key to its function identity.
    ///
    /// Returns `None` for unknown names, empty input, or differently cased keys;
    /// no trimming, normalization, or locale-alias lookup is performed.
    #[must_use]
    pub fn from_latin_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|function| function.latin_name() == name)
    }

    /// Scalar-float method set for [`MirCollectionOp::ScalarMath`], in catalog order.
    ///
    /// This is deliberately [`Self::ALL`] minus `Abs` and the five shaped-only
    /// sign/rounding functions (`Sign`, `Floor`, `Ceiling`, `Round`, `Truncate`):
    /// scalar absolute value and sign use the shared numeric [`MirCollectionOp::Absolute`] /
    /// [`MirCollectionOp::Signum`] operations, and scalar rounding uses the uncommitted
    /// whole-number [`MirCollectionOp::Floor`] / `Ceiling` / `Round` / `Truncate` rows.
    /// The list describes admitted catalog rows, not a restriction enforced by constructing
    /// an enum payload.
    pub const SCALAR: [Self; 22] = [
        Self::Sqrt,
        Self::Cbrt,
        Self::Exp,
        Self::Ln,
        Self::Log10,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Asin,
        Self::Acos,
        Self::Atan,
        Self::Sinh,
        Self::Cosh,
        Self::Tanh,
        Self::Asinh,
        Self::Acosh,
        Self::Atanh,
        Self::Exp2,
        Self::Log2,
        Self::Expm1,
        Self::Log1p,
        Self::Rsqrt,
    ];

    /// Whether this function requires floating-point elements rather than also accepting
    /// integers. Only `Abs` returns false; the query does not inspect an actual operand type.
    #[must_use]
    pub const fn float_only(self) -> bool {
        !matches!(self, Self::Abs)
    }
}

impl MirCollectionOp {
    /// Whether this is either rotary-embedding identity, [`Self::TensorRope`] or
    /// [`Self::TensorRopeHalf`]. Both use `[x, position, dim, rope_table]`; the variant
    /// selects adjacent-pair versus half-pair rotation. No operand, shape, or target-support
    /// check is performed.
    #[must_use]
    pub const fn is_rope(self) -> bool {
        matches!(self, Self::TensorRope | Self::TensorRopeHalf)
    }
}

/// Owned explanation of a target-classification rejection or an observed runner failure.
///
/// Structural classifiers in `radix-mir-clif` distinguish unsupported operations, missing facts,
/// and policy refusals. Runner execution classifiers may also use this carrier for errors,
/// limits, and caught unexpected panics. A gap therefore needs
/// its producer's context: it is not necessarily proof that emission is impossible.
///
/// Every variant has two public fields: `shape` owns the human-readable construct or outcome
/// description; `slug` borrows a static machine-filter key. Constructors accept arbitrary
/// strings, including empty ones. Producers choose slug conventions; a slug need not be the
/// variant name in kebab-case (for example, `clif-subset`). Nothing here validates, deduplicates,
/// formats, emits a diagnostic, or catches a panic. [`Self::RuntimePanic`] is a defect signal,
/// not an ordinary unsupported-program verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CapabilityGap {
    /// An operation outside the target's implemented subset; execution classification also
    /// uses this category for runner errors and imposed limits.
    ///
    /// Fields: `shape` describes the unsupported construct or observed stop; `slug` is the
    /// producer's static subset/error/limit key, not necessarily the default category slug.
    UnsupportedMirShape { shape: String, slug: &'static str },
    /// A required representation fact is missing or unresolved, such as an unresolved type
    /// or unavailable layout. Widening instruction coverage alone does not supply that fact.
    ///
    /// Fields: `shape` describes the unresolved representation; `slug` is its static filter key.
    MissingLayoutFact { shape: String, slug: &'static str },
    /// A required call/function ABI fact is unavailable, such as a missing callable definition.
    ///
    /// Fields: `shape` describes the missing call contract; `slug` is its static filter key.
    MissingAbiFact { shape: String, slug: &'static str },
    /// A runtime-helper family lacks the boundary classification needed by the consumer,
    /// such as whether the call belongs to core semantics or host integration.
    ///
    /// Fields: `shape` describes the unclassified boundary; `slug` is its static filter key.
    MissingRuntimeBoundary { shape: String, slug: &'static str },
    /// Deliberate target-policy refusal, or an intentional non-success host outcome reported
    /// by execution classification. More emitter coverage need not change the verdict.
    ///
    /// Fields: `shape` describes the refused construct or outcome; `slug` is the static policy key.
    TargetPolicyRejection { shape: String, slug: &'static str },
    /// Unexpected panic caught by execution classification, distinct from its typed host traps.
    /// Treat this as a failed observation, never as ordinary lack of target capability. Only
    /// caught unwinds can be represented; this carrier does not recover an aborting process.
    ///
    /// Fields: `shape` owns the panic description; `slug` is the static defect-category key.
    RuntimePanic { shape: String, slug: &'static str },
}

/// Outcome reported by a MIR consumer's structural or execution classifier.
///
/// Structural `Capable` means that classifier found no gap in the scope it inspected, not that
/// MIR is validated or emission/execution must succeed. The runner's execution classifier uses
/// the same value for successful completion of one observed run. Interpret either verdict with
/// the producer's scope, policies, host, and limits; this enum itself performs no checks.
///
/// Rejection payloads preserve the producer's order and duplicates. Current classifiers return
/// nonempty rejected vectors, but public construction also permits `Rejected(Vec::new())`: it
/// remains rejected even though [`Self::first_gap`] and [`Self::gaps`] expose no explanations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lowerability {
    /// No gap found, or one observed run completed successfully, according to the producing
    /// classifier. This is not a validation token, target-availability flag, or execution proof
    /// for unobserved paths and inputs.
    Capable,
    /// Owned gap vector in producer order; diagnostics commonly use its first entry as the
    /// primary explanation. An empty vector is representable and is still a rejection; no
    /// sorting, deduplication, or nonempty check occurs here.
    Rejected(Vec<CapabilityGap>),
}

impl CapabilityGap {
    /// Borrow the stored human-readable construct or outcome description without formatting.
    ///
    /// Returns exactly `shape`, including an empty string if supplied. Diagnostic producers may
    /// add a target prefix; this accessor neither localizes nor normalizes the text.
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

    /// Return the producer-supplied static key for machine classification and filtering.
    ///
    /// This is exactly the stored `slug`, not a key derived from the variant. Canonical spelling
    /// and category consistency are producer obligations, not enforced by this accessor.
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

    /// Conventional key for catch-all unsupported MIR shapes, including emitter refusals not
    /// enumerated by a preflight. This is available to producers, not installed automatically:
    /// [`Self::UnsupportedMirShape`] can carry another static key.
    pub const UNSUPPORTED_MIR_SHAPE_SLUG: &'static str = "unsupported-mir-shape";
}

impl Lowerability {
    /// Whether this value is exactly [`Self::Capable`]. A rejected empty vector is false;
    /// the presence or absence of gap text does not determine the verdict.
    #[must_use]
    pub fn is_capable(&self) -> bool {
        matches!(self, Self::Capable)
    }

    /// Borrow the first gap in producer order, commonly the primary diagnostic explanation.
    ///
    /// Returns `None` for both [`Self::Capable`] and an empty [`Self::Rejected`] payload;
    /// use [`Self::is_capable`] to distinguish them.
    #[must_use]
    pub fn first_gap(&self) -> Option<&CapabilityGap> {
        match self {
            Self::Capable => None,
            Self::Rejected(gaps) => gaps.first(),
        }
    }

    /// Borrow all rejected gaps without sorting, deduplicating, or cloning them.
    ///
    /// Returns an empty slice for [`Self::Capable`] or an empty [`Self::Rejected`] payload;
    /// an empty slice alone is not evidence of capability.
    #[must_use]
    pub fn gaps(&self) -> &[CapabilityGap] {
        match self {
            Self::Capable => &[],
            Self::Rejected(gaps) => gaps.as_slice(),
        }
    }
}

/// Closed kernel-provider module identity, not a device-kernel lowering mode.
///
/// `radix-mir` carries this value in `MirProviderKind::Kernel` inside serialized provider
/// metadata. Variant/schema changes therefore require compatibility review by MIR image
/// producers and consumers; changing [`Self::name`] is a separate manifest-key change.
///
/// The current manifest in `radix-semantic/src/kernel/manifest.rs` has no active rows. These
/// retained coordinates do not establish that an authored `faber:` import resolves, a verb
/// exists, or a host implementation is available. This enum does not load or register providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelModule {
    /// The retained `solum` coordinate, spelled `faber:solum` in kernel paths.
    #[serde(rename = "Solum")]
    Filesystem,
    /// The retained `processus` coordinate, spelled `faber:processus` in kernel paths.
    #[serde(rename = "Processus")]
    Process,
    /// The retained `aleator` coordinate, spelled `faber:aleator` in kernel paths.
    #[serde(rename = "Aleator")]
    Random,
    /// The retained `json` coordinate, spelled `faber:json` in kernel paths.
    Json,
    /// The retained `consolum` coordinate, spelled `faber:consolum` in kernel paths.
    #[serde(rename = "Consolum")]
    Console,
    /// The retained `toml` coordinate, spelled `faber:toml` in kernel paths.
    Toml,
}

impl KernelModule {
    /// Canonical short manifest key, without the `faber:` prefix.
    ///
    /// The semantic manifest compares this spelling exactly, without normalization. Returning
    /// a key does not imply a matching active row; the current empty manifest finds no module.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Filesystem => "solum",
            Self::Process => "processus",
            Self::Random => "aleator",
            Self::Json => "json",
            Self::Console => "consolum",
            Self::Toml => "toml",
        }
    }
}

/// Scalar complex-number operation identity carried by `MirIntrinsic::Complex`.
///
/// Every variant evaluates on host carriers `(f64, f64)` and rounds its result component(s)
/// to the operand/destination component [`crate::FloatFormat`]. Appended as a distinct enum
/// so FMIR wire indices of existing intrinsics stay stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MirComplexOp {
    /// `a + b` → `complex<T>`.
    Add,
    /// `a - b` → `complex<T>`.
    Sub,
    /// `a * b` → `complex<T>`.
    Mul,
    /// `a / b` (`÷`) via guarded Baudin–Smith scaling → `complex<T>`.
    Div,
    /// `-a` → `complex<T>`.
    Neg,
    /// `a.conj()` → `complex<T>`.
    Conj,
    /// `a.abs()` (`hypot(re, im)`) → `T`.
    Abs,
    /// `a.exp()` → `complex<T>`.
    Exp,
    /// `a.ln()` → `complex<T>`.
    Ln,
    /// `a.sqrt()` → `complex<T>`.
    Sqrt,
    /// `a.sin()` → `complex<T>`.
    Sin,
    /// `a.cos()` → `complex<T>`.
    Cos,
    /// Exact componentwise equality (`≡`, `≅`, `=`) → `bivalens`.
    Eq,
    /// Exact componentwise inequality (`≢`, `≇`, `!=`) → `bivalens`.
    Ne,
    /// Fuzzy complex equality (`≈`) → `bivalens`.
    ApproxEq,
    /// Fuzzy complex inequality (`≉`) → `bivalens`.
    ApproxNe,
}

impl MirComplexOp {
    /// Stable diagnostic/dump name for the complex operation.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Add => "complex_add",
            Self::Sub => "complex_sub",
            Self::Mul => "complex_mul",
            Self::Div => "complex_div",
            Self::Neg => "complex_neg",
            Self::Conj => "complex_conj",
            Self::Abs => "complex_abs",
            Self::Exp => "complex_exp",
            Self::Ln => "complex_ln",
            Self::Sqrt => "complex_sqrt",
            Self::Sin => "complex_sin",
            Self::Cos => "complex_cos",
            Self::Eq => "complex_eq",
            Self::Ne => "complex_ne",
            Self::ApproxEq => "complex_approx_eq",
            Self::ApproxNe => "complex_approx_ne",
        }
    }

    /// Number of MIR operand arguments expected by this operation.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Neg
            | Self::Conj
            | Self::Abs
            | Self::Exp
            | Self::Ln
            | Self::Sqrt
            | Self::Sin
            | Self::Cos => 1,
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Eq
            | Self::Ne
            | Self::ApproxEq
            | Self::ApproxNe => 2,
        }
    }
}

#[cfg(test)]
#[path = "char_classification_test.rs"]
mod char_classification_test;

/// Single-word bit operation identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WordBitOp {
    /// Leading zero count.
    Clz,
    /// Trailing zero count.
    Ctz,
    /// Set-bit count.
    Ones,
    /// Rotate left.
    Rotl,
    /// Rotate right.
    Rotr,
    /// Swap bytes.
    Bswap,
    /// Reverse bits.
    Reverse,
}

impl WordBitOp {
    /// Stable display name for dumps, stats, and diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Clz => "clz",
            Self::Ctz => "ctz",
            Self::Ones => "ones",
            Self::Rotl => "rotl",
            Self::Rotr => "rotr",
            Self::Bswap => "bswap",
            Self::Reverse => "reverse",
        }
    }

    /// Expected argument count including the receiver.
    #[must_use]
    pub const fn arg_count(self) -> usize {
        match self {
            Self::Rotl | Self::Rotr => 2,
            Self::Clz | Self::Ctz | Self::Ones | Self::Bswap | Self::Reverse => 1,
        }
    }
}

/// The five built-in fault families, in declaration order.
///
/// Locale packs surface other reader spellings (en `ConversionFault` /
/// `ArithmeticFault`); these are the names used in resolver and HIR identities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FaultFamilyKind {
    /// Failed or unfittable conversion (`ConversioFault`).
    Conversio,
    /// Bound that does not address the collection (`IndexFault`).
    Index,
    /// Keyed or bounded collection broken in use (`MapFault`).
    Map,
    /// Range or interval that cannot yield members (`RangeFault`).
    Range,
    /// Integer arithmetic that cannot produce a value (`ArithmeticaFault`).
    Arithmetica,
}

impl FaultFamilyKind {
    /// Every family, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Conversio,
        Self::Index,
        Self::Map,
        Self::Range,
        Self::Arithmetica,
    ];

    /// Canonical Latin spelling (the registered union name).
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Conversio => "ConversioFault",
            Self::Index => "IndexFault",
            Self::Map => "MapFault",
            Self::Range => "RangeFault",
            Self::Arithmetica => "ArithmeticaFault",
        }
    }
}

/// Stable provider/package/module identity for portable file interfaces and locale projection.
///
/// This identity is independent of the consumer's local import binding and
/// therefore remains stable when a module is imported under another alias.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct InterfaceLibraryIdentity {
    /// Stable provider identifier, independent of a consumer's import alias.
    pub provider: String,
    /// Package component, or `None` when the provider has no package layer.
    pub package: Option<String>,
    /// Ordered module path components; empty identifies the provider/package root.
    pub module_path: Vec<String>,
}

impl InterfaceLibraryIdentity {
    /// Join provider, optional package, and module path with `::` for display.
    ///
    /// Components are neither escaped nor validated. An absent package contributes no component;
    /// this is a readable key, not a collision-resistant serialization of arbitrary strings.
    #[must_use]
    pub fn display_key(&self) -> String {
        std::iter::once(self.provider.as_str())
            .chain(self.package.as_deref())
            .chain(self.module_path.iter().map(String::as_str))
            .collect::<Vec<_>>()
            .join("::")
    }
}

/// Public member category used by locale projection rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceMemberKind {
    /// A top-level callable export.
    Function,
    /// A nominal declaration or type alias.
    Type,
    /// An exported constant.
    Const,
    /// A callable member of a type.
    Method,
    /// A named data member of a type.
    Field,
    /// A named enum or union alternative.
    Variant,
}

/// Identity-aware provenance for one top-level exported library member.
///
/// Consumed by the Faber source emitter to project canonical HIR/resolver
/// identities onto a target locale pack's `[[library_members]]` surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedLibraryMemberRef {
    /// Stable provider/package/module identity owning this export.
    pub identity: InterfaceLibraryIdentity,
    /// Public member category (`Function`, `Type`, `Const`).
    pub kind: InterfaceMemberKind,
    /// Canonical export name within `identity`.
    pub canonical: String,
}

/// Identity-aware provenance for imported library modules, top-level exports,
/// and imported nominal types in one analyzed module.
#[derive(Debug, Clone, Default)]
pub struct ImportedLibraryMembers {
    /// Lexical module bindings (`SymbolKind::Module`) mapped to their namespace
    /// symbol, distinguishing imported namespaces from same-named locals.
    pub module_bindings: handroll::FxHashMap<crate::DefId, radix_lexer::Symbol>,
    /// `(namespace_or_import_path, canonical_or_surface_member)` → top-level
    /// library export provenance.
    pub namespace_members:
        handroll::FxHashMap<(radix_lexer::Symbol, radix_lexer::Symbol), ImportedLibraryMemberRef>,
    /// Imported nominal `DefId` (struct, enum, interface) → `(identity, canonical_name)`.
    pub nominal_owners: handroll::FxHashMap<crate::DefId, (InterfaceLibraryIdentity, String)>,
}

/// Internal symbol for the Faber 1.x deprecated I/O console namespace.
pub const DEPRECATED_IO_CONSOLE_NAMESPACE: &str = "norma:console#deprecated-io";
