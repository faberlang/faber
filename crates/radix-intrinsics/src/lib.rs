//! Lookup and classification for compiler-owned intrinsic signatures.
//!
//! The catalog in `registry.rs` owns canonical method identities and signature recipes; this
//! file indexes those rows, maps semantic receiver types to families, and exposes lowering and
//! mutation classifications. Locale authorization, argument typing, diagnostics, and target
//! support checks belong to consumers, not to lookup here.
//!
//! Names must already be canonical catalog spellings, not reader-locale aliases. Value arity
//! excludes the receiver and explicit generics. Type-ID APIs require the matching type arena
//! and valid, acyclic alias/access-marker chains; plain-type APIs expect resolved payloads.
//! Results borrow immutable static rows. Most lookups return `None` for either a miss or an
//! ambiguous match; generic-arity lookup deliberately keeps the first catalog match.
//!
//! Lookup emits no diagnostics and does no file or process I/O. The only shared mutation is
//! lazy, thread-safe construction of in-memory indexes. A row establishes catalog membership,
//! not that a call has passed analysis or that a backend supports it. Follow
//! `radix-semantic/src/passes/typecheck/intrinsics.rs` for recipe interpretation,
//! `radix-mir-lower/src/lower/runtime.rs` for analyzed-HIR lowering, and
//! `radix-hir-c/src/list.rs` for an example source-emitter consumer.

mod registry;

/// Static catalog data and signature recipes, defined in `registry.rs`.
pub use registry::{
    CatalogGenericDefault, CatalogGenericParam, INDEXED_GATHER_ROW, INDEXED_SCATTER_ROW,
    INTRINSICS, IntrinsicId, IntrinsicLifecycle, IntrinsicMirKind, IntrinsicParamKind,
    IntrinsicReceiver, IntrinsicReturnKind, MethodIntrinsic, NAMESPACE_INTRINSICS,
    NamespaceIntrinsic, NamespaceReturnKind, SERMO_VIEW_METHODS, SermoViewKind, SermoViewMethod,
    TENSOR_CONSTRUCTOR_ENTRY,
};

use std::collections::HashMap;
use std::sync::OnceLock;

use radix_types::{MirAtomicOp, MirCollectionOp, Primitive, Type, TypeId, TypeTable};

/// Cache catalog positions by receiver and name without copying or replacing rows.
///
/// Buckets preserve catalog order and retain duplicates: lookup must distinguish an ambiguous
/// bucket from an absent one, and generic lookup must retain first-match semantics. Positions
/// are valid only in `INTRINSICS`; the `OnceLock` publishes a fully built, immutable index.
fn method_index() -> &'static HashMap<IntrinsicReceiver, HashMap<&'static str, Vec<usize>>> {
    static INDEX: OnceLock<HashMap<IntrinsicReceiver, HashMap<&'static str, Vec<usize>>>> =
        OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index: HashMap<IntrinsicReceiver, HashMap<&'static str, Vec<usize>>> =
            HashMap::new();
        for (position, entry) in INTRINSICS.iter().enumerate() {
            index
                .entry(entry.receiver)
                .or_default()
                .entry(entry.faber_name)
                .or_default()
                .push(position);
        }
        index
    })
}

/// Bucket positions for a `(receiver, name)` key, empty when unregistered.
fn method_positions(receiver: IntrinsicReceiver, method: &str) -> &'static [usize] {
    method_index()
        .get(&receiver)
        .and_then(|rows| rows.get(method))
        .map_or(&[], Vec::as_slice)
}

/// Cache namespace catalog positions with the same ordering and duplicate policy as methods.
///
/// Positions refer only to `NAMESPACE_INTRINSICS`. Initialization allocates once, independently
/// of the method index, and never mutates the catalog.
fn namespace_index() -> &'static HashMap<&'static str, HashMap<&'static str, Vec<usize>>> {
    static INDEX: OnceLock<HashMap<&'static str, HashMap<&'static str, Vec<usize>>>> =
        OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index: HashMap<&'static str, HashMap<&'static str, Vec<usize>>> = HashMap::new();
        for (position, entry) in NAMESPACE_INTRINSICS.iter().enumerate() {
            index
                .entry(entry.namespace)
                .or_default()
                .entry(entry.faber_name)
                .or_default()
                .push(position);
        }
        index
    })
}

/// Bucket positions for a `(namespace, name)` key, empty when unregistered.
fn namespace_positions(namespace: &str, method: &str) -> &'static [usize] {
    namespace_index()
        .get(namespace)
        .and_then(|rows| rows.get(method))
        .map_or(&[], Vec::as_slice)
}

/// Select a row only if exactly one bucket position passes `keep`.
///
/// Both zero and multiple matches return `None`; this refuses an ambiguous signature rather
/// than making catalog order decide it. Every bucket position must index the supplied catalog;
/// the index builders establish that invariant for production callers.
fn unique_bucket_row<'a, T>(
    bucket: &[usize],
    catalog: &'a [T],
    keep: impl Fn(&T) -> bool,
) -> Option<&'a T> {
    let mut found = None;
    for &position in bucket {
        let entry = &catalog[position];
        if keep(entry) {
            if found.is_some() {
                return None;
            }
            found = Some(entry);
        }
    }
    found
}

/// Select the first bucket position passing `keep`, or `None` if no position does.
///
/// Unlike unique lookup, duplicates do not invalidate a match. Bucket order must therefore
/// remain catalog order, and positions must be valid for the supplied catalog.
fn first_bucket_row<'a, T>(
    bucket: &[usize],
    catalog: &'a [T],
    keep: impl Fn(&T) -> bool,
) -> Option<&'a T> {
    bucket
        .iter()
        .map(|&position| &catalog[position])
        .find(|entry| keep(entry))
}

/// Find the unique method row matching a receiver family, canonical name, and value arity.
///
/// `arg_count` excludes the receiver and generics. Generic declarations do not participate in
/// this lookup: a generic row can be returned even before its arguments are bound. `None`
/// means no match or more than one match, including rows differing only in generic arity.
/// Use [`lookup_method_generic`] for an exact declared generic count. Success returns a
/// static signature recipe, not a checked call or an inferred return type.
#[must_use]
pub fn lookup_method(
    receiver: IntrinsicReceiver,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    unique_bucket_row(method_positions(receiver, method), INTRINSICS, |entry| {
        entry.arg_count == arg_count
    })
}

/// Find a receiver's unique row by canonical name, ignoring all arities.
///
/// Returns `None` for no row or for multiple rows with that name, regardless of how their
/// signatures differ. Typechecking uses this to recover a generic signature after an arity
/// miss so it can report that signature's diagnostic rather than an unknown method.
#[must_use]
pub fn lookup_method_named(
    receiver: IntrinsicReceiver,
    method: &str,
) -> Option<&'static MethodIntrinsic> {
    unique_bucket_row(method_positions(receiver, method), INTRINSICS, |_| true)
}

/// Find the first method row matching receiver, canonical name, and both declared arities.
///
/// `generic_count` is the number of generic declarations, including defaulted ones, not the
/// minimum number the caller must supply. `arg_count` counts value arguments only. Returns
/// `None` on a miss; duplicate exact keys select the first catalog row rather than failing
/// as ambiguous. Catalog invariant tests require those complete keys to be unique.
#[must_use]
pub fn lookup_method_generic(
    receiver: IntrinsicReceiver,
    method: &str,
    generic_count: usize,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    first_bucket_row(method_positions(receiver, method), INTRINSICS, |entry| {
        entry.generic.len() == generic_count && entry.arg_count == arg_count
    })
}

/// Find a namespace or named-struct row by canonical owner, name, and value arity.
///
/// The owner is a catalog string such as `tensor` or `sermo`, not a receiver type or a
/// qualified source path. Matching is exact and case-sensitive. Returns a static row only
/// for one match; `None` covers both absence and ambiguity. Generic arity is not checked.
#[must_use]
pub fn lookup_namespace_method(
    namespace: &str,
    method: &str,
    arg_count: usize,
) -> Option<&'static NamespaceIntrinsic> {
    unique_bucket_row(
        namespace_positions(namespace, method),
        NAMESPACE_INTRINSICS,
        |entry| entry.arg_count == arg_count,
    )
}

/// Find the unique namespace or named-struct row by canonical owner and method name.
///
/// Ignores generic and value arities so a checker can diagnose them after finding a row.
/// Returns `None` for no match or multiple rows; no locale conversion or diagnostics occur.
#[must_use]
pub fn lookup_namespace_method_by_name(
    namespace: &str,
    method: &str,
) -> Option<&'static NamespaceIntrinsic> {
    unique_bucket_row(
        namespace_positions(namespace, method),
        NAMESPACE_INTRINSICS,
        |_| true,
    )
}

/// Resolve the logical unsigned count type without widening raw bits or integer widths.
#[must_use]
pub fn same_width_unsigned(ty: &Type) -> Option<Type> {
    match *ty {
        Type::SizedNumeric(Primitive::Int, width) => {
            let bits = width.int_bit_width()?;
            if !(1..=64).contains(&bits)
                || matches!(width, radix_types::NumericWidth::SignedBits(1))
            {
                return None;
            }
            Some(Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::unsigned_int(bits)?,
            ))
        }
        Type::Bits(width) if (1..=64).contains(&width.bits()) => Some(Type::Bits(width)),
        _ => None,
    }
}

/// Map a resolved semantic payload type to its ordered intrinsic receiver families.
///
/// The returned static slice is empty for unmapped types, including aliases, access markers,
/// inference holes, and `Type::Error`; it is not a diagnostic. This function does not follow
/// arena IDs, normalize types, or check which methods are legal on a particular value.
/// Use [`receivers_for_type_id`] when wrappers still need peeling.
///
/// Order is dispatch precedence: float-specific rows precede shared numeric rows, and bounded
/// ASCII tries ASCII before text methods. Bounded and ranged collections share families with
/// their plain forms. Modular words map to numeric here; their narrower method policy is
/// applied by [`lookup_method_for_type`], not by this family classification.
#[must_use]
pub fn receivers_for_type(ty: &Type) -> &'static [IntrinsicReceiver] {
    match ty {
        // Byte buffers share list method identities. Their unsigned-byte element and capacity
        // constraints are interpreted by typechecking, not encoded as separate method tables.
        Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::RangedArray { .. }
        | Type::Primitive(Primitive::Bytes)
        | Type::BoundedBytes { .. } => &[IntrinsicReceiver::List],
        Type::Queue(_) | Type::BoundedQueue { .. } => &[IntrinsicReceiver::Queue],
        Type::Stack(_) | Type::BoundedStack { .. } => &[IntrinsicReceiver::Stack],
        Type::Heap { .. } => &[IntrinsicReceiver::Heap],
        Type::Map(_, _) | Type::Ledger(_, _) => &[IntrinsicReceiver::Map],
        Type::Set(_) => &[IntrinsicReceiver::Set],
        Type::Primitive(Primitive::String) | Type::BoundedString { .. } => {
            &[IntrinsicReceiver::String]
        }
        // Include String alongside Ascii for both bare and bounded ASCII so
        // locale authorization and method dispatch expose the full text method
        // surface alongside `.cursor()`.
        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
            &[IntrinsicReceiver::Ascii, IntrinsicReceiver::String]
        }
        Type::Primitive(Primitive::Regex) => &[IntrinsicReceiver::Regex],
        Type::Primitive(Primitive::Match) => &[IntrinsicReceiver::Match],
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::D64) => {
            &[IntrinsicReceiver::Decimal, IntrinsicReceiver::Numeric]
        }
        Type::SizedNumeric(Primitive::Int, width)
            if width
                .int_bit_width()
                .is_some_and(|bits| (1..=64).contains(&bits))
                && !matches!(width, radix_types::NumericWidth::SignedBits(1)) =>
        {
            &[IntrinsicReceiver::WordBits, IntrinsicReceiver::Numeric]
        }
        Type::Bits(width) if (1..=64).contains(&width.bits()) => &[IntrinsicReceiver::WordBits],
        Type::Primitive(Primitive::Int | Primitive::Signed)
        | Type::SizedNumeric(Primitive::Int, _)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => &[IntrinsicReceiver::Numeric],
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            &[IntrinsicReceiver::Float, IntrinsicReceiver::Numeric]
        }
        // A trapping/saturating float cell reads as an ordinary float of its
        // width: method math computes as on the bare carrier and the cell
        // policy applies at the store, so the float method surface is shared.
        Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => {
            &[IntrinsicReceiver::Float, IntrinsicReceiver::Numeric]
        }
        Type::Tensor(_, _) => &[IntrinsicReceiver::Tensor],
        Type::Space(_) => &[IntrinsicReceiver::Space],
        Type::Point(_) => &[IntrinsicReceiver::Point],
        Type::Matrix(_, _) => &[IntrinsicReceiver::Matrix],
        Type::Vector(_, _) => &[IntrinsicReceiver::Vector],
        Type::Sparse(_, _) => &[IntrinsicReceiver::Sparse],
        Type::Range(..) => &[IntrinsicReceiver::Range],
        Type::Atomic(_) => &[IntrinsicReceiver::Atomic],
        Type::Complex(_) => &[IntrinsicReceiver::Complex],
        _ => &[],
    }
}

fn receiver_payload_id(mut type_id: TypeId, types: &TypeTable) -> TypeId {
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = types.get(type_id) {
        type_id = *inner;
    }
    type_id
}

/// Map an arena-local receiver ID to families after peeling all aliases and access markers.
///
/// Every traversed ID must belong to `types`, and the wrapper chain must terminate: cycles
/// are not detected. No inference substitution is performed. The returned static slice has
/// the ordering and empty-result meaning of [`receivers_for_type`]. The arena is not mutated.
///
/// # Panics
///
/// Panics through [`TypeTable::get`] if a traversed ID is out of range.
#[must_use]
pub fn receivers_for_type_id(type_id: TypeId, types: &TypeTable) -> &'static [IntrinsicReceiver] {
    match types.get(receiver_payload_id(type_id, types)) {
        Type::BoundedString { capacity }
            if matches!(
                types.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) =>
        {
            &[IntrinsicReceiver::ScalarText, IntrinsicReceiver::String]
        }
        Type::BoundedAscii { capacity }
            if matches!(
                types.get_index(*capacity),
                radix_types::IndexExpr::Literal(1)
            ) =>
        {
            &[
                IntrinsicReceiver::ScalarText,
                IntrinsicReceiver::Ascii,
                IntrinsicReceiver::String,
            ]
        }
        ty => receivers_for_type(ty),
    }
}

/// Find a method recipe for a resolved, access-marker-free semantic receiver type.
///
/// Tries [`receivers_for_type`] in order using unique value-arity lookup, then admits the
/// one-argument `appende` fallback for bounded text and ASCII via the list append row.
/// Modular words are restricted to names with explicit unsigned-word lowering. `None` means
/// no family or fallback supplied a unique permitted match; ambiguity in one family does
/// not prevent trying a later family. Names are canonical and arity excludes the receiver.
///
/// No argument types, generic bindings, capacities, mutability, or target capabilities are
/// checked. In particular, the reused append row does not itself encode bounded overflow.
#[must_use]
pub fn lookup_method_for_type(
    receiver_ty: &Type,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    if matches!(receiver_ty, Type::ModularWord(_)) && !is_modular_word_method(method) {
        return None;
    }
    for family in receivers_for_type(receiver_ty) {
        if let Some(entry) = lookup_method(*family, method, arg_count) {
            return Some(entry);
        }
    }
    bounded_cord_appende(receiver_ty, method, arg_count)
}

/// Find a method recipe using a receiver ID and its owning type arena.
///
/// The normal input is an acyclic alias chain with at most one access marker. Family lookup
/// and special-case checks peel all aliases and access markers. No inference variables are
/// resolved. Lookup order, canonical-name requirements, and unchecked call properties are
/// otherwise as in [`lookup_method_for_type`].
///
/// # Panics
///
/// Panics through [`TypeTable::get`] if any traversed ID is out of range. All IDs must refer
/// to `types`; wrapper cycles are not detected.
#[must_use]
pub fn lookup_method_for_type_id(
    receiver_type: TypeId,
    types: &TypeTable,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    let payload_id = receiver_payload_id(receiver_type, types);
    if matches!(types.get(payload_id), Type::ModularWord(_)) && !is_modular_word_method(method) {
        return None;
    }
    for family in receivers_for_type_id(receiver_type, types) {
        if let Some(entry) = lookup_method(*family, method, arg_count) {
            return Some(entry);
        }
    }
    bounded_cord_appende(types.get(payload_id), method, arg_count)
}

/// Reuse the list append recipe only for bounded text or ASCII with one value argument.
///
/// Typechecking supplies the cord element and recoverable overflow contract; the shared row
/// stays the ordinary list row. Unbounded text/ASCII deliberately get no grow method here.
fn bounded_cord_appende(
    receiver_ty: &Type,
    method: &str,
    arg_count: usize,
) -> Option<&'static MethodIntrinsic> {
    if method == "appende"
        && arg_count == 1
        && matches!(
            receiver_ty,
            Type::BoundedString { .. } | Type::BoundedAscii { .. }
        )
    {
        lookup_method(IntrinsicReceiver::List, "appende", 1)
    } else {
        None
    }
}

/// Limit modular-word dispatch to names with an explicit unsigned-word lowering.
///
/// Sharing the numeric family must not also admit signed/float-specific behavior. This
/// allowlist is a name gate only; registry arity matching still has to succeed.
fn is_modular_word_method(method: &str) -> bool {
    matches!(
        method,
        "addita"
            | "subtracta"
            | "multiplicata"
            | "divisa"
            | "modulata"
            | "power"
            | "negativa"
            | "adde"
            | "subtrahe"
            | "multiplica"
            | "divida"
            | "modula"
            | "nega"
            | "minor"
            | "maior"
            | "minime"
            | "maxime"
            | "coniuncta"
            | "disiuncta"
            | "alternata"
            | "complementata"
            | "coniunge"
            | "disiunge"
            | "alterna"
            | "complementa"
            | "sinistrata"
            | "dextrata"
            | "sinistra"
            | "dextra"
    )
}

/// Extract a row's direct MIR collection operation.
///
/// Returns `None` for every other classification, including higher-order expansions and
/// special lowering paths. Absence here does not prove MIR lowering is unsupported. This
/// reads the supplied row only; it neither checks catalog membership nor validates a call.
#[must_use]
pub fn mir_collection_op(entry: &MethodIntrinsic) -> Option<MirCollectionOp> {
    match entry.mir_kind {
        IntrinsicMirKind::Collection(op) => Some(op),
        IntrinsicMirKind::Atomic(_)
        | IntrinsicMirKind::CharClassification(_)
        | IntrinsicMirKind::FloatClassification(_)
        | IntrinsicMirKind::HigherOrderAll
        | IntrinsicMirKind::HigherOrderAny
        | IntrinsicMirKind::HigherOrderFind
        | IntrinsicMirKind::HigherOrderPosition
        | IntrinsicMirKind::ListExtend
        | IntrinsicMirKind::ListInsert
        | IntrinsicMirKind::ListSwap
        | IntrinsicMirKind::ByteSliceView
        | IntrinsicMirKind::TextBytesView
        | IntrinsicMirKind::TensorSliceView
        | IntrinsicMirKind::HigherOrderFilter
        | IntrinsicMirKind::HigherOrderMap
        | IntrinsicMirKind::HigherOrderReduce
        | IntrinsicMirKind::HigherOrderSortBy
        | IntrinsicMirKind::HigherOrderScan
        | IntrinsicMirKind::TensorEdgePolicy
        | IntrinsicMirKind::RegisterMath(_)
        | IntrinsicMirKind::Complex(_)
        | IntrinsicMirKind::WordBit(_)
        | IntrinsicMirKind::CodegenOnly => None,
    }
}

/// Resolve a checked tensor `cross_entropy` call from its arity and target type.
/// The semantic checker owns rank, extent and element checks. This classification
/// peels aliases and borrow markers before distinguishing IDs from a dense peer.
pub fn cross_entropy_mir_op(
    types: &TypeTable,
    target: TypeId,
    arity: usize,
) -> Option<MirCollectionOp> {
    use radix_types::NumericWidth;
    let target = types.peel_access_marker(target).1;
    let ids = matches!(types.get(target), Type::Tensor(element, _)
        if matches!(types.get(types.peel_access_marker(*element).1),
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)));
    match (arity, ids) {
        (1 | 2, true) => Some(MirCollectionOp::TensorCruxEntropiaInteger),
        (1, false) => Some(MirCollectionOp::TensorCruxEntropia),
        _ => None,
    }
}

/// Extract a row's direct MIR atomic operation, or `None` for all other classifications.
///
/// The operation is copied from the supplied row without checking catalog membership,
/// payload support, receiver storage, or call validity. Those checks belong to consumers.
#[must_use]
pub fn mir_atomic_op(entry: &MethodIntrinsic) -> Option<MirAtomicOp> {
    match entry.mir_kind {
        IntrinsicMirKind::Atomic(op) => Some(op),
        IntrinsicMirKind::Collection(_)
        | IntrinsicMirKind::CharClassification(_)
        | IntrinsicMirKind::FloatClassification(_)
        | IntrinsicMirKind::HigherOrderAll
        | IntrinsicMirKind::HigherOrderAny
        | IntrinsicMirKind::HigherOrderFind
        | IntrinsicMirKind::HigherOrderPosition
        | IntrinsicMirKind::ListExtend
        | IntrinsicMirKind::ListInsert
        | IntrinsicMirKind::ListSwap
        | IntrinsicMirKind::ByteSliceView
        | IntrinsicMirKind::TextBytesView
        | IntrinsicMirKind::TensorSliceView
        | IntrinsicMirKind::HigherOrderFilter
        | IntrinsicMirKind::HigherOrderMap
        | IntrinsicMirKind::HigherOrderReduce
        | IntrinsicMirKind::HigherOrderSortBy
        | IntrinsicMirKind::HigherOrderScan
        | IntrinsicMirKind::TensorEdgePolicy
        | IntrinsicMirKind::RegisterMath(_)
        | IntrinsicMirKind::Complex(_)
        | IntrinsicMirKind::WordBit(_)
        | IntrinsicMirKind::CodegenOnly => None,
    }
}

/// Extract a row's direct MIR complex operation, or `None` for all other classifications.
#[must_use]
pub fn mir_complex_op(entry: &MethodIntrinsic) -> Option<radix_types::MirComplexOp> {
    match entry.mir_kind {
        IntrinsicMirKind::Complex(op) => Some(op),
        _ => None,
    }
}

/// Whether a row requests one of the higher-order collection lowering helpers.
///
/// Covers predicate tests/search, filtering, mapping, reduction, keyed sorting, and prefix
/// scanning. Despite the name, this tests only `mir_kind`, not the receiver family (set rows
/// can share these tags). `false` includes list extension, which uses no callback, and does
/// not mean that MIR lowering is unavailable.
#[must_use]
pub fn mir_is_higher_order_lista(entry: &MethodIntrinsic) -> bool {
    matches!(
        entry.mir_kind,
        IntrinsicMirKind::HigherOrderAll
            | IntrinsicMirKind::HigherOrderAny
            | IntrinsicMirKind::HigherOrderFind
            | IntrinsicMirKind::HigherOrderPosition
            | IntrinsicMirKind::HigherOrderFilter
            | IntrinsicMirKind::HigherOrderMap
            | IntrinsicMirKind::HigherOrderReduce
            | IntrinsicMirKind::HigherOrderSortBy
            | IntrinsicMirKind::HigherOrderScan
    )
}

/// Whether a row is classified as an in-place receiver mutation.
///
/// All `Vacuum` return recipes count, as do collection delete/end-removal and atomic
/// exchange/compare-exchange operations, even though those return values. This is a catalog
/// predicate, not a heuristic on a checked call's result type. It does not inspect arguments,
/// receiver access rights, or aliases; typechecking enforces those constraints separately.
#[must_use]
pub fn is_mutating_receiver(entry: &MethodIntrinsic) -> bool {
    match entry.return_kind {
        IntrinsicReturnKind::Void => true,
        _ => matches!(
            entry.mir_kind,
            IntrinsicMirKind::Collection(
                MirCollectionOp::Delete
                    | MirCollectionOp::RemoveFirst
                    | MirCollectionOp::RemoveLast
                    | MirCollectionOp::HeapPop
            ) | IntrinsicMirKind::Atomic(MirAtomicOp::Exchange | MirAtomicOp::CompareExchange)
        ),
    }
}

/// Whether a row constructs a fresh heap/arena-backed value (such as a new string, list,
/// set, match, or cursor) rather than reading an existing scalar or element.
///
/// Used by `callable_discipline` alongside `allocating_family` and `is_mutating_receiver`
/// so allocating intrinsic methods (e.g. `trim`, `split`, `sorted`, `slice`, `keys`,
/// `find`, `filter`, `map`) are not falsely classified as allocation-free (`static`).
#[must_use]
pub fn is_allocating_intrinsic(entry: &MethodIntrinsic) -> bool {
    match entry.mir_kind {
        IntrinsicMirKind::HigherOrderFilter
        | IntrinsicMirKind::HigherOrderMap
        | IntrinsicMirKind::HigherOrderSortBy
        | IntrinsicMirKind::HigherOrderScan => true,
        IntrinsicMirKind::Collection(op) => matches!(
            op,
            MirCollectionOp::ArrayAdd
                | MirCollectionOp::ArraySub
                | MirCollectionOp::ArrayMul
                | MirCollectionOp::ArrayDiv
                | MirCollectionOp::ArrayMod
                | MirCollectionOp::ArrayTrueDiv
                | MirCollectionOp::ArrayNeg
                | MirCollectionOp::ArrayLt
                | MirCollectionOp::ArrayGt
                | MirCollectionOp::ArrayLtEq
                | MirCollectionOp::ArrayGtEq
                | MirCollectionOp::ArrayValueEq
                | MirCollectionOp::ArrayValueNotEq
                | MirCollectionOp::ArrayAnd
                | MirCollectionOp::ArrayOr
                | MirCollectionOp::ArrayNot
                | MirCollectionOp::AppendImmutable
                | MirCollectionOp::Reverse
                | MirCollectionOp::Sort
                | MirCollectionOp::Argsort
                | MirCollectionOp::TopK
                | MirCollectionOp::SortByKeys
                | MirCollectionOp::Union
                | MirCollectionOp::Intersection
                | MirCollectionOp::Difference
                | MirCollectionOp::SymmetricDifference
                | MirCollectionOp::Slice
                | MirCollectionOp::Take
                | MirCollectionOp::TakeLast
                | MirCollectionOp::DropFirst
                | MirCollectionOp::Uppercase
                | MirCollectionOp::Lowercase
                | MirCollectionOp::Trim
                | MirCollectionOp::Split
                | MirCollectionOp::Replace
                | MirCollectionOp::TextEscape
                | MirCollectionOp::Keys
                | MirCollectionOp::Values
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit
                | MirCollectionOp::RegexReplace
                | MirCollectionOp::RegexReplaceEach
                | MirCollectionOp::MatchText
                | MirCollectionOp::MatchGroup
                | MirCollectionOp::MatchNamed
                | MirCollectionOp::CordCursor
                | MirCollectionOp::TensorShape
                | MirCollectionOp::TensorFlatten
                | MirCollectionOp::TensorTopk
                | MirCollectionOp::IntervalMaterialize
        ),
        IntrinsicMirKind::CodegenOnly => matches!(
            entry.return_kind,
            IntrinsicReturnKind::String
                | IntrinsicReturnKind::ArrayInner
                | IntrinsicReturnKind::ArrayKey
                | IntrinsicReturnKind::ArrayValue
                | IntrinsicReturnKind::SetInner
                | IntrinsicReturnKind::RelationPairs
                | IntrinsicReturnKind::RelationFiber
        ),
        IntrinsicMirKind::Atomic(_)
        | IntrinsicMirKind::HigherOrderAll
        | IntrinsicMirKind::HigherOrderAny
        | IntrinsicMirKind::HigherOrderFind
        | IntrinsicMirKind::HigherOrderPosition
        | IntrinsicMirKind::HigherOrderReduce
        | IntrinsicMirKind::ListExtend
        | IntrinsicMirKind::ListInsert
        | IntrinsicMirKind::ListSwap
        | IntrinsicMirKind::ByteSliceView
        | IntrinsicMirKind::TextBytesView
        | IntrinsicMirKind::TensorSliceView
        | IntrinsicMirKind::CharClassification(_)
        | IntrinsicMirKind::FloatClassification(_)
        | IntrinsicMirKind::RegisterMath(_)
        | IntrinsicMirKind::TensorEdgePolicy
        | IntrinsicMirKind::Complex(_)
        | IntrinsicMirKind::WordBit(_) => false,
    }
}

/// Whether a canonical name denotes an in-place numeric operator method.
///
/// Recognizes imperative arithmetic, bitwise, and shift names. A `true` result identifies
/// spelling only, not a catalog row or permission to mutate: callers must still establish a
/// numeric receiver, valid arguments, and the required mutable access. Unknown names are
/// `false`; no locale translation is attempted.
#[must_use]
pub fn is_numeric_imperativus_operator(method: &str) -> bool {
    matches!(
        method,
        "adde"
            | "subtrahe"
            | "multiplica"
            | "divida"
            | "modula"
            | "nega"
            | "coniunge"
            | "disiunge"
            | "alterna"
            | "complementa"
            | "dextra"
            | "sinistra"
    )
}

/// Whether a canonical name denotes a bitwise or shift operator method.
///
/// Includes both in-place and value-producing forms. This is independent of receiver type;
/// semantic analysis uses it to reject float receivers despite their shared numeric family.
/// It does not decide integer widths, modular-word policy, arity, or mutable access. Unknown
/// or localized spellings are not normalized here.
#[must_use]
pub fn is_numeric_bitwise_operator(method: &str) -> bool {
    matches!(
        method,
        "coniuncta"
            | "coniunge"
            | "disiuncta"
            | "disiunge"
            | "alternata"
            | "alterna"
            | "complementata"
            | "complementa"
            | "dextra"
            | "dextrata"
            | "sinistra"
            | "sinistrata"
    )
}

/// Whether a canonical name is one of the four reserved atomic operator methods.
///
/// Recognizes `load`, `store`, `exchange`, and `compare_exchange` only. This name predicate
/// lets a caller reject their use on non-atomic receivers; it does not check arity, payload
/// type, storage, or target support, and it emits no diagnostic itself.
#[must_use]
pub fn is_atomic_operator_method(method: &str) -> bool {
    matches!(method, "load" | "store" | "exchange" | "compare_exchange")
}

#[cfg(test)]
#[path = "catalog_invariants_test.rs"]
mod catalog_invariants_tests;

#[cfg(test)]
#[path = "tensor_math_test.rs"]
mod tensor_math_tests;

#[cfg(test)]
#[path = "vector_math_test.rs"]
mod vector_math_tests;

#[cfg(test)]
#[path = "text_bytes_view_test.rs"]
mod text_bytes_view_tests;

#[cfg(test)]
#[path = "word_bit_test.rs"]
mod word_bit_tests;
