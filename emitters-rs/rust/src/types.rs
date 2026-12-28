//! Rust type rendering for semantic type identifiers.
//!
//! Codegen receives `TypeId` values that were already assigned by semantic
//! analysis. This module renders those types as Rust syntax for declarations,
//! local annotations, conversions, and generated helper code. It is intentionally
//! a renderer over the existing type table: it resolves names and chooses Rust
//! spellings, but it does not infer missing types or redo compatibility checks.
//!
//! INVARIANTS
//! ==========
//! - Collection types use fully qualified carrier paths so emission stays valid
//!   inside generated nested modules.
//! - Voluntary optional storage is decided by declaration and statement
//!   emission, not by this renderer.
//! - `ignotum` and non-empty ad-hoc unions render as `faber::Valor`, an explicit
//!   dynamic boundary for constructs the Rust backend cannot model statically.
//! - User types resolve through the codegen name catalog so generated Rust uses
//!   collision-safe symbols.

// SCR-08 sweep: narrowed from the former crate-wide allowances.
// Same-arm mapping arms mirror distinct HIR shapes.
// Long emitters stay single-scan by design.
// Owned-arg signatures are the emitter contract.
// Emitter locals mirror carrier field spellings.
#![allow(
    clippy::match_same_arms,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    clippy::similar_names
)]
use crate::module::RustCodegen;
use crate::representation_plan::{
    DeriveEligibility, IndexFidelity, ItemVisibility, PlanAttribute, TypeRepresentationPlan,
};
use crate::runtime_spelling::runtime_helper;
use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{GEN_ASYNC_CURSOR, GEN_GEN};
use radix_diagnostics::DiagnosticArg;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexId, Primitive, SemanticMutability, Type, TypeId, TypeTable};

/// Rust carrier spelling for a sized numeric width.
///
/// The decimal width rides the signed-integer carrier (`d64` = `i64`×10⁻⁹),
/// so the emitted Rust type is the carrier, not the `d64` width marker. A
/// non-native fixed-width integer (`u1`–`u63`, `i2`–`i63`) rides its
/// next native register carrier (`u8`/`i8` for 1–8 bits, up to `u64`/`i64`
/// for 33–63 bits); the K-bit boundary conditions apply at the store sites.
#[must_use]
pub fn numeric_carrier_rust_type(width: radix_types::NumericWidth) -> &'static str {
    radix_codegen_shared::decimal::decimal_carrier_rust_type(width)
        .or_else(|| native_int_carrier_rust_type(width))
        .unwrap_or_else(|| width.rust_type())
}

/// The native-register Rust carrier of a non-native fixed-width integer
/// width; `None` for widths that spell their own Rust type.
fn native_int_carrier_rust_type(width: radix_types::NumericWidth) -> Option<&'static str> {
    use radix_types::NumericWidth::SignedBits;
    if !width.is_non_native_int() {
        return None;
    }
    let signed = matches!(width, SignedBits(_));
    let bits = width.native_carrier_bits()?;
    Some(match (signed, bits) {
        (false, 8) => "u8",
        (false, 16) => "u16",
        (false, 32) => "u32",
        (false, _) => "u64",
        (true, 8) => "i8",
        (true, 16) => "i16",
        (true, 32) => "i32",
        (true, _) => "i64",
    })
}

fn uses_integer_map_hasher(key: TypeId, types: &TypeTable) -> bool {
    use radix_types::NumericWidth::{I8, I16, I32, I64, U8, U16, U32, U64};

    match types.get(key) {
        Type::Primitive(Primitive::Int) => true,
        Type::SizedNumeric(Primitive::Int, width) => {
            matches!(width, I8 | I16 | I32 | I64 | U8 | U16 | U32 | U64)
        }
        Type::ModularWord(_) | Type::SaturatingWord(_) | Type::RangedInt { .. } => true,
        Type::Alias(_, inner) | Type::Ref(_, inner) => uses_integer_map_hasher(*inner, types),
        _ => false,
    }
}

/// The generic map key types in a callable signature that need a hasher type
/// parameter. Concrete integer keys keep their specialized carrier; a generic
/// key can instantiate to either hasher, so the signature must retain it.
pub(crate) fn generic_map_hasher_keys(
    signature_types: &[TypeId],
    types: &TypeTable,
) -> Vec<TypeId> {
    fn visit(id: TypeId, types: &TypeTable, seen: &mut FxHashSet<TypeId>, keys: &mut Vec<TypeId>) {
        if !seen.insert(id) {
            return;
        }
        let child = |id, seen: &mut FxHashSet<TypeId>, keys: &mut Vec<TypeId>| {
            visit(id, types, seen, keys);
        };
        match types.get(id) {
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Heap { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Atomic(inner)
            | Type::Range(inner, _)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _)
            | Type::Option(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner) => child(*inner, seen, keys),
            Type::Map(key, value) | Type::Ledger(key, value) => {
                if !crate::generic_bounds::params_in(types, *key).is_empty() && !keys.contains(key)
                {
                    keys.push(*key);
                }
                child(*key, seen, keys);
                child(*value, seen, keys);
            }
            Type::PromiseFailable(value, error) | Type::AsyncCursor(value, error) => {
                child(*value, seen, keys);
                child(*error, seen, keys);
            }
            Type::Record(fields) => {
                for field in fields.values() {
                    child(*field, seen, keys);
                }
            }
            Type::Applied(_, args) => {
                for arg in args {
                    if let radix_types::AppliedArg::Type(arg) = arg {
                        child(*arg, seen, keys);
                    }
                }
            }
            Type::Func(signature) => {
                for param in &signature.params {
                    child(param.ty, seen, keys);
                }
                child(signature.ret, seen, keys);
                if let Some(error) = signature.err {
                    child(error, seen, keys);
                }
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                for member in members {
                    child(*member, seen, keys);
                }
            }
            _ => {}
        }
    }

    let mut seen = FxHashSet::default();
    let mut keys = Vec::new();
    for ty in signature_types {
        visit(*ty, types, &mut seen, &mut keys);
    }
    keys
}

fn generic_map_hasher_name(codegen: &RustCodegen<'_>, key: TypeId) -> Option<String> {
    codegen.generic_map_hasher(key)
}

/// Render the unshared map carrier, reserving the integer mixer for concrete
/// native integer keys. Generic, decimal, unbounded, bit, and other keys retain
/// the standard randomly seeded carrier.
pub(crate) fn map_collection_to_rust(
    codegen: &RustCodegen<'_>,
    key: TypeId,
    value: TypeId,
    types: &TypeTable,
) -> String {
    let carrier = if uses_integer_map_hasher(key, types) {
        "faber::IntegerMap"
    } else {
        "std::collections::HashMap"
    };
    let hasher = generic_map_hasher_name(codegen, key);
    let hasher_arg = hasher
        .as_ref()
        .map_or_else(String::new, |name| format!(", {name}"));
    format!(
        "{carrier}<{}, {}{hasher_arg}>",
        type_to_rust(codegen, key, types),
        type_to_rust(codegen, value, types)
    )
}

pub(crate) fn empty_map_to_rust(
    codegen: &RustCodegen<'_>,
    key: TypeId,
    value: TypeId,
    types: &TypeTable,
) -> String {
    let generic_hasher = generic_map_hasher_name(codegen, key);
    let constructor = if uses_integer_map_hasher(key, types) || generic_hasher.is_some() {
        "default"
    } else {
        "new"
    };
    let carrier = if uses_integer_map_hasher(key, types) {
        "faber::IntegerMap"
    } else {
        "std::collections::HashMap"
    };
    let hasher_arg = generic_hasher
        .as_ref()
        .map_or_else(String::new, |name| format!(", {name}"));
    format!(
        "{carrier}::<{}, {}{hasher_arg}>::{constructor}()",
        type_to_rust(codegen, key, types),
        type_to_rust(codegen, value, types)
    )
}

/// Reject unspecialized symbolic parameterized integer types (`signed[W]` /
/// `unsigned[W]`) that the emitted module uses, before the type speller sees them.
pub(super) fn reject_symbolic_int_type(
    hir: &radix_hir::HirModule,
    types: &TypeTable,
) -> Result<(), CodegenError> {
    radix_codegen_shared::reject_symbolic_int_type(
        hir,
        types,
        radix_codegen_shared::unsupported::Target::HirRust,
    )
}

/// Whether `payload` is an unbounded byte-list carrier (`list<b8>` / `bytes`)
/// whose immutable `ref` view lowers to `&[u8]` and materializes to `Vec<u8>`
/// via `.to_vec()`.
pub(crate) fn is_unbounded_byte_slice_payload(payload: TypeId, types: &TypeTable) -> bool {
    match resolve_alias_target(types, payload) {
        Type::Primitive(Primitive::Bytes) => true,
        Type::Array(element) => matches!(
            resolve_alias_target(types, *element),
            Type::Bits(radix_types::BitsWidth::B8)
        ),
        _ => false,
    }
}

/// Whether `payload` is a byte-list carrier whose immutable `ref` view lowers
/// to `&[u8]` (allowing zero-copy `.bytes()` views over text as well as
/// bounded and unbounded byte lists).
pub(crate) fn is_byte_slice_view_payload(payload: TypeId, types: &TypeTable) -> bool {
    matches!(
        resolve_alias_target(types, payload),
        Type::BoundedBytes { .. }
    ) || is_unbounded_byte_slice_payload(payload, types)
}

/// Fixed-capacity list views borrow only the initialized elements. `ListaN` and
/// the byte-specialized `OctetiN` deref to these same slices, so a `ref list<T, N>`
/// can receive and return `list<b8, N>` storage without rebuilding it.
/// Unbounded immutable byte-list views (`ref list<b8>`) also lower to `&[u8]`
/// so zero-copy `text.bytes()` views bind, pass, and return without copying.
pub(crate) fn bounded_list_view_type(
    codegen: &RustCodegen<'_>,
    payload: TypeId,
    types: &TypeTable,
) -> Option<String> {
    if is_byte_slice_view_payload(payload, types) {
        return Some("[u8]".to_owned());
    }
    match resolve_alias_target(types, payload) {
        Type::BoundedArray { element, .. } => {
            Some(format!("[{}]", type_to_rust(codegen, *element, types)))
        }
        _ => None,
    }
}

/// Convert a semantic Faber type to Rust syntax.
///
/// Callers should pass only type identifiers that have already gone through the
/// semantic pipeline. Import collection for mentioned library types is handled
/// outside this renderer.
pub fn type_to_rust(codegen: &RustCodegen<'_>, type_id: TypeId, types: &TypeTable) -> String {
    match types.get(type_id) {
        Type::TensorEdgePolicy(_) => "tensor_edge_policy_marker_not_runtime_value".to_owned(),
        Type::Primitive(prim) => primitive_to_rust(codegen, *prim),

        // The unbounded integer is the runtime bignum (`faber::Magnus`).
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            "faber::Magnus".to_owned()
        }

        // A bare half float is an `f32` holding the half value exactly (the
        // bit-pattern conversions in `faber::float` decode into it and encode
        // out of it); a half-width policy cell keeps the unsupported `f16`
        // spelling so rustc refuses it.
        Type::SizedNumeric(
            Primitive::Float,
            radix_types::NumericWidth::F16 | radix_types::NumericWidth::BF16,
        ) => "f32".to_owned(),

        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::FloatBits(_))
        | Type::SymbolicFloat { .. } => "f64".to_owned(),
        Type::SymbolicDecimal { .. } => "i64".to_owned(),

        // The pre-emission radix_codegen_shared::reject_symbolic_int_type gate
        // is the refusal boundary until width-specific lowering is implemented.
        Type::SymbolicSigned { .. } => "i64".to_owned(),
        Type::SymbolicUnsigned { .. } => "u64".to_owned(),

        Type::SymbolicBits { .. } => {
            codegen.record_deferred_error(CodegenError::not_yet(
                "the parameterized raw-bits type `bits[W]` has no Rust lowering yet",
                vec![
                    DiagnosticArg::new("issue", "non_byte_bits_target_unsupported_not_yet"),
                    DiagnosticArg::new("type", "bits[W]"),
                    DiagnosticArg::new("target", "HirRust"),
                ],
            ));
            "parameterized_bits_unsupported_on_rust".to_owned()
        }

        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. }
            if width.is_over_128_int() =>
        {
            let marker = width.faber_marker().into_owned();
            codegen.record_deferred_error(CodegenError::not_yet(
                format!("the wide integer width `{marker}` has no carrier on the HirRust target"),
                vec![
                    DiagnosticArg::new("issue", "wide_int_width_target_unsupported_not_yet"),
                    DiagnosticArg::new("type", marker),
                    DiagnosticArg::new("target", "HirRust"),
                ],
            ));
            "wide_integer_unsupported_on_rust".to_owned()
        }

        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int | Primitive::Float => numeric_carrier_rust_type(*width).to_owned(),
            _ => primitive_to_rust(codegen, *prim),
        },

        Type::ModularWord(width) | Type::SaturatingWord(width) => {
            numeric_carrier_rust_type(*width).to_owned()
        }

        // A ranged store policy is carried by the plain integer of its width;
        // the range is applied at the store site (need d5d00916).
        Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => {
            numeric_carrier_rust_type(*width).to_owned()
        }

        // `w32` (`bits[1024]`) is the `[u32; 32]` block carrier for `faber::Paginae<N>`.
        Type::Bits(radix_types::BitsWidth::Width(1024)) => "[u32; 32]".to_owned(),
        // A raw-bits `bN` (`b8`, `b16`, `b32`, `b64`, `b128`) is carried by the unsigned
        // primitive of its width. Non-byte or >128-bit `bits[W]` fails closed rather than silently truncating.
        Type::Bits(width) if width.is_over_128() => {
            let marker = width.faber_marker();
            codegen.record_deferred_error(CodegenError::not_yet(
                format!(
                    "the wide raw-bits type `{marker}` is not yet supported on the Rust target"
                ),
                vec![
                    DiagnosticArg::new("issue", "wide_bits_target_unsupported"),
                    DiagnosticArg::new("type", marker),
                    DiagnosticArg::new("target", "HirRust"),
                ],
            ));
            "wide_bits_unsupported_on_rust".to_owned()
        }
        Type::Bits(width) if width.is_non_byte() && width.bits_u16() != 128 => {
            let marker = width.faber_marker();
            codegen.record_deferred_error(CodegenError::not_yet(
                format!("the non-byte-aligned raw-bits type `{marker}` is not yet supported on the Rust target"),
                vec![
                    DiagnosticArg::new("issue", "non_byte_bits_target_unsupported_not_yet"),
                    DiagnosticArg::new("type", marker),
                    DiagnosticArg::new("target", "HirRust"),
                ],
            ));
            "non_byte_bits_unsupported_on_rust".to_owned()
        }
        Type::Bits(width) => bits_carrier_rust(*width).to_owned(),
        Type::Pages { count } => {
            let count = crate::figura::format_figura(*count, types, codegen.interner());
            format!("faber::Paginae<{count}>")
        }

        // N7e & #509: a float policy cell (unranged or ranged) is carried by the bare float of
        // its width; store and conversion checks run inline at those sites (`expr::exact_int`,
        // `expr::convert`).
        Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => {
            numeric_carrier_rust_type(*width).to_owned()
        }

        // WHY: Faber precision lives in the runtime contract; Rust uses one carrier type.
        Type::SizedInstant(_) => "faber::Instans".to_owned(),

        Type::Tensor(elem, _) => tensor_to_rust(codegen, *elem, type_id, types),

        Type::Vector(elem, width) => vector_to_rust(codegen, *elem, *width, type_id, types),

        Type::Matrix(elem, shape) => matrix_to_rust(codegen, *elem, *shape, type_id, types),

        Type::Sparse(elem, _) => sparsa_to_rust(codegen, *elem, type_id, types),

        Type::Atomic(elem) => match types.get(*elem) {
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I32) => {
                "std::sync::atomic::AtomicI32".to_owned()
            }
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U32) => {
                "std::sync::atomic::AtomicU32".to_owned()
            }
            // Semantic analysis admits only i32 and u32 atomic payloads.
            _ => "/* invalid atomic payload */".to_owned(),
        },

        Type::Range(bound, _) => {
            format!(
                "faber::Intervallum<{}>",
                type_to_rust(codegen, *bound, types)
            )
        }

        // A `Vec` element is a by-value position, so an interface element is
        // the boxed trait object.
        Type::Array(elem) => {
            format!("Vec<{}>", owned_type_to_rust(codegen, *elem, types))
        }

        Type::Queue(elem) => {
            format!("faber::Queue<{}>", type_to_rust(codegen, *elem, types))
        }

        Type::Stack(elem) => {
            format!("faber::Stack<{}>", type_to_rust(codegen, *elem, types))
        }

        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element = type_to_rust(codegen, *element, types);
            let descending = *direction == radix_types::HeapDirection::Descending;
            match capacity {
                Some(capacity) => {
                    let capacity =
                        crate::figura::format_figura(*capacity, types, codegen.interner());
                    format!("faber::HeapN<{element}, {{ {capacity} }}, {descending}>")
                }
                None => format!("faber::Heap<{element}, {descending}>"),
            }
        }

        // The shared pre-emission gate refuses a ledger before emission
        // (`ledger_type_unsupported_on_target`); this arm is defense in depth.
        Type::Ledger(_, _) => "ledger_type_unsupported_on_target".to_owned(),

        Type::Map(key, value) => {
            let collection = map_collection_to_rust(codegen, *key, *value, types);
            if codegen.uses_shared_collection_handles() {
                format!("std::rc::Rc<std::cell::RefCell<{collection}>>")
            } else {
                collection
            }
        }

        Type::Record(fields) => codegen
            .record_type_name(type_id)
            .unwrap_or_else(|| record_to_rust(codegen, fields, types)),

        Type::Set(elem) => {
            let collection = format!(
                "std::collections::HashSet<{}>",
                type_to_rust(codegen, *elem, types)
            );
            if codegen.uses_shared_collection_handles() {
                format!("std::rc::Rc<std::cell::RefCell<{collection}>>")
            } else {
                collection
            }
        }

        Type::Promise(inner) | Type::PromiseFailable(inner, _) => {
            format!(
                "impl std::future::Future<Output = {}>",
                type_to_rust(codegen, *inner, types)
            )
        }

        Type::Cursor(inner) => {
            format!(
                "{}<{}, {}>",
                runtime_helper(&GEN_GEN),
                codegen.cursor_lifetime(),
                owned_type_to_rust(codegen, *inner, types)
            )
        }

        Type::AsyncCursor(item, alternate) => {
            let alternate = if matches!(types.get(*alternate), Type::Primitive(Primitive::Never)) {
                "std::convert::Infallible".to_owned()
            } else {
                type_to_rust(codegen, *alternate, types)
            };
            format!(
                "{}<{}, {}>",
                runtime_helper(&GEN_ASYNC_CURSOR),
                type_to_rust(codegen, *item, types),
                alternate
            )
        }

        Type::Option(inner) => {
            format!("Option<{}>", type_to_rust(codegen, *inner, types))
        }

        Type::Ref(mutability, inner) => {
            if *mutability == SemanticMutability::Immutable
                && let Some(view) = bounded_list_view_type(codegen, *inner, types)
            {
                return format!("&{view}");
            }
            let inner_str = type_to_rust(codegen, *inner, types);
            match mutability {
                SemanticMutability::Immutable => format!("&{inner_str}"),
                SemanticMutability::Mutable => format!("&mut {inner_str}"),
                SemanticMutability::Own | SemanticMutability::Copy => inner_str,
            }
        }

        Type::Struct(def_id) if codegen.is_frame_stream_def(*def_id) => "faber::Sermo".to_owned(),
        Type::Struct(def_id) => codegen
            .library_runtime_type(*def_id)
            .map_or_else(|| codegen.rust_type_path_for_def(*def_id), str::to_owned),

        Type::Enum(def_id) => codegen
            .library_runtime_type(*def_id)
            .map_or_else(|| codegen.rust_type_path_for_def(*def_id), str::to_owned),

        Type::Interface(def_id) => {
            if let Some(runtime_type) = codegen.library_runtime_type(*def_id) {
                return runtime_type.to_owned();
            }
            if let Some(path) = codegen.imported_namespace_type_path(*def_id) {
                return format!("dyn {path}");
            }
            if let Some(runtime_type) = codegen.runtime_interface_type(*def_id) {
                return runtime_type.to_owned();
            }

            // Interfaces lower to trait objects in type position. Call sites
            // and declarations decide whether an additional reference or box is
            // needed for a valid Rust value shape.
            format!("dyn {}", codegen.resolve_def(*def_id))
        }

        Type::Alias(def_id, resolved) => {
            // Generic aliases (`type X<T> = …`) render by name: the resolved
            // body spells the unbound parameter (`T`), which would otherwise
            // degrade an applied use to the mis-shaped `T<i64>`. Declarations
            // serialize the params, so `X<i64>` is the valid spelling.
            if codegen
                .alias_type_params(*def_id)
                .is_some_and(|params| !params.is_empty())
            {
                codegen.resolve_def(*def_id).to_owned()
            } else {
                type_to_rust(codegen, *resolved, types)
            }
        }

        Type::Func(sig) => generate_function_type(codegen, type_id, sig, types),

        Type::Param(name) => codegen.rust_ident(*name).into_owned(),

        Type::Applied(base, args) => {
            if let Type::Struct(def_id) = types.get(*base)
                && args.len() == 1
                && let Some(kind) = codegen.frame_directional_view_kind(*def_id)
            {
                let radix_types::AppliedArg::Type(payload_ty) = args[0] else {
                    return "/* unsupported size argument */".to_owned();
                };
                let payload = type_to_rust(codegen, payload_ty, types);
                let rust_name = if kind == "meus" { "Meus" } else { "Tuus" };
                return format!("faber::frame::{rust_name}<{payload}>");
            }
            let mut base_str = type_to_rust(codegen, *base, types);
            if matches!(types.get(*base), Type::Struct(def) if codegen.specialized_nominal(*def)) {
                base_str.push_str(&codegen.applied_policy_suffix(args));
            }
            // U5: the use renders the arity the def emits — a size arg whose
            // param the def dropped (tensor-dim-only) drops here too; the
            // def-side policy is single-sourced in decl.rs.
            let args_str = crate::decl::applied_args_to_rust(codegen, *base, args, types);
            if args_str.is_empty() {
                base_str
            } else {
                format!("{}<{}>", base_str, args_str.join(", "))
            }
        }

        Type::Infer(_) => "_".to_owned(),
        Type::InferUnion(_) => "∪".to_owned(),
        Type::MarkerHole { .. } => "/* marker hole */".to_owned(),

        Type::Union(variants) => {
            // Rust has no anonymous sum type equivalent for Faber ad-hoc
            // unions. Empty unions can use the never type; unions carrying at
            // least one nominal member render as a sealed wrapper enum (U2 —
            // BO-S-4 canonical member order is the wrapper identity);
            // unions with callable members also use a wrapper, while
            // all-primitive unions keep the dynamic value boundary.
            if variants.is_empty() {
                "!".to_owned()
            } else if crate::heritage::union_is_nominal(variants, types) {
                codegen.union_wrapper_name_for(variants, types)
            } else {
                codegen.value_rust_ident().to_owned()
            }
        }

        // ∩ renders as supertrait composition (U2): the composed trait owns
        // the name (an alias's own name when claimed, else `__I_…`), and type
        // positions take it as a trait object.
        Type::Intersection(members) => {
            format!("dyn {}", codegen.composed_trait_name_for(members, types))
        }

        Type::Tuple(elements) => {
            let mut s = String::from("(");
            for (i, elem) in elements.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&type_to_rust(codegen, *elem, types));
            }
            if elements.len() == 1 {
                s.push(',');
            }
            s.push(')');
            s
        }

        Type::Error => "/* error */".to_owned(),
        Type::BoundedAscii { capacity } => {
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            if capacity == "1" {
                // `ascii<1>` remains the from_byte / char-literal carrier until
                // the later bounded-buffer rules name it distinctly.
                "faber::Ascii".to_owned()
            } else {
                format!("faber::AsciiN<{capacity}>")
            }
        }
        Type::BoundedArray { element, capacity } => {
            let element = type_to_rust(codegen, *element, types);
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            format!("faber::ListaN<{element}, {capacity}>")
        }
        // A length range is a store rule on the plain list carrier: the bounds
        // are checked where the list grows, shrinks and is built, through
        // `faber::lista_range` (need 2fc3aac7).
        Type::RangedArray { element, .. } => {
            format!("Vec<{}>", owned_type_to_rust(codegen, *element, types))
        }
        Type::BoundedQueue { element, capacity } => {
            let element = type_to_rust(codegen, *element, types);
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            format!("faber::QueueN<{element}, {capacity}>")
        }
        Type::BoundedStack { element, capacity } => {
            let element = type_to_rust(codegen, *element, types);
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            format!("faber::StackN<{element}, {capacity}>")
        }
        Type::BoundedString { capacity } => {
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            format!("faber::TextusN<{capacity}>")
        }
        Type::BoundedBytes { capacity } => {
            let capacity = crate::figura::format_figura(*capacity, types, codegen.interner());
            format!("faber::OctetiN<{capacity}>")
        }
        Type::Space(_) | Type::Point(_) => {
            codegen.record_deferred_error(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirRust,
            ));
            String::new()
        }
        Type::Complex(_) => "/* complex unsupported on rust */ ()".to_owned(),
        Type::Rational => "/* rational unsupported on rust */ ()".to_owned(),
    }
}

/// Render a semantic type argument passed to a generated Rust generic call.
///
/// Most type arguments use the ordinary type renderer. Built-in tensor edge
/// selectors are type-only in Faber, but generic Rust forwarding needs their
/// zero-sized provider tags as valid type arguments.
#[must_use]
pub fn type_arg_to_rust(codegen: &RustCodegen<'_>, type_id: TypeId, types: &TypeTable) -> String {
    match types.get(type_id) {
        Type::Primitive(Primitive::Never) => "std::convert::Infallible".to_owned(),
        Type::Param(name) => {
            match radix_types::parse_explicit_size(codegen.resolve_symbol(*name)) {
                Some(radix_types::ExplicitSize::Natural(value)) => value.to_string(),
                Some(radix_types::ExplicitSize::Name(name)) => name.to_owned(),
                Some(radix_types::ExplicitSize::Shape(_)) | None => {
                    type_to_rust(codegen, type_id, types)
                }
            }
        }
        Type::TensorEdgePolicy(policy) => match policy {
            radix_types::BuiltinTensorEdgePolicy::Clamp => "faber::ClampEdgePolicy".to_owned(),
            radix_types::BuiltinTensorEdgePolicy::Reflect => "faber::ReflectEdgePolicy".to_owned(),
            radix_types::BuiltinTensorEdgePolicy::Wrap => "faber::WrapEdgePolicy".to_owned(),
        },
        _ => type_to_rust(codegen, type_id, types),
    }
}

/// Render an ad-hoc record as a deterministic structural Rust shape.
///
/// Records are backed by an unordered field map. Sorting by source label keeps
/// all target emitters stable and makes equivalent ratio declarations render
/// identically. Generation replaces this focused fallback with a named carrier.
fn record_to_rust(
    codegen: &RustCodegen<'_>,
    fields: &handroll::FxHashMap<Symbol, TypeId>,
    types: &TypeTable,
) -> String {
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let rendered = fields
        .into_iter()
        .map(|(name, ty)| {
            format!(
                "{}: {}",
                codegen.rust_field_ident(*name),
                type_to_rust(codegen, *ty, types)
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("struct {{ {rendered} }}")
}

/// Whether a generated Rust carrier can derive `PartialEq`.
///
/// SCR-06 fallback only: this carrier-shape recursion decides derive policy
/// solely when no representation-plan row covers the declaration. When a plan
/// row exists, [`planned_derive_attributes`] is the authority (R-PLAN-03) and
/// this predicate must not override it. Full removal is the SCR-10 audit's
/// removal oracle, after production emission installs the plan.
pub(super) fn type_supports_partial_eq(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> bool {
    partial_eq_support(codegen, type_id, types, &mut FxHashSet::default())
}

/// Whether a Rust carrier has the strict, reflexive value shape admitted as a
/// Faber map key or set element. This is the conservative fallback used when
/// no target-neutral representation-plan row is installed.
pub(super) fn type_supports_hash(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> bool {
    hash_support(codegen, type_id, types, &mut FxHashSet::default())
}

fn hash_support(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
    visiting: &mut FxHashSet<TypeId>,
) -> bool {
    if !visiting.insert(type_id) {
        return true;
    }
    let supported = match types.get(type_id) {
        Type::Primitive(
            Primitive::Int
            | Primitive::Bool
            | Primitive::Ascii
            | Primitive::String
            | Primitive::Instant
            | Primitive::None,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Ascii, _)
        | Type::ModularWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::SaturatingWord(_) => true,
        Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => false,
        Type::Option(inner) | Type::Alias(_, inner) => {
            hash_support(codegen, *inner, types, visiting)
        }
        Type::Tuple(elements) => elements
            .iter()
            .all(|element| hash_support(codegen, *element, types, visiting)),
        Type::Struct(def_id) => {
            codegen.heritage().struct_item(*def_id).is_some()
                && codegen
                    .struct_instance_fields(*def_id)
                    .iter()
                    .all(|field| !field.shared && hash_support(codegen, field.ty, types, visiting))
        }
        Type::Enum(def_id) => codegen.enum_item(*def_id).is_some_and(|enum_item| {
            enum_item
                .commune_fields
                .iter()
                .chain(
                    enum_item
                        .variants
                        .iter()
                        .flat_map(|variant| variant.fields.iter()),
                )
                .all(|field| hash_support(codegen, field.ty, types, visiting))
        }),
        Type::Applied(base, args) => {
            hash_support(codegen, *base, types, visiting)
                && args.iter().all(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        hash_support(codegen, *id, types, visiting)
                    }
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => true,
                })
        }
        Type::Param(_) => true,
        // Collections and floating carriers are deliberately excluded by D3.4;
        // remaining shapes lack a proven Rust Hash carrier here.
        _ => false,
    };
    visiting.remove(&type_id);
    supported
}

// ── SCR-06 planned declaration consumption ───────────────────────────────────

/// The installed plan row covering one carrier `TypeId`, when present.
pub(super) fn plan_row_for_type<'a>(
    codegen: &'a RustCodegen<'_>,
    type_id: TypeId,
) -> Option<&'a TypeRepresentationPlan> {
    codegen
        .representation_plan()
        .and_then(|plan| plan.types.get(&type_id))
}

/// The installed plan row covering a nominal declaration (`Type::Struct` /
/// `Type::Enum` with this `DefId`), when present.
pub(super) fn plan_row_for_nominal<'a>(
    codegen: &'a RustCodegen<'_>,
    types: &TypeTable,
    def_id: DefId,
) -> Option<(TypeId, &'a TypeRepresentationPlan)> {
    let plan = codegen.representation_plan()?;
    plan.types.iter().find_map(|(type_id, row)| {
        matches!(types.get(*type_id), Type::Struct(owner) | Type::Enum(owner) if *owner == def_id)
            .then(|| (*type_id, row))
    })
}

/// The planned derive attribute line for one declaration (R-PLAN-03).
///
/// Derives render only when the plan row proves both Faber semantics and the
/// emitted carrier: `Clone`/`Copy` from duplication proofs, `PartialEq`/`Eq`
/// from equality proofs, `Hash` only when hash eligibility and strict equality
/// are both proven, `Debug` from carrier eligibility.
#[must_use]
pub(super) fn planned_derive_attributes(row: &TypeRepresentationPlan) -> String {
    derive_attribute_line(row, true)
}

/// [`planned_derive_attributes`] without `Debug`: the `genus` / `discretio`
/// carriers implement `Debug` by hand so `print` shows the construction
/// literal (D2.8) instead of derive-shaped `Name { field: value }`.
#[must_use]
pub(super) fn planned_derive_attributes_manual_debug(row: &TypeRepresentationPlan) -> String {
    derive_attribute_line(row, false)
}

fn derive_attribute_line(row: &TypeRepresentationPlan, with_debug: bool) -> String {
    let eligible = |d: &DeriveEligibility| matches!(d, DeriveEligibility::Eligible);
    let mut derives = Vec::new();
    if eligible(&row.derives.clone) {
        derives.push("Clone");
    }
    if eligible(&row.derives.copy) {
        derives.push("Copy");
    }
    if eligible(&row.derives.partial_eq) {
        derives.push("PartialEq");
    }
    if eligible(&row.derives.eq) {
        derives.push("Eq");
    }
    if eligible(&row.derives.hash) {
        derives.push("Hash");
    }
    if with_debug && eligible(&row.derives.debug) {
        derives.push("Debug");
    }
    format!("#[derive({})]", derives.join(", "))
}

/// Whether a plan row proves strict equality for one member type, when a row
/// exists. Union wrapper derives consume this per member; members without a
/// row keep the fallback carrier check.
pub(super) fn planned_partial_eq(codegen: &RustCodegen<'_>, type_id: TypeId) -> Option<bool> {
    Some(matches!(
        plan_row_for_type(codegen, type_id)?.derives.partial_eq,
        DeriveEligibility::Eligible
    ))
}

/// Whether the plan admits const-generic preservation of solved size
/// arguments for one carrier `TypeId` (R-PLAN-04/R-PLAN-05).
///
/// `Preserve` keeps the const-generic slot; every other decision (checked
/// boundary, closed-world erase, unsupported) drops it. `None` (no row) keeps
/// the fallback width-position mechanism.
pub(super) fn plan_preserves_const_generics(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
) -> Option<bool> {
    Some(matches!(
        plan_row_for_type(codegen, type_id)?.index_fidelity,
        IndexFidelity::Preserve(_)
    ))
}

/// Whether the plan requires the checked-boundary revalidation attribute on
/// one carrier (R-PLAN-05): an erased indexed distinction must be
/// revalidated at the generated package boundary.
pub(super) fn plan_requires_boundary_validation(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
) -> bool {
    codegen.representation_plan().is_some_and(|plan| {
        plan.attributes.get(&type_id) == Some(&PlanAttribute::ValidateIndexedBoundary)
    })
}

/// The installed plan row covering an enum declaration, keyed by its
/// declaration name (`HirEnum` carries no `DefId`; module names are unique,
/// so the resolved name identifies the nominal def).
pub(super) fn plan_row_for_enum_name<'a>(
    codegen: &'a RustCodegen<'_>,
    types: &TypeTable,
    name: Symbol,
) -> Option<(TypeId, &'a TypeRepresentationPlan)> {
    let plan = codegen.representation_plan()?;
    plan.types
        .iter()
        .find_map(|(type_id, row)| match types.get(*type_id) {
            Type::Enum(owner) if codegen.resolve_def(*owner) == codegen.resolve_symbol(name) => {
                Some((*type_id, row))
            }
            _ => None,
        })
}

/// The installed plan row covering one generic type parameter (`Type::Param`
/// with this name), when present (R-PLAN-04).
pub(super) fn plan_row_for_param<'a>(
    codegen: &'a RustCodegen<'_>,
    types: &TypeTable,
    name: Symbol,
) -> Option<&'a TypeRepresentationPlan> {
    let plan = codegen.representation_plan()?;
    plan.types
        .iter()
        .find(|(type_id, _)| matches!(types.get(**type_id), Type::Param(sym) if *sym == name))
        .map(|(_, row)| row)
}

/// Visibility planned for one function boundary (R-PLAN-07), when settled.
pub(super) fn planned_item_visibility(
    codegen: &RustCodegen<'_>,
    def_id: DefId,
) -> Option<ItemVisibility> {
    let row = codegen.representation_plan()?.functions.get(&def_id)?;
    match row.visibility {
        visibility @ (ItemVisibility::Public
        | ItemVisibility::Package
        | ItemVisibility::ModulePrivate) => Some(visibility),
        ItemVisibility::Unknown(_) => None,
    }
}

fn partial_eq_support(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
    seen: &mut FxHashSet<TypeId>,
) -> bool {
    // Every child must support equality. An unsupported node therefore ends
    // this whole query, so each node only needs checking once, even on a DAG.
    // A back edge through a recursive container is not itself a refusal.
    if !seen.insert(type_id) {
        return true;
    }

    match types.get(type_id) {
        // Erased value carriers mirror the comparability screen's refuse set
        // (`equality_comparability.rs`): never structurally equal.
        Type::Primitive(
            Primitive::Value | Primitive::Json | Primitive::Regex | Primitive::Match,
        ) => false,
        Type::Primitive(_)
        | Type::SizedNumeric(..)
        | Type::ModularWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::SizedInstant(_) => true,
        // A generic parameter is conditionally equal: the derived impl carries
        // `T: PartialEq` bounds, so a mixed generic carrier derives alongside a
        // fully concrete one.
        Type::Param(_) => true,
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Range(element, _)
        | Type::Option(element)
        | Type::Ref(_, element) => partial_eq_support(codegen, *element, types, seen),
        Type::Map(key, value) | Type::Ledger(key, value) => {
            partial_eq_support(codegen, *key, types, seen)
                && partial_eq_support(codegen, *value, types, seen)
        }
        Type::Record(fields) => fields
            .values()
            .all(|field| partial_eq_support(codegen, *field, types, seen)),
        Type::Struct(def_id) => {
            // Frame handles and their directional views are live capabilities,
            // never reflexively equal: a carrier holding one must drop its
            // derived equality rather than derive on the frame.
            if codegen.is_frame_stream_def(*def_id) || codegen.is_runtime_frame_carrier_def(*def_id)
            {
                return false;
            }
            if codegen.heritage().struct_item(*def_id).is_some() {
                codegen
                    .struct_instance_fields(*def_id)
                    .iter()
                    .all(|field| partial_eq_support(codegen, field.ty, types, seen))
            } else {
                codegen
                    .imported_struct_decl_fields(*def_id)
                    .is_some_and(|fields| {
                        fields
                            .iter()
                            .all(|field_ty| partial_eq_support(codegen, *field_ty, types, seen))
                    })
            }
        }
        // Explicit enums use the same declaration-level derive. Imported
        // enums consult carried producer declarations and fail closed when
        // uncarried or only partially snapshotted.
        Type::Enum(def_id) => {
            if let Some(enum_item) = codegen.enum_item(*def_id) {
                enum_item
                    .commune_fields
                    .iter()
                    .chain(
                        enum_item
                            .variants
                            .iter()
                            .flat_map(|variant| variant.fields.iter()),
                    )
                    .all(|field| partial_eq_support(codegen, field.ty, types, seen))
            } else {
                codegen
                    .imported_enum_decl_fields(*def_id)
                    .is_some_and(|fields| {
                        fields
                            .iter()
                            .all(|field_ty| partial_eq_support(codegen, *field_ty, types, seen))
                    })
            }
        }
        Type::Alias(_, resolved) => partial_eq_support(codegen, *resolved, types, seen),
        Type::Applied(base, args) => {
            partial_eq_support(codegen, *base, types, seen)
                && args.iter().all(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        partial_eq_support(codegen, *id, types, seen)
                    }
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => true,
                })
        }
        Type::Union(members) => {
            if members.is_empty() {
                false
            } else if members
                .iter()
                .any(|member| matches!(types.get(*member), Type::Primitive(Primitive::None)))
                && members.len() == 2
            {
                // Nullable unions lower to `Option<T>`, not to the sealed
                // wrapper. Option equality needs only the non-null member.
                members
                    .iter()
                    .filter(|member| {
                        !matches!(types.get(**member), Type::Primitive(Primitive::None))
                    })
                    .all(|member| partial_eq_support(codegen, *member, types, seen))
            } else if crate::heritage::union_is_nominal(members, types) {
                members
                    .iter()
                    .all(|member| partial_eq_support(codegen, *member, types, seen))
            } else {
                // Primitive/erased unions use the runtime value carrier, which
                // owns its own PartialEq implementation.
                true
            }
        }
        Type::Tuple(elements) => elements
            .iter()
            .all(|element| partial_eq_support(codegen, *element, types, seen)),
        Type::BoundedString { .. } | Type::BoundedAscii { .. } | Type::BoundedBytes { .. } => true,
        // These runtime carriers are intentionally not PartialEq-capable at
        // the Rust target, or are rejected before declaration emission.
        // `Set`, `Vector` and `Matrix` join the comparability screen's refuse
        // set here so both layers refuse the same shapes.
        Type::Set(_)
        | Type::Vector(_, _)
        | Type::Matrix(_, _)
        | Type::TensorEdgePolicy(_)
        | Type::Queue(_)
        | Type::BoundedQueue { .. }
        | Type::Stack(_)
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Tensor(_, _)
        | Type::Sparse(_, _)
        | Type::Atomic(_)
        | Type::Complex(_)
        | Type::Rational
        | Type::Interface(_)
        | Type::Func(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Intersection(_)
        | Type::Space(_)
        | Type::Point(_)
        | Type::Error => false,
    }
}

/// Resolve `Type::Alias` chains to the underlying target type.
///
/// By-value Rust positions are `Sized`, so callers must inspect the resolved
/// target (for example an interface) rather than the alias wrapper.
fn resolve_alias_target(types: &TypeTable, type_id: TypeId) -> &Type {
    let mut current = type_id;
    loop {
        match types.get(current) {
            Type::Alias(_, resolved) => current = *resolved,
            other => return other,
        }
    }
}

/// Whether a `Type::Interface` renders as an unsized `dyn Trait` object rather
/// than a sized runtime carrier.
///
/// Library runtime types and runtime interface types are concrete `Sized` Rust
/// types; only the `dyn Trait` trait-object renderings are unsized.
pub(super) fn interface_renders_as_dyn_trait(codegen: &RustCodegen<'_>, def_id: DefId) -> bool {
    codegen.library_runtime_type(def_id).is_none()
        && codegen.runtime_interface_type(def_id).is_none()
}

/// The unsized dispatch shape a by-value position must box (U2).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum BoxedDynTarget {
    /// `Box<dyn Trait>` for an interface def.
    Interface(DefId),
    /// `Box<dyn ComposedTrait>` for an `∩` intersection type.
    Intersection(TypeId),
}

/// Resolve a target type to its boxed trait-object shape when by-value
/// positions require `Box::new(…)`, or `None` for sized carriers.
///
/// Covers bare interfaces and `∩` intersections (U2): interfaces box as
/// `Box<dyn Trait>`, intersections as `Box<dyn ComposedTrait>`.
///
/// Value-construction sites (returns, local inits, owned call args, literal
/// fields) use this to decide whether the emitted value needs `Box::new(…)`.
pub(super) fn boxed_dyn_target(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> Option<BoxedDynTarget> {
    match resolve_alias_target(types, type_id) {
        Type::Interface(def_id) => {
            if interface_renders_as_dyn_trait(codegen, *def_id) {
                Some(BoxedDynTarget::Interface(*def_id))
            } else {
                None
            }
        }
        Type::Intersection(_) => Some(BoxedDynTarget::Intersection(type_id)),
        _ => None,
    }
}

/// Back-compat seam: the interface def when a by-value position boxes a bare
/// interface, else `None`. Callers that need the wider shapes (abstract
/// genera, intersections) use [`boxed_dyn_target`].
pub(super) fn boxed_dyn_interface_target(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> Option<DefId> {
    match boxed_dyn_target(codegen, type_id, types) {
        Some(BoxedDynTarget::Interface(def_id)) => Some(def_id),
        _ => None,
    }
}

/// Render a Faber function type as Rust: a shared `Rc<dyn Fn(…) -> R>`.
///
/// Operator ruling 2026-09-24: an unmarked closure shares its enclosing
/// scope, so a function value is a shared, possibly capturing callable. One
/// spelling serves every position (locals, fields, returns, lists, and
/// parameters): capturing closures inhabit it, clones are reference-count
/// bumps, and recursive readers stay one non-generic type (no ER-23
/// monomorphization blowup).
///
/// `sig.err` is kept: failable types emit `Result<T, E_rust>` via
/// [`failable_error_type_to_rust`]. Unsupported `E` is `Err(CodegenError)`
/// with a structured `issue` — never silent `Fn(A) -> T`.
pub(super) fn func_type_to_rust(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    sig: &radix_types::FuncSig,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    render_callable_type(codegen, type_id, sig, types, false)
}

/// Give a directly invoked closure its callable signature without allocating it.
pub(crate) fn borrowed_callable_type_to_rust(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    sig: &radix_types::FuncSig,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    render_callable_type(codegen, type_id, sig, types, true)
}

fn render_callable_type(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    sig: &radix_types::FuncSig,
    types: &TypeTable,
    borrowed: bool,
) -> Result<String, CodegenError> {
    // An indirect bounded return can originate from any borrowed argument.
    // Unlike a named function's ABI, this callable type has no body-specific
    // provenance, so give its borrowed arguments a common, call-scoped lifetime.
    let bounded_return = types.is_ref_view(sig.ret) && types.is_bounded_buffer(sig.ret);
    // Callable types can nest, including in a named bounded-return function.
    // Give each signature its own binder so it never shadows a surrounding one.
    let lifetime = bounded_return.then(|| format!("'__faber_callable{}", type_id.0));
    let with_view_lifetime = |ty| {
        let rendered = type_to_rust(codegen, ty, types);
        if let Some(lifetime) = &lifetime
            && let Some(payload) = rendered.strip_prefix('&')
        {
            format!("&{lifetime} {payload}")
        } else {
            rendered
        }
    };
    let params: Vec<String> = sig
        .params
        .iter()
        .map(|p| with_view_lifetime(p.ty))
        .collect();
    let ret = with_view_lifetime(sig.ret);

    let outcome = if sig.err.is_some() {
        let err_rust =
            failable_error_type_to_rust(codegen, sig.err, types).map_err(|mut err| {
                if let Some(arg) = err.args.iter_mut().find(|arg| arg.name == "issue") {
                    if arg.value == "codegen_unsupported_not_yet" {
                        arg.value = "rust_failable_func_type_unsupported".to_owned();
                    }
                } else {
                    err.args.push(DiagnosticArg::new(
                        "issue",
                        "rust_failable_func_type_unsupported",
                    ));
                }
                err
            })?;
        // `Result<! , E>` still requires the unstable never_type feature; the
        // named-function path already spells its success `Infallible`, and a
        // `(A) → never ⇥ E` callable must name the same carrier to bind it.
        let success = if types.equals(sig.ret, types.primitive(Primitive::Never)) {
            "std::convert::Infallible"
        } else {
            ret.as_str()
        };
        format!("Result<{success}, {err_rust}>")
    } else {
        ret
    };

    if sig.is_async {
        return Ok(format!("impl Future<Output = {outcome}>"));
    }

    let binder = lifetime.map_or_else(String::new, |lifetime| format!("for<{lifetime}> "));
    let callable = format!("dyn {binder}Fn({}) -> {outcome}", params.join(", "));
    if borrowed {
        Ok(format!("&{callable}"))
    } else {
        Ok(format!("std::rc::Rc<{callable}>"))
    }
}

fn generate_function_type(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    sig: &radix_types::FuncSig,
    types: &TypeTable,
) -> String {
    func_type_to_rust(codegen, type_id, sig, types)
        .unwrap_or_else(|err| format!("/* {} */", err.message))
}

/// Whether `type_id` is a (possibly aliased) Faber function value.
pub(super) fn type_is_function_value(type_id: TypeId, types: &TypeTable) -> bool {
    matches!(resolve_alias_target(types, type_id), Type::Func(_))
}

/// Render a type in function-parameter position.
///
/// Function values share the one `Rc<dyn Fn>` spelling of every position
/// (see [`func_type_to_rust`]); non-function types match [`type_to_rust`].
/// By-value interface boxing stays with [`owned_type_to_rust`].
pub fn parameter_type_to_rust(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> String {
    type_to_rust(codegen, type_id, types)
}

/// Render a type for a Rust by-value (owned) position, which requires a `Sized` value.
///
/// Bare trait-object interfaces (`dyn Trait`) are unsized and cannot stand alone
/// as a function return type, an owned parameter, a struct/enum field, or a
/// local binding type. This wraps them in `Box<dyn Trait>` so generated Rust
/// compiles. Sized runtime carriers and all non-interface types pass through
/// unchanged. Type-position rendering ([`type_to_rust`]) is unaffected and still
/// emits `dyn Trait` for borrow positions (`&dyn Trait`, `&mut dyn Trait`).
pub fn owned_type_to_rust(codegen: &RustCodegen<'_>, type_id: TypeId, types: &TypeTable) -> String {
    if boxed_dyn_interface_target(codegen, type_id, types).is_some() {
        format!("Box<{}>", type_to_rust(codegen, type_id, types))
    } else {
        type_to_rust(codegen, type_id, types)
    }
}

/// Original Faber spelling of `type_id` as a trailing annotation comment.
fn faber_annotation(codegen: &RustCodegen<'_>, type_id: TypeId, types: &TypeTable) -> String {
    let resolve_def = |def_id| codegen.resolve_def(def_id).to_owned();
    crate::format_type::format_faber_type(type_id, types, codegen.interner(), &resolve_def)
}

/// Render `tensor<elem, Figura>` as `faber::Tensor<rust_elem>` with a Faber
/// annotation comment; a non-native integer element rides the bit-packed
/// `faber::TensorPacked` carrier.
fn tensor_to_rust(
    codegen: &RustCodegen<'_>,
    elem: TypeId,
    type_id: TypeId,
    types: &TypeTable,
) -> String {
    let faber_ty = faber_annotation(codegen, type_id, types);
    if packed_tensor_element_width(elem, types).is_some() {
        return format!("faber::TensorPacked /* {faber_ty} */");
    }
    let rust_elem = type_to_rust(codegen, elem, types);
    format!("faber::Tensor<{rust_elem}> /* {faber_ty} */")
}

/// The `(bits, carrier)` of a packed tensor element (`u1`–`u63`, `i2`–`i63`
/// excluding `{8, 16, 32}`), or `None` for any other element.
pub(crate) fn packed_tensor_element_width(
    elem: TypeId,
    types: &TypeTable,
) -> Option<(u8, &'static str)> {
    let bare = crate::float_cell::bare_view(types, elem);
    let Type::SizedNumeric(Primitive::Int, width) = bare else {
        return None;
    };
    if !width.is_non_native_int() {
        return None;
    }
    let bits = width.int_bit_width()?;
    let signed = matches!(width, radix_types::NumericWidth::SignedBits(_));
    let carrier = match (signed, width.native_carrier_bits()?) {
        (false, 8) => "u8",
        (false, 16) => "u16",
        (false, 32) => "u32",
        (false, _) => "u64",
        (true, 8) => "i8",
        (true, 16) => "i16",
        (true, 32) => "i32",
        (true, _) => "i64",
    };
    Some((u8::try_from(bits).ok()?, carrier))
}

/// Emit the tensor's flattened-data accessor for its element carrier.
/// Dense tensors use the runtime's inferred element type; packed tensors must
/// select the native word carrier explicitly for Rust to infer `planata`.
pub(crate) fn packed_planata(elem: TypeId, types: &TypeTable) -> String {
    match packed_tensor_element_width(elem, types) {
        Some((_, carrier)) => format!(".planata::<{carrier}>()"),
        None => ".planata()".to_owned(),
    }
}

/// Render `sparsa<elem, Figura>` as a `faber::Sparsa<T>` type.
fn sparsa_to_rust(
    codegen: &RustCodegen<'_>,
    elem: TypeId,
    type_id: TypeId,
    types: &TypeTable,
) -> String {
    let rust_elem = type_to_rust(codegen, elem, types);
    format!(
        "faber::Sparsa<{rust_elem}> /* {} */",
        faber_annotation(codegen, type_id, types)
    )
}

/// Render `vector<elem, size N>` as a fixed-size Rust array when width is literal.
fn vector_to_rust(
    codegen: &RustCodegen<'_>,
    elem: TypeId,
    width: IndexId,
    type_id: TypeId,
    types: &TypeTable,
) -> String {
    let rust_elem = type_to_rust(codegen, elem, types);
    let faber_ty = faber_annotation(codegen, type_id, types);
    if let Some(n) = crate::vector_width::literal_vector_width(width, types) {
        return format!("[{rust_elem}; {n}] /* {faber_ty} */");
    }
    // WHY: size params are Rust const generics (S0-G3R), so a parametric
    // width stays width-preserving. Infer/Unspecified widths lower as
    // runtime Vec until host vector codegen ships.
    if let radix_types::IndexExpr::Param(symbol) = types.get_index(width) {
        let name = codegen.interner().resolve(*symbol);
        return format!("[{rust_elem}; {name}] /* {faber_ty} */");
    }
    format!("Vec<{rust_elem}> /* {faber_ty} */")
}

/// Render `matrix<elem, [R, C]>` as a nested fixed-size Rust array when shape is literal.
fn matrix_to_rust(
    codegen: &RustCodegen<'_>,
    elem: TypeId,
    shape: IndexId,
    type_id: TypeId,
    types: &TypeTable,
) -> String {
    let rust_elem = type_to_rust(codegen, elem, types);
    let faber_ty = faber_annotation(codegen, type_id, types);
    if let Some((rows, columns)) = crate::matrix_shape::literal_matrix_shape(shape, types) {
        return format!("[[{rust_elem}; {columns}]; {rows}] /* {faber_ty} */");
    }
    // WHY: size params are Rust const generics (S0-G3R/S0-G4), so a parametric
    // matrix shape stays width-preserving. Infer/Unspecified dims lower as
    // runtime Vec until host matrix codegen ships.
    if let radix_types::IndexExpr::Tuple(dims) = types.get_index(shape)
        && let [rows, columns] = dims.as_slice()
        && let (Some(rows_dim), Some(columns_dim)) = (
            matrix_dim_to_rust(codegen, *rows, types),
            matrix_dim_to_rust(codegen, *columns, types),
        )
    {
        return format!("[[{rust_elem}; {columns_dim}]; {rows_dim}] /* {faber_ty} */");
    }
    format!("Vec<Vec<{rust_elem}>> /* {faber_ty} */")
}

/// A matrix dimension that renders width-preserving: a literal or a
/// const-generic size param name. Infer/Unspecified dims return None so the
/// caller falls back to the runtime `Vec` carrier.
fn matrix_dim_to_rust(
    codegen: &RustCodegen<'_>,
    dim: IndexId,
    types: &TypeTable,
) -> Option<String> {
    match types.get_index(dim) {
        radix_types::IndexExpr::Literal(value) => Some(value.to_string()),
        radix_types::IndexExpr::Param(symbol) => {
            Some(codegen.interner().resolve(*symbol).to_owned())
        }
        _ => None,
    }
}

fn primitive_to_rust(codegen: &RustCodegen<'_>, prim: Primitive) -> String {
    match prim {
        Primitive::Ascii => "faber::Ascii",
        Primitive::String => "String",
        Primitive::Int | Primitive::Signed | Primitive::Decimal => "i64",
        Primitive::Unsigned => "u64",
        Primitive::Float => "f64",
        Primitive::Bool => "bool",
        Primitive::None | Primitive::Void => "()", // local nil initializers choose Option<()> at the statement boundary
        Primitive::Never => "!",
        Primitive::Json => "faber::Json",
        Primitive::Unknown | Primitive::Value => codegen.value_rust_ident(),
        Primitive::Bytes => "Vec<u8>",
        Primitive::Regex => "faber::Regex",
        Primitive::Match => "faber::Match",
        Primitive::Instant => "faber::Instans",
    }
    .to_owned()
}

/// Whether `err_ty` can lower to a Rust `Result::Err` payload for v1 failable codegen.
fn is_supported_failable_error_type(ty: &Type, types: &TypeTable) -> bool {
    match ty {
        Type::Primitive(prim) => matches!(
            prim,
            Primitive::String
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Decimal
                | Primitive::Float
                | Primitive::Bool
                | Primitive::Ascii
                | Primitive::Bytes
                | Primitive::Regex
                | Primitive::Instant
                | Primitive::Unknown
                | Primitive::Value
                | Primitive::Never
        ),
        Type::SizedNumeric(..) | Type::Struct(_) | Type::Enum(_) => true,
        Type::Alias(_, resolved) => is_supported_failable_error_type(types.get(*resolved), types),
        Type::Array(inner) | Type::Option(inner) | Type::Ref(_, inner) => {
            is_supported_failable_error_type(types.get(*inner), types)
        }
        // U2: union channels ride the sealed wrapper enum (nominal members)
        // or the dynamic value carrier (primitive members). The members must
        // each be supportable payloads; a nominal member is not erased.
        Type::Union(members) => members
            .iter()
            .all(|member| is_supported_failable_error_type(types.get(*member), types)),
        // U2: interface channels box their trait-object payload
        // (`Result<T, Box<dyn Trait>>`) — the E slot stays Sized.
        Type::Interface(_) => true,
        _ => false,
    }
}

/// Whether a nominal def renders as a type surface in this unit: a local
/// genus/enum item, a registered import type path, a library runtime type, or
/// a frame builtin. Remapped foreign defs that kept their raw sibling def id
/// (unexported imports) alias arbitrary entry defs — often function items —
/// and must never be emitted as a type name (rustc E0747).
fn nominal_def_resolves_as_type(codegen: &RustCodegen<'_>, def_id: radix_hir::DefId) -> bool {
    // A variant def is a value constructor of its enum, never a type name.
    if codegen.variant_info(def_id).is_some() {
        return false;
    }
    codegen.imported_namespace_type_path(def_id).is_some()
        || codegen.library_runtime_type(def_id).is_some()
        || codegen.is_frame_stream_def(def_id)
        || codegen.heritage().struct_item(def_id).is_some()
        || codegen.enum_item(def_id).is_some()
}

/// Whether an error type can be emitted as a payload name in this unit.
/// Shape support is [`is_supported_failable_error_type`]; this adds the
/// nominal def-surface check so a raw foreign def falls back to the catch
/// binding's error union instead of emitting a def-collision name.
pub(super) fn error_type_resolves_for_emission(
    codegen: &RustCodegen<'_>,
    type_id: TypeId,
    types: &TypeTable,
) -> bool {
    match types.get(type_id) {
        Type::Alias(_, resolved) | Type::Array(resolved) => {
            error_type_resolves_for_emission(codegen, *resolved, types)
        }
        Type::Struct(def_id) | Type::Enum(def_id) => nominal_def_resolves_as_type(codegen, *def_id),
        _ => true,
    }
}

/// Effective alternate-exit type for a failable function at a call/propagation site.
///
/// Functions that throw without a declared `⇥` channel still lower to `String`
/// errors on the Rust backend.
pub(super) fn effective_failable_error_type(
    declared_err_ty: Option<TypeId>,
    types: &TypeTable,
) -> TypeId {
    declared_err_ty.unwrap_or_else(|| types.primitive(Primitive::String))
}

/// Render the Rust error type for a failable function signature or boundary.
pub(super) fn failable_error_type_to_rust(
    codegen: &RustCodegen<'_>,
    declared_err_ty: Option<TypeId>,
    types: &TypeTable,
) -> Result<String, CodegenError> {
    let err_ty = effective_failable_error_type(declared_err_ty, types);
    if !is_supported_failable_error_type(types.get(err_ty), types) {
        return Err(CodegenError::not_yet(
            format!(
                "declared alternate-exit type `{}` cannot be emitted as a Rust error payload",
                type_to_rust(codegen, err_ty, types)
            ),
            Vec::new(),
        ));
    }
    if matches!(types.get(err_ty), Type::Primitive(Primitive::Never)) {
        return Ok("std::convert::Infallible".to_owned());
    }
    // U2: an interface error channel boxes its trait-object payload
    // (`Box<dyn Trait>`) — `Result`'s E slot must be Sized.
    Ok(owned_type_to_rust(codegen, err_ty, types))
}

/// Whether a throw payload should stringify into `String` for the active error channel.
pub(super) fn throw_payload_stringifies(err_ty: Option<TypeId>, types: &TypeTable) -> bool {
    match err_ty {
        None => true,
        Some(ty) => matches!(types.get(ty), Type::Primitive(Primitive::String)),
    }
}

/// Reject `?` propagation when callee and caller disagree on the alternate-exit type.
///
/// `TypeId` identity is not enough: aliases intern separately, and staged-carrier
/// failable chains (dense-rmsnorm / dense-model) arrive with a tensor-shaped or
/// remapped-foreign callee error versus the enclosing String / `MathError`
/// channel. Typecheck already accepted those programs; this check must not
/// reject that pattern.
pub(super) fn ensure_matching_failable_error_types(
    codegen: &RustCodegen<'_>,
    caller_err: Option<TypeId>,
    callee_err: Option<TypeId>,
    types: &TypeTable,
) -> Result<(), CodegenError> {
    let caller = effective_failable_error_type(caller_err, types);
    let callee = effective_failable_error_type(callee_err, types);
    if types.equals(caller, callee)
        || staged_carrier_failable_types_compatible(types, caller, callee)
    {
        return Ok(());
    }

    Err(CodegenError {
        message: format!(
            "failable call error type mismatch: callee uses `{}` but enclosing function uses `{}`",
            type_to_rust(codegen, callee, types),
            type_to_rust(codegen, caller, types)
        ),
        args: vec![DiagnosticArg::new(
            "issue",
            "rust_failable_error_type_mismatch",
        )],
    })
}

fn resolved_error_type_id(types: &TypeTable, type_id: TypeId) -> TypeId {
    let mut current = type_id;
    loop {
        match types.get(current) {
            Type::Alias(_, resolved) | Type::Option(resolved) | Type::Ref(_, resolved) => {
                current = *resolved;
            }
            _ => return current,
        }
    }
}

/// Tensor-shaped or nominal error payload (`TensorError`, `MathError`, or a
/// remapped-foreign `DefId` that interned as `Enum`/`Struct` and renders as
/// `tensor`).
fn is_staged_carrier_error_type(types: &TypeTable, type_id: TypeId) -> bool {
    matches!(
        types.get(resolved_error_type_id(types, type_id)),
        Type::Tensor(..) | Type::Struct(_) | Type::Enum(_)
    )
}

fn is_implicit_string_error_type(types: &TypeTable, type_id: TypeId) -> bool {
    matches!(
        types.get(resolved_error_type_id(types, type_id)),
        Type::Primitive(Primitive::String)
    )
}

/// Accept the dense-stack staged-carrier mismatch: tensor / remapped nominal
/// versus String or another family error (`MathError`). Primitive-vs-primitive
/// heterogeneity (text vs integer) stays rejected.
fn staged_carrier_failable_types_compatible(
    types: &TypeTable,
    caller: TypeId,
    callee: TypeId,
) -> bool {
    let caller_staged = is_staged_carrier_error_type(types, caller);
    let callee_staged = is_staged_carrier_error_type(types, callee);
    (callee_staged && (caller_staged || is_implicit_string_error_type(types, caller)))
        || (caller_staged && (callee_staged || is_implicit_string_error_type(types, callee)))
}

/// Replace bound generic parameters with their call-site type arguments.
///
/// WHY: a call binds the callee's parameters (by turbofish, or by the
/// receiver's type arguments), but parameter types in the collected signature
/// still carry `Type::Param` nodes until remapped here so argument coercion
/// (for example `textus` `.to_string()`) sees concrete types.
pub(crate) fn substitute_bound_type_params(
    types: &TypeTable,
    bindings: &FxHashMap<Symbol, TypeId>,
    ty: TypeId,
) -> TypeId {
    if bindings.is_empty() {
        return ty;
    }
    remap_type_params(types, ty, bindings)
}

fn remap_type_params(
    types: &TypeTable,
    ty: TypeId,
    bindings: &FxHashMap<Symbol, TypeId>,
) -> TypeId {
    match types.get(ty).clone() {
        Type::Param(sym) => *bindings.get(&sym).unwrap_or(&ty),
        Type::Array(inner) => remap_unary(types, ty, inner, bindings, Type::Array),
        Type::BoundedArray { element, capacity } => {
            remap_unary(types, ty, element, bindings, |element| Type::BoundedArray {
                element,
                capacity,
            })
        }
        Type::RangedArray { element, min, max } => {
            remap_unary(types, ty, element, bindings, |element| Type::RangedArray {
                element,
                min,
                max,
            })
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => remap_unary(types, ty, element, bindings, |element| Type::Heap {
            element,
            capacity,
            direction,
        }),
        Type::BoundedQueue { element, capacity } => {
            remap_unary(types, ty, element, bindings, |element| Type::BoundedQueue {
                element,
                capacity,
            })
        }
        Type::BoundedStack { element, capacity } => {
            remap_unary(types, ty, element, bindings, |element| Type::BoundedStack {
                element,
                capacity,
            })
        }
        Type::Tuple(elements) => remap_list(types, ty, &elements, bindings, Type::Tuple),
        Type::Map(key, value) => remap_binary(types, ty, key, value, bindings, Type::Map),
        Type::Set(inner) => remap_unary(types, ty, inner, bindings, Type::Set),
        Type::Option(inner) => remap_unary(types, ty, inner, bindings, Type::Option),
        Type::Promise(inner) => remap_unary(types, ty, inner, bindings, Type::Promise),
        Type::PromiseFailable(success, alternate) => {
            let success = remap_type_params(types, success, bindings);
            let alternate = remap_type_params(types, alternate, bindings);
            let promise = if types.equals(alternate, types.primitive(Primitive::Never)) {
                Type::Promise(success)
            } else {
                Type::PromiseFailable(success, alternate)
            };
            types.find_equal(&promise).unwrap_or(ty)
        }
        Type::Cursor(inner) => remap_unary(types, ty, inner, bindings, Type::Cursor),
        Type::AsyncCursor(item, alternate) => {
            remap_binary(types, ty, item, alternate, bindings, Type::AsyncCursor)
        }
        Type::Range(inner, step) => {
            remap_unary(types, ty, inner, bindings, |inner| Type::Range(inner, step))
        }
        Type::Ref(mode, inner) => {
            remap_unary(types, ty, inner, bindings, |inner| Type::Ref(mode, inner))
        }
        Type::Tensor(elem, shape) => {
            remap_unary(types, ty, elem, bindings, |elem| Type::Tensor(elem, shape))
        }
        Type::Vector(elem, width) => {
            remap_unary(types, ty, elem, bindings, |elem| Type::Vector(elem, width))
        }
        Type::Matrix(elem, shape) => {
            remap_unary(types, ty, elem, bindings, |elem| Type::Matrix(elem, shape))
        }
        Type::Sparse(elem, shape) => {
            remap_unary(types, ty, elem, bindings, |elem| Type::Sparse(elem, shape))
        }
        Type::Applied(base, args) => {
            let base = remap_type_params(types, base, bindings);
            let args = args
                .iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => {
                        radix_types::AppliedArg::Type(remap_type_params(types, *id, bindings))
                    }
                    radix_types::AppliedArg::Size(id) => radix_types::AppliedArg::Size(*id),
                    radix_types::AppliedArg::Policy(policy) => {
                        radix_types::AppliedArg::Policy(*policy)
                    }
                })
                .collect::<Vec<_>>();
            types.find_equal(&Type::Applied(base, args)).unwrap_or(ty)
        }
        Type::Union(members) => remap_list(types, ty, &members, bindings, Type::Union),
        Type::Intersection(members) => {
            remap_list(types, ty, &members, bindings, Type::Intersection)
        }
        Type::Alias(def, inner) => {
            remap_unary(types, ty, inner, bindings, |inner| Type::Alias(def, inner))
        }
        Type::Func(sig) => {
            let substituted = radix_types::FuncSig {
                type_params: sig.type_params.clone(),
                params: sig
                    .params
                    .iter()
                    .map(|param| radix_types::ParamType {
                        ty: remap_type_params(types, param.ty, bindings),
                        mode: param.mode,
                        optional: param.optional,
                        sponte: param.sponte,
                    })
                    .collect(),
                ret: remap_type_params(types, sig.ret, bindings),
                err: sig.err.map(|err| remap_type_params(types, err, bindings)),
                is_async: sig.is_async,
                is_generator: sig.is_generator,
                is_capturing: sig.is_capturing,
                is_pure: sig.is_pure,
                is_readonly: sig.is_readonly,
                is_static: sig.is_static,
            };
            types.find_equal(&Type::Func(substituted)).unwrap_or(ty)
        }
        _ => ty,
    }
}

/// Remap the single child of a container type and merge the rebuilt shape
/// back into the table, keeping the original `TypeId` when no equal shape is
/// interned.
fn remap_unary(
    types: &TypeTable,
    ty: TypeId,
    inner: TypeId,
    bindings: &FxHashMap<Symbol, TypeId>,
    rebuild: impl FnOnce(TypeId) -> Type,
) -> TypeId {
    let inner = remap_type_params(types, inner, bindings);
    types.find_equal(&rebuild(inner)).unwrap_or(ty)
}

/// Remap both children of a two-slot type and merge the rebuilt shape back
/// into the table.
fn remap_binary(
    types: &TypeTable,
    ty: TypeId,
    left: TypeId,
    right: TypeId,
    bindings: &FxHashMap<Symbol, TypeId>,
    rebuild: impl FnOnce(TypeId, TypeId) -> Type,
) -> TypeId {
    let left = remap_type_params(types, left, bindings);
    let right = remap_type_params(types, right, bindings);
    types.find_equal(&rebuild(left, right)).unwrap_or(ty)
}

/// Remap every member of a homogeneous list type and merge the rebuilt shape
/// back into the table.
fn remap_list(
    types: &TypeTable,
    ty: TypeId,
    members: &[TypeId],
    bindings: &FxHashMap<Symbol, TypeId>,
    rebuild: impl FnOnce(Vec<TypeId>) -> Type,
) -> TypeId {
    let members = members
        .iter()
        .map(|member| remap_type_params(types, *member, bindings))
        .collect::<Vec<_>>();
    types.find_equal(&rebuild(members)).unwrap_or(ty)
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;

/// The Rust unsigned primitive that carries a raw-bits `bN`.
pub(crate) fn bits_carrier_rust(width: radix_types::BitsWidth) -> &'static str {
    match width {
        radix_types::BitsWidth::B8 => "u8",
        radix_types::BitsWidth::B16 => "u16",
        radix_types::BitsWidth::B32 => "u32",
        radix_types::BitsWidth::Width(128) => "u128",
        radix_types::BitsWidth::B64 | radix_types::BitsWidth::Width(_) => "u64",
    }
}
