//! Type spelling for the Go backend.
//!
//! Renders already-analyzed `TypeId` values as Go type text. Surfaces Go
//! cannot represent — matrix, atomic, and modular-word — fail closed,
//! as does the compiler sentinel `Type::Error`. Recovery and target-loose
//! surfaces (`ignotum`, unions, inference) emit `any`. Nested options
//! collapse to one pointer because Go nil does not encode option depth;
//! borrow modes are omitted. User types resolve through the [`GoCodegen`]
//! name catalog. Only types that appear in emitted HIR reach this speller.

use crate::{GoCodegen, go_binding_name, go_identifier_safe};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::MissingDefError;
use radix_codegen_shared::runtime_api::{
    INTERVALLUM_INTERVALLUM, MATRIX_MATRIX, MATRIX_NEW, REGEX_MATCH, REGEX_REGEX, SERMO_MEUS,
    SERMO_SERMO, SERMO_TUUS, SPARSA_SPARSA, TENSOR_TENSOR, VECTOR_VECTOR,
};
use radix_diagnostics::DiagnosticArg;
use radix_types::{DefId, Primitive, Type, TypeId, TypeTable};

/// Map a Faber type to its Go equivalent.
///
/// # Errors
///
/// Returns `CodegenError` when the type cannot be represented in Go.
#[allow(clippy::match_same_arms)]
#[allow(clippy::too_many_lines)]
pub fn type_to_go(codegen: &GoCodegen<'_>, type_id: TypeId) -> Result<String, CodegenError> {
    Ok(match codegen.types.get(type_id) {
        Type::Field { .. } => {
            return Err(CodegenError::not_yet(
                "domain-indexed field has no target lowering",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "field_target_unsupported",
                )],
            ));
        }
        Type::Space(_) | Type::Point(_) => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirGo,
            ));
        }
        Type::TensorEdgePolicy(_) => return Err(not_yet("tensor edge-policy marker")),
        Type::Bits(width) if width.is_non_byte() => {
            return Err(CodegenError::not_yet(
                format!(
                    "non-byte-aligned raw-bits type `{}` is not supported on the Go target",
                    width.faber_marker()
                ),
                vec![
                    radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "non_byte_bits_target_unsupported_not_yet",
                    ),
                    radix_diagnostics::DiagnosticArg::new("type", width.faber_marker()),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
        Type::Bits(width) => bits_carrier(*width).to_owned(),
        Type::Pages { .. } => return Err(not_yet("pages type")),
        Type::Primitive(prim) => primitive_to_go(codegen, *prim)?,
        Type::SizedNumeric(prim, width) => match prim {
            Primitive::Int | Primitive::Float => sized_numeric_to_go(*width).to_owned(),
            _ => primitive_to_go(codegen, *prim)?,
        },
        // Words ride the unsigned/sized Go carrier; Go arithmetic on it wraps
        // (`wrapping`) exactly as the word requires.
        Type::ModularWord(width) | Type::SaturatingWord(width) => {
            sized_numeric_to_go(*width).to_owned()
        }
        // A ranged cell rides its width's Go carrier; the range applies at the
        // store (`exact::generate_implicit_store`), never in the carrier.
        Type::RangedInt { width, .. } | Type::WitnessRangedInt { width, .. } => {
            sized_numeric_to_go(*width).to_owned()
        }
        Type::RangedFloat { width, .. } => policy_float_to_go(*width)?.to_owned(),
        Type::SymbolicFloat { .. } => return Err(not_yet("parameterized float type")),
        Type::SymbolicSigned { .. } | Type::SymbolicUnsigned { .. } => {
            return Err(not_yet("parameterized integer type"));
        }
        Type::SymbolicBits { .. } => {
            return Err(CodegenError::not_yet(
                "parameterized raw-bits type `bits[W]` is not supported on the Go target"
                    .to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "non_byte_bits_target_unsupported_not_yet",
                    ),
                    radix_diagnostics::DiagnosticArg::new("type", "bits[W]"),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
        Type::SymbolicDecimal { .. } => return Err(not_yet("parameterized decimal type")),
        Type::Rational => return Err(not_yet("rational type")),
        Type::Complex(_) => return Err(not_yet("complex type")),
        Type::Tensor(elem, _) => format!(
            "{}[{}]",
            codegen.rt_helper(&TENSOR_TENSOR)?,
            type_to_go(codegen, *elem)?
        ),
        // The width is a compile-time Faber fact (enforced by the semantic
        // phase and by `rt.VectorFromList`); Go has no fixed-size generic
        // vector type, so the runtime carrier carries a runtime slice.
        Type::Vector(elem, _) => format!(
            "{}[{}]",
            codegen.rt_helper(&VECTOR_VECTOR)?,
            type_to_go(codegen, *elem)?
        ),
        Type::Matrix(elem, _) => format!(
            "{}[{}]",
            codegen.rt_helper(&MATRIX_MATRIX)?,
            type_to_go(codegen, *elem)?
        ),
        Type::Sparse(elem, _) => format!(
            "{}[{}]",
            codegen.rt_helper(&SPARSA_SPARSA)?,
            type_to_go(codegen, *elem)?
        ),
        Type::Atomic(_) => return Err(not_yet("atomic types")),
        // A float cell is the bare float of its width (N7e); the trapping
        // check lives at the store node, not in the carrier.
        Type::PolicyFloat(_, width) => policy_float_to_go(*width)?.to_owned(),
        Type::Range(elem, _) => {
            format!(
                "{}[{}]",
                codegen.rt_helper(&INTERVALLUM_INTERVALLUM)?,
                type_to_go(codegen, *elem)?
            )
        }
        Type::SizedInstant(_) => "time.Time".to_owned(),
        // WHY: a bounded list erases its capacity from the Go carrier, like
        // bounded queue/stack; the growth and literal sites enforce it.
        Type::Array(elem)
        | Type::Cursor(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::RangedArray { element: elem, .. } => {
            format!("[]{}", type_to_go(codegen, *elem)?)
        }
        // The shared pre-emission gate refuses a ledger before emission
        // (`ledger_type_unsupported_on_target`); this arm is defense in depth.
        Type::Ledger(_, _) => return Err(not_yet("ledger types")),
        Type::Map(key, value) => format!(
            "map[{}]{}",
            map_key_type_to_go(codegen, *key)?,
            type_to_go(codegen, *value)?
        ),
        Type::Record(fields) => record_to_go(codegen, fields)?,
        Type::Set(elem) => format!("map[{}]struct{{}}", map_key_type_to_go(codegen, *elem)?),
        Type::Promise(inner) | Type::PromiseFailable(inner, _) => {
            format!("<-chan {}", type_to_go(codegen, *inner)?)
        }
        // Queue and stack use Go slices as carriers. Receiver emission keeps
        // FIFO/LIFO behavior explicit at the method seam.
        Type::Heap { .. } => return Err(not_yet("priority heaps")),
        Type::Queue(elem) | Type::Stack(elem) => {
            format!("[]{}", type_to_go(codegen, *elem)?)
        }
        Type::AsyncCursor(item, _) => format!("<-chan {}", type_to_go(codegen, *item)?),
        Type::Option(inner) => option_to_go(codegen, *inner)?,
        Type::Ref(_, inner) => type_to_go(codegen, *inner)?,
        Type::Struct(def_id) => struct_to_go(codegen, *def_id)?,
        Type::Enum(def_id) | Type::Interface(def_id) | Type::Alias(def_id, _) => {
            def_type_to_go(codegen, *def_id)
        }
        Type::Func(sig) => {
            let mut param_types = Vec::with_capacity(sig.params.len());
            for param in &sig.params {
                let ty = type_to_go(codegen, param.ty)?;
                param_types.push(if codegen.is_mut_pointer_sig_param(param) {
                    format!("*{ty}")
                } else {
                    ty
                });
            }
            let params = param_types.join(", ");
            let ret = type_to_go(codegen, sig.ret)?;
            if sig.err.is_some() {
                let err = failable_error_type_to_go(codegen, sig.err)?;
                if ret.is_empty() {
                    format!("func({params}) {err}")
                } else {
                    format!("func({params}) ({ret}, {err})")
                }
            } else if ret.is_empty() {
                format!("func({params})")
            } else {
                format!("func({params}) {ret}")
            }
        }
        Type::Param(name) => {
            if let Some(arg) = codegen.subst_type_param(*name) {
                return codegen.without_subst(|| type_to_go(codegen, arg));
            }
            match codegen.resolve_symbol(*name) {
                "ignotum" | "quidlibet" => "any".to_owned(),
                other => go_binding_name(&go_identifier_safe(other)),
            }
        }
        Type::Applied(base, args) => {
            let base_str = match codegen.types.get(*base) {
                Type::Struct(def_id) => match codegen.known_def_name(*def_id).as_deref() {
                    Some("meus") => codegen.rt_helper(&SERMO_MEUS)?,
                    Some("tuus") => codegen.rt_helper(&SERMO_TUUS)?,
                    // A generic genus is `*Box[int]`: the pointer sits on the
                    // whole applied type, which `type_to_go` of the bare base
                    // already prints as `*Box`.
                    _ => type_to_go(codegen, *base)?,
                },
                _ => type_to_go(codegen, *base)?,
            };
            // Array types carry size identity without storing an element. Distinct
            // Faber instantiations must remain distinct under dynamic type tests.
            let args_str = if matches!(codegen.types.get(*base), Type::Struct(def) if codegen.is_size_phantom_struct(*def))
            {
                args.iter()
                    .map(|arg| match arg {
                        radix_types::AppliedArg::Size(index) => {
                            match codegen.types.get_index(*index) {
                                radix_types::IndexExpr::Literal(n) if *n <= i32::MAX as u64 => {
                                    Ok(format!("[{n}]struct{{}}"))
                                }
                                _ => Err(not_yet("size generic arguments")),
                            }
                        }
                        _ => Err(not_yet("size generic arguments")),
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .join(", ")
            } else {
                applied_type_args_go(codegen, args)?
            };
            format!("{base_str}[{args_str}]")
        }
        Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } | Type::Union(_) => {
            "any".to_owned()
        }
        // A tuple is the `[]any` carrier: a bound tuple is indexable at its
        // own Go type, whether it came from a literal, a parameter, a list
        // element or an optional.
        Type::Tuple(_) => "[]any".to_owned(),
        Type::Intersection(_) => return Err(not_yet("intersection types")),
        Type::Error => return Err(error_type_error()),
        Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. } => {
            // Capacity is erased from the Go slice carrier; bounded appende
            // emits the checked length guard in statement position.
            format!("[]{}", type_to_go(codegen, *element)?)
        }
        // WHY: a bounded text buffer is the plain Go text (or byte slice)
        // carrier with its capacity erased, like bounded lists; the
        // conversion sites enforce the capacity.
        Type::BoundedString { .. } | Type::BoundedAscii { .. } => "string".to_owned(),
        Type::BoundedBytes { .. } => "[]byte".to_owned(),
    })
}

/// The Go field carrying an anonymous record's construction order (see
/// [`record_field_order`]): display-only metadata that the runtime's structural
/// equality, key encodings and dynamic display skip by its `faber:"field-order"` tag.
pub(crate) const RECORD_ORDER_FIELD: &str = "FaberFieldOrder";

/// The `FaberFieldOrder` value of an anonymous record whose fields were written in
/// `order`: the label-sorted position of each written field, comma-separated
/// (`"2,0,1"`), or the empty string (the field's zero value) when `order` is
/// the label order or does not name every field exactly once.
pub(crate) fn record_field_order(
    codegen: &GoCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
    order: impl IntoIterator<Item = radix_lexer::Symbol>,
) -> String {
    let mut sorted: Vec<radix_lexer::Symbol> = fields.keys().copied().collect();
    sorted.sort_by_key(|name| codegen.resolve_symbol(*name));
    let positions: Vec<usize> = order
        .into_iter()
        .filter_map(|name| sorted.iter().position(|field| *field == name))
        .collect();
    let identity: Vec<usize> = (0..sorted.len()).collect();
    // Doc contract: non-permutations (partial, duplicate, or unknown-only) yield
    // empty so rt.RecordDisplay does not silently drop fields.
    let mut as_sorted = positions.clone();
    as_sorted.sort_unstable();
    if as_sorted != identity {
        return String::new();
    }
    if positions == identity {
        String::new()
    } else {
        positions
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// Render an ad-hoc record as an inline Go struct.
///
/// Go field names are exported using the same capitalization policy as named
/// Faber structs. Sorting is by the source label, not the map's hash order. A
/// non-empty record ends in [`RECORD_ORDER_FIELD`], its construction order as
/// display metadata; the layout stays label-sorted and the order never
/// participates in type identity, equality, keys or serialization.
fn record_to_go(
    codegen: &GoCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
) -> Result<String, CodegenError> {
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let mut rendered = String::from("struct { ");
    for (index, (name, ty)) in fields.into_iter().enumerate() {
        if index > 0 {
            rendered.push_str("; ");
        }
        rendered.push_str(&crate::decl::capitalize(codegen.resolve_symbol(*name)));
        rendered.push(' ');
        rendered.push_str(&type_to_go(codegen, *ty)?);
    }
    if !rendered.ends_with("{ ") {
        rendered.push_str("; ");
        rendered.push_str(RECORD_ORDER_FIELD);
        rendered.push_str(" string `faber:\"field-order\" json:\"-\"` ");
    }
    rendered.push('}');
    Ok(rendered)
}

/// Names of the Go runtime carriers that are plain values, not genus pointers.
fn is_runtime_carrier_name(name: &str) -> bool {
    matches!(name, "sermo" | "meus" | "tuus")
}

/// Whether a type is a genus (or an option of one), which Go carries as `*T` and
/// which is therefore already nilable.
pub(crate) fn is_genus_pointer(codegen: &GoCodegen<'_>, type_id: TypeId) -> bool {
    match codegen.types.get(type_id) {
        // A Go alias (`type A = *T`) carries the genus pointer verbatim.
        Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) => {
            is_genus_pointer(codegen, *inner)
        }
        Type::Struct(def_id) => !is_runtime_carrier_name(codegen.resolve_def(*def_id)),
        Type::Applied(base, _) => match codegen.types.get(*base) {
            Type::Struct(def_id) => !is_runtime_carrier_name(codegen.resolve_def(*def_id)),
            _ => false,
        },
        _ => false,
    }
}

fn inner_type_to_go(codegen: &GoCodegen<'_>, type_id: TypeId) -> Result<String, CodegenError> {
    // `**T` would imply observable nesting that Go nil pointers do not carry.
    // Collapse nested Faber options before adding the one pointer in
    // `type_to_go`.
    let mut current = type_id;
    loop {
        match codegen.types.get(current) {
            Type::Option(inner) => current = *inner,
            _ => return type_to_go(codegen, current),
        }
    }
}

/// An option of a genus is the genus pointer itself (nil is none).
fn option_to_go(codegen: &GoCodegen<'_>, inner: TypeId) -> Result<String, CodegenError> {
    if is_genus_pointer(codegen, inner) {
        return inner_type_to_go(codegen, inner);
    }
    Ok(format!("*{}", inner_type_to_go(codegen, inner)?))
}

/// Render the type arguments of an applied generic as comma-separated Go type
/// text (the text between the brackets of `Opt[int]`).
pub(crate) fn applied_type_args_go(
    codegen: &GoCodegen<'_>,
    args: &[radix_types::AppliedArg],
) -> Result<String, CodegenError> {
    if args
        .iter()
        .any(|arg| matches!(arg, radix_types::AppliedArg::Size(_)))
    {
        return Err(not_yet("size generic arguments"));
    }
    let type_args: Vec<_> = args
        .iter()
        .filter_map(|arg| match arg {
            radix_types::AppliedArg::Type(id) => Some(*id),
            radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
        })
        .collect();
    join_type_ids(codegen, type_args)
}

/// Render type ids as comma-separated Go type text.
fn join_type_ids(
    codegen: &GoCodegen<'_>,
    ids: impl IntoIterator<Item = TypeId>,
) -> Result<String, CodegenError> {
    let mut out = String::new();
    for (idx, id) in ids.into_iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&type_to_go(codegen, id)?);
    }
    Ok(out)
}

/// `Type::Error` is a compiler recovery sentinel with no Go representation.
fn error_type_error() -> CodegenError {
    CodegenError {
        message:
            "Type::Error is a compiler-internal error sentinel and cannot be emitted as Go code"
                .to_owned(),
        args: vec![DiagnosticArg::new("issue", "go_type_error_rejected")],
    }
}

/// Go string expression showing a raw-bits value as hex at full width
/// (`0x7f` for a `b8`, `0x007f` for a `b16`).
pub(crate) fn bits_hex_display(value_expr: &str, width: radix_types::BitsWidth) -> String {
    format!("fmt.Sprintf(\"0x%0{}x\", {value_expr})", width.bits() / 4)
}

/// Go carrier of a raw-bits cell: the unsigned integer of exactly N bits.
pub(crate) fn bits_carrier(width: radix_types::BitsWidth) -> &'static str {
    match width {
        radix_types::BitsWidth::B8 => "uint8",
        radix_types::BitsWidth::B16 => "uint16",
        radix_types::BitsWidth::B32 => "uint32",
        radix_types::BitsWidth::B64 | radix_types::BitsWidth::Width(_) => "uint64",
    }
}

/// Go spelling of a named genus: `*Name`, except the plain runtime carriers.
///
/// An unknown def records a deferred emission failure and prints the shared
/// marker so direct type-printer callers keep their established output; module
/// emission drains the failure and never returns the marker as output.
fn struct_to_go(codegen: &GoCodegen<'_>, def_id: DefId) -> Result<String, CodegenError> {
    let Some(name) = codegen.known_def_name(def_id) else {
        codegen.note_unresolved_def(def_id);
        return Ok(MissingDefError::MARKER.to_owned());
    };
    if name == "sermo" {
        return codegen.rt_helper(&SERMO_SERMO);
    }
    // A genus is carried as `*T`: every cell, parameter, field and element
    // shares the one allocation, and `nil` is the absent value.
    if is_runtime_carrier_name(&name) {
        return Ok(name);
    }
    Ok(format!("*{name}"))
}

/// Go spelling of a named enum, interface or alias: the bare name.
fn def_type_to_go(codegen: &GoCodegen<'_>, def_id: DefId) -> String {
    if let Some(name) = codegen.known_def_name(def_id) {
        return name;
    }
    codegen.note_unresolved_def(def_id);
    MissingDefError::MARKER.to_owned()
}

/// A definition with no recoverable Go spelling is a codegen failure, never a
/// placeholder token: a comment would leave silently broken Go in the output.
pub(crate) fn unresolved_defid_error(def_id: DefId) -> CodegenError {
    CodegenError {
        message: format!(
            "definition id {} has no Go spelling: neither local HIR nor an import table resolves it",
            def_id.0
        ),
        args: vec![
            DiagnosticArg::new("issue", "go_unresolved_defid"),
            DiagnosticArg::new("def_id", def_id.0.to_string()),
        ],
    }
}

/// A valid feature this crate has not implemented yet.
fn not_yet(kind: &'static str) -> CodegenError {
    let issue = match kind {
        "atomic types" => "go_atomic_types_unsupported",
        _ => "go_type_unsupported",
    };
    CodegenError::not_yet(
        format!("{kind} are not supported for this target"),
        vec![
            DiagnosticArg::new("issue", issue),
            DiagnosticArg::new("kind", kind),
        ],
    )
}

fn effective_failable_error_type(
    codegen: &GoCodegen<'_>,
    declared_err_ty: Option<TypeId>,
) -> TypeId {
    declared_err_ty.unwrap_or_else(|| codegen.types.primitive(Primitive::String))
}

fn is_supported_failable_error_type(codegen: &GoCodegen<'_>, ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::String | Primitive::Ascii) | Type::Struct(_) | Type::Enum(_) => {
            true
        }
        Type::Alias(_, resolved) => {
            is_supported_failable_error_type(codegen, codegen.types.get(*resolved))
        }
        Type::Option(inner) | Type::Ref(_, inner) => {
            is_supported_failable_error_type(codegen, codegen.types.get(*inner))
        }
        _ => false,
    }
}

fn is_nominal_failable_error_type(codegen: &GoCodegen<'_>, ty: &Type) -> bool {
    match ty {
        Type::Struct(_) | Type::Enum(_) => true,
        Type::Alias(_, resolved) | Type::Option(resolved) | Type::Ref(_, resolved) => {
            is_nominal_failable_error_type(codegen, codegen.types.get(*resolved))
        }
        _ => false,
    }
}

/// Non-nil Go error wrapper for payloads that cannot implement `error` themselves.
pub(crate) fn wraps_error_payload(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        crate::expr::normalize_receiver_type(types.get(ty), types),
        Type::Primitive(Primitive::Int | Primitive::Bool)
    )
}

/// Whether a throw payload should stringify into Go `error` (`errors.New` /
/// `fmt.Errorf`) for the active alternate-exit channel.
///
/// `text`/`ascii` channels keep the string error ABI. Declared enum/struct
/// channels (`⇥ GuardError`) carry the variant value itself — the same
/// rust-mirror rule as `throw_payload_stringifies` on the Rust backend.
pub(crate) fn throw_payload_stringifies(codegen: &GoCodegen<'_>, err_ty: Option<TypeId>) -> bool {
    match err_ty {
        None => true,
        Some(ty) => {
            !wraps_error_payload(codegen.types, ty)
                && !is_nominal_failable_error_type(codegen, codegen.types.get(ty))
        }
    }
}

pub(crate) fn failable_error_type_to_go(
    codegen: &GoCodegen<'_>,
    declared_err_ty: Option<TypeId>,
) -> Result<String, CodegenError> {
    let err_ty = effective_failable_error_type(codegen, declared_err_ty);
    if !wraps_error_payload(codegen.types, err_ty)
        && !is_supported_failable_error_type(codegen, codegen.types.get(err_ty))
    {
        return Err(CodegenError::not_yet(
            format!(
                "declared alternate-exit type `{}` cannot be emitted as a Go error payload",
                type_to_go(codegen, err_ty)?
            ),
            vec![DiagnosticArg::new(
                "issue",
                "go_failable_error_type_unsupported",
            )],
        ));
    }
    Ok("error".to_owned())
}

/// The Go key type of a `tabula` key or `copia` element. An `inf` is a
/// `*big.Int`, which Go compares by pointer identity, so an `inf` key rides its
/// canonical decimal string (`rt.InfKey`); every other key keeps its carrier.
///
/// # Errors
///
/// Returns `CodegenError` when the key type cannot be represented in Go.
pub(crate) fn map_key_type_to_go(
    codegen: &GoCodegen<'_>,
    key: TypeId,
) -> Result<String, CodegenError> {
    if crate::expr::is_inf_key(codegen, key) {
        return Ok("string".to_owned());
    }
    // The Go backend has no language-level canonical key encoding for an
    // `inf` nested in a non-tuple composite. Do not let the generic genus
    // string-key helper's reflection fallback silently define its hash; check
    // before mapping genus pointers to structural string keys. Direct `inf`
    // keys and tuple keys have dedicated canonical encodings.
    if !crate::expr::is_tuple_map_key(codegen, key) && crate::expr::mentions_inf(codegen, key) {
        return Err(crate::expr::inf_not_yet(
            "a composite map key or set element holding an `inf`",
        ));
    }
    if is_genus_pointer(codegen, key) {
        return Ok("string".to_owned());
    }
    if let Some(key_go) = crate::expr::optional_key_go(codegen, key)? {
        return Ok(key_go);
    }
    // A tuple key is stored as its comparable `[N]any` form (`rt.TupleKey`),
    // which no slice type can spell: the key rides `any`.
    if crate::expr::is_tuple_map_key(codegen, key) {
        return Ok("any".to_owned());
    }
    type_to_go(codegen, key)
}

/// A zero bounded slice still owns its declared, typed-zero backing cells.
fn bounded_slice_zero_to_go(
    codegen: &GoCodegen<'_>,
    element_go_ty: &str,
    capacity: radix_types::IndexId,
    element_zero: &str,
) -> Result<String, CodegenError> {
    let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(capacity) else {
        return Err(not_yet("bounded list capacity without a literal"));
    };
    Ok(format!(
        "func() []{element_go_ty} {{ xs := make([]{element_go_ty}, {capacity}, {capacity}); for i := range xs {{ xs[i] = {element_zero} }}; return xs[:0] }}()"
    ))
}

/// Emit the Go zero value for a success result when a failable function exits
/// through its `error` channel.
pub(crate) fn zero_value_to_go(
    codegen: &GoCodegen<'_>,
    type_id: TypeId,
) -> Result<String, CodegenError> {
    Ok(match codegen.types.get(type_id) {
        Type::Field { .. } => {
            return Err(CodegenError::not_yet(
                "domain-indexed field has no target lowering",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "field_target_unsupported",
                )],
            ));
        }
        Type::Space(_) | Type::Point(_) => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirGo,
            ));
        }
        Type::TensorEdgePolicy(_) => return Err(not_yet("tensor edge-policy marker")),
        // `inf` is a `*big.Int`; its zero is a fresh zero value, never nil.
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            "new(big.Int)".to_owned()
        }
        Type::Primitive(Primitive::Ascii | Primitive::String)
        | Type::SizedNumeric(Primitive::Ascii | Primitive::String, _)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => "\"\"".to_owned(),
        Type::BoundedArray { element, capacity } => {
            let element_go_ty = type_to_go(codegen, *element).map_err(|_| {
                radix_codegen_shared::unsupported::bounded_element_zero_unsupported(
                    "go",
                    &format!("{:?}", codegen.types.get(*element)),
                )
            })?;
            let element_zero = zero_value_to_go(codegen, *element).map_err(|_| {
                radix_codegen_shared::unsupported::bounded_element_zero_unsupported(
                    "go",
                    &format!("{:?}", codegen.types.get(*element)),
                )
            })?;
            bounded_slice_zero_to_go(codegen, &element_go_ty, *capacity, &element_zero)?
        }
        Type::BoundedBytes { capacity } => {
            bounded_slice_zero_to_go(codegen, "byte", *capacity, "0")?
        }
        ty if half_bits_field(ty).is_some() => format!("{}{{}}", type_to_go(codegen, type_id)?),
        Type::Bits(_)
        | Type::Pages { .. }
        | Type::Primitive(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Decimal
            | Primitive::Float,
        )
        | Type::SizedNumeric(
            Primitive::Int
            | Primitive::Signed
            | Primitive::Unsigned
            | Primitive::Decimal
            | Primitive::Float,
            _,
        )
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => "0".to_owned(),
        Type::SymbolicFloat { .. } => return Err(not_yet("parameterized float type")),
        Type::SymbolicSigned { .. } | Type::SymbolicUnsigned { .. } => {
            return Err(not_yet("parameterized integer type"));
        }
        Type::SymbolicBits { .. } => {
            return Err(CodegenError::not_yet(
                "parameterized raw-bits type `bits[W]` is not supported on the Go target"
                    .to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "non_byte_bits_target_unsupported_not_yet",
                    ),
                    radix_diagnostics::DiagnosticArg::new("type", "bits[W]"),
                    radix_diagnostics::DiagnosticArg::new("target", "go"),
                ],
            ));
        }
        Type::SymbolicDecimal { .. } => return Err(not_yet("parameterized decimal type")),
        Type::Rational => return Err(not_yet("rational type")),
        Type::Complex(_) => return Err(not_yet("complex type")),
        Type::Primitive(Primitive::Bool) | Type::SizedNumeric(Primitive::Bool, _) => {
            "false".to_owned()
        }
        Type::Primitive(Primitive::Void) | Type::SizedNumeric(Primitive::Void, _) => String::new(),
        Type::Primitive(
            Primitive::None
            | Primitive::Never
            | Primitive::Unknown
            | Primitive::Bytes
            | Primitive::Json
            | Primitive::Value,
        )
        | Type::SizedNumeric(
            Primitive::None
            | Primitive::Never
            | Primitive::Unknown
            | Primitive::Bytes
            | Primitive::Regex
            | Primitive::Match
            | Primitive::Json
            | Primitive::Value
            | Primitive::Instant,
            _,
        )
        | Type::Array(_)
        | Type::RangedArray { .. }
        | Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Set(_)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. }
        | Type::Heap { .. }
        | Type::Cursor(_)
        | Type::AsyncCursor(_, _)
        | Type::Option(_)
        | Type::Ref(_, _)
        | Type::Func(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Tuple(_)
        | Type::Union(_)
        | Type::Intersection(_) => "nil".to_owned(),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => "time.Time{}".to_owned(),
        Type::Primitive(Primitive::Regex | Primitive::Match) => {
            format!("{}{{}}", type_to_go(codegen, type_id)?)
        }
        Type::Error => return Err(error_type_error()),
        Type::Alias(_, resolved) => zero_value_to_go(codegen, *resolved)?,
        // A genus is a `*T`: its zero value is `nil`.
        Type::Struct(_) | Type::Applied(_, _) if is_genus_pointer(codegen, type_id) => {
            "nil".to_owned()
        }
        Type::Matrix(element, shape) => {
            let Some((rows, cols)) = literal_matrix_shape(codegen, *shape) else {
                return Err(not_yet("matrix zero value without a literal shape"));
            };
            format!(
                "{}[{}]({rows}, {cols})",
                codegen.rt_helper(&MATRIX_NEW)?,
                type_to_go(codegen, *element)?
            )
        }
        Type::Struct(_)
        | Type::Applied(_, _)
        | Type::Record(_)
        | Type::Tensor(_, _)
        | Type::Sparse(_, _)
        | Type::Vector(_, _)
        | Type::Range(..) => {
            let ty = type_to_go(codegen, type_id)?;
            format!("{ty}{{}}")
        }
        Type::Param(_) => {
            let ty = type_to_go(codegen, type_id)?;
            format!("*new({ty})")
        }
        Type::Atomic(_) => {
            return Err(not_yet("types without Go zero values"));
        }
    })
}

fn primitive_to_go(codegen: &GoCodegen<'_>, prim: Primitive) -> Result<String, CodegenError> {
    // `vacuum` returns an empty string because Go omits return type text for
    // void functions. `nihil` remains `any` so functions that return Faber nil
    // can explicitly `return nil`.
    Ok(match prim {
        Primitive::Ascii | Primitive::String => "string",
        // RX-9: the carrier of the RE2-dialect regex lives in the runtime
        // package (`faber/rt`); the type name comes from the helper table.
        Primitive::Regex => return codegen.rt_helper(&REGEX_REGEX),
        Primitive::Int => "int",
        Primitive::Signed | Primitive::Decimal => "int64",
        Primitive::Unsigned => "uint64",
        Primitive::Float => "float64",
        Primitive::Bool => "bool",
        Primitive::None | Primitive::Never | Primitive::Unknown | Primitive::Value => "any",
        Primitive::Void => "",
        Primitive::Bytes => "[]byte",
        // Object-root carrier: bare `{ "k": v }` literals and `json` spell as a
        // string-keyed map so `rt.ValorStruct` can extract `value ↦ genus`.
        Primitive::Json => "map[string]any",
        Primitive::Instant => "time.Time",
        // RD-3: the match carrier has no source name; Go spells it from the
        // helper table like the regex it comes from.
        Primitive::Match => return codegen.rt_helper(&REGEX_MATCH),
    }
    .to_owned())
}

/// Each half format keeps its own type identity and exact bits, including
/// signed zero and NaN payloads. Neither carrier is a Go arithmetic type.
pub(crate) fn half_bits_field(ty: &Type) -> Option<&'static str> {
    match ty {
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F16) => Some("faberF16"),
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::BF16) => Some("faberBF16"),
        _ => None,
    }
}

pub(crate) fn unsupported_half_operation() -> CodegenError {
    not_yet("f16/bf16 value operations outside bit reinterpretation")
}

/// Go carrier of a float cell: the bare float of its width. `f16` and `bf16`
/// policy cells stay unsupported: their bit carriers cannot enforce a store policy.
fn policy_float_to_go(width: radix_types::NumericWidth) -> Result<&'static str, CodegenError> {
    match width {
        radix_types::NumericWidth::F16 | radix_types::NumericWidth::BF16 => {
            Err(not_yet("f16/bf16 sized numeric primitives"))
        }
        width => Ok(sized_numeric_to_go(width)),
    }
}

fn sized_numeric_to_go(width: radix_types::NumericWidth) -> &'static str {
    match width {
        radix_types::NumericWidth::I8 => "int8",
        radix_types::NumericWidth::I16 => "int16",
        // The decimal width rides the signed-integer carrier (`d64` = `int64`).
        radix_types::NumericWidth::I32 => "int32",
        radix_types::NumericWidth::I64
        | radix_types::NumericWidth::D64
        | radix_types::NumericWidth::DecimalBits(_) => "int64",
        radix_types::NumericWidth::U8 => "uint8",
        radix_types::NumericWidth::U16 => "uint16",
        radix_types::NumericWidth::U32 => "uint32",
        radix_types::NumericWidth::U64 => "uint64",
        width if width.is_wide_int() => "*big.Int",
        radix_types::NumericWidth::SignedBits(_) => "int64",
        radix_types::NumericWidth::UnsignedBits(_) => "uint64",
        radix_types::NumericWidth::F16 => "struct { faberF16 uint16 }",
        radix_types::NumericWidth::BF16 => "struct { faberBF16 uint16 }",
        radix_types::NumericWidth::F32 => "float32",
        radix_types::NumericWidth::F64 | radix_types::NumericWidth::FloatBits(_) => "float64",
        // Ruling 46: `inf` rides `*big.Int` (math/big), treated as immutable.
        radix_types::NumericWidth::Inf => "*big.Int",
    }
}

/// Extract a literal two-axis matrix shape for a Go carrier constructor.
fn literal_matrix_shape(codegen: &GoCodegen<'_>, shape: radix_types::IndexId) -> Option<(u8, u8)> {
    let radix_types::IndexExpr::Tuple(axes) = codegen.types.get_index(shape) else {
        return None;
    };
    let [rows, cols] = axes.as_slice() else {
        return None;
    };
    let radix_types::IndexExpr::Literal(rows) = codegen.types.get_index(*rows) else {
        return None;
    };
    let radix_types::IndexExpr::Literal(cols) = codegen.types.get_index(*cols) else {
        return None;
    };
    Some((u8::try_from(*rows).ok()?, u8::try_from(*cols).ok()?))
}

/// Extract a literal vector width from a type index.
///
/// Returns `Some(width)` only for concrete literal or single-element tuple
/// shapes; inference / parameter widths return `None` and the caller keeps
/// the width as a compile-time-only fact.
#[must_use]
pub(crate) fn literal_vector_width(
    codegen: &GoCodegen<'_>,
    index_id: radix_types::IndexId,
) -> Option<u8> {
    match codegen.types.get_index(index_id) {
        radix_types::IndexExpr::Literal(_)
        | radix_types::IndexExpr::Affine { .. }
        | radix_types::IndexExpr::Scale { .. }
        | radix_types::IndexExpr::Add { .. }
        | radix_types::IndexExpr::Subtract { .. }
        | radix_types::IndexExpr::Divide { .. } => index_literal_u8(codegen, index_id),
        radix_types::IndexExpr::Tuple(dims) if dims.len() == 1 => {
            index_literal_u8(codegen, dims[0])
        }
        radix_types::IndexExpr::Param(_)
        | radix_types::IndexExpr::Runtime(_)
        | radix_types::IndexExpr::LengthRange { .. }
        | radix_types::IndexExpr::Infer(_)
        | radix_types::IndexExpr::Unspecified
        | radix_types::IndexExpr::Tuple(_) => None,
    }
}

fn index_literal_u8(codegen: &GoCodegen<'_>, index_id: radix_types::IndexId) -> Option<u8> {
    let value = radix_types::evaluate_index_dimension(index_id, codegen.types).ok()??;
    u8::try_from(value).ok()
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;
