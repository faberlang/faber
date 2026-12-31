//! Type spelling for the Swift backend.
//!
//! Types with no faithful Swift carrier — recovery sentinels, inference, and unsupported
//! compounds — fail closed rather than silently collapsing into `Any`. The open
//! `ignotum` type uses Swift's nullable existential `Any?`, which can carry both
//! arbitrary values and Faber's `none`. User types resolve through the
//! [`crate::SwiftCodegen`] name catalog. Only types that appear in emitted HIR reach
//! this speller.

use radix_codegen_shared::runtime_api::{self, REGEX_MATCH, REGEX_REGEX, RuntimeItem};
use radix_codegen_shared::unsupported::Target;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_types::{AppliedArg, FuncSig, NumericWidth, Primitive, SemanticMutability, Type, TypeId};

/// The Swift spelling of a runtime-helper table row (`Regex.Regex`,
/// `Regex.compile`, ...): the one way this backend names a `FaberRuntime`
/// helper, so no emitter site types one by hand.
pub(crate) fn runtime_spelling(item: &RuntimeItem) -> Result<String, CodegenError> {
    runtime_api::spell(Target::HirSwift, item).map_err(|error| CodegenError {
        message: format!(
            "Swift cannot spell runtime helper `{}.{}`: {error:?}",
            item.ns.as_str(),
            item.name
        ),
        args: Vec::new(),
    })
}

/// A float cell read as the bare float of its width; any other type is
/// returned unchanged.
pub(crate) fn bare_float(ty: &Type) -> &Type {
    static F16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F16);
    static BF16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::BF16);
    static F32: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F32);
    static F64: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F64);
    match ty {
        Type::PolicyFloat(_, NumericWidth::F16) => &F16,
        Type::PolicyFloat(_, NumericWidth::BF16) => &BF16,
        Type::PolicyFloat(_, NumericWidth::F32) => &F32,
        Type::PolicyFloat(_, _) => &F64,
        other => other,
    }
}

/// A valid feature this crate has not implemented yet.
pub(crate) fn not_yet(variant_name: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("{variant_name} is not supported in the Swift backend"),
        vec![
            DiagnosticArg::new("issue", "swift_type_unsupported"),
            DiagnosticArg::new("kind", variant_name.to_owned()),
        ],
    )
}

pub(crate) fn unsupported_type_error(variant_name: &str) -> CodegenError {
    CodegenError {
        message: format!("{variant_name} is not supported in the Swift backend"),
        args: vec![
            DiagnosticArg::new("issue", "swift_type_unsupported"),
            DiagnosticArg::new("kind", variant_name.to_owned()),
        ],
    }
}

/// A Swift tuple is not `Hashable`, so it cannot key a dictionary or sit in a
/// `Set`; that stays unsupported on this lane rather than emitting Swift that
/// does not compile.
fn reject_tuple_hash_key(
    codegen: &super::SwiftCodegen<'_>,
    key: TypeId,
    what: &str,
) -> Result<(), CodegenError> {
    let mut ty = key;
    while let Type::Ref(_, inner) | Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    if matches!(codegen.types.get(ty), Type::Tuple(_)) {
        return Err(not_yet(what));
    }
    Ok(())
}

/// Spell an access-marked type: `own`/`copy`/`ref` are compile-time facts,
/// while a standalone `mut` reference uses an identity-preserving runtime box.
fn ref_to_swift(
    codegen: &super::SwiftCodegen<'_>,
    marker: SemanticMutability,
    inner: TypeId,
) -> Result<String, CodegenError> {
    match marker {
        SemanticMutability::Own | SemanticMutability::Copy | SemanticMutability::Immutable => {
            type_to_swift(codegen, inner)
        }
        SemanticMutability::Mutable => Ok(format!("FaberRef<{}>", type_to_swift(codegen, inner)?)),
    }
}

/// Spell a plain callable shape as a Swift function type `(P1) -> R`, or a
/// failable callable as `(P1) throws -> R`.
///
/// Async, generator, generic signatures and optional parameter slots still
/// fail closed because Swift spells those with contracts this backend does
/// not emit. A `Vacuum` return already spells `Void`, so no result yields
/// `() -> Void` (or `() throws -> Void`).
fn func_to_swift(codegen: &super::SwiftCodegen<'_>, sig: &FuncSig) -> Result<String, CodegenError> {
    if sig.is_async
        || sig.is_generator
        || !sig.type_params.is_empty()
        || sig.params.iter().any(|param| param.optional)
    {
        return Err(not_yet("Func"));
    }
    let params = sig
        .params
        .iter()
        .map(|param| {
            param_type_to_swift_mode(
                codegen,
                param.ty,
                param.mode == radix_types::SemanticParamMode::MutRef,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ret = type_to_swift(codegen, sig.ret)?;
    let throws = if sig.err.is_some() { " throws" } else { "" };
    Ok(format!("({}){throws} -> {ret}", params.join(", ")))
}

/// Map a Faber type to its Swift surface spelling.
///
/// # Errors
///
/// Returns [`CodegenError`] when the type has no supported Swift lowering.
pub fn type_to_swift(
    codegen: &super::SwiftCodegen<'_>,
    type_id: TypeId,
) -> Result<String, CodegenError> {
    match codegen.types.get(type_id) {
        Type::Field { .. } => Err(CodegenError::not_yet("domain-indexed field has no target lowering", vec![radix_diagnostics::DiagnosticArg::new("issue", "field_target_unsupported")])),
        Type::Space(_) | Type::Point(_) => Err(radix_codegen_shared::space_loop_unsupported(radix_target::Target::HirSwift)),
        Type::Primitive(prim) => primitive_to_swift(*prim),
        Type::TensorEdgePolicy(_) => Err(not_yet("TensorEdgePolicyMarker")),
        Type::RangedInt { .. } | Type::WitnessRangedInt { .. } => Err(not_yet("RangedInt")),
        Type::RangedFloat { .. } => Err(not_yet("RangedFloat")),
        Type::SymbolicFloat { .. } => Err(not_yet("SymbolicFloat")),
        Type::SymbolicSigned { .. } | Type::SymbolicUnsigned { .. } => {
            Err(not_yet("parameterized integer type"))
        }
        Type::SymbolicBits { .. } => Err(not_yet("parameterized raw-bits type")),
        Type::SymbolicDecimal { .. } => Err(not_yet("parameterized decimal type")),
        Type::RangedArray { .. } => Err(not_yet("RangedArray")),
        Type::Bits(width) if width.is_non_byte() => Err(not_yet("non-byte raw-bits type")),
        Type::Bits(width) => Ok(crate::bits::carrier(*width).to_owned()),
        Type::Pages { .. } => Err(not_yet("Pages")),
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            if let Some(frame) = crate::sermo::frame_type_to_swift(codegen, *def_id, None)? {
                Ok(frame)
            } else {
                Ok(codegen.qualified_nominal_name(*def_id))
            }
        }
        // A generic alias's application carries its body already substituted
        // (the semantic layer interns the application with the arguments
        // applied), so the use site renders the body; the alias name itself
        // is never spelled in Swift output.
        Type::Alias(def_id, body) if codegen.is_generic_alias(*def_id) => {
            type_to_swift(codegen, *body)
        }
        Type::Alias(def_id, _) => Ok(codegen.qualified_nominal_name(*def_id)),
        Type::Heap { .. } => Err(not_yet("priority heaps")),
        Type::Array(elem) | Type::Queue(elem) | Type::Stack(elem) => {
            Ok(format!("[{}]", type_to_swift(codegen, *elem)?))
        }
        // Native array carriers keep storage simple; each bounded collection's
        // append lowering enforces its capacity and failure contract.
        Type::BoundedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => {
            Ok(format!("[{}]", type_to_swift(codegen, *element)?))
        }
        // The shared pre-emission gate refuses a ledger before emission
        // (`ledger_type_unsupported_on_target`); this arm is defense in depth.
        Type::Ledger(_, _) => Err(not_yet("Ledger")),
        Type::Rational => Err(not_yet("Rational")),
        Type::Complex(_) => Err(not_yet("Complex")),
        Type::Map(key, value) => {
            reject_tuple_hash_key(codegen, *key, "Tuple map key")?;
            Ok(format!(
                "[{}: {}]",
                type_to_swift(codegen, *key)?,
                type_to_swift(codegen, *value)?
            ))
        }
        Type::Set(elem) => {
            reject_tuple_hash_key(codegen, *elem, "Tuple set element")?;
            Ok(format!("Set<{}>", type_to_swift(codegen, *elem)?))
        }
        Type::Option(inner) => {
            let spelling = type_to_swift(codegen, *inner)?;
            // A function type in an optional position must keep its arrow out
            // of the `?` binding: `(A) -> R?` would make the result optional.
            if spelling.contains("->") {
                Ok(format!("({spelling})?"))
            } else {
                Ok(format!("{spelling}?"))
            }
        }
        Type::Promise(_) | Type::PromiseFailable(_, _) => Err(CodegenError::not_yet("promissum<T> is not supported in the Swift backend; deferred computation has no native Swift representation"
                .to_owned(), vec![DiagnosticArg::new("issue", "swift_promissum_unsupported")])),
        Type::AsyncCursor(_, _) => Err(not_yet("AsyncCursor")),
        Type::Infer(_) => Err(unsupported_type_error("Infer")),
        Type::InferUnion(_) => Err(unsupported_type_error("InferUnion")),
        Type::MarkerHole { .. } => Err(unsupported_type_error("MarkerHole")),
        // Swift has no one-element tuple (`(T)` is `T`), so erase the
        // singleton wrapper and use its element's carrier. Position-zero
        // reads and tuple display apply the same erasure at their use sites.
        Type::Tuple(elems) if elems.len() == 1 => type_to_swift(codegen, elems[0]),
        Type::Tuple(elems) if elems.len() >= 2 => {
            let parts = elems
                .iter()
                .map(|elem| type_to_swift(codegen, *elem))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(format!("({})", parts.join(", ")))
        }
        Type::Tuple(_) => Err(not_yet("Tuple")),
        Type::Union(members) => {
            let nihil_count = members
                .iter()
                .filter(|member| matches!(codegen.types.get(**member), Type::Primitive(Primitive::None)))
                .count();
            if nihil_count == 1 && members.len() == 2 {
                let Some(value) = members
                    .iter()
                    .find(|member| !matches!(codegen.types.get(**member), Type::Primitive(Primitive::None)))
                else {
                    return Err(not_yet("Union"));
                };
                let spelling = type_to_swift(codegen, *value)?;
                if spelling.contains("->") {
                    Ok(format!("({spelling})?"))
                } else {
                    Ok(format!("{spelling}?"))
                }
            } else if let Some(protocol) = codegen.shared_protocol_for_union(members) {
                Ok(codegen.qualified_nominal_name(protocol))
            } else {
                codegen
                    .union_carrier_name_for(members)
                    .ok_or_else(|| not_yet("Union"))
            }
        },
        Type::Intersection(_) => Err(not_yet("Intersection")),
        Type::Error => Err(unsupported_type_error("Error")),
        // A type parameter is spelled as its declared name; the enclosing
        // `enum`/`class`/`func` declares it in its `<T>` list.
        Type::Param(name) => Ok(codegen.resolve_ident(*name).into_owned()),
        Type::Ref(marker, inner) => ref_to_swift(codegen, *marker, *inner),
        Type::Func(sig) => func_to_swift(codegen, sig),
        Type::Applied(base, args) => {
            if let Type::Struct(def) = codegen.types.get(*base) {
                if let Some(frame) =
                    crate::sermo::frame_type_to_swift(codegen, *def, Some(args))?
                {
                    return Ok(frame);
                }
                crate::nominal_size::validate_application(codegen, *def, args)?;
            } else if args.iter().any(|arg| matches!(arg, AppliedArg::Size(_))) {
                return Err(not_yet("size generic argument"));
            }
            let mut rendered = Vec::with_capacity(args.len());
            for arg in args {
                match arg {
                    AppliedArg::Type(id) => rendered.push(type_to_swift(codegen, *id)?),
                    // Size witnesses live on the class, not in Swift's generic list.
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => {}
                }
            }
            let base_name = type_to_swift(codegen, *base)?;
            if rendered.is_empty() {
                Ok(base_name)
            } else {
                Ok(format!("{base_name}<{}>", rendered.join(", ")))
            }
        }
        Type::Record(fields) => codegen
            .record_type_name(type_id)
            .map_or_else(|| record_to_swift(codegen, fields), Ok),
        Type::Tensor(element, _) => {
            codegen.uses_runtime_error.set(true);
            Ok(format!("FaberTensor<{}>", type_to_swift(codegen, *element)?))
        }
        Type::Vector(element, _) => Ok(format!("[{}]", type_to_swift(codegen, *element)?)),
        Type::Matrix(element, _) => {
            // Matrix values carry row-major cells and their dimensions; they
            // are value types, not SIMD registers or tensor handles.
            codegen.uses_runtime_error.set(true);
            Ok(format!("FaberMatrix<{}>", type_to_swift(codegen, *element)?))
        }
        // Sparse coordinates are the ordered integer index vectors themselves;
        // Swift's conditional `Array: Hashable` conformance makes them valid
        // dictionary keys, while the declared Figura remains a static type fact.
        Type::Sparse(element, _) => Ok(format!(
            "[[Int]: {}]",
            type_to_swift(codegen, *element)?
        )),
        Type::Atomic(_) => Err(not_yet("Atomic")),
        Type::Range(bound, _) => {
            let bound = type_to_swift(codegen, *bound)?;
            // Swift tuples are the interval value carrier: the first two slots
            // are bounds and the third retains endpoint inclusion. Keep the
            // stride independent of the endpoint carrier: an i8 interval may
            // have a step larger than i8, and Date intervals still use an
            // integer unit stride. The fifth slot retains the implied zero
            // start: such an interval ascends only and holds no members on a
            // far bound below its start, while an explicit two-bound interval
            // keeps the bounds' direction.
            Ok(format!("({bound}, {bound}, Bool, Int, Bool)"))
        }
        Type::Cursor(inner) => Ok(format!(
            "FaberSyncGenerator<{}>",
            type_to_swift(codegen, *inner)?
        )),
        Type::SizedInstant(_) => Ok("FaberSizedInstans".to_owned()),
        Type::SizedNumeric(prim, width) => sized_numeric_to_swift(*prim, *width),
        Type::ModularWord(width) => modular_word_to_swift(*width),
        Type::SaturatingWord(width) => sized_numeric_to_swift(Primitive::Int, *width),
        // A float cell is the bare float of its width (N7e); `trapping` and
        // `saturating` checks live at store and conversion nodes, not in the
        // carrier. `bf16` fails closed exactly as the bare `bf16` does.
        Type::PolicyFloat(_, width) => sized_numeric_to_swift(Primitive::Float, *width),
        // A bounded ascii cell is the same `[UInt8]` byte carrier as bare
        // `ascii`; its capacity is a compile-time fact (literal fit is checked
        // by the front end) and the runtime fit is checked at the store by the
        // resize conversion, never by the carrier.
        Type::BoundedAscii { .. } => Ok("[UInt8]".to_owned()),
        // Even a short string needs shareable storage for a bounded borrow.
        Type::BoundedString { .. } => Ok("FaberBoundedString".to_owned()),
        // Keep bounded byte storage in an Array, which shares its backing
        // buffer when bound or returned through an immutable view.
        Type::BoundedBytes { .. } => Ok("[UInt8]".to_owned()),
    }
}

/// Whether a `mut` parameter of this type is spelled `inout`. An interface
/// payload is a Swift protocol existential: the callee's writes already reach
/// the caller through the shared class instance, and `inout` would demand the
/// caller's place be declared as the existential rather than the concrete class.
pub(crate) fn payload_needs_inout(codegen: &super::SwiftCodegen<'_>, type_id: TypeId) -> bool {
    let mut ty = type_id;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Interface(_) => return false,
            _ => return true,
        }
    }
}

/// Spell a parameter type using its declared passing mode as well as any
/// access marker preserved in the type table.
pub(crate) fn param_type_to_swift_mode(
    codegen: &super::SwiftCodegen<'_>,
    type_id: TypeId,
    is_mutable: bool,
) -> Result<String, CodegenError> {
    let mut ty = type_id;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    let mutable = is_mutable && payload_needs_inout(codegen, type_id);
    if is_mutable && let Type::Ref(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    let mut shape = ty;
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.types.get(shape) {
        shape = *inner;
    }
    let spelling = if is_mutable {
        type_to_swift(codegen, ty)?
    } else {
        type_to_swift(codegen, type_id)?
    };
    if mutable {
        return Ok(format!("inout {spelling}"));
    }
    if matches!(codegen.types.get(shape), Type::Func(_)) {
        Ok(format!("@escaping {spelling}"))
    } else {
        Ok(spelling)
    }
}

/// Choose an internal field name for record display order that cannot shadow
/// any source field after Swift identifier escaping.
pub(crate) fn record_order_field(
    codegen: &super::SwiftCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
) -> String {
    let mut name = "__faber_written_order".to_owned();
    while fields
        .keys()
        .any(|field| codegen.resolve_ident(*field) == name)
    {
        name.push('_');
    }
    name
}

/// Whether a structural record declares a field named `description`, which
/// collides with Swift's `CustomStringConvertible.description`.
pub(crate) fn record_has_description_field(
    codegen: &super::SwiftCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
) -> bool {
    fields
        .keys()
        .any(|field| codegen.resolve_ident(*field) == "description")
}

/// If `ty` is a structural record that declares a `description` field, return
/// the module-wide collision-safe `__FaberRecordDescribable` method name.
pub(crate) fn record_description_method_for_type(
    codegen: &super::SwiftCodegen<'_>,
    ty: TypeId,
) -> Option<String> {
    let mut payload = codegen.types.peel_access_marker(ty).1;
    while let Type::Alias(_, next) | Type::Ref(_, next) = codegen.types.get(payload) {
        payload = *next;
    }
    match codegen.types.get(payload) {
        Type::Record(fields) if record_has_description_field(codegen, fields) => {
            Some(codegen.record_describable_method())
        }
        _ => None,
    }
}

/// Emit named carriers for structural record types in a generated Swift unit.
pub(crate) fn generate_record_type_declarations(
    codegen: &super::SwiftCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.has_description_field_record() {
        let method = codegen.record_describable_method();
        if codegen.is_library_mode() {
            writer.write("public ");
        }
        writer.writeln("protocol __FaberRecordDescribable {");
        writer.indented(|writer| {
            writer.writeln(&format!("func {method}() -> String"));
        });
        writer.writeln("}");
    }
    for (type_id, name) in codegen.record_type_declarations() {
        let Type::Record(fields) = codegen.types.get(type_id) else {
            continue;
        };
        let order_field = record_order_field(codegen, fields);
        let is_sendable = crate::sendable::record_is_sendable(codegen, type_id);
        if codegen.is_library_mode() {
            writer.write("public ");
        }
        writer.write("struct ");
        writer.write(&name);
        if is_sendable {
            writer.write(": Sendable");
        }
        writer.writeln(" {");
        let mut sorted_fields = fields.iter().collect::<Vec<_>>();
        sorted_fields.sort_by_key(|(field, _)| codegen.resolve_symbol(**field));
        let mut field_result = Ok(());
        writer.indented(|writer| {
            for (field, field_ty) in &sorted_fields {
                if field_result.is_err() {
                    return;
                }
                if codegen.is_library_mode() {
                    writer.write("public ");
                }
                writer.write("var ");
                writer.write(&codegen.resolve_ident(**field));
                writer.write(": ");
                match type_to_swift(codegen, **field_ty) {
                    Ok(rendered) => writer.writeln(&rendered),
                    Err(error) => field_result = Err(error),
                }
            }
            if field_result.is_ok() && !sorted_fields.is_empty() {
                let default_order = sorted_fields
                    .iter()
                    .map(|(field, _)| {
                        crate::expr::literal::escape_swift_string(codegen.resolve_symbol(**field))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                if codegen.is_library_mode() {
                    writer.write("public ");
                }
                writer.writeln(&format!("var {order_field}: [String] = [{default_order}]"));
            }
        });
        field_result?;
        writer.writeln("}");
        crate::show::write_record_description(codegen, &name, fields, &order_field, writer);
    }
    Ok(())
}

/// Render an ad-hoc record as a deterministic structural Swift shape.
///
/// Swift declarations use stored `var` fields. The backend keeps the record
/// anonymous here because record identity remains semantic rather than nominal;
/// declaration-oriented callers can wrap this shape in their existing carrier
/// naming policy.
fn record_to_swift(
    codegen: &super::SwiftCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
) -> Result<String, CodegenError> {
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let mut rendered = String::from("struct { ");
    for (index, (name, ty)) in fields.into_iter().enumerate() {
        if index > 0 {
            rendered.push_str("; ");
        }
        rendered.push_str("var ");
        rendered.push_str(&codegen.resolve_ident(*name));
        rendered.push_str(": ");
        rendered.push_str(&type_to_swift(codegen, *ty)?);
    }
    if !rendered.ends_with("{ ") {
        rendered.push(' ');
    }
    rendered.push('}');
    Ok(rendered)
}

/// Map a modular word (`modulus<u8>` … `modulus<u64>`) to its Swift fixed-width
/// carrier.
///
/// Swift's fixed-width unsigned integers (`UInt8`/`UInt16`/`UInt32`/`UInt64`)
/// wrap natively via `&+`/`&-`/`&*`; shifts use the smart `<<`/`>>` (count never masked)
/// — the modular-word contract needs no helper functions.
fn modular_word_to_swift(width: NumericWidth) -> Result<String, CodegenError> {
    let name = match width {
        NumericWidth::U8 => "UInt8",
        NumericWidth::U16 => "UInt16",
        NumericWidth::U32 => "UInt32",
        NumericWidth::U64 => "UInt64",
        NumericWidth::I8 => "Int8",
        NumericWidth::I16 => "Int16",
        NumericWidth::I32 => "Int32",
        NumericWidth::I64 => "Int64",
        NumericWidth::Inf => "Magnus",
        _ => {
            return Err(not_yet(&format!("{width:?} modular word")));
        }
    };
    Ok(name.to_owned())
}

/// Map a sized numeric type (`number<u8>`, `float<f32>`, …) to its Swift
/// fixed-width spelling.
///
/// Swift's fixed-width numeric types (`UInt8`, `Int32`, `Float`, …) are the
/// faithful carriers: literal, arithmetic, and conversion sites use them
/// directly, so a sized value is never silently widened to `Int`.
pub(crate) fn sized_numeric_to_swift(
    prim: Primitive,
    width: NumericWidth,
) -> Result<String, CodegenError> {
    let name = match prim {
        Primitive::Int => match width {
            NumericWidth::I8 => "Int8",
            NumericWidth::I16 => "Int16",
            // The decimal width rides the signed-integer carrier (`d64` = `Int64`).
            NumericWidth::I32 => "Int32",
            NumericWidth::I64 | NumericWidth::D64 => "Int64",
            NumericWidth::SignedBits(128) => "Int128",
            // Swift's FaberRuntime.Magnus is the exact arbitrary-precision carrier.
            NumericWidth::Inf => "Magnus",
            NumericWidth::U8 => "UInt8",
            NumericWidth::U16 => "UInt16",
            NumericWidth::U32 => "UInt32",
            NumericWidth::U64 => "UInt64",
            NumericWidth::UnsignedBits(128) => "UInt128",
            NumericWidth::SignedBits(_)
            | NumericWidth::UnsignedBits(_)
            | NumericWidth::F16
            | NumericWidth::BF16
            | NumericWidth::F32
            | NumericWidth::F64
            | NumericWidth::FloatBits(_)
            | NumericWidth::DecimalBits(_) => {
                return Err(not_yet(&format!("{width:?} on numerus")));
            }
        },
        Primitive::Float => match width {
            NumericWidth::F16 => "Float16",
            NumericWidth::F32 => "Float",
            NumericWidth::F64 => "Double",
            NumericWidth::BF16
            | NumericWidth::FloatBits(_)
            | NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64
            | NumericWidth::SignedBits(_)
            | NumericWidth::UnsignedBits(_)
            // decimal-widths D1: d-markers reject on float at parse; keep
            // the emit-side law aligned.
            | NumericWidth::D64
            | NumericWidth::DecimalBits(_)
            | NumericWidth::Inf => {
                return Err(not_yet(&format!("{width:?} on fractus")));
            }
        },
        other => {
            return Err(not_yet(&format!("{other:?} sized numeric")));
        }
    };
    Ok(name.to_owned())
}

fn primitive_to_swift(prim: Primitive) -> Result<String, CodegenError> {
    // Ascii maps to `[UInt8]` (byte array), Octeti maps to `Data` (Foundation).
    // Regex and Match are the `FaberRuntime` carriers of the runtime-helper
    // table (`Regex.Regex`, `Regex.Match`): a pattern compiled once at the
    // conversion, never a bare `String`.
    // Nihil lowers to Swift's unit value (`Void` / `()`); Numquam is Swift's
    // uninhabited `Never` type, which faithfully expresses a function that
    // cannot return. Ignotum uses Swift's nullable existential so it can carry
    // arbitrary values and none.
    #[allow(clippy::match_same_arms)]
    Ok(match prim {
        Primitive::Int | Primitive::Signed => "Int",
        Primitive::Decimal => "Int64",
        Primitive::Unsigned => "UInt",
        Primitive::Float => "Double",
        Primitive::Bool => "Bool",
        Primitive::String => "String",
        Primitive::Void => "Void",
        Primitive::None => "Void",
        Primitive::Never => "Never",
        Primitive::Unknown => "Any?",
        Primitive::Ascii => "[UInt8]",
        Primitive::Bytes => "Data",
        Primitive::Regex => return runtime_spelling(&REGEX_REGEX),
        Primitive::Match => return runtime_spelling(&REGEX_MATCH),
        Primitive::Json => "FaberJSON",
        // The dynamic value and instant carriers: the prologue declares the
        // `FaberValor` enum whenever the body names it, and `Instans` is
        // Foundation's `Date`.
        Primitive::Value => "FaberValor",
        Primitive::Instant => "Date",
    }
    .to_owned())
}

/// The enum a type names, looking through aliases, references and generic
/// application (`Opt<int>` is the enum `Opt`).
pub(crate) fn enum_def_of_type(
    codegen: &super::SwiftCodegen<'_>,
    mut ty: TypeId,
) -> Option<radix_hir::DefId> {
    loop {
        match codegen.types.get(ty) {
            Type::Enum(def_id) => return Some(*def_id),
            Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Applied(inner, _) => ty = *inner,
            _ => return None,
        }
    }
}

/// Check whether an error type can conform to Swift's `Error` protocol.
///
/// Faber nominal types (genus, finge, value, interface, alias) can be
/// extended to conform to `Error`. Primitives cannot.
#[must_use]
pub fn error_type_can_conform_to_error(err_ty: TypeId, codegen: &super::SwiftCodegen<'_>) -> bool {
    matches!(
        codegen.types.get(err_ty),
        Type::Struct(_) | Type::Enum(_) | Type::Interface(_) | Type::Alias(_, _)
    )
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;
