//! Type spelling for the TypeScript backend.
//!
//! Renders already-analyzed `TypeId` values as TypeScript type text. Recovery
//! and target-loose surfaces (`ignotum`, unions, inference) emit `unknown`;
//! `value` and `quidlibet` emit `any`. The compiler sentinel `Type::Error`
//! stays a comment marker so it cannot collide with `unknown`. Nested options
//! collapse to one `| null` because TypeScript null does not encode option
//! depth; borrow modes are omitted. Modular 64-bit words use the split
//! `number | bigint` carrier; narrower widths remain `number`. The unbounded
//! integer and d64 retain their fixed bigint carriers. User types resolve through the [`TsCodegen`] name
//! catalog. Only types that appear in emitted HIR reach this speller.

use crate::module::TsCodegen;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{
    ATOMIC_ATOMIC, JSON_VALUE, MATRIX_MATRIX, REGEX_MATCH, REGEX_REGEX, RuntimeItem, SPARSA_SPARSA,
    TENSOR_TENSOR, spell,
};
use radix_codegen_shared::unsupported::Target;
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirModule};
use radix_types::{
    AppliedArg, FuncSig, IndexId, NumericWidth, Primitive, SemanticParamMode, Type, TypeId,
    TypeTable,
};
use std::fmt::Write as _;

/// Reject unspecialized symbolic parameterized integer types (`signed[W]` /
/// `unsigned[W]`) that the emitted module uses, so they never approximate as `number`.
pub(crate) fn reject_symbolic_int_type(
    hir: &HirModule,
    types: &TypeTable,
) -> Result<(), CodegenError> {
    radix_codegen_shared::reject_symbolic_int_type(
        hir,
        types,
        radix_codegen_shared::unsupported::Target::HirTypeScript,
    )
}

fn symbolic_int_not_yet_error(spelling: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("the parameterized integer type `{spelling}` has no TypeScript lowering yet"),
        vec![
            DiagnosticArg::new("issue", "param_int_width_target_unsupported"),
            DiagnosticArg::new("type", spelling),
            DiagnosticArg::new("target", "ts"),
        ],
    )
}

/// Map a Faber type to its TypeScript equivalent.
///
/// # Errors
///
/// Returns [`CodegenError`] if a nested type cannot be spelled.
pub fn type_to_ts(codegen: &TsCodegen<'_>, type_id: TypeId) -> Result<String, CodegenError> {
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
                radix_target::Target::HirTypeScript,
            ));
        }
        Type::Bits(radix_types::BitsWidth::Width(1024)) => "Uint32Array".to_owned(),
        ty @ (Type::Bits(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(..)
        | Type::Primitive(_)
        | Type::ModularWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::RangedArray { .. }
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(..)
        | Type::RangedFloat { .. }) => scalar_type_to_ts(codegen, ty)?,
        Type::SymbolicFloat { .. } | Type::SymbolicDecimal { .. } => "number".to_owned(),
        Type::SymbolicSigned { .. } => {
            return Err(symbolic_int_not_yet_error("signed[W]"));
        }
        Type::SymbolicUnsigned { .. } => {
            return Err(symbolic_int_not_yet_error("unsigned[W]"));
        }
        Type::SymbolicBits { .. } => {
            return Err(CodegenError::not_yet(
                "the parameterized raw-bits type `bits[W]` has no TypeScript lowering yet"
                    .to_owned(),
                vec![
                    DiagnosticArg::new("issue", "non_byte_bits_target_unsupported_not_yet"),
                    DiagnosticArg::new("type", "bits[W]"),
                    DiagnosticArg::new("target", "ts"),
                ],
            ));
        }
        Type::Tensor(elem, _) => container_type_to_ts(codegen, &TENSOR_TENSOR, *elem)?,
        Type::Matrix(elem, _) => container_type_to_ts(codegen, &MATRIX_MATRIX, *elem)?,
        Type::Sparse(elem, _) => container_type_to_ts(codegen, &SPARSA_SPARSA, *elem)?,
        Type::Atomic(elem) => container_type_to_ts(codegen, &ATOMIC_ATOMIC, *elem)?,
        Type::Range(bound, _) => {
            format!("intervallum.Intervallum<{}>", type_to_ts(codegen, *bound)?)
        }
        Type::SizedInstant(_) => "instans.Instans".to_owned(),
        // Vector/array, plus queue and stack (array carriers in TypeScript;
        // their receiver idioms — shift for FIFO, pop for LIFO — remain
        // distinct at the method seam; the source kind does not require a
        // nominal TS wrapper).
        Type::Vector(elem, _) | Type::Array(elem) | Type::Queue(elem) | Type::Stack(elem) => {
            format!("Array<{}>", type_to_ts(codegen, *elem)?)
        }
        Type::Heap { .. } => {
            return Err(CodegenError::not_yet(
                "priority heaps are not supported on the TypeScript target yet".to_owned(),
                vec![DiagnosticArg::new("issue", "priority_heap_host_only")],
            ));
        }
        // The shared pre-emission gate refuses a ledger before emission
        // (`ledger_type_unsupported_on_target`); this arm is defense in depth.
        Type::Ledger(_, _) => {
            return Err(CodegenError::not_yet(
                "ledger types are not supported on the TypeScript target yet".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "ledger_type_unsupported_on_target",
                )],
            ));
        }
        Type::Pages { .. } => "Uint32Array".to_owned(),
        Type::Rational => {
            return Err(CodegenError::not_yet(
                "rational type is not supported on the TypeScript target".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "rational_type_target_unsupported",
                )],
            ));
        }
        Type::Complex(_) => {
            return Err(CodegenError::not_yet(
                "complex types are not supported on the TypeScript target yet".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "complex_type_target_unsupported",
                )],
            ));
        }
        Type::Map(key, value) => format!(
            "Map<{}, {}>",
            type_to_ts(codegen, *key)?,
            type_to_ts(codegen, *value)?
        ),
        Type::Record(fields) => record_to_ts(codegen, fields)?,
        Type::Set(elem) => format!("Set<{}>", type_to_ts(codegen, *elem)?),
        Type::Promise(inner) | Type::PromiseFailable(inner, _) => {
            format!("Promise<{}>", type_to_ts(codegen, *inner)?)
        }
        Type::Cursor(inner) => format!("AsyncIterable<{}>", type_to_ts(codegen, *inner)?),
        Type::AsyncCursor(item, _) => {
            format!("AsyncIterable<{}>", type_to_ts(codegen, *item)?)
        }
        Type::Option(inner) => {
            let rendered = inner_type_to_ts(codegen, *inner)?;
            // WHY: an arrow type swallows a trailing `| null` into its result
            // (`(x) => T | null` is a function returning `T | null`), so an
            // optional function value needs parentheses.
            if rendered.contains("=>") && option_payload_is_func(codegen, *inner) {
                format!("({rendered}) | null")
            } else {
                format!("{rendered} | null")
            }
        }
        Type::Ref(_, inner) => type_to_ts(codegen, *inner)?,
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            codegen.type_ref(*def_id).into_owned()
        }
        Type::Alias(def_id, resolved) => {
            // Rust peels non-generic aliases to the resolved body so a
            // locale-pack or library alias DefId missing from the emit table
            // does not fail codegen. Generic aliases keep their declared name
            // (`X<number>`), matching the applied-use test.
            if codegen.alias_is_generic(*def_id) {
                codegen.type_ref(*def_id).into_owned()
            } else {
                type_to_ts(codegen, *resolved)?
            }
        }
        Type::Func(sig) => func_type_to_ts(codegen, sig)?,
        Type::Param(name) => match codegen.resolve_ident(*name).as_str() {
            "ignotum" => "unknown".to_owned(),
            "quidlibet" => "any".to_owned(),
            other => other.to_owned(),
        },
        Type::Applied(base, args) => applied_type_to_ts(codegen, *base, args)?,
        // Faber tuples are fixed-length positional aggregates: a TS tuple
        // type keeps element reads typed (labeled iuncta access included).
        Type::Tuple(elems) => format!("[{}]", join_type_ids(codegen, elems)?),
        Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => "unknown".to_owned(),
        Type::Error => "/* error */".to_owned(),
        Type::BoundedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => {
            // Capacity is a compile-time fact. The carrier is the target's
            // native array for every bounded list carrier. The statement
            // emitter owns the runtime length guard for bounded queue/stack
            // appende; a bounded list append is refused because the carrier
            // cannot enforce the capacity.
            format!("Array<{}>", type_to_ts(codegen, *element)?)
        }
        // A fixed-capacity buffer is the native carrier of its unbounded
        // counterpart; the capacity is checked where a value is stored into it.
        Type::BoundedString { .. } | Type::BoundedAscii { .. } => "string".to_owned(),
        Type::BoundedBytes { .. } => "Array<number>".to_owned(),
        Type::Union(members) => join_composite_type_ids(codegen, members, " | ")?,
        Type::Intersection(members) => join_composite_type_ids(codegen, members, " & ")?,
    })
}

/// Render scalar carriers and refuse policies without a runtime representation.
fn scalar_type_to_ts(codegen: &TsCodegen<'_>, ty: &Type) -> Result<String, CodegenError> {
    Ok(match ty {
        // Raw bits: unsigned `number` up to 32 bits, `bigint` at 64; non-byte widths fail closed.
        Type::Bits(width) => match width {
            radix_types::BitsWidth::B8
            | radix_types::BitsWidth::B16
            | radix_types::BitsWidth::B32 => "number".to_owned(),
            radix_types::BitsWidth::B64 => "bigint".to_owned(),
            radix_types::BitsWidth::Width(_) => {
                let marker = width.faber_marker();
                return Err(CodegenError::not_yet(
                    format!(
                        "the non-byte-aligned raw-bits type `{marker}` is not yet supported on the TypeScript target"
                    ),
                    vec![
                        DiagnosticArg::new("issue", "non_byte_bits_target_unsupported_not_yet"),
                        DiagnosticArg::new("type", marker),
                        DiagnosticArg::new("target", "ts"),
                    ],
                ));
            }
        },
        Type::TensorEdgePolicy(_) => {
            return Err(CodegenError {
                message: "tensor edge-policy markers have no TypeScript runtime value type"
                    .to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "tensor_edge_policy_marker_not_runtime_value",
                )],
            });
        }
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => {
            "number | bigint".to_owned()
        }
        Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, width)
            if is_bigint_word(*width) =>
        {
            "number | bigint".to_owned()
        }
        Type::Primitive(Primitive::Decimal)
        | Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::D64 | NumericWidth::DecimalBits(_) | NumericWidth::Inf,
        ) => "bigint".to_owned(),
        Type::Primitive(Primitive::Json) => codegen.runtime_helper(&JSON_VALUE),
        Type::Primitive(prim) | Type::SizedNumeric(prim, _) => primitive_to_ts(*prim)?,
        Type::ModularWord(width) => modular_word_to_ts(*width).to_owned(),
        // A static ranged cell rides its width's carrier; the range applies
        // once at the store/conversion node. A witness-ended range keeps its
        // by-name refusal (the shared gate refuses it first).
        Type::RangedInt { width, .. } => {
            if is_bigint_word(*width) {
                "number | bigint".to_owned()
            } else if width.integer_range().is_some() {
                "number".to_owned()
            } else {
                return Err(CodegenError::not_yet(
                    "ranged store policies have no TypeScript lowering yet".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "ranged_policy_target_unsupported",
                    )],
                ));
            }
        }
        Type::WitnessRangedInt { .. } => {
            return Err(CodegenError::not_yet(
                "ranged store policies have no TypeScript lowering yet".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "ranged_policy_target_unsupported",
                )],
            ));
        }
        Type::RangedArray { .. } => {
            return Err(CodegenError::not_yet(
                "list length ranges have no TypeScript lowering yet".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "ranged_list_target_unsupported",
                )],
            ));
        }
        Type::SaturatingWord(width) => {
            saturating_word_bounds_ts(*width)?;
            if is_bigint_word(*width) {
                "number | bigint".to_owned()
            } else {
                "number".to_owned()
            }
        }
        // N7e: a float cell (ranged or unranged) is the bare float of its width on the `number`
        // carrier; the policy check or clamp lives at the store/conversion node, not here.
        Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => "number".to_owned(),
        _ => {
            return Err(CodegenError {
                message: "non-scalar type passed to scalar type spelling".to_owned(),
                args: Vec::new(),
            });
        }
    })
}

/// Render a function type as a TypeScript arrow type.
fn func_type_to_ts(codegen: &TsCodegen<'_>, sig: &FuncSig) -> Result<String, CodegenError> {
    let mut out = String::from("(");
    for (idx, param) in sig.params.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let optional = if param.optional { "?" } else { "" };
        // A `mut` parameter is a one-element box at the value level, so the
        // function type carries the box too (the call site passes `[value]`).
        let boxed = param.mode == SemanticParamMode::MutRef && !param.optional;
        let spelled = type_to_ts(codegen, param.ty)?;
        let spelled = if boxed {
            format!("Array<{spelled}>")
        } else {
            spelled
        };
        write!(out, "p{}{}: {}", idx + 1, optional, spelled).ok();
    }
    out.push_str(") => ");
    if let Some(err) = sig.err {
        codegen.note_result_namespace();
        write!(
            out,
            "result.Result<{}, {}>",
            type_to_ts(codegen, sig.ret)?,
            type_to_ts(codegen, err)?
        )
        .ok();
    } else {
        out.push_str(&type_to_ts(codegen, sig.ret)?);
    }
    Ok(out)
}

/// Render an applied nominal, keeping size-free identities to their type
/// arguments and size-bearing ones to the nominal's class reference.
fn applied_type_to_ts(
    codegen: &TsCodegen<'_>,
    base: TypeId,
    args: &[AppliedArg],
) -> Result<String, CodegenError> {
    let (type_args, size_args) = split_applied_args(args);
    if size_args.is_empty() {
        // Size-free applied identities keep the historical spelling:
        // the base name plus its type arguments (never a bare `Foo<>`).
        let base_str = type_to_ts(codegen, base)?;
        return Ok(if type_args.is_empty() {
            base_str
        } else {
            format!("{base_str}<{}>", join_type_ids(codegen, &type_args)?)
        });
    }
    // A size-bearing applied nominal is an instance of the nominal's
    // class: the sizes are compile-time facts erased by the carrier,
    // so the type is the nominal reference with its type arguments
    // (never a tuple of its field identities, which no class
    // instance is).
    let base_str = type_to_ts(codegen, base)?;
    Ok(match codegen.types.get(base) {
        Type::Struct(_) => {
            format!(
                "{base_str}{}",
                applied_type_args_suffix(codegen, &type_args)?
            )
        }
        _ => {
            return Err(CodegenError::not_yet(
                "size generic arguments are unsupported on this target".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "size_generic_argument_unsupported",
                )],
            ));
        }
    })
}

/// Render a runtime container helper parameterized by one element type.
fn container_type_to_ts(
    codegen: &TsCodegen<'_>,
    item: &RuntimeItem,
    element: TypeId,
) -> Result<String, CodegenError> {
    Ok(format!(
        "{}<{}>",
        codegen.runtime_helper(item),
        type_to_ts(codegen, element)?
    ))
}

fn join_composite_type_ids(
    codegen: &TsCodegen<'_>,
    members: &[TypeId],
    separator: &str,
) -> Result<String, CodegenError> {
    if members.is_empty() {
        return Ok("never".to_owned());
    }
    let mut rendered = String::new();
    for (idx, member) in members.iter().enumerate() {
        if idx > 0 {
            rendered.push_str(separator);
        }
        let item = type_to_ts(codegen, *member)?;
        if (separator == " & " && item.contains(" | "))
            || (separator == " | " && option_payload_is_func(codegen, *member))
        {
            rendered.push('(');
            rendered.push_str(&item);
            rendered.push(')');
        } else {
            rendered.push_str(&item);
        }
    }
    Ok(rendered)
}

/// Render an ad-hoc record as a TypeScript object type.
///
/// The semantic representation is a map, so target codegen owns the stable
/// label order rather than inheriting hash-map iteration order.
fn record_to_ts(
    codegen: &TsCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
) -> Result<String, CodegenError> {
    let mut fields = fields.iter().collect::<Vec<_>>();
    fields.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let mut rendered = String::from("{ ");
    for (index, (name, ty)) in fields.into_iter().enumerate() {
        if index > 0 {
            rendered.push_str("; ");
        }
        rendered.push_str(&codegen.resolve_ident(*name));
        rendered.push_str(": ");
        rendered.push_str(&type_to_ts(codegen, *ty)?);
    }
    rendered.push_str(" }");
    Ok(rendered)
}

/// Collapse stacked Faber option wrappers before adding TypeScript's null arm.
///
/// `T | null | null` is equivalent but noisy; TypeScript null does not encode
/// option depth.
fn inner_type_to_ts(codegen: &TsCodegen<'_>, type_id: TypeId) -> Result<String, CodegenError> {
    let mut current = type_id;
    while let Type::Option(inner) = codegen.types.get(current) {
        current = *inner;
    }
    type_to_ts(codegen, current)
}

/// Whether the payload under any option or non-generic alias layers is a
/// function type (rendered as an arrow type).
fn option_payload_is_func(codegen: &TsCodegen<'_>, type_id: TypeId) -> bool {
    let mut current = type_id;
    loop {
        match codegen.types.get(current) {
            Type::Option(inner) | Type::Ref(_, inner) => current = *inner,
            Type::Alias(def_id, resolved) if !codegen.alias_is_generic(*def_id) => {
                current = *resolved;
            }
            Type::Func(_) => return true,
            _ => return false,
        }
    }
}

/// Render a slice of type ids as comma-separated TypeScript type text.
fn join_type_ids(codegen: &TsCodegen<'_>, ids: &[TypeId]) -> Result<String, CodegenError> {
    let mut out = String::new();
    for (idx, id) in ids.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&type_to_ts(codegen, *id)?);
    }
    Ok(out)
}

/// Split an applied argument list into type and size arguments.
///
/// Argument kinds survive into the emitted identity: `Size` args choose the
/// carrier form, `Type` args stay type arguments (or substitute into a
/// structural tuple identity).
fn split_applied_args(args: &[AppliedArg]) -> (Vec<TypeId>, Vec<IndexId>) {
    let mut type_args = Vec::new();
    let mut size_args = Vec::new();
    for arg in args {
        match arg {
            AppliedArg::Type(id) => type_args.push(*id),
            AppliedArg::Size(id) => size_args.push(*id),
            AppliedArg::Policy(_) => {}
        }
    }
    (type_args, size_args)
}

/// Render the `<T1, T2>` type-argument suffix for an applied identity, or the
/// empty string when there are no type arguments.
fn applied_type_args_suffix(
    codegen: &TsCodegen<'_>,
    type_args: &[TypeId],
) -> Result<String, CodegenError> {
    if type_args.is_empty() {
        return Ok(String::new());
    }
    Ok(format!("<{}>", join_type_ids(codegen, type_args)?))
}

/// The TypeScript spelling of a runtime-package helper, from the canonical
/// table (`radix_codegen_shared::runtime_api`): every helper a generated file
/// names is spelled here, never typed into an emitter.
///
/// # Errors
///
/// Returns [`CodegenError`] if the table has no TypeScript spelling for the row.
pub(crate) fn runtime_helper(item: &RuntimeItem) -> Result<String, CodegenError> {
    spell(Target::HirTypeScript, item).map_err(|error| CodegenError {
        message: format!(
            "TypeScript cannot spell runtime helper `{}.{}`: {error:?}",
            item.ns.as_str(),
            item.name
        ),
        args: Vec::new(),
    })
}

/// `value` spells as `any` until the TypeScript runtime has a richer carrier.
fn primitive_to_ts(prim: Primitive) -> Result<String, CodegenError> {
    let text = match prim {
        Primitive::Ascii | Primitive::String => "string",
        Primitive::Int
        | Primitive::Signed
        | Primitive::Unsigned
        | Primitive::Decimal
        | Primitive::Float => "number",
        Primitive::Bool => "boolean",
        Primitive::None => "null",
        Primitive::Void => "void",
        Primitive::Never => "never",
        Primitive::Unknown => "unknown",
        Primitive::Bytes => "Array<number>",
        Primitive::Regex => return runtime_helper(&REGEX_REGEX),
        // RD-3: the match carrier has no source name; the generated type is
        // the runtime package's `regex.Match`.
        Primitive::Match => return runtime_helper(&REGEX_MATCH),
        // Structural JSON-root carrier, not a wrapper class or `any` collapse.
        Primitive::Json => return runtime_helper(&JSON_VALUE),
        Primitive::Value => "any",
        Primitive::Instant => "instans.Instans",
    };
    Ok(text.to_owned())
}

/// `[min, max]` of a `saturating<W>` width as exact TypeScript integer text.
/// 64-bit bounds are emitted with `n` by the caller so the value remains exact.
///
/// # Errors
///
/// Returns [`CodegenError`] for a width that is not a saturating integer word.
pub(crate) fn saturating_word_bounds_ts(
    width: NumericWidth,
) -> Result<(&'static str, &'static str), CodegenError> {
    Ok(match width {
        NumericWidth::I8 => ("-128", "127"),
        NumericWidth::I16 => ("-32768", "32767"),
        NumericWidth::I32 => ("-2147483648", "2147483647"),
        NumericWidth::I64 => ("-9223372036854775808", "9223372036854775807"),
        NumericWidth::U8 => ("0", "255"),
        NumericWidth::U16 => ("0", "65535"),
        NumericWidth::U32 => ("0", "4294967295"),
        NumericWidth::U64 => ("0", "18446744073709551615"),
        _ => {
            return Err(CodegenError {
                message: format!(
                    "saturatus<{}> is not a saturating integer word",
                    width.faber_marker()
                ),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "ts_saturating_word_width_unsupported",
                )],
            });
        }
    })
}

/// The largest integer in the consecutive safe-integer range: 2^53 − 1.
const MAX_SAFE_INTEGER: i128 = 9_007_199_254_740_991;

/// Whether an integer width has a split carrier (`number` within the safe
/// integer range and `bigint` beyond it) or the narrower number carrier.
/// Besides the 64-bit widths, this covers every inferred width whose range
/// leaves the safe integers, such as the 63-bit quotient of two `i64` values.
pub(crate) fn is_bigint_word(width: NumericWidth) -> bool {
    width.is_fixed_int()
        && width
            .integer_range()
            .is_none_or(|(lo, hi)| lo < -MAX_SAFE_INTEGER || hi > MAX_SAFE_INTEGER)
}

/// TypeScript carrier for a split integer family (`number` while safe,
/// `bigint` outside the JS safe-integer range). 64-bit bounded integers share
/// this carrier with the unbounded `int` family.
pub(crate) fn is_dynamic_integer_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::ModularWord(NumericWidth::I64 | NumericWidth::U64)
            | Type::SaturatingWord(NumericWidth::I64 | NumericWidth::U64)
            | Type::RangedInt {
                width: NumericWidth::I64 | NumericWidth::U64,
                ..
            }
    ) || matches!(
        ty,
        Type::SizedNumeric(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned,
            width,
        ) if is_bigint_word(*width)
    )
}

/// Element type of an interval expression, following reference and alias
/// wrappers so constructors can spell the same carrier as the typed interval.
pub(crate) fn intervallum_element_type(
    codegen: &TsCodegen<'_>,
    interval_type: Option<TypeId>,
) -> Option<TypeId> {
    let mut ty = interval_type?;
    loop {
        match codegen.types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Range(element, _) => return Some(*element),
            _ => return None,
        }
    }
}

/// Whether a type rides the fixed `bigint` carrier: `inf`, `d64` and `b64`.
pub(crate) fn type_rides_bigint(ty: &Type) -> bool {
    matches!(
        ty,
        Type::SizedNumeric(Primitive::Int, NumericWidth::D64 | NumericWidth::Inf)
            | Type::Bits(radix_types::BitsWidth::B64)
    )
}

/// Whether the expression's carrier is the exact `bigint`. An expression the
/// checker left untyped is a `number` literal by default (ruling 19(h)).
pub(crate) fn expr_rides_bigint(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    expr.ty
        .is_some_and(|ty| type_rides_bigint(codegen.types.get(ty)))
}

/// TypeScript carrier for a `modulus<W>` modular word. 64-bit cells normalize
/// to `number` in the safe range and use `bigint` outside it.
fn modular_word_to_ts(width: NumericWidth) -> &'static str {
    if is_bigint_word(width) {
        "number | bigint"
    } else {
        "number"
    }
}

#[cfg(test)]
#[path = "types_test.rs"]
mod tests;

/// Whether storing `value` into a register-class `vector`/`matrix` cell must
/// copy it (operator ruling 7b25889f R1: they are silent values, `b ← a`
/// copies).
///
/// A place read — a name, a field, an element, a null assertion — hands over
/// the source's own array, so the store duplicates it. A construct, a
/// conversion, a call or a literal already produces a fresh value of its own,
/// and every store copies, so it needs no second duplicate.
pub(crate) fn register_class_store_copies(
    codegen: &TsCodegen<'_>,
    value: &radix_hir::HirExpression,
) -> bool {
    let is_place = matches!(
        value.kind,
        radix_hir::HirExpressionKind::Path(_)
            | radix_hir::HirExpressionKind::Field(..)
            | radix_hir::HirExpressionKind::Index(..)
            | radix_hir::HirExpressionKind::NonNull(..)
    );
    is_place
        && value
            .ty
            .is_some_and(|ty| codegen.types.is_register_class_value(ty))
}

/// Whether an owned register-class `vector`/`matrix` parameter receives its own
/// value at entry (operator ruling 7b25889f R1). `de` and `in` parameters are
/// references to the caller's value and are not copies.
pub(crate) fn register_class_param_copies(
    codegen: &TsCodegen<'_>,
    param: &radix_hir::HirParam,
) -> bool {
    !matches!(
        param.mode,
        radix_hir::HirParamMode::Ref | radix_hir::HirParamMode::Mut
    ) && codegen.types.is_register_class_value(param.ty)
}
