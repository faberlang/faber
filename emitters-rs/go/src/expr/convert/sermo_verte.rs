#![allow(clippy::wildcard_imports)]
use super::*;

/// The runtime readers that materialize a conversation into one target type:
/// the trapping form and the form whose failure is a returned `error`.
pub(in crate::expr) struct SermoReader {
    plain: &'static RuntimeItem,
    result: &'static RuntimeItem,
    /// A Go generic reader: the call names its type argument.
    generic: bool,
}

impl SermoReader {
    /// The spelling of the reader `item` for a conversation read into `go_ty`.
    fn spell(
        &self,
        codegen: &GoCodegen<'_>,
        item: &RuntimeItem,
        go_ty: &str,
    ) -> Result<String, CodegenError> {
        let name = codegen.rt_helper(item)?;
        Ok(if self.generic {
            format!("{name}[{go_ty}]")
        } else {
            name
        })
    }
}

/// The reader for `target`, when a conversation reads into it: text, bool,
/// float, the dynamic value, a list of text, or a byte buffer.
pub(in crate::expr) fn sermo_reader_for_target(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
) -> Option<SermoReader> {
    let (plain, result) = match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Param(_) => {
            return Some(SermoReader {
                plain: &SERMO_READ_AS,
                result: &SERMO_READ_AS_RESULT,
                generic: true,
            });
        }
        Type::Primitive(Primitive::String) => (&SERMO_READ_TEXT, &SERMO_READ_TEXT_RESULT),
        Type::Primitive(Primitive::Bool) => (&SERMO_READ_BOOL, &SERMO_READ_BOOL_RESULT),
        Type::Primitive(Primitive::Float) => (&SERMO_READ_FLOAT, &SERMO_READ_FLOAT_RESULT),
        Type::Primitive(Primitive::Value) => (&SERMO_READ_VALUE, &SERMO_READ_VALUE_RESULT),
        Type::Primitive(Primitive::Bytes) => (&SERMO_READ_BYTES, &SERMO_READ_BYTES_RESULT),
        Type::Array(element)
            if matches!(
                normalize_receiver_type(codegen.types.get(*element), codegen.types),
                Type::Primitive(Primitive::String)
            ) =>
        {
            (&SERMO_READ_STRINGS, &SERMO_READ_STRINGS_RESULT)
        }
        Type::Array(element)
            if matches!(
                codegen.types.get(*element),
                Type::Bits(radix_types::BitsWidth::B8)
            ) =>
        {
            (&SERMO_READ_BYTES, &SERMO_READ_BYTES_RESULT)
        }
        _ => return None,
    };
    Some(SermoReader {
        plain,
        result,
        generic: false,
    })
}

/// A bare `sermo ↦ T` (text, bool, float, value, list of text, bytes) whose
/// leaf fault crosses into the active `⇥` channel as the `{kind, path}` record
/// (a `value`/`ignotum` channel, or a registered `value ↦ E` row): a failable
/// operation hoisted like a failable call, its failure the returned `error`
/// instead of a trap.
pub(crate) fn is_sermo_failure_conversio(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        recovery: None,
        ..
    } = &expr.kind
    else {
        return false;
    };
    source_is_sermo(source, codegen)
        && sermo_reader_for_target(codegen, *target).is_some()
        && codegen.frame_fault_route().is_some()
}

/// Emit the bare `sermo ↦ T` `expr` as a `func() (T, error)` call. Only valid
/// when [`is_sermo_failure_conversio`].
pub(crate) fn generate_sermo_failure_conversio_result(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (
        Some(route),
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            ..
        },
    ) = (codegen.frame_fault_route(), &expr.kind)
    else {
        return Err(CodegenError {
            message: "Go sermo failure result received another expression".to_owned(),
            args: Vec::new(),
        });
    };
    let Some(reader) = sermo_reader_for_target(codegen, *target) else {
        return Err(CodegenError {
            message: "Go sermo failure result has no reader for its target".to_owned(),
            args: Vec::new(),
        });
    };
    let go_ty = types::type_to_go(codegen, *target)?;
    writer.write(&format!("func() ({go_ty}, error) {{ "));
    let reader_fn = reader.spell(codegen, reader.result, &go_ty)?;
    if receiver_is_addressable(source) {
        writer.write("value, err := ");
        writer.write(&reader_fn);
        writer.write("(&");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    } else {
        writer.write("sermo := ");
        generate_expr(codegen, source, writer)?;
        writer.write("; value, err := ");
        writer.write(&reader_fn);
        writer.write("(&sermo)");
    }
    writer.write("; if err != nil { return value, ");
    writer.write(&codegen.frame_fault_error_expr(route, "err")?);
    writer.write(" }; return value, nil }()");
    Ok(())
}

/// Whether `expr` is a bare `sermo ↦ void` in a failable body whose fault
/// crosses into the channel: its failure is a returned `error`, not a trap.
pub(crate) fn is_sermo_unit_failure_conversio(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> bool {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        recovery: None,
        ..
    } = &expr.kind
    else {
        return false;
    };
    codegen.in_failable_context()
        && source_is_sermo(source, codegen)
        && matches!(
            normalize_receiver_type(codegen.types.get(*target), codegen.types),
            Type::Primitive(Primitive::Void)
        )
}

/// Emit the `error` result of draining the conversation of the unit
/// conversion `expr`, and the fault expression a failure becomes.
pub(crate) fn generate_sermo_unit_failure_drain(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let route = codegen.frame_fault_route();
    let HirExpressionKind::Conversion { source, .. } = &expr.kind else {
        return Err(CodegenError {
            message: "Go sermo unit failure received another expression".to_owned(),
            args: Vec::new(),
        });
    };
    generate_sermo_materializer_call(
        codegen,
        source,
        &codegen.rt_helper(&SERMO_DRAIN_RESULT)?,
        Some("error"),
        writer,
    )?;
    match route {
        Some(route) => codegen.frame_fault_error_expr(route, "err"),
        None => Ok("err".to_owned()),
    }
}

/// A trapping or recovering `sermo ↦ T` read for the reader-backed targets
/// other than text (text keeps its own route).
pub(in crate::expr) fn generate_sermo_typed_read(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    reader: &SermoReader,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    let Some(fallback) = recovery else {
        return generate_sermo_materializer_call(
            codegen,
            source,
            &reader.spell(codegen, reader.plain, &go_ty)?,
            Some(&go_ty),
            writer,
        );
    };
    writer.write(&format!("func() {go_ty} {{ value, err := "));
    generate_sermo_materializer_call(
        codegen,
        source,
        &reader.spell(codegen, reader.result, &go_ty)?,
        Some(&format!("({go_ty}, error)")),
        writer,
    )?;
    writer.write("; if err != nil { return ");
    generate_expr(codegen, fallback, writer)?;
    writer.write(" }; return value }()");
    Ok(())
}

/// `float ↦ integer` width, reading a float cell as the bare float it is
/// (N7e: the shared rule only knows the bare floats).
pub(crate) fn float_integer_conversio(
    types: &radix_types::TypeTable,
    from: radix_types::TypeId,
    to: radix_types::TypeId,
) -> Option<radix_types::NumericWidth> {
    let mut peeled = from;
    while let Type::Alias(_, inner) = types.get(peeled) {
        peeled = *inner;
    }
    if matches!(types.get(peeled), Type::PolicyFloat(_, _)) {
        peeled = types.primitive(Primitive::Float);
    }
    radix_types::numeric_width::float_integer_conversio(types, peeled, to)
}

/// A declaration-owned error conversion on a call that is not unpacked at a
/// propagation boundary (its statement, `redde` or hoisted position). The
/// conversion applies where the callee's error leaves for the enclosing
/// function's channel; a call emitted as a bare value has no such boundary.
pub(in crate::expr) fn unsupported_error_conversion() -> CodegenError {
    CodegenError::not_yet("declared error conversion propagation is unsupported on the Go target outside a propagating call position".to_owned(), vec![DiagnosticArg::new(
            "issue",
            "go_error_conversion_unsupported",
        )])
}

pub(in crate::expr) fn generate_value_conversion(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    target_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(target_ty), codegen.types) {
        Type::Primitive(Primitive::String) => {
            writer.write("fmt.Sprint(");
            writer.write(value_expr);
            writer.write(")");
        }
        Type::Primitive(Primitive::Int) => {
            generate_strconv_int_iife(writer, value_expr);
        }
        Type::Primitive(Primitive::Float) => {
            generate_strconv_float_iife(codegen, writer, value_expr)?;
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            writer.write(&format!(
                "func() *big.Int {{ v, ok := {}({value_expr}); if !ok {{ {} }}; return v }}()",
                codegen.rt_helper(&INF_FROM_VALOR)?,
                crate::trap_form::conversion_fail(codegen, "value to integer conversion failed")
            ));
        }
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            let target = types::type_to_go(codegen, target_ty)?;
            writer.write(&target);
            writer.write("(");
            writer.write(value_expr);
            writer.write(")");
        }
        Type::Primitive(Primitive::Bool) => {
            writer.write("func() bool { v, _ := strconv.ParseBool(fmt.Sprint(");
            writer.write(value_expr);
            writer.write(")); return v }()");
        }
        _ => writer.write(value_expr),
    }
    Ok(())
}

/// A dynamic (`value`/`ignotum`) element whose target type has no sound Go
/// extraction: the runner refuses the target, or Go has no carrier for the
/// untyped item. Fail closed by name instead of storing the `any` into a
/// typed slot (uncompilable Go and a divergence from the runner).
///
/// b2a0b4b8-6 per-class verdicts for the shapes the base fallthrough handed
/// to `generate_typed_value_conversion` (`dest = item`): all four decline.
/// That assignment is invalid Go (every `any` needs a type assertion), and
/// the runner's `extract_dynamic_value_for_type` has no extraction arm for
/// any of them either, so passing the item through would be unsound even if
/// it compiled. `go build` rejects each carrier:
/// - option (`T ∪ none`): carrier `*T` — `any` is not assignable to `*T`.
/// - enum: carrier is the named interface type — `any` does not implement it.
/// - bits (`b16`/`b32`/`b64`, and `b8` when it arrives as an element):
///   carrier `uintN` — `any` is not assignable to `uintN`. A direct
///   `list<b8>` is read as the bytes byte list by the type-driven view
///   before this funnel.
/// - tuple: carrier `[]any` — `any` is not assignable to `[]any`.
pub(in crate::expr) fn unsupported_valor_element(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
) -> CodegenError {
    let spelling = types::type_to_go(codegen, element).unwrap_or_else(|_| {
        format!(
            "{:?}",
            normalize_receiver_type(codegen.types.get(element), codegen.types)
        )
    });
    CodegenError::not_yet(
        format!(
            "Go cannot extract a `valor` element as `{spelling}`; the runner refuses this element type or Go has no sound carrier for it"
        ),
        vec![
            DiagnosticArg::new("issue", "go_valor_element_unsupported"),
            DiagnosticArg::new("element", spelling),
        ],
    )
}

/// Whether `ty` is one of the dynamic carriers the runner reads elements out
/// of (`value`/`ignotum`); their Go carrier is `any`.
pub(in crate::expr) fn is_dynamic_value_source(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Value | Primitive::Unknown)
    )
}

pub(in crate::expr) fn generate_bool_conversion_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
    {
        Some(Type::Primitive(Primitive::Bool)) => {
            generate_expr(codegen, source, writer)?;
        }
        Some(Type::Primitive(Primitive::String | Primitive::Ascii)) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(" != \"\")");
        }
        Some(
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
        ) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(" != 0)");
        }
        Some(Type::Option(_) | Type::Primitive(Primitive::None)) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(" != nil)");
        }
        _ => {
            // EDGE: Unknown values use Go's parser rather than Faber truthiness.
            // Parse failures keep the current zero-value false behavior.
            writer.write("func() bool { v, _ := strconv.ParseBool(fmt.Sprint(");
            generate_expr(codegen, source, writer)?;
            writer.write(")); return v }()");
        }
    }
    Ok(())
}

pub(in crate::expr) fn generate_verte_array_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    elem_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Array(elements) = &source.kind {
        return generate_typed_array_expr(codegen, elem_ty, None, elements, writer);
    }

    // WHY: Typed list verte reuses conversion's element conversion so same-shape
    // copies stay identity instead of the untyped Atoi/ParseBool round-trip.
    if let Some(
        Type::Array(source_elem)
        | Type::BoundedArray {
            element: source_elem,
            ..
        },
    ) = normalized_source_type(source, codegen.types)
    {
        return generate_array_data_conversion(codegen, source, *source_elem, elem_ty, writer);
    }

    let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
    writer.write("func() []");
    writer.write(&elem_go_ty);
    writer.write(" { src := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; out := make([]");
    writer.write(&elem_go_ty);
    writer.write(", len(src)); for i, value := range src { out[i] = ");
    generate_value_conversion(codegen, "value", elem_ty, writer)?;
    writer.write(" }; return out }()");
    Ok(())
}

pub(in crate::expr) fn generate_verte_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    entries: Option<&[radix_hir::HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(def_id) = target_struct_def_id(target, codegen) {
        if let Some(entries) = entries {
            let type_name = types::type_to_go(codegen, target)?;
            super::collection::with_creo_hook(codegen, def_id, &type_name, writer, |writer| {
                generate_verte_struct_literal(codegen, target, def_id, entries, writer)
            })?;
        } else {
            generate_expr(codegen, source, writer)?;
        }
        return Ok(());
    }

    generate_verte_target_conversion(codegen, source, target, entries, writer)
}

/// Emit a value as `text`: a text literal directly, a `littera` as its
/// one-letter string, a decimal in its shortest form, otherwise the display
/// form. Shared by the `↦` and `∷` text targets.
pub(in crate::expr) fn write_textus_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // GC-001 U3: literal sources emit directly, skipping the fmt.Sprint wrap.
    if let Some(lit) = string_literal_text(codegen, source) {
        writer.write(&lit);
    } else if super::is_littera_expr(codegen, source) {
        // D10.5 `littera ↦ text`: the one-letter string.
        writer.write("string(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    } else if super::decimal::is_decimal(codegen, source) {
        // D2.6: a decimal renders in its shortest form.
        super::decimal::write_display(codegen, source, writer)?;
    } else if let Some(bits) = float_source_bits(codegen, source)? {
        // A float renders as the runner's `to_string` does: plain digits at
        // any magnitude, where `fmt.Sprint` switches to an exponent.
        writer.write(&codegen.rt_helper(&TEXT_FLOAT)?);
        writer.write("(float64(");
        generate_expr(codegen, source, writer)?;
        writer.write(&format!("), {bits})"));
    } else {
        writer.write("fmt.Sprint(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// The bit width of a float source (`32` or `64`), when `source` is a float.
pub(in crate::expr) fn float_source_bits(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
) -> Result<Option<u32>, CodegenError> {
    let Some(ty) = source.ty else {
        return Ok(None);
    };
    if !matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        return Ok(None);
    }
    Ok(match types::type_to_go(codegen, ty)?.as_str() {
        "float32" => Some(32),
        "float64" => Some(64),
        _ => None,
    })
}

/// `instans ↦ text`: format through the declared precision contract.
pub(in crate::expr) fn write_instans_text_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(source_ty) = source.ty else {
        return Err(CodegenError {
            message: "Go instant text conversion requires source type metadata".into(),
            args: Vec::new(),
        });
    };
    generate_instans_format_expr_from_expr(codegen, source, source_ty, writer)
}

/// A Go type assertion `.(T)` compiles only over an interface value. The
/// dynamic scalars lower to `any` and enums/interfaces to sealed Go
/// interfaces, so assertions over them are sound; every other source (a
/// `json` document included — a concrete `map[string]any`) would fail the
/// Go build with "not an interface", so those conversions decline by name.
pub(in crate::expr) fn assertion_source_is_interface(
    types: &radix_types::TypeTable,
    source_ty: radix_types::TypeId,
) -> bool {
    match normalize_receiver_type(types.get(source_ty), types) {
        Type::Primitive(Primitive::Value | Primitive::Unknown)
        | Type::Enum(_)
        | Type::Interface(_) => true,
        Type::Applied(base, _) => matches!(types.get(*base), Type::Enum(_) | Type::Interface(_)),
        _ => false,
    }
}

/// The named refusal for a `.(T)` fallback whose source has no interface
/// representation on Go (see [`assertion_source_is_interface`]).
pub(in crate::expr) fn type_assertion_concrete_source_error() -> CodegenError {
    CodegenError::not_yet(
        "Go cannot type-assert a value whose source type has no \
             interface representation"
            .to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_type_assertion_concrete_source_unsupported",
        )],
    )
}

pub(in crate::expr) fn generate_verte_target_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    entries: Option<&[radix_hir::HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.types.get(target) {
        Type::Map(key_ty, value_ty) => {
            // A brace literal with quoted keys (`{"a": 1} ∷ map<K, V>`) is a
            // JSON document, not keyed entries: its members build the map.
            if entries.is_none()
                && let HirExpressionKind::Literal(HirLiteral::JsonValue(value)) = &source.kind
            {
                super::literal::generate_json_valor_for_go_type(codegen, value, target, writer)?;
            } else {
                generate_map_literal(codegen, *key_ty, *value_ty, entries, writer)?;
            }
        }
        Type::Record(fields) => {
            generate_record_literal(codegen, target, fields, entries, writer)?;
        }
        Type::Array(elem_ty) => {
            generate_verte_array_expr(codegen, source, *elem_ty, writer)?;
        }
        // A list literal ascribed to a set builds the set and drops duplicates.
        Type::Set(target_elem) if list_source_elem(source, codegen).is_some() => {
            let source_elem = list_source_elem(source, codegen).unwrap_or(*target_elem);
            generate_list_to_set_conversio(codegen, source, source_elem, *target_elem, writer)?;
        }
        Type::Matrix(elem_ty, shape) if matches!(source.kind, HirExpressionKind::Array(_)) => {
            generate_matrix_literal(codegen, source, *elem_ty, *shape, writer)?;
        }
        // The synthesized zero of a vector: an array of zero lanes already in
        // the target's element type, built into the register carrier.
        Type::Vector(elem_ty, width) if matches!(source.kind, HirExpressionKind::Array(_)) => {
            generate_vector_from_list_conversio(
                codegen, source, *elem_ty, *elem_ty, *width, writer,
            )?;
        }
        Type::Option(inner_ty) => {
            generate_option_wrapped_expr(codegen, source, *inner_ty, writer)?;
        }
        Type::Primitive(Primitive::Value)
            if source.ty.is_some_and(|source_ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(source_ty), codegen.types),
                    Type::Option(_)
                )
            }) =>
        {
            writer.write("func() any { var v any = ");
            generate_expr(codegen, source, writer)?;
            writer.write("; if v == nil { ");
            writer.write(&crate::trap_form::fail(codegen, "unwrap of none"));
            writer.write(" }; if p, ok := v.(*any); ok { if p == nil { ");
            writer.write(&crate::trap_form::fail(codegen, "unwrap of none"));
            writer.write(" }; return *p }; return v }()");
        }
        Type::Primitive(Primitive::Value) => {
            writer.write("any(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::String) if source_is_instans(source, codegen) => {
            write_instans_text_conversion(codegen, source, writer)?;
        }
        Type::Primitive(Primitive::String) if source_is_sermo(source, codegen) => {
            generate_sermo_materializer_call(
                codegen,
                source,
                &codegen.rt_helper(&SERMO_READ_TEXT)?,
                Some("string"),
                writer,
            )?;
        }
        Type::Primitive(Primitive::String) => write_textus_conversion(codegen, source, writer)?,
        Type::Primitive(Primitive::Int) => {
            generate_strconv_int_iife_from_expr(codegen, source, &[], writer, None)?;
        }
        Type::Primitive(Primitive::Float) => {
            generate_strconv_float_iife_from_expr(codegen, source, writer, None)?;
        }
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | Type::PolicyFloat(_, _) => {
            generate_sized_numeric_verte_expr(codegen, source, target, writer)?;
        }
        Type::Primitive(Primitive::Bool) => {
            generate_bool_conversion_expr(codegen, source, writer)?;
        }
        Type::Enum(_) | Type::Interface(_) if variant_value_expr(source, codegen) => {
            // WHY: Variant constructors already produce the concrete Go value
            // that satisfies the enum/interface representation; asserting again
            // would be redundant and can reject valid concrete construction.
            generate_expr(codegen, source, writer)?;
        }
        Type::Applied(base, args)
            if matches!(codegen.types.get(*base), Type::Enum(_))
                && variant_value_expr(source, codegen) =>
        {
            // WHY: A variant of a generic enum is a generic Go struct; the
            // value must be constructed at the enum instance's type arguments
            // (`Nada[int]{}`) and already satisfies the instantiated interface.
            let type_args = types::applied_type_args_go(codegen, args)?;
            generate_instantiated_variant(codegen, source, &type_args, writer)?;
        }
        Type::ModularWord(_) | Type::SaturatingWord(_)
            if exact::word_ascription_applies(codegen, source, target) =>
        {
            // An integer ascribed to a word type lands under the word's policy
            // (reduce or clamp), never a Go type assertion.
            exact::generate_word_ascription(codegen, source, target, writer)?;
        }
        Type::ModularWord(_) | Type::SaturatingWord(_)
            if source
                .ty
                .is_some_and(|ty| bits_integer_conversio(codegen.types, ty, target)) =>
        {
            writer.write(&types::type_to_go(codegen, target)?);
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Bits(_)
            if source
                .ty
                .is_some_and(|ty| bits_integer_conversio(codegen.types, ty, target)) =>
        {
            // An integer (or same-width bits) value ascribed to a raw-bits
            // type is the cast; a type assertion needs an interface value.
            writer.write(&types::type_to_go(codegen, target)?);
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        _ => {
            // The assertion fallback needs an interface source; a concrete
            // source (a json document, a map) would fail the Go build, so it
            // declines by name instead.
            if source
                .ty
                .is_some_and(|ty| !assertion_source_is_interface(codegen.types, ty))
            {
                return Err(type_assertion_concrete_source_error());
            }
            generate_expr(codegen, source, writer)?;
            writer.write(".(");
            writer.write(&types::type_to_go(codegen, target)?);
            writer.write(")");
        }
    }
    Ok(())
}

pub(in crate::expr) fn generate_record_literal(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, radix_types::TypeId>,
    entries: Option<&[radix_hir::HirObjectField]>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(entries) = entries else {
        return Err(CodegenError {
            message: "Go record conversion requires object entries".to_owned(),
            args: Vec::new(),
        });
    };
    if let Some(source) = entries.iter().find_map(|entry| match &entry.key {
        radix_hir::HirObjectKey::Spread(source) => Some(source),
        _ => None,
    }) {
        return generate_record_update(codegen, target, fields, entries, source, writer);
    }
    writer.write(&types::type_to_go(codegen, target)?);
    writer.write("{");
    // Keyed fields do not depend on the carrier's layout; keep evaluation order.
    // The written order rides the value as display metadata (types::record_field_order).
    let written = entries
        .iter()
        .filter_map(|entry| match &entry.key {
            radix_hir::HirObjectKey::Ident(name) | radix_hir::HirObjectKey::String(name) => {
                Some(*name)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    let ordo = types::record_field_order(codegen, fields, written);
    let mut wrote_any = false;
    for entry in entries {
        let (name, value) = match (&entry.key, &entry.value) {
            (
                radix_hir::HirObjectKey::Ident(name) | radix_hir::HirObjectKey::String(name),
                Some(value),
            ) => (*name, value),
            (radix_hir::HirObjectKey::Spread(_) | radix_hir::HirObjectKey::Computed(_), _) => {
                return Err(CodegenError {
                    message: "Go record conversion requires static fields".to_owned(),
                    args: Vec::new(),
                });
            }
            (_, None) => continue,
        };
        let Some(field_ty) = fields.get(&name) else {
            return Err(CodegenError {
                message: format!("record construction references unknown field {name:?}"),
                args: Vec::new(),
            });
        };
        if wrote_any {
            writer.write(", ");
        }
        writer.write(&crate::decl::capitalize(codegen.resolve_symbol(name)));
        writer.write(": ");
        generate_expr_for_go_type(codegen, value, *field_ty, writer)?;
        wrote_any = true;
    }
    if !ordo.is_empty() {
        if wrote_any {
            writer.write(", ");
        }
        writer.write(types::RECORD_ORDER_FIELD);
        writer.write(&format!(": \"{ordo}\""));
    }
    writer.write("}");
    Ok(())
}

/// Emit copy-with-changes (`Genus { … } ex source`, D15.1) as a Go closure.
///
/// The overrides evaluate into typed temporaries first and the source last,
/// in Faber source order. The source is copied by Go value assignment, so the
/// copy is shallow: slice and map fields share their backing with the source
/// (D15.3). Field defaults never apply; the source supplies omitted fields.
/// Emit record copy-with-changes (`record { … } ex source`) as a Go closure.
///
/// The overrides evaluate into typed temporaries first and the source last, in
/// Faber source order. The source is copied by Go value assignment, so unchanged
/// slice and map fields share their backing with the source.
pub(in crate::expr) fn generate_record_update(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, radix_types::TypeId>,
    entries: &[radix_hir::HirObjectField],
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target)?;
    let base = hygiene::UPDATE_BASE;
    writer.write(&format!("func() {target_go} {{ "));
    let mut assigned = Vec::with_capacity(entries.len());
    for field in entries {
        if matches!(field.key, HirObjectKey::Spread(_)) {
            continue;
        }
        let field_name = struct_literal_field_name(&field.key)?;
        let Some(value) = &field.value else { continue };
        let Some(field_ty) = fields.get(&field_name) else {
            return Err(CodegenError {
                message: format!("record update references unknown field {field_name:?}"),
                args: Vec::new(),
            });
        };
        let temp = format!("{base}_{}", assigned.len() + 1);
        writer.write(&format!("var {temp} "));
        writer.write(&types::type_to_go(codegen, *field_ty)?);
        writer.write(" = ");
        generate_expr_for_go_type(codegen, value, *field_ty, writer)?;
        writer.write("; ");
        assigned.push((field_name, temp));
    }
    writer.write(&format!("{base} := "));
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    for (field_name, temp) in assigned {
        writer.write(&format!(
            "{base}.{} = {temp}; ",
            crate::decl::capitalize(codegen.resolve_symbol(field_name))
        ));
    }
    writer.write(&format!("return {base} }}()"));
    Ok(())
}

pub(in crate::expr) fn generate_verte_struct_update(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    def_id: radix_hir::DefId,
    entries: &[radix_hir::HirObjectField],
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target_go = types::type_to_go(codegen, target)?;
    let base = hygiene::UPDATE_BASE;
    writer.write(&format!("func() {target_go} {{ "));
    let mut assigned = Vec::with_capacity(entries.len());
    for field in entries {
        if matches!(field.key, HirObjectKey::Spread(_)) {
            continue;
        }
        let field_name = struct_literal_field_name(&field.key)?;
        let Some(value) = &field.value else { continue };
        let temp = format!("{base}_{}", assigned.len() + 1);
        writer.write(&format!("var {temp} "));
        if let Some(field_ty) = codegen.struct_field_type(def_id, field_name) {
            let sponte = codegen.struct_field_is_sponte(def_id, field_name);
            // A sponte genus slot is the genus pointer itself: no second `*`.
            let field_go = if sponte && !types::is_genus_pointer(codegen, field_ty) {
                format!("*{}", types::type_to_go(codegen, field_ty)?)
            } else {
                types::type_to_go(codegen, field_ty)?
            };
            writer.write(&field_go);
            writer.write(" = ");
            if sponte {
                generate_option_wrapped_expr(codegen, value, field_ty, writer)?;
            } else {
                generate_expr_for_go_type(codegen, value, field_ty, writer)?;
            }
        } else {
            return Err(CodegenError {
                message: format!("copy-with-changes references unknown field {field_name:?}"),
                args: Vec::new(),
            });
        }
        writer.write("; ");
        assigned.push((field_name, temp));
    }
    // A genus is `*T`: the source is dereferenced into a fresh struct value,
    // updated, and returned by address, so the source allocation is untouched.
    writer.write(&format!("{base} := *"));
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    // `from` takes VALUES (need 38a83ac8, rule 5): Go's struct assignment
    // shares slice and map backing, so every inherited collection field the
    // braces do not set is rebuilt from the copied struct.
    for field_name in codegen.struct_fields(def_id).unwrap_or_default() {
        if assigned.iter().any(|(set, _)| set == field_name) {
            continue;
        }
        let Some(field_ty) = codegen.struct_field_type(def_id, *field_name) else {
            continue;
        };
        let access = format!("{base}.{}", capitalize(codegen.resolve_symbol(*field_name)));
        let sponte = codegen.struct_field_is_sponte(def_id, *field_name);
        if let Some(copy) = go_inherited_copy(codegen, field_ty, sponte, &access, 0)? {
            writer.write(&format!("{access} = {copy}; "));
        }
    }
    for (field_name, temp) in assigned {
        writer.write(&format!(
            "{base}.{} = {temp}; ",
            capitalize(codegen.resolve_symbol(field_name))
        ));
    }
    writer.write(&format!("return &{base} }}()"));
    Ok(())
}

pub(in crate::expr) fn generate_verte_struct_literal(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    def_id: radix_hir::DefId,
    entries: &[radix_hir::HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(source) = entries.iter().find_map(|field| match &field.key {
        HirObjectKey::Spread(source) => Some(source),
        _ => None,
    }) {
        return codegen.with_applied_subst(def_id, Some(target), || {
            generate_verte_struct_update(codegen, target, def_id, entries, source, writer)
        });
    }
    // The literal's type name is spelled in the expression's enclosing scope,
    // not under an outer genus literal's field substitution. In particular,
    // `Box<T>` nested in `Box<Box<T>>` must keep the enclosing `T` rather than
    // recursively turning it into `Box<T>`.
    let go_ty = codegen.without_subst(|| types::type_to_go(codegen, target))?;
    codegen.with_applied_subst(def_id, Some(target), || {
        generate_verte_struct_fields(codegen, &go_ty, def_id, entries, writer)
    })
}

pub(in crate::expr) fn generate_verte_struct_fields(
    codegen: &GoCodegen<'_>,
    go_ty: &str,
    def_id: radix_hir::DefId,
    entries: &[radix_hir::HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A genus is `*T`; its literal is the allocation `&T{...}`.
    writer.write(&format!("&{}", go_ty.strip_prefix('*').unwrap_or(go_ty)));
    writer.write("{");
    let mut wrote_any = false;
    let mut provided = Vec::with_capacity(entries.len());
    for field in entries {
        let field_name = struct_literal_field_name(&field.key)?;
        let Some(value) = &field.value else { continue };
        provided.push(field_name);
        if wrote_any {
            writer.write(", ");
        }
        writer.write(&capitalize(codegen.resolve_symbol(field_name)));
        writer.write(": ");
        if let Some(field_ty) = codegen.struct_field_type(def_id, field_name) {
            if codegen.struct_field_is_sponte(def_id, field_name) {
                generate_option_wrapped_expr(codegen, value, field_ty, writer)?;
            } else {
                generate_expr_for_go_type(codegen, value, field_ty, writer)?;
            }
        } else {
            generate_expr(codegen, value, writer)?;
        }
        wrote_any = true;
    }
    if let Some(fields) = codegen.struct_fields(def_id) {
        for field in fields {
            if provided.contains(field) {
                continue;
            }
            let Some(default) = codegen.struct_field_default(def_id, *field) else {
                continue;
            };
            let Some(field_ty) = codegen.struct_field_type(def_id, *field) else {
                continue;
            };
            if wrote_any {
                writer.write(", ");
            }
            writer.write(&capitalize(codegen.resolve_symbol(*field)));
            writer.write(": ");
            if codegen.struct_field_is_sponte(def_id, *field) {
                generate_option_wrapped_expr(codegen, default, field_ty, writer)?;
            } else {
                generate_expr_for_go_type(codegen, default, field_ty, writer)?;
            }
            wrote_any = true;
        }
    }
    writer.write("}");
    Ok(())
}

pub(in crate::expr) fn struct_literal_field_name(
    key: &HirObjectKey,
) -> Result<radix_lexer::Symbol, CodegenError> {
    match key {
        HirObjectKey::Ident(name) | HirObjectKey::String(name) => Ok(*name),
        HirObjectKey::Computed(_) => Err(CodegenError::not_yet(
            "computed object keys are not emitted by Go struct literal codegen",
            Vec::new(),
        )),
        HirObjectKey::Spread(_) => Err(CodegenError::not_yet(
            "object spread is not emitted by Go struct literal codegen",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_struct_literal_object_spread_unsupported",
            )],
        )),
    }
}

pub(in crate::expr) fn generate_regex_conversio_source(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Regex(pattern, flags)) = &source.kind {
        writer.write(&super::literal::render_regex_pattern(
            codegen.resolve_symbol(*pattern),
            flags.map(|flag| codegen.resolve_symbol(flag)),
        ));
        return Ok(());
    }

    match source.ty.map(|ty| codegen.types.get(ty)) {
        Some(Type::Primitive(Primitive::Ascii)) => {
            writer.write("string(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        _ => generate_expr(codegen, source, writer)?,
    }
    Ok(())
}
