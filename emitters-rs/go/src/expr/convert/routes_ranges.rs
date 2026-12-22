#![allow(clippy::wildcard_imports)]
use super::*;

pub(crate) fn generate_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::ranged_list::write_checked(codegen, source, target, recovery, true, writer)?
        || super::ranged_list::write_plain_copy(codegen, source, target, writer)?
    {
        return Ok(());
    }
    let to = normalize_receiver_type(codegen.types.get(target), codegen.types);
    let from = normalized_source_type(source, codegen.types);
    let to_half = types::half_bits_field(to);
    let from_half = from.and_then(types::half_bits_field);
    if to_half.is_some() || from_half.is_some() {
        // Numeric BF16 conversions are distinct from the exact bit casts below.
        if params.is_empty() && recovery.is_none() {
            if to_half == Some("faberBF16")
                && matches!(
                    from,
                    Some(Type::SizedNumeric(
                        Primitive::Float,
                        radix_types::NumericWidth::F32
                    ))
                )
            {
                // A NaN must not round into infinity: preserve its sign and
                // high payload bits and set the quiet bit. Finite values use
                // round-to-nearest, ties-to-even in the discarded low bits.
                writer.write(
                    "func(v float32) struct { faberBF16 uint16 } { b := math.Float32bits(v); ",
                );
                writer.write("if b & 0x7f800000 == 0x7f800000 && b & 0x007fffff != 0 { ");
                writer.write("return struct { faberBF16 uint16 }{uint16(b >> 16) | 0x40} }; ");
                writer.write("return struct { faberBF16 uint16 }{uint16((b + 0x7fff + ((b >> 16) & 1)) >> 16)} }(");
                generate_narrowed_use_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(());
            }
            if from_half == Some("faberBF16")
                && matches!(
                    to,
                    Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
                )
            {
                writer.write("math.Float32frombits(uint32((");
                generate_narrowed_use_expr(codegen, source, writer)?;
                writer.write(").faberBF16) << 16)");
                return Ok(());
            }
        }
        match (from, to, from_half, to_half) {
            (Some(Type::Bits(radix_types::BitsWidth::B16)), _, _, Some(field)) => {
                writer.write(&format!(
                    "{}{{{field}: uint16(",
                    types::type_to_go(codegen, target)?
                ));
                generate_narrowed_use_expr(codegen, source, writer)?;
                writer.write(")}");
            }
            (_, Type::Bits(radix_types::BitsWidth::B16), Some(field), _) => {
                writer.write("(");
                generate_narrowed_use_expr(codegen, source, writer)?;
                writer.write(&format!(").{field}"));
            }
            (_, _, Some(a), Some(b)) if a == b => {
                generate_narrowed_use_expr(codegen, source, writer)?
            }
            (_, Type::Primitive(Primitive::Value), Some(_), _) => {
                writer.write("any(");
                generate_narrowed_use_expr(codegen, source, writer)?;
                writer.write(")");
            }
            _ => return Err(types::unsupported_half_operation()),
        }
        return Ok(());
    }
    if params.is_empty()
        && recovery.is_none()
        && let Some(value) = widened_f32_literal(codegen, source, target)
    {
        writer.write(&go_float_literal(value));
        return Ok(());
    }
    // `x ↦ policy<W, lo ‥ hi>`: the exact value enters the cell through its
    // range; a trapping cell fails like a checked narrowing.
    if params.is_empty()
        && let Some((policy, width, range)) = super::exact_ranged::slot_range(codegen.types, target)
        && (exact::is_int_operand(codegen, source) || exact::is_exact_root(codegen, source))
    {
        return super::exact_ranged::generate_ranged_conversio(
            codegen,
            source,
            target,
            policy,
            width,
            range,
            match recovery {
                Some(fallback) => RangeExit::Trap(Some(fallback)),
                None => RangeExit::Trap(None),
            },
            writer,
        );
    }
    if codegen.types.ranged_float_parts(target).is_some() {
        let mut value = CodeWriter::new();
        let wide = codegen.types.primitive(Primitive::Float);
        let narrowed = match &source.kind {
            HirExpressionKind::Path(def)
                if super::narrowed_use_requires_unwrap(codegen, source) =>
            {
                Some(*def)
            }
            _ => None,
        };
        if let Some(def) = narrowed {
            codegen.push_deref_path(def);
        }
        // Parse and dynamic-conversion failures return from the wide carrier
        // closure, so a recovery already typed as f32 must be widened there.
        let wide_recovery = recovery.map(|fallback| HirExpression {
            id: fallback.id,
            kind: HirExpressionKind::Conversion {
                source: Box::new(fallback.clone()),
                target: HirConversionTarget::Type(wide),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: None,
            },
            ty: Some(wide),
            span: fallback.span,
        });
        let result = generate_conversio_routes(
            codegen,
            source,
            wide,
            params,
            wide_recovery.as_ref(),
            &mut value,
        );
        if narrowed.is_some() {
            codegen.pop_deref_path();
        }
        result?;
        let failure = if let Some(recovery) = recovery {
            let mut fallback = CodeWriter::new();
            generate_expr_for_go_type(codegen, recovery, target, &mut fallback)?;
            format!("return {}", fallback.finish())
        } else {
            let (policy, width, lo, hi, inclusive) = codegen
                .types
                .ranged_float_parts(target)
                .ok_or_else(|| CodegenError {
                    message: "missing ranged float target".to_owned(),
                    args: Vec::new(),
                })?;
            let display = radix_types::ranged_float_display(policy, width, lo, hi, inclusive);
            exact::ranged_float_failure(codegen, width, &format!(" does not fit in `{display}`"))
        };
        writer.write(
            &exact::ranged_float_expr(codegen.types, target, &value.finish(), &failure, false)
                .ok_or_else(|| CodegenError {
                    message: "unsupported ranged float width".to_owned(),
                    args: Vec::new(),
                })?,
        );
        return Ok(());
    }
    if let Some(width) = exact::saturating_float_cell(codegen, target) {
        let mut value = CodeWriter::new();
        // Convert to the wide carrier before clamping; narrowing a constant to
        // float32 here can overflow at Go compile time and loses finite inputs.
        let wide = codegen.types.primitive(Primitive::Float);
        let narrowed = match &source.kind {
            HirExpressionKind::Path(def)
                if super::narrowed_use_requires_unwrap(codegen, source) =>
            {
                Some(*def)
            }
            _ => None,
        };
        if let Some(def) = narrowed {
            codegen.push_deref_path(def);
        }
        let result = generate_conversio_routes(codegen, source, wide, params, recovery, &mut value);
        if narrowed.is_some() {
            codegen.pop_deref_path();
        }
        result?;
        let failure = if let Some(recovery) = recovery {
            let mut fallback = CodeWriter::new();
            generate_expr_for_go_type(codegen, recovery, target, &mut fallback)?;
            format!("return {}", fallback.finish())
        } else {
            exact::saturating_float_conversion_failure(codegen, width)
        };
        writer.write(&exact::saturating_float_expr(
            width,
            &value.finish(),
            &failure,
        ));
        return Ok(());
    }
    if exact::trapping_float_cell(codegen, target).is_some() {
        return generate_trapping_float_conversio_expr(
            codegen, source, target, params, writer, recovery,
        );
    }
    // A source the checker narrowed to its payload still lives in pointer
    // storage; every read of it inside the conversion goes through the pointer.
    let narrowed = match &source.kind {
        HirExpressionKind::Path(def_id) if super::narrowed_use_requires_unwrap(codegen, source) => {
            Some(*def_id)
        }
        _ => None,
    };
    if let Some(def_id) = narrowed {
        codegen.push_deref_path(def_id);
    }
    let result = generate_conversio_routes(codegen, source, target, params, recovery, writer);
    if narrowed.is_some() {
        codegen.pop_deref_path();
    }
    result
}

/// Widening must round an f32 literal before Go sees it as an untyped constant.
pub(crate) fn widened_f32_literal(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
) -> Option<f64> {
    if codegen.types.ranged_float_parts(target).is_some()
        || exact::saturating_float_cell(codegen, target).is_some()
        || exact::trapping_float_cell(codegen, target).is_some()
    {
        return None;
    }
    if !matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
    ) || !source.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
        )
    }) {
        return None;
    }
    match &source.kind {
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(f64::from(*value as f32)),
        _ => None,
    }
}

/// The conversion routes of `↦`, by target; a float cell reads as its bare
/// float here, and the `trapping` check wraps the result in
/// [`generate_conversio_expr`].
#[allow(clippy::too_many_lines)]
pub(in crate::expr) fn generate_conversio_routes(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if try_record_genus_copy(codegen, source, target, writer)? {
        return Ok(());
    }
    // An optional dynamic value rides a `*any` carrier; every conversion arm
    // reads the source as the value itself, so the pointer would be printed or
    // asserted instead of its content.
    if let Some(Type::Option(inner)) = source.ty.map(|ty| codegen.types.get(ty))
        && matches!(
            normalize_receiver_type(codegen.types.get(*inner), codegen.types),
            Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown)
        )
    {
        return Err(CodegenError::not_yet(
            "Go cannot convert out of an optional dynamic value".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "go_optional_valor_conversio_unsupported",
            )],
        ));
    }
    // `opt<b8> ↦ integer` (the byte-read row, e.g. `bytes.accipe(i) ↦ u8`):
    // unwrap first — the payload is raw bits, a Go cast reads it — and an
    // absent optional fails the run with the runner's Nil refusal.
    if let Some(Type::Option(inner)) = source.ty.map(|ty| codegen.types.get(ty))
        && matches!(
            normalize_receiver_type(codegen.types.get(*inner), codegen.types),
            Type::Bits(radix_types::BitsWidth::B8)
        )
        && matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
        )
    {
        let go_ty = types::type_to_go(codegen, target)?;
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { faberOpt := ");
        generate_expr(codegen, source, writer)?;
        writer.write("; if faberOpt == nil { ");
        match recovery {
            Some(fallback) => {
                writer.write("return ");
                generate_expr_for_go_type(codegen, fallback, target, writer)?;
            }
            None => writer.write(&crate::trap_form::fail(
                codegen,
                "unsupported conversion to integer from nil",
            )),
        }
        writer.write(" }; return ");
        writer.write(&go_ty);
        writer.write("(*faberOpt) }()");
        return Ok(());
    }
    // Width-changing raw-bit lists are byte streams, not element-wise casts.
    // Repack the source elements in the requested byte order before applying
    // the target element layout, matching the runner's list conversion.
    if generate_bits_list_width_conversio(codegen, source, target, params, recovery, writer)? {
        return Ok(());
    }
    // The implemented raw-bit/numeric layouts were handled above. Keep the
    // shared gate for width-changing pairs whose element types have no Go byte
    // representation, so unsupported conversions still fail by name.
    radix_codegen_shared::reject_list_width_decode(
        codegen.types,
        source.ty,
        target,
        endian_hint(codegen, params).is_some(),
        "go",
    )?;
    if generate_wide_bits_text(codegen, source, target, recovery, writer)? {
        return Ok(());
    }
    if !is_byte_list_text_conversion(codegen.types, source.ty, target) {
        radix_codegen_shared::reject_list_text_conversion(codegen.types, source.ty, target, "go")?;
    }
    // A conversation read into text-free typed values (bool, float, the dynamic
    // value, a list of text, bytes): the typed readers, never a type assertion
    // over the handle.
    if source_is_sermo(source, codegen)
        && !matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::Primitive(Primitive::String)
        )
        && let Some(reader) = sermo_reader_for_target(codegen, target)
    {
        return generate_sermo_typed_read(codegen, source, target, &reader, recovery, writer);
    }
    // `bytes|list<b8> ↦ tensor<E, [shape]> via le|be` (bulk typed
    // reinterpretation): decode the byte stream in the hinted order, one
    // element per exact-width chunk, before the aggregate list arm treats the
    // bytes as elements and mis-emits.
    if let Some(source_ty) = normalized_source_type(source, codegen.types)
        && is_bytes_tensor_pair(codegen, source_ty, target)
    {
        return generate_bytes_tensor_conversio(codegen, source, target, params, recovery, writer);
    }
    if is_byte_stream_type(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        codegen.types,
    ) && !matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::BoundedArray { .. } | Type::BoundedBytes { .. }
    ) && let Some(Type::Tensor(element, _)) = normalized_source_type(source, codegen.types)
    {
        return generate_tensor_bytes(codegen, source, *element, params, writer);
    }
    if matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::BoundedBytes { .. }
    ) && matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Vector(..))
    ) {
        return generate_vector_octeti_write(codegen, source, target, params, writer);
    }
    // `x ↦ bytes<N>` from a sized scalar has no Go emit arm; the bounded-text
    // route would emit `len(v)` over a numeric carrier, so it declines by name.
    if matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::BoundedBytes { .. }
    ) && matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::SizedNumeric(Primitive::Int | Primitive::Float, _))
    ) {
        if endian_hint(codegen, params).is_some() {
            return generate_scalar_octeti_write(codegen, source, params, writer);
        }
        return Err(scalar_octeti_conversio_unsupported());
    }
    if generate_aggregate_conversio_expr(codegen, source, target, recovery, writer)? {
        return Ok(());
    }
    // Ruling 40: every `↦` into or out of the unbounded integer `inf`.
    if super::inf::try_generate_conversio(codegen, source, target, params, recovery, writer)? {
        return Ok(());
    }
    // Ruling 24: into `wrapping<W>` / `saturating<W>` the exact source value
    // reduces or clamps; it never fails, so no recovery applies.
    if let Some(decimal) = exact::word_conversio_source(codegen, source, target) {
        return exact::generate_word_conversio(
            codegen,
            source,
            target,
            match decimal {
                exact::WordConversioSource::Integer => None,
                exact::WordConversioSource::Decimal(width) => Some(width),
            },
            rounding_hint(codegen, params),
            writer,
        );
    }
    if target_is_word(codegen, target)
        && source.ty.is_some_and(|source_ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(source_ty), codegen.types),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
            )
        })
    {
        return generate_float_to_word_conversio_expr(
            codegen,
            source,
            target,
            rounding_hint(codegen, params),
            recovery,
            writer,
        );
    }
    if exact::try_generate_exact_root_conversio(codegen, source, target, recovery, writer)? {
        return Ok(());
    }

    if let Some(def_id) = target_struct_def_id(target, codegen) {
        return generate_struct_conversio_expr(codegen, source, target, def_id, recovery, writer);
    }

    // D10.6: `littera` text rows and the `code` hint.
    if super::character_conversion::try_generate_littera_conversion(
        codegen, source, target, params, recovery, writer,
    )? {
        return Ok(());
    }

    // WHY: `bytes ↦ W via be|le` is a fixed-width endian
    // unpack. be/le stay hex-slot hints; they must not become strconv bases or
    // host-endian NativeEndian. Unsupported widths fail closed instead of the
    // historical bytes text-parse path. A byte list (`list<b8>`, bounded or
    // not) is the same byte stream and takes the scalar unpack row too.
    // `list<b8> ↦ list<b8> via le|be` is not a scalar read: a one-byte
    // cell never changes byte order, so it takes the plain byte-list row.
    if source_is_byte_stream(source, codegen)
        && endian_hint(codegen, params).is_some()
        && !is_byte_stream_type(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            codegen.types,
        )
    {
        if matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::SizedNumeric(Primitive::Float, _)
        ) {
            return generate_octeti_endian_fractus_expr(
                codegen, source, target, params, recovery, writer,
            );
        }
        return generate_octeti_endian_numerus_expr(
            codegen, source, target, params, recovery, writer,
        );
    }

    if let Some((source_width, target_width)) = source.ty.and_then(|source_ty| {
        radix_types::numeric_width::saturating_integer_conversio(codegen.types, source_ty, target)
    }) {
        // D11.1: into or out of `saturatus<W>` range-checks (never clamps).
        if radix_types::NumericWidth::is_checked_integer_conversio(source_width, target_width) {
            return generate_checked_integer_conversio_expr(
                codegen,
                source,
                target,
                source_width,
                target_width,
                RangeExit::Trap(recovery),
                writer,
            );
        }
        writer.write(&types::type_to_go(codegen, target)?);
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let Some((source_width, target_width)) = source
        .ty
        .and_then(|source_ty| checked_integer_conversio(codegen.types, source_ty, target))
    {
        return generate_checked_integer_conversio_expr(
            codegen,
            source,
            target,
            source_width,
            target_width,
            RangeExit::Trap(recovery),
            writer,
        );
    }

    // D1.11 / D11.8: `float ↦ int<W>` truncates and range-checks; Go's native
    // conversion wraps or is implementation-defined (`uint8(300.0)`, NaN).
    if let Some(target_width) = source
        .ty
        .and_then(|source_ty| float_integer_conversio(codegen.types, source_ty, target))
    {
        return generate_checked_float_conversio_expr(
            codegen,
            source,
            target,
            target_width,
            rounding_hint(codegen, params),
            RangeExit::Trap(recovery),
            writer,
        );
    }

    // `bN ↦ f<N>` and `f<N> ↦ bN` reinterpret the bit pattern; a numeric cast
    // would convert the value (need 6a13d711).
    if let Some(source_ty) = source.ty
        && let Some(reinterpret) = bits_float_reinterpret(codegen.types, source_ty, target)
    {
        writer.write("math.");
        writer.write(reinterpret);
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }

    // A raw-bits value converts to or from an integer of the same carrier
    // family by a plain Go cast; `bN ↦ bN` is the value itself (need 6a13d711).
    if let Some(source_ty) = source.ty
        && bits_integer_conversio(codegen.types, source_ty, target)
    {
        let source_is_bits = matches!(
            normalize_receiver_type(codegen.types.get(source_ty), codegen.types),
            Type::Bits(_)
        );
        let target_is_bits = matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::Bits(_)
        );
        if source_is_bits && target_is_bits {
            generate_expr(codegen, source, writer)?;
        } else {
            writer.write(&types::type_to_go(codegen, target)?);
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        return Ok(());
    }

    // Target-native door: a member/method chain rooted at a target-native
    // import is an opaque runtime value; its entry into a scalar slot goes
    // through the reflect-based `faberDoor*` helpers (GoNeeds emits them
    // once). A sized target converts from the f64 or i64 door at its store;
    // the integer door truncates, as Go's conversion and Python's int() do.
    if codegen.is_target_rooted(source)
        && let Some((helper, door_ty)) = crate::expr::target_scalar_door(codegen.types, target)
    {
        let go_ty = types::type_to_go(codegen, target)?;
        if go_ty == door_ty {
            writer.write(&format!("{helper}("));
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        } else {
            writer.write(&format!("{go_ty}({helper}("));
            generate_expr(codegen, source, writer)?;
            writer.write("))");
        }
        return Ok(());
    }
    // `list<b8>` takes the byte-list rows the retired `bytes` word had.
    let target_view = match codegen.types.get(target) {
        Type::Array(element)
            if matches!(
                codegen.types.get(*element),
                Type::Bits(radix_types::BitsWidth::B8)
            ) =>
        {
            &super::OCTETI_LIST
        }
        other => other,
    };
    match target_view {
        // decimal-widths D5: decimal conversion rows (d↔i, d↔float,
        // text→d, float→d) rescale the carrier per the width's scale.
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            generate_decimal_target_conversio_expr(
                codegen, source, target, *width, writer, recovery,
            )?;
        }
        Type::Primitive(Primitive::Void) if source_is_sermo(source, codegen) => {
            generate_sermo_materializer_call(
                codegen,
                source,
                &codegen.rt_helper(&SERMO_DRAIN)?,
                None,
                writer,
            )?;
        }
        Type::Primitive(Primitive::Int) => {
            generate_numerus_conversio_expr(codegen, source, params, writer, recovery)?;
        }
        Type::Primitive(Primitive::Float) => {
            generate_fractus_conversio_expr(codegen, source, writer, recovery)?;
        }
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | Type::PolicyFloat(_, _) => {
            generate_sized_numeric_conversio_expr(
                codegen, source, target, params, writer, recovery,
            )?;
        }
        Type::Primitive(Primitive::String) if source_is_instans(source, codegen) => {
            write_instans_text_conversion(codegen, source, writer)?;
        }
        Type::Primitive(Primitive::String) if source_is_octeti(source, codegen) => {
            generate_textus_from_octeti_expr(codegen, source, writer, recovery)?;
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
        Type::Primitive(Primitive::Ascii) if source_is_text_or_bytes(source, codegen) => {
            generate_ascii_conversio_expr(codegen, source, writer, recovery)?;
        }
        Type::Primitive(Primitive::Ascii) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".(string)");
        }
        Type::Primitive(Primitive::String) => write_textus_conversion(codegen, source, writer)?,
        Type::Primitive(Primitive::Bytes) => {
            generate_octeti_conversio_expr(codegen, source, writer)?;
        }
        Type::Primitive(Primitive::Bool) => {
            generate_bool_conversio_expr(codegen, source, writer, recovery)?;
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            generate_time_parse_iife_from_expr(codegen, source, target, writer, recovery)?;
        }
        Type::Primitive(Primitive::Json)
            if matches!(
                normalized_source_type(source, codegen.types),
                Some(Type::Primitive(Primitive::Json))
            ) || matches!(
                source.kind,
                HirExpressionKind::Literal(HirLiteral::JsonValue(radix_syntax::JsonValue::Object(
                    _
                )))
            ) =>
        {
            generate_expr(codegen, source, writer)?;
        }
        Type::Primitive(Primitive::Value) => {
            writer.write("any(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Regex) => {
            generate_regex_conversio_expr(codegen, source, target, recovery, writer)?;
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity } => {
            generate_bounded_text_conversio_expr(
                codegen, source, target, *capacity, params, recovery, writer,
            )?;
        }
        _ => {
            // Unspecialized fallback: Go type assertion. The emit-arm probe
            // records this as the ◐ tier. The assertion needs an interface
            // source; a concrete source would fail the Go build, so it
            // declines by name instead.
            conversio_arm_mark_fallback();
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

/// `↦` into a bounded text buffer (`text<N>`, `ascii<N>`, `bytes<N>`).
///
/// The Go carrier is the plain `string` / `[]byte` with the capacity erased,
/// so the conversion is where the capacity law lives: the source value is
/// bound once and its length (Unicode scalars for `text<N>`, bytes
/// otherwise) is checked against the literal capacity. An integer source with
/// a `hex`, `bin` or `oct` hint packs its digits, zero-padded to the capacity
/// (`37 ↦ ascii<8> via hex` is `00000025`).
pub(in crate::expr) fn generate_bounded_text_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    capacity: radix_types::IndexId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A solved capacity is a literal; an unsolved `ascii<size _>` is the digit
    // count of the pack itself, so it pads and checks nothing.
    let width = match codegen.types.get_index(capacity) {
        radix_types::IndexExpr::Literal(width) => Some(*width),
        radix_types::IndexExpr::Infer(_) | radix_types::IndexExpr::Unspecified => None,
        _ => {
            return Err(CodegenError::not_yet(
                "Go bounded text conversion needs a literal capacity".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_bounded_text_capacity_unsupported",
                )],
            ));
        }
    };
    let go_ty = types::type_to_go(codegen, target)?;
    let exit = RangeExit::Trap(recovery);
    let source_is_integer = matches!(
        normalized_source_type(source, codegen.types),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _)
        )
    );
    if source_is_integer
        && matches!(codegen.types.get(target), Type::BoundedAscii { .. })
        && let Some(base) = radix_parse_base(codegen, params)
    {
        // `%0*x` zero-pads to the capacity; a longer result is the overflow.
        let verb = match base {
            "16" => 'x',
            "2" => 'b',
            _ => 'o',
        };
        exit.write_open(&go_ty, writer);
        writer.write(" n := ");
        generate_expr(codegen, source, writer)?;
        writer.write("; if n < 0 { ");
        exit.write_failure(
            codegen,
            target,
            "ascii packing cannot use a negative source",
            writer,
        )?;
        let pad = width.unwrap_or(0);
        writer.write(&format!(" }}; s := fmt.Sprintf(\"%0*{verb}\", {pad}, n); "));
        if let Some(width) = width {
            writer.write(&format!("if len(s) > {width} {{ "));
            exit.write_failure(
                codegen,
                target,
                "ascii packing exceeds the available width",
                writer,
            )?;
            writer.write(" }; ");
        }
        writer.write("return s");
        exit.write_close(writer);
        return Ok(());
    }
    let Some(width) = width else {
        return Err(CodegenError::not_yet(
            "Go bounded text conversion needs a literal capacity".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "go_bounded_text_capacity_unsupported",
            )],
        ));
    };
    let (length, message) = match codegen.types.get(target) {
        Type::BoundedString { .. } => ("len([]rune(v))", "text to bounded text conversion failed"),
        Type::BoundedAscii { .. } => ("len(v)", "ascii to bounded ascii conversion failed"),
        _ => (
            "len(v)",
            radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED,
        ),
    };
    if matches!(codegen.types.get(target), Type::BoundedBytes { .. }) {
        exit.write_open(&go_ty, writer);
        writer.write(" v := ");
        generate_expr(codegen, source, writer)?;
        writer.write(&format!("; if len(v) > {width} {{ "));
        exit.write_failure(codegen, target, message, writer)?;
        writer.write(&format!(
            " }}; out := make([]byte, {width}, {width}); copy(out, v); return out[:len(v)]"
        ));
        exit.write_close(writer);
        return Ok(());
    }
    exit.write_open(&go_ty, writer);
    writer.write(" v := ");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!("; if {length} > {width} {{ "));
    exit.write_failure(codegen, target, message, writer)?;
    writer.write(" }; return v");
    exit.write_close(writer);
    Ok(())
}

/// How a range-checked `↦` IIFE leaves when its value does not fit the target.
///
/// A conversion outside any failure frame, or `↦ T ⊥ default`, stays a plain
/// `func() T` IIFE: the failure panics (loud) or returns the recovery. Inside
/// a failure frame the hoisted form is `func() (T, error)`: the failure is
/// returned into the frame's error channel instead.
#[derive(Clone, Copy)]
pub(in crate::expr) enum RangeExit<'a> {
    /// `panic(message)`, or `return <recovery>` under `⊥`.
    Trap(Option<&'a HirExpression>),
    /// `return 0, errors.New(message)`.
    Error,
}

impl RangeExit<'_> {
    /// `func() T {`, or `func() (T, error) {` for [`RangeExit::Error`].
    pub(in crate::expr) fn write_open(self, go_ty: &str, writer: &mut CodeWriter) {
        match self {
            Self::Trap(_) => writer.write(&format!("func() {go_ty} {{")),
            Self::Error => writer.write(&format!("func() ({go_ty}, error) {{")),
        }
    }

    /// The failure arm of the IIFE.
    pub(in crate::expr) fn write_failure(
        self,
        codegen: &GoCodegen<'_>,
        target: radix_types::TypeId,
        message: &str,
        writer: &mut CodeWriter,
    ) -> Result<(), CodegenError> {
        match self {
            Self::Trap(Some(recovery)) => {
                writer.write("return ");
                generate_expr_for_go_type(codegen, recovery, target, writer)?;
            }
            Self::Trap(None) => writer.write(&crate::trap_form::conversion_fail(codegen, message)),
            Self::Error => writer.write(&format!("return 0, errors.New({message:?})")),
        }
        Ok(())
    }

    /// The end of the IIFE, after its `return <value>`.
    pub(in crate::expr) fn write_close(self, writer: &mut CodeWriter) {
        match self {
            Self::Trap(_) => writer.write(" }()"),
            Self::Error => writer.write(", nil }()"),
        }
    }
}

/// The range-checked `↦` forms that can return their failure.
pub(in crate::expr) enum RangeChecked {
    Integer(radix_types::NumericWidth, radix_types::NumericWidth),
    Float(radix_types::NumericWidth),
    RangedFloat,
    /// `x ↦ trapping<W, lo ‥ hi>`: the exact value enters the cell through its
    /// range and an outside value is the returned `error`.
    RangedInt(
        radix_types::IntPolicy,
        radix_types::NumericWidth,
        exact_ranged::SlotRange,
    ),
    Exact(exact::IntShape),
    Inf(exact::IntShape),
    /// `inf ↦ d64`: the runtime's scaled carrier range check returns its
    /// out-of-range result on the error channel.
    InfDecimal,
    /// `text ↦ regex`: the pattern is compiled in the conversion, and a
    /// rejected pattern is the returned `error` (RD-1).
    Regex,
    /// `integer ↦ d64`: the scaled carrier range-checks its product (A-22),
    /// and the out-of-range product is the returned `error`.
    Decimal(i128),
    /// `↦ d64` from a decimal computation: the exact value stores through
    /// `rt.DecTryStore`, and an out-of-range store is the returned `error`
    /// (decimal-widths D11.7).
    DecimalStore,
    /// A text or float decimal parse returns the runtime failure string.
    DecimalParse(radix_types::NumericWidth),
}

/// The range-checked arm `generate_conversio_expr` takes for `expr`, when `expr`
/// is a plain explicit `↦` (no hint, no `⊥`, no route) into or between integer
/// widths whose failure is a trap. This mirrors the arm order of
/// `generate_conversio_expr` for exactly those forms.
pub(in crate::expr) fn range_checked_plan(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> Option<RangeChecked> {
    let HirExpressionKind::Conversion {
        route: None,
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery: None,
        implicit: None,
    } = &expr.kind
    else {
        return None;
    };
    let target = *target;
    if codegen.types.ranged_float_parts(target).is_some() && params.is_empty() {
        return Some(RangeChecked::RangedFloat);
    }
    if let Some((policy, width, range)) = exact_ranged::slot_range(codegen.types, target)
        && params.is_empty()
        && (exact::is_int_operand(codegen, source) || exact::is_exact_root(codegen, source))
    {
        return (policy == radix_types::IntPolicy::Trapping)
            .then_some(RangeChecked::RangedInt(policy, width, range));
    }
    // WHY: a lone `via floor|ceil|half_even|trunc` is a rounding hint on a float to
    // integer conversion, which fails on the error channel like the bare form;
    // every other `via` clause keeps its own lowering.
    if params.len() == 1 && rounding_hint(codegen, params).is_some() {
        return float_integer_conversio(codegen.types, source.ty?, target).map(RangeChecked::Float);
    }
    // A parse-backed bare conversion has its own statement-level propagation.
    if !params.is_empty() || bare_parse_conversio_target(expr, codegen).is_some() {
        return None;
    }
    if is_regex_type(codegen, target) && source_is_text_like(source, codegen) {
        return Some(RangeChecked::Regex);
    }
    let trapping = |ty| {
        exact::shape_of_type_id(codegen, ty).filter(|shape| shape.policy == exact::Policy::Trapping)
    };
    if super::inf::is_inf_type(codegen, target) {
        return None;
    }
    if super::inf::uses_big_int(codegen, source) {
        if decimal_target_width(codegen, target).is_some() {
            return Some(RangeChecked::InfDecimal);
        }
        return trapping(target).map(RangeChecked::Inf);
    }
    if exact::word_conversio_source(codegen, source, target).is_some() {
        return None;
    }
    if exact::is_exact_root(codegen, source)
        && let Some(shape) = trapping(target)
    {
        return Some(RangeChecked::Exact(shape));
    }
    let source_ty = source.ty?;
    if let Some((source_width, target_width)) =
        radix_types::numeric_width::saturating_integer_conversio(codegen.types, source_ty, target)
    {
        return radix_types::NumericWidth::is_checked_integer_conversio(source_width, target_width)
            .then_some(RangeChecked::Integer(source_width, target_width));
    }
    if let Some((source_width, target_width)) =
        checked_integer_conversio(codegen.types, source_ty, target)
    {
        return Some(RangeChecked::Integer(source_width, target_width));
    }
    if let Some(target_width) = float_integer_conversio(codegen.types, source_ty, target) {
        return Some(RangeChecked::Float(target_width));
    }
    // decimal-widths D5: `integer ↦ d64` scales the carrier and range-checks
    // the product, so in a failure frame the out-of-range value takes the
    // channel like the integer rows above. A decimal source keeps its own
    // identity/store rows, an `inf` source keeps the `inf` row, and a non
    // integer source parses — mirroring the arm order of the decimal target
    // routes.
    if decimal_target_width(codegen, target).is_some()
        && decimal_source_width(codegen, source).is_some()
        && super::decimal::is_computation(codegen, source)
    {
        // decimal-widths D11.7: an explicit `↦ d64` from a decimal
        // computation stores the exact value, and an out-of-range store
        // takes the channel like the scaling row instead of trapping past
        // the declared `⇥` (a `⊥` recovery returns inline and is not
        // planned here).
        return Some(RangeChecked::DecimalStore);
    }
    if let Some(width) = decimal_target_width(codegen, target)
        && decimal_source_width(codegen, source).is_none()
        && !super::inf::is_inf_expr(codegen, source)
        && matches!(
            normalized_source_type(source, codegen.types),
            Some(
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
            )
        )
    {
        return radix_codegen_shared::decimal::decimal_scale_factor(width)
            .map(RangeChecked::Decimal);
    }
    if let Some(width) = decimal_target_width(codegen, target)
        && decimal_source_width(codegen, source).is_none()
        && !super::inf::is_inf_expr(codegen, source)
    {
        return Some(RangeChecked::DecimalParse(width));
    }
    None
}

/// The decimal target width of a `↦` that takes the scaled-integer row
/// (decimal-widths D5); `None` for every other target.
pub(crate) fn decimal_target_width(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
) -> Option<radix_types::NumericWidth> {
    match codegen.types.get(target) {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
        _ => None,
    }
}

/// Whether `expr` is a range-checked `↦` whose failure Go can return as an
/// `error` instead of trapping (see [`generate_range_checked_conversio_result`]).
pub(crate) fn is_range_checked_conversio(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    range_checked_plan(codegen, expr).is_some()
}

/// `↦ d64` from a decimal computation. Hoisting it out of `and` / `or` /
/// `coalesce` would run the store when the source skips that operand, so a
/// short-circuit frame refuses the bare form instead of opening a region.
pub(crate) fn is_decimal_store_conversio(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(
        range_checked_plan(codegen, expr),
        Some(RangeChecked::DecimalStore)
    )
}

/// Emit the range-checked `↦` `expr` as a `func() (T, error)` call: the failure
/// is the returned `error`. Only valid when [`is_range_checked_conversio`].
pub(crate) fn generate_range_checked_conversio_result(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (
        Some(plan),
        HirExpressionKind::Conversion {
            source,
            target,
            params,
            ..
        },
    ) = (range_checked_plan(codegen, expr), &expr.kind)
    else {
        return Err(CodegenError {
            message: "Go range-checked conversio result received another expression".to_owned(),
            args: Vec::new(),
        });
    };
    let HirConversionTarget::Type(target) = *target;
    let exit = RangeExit::Error;
    match plan {
        RangeChecked::RangedFloat => {
            let mut value = CodeWriter::new();
            let wide = codegen.types.primitive(Primitive::Float);
            let parse = parse_backed_conversio(source, target, params, codegen);
            if parse {
                let go_ty = types::type_to_go(codegen, target)?;
                writer.write(&format!("func() ({go_ty}, error) {{ "));
                generate_parse_binding(
                    codegen, source, params, wide, "parsed", "parseErr", writer,
                )?;
                writer.write("; if parseErr != nil { return 0, parseErr }; return ");
                value.write("parsed");
            } else {
                generate_conversio_routes(codegen, source, wide, params, None, &mut value)?;
            }
            let (policy, width, lo, hi, inclusive) = codegen
                .types
                .ranged_float_parts(target)
                .ok_or_else(|| CodegenError {
                    message: "missing ranged float target".to_owned(),
                    args: Vec::new(),
                })?;
            let display = radix_types::ranged_float_display(policy, width, lo, hi, inclusive);
            let bits = if width == radix_types::NumericWidth::F32 {
                32
            } else {
                64
            };
            let tail = format!(" does not fit in `{display}`");
            let failure = format!(
                "m := strconv.FormatFloat(float64(v), 'g', -1, {bits}); if m == \"+Inf\" {{ m = \"inf\" }} else if m == \"-Inf\" {{ m = \"-inf\" }}; return 0, errors.New(m + {tail:?})"
            );
            writer.write(
                &exact::ranged_float_expr(codegen.types, target, &value.finish(), &failure, true)
                    .ok_or_else(|| CodegenError {
                    message: "unsupported ranged float width".to_owned(),
                    args: Vec::new(),
                })?,
            );
            if parse {
                writer.write(" }()");
            }
            Ok(())
        }
        RangeChecked::Integer(source_width, target_width) => {
            generate_checked_integer_conversio_expr(
                codegen,
                source,
                target,
                source_width,
                target_width,
                exit,
                writer,
            )
        }
        RangeChecked::Float(target_width) => generate_checked_float_conversio_expr(
            codegen,
            source,
            target,
            target_width,
            rounding_hint(codegen, params),
            exit,
            writer,
        ),
        RangeChecked::RangedInt(policy, width, range) => exact_ranged::generate_ranged_conversio(
            codegen, source, target, policy, width, range, exit, writer,
        ),
        RangeChecked::Exact(shape) => {
            exact::generate_checked_exact_narrowing(codegen, source, target, shape, exit, writer)
        }
        RangeChecked::Inf(shape) => {
            super::inf::generate_checked_narrowing(codegen, source, target, shape, exit, writer)
        }
        RangeChecked::InfDecimal => {
            exit.write_open(super::ops::GO_DECIMAL_CARRIER, writer);
            writer.write(" v, ok := ");
            writer.write(&codegen.rt_helper(&INF_TO_DEC)?);
            writer.write("(");
            super::inf::write_operand(codegen, source, writer)?;
            writer.write("); if !ok { ");
            exit.write_failure(
                codegen,
                target,
                "text to integer conversion out of range",
                writer,
            )?;
            writer.write(" }; return v");
            exit.write_close(writer);
            Ok(())
        }
        RangeChecked::Regex => {
            writer.write(&codegen.rt_helper(&REGEX_NEW)?);
            writer.write("(");
            generate_regex_conversio_source(codegen, source, writer)?;
            writer.write(")");
            Ok(())
        }
        RangeChecked::Decimal(scale) => generate_integer_decimal_scaling_expr(
            codegen,
            source,
            target,
            scale,
            RangeExit::Error,
            writer,
        ),
        RangeChecked::DecimalParse(width) => {
            generate_decimal_parse_result(codegen, source, target, width, writer)
        }
        RangeChecked::DecimalStore => {
            exit.write_open(super::ops::GO_DECIMAL_CARRIER, writer);
            writer.write(" v, ok := ");
            writer.write(&codegen.rt_helper(&DEC_TRY_STORE)?);
            writer.write("(");
            super::decimal::write_dec(codegen, source, writer)?;
            writer.write("); if !ok { ");
            exit.write_failure(
                codegen,
                target,
                "text to integer conversion out of range",
                writer,
            )?;
            writer.write(" }; return v");
            exit.write_close(writer);
            Ok(())
        }
    }
}

/// Emit a decimal parse with its failure on the Go error channel.
pub(in crate::expr) fn generate_decimal_parse_result(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    writer.write(&format!("func() ({go_ty}, error) {{ v, failure := "));
    writer.write(&codegen.rt_helper(&DEC_TRY_PARSE)?);
    writer.write("(");
    if is_float_source(source, codegen) {
        writer.write("fmt.Sprint(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, source, writer)?;
    }
    writer.write(&format!(", {}); if failure != \"\" {{ return 0, fmt.Errorf(\"%s\", failure) }}; return {go_ty}(v), nil }}()", width.decimal_scale().unwrap_or(0)));
    Ok(())
}

pub(crate) fn is_float_source(source: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    )
}

pub(in crate::expr) fn is_regex_type(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::Regex)
    )
}

pub(in crate::expr) fn source_is_text_like(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::String | Primitive::Ascii))
    )
}

/// `text ↦ regex` outside a failure frame (or with a `⊥` recovery): the loud
/// form. The failure panics with the construct id payload, or returns the
/// recovery value; inside a frame the same conversion is hoisted and returns
/// its error instead (see [`generate_range_checked_conversio_result`]).
pub(in crate::expr) fn generate_regex_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    writer.write(&format!("func() {go_ty} {{ v, err := "));
    writer.write(&codegen.rt_helper(&REGEX_NEW)?);
    writer.write("(");
    generate_regex_conversio_source(codegen, source, writer)?;
    writer.write("); if err != nil { ");
    match recovery {
        Some(recovery) => {
            writer.write("return ");
            generate_expr_for_go_type(codegen, recovery, target, writer)?;
        }
        None => writer.write(&crate::trap_form::conversion_fail_raw(
            codegen,
            "err.Error()",
        )),
    }
    writer.write(" }; return v }()");
    Ok(())
}

/// D1.11: an integer `↦` whose target range does not hold every source value
/// is magnitude-checked — out of range panics, or returns the `⇥` recovery —
/// never a wrapping Go conversion (`uint8(300)` is 44). Only bounds inside the
/// source range are tested, so every guard constant is representable in the
/// source's Go type (`var v <source>` pins that type for literal sources).
pub(in crate::expr) fn generate_checked_integer_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    source_width: radix_types::NumericWidth,
    target_width: radix_types::NumericWidth,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lower, upper) =
        radix_types::NumericWidth::checked_integer_guards(source_width, target_width);
    let guards: Vec<String> = lower
        .map(|lo| format!("v < {lo}"))
        .into_iter()
        .chain(upper.map(|hi| format!("v > {hi}")))
        .collect();
    let go_ty = types::type_to_go(codegen, target)?;
    let source_go_ty = match source.ty {
        Some(source_ty) => types::type_to_go(codegen, source_ty)?,
        None => "int".to_owned(),
    };
    exit.write_open(&go_ty, writer);
    writer.write(" var v ");
    writer.write(&source_go_ty);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if ");
    writer.write(&guards.join(" || "));
    writer.write(" { ");
    let message = match exit {
        RangeExit::Trap(None) => "integer conversion out of range".to_owned(),
        _ => format!(
            "integer conversion value is outside {} range",
            target_width.rust_type()
        ),
    };
    exit.write_failure(codegen, target, &message, writer)?;
    writer.write(" }; return ");
    writer.write(&go_ty);
    writer.write("(v)");
    exit.write_close(writer);
    Ok(())
}

/// D1.11 / D11.8: `float ↦ int<W>` — NaN, ±Inf, or a truncation outside `W`
/// panics with the runner's text, or returns the `⊥` recovery; otherwise the
/// truncated value converts exactly. The bounds are exact powers of two.
pub(in crate::expr) fn generate_checked_float_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_width: radix_types::NumericWidth,
    rounding: Option<Rounding>,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lo, hi) = target_width
        .float_truncation_bounds()
        .ok_or_else(|| CodegenError {
            message: "float conversio target is not an integer width".to_owned(),
            args: Vec::new(),
        })?;
    let go_ty = types::type_to_go(codegen, target)?;
    exit.write_open(&go_ty, writer);
    writer.write(&format!(
        " v := {}(float64(",
        rounding.map_or("math.Trunc", Rounding::go_fn)
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ")); if math.IsNaN(v) || math.IsInf(v, 0) || v < {lo}.0 || v >= {hi}.0 {{ "
    ));
    exit.write_failure(
        codegen,
        target,
        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
        writer,
    )?;
    writer.write(" }; return ");
    writer.write(&go_ty);
    writer.write("(v)");
    exit.write_close(writer);
    Ok(())
}

/// Reconstruct structural record/genus conversions without sharing bounded fields.
fn try_record_genus_copy(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let source_kind = normalize_receiver_type(codegen.types.get(source_ty), codegen.types);
    let target_kind = normalize_receiver_type(codegen.types.get(target), codegen.types);
    let (fields, def, to_genus) = match (source_kind, target_kind) {
        (Type::Record(fields), Type::Struct(def)) if codegen.is_struct_def(*def) => {
            (fields, *def, true)
        }
        (Type::Struct(def), Type::Record(fields)) if codegen.is_struct_def(*def) => {
            (fields, *def, false)
        }
        _ => return Ok(false),
    };
    let names = codegen
        .struct_fields(def)
        .ok_or_else(go_from_inherited_unsupported)?;
    if names.len() != fields.len()
        || names.iter().any(|name| {
            codegen.struct_field_is_sponte(def, *name)
                || !fields.contains_key(name)
                || codegen
                    .struct_field_type(def, *name)
                    .is_none_or(|ty| !codegen.types.equals(ty, fields[name]))
        })
    {
        return Err(go_from_inherited_unsupported());
    }
    let mut ordered = fields.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|(name, _)| codegen.resolve_symbol(**name));
    let target_go = types::type_to_go(codegen, target)?;
    writer.write(&format!("func() {target_go} {{ src := "));
    generate_expr(codegen, source, writer)?;
    writer.write("; _ = src; return ");
    if to_genus {
        writer.write("&");
    }
    writer.write(target_go.strip_prefix('*').unwrap_or(&target_go));
    writer.write("{ ");
    for (name, ty) in ordered {
        let field = crate::decl::capitalize(codegen.resolve_symbol(*name));
        let access = format!("src.{field}");
        let (marker, bare) = codegen.types.peel_access_marker(*ty);
        let value = if marker.is_none() && codegen.types.is_explicit_value_through_option(bare) {
            crate::copy_value::copy_expr(codegen, bare, &access)?.unwrap_or(access)
        } else {
            access
        };
        writer.write(&format!("{field}: {value}, "));
    }
    if !to_genus {
        // The record inherits the genus's declaration order as display metadata.
        let ordo = types::record_field_order(codegen, fields, names.iter().copied());
        if !ordo.is_empty() {
            writer.write(&format!("{}: \"{ordo}\", ", types::RECORD_ORDER_FIELD));
        }
    }
    writer.write("} }()");
    Ok(true)
}
