// TypeScript conversion emission from typed HIR to runtime carrier expressions.

use radix_codegen_shared::runtime_api::{TUPLE_MAP, VALOR_BOX, VALOR_PAYLOAD};

use radix_codegen_shared::hints::{self, EndianHint};

// ── conversion emission ────────────────────────────────────────────────────

/// Emit `source ↦ target` for the TypeScript conversion surface.
///
/// `↦ trapping<W>` is the conversion to the bare float of the cell's width,
/// checked once on its result (N7e D1, D3): a NaN or infinite result takes the
/// authored `⊥` recovery, else throws `number overflow`. Inline, no helper.
fn write_conversion_expr(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(coercion) = ignotum_array_element_coercion(codegen, source, target) {
        let HirConversionTarget::Type(target_ty) = target;
        let _arm_frame = conversio_arm_begin(source.ty, Some(*target_ty));
        writer.write("Array.from(");
        generate_expr(codegen, source, writer)?;
        writer.write(" as any[], (v) => ");
        writer.write(coercion);
        writer.write("(v))");
        return Ok(());
    }
    let HirConversionTarget::Type(target_ty) = target;
    if let Some(cell) = ranged_float::cell(codegen, *target_ty) {
        return ranged_float::write_conversion(
            codegen, cell, source, target, params, recovery, writer,
        );
    }
    if let Some(width) = exact::saturating_float_cell(codegen, *target_ty) {
        writer.write(&format!(
            "((__s: number): number => {{ const __r = {}; return Number.isNaN(__r) ? ",
            exact::saturating_float_rounded(codegen, width)
        ));
        if let Some(rec) = recovery {
            generate_expr(codegen, rec, writer)?;
        } else {
            let message = exact::js_string(&format!(
                "NaN does not fit in `saturating<{}>`",
                width.rust_type()
            ));
            writer.write(&format!(
                "(() => {{ throw __faberRaise({message},70,false); }})()"
            ));
        }
        writer.write(&format!(
            " : {}; }})(",
            exact::saturating_float_clamp(width)
        ));
        write_conversion_routes(codegen, source, target, params, recovery, writer)?;
        writer.write(")");
        return Ok(());
    }
    let cell_width = exact::trapping_float_cell(codegen, *target_ty);
    let Some(width) = cell_width else {
        return write_conversion_routes(codegen, source, target, params, recovery, writer);
    };
    writer.write(&format!(
        "((__s: number): number => {{ const __r = {}; return {} ? ",
        exact::float_cell_rounded(width),
        exact::float_cell_fault(width)
    ));
    if let Some(rec) = recovery {
        generate_expr(codegen, rec, writer)?;
    } else {
        writer.write("(() => { throw __faberRaise(\"integer overflow\",70,false); })()");
    }
    writer.write(" : __s; })(");
    write_conversion_routes(codegen, source, target, params, recovery, writer)?;
    writer.write(")");
    Ok(())
}

/// The explicit trust transfer from a target-import `ignotum` to a native
/// TypeScript array coerces each element only for a bare scalar-cell element
/// type. A sized numeric element carries a width constraint this `Number`
/// coercion cannot enforce, so those families stay fail-closed.
fn ignotum_array_element_coercion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &HirConversionTarget,
) -> Option<&'static str> {
    let HirConversionTarget::Type(target_ty) = target;
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    if !matches!(source_ty, Some(Type::Primitive(Primitive::Unknown))) {
        return None;
    }
    let Type::Array(element) = normalize_receiver_type(codegen.types.get(*target_ty), codegen)
    else {
        return None;
    };
    match normalize_receiver_type(codegen.types.get(*element), codegen) {
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        ) => Some("Number"),
        Type::Primitive(Primitive::String) => Some("String"),
        Type::Primitive(Primitive::Bool) => Some("Boolean"),
        _ => None,
    }
}

/// The conversion routes of `↦`, by target; a float cell reads as its bare
/// float here.
///
/// The emit-arm probe records which arm handled the conversion for the
/// coverage matrix; it is inert outside the measurement path.
fn write_conversion_routes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &HirConversionTarget,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirConversionTarget::Type(target_id) = target;
    let _arm_frame = conversio_arm_begin(source.ty, Some(*target_id));
    // N7e: a float cell converts as the bare float of its width.
    let target_resolved = normalize_float_cell(codegen.types.get(*target_id), codegen);
    if write_record_genus_conversion(codegen, source, *target_id, target_resolved, writer)? {
        return Ok(());
    }
    // A width-changing `list<bN>` decode or encode goes through the byte
    // stream (need 6a13d711): the 16- and 32-bit rows read and write it here,
    // and every other width pair is refused by name.
    if pages::try_generate_conversion(codegen, source, target_resolved, params, recovery, writer)? {
        return Ok(());
    }
    let endian = endian_hint(codegen, params);
    if endian.is_some() && !bits_list::handles_width_change(codegen, source.ty, *target_id) {
        radix_codegen_shared::reject_list_width_decode(
            codegen.types,
            source.ty,
            *target_id,
            true,
            "ts",
        )?;
    }
    if bits_list::try_generate(
        codegen,
        source,
        *target_id,
        bits_list::little_endian(endian),
        recovery,
        writer,
    )? {
        return Ok(());
    }
    if write_guarded_conversion_routes(
        codegen,
        source,
        target_resolved,
        *target_id,
        params,
        recovery,
        writer,
    )? {
        return Ok(());
    }
    write_conversion_target_match(
        codegen,
        source,
        target_resolved,
        *target_id,
        params,
        recovery,
        writer,
    )
}

/// Record/genus conversions construct a new carrier and copy explicit fields.
fn write_record_genus_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_id: TypeId,
    target: &Type,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let source_ty = normalize_receiver_type(codegen.types.get(source_ty), codegen);
    let target = normalize_receiver_type(target, codegen);
    let fields: Vec<(Symbol, TypeId)> = match (source_ty, target) {
        (Type::Record(_), Type::Struct(def)) => codegen
            .struct_fields(*def)
            .iter()
            .map(|field| (field.name, field.ty))
            .collect(),
        (Type::Struct(_), Type::Record(fields)) => {
            let mut fields: Vec<_> = fields.iter().map(|(name, ty)| (*name, *ty)).collect();
            fields.sort_by_key(|(name, _)| codegen.resolve_symbol(*name));
            fields
        }
        _ => return Ok(false),
    };
    writer.write("((__source: any) => ");
    let creo = if let Type::Struct(def) = target {
        write_creo_hook_open(codegen, *def, writer)
    } else {
        false
    };
    if matches!(target, Type::Struct(_)) {
        writer.write("Object.assign(new ");
        writer.write(&types::type_to_ts(codegen, target_id)?);
        writer.write("(), ");
    }
    writer.write("{ ");
    for (index, (name, ty)) in fields.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        let name = codegen.resolve_symbol(*name);
        writer.write(name);
        writer.write(": ");
        let (marker, bare) = codegen.types.peel_access_marker(*ty);
        let copy = marker.is_none() && codegen.types.is_explicit_value(bare);
        if copy {
            writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
            writer.write("(");
        }
        writer.write("__source.");
        writer.write(name);
        if copy {
            writer.write(")");
        }
    }
    writer.write(" }");
    if matches!(target, Type::Struct(_)) {
        writer.write(")");
    }
    write_creo_hook_close(creo, writer);
    writer.write(")(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(true)
}

/// Run the guarded conversion routes in order: each matches a source shape or
/// numeric pair and, when it fires, emits the conversion. Returns `true` when
/// one route handled the conversion, `false` to fall through to the
/// resolved-target match.
fn write_guarded_conversion_routes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_resolved: &Type,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if pages::try_generate_conversion(codegen, source, target_resolved, params, recovery, writer)? {
        return Ok(true);
    }
    // A fixed-capacity buffer target checks its capacity where the value is stored.
    if bounded::try_generate(
        codegen,
        source,
        target_resolved,
        params,
        endian_hint(codegen, params),
        recovery,
        writer,
    )? {
        return Ok(true);
    }
    // Raw bits: `bN ↔ uN | iN | float` read the same bits as the other type.
    if bits::try_generate_conversion(codegen, source, target_resolved, writer)? {
        return Ok(true);
    }
    // `octeti ↦ tensor<E, [shape]> via le|be`: a bulk typed reinterpretation of
    // the bytes (the list arm below would mis-read them as a list).
    if let Type::Tensor(elem, shape) = target_resolved
        && is_bytes_carrier_expr(source, codegen)
    {
        write_bytes_tensor_conversion(codegen, source, *elem, *shape, params, recovery, writer)?;
        return Ok(true);
    }
    // `tensor<E, [shape]> ↦ list<b8> [via le|be]`: row-major byte encoding of
    // every element in the named byte order (or without a clause for 8-bit).
    if matches!(target_resolved, Type::Primitive(Primitive::Bytes))
        && let Some(Type::Tensor(elem, _)) = source
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        write_tensor_bytes_conversion(codegen, source, *elem, params, writer)?;
        return Ok(true);
    }
    if is_sermo_expr(source, codegen) {
        write_sermo_conversion(
            codegen,
            source,
            target_id,
            target_resolved,
            recovery,
            writer,
        )?;
        return Ok(true);
    }
    if write_ordered_numeric_conversion_routes(
        codegen,
        source,
        target_resolved,
        target_id,
        params,
        recovery,
        writer,
    )? {
        return Ok(true);
    }
    write_policy_integer_conversion_routes(
        codegen,
        source,
        target_resolved,
        target_id,
        params,
        recovery,
        writer,
    )
}

/// The wrapping/saturating policy, checked-integer pair, float-to-integer, and
/// `littera` conversion routes. Returns `true` when one route handled the
/// conversion.
fn write_policy_integer_conversion_routes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_resolved: &Type,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // Ruling 24: `↦ wrapping<W>` reduces and `↦ saturating<W>` clamps, from an
    // integer of any family or a decimal; it never fails.
    if exact::policy_conversion_applies(codegen, source, target_id) {
        let rounding = rounding_hint(codegen, params);
        exact::generate_policy_conversion(codegen, source, target_id, rounding, writer)?;
        return Ok(true);
    }
    // A trapping ranged cell checks the cell's own ends, not the width's:
    // `↦ trapping<u8, 0 ‥ 100>` refuses 300 where the width check would pass.
    if let Some((radix_types::IntPolicy::Trapping, width, lo, hi)) =
        codegen.types.ranged_int_parts(target_id)
    {
        let rounding = rounding_hint(codegen, params);
        write_ranged_trapping_conversion(
            codegen, source, width, lo, hi, rounding, recovery, writer,
        )?;
        return Ok(true);
    }
    if let Some((source_width, target_width)) = source.ty.and_then(|source_ty| {
        radix_types::numeric_width::saturating_integer_conversio(
            codegen.types,
            source_ty,
            target_id,
        )
    }) {
        // D11.1: into or out of `saturatus<W>` range-checks (never clamps).
        if !NumericWidth::is_checked_integer_conversio(source_width, target_width) {
            write_conversion_source(codegen, source, writer)?;
            return Ok(true);
        }
        write_checked_integer_conversio(
            codegen,
            source,
            source_width,
            target_width,
            recovery,
            writer,
        )?;
        return Ok(true);
    }
    if let Some((source_width, target_width)) = source
        .ty
        .and_then(|source_ty| checked_integer_conversio(codegen.types, source_ty, target_id))
    {
        write_checked_integer_conversio(
            codegen,
            source,
            source_width,
            target_width,
            recovery,
            writer,
        )?;
        return Ok(true);
    }
    // D1.11 / D11.8: `float ↦ int<W>` truncates toward zero and fails on NaN,
    // ±Inf, or a truncation outside `W` (`Math.trunc` alone leaves 300 in a u8).
    if let Some(target_width) = source.ty.and_then(|source_ty| {
        let source_ty = bare_float_id(codegen, source_ty);
        radix_types::numeric_width::float_integer_conversio(codegen.types, source_ty, target_id)
    }) {
        let rounding = rounding_hint(codegen, params);
        write_checked_float_conversion(codegen, source, target_width, rounding, recovery, writer)?;
        return Ok(true);
    }
    // D10.6: `littera` text rows and the `Code` hint.
    crate::littera_conversion::try_write_littera_conversion(
        codegen,
        source,
        target_resolved,
        params,
        recovery,
        writer,
    )
}

/// The inf, endian-byte, and decimal conversion routes. Returns `true` when one
/// route handled the conversion.
fn write_ordered_numeric_conversion_routes(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_resolved: &Type,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // inf-delivery ruling 40: every row with the unbounded integer on either
    // side (`bigint`).
    if inf::try_write_inf_conversion(codegen, source, target_id, params, recovery, writer)? {
        return Ok(true);
    }
    // WHY: `octeti ↦ W via be|le` is a fixed-width endian
    // unpack. be/le stay hex-slot hints; they must not become parseInt radices
    // or Number() text fallback. Unsupported widths fail closed. Same-width
    // 8-bit list targets (`list<b8|u8|i8>`) accept `via le|be` as a no-op and
    // fall through to the list/bytes conversion arms.
    if is_bytes_expr(source, codegen)
        && endian_hint(codegen, params).is_some()
        && !is_byte_list_target(target_resolved, codegen)
    {
        write_bytes_endian_conversion(codegen, source, target_id, params, recovery, writer)?;
        return Ok(true);
    }
    // decimal-widths D5: decimal-target conversion rows (d↔i, d↔float,
    // text→d) rescale the carrier per the width's scale.
    if let Some(target_width) = decimal_target_width(target_resolved) {
        write_decimal_conversion(codegen, source, target_id, target_width, recovery, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// Whether `ty` is the scalar `f32` (an `f32` cell rounds every stored value).
fn is_f32_type(ty: &Type) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
}

/// Inline single-rounding integer-to-`f32` conversion for the split integer
/// carrier: a `number` rounds with `Math.fround`; a `bigint` wider than the
/// exact `f64` range is rounded to 24 significant bits (ties to even) before
/// it becomes a `number`, so no intermediate `f64` rounding occurs.
const INT_TO_F32_HELPER: &str = "((__n: number | bigint): number => { if (typeof __n === \"number\") { return Math.fround(__n); } const __neg = __n < 0n; const __a = __neg ? -__n : __n; const __bits = __a.toString(2).length; if (__bits <= 53) { return Math.fround(Number(__n)); } const __sh = BigInt(__bits - 24); let __q = __a >> __sh; const __rem = __a - (__q << __sh); const __half = 1n << (__sh - 1n); if (__rem > __half || (__rem === __half && (__q & 1n) === 1n)) { __q += 1n; } const __r = Number(__q << __sh); return __neg ? -__r : __r; })";

/// Whether `source` is carried as the split `number | bigint` integer.
fn source_is_dynamic_integer(codegen: &TsCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        crate::types::is_dynamic_integer_type(normalize_receiver_type(
            codegen.types.get(ty),
            codegen,
        ))
    })
}

/// Emit the conversion expression for the resolved target carrier.
///
/// The emit-arm probe records which arm handled the conversion for the
/// coverage matrix; it is inert outside the measurement path.
fn write_conversion_target_match(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_resolved: &Type,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match target_resolved {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _) => {
            write_number_conversion(codegen, source, target_resolved, params, recovery, writer)?;
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            if let Type::SizedNumeric(
                Primitive::Float,
                width @ (NumericWidth::F16 | NumericWidth::BF16),
            ) = target_resolved
            {
                let source_ty = source
                    .ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
                let already_rounded = matches!(
                    source_ty,
                    Some(Type::SizedNumeric(Primitive::Float, source_width))
                        if source_width == width
                );
                // Raw-bit conversions already decode the exact half representation;
                // recoding them would canonicalize payloads and is not a value cast.
                let raw_bits = matches!(source_ty, Some(Type::Bits(_)));
                if !already_rounded && !raw_bits {
                    let bigint_integer = source_is_dynamic_integer(codegen, source)
                        || matches!(
                            source_ty,
                            Some(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf))
                        );
                    let (decode, encode) = match (*width, bigint_integer) {
                        (NumericWidth::F16, true) => (
                            &radix_codegen_shared::runtime_api::FLOAT_F16_BITS_TO_F32,
                            &radix_codegen_shared::runtime_api::FLOAT_INT_TO_F16_BITS,
                        ),
                        (NumericWidth::F16, false) => (
                            &radix_codegen_shared::runtime_api::FLOAT_F16_BITS_TO_F32,
                            &radix_codegen_shared::runtime_api::FLOAT_F64_TO_F16_BITS,
                        ),
                        (_, true) => (
                            &radix_codegen_shared::runtime_api::FLOAT_BF16_BITS_TO_F32,
                            &radix_codegen_shared::runtime_api::FLOAT_INT_TO_BF16_BITS,
                        ),
                        (_, false) => (
                            &radix_codegen_shared::runtime_api::FLOAT_BF16_BITS_TO_F32,
                            &radix_codegen_shared::runtime_api::FLOAT_F64_TO_BF16_BITS,
                        ),
                    };
                    writer.write(&codegen.runtime_helper(decode));
                    writer.write("(");
                    writer.write(&codegen.runtime_helper(encode));
                    writer.write("(");
                    if bigint_integer {
                        generate_expr(codegen, source, writer)?;
                    } else {
                        write_float_conversion(codegen, source, recovery, writer)?;
                    }
                    writer.write("))");
                    return Ok(());
                }
            }
            // An `f32` cell holds the value rounded to single precision; an
            // `f32` source is already there.
            let single = is_f32_type(target_resolved) && !is_f32_expr(source, codegen);
            // WHY: a 64-bit integer carrier (`number | bigint`) converted to
            // `f32` rounds once; `Math.fround(Number(n))` would round to f64
            // first and then to f32, which lands the other way near a midpoint.
            if single && source_is_dynamic_integer(codegen, source) {
                writer.write(INT_TO_F32_HELPER);
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                return Ok(());
            }
            if single {
                writer.write("Math.fround(");
            }
            write_float_conversion(codegen, source, recovery, writer)?;
            if single {
                writer.write(")");
            }
        }
        Type::Primitive(Primitive::String) => {
            write_text_conversion(codegen, source, recovery, writer)?;
        }
        Type::Primitive(Primitive::Ascii) => {
            write_ascii_conversion(codegen, source, recovery, writer)?;
        }
        Type::Primitive(Primitive::Bytes) => {
            write_bytes_conversion(codegen, source, writer)?;
        }
        Type::Primitive(Primitive::Bool) => {
            write_bivalens_conversion(codegen, source, recovery, writer)?;
        }
        Type::Primitive(Primitive::Regex) => {
            // RD-1: failable. `Regex.from` validates and compiles; a pattern
            // the dialect rejects throws a `RegexError` that the enclosing
            // protected region turns into the `⇥ textus` failure.
            writer.write(&types::runtime_helper(&REGEX_REGEX)?);
            writer.write(".from(");
            write_regex_conversion_source(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            write_instans_conversion(codegen, source, target_resolved, recovery, writer)?;
        }
        Type::Primitive(Primitive::Value) => {
            write_value_conversion(codegen, source, writer)?;
        }
        // `json` targets that carry a genus value serialize field-by-field
        // (wire keys + instans-as-text); other `json` targets keep the
        // historical `as` assertion.
        Type::Primitive(Primitive::Json) => {
            if let Some(struct_def) = source_struct_def(source, codegen) {
                write_struct_to_json(codegen, source, struct_def, writer)?;
            } else {
                write_conversion_type_assertion(codegen, source, target_id, writer)?;
            }
        }
        Type::Struct(struct_def) => {
            // `valor`/`json`-root sources extract into the genus field-by-field;
            // other struct targets keep the historical TS type-assertion fallback.
            if source_is_json_value_root(source, codegen) {
                write_struct_extraction(codegen, source, target_id, *struct_def, recovery, writer)?;
            } else {
                write_conversion_type_assertion(codegen, source, target_id, writer)?;
            }
        }
        Type::Tensor(elem, shape) => {
            write_tensor_target_conversion(codegen, source, *elem, *shape, recovery, writer)?;
        }
        Type::Matrix(elem, shape) => {
            write_matrix_conversion(codegen, source, *elem, *shape, recovery, writer)?;
        }
        Type::Sparse(elem, _) => {
            write_sparsa_conversion(codegen, source, *elem, writer)?;
        }
        Type::Vector(elem, width) => {
            write_vector_conversion(codegen, source, *elem, *width, writer)?;
        }
        Type::Array(elem) | Type::Queue(elem) | Type::Stack(elem) => {
            write_array_conversion(
                codegen,
                source,
                *elem,
                recovery,
                "value to list conversion failed",
                writer,
            )?;
        }
        Type::Set(elem) => write_set_conversion(codegen, source, *elem, writer)?,
        Type::Map(key, value) => {
            write_map_conversion(codegen, source, *key, *value, recovery, writer)?;
        }
        Type::Cursor(_) => write_cursor_conversion(codegen, source, writer)?,
        Type::ModularWord(width) => {
            write_modular_carrier(codegen, source, *width, writer)?;
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            write_bounded_list_conversion(codegen, source, *element, *capacity, recovery, writer)?;
        }
        _ if codegen.types.nullable_inner(target_id).is_some() => {
            conversio_arm_mark_fallback();
            writer.write("(((v: any) => v == null ? null : v)(");
            generate_expr(codegen, source, writer)?;
            writer.write(") as ");
            writer.write(&types::type_to_ts(codegen, target_id)?);
            writer.write(")");
        }
        _ => {
            // Unspecialized fallback: TS type assertion. The emit-arm probe
            // records this as the ◐ tier.
            write_conversion_type_assertion(codegen, source, target_id, writer)?;
        }
    }
    Ok(())
}

/// The unspecialized conversion fallback: the source as a TypeScript type
/// assertion, marked as the ◐ emit-arm tier.
fn write_conversion_type_assertion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_id: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    conversio_arm_mark_fallback();
    generate_expr(codegen, source, writer)?;
    writer.write(" as ");
    writer.write(&types::type_to_ts(codegen, target_id)?);
    Ok(())
}

/// `source ↦ list<T, size N>`: the source is copied to a fresh array through the
/// ordinary list conversion routes, and its length is checked once — an
/// over-long source takes the `⊥` recovery, or throws, so a length-3 list
/// never reaches a capacity-2 slot as a bare `as` assertion.
fn write_bounded_list_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    capacity: radix_types::IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let capacity = match codegen.types.get_index(capacity) {
        IndexExpr::Literal(value) => *value,
        _ => {
            return Err(CodegenError::not_yet(
                "TypeScript bounded list conversio requires a literal capacity".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_bounded_list_capacity_unsupported",
                )],
            ));
        }
    };
    let elem_ts = types::type_to_ts(codegen, elem)?;
    writer.write("((__v: Array<");
    writer.write(&elem_ts);
    writer.write(">): Array<");
    writer.write(&elem_ts);
    writer.write("> => __v.length > ");
    writer.write(&capacity.to_string());
    writer.write(" ? ");
    if let Some(rec) = recovery {
        generate_expr(codegen, rec, writer)?;
    } else {
        writer.write("(() => { throw __faberRaise(\"list to bounded list conversion failed\",65,false); })()");
    }
    writer.write(" : __v)(");
    write_array_conversion(
        codegen,
        source,
        elem,
        recovery,
        "list to bounded list conversion failed",
        writer,
    )?;
    writer.write(")");
    Ok(())
}

/// `source ↦ bivalens`: a `textus` or `ascii` source parses exactly the code
/// locale's true/false words (operator ruling 2026-10-15). The source is
/// evaluated once; any other word takes the `⊥` default or throws
/// `text to bool conversion failed`. Every other source keeps the
/// JavaScript truthiness conversion.
fn write_bivalens_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let text = matches!(
        source_ty,
        Some(Type::Primitive(Primitive::String | Primitive::Ascii))
    );
    if !text {
        writer.write("Boolean(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    // TypeScript carries both text and ascii as `string`, so the parse reads
    // the source value directly, with the locale's own words spelled as
    // JavaScript string literals.
    let tokens = codegen.display_tokens();
    let true_word = crate::text_literal::ts_string_literal(&tokens.true_);
    let false_word = crate::text_literal::ts_string_literal(&tokens.false_);
    writer.write(&format!(
        "((__t: string): boolean => {{ if (__t === {true_word}) {{ return true; }} \
         if (__t === {false_word}) {{ return false; }} "
    ));
    write_conversion_failure(codegen, recovery, "text to bool conversion failed", writer)?;
    writer.write(" })(");
    write_conversion_source(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `source ↦ text`: an instans renders through `.text()`, an bytes carrier
/// through its byte decoder, a decimal in its shortest form, and anything else
/// through `String(...)`.
fn write_text_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_instans_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".text()");
    } else if is_bytes_expr(source, codegen) {
        write_bytes_to_text_conversion(codegen, source, recovery, writer)?;
    } else if decimal_expr_width(source, codegen).is_some() {
        // D2.6: a decimal renders in its shortest form.
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_FMT)));
        write_dec(codegen, source, writer)?;
        writer.write(")");
    } else {
        writer.write("String(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// `source ↦ tensor<E, [shape]>`: a sparsa densifies, an intervallum is rebuilt
/// from its array through the element conversion, and any other source takes
/// the element-wise tensor conversion.
fn write_tensor_target_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: radix_types::TypeId,
    shape: radix_types::IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_sparsa_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".densata()");
    } else if is_intervallum_expr(source, codegen) {
        writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
        writer.write(".fromArray<");
        writer.write(&types::type_to_ts(codegen, elem)?);
        writer.write(">(");
        generate_expr(codegen, source, writer)?;
        writer.write(".toArray(), ");
        write_shape_literal(shape, codegen, writer)?;
        writer.write(", (value) => ");
        write_tensor_element_conversion("value", elem, codegen, writer)?;
        if let Some(fallback) = recovery {
            writer.write(", ");
            generate_expr(codegen, fallback, writer)?;
        }
        writer.write(")");
    } else {
        write_tensor_conversion(codegen, source, elem, shape, recovery, writer)?;
    }
    Ok(())
}

/// Emit the `source ↦ target_ty` conversion expression for `↤` assignment.
///
/// The right side of conversion-directed assignment is the exact existing `↦`
/// conversion route, so this reuses the `Conversio` emission path (helpers,
/// recovery handling, and the emit-arm measurement probe) via a synthetic
/// node — never a TS cast of the raw source and never a constructor syntax.
pub(crate) fn write_conversion_assign_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let synthetic = HirExpression {
        id: expr.id,
        kind: HirExpressionKind::Conversion {
            route: None,
            source: Box::new(source.clone()),
            target: HirConversionTarget::Type(target_ty),
            params: match &expr.kind {
                HirExpressionKind::ConversionAssign { params, .. } => params.clone(),
                _ => Vec::new(),
            },
            recovery: recovery.cloned().map(Box::new),
            implicit: None,
        },
        ty: expr.ty,
        span: expr.span,
    };
    generate_expr(codegen, &synthetic, writer)
}

/// `ty` with a float cell (through aliases) read as the bare float of its
/// width, and an aliased bounded list peeled to its bounded-array rows;
/// every other type is returned as is.
fn normalize_float_cell<'a>(ty: &'a Type, codegen: &TsCodegen<'a>) -> &'a Type {
    let mut peeled = ty;
    while let Type::Alias(_, inner) = peeled {
        peeled = codegen.types.get(*inner);
    }
    // `lista<b8>` is the byte list the retired `octeti` word named (need
    // 6a13d711): it takes the byte conversion rows.
    let byte_list = matches!(
        peeled,
        Type::Array(element)
            if matches!(codegen.types.get(*element), Type::Bits(radix_types::BitsWidth::B8))
    );
    if byte_list || matches!(peeled, Type::PolicyFloat(_, _) | Type::RangedFloat { .. }) {
        normalize_receiver_type(peeled, codegen)
    } else if matches!(peeled, Type::BoundedArray { .. }) {
        peeled
    } else {
        ty
    }
}

/// The type id the shared float-to-integer rule reads: a float cell is its
/// bare float (the rule only knows the bare floats).
fn bare_float_id(codegen: &TsCodegen<'_>, ty: TypeId) -> TypeId {
    let mut peeled = ty;
    while let Type::Alias(_, inner) = codegen.types.get(peeled) {
        peeled = *inner;
    }
    match codegen.types.get(peeled) {
        Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => {
            codegen.types.primitive(Primitive::Float)
        }
        _ => ty,
    }
}

fn write_sermo_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    target_resolved: &Type,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(target_resolved, codegen) {
        Type::Primitive(Primitive::Void) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".drain()");
        }
        Type::Primitive(Primitive::Value) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeValor(");
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeTextus(");
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(")");
        }
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            let integer_range = match exact::peel(target_resolved, codegen.types) {
                Type::Primitive(Primitive::Int | Primitive::Signed) => {
                    NumericWidth::I64.integer_range()
                }
                Type::Primitive(Primitive::Unsigned) => NumericWidth::U64.integer_range(),
                Type::SizedNumeric(Primitive::Int, width)
                    if width.int_bit_width().is_some_and(|bits| bits <= 64) =>
                {
                    width.integer_range()
                }
                ty if types::is_dynamic_integer_type(ty) => NumericWidth::I64.integer_range(),
                _ => None,
            };
            // Bounds inside the safe-integer range guarantee a number on both
            // the checked and well-typed fallback paths. The runtime signature
            // includes bigint for i64/u64, so narrow destinations keep an
            // explicit number carrier in the emitted TypeScript.
            let narrow = integer_range.is_some_and(|(lo, hi)| {
                lo >= -9_007_199_254_740_991 && hi <= 9_007_199_254_740_991
            });
            if narrow {
                writer.write("Number(");
            }
            generate_expr(codegen, source, writer)?;
            if let Some((lo, hi)) = integer_range {
                writer.write(&format!(".materializeInteger({lo}n, {hi}n"));
                if recovery.is_some() {
                    writer.write(", ");
                }
            } else {
                writer.write(".materializeNumber(");
            }
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(if narrow { "))" } else { ")" });
        }
        Type::Primitive(Primitive::Bool) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeBoolean(");
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Bytes) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeOcteti(");
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(")");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeInstans(");
            writer.write("(value) => instans.Instans.parse(value, ");
            writer.write(instans_precision_ts(target_resolved));
            writer.write(", undefined, typeof value === \"string\" ? \"text to instant conversion failed\" : \"value to instant conversion failed\")");
            if let Some(fallback) = recovery {
                writer.write(", ");
                generate_expr(codegen, fallback, writer)?;
            }
            writer.write(")");
        }
        Type::Array(elem) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeList<");
            writer.write(&types::type_to_ts(codegen, *elem)?);
            writer.write(">((value) => ");
            write_tensor_element_conversion("value", *elem, codegen, writer)?;
            if let Some(fallback) = recovery {
                writer.write(", ");
                generate_expr(codegen, fallback, writer)?;
            }
            writer.write(")");
        }
        // A generic `call 'route' ↦ T`: the target is chosen by the caller's
        // type argument, so the frame payload crosses as the value carrier.
        Type::Param(_) => {
            generate_expr(codegen, source, writer)?;
            writer.write(".materializeValor<");
            writer.write(&types::type_to_ts(codegen, target)?);
            writer.write(">(");
            write_recovery_arg(codegen, recovery, writer)?;
            writer.write(")");
        }
        _ => {
            return Err(CodegenError {
                message: format!(
                    "cannot emit TS for sermo materialization target {}",
                    types::type_to_ts(codegen, target)?
                ),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

fn write_recovery_arg(
    codegen: &TsCodegen<'_>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        generate_expr(codegen, fallback, writer)?;
    }
    Ok(())
}

/// D1.11: an integer `↦` whose target range does not hold every source value
/// is magnitude-checked — out of range throws, or yields the `⇥` recovery —
/// never the identity relabel that left 300 in a `number<u8>` slot. The
/// source is bound once; the recovery is evaluated only on failure.
fn bigint_word_conversion_source_width(
    source: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<NumericWidth> {
    if let Some(width) = modular_expr_width(source, codegen) {
        return Some(width);
    }
    if let HirExpressionKind::Binary(HirBinOp::Div | HirBinOp::Mod, lhs, rhs) = &source.kind {
        return modular_expr_width(lhs, codegen).or_else(|| modular_expr_width(rhs, codegen));
    }
    None
}

fn write_checked_integer_conversio(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    source_width: NumericWidth,
    target_width: NumericWidth,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if bigint_word_conversion_source_width(source, codegen)
        .is_some_and(crate::types::is_bigint_word)
    {
        let (lo, hi) = target_width.integer_range().ok_or_else(|| CodegenError {
            message: "checked integer conversion target has no integer bounds".to_owned(),
            args: Vec::new(),
        })?;
        let wide_target = types::is_bigint_word(target_width);
        let carrier = if wide_target {
            "number | bigint"
        } else {
            "number"
        };
        writer.write(&format!(
            "((__v: number | bigint): {carrier} => (__v < {lo}n || __v > {hi}n) ? "
        ));
        if let Some(rec) = recovery {
            generate_expr(codegen, rec, writer)?;
        } else {
            write_checked_integer_conversion_failure(writer);
        }
        writer.write(if wide_target {
            " : __v)("
        } else {
            " : Number(__v))("
        });
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }
    // Widened arithmetic may have no i128-representable source bounds.
    // In that case both target bounds must be checked at the store.
    let (lower, upper) = match NumericWidth::checked_integer_guards(source_width, target_width) {
        (None, None) => {
            let (lo, hi) = target_width.integer_range().ok_or_else(|| CodegenError {
                message: "checked integer conversion target has no integer bounds".to_owned(),
                args: Vec::new(),
            })?;
            (Some(lo), Some(hi))
        }
        bounds => bounds,
    };
    let bound = |value: i128| {
        if value.unsigned_abs() > u128::from(exact::MAX_SAFE.unsigned_abs()) {
            format!("{value}n")
        } else {
            value.to_string()
        }
    };
    let guards: Vec<String> = lower
        .map(|lo| format!("__v < {}", bound(lo)))
        .into_iter()
        .chain(upper.map(|hi| format!("__v > {}", bound(hi))))
        .collect();
    let wide_target = types::is_bigint_word(target_width);
    writer.write(if wide_target {
        "((__v: number | bigint): number | bigint => ("
    } else {
        "((__v: number | bigint): number => ("
    });
    writer.write(&guards.join(" || "));
    writer.write(") ? ");
    if let Some(rec) = recovery {
        generate_expr(codegen, rec, writer)?;
    } else {
        write_checked_integer_conversion_failure(writer);
    }
    writer.write(if wide_target {
        " : __v)("
    } else {
        " : Number(__v))("
    });
    write_conversion_source(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `source ↦ trapping<W, lo ‥ hi>`: the exact value must land inside the
/// cell's ends (intersected with the width); outside takes the `⊥` recovery
/// or the conversion failure, never the bare width relabel. A real source
/// rounds to its integer image first (`via` hint, trunc default): a decimal
/// rides the scaled stored carrier and a float keeps its fraction, so neither
/// compares against the ends itself.
fn write_ranged_trapping_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    width: NumericWidth,
    lo: i128,
    hi: i128,
    rounding: Option<Rounding>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (wlo, whi) = width.integer_range().unwrap_or((0, 0));
    let (lo, hi) = (lo.max(wlo), hi.min(whi));
    let wide = types::is_bigint_word(width);
    let suffix = if wide { "n" } else { "" };
    let carrier = if wide { "number | bigint" } else { "number" };
    let name = format!("trapping<{}, {}‥{}>", width.faber_marker(), lo, hi + 1);
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let float_source = source_ty.is_some_and(|ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    });
    let finite_check = if float_source {
        "!Number.isFinite(__v as number) || "
    } else {
        ""
    };
    writer.write(&format!(
        "((__v: number | bigint): {carrier} => ({finite_check}__v < {lo}{suffix} || __v > {hi}{suffix}) ? "
    ));
    if let Some(rec) = recovery {
        generate_expr(codegen, rec, writer)?;
    } else {
        let message = format!("integer conversion value is outside `{name}` range");
        writer.write(&format!(
            "(() => {{ throw Object.assign(__faberRaise({message:?},65,false),{{__faberConversion:true}}); }})()"
        ));
    }
    writer.write(if wide {
        " : (typeof __v === \"number\" ? (Number.isSafeInteger(__v) ? __v : BigInt(__v)) : (__v < -9007199254740991n || __v > 9007199254740991n ? __v : Number(__v))))("
    } else {
        " : Number(__v))("
    });
    if source_ty
        .is_some_and(|ty| matches!(ty, Type::SizedNumeric(Primitive::Int, w) if w.is_decimal()))
    {
        // decimal-widths D5: the decimal rounds to its exact integer image
        // through the hint (half-even by default) before the ends compare it.
        writer.write(&format!("{}(", dec_to_int_helper(codegen, rounding)));
        write_dec(codegen, source, writer)?;
        writer.write(")");
    } else if float_source {
        // D1.11: the float rounds per the hint before the ends compare it.
        writer.write(rounding.map_or("Math.trunc(", Rounding::float_open));
        write_conversion_source(codegen, source, writer)?;
        writer.write(")");
    } else {
        write_conversion_source(codegen, source, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_checked_integer_conversion_failure(writer: &mut CodeWriter) {
    const MSG: &str = "integer conversion out of range";
    writer.write(&format!(
        "(() => {{ throw Object.assign(__faberRaise({MSG:?},65,false),{{__faberConversion:true}}); }})()"
    ));
}

/// Open-data payloads must be numeric integers and fit the target width;
/// malformed or out-of-range values throw, or yield the `⊥` recovery.
fn write_checked_value_number(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = match target {
        Type::Primitive(Primitive::Int | Primitive::Signed) => NumericWidth::I64,
        Type::Primitive(Primitive::Unsigned) => NumericWidth::U64,
        Type::SizedNumeric(Primitive::Int, width) => *width,
        _ => {
            return Err(CodegenError {
                message: "valor conversio target is not an integer width".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let (lo, hi) = width.integer_range().ok_or_else(|| CodegenError {
        message: "valor conversio target is not an integer width".to_owned(),
        args: Vec::new(),
    })?;
    let dynamic = types::is_dynamic_integer_type(target);
    let carrier = if dynamic { "number | bigint" } else { "number" };
    writer.write(&format!(
        r#"((__v: any): {carrier} => {{ if (typeof __v === "bigint") {{ if (__v < {lo}n || __v > {hi}n) {{ "#
    ));
    if let Some(rec) = recovery {
        writer.write("return ");
        generate_expr(codegen, rec, writer)?;
        writer.write("; ");
    } else {
        writer.write(r#"throw __faberRaise("value to integer conversion failed",70,false); "#);
    }
    if dynamic {
        writer.write(&format!(
            r#"}} return (__v < -{TS_SAFE_INTEGER}n || __v > {TS_SAFE_INTEGER}n) ? __v : Number(__v); }} "#
        ));
    } else {
        writer.write(&format!(
            r#"}} if (__v < -{TS_SAFE_INTEGER}n || __v > {TS_SAFE_INTEGER}n) {{ throw __faberRaise("integer overflow",70,false); }} return Number(__v); }} "#
        ));
    }
    writer.write(&format!(
        r#"if (!(typeof __v === "number" && Number.isInteger(__v)) || __v < {lo} || __v > {hi}) {{ "#
    ));
    if let Some(rec) = recovery {
        writer.write("return ");
        generate_expr(codegen, rec, writer)?;
        writer.write("; ");
    } else {
        writer.write(r#"throw __faberRaise("value to integer conversion failed",70,false); "#);
    }
    if dynamic {
        writer.write("} return Number.isSafeInteger(__v) ? __v : BigInt(__v); })(");
    } else {
        writer.write("} return __v; })(");
    }
    write_conversion_source(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// D1.11 / D11.8: `float ↦ int<W>`. The source is bound once and truncated;
/// NaN, ±Inf, or a truncation outside `W` throws the runner's text, or yields
/// the `⊥` recovery (evaluated only on failure).
fn write_checked_float_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_width: NumericWidth,
    rounding: Option<Rounding>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (lo, hi) = target_width
        .float_truncation_bounds()
        .ok_or_else(|| CodegenError {
            message: "float conversio target is not an integer width".to_owned(),
            args: Vec::new(),
        })?;
    let wide = types::is_bigint_word(target_width);
    let carrier = if wide { "number | bigint" } else { "number" };
    writer.write(&format!(
        "((__v: number): {carrier} => (!Number.isFinite(__v) || __v < {lo} || __v >= {hi}) ? "
    ));
    if let Some(rec) = recovery {
        generate_expr(codegen, rec, writer)?;
    } else {
        writer.write("(() => { throw __faberRaise(");
        writer.write(&format!(
            "{:?}",
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
        ));
        writer.write(",70,false); })()");
    }
    writer.write(if wide {
        " : (Number.isSafeInteger(__v) ? __v : BigInt(__v)))("
    } else {
        " : __v)("
    });
    writer.write(rounding.map_or("Math.trunc(", Rounding::float_open));
    write_conversion_source(codegen, source, writer)?;
    writer.write("))");
    Ok(())
}

fn write_number_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if bigint_word_conversion_source_width(source, codegen)
        .is_some_and(crate::types::is_bigint_word)
    {
        // Both bounded 64-bit families share the normalized split carrier.
        return generate_expr(codegen, source, writer);
    }
    match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        // decimal-widths D5: decimal → integer rounds through the hint to an
        // exact `bigint` (`dec` helper over the scale), then the target
        // width's range decides: an out-of-range value is the conversion's
        // failure (`⊥` recovers), never a rounded lie.
        Some(Type::SizedNumeric(Primitive::Int, source_width)) if source_width.is_decimal() => {
            let rounding = rounding_hint(codegen, params);
            let target_width = match target {
                Type::Primitive(Primitive::Int | Primitive::Signed) => Some(NumericWidth::I64),
                Type::Primitive(Primitive::Unsigned) => Some(NumericWidth::U64),
                Type::SizedNumeric(Primitive::Int, width) => Some(*width),
                _ => None,
            };
            let dynamic_target = crate::types::is_dynamic_integer_type(target);
            let bounds = target_width.and_then(NumericWidth::integer_range);
            let mut rounded = CodeWriter::new();
            rounded.write(&format!("{}(", dec_to_int_helper(codegen, rounding)));
            write_dec(codegen, source, &mut rounded)?;
            rounded.write(")");
            let rounded = rounded.finish();
            if let Some((lo, hi)) = bounds {
                writer.write(&format!(
                    "((v) => v >= {lo}n && v <= {hi}n ? {} : ",
                    if dynamic_target {
                        "(v < -9007199254740991n || v > 9007199254740991n ? v : Number(v))"
                    } else {
                        "Number(v)"
                    }
                ));
                match recovery {
                    Some(rec) => generate_expr(codegen, rec, writer)?,
                    None => writer.write(
                        "(() => { throw __faberRaise(\"integer conversion out of range\",70,false); })()",
                    ),
                }
                writer.write(&format!(")({rounded})"));
            } else {
                // The default integer destination is the dynamic i64 carrier.
                writer.write(&format!(
                    "((v) => v < -9007199254740991n || v > 9007199254740991n ? v : Number(v))({rounded})"
                ));
                if let Some(rec) = recovery {
                    writer.write(" ?? (");
                    generate_expr(codegen, rec, writer)?;
                    writer.write(")");
                }
            }
        }
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)) => {
            writer
                .write(rounding_hint(codegen, params).map_or("Math.trunc(", Rounding::float_open));
            write_conversion_source(codegen, source, writer)?;
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            writer.write("(");
            write_conversion_source(codegen, source, writer)?;
            writer.write(" ? 1 : 0)");
        }
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _),
        ) => {
            write_conversion_source(codegen, source, writer)?;
        }
        Some(Type::ModularWord(width)) if types::is_bigint_word(*width) => {
            // A 64-bit word already uses the split exact carrier; preserve its
            // bigint arm instead of narrowing through an inexact Number.
            generate_expr(codegen, source, writer)?;
        }
        Some(Type::Primitive(Primitive::Value))
            if matches!(
                target,
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            ) || matches!(target, Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some()) =>
        {
            write_checked_value_number(codegen, source, target, recovery, writer)?;
        }
        _ => {
            if is_text_source(source, codegen) {
                let radix = conversion_radix(codegen, params).unwrap_or(10);
                return write_text_integer_conversion(
                    codegen, source, target, radix, recovery, writer,
                );
            }
            write_parse_number_conversion(codegen, source, "Number", recovery, writer)?;
        }
    }
    Ok(())
}

/// The decimal width of a conversion target type, if any (decimal-widths D5).
fn decimal_target_width(target_resolved: &Type) -> Option<NumericWidth> {
    match target_resolved {
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
        _ => None,
    }
}

/// The decimal scale digit count (`9` for d64).
fn scale_digits(width: NumericWidth) -> u32 {
    width.decimal_scale().unwrap_or(0)
}

/// The runner's failure text for an out-of-range decimal store
/// (`radix-mir-interpreter` `convert_to_decimal`, `DecimalTextError::OutOfRange`).
/// The channel payload of a failed `↦ d64` inside a failure frame.
const DECIMAL_STORE_OUT_OF_RANGE: &str = "text to integer conversion out of range";

/// Emit a checked `dec.tryStore(...)` conversion (`decimal -> d64` or
/// `integer -> d64`) without a `⊥` fallback: inside a failure frame it raises
/// `__faberFail`; outside it raises a class-65 conversion trap.
fn write_decimal_store_conversion(
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
    write_carrier: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write(&format!(
        "(() => {{ const __s = {}(",
        codegen.runtime_helper(&DEC_TRY_STORE)
    ));
    write_carrier(writer)?;
    if codegen.in_unwrap_region() {
        writer.write(&format!(
            "); if (__s === undefined) {{ throw {{ __faberFail: true, error: {DECIMAL_STORE_OUT_OF_RANGE:?} }}; }} return __s; }})()"
        ));
    } else {
        writer.write(&format!(
            "); if (__s === undefined) {{ throw Object.assign(__faberRaise({DECIMAL_STORE_OUT_OF_RANGE:?},65,false),{{__faberConversion:true}}); }} return __s; }})()"
        ));
    }
    Ok(())
}

/// Emit the decimal conversion rows (`d↔i`, `d↔float`,
/// `text→d`, `float→d`) over scaled carriers.
// Conversio emission threads the full lowering context; precedent:
// radix-mir-interpreter conversion + faber package binding.
#[allow(clippy::too_many_arguments)]
fn write_decimal_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_id: TypeId,
    target_width: NumericWidth,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    radix_codegen_shared::decimal::decimal_scale_factor(target_width).ok_or_else(|| {
        CodegenError {
            message: "decimal conversio requires a decimal scale".to_owned(),
            args: Vec::new(),
        }
    })?;
    let source_resolved = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let source_is_decimal = source_resolved
        .is_some_and(|ty| matches!(ty, Type::SizedNumeric(Primitive::Int, w) if w.is_decimal()));
    let source_is_float = source_resolved.is_some_and(|ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    });
    let _target_text = types::type_to_ts(codegen, target_id)?;
    // The `⊥` arm feeds the fallible parse (`undefined` on malformed or out of
    // range text); without it the throwing form keeps the runner's messages.
    let parse_fn = format!(
        "{}(",
        codegen.runtime_helper(if recovery.is_some() {
            &DEC_TRY_PARSE
        } else {
            &DEC_PARSE
        })
    );

    if recovery.is_some() {
        writer.write("((");
    }
    if source_is_decimal {
        // D11.7: an explicit `↦ d64` from a decimal stores the exact value:
        // half-even to scale 8; out of range fails (`⊥` recovers).
        if recovery.is_some() {
            writer.write(&format!("{}(", codegen.runtime_helper(&DEC_TRY_STORE)));
            write_dec(codegen, source, writer)?;
            writer.write(")");
        } else {
            write_decimal_store_conversion(codegen, writer, |w| write_dec(codegen, source, w))?;
        }
    } else if source_is_float {
        // float → decimal: string round-trip at the fixed scale.
        writer.write(&parse_fn);
        writer.write("(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(").toString(), ");
        writer.write(&scale_digits(target_width).to_string());
        writer.write(")");
    } else if source_resolved.is_some_and(|ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _)
        )
    }) {
        // integer → decimal: value × 10^k, held as the `bigint` d64 carrier.
        // The widened value is checked against the carrier once, here at the
        // conversion: out of range fails (`⊥` recovers) rather than carrying
        // an unrepresentable value on.
        if recovery.is_some() {
            writer.write(&format!(
                "{}({}(BigInt(",
                codegen.runtime_helper(&DEC_TRY_STORE),
                codegen.runtime_helper(&DEC_INT)
            ));
            write_conversion_source(codegen, source, writer)?;
            writer.write(")))");
        } else {
            write_decimal_store_conversion(codegen, writer, |w| {
                w.write(&format!("{}(BigInt(", codegen.runtime_helper(&DEC_INT)));
                write_conversion_source(codegen, source, w)?;
                w.write("))");
                Ok(())
            })?;
        }
    } else {
        // text → decimal: parse decimal text at the fixed scale.
        writer.write(&parse_fn);
        write_conversion_source(codegen, source, writer)?;
        writer.write(", ");
        writer.write(&scale_digits(target_width).to_string());
        writer.write(")");
    }
    if let Some(rec) = recovery {
        writer.write(") ?? (");
        generate_expr(codegen, rec, writer)?;
        writer.write("))");
    }
    Ok(())
}

/// Whether `op` orders two text operands (D1.6 code-point order).
pub(crate) fn is_text_order(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    types: &TypeTable,
) -> bool {
    matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && is_text_operand(lhs, types)
        && is_text_operand(rhs, types)
}

/// Whether a sort key selector returns text (D1.7 keyed `ordina`).
pub(crate) fn sort_key_is_text(key: &HirExpression, types: &TypeTable) -> bool {
    match key.ty.map(|ty| types.get(ty)) {
        Some(Type::Func(sig)) => is_text_type(sig.ret, types),
        _ => false,
    }
}

/// `ordina(key)` / `ordinata(key)` (D1.7). `Array.prototype.sort` is stable
/// (ES2019), so equal keys keep source order. Text keys compare in code-point
/// order through the shared helper; numeric keys compare with `<` / `>`.
fn write_list_sort_by_key(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    copy: bool,
    key: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((__key) => ");
    if copy {
        writer.write("[...");
        generate_expr(codegen, receiver, writer)?;
        writer.write("]");
    } else {
        generate_expr(codegen, receiver, writer)?;
    }
    if sort_key_is_text(key, codegen.types) {
        writer.write(".sort((a, b) => ");
        writer.write(&codegen.runtime_helper(&ORDER_TEXT_COMPARE));
        writer.write("(__key(a), __key(b))))(");
    } else {
        writer.write(
            ".sort((a, b) => { const ka = __key(a), kb = __key(b); return ka < kb ? -1 : ka > kb ? 1 : 0; }))(",
        );
    }
    generate_expr(codegen, key, writer)?;
    writer.write(")");
    Ok(())
}

fn is_text_operand(expr: &HirExpression, types: &TypeTable) -> bool {
    expr.ty.is_some_and(|ty| is_text_type(ty, types))
}

fn is_text_type(mut ty: TypeId, types: &TypeTable) -> bool {
    loop {
        match types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::String | Primitive::Ascii) | Type::BoundedAscii { .. } => {
                return true;
            }
            _ => return false,
        }
    }
}

/// Whether `op` orders two tuples (D1.4 lexicographic order).
pub(crate) fn is_tuple_order(op: HirBinOp, lhs: &HirExpression, types: &TypeTable) -> bool {
    matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && lhs
        .ty
        .is_some_and(|ty| matches!(types.get(types.peel_access_marker(ty).1), Type::Tuple(_)))
}

/// Whether `receiver.method(…)` is `compare` through an ordering bound on a
/// type parameter (D1.4).
pub(crate) fn is_ordering_bound_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    codegen.types.ordering_contract.is_some()
        && codegen.resolve_symbol(method) == radix_types::ordering::ORDERING_METHOD
        && receiver.ty.is_some_and(|ty| {
            matches!(
                codegen.types.get(codegen.types.peel_access_marker(ty).1),
                Type::Param(_)
            )
        })
}

/// `(order.compare(lhs, rhs) OP 0)`.
fn write_contract_order(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    writer.write(&codegen.runtime_helper(&ORDER_COMPARE));
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(binop_to_ts(op)?);
    writer.write(" 0)");
    Ok(())
}

/// `(order.textCompare(lhs, rhs) OP 0)`.
fn write_text_order(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    writer.write(&codegen.runtime_helper(&ORDER_TEXT_COMPARE));
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(binop_to_ts(op)?);
    writer.write(" 0)");
    Ok(())
}

fn is_text_source(source: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::String | Primitive::Ascii)))
}

/// The rounding a float or decimal takes into an integer (`via floor|ceil|
/// half_even|trunc`, need ea7cfde1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

impl Rounding {
    /// The call prefix of the `number` rounding; the caller closes it with `)`.
    pub(crate) fn float_open(self) -> &'static str {
        match self {
            Self::Floor => "Math.floor(",
            Self::Ceil => "Math.ceil(",
            Self::Trunc => "Math.trunc(",
            // Ties-to-even: floor, then the fraction decides; a tie goes to
            // the even neighbour. NaN and ±Inf pass through unchanged.
            Self::HalfEven => {
                "((__x: number): number => { const __f = Math.floor(__x); const __d = __x - __f; \
                 return __d < 0.5 ? __f : (__d > 0.5 ? __f + 1 : (__f % 2 === 0 ? __f : __f + 1)); })("
            }
        }
    }

    /// The `dec` runtime helper rounding a decimal to a whole integer.
    pub(crate) fn dec_helper(self) -> &'static str {
        match self {
            Self::Floor => "toIntFloor",
            Self::Ceil => "toIntCeil",
            Self::HalfEven => "toInt",
            Self::Trunc => "toIntTrunc",
        }
    }
}

/// The rounding hint of a conversion, when its `via` names one.
pub(crate) fn rounding_hint(codegen: &TsCodegen<'_>, params: &[Symbol]) -> Option<Rounding> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "floor" => Some(Rounding::Floor),
            "ceil" => Some(Rounding::Ceil),
            "half_even" => Some(Rounding::HalfEven),
            "trunc" => Some(Rounding::Trunc),
            _ => None,
        })
}

/// The spelling of the decimal-to-integer helper for `rounding` (bare `toInt`
/// rounds half-even).
pub(crate) fn dec_to_int_helper(codegen: &TsCodegen<'_>, rounding: Option<Rounding>) -> String {
    let base = codegen.runtime_helper(&DEC_TO_INT);
    match rounding {
        Some(rounding) => match base.strip_suffix("toInt") {
            Some(prefix) => format!("{prefix}{}", rounding.dec_helper()),
            None => base,
        },
        None => base,
    }
}

fn conversion_radix(codegen: &TsCodegen<'_>, params: &[Symbol]) -> Option<u32> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            _ => None,
        })
}

fn endian_hint(codegen: &TsCodegen<'_>, params: &[Symbol]) -> Option<EndianHint> {
    hints::endian_hint(params, |param| {
        hints::classify(codegen.resolve_symbol(*param))
    })
}

/// An `octeti` or bounded `octeti<N>` source expression.
pub(crate) fn is_bytes_carrier_expr(source: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    is_bytes_expr(source, codegen)
        || matches!(
            source
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
            Some(Type::BoundedBytes { .. })
        )
}

/// Whether `target` is an 8-bit list (`list<b8>`, `list<u8>`, `list<i8>`)
/// where a `via le|be` clause is a no-op rather than a scalar endian unpack.
fn is_byte_list_target(target: &Type, codegen: &TsCodegen<'_>) -> bool {
    match normalize_receiver_type(target, codegen) {
        Type::Primitive(Primitive::Bytes) => true,
        Type::Array(elem) => matches!(
            normalize_receiver_type(codegen.types.get(*elem), codegen),
            Type::Bits(radix_types::BitsWidth::B8)
                | Type::SizedNumeric(Primitive::Int, NumericWidth::U8 | NumericWidth::I8)
        ),
        _ => false,
    }
}

/// `bytes ↦ tensor<E, [shape]> [via le|be]`: the bytes read as `E` in the named
/// byte order (or without a byte order for one-byte elements); a byte count
/// that does not fill the shape is the conversion's failure (the `⊥` default
/// when one is given, else a throw).
fn write_bytes_tensor_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    shape: radix_types::IndexId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Type::SizedNumeric(Primitive::Int | Primitive::Float, width) =
        normalize_receiver_type(codegen.types.get(elem), codegen)
    else {
        return Err(bytes_endian_width_unsupported());
    };
    let (method, little) = match width {
        NumericWidth::U8 => ("getUint8", "false"),
        NumericWidth::I8 => ("getInt8", "false"),
        _ => {
            let Some(hint) = endian_hint(codegen, params) else {
                return Err(bytes_endian_width_unsupported());
            };
            let Some((method, little, _)) = endian_dataview_getter(*width, hint) else {
                return Err(bytes_endian_width_unsupported());
            };
            (method, little)
        }
    };
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
    // The element count comes from the target extents: a size parameter no
    // value binding supplies has no source, so it is declined, never read as a
    // scalar shape.
    if shape_is_unresolved(shape, codegen) {
        return Err(CodegenError {
            message: "list<b8> to tensor conversio needs every target extent to be a literal or a value in scope on the ts target"
                .to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "ts_list_b8_to_tensor_shape_unresolved",
            )],
        });
    }
    writer.write(".fromBytes(");
    generate_expr(codegen, source, writer)?;
    writer.write(", ");
    write_shape_literal(shape, codegen, writer)?;
    writer.write(&format!(", \"{method}\", {little}"));
    if let Some(fallback) = recovery {
        writer.write(", () => (");
        generate_expr(codegen, fallback, writer)?;
        writer.write(")");
    }
    writer.write(")");
    Ok(())
}

/// `tensor<E, [shape]> ↦ list<b8> [via le|be]`: row-major byte encoding of the
/// tensor's elements. One-byte elements need no byte order (`via le|be` is a
/// no-op); wider elements require `via le` or `via be`.
fn write_tensor_bytes_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    params: &[Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elem_ty = normalize_receiver_type(codegen.types.get(elem), codegen);
    let (setter, little) = match elem_ty {
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => ("setUint8", "false"),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => ("setInt8", "false"),
        Type::SizedNumeric(Primitive::Int | Primitive::Float, width) => {
            let Some(hint) = endian_hint(codegen, params) else {
                return Err(tensor_bytes_conversion_unsupported());
            };
            let little = match hint {
                EndianHint::Le => "true",
                EndianHint::Be => "false",
            };
            let setter = match width {
                NumericWidth::I16 => "setInt16",
                NumericWidth::U16 => "setUint16",
                NumericWidth::I32 => "setInt32",
                NumericWidth::U32 => "setUint32",
                NumericWidth::I64 => "setBigInt64",
                NumericWidth::U64 => "setBigUint64",
                NumericWidth::F32 => "setFloat32",
                NumericWidth::F64 => "setFloat64",
                _ => return Err(tensor_bytes_conversion_unsupported()),
            };
            (setter, little)
        }
        Type::Primitive(Primitive::Float) => {
            let Some(hint) = endian_hint(codegen, params) else {
                return Err(tensor_bytes_conversion_unsupported());
            };
            let little = match hint {
                EndianHint::Le => "true",
                EndianHint::Be => "false",
            };
            ("setFloat64", little)
        }
        _ => return Err(tensor_bytes_conversion_unsupported()),
    };
    writer.write("(");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(").toBytes(\"{setter}\", {little})"));
    Ok(())
}

/// `tensor<E, [shape]> ↦ octeti via le|be` for an unsupported element width.
pub(crate) fn tensor_bytes_conversion_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "tensor to list<b8> conversio is not emitted by TypeScript codegen".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "ts_tensor_to_list_b8_unsupported",
        )],
    )
}

fn bytes_endian_width_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "list<b8> endian conversio requires i16/i32/u16/u32/f32/f64".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "bytes_endian_width_unsupported",
        )],
    )
}

/// `DataView` getter for an exact integer or IEEE float width.
fn endian_dataview_getter(
    width: NumericWidth,
    hint: EndianHint,
) -> Option<(&'static str, &'static str, usize)> {
    let little = match hint {
        EndianHint::Be => "false",
        EndianHint::Le => "true",
    };
    let (method, nbytes) = match width {
        NumericWidth::I16 => ("getInt16", 2),
        NumericWidth::U16 => ("getUint16", 2),
        NumericWidth::I32 => ("getInt32", 4),
        NumericWidth::U32 => ("getUint32", 4),
        NumericWidth::F32 => ("getFloat32", 4),
        NumericWidth::F64 => ("getFloat64", 8),
        // i64/u64 exceed JS number exactness; fail closed rather than Number().
        _ => return None,
    };
    Some((method, little, nbytes))
}

/// A byte window's length that is not the target width is a conversion
/// failure, not a fatal trap: the inline `⊥` default stands in for it, and
/// without one the failure reaches the enclosing `⇥` channel.
fn write_bytes_endian_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(bytes_endian_width_unsupported());
    };
    // Pass the fallback as a thunk created outside the byte parameter's scope,
    // so authored names cannot be shadowed and the fallback stays lazy.
    // A register target unpacks one lane per `nbytes` window: the byte
    // window's length is the lane count times the lane width, and the result
    // is the flat lane array.
    if let Type::Vector(elem, width) = normalize_receiver_type(codegen.types.get(target), codegen) {
        let Type::SizedNumeric(Primitive::Int | Primitive::Float, lane_width) =
            normalize_receiver_type(codegen.types.get(*elem), codegen)
        else {
            return Err(bytes_endian_width_unsupported());
        };
        let Some((method, little, nbytes)) = endian_dataview_getter(*lane_width, hint) else {
            return Err(bytes_endian_width_unsupported());
        };
        let Some(lanes) = crate::vector_width::literal_vector_width(codegen, *width) else {
            return Err(CodegenError {
                message: "list<b8> to vector conversio needs a literal lane count on the ts target"
                    .to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "ts_bytes_endian_lanes_unresolved",
                )],
            });
        };
        writer.write(&format!(
            "((b, __recover) => {{ if (b.length !== {}) {{ ",
            lanes as usize * nbytes,
        ));
        if recovery.is_some() {
            writer.write("return __recover();");
        } else {
            write_conversion_failure(
                codegen,
                None,
                radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
                writer,
            )?;
        }
        writer.write(&format!(
            " }} const __out = new Array<any>({}); const __dv = new DataView(new Uint8Array(b).buffer, 0, b.length); for (let __i = 0; __i < {}; __i++) __out[__i] = __dv.{}(__i * {}, {}); return __out; }})(",
            lanes, lanes, method, nbytes, little,
        ));
        generate_expr(codegen, source, writer)?;
        writer.write(", () => (");
        if let Some(fallback) = recovery {
            generate_expr(codegen, fallback, writer)?;
        } else {
            writer.write("undefined");
        }
        writer.write("))");
        return Ok(());
    }
    let Type::SizedNumeric(Primitive::Int | Primitive::Float, width) =
        normalize_receiver_type(codegen.types.get(target), codegen)
    else {
        return Err(bytes_endian_width_unsupported());
    };
    let Some((method, little, nbytes)) = endian_dataview_getter(*width, hint) else {
        return Err(bytes_endian_width_unsupported());
    };
    writer.write("((b, __recover) => { if (b.length !== ");
    writer.write(&nbytes.to_string());
    writer.write(") { ");
    if recovery.is_some() {
        writer.write("return __recover();");
    } else {
        write_conversion_failure(
            codegen,
            None,
            radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
            writer,
        )?;
    }
    writer.write(" } return new DataView(new Uint8Array(b).buffer, 0, ");
    writer.write(&nbytes.to_string());
    writer.write(").");
    writer.write(method);
    writer.write("(0, ");
    writer.write(little);
    writer.write("); })(");
    generate_expr(codegen, source, writer)?;
    writer.write(", () => (");
    if let Some(fallback) = recovery {
        generate_expr(codegen, fallback, writer)?;
    } else {
        writer.write("undefined");
    }
    writer.write("))");
    Ok(())
}

/// The largest integer a JS `number` holds exactly; a bounded integer beyond
/// it is a `number overflow` on TypeScript (ruling 19h).
const TS_SAFE_INTEGER: i128 = 9_007_199_254_740_991;

/// `text ↦ integer` (ts-parseint): the MIR runner's parse, exactly. The text
/// is an optional sign and ASCII digits of the radix, nothing else (no
/// whitespace, prefix, fraction or exponent); the exact value must lie in the
/// target width, and then in the `number` carrier's exact range. Every failing
/// text takes the `⊥` default, or throws the runner's failure text; a valid
/// value beyond the carrier always throws `number overflow`.
fn write_text_integer_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    radix: u32,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = match target {
        Type::SizedNumeric(Primitive::Int, width) => *width,
        _ => NumericWidth::I64,
    };
    let (lo, hi) = width
        .integer_range()
        .unwrap_or((i128::from(i64::MIN), i128::from(i64::MAX)));
    let (digits, prefix) = match radix {
        16 => ("0-9a-fA-F", "0x"),
        2 => ("01", "0b"),
        8 => ("0-7", "0o"),
        _ => ("0-9", ""),
    };
    let dynamic = crate::types::is_dynamic_integer_type(exact::peel(target, codegen.types));
    writer.write(if dynamic {
        "((__t: string): number | bigint => { "
    } else {
        "((__t: string): number => { "
    });
    // JavaScript `$` also matches before a final line terminator; require the actual end.
    writer.write(&format!(
        "const __m = /^([+-]?)([{digits}]+)(?![\\s\\S])/.exec(__t); "
    ));
    writer.write("if (__m === null) { ");
    write_conversion_failure(
        codegen,
        recovery,
        "text to integer conversion failed",
        writer,
    )?;
    writer.write(" } ");
    writer.write(&format!(
        "const __b = BigInt(\"{prefix}\" + __m[2]); const __v = __m[1] === \"-\" ? -__b : __b; "
    ));
    writer.write(&format!("if (__v < {lo}n || __v > {hi}n) {{ "));
    write_conversion_failure(
        codegen,
        recovery,
        "text to integer conversion out of range",
        writer,
    )?;
    writer.write(" } ");
    if dynamic {
        writer.write(&format!(
            "return __v < -{TS_SAFE_INTEGER}n || __v > {TS_SAFE_INTEGER}n ? __v : Number(__v); "
        ));
    } else {
        if lo < -TS_SAFE_INTEGER || hi > TS_SAFE_INTEGER {
            writer.write(&format!(
                "if (__v < -{TS_SAFE_INTEGER}n || __v > {TS_SAFE_INTEGER}n) {{ "
            ));
            // Not a failed conversion: the text is a valid value that the
            // `number` carrier cannot hold. The `⊥` default would silently
            // stand in for it, so this one always traps, even in a failable
            // region.
            write_hard_conversion_failure("integer overflow", writer);
            writer.write(" } ");
        }
        writer.write("return Number(__v); ");
    }
    writer.write("})(String(");
    generate_expr(codegen, source, writer)?;
    writer.write("))");
    Ok(())
}

/// One failing branch of [`write_text_integer_conversion`] or
/// [`write_value_number_conversion`]: the `⊥` default, or a throw of the
/// runner's text.
fn write_conversion_failure(
    codegen: &TsCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write(";");
    } else if codegen.current_err_ty().is_some() {
        writer.write(&format!(
            "throw {{ __faberFail: true, error: {message:?} }};"
        ));
    } else {
        writer.write(&format!(
            "throw Object.assign(__faberRaise({message:?},65,false),{{__faberConversion:true}});"
        ));
    }
    Ok(())
}

/// A failure that must remain a hard runtime trap even inside a failable
/// region (for example, a valid integer beyond the TypeScript number
/// carrier): the conversion class, never the `⊥` default.
fn write_hard_conversion_failure(message: &str, writer: &mut CodeWriter) {
    writer.write(&format!("throw __faberRaise({message:?},65,false);"));
}

fn write_float_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        // decimal-widths D5: decimal → float uses the defined rounding
        // `carrier / 10^k` (one rounding, documented).
        Some(Type::SizedNumeric(Primitive::Int, width)) if width.is_decimal() => {
            writer.write(&format!("{}(", codegen.runtime_helper(&DEC_F64)));
            write_dec(codegen, source, writer)?;
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            writer.write("(");
            write_conversion_source(codegen, source, writer)?;
            writer.write(" ? 1.0 : 0.0)");
        }
        Some(
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(_, _)
            // A policy word rides the same `number` carrier as its width's
            // integer: its value converts to a float as the plain numeric does.
            | Type::ModularWord(_)
            | Type::SaturatingWord(_),
        ) => {
            // Explicit float conversion permits rounding. An index check
            // would reject even exactly representable values such as 2^53.
            write_number_arg(codegen, source, false, writer)?;
        }
        _ => write_parse_number_conversion(codegen, source, "parseFloat", recovery, writer)?,
    }
    Ok(())
}

fn write_parse_number_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    parser: &str,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A value source extracts, it never parses: the runner's value→number
    // row takes a numeric payload only, and a text, bivalens or nihil
    // payload is the conversion's failure (the `⊥` default), not `Number`
    // of the payload's text.
    let is_value = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::Value)));
    if is_value {
        return write_value_number_extraction(codegen, source, recovery, writer);
    }
    if let Some(fallback) = recovery {
        // WHY: Number("bad") returns NaN, not null — ?? won't catch it.
        // Use an IIFE with isNaN to correctly apply conversion recovery.
        writer.write("((v) => isNaN(v) ? ");
        generate_expr(codegen, fallback, writer)?;
        writer.write(" : v)(");
    }
    writer.write(parser);
    writer.write("(");
    write_conversion_source(codegen, source, writer)?;
    writer.write(")");
    if recovery.is_some() {
        writer.write(")");
    }
    Ok(())
}

/// `value ↦ number`: the payload must already be a number; any other
/// payload kind takes the `⊥` default (a bigint payload is the exact
/// integer carrier and converts only through the safe-integer check).
fn write_value_number_extraction(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((v) => typeof v === \"number\" && Number.isFinite(v) ? v : (typeof v === \"bigint\" && v >= -9007199254740991n && v <= 9007199254740991n ? Number(v) : ");
    match recovery {
        Some(fallback) => generate_expr(codegen, fallback, writer)?,
        None => writer.write("(() => { const r = \"value to integer conversion failed\"; throw __faberRaise(r, __faberAbortClass(r), true); })()"),
    }
    writer.write("))(");
    writer.write(&codegen.runtime_helper(&VALOR_PAYLOAD));
    writer.write("(");
    generate_expr(codegen, source, writer)?;
    writer.write("))");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_intervallum_expr(
    codegen: &TsCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    kind: HirRangeKind,
    step: Option<&HirExpression>,
    descending: bool,
    interval_type: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The range's analyzed element type is authoritative: bounded 64-bit
    // integer families use the split `number | bigint` carrier.
    let carrier = types::intervallum_element_type(codegen, interval_type)
        .map(|element| types::type_to_ts(codegen, element))
        .transpose()?
        .unwrap_or_else(|| {
            if types::expr_rides_bigint(start, codegen) || types::expr_rides_bigint(end, codegen) {
                "bigint".to_owned()
            } else {
                "number".to_owned()
            }
        });
    let big = carrier == "bigint";
    writer.write(if descending {
        "intervallum.Intervallum.reverse<"
    } else {
        "new intervallum.Intervallum<"
    });
    writer.write(&carrier);
    writer.write(">(");
    write_intervallum_bound(codegen, big, start, writer)?;
    writer.write(", ");
    write_intervallum_bound(codegen, big, end, writer)?;
    writer.write(", ");
    writer.write(match kind {
        HirRangeKind::Exclusive => "false",
        HirRangeKind::Inclusive => "true",
    });
    if let Some(step) = step {
        writer.write(", ");
        generate_expr(codegen, step, writer)?;
    } else if !descending {
        writer.write(", 1");
    }
    if !descending {
        // Both implicit and explicit forward intervals are ascending-only.
        writer.write(", true");
    }
    writer.write(")");
    Ok(())
}

/// Both bounds must use the exact carrier when either can seed a bigint walk.
fn write_intervallum_bound(
    codegen: &TsCodegen<'_>,
    big: bool,
    bound: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if big {
        stmt::write_range_operand(codegen, bound, stmt::RangeCarrier::Exact, writer)
    } else {
        generate_expr(codegen, bound, writer)
    }
}

fn write_instans_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: &Type,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // `number ↦ instans`: the integer counts epoch units of the target's own
    // precision (the runner's `Instans::from_epoch_integer`), never RFC 3339 text.
    let epoch_integer = match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)) => true,
        Some(Type::SizedNumeric(Primitive::Int, width)) => {
            !width.is_decimal() && !width.is_unbounded()
        }
        _ => false,
    };
    writer.write(if epoch_integer {
        INSTANT_FROM_EPOCH
    } else {
        "instans.Instans.parse("
    });
    generate_expr(codegen, source, writer)?;
    writer.write(", ");
    writer.write(instans_precision_ts(target));
    if !epoch_integer {
        // The recovery slot is always spelled: the failure text follows it,
        // so an absent `⊥` cannot shift the text into the fallback.
        writer.write(", ");
        if let Some(fallback) = recovery {
            generate_expr(codegen, fallback, writer)?;
        } else {
            writer.write("undefined");
        }
        // The failure text names the source carrier like the runner's
        // conversion rows do (`value to instant conversion failed`).
        let source_is_value = matches!(
            source
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
            Some(Type::Primitive(Primitive::Value))
        );
        let failure_text = if source_is_value {
            "value to instant conversion failed"
        } else {
            "text to instant conversion failed"
        };
        writer.write(", ");
        writer.write(&format!("{failure_text:?}"));
    } else if let Some(fallback) = recovery {
        writer.write(", ");
        generate_expr(codegen, fallback, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_value_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let tag = match source_ty {
        Some(Type::Primitive(Primitive::None)) => Some(("Nihil", false)),
        Some(Type::Primitive(Primitive::Bool)) => Some(("Bivalens", false)),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _),
        ) => Some(("Numerus", false)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)) => {
            Some(("Fractus", false))
        }
        Some(Type::Primitive(Primitive::String | Primitive::Ascii)) => Some(("Textus", false)),
        Some(Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)) => {
            Some(("Instans", false))
        }
        Some(Type::Primitive(Primitive::Bytes) | Type::Tensor(_, _)) => Some(("Lista", true)),
        // list / vector / cursor box as Lista without flattening the carrier.
        Some(Type::Array(_) | Type::Vector(_, _) | Type::Cursor(_)) => Some(("Lista", false)),
        Some(Type::Map(_, _) | Type::Struct(_)) => Some(("Tabula", false)),
        _ => None,
    };

    let Some((tag, flatten)) = tag else {
        generate_expr(codegen, source, writer)?;
        return Ok(());
    };
    // A genus and a tensor box under the tag of their carrier but keep their
    // own kind, so an `is` test tells them from a plain `tabula` / `lista`.
    let kind = match source_ty {
        Some(Type::Struct(def_id)) => Some(codegen.resolve_def(*def_id).to_owned()),
        Some(Type::Tensor(_, _)) => Some("tensor".to_owned()),
        _ => None,
    };

    writer.write(&format!("{}(\"", codegen.runtime_helper(&VALOR_BOX)));
    writer.write(tag);
    writer.write("\", ");
    if flatten {
        if is_tensor_expr(source, codegen) {
            generate_expr(codegen, source, writer)?;
            writer.write(".flatten()");
        } else {
            writer.write("Array.from(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
    } else if matches!(source_ty, Some(Type::Primitive(Primitive::None))) {
        writer.write("null");
    } else {
        write_value_box_payload(codegen, source, source_ty, writer)?;
    }
    if let Some(kind) = kind {
        writer.write(&format!(", {kind:?}"));
    }
    writer.write(")");
    Ok(())
}

/// The payload a `valor` carries for `source`. A genus, or a list of genus,
/// boxes as its JSON-shaped object so it prints as an object at every depth
/// (the runner's display), not by the class `toString` of the carrier. Every
/// other source boxes as itself.
fn write_value_box_payload(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    source_ty: Option<&Type>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match source_ty {
        Some(Type::Struct(def_id)) => write_struct_to_json(codegen, source, *def_id, writer),
        Some(Type::Array(elem))
            if matches!(
                codegen
                    .types
                    .get(codegen.types.nullable_inner(*elem).unwrap_or(*elem)),
                Type::Struct(_)
            ) =>
        {
            writer.write("((__v) => Array.from(__v, (__item) => ");
            write_typed_json_value(codegen, "__item", *elem, writer)?;
            writer.write("))(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(())
        }
        _ => generate_expr(codegen, source, writer),
    }
}

fn write_conversion_source(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let is_value = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::Value)));
    if is_value {
        writer.write(&format!("{}(", codegen.runtime_helper(&VALOR_PAYLOAD)));
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, source, writer)?;
    }
    Ok(())
}

fn instans_precision_ts(target: &Type) -> &'static str {
    match target {
        Type::SizedInstant(precision) => match precision.faber_marker() {
            "ms" => "\"ms\"",
            "us" => "\"us\"",
            "ns" => "\"ns\"",
            _ => "\"s\"",
        },
        _ => "\"s\"",
    }
}

// ---------------------------------------------------------------------------
// TS4-2: JSON-root Valor carrier conversions
//
// `valor`/`json`-root sources convert to genus structs by field-wise
// extraction, and genus values serialize back into JSON objects. Wire keys
// come from `@ json { nomen = "…" }`; missing fields take a declared default
// or `null` for optional fields, while a missing required field aborts the
// extraction (recoverable via `⊥`).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum MissingFieldPolicy {
    Valor,
    Json,
}

/// Marks a trap raised while evaluating a missing field's default initializer,
/// so every enclosing record-field conversion rethrows it unchanged.
const DEFAULT_INITIALIZER_TRAP: &str = "__faberDefaultInitializerTrap";

/// Whether a conversion source carries a `value` or `json` root value.
fn source_is_json_value_root(source: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let Some(ty) = source.ty else {
        return false;
    };
    let mut current = codegen.types.get(ty);
    while let Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Option(inner) = current {
        current = codegen.types.get(*inner);
    }
    matches!(current, Type::Primitive(Primitive::Value | Primitive::Json))
}

fn missing_field_policy(source: &HirExpression, codegen: &TsCodegen<'_>) -> MissingFieldPolicy {
    let Some(ty) = source.ty else {
        return MissingFieldPolicy::Valor;
    };
    let mut current = codegen.types.get(ty);
    while let Type::Ref(_, inner) | Type::Alias(_, inner) | Type::Option(inner) = current {
        current = codegen.types.get(*inner);
    }
    if matches!(current, Type::Primitive(Primitive::Json)) {
        MissingFieldPolicy::Json
    } else {
        MissingFieldPolicy::Valor
    }
}

/// Whether a conversion source is a genus instance (for `↦ json` serialization).
fn source_struct_def(source: &HirExpression, codegen: &TsCodegen<'_>) -> Option<DefId> {
    let ty = source.ty?;
    let mut current = codegen.types.get(ty);
    loop {
        match current {
            Type::Ref(_, inner) | Type::Alias(_, inner) => current = codegen.types.get(*inner),
            Type::Struct(def_id) => return Some(*def_id),
            _ => return None,
        }
    }
}

/// A struct field is defaultable when missing from an extraction source: an
/// explicit init, `sponte`, a nullable carrier, or (for `valor` sources) a
/// natural zero. A `json` source requires omitted non-optional fields to be
/// present unless they have an explicit default or nullable type.
fn struct_field_defaultable(
    field: &crate::module::TsStructField,
    policy: MissingFieldPolicy,
    codegen: &TsCodegen<'_>,
) -> bool {
    field.init.is_some()
        || field.sponte
        || codegen.types.nullable_inner(field.ty).is_some()
        || (matches!(policy, MissingFieldPolicy::Valor) && type_has_natural_zero(field.ty, codegen))
}

/// Whether the field stores an optional value (sponte or a nullable carrier).
fn is_optional_field(field: &crate::module::TsStructField, codegen: &TsCodegen<'_>) -> bool {
    field.sponte || codegen.types.nullable_inner(field.ty).is_some()
}

/// Whether the type has a natural zero usable as a missing-field default.
/// Aliases retain the underlying type's default and runtime carrier.
pub(super) fn type_has_natural_zero(ty: TypeId, codegen: &TsCodegen<'_>) -> bool {
    if let Type::Alias(_, inner) = codegen.types.get(ty) {
        return type_has_natural_zero(*inner, codegen);
    }
    matches!(
        codegen.types.get(ty),
        Type::Primitive(
            Primitive::None
                | Primitive::Bool
                | Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::String
                | Primitive::Ascii
                | Primitive::Bytes
                | Primitive::Void,
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::Array(_)
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
            | Type::Map(_, _)
            | Type::Set(_)
            | Type::Tensor(_, _)
    )
}

/// Emit the natural-zero literal for a missing defaultable field.
pub(super) fn write_type_natural_zero(
    codegen: &TsCodegen<'_>,
    ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.types.get(ty) {
        Type::Alias(_, inner) => write_type_natural_zero(codegen, *inner, writer)?,
        Type::Primitive(Primitive::None) => writer.write("null"),
        Type::Primitive(Primitive::Void) => writer.write("undefined"),
        Type::Primitive(Primitive::Bool) => writer.write("false"),
        // A decimal rides the `bigint` carrier.
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() || width.is_unbounded() => {
            writer.write("0n");
        }
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => writer.write("0"),
        Type::Primitive(Primitive::String | Primitive::Ascii) => writer.write("\"\""),
        Type::Primitive(Primitive::Bytes)
        | Type::Array(_)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::BoundedQueue { .. }
        | Type::BoundedStack { .. } => writer.write("[]"),
        Type::Map(key, _) if is_tuple_map_key(codegen.types, *key) => {
            writer.write(&format!("new {}()", codegen.runtime_helper(&TUPLE_MAP)));
        }
        Type::Map(_, _) => writer.write("new Map()"),
        Type::Set(_) => writer.write("new Set()"),
        Type::Tensor(elem, _) => {
            writer.write("new ");
            writer
                .write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
            writer.write("<");
            writer.write(&types::type_to_ts(codegen, *elem)?);
            writer.write(">([], [0])");
        }
        _ => {
            return Err(CodegenError {
                message: "json valor extraction: field type has no default for missing JSON key"
                    .to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit `value ↦ genus` extraction for a top-level conversion.
fn write_struct_extraction(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_id: TypeId,
    struct_def: DefId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let policy = missing_field_policy(source, codegen);
    emit_struct_extraction_body(codegen, struct_def, policy, recovery, writer)?;
    writer.write(")(");
    generate_expr(codegen, source, writer)?;
    writer.write(") as ");
    writer.write(&types::type_to_ts(codegen, target_id)?);
    Ok(())
}

/// Emit nested `valor ↦ genus` extraction over an already-bound expression.
fn write_struct_extraction_from_binding(
    codegen: &TsCodegen<'_>,
    binding: &str,
    target_id: TypeId,
    struct_def: DefId,
    policy: MissingFieldPolicy,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    emit_struct_extraction_body(codegen, struct_def, policy, None, writer)?;
    writer.write(")(");
    writer.write(binding);
    writer.write(") as ");
    writer.write(&types::type_to_ts(codegen, target_id)?);
    Ok(())
}

/// The shared `((__src) => { … })` extraction shape. The source value is bound
/// once to `__src`; failures throw (the caller wraps with `⊥` default or the
/// exception propagates, matching the Rust `expect` panic on unrecovered loss).
fn emit_struct_extraction_body(
    codegen: &TsCodegen<'_>,
    struct_def: DefId,
    policy: MissingFieldPolicy,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((__src) => ");
    if recovery.is_some() {
        writer.write("{ try { ");
    } else {
        writer.write("{ ");
    }
    writer.write(&format!(
        "const __tab = {}(__src); ",
        codegen.runtime_helper(&VALOR_PAYLOAD)
    ));
    writer.write(
        "if (__tab === null || typeof __tab !== \"object\" || Array.isArray(__tab)) { throw __faberRaise(\"value to record conversion failed\",65,false); } ",
    );
    let fields = codegen.struct_fields(struct_def);
    for (idx, field) in fields.iter().enumerate() {
        writer.write(&format!(
            "const __fld{idx} = __tab[{:?}]; ",
            field.wire_name
        ));
        if !struct_field_defaultable(field, policy, codegen) {
            let null_guard = if matches!(policy, MissingFieldPolicy::Json) {
                format!(" || __fld{idx} === null")
            } else {
                String::new()
            };
            writer.write(&format!(
                "if (__fld{idx} === undefined{null_guard}) {{ throw __faberRaise(\"value to record conversion failed\",65,false); }} "
            ));
        }
    }
    writer.write("return Object.setPrototypeOf({ ");
    for (idx, field) in fields.iter().enumerate() {
        writer.write(codegen.resolve_symbol(field.name));
        writer.write(": ");
        write_extracted_field_value(codegen, &format!("__fld{idx}"), field, policy, writer)?;
        writer.write(", ");
    }
    writer.write("}, ");
    writer.write(&codegen.type_ref(struct_def));
    writer.write(".prototype); ");
    if let Some(fallback) = recovery {
        writer.write("} catch { return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write("; }");
    }
    writer.write(" }");
    Ok(())
}

/// One struct field of the extraction object: missing-key default vs present
/// value extraction.
fn write_extracted_field_value(
    codegen: &TsCodegen<'_>,
    binding: &str,
    field: &crate::module::TsStructField,
    policy: MissingFieldPolicy,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(init) = &field.init {
        writer.write(binding);
        writer.write(" === undefined ? (() => { try { return ");
        codegen
            .transfers
            .behind_barrier(|| generate_expr(codegen, init, writer))?;
        writer.write(&format!(
            "; }} catch (__e: any) {{ if (__e !== null && typeof __e === \"object\") {{ __e.{DEFAULT_INITIALIZER_TRAP} = true; }} throw __e; }} }})() : "
        ));
    } else if is_optional_field(field, codegen) {
        writer.write(binding);
        writer.write(" === undefined || ");
        writer.write(binding);
        writer.write(" === null ? null : ");
    } else if type_has_natural_zero(field.ty, codegen) {
        writer.write(binding);
        writer.write(" === undefined ? ");
        write_type_natural_zero(codegen, field.ty, writer)?;
        writer.write(" : ");
    }
    // A failed field conversion belongs to the enclosing record conversion;
    // defaults above are evaluated outside this boundary, and a nested
    // default's own trap is marked so it passes every enclosing wrapper.
    writer.write("(() => { try { return ");
    write_dynamic_value_extraction(codegen, field.ty, binding, policy, writer)?;
    writer.write(&format!(
        "; }} catch (__e: any) {{ if (__e !== null && typeof __e === \"object\" && __e.{DEFAULT_INITIALIZER_TRAP} === true) {{ throw __e; }} throw __faberRaise(\"value to record conversion failed\",65,false); }} }})()"
    ));
    Ok(())
}

/// Extract a present dynamic value into a typed value (per-field `FromValor`
/// analogue in TypeScript).
fn write_dynamic_value_extraction(
    codegen: &TsCodegen<'_>,
    value_ty: TypeId,
    binding: &str,
    policy: MissingFieldPolicy,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(inner) = codegen.types.nullable_inner(value_ty) {
        writer.write("(");
        writer.write(binding);
        writer.write(" === null || ");
        writer.write(binding);
        writer.write(" === undefined ? null : ");
        write_dynamic_value_extraction(codegen, inner, binding, policy, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let Some(shape) = exact::shape_of_type_id(codegen.types, value_ty)
        && shape.policy == exact::Policy::Trapping
    {
        let (lo, hi) = shape.bounds();
        let suffix = if types::is_bigint_word(shape.width) {
            "n"
        } else {
            ""
        };
        let site = radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Field,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        writer.write(&format!(
            "{}({binding}, {lo}{suffix}, {hi}{suffix}, {:?}, \"integer field conversion\", \"\")",
            codegen.runtime_store_helper(&radix_codegen_shared::runtime_api::EXACT_STORE, &site),
            shape.width.rust_type()
        ));
        return Ok(());
    }
    match codegen.types.get(value_ty).clone() {
        Type::Alias(_, inner) => {
            write_dynamic_value_extraction(codegen, inner, binding, policy, writer)?;
        }
        Type::Struct(def_id) => {
            write_struct_extraction_from_binding(
                codegen, binding, value_ty, def_id, policy, writer,
            )?;
        }
        Type::Array(elem) | Type::Vector(elem, _) | Type::Cursor(elem) => {
            writer.write("Array.from(");
            writer.write(binding);
            writer.write(", (__item: any) => ");
            write_dynamic_value_extraction(codegen, elem, "__item", policy, writer)?;
            writer.write(")");
        }
        Type::Map(_key, value) => {
            // Object.entries otherwise infers unknown values even from an any
            // payload. Keep this dynamic boundary explicit, as for list items,
            // so recursive exact stores can check and normalize the carrier.
            writer.write("new Map(Object.entries<any>(");
            writer.write(binding);
            writer.write(").map(([__k, __v]) => [__k, ");
            write_dynamic_value_extraction(codegen, value, "__v", policy, writer)?;
            writer.write("]))");
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            write_checked_dynamic_primitive(binding, "string", "String", policy, writer);
        }
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            write_checked_dynamic_primitive(binding, "number", "Number", policy, writer);
        }
        Type::Primitive(Primitive::Bool) => {
            write_checked_dynamic_primitive(binding, "boolean", "Boolean", policy, writer);
        }
        Type::Primitive(Primitive::Bytes) => {
            writer.write("Array.from(");
            writer.write(binding);
            writer.write(")");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            writer.write("instans.Instans.parse(");
            writer.write(binding);
            writer.write(", ");
            writer.write(instans_precision_ts(codegen.types.get(value_ty)));
            writer.write(")");
        }
        Type::Primitive(Primitive::Value | Primitive::Json) => writer.write(binding),
        Type::Primitive(Primitive::None) => writer.write("null"),
        _ => {
            writer.write("(");
            writer.write(binding);
            writer.write(" as ");
            writer.write(&types::type_to_ts(codegen, value_ty)?);
            writer.write(")");
        }
    }
    Ok(())
}

/// JSON extraction must not use JavaScript's coercions as type checks.
fn write_checked_dynamic_primitive(
    binding: &str,
    kind: &str,
    conversion: &str,
    policy: MissingFieldPolicy,
    writer: &mut CodeWriter,
) {
    if matches!(policy, MissingFieldPolicy::Json) {
        writer.write(&format!(
            "((__v: any) => {{ if (typeof __v !== {kind:?}) {{ throw __faberRaise(\"value to record conversion failed\",65,false); }} return {conversion}(__v); }})({binding})"
        ));
    } else {
        writer.write(&format!("{conversion}({binding})"));
    }
}

/// Emit `genus ↦ json` serialization: wire keys, instans-as-text, options as
/// value-or-null, and recursive containers.
fn write_struct_to_json(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    struct_def: DefId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((__src) => ({ ");
    for field in codegen.struct_fields(struct_def) {
        writer.write(&format!("{:?}: ", field.wire_name));
        write_typed_json_value(
            codegen,
            &format!("(__src).{}", codegen.resolve_symbol(field.name)),
            field.ty,
            writer,
        )?;
        writer.write(", ");
    }
    writer.write(" }))(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// Convert a typed value expression into its JSON-shaped text.
fn write_typed_json_value(
    codegen: &TsCodegen<'_>,
    binding: &str,
    value_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(inner) = codegen.types.nullable_inner(value_ty) {
        writer.write("(");
        writer.write(binding);
        writer.write(" === null || ");
        writer.write(binding);
        writer.write(" === undefined ? null : ");
        write_typed_json_value(codegen, binding, inner, writer)?;
        writer.write(")");
        return Ok(());
    }
    match codegen.types.get(value_ty).clone() {
        Type::Struct(def_id) => {
            writer.write("((__s) => ({ ");
            for field in codegen.struct_fields(def_id) {
                writer.write(&format!("{:?}: ", field.wire_name));
                write_typed_json_value(
                    codegen,
                    &format!("(__s).{}", codegen.resolve_symbol(field.name)),
                    field.ty,
                    writer,
                )?;
                writer.write(", ");
            }
            writer.write(" }))(");
            writer.write(binding);
            writer.write(")");
        }
        Type::Array(elem) => {
            writer.write("Array.from(");
            writer.write(binding);
            writer.write(", (__item) => ");
            write_typed_json_value(codegen, "__item", elem, writer)?;
            writer.write(")");
        }
        Type::Map(_key, value) => {
            writer.write("Object.fromEntries(Array.from(");
            writer.write(binding);
            writer.write(".entries()).map(([__k, __v]) => [__k, ");
            write_typed_json_value(codegen, "__v", value, writer)?;
            writer.write("]))");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            writer.write(binding);
            writer.write(".text()");
        }
        // Scalars, value/json roots, and unknown carriers pass through as-is;
        // the enclosing object is asserted to `json.Value` by the caller.
        _ => writer.write(binding),
    }
    Ok(())
}

fn try_generate_instans_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !(is_instans_expr(lhs, codegen) && is_instans_expr(rhs, codegen)) {
        return Ok(false);
    }

    match op {
        HirBinOp::Eq | HirBinOp::StrictEq => {
            write_instans_method(codegen, "equals", false, lhs, rhs, writer)?;
            Ok(true)
        }
        HirBinOp::NotEq | HirBinOp::StrictNotEq => {
            write_instans_method(codegen, "equals", true, lhs, rhs, writer)?;
            Ok(true)
        }
        // Across precisions `≅` and the orderings hold at the coarser one; the
        // runtime owns that comparison so no raw millisecond `valueOf` leaks.
        HirBinOp::ApproxEq => {
            write_instans_method(codegen, "approxEquals", false, lhs, rhs, writer)?;
            Ok(true)
        }
        HirBinOp::ApproxNotEq => {
            write_instans_method(codegen, "approxEquals", true, lhs, rhs, writer)?;
            Ok(true)
        }
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq => {
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(".compare(");
            generate_expr(codegen, rhs, writer)?;
            writer.write(match op {
                HirBinOp::Lt => ") < 0)",
                HirBinOp::Gt => ") > 0)",
                HirBinOp::LtEq => ") <= 0)",
                _ => ") >= 0)",
            });
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn write_instans_method(
    codegen: &TsCodegen<'_>,
    method: &str,
    negate: bool,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if negate {
        writer.write("!");
    }
    generate_expr(codegen, lhs, writer)?;
    writer.write(".");
    writer.write(method);
    writer.write("(");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn write_tensor_index_arg(
    codegen: &TsCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        index
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Array(_) | Type::BoundedArray { .. })
    ) {
        writer.write("Array.from(");
        generate_expr(codegen, index, writer)?;
        writer.write(", Number)");
        return Ok(());
    }

    writer.write("[Number(");
    generate_expr(codegen, index, writer)?;
    writer.write(")]");
    Ok(())
}

/// Whether a bracket index list carries a slot range (`m[[r, 0‥c]]`).
fn index_has_slot_range(index: &HirExpression) -> bool {
    match &index.kind {
        HirExpressionKind::Range { .. } => true,
        HirExpressionKind::Array(elements) => elements.iter().any(|element| {
            matches!(
                element,
                HirArrayElement::Expr(expr)
                    if matches!(expr.kind, HirExpressionKind::Range { ..})
            )
        }),
        _ => false,
    }
}

/// Spell a slot-range index: a range axis is a `{ lo, hi, inclusive, step? }`
/// descriptor (the inclusive `…` keeps its end; an explicit stride keeps it
/// too), a scalar stays a number.
fn write_slot_range_index(
    codegen: &TsCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let single;
    let elements = match &index.kind {
        HirExpressionKind::Array(elements) => elements.as_slice(),
        HirExpressionKind::Range { .. } => {
            single = [HirArrayElement::Expr(index.clone())];
            &single
        }
        _ => {
            return Err(CodegenError {
                message: "internal: slot-range index is not an array literal".to_owned(),
                args: Vec::new(),
            });
        }
    };
    writer.write("[");
    for (position, element) in elements.iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        let HirArrayElement::Expr(expr) = element else {
            return Err(CodegenError {
                message: "internal: slot-range index carries a spread or infer element".to_owned(),
                args: Vec::new(),
            });
        };
        if let HirExpressionKind::Range {
            start,
            end,
            kind,
            step,
            ..
        } = &expr.kind
        {
            writer.write("{ lo: Number(");
            generate_expr(codegen, start, writer)?;
            writer.write("), hi: Number(");
            generate_expr(codegen, end, writer)?;
            writer.write("), inclusive: ");
            writer.write(match kind {
                HirRangeKind::Inclusive => "true",
                HirRangeKind::Exclusive => "false",
            });
            if let Some(step) = step {
                writer.write(", step: Number(");
                generate_expr(codegen, step, writer)?;
                writer.write(")");
            }
            writer.write(" }");
        } else {
            writer.write("Number(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
        }
    }
    writer.write("]");
    Ok(())
}

/// A one-axis range keeps the receiver's tensor carrier, even when the
/// expression's inferred element type is scalar.
fn tensor_range_result_type(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
) -> Result<String, CodegenError> {
    let ty = object.ty.ok_or_else(|| CodegenError {
        message: "internal: tensor range receiver carries no type".to_owned(),
        args: Vec::new(),
    })?;
    types::type_to_ts(codegen, ty)
}

/// The bracket read's own TypeScript type: the cast the slice result needs,
/// since the carrier spells the union of its possible slice shapes.
fn bracket_result_type(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
) -> Result<String, CodegenError> {
    let ty = expr.ty.ok_or_else(|| CodegenError {
        message: "internal: slot-range bracket read carries no type".to_owned(),
        args: Vec::new(),
    })?;
    types::type_to_ts(codegen, ty)
}

/// Whether `source ↦ tensor<elem, shape>` is the Route C bounded padded
/// snapshot: a bounded `list<T, size N>` with a numeric element. Only the numeric
/// Route C carries the element-fill contract; other element families keep the
/// exact-length path (and fail the same way the runner does).
fn bounded_padded_tensor_source(
    source: &HirExpression,
    elem: radix_types::TypeId,
    codegen: &TsCodegen<'_>,
) -> bool {
    let bounded = source.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::BoundedArray { .. }
        )
    });
    let elem = normalize_receiver_type(codegen.types.get(elem), codegen);
    let numeric = match elem {
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        ) => true,
        // A decimal element rides the `bigint` carrier, whose zero is not the
        // numeric `0`; keep it on the exact-length path rather than invent a
        // decimal fill.
        Type::SizedNumeric(Primitive::Int | Primitive::Float, width) => !width.is_decimal(),
        _ => false,
    };
    bounded && numeric
}

fn write_tensor_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: radix_types::TypeId,
    shape: radix_types::IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elem_ts = types::type_to_ts(codegen, elem)?;
    if is_tensor_expr(source, codegen) {
        writer.write("new ");
        writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
        writer.write("<");
        writer.write(&elem_ts);
        writer.write(">(");
        generate_expr(codegen, source, writer)?;
        writer.write(".flatten().map((value) => ");
        let source_elem = source.ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen) {
                Type::Tensor(source_elem, _) => Some(*source_elem),
                _ => None,
            }
        });
        if !exact::write_tensor_element_store(codegen, source_elem, elem, writer) {
            write_tensor_element_conversion("value", elem, codegen, writer)?;
        }
        writer.write("), ");
        write_shape_literal(shape, codegen, writer)?;
        writer.write(")");
        return Ok(());
    }

    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));

    // A bounded `list<T, size N>` snapshots its live prefix and pads the dead slots
    // with a real fill (`⊥ fill`, else the element zero); `fromArray` only
    // accepts an exact-length source and is a tensor fallback, not a fill.
    if bounded_padded_tensor_source(source, elem, codegen) {
        writer.write(".fromBounded<");
        writer.write(&elem_ts);
        writer.write(">(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(", ");
        write_shape_literal(shape, codegen, writer)?;
        writer.write(", (value) => ");
        write_tensor_element_conversion("value", elem, codegen, writer)?;
        writer.write(", ");
        if let Some(fill) = recovery {
            generate_expr(codegen, fill, writer)?;
        } else {
            writer.write("0");
        }
        writer.write(")");
        return Ok(());
    }

    let source_is_matrix = matches!(
        source
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Matrix(_, _))
    );
    writer.write(".fromArray<");
    writer.write(&elem_ts);
    writer.write(">(");
    write_conversion_source(codegen, source, writer)?;
    // A shaped carrier is not a nested list: a matrix contributes its cells
    // row-major and a tensor its flat lanes.
    if source_is_matrix {
        writer.write(".data");
    } else if is_tensor_expr(source, codegen) {
        writer.write(".flatten()");
    }
    writer.write(", ");
    write_shape_literal(shape, codegen, writer)?;
    writer.write(", (value) => ");
    write_tensor_element_conversion("value", elem, codegen, writer)?;
    // The recovery slot is always spelled: the failure-text closure follows
    // it, so an absent `⊥` cannot shift the closure into the fallback.
    writer.write(", ");
    if let Some(fallback) = recovery {
        generate_expr(codegen, fallback, writer)?;
    } else {
        writer.write("undefined");
    }
    // Register carriers have source-specific conversion failures; the list
    // route reports its element counts instead.
    let source_type = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    match source_type {
        Some(Type::Matrix(_, _)) => writer.write(", () => \"matrix to tensor conversion failed\""),
        Some(Type::Vector(_, _)) => writer.write(", () => \"vector to tensor conversion failed\""),
        _ => writer.write(", (expected: number, actual: number) => `tensor conversion expected ${expected} elements, got ${actual}`"),
    }
    writer.write(")");
    Ok(())
}

/// `source ↦ matrix<T, [r, c]>`: the flat or nested list (or another matrix)
/// fills the target Figura row-major through `Matrix.fromArray`, which checks
/// the element count like the tensor route does.
fn write_matrix_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: radix_types::TypeId,
    shape: radix_types::IndexId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX));
    writer.write(".fromArray<");
    writer.write(&types::type_to_ts(codegen, elem)?);
    writer.write(">(");
    write_conversion_source(codegen, source, writer)?;
    // A tensor carrier is not a nested list: its flat lanes fill row-major.
    if is_tensor_expr(source, codegen) {
        writer.write(".flatten()");
    }
    writer.write(", ");
    write_shape_literal(shape, codegen, writer)?;
    writer.write(", (value) => ");
    write_tensor_element_conversion("value", elem, codegen, writer)?;
    if let Some(fallback) = recovery {
        writer.write(", ");
        generate_expr(codegen, fallback, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_sparsa_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let elem_ts = types::type_to_ts(codegen, elem)?;
    if is_tensor_expr(source, codegen) {
        writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::SPARSA_SPARSA));
        writer.write(".fromTensor<");
        writer.write(&elem_ts);
        writer.write(">(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }

    generate_expr(codegen, source, writer)?;
    writer.write(" as ");
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::SPARSA_SPARSA));
    writer.write("<");
    writer.write(&elem_ts);
    writer.write(">");
    Ok(())
}

fn write_vector_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    width: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Size-parametric receivers (a width that is not a literal) emit the
    // element conversion without the runtime length guard — the width is a
    // compile-time fact the generic body cannot check against a constant.
    let literal_width = crate::vector_width::literal_vector_width(codegen, width);

    writer.write(
        "((value: unknown) => { const vector = Array.from(value as Array<any>, (item: any) => ",
    );
    write_tensor_element_conversion("item", elem, codegen, writer)?;
    writer.write("); ");
    if let Some(width) = literal_width {
        writer.write("if (vector.length !== ");
        writer.write(&width.to_string());
        writer.write(") { throw __faberRaise(\"vector conversion width mismatch\",70,false); } ");
    }
    writer.write("return vector; })(");
    write_conversion_source(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// The numeric element plan for a list-to-list conversion: a narrowing or
/// float-to-integer element truncates and range-checks at the target width,
/// and an `f32` target rounds each element once. `None` keeps the ordinary
/// element coercion (identity, widening, bits, and nonnumeric elements).
enum NumericListElement {
    /// Checked trapping-integer store at the target width; a float source is
    /// truncated toward zero first, like the runner's list conversion.
    Integer {
        truncate: bool,
        width: NumericWidth,
        lo: i128,
        hi: i128,
    },
    /// A binary32 target rounds each element once; an integer source uses the
    /// inline single-rounding helper for the split `number | bigint` carrier.
    Float32 { integer_source: bool },
    /// The unbounded integer `inf` is the exact `bigint` carrier, so an element
    /// that arrives as a `number` is widened rather than left for the plain
    /// `Number(..)` coercion. A float source truncates toward zero and fails
    /// on NaN or an infinity; a `bigint` source is already there.
    Inf {
        float_source: bool,
        bigint_source: bool,
    },
}

/// The list element type of a list-like source, if it has one. Aliases are
/// peeled without the `list<b8>`-as-bytes collapsing, so a raw-bits element
/// stays visible to the element conversion.
fn list_source_element(codegen: &TsCodegen<'_>, source: &HirExpression) -> Option<TypeId> {
    match source
        .ty
        .map(|ty| exact::peel(codegen.types.get(ty), codegen.types))?
    {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => Some(*element),
        _ => None,
    }
}

fn numeric_list_element_plan(
    codegen: &TsCodegen<'_>,
    source_elem: Option<TypeId>,
    target_elem: TypeId,
) -> Option<NumericListElement> {
    let source_elem = source_elem?;
    let types = codegen.types;
    let source_int = exact::shape_of_type_id(types, source_elem);
    let source_float = matches!(
        exact::peel(types.get(source_elem), types),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
    );
    if inf::is_inf_type(types, target_elem) {
        let bigint_source = inf::is_inf_type(types, source_elem);
        if source_int.is_none() && !source_float && !bigint_source {
            return None;
        }
        // An `inf` target is a `bigint` slot: the ordinary numeric coercion
        // would hand it a `number`, which is a TypeScript type error and an
        // inexact carrier. The element row comes first, before the trapping
        // widths.
        return Some(NumericListElement::Inf {
            float_source: source_float,
            bigint_source,
        });
    }
    if source_int.is_none() && !source_float {
        return None;
    }
    if let Some(target_shape) = exact::shape_of_type_id(types, target_elem) {
        if target_shape.policy != exact::Policy::Trapping {
            return None;
        }
        let (lo, hi) = target_shape.bounds();
        let needs_check = source_float
            || source_int.is_some_and(|source_shape| {
                let (source_lo, source_hi) = source_shape.bounds();
                source_lo < lo || source_hi > hi
            });
        if !needs_check {
            return None;
        }
        return Some(NumericListElement::Integer {
            truncate: source_float,
            width: target_shape.width,
            lo,
            hi,
        });
    }
    if is_f32_type(exact::peel(types.get(target_elem), types)) {
        return Some(NumericListElement::Float32 {
            integer_source: source_int.is_some(),
        });
    }
    None
}

fn write_numeric_list_element(
    value_expr: &str,
    plan: NumericListElement,
    element_failure: &str,
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
) {
    match plan {
        NumericListElement::Integer {
            truncate,
            width,
            lo,
            hi,
        } => {
            let suffix = if types::is_bigint_word(width) {
                "n"
            } else {
                ""
            };
            let site = radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Field,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            };
            writer.write("((__v) => { try { return ");
            writer.write(&format!(
                "{}(",
                codegen
                    .runtime_store_helper(&radix_codegen_shared::runtime_api::EXACT_STORE, &site)
            ));
            if truncate {
                writer.write(if types::is_bigint_word(width) {
                    "BigInt(Math.trunc(__v))"
                } else {
                    "Math.trunc(__v)"
                });
            } else {
                writer.write("__v");
            }
            writer.write(&format!(
                ", {lo}{suffix}, {hi}{suffix}, {:?}, \"list element conversion\", \"\")",
                width.rust_type()
            ));
            writer.write("; } catch { throw __faberRaise(");
            writer.write(&format!("{element_failure:?}"));
            // A failing element is the same conversion failure as the
            // capacity gate: CLIF folds both into one conversion-path trap,
            // so the words keep the conversion class 65, not the generic 70.
            writer.write(",65,false); } })(");
            writer.write(value_expr);
            writer.write(")");
        }
        NumericListElement::Inf {
            float_source,
            bigint_source,
        } => {
            if bigint_source {
                writer.write(value_expr);
            } else if float_source {
                writer.write("((__v: number): bigint => Number.isFinite(__v) ? BigInt(Math.trunc(__v)) : (() => { throw __faberRaise(");
                writer.write(&format!("{element_failure:?}"));
                writer.write(",65,false); })())(");
                writer.write(value_expr);
                writer.write(")");
            } else {
                writer.write("BigInt(");
                writer.write(value_expr);
                writer.write(")");
            }
        }
        NumericListElement::Float32 { integer_source } => {
            if integer_source {
                writer.write(INT_TO_F32_HELPER);
            } else {
                writer.write("Math.fround");
            }
            writer.write("(");
            writer.write(value_expr);
            writer.write(")");
        }
    }
}

/// Copy a list-like source into a fresh list, converting each element. A
/// numeric element plan fails the whole conversion: `⊥` replaces the whole
/// list, and without one the conversion's own failure text is thrown.
fn write_array_elements(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    recovery: Option<&HirExpression>,
    element_failure: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_elem = list_source_element(codegen, source);
    if let Some(source_elem) = source_elem
        && let Some(element) = bits::element_conversion(codegen, source_elem, elem)
    {
        writer.write("Array.from(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(", (value) => ");
        bits::write_element_conversion(codegen, "value", source_elem, elem, element, writer)?;
        writer.write(")");
        return Ok(());
    }
    let plan = numeric_list_element_plan(codegen, source_elem, elem);
    let Some(plan) = plan else {
        writer.write("Array.from(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(", (value) => ");
        write_tensor_element_conversion("value", elem, codegen, writer)?;
        writer.write(")");
        return Ok(());
    };
    if recovery.is_some() {
        writer.write("((__src) => { try { return ");
    }
    writer.write("Array.from(");
    if recovery.is_some() {
        writer.write("__src");
    } else {
        write_conversion_source(codegen, source, writer)?;
    }
    writer.write(", (value) => ");
    write_numeric_list_element("value", plan, element_failure, codegen, writer);
    writer.write(")");
    if let Some(fallback) = recovery {
        writer.write("; } catch { return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write("; } })(");
        write_conversion_source(codegen, source, writer)?;
        writer.write(")");
    }
    Ok(())
}

fn write_array_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    recovery: Option<&HirExpression>,
    element_failure: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_tensor_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".flatten()");
        return Ok(());
    }

    if is_intervallum_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".toArray()");
        return Ok(());
    }

    match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Set(_)) => {
            writer.write("Array.from(");
            generate_expr(codegen, source, writer)?;
            writer.write(", (value) => ");
            write_tensor_element_conversion("value", elem, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Map(key, value)) if codegen.types.equals(elem, *key) => {
            writer.write("Array.from(");
            generate_expr(codegen, source, writer)?;
            writer.write(".keys(), (value) => ");
            write_tensor_element_conversion("value", elem, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Map(_, value)) if codegen.types.equals(elem, *value) => {
            writer.write("Array.from(");
            generate_expr(codegen, source, writer)?;
            writer.write(".values(), (value) => ");
            write_tensor_element_conversion("value", elem, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Value)) => {
            write_value_array_conversion(codegen, source, elem, recovery, writer)?;
        }
        Some(Type::Cursor(_)) => {
            writer.write("Array.from(");
            generate_expr(codegen, source, writer)?;
            writer.write(" as unknown as Iterable<any>, (value) => ");
            write_tensor_element_conversion("value", elem, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Array(source_elem))
            if matches!(
                normalize_receiver_type(codegen.types.get(*source_elem), codegen),
                Type::Primitive(Primitive::Value)
            ) && matches!(
                codegen.types.get(elem),
                Type::Primitive(
                    Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float
                ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            ) =>
        {
            // Dynamic container members use the same strict FromValor
            // extraction as scalar values: an incompatible item fails the
            // whole conversion, and `⊥` recovers the whole collection.
            if recovery.is_some() {
                writer.write("((__src) => { try { return Array.from(__src, (__v) => ");
                write_strict_value_number("__v", elem, codegen, writer);
                writer.write("); } catch { return ");
                if let Some(fallback) = recovery {
                    generate_expr(codegen, fallback, writer)?;
                }
                writer.write("; } })(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
            } else {
                writer.write("Array.from(");
                generate_expr(codegen, source, writer)?;
                writer.write(", (__v) => ");
                write_strict_value_number("__v", elem, codegen, writer);
                writer.write(")");
            }
        }
        Some(
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. }
            | Type::Vector(_, _)
            | Type::Primitive(Primitive::Bytes),
        ) => {
            write_array_elements(codegen, source, elem, recovery, element_failure, writer)?;
        }
        Some(Type::Matrix(_, _)) => {
            writer.write("Array.from(");
            write_conversion_source(codegen, source, writer)?;
            writer.write(".data, (value) => ");
            write_tensor_element_conversion("value", elem, codegen, writer)?;
            writer.write(")");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "cannot emit TS array conversio for unsupported source collection".to_owned(),
                Vec::new(),
            ));
        }
    }
    Ok(())
}

/// One dynamic value slot of a value-element conversion: integer targets
/// require an integral number or bigint within the target width's trapping
/// range, while float targets accept any finite number or safe-range bigint.
/// Any other payload throws so the enclosing `⊥` recovery (if present)
/// replaces the whole collection.
fn write_strict_value_number(
    binding: &str,
    elem: TypeId,
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
) {
    let is_integer = matches!(
        codegen.types.get(elem),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _)
    );
    if is_integer {
        let int_carrier = format!(
            "(typeof {binding} === \"number\" ? (Number.isInteger({binding}) ? (Number.isSafeInteger({binding}) ? {binding} : BigInt({binding})) : (() => {{ throw __faberRaise(\"value to integer conversion failed\",70,false); }})()) : (typeof {binding} === \"bigint\" ? {binding} : (() => {{ throw __faberRaise(\"value to integer conversion failed\",70,false); }})()))"
        );
        if let Some(shape) = exact::shape_of_type_id(codegen.types, elem) {
            let (lo, hi) = shape.bounds();
            let suffix = if types::is_bigint_word(shape.width) {
                "n"
            } else {
                ""
            };
            let site = radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Field,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            };
            writer.write(&format!(
                "{}({int_carrier}, {lo}{suffix}, {hi}{suffix}, {:?}, \"integer element conversion\", \"\")",
                codegen.runtime_store_helper(
                    &radix_codegen_shared::runtime_api::EXACT_STORE,
                    &site
                ),
                shape.width.rust_type()
            ));
        } else {
            writer.write(&int_carrier);
        }
    } else {
        writer.write(&format!(
            "(typeof {binding} === \"number\" && Number.isFinite({binding}) ? {binding} : (typeof {binding} === \"bigint\" && {binding} >= -9007199254740991n && {binding} <= 9007199254740991n ? Number({binding}) : (() => {{ throw __faberRaise(\"value to float conversion failed\",70,false); }})()))"
        ));
    }
}

/// `valor ↦ lista<T>`: every element must already have the shape of `T` (an
/// integer widens to a float; nothing else coerces). A wrong-shape element
/// throws, and the `⊥` recovery, when present, takes its place.
fn write_value_array_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if recovery.is_some() {
        writer.write("(() => { try { return ");
    }
    writer.write("Array.from(");
    if recovery.is_some() {
        codegen
            .transfers
            .behind_barrier(|| write_conversion_source(codegen, source, writer))?;
    } else {
        write_conversion_source(codegen, source, writer)?;
    }
    writer.write(", (value) => ");
    let mismatch = match normalize_receiver_type(codegen.types.get(elem), codegen) {
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            Some("typeof value !== \"number\" && typeof value !== \"bigint\"")
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            Some("typeof value !== \"string\"")
        }
        Type::Primitive(Primitive::Bool) => Some("typeof value !== \"boolean\""),
        _ => None,
    };
    if let Some(mismatch) = mismatch {
        writer.write(&format!(
            "{{ if ({mismatch}) {{ throw __faberRaise(\"value to list conversion failed\",70,false); }} return "
        ));
        // Use the same element carrier as other collection conversions: a
        // dynamic value is not a host-number boundary for a 64-bit cell.
        if matches!(
            normalize_receiver_type(codegen.types.get(elem), codegen),
            Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Bool)
        ) {
            writer.write("value");
        } else {
            write_tensor_element_conversion("value", elem, codegen, writer)?;
        }
        writer.write("; }");
    } else {
        write_tensor_element_conversion("value", elem, codegen, writer)?;
    }
    writer.write(")");
    if let Some(fallback) = recovery {
        writer.write("; } catch { return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write("; } })()");
    }
    Ok(())
}

fn write_map_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    key_ty: TypeId,
    value_ty: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A `tabula<K, valor>` source extracts per value: a value payload the
    // strict row rejects takes the `⊥` map's value for that key, exactly as
    // the runner preserves the dynamic strictness per value.
    let source_values_are_value = match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Map(_, value)) => {
            matches!(
                normalize_receiver_type(codegen.types.get(*value), codegen),
                Type::Primitive(Primitive::Value)
            ) && matches!(
                codegen.types.get(value_ty),
                Type::Primitive(
                    Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float
                ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            )
        }
        _ => false,
    };
    match source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Map(_, _)) if source_values_are_value => {
            if let Some(fallback) = recovery {
                writer.write("((__src) => { try { const __out = new Map<");
                writer.write(&types::type_to_ts(codegen, key_ty)?);
                writer.write(", ");
                writer.write(&types::type_to_ts(codegen, value_ty)?);
                writer.write(">(); for (const [__k, __v] of __src) { __out.set(__k, ");
                write_strict_value_number("__v", value_ty, codegen, writer);
                writer.write("); } return __out; } catch { return ");
                generate_expr(codegen, fallback, writer)?;
                writer.write("; } })(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
            } else {
                writer.write("(() => { const __out = new Map<");
                writer.write(&types::type_to_ts(codegen, key_ty)?);
                writer.write(", ");
                writer.write(&types::type_to_ts(codegen, value_ty)?);
                writer.write(">(); for (const [__k, __v] of ");
                generate_expr(codegen, source, writer)?;
                writer.write(") { __out.set(__k, ");
                write_strict_value_number("__v", value_ty, codegen, writer);
                writer.write("); } return __out; })()");
            }
        }
        Some(Type::Map(_, _)) => {
            generate_expr(codegen, source, writer)?;
            writer.write(" as ");
            writer.write(&format!(
                "Map<{}, {}>",
                types::type_to_ts(codegen, key_ty)?,
                types::type_to_ts(codegen, value_ty)?
            ));
        }
        Some(Type::Primitive(Primitive::Value)) => {
            // Bind the value source once: the previous shape repeated the
            // source expression three times, so side effects ran 3×.
            writer.write(&format!(
                "((__v) => {{ const __p = {payload}(__v); return new Map<",
                payload = codegen.runtime_helper(&VALOR_PAYLOAD)
            ));
            writer.write(&types::type_to_ts(codegen, key_ty)?);
            writer.write(", ");
            writer.write(&types::type_to_ts(codegen, value_ty)?);
            writer.write(">(Array.from<[string, any]>(__p instanceof Map ? __p.entries() : (__p !== null && typeof __p === \"object\" && !Array.isArray(__p) ? Object.entries(__p) : (() => { throw __faberRaise(\"value to map conversion failed\",70,false); })())).map(([key, value]) => [");
            write_tensor_element_conversion("key", key_ty, codegen, writer)?;
            writer.write(", ");
            write_tensor_element_conversion("value", value_ty, codegen, writer)?;
            writer.write("])); })(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "cannot emit TS map conversio for unsupported source collection".to_owned(),
                Vec::new(),
            ));
        }
    }
    Ok(())
}

fn write_set_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    elem: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let source_is_supported = is_tensor_expr(source, codegen)
        || is_intervallum_expr(source, codegen)
        || matches!(
            source_ty,
            Some(
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Vector(_, _)
                    | Type::Set(_)
                    | Type::Cursor(_)
                    | Type::Primitive(Primitive::Bytes | Primitive::Value)
            )
        );
    if !source_is_supported {
        return Err(CodegenError::not_yet(
            "cannot emit TS set conversio for unsupported source collection".to_owned(),
            Vec::new(),
        ));
    }

    writer.write("new Set<");
    writer.write(&types::type_to_ts(codegen, elem)?);
    writer.write(">(Array.from(");
    if is_tensor_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".flatten()");
    } else if is_intervallum_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".toArray()");
    } else {
        write_conversion_source(codegen, source, writer)?;
    }
    writer.write(", (value) => ");
    write_tensor_element_conversion("value", elem, codegen, writer)?;
    writer.write("))");
    Ok(())
}

fn write_cursor_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_ty = source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let source_is_supported = is_intervallum_expr(source, codegen)
        || matches!(
            source_ty,
            Some(
                Type::Array(_)
                    | Type::BoundedArray { .. }
                    | Type::Vector(_, _)
                    | Type::Set(_)
                    | Type::Cursor(_)
                    | Type::Primitive(Primitive::Bytes | Primitive::Value)
            )
        );
    if !source_is_supported {
        return Err(CodegenError::not_yet(
            "cannot emit TS cursor conversio for unsupported source collection".to_owned(),
            Vec::new(),
        ));
    }

    writer.write("((items) => ({ [Symbol.iterator]: function*() { yield* items; }, [Symbol.asyncIterator]: async function*() { yield* items; } }))(");
    if is_intervallum_expr(source, codegen) {
        generate_expr(codegen, source, writer)?;
        writer.write(".toArray()");
    } else {
        write_conversion_source(codegen, source, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_tensor_element_conversion(
    value_expr: &str,
    elem: radix_types::TypeId,
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(elem), codegen) {
        ty if types::is_dynamic_integer_type(exact::peel(ty, codegen.types)) => {
            writer.write(&format!(
                "{}(",
                codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_CHK)
            ));
            writer.write(value_expr);
            writer.write(")");
        }
        // WHY: a decimal element is carried as its scaled `bigint`, so a
        // `Number(...)` coercion would hand the typed collection a float.
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            writer.write(value_expr);
        }
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            writer.write("Number(");
            writer.write(value_expr);
            writer.write(")");
        }
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            writer.write("String(");
            writer.write(value_expr);
            writer.write(")");
        }
        Type::Primitive(Primitive::Bool) => {
            writer.write("Boolean(");
            writer.write(value_expr);
            writer.write(")");
        }
        _ => {
            writer.write(value_expr);
            writer.write(" as ");
            writer.write(&types::type_to_ts(codegen, elem)?);
        }
    }
    Ok(())
}

fn write_bytes_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // `bytes` is a `number[]` carrier on the TS surface, so a `list<u8>` or
    // `list<b8>` source is the same representation: a one-pass copy, never the
    // text encoding of its `String(...)` rendering. A `list<i8>` source masks
    // each signed byte into its unsigned `0..=255` bit pattern.
    if is_bytes_expr(source, codegen) || is_array_expr(source, codegen) {
        let signed_byte_list = list_source_element(codegen, source).is_some_and(|elem| {
            matches!(
                normalize_receiver_type(codegen.types.get(elem), codegen),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I8)
                    | Type::ModularWord(NumericWidth::I8)
                    | Type::SaturatingWord(NumericWidth::I8)
            )
        });
        writer.write("Array.from(");
        generate_expr(codegen, source, writer)?;
        if signed_byte_list {
            writer.write(", (value) => ((value & 0xff) >>> 0)");
        }
        writer.write(")");
        return Ok(());
    }

    writer.write("Array.from(new TextEncoder().encode(String(");
    generate_expr(codegen, source, writer)?;
    writer.write(")))");
    Ok(())
}

fn write_bytes_to_text_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        writer.write("((value) => { try { return new TextDecoder(\"utf-8\", { fatal: true }).decode(new Uint8Array(value)); } catch { return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write("; } })(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }

    writer.write("((value) => { try { return new TextDecoder(\"utf-8\", { fatal: true }).decode(new Uint8Array(value)); } catch { throw __faberRaise(\"list<b8> to text conversion failed\",65,false); } })(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

fn write_ascii_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((value) => { try { const text = ");
    if is_bytes_expr(source, codegen) {
        writer.write("new TextDecoder(\"utf-8\", { fatal: true }).decode(new Uint8Array(value))");
    } else {
        writer.write("String(value)");
    }
    writer.write("; if ([...text].some((ch) => ch.charCodeAt(0) > 0x7f)) { throw null; } return text; } catch { ");
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr(codegen, fallback, writer)?;
        writer.write("; ");
    } else {
        let message = if is_bytes_expr(source, codegen) {
            "list<b8> to ascii conversion failed"
        } else {
            "text to ascii conversion failed"
        };
        writer.write(&format!("throw __faberRaise({message:?},65,false); "));
    }
    writer.write("} })(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

fn try_generate_sparsa_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Get) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".accipe(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Set) if args.len() == 2 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".ponde(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Shape) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".dims()");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Length)
        | Some(radix_intrinsics::IntrinsicId::CountNonzero)
        | Some(radix_intrinsics::IntrinsicId::Densify)
            if args.is_empty() =>
        {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".");
            writer.write(method_name);
            writer.write("()");
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn try_generate_vector_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    width: radix_types::IndexId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // Size-parametric receivers lower width-generically over Array<number>:
    // elementwise and reduce bodies never read the concrete width. Only the
    // cross product requires a concrete width of 3.
    let width = crate::vector_width::literal_vector_width(codegen, width);

    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Length) if args.is_empty() => {
            // A vector's lane count is its carrier length.
            generate_expr(codegen, receiver, writer)?;
            writer.write(".length");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Norm) if args.is_empty() => {
            writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::VECTOR_NORM));
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Normalize) if args.is_empty() => {
            writer.write(
                &codegen.runtime_helper(&radix_codegen_shared::runtime_api::VECTOR_NORMALIZE),
            );
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Dot) if args.len() == 1 => {
            writer.write("((left: number[], right: number[]) => left.reduce((sum: number, value: number, index: number) => sum + value * right[index], 0))(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Cross) if args.len() == 1 => {
            let Some(width) = width else {
                return Err(CodegenError {
                    message: "TypeScript vector cross product requires concrete vector width"
                        .to_owned(),
                    args: Vec::new(),
                });
            };
            if width != 3 {
                return Err(CodegenError {
                    message: "TypeScript vector cross product requires width 3".to_owned(),
                    args: Vec::new(),
                });
            }
            writer.write("((left, right) => [left[1] * right[2] - left[2] * right[1], left[2] * right[0] - left[0] * right[2], left[0] * right[1] - left[1] * right[0]])(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        Some(radix_intrinsics::IntrinsicId::Added) if args.len() == 1 => {
            write_vector_elementwise_method(codegen, receiver, &args[0].expr, "+", writer)
        }
        // The registry spells the Vector elementwise methods with the perfect
        // forms (`subtracta` / `multiplicata` / `divisa`); the Numeric
        // in-place imperative names (`subtrahe` / `multiplica` / `divida`)
        // can still reach this match for a vector receiver, so both spell
        // lower to the same closure.
        Some(radix_intrinsics::IntrinsicId::Subtract)
        | Some(radix_intrinsics::IntrinsicId::Subtracted)
            if args.len() == 1 =>
        {
            write_vector_elementwise_method(codegen, receiver, &args[0].expr, "-", writer)
        }
        Some(radix_intrinsics::IntrinsicId::Multiply)
        | Some(radix_intrinsics::IntrinsicId::Multiplied)
            if args.len() == 1 =>
        {
            write_vector_elementwise_method(codegen, receiver, &args[0].expr, "*", writer)
        }
        Some(radix_intrinsics::IntrinsicId::Divide)
        | Some(radix_intrinsics::IntrinsicId::Divided)
            if args.len() == 1 =>
        {
            write_vector_elementwise_method(codegen, receiver, &args[0].expr, "/", writer)
        }
        _ => Ok(false),
    }
}

fn write_vector_elementwise_method(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    op: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    writer.write(
        "((left: number[], right: number[]) => left.map((value: number, index: number) => value ",
    );
    writer.write(op);
    writer.write(" right[index]))(");
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, arg, writer)?;
    writer.write(")");
    Ok(true)
}

/// Whether a tensor shape has an axis with no renderable source (an unsolved
/// `size` parameter), other than a whole-shape runtime list binding.
fn shape_is_unresolved(shape: radix_types::IndexId, codegen: &TsCodegen<'_>) -> bool {
    if let IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
        codegen.types.get_index(shape)
        && codegen.is_list_binding(*binding)
    {
        return false;
    }
    shape_dim_sources(shape, codegen).is_none()
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod convert_test;
