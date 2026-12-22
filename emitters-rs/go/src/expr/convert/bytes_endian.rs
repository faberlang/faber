#![allow(clippy::wildcard_imports)]
use super::*;

pub(crate) fn bits_list_element_layout(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
) -> Option<(usize, &'static str, Option<&'static str>)> {
    use radix_types::{BitsWidth, NumericWidth};

    match normalize_receiver_type(codegen.types.get(element), codegen.types) {
        Type::Bits(width) if width.is_byte_aligned() => Some((
            (width.bits() / 8) as usize,
            match width {
                BitsWidth::B8 => "uint8",
                BitsWidth::B16 => "uint16",
                BitsWidth::B32 => "uint32",
                BitsWidth::B64 => "uint64",
                BitsWidth::Width(_) => return None,
            },
            None,
        )),
        Type::SizedNumeric(Primitive::Int, width) => {
            let (size, carrier) = match width {
                NumericWidth::I8 | NumericWidth::U8 => (1, "uint8"),
                NumericWidth::I16 | NumericWidth::U16 => (2, "uint16"),
                NumericWidth::I32 | NumericWidth::U32 => (4, "uint32"),
                NumericWidth::I64 | NumericWidth::U64 => (8, "uint64"),
                _ => return None,
            };
            Some((size, carrier, None))
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
            Some((4, "uint32", Some("Float32")))
        }
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
            Some((8, "uint64", Some("Float64")))
        }
        _ => None,
    }
}

/// Emit the endian regrouping route for raw-bit lists and fixed-width numeric lists.
/// Other pairs stay with the shared fail-closed width-change diagnostic.
pub(in crate::expr) fn generate_bits_list_width_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    let Some(hint) = endian_hint(codegen, params) else {
        return Ok(false);
    };
    if radix_codegen_shared::list_width_change(codegen.types, source_ty, target).is_none() {
        return Ok(false);
    }

    let resolve = |mut ty: radix_types::TypeId| {
        ty = codegen.types.peel_access_marker(ty).1;
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                _ => return codegen.types.get(ty),
            }
        }
    };
    let (Type::Array(source_element)
    | Type::BoundedArray {
        element: source_element,
        ..
    }) = resolve(source_ty)
    else {
        return Ok(false);
    };
    let Type::Array(target_element) = resolve(target) else {
        // Bounded output requires an additional capacity check and remains
        // explicitly refused until that route is implemented.
        return Ok(false);
    };
    let Some((source_bytes, source_unsigned, source_float)) =
        bits_list_element_layout(codegen, *source_element)
    else {
        return Ok(false);
    };
    let Some((target_bytes, target_unsigned, target_float)) =
        bits_list_element_layout(codegen, *target_element)
    else {
        return Ok(false);
    };
    if source_bytes == target_bytes {
        return Ok(false);
    }

    let target_go = types::type_to_go(codegen, *target_element)?;
    let order = match hint {
        EndianHint::Be => "binary.BigEndian",
        EndianHint::Le => "binary.LittleEndian",
    };
    let put_suffix = match source_bytes {
        1 => None,
        2 => Some("16"),
        4 => Some("32"),
        8 => Some("64"),
        _ => return Ok(false),
    };

    writer.write(&format!("func() []{target_go} {{ src := "));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        "; data := make([]byte, 0, len(src)*{source_bytes}); for _, value := range src {{ "
    ));
    if source_bytes == 1 {
        writer.write("data = append(data, byte(value))");
    } else {
        let Some(suffix) = put_suffix else {
            return Ok(false);
        };
        writer.write(&format!(
            "var cell [{source_bytes}]byte; {order}.PutUint{suffix}(cell[:], "
        ));
        if let Some(float) = source_float {
            writer.write(&format!("math.{float}bits(value)"));
        } else {
            writer.write(&format!("{source_unsigned}(value)"));
        }
        writer.write("); data = append(data, cell[:]...)");
    }
    writer.write(" }; ");
    if target_bytes > 1 {
        writer.write(&format!("if len(data)%{target_bytes} != 0 {{ "));
        generate_conversion_failure_result(codegen, recovery, writer, "bits list length mismatch")?;
        writer.write(" }; ");
    }
    writer.write(&format!(
        "out := make([]{target_go}, len(data)/{target_bytes}); for i := range out {{ "
    ));
    let raw = if target_bytes == 1 {
        "data[i]".to_owned()
    } else {
        let suffix = match target_bytes {
            2 => "16",
            4 => "32",
            8 => "64",
            _ => return Ok(false),
        };
        format!("{order}.Uint{suffix}(data[i*{target_bytes}:])")
    };
    if let Some(float) = target_float {
        writer.write(&format!(
            "out[i] = math.{float}frombits({target_unsigned}({raw}))"
        ));
    } else {
        writer.write(&format!("out[i] = {target_go}({raw})"));
    }
    writer.write(" }; return out }()");
    Ok(true)
}

pub(in crate::expr) fn endian_width_go(
    width: radix_types::NumericWidth,
) -> Option<(&'static str, &'static str, usize, bool)> {
    match width {
        radix_types::NumericWidth::I16 => Some(("int16", "Uint16", 2, true)),
        radix_types::NumericWidth::U16 => Some(("uint16", "Uint16", 2, false)),
        radix_types::NumericWidth::I32 => Some(("int32", "Uint32", 4, true)),
        radix_types::NumericWidth::U32 => Some(("uint32", "Uint32", 4, false)),
        radix_types::NumericWidth::I64 => Some(("int64", "Uint64", 8, true)),
        radix_types::NumericWidth::U64 => Some(("uint64", "Uint64", 8, false)),
        _ => None,
    }
}

pub(in crate::expr) fn endian_width_go_float(
    width: radix_types::NumericWidth,
) -> Option<(&'static str, &'static str, usize)> {
    match width {
        radix_types::NumericWidth::F32 => Some(("float32", "Float32frombits", 4)),
        radix_types::NumericWidth::F64 => Some(("float64", "Float64frombits", 8)),
        _ => None,
    }
}

/// Whether `ty` is a source of the `list<b8> ↦ tensor<E, [shape]>` decode:
/// unbounded/bounded bytes, or a `list<b8>` (the checker's
/// `is_bytes_tensor_source` rows).
fn is_bytes_tensor_source(codegen: &GoCodegen<'_>, ty: &Type) -> bool {
    match ty {
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => true,
        Type::Array(element) => matches!(
            normalize_receiver_type(codegen.types.get(*element), codegen.types),
            Type::Bits(radix_types::BitsWidth::B8)
        ),
        _ => false,
    }
}

/// Whether `source_ty ↦ target` is the `list<b8>`-to-tensor decode this arm
/// owns.
pub(in crate::expr) fn is_bytes_tensor_pair(
    codegen: &GoCodegen<'_>,
    source_ty: &Type,
    target: radix_types::TypeId,
) -> bool {
    is_bytes_tensor_source(codegen, source_ty)
        && matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::Tensor(_, _)
        )
}

/// `bytes|list<b8> ↦ tensor<E, [shape]> via le|be`: the bulk typed
/// reinterpretation. Each element is one exact-width chunk decoded in the
/// hinted byte order (a byte-for-byte copy for an 8-bit element), and the
/// byte count must equal `product(shape) * width`: anything else is the
/// runner's recoverable length mismatch, never a pad or a truncation.
pub(in crate::expr) fn generate_bytes_tensor_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Type::Tensor(element, shape) =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return Err(bytes_tensor_element_unsupported());
    };
    let Some(layout) = tensor_element_layout(codegen, *element) else {
        return Err(bytes_tensor_element_unsupported());
    };
    let hint = endian_hint(codegen, params);
    if layout.width > 1 && hint.is_none() {
        return Err(bytes_tensor_endian_hint_missing());
    }
    let order = match hint {
        Some(EndianHint::Be) => "binary.BigEndian",
        _ => "binary.LittleEndian",
    };
    // The failure leaves through the active failure frame as an `error` when
    // the hoist lifted this conversion to statement position.
    let error_exit = recovery.is_none() && super::loud_error_exit(codegen, source)?;

    let element_go = layout.go;
    let width = layout.width;
    let tensor_go = format!("{}[{element_go}]", codegen.rt_helper(&TENSOR_TENSOR)?);
    let matches_helper = codegen.rt_helper(&TENSOR_SHAPE_MATCHES_BYTE_COUNT)?;

    if error_exit {
        writer.write(&format!("func() ({tensor_go}, error) {{ src := "));
    } else {
        writer.write(&format!("func() {tensor_go} {{ src := "));
    }
    generate_expr(codegen, source, writer)?;
    writer.write("; shape := ");
    super::generate_shape_literal(*shape, codegen, writer)?;
    writer.write(&format!(
        "; if !{matches_helper}(shape, {width}, len(src)) {{ "
    ));
    if let Some(fallback) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, fallback, target, writer)?;
    } else if error_exit {
        writer.write(&format!(
            "var zero {tensor_go}; return zero, fmt.Errorf({:?})",
            radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH
        ));
    } else {
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            radix_runtime_contract::trap::text::BYTES_TENSOR_LENGTH_MISMATCH,
        ));
    }
    writer.write(&format!(
        " }}; out := make([]{element_go}, len(src)/{width}); for i := range out {{ out[i] = "
    ));
    if let Some(reader) = layout.reader {
        let raw = format!("{order}.{reader}(src[i*{width}:])");
        if let Some(float) = layout.float_from_bits {
            writer.write(&format!("math.{float}({raw})"));
        } else {
            writer.write(&format!("{element_go}({raw})"));
        }
    } else {
        writer.write(&format!("{element_go}(src[i])"));
    }
    writer.write(&format!(" }}; return {tensor_go}{{}}.Strue(out, shape)"));
    writer.write(if error_exit { ", nil }()" } else { " }()" });
    Ok(())
}

/// A tensor element of the bytes-to-tensor decode with no Go byte layout.
pub(in crate::expr) fn bytes_tensor_element_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "list<b8> to tensor conversio needs a sized numeric element".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_list_b8_to_tensor_element_unsupported",
        )],
    )
}

/// A wider-than-byte tensor element with no `via le|be` clause.
pub(in crate::expr) fn bytes_tensor_endian_hint_missing() -> CodegenError {
    CodegenError::not_yet(
        "list<b8> to tensor conversio requires a via le|be clause".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_list_b8_to_tensor_endian_hint_missing",
        )],
    )
}

/// Flatten in logical row-major order (including tensor views), then write
/// each cell in the requested order. One byte never needs an endian clause.
pub(in crate::expr) fn generate_tensor_bytes(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    element: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = |reason| {
        CodegenError::not_yet(
            format!("tensor to list<b8> conversion {reason}"),
            vec![DiagnosticArg::new(
                "issue",
                "go_tensor_to_list_b8_unsupported",
            )],
        )
    };
    let Some((width, carrier, float)) = bits_list_element_layout(codegen, element) else {
        return Err(unsupported("needs a fixed-width byte layout"));
    };
    let hint = endian_hint(codegen, params);
    if width > 1 && hint.is_none() {
        return Err(unsupported(
            "requires via le or via be for multi-byte elements",
        ));
    }
    let order = match hint {
        Some(EndianHint::Be) => "binary.BigEndian",
        _ => "binary.LittleEndian",
    };
    writer.write("func() []byte { src := (");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ").Planata(); out := make([]byte, len(src)*{width}); "
    ));
    if width == 1 {
        writer.write("for i, value := range src { out[i] = byte(value) }");
    } else {
        let bits = width * 8;
        let raw = float.map_or_else(
            || format!("{carrier}(value)"),
            |f| format!("math.{f}bits(value)"),
        );
        writer.write(&format!(
            "for i, value := range src {{ {order}.PutUint{bits}(out[i*{width}:], {raw}) }}"
        ));
    }
    writer.write("; return out }()");
    Ok(())
}

pub(crate) fn wide_bits_text_pair(
    source: &Type,
    target: &Type,
    types: &TypeTable,
) -> Option<(radix_types::BitsWidth, bool)> {
    use radix_types::BitsWidth;
    let view = |ty| normalize_receiver_type(ty, types);
    let (element, decode) = match (view(source), view(target)) {
        (Type::Array(element), Type::Primitive(Primitive::String)) => (*element, true),
        (Type::Primitive(Primitive::String), Type::Array(element)) => (*element, false),
        _ => return None,
    };
    match view(types.get(element)) {
        Type::Bits(width @ (BitsWidth::B16 | BitsWidth::B32)) => Some((*width, decode)),
        _ => None,
    }
}

pub(in crate::expr) fn generate_wide_bits_text(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some((width, decode)) = normalized_source_type(source, codegen.types)
        .and_then(|ty| wide_bits_text_pair(ty, codegen.types.get(target), codegen.types))
    else {
        return Ok(false);
    };
    let utf16 = width == radix_types::BitsWidth::B16;
    if !decode {
        writer.write(if utf16 { "utf16.Encode([]rune(" } else { "func(s string) []uint32 { out := make([]uint32, 0, utf8.RuneCountInString(s)); for _, r := range s { out = append(out, uint32(r)) }; return out }(" });
        generate_expr(codegen, source, writer)?;
        writer.write(if utf16 { "))" } else { ")" });
        return Ok(true);
    }
    let loud = recovery.is_none() && super::loud_error_exit(codegen, source)?;
    writer.write(if loud {
        "func() (string, error) { src := "
    } else {
        "func() string { src := "
    });
    generate_expr(codegen, source, writer)?;
    // Reject malformed surrogates before Decode can replace them. U+FFFD
    // itself is a valid scalar, so looking for it after decoding is wrong.
    writer.write(if utf16 {
        "; for i := 0; i < len(src); i++ { u := src[i]; if u < 0xd800 || u > 0xdfff { continue }; if u <= 0xdbff && i+1 < len(src) && src[i+1] >= 0xdc00 && src[i+1] <= 0xdfff { i++; continue }; "
    } else {
        "; out := make([]rune, len(src)); for i, u := range src { if utf8.ValidRune(rune(u)) { out[i] = rune(u); continue }; "
    });
    let message = "bits list to text conversion failed";
    if loud {
        writer.write(&format!("return \"\", fmt.Errorf({message:?})"));
    } else {
        generate_conversion_failure_result(codegen, recovery, writer, message)?;
    }
    writer.write(if utf16 {
        " }; return string(utf16.Decode(src))"
    } else {
        " }; return string(out)"
    });
    writer.write(if loud { ", nil }()" } else { " }()" });
    Ok(true)
}

/// `sized scalar ↦ bytes<N>` is not emitted by Go codegen.
pub(in crate::expr) fn scalar_octeti_conversio_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "scalar to bounded list<b8> conversio is not emitted by Go codegen".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_scalar_octeti_conversio_unsupported",
        )],
    )
}

pub(in crate::expr) fn octeti_endian_width_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "list<b8> endian conversio requires i16/i32/i64/u16/u32/u64/f32/f64".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "octeti_endian_width_unsupported",
        )],
    )
}

/// `W ↦ bytes<N> via be|le`: the value written into an exact-width byte
/// buffer in the byte order of the hint through `encoding/binary` (and `math`
/// for the float bit pattern). The checker fixes `N` to the source width.
pub(in crate::expr) fn generate_scalar_octeti_write(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(scalar_octeti_conversio_unsupported());
    };
    let order = match hint {
        EndianHint::Be => "binary.BigEndian",
        EndianHint::Le => "binary.LittleEndian",
    };
    let Some(Type::SizedNumeric(kind, width)) = normalized_source_type(source, codegen.types)
    else {
        return Err(scalar_octeti_conversio_unsupported());
    };
    let (put, nbytes, bits) = match (kind, width) {
        (Primitive::Int, _) => match endian_width_go(*width) {
            Some((go_ty, method, nbytes, _)) => (method, nbytes, format!("{go_ty}(v)")),
            None => return Err(scalar_octeti_conversio_unsupported()),
        },
        (_, radix_types::NumericWidth::F32) => ("Uint32", 4, "math.Float32bits(v)".to_owned()),
        (_, radix_types::NumericWidth::F64) => ("Uint64", 8, "math.Float64bits(v)".to_owned()),
        _ => return Err(scalar_octeti_conversio_unsupported()),
    };
    let unsigned = match nbytes {
        2 => "uint16",
        4 => "uint32",
        _ => "uint64",
    };
    let bits = if bits.starts_with("math.") {
        bits
    } else {
        format!("{unsigned}(v)")
    };
    writer.write("func() []byte { v := ");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        "; b := make([]byte, {nbytes}); {order}.Put{put}(b, {bits}); return b }}()"
    ));
    Ok(())
}

/// Encode each numeric lane into the exact-width bounded byte carrier.
///
/// The vector carrier is not a Go slice: materialize its lanes with `AdLista`
/// before inspecting their length or encoding them. The semantic pass has
/// already checked that the byte capacity is the vector width times the lane
/// width; repeat that check here so direct emitter callers fail closed too.
pub(in crate::expr) fn generate_vector_octeti_write(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(vector_octeti_conversio_unsupported());
    };
    let Some(Type::Vector(element, vector_width)) = normalized_source_type(source, codegen.types)
    else {
        return Err(vector_octeti_conversio_unsupported());
    };
    let Type::SizedNumeric(Primitive::Int, lane_width) =
        normalize_receiver_type(codegen.types.get(*element), codegen.types)
    else {
        return Err(vector_octeti_conversio_unsupported());
    };
    let (lane_type, put, lane_bytes) = match lane_width {
        radix_types::NumericWidth::U16 => ("uint16", "Uint16", 2_u64),
        radix_types::NumericWidth::U32 => ("uint32", "Uint32", 4_u64),
        _ => return Err(vector_octeti_conversio_unsupported()),
    };
    let Some(lanes) = types::literal_vector_width(codegen, *vector_width) else {
        return Err(vector_octeti_conversio_unsupported());
    };
    let Type::BoundedBytes { capacity } =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return Err(vector_octeti_conversio_unsupported());
    };
    let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
        return Err(vector_octeti_conversio_unsupported());
    };
    if u64::from(lanes).checked_mul(lane_bytes) != Some(*capacity) {
        return Err(vector_octeti_conversio_unsupported());
    }
    let order = match hint {
        EndianHint::Be => "binary.BigEndian",
        EndianHint::Le => "binary.LittleEndian",
    };

    writer.write("func() []byte { __lanes := (");
    generate_expr(codegen, source, writer)?;
    writer.write(").AdLista(); if len(__lanes) != ");
    writer.write(&lanes.to_string());
    writer.write(" { panic(\"vector width mismatch\") }; __out := make([]byte, 0, len(__lanes) * ");
    writer.write(&lane_bytes.to_string());
    writer.write("); __buf := make([]byte, ");
    writer.write(&lane_bytes.to_string());
    writer.write("); for _, __lane := range __lanes { ");
    writer.write(order);
    writer.write(".Put");
    writer.write(put);
    writer.write("(__buf, ");
    writer.write(lane_type);
    writer.write("(__lane)); __out = append(__out, __buf...) }; return __out }()");
    Ok(())
}

pub(in crate::expr) fn vector_octeti_conversio_unsupported() -> CodegenError {
    CodegenError::not_yet("Go vector to bounded octeti conversio needs a supported lane width, literal width, matching capacity, and endian hint".to_owned(), vec![DiagnosticArg::new(
            "issue",
            "go_vector_octeti_conversio_unsupported",
        )])
}

/// How the endian unpack leaves on a byte-window width mismatch: the inline
/// `⊥` value, the active failure frame's error channel, or a conversion trap.
fn endian_width_exit<'a>(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&'a HirExpression>,
) -> Result<RangeExit<'a>, CodegenError> {
    if recovery.is_some() {
        return Ok(RangeExit::Trap(recovery));
    }
    if super::loud_error_exit(codegen, source)? {
        return Ok(RangeExit::Error);
    }
    Ok(RangeExit::Trap(None))
}

/// `bytes ↦ W via be|le` via `encoding/binary` and `math`.
pub(in crate::expr) fn generate_octeti_endian_fractus_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(octeti_endian_width_unsupported());
    };
    let Type::SizedNumeric(Primitive::Float, width) =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return Err(octeti_endian_width_unsupported());
    };
    let Some((go_ty, method, nbytes)) = endian_width_go_float(*width) else {
        return Err(octeti_endian_width_unsupported());
    };
    let order = match hint {
        EndianHint::Be => "binary.BigEndian",
        EndianHint::Le => "binary.LittleEndian",
    };
    let exit = endian_width_exit(codegen, source, recovery)?;
    exit.write_open(go_ty, writer);
    writer.write(" b := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if len(b) != ");
    writer.write(&nbytes.to_string());
    writer.write(" { ");
    exit.write_failure(
        codegen,
        target,
        radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
        writer,
    )?;
    writer.write(" }; return math.");
    writer.write(method);
    writer.write("(");
    writer.write(order);
    writer.write(".");
    writer.write(if nbytes == 4 { "Uint32" } else { "Uint64" });
    writer.write("(b))");
    exit.write_close(writer);
    Ok(())
}

/// `bytes ↦ W via be|le` via `encoding/binary` BigEndian/LittleEndian.
pub(in crate::expr) fn generate_octeti_endian_numerus_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(octeti_endian_width_unsupported());
    };
    let Type::SizedNumeric(Primitive::Int, width) =
        normalize_receiver_type(codegen.types.get(target), codegen.types)
    else {
        return Err(octeti_endian_width_unsupported());
    };
    let Some((go_ty, method, nbytes, signed)) = endian_width_go(*width) else {
        return Err(octeti_endian_width_unsupported());
    };
    let order = match hint {
        EndianHint::Be => "binary.BigEndian",
        EndianHint::Le => "binary.LittleEndian",
    };
    let exit = endian_width_exit(codegen, source, recovery)?;
    exit.write_open(go_ty, writer);
    writer.write(" b := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if len(b) != ");
    writer.write(&nbytes.to_string());
    writer.write(" { ");
    exit.write_failure(
        codegen,
        target,
        radix_runtime_contract::trap::text::BYTES_ENDIAN_WIDTH_MISMATCH,
        writer,
    )?;
    writer.write(" }; return ");
    if signed {
        writer.write(go_ty);
        writer.write("(");
        writer.write(order);
        writer.write(".");
        writer.write(method);
        writer.write("(b))");
    } else {
        writer.write(order);
        writer.write(".");
        writer.write(method);
        writer.write("(b)");
    }
    exit.write_close(writer);
    Ok(())
}

/// GC-001 U3: emit-time constant fold for literal text→scalar conversions.
///
/// When the operand of a parse-backed conversion is a text-like literal with a
/// known value, the whole parse IIFE collapses to the folded constant (the
/// runtime parse cannot fail). Fail-closed: any non-literal operand, unparseable
/// literal, or non-scalar target keeps the dynamic path.
pub(in crate::expr) fn folded_literal_conversion(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
) -> Option<String> {
    let HirExpressionKind::Literal(lit) = &source.kind else {
        return None;
    };
    let text = match lit {
        HirLiteral::String(sym) => codegen.resolve_symbol(*sym).to_owned(),
        HirLiteral::Ascii(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            radix_lexer::ascii_literal::decode_ascii_literal(raw).ok()?
        }
        _ => return None,
    };
    match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
            let radix: u32 = match radix_parse_base(codegen, params) {
                Some(base) => base.parse().ok()?,
                None => 10,
            };
            let value = i128::from_str_radix(&text, radix).ok()?;
            // A literal outside the cell's range keeps the dynamic parse so
            // the recovery (or the trap) runs instead of a Go constant error.
            let (lo, hi) = match sized_int_parse_width(codegen, target) {
                Some(w) if w.signed => (-(1i128 << (w.bits - 1)), (1i128 << (w.bits - 1)) - 1),
                Some(w) => (0, (1i128 << w.bits) - 1),
                None => (i128::from(i64::MIN), i128::from(i64::MAX)),
            };
            if value < lo || value > hi {
                return None;
            }
            Some(value.to_string())
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            let value: f64 = text.parse().ok()?;
            Some(crate::expr::literal::go_float_literal(value))
        }
        Type::Primitive(Primitive::Bool) => {
            let tokens = codegen.display_tokens();
            if text == tokens.true_ {
                Some("true".to_owned())
            } else if text == tokens.false_ {
                Some("false".to_owned())
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(in crate::expr) fn generate_int_parse_result_expr(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
    go_ty: &str,
    writer: &mut CodeWriter,
) {
    if radix_parse_base(codegen, params).is_some() {
        writer.write(go_ty);
        writer.write("(v)");
    } else {
        writer.write("v");
    }
}

pub(in crate::expr) fn generate_time_parse_iife_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if let Some(fb) = recovery {
        writer.write("func() time.Time { v, err := ");
        generate_parse_call(codegen, source, target, &[], writer)?;
        writer.write("; if err != nil { return ");
        generate_expr(codegen, fb, writer)?;
        writer.write(" }; return ");
        generate_parse_success_value(target, codegen, writer);
        writer.write(" }()");
    } else {
        generate_loud_parse_iife(codegen, source, target, "time.Time", writer)?;
    }
    Ok(())
}

pub(in crate::expr) fn generate_instans_format_expr(
    value_expr: &str,
    ty: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) {
    generate_instans_precision_expr(value_expr, ty, codegen, writer);
    match instans_precision_rank(ty, codegen) {
        radix_types::InstansPrecisionRank::Seconds => writer.write(".Format(time.RFC3339)"),
        radix_types::InstansPrecisionRank::Millis => {
            writer.write(".Format(\"2006-01-02T15:04:05.000Z07:00\")");
        }
        radix_types::InstansPrecisionRank::Micros => {
            writer.write(".Format(\"2006-01-02T15:04:05.000000Z07:00\")");
        }
        radix_types::InstansPrecisionRank::Nanos => {
            writer.write(".Format(\"2006-01-02T15:04:05.000000000Z07:00\")");
        }
    }
}

pub(in crate::expr) fn generate_instans_format_expr_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() string { v := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; return ");
    generate_instans_format_expr("v", ty, codegen, writer);
    writer.write(" }()");
    Ok(())
}

/// Comparison of two instans operands: `≡ ≢ ≅ ≇ ≺ ≻ ≼ ≽`. Go's `time.Time`
/// is a struct (no ordering operators, and `==` also compares the location),
/// so every comparison goes through `Equal`/`Before`/`After`. Both operands
/// are cut to the coarser of their two precisions first, which is the
/// cross-precision rule of the language (`≡` across precisions is rejected by
/// the checker, so it only ever sees one precision).
pub(in crate::expr) fn try_generate_instans_compare(
    codegen: &GoCodegen<'_>,
    op: radix_hir::HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    use radix_hir::HirBinOp as Op;
    use radix_types::InstansPrecisionRank as Rank;
    if !matches!(
        op,
        Op::Eq
            | Op::StrictEq
            | Op::ApproxEq
            | Op::NotEq
            | Op::StrictNotEq
            | Op::ApproxNotEq
            | Op::Lt
            | Op::Gt
            | Op::LtEq
            | Op::GtEq
    ) {
        return Ok(false);
    }
    let instans_ty = |expr: &HirExpression| {
        expr.ty.filter(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(*ty), codegen.types),
                Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
            )
        })
    };
    let (Some(lhs_ty), Some(rhs_ty)) = (instans_ty(lhs), instans_ty(rhs)) else {
        return Ok(false);
    };
    let coarseness = |rank: Rank| match rank {
        Rank::Seconds => 0,
        Rank::Millis => 1,
        Rank::Micros => 2,
        Rank::Nanos => 3,
    };
    let (lhs_rank, rhs_rank) = (
        instans_precision_rank(lhs_ty, codegen),
        instans_precision_rank(rhs_ty, codegen),
    );
    let rank = if coarseness(lhs_rank) <= coarseness(rhs_rank) {
        lhs_rank
    } else {
        rhs_rank
    };
    let cut = match rank {
        Rank::Seconds => ".Truncate(time.Second)",
        Rank::Millis => ".Truncate(time.Millisecond)",
        Rank::Micros => ".Truncate(time.Microsecond)",
        Rank::Nanos => "",
    };
    let operand = |expr: &HirExpression| -> Result<String, CodegenError> {
        let mut text = CodeWriter::new();
        generate_expr(codegen, expr, &mut text)?;
        Ok(format!("{}.UTC(){cut}", text.finish()))
    };
    let (left, right) = (operand(lhs)?, operand(rhs)?);
    let text = match op {
        Op::Eq | Op::StrictEq | Op::ApproxEq => format!("{left}.Equal({right})"),
        Op::NotEq | Op::StrictNotEq | Op::ApproxNotEq => format!("!{left}.Equal({right})"),
        Op::Lt => format!("{left}.Before({right})"),
        Op::Gt => format!("{left}.After({right})"),
        Op::LtEq => format!("!{left}.After({right})"),
        _ => format!("!{left}.Before({right})"),
    };
    writer.write(&format!("({text})"));
    Ok(true)
}

pub(in crate::expr) fn generate_instans_precision_expr_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() time.Time { v := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; return ");
    generate_instans_precision_expr("v", target, codegen, writer);
    writer.write(" }()");
    Ok(())
}

pub(in crate::expr) fn generate_instans_precision_expr(
    value_expr: &str,
    target: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) {
    writer.write(value_expr);
    writer.write(".UTC()");
    match instans_precision_rank(target, codegen) {
        radix_types::InstansPrecisionRank::Seconds => writer.write(".Truncate(time.Second)"),
        radix_types::InstansPrecisionRank::Millis => writer.write(".Truncate(time.Millisecond)"),
        radix_types::InstansPrecisionRank::Micros => writer.write(".Truncate(time.Microsecond)"),
        radix_types::InstansPrecisionRank::Nanos => {}
    }
}

pub(in crate::expr) fn instans_precision_rank(
    target: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
) -> radix_types::InstansPrecisionRank {
    radix_types::effective_instans_precision(codegen.types, target)
        .unwrap_or(radix_types::InstansPrecisionRank::Nanos)
}

pub(in crate::expr) fn generate_strconv_int_iife_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let target = codegen.types.primitive(Primitive::Int);
    // GC-001 U3: literal text→number conversions fold to the constant.
    if let Some(folded) = folded_literal_conversion(codegen, source, target, params) {
        writer.write(&folded);
        return Ok(());
    }
    if let Some(fb) = recovery {
        writer.write("func() int { v, err := ");
        generate_int_parse_call_prefix(codegen, params, None, writer);
        generate_expr(codegen, source, writer)?;
        generate_int_parse_call_suffix(codegen, params, None, writer);
        writer.write("; if err != nil { return ");
        generate_expr(codegen, fb, writer)?;
        writer.write(" }; return ");
        generate_int_parse_result_expr(codegen, params, "int", writer);
        writer.write(" }()");
    } else {
        generate_loud_int_parse_iife(codegen, source, params, "int", writer)?;
    }
    Ok(())
}

pub(in crate::expr) fn generate_strconv_float_iife_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let target = codegen.types.primitive(Primitive::Float);
    // GC-001 U3: literal text→float conversions fold to the constant.
    if let Some(folded) = folded_literal_conversion(codegen, source, target, &[]) {
        writer.write(&folded);
        return Ok(());
    }
    if let Some(fb) = recovery {
        writer.write("func() float64 { v, err := ");
        generate_parse_call(codegen, source, target, &[], writer)?;
        writer.write("; if err != nil { return ");
        generate_expr(codegen, fb, writer)?;
        writer.write(" }; return v }()");
    } else {
        generate_loud_parse_iife(
            codegen,
            source,
            codegen.types.primitive(Primitive::Float),
            "float64",
            writer,
        )?;
    }
    Ok(())
}

pub(in crate::expr) fn generate_bool_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    match normalized_source_type(source, codegen.types) {
        Some(Type::Primitive(Primitive::String | Primitive::Ascii)) => {
            let target = codegen.types.primitive(Primitive::Bool);
            if let Some(folded) = folded_literal_conversion(codegen, source, target, &[]) {
                writer.write(&folded);
                return Ok(());
            }
            let tokens = codegen.display_tokens();
            writer.write("func() bool { v := fmt.Sprint(");
            generate_expr(codegen, source, writer)?;
            writer.write("); switch v { case ");
            writer.write(&crate::go_string_literal(&tokens.true_));
            writer.write(": return true; case ");
            writer.write(&crate::go_string_literal(&tokens.false_));
            writer.write(": return false }; ");
            if let Some(recovery) = recovery {
                writer.write("return ");
                generate_expr(codegen, recovery, writer)?;
            } else {
                writer.write(&crate::trap_form::conversion_fail(
                    codegen,
                    "text to bool conversion failed",
                ));
            }
            writer.write(" }()");
            Ok(())
        }
        _ if source_uses_faber_bool_truthiness(source, codegen) => {
            generate_bool_conversion_expr(codegen, source, writer)
        }
        _ => generate_strconv_bool_iife_from_expr(codegen, source, writer, recovery),
    }
}

pub(in crate::expr) fn generate_strconv_bool_iife_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let target = codegen.types.primitive(Primitive::Bool);
    // GC-001 U3: literal text→bivalens conversions fold to the constant.
    if let Some(folded) = folded_literal_conversion(codegen, source, target, &[]) {
        writer.write(&folded);
        return Ok(());
    }
    if let Some(fb) = recovery {
        writer.write("func() bool { v, err := ");
        generate_parse_call(codegen, source, target, &[], writer)?;
        writer.write("; if err != nil { return ");
        generate_expr(codegen, fb, writer)?;
        writer.write(" }; return v }()");
    } else {
        generate_loud_parse_iife(
            codegen,
            source,
            codegen.types.primitive(Primitive::Bool),
            "bool",
            writer,
        )?;
    }
    Ok(())
}
