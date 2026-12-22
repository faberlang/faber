#![allow(clippy::wildcard_imports)]
use super::*;

pub(in crate::expr) fn generate_typed_value_conversion(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    source_ty: radix_types::TypeId,
    target_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_go = types::type_to_go(codegen, source_ty)?;
    let target_go = types::type_to_go(codegen, target_ty)?;
    let source_type = normalize_receiver_type(codegen.types.get(source_ty), codegen.types);
    let target_type = normalize_receiver_type(codegen.types.get(target_ty), codegen.types);
    if matches!(target_type, Type::ModularWord(_) | Type::SaturatingWord(_))
        && matches!(source_type, Type::SizedNumeric(Primitive::Int, width) if width.is_decimal())
    {
        return exact::generate_word_from_decimal_value(codegen, value_expr, target_ty, writer);
    }
    if source_go == target_go {
        writer.write(value_expr);
        return Ok(());
    }
    if super::inf::is_inf_type(codegen, source_ty) || super::inf::is_inf_type(codegen, target_ty) {
        return generate_inf_element_conversion(codegen, value_expr, source_ty, target_ty, writer);
    }

    if matches!(target_type, Type::ModularWord(_) | Type::SaturatingWord(_)) {
        if let Some(signed) = integer_source_signed(source_type) {
            return exact::generate_word_from_integer_value(
                codegen, value_expr, target_ty, signed, writer,
            );
        }
        if matches!(
            source_type,
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
        ) {
            return generate_typed_float_to_word_conversion(codegen, value_expr, target_ty, writer);
        }
    }

    let source_is_numeric = matches!(
        source_type,
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    );
    let target_is_numeric = matches!(
        target_type,
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    );
    // A narrowing integer element store checks its value before the cast:
    // the runner reports the store failure, never the wrapping conversion.
    if let Some((source_width, target_width)) =
        radix_types::numeric_width::checked_integer_conversio(codegen.types, source_ty, target_ty)
    {
        let (lower, upper) =
            radix_types::NumericWidth::checked_integer_guards(source_width, target_width);
        let guards: Vec<String> = lower
            .map(|lo| format!("v < {lo}"))
            .into_iter()
            .chain(upper.map(|hi| format!("v > {hi}")))
            .collect();
        if !guards.is_empty() {
            let trap = crate::trap_form::conversion_fail(
                codegen,
                &format!(
                    "does not fit in `{}` (collection element)",
                    target_width.rust_type()
                ),
            );
            writer.write("func() ");
            writer.write(&target_go);
            writer.write(" { var v ");
            writer.write(&source_go);
            writer.write(" = ");
            writer.write(value_expr);
            writer.write("; if ");
            writer.write(&guards.join(" || "));
            writer.write(" { ");
            writer.write(&trap);
            writer.write(" }; return ");
            writer.write(&target_go);
            writer.write("(v) }()");
            return Ok(());
        }
    }
    // A raw-bits element crosses to an integer of the same carrier family by
    // a plain cast.
    if (source_is_numeric && target_is_numeric)
        || bits_integer_conversio(codegen.types, source_ty, target_ty)
    {
        writer.write(&target_go);
        writer.write("(");
        writer.write(value_expr);
        writer.write(")");
        return Ok(());
    }

    generate_value_conversion(codegen, value_expr, target_ty, writer)
}

pub(in crate::expr) fn integer_source_signed(ty: &Type) -> Option<bool> {
    match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(true),
        Type::Primitive(Primitive::Unsigned) => Some(false),
        Type::SizedNumeric(Primitive::Int, width)
            if !width.is_decimal() && !width.is_unbounded() =>
        {
            Some(width.is_signed_int())
        }
        Type::ModularWord(width) | Type::SaturatingWord(width) => Some(width.is_signed_int()),
        _ => None,
    }
}

pub(in crate::expr) fn generate_typed_float_to_word_conversion(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = exact::shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "word conversion target is not an integer word".to_owned(),
        args: Vec::new(),
    })?;
    let go_ty = types::type_to_go(codegen, target)?;
    let trap = crate::trap_form::conversion_fail(
        codegen,
        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
    );
    writer.write(&format!("func() {go_ty} {{ v := math.Trunc(float64({value_expr})); if math.IsNaN(v) || math.IsInf(v, 0) {{ {trap} }}; return "));
    write_policy_word_float_result(codegen, "v", target, shape, writer)?;
    writer.write(" }()");
    Ok(())
}

pub(in crate::expr) fn write_policy_word_float_result(
    codegen: &GoCodegen<'_>,
    value: &str,
    target: radix_types::TypeId,
    shape: exact::IntShape,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    let bits = match shape.width {
        radix_types::NumericWidth::I8 | radix_types::NumericWidth::U8 => 8,
        radix_types::NumericWidth::I16 | radix_types::NumericWidth::U16 => 16,
        radix_types::NumericWidth::I32 | radix_types::NumericWidth::U32 => 32,
        radix_types::NumericWidth::I64 | radix_types::NumericWidth::U64 => 64,
        _ => {
            return Err(CodegenError {
                message: "word conversion target has no integer width".to_owned(),
                args: Vec::new(),
            });
        }
    };
    match shape.policy {
        exact::Policy::Wrapping => {
            writer.write(&format!("func() {go_ty} {{ r := math.Mod({value}, math.Ldexp(1, {bits})); if r < 0 {{ r += math.Ldexp(1, {bits}) }}; "));
            if bits == 64 {
                writer.write(&format!("var u uint64; if r >= 9223372036854775808 {{ u = uint64(r - 9223372036854775808) | (uint64(1) << 63) }} else {{ u = uint64(r) }}; return {go_ty}(u) }}()"));
            } else {
                writer.write(&format!("return {go_ty}(uint64(r)) }}()"));
            }
        }
        exact::Policy::Saturating if shape.signed() => {
            let (lo, hi) = shape.width.integer_range().ok_or_else(|| CodegenError {
                message: "word conversion target has no integer range".to_owned(),
                args: Vec::new(),
            })?;
            let half = bits - 1;
            writer.write(&format!("func() {go_ty} {{ if {value} < -math.Ldexp(1, {half}) {{ return {go_ty}({lo}) }}; if {value} >= math.Ldexp(1, {half}) {{ return {go_ty}({hi}) }}; return {go_ty}({value}) }}()"));
        }
        exact::Policy::Saturating => {
            let max = shape.width.unsigned_max().ok_or_else(|| CodegenError {
                message: "word conversion target has no unsigned maximum".to_owned(),
                args: Vec::new(),
            })?;
            writer.write(&format!("func() {go_ty} {{ if {value} < 0 {{ return 0 }}; if {value} >= math.Ldexp(1, {bits}) {{ return {go_ty}({max}) }}; return {go_ty}({value}) }}()"));
        }
        exact::Policy::Trapping => {
            return Err(CodegenError {
                message: "float conversion target is not a nontrapping word".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

pub(in crate::expr) fn generate_float_to_word_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    rounding: Option<Rounding>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = exact::shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "word conversion target is not an integer word".to_owned(),
        args: Vec::new(),
    })?;
    let go_ty = types::type_to_go(codegen, target)?;
    let exit = RangeExit::Trap(recovery);
    exit.write_open(&go_ty, writer);
    writer.write(&format!(
        " v := {}(float64(",
        rounding.map_or("math.Trunc", Rounding::go_fn)
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(")); if math.IsNaN(v) || math.IsInf(v, 0) { ");
    exit.write_failure(
        codegen,
        target,
        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
        writer,
    )?;
    writer.write(" }; return ");
    write_policy_word_float_result(codegen, "v", target, shape, writer)?;
    exit.write_close(writer);
    Ok(())
}

pub(in crate::expr) fn target_is_word(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::ModularWord(_) | Type::SaturatingWord(_)
    )
}

/// One collection element crossing the `inf` boundary (`list`/`copia`/`tabula`
/// element and `value` element conversions). A `*big.Int` is not a numeric Go
/// conversion target, so each row is explicit: a dynamic value or an integer
/// lifts exactly into `inf`; an `inf` renders to text or rides a dynamic
/// carrier as it is; every other row fails closed by name.
pub(in crate::expr) fn generate_inf_element_conversion(
    codegen: &GoCodegen<'_>,
    value_expr: &str,
    source_ty: radix_types::TypeId,
    target_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source = normalize_receiver_type(codegen.types.get(source_ty), codegen.types);
    let target = normalize_receiver_type(codegen.types.get(target_ty), codegen.types);
    if super::inf::is_inf_type(codegen, target_ty) {
        match source {
            Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown) => {
                writer.write(&format!(
                    "func() *big.Int {{ v, ok := {}({value_expr}); if !ok {{ {} }}; return v }}()",
                    codegen.rt_helper(&INF_FROM_VALOR)?,
                    crate::trap_form::conversion_fail(
                        codegen,
                        "value to integer conversion failed"
                    )
                ));
                return Ok(());
            }
            _ => {
                if let Some(shape) = exact::shape_of_type_id(codegen, source_ty) {
                    let (lift, cast) = if shape.signed() {
                        (&INF_I, "int64(")
                    } else {
                        (&INF_U, "uint64(")
                    };
                    writer.write(&format!("{}({cast}", codegen.rt_helper(lift)?));
                    writer.write(value_expr);
                    writer.write("))");
                    return Ok(());
                }
            }
        }
        return Err(super::inf_not_yet(
            "an element conversion into `inf` from this source type",
        ));
    }
    match target {
        Type::Primitive(Primitive::String) => {
            writer.write(&format!("{}({value_expr})", codegen.rt_helper(&INF_STR)?));
            Ok(())
        }
        Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown) => {
            writer.write(value_expr);
            Ok(())
        }
        _ => Err(super::inf_not_yet(
            "an element conversion out of `inf` to this target type",
        )),
    }
}

/// A set element or map key of `inf` is a decimal-string Go key, not the
/// `*big.Int` these conversions declare; they fail closed by name.
pub(in crate::expr) fn reject_inf_key(
    codegen: &GoCodegen<'_>,
    key_ty: radix_types::TypeId,
) -> Result<(), CodegenError> {
    if super::is_inf_key(codegen, key_ty) {
        return Err(super::inf_not_yet("a collection conversion keyed by `inf`"));
    }
    Ok(())
}

pub(in crate::expr) fn generate_tensor_sparsa_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = normalized_source_type(source, codegen.types) else {
        return Ok(false);
    };
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);

    match (source_ty, target_ty) {
        (Type::Tensor(_, _), Type::Sparse(_, _)) => {
            writer.write(&codegen.rt_helper(&TENSOR_TO_SPARSA)?);
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(true)
        }
        (Type::Sparse(_, _), Type::Tensor(_, _)) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").Densata()");
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn source_is_sermo(source: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(&source.kind, HirExpressionKind::Route { .. })
        || matches!(
            source.ty.map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Struct(def_id)) if codegen.resolve_def(*def_id) == "sermo"
        )
}

pub(in crate::expr) fn generate_struct_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    def_id: radix_hir::DefId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let graph = genus_decode_graph(codegen, target)?;
    // A cycle with no optional edge anywhere on it has no payload that could
    // terminate the decode, so it stays a named refusal.
    if super::recursive_decode_graph::has_mandatory_cycle(&graph.edges, graph.root) {
        return Err(CodegenError::not_yet(
            "Go cannot decode a recursive genus from a dynamic value".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_recursive_genus_decode_unsupported",
            )],
        ));
    }
    let go_ty = types::type_to_go(codegen, target)?;
    let fields = codegen.struct_fields(def_id).ok_or_else(|| CodegenError {
        message: "Go decode target is missing field metadata".to_owned(),
        args: Vec::new(),
    })?;

    let loud = write_genus_loud_open(codegen, source, recovery, &go_ty, writer);
    // JSON fields use dynamic kind checks; valor fields retain their static
    // conversion rules, including parsing textual scalar values.
    let strict_json = matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Json))
    );
    let mut decoder_indices =
        super::recursive_decode_graph::nodes_on_cycles(&graph.edges, graph.root);
    if decoder_indices.is_empty() {
        // The value→struct decoder shell lives in the runtime (`rt.ValorStruct`);
        // the type-specific field extraction stays at the call site as the decode
        // callback. A genus that never names itself needs no named decoder.
        let scope = ValorDecodeScope::root(strict_json, loud);
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { out, ok := ");
        writer.write(&codegen.rt_helper(&VALOR_STRUCT)?);
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(", func(m map[string]any) ");
        writer.write(&go_ty);
        // A genus is `*T`: the decoder fills a fresh allocation.
        writer.write(&format!(
            " {{ out := &{}{{}}; ",
            go_ty.strip_prefix('*').unwrap_or(&go_ty)
        ));
        for field in fields {
            generate_struct_field_from_valor_map(
                codegen, def_id, *field, recovery, &scope, writer,
            )?;
        }
        writer.write("return out }); if !ok { ");
        generate_genus_failure_result(codegen, recovery, loud, writer)?;
        writer.write(" }; return out }()");
        write_valor_loud_close(loud, writer);
        return Ok(());
    }

    // A recursive genus decodes through named, reusable per-genus functions
    // held in function values, so a payload that names the genus again calls
    // the decoder instead of expanding it, and terminates on a missing or
    // `null` optional field. The root joins the set so its call site is one
    // shape and every decoder sees the same failure channel.
    if !decoder_indices.contains(&graph.root) {
        decoder_indices.push(graph.root);
    }
    let mut decoders = Vec::with_capacity(decoder_indices.len());
    for (position, &index) in decoder_indices.iter().enumerate() {
        let node = &graph.nodes[index];
        decoders.push((node.def_id, node.ty, format!("radixRecordDecode{position}")));
    }
    let decoder_names: Vec<(radix_hir::DefId, String)> = decoders
        .iter()
        .map(|(def_id, _, name)| (*def_id, name.clone()))
        .collect();

    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { ");
    for (_, ty, name) in &decoders {
        writer.write(&format!(
            "var {name} func(any) ({}, bool); ",
            types::type_to_go(codegen, *ty)?
        ));
    }
    for (genus_def, ty, name) in &decoders {
        generate_genus_decoder(
            codegen,
            *genus_def,
            *ty,
            name,
            recovery,
            &decoder_names,
            strict_json,
            writer,
        )?;
        writer.write("; ");
    }
    let root_name = decoders
        .iter()
        .find(|(def_id, _, _)| *def_id == graph.nodes[graph.root].def_id)
        .map(|(_, _, name)| name.clone())
        .ok_or_else(|| CodegenError {
            message: "Go decode target has no decoder".to_owned(),
            args: Vec::new(),
        })?;
    writer.write(&format!("out, ok := {root_name}("));
    generate_expr(codegen, source, writer)?;
    writer.write("); if !ok { ");
    generate_genus_failure_result(codegen, recovery, loud, writer)?;
    writer.write(" }; return out }()");
    write_valor_loud_close(loud, writer);
    Ok(())
}

/// The genus a declared field type names once its wrappers are peeled: an
/// alias, an access marker, an `option`, or a nullable union all decode as the
/// bare genus they name, so the recursive-decode refusal and the field decode
/// see the same target.
fn peel_genus_field_wrappers(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> radix_types::TypeId {
    match codegen.types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => peel_genus_field_wrappers(codegen, *inner),
        _ => match codegen.types.nullable_inner(ty) {
            Some(inner) => peel_genus_field_wrappers(codegen, inner),
            None => ty,
        },
    }
}

/// Whether a declared field type admits `none` as a value, so a JSON `null`
/// payload belongs in the field's nil slot instead of the failure arm.
fn field_admits_null(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    match codegen.types.get(ty) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => field_admits_null(codegen, *inner),
        _ => codegen.types.nullable_inner(ty).is_some(),
    }
}

/// One genus the decode path reaches, with the wrapped type it was reached
/// through and the genera its fields name.
struct GenusDecodeNode {
    def_id: radix_hir::DefId,
    ty: radix_types::TypeId,
}

struct GenusDecodeGraph {
    nodes: Vec<GenusDecodeNode>,
    /// `edges[node]` holds `(target, admits_absence)` pairs: a field that can
    /// be absent (`sponte` or `∪ none`) is a terminating break for a cycle.
    edges: Vec<Vec<(usize, bool)>>,
    root: usize,
}

/// Collect every genus the dynamic decode of `root_ty` walks.
fn genus_decode_graph(
    codegen: &GoCodegen<'_>,
    root_ty: radix_types::TypeId,
) -> Result<GenusDecodeGraph, CodegenError> {
    let mut graph = GenusDecodeGraph {
        nodes: Vec::new(),
        edges: Vec::new(),
        root: 0,
    };
    let genus = peel_genus_field_wrappers(codegen, root_ty);
    graph.root = genus_decode_node(codegen, genus, &mut graph)?;
    Ok(graph)
}

fn genus_decode_node(
    codegen: &GoCodegen<'_>,
    genus: radix_types::TypeId,
    graph: &mut GenusDecodeGraph,
) -> Result<usize, CodegenError> {
    let def_id = target_struct_def_id(genus, codegen).ok_or_else(|| CodegenError {
        message: "Go decode target is missing its definition id".to_owned(),
        args: Vec::new(),
    })?;
    if let Some(index) = graph.nodes.iter().position(|node| node.def_id == def_id) {
        return Ok(index);
    }
    let index = graph.nodes.len();
    graph.nodes.push(GenusDecodeNode { def_id, ty: genus });
    graph.edges.push(Vec::new());
    let fields = codegen.struct_fields(def_id).ok_or_else(|| CodegenError {
        message: "Go decode target is missing field metadata".to_owned(),
        args: Vec::new(),
    })?;
    let mut successors = Vec::new();
    for field in fields {
        let field_ty = codegen
            .struct_field_type(def_id, *field)
            .ok_or_else(|| CodegenError {
                message: "Go struct conversio field is missing type metadata".to_owned(),
                args: Vec::new(),
            })?;
        // A collection can be empty, so a cycle through its elements has a
        // finite payload even when the collection field itself is required.
        let mut field_genus = peel_genus_field_wrappers(codegen, field_ty);
        let mut collection = false;
        loop {
            match normalize_receiver_type(codegen.types.get(field_genus), codegen.types) {
                Type::Array(inner) | Type::Map(_, inner) => {
                    collection = true;
                    field_genus = peel_genus_field_wrappers(codegen, *inner);
                }
                _ => break,
            }
        }
        if target_struct_def_id(field_genus, codegen).is_none() {
            continue;
        }
        let target = genus_decode_node(codegen, field_genus, graph)?;
        let admits_absence = collection
            || codegen.struct_field_is_sponte(def_id, *field)
            || field_admits_null(codegen, field_ty);
        successors.push((target, admits_absence));
    }
    graph.edges[index] = successors;
    Ok(index)
}

/// One named genus decoder: it answers `(nil, false)` on any failure so the
/// root call site routes the whole record through its own recovery arm.
fn generate_genus_decoder(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    genus_ty: radix_types::TypeId,
    name: &str,
    recovery: Option<&HirExpression>,
    decoders: &[(radix_hir::DefId, String)],
    strict_json: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, genus_ty)?;
    let bare = go_ty.strip_prefix('*').unwrap_or(&go_ty).to_owned();
    let fields = codegen.struct_fields(def_id).ok_or_else(|| CodegenError {
        message: "Go decode target is missing field metadata".to_owned(),
        args: Vec::new(),
    })?;
    writer.write(&format!(
        "{name} = func(value any) ({go_ty}, bool) {{ if typed, ok := value.({go_ty}); ok {{ return typed, true }}; out := &{bare}{{}}; m, ok := value.(map[string]any); if !ok {{ return nil, false }}; "
    ));
    let scope = ValorDecodeScope::decoder_body(decoders.to_vec(), strict_json);
    for field in fields {
        generate_struct_field_from_valor_map(codegen, def_id, *field, recovery, &scope, writer)?;
    }
    writer.write("return out, true }");
    Ok(())
}

fn decode_failure(
    codegen: &GoCodegen<'_>,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if scope.in_decoder() {
        writer.write("return nil, false");
        return Ok(());
    }
    generate_genus_failure_result(codegen, recovery, scope.loud, writer)
}

// A local panic type confines the failable boundary to this decoder's own
// failures; traps and panics from evaluated expressions pass through intact.
fn write_genus_loud_open(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    go_ty: &str,
    writer: &mut CodeWriter,
) -> bool {
    if recovery.is_some() || !codegen.take_loud_exit(source) {
        return false;
    }
    writer.write(&format!(
        "func() (res {go_ty}, err error) {{ type radixRecordDecodeFailure struct {{ message string }}; defer func() {{ if r := recover(); r != nil {{ if failure, ok := r.(radixRecordDecodeFailure); ok {{ err = fmt.Errorf(\"%s\", failure.message) }} else {{ panic(r) }} }} }}(); return "
    ));
    true
}

fn generate_genus_failure_result(
    codegen: &GoCodegen<'_>,
    recovery: Option<&HirExpression>,
    loud: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let message = "value to record conversion failed";
    if recovery.is_some() {
        generate_conversion_failure_result(codegen, recovery, writer, message)
    } else if loud {
        writer.write(&format!(
            "panic(radixRecordDecodeFailure{{message: {message:?}}})"
        ));
        Ok(())
    } else {
        writer.write(&crate::trap_form::conversion_fail(codegen, message));
        Ok(())
    }
}

/// Go names a valor decode writes through. The root decode uses the bare
/// `out`/`m`/`value`; a nested genus takes a depth suffix so its block declares
/// its own names while a failed field still `return`s the enclosing
/// conversion's recovery.
pub(in crate::expr) struct ValorDecodeScope {
    out: String,
    map: String,
    value: String,
    depth: usize,
    /// Whether this scope is inside a named genus decoder, whose failure
    /// channel is `(nil, false)` for the root call site's recovery arm.
    in_decoder: bool,
    strict_json: bool,
    loud: bool,
    /// The named decoders of this conversion, keyed by genus definition: a
    /// recursive genus field calls its decoder instead of expanding it.
    decoders: Vec<(radix_hir::DefId, String)>,
}

impl ValorDecodeScope {
    fn root(strict_json: bool, loud: bool) -> Self {
        Self {
            out: "out".to_owned(),
            map: "m".to_owned(),
            value: "value".to_owned(),
            depth: 0,
            in_decoder: false,
            strict_json,
            loud,
            decoders: Vec::new(),
        }
    }

    fn decoder_body(decoders: Vec<(radix_hir::DefId, String)>, strict_json: bool) -> Self {
        Self {
            in_decoder: true,
            decoders,
            ..Self::root(strict_json, false)
        }
    }

    fn in_decoder(&self) -> bool {
        self.in_decoder
    }

    /// The named decoder for `def_id`, when this conversion emits one.
    fn decoder(&self, def_id: radix_hir::DefId) -> Option<&str> {
        self.decoders
            .iter()
            .find(|(candidate, _)| *candidate == def_id)
            .map(|(_, name)| name.as_str())
    }

    /// The binding one field of this scope decodes into.
    fn field_binding(&self) -> String {
        if self.depth == 0 {
            "converted".to_owned()
        } else {
            format!("converted{}", self.depth)
        }
    }

    /// The scope a nested genus record decodes into: `out` is the enclosing
    /// field's binding, which the nested field extraction fills.
    fn nested(&self, out: String) -> Self {
        let depth = self.depth + 1;
        Self {
            out,
            map: format!("m{depth}"),
            value: format!("value{depth}"),
            depth,
            in_decoder: self.in_decoder,
            strict_json: self.strict_json,
            loud: self.loud,
            decoders: self.decoders.clone(),
        }
    }
}

pub(in crate::expr) fn generate_struct_field_from_valor_map(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    field: radix_lexer::Symbol,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let field_ty = codegen
        .struct_field_type(def_id, field)
        .ok_or_else(|| CodegenError {
            message: "Go struct conversio field is missing type metadata".to_owned(),
            args: Vec::new(),
        })?;
    let source_name = codegen.resolve_symbol(field);
    let wire_key = codegen
        .struct_json_wire_key(def_id, field)
        .unwrap_or(source_name);
    let go_field = capitalize(source_name);
    let sponte = codegen.struct_field_is_sponte(def_id, field);
    // A genus carrier is already `*T`, so `sponte` adds the pointer only for a
    // value carrier (`decl.rs` omits the extra `*` for a genus field). A
    // nullable genus field keeps its own nil slot, so `null` and an absent key
    // take `none` instead of a wrong-kind failure.
    let indirect = sponte && !types::is_genus_pointer(codegen, field_ty);
    let null_to_none = !indirect && (sponte || field_admits_null(codegen, field_ty));

    writer.write(&format!("if {}, ok := {}[", scope.value, scope.map));
    writer.write(&crate::expr::literal::go_quote(wire_key));
    writer.write("]; ok { ");
    generate_dynamic_struct_field_assignment(
        codegen,
        &go_field,
        field_ty,
        indirect,
        null_to_none,
        recovery,
        scope,
        writer,
    )?;
    writer.write(" } else { ");
    if let Some(default) = codegen.struct_field_default(def_id, field) {
        writer.write(&scope.out);
        writer.write(".");
        writer.write(&go_field);
        writer.write(" = ");
        if sponte {
            generate_option_wrapped_expr(codegen, default, field_ty, writer)?;
        } else {
            generate_expr_for_go_type(codegen, default, field_ty, writer)?;
        }
    } else if sponte {
        writer.write(&scope.out);
        writer.write(".");
        writer.write(&go_field);
        writer.write(" = nil");
    } else if null_to_none && types::is_genus_pointer(codegen, field_ty) {
        writer.write(&scope.out);
        writer.write(".");
        writer.write(&go_field);
        writer.write(" = nil");
    } else if !scope.strict_json
        && let Some(default) = valor_missing_field_default(codegen, field_ty)?
    {
        writer.write(&scope.out);
        writer.write(".");
        writer.write(&go_field);
        writer.write(" = ");
        writer.write(&default);
    } else {
        decode_failure(codegen, recovery, scope, writer)?;
    }
    writer.write(" }; ");
    Ok(())
}

/// The value-genus extraction defaults selected by the MIR runner. Collection
/// values need allocated Go handles so later mutation is safe, not nil zeroes.
pub(in crate::expr) fn valor_missing_field_default(
    codegen: &GoCodegen<'_>,
    field_ty: radix_types::TypeId,
) -> Result<Option<String>, CodegenError> {
    let default = match codegen.types.get(field_ty) {
        Type::Alias(_, resolved) => return valor_missing_field_default(codegen, *resolved),
        Type::Primitive(
            Primitive::Int
            | Primitive::Float
            | Primitive::String
            | Primitive::Ascii
            | Primitive::Bool,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float | Primitive::Bool, _) => {
            types::zero_value_to_go(codegen, field_ty)?
        }
        Type::Array(_) => format!("make({}, 0)", types::type_to_go(codegen, field_ty)?),
        Type::Map(_, _) | Type::Set(_) => {
            format!("make({})", types::type_to_go(codegen, field_ty)?)
        }
        Type::Primitive(Primitive::Bytes) => {
            format!("make({}, 0)", types::type_to_go(codegen, field_ty)?)
        }
        _ => return Ok(None),
    };
    Ok(Some(default))
}

pub(in crate::expr) fn generate_dynamic_struct_field_assignment(
    codegen: &GoCodegen<'_>,
    go_field: &str,
    field_ty: radix_types::TypeId,
    indirect: bool,
    null_to_none: bool,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let binding = scope.field_binding();
    if indirect {
        writer.write(&format!(
            "if {} == nil {{ {}.{} = nil }} else {{ ",
            scope.value, scope.out, go_field
        ));
    }
    generate_dynamic_value_binding(
        codegen,
        &binding,
        field_ty,
        null_to_none,
        recovery,
        scope,
        writer,
    )?;
    writer.write("; ");
    writer.write(&scope.out);
    writer.write(".");
    writer.write(go_field);
    if indirect {
        writer.write(" = &");
        writer.write(&binding);
    } else {
        writer.write(" = ");
        writer.write(&binding);
    }
    if indirect {
        writer.write(" }");
    }
    Ok(())
}

pub(in crate::expr) fn generate_dynamic_value_binding(
    codegen: &GoCodegen<'_>,
    binding: &str,
    target: radix_types::TypeId,
    null_to_none: bool,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let genus = peel_genus_field_wrappers(codegen, target);
    if let Some(def_id) = target_struct_def_id(genus, codegen) {
        return generate_nested_struct_binding(
            codegen,
            binding,
            genus,
            def_id,
            null_to_none,
            recovery,
            scope,
            writer,
        );
    }
    let value = scope.value.as_str();
    let target_type = normalize_receiver_type(codegen.types.get(target), codegen.types);
    if let Type::Option(inner) = target_type {
        // A nullable scalar still decodes its payload. A Go assertion to
        // *T would reject ordinary JSON scalars and JSON null alike.
        let go_ty = types::type_to_go(codegen, target)?;
        let mut payload = *inner;
        while let Type::Option(next) =
            normalize_receiver_type(codegen.types.get(payload), codegen.types)
        {
            payload = *next;
        }
        let inner_binding = format!("{binding}Value");
        writer.write(&format!("var {binding} {go_ty}; if {value} != nil {{ if p, ok := {value}.({go_ty}); ok {{ {binding} = p }} else {{ "));
        generate_dynamic_value_binding(
            codegen,
            &inner_binding,
            payload,
            false,
            recovery,
            scope,
            writer,
        )?;
        // A class payload decodes into its own `*T` binding already; only a
        // value payload takes the address of the decoded cell here.
        let payload_go_ty = types::type_to_go(codegen, payload)?;
        let address = if payload_go_ty.starts_with('*') {
            ""
        } else {
            "&"
        };
        writer.write(&format!("; {binding} = {address}{inner_binding} }} }}"));
        return Ok(());
    }
    // JSON arrays and objects carry untyped elements. Decode each through the
    // same scope and failure channel as a direct field, including recursively
    // nested collections and records; already-typed carriers need no copy.
    // Nullability belongs to each declared slot, not its Go pointer carrier.
    if scope.strict_json {
        match target_type {
            Type::Array(element) => {
                let nested = scope.nested(binding.to_owned());
                let go_ty = types::type_to_go(codegen, target)?;
                writer.write(&format!("{binding}, typed := {value}.({go_ty}); if !typed {{ items, ok := {value}.([]any); if !ok {{ "));
                decode_failure(codegen, recovery, scope, writer)?;
                writer.write(&format!(
                    " }}; {binding} = make({go_ty}, len(items)); for i, {} := range items {{ ",
                    nested.value
                ));
                let item_binding = nested.field_binding();
                generate_dynamic_value_binding(
                    codegen,
                    &item_binding,
                    *element,
                    field_admits_null(codegen, *element),
                    recovery,
                    &nested,
                    writer,
                )?;
                writer.write(&format!("; {binding}[i] = {item_binding} }} }}"));
                return Ok(());
            }
            Type::Map(key, element)
                if matches!(
                    normalize_receiver_type(codegen.types.get(*key), codegen.types),
                    Type::Primitive(Primitive::String)
                ) =>
            {
                let nested = scope.nested(binding.to_owned());
                let go_ty = types::type_to_go(codegen, target)?;
                writer.write(&format!("{binding}, typed := {value}.({go_ty}); if !typed {{ items, ok := {value}.(map[string]any); if !ok {{ "));
                decode_failure(codegen, recovery, scope, writer)?;
                writer.write(&format!(
                    " }}; {binding} = make({go_ty}, len(items)); for key, {} := range items {{ ",
                    nested.value
                ));
                let item_binding = nested.field_binding();
                generate_dynamic_value_binding(
                    codegen,
                    &item_binding,
                    *element,
                    field_admits_null(codegen, *element),
                    recovery,
                    &nested,
                    writer,
                )?;
                writer.write(&format!("; {binding}[key] = {item_binding} }} }}"));
                return Ok(());
            }
            _ => {}
        }
    }
    let numeric_kind = match target_type {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => Some(false),
        Type::SizedNumeric(Primitive::Int, width) if !width.is_unbounded() => Some(false),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => Some(true),
        _ => None,
    };
    if let Some(float) = numeric_kind.filter(|_| scope.strict_json) {
        writer.write(&format!("switch {value}.(type) {{ case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64, json.Number"));
        if float {
            writer.write(", float32, float64");
        }
        writer.write(": default: ");
        decode_failure(codegen, recovery, scope, writer)?;
        writer.write(" }; ");
    }
    match target_type {
        Type::Primitive(Primitive::Int) => {
            writer.write(&format!(
                "{binding}, err := strconv.Atoi(fmt.Sprint({value})); if err != nil {{ "
            ));
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }");
        }
        Type::Primitive(Primitive::Float) => {
            writer.write(&format!(
                "{binding}, err := {}(fmt.Sprint({value}), 64); if err != nil {{ ",
                codegen.rt_helper(&TEXT_PARSE_FLOAT)?
            ));
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }");
        }
        // An `inf` field takes every integer carrier or a `*big.Int` exactly.
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            writer.write(&format!(
                "{binding}, okBig := {}({value}); if !okBig {{ ",
                codegen.rt_helper(&INF_FROM_VALOR)?
            ));
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }");
        }
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            let go_ty = types::type_to_go(codegen, target)?;
            writer.write("raw, err := ");
            if matches!(
                normalize_receiver_type(codegen.types.get(target), codegen.types),
                Type::Primitive(Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
            ) {
                match sized_int_parse_width(codegen, target) {
                    Some(width) => writer.write(&format!(
                        "strconv.Parse{}(fmt.Sprint({value}), 10, {})",
                        if width.signed { "Int" } else { "Uint" },
                        width.bits
                    )),
                    None => writer.write(&format!("strconv.Atoi(fmt.Sprint({value}))")),
                }
            } else {
                writer.write(&format!(
                    "{}(fmt.Sprint({value}), 64)",
                    codegen.rt_helper(&TEXT_PARSE_FLOAT)?
                ));
            }
            writer.write("; if err != nil { ");
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }; ");
            writer.write(binding);
            writer.write(" := ");
            writer.write(&go_ty);
            writer.write("(raw)");
        }
        Type::Primitive(Primitive::Bool) => {
            if scope.strict_json {
                writer.write(&format!(
                    "{binding}, ok{binding} := {value}.(bool); if !ok{binding} {{ "
                ));
            } else {
                writer.write(&format!(
                    "{binding}, err := strconv.ParseBool(fmt.Sprint({value})); if err != nil {{ "
                ));
            }
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }");
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            generate_dynamic_time_parse_binding(
                codegen, binding, target, recovery, scope, value, writer,
            )?;
        }
        _ => {
            generate_dynamic_field_binding(
                codegen, binding, value, target, recovery, scope, writer,
            )?;
        }
    }
    Ok(())
}

/// A genus field of a dynamic record: an already-built genus is taken as-is,
/// an object payload decodes through the same field extraction one level
/// deeper, and any other payload kind takes the conversion's failure arm
/// instead of a Go interface assertion, so a `⊥` recovery answers the whole
/// record.
fn generate_nested_struct_binding(
    codegen: &GoCodegen<'_>,
    binding: &str,
    target: radix_types::TypeId,
    def_id: radix_hir::DefId,
    null_to_none: bool,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    let fields = codegen.struct_fields(def_id).ok_or_else(|| CodegenError {
        message: "Go decode target is missing field metadata".to_owned(),
        args: Vec::new(),
    })?;
    let nested = scope.nested(binding.to_owned());
    // A genus is `*T`: the decoder fills a fresh allocation. A nullable genus
    // field additionally keeps its nil slot for a JSON `null` (a later object
    // payload overwrites the allocation through the map arm).
    writer.write(&format!(
        "{binding} := &{}{{}}; if typed, ok := {}.({go_ty}); ok {{ {binding} = typed }}",
        go_ty.strip_prefix('*').unwrap_or(&go_ty),
        scope.value,
    ));
    if null_to_none && types::is_genus_pointer(codegen, target) {
        writer.write(&format!(
            " else if {} == nil {{ {binding} = nil }}",
            scope.value
        ));
    }
    // A genus that names itself decodes through its named decoder, so the
    // generated Go recurses at run time instead of expanding here.
    if let Some(decoder) = scope.decoder(def_id) {
        writer.write(&format!(
            " else if decoded, ok := {decoder}({}); ok {{ {binding} = decoded }} else {{ ",
            scope.value,
        ));
        decode_failure(codegen, recovery, scope, writer)?;
        writer.write(" }");
        return Ok(());
    }
    writer.write(&format!(
        " else if {}, ok := {}.(map[string]any); ok {{ ",
        if fields.is_empty() { "_" } else { &nested.map },
        scope.value,
    ));
    for field in fields {
        generate_struct_field_from_valor_map(codegen, def_id, *field, recovery, &nested, writer)?;
    }
    writer.write(" } else { ");
    decode_failure(codegen, recovery, scope, writer)?;
    writer.write(" }");
    Ok(())
}

/// The binding for a dynamic record field that is neither a genus nor a scalar
/// the decode parses. JSON text is kind-checked, valor text reads through
/// `fmt.Sprint`, a dynamic value passes through, and other targets are asserted
/// with `ok`, so a wrong-kind payload takes the conversion's failure arm —
/// `(nil, false)` in a decoder — instead of a Go type-assertion panic.
pub(in crate::expr) fn generate_dynamic_field_binding(
    codegen: &GoCodegen<'_>,
    binding: &str,
    value_expr: &str,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            if scope.strict_json {
                writer.write(&format!(
                    "{binding}, ok{binding} := {value_expr}.(string); if !ok{binding} {{ "
                ));
                decode_failure(codegen, recovery, scope, writer)?;
                writer.write(" }");
            } else {
                writer.write(&format!("{binding} := fmt.Sprint({value_expr})"));
            }
        }
        Type::Primitive(Primitive::Regex) => {
            // A regex is compiled in `text ↦ regex`; a dynamic value has no
            // compiled carrier to assert to.
            return Err(CodegenError::not_yet(
                "Go cannot read a `regex` out of a dynamic value".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_regex_dynamic_value_unsupported",
                )],
            ));
        }
        Type::Primitive(Primitive::Value | Primitive::Unknown) => {
            writer.write(&format!("{binding} := {value_expr}"));
        }
        _ => {
            writer.write(&format!(
                "{binding}, ok{binding} := {value_expr}.({}); if !ok{binding} {{ ",
                types::type_to_go(codegen, target)?
            ));
            decode_failure(codegen, recovery, scope, writer)?;
            writer.write(" }");
        }
    }
    Ok(())
}

pub(in crate::expr) fn generate_dynamic_time_parse_binding(
    codegen: &GoCodegen<'_>,
    binding: &str,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    scope: &ValorDecodeScope,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Parse-backed instans field conversion calls the runtime's three-layout
    // parse (`rt.InstansParse`).
    writer.write(&format!(
        "raw := fmt.Sprint({value}); parsed, err := {}(raw); if err != nil {{ ",
        codegen.rt_helper(&INSTANS_PARSE)?
    ));
    decode_failure(codegen, recovery, scope, writer)?;
    writer.write(" }; ");
    writer.write(binding);
    writer.write(" := ");
    generate_instans_precision_expr("parsed", target, codegen, writer);
    Ok(())
}

pub(crate) fn bare_parse_conversio_target(
    expr: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<radix_types::TypeId> {
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        params,
        recovery: None,
        ..
    } = &expr.kind
    else {
        return None;
    };
    (codegen.types.ranged_float_parts(*target).is_none()
        && super::decimal_target_width(codegen, *target).is_none()
        && parse_backed_conversio(source, *target, params, codegen))
    .then_some(*target)
}

/// Whether `source ↦ target` is a parse (text or other non-direct source into
/// a number or instant) that Go reads through a `(value, error)` call. A
/// `via le|be` byte stream is the fixed-width endian unpack, not a parse.
pub(crate) fn parse_backed_conversio(
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    codegen: &GoCodegen<'_>,
) -> bool {
    if source_is_byte_stream(source, codegen) && endian_hint(codegen, params).is_some() {
        return false;
    }
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    match target_ty {
        Type::Primitive(
            Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
        )
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            !source_uses_direct_numeric_conversio(source, codegen)
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            !source_is_instans(source, codegen)
        }
        _ => false,
    }
}

pub(crate) fn generate_bare_parse_conversio_assignment(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    target: radix_types::TypeId,
    value_name: &str,
    err_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Conversion { source, params, .. } = &expr.kind else {
        return Err(CodegenError {
            message: "Go parse conversio assignment received a non-conversio expression".to_owned(),
            args: Vec::new(),
        });
    };
    generate_parse_binding(
        codegen, source, params, target, value_name, err_name, writer,
    )
}

/// `value, err := <parse of source into target>`, with the instans precision
/// applied after the call.
pub(crate) fn generate_parse_binding(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    target: radix_types::TypeId,
    value_name: &str,
    err_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(value_name);
    writer.write(", ");
    writer.write(err_name);
    writer.write(" := ");
    if let Some(width) = super::decimal_target_width(codegen, target) {
        return super::generate_decimal_parse_result(codegen, source, target, width, writer);
    }
    generate_parse_call(codegen, source, target, params, writer)?;
    // GC-001 U1: instans parse targets apply the precision contract after the
    // helper call (the hoisted helper returns the raw parsed instant; when the
    // parse fails, `err` short-circuits before the value is consumed).
    if matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    ) {
        writer.write("; ");
        writer.write(value_name);
        writer.write(" = ");
        generate_instans_precision_expr(value_name, target, codegen, writer);
        if !source_is_instans(source, codegen)
            && source_epoch_integer_width(source, codegen).is_none()
        {
            let fail_text = if source_is_dynamic_valor(source, codegen) {
                "value to instant conversion failed"
            } else {
                "text to instant conversion failed"
            };
            writer.write("; if ");
            writer.write(err_name);
            writer.write(" != nil { ");
            writer.write(err_name);
            writer.write(&format!(" = fmt.Errorf({fail_text:?}) }}"));
        }
    }
    // Bindings propagate parse errors directly, so normalize their user-visible text too.
    let target_word = match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::Float) => Some("float"),
        Type::Primitive(Primitive::Bool) => Some("bool"),
        _ => None,
    };
    if let Some(word) = target_word {
        let source_word = if source_is_dynamic_valor(source, codegen) {
            "value"
        } else {
            "text"
        };
        let message = format!("{source_word} to {word} conversion failed");
        writer.write(&format!(
            "; if {err_name} != nil {{ {err_name} = fmt.Errorf({message:?}) }}"
        ));
    }
    Ok(())
}

/// Whether `source` is a dynamic value carrier (`valor`/`json`/`ignotum`),
/// whose Go carrier is `any`: a conversion out of it extracts the held value
/// instead of rendering and parsing its display text.
pub(in crate::expr) fn source_is_dynamic_valor(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(
            Primitive::Value | Primitive::Json | Primitive::Unknown
        ))
    )
}

/// `valor ↦ numerus` (plain or sized) reads the integer the dynamic value
/// holds; text and every non-integer carrier fail with the runner's wording.
fn generate_valor_numerus_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (go_ty, bounds) = match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::Int) => ("int".to_owned(), None),
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _) => (
            types::type_to_go(codegen, target)?,
            sized_int_parse_width(codegen, target).and_then(|width| {
                let bits = width.bits;
                if width.signed {
                    (bits < 64).then(|| {
                        let min = -(1_i128 << (bits - 1));
                        let max = (1_i128 << (bits - 1)) - 1;
                        format!(" || v < {min} || v > {max}")
                    })
                } else {
                    Some(if bits == 64 {
                        " || v < 0".to_owned()
                    } else {
                        let max = (1_u128 << bits) - 1;
                        format!(" || v < 0 || uint64(v) > {max}")
                    })
                }
            }),
        ),
        _ => {
            return Err(CodegenError {
                message: "Go valor numerus extraction received a non-numerus target".to_owned(),
                args: Vec::new(),
            });
        }
    };
    writer.write("func() (");
    writer.write(&go_ty);
    writer.write(", error) { v, ok := ");
    writer.write(&codegen.rt_helper(&VALOR_NUMERUS)?);
    writer.write("(");
    generate_expr(codegen, source, writer)?;
    writer.write("); if !ok");
    if let Some(bounds) = bounds {
        writer.write(&bounds);
    }
    writer.write(" { return 0, fmt.Errorf(\"value to integer conversion failed\") }; return ");
    writer.write(&go_ty);
    writer.write("(v), nil }()");
    Ok(())
}

/// One scalar `valor ↦ numerus` conversion: recovery, the failable error
/// channel, or the runner's conversion trap over the extraction call.
fn generate_valor_numerus_iife(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    if let Some(fb) = recovery {
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { v, err := ");
        generate_valor_numerus_parse_call(codegen, source, target, writer)?;
        writer.write("; if err != nil { return ");
        generate_expr_for_go_type(codegen, fb, target, writer)?;
        writer.write(" }; return v }()");
        return Ok(());
    }
    let error_exit = loud_error_exit(codegen, source)?;
    if error_exit {
        writer.write("func() (");
        writer.write(&go_ty);
        writer.write(", error) { v, err := ");
        generate_valor_numerus_parse_call(codegen, source, target, writer)?;
        writer.write("; if err != nil { var zero ");
        writer.write(&go_ty);
        writer.write("; return zero, err }; return v, nil }()");
        return Ok(());
    }
    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { v, err := ");
    generate_valor_numerus_parse_call(codegen, source, target, writer)?;
    writer.write("; if err != nil { ");
    writer.write(&crate::trap_form::conversion_fail(
        codegen,
        "value to integer conversion failed",
    ));
    writer.write(" }; return v }()");
    Ok(())
}

fn source_requires_scalar_extraction(source: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Value | Primitive::Unknown))
    )
}

/// Extract a dynamic scalar without parsing its display text. A text carrier
/// such as "true" or "1.5" is not a bool or float value.
fn generate_valor_scalar_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    is_bool: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_bool {
        writer.write("func() (bool, error) { v, ok := any(");
        generate_expr(codegen, source, writer)?;
        writer.write(").(bool); if !ok { return false, fmt.Errorf(\"value to bool conversion failed\") }; return v, nil }()");
    } else {
        writer.write("func() (float64, error) { switch v := any(");
        generate_expr(codegen, source, writer)?;
        writer.write(").(type) { case float64: return v, nil; case float32: return float64(v), nil; case json.Number: return v.Float64(); case int: return float64(v), nil; case int8: return float64(v), nil; case int16: return float64(v), nil; case int32: return float64(v), nil; case int64: return float64(v), nil; case uint: return float64(v), nil; case uint8: return float64(v), nil; case uint16: return float64(v), nil; case uint32: return float64(v), nil; case uint64: return float64(v), nil; default: return 0, fmt.Errorf(\"value to float conversion failed\") } }()");
    }
    Ok(())
}

pub(in crate::expr) fn generate_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::Int) => {
            if source_is_dynamic_valor(source, codegen) {
                generate_valor_numerus_parse_call(codegen, source, target, writer)?;
            } else if source_is_sermo(source, codegen) {
                generate_sermo_numerus_parse_call(codegen, source, writer)?;
            } else if source_is_octeti(source, codegen) {
                generate_octeti_numerus_parse_call(codegen, source, params, writer)?;
            } else {
                generate_int_parse_call_prefix(codegen, params, None, writer);
                generate_expr(codegen, source, writer)?;
                generate_int_parse_call_suffix(codegen, params, None, writer);
            }
        }
        Type::Primitive(Primitive::Float) => {
            if source_requires_scalar_extraction(source, codegen) {
                generate_valor_scalar_parse_call(codegen, source, false, writer)?;
            } else if source_is_sermo(source, codegen) {
                generate_sermo_float_parse_call(codegen, source, writer)?;
            } else {
                writer.write(&format!(
                    "{}(fmt.Sprint(",
                    codegen.rt_helper(&TEXT_PARSE_FLOAT)?
                ));
                generate_expr(codegen, source, writer)?;
                writer.write("), 64)");
            }
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            // An `inf` target is a `*big.Int`: a text parses in base 10, any
            // other source reads through the exact-integer value reader.
            let from_text = source.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Primitive(Primitive::String | Primitive::Ascii)
                )
            });
            writer.write("func() (*big.Int, error) { ");
            if from_text {
                writer.write("v, ok := new(big.Int).SetString(");
                generate_expr(codegen, source, writer)?;
                writer.write(", 10); ");
            } else {
                writer.write(&format!(
                    "v, ok := {}(",
                    codegen.rt_helper(&INF_FROM_VALOR)?
                ));
                generate_expr(codegen, source, writer)?;
                writer.write("); ");
            }
            let failure = if from_text {
                "text to integer conversion failed"
            } else if source_is_dynamic_valor(source, codegen) {
                "value to integer conversion failed"
            } else {
                "integer conversion failed"
            };
            writer.write(&format!(
                "if !ok {{ return nil, fmt.Errorf({failure:?}) }}; return v, nil }}()"
            ));
        }
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _) => {
            let go_ty = types::type_to_go(codegen, target)?;
            if source_is_dynamic_valor(source, codegen)
                && matches!(
                    normalize_receiver_type(codegen.types.get(target), codegen.types),
                    Type::Primitive(Primitive::Signed | Primitive::Unsigned)
                        | Type::SizedNumeric(Primitive::Int, _)
                )
            {
                generate_valor_numerus_parse_call(codegen, source, target, writer)?;
                return Ok(());
            }
            writer.write("func() (");
            writer.write(&go_ty);
            writer.write(", error) { v, err := ");
            if matches!(
                normalize_receiver_type(codegen.types.get(target), codegen.types),
                Type::Primitive(Primitive::Signed | Primitive::Unsigned)
                    | Type::SizedNumeric(Primitive::Int, _)
            ) {
                generate_int_parse_call_prefix(
                    codegen,
                    params,
                    sized_int_parse_width(codegen, target),
                    writer,
                );
                generate_expr(codegen, source, writer)?;
                generate_int_parse_call_suffix(
                    codegen,
                    params,
                    sized_int_parse_width(codegen, target),
                    writer,
                );
            } else if source_is_sermo(source, codegen) {
                generate_sermo_float_parse_call(codegen, source, writer)?;
            } else {
                writer.write(&format!(
                    "{}(fmt.Sprint(",
                    codegen.rt_helper(&TEXT_PARSE_FLOAT)?
                ));
                generate_expr(codegen, source, writer)?;
                writer.write("), 64)");
            }
            writer.write("; return ");
            writer.write(&go_ty);
            writer.write("(v), err }()");
        }
        Type::Primitive(Primitive::Bool) => {
            if source_requires_scalar_extraction(source, codegen) {
                generate_valor_scalar_parse_call(codegen, source, true, writer)?;
            } else {
                writer.write("strconv.ParseBool(fmt.Sprint(");
                generate_expr(codegen, source, writer)?;
                writer.write("))");
            }
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            if source_is_sermo(source, codegen) {
                writer.write("func() (time.Time, error) { n, err := ");
                generate_sermo_numerus_parse_call(codegen, source, writer)?;
                writer.write("; if err != nil { return time.Time{}, err }; return time.Unix(0, int64(n)).UTC(), nil }()");
            } else {
                generate_time_parse_call(codegen, source, target, writer)?;
            }
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Go parse conversio propagation only supports scalar and instans parse targets"
                    .to_owned(),
                Vec::new(),
            ));
        }
    }
    Ok(())
}

pub(in crate::expr) fn generate_sermo_float_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("func() (float64, error) { value, err := ");
    generate_sermo_materializer_call(
        codegen,
        source,
        &codegen.rt_helper(&SERMO_READ_FLOAT_RESULT)?,
        Some("(float64, error)"),
        writer,
    )?;
    writer.write("; if err != nil { return value, ");
    match codegen.frame_fault_route() {
        Some(route) => writer.write(&codegen.frame_fault_error_expr(route, "err")?),
        None => writer.write("err"),
    }
    writer.write(" }; return value, nil }()");
    Ok(())
}

/// Materialize a conversation as an integer, routing its leaf failure into the channel.
pub(in crate::expr) fn generate_sermo_numerus_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A conversation materializes through its own reader; the
    // reader's failure becomes the `error` result so the hoisted
    // propagation (`return err`) and a surrounding catch see it.
    writer.write("func() (int, error) { value, err := ");
    generate_sermo_materializer_call(
        codegen,
        source,
        &codegen.rt_helper(&SERMO_READ_NUMERUS)?,
        Some("(int, interface{})"),
        writer,
    )?;
    // The reader's failure is the leaf record when the active channel
    // takes it (`value`, `ignotum` or a registered row), else its text.
    writer.write("; if err != nil { return value, ");
    match codegen.frame_fault_route() {
        Some(route) => {
            writer.write(&codegen.frame_fault_error_expr(route, "err.(error)")?);
        }
        None => writer.write("fmt.Errorf(\"%v\", err)"),
    }
    writer.write(" }; return value, nil }()");
    Ok(())
}

pub(in crate::expr) fn source_is_instans(source: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Instant) | Type::SizedInstant(_))
    )
}

pub(in crate::expr) fn source_is_octeti(source: &HirExpression, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(Primitive::Bytes))
    )
}

/// Whether the source is the byte stream (`bytes` or its byte-list
/// successor, bounded or not): the fixed-width endian unpack rows read it.
/// A conversion source path is retyped to the destination width by analysis
/// (decimal-widths D5), so a `Path` source recovers its binding type before
/// the byte-stream test.
pub(in crate::expr) fn source_is_byte_stream(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    let declared = |ty| {
        super::is_byte_stream_type(
            super::declared_receiver_type(codegen.types.get(ty), codegen.types),
            codegen.types,
        )
    };
    if let Some(ty) = source.ty
        && declared(ty)
    {
        return true;
    }
    if let HirExpressionKind::Path(def_id) = source.kind
        && let Some(ty) = codegen.binding_type(def_id)
    {
        return declared(ty);
    }
    false
}

pub(in crate::expr) fn source_is_text_or_bytes(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::Primitive(
            Primitive::String | Primitive::Ascii | Primitive::Bytes
        ))
    )
}

/// The `math` function that reinterprets a same-width bit pattern for
/// `b32 ↦ f32`, `b64 ↦ f64` (`Float{32,64}frombits`) and `f32 ↦ b32`,
/// `f64 ↦ b64` (`Float{32,64}bits`). `None` for every other pair.
pub(crate) fn bits_float_reinterpret(
    types: &TypeTable,
    source: radix_types::TypeId,
    target: radix_types::TypeId,
) -> Option<&'static str> {
    use radix_types::{BitsWidth, NumericWidth};
    let view = |ty: radix_types::TypeId| normalize_receiver_type(types.get(ty), types);
    match (view(source), view(target)) {
        (Type::Bits(BitsWidth::B32), Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) => {
            Some("Float32frombits")
        }
        (Type::Bits(BitsWidth::B64), Type::SizedNumeric(Primitive::Float, NumericWidth::F64)) => {
            Some("Float64frombits")
        }
        (Type::SizedNumeric(Primitive::Float, NumericWidth::F32), Type::Bits(BitsWidth::B32)) => {
            Some("Float32bits")
        }
        (Type::SizedNumeric(Primitive::Float, NumericWidth::F64), Type::Bits(BitsWidth::B64)) => {
            Some("Float64bits")
        }
        _ => None,
    }
}

/// `bN ↦ bN`, `bN ↦ integer` and `integer ↦ bN`: the pairs a Go cast carries.
pub(in crate::expr) fn bits_integer_conversio(
    types: &TypeTable,
    source: radix_types::TypeId,
    target: radix_types::TypeId,
) -> bool {
    let view = |ty: radix_types::TypeId| normalize_receiver_type(types.get(ty), types);
    let plain_integer = |ty: &Type| match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal() && !width.is_unbounded(),
        Type::ModularWord(_) | Type::SaturatingWord(_) => true,
        _ => false,
    };
    match (view(source), view(target)) {
        (Type::Bits(from), Type::Bits(to)) => from == to,
        (
            Type::Bits(BitsWidth::B64),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::D64),
        )
        | (
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::D64),
            Type::Bits(BitsWidth::B64),
        ) => true,
        (Type::Bits(_), other) | (other, Type::Bits(_)) => plain_integer(other),
        _ => false,
    }
}

/// The element type of a list-typed source (bounded or unbounded).
pub(in crate::expr) fn list_source_elem(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<radix_types::TypeId> {
    match normalized_source_type(source, codegen.types)? {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => Some(*elem),
        _ => None,
    }
}

pub(in crate::expr) fn normalized_source_type<'a>(
    source: &HirExpression,
    types: &'a TypeTable,
) -> Option<&'a Type> {
    source
        .ty
        .map(|ty| normalize_receiver_type(types.get(ty), types))
}

/// Resolve the declared source type of a flow/conversion expression. The
/// semantic layer retypes the source node to the destination width for
/// conversions, so a path recovers its binding type (decimal-widths D5).
pub(in crate::expr) fn decimal_source_width(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
) -> Option<radix_types::NumericWidth> {
    radix_codegen_shared::decimal::decimal_source_width(source, codegen.types, |def_id| {
        codegen.binding_type(def_id)
    })
}

pub(in crate::expr) fn source_uses_direct_numeric_conversio(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(
            Type::Primitive(
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Bool
            ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    )
}

pub(in crate::expr) fn target_struct_def_id(
    target: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
) -> Option<radix_hir::DefId> {
    match codegen.types.get(target) {
        Type::Struct(def_id) => Some(*def_id),
        Type::Applied(base, _) => {
            match normalize_receiver_type(codegen.types.get(*base), codegen.types) {
                Type::Struct(def_id) => Some(*def_id),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(in crate::expr) fn generate_octeti_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if source_is_octeti(source, codegen) {
        generate_expr(codegen, source, writer)?;
        return Ok(());
    }

    if let Some(elem) = list_source_elem(source, codegen) {
        // A list of integers has no direct Go byte-slice conversion: each
        // element is stored into a byte cell, where the width applies.
        let reinterpret_i8 = matches!(
            normalize_receiver_type(codegen.types.get(elem), codegen.types),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::I8)
        );
        writer.write("func() []byte { src := ");
        generate_expr(codegen, source, writer)?;
        if reinterpret_i8 {
            writer.write("; out := make([]byte, len(src)); for i, v := range src { out[i] = byte(v) }; return out }()");
        } else {
            let trap = crate::trap_form::conversion_fail(codegen, "byte out of range");
            writer.write(&format!(
                "; out := make([]byte, len(src)); for i, v := range src {{ if int64(v) < 0 || int64(v) > 255 {{ {trap} }}; out[i] = byte(v) }}; return out }}()",
            ));
        }
        return Ok(());
    }
    writer.write("[]byte(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

pub(in crate::expr) fn generate_textus_from_octeti_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    writer.write("func() string { v := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; if !utf8.Valid(v) { ");
    generate_conversion_failure_result(
        codegen,
        recovery,
        writer,
        "list<b8> to text conversion failed",
    )?;
    writer.write(" }; return string(v) }()");
    Ok(())
}

pub(in crate::expr) fn generate_ascii_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    writer.write("func() string { v := ");
    if source_is_octeti(source, codegen) {
        generate_expr(codegen, source, writer)?;
    } else {
        writer.write("[]byte(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    writer.write("; for _, b := range v { if b > 0x7f { ");
    generate_conversion_failure_result(
        codegen,
        recovery,
        writer,
        if source_is_octeti(source, codegen) {
            "list<b8> to ascii conversion failed"
        } else {
            "text to ascii conversion failed"
        },
    )?;
    writer.write(" } }; return string(v) }()");
    Ok(())
}

pub(in crate::expr) fn generate_conversion_failure_result(
    codegen: &GoCodegen<'_>,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
    panic_message: &str,
) -> Result<(), CodegenError> {
    if let Some(fb) = recovery {
        writer.write("return ");
        generate_expr(codegen, fb, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail(codegen, panic_message));
    }
    Ok(())
}

/// The rounding a float or decimal takes into an integer (`via floor|ceil|
/// half_even|trunc`, need ea7cfde1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::expr) enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

impl Rounding {
    /// The `math` function that applies the rounding to a `float64`.
    pub(in crate::expr) fn go_fn(self) -> &'static str {
        match self {
            Self::Floor => "math.Floor",
            Self::Ceil => "math.Ceil",
            Self::HalfEven => "math.RoundToEven",
            Self::Trunc => "math.Trunc",
        }
    }

    /// The `rt.DecToInt*` helper name suffix; half-even is the bare `DecToInt`.
    fn dec_suffix(self) -> &'static str {
        match self {
            Self::Floor => "Floor",
            Self::Ceil => "Ceil",
            Self::HalfEven => "",
            Self::Trunc => "Trunc",
        }
    }
}

/// The rounding hint of a conversion, when its `via` names one.
pub(in crate::expr) fn rounding_hint(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<Rounding> {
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

/// The spelling of the decimal-to-integer helper for `rounding`.
pub(in crate::expr) fn dec_to_int_helper(
    codegen: &GoCodegen<'_>,
    rounding: Option<Rounding>,
) -> Result<String, CodegenError> {
    Ok(format!(
        "{}{}",
        codegen.rt_helper(&DEC_TO_INT)?,
        rounding.map_or("", Rounding::dec_suffix)
    ))
}

pub(in crate::expr) fn generate_numerus_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if source_is_sermo(source, codegen) {
        generate_sermo_numerus_conversio_expr(codegen, source, writer, recovery)?;
        return Ok(());
    }
    let decimal_width = decimal_source_width(codegen, source);
    match normalized_source_type(source, codegen.types) {
        // decimal-widths D5: decimal → integer rounds half-even to the integer
        // carrier (source width recovered through the path binding).
        Some(_) if decimal_width.is_some() => {
            writer.write("int(");
            writer.write(&dec_to_int_helper(codegen, rounding_hint(codegen, params))?);
            writer.write("(");
            super::decimal::write_dec(codegen, source, writer)?;
            writer.write("))");
        }
        Some(Type::Primitive(Primitive::Int)) => generate_expr(codegen, source, writer)?,
        Some(
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
        ) => {
            writer.write("int(");
            if let Some(rounding) = rounding_hint(codegen, params)
                && is_float_source(source, codegen)
            {
                writer.write(&format!("{}(float64(", rounding.go_fn()));
                generate_expr(codegen, source, writer)?;
                writer.write("))");
            } else {
                generate_expr(codegen, source, writer)?;
            }
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown)) => {
            let target = codegen.types.primitive(Primitive::Int);
            generate_valor_numerus_iife(codegen, source, target, writer, recovery)?;
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            generate_bool_to_numeric_conversio_expr(codegen, source, writer, "int", "1", "0")?;
        }
        // The byte stream decodes as digit text (`string(bytes)`, never the
        // display form that renders a Go byte slice as `[104 105]`).
        Some(ty) if super::is_byte_stream_type(ty, codegen.types) => {
            generate_octeti_numerus_conversio_expr(codegen, source, params, writer, recovery)?;
        }
        _ => generate_strconv_int_iife_from_expr(codegen, source, params, writer, recovery)?,
    }
    Ok(())
}

/// `bytes ↦ number`: decode the byte buffer to a string and parse the digit
/// text. The historical path fed the buffer through `fmt.Sprint`, which renders
/// Go byte slices as `[104 105]` — the parse could never succeed.
pub(in crate::expr) fn generate_octeti_numerus_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if let Some(fb) = recovery {
        writer.write("func() int { v, err := ");
        generate_octeti_numerus_parse_call(codegen, source, params, writer)?;
        writer.write("; if err != nil { return ");
        generate_expr(codegen, fb, writer)?;
        writer.write(" }; return ");
        generate_int_parse_result_expr(codegen, params, "int", writer);
        writer.write(" }()");
        return Ok(());
    }
    let error_exit = loud_error_exit(codegen, source)?;
    write_loud_open("int", error_exit, writer);
    generate_octeti_numerus_parse_call(codegen, source, params, writer)?;
    write_loud_failure(
        codegen,
        "int",
        error_exit,
        "text to integer conversion failed",
        Some("text to integer conversion out of range"),
        writer,
    );
    generate_int_parse_result_expr(codegen, params, "int", writer);
    write_loud_close(error_exit, writer);
    Ok(())
}

/// Emit the `strconv` parse call over an bytes source, using a `string(...)`
/// cast instead of the display form so the byte buffer parses as digit text.
pub(in crate::expr) fn generate_octeti_numerus_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(base) = radix_parse_base(codegen, params) {
        writer.write("strconv.ParseInt(string(");
        generate_expr(codegen, source, writer)?;
        writer.write("), ");
        writer.write(base);
        writer.write(", 64)");
    } else {
        writer.write("strconv.Atoi(string(");
        generate_expr(codegen, source, writer)?;
        writer.write("))");
    }
    Ok(())
}

pub(in crate::expr) fn generate_sermo_numerus_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    writer.write("func() int { value, err := ");
    generate_sermo_materializer_call(
        codegen,
        source,
        &codegen.rt_helper(&SERMO_READ_NUMERUS)?,
        Some("(int, interface{})"),
        writer,
    )?;
    writer.write("; if err != nil { ");
    if let Some(fb) = recovery {
        writer.write("return ");
        generate_expr(codegen, fb, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail_raw(
            codegen,
            "err.Error()",
        ));
    }
    writer.write(" }; return value }()");
    Ok(())
}

pub(in crate::expr) fn generate_sermo_materializer_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    helper: &str,
    result_ty: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if receiver_is_addressable(source) {
        writer.write(helper);
        writer.write("(&");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(());
    }

    writer.write("func()");
    if let Some(result_ty) = result_ty {
        writer.write(" ");
        writer.write(result_ty);
    }
    writer.write(" { sermo := ");
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    if result_ty.is_some() {
        writer.write("return ");
    }
    writer.write(helper);
    writer.write("(&sermo) }()");
    Ok(())
}

pub(in crate::expr) fn generate_sized_numeric_verte_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    writer.write(&go_ty);
    writer.write("(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// `integer ↦ d64`: value × 10^k, range-checked against the `int64` carrier. A
/// product that does not fit leaves by the exit: `RangeExit::Error` returns it
/// into the failure frame's channel, and the trapping exits panic with the
/// decimal-text path's message or return the `⊥` recovery — where the runner's
/// `checked_mul` errors. The bounds are the largest values whose scaled product
/// still fits; an unsigned source is read as `uint64` so a `u64` above
/// `i64::MAX` is out of range, not negative.
pub(in crate::expr) fn generate_integer_decimal_scaling_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    scale: i128,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsigned = matches!(
        normalized_source_type(source, codegen.types),
        Some(Type::SizedNumeric(radix_types::Primitive::Int, width)) if width.is_unsigned_int()
    );
    let hi = i128::from(i64::MAX) / scale;
    let lo = i128::from(i64::MIN) / scale;
    exit.write_open(super::ops::GO_DECIMAL_CARRIER, writer);
    if unsigned {
        writer.write(" v := uint64(");
    } else {
        writer.write(" v := int64(");
    }
    generate_expr(codegen, source, writer)?;
    if unsigned {
        writer.write(&format!("); if v > {hi} {{ "));
    } else {
        writer.write(&format!("); if v < {lo} || v > {hi} {{ "));
    }
    exit.write_failure(
        codegen,
        target,
        "text to integer conversion out of range",
        writer,
    )?;
    writer.write(if unsigned {
        " }; return int64(v) * "
    } else {
        " }; return v * "
    });
    writer.write(&scale.to_string());
    exit.write_close(writer);
    Ok(())
}

/// Emit the decimal-target conversion rows (`i→d`, `float→d`, `text→d`,
/// `d64→d64`) over scaled carriers (decimal-widths D5). Under `⊥` the text and
/// `float` rows recover from a failed or out-of-range parse.
pub(in crate::expr) fn generate_decimal_target_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    target_width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let carrier = super::ops::GO_DECIMAL_CARRIER;
    let scale =
        radix_codegen_shared::decimal::decimal_scale_factor(target_width).ok_or_else(|| {
            CodegenError {
                message: "decimal conversio requires a decimal scale".to_owned(),
                args: Vec::new(),
            }
        })?;
    let source_width = decimal_source_width(codegen, source);
    if source_width.is_some()
        && (recovery.is_some() || super::decimal::is_computation(codegen, source))
    {
        // D11.7: an explicit `↦ d64` from a decimal stores the exact value:
        // half-even to scale 8; out of range fails (`⊥` recovers). In a
        // failure frame the hoisted form returns the failure on the error
        // channel instead (see [`generate_range_checked_conversio_result`]).
        // Refusing an unhoisted bare store preserves conditional evaluation
        // and keeps an overflow from panicking past the handler.
        if recovery.is_none() {
            reject_bare_conversio_in_failable_context(codegen)?;
        }
        writer.write("func() ");
        writer.write(carrier);
        writer.write(" { v, ok := ");
        writer.write(&codegen.rt_helper(&DEC_TRY_STORE)?);
        writer.write("(");
        super::decimal::write_dec(codegen, source, writer)?;
        writer.write("); if !ok { ");
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr_for_go_type(codegen, rec, target, writer)?;
        } else {
            writer.write(&crate::trap_form::conversion_fail(
                codegen,
                "text to integer conversion out of range",
            ));
        }
        writer.write(" }; return v }()");
    } else if source_width.is_some() {
        // A stored decimal converts to its own width as an identity;
        // decimal → float is handled by the float path.
        generate_expr(codegen, source, writer)?;
    } else if matches!(
        normalized_source_type(source, codegen.types),
        Some(
            Type::Primitive(radix_types::Primitive::Int)
                | Type::SizedNumeric(radix_types::Primitive::Int, _)
        )
    ) {
        generate_integer_decimal_scaling_expr(
            codegen,
            source,
            target,
            scale,
            RangeExit::Trap(recovery),
            writer,
        )?;
    } else if matches!(
        normalized_source_type(source, codegen.types),
        Some(
            Type::Primitive(radix_types::Primitive::Float)
                | Type::SizedNumeric(radix_types::Primitive::Float, _)
        )
    ) {
        // float → decimal: string round-trip at the fixed scale via the
        // decimal parse helper.
        write_decimal_parse(codegen, target, target_width, writer, recovery, |writer| {
            writer.write("fmt.Sprint(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(())
        })?;
    } else {
        // text → decimal: parse decimal text at the fixed scale.
        write_decimal_parse(codegen, target, target_width, writer, recovery, |writer| {
            generate_expr(codegen, source, writer)
        })?;
    }
    Ok(())
}

/// A decimal text parse at the target's scale. Without `⊥` it is the panicking
/// `rt.DecParse`; under `⊥` the checked form takes the recovery on any
/// failure (malformed or out of range), as the runner does.
pub(in crate::expr) fn write_decimal_parse(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
    target_width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
    write_text: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    let scale = target_width.decimal_scale().unwrap_or(0).to_string();
    if let Some(rec) = recovery {
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { v, failure := ");
        writer.write(&codegen.rt_helper(&DEC_TRY_PARSE)?);
        writer.write("(");
        write_text(writer)?;
        writer.write(", ");
        writer.write(&scale);
        writer.write("); if failure != \"\" { return ");
        generate_expr_for_go_type(codegen, rec, target, writer)?;
        writer.write(" }; return ");
        writer.write(&go_ty);
        writer.write("(v) }()");
    } else {
        writer.write(&go_ty);
        writer.write("(");
        writer.write(&codegen.rt_helper(&DEC_PARSE)?);
        writer.write("(");
        write_text(writer)?;
        writer.write(", ");
        writer.write(&scale);
        writer.write("))");
    }
    Ok(())
}

/// `↦ trapping<W>`: the conversion to the bare float of the cell's width,
/// checked once on its result (N7e D1, D3). A non-finite result takes the
/// authored `⊥` recovery, else panics with `number overflow`. Inline, no
/// helper: `v - v` is NaN exactly when `v` is infinite or NaN.
pub(in crate::expr) fn generate_trapping_float_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    writer.write(&format!("func() {go_ty} {{ faberCell := "));
    generate_conversio_routes(codegen, source, target, params, recovery, writer)?;
    writer.write("; if faberCell-faberCell != 0 { ");
    if let Some(recovery) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, recovery, target, writer)?;
    } else {
        writer.write(&crate::trap_form::fail(codegen, "integer overflow"));
    }
    writer.write(" }; return faberCell }()");
    Ok(())
}

pub(in crate::expr) fn generate_sized_numeric_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    let decimal_width = decimal_source_width(codegen, source);
    match normalized_source_type(source, codegen.types) {
        // decimal-widths D5: decimal source → sized integer/float rounds
        // half-even (d→i) or divides by the scale (d→float).
        Some(_) if decimal_width.is_some() => {
            if matches!(
                normalize_receiver_type(codegen.types.get(target), codegen.types),
                Type::SizedNumeric(radix_types::Primitive::Float, _)
            ) {
                writer.write(&codegen.rt_helper(&DEC_F64)?);
                writer.write("(");
                super::decimal::write_dec(codegen, source, writer)?;
                writer.write(")");
            } else if let Some(target_width) =
                radix_types::numeric_width::numerus_integer_width(codegen.types, target)
            {
                let (lower, upper) = radix_types::NumericWidth::checked_integer_guards(
                    radix_types::NumericWidth::I64,
                    target_width,
                );
                let guards: Vec<String> = lower
                    .map(|lo| format!("v < {lo}"))
                    .into_iter()
                    .chain(upper.map(|hi| format!("v > {hi}")))
                    .collect();
                if guards.is_empty() {
                    writer.write(&go_ty);
                    writer.write("(");
                    writer.write(&dec_to_int_helper(codegen, rounding_hint(codegen, params))?);
                    writer.write("(");
                    super::decimal::write_dec(codegen, source, writer)?;
                    writer.write("))");
                } else {
                    let exit = RangeExit::Trap(recovery);
                    exit.write_open(&go_ty, writer);
                    writer.write(" v := ");
                    writer.write(&dec_to_int_helper(codegen, rounding_hint(codegen, params))?);
                    writer.write("(");
                    super::decimal::write_dec(codegen, source, writer)?;
                    writer.write("); if ");
                    writer.write(&guards.join(" || "));
                    writer.write(" { ");
                    exit.write_failure(
                        codegen,
                        target,
                        "decimal to integer conversion out of range",
                        writer,
                    )?;
                    writer.write(&format!(" }}; return {go_ty}(v)"));
                    exit.write_close(writer);
                }
            } else {
                writer.write(&go_ty);
                writer.write("(");
                writer.write(&dec_to_int_helper(codegen, rounding_hint(codegen, params))?);
                writer.write("(");
                super::decimal::write_dec(codegen, source, writer)?;
                writer.write("))");
            }
        }
        Some(
            Type::Primitive(
                Primitive::Int | Primitive::Signed | Primitive::Unsigned | Primitive::Float,
            )
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
        ) => {
            writer.write(&go_ty);
            writer.write("(");
            if let Some(rounding) = rounding_hint(codegen, params)
                && is_float_source(source, codegen)
            {
                writer.write(&format!("{}(float64(", rounding.go_fn()));
                generate_expr(codegen, source, writer)?;
                writer.write("))");
            } else {
                generate_expr(codegen, source, writer)?;
            }
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            let (true_value, false_value) = if matches!(
                normalize_receiver_type(codegen.types.get(target), codegen.types),
                Type::SizedNumeric(Primitive::Float, _)
            ) {
                ("1.0", "0.0")
            } else {
                ("1", "0")
            };
            generate_bool_to_numeric_conversio_expr(
                codegen,
                source,
                writer,
                &go_ty,
                true_value,
                false_value,
            )?;
        }
        _ => generate_sized_numeric_parse_iife_from_expr(
            codegen, source, target, params, writer, recovery,
        )?,
    }
    Ok(())
}

pub(in crate::expr) fn generate_sized_numeric_parse_iife_from_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let go_ty = types::type_to_go(codegen, target)?;
    if source_is_dynamic_valor(source, codegen)
        && matches!(
            normalize_receiver_type(codegen.types.get(target), codegen.types),
            Type::Primitive(Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _)
        )
    {
        return generate_valor_numerus_iife(codegen, source, target, writer, recovery);
    }
    // GC-001 U3: literal text→sized-numeric conversions fold to the constant.
    if let Some(folded) = folded_literal_conversion(codegen, source, target, params) {
        writer.write(&go_ty);
        writer.write("(");
        writer.write(&folded);
        writer.write(")");
        return Ok(());
    }
    writer.write("func() ");
    writer.write(&go_ty);
    let is_int_target = matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Primitive(Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, _)
    );
    let unsigned_target = matches!(
        sized_int_parse_width(codegen, target),
        Some(IntParseWidth { signed: false, .. })
    );
    // The runner's unsigned parse treats a negative text as out of range,
    // while strconv.ParseUint reports it as a syntax error; the text is bound
    // once so the failure arm can probe its sign.
    let bind_parse_text = is_int_target && unsigned_target && recovery.is_none();
    writer.write(" { ");
    if bind_parse_text {
        writer.write("faberParseText := fmt.Sprint(");
        generate_expr(codegen, source, writer)?;
        writer.write("); v, err := ");
        generate_int_parse_call_prefix(
            codegen,
            params,
            sized_int_parse_width(codegen, target),
            writer,
        );
        writer.write("faberParseText");
        generate_int_parse_call_suffix(
            codegen,
            params,
            sized_int_parse_width(codegen, target),
            writer,
        );
    } else {
        writer.write("v, err := ");
        if is_int_target {
            generate_int_parse_call_prefix(
                codegen,
                params,
                sized_int_parse_width(codegen, target),
                writer,
            );
            generate_expr(codegen, source, writer)?;
            generate_int_parse_call_suffix(
                codegen,
                params,
                sized_int_parse_width(codegen, target),
                writer,
            );
        } else {
            writer.write(&format!(
                "{}(fmt.Sprint(",
                codegen.rt_helper(&TEXT_PARSE_FLOAT)?
            ));
            generate_expr(codegen, source, writer)?;
            writer.write("), 64)");
        }
    }
    if let Some(fb) = recovery {
        writer.write("; if err != nil { return ");
        generate_expr_for_go_type(codegen, fb, target, writer)?;
    } else if is_int_target {
        // The runner's integer parse wordings: a malformed text and an
        // out-of-width value have distinct lines (strconv's ErrRange is the
        // width check the parse call itself performs; on an unsigned width a
        // negative text is out of range, not malformed).
        let fail = crate::trap_form::conversion_fail(codegen, "text to integer conversion failed");
        let range =
            crate::trap_form::conversion_fail(codegen, "text to integer conversion out of range");
        let range_test = if bind_parse_text {
            "ok && (ne.Err == strconv.ErrRange || (ne.Err == strconv.ErrSyntax && strings.HasPrefix(faberParseText, \"-\")))"
        } else {
            "ok && ne.Err == strconv.ErrRange"
        };
        writer.write("; if err != nil { if ne, ok := err.(*strconv.NumError); ");
        writer.write(range_test);
        writer.write(" { ");
        writer.write(&range);
        writer.write(" }; ");
        writer.write(&fail);
    } else {
        // A float parse never range-fails in the runner (a magnitude past the
        // carrier reads as ±inf), so a strconv ErrRange keeps the parsed ±inf
        // value; only malformed text takes the trap.
        let fail = crate::trap_form::conversion_fail(codegen, "text to float conversion failed");
        writer.write("; if err != nil { if ne, ok := err.(*strconv.NumError); !ok || ne.Err != strconv.ErrRange { ");
        writer.write(&fail);
        writer.write(" }");
    }
    writer.write(" }; return ");
    writer.write(&go_ty);
    writer.write("(v) }()");
    Ok(())
}

pub(in crate::expr) fn generate_fractus_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    let decimal_width = decimal_source_width(codegen, source);
    match normalized_source_type(source, codegen.types) {
        // decimal-widths D5: decimal → float uses the defined rounding
        // `carrier / 10^k` (source width recovered through the binding).
        Some(_) if decimal_width.is_some() => {
            writer.write(&codegen.rt_helper(&DEC_F64)?);
            writer.write("(");
            super::decimal::write_dec(codegen, source, writer)?;
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Float)) => generate_expr(codegen, source, writer)?,
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
        ) => {
            writer.write("float64(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            generate_bool_to_numeric_conversio_expr(
                codegen, source, writer, "float64", "1.0", "0.0",
            )?;
        }
        _ => generate_strconv_float_iife_from_expr(codegen, source, writer, recovery)?,
    }
    Ok(())
}

pub(in crate::expr) fn generate_bool_to_numeric_conversio_expr(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    writer: &mut CodeWriter,
    go_ty: &str,
    true_value: &str,
    false_value: &str,
) -> Result<(), CodegenError> {
    writer.write("func() ");
    writer.write(go_ty);
    writer.write(" { if ");
    generate_expr(codegen, source, writer)?;
    writer.write(" { return ");
    writer.write(true_value);
    writer.write(" }; return ");
    writer.write(false_value);
    writer.write(" }()");
    Ok(())
}

pub(in crate::expr) fn source_uses_faber_bool_truthiness(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> bool {
    matches!(
        normalized_source_type(source, codegen.types),
        Some(
            Type::Primitive(
                Primitive::Bool
                    | Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::None
            ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                | Type::Option(_)
        )
    )
}

pub(in crate::expr) fn generate_time_parse_call(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if source_is_instans(source, codegen) {
        writer.write("func() (time.Time, error) { return ");
        generate_instans_precision_expr_from_expr(codegen, source, target, writer)?;
        writer.write(", nil }()");
        return Ok(());
    }

    if let Some(width) = source_epoch_integer_width(source, codegen) {
        return generate_epoch_integer_instans(codegen, source, target, width, writer);
    }

    // Parse-backed instans conversion calls the runtime's three-layout parse
    // (`rt.InstansParse`); callers apply precision on the parsed value.
    writer.write(&codegen.rt_helper(&INSTANS_PARSE)?);
    writer.write("(fmt.Sprint(");
    generate_expr(codegen, source, writer)?;
    writer.write("))");
    Ok(())
}

/// Width of an integer epoch-count source (`number` / sized integer, not a
/// decimal or `inf`), or `None` for every other source.
pub(in crate::expr) fn source_epoch_integer_width(
    source: &HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<radix_types::NumericWidth> {
    match normalized_source_type(source, codegen.types)? {
        Type::Primitive(Primitive::Int | Primitive::Signed) => Some(radix_types::NumericWidth::I64),
        Type::Primitive(Primitive::Unsigned) => Some(radix_types::NumericWidth::U64),
        Type::SizedNumeric(Primitive::Int, width)
            if !width.is_decimal() && !width.is_unbounded() =>
        {
            Some(*width)
        }
        _ => None,
    }
}

/// `number ↦ instans`: the integer counts epoch units of the target's own
/// precision (seconds for a bare `instans`), saturating at the `i64`
/// nanosecond range exactly like `Instans::from_epoch_integer`. A `u64` above
/// `i64::MAX` is the one failure, with the runner's message. The caller applies
/// the precision truncation to the returned instant.
pub(in crate::expr) fn generate_epoch_integer_instans(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    width: radix_types::NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    const I64_MAX: &str = "9223372036854775807";
    const I64_MIN: &str = "-9223372036854775808";
    let unit: i64 = match instans_precision_rank(target, codegen) {
        radix_types::InstansPrecisionRank::Seconds => 1_000_000_000,
        radix_types::InstansPrecisionRank::Millis => 1_000_000,
        radix_types::InstansPrecisionRank::Micros => 1_000,
        radix_types::InstansPrecisionRank::Nanos => 1,
    };
    let source_go_ty = match source.ty {
        Some(source_ty) => types::type_to_go(codegen, source_ty)?,
        None => "int".to_owned(),
    };
    writer.write("func() (time.Time, error) { var v ");
    writer.write(&source_go_ty);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    if width == radix_types::NumericWidth::U64 {
        writer.write(&format!(
            "if v > {I64_MAX} {{ return time.Time{{}}, fmt.Errorf(\"integer to instant conversion out of range\") }}; "
        ));
    }
    writer.write("n := int64(v); ");
    if unit != 1 {
        writer.write(&format!(
            "if n > {I64_MAX}/{unit} {{ n = {I64_MAX} }} else if n < {I64_MIN}/{unit} {{ n = {I64_MIN} }} else {{ n *= {unit} }}; "
        ));
    }
    writer.write("return time.Unix(0, n).UTC(), nil }()");
    Ok(())
}

/// Emit the success-value expression of a parse IIFE: instans targets apply
/// the declared precision contract, everything else returns the parsed value.
pub(in crate::expr) fn generate_parse_success_value(
    target: radix_types::TypeId,
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) {
    if matches!(
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    ) {
        generate_instans_precision_expr("v", target, codegen, writer);
    } else {
        writer.write("v");
    }
}

pub(in crate::expr) fn generate_strconv_int_iife(writer: &mut CodeWriter, value_expr: &str) {
    writer.write("func() int { v, _ := strconv.Atoi(fmt.Sprint(");
    writer.write(value_expr);
    writer.write(")); return v }()");
}

pub(in crate::expr) fn generate_strconv_float_iife(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
    value_expr: &str,
) -> Result<(), CodegenError> {
    writer.write(&format!(
        "func() float64 {{ v, _ := {}(fmt.Sprint(",
        codegen.rt_helper(&TEXT_PARSE_FLOAT)?
    ));
    writer.write(value_expr);
    writer.write("), 64); return v }()");
    Ok(())
}

/// A bare scalar conversion has no error channel inside a failable expression
/// context; its caller must hoist it to statement position first.
pub(in crate::expr) fn reject_bare_conversio_in_failable_context(
    codegen: &GoCodegen<'_>,
) -> Result<(), CodegenError> {
    if !codegen.in_failable_context() {
        return Ok(());
    }
    Err(CodegenError {
        message: "bare Go scalar conversio in failable expression context requires statement-position propagation"
            .to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "go_bare_conversio_in_failable_context",
        )],
    })
}

/// Head of a loud parse closure: `func() T {`, or `func() (T, error) {` when
/// the failure leaves through the error channel.
pub(in crate::expr) fn write_loud_open(go_ty: &str, error_exit: bool, writer: &mut CodeWriter) {
    if error_exit {
        writer.write(&format!("func() ({go_ty}, error) {{ v, err := "));
    } else {
        writer.write(&format!("func() {go_ty} {{ v, err := "));
    }
}

/// Failure arm of a loud parse closure: the runner's wording as a Faber trap,
/// or the returned `error` on the error channel. A strconv `ErrRange` (the
/// width check inside the parse call) takes the range wording, a malformed
/// text the failure wording; both are conversion failures (exit 65). A parse
/// whose error is not a `strconv.NumError` (the instans parse) takes the
/// failure wording only.
pub(in crate::expr) fn write_loud_failure(
    codegen: &GoCodegen<'_>,
    go_ty: &str,
    error_exit: bool,
    fail_text: &str,
    range_text: Option<&str>,
    writer: &mut CodeWriter,
) {
    if error_exit {
        writer.write("; if err != nil { ");
        if let Some(range_text) = range_text {
            writer.write(&format!(
                "if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange {{ var zero {go_ty}; return zero, fmt.Errorf({range_text:?}) }}; "
            ));
        }
        writer.write(&format!(
            "var zero {go_ty}; return zero, fmt.Errorf({fail_text:?}) }}; return "
        ));
        return;
    }
    let fail = crate::trap_form::conversion_fail(codegen, fail_text);
    match range_text {
        Some(range_text) => {
            let range = crate::trap_form::conversion_fail(codegen, range_text);
            writer.write("; if err != nil { if ne, ok := err.(*strconv.NumError); ok && ne.Err == strconv.ErrRange { ");
            writer.write(&range);
            writer.write(" }; ");
            writer.write(&fail);
            writer.write(" }; return ");
        }
        None => {
            writer.write("; if err != nil { ");
            writer.write(&fail);
            writer.write(" }; return ");
        }
    }
}

/// Tail of a loud parse closure after its success value.
pub(in crate::expr) fn write_loud_close(error_exit: bool, writer: &mut CodeWriter) {
    writer.write(if error_exit { ", nil }()" } else { " }()" });
}

/// Whether this bare parse conversion leaves through the error channel
/// (armed by the failable hoist) or must be rejected in a failable context.
pub(in crate::expr) fn loud_error_exit(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
) -> Result<bool, CodegenError> {
    if codegen.take_loud_exit(source) {
        return Ok(true);
    }
    reject_bare_conversio_in_failable_context(codegen)?;
    Ok(false)
}

/// Whether `expr` is a bare parse `↦`/`↤` that Go can emit with its failure
/// as a returned `error`, so the failable hoist can lift it to statement
/// position. Decided by emitting it once into a scratch buffer with the loud
/// exit armed: only the parse emitters consume the exit.
pub(crate) fn is_loud_parse_conversio(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Conversion {
        source,
        recovery: None,
        target: HirConversionTarget::Type(_),
        ..
    } = &expr.kind
    else {
        return false;
    };
    if !codegen.in_failable_context() {
        return false;
    }
    codegen.arm_loud_exit(source);
    let mut scratch = CodeWriter::new();
    // A nested conversion may refuse during this probe because it has not
    // been hoisted yet. Consumption identifies the outer conversion; the
    // ordered collector will hoist its source before emitting it for real.
    drop(generate_expr(codegen, expr, &mut scratch));
    codegen.disarm_loud_exit()
}

/// Emit the bare parse `expr` as a `func() (T, error)` call. Only valid when
/// [`is_loud_parse_conversio`].
pub(crate) fn generate_loud_parse_conversio_result(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Conversion { source, .. } = &expr.kind else {
        return Err(CodegenError {
            message: "Go loud parse result received another expression".to_owned(),
            args: Vec::new(),
        });
    };
    codegen.arm_loud_exit(source);
    let emitted = generate_expr(codegen, expr, writer);
    let taken = codegen.disarm_loud_exit();
    emitted?;
    if taken {
        Ok(())
    } else {
        Err(CodegenError {
            message: "Go cannot return this conversio's failure through the error channel"
                .to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "go_bare_conversio_in_failable_context",
            )],
        })
    }
}

pub(in crate::expr) fn generate_loud_parse_iife(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    go_ty: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let dynamic = source_is_dynamic_valor(source, codegen);
    let fail_text = match (
        normalize_receiver_type(codegen.types.get(target), codegen.types),
        dynamic,
    ) {
        (Type::Primitive(Primitive::Float), true) => "value to float conversion failed",
        (Type::Primitive(Primitive::Float), false) => "text to float conversion failed",
        (Type::Primitive(Primitive::Bool), true) => "value to bool conversion failed",
        (Type::Primitive(Primitive::Bool), false) => "text to bool conversion failed",
        (_, true) => "value to instant conversion failed",
        (_, false) => "text to instant conversion failed",
    };
    let error_exit = loud_error_exit(codegen, source)?;
    write_loud_open(go_ty, error_exit, writer);
    generate_parse_call(codegen, source, target, &[], writer)?;
    write_loud_failure(codegen, go_ty, error_exit, fail_text, None, writer);
    generate_parse_success_value(target, codegen, writer);
    write_loud_close(error_exit, writer);
    Ok(())
}

pub(in crate::expr) fn generate_loud_int_parse_iife(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    go_ty: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let error_exit = loud_error_exit(codegen, source)?;
    write_loud_open(go_ty, error_exit, writer);
    generate_int_parse_call_prefix(codegen, params, None, writer);
    generate_expr(codegen, source, writer)?;
    generate_int_parse_call_suffix(codegen, params, None, writer);
    write_loud_failure(
        codegen,
        go_ty,
        error_exit,
        "text to integer conversion failed",
        Some("text to integer conversion out of range"),
        writer,
    );
    generate_int_parse_result_expr(codegen, params, go_ty, writer);
    write_loud_close(error_exit, writer);
    Ok(())
}

/// Signedness and bit width of a sized integer parse target. The parse call
/// checks the value against this width itself, so text outside the cell's
/// range fails like a malformed number instead of wrapping at a later cast.
#[derive(Clone, Copy)]
pub(in crate::expr) struct IntParseWidth {
    pub(in crate::expr) signed: bool,
    pub(in crate::expr) bits: u32,
}

pub(in crate::expr) fn sized_int_parse_width(
    codegen: &GoCodegen<'_>,
    target: radix_types::TypeId,
) -> Option<IntParseWidth> {
    use radix_types::NumericWidth as W;
    let (signed, bits) = match normalize_receiver_type(codegen.types.get(target), codegen.types) {
        Type::Primitive(Primitive::Signed) => (true, 64),
        Type::Primitive(Primitive::Unsigned) => (false, 64),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            W::I8 => (true, 8),
            W::I16 => (true, 16),
            W::I32 => (true, 32),
            W::I64 => (true, 64),
            W::U8 => (false, 8),
            W::U16 => (false, 16),
            W::U32 => (false, 32),
            W::U64 => (false, 64),
            _ => return None,
        },
        _ => return None,
    };
    Some(IntParseWidth { signed, bits })
}

pub(in crate::expr) fn generate_int_parse_call_prefix(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
    width: Option<IntParseWidth>,
    writer: &mut CodeWriter,
) {
    if let Some(width) = width {
        writer.write(if width.signed {
            "strconv.ParseInt(fmt.Sprint("
        } else {
            "strconv.ParseUint(fmt.Sprint("
        });
        return;
    }
    if radix_parse_base(codegen, params).is_some() {
        writer.write("strconv.ParseInt(fmt.Sprint(");
        return;
    }

    writer.write("strconv.Atoi(fmt.Sprint(");
}

pub(in crate::expr) fn generate_int_parse_call_suffix(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
    width: Option<IntParseWidth>,
    writer: &mut CodeWriter,
) {
    if let Some(width) = width {
        writer.write("), ");
        writer.write(radix_parse_base(codegen, params).unwrap_or("10"));
        writer.write(&format!(", {})", width.bits));
        return;
    }
    if let Some(base) = radix_parse_base(codegen, params) {
        writer.write("), ");
        writer.write(base);
        writer.write(", 64)");
        return;
    }

    writer.write("))");
}

pub(in crate::expr) fn radix_parse_base(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<&'static str> {
    params
        .iter()
        .find_map(|symbol| match codegen.resolve_symbol(*symbol) {
            "hex" => Some("16"),
            "bin" => Some("2"),
            "oct" => Some("8"),
            _ => None,
        })
}

pub(in crate::expr) fn endian_hint(
    codegen: &GoCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<EndianHint> {
    hints::endian_hint(params, |param| {
        hints::classify(codegen.resolve_symbol(*param))
    })
}
