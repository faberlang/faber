use radix_codegen_shared::runtime_api::{VALOR_IS, VALOR_IS_INTEGER};

/// Field access, including the failable-error `nuntius` seam.
///
/// WHY: for a `text` or `ignotum` error value the message *is* the value, so
/// `err.nuntius` lowers to `err`. The cape binding in `fac { … } cape err { … }`
/// is the raw thrown value; emitting `.nuntius` would fail TS2339/TS18046 on
/// `string`/`unknown` errors (Rust `expr/access.rs` parity).
fn write_field_expr(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    field: Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def) = &object.kind
        && codegen.static_fields.contains(&(*def, field))
    {
        writer.write(codegen.resolve_def(*def));
        writer.write(".");
        writer.write(codegen.resolve_symbol(field));
        return Ok(());
    }
    if let Some(Type::Vector(_, _)) = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        let name = codegen.resolve_symbol(field);
        if (1..=4).contains(&name.len())
            && let Some(lanes) = name
                .chars()
                .map(|c| "xyzw".find(c))
                .collect::<Option<Vec<_>>>()
        {
            // A projection may repeat lanes, but the receiver runs only once.
            let items = lanes
                .iter()
                .map(|lane| format!("v[{lane}]"))
                .collect::<Vec<_>>()
                .join(", ");
            let value = if lanes.len() == 1 {
                items
            } else {
                format!("[{items}]")
            };
            writer.write(&format!("((v) => {value})("));
            generate_expr(codegen, object, writer)?;
            writer.write(")");
            return Ok(());
        }
    }
    if codegen.resolve_symbol(field) == "nuntius"
        && matches!(
            object.ty.map(|ty| codegen.types.get(ty)),
            Some(Type::Primitive(Primitive::String | Primitive::Unknown))
        )
    {
        generate_expr(codegen, object, writer)?;
        return Ok(());
    }
    generate_expr(codegen, object, writer)?;
    writer.write(".");
    writer.write(codegen.resolve_symbol(field));
    Ok(())
}

/// Bracket access must check the evaluated index even when a conditional
/// or failable call hides the arithmetic that produced it.
fn write_bracket_index(
    codegen: &TsCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_number_arg(codegen, index, true, writer)
}

/// Other numeric arguments include floating-point math and failable
/// collection methods, which have their own out-of-range behavior.
pub(crate) fn write_array_index(
    codegen: &TsCodegen<'_>,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_number_arg(
        codegen,
        index,
        exact::is_wide_exact_expr(codegen, index),
        writer,
    )
}

fn write_number_arg(
    codegen: &TsCodegen<'_>,
    index: &HirExpression,
    check_range: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let safe_literal = matches!(index.kind, HirExpressionKind::Literal(HirLiteral::Int(value)) if value <= exact::MAX_SAFE.unsigned_abs());
    let needs_number = !safe_literal
        && (exact::is_wide_integer(index, codegen.types)
            || inf::is_inf_expr(codegen, index)
            || inf::is_inf_coalesce(codegen, index)
            || index.ty.is_some_and(|ty| {
                crate::types::is_dynamic_integer_type(exact::peel(
                    codegen.types.get(ty),
                    codegen.types,
                ))
            }));
    if needs_number {
        // An index past 64 bits must trap: `Number` would round it, and a
        // write through it would be lost.
        if check_range {
            let to_number = &radix_codegen_shared::runtime_api::INF_TO_NUMBER;
            writer.write(&codegen.runtime_helper(to_number));
            writer.write("(");
        } else {
            writer.write("Number(");
        }
        generate_expr(codegen, index, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, index, writer)?;
    }
    Ok(())
}

fn write_index_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // WHY: an alias of `text` / `ascii` / a tuple indexes like its body, so
    // every type match below reads the alias-peeled receiver type.
    let object_ty = object
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    if is_tensor_expr(object, codegen)
        && write_lane_launch_read(codegen, expr, object, index, writer)?
    {
        return Ok(());
    }
    if pages::try_generate_index(codegen, object, index, writer)? {
        return Ok(());
    }
    if matches!(object_ty, Some(Type::Primitive(Primitive::String))) {
        return write_text_index_expr(codegen, object, index, writer);
    }
    if matches!(object_ty, Some(Type::Primitive(Primitive::Ascii))) {
        return write_ascii_index_expr(codegen, object, index, writer);
    }
    // `bytes[lo‥hi]` is a fully-in-bounds copy of the byte window (D10.6
    // `bytes[i‥i+1] ↦ ascii`); out of range traps like the Rust carrier.
    if let HirExpressionKind::Range {
        start, end, kind, ..
    } = &index.kind
        && is_bytes_expr(object, codegen)
    {
        let negative = radix_runtime_contract::trap::text::NEGATIVE_INDEX;
        let bounds = radix_runtime_contract::trap::text::BYTES_INDEX_TRAP;
        let increment = if *kind == radix_hir::HirRangeKind::Inclusive {
            " + 1"
        } else {
            ""
        };
        writer.write(&format!(
            "((__o: number[], __s: number, __hi: number) => {{ if (__s < 0 || __hi < 0) throw __faberRaise({negative:?},70,false); const __e = __hi{increment}; if (__s > __e || __e > __o.length) throw __faberRaise({bounds:?},70,false); return __o.slice(__s, __e); }})("
        ));
        generate_expr(codegen, object, writer)?;
        writer.write(", ");
        write_array_index(codegen, start, writer)?;
        writer.write(", ");
        write_array_index(codegen, end, writer)?;
        writer.write(")");
        return Ok(());
    }
    // `list[lo‥hi]` is a fully-in-bounds copy of the range with an optional
    // positive `step`; out-of-range or backward bounds trap like the Rust
    // carrier. A bounded list `list<T, magnitudo N>` and a fixed vector
    // `vector<T, size N>` share the `Array<T>` carrier, so the same window
    // applies to them. The receiver, bounds and step are bound
    // once, in source order.
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        ..
    } = &index.kind
        && matches!(
            object_ty,
            Some(Type::Array(_) | Type::BoundedArray { .. } | Type::Vector(_, _))
        )
    {
        let negative = radix_runtime_contract::trap::text::NEGATIVE_INDEX;
        let increment = if *kind == radix_hir::HirRangeKind::Inclusive {
            " + 1"
        } else {
            ""
        };
        writer.write(&format!(
            "((__o: any[], __s: number, __hi: number, __d: number) => {{ if (!(__d > 0)) throw __faberRaise(\"range step must be positive\",70,false); if (__s < 0 || __hi < 0) throw __faberRaise({negative:?},70,false); const __e = __hi{increment}; if (__s > __e || __e > __o.length) throw __faberRaise(\"list range \" + __s + \"‥\" + __e + \" outside 0‥\" + __o.length,70,false); const __out: any[] = []; for (let __i = __s; __i < __e; __i += __d) __out.push(__o[__i]); return __out; }})("
        ));
        generate_expr(codegen, object, writer)?;
        writer.write(", ");
        write_array_index(codegen, start, writer)?;
        writer.write(", ");
        write_array_index(codegen, end, writer)?;
        writer.write(", ");
        if let Some(step) = step {
            write_array_index(codegen, step, writer)?;
        } else {
            writer.write("1");
        }
        writer.write(")");
        return Ok(());
    }
    if is_tensor_expr(object, codegen) {
        // A bracket read yields `T` or traps (like a list index): the
        // carrier's `accipe` returns `null` for an in-rank out-of-range index.
        // A slot range lowers to the carrier's `slice`, which keeps the
        // ranged axes in order and drops the fixed ones.
        if index_has_slot_range(index) {
            writer.write("((");
            generate_expr(codegen, object, writer)?;
            writer.write(").slice(");
            write_slot_range_index(codegen, index, writer)?;
            writer.write(") as unknown as ");
            if matches!(index.kind, HirExpressionKind::Range { .. }) {
                writer.write(&tensor_range_result_type(codegen, object)?);
            } else {
                writer.write(&bracket_result_type(codegen, expr)?);
            }
            writer.write(")");
            return Ok(());
        }
        writer.write("((__v) => { if (__v === null) throw __faberRaise(\"tensor get invalid index\",70,false); return __v; })(");
        generate_expr(codegen, object, writer)?;
        writer.write(".accipe(");
        write_tensor_index_arg(codegen, index, writer)?;
        writer.write("))");
        return Ok(());
    }
    if is_matrix_expr(object, codegen) {
        // `m[[r, c]]` is one cell of the register matrix: the carrier's
        // `accipe` traps on a coordinate outside the declared shape. A slot
        // range lowers to the carrier's `slice` (one ranged axis is a flat
        // vector, two are a submatrix).
        if index_has_slot_range(index) {
            generate_expr(codegen, object, writer)?;
            writer.write(".slice(");
            write_slot_range_index(codegen, index, writer)?;
            writer.write(") as unknown as ");
            writer.write(&bracket_result_type(codegen, expr)?);
            return Ok(());
        }
        generate_expr(codegen, object, writer)?;
        writer.write(".accipe(");
        write_tensor_index_arg(codegen, index, writer)?;
        writer.write(")");
        return Ok(());
    }
    // A literal index into a fixed-length tuple is statically in bounds, so
    // the runtime trap cannot fire; emitting the direct member access keeps
    // tsc's tuple element typing (the generic `__o[__i]` IIFE would widen to
    // the element union and fail TS2322 on typed bindings).
    if let Some(Type::Tuple(elems)) = object_ty
        && let HirExpressionKind::Literal(HirLiteral::Int(value)) = &index.kind
    {
        let value = *value;
        if usize::try_from(value).is_ok_and(|index| index < elems.len()) {
            generate_expr(codegen, object, writer)?;
            writer.write(&format!("[{value}]"));
            return Ok(());
        }
    }
    if is_map_expr(object, codegen) {
        // G2: plain tabula access traps on missing key; accipe is optional.
        // has() distinguishes a missing key from a legitimately stored
        // `undefined` value (matching Rust's `.get(k).cloned().expect`).
        writer.write("(<K, V>(__m: Map<K, V>, __k: K): V => { if (!__m.has(__k)) throw __faberRaise(\"map missing key\",70,false); return __m.get(__k) as V; })(");
        generate_expr(codegen, object, writer)?;
        writer.write(", ");
        write_map_key_arg(codegen, index, writer)?;
        writer.write(")");
        return Ok(());
    }
    // Plain list/vector: trap on OOB (optional paths use ?. / accipe).
    // The `in` check distinguishes a missing index from a legitimately
    // stored `undefined` element (matching Rust's `.get(i).expect`).
    writer.write(
        "((__o, __i) => { if (!(__i in __o)) throw __faberRaise(\"array index out of bounds\", 70, false); return __o[__i]; })(",
    );
    generate_expr(codegen, object, writer)?;
    writer.write(", ");
    write_bracket_index(codegen, index, writer)?;
    writer.write(")");
    Ok(())
}

/// Assignment, including tensor `.ponde` and tabula `.set` destinations.
fn write_assign_expr(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(object, index) = &lhs.kind {
        if is_tensor_expr(object, codegen)
            && write_lane_launch_store(codegen, object, index, rhs, writer)?
        {
            return Ok(());
        }
        if is_tensor_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".ponde(");
            write_tensor_index_arg(codegen, index, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            return Ok(());
        }
        if is_matrix_expr(object, codegen) {
            // `m[[r, c]] ← v` is the carrier's coordinate store, which traps
            // on a coordinate outside the declared shape.
            generate_expr(codegen, object, writer)?;
            writer.write(".ponde(");
            write_tensor_index_arg(codegen, index, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            return Ok(());
        }
        if is_map_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".set(");
            generate_expr(codegen, index, writer)?;
            writer.write(", ");
            let wrote = if let Some(target_ty) = lhs.ty {
                inf::write_stored_inf(codegen, target_ty, rhs, writer)?
            } else {
                false
            };
            if !wrote {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.write(")");
            return Ok(());
        }
        if is_array_expr(object, codegen) {
            // The checked IIFE used for array reads is not a legal TypeScript
            // assignment target (TS2364). A write has already passed semantic
            // bounds/type checks, so retain the native array lvalue here.
            generate_expr(codegen, object, writer)?;
            writer.write("[");
            write_bracket_index(codegen, index, writer)?;
            writer.write("] = ");
            if let Some(target_ty) = lhs.ty
                && inf::write_stored_inf(codegen, target_ty, rhs, writer)?
            {
                return Ok(());
            }
            write_stored_value(codegen, rhs, writer)?;
            return Ok(());
        }
    }
    emit_narrow_store_target(codegen, lhs, writer)?;
    writer.write(" = ");
    if let Some(target_ty) = lhs.ty
        && inf::write_stored_inf(codegen, target_ty, rhs, writer)?
    {
        return Ok(());
    }
    write_stored_value(codegen, rhs, writer)?;
    Ok(())
}

/// The value side of a store. A register-class `vector`/`matrix` read from a
/// place is duplicated, because the cell receives a value of its own
/// (operator ruling 7b25889f R1: `b ← a` copies).
fn write_stored_value(
    codegen: &TsCodegen<'_>,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !crate::types::register_class_store_copies(codegen, value) {
        return generate_expr(codegen, value, writer);
    }
    writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
    writer.write("(");
    generate_expr_bare(codegen, value, writer)?;
    writer.write(")");
    Ok(())
}

/// `target ↤ source` — destination mirrors ordinary `←` (tensor `.ponde`,
/// map `.set`, plain place); the right side is the existing `↦` conversion,
/// never a TS cast of the raw source.
fn write_conversion_assign_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    target: &HirExpression,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(target_ty) = expr.ty else {
        return Err(CodegenError {
            message: "conversio-assign destination type unresolved".to_owned(),
            args: Vec::new(),
        });
    };
    if let HirExpressionKind::Index(object, index) = &target.kind {
        if is_tensor_expr(object, codegen) {
            if let Some(state) = codegen.lane_launch()
                && let HirExpressionKind::Path(def) = &object.kind
                && let Some(key) = state.key_for(*def)
            {
                writer.write(&state.launch);
                writer.write("[");
                writer.write(&format!("{key:?}"));
                writer.write("].set(");
                write_tensor_index_arg(codegen, index, writer)?;
                writer.write(", ");
                write_conversion_assign_conversion(
                    codegen, source, target_ty, recovery, expr, writer,
                )?;
                writer.write(")");
                return Ok(());
            }
            generate_expr(codegen, object, writer)?;
            writer.write(".ponde(");
            write_tensor_index_arg(codegen, index, writer)?;
            writer.write(", ");
            write_conversion_assign_conversion(codegen, source, target_ty, recovery, expr, writer)?;
            writer.write(")");
            return Ok(());
        }
        if is_map_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".set(");
            generate_expr(codegen, index, writer)?;
            writer.write(", ");
            write_conversion_assign_conversion(codegen, source, target_ty, recovery, expr, writer)?;
            writer.write(")");
            return Ok(());
        }
        if is_array_expr(object, codegen) {
            // The checked IIFE used for array reads is not a legal TypeScript
            // assignment target (TS2364). A write has already passed semantic
            // bounds/type checks, so retain the native array lvalue here, as
            // [`write_assign_expr`] and [`write_place_store_text`] do.
            generate_expr(codegen, object, writer)?;
            writer.write("[");
            write_bracket_index(codegen, index, writer)?;
            writer.write("] = ");
            write_conversion_assign_conversion(codegen, source, target_ty, recovery, expr, writer)?;
            return Ok(());
        }
    }
    emit_narrow_store_target(codegen, target, writer)?;
    writer.write(" = ");
    write_conversion_assign_conversion(codegen, source, target_ty, recovery, expr, writer)
}

fn write_record_literal(
    codegen: &TsCodegen<'_>,
    fields: &handroll::FxHashMap<radix_lexer::Symbol, TypeId>,
    entries: Option<&[radix_hir::HirObjectField]>,
    id: u32,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(entries) = entries else {
        return Err(CodegenError {
            message: "TypeScript record conversion requires object entries".to_owned(),
            args: Vec::new(),
        });
    };
    // A copy-with-changes source is the parser's last entry. It is emitted as
    // the object literal's first spread so the explicit labels win, while the
    // overrides object is the arrow's first argument so it still evaluates
    // before the source, in Faber source order.
    let source = entries.iter().find_map(|entry| match &entry.key {
        HirObjectKey::Spread(source) => Some(source),
        _ => None,
    });
    let mut ordered = entries
        .iter()
        .filter(|entry| !matches!(entry.key, HirObjectKey::Spread(_)))
        .collect::<Vec<_>>();
    ordered.sort_by_key(|entry| match &entry.key {
        HirObjectKey::Ident(name) | HirObjectKey::String(name) => codegen.resolve_symbol(*name),
        HirObjectKey::Spread(_) | HirObjectKey::Computed(_) => "",
    });
    let write_fields = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
        writer.write("{ ");
        let mut wrote_any = false;
        for entry in &ordered {
            if wrote_any {
                writer.write(", ");
            }
            match (&entry.key, &entry.value) {
                (HirObjectKey::Ident(name) | HirObjectKey::String(name), Some(value)) => {
                    if !fields.contains_key(name) {
                        return Err(CodegenError {
                            message: format!(
                                "record construction references unknown field {name:?}"
                            ),
                            args: Vec::new(),
                        });
                    }
                    writer.write(codegen.resolve_symbol(*name));
                    writer.write(": ");
                    generate_expr(codegen, value, writer)?;
                    wrote_any = true;
                }
                (HirObjectKey::Computed(_), _) => {
                    return Err(CodegenError {
                        message: "TypeScript record conversion requires static fields".to_owned(),
                        args: Vec::new(),
                    });
                }
                (HirObjectKey::Spread(_), _) => continue,
                (_, None) => continue,
            }
        }
        writer.write(" }");
        Ok(())
    };
    let Some(source) = source else {
        return write_fields(writer);
    };
    let overrides = codegen.temp_name('o', id);
    let base = codegen.temp_name('s', id);
    writer.write(&format!(
        "(({overrides}, {base}) => ({{ ...{base}, ...{overrides} }}))("
    ));
    write_fields(writer)?;
    writer.write(", ");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// Resolve the TypeScript type rendered for a `∷` cast (Verte) target.
///
/// Serves both Verte emit seams: the generic `as <type>` site and the Struct
/// arm's `Object.assign(new <type>(), …)` constructor (R-D1 residual).
///
/// A cast whose target is a generic type referenced by bare name — `∷ Cista`
/// in the D1 repro — lowers to a bare `Type::Enum`/`Type::Struct` target, so
/// rendering it directly loses the applied type arguments (`as Cista` →
/// TS2314 `Generic type 'Cista' requires 1 type argument(s)`). The typechecker
/// records the effective applied target (witnesses adopted from the
/// expected/return type, or the explicit `Cista<int>` args) on the
/// expression's own checked type (`expr.ty`); when that is an applied form of
/// the same nominal definition, render it instead (`as Cista<number>` /
/// `new Cista<number>()`). Non-generic targets and already-applied targets
/// render unchanged, keeping cast emission byte-identical outside the
/// bare-generic case.
fn verte_cast_target_ts(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    declared: TypeId,
) -> Result<String, CodegenError> {
    if let Some(checked) = expr.ty
        && let Type::Applied(base, _) = codegen.types.get(checked)
        && nominal_types_match(codegen.types.get(*base), codegen.types.get(declared))
    {
        return types::type_to_ts(codegen, checked);
    }
    types::type_to_ts(codegen, declared)
}

/// Whether two types are the same bare nominal definition (struct/enum/
/// interface), ignoring any applied type arguments.
fn nominal_types_match(base: &Type, declared: &Type) -> bool {
    match (base, declared) {
        (Type::Enum(a), Type::Enum(b))
        | (Type::Struct(a), Type::Struct(b))
        | (Type::Interface(a), Type::Interface(b)) => a == b,
        _ => false,
    }
}

/// Resolve the TypeScript constructor-name spelling for an
/// `Object.assign(new <T>(), …)` construction, resolving applied type args
/// from the expression's own checked type (R-D1 residual). A generic class
/// literal — `Cista { res = 1 }` under a `Cista<number>` expected type —
/// carries the applied construction type on its own `ty` (U-D1); rendering
/// the bare `type_ref` loses the args (`new Cista()` → TS2314). Non-generic
/// constructions render unchanged (`new Cista()`), keeping construction
/// emission byte-identical outside the applied-generic case.
fn struct_constructor_ts(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    def_id: DefId,
) -> Result<String, CodegenError> {
    if let Some(checked) = expr.ty
        && let Type::Applied(base, _) = codegen.types.get(checked)
        && matches!(codegen.types.get(*base), Type::Struct(d) if *d == def_id)
    {
        return types::type_to_ts(codegen, checked);
    }
    let target = codegen.type_ref(def_id);
    if target == MissingDefError::MARKER || target == "any" {
        // `generate_expr` wraps this spelling in `new …()`. `new any()` is
        // invalid TypeScript, so use the built-in object constructor while the
        // deferred unresolved-definition diagnostic remains available upstream.
        return Ok("Object".to_owned());
    }
    Ok(target.into_owned())
}

/// Write the head of a coordinate iteration over a native tensor or matrix
/// carrier: the single-evaluation source binding, one nested counted loop per
/// coordinate (outer-first), and the element binding read through `accipe`.
/// The caller writes the loop body, then [`write_coordinate_iteration_tail`].
/// Returns `false` (writing nothing) when the source is not a tensor or matrix.
///
/// Coordinate bindings are part of the HIR contract, not optional metadata. A
/// plain `for...of` preserves the element walk but drops those bindings, which
/// leaves generated TypeScript with unresolved names. Native carriers expose
/// their runtime shape, so every loop bound is read from the carrier's `shape`
/// at run time and the target keeps the source's nested, outer-first coordinate
/// order without requiring compile-time literal dimensions.
pub(super) fn write_coordinate_iteration_head(
    codegen: &TsCodegen<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: DefId,
    mutable: bool,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(iter_ty) = iter
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    else {
        return Ok(false);
    };
    if !matches!(iter_ty, Type::Tensor(_, _) | Type::Matrix(_, _)) {
        return Ok(false);
    }

    let source = codegen.temp_name('t', iter.id.0);
    writer.write("const ");
    writer.write(&source);
    writer.write(" = ");
    generate_expr(codegen, iter, writer)?;
    writer.write("; ");

    for (axis, (coordinate, _name)) in coordinates.iter().enumerate() {
        writer.write("for (let ");
        writer.write(codegen.resolve_def(*coordinate));
        writer.write(" = 0; ");
        writer.write(codegen.resolve_def(*coordinate));
        writer.write(" < ");
        writer.write(&source);
        writer.write(".shape[");
        writer.write(&axis.to_string());
        writer.write("]; ");
        writer.write(codegen.resolve_def(*coordinate));
        writer.write("++) { ");
    }

    writer.write(if mutable { "let " } else { "const " });
    writer.write(codegen.resolve_def(binding));
    writer.write(" = ");
    writer.write(&source);
    writer.write(".accipe([");
    for (idx, (coordinate, _name)) in coordinates.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(codegen.resolve_def(*coordinate));
    }
    writer.write("])!");
    writer.write("; ");
    Ok(true)
}

/// The `ex` walk over an ordo's members: one array of the unit-variant consts
/// in declaration order, so discriminants never reorder the walk
/// (corpus/reference/concept/ordo-iteration-order/ordo-iteration-order.fab). A variant that carries fields is not
/// a member worth iterating, and an enum without a local declaration cannot be
/// enumerated here — both refuse by name rather than silently emitting the
/// bare type.
fn write_ordo_member_iter_source(
    codegen: &TsCodegen<'_>,
    def: DefId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let refusal = || {
        CodegenError::not_yet(
            "ordo iteration over this enum is not supported on the ts target".to_owned(),
            vec![DiagnosticArg::new("issue", "ts_ordo_iteration_unsupported")],
        )
    };
    let Some(enum_item) = codegen.enum_item(def) else {
        return Err(refusal());
    };
    if !enum_item.commune_fields.is_empty()
        || enum_item.variants.is_empty()
        || enum_item
            .variants
            .iter()
            .any(|variant| !variant.fields.is_empty())
    {
        return Err(refusal());
    }
    writer.write(" of [");
    for (index, variant) in enum_item.variants.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if let Some(status) = codegen.frame_status_value(variant.def_id) {
            writer.write(&codegen.runtime_helper(status));
        } else {
            writer.write(codegen.resolve_def(variant.def_id));
        }
    }
    writer.write("]");
    Ok(())
}

/// Close the counted loops opened by [`write_coordinate_iteration_head`].
pub(super) fn write_coordinate_iteration_tail(
    coordinates: &[(DefId, Symbol)],
    writer: &mut CodeWriter,
) {
    for _ in coordinates {
        writer.write(" }");
    }
}

/// Emit the target-side iterator for a typed Faber `itera` source.
///
/// JavaScript's `for...in` walks string-named object properties. That is not
/// Faber `itera de`: arrays produce numeric indices and maps produce their
/// declared key type. Map value iteration also needs `.values()` because a
/// bare JavaScript `Map` iterator yields key-value tuples, and a tensor walks
/// its lanes through `.planata()`.
pub(super) fn write_itera_source(
    codegen: &TsCodegen<'_>,
    mode: HirForMode,
    iter: &HirExpression,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let projection = iter.ty.and_then(|ty| {
        let iter_ty = normalize_receiver_type(codegen.types.get(ty), codegen);
        match (mode, iter_ty) {
            (HirForMode::Ref, Type::Array(_) | Type::BoundedArray { .. } | Type::Map(_, _)) => {
                Some("keys")
            }
            (HirForMode::From, Type::Map(_, _)) => Some("values"),
            // A tensor carrier is not iterable; the coordinate-free walk reads
            // the lanes in row-major order, whatever the run-time extents.
            (HirForMode::From, Type::Tensor(_, _)) => Some("flatten"),
            _ => None,
        }
    });

    // `itera ex` over text binds the `s[i]` element row (`ascii<1>`, a
    // one-character string, D19.4): walk code points. Non-ASCII code points
    // pass through untrapped (pre-D19.4 behaviour) until D10 (`littera`).
    let is_text = matches!(mode, HirForMode::From)
        && iter.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Primitive(Primitive::String | Primitive::Ascii)
            )
        });
    if is_text {
        writer.write(" of Array.from(");
        generate_expr(codegen, iter, writer)?;
        writer.write(")");
        return Ok(());
    }

    // `for from <Ordo> let <member>` walks the declared members. A bare ordo
    // type is not a value here — the target spells it as a type alias plus
    // module-scope unit-variant consts — so the loop source is the array of
    // those consts (E0423/TS2693 parity with the rust backend).
    if matches!(mode, HirForMode::From)
        && let Some(Type::Enum(def)) = iter
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        && matches!(iter.kind, HirExpressionKind::Path(path_def) if path_def == *def)
    {
        return write_ordo_member_iter_source(codegen, *def, writer);
    }

    if let Some(projection) = projection {
        if matches!(projection, "keys" | "values")
            && loop_body_stores_into_iterated_map(codegen, iter, body)
        {
            writer.write(" of ");
            return write_size_guarded_map_source(codegen, iter, projection, writer);
        }
        writer.write(" of (");
        generate_expr(codegen, iter, writer)?;
        writer.write(").");
        writer.write(projection);
        writer.write("()");
    } else {
        // `itera ex` over a failable generator call stays lazy: the failure
        // `Result` is the completed step's value, so a delegating generator
        // yields each item as the consumer asks and throws the failure
        // sentinel only when the source completes. Materializing the walk
        // first would reorder the source's side effects against the body's.
        if matches!(mode, HirForMode::From)
            && let HirExpressionKind::Call(callee, _, _, None) = &iter.kind
            && matches!(callee.kind, HirExpressionKind::Path(def_id) if codegen.is_generator_def(def_id))
            && codegen.is_direct_failable_call(iter)
        {
            let is_async_cursor = iter
                .ty
                .is_some_and(|ty| matches!(codegen.types.get(ty), Type::AsyncCursor(_, _)));
            let (fn_head, iter_sym, next_call) = if is_async_cursor {
                (
                    " of (async function* () { const __it = (",
                    ")[Symbol.asyncIterator](); ",
                    "await __it.next()",
                )
            } else {
                (
                    " of (function* () { const __it = (",
                    ")[Symbol.iterator](); ",
                    "__it.next()",
                )
            };
            writer.write(fn_head);
            generate_expr(codegen, iter, writer)?;
            writer.write(iter_sym);
            writer.write(&format!(
                "let __s = {next_call}; while (!__s.done) {{ yield __s.value; __s = {next_call}; }} const __r: any = __s.value; if (__r && typeof __r === \"object\" && __r.ok === false) {{ throw {{ __faberFail: true, error: __r.error }}; }} }})()"
            ));
            return Ok(());
        }
        writer.write(match mode {
            HirForMode::From | HirForMode::Range => " of ",
            HirForMode::Ref => " in ",
        });
        generate_expr(codegen, iter, writer)?;
    }
    Ok(())
}

/// Emits a single-evaluation outer Valor tag check with a native-carrier fallback.
///
/// WHY: typed `value` conversions carry an explicit tag, while `est nihil` and
/// dynamic values can still arrive as raw JavaScript primitives.
fn write_type_check_expr(
    codegen: &TsCodegen<'_>,
    positive: bool,
    expr: &HirExpression,
    ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A statically optional, non-dynamic scrutinee (`T ∪ nihil`) has only the
    // native-carrier representation, so a plain `== null` probe is exact — and,
    // unlike the tagged-carrier closure below, it lets TypeScript flow-narrow
    // the binding in the guarded branch (`x non est nihil { x.len … }`).
    if is_nihil_target(codegen.types.get(ty), codegen) && is_native_optional_expr(codegen, expr) {
        writer.write("(");
        generate_expr(codegen, expr, writer)?;
        writer.write(if positive { " == null)" } else { " != null)" });
        return Ok(());
    }

    let Some(body) = value_check_body(codegen.types.get(ty), codegen, "value") else {
        return Err(CodegenError {
            message: "`est` target type does not correspond to a Valor variant".to_owned(),
            args: Vec::new(),
        });
    };

    if !positive {
        writer.write("!(");
    }
    // An `any` parameter keeps the raw carrier probe independent of the
    // scrutinee's static type. Passing it as an argument also avoids shadowing
    // a source binding named `value` in a local initializer.
    writer.write("((value: any)");
    if let Some(predicate) = value_check_predicate(codegen, ty) {
        writer.write(&format!(": value is {predicate}"));
    }
    writer.write(" => { ");
    writer.write(&body);
    writer.write(" }) (");
    generate_expr(codegen, expr, writer)?;
    writer.write(")");
    if !positive {
        writer.write(")");
    }
    Ok(())
}

/// Optional parameter slots keep their absence fact in `HirParam::optional`,
/// not in the path's payload type. Use that same fact as `write_params` so
/// the null probe stays visible to TypeScript's control-flow analysis.
fn is_native_optional_expr(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    if is_native_optional(codegen, expr.ty) {
        return true;
    }
    let HirExpressionKind::Path(def) = &expr.kind else {
        return false;
    };
    codegen
        .optional_param_type(*def)
        .is_some_and(|ty| is_native_optional_payload(codegen, ty))
}

fn is_native_optional_payload(codegen: &TsCodegen<'_>, ty: TypeId) -> bool {
    !matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen),
        Type::Primitive(Primitive::Value | Primitive::Unknown | Primitive::Json)
            | Type::Union(_)
            | Type::Option(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
    )
}

/// Whether `ty` is `T ∪ nihil` with every other member a concrete value type,
/// i.e. a carrier that can never hold a tagged `value` (so `null`/`undefined`
/// is the only spelling of the absent case).
fn is_native_optional(codegen: &TsCodegen<'_>, ty: Option<TypeId>) -> bool {
    let Some(ty) = ty else {
        return false;
    };
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Option(inner) => is_native_optional_payload(codegen, *inner),
        Type::Union(members) => {
            let is_nihil = |member: &TypeId| {
                matches!(
                    normalize_receiver_type(codegen.types.get(*member), codegen),
                    Type::Primitive(Primitive::None)
                )
            };
            members.iter().any(is_nihil)
                && members.len() > 1
                && members
                    .iter()
                    .filter(|m| !is_nihil(m))
                    .all(|m| is_native_optional_payload(codegen, *m))
        }
        _ => false,
    }
}

fn is_nihil_target(ty: &Type, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        normalize_receiver_type(ty, codegen),
        Type::Primitive(Primitive::None)
    )
}

/// The `value` integer tests: `inf` (every integer) and the bounded family
/// (`int`, `int<w>`, `u64`, … — only an integer inside `i64`).
#[derive(Clone, Copy)]
enum ValorIntegerTest {
    Inf,
    FitsInt,
}

fn value_integer_test(ty: &Type, codegen: &TsCodegen<'_>) -> Option<ValorIntegerTest> {
    match normalize_receiver_type(ty, codegen) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => {
            Some(ValorIntegerTest::FitsInt)
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => {
            Some(ValorIntegerTest::Inf)
        }
        Type::SizedNumeric(Primitive::Int, width) if width.integer_range().is_some() => {
            Some(ValorIntegerTest::FitsInt)
        }
        Type::ModularWord(_) | Type::SaturatingWord(_) => Some(ValorIntegerTest::FitsInt),
        _ => None,
    }
}

/// JavaScript statements that decide a `valor` type test over `value: any`.
///
/// WHY: the integer carrier is a boxed `Numerus` whose payload is a JS number
/// or a bigint (the `inf` carrier), or an unboxed raw number/bigint. `is inf`
/// holds for every integer; `is int` only inside `i64` (the runner's carrier
/// law), so a bigint past `i64` is `inf` but not `int`. A fractional number is
/// neither.
fn value_check_body(ty: &Type, codegen: &TsCodegen<'_>, value: &str) -> Option<String> {
    if let Some(test) = value_integer_test(ty, codegen) {
        let bounded = matches!(test, ValorIntegerTest::FitsInt);
        return Some(format!(
            "return {}({value}, {bounded});",
            codegen.runtime_helper(&VALOR_IS_INTEGER)
        ));
    }
    // A genus keeps its name through the box; a tensor keeps its kind, and a
    // boxed tensor is not a `lista` (tests against the tensor carrier probe
    // the raw class). A genus instance is either the raw class carrier or the
    // boxed value that carries the genus kind, so test both: an unboxed class
    // value has no `__faberValorKind` member.
    match normalize_receiver_type(ty, codegen) {
        // A union variant is a tagged object, not a class: `x is Variant`
        // reads the discriminant and the owning enum marker so same-named
        // variants from different enums stay distinct.
        Type::Struct(def_id) if codegen.variant_fields(*def_id).is_some() => {
            // The discriminant carries the tag value (source spelling), not
            // the target identifier the variant const may be renamed to.
            let enum_check = codegen
                .variant_enum_def(*def_id)
                .map(|enum_def| {
                    format!(
                        " && {value}[Symbol.for(\"faber.variant.enum\")] === {:?}",
                        codegen.enum_marker_id(enum_def)
                    )
                })
                .unwrap_or_default();
            return Some(format!(
                "return {value} !== null && typeof {value} === \"object\" && {value}.{} === {:?}{enum_check};",
                codegen.enum_discriminant_name(*def_id),
                codegen.source_def_name(*def_id)
            ));
        }
        Type::Struct(def_id) => {
            return Some(format!(
                "return {value} instanceof {} || ({value} !== null && typeof {value} === \"object\" && {value}.__faberValorKind === {:?});",
                codegen.type_ref(*def_id),
                codegen.resolve_def(*def_id)
            ));
        }
        Type::Tensor(_, _) => {
            return Some(format!(
                "return {value} instanceof {};",
                codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR)
            ));
        }
        // An anonymous record is a plain JavaScript object: a class instance
        // (named struct or genus) carries its own prototype, and arrays, maps,
        // sets and tensors carry theirs. A nominal struct payload is therefore
        // never a record. Union variants are plain objects but carry an enum marker.
        Type::Record(_) => {
            return Some(format!(
                "return {value} !== null && typeof {value} === \"object\" && Object.getPrototypeOf({value}) === Object.prototype && !(Symbol.for(\"faber.variant.enum\") in {value});"
            ));
        }
        Type::Union(members) => {
            let mut parts = Vec::with_capacity(members.len());
            for member in members {
                let body = value_check_body(codegen.types.get(*member), codegen, value)?;
                let expr = body
                    .strip_prefix("return ")
                    .and_then(|rest| rest.strip_suffix(';'))?;
                parts.push(format!("({expr})"));
            }
            if parts.is_empty() {
                return Some("return false;".to_owned());
            }
            return Some(format!("return {};", parts.join(" || ")));
        }
        Type::Option(inner) => {
            let inner_body = value_check_body(codegen.types.get(*inner), codegen, value)?;
            let inner_expr = inner_body
                .strip_prefix("return ")
                .and_then(|rest| rest.strip_suffix(';'))?;
            let nil_body = value_check_body(&Type::Primitive(Primitive::None), codegen, value)?;
            let nil_expr = nil_body
                .strip_prefix("return ")
                .and_then(|rest| rest.strip_suffix(';'))?;
            return Some(format!("return ({inner_expr}) || ({nil_expr});"));
        }
        _ => {}
    }
    let tag = type_check_variant(ty, codegen)?;
    Some(format!(
        "return {}({value}, \"{tag}\");",
        codegen.runtime_helper(&VALOR_IS)
    ))
}

/// The TypeScript type a type-test closure asserts, so the tested binding
/// narrows inside the guarded branch (`v is A { v.x }` over `A ∪ B`).
///
/// WHY: only the carriers whose runtime test is exact get a predicate: a genus
/// instance and a bounded integer. An `inf` probe, a boxed tensor, a union
/// variant (a tagged object whose name is a constructor function, not a type)
/// and the tagged-text probes keep the plain boolean closure.
fn value_check_predicate(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<String> {
    let ty_ref = codegen.types.get(ty);
    match normalize_receiver_type(ty_ref, codegen) {
        Type::Struct(def_id) if codegen.variant_fields(*def_id).is_none() => {
            types::type_to_ts(codegen, ty).ok()
        }
        _ if matches!(
            value_integer_test(ty_ref, codegen),
            Some(ValorIntegerTest::FitsInt)
        ) =>
        {
            types::type_to_ts(codegen, ty).ok()
        }
        Type::Primitive(Primitive::None) => Some("null | undefined".to_owned()),
        _ => None,
    }
}

fn type_check_variant(ty: &Type, codegen: &TsCodegen<'_>) -> Option<&'static str> {
    match normalize_receiver_type(ty, codegen) {
        Type::Primitive(Primitive::None) => Some("Nihil"),
        Type::Primitive(Primitive::Bool) => Some("Bivalens"),
        Type::Primitive(Primitive::Float) => Some("Fractus"),
        Type::Primitive(Primitive::String) => Some("Textus"),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => Some("Instans"),
        Type::Array(_) => Some("Lista"),
        Type::Map(_, _) => Some("Tabula"),
        _ => None,
    }
}

pub(crate) fn write_expr_args(
    codegen: &TsCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_call_arg_list(codegen, args, writer, false)
}

/// Write call arguments that cross a target-native import boundary: a Faber
/// absence becomes JavaScript `undefined`, which is what foreign defaults and
/// `x?: T` / `=== undefined` checks observe.
fn write_target_import_args(
    codegen: &TsCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_call_arg_list(codegen, args, writer, true)
}

fn write_call_arg_list(
    codegen: &TsCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
    foreign_boundary: bool,
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        // A `mut` argument passes the box the wrapping call declared; the box
        // name replaces the raw value here.
        if let Some(box_name) = codegen.mut_arg_box(arg.expr.id) {
            if arg.spread {
                writer.write("...");
            }
            writer.write(&box_name);
            continue;
        }
        if arg.spread {
            writer.write("...");
            if foreign_boundary {
                write_foreign_spread(codegen, &arg.expr, writer)?;
            } else {
                generate_expr_bare(codegen, &arg.expr, writer)?;
            }
            continue;
        }
        write_call_arg(codegen, arg, foreign_boundary, writer)?;
    }
    Ok(())
}

/// Copy arguments at their evaluation point, before later arguments can mutate them.
pub(crate) fn write_call_arg(
    codegen: &TsCodegen<'_>,
    arg: &HirCallArg,
    foreign_boundary: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let copy = arg.marker == Some(radix_hir::HirArgMarker::Copy);
    if copy {
        writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
        writer.write("(");
    }
    if foreign_boundary {
        write_foreign_arg(codegen, &arg.expr, writer)?;
    } else {
        generate_expr_bare(codegen, &arg.expr, writer)?;
    }
    if copy {
        writer.write(")");
    }
    Ok(())
}

/// Whether `expr` is a Faber absence crossing into a target-native call: the
/// null literal, a value typed `none`, an optional parameter slot (its absence
/// lives in `HirParam::optional`, not the payload type), a native optional, or
/// a dynamic target value.
fn is_foreign_absence(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        return true;
    }
    if is_native_optional_expr(codegen, expr) {
        return true;
    }
    expr.ty.is_some_and(|ty| {
        matches!(codegen.types.get(ty), Type::Primitive(Primitive::Unknown))
            || is_nihil_target(codegen.types.get(ty), codegen)
    })
}

/// Preserve iteration order and evaluate the spread operand once.
pub(crate) fn write_foreign_spread(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("Array.from(");
    generate_expr_bare(codegen, expr, writer)?;
    writer.write(", (value) => value ?? undefined)");
    Ok(())
}

fn write_foreign_arg(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !is_foreign_absence(codegen, expr) {
        return generate_expr_bare(codegen, expr, writer);
    }
    // A literal null converts directly: `(null ?? undefined)` is always-nullish
    // and TypeScript rejects it as TS2871.
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Nil)) {
        writer.write("undefined");
        return Ok(());
    }
    writer.write("(");
    generate_expr_bare(codegen, expr, writer)?;
    writer.write(" ?? undefined)");
    Ok(())
}

/// Store `value_text` into the writable place `target`, using the carrier's own
/// write form (tensor `.ponde`, map `.set`, array/field lvalue). This is
/// [`write_assign_expr`] with an already-spelled right side, so a call can copy
/// a `mut` box back into a projected place.
pub(crate) fn write_place_store_text(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    value_text: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Index(object, index) = &target.kind {
        if is_tensor_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".ponde(");
            write_tensor_index_arg(codegen, index, writer)?;
            writer.write(", ");
            writer.write(value_text);
            writer.write(")");
            return Ok(());
        }
        if is_matrix_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".ponde(");
            write_tensor_index_arg(codegen, index, writer)?;
            writer.write(", ");
            writer.write(value_text);
            writer.write(")");
            return Ok(());
        }
        if is_map_expr(object, codegen) {
            generate_expr(codegen, object, writer)?;
            writer.write(".set(");
            generate_expr(codegen, index, writer)?;
            writer.write(", ");
            writer.write(value_text);
            writer.write(")");
            return Ok(());
        }
        if is_array_expr(object, codegen) {
            // The checked IIFE used for array reads is not an assignment target
            // (TS2364); the store keeps the native array lvalue, as
            // [`write_assign_expr`] does.
            generate_expr(codegen, object, writer)?;
            writer.write("[");
            write_bracket_index(codegen, index, writer)?;
            writer.write("] = ");
            writer.write(value_text);
            return Ok(());
        }
    }
    emit_narrow_store_target(codegen, target, writer)?;
    writer.write(" = ");
    writer.write(value_text);
    Ok(())
}

/// Emit `receiver.limes(policy)` for a tensor edge view.
///
/// The policy is a type argument (`limes<clamp>()` / `limes<ZeroGhost>()`),
/// which the generic method path erases. A forwarded type parameter is a
/// run-time parameter local; a concrete policy is a built-in marker or a
/// constructed instance of the custom policy genus for its `remap`/`transform`.
fn try_generate_limes_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method: Symbol,
    type_args: &[TypeId],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(method))
        != Some(radix_intrinsics::IntrinsicId::Edge)
        || !is_tensor_expr(receiver, codegen)
    {
        return Ok(false);
    }
    let Some(policy) = edge_policy_arg(codegen, type_args.first()) else {
        return Ok(false);
    };
    generate_expr(codegen, receiver, writer)?;
    writer.write(".limes(");
    writer.write(&policy);
    writer.write(")");
    Ok(true)
}

/// The runtime value for a `limes` policy type argument.
fn edge_policy_arg(codegen: &TsCodegen<'_>, ty: Option<&TypeId>) -> Option<String> {
    let ty = ty?;
    // A forwarded policy type parameter is a leading run-time parameter.
    if let Type::Param(sym) = codegen.types.get(*ty)
        && let Some(local) = codegen.size_binding(*sym)
    {
        return Some(local);
    }
    let policy_base = match codegen.types.get(*ty) {
        Type::Applied(base, _) => codegen.types.get(*base),
        other => other,
    };
    match policy_base {
        Type::TensorEdgePolicy(policy) => {
            let kind = match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => "clamp",
                radix_types::BuiltinTensorEdgePolicy::Reflect => "reflect",
                radix_types::BuiltinTensorEdgePolicy::Wrap => "wrap",
            };
            Some(format!("{{ kind: {kind:?} }}"))
        }
        Type::Struct(def) => Some(format!("new {}()", codegen.type_ref(*def))),
        _ => None,
    }
}

/// Emit a tensor method call's arguments, solving a shape-argument inference
/// hole (`reshape([_, 2])`, `expanded([_, 3])`) from the call's resolved result
/// shape.
///
/// HIR types the call with the solved shape while the authored shape argument
/// keeps its `_`; the hole at position `i` is the result shape's axis `i`, so
/// the emitter reads the witness from the call type instead of declining.
fn write_tensor_method_args(
    codegen: &TsCodegen<'_>,
    call: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_dims = match call
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Tensor(_, shape)) => Some(index_dims(*shape, codegen)),
        _ => None,
    };
    let index_method = match &call.kind {
        HirExpressionKind::MethodCall(_, method, _, _, _) => {
            matches!(
                radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)),
                Some(radix_intrinsics::IntrinsicId::Get | radix_intrinsics::IntrinsicId::Set)
            ) || matches!(
                codegen.resolve_symbol(*method),
                "accipeChecked" | "pondeChecked"
            )
        }
        _ => false,
    };
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if arg.spread {
            writer.write("...");
        }
        if index_method && idx == 0 {
            write_tensor_index_arg(codegen, &arg.expr, writer)?;
            continue;
        }
        match result_dims.as_deref() {
            Some(dims) => write_shape_array_arg(codegen, &arg.expr, dims, writer)?,
            None if is_array_expr(&arg.expr, codegen) => {
                writer.write("Array.from(");
                generate_expr_bare(codegen, &arg.expr, writer)?;
                writer.write(", Number)");
            }
            None => generate_expr_bare(codegen, &arg.expr, writer)?,
        }
    }
    Ok(())
}

/// The axes of a shape index, as a list.
fn index_dims(shape: radix_types::IndexId, codegen: &TsCodegen<'_>) -> Vec<radix_types::IndexId> {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        _ => vec![shape],
    }
}

/// Emit one argument of a tensor method call; an array argument carrying an
/// `Infer` shape hole renders each hole as the result shape's axis at the same
/// position. Any other argument is emitted unchanged.
fn write_shape_array_arg(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    result_dims: &[radix_types::IndexId],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Array(elements) = &expr.kind else {
        if is_array_expr(expr, codegen) {
            writer.write("Array.from(");
            generate_expr_bare(codegen, expr, writer)?;
            writer.write(", Number)");
            return Ok(());
        }
        return generate_expr_bare(codegen, expr, writer);
    };
    if !elements
        .iter()
        .any(|element| matches!(element, HirArrayElement::Infer(_)))
    {
        writer.write("Array.from(");
        generate_expr_bare(codegen, expr, writer)?;
        writer.write(", Number)");
        return Ok(());
    }
    writer.write("[");
    for (idx, element) in elements.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        match element {
            HirArrayElement::Infer(_) => {
                let dim = result_dims
                    .get(idx)
                    .and_then(|dim| dim_source(*dim, codegen, 0));
                let Some(dim) = dim else {
                    return Err(unresolved_shape_hole());
                };
                writer.write(&dim);
            }
            HirArrayElement::Expr(value) => generate_expr_bare(codegen, value, writer)?,
            HirArrayElement::Spread(value) => {
                writer.write("...");
                generate_expr(codegen, value, writer)?;
            }
        }
    }
    writer.write("]");
    Ok(())
}

/// The fail-closed error for a shape hole no resolved result shape witnesses.
fn unresolved_shape_hole() -> CodegenError {
    CodegenError {
        message: "unresolved shape inference hole reached TypeScript codegen".to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "ts_shape_inference_hole_unresolved",
        )],
    }
}

/// Emit an imported namespace function call's leading run-time arguments in the callee's
/// declaration order: witness-less size parameters first, then forwarded edge-policy parameters,
/// then the value arguments. The provider declares both sets ahead of the value parameters (size
/// parameters, then policy parameters), so a callee needing both keeps them all.
pub(crate) fn write_external_runtime_method_args(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    type_args: &[TypeId],
    size_params: Option<&[crate::module::ExternalSizeParam]>,
    policy_params: Option<&[(usize, radix_lexer::Symbol)]>,
    word_params: Option<&[(usize, radix_lexer::Symbol, radix_hir::WordPolicySlot)]>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut first = true;
    if let Some(params) = size_params {
        write_external_size_prefix(codegen, expr, type_args, params, writer, &mut first)?;
    }
    if let Some(params) = policy_params {
        write_external_policy_prefix(codegen, type_args, params, writer, &mut first)?;
    }
    if let Some(params) = word_params {
        write_word_policy_prefix(codegen, expr, type_args, params, writer, &mut first)?;
    }
    if !first && !args.is_empty() {
        writer.write(", ");
    }
    write_expr_args(codegen, args, writer)
}

/// Write the leading run-time size arguments of an imported call, advancing
/// `first` for each argument written.
fn write_external_size_prefix(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    type_args: &[TypeId],
    params: &[crate::module::ExternalSizeParam],
    writer: &mut CodeWriter,
    first: &mut bool,
) -> Result<(), CodegenError> {
    let size_args: Vec<TypeId> = type_args
        .iter()
        .copied()
        .filter(|ty| {
            matches!(codegen.types.get(*ty), Type::Param(sym)
                if radix_types::parse_explicit_size(codegen.resolve_symbol(*sym)).is_some())
        })
        .collect();
    for param in params {
        if !*first {
            writer.write(", ");
        }
        *first = false;
        if let Some(ty) = size_args.get(param.index) {
            let value = call_size_value(codegen, Some(ty), param.name)?;
            writer.write(&value);
        } else if params.len() == 1
            && param.whole_shape
            && let Some(ty) = expr.ty
            && let Type::Tensor(_, shape) = normalize_receiver_type(codegen.types.get(ty), codegen)
        {
            write_shape_literal(*shape, codegen, writer)?;
        } else {
            call_size_value(codegen, None, param.name)?;
        }
    }
    Ok(())
}

/// Write the leading forwarded edge-policy arguments of an imported call,
/// advancing `first` for each argument written. The policy value comes from the
/// call's unmarked type argument at the callee's type-parameter position.
fn write_external_policy_prefix(
    codegen: &TsCodegen<'_>,
    type_args: &[TypeId],
    params: &[(usize, radix_lexer::Symbol)],
    writer: &mut CodeWriter,
    first: &mut bool,
) -> Result<(), CodegenError> {
    let type_only_args: Vec<TypeId> = type_args
        .iter()
        .copied()
        .filter(|ty| {
            !matches!(codegen.types.get(*ty), Type::Param(sym)
                if radix_types::parse_explicit_size(codegen.resolve_symbol(*sym)).is_some())
        })
        .collect();
    for (index, name) in params {
        let value =
            edge_policy_arg(codegen, type_only_args.get(*index)).ok_or_else(|| CodegenError {
                message: format!(
                    "edge policy `{}` has no run-time value in scope at the TypeScript call site",
                    codegen.resolve_symbol(*name)
                ),
                args: vec![DiagnosticArg::new("issue", "ts_edge_policy_unbound")],
            })?;
        if !*first {
            writer.write(", ");
        }
        *first = false;
        writer.write(&value);
    }
    Ok(())
}

/// Read the checker's resolved generic row: its bindings are in declaration
/// order, even when the explicit list contains only policy arguments.
/// Specialized clones substitute concrete words directly into `type_args`,
/// so fall back to those substituted words when the enclosing binding is gone.
fn write_word_policy_prefix(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    type_args: &[TypeId],
    params: &[(usize, Symbol, radix_hir::WordPolicySlot)],
    writer: &mut CodeWriter,
    first: &mut bool,
) -> Result<(), CodegenError> {
    let row = codegen
        .types
        .resolved_generic_calls
        .iter()
        .rev()
        .find(|row| row.call_id == Some(expr.id));
    let explicit_words: Vec<&str> = type_args
        .iter()
        .filter_map(|ty| {
            let Type::Param(sym) = codegen.types.get(*ty) else {
                return None;
            };
            radix_types::parse_explicit_policy(codegen.resolve_symbol(*sym))
        })
        .collect();
    for (param_pos, &(index, name, slot)) in params.iter().enumerate() {
        let witness = row
            .and_then(|row| row.bindings.get(index))
            .filter(|binding| binding.name == name)
            .map(|binding| binding.witness);
        let policy_ordinal = row.map_or(param_pos, |row| {
            row.bindings
                .iter()
                .take(index)
                .filter(|binding| matches!(binding.witness, radix_types::GenericWitness::Policy(_)))
                .count()
        });
        let valid_for_slot = |word: &str| match slot {
            radix_hir::WordPolicySlot::RopeLayout => matches!(word, "interleaved" | "half"),
            radix_hir::WordPolicySlot::SoftmaxMask => matches!(word, "full" | "causal"),
        };
        let explicit_concrete = || {
            explicit_words
                .get(policy_ordinal)
                .copied()
                .filter(|word| valid_for_slot(word))
                .map(|word| format!("{word:?}"))
        };
        let value = match witness {
            Some(radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(
                word,
            ))) => Some(format!("{:?}", codegen.resolve_symbol(word))),
            Some(radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Param(
                outer,
            ))) => codegen.size_binding(outer).or_else(explicit_concrete),
            _ => explicit_concrete(),
        }
        .ok_or_else(|| CodegenError {
            message: format!(
                "word policy `{}` has no run-time value in scope at the TypeScript call site",
                codegen.resolve_symbol(name)
            ),
            args: vec![DiagnosticArg::new("issue", "ts_word_policy_unbound")],
        })?;
        if !*first {
            writer.write(", ");
        }
        *first = false;
        writer.write(&value);
    }
    Ok(())
}

/// Emit a direct call's arguments, prefixed by the run-time size values a
/// witness-less size-parametric callee expects.
///
/// A callee whose body needs a size name no tensor parameter witnesses takes
/// that size as a leading run-time parameter (`function make(H: number, ...)`).
/// The value comes from the call's explicit size argument, in the callee's
/// declared type-parameter order. A literal argument renders directly; a
/// forwarded caller size renders its bound local. A call that supplies no value
/// declines by name rather than emitting a mismatch.
fn write_call_args_with_sizes(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    callee: &HirExpression,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut first = true;
    // The explicit list binds by marker: a `size` argument fills the next
    // size parameter, an unmarked one the next type parameter.
    let (size_args, type_only_args): (Vec<TypeId>, Vec<TypeId>) =
        type_args.iter().copied().partition(|ty| {
            matches!(codegen.types.get(*ty), Type::Param(sym)
                if radix_types::parse_explicit_size(codegen.resolve_symbol(*sym)).is_some())
        });
    if let HirExpressionKind::Path(def_id) = callee.kind
        && let Some(sizes) = codegen.runtime_size_params(def_id)
    {
        for param in sizes {
            let value = match call_size_value(codegen, size_args.get(param.index), param.name) {
                Ok(value) => value,
                Err(_error)
                    if param.fallback && call_has_present_size_witness(args, &param.witnesses) =>
                {
                    "undefined".to_owned()
                }
                Err(error) => return Err(error),
            };
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&value);
        }
    }
    if let HirExpressionKind::Path(def_id) = callee.kind
        && let Some(policies) = codegen.runtime_policy_params(def_id)
    {
        for (index, name) in policies {
            let value = edge_policy_arg(codegen, type_only_args.get(*index)).ok_or_else(|| {
                CodegenError {
                    message: format!(
                        "edge policy `{}` has no run-time value in scope at the TypeScript call site",
                        codegen.resolve_symbol(*name)
                    ),
                    args: vec![DiagnosticArg::new("issue", "ts_edge_policy_unbound")],
                }
            })?;
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&value);
        }
    }
    if let HirExpressionKind::Path(def_id) = callee.kind
        && let Some(params) = codegen.runtime_word_policy_params(def_id)
    {
        write_word_policy_prefix(codegen, expr, type_args, params, writer, &mut first)?;
    }
    let foreign_callee = matches!(callee.kind, HirExpressionKind::Path(def_id)
        if codegen.is_target_import_binding(def_id));
    for arg in args {
        if !first {
            writer.write(", ");
        }
        first = false;
        // A `mut` argument passes the box the wrapping call declared; the box
        // name replaces the raw value here.
        if let Some(box_name) = codegen.mut_arg_box(arg.expr.id) {
            if arg.spread {
                writer.write("...");
            }
            writer.write(&box_name);
            continue;
        }
        if arg.spread {
            writer.write("...");
            if foreign_callee {
                write_foreign_spread(codegen, &arg.expr, writer)?;
            } else {
                generate_expr_bare(codegen, &arg.expr, writer)?;
            }
            continue;
        }
        write_call_arg(codegen, arg, foreign_callee, writer)?;
    }
    Ok(())
}

/// True when one of the callee's witness parameters for a size has a present
/// (non-null) argument. A call that leaves every witness absent has none, so an
/// explicit size fallback stays required.
fn call_has_present_size_witness(args: &[HirCallArg], witnesses: &[usize]) -> bool {
    witnesses.iter().any(|position| {
        args.get(*position).is_some_and(|arg| {
            !matches!(arg.expr.kind, HirExpressionKind::Literal(HirLiteral::Nil))
        })
    })
}

/// One witness-less size argument's TypeScript value expression.
pub(super) fn call_size_value(
    codegen: &TsCodegen<'_>,
    ty: Option<&TypeId>,
    size: Symbol,
) -> Result<String, CodegenError> {
    let name = codegen.resolve_symbol(size).to_owned();
    if let Some(ty) = ty
        && let Type::Param(sym) = codegen.types.get(*ty)
    {
        match radix_types::parse_explicit_size(codegen.resolve_symbol(*sym)) {
            Some(radix_types::ExplicitSize::Natural(value)) => return Ok(value.to_string()),
            Some(radix_types::ExplicitSize::Shape(dims)) => {
                // `size [2, 3]` is one whole-shape argument: the callee's
                // runtime shape parameter takes the array itself.
                return Ok(format!(
                    "[{}]",
                    dims.iter()
                        .map(u64::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            Some(radix_types::ExplicitSize::Name(operand)) => {
                if let Some(bound) = codegen.size_binding_named(operand) {
                    return Ok(bound);
                }
            }
            None => {}
        }
    }
    Err(CodegenError {
        message: format!(
            "size parameter `{name}` has no run-time value in scope at the TypeScript call site"
        ),
        args: vec![
            DiagnosticArg::new("issue", "ts_size_value_unbound"),
            DiagnosticArg::new("size", name),
        ],
    })
}

/// Recover a fixed-arity call whose one source argument spreads a list.
///
/// Faber's typechecker accepts `functio(sparge xs)` when every fixed parameter
/// can consume the list element type. TypeScript requires a tuple for a
/// spread into fixed parameters, so preserve one evaluation of the source
/// expression and assert the already-checked positional shape at this seam.
fn try_generate_spread_call(
    codegen: &TsCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if args.len() != 1 || !args[0].spread {
        return Ok(false);
    }
    let parameter_types = if let Some(callee_ty) = callee.ty {
        match normalize_receiver_type(codegen.types.get(callee_ty), codegen) {
            Type::Func(sig) => sig.params.iter().map(|param| param.ty).collect(),
            _ => Vec::new(),
        }
    } else if let HirExpressionKind::Path(def_id) = callee.kind {
        codegen
            .function_param_types(def_id)
            .unwrap_or_default()
            .to_vec()
    } else {
        Vec::new()
    };
    // A single fixed parameter is the same shape: TypeScript still rejects a
    // bare `f(...xs)` when the callee's only parameter is fixed, so the
    // one-element tuple cast applies. Only a zero-parameter callee (or one
    // whose signature is unknown to this backend) falls back to the generic
    // spread emission, which TypeScript accepts for rest-parameter callees.
    if parameter_types.is_empty() {
        return Ok(false);
    }

    generate_expr(codegen, callee, writer)?;
    writer.write("(...(");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.write(" as [");
    for (idx, param_ty) in parameter_types.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(&types::type_to_ts(codegen, *param_ty)?);
    }
    writer.write("]))");
    Ok(true)
}

/// Emits an explicitly typed empty collection literal.
///
/// HIR must carry the destination type for `vacua`; when it does not, the
/// backend falls back to an array literal instead of inventing semantic type
/// information during codegen.
fn write_vacua_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match expr.ty.map(|ty| codegen.types.get(ty)) {
        Some(Type::Map(key, value)) => {
            writer.write(&map_constructor_head(codegen, *key));
            writer.write(&types::type_to_ts(codegen, *key)?);
            writer.write(", ");
            writer.write(&types::type_to_ts(codegen, *value)?);
            writer.write(">()");
        }
        Some(Type::Set(_)) => writer.write("new Set()"),
        Some(Type::Tensor(elem, shape)) => {
            writer
                .write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
            writer.write(".empty<");
            writer.write(&types::type_to_ts(codegen, *elem)?);
            writer.write(">(");
            write_shape_literal(*shape, codegen, writer)?;
            writer.write(")");
        }
        Some(Type::Sparse(elem, shape)) => {
            writer
                .write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::SPARSA_SPARSA));
            writer.write(".empty<");
            writer.write(&types::type_to_ts(codegen, *elem)?);
            writer.write(">(");
            write_shape_literal(*shape, codegen, writer)?;
            writer.write(")");
        }
        // Queue/stack/bounded variants all render as the empty array literal.
        _ => writer.write("[]"),
    }
    Ok(())
}

fn write_shape_literal(
    shape: radix_types::IndexId,
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A whole-shape runtime list (`tensor<f32, dyn_shape>`): the binding is the
    // shape itself, so it is passed as the shape array, not wrapped in one.
    if let IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(binding)) =
        codegen.types.get_index(shape)
        && codegen.is_list_binding(*binding)
        && let Some(name) = codegen.known_def_name(*binding)
    {
        writer.write(&name);
        return Ok(());
    }
    if let IndexExpr::Param(name) = codegen.types.get_index(shape)
        && let Some(local) = codegen.size_binding(*name)
    {
        writer.write(&format!("(Array.isArray({local}) ? {local} : [{local}])"));
        return Ok(());
    }
    let Some(dims) = shape_dim_sources(shape, codegen) else {
        return Err(if shape_mentions_inference_hole(shape, codegen) {
            // TARGET: ts — an unsolved inference hole keeps its own identity so
            // the index-inference gap is distinguishable from an extent that
            // simply has no value in scope.
            CodegenError {
                message: "unresolved shape inference hole reached TypeScript codegen".to_owned(),
                args: vec![DiagnosticArg::new(
                    "issue",
                    "ts_shape_inference_hole_unresolved",
                )],
            }
        } else {
            // TARGET: ts — an extent with no value in scope (an unwitnessed
            // `size` parameter, an unrenderable carrier axis) fails closed by
            // name: a scalar `[]` here would silently change the tensor's rank
            // at run time.
            CodegenError {
                message: "tensor shape extent has no value in scope on the ts target".to_owned(),
                args: vec![DiagnosticArg::new("issue", "ts_tensor_shape_unresolved")],
            }
        });
    };
    writer.write("[");
    for (idx, dim) in dims.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        writer.write(dim);
    }
    writer.write("]");
    Ok(())
}

/// One TypeScript expression per shape axis: a literal, or a runtime extent
/// rendered from in-scope bindings (`n - 1`). `None` when any axis has no
/// renderable source (an unsolved generic `size` parameter or carrier axis).
fn shape_dim_sources(shape: radix_types::IndexId, codegen: &TsCodegen<'_>) -> Option<Vec<String>> {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| dim_source(*dim, codegen, 0))
            .collect(),
        _ => Some(vec![dim_source(shape, codegen, 0)?]),
    }
}

/// Whether any axis of `shape` still carries an unsolved inference hole.
///
/// Distinguishes the index-inference gap from an extent that has no value in
/// scope, so each declines with its own identity.
pub(super) fn shape_mentions_inference_hole(
    shape: radix_types::IndexId,
    codegen: &TsCodegen<'_>,
) -> bool {
    fn mentions(dim: radix_types::IndexId, codegen: &TsCodegen<'_>, depth: usize) -> bool {
        if depth > codegen.types.index_count() {
            return false;
        }
        match codegen.types.get_index(dim) {
            IndexExpr::Infer(_) | IndexExpr::Unspecified => true,
            IndexExpr::Tuple(dims) => dims.iter().any(|dim| mentions(*dim, codegen, depth + 1)),
            IndexExpr::Affine { base, .. } => mentions(*base, codegen, depth + 1),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                mentions(*lhs, codegen, depth + 1) || mentions(*rhs, codegen, depth + 1)
            }
            IndexExpr::Divide { numerator, .. } => mentions(*numerator, codegen, depth + 1),
            _ => false,
        }
    }
    mentions(shape, codegen, 0)
}

fn dim_source(dim: radix_types::IndexId, codegen: &TsCodegen<'_>, depth: usize) -> Option<String> {
    use radix_types::RuntimeExtentId;

    if depth > codegen.types.index_count() {
        return None;
    }
    match codegen.types.get_index(dim) {
        IndexExpr::Literal(value) => Some(value.to_string()),
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(binding)) => codegen
            .known_def_name(*binding)
            .map(|name| format!("Number({name})")),
        IndexExpr::Affine { base, offset } => {
            let base = dim_source(*base, codegen, depth + 1)?;
            Some(match *offset {
                0 => base,
                offset if offset < 0 => format!("({base} - {})", offset.unsigned_abs()),
                offset => format!("({base} + {offset})"),
            })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = dim_source(*lhs, codegen, depth + 1)?;
            let rhs = dim_source(*rhs, codegen, depth + 1)?;
            Some(format!("({lhs} + {rhs})"))
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = dim_source(*lhs, codegen, depth + 1)?;
            let rhs = dim_source(*rhs, codegen, depth + 1)?;
            Some(format!("({lhs} - {rhs})"))
        }
        IndexExpr::Divide { numerator, divisor } if *divisor > 0 => {
            let numerator = dim_source(*numerator, codegen, depth + 1)?;
            // Faber integer `/` floors (operator ruling 2026-09-29); JavaScript
            // `/` is true division, so the shape witness must floor the extent.
            Some(format!("Math.floor(({numerator}) / {divisor})"))
        }
        // A `size` parameter bound at function entry by its witnessing tensor
        // axis renders the bound local.
        IndexExpr::Param(name) => codegen.size_binding(*name),
        _ => None,
    }
}

fn is_tensor_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Tensor(_, _))
    )
}

/// A register-class matrix receiver: `m[[r, c]]` reads or writes one cell of
/// the `matrix.Matrix` carrier, never an array element.
fn is_matrix_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Matrix(_, _))
    )
}

pub(crate) fn is_bytes_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Primitive(Primitive::Bytes))
    )
}

fn is_sparsa_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Sparse(_, _))
    )
}

fn is_intervallum_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Range(..))
    )
}

fn is_instans_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Primitive(Primitive::Instant) | Type::SizedInstant(_))
    )
}

fn vector_expr_type(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
) -> Option<(TypeId, radix_types::IndexId)> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Vector(elem, width)) => Some((*elem, *width)),
        Some(Type::Applied(base, _)) => {
            let Type::Struct(def_id) = normalize_receiver_type(codegen.types.get(*base), codegen)
            else {
                return None;
            };
            let [field] = codegen.struct_fields(*def_id) else {
                return None;
            };
            match normalize_receiver_type(codegen.types.get(field.ty), codegen) {
                Type::Vector(elem, width) => Some((*elem, *width)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Inline arrow: shortest decimal that round-trips to the same `f32`, spelled
/// like the runner (positional, no exponent, `.0` on integral values). A
/// non-finite value renders through the runtime's `display.value`.
///
/// The digits are `display_fractus`'s: the runner's `f32` text is Rust's
/// shortest form, which rounds an exact decimal midpoint up (`1.00390625`
/// prints `1.0039063`). Only the float-store failure message below uses
/// Dragon4's ties-to-even digits.
pub(crate) fn f32_shortest_display(codegen: &TsCodegen<'_>) -> String {
    let step_up =
        crate::expr::ranged_float::step_up_shortest("v", "e", "Math.fround(Number(__up))");
    format!(
        r#"((x: number): string => {{ const v = Math.fround(x); if (!Number.isFinite(v)) {{ return {}(v, "fractus"); }} let e = v.toExponential(); for (let p = 0; p < 9; p++) {{ e = v.toExponential(p); if (Math.fround(Number(e)) === v) {{ break; }} {step_up} }} const m = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(e) as RegExpExecArray; const sign = Object.is(v, -0) ? "-" : m[1]; const digits = m[2] + (m[3] ?? ""); const n = Number(m[4]); let body: string; if (n < 0) {{ body = "0." + "0".repeat(-n - 1) + digits; }} else if (digits.length <= n + 1) {{ body = digits + "0".repeat(n + 1 - digits.length) + ".0"; }} else {{ body = digits.slice(0, n + 1) + "." + digits.slice(n + 1); }} return sign + body; }})"#,
        codegen.display_value()
    )
}

fn is_f32_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::SizedNumeric(
            Primitive::Float,
            radix_types::NumericWidth::F32
        ))
    )
}

/// Emits a display call for a scribe/scriptum argument.
///
/// The `display.value` callee resolves to the `@faber/runtime` package import
/// (the table spelling, recorded as the body is written); display hints stay
/// structurally emitted.
fn write_display_arg(
    codegen: &TsCodegen<'_>,
    arg: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_f32_expr(arg, codegen) {
        // The runner prints an `f32` with its shortest round-tripping decimal
        // (never an exponent, integral values keep `.0`); JavaScript's
        // `String(number)` would print the widened f64 digits.
        writer.write(&format!("{}(", codegen.display_value()));
        writer.write(&f32_shortest_display(codegen));
        writer.write("(");
        generate_expr_bare(codegen, arg, writer)?;
        writer.write("), \"textus\")");
        return Ok(());
    }
    // D2.6: a decimal displays in its shortest form; an unstored computation
    // shows its exact value. The text renders as `text`.
    if decimal_expr_width(arg, codegen).is_some() {
        writer.write(&format!(
            "{}({}(",
            codegen.display_value(),
            codegen.runtime_helper(&DEC_FMT)
        ));
        write_dec(codegen, arg, writer)?;
        writer.write("), \"textus\")");
        return Ok(());
    }
    // D2.8: a `list` quotes its text, char and ascii elements; a decimal or
    // `f32` inside an option, a list or a map value shows through the same
    // inline member show.
    if let Some(ty) = arg.ty
        && crate::show::needs_top_level_member_show(ty, codegen)
    {
        let mut operand = CodeWriter::new();
        generate_expr_bare(codegen, arg, &mut operand)?;
        // The operand is bound once: a call or other non-identifier operand is
        // evaluated a single time, and the bound name lets TypeScript narrow
        // `T | null` before the inline show reads the value.
        writer.write(&format!("{}(((__o: ", codegen.display_value()));
        writer.write(&types::type_to_ts(codegen, ty)?);
        writer.write(") => ");
        crate::show::write_member_show(codegen, "__o", ty, 0, writer);
        writer.write(&format!(")({}), \"textus\")", operand.finish()));
        return Ok(());
    }
    if is_decimal_list(arg, codegen) {
        writer.write(&format!(
            "{}({}(",
            codegen.display_value(),
            codegen.runtime_helper(&DEC_FMT_LIST)
        ));
        generate_expr_bare(codegen, arg, writer)?;
        writer.write("), \"textus\")");
        return Ok(());
    }
    // A statically non-optional `text` is already a JS string: it displays
    // as itself, so the helper call adds nothing. An optional one keeps the
    // helper, which prints an absent value as `nihil`.
    if is_plain_text_expr(arg, codegen) {
        return generate_expr(codegen, arg, writer);
    }
    writer.write(&format!("{}(", codegen.display_value()));
    generate_expr_bare(codegen, arg, writer)?;
    writer.write(", ");
    write_display_hint(arg.ty, codegen, writer);
    writer.write(&format!("{})", codegen.display_tokens_arg()));
    Ok(())
}

/// Whether `expr` is statically a non-optional `text` or `littera` (both
/// display under the `"text"` hint as the plain JS string they are).
fn is_plain_text_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let Some(ty) = expr.ty else {
        return false;
    };
    codegen.types.nullable_inner(ty).is_none()
        && matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::Primitive(Primitive::String)
        )
}

/// Whether `expr` is a `lista` of decimals (displays through the decimal list
/// renderer, since the runtime display cannot see the scale).
fn is_decimal_list(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::Array(elem) | Type::BoundedArray { element: elem, .. }) => matches!(
            normalize_receiver_type(codegen.types.get(*elem), codegen),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        ),
        _ => false,
    }
}

fn write_display_hint(ty: Option<TypeId>, codegen: &TsCodegen<'_>, writer: &mut CodeWriter) {
    if let Some(ty) = ty {
        write_display_hint_for_type(ty, codegen, writer);
    } else {
        writer.write("\"unknown\"");
    }
}

pub(crate) fn write_display_hint_for_type(
    ty: TypeId,
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
) {
    if let Some(inner) = codegen.types.nullable_inner(ty) {
        writer.write("{ kind: \"nullable\", inner: ");
        write_display_hint_for_type(inner, codegen, writer);
        writer.write(" }");
        return;
    }

    // A `list<b8>` (and `list<b8, size N>`) shows its elements as bits, not as
    // the numbers of the retired `bytes` word: it keeps its list type here.
    let mut resolved = codegen.types.get(ty);
    while let Type::Alias(_, inner) = resolved {
        resolved = codegen.types.get(*inner);
    }
    let resolved = if matches!(
        resolved,
        Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. }
    ) {
        resolved
    } else {
        normalize_receiver_type(codegen.types.get(ty), codegen)
    };
    match resolved {
        Type::Primitive(Primitive::String) => writer.write("\"textus\""),
        Type::Primitive(Primitive::Ascii) => writer.write("\"ascii\""),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _) => {
            writer.write("\"numerus\"");
        }
        Type::ModularWord(_) | Type::SaturatingWord(_) => writer.write("\"numerus\""),
        // Raw bits display as hex at the type's full width.
        Type::Bits(width) => {
            writer.write(&format!("{{ kind: \"bits\", width: {} }}", width.bits()));
        }
        // N7E-1: a policy-float cell displays as the float it evaluates as
        // (D2/D3), never the `"unknown"` wildcard below.
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, _)
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. } => {
            writer.write("\"fractus\"");
        }
        Type::Primitive(Primitive::Bool) => writer.write("\"bivalens\""),
        Type::Primitive(Primitive::None) => writer.write("\"nihil\""),
        Type::Primitive(Primitive::Void) => writer.write("\"vacuum\""),
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => writer.write("\"instans\""),
        Type::Primitive(Primitive::Regex) => writer.write("\"regex\""),
        Type::Primitive(Primitive::Bytes) => {
            writer.write("{ kind: \"lista\", element: \"numerus\" }");
        }
        Type::BoundedBytes { .. } => {
            writer.write("{ kind: \"lista\", element: { kind: \"bits\", width: 8 } }");
        }
        Type::Matrix(elem, _) => {
            writer.write("{ kind: \"matrix\", element: ");
            write_display_hint_for_type(*elem, codegen, writer);
            writer.write(" }");
        }
        Type::Array(elem)
        | Type::BoundedArray { element: elem, .. }
        | Type::Queue(elem)
        | Type::Stack(elem)
        | Type::BoundedQueue { element: elem, .. }
        | Type::BoundedStack { element: elem, .. }
        | Type::Vector(elem, _)
        | Type::Cursor(elem) => {
            writer.write("{ kind: \"lista\", element: ");
            write_display_hint_for_type(*elem, codegen, writer);
            writer.write(" }");
        }
        Type::Tensor(elem, _) => {
            writer.write("{ kind: \"tensor\", element: ");
            write_display_hint_for_type(*elem, codegen, writer);
            writer.write(" }");
        }
        Type::Sparse(elem, _) => {
            writer.write("{ kind: \"sparsa\", element: ");
            write_display_hint_for_type(*elem, codegen, writer);
            writer.write(" }");
        }
        Type::Map(key, value) => {
            writer.write("{ kind: \"map\", key: ");
            write_display_hint_for_type(*key, codegen, writer);
            writer.write(", value: ");
            write_display_hint_for_type(*value, codegen, writer);
            writer.write(" }");
        }
        Type::Set(elem) => {
            writer.write("{ kind: \"set\", element: ");
            write_display_hint_for_type(*elem, codegen, writer);
            writer.write(" }");
        }
        Type::Union(members) if members.len() == 1 => {
            write_display_hint_for_type(members[0], codegen, writer);
        }
        // TS4-2: JSON-root values display through the value path — plain JS
        // objects/arrays render as `{...}` / `[...]` maps and lists.
        Type::Primitive(Primitive::Value | Primitive::Json) | Type::Union(_) => {
            writer.write("\"valor\"");
        }
        Type::Applied(base, _) => write_display_hint_for_type(*base, codegen, writer),
        _ => writer.write("\"unknown\""),
    }
}

fn write_ad_expr(
    codegen: &TsCodegen<'_>,
    route: radix_lexer::Symbol,
    opener: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    crate::ad_serve::reject_sync_read_of_async_handler(codegen, codegen.resolve_symbol(route))?;
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::SERMO_SERMO));
    writer.write(".open(");
    writer.write(&format!("{:?}", codegen.resolve_symbol(route)));
    if let Some(opener) = opener {
        writer.write(", ");
        generate_expr(codegen, opener, writer)?;
    }
    if opener.is_none() {
        writer.write(", undefined");
    }
    writer.write(", ");
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::DUP_DUPLICATE));
    if opener
        .and_then(|value| value.ty)
        .is_some_and(|ty| crate::ad_serve::is_channel_float(codegen.types, ty))
    {
        writer.write(", true");
    }
    writer.write(")");
    Ok(())
}

pub(crate) fn is_sermo_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .and_then(|ty| frame_struct_name(codegen.types.get(ty), codegen)),
        Some("sermo")
    )
}

fn frame_struct_name<'a>(ty: &'a Type, codegen: &'a TsCodegen<'_>) -> Option<&'a str> {
    match normalize_receiver_type(ty, codegen) {
        Type::Struct(def_id) => Some(codegen.source_def_name(*def_id)),
        Type::Applied(base, _) => {
            match normalize_receiver_type(codegen.types.get(*base), codegen) {
                Type::Struct(def_id) => Some(codegen.source_def_name(*def_id)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The directional-view kind (`meus`/`tuus`) of a receiver whose type is that
/// frame struct applied to exactly one type argument; `None` for any other
/// receiver shape.
fn directional_view_kind<'a>(
    expr: &'a HirExpression,
    codegen: &'a TsCodegen<'_>,
) -> Option<&'a str> {
    let ty = expr.ty?;
    let Type::Applied(base, args) = normalize_receiver_type(codegen.types.get(ty), codegen) else {
        return None;
    };
    // Exactly one *type* argument stays part of the contract: the emitted
    // method calls never mention the payload, but a differently shaped
    // application is not a directional view here.
    let [radix_types::AppliedArg::Type(_)] = args.as_slice() else {
        return None;
    };
    let Type::Struct(def_id) = normalize_receiver_type(codegen.types.get(*base), codegen) else {
        return None;
    };
    let kind = codegen.source_def_name(*def_id);
    matches!(kind, "meus" | "tuus").then_some(kind)
}

pub(crate) fn is_sermo_close_call(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, ..)
        if is_sermo_expr(receiver, codegen) && codegen.resolve_symbol(*method) == "close")
}

fn try_generate_frame_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if is_sermo_expr(receiver, codegen) && method_name == "close" {
        if !args.is_empty() || !type_args.is_empty() {
            return Err(CodegenError::not_yet(
                "sermo.close accepts no arguments or type arguments".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_sermo_close_arguments_unsupported",
                )],
            ));
        }
        // `close` is synchronous and throws its text error. In a protected
        // Faber region, route only this builtin's failure through the same
        // sentinel as nested Result calls; unrelated throws stay untouched.
        let protected = codegen.current_err_ty().is_some();
        if protected {
            writer.write("(() => { try { return ");
            codegen
                .transfers
                .behind_barrier(|| generate_expr(codegen, receiver, writer))?;
        } else {
            generate_expr(codegen, receiver, writer)?;
        }
        writer.write(".close()");
        if protected {
            writer.write("; } catch (__e) { throw { __faberFail: true, error: __e instanceof Error ? __e.message : String(__e) }; } })()");
        }
        return Ok(true);
    }

    if is_sermo_expr(receiver, codegen)
        && radix_intrinsics::lookup_namespace_method_by_name("sermo", method_name).is_some_and(
            |row| {
                matches!(
                    row.return_kind,
                    radix_intrinsics::NamespaceReturnKind::SendView
                        | radix_intrinsics::NamespaceReturnKind::ReceiveView
                )
            },
        )
    {
        if !args.is_empty() {
            return Err(CodegenError {
                message: format!("sermo.{method_name} accepts no arguments"),
                args: Vec::new(),
            });
        }
        if type_args.len() > 1 {
            return Err(CodegenError {
                message: format!("sermo.{method_name} accepts at most one type argument"),
                args: Vec::new(),
            });
        }
        generate_expr(codegen, receiver, writer)?;
        writer.write(".");
        writer.write(method_name);
        writer.write("<");
        if let Some(payload) = type_args.first() {
            writer.write(&types::type_to_ts(codegen, *payload)?);
        } else {
            writer.write("any");
        }
        writer.write(">()");
        return Ok(true);
    }

    let Some(view_kind) = directional_view_kind(receiver, codegen) else {
        return Ok(false);
    };
    if !type_args.is_empty() {
        return Ok(false);
    }

    match (
        view_kind,
        method_name,
        radix_intrinsics::IntrinsicId::from_canonical_key(method_name),
    ) {
        ("meus", "sink", _) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".sink(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        ("meus", "flush", _) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".flush()");
            Ok(true)
        }
        ("meus" | "tuus", _, Some(radix_intrinsics::IntrinsicId::Finish)) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".fini()");
            Ok(true)
        }
        ("tuus", _, Some(radix_intrinsics::IntrinsicId::Get)) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".accipe()");
            Ok(true)
        }
        ("tuus", _, Some(radix_intrinsics::IntrinsicId::Iterator)) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".cursor()");
            Ok(true)
        }
        ("tuus", _, Some(radix_intrinsics::IntrinsicId::Drain)) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".exhauri()");
            Ok(true)
        }
        _ => Ok(false),
    }
}
