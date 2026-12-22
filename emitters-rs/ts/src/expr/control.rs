// TypeScript expression control helpers.

/// One piece of a `scriptum` template: a literal character or one `§` hole.
///
/// A hole carries the argument index it addresses. An explicit `§N` whose
/// number overflows `usize` parses to `None` (the missing-argument path spells
/// `undefined`); a bare `§` auto-numbers in template order.
enum ScriptumPart {
    Literal(char),
    Hole(Option<usize>),
}

/// Split `template` into literal characters and holes, numbering bare `§`.
fn scriptum_parts(template: &str) -> Vec<ScriptumPart> {
    let mut parts = Vec::new();
    let mut auto_index = 0usize;
    let mut chars = template.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch != '§' {
            parts.push(ScriptumPart::Literal(ch));
            continue;
        }
        let mut index = String::new();
        while chars.peek().is_some_and(char::is_ascii_digit) {
            let Some(digit) = chars.next() else {
                break;
            };
            index.push(digit);
        }
        if index.is_empty() {
            parts.push(ScriptumPart::Hole(Some(auto_index)));
            auto_index += 1;
        } else {
            parts.push(ScriptumPart::Hole(index.parse::<usize>().ok()));
        }
    }
    parts
}

/// Whether re-emitting `arg` for another hole evaluates anything again:
/// literals and bare paths are values re-readable as often as needed.
fn scriptum_arg_repeats_safely(arg: &HirExpression) -> bool {
    matches!(
        arg.kind,
        HirExpressionKind::Literal(_) | HirExpressionKind::Path(_)
    )
}

fn scriptum_bound_name(bound: &[(usize, String)], index: usize) -> Option<&str> {
    bound
        .iter()
        .find_map(|(bound_index, name)| (*bound_index == index).then_some(name.as_str()))
}

fn write_scriptum_expr(
    codegen: &TsCodegen<'_>,
    template: &str,
    args: &[HirExpression],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let template = radix_lexer::string_literal::decode_textus_literal(template);
    let parts = scriptum_parts(&template);
    // A numbered hole may address one argument any number of times, but the
    // argument is evaluated once. A literal or a bare path re-emits safely;
    // every other repeated argument binds its displayed value once as an
    // arrow parameter, so the argument's expression appears in the emitted
    // source exactly once.
    let mut uses = vec![0usize; args.len()];
    for part in &parts {
        if let ScriptumPart::Hole(Some(index)) = part
            && let Some(count) = uses.get_mut(*index)
        {
            *count += 1;
        }
    }
    let bound: Vec<(usize, String)> = args
        .iter()
        .enumerate()
        .filter(|(index, arg)| {
            uses.get(*index).copied().unwrap_or(0) >= 2 && !scriptum_arg_repeats_safely(arg)
        })
        .map(|(index, arg)| (index, codegen.temp_name('d', arg.id.0)))
        .collect();
    if bound.is_empty() {
        return write_scriptum_template(codegen, &parts, args, &bound, writer);
    }
    writer.write("((");
    for (position, (_, name)) in bound.iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        writer.write(name);
    }
    writer.write(") => ");
    write_scriptum_template(codegen, &parts, args, &bound, writer)?;
    writer.write(")(");
    for (position, (index, _)) in bound.iter().enumerate() {
        if position > 0 {
            writer.write(", ");
        }
        // The parameter carries the displayed value, so one evaluation of the
        // argument serves every hole that names it.
        write_display_arg(codegen, &args[*index], writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_scriptum_template(
    codegen: &TsCodegen<'_>,
    parts: &[ScriptumPart],
    args: &[HirExpression],
    bound: &[(usize, String)],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("`");
    let mut literal = String::new();
    for part in parts {
        match part {
            ScriptumPart::Literal(ch) => push_ts_template_char(&mut literal, *ch),
            ScriptumPart::Hole(index) => {
                let hole_index = *index;
                writer.write(&literal);
                literal.clear();
                writer.write("${");
                if let Some(name) = hole_index.and_then(|index| scriptum_bound_name(bound, index)) {
                    writer.write(name);
                } else if let Some(arg) = hole_index.and_then(|index| args.get(index)) {
                    // A slot displays exactly as a bare `print` of the same
                    // value does: JavaScript's implicit coercion would spell a
                    // boolean `true`, drop the `.0` of a whole float, print
                    // `null` for an absent option and lose the structure of
                    // collections.
                    write_display_arg(codegen, arg, writer)?;
                } else {
                    // Missing template arguments stay visible as `undefined`;
                    // this keeps codegen total for malformed templates without
                    // manufacturing a source diagnostic after semantic
                    // analysis has already run.
                    writer.write("undefined");
                }
                writer.write("}");
            }
        }
    }
    writer.write(&literal);
    writer.write("`");
    Ok(())
}

/// Whether a map key type is an `iuncta` (composite key, D3.2); such maps
/// construct as `tuple.TupleMap` so keys compare by value.
pub(crate) fn is_tuple_map_key(types: &TypeTable, mut key: TypeId) -> bool {
    loop {
        match types.get(key) {
            Type::Tuple(_) => return true,
            Type::Alias(_, inner) => key = *inner,
            _ => return false,
        }
    }
}

/// Whether a map key is a union variant type (or alias thereof).
fn is_enum_map_key(types: &TypeTable, mut key: TypeId) -> bool {
    loop {
        match types.get(key) {
            Type::Enum(_) => return true,
            Type::Alias(_, inner) => key = *inner,
            _ => return false,
        }
    }
}

/// `new Map<` or, for a composite key, `new tuple.TupleMap<`.
fn map_constructor_head(codegen: &TsCodegen<'_>, key: TypeId) -> String {
    if is_tuple_map_key(codegen.types, key) || is_enum_map_key(codegen.types, key) {
        format!("new {}<", codegen.runtime_helper(&TUPLE_MAP))
    } else {
        "new Map<".to_owned()
    }
}

/// A map-lookup key argument. A composite-key bracket list (`m[[a, b]]`,
/// an `iuncta` literal) is asserted to its tuple type: as an IIFE argument
/// it would otherwise widen to an array of the element union.
fn write_map_key_arg(
    codegen: &TsCodegen<'_>,
    key: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let (HirExpressionKind::Tuple(..), Some(ty)) = (&key.kind, key.ty) {
        writer.write("(");
        generate_expr(codegen, key, writer)?;
        writer.write(" as ");
        writer.write(&types::type_to_ts(codegen, ty)?);
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, key, writer)
}

/// The local or parameter `def` a bracket store `m[k] ← v` inside `body`
/// targets, when `iter` is that same map (need b5ecd2a4, ruling O1(3)). Same
/// sameness rule as the MIR lowering: the bare local, an optional non-null
/// wrapper stripped, no aliases or fields.
fn loop_body_stores_into_iterated_map(
    codegen: &TsCodegen<'_>,
    iter: &HirExpression,
    body: &HirBlock,
) -> bool {
    struct Stores {
        def: DefId,
        found: bool,
    }
    impl HirVisitor for Stores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, _)
            | HirExpressionKind::ConversionAssign { target, .. } = &expr.kind
                && let HirExpressionKind::Index(object, _) = &target.kind
            {
                let object = match &object.kind {
                    HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => inner,
                    _ => object,
                };
                if matches!(&object.kind, HirExpressionKind::Path(def) if *def == self.def) {
                    self.found = true;
                }
            }
            walk_expr(self, expr);
        }
    }

    if !is_map_expr(iter, codegen) {
        return false;
    }
    let source = match &iter.kind {
        HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => inner,
        _ => iter,
    };
    let HirExpressionKind::Path(def) = &source.kind else {
        return false;
    };

    let mut stores = Stores {
        def: *def,
        found: false,
    };
    stores.visit_block(body);
    stores.found
}

/// The iterable of a loop over a map whose body bracket-stores into that same
/// map: a generator that remembers the size at entry and compares it before
/// every step and once more after the last one (an insert on the last body run
/// is caught), failing with the one trap message of every target. `project` is
/// the iterator method (`keys`, `values`) or empty for the entries form.
fn write_size_guarded_map_source(
    codegen: &TsCodegen<'_>,
    iter: &HirExpression,
    project: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(function* <T>(__m: Map<any, any>, __it: Iterable<T>): Generator<T> { ");
    writer.write("const __n = __m.size; ");
    writer.write("for (const __x of __it) { ");
    writer.write("if (__m.size !== __n) throw __faberRaise(\"map changed size during iteration\",70,false); ");
    writer.write("yield __x; } ");
    writer.write("if (__m.size !== __n) throw __faberRaise(\"map changed size during iteration\",70,false); ");
    writer.write("})((");
    generate_expr(codegen, iter, writer)?;
    writer.write("), (");
    generate_expr(codegen, iter, writer)?;
    writer.write(")");
    if !project.is_empty() {
        writer.write(".");
        writer.write(project);
        writer.write("()");
    }
    writer.write(")");
    Ok(())
}

/// `for (const [...] of src) ` head (`let` for a `varia` binder) of an `itera ex … apud` loop over an
/// indexed iterable (D3.1): a list binds `[i, x]` from `entries()`, a map
/// `[k, v]`, and a composite-key map destructures the key, `[[a, b], v]`
/// (D3.3). Returns `false` (writing nothing) for other sources.
pub(crate) fn write_apud_for_head(
    codegen: &TsCodegen<'_>,
    coordinates: &[(DefId, Symbol)],
    binding: DefId,
    mutable: bool,
    iter: &HirExpression,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source) = iter
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    else {
        return Ok(false);
    };
    let key = match (source, coordinates) {
        (_, []) => return Ok(false),
        (Type::Array(_), [(index, _)]) => codegen.resolve_def(*index).to_owned(),
        // WHY: a composite key destructures one name per `iuncta` part even
        // when the key has a single part; the scalar arm below would bind the
        // whole one-element tuple to a name typed as the part.
        (Type::Map(key, _), parts) if is_tuple_map_key(codegen.types, *key) => {
            let names: Vec<&str> = parts
                .iter()
                .map(|(part, _)| codegen.resolve_def(*part))
                .collect();
            format!("[{}]", names.join(", "))
        }
        (Type::Map(_, _), [(key, _)]) => codegen.resolve_def(*key).to_owned(),
        _ => return Ok(false),
    };
    let is_array = matches!(source, Type::Array(_));
    // A `varia` element binder needs `let`; the destructuring head shares one
    // keyword, so the (never reassigned) coordinate rides along.
    writer.write(if mutable {
        "for (let ["
    } else {
        "for (const ["
    });
    writer.write(&key);
    writer.write(", ");
    writer.write(codegen.resolve_def(binding));
    if !is_array && loop_body_stores_into_iterated_map(codegen, iter, body) {
        writer.write("] of ");
        write_size_guarded_map_source(codegen, iter, "", writer)?;
        writer.write(") ");
        return Ok(true);
    }
    writer.write("] of (");
    generate_expr(codegen, iter, writer)?;
    writer.write(if is_array { ").entries()) " } else { ")) " });
    Ok(true)
}

fn is_map_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    expr.ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| matches!(ty, Type::Map(_, _)))
}

/// True when `expr` is a tabula or an optional tabula (`tabula<K, V> ∪ none`).
fn optional_receiver_is_map(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        let ty = match normalize_receiver_type(codegen.types.get(ty), codegen) {
            Type::Option(inner) => normalize_receiver_type(codegen.types.get(*inner), codegen),
            other => other,
        };
        matches!(ty, Type::Map(_, _))
    })
}

fn is_array_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    expr.ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| {
            matches!(
                ty,
                Type::Array(_) | Type::Vector(_, _) | Type::Tuple(_) | Type::BoundedArray { .. }
            )
        })
}

/// The refusal for an object spread in a map literal: the map carrier takes
/// key/value entry pairs, never a copy-with-changes source.
fn map_spread_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "object spread is not emitted by TypeScript map literal codegen".to_owned(),
        Vec::new(),
    )
}

fn write_map_entry_key(
    codegen: &TsCodegen<'_>,
    key: &HirObjectKey,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match key {
        HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
            writer.write("\"");
            writer.write(codegen.resolve_symbol(*name));
            writer.write("\"");
            Ok(())
        }
        HirObjectKey::Computed(expr) => generate_expr(codegen, expr, writer),
        HirObjectKey::Spread(_) => Err(map_spread_unsupported()),
    }
}

fn write_map_constructor(
    codegen: &TsCodegen<'_>,
    key_ty: radix_types::TypeId,
    value_ty: radix_types::TypeId,
    entries: &[radix_hir::HirObjectField],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&map_constructor_head(codegen, key_ty));
    writer.write(&types::type_to_ts(codegen, key_ty)?);
    writer.write(", ");
    writer.write(&types::type_to_ts(codegen, value_ty)?);
    writer.write(">([");
    let mut wrote_any = false;
    for field in entries {
        if matches!(field.key, HirObjectKey::Spread(_)) {
            return Err(map_spread_unsupported());
        }
        let Some(value) = &field.value else {
            continue;
        };
        if wrote_any {
            writer.write(", ");
        }
        writer.write("[");
        write_map_entry_key(codegen, &field.key, writer)?;
        writer.write(", ");
        generate_expr(codegen, value, writer)?;
        writer.write("]");
        wrote_any = true;
    }
    writer.write("])");
    Ok(())
}

#[allow(clippy::single_match_else)]
fn write_text_index_expr(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &index.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            write_checked_text_window(codegen, object, start, end, *kind, writer)?;
            if let Some(step) = step {
                write_checked_window_step(codegen, step, writer)?;
            }
            writer.write(".join(\"\")");
        }
        _ => {
            // WHY: a text scalar index is the i-th Unicode scalar value as a
            // one-character string (not a UTF-16 unit, not an ASCII-only
            // character), the same as the MIR runner. `Array.from` walks the
            // string by code point; a negative index is its own
            // `NEGATIVE_INDEX` failure, and one past the last character is
            // `TEXT_INDEX_OUT_OF_BOUNDS`, on every route.
            writer.write("((__s, __i) => { const __c = Array.from(__s); if (__i < 0) throw __faberRaise(\"expected non-negative integer index\",70,false); if (__i >= __c.length) throw __faberRaise(\"text index out of bounds\",70,false); return __c[__i]; })(");
            generate_expr(codegen, object, writer)?;
            writer.write(", ");
            write_array_index(codegen, index, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

/// Emit the every-nth filter of a stepped text window `s[a‥b step n]`.
///
/// WHY: a range step is positive and the direction comes from the bounds. A
/// computed step `<= 0` (or NaN) dies with the MIR runner's `range step must
/// be positive` instead of clamping to 1 the way `Math.max(1, n)` did.
fn write_checked_window_step(
    codegen: &TsCodegen<'_>,
    step: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let n = codegen.temp_name('n', 0);
    writer.write(".filter(((__st) => { if (!(__st > 0)) throw __faberRaise(\"interval step must be positive\",70,false); return ");
    writer.write(&format!("(_, {n}) => {n} % Number(__st) === 0; }})("));
    generate_expr(codegen, step, writer)?;
    writer.write("))");
    Ok(())
}

/// Emit a checked text window `text[start‥end]` as an array of characters.
///
/// WHY: a text range outside the value dies (the MIR runner: `text range
/// a‥b outside 0‥len`) instead of clamping the way `Array.prototype.slice`
/// does. `Array.from` windows by Unicode scalar value. Ascii and text are
/// the same `string` carrier on this target, so no widening member is needed.
fn write_checked_text_window(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    start: &HirExpression,
    end: &HirExpression,
    kind: HirRangeKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A negative bound dies with the index words before any inclusive end is
    // advanced, so the runner and every source target report the same trap.
    let negative = radix_runtime_contract::trap::text::NEGATIVE_INDEX;
    writer.write(&format!(
        "((__s, __a, __b) => {{ const __c = Array.from(__s); if (__a < 0 || __b < 0) throw __faberRaise({negative:?},70,false); "
    ));
    if matches!(kind, HirRangeKind::Inclusive) {
        writer.write("if (__a > __b + 1 || __b >= __c.length) throw __faberRaise(\"text range \" + __a + \"‥\" + (__b + 1) + \" outside 0‥\" + __c.length,70,false); return __c.slice(__a, __b + 1); })(");
    } else {
        writer.write("if (__a > __b || __b > __c.length) throw __faberRaise(\"text range \" + __a + \"‥\" + __b + \" outside 0‥\" + __c.length,70,false); return __c.slice(__a, __b); })(");
    }
    generate_expr(codegen, object, writer)?;
    writer.write(", ");
    write_array_index(codegen, start, writer)?;
    writer.write(", ");
    write_array_index(codegen, end, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a scalar index on an `ascii` value in TypeScript.
///
/// WHY: `ascii` is guaranteed single-byte-per-character, so direct byte
/// indexing via `charCodeAt` is O(1) and the byte value is the Unicode
/// scalar for all ASCII characters (0x00–0x7F). OOB traps.
#[allow(clippy::single_match_else)]
fn write_ascii_index_expr(
    codegen: &TsCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &index.kind {
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            ..
        } => {
            // ascii range slice: the ascii carrier IS its text (both are the
            // `string` value), so the text window lowering takes it directly.
            write_checked_text_window(codegen, object, start, end, *kind, writer)?;
            if let Some(step) = step {
                write_checked_window_step(codegen, step, writer)?;
            }
            writer.write(".join(\"\")");
        }
        _ => {
            // WHY: ascii scalar index returns the single character as an
            // ascii value (a one-character string). ascii is guaranteed
            // ASCII, so every character is one byte and `String.fromCharCode`
            // yields the one-char string. charCodeAt returns NaN on OOB (not
            // undefined), so the trap uses an explicit NaN check.
            writer.write("((__s, __i) => { const __c = __s.charCodeAt(__i); if (Number.isNaN(__c)) throw __faberRaise(\"ascii index trap\",70,false); return String.fromCharCode(__c); })(");
            generate_expr(codegen, object, writer)?;
            writer.write(", ");
            write_array_index(codegen, index, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

// ── discerne and failable control ─────────────────────────────────────────

fn write_discerne_expr(
    codegen: &TsCodegen<'_>,
    scope: u32,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    exhaustive: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_discerne_value(
        codegen,
        DiscerneBlock {
            scope,
            scrutinees,
            arms,
            exhaustive,
            mode: DiscerneBodyMode::Expression,
        },
        writer,
    )
}

/// A `discerne` value as an immediately-invoked function: each arm returns
/// its body in the shape `discerne.mode` names.
fn write_discerne_value(
    codegen: &TsCodegen<'_>,
    discerne: DiscerneBlock<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(() => ");
    codegen
        .transfers
        .in_iife(|| write_discerne_block(codegen, discerne, writer))?;
    writer.write(")()");
    Ok(())
}

pub(super) fn generate_discerne_stmt(
    codegen: &TsCodegen<'_>,
    scope: u32,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    exhaustive: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let discerne = DiscerneBlock {
        scope,
        scrutinees,
        arms,
        exhaustive,
        mode: DiscerneBodyMode::Statement,
    };
    write_discerne_block(codegen, discerne, writer)
}

#[derive(Clone, Copy)]
enum DiscerneBodyMode {
    Expression,
    /// Each arm returns its body as an exact `[bigint, number]` decimal (n5c).
    ExactDecimal,
    Statement,
}

#[derive(Clone, Copy)]
struct DiscerneBlock<'a> {
    scope: u32,
    scrutinees: &'a [HirExpression],
    arms: &'a [HirMatchArm],
    exhaustive: bool,
    mode: DiscerneBodyMode,
}

fn write_discerne_block(
    codegen: &TsCodegen<'_>,
    discerne: DiscerneBlock<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let DiscerneBlock {
        scope,
        scrutinees,
        arms,
        exhaustive,
        mode,
    } = discerne;
    if scrutinees.is_empty() {
        return Err(CodegenError {
            message: "TypeScript discerne lowering needs at least one scrutinee".to_owned(),
            args: Vec::new(),
        });
    }

    // WHY: every subject is evaluated once, left to right, into its own
    // temporary; a multi-subject `match a and b` then tests each arm's columns
    // against those temporaries. One subject keeps the scope-keyed `t` name.
    let subjects: Vec<DiscerneSubject> = scrutinees
        .iter()
        .map(|scrutinee| DiscerneSubject {
            name: if scrutinees.len() == 1 {
                codegen.temp_name('t', scope)
            } else {
                codegen.temp_name('m', scrutinee.id.0)
            },
            ty: scrutinee.ty,
            path_def: match &scrutinee.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            },
            bigint: scrutinee.ty.is_some_and(|ty| {
                inf::is_inf_type(codegen.types, ty)
                    || matches!(
                        exact::peel(codegen.types.get(ty), codegen.types),
                        Type::Bits(radix_types::BitsWidth::B64)
                    )
            }),
            dynamic_integer: scrutinee.ty.is_some_and(|ty| {
                types::is_dynamic_integer_type(exact::peel(codegen.types.get(ty), codegen.types))
            }),
        })
        .collect();
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        for (scrutinee, subject) in scrutinees.iter().zip(&subjects) {
            result = write_discerne_subject(codegen, scrutinee, &subject.name, writer);
            if result.is_err() {
                return;
            }
        }
        let chain = DiscerneChain {
            subjects: &subjects,
            exhaustive,
            mode,
        };
        result = write_discerne_chain(codegen, arms, &chain, writer);
    });
    result?;
    writer.write("}");
    Ok(())
}

/// `let <name>: <ty> = <scrutinee>;` for one discerne subject.
fn write_discerne_subject(
    codegen: &TsCodegen<'_>,
    scrutinee: &HirExpression,
    name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("let ");
    writer.write(name);
    if let Some(scrutinee_ty) = scrutinee.ty {
        writer.write(": ");
        writer.write(&types::type_to_ts(codegen, scrutinee_ty)?);
    }
    writer.write(" = ");
    generate_expr(codegen, scrutinee, writer)?;
    writer.writeln(";");
    Ok(())
}

/// One discerne subject: its temp name, static type, optional bare-path
/// source definition (for arm-entry narrowing), and integer-carrier flags.
struct DiscerneSubject {
    name: String,
    ty: Option<TypeId>,
    path_def: Option<DefId>,
    bigint: bool,
    dynamic_integer: bool,
}

/// The subjects of a discerne chain and the arm shape.
struct DiscerneChain<'a> {
    subjects: &'a [DiscerneSubject],
    exhaustive: bool,
    mode: DiscerneBodyMode,
}

fn write_discerne_chain(
    codegen: &TsCodegen<'_>,
    arms: &[HirMatchArm],
    chain: &DiscerneChain<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let DiscerneChain {
        subjects,
        exhaustive,
        mode,
    } = *chain;
    let mut has_catch_all = false;
    let mut has_variant_pattern = false;
    for (idx, arm) in arms.iter().enumerate() {
        if arm.patterns.len() != subjects.len() {
            return Err(CodegenError {
                message: "TypeScript discerne lowering needs one pattern per subject in each arm"
                    .to_owned(),
                args: Vec::new(),
            });
        }

        has_variant_pattern |= arm.patterns.iter().any(pattern_contains_variant);
        if arm.patterns.iter().all(pattern_is_catch_all) {
            has_catch_all = true;
            if idx > 0 {
                writer.write("else ");
            }
            write_discerne_arm_body(codegen, &arm.patterns, &arm.body, subjects, mode, writer)?;
            break;
        }

        if idx == 0 {
            writer.write("if (");
        } else {
            writer.write("else if (");
        }
        let mut first = true;
        for (pattern, subject) in arm.patterns.iter().zip(subjects) {
            if pattern_is_catch_all(pattern) {
                continue;
            }
            if !first {
                writer.write(" && ");
            }
            first = false;
            write_pattern_condition_for_subject(
                codegen,
                pattern,
                &subject.name,
                subject.ty,
                subject.bigint,
                subject.dynamic_integer,
                writer,
            )?;
        }
        writer.write(") ");
        write_discerne_arm_body(codegen, &arm.patterns, &arm.body, subjects, mode, writer)?;
    }
    if !has_catch_all && should_emit_discerne_fallback(mode, exhaustive, has_variant_pattern) {
        if arms.is_empty() {
            write_non_exhaustive_discerne_throw(writer);
        } else {
            writer.write("else ");
            write_non_exhaustive_discerne_throw(writer);
        }
    }
    Ok(())
}

fn should_emit_discerne_fallback(
    mode: DiscerneBodyMode,
    exhaustive: bool,
    has_variant_pattern: bool,
) -> bool {
    match mode {
        DiscerneBodyMode::Expression | DiscerneBodyMode::ExactDecimal => true,
        DiscerneBodyMode::Statement => exhaustive || has_variant_pattern,
    }
}

fn write_non_exhaustive_discerne_throw(writer: &mut CodeWriter) {
    writer.writeln("{");
    writer.indented(|writer| {
        writer.writeln("throw __faberRaise(\"non-exhaustive match\",70,false);");
    });
    writer.write("}");
}

fn write_discerne_arm_body(
    codegen: &TsCodegen<'_>,
    patterns: &[HirPattern],
    body: &HirExpression,
    subjects: &[DiscerneSubject],
    mode: DiscerneBodyMode,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        for (pattern, subject) in patterns.iter().zip(subjects) {
            result = write_pattern_bindings(codegen, pattern, subject, writer);
            if result.is_err() {
                return;
            }
        }
        let narrows = write_narrowed_scrutinee_bindings(codegen, patterns, subjects, body, writer);
        let previous_narrows = codegen.push_arm_narrows(narrows);
        match mode {
            DiscerneBodyMode::Statement => {
                result = write_discerne_statement_body(codegen, body, writer);
            }
            DiscerneBodyMode::Expression => {
                writer.write("return ");
                result = generate_expr(codegen, body, writer);
                if result.is_ok() {
                    writer.writeln(";");
                }
            }
            DiscerneBodyMode::ExactDecimal => {
                writer.write("return ");
                result = write_dec(codegen, body, writer);
                if result.is_ok() {
                    writer.writeln(";");
                }
            }
        }
        codegen.restore_arm_narrows(previous_narrows);
    });
    result?;
    writer.write("}");
    if matches!(mode, DiscerneBodyMode::Statement) {
        writer.newline();
    } else {
        writer.write(" ");
    }
    Ok(())
}

fn write_discerne_statement_body(
    codegen: &TsCodegen<'_>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Block(block) = &body.kind {
        for stmt in &block.statements {
            stmt::generate_stmt(codegen, stmt, writer)?;
        }
        if let Some(expr) = &block.expr {
            stmt::write_expr_stmt(codegen, expr, writer)?;
        }
        return Ok(());
    }

    generate_expr(codegen, body, writer)?;
    writer.writeln(";");
    Ok(())
}

/// The named refusal for an or-pattern in a `discerne` whose alternatives bind
/// names: the arm body would read bindings that depend on which alternative
/// matched, so the whole emission declines instead of picking a branch.
/// Alternatives that bind nothing are emitted as `||` of their predicates.
fn or_pattern_discerne_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "or-patterns are not supported in TypeScript discerne emission".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "ts_or_pattern_discerne_unsupported",
        )],
    )
}

/// One condition of a discerne arm over `scrutinee`, without a static
/// subject type (a variant pattern then keeps its direct tag test).
#[cfg(test)]
fn write_pattern_condition(
    codegen: &TsCodegen<'_>,
    pattern: &HirPattern,
    scrutinee: &str,
    bigint: bool,
    dynamic_integer: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_pattern_condition_for_subject(
        codegen,
        pattern,
        scrutinee,
        None,
        bigint,
        dynamic_integer,
        writer,
    )
}

/// One condition of a discerne arm over `scrutinee`. `subject_ty` (the
/// scrutinee's static type) lets a variant pattern that does not name a member
/// of the subject's own enum fall back to the carrier probe.
fn write_pattern_condition_for_subject(
    codegen: &TsCodegen<'_>,
    pattern: &HirPattern,
    scrutinee: &str,
    subject_ty: Option<TypeId>,
    bigint: bool,
    dynamic_integer: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Literal(lit) => {
            // An authored spelling (`0x…`) carries the same magnitude as a
            // plain decimal, so it routes by the same carrier rules.
            if dynamic_integer && matches!(lit, HirLiteral::Int(_) | HirLiteral::IntText { .. }) {
                writer.write(&format!("{}(", codegen.runtime_helper(&EXACT_CMP)));
                writer.write(scrutinee);
                writer.write(", ");
                write_pattern_literal(codegen, lit, subject_ty, bigint, dynamic_integer, writer)?;
                writer.write(") === 0");
            } else {
                writer.write(scrutinee);
                writer.write(" === ");
                write_pattern_literal(codegen, lit, subject_ty, bigint, dynamic_integer, writer)?;
            }
        }
        HirPattern::NegatedLiteral(lit) => {
            if dynamic_integer && matches!(lit, HirLiteral::Int(_) | HirLiteral::IntText { .. }) {
                writer.write(&format!("{}(", codegen.runtime_helper(&EXACT_CMP)));
                writer.write(scrutinee);
                writer.write(", -");
                write_pattern_literal(codegen, lit, subject_ty, bigint, dynamic_integer, writer)?;
                writer.write(") === 0");
            } else {
                writer.write(scrutinee);
                writer.write(" === -");
                write_pattern_literal(codegen, lit, subject_ty, bigint, dynamic_integer, writer)?;
            }
        }
        HirPattern::Variant(def_id, _) => {
            if is_direct_enum_for_variant(codegen, subject_ty, *def_id) {
                writer.write(scrutinee);
                writer.write(".");
                writer.write(codegen.enum_discriminant_name(*def_id));
                writer.write(" === ");
                // A variant pattern compares the tag value, which keeps its
                // source spelling even when the const identifier is target-named.
                writer.write(&format!("{:?}", codegen.source_def_name(*def_id)));
            } else {
                write_variant_union_condition(codegen, *def_id, scrutinee, writer);
            }
        }
        HirPattern::Alias(_, _, inner) => {
            write_pattern_condition_for_subject(
                codegen,
                inner,
                scrutinee,
                subject_ty,
                bigint,
                dynamic_integer,
                writer,
            )?;
        }
        HirPattern::Or(alternatives) => {
            writer.write("(");
            for (idx, alternative) in alternatives.iter().enumerate() {
                if idx > 0 {
                    writer.write(" || ");
                }
                write_pattern_condition_for_subject(
                    codegen,
                    alternative,
                    scrutinee,
                    subject_ty,
                    bigint,
                    dynamic_integer,
                    writer,
                )?;
            }
            writer.write(")");
        }
        HirPattern::TypeTest { ty, .. } => {
            write_type_test_condition(codegen, *ty, scrutinee, writer)?;
        }
        // A resolved family pattern is the type test of the single member its
        // closed scrutinee set selects; resolution belongs to semantic analysis,
        // so an unresolved family is fail-closed here.
        HirPattern::Family {
            resolved: Some(ty), ..
        } => write_type_test_condition(codegen, *ty, scrutinee, writer)?,
        HirPattern::Family { resolved: None, .. } => {
            return Err(unresolved_family_pattern_refusal());
        }
        HirPattern::Wildcard | HirPattern::Binding(_, _) => writer.write("true"),
    }
    Ok(())
}

/// Fail closed when semantic resolution did not leave a family pattern with
/// exactly one closed-set member: the emitter must not infer one from spelling.
fn unresolved_family_pattern_refusal() -> CodegenError {
    CodegenError::not_yet(
        "family pattern has no unique closed-set member before TypeScript emission".to_owned(),
        vec![DiagnosticArg::new("issue", "ts_family_pattern_unresolved")],
    )
}

/// A literal pattern; `inf` and `b64` scrutinees compare against a `bigint` literal.
/// An authored spelling ([`HirLiteral::IntText`]) routes like a plain
/// [`HirLiteral::Int`]: the magnitude, not the spelling, decides the carrier,
/// so a `>MAX_SAFE_INTEGER` case value never falls back to a rounding-prone
/// plain-number literal.
fn write_pattern_literal(
    codegen: &TsCodegen<'_>,
    lit: &HirLiteral,
    subject_ty: Option<TypeId>,
    bigint: bool,
    dynamic_integer: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = subject_ty.and_then(
        |ty| match exact::peel(codegen.types.get(ty), codegen.types) {
            Type::Primitive(Primitive::Decimal) => Some(radix_types::NumericWidth::D64),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => Some(*width),
            _ => None,
        },
    );
    if let (Some(width), HirLiteral::Int(value) | HirLiteral::IntText { value, .. }) = (width, lit)
    {
        let carrier =
            radix_codegen_shared::decimal::decimal_text_to_carrier(&value.to_string(), width)
                .ok_or_else(|| CodegenError {
                    message: "decimal literal carrier is outside the declared width".to_owned(),
                    args: Vec::new(),
                })?;
        writer.write(&format!("{carrier}n"));
        return Ok(());
    }
    if let HirLiteral::Int(value) | HirLiteral::IntText { value, .. } = lit
        && (bigint || (dynamic_integer && *value > exact::MAX_SAFE.unsigned_abs()))
    {
        writer.write(&format!("{value}n"));
        return Ok(());
    }
    write_literal(codegen, lit, writer)
}

fn write_type_test_condition(
    codegen: &TsCodegen<'_>,
    ty: TypeId,
    scrutinee: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(body) = value_check_body(codegen.types.get(ty), codegen, "value") {
        // `any` parameter: the scrutinee's static TS type (class/nullable/list)
        // carries no `__faberValorTag` member, so the raw carrier probe must
        // not be typechecked against it (mirrors `value.payload`).
        writer.write("((value: any) => { ");
        writer.write(&body);
        writer.write(" }) (");
        writer.write(scrutinee);
        writer.write(")");
        return Ok(());
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => {
            writer.write(scrutinee);
            writer.write(" instanceof ");
            writer.write(&codegen.type_ref(*def_id));
            Ok(())
        }
        _ => Err(CodegenError {
            message: "TypeScript type-test pattern has no runtime predicate".to_owned(),
            args: Vec::new(),
        }),
    }
}

fn write_pattern_bindings(
    codegen: &TsCodegen<'_>,
    pattern: &HirPattern,
    subject: &DiscerneSubject,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let scrutinee = &subject.name;
    match pattern {
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
        HirPattern::Binding(def_id, name) => {
            write_pattern_binding(codegen, *def_id, *name, scrutinee, writer);
        }
        HirPattern::Alias(def_id, alias, inner) => {
            write_pattern_binding(codegen, *def_id, *alias, scrutinee, writer);
            write_pattern_bindings(codegen, inner, subject, writer)?;
        }
        HirPattern::Variant(def_id, bindings) => {
            write_variant_bindings(codegen, *def_id, bindings, subject, writer)?;
        }
        HirPattern::Family {
            resolved: Some(ty),
            binding,
            ..
        } => {
            write_narrowed_pattern_binding(codegen, *ty, *binding, subject, writer);
        }
        HirPattern::Family { resolved: None, .. } => {
            return Err(unresolved_family_pattern_refusal());
        }
        HirPattern::TypeTest { ty, binding, .. } => {
            write_narrowed_pattern_binding(codegen, *ty, *binding, subject, writer);
        }
        // Alternatives share one binding environment. When every alternative
        // binds the same names from same-named payload fields — `Hit let vis
        // or Touch let vis` — one binding per shared name reads whichever
        // variant matched; disagreeing shapes stay refused.
        HirPattern::Or(alternatives) => {
            let mut shared: Option<
                Vec<(radix_hir::DefId, radix_lexer::Symbol, radix_lexer::Symbol)>,
            > = None;
            for alternative in alternatives {
                let pairs = pattern_binding_pairs(codegen, alternative)?;
                match &shared {
                    None => shared = Some(pairs),
                    Some(previous) if *previous == pairs => {}
                    _ => return Err(or_pattern_discerne_unsupported()),
                }
            }
            if let Some(pairs) = shared {
                let narrowed_scrutinee =
                    or_variant_narrowed_scrutinee(codegen, alternatives, subject);
                let field_scrutinee = narrowed_scrutinee.as_deref().unwrap_or(scrutinee);
                for (def_id, name, field) in pairs {
                    write_variant_field_binding(
                        codegen,
                        def_id,
                        name,
                        field,
                        field_scrutinee,
                        writer,
                    );
                }
            }
        }
    }
    Ok(())
}

/// The `(binding def, binding name, payload field)` triples one alternative
/// binds, in declaration order. A nested `or` stays refused.
fn pattern_binding_pairs(
    codegen: &TsCodegen<'_>,
    pattern: &HirPattern,
) -> Result<Vec<(radix_hir::DefId, radix_lexer::Symbol, radix_lexer::Symbol)>, CodegenError> {
    let unsupported = || CodegenError {
        message: "or-pattern alternatives disagree on their bindings".to_owned(),
        args: Vec::new(),
    };
    match pattern {
        HirPattern::Binding(def_id, name) => Ok(vec![(*def_id, *name, *name)]),
        HirPattern::Alias(def_id, alias, inner) => match inner.as_ref() {
            HirPattern::Binding(_, name) => Ok(vec![(*def_id, *alias, *name)]),
            _ => Err(unsupported()),
        },
        HirPattern::Variant(def_id, bindings) => {
            let fields = codegen
                .variant_fields(*def_id)
                .ok_or_else(|| CodegenError {
                    message: format!(
                        "missing variant field metadata for {}",
                        codegen.resolve_def(*def_id)
                    ),
                    args: Vec::new(),
                })?;
            let mut pairs = Vec::new();
            for (binding, field) in bindings.iter().zip(fields.iter()) {
                match binding {
                    HirPattern::Wildcard => {}
                    HirPattern::Binding(bound, name) => pairs.push((*bound, *name, *field)),
                    HirPattern::Alias(bound, alias, inner) => match inner.as_ref() {
                        HirPattern::Binding(_, _) => pairs.push((*bound, *alias, *field)),
                        _ => return Err(unsupported()),
                    },
                    _ => return Err(unsupported()),
                }
            }
            Ok(pairs)
        }
        HirPattern::TypeTest { binding, .. } => match binding {
            Some((def_id, name)) => Ok(vec![(*def_id, *name, *name)]),
            None => Ok(Vec::new()),
        },
        // Family arms share the variant-alternative binding shape only when a
        // payload field is read; a family binds the scrutinee itself, so an
        // `aut` alternative keeps the existing or-pattern refusal.
        HirPattern::Family { .. } => Err(or_pattern_discerne_unsupported()),
        HirPattern::Or(_) => Err(unsupported()),
        HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {
            Ok(Vec::new())
        }
    }
}

/// Bind a narrowed type-test or resolved family arm to the scrutinee. The
/// runtime test is a boolean closure, so TypeScript does not narrow the
/// scrutinee through it; the arm's binding carries the tested type explicitly.
fn write_narrowed_pattern_binding(
    codegen: &TsCodegen<'_>,
    ty: TypeId,
    binding: Option<(DefId, Symbol)>,
    subject: &DiscerneSubject,
    writer: &mut CodeWriter,
) {
    let Some((def_id, name)) = binding else {
        return;
    };
    if let Some(text) = narrowed_pattern_ts_type(codegen, ty, subject.ty) {
        writer.write("const ");
        writer.write(&codegen.binding_ident(def_id, name));
        writer.write(" = ");
        writer.write(&subject.name);
        writer.write(" as ");
        writer.write(&text);
        writer.writeln(";");
    } else {
        write_pattern_binding(codegen, def_id, name, &subject.name, writer);
    }
}

/// Shadow bare-path scrutinees with their narrowed type inside a type-test,
/// resolved family, or variant arm body.
///
/// WHY: `discerne` evaluates each scrutinee into a temporary and tests it with
/// an opaque boolean closure (or a tag check on the temporary), so TypeScript
/// leaves the source binding at its full union type inside the arm body (e.g.
/// `case int { return value }` or a bindingless variant arm reading the bare
/// scrutinee). Rebinding it as `const <ident> = <temp> as <T>;` gives
/// TypeScript the narrowed type when the arm reads the path without rebinding
/// it.
fn write_narrowed_scrutinee_bindings(
    codegen: &TsCodegen<'_>,
    patterns: &[HirPattern],
    subjects: &[DiscerneSubject],
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> handroll::FxHashMap<DefId, String> {
    let mut blocked_idents = collect_pattern_bound_idents(codegen, patterns);
    let mut rebound_casts = handroll::FxHashMap::default();
    for (pattern, subject) in patterns.iter().zip(subjects) {
        let Some(narrowing) = pattern_narrowing(pattern) else {
            continue;
        };
        let Some(scrutinee_def) = subject.path_def else {
            continue;
        };
        if narrowing.matches_subject(codegen, subject.ty)
            || codegen.is_gpu_builtin(scrutinee_def)
            || codegen.qualified_ref(scrutinee_def).is_some()
            || codegen.mut_box(scrutinee_def).is_some()
        {
            continue;
        }
        let ident = codegen.resolve_expr_def(scrutinee_def);
        if ident == "this"
            || blocked_idents.contains(ident)
            || body_top_level_declares_ident(codegen, body, ident)
        {
            continue;
        }
        let usage = arm_body_scrutinee_usage(body, scrutinee_def);
        let Some(text) = narrowing.ts_type(codegen, subject.ty) else {
            continue;
        };
        // A write must target the original binding. Pre-write and post-write
        // reads still carry the tested type, as casts of that live binding, so
        // the entry snapshot is not what a later read observes.
        if usage.rebound {
            if usage.value_read {
                rebound_casts.insert(scrutinee_def, text);
            }
            continue;
        }
        if !usage.read {
            continue;
        }
        blocked_idents.insert(ident.to_owned());
        writer.write("const ");
        writer.write(ident);
        writer.write(" = ");
        writer.write(&subject.name);
        writer.write(" as ");
        writer.write(&text);
        writer.writeln(";");
    }
    rebound_casts
}

enum PatternNarrowing {
    Type(TypeId),
    Variant(DefId),
}

impl PatternNarrowing {
    fn matches_subject(&self, codegen: &TsCodegen<'_>, subject_ty: Option<TypeId>) -> bool {
        let Some(ty) = subject_ty else {
            return false;
        };
        match *self {
            Self::Type(narrowed_ty) => ty == narrowed_ty,
            Self::Variant(variant_def) => matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Struct(struct_def) if *struct_def == variant_def
            ),
        }
    }

    fn ts_type(&self, codegen: &TsCodegen<'_>, subject_ty: Option<TypeId>) -> Option<String> {
        match *self {
            Self::Type(ty) => narrowed_pattern_ts_type(codegen, ty, subject_ty),
            Self::Variant(def_id) => variant_member_ts_type(codegen, def_id, subject_ty),
        }
    }
}

fn pattern_narrowing(pattern: &HirPattern) -> Option<PatternNarrowing> {
    match pattern {
        HirPattern::Family {
            resolved: Some(ty), ..
        }
        | HirPattern::TypeTest { ty, .. } => Some(PatternNarrowing::Type(*ty)),
        HirPattern::Variant(def_id, _) => Some(PatternNarrowing::Variant(*def_id)),
        HirPattern::Alias(_, _, inner) => pattern_narrowing(inner),
        _ => None,
    }
}

fn collect_pattern_bound_idents(
    codegen: &TsCodegen<'_>,
    patterns: &[HirPattern],
) -> FxHashSet<String> {
    fn collect(codegen: &TsCodegen<'_>, pattern: &HirPattern, out: &mut FxHashSet<String>) {
        match pattern {
            HirPattern::Wildcard | HirPattern::Literal(_) | HirPattern::NegatedLiteral(_) => {}
            HirPattern::Binding(def_id, name) => {
                out.insert(codegen.binding_ident(*def_id, *name));
            }
            HirPattern::Alias(def_id, alias, inner) => {
                out.insert(codegen.binding_ident(*def_id, *alias));
                collect(codegen, inner, out);
            }
            HirPattern::Variant(_, bindings) | HirPattern::Or(bindings) => {
                for binding in bindings {
                    collect(codegen, binding, out);
                }
            }
            HirPattern::Family { binding, .. } | HirPattern::TypeTest { binding, .. } => {
                if let Some((def_id, name)) = binding {
                    out.insert(codegen.binding_ident(*def_id, *name));
                }
            }
        }
    }
    let mut idents = FxHashSet::default();
    for pattern in patterns {
        collect(codegen, pattern, &mut idents);
    }
    idents
}

fn body_top_level_declares_ident(
    codegen: &TsCodegen<'_>,
    body: &HirExpression,
    ident: &str,
) -> bool {
    let HirExpressionKind::Block(block) = &body.kind else {
        return false;
    };
    block.statements.iter().any(|stmt| {
        matches!(
            &stmt.kind,
            radix_hir::HirStatementKind::Local(local)
                if codegen.binding_ident(local.def_id, local.name) == ident
        )
    })
}

struct ScrutineeUsage {
    read: bool,
    /// A read that is not itself the target of a write.
    value_read: bool,
    rebound: bool,
}

fn arm_body_scrutinee_usage(body: &HirExpression, def: DefId) -> ScrutineeUsage {
    struct Visitor {
        def: DefId,
        usage: ScrutineeUsage,
        /// The next path of `def` is a store target walked before its value.
        skip_target: bool,
    }
    impl Visitor {
        fn is_target(&self, expr: &HirExpression) -> bool {
            matches!(&expr.kind, HirExpressionKind::Path(d) if *d == self.def)
        }
    }
    impl HirVisitor for Visitor {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if let radix_hir::HirStatementKind::IncDec(inc_dec) = &stmt.kind
                && self.is_target(&inc_dec.target)
            {
                self.usage.rebound = true;
                self.skip_target = true;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Path(d) if *d == self.def => {
                    self.usage.read = true;
                    if self.skip_target {
                        self.skip_target = false;
                    } else {
                        self.usage.value_read = true;
                    }
                }
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                | HirExpressionKind::ShapedConversionAssign(
                    radix_hir::HirShapedConversionAssign { target, .. },
                ) if self.is_target(target) => {
                    self.usage.rebound = true;
                    self.skip_target = true;
                }
                HirExpressionKind::Call(_, _, args, ..) => {
                    if args.iter().any(|arg| {
                        arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            && self.is_target(&arg.expr)
                    }) {
                        self.usage.rebound = true;
                    }
                }
                HirExpressionKind::MethodCall(_, _, _, args, _) => {
                    if args.iter().any(|arg| {
                        arg.marker == Some(radix_hir::HirArgMarker::Mut)
                            && self.is_target(&arg.expr)
                    }) {
                        self.usage.rebound = true;
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = Visitor {
        def,
        usage: ScrutineeUsage {
            read: false,
            value_read: false,
            rebound: false,
        },
        skip_target: false,
    };
    visitor.visit_expr(body);
    visitor.usage
}

fn enum_def_of_type(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<DefId> {
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Enum(def_id) => Some(*def_id),
        Type::Applied(base, _) => enum_def_of_type(codegen, *base),
        _ => None,
    }
}

/// Whether `subject_ty` is already the single tagged-union enum owning
/// `variant_def`, so a direct `<scrutinee>.<tag> === "<Variant>"` test both
/// type-checks and narrows in TypeScript without a carrier probe.
fn is_direct_enum_for_variant(
    codegen: &TsCodegen<'_>,
    subject_ty: Option<TypeId>,
    variant_def: DefId,
) -> bool {
    let Some(ty) = subject_ty else {
        return true;
    };
    let Some(enum_def) = enum_def_of_type(codegen, ty) else {
        return false;
    };
    codegen
        .variant_enum_def(variant_def)
        .is_none_or(|owner| owner == enum_def)
}

fn write_variant_union_condition(
    codegen: &TsCodegen<'_>,
    def_id: DefId,
    scrutinee: &str,
    writer: &mut CodeWriter,
) {
    let enum_check = codegen
        .variant_enum_def(def_id)
        .map(|enum_def| {
            format!(
                " && value[Symbol.for(\"faber.variant.enum\")] === {:?}",
                codegen.enum_marker_id(enum_def)
            )
        })
        .unwrap_or_default();
    writer.write(&format!(
        "((value: any) => {{ return value !== null && typeof value === \"object\" && value.{} === {:?}{enum_check}; }}) ({scrutinee})",
        codegen.enum_discriminant_name(def_id),
        codegen.source_def_name(def_id),
    ));
}

fn find_enum_member_ts_type(
    codegen: &TsCodegen<'_>,
    ty: TypeId,
    target_enum: DefId,
) -> Option<String> {
    if enum_def_of_type(codegen, ty) == Some(target_enum) {
        return types::type_to_ts(codegen, ty).ok();
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Option(inner) => find_enum_member_ts_type(codegen, *inner, target_enum),
        Type::Union(members) | Type::Intersection(members) => members
            .iter()
            .find_map(|member| find_enum_member_ts_type(codegen, *member, target_enum)),
        _ => None,
    }
}

/// The TypeScript type of one enum variant inside `subject_ty`:
/// `Extract<<EnumTsType>, { <disc>: "<VariantName>" }>`.
fn variant_member_ts_type(
    codegen: &TsCodegen<'_>,
    variant_def: DefId,
    subject_ty: Option<TypeId>,
) -> Option<String> {
    let enum_def = codegen.variant_enum_def(variant_def)?;
    let enum_ts = subject_ty
        .and_then(|ty| find_enum_member_ts_type(codegen, ty, enum_def))
        .unwrap_or_else(|| {
            let base = codegen.type_ref(enum_def);
            if let Some(enum_item) = codegen.enum_item(enum_def) {
                let type_params = enum_item
                    .type_params
                    .iter()
                    .filter(|param| param.is_typus())
                    .count();
                if type_params > 0 {
                    let args = vec!["any"; type_params].join(", ");
                    return format!("{base}<{args}>");
                }
            }
            base.into_owned()
        });
    Some(format!(
        "Extract<{enum_ts}, {{ {}: {:?} }}>",
        codegen.enum_discriminant_name(variant_def),
        codegen.source_def_name(variant_def),
    ))
}

fn narrowed_pattern_ts_type(
    codegen: &TsCodegen<'_>,
    ty: TypeId,
    subject_ty: Option<TypeId>,
) -> Option<String> {
    if let Type::Struct(def_id) = normalize_receiver_type(codegen.types.get(ty), codegen)
        && codegen.variant_fields(*def_id).is_some()
    {
        return variant_member_ts_type(codegen, *def_id, subject_ty);
    }
    types::type_to_ts(codegen, ty).ok()
}

fn or_variant_narrowed_scrutinee(
    codegen: &TsCodegen<'_>,
    alternatives: &[HirPattern],
    subject: &DiscerneSubject,
) -> Option<String> {
    let mut needs_narrowing = false;
    let mut variant_types = Vec::new();
    for alternative in alternatives {
        let HirPattern::Variant(def_id, _) = alternative else {
            return None;
        };
        if !is_direct_enum_for_variant(codegen, subject.ty, *def_id) {
            needs_narrowing = true;
        }
        variant_types.push(variant_member_ts_type(codegen, *def_id, subject.ty)?);
    }
    if !needs_narrowing {
        return None;
    }
    Some(format!(
        "({} as {})",
        subject.name,
        variant_types.join(" | ")
    ))
}

fn write_pattern_binding(
    codegen: &TsCodegen<'_>,
    def_id: radix_hir::DefId,
    name: radix_lexer::Symbol,
    value: &str,
    writer: &mut CodeWriter,
) {
    writer.write("const ");
    writer.write(&codegen.binding_ident(def_id, name));
    writer.write(" = ");
    writer.write(value);
    writer.writeln(";");
}

fn write_variant_bindings(
    codegen: &TsCodegen<'_>,
    def_id: radix_hir::DefId,
    bindings: &[HirPattern],
    subject: &DiscerneSubject,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(fields) = codegen.variant_fields(def_id) else {
        return Err(CodegenError {
            message: format!(
                "missing variant field metadata for {}",
                codegen.resolve_def(def_id)
            ),
            args: Vec::new(),
        });
    };
    if bindings.len() > fields.len() {
        return Err(CodegenError {
            message: format!(
                "variant pattern for {} binds {} fields but variant has only {}",
                codegen.resolve_def(def_id),
                bindings.len(),
                fields.len()
            ),
            args: Vec::new(),
        });
    }

    let narrowed_scrutinee = (!is_direct_enum_for_variant(codegen, subject.ty, def_id))
        .then(|| variant_member_ts_type(codegen, def_id, subject.ty))
        .flatten()
        .map(|variant_ts| format!("({} as {variant_ts})", subject.name));
    let scrutinee = narrowed_scrutinee.as_deref().unwrap_or(&subject.name);
    for (pattern, field) in bindings.iter().zip(fields.iter()) {
        write_variant_binding_pattern(codegen, pattern, *field, scrutinee, writer)?;
    }
    Ok(())
}

fn write_variant_binding_pattern(
    codegen: &TsCodegen<'_>,
    pattern: &HirPattern,
    field: radix_lexer::Symbol,
    scrutinee: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Wildcard => Ok(()),
        HirPattern::Binding(def_id, name) => {
            write_variant_field_binding(codegen, *def_id, *name, field, scrutinee, writer);
            Ok(())
        }
        HirPattern::Alias(def_id, alias, inner) => match inner.as_ref() {
            HirPattern::Binding(_, _) => {
                write_variant_field_binding(codegen, *def_id, *alias, field, scrutinee, writer);
                Ok(())
            }
            _ => write_variant_binding_pattern(codegen, inner, field, scrutinee, writer),
        },
        other => Err(CodegenError::not_yet(
            format!("unsupported nested variant binding pattern in TypeScript codegen: {other:?}",),
            Vec::new(),
        )),
    }
}

/// `const <name> = <scrutinee>.<field>;` for one bound variant field.
fn write_variant_field_binding(
    codegen: &TsCodegen<'_>,
    def_id: radix_hir::DefId,
    name: radix_lexer::Symbol,
    field: radix_lexer::Symbol,
    scrutinee: &str,
    writer: &mut CodeWriter,
) {
    writer.write("const ");
    writer.write(&codegen.binding_ident(def_id, name));
    writer.write(" = ");
    writer.write(scrutinee);
    writer.write(".");
    writer.write(codegen.resolve_symbol(field));
    writer.writeln(";");
}

fn pattern_is_catch_all(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Wildcard | HirPattern::Binding(_, _) => true,
        HirPattern::Alias(_, _, inner) => pattern_is_catch_all(inner),
        HirPattern::Or(patterns) => patterns.iter().any(pattern_is_catch_all),
        HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_)
        | HirPattern::Variant(_, _)
        | HirPattern::TypeTest { .. }
        | HirPattern::Family { .. } => false,
    }
}

fn pattern_contains_variant(pattern: &HirPattern) -> bool {
    match pattern {
        HirPattern::Variant(_, _) => true,
        HirPattern::Alias(_, _, inner) => pattern_contains_variant(inner),
        HirPattern::Or(patterns) => patterns.iter().any(pattern_contains_variant),
        HirPattern::Wildcard
        | HirPattern::Binding(_, _)
        | HirPattern::Literal(_)
        | HirPattern::NegatedLiteral(_)
        | HirPattern::TypeTest { .. }
        | HirPattern::Family { .. } => false,
    }
}

fn write_handled_expr(
    codegen: &TsCodegen<'_>,
    scope: u32,
    body: &HirBlock,
    catch: &HirCatch,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if stmt::block_escapes_value_wrapper(handled_effective_body(body))
        || stmt::block_escapes_value_wrapper(&catch.body)
    {
        return Err(stmt::block_value_control_flow_refusal());
    }
    let result = codegen.temp_name('t', scope);
    // The inline-block result is asserted to the failable result type: the
    // const would otherwise narrow to the block's concrete `ok: true` shape
    // and make the `!ok` error arm a `never` (TS4-2 / TS4-3 failable seam).
    writer.write("(() => { ");
    writer.write("const ");
    writer.write(&result);
    writer.write(" = (() => ");
    generate_failable_inline_block(
        codegen,
        handled_effective_body(body),
        catch.binding_ty,
        writer,
    )?;
    writer.write(")() as ");
    writer.write(&crate::failable::faber_result_any_type(
        codegen,
        catch.binding_ty,
    )?);
    writer.write("; ");
    writer.write("if (!");
    writer.write(&result);
    writer.write(".ok) { const ");
    writer.write(codegen.resolve_def(catch.binding_def_id));
    writer.write(" = ");
    crate::failable::write_result_error_of(codegen, &result, writer);
    writer.write("; return (() => ");
    stmt::generate_inline_block(codegen, &catch.body, writer)?;
    writer.write(")(); } ");
    writer.write("return ");
    writer.write(&result);
    writer.write(".value; })()");
    Ok(())
}

#[derive(Clone, Copy)]
struct CatchingSiExpr<'a> {
    scope: u32,
    cond: &'a HirExpression,
    then_block: &'a HirBlock,
    catch: &'a HirCatch,
    else_block: Option<&'a HirBlock>,
}

fn write_catching_si_expr(
    codegen: &TsCodegen<'_>,
    si_expr: CatchingSiExpr<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let CatchingSiExpr {
        scope,
        cond,
        then_block,
        catch,
        else_block,
    } = si_expr;
    if stmt::block_escapes_value_wrapper(then_block)
        || stmt::block_escapes_value_wrapper(&catch.body)
        || else_block.is_some_and(stmt::block_escapes_value_wrapper)
    {
        return Err(stmt::block_value_control_flow_refusal());
    }
    let result = codegen.temp_name('t', scope);
    writer.write("(() => { if (");
    generate_condition_expr(codegen, cond, writer)?;
    writer.write(") { const ");
    writer.write(&result);
    writer.write(" = (() => ");
    generate_failable_inline_block(codegen, then_block, catch.binding_ty, writer)?;
    writer.write(")() as ");
    writer.write(&crate::failable::faber_result_any_type(
        codegen,
        catch.binding_ty,
    )?);
    writer.write("; if (!");
    writer.write(&result);
    writer.write(".ok) { const ");
    writer.write(codegen.resolve_def(catch.binding_def_id));
    writer.write(" = ");
    crate::failable::write_result_error_of(codegen, &result, writer);
    writer.write("; return (() => ");
    stmt::generate_inline_block(codegen, &catch.body, writer)?;
    writer.write(")(); } return ");
    writer.write(&result);
    writer.write(".value; } ");
    if let Some(else_block) = else_block {
        writer.write("return (() => ");
        stmt::generate_inline_block(codegen, else_block, writer)?;
        writer.write(")(); ");
    } else {
        writer.write("return undefined; ");
    }
    writer.write("})()");
    Ok(())
}

pub(super) fn generate_failable_inline_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    err_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    emit_failable_inline_block(
        codegen,
        block,
        err_ty,
        "undefined",
        Destination::FailureRegion,
        writer,
    )
}

pub(crate) fn generate_relaying_inline_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    err_ty: Option<TypeId>,
    absent_tail_value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    emit_failable_inline_block(
        codegen,
        block,
        err_ty,
        absent_tail_value,
        Destination::ProtectedReturn,
        writer,
    )
}

/// `absent_tail_value` is the normal completion when there is no authored tail.
/// A non-void closure uses `undefined as never` for its unreachable fallthrough;
/// a relaying statement handler can use a sentinel to distinguish completion
/// from an explicit return.
fn emit_failable_inline_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    err_ty: Option<TypeId>,
    absent_tail_value: &str,
    destination: Destination,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let local_err_ty = err_ty
        .or_else(|| codegen.current_err_ty())
        .unwrap_or_else(|| codegen.types.primitive(Primitive::String));
    let previous_err_ty = codegen.replace_current_err_ty(Some(local_err_ty));
    let result = crate::failable::with_unwrap_region(codegen, block, writer, |writer| {
        codegen
            .transfers
            .region(codegen, destination, writer, |writer| {
                write_failable_inline_block_inner(
                    codegen,
                    block,
                    absent_tail_value,
                    destination,
                    writer,
                )
            })
    });
    codegen.replace_current_err_ty(previous_err_ty);
    result
}

fn write_failable_inline_block_inner(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    absent_tail_value: &str,
    destination: Destination,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    let breakable_flag = radix_codegen_shared::breakable::is_breakable(block);
    let mut result = Ok(());
    // TS4-3 failable/breakable seam: a `fac { … }` body is a breakable block,
    // so `rumpe` (break) must target a real loop. `generate_block` wraps such
    // blocks in `while (true) { … }`; the failable closure must do the same or
    // the emitted `break` crosses the IIFE boundary (TS1107). The failable
    // `return` is emitted **after** the loop so `break` exits the fac without
    // a fake success value (radix_codegen_shared::breakable contract).
    let label = codegen
        .perge_routes()
        .wrapper(block)
        .map(|route| codegen.temp_name('k', route));
    let loop_wrapped = radix_codegen_shared::breakable::write_labeled_breakable_scope(
        block,
        writer,
        radix_codegen_shared::breakable::BreakableLoopStyle::TypeScript,
        label.as_deref(),
        |writer| {
            result = stmt::emit_breakable_body(codegen, block, writer, |writer| {
                for stmt in &block.statements {
                    stmt::generate_stmt(codegen, stmt, writer)?;
                    writer.write(" ");
                }
                if !breakable_flag {
                    write_failable_block_return(
                        codegen,
                        block,
                        absent_tail_value,
                        destination,
                        writer,
                    )?;
                }
                Ok(())
            });
        },
    );
    if result.is_ok() && loop_wrapped {
        result =
            write_failable_block_return(codegen, block, absent_tail_value, destination, writer);
    }
    writer.write("}");
    result
}

/// The `return` that closes a failable block: its tail value as the success
/// result. A tail that is itself a loop (`fac omnia … dum`, a bare `dum`/`itera`)
/// has no value; it is written as a statement so a failure raised inside it
/// leaves the block as the error result, then the block returns the absent
/// value. Spelled as an expression the loop would sit in its own function and
/// the `return { ok: false }` would only end that function.
fn write_failable_block_return(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    absent_tail_value: &str,
    destination: Destination,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(tail) = &block.expr
        && matches!(
            tail.kind,
            HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. }
        )
        && stmt::write_loop_stmt(codegen, tail, writer)?
    {
        writer.write(&format!(
            "return {{ ok: true as const, value: {absent_tail_value} }}; "
        ));
        return Ok(());
    }
    // A tail `elige`/`discerne` whose arms `redde` or `iace` already yields the
    // block's result from inside the arms; emitted as a value it would be
    // wrapped as a success a second time.
    if !matches!(destination, Destination::FailureRegion)
        && let Some(tail) = &block.expr
        && matches!(tail.kind, HirExpressionKind::Match { .. })
        && stmt::expr_exits_block(tail)
        && stmt::write_loop_stmt(codegen, tail, writer)?
    {
        writer.write(&format!(
            "return {{ ok: true as const, value: {absent_tail_value} }}; "
        ));
        return Ok(());
    }
    writer.write("return ");
    let discard_tail = matches!(destination, Destination::ProtectedReturn) && block.expr.is_some();
    if discard_tail {
        // A statement handler's tail is not an explicit `redde`. Keep a
        // tail error, but discard its success value just like fallthrough.
        writer.writef(format_args!("((r: result.Result<any, any>) => r.ok ? {{ ok: true as const, value: {absent_tail_value} }} : r)("));
    }
    write_failable_block_tail(codegen, block, absent_tail_value, writer)?;
    if discard_tail {
        writer.write(")");
    }
    writer.write("; ");
    Ok(())
}

fn write_failable_block_tail(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    absent_tail_value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(expr) = &block.expr {
        write_failable_return_value(codegen, expr, writer)?;
    } else {
        writer.write(&format!(
            "{{ ok: true as const, value: {absent_tail_value} }}"
        ));
    }
    Ok(())
}

/// Whether the expression is an authored conversion without inline `⊥` default.
///
/// An implicit store conversion enforces its destination's storage policy, but
/// its failure is a store trap, not an alternate-exit payload. Only an authored
/// `↦` conversion has the conversion-failure behavior routed through `⇥`.
pub(super) fn is_fail_capable_conversion(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Conversion {
            recovery: None,
            implicit: None,
            ..
        }
    )
}

/// Emits a failable return value for an unrecovered conversion, wrapping it in
/// a try/catch that converts runtime conversion throws into the error channel.
///
/// Returns `Ok(true)` when the wrapper was emitted. Only applies inside a
/// failable function (`current_err_ty` set); inline `⊥` default and direct
/// failable calls keep their existing lowering.
///
/// # Errors
///
/// Returns [`CodegenError`] when the conversion cannot be rendered.
pub(super) fn write_failable_conversion_value(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.current_err_ty().is_none() || !is_fail_capable_conversion(expr) {
        return Ok(false);
    }
    let failure_value = crate::error_conversion::conversion_failure_error_expr(codegen, expr);
    let bytes_tensor = matches!(&expr.kind, HirExpressionKind::Conversion { source, target: HirConversionTarget::Type(target), .. }
        if matches!(crate::expr::normalize_receiver_type(codegen.types.get(*target), codegen), radix_types::Type::Tensor(..))
            && is_bytes_carrier_expr(source, codegen));
    write_failable_conversion_wrapper(writer, failure_value, bytes_tensor, |writer| {
        generate_expr(codegen, expr, writer)
    })?;
    Ok(true)
}

/// The failable wrapper for a `sit T x ↤ value` binding's conversion: the
/// same protected region as [`write_failable_conversion_value`], around the
/// conversion `source ↦ target_ty` that the declaration itself stores.
///
/// # Errors
///
/// Returns [`CodegenError`] when the conversion cannot be rendered.
pub(crate) fn write_failable_conversion_assign_value(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    init: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_failable_conversion_wrapper(writer, None, false, |writer| {
        write_conversion_assign_conversion(codegen, source, target_ty, None, init, writer)
    })
}

/// `(() => { try { return { ok: true, value: <value> }; } catch … })()`.
///
/// Only a thrown `Error` is a conversion failure. The nested-failure sentinel
/// (`__faberFail`) is a plain object that belongs to the enclosing region's
/// catch, and an assertion failure (`__faberAssertion`) is a program defect,
/// not a conversion failure; both pass through untouched. Byte-to-tensor
/// conversions additionally accept only the marked length failure.
fn write_failable_conversion_wrapper(
    writer: &mut CodeWriter,
    failure_value: Option<String>,
    marker_only: bool,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    writer.write("(() => { try { return { ok: true as const, value: ");
    value(writer)?;
    writer.write(&format!(
        " }}; }} catch (__e) {{ if (!(__e instanceof Error) || (__e as any).{} === true) {{ throw __e; }} ",
        radix_codegen_shared::runtime_api::TS_ASSERTION_MARKER
    ));
    if marker_only {
        writer.write("if ((__e as any).__faberConversion !== true) { throw __e; } ");
    }
    if let Some(failure_value) = failure_value {
        writer.write("return { ok: false as const, error: ");
        writer.write(&failure_value);
        writer.write(" }; } })()");
    } else {
        writer.write("return { ok: false as const, error: __e.message as any }; } })()");
    }
    Ok(())
}

fn write_failable_return_value(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Throw(value) = &expr.kind {
        writer.write("{ ok: false as const, error: ");
        generate_expr(codegen, value, writer)?;
        writer.write(" }");
        return Ok(());
    }
    if codegen.is_direct_failable_call(expr) {
        codegen.mark_result_call(expr);
        generate_expr(codegen, expr, writer)?;
        return Ok(());
    }
    if write_failable_conversion_value(codegen, expr, writer)? {
        return Ok(());
    }
    writer.write("{ ok: true as const, value: ");
    generate_expr(codegen, expr, writer)?;
    writer.write(" }");
    Ok(())
}

pub(super) fn handled_effective_body(body: &HirBlock) -> &HirBlock {
    if body.statements.is_empty()
        && let Some(expr) = &body.expr
        && let HirExpressionKind::Block(inner) = &expr.kind
    {
        return inner;
    }
    body
}

fn push_ts_template_char(out: &mut String, ch: char) {
    match ch {
        '`' => out.push_str("\\`"),
        '\\' => out.push_str("\\\\"),
        '$' => out.push_str("\\$"),
        // A raw line break inside the template would pass through the code
        // writer, which indents every line start: the emitted string would
        // gain the enclosing block's indentation after each newline.
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        _ => out.push(ch),
    }
}

/// Returns whether a block needs an async wrapper (await morphology or
/// `for await` over an async cursor).
///
/// TypeScript only permits `await` / `for await` inside async functions or
/// modules with top-level await. The backend wraps package entry blocks in an
/// IIFE for statement isolation, so it uses this scan to make that wrapper
/// `async` only when the HIR actually requires it.
#[must_use]
pub fn block_contains_await(block: &HirBlock, codegen: &TsCodegen<'_>) -> bool {
    let mut visitor = AwaitDetector {
        found: false,
        yields: false,
        types: codegen.types,
    };
    visitor.visit_block(block);
    visitor.found
}

pub(crate) fn expr_suspends_in_block(block: &HirBlock, codegen: &TsCodegen<'_>) -> bool {
    let mut visitor = AwaitDetector {
        found: false,
        yields: true,
        types: codegen.types,
    };
    visitor.visit_block(block);
    visitor.found
}

/// One arm of a value-position `si`: the arm's lone tail expression when it
/// can stand in the ternary directly, otherwise the arm block as an
/// immediately-invoked function.
///
/// The bare expression is exactly what the function would return, so this
/// applies to a block that is a single value, in a failable region too (the
/// arm yields a value to the ternary, not a `Result`: inside a region the
/// arrow-function form would wrap it in `{ ok: true, value }` and the outer
/// failable return would wrap it again), and never to an arrow function (its
/// return-type annotation is ambiguous before the ternary `:`) or to anything
/// that suspends (`await`, `yield`).
fn write_si_arm(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(value) = block.expr.as_deref()
        && block.statements.is_empty()
        && block.breakable.is_none()
        && !matches!(value.kind, HirExpressionKind::Closure(..))
        && !(codegen.current_err_ty().is_some()
            && matches!(value.kind, HirExpressionKind::Throw(_)))
        && !expr_suspends(value, codegen)
    {
        return generate_expr(codegen, value, writer);
    }
    stmt::write_value_block(codegen, block, false, writer)
}

/// `if (!(cond)) { const r = message; throw Object.assign(__faberRaise(r, __faberAbortClass(r), true), { __faberAssertion: true }); }`, the body of an assertion
/// whether it is wrapped as a value or stands alone as a statement.
fn write_adfirma_if(
    codegen: &TsCodegen<'_>,
    cond: &HirExpression,
    message: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("if (!(");
    generate_expr_bare(codegen, cond, writer)?;
    writer.write(")) { const r = ");
    if let Some(message) = message {
        generate_expr(codegen, message, writer)?;
    } else {
        writer.write("\"assertion failed\"");
    }
    writer.write(&format!(
        "; throw Object.assign(__faberRaise(r, __faberAbortClass(r), true), {{ {}: true }}); }}",
        radix_codegen_shared::runtime_api::TS_ASSERTION_MARKER
    ));
    Ok(())
}

/// An assertion in statement position is the plain `if`, with no
/// immediately-invoked wrapper. Returns `false` (nothing written) for any
/// other expression and for an assertion that suspends, which keeps its
/// wrapper.
pub(crate) fn write_adfirma_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Assert(cond, message) = &expr.kind else {
        return Ok(false);
    };
    if expr_suspends(expr, codegen) {
        return Ok(false);
    }
    write_adfirma_if(codegen, cond, message.as_deref(), writer)?;
    writer.newline();
    Ok(true)
}

/// Whether `expr` suspends (`await`, `for await`, or `yield`) and so cannot
/// leave the arrow-function wrapper it is emitted in.
fn expr_suspends(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let mut visitor = AwaitDetector {
        found: false,
        yields: true,
        types: codegen.types,
    };
    visitor.visit_expr(expr);
    visitor.found
}

struct AwaitDetector<'a> {
    found: bool,
    /// Also treat `yield` as a suspension point.
    yields: bool,
    types: &'a TypeTable,
}

impl HirVisitor for AwaitDetector<'_> {
    fn visit_local(&mut self, local: &HirLocal) {
        if local.is_await {
            self.found = true;
            return;
        }
        radix_hir::visit::walk_local(self, local);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.found || matches!(expr.kind, HirExpressionKind::Closure(..)) {
            return;
        }
        if matches!(
            expr.kind,
            HirExpressionKind::ReturnAwait(_) | HirExpressionKind::Await(_)
        ) || (self.yields && matches!(expr.kind, HirExpressionKind::Yield(_)))
        {
            self.found = true;
            return;
        }
        // `itera ex` over AsyncCursor lowers to `for await` and needs async.
        if let HirExpressionKind::For { iter, .. } = &expr.kind
            && iter
                .ty
                .is_some_and(|ty| matches!(self.types.get(ty), Type::AsyncCursor(_, _)))
        {
            self.found = true;
            return;
        }
        walk_expr(self, expr);
    }
}

/// Writes the body of an aligned or product walk: a statement-position walk
/// uses the full block emitter, an expression-position one the inline form.
fn write_walk_body(
    codegen: &TsCodegen<'_>,
    body: &HirBlock,
    inline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if inline && stmt::block_contains_return_outside_closure(body) {
        return Err(stmt::block_value_control_flow_refusal());
    }
    stmt::generate_loop_block(codegen, body, inline, writer)
}

/// Lockstep walks over lists and written ranges guard equal lengths.
/// Stored intervals refuse before any source is emitted. The optional shared
/// coordinate is the index.
pub(crate) fn write_lockstep_walk(
    codegen: &TsCodegen<'_>,
    walk: &HirExpression,
    inline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::ForLockstep {
        sources,
        coordinates,
        bindings,
        guard_prelude_len,
        guard,
        filter,
        body,
        mutable,
        thread,
    } = &walk.kind
    else {
        return Err(CodegenError {
            message: "lockstep walk requires a lockstep itera expression".to_owned(),
            args: Vec::new(),
        });
    };
    if thread.is_some() {
        return Err(CodegenError::not_yet(
            "lockstep walk cannot carry a thread lane",
            vec![DiagnosticArg::new("issue", "ts_lockstep_thread_lane")],
        ));
    }
    let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
        body,
        *guard_prelude_len,
        guard.as_ref(),
        filter.as_deref(),
        walk.ty,
    );
    let body = materialized.as_ref();
    let mutable = *mutable;
    if sources.len() != bindings.len() || sources.len() < 2 || coordinates.len() > 1 {
        return Err(CodegenError {
            message: "lockstep itera needs one binder per source over two or more sources and at most one coordinate".to_owned(),
            args: Vec::new(),
        });
    }
    // A stored interval descriptor is refused before any source is written:
    // the aligned walk reads `.length` and `[i]`, which the runtime
    // `Intervallum` does not provide. A written `range` head is not a
    // descriptor — it materializes into a typed array below, as Go does.
    if sources.iter().any(|source| {
        !matches!(source.kind, HirExpressionKind::Range { .. })
            && source.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen),
                    Type::Range(..)
                )
            })
    }) {
        return Err(CodegenError::not_yet(
            "lockstep itera does not support range-valued sources",
            vec![DiagnosticArg::new("issue", "ts_lockstep_range_source")],
        ));
    }
    if sources.iter().any(|source| {
        source.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Tensor(..)
            )
        })
    }) {
        return Err(CodegenError::not_yet(
            "lockstep itera cannot walk tensor sources",
            vec![DiagnosticArg::new("issue", "ts_lockstep_tensor_source")],
        ));
    }
    let range_led = matches!(sources[0].kind, HirExpressionKind::Range { .. });
    if range_led
        || sources
            .iter()
            .any(|source| matches!(source.kind, HirExpressionKind::Range { .. }))
    {
        return write_lockstep_ranges(
            codegen,
            sources,
            coordinates,
            bindings,
            body,
            mutable,
            inline,
            writer,
        );
    }
    let seed = bindings[0].0.0;
    let lists: Vec<String> = bindings
        .iter()
        .map(|(def, _)| codegen.temp_name('w', def.0))
        .collect();
    let index = coordinates.first().map_or_else(
        || codegen.temp_name('q', seed),
        |(def, _)| codegen.resolve_def(*def).to_owned(),
    );
    writer.write("{ ");
    for (name, source) in lists.iter().zip(sources) {
        writer.write("const ");
        writer.write(name);
        writer.write(" = ");
        generate_expr(codegen, source, writer)?;
        writer.write("; ");
    }
    for name in &lists[1..] {
        writer.write(&format!(
            "if ({name}.length !== {first}.length) {{ throw __faberRaise(\"iteration sources must have equal length\",70,false); }} ",
            first = lists[0]
        ));
    }
    writer.write(&format!(
        "for (let {index} = 0; {index} < {first}.length; {index}++) {{ ",
        first = lists[0]
    ));
    for ((def, _), list) in bindings.iter().zip(&lists) {
        writer.write(if mutable { "let " } else { "const " });
        writer.write(codegen.resolve_def(*def));
        writer.write(&format!(" = {list}[{index}]; "));
    }
    write_walk_body(codegen, body, inline, writer)?;
    writer.write(" } }");
    Ok(())
}

/// Walk written range heads in lockstep after checking their exact lengths.
fn write_lockstep_ranges(
    codegen: &TsCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    body: &HirBlock,
    mutable: bool,
    inline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let index = coordinates.first().map_or_else(
        || codegen.temp_name('q', bindings[0].0.0),
        |(def, _)| codegen.resolve_def(*def).to_owned(),
    );
    let members = sources
        .iter()
        .zip(bindings)
        .map(|(source, (def, _))| (source, codegen.resolve_def(*def).to_owned(), def.0))
        .collect::<Vec<_>>();
    writer.write("{ ");
    let walk = write_lockstep_range_setup(codegen, &members, writer)?;
    write_lockstep_range_loop(&walk, &members, &index, mutable, writer);
    write_walk_body(codegen, body, inline, writer)?;
    writer.write(" } }");
    Ok(())
}

pub(super) struct LockstepRangeWalk {
    conditions: Vec<String>,
    increments: Vec<String>,
    values: Vec<String>,
}

/// Evaluate each range once and validate all lengths before entering the walk.
pub(super) fn write_lockstep_range_setup(
    codegen: &TsCodegen<'_>,
    sources: &[(&HirExpression, String, u32)],
    writer: &mut CodeWriter,
) -> Result<LockstepRangeWalk, CodegenError> {
    let mut conditions = Vec::new();
    let mut increments = Vec::new();
    let mut values = Vec::new();
    enum Extent {
        Collection {
            length: String,
            list: String,
        },
        Range {
            length: String,
            cursor: String,
            bound: String,
            stride: String,
            admitted: String,
            inclusive: bool,
        },
    }
    let mut lengths = Vec::new();
    let mut length_names = Vec::new();
    for (source, _, key) in sources {
        if !matches!(source.kind, HirExpressionKind::Range { .. }) {
            let list = codegen.temp_name('l', *key);
            let cursor = codegen.temp_name('n', *key);
            let length = codegen.temp_name('w', *key);
            writer.write(&format!("const {list} = "));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!("; let {cursor} = 0; "));
            conditions.push(format!("{cursor} < {list}.length"));
            increments.push(format!("{cursor}++"));
            values.push(format!("{list}[{cursor}]"));
            lengths.push(Extent::Collection {
                length: length.clone(),
                list,
            });
            length_names.push(length);
            continue;
        }
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &source.kind
        else {
            return Err(CodegenError::not_yet(
                "non-range source in range lockstep walk",
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_range_lockstep_member_not_intervallum",
                )],
            ));
        };
        let element = source
            .ty
            .and_then(
                |ty| match normalize_receiver_type(codegen.types.get(ty), codegen) {
                    Type::Range(element, _) => Some(*element),
                    _ => None,
                },
            )
            .ok_or_else(|| CodegenError {
                message: "lockstep range needs an element type".to_owned(),
                args: Vec::new(),
            })?;
        types::type_to_ts(codegen, element)?;
        let binder_inf = inf::is_inf_type(codegen.types, element);
        let carrier = stmt::range_carrier(
            binder_inf,
            [Some(start.as_ref()), Some(end.as_ref()), step.as_deref()]
                .into_iter()
                .flatten(),
        );
        let key = *key;
        let cursor = codegen.temp_name('n', key);
        let bound = codegen.temp_name('e', key);
        let stride = codegen.temp_name('d', key);
        let from = codegen.temp_name('s', key);
        writer.write(&format!("const {from} = "));
        stmt::write_range_operand(codegen, start, carrier, writer)?;
        writer.write(&format!("; const {bound} = "));
        stmt::write_range_operand(codegen, end, carrier, writer)?;
        writer.write(&format!("; const {stride} = "));
        if let Some(step) = step {
            stmt::write_range_operand(codegen, step, carrier, writer)?;
            let zero = match carrier {
                stmt::RangeCarrier::Exact => "0n",
                stmt::RangeCarrier::Number => "0",
            };
            writer.write(&format!("; if (!({stride} > {zero})) throw __faberRaise(\"range step must be positive\",70,false)"));
        } else {
            writer.write(match carrier {
                stmt::RangeCarrier::Exact => "1n",
                stmt::RangeCarrier::Number => "1",
            });
        }
        let seed = stmt::range_seed(&from, &bound, *kind, *descending, carrier);
        writer.write(&format!("; let {cursor} = {seed}; "));
        let admission = stmt::range_condition(&cursor, &from, &bound, *kind, *descending);
        let inclusive = *descending || matches!(kind, radix_hir::HirRangeKind::Inclusive);
        let bound = if *descending { from } else { bound };
        conditions.push(admission.clone());
        let length = codegen.temp_name('w', key);
        length_names.push(length.clone());
        lengths.push(Extent::Range {
            length,
            cursor: cursor.clone(),
            bound,
            stride: stride.clone(),
            admitted: admission,
            inclusive,
        });
        let advance = if *descending { "-=" } else { "+=" };
        increments.push(format!("{cursor} {advance} {stride}"));
        values.push(match (carrier, binder_inf) {
            (stmt::RangeCarrier::Exact, false) if stmt::range_binder_dynamic_integer(codegen, source) => format!("({cursor} >= -9007199254740991n && {cursor} <= 9007199254740991n ? Number({cursor}) : {cursor})"),
            (stmt::RangeCarrier::Exact, false) => format!("Number({cursor})"),
            _ => cursor,
        });
    }
    // BigInt counts avoid rounding or overflowing at either integer carrier edge.
    // Emit these only after all authored steps have been validated.
    for extent in &lengths {
        let Extent::Range {
            length,
            cursor,
            bound,
            stride,
            admitted,
            inclusive,
        } = extent
        else {
            if let Extent::Collection { length, list } = extent {
                writer.write(&format!("const {length} = BigInt({list}.length); "));
            }
            continue;
        };
        let adjustment = if *inclusive {
            "1n"
        } else {
            "(distance % magnitude === 0n ? 0n : 1n)"
        };
        writer.write(&format!("const {length} = {admitted} ? (() => {{ const delta = BigInt({bound}) - BigInt({cursor}); const distance = delta < 0n ? -delta : delta; const step = BigInt({stride}); const magnitude = step < 0n ? -step : step; return distance / magnitude + {adjustment}; }})() : 0n; "));
    }
    for length in &length_names[1..] {
        writer.write(&format!("if ({length} !== {}) {{ throw __faberRaise(\"iteration sources must have equal length\",70,false); }} ", length_names[0]));
    }
    Ok(LockstepRangeWalk {
        conditions,
        increments,
        values,
    })
}

pub(super) fn write_lockstep_range_loop(
    walk: &LockstepRangeWalk,
    sources: &[(&HirExpression, String, u32)],
    index: &str,
    mutable: bool,
    writer: &mut CodeWriter,
) {
    writer.write(&format!(
        "for (let {index} = 0; {}; {index}++, {}) {{ ",
        walk.conditions.join(" && "),
        walk.increments.join(", ")
    ));
    for ((_, name, _), value) in sources.iter().zip(&walk.values) {
        writer.write(if mutable { "let " } else { "const " });
        writer.write(name);
        writer.write(&format!(" = {value}; "));
    }
}

/// Cartesian range-product walk over N >= 2 ranges: every range is evaluated
/// once, in source order, before the walk; the first range is the outermost
/// loop and later ranges nest inward. `rumpe` and `perge` act on the
/// innermost loop.
pub(crate) fn write_range_product_walk(
    codegen: &TsCodegen<'_>,
    walk: &HirExpression,
    inline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::ForRange {
        ranges,
        bindings,
        body,
        mutable,
    } = &walk.kind
    else {
        return Err(CodegenError {
            message: "range product walk requires a range itera expression".to_owned(),
            args: Vec::new(),
        });
    };
    let mutable = *mutable;
    if ranges.len() != bindings.len() || ranges.is_empty() {
        return Err(CodegenError {
            message: "itera range product needs one binder per range".to_owned(),
            args: Vec::new(),
        });
    }
    if ranges
        .iter()
        .any(|range| !is_intervallum_expr(range, codegen))
    {
        return Err(CodegenError {
            message: "itera range product members must be intervallum ranges".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "ts_range_product_member_not_intervallum",
            )],
        });
    }
    let extents: Vec<String> = bindings
        .iter()
        .map(|(def, _)| codegen.temp_name('e', def.0))
        .collect();
    writer.write("{ ");
    for (name, range) in extents.iter().zip(ranges) {
        writer.write("const ");
        writer.write(name);
        writer.write(" = ");
        generate_expr(codegen, range, writer)?;
        writer.write("; ");
    }
    for ((def, _), extent) in bindings.iter().zip(&extents) {
        writer.write(if mutable { "for (let " } else { "for (const " });
        writer.write(codegen.resolve_def(*def));
        writer.write(&format!(" of {extent}) "));
    }
    write_walk_body(codegen, body, inline, writer)?;
    writer.write(" }");
    Ok(())
}

#[cfg(test)]
#[path = "pattern_int_text_test.rs"]
mod pattern_int_text_test;
