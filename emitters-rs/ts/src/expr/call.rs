use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_DIV, EXACT_FLOAT_REM, EXACT_MOD, EXACT_POW, EXACT_SHL, EXACT_SHR, FLOAT_ATAN2,
    FLOAT_HYPOT, FLOAT_POWER, JSON_PARSE, JSON_PARSE_BIG_INT, JSON_STRINGIFY,
    JSON_STRINGIFY_BIG_INT,
};
// TypeScript expression call helpers.

use radix_intrinsics::IntrinsicId;

/// Canonical method-name identity used by receiver dispatch.
fn method_intrinsic(method: &str) -> Option<IntrinsicId> {
    IntrinsicId::from_canonical_key(method)
}

/// Emit a self-contained host placeholder for a compiler-owned GPU builtin.
///
/// Device builtin values stay owned by the MIR-backed WGSL/Metal lanes, so
/// host backends substitute an expression that typechecks (a `never` arrow
/// that throws) but fails loudly if a kernel is ever executed. This mirrors
/// the Rust backend's GPU builtin placeholder policy.
fn write_gpu_builtin_placeholder(codegen: &TsCodegen<'_>, def_id: DefId, writer: &mut CodeWriter) {
    writer.write("(() => { throw __faberRaise(\"TypeScript target cannot execute GPU builtin ");
    writer.write(codegen.gpu_builtin_spelling(def_id));
    writer.write("\",70,false); })()");
}

fn try_generate_intrinsic_call(
    codegen: &TsCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // TS4-2: `norma:json` codec verbs (`json.pange` / `json.solve` /
    // `json.tempta`) lower as a field access on the module binding rather than
    // a bare path, so intercept the qualified spelling before path handling.
    if let HirExpressionKind::Field(base, verb) = &callee.kind
        && let HirExpressionKind::Path(base_def) = base.kind
        && codegen.is_json_module_binding(base_def)
    {
        return write_json_codec(codegen, codegen.resolve_symbol(*verb), args, writer);
    }

    // A single-file emit does not carry the `norma:time` provider module, so
    // its sleep wrappers lower to the same `tempus:dormiet` route the provider
    // body calls. A carried provider keeps its namespace call.
    if !codegen.provider_imports_carried()
        && let HirExpressionKind::Field(base, verb) = &callee.kind
        && let HirExpressionKind::Path(base_def) = base.kind
        && codegen.is_norma_time_module_binding(base_def)
    {
        match (codegen.resolve_symbol(*verb), args) {
            ("now", []) => {
                write_current_instant(writer);
                return Ok(true);
            }
            ("sleep", [argument]) => return write_time_sleep(codegen, argument, false, writer),
            ("sleep_async", [argument]) => {
                return write_time_sleep(codegen, argument, true, writer);
            }
            _ => {}
        }
    }

    let HirExpressionKind::Path(def_id) = callee.kind else {
        return Ok(false);
    };
    if codegen.is_gpu_builtin(def_id) {
        if !args.is_empty() {
            return Err(CodegenError {
                message: "TypeScript GPU builtin placeholder lowering expects a zero-argument call"
                    .to_owned(),
                args: Vec::new(),
            });
        }
        write_gpu_builtin_placeholder(codegen, def_id, writer);
        return Ok(true);
    }
    let name = codegen.resolve_def(def_id);
    if let Some(verb) = name.strip_prefix("json.") {
        return write_json_codec(codegen, verb, args, writer);
    }

    // Stdlib intrinsics are name-based because these prelude functions do not
    // carry receiver types. The mapping keys on a library binding, never the
    // spelling alone: the locale supplies ordinary verbs (`lege`, `scribe`)
    // as user function names too.
    let mapped = if codegen.is_library_binding(def_id) {
        match name {
            // The host console is named explicitly: a module binding (a
            // `norma:console` import spells `console`) can shadow the global
            // inside this module, and a print must never reach the provider.
            "scribe" => Some("(globalThis as any).console.log"),
            "vide" => Some("(globalThis as any).console.error"),
            "mone" => Some("(globalThis as any).console.warn"),
            "lege" => Some("prompt"),
            "floor" => Some("Math.floor"),
            _ => None,
        }
    } else {
        None
    };

    if name == "nunc" && args.is_empty() {
        writer.write("new Date()");
        return Ok(true);
    }

    let Some(target) = mapped else {
        return Ok(false);
    };
    writer.write(target);
    writer.write("(");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(true)
}

/// Wall-clock milliseconds expressed in the nanosecond instant carrier.
fn write_current_instant(writer: &mut CodeWriter) {
    writer.write(INSTANT_FROM_EPOCH);
    writer.write("BigInt(Date.now()) * 1000000n, \"ns\")");
}

/// Lower a method call on the `norma:time` namespace binding.
///
/// The HIR keeps `tempus.sleep(..)` as a method call on the import binding, so
/// this is the normal single-file route for the two sleep wrappers. A carried
/// provider module keeps its own binding call.
fn try_generate_norma_time_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method: Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.provider_imports_carried() {
        return Ok(false);
    }
    let HirExpressionKind::Path(base_def) = &receiver.kind else {
        return Ok(false);
    };
    if !codegen.is_norma_time_module_binding(*base_def) {
        return Ok(false);
    }
    if codegen.resolve_symbol(method) == "now" && args.is_empty() {
        write_current_instant(writer);
        return Ok(true);
    }
    let Some(argument) = args.first() else {
        return Ok(false);
    };
    match codegen.resolve_symbol(method) {
        "sleep" => write_time_sleep(codegen, argument, false, writer),
        "sleep_async" => write_time_sleep(codegen, argument, true, writer),
        _ => Ok(false),
    }
}

/// Lower a `norma:time` sleep wrapper to the `tempus:dormiet` host route.
///
/// The single-file TypeScript floor elides the provider module, so the wrapper
/// has no namespace binding to call. `dormiet` waits synchronously on
/// `Atomics.wait` in the TypeScript clock leaf; the async wrapper returns the
/// same wait as a promise so its caller can hold or await it. A fractional or
/// negative millisecond count is the leaf's `InvalidArgument`, raised through
/// the same trap carriers as the rest of the target.
fn write_time_sleep(
    codegen: &TsCodegen<'_>,
    argument: &HirCallArg,
    asynchronous: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if asynchronous {
        writer.write("(async ");
    } else {
        writer.write("(");
    }
    writer.write("(__ms: number | bigint) => { const __v = typeof __ms === \"bigint\" ? __ms : (Number.isInteger(__ms) ? BigInt(__ms) : null); if (__v === null || __v < 0n) { const __r = \"InvalidArgument\"; throw __faberRaise(__r, __faberAbortClass(__r), false); } if (__v > 0n) { Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, Number(__v > 2147483647n ? 2147483647n : __v)); } })(");
    generate_expr(codegen, &argument.expr, writer)?;
    writer.write(")");
    Ok(true)
}

#[cfg(test)]
#[path = "time_sleep_argument_test.rs"]
mod time_sleep_argument_test;

/// Emit one `norma:json` wire-codec verb lowered to the native JSON surface:
/// `pange`/`stringify` → `JSON.stringify`, `solve`/`parse` → strict
/// `JSON.parse` (failable by contract — a malformed wire throws),
/// `tempta`/`try_parse` → lenient parse returning `null` on failure.
/// English names are the locale-en kernel surface; Latin names stay as
/// aliases so a `locale = "la"` caller still lowers. Returns `Ok(false)`
/// for non-codec verbs so callers can fall through to ordinary call emission.
fn write_json_codec(
    codegen: &TsCodegen<'_>,
    verb: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(arg) = args.first() else {
        return Ok(false);
    };
    // JSON payloads and `inf` cells read and write wide integer tokens as
    // `bigint`; converting them through `number` here would lose digits.
    let (parse, stringify) = if codegen.big_int_json() {
        (&JSON_PARSE_BIG_INT, &JSON_STRINGIFY_BIG_INT)
    } else {
        (&JSON_PARSE, &JSON_STRINGIFY)
    };
    match verb {
        "tempta" | "try_parse" => {
            let parse = codegen.runtime_helper(parse);
            writer.write(&format!("((() => {{ try {{ return {parse}("));
            codegen
                .transfers
                .behind_barrier(|| generate_expr(codegen, &arg.expr, writer))?;
            writer.write("); } catch { return null; } })())");
            Ok(true)
        }
        "solve" | "parse" => {
            let parse = codegen.runtime_helper(parse);
            writer.write(&format!("{parse}("));
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        "pange" | "stringify" => {
            let stringify = codegen.runtime_helper(stringify);
            writer.write(&format!("{stringify}("));
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write(")");
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn try_generate_variant_call(
    codegen: &TsCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return Ok(false);
    };
    let Some(fields) = codegen.variant_fields(def_id) else {
        return Ok(false);
    };
    // A variant of an imported union is reached through its module binding.
    let qualified = codegen.qualified_ref(def_id);
    let variant_name = qualified
        .as_deref()
        .unwrap_or_else(|| codegen.resolve_def(def_id));
    if fields.is_empty() {
        writer.write(variant_name);
        return Ok(true);
    }

    writer.write(variant_name);
    writer.write("(");
    for (idx, field) in fields.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let arg = args
            .iter()
            .find(|arg| arg.name == Some(*field))
            .or_else(|| args.get(idx))
            .ok_or_else(|| CodegenError {
                message: format!(
                    "missing TypeScript argument for variant field {}.{}",
                    variant_name,
                    codegen.resolve_symbol(*field)
                ),
                args: Vec::new(),
            })?;
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(true)
}

// ── method translation ────────────────────────────────────────────────────

// Read the checker's policy witness rather than inferring a policy from the
// method name. Specialized clones substitute concrete words directly into
// `type_args`; unspecialized functions read the forwarded runtime parameter.
enum TensorPolicyWord<'a> {
    Concrete(&'a str),
    Forwarded(String),
}

fn tensor_policy_word<'a>(
    codegen: &'a TsCodegen<'_>,
    call_id: radix_hir::HirId,
    type_args: &[TypeId],
    parameter: &str,
    valid_words: &[&str],
    explicit: bool,
    fallback: &'a str,
) -> Result<TensorPolicyWord<'a>, CodegenError> {
    for &ty in type_args {
        if let Type::Param(symbol) = codegen.types.get(ty)
            && let Some(word) = radix_types::parse_explicit_policy(codegen.resolve_symbol(*symbol))
            && valid_words.contains(&word)
            && codegen.size_binding_named(word).is_none()
        {
            return Ok(TensorPolicyWord::Concrete(word));
        }
    }
    let row = codegen
        .types
        .resolved_generic_calls
        .iter()
        .rev()
        .find(|row| row.call_id == Some(call_id));
    if let Some(binding) = row.and_then(|row| {
        row.bindings
            .iter()
            .find(|binding| codegen.resolve_symbol(binding.name) == parameter)
    }) {
        return match binding.witness {
            radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Policy(word)) => {
                Ok(TensorPolicyWord::Concrete(codegen.resolve_symbol(word)))
            }
            radix_types::GenericWitness::Policy(radix_types::GenericPolicyArg::Param(name)) => {
                codegen
                    .size_binding(name)
                    .map(TensorPolicyWord::Forwarded)
                    .ok_or_else(|| CodegenError {
                        message: format!("TypeScript tensor {parameter} policy is not concrete"),
                        args: Vec::new(),
                    })
            }
            _ => Err(CodegenError {
                message: format!("TypeScript tensor {parameter} policy is not concrete"),
                args: Vec::new(),
            }),
        };
    }
    if explicit {
        return Err(CodegenError {
            message: format!("TypeScript tensor {parameter} policy binding is missing"),
            args: Vec::new(),
        });
    }
    Ok(TensorPolicyWord::Concrete(fallback))
}

fn try_generate_translated_method_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method_name = codegen.resolve_symbol(method);
    // TS4-2: `norma:json` codec verbs lower as `json.pange` / `json.solve` /
    // `json.tempta` method calls on the module binding; intercept before the
    // receiver-typed method table.
    if let HirExpressionKind::Path(receiver_def) = receiver.kind
        && codegen.is_json_module_binding(receiver_def)
        && write_json_codec(codegen, method_name, args, writer)?
    {
        return Ok(true);
    }
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));

    if method_intrinsic(method_name) == Some(IntrinsicId::Fill)
        && args.len() == 1
        && matches!(receiver_type, Some(Type::Tensor(..)))
    {
        // WHY: the TS runtime `reple` mutates its receiver in place and
        // returns `void`, while the intrinsic's semantic result is a filled
        // tensor (SameAsReceiver). A value-position call (e.g. shape-generic
        // `sit x ← t.reple(v)`) must fill a fresh copy and yield it —
        // mirroring the Rust emitter's clone-then-fill for TensorFill.
        let temp = codegen.temp_name('t', receiver.id.0);
        writer.write("(() => { const ");
        writer.write(&temp);
        writer.write(" = ");
        generate_expr(codegen, receiver, writer)?;
        writer.write(".materialize(); ");
        writer.write(&temp);
        writer.write(".reple(");
        write_expr_args(codegen, args, writer)?;
        writer.write("); return ");
        writer.write(&temp);
        writer.write("; })()");
        return Ok(true);
    }

    if tensor_lift::try_generate_math_function(codegen, expr, method_name, receiver, args, writer)?
    {
        return Ok(true);
    }
    if tensor_lift::try_generate_math_binary_function(
        codegen,
        expr,
        method_name,
        receiver,
        args,
        writer,
    )? {
        return Ok(true);
    }
    if tensor_lift::try_generate_silu(codegen, expr, method_name, receiver, args, writer)? {
        return Ok(true);
    }
    if tensor_lift::try_generate_sigmoid(codegen, expr, method_name, receiver, args, writer)? {
        return Ok(true);
    }
    if method_intrinsic(method_name) == Some(IntrinsicId::Fma)
        && args.len() == 2
        && matches!(
            receiver_type,
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
                    | Type::SymbolicFloat { .. }
                    | Type::Tensor(..)
                    | Type::Vector(..)
                    | Type::Matrix(..)
            )
        )
    {
        return Err(CodegenError::not_yet(
            "TypeScript target has no guaranteed fused multiply-add for `fma`",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "ts_fma_unsupported",
            )],
        ));
    }
    if method_intrinsic(method_name) == Some(IntrinsicId::Ldexp)
        && let [exp] = args
    {
        match receiver_type {
            Some(
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
                | Type::PolicyFloat(_, radix_types::NumericWidth::F64)
                | Type::RangedFloat {
                    width: radix_types::NumericWidth::F64,
                    ..
                },
            ) => {
                // WHY: JS `Math` has no `ldexp`, and `x * 2**k` double-rounds
                // and overflows intermediate powers of two. Two steps of
                // `2 ** 1023` / `2 ** -969` keep normal-to-subnormal boundaries
                // exact until the final multiply, yielding single-rounded
                // IEEE 754 `ldexp` for both `number` and `bigint` exponents.
                writer.write("((__x: number, __k: number | bigint): number => { let __n = typeof __k === \"bigint\" ? (__k > 10000n ? 10000 : __k < -10000n ? -10000 : Number(__k)) : (__k > 10000 ? 10000 : __k < -10000 ? -10000 : __k); if (__n > 1023) { __x *= 2 ** 1023; __n -= 1023; if (__n > 1023) { __x *= 2 ** 1023; __n -= 1023; if (__n > 1023) __n = 1023; } } else if (__n < -1022) { __x *= 2 ** -969; __n += 969; if (__n < -1022) { __x *= 2 ** -969; __n += 969; if (__n < -1022) __n = -1022; } } return __x * (2 ** __n); })(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &exp.expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
                | Type::PolicyFloat(_, radix_types::NumericWidth::F32)
                | Type::RangedFloat {
                    width: radix_types::NumericWidth::F32,
                    ..
                },
            ) => {
                // WHY: clamping `k` to `[-500, 500]` keeps `x * 2**k` strictly
                // inside normal binary64 exponents so the multiply is bit-exact
                // and `Math.fround(...)` performs the sole binary32 rounding.
                writer.write("((__x: number, __k: number | bigint): number => { const __n = typeof __k === \"bigint\" ? (__k > 500n ? 500 : __k < -500n ? -500 : Number(__k)) : (__k > 500 ? 500 : __k < -500 ? -500 : __k); return Math.fround(__x * (2 ** __n)); })(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &exp.expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(
                Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SymbolicFloat { .. }
                | Type::Tensor(..)
                | Type::Vector(..)
                | Type::Matrix(..),
            ) => {
                return Err(CodegenError::not_yet(
                    "TypeScript target does not support `ldexp` for this receiver type",
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "ts_ldexp_unsupported",
                    )],
                ));
            }
            _ => {}
        }
    }
    if tensor_lift::try_generate_lerp(codegen, expr, method_name, receiver, args, writer)? {
        return Ok(true);
    }
    if method_intrinsic(method_name) == Some(IntrinsicId::Lerp) && args.len() == 2 {
        let f32 = matches!(
            receiver_type,
            Some(Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32
            ))
        );
        if f32
            || matches!(
                receiver_type,
                Some(
                    Type::Primitive(Primitive::Float)
                        | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
                )
            )
        {
            writer.write("((__a: number, __b: number, __t: number) => ");
            writer.write(if f32 {
                "Math.fround(__a + Math.fround(Math.fround(__b - __a) * __t))"
            } else {
                "__a + (__b - __a) * __t"
            });
            writer.write(")(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            write_expr_args(codegen, args, writer)?;
            writer.write(")");
            return Ok(true);
        }
    }
    if method_intrinsic(method_name) == Some(IntrinsicId::Sigmoid) && args.is_empty() {
        match receiver_type {
            Some(
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64),
            ) => {
                // WHY: `Math.tanh` is IEEE; `0.5 * (1 + tanh(x / 2))` is the
                // stable logistic identity and the same one the MIR lane lowers.
                writer.write("(0.5 * (1 + Math.tanh(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(" * 0.5)))");
                return Ok(true);
            }
            Some(Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)) => {
                writer
                    .write("Math.fround(0.5 * Math.fround(1 + Math.fround(Math.tanh(Math.fround(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(" * 0.5)))))");
                return Ok(true);
            }
            _ => {}
        }
    }
    if matches!(
        method_intrinsic(method_name),
        Some(IntrinsicId::Gelu | IntrinsicId::Silu)
    ) && args.is_empty()
        && matches!(
            receiver_type,
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
            )
        )
    {
        let result_type = expr.ty.map(|mut ty| {
            while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.types.get(ty) {
                ty = *inner;
            }
            codegen.types.get(ty)
        });
        let (wide_f64, narrow_once, per_step_f32) = match result_type.or(receiver_type) {
            Some(
                Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
                | Type::PolicyFloat(_, radix_types::NumericWidth::F64)
                | Type::RangedFloat {
                    width: radix_types::NumericWidth::F64,
                    ..
                },
            ) => (true, false, false),
            Some(Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)) => {
                (true, true, false)
            }
            Some(
                Type::PolicyFloat(_, radix_types::NumericWidth::F32)
                | Type::RangedFloat {
                    width: radix_types::NumericWidth::F32,
                    ..
                },
            ) => (false, false, true),
            _ => {
                return Err(CodegenError::not_yet(
                    format!(
                        "TypeScript scalar `{method_name}` is not supported for this float width"
                    ),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "ts_scalar_activation_unsupported",
                    )],
                ));
            }
        };
        if narrow_once {
            writer.write("Math.fround(");
        }
        if wide_f64 {
            writer.write(if method_intrinsic(method_name) == Some(IntrinsicId::Gelu) {
                "((__x: number) => (0.5 * __x) * (1 + Math.tanh(0.7978845608028654 * (__x + 0.044715 * ((__x * __x) * __x)))))("
            } else {
                "((__x: number) => __x / (1 + Math.exp(-__x)))("
            });
        } else if per_step_f32 {
            writer.write(if method_intrinsic(method_name) == Some(IntrinsicId::Gelu) {
                "((__x: number) => Math.fround(Math.fround(0.5 * __x) * Math.fround(1 + Math.fround(Math.tanh(Math.fround(Math.fround(0.7978845608028654) * Math.fround(__x + Math.fround(Math.fround(0.044715) * Math.fround(Math.fround(__x * __x) * __x)))))))))("
            } else {
                "((__x: number) => Math.fround(__x / Math.fround(1 + Math.fround(Math.exp(-__x)))))("
            });
        }
        generate_expr(codegen, receiver, writer)?;
        writer.write(if narrow_once { "))" } else { ")" });
        return Ok(true);
    }
    if let Some(id) = method_intrinsic(method_name)
        && let Some(function) = radix_codegen_shared::unsupported::scalar_math(
            codegen.types,
            receiver.ty,
            id.canonical_key(),
        )
    {
        // WHY: `Math.*` is IEEE (NaN on a domain miss, infinity on overflow);
        // an `f32` receiver rounds the result back, as the runner stores it.
        // JS has no `Math.exp2`, so `exp2` emits `Math.pow(2, x)`.
        let emit_call = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
            match function {
                radix_types::MirMathFunction::Exp2 => {
                    writer.write("Math.pow(2, ");
                    generate_expr(codegen, receiver, writer)?;
                    writer.write(")");
                    Ok(())
                }
                radix_types::MirMathFunction::Ln => {
                    write_math_unary_call(codegen, receiver, "log", writer)
                }
                other => write_math_unary_call(codegen, receiver, other.name(), writer),
            }
        };
        match receiver_type {
            Some(Type::Primitive(Primitive::Float)) => {
                emit_call(writer)?;
            }
            Some(Type::SizedNumeric(Primitive::Float, width)) => match width {
                radix_types::NumericWidth::F64 => {
                    emit_call(writer)?;
                }
                radix_types::NumericWidth::F32 => {
                    writer.write("Math.fround(");
                    emit_call(writer)?;
                    writer.write(")");
                }
                _ => {
                    return Err(radix_codegen_shared::unsupported::scalar_math_function(
                        function,
                        radix_codegen_shared::unsupported::Target::HirTypeScript,
                    ));
                }
            },
            _ => {
                return Err(radix_codegen_shared::unsupported::scalar_math_function(
                    function,
                    radix_codegen_shared::unsupported::Target::HirTypeScript,
                ));
            }
        }
        return Ok(true);
    }
    if let Some(id @ (IntrinsicId::Atan2 | IntrinsicId::Hypot)) = method_intrinsic(method_name)
        && match id {
            IntrinsicId::Atan2 => radix_codegen_shared::unsupported::scalar_atan2(
                codegen.types,
                receiver.ty,
                id.canonical_key(),
            ),
            IntrinsicId::Hypot => radix_codegen_shared::unsupported::scalar_hypot(
                codegen.types,
                receiver.ty,
                id.canonical_key(),
            ),
            _ => false,
        }
        && let [x] = args
    {
        // WHY: the `float` runtime members are correctly rounded where V8's
        // fdlibm `Math.atan2`/`Math.hypot` can sit one ulp off the libm result
        // the runner prints; an `f32` receiver rounds the result back.
        let helper = codegen.runtime_helper(
            if method_intrinsic(method_name) == Some(IntrinsicId::Hypot) {
                &FLOAT_HYPOT
            } else {
                &FLOAT_ATAN2
            },
        );
        let narrow = matches!(
            receiver_type,
            Some(Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32
            ))
        );
        if narrow {
            writer.write("Math.fround(");
        }
        writer.write(&helper);
        writer.write("(");
        write_array_index(codegen, receiver, writer)?;
        writer.write(", ");
        write_array_index(codegen, &x.expr, writer)?;
        writer.write(")");
        if narrow {
            writer.write(")");
        }
        return Ok(true);
    }

    write_translated_method_dispatch(
        codegen,
        expr,
        method,
        receiver,
        method_name,
        type_args,
        args,
        writer,
    )
}

fn write_translated_method_dispatch(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    method: radix_lexer::Symbol,
    receiver: &HirExpression,
    method_name: &str,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let is_list = matches!(
        receiver_type,
        Some(Type::Array(_) | Type::BoundedArray { .. } | Type::Primitive(Primitive::Bytes),)
    );
    let queue_stack_kind = match receiver_type {
        Some(Type::Queue(_) | Type::BoundedQueue { .. }) => Some("queue"),
        Some(Type::Stack(_) | Type::BoundedStack { .. }) => Some("stack"),
        _ => None,
    };
    let is_number = matches!(
        receiver_type,
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, _,)
        )
    );
    let is_float = matches!(
        receiver_type,
        Some(
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, _)
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
        )
    );
    let modular_width = match receiver_type {
        Some(Type::ModularWord(width)) => Some(*width),
        _ => None,
    };

    if try_generate_frame_method_call(codegen, receiver, method_name, type_args, args, writer)? {
        return Ok(true);
    }

    // `grid.formata<tf32[3, 2]>()` is the zero-copy reshape whose target Figura
    // is the type argument: the runtime `reshape(shape)` takes it as a literal.
    if method_intrinsic(method_name) == Some(IntrinsicId::View)
        && args.is_empty()
        && type_args.len() == 1
        && matches!(receiver_type, Some(Type::Tensor(_, _)))
        && let Type::Tensor(_, shape) =
            normalize_receiver_type(codegen.types.get(type_args[0]), codegen)
    {
        generate_expr(codegen, receiver, writer)?;
        writer.write(".reshape(");
        write_shape_literal(*shape, codegen, writer)?;
        writer.write(")");
        return Ok(true);
    }

    // Specialize only split-carrier tensor cells. Number-only tensor paths
    // retain their existing operators and accumulation loop.
    if let Some(Type::Tensor(element, _)) = receiver_type
        && types::is_dynamic_integer_type(exact::peel(codegen.types.get(*element), codegen.types))
    {
        if args.is_empty()
            && matches!(
                method_intrinsic(method_name),
                Some(IntrinsicId::Sum | IntrinsicId::Mean)
            )
        {
            let add = codegen.runtime_helper(&EXACT_ADD);
            if method_intrinsic(method_name) == Some(IntrinsicId::Mean) {
                writer.write(&format!("((__t: {{ data: (number | bigint)[] }}) => Number(__t.data.reduce((acc, value) => {add}(acc, value), 0)) / __t.data.length)("));
                generate_expr(codegen, receiver, writer)?;
                writer.write(")");
            } else {
                generate_expr(codegen, receiver, writer)?;
                writer.write(&format!(
                    ".data.reduce((acc, value) => {add}(acc, value), 0)"
                ));
            }
            return Ok(true);
        }
        if let [arg] = args {
            let helper = match method_intrinsic(method_name) {
                Some(IntrinsicId::Added) => Some(&radix_codegen_shared::runtime_api::EXACT_ADD),
                Some(IntrinsicId::Subtract | IntrinsicId::Subtracted) => {
                    Some(&radix_codegen_shared::runtime_api::EXACT_SUB)
                }
                Some(IntrinsicId::Multiply | IntrinsicId::Multiplied) => {
                    Some(&radix_codegen_shared::runtime_api::EXACT_MUL)
                }
                _ => None,
            };
            if let Some(helper) = helper {
                writer.write(&format!(
                    "{}.lift(",
                    codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR)
                ));
                generate_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &arg.expr, writer)?;
                writer.write(&format!(
                    ", (__l: number | bigint, __r: number | bigint) => {}(__l, __r))",
                    codegen.runtime_helper(helper)
                ));
                return Ok(true);
            }
        }
    }

    let is_f32_tensor = matches!(
        receiver_type,
        Some(Type::Tensor(element, _))
            if matches!(
                codegen.types.get(*element),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            )
    );

    if method_intrinsic(method_name) == Some(IntrinsicId::Sum) && args.is_empty() && is_f32_tensor {
        // JavaScript numbers provide the wide accumulator; round the finished
        // f32 tensor sum once, as the runner and typed host carriers do.
        writer.write("Math.fround(");
        generate_expr(codegen, receiver, writer)?;
        writer.write(".summa())");
        return Ok(true);
    }

    if method_intrinsic(method_name) == Some(IntrinsicId::Shape)
        && args.is_empty()
        && matches!(receiver_type, Some(Type::Tensor(_, _)))
    {
        write_receiver_member_call(codegen, receiver, "dims", args, writer)?;
        return Ok(true);
    }

    if method_intrinsic(method_name) == Some(IntrinsicId::Rope)
        && args.len() == 2
        && matches!(receiver_type, Some(Type::Tensor(_, _)))
    {
        let Some(dim_ty) = type_args.first() else {
            return Err(CodegenError {
                message: "TypeScript tensor rope dimension is missing".to_owned(),
                args: Vec::new(),
            });
        };
        let Type::Param(sym) = codegen.types.get(*dim_ty) else {
            return Err(CodegenError {
                message: "TypeScript tensor rope dimension is not a size argument".to_owned(),
                args: Vec::new(),
            });
        };
        let dim = call_size_value(codegen, Some(dim_ty), *sym)?;
        let layout = tensor_policy_word(
            codegen,
            expr.id,
            type_args,
            "layout",
            &["interleaved", "half"],
            type_args.len() > 1,
            "interleaved",
        )?;
        let emit_rope = |method: &str, writer: &mut CodeWriter| -> Result<(), CodegenError> {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".");
            writer.write(method);
            writer.write("(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            writer.write(&dim);
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            if is_f32_tensor {
                writer.write(", true");
            }
            writer.write(")");
            Ok(())
        };
        match layout {
            TensorPolicyWord::Concrete("interleaved") => emit_rope("rope", writer)?,
            TensorPolicyWord::Concrete("half") => emit_rope("rope_half", writer)?,
            TensorPolicyWord::Concrete(_) => {
                return Err(CodegenError {
                    message: "unknown TypeScript tensor rope layout".to_owned(),
                    args: Vec::new(),
                });
            }
            TensorPolicyWord::Forwarded(local) => {
                writer.write("(");
                writer.write(&local);
                writer.write(" === \"half\" ? ");
                emit_rope("rope_half", writer)?;
                writer.write(" : ");
                emit_rope("rope", writer)?;
                writer.write(")");
            }
        }
        return Ok(true);
    }

    if method_intrinsic(method_name) == Some(IntrinsicId::Softmax)
        && args.is_empty()
        && matches!(receiver_type, Some(Type::Tensor(_, _)))
    {
        let mask = tensor_policy_word(
            codegen,
            expr.id,
            type_args,
            "mask",
            &["full", "causal"],
            !type_args.is_empty(),
            "full",
        )?;
        let emit_softmax =
            |method: &str, causal: bool, writer: &mut CodeWriter| -> Result<(), CodegenError> {
                generate_expr(codegen, receiver, writer)?;
                writer.write(".");
                writer.write(method);
                writer.write(if causal && is_f32_tensor {
                    "(true)"
                } else {
                    "()"
                });
                Ok(())
            };
        match mask {
            TensorPolicyWord::Concrete("full") => emit_softmax("softmax", false, writer)?,
            TensorPolicyWord::Concrete("causal") => emit_softmax("softmax_causal", true, writer)?,
            TensorPolicyWord::Concrete(_) => {
                return Err(CodegenError {
                    message: "unknown TypeScript tensor softmax mask".to_owned(),
                    args: Vec::new(),
                });
            }
            TensorPolicyWord::Forwarded(local) => {
                writer.write("(");
                writer.write(&local);
                writer.write(" === \"causal\" ? ");
                emit_softmax("softmax_causal", true, writer)?;
                writer.write(" : ");
                emit_softmax("softmax", false, writer)?;
                writer.write(")");
            }
        }
        return Ok(true);
    }

    if is_f32_tensor
        && matches!(
            (method_intrinsic(method_name), args.len()),
            (Some(IntrinsicId::Gelu), 0)
                | (Some(IntrinsicId::CrossEntropy), 1)
                | (Some(IntrinsicId::RmsNorm), 3)
                | (Some(IntrinsicId::LayerNorm), 2..=4)
        )
    {
        generate_expr(codegen, receiver, writer)?;
        writer.write(".");
        writer.write(method_name);
        writer.write("(");
        write_expr_args(codegen, args, writer)?;
        if method_intrinsic(method_name) == Some(IntrinsicId::LayerNorm) {
            for _ in args.len()..4 {
                writer.write(", undefined");
            }
        }
        if !args.is_empty() {
            writer.write(", ");
        }
        writer.write("true)");
        return Ok(true);
    }

    if let Some(runtime_name) =
        tensor_elementwise_runtime_method(receiver_type, method_name, args.len())
    {
        write_receiver_member_call(codegen, receiver, runtime_name, args, writer)?;
        return Ok(true);
    }

    if let Some((_, width)) = vector_expr_type(codegen, receiver)
        && try_generate_vector_method_call(codegen, receiver, method_name, args, width, writer)?
    {
        return Ok(true);
    }

    if matches!(receiver_type, Some(Type::Sparse(_, _)))
        && try_generate_sparsa_method_call(codegen, receiver, method_name, args, writer)?
    {
        return Ok(true);
    }

    if let Some(queue_stack_kind) = queue_stack_kind
        && try_generate_queue_stack_method_call(
            codegen,
            receiver,
            method_name,
            args,
            writer,
            queue_stack_kind,
        )?
    {
        return Ok(true);
    }

    if is_list
        && try_generate_list_method_call(codegen, receiver, method_name, type_args, args, writer)?
    {
        return Ok(true);
    }

    if (is_number
        || is_float
        || matches!(
            receiver_type,
            Some(
                Type::Primitive(Primitive::Decimal)
                    | Type::SaturatingWord(_)
                    | Type::RangedInt { .. }
            )
        )
        || (modular_width.is_none() && exact::is_chain_operand(codegen.types, receiver)))
        && try_generate_numeric_method_call(
            codegen,
            expr,
            receiver,
            method,
            method_name,
            args,
            is_float,
            writer,
        )?
    {
        return Ok(true);
    }

    if let Some(width) = modular_width
        && try_generate_modular_method_call(codegen, receiver, method_name, args, width, writer)?
    {
        return Ok(true);
    }

    write_translated_method_tail_dispatch(codegen, receiver, method_name, args, writer)
}

fn write_translated_method_tail_dispatch(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let is_tabula = matches!(receiver_type, Some(Type::Map(_, _)));
    let is_copia = matches!(receiver_type, Some(Type::Set(_)));
    let is_regex = matches!(receiver_type, Some(Type::Primitive(Primitive::Regex)));
    let is_match = matches!(receiver_type, Some(Type::Primitive(Primitive::Match)));
    let is_text = matches!(
        receiver_type,
        Some(Type::Primitive(Primitive::String | Primitive::Ascii))
    );
    if is_tabula && try_generate_tabula_method_call(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    if is_copia && try_generate_copia_method_call(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    // The Latin names `divide` and `muta` exist on `text` and on `regex`:
    // the receiver's type picks the lowering, never the name alone.
    if is_regex && try_generate_regex_method_call(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    if is_match && try_generate_match_method_call(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    if is_text && try_generate_text_method_call(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    Ok(false)
}

/// The runtime Tensor/Matrix carriers spell the elementwise methods
/// `subtracta` / `multiplicata`; the registry uses the same perfect forms
/// for the Vector/Matrix/Tensor receivers, while the Numeric (scalar)
/// in-place imperative names `subtrahe` / `multiplica` are the legacy
/// spellings that may still reach this site. Rewrite all of them to the
/// carrier name, and only for a one-argument Tensor/Matrix receiver; the
/// runtime has no elementwise division method, so `divisa` / `divisio` /
/// `divida` keep their own lowering paths.
fn tensor_elementwise_runtime_method(
    receiver_type: Option<&Type>,
    method_name: &str,
    arg_count: usize,
) -> Option<&'static str> {
    if arg_count != 1 || !matches!(receiver_type, Some(Type::Tensor(_, _) | Type::Matrix(_, _))) {
        return None;
    }
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Subtract | IntrinsicId::Subtracted) => Some("subtracta"),
        Some(IntrinsicId::Multiply | IntrinsicId::Multiplied) => Some("multiplicata"),
        _ => None,
    }
}

/// Emit `receiver.<member>(args)` for a runtime carrier whose member names
/// are locale-independent (`regex.Regex`, `regex.Match`).
fn write_receiver_member_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    member: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, receiver, writer)?;
    writer.write(".");
    writer.write(member);
    writer.write("(");
    if member == "group" {
        for (idx, arg) in args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            write_array_index(codegen, &arg.expr, writer)?;
        }
    } else {
        write_expr_args(codegen, args, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// The `regex` receiver's operations, as members of the runtime package's
/// `regex.Regex` (RX-8): the registry's Latin names on the left.
fn try_generate_regex_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let member = match (method_intrinsic(method_name), args.len()) {
        (Some(IntrinsicId::Matches), 1) => "matches",
        (Some(IntrinsicId::Find), 1) => "find",
        (Some(IntrinsicId::FindAll), 1) => "findAll",
        (Some(IntrinsicId::Split), 1) => "split",
        (Some(IntrinsicId::Replace), 2) => "replace",
        _ => return Ok(false),
    };
    write_receiver_member_call(codegen, receiver, member, args, writer)?;
    Ok(true)
}

/// The accessors of one match, members of `regex.Match` (RX-8).
fn try_generate_match_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let member = match (method_intrinsic(method_name), args.len()) {
        (Some(IntrinsicId::Text), 0) => "text",
        (Some(IntrinsicId::Start), 0) => "start",
        (Some(IntrinsicId::End), 0) => "end",
        (Some(IntrinsicId::Group), 1) => "group",
        (Some(IntrinsicId::Named), 1) => "named",
        _ => return Ok(false),
    };
    write_receiver_member_call(codegen, receiver, member, args, writer)?;
    Ok(true)
}

fn try_generate_tabula_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Put) if args.len() == 2 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".set(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Get) if args.len() == 1 => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".get(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(") ?? null)");
        }
        Some(IntrinsicId::Has) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".has(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Delete) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".delete(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Length) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".size");
        }
        Some(IntrinsicId::IsEmpty) if args.is_empty() => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".size === 0)");
        }
        Some(IntrinsicId::Keys) if args.is_empty() => {
            writer.write("Array.from(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".keys())");
        }
        Some(IntrinsicId::Values) if args.is_empty() => {
            writer.write("Array.from(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".values())");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_generate_copia_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Add | IntrinsicId::Sink) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".add(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Has) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".has(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Delete) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".delete(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Length) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".size");
        }
        Some(IntrinsicId::IsEmpty) if args.is_empty() => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".size === 0)");
        }
        // `set.filter(f)` / `set.map(f)` build a new set: a `Set` has no
        // `filter` or `map` member, so the lowering goes through the elements.
        Some(IntrinsicId::Filter | IntrinsicId::Map) if args.len() == 1 => {
            let js = if method_intrinsic(method_name) == Some(IntrinsicId::Filter) {
                "filter"
            } else {
                "map"
            };
            writer.write("new Set([...");
            generate_expr(codegen, receiver, writer)?;
            writer.write(&format!("].{js}("));
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write("))");
        }
        Some(IntrinsicId::Union) if args.len() == 1 => {
            writer.write("new Set([...");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ...");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write("])");
        }
        Some(IntrinsicId::Intersection) if args.len() == 1 => {
            let x = hygiene::CLOSURE_ITEM;
            writer.write("(<T>(left: Set<T>, right: Set<T>) => new Set([...left].filter(");
            writer.write(&format!("{x} => right.has({x}))))("));
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Difference) if args.len() == 1 => {
            let x = hygiene::CLOSURE_ITEM;
            writer.write("(<T>(left: Set<T>, right: Set<T>) => new Set([...left].filter(");
            writer.write(&format!("{x} => !right.has({x}))))("));
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::DifferenceSymmetric) if args.len() == 1 => {
            let x = hygiene::CLOSURE_ITEM;
            writer.write("(<T>(left: Set<T>, right: Set<T>) => new Set([...[...left].filter(");
            writer.write(&format!(
                "{x} => !right.has({x})), ...[...right].filter({x} => !left.has({x}))]))("
            ));
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(
            IntrinsicId::Subset
            | IntrinsicId::Subseteq
            | IntrinsicId::Supset
            | IntrinsicId::Supseteq,
        ) if args.len() == 1 => {
            writer.write("(<T>(left: Set<T>, right: Set<T>) => ");
            match method_intrinsic(method_name) {
                Some(IntrinsicId::Subset) => {
                    writer.write("left.size < right.size && [...left].every(x => right.has(x))")
                }
                Some(IntrinsicId::Subseteq) => writer.write("[...left].every(x => right.has(x))"),
                Some(IntrinsicId::Supset) => {
                    writer.write("left.size > right.size && [...right].every(x => left.has(x))")
                }
                _ => writer.write("[...right].every(x => left.has(x))"),
            }
            writer.write(")(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_generate_text_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        // WHY: the optional text read (`s.get(i)` / `s.accipe(i)`) is the i-th
        // Unicode scalar value as a one-character string, `null` (none) for a
        // negative or too-large index. `Array.from` walks by code point, like
        // the scalar index above, so it matches the MIR runner.
        Some(IntrinsicId::Get) if args.len() == 1 => {
            writer.write("((__s, __i) => { const __c = Array.from(__s); return __i >= 0 && __i < __c.length ? __c[__i] : null; })(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            write_array_index(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        // WHY: the contract counts and cuts by Unicode scalar value
        // (`docs/design/textus-intrinsics.md`), but `.length` and `.slice`
        // count UTF-16 code units and split a surrogate pair. `Array.from`
        // walks by code point, like `accipe` above and the MIR runner.
        Some(IntrinsicId::Length) if args.is_empty() => {
            writer.write("Array.from(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(").length");
        }
        Some(IntrinsicId::IsEmpty) if args.is_empty() => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".length === 0)");
        }
        Some(IntrinsicId::Slice) if args.len() == 2 => {
            writer.write("((src: string, lo: number, hi: number): string => { const cs = Array.from(src); if (!(0 <= lo && lo <= hi && hi <= cs.length)) { throw __faberRaise(`text range ${lo}‥${hi} outside 0‥${cs.length}`, 70, false); } return cs.slice(lo, hi).join(\"\"); })(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            write_array_index(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            write_array_index(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Contains) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".includes(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::StartsWith) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".startsWith(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::EndsWith) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".endsWith(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Uppercase) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".toUpperCase()");
        }
        Some(IntrinsicId::Lowercase) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".toLowerCase()");
        }
        Some(IntrinsicId::Trim) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".trim()");
        }
        // `textus.munita()` (escape): a function of the runtime package, since
        // `String` has no such member.
        Some(IntrinsicId::Escape) if args.is_empty() => {
            writer.write(&types::runtime_helper(&REGEX_ESCAPE)?);
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Split) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".split(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::TextBytes) if args.is_empty() => {
            return Err(CodegenError::not_yet(
                "text byte views are not supported on the TypeScript target yet",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "text_bytes_view_target_unsupported_not_yet",
                )],
            ));
        }
        Some(IntrinsicId::Replace) if args.len() == 2 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".replaceAll(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_generate_queue_stack_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
    kind: &str,
) -> Result<bool, CodegenError> {
    match (kind, method_intrinsic(method_name)) {
        (_, Some(IntrinsicId::Append)) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".push(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        ("queue", Some(IntrinsicId::RemoveFirst)) if args.is_empty() => {
            writer.write("((__o) => (__o.shift() ?? null))(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        ("stack", Some(IntrinsicId::RemoveLast)) if args.is_empty() => {
            writer.write("((__o) => (__o.pop() ?? null))(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        (_, Some(IntrinsicId::Length)) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".length");
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("TypeScript {kind} method `{method_name}` has no lowering"),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_queue_stack_method_unsupported",
                )],
            ));
        }
    }
    Ok(true)
}

/// Whether `expr` is a list (so a bound that is a peer list, not a scalar).
fn is_list_expr(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(
        expr.ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        Some(Type::Array(_) | Type::BoundedArray { .. })
    )
}

fn try_generate_list_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Length) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".length");
        }
        Some(IntrinsicId::First) if args.is_empty() => {
            // A missing JavaScript array element is `undefined`, but Faber's
            // optional value is represented by `null` so comparisons against
            // the `null` literal agree with the runner and other targets.
            writer.write("((__o) => __o[0] ?? null)(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Last) if args.is_empty() => {
            // Bind the receiver once: a naive `x[x.length - 1]` would evaluate
            // a side-effecting receiver twice. Normalize an empty array's
            // `undefined` result to the Faber `none` sentinel as well.
            writer.write("(");
            writer.write("((__o) => __o[__o.length - 1])(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(") ?? null)");
        }
        // need cb2b9c47: an absent index reads `undefined`; the optional read
        // is none (`null`) exactly as the map `accipe` above and the runner.
        Some(IntrinsicId::Get) if args.len() == 1 => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write("[");
            write_array_index(codegen, &args[0].expr, writer)?;
            writer.write("] ?? null)");
        }
        Some(IntrinsicId::IsEmpty) if args.is_empty() => {
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(".length === 0)");
        }
        Some(IntrinsicId::Contains) if args.len() == 1 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".includes(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Added) if args.len() == 1 => {
            writer.write("[...");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write("]");
        }
        // The list join. The source length is read once, so `xs.extende(xs)`
        // appends the original elements once; a spread push would overflow
        // the call stack on a long source.
        Some(IntrinsicId::Extend) if args.len() == 1 => {
            writer.write("((__d, __s) => { const __n = __s.length; for (let __i = 0; __i < __n; __i++) __d.push(__s[__i]); })(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        // `immerge` is the sink twin of `appende`: one element write on the
        // same carrier (a list keeps duplicates). The statement emitter owns
        // the bounded carrier's capacity guard.
        Some(IntrinsicId::Append | IntrinsicId::Sink) if args.len() == 1 => {
            // A bounded list's capacity is not enforced by its native array
            // carrier, so appending would silently skip the capacity trap.
            if receiver.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen),
                    Type::BoundedArray { .. }
                )
            }) {
                return Err(CodegenError::not_yet(
                    "bounded list append is not supported on this target".to_owned(),
                    vec![DiagnosticArg::new("issue", "ts_bounded_buffer_unsupported")],
                ));
            }
            generate_expr(codegen, receiver, writer)?;
            writer.write(".push(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Slice) if args.len() == 2 => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".slice(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Take) if args.len() == 1 => {
            // need 7797c432: a list `take` reports a count over the length on
            // the error channel instead of letting `.slice` trim it; the
            // checked carrier is the seam `sectio` takes.
            write_trim_checked(codegen, TrimKind::Take, receiver, args, writer)?;
        }
        Some(IntrinsicId::TakeLast) if args.len() == 1 => {
            // The 2026-11-25 ruling reports a negative or past-the-end count,
            // the same checked carrier as `take`.
            write_trim_checked(codegen, TrimKind::TakeLast, receiver, args, writer)?;
        }
        Some(IntrinsicId::Drop) if args.len() == 1 => {
            write_trim_checked(codegen, TrimKind::Drop, receiver, args, writer)?;
        }
        _ => {
            return write_list_mid_method_call(
                codegen,
                receiver,
                method_name,
                type_args,
                args,
                writer,
            );
        }
    }
    Ok(true)
}

fn write_list_mid_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    type_args: &[TypeId],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Drop) if args.len() == 1 => {
            // `int` is `number | bigint` here, but `Array.slice` takes a number.
            generate_expr(codegen, receiver, writer)?;
            writer.write(".slice(Number(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write("))");
        }
        Some(IntrinsicId::Invert) if args.is_empty() => {
            writer.write("[...");
            generate_expr(codegen, receiver, writer)?;
            writer.write("].reverse()");
        }
        Some(IntrinsicId::Reverse) if args.is_empty() => {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".reverse()");
        }
        Some(IntrinsicId::Sorted | IntrinsicId::Sort) if args.len() == 1 => {
            if !type_args.is_empty() {
                return Err(CodegenError::not_yet(
                    "list sort direction policy is not supported on the TypeScript target yet"
                        .to_owned(),
                    Vec::new(),
                ));
            }
            write_list_sort_by_key(
                codegen,
                receiver,
                method_intrinsic(method_name) == Some(IntrinsicId::Sorted),
                &args[0].expr,
                writer,
            )?;
        }
        Some(IntrinsicId::Sorted) if args.is_empty() => {
            if !type_args.is_empty() {
                return Err(CodegenError::not_yet(
                    "list sort direction policy is not supported on the TypeScript target yet"
                        .to_owned(),
                    Vec::new(),
                ));
            }
            writer.write("[...");
            generate_expr(codegen, receiver, writer)?;
            writer.write("].sort((a, b) => a < b ? -1 : a > b ? 1 : 0)");
        }
        Some(IntrinsicId::Sort) if args.is_empty() => {
            if !type_args.is_empty() {
                return Err(CodegenError::not_yet(
                    "list sort direction policy is not supported on the TypeScript target yet"
                        .to_owned(),
                    Vec::new(),
                ));
            }
            generate_expr(codegen, receiver, writer)?;
            writer.write(".sort((a, b) => a < b ? -1 : a > b ? 1 : 0)");
        }
        _ => {
            return write_list_tail_method_call(codegen, receiver, method_name, args, writer);
        }
    }
    Ok(true)
}

fn write_list_tail_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Filter) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "filter", args, writer)?;
        }
        Some(IntrinsicId::Map) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "map", args, writer)?;
        }
        Some(IntrinsicId::Join) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "join", args, writer)?;
        }
        Some(IntrinsicId::Reduce) if args.len() == 2 => {
            write_js_method_call(codegen, receiver, "reduce", args, writer)?;
        }
        Some(IntrinsicId::Cumulate) if args.len() == 2 => {
            // Keep the scan serial: each map step updates the carried prefix
            // before returning that prefix to the result array.
            let acc_ty = args[1]
                .expr
                .ty
                .map(|ty| types::type_to_ts(codegen, ty))
                .transpose()?
                .unwrap_or_else(|| "unknown".to_owned());
            writer.write(&format!("((__reducer, __acc: {acc_ty}) => "));
            generate_expr(codegen, receiver, writer)?;
            writer.write(".map(__value => { __acc = __reducer(__acc, __value); return __acc; }))(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        // Target builtins are independent of the source's reader locale.
        Some(IntrinsicId::All) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "every", args, writer)?;
        }
        Some(IntrinsicId::Any) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "some", args, writer)?;
        }
        // First match in list order, `null` when none: `Array.find` stops at the
        // first true result exactly as `some` does. Normalize `undefined` in a
        // helper rather than with `?? null`: TypeScript 6 can prove a search on
        // an empty array is always `undefined` and rejects that redundant `??`.
        Some(IntrinsicId::FindMatching) if args.len() == 1 => {
            writer.write("((__found) => __found === undefined ? null : __found)(");
            write_js_method_call(codegen, receiver, "find", args, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::RemoveFirst) if args.is_empty() => {
            writer.write("(");
            write_js_method_call(codegen, receiver, "shift", args, writer)?;
            writer.write(" ?? null)");
        }
        Some(IntrinsicId::RemoveLast) if args.is_empty() => {
            writer.write("(");
            write_js_method_call(codegen, receiver, "pop", args, writer)?;
            writer.write(" ?? null)");
        }
        Some(IntrinsicId::BitAndAssign) if args.len() == 1 => {
            write_js_method_call(codegen, receiver, "join", args, writer)?;
        }
        // `xs ⊔ b` / `xs ⊓ b`: each element bounded by the scalar.
        Some(IntrinsicId::Maximum | IntrinsicId::Minimum)
            if args.len() == 1 && !is_list_expr(&args[0].expr, codegen) =>
        {
            let bound = if method_intrinsic(method_name) == Some(IntrinsicId::Maximum) {
                "max"
            } else {
                "min"
            };
            let wide = receiver.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen),
                    Type::Array(element) | Type::BoundedArray { element, .. }
                        if {
                            let elem = exact::peel(codegen.types.get(*element), codegen.types);
                            types::is_dynamic_integer_type(elem) || types::type_rides_bigint(elem)
                        }
                )
            });
            if wide {
                let token = if method_intrinsic(method_name) == Some(IntrinsicId::Maximum) {
                    ">"
                } else {
                    "<"
                };
                writer.write(&format!(
                    "((__r, __b) => __r.map((__v) => __v {token} __b ? __v : __b))("
                ));
            } else {
                writer.write(&format!(
                    "((__r, __b) => __r.map((__v) => Math.{bound}(__v, __b)))("
                ));
            }
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        // The index of the first greatest (least) element, `none` for an empty
        // list; a NaN never beats a number, and an all-NaN list keeps index 0.
        Some(IntrinsicId::Argmax | IntrinsicId::Argmin) if args.is_empty() => {
            let better = if method_intrinsic(method_name) == Some(IntrinsicId::Argmax) {
                ">"
            } else {
                "<"
            };
            writer.write(&format!(
                "((__a: (number | bigint)[]): number | null => {{ let __best = -1; \
                 for (let __i = 0; __i < __a.length; __i++) {{ const __v = __a[__i]; \
                 if (Number.isNaN(__v)) {{ if (__best < 0) {{ __best = __i; }} continue; }} \
                 if (__best < 0 || Number.isNaN(__a[__best]) || __v {better} __a[__best]) {{ __best = __i; }} }} \
                 return __best < 0 ? null : __best; }})("
            ));
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Sum) if args.is_empty() => {
            // A `bigint`-carried element (`inf`, `d64`, the 64-bit exact
            // words) sums in the exact carrier: a `number` `0` seed would
            // both mistype and lose exactness past 2^53.
            let bigint_elements = receiver.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen),
                    Type::Array(element) | Type::BoundedArray { element, .. }
                        if crate::types::type_rides_bigint(codegen.types.get(*element))
                )
            });
            let dynamic_integer_elements = receiver.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen),
                    Type::Array(element) | Type::BoundedArray { element, .. }
                        if crate::types::is_dynamic_integer_type(
                            exact::peel(codegen.types.get(*element), codegen.types)
                        )
                )
            });
            // A 64-bit modular-word list sums exactly and lands its total in
            // the checked word store, after converting each split-carrier cell
            // to the helper's bigint accumulator.
            let word_width = receiver.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen) {
                    Type::Array(element) | Type::BoundedArray { element, .. } => {
                        match normalize_receiver_type(codegen.types.get(*element), codegen) {
                            Type::ModularWord(width @ (NumericWidth::U64 | NumericWidth::I64)) => {
                                Some(*width)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            });
            if let Some(width) = word_width {
                let suffix = match width {
                    NumericWidth::U64 => "u64",
                    _ => "i64",
                };
                let name = format!("store_{suffix}");
                let item = radix_codegen_shared::runtime_api::TABLE
                    .iter()
                    .find(|item| {
                        item.ns == radix_codegen_shared::runtime_api::Namespace::Modulus
                            && item.name == name
                    })
                    .ok_or_else(|| CodegenError {
                        message: format!("internal: missing modular runtime helper `{name}`"),
                        args: Vec::new(),
                    })?;
                writer.write(&codegen.runtime_helper(item));
                writer.write("(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(".reduce((acc, value) => acc + (typeof value === \"bigint\" ? value : BigInt(value)), 0n)");
                writer.write(")");
                return Ok(true);
            }
            generate_expr(codegen, receiver, writer)?;
            if dynamic_integer_elements {
                writer.write(&format!(
                    ".reduce((acc, value) => {}(acc, value), 0)",
                    codegen.runtime_helper(&EXACT_ADD)
                ));
            } else {
                writer.write(if bigint_elements {
                    ".reduce((acc, value) => acc + value, 0n)"
                } else {
                    ".reduce((acc, value) => acc + value, 0)"
                });
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_generate_numeric_method_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    method_name: &str,
    args: &[HirCallArg],
    is_float: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let decimal_receiver =
        radix_codegen_shared::decimal::decimal_expr_width(receiver, codegen.types).is_some();
    if decimal_receiver
        && args.is_empty()
        && matches!(
            method_intrinsic(method_name),
            Some(IntrinsicId::Abs | IntrinsicId::Sign | IntrinsicId::Sqrt)
        )
    {
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_STORE)));
        write_dec(codegen, expr, writer)?;
        writer.write(", \"expression result\", \"\")");
        return Ok(true);
    }
    if decimal_receiver
        && args.len() == 1
        && !args[0].spread
        && matches!(
            method_intrinsic(method_name),
            Some(IntrinsicId::Minimum | IntrinsicId::Maximum)
        )
    {
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_STORE)));
        write_dec(codegen, expr, writer)?;
        writer.write(", \"expression result\", \"\")");
        return Ok(true);
    }
    if method_name == "__faber_glyph_power:direct" && args.len() == 1 && !args[0].spread {
        if decimal_receiver {
            write_decimal_power(codegen, receiver, &args[0].expr, writer)?;
            return Ok(true);
        }
        if is_float {
            writer.write(&codegen.runtime_helper(&FLOAT_POWER));
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            return Ok(true);
        }
        let bounded_trapping_int = receiver.ty.is_some_and(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen) {
                Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => true,
                Type::SizedNumeric(
                    Primitive::Int | Primitive::Signed | Primitive::Unsigned,
                    width,
                ) => !width.is_unbounded() && !width.is_decimal(),
                _ => false,
            }
        });
        if bounded_trapping_int {
            let needs_number = expr
                .ty
                .and_then(|ty| exact::shape_of_type_id(codegen.types, ty))
                .is_some_and(|shape| !types::is_bigint_word(shape.width));
            if needs_number {
                writer.write("Number(");
            }
            writer.write(&codegen.runtime_helper(&EXACT_POW));
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            if needs_number {
                writer.write(")");
            }
            return Ok(true);
        }
        return Err(CodegenError::not_yet(
            "TypeScript direct numeric power has no lowering for this carrier".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "ts_failable_scalar_arith_unsupported",
            )],
        ));
    }
    if decimal_receiver
        && args.len() == 1
        && !args[0].spread
        && method_intrinsic(method_name) == Some(IntrinsicId::Power)
    {
        write_decimal_power(codegen, receiver, &args[0].expr, writer)?;
        return Ok(true);
    }
    // Decimal rounding markers have no carrier lowering on this target.
    if decimal_receiver && method_name.starts_with("__faber_glyph_round:") {
        return Err(CodegenError::not_yet(
            format!("TypeScript decimal method `{method_name}` has no lowering"),
            vec![DiagnosticArg::new("issue", "ts_decimal_method_unsupported")],
        ));
    }
    match method_intrinsic(method_name) {
        // The nine failable scalar arithmetic methods lower onto the error
        // channel (issue #2491; the mir-lower twin is #2614). Receivers the
        // emitter does not lower here — the decimal and unbounded widths —
        // stay fail-closed: the decimal `power` is lowered above, and the
        // unbounded `inf` routes through the exact `inf` dispatch before this
        // one, so only a decimal shift/division method can reach this refusal.
        Some(
            IntrinsicId::Divided
            | IntrinsicId::Divide
            | IntrinsicId::Modulo
            | IntrinsicId::ModuloAssign
            | IntrinsicId::Power
            | IntrinsicId::ShiftedLeft
            | IntrinsicId::ShiftLeft,
        )
        | Some(IntrinsicId::ShiftedRight | IntrinsicId::ShiftRight)
            if args.len() == 1
                && !codegen.is_failable_scalar_arith_method_call(receiver.ty, method) =>
        {
            return Err(CodegenError::not_yet(
                format!(
                    "TypeScript failable scalar arithmetic method `{method_name}` has no error-channel lowering"
                ),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_failable_scalar_arith_unsupported",
                )],
            ));
        }
        Some(
            IntrinsicId::Divided
            | IntrinsicId::Divide
            | IntrinsicId::Modulo
            | IntrinsicId::ModuloAssign
            | IntrinsicId::Power
            | IntrinsicId::ShiftedLeft
            | IntrinsicId::ShiftLeft,
        )
        | Some(IntrinsicId::ShiftedRight | IntrinsicId::ShiftRight)
            if args.len() == 1 =>
        {
            write_failable_scalar_arith_call(codegen, expr, receiver, method_name, args, writer)?;
        }
        Some(IntrinsicId::Finite) if args.is_empty() && is_float => {
            writer.write("Number.isFinite(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Infinite) if args.is_empty() && is_float => {
            writer.write("((v) => !Number.isFinite(v) && !Number.isNaN(v))(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Nan) if args.is_empty() && is_float => {
            writer.write("Number.isNaN(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Abs) if args.is_empty() => {
            if exact::is_wide_integer(receiver, codegen.types) {
                writer.write(&format!(
                    "{}(",
                    codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_ABS)
                ));
                generate_expr(codegen, receiver, writer)?;
                writer.write(")");
            } else {
                write_math_unary_call(codegen, receiver, "abs", writer)?;
            }
        }
        Some(IntrinsicId::Sign) if args.is_empty() => {
            if exact::is_wide_integer(receiver, codegen.types) {
                writer.write(&format!("{}(", codegen.runtime_helper(&EXACT_CMP)));
                generate_expr(codegen, receiver, writer)?;
                writer.write(", 0)");
            } else {
                write_math_unary_call(codegen, receiver, "sign", writer)?;
            }
        }
        // Rounding methods are the infallible twins of the glyphs (#5695); typecheck
        // rewrites resolved float rounding methods to the glyph marker.
        _ if args.is_empty()
            && is_float
            && matches!(
                method_name,
                "__faber_glyph_round:round"
                    | "__faber_glyph_round:floor"
                    | "__faber_glyph_round:ceiling"
                    | "__faber_glyph_round:truncate"
            ) =>
        {
            write_ts_rounding_call(codegen, expr, receiver, method_name, writer)?;
        }
        // Exact integer power is intercepted before numeric translation; the
        // remaining number carriers use the runtime's IEEE-conforming power
        // (JS `Math.pow` keeps two historical NaNs the runner does not).
        Some(IntrinsicId::Power) if args.len() == 1 => {
            writer.write(&codegen.runtime_helper(&FLOAT_POWER));
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        Some(IntrinsicId::Minimum) if args.len() == 1 => {
            write_math_binary_call(codegen, receiver, &args[0].expr, "min", writer)?;
        }
        Some(IntrinsicId::Maximum) if args.len() == 1 => {
            write_math_binary_call(codegen, receiver, &args[0].expr, "max", writer)?;
        }
        Some(IntrinsicId::Approx) if args.len() == 2 && is_float => {
            writer.write("(Math.abs(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(" - ");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(") <= ");
            generate_expr(codegen, &args[1].expr, writer)?;
            writer.write(")");
        }
        _ if args.len() == 1 => {
            if let Some(op) = numeric_value_operator(method_name) {
                writer.write("(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(" ");
                writer.write(op);
                writer.write(" ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
            } else if let Some(op) = numeric_assignment_operator(method_name) {
                generate_expr(codegen, receiver, writer)?;
                writer.write(" ");
                writer.write(op);
                writer.write(" ");
                generate_expr(codegen, &args[0].expr, writer)?;
            } else {
                return Ok(false);
            }
        }
        _ if args.is_empty() => {
            if let Some(op) = numeric_unary_value_operator(method_name) {
                writer.write("(");
                writer.write(op);
                generate_expr(codegen, receiver, writer)?;
                writer.write(")");
            } else if let Some(op) = numeric_unary_assignment_operator(method_name) {
                generate_expr(codegen, receiver, writer)?;
                writer.write(" = ");
                writer.write(op);
                generate_expr(codegen, receiver, writer)?;
            } else {
                return Ok(false);
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// How the enclosing frame consumes a failable numeric method's `Result`.
///
/// The same site machinery the `MethodCall` arm applies to the other failable
/// method calls, reduced to what a numeric receiver can be: an unhandled call
/// in `main`'s own frame throws its error (D17.8), a channel-less frame takes
/// the same defensive route, and a call inside a failable function or
/// `fac`/`cape` body unwraps through the nested-failure sentinel. A call marked
/// as a raw result position (the `call ⊥ default` form) takes neither wrapper.
fn numeric_failable_unwrap(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
) -> Result<(bool, bool), CodegenError> {
    let unwrap = (codegen.unhandled_call_throws() || codegen.current_err_ty().is_none())
        && !codegen.is_result_call(expr);
    let nested = !unwrap && codegen.nested_failable_unwrap(expr)?;
    Ok((unwrap, nested))
}

/// Emit the raw `result.Result` value of one failable scalar arithmetic value
/// form over a one-argument receiver.
///
/// The bounded integer families compute through the exact runtime helpers and
/// carry every helper failure on the channel — the same errors the mir failable
/// helper returns (the mir-lower twin is #2614): a zero divisor, a negative
/// shift count, a negative exponent. The float families compute IEEE math:
/// `potentia` never fails (the checker still types the channel, and the float
/// power expansion has no failure to report), while `divisa` and `modulata`
/// fail on a zero divisor exactly where the mir checked division reports one.
fn write_scalar_arith_result(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    value_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let [arg] = args else {
        return Err(CodegenError {
            message: format!(
                "TypeScript failable scalar arithmetic method `{method_name}` requires one argument"
            ),
            args: Vec::new(),
        });
    };
    codegen.note_result_namespace();
    if receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    }) {
        let (ok_value, zero_check) = match method_intrinsic(method_name) {
            // IEEE pow: never fails, so the channel stays quiet.
            Some(IntrinsicId::Power) => {
                let helper = codegen.runtime_helper(&FLOAT_POWER);
                (format!("{helper}(b, c)"), None)
            }
            Some(IntrinsicId::Divided) => ("b / c".to_owned(), Some("integer division failed")),
            Some(IntrinsicId::Modulo) => {
                let rem = codegen.runtime_helper(&EXACT_FLOAT_REM);
                (format!("{rem}(b, c)"), Some("integer division failed"))
            }
            _ => {
                return Err(CodegenError::not_yet(
                    format!(
                        "TypeScript failable scalar arithmetic method `{method_name}` has no float lowering"
                    ),
                    vec![DiagnosticArg::new(
                        "issue",
                        "ts_failable_scalar_arith_unsupported",
                    )],
                ));
            }
        };
        let zero_arm = zero_check
            .map(|message| format!("c === 0 ? {{ ok: false, error: {message:?} }} : "))
            .unwrap_or_default();
        // A bare object literal as the arrow's expression body needs its
        // parentheses; behind a ternary it does not.
        let body = if zero_check.is_none() {
            format!("({{ ok: true, value: {ok_value} }})")
        } else {
            format!("{{ ok: true, value: {ok_value} }}")
        };
        writer.write(&format!(
            "((b: number, c: number): result.Result<number, string> => {zero_arm}{body})("
        ));
        generate_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    let helper = codegen.runtime_helper(match method_intrinsic(method_name) {
        Some(IntrinsicId::Divided | IntrinsicId::Divide) => &EXACT_DIV,
        Some(IntrinsicId::Modulo | IntrinsicId::ModuloAssign) => &EXACT_MOD,
        Some(IntrinsicId::Power) => &EXACT_POW,
        Some(IntrinsicId::ShiftedLeft | IntrinsicId::ShiftLeft) => &EXACT_SHL,
        Some(IntrinsicId::ShiftedRight | IntrinsicId::ShiftRight) => &EXACT_SHR,
        _ => {
            return Err(CodegenError::not_yet(
                format!(
                    "TypeScript failable scalar arithmetic method `{method_name}` has no lowering"
                ),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_failable_scalar_arith_unsupported",
                )],
            ));
        }
    });
    let carrier =
        |ty: Option<TypeId>| match ty.and_then(|ty| exact::shape_of_type_id(codegen.types, ty)) {
            Some(shape) if !types::is_bigint_word(shape.width) => "number",
            _ => "number | bigint",
        };
    let wrapper_ty = carrier(receiver.ty);
    let result_ty = carrier(value_ty);
    let argument_ty = "number | bigint";
    // The shift method reports a result outside `[-2^63, 2^64 - 1]` on its
    // error channel, unlike the `⇐` operator.
    let (compute, value) = if matches!(
        method_intrinsic(method_name),
        Some(IntrinsicId::ShiftedLeft | IntrinsicId::ShiftLeft)
    ) {
        (
            format!(
                "const r = b != 0 && c > 63 ? 2n ** 64n : {helper}(b, c); \
                 if (r < -9223372036854775808n || r > 18446744073709551615n) \
                 return {{ ok: false, error: \"integer overflow\" }}; "
            ),
            "r".to_owned(),
        )
    } else {
        (String::new(), format!("{helper}(b, c)"))
    };
    let ok_value = if result_ty == "number" {
        format!("Number({value})")
    } else {
        value
    };
    writer.write(&format!(
        "((b: {wrapper_ty}, c: {argument_ty}): result.Result<{result_ty}, string> => \
         {{ try {{ {compute}return {{ ok: true, value: {ok_value} }}; }} catch (__e: any) {{ \
         return {{ ok: false, error: String((__e as Error).message ?? __e) }}; }} }})("
    ));
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &arg.expr, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit one of the nine failable scalar arithmetic methods (`divisa`/`divida`,
/// `modulata`/`modula`, `potentia`, `sinistrata`/`sinistra`, `dextrata`/`dextra`)
/// onto the error channel (issue #2491; the mir-lower twin is #2614).
///
/// A value form emits its `Result` through the site machinery, exactly like the
/// other failable method calls. An in-place form (`divida`/`modula`/`sinistra`/
/// `dextra`, a unit result over a mutable place) stores only on success: the
/// assigned value unwraps the failable compute, so a failure throws through the
/// site unwrap before the assignment completes.
fn write_failable_scalar_arith_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (unwrap, nested) = numeric_failable_unwrap(codegen, expr)?;
    if let Some(value_form) = match method_intrinsic(method_name) {
        Some(IntrinsicId::Divide) => Some("divisa"),
        Some(IntrinsicId::ModuloAssign) => Some("modulata"),
        Some(IntrinsicId::ShiftLeft) => Some("sinistrata"),
        Some(IntrinsicId::ShiftRight) => Some("dextrata"),
        _ => None,
    } {
        generate_expr(codegen, receiver, writer)?;
        writer.write(" = ");
        let value = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
            write_failable_unwrap_open(codegen, unwrap, nested, writer);
            // An in-place store checks the exact value before narrowing.
            write_scalar_arith_result(codegen, receiver, value_form, args, None, writer)?;
            write_failable_unwrap_close(unwrap, nested, writer);
            Ok(())
        };
        match receiver
            .ty
            .and_then(|ty| exact::shape_of_type_id(codegen.types, ty))
        {
            // The in-place form stores back into the receiver, so a narrow
            // cell range-checks the computed value exactly as the value form's
            // declaration store does.
            Some(shape) => exact::write_stored_integer(codegen, receiver, shape, &value, writer)?,
            None => value(writer)?,
        }
        return Ok(());
    }
    write_failable_unwrap_open(codegen, unwrap, nested, writer);
    // A power's inferred range can be wider than its base. Only narrow
    // the helper result when the checker proves it fits the number carrier.
    let value_ty = if method_intrinsic(method_name) == Some(IntrinsicId::Power) {
        expr.ty
    } else {
        receiver.ty
    };
    write_scalar_arith_result(codegen, receiver, method_name, args, value_ty, writer)?;
    write_failable_unwrap_close(unwrap, nested, writer);
    Ok(())
}

fn write_js_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, receiver, writer)?;
    writer.write(".");
    writer.write(method_name);
    writer.write("(");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn write_math_unary_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("Math.");
    writer.write(method_name);
    writer.write("(");
    generate_expr(codegen, receiver, writer)?;
    writer.write(")");
    Ok(())
}

fn write_math_binary_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    arg: &HirExpression,
    method_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let wide = [receiver, arg].iter().any(|value| {
        exact::is_wide_integer(value, codegen.types)
            || value.ty.is_some_and(|ty| {
                types::is_dynamic_integer_type(exact::peel(codegen.types.get(ty), codegen.types))
            })
    });
    let exact_bound = wide
        && [receiver, arg]
            .iter()
            .all(|value| exact::is_chain_operand(codegen.types, value))
        && matches!(method_name, "min" | "max");
    if exact_bound {
        let token = if method_name == "min" { "<" } else { ">" };
        writer.write(&format!(
            "((__a: number | bigint, __b: number | bigint) => __a {token} __b ? __a : __b)("
        ));
    } else {
        writer.write("Math.");
        writer.write(method_name);
        writer.write("(");
    }
    if exact_bound {
        generate_expr(codegen, receiver, writer)?;
    } else {
        write_array_index(codegen, receiver, writer)?;
    }
    writer.write(", ");
    if exact_bound {
        generate_expr(codegen, arg, writer)?;
    } else {
        write_array_index(codegen, arg, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn numeric_value_operator(method_name: &str) -> Option<&'static str> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Added) => Some("+"),
        Some(IntrinsicId::Subtracted) => Some("-"),
        Some(IntrinsicId::Multiplied) => Some("*"),
        Some(IntrinsicId::BitAnd) => Some("&"),
        Some(IntrinsicId::BitOr) => Some("|"),
        Some(IntrinsicId::Flipped) => Some("^"),
        Some(IntrinsicId::Greater) => Some(">"),
        Some(IntrinsicId::Less) => Some("<"),
        Some(IntrinsicId::AtLeast) => Some(">="),
        Some(IntrinsicId::AtMost) => Some("<="),
        _ => None,
    }
}

fn numeric_assignment_operator(method_name: &str) -> Option<&'static str> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Add) => Some("+="),
        Some(IntrinsicId::Subtract) => Some("-="),
        Some(IntrinsicId::Multiply) => Some("*="),
        Some(IntrinsicId::BitAndAssign) => Some("&="),
        Some(IntrinsicId::BitOrAssign) => Some("|="),
        Some(IntrinsicId::Flip) => Some("^="),
        _ => None,
    }
}

fn numeric_unary_value_operator(method_name: &str) -> Option<&'static str> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Negated) => Some("-"),
        Some(IntrinsicId::Complemented) => Some("~"),
        _ => None,
    }
}

fn numeric_unary_assignment_operator(method_name: &str) -> Option<&'static str> {
    match method_intrinsic(method_name) {
        Some(IntrinsicId::Negate) => Some("-"),
        Some(IntrinsicId::Complement) => Some("~"),
        _ => None,
    }
}

// ── modular word (`modulus<W>`) emission ──────────────────────────────────
//
// TS4-1: `modulus<u8>/<u16>/<u32>/<u64>` words carry wrap (mod 2^W) unsigned
// arithmetic. JS has no native unsigned integer type, so every arithmetic,
// bitwise, shift, division and modulo op is routed through the per-width
// `modulus` runtime function. 64-bit words are `bigint`; all other widths are
// JS `number`. Comparisons remain plain operators.

/// Width of a modular-word expression, resolving aliases/refs.
pub(crate) fn modular_expr_width(
    expr: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<NumericWidth> {
    match expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
    {
        Some(Type::ModularWord(width)) => Some(*width),
        _ => None,
    }
}

fn write_ts_rounding_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    receiver: &HirExpression,
    method_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let result_type = expr
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    let is_float_result = matches!(
        result_type,
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    );
    let is_f32 = matches!(
        result_type,
        Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
    );
    if !is_float_result {
        writer.write(&format!(
            "((__v: number): number => (!Number.isFinite(__v) || __v < -9223372036854775808 || __v >= 9223372036854775808) ? (() => {{ throw __faberRaise({:?}, 70, false); }})() : __v)(",
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
        ));
    } else if is_f32 {
        writer.write("Math.fround(");
    }
    match method_name {
        "__faber_glyph_round:round" => {
            writer.write(
                "((x: number): number => { const r = Math.round(x); \
                 return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; })(",
            );
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        "__faber_glyph_round:floor" => write_math_unary_call(codegen, receiver, "floor", writer)?,
        "__faber_glyph_round:ceiling" => write_math_unary_call(codegen, receiver, "ceil", writer)?,
        "__faber_glyph_round:truncate" => {
            write_math_unary_call(codegen, receiver, "trunc", writer)?
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("TypeScript rounding `{method_name}` has no lowering"),
                vec![DiagnosticArg::new(
                    "issue",
                    "ts_rounding_marker_unsupported",
                )],
            ));
        }
    }
    if !is_float_result || is_f32 {
        writer.write(")");
    }
    Ok(())
}
