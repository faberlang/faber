//! Function and method-call lowering for the Go backend.
//!
//! Calls are the densest interop point between Faber semantics and Go surface
//! syntax. This file handles variant constructors before ordinary call syntax,
//! recovers tuple-like spread calls when semantic types make that safe, maps
//! builtin intrinsics to Go runtime functions, and translates selected stdlib
//! collection methods into Go slices and maps.
//!
//! INVARIANTS
//! ==========
//! - Receiver shape is explicit: struct-definition paths become `self`, and
//!   non-addressable struct values are copied into a temporary so pointer
//!   receiver methods can still be called.
//! - Method translations only fire when receiver type and arity match known
//!   contracts. A catalog intrinsic with no lowering is a compile error. A
//!   user genus still falls back to its capitalized Go method name.
//! - Spread-call recovery is type-driven and only applies to one array argument
//!   feeding a multi-parameter function.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::hygiene;
use radix_codegen_shared::runtime_api::{
    INF_CMP, ORDER_ORDER, REGEX_ESCAPE, REGEX_REPLACE_EACH, SERMO_AS_MEUS, SERMO_AS_TUUS,
    SERMO_MEUS, SERMO_TUUS, TENSOR_DISLOCO, TENSOR_DISLOCO_PTR, TENSOR_EDGE_CLAMP,
    TENSOR_EDGE_REFLECT, TENSOR_EDGE_WRAP, TENSOR_LIMES, TENSOR_LIMES_PTR, TEXT_LOWER, TEXT_SPLIT,
    TEXT_UPPER,
};
use radix_hir::{HirArgMarker, HirCallArg};
use radix_intrinsics::IntrinsicId;

const SCOPE: u32 = 0;

pub(crate) struct MethodCall<'a> {
    pub(crate) method: radix_lexer::Symbol,
    pub(crate) type_args: &'a [radix_types::TypeId],
    pub(crate) args: &'a [HirCallArg],
    pub(crate) result_ty: Option<radix_types::TypeId>,
}

pub(super) fn generate_call_expr(
    codegen: &GoCodegen<'_>,
    callee: &HirExpression,
    type_args: &[radix_types::TypeId],
    args: &[HirCallArg],
    call_id: radix_hir::HirId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = callee.kind
        && codegen.is_variant_def(def_id)
    {
        // Variant names in callee position construct tagged values rather
        // than call ordinary Go functions.
        return generate_variant_constructor(codegen, def_id, None, args, writer);
    }
    if try_generate_spread_call_recovery(codegen, callee, args, writer)? {
        return Ok(());
    }
    if try_generate_intrinsic_call(codegen, callee, args, writer)? {
        return Ok(());
    }
    // WHY: an optional function value is pointer storage (`*func(int) int`),
    // so a call needs the payload dereference `(*fn)(args)`; Go parses a bare
    // `*fn(args)` as dereferencing the call's result.
    let callee_is_optional_func = optional_func_payload(codegen, callee).is_some();
    if callee_is_optional_func {
        writer.write("(*");
    }
    // A narrowed binding's HIR type is the payload (`T`) while its Go storage
    // stays `*T`, so the callee goes through the narrowed-use dereference.
    generate_narrowed_use_expr(codegen, callee, writer)?;
    if callee_is_optional_func {
        writer.write(")");
    }
    write_explicit_type_args(codegen, type_args, writer)?;
    writer.write("(");
    // A namespace call `module.member` or selectively imported function is an
    // external call with no local FunctionParamInfo row; its canonical
    // signature supplies the slots.
    let namespace_sig = match &callee.kind {
        HirExpressionKind::Field(object, member) => match &object.kind {
            HirExpressionKind::Path(module) => {
                codegen.imported_function_sig(*module, *member).cloned()
            }
            _ => None,
        },
        HirExpressionKind::Path(def_id) => {
            codegen.imported_selective_function_sig(*def_id).cloned()
        }
        _ => None,
    };
    let direct_callee = match callee.kind {
        HirExpressionKind::Path(def_id) => Some(def_id),
        _ => None,
    };
    let direct_params = direct_callee.and_then(|def_id| codegen.function_params(def_id));
    // The checker's resolved generic row of this call: a callee `size`
    // parameter reads as the call's size argument in a witness-ended
    // parameter store.
    let size_row = radix_types::find_resolved_generic_call(
        &codegen.types.resolved_generic_calls,
        direct_callee,
        call_id,
    );
    // An imported `module.member` call carries the provider's own leading size
    // facts; its explicit size arguments fill the provider's leading slots
    // exactly as a same-module call does. Without carried facts the call keeps
    // the conservative decline.
    let imported_sizes = match (&callee.kind, namespace_sig.is_some()) {
        (HirExpressionKind::Field(object, member), true) => match &object.kind {
            HirExpressionKind::Path(module) => {
                codegen.imported_runtime_size_params(*module, *member)
            }
            _ => None,
        },
        _ => None,
    };
    if namespace_sig.is_some()
        && imported_sizes.is_none()
        && has_explicit_size_args(codegen, type_args)
    {
        return Err(imported_size_refusal());
    }
    let local_sizes = match &callee.kind {
        HirExpressionKind::Path(def_id) => codegen.runtime_size_params(*def_id),
        _ => None,
    };
    let wrote_leading = if let Some(sizes) = local_sizes {
        write_leading_size_values(
            codegen,
            type_args,
            sizes
                .iter()
                .map(|(index, name, whole)| (*index, codegen.resolve_symbol(*name), *whole)),
            writer,
        )?
    } else if let Some(sizes) = imported_sizes {
        write_leading_size_values(
            codegen,
            type_args,
            sizes
                .iter()
                .map(|(index, name, whole)| (*index, name.as_str(), *whole)),
            writer,
        )?
    } else {
        false
    };
    let has_trailing = if let Some(params) = direct_params {
        !params.is_empty()
    } else {
        !args.is_empty()
    };
    if wrote_leading && has_trailing {
        writer.write(", ");
    }
    if let Some(params) = direct_params {
        generate_direct_call_args_with_optional_params(codegen, params, args, size_row, writer)?;
    } else if let Some(sig) = namespace_sig.or_else(|| callee_func_sig(codegen, callee).cloned()) {
        generate_indirect_call_args(codegen, &sig.params, args, writer)?;
    } else {
        generate_call_args(codegen, args, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// Whether `ty` is one of the marked size type arguments the HIR transports in
/// place of the size parameters Go erases.
fn is_size_marker(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(codegen.types.get(ty), Type::Param(name)
    if radix_types::parse_explicit_size(codegen.resolve_symbol(*name)).is_some())
}

fn has_explicit_size_args(codegen: &GoCodegen<'_>, args: &[radix_types::TypeId]) -> bool {
    args.iter().copied().any(|ty| is_size_marker(codegen, ty))
}

/// Emit the leading run-time size values a call passes before its ordinary
/// arguments, in the provider's slot order. Each slot indexes the call's
/// *marked* size arguments, not its full type-argument list; the return says
/// whether any value was written so the caller can place its comma.
fn write_leading_size_values<'a>(
    codegen: &GoCodegen<'_>,
    type_args: &[radix_types::TypeId],
    slots: impl IntoIterator<Item = (usize, &'a str, bool)>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let marked: Vec<_> = type_args
        .iter()
        .copied()
        .filter(|ty| is_size_marker(codegen, *ty))
        .collect();
    let mut wrote = false;
    for (index, name, whole) in slots {
        if wrote {
            writer.write(", ");
        }
        writer.write(&call_size_value(codegen, marked.get(index), name, whole)?);
        wrote = true;
    }
    Ok(wrote)
}

fn imported_size_refusal() -> CodegenError {
    CodegenError {
        message: "Go cannot bind explicit size arguments on imported functions".to_owned(),
        args: vec![DiagnosticArg::new("issue", "go_size_value_unbound")],
    }
}

/// The run-time value of one leading size parameter, read from the call's
/// marked size argument: an explicit natural literal, or the caller's local
/// bound for `size name`.
fn call_size_value(
    codegen: &GoCodegen<'_>,
    ty: Option<&radix_types::TypeId>,
    size: &str,
    whole: bool,
) -> Result<String, CodegenError> {
    if let Some(ty) = ty
        && let Type::Param(sym) = codegen.types.get(*ty)
    {
        match radix_types::parse_explicit_size(codegen.resolve_symbol(*sym)) {
            Some(radix_types::ExplicitSize::Natural(value)) => {
                return Ok(if whole {
                    format!("[]int{{{value}}}")
                } else {
                    value.to_string()
                });
            }
            Some(radix_types::ExplicitSize::Shape(dims)) if whole => {
                let dims: Vec<String> = dims.iter().map(u64::to_string).collect();
                return Ok(format!("[]int{{{}}}", dims.join(", ")));
            }
            Some(radix_types::ExplicitSize::Name(operand)) => {
                // The caller's declared `let size` witnesses, then its own
                // generic size bindings: the operand names whichever is in
                // scope, and a witness declared in an inner block wins.
                let bound = codegen
                    .size_witness_local_named(operand)
                    .map(|local| (local, false))
                    .or_else(|| {
                        codegen
                            .size_bindings
                            .borrow()
                            .iter()
                            .find(|(symbol, _)| codegen.resolve_symbol(**symbol) == operand)
                            .map(|(_, (local, whole))| (local.clone(), *whole))
                    });
                if let Some((bound, bound_whole)) = bound {
                    return Ok(if whole && !bound_whole {
                        format!("[]int{{{bound}}}")
                    } else {
                        bound
                    });
                }
            }
            Some(radix_types::ExplicitSize::Shape(_)) | None => {}
        }
    }
    Err(CodegenError {
        message: format!(
            "size parameter `{size}` has no run-time value in scope at the Go call site"
        ),
        args: vec![
            DiagnosticArg::new("issue", "go_size_value_unbound"),
            DiagnosticArg::new("size", size.to_owned()),
        ],
    })
}

/// Map a Faber type argument to its Go spelling, including compiler-owned
/// tensor edge-policy markers.
fn type_arg_to_go(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Result<String, CodegenError> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::TensorEdgePolicy(policy) => {
            let helper = match policy {
                radix_types::BuiltinTensorEdgePolicy::Clamp => &TENSOR_EDGE_CLAMP,
                radix_types::BuiltinTensorEdgePolicy::Reflect => &TENSOR_EDGE_REFLECT,
                radix_types::BuiltinTensorEdgePolicy::Wrap => &TENSOR_EDGE_WRAP,
            };
            codegen.rt_helper(helper)
        }
        _ => types::type_to_go(codegen, ty),
    }
}

/// The explicit instantiation `[T, U]` of a generic call, or nothing.
fn write_explicit_type_args(
    codegen: &GoCodegen<'_>,
    type_args: &[radix_types::TypeId],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Go erases size parameters; the HIR transports them as marked type
    // parameters, not Go type arguments.
    let mut type_args = type_args
        .iter()
        .copied()
        .filter(|ty| !is_size_marker(codegen, *ty))
        .peekable();
    if type_args.peek().is_none() {
        return Ok(());
    }
    writer.write("[");
    for (index, ty) in type_args.enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(&type_arg_to_go(codegen, ty)?);
    }
    writer.write("]");
    Ok(())
}

/// The function type of a callee that is a function value (a local, a
/// parameter, a field or a closure literal).
pub(super) fn callee_func_sig<'a>(
    codegen: &'a GoCodegen<'_>,
    callee: &HirExpression,
) -> Option<&'a radix_types::FuncSig> {
    let ty = callee.ty?;
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Func(sig) => Some(sig),
        // An optional function value keeps the same callable signature behind
        // the pointer storage, so its argument slots are read the same way.
        Type::Option(_) => optional_func_payload(codegen, callee),
        _ => None,
    }
}

/// The function signature of an optional function value (`T ∪ none` where the
/// payload is a function type), whose Go storage is `*func(...)`.
fn optional_func_payload<'a>(
    codegen: &'a GoCodegen<'_>,
    callee: &HirExpression,
) -> Option<&'a radix_types::FuncSig> {
    let ty = callee.ty?;
    let Type::Option(inner) = normalize_receiver_type(codegen.types.get(ty), codegen.types) else {
        return None;
    };
    match normalize_receiver_type(codegen.types.get(*inner), codegen.types) {
        Type::Func(sig) => Some(sig),
        _ => None,
    }
}

/// Arguments of a call through a function value: each `mut` slot of the
/// function type passes the caller's place, like a direct call does, and each
/// optional slot wraps a plain argument value like a direct call does.
///
/// The namespace-struct path has no `FunctionParamInfo`, so optionality is read
/// from the function type's own `T ∪ none` parameter slots.
pub(super) fn generate_indirect_call_args(
    codegen: &GoCodegen<'_>,
    params: &[radix_types::ParamType],
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        let Some(param) = params.get(idx) else {
            generate_expr(codegen, &arg.expr, writer)?;
            continue;
        };
        let optional_payload = (!arg.spread)
            .then(|| optional_param_payload(codegen, param.ty))
            .flatten();
        if arg.marker == Some(HirArgMarker::Copy) && !arg.spread {
            let mut source = CodeWriter::new();
            if let Some(inner) = optional_payload {
                generate_option_wrapped_expr(codegen, &arg.expr, inner, &mut source)?;
            } else {
                generate_expr_for_go_type(codegen, &arg.expr, param.ty, &mut source)?;
            }
            write_copied_call_arg(
                codegen,
                &arg.expr,
                param.ty,
                false,
                &source.finish(),
                writer,
            )?;
        } else if let Some(inner) = optional_payload {
            generate_option_wrapped_expr(codegen, &arg.expr, inner, writer)?;
        } else if !arg.spread && codegen.is_mut_pointer_sig_param(param) {
            generate_mut_pointer_arg(codegen, &arg.expr, param.ty, writer)?;
        } else {
            // WHY: a narrowed optional binding keeps `*T` storage; an
            // argument read as a value must deref to the payload like a
            // direct call does (generate_expr_for_go_type).
            generate_expr_for_go_type(codegen, &arg.expr, param.ty, writer)?;
        }
    }
    Ok(())
}

/// The payload type of an optional parameter slot (`T ∪ none`), or `None` when
/// the parameter is not optional.
fn optional_param_payload(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<radix_types::TypeId> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Option(inner) => Some(*inner),
        _ => None,
    }
}

pub(super) fn generate_optional_chain_call_args(
    codegen: &GoCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let signature = callee.ty.and_then(|ty| {
        let ty = normalize_receiver_type(codegen.types.get(ty), codegen.types);
        let callable = match ty {
            Type::Option(inner) => {
                normalize_receiver_type(codegen.types.get(*inner), codegen.types)
            }
            other => other,
        };
        match callable {
            Type::Func(signature) => Some(signature),
            _ => None,
        }
    });
    if let Some(signature) = signature {
        generate_indirect_call_args(codegen, &signature.params, args, writer)
    } else {
        generate_call_args(codegen, args, writer)
    }
}

pub(super) fn write_console_write(shim: crate::StdioWriteShim, writer: &mut CodeWriter) {
    writer.write(match shim {
        crate::StdioWriteShim::Line => {
            "(func(msg string) error { _, err := fmt.Println(msg); return err })"
        }
        crate::StdioWriteShim::Partial => {
            "(func(msg string) error { _, err := fmt.Print(msg); return err })"
        }
        crate::StdioWriteShim::Bytes => {
            "(func(data []uint8) error { _, err := os.Stdout.Write(data); return err })"
        }
    });
}

pub(super) fn write_time_sleep(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_codegen_shared::runtime_api::{SERMO_DRAIN_RESULT, SERMO_OPEN, SERMO_SET_OPENER};
    let open = codegen.rt_helper(&SERMO_OPEN)?;
    let opener = codegen.rt_helper(&SERMO_SET_OPENER)?;
    let drain = codegen.rt_helper(&SERMO_DRAIN_RESULT)?;
    // Error-returning so awaited (`sleep_async`) callers that unpack an
    // error compile; a failed drain still traps here, so void callers that
    // discard the return never observe a swallowed failure.
    writer.write(&format!(
        "(func(ms int) error {{ v := {open}(\"tempus:dormiet\"); {opener}(&v, ms); if err := {drain}(&v); err != nil {{ panic(err.Error()) }}; return nil }})"
    ));
    Ok(())
}

pub(super) fn generate_method_call_expr(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    call: &MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(module) = receiver.kind
        && codegen.is_console_line_read(module, call.method)
    {
        writer.write(&codegen.rt_helper(&radix_codegen_shared::runtime_api::SERMO_READ_LINE)?);
        writer.write("()");
        return Ok(());
    }
    if let HirExpressionKind::Path(module) = receiver.kind
        && codegen.is_time_sleep(module, call.method)
    {
        write_time_sleep(codegen, writer)?;
        writer.write("(");
        generate_call_args(codegen, call.args, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::Path(module) = receiver.kind
        && let Some(shim) = codegen.console_write(module, call.method)
    {
        write_console_write(shim, writer);
        writer.write("(");
        generate_call_args(codegen, call.args, writer)?;
        writer.write(")");
        return Ok(());
    }
    if matches!(
        receiver.kind,
        HirExpressionKind::NonNull(_, radix_hir::HirNonNullKind::Value)
    ) && is_statement_form_mutator(codegen.resolve_symbol(call.method))
    {
        // The statement-form mutators write through a binding place; only
        // `appende`/`adde` at statement position have the asserted form.
        return Err(CodegenError::not_yet(
            "Go cannot write through a non-null assertion receiver here".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_non_null_mutating_receiver_unsupported",
            )],
        ));
    }
    if matches!(receiver.kind, HirExpressionKind::Empty)
        && method_intrinsic(codegen.resolve_symbol(call.method)) == Some(IntrinsicId::Create)
        && call.args.len() == 2
    {
        // The typed zero `Type {}` lowers to a `crea` call on a pre-typed
        // vacua receiver; the vacua already carries the type's zero and
        // shape, so the call adds nothing.
        return generate_expr(codegen, receiver, writer);
    }
    if codegen.is_target_rooted(receiver) {
        // A target-native method call is verbatim Go: the method spelling
        // goes through unchanged (no capitalize) and Go's own compiler
        // statically checks the call under the same trust law.
        generate_expr(codegen, receiver, writer)?;
        writer.write(".");
        writer.write(codegen.resolve_symbol(call.method));
        writer.write("(");
        generate_call_args(codegen, call.args, writer)?;
        writer.write(")");
        return Ok(());
    }
    // In a module with target imports a dynamic method call is target-rooted;
    // one that is not cannot be statically checked and is refused by name.
    if codegen.has_target_imports()
        && receiver.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Primitive(Primitive::Unknown)
            )
        })
    {
        return Err(CodegenError {
            message: format!(
                "method `{}` on a dynamic value is not rooted at a target-native import",
                codegen.resolve_symbol(call.method)
            ),
            args: vec![DiagnosticArg::new(
                "issue",
                "go_target_value_untyped_member",
            )],
        });
    }
    if try_generate_translated_method_call(codegen, receiver, call, writer)? {
        return Ok(());
    }
    if receiver.ty.is_some_and(|ty| {
        types::half_bits_field(normalize_receiver_type(
            codegen.types.get(ty),
            codegen.types,
        ))
        .is_some()
    }) {
        return Err(types::unsupported_half_operation());
    }
    if super::union_dispatch::try_generate_union_method_call(codegen, receiver, call, writer)? {
        return Ok(());
    }
    if let [other] = call.args
        && crate::is_ordering_bound_call(codegen, receiver, call.method)
    {
        // D1.4: built-in witnesses have no methods; `rt.OrderOrder` calls a
        // genus's own `Compare` or the built-in compare.
        writer.write(&codegen.rt_helper(&ORDER_ORDER)?);
        writer.write("(");
        generate_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &other.expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    // A Go slice, map or `*big.Int` has no methods: an intrinsic over an `inf`
    // carrier that no route above translated would emit a call Go rejects, so
    // it names the unsupported construct instead.
    if receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Set(_)
                | Type::Map(_, _)
                | Type::Queue(_)
                | Type::Stack(_)
                | Type::SizedNumeric(Primitive::Int, _)
        ) && super::inf::mentions_inf(codegen, ty)
    }) {
        return Err(super::inf::not_yet(&format!(
            "the `{}` method",
            codegen.resolve_symbol(call.method)
        )));
    }
    if receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::RangedArray { .. }
        )
    }) {
        // A slice has no methods; do not let an unlowered operation (in
        // particular one that changes a checked length) reach the fallback.
        return Err(CodegenError::not_yet(
            format!(
                "ranged list method `{}` is not emitted for the Go target",
                codegen.resolve_symbol(call.method)
            ),
            vec![DiagnosticArg::new(
                "issue",
                "go_ranged_list_method_unsupported",
            )],
        ));
    }
    if method_intrinsic(codegen.resolve_symbol(call.method)) == Some(IntrinsicId::At)
        && call.args.len() == 1
        && !receiver.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Struct(_)
                    | Type::Interface(_)
                    | Type::Enum(_)
                    | Type::Union(_)
                    | Type::Param(_)
                    | Type::Applied(_, _)
            )
        })
    {
        // A Go slice, map or string has no methods: an `at` read no route above
        // translated would print a call Go rejects, so it names the construct.
        return Err(CodegenError::not_yet(
            "the `at` read on this receiver is not emitted by Go codegen".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_at_read_unsupported",
            )],
        ));
    }
    if receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Matrix(..)
        )
    }) {
        return Err(CodegenError::not_yet(
            format!(
                "matrix method `{}` is not emitted for the Go target",
                codegen.resolve_symbol(call.method)
            ),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_matrix_method_unsupported",
            )],
        ));
    }
    write_method_receiver(codegen, receiver, writer)?;
    writer.write(".");
    let resolved_method = codegen.resolve_symbol(call.method);
    let tensor_intrinsic = receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Tensor(_, _)
        )
    });
    let policy = call.type_args.iter().find_map(|ty| {
        if let Type::Param(name) = codegen.types.get(*ty) {
            radix_types::parse_explicit_policy(codegen.resolve_symbol(*name))
        } else {
            None
        }
    });
    if tensor_intrinsic {
        let intrinsic = method_intrinsic(resolved_method);
        let valid = match intrinsic {
            Some(IntrinsicId::Softmax) => matches!(policy, None | Some("full" | "causal")),
            Some(IntrinsicId::Rope) => matches!(policy, None | Some("interleaved" | "half")),
            _ => true,
        };
        if !valid {
            return Err(CodegenError::not_yet(
                "Go tensor policy forwarding is not supported".to_owned(),
                vec![DiagnosticArg::new("issue", "go_tensor_policy_unsupported")],
            ));
        }
    }
    // A runtime elementwise carrier exports its copy-out form in the perfect
    // passive (G-02, need a326d86b); a user genus keeps its own Latin
    // capitalized name.
    let is_elementwise_carrier = receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Vector(_, _) | Type::Tensor(_, _) | Type::Matrix(_, _) | Type::Sparse(_, _)
        )
    });
    // A Go slice, map, string, or number has no methods. Printing the
    // catalog's Latin name (`Conglutina`) is not a lowering.
    let user_receiver = receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Struct(_)
                | Type::Interface(_)
                | Type::Enum(_)
                | Type::Union(_)
                | Type::Param(_)
                | Type::Applied(_, _)
        )
    });
    // The generic carrier path must only call methods actually exported by
    // that carrier. Otherwise a canonical intrinsic silently becomes a Go
    // selector for a nonexistent runtime method.
    if let Some(id) = method_intrinsic(resolved_method)
        && !user_receiver
    {
        let supported = receiver.ty.is_some_and(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Tensor(_, _) => matches!(
                    id,
                    IntrinsicId::Get
                        | IntrinsicId::Eq
                        | IntrinsicId::Neq
                        | IntrinsicId::Materialize
                        | IntrinsicId::Added
                        | IntrinsicId::Atan2
                        | IntrinsicId::Create
                        | IntrinsicId::CrossEntropy
                        | IntrinsicId::Divided
                        | IntrinsicId::Divide
                        | IntrinsicId::Expanded
                        | IntrinsicId::Reshape
                        | IntrinsicId::Gather
                        | IntrinsicId::Gelu
                        | IntrinsicId::Hypot
                        | IntrinsicId::LayerNorm
                        | IntrinsicId::Length
                        | IntrinsicId::Shape
                        | IntrinsicId::Matmul
                        | IntrinsicId::Mean
                        | IntrinsicId::ModuloAssign
                        | IntrinsicId::Multiplied
                        | IntrinsicId::Multiply
                        | IntrinsicId::Flatten
                        | IntrinsicId::Rank
                        | IntrinsicId::Relu
                        | IntrinsicId::Fill
                        | IntrinsicId::RmsNorm
                        | IntrinsicId::Rope
                        | IntrinsicId::Shift
                        | IntrinsicId::Slice
                        | IntrinsicId::Sigmoid
                        | IntrinsicId::Silu
                        | IntrinsicId::Softmax
                        | IntrinsicId::Build
                        | IntrinsicId::Subtracted
                        | IntrinsicId::Subtract
                        | IntrinsicId::Sum
                        | IntrinsicId::Transpose
                ),
                Type::Vector(_, _) => matches!(
                    id,
                    IntrinsicId::Added
                        | IntrinsicId::Eq
                        | IntrinsicId::Neq
                        | IntrinsicId::Dot4
                        | IntrinsicId::Divided
                        | IntrinsicId::Divide
                        | IntrinsicId::Length
                        | IntrinsicId::ModuloAssign
                        | IntrinsicId::Multiplied
                        | IntrinsicId::Multiply
                        | IntrinsicId::Norm
                        | IntrinsicId::Dot
                        | IntrinsicId::Subtracted
                        | IntrinsicId::Subtract
                        | IntrinsicId::Cross
                ),
                Type::Sparse(_, _) => matches!(
                    id,
                    IntrinsicId::Get
                        | IntrinsicId::Densify
                        | IntrinsicId::Length
                        | IntrinsicId::Shape
                        | IntrinsicId::CountNonzero
                        | IntrinsicId::Rank
                ),
                _ => false,
            }
        });
        if !supported {
            return Err(CodegenError::not_yet(
                format!("Go has no lowering for intrinsic `{resolved_method}`"),
                vec![DiagnosticArg::new("issue", "go_intrinsic_unlowered")],
            ));
        }
    }
    let method_name = if tensor_intrinsic
        && method_intrinsic(resolved_method) == Some(IntrinsicId::Softmax)
        && policy == Some("causal")
    {
        "SoftmaxCausal".to_owned()
    } else if is_elementwise_carrier {
        go_carrier_method_name(resolved_method)
    } else {
        capitalize(resolved_method)
    };
    writer.write(&method_name);
    if crate::stmt::is_failable_tensor_method_call(codegen, receiver, call.method) {
        // The failable tensor method form: `(T, error)` / `error` carrier.
        writer.write("Checked");
    }
    if matches!(receiver.kind, HirExpressionKind::Path(_)) && receiver.ty.is_none() {
        // `module.function<T>(..)`: a Go generic function takes its explicit
        // instantiation after the name (the type parameter may appear only in
        // the result, where Go cannot infer it).
        write_explicit_type_args(codegen, call.type_args, writer)?;
    }
    writer.write("(");
    // An imported `module.member` call carries the provider's own leading size
    // facts; its explicit size arguments fill the provider's leading slots
    // exactly as a same-module call does. Without carried facts the call keeps
    // the conservative decline.
    let imported_sizes = if let HirExpressionKind::Path(module) = &receiver.kind {
        codegen.imported_runtime_size_params(*module, call.method)
    } else {
        None
    };
    if let HirExpressionKind::Path(module) = &receiver.kind
        && codegen
            .imported_function_sig(*module, call.method)
            .is_some()
        && imported_sizes.is_none()
        && has_explicit_size_args(codegen, call.type_args)
    {
        return Err(imported_size_refusal());
    }
    let wrote_leading = match imported_sizes {
        Some(sizes) => write_leading_size_values(
            codegen,
            call.type_args,
            sizes
                .iter()
                .map(|(index, name, whole)| (*index, name.as_str(), *whole)),
            writer,
        )?,
        None => false,
    };
    let genus = receiver.ty.and_then(|ty| {
        match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
            Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
            _ => None,
        }
    });
    if let Some(params) = genus.and_then(|def_id| codegen.genus_method_params(def_id, call.method))
    {
        if wrote_leading && !params.is_empty() {
            writer.write(", ");
        }
        generate_direct_call_args_with_optional_params(codegen, params, call.args, None, writer)?;
    } else if let HirExpressionKind::Path(module) = &receiver.kind
        && let Some(sig) = codegen.imported_function_sig(*module, call.method)
    {
        if wrote_leading && !call.args.is_empty() {
            writer.write(", ");
        }
        // A namespace call `module.member` carries no genus-method row; its
        // canonical signature supplies the optional and `mut` slots, exactly
        // as a same-module direct call honors them.
        generate_indirect_call_args(codegen, &sig.params, call.args, writer)?;
    } else if tensor_intrinsic && method_intrinsic(resolved_method) == Some(IntrinsicId::Rope) {
        if let [position, table] = call.args {
            writer.write("int(");
            generate_expr(codegen, &position.expr, writer)?;
            writer.write("), ");
            let size = call
                .type_args
                .iter()
                .find(|ty| is_size_marker(codegen, **ty));
            writer.write(&call_size_value(codegen, size, "dim", false)?);
            writer.write(", ");
            generate_expr(codegen, &table.expr, writer)?;
            writer.write(if policy == Some("half") {
                ", true"
            } else {
                ", false"
            });
        }
    } else if tensor_intrinsic
        && matches!(
            method_intrinsic(resolved_method),
            Some(IntrinsicId::LayerNorm | IntrinsicId::RmsNorm)
        )
        && !call.args.is_empty()
    {
        writer.write("int(");
        generate_expr(codegen, &call.args[0].expr, writer)?;
        writer.write(")");
        if call.args.len() > 1 {
            writer.write(", ");
            generate_call_args(codegen, &call.args[1..], writer)?;
        }
    } else {
        if wrote_leading && !call.args.is_empty() {
            writer.write(", ");
        }
        generate_call_args(codegen, call.args, writer)?;
    }
    writer.write(")");
    Ok(())
}

fn try_generate_matrix_access_method(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(receiver_ty) = receiver.ty else {
        return Ok(false);
    };
    let Type::Matrix(element, _) =
        normalize_receiver_type(codegen.types.get(receiver_ty), codegen.types)
    else {
        return Ok(false);
    };
    let method = method_intrinsic(method);
    let supported = matches!(
        (method, args.len()),
        (Some(IntrinsicId::At | IntrinsicId::Get), 1)
            | (Some(IntrinsicId::Put | IntrinsicId::Set), 2)
    );
    if !supported {
        return Ok(false);
    }
    let element_go = types::type_to_go(codegen, *element)?;
    let coordinates = &args[0].expr;
    let HirExpressionKind::Array(axes) = &coordinates.kind else {
        return Err(matrix_call_index_error());
    };
    if axes.len() != 2
        || axes
            .iter()
            .any(|axis| !matches!(axis, radix_hir::HirArrayElement::Expr(_)))
    {
        return Err(matrix_call_index_error());
    }

    match method {
        Some(IntrinsicId::At) => {
            writer.write("func() (");
            writer.write(&element_go);
            writer.write(", error) { var zero ");
            writer.write(&element_go);
            writer.write("; src := ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; indices := ");
            super::access::emit_tensor_index_list(codegen, coordinates, axes, writer)?;
            writer.write("; if len(indices) != 2 || indices[0] < 0 || indices[0] >= src.Rows || indices[1] < 0 || indices[1] >= src.Cols { return zero, errors.New(\"tensor get invalid index\") }; return src.Data[indices[0]*src.Cols+indices[1]], nil }()");
        }
        Some(IntrinsicId::Get) => {
            writer.write("func() *");
            writer.write(&element_go);
            writer.write(" { src := ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; indices := ");
            super::access::emit_tensor_index_list(codegen, coordinates, axes, writer)?;
            writer.write("; if len(indices) != 2 || indices[0] < 0 || indices[0] >= src.Rows || indices[1] < 0 || indices[1] >= src.Cols { return nil }; value := src.Data[indices[0]*src.Cols+indices[1]]; return &value }()");
        }
        Some(IntrinsicId::Set) => {
            writer.write("func() error { src := ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; indices := ");
            super::access::emit_tensor_index_list(codegen, coordinates, axes, writer)?;
            writer.write("; value := ");
            generate_expr_for_go_type(codegen, &args[1].expr, *element, writer)?;
            writer.write("; if len(indices) != 2 || indices[0] < 0 || indices[0] >= src.Rows || indices[1] < 0 || indices[1] >= src.Cols { return errors.New(\"tensor set invalid index\") }; src.WriteAt(indices, value); return nil }()");
        }
        Some(IntrinsicId::Put) => {
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(").WriteAt(");
            super::access::emit_tensor_index_list(codegen, coordinates, axes, writer)?;
            writer.write(", ");
            generate_expr_for_go_type(codegen, &args[1].expr, *element, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn matrix_call_index_error() -> CodegenError {
    CodegenError::not_yet(
        "Go matrix method requires two scalar coordinates".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_matrix_index_unsupported",
        )],
    )
}

/// The report text of a failed `at` read; it is the text the MIR lowering
/// reports (`diagnostic_at_out_of_range` in `radix-module`), so a handler sees
/// the same failure on the runner and on Go (need 65f5bb07).
const AT_OUT_OF_RANGE: &str = "at: index out of range or key missing";

/// The fault identity of a failed `list` window (`sectio`, need 7797c432):
/// the payload is data (requested bounds, list length), never prose.
const SLICE_OUT_OF_RANGE: &str = "slice_out_of_range";

/// The fault identity of a failed `list` trim (`prima`, need 7797c432): the
/// payload is data (requested count, list length), never prose.
const TAKE_OUT_OF_RANGE: &str = "take_out_of_range";

/// The fault identity of a failed `take_last` / `drop` count (2026-11-25
/// ruling): the payload is the requested count and list length, never prose.
const TAKE_LAST_OUT_OF_RANGE: &str = "take_last_out_of_range";
const DROP_OUT_OF_RANGE: &str = "drop_out_of_range";

/// Whether `expr` is a function value: a closure literal or a binding of
/// function type.
fn is_function_typed(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Func(_)
        )
    })
}

/// Canonical identity of a method name: the catalog's `IntrinsicId` for a name
/// the registry spells, `None` for a name it does not own. The English aliases
/// `shift` and `filter` are not catalog keys, so the sites that must also accept
/// one keep their own literal compare and say why.
pub(crate) fn method_intrinsic(method: &str) -> Option<IntrinsicId> {
    if method == "__faber_glyph_power:direct" {
        return Some(IntrinsicId::Power);
    }
    IntrinsicId::from_canonical_key(method)
}

fn is_text_type(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
    )
}

/// Methods the Go backend lowers only as assignment-form statements on a
/// binding place (`xs = append(xs, ..)`, `n += ..`, in-place sort/reverse,
/// map store), so they have no expression form over a computed receiver.
pub(crate) fn is_statement_form_mutator(method: &str) -> bool {
    matches!(
        method_intrinsic(method),
        Some(
            IntrinsicId::Append
                | IntrinsicId::Extend
                | IntrinsicId::Add
                | IntrinsicId::Put
                | IntrinsicId::Subtract
                | IntrinsicId::Multiply
                | IntrinsicId::Divide
                | IntrinsicId::ModuloAssign
                | IntrinsicId::BitAndAssign
                | IntrinsicId::BitOrAssign
                | IntrinsicId::Flip
                | IntrinsicId::ShiftLeft
                | IntrinsicId::ShiftRight
                | IntrinsicId::Negate
                | IntrinsicId::Complement
                | IntrinsicId::Reverse
                | IntrinsicId::Sort
        )
    )
}

pub(crate) fn write_method_receiver(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Path(def_id) = receiver.kind
        && codegen.is_struct_def(def_id)
    {
        // Inside generated methods, a Faber struct path denotes the active
        // receiver value.
        writer.write("self");
        return Ok(());
    }

    // A genus receiver is already a `*T`, so it is emitted directly.
    generate_narrowed_use_expr(codegen, receiver, writer)
}

pub(super) fn receiver_is_addressable(receiver: &HirExpression) -> bool {
    matches!(
        receiver.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(_, _)
            | HirExpressionKind::Index(_, _)
            | HirExpressionKind::Deref(_)
            | HirExpressionKind::NonNull(_, _)
    )
}

/// Fold a whole tensor's numeric lanes, the scalar `TensorMax` / `TensorMin` route.
fn try_generate_tensor_extremum(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    result_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(result_ty) = result_ty else {
        return Ok(false);
    };
    let Some(receiver_ty) = receiver.ty else {
        return Ok(false);
    };
    let Type::Tensor(element_ty, _) =
        normalize_receiver_type(codegen.types.get(receiver_ty), codegen.types)
    else {
        return Ok(false);
    };
    let (result_element, optional) = match codegen.types.get(result_ty) {
        Type::Option(inner) => (*inner, true),
        _ => (result_ty, false),
    };
    let numeric = |ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    };
    if !numeric(*element_ty) || !numeric(result_element) {
        return Err(CodegenError::not_yet(
            "Go whole-tensor extrema require numeric elements".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "go_tensor_extremum_type_unsupported",
            )],
        ));
    }
    let go_result = types::type_to_go(codegen, result_ty)?;
    let maximum = method_intrinsic(method_name) == Some(IntrinsicId::Max);
    let operation = if maximum { "max" } else { "min" };
    let floating = matches!(
        normalize_receiver_type(codegen.types.get(*element_ty), codegen.types),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    );
    writer.write("func() ");
    writer.write(&go_result);
    writer.write(" { src := ");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write("; data := src.Planata(); ");
    if optional {
        writer.write("if len(data) == 0 { return nil }; ");
    }
    writer.write("best := data[0]; for _, value := range data[1:] { ");
    if floating {
        writer.write(&format!(
            "if best != best {{ if value == value {{ best = value }} }} else if value == value {{ best = {operation}(best, value) }} "
        ));
    } else {
        writer.write(&format!("best = {operation}(best, value) "));
    }
    writer.write("}; return ");
    if optional {
        writer.write("&best");
    } else if result_element == *element_ty {
        writer.write("best");
    } else {
        writer.write(&types::type_to_go(codegen, result_element)?);
        writer.write("(best)");
    }
    writer.write(" }()");
    Ok(true)
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::match_same_arms)]
pub(super) fn try_generate_translated_method_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    call: &MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // These translations are stdlib/runtime contracts, not general method
    // dispatch. Keep them guarded by receiver kind and arity so unknown methods
    // still lower through the normal Go receiver path.
    let method_name = codegen.resolve_symbol(call.method);
    let id = method_intrinsic(method_name);
    if try_generate_sermo_view_call(codegen, receiver, method_name, call, writer)? {
        return Ok(true);
    }
    let MethodCall { args, .. } = call;
    if let [peer] = args
        && super::ops::try_generate_shaped_equality_mask(
            codegen,
            receiver,
            &peer.expr,
            method_name,
            call.result_ty,
            writer,
        )?
    {
        return Ok(true);
    }
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
    if matches!(id, Some(IntrinsicId::Max | IntrinsicId::Min))
        && args.is_empty()
        && matches!(receiver_type, Some(Type::Tensor(..)))
        && try_generate_tensor_extremum(codegen, receiver, method_name, call.result_ty, writer)?
    {
        return Ok(true);
    }
    let declared_receiver_type = receiver
        .ty
        .map(|ty| super::declared_receiver_type(codegen.types.get(ty), codegen.types));
    if id == Some(IntrinsicId::Gather) && matches!(receiver_type, Some(Type::Tensor(..))) {
        let refusal = || {
            CodegenError::not_yet(
                "Go tensor gather requires a rank-2 table and rank-1 u32 ids".to_owned(),
                vec![
                    radix_diagnostics::DiagnosticArg::new("issue", "go_tensor_gather_unsupported"),
                    radix_diagnostics::DiagnosticArg::new("row", "gather"),
                ],
            )
        };
        let [ids] = args else {
            return Err(refusal());
        };
        let Some(Type::Tensor(_, table_shape)) = receiver_type else {
            return Err(refusal());
        };
        if !matches!(
            codegen.types.get_index(*table_shape),
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 2
        ) {
            return Err(refusal());
        }
        let Some(ids_ty) = ids.expr.ty else {
            return Err(refusal());
        };
        let Type::Tensor(ids_element, ids_shape) =
            normalize_receiver_type(codegen.types.get(ids_ty), codegen.types)
        else {
            return Err(refusal());
        };
        if !matches!(
            codegen.types.get_index(*ids_shape),
            radix_types::IndexExpr::Tuple(dims) if dims.len() == 1
        ) || !matches!(
            normalize_receiver_type(codegen.types.get(*ids_element), codegen.types),
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U32)
        ) {
            return Err(refusal());
        }
        writer.write("(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(").Gather(");
        generate_expr(codegen, &ids.expr, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if super::ops::try_generate_matrix_method(
        codegen,
        receiver,
        method_name,
        args,
        call.result_ty,
        writer,
    )? {
        return Ok(true);
    }
    if try_generate_matrix_access_method(codegen, receiver, method_name, args, writer)? {
        return Ok(true);
    }
    // WHY: `shift` is the English alias HIR may still carry for the catalog's
    // `disloco`; both lower to the same tensor shift helper.
    if (id == Some(IntrinsicId::Shift) || method_name == "shift")
        && args.len() == 1
        && let Some(Type::Tensor(elem, _)) = receiver_type
    {
        let helper = if is_pointer_option_carrier(codegen, *elem) {
            &TENSOR_DISLOCO_PTR
        } else {
            &TENSOR_DISLOCO
        };
        writer.write(&codegen.rt_helper(helper)?);
        writer.write("(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if id == Some(IntrinsicId::Edge)
        && args.is_empty()
        && let Some(Type::Tensor(elem, _)) = receiver_type
    {
        let [policy_ty] = call.type_args else {
            return Err(CodegenError {
                message: "tensor edge resolution requires exactly one policy type argument"
                    .to_owned(),
                args: Vec::new(),
            });
        };
        let policy_expr = match normalize_receiver_type(
            codegen.types.get(*policy_ty),
            codegen.types,
        ) {
            Type::TensorEdgePolicy(policy) => {
                let helper = match policy {
                    radix_types::BuiltinTensorEdgePolicy::Clamp => &TENSOR_EDGE_CLAMP,
                    radix_types::BuiltinTensorEdgePolicy::Reflect => &TENSOR_EDGE_REFLECT,
                    radix_types::BuiltinTensorEdgePolicy::Wrap => &TENSOR_EDGE_WRAP,
                };
                format!("{}{{}}", codegen.rt_helper(helper)?)
            }
            Type::Param(_) => {
                let go_param = types::type_to_go(codegen, *policy_ty)?;
                format!("*new({go_param})")
            }
            Type::Struct(_) | Type::Applied(_, _) => {
                let go_ty = types::type_to_go(codegen, *policy_ty)?;
                if let Some(base) = go_ty.strip_prefix('*') {
                    format!("&{base}{{}}")
                } else {
                    format!("{go_ty}{{}}")
                }
            }
            _ => {
                return Err(CodegenError {
                        message: "tensor edge resolution policy type must be a built-in marker, type parameter, or nominal class".to_owned(),
                        args: Vec::new(),
                    });
            }
        };
        let inner_elem = match normalize_receiver_type(codegen.types.get(*elem), codegen.types) {
            Type::Option(inner) => *inner,
            _ => *elem,
        };
        let helper = if is_pointer_option_carrier(codegen, inner_elem) {
            &TENSOR_LIMES_PTR
        } else {
            &TENSOR_LIMES
        };
        writer.write(&codegen.rt_helper(helper)?);
        writer.write("(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        writer.write(&policy_expr);
        writer.write(")");
        return Ok(true);
    }
    if id == Some(IntrinsicId::View)
        && args.is_empty()
        && matches!(receiver_type, Some(Type::Tensor(..)))
        && let [target_ty] = call.type_args
        && let Type::Tensor(_, target_shape) =
            normalize_receiver_type(codegen.types.get(*target_ty), codegen.types)
    {
        // `t.formata<T[shape]>()`: the target shape is the type argument's
        // static shape; the element count was checked at compile time.
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(".Forma(");
        super::generate_shape_literal(*target_shape, codegen, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if let Some(function) = radix_codegen_shared::unsupported::lifted_tensor_math(
        codegen.types,
        receiver.ty,
        method_name,
    ) && args.is_empty()
        && let Some(Type::Tensor(element, _)) = receiver_type
    {
        // WHY: the lifted math functions are one scalar `math.*` call per
        // element, keeping the shape. Integer `absolutum` returns its unsigned
        // twin, as the scalar range rule types it.
        generate_lifted_tensor_math(
            codegen,
            receiver,
            *element,
            call.result_ty,
            function,
            writer,
        )?;
        return Ok(true);
    }
    if id == Some(IntrinsicId::Sigmoid)
        && args.is_empty()
        && let Some(Type::Tensor(element, _)) = receiver_type
    {
        // WHY: the runtime carrier's `Sigmoid` is the tanh composition the Rust
        // emitter and the runner expand. An element with no Go float carrier is
        // refused here instead of panicking inside the runtime.
        require_tensor_float_element(codegen, *element, "sigmoid")?;
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(".Sigmoid()");
        return Ok(true);
    }
    if matches!(id, Some(IntrinsicId::Hypot | IntrinsicId::Atan2))
        && let [peer] = args
        && let Some(Type::Tensor(element, _)) = receiver_type
    {
        // WHY: the runtime carrier spells the two-operand lift as one
        // `math.Hypot`/`math.Atan2` per element, the receiver as `y` and the
        // argument as `x`; typechecking already holds both to one shape.
        let name = if id == Some(IntrinsicId::Hypot) {
            "hypot"
        } else {
            "atan2"
        };
        require_tensor_float_element(codegen, *element, name)?;
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(if id == Some(IntrinsicId::Hypot) {
            ".Hypot("
        } else {
            ".Atan2("
        });
        generate_narrowed_use_expr(codegen, &peer.expr, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if matches!(id, Some(IntrinsicId::Fma | IntrinsicId::Ldexp))
        && matches!(
            receiver_type,
            Some(Type::Tensor(..) | Type::Vector(..) | Type::Matrix(..))
        )
    {
        let (msg, issue) = if id == Some(IntrinsicId::Fma) {
            (
                "Go shaped `fma` is not supported",
                "go_shaped_fma_unsupported",
            )
        } else {
            (
                "Go shaped `ldexp` is not supported",
                "go_shaped_ldexp_unsupported",
            )
        };
        return Err(CodegenError::not_yet(
            msg,
            vec![radix_diagnostics::DiagnosticArg::new("issue", issue)],
        ));
    }
    if id == Some(IntrinsicId::Fma)
        && let [b, c] = args
        && matches!(
            receiver_type,
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
                    | Type::SymbolicFloat { .. }
            )
        )
    {
        if float_activation_narrows(receiver_type) != Some(false) {
            return Err(CodegenError::not_yet(
                "Go target has no guaranteed single-rounded `fma` for this float width",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_scalar_fma_width_unsupported",
                )],
            ));
        }
        let Some(receiver_ty) = receiver.ty else {
            return Err(CodegenError {
                message: "Go `fma` receiver is missing its type".to_owned(),
                args: Vec::new(),
            });
        };
        // WHY: `math.FMA(a, b, c)` is IEEE 754 single-rounded `a * b + c` on
        // `float64`; Go stdlib has no single-rounded `float32` FMA, so narrow
        // widths fail closed above instead of double-rounding through `float64`.
        writer.write("math.FMA(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr_for_go_type(codegen, &b.expr, receiver_ty, writer)?;
        writer.write(", ");
        generate_expr_for_go_type(codegen, &c.expr, receiver_ty, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if id == Some(IntrinsicId::Ldexp)
        && let [exp] = args
        && matches!(
            receiver_type,
            Some(
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, _)
                    | Type::PolicyFloat(_, _)
                    | Type::RangedFloat { .. }
                    | Type::SymbolicFloat { .. }
            )
        )
    {
        let Some(narrow) = float_activation_narrows(receiver_type) else {
            return Err(CodegenError::not_yet(
                "Go scalar `ldexp` is not supported for this float width",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_scalar_ldexp_width_unsupported",
                )],
            ));
        };
        let unsigned_exp = go_ldexp_exponent_unsigned(codegen.types, exp.expr.ty)?;
        // WHY: `math.Ldexp` takes Go `int`; clamping wide signed/unsigned
        // exponents in `int64`/`uint64` before `int(...)` prevents wraparound
        // (e.g. `u64::MAX` becoming `-1`). For `f32`, clamping to `[-500, 500]`
        // keeps `float64(x) * 2^k` strictly inside normal `float64` exponents so
        // `math.Ldexp` is bit-exact and `float32(...)` performs the sole IEEE
        // 754 rounding.
        let (ret_ty, limit, open_ret, close_ret) = if narrow {
            ("float32", 500, "float32(math.Ldexp(__x, ", "))")
        } else {
            ("float64", 10000, "math.Ldexp(__x, ", ")")
        };
        writer.write(&format!("func() {ret_ty} {{ __x := float64("));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        if unsigned_exp {
            writer.write("); __k := uint64(");
            generate_narrowed_use_expr(codegen, &exp.expr, writer)?;
            writer.write(&format!(
                "); if __k > {limit} {{ return {open_ret}{limit}{close_ret} }}; return {open_ret}int(__k){close_ret} }}()"
            ));
        } else {
            writer.write("); __k := int64(");
            generate_narrowed_use_expr(codegen, &exp.expr, writer)?;
            writer.write(&format!(
                "); if __k > {limit} {{ __k = {limit} }} else if __k < -{limit} {{ __k = -{limit} }}; return {open_ret}int(__k){close_ret} }}()"
            ));
        }
        return Ok(true);
    }
    if matches!(id, Some(IntrinsicId::Gelu | IntrinsicId::Silu))
        && args.is_empty()
        && receiver.ty.is_some_and(|ty| {
            radix_intrinsics::lookup_method_for_type_id(ty, codegen.types, method_name, 0)
                .is_some_and(|entry| {
                    matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Float)
                })
        })
    {
        return Err(CodegenError::not_yet(
            "Go scalar activation is not supported yet",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_scalar_activation_unsupported",
            )],
        ));
    }
    if id == Some(IntrinsicId::Sigmoid)
        && args.is_empty()
        && receiver.ty.is_some_and(|ty| {
            radix_intrinsics::lookup_method_for_type_id(ty, codegen.types, method_name, 0)
                .is_some_and(|entry| {
                    matches!(entry.receiver, radix_intrinsics::IntrinsicReceiver::Float)
                })
        })
    {
        // WHY: the logistic activation is `0.5 * (1 + tanh(x / 2))`, which
        // saturates instead of overflowing an exponential. An `f32` receiver
        // takes the half product and the final product in `float32` with the
        // tanh in `float64`, as the Rust emitter and the runner do.
        let Some(narrow) = float_activation_narrows(receiver_type) else {
            return Err(CodegenError::not_yet(
                "Go scalar `sigmoid` is not supported for this float width",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_scalar_sigmoid_width_unsupported",
                )],
            ));
        };
        writer.write("(0.5 * (1 + ");
        if narrow {
            writer.write("float32(math.Tanh(float64((");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(") * 0.5)))))");
        } else {
            writer.write("math.Tanh((");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(") * 0.5)))");
        }
        return Ok(true);
    }
    if let Some(function) =
        radix_codegen_shared::unsupported::scalar_math(codegen.types, receiver.ty, method_name)
    {
        // WHY: `math.*` is IEEE (NaN on a domain miss, infinity on overflow);
        // an `f32` receiver computes in `float64` and rounds back, as the
        // runner stores the result.
        if function == radix_types::MirMathFunction::Rsqrt {
            // Go's `math` package has no reciprocal-root entry point.
            return Err(radix_codegen_shared::unsupported::scalar_math_function(
                function,
                radix_codegen_shared::unsupported::Target::HirGo,
            ));
        }
        let go_name = math_function_go_name(function);
        let Some(narrow) = float_receiver_narrows(receiver_type) else {
            return Err(radix_codegen_shared::unsupported::scalar_math_function(
                function,
                radix_codegen_shared::unsupported::Target::HirGo,
            ));
        };
        writer.write(if narrow { "float32(math." } else { "math." });
        writer.write(go_name);
        writer.write(if narrow { "(float64(" } else { "(" });
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(if narrow { ")))" } else { ")" });
        return Ok(true);
    }
    if (radix_codegen_shared::unsupported::scalar_atan2(codegen.types, receiver.ty, method_name)
        || radix_codegen_shared::unsupported::scalar_hypot(codegen.types, receiver.ty, method_name))
        && let [x] = args
        && let Some(receiver_ty) = receiver.ty
        && let Some(narrow) = float_receiver_narrows(receiver_type)
    {
        let name = if id == Some(IntrinsicId::Hypot) {
            "Hypot"
        } else {
            "Atan2"
        };
        // WHY: `math.Atan2`/`math.Hypot` are IEEE; an `f32` pair computes in
        // `float64` and rounds back, as the runner stores the result.
        let open = if narrow {
            format!("float32(math.{name}(float64(")
        } else {
            format!("math.{name}(")
        };
        writer.write(&open);
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(if narrow { "), float64(" } else { ", " });
        generate_expr_for_go_type(codegen, &x.expr, receiver_ty, writer)?;
        writer.write(if narrow { ")))" } else { ")" });
        return Ok(true);
    }
    if super::shape_hole_arg::try_generate_shape_hole_call(codegen, receiver, call, writer)? {
        return Ok(true);
    }
    if id == Some(IntrinsicId::Fill)
        && args.len() == 1
        && matches!(receiver_type, Some(Type::Tensor(..)))
    {
        // WHY: the Go runtime `Reple` mutates its receiver in place and
        // returns nothing, while the intrinsic's semantic result is a filled
        // tensor (SameAsReceiver). A value-position call (e.g. shape-generic
        // `fixum x ← t.reple(v)`) must fill a fresh deep copy and yield it —
        // mirroring the Rust emitter's clone-then-fill for TensorFill.
        let go_ty = expr_return_type(receiver, codegen)?;
        let temp = codegen.temp_name('t', receiver.id.0);
        writer.write("func() ");
        writer.write(&go_ty);
        writer.write(" { ");
        writer.write(&temp);
        writer.write(" := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(".Materialize(); ");
        writer.write(&temp);
        writer.write(".Reple(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("); return ");
        writer.write(&temp);
        writer.write(" }()");
        return Ok(true);
    }
    let is_lista = matches!(
        receiver_type,
        Some(Type::Array(_) | Type::BoundedArray { .. })
    );
    let is_bounded_lista = matches!(receiver_type, Some(Type::BoundedArray { .. }));
    let queue_stack_kind = match receiver_type {
        Some(Type::Queue(_) | Type::BoundedQueue { .. }) => Some("queue"),
        Some(Type::Stack(_) | Type::BoundedStack { .. }) => Some("stack"),
        _ => None,
    };
    let is_tabula = matches!(receiver_type, Some(Type::Map(_, _)));
    let is_copia = matches!(receiver_type, Some(Type::Set(_)));
    let (map_key_ty, map_value_ty) = match receiver_type {
        Some(Type::Map(key, value)) => (Some(*key), Some(*value)),
        _ => (None, None),
    };
    // A bounded text buffer is the plain Go string / byte slice, so it shares
    // the text and bytes method rows with its capacity erased.
    let is_textus = matches!(
        receiver_type,
        Some(
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    );
    let is_octeti = matches!(
        receiver_type,
        Some(Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. })
    );
    let is_numerus = matches!(receiver_type, Some(Type::Primitive(Primitive::Int)));
    let numeric_ty = match receiver_type {
        Some(Type::Primitive(Primitive::Int)) => Some(codegen.types.primitive(Primitive::Int)),
        Some(Type::Primitive(Primitive::Float)) => Some(codegen.types.primitive(Primitive::Float)),
        _ => None,
    };
    let list_elem_ty = match receiver_type {
        Some(
            Type::Array(elem_ty)
            | Type::BoundedArray {
                element: elem_ty, ..
            },
        ) => Some(*elem_ty),
        _ => None,
    };
    let declared_list_elem_ty = match declared_receiver_type {
        Some(
            Type::Array(elem_ty)
            | Type::BoundedArray {
                element: elem_ty, ..
            },
        ) => Some(*elem_ty),
        _ => None,
    };
    let set_elem_ty = match receiver_type {
        Some(Type::Set(elem_ty)) => Some(*elem_ty),
        _ => None,
    };

    if id == Some(IntrinsicId::At)
        && args.len() == 1
        && crate::stmt::is_at_read_method(codegen, receiver)
    {
        // need 65f5bb07: the failable positional read `c.at(i)`: a Go
        // `(T, error)` carrier whose error is the runner's report text, so a
        // `fac`/`cape` handler, a `⊥` default or a `⇥` channel takes it.
        let (value_go_ty, key_ty) = match receiver_type {
            Some(
                Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. },
            ) => ("rune".to_owned(), None),
            Some(Type::Map(key, value)) => (types::type_to_go(codegen, *value)?, Some(*key)),
            _ => match list_elem_ty {
                Some(elem_ty) => (types::type_to_go(codegen, elem_ty)?, None),
                None => return Ok(false),
            },
        };
        writer.write("func() (");
        writer.write(&value_go_ty);
        writer.write(", error) { var zero ");
        writer.write(&value_go_ty);
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        if let Some(key_ty) = key_ty {
            writer.write("; v, ok := src[");
            super::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
            writer.write("]; if !ok { return zero, errors.New(\"");
            writer.write(AT_OUT_OF_RANGE);
            writer.write("\") }; return v, nil }()");
        } else {
            if is_textus {
                writer.write("; scalars := []rune(src); idx := int(");
            } else {
                writer.write("; idx := int(");
            }
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(if is_textus {
                "); if idx < 0 || idx >= len(scalars) { return zero, errors.New(\""
            } else {
                "); if idx < 0 || idx >= len(src) { return zero, errors.New(\""
            });
            writer.write(AT_OUT_OF_RANGE);
            writer.write(if is_textus {
                "\") }; return scalars[idx], nil }()"
            } else {
                "\") }; return src[idx], nil }()"
            });
        }
        return Ok(true);
    }

    if id == Some(IntrinsicId::Length)
        && args.is_empty()
        && (is_lista
            || matches!(receiver_type, Some(Type::RangedArray { .. }))
            || queue_stack_kind.is_some()
            || is_textus
            || is_octeti
            || is_tabula
            || is_copia)
    {
        // WHY: text length is the Unicode scalar count on every target; `len`
        // of a Go string is its UTF-8 byte count.
        writer.write(if is_textus { "len([]rune(" } else { "len(" });
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(if is_textus { "))" } else { ")" });
        return Ok(true);
    }

    if id == Some(IntrinsicId::IsEmpty) && args.is_empty() && (is_textus || is_octeti) {
        writer.write("len(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(") == 0");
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

    if is_tabula {
        match id {
            Some(IntrinsicId::Put) if args.len() == 2 => {
                let (Some(key_ty), Some(value_ty)) = (map_key_ty, map_value_ty) else {
                    return Ok(false);
                };
                writer.write("func() { ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                super::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
                writer.write("] = ");
                generate_expr_for_go_type(codegen, &args[1].expr, value_ty, writer)?;
                writer.write(" }()");
                return Ok(true);
            }
            Some(IntrinsicId::Get) if args.len() == 1 => {
                let Some(value_ty) = map_value_ty else {
                    return Ok(false);
                };
                generate_map_optional_lookup_expr(
                    codegen,
                    receiver,
                    &args[0].expr,
                    value_ty,
                    writer,
                )?;
                return Ok(true);
            }
            Some(IntrinsicId::Has) if args.len() == 1 => {
                let Some(key_ty) = map_key_ty else {
                    return Ok(false);
                };
                writer.write("func() bool { _, ok := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                super::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
                writer.write("]; return ok }()");
                return Ok(true);
            }
            Some(IntrinsicId::Delete) if args.len() == 1 => {
                let Some(key_ty) = map_key_ty else {
                    return Ok(false);
                };
                writer.write("func() bool { _, ok := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                super::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
                writer.write("]; delete(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                super::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
                writer.write("); return ok }()");
                return Ok(true);
            }
            Some(IntrinsicId::Keys | IntrinsicId::Values) if args.is_empty() => {
                let (Some(key_ty), Some(value_ty)) = (map_key_ty, map_value_ty) else {
                    return Ok(false);
                };
                // The list is the map's own keys or values in iteration order,
                // which the language leaves unspecified. A key the Go map holds
                // in another representation (an `inf` or a tuple) has no list
                // of its own to hand back.
                let key_go = types::type_to_go(codegen, key_ty)?;
                if key_go != types::map_key_type_to_go(codegen, key_ty)? {
                    return Err(CodegenError::not_yet(
                        "the keys of a map with this key type are not emitted by Go codegen"
                            .to_owned(),
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "go_map_keys_unsupported",
                        )],
                    ));
                }
                let (elem_go, bind) = if id == Some(IntrinsicId::Keys) {
                    (key_go, "k, _")
                } else {
                    (types::type_to_go(codegen, value_ty)?, "_, v")
                };
                let take = if id == Some(IntrinsicId::Keys) {
                    "k"
                } else {
                    "v"
                };
                writer.write(&format!("func() []{elem_go} {{ src := "));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(&format!(
                    "; out := make([]{elem_go}, 0, len(src)); for {bind} := range src {{ out = append(out, {take}) }}; return out }}()"
                ));
                return Ok(true);
            }
            Some(IntrinsicId::IsEmpty) if args.is_empty() => {
                writer.write("len(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(") == 0");
                return Ok(true);
            }
            _ => {}
        }
    }

    if is_copia {
        let Some(elem_ty) = set_elem_ty else {
            return Ok(false);
        };
        // An `inf` element is a Go map key by its canonical decimal string.
        let elem_go_ty = types::map_key_type_to_go(codegen, elem_ty)?;
        match id {
            Some(IntrinsicId::Add) if args.len() == 1 => {
                writer.write("func() { set := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; set[");
                super::generate_set_key_expr(codegen, &args[0].expr, elem_ty, writer)?;
                writer.write("] = struct{}{} }()");
                return Ok(true);
            }
            Some(IntrinsicId::Has) if args.len() == 1 => {
                writer.write("func() bool { _, ok := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("[");
                super::generate_set_key_expr(codegen, &args[0].expr, elem_ty, writer)?;
                writer.write("]; return ok }()");
                return Ok(true);
            }
            Some(IntrinsicId::Delete) if args.len() == 1 => {
                writer.write("func() bool { set := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; value := ");
                super::generate_set_key_expr(codegen, &args[0].expr, elem_ty, writer)?;
                writer.write("; _, ok := set[value]; delete(set, value); return ok }()");
                return Ok(true);
            }
            Some(IntrinsicId::IsEmpty) if args.is_empty() => {
                writer.write("len(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(") == 0");
                return Ok(true);
            }
            // The callback takes the element itself, so only an element that is
            // its own Go map key (not an `inf` or optional key wrapper) lowers.
            // WHY: `filter` is the English alias HIR may still carry for the
            // catalog's `filtrata`; both mean the same set filter.
            _ if (matches!(id, Some(IntrinsicId::Filter)) || method_name == "filter")
                && args.len() == 1
                && elem_go_ty == types::type_to_go(codegen, elem_ty)? =>
            {
                writer.write("func() map[");
                writer.write(&elem_go_ty);
                writer.write("]struct{} { pred := ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write("; src := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; out := make(map[");
                writer.write(&elem_go_ty);
                writer.write(
                    "]struct{}); for item := range src { if pred(item) { out[item] = struct{}{} } }; return out }()",
                );
                return Ok(true);
            }
            Some(IntrinsicId::Map)
                if args.len() == 1 && elem_go_ty == types::type_to_go(codegen, elem_ty)? =>
            {
                let closure_ret = args[0].expr.ty.and_then(|ty| {
                    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                        Type::Func(sig) => Some(sig.ret),
                        _ => None,
                    }
                });
                let out_elem_ty = match call
                    .result_ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
                {
                    Some(Type::Set(out_elem)) => Some(*out_elem),
                    _ => closure_ret,
                };
                let (Some(out_elem_ty), Some(closure_ret)) = (out_elem_ty, closure_ret) else {
                    return Ok(false);
                };
                let out_go_ty = types::map_key_type_to_go(codegen, out_elem_ty)?;
                if out_go_ty != types::type_to_go(codegen, out_elem_ty)? {
                    return Ok(false);
                }
                let closure_go_ty = types::type_to_go(codegen, closure_ret)?;
                writer.write("func() map[");
                writer.write(&out_go_ty);
                writer.write("]struct{} { mapper := ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write("; src := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; out := make(map[");
                writer.write(&out_go_ty);
                writer.write("]struct{}); for item := range src { out[");
                // The closure may return a narrower type than the result set's
                // element (a `u8` store into a `set<int>`); convert at the key.
                if closure_go_ty == out_go_ty {
                    writer.write("mapper(item)");
                } else {
                    writer.write(&out_go_ty);
                    writer.write("(mapper(item))");
                }
                writer.write("] = struct{}{} }; return out }()");
                return Ok(true);
            }
            Some(IntrinsicId::Union) if args.len() == 1 => {
                generate_set_binary_expr(
                    codegen,
                    receiver,
                    &args[0].expr,
                    &elem_go_ty,
                    writer,
                    SetBinaryOp::Union,
                )?;
                return Ok(true);
            }
            Some(IntrinsicId::Intersection) if args.len() == 1 => {
                generate_set_binary_expr(
                    codegen,
                    receiver,
                    &args[0].expr,
                    &elem_go_ty,
                    writer,
                    SetBinaryOp::Intersection,
                )?;
                return Ok(true);
            }
            Some(IntrinsicId::Difference) if args.len() == 1 => {
                generate_set_binary_expr(
                    codegen,
                    receiver,
                    &args[0].expr,
                    &elem_go_ty,
                    writer,
                    SetBinaryOp::Difference,
                )?;
                return Ok(true);
            }
            Some(IntrinsicId::DifferenceSymmetric) if args.len() == 1 => {
                generate_set_binary_expr(
                    codegen,
                    receiver,
                    &args[0].expr,
                    &elem_go_ty,
                    writer,
                    SetBinaryOp::SymmetricDifference,
                )?;
                return Ok(true);
            }
            Some(IntrinsicId::Subset) if args.len() == 1 => {
                generate_set_relation_expr(codegen, receiver, &args[0].expr, writer, true, true)?;
                return Ok(true);
            }
            Some(IntrinsicId::Subseteq) if args.len() == 1 => {
                generate_set_relation_expr(codegen, receiver, &args[0].expr, writer, true, false)?;
                return Ok(true);
            }
            Some(IntrinsicId::Supset) if args.len() == 1 => {
                generate_set_relation_expr(codegen, receiver, &args[0].expr, writer, false, true)?;
                return Ok(true);
            }
            Some(IntrinsicId::Supseteq) if args.len() == 1 => {
                generate_set_relation_expr(codegen, receiver, &args[0].expr, writer, false, false)?;
                return Ok(true);
            }
            _ => {}
        }
    }

    if id == Some(IntrinsicId::Get)
        && args.len() == 1
        && (is_lista || declared_list_elem_ty.is_some())
    {
        let Some(elem_ty) = list_elem_ty.or(declared_list_elem_ty) else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        // need cb2b9c47: an optional element is already a Go pointer, so the
        // read returns it as is (a present none and an absent index are both
        // nil, as the runner prints them) instead of a `**T`.
        // The dynamic value holds `none` as nil, so it is returned as is too.
        let elem_is_optional = optional_read_shape(codegen, elem_ty).0 == "func() "
            || matches!(
                normalize_receiver_type(codegen.types.get(elem_ty), codegen.types),
                Type::Primitive(Primitive::Value | Primitive::Unknown)
            );
        writer.write(if elem_is_optional {
            "func() "
        } else {
            "func() *"
        });
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; idx := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(if elem_is_optional {
            "); if idx < 0 || idx >= len(src) { return nil }; return src[idx] }()"
        } else {
            "); if idx < 0 || idx >= len(src) { return nil }; v := src[idx]; return &v }()"
        });
        return Ok(true);
    }

    if id == Some(IntrinsicId::Get) && args.len() == 1 && is_octeti {
        let elem_ty = codegen
            .types
            .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::U8)
            .ok_or_else(|| CodegenError {
                message: "Go list<b8>.accipe lowering requires interned u8 type".to_owned(),
                args: Vec::new(),
            })?;
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() *");
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; idx := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer
            .write("); if idx < 0 || idx >= len(src) { return nil }; v := src[idx]; return &v }()");
        return Ok(true);
    }

    if matches!(id, Some(IntrinsicId::Minimum | IntrinsicId::Maximum))
        && args.len() == 1
        && let Some(Type::SizedNumeric(family, width)) = receiver_type
        && let Some(recv_ty) = receiver.ty
        && try_generate_sized_extremum(
            codegen,
            receiver,
            recv_ty,
            (*family, *width),
            method_name,
            &args[0].expr,
            call.result_ty,
            writer,
        )?
    {
        return Ok(true);
    }

    if receiver_type.is_some_and(|ty| {
        matches!(ty, Type::Primitive(Primitive::Decimal))
            || matches!(ty, Type::SizedNumeric(Primitive::Int, width) if width.is_decimal())
    }) && super::decimal::try_generate_decimal_method(
        codegen,
        receiver,
        method_name,
        args,
        writer,
    )? {
        return Ok(true);
    }

    if matches!(
        declared_receiver_type,
        Some(Type::SizedNumeric(
            Primitive::Int,
            radix_types::NumericWidth::D64
        ))
    ) && args.is_empty()
        && let Some(canonical) = method_name.strip_prefix("__faber_glyph_round:")
    {
        let result_type = call
            .result_ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
        let want_d64 = matches!(
            result_type,
            Some(Type::SizedNumeric(
                Primitive::Int,
                radix_types::NumericWidth::D64
            ))
        );
        let ret_ty = if want_d64 { "int64" } else { "int" };
        let ret_expr = if want_d64 {
            "if q > 92233720368 || q < -92233720368 { panic(\"decimal overflow\") }; return q * s"
        } else {
            "return int(q)"
        };
        writer.write(&format!(
            "func(v int64) {ret_ty} {{ const s int64 = 100000000; "
        ));
        match method_intrinsic(canonical) {
            Some(IntrinsicId::Floor) => writer.write(&format!(
                "q := v / s; if v < 0 && v%s != 0 {{ q-- }}; {ret_expr}"
            )),
            Some(IntrinsicId::Ceiling) => writer.write(&format!(
                "q := v / s; if v > 0 && v%s != 0 {{ q++ }}; {ret_expr}"
            )),
            Some(IntrinsicId::Round) => writer.write(&format!(
                "q := v / s; r := v % s; ar := r; if ar < 0 {{ ar = -ar }}; if ar > s/2 || (ar == s/2 && q%2 != 0) {{ if r > 0 {{ q++ }} else {{ q-- }} }}; {ret_expr}"
            )),
            Some(IntrinsicId::Truncate) => writer.write(&format!("q := v / s; {ret_expr}")),
            _ => {
                return Err(CodegenError::not_yet(
                    format!("Go decimal rounding `{canonical}` has no lowering"),
                    vec![DiagnosticArg::new(
                        "issue",
                        "go_decimal_rounding_unsupported",
                    )],
                ));
            }
        }
        writer.write(" }(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(")");
        return Ok(true);
    }

    if is_numerus {
        match id {
            Some(IntrinsicId::Abs) if args.is_empty() => {
                writer.write("func() int { value := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; ");
                writer.write(&format!(
                    "if value == -int(^uint(0)>>1)-1 {{ {} }}; if value < 0 {{ return -value }}; return value }}()",
                    crate::trap_form::fail(codegen, "absolutum integer overflow")
                ));
                return Ok(true);
            }
            Some(IntrinsicId::Sign) if args.is_empty() => {
                writer.write("func() int { value := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer
                    .write("; if value > 0 { return 1 }; if value < 0 { return -1 }; return 0 }()");
                return Ok(true);
            }
            Some(IntrinsicId::Minimum) if args.len() == 1 => {
                writer.write("func() int { left := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; right := ");
                let Some(target_ty) = numeric_ty else {
                    return Ok(false);
                };
                generate_expr_for_go_type(codegen, &args[0].expr, target_ty, writer)?;
                writer.write("; if left < right { return left }; return right }()");
                return Ok(true);
            }
            Some(IntrinsicId::Maximum) if args.len() == 1 => {
                writer.write("func() int { left := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("; right := ");
                let Some(target_ty) = numeric_ty else {
                    return Ok(false);
                };
                generate_expr_for_go_type(codegen, &args[0].expr, target_ty, writer)?;
                writer.write("; if left > right { return left }; return right }()");
                return Ok(true);
            }
            _ => {}
        }
    }

    if let Some(narrow) = float_classification_receiver_narrows(receiver_type)
        && args.is_empty()
        && matches!(
            id,
            Some(IntrinsicId::Finite | IntrinsicId::Infinite | IntrinsicId::Nan)
        )
    {
        if let Some(ty) = receiver_type
            && let Some(field) = types::half_bits_field(ty)
        {
            // Magnitudes below infinity are finite; above infinity are NaN.
            // This reads only the bit carrier and does not convert or quiet NaNs.
            if let Some(ty) = receiver.ty {
                types::type_to_go(codegen, ty)?;
            }
            let infinity = if matches!(
                ty,
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F16)
            ) {
                "0x7c00"
            } else {
                "0x7f80"
            };
            let comparison = match id {
                Some(IntrinsicId::Finite) => "<",
                Some(IntrinsicId::Infinite) => "==",
                _ => ">",
            };
            writer.write("((");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(&format!(").{field} & 0x7fff {comparison} {infinity})"));
            return Ok(true);
        }
        let write_recv = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
            if narrow {
                writer.write("float64(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                Ok(())
            } else {
                generate_narrowed_use_expr(codegen, receiver, writer)
            }
        };
        match id {
            Some(IntrinsicId::Finite) => {
                writer
                    .write("func(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }(");
                write_recv(writer)?;
                writer.write(")");
            }
            Some(IntrinsicId::Infinite) => {
                writer.write("math.IsInf(");
                write_recv(writer)?;
                writer.write(", 0)");
            }
            Some(IntrinsicId::Nan) => {
                writer.write("math.IsNaN(");
                write_recv(writer)?;
                writer.write(")");
            }
            _ => {}
        }
        return Ok(true);
    }

    if let Some(narrow) = float_receiver_narrows(receiver_type) {
        // `math.*` computes in `float64`: an `f32` receiver widens for the call
        // and a float-valued result rounds back to `f32`.
        let (result_open, result_close) = if narrow { ("float32(", ")") } else { ("", "") };
        let write_arg =
            |writer: &mut CodeWriter, arg: &HirExpression| -> Result<(), CodegenError> {
                if narrow {
                    writer.write("float64(");
                    generate_expr(codegen, arg, writer)?;
                    writer.write(")");
                    Ok(())
                } else if let Some(target_ty) = numeric_ty {
                    generate_expr_for_go_type(codegen, arg, target_ty, writer)
                } else {
                    generate_expr(codegen, arg, writer)
                }
            };
        let write_recv = |writer: &mut CodeWriter| -> Result<(), CodegenError> {
            if narrow {
                writer.write("float64(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                Ok(())
            } else {
                generate_narrowed_use_expr(codegen, receiver, writer)
            }
        };
        match id {
            Some(IntrinsicId::Approx) if args.len() == 2 => {
                writer.write("math.Abs(float64(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(") - float64(");
                write_arg(writer, &args[0].expr)?;
                writer.write(")) <= math.Abs(float64(");
                write_arg(writer, &args[1].expr)?;
                writer.write("))");
                return Ok(true);
            }
            Some(IntrinsicId::Abs) if args.is_empty() => {
                writer.write(result_open);
                writer.write("math.Abs(");
                write_recv(writer)?;
                writer.write(")");
                writer.write(result_close);
                return Ok(true);
            }
            Some(IntrinsicId::Sign) if args.is_empty() => {
                let float = if narrow { "float32" } else { "float64" };
                writer.write(&format!("func() {float} {{ value := "));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer
                    .write("; if value > 0 { return 1 }; if value < 0 { return -1 }; return 0 }()");
                return Ok(true);
            }
            Some(IntrinsicId::Minimum | IntrinsicId::Maximum) if args.len() == 1 => {
                writer.write(result_open);
                writer.write(if id == Some(IntrinsicId::Minimum) {
                    "math.Min("
                } else {
                    "math.Max("
                });
                write_recv(writer)?;
                writer.write(", ");
                write_arg(writer, &args[0].expr)?;
                writer.write(")");
                writer.write(result_close);
                return Ok(true);
            }
            _ => {}
        }
        // The float rounding methods, glyph-prefixed or not.
        if args.is_empty()
            && let Some(math_fn) = float_rounding_math_fn(method_name)
        {
            if method_name.starts_with("__faber_glyph_round:") {
                let result_type = call
                    .result_ty
                    .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
                let is_float_result = matches!(
                    result_type,
                    Some(
                        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
                    )
                );
                if is_float_result {
                    let is_f32 = matches!(
                        result_type,
                        Some(Type::SizedNumeric(
                            Primitive::Float,
                            radix_types::NumericWidth::F32,
                        ))
                    );
                    if is_f32 {
                        writer.write("float32(");
                    }
                    writer.write(math_fn);
                    writer.write("float64(");
                    write_recv(writer)?;
                    writer.write("))");
                    if is_f32 {
                        writer.write(")");
                    }
                } else {
                    writer.write("func() int { v := ");
                    writer.write(math_fn);
                    writer.write("float64(");
                    write_recv(writer)?;
                    writer.write(")); if math.IsNaN(v) || math.IsInf(v, 0) || v < -9223372036854775808.0 || v >= 9223372036854775808.0 { ");
                    writer.write(&crate::trap_form::conversion_fail(
                        codegen,
                        radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
                    ));
                    writer.write(" }; return int(v) }()");
                }
            } else {
                writer.write("func() (int, error) { v := ");
                writer.write(math_fn);
                writer.write("float64(");
                write_recv(writer)?;
                writer.write(")); if math.IsNaN(v) || math.IsInf(v, 0) || v < -9223372036854775808.0 || v >= 9223372036854775808.0 { return 0, errors.New(");
                writer.write(&format!(
                    "{:?}",
                    radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
                ));
                writer.write(") }; return int(v), nil }()");
            }
            return Ok(true);
        }
    }

    // Modular words ride the sized Go carrier: `+ - * & | ^ << >>` wrap and a
    // shift count at or past the width yields 0, matching the operators.
    let is_modular_word = matches!(receiver_type, Some(Type::ModularWord(_)));
    if (numeric_ty.is_some() || is_modular_word)
        && generate_numeric_operator_method(codegen, receiver, method_name, args, writer)?
    {
        return Ok(true);
    }

    // RX-9: the Latin names `divide` and `muta` belong to `text` and to
    // `regex` alike, so the translations below key on the receiver type: a
    // regex receiver never reaches `strings.Split` / `strings.ReplaceAll`, and
    // the closure form of the regex `muta` is a runtime helper (a Go method
    // cannot take a `string` or a function in one parameter).
    if matches!(receiver_type, Some(Type::Primitive(Primitive::Regex)))
        && id == Some(IntrinsicId::Replace)
        && args.len() == 2
        && is_function_typed(codegen, &args[1].expr)
    {
        writer.write(&codegen.rt_helper(&REGEX_REPLACE_EACH)?);
        writer.write("(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[1].expr, writer)?;
        writer.write(")");
        return Ok(true);
    }

    if is_textus {
        match id {
            // WHY: the optional text read is the i-th Unicode scalar (`*rune`),
            // nil for a negative or too-large index (matching `char ∪ none`).
            Some(IntrinsicId::Get) if args.len() == 1 => {
                let g = hygiene::RUNES;
                writer.write(&format!("func() *rune {{ {g} := []rune("));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("); idx := int(");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(&format!(
                    "); if idx < 0 || idx >= len({g}) {{ return nil }}; v := {g}[idx]; return &v }}()"
                ));
                return Ok(true);
            }
            Some(IntrinsicId::Escape) if args.is_empty() => {
                writer.write(&codegen.rt_helper(&REGEX_ESCAPE)?);
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::Slice) if args.len() == 2 => {
                let runes = hygiene::RUNES;
                let lo = codegen.temp_name('s', SCOPE);
                let hi = codegen.temp_name('e', SCOPE);
                writer.write(&format!("func() (string, error) {{ {runes} := []rune("));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(&format!("); {lo} := int("));
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(&format!("); {hi} := int("));
                generate_expr(codegen, &args[1].expr, writer)?;
                writer.write(&format!(
                    "); if !(0 <= {lo} && {lo} <= {hi} && {hi} <= len({runes})) {{ return \"\", fmt.Errorf(\"{SLICE_OUT_OF_RANGE} %d %d %d\", {lo}, {hi}, len({runes})) }}; return string({runes}[{lo}:{hi}]), nil }}()"
                ));
                return Ok(true);
            }
            Some(IntrinsicId::Contains) if args.len() == 1 => {
                writer.write("strings.Contains(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::StartsWith) if args.len() == 1 => {
                writer.write("strings.HasPrefix(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::EndsWith) if args.len() == 1 => {
                writer.write("strings.HasSuffix(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::Uppercase) if args.is_empty() => {
                writer.write(&codegen.rt_helper(&TEXT_UPPER)?);
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::Lowercase) if args.is_empty() => {
                writer.write(&codegen.rt_helper(&TEXT_LOWER)?);
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::Trim) if args.is_empty() => {
                writer.write("strings.TrimSpace(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::Split) if args.len() == 1 => {
                writer.write(&codegen.rt_helper(&TEXT_SPLIT)?);
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            Some(IntrinsicId::TextBytes) if args.is_empty() => {
                return Err(CodegenError::not_yet(
                    "text byte views are not supported on the Go target yet",
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "text_bytes_view_target_unsupported_not_yet",
                    )],
                ));
            }
            Some(IntrinsicId::Replace) if args.len() == 2 => {
                writer.write("strings.ReplaceAll(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(", ");
                generate_expr(codegen, &args[1].expr, writer)?;
                writer.write(")");
                return Ok(true);
            }
            _ => {}
        }
    }

    if is_lista
        && let Some(kind) = catalog_predicate_fold(codegen, receiver, method_name, args.len())
    {
        // WHY: `all`/`any` stop at the first decisive element and evaluate
        // the predicate once per element, like the runner. The empty-list
        // identities fall out of the loop's trailing `return`.
        let (decisive, on_decisive, on_exhausted) = match kind {
            PredicateFold::All => ("!pred(value)", "false", "true"),
            PredicateFold::Any => ("pred(value)", "true", "false"),
            PredicateFold::Find => {
                // WHY: `find` is `any` that keeps the element: same order, same
                // early stop, one predicate call per element. The result is
                // the optional read shape `primus` uses (`nil` for no match).
                let Some(elem_ty) = list_elem_ty else {
                    return Ok(false);
                };
                let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
                let (head, ret) = optional_read_shape(codegen, elem_ty);
                writer.write(head);
                writer.write(&elem_go_ty);
                writer.write(" { pred := ");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write("; src := ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(&format!(
                    "; for _, v := range src {{ if pred(v) {{ {ret} }} }}; return nil }}()"
                ));
                return Ok(true);
            }
        };
        writer.write("func() bool { pred := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; for _, value := range src { if ");
        writer.write(decisive);
        writer.write(" { return ");
        writer.write(on_decisive);
        writer.write(" } }; return ");
        writer.write(on_exhausted);
        writer.write(" }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::First) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        let (head, ret) = optional_read_shape(codegen, elem_ty);
        writer.write(head);
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(&format!(
            "; if len(src) == 0 {{ return nil }}; v := src[0]; {ret} }}()"
        ));
        return Ok(true);
    }

    // LSR-W0 best-index twins: the first index wins a tie, an empty source is
    // `nihil`, and for floats NaN never wins while a number participates (an
    // all-NaN source keeps index 0).
    if matches!(id, Some(IntrinsicId::Argmax | IntrinsicId::Argmin))
        && args.is_empty()
        && is_lista
        && let Some(elem_ty) = list_elem_ty
        && !super::mentions_inf(codegen, elem_ty)
    {
        let ordering = if id == Some(IntrinsicId::Argmax) {
            ">"
        } else {
            "<"
        };
        let is_float = matches!(
            normalize_receiver_type(codegen.types.get(elem_ty), codegen.types),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        );
        writer.write("func() *int { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(
            "; if len(src) == 0 { return nil }; best := 0; for i := 1; i < len(src); i++ { if ",
        );
        if is_float {
            writer.write(&format!(
                "src[i] == src[i] && (src[best] != src[best] || src[i] {ordering} src[best])"
            ));
        } else {
            writer.write(&format!("src[i] {ordering} src[best]"));
        }
        writer.write(" { best = i } }; return &best }()");
        return Ok(true);
    }

    // `⊔` / `⊓` on a list or tensor lift every element to at least / cap it at
    // the scalar bound. Go's builtin `max`/`min` are the IEEE extrema (a NaN
    // operand propagates, `-0` orders below `+0`).
    if matches!(id, Some(IntrinsicId::Maximum | IntrinsicId::Minimum)) && args.len() == 1 {
        let builtin = if id == Some(IntrinsicId::Maximum) {
            "max"
        } else {
            "min"
        };
        if is_lista
            && let Some(elem_ty) = list_elem_ty
            && !super::mentions_inf(codegen, elem_ty)
        {
            let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
            writer.write("func() []");
            writer.write(&elem_go_ty);
            writer.write(" { src := ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; bound := ");
            generate_expr_for_go_type(codegen, &args[0].expr, elem_ty, writer)?;
            writer.write("; out := make([]");
            writer.write(&elem_go_ty);
            writer.write(&format!(
                ", len(src)); for i, x := range src {{ out[i] = {builtin}(x, bound) }}; return out }}()"
            ));
            return Ok(true);
        }
        // A shaped peer lifts to the carrier's lane-wise extremum (`Maxima` /
        // `Minima`), the exact ether widened to the result's element first.
        if super::ops::try_generate_shaped_extremum(
            codegen,
            receiver,
            &args[0].expr,
            method_name,
            call.result_ty,
            writer,
        )? {
            return Ok(true);
        }
        if let Some(Type::Tensor(elem_ty, _)) = receiver_type
            && !super::mentions_inf(codegen, *elem_ty)
        {
            let go_ty = expr_return_type(receiver, codegen)?;
            writer.write("func() ");
            writer.write(&go_ty);
            writer.write(" { src := ");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write("; bound := ");
            generate_expr_for_go_type(codegen, &args[0].expr, *elem_ty, writer)?;
            writer.write(&format!(
                "; data := src.Planata(); for i, x := range data {{ data[i] = {builtin}(x, bound) }}; return src.Strue(data, src.Magnitudines()) }}()"
            ));
            return Ok(true);
        }
    }

    if id == Some(IntrinsicId::Last) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        let (head, ret) = optional_read_shape(codegen, elem_ty);
        writer.write(head);
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(&format!(
            "; if len(src) == 0 {{ return nil }}; v := src[len(src)-1]; {ret} }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::IsEmpty) && args.is_empty() && is_lista {
        writer.write("len(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(") == 0");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Contains) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        writer.write("func() bool { needle := ");
        generate_expr_for_go_type(codegen, &args[0].expr, elem_ty, writer)?;
        writer.write("; for _, value := range ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        // `*big.Int` compares by pointer under `==`; an `inf` element compares
        // by value.
        let equal = if super::is_inf_key(codegen, elem_ty) {
            format!("{}(value, needle) == 0", codegen.rt_helper(&INF_CMP)?)
        } else {
            "value == needle".to_owned()
        };
        writer.write(&format!(
            " {{ if {equal} {{ return true }} }}; return false }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::Slice) && args.len() == 2 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        // need 7797c432: the window reports out-of-range bounds on the error
        // channel, the same carrier as the `at` read. The fault is data (bounds
        // and list length), never prose.
        writer.write("func() ([]");
        writer.write(&elem_go_ty);
        writer.write(", error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; lo := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("); hi := int(");
        generate_expr(codegen, &args[1].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= lo && lo <= hi && hi <= len(src)) {{ return nil, fmt.Errorf(\"{SLICE_OUT_OF_RANGE} %d %d %d\", lo, hi, len(src)) }}; return append([]"
        ));
        writer.write(&elem_go_ty);
        writer.write("{}, src[lo:hi]...), nil }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Take) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        // need 7797c432: the trim reports an out-of-range count on the error
        // channel; the fault carries the count and the list length as data.
        writer.write("func() ([]");
        writer.write(&elem_go_ty);
        writer.write(", error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{TAKE_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]"
        ));
        writer.write(&elem_go_ty);
        writer.write("{}, src[:n]...), nil }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::TakeLast) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() ([]");
        writer.write(&elem_go_ty);
        writer.write(", error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{TAKE_LAST_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]"
        ));
        writer.write(&elem_go_ty);
        writer.write("{}, src[len(src)-n:]...), nil }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Drop) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() ([]");
        writer.write(&elem_go_ty);
        writer.write(", error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{DROP_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]"
        ));
        writer.write(&elem_go_ty);
        writer.write("{}, src[n:]...), nil }()");
        return Ok(true);
    }

    // The byte list (`list<b8>`, the bytes view) is a list whose window and
    // trim fault with the same fault data the runner reports, so it shares the
    // `list` rows' carrier and fault text; Go's `byte` is the element (the same
    // carrier `[]uint8` spells).
    if id == Some(IntrinsicId::Slice) && args.len() == 2 && is_octeti {
        // need 7797c432: the window reports out-of-range bounds on the error
        // channel, the same carrier and fault data as the `list` window.
        writer.write("func() ([]byte, error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; lo := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("); hi := int(");
        generate_expr(codegen, &args[1].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= lo && lo <= hi && hi <= len(src)) {{ return nil, fmt.Errorf(\"{SLICE_OUT_OF_RANGE} %d %d %d\", lo, hi, len(src)) }}; return append([]byte{{}}, src[lo:hi]...), nil }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::Take) && args.len() == 1 && is_octeti {
        // need 7797c432: the trim reports an out-of-range count on the error
        // channel, the same carrier and fault data as the `list` trim.
        writer.write("func() ([]byte, error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{TAKE_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]byte{{}}, src[:n]...), nil }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::TakeLast) && args.len() == 1 && is_octeti {
        writer.write("func() ([]byte, error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{TAKE_LAST_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]byte{{}}, src[len(src)-n:]...), nil }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::Drop) && args.len() == 1 && is_octeti {
        writer.write("func() ([]byte, error) { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; n := int(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(&format!(
            "); if !(0 <= n && n <= len(src)) {{ return nil, fmt.Errorf(\"{DROP_OUT_OF_RANGE} %d %d\", n, len(src)) }}; return append([]byte{{}}, src[n:]...), nil }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::Added) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := append([]");
        writer.write(&elem_go_ty);
        writer.write("{}, src...); out = append(out, ");
        generate_expr_for_go_type(codegen, &args[0].expr, elem_ty, writer)?;
        writer.write("); return out }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Map) && args.len() == 1 && is_lista {
        let Some(out_ty) = args[0].expr.ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Func(sig) => Some(sig.ret),
                _ => None,
            }
        }) else {
            return Ok(false);
        };
        let out_go_ty = types::type_to_go(codegen, out_ty)?;
        writer.write("func() []");
        writer.write(&out_go_ty);
        writer.write(" { mapper := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := make([]");
        writer.write(&out_go_ty);
        writer.write(
            ", len(src)); for i, value := range src { out[i] = mapper(value) }; return out }()",
        );
        return Ok(true);
    }

    if id == Some(IntrinsicId::Reduce) && args.len() == 2 && is_lista {
        let Some(acc_ty) = args[1].expr.ty else {
            return Ok(false);
        };
        let acc_go_ty = types::type_to_go(codegen, acc_ty)?;
        writer.write("func() ");
        writer.write(&acc_go_ty);
        writer.write(" { reducer := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; acc := ");
        generate_expr_for_go_type(codegen, &args[1].expr, acc_ty, writer)?;
        writer.write("; for _, value := range ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(" { acc = reducer(acc, value) }; return acc }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Cumulate) && args.len() == 2 && is_lista {
        let Some(acc_ty) = args[1].expr.ty else {
            return Ok(false);
        };
        let acc_go_ty = types::type_to_go(codegen, acc_ty)?;
        writer.write("func() []");
        writer.write(&acc_go_ty);
        writer.write(" { step := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; acc := ");
        generate_expr_for_go_type(codegen, &args[1].expr, acc_ty, writer)?;
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := make([]");
        writer.write(&acc_go_ty);
        writer.write(
            ", 0, len(src)); for _, value := range src { acc = step(acc, value); out = append(out, acc) }; return out }()",
        );
        return Ok(true);
    }

    // WHY: `filter` is the English alias HIR may still carry for the
    // catalog's `filtrata`; both mean the same list filter.
    if (matches!(id, Some(IntrinsicId::Filter)) || method_name == "filter")
        && args.len() == 1
        && is_lista
    {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { pred := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := make([]");
        writer.write(&elem_go_ty);
        writer.write(
            ", 0, len(src)); for _, value := range src { if pred(value) { out = append(out, value) } }; return out }()",
        );
        return Ok(true);
    }

    if id == Some(IntrinsicId::Join) && args.len() == 1 && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        if !is_text_type(codegen, elem_ty) {
            return Ok(false);
        }
        writer.write("strings.Join(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(")");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sum) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() ");
        writer.write(&elem_go_ty);
        writer.write(" { var total ");
        writer.write(&elem_go_ty);
        writer.write("; for _, value := range ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(" { total += value }; return total }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Invert) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := append([]");
        writer.write(&elem_go_ty);
        writer.write("{}, src...); for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 { out[i], out[j] = out[j], out[i] }; return out }()");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sorted) && args.len() == 1 && is_lista {
        if !call.type_args.is_empty() {
            return Err(CodegenError::not_yet(
                "list sort direction policy is not supported on the Go target yet",
                Vec::new(),
            ));
        }
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { key := ");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write("; src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := append([]");
        writer.write(&elem_go_ty);
        let less = super::inf::less_than(
            codegen,
            super::inf::key_result_type(codegen, &args[0].expr),
            "key(out[i])",
            "key(out[j])",
        )?;
        writer.write(&format!(
            "{{}}, src...); sort.SliceStable(out, func(i, j int) bool {{ return {less} }}); return out }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sorted) && args.is_empty() && is_lista {
        if !call.type_args.is_empty() {
            return Err(CodegenError::not_yet(
                "list sort direction policy is not supported on the Go target yet",
                Vec::new(),
            ));
        }
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("func() []");
        writer.write(&elem_go_ty);
        writer.write(" { src := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; out := append([]");
        writer.write(&elem_go_ty);
        let less = super::inf::less_than(codegen, Some(elem_ty), "out[i]", "out[j]")?;
        writer.write(&format!(
            "{{}}, src...); sort.Slice(out, func(i, j int) bool {{ return {less} }}); return out }}()"
        ));
        return Ok(true);
    }

    if id == Some(IntrinsicId::RemoveLast) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let Some(name) = addressable_list_place(codegen, receiver)? else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        let name = &name;
        let (head, ret) = optional_read_shape(codegen, elem_ty);
        writer.write(head);
        writer.write(&elem_go_ty);
        writer.write(" { if len(");
        writer.write(name);
        writer.write(") == 0 { return nil }; ");
        if is_bounded_lista {
            let zero = types::zero_value_to_go(codegen, elem_ty)?;
            let index = codegen.temp_name('i', receiver.id.0);
            writer.write(&format!("{index} := len({name})-1; v := {name}[{index}]; {name}[{index}] = {zero}; {name} = {name}[:{index}]; {ret} }}()"));
        } else {
            writer.write("v := ");
            writer.write(name);
            writer.write("[len(");
            writer.write(name);
            writer.write(")-1]; ");
            writer.write(name);
            writer.write(" = ");
            writer.write(name);
            writer.write("[:len(");
            writer.write(name);
            writer.write(")-1]; ");
            writer.write(&format!("{ret} }}()"));
        }
        return Ok(true);
    }

    if id == Some(IntrinsicId::RemoveFirst) && args.is_empty() && is_lista {
        let Some(elem_ty) = list_elem_ty else {
            return Ok(false);
        };
        let Some(name) = addressable_list_place(codegen, receiver)? else {
            return Ok(false);
        };
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        let name = &name;
        let (head, ret) = optional_read_shape(codegen, elem_ty);
        writer.write(head);
        writer.write(&elem_go_ty);
        writer.write(" { if len(");
        writer.write(name);
        writer.write(") == 0 { return nil }; v := ");
        writer.write(name);
        writer.write("[0]; ");
        if is_bounded_lista {
            let zero = types::zero_value_to_go(codegen, elem_ty)?;
            writer.write("copy(");
            writer.write(name);
            writer.write(", ");
            writer.write(name);
            writer.write("[1:]); ");
            writer.write(name);
            writer.write("[len(");
            writer.write(name);
            writer.write(")-1] = ");
            writer.write(&zero);
            writer.write("; ");
        }
        writer.write(name);
        writer.write(" = ");
        if is_bounded_lista {
            writer.write(name);
            writer.write("[:len(");
            writer.write(name);
            writer.write(")-1]; ");
        } else {
            writer.write(name);
            writer.write("[1:]; ");
        }
        writer.write(&format!("{ret} }}()"));
        return Ok(true);
    }

    // U1: vector / interval carrier method dispatch. `rt.VectorVector` and
    // `rt.IntervallumIntervallum` expose capitalized Go methods; this arm keeps the
    // carrier contract explicit in the dispatch table. It is guarded by
    // `carrier_method_is_supported`: other methods fall through to the generic
    // receiver path, whose runtime-export guard refuses unlowered catalog keys. This is
    // the U1 partition of `call.rs`: only vector and interval methods; the
    // sermo/async seam below is U3-owned.
    if matches!(receiver_type, Some(Type::Vector(_, _) | Type::Range(..)))
        && carrier_method_is_supported(method_name)
    {
        write_method_receiver(codegen, receiver, writer)?;
        writer.write(".");
        let go_name = if matches!(receiver_type, Some(Type::Range(..)))
            && id == Some(IntrinsicId::Clamp)
            && args.first().and_then(|arg| arg.expr.ty).is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Range(..)
                )
            }) {
            "CoercereIntervallum".to_owned()
        } else {
            go_carrier_method_name(method_name)
        };
        writer.write(&go_name);
        writer.write("(");
        for (idx, arg) in args.iter().enumerate() {
            if idx > 0 {
                writer.write(", ");
            }
            generate_expr(codegen, &arg.expr, writer)?;
        }
        writer.write(")");
        return Ok(true);
    }

    Ok(false)
}

#[allow(clippy::too_many_lines)]
fn try_generate_queue_stack_method_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
    kind: &str,
) -> Result<bool, CodegenError> {
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
    let elem_ty = match receiver_type {
        Some(Type::Queue(elem) | Type::Stack(elem)) => *elem,
        Some(Type::BoundedQueue { element, .. } | Type::BoundedStack { element, .. }) => *element,
        _ => {
            return Err(CodegenError {
                message: "Go queue/stack method receiver lost its element type".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_queue_stack_element_type_missing",
                )],
            });
        }
    };
    let elem_go_ty = types::type_to_go(codegen, elem_ty)?;

    match (kind, method_intrinsic(method_name)) {
        (_, Some(IntrinsicId::Append)) if args.len() == 1 => {
            let HirExpressionKind::Path(def_id) = receiver.kind else {
                return Err(CodegenError::not_yet(
                    "Go queue/stack appende receiver was not a path".to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "go_queue_stack_mutating_receiver_unsupported",
                    )],
                ));
            };
            let name = &codegen.place_name(def_id);
            writer.write("func() { ");
            writer.write(name);
            writer.write(" = append(");
            writer.write(name);
            writer.write(", ");
            generate_expr_for_go_type(codegen, &args[0].expr, elem_ty, writer)?;
            writer.write(") }()");
        }
        ("queue", Some(IntrinsicId::RemoveFirst)) if args.is_empty() => {
            let Some(name) = addressable_list_place(codegen, receiver)? else {
                return Err(CodegenError::not_yet(
                    "Go queue decapita receiver was not an addressable place".to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "go_queue_stack_mutating_receiver_unsupported",
                    )],
                ));
            };
            let name = &name;
            let (head, ret) = optional_read_shape(codegen, elem_ty);
            writer.write(head);
            writer.write(&elem_go_ty);
            writer.write(" { if len(");
            writer.write(name);
            writer.write(") == 0 { return nil }; v := ");
            writer.write(name);
            writer.write("[0]; ");
            writer.write(name);
            writer.write(" = ");
            writer.write(name);
            writer.write(&format!("[1:]; {ret} }}()"));
        }
        ("stack", Some(IntrinsicId::RemoveLast)) if args.is_empty() => {
            let Some(name) = addressable_list_place(codegen, receiver)? else {
                return Err(CodegenError::not_yet(
                    "Go stack detrahe receiver was not an addressable place".to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "go_queue_stack_mutating_receiver_unsupported",
                    )],
                ));
            };
            let name = &name;
            let (head, ret) = optional_read_shape(codegen, elem_ty);
            writer.write(head);
            writer.write(&elem_go_ty);
            writer.write(" { if len(");
            writer.write(name);
            writer.write(") == 0 { return nil }; v := ");
            writer.write(name);
            writer.write("[len(");
            writer.write(name);
            writer.write(")-1]; ");
            writer.write(name);
            writer.write(" = ");
            writer.write(name);
            writer.write("[:len(");
            writer.write(name);
            writer.write(&format!(")-1]; {ret} }}()"));
        }
        (_, Some(IntrinsicId::Length)) if args.is_empty() => {
            writer.write("len(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        _ => {
            return Err(CodegenError::not_yet(
                format!("Go {kind} method `{method_name}` has no lowering"),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_queue_stack_method_unsupported",
                )],
            ));
        }
    }
    Ok(true)
}

#[derive(Clone, Copy)]
enum PredicateFold {
    All,
    Any,
    Find,
}

/// Whether `method` on `receiver` is the catalog's list predicate fold
/// (`HigherOrderAll`/`HigherOrderAny`/`HigherOrderFind`; identity from `radix_intrinsics`, not
/// a Latin spelling).
fn catalog_predicate_fold(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    arg_count: usize,
) -> Option<PredicateFold> {
    let entry = radix_intrinsics::lookup_method_for_type_id(
        receiver.ty?,
        codegen.types,
        method_name,
        arg_count,
    )?;
    match entry.mir_kind {
        radix_intrinsics::IntrinsicMirKind::HigherOrderAll if arg_count == 1 => {
            Some(PredicateFold::All)
        }
        radix_intrinsics::IntrinsicMirKind::HigherOrderAny if arg_count == 1 => {
            Some(PredicateFold::Any)
        }
        radix_intrinsics::IntrinsicMirKind::HigherOrderFind if arg_count == 1 => {
            Some(PredicateFold::Find)
        }
        _ => None,
    }
}

/// Whether the `.ldexp(k)` exponent carrier is unsigned (requiring `uint64`
/// clamping so values above `i64::MAX` do not wrap negative on `int(...)`).
fn go_ldexp_exponent_unsigned(
    types: &radix_types::TypeTable,
    ty: Option<radix_types::TypeId>,
) -> Result<bool, CodegenError> {
    use radix_types::NumericWidth;
    let Some(ty) = ty else {
        return Ok(false);
    };
    let normalized = normalize_receiver_type(types.get(ty), types);
    match normalized {
        Type::Primitive(Primitive::Int) => Ok(false),
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => match width {
            NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32 | NumericWidth::I64 => {
                Ok(false)
            }
            NumericWidth::SignedBits(bits) if *bits <= 64 => Ok(false),
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32 | NumericWidth::U64 => {
                Ok(true)
            }
            NumericWidth::UnsignedBits(bits) if *bits <= 64 => Ok(true),
            _ => Err(CodegenError::not_yet(
                "Go scalar `ldexp` exponent width is not supported",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "go_scalar_ldexp_exponent_unsupported",
                )],
            )),
        },
        _ => Err(CodegenError::not_yet(
            "Go scalar `ldexp` exponent type is not supported",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_scalar_ldexp_exponent_unsupported",
            )],
        )),
    }
}

/// Whether the receiver is a Go float scalar the `math` methods apply to, and
/// whether it is narrower than `float64` (`f32`).
fn float_receiver_narrows(receiver_type: Option<&Type>) -> Option<bool> {
    match receiver_type {
        Some(
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64),
        ) => Some(false),
        Some(Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)) => Some(true),
        _ => None,
    }
}

/// Whether a scalar float activation receiver must narrow its `float64`
/// intermediate back into the receiver cell: a bare float and a sized, policy or
/// ranged `f64` stay wide, their `f32` twins narrow, and a half-width cell has no
/// Go arithmetic lowering (`None`, refused by name).
fn float_activation_narrows(receiver_type: Option<&Type>) -> Option<bool> {
    match receiver_type {
        Some(Type::Primitive(Primitive::Float)) => Some(false),
        Some(
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. },
        ) => match width {
            radix_types::NumericWidth::F64 => Some(false),
            radix_types::NumericWidth::F32 => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// Whether the receiver is any float scalar supported by `finite`/`infinite`/`nan`
/// classification, and whether it must widen to `float64` before `math.IsNaN`/`math.IsInf`.
fn float_classification_receiver_narrows(receiver_type: Option<&Type>) -> Option<bool> {
    use radix_types::NumericWidth;
    match receiver_type {
        Some(Type::Primitive(Primitive::Float)) => Some(false),
        Some(
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. },
        ) => Some(matches!(
            width,
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32
        )),
        _ => None,
    }
}

/// The Go `math` package name of a lifted scalar math function.
fn math_function_go_name(function: radix_types::MirMathFunction) -> &'static str {
    match function {
        radix_types::MirMathFunction::Sqrt => "Sqrt",
        radix_types::MirMathFunction::Cbrt => "Cbrt",
        radix_types::MirMathFunction::Exp => "Exp",
        radix_types::MirMathFunction::Ln => "Log",
        radix_types::MirMathFunction::Log10 => "Log10",
        radix_types::MirMathFunction::Sin => "Sin",
        radix_types::MirMathFunction::Cos => "Cos",
        radix_types::MirMathFunction::Tan => "Tan",
        radix_types::MirMathFunction::Asin => "Asin",
        radix_types::MirMathFunction::Acos => "Acos",
        radix_types::MirMathFunction::Atan => "Atan",
        radix_types::MirMathFunction::Sinh => "Sinh",
        radix_types::MirMathFunction::Cosh => "Cosh",
        radix_types::MirMathFunction::Tanh => "Tanh",
        radix_types::MirMathFunction::Asinh => "Asinh",
        radix_types::MirMathFunction::Acosh => "Acosh",
        radix_types::MirMathFunction::Atanh => "Atanh",
        radix_types::MirMathFunction::Exp2 => "Exp2",
        radix_types::MirMathFunction::Log2 => "Log2",
        radix_types::MirMathFunction::Expm1 => "Expm1",
        radix_types::MirMathFunction::Log1p => "Log1p",
        radix_types::MirMathFunction::Abs => "Abs",
        // Reachable only past the caller's refusal: Go has no `math.Rsqrt` or unary `math.Signum`.
        radix_types::MirMathFunction::Rsqrt => "Sqrt",
        radix_types::MirMathFunction::Sign => "Copysign",
        radix_types::MirMathFunction::Floor => "Floor",
        radix_types::MirMathFunction::Ceiling => "Ceil",
        radix_types::MirMathFunction::Round => "RoundToEven",
        radix_types::MirMathFunction::Truncate => "Trunc",
    }
}

/// Emit a lifted tensor math call: `Mappa` when the result keeps the element
/// carrier, `MappaAs` when `absolutum` narrows a signed integer to its unsigned
/// twin. An element with no Go float carrier (and no integer `Abs` rule) keeps
/// the named fail-closed rejection.
fn generate_lifted_tensor_math(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    element: radix_types::TypeId,
    result_ty: Option<radix_types::TypeId>,
    function: radix_types::MirMathFunction,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_view = normalize_receiver_type(codegen.types.get(element), codegen.types);
    let result_element = result_ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        .and_then(|ty| match ty {
            Type::Tensor(element, _) => Some(*element),
            _ => None,
        })
        .unwrap_or(element);
    let body = if function == radix_types::MirMathFunction::Rsqrt {
        // Go's lifted lane has no reciprocal-root helper to call.
        return Err(CodegenError::not_yet(
            "go_tensor_rsqrt_unsupported",
            Vec::new(),
        ));
    } else if function == radix_types::MirMathFunction::Sign {
        // Go's `math` package has no unary NaN-preserving signum function.
        return Err(lifted_math_unsupported(function));
    } else if let Some(narrow) = float_receiver_narrows(Some(element_view)) {
        let go_name = math_function_go_name(function);
        if narrow {
            format!("return float32(math.{go_name}(float64(v)))")
        } else {
            format!("return math.{go_name}(v)")
        }
    } else if function == radix_types::MirMathFunction::Abs {
        match radix_types::numeric_width::numerus_integer_width(codegen.types, element) {
            Some(width) if width.is_signed_int() => {
                let result_go = types::type_to_go(codegen, result_element)?;
                // WHY: unary minus on the unsigned twin wraps modulo 2^width,
                // so `-uint32(v)` is `abs(v)` even for the minimum signed value.
                format!("if v < 0 {{ return -{result_go}(v) }}; return {result_go}(v)")
            }
            Some(_) => "return v".to_owned(),
            None => return Err(lifted_math_unsupported(function)),
        }
    } else {
        return Err(lifted_math_unsupported(function));
    };
    let element_go = types::type_to_go(codegen, element)?;
    let result_go = types::type_to_go(codegen, result_element)?;
    if element == result_element {
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(".Mappa(");
    } else {
        writer.write("rt.MappaAs(");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(", ");
    }
    writer.write("func(v ");
    writer.write(&element_go);
    writer.write(") ");
    writer.write(&result_go);
    writer.write(" { ");
    writer.write(&body);
    writer.write(" })");
    Ok(())
}

fn lifted_math_unsupported(
    function: radix_types::MirMathFunction,
) -> radix_codegen_shared::CodegenError {
    radix_codegen_shared::unsupported::tensor_math_function(
        function,
        radix_codegen_shared::unsupported::Target::HirGo,
    )
}

/// The named refusal for a tensor lift whose element has no Go float carrier.
///
/// The runtime carrier computes every lift in `float64` and panics on any other
/// element, so the emitter refuses the construct instead of emitting a call Go
/// accepts and the program then aborts on.
fn require_tensor_float_element(
    codegen: &GoCodegen<'_>,
    element: radix_types::TypeId,
    method: &str,
) -> Result<(), radix_codegen_shared::CodegenError> {
    let element = normalize_receiver_type(codegen.types.get(element), codegen.types);
    if matches!(
        element,
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    ) {
        return Ok(());
    }
    Err(radix_codegen_shared::CodegenError::not_yet(
        format!("Go tensor `{method}` is not supported for non-float elements"),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_tensor_math_element_unsupported",
        )],
    ))
}

/// Whether a method name is a `rt.VectorVector`/`rt.IntervallumIntervallum` carrier method
/// (U1). Other methods reach the guarded generic Go receiver path.
fn carrier_method_is_supported(method_name: &str) -> bool {
    matches!(
        method_intrinsic(method_name),
        Some(
            // rt.VectorVector methods. The perfect passive copy-out forms are
            // canonical (G-02, need 74d26a84); the mutating forms stay for HIR
            // built before the registry rename.
            IntrinsicId::Added
                | IntrinsicId::Subtracted
                | IntrinsicId::Subtract
                | IntrinsicId::Multiplied
                | IntrinsicId::Multiply
                | IntrinsicId::Divided
                | IntrinsicId::Divide
                | IntrinsicId::Dot
                | IntrinsicId::Cross
                // rt.IntervallumIntervallum methods.
                | IntrinsicId::Intersect
                | IntrinsicId::UnionShared
                | IntrinsicId::Length
                | IntrinsicId::Contains
                | IntrinsicId::Clamp
                | IntrinsicId::Subset
                | IntrinsicId::Subseteq
                | IntrinsicId::Supset
                | IntrinsicId::Supseteq
        )
    )
}

/// The `(view type, view helper)` runtime rows for a `sermo` conversation view
/// constructor: the catalog row's direction picks the send or receive carrier.
fn sermo_view_helpers(
    view: &radix_intrinsics::NamespaceIntrinsic,
) -> Option<(
    &'static radix_codegen_shared::runtime_api::RuntimeItem,
    &'static radix_codegen_shared::runtime_api::RuntimeItem,
)> {
    match view.return_kind {
        radix_intrinsics::NamespaceReturnKind::SendView => Some((&SERMO_MEUS, &SERMO_AS_MEUS)),
        radix_intrinsics::NamespaceReturnKind::ReceiveView => Some((&SERMO_TUUS, &SERMO_AS_TUUS)),
        radix_intrinsics::NamespaceReturnKind::GenericType => None,
    }
}

/// The Go `math` entry point for a float rounding method, glyph-prefixed or not.
fn float_rounding_math_fn(method: &str) -> Option<&'static str> {
    let canonical = method
        .strip_prefix("__faber_glyph_round:")
        .unwrap_or(method);
    match method_intrinsic(canonical)? {
        IntrinsicId::Round => Some("math.RoundToEven("),
        IntrinsicId::Floor => Some("math.Floor("),
        IntrinsicId::Ceiling => Some("math.Ceil("),
        IntrinsicId::Truncate => Some("math.Trunc("),
        _ => None,
    }
}

/// The exported Go runtime method for an elementwise carrier method.
///
/// G-02 (need a326d86b) made the runtime copy-out forms the perfect passive
/// (`Subtracta`/`Multiplicata`/`Divisa`); the registry now spells those
/// perfect forms, and older HIR may still spell the mutating Latin forms, so
/// both map to the exported name. Every other name keeps the ordinary
/// capitalization contract.
fn go_carrier_method_name(method: &str) -> String {
    match method_intrinsic(method) {
        Some(IntrinsicId::Subtracted | IntrinsicId::Subtract) => "Subtracta".to_owned(),
        Some(IntrinsicId::Multiplied | IntrinsicId::Multiply) => "Multiplicata".to_owned(),
        Some(IntrinsicId::Divided | IntrinsicId::Divide) => "Divisa".to_owned(),
        Some(IntrinsicId::Dot) => "Productum".to_owned(),
        Some(IntrinsicId::Cross) => "Transversum".to_owned(),
        Some(IntrinsicId::Shape) => "Magnitudines".to_owned(),
        Some(IntrinsicId::CountNonzero) => "Nonnihil".to_owned(),
        Some(IntrinsicId::Reshape) => "Forma".to_owned(),
        Some(IntrinsicId::Flatten) => "Planata".to_owned(),
        Some(IntrinsicId::Mean) => "Media".to_owned(),
        Some(IntrinsicId::Transpose) => "Transpone".to_owned(),
        Some(IntrinsicId::Softmax) => "Softmax".to_owned(),
        Some(IntrinsicId::Clamp) => "Coercere".to_owned(),
        _ => capitalize(method),
    }
}

#[allow(clippy::match_same_arms)]
fn try_generate_sermo_view_call(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    call: &MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let MethodCall {
        type_args,
        args,
        result_ty,
        ..
    } = call;
    // The namespace catalog owns the two conversation-view constructors; the
    // row's direction (not the spelling) picks the send or receive carrier.
    let Some(view) = radix_intrinsics::lookup_namespace_method_by_name("sermo", method_name)
        .filter(|_| args.is_empty())
    else {
        return Ok(false);
    };
    let Some((view_helper, as_helper)) = sermo_view_helpers(view) else {
        return Ok(false);
    };
    let receiver_is_sermo = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        .is_some_and(
            |ty| matches!(ty, Type::Struct(def_id) if codegen.resolve_def(*def_id) == "sermo"),
        );
    if !receiver_is_sermo {
        return Ok(false);
    }

    let payload_ty = type_args.first().copied().or_else(|| {
        result_ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Applied(_, args) if args.len() == 1 => match args[0] {
                    radix_types::AppliedArg::Type(id) => Some(id),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                },
                _ => None,
            }
        })
    });
    let Some(payload_ty) = payload_ty else {
        return Err(CodegenError {
            message: format!("Go sermo.{method_name} view is missing its payload type"),
            args: Vec::new(),
        });
    };
    let payload_go_ty = types::type_to_go(codegen, payload_ty)?;
    let view_go_ty = codegen.rt_helper(view_helper)?;
    let helper = codegen.rt_helper(as_helper)?;

    if receiver_is_addressable(receiver) {
        writer.write(&helper);
        writer.write("[");
        writer.write(&payload_go_ty);
        writer.write("](&");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(")");
    } else {
        writer.write("func() ");
        writer.write(&view_go_ty);
        writer.write("[");
        writer.write(&payload_go_ty);
        writer.write("] { sermo := ");
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write("; return ");
        writer.write(&helper);
        writer.write("[");
        writer.write(&payload_go_ty);
        writer.write("](&sermo) }()");
    }
    Ok(true)
}

enum SetBinaryOp {
    Union,
    Intersection,
    Difference,
    SymmetricDifference,
}

#[allow(clippy::match_same_arms)]
#[expect(
    clippy::needless_pass_by_value,
    reason = "op is a unit-variant enum matched by value"
)]
fn generate_set_binary_expr(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    other: &HirExpression,
    elem_go_ty: &str,
    writer: &mut CodeWriter,
    op: SetBinaryOp,
) -> Result<(), CodegenError> {
    writer.write("func() map[");
    writer.write(elem_go_ty);
    writer.write("]struct{} { left := ");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write("; right := ");
    generate_expr(codegen, other, writer)?;
    writer.write("; out := make(map[");
    writer.write(elem_go_ty);
    writer.write("]struct{}); ");
    match op {
        SetBinaryOp::Union => {
            writer.write("for value := range left { out[value] = struct{}{} }; for value := range right { out[value] = struct{}{} }");
        }
        SetBinaryOp::Intersection => {
            writer.write("for value := range left { if _, ok := right[value]; ok { out[value] = struct{}{} } }");
        }
        SetBinaryOp::Difference => {
            writer.write("for value := range left { if _, ok := right[value]; !ok { out[value] = struct{}{} } }");
        }
        SetBinaryOp::SymmetricDifference => {
            writer.write("for value := range left { if _, ok := right[value]; !ok { out[value] = struct{}{} } }; for value := range right { if _, ok := left[value]; !ok { out[value] = struct{}{} } }");
        }
    }
    writer.write("; return out }()");
    Ok(())
}

fn generate_set_relation_expr(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    other: &HirExpression,
    writer: &mut CodeWriter,
    subset: bool,
    strict: bool,
) -> Result<(), CodegenError> {
    writer.write("func() bool { left := ");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write("; right := ");
    generate_expr(codegen, other, writer)?;
    match (subset, strict) {
        (true, false) => {
            writer.write("; for value := range left { if _, ok := right[value]; !ok { return false } }; return true }()");
        }
        (true, true) => {
            writer.write("; if len(left) >= len(right) { return false }; for value := range left { if _, ok := right[value]; !ok { return false } }; return true }()");
        }
        (false, false) => {
            writer.write("; for value := range right { if _, ok := left[value]; !ok { return false } }; return true }()");
        }
        (false, true) => {
            writer.write("; if len(left) <= len(right) { return false }; for value := range right { if _, ok := left[value]; !ok { return false } }; return true }()");
        }
    }
    Ok(())
}

fn generate_numeric_operator_method(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(target_ty) = receiver.ty else {
        return Ok(false);
    };
    let id = method_intrinsic(method_name);
    match id {
        Some(
            IntrinsicId::Divided
            | IntrinsicId::Modulo
            | IntrinsicId::Power
            | IntrinsicId::ShiftedLeft
            | IntrinsicId::ShiftedRight
            | IntrinsicId::Divide
            | IntrinsicId::ModuloAssign
            | IntrinsicId::ShiftLeft
            | IntrinsicId::ShiftRight,
        ) if args.len() == 1 => {
            // Ruling 28: a float `potentia` is IEEE `pow`. `math.Pow`
            // computes in `float64`; an `f32` receiver widens for the call
            // and the result rounds back, as the runner stores it.
            if id == Some(IntrinsicId::Power)
                && let Some(narrow) = float_receiver_narrows(
                    receiver
                        .ty
                        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
                )
            {
                writer.write(if narrow {
                    "float32(math.Pow(float64("
                } else {
                    "math.Pow("
                });
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(if narrow { "), float64(" } else { ", " });
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.write(if narrow { ")))" } else { ")" });
                return Ok(true);
            }
            return Err(CodegenError::not_yet(
                format!(
                    "Go failable scalar arithmetic method `{method_name}` has no error-channel lowering"
                ),
                vec![DiagnosticArg::new(
                    "issue",
                    "go_failable_scalar_arith_unsupported",
                )],
            ));
        }
        Some(
            IntrinsicId::Added
            | IntrinsicId::Subtracted
            | IntrinsicId::Multiplied
            | IntrinsicId::BitAnd
            | IntrinsicId::BitOr
            | IntrinsicId::Flipped,
        ) if args.len() == 1 => {
            let op = match id {
                Some(IntrinsicId::Added) => "+",
                Some(IntrinsicId::Subtracted) => "-",
                Some(IntrinsicId::Multiplied) => "*",
                Some(IntrinsicId::BitAnd) => "&",
                Some(IntrinsicId::BitOr) => "|",
                Some(IntrinsicId::Flipped) => "^",
                _ => return Ok(false),
            };
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(" ");
            writer.write(op);
            writer.write(" ");
            generate_expr_for_go_type(codegen, &args[0].expr, target_ty, writer)?;
            writer.write(")");
            return Ok(true);
        }
        Some(
            IntrinsicId::Less | IntrinsicId::Greater | IntrinsicId::AtMost | IntrinsicId::AtLeast,
        ) if args.len() == 1 => {
            let op = match id {
                Some(IntrinsicId::Less) => "<",
                Some(IntrinsicId::Greater) => ">",
                Some(IntrinsicId::AtMost) => "<=",
                Some(IntrinsicId::AtLeast) => ">=",
                _ => return Ok(false),
            };
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(" ");
            writer.write(op);
            writer.write(" ");
            generate_expr_for_go_type(codegen, &args[0].expr, target_ty, writer)?;
            writer.write(")");
            return Ok(true);
        }
        Some(IntrinsicId::Negated) if args.is_empty() => {
            writer.write("(-");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(")");
            return Ok(true);
        }
        Some(IntrinsicId::Complemented) if args.is_empty() => {
            writer.write("(^");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(")");
            return Ok(true);
        }
        _ => {}
    }
    Ok(false)
}
pub(super) fn try_generate_spread_call_recovery(
    codegen: &GoCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // Parser/HIR may present a spread-like call as one array argument. When the
    // callee type proves a fixed multi-parameter function, recover the intended
    // positional call by indexing the array.
    if args.len() != 1 || !args[0].spread {
        return Ok(false);
    }
    let param_tys = if let Some(callee_ty) = callee.ty {
        let Type::Func(sig) = normalize_receiver_type(codegen.types.get(callee_ty), codegen.types)
        else {
            return Ok(false);
        };
        sig.params.iter().map(|param| param.ty).collect::<Vec<_>>()
    } else if let HirExpressionKind::Path(def_id) = callee.kind {
        let Some(params) = codegen.function_params(def_id) else {
            return Ok(false);
        };
        params.iter().map(|param| param.ty).collect::<Vec<_>>()
    } else {
        return Ok(false);
    };
    if param_tys.len() <= 1 {
        return Ok(false);
    }
    let Some(arg_ty) = args[0].expr.ty else {
        return Ok(false);
    };
    let (Type::Array(elem_ty)
    | Type::BoundedArray {
        element: elem_ty, ..
    }) = normalize_receiver_type(codegen.types.get(arg_ty), codegen.types)
    else {
        return Ok(false);
    };

    generate_expr(codegen, callee, writer)?;
    writer.write("(");
    for (idx, param_ty) in param_tys.iter().copied().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        generate_spread_element_for_param(codegen, &args[0].expr, idx, *elem_ty, param_ty, writer)?;
    }
    writer.write(")");
    Ok(true)
}

fn generate_spread_element_for_param(
    codegen: &GoCodegen<'_>,
    array: &HirExpression,
    index: usize,
    elem_ty: radix_types::TypeId,
    param_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        (
            normalize_receiver_type(codegen.types.get(elem_ty), codegen.types),
            normalize_receiver_type(codegen.types.get(param_ty), codegen.types)
        ),
        (
            Type::Primitive(Primitive::Int),
            Type::Primitive(Primitive::Float)
        )
    ) {
        writer.write("float64(");
        generate_spread_element(codegen, array, index, writer)?;
        writer.write(")");
        return Ok(());
    }

    generate_spread_element(codegen, array, index, writer)
}

fn generate_spread_element(
    codegen: &GoCodegen<'_>,
    array: &HirExpression,
    index: usize,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_expr(codegen, array, writer)?;
    writer.write("[");
    writer.write(&index.to_string());
    writer.write("]");
    Ok(())
}

pub(super) fn generate_direct_call_args_with_optional_params(
    codegen: &GoCodegen<'_>,
    params: &[crate::FunctionParamInfo<'_>],
    args: &[HirCallArg],
    size_row: Option<&radix_types::ResolvedGenericCall>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (idx, param) in params.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }

        if let Some(arg) = args.get(idx) {
            if arg.marker == Some(HirArgMarker::Copy) {
                let mut source = CodeWriter::new();
                if param.optional && param.default.is_none() {
                    generate_option_wrapped_expr(codegen, &arg.expr, param.ty, &mut source)?;
                } else if type_mentions_type_param(codegen, param.ty) {
                    generate_expr(codegen, &arg.expr, &mut source)?;
                } else {
                    generate_expr_for_go_type(codegen, &arg.expr, param.ty, &mut source)?;
                }
                write_copied_call_arg(
                    codegen,
                    &arg.expr,
                    param.ty,
                    param.optional && param.default.is_none(),
                    &source.finish(),
                    writer,
                )?;
            } else if param.optional && param.default.is_none() {
                generate_option_wrapped_expr(codegen, &arg.expr, param.ty, writer)?;
            } else if codegen.is_mut_pointer_param(param.def_id) {
                generate_mut_pointer_arg(codegen, &arg.expr, param.ty, writer)?;
            } else if type_mentions_type_param(codegen, param.ty) {
                // Positional witness stores have no slot name in HIR; the
                // direct callee supplies it for the range trap.
                let mut expr = arg.expr.clone();
                if let HirExpressionKind::Conversion {
                    target: radix_hir::HirConversionTarget::Type(target),
                    implicit: Some(site),
                    ..
                } = &mut expr.kind
                    && codegen.types.witness_ranged_parts(*target).is_some()
                    && site.kind == radix_hir::HirStoreKind::Argument
                    && site.slot.is_none()
                {
                    site.slot = Some(param.name);
                }
                generate_expr(codegen, &expr, writer)?;
            } else if matches!(
                super::exact_ranged::slot_range(codegen.types, param.ty),
                Some((_, _, super::exact_ranged::SlotRange::Witness(..)))
            ) {
                // A witness-ended parameter range is the callee's: its size
                // parameters read as the call's size arguments (the row the
                // checker resolved), never as a same-named size binding of
                // this function. The positional store names the parameter.
                // The row covers those bounds only; the store emits the
                // argument value with the caller's own bindings.
                let mut expr = arg.expr.clone();
                if let HirExpressionKind::Conversion {
                    implicit: Some(site),
                    ..
                } = &mut expr.kind
                    && site.kind == radix_hir::HirStoreKind::Argument
                    && site.slot.is_none()
                {
                    site.slot = Some(param.name);
                }
                let previous = codegen.replace_call_size_row(size_row.cloned());
                let result = generate_expr_for_go_type(codegen, &expr, param.ty, writer);
                codegen.replace_call_size_row(previous);
                result?;
            } else {
                generate_expr_for_go_type(codegen, &arg.expr, param.ty, writer)?;
            }
        } else if let Some(default) = param.default {
            generate_expr_for_go_type(codegen, default, param.ty, writer)?;
        } else if param.optional {
            writer.write("nil");
        }
    }
    Ok(())
}

/// Duplicate the already converted argument before later arguments are evaluated.
fn write_copied_call_arg(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    param_ty: radix_types::TypeId,
    optional_slot: bool,
    source: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (_, payload) = codegen.types.peel_access_marker(param_ty);
    let ty = if type_mentions_type_param(codegen, payload) {
        expr.ty.unwrap_or(payload)
    } else {
        payload
    };
    if optional_slot && !super::option::is_genus_type(codegen, ty) {
        let go_ty = types::type_to_go(codegen, ty)?;
        let copied =
            crate::copy_value::copy_expr(codegen, ty, "*v")?.unwrap_or_else(|| "*v".to_owned());
        writer.write(&format!("func(v *{go_ty}) *{go_ty} {{ if v == nil {{ return nil }}; c := {copied}; return &c }}({source})"));
    } else {
        let go_ty = types::type_to_go(codegen, ty)?;
        let copied =
            crate::copy_value::copy_expr(codegen, ty, "v")?.unwrap_or_else(|| "v".to_owned());
        writer.write(&format!(
            "func(v {go_ty}) {go_ty} {{ return {copied} }}({source})"
        ));
    }
    Ok(())
}

/// Whether a declared type is, or is built from, a generic type parameter.
fn type_mentions_type_param(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Param(_) => true,
        Type::Array(inner) | Type::Option(inner) | Type::Set(inner) => {
            type_mentions_type_param(codegen, *inner)
        }
        Type::BoundedArray { element, .. } => type_mentions_type_param(codegen, *element),
        Type::Map(key, value) => {
            type_mentions_type_param(codegen, *key) || type_mentions_type_param(codegen, *value)
        }
        _ => false,
    }
}

/// Pass the caller's genus place to a `mut` pointer parameter: a forwarded
/// pointer param passes through, a place passes its address, and any other
/// value is materialized (it has no caller place a write could reach).
fn generate_mut_pointer_arg(
    codegen: &GoCodegen<'_>,
    arg: &HirExpression,
    param_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A captured place passes its address; a captured carrier (the erased
    // write-back wrapper) passes the temporary's address.
    if let Some((temp, kind)) = codegen.hoisted_snapshot(arg) {
        match kind {
            crate::failable_hoist::SnapshotKind::Place => {
                writer.write("&(*");
                writer.write(&temp);
                writer.write(")");
                return Ok(());
            }
            crate::failable_hoist::SnapshotKind::Plain => {
                writer.write("&");
                writer.write(&temp);
                return Ok(());
            }
            crate::failable_hoist::SnapshotKind::Copy
            | crate::failable_hoist::SnapshotKind::ExactInt
            | crate::failable_hoist::SnapshotKind::WideInt
            | crate::failable_hoist::SnapshotKind::ExactDec
            | crate::failable_hoist::SnapshotKind::CallableField(_) => {}
        }
    }
    match &arg.kind {
        HirExpressionKind::Path(def_id) if codegen.is_mut_pointer_param(*def_id) => {
            writer.write(codegen.resolve_def(*def_id));
        }
        HirExpressionKind::Path(_)
        | HirExpressionKind::Field(_, _)
        | HirExpressionKind::Index(_, _) => {
            writer.write("&");
            generate_expr(codegen, arg, writer)?;
        }
        _ => {
            let payload = codegen.types.peel_access_marker(param_ty).1;
            writer.write("&[]");
            writer.write(&crate::types::type_to_go(codegen, payload)?);
            writer.write("{");
            generate_expr(codegen, arg, writer)?;
            writer.write("}[0]");
        }
    }
    Ok(())
}

fn generate_call_args(
    codegen: &GoCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if arg.marker == Some(HirArgMarker::Copy) {
            if let Some(ty) = arg.expr.ty {
                let mut source = CodeWriter::new();
                generate_narrowed_use_expr(codegen, &arg.expr, &mut source)?;
                write_copied_call_arg(codegen, &arg.expr, ty, false, &source.finish(), writer)?;
            } else {
                super::write_marked_copy_expr(codegen, &arg.expr, writer)?;
            }
        } else if arg.marker == Some(HirArgMarker::Mut) {
            // Qualified imported calls may lack a local signature table; the
            // marker still identifies the required caller-place carrier.
            if let Some(param_ty) = arg.expr.ty {
                generate_mut_pointer_arg(codegen, &arg.expr, param_ty, writer)?;
            } else {
                generate_expr(codegen, &arg.expr, writer)?;
            }
        } else {
            // No parameter type is known here; at minimum a narrowed optional
            // binding must read its payload, not the `*T` storage.
            generate_narrowed_use_expr(codegen, &arg.expr, writer)?;
        }
    }
    Ok(())
}

#[allow(clippy::match_same_arms)]
pub(super) fn try_generate_intrinsic_call(
    codegen: &GoCodegen<'_>,
    callee: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // Intrinsics are target shims for compiler-known functions. They are kept
    // here instead of in ordinary name resolution because their Go spellings may
    // include packages or pre-bound arguments such as stderr.
    let HirExpressionKind::Path(def_id) = callee.kind else {
        return Ok(false);
    };
    let target = match codegen.resolve_def(def_id) {
        "scribe" => "fmt.Println(",
        "mone" | "vide" => "fmt.Fprintln(os.Stderr, ",
        _ => return Ok(false),
    };

    writer.write(target);
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(true)
}

/// GC-001 U2: statement-position list-algebra lowering.
///
/// When a list method's result is bound by a local declaration, emit the
/// IIFE body as a plain statement block (`var xs []T; xs = append(xs, …)`)
/// instead of an immediately invoked function expression. Only fires for the
/// stdlib collection methods whose IIFE bodies are pure sequence algebra with
/// no closure capture of the enclosing scope. Scratch names are
/// per-function temporaries (`l0`, `f0`, …) keyed by one site, so they never
/// collide with user bindings.
#[allow(clippy::too_many_lines)]
pub(crate) fn try_generate_list_method_statement(
    codegen: &GoCodegen<'_>,
    target_name: &str,
    receiver: &HirExpression,
    call: &MethodCall<'_>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let method_name = codegen.resolve_symbol(call.method);
    let id = method_intrinsic(method_name);
    let args = call.args;
    let receiver_type = receiver
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types));
    let Some(
        Type::Array(elem_ty)
        | Type::BoundedArray {
            element: elem_ty, ..
        },
    ) = receiver_type
    else {
        return Ok(false);
    };
    let elem_ty = *elem_ty;
    let site = codegen.next_site_key();

    // GC-001 U2: the target binding stays at the enclosing scope, but scratch
    // statements are wrapped in a child block so repeated algebra sites in one
    // function cannot redeclare the same scratch names.
    let write_var = |writer: &mut CodeWriter, go_ty: &str| -> Result<(), CodegenError> {
        writer.write("var ");
        writer.write(target_name);
        writer.write(" []");
        writer.writeln(go_ty);
        Ok(())
    };

    if id == Some(IntrinsicId::Slice) && args.len() == 2 {
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let start = codegen.temp_name('f', site);
        let end = codegen.temp_name('h', site);
        writer.writeln("{");
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(&format!("{start} := int("));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.writeln(")");
        writer.write(&format!("{end} := int("));
        generate_expr(codegen, &args[1].expr, writer)?;
        writer.writeln(")");
        writer.writeln(&format!(
            "if {start} < 0 || {end} < 0 {{ {} }}",
            crate::trap_form::fail(codegen, radix_runtime_contract::trap::text::NEGATIVE_INDEX)
        ));
        writer.writeln(&format!("if {end} < {start} {{ {end} = {start} }}"));
        writer.writeln(&format!(
            "if {start} > len({src}) {{ {start} = len({src}) }}"
        ));
        writer.writeln(&format!("if {end} > len({src}) {{ {end} = len({src}) }}"));
        writer.write(target_name);
        writer.write(" = append([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!("{{}}, {src}[{start}:{end}]...)"));
        writer.writeln("}");
        return Ok(true);
    }

    if matches!(
        id,
        Some(IntrinsicId::Take | IntrinsicId::TakeLast | IntrinsicId::Drop)
    ) && args.len() == 1
    {
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let count = codegen.temp_name('c', site);
        writer.writeln("{");
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(&format!("{count} := int("));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.writeln(")");
        writer.writeln(&format!(
            "if {count} < 0 {{ {} }}",
            crate::trap_form::fail(codegen, radix_runtime_contract::trap::text::NEGATIVE_INDEX)
        ));
        writer.writeln(&format!(
            "if {count} > len({src}) {{ {count} = len({src}) }}"
        ));
        match id {
            Some(IntrinsicId::Take) => {
                writer.write(target_name);
                writer.write(" = append([]");
                writer.write(&elem_go_ty);
                writer.writeln(&format!("{{}}, {src}[:{count}]...)"));
            }
            Some(IntrinsicId::TakeLast) => {
                let start = codegen.temp_name('f', site);
                writer.writeln(&format!("{start} := len({src}) - {count}"));
                writer.write(target_name);
                writer.write(" = append([]");
                writer.write(&elem_go_ty);
                writer.writeln(&format!("{{}}, {src}[{start}:]...)"));
            }
            _ => {
                writer.write(target_name);
                writer.write(" = append([]");
                writer.write(&elem_go_ty);
                writer.writeln(&format!("{{}}, {src}[{count}:]...)"));
            }
        }
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Added) && args.len() == 1 {
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        writer.writeln("{");
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = append([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!("{{}}, {src}...)"));
        writer.write(target_name);
        writer.write(" = append(");
        writer.write(target_name);
        writer.write(", ");
        generate_expr_for_go_type(codegen, &args[0].expr, elem_ty, writer)?;
        writer.writeln(")");
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Invert) && args.is_empty() {
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let i = codegen.temp_name('i', site);
        let j = codegen.temp_name('j', site);
        writer.writeln("{");
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = append([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!("{{}}, {src}...)"));
        writer.write(&format!("for {i}, {j} := 0, len("));
        writer.write(target_name);
        writer.write(&format!(")-1; {i} < {j}; {i}, {j} = {i}+1, {j}-1 {{ "));
        writer.write(target_name);
        writer.write(&format!("[{i}], "));
        writer.write(target_name);
        writer.write(&format!("[{j}] = "));
        writer.write(target_name);
        writer.write(&format!("[{j}], "));
        writer.write(target_name);
        writer.writeln(&format!("[{i}] }}"));
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sorted) && args.len() == 1 {
        if !call.type_args.is_empty() {
            return Err(CodegenError::not_yet(
                "list sort direction policy is not supported on the Go target yet",
                Vec::new(),
            ));
        }
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let key = codegen.temp_name('m', site);
        let i = codegen.temp_name('i', site);
        let j = codegen.temp_name('j', site);
        writer.writeln("{");
        writer.write(&format!("{key} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.newline();
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = append([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!("{{}}, {src}...)"));
        let less = super::inf::less_than(
            codegen,
            super::inf::key_result_type(codegen, &args[0].expr),
            &format!("{key}({target_name}[{i}])"),
            &format!("{key}({target_name}[{j}])"),
        )?;
        writer.write("sort.SliceStable(");
        writer.write(target_name);
        writer.writeln(&format!(", func({i}, {j} int) bool {{ return {less} }})"));
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sorted) && args.is_empty() {
        if !call.type_args.is_empty() {
            return Err(CodegenError::not_yet(
                "list sort direction policy is not supported on the Go target yet",
                Vec::new(),
            ));
        }
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let i = codegen.temp_name('i', site);
        let j = codegen.temp_name('j', site);
        writer.writeln("{");
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = append([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!("{{}}, {src}...)"));
        let less = super::inf::less_than(
            codegen,
            Some(elem_ty),
            &format!("{target_name}[{i}]"),
            &format!("{target_name}[{j}]"),
        )?;
        writer.write("sort.Slice(");
        writer.write(target_name);
        writer.writeln(&format!(", func({i}, {j} int) bool {{ return {less} }})"));
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Map) && args.len() == 1 {
        let Some(out_ty) = args[0].expr.ty.and_then(|ty| {
            match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Func(sig) => Some(sig.ret),
                _ => None,
            }
        }) else {
            return Ok(false);
        };
        let out_go_ty = types::type_to_go(codegen, out_ty)?;
        write_var(writer, &out_go_ty)?;
        let src = codegen.temp_name('l', site);
        let i = codegen.temp_name('i', site);
        let value = codegen.temp_name('v', site);
        let callback = codegen.temp_name('p', site);
        writer.writeln("{");
        writer.write(&format!("{callback} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.newline();
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = make([]");
        writer.write(&out_go_ty);
        writer.writeln(&format!(", len({src}))"));
        writer.write(&format!("for {i}, {value} := range {src} {{ "));
        writer.write(target_name);
        writer.write(&format!("[{i}] = {callback}({value}) }}"));
        writer.newline();
        writer.writeln("}");
        return Ok(true);
    }

    // WHY: `filter` is the English alias HIR may still carry for the
    // catalog's `filtrata`; both mean the same list filter.
    if (matches!(id, Some(IntrinsicId::Filter)) || method_name == "filter") && args.len() == 1 {
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        write_var(writer, &elem_go_ty)?;
        let src = codegen.temp_name('l', site);
        let value = codegen.temp_name('v', site);
        let callback = codegen.temp_name('p', site);
        writer.writeln("{");
        writer.write(&format!("{callback} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.newline();
        writer.write(&format!("{src} := "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.newline();
        writer.write(target_name);
        writer.write(" = make([]");
        writer.write(&elem_go_ty);
        writer.writeln(&format!(", 0, len({src}))"));
        writer.write(&format!(
            "for _, {value} := range {src} {{ if {callback}({value}) {{ "
        ));
        writer.write(target_name);
        writer.write(" = append(");
        writer.write(target_name);
        writer.write(&format!(", {value}) }} }}"));
        writer.newline();
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Reduce) && args.len() == 2 {
        let Some(acc_ty) = args[1].expr.ty else {
            return Ok(false);
        };
        writer.write(target_name);
        writer.write(" := ");
        generate_expr_for_go_type(codegen, &args[1].expr, acc_ty, writer)?;
        writer.newline();
        let value = codegen.temp_name('v', site);
        let callback = codegen.temp_name('p', site);
        writer.writeln("{");
        writer.write(&format!("{callback} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.newline();
        writer.write(&format!("for _, {value} := range "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(" { ");
        writer.write(target_name);
        writer.write(&format!(" = {callback}("));
        writer.write(target_name);
        writer.write(&format!(", {value}) }}"));
        writer.newline();
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Cumulate) && args.len() == 2 {
        let Some(acc_ty) = args[1].expr.ty else {
            return Ok(false);
        };
        let acc_go_ty = types::type_to_go(codegen, acc_ty)?;
        write_var(writer, &acc_go_ty)?;
        let value = codegen.temp_name('v', site);
        let callback = codegen.temp_name('p', site);
        let acc = codegen.temp_name('a', site);
        writer.writeln("{");
        writer.write(&format!("{acc} := "));
        generate_expr_for_go_type(codegen, &args[1].expr, acc_ty, writer)?;
        writer.newline();
        writer.write(&format!("{callback} := "));
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.newline();
        writer.write(&format!("for _, {value} := range "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(&format!(" {{ {acc} = {callback}({acc}, {value}); "));
        writer.write(target_name);
        writer.write(" = append(");
        writer.write(target_name);
        writer.write(&format!(", {acc}) }}"));
        writer.newline();
        writer.writeln("}");
        return Ok(true);
    }

    if id == Some(IntrinsicId::Sum) && args.is_empty() {
        // An `inf` sum is `rt.InfSum` (the expression form), never `+=`.
        if super::inf::is_inf_type(codegen, elem_ty) {
            return Ok(false);
        }
        let elem_go_ty = types::type_to_go(codegen, elem_ty)?;
        writer.write("var ");
        writer.write(target_name);
        writer.write(" ");
        writer.writeln(&elem_go_ty);
        let value = codegen.temp_name('v', site);
        writer.writeln("{");
        writer.write(&format!("for _, {value} := range "));
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(" { ");
        writer.write(target_name);
        writer.write(&format!(" += {value} }}"));
        writer.newline();
        writer.writeln("}");
        return Ok(true);
    }

    Ok(false)
}

/// The Go text of a list place the expression forms of `remove_first` and
/// `remove_last` can reassign: a local, or a field chain rooted at a local or
/// the receiver (`xs`, `self.items`, `a.b.items`). Any other receiver (an
/// element, a call result) has no place to shrink, so those forms decline.
fn addressable_list_place(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
) -> Result<Option<String>, CodegenError> {
    fn rooted_at_binding(expr: &HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Path(_) => true,
            HirExpressionKind::Field(object, _) => rooted_at_binding(object),
            _ => false,
        }
    }
    match &receiver.kind {
        HirExpressionKind::Path(def_id) => Ok(Some(codegen.place_name(*def_id))),
        HirExpressionKind::Field(..) if rooted_at_binding(receiver) => {
            let mut scratch = CodeWriter::new();
            generate_expr(codegen, receiver, &mut scratch)?;
            Ok(Some(scratch.finish()))
        }
        _ => Ok(None),
    }
}

/// `⊔` / `⊓` on a sized number (`x ⊔ lo` is `x.maximus(lo)`): Go has no method
/// on `float64`/`int32`, so a float is `math.Max`/`math.Min` (IEEE 754-2019
/// `maximum`/`minimum`, the runner's definition: a NaN operand propagates and
/// `-0` orders below `+0`; `f32` rounds through `float64`, which is exact) and
/// an integer is a compare-and-select at its own Go type. Returns `false` for
/// widths with no plain Go carrier so the caller's default path decides.
fn try_generate_sized_extremum(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    recv_ty: radix_types::TypeId,
    (family, width): (Primitive, radix_types::NumericWidth),
    method_name: &str,
    operand: &HirExpression,
    result_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    use radix_types::NumericWidth as W;
    let is_max = method_intrinsic(method_name) == Some(IntrinsicId::Maximum);
    if family == Primitive::Float {
        let narrow = match width {
            W::F64 => false,
            W::F32 => true,
            _ => return Ok(false),
        };
        let (open, close) = if narrow {
            ("float32(math.", ")))")
        } else {
            ("math.", ")")
        };
        writer.write(open);
        writer.write(if is_max { "Max(" } else { "Min(" });
        if narrow {
            writer.write("float64(");
        }
        generate_narrowed_use_expr(codegen, receiver, writer)?;
        writer.write(if narrow { "), float64(" } else { ", " });
        generate_expr_for_go_type(codegen, operand, recv_ty, writer)?;
        writer.write(close);
        return Ok(true);
    }
    if family != Primitive::Int || matches!(width, W::Inf) {
        return Ok(false);
    }
    // The helper computes at the call's joined width (the semantic result of
    // an extremum is the plain-width join arithmetic uses, so a wider operand
    // widens the helper instead of narrowing into the receiver's cell), never
    // at the receiver's cell. The transitional `Int == Signed == i64` equality
    // puts a plain-`int` receiver or operand beside a worded result, whose Go
    // carriers differ, so both sides coerce to the one carrier.
    let carrier_ty = result_ty
        .filter(
            |ty| match normalize_receiver_type(codegen.types.get(*ty), codegen.types) {
                Type::Primitive(Primitive::Int) => true,
                Type::SizedNumeric(Primitive::Int, result_width) => {
                    !result_width.is_decimal() && *result_width != W::Inf
                }
                _ => false,
            },
        )
        .unwrap_or(recv_ty);
    if super::inf::big_int_width(codegen, carrier_ty).is_some() {
        let helper = if is_max {
            &radix_codegen_shared::runtime_api::INF_MAX
        } else {
            &radix_codegen_shared::runtime_api::INF_MIN
        };
        writer.write(&format!("{}(", codegen.rt_helper(helper)?));
        super::inf::write_operand(codegen, receiver, writer)?;
        writer.write(", ");
        super::inf::write_operand(codegen, operand, writer)?;
        writer.write(")");
        return Ok(true);
    }
    let go_ty = types::type_to_go(codegen, carrier_ty)?;
    writer.write("func() ");
    writer.write(&go_ty);
    writer.write(" { left := ");
    writer.write(&go_ty);
    writer.write("(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(")");
    writer.write("; right := ");
    generate_expr_for_go_type(codegen, operand, carrier_ty, writer)?;
    writer.write(if is_max {
        "; if left > right { return left }; return right }()"
    } else {
        "; if left < right { return left }; return right }()"
    });
    Ok(true)
}

#[cfg(test)]
#[path = "extremum_carrier_emit_test.rs"]
mod extremum_carrier_emit_test;

#[cfg(test)]
#[path = "bounded_list_shrink_emit_test.rs"]
mod bounded_list_shrink_emit_test;

#[cfg(test)]
#[path = "method_intrinsic_test.rs"]
mod method_intrinsic_test;
