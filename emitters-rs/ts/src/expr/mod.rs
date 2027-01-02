//! Expression emission for the TypeScript backend.
//!
//! This file is the expression half of the HIR-to-TypeScript boundary. It
//! assumes semantic analysis has already resolved names, assigned HIR types,
//! and rejected source programs that cannot be represented safely. The emitter's
//! job is therefore not to re-typecheck Faber, but to use those types when
//! choosing TypeScript spellings for expressions and standard-library calls.
//!
//! LOWERING POLICY
//! ===============
//! Expressions are emitted directly when TypeScript has a matching expression
//! form. Faber constructs that carry statement-like control flow, such as block
//! expressions, `si` branches, loops, and assertions, are wrapped in
//! IIFEs so they can still appear where HIR expects an expression value. The
//! statement emitter owns block layout; this module only decides when an
//! expression needs that block machinery.
//!
//! TARGET TRADE-OFFS
//! =================
//! - `nihil` becomes `null`, while optional access uses TypeScript optional
//!   chaining and null checks use loose `== null`/`!= null` intentionally so
//!   both JavaScript nullish sentinels behave as Faber optional values. At a
//!   target-native call (`import ts "..." let x`, named or namespace), an absent
//!   argument crosses as `undefined` so the callee's JavaScript defaults and
//!   `=== undefined` checks observe the absence it meant; a deliberate JavaScript
//!   `null` distinct from absence cannot be passed directly (one Faber `none`).
//!   A foreign result is not wrapped: nullish comparison already accepts both
//!   sentinels.
//! - `list`, `text`, `tabula`, and other compiler-owned intrinsics lower to
//!   native TypeScript collection APIs (`Map`, `Set`, arrays) when receiver
//!   types prove the surface. Unknown methods fall back to direct calls instead
//!   of guessing a collection protocol.
//! - Unsupported HIR nodes return `CodegenError`; generated TypeScript should
//!   not silently stand in for compiler states that earlier phases failed to
//!   normalize.

use crate::block_transfer::Destination;
use crate::module::TsCodegen;
use crate::stmt;
use crate::text_literal::{ts_string_literal, ts_text_literal};
use crate::types;
use handroll::FxHashSet;
use radix_codegen_shared::conversio_arm::{conversio_arm_begin, conversio_arm_mark_fallback};
use radix_codegen_shared::hygiene;
use radix_codegen_shared::names::MissingDefError;
use radix_codegen_shared::runtime_api::{
    DEC_ADD, DEC_CMP, DEC_DIV, DEC_F64, DEC_FLOAT_CMP, DEC_FMT, DEC_FMT_LIST, DEC_INT, DEC_MUL,
    DEC_NEG, DEC_OF, DEC_PARSE, DEC_REM, DEC_SQRT, DEC_STORE, DEC_SUB, DEC_TO_INT, DEC_TRY_PARSE,
    DEC_TRY_STORE, DUP_DUPLICATE, EXACT_CMP, ORDER_COMPARE, ORDER_TEXT_COMPARE, REGEX_ESCAPE,
    REGEX_REGEX,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirCatch, HirConversionTarget,
    HirExpression, HirExpressionKind, HirForMode, HirFunction, HirLiteral, HirLocal, HirMatchArm,
    HirModule, HirObjectKey, HirOptionalChainKind, HirParam, HirPattern, HirRangeKind, HirUnOp,
};
use radix_lexer::Symbol;
use radix_types::numeric_width::checked_integer_conversio;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const INSTANT_FROM_EPOCH: &str = "instans.Instans.fromEpoch(";

fn dynamic_integer_literal_fits(ty: &Type, value: u64) -> bool {
    let width = match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => NumericWidth::I64,
        Type::Primitive(Primitive::Unsigned) => NumericWidth::U64,
        Type::SizedNumeric(Primitive::Int | Primitive::Signed | Primitive::Unsigned, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => *width,
        // An admitted 64-bit ranged literal keeps its exact digits as a bigint.
        Type::RangedInt { width, .. } if crate::types::is_bigint_word(*width) => *width,
        _ => return false,
    };
    width
        .integer_range()
        .is_some_and(|(_, upper)| i128::from(value) <= upper)
}

/// Emit a failable call as a `Result` whose failure has passed through the
/// selected declaration-owned conversion row. The raw call is temporarily
/// marked as a result position so its own failure is not unwrapped before the
/// row can read it.
fn generate_converted_failable_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    row: DefId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let error = codegen.converted_call_error_expr(row, "__r.error")?;
    codegen.note_result_namespace();
    writer.write("((__r: result.Result<any, any>) => __r.ok ? { ok: true as const, value: __r.value } : { ok: false as const, error: ");
    writer.write(&error);
    writer.write(" })(");

    let mut raw = expr.clone();
    match &mut raw.kind {
        HirExpressionKind::Call(_, _, _, conversion)
        | HirExpressionKind::MethodCall(_, _, _, _, conversion) => *conversion = None,
        _ => return Err(crate::error_conversion::unsupported_error_conversion()),
    }
    let was_result_call = codegen.is_result_call(expr);
    codegen.mark_result_call(expr);
    let result = generate_expr(codegen, &raw, writer);
    if !was_result_call {
        codegen.unmark_result_call(expr);
    }
    result?;
    writer.write(")");
    Ok(())
}

/// E3 lane inventory: unsupported-with-diagnostic for a conversion attached
/// to a call that is not a failable call at a propagation boundary.
fn unsupported_error_conversion() -> CodegenError {
    crate::error_conversion::unsupported_error_conversion()
}

/// The report text of a failed `at` read; it is the text the MIR lowering
/// reports (`diagnostic_at_out_of_range` in `radix-module`), so a handler sees
/// the same failure on the runner and on TypeScript (need 65f5bb07).
const AT_OUT_OF_RANGE: &str = "at: index out of range or key missing";

/// Which receiver an `at` read (la `apud`) is over.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AtReadKind {
    List,
    Map,
    Text,
    /// A bounded text or bytes receiver: refused by name.
    Unsupported,
}

/// need 7797c432: the checked list window method a failable call takes
/// through the same seam as the `at` read (need 65f5bb07).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TrimKind {
    Slice,
    TextSlice,
    Take,
    TakeLast,
    Drop,
}

/// The `at` read receiver kind of a receiver of type `ty`, if it is one.
pub(crate) fn at_read_kind_of(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<AtReadKind> {
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Array(_) | Type::BoundedArray { .. } => Some(AtReadKind::List),
        Type::Map(_, _) => Some(AtReadKind::Map),
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Some(AtReadKind::Text),
        Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
            Some(AtReadKind::Unsupported)
        }
        _ => None,
    }
}

/// need 65f5bb07: the receiver kind of an `at` read this emitter does not
/// lower is refused by name instead of printing a call to a member no carrier
/// defines.
fn unsupported_at_read() -> CodegenError {
    CodegenError::not_yet(
        "the failable `at` read (la `apud`) on this receiver is not emitted by TypeScript codegen"
            .to_owned(),
        vec![DiagnosticArg::new("issue", "ts_at_read_unsupported")],
    )
}

/// Emit `c.at(i)` as the checked `result.Result` carrier the failable tensor
/// `accipeChecked` returns, so a `fac`/`cape` handler, a `⊥` default and a
/// `⇥` channel take it through the existing failable machinery.
fn write_at_checked(
    codegen: &TsCodegen<'_>,
    kind: AtReadKind,
    receiver: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.note_result_namespace();
    let fail = format!("{{ ok: false, error: {AT_OUT_OF_RANGE:?} }}");
    match kind {
        AtReadKind::List => writer.write(&format!(
            "((src: any[], i: number): result.Result<any, string> => i >= 0 && i < src.length ? {{ ok: true, value: src[i] }} : {fail})("
        )),
        AtReadKind::Text => writer.write(&format!(
            "((src: string, i: number): result.Result<any, string> => {{ const cs = Array.from(src); return i >= 0 && i < cs.length ? {{ ok: true, value: cs[i] }} : {fail}; }})("
        )),
        AtReadKind::Map => writer.write(&format!(
            "((src: Map<any, any>, k: any): result.Result<any, string> => src.has(k) ? {{ ok: true, value: src.get(k) }} : {fail})("
        )),
        AtReadKind::Unsupported => return Err(unsupported_at_read()),
    }
    generate_expr(codegen, receiver, writer)?;
    writer.write(", ");
    if kind == AtReadKind::Map {
        write_map_key_arg(codegen, index, writer)?;
    } else {
        write_array_index(codegen, index, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// need 7797c432: emit a failable list window call as the checked
/// `result.Result` carrier, the way [`write_at_checked`] does for `at`.
/// Ruling (operator 2026-10-17, Q3): slice/take 'report on the error channel,
/// the way `at` does'; the fault 'carries the requested bounds or count and
/// the list length as data, no message text' — kind plus digits in a JS
/// template literal, mirroring the MIR helper `FormatString("slice_out_of_range
/// § § §", start, end, len)` in `radix-mir-lower/src/lower/runtime.rs` ~5532.
fn write_trim_checked(
    codegen: &TsCodegen<'_>,
    kind: TrimKind,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.note_result_namespace();
    match kind {
        TrimKind::Slice => writer.write(
            "((src: any[], lo: number, hi: number): result.Result<any[], string> => 0 <= lo && lo <= hi && hi <= src.length ? { ok: true, value: src.slice(lo, hi) } : { ok: false, error: `slice_out_of_range ${lo} ${hi} ${src.length}` })(",
        ),
        TrimKind::TextSlice => writer.write(
            "((src: string, lo: number, hi: number): result.Result<string, string> => { const cs = Array.from(src); return 0 <= lo && lo <= hi && hi <= cs.length ? { ok: true, value: cs.slice(lo, hi).join(\"\") } : { ok: false, error: `slice_out_of_range ${lo} ${hi} ${cs.length}` }; })(",
        ),
        TrimKind::Take => writer.write(
            "((src: any[], n: number): result.Result<any[], string> => 0 <= n && n <= src.length ? { ok: true, value: src.slice(0, n) } : { ok: false, error: `take_out_of_range ${n} ${src.length}` })(",
        ),
        TrimKind::TakeLast => writer.write(
            "((src: any[], n: number): result.Result<any[], string> => 0 <= n && n <= src.length ? { ok: true, value: src.slice(src.length - n) } : { ok: false, error: `take_last_out_of_range ${n} ${src.length}` })(",
        ),
        TrimKind::Drop => writer.write(
            "((src: any[], n: number): result.Result<any[], string> => 0 <= n && n <= src.length ? { ok: true, value: src.slice(n) } : { ok: false, error: `drop_out_of_range ${n} ${src.length}` })(",
        ),
    }
    generate_expr(codegen, receiver, writer)?;
    for arg in args {
        writer.write(", ");
        write_array_index(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// D17.8: unwrap an unhandled failable call directly in `main`; a failure
/// raises the runner's trap with the abort class of its error text, the way a
/// failed bare conversion raises.
pub(crate) const UNWRAP_UNHANDLED_CALL: &str = "(<T>(r: result.Result<T, any>): T => { if (!r.ok) { const t = typeof r.error === \"string\" ? r.error : JSON.stringify(r.error); throw __faberRaise(t, __faberAbortClass(t), false); } return r.value; })";

/// Open the site wrapper around a failable call consumed at its own expression
/// site. The caller writes the call and then closes the wrapper with
/// [`write_failable_unwrap_close`] when either flag is set.
///
/// D17.8: an unwrapped unhandled call's failure is a throw and its success
/// value is the call's value. Off a result position, the failure leaves
/// through the enclosing region's `catch` as its own error result.
fn write_failable_unwrap_open(
    codegen: &TsCodegen<'_>,
    unwrap: bool,
    nested: bool,
    writer: &mut CodeWriter,
) {
    if unwrap {
        codegen.note_result_namespace();
        writer.write(UNWRAP_UNHANDLED_CALL);
        writer.write("(");
    } else if nested {
        codegen.note_result_namespace();
        writer.write(crate::failable::UNWRAP_NESTED_CALL);
        writer.write("(");
    }
}

/// Close the wrapper opened by [`write_failable_unwrap_open`].
fn write_failable_unwrap_close(unwrap: bool, nested: bool, writer: &mut CodeWriter) {
    if unwrap || nested {
        writer.write(")");
    }
}

// ── expression dispatch ───────────────────────────────────────────────────

/// Runs `emit` for the body of a closure the backend writes itself (a sort
/// key, a reduction term, a first-match predicate). Inside a failable function
/// the body is its own failure frame: its `redde` is a plain value, never
/// wrapped in the enclosing function's result carrier.
pub(super) fn in_body_closure(
    codegen: &TsCodegen<'_>,
    emit: impl FnOnce() -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if codegen.current_err_ty().is_none() {
        return emit();
    }
    let was_main = codegen.replace_in_main_frame(false);
    let frame = codegen.enter_closure();
    let result = emit();
    codegen.leave_closure(&frame);
    codegen.replace_in_main_frame(was_main);
    result
}

/// Emits one typed HIR expression as TypeScript expression text.
///
/// The [`TsCodegen`] context carries the unit's shared [`TypeTable`], allowing
/// expression emission to choose target-specific spellings for collections,
/// option-like accesses, casts, and empty literals without reconstructing
/// types. Errors are reserved for HIR surfaces this backend does not yet
/// support; ordinary source diagnostics should have been produced before
/// codegen.
///
/// # Errors
///
/// Returns [`CodegenError`] when the HIR node uses a surface this backend does
/// not support.
pub fn generate_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::PointConstruct { .. } | HirExpressionKind::SpaceSpecialize { .. } => {
            return Err(radix_codegen_shared::space_loop_unsupported(
                radix_target::Target::HirTypeScript,
            ));
        }
        HirExpressionKind::Path(def_id) => {
            if let Some(narrowed) = codegen.arm_narrow_cast(*def_id) {
                // A later write in this arm targets the original binding, so the
                // read is a cast of that binding rather than a `const` shadow.
                writer.write("(");
                writer.write(codegen.resolve_expr_def(*def_id));
                writer.write(" as ");
                writer.write(&narrowed);
                writer.write(")");
            } else if codegen.is_gpu_builtin(*def_id) {
                write_gpu_builtin_placeholder(codegen, *def_id, writer);
            } else if let Some(qualified) = codegen.qualified_ref(*def_id) {
                // Imported member reached by a bare path (e.g. an imported
                // struct's constructor): qualify through its namespace binding.
                writer.write(&qualified);
            } else if let Some(status) = codegen.frame_status_value(*def_id) {
                // `status.done` is a runtime singleton. The frame helper does
                // not declare the variant, so a bare `done` is TS2304.
                writer.write(&codegen.runtime_helper(status));
            } else {
                writer.write(codegen.resolve_expr_def(*def_id));
            }
        }
        HirExpressionKind::Literal(lit) => match (
            lit,
            expr.ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen)),
        ) {
            // An `f32` literal is the nearest single-precision value.
            (
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
                Some(Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)),
            ) => {
                #[allow(clippy::cast_possible_truncation)]
                let single = f64::from(*value as f32);
                writer.write(&ts_float_literal(single));
            }
            (HirLiteral::JsonValue(value), Some(Type::Map(key_ty, value_ty))) => {
                write_json_map_literal(codegen, *key_ty, *value_ty, value, writer)?;
            }
            // 64-bit integer cells use the split carrier: literals inside the
            // safe range stay numbers and larger admitted values are exact BigInts.
            (HirLiteral::Int(value), Some(ty))
                if *value > exact::MAX_SAFE.unsigned_abs()
                    && dynamic_integer_literal_fits(ty, *value) =>
            {
                writer.write(&format!("{value}n"));
            }
            // A b64 cell remains a fixed bigint carrier.
            (HirLiteral::Int(value), Some(Type::Bits(radix_types::BitsWidth::B64))) => {
                writer.write(&format!("{value}n"));
            }
            // inf-delivery ruling 46: a literal in an `inf` (or `inf ∪ none`)
            // slot is a `bigint` literal of any size.
            (HirLiteral::Int(value), _)
                if expr
                    .ty
                    .is_some_and(|ty| inf::is_inf_or_nullable_inf(codegen.types, ty)) =>
            {
                writer.write(&format!("{value}n"));
            }
            (HirLiteral::Int(value), Some(Type::Primitive(Primitive::Decimal))) => {
                let carrier = radix_codegen_shared::decimal::decimal_text_to_carrier(
                    &value.to_string(),
                    radix_types::NumericWidth::D64,
                )
                .ok_or_else(|| CodegenError {
                    message: "decimal literal carrier is outside the declared width".to_owned(),
                    args: Vec::new(),
                })?;
                writer.write(&format!("{carrier}n"));
            }
            (HirLiteral::FloatText { text, .. }, Some(Type::Primitive(Primitive::Decimal))) => {
                write_decimal_literal_ts(codegen, *text, radix_types::NumericWidth::D64, writer)?;
            }
            (HirLiteral::Int(value), Some(Type::SizedNumeric(Primitive::Int, width)))
                if width.is_decimal() =>
            {
                let carrier = radix_codegen_shared::decimal::decimal_text_to_carrier(
                    &value.to_string(),
                    *width,
                )
                .ok_or_else(|| CodegenError {
                    message: "decimal literal carrier is outside the declared width".to_owned(),
                    args: Vec::new(),
                })?;
                writer.write(&format!("{carrier}n"));
            }
            // decimal-widths D5: a decimal-typed literal emits the scaled
            // carrier constant (`bigint` for d64).
            (
                HirLiteral::FloatText { text, .. },
                Some(Type::SizedNumeric(Primitive::Int, width)),
            ) if width.is_decimal() => {
                write_decimal_literal_ts(codegen, *text, *width, writer)?;
            }
            // Values assigned to non-dynamic integer types retain the legacy
            // fail-closed behavior when a literal cannot fit the number carrier.
            (HirLiteral::Int(value), ty)
                if *value > exact::MAX_SAFE.unsigned_abs()
                    && !ty.is_some_and(|ty| {
                        matches!(
                            crate::expr::exact::peel(ty, codegen.types),
                            Type::Primitive(Primitive::Float)
                                | Type::SizedNumeric(Primitive::Float, _)
                        )
                    }) =>
            {
                exact::write_literal_overflow(codegen, *value, writer);
            }
            _ => write_literal(codegen, lit, writer)?,
        },
        HirExpressionKind::Binary(op, lhs, rhs) => {
            generate_binary_expr(codegen, expr, *op, lhs, rhs, true, writer)?;
        }
        HirExpressionKind::Unary(op, operand) => {
            if pages::try_generate_unary(codegen, *op, operand, writer)? {
                return Ok(());
            }
            if bits::try_generate_unary(codegen, *op, operand, writer)? {
                return Ok(());
            }
            if register_lift::try_generate_unary(codegen, expr, *op, operand, writer)? {
                return Ok(());
            }
            if tensor_lift::try_generate_unary(codegen, expr, *op, operand, writer)? {
                return Ok(());
            }
            if exact::try_generate_exact(codegen, expr, writer)? {
                return Ok(());
            }
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                && modular_expr_width(operand, codegen).is_some()
            {
                write_modular_unary(codegen, *op, operand, writer)?;
                return Ok(());
            }
            // `-list` / `non list` lift per element, one operator per lane.
            if matches!(op, HirUnOp::Neg | HirUnOp::Not)
                && operand.ty.is_some_and(|ty| {
                    is_list_family_type(normalize_receiver_type(codegen.types.get(ty), codegen))
                })
            {
                let token = match op {
                    HirUnOp::Neg => "-",
                    _ => "!",
                };
                writer.write("((xs: any): any[] => { if (!Array.isArray(xs)) throw __faberRaise(\"list elementwise operand mismatch\",70,false); return xs.map((value: any) => ");
                writer.write(token);
                writer.write(" value); })(");
                generate_expr(codegen, operand, writer)?;
                writer.write(")");
                return Ok(());
            }
            write_unary_expr(codegen, *op, operand, writer)?;
        }
        HirExpressionKind::Call(callee, type_args, args, _) => {
            // `a?.m(x)` short-circuits on the Faber `none` sentinel: the
            // object is bound once, a `null` object yields `null` without
            // evaluating the arguments, and a present object calls the
            // member — exactly the runner's optional call row.
            if let HirExpressionKind::OptionalChain(object, HirOptionalChainKind::Member(field)) =
                &callee.kind
            {
                if stmt::write_mut_arg_optional_member_call(
                    codegen, expr, object, *field, args, writer,
                )? {
                    return Ok(());
                }
                writer.write("((__o: any) => __o === null ? null : __o.");
                writer.write(codegen.resolve_symbol(*field));
                writer.write("(");
                write_expr_args(codegen, args, writer)?;
                writer.write("))(");
                generate_expr(codegen, object, writer)?;
                writer.write(")");
                return Ok(());
            }
            // A `mut` argument needs a box the callee syncs into; the wrapper
            // works in statement and expression position alike.
            if crate::stmt::write_mut_arg_call_expr(codegen, expr, writer)? {
                return Ok(());
            }
            if let Some(row) = crate::error_conversion::call_conversion(expr) {
                if !codegen.is_direct_failable_call(expr) {
                    return Err(unsupported_error_conversion());
                }
                let failable = codegen.is_direct_failable_call(expr);
                let unwrap =
                    codegen.unhandled_call_throws() && failable && !codegen.is_result_call(expr);
                let nested = !unwrap && failable && codegen.nested_failable_unwrap(expr)?;
                write_failable_unwrap_open(codegen, unwrap, nested, writer);
                generate_converted_failable_call(codegen, expr, row, writer)?;
                write_failable_unwrap_close(unwrap, nested, writer);
                return Ok(());
            }
            if try_generate_intrinsic_call(codegen, callee, args, writer)? {
                return Ok(());
            }
            if try_generate_variant_call(codegen, callee, args, writer)? {
                return Ok(());
            }
            if try_generate_spread_call(codegen, callee, args, writer)? {
                return Ok(());
            }
            let failable = codegen.is_direct_failable_call(expr);
            // A generator callee's value is the generator object itself: its
            // failure `Result` surfaces only when the walk completes, so the
            // result unwrap helpers never wrap it (the itera walk checks the
            // completed step's value instead).
            let is_generator_call = matches!(
                callee.kind,
                HirExpressionKind::Path(def_id) if codegen.is_generator_def(def_id)
            );
            let unwrap = !is_generator_call
                && codegen.unhandled_call_throws()
                && failable
                && !codegen.is_result_call(expr);
            let nested = !unwrap
                && !is_generator_call
                && failable
                && codegen.nested_failable_unwrap(expr)?;
            write_failable_unwrap_open(codegen, unwrap, nested, writer);
            if let Some(callable) = codegen.captured_callable(expr.id) {
                writer.write(&callable);
            } else {
                generate_expr(codegen, callee, writer)?;
            }
            writer.write("(");
            write_call_args_with_sizes(codegen, expr, callee, type_args, args, writer)?;
            writer.write(")");
            write_failable_unwrap_close(unwrap, nested, writer);
        }
        // In a module bound by a target-native import, an `ignotum` receiver
        // is the target's own value: the call prints verbatim. A namespace import
        // binding is a foreign call site, so its arguments cross the boundary
        // with Faber absence spelled `undefined`.
        HirExpressionKind::MethodCall(receiver, method, _, args, None)
            if codegen.target_bound && receiver_is_ignotum(codegen, receiver) =>
        {
            generate_expr(codegen, receiver, writer)?;
            writer.write(".");
            writer.write(codegen.resolve_symbol(*method));
            writer.write("(");
            if matches!(&receiver.kind, HirExpressionKind::Path(def)
                if codegen.is_target_import_binding(*def))
            {
                write_target_import_args(codegen, args, writer)?;
            } else {
                write_expr_args(codegen, args, writer)?;
            }
            writer.write(")");
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
            if try_generate_norma_time_method_call(codegen, receiver, *method, args, writer)? {
                return Ok(());
            }
            // A local parameter may shadow an import binding while its spelling still
            // identifies a namespace export (`shape.numel(shape)`). Emit the call through
            // the import binding; the local binding's target spelling would otherwise
            // make it a member access on the shadowing value.
            let shadow_receiver;
            let typed_receiver;
            let receiver = if let HirExpressionKind::Path(binding) = &receiver.kind {
                if let Some(import_def) = codegen.shadowed_namespace_call(*binding, *method) {
                    shadow_receiver = HirExpression {
                        id: receiver.id,
                        kind: HirExpressionKind::Path(import_def),
                        ty: None,
                        span: receiver.span,
                    };
                    &shadow_receiver
                } else if receiver.ty.is_none()
                    && let Some(ty) = codegen.binding_declared_type(*binding)
                {
                    // The checker resolves an untyped receiver through its
                    // binding's declared type; intrinsic lowering needs that
                    // type to pick the member (a `lista` `longitudo` lowers to
                    // `.length`, never to a target method of that spelling).
                    typed_receiver = HirExpression {
                        id: receiver.id,
                        kind: HirExpressionKind::Path(*binding),
                        ty: Some(ty),
                        span: receiver.span,
                    };
                    &typed_receiver
                } else {
                    receiver
                }
            } else {
                receiver
            };
            // A `mut` argument needs a box the callee syncs into; the wrapper
            // works in statement and expression position alike.
            if crate::stmt::write_mut_arg_call_expr(codegen, expr, writer)? {
                return Ok(());
            }
            if let Some(row) = crate::error_conversion::call_conversion(expr) {
                if !codegen.is_failable_method_call(receiver, *method) {
                    return Err(unsupported_error_conversion());
                }
                let failable = codegen.is_failable_method_call(receiver, *method);
                let unwrap =
                    codegen.unhandled_call_throws() && failable && !codegen.is_result_call(expr);
                let nested = !unwrap && failable && codegen.nested_failable_unwrap(expr)?;
                write_failable_unwrap_open(codegen, unwrap, nested, writer);
                generate_converted_failable_call(codegen, expr, row, writer)?;
                write_failable_unwrap_close(unwrap, nested, writer);
                return Ok(());
            }
            let at_kind = codegen.at_read_kind(receiver.ty, *method);
            if at_kind == Some(AtReadKind::Unsupported) {
                return Err(unsupported_at_read());
            }
            // need 7797c432: a list window takes the checked carrier below,
            // beside the `at` read, so the failable seam unwraps it. A text
            // window takes the same carrier; an bytes `sectio` still trims.
            let trim_kind = codegen.trim_kind(receiver.ty, *method);
            if try_generate_matrix_method(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if try_generate_matrix_matmul(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if tensor_lift::try_generate_matmul(
                codegen,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if register_lift::try_generate_method(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if tensor_lift::try_generate_equality_mask(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if register_lift::try_generate_extremum(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if tensor_lift::try_generate_extremum(
                codegen,
                expr,
                codegen.resolve_symbol(*method),
                receiver,
                args,
                writer,
            )? {
                return Ok(());
            }
            if exact::try_generate_exact(codegen, expr, writer)? {
                return Ok(());
            }
            if trim_kind.is_none()
                && try_generate_translated_method_call(
                    codegen, expr, receiver, *method, type_args, args, writer,
                )?
            {
                return Ok(());
            }
            if try_generate_limes_call(codegen, receiver, *method, type_args, writer)? {
                return Ok(());
            }
            if let [other] = args.as_slice()
                && is_ordering_bound_call(codegen, receiver, *method)
            {
                // D1.4: a built-in witness has no `compare` member; the
                // helper supplies it and defers to a genus's own method.
                writer.write(&codegen.runtime_helper(&ORDER_COMPARE));
                writer.write("(");
                generate_expr(codegen, receiver, writer)?;
                writer.write(", ");
                generate_expr(codegen, &other.expr, writer)?;
                writer.write(")");
                return Ok(());
            }
            // A numeric literal or a negation cannot take a member directly:
            // `2.potentia(3)` is a syntax error and `-2.m()` binds `-` last.
            let parenthesize = matches!(
                receiver.kind,
                HirExpressionKind::Literal(
                    HirLiteral::Int(_)
                        | HirLiteral::Infinity
                        | HirLiteral::NaN
                        | HirLiteral::Float(_)
                        | HirLiteral::FloatText { .. },
                ) | HirExpressionKind::Unary(HirUnOp::Neg, _)
            );
            if parenthesize && codegen.captured_callable(expr.id).is_none() {
                writer.write("(");
            }
            let failable_method = codegen.is_failable_method_call(receiver, *method);
            // A tensor `accipe` / `ponde` with no handler and no `⇥` channel is
            // statically in range (the analyzer rejects the rest): the checked
            // carrier call unwraps at the spot and throws, which cannot fire.
            let failable_tensor = codegen.is_failable_tensor_method_call(receiver.ty, *method);
            let failable_at = at_kind.is_some();
            let failable_float_round = codegen.is_failable_float_round_call(receiver.ty, *method);
            let foreign_receiver = matches!(&receiver.kind, HirExpressionKind::Path(def)
                if codegen.is_target_import_binding(*def));
            let unwrap = (codegen.unhandled_call_throws()
                || ((failable_tensor
                    || failable_at
                    || trim_kind.is_some()
                    || failable_float_round)
                    && codegen.current_err_ty().is_none()))
                && failable_method
                && !codegen.is_result_call(expr);
            let nested = !unwrap && failable_method && codegen.nested_failable_unwrap(expr)?;
            write_failable_unwrap_open(codegen, unwrap, nested, writer);
            if let Some(kind) = trim_kind {
                write_trim_checked(codegen, kind, receiver, args, writer)?;
            } else if let (Some(kind), [index]) = (at_kind, args.as_slice()) {
                write_at_checked(codegen, kind, receiver, &index.expr, writer)?;
            } else {
                if let Some(callable) = codegen.captured_callable(expr.id) {
                    writer.write(&callable);
                } else {
                    generate_expr(codegen, receiver, writer)?;
                    if parenthesize {
                        writer.write(")");
                    }
                    writer.write(".");
                    writer.write(&codegen.receiver_method_name(receiver.ty, *method));
                    if failable_tensor {
                        writer.write("Checked");
                    }
                }
                writer.write("(");
                if is_tensor_expr(receiver, codegen) {
                    write_tensor_method_args(codegen, expr, args, writer)?;
                } else if codegen.external_policy_params(receiver, *method).is_some()
                    || codegen.external_size_params(receiver, *method).is_some()
                    || codegen
                        .external_word_policy_params_for_receiver(receiver, *method)
                        .is_some()
                {
                    // Runtime arguments precede value parameters: sizes, edge policies,
                    // then word policies.
                    write_external_runtime_method_args(
                        codegen,
                        expr,
                        type_args,
                        codegen.external_size_params(receiver, *method),
                        codegen.external_policy_params(receiver, *method),
                        codegen.external_word_policy_params_for_receiver(receiver, *method),
                        args,
                        writer,
                    )?;
                } else if foreign_receiver {
                    write_target_import_args(codegen, args, writer)?;
                } else {
                    write_expr_args(codegen, args, writer)?;
                }
                writer.write(")");
            }
            write_failable_unwrap_close(unwrap, nested, writer);
        }
        HirExpressionKind::Field(object, field) => {
            write_field_expr(codegen, object, *field, writer)?;
        }
        HirExpressionKind::Index(object, index) => {
            write_index_expr(codegen, expr, object, index, writer)?;
        }
        HirExpressionKind::OptionalChain(object, chain) => {
            if let HirOptionalChainKind::Call(args) = chain
                && stmt::write_mut_arg_optional_chain_expr(codegen, expr, object, args, writer)?
            {
                return Ok(());
            }
            writer.write(
                "((__faberOptional: any) => __faberOptional == null ? null : __faberOptional",
            );
            match chain {
                HirOptionalChainKind::Member(field) => {
                    writer.write(".");
                    writer.write(codegen.resolve_symbol(*field));
                }
                HirOptionalChainKind::Index(index) if optional_receiver_is_map(codegen, object) => {
                    // WHY: a tabula is a `Map`; property access would read
                    // the object, not the entries. An absent key is none.
                    writer.write(".get(");
                    write_map_key_arg(codegen, index, writer)?;
                    writer.write(") ?? null");
                }
                HirOptionalChainKind::Index(index) => {
                    writer.write("[");
                    write_bracket_index(codegen, index, writer)?;
                    writer.write("]");
                }
                HirOptionalChainKind::Call(args) => {
                    writer.write("(");
                    write_expr_args(codegen, args, writer)?;
                    writer.write(")");
                }
            }
            writer.write(")(");
            generate_expr(codegen, object, writer)?;
            writer.write(")");
        }
        HirExpressionKind::NonNull(object, chain) => {
            // The runner's assert unwrap aborts on `nihil` (`unwrap of
            // nihil`), while TypeScript's own `!` erases without checking, so
            // the object is bound once and tested before the chain reads it.
            // The throwing arm's type is `never`, so the union collapses and
            // no `!` assertion is needed on the chain.
            writer.write("(((");
            generate_expr(codegen, object, writer)?;
            writer.write(") ?? (() => { throw __faberRaise(\"unwrap of none\", __faberAbortClass(\"unwrap of none\"), true); })())");
            // Control flow may have narrowed the object to `null` (a `nihil`
            // initializer), which would collapse the union to `never` and
            // reject the chain read (TS2339); the chain reads the peeled
            // non-null type, so the unwrap spells it explicitly.
            if let Some(ty) = object.ty
                && let Type::Option(inner) = codegen.types.get(ty)
                && let Ok(text) = types::type_to_ts(codegen, *inner)
            {
                writer.write(" as ");
                writer.write(&text);
            }
            writer.write(")");
            match chain {
                radix_hir::HirNonNullKind::Value => {}
                radix_hir::HirNonNullKind::Member(field) => {
                    writer.write(".");
                    writer.write(codegen.resolve_symbol(*field));
                }
                radix_hir::HirNonNullKind::Index(index) => {
                    writer.write("[");
                    write_bracket_index(codegen, index, writer)?;
                    writer.write("]");
                }
                radix_hir::HirNonNullKind::Call(args) => {
                    writer.write("(");
                    write_expr_args(codegen, args, writer)?;
                    writer.write(")");
                }
            }
        }
        HirExpressionKind::Assign(lhs, rhs) => {
            write_assign_expr(codegen, lhs, rhs, writer)?;
        }
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery,
            ..
        } => {
            write_conversion_assign_expr(
                codegen,
                expr,
                target,
                source,
                recovery.as_deref(),
                writer,
            )?;
        }

        HirExpressionKind::Array(elements) => {
            writer.write("[");
            for (idx, element) in elements.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                match element {
                    HirArrayElement::Expr(expr) => {
                        generate_expr_bare(codegen, expr, writer)?;
                    }
                    HirArrayElement::Spread(expr) => {
                        writer.write("...");
                        generate_expr(codegen, expr, writer)?;
                    }
                    HirArrayElement::Infer(_) => {
                        return Err(CodegenError {
                            message: "unresolved shape inference hole reached TypeScript codegen"
                                .to_owned(),
                            args: vec![DiagnosticArg::new(
                                "issue",
                                "ts_shape_inference_hole_unresolved",
                            )],
                        });
                    }
                }
            }
            writer.write("]");
        }
        HirExpressionKind::Empty => write_vacua_expr(codegen, expr, writer)?,
        HirExpressionKind::Struct(def_id, fields) => {
            let creo = write_creo_hook_open(codegen, *def_id, writer);
            writer.write("Object.assign(new ");
            writer.write(&struct_constructor_ts(codegen, expr, *def_id)?);
            writer.write("(), { ");
            for (idx, (name, value)) in fields.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                writer.write(codegen.resolve_symbol(*name));
                writer.write(": ");
                generate_expr_bare(codegen, value, writer)?;
            }
            writer.write(" })");
            write_creo_hook_close(creo, writer);
        }
        HirExpressionKind::Tuple(elements, _) => {
            writer.write("[");
            for (idx, element) in elements.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                generate_expr_bare(codegen, element, writer)?;
            }
            writer.write("]");
        }
        HirExpressionKind::FormatCall(template, args) => {
            write_scriptum_expr(codegen, codegen.resolve_symbol(*template), args, writer)?;
        }
        HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: inner,
        } => {
            // `b ← copy c`: deep duplicate, printed like a `copy` bind.
            writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
            writer.write("(");
            generate_expr_bare(codegen, inner, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Marked { marker, .. } => {
            return Err(CodegenError::not_yet(
                format!(
                    "value-side `{marker:?}` marker is only supported as `copy` on an assignment"
                ),
                Vec::new(),
            ));
        }
        HirExpressionKind::ReadLine => writer.write("stdin.readAll()"),
        HirExpressionKind::Panic(value) | HirExpressionKind::Throw(value) => {
            // An escaping `mori`/`iace` is the runner's abort, so the message
            // is bound once and raised with the abort wording and the class
            // its first word selects.
            writer.write("(() => { const r = globalThis.String(");
            generate_expr_bare(codegen, value, writer)?;
            writer.write("); throw __faberRaise(r, __faberAbortClass(r), true); })()");
        }
        HirExpressionKind::Closure(params, ret_ty, err_ty, body) => {
            let captured_binders = captured_mutable_loop_binders(codegen, params, body);
            if !captured_binders.is_empty() {
                writer.write("((");
                for (idx, (temp, name)) in captured_binders.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    writer.write(&format!("{temp}: typeof {name}"));
                }
                writer.write(") => { ");
                for (temp, name) in &captured_binders {
                    writer.write(&format!("let {name} = {temp}; "));
                }
                writer.write("return ");
            }
            let mut_boxes = crate::decl::mut_param_boxes(codegen, params);
            // The arrow is wrapped in its own parentheses: a call site
            // appends its arguments to the expression verbatim, and the bare
            // param list would otherwise read as the call's parens.
            writer.write("((");
            for (idx, param) in params.iter().enumerate() {
                if idx > 0 {
                    writer.write(", ");
                }
                if let Some(box_name) = crate::decl::mut_box_name(codegen, param) {
                    writer.write(&box_name);
                    writer.write(": Array<");
                    writer.write(&types::type_to_ts(codegen, param.ty)?);
                    writer.write(">");
                    continue;
                }
                writer.write(&codegen.binding_ident(param.def_id, param.name));
                if param.optional {
                    writer.write("?");
                }
                writer.write(": ");
                writer.write(&types::type_to_ts(codegen, param.ty)?);
            }
            writer.write(")");
            if let Some(err_ty) = err_ty {
                // A closure with its own `⇥` channel returns a `result.Result`,
                // exactly as a failable function does.
                codegen.note_result_namespace();
                writer.write(": ");
                match ret_ty {
                    Some(ret_ty) => writer.write(&format!(
                        "result.Result<{}, {}>",
                        types::type_to_ts(codegen, *ret_ty)?,
                        types::type_to_ts(codegen, *err_ty)?
                    )),
                    None => writer.write(&crate::failable::faber_result_any_type(
                        codegen,
                        Some(*err_ty),
                    )?),
                }
            } else if let Some(ret_ty) = ret_ty {
                writer.write(": ");
                writer.write(&types::type_to_ts(codegen, *ret_ty)?);
            }
            writer.write(" => ");
            let was_main = codegen.replace_in_main_frame(false);
            let frame = codegen.enter_closure();
            // A closure keeps the enclosing function's boxes active and adds
            // its own, so a write to an outer `mut` parameter still syncs.
            let mut merged_boxes = codegen.mut_boxes_snapshot();
            merged_boxes.extend(mut_boxes.iter().map(|(def, name)| (*def, name.clone())));
            let previous_mut_boxes = codegen.replace_mut_boxes(merged_boxes);
            let saved_carried = codegen.replace_carried_step(None);
            let body_result = if mut_boxes.is_empty() {
                if let Some(err_ty) = err_ty {
                    generate_failable_closure_body(codegen, body, *ret_ty, *err_ty, writer)
                } else {
                    generate_closure_body_expr(codegen, body, writer)
                }
            } else {
                emit_boxed_closure_body(codegen, params, &mut_boxes, *ret_ty, *err_ty, body, writer)
            };
            codegen.replace_carried_step(saved_carried);
            codegen.replace_mut_boxes(previous_mut_boxes);
            codegen.leave_closure(&frame);
            codegen.replace_in_main_frame(was_main);
            body_result?;
            writer.write(")");
            if !captured_binders.is_empty() {
                writer.write("; })(");
                for (idx, (_, name)) in captured_binders.iter().enumerate() {
                    if idx > 0 {
                        writer.write(", ");
                    }
                    writer.write(name);
                }
                writer.write(")");
            }
        }
        HirExpressionKind::LegacySuspend(_) => {
            // Error, not a refusal: retired legacy cede HIR must never reach codegen.
            return Err(CodegenError {
                message: "legacy context-dependent cede HIR is unsupported; source cede must lower to Yield and await forms must lower to distinct await operations".to_owned(),
                args: Vec::new(),
            });
        }
        HirExpressionKind::Yield(inner) => {
            writer.write("yield ");
            generate_expr(codegen, inner, writer)?;
        }
        HirExpressionKind::ReturnAwait(inner) | HirExpressionKind::Await(inner) => {
            let failable = inner
                .ty
                .is_some_and(|ty| matches!(codegen.types.get(ty), Type::PromiseFailable(_, _)));
            let unwrap =
                failable && codegen.unhandled_call_throws() && !codegen.is_result_call(expr);
            let nested = !unwrap && failable && codegen.nested_failable_unwrap(expr)?;
            write_failable_unwrap_open(codegen, unwrap, nested, writer);
            writer.write("await ");
            generate_expr(codegen, inner, writer)?;
            write_failable_unwrap_close(unwrap, nested, writer);
        }
        HirExpressionKind::Ascribe {
            source,
            target,
            entries,
        } => match codegen.types.get(*target) {
            Type::Record(fields) => {
                write_record_literal(codegen, fields, entries.as_deref(), expr.id.0, writer)?;
            }
            // An explicitly parameterised constructor (`Cista<int> { … }`)
            // carries the applied struct as the cast target; with object
            // entries it is the same construction as the struct arm.
            Type::Struct(_) | Type::Applied(..)
                if verte_struct_target(codegen, *target, entries.is_some()).is_some() =>
            {
                let struct_ty =
                    verte_struct_target(codegen, *target, entries.is_some()).unwrap_or(*target);
                // Copy-with-changes (`Genus { … } ex source`, D15.1): the
                // overrides object is the arrow's argument so it evaluates
                // before the source, in Faber source order; `Object.assign`
                // copies the source's fields shallowly, then the overrides.
                let update_source = entries.as_deref().and_then(|entries| {
                    entries.iter().find_map(|field| match &field.key {
                        HirObjectKey::Spread(source) => Some(source),
                        _ => None,
                    })
                });
                let overrides = codegen.temp_name('t', expr.id.0);
                let creo = match codegen.types.get(struct_ty) {
                    Type::Struct(def_id) => write_creo_hook_open(codegen, *def_id, writer),
                    _ => false,
                };
                // `from` takes VALUES (need 38a83ac8, rule 5): every inherited
                // collection or object field is duplicated, so the source is
                // bound once (`s`, evaluated after the overrides) and its
                // referential fields go through `dup.duplicate`.
                let inherited_copies = update_source
                    .map(|_| update_inherited_copy_fields(codegen, struct_ty, entries.as_deref()))
                    .unwrap_or_default();
                let source_name = codegen.temp_name('s', expr.id.0);
                if update_source.is_some() {
                    if inherited_copies.is_empty() {
                        writer.write(&format!("(({overrides}) => "));
                    } else {
                        writer.write(&format!("(({overrides}, {source_name} = "));
                        if let Some(source) = update_source {
                            generate_expr(codegen, source, writer)?;
                        }
                        writer.write(") => ");
                    }
                }
                writer.write("Object.assign(new ");
                writer.write(&verte_cast_target_ts(codegen, expr, *target)?);
                writer.write("(), ");
                if let Some(source) = update_source {
                    if inherited_copies.is_empty() {
                        generate_expr(codegen, source, writer)?;
                    } else {
                        writer.write(&source_name);
                        writer.write(", { ");
                        let duplicate = codegen.runtime_helper(&DUP_DUPLICATE);
                        for (index, field) in inherited_copies.iter().enumerate() {
                            if index > 0 {
                                writer.write(", ");
                            }
                            writer.write(&format!("{field}: {duplicate}({source_name}.{field})"));
                        }
                        writer.write(" }");
                    }
                    writer.write(&format!(", {overrides}))("));
                }
                if let Some(entries) = entries {
                    writer.write("{ ");
                    let mut wrote_any = false;
                    for field in entries {
                        let Some(value) = &field.value else {
                            continue;
                        };
                        if wrote_any {
                            writer.write(", ");
                        }
                        match &field.key {
                            HirObjectKey::Ident(name) | HirObjectKey::String(name) => {
                                writer.write(codegen.resolve_symbol(*name));
                            }
                            HirObjectKey::Computed(expr) => {
                                writer.write("[");
                                generate_expr(codegen, expr, writer)?;
                                writer.write("]");
                            }
                            // Emitted above as the copy-with-changes source.
                            HirObjectKey::Spread(_) => continue,
                        }
                        writer.write(": ");
                        generate_expr(codegen, value, writer)?;
                        wrote_any = true;
                    }
                    writer.write(" }");
                } else {
                    generate_expr(codegen, source, writer)?;
                }
                writer.write(")");
                write_creo_hook_close(creo, writer);
            }
            // A nested-array literal at a matrix slot (the typed zero of `empty`,
            // or a row literal): the carrier is `matrix.Matrix`, a flat data
            // array with its shape, so the rows are flattened into it.
            Type::Matrix(..) if matches!(source.kind, HirExpressionKind::Array(_)) => {
                let carrier = types::type_to_ts(codegen, *target)?;
                writer.write(&format!(
                    "((rows: any[][]) => new {carrier}(rows.flat(), [rows.length, rows.length > 0 ? rows[0].length : 0]))("
                ));
                generate_expr(codegen, source, writer)?;
                writer.write(")");
            }
            Type::Map(key_ty, value_ty) => {
                if let Some(entries) = entries {
                    write_map_constructor(codegen, *key_ty, *value_ty, entries, writer)?;
                } else {
                    writer.write("(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(" as ");
                    writer.write(&types::type_to_ts(codegen, *target)?);
                    writer.write(")");
                }
            }
            _ => {
                let target_is_modular = match codegen.types.get(*target) {
                    Type::ModularWord(width) => Some(*width),
                    _ => None,
                };
                if let Some(width) = target_is_modular {
                    write_modular_carrier(codegen, source, width, writer)?;
                } else {
                    // `as` can otherwise capture a surrounding comparison,
                    // turning its boolean result into an asserted number.
                    writer.write("(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(" as ");
                    writer.write(&verte_cast_target_ts(codegen, expr, *target)?);
                    writer.write(")");
                }
            }
        },
        HirExpressionKind::Widen { operand, .. } => inf::write_widen(codegen, operand, writer)?,
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::decimal_store_applies(codegen, source, *target) => {
            exact::generate_decimal_store(codegen, source, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if exact::float_store_applies(codegen, source, *target) => {
            exact::generate_float_store(codegen, source, *target, site, writer)?;
        }
        HirExpressionKind::Conversion {
            route: None,
            implicit: Some(_),
            ..
        } if exact::try_generate_exact(codegen, expr, writer)? => {}
        // A target-native (`ignotum`) value entering a scalar cell crosses
        // through a real coercion; a cast of `unknown` would not convert it.
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } if exact::is_ignotum_value(codegen, source)
            && matches!(
                exact::peel(codegen.types.get(*target), codegen.types),
                Type::Primitive(Primitive::String)
            ) =>
        {
            writer.write("String(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(_),
            ..
        } if exact::is_ignotum_value(codegen, source)
            && matches!(
                exact::peel(codegen.types.get(*target), codegen.types),
                Type::Primitive(Primitive::Bool)
            ) =>
        {
            writer.write("Boolean(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Conversion {
            route: Some(route),
            source,
            recovery,
            ..
        } => {
            crate::conversion_route::write_conversion_route_expr(
                codegen,
                source,
                route,
                recovery.as_deref(),
                expr,
                writer,
            )?;
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target,
            params,
            recovery,
            ..
        } => {
            let target = bounded::resolved_target(codegen, target, expr.ty);
            write_conversion_expr(
                codegen,
                source,
                &target,
                params,
                recovery.as_deref(),
                writer,
            )?;
        }
        HirExpressionKind::Ref(_, inner) | HirExpressionKind::Deref(inner) => {
            generate_expr(codegen, inner, writer)?;
        }
        // `insere` folds to the file's literal right after typecheck; one
        // here means the embed pass was bypassed.
        HirExpressionKind::Embed(_) => {
            return Err(CodegenError {
                message: "insere embed reached codegen unfolded".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "insere_unfolded",
                )],
            });
        }
        // The driver replaces every `praefixum` initializer with its build-time
        // value (D8.5); one here means the build had no MIR runner.
        HirExpressionKind::PolicyDispatch { .. } | HirExpressionKind::PolicyTest { .. } => {
            return Err(CodegenError::not_yet(
                "compile-time policy dispatch reached codegen unspecialized",
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "policy_dispatch_unspecialized",
                )],
            ));
        }
        HirExpressionKind::Comptime(_) => {
            return Err(CodegenError {
                message: "praefixum initializer reached codegen unevaluated".to_owned(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "praefixum_unevaluated",
                )],
            });
        }
        HirExpressionKind::Block(block) => {
            stmt::write_value_block(codegen, block, false, writer)?;
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } => {
            if register_lift::try_generate_select(
                codegen,
                expr,
                cond,
                then_block,
                else_block.as_ref(),
                writer,
            )? {
                return Ok(());
            }
            if tensor_lift::try_generate_select(
                codegen,
                expr,
                cond,
                then_block,
                else_block.as_ref(),
                writer,
            )? {
                return Ok(());
            }
            writer.write("(");
            generate_condition_expr(codegen, cond, writer)?;
            writer.write(" ? ");
            write_si_arm(codegen, then_block, writer)?;
            writer.write(" : ");
            if let Some(else_block) = else_block {
                write_si_arm(codegen, else_block, writer)?;
            } else {
                writer.write("undefined");
            }
            writer.write(")");
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: Some(catch),
            else_block,
        } => {
            let si_expr = CatchingSiExpr {
                scope: expr.id.0,
                cond,
                then_block,
                catch,
                else_block: else_block.as_ref(),
            };
            write_catching_si_expr(codegen, si_expr, writer)?;
        }
        HirExpressionKind::Handled { body, catch } => {
            refuse_caught_kernel_lane_loop(codegen, body)?;
            write_handled_expr(codegen, expr.id.0, body, catch, writer)?;
        }
        // `t.accipe(i) ⊥ d`: the checked carrier call's `Result`, the default
        // only on its failure (lazy).
        HirExpressionKind::CallDefault { body, default, .. } => {
            codegen.note_result_namespace();
            if let Some((call, target, site)) = failable_default_integer_store(codegen, body) {
                writer.write("(<S extends number | bigint, T>(r: result.Result<S, any>, s: (v: S) => T, d: () => T): T => r.ok ? s(r.value) : d())(");
                let was_result_call = codegen.is_result_call(call);
                codegen.mark_result_call(call);
                let emitted = generate_expr(codegen, call, writer);
                if !was_result_call {
                    codegen.unmark_result_call(call);
                }
                emitted?;
                writer.write(", (v) => ");
                exact::write_default_integer_store(codegen, target, site, writer)?;
            } else if let Some(call) = tensor_call_default_call(codegen, body) {
                writer.write(
                    "(<T>(r: result.Result<T, any>, d: () => T): T => r.ok ? r.value : d())(",
                );
                write_tensor_checked_call(codegen, call, writer)?;
            } else if let Some(call) = failable_call_default_call(codegen, body) {
                writer.write(
                    "(<T>(r: result.Result<T, any>, d: () => T): T => r.ok ? r.value : d())(",
                );
                codegen.mark_result_call(call);
                generate_expr(codegen, call, writer)?;
            } else {
                return Err(call_default_body_unsupported());
            }
            writer.write(", () => ");
            generate_expr(codegen, default, writer)?;
            writer.write(")");
        }
        // `capta { <failable body> }`: the tagged `trapped<R, T>` value — the
        // body's `Result` wraps into the `returned` / `thrown` variant
        // constructors, read by an ordinary tagged-union `match`.
        HirExpressionKind::Trap(body) => {
            write_trap_expr(codegen, expr.ty, body, writer)?;
        }
        HirExpressionKind::Match {
            scrutinees,
            arms,
            exhaustive,
        } => {
            write_discerne_expr(codegen, expr.id.0, scrutinees, arms, *exhaustive, writer)?;
        }
        HirExpressionKind::For {
            mode,
            coordinates,
            binding: def_id,
            iter,
            guard_prelude_len,
            guard,
            filter,
            body: block,
            mutable,
            ..
        } => {
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                block,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let block = materialized.as_ref();
            if stmt::block_contains_return_outside_closure(block) {
                return Err(stmt::block_value_control_flow_refusal());
            }
            // An unbounded literal range owns its counter: the runtime
            // `Intervallum` walk materializes every member first, so an
            // unbounded interval would never reach the body.
            if coordinates.is_empty()
                && matches!(mode, HirForMode::Range)
                && matches!(iter.kind, HirExpressionKind::Range { .. })
                && radix_hir::is_unbounded_intervallum(iter)
            {
                writer.write("(() => { ");
                stmt::write_unbounded_range_value_walk(
                    codegen, *def_id, *mutable, iter, block, writer,
                )?;
                writer.write(" })()");
                return Ok(());
            }
            let mut head = CodeWriter::new();
            if write_apud_for_head(
                codegen,
                coordinates,
                *def_id,
                *mutable,
                iter,
                block,
                &mut head,
            )? {
                writer.write("(() => { ");
                writer.write(head.as_str());
                stmt::generate_loop_block(codegen, block, true, writer)?;
                writer.write(" })()");
                return Ok(());
            }
            if !coordinates.is_empty() && matches!(mode, HirForMode::From) {
                let mut coordinate_head = CodeWriter::new();
                if write_coordinate_iteration_head(
                    codegen,
                    coordinates,
                    *def_id,
                    *mutable,
                    iter,
                    &mut coordinate_head,
                )? {
                    writer.write("(() => { ");
                    writer.write(coordinate_head.as_str());
                    stmt::generate_loop_block(codegen, block, true, writer)?;
                    write_coordinate_iteration_tail(coordinates, writer);
                    writer.write(" })()");
                    return Ok(());
                }
            }
            let is_async_cursor = iter
                .ty
                .is_some_and(|ty| matches!(codegen.types.get(ty), Type::AsyncCursor(_, _)));
            writer.write(match (is_async_cursor, *mutable) {
                (true, true) => "(async () => { for await (let ",
                (true, false) => "(async () => { for await (const ",
                (false, true) => "(() => { for (let ",
                (false, false) => "(() => { for (const ",
            });
            writer.write(codegen.resolve_def(*def_id));
            if is_async_cursor {
                codegen
                    .transfers
                    .behind_barrier(|| write_itera_source(codegen, *mode, iter, block, writer))?;
            } else {
                write_itera_source(codegen, *mode, iter, block, writer)?;
            }
            writer.write(") ");
            stmt::generate_loop_block(codegen, block, true, writer)?;
            writer.write(" })()");
        }
        HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } => {
            if is_intervallum_expr(expr, codegen) {
                write_intervallum_expr(
                    codegen,
                    start,
                    end,
                    *kind,
                    step.as_deref(),
                    *descending,
                    expr.ty,
                    writer,
                )?;
            } else {
                writer.write("[");
                generate_expr(codegen, start, writer)?;
                writer.write(", ");
                generate_expr(codegen, end, writer)?;
                if let Some(step) = step {
                    writer.write(", ");
                    generate_expr(codegen, step, writer)?;
                }
                writer.write("]");
            }
        }
        HirExpressionKind::Assert(cond, message) => {
            writer.write("(() => { ");
            write_adfirma_if(codegen, cond, message.as_deref(), writer)?;
            writer.write(" })()");
        }
        HirExpressionKind::Route { route, opener } => {
            write_ad_expr(codegen, *route, opener.as_deref(), writer)?;
        }
        HirExpressionKind::TypeCheck {
            positive, expr, ty, ..
        } => {
            write_type_check_expr(codegen, *positive, expr, *ty, writer)?;
        }
        HirExpressionKind::Gradient { .. } => {
            // Postfix gradient selection (`∇`) fails closed on the TS target
            // (tensor-glyphs Phase 2 target posture: TS/Go/Swift fail closed).
            return Err(CodegenError::not_yet(
                "gradient expressions (∇) are not supported on the TS target".to_owned(),
                Vec::new(),
            ));
        }
        HirExpressionKind::SinkInto { sink, item } => {
            write_sink_into(codegen, sink, item, writer)?;
        }
        HirExpressionKind::Reduction { .. } => {
            codegen
                .transfers
                .in_iife(|| reduction::write_reduction_expr(codegen, expr, writer))?;
        }
        HirExpressionKind::CarriedReduction { .. } => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("ts"));
        }
        HirExpressionKind::CarriedReduce { .. } => {
            codegen
                .transfers
                .in_iife(|| reduction::write_carried_reduce_expr(codegen, expr, writer))?;
        }
        HirExpressionKind::Scan { .. } => {
            return codegen
                .transfers
                .in_iife(|| scan::write_scan_expr(codegen, expr, writer));
        }
        HirExpressionKind::ForFields { .. } => {
            codegen
                .transfers
                .in_iife(|| write_itera_campi_expr(codegen, expr, writer))?;
        }
        HirExpressionKind::MapFields {
            space_map: true, ..
        } => {
            return Err(CodegenError::not_yet(
                "space maps are not emitted".to_owned(),
                vec![DiagnosticArg::new("issue", "ts_space_map_unsupported")],
            ));
        }
        HirExpressionKind::MapFields { .. } => {
            // Concrete field maps remain unlowered until their MIR arm exists.
            return Err(CodegenError::not_yet(
                "field map over a record or class is not emitted".to_owned(),
                vec![DiagnosticArg::new("issue", "map_fields_target_unsupported")],
            ));
        }
        HirExpressionKind::ForLockstep { .. } => {
            let mut walk = CodeWriter::new();
            write_lockstep_walk(codegen, expr, true, &mut walk)?;
            writer.write("(() => ");
            writer.write(walk.as_str());
            writer.write(")()");
        }
        HirExpressionKind::ForRange { .. } => {
            let mut walk = CodeWriter::new();
            write_range_product_walk(codegen, expr, true, &mut walk)?;
            writer.write("(() => ");
            writer.write(walk.as_str());
            writer.write(")()");
        }
        HirExpressionKind::Sort { .. } => sort::write_sort_expr(codegen, expr, writer)?,
        HirExpressionKind::SortKeys { .. } => {
            return Err(CodegenError {
                message: "triangle sort keys and trailing observation ranges are not yet supported on TypeScript".into(),
                args: vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "triangle_sort_keys_not_lowered",
                )],
            });
        }
        HirExpressionKind::ShapedConversion(_) | HirExpressionKind::ShapedConversionAssign(_) => {
            return Err(radix_codegen_shared::shaped_conversion_target_unsupported_named("ts"));
        }
        HirExpressionKind::ShapedCompare(_) => {
            return Err(radix_codegen_shared::shaped_compare_target_unsupported_named("ts"));
        }
        // `target ⇇ value` copies the value's lanes into the target's existing
        // storage, so every other handle on the target observes the write. The
        // value is evaluated once, before anything is written.
        HirExpressionKind::CopyInto { target, value } => {
            generate_expr(codegen, target, writer)?;
            writer.write(".writeValues(");
            generate_expr(codegen, value, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Format { value, spec } => {
            crate::format_value::generate_format_expr(codegen, value, *spec, writer)?;
        }
        HirExpressionKind::Error => {
            return Err(CodegenError {
                message: "cannot emit TS for error expression".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// `sink ⇇ item`: one sink write on the TypeScript target.
///
/// A list appends (duplicates kept), a set adds (an absent item only), and a
/// bounded list guards its literal capacity in an IIFE whose overflow dies at
/// the trap seam — the operator form has no reporting channel, so it never
/// routes into an enclosing handler (the same seam the Rust route closes).
/// A sink-contract receiver lowers to its declared `sink` member with the
/// trapping unwrap, independently of the method twin’s error channel.
fn write_sink_into(
    codegen: &TsCodegen<'_>,
    sink: &HirExpression,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let receiver_ty = sink
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen));
    match receiver_ty {
        Some(Type::Array(_)) => {
            generate_expr(codegen, sink, writer)?;
            writer.write(".push(");
            generate_expr(codegen, item, writer)?;
            writer.write(")");
            return Ok(());
        }
        Some(Type::Set(_)) => {
            generate_expr(codegen, sink, writer)?;
            writer.write(".add(");
            generate_expr(codegen, item, writer)?;
            writer.write(")");
            return Ok(());
        }
        Some(Type::BoundedArray { capacity, .. }) => {
            let IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
                return Err(CodegenError::not_yet(
                    "TypeScript bounded list sink requires a literal capacity".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "ts_bounded_capacity_unsupported",
                    )],
                ));
            };
            writer.write("(() => { if (");
            generate_expr(codegen, sink, writer)?;
            writer.write(".length >= ");
            writer.write(&capacity.to_string());
            writer.write(") throw __faberRaise(\"list append overflow\",70,false); ");
            generate_expr(codegen, sink, writer)?;
            writer.write(".push(");
            generate_expr(codegen, item, writer)?;
            writer.write("); })()");
            return Ok(());
        }
        _ => {}
    }
    // A `norma:console` `out`/`err` constant sinks through the `sink` member
    // its emitted namespace declares; a failed write is fatal, as in the body.
    if codegen.is_console_sink_constant(sink) {
        write_failable_unwrap_open(codegen, true, false, writer);
        generate_expr(codegen, sink, writer)?;
        writer.write(".sink(");
        generate_expr(codegen, item, writer)?;
        writer.write(")");
        write_failable_unwrap_close(true, false, writer);
        return Ok(());
    }
    let Some(sink_symbol) = codegen.sink_method_symbol(sink) else {
        return Err(CodegenError::not_yet(
            "sink-into receiver has no sink member to lower".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "ts_sink_into_receiver_unsupported",
            )],
        ));
    };
    let failable = codegen.is_failable_method_call(sink, sink_symbol);
    write_failable_unwrap_open(codegen, failable, false, writer);
    generate_expr(codegen, sink, writer)?;
    writer.write(".");
    writer.write(codegen.resolve_symbol(sink_symbol));
    writer.write("(");
    generate_expr(codegen, item, writer)?;
    writer.write(")");
    write_failable_unwrap_close(failable, false, writer);
    Ok(())
}

/// `a ≡ b` / `a ≢ b` between two tensors: one boolean, true when the shapes are
/// equal and every element pair is `===` (IEEE: a NaN element is never equal,
/// so a tensor holding one is not equal to itself). Returns `false` and writes
/// nothing when the operands are not both tensors.
fn try_write_tensor_equality(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let negate = match op {
        HirBinOp::Eq | HirBinOp::StrictEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq => true,
        _ => return Ok(false),
    };
    if !is_tensor_expr(lhs, codegen) || !is_tensor_expr(rhs, codegen) {
        return Ok(false);
    }
    if negate {
        writer.write("!");
    }
    writer.write(
        "((__a: { shape: number[]; data: unknown[] }, __b: { shape: number[]; data: unknown[] }) => \
         __a.shape.length === __b.shape.length \
         && __a.shape.every((__d, __i) => __d === __b.shape[__i]) \
         && __a.data.length === __b.data.length \
         && __a.data.every((__v, __i) => __v === __b.data[__i]))(",
    );
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(true)
}

/// `a ≅ b`, `a ≇ b`, `a ÷ b` and `a < ≼ > ≽ b` with a tensor on either side:
/// the elementwise lift. The result is a tensor of the broadcast shape (a bool
/// mask for the comparisons) built by `Tensor.lift`, one JS operator per
/// element pair, so IEEE holds: a NaN compares false, `≇` is true, `÷` is float
/// division. A scalar side broadcasts. Only `number` and `boolean` element
/// carriers are lifted; a wider carrier fails closed by name. Returns `false`
/// and writes nothing when no operand is a tensor.
fn try_write_tensor_lift(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let token = match op {
        HirBinOp::ApproxEq => "===",
        HirBinOp::ApproxNotEq => "!==",
        HirBinOp::TrueDiv => "/",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        _ => return Ok(false),
    };
    if !is_tensor_expr(lhs, codegen) && !is_tensor_expr(rhs, codegen) {
        return Ok(false);
    }
    let mut integer_operands = true;
    for operand in [lhs, rhs] {
        let element = match operand
            .ty
            .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        {
            Some(Type::Tensor(element, _)) => Some(*element),
            _ => operand.ty,
        };
        integer_operands &=
            element.is_some_and(|ty| exact::shape_of_type_id(codegen.types, ty).is_some());
        let carrier = match element {
            Some(element) => types::type_to_ts(codegen, element)?,
            None => String::new(),
        };
        if carrier != "number" && carrier != "boolean" && carrier != "number | bigint" {
            return Err(tensor_lift::refuse_tensor_lift(match op {
                HirBinOp::ApproxEq => "≅",
                HirBinOp::ApproxNotEq => "≇",
                HirBinOp::TrueDiv => "÷",
                HirBinOp::Lt => "<",
                HirBinOp::Gt => ">",
                HirBinOp::LtEq => "≼",
                HirBinOp::GtEq => "≽",
                _ => "elementwise",
            }));
        }
    }
    writer.write(&codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR));
    writer.write(".lift(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(", ");
    generate_expr(codegen, rhs, writer)?;
    if op == HirBinOp::TrueDiv {
        let f32_result = expr.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Tensor(elem, _)
                    if matches!(
                        normalize_receiver_type(codegen.types.get(*elem), codegen),
                        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
                            | Type::PolicyFloat(_, NumericWidth::F32)
                    )
            )
        });
        if integer_operands {
            let helper = if f32_result {
                &radix_codegen_shared::runtime_api::EXACT_TRUE_DIV_F32
            } else {
                &radix_codegen_shared::runtime_api::EXACT_TRUE_DIV
            };
            writer.write(&format!(
                ", (__l: any, __r: any) => {}(__l, __r))",
                codegen.runtime_helper(helper)
            ));
        } else if f32_result {
            writer.write(", (__l: any, __r: any) => Math.fround(Number(__l) / Number(__r)))");
        } else {
            writer.write(", (__l: any, __r: any) => Number(__l) / Number(__r))");
        }
    } else {
        writer.write(", (__l: any, __r: any) => __l ");
        writer.write(token);
        writer.write(" __r)");
    }
    Ok(true)
}

/// Emits one binary expression.
///
/// `wrapped` is the position: an operand of another expression keeps its own
/// parentheses, while a position that already delimits the expression
/// (`return`, an initializer, a call argument, an `if`/`while` condition)
/// writes it bare. Special forms that spell their own delimiters ignore it.
fn generate_binary_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrapped: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if register_lift::try_generate_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    tensor_lift::reject_unlowered_binary_lift(codegen, op, lhs, rhs)?;
    tensor_lift::reject_unlowered_tensor_binary(codegen, op, lhs, rhs)?;
    if try_write_special_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if try_write_ordo_order(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    // E3b (equality-tier-respelling): ≅/≇ verdict parity. The number
    // carrier cannot distinguish integers above 2^53 (round-to-even)
    // nor signed/unsigned pairs (sign-wrap), so `((big as number) ===
    // (wide as number))` printed verum where the runner prints falsum.
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
        && try_write_lossless_integer_equality(codegen, op, lhs, rhs, writer)?
    {
        return Ok(());
    }
    if try_generate_instans_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    let negated = match op {
        HirBinOp::Eq | HirBinOp::StrictEq => Some(false),
        HirBinOp::NotEq | HirBinOp::StrictNotEq => Some(true),
        _ => None,
    };
    if let Some(negated) = negated {
        let lhs_nil = matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Nil));
        let rhs_nil = matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Nil));
        if lhs_nil != rhs_nil {
            writer.write("(");
            generate_expr(codegen, if lhs_nil { rhs } else { lhs }, writer)?;
            writer.write(if negated { " != null)" } else { " == null)" });
            return Ok(());
        }
    }
    if try_write_structural_equality(codegen, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if is_text_order(op, lhs, rhs, codegen.types) {
        write_text_order(codegen, op, lhs, rhs, writer)?;
        return Ok(());
    }
    if is_tuple_order(op, lhs, codegen.types) {
        write_contract_order(codegen, op, lhs, rhs, writer)?;
        return Ok(());
    }
    // The elementwise list lifts: same-length lists pair per element and a
    // scalar broadcasts; comparisons and boolean logic lift to a list of
    // bivalens, so the whole-value equality reader never claims them.
    if is_list_lift_operand(expr, op, lhs, rhs, codegen) {
        generate_list_elementwise(codegen, expr, op, lhs, rhs, writer)?;
        return Ok(());
    }
    // `⊙` / `⊘` between two queues or stacks are the elementwise `*` / `/`.
    if matches!(op, HirBinOp::Hadamard | HirBinOp::HadamardDiv)
        && is_queue_stack_arithmetic_operand(lhs, rhs, codegen)
    {
        let op = if matches!(op, HirBinOp::Hadamard) {
            HirBinOp::Mul
        } else {
            HirBinOp::Div
        };
        generate_list_elementwise(codegen, expr, op, lhs, rhs, writer)?;
        return Ok(());
    }
    if let Some(width) = modular_binop_width(op, lhs, rhs, codegen) {
        write_modular_binary(codegen, expr, op, width, lhs, rhs, writer)?;
        return Ok(());
    }
    // decimal-widths D5: decimal arithmetic rescales through the
    // carrier integer (round-half-even mul/div); add/sub/mod stay in
    // carrier units.
    if let Some(width) = decimal_binop_width(op, lhs, rhs, codegen) {
        write_decimal_binary(codegen, op, width, lhs, rhs, writer)?;
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && (decimal_expr_width(lhs, codegen).is_some()
        || decimal_expr_width(rhs, codegen).is_some())
    {
        write_decimal_ordering(codegen, op, lhs, rhs, writer)?;
        return Ok(());
    }
    if try_generate_membership(codegen, op, lhs, rhs, wrapped, writer)? {
        return Ok(());
    }
    if matches!(
        op,
        HirBinOp::Dot | HirBinOp::Cross | HirBinOp::TensorProduct
    ) && try_generate_glyph_product(codegen, op, lhs, rhs, expr, writer)?
    {
        return Ok(());
    }
    if matches!(op, HirBinOp::Add | HirBinOp::Sub)
        && (is_addita_family_expr(lhs, codegen) || is_addita_family_expr(rhs, codegen))
    {
        return Err(radix_codegen_shared::unsupported::addita_family(
            op,
            radix_codegen_shared::unsupported::Target::HirTypeScript,
        ));
    }
    // Scalar arithmetic is exact in the ether and an `f32` cell rounds what it
    // stores, so an `f32` result rounds to single precision once, here.
    if matches!(
        op,
        HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div
    ) && is_f32_expr(expr, codegen)
    {
        writer.write("Math.fround(");
        write_binary_operands(codegen, expr, op, lhs, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }
    if wrapped {
        writer.write("(");
    }
    write_binary_operands(codegen, expr, op, lhs, rhs, writer)?;
    if wrapped {
        writer.write(")");
    }
    Ok(())
}

/// `≺ ≻ ≼ ≽` over two values of one `ordo` order by their declared
/// discriminants, not by declaration position (operator ruling 2026-10-15,
/// need 494f0aab). Typecheck records the resolved rows keyed by the
/// comparison's left operand; the tagged objects compare through a map of
/// variant tag to declared `i64`. A fresh literal per operand keeps each
/// operand evaluated once. Returns `false` when the site carries no rows or a
/// variant is not declared in this module, leaving today's emission in place.
fn try_write_ordo_order(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let token = match op {
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        _ => return Ok(false),
    };
    let Some(rows) = codegen.ordo_order_rows(lhs.id) else {
        return Ok(false);
    };
    let entries = rows
        .iter()
        .map(|(variant, value)| {
            Some((
                codegen.variant_tag(*variant)?.to_owned(),
                codegen.enum_discriminant_name(*variant),
                *value,
            ))
        })
        .collect::<Option<Vec<_>>>();
    let Some(entries) = entries else {
        return Ok(false);
    };
    writer.write("(");
    for (index, operand) in [lhs, rhs].into_iter().enumerate() {
        if index == 1 {
            writer.write(" ");
            writer.write(token);
            writer.write(" ");
        }
        writer.write("({");
        for (position, (tag, _, value)) in entries.iter().enumerate() {
            writer.write(if position == 0 { " " } else { ", " });
            // JS number rounds adjacent i64 discriminants above 2^53;
            // bigint preserves their exact order.
            writer.write(&format!("{tag:?}: {value}n"));
        }
        writer.write(" } as Record<string, bigint>)[(");
        generate_expr(codegen, operand, writer)?;
        writer.write(").");
        writer.write(entries[0].1);
        writer.write("]");
    }
    writer.write(")");
    Ok(true)
}

/// Try the early target-specific binary forms: raw bits, exact division,
/// tensor equality and lift, decimal float comparison, fuzzy comparison and
/// exact decimal equality/ordering. Returns `true` when one of them handled
/// `op` and wrote the expression.
fn try_write_special_binary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if pages::try_generate_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    if bits::try_generate_binary(codegen, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    // `modulus<W>` division and modulo floor and trap on a zero divisor with
    // the word's own `modular division failed` text; the exact-integer path
    // would spell the plain `number` division text instead, so the word op
    // claims these two first.
    if matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && let Some(width) = modular_binop_width(op, lhs, rhs, codegen)
    {
        write_modular_binary(codegen, expr, op, width, lhs, rhs, writer)?;
        return Ok(true);
    }
    if exact::try_generate_exact(codegen, expr, writer)?
        || exact::try_generate_float_true_division(codegen, op, lhs, rhs, writer)?
    {
        return Ok(true);
    }
    if try_write_tensor_equality(codegen, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    if try_write_tensor_lift(codegen, expr, op, lhs, rhs, writer)?
        || tensor_lift::try_generate_binary(codegen, expr, op, lhs, rhs, writer)?
    {
        return Ok(true);
    }
    if try_write_decimal_float_comparison(codegen, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        write_fuzzy_comparison(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    // f3b + D11.7: decimal equality compares exactly at any scale, like
    // ordering: a decimal is a `bigint` carrier, never the `number`
    // join, and an unstored computation keeps its exact value.
    if matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    ) && (decimal_expr_width(lhs, codegen).is_some()
        || decimal_expr_width(rhs, codegen).is_some())
    {
        write_decimal_ordering(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// Emits an expression in a position the surrounding syntax already
/// delimits (a condition, an argument, an initializer, a `return` value): a
/// plain binary expression loses its outer parentheses there.
/// Emits `target` as a store place. A narrowed scrutinee keeps its original
/// binding name here; value reads of that binding stay cast.
pub(crate) fn emit_narrow_store_target(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let def = match &target.kind {
        HirExpressionKind::Path(def) => Some(*def),
        _ => None,
    };
    let previous = codegen.set_narrow_store_target(def);
    let result = generate_expr(codegen, target, writer);
    codegen.set_narrow_store_target(previous);
    result
}

pub(crate) fn generate_expr_bare(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Binary(op, lhs, rhs) = &expr.kind {
        generate_binary_expr(codegen, expr, *op, lhs, rhs, false, writer)
    } else {
        generate_expr(codegen, expr, writer)
    }
}

/// A closure's body owns its returns, even if they occur inside a nested
/// value block. A block body keeps its existing expression IIFE.
fn generate_closure_body_expr(
    codegen: &TsCodegen<'_>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Block(block) = &body.kind {
        stmt::write_value_block(codegen, block, true, writer)
    } else {
        codegen
            .transfers
            .expression_function(codegen, writer, |writer| {
                generate_expr_bare(codegen, body, writer)
            })
    }
}

/// Emits a condition, adapting foreign `unknown` values to TypeScript Boolean.
pub(crate) fn generate_condition_expr(
    codegen: &TsCodegen<'_>,
    cond: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if cond.ty.is_some_and(|ty| {
        matches!(
            exact::peel(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Unknown)
        )
    }) {
        writer.write("Boolean(");
        generate_expr_bare(codegen, cond, writer)?;
        writer.write(")");
    } else {
        generate_expr_bare(codegen, cond, writer)?;
    }
    Ok(())
}

// The expression surface is physically split by concern while remaining one
// module so helper visibility and target policy stay unchanged.
include!("access.rs");
include!("lane_launch.rs");
mod bits;
mod bits_list;
mod bounded;
mod campi;
mod exact;
pub(crate) mod inf;
pub(crate) mod pages;
mod ranged_float;
mod reduction;
mod register_lift;
mod scan;
mod sort;
mod tensor_lift;
#[cfg(test)]
#[path = "tensor_lift_test.rs"]
mod tensor_lift_tests;
pub(crate) use campi::{write_itera_campi_expr, write_itera_campi_stmt};
pub(crate) use exact::{generate_inc_dec, inc_dec_applies, write_bound_element_update};
pub(crate) use inf::is_inf_type;

include!("convert.rs");
include!("call.rs");
include!("ops.rs");
include!("literal.rs");
include!("collection.rs");
include!("control.rs");
include!("option.rs");

#[cfg(test)]
#[path = "../bytes_endian_emit_test.rs"]
mod bytes_endian_emit_test;

#[cfg(test)]
#[path = "../dynamic_extent_emit_test.rs"]
mod dynamic_extent_emit_test;

#[cfg(test)]
#[path = "../failable_nested_test.rs"]
mod failable_nested_test;

/// The body of a closure that carries boxed `mut` parameters: the prologue
/// copies each box into its plain local, then the ordinary body runs. A
/// non-void closure returns the body expression's value; a `⇥ E` closure hands
/// off to [`generate_failable_closure_body`] inside the same prologue block.
fn emit_boxed_closure_body(
    codegen: &TsCodegen<'_>,
    params: &[radix_hir::HirParam],
    mut_boxes: &handroll::FxHashMap<radix_hir::DefId, String>,
    ret_ty: Option<TypeId>,
    err_ty: Option<TypeId>,
    body: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    crate::decl::write_mut_box_prologue(codegen, params, mut_boxes, writer)?;
    if let Some(err_ty) = err_ty {
        generate_failable_closure_body(codegen, body, ret_ty, err_ty, writer)?;
    } else {
        let returns_value = ret_ty
            .is_some_and(|ty| !matches!(codegen.types.get(ty), Type::Primitive(Primitive::Void)));
        codegen
            .transfers
            .region(codegen, Destination::Function, writer, |writer| {
                if returns_value {
                    writer.write("return ");
                }
                if let HirExpressionKind::Block(block) = &body.kind {
                    stmt::write_value_block(codegen, block, true, writer)?;
                } else {
                    generate_expr_bare(codegen, body, writer)?;
                }
                writer.write(";");
                Ok(())
            })?;
    }
    writer.write(" }");
    Ok(())
}

/// The body of a closure that declares its own `⇥ E` channel.
///
/// The closure is its own failure frame (see `enter_closure`): its channel is
/// `err_ty`, its `return`/tail become `{ ok: true, value }`, a `throw` becomes
/// `{ ok: false, error }`, and a failable call off a result position unwraps
/// through a region the body opens itself. A block body is emitted in place
/// (not as an IIFE) so those `return`s leave the closure.
fn generate_failable_closure_body(
    codegen: &TsCodegen<'_>,
    body: &HirExpression,
    ret_ty: Option<TypeId>,
    err_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let absent_tail_value = match ret_ty {
        Some(ret_ty) if !matches!(codegen.types.get(ret_ty), Type::Primitive(Primitive::Void)) => {
            "undefined as never"
        }
        _ => "undefined",
    };
    if let HirExpressionKind::Block(block) = &body.kind {
        return emit_failable_inline_block(
            codegen,
            block,
            Some(err_ty),
            absent_tail_value,
            Destination::Function,
            writer,
        );
    }
    let block = radix_hir::HirBlock::simple(Vec::new(), Some(Box::new(body.clone())), body.span);
    emit_failable_inline_block(
        codegen,
        &block,
        Some(err_ty),
        absent_tail_value,
        Destination::Function,
        writer,
    )
}

/// The `accipe` method call of a `call ⊥ default` body that is exactly one
/// tensor `accipe` call, the only failable call TypeScript emits a default for.
fn tensor_call_default_call<'a>(
    codegen: &TsCodegen<'_>,
    body: &'a radix_hir::HirBlock,
) -> Option<&'a HirExpression> {
    let tail = call_default_tail(body)?;
    let HirExpressionKind::MethodCall(receiver, method, _, args, None) = &tail.kind else {
        return None;
    };
    let at_read = args.len() == 1
        && matches!(
            codegen.at_read_kind(receiver.ty, *method),
            Some(AtReadKind::List | AtReadKind::Map | AtReadKind::Text)
        );
    ((radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
        == Some(radix_intrinsics::IntrinsicId::Get)
        && codegen.is_failable_tensor_method_call(receiver.ty, *method))
        || at_read)
        .then_some(tail)
}

/// The call of a `call ⊥ default` whose callee is a user failable function or
/// method: its `Result` is consumed raw and the default stands in on failure.
fn failable_call_default_call<'a>(
    codegen: &TsCodegen<'_>,
    body: &'a radix_hir::HirBlock,
) -> Option<&'a HirExpression> {
    let tail = call_default_tail(body)?;
    let failable = match &tail.kind {
        HirExpressionKind::Call(..) => codegen.is_direct_failable_call(tail),
        HirExpressionKind::MethodCall(receiver, method, ..) => {
            codegen.is_failable_method_call(receiver, *method)
        }
        _ => false,
    };
    failable.then_some(tail)
}

/// An implicit integer store is applied only after the failable call succeeds.
fn failable_default_integer_store<'a>(
    codegen: &TsCodegen<'_>,
    body: &'a HirBlock,
) -> Option<(&'a HirExpression, TypeId, &'a radix_hir::HirStoreSite)> {
    let tail = call_default_tail(body)?;
    let HirExpressionKind::Conversion {
        source,
        target: HirConversionTarget::Type(target),
        route: None,
        implicit: Some(site),
        params,
        recovery: None,
        ..
    } = &tail.kind
    else {
        return None;
    };
    if !params.is_empty()
        || exact::shape_of_type_id(codegen.types, *target).is_none()
        || source
            .ty
            .and_then(|ty| exact::shape_of_type_id(codegen.types, ty))
            .is_none()
    {
        return None;
    }
    let failable = match &source.kind {
        HirExpressionKind::Call(..) => codegen.is_direct_failable_call(source),
        HirExpressionKind::MethodCall(receiver, method, ..) => {
            codegen.is_failable_method_call(receiver, *method)
        }
        _ => false,
    };
    failable.then_some((source, *target, site))
}

/// The trailing expression of a `call ⊥ default` trap body.
fn call_default_tail(body: &radix_hir::HirBlock) -> Option<&HirExpression> {
    if !body.statements.is_empty() {
        return None;
    }
    let mut tail = body.expr.as_deref()?;
    if let HirExpressionKind::Block(inner) = &tail.kind
        && inner.statements.is_empty()
    {
        tail = inner.expr.as_deref()?;
    }
    Some(tail)
}

/// `capta { <failable body> }`: the tagged `trapped<R, T>` result (ruling
/// f9d8a611). Mirrors the Rust backend's `generate_trap_expr_with_emitter`:
/// the body rides the failable inline-block `Result` seam and both arms wrap
/// into the builtin genus's emitted variant constructors — the success value
/// into `returned { value }`, the captured error into `thrown { error }`.
/// The constructor type arguments are explicit: `T` has no inference site in
/// `returned<R, T>(value)`, so an inferred call would widen the error slot to
/// `unknown`.
fn write_trap_expr(
    codegen: &TsCodegen<'_>,
    result_ty: Option<TypeId>,
    body: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let body = handled_effective_body(body);
    if expr_suspends_in_block(body, codegen) {
        return Err(stmt::block_value_control_flow_refusal());
    }
    let (trapped_def, success_ty, error_ty) =
        match result_ty.map(|ty| codegen.types.get(ty).clone()) {
            Some(Type::Applied(base, args)) => {
                let Type::Enum(trapped_def) = codegen.types.get(base).clone() else {
                    return Err(trap_tagged_result_unsupported());
                };
                match args.as_slice() {
                    [
                        radix_types::AppliedArg::Type(success_ty),
                        radix_types::AppliedArg::Type(error_ty),
                    ] => (trapped_def, *success_ty, *error_ty),
                    _ => return Err(trap_tagged_result_unsupported()),
                }
            }
            _ => return Err(trap_tagged_result_unsupported()),
        };
    let enum_item = codegen
        .enum_item(trapped_def)
        .ok_or_else(trap_tagged_result_unsupported)?;
    let mut constructors: Vec<(Symbol, DefId)> = Vec::new();
    for variant in &enum_item.variants {
        match codegen.resolve_symbol(variant.name) {
            "returned" | "thrown" => constructors.push((variant.name, variant.def_id)),
            _ => {}
        }
    }
    if constructors.len() != 2 {
        return Err(trap_tagged_result_unsupported());
    }

    codegen.note_result_namespace();
    // Keep both result arms typed even if the body always transfers: TS
    // does not narrow the discriminant in unreachable continuation code.
    writer.write("(() => { const __t = (() => ");
    codegen
        .transfers
        .in_iife(|| generate_failable_inline_block(codegen, body, Some(error_ty), writer))?;
    writer.write(")() as ");
    writer.write(&crate::failable::faber_result_any_type(
        codegen,
        Some(error_ty),
    )?);
    let success_type_text = types::type_to_ts(codegen, success_ty)?;
    let error_type_text = types::type_to_ts(codegen, error_ty)?;
    writer.write("; return __t.ok ? ");
    let (returned_name, returned_def) = constructors[0];
    writer.write(&codegen.binding_ident(returned_def, returned_name));
    writer.write(&format!(
        "<{success_type_text}, {error_type_text}>((__t as {{ value: any }}).value) : "
    ));
    let (thrown_name, thrown_def) = constructors[1];
    writer.write(&codegen.binding_ident(thrown_def, thrown_name));
    writer.write(&format!(
        "<{success_type_text}, {error_type_text}>((__t as {{ error: {error_type_text} }}).error); }})()"
    ));
    Ok(())
}

/// The failure of a `call ⊥ default` body that is not the tensor `accipe`
/// form above.
fn call_default_body_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "capta trap expressions are not emitted by TypeScript codegen yet".to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "ts_trap_expression_unsupported",
        )],
    )
}

/// The failure of a `capta` trap expression whose result is not the tagged
/// `trapped<R, T>` application, or of a `call ⊥ default` body that is not
/// the tensor `accipe` form above.
fn trap_tagged_result_unsupported() -> CodegenError {
    CodegenError {
        message: "capta trap result is not the tagged trapped<R, T> application".to_owned(),
        args: vec![DiagnosticArg::new(
            "issue",
            "ts_trap_tagged_result_unsupported",
        )],
    }
}

/// The raw `result.Result` of a tensor `accipe` / `ponde` method call.
fn write_tensor_checked_call(
    codegen: &TsCodegen<'_>,
    call: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &call.kind else {
        return Ok(());
    };
    if let (Some(kind), [index]) = (codegen.at_read_kind(receiver.ty, *method), args.as_slice()) {
        return write_at_checked(codegen, kind, receiver, &index.expr, writer);
    }
    generate_expr(codegen, receiver, writer)?;
    writer.write(".");
    writer.write(codegen.resolve_symbol(*method));
    writer.write("Checked(");
    write_tensor_method_args(codegen, call, args, writer)?;
    writer.write(")");
    Ok(())
}

/// Open a genus construction that must run its `creo` hook: the constructed
/// value passes through an arrow that calls `creo()` and returns it. Returns
/// whether the wrapper was opened, for [`write_creo_hook_close`].
fn write_creo_hook_open(
    codegen: &TsCodegen<'_>,
    def_id: radix_hir::DefId,
    writer: &mut CodeWriter,
) -> bool {
    if !codegen.struct_has_creo_hook(def_id) {
        return false;
    }
    writer.write(
        "(<T extends { creo(): void }>(created: T): T => { created.creo(); return created; })(",
    );
    true
}

fn write_creo_hook_close(opened: bool, writer: &mut CodeWriter) {
    if opened {
        writer.write(")");
    }
}

/// The struct type a `Verte` constructs: the target itself when it is a
/// struct, or the base struct of an applied target that carries object
/// entries (`Cista<int> { … }`). `None` for every other cast.
fn verte_struct_target(
    codegen: &TsCodegen<'_>,
    target: TypeId,
    has_entries: bool,
) -> Option<TypeId> {
    match codegen.types.get(target) {
        Type::Struct(_) => Some(target),
        Type::Applied(base, _)
            if has_entries && matches!(codegen.types.get(*base), Type::Struct(_)) =>
        {
            Some(*base)
        }
        _ => None,
    }
}

/// Inherited fields of a copy-with-changes (`Genus { … } from source`) that
/// hold a collection or object and must be duplicated rather than shared:
/// the genus's instance fields the braces do not set, in declaration order.
fn update_inherited_copy_fields(
    codegen: &TsCodegen<'_>,
    target: TypeId,
    entries: Option<&[radix_hir::HirObjectField]>,
) -> Vec<String> {
    let Type::Struct(def_id) = codegen.types.get(target) else {
        return Vec::new();
    };
    let supplied: Vec<Symbol> = entries
        .unwrap_or_default()
        .iter()
        .filter_map(|field| match &field.key {
            HirObjectKey::Ident(name) | HirObjectKey::String(name) => Some(*name),
            _ => None,
        })
        .collect();
    codegen
        .struct_fields(*def_id)
        .iter()
        .filter(|field| !supplied.contains(&field.name))
        .filter(|field| field_needs_value_copy(codegen, field.ty))
        .map(|field| codegen.resolve_symbol(field.name).to_owned())
        .collect()
}

/// Whether a field type is a referential value (collection, record, tuple or
/// genus instance, through aliases and options) that `from` must duplicate.
fn receiver_is_ignotum(codegen: &TsCodegen<'_>, receiver: &HirExpression) -> bool {
    receiver
        .ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Primitive(Primitive::Unknown)))
}

/// Whether a field type is a referential value (collection, record, tuple or
/// genus instance, through aliases and options) that `from` must duplicate.
/// The unmarked bounded explicit values are values too (operator ruling,
/// issue 3566), so an inherited field of one is still deep-copied instead of
/// sharing the TS carrier; a marked view field keeps its view semantics.
fn field_needs_value_copy(codegen: &TsCodegen<'_>, ty: TypeId) -> bool {
    let mut ty = ty;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Option(inner) => ty = *inner,
            Type::Struct(_) | Type::Record(_) | Type::Tuple(_) => return true,
            _ => {
                let (marker, bare) = codegen.types.peel_access_marker(ty);
                return codegen.types.binds_by_sharing(ty)
                    || (marker.is_none() && codegen.types.is_explicit_value(bare))
                    || codegen.types.is_register_class_value(ty);
            }
        }
    }
}

/// Snapshot mutable loop binders captured by a closure so later binder stores
/// in the loop body do not alter the value the closure saw at creation.
fn captured_mutable_loop_binders(
    codegen: &TsCodegen<'_>,
    params: &[HirParam],
    body: &HirExpression,
) -> Vec<(String, String)> {
    struct Captures<'a, 'b> {
        codegen: &'b TsCodegen<'a>,
        declared: FxHashSet<DefId>,
        captured: Vec<DefId>,
    }

    impl HirVisitor for Captures<'_, '_> {
        fn visit_param(&mut self, param: &HirParam) {
            self.declared.insert(param.def_id);
        }

        fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
            self.declared.insert(def_id);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && !self.declared.contains(def_id)
                && self.codegen.is_mutable_loop_binder(*def_id)
                && !self.captured.contains(def_id)
            {
                self.captured.push(*def_id);
            }
            walk_expr(self, expr);
        }
    }

    let mut visitor = Captures {
        codegen,
        declared: params.iter().map(|param| param.def_id).collect(),
        captured: Vec::new(),
    };
    visitor.visit_expr(body);
    visitor
        .captured
        .into_iter()
        .map(|def_id| {
            let name = codegen.resolve_expr_def(def_id).to_owned();
            let temp = codegen.temp_name('c', def_id.0);
            (temp, name)
        })
        .collect()
}

#[cfg(test)]
mod exact_integer_test;
