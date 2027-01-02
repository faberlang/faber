//! Receiver intrinsics for the Swift backend: text, numbers, sets, lists and
//! regexes.
//!
//! The checker hands the backend a method call on a `text`, `number`,
//! `float`, `copia`, or `list` receiver. Swift has no such members, so each
//! catalog intrinsic lowers to the Swift operation with the MIR runner's
//! semantics.
//!
//! INVARIANTS
//! ==========
//! - Dispatch is on the shared catalog identity
//!   (`radix_intrinsics::lookup_method_for_type_id` → `MirCollectionOp`); this
//!   module spells no method name and holds no vocabulary table.
//! - `text` is a sequence of Unicode scalars, as in the runner: lengths,
//!   slices, prefix/suffix tests, search, split and replace all walk
//!   `unicodeScalars`, never Swift `Character` grapheme clusters.
//! - Float rounding is half away from zero for the nearest twin; the result
//!   enters `number` by a saturating cast with NaN giving 0 (the runner's
//!   `f64 as i64`). Nothing else clamps; the range check belongs to the store.
//! - `signum` of a float is IEEE: `0.0` is `1.0`, `-0.0` is `-1.0`, NaN stays
//!   NaN.
//! - Lowercase keeps the Unicode final-sigma rule the runner inherits from
//!   Rust (`Σ` ends a word as `ς`); Swift's `lowercased()` does not.
//! - `copia` algebra and membership map onto `Set` members; `argmaxima` and
//!   `argminima` keep the first index among ties, skip NaN while a number
//!   participates, and answer `nil` on an empty list; `ordinata` orders floats
//!   by IEEE totalOrder and text by code point, as the runner's sort does.
//! - The `regex` and match families call the `FaberRuntime` `Regex` namespace
//!   through the runtime-helper table (`Regex.find(r, text)`, ...); the engine
//!   is Swift's native `Regex` and nothing here matches text.
//! - A receiver outside these families, and an operation the catalog does not
//!   name for it, is not handled here and keeps its prior emission. The
//!   array-literal receiver (`[3, 1, 2]`, a bounded array) reaches this module
//!   because the catalog identity maps it to the same `list` family.

use crate::SwiftCodegen;
use crate::types::{runtime_spelling, type_to_swift};
use radix_codegen_shared::runtime_api::{
    REGEX_ESCAPE, REGEX_FIND, REGEX_FIND_ALL, REGEX_MATCH_END, REGEX_MATCH_GROUP,
    REGEX_MATCH_NAMED, REGEX_MATCH_START, REGEX_MATCH_TEXT, REGEX_MATCHES, REGEX_REPLACE,
    REGEX_REPLACE_EACH, REGEX_SPLIT, RuntimeItem,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirCallArg, HirExpression, HirExpressionKind};
use radix_intrinsics::{lookup_method_for_type_id, mir_collection_op};
use radix_types::{MirCollectionOp, MirMathFunction, NumericWidth, Primitive, Type, TypeId};

use super::generate_expr;
use super::generate_narrowed_use_expr;

/// Operand family of a receiver this module lowers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Family {
    Text,
    Integer,
    Float,
    /// A bounded ASCII byte cell whose supported text methods widen to `String`.
    BoundedAsciiText,
    /// A `list` (bounded or not) with its element type.
    List(TypeId),
    /// A byte list (`octeti` / `list<b8>`, bounded or not).
    ByteList,
    /// A `map<K, V>`.
    Map,
    Set,
    /// A `range<T>` value, carried as `(start, end, inclusive, step)`.
    Range(TypeId),
    /// A compiled `regex`.
    Regex,
    /// A match value (it has no source-level type name).
    Match,
}

pub(super) fn family(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<Family> {
    ty = codegen.types.peel_access_marker(ty).1;
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::String) | Type::BoundedString { .. } => {
                return Some(Family::Text);
            }
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } => {
                return Some(Family::BoundedAsciiText);
            }
            Type::Primitive(Primitive::Int) => return Some(Family::Integer),
            Type::SizedNumeric(Primitive::Int, width)
                if !width.is_decimal() && *width != NumericWidth::Inf =>
            {
                return Some(Family::Integer);
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. } => {
                return Some(Family::Float);
            }
            Type::Array(element) | Type::BoundedArray { element, .. } => {
                return Some(Family::List(*element));
            }
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
                return Some(Family::ByteList);
            }
            Type::Map(_, _) => return Some(Family::Map),
            Type::Set(_) => return Some(Family::Set),
            Type::Range(element, _) => return Some(Family::Range(*element)),
            Type::Primitive(Primitive::Regex) => return Some(Family::Regex),
            Type::Primitive(Primitive::Match) => return Some(Family::Match),
            _ => return None,
        }
    }
}

/// Which way `float` rounds into `number`.
fn rounding_rule(op: MirCollectionOp) -> Option<&'static str> {
    match op {
        MirCollectionOp::Round => Some(".toNearestOrEven"),
        MirCollectionOp::Floor => Some(".down"),
        MirCollectionOp::Ceiling => Some(".up"),
        MirCollectionOp::Truncate => Some(".towardZero"),
        _ => None,
    }
}

fn write_args(
    codegen: &SwiftCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for arg in args {
        writer.write(", ");
        generate_expr(codegen, &arg.expr, writer)?;
    }
    Ok(())
}

/// One text-method argument. An `ascii` / `ascii<N>` argument rides the
/// `[UInt8]` byte carrier on this target, and the text closures below take a
/// `String`, so the carrier widens at the call exactly as a store to a text
/// destination does. The checker can widen an ascii literal itself to
/// `string` at the call, which retypes the node while its Swift surface
/// stays the byte array, so the literal payload decides; a `littera`-typed
/// literal is the char and never decodes here.
fn write_text_arg(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ascii_payload = matches!(
        &expr.kind,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Ascii(_))
    );
    if ascii_payload || super::is_ascii_carrier(codegen, expr) {
        writer.write("String(decoding: ");
        generate_expr(codegen, expr, writer)?;
        writer.write(", as: UTF8.self)");
    } else {
        generate_expr(codegen, expr, writer)?;
    }
    Ok(())
}

fn write_text_args(
    codegen: &SwiftCodegen<'_>,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for arg in args {
        writer.write(", ");
        write_text_arg(codegen, &arg.expr, writer)?;
    }
    Ok(())
}

/// `{ closure }(receiver, args…)`.
fn write_applied(
    codegen: &SwiftCodegen<'_>,
    closure: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    writer.write(closure);
    writer.write(" }(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    write_args(codegen, args, writer)?;
    writer.write(")");
    Ok(())
}

/// need 7797c432: the checked list window (`sectio`) and count (`prima`)
/// report on the error channel the way the `at` read does — Swift's range
/// subscript traps and `prefix` trims, so the bounds are tested here and the
/// fault's payload is data, never prose.
pub(super) fn write_checked_list_slice_take(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    element: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    try_prefix: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_ty = type_to_swift(codegen, element)?;
    let closure = match op {
        MirCollectionOp::Take => checked_take_closure(&element_ty),
        MirCollectionOp::TakeLast => checked_take_last_closure(&element_ty),
        MirCollectionOp::DropFirst => checked_drop_closure(&element_ty),
        _ => checked_slice_closure(&element_ty),
    };
    // The checked closure's fault payload travels in the `FaberRuntimeError`
    // wrapper, so the prologue must import the runtime package.
    codegen.uses_runtime_error.set(true);
    // An unhandled out-of-range slice/take aborts with the thrown fault
    // payload; Swift's `try!` would trap with its own wording instead.
    let unhandled = try_prefix == "try! ";
    if unhandled {
        codegen.uses_try_bang.set(true);
    }
    codegen.uses_trap_helpers.set(true);
    if unhandled {
        writer.write("faberTryBang { try ");
    } else {
        writer.write(try_prefix);
    }
    write_applied(codegen, &closure, receiver, args, writer)?;
    if unhandled {
        writer.write(" }");
    }
    Ok(())
}

/// Lower `receiver.method(args)` when the catalog names a text or number
/// intrinsic for the receiver. Returns `false` when the call is not one, so
/// the caller keeps its ordinary method emission.
pub(super) fn try_generate_receiver_intrinsic(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if args.iter().any(|arg| arg.spread || arg.name.is_some()) {
        return Ok(false);
    }
    let Some(receiver_ty) = receiver.ty else {
        return Ok(false);
    };
    let Some(family) = family(codegen, receiver_ty) else {
        return Ok(false);
    };
    let method_name = codegen.resolve_symbol(method);
    let is_rounding_glyph = method_name.starts_with("__faber_glyph_round:");
    let lookup_name = if method_name == "__faber_glyph_power:direct" {
        "power"
    } else {
        method_name
            .strip_prefix("__faber_glyph_round:")
            .unwrap_or(method_name)
    };
    let Some(entry) =
        lookup_method_for_type_id(receiver_ty, codegen.types, lookup_name, args.len())
    else {
        return Ok(false);
    };
    if let radix_intrinsics::IntrinsicMirKind::FloatClassification(predicate) = entry.mir_kind {
        writer.write("(");
        super::generate_expr(codegen, receiver, writer)?;
        writer.write(")");
        writer.write(match predicate {
            radix_types::FloatClassification::Finite => ".isFinite",
            radix_types::FloatClassification::Infinite => ".isInfinite",
            radix_types::FloatClassification::Nan => ".isNaN",
        });
        return Ok(true);
    }
    if let radix_intrinsics::IntrinsicMirKind::CharClassification(predicate) = entry.mir_kind {
        match codegen.ty(receiver_ty) {
            Type::BoundedString { .. } => {
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(").unicodeScalars.first!");
            }
            Type::BoundedAscii { .. } => {
                writer.write("String(decoding: ");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(", as: UTF8.self).unicodeScalars.first!");
            }
            _ => {
                writer.write("(");
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write(")");
            }
        }
        writer.write(match predicate {
            radix_types::CharClassification::Digit => {
                ".properties.generalCategory == .decimalNumber"
            }
            radix_types::CharClassification::Letter => ".properties.isAlphabetic",
            radix_types::CharClassification::Space => ".properties.isWhitespace",
            radix_types::CharClassification::Upper => ".properties.isUppercase",
            radix_types::CharClassification::Lower => ".properties.isLowercase",
            radix_types::CharClassification::Control => ".properties.generalCategory == .control",
            radix_types::CharClassification::Ascii => ".isASCII",
        });
        return Ok(true);
    }
    if matches!(
        entry.mir_kind,
        radix_intrinsics::IntrinsicMirKind::TextBytesView
    ) {
        return Err(CodegenError::not_yet(
            "text byte views are not supported on the Swift target yet",
            vec![DiagnosticArg::new(
                "issue",
                "text_bytes_view_target_unsupported_not_yet",
            )],
        ));
    }
    let Some(op) = mir_collection_op(entry) else {
        if family == Family::Float
            && matches!(
                radix_intrinsics::IntrinsicId::from_canonical_key(entry.faber_name),
                Some(radix_intrinsics::IntrinsicId::Gelu | radix_intrinsics::IntrinsicId::Silu)
            )
        {
            return Err(CodegenError::not_yet(
                "Swift scalar activation is not supported yet",
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_scalar_activation_unsupported",
                )],
            ));
        }
        return Ok(false);
    };
    match family {
        Family::Text => write_text(codegen, op, receiver, args, false, writer),
        Family::BoundedAsciiText
            if matches!(
                op,
                MirCollectionOp::Length
                    | MirCollectionOp::IsEmpty
                    | MirCollectionOp::Index
                    | MirCollectionOp::Contains
                    | MirCollectionOp::EndsWith
                    | MirCollectionOp::Lowercase
                    | MirCollectionOp::Replace
                    | MirCollectionOp::Slice
                    | MirCollectionOp::Split
                    | MirCollectionOp::StartsWith
                    | MirCollectionOp::TextEscape
                    | MirCollectionOp::Trim
                    | MirCollectionOp::Uppercase
            ) =>
        {
            write_text(codegen, op, receiver, args, true, writer)
        }
        Family::BoundedAsciiText => Ok(false),
        Family::Integer => write_integer(codegen, op, receiver_ty, receiver, writer),
        Family::Float if matches!(op, MirCollectionOp::Atan2 | MirCollectionOp::Hypot) => {
            write_atan2(
                codegen,
                receiver_ty,
                receiver,
                args,
                if matches!(op, MirCollectionOp::Hypot) {
                    "hypot"
                } else {
                    "atan2"
                },
                writer,
            )
        }
        Family::Float if op == MirCollectionOp::Fma => {
            write_fma(codegen, receiver_ty, receiver, args, writer)
        }
        Family::Float if op == MirCollectionOp::Ldexp => {
            write_ldexp(codegen, receiver_ty, receiver, args, writer)
        }
        Family::Float => write_float(
            codegen,
            op,
            is_rounding_glyph,
            receiver_ty,
            receiver,
            writer,
        ),
        Family::List(element) => write_list(codegen, op, element, receiver, args, writer),
        Family::ByteList
            if matches!(
                op,
                MirCollectionOp::Slice
                    | MirCollectionOp::Take
                    | MirCollectionOp::TakeLast
                    | MirCollectionOp::DropFirst
            ) =>
        {
            Err(byte_list_window_unsupported(op))
        }
        Family::ByteList => Ok(false),
        Family::Map => write_map(codegen, op, receiver, writer),
        Family::Set => write_set(codegen, op, receiver, args, writer),
        Family::Range(element) => {
            write_intervallum(codegen, op, receiver_ty, element, receiver, args, writer)
        }
        Family::Regex => write_regex(codegen, op, receiver, args, writer),
        Family::Match => write_match(codegen, op, receiver, args, writer),
    }
}

/// Whether `receiver.method(args…)` is `text.escape` (`munita`): the one
/// regex operation whose receiver is a text, so it is the one that makes a
/// program with no `regex` value import the runtime.
pub(crate) fn is_text_escape(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    arg_count: usize,
) -> bool {
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    if !matches!(
        family(codegen, receiver_ty),
        Some(Family::Text | Family::BoundedAsciiText)
    ) {
        return false;
    }
    lookup_method_for_type_id(
        receiver_ty,
        codegen.types,
        codegen.resolve_symbol(method),
        arg_count,
    )
    .and_then(mir_collection_op)
        == Some(MirCollectionOp::TextEscape)
}

/// `Regex.<helper>(receiver, args…)` through the runtime-helper table.
fn write_runtime_call(
    codegen: &SwiftCodegen<'_>,
    item: &RuntimeItem,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&runtime_spelling(item)?);
    writer.write("(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    write_args(codegen, args, writer)?;
    writer.write(")");
    Ok(())
}

/// The `regex` operations. `muta` is one registry row for both forms; a
/// closure literal in the replacement slot picks the closure form.
fn write_regex(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let item = match op {
        MirCollectionOp::RegexMatches => &REGEX_MATCHES,
        MirCollectionOp::RegexFind => &REGEX_FIND,
        MirCollectionOp::RegexFindAll => &REGEX_FIND_ALL,
        MirCollectionOp::RegexSplit => &REGEX_SPLIT,
        MirCollectionOp::RegexReplace
            if args
                .get(1)
                .is_some_and(|arg| matches!(arg.expr.kind, HirExpressionKind::Closure(..))) =>
        {
            &REGEX_REPLACE_EACH
        }
        MirCollectionOp::RegexReplace => &REGEX_REPLACE,
        _ => return Ok(false),
    };
    write_runtime_call(codegen, item, receiver, args, writer)?;
    Ok(true)
}

/// The five match accessors.
fn write_match(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let item = match op {
        MirCollectionOp::MatchText => &REGEX_MATCH_TEXT,
        MirCollectionOp::MatchStart => &REGEX_MATCH_START,
        MirCollectionOp::MatchEnd => &REGEX_MATCH_END,
        MirCollectionOp::MatchGroup => &REGEX_MATCH_GROUP,
        MirCollectionOp::MatchNamed => &REGEX_MATCH_NAMED,
        _ => return Ok(false),
    };
    write_runtime_call(codegen, item, receiver, args, writer)?;
    Ok(true)
}

/// `receiver.member(label: arg)` over a `Set`; the one value argument is
/// absent for none-argument calls and unlabelled when `label` is empty.
fn write_set_member(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    member: &str,
    label: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(".");
    writer.write(member);
    writer.write("(");
    writer.write(label);
    if let Some(arg) = args.first() {
        generate_expr(codegen, &arg.expr, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// `map` shape reads: `claves` answers the keys, `valores` the values, each
/// as a `list` in the map's unspecified order.
fn write_map(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match op {
        MirCollectionOp::Keys => {
            writer.write("Array((");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(").keys)");
        }
        MirCollectionOp::Values => {
            writer.write("Array((");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(").values)");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_set(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let (member, label) = match op {
        MirCollectionOp::Append => ("insert", ""),
        MirCollectionOp::Contains => ("contains", ""),
        MirCollectionOp::Union => ("union", ""),
        MirCollectionOp::Intersection => ("intersection", ""),
        MirCollectionOp::Difference => ("subtracting", ""),
        MirCollectionOp::SymmetricDifference => ("symmetricDifference", ""),
        MirCollectionOp::IsSubset => ("isSubset", "of: "),
        MirCollectionOp::IsSuperset => ("isSuperset", "of: "),
        MirCollectionOp::IsStrictSubset => ("isStrictSubset", "of: "),
        MirCollectionOp::IsStrictSuperset => ("isStrictSuperset", "of: "),
        MirCollectionOp::Delete => {
            // `remove` answers the removed element; the runner answers whether
            // anything was removed.
            writer.write("(");
            write_set_member(codegen, receiver, "remove", "", args, writer)?;
            writer.write(" != nil)");
            return Ok(true);
        }
        _ => return Ok(false),
    };
    write_set_member(codegen, receiver, member, label, args, writer)?;
    Ok(true)
}

/// First-index winner of a numeric list, `nil` when it is empty. A float
/// list skips NaN while a number participates and keeps index 0 when every
/// element is NaN (the runner's `arg_extremum_replaces`).
fn arg_extremum_closure(element_ty: &str, family: Family, want_max: bool) -> String {
    let better = if want_max { ">" } else { "<" };
    let replaces = if family == Family::Float {
        format!(
            "if xs[b].isNaN {{ if !xs[i].isNaN {{ best = i }} }} \
             else if !xs[i].isNaN && xs[i] {better} xs[b] {{ best = i }}"
        )
    } else {
        format!("if xs[i] {better} xs[b] {{ best = i }}")
    };
    format!(
        "(xs: [{element_ty}]) -> Int? in var best: Int? = nil; \
         for i in xs.indices {{ if let b = best {{ {replaces} }} else {{ best = i }} }}; \
         return best"
    )
}

fn arg_extremum_unsupported(op: MirCollectionOp) -> CodegenError {
    CodegenError::not_yet(
        "argmaxima/argminima over a non-numeric list is not supported in the Swift backend"
            .to_owned(),
        vec![
            DiagnosticArg::new("issue", "swift_arg_extremum_element_unsupported"),
            DiagnosticArg::new("op", format!("{op:?}")),
        ],
    )
}

fn byte_list_window_unsupported(op: MirCollectionOp) -> CodegenError {
    CodegenError::not_yet(
        "checked byte-list window operations are not supported in the Swift backend".to_owned(),
        vec![
            DiagnosticArg::new("issue", "swift_byte_list_window_unsupported"),
            DiagnosticArg::new("op", format!("{op:?}")),
        ],
    )
}

/// Foundation has no `expm1` or `log1p` to call; the named refusal keeps the
/// small-operand accuracy contract instead of a composed approximation.
fn scalar_math_unsupported(function: MirMathFunction) -> CodegenError {
    CodegenError::not_yet(
        "the elementary math method is not supported in the Swift backend".to_owned(),
        vec![
            DiagnosticArg::new("issue", "swift_scalar_math_unsupported"),
            DiagnosticArg::new("function", format!("{function:?}")),
        ],
    )
}

/// The checked `sectio` window: `0 <= lo && lo <= hi && hi <= src.count`; the
/// fault carries the requested bounds and the list length as data.
fn checked_slice_closure(element_ty: &str) -> String {
    format!(
        "(src: [{element_ty}], lo: Int, hi: Int) throws -> [{element_ty}] in \
         guard 0 <= lo && lo <= hi && hi <= src.count else {{ \
         throw FaberRuntimeError.error(\"slice_out_of_range \\(lo) \\(hi) \\(src.count)\") }}; \
         return Array(src[lo..<hi])"
    )
}

/// The checked `prima` count: `0 <= n && n <= src.count`; the fault carries
/// the requested count and the list length as data.
fn checked_take_closure(element_ty: &str) -> String {
    format!(
        "(src: [{element_ty}], n: Int) throws -> [{element_ty}] in \
         guard 0 <= n && n <= src.count else {{ \
         throw FaberRuntimeError.error(\"take_out_of_range \\(n) \\(src.count)\") }}; \
         return Array(src[0..<n])"
    )
}

fn checked_take_last_closure(element_ty: &str) -> String {
    format!(
        "(src: [{element_ty}], n: Int) throws -> [{element_ty}] in \
         guard 0 <= n && n <= src.count else {{ \
         throw FaberRuntimeError.error(\"take_last_out_of_range \\(n) \\(src.count)\"); }}; \
         return Array(src[(src.count - n)...])"
    )
}

fn checked_drop_closure(element_ty: &str) -> String {
    format!(
        "(src: [{element_ty}], n: Int) throws -> [{element_ty}] in \
         guard 0 <= n && n <= src.count else {{ \
         throw FaberRuntimeError.error(\"drop_out_of_range \\(n) \\(src.count)\"); }}; \
         return Array(src[n...])"
    )
}

fn write_list(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    element: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let element_family = family(codegen, element);
    match op {
        MirCollectionOp::Slice if args.len() == 2 => {
            write_checked_list_slice_take(
                codegen,
                op,
                element,
                receiver,
                args,
                codegen.at_read_try(),
                writer,
            )?;
        }
        MirCollectionOp::Take if args.len() == 1 => {
            write_checked_list_slice_take(
                codegen,
                op,
                element,
                receiver,
                args,
                codegen.at_read_try(),
                writer,
            )?;
        }
        MirCollectionOp::TakeLast | MirCollectionOp::DropFirst if args.len() == 1 => {
            write_checked_list_slice_take(
                codegen,
                op,
                element,
                receiver,
                args,
                codegen.at_read_try(),
                writer,
            )?;
        }
        MirCollectionOp::Join if args.len() == 1 => {
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(".joined(separator: ");
            write_text_arg(codegen, &args[0].expr, writer)?;
            writer.write(")");
        }
        MirCollectionOp::ArgMax | MirCollectionOp::ArgMin => {
            let Some(scalar @ (Family::Integer | Family::Float)) = element_family else {
                return Err(arg_extremum_unsupported(op));
            };
            let element_ty = type_to_swift(codegen, element)?;
            let closure = arg_extremum_closure(&element_ty, scalar, op == MirCollectionOp::ArgMax);
            write_applied(codegen, &closure, receiver, &[], writer)?;
        }
        MirCollectionOp::Sort => {
            let order = match element_family {
                Some(Family::Integer) => None,
                Some(Family::Float) => Some(FLOAT_TOTAL_ORDER),
                Some(Family::Text) => Some(TEXT_CODE_POINT_ORDER),
                _ => return Ok(false),
            };
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            match order {
                None => writer.write(".sorted()"),
                Some(by) => {
                    writer.write(".sorted(by: ");
                    writer.write(by);
                    writer.write(")");
                }
            }
        }
        // SCR-09M-c: the elementwise clamp twins — `maximus(k)` lifts every
        // element to at least `k`, `minimus(k)` caps it at `k`.
        MirCollectionOp::Maximum | MirCollectionOp::Minimum => {
            let Some(bound) = args.first() else {
                return Ok(false);
            };
            let body = match element_family {
                Some(Family::Integer) => {
                    let member = if op == MirCollectionOp::Maximum {
                        "max"
                    } else {
                        "min"
                    };
                    format!("Swift.{member}(x, b)")
                }
                Some(Family::Float) => ieee_extremum_body(op == MirCollectionOp::Maximum, "x", "b"),
                _ => return Ok(false),
            };
            let element_ty = type_to_swift(codegen, element)?;
            let closure = format!(
                "(xs: [{element_ty}], b: {element_ty}) -> [{element_ty}] in xs.map {{ x in {body} }}"
            );
            write_applied(
                codegen,
                &closure,
                receiver,
                std::slice::from_ref(bound),
                writer,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The IEEE extremum law the Rust emitter spells (`ieee_extremum_body`): NaN
/// propagates through `x + b`, and a signed-zero tie answers the sign the
/// operation names.
fn ieee_extremum_body(is_max: bool, l: &str, r: &str) -> String {
    let (cmp, sign) = if is_max {
        (">", "plus")
    } else {
        ("<", "minus")
    };
    format!(
        "if {l}.isNaN || {r}.isNaN {{ {l} + {r} }} else if {l} {cmp} {r} || ({l} == {r} && {l}.sign == .{sign}) {{ {l} }} else {{ {r} }}"
    )
}

/// IEEE 754 totalOrder, strict: `-NaN < -inf < … < -0.0 < +0.0 < … < +NaN`.
pub(super) const FLOAT_TOTAL_ORDER: &str = "{ $0.isTotallyOrdered(belowOrEqualTo: $1) \
     && !$1.isTotallyOrdered(belowOrEqualTo: $0) }";

/// Text orders by Unicode scalar value, not Swift's canonical-equivalence order.
pub(super) const TEXT_CODE_POINT_ORDER: &str =
    "{ $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }";

fn write_text_receiver(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    bounded_ascii: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if bounded_ascii {
        writer.write("String(decoding: ");
    }
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    if bounded_ascii {
        writer.write(", as: UTF8.self)");
    }
    Ok(())
}

fn write_text_helper_call(
    codegen: &SwiftCodegen<'_>,
    helper: &str,
    receiver: &HirExpression,
    args: &[HirCallArg],
    bounded_ascii: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(helper);
    writer.write("(");
    write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
    write_text_args(codegen, args, writer)?;
    writer.write(")");
    Ok(())
}

fn write_text(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver: &HirExpression,
    args: &[HirCallArg],
    bounded_ascii: bool,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match op {
        MirCollectionOp::Length => {
            write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
            writer.write(".unicodeScalars.count");
        }
        MirCollectionOp::IsEmpty => {
            write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
            writer.write(".isEmpty");
        }
        MirCollectionOp::Uppercase => {
            write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
            writer.write(".uppercased()");
        }
        MirCollectionOp::StartsWith => {
            write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
            writer.write(".unicodeScalars.starts(with: ");
            write_text_arg(codegen, &args[0].expr, writer)?;
            writer.write(".unicodeScalars)");
        }
        MirCollectionOp::EndsWith => {
            write_text_receiver(codegen, receiver, bounded_ascii, writer)?;
            writer.write(".unicodeScalars.reversed().starts(with: ");
            write_text_arg(codegen, &args[0].expr, writer)?;
            writer.write(".unicodeScalars.reversed())");
        }
        MirCollectionOp::Contains => write_text_helper_call(
            codegen,
            "faberTextContains",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::Slice => {
            codegen.uses_runtime_error.set(true);
            let try_prefix = codegen.at_read_try();
            let unhandled = try_prefix == "try! ";
            if unhandled {
                codegen.uses_try_bang.set(true);
                codegen.uses_trap_helpers.set(true);
                writer.write("faberTryBang { try ");
            } else {
                writer.write(try_prefix);
            }
            write_text_helper_call(
                codegen,
                "faberTextSlice",
                receiver,
                args,
                bounded_ascii,
                writer,
            )?;
            if unhandled {
                writer.write(" }");
            }
        }
        // WHY: `textus.get(i)` / `accipe(i)` is `Unicode.Scalar?`: the i-th
        // Unicode scalar (`char ∪ none`), nil for a negative or too-large index.
        MirCollectionOp::Index => write_text_helper_call(
            codegen,
            "faberTextGet",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::Lowercase => write_text_helper_call(
            codegen,
            "faberTextLowercase",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::Trim => write_text_helper_call(
            codegen,
            "faberTextTrim",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::Split => write_text_helper_call(
            codegen,
            "faberTextSplit",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::Replace => write_text_helper_call(
            codegen,
            "faberTextReplace",
            receiver,
            args,
            bounded_ascii,
            writer,
        )?,
        MirCollectionOp::TextEscape => {
            write_runtime_call(codegen, &REGEX_ESCAPE, receiver, args, writer)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Whether `ty` is an integer carrier with signed ordering and the interval
/// operations implemented below (the runner's cardinality contract).
pub(super) fn is_signed_interval_integer(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int)
            | Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32 | NumericWidth::I64,
            ) => return true,
            _ => return false,
        }
    }
}

/// Emit membership for the tuple carrier used by a stored range.
pub(super) fn write_intervallum_contains(
    codegen: &SwiftCodegen<'_>,
    interval_ty: TypeId,
    interval: &HirExpression,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let mut ty = interval_ty;
    let element = loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Range(element, _) => break *element,
            _ => return Ok(false),
        }
    };
    if !is_signed_interval_integer(codegen, element) {
        return Ok(false);
    }
    let interval_swift = type_to_swift(codegen, interval_ty)?;
    let element_swift = type_to_swift(codegen, element)?;
    writer.write("({ (r: ");
    writer.write(&interval_swift);
    writer.write(", x: ");
    writer.write(&element_swift);
    writer.write(") -> Bool in let empty = r.4 && r.1 < r.0; if empty { return false }; let ascending = r.4 || r.0 <= r.1; let inside = ascending ? (x >= r.0 && (r.2 ? x <= r.1 : x < r.1)) : (x <= r.0 && (r.2 ? x >= r.1 : x > r.1)); if !inside { return false }; let step = Int64(r.3); if step <= 0 { faberFail(\"interval step must be positive\", 70) }; let start = Int64(r.0); let value = Int64(x); let offset = ascending ? UInt64(bitPattern: value) &- UInt64(bitPattern: start) : UInt64(bitPattern: start) &- UInt64(bitPattern: value); return offset % UInt64(step) == 0 })(");
    generate_expr(codegen, interval, writer)?;
    writer.write(", ");
    super::ops::write_membership_probe_value(codegen, item, element, true, writer)?;
    writer.write(")");
    codegen.uses_trap_helpers.set(true);
    Ok(true)
}

/// Emit interval algebra over the tuple carrier. Intersections and unions
/// intentionally drop the stride, matching the runner; the result's stride is
/// therefore one.
fn write_intervallum(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver_ty: TypeId,
    element: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let interval_ty = type_to_swift(codegen, receiver_ty)?;
    match op {
        MirCollectionOp::IntervalClamp if args.len() == 1 => {
            let arg_is_range = args[0]
                .expr
                .ty
                .is_some_and(|ty| matches!(family(codegen, ty), Some(Family::Range(_))));
            if arg_is_range {
                codegen.uses_trap_helpers.set(true);
                let elem_ty = type_to_swift(codegen, element)?;
                let closure = format!(
                    "(a: {interval_ty}, b: {interval_ty}) -> {interval_ty} in let aEmpty = (a.4 && a.1 < a.0) || (!a.2 && a.0 == a.1); let bEmpty = (b.4 && b.1 < b.0) || (!b.2 && b.0 == b.1); if aEmpty || bEmpty {{ faberFail(\"interval clamp produced an empty interval\", 70) }}; let aAsc = a.0 <= a.1; let aRawLo = aAsc ? a.0 : a.1; let aRawHi = aAsc ? a.1 : a.0; let aLo = (!a.2 && !aAsc) ? aRawLo + 1 : aRawLo; let aHi = (!a.2 && aAsc) ? aRawHi - 1 : aRawHi; let bAsc = b.0 <= b.1; let bRawLo = bAsc ? b.0 : b.1; let bRawHi = bAsc ? b.1 : b.0; let bLo = (!b.2 && !bAsc) ? bRawLo + 1 : bRawLo; let bHi = (!b.2 && bAsc) ? bRawHi - 1 : bRawHi; let lo = Swift.max(aLo, bLo); let hi = Swift.min(aHi, bHi); if lo > hi {{ faberFail(\"interval clamp produced an empty interval\", 70) }}; if aAsc {{ if !b.2 && hi < {elem_ty}.max {{ return (lo, hi + 1, false, b.3, a.4) }}; return (lo, hi, true, b.3, a.4) }}; if !b.2 && lo > {elem_ty}.min {{ return (hi, lo - 1, false, b.3, a.4) }}; return (hi, lo, true, b.3, a.4)"
                );
                write_applied(codegen, &closure, receiver, args, writer)?;
            } else if is_signed_interval_integer(codegen, element) {
                let elem_ty = type_to_swift(codegen, element)?;
                let closure = format!(
                    "(r: {interval_ty}, x: {elem_ty}) -> {elem_ty} in if (r.4 && r.1 < r.0) || (!r.2 && r.0 == r.1) {{ return x }}; let ascending = r.4 || r.0 <= r.1; let lo = ascending ? r.0 : r.1; let hi = ascending ? r.1 : r.0; let loValid = (!r.2 && !ascending) ? lo + 1 : lo; let hiValid = (!r.2 && ascending) ? hi - 1 : hi; return Swift.min(Swift.max(x, loValid), hiValid)"
                );
                write_applied(codegen, &closure, receiver, args, writer)?;
            } else {
                return Ok(false);
            }
        }
        MirCollectionOp::IntervalIntersect if args.len() == 1 => {
            // An implied empty operand holds no members, so the intersection
            // is empty: `nil`, whatever the other operand holds.
            let closure = format!(
                "(a: {interval_ty}, b: {interval_ty}) -> {interval_ty}? in if (a.4 && a.1 < a.0) || (b.4 && b.1 < b.0) {{ return nil }}; let start = Swift.max(a.0, b.0); let end = Swift.min(a.1, b.1); let inclusive = a.1 < b.1 ? a.2 : (b.1 < a.1 ? b.2 : (a.2 && b.2)); if start < end || (inclusive && start == end) {{ return (start, end, inclusive, 1, false) }}; return nil"
            );
            write_applied(codegen, &closure, receiver, args, writer)?;
        }
        MirCollectionOp::IntervalUnion if args.len() == 1 => {
            // An implied empty operand contributes nothing: the union is the
            // other interval, its inclusion and direction preserved. Two
            // implied empties union to the first, still empty. An equal-bound
            // exclusive operand (`exclusive 0`) is empty too, implied or
            // explicit: it holds no members, so the union is the other side
            // before any overlap arithmetic. Nonempty operands keep the
            // overlap calculation; a real gap stays `nil`.
            let closure = format!(
                "(a: {interval_ty}, b: {interval_ty}) -> {interval_ty}? in let aEmpty = (a.4 && a.1 < a.0) || (!a.2 && a.0 == a.1); let bEmpty = (b.4 && b.1 < b.0) || (!b.2 && b.0 == b.1); if aEmpty && bEmpty {{ return (a.0, a.1, a.2, 1, a.4) }}; if aEmpty {{ return (b.0, b.1, b.2, 1, b.4) }}; if bEmpty {{ return (a.0, a.1, a.2, 1, a.4) }}; let leftFirst = a.0 <= b.0; let start = leftFirst ? a.0 : b.0; let firstEnd = leftFirst ? a.1 : b.1; let secondStart = leftFirst ? b.0 : a.0; if secondStart > firstEnd {{ return nil }}; let end = Swift.max(a.1, b.1); let inclusive = a.1 < b.1 ? b.2 : (b.1 < a.1 ? a.2 : (a.2 || b.2)); return (start, end, inclusive, 1, false)"
            );
            write_applied(codegen, &closure, receiver, args, writer)?;
        }
        MirCollectionOp::IntervalLength
            if args.is_empty() && is_signed_interval_integer(codegen, element) =>
        {
            codegen.uses_trap_helpers.set(true);
            let closure = format!(
                "(r: {interval_ty}) -> Int in let start = Int64(r.0); let end = Int64(r.1); let step = Int64(r.3); if step <= 0 {{ faberFail(\"interval step must be positive\", 70) }}; if r.4 && r.1 < r.0 {{ return 0 }}; let span: UInt64 = (r.4 || start <= end) ? UInt64(bitPattern: end) &- UInt64(bitPattern: start) : UInt64(bitPattern: start) &- UInt64(bitPattern: end); let stride = UInt64(step); let quotient = span / stride; let remainder = span % stride; if r.2 {{ return quotient >= UInt64(Int.max) ? Int.max : Int(quotient + 1) }}; let extra: UInt64 = remainder == 0 ? 0 : 1; return quotient >= UInt64(Int.max) ? Int.max : Int(quotient + extra)"
            );
            write_applied(codegen, &closure, receiver, &[], writer)?;
        }
        MirCollectionOp::IntervalContains if args.len() == 1 => {
            if !write_intervallum_contains(codegen, receiver_ty, receiver, &args[0].expr, writer)? {
                return Ok(false);
            }
        }
        MirCollectionOp::IsSubset
        | MirCollectionOp::IsSuperset
        | MirCollectionOp::IsStrictSubset
        | MirCollectionOp::IsStrictSuperset
            if args.len() == 1 =>
        {
            let strict = matches!(
                op,
                MirCollectionOp::IsStrictSubset | MirCollectionOp::IsStrictSuperset
            );
            let reversed = matches!(
                op,
                MirCollectionOp::IsSuperset | MirCollectionOp::IsStrictSuperset
            );
            let (inner_var, outer_var) = if reversed { ("b", "a") } else { ("a", "b") };
            let strict_lit = if strict { "true" } else { "false" };
            let closure = format!(
                "(a: {interval_ty}, b: {interval_ty}) -> Bool in let i = {inner_var}; let o = {outer_var}; let iEmpty = (i.4 && (i.2 ? i.1 < i.0 : i.1 <= i.0)) || (!i.4 && !i.2 && i.0 == i.1); let oEmpty = (o.4 && (o.2 ? o.1 < o.0 : o.1 <= o.0)) || (!o.4 && !o.2 && o.0 == o.1); if iEmpty && oEmpty {{ return !{strict_lit} }}; if iEmpty {{ return true }}; if oEmpty {{ return false }}; let iAsc = i.4 || i.0 <= i.1; let iLo = iAsc ? i.0 : (i.2 ? i.1 : i.1 + 1); let iHi = iAsc ? (i.2 ? i.1 : i.1 - 1) : i.0; let oAsc = o.4 || o.0 <= o.1; let oLo = oAsc ? o.0 : (o.2 ? o.1 : o.1 + 1); let oHi = oAsc ? (o.2 ? o.1 : o.1 - 1) : o.0; return oLo <= iLo && iHi <= oHi && (!{strict_lit} || oLo < iLo || iHi < oHi)"
            );
            write_applied(codegen, &closure, receiver, args, writer)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Absolute value through the module-qualified free function, shared by the
/// integer and float families.
fn write_absolute(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("Swift.abs(");
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(")");
    Ok(())
}

fn write_integer(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    receiver_ty: TypeId,
    receiver: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match op {
        MirCollectionOp::Absolute => write_absolute(codegen, receiver, writer)?,
        MirCollectionOp::Signum => {
            let ty = type_to_swift(codegen, receiver_ty)?;
            write_applied(
                codegen,
                &format!("(x: {ty}) -> {ty} in x.signum()"),
                receiver,
                &[],
                writer,
            )?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Peel access markers, aliases, and refs to determine a scalar float width.
fn scalar_float_width(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> Option<NumericWidth> {
    ty = codegen.types.peel_access_marker(ty).1;
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Float) => return Some(NumericWidth::F64),
            Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. } => return Some(*width),
            _ => return None,
        }
    }
}

/// `a.fma(b, c)` as Swift's IEEE 754 fused `addingProduct` (`c + a * b`),
/// evaluating operands `a`, `b`, `c` once in source order via an immediately
/// applied typed closure so float literals infer at the receiver's own width.
fn write_fma(
    codegen: &SwiftCodegen<'_>,
    receiver_ty: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [b, c] = args else {
        return Ok(false);
    };
    let ty = match scalar_float_width(codegen, receiver_ty) {
        Some(NumericWidth::F64) => "Double",
        Some(NumericWidth::F32) => "Float",
        _ => {
            return Err(CodegenError::not_yet(
                "Swift scalar `fma` is not supported for this float width",
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_scalar_fma_width_unsupported",
                )],
            ));
        }
    };
    writer.write(&format!(
        "{{ (_a: {ty}, _b: {ty}, _c: {ty}) -> {ty} in _c.addingProduct(_a, _b) }}("
    ));
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(", ");
    generate_expr(codegen, &b.expr, writer)?;
    writer.write(", ");
    generate_expr(codegen, &c.expr, writer)?;
    writer.write(")");
    Ok(true)
}

/// `x.ldexp(k)` as exact single-rounded IEEE 754 `x * 2^k` in pure Swift stdlib.
///
/// WHY: `Foundation.ldexp` is deprecated, `Foundation.scalbn` has inconsistent
/// exponent parameter types across Darwin/Linux and `Float`/`Double`, and both
/// Darwin `scalbn` and `Double(sign:exponent:significand:)` double-round on
/// subnormal boundaries. The pure-stdlib scaling closure requires no imports,
/// uses `Int(clamping:)` so wide signed/unsigned exponents never trap or wrap,
/// and matches single-rounded IEEE 754 on both `Double` and `Float`.
fn write_ldexp(
    codegen: &SwiftCodegen<'_>,
    receiver_ty: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [exp] = args else {
        return Ok(false);
    };
    match scalar_float_width(codegen, receiver_ty) {
        Some(NumericWidth::F64) => {
            writer.write(
                "{ (_x: Double, _k: Int) -> Double in var x = _x; \
                 var n = Swift.max(-10000, Swift.min(10000, _k)); \
                 if n > 1023 { x *= Double(bitPattern: 0x7fe0000000000000); n -= 1023; \
                 if n > 1023 { x *= Double(bitPattern: 0x7fe0000000000000); n -= 1023; \
                 if n > 1023 { n = 1023 } } } \
                 else if n < -1022 { x *= Double(bitPattern: 0x0360000000000000); n += 969; \
                 if n < -1022 { x *= Double(bitPattern: 0x0360000000000000); n += 969; \
                 if n < -1022 { n = -1022 } } }; \
                 return x * Double(bitPattern: UInt64(n + 1023) << 52) }(",
            );
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(", Int(clamping: ");
            generate_expr(codegen, &exp.expr, writer)?;
            writer.write("))");
        }
        Some(NumericWidth::F32) => {
            writer.write(
                "{ (_x: Float, _k: Int) -> Float in let n = Swift.max(-500, Swift.min(500, _k)); \
                 return Float(Double(_x) * Double(bitPattern: UInt64(n + 1023) << 52)) }(",
            );
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(", Int(clamping: ");
            generate_expr(codegen, &exp.expr, writer)?;
            writer.write("))");
        }
        _ => {
            return Err(CodegenError::not_yet(
                "Swift scalar `ldexp` is not supported for this float width",
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_scalar_ldexp_width_unsupported",
                )],
            ));
        }
    }
    Ok(true)
}

/// `y.atan2(x)` as Foundation's `atan2`; a `Float` pair computes in `Double`
/// and rounds back, as the runner stores the result.
fn write_atan2(
    codegen: &SwiftCodegen<'_>,
    receiver_ty: TypeId,
    receiver: &HirExpression,
    args: &[HirCallArg],
    name: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let [x] = args else {
        return Ok(false);
    };
    let narrow = scalar_float_width(codegen, receiver_ty) == Some(NumericWidth::F32);
    writer.write(if narrow {
        "Float(Foundation."
    } else {
        "Foundation."
    });
    writer.write(name);
    writer.write(if narrow { "(Double(" } else { "(" });
    generate_narrowed_use_expr(codegen, receiver, writer)?;
    writer.write(if narrow { "), Double(" } else { ", " });
    generate_expr(codegen, &x.expr, writer)?;
    writer.write(if narrow { ")))" } else { ")" });
    Ok(true)
}

fn write_float(
    codegen: &SwiftCodegen<'_>,
    op: MirCollectionOp,
    is_rounding_glyph: bool,
    receiver_ty: TypeId,
    receiver: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match op {
        MirCollectionOp::Absolute => write_absolute(codegen, receiver, writer)?,
        MirCollectionOp::Signum => {
            let ty = type_to_swift(codegen, receiver_ty)?;
            write_applied(
                codegen,
                &format!("(x: {ty}) -> {ty} in x.isNaN ? x : (x.sign == .minus ? -1.0 : 1.0)"),
                receiver,
                &[],
                writer,
            )?;
        }
        MirCollectionOp::ScalarMath(function) => {
            // WHY: Foundation's free functions are IEEE (NaN on a domain miss,
            // infinity on overflow) and overloaded for `Double` and `Float`,
            // so the receiver's own width carries through; the module-qualified
            // name stays reachable when a user binding shadows `log` or `exp`.
            // Foundation has no `expm1`/`log1p`, so the backend refuses those
            // two by name rather than substituting `exp(x) - 1` or `log(1 + x)`,
            // which round away the small-operand accuracy they exist for.
            let name = match function {
                MirMathFunction::Expm1 | MirMathFunction::Log1p => {
                    return Err(scalar_math_unsupported(function));
                }
                // Foundation has no reciprocal-root, signum, or ties-to-even round
                // free function matching Faber semantics here.
                MirMathFunction::Rsqrt | MirMathFunction::Sign | MirMathFunction::Round => {
                    return Err(scalar_math_unsupported(function));
                }
                MirMathFunction::Sqrt => "sqrt",
                MirMathFunction::Cbrt => "cbrt",
                MirMathFunction::Exp => "exp",
                MirMathFunction::Ln => "log",
                MirMathFunction::Log10 => "log10",
                MirMathFunction::Sin => "sin",
                MirMathFunction::Cos => "cos",
                MirMathFunction::Tan => "tan",
                MirMathFunction::Asin => "asin",
                MirMathFunction::Acos => "acos",
                MirMathFunction::Atan => "atan",
                MirMathFunction::Sinh => "sinh",
                MirMathFunction::Cosh => "cosh",
                MirMathFunction::Tanh => "tanh",
                MirMathFunction::Asinh => "asinh",
                MirMathFunction::Acosh => "acosh",
                MirMathFunction::Atanh => "atanh",
                MirMathFunction::Exp2 => "exp2",
                MirMathFunction::Log2 => "log2",
                MirMathFunction::Abs => "abs",
                MirMathFunction::Floor => "floor",
                MirMathFunction::Ceiling => "ceil",
                MirMathFunction::Truncate => "trunc",
            };
            writer.write(if matches!(function, MirMathFunction::Abs) {
                "Swift."
            } else {
                "Foundation."
            });
            writer.write(name);
            writer.write("(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        _ => {
            let Some(rule) = rounding_rule(op) else {
                return Ok(false);
            };
            if is_rounding_glyph {
                writer.write(&format!(
                    "{{ (x: Double) -> Int in let r = x.rounded({rule}); \
                     return r.isNaN ? 0 : (r >= 9223372036854775808.0 ? Int.max : \
                     (r <= -9223372036854775808.0 ? Int.min : Int(r))) }}(Double("
                ));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("))");
            } else {
                let try_prefix = codegen.at_read_try();
                let unhandled = try_prefix == "try! ";
                codegen.uses_runtime_error.set(true);
                if unhandled {
                    codegen.uses_try_bang.set(true);
                    codegen.uses_trap_helpers.set(true);
                    writer.write("faberTryBang { try ");
                } else {
                    writer.write(try_prefix);
                }
                writer.write(&format!(
                    "({{ (v: Double) throws -> Int in let t = v.rounded({rule}); \
                     guard t.isFinite, t >= -9223372036854775808.0, t < 9223372036854775808.0 else {{ \
                     throw FaberRuntimeError.error({:?}) }}; return Int(t) }})(Double(",
                    radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
                ));
                generate_narrowed_use_expr(codegen, receiver, writer)?;
                writer.write("))");
                if unhandled {
                    writer.write(" }");
                }
            }
        }
    }
    Ok(true)
}
