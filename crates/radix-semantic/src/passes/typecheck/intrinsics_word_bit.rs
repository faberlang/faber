//! Semantic typing, width admissibility, and rotate-argument checks for single-word bit methods.
//!
//! Enforces the prior work / prior work contract:
//! - Admits concrete fixed-width signed integers (`2 <= W <= 64`), unsigned integers
//!   (`1 <= W <= 64`), and concrete raw `bits[W]` / `verba[N]` (`1 <= W <= 64`).
//! - Rejects bare `int`/`signed`/`unsigned`/`inf` with `WordBitReceiverRequiresFixedWidth`
//!   before default-width normalization loses the bare distinction.
//! - Rejects oversized (`W > 64`), `signed[1]`, and symbolic/unresolved widths with
//!   `WordBitWidthOutOfRange`.
//! - Rejects `.bswap()` on non-byte-multiple widths with `WordBitBswapRequiresByteMultiple`.
//! - Validates `.rotl(k)`/`.rotr(k)` integer rotation counts and rejects statically negative
//!   constants (including folded expressions) with `WordBitRotateCountNegative`.

use radix_diagnostics::DiagnosticId;
use radix_hir::HirCallArg;
use radix_intrinsics::{IntrinsicReceiver, MethodIntrinsic};
use radix_lexer::Span;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable, WordBitOp};

use super::TypeChecker;
use super::integer_range::const_int_exact_named;

fn is_word_bit_canonical_key(name: &str) -> bool {
    radix_intrinsics::lookup_method_named(IntrinsicReceiver::WordBits, name).is_some()
}

fn word_bit_canonical_for_surface<'a>(
    checker: &TypeChecker<'a>,
    method_name: &'a str,
) -> Option<&'a str> {
    if let Some(pack) = checker.config.locale_pack {
        if let Some(canonical) = pack.intrinsic_canonical(IntrinsicReceiver::WordBits, method_name)
            && is_word_bit_canonical_key(canonical)
        {
            return Some(canonical);
        }
        if pack.metadata.id == "la" && is_word_bit_canonical_key(method_name) {
            return Some(method_name);
        }
        return None;
    }
    is_word_bit_canonical_key(method_name).then_some(method_name)
}

fn peel_alias_and_access(types: &TypeTable, mut ty: TypeId) -> TypeId {
    loop {
        let (_, peeled) = types.peel_access_marker(ty);
        match types.get(peeled) {
            Type::Alias(_, inner) => ty = *inner,
            _ => return peeled,
        }
    }
}

fn word_bit_width(types: &TypeTable, ty: TypeId) -> Option<u16> {
    match *types.get(peel_alias_and_access(types, ty)) {
        Type::SizedNumeric(Primitive::Int, width) => width.int_bit_width(),
        Type::Bits(width) => Some(width.bits_u16()),
        _ => None,
    }
}

fn is_word_bit_rotate_amount(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        let (_, peeled) = types.peel_access_marker(ty);
        match types.get(peeled) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => {
                return true;
            }
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. } => return width.integer_range().is_some(),
            _ => return false,
        }
    }
}

/// True for integer or raw-bit receivers excluded from `IntrinsicReceiver::WordBits`
/// that must still enter intrinsic method checking so word-bit calls get their named
/// width/fixed-width diagnostics instead of generic `UnknownMethod`.
pub(super) fn is_word_bit_rejected_receiver(ty: &Type) -> bool {
    match *ty {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. } => true,
        Type::SizedNumeric(Primitive::Int, width) => {
            width.int_bit_width().is_some_and(|bits| bits > 64)
                || matches!(width, NumericWidth::SignedBits(1))
        }
        Type::Bits(width) => width.bits() > 64,
        _ => false,
    }
}

/// Diagnose calls to any of the seven word-bit methods on integer or raw-bit receivers that
/// are intentionally excluded from `IntrinsicReceiver::WordBits` (bare unsized, `inf`,
/// oversized `W > 64`, `signed[1]`, or unresolved symbolic width).
///
/// Leaves unrelated receivers (floats, decimals, policy wrappers, structs, lists) untouched
/// so ordinary lookup or `UnknownMethod` handles them.
pub(super) fn diagnose_word_bit_receiver_rejection(
    checker: &mut TypeChecker<'_>,
    payload_ty: TypeId,
    method_name: &str,
    args: &mut [HirCallArg],
    span: Span,
) -> Option<TypeId> {
    let _canonical = word_bit_canonical_for_surface(checker, method_name)?;
    let peeled = peel_alias_and_access(checker.types, payload_ty);
    let diag = match *checker.types.get(peeled) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => {
            DiagnosticId::WordBitReceiverRequiresFixedWidth
        }
        Type::SizedNumeric(Primitive::Int, width)
            if width.int_bit_width().is_some_and(|bits| bits > 64)
                || matches!(width, NumericWidth::SignedBits(1)) =>
        {
            DiagnosticId::WordBitWidthOutOfRange
        }
        Type::Bits(width) if width.bits() > 64 => DiagnosticId::WordBitWidthOutOfRange,
        Type::SymbolicSigned { .. } | Type::SymbolicUnsigned { .. } | Type::SymbolicBits { .. } => {
            DiagnosticId::WordBitWidthOutOfRange
        }
        _ => return None,
    };
    let type_str = checker.format_type_for_diagnostic(peeled);
    checker.invalid_operand_types_with_args(
        diag,
        span,
        &[("method", method_name.to_owned()), ("type", type_str)],
    );
    checker.typecheck_call_arg_exprs(args);
    Some(checker.error_type)
}

/// Type-check an admitted `IntrinsicMirKind::WordBit(op)` call after generic-arg validation.
pub(super) fn check_word_bit_intrinsic(
    checker: &mut TypeChecker<'_>,
    entry: &MethodIntrinsic,
    op: WordBitOp,
    payload_ty: TypeId,
    method_surface: &str,
    args: &mut [HirCallArg],
    span: Span,
) -> TypeId {
    let peeled = peel_alias_and_access(checker.types, payload_ty);
    let Some(width) = word_bit_width(checker.types, peeled) else {
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    };

    if op == WordBitOp::Bswap && !width.is_multiple_of(8) {
        checker.invalid_operand_types_with_args(
            DiagnosticId::WordBitBswapRequiresByteMultiple,
            span,
            &[("width", width.to_string())],
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }

    if matches!(op, WordBitOp::Rotl | WordBitOp::Rotr) {
        if args.len() != 1 {
            checker.wrong_arity(DiagnosticId::WrongNumberOfArguments, span);
            checker.typecheck_call_arg_exprs(args);
            return checker.error_type;
        }
        let arg_ty = checker.check_expr(&mut args[0].expr);
        let arg_ty = checker.value_carrier_type(arg_ty);
        let arg_span = args[0].expr.span;
        if matches!(checker.types.get(arg_ty), Type::Error) {
            return checker.error_type;
        }
        if !is_word_bit_rotate_amount(checker.types, arg_ty) {
            let type_str = checker.format_type_for_diagnostic(arg_ty);
            checker.invalid_operand_types_with_args(
                DiagnosticId::WordBitRotateAmountMustBeInteger,
                arg_span,
                &[("method", method_surface.to_owned()), ("type", type_str)],
            );
            return checker.error_type;
        }
        if const_int_exact_named(checker, &args[0].expr).is_some_and(|n| n.is_negative()) {
            checker.invalid_operand_types_with_args(
                DiagnosticId::WordBitRotateCountNegative,
                arg_span,
                &[("method", method_surface.to_owned())],
            );
            return checker.error_type;
        }
    }

    match entry.return_kind {
        radix_intrinsics::IntrinsicReturnKind::SameWidthUnsigned => {
            match radix_intrinsics::same_width_unsigned(checker.types.get(peeled)) {
                Some(ty) => checker.types.intern(ty),
                None => checker.error_type,
            }
        }
        radix_intrinsics::IntrinsicReturnKind::SameAsReceiver => peeled,
        _ => checker.error_type,
    }
}

#[cfg(test)]
#[path = "intrinsics_word_bit_test.rs"]
mod tests;
