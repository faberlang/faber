//! Detection of the shared decimal-arithmetic fault site in a MIR kernel.
//!
//! Reads statements and the matching semantic type arena to decide whether the signature needs
//! one `d64` fault slot, regardless of how many decimal operations appear. Signature assembly and
//! reflection must use the same MIR snapshot so the predicate reserves and labels the same final
//! slot. The boolean contributes one site after index/throw sites, not one site per arithmetic
//! instruction. `abi::signature` owns resource allocation; `MirKernelReflection::apply_fault_sites`
//! supplies the final slot's text. Decimal evaluation, range checks, and fault-record writes belong
//! to execution backends.
//!
//! These queries do not emit diagnostics, perform I/O, or mutate MIR or side tables. Type IDs must
//! belong to the supplied arena and alias chains must terminate; classification does not validate
//! the type graph or prove that a target implements the selected operation.

use radix_types::{NumericWidth, Type, TypeTable};

use crate::{
    MirFunction, MirIntrinsic, MirStatementKind, MirType, MirUnOp, MirValidationContext,
    MirValueKind,
};

/// Display text attached by reflection to the function's single decimal fault site.
///
/// This generic decimal-failure label does not identify an individual MIR operation. It is not
/// an issue identifier or a source span. Reflection applies it only when its recomputed total
/// fault-site count agrees with the signature's allocated slots; a mismatch leaves text unchanged.
pub const D64_FAULT_TEXT: &str = "d64 value out of range";

/// Return whether `ty` resolves through aliases to a sized numeric type of width `D64`.
///
/// Only semantic identity is inspected; a MIR layout handle is ignored. The numeric width is
/// decisive, without a separate primitive-family check. `false` means the terminal type is not
/// `D64`, including tensors or other containers with decimal elements.
/// The caller must supply the owning type arena and an acyclic alias chain; cycles are not
/// detected and do not terminate.
///
/// # Panics
///
/// Panics if the initial type ID or any alias target is outside `types`.
#[must_use]
pub fn is_d64_type(ty: MirType, types: &TypeTable) -> bool {
    let mut semantic = ty.semantic_id();
    loop {
        match types.get(semantic) {
            Type::Alias(_, target) => semantic = *target,
            Type::SizedNumeric(_, NumericWidth::D64) => return true,
            _ => return false,
        }
    }
}

/// Return whether the body requires one shared decimal-arithmetic fault slot.
///
/// A match is an assignment whose value has decimal type and is `Add`, `Sub`, `Mul`, `Div`,
/// `Mod`, or unary `Neg`, or a conversion runtime call with exactly one decimal endpoint.
/// Conversion matching tests endpoint types, not whether the other endpoint is an integer.
/// Copies, comparisons, decimal-to-decimal conversions, and decimal parameters alone do not
/// match. All stored blocks are scanned, even if unreachable; callees and terminators are not.
/// Assignment classification uses the value's result type, not the operand types or destination
/// layout. Conversion classification uses the declared source/target types even if its result
/// has no destination. The caller must establish that these type annotations are valid.
///
/// `validation.types` must be the arena for the function's types, with terminating alias
/// chains. The result reserves a site; it neither proves that an operation will fault nor
/// validates that a backend supports it. The scan is read-only and stops at the first match.
///
/// # Panics
///
/// Panics if a type examined by [`is_d64_type`] is outside the supplied arena.
#[must_use]
pub fn d64_fault_site(function: &MirFunction, validation: &MirValidationContext<'_>) -> bool {
    function.blocks.iter().any(|block| {
        block.statements.iter().any(|statement| {
            // Either direction across the decimal boundary can require a range check; a
            // decimal-to-decimal conversion does not introduce another fault category.
            if let MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                && let MirIntrinsic::Convert(conversion) = &call.intrinsic
            {
                return is_d64_type(conversion.source_ty, &validation.types)
                    != is_d64_type(conversion.target_ty, &validation.types);
            }
            let MirStatementKind::Assign { value, .. } = &statement.kind else {
                return false;
            };
            let arithmetic = match &value.kind {
                MirValueKind::Binary { op, .. } => {
                    use crate::MirBinOp::{Add, Div, Mod, Mul, Sub};
                    matches!(op, Add | Sub | Mul | Div | Mod)
                }
                MirValueKind::Unary {
                    op: MirUnOp::Neg, ..
                } => true,
                _ => false,
            };
            arithmetic && is_d64_type(value.ty, &validation.types)
        })
    })
}
