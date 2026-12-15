//! Source typing for device-resident routed contraction.

use super::TypeChecker;
use crate::{IndexExpr, Type, TypeId};
use radix_hir::HirCallArg;
use radix_lexer::Span;

pub(super) fn check_tensor_routed(
    checker: &mut TypeChecker<'_>,
    bank: TypeId,
    args: &mut [HirCallArg],
    span: Span,
) -> TypeId {
    let mut operands = Vec::with_capacity(args.len());
    for arg in args {
        let ty = checker.check_expr(&mut arg.expr);
        let ty = checker.value_carrier_type(ty);
        operands.push(checker.types.peel_access_marker(ty).1);
    }
    let [ids, gates, x] = operands.as_slice() else {
        return checker.error_type;
    };
    if [bank, *ids, *gates, *x]
        .iter()
        .any(|&ty| checker.resolve_inferred_type(ty) == checker.error_type)
    {
        return checker.error_type;
    }
    let result_parts = match (checker.types.get(bank), checker.types.get(*ids)) {
        (Type::Tensor(elem, bank_shape), Type::Tensor(_, ids_shape)) => {
            match (
                checker.types.get_index(*bank_shape),
                checker.types.get_index(*ids_shape),
            ) {
                (IndexExpr::Tuple(b), IndexExpr::Tuple(d)) if b.len() == 3 && d.len() == 2 => {
                    Some((*elem, b[1], d[0]))
                }
                _ => None,
            }
        }
        _ => None,
    };
    if let Some((elem, out, tokens)) = result_parts {
        let shape = checker
            .types
            .intern_index(IndexExpr::Tuple(vec![tokens, out]));
        let result = checker.types.tensor_with_shape(elem, shape);
        if crate::routed_contraction::validate_routed_contraction(
            checker.types,
            bank,
            *ids,
            *gates,
            *x,
            result,
        )
        .is_ok()
        {
            return result;
        }
    }
    checker.invalid_operand_types(radix_diagnostics::DiagnosticId::RoutedOperandsInvalid, span);
    checker.error_type
}
