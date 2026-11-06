//! The narrow C tensor declaration carrier: empty construction and `length()` only.
//!
//! Runtime kernels and tensor methods remain outside this module. Each accepted element class has
//! a generated `FABER_TENSOR` family; shape metadata is retained by the heap carrier, while an
//! empty expression is admitted only when its declared dimensions are compile-time literals.

use crate::Emitter;
use crate::error::unsupported;
use crate::expr::{Operand, Value};
use crate::helpers::Helper;
use crate::ty::TensorElem;
use radix_codegen_shared::CodegenError;
use radix_hir::{HirCallArg, HirExpression};
use radix_intrinsics::IntrinsicMirKind;
use radix_types::{IndexExpr, MirCollectionOp, Type, TypeId};
use std::fmt::Write as _;

impl Emitter<'_> {
    /// Construct an empty tensor carrying the literal shape declared by its expression type.
    /// Dynamic and inferred axes are refused rather than constructing a shape-less value with a
    /// misleading C type. The family allocates on the C heap and does not use the arena ABI.
    pub(crate) fn empty_tensor(
        &mut self,
        expr: &HirExpression,
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let Some(type_id) = expr.ty else {
            return Err(unsupported("tensor empty value without a resolved type"));
        };
        let Some(shape_id) = tensor_shape_id(self.types, type_id) else {
            return Err(unsupported("tensor empty value without a tensor type"));
        };
        let IndexExpr::Tuple(axes) = self.types.get_index(shape_id) else {
            return Err(unsupported("tensor empty value with a non-tuple shape"));
        };
        let mut dimensions = String::new();
        for axis in axes {
            let IndexExpr::Literal(dimension) = self.types.get_index(*axis) else {
                return Err(unsupported(
                    "tensor empty value with a non-literal dimension",
                ));
            };
            let Ok(dimension) = i64::try_from(*dimension) else {
                return Err(unsupported("tensor dimension outside the C shape range"));
            };
            write!(
                dimensions,
                "{}INT64_C({dimension})",
                if dimensions.is_empty() { "" } else { ", " }
            )
            .ok();
        }
        self.support.need(Helper::Tensor(elem.family()));
        let suffix = elem.marker();
        let rank = axes.len();
        let shape = if rank == 0 {
            "NULL".to_owned()
        } else {
            format!("(int64_t[]){{{dimensions}}}")
        };
        Ok(Operand::new(
            format!("faber_tensor_{suffix}_empty_shape({rank}, {shape})"),
            Value::Tensor(elem),
        ))
    }

    /// Lower only the catalogued tensor element-count method. Every other tensor operation
    /// rejects by operation name instead of falling through into list or scalar emission.
    pub(crate) fn tensor_method(
        &mut self,
        receiver: &HirExpression,
        method: radix_lexer::Symbol,
        args: &[HirCallArg],
        elem: TensorElem,
    ) -> Result<Operand, CodegenError> {
        let Some(receiver_ty) = receiver.ty else {
            return Err(unsupported(
                "tensor method without a resolved receiver type",
            ));
        };
        let name = self.names.resolve_symbol(method);
        let Some(entry) =
            radix_intrinsics::lookup_method_for_type_id(receiver_ty, self.types, name, args.len())
        else {
            return Err(unsupported("tensor method"));
        };
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(unsupported(
                "named, spread, or marked tensor method argument",
            ));
        }
        if !matches!(
            entry.mir_kind,
            IntrinsicMirKind::Collection(MirCollectionOp::Length)
        ) {
            return Err(unsupported("tensor method outside the C carrier subset"));
        }
        let tensor = self.expr(receiver)?;
        if tensor.value != Value::Tensor(elem) {
            return Err(unsupported("tensor receiver element family mismatch"));
        }
        self.support.need(Helper::Tensor(elem.family()));
        let suffix = elem.marker();
        Ok(Operand::new(
            format!("faber_tensor_{suffix}_length({})", tensor.text),
            Value::Int,
        )
        .with_effect(tensor.effect))
    }
}

/// Find the declared tensor shape after transparent aliases and access wrappers.
fn tensor_shape_id(types: &radix_types::TypeTable, mut ty: TypeId) -> Option<radix_types::IndexId> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(_, shape) => return Some(*shape),
            _ => return None,
        }
    }
}
