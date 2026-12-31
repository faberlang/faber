//! MIR validation for `MirCollectionOp::TensorTopk`.
//!
//! Validates `[receiver, k, axis, descending] -> [Tensor<T, out_shape>, Tensor<u32, out_shape>]`
//! independently of frontend checking.

use super::super::{FunctionScope, Validator};
use crate::{MirConstant, MirOperand, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Whether `ty` (after peeling transparent alias/ref wrappers) is an ordered real numeric
/// element type admitted by `TensorTopk`.
pub(crate) fn is_tensor_topk_element_type(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float) => return true,
            Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32
                | NumericWidth::U64,
            ) => return true,
            Type::SizedNumeric(
                Primitive::Float,
                NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64,
            ) => return true,
            _ => return false,
        }
    }
}

fn peel_tensor(types: &TypeTable, mut ty: TypeId) -> Option<(TypeId, IndexId)> {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(elem, shape) => return Some((*elem, *shape)),
            _ => return None,
        }
    }
}

fn is_exact_u32(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32) => return true,
            _ => return false,
        }
    }
}

fn shape_dims(types: &TypeTable, shape: IndexId) -> Option<Vec<IndexId>> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) if !dims.is_empty() => Some(dims.clone()),
        IndexExpr::Literal(_) => Some(vec![shape]),
        _ => None,
    }
}

fn index_expr_eq(types: &TypeTable, a: IndexId, b: IndexId) -> bool {
    if a == b {
        return true;
    }
    match (types.get_index(a), types.get_index(b)) {
        (IndexExpr::Tuple(xs), IndexExpr::Tuple(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(&x, &y)| index_expr_eq(types, x, y))
        }
        (lhs, rhs) => lhs == rhs,
    }
}

impl Validator<'_, '_> {
    pub(super) fn validate_tensor_topk(
        &mut self,
        _scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if call.args.len() != 4 {
            return;
        }
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let Some((elem_ty, in_shape)) = peel_tensor(&self.context.types, receiver_ty.semantic_id())
        else {
            self.error(span, "TensorTopk receiver is not a tensor");
            return;
        };
        if !is_tensor_topk_element_type(&self.context.types, elem_ty) {
            self.error(
                span,
                "TensorTopk receiver element type must be an ordered real numeric type",
            );
        }

        use crate::abi::recipe_shape::TopkSelection;
        let selection = TopkSelection::from_operand(&call.args[1]);
        if selection.is_none() {
            self.error(
                span,
                "TensorTopk selection must be a non-negative count or full-axis tag",
            );
        }
        let axis = match &call.args[2] {
            MirOperand::Constant(MirConstant::Int(v)) if *v >= 0 => usize::try_from(*v).ok(),
            _ => {
                self.error(
                    span,
                    "TensorTopk axis operand must be a non-negative integer constant",
                );
                None
            }
        };
        if !matches!(call.args[3], MirOperand::Constant(MirConstant::Bool(_))) {
            self.error(
                span,
                "TensorTopk descending operand must be a boolean constant",
            );
        }

        let ret_id = {
            let mut ty = call.return_ty.semantic_id();
            while let Type::Alias(_, inner) | Type::Ref(_, inner) = self.context.types.get(ty) {
                ty = *inner;
            }
            ty
        };
        let (values_ty, indices_ty) = match self.context.types.get(ret_id) {
            Type::Tuple(items) if items.len() == 2 => (items[0], items[1]),
            _ => {
                self.error(
                    span,
                    "TensorTopk result must be a two-element tuple [values, indices]",
                );
                return;
            }
        };
        let Some((val_elem, val_shape)) = peel_tensor(&self.context.types, values_ty) else {
            self.error(span, "TensorTopk values result is not a tensor");
            return;
        };
        let Some((idx_elem, idx_shape)) = peel_tensor(&self.context.types, indices_ty) else {
            self.error(span, "TensorTopk indices result is not a tensor");
            return;
        };
        if !self.context.types.equals(val_elem, elem_ty) {
            self.error(
                span,
                "TensorTopk values tensor element type does not match receiver element type",
            );
        }
        if !is_exact_u32(&self.context.types, idx_elem) {
            self.error(span, "TensorTopk indices tensor element type must be u32");
        }

        let Some(in_dims) = shape_dims(&self.context.types, in_shape) else {
            self.error(span, "TensorTopk receiver shape must have known rank");
            return;
        };
        let (Some(selection), Some(axis)) = (selection, axis) else {
            return;
        };
        if axis >= in_dims.len() {
            self.error(span, "TensorTopk axis is out of range for receiver rank");
            return;
        }
        let selected_dim = self.context.types.get_index(in_dims[axis]);
        match (selection, selected_dim) {
            (TopkSelection::Fixed(k), IndexExpr::Literal(extent)) if k > 0 => {
                if k > *extent {
                    self.error(span, "TensorTopk k exceeds selected axis extent");
                }
                if *extent == 0 || extent - 1 > u64::from(u32::MAX) {
                    self.error(
                        span,
                        "TensorTopk selected axis coordinate exceeds u32 range",
                    );
                }
            }
            (TopkSelection::Fixed(k), _) if k > 0 => {
                self.error(
                    span,
                    "TensorTopk with positive k requires a static selected axis extent",
                );
            }
            (TopkSelection::FullAxis, IndexExpr::Literal(extent))
                if *extent > 0 && extent - 1 > u64::from(u32::MAX) =>
            {
                self.error(
                    span,
                    "TensorTopk selected axis coordinate exceeds u32 range",
                );
            }
            _ => {}
        }

        let check_out_shape = |this: &mut Self, out_shape: IndexId, label: &str| {
            let Some(out_dims) = shape_dims(&this.context.types, out_shape) else {
                this.error(
                    span,
                    format!("TensorTopk {label} shape must have known rank"),
                );
                return;
            };
            if out_dims.len() != in_dims.len() {
                this.error(
                    span,
                    format!("TensorTopk {label} rank does not match receiver rank"),
                );
                return;
            }
            for (i, (&expected, &actual)) in in_dims.iter().zip(out_dims.iter()).enumerate() {
                if i == axis {
                    let matches = match selection {
                        TopkSelection::Fixed(k) => {
                            matches!(this.context.types.get_index(actual), IndexExpr::Literal(v) if *v == k)
                        }
                        TopkSelection::FullAxis => {
                            index_expr_eq(&this.context.types, expected, actual)
                        }
                    };
                    if !matches {
                        this.error(
                            span,
                            format!("TensorTopk {label} selected axis extent must equal k"),
                        );
                    }
                } else if !index_expr_eq(&this.context.types, expected, actual) {
                    this.error(
                        span,
                        format!(
                            "TensorTopk {label} unselected axis extent does not match receiver"
                        ),
                    );
                }
            }
        };
        check_out_shape(self, val_shape, "values");
        check_out_shape(self, idx_shape, "indices");
    }
}
