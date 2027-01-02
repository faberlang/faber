//! Tensor collection-op validation for MIR.
//!
//! Validates tensor arithmetic, reductions, indexing, slicing, expansion, shifts,
//! gather/scatter-add, in-place copies, and category-only tensor operations.
//! Normalization, rotary embeddings, shape checks, and edge policies live in the
//! sibling `tensor_contracts` module.

use super::super::{FunctionScope, Validator};
use crate::{MirConstant, MirOperand, MirRuntimeCall, MirType};
use radix_lexer::Span;
use radix_types::{IndexExpr, MirCollectionOp, NumericWidth, Primitive, Type};

impl Validator<'_, '_> {
    pub(super) fn validate_tensor_sum_axis(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(self.type_kind(receiver_ty), Type::Tensor(_, _)) {
            self.error(span, "TensorSumAxis receiver is not a tensor");
            return;
        }
        self.require_tensor_type(call.return_ty, span, "TensorSumAxis result is not a tensor");
    }

    pub(super) fn validate_tensor_rank(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Int),
            span,
            "tensor rank result is not numerus",
        );
        if let Some(receiver_ty) = first_arg_ty {
            self.require_tensor_type(receiver_ty, span, "tensor rank receiver is not tensor");
        }
    }

    pub(super) fn validate_tensor_norm_op(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor norm receiver is not tensor");
        if let Type::Tensor(element, _) = self.type_kind(receiver_ty)
            && !self
                .context
                .types
                .equals(call.return_ty.semantic_id(), *element)
        {
            self.error(span, "tensor norm result is not the element type");
        }
    }

    pub(super) fn validate_tensor_shape_op(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(
            self.type_kind(receiver_ty),
            Type::Tensor(_, _) | Type::Matrix(_, _) | Type::Sparse(_, _)
        ) {
            self.error(
                span,
                "tensor shape receiver is not tensor, matrix or sparsa",
            );
        }
        // Do not require an unbounded list: a result can carry static rank in its
        // bounds. This check establishes only the list category, not the element
        // type or agreement between its length and the receiver's rank.
        if !matches!(
            self.type_kind(call.return_ty),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        ) {
            self.error(span, "tensor collection result is not lista");
        }
    }

    pub(super) fn validate_tensor_flatten(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_or_matrix_type(
            receiver_ty,
            span,
            "tensor flatten receiver is not tensor",
        );
        if !matches!(self.type_kind(call.return_ty), Type::Array(_)) {
            self.error(span, "tensor collection result is not lista");
        }
    }

    pub(super) fn validate_tensor_materialize(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(
            receiver_ty,
            span,
            "tensor materialize receiver is not tensor",
        );
        self.require_tensor_type(
            call.return_ty,
            span,
            "tensor materialize result is not tensor",
        );
    }

    /// Check tensor expansion with either a shape list or a static tensor shape witness.
    ///
    /// The collection dispatcher checks arity. A tensor witness must admit `TensorExpansion`'s
    /// order-preserving static axis mapping: source, witness, and result shapes must be literal,
    /// extents positive, and flat indices representable as `u32`. Source and result elements must
    /// match, and the witness shape must equal the result shape; witness elements are irrelevant
    /// because only the source supplies values. A list witness is checked only as an integer
    /// index vector, not for runtime extents or source/result element agreement.
    /// Missing or unresolvable operands stop dependent checks after the caller's diagnostics.
    pub(super) fn validate_tensor_expand(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver) = call.args.first() else {
            return;
        };
        let Some(receiver_ty) = self.validate_operand(scope, receiver, span) else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor expand receiver is not tensor");
        self.require_tensor_type(call.return_ty, span, "tensor expand result is not tensor");
        let Some(shape_ty) = call
            .args
            .get(1)
            .and_then(|shape| self.validate_operand(scope, shape, span))
        else {
            return;
        };
        if matches!(
            self.context.types.get(shape_ty.semantic_id()),
            Type::Tensor(_, _)
        ) {
            if crate::tensor_expansion::TensorExpansion::for_types(
                receiver_ty,
                shape_ty,
                call.return_ty,
                self.context,
            )
            .is_none()
            {
                self.error(
                    span,
                    "tensor expand tensor witness has no exact compatible static shape",
                );
            }
        } else if matches!(
            call.args.get(1),
            Some(MirOperand::Constant(MirConstant::Unit))
        ) {
            if crate::tensor_expansion::TensorExpansion::for_static_types(
                receiver_ty,
                call.return_ty,
                self.context,
            )
            .is_none()
            {
                self.error(
                    span,
                    "tensor expand static witness has no exact compatible static shape",
                );
            }
        } else if !radix_types::is_integer_index_vector(
            self.context.types.as_table(),
            shape_ty.semantic_id(),
        ) {
            self.error(
                span,
                "tensor expand target shape is not an integer lista or static tensor witness",
            );
        }
    }

    /// Check the explicit destination/source contract of `TensorCopyInto(dest, src)`.
    ///
    /// Requires two operands, a `vacuum` result, and a destination represented as `Place`, not
    /// merely a tensor-valued temporary operand. Both operands must be tensors with semantically
    /// equal element types and index-equal shapes. The destination is an argument, distinct from
    /// the enclosing statement's optional result destination. This does not perform the copy or
    /// prove non-aliasing between source and destination.
    pub(super) fn validate_tensor_copy_into(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 2, span, "tensor copy-into runtime call");
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "tensor copy-into result is not vacuum",
        );
        let [dest, src] = call.args.as_slice() else {
            return;
        };
        if !matches!(dest, MirOperand::Place(_)) {
            self.error(span, "tensor copy-into destination is not a place");
        }
        let dest_ty = self.validate_operand(scope, dest, span);
        let src_ty = self.validate_operand(scope, src, span);
        let (Some(dest_ty), Some(src_ty)) = (dest_ty, src_ty) else {
            return;
        };
        let (dest_element, dest_shape) =
            if let Type::Tensor(element, shape) = self.type_kind(dest_ty) {
                (*element, *shape)
            } else {
                self.error(span, "tensor copy-into destination is not tensor");
                return;
            };
        let (src_element, src_shape) = if let Type::Tensor(element, shape) = self.type_kind(src_ty)
        {
            (*element, *shape)
        } else {
            self.error(span, "tensor copy-into source is not tensor");
            return;
        };
        if !self.context.types.equals(dest_element, src_element) {
            self.error(span, "tensor copy-into element types differ");
        }
        if !self.context.types.index_equals(dest_shape, src_shape) {
            self.error(span, "tensor copy-into shapes differ");
        }
    }

    /// Check the contract of `TensorSliceView(base, leading index, leading extent, source)`.
    ///
    /// Requires four operands and a `vacuum` result. The base and source are tensors with
    /// semantically equal element types, and the leading index and extent are integer
    /// operands. Whether the window lies inside the base and the source fits it are runtime
    /// checks, not proved here.
    pub(super) fn validate_tensor_slice_view(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 4, span, "tensor slice-view runtime call");
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "tensor slice-view result is not void",
        );
        let [base, leading_index, leading_extent, source] = call.args.as_slice() else {
            return;
        };
        let base_ty = self.validate_operand(scope, base, span);
        let index_ty = self.validate_operand(scope, leading_index, span);
        let extent_ty = self.validate_operand(scope, leading_extent, span);
        let source_ty = self.validate_operand(scope, source, span);
        for (ty, name) in [(index_ty, "index"), (extent_ty, "extent")] {
            if let Some(ty) = ty
                && !self.is_numeric_integral_type(ty)
            {
                self.error(
                    span,
                    format!("tensor slice-view leading {name} is not an integer"),
                );
            }
        }
        let (Some(base_ty), Some(source_ty)) = (base_ty, source_ty) else {
            return;
        };
        let (base_element, source_element) =
            match (self.type_kind(base_ty), self.type_kind(source_ty)) {
                (Type::Tensor(base, _), Type::Tensor(source, _)) => (*base, *source),
                (Type::Tensor(..), _) => {
                    self.error(span, "tensor slice-view source is not tensor");
                    return;
                }
                (_, _) => {
                    self.error(span, "tensor slice-view base is not tensor");
                    return;
                }
            };
        if !self.context.types.equals(base_element, source_element) {
            self.error(span, "tensor slice-view element types differ");
        }
    }

    /// Check the contract of `TensorSliceVectorLoad(base, offset, extent) -> vector<T, [N]>`.
    pub(super) fn validate_tensor_slice_vector_load(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(
            call.args.len(),
            3,
            span,
            "tensor slice vector load runtime call",
        );
        let [base, offset, extent] = call.args.as_slice() else {
            return;
        };
        let base_ty = self.validate_operand(scope, base, span);
        let offset_ty = self.validate_operand(scope, offset, span);
        let _extent_ty = self.validate_operand(scope, extent, span);
        if let Some(ty) = offset_ty
            && !self.is_numeric_integral_type(ty)
        {
            self.error(span, "tensor slice vector load offset is not an integer");
        }
        let width = self.validate_tensor_slice_vector_width(extent, span, "load");
        let Some(base_ty) = base_ty else {
            return;
        };
        let Some(base_element) = self.validate_rank1_tensor_base(base_ty, span, "load") else {
            return;
        };
        self.validate_tensor_slice_vector_match(
            call.return_ty,
            base_element,
            width,
            span,
            "load result",
        );
    }

    /// Check the contract of `TensorSliceVectorStore(base, offset, extent, value) -> void`.
    pub(super) fn validate_tensor_slice_vector_store(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(
            call.args.len(),
            4,
            span,
            "tensor slice vector store runtime call",
        );
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "tensor slice vector store result is not void",
        );
        let [base, offset, extent, value] = call.args.as_slice() else {
            return;
        };
        let base_ty = self.validate_operand(scope, base, span);
        let offset_ty = self.validate_operand(scope, offset, span);
        let _extent_ty = self.validate_operand(scope, extent, span);
        let value_ty = self.validate_operand(scope, value, span);
        if let Some(ty) = offset_ty
            && !self.is_numeric_integral_type(ty)
        {
            self.error(span, "tensor slice vector store offset is not an integer");
        }
        let width = self.validate_tensor_slice_vector_width(extent, span, "store");
        let (Some(base_ty), Some(value_ty)) = (base_ty, value_ty) else {
            return;
        };
        let Some(base_element) = self.validate_rank1_tensor_base(base_ty, span, "store") else {
            return;
        };
        self.validate_tensor_slice_vector_match(value_ty, base_element, width, span, "store value");
    }

    fn validate_tensor_slice_vector_width(
        &mut self,
        extent: &MirOperand,
        span: Span,
        role: &str,
    ) -> Option<u32> {
        let width = match extent {
            MirOperand::Constant(MirConstant::Int(v @ 2..=4)) => u32::try_from(*v).ok(),
            MirOperand::Constant(MirConstant::UInt(v @ 2..=4)) => u32::try_from(*v).ok(),
            _ => None,
        };
        if width.is_none() {
            self.error(
                span,
                format!("tensor slice vector {role} extent must be a constant 2, 3, or 4"),
            );
        }
        width
    }

    fn validate_rank1_tensor_base(
        &mut self,
        base_ty: MirType,
        span: Span,
        role: &str,
    ) -> Option<radix_types::TypeId> {
        let Type::Tensor(elem, shape) = self.type_kind(base_ty) else {
            self.error(
                span,
                format!("tensor slice vector {role} base is not tensor"),
            );
            return None;
        };
        let elem = *elem;
        let shape = *shape;
        let rank_one = match self.context.types.get_index(shape) {
            IndexExpr::Tuple(dims) => dims.len() == 1,
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Scale { .. } => true,
            IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
        };
        if !rank_one {
            self.error(
                span,
                format!("tensor slice vector {role} base must be a rank-1 tensor"),
            );
            return None;
        }
        Some(elem)
    }

    fn validate_tensor_slice_vector_match(
        &mut self,
        vec_ty: MirType,
        base_element: radix_types::TypeId,
        width: Option<u32>,
        span: Span,
        role: &str,
    ) {
        let Type::Vector(vec_elem, vec_width) = self.type_kind(vec_ty) else {
            self.error(span, format!("tensor slice vector {role} is not a vector"));
            return;
        };
        let vec_elem = *vec_elem;
        let vec_width = *vec_width;
        if !self.context.types.equals(base_element, vec_elem) {
            self.error(
                span,
                format!("tensor slice vector {role} element types differ"),
            );
        }
        let actual_width = match self.context.types.get_index(vec_width) {
            IndexExpr::Literal(n) => u32::try_from(*n).ok(),
            _ => None,
        };
        if let Some(expected) = width
            && actual_width != Some(expected)
        {
            self.error(
                span,
                format!("tensor slice vector {role} width does not match extent"),
            );
        }
    }

    pub(super) fn validate_tensor_shift(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 2, span, "tensor shift runtime call");
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        let (source_element, source_shape) =
            if let Type::Tensor(element, shape) = self.type_kind(receiver_ty) {
                (*element, *shape)
            } else {
                self.error(span, "tensor shift receiver is not tensor");
                return;
            };
        let (result_element, result_shape) =
            if let Type::Tensor(element, shape) = self.type_kind(call.return_ty) {
                (*element, *shape)
            } else {
                self.error(span, "tensor shift result is not tensor");
                return;
            };
        if matches!(self.context.types.get(source_element), Type::Option(_)) {
            self.error(span, "tensor shift receiver already has nullable elements");
        }
        let Type::Option(optional_inner) = self.context.types.get(result_element) else {
            self.error(span, "tensor shift result elements are not nullable");
            return;
        };
        if !self.context.types.equals(source_element, *optional_inner) {
            self.error(span, "tensor shift changes the receiver element type");
        }
        if !self.context.types.index_equals(source_shape, result_shape) {
            self.error(span, "tensor shift changes the receiver shape");
        }
        if let Some(offsets) = call.args.get(1)
            && let Some(offset_ty) = self.validate_operand(scope, offsets, span)
            && !radix_types::is_integer_index_vector(
                self.context.types.as_table(),
                offset_ty.semantic_id(),
            )
        {
            self.error(span, "tensor shift offsets are not an integer lista");
        }
    }

    pub(super) fn validate_tensor_binary_arithmetic(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Binary elementwise tensor arithmetic accepts `tensor ○ tensor`, `tensor ○ scalar`,
        // and `scalar ○ tensor` (used by reverse-AD VJP emitters such as `1.0 - t` and
        // `2.0 * sqrt(x)`), while still rejecting `scalar ○ scalar`.
        let second_arg_ty = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span));
        if let Some(lhs) = first_arg_ty {
            let lhs_is_tensor = self.tensor_leaf_kind(lhs) == Some(false);
            let rhs_is_tensor =
                second_arg_ty.is_some_and(|rhs| self.tensor_leaf_kind(rhs) == Some(false));
            if !lhs_is_tensor && !rhs_is_tensor && (second_arg_ty.is_some() || call.args.len() < 2)
            {
                self.error(span, "tensor intrinsic receiver is not tensor");
            }
        }
        self.require_tensor_type(
            call.return_ty,
            span,
            "tensor intrinsic result is not tensor",
        );
    }

    pub(super) fn validate_tensor_category_pair(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // These tensor operations share category checks only. Additional arguments still
        // receive general reference validation, but their element/shape relationships are
        // not proved by requiring tensor receiver and result types.
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor intrinsic receiver is not tensor");
        self.require_tensor_type(
            call.return_ty,
            span,
            "tensor intrinsic result is not tensor",
        );
    }

    /// Check tensor categories and per-axis list types for a multidimensional slice.
    ///
    /// The dispatcher requires `[receiver, starts, ends, steps, keeps, inclusives]`. The first
    /// three lists must have integral elements and the last two `bivalens` elements. Only
    /// `Array` and `BoundedArray` are accepted. Literal capacities must agree with each other
    /// and with the receiver rank when known; unbounded or symbolic-capacity lists contribute
    /// no length evidence. At most one diagnostic is appended for disagreement among the list
    /// capacities; a separate receiver-rank mismatch can also be reported.
    /// Runtime indices, zero steps, result shape/element relationships, and view aliasing are
    /// not verified here.
    /// Validate an allocating axis concatenation or its per-input slice: the leading
    /// integer constants name the axis (and, for a slice, the input), every peer is a tensor,
    /// and the result is a tensor. Extent agreement is a runtime obligation on the peers.
    pub(super) fn validate_tensor_concat(
        &mut self,
        op: MirCollectionOp,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let leading = match op {
            MirCollectionOp::TensorConcat => 1,
            _ => 2,
        };
        for (index, arg) in call.args.iter().enumerate() {
            let Some(ty) = self.validate_operand(scope, arg, span) else {
                continue;
            };
            if index < leading {
                match arg {
                    MirOperand::Constant(MirConstant::Int(value)) if *value >= 0 => {}
                    _ => self.error(
                        span,
                        "tensor concat axis and input must be non-negative integer constants",
                    ),
                }
                continue;
            }
            self.require_tensor_type(ty, span, "tensor concat peer is not a tensor");
        }
        self.require_tensor_type(call.return_ty, span, "tensor concat result is not a tensor");
        if op == MirCollectionOp::TensorSliceAxis {
            let peers = call.args.len().saturating_sub(3);
            if let Some(MirOperand::Constant(MirConstant::Int(index))) = call.args.get(1) {
                if usize::try_from(*index)
                    .ok()
                    .is_none_or(|index| index >= peers)
                {
                    self.error(span, "tensor concat slice input does not name a peer");
                }
            }
        }
    }

    pub(super) fn validate_tensor_slice_nd(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let receiver_ty = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span));
        let receiver_rank = receiver_ty.and_then(|ty| self.static_tensor_rank(ty));
        if let Some(receiver_ty) = receiver_ty {
            self.require_tensor_type(receiver_ty, span, "tensor slice-nd receiver is not tensor");
        }
        self.require_tensor_type(call.return_ty, span, "tensor slice-nd result is not tensor");
        let mut axis_length: Option<u64> = None;
        let mut length_error = false;
        for (index, arg) in call.args.iter().enumerate().skip(1) {
            let Some(length) = self.validate_tensor_slice_nd_axis_arg(scope, index, arg, span)
            else {
                continue;
            };
            match axis_length {
                None => axis_length = Some(length),
                Some(first) if first != length && !length_error => {
                    self.error(span, "tensor slice-nd lists do not share one axis length");
                    length_error = true;
                }
                Some(_) => {}
            }
        }
        if let (Some(rank), Some(length)) = (receiver_rank, axis_length)
            && usize::try_from(length).ok() != Some(rank)
        {
            self.error(span, "tensor slice-nd lists do not match receiver rank");
        }
    }

    fn validate_tensor_slice_nd_axis_arg(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        index: usize,
        arg: &MirOperand,
        span: Span,
    ) -> Option<u64> {
        let arg_ty = self.validate_operand(scope, arg, span)?;
        let (element, capacity) = match self.type_kind(arg_ty) {
            Type::Array(element) => (*element, None),
            Type::BoundedArray { element, capacity } => (*element, Some(*capacity)),
            _ => {
                self.error(
                    span,
                    format!("tensor slice-nd argument {index} is not a lista"),
                );
                return None;
            }
        };
        let element_ok = if index >= 4 {
            matches!(
                self.context.types.get(element),
                Type::Primitive(Primitive::Bool)
            )
        } else {
            self.is_numeric_integral_type(MirType::semantic(element))
        };
        if !element_ok {
            self.error(
                span,
                format!("tensor slice-nd argument {index} has the wrong element type"),
            );
        }
        let capacity = capacity?;
        match *self.context.types.get_index(capacity) {
            IndexExpr::Literal(length) => Some(length),
            _ => None,
        }
    }

    pub(super) fn validate_tensor_get(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        // The coordinate read admits a `matrix<T, [R, C]>` receiver on
        // the same element/result contract as a tensor.
        // Coordinate reads and writes may be routed through an access-marker or alias
        // wrapper (for example, a mutable tensor alias). Peel those transparent wrappers
        // before classifying the receiver; MIR lowering already guarantees that a write
        // came from a semantically writable place.
        let Some(element) = self.tensor_or_matrix_element_type(receiver_ty) else {
            self.error(span, "tensor get receiver is not tensor");
            return;
        };
        let result_ok = self
            .context
            .types
            .equals(call.return_ty.semantic_id(), element)
            || matches!(
                self.type_kind(call.return_ty),
                Type::Option(inner) if self.context.types.equals(*inner, element)
            );
        if !result_ok {
            self.error(
                span,
                "tensor get result must be element or optional element",
            );
        }
    }

    pub(super) fn validate_tensor_set(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "tensor mutation result is not vacuum",
        );
        if let Some(receiver_ty) = first_arg_ty {
            self.require_tensor_or_matrix_type(
                receiver_ty,
                span,
                "tensor mutation receiver type mismatch",
            );
        }
    }

    pub(super) fn validate_tensor_fill(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if let Some(receiver_ty) = first_arg_ty {
            self.require_tensor_type(receiver_ty, span, "tensor fill receiver is not tensor");
        }
        self.require_tensor_type(call.return_ty, span, "tensor fill result is not tensor");
    }

    pub(super) fn validate_tensor_reduction(
        &mut self,
        op: MirCollectionOp,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor reduction receiver is not tensor");
        // Only empty-tensor extrema without an identity (`TensorMax`/`TensorMin`
        // with only the receiver operand) may return a nullable numeric
        // (`T ∪ none`); means and identity-coalesced extrema stay bare numeric.
        let allows_nullable = matches!(op, MirCollectionOp::TensorMax | MirCollectionOp::TensorMin)
            && call.args.len() == 1;
        let numeric_result = self.is_numeric_type(call.return_ty)
            || (allows_nullable
                && self
                    .nullable_inner_ty(call.return_ty)
                    .is_some_and(|inner| self.is_numeric_type(inner)));
        if !numeric_result {
            self.error(span, "tensor reduction result is not numeric");
        }
        if let Some(identity) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
            && !self.is_numeric_type(identity)
        {
            self.error(span, "tensor reduction identity is not numeric");
        }
    }

    pub(super) fn validate_tensor_cross_entropy(
        &mut self,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(
            receiver_ty,
            span,
            "tensor crux_entropia receiver is not tensor",
        );
        if !self.is_numeric_type(call.return_ty) {
            self.error(span, "tensor crux_entropia result is not numeric");
        }
    }

    /// Integer-target cross-entropy: `[logits, ids]` or `[logits, ids, weights]`.
    ///
    /// Logits are a rank-two floating tensor `[B, V]`; IDs are a rank-one
    /// `i32`/`u32` tensor `[B]`; optional weights are a rank-one tensor `[B]`
    /// whose element type matches the logits. The primal returns a scalar float;
    /// the VJP takes a matching scalar seed and returns a logits-shaped tensor.
    /// Known batch extents must agree: two literal extents compare by value, and
    /// two symbolic extents compare as interned index expressions. An unknown
    /// extent or rank skips the dependent checks rather than proving them.
    pub(super) fn validate_tensor_cross_entropy_integer(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        if !matches!(self.type_kind(receiver_ty), Type::Tensor(_, _)) {
            self.error(span, "tensor crux_entropia_integer receiver is not tensor");
            return;
        }
        if !self.is_float_operand_type(receiver_ty) {
            self.error(
                span,
                "tensor crux_entropia_integer receiver is not a floating tensor",
            );
        }
        match self.static_tensor_rank(receiver_ty) {
            Some(0 | 1 | 3..) => self.error(
                span,
                "tensor crux_entropia_integer receiver must be a rank-2 tensor [batch, classes]",
            ),
            _ => {}
        }
        let vjp = call.intrinsic
            == crate::MirIntrinsic::Collection(
                crate::MirCollectionOp::TensorCruxEntropiaIntegerVjp,
            );
        let logits_element = self.tensor_or_matrix_element_type(receiver_ty);
        let scalar_matches = |this: &Self, ty: MirType| {
            logits_element
                .is_some_and(|element| this.context.types.equals(element, ty.semantic_id()))
                && this.is_float_type(ty)
        };
        if vjp {
            if !self
                .context
                .types
                .equals(receiver_ty.semantic_id(), call.return_ty.semantic_id())
            {
                self.error(
                    span,
                    "tensor crux_entropia_integer VJP result must match logits",
                );
            }
            if let Some(upstream) = call
                .args
                .last()
                .and_then(|arg| self.validate_operand(scope, arg, span))
                && !scalar_matches(self, upstream)
            {
                self.error(
                    span,
                    "tensor crux_entropia_integer VJP upstream must match the logits scalar type",
                );
            }
        } else if !self.is_float_type(call.return_ty) {
            self.error(
                span,
                "tensor crux_entropia_integer result is not a scalar float",
            );
        }
        let batch = self.tensor_batch_extent(receiver_ty);
        if let Some(ids_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.validate_tensor_ids_operand(
                ids_ty,
                span,
                "tensor crux_entropia_integer ids is not a tensor<i32 | u32, [n]>",
                "tensor crux_entropia_integer ids must be a rank-1 tensor [batch]",
            );
            self.require_agreeing_batch(
                batch,
                self.tensor_batch_extent(ids_ty),
                span,
                "tensor crux_entropia_integer ids batch differs from the logits batch",
            );
        }
        let operand_count = call.args.len().saturating_sub(usize::from(vjp));
        if operand_count == 3
            && let Some(weights_ty) = call
                .args
                .get(2)
                .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            if !matches!(self.type_kind(weights_ty), Type::Tensor(_, _)) {
                self.error(span, "tensor crux_entropia_integer weights is not tensor");
            } else {
                if self
                    .static_tensor_rank(weights_ty)
                    .is_some_and(|rank| rank != 1)
                {
                    self.error(
                        span,
                        "tensor crux_entropia_integer weights must be a rank-1 tensor [batch]",
                    );
                }
                match (
                    self.tensor_or_matrix_element_type(receiver_ty),
                    self.tensor_or_matrix_element_type(weights_ty),
                ) {
                    (Some(logits_element), Some(weights_element))
                        if !self.context.types.equals(logits_element, weights_element) =>
                    {
                        self.error(
                            span,
                            "tensor crux_entropia_integer weights element differs from the logits element",
                        );
                    }
                    _ => {}
                }
            }
            self.require_agreeing_batch(
                batch,
                self.tensor_batch_extent(weights_ty),
                span,
                "tensor crux_entropia_integer weights batch differs from the logits batch",
            );
        }
    }

    /// The leading-axis extent of a tensor with a known rank, as an interned
    /// index expression. `None` for an unknown shape or a rank-zero tensor.
    fn tensor_batch_extent(&self, ty: MirType) -> Option<radix_types::IndexId> {
        let Type::Tensor(_, shape) = self.type_kind(ty) else {
            return None;
        };
        match self.context.types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims.first().copied(),
            IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
            // A rank-one shape is its own single extent.
            _ => Some(*shape),
        }
    }

    /// Require two batch extents to agree when both are known. Literal extents
    /// compare by value; symbolic extents compare as interned expressions.
    fn require_agreeing_batch(
        &mut self,
        expected: Option<radix_types::IndexId>,
        actual: Option<radix_types::IndexId>,
        span: Span,
        message: &'static str,
    ) {
        let (Some(expected), Some(actual)) = (expected, actual) else {
            return;
        };
        let literal = |dim: radix_types::IndexId| {
            radix_types::evaluate_index_dimension(dim, &self.context.types)
                .ok()
                .flatten()
        };
        let agrees = match (literal(expected), literal(actual)) {
            (Some(expected), Some(actual)) => expected == actual,
            _ => self.context.types.index_equals(expected, actual),
        };
        if !agrees {
            self.error(span, message);
        }
    }

    fn validate_tensor_ids_operand(
        &mut self,
        ids_ty: MirType,
        span: Span,
        not_ids_msg: &'static str,
        not_rank_one_msg: &'static str,
    ) {
        // IDs are signed or unsigned 32-bit tensor storage, not an integer list.
        // A dynamic extent can still have a known rank; compare rank whenever
        // the shape representation supplies it.
        let is_integer_ids = matches!(
            self.type_kind(ids_ty),
            Type::Tensor(element, _)
                if matches!(
                    self.context.types.get(*element),
                    Type::SizedNumeric(Primitive::Int, NumericWidth::U32 | NumericWidth::I32)
                )
        );
        if !is_integer_ids {
            self.error(span, not_ids_msg);
        } else if self
            .static_tensor_rank(ids_ty)
            .is_some_and(|rank| rank != 1)
        {
            self.error(span, not_rank_one_msg);
        }
    }

    pub(super) fn validate_tensor_gather(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor gather receiver is not tensor");
        if let Some(ids_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.validate_tensor_ids_operand(
                ids_ty,
                span,
                "tensor gather ids is not a tensor<i32 | u32, [n]>",
                "tensor gather ids must be a rank-1 tensor",
            );
        }
        self.require_tensor_type(call.return_ty, span, "tensor gather result is not tensor");
    }

    pub(super) fn validate_tensor_indexed(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        first_arg_ty: Option<MirType>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(receiver_ty) = first_arg_ty else {
            return;
        };
        self.require_tensor_type(receiver_ty, span, "tensor indexed receiver is not tensor");
        if let Some(ids_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.validate_tensor_ids_operand(
                ids_ty,
                span,
                "tensor indexed ids is not a tensor<i32 | u32, [n]>",
                "tensor indexed ids must be a rank-1 tensor",
            );
        }
        let scatter = matches!(
            call.intrinsic,
            crate::MirIntrinsic::Collection(crate::MirCollectionOp::TensorIndexedScatter)
        );
        if scatter
            && let Some(src_ty) = call
                .args
                .get(2)
                .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_tensor_type(src_ty, span, "tensor indexed scatter source is not tensor");
        }
        let axis_index = if scatter { 3 } else { 2 };
        if let Some(axis) = call.args.get(axis_index) {
            match axis {
                MirOperand::Constant(MirConstant::Int(value)) if *value >= 0 => {
                    if self.static_tensor_rank(receiver_ty).is_some_and(|rank| {
                        usize::try_from(*value).map_or(true, |axis| axis >= rank)
                    }) {
                        self.error(span, format!("tensor indexed axis {value} is out of range"));
                    }
                }
                _ => self.error(
                    span,
                    "tensor indexed axis must be a nonnegative signed constant",
                ),
            }
        }
        if scatter
            && let Some(policy) = call.args.get(4)
            && !matches!(policy, MirOperand::Constant(MirConstant::Int(0..=4)))
        {
            self.error(
                span,
                "tensor indexed scatter policy must be an signed constant from 0 to 4",
            );
        }
        self.require_tensor_type(call.return_ty, span, "tensor indexed result is not tensor");
    }

    pub(super) fn validate_tensor_scatter_add(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Mirror of the gather contract with the two tensor operands
        // swapped: [ids, updates] → [V, D], V taken from the result.
        if let Some(ids_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.validate_tensor_ids_operand(
                ids_ty,
                span,
                "tensor scatter-add ids is not a tensor<i32 | u32, [n]>",
                "tensor scatter-add ids must be a rank-1 tensor",
            );
        }
        let Some(updates_ty) = call
            .args
            .get(1)
            .and_then(|arg| self.validate_operand(scope, arg, span))
        else {
            return;
        };
        let updates_element = if let Type::Tensor(element, _) = self.type_kind(updates_ty) {
            *element
        } else {
            self.error(span, "tensor scatter-add updates is not tensor");
            return;
        };
        if self
            .static_tensor_rank(updates_ty)
            .is_some_and(|rank| rank != 2)
        {
            self.error(span, "tensor scatter-add updates must be a rank-2 tensor");
        }
        match self.type_kind(call.return_ty) {
            Type::Tensor(result_element, _) => {
                let result_element = *result_element;
                if self
                    .static_tensor_rank(call.return_ty)
                    .is_some_and(|rank| rank != 2)
                {
                    self.error(span, "tensor scatter-add result must be a rank-2 tensor");
                }
                if !self.context.types.equals(updates_element, result_element) {
                    self.error(span, "tensor scatter-add result element type mismatch");
                }
            }
            _ => self.error(span, "tensor scatter-add result is not tensor"),
        }
    }
}
