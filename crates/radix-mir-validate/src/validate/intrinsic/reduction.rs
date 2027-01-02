//! Thread-reduction (`thread`, la `filum`) and scan runtime-call validation for MIR.
//!
//! Validates `MirIntrinsic::ThreadReduce` (declared, grid, nested, and grouped
//! reductions) and `MirIntrinsic::Scan` (inclusive/exclusive scans and grouped
//! key domains), checking packed helper operand layouts without executing helpers.

use super::super::{FunctionScope, Validator};
use crate::{
    MirConstant, MirFilumForm, MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirOperand,
    MirReduceOp, MirRuntimeCall, MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal,
    MirType,
};
use radix_lexer::Span;
use radix_types::{Primitive, Type, i64s_from_literal_index};

fn is_grouped_grid_reduce_op(op: &MirFilumReduceOp) -> bool {
    matches!(
        op.op,
        MirReduceOp::Sum | MirReduceOp::Count | MirReduceOp::Max | MirReduceOp::Min
    ) || (op.ordered && op.op == MirReduceOp::Product)
        || ((op.virtual_domain.is_some() || !op.ordered)
            && matches!(op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin))
}

struct FilumGroupContext<'a> {
    group: &'a MirFilumGroupOp,
    rank: usize,
    group_operands: usize,
    suffix: usize,
}

impl Validator<'_, '_> {
    /// Validate a `MirIntrinsic::ThreadReduce` runtime call.
    ///
    /// Numeric scalar reductions are valid in every `filum` form, including the
    /// declared host reduction used to preserve exact integer intermediates.
    /// Boolean results require a grid/nested lane form, and grouped grid
    /// sum/count/max/min and an ordered group product can return tensors. These checks do not
    /// re-analyze term bodies or prove runtime extents/keys stay in range.
    /// Grid/nested term helpers are checked only for a function-constant operand here.
    /// Group helpers also have their parameter count and result type checked, but their
    /// capture argument types are not compared with parameters as they are for scans.
    pub(super) fn validate_filum_reduce_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirFilumReduceOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        match op.form {
            MirFilumForm::Declared => {
                self.require_arg_count(call.args.len(), 1, span, "filum sum runtime call");
            }
            MirFilumForm::Grid | MirFilumForm::Nested => {
                if !self.validate_filum_grid_or_nested(scope, op, call, span) {
                    return;
                }
            }
        }
        for arg in &call.args {
            self.validate_operand(scope, arg, span);
        }
        self.validate_filum_return_type(op, call.return_ty, scope.function.return_ty, span);
        if op.lane_width == 0 || !op.lane_width.is_power_of_two() {
            self.error(span, "filum lane width must be a positive power of two");
        }
    }

    fn validate_filum_grid_or_nested(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirFilumReduceOp,
        call: &MirRuntimeCall,
        span: Span,
    ) -> bool {
        let rank = op.coordinates.len();
        if let Some(domain) = &op.virtual_domain {
            let Some(term_captures) = op
                .term_captures
                .and_then(|count| usize::try_from(count).ok())
            else {
                self.error(span, "virtual reduction requires a term helper");
                return false;
            };
            let Some(predicate_captures) = usize::try_from(domain.predicate_captures).ok() else {
                self.error(span, "virtual predicate capture count overflows");
                return false;
            };
            let prefix = usize::from(domain.has_fallback);
            let group_operands = op.group.as_ref().map_or(Some(0usize), |group| {
                group.keys.iter().try_fold(0usize, |n, key| {
                    n.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
                })
            });
            let Some(group_operands) = group_operands else {
                self.error(span, "virtual group operand count overflows");
                return false;
            };
            let predicate_at = term_captures
                .checked_add(prefix)
                .and_then(|n| n.checked_add(1))
                .and_then(|n| n.checked_add(group_operands))
                .and_then(|n| n.checked_add(predicate_captures));
            let valid = op.form == MirFilumForm::Grid
                && rank > 0
                && domain.extents.len() == rank
                && (!domain.has_fallback
                    || (matches!(op.op, crate::MirReduceOp::Min | crate::MirReduceOp::Max)
                        && matches!(
                            call.args.first(),
                            Some(MirOperand::Constant(
                                MirConstant::Int(_) | MirConstant::UInt(_) | MirConstant::Float(_)
                            ))
                        )))
                && domain
                    .extents
                    .iter()
                    .try_fold(1u64, |n, extent| n.checked_mul(*extent))
                    .is_some()
                && predicate_at.is_some_and(|index| {
                    call.args.len() == index + 1
                        && matches!(
                            call.args.get(prefix + term_captures),
                            Some(MirOperand::Constant(MirConstant::Function(_)))
                        )
                        && matches!(
                            call.args.get(index),
                            Some(MirOperand::Constant(MirConstant::Function(_)))
                        )
                });
            if !valid {
                self.error(
                    span,
                    "virtual grid reduction has invalid domain or helper operands",
                );
            }
            if valid && let Some(group) = &op.group {
                self.validate_filum_group(
                    scope,
                    op,
                    &FilumGroupContext {
                        group,
                        rank,
                        group_operands,
                        suffix: predicate_captures + 1,
                    },
                    call,
                    span,
                );
            }
            return valid;
        }
        // Group key helpers follow the optional term helper;
        // each key carries its captures and function constant.
        let term_operands = op.term_captures.map_or(0, |captures| captures as usize + 1);
        let group_operands = op.group.as_ref().map_or(Some(0), |group| {
            group.keys.iter().try_fold(0_usize, |count, key| {
                count.checked_add(usize::try_from(key.captures).ok()?.checked_add(1)?)
            })
        });
        let Some(group_operands) = group_operands else {
            self.error(span, "filum group key operand count overflows usize");
            return false;
        };
        let flat_nested = op.form == MirFilumForm::Nested && rank == 0 && op.group.is_none();
        if (!flat_nested && rank == 0)
            || ![
                1 + rank + term_operands + group_operands,
                2 + rank + term_operands + group_operands,
            ]
            .contains(&call.args.len())
        {
            self.error(
                span,
                "filum grid reduce takes the source, one extent per axis, an optional identity, and its typed term and group helper captures",
            );
        }
        // Locate the term helper from the suffix: adding an identity before
        // the captures must not shift it relative to the group helpers.
        if op.term_captures.is_some()
            && (call.args.len() < group_operands + 1
                || !matches!(
                    call.args.get(call.args.len() - group_operands - 1),
                    Some(MirOperand::Constant(MirConstant::Function(_)))
                ))
        {
            self.error(
                span,
                "filum grid reduce term helper must carry its function constant before group helpers",
            );
        }
        if let Some(group) = &op.group {
            let group_ctx = FilumGroupContext {
                group,
                rank,
                group_operands,
                suffix: 0,
            };
            self.validate_filum_group(scope, op, &group_ctx, call, span);
        }
        true
    }

    fn validate_filum_group(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirFilumReduceOp,
        group_ctx: &FilumGroupContext<'_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let group = group_ctx.group;
        if op.form != MirFilumForm::Grid
            || !is_grouped_grid_reduce_op(op)
            || group.keys.is_empty()
            || group.keys.len() != group.dimensions.len()
        {
            self.error(
                span,
                "filum grouped grid reduction has an invalid operator or key shape",
            );
        }
        self.validate_filum_group_result(op.op, group, call.return_ty, span);
        for (axis, key) in group.keys.iter().enumerate() {
            self.validate_filum_group_key(scope, group_ctx, axis, key, call, span);
        }
    }

    fn validate_filum_group_result(
        &mut self,
        reduce_op: MirReduceOp,
        group: &MirFilumGroupOp,
        return_ty: MirType,
        span: Span,
    ) {
        let result_facts = match self.type_kind(return_ty) {
            Type::Tensor(element, shape) => {
                let element_ty = MirType::semantic(*element);
                let valid_element = self.is_valid_filum_group_element(reduce_op, element_ty);
                let dims = i64s_from_literal_index(*shape, &self.context.types);
                Some((element_ty, valid_element, dims))
            }
            _ => None,
        };
        let dims = if let Some((element_ty, valid_element, dims)) = result_facts {
            if element_ty != group.result_element_ty {
                self.error(
                    span,
                    "filum grouped grid reduction element type differs from its result type",
                );
            }
            if !valid_element {
                self.error(
                    span,
                    "filum grouped grid reduction result element type is unsupported",
                );
            }
            dims
        } else {
            None
        };
        let dimensions = group
            .dimensions
            .iter()
            .map(|extent| i64::try_from(*extent).ok())
            .collect::<Option<Vec<_>>>();
        if dims != dimensions {
            self.error(
                span,
                "filum grouped grid reduction result shape differs from its key shape",
            );
        }
    }

    fn is_valid_filum_group_element(&self, reduce_op: MirReduceOp, element_ty: MirType) -> bool {
        let element_ty = if matches!(reduce_op, MirReduceOp::ArgMax | MirReduceOp::ArgMin) {
            self.context
                .types
                .nullable_inner(element_ty.semantic_id())
                .map(MirType::semantic)
                .unwrap_or(element_ty)
        } else {
            element_ty
        };
        let result_element = self.type_kind(element_ty);
        match reduce_op {
            MirReduceOp::Sum | MirReduceOp::Product | MirReduceOp::Max | MirReduceOp::Min => {
                matches!(
                    result_element,
                    Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed)
                        | Type::SizedNumeric(Primitive::Float | Primitive::Int, _)
                )
            }
            MirReduceOp::Count | MirReduceOp::ArgMax | MirReduceOp::ArgMin => matches!(
                result_element,
                Type::Primitive(Primitive::Int | Primitive::Signed)
                    | Type::SizedNumeric(Primitive::Int, _)
            ),
            _ => false,
        }
    }

    fn validate_filum_group_key(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        group_ctx: &FilumGroupContext<'_>,
        axis: usize,
        key: &MirFilumGroupKey,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let group = group_ctx.group;
        let rank = group_ctx.rank;
        let group_operands = group_ctx.group_operands;
        if !matches!(
            self.type_kind(key.key_ty),
            Type::Primitive(Primitive::Int | Primitive::Signed)
                | Type::SizedNumeric(Primitive::Int, _)
        ) {
            self.error(span, "filum group key helper result is not integer");
        }
        let function_position = call
            .args
            .len()
            .checked_sub(group_ctx.suffix)
            .and_then(|length| length.checked_sub(group_operands))
            .and_then(|start| {
                group
                    .keys
                    .iter()
                    .take(axis)
                    .try_fold(start, |position, previous| {
                        position
                            .checked_add(usize::try_from(previous.captures).ok()?.checked_add(1)?)
                    })
            })
            .and_then(|start| start.checked_add(usize::try_from(key.captures).ok()?));
        let Some(function_position) = function_position else {
            self.error(span, "filum group key helper position overflows usize");
            return;
        };
        let Some(MirOperand::Constant(MirConstant::Function(function_id))) =
            call.args.get(function_position)
        else {
            self.error(
                span,
                "filum group key helper must carry its function constant",
            );
            return;
        };
        let helper = scope.functions_by_id.get(function_id).copied();
        if helper.is_none_or(|function| {
            usize::try_from(key.captures)
                .ok()
                .and_then(|captures| captures.checked_add(rank))
                != Some(function.params.len())
                || function.return_ty != key.key_ty
        }) {
            self.error(
                span,
                "filum group key helper signature differs from its typed captures",
            );
        }
    }

    fn validate_filum_return_type(
        &mut self,
        op: &MirFilumReduceOp,
        return_ty: MirType,
        function_return_ty: MirType,
        span: Span,
    ) {
        if op.virtual_domain.is_some()
            && op.group.is_none()
            && matches!(op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
            && matches!(self.type_kind(return_ty), Type::Point(_))
            && self
                .context
                .types
                .nullable_inner(function_return_ty.semantic_id())
                .unwrap_or(function_return_ty.semantic_id())
                == return_ty.semantic_id()
        {
            return;
        }
        if op.form == MirFilumForm::Grid
            && op.group.is_none()
            && matches!(op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin)
            && self.validate_filum_arg_coordinate_return(
                op.coordinates.len(),
                return_ty,
                function_return_ty,
                span,
            )
        {
            return;
        }
        let scalar_result = match self.type_kind(return_ty) {
            Type::Primitive(Primitive::Float | Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Float | Primitive::Int, _) => true,
            Type::Primitive(Primitive::Bool) => {
                matches!(op.form, MirFilumForm::Grid | MirFilumForm::Nested)
            }
            Type::Tensor(_, _) if op.group.is_some() => {
                op.form == MirFilumForm::Grid && is_grouped_grid_reduce_op(op)
            }
            _ => false,
        };
        if !scalar_result {
            self.error(
                span,
                "filum reduce runtime call does not return a numeric scalar",
            );
        }
    }

    /// Validate a grid arg extremum's coordinate tuple result against its source rank.
    ///
    /// Grid lowering carries the result payload, so the call's return type is the tuple while
    /// the containing function's declared return says whether the tuple is optional. Returns
    /// true when the return is a tuple (admitted or diagnosed) and false when it is not, so the
    /// scalar rule still decides every non-tuple result.
    fn validate_filum_arg_coordinate_return(
        &mut self,
        rank: usize,
        return_ty: MirType,
        function_return_ty: MirType,
        span: Span,
    ) -> bool {
        let payload = self.nullable_inner_ty(return_ty).unwrap_or(return_ty);
        let Some(arity) = self.aliased_tuple_arity(payload) else {
            return false;
        };
        if self.nullable_inner_ty(function_return_ty).is_none() {
            self.error(
                span,
                "an arg reduction coordinate tuple result must be optional",
            );
            return true;
        }
        let admitted_scalar = |ty: MirType| {
            matches!(
                self.context.layouts.layout_for_type(ty).map(|layout| layout.kind),
                Ok(crate::MirLayoutKind::Scalar(scalar))
                    if crate::tensor_type::is_kernel_element_layout(scalar)
            )
        };
        if crate::abi::coordinate_tuple(payload, rank, &admitted_scalar, self.context).is_some() {
            return true;
        }
        if arity != rank {
            self.error(
                span,
                "arg reduction coordinate tuple arity differs from its source rank",
            );
        } else {
            self.error(
                span,
                "arg reduction coordinate tuple must repeat one sized integer type",
            );
        }
        true
    }

    /// The element count of an aliased tuple type, or `None` for any other type.
    fn aliased_tuple_arity(&self, ty: MirType) -> Option<usize> {
        let types = self.context.types.as_table();
        let mut ty = ty.semantic_id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if !seen.insert(ty) {
                return None;
            }
            match types.get(ty) {
                Type::Alias(_, inner) => ty = *inner,
                Type::Tuple(elements) => return Some(elements.len()),
                _ => return None,
            }
        }
    }

    /// Validate a scan's typed metadata and packed helper operands without executing helpers.
    ///
    /// The call layout is source, term captures, term function constant, then each group's key
    /// captures and key function constant. There are no extra operands between those segments.
    /// Helpers resolve through the program index; their parameter counts, capture assignability,
    /// and declared result types are checked. Coordinate and element parameter types are not
    /// individually checked here. The source must be a tensor (or rank-two matrix), the result
    /// a tensor with the recorded element type, and the source rank must agree when known.
    ///
    /// Refuses unsupported operator/total combinations and empty or overflowing group domains.
    /// Checked segment arithmetic reports errors and stops when subsequent offsets are ambiguous;
    /// a missing group skips only group checks. Result shape and runtime key values are not proved.
    pub(super) fn validate_scan_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        scan_op: &MirScanOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.validate_scan_header(scope, scan_op, call, span);
        let Some((term_captures, group_start)) =
            self.resolve_scan_segment_bounds(scan_op, call, span)
        else {
            return;
        };
        if !self.validate_scan_term_helper(scope, scan_op, call, term_captures, group_start, span) {
            return;
        }
        let Some(group) = &scan_op.group else {
            return;
        };
        self.validate_scan_group(scope, scan_op, group, call, group_start, span);
    }

    fn validate_scan_header(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        scan_op: &MirScanOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if matches!(scan_op.op, MirReduceOp::ArgMax | MirReduceOp::ArgMin) {
            self.error(span, "scan does not admit argmax or argmin");
        }
        if scan_op.total == MirScanTotal::Exclusive
            && matches!(scan_op.op, MirReduceOp::Max | MirReduceOp::Min)
        {
            self.error(span, "exclusive scan does not admit max or min");
        }
        if scan_op.rank == 0 {
            self.error(span, "scan source rank must be positive");
        }
        self.validate_mir_type(scan_op.term_ty, span);
        self.validate_mir_type(scan_op.result_element_ty, span);
        if let Some(source_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            match self.type_kind(source_ty) {
                Type::Tensor(_, _) => {
                    if self
                        .static_tensor_rank(source_ty)
                        .is_some_and(|rank| rank != usize::from(scan_op.rank))
                    {
                        self.error(span, "scan rank differs from source tensor rank");
                    }
                }
                Type::Matrix(_, _) if scan_op.rank == 2 => {}
                _ => self.error(span, "scan source is not a ranked tensor"),
            }
        }
        match self.type_kind(call.return_ty) {
            Type::Tensor(element, _) => self.require_exact(
                MirType::semantic(*element),
                scan_op.result_element_ty,
                span,
                "scan result element type differs from its tensor type",
            ),
            _ => self.error(span, "scan result is not a tensor"),
        }
    }

    fn resolve_scan_segment_bounds(
        &mut self,
        scan_op: &MirScanOp,
        call: &MirRuntimeCall,
        span: Span,
    ) -> Option<(usize, usize)> {
        let Ok(term_captures) = usize::try_from(scan_op.term_captures) else {
            self.error(span, "scan term capture count exceeds usize");
            return None;
        };
        let group_operands = scan_op.group.as_ref().map_or(Some(0), |group| {
            group.axes.iter().try_fold(0_usize, |count, axis| {
                count.checked_add(usize::try_from(axis.captures).ok()?.checked_add(1)?)
            })
        });
        let Some(group_operands) = group_operands else {
            self.error(span, "scan group operand count overflows usize");
            return None;
        };
        // Group captures/functions form a suffix. Bound it before slicing the term segment,
        // so corrupt capture metadata becomes a diagnostic rather than unchecked indexing.
        let Some(group_start) = call.args.len().checked_sub(group_operands) else {
            self.error(span, "scan group operands exceed call arguments");
            return None;
        };
        Some((term_captures, group_start))
    }

    fn validate_scan_term_helper(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        scan_op: &MirScanOp,
        call: &MirRuntimeCall,
        term_captures: usize,
        group_start: usize,
        span: Span,
    ) -> bool {
        let Some(term_function_position) = 1_usize
            .checked_add(term_captures)
            .filter(|position| *position < group_start)
        else {
            self.error(span, "scan term helper operands are missing");
            return false;
        };
        let Some(MirOperand::Constant(MirConstant::Function(term_id))) =
            call.args.get(term_function_position)
        else {
            self.error(span, "scan term helper function is missing");
            return false;
        };
        let Some(term) = scope.functions_by_id.get(term_id) else {
            self.error(span, "scan term helper does not resolve to a function");
            return false;
        };
        if term.params.len() != term_captures + usize::from(scan_op.rank) + 1 {
            self.error(
                span,
                "scan term helper must take captures, coordinates, and element",
            );
        }
        self.require_exact(
            term.return_ty,
            scan_op.term_ty,
            span,
            "scan term helper return type mismatch",
        );
        self.validate_helper_captures(
            scope,
            &call.args[1..term_function_position],
            &term.params,
            span,
            "scan term capture type mismatch",
        );
        if term_function_position + 1 != group_start {
            self.error(
                span,
                "scan call operands do not match the declared helper segments",
            );
            return false;
        }
        true
    }

    fn validate_scan_group(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        scan_op: &MirScanOp,
        group: &MirScanGroupOp,
        call: &MirRuntimeCall,
        group_start: usize,
        span: Span,
    ) {
        if group.axes.is_empty() {
            self.error(span, "scan group has no key axes");
            return;
        }
        // Each finite key domain is an axis of the group space. The individual domain bounds
        // can fit while their Cartesian-product cardinality overflows the runtime carrier.
        let mut group_count = Some(1_u64);
        let mut position = group_start;
        for axis in &group.axes {
            group_count = group_count.and_then(|count| count.checked_mul(axis.extent));
            let Some(next_position) =
                self.validate_scan_group_axis(scope, scan_op, axis, call, position, span)
            else {
                return;
            };
            position = next_position;
        }
        if group_count.is_none() {
            self.error(span, "scan group domain cardinality overflows u64");
        }
        if position != call.args.len() {
            self.error(span, "scan has trailing helper operands");
        }
    }

    fn validate_scan_group_axis(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        scan_op: &MirScanOp,
        axis: &MirScanGroupAxis,
        call: &MirRuntimeCall,
        position: usize,
        span: Span,
    ) -> Option<usize> {
        if axis.extent == 0 || axis.min.checked_add(i128::from(axis.extent - 1)).is_none() {
            self.error(span, "scan group axis has an invalid finite domain");
        }
        let Ok(captures) = usize::try_from(axis.captures) else {
            self.error(span, "scan key capture count exceeds usize");
            return None;
        };
        self.validate_mir_type(axis.key_ty, span);
        if !matches!(
            self.type_kind(axis.key_ty),
            Type::SizedNumeric(Primitive::Int, width)
                if width.is_signed_int() || width.is_unsigned_int()
        ) && !matches!(
            self.type_kind(axis.key_ty),
            Type::Primitive(Primitive::Int | Primitive::Signed)
        ) {
            self.error(span, "scan key type is not an integer");
        }
        let Some(function_position) = position.checked_add(captures) else {
            self.error(span, "scan key helper position overflows usize");
            return None;
        };
        let Some(MirOperand::Constant(MirConstant::Function(key_id))) =
            call.args.get(function_position)
        else {
            self.error(span, "scan key helper function is missing");
            return None;
        };
        let Some(key_fn) = scope.functions_by_id.get(key_id) else {
            self.error(span, "scan key helper does not resolve to a function");
            return None;
        };
        if key_fn.params.len() != captures + usize::from(scan_op.rank) {
            self.error(span, "scan key helper must take captures and coordinates");
        }
        self.require_exact(
            key_fn.return_ty,
            axis.key_ty,
            span,
            "scan key helper return type mismatch",
        );
        self.validate_helper_captures(
            scope,
            &call.args[position..function_position],
            &key_fn.params,
            span,
            "scan key capture type mismatch",
        );
        Some(function_position.saturating_add(1))
    }

    fn validate_helper_captures(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        arguments: &[MirOperand],
        parameters: &[crate::MirParam],
        span: Span,
        message: &'static str,
    ) {
        for (argument, parameter) in arguments.iter().zip(parameters.iter()) {
            if let Some(actual) = self.validate_operand(scope, argument, span) {
                self.require_assignable(actual, parameter.ty, span, message);
            }
        }
    }
}
