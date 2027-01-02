//! Thread-reduction (`thread`, la `filum`) and scan runtime-call validation for MIR.
//!
//! Validates `MirIntrinsic::ThreadReduce` (declared, grid, nested, and grouped
//! reductions) and `MirIntrinsic::Scan` (inclusive/exclusive scans and grouped
//! key domains), checking packed helper operand layouts without executing helpers.

use super::super::{FunctionScope, Validator};
use crate::{
    MirConstant, MirDeviceAxisDomain, MirDeviceFactorCaptureKind, MirDeviceFactorTerm,
    MirDeviceIntRange, MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding,
    MirDeviceRowAxisIndexMode, MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirFilumForm,
    MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirOperand, MirReduceOp, MirRuntimeCall,
    MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal, MirStatementKind, MirTerminatorKind,
    MirType, MirVirtualReduceDomain,
};
use handroll::FxHashSet;
use radix_lexer::Span;
use radix_types::{AccessMarker, Primitive, SpaceRef, Type, TypeId, i64s_from_literal_index};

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
            if let Some(plan) = &domain.integer_factor_plan {
                self.validate_virtual_space_factor_plan(scope, op, domain, plan, call, span);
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

    fn validate_virtual_space_factor_plan(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirFilumReduceOp,
        domain: &MirVirtualReduceDomain,
        plan: &MirDeviceSpaceFactorPlan,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if op.form != MirFilumForm::Grid
            || op.group.is_some()
            || !plan.op.matches_reduce_op(op.op)
            || plan.tie_break != MirDeviceTieBreak::FirstDeclarationOrdinal
        {
            self.error(
                span,
                "virtual space factor plan has invalid reduction form, operator, or tie-break",
            );
        }

        self.validate_factor_plan_output_binding(op, domain, plan, call, span);
        let axis_bounds = self.validate_factor_plan_extents_and_domains(op, domain, plan, span);
        self.validate_factor_plan_membership_and_captures(scope, op, domain, plan, call, span);
        self.validate_factor_plan_ranges_and_widths(plan, span);
        self.validate_factor_plan_factors_and_terms(plan, axis_bounds.as_deref(), span);
        self.validate_factor_plan_scratch_layout(plan, span);
    }

    fn validate_factor_plan_output_binding(
        &mut self,
        op: &MirFilumReduceOp,
        domain: &MirVirtualReduceDomain,
        plan: &MirDeviceSpaceFactorPlan,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        match plan.output_binding {
            MirDeviceOutputBinding::ScalarScore {
                output_width,
                has_fallback,
            } => {
                if !matches!(op.op, MirReduceOp::Min | MirReduceOp::Max)
                    || has_fallback != domain.has_fallback
                {
                    self.error(
                        span,
                        "scalar factor plan output binding mismatches reduction operator or fallback",
                    );
                }
                if domain.has_fallback {
                    let valid_fallback = match call.args.first() {
                        Some(MirOperand::Constant(MirConstant::Int(v))) => {
                            output_width.fits_i128(i128::from(*v), i128::from(*v))
                        }
                        Some(MirOperand::Constant(MirConstant::UInt(v))) => {
                            output_width.fits_i128(i128::from(*v), i128::from(*v))
                        }
                        _ => false,
                    };
                    if !valid_fallback {
                        self.error(
                            span,
                            "scalar factor plan fallback operand must be an integer constant fitting output_width",
                        );
                    }
                }
                let Some((actual_width, (lo, hi))) =
                    self.exact_signed_device_width(call.return_ty.semantic_id())
                else {
                    self.error(
                        span,
                        "scalar factor plan call return type must be an exact signed 32-bit or 64-bit integer",
                    );
                    return;
                };
                if actual_width != output_width {
                    self.error(
                        span,
                        "scalar factor plan output width must exactly match call return type width",
                    );
                }
                if !output_width.fits_range(plan.proven_score_range)
                    || i128::from(plan.proven_score_range.lo) < lo
                    || i128::from(plan.proven_score_range.hi) > hi
                {
                    self.error(
                        span,
                        "scalar factor plan proven score range exceeds output integer width",
                    );
                }
            }
            MirDeviceOutputBinding::ArgPointCoordinates { rank } => {
                if !matches!(op.op, MirReduceOp::ArgMin | MirReduceOp::ArgMax)
                    || usize::from(rank) != op.coordinates.len()
                    || domain.has_fallback
                {
                    self.error(
                        span,
                        "arg factor plan output binding mismatches operator, rank, or fallback",
                    );
                }
                let valid_point = self.peel_aliases(call.return_ty.semantic_id()).is_some_and(
                    |peeled| match self.context.types.get(peeled) {
                        Type::Point(SpaceRef::Named(space_id)) => self
                            .context
                            .types
                            .space_domain(*space_id)
                            .is_none_or(|spec| spec.axes.len() == usize::from(rank)),
                        Type::Point(_) => true,
                        _ => false,
                    },
                );
                let valid_return = valid_point
                    || self.aliased_tuple_arity(call.return_ty) == Some(op.coordinates.len());
                if !valid_return {
                    self.error(
                        span,
                        "arg factor plan call return type must be a rank-matched space point or coordinate tuple",
                    );
                }
            }
        }
    }

    fn validate_factor_plan_extents_and_domains(
        &mut self,
        op: &MirFilumReduceOp,
        domain: &MirVirtualReduceDomain,
        plan: &MirDeviceSpaceFactorPlan,
        span: Span,
    ) -> Option<Vec<(i128, i128)>> {
        if plan.ordered_extents != domain.extents
            || plan.ordered_extents.is_empty()
            || plan.ordered_extents.iter().any(|&extent| extent == 0)
        {
            self.error(
                span,
                "virtual space factor plan ordered extents are empty or mismatch domain extents",
            );
        }
        let rank = plan.ordered_extents.len();
        let coords_match = op.coordinates.len() == rank
            && plan.coordinate_locals.len() == rank
            && plan
                .coordinate_locals
                .iter()
                .zip(&op.coordinates)
                .all(|(local, coord)| *local == coord.local);
        if !coords_match || plan.term_binder != op.term_binder {
            self.error(
                span,
                "virtual space factor plan coordinate locals or term binder mismatch reduction binders",
            );
        }
        if plan.axis_domains.len() != rank {
            self.error(
                span,
                "virtual space factor plan axis domain count mismatches domain rank",
            );
            return None;
        }
        let mut bounds = Vec::with_capacity(rank);
        for (axis_index, axis_domain) in plan.axis_domains.iter().enumerate() {
            let expected_len = plan.ordered_extents.get(axis_index).copied();
            let actual_len = match axis_domain {
                MirDeviceAxisDomain::Range { len, .. } => Some(*len),
                MirDeviceAxisDomain::ExplicitValues(values) => u64::try_from(values.len()).ok(),
            };
            let Some(axis_bounds) = factor_axis_domain_bounds(axis_domain) else {
                self.error(
                    span,
                    "virtual space factor plan axis domain has empty or overflowing bounds",
                );
                return None;
            };
            if actual_len != expected_len {
                self.error(
                    span,
                    "virtual space factor plan axis domain length mismatches ordered extent",
                );
            }
            bounds.push(axis_bounds);
        }
        Some(bounds)
    }

    fn validate_factor_plan_membership_and_captures(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirFilumReduceOp,
        domain: &MirVirtualReduceDomain,
        plan: &MirDeviceSpaceFactorPlan,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let Some(term_captures) = op
            .term_captures
            .and_then(|count| usize::try_from(count).ok())
        else {
            self.error(
                span,
                "virtual space factor plan requires term helper captures metadata",
            );
            return;
        };
        let prefix = usize::from(domain.has_fallback);
        let Some(predicate_captures) = usize::try_from(domain.predicate_captures).ok() else {
            self.error(
                span,
                "virtual space factor plan predicate captures overflow usize",
            );
            return;
        };
        let rank = plan.ordered_extents.len();
        let Some(pred_captures_start) = prefix
            .checked_add(term_captures)
            .and_then(|n| n.checked_add(1))
        else {
            self.error(
                span,
                "virtual space factor plan predicate capture offset overflows usize",
            );
            return;
        };
        let Some(pred_index) = pred_captures_start.checked_add(predicate_captures) else {
            self.error(
                span,
                "virtual space factor plan predicate helper offset overflows usize",
            );
            return;
        };
        let pred_fn = pred_index
            .checked_sub(0)
            .and_then(|idx| call.args.get(idx))
            .and_then(|arg| match arg {
                MirOperand::Constant(MirConstant::Function(id)) => {
                    scope.functions_by_id.get(id).copied()
                }
                _ => None,
            });
        let Some(pred_fn) = pred_fn else {
            self.error(
                span,
                "virtual space factor plan predicate helper function does not resolve",
            );
            return;
        };
        let expected_pred_params = predicate_captures
            .checked_add(rank)
            .and_then(|n| n.checked_add(1));
        if expected_pred_params != Some(pred_fn.params.len()) {
            self.error(
                span,
                "virtual space factor plan predicate helper parameter count mismatches captures and rank",
            );
        }
        let pred_returns_bool = self
            .peel_aliases(pred_fn.return_ty.semantic_id())
            .is_some_and(|peeled| {
                matches!(
                    self.context.types.get(peeled),
                    Type::Primitive(Primitive::Bool)
                )
            });
        if !pred_returns_bool {
            self.error(
                span,
                "virtual space factor plan predicate helper must return boolean",
            );
        }
        if predicate_captures > 0 && pred_fn.params.len() >= predicate_captures {
            if let Some(capture_args) = call.args.get(pred_captures_start..pred_index) {
                self.validate_helper_captures(
                    scope,
                    capture_args,
                    &pred_fn.params[..predicate_captures],
                    span,
                    "virtual space factor plan predicate capture type mismatch",
                );
            }
        }

        match plan.membership {
            MirDeviceMembership::Unconstrained => {
                if domain.predicate_captures != 0 {
                    self.error(
                        span,
                        "unconstrained virtual space factor plan cannot declare predicate captures",
                    );
                }
                if !is_trivial_unconstrained_predicate_fn(pred_fn) {
                    self.error(
                        span,
                        "unconstrained virtual space factor plan requires a side-effect-free predicate helper that always returns true",
                    );
                }
            }
            MirDeviceMembership::PredicateHelper {
                predicate_captures: expected,
            } => {
                if expected != domain.predicate_captures {
                    self.error(
                        span,
                        "virtual space factor plan predicate captures mismatch virtual domain",
                    );
                }
            }
        }

        if self
            .exact_signed_device_width(op.term_ty.semantic_id())
            .is_none()
        {
            self.error(
                span,
                "virtual space factor plan op.term_ty must be an exact signed 32-bit or 64-bit integer",
            );
        }

        let Some(MirOperand::Constant(MirConstant::Function(term_fn_id))) = prefix
            .checked_add(term_captures)
            .and_then(|idx| call.args.get(idx))
        else {
            self.error(
                span,
                "virtual space factor plan term helper function operand is missing",
            );
            return;
        };
        let Some(term_fn) = scope.functions_by_id.get(term_fn_id).copied() else {
            self.error(
                span,
                "virtual space factor plan term helper function does not resolve",
            );
            return;
        };
        self.require_exact(
            term_fn.return_ty,
            op.term_ty,
            span,
            "virtual space factor plan term helper return type mismatch",
        );
        let expected_params = term_captures
            .checked_add(rank)
            .and_then(|n| n.checked_add(1));
        if expected_params != Some(term_fn.params.len()) {
            self.error(
                span,
                "virtual space factor plan term helper parameter count mismatches captures and coordinates",
            );
            return;
        }
        let coord_params_match = term_fn.params[term_captures..term_captures + rank]
            .iter()
            .zip(&plan.coordinate_locals)
            .all(|(param, local)| param.local == *local);
        if !coord_params_match || term_fn.params[term_captures + rank].local != plan.term_binder {
            self.error(
                span,
                "virtual space factor plan coordinate locals or term binder mismatch term helper parameters",
            );
        }

        let mut seen_capture_indices = FxHashSet::default();
        for (expected_idx, capture) in plan.captures.iter().enumerate() {
            if usize::try_from(capture.id.0).ok() != Some(expected_idx) {
                self.error(
                    span,
                    "virtual space factor plan capture id does not match dense capture index",
                );
            }
            let Ok(tc_idx) = usize::try_from(capture.term_capture_index) else {
                self.error(
                    span,
                    "virtual space factor plan term capture index overflows usize",
                );
                continue;
            };
            if tc_idx >= term_captures || !seen_capture_indices.insert(tc_idx) {
                self.error(
                    span,
                    "virtual space factor plan term capture index is out of range or duplicated",
                );
                continue;
            }
            let Some(param) = term_fn.params.get(tc_idx) else {
                self.error(
                    span,
                    "virtual space factor plan term capture parameter is out of range",
                );
                continue;
            };
            if param.local != capture.param_local {
                self.error(
                    span,
                    "virtual space factor plan capture param local mismatches term helper parameter",
                );
            }
            let Some(arg_ty) = prefix
                .checked_add(tc_idx)
                .and_then(|arg_idx| call.args.get(arg_idx))
                .and_then(|arg| self.validate_operand(scope, arg, span))
            else {
                self.error(
                    span,
                    "virtual space factor plan capture operand is missing or ill-typed",
                );
                continue;
            };
            self.validate_factor_capture_kind(capture, arg_ty, param.ty, span);
        }
    }

    fn validate_factor_capture_kind(
        &mut self,
        capture: &crate::MirDeviceFactorCapture,
        arg_ty: MirType,
        param_ty: MirType,
        span: Span,
    ) {
        self.require_assignable(
            arg_ty,
            param_ty,
            span,
            "virtual space factor plan capture operand is not assignable to term parameter",
        );
        match &capture.kind {
            MirDeviceFactorCaptureKind::Scalar { width } => {
                if self.exact_signed_device_width_unaccess(arg_ty.semantic_id()) != Some(*width)
                    || self.exact_signed_device_width_unaccess(param_ty.semantic_id())
                        != Some(*width)
                {
                    self.error(
                        span,
                        "virtual space factor plan scalar capture type must match declared signed integer width",
                    );
                }
            }
            MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank,
                elem_width,
                shape,
            } => {
                if *rank == 0 || shape.len() != usize::from(*rank) || shape.contains(&0) {
                    self.error(
                        span,
                        "virtual space factor plan read-only tensor capture has invalid rank or shape",
                    );
                    return;
                }
                for ty in [arg_ty, param_ty] {
                    let Some((saw_mut, peeled)) =
                        self.peel_aliases_and_access_checked(ty.semantic_id())
                    else {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture has cyclic alias",
                        );
                        continue;
                    };
                    if saw_mut {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture cannot be mutable",
                        );
                        continue;
                    }
                    let Type::Tensor(elem_ty, shape_id) = *self.context.types.get(peeled) else {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture operand is not a tensor",
                        );
                        continue;
                    };
                    if self
                        .static_tensor_rank(MirType::semantic(peeled))
                        .is_some_and(|static_rank| static_rank != usize::from(*rank))
                    {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture rank mismatches tensor type",
                        );
                    }
                    let Some(static_dims) =
                        i64s_from_literal_index(shape_id, self.context.types.as_table())
                    else {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture requires known static tensor shape",
                        );
                        continue;
                    };
                    let converted = static_dims
                        .into_iter()
                        .map(|dim| u64::try_from(dim).ok())
                        .collect::<Option<Vec<_>>>();
                    if converted.as_deref() != Some(shape.as_slice()) {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture static shape mismatches tensor type",
                        );
                    }
                    if self.exact_signed_device_width_unaccess(elem_ty) != Some(*elem_width) {
                        self.error(
                            span,
                            "virtual space factor plan tensor capture element type must match declared signed integer width",
                        );
                    }
                }
            }
        }
    }

    fn validate_factor_plan_ranges_and_widths(
        &mut self,
        plan: &MirDeviceSpaceFactorPlan,
        span: Span,
    ) {
        if !matches!(plan.device_max_bits, 32 | 64) {
            self.error(
                span,
                "virtual space factor plan device_max_bits must be 32 or 64",
            );
        }
        if plan.table_cell_width > plan.accumulator_width
            || plan.accumulator_width.bits() > plan.device_max_bits
        {
            self.error(
                span,
                "virtual space factor plan carrier widths exceed device ceiling or table_cell_width > accumulator_width",
            );
        }
        if !plan.proven_score_range.is_valid()
            || !plan.proven_intermediate_hull.is_valid()
            || !plan.constant.proven_range.is_valid()
            || plan.unary.iter().any(|u| !u.proven_range.is_valid())
            || plan.pairs.iter().any(|p| !p.proven_range.is_valid())
        {
            self.error(
                span,
                "virtual space factor plan contains an inverted proven integer range (lo > hi)",
            );
            return;
        }
        if !plan.table_cell_width.fits_range(plan.constant.proven_range)
            || plan
                .unary
                .iter()
                .any(|u| !plan.table_cell_width.fits_range(u.proven_range))
            || plan
                .pairs
                .iter()
                .any(|p| !plan.table_cell_width.fits_range(p.proven_range))
        {
            self.error(
                span,
                "virtual space factor plan factor range exceeds table_cell_width",
            );
        }

        let hull_lo = i128::from(plan.proven_intermediate_hull.lo);
        let hull_hi = i128::from(plan.proven_intermediate_hull.hi);
        if !plan
            .accumulator_width
            .fits_range(plan.proven_intermediate_hull)
            || !plan.accumulator_width.fits_range(plan.proven_score_range)
            || i128::from(plan.proven_score_range.lo) < hull_lo
            || i128::from(plan.proven_score_range.hi) > hull_hi
        {
            self.error(
                span,
                "virtual space factor plan score or hull exceeds accumulator_width or hull enclosure",
            );
        }

        let mut acc_lo = i128::from(plan.constant.proven_range.lo);
        let mut acc_hi = i128::from(plan.constant.proven_range.hi);
        let mut check_prefix = |lo: i128, hi: i128| {
            if !plan.accumulator_width.fits_i128(lo, hi) || lo < hull_lo || hi > hull_hi {
                self.error(
                    span,
                    "virtual space factor plan re-summed factor bounds exceed accumulator_width or proven_intermediate_hull",
                );
                false
            } else {
                true
            }
        };
        if !check_prefix(acc_lo, acc_hi) {
            return;
        }
        for unary in &plan.unary {
            let (Some(next_lo), Some(next_hi)) = (
                acc_lo.checked_add(i128::from(unary.proven_range.lo)),
                acc_hi.checked_add(i128::from(unary.proven_range.hi)),
            ) else {
                self.error(span, "virtual space factor plan running sum overflows i128");
                return;
            };
            acc_lo = next_lo;
            acc_hi = next_hi;
            if !check_prefix(acc_lo, acc_hi) {
                return;
            }
        }
        for pair in &plan.pairs {
            let (Some(next_lo), Some(next_hi)) = (
                acc_lo.checked_add(i128::from(pair.proven_range.lo)),
                acc_hi.checked_add(i128::from(pair.proven_range.hi)),
            ) else {
                self.error(span, "virtual space factor plan running sum overflows i128");
                return;
            };
            acc_lo = next_lo;
            acc_hi = next_hi;
            if !check_prefix(acc_lo, acc_hi) {
                return;
            }
        }
        if acc_lo < i128::from(plan.proven_score_range.lo)
            || acc_hi > i128::from(plan.proven_score_range.hi)
        {
            self.error(
                span,
                "virtual space factor plan final re-summed factor bounds exceed proven_score_range",
            );
        }
    }

    fn validate_factor_plan_factors_and_terms(
        &mut self,
        plan: &MirDeviceSpaceFactorPlan,
        axis_bounds: Option<&[(i128, i128)]>,
        span: Span,
    ) {
        let rank = plan.ordered_extents.len();
        if plan.constant.slice.len_cells != 1 {
            self.error(
                span,
                "virtual space factor plan constant slice must have len_cells == 1",
            );
        }
        self.validate_factor_term_list(
            plan,
            &plan.constant.terms,
            FactorAxisScope::Constant,
            plan.constant.proven_range,
            axis_bounds,
            span,
        );

        let mut prev_unary_axis: Option<u32> = None;
        for unary in &plan.unary {
            if prev_unary_axis.is_some_and(|prev| prev >= unary.axis) {
                self.error(
                    span,
                    "virtual space factor plan unary axes must be strictly ascending",
                );
            }
            prev_unary_axis = Some(unary.axis);
            let axis_idx = usize::try_from(unary.axis).ok();
            let expected_extent = axis_idx.and_then(|idx| plan.ordered_extents.get(idx).copied());
            if expected_extent != Some(unary.extent)
                || axis_idx.is_none_or(|idx| idx >= rank)
                || unary.slice.len_cells != unary.extent
            {
                self.error(
                    span,
                    "virtual space factor plan unary factor has out-of-range axis or mismatched extent",
                );
            }
            self.validate_factor_term_list(
                plan,
                &unary.terms,
                FactorAxisScope::Unary(unary.axis),
                unary.proven_range,
                axis_bounds,
                span,
            );
        }

        let mut prev_pair: Option<(u32, u32)> = None;
        for pair in &plan.pairs {
            let key = (pair.left_axis, pair.right_axis);
            if prev_pair.is_some_and(|prev| prev >= key) {
                self.error(
                    span,
                    "virtual space factor plan pairs must be strictly ascending and unique",
                );
            }
            prev_pair = Some(key);
            let left_idx = usize::try_from(pair.left_axis).ok();
            let right_idx = usize::try_from(pair.right_axis).ok();
            let left_ext = left_idx.and_then(|idx| plan.ordered_extents.get(idx).copied());
            let right_ext = right_idx.and_then(|idx| plan.ordered_extents.get(idx).copied());
            if pair.left_axis >= pair.right_axis
                || right_idx.is_none_or(|idx| idx >= rank)
                || left_ext != Some(pair.left_extent)
                || right_ext != Some(pair.right_extent)
                || pair.left_extent.checked_mul(pair.right_extent) != Some(pair.slice.len_cells)
            {
                self.error(
                    span,
                    "virtual space factor plan pair factor has invalid axis ordering, extent, or cell count",
                );
            }
            self.validate_factor_term_list(
                plan,
                &pair.terms,
                FactorAxisScope::Pair(pair.left_axis, pair.right_axis),
                pair.proven_range,
                axis_bounds,
                span,
            );
        }
    }

    fn validate_factor_term_list(
        &mut self,
        plan: &MirDeviceSpaceFactorPlan,
        terms: &[MirDeviceFactorTerm],
        scope: FactorAxisScope,
        proven_range: MirDeviceIntRange,
        axis_bounds: Option<&[(i128, i128)]>,
        span: Span,
    ) {
        let mut scalar_only = true;
        let mut poly_iv = (0i128, 0i128);
        let mut poly_ok = true;
        let mut intermediates_ok = true;

        let fits_cell = |iv: (i128, i128)| plan.table_cell_width.fits_i128(iv.0, iv.1);

        for term in terms {
            match *term {
                MirDeviceFactorTerm::Constant { value } => {
                    let iv = (i128::from(value), i128::from(value));
                    if !fits_cell(iv) {
                        self.error(
                            span,
                            "virtual space factor plan constant term exceeds table_cell_width",
                        );
                    }
                    if let Some(next) = checked_iv_add(poly_iv, iv) {
                        poly_iv = next;
                        intermediates_ok &= fits_cell(poly_iv);
                    } else {
                        poly_ok = false;
                    }
                }
                MirDeviceFactorTerm::AxisLinear { axis, coeff } => {
                    if !scope.allows_axis(axis) {
                        self.error(
                            span,
                            "virtual space factor plan AxisLinear term references disallowed axis",
                        );
                    }
                    if let Some(x_iv) = axis_bounds
                        .and_then(|b| usize::try_from(axis).ok().and_then(|i| b.get(i).copied()))
                        && let Some(term_iv) =
                            checked_iv_mul(x_iv, (i128::from(coeff), i128::from(coeff)))
                        && let Some(next) = checked_iv_add(poly_iv, term_iv)
                    {
                        intermediates_ok &=
                            fits_cell(x_iv) && fits_cell(term_iv) && fits_cell(next);
                        poly_iv = next;
                    } else {
                        poly_ok = false;
                    }
                }
                MirDeviceFactorTerm::AxisSquare { axis, coeff } => {
                    if !scope.allows_axis(axis) {
                        self.error(
                            span,
                            "virtual space factor plan AxisSquare term references disallowed axis",
                        );
                    }
                    if let Some(x_iv) = axis_bounds
                        .and_then(|b| usize::try_from(axis).ok().and_then(|i| b.get(i).copied()))
                        && let Some(sq_iv) = checked_iv_square(x_iv)
                        && let Some(term_iv) =
                            checked_iv_mul(sq_iv, (i128::from(coeff), i128::from(coeff)))
                        && let Some(next) = checked_iv_add(poly_iv, term_iv)
                    {
                        intermediates_ok &= fits_cell(x_iv)
                            && fits_cell(sq_iv)
                            && fits_cell(term_iv)
                            && fits_cell(next);
                        poly_iv = next;
                    } else {
                        poly_ok = false;
                    }
                }
                MirDeviceFactorTerm::AxisPairProduct {
                    left_axis,
                    right_axis,
                    coeff,
                } => {
                    if !scope.allows_pair(left_axis, right_axis) {
                        self.error(
                            span,
                            "virtual space factor plan AxisPairProduct term references disallowed axes",
                        );
                    }
                    if let (Some(lx), Some(rx)) = (
                        axis_bounds.and_then(|b| {
                            usize::try_from(left_axis)
                                .ok()
                                .and_then(|i| b.get(i).copied())
                        }),
                        axis_bounds.and_then(|b| {
                            usize::try_from(right_axis)
                                .ok()
                                .and_then(|i| b.get(i).copied())
                        }),
                    ) && let Some(prod_iv) = checked_iv_mul(lx, rx)
                        && let Some(term_iv) =
                            checked_iv_mul(prod_iv, (i128::from(coeff), i128::from(coeff)))
                        && let Some(next) = checked_iv_add(poly_iv, term_iv)
                    {
                        intermediates_ok &= fits_cell(lx)
                            && fits_cell(rx)
                            && fits_cell(prod_iv)
                            && fits_cell(term_iv)
                            && fits_cell(next);
                        poly_iv = next;
                    } else {
                        poly_ok = false;
                    }
                }
                MirDeviceFactorTerm::ScalarCapture { capture, .. } => {
                    scalar_only = false;
                    let valid_cap = usize::try_from(capture.0)
                        .ok()
                        .and_then(|idx| plan.captures.get(idx))
                        .is_some_and(|cap| {
                            matches!(cap.kind, MirDeviceFactorCaptureKind::Scalar { .. })
                        });
                    if !valid_cap {
                        self.error(
                            span,
                            "virtual space factor plan ScalarCapture references invalid or non-scalar capture id",
                        );
                    }
                }
                MirDeviceFactorTerm::AxisByScalarCapture { axis, capture, .. } => {
                    scalar_only = false;
                    if !scope.allows_axis(axis) {
                        self.error(
                            span,
                            "virtual space factor plan AxisByScalarCapture references disallowed axis",
                        );
                    }
                    let valid_cap = usize::try_from(capture.0)
                        .ok()
                        .and_then(|idx| plan.captures.get(idx))
                        .is_some_and(|cap| {
                            matches!(cap.kind, MirDeviceFactorCaptureKind::Scalar { .. })
                        });
                    if !valid_cap {
                        self.error(
                            span,
                            "virtual space factor plan AxisByScalarCapture references invalid or non-scalar capture id",
                        );
                    }
                }
                MirDeviceFactorTerm::RowSumTerm {
                    row_extent,
                    row_tensor_capture,
                    row_dim,
                    axis_dim,
                    ..
                } => {
                    scalar_only = false;
                    let cap = usize::try_from(row_tensor_capture.0)
                        .ok()
                        .and_then(|idx| plan.captures.get(idx));
                    let Some(MirDeviceFactorCaptureKind::ReadOnlyTensor { rank, shape, .. }) =
                        cap.map(|c| &c.kind)
                    else {
                        self.error(
                            span,
                            "virtual space factor plan RowSumTerm references invalid or non-tensor capture id",
                        );
                        continue;
                    };
                    if row_extent == 0
                        || *rank != 1 + u8::from(axis_dim.is_some())
                        || row_dim >= *rank
                        || shape
                            .get(usize::from(row_dim))
                            .is_none_or(|&len| row_extent > len)
                    {
                        self.error(
                            span,
                            "virtual space factor plan RowSumTerm has invalid row_extent, tensor rank, or row_dim",
                        );
                    }
                    if let Some((dim, axis, mode)) = axis_dim {
                        if dim >= *rank || dim == row_dim {
                            self.error(
                                span,
                                "virtual space factor plan RowSumTerm axis_dim is out of tensor rank or collides with row_dim",
                            );
                        }
                        if !scope.allows_axis(axis) {
                            self.error(
                                span,
                                "virtual space factor plan RowSumTerm references disallowed axis",
                            );
                        }
                        let Some(&dim_len) = shape.get(usize::from(dim)) else {
                            self.error(
                                span,
                                "virtual space factor plan RowSumTerm axis_dim exceeds tensor shape",
                            );
                            continue;
                        };
                        match mode {
                            MirDeviceRowAxisIndexMode::CoordinatePosition => {
                                let ext_ok = usize::try_from(axis)
                                    .ok()
                                    .and_then(|idx| plan.ordered_extents.get(idx).copied())
                                    .is_some_and(|ext| ext <= dim_len);
                                if !ext_ok {
                                    self.error(
                                        span,
                                        "virtual space factor plan RowSumTerm CoordinatePosition extent exceeds tensor dimension",
                                    );
                                }
                            }
                            MirDeviceRowAxisIndexMode::AxisValue => {
                                let val_ok = axis_bounds
                                    .and_then(|b| {
                                        usize::try_from(axis)
                                            .ok()
                                            .and_then(|idx| b.get(idx).copied())
                                    })
                                    .is_some_and(|(lo, hi)| {
                                        lo >= 0
                                            && u64::try_from(hi)
                                                .is_ok_and(|hi_u64| hi_u64 < dim_len)
                                    });
                                if !val_ok {
                                    self.error(
                                        span,
                                        "virtual space factor plan RowSumTerm AxisValue range exceeds tensor dimension",
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if !poly_ok || !intermediates_ok || !fits_cell(poly_iv) {
            self.error(
                span,
                "virtual space factor plan polynomial bounds or intermediates exceed table_cell_width",
            );
        }
        if scalar_only
            && poly_ok
            && (poly_iv.0 < i128::from(proven_range.lo) || poly_iv.1 > i128::from(proven_range.hi))
        {
            self.error(
                span,
                "virtual space factor plan scalar-only polynomial range exceeds factor proven_range",
            );
        }
    }

    fn validate_factor_plan_scratch_layout(&mut self, plan: &MirDeviceSpaceFactorPlan, span: Span) {
        let scratch = &plan.scratch;
        if scratch.cell_size_bytes != plan.table_cell_width.bytes()
            || scratch.alignment_bytes < scratch.cell_size_bytes
            || !scratch.alignment_bytes.is_power_of_two()
            || scratch.max_address_bytes > u64::from(u32::MAX)
        {
            self.error(
                span,
                "virtual space factor plan scratch geometry or address limit is invalid",
            );
            return;
        }
        let mask = scratch.alignment_bytes - 1;
        let mut cell_cursor = 0u64;
        let mut byte_cursor = 0u64;

        let slices = std::iter::once(&plan.constant.slice)
            .chain(plan.unary.iter().map(|u| &u.slice))
            .chain(plan.pairs.iter().map(|p| &p.slice));
        for slice in slices {
            let Some(expected_len_bytes) = slice.len_cells.checked_mul(scratch.cell_size_bytes)
            else {
                self.error(
                    span,
                    "virtual space factor plan slice byte length overflows u64",
                );
                return;
            };
            let Some(expected_offset_bytes) = byte_cursor.checked_add(mask).map(|v| v & !mask)
            else {
                self.error(
                    span,
                    "virtual space factor plan slice alignment overflows u64",
                );
                return;
            };
            if slice.offset_cells != cell_cursor
                || slice.offset_bytes != expected_offset_bytes
                || slice.len_bytes != expected_len_bytes
            {
                self.error(
                    span,
                    "virtual space factor plan slices overlap, are misaligned, or have wrong cell/byte offsets",
                );
                return;
            }
            let Some(next_cells) = cell_cursor.checked_add(slice.len_cells) else {
                self.error(span, "virtual space factor plan cell cursor overflows u64");
                return;
            };
            let Some(next_bytes) = slice.offset_bytes.checked_add(slice.len_bytes) else {
                self.error(span, "virtual space factor plan byte cursor overflows u64");
                return;
            };
            cell_cursor = next_cells;
            byte_cursor = next_bytes;
        }

        let Some(padded_total) = byte_cursor.checked_add(mask).map(|v| v & !mask) else {
            self.error(
                span,
                "virtual space factor plan padded byte total overflows u64",
            );
            return;
        };
        if cell_cursor != scratch.logical_cell_count
            || padded_total != scratch.padded_total_bytes
            || scratch.padded_total_bytes > scratch.max_scratch_bytes
            || scratch.padded_total_bytes > scratch.max_address_bytes
        {
            self.error(
                span,
                "virtual space factor plan scratch totals exceed scratch budget or address limit",
            );
        }
    }

    fn peel_aliases_and_access_checked(&self, mut ty_id: TypeId) -> Option<(bool, TypeId)> {
        let mut seen = FxHashSet::default();
        let mut saw_mut = false;
        loop {
            if !seen.insert(ty_id) {
                return None;
            }
            let (marker, unaccess) = self.context.types.peel_access_marker(ty_id);
            if matches!(marker, Some(AccessMarker::Mut)) {
                saw_mut = true;
            }
            if let Type::Alias(_, inner) = self.context.types.get(unaccess) {
                ty_id = *inner;
            } else {
                return Some((saw_mut, unaccess));
            }
        }
    }

    fn exact_signed_device_width(
        &self,
        ty_id: TypeId,
    ) -> Option<(MirDeviceIntWidth, (i128, i128))> {
        let peeled = self.peel_aliases(ty_id)?;
        match self.context.types.get(peeled) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => Some((
                MirDeviceIntWidth::I64,
                (i128::from(i64::MIN), i128::from(i64::MAX)),
            )),
            Type::SizedNumeric(Primitive::Int, width) if width.is_signed_int() => {
                let range = width.integer_range()?;
                match width.int_bit_width()? {
                    32 => Some((MirDeviceIntWidth::I32, range)),
                    64 => Some((MirDeviceIntWidth::I64, range)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn exact_signed_device_width_unaccess(&self, ty_id: TypeId) -> Option<MirDeviceIntWidth> {
        let (saw_mut, peeled) = self.peel_aliases_and_access_checked(ty_id)?;
        if saw_mut {
            return None;
        }
        self.exact_signed_device_width(peeled).map(|(w, _)| w)
    }
}

fn is_trivial_unconstrained_predicate_fn(pred_fn: &crate::MirFunction) -> bool {
    if pred_fn.blocks.is_empty() {
        return false;
    }
    let mut saw_return = false;
    for block in &pred_fn.blocks {
        if block.statements.iter().any(|stmt| {
            matches!(
                stmt.kind,
                MirStatementKind::Call { .. } | MirStatementKind::RuntimeCall { .. }
            )
        }) {
            return false;
        }
        match &block.terminator.kind {
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Bool(true)))) => {
                saw_return = true;
            }
            MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Branch { .. }
            | MirTerminatorKind::Switch { .. } => {}
            _ => return false,
        }
    }
    saw_return
}

#[derive(Clone, Copy)]
enum FactorAxisScope {
    Constant,
    Unary(u32),
    Pair(u32, u32),
}

impl FactorAxisScope {
    const fn allows_axis(self, axis: u32) -> bool {
        match self {
            Self::Constant => false,
            Self::Unary(expected) => axis == expected,
            Self::Pair(left, right) => axis == left || axis == right,
        }
    }

    const fn allows_pair(self, left_axis: u32, right_axis: u32) -> bool {
        match self {
            Self::Pair(left, right) => left_axis == left && right_axis == right,
            Self::Constant | Self::Unary(_) => false,
        }
    }
}

fn factor_axis_domain_bounds(domain: &MirDeviceAxisDomain) -> Option<(i128, i128)> {
    match domain {
        MirDeviceAxisDomain::Range { start, step, len } => {
            if *len == 0 || *step == 0 {
                return None;
            }
            let offset = i128::from(*step).checked_mul(i128::from(*len - 1))?;
            let last = i128::from(*start).checked_add(offset)?;
            if i64::try_from(last).is_err() {
                return None;
            }
            let first = i128::from(*start);
            Some((first.min(last), first.max(last)))
        }
        MirDeviceAxisDomain::ExplicitValues(values) => {
            let first = *values.first()?;
            let (mut lo, mut hi) = (first, first);
            let mut seen = FxHashSet::default();
            for &value in values {
                if !seen.insert(value) {
                    return None;
                }
                lo = lo.min(value);
                hi = hi.max(value);
            }
            Some((i128::from(lo), i128::from(hi)))
        }
    }
}

fn checked_iv_add((l_lo, l_hi): (i128, i128), (r_lo, r_hi): (i128, i128)) -> Option<(i128, i128)> {
    Some((l_lo.checked_add(r_lo)?, l_hi.checked_add(r_hi)?))
}

fn checked_iv_mul((l_lo, l_hi): (i128, i128), (r_lo, r_hi): (i128, i128)) -> Option<(i128, i128)> {
    let p1 = l_lo.checked_mul(r_lo)?;
    let p2 = l_lo.checked_mul(r_hi)?;
    let p3 = l_hi.checked_mul(r_lo)?;
    let p4 = l_hi.checked_mul(r_hi)?;
    Some((p1.min(p2).min(p3).min(p4), p1.max(p2).max(p3).max(p4)))
}

fn checked_iv_square((lo, hi): (i128, i128)) -> Option<(i128, i128)> {
    if lo <= 0 && 0 <= hi {
        let max_abs = lo.unsigned_abs().max(hi.unsigned_abs());
        let sq = i128::try_from(max_abs.checked_mul(max_abs)?).ok()?;
        Some((0, sq))
    } else {
        let s_lo = i128::try_from(lo.unsigned_abs().checked_mul(lo.unsigned_abs())?).ok()?;
        let s_hi = i128::try_from(hi.unsigned_abs().checked_mul(hi.unsigned_abs())?).ok()?;
        Some((s_lo.min(s_hi), s_lo.max(s_hi)))
    }
}
