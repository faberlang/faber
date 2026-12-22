//! Runtime-call well-formedness and shared collection/numeric classification for MIR validation.
//!
//! `stmt.rs` sends runtime-call statements here with their optional destination and function scope.
//! This module checks the declared result, operand references, intrinsic-specific arities and type
//! relationships, and destination compatibility. It also supplies category predicates used by the
//! value and aggregate checkers. It does not execute calls, repeat source typechecking, or prove
//! target support. General operand, type, and destination rules live in the sibling `value.rs`,
//! `type.rs`, and `aggregate.rs` files.
//!
//! Type and index IDs must address the accompanying `MirValidationContext` arenas. The context also
//! supplies field schemas, optional-field sets, canonical conversation definitions, and layouts
//! for atomic and GPU checks. Helper function IDs resolve through the program-wide index in
//! `FunctionScope`, not the context's source-definition signature table. Local and temporary IDs
//! belong to the current function; value IDs refer only to definitions already visited in the
//! current block. Arena lookups assume in-range IDs.
//!
//! Type-category tests generally inspect the outer semantic constructor without peeling aliases.
//! `require_exact` compares semantic IDs, whereas structural equality uses the type-table relation.
//! Assignability also consults context-supplied struct conformance. These relations ignore layout
//! annotations; branches needing physical representation facts check layouts separately. No check
//! infers missing semantic types.
//!
//! Checks append `MirValidationError` values at the supplied statement span; they do not render or
//! emit diagnostics. Independent obligations continue where enough facts remain. Early returns skip
//! dependent checks, not prior errors. Repeated operand validation can append duplicate errors.
//! No new errors means only that the checks implemented here passed: dynamic values are not
//! evaluated, some variants have no specialized checks, and several checks establish only a type
//! category.
//!
//! Operation families live in focused submodules: `classify` owns shared type predicates;
//! `collection`, `elementwise`, `sparse_interval`, `text`, `numeric`, `tensor`, and
//! `tensor_contracts` own collection and tensor contracts; `convert`, `reduction`, `conversation`,
//! `atomic`, and `gradient` own their respective runtime intrinsic families.
//!
//! Device launch/shape contracts are separate queries in `crate::abi::contract`, not additional
//! checks invoked by this dispatcher. `validator.rs` collects structural errors and withholds
//! `ValidatedMir` on failure before interpretation or target lowering. No MIR or semantic type rows
//! are rewritten, although type comparisons may populate equality caches. There are no file,
//! process, or runtime effects.

mod atomic;
mod classify;
mod collection;
mod conversation;
mod convert;
mod elementwise;
mod gradient;
mod numeric;
mod reduction;
mod sparse_interval;
mod tensor;
mod tensor_contracts;
mod tensor_topk;
mod text;

#[cfg(test)]
pub(crate) use tensor_contracts::exact_i64_from_float;

use super::{
    DEFERRED_VECTOR_OP_SURVIVED, FunctionScope, GenericTypeBindings, MirValidationError,
    TENSOR_PERMUTE_MISMATCH, UNCONSUMED_PERMUTE_STAGING, Validator,
};
use crate::{
    MirCollectionOp, MirDeviceBlockOp, MirIntrinsic, MirKernelBuiltin, MirPlace, MirRuntimeCall,
    MirTensorPermute, MirType, MirTypeCheckOp, MirVectorOp,
};
use radix_lexer::Span;
use radix_types::{NumericWidth, Primitive, Type};

impl Validator<'_, '_> {
    /// Validate a complete runtime-call statement against the current function and context.
    ///
    /// `scope` must describe the containing function and earlier values in the current block.
    /// `destination == None` normally requires the canonical `vacuum` or `numquam` semantic
    /// IDs, not aliases or other unit-like types. For `Collection(TensorFill)`, only the
    /// missing-destination check is exempted so a destination-less fill statement can retain its
    /// checked tensor result contract. All return, operand, intrinsic, and present-destination
    /// checks still run. A present destination is checked using fresh generic and shape bindings;
    /// they are not retained as semantic metadata or shared with another call. Unlike ordinary
    /// calls in `stmt.rs`, this entry point does not receive an adjacent tensor shape check as
    /// argument-typing evidence.
    ///
    /// Appends errors rather than returning a status. General operand/result checks precede
    /// intrinsic checks, and destination validation still runs if intrinsic checks report errors.
    /// Intrinsic helpers often resolve operands again to learn their types; malformed references
    /// may therefore be reported more than once. Neither MIR nor the function's value map changes.
    pub(crate) fn validate_runtime_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.validate_mir_type(call.return_ty, span);
        for arg in &call.args {
            self.validate_operand(scope, arg, span);
        }
        self.validate_intrinsic(scope, call, span);
        if let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic {
            let operand_types: Option<Vec<_>> = call
                .args
                .iter()
                .map(|arg| self.validate_operand(scope, arg, span))
                .collect();
            match (scope.functions_by_id.get(&launch.body), operand_types) {
                (Some(body), Some(mut types)) => {
                    // Both canonical integer and explicitly sized i64 have the same lane width.
                    let signed_lane = |ty: MirType| {
                        matches!(
                            self.type_kind(ty),
                            Type::Primitive(Primitive::Int | Primitive::Signed)
                                | Type::SizedNumeric(Primitive::Int, NumericWidth::I64)
                        )
                    };
                    let lane = body.params.first().map(|param| param.ty);
                    let lanes_valid = lane.is_some_and(signed_lane)
                        && types.first().is_some_and(|ty| signed_lane(*ty));
                    if let Some(lane_ty) = lane.filter(|_| lanes_valid) {
                        types[0] = lane_ty;
                    }
                    if !lanes_valid
                        || !launch.accepts_call_signature(
                            body,
                            &call.args,
                            &types,
                            call.return_ty,
                            destination.is_some(),
                            lane.unwrap_or_else(|| self.primitive(Primitive::Int)),
                            self.primitive(Primitive::Void),
                        )
                    {
                        self.error(span, "invalid host lane launch signature");
                    }
                }
                (None, _) => self.error(span, "host lane launch body does not exist"),
                _ => {}
            }
        }
        // Destination errors are independent of a bad intrinsic payload. Keep checking them,
        // but isolate generic bindings so one call cannot constrain an unrelated later call.
        // TensorFill's destination-less form is a checked in-place statement; suppress only
        // the shared missing-result diagnostic. Its return type and operands were already
        // validated above, and a present destination must still satisfy the normal place/type
        // contract.
        let expected_destination_ty = if destination.is_none()
            && matches!(
                &call.intrinsic,
                MirIntrinsic::Collection(MirCollectionOp::TensorFill)
            ) {
            None
        } else {
            Some(call.return_ty)
        };
        let mut generic_bindings = GenericTypeBindings::default();
        self.validate_optional_destination(
            scope,
            destination,
            expected_destination_ty,
            span,
            &mut generic_bindings,
        );
    }

    /// Apply the checks specific to `call.intrinsic`, accumulating errors at `span`.
    ///
    /// Use `validate_runtime_call` for a complete statement: this dispatcher does not replace
    /// its general operand/result validation or check the statement destination. It delegates
    /// collection, atomic, conversation, gradient, conversion, reduction, and scan rules, and
    /// rejects deferred vector operations that should have been expanded before validation.
    /// Provider calls and conversation opener markers have no specialized checks here;
    /// acceptance is not a complete runtime signature proof.
    pub(crate) fn validate_intrinsic(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        match &call.intrinsic {
            MirIntrinsic::HostLaneLaunch(_) => {} // Validated with destination above.
            MirIntrinsic::Assert => self.validate_assert_call(scope, call, span),
            MirIntrinsic::FormatString { .. } => self.validate_format_string_call(call, span),
            MirIntrinsic::FormatValue { .. } => self.validate_format_value_call(call, span),
            MirIntrinsic::Convert(conversion) => {
                self.validate_convert_call(scope, conversion, call, span);
            }
            MirIntrinsic::Collection(op) => self.validate_collection_call(scope, *op, call, span),
            MirIntrinsic::ScaledContraction(contract) => {
                let expected = contract.argument_types();
                self.require_arg_count(
                    call.args.len(),
                    expected.clone().count(),
                    span,
                    "scaled contraction",
                );
                for (arg, ty) in call.args.iter().zip(expected) {
                    if let Some(actual) = self.validate_operand(scope, arg, span)
                        && actual.semantic_id() != ty
                    {
                        self.error(
                            span,
                            "scaled contraction operand does not match its validated type",
                        );
                    }
                }
            }
            MirIntrinsic::RoutedContraction(contract) => {
                if call.return_ty.semantic_id() != contract.result {
                    self.error(
                        span,
                        "routed contraction result does not match its validated type",
                    );
                }
                let expected = contract.argument_types();
                self.require_arg_count(
                    call.args.len(),
                    expected.clone().count(),
                    span,
                    "routed contraction",
                );
                for (arg, ty) in call.args.iter().zip(expected) {
                    if let Some(actual) = self.validate_operand(scope, arg, span)
                        && actual.semantic_id() != ty
                    {
                        self.error(
                            span,
                            "routed contraction operand does not match its validated type",
                        );
                    }
                }
            }
            MirIntrinsic::TextBytesView => self.validate_text_bytes_view(scope, call, span),
            MirIntrinsic::CharClassification(_) => {
                self.validate_char_classification_call(scope, call, span);
            }
            MirIntrinsic::Atomic(op) => self.validate_atomic_call(scope, *op, call, span),
            MirIntrinsic::Panic | MirIntrinsic::Abort => self.validate_panic_call(call, span),
            MirIntrinsic::Complex(op) => self.validate_complex_call(scope, *op, call, span),
            MirIntrinsic::WordBit(op) => self.validate_word_bit_call(scope, *op, call, span),
            // These variants receive only the enclosing call's general validation. Do not
            // mistake this empty branch for a checked provider/opener-specific signature.
            MirIntrinsic::Provider(_)
            | MirIntrinsic::ChannelOpen
            | MirIntrinsic::ChannelSetOpener => {}
            MirIntrinsic::EligibilityScope(_) => self.validate_eligibility_scope_call(call, span),
            MirIntrinsic::DeviceBlock(op) => {
                self.validate_device_block_call(scope, *op, call, span)
            }
            MirIntrinsic::Channel(op) => self.validate_sermo_call(scope, op, call, span),
            MirIntrinsic::Suspend => self.validate_cede_call(scope, call, span),
            MirIntrinsic::GpuBuiltin(builtin) => {
                self.validate_gpu_builtin_call(*builtin, call, span);
            }
            MirIntrinsic::CursorStream(_) => self.validate_cursor_stream_call(call, span),
            MirIntrinsic::ReadAll => {
                self.validate_read_text_option_call(
                    call,
                    span,
                    "read_all runtime call",
                    "read_all runtime call does not return textus option",
                );
            }
            MirIntrinsic::Gradient(op) => self.validate_gradient_call(scope, *op, call, span),
            MirIntrinsic::TypeCheck(op) => self.validate_type_check_call(op, call, span),
            MirIntrinsic::TensorShapeCheck(check) => {
                self.validate_tensor_shape_check(check, call, span);
            }
            MirIntrinsic::TensorShapeSize(expression) => {
                self.validate_tensor_shape_size(expression, call, span);
            }
            MirIntrinsic::TensorEdgePolicy(policy) => {
                self.validate_tensor_limes_call(scope, policy, call, span);
            }
            MirIntrinsic::ThreadReduce(op) => {
                self.validate_filum_reduce_call(scope, op, call, span)
            }
            MirIntrinsic::Scan(op) => self.validate_scan_call(scope, op, call, span),
            MirIntrinsic::Duplicate => self.validate_duplicate_call(scope, call, span),
            MirIntrinsic::Pow => self.validate_pow_call(scope, call, span),
            MirIntrinsic::TensorLift(op) => self.validate_tensor_lift_call(scope, *op, call, span),
            MirIntrinsic::VectorOp(op) => self.validate_vector_op_call(scope, op, call, span),
            MirIntrinsic::TensorPermute(payload) => {
                self.validate_tensor_permute_survivor(scope, payload, call, span);
            }
            MirIntrinsic::ShapedCompare(compare) => {
                self.validate_shaped_compare_call(scope, *compare, call, span);
            }
        }
    }

    fn validate_assert_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        if !(1..=2).contains(&call.args.len()) {
            self.error(span, "assert runtime call expects 1 or 2 MIR arguments");
        }
        if let Some(cond_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        {
            self.require_exact(
                cond_ty,
                self.primitive(Primitive::Bool),
                span,
                "assert runtime condition is not bivalens",
            );
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "assert runtime call does not return vacuum",
        );
    }

    fn validate_format_string_call(&mut self, call: &MirRuntimeCall, span: Span) {
        let expected = self.primitive(Primitive::String);
        if call.return_ty.semantic_id() != expected.semantic_id() {
            // Unlike the fallback message-derived identities, this intrinsic contract
            // keeps a fixed issue so callers can distinguish a bad format result from
            // wording changes.
            self.errors.push(MirValidationError::with_issue(
                span,
                "mir_validation_format_string_runtime_call_does_not_return_textus",
                "format_string runtime call does not return textus",
            ));
        }
    }

    fn validate_format_value_call(&mut self, call: &MirRuntimeCall, span: Span) {
        if call.args.len() != 1 {
            self.error(span, "format_value runtime call takes one argument");
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::String),
            span,
            "format_value runtime call does not return textus",
        );
    }

    fn validate_char_classification_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 1, span, "character classification");
        if let [receiver] = call.args.as_slice()
            && let Some(receiver_ty) = self.validate_operand(scope, receiver, span)
            && !matches!(
                self.type_kind(receiver_ty),
                Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
                    if matches!(
                        self.context.types.get_index(*capacity),
                        radix_types::IndexExpr::Literal(1)
                    )
            )
        {
            self.error(
                span,
                "character classification receiver is not string[1] or ascii[1]",
            );
        }
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "character classification result is not bivalens",
        );
    }

    fn validate_word_bit_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: radix_types::WordBitOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), op.arg_count(), span, op.name());
        for arg in &call.args {
            self.validate_operand(scope, arg, span);
        }
    }

    fn validate_panic_call(&mut self, call: &MirRuntimeCall, span: Span) {
        self.require_arg_count(call.args.len(), 1, span, "panic runtime call");
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Never),
            span,
            "panic runtime call does not return numquam",
        );
    }

    fn validate_eligibility_scope_call(&mut self, call: &MirRuntimeCall, span: Span) {
        self.require_arg_count(call.args.len(), 0, span, "eligibility scope marker");
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Void),
            span,
            "eligibility scope marker must return unit",
        );
    }

    fn validate_device_block_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: MirDeviceBlockOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        let expected = usize::from(matches!(op, MirDeviceBlockOp::Enter { .. }));
        self.require_arg_count(call.args.len(), expected, span, "device block marker");
        if let MirDeviceBlockOp::Enter { handler, .. } = op
            && scope.function.block_by_id(handler).is_none()
        {
            self.error(span, "device block marker handler block is missing");
        }
    }

    fn validate_cede_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 1, span, "cede runtime call");
        let Some(arg_ty) = call
            .args
            .first()
            .and_then(|arg| self.validate_operand(scope, arg, span))
        else {
            return;
        };
        // A generator yields the argument itself; only the non-generator form
        // unwraps a promise before comparing it with the call's result type.
        let awaited = if scope.function.is_generator {
            arg_ty
        } else if let Type::Promise(inner) = self.type_kind(arg_ty) {
            MirType::semantic(*inner)
        } else {
            self.error(span, "cede argument is not promissum");
            return;
        };
        self.require_assignable(awaited, call.return_ty, span, "cede return type mismatch");
    }

    fn validate_gpu_builtin_call(
        &mut self,
        builtin: MirKernelBuiltin,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        self.require_arg_count(call.args.len(), 0, span, "GPU builtin call");
        if builtin.returns_vector() {
            if !self.is_u32_vector3(call.return_ty) {
                self.error(
                    span,
                    "GPU vector builtin call does not return vector<u32, size 3>",
                );
            }
        } else if !self.is_u32_scalar(call.return_ty) {
            self.error(span, "GPU builtin call does not return u32");
        }
    }

    fn validate_cursor_stream_call(&mut self, call: &MirRuntimeCall, span: Span) {
        if !matches!(
            self.type_kind(call.return_ty),
            Type::Array(_) | Type::Cursor(_) | Type::AsyncCursor(_, _)
        ) {
            self.error(
                span,
                "cursor_stream runtime call does not return an array or async cursor type",
            );
        }
    }

    fn validate_read_text_option_call(
        &mut self,
        call: &MirRuntimeCall,
        span: Span,
        arity_label: &'static str,
        return_message: &'static str,
    ) {
        self.require_arg_count(call.args.len(), 0, span, arity_label);
        match self.type_kind(call.return_ty) {
            Type::Option(inner) => self.require_exact(
                MirType::semantic(*inner),
                self.primitive(Primitive::String),
                span,
                return_message,
            ),
            _ => self.error(span, return_message),
        }
    }

    fn validate_type_check_call(&mut self, op: &MirTypeCheckOp, call: &MirRuntimeCall, span: Span) {
        self.require_arg_count(call.args.len(), 1, span, "type_check runtime call");
        self.validate_mir_type(op.ty, span);
        self.require_exact(
            call.return_ty,
            self.primitive(Primitive::Bool),
            span,
            "type_check runtime call does not return bivalens",
        );
    }

    fn validate_duplicate_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // This branch checks only duplicate's arity and source reference. It does not
        // compare the source type with the declared return type.
        self.require_arg_count(call.args.len(), 1, span, "duplicate runtime call");
        if let Some(arg) = call.args.first() {
            self.validate_operand(scope, arg, span);
        }
    }

    fn validate_vector_op_call(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        op: &MirVectorOp,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Shader integer dots have a KIR lowering; all other deferred vector methods
        // must not reach executable MIR. Check arity and operand references in either case.
        self.require_arg_count(call.args.len(), op.arity(), span, "vector op runtime call");
        let operand_types: Vec<_> = call
            .args
            .iter()
            .map(|arg| self.validate_operand(scope, arg, span))
            .collect();
        if let MirVectorOp::IntDot { a_signed, b_signed } = op
            && scope.function.shader_stage.is_some()
        {
            for (ty, signed) in operand_types.iter().zip([a_signed, b_signed]) {
                if let Some(ty) = ty {
                    let types = &self.context.types;
                    let mut kind = types.get(ty.semantic_id());
                    while let Type::Alias(_, inner) = kind {
                        kind = types.get(*inner);
                    }
                    let valid = if let Type::Vector(element, width) = kind {
                        let mut element = types.get(*element);
                        while let Type::Alias(_, inner) = element {
                            element = types.get(*inner);
                        }
                        let expected = if *signed {
                            NumericWidth::I8
                        } else {
                            NumericWidth::U8
                        };
                        crate::vector_width::literal_vector_width(*width, types) == Some(4)
                            && matches!(element, Type::SizedNumeric(Primitive::Int, actual) if *actual == expected)
                    } else {
                        false
                    };
                    if !valid {
                        self.error(span, "dot4 operand is not a four-lane byte vector of the expected signedness");
                    }
                }
            }
            let mut result = self.type_kind(call.return_ty);
            while let Type::Alias(_, inner) = result {
                result = self.context.types.get(*inner);
            }
            if !matches!(
                result,
                Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
            ) {
                self.error(span, "dot4 result is not i32");
            }
            return;
        }
        if op.returns_vector() && !matches!(self.type_kind(call.return_ty), Type::Vector(..)) {
            self.error(span, "vector op runtime call does not return a vector");
        }
        self.errors.push(MirValidationError::with_issue(
            span,
            DEFERRED_VECTOR_OP_SURVIVED,
            "deferred vector op survives instantiation",
        ));
    }

    fn validate_tensor_permute_survivor(
        &mut self,
        scope: &FunctionScope<'_, '_>,
        payload: &MirTensorPermute,
        call: &MirRuntimeCall,
        span: Span,
    ) {
        // Static, well-typed views have a KIR materialization path. Dynamic views still
        // retain the staging refusal, and malformed calls must not bypass their diagnostics.
        self.require_arg_count(call.args.len(), 1, span, "tensor permute runtime call");
        let mut source = None;
        for (index, arg) in call.args.iter().enumerate() {
            let ty = self.validate_operand(scope, arg, span);
            if index == 0 {
                source = ty.map(|ty| self.permute_source(scope, arg, ty));
            }
        }
        let conforms = source.is_some_and(|(source_ty, leading_index)| {
            self.validate_tensor_permute_contract(payload, source_ty, leading_index, call, span)
        });
        if conforms && call.args.len() == 1 {
            return;
        }
        self.errors.push(MirValidationError::with_issue(
            span,
            UNCONSUMED_PERMUTE_STAGING,
            "unconsumed tensor permute staging survives instantiation",
        ));
    }

    /// In a permutation receiver only, a single literal index into a tensor
    /// projects its leading axis. Other indexed reads keep their scalar typing.
    fn permute_source(
        &self,
        scope: &FunctionScope<'_, '_>,
        operand: &crate::MirOperand,
        ty: MirType,
    ) -> (MirType, Option<u64>) {
        use crate::{MirConstant, MirOperand, MirPlaceBase};
        if let MirOperand::Place(place) = operand
            && let [projection] = place.projections.as_slice()
            && let Some(index) = projection.index_operand()
        {
            let base_ty = match place.base {
                MirPlaceBase::Local(local) => scope.locals.get(&local),
                MirPlaceBase::Temp(temp) => scope.temps.get(&temp),
            };
            let index = match index {
                MirOperand::Constant(MirConstant::Int(index)) => u64::try_from(*index).ok(),
                MirOperand::Constant(MirConstant::UInt(index)) => Some(*index),
                _ => None,
            };
            if let (Some(&base_ty), Some(index)) = (base_ty, index)
                && matches!(self.type_kind(base_ty), Type::Tensor(..))
            {
                return (base_ty, Some(index));
            }
        }
        (ty, None)
    }

    /// Check the permute receiver/result contract: both tensors, equal element types, and,
    /// when both shapes are literal, result dims equal to the mapped receiver dims. Returns
    /// whether the contract holds with static dims; a dynamic or non-tensor shape reports
    /// nothing here for its extents and stays with the caller's survivor refusal.
    fn validate_tensor_permute_contract(
        &mut self,
        payload: &MirTensorPermute,
        source_ty: MirType,
        leading_index: Option<u64>,
        call: &MirRuntimeCall,
        span: Span,
    ) -> bool {
        self.require_tensor_type(source_ty, span, "tensor permute receiver is not tensor");
        self.require_tensor_type(call.return_ty, span, "tensor permute result is not tensor");
        let (Some(source_element), Some(result_element)) = (
            self.tensor_or_matrix_element_type(source_ty),
            self.tensor_or_matrix_element_type(call.return_ty),
        ) else {
            return false;
        };
        let dims = |ty: MirType| crate::tensor_type::tensor_dims(ty, self.context).ok();
        let (Some(source_dims), Some(result_dims)) = (dims(source_ty), dims(call.return_ty)) else {
            return false;
        };
        let elements_match = source_element == result_element;
        if !elements_match {
            self.errors.push(MirValidationError::with_issue(
                span,
                TENSOR_PERMUTE_MISMATCH,
                "tensor permute result shape or element does not match the mapped source",
            ));
        }
        if !source_dims
            .iter()
            .chain(&result_dims)
            .all(|dim| matches!(dim, crate::tensor_type::Dim::Literal(_)))
        {
            // A dynamic shape carries no comparable extents; the survivor refusal owns it.
            return false;
        }
        let source_dims = if let Some(index) = leading_index {
            match source_dims.as_slice() {
                [crate::tensor_type::Dim::Literal(extent), trailing @ ..] if index < *extent => {
                    trailing
                }
                _ => {
                    self.errors.push(MirValidationError::with_issue(
                        span,
                        TENSOR_PERMUTE_MISMATCH,
                        "a permute with an invalid leading index",
                    ));
                    return false;
                }
            }
        } else {
            &source_dims
        };
        let axes = payload.as_slice();
        let dims_match = source_dims.len() == axes.len()
            && result_dims.len() == axes.len()
            && axes
                .iter()
                .enumerate()
                .all(|(index, &axis)| result_dims[index] == source_dims[axis as usize]);
        if !dims_match {
            self.errors.push(MirValidationError::with_issue(
                span,
                TENSOR_PERMUTE_MISMATCH,
                "tensor permute result shape or element does not match the mapped source",
            ));
        }
        elements_match && dims_match
    }
}
