//! Runtime intrinsics, aggregate construction, and read projections for the MIR interpreter.
//! `lib.rs` owns frames, CFG stepping, result writes, and recovery. Specialized paths live in
//! `conversio.rs`, `tensor_lift.rs`, `cursor.rs`, and `sermo.rs`. Coordinate reads shared with fast
//! execution live in `runtime_fast_tensor_read.rs`. Public APIs in `lib.rs` require validated MIR;
//! analysis, lowering, and validation belong upstream.
//!
//! This file keeps the runtime-call and collection dispatchers and the free value helpers;
//! children in `runtime/` extend `Runner` by concern: `conversation`, `gradient`, `construct`,
//! `checks`, `tensor_ops`, `interval`, `tensor_read`, `elementwise`, `tensor_math`,
//! `tensor_layers`, `collection`, `text`, `numeric`, and `projection`.
//!
//! Operands use the active frame plus matching type table, interner, and validation context.
//! Value IDs belong to the frame/block; type, symbol, definition, and closure IDs to those tables.
//! Declared types select optional reads, display widths, and element stores. `Nil` means absence;
//! `Unit` means an effect-only result. Returning a value does not prove every store policy ran.
//!
//! Cells and tensor views preserve aliases unless copied. Logical ordinals are row-major, not
//! physical strided offsets. Constructors check stride representability; callers supply consistent
//! backing lengths. Empty backing is also used as a tensor sentinel.
//!
//! Local failures carry `RunnerError` and the supplied span; host/callback errors propagate.
//! Malformed arity/carriers/layouts generally produce internal errors; unsupported operations fail
//! closed. The statement executor routes selected shape/conversion failures. Effects do not roll
//! back. Assert and panic call `Host::abort`, while an asserted nil unwrap emits the contract's
//! `error: unwrap of none` line and exits with the program-logic class; numeric kernels also
//! retain direct-index assumptions and debug assertions.
//!
//! Operations allocate or mutate values. The Host/router handles diagnostics, input, providers,
//! and conversations, and may access files, networks, or processes. Tensor reads may download data
//! or reenter MIR for custom edges; layout snapshots do not freeze shared backing. No compiler or
//! file emitter runs here. See `host.rs` for capabilities, `value.rs`/`dense.rs` for storage,
//! and `radix-runtime-contract` for shared traps.

// These paths cast host sizes to Int and mixed numeric carriers to f64. Some casts can
// wrap/truncate sizes or lose integer precision; checked shape/index paths reject overflow.
#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "semantic numeric conversions between host value kinds in the MIR runtime evaluator"
)]

#[path = "runtime_fast_tensor_read.rs"]
mod fast_tensor_read;
#[path = "runtime_panic.rs"]
mod panic;

mod checks;
mod collection;
mod construct;
mod conversation;
mod elementwise;
mod gradient;
mod interval;
mod numeric;
mod projection;
mod tensor_layers;
mod tensor_math;
mod tensor_ops;
mod tensor_read;
mod text;

use super::cursor::GeneratorCursor;
use super::dense::{DenseKind, DenseStorage, dense_kind_of_type, packed_int_of_type};
use super::sermo::SermoView;
use super::tensor_edge::{
    BuiltinEdgePolicy, CustomEdgePolicyId, RunnerCustomEdgePolicy, TensorEdgeResolution,
    custom_edge_error, resolve_custom_value,
};
use super::value::{
    GradientStorage, LedgerValue, MatrixValue, TensorEdgeOp, TensorInverseMap, TensorValue, Value,
    as_text_str, coordinate_fits, format_template_shaped, inverse_view_coordinate, round_float,
    uint_width_checked_add, values_equal, width_checked_add, window_bounds,
};
use super::{
    CallOutcome, RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH, RUNNER_LISTA_LENGTH_MISMATCH, Runner,
    RunnerError, gelu_f64, host::provider_identity, write_slot,
};
use handroll::FxHashMap;
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId,
    MirBuiltinEdgePolicy, MirCallee, MirCollectionOp, MirConstant, MirConversion,
    MirConversionFlavor, MirEdgePolicy, MirFunctionId, MirGradientOp, MirIntrinsic, MirLiftOp,
    MirOperand, MirOptionChainLink, MirOptionOp, MirOptionUnwrapMode, MirPlaceBase, MirProjection,
    MirProvider, MirProviderKind, MirRuntimeCall, MirSermoOp, MirShapeCheck, MirShapeExpr, MirType,
    MirTypeCheckOp, MirValueId,
};
pub(super) use radix_mir_values::float_sum::{FloatSum, sum_float_values};
use radix_mir_values::tensor_build::{recoverable_shape_expression_value, tensor_value_kind};
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_CREA_INVALID_SHAPE, ERR_ELEMENT_COUNT_OVERFLOW,
    ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT, ERR_MATMUL_ARGUMENT_RANK,
    ERR_MATMUL_INNER_DIMENSION, ERR_MATMUL_RECEIVER_RANK, ERR_PONDE_INVALID_INDEX,
    tensor_dim_non_negative, tensor_flat_offset, tensor_shape_element_count,
};
use radix_runtime_contract::trap::Trap;
use radix_runtime_contract::trap::text::{
    ASSERTION_FAILED, BOUNDED_COLLECTION_PUSH_AT_CAPACITY, INTERVAL_STEP, NUMERUS_OVERFLOW,
    RANGE_STEP, UNWRAP_OF_NIHIL, list_window_outside, text_window_outside, window_inside,
};
use radix_types::{
    IndexExpr, IndexId, MirBinaryMathFunction, MirMathFunction, NumericWidth, Primitive, Type,
    TypeId, TypeTable,
};
use std::cell::RefCell;
use std::rc::Rc;

/// Normalize a row with max-subtracted exponentials. Nonfinite inputs may yield NaN;
/// empty rows return empty vectors.
fn row_softmax(
    values: &[Value],
    base: usize,
    last_dim: usize,
    span: Span,
) -> Result<Vec<f64>, RunnerError> {
    let value_at = |index| {
        values
            .get(index)
            .ok_or_else(|| RunnerError::internal(span, "tensor softmax index out of bounds"))
    };

    // Max subtraction reduces finite-input overflow; nonfinite inputs still follow IEEE behavior.
    let mut max_val = f64::NEG_INFINITY;
    for i in 0..last_dim {
        let value = value_at(base + i)?;
        max_val = max_val.max(numeric_as_f64(value, span)?);
    }
    let mut exps = Vec::with_capacity(last_dim);
    let mut exp_sum = 0.0_f64;
    for i in 0..last_dim {
        let value = value_at(base + i)?;
        let exp_val = (numeric_as_f64(value, span)? - max_val).exp();
        exps.push(exp_val);
        exp_sum += exp_val;
    }
    Ok(exps.into_iter().map(|exp_val| exp_val / exp_sum).collect())
}

/// Look up a stable fault code from `Family.Variant`; `None` preserves unregistered names as plain
/// display.
fn fault_code_for_display_name(name: &str) -> Option<&'static str> {
    let (family, variant) = name.split_once('.')?;
    radix_runtime_contract::fault_codes::fault_code(family, variant)
}

impl<H: super::Host + ?Sized> Runner<'_, H> {
    // RUNTIME CALL DISPATCH

    /// Evaluate an intrinsic using the active frame and `call.return_ty`. Results include `Unit`
    /// for effects and `Nil` for absence/EOF. The statement executor in `lib.rs` owns result writes
    /// and recovery; it intercepts conversions, eligibility/device scopes, storage release, and
    /// dropped-result fills before this dispatcher.
    ///
    /// # Errors
    ///
    /// Propagates operand, host, conversion, and runtime failures. Bad arity/carriers are internal
    /// errors; unimplemented intrinsics are unsupported. Effects are not rolled back.
    ///
    /// # Panics
    ///
    /// Assert/panic paths call `Host::abort`, and an asserted nil unwrap exits through `Host::exit`
    /// after the contract line: `BufferHost` panics, `StdioHost` exits. Tensor helpers retain
    /// direct-index assumptions and debug assertions noted below.
    pub(crate) fn eval_runtime_call(
        &mut self,
        call: &MirRuntimeCall,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match &call.intrinsic {
            MirIntrinsic::Diagnostic(kind) => {
                let [arg] = call.args.as_slice() else {
                    return Err(RunnerError::internal(span, "diagnostic runtime arity"));
                };
                let value = self.eval_operand(arg, span)?;
                let value = self.prepare_tensor_escape(value, span)?;
                // Display uses the declared width, not the f64 carrier width.
                let float_width = self.operand_float_width(arg);
                let tuple = self.operand_tuple_parts(arg);
                let order = self
                    .field_order()
                    .with_dynamic(self.operand_is_dynamic(arg))
                    .with_char_text(self.operand_holds_littera(arg))
                    .with_tuple(tuple.as_ref())
                    .with_bits(self.operand_bits_width(arg))
                    .with_interval(self.operand_holds_interval(arg));
                let text = value.display_typed(self.interner, order, span, float_width)?;
                // Host output is a delivery point: a fault an earlier launch recorded surfaces
                // before any later output, however late the launch's results are read back.
                self.flush_dispatcher()?;
                self.host.scribe(*kind, &text)?;
                Ok(Value::Unit)
            }
            MirIntrinsic::FormatString { template } => {
                // Decode template escapes like string constants so their literal text agrees.
                let template_text = self.interned_textus(*template);
                let args = call
                    .args
                    .iter()
                    .map(|arg| self.eval_operand(arg, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let args = args
                    .into_iter()
                    .map(|value| self.prepare_tensor_escape(value, span))
                    .collect::<Result<Vec<_>, _>>()?;
                // Interpolation uses the same declared-width display as diagnostics.
                let widths: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_float_width(arg))
                    .collect();
                let char_text: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_holds_littera(arg))
                    .collect();
                let tuples: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_tuple_parts(arg))
                    .collect();
                let bits: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_bits_width(arg))
                    .collect();
                let intervals: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_holds_interval(arg))
                    .collect();
                // A hole shows its argument exactly as `print` does, `valor` data included.
                let dynamic: Vec<_> = call
                    .args
                    .iter()
                    .map(|arg| self.operand_is_dynamic(arg))
                    .collect();
                Ok(Value::Str(
                    format_template_shaped(
                        &template_text,
                        &args,
                        &widths,
                        &char_text,
                        &tuples,
                        &bits,
                        &intervals,
                        &dynamic,
                        self.interner,
                        self.field_order(),
                        span,
                    )?
                    .into(),
                ))
            }
            MirIntrinsic::FormatValue { spec } => {
                let [arg] = call.args.as_slice() else {
                    return Err(RunnerError::internal(span, "format_value runtime arity"));
                };
                let value = self.eval_operand(arg, span)?;
                let value = self.prepare_tensor_escape(value, span)?;
                let float_width = self.operand_float_width(arg);
                let spec = self.interner.resolve(*spec);
                format_value(&value, spec, float_width, span).map(|text| Value::Str(text.into()))
            }
            MirIntrinsic::Convert(conversion) => self.eval_convert(conversion, &call.args, span),
            MirIntrinsic::Collection(op) => {
                self.eval_collection(*op, &call.args, call.return_ty, span)
            }
            MirIntrinsic::CharClassification(predicate) => {
                let [operand] = call.args.as_slice() else {
                    return Err(RunnerError::internal(
                        span,
                        "character classification arity",
                    ));
                };
                let character = match self.eval_operand(operand, span)? {
                    Value::Char(ch) => ch,
                    Value::Ascii(byte) => char::from(byte),
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "character classification value",
                        ));
                    }
                };
                let result = match predicate {
                    radix_types::CharClassification::Digit => {
                        radix_mir_values::regex_program::char_is_decimal_digit(character)
                            .map_err(|error| RunnerError::internal(span, error))?
                    }
                    radix_types::CharClassification::Letter => {
                        radix_mir_values::regex_program::char_is_letter(character)
                    }
                    radix_types::CharClassification::Space => {
                        radix_mir_values::regex_program::char_is_space(character)
                    }
                    radix_types::CharClassification::Upper => {
                        radix_mir_values::regex_program::char_is_upper(character)
                    }
                    radix_types::CharClassification::Lower => {
                        radix_mir_values::regex_program::char_is_lower(character)
                    }
                    radix_types::CharClassification::Control => {
                        radix_mir_values::regex_program::char_is_control(character)
                    }
                    radix_types::CharClassification::Ascii => {
                        radix_mir_values::regex_program::char_is_ascii(character)
                    }
                };
                Ok(Value::Bool(result))
            }
            MirIntrinsic::Atomic(op) => Err(RunnerError::not_yet(
                span,
                &format!("intrinsic Atomic({})", op.spelling()),
            )),
            MirIntrinsic::Complex(op) => self.eval_complex(*op, &call.args, call.return_ty, span),
            MirIntrinsic::ScaledContraction(_) => {
                Err(RunnerError::not_yet(span, "intrinsic ScaledContraction"))
            }
            MirIntrinsic::ShapedCompare(compare) => Err(RunnerError::not_yet(
                span,
                &format!("intrinsic ShapedCompare({})", compare.op.name()),
            )),
            MirIntrinsic::Assert => self.eval_assert(&call.args, span),
            MirIntrinsic::Panic | MirIntrinsic::Abort => {
                // The message is observable output: a pending device fault comes first.
                self.flush_dispatcher()?;
                self.eval_panic(&call.args, span)
            }
            MirIntrinsic::ReadLine => {
                if !call.args.is_empty() {
                    return Err(RunnerError::internal(span, "read_line runtime arity"));
                }
                // Reading input is a host effect: deliver pending device faults first.
                self.flush_dispatcher()?;
                match self.host.read_line()? {
                    Some(line) => Ok(Value::Str(line.into())),
                    None => Ok(Value::Nil),
                }
            }
            MirIntrinsic::ReadAll => {
                if !call.args.is_empty() {
                    return Err(RunnerError::internal(span, "read_all runtime arity"));
                }
                self.flush_dispatcher()?;
                match self.host.read_all()? {
                    Some(text) => Ok(Value::Str(text.into())),
                    None => Ok(Value::Nil),
                }
            }
            MirIntrinsic::Provider(provider) => self.eval_provider(provider, span),
            MirIntrinsic::ChannelOpen => self.eval_sermo_open(&call.args, span),
            MirIntrinsic::ChannelSetOpener => self.eval_sermo_set_opener(&call.args, span),
            MirIntrinsic::Channel(op) => self.eval_sermo_op(op, &call.args, call.return_ty, span),
            MirIntrinsic::Suspend => self.eval_cede(&call.args, span),
            MirIntrinsic::CursorStream(stream) => self.eval_cursor_stream(stream, &call.args, span),
            MirIntrinsic::Gradient(op) => self.eval_gradient(*op, &call.args, span),
            MirIntrinsic::TypeCheck(op) => self.eval_type_check(op, &call.args, span),
            MirIntrinsic::TensorShapeCheck(check) => {
                self.eval_tensor_shape_check(check, &call.args, span)
            }
            MirIntrinsic::TensorShapeSize(expression) => {
                self.eval_tensor_shape_size(expression, &call.args, call.return_ty, span)
            }
            MirIntrinsic::TensorEdgePolicy(policy) => self.tensor_limes(policy, &call.args, span),
            MirIntrinsic::TensorLift(op) => {
                self.eval_tensor_lift(*op, &call.args, call.return_ty, span)
            }
            MirIntrinsic::Pow => self.eval_float_pow(&call.args, span),
            MirIntrinsic::Scan(op) if op.ordered => {
                Err(RunnerError::not_yet(span, "ordered thread scan"))
            }
            MirIntrinsic::ThreadReduce(op) if op.ordered => {
                Err(RunnerError::not_yet(span, "ordered thread reduction"))
            }
            MirIntrinsic::Scan(op) => self.eval_scan(op, &call.args, span),
            MirIntrinsic::HostLaneLaunch(launch) => self.eval_host_lane_launch(launch, call, span),
            MirIntrinsic::ThreadReduce(op)
                if matches!(
                    op.form,
                    radix_mir::MirFilumForm::Grid | radix_mir::MirFilumForm::Nested
                ) =>
            {
                self.eval_filum_grid_reduce(op, &call.args, call.return_ty, span)
            }
            MirIntrinsic::Duplicate => {
                let [source] = call.args.as_slice() else {
                    return Err(RunnerError::internal(span, "duplicate runtime arity"));
                };
                let source = self.eval_operand(source, span)?;
                Ok(self.prepare_tensor_escape(source, span)?.deep_copy())
            }
            other => Err(RunnerError::not_yet(span, &format!("intrinsic {other:?}"))),
        }
    }

    /// Stage a generator yield and return `Unit`; the loop parks the frame after this statement.
    /// Outside generators, return the operand unchanged.
    ///
    /// # Errors
    ///
    /// Rejects non-unary calls and propagates operand errors.
    pub(crate) fn eval_cede(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [arg] = args else {
            return Err(RunnerError::internal(span, "cede runtime arity"));
        };
        let value = self.eval_operand(arg, span)?;
        let is_generator = self.frames.last().is_some_and(|frame| frame.is_generator);
        if is_generator {
            self.yielded = Some(value);
            Ok(Value::Unit)
        } else {
            Ok(value)
        }
    }

    /// Create a generator parked at block zero. Stepped calls return a lazy cursor; unstepped calls
    /// collect yields into an array, discarding normal and alternate-return payloads. Kernel policy
    /// applies first; dispatched kernels bypass cursors.
    ///
    /// # Errors
    ///
    /// Propagates lookup, policy, operand, frame-write, or cursor errors; rejects wrong argument
    /// counts.
    pub(crate) fn eval_cursor_stream(
        &mut self,
        stream: &radix_mir::MirCursorStream,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let func_id = self.resolve_definition(stream.callee, span)?;
        self.refuse_kernel_execution(func_id, span)?;
        let param_locals = self
            .function_by_id(func_id, span)?
            .params
            .iter()
            .map(|param| param.local)
            .collect::<Vec<_>>();
        let arg_values = args
            .iter()
            .map(|arg| self.eval_operand(arg, span))
            .collect::<Result<Vec<_>, _>>()?;
        let dispatched = self.dispatches_kernel(func_id, &arg_values, span)?;
        if param_locals.len() != arg_values.len() {
            return Err(RunnerError::internal(
                span,
                "cursor stream argument count mismatch",
            ));
        }
        if dispatched {
            if let Some(CallOutcome::Err(error)) =
                self.run_kernel_prelaunch(func_id, &arg_values, span)?
            {
                // A cursor stream has no try channel: like the CLIF non-try
                // prelaunch trap, a text payload is the trap text and any other
                // payload keeps the generic rejection.
                let message = match error {
                    Value::Str(text) => text.to_string(),
                    Value::Ascii(byte) => char::from(byte).to_string(),
                    Value::Char(character) => character.to_string(),
                    _ => "kernel prelaunch rejected call".to_owned(),
                };
                return Err(RunnerError {
                    message,
                    issue: "runner_kernel_prelaunch_rejected".to_owned(),
                    span,
                    code: "runner_trap",
                    args: Vec::new(),
                });
            }
            let mut arg_values = arg_values;
            return self.dispatch_kernel_call(func_id, &mut arg_values, span);
        }

        let mut frame = self.new_frame(func_id, MirBlockId(0));
        frame.is_generator = true;
        frame.eligibility = crate::eligibility::EligibilityPermission::default();
        for (local, arg) in param_locals.into_iter().zip(arg_values) {
            write_slot(&mut frame.locals, local.0 as usize, arg, span, "local")?;
        }
        let cursor = GeneratorCursor::new(Box::new(frame));
        if stream.stepped {
            return Ok(Value::Cursor(cursor));
        }
        let items = self.cursor_collect(&cursor, span)?;
        let yield_ty = self.function_by_id(func_id, span)?.return_ty.semantic_id();
        if let Some(format) = self.packed_complex_element_format(yield_ty) {
            let cell = radix_mir_values::dense::ComplexListCell::from_values(format, items)
                .ok_or_else(|| RunnerError::internal(span, "complex list construction failed"))?;
            return Ok(Value::ComplexList(Rc::new(RefCell::new(cell))));
        }
        self.list_value_for_type(yield_ty, items, span)
    }

    /// Return the component format when `element_ty` resolves to a complex float with a native
    /// `[re, im]` carrier layout.
    pub(crate) fn packed_complex_element_format(
        &self,
        element_ty: TypeId,
    ) -> Option<radix_types::FloatFormat> {
        self.types
            .complex_float_format(element_ty)
            .filter(|format| {
                radix_mir_values::complex_abi::ComplexAbiLayout::new(*format).is_some()
            })
    }

    /// Resolve `list_ty` through aliases and return its packed complex element format when it is a
    /// list (`Array`, `BoundedArray`, or `RangedArray`) of a byte-aligned complex float.
    pub(crate) fn packed_complex_list_format(
        &self,
        mut list_ty: TypeId,
        span: Span,
    ) -> Result<Option<radix_types::FloatFormat>, RunnerError> {
        let mut seen = handroll::FxHashSet::default();
        while let Type::Alias(_, inner) = self.types.get(list_ty) {
            if !seen.insert(list_ty) {
                return Err(RunnerError::internal(
                    span,
                    "cyclic complex list type alias",
                ));
            }
            list_ty = *inner;
        }
        let element = match self.types.get(list_ty) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => *element,
            _ => return Ok(None),
        };
        Ok(self.packed_complex_element_format(element))
    }

    /// Build a packed `Value::ComplexList` when `element_ty` has a native `[re, im]` carrier,
    /// otherwise build a boxed `Value::Array`.
    pub(crate) fn list_value_for_element(
        &self,
        element_ty: TypeId,
        items: Vec<Value>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Some(format) = self.packed_complex_element_format(element_ty) {
            let cell = radix_mir_values::dense::ComplexListCell::from_values(format, items)
                .ok_or_else(|| RunnerError::internal(span, "complex list construction failed"))?;
            return Ok(Value::ComplexList(Rc::new(RefCell::new(cell))));
        }
        Ok(Value::Array(Rc::new(RefCell::new(items))))
    }

    /// Build a packed `Value::ComplexList` when `list_ty` resolves to a list whose element has a
    /// native `[re, im]` carrier, otherwise build a boxed `Value::Array`.
    pub(crate) fn list_value_for_type(
        &self,
        list_ty: TypeId,
        items: Vec<Value>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Some(format) = self.packed_complex_list_format(list_ty, span)? {
            let cell = radix_mir_values::dense::ComplexListCell::from_values(format, items)
                .ok_or_else(|| RunnerError::internal(span, "complex list construction failed"))?;
            return Ok(Value::ComplexList(Rc::new(RefCell::new(cell))));
        }
        Ok(Value::Array(Rc::new(RefCell::new(items))))
    }

    // COLLECTION DISPATCH

    /// Dispatch collection/scalar/tensor operations using result types for optionality and storage
    /// policy. Shared mutations affect aliases; most copies are shallow. Packed kernels fail
    /// closed.
    fn eval_collection(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match op {
            MirCollectionOp::HeapPush
            | MirCollectionOp::HeapPop
            | MirCollectionOp::HeapPeek
            | MirCollectionOp::HeapIsFull => Err(RunnerError::internal(
                span,
                "priority heaps are not supported by this runner",
            )),
            MirCollectionOp::AppendEncodedBytes { .. } => Err(RunnerError::internal(
                span,
                "direct encoded byte append is not supported by this runner",
            )),
            MirCollectionOp::Length => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection length arity"));
                };
                let value = self.eval_operand(receiver, span)?;
                let len = match value {
                    Value::Array(cell) => cell.borrow().len(),
                    Value::ComplexList(cell) => cell.borrow().len(),
                    Value::Cursor(cursor) => self.cursor_step_length(&cursor, span)?,
                    Value::Map(cell) => cell.borrow().len(),
                    Value::Ledger(cell) => cell.borrow().len(),
                    Value::Set(cell) => cell.borrow().len(),
                    // The shape product treats rank zero as one.
                    Value::Tensor(cell) => cell
                        .borrow()
                        .shape
                        .iter()
                        .try_fold(1_usize, |count, extent| {
                            usize::try_from(*extent)
                                .ok()
                                .and_then(|extent| count.checked_mul(extent))
                        })
                        .ok_or_else(|| {
                            RunnerError::internal(span, "tensor element count overflows")
                        })?,
                    Value::Matrix(matrix) => {
                        let borrow = matrix.borrow();
                        usize::from(borrow.rows) * usize::from(borrow.columns)
                    }
                    // Text storage retains scalar and ASCII metadata, so this hot path is constant-time.
                    Value::Str(text) => text.scalar_len(),
                    Value::Ascii(_) => 1,
                    Value::Bytes(bytes) => bytes.len(),
                    _ => return Err(RunnerError::internal(span, "length receiver type mismatch")),
                };
                Ok(Value::Int(len as i64))
            }
            MirCollectionOp::SparseNonzeroCount => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "sparse nonzero-count arity"));
                };
                let Value::Tensor(tensor) = self.eval_operand(receiver, span)? else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse nonzero-count receiver type mismatch",
                    ));
                };
                let values = self.tensor_logical_values(&tensor, span)?;
                let count = values.iter().try_fold(0_i64, |count, value| match value {
                    Value::Int(value) => Ok(count + i64::from(*value != 0)),
                    Value::Float(value) => Ok(count + i64::from(*value != 0.0)),
                    _ => Err(RunnerError::internal(
                        span,
                        "sparse nonzero-count element is not numeric",
                    )),
                })?;
                Ok(Value::Int(count))
            }
            MirCollectionOp::SparseDensify => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "sparse densify arity"));
                };
                let Value::Tensor(tensor) = self.eval_operand(receiver, span)? else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse densify receiver type mismatch",
                    ));
                };
                // Sparse tensors currently use the same dense carrier, so densify shares storage.
                Ok(Value::Tensor(tensor))
            }
            MirCollectionOp::IntervalIntersect => self.interval_intersect(args, span),
            MirCollectionOp::IntervalUnion => self.interval_union(args, span),
            MirCollectionOp::IntervalLength => self.interval_length(args, span),
            MirCollectionOp::IntervalContains => self.interval_contains(args, span),
            MirCollectionOp::IntervalClamp => self.interval_clamp(args, span),
            MirCollectionOp::IntervalMaterialize => {
                self.interval_materialize(args, return_ty, span)
            }
            MirCollectionOp::IsEmpty => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection is_empty arity"));
                };
                Ok(Value::Bool(
                    self.eval_operand(receiver, span)?.is_empty_collection(),
                ))
            }
            MirCollectionOp::Index => {
                let [receiver, index] = args else {
                    return Err(RunnerError::internal(span, "collection index arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let index = self.eval_operand(index, span)?;
                // Declared list results use copied list windows rather than the byte-window helper.
                if matches!(
                    self.types.get(return_ty.semantic_id()),
                    Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                ) && let Some((start, end)) = window_bounds(&index, span)?
                {
                    match &receiver {
                        Value::Array(cell) => {
                            let items = cell.borrow();
                            let Some((start, end)) = window_inside(start, end, items.len()) else {
                                return Err(window_failure(
                                    RunnerError::internal_with_issue(
                                        span,
                                        list_window_outside(start, end, items.len()),
                                        "runner_list_window_out_of_bounds",
                                    )
                                    .with_fault_identity(
                                        &Trap::ListWindowOutOfBounds {
                                            start,
                                            end,
                                            len: items.len(),
                                        },
                                    ),
                                    start,
                                    end,
                                    items.len(),
                                ));
                            };
                            let step = window_step(&index, span)?;
                            return Ok(array_value(
                                items[start..end].iter().step_by(step).cloned().collect(),
                            ));
                        }
                        Value::ComplexList(cell) => {
                            let list = cell.borrow();
                            let Some((start, end)) = window_inside(start, end, list.len()) else {
                                return Err(window_failure(
                                    RunnerError::internal_with_issue(
                                        span,
                                        list_window_outside(start, end, list.len()),
                                        "runner_list_window_out_of_bounds",
                                    )
                                    .with_fault_identity(
                                        &Trap::ListWindowOutOfBounds {
                                            start,
                                            end,
                                            len: list.len(),
                                        },
                                    ),
                                    start,
                                    end,
                                    list.len(),
                                ));
                            };
                            let step = window_step(&index, span)?;
                            let sliced = list.slice_stepped(start, end, step).ok_or_else(|| {
                                RunnerError::internal(span, "complex list window failed")
                            })?;
                            return Ok(Value::ComplexList(Rc::new(RefCell::new(sliced))));
                        }
                        _ => {}
                    }
                }
                // Dynamic cells admit Nil even without an explicit Option type; strict cells reject
                // misses.
                let item = if matches!(
                    self.types.get(return_ty.semantic_id()),
                    Type::Option(_) | Type::Primitive(Primitive::Value | Primitive::Unknown)
                ) {
                    Self::optional_collection_index(receiver, &index, span)?
                } else {
                    Self::collection_index(receiver, &index, span)?
                };
                Ok(self.widen_declared_textus(return_ty.semantic_id(), item))
            }
            MirCollectionOp::Find => {
                let [receiver, needle, offset] = args else {
                    return Err(RunnerError::internal(span, "text find arity"));
                };
                let Some(text) = as_text_str(self.eval_operand(receiver, span)?) else {
                    return Err(RunnerError::internal(
                        span,
                        "text find receiver is not a string",
                    ));
                };
                let Some(needle) = as_text_str(self.eval_operand(needle, span)?) else {
                    return Err(RunnerError::internal(
                        span,
                        "text find needle is not a string",
                    ));
                };
                let offset = match self.eval_operand(offset, span)? {
                    Value::Int(offset) => usize::try_from(offset).ok(),
                    Value::UInt(offset) => usize::try_from(offset).ok(),
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "text find offset is not an integer",
                        ));
                    }
                };
                let found = offset.and_then(|offset| {
                    super::text_find::find_text(text.as_str(), needle.as_str(), offset)
                });
                Ok(found.map_or(Value::Nil, |index| Value::Int(index as i64)))
            }
            MirCollectionOp::Contains => {
                let [receiver, needle] = args else {
                    return Err(RunnerError::internal(span, "collection contains arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let needle = self.eval_operand(needle, span)?;
                Ok(Value::Bool(Self::collection_contains(
                    receiver, needle, span,
                )?))
            }
            MirCollectionOp::Append => {
                let [receiver_operand, item] = args else {
                    return Err(RunnerError::internal(span, "collection append arity"));
                };
                let receiver = self.eval_operand(receiver_operand, span)?;
                let item = self.eval_operand(item, span)?.copied_register_class();
                match receiver {
                    Value::Array(cell) => {
                        if let Some(capacity) = self.collection_capacity(receiver_operand, span)?
                            && cell.borrow().len() >= capacity
                        {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
                                "runner_collection_push_capacity",
                            )
                            .with_fault_identity(&Trap::BoundedCollectionPushAtCapacity));
                        }
                        cell.borrow_mut().push(item);
                        Ok(Value::Unit)
                    }
                    Value::Set(cell) => {
                        cell.borrow_mut().insert(item.to_key(span)?);
                        Ok(Value::Unit)
                    }
                    Value::Str(text) => {
                        if let Value::Str(add) = item {
                            Ok(Value::Str(text.concat(&add)))
                        } else {
                            Err(RunnerError::internal(
                                span,
                                "append to textus requires textus",
                            ))
                        }
                    }
                    Value::Bytes(mut bytes) => {
                        if let Some(capacity) = self.collection_capacity(receiver_operand, span)?
                            && bytes.len() >= capacity
                        {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
                                "runner_collection_push_capacity",
                            )
                            .with_fault_identity(&Trap::BoundedCollectionPushAtCapacity));
                        }
                        let byte = byte_from_value(&item, span)?;
                        Rc::make_mut(&mut bytes).push(byte);
                        // A write gets independent backing if the old value is still held.
                        // A place receiver must be updated to refer to the new value.
                        if let MirOperand::Place(place) = receiver_operand {
                            self.write_place(place, Value::Bytes(bytes), span)?;
                            Ok(Value::Unit)
                        } else {
                            Ok(Value::Bytes(bytes))
                        }
                    }
                    Value::ComplexList(cell) => {
                        if let Some(capacity) = self.collection_capacity(receiver_operand, span)?
                            && cell.borrow().len() >= capacity
                        {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
                                "runner_collection_push_capacity",
                            )
                            .with_fault_identity(&Trap::BoundedCollectionPushAtCapacity));
                        }
                        if !cell.borrow_mut().push(&item) {
                            return Err(RunnerError::internal(
                                span,
                                "complex list append expects complex value",
                            ));
                        }
                        Ok(Value::Unit)
                    }
                    _ => Err(RunnerError::internal(span, "append receiver type mismatch")),
                }
            }
            MirCollectionOp::AppendImmutable => {
                let [receiver, item] = args else {
                    return Err(RunnerError::internal(
                        span,
                        "collection append_immutable arity",
                    ));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let item = self.eval_operand(item, span)?.copied_register_class();
                match receiver {
                    Value::Array(cell) => {
                        let mut next = cell.borrow().clone();
                        next.push(item);
                        Ok(Value::Array(Rc::new(RefCell::new(next))))
                    }
                    Value::Str(text) => match item {
                        Value::Str(add) => Ok(Value::Str(text.concat(&add))),
                        _ => Err(RunnerError::internal(
                            span,
                            "append_immutable textus requires textus",
                        )),
                    },
                    Value::ComplexList(cell) => {
                        let mut next = cell.borrow().clone();
                        if !next.push(&item) {
                            return Err(RunnerError::internal(
                                span,
                                "complex list append_immutable expects complex value",
                            ));
                        }
                        Ok(Value::ComplexList(Rc::new(RefCell::new(next))))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "append_immutable receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::First | MirCollectionOp::Last => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection first/last arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => {
                        let borrow = cell.borrow();
                        let item = match op {
                            MirCollectionOp::First => borrow.first(),
                            MirCollectionOp::Last => borrow.last(),
                            _ => None,
                        };
                        Ok(item.cloned().unwrap_or(Value::Nil))
                    }
                    Value::Str(text) => {
                        let item = match op {
                            MirCollectionOp::First => text
                                .chars()
                                .next()
                                .map(|ch| Value::Str(ch.to_string().into())),
                            MirCollectionOp::Last => text
                                .chars()
                                .last()
                                .map(|ch| Value::Str(ch.to_string().into())),
                            _ => None,
                        };
                        Ok(item.unwrap_or(Value::Nil))
                    }
                    Value::ComplexList(cell) => {
                        let borrow = cell.borrow();
                        let item = match op {
                            MirCollectionOp::First => borrow.first(),
                            MirCollectionOp::Last => borrow.last(),
                            _ => None,
                        };
                        Ok(item.unwrap_or(Value::Nil))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "first/last receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::RemoveFirst => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection remove_first arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => {
                        let mut borrow = cell.borrow_mut();
                        if borrow.is_empty() {
                            Ok(Value::Nil)
                        } else {
                            Ok(borrow.remove(0))
                        }
                    }
                    Value::ComplexList(cell) => {
                        Ok(cell.borrow_mut().remove_first().unwrap_or(Value::Nil))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "remove_first receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::RemoveLast => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection remove_last arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => Ok(cell.borrow_mut().pop().unwrap_or(Value::Nil)),
                    Value::ComplexList(cell) => Ok(cell.borrow_mut().pop().unwrap_or(Value::Nil)),
                    _ => Err(RunnerError::internal(
                        span,
                        "remove_last receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::Reverse => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection reverse arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => {
                        let mut next = cell.borrow().clone();
                        next.reverse();
                        Ok(Value::Array(Rc::new(RefCell::new(next))))
                    }
                    Value::Str(text) => {
                        Ok(Value::Str(text.chars().rev().collect::<String>().into()))
                    }
                    Value::ComplexList(cell) => {
                        let mut next = cell.borrow().clone();
                        next.reverse_in_place();
                        Ok(Value::ComplexList(Rc::new(RefCell::new(next))))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "reverse receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::ReverseInPlace => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(
                        span,
                        "collection reverse_in_place arity",
                    ));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => {
                        cell.borrow_mut().reverse();
                        Ok(Value::Unit)
                    }
                    Value::ComplexList(cell) => {
                        cell.borrow_mut().reverse_in_place();
                        Ok(Value::Unit)
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "reverse_in_place receiver type mismatch",
                    )),
                }
            }
            MirCollectionOp::Sort => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection sort arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                match receiver {
                    Value::Array(cell) => {
                        let mut next = cell.borrow().clone();
                        next.sort_by(super::value::compare_sort_values);
                        Ok(Value::Array(Rc::new(RefCell::new(next))))
                    }
                    _ => Err(RunnerError::internal(span, "sort receiver type mismatch")),
                }
            }
            MirCollectionOp::Argsort => {
                let [receiver, descending] = args else {
                    return Err(RunnerError::internal(span, "collection argsort arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let Value::Bool(descending) = self.eval_operand(descending, span)? else {
                    return Err(RunnerError::internal(span, "argsort direction is not bool"));
                };
                let Value::Array(cell) = receiver else {
                    return Err(RunnerError::internal(
                        span,
                        "argsort receiver type mismatch",
                    ));
                };
                let values = cell.borrow();
                let order = stable_order(&values, descending);
                Ok(Value::Array(Rc::new(RefCell::new(
                    order
                        .into_iter()
                        .map(|index| Value::Int(index as i64))
                        .collect(),
                ))))
            }
            MirCollectionOp::TopK => {
                let [receiver, count, descending] = args else {
                    return Err(RunnerError::internal(span, "collection topk arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let count = match self.eval_operand(count, span)? {
                    Value::Int(value) => value,
                    _ => return Err(RunnerError::internal(span, "topk count is not an integer")),
                };
                if count < 0 {
                    return Err(RunnerError::internal(
                        span,
                        "topk count must be non-negative",
                    ));
                }
                let Value::Bool(descending) = self.eval_operand(descending, span)? else {
                    return Err(RunnerError::internal(span, "topk direction is not bool"));
                };
                let Value::Array(cell) = receiver else {
                    return Err(RunnerError::internal(span, "topk receiver type mismatch"));
                };
                let values = cell.borrow();
                let mut order = stable_order(&values, descending);
                let take = (count as usize).min(order.len());
                order.truncate(take);
                let indices: Vec<Value> = order
                    .iter()
                    .map(|&index| Value::Int(index as i64))
                    .collect();
                let selected: Vec<Value> = order
                    .into_iter()
                    .map(|index| values[index].clone())
                    .collect();
                Ok(Value::Tuple(vec![
                    Value::Array(Rc::new(RefCell::new(selected))),
                    Value::Array(Rc::new(RefCell::new(indices))),
                ]))
            }
            MirCollectionOp::Compare => {
                let [lhs, rhs] = args else {
                    return Err(RunnerError::internal(span, "collection compare arity"));
                };
                let lhs = self.eval_operand(lhs, span)?;
                let rhs = self.eval_operand(rhs, span)?;
                let ordering = super::value::contract_compare_values(&lhs, &rhs)
                    .ok_or_else(|| RunnerError::internal(span, "compare operand type mismatch"))?;
                Ok(Value::Int(ordering as i64))
            }
            MirCollectionOp::SortByKeys => {
                let [receiver, keys] = args else {
                    return Err(RunnerError::internal(span, "collection sort_by_keys arity"));
                };
                let items = self.eval_operand(receiver, span)?;
                let keys = self.eval_operand(keys, span)?;
                let Value::Array(keys) = keys else {
                    return Err(RunnerError::internal(
                        span,
                        "sort_by_keys operand type mismatch",
                    ));
                };
                let keys = keys.borrow();
                match items {
                    Value::Array(items) => {
                        let items = items.borrow();
                        if items.len() != keys.len() {
                            return Err(RunnerError::internal(
                                span,
                                "sort by keys length mismatch",
                            ));
                        }
                        // Stable sorting preserves source order among equal keys.
                        let mut order: Vec<usize> = (0..items.len()).collect();
                        order.sort_by(|&a, &b| {
                            super::value::compare_sort_values(&keys[a], &keys[b])
                        });
                        let sorted = order
                            .into_iter()
                            .map(|index| items[index].clone())
                            .collect();
                        Ok(Value::Array(Rc::new(RefCell::new(sorted))))
                    }
                    Value::ComplexList(items) => {
                        let items = items.borrow();
                        if items.len() != keys.len() {
                            return Err(RunnerError::internal(
                                span,
                                "sort by keys length mismatch",
                            ));
                        }
                        let mut order: Vec<usize> = (0..items.len()).collect();
                        order.sort_by(|&a, &b| {
                            super::value::compare_sort_values(&keys[a], &keys[b])
                        });
                        let sorted = items.permute(&order).ok_or_else(|| {
                            RunnerError::internal(span, "complex list sort_by_keys failed")
                        })?;
                        Ok(Value::ComplexList(Rc::new(RefCell::new(sorted))))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "sort_by_keys operand type mismatch",
                    )),
                }
            }
            MirCollectionOp::Uppercase => self.map_str_arg(args, span, str::to_uppercase),
            MirCollectionOp::Lowercase => self.map_str_arg(args, span, str::to_lowercase),
            MirCollectionOp::Trim => self.map_str_arg(args, span, |text| text.trim().to_owned()),
            MirCollectionOp::StartsWith => {
                self.str_pair_bool(args, span, |left, right| left.starts_with(right))
            }
            MirCollectionOp::EndsWith => {
                self.str_pair_bool(args, span, |left, right| left.ends_with(right))
            }
            MirCollectionOp::CordCursor => self.eval_cord_cursor(args, span),
            MirCollectionOp::RegexMatches => {
                let [receiver, text] = args else {
                    return Err(RunnerError::internal(span, "regex consentit arity"));
                };
                let Value::Regex(program) = self.eval_operand(receiver, span)? else {
                    return Err(RunnerError::internal(
                        span,
                        "consentit receiver is not regex",
                    ));
                };
                let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
                    return Err(RunnerError::internal(
                        span,
                        "consentit argument is not textus",
                    ));
                };
                Ok(Value::Bool(program.is_match(text.as_str())))
            }
            MirCollectionOp::RegexFind => self.eval_regex_find(args, span),
            MirCollectionOp::RegexFindAll | MirCollectionOp::RegexSplit => {
                self.eval_regex_bulk(op, args, span)
            }
            MirCollectionOp::RegexReplace => self.eval_regex_replace(args, span),
            MirCollectionOp::RegexReplaceEach => self.eval_regex_replace_each(args, span),
            MirCollectionOp::TextEscape => {
                self.map_str_arg(args, span, super::regex_program::escape)
            }
            MirCollectionOp::MatchText
            | MirCollectionOp::MatchStart
            | MirCollectionOp::MatchEnd
            | MirCollectionOp::MatchGroup
            | MirCollectionOp::MatchNamed => self.eval_match_accessor(op, args, span),
            MirCollectionOp::Split => {
                let [receiver, delim] = args else {
                    return Err(RunnerError::internal(span, "collection split arity"));
                };
                let Some(text) = as_text_str(self.eval_operand(receiver, span)?) else {
                    return Err(RunnerError::internal(span, "split receiver is not textus"));
                };
                let Some(delim) = as_text_str(self.eval_operand(delim, span)?) else {
                    return Err(RunnerError::internal(span, "split delimiter is not textus"));
                };
                let parts = text
                    .split(delim.as_str())
                    .map(|part| Value::Str(part.to_owned().into()))
                    .collect::<Vec<_>>();
                Ok(Value::Array(Rc::new(RefCell::new(parts))))
            }
            // Linear text-list join: one pass over the pieces appends each one and the
            // separators between neighbours into a single buffer, so the cost is the
            // total text length rather than a pair-concatenation fold.
            MirCollectionOp::Join => {
                let [receiver, separator] = args else {
                    return Err(RunnerError::internal(span, "collection join arity"));
                };
                let Value::Array(cell) = self.eval_operand(receiver, span)? else {
                    return Err(RunnerError::internal(span, "join receiver is not a list"));
                };
                let Some(separator) = as_text_str(self.eval_operand(separator, span)?) else {
                    return Err(RunnerError::internal(span, "join separator is not text"));
                };
                let items = cell.borrow();
                let mut joined = String::new();
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        joined.push_str(separator.as_str());
                    }
                    let Some(text) = as_text_str(item.clone()) else {
                        return Err(RunnerError::internal(span, "join element is not text"));
                    };
                    joined.push_str(text.as_str());
                }
                Ok(Value::Str(joined.into()))
            }
            MirCollectionOp::Replace => {
                let [receiver, from, to] = args else {
                    return Err(RunnerError::internal(span, "collection replace arity"));
                };
                let Some(text) = as_text_str(self.eval_operand(receiver, span)?) else {
                    return Err(RunnerError::internal(
                        span,
                        "replace receiver is not textus",
                    ));
                };
                let Some(from) = as_text_str(self.eval_operand(from, span)?) else {
                    return Err(RunnerError::internal(span, "replace from is not textus"));
                };
                let Some(to) = as_text_str(self.eval_operand(to, span)?) else {
                    return Err(RunnerError::internal(span, "replace to is not textus"));
                };
                Ok(Value::Str(text.replace(from.as_str(), to.as_str()).into()))
            }
            MirCollectionOp::Absolute => {
                if self.resolve_int_width(return_ty).is_decimal() {
                    let [receiver] = args else {
                        return Err(RunnerError::internal(span, "numeric collection arity"));
                    };
                    let value = self.eval_operand(receiver, span)?;
                    super::decimal::abs(&value, span)
                } else {
                    self.map_numeric(
                        args,
                        span,
                        return_ty,
                        f64::abs,
                        i128::abs,
                        Some(handroll::Magnus::abs),
                    )
                }
            }
            MirCollectionOp::Signum => {
                if self.resolve_int_width(return_ty).is_decimal() {
                    let [receiver] = args else {
                        return Err(RunnerError::internal(span, "numeric collection arity"));
                    };
                    let value = self.eval_operand(receiver, span)?;
                    super::decimal::signum(&value, span)
                } else {
                    self.map_numeric(
                        args,
                        span,
                        return_ty,
                        f64::signum,
                        i128::signum,
                        Some(|value| handroll::Magnus::from_i64(i64::from(value.signum()))),
                    )
                }
            }
            MirCollectionOp::Minimum => {
                self.numeric_extremum(args, span, return_ty, numeric_min, false)
            }
            MirCollectionOp::Maximum => {
                self.numeric_extremum(args, span, return_ty, numeric_max, true)
            }
            MirCollectionOp::Approximate => self.approximate_fractus(args, span),
            MirCollectionOp::Sum => self.sum_numeric_array(args, return_ty, span),
            MirCollectionOp::ArgMax => self.arg_extremum_index(args, span, true),
            MirCollectionOp::ArgMin => self.arg_extremum_index(args, span, false),
            MirCollectionOp::ArrayAdd => self.array_lift(args, span, MirLiftOp::Add, return_ty),
            MirCollectionOp::ArraySub => self.array_lift(args, span, MirLiftOp::Sub, return_ty),
            MirCollectionOp::ArrayMul => self.array_lift(args, span, MirLiftOp::Mul, return_ty),
            MirCollectionOp::ArrayDiv => self.array_lift(args, span, MirLiftOp::Div, return_ty),
            MirCollectionOp::ArrayMod => self.array_lift(args, span, MirLiftOp::Mod, return_ty),
            MirCollectionOp::ArrayTrueDiv => {
                self.array_lift(args, span, MirLiftOp::TrueDiv, return_ty)
            }
            MirCollectionOp::ArrayNeg => self.array_lift(args, span, MirLiftOp::Neg, return_ty),
            MirCollectionOp::ArrayAnd => self.array_lift(args, span, MirLiftOp::And, return_ty),
            MirCollectionOp::ArrayOr => self.array_lift(args, span, MirLiftOp::Or, return_ty),
            MirCollectionOp::ArrayNot => self.array_lift(args, span, MirLiftOp::Not, return_ty),
            MirCollectionOp::ArrayLt => self.array_lift(args, span, MirLiftOp::Lt, return_ty),
            MirCollectionOp::ArrayGt => self.array_lift(args, span, MirLiftOp::Gt, return_ty),
            MirCollectionOp::ArrayLtEq => self.array_lift(args, span, MirLiftOp::LtEq, return_ty),
            MirCollectionOp::ArrayGtEq => self.array_lift(args, span, MirLiftOp::GtEq, return_ty),
            MirCollectionOp::ArrayValueEq => self.array_lift(args, span, MirLiftOp::Eq, return_ty),
            MirCollectionOp::ArrayValueNotEq => {
                self.array_lift(args, span, MirLiftOp::NotEq, return_ty)
            }
            MirCollectionOp::TensorSumAxis => self.tensor_sum_axis(args, span, return_ty),
            MirCollectionOp::TensorShape => self.tensor_shape(args, span),
            MirCollectionOp::TensorReshape => self.tensor_reshape(args, span),
            MirCollectionOp::TensorGet => self.tensor_get(args, return_ty, span),
            MirCollectionOp::TensorSet => self.tensor_set(args, span),
            MirCollectionOp::TensorFill => self.tensor_fill(args, span),
            MirCollectionOp::TensorCreate => self.tensor_create(args, return_ty, span),
            MirCollectionOp::TensorFromFlat => self.tensor_from_flat(args, return_ty, span),
            MirCollectionOp::TensorFlatten => self.tensor_flatten(args, return_ty, span),
            MirCollectionOp::TensorMaterialize => self.tensor_materialize(args, span),
            MirCollectionOp::TensorSlice => self.tensor_slice(args, span),
            MirCollectionOp::TensorSliceNd => self.tensor_slice_nd(args, span),
            MirCollectionOp::TensorConcat => self.tensor_concat(args, span),
            MirCollectionOp::TensorSliceAxis => self.tensor_slice_axis(args, span),
            MirCollectionOp::TensorRank => self.tensor_rank(args, span),
            MirCollectionOp::TensorNorm => self.tensor_norm(args, span),
            MirCollectionOp::TensorExpand => self.tensor_expand(args, span),
            MirCollectionOp::TensorShift => self.tensor_shift(args, span),
            MirCollectionOp::TensorCopyInto => self.tensor_copy_into(args, span),
            MirCollectionOp::TensorAdd => {
                self.tensor_elementwise_or_scalar(args, span, "tensor add", numeric_add, return_ty)
            }
            MirCollectionOp::TensorSub => {
                self.tensor_elementwise_or_scalar(args, span, "tensor sub", numeric_sub, return_ty)
            }
            MirCollectionOp::TensorMul => {
                self.tensor_elementwise_or_scalar(args, span, "tensor mul", numeric_mul, return_ty)
            }
            MirCollectionOp::TensorMatMul => self.tensor_matmul(args, span, return_ty),
            MirCollectionOp::TensorMean => self.tensor_mean(args, span),
            MirCollectionOp::TensorMax => self.tensor_extremum(args, span, f64::max, "max"),
            MirCollectionOp::TensorMin => self.tensor_extremum(args, span, f64::min, "min"),
            MirCollectionOp::TensorLayerNorm => self.tensor_layernorm(args, span, return_ty),
            MirCollectionOp::TensorRmsNorm => self.tensor_rms_norm(args, span),
            MirCollectionOp::TensorRope => self.tensor_rope(args, span, false),
            MirCollectionOp::TensorRopeHalf => self.tensor_rope(args, span, true),
            MirCollectionOp::TensorGather => self.tensor_gather(args, span),
            MirCollectionOp::TensorScatterAdd => self.tensor_scatter_add(args, return_ty, span),
            MirCollectionOp::TensorIndexedGather => self.tensor_indexed_gather(args, span),
            MirCollectionOp::TensorIndexedScatter => {
                self.tensor_indexed_scatter(args, return_ty, span)
            }
            MirCollectionOp::TensorCausalMaskedSoftmax => {
                self.tensor_causal_masked_softmax(args, span)
            }
            // These operations have no interpreter bodies; refuse rather than invent an expansion.
            MirCollectionOp::TensorQuantizedMatMul => {
                Err(RunnerError::not_yet(span, "quantized matmul"))
            }
            MirCollectionOp::TensorGroupedMatMul => {
                Err(RunnerError::not_yet(span, "grouped matmul"))
            }
            MirCollectionOp::TensorBatchedAttention => {
                Err(RunnerError::not_yet(span, "batched attention"))
            }
            MirCollectionOp::TensorSsmConv1d => Err(RunnerError::not_yet(span, "ssm conv1d")),
            MirCollectionOp::TensorSsmScan => Err(RunnerError::not_yet(span, "ssm scan")),
            MirCollectionOp::TensorDiv => {
                self.tensor_elementwise_or_scalar(args, span, "tensor div", numeric_div, return_ty)
            }
            MirCollectionOp::TensorNeg => self.tensor_neg(args, span),
            MirCollectionOp::TensorMath(function) => {
                self.tensor_math(function, args, span, return_ty)
            }
            MirCollectionOp::TensorMath2(function) => {
                self.tensor_math2(function, args, span, return_ty)
            }
            MirCollectionOp::ScalarMath(function) => {
                self.scalar_math(function, args, span, return_ty)
            }
            MirCollectionOp::SinCos => self.scalar_sincos(args, span, return_ty),
            MirCollectionOp::Atan2 => self.scalar_atan2(args, span, return_ty),
            MirCollectionOp::Hypot => self.scalar_hypot(args, span, return_ty),
            MirCollectionOp::Ldexp => self.scalar_ldexp(args, span, return_ty),
            MirCollectionOp::TensorLdexp => self.tensor_ldexp(args, span, return_ty),
            MirCollectionOp::Fma => self.scalar_fma(args, span, return_ty),
            MirCollectionOp::TensorFma => self.tensor_fma(args, span, return_ty),
            MirCollectionOp::TensorGelu => self.tensor_gelu(args, span),
            MirCollectionOp::TensorRelu => self.tensor_relu(args, span),
            MirCollectionOp::TensorSoftmax => self.tensor_softmax(args, span),
            MirCollectionOp::TensorCruxEntropia => self.tensor_crux_entropia(args, span),
            // The integer-target overload has no interpreter reference yet; it
            // fails closed rather than emulating a dense target.
            MirCollectionOp::TensorCruxEntropiaInteger
            | MirCollectionOp::TensorCruxEntropiaIntegerVjp => Err(RunnerError::internal(
                span,
                "tensor crux_entropia_integer is not interpreted",
            )),
            MirCollectionOp::TensorLogSumExp | MirCollectionOp::TensorLogSumExpVjp => Err(
                RunnerError::internal(span, "tensor logsumexp requires the device recipe"),
            ),
            MirCollectionOp::TensorTranspose => self.tensor_transpose(args, span),
            MirCollectionOp::SparseGet => self.sparse_get(args, span),
            MirCollectionOp::SparseSet => self.sparse_set(args, span),
            MirCollectionOp::Round
            | MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Truncate => self.round_scalar(args, span, return_ty, op),
            MirCollectionOp::Keys => self.eval_map_snapshot(args, span, false, return_ty),
            MirCollectionOp::Values => self.eval_map_snapshot(args, span, true, return_ty),
            MirCollectionOp::Put => {
                let [receiver, key, value] = args else {
                    return Err(RunnerError::internal(span, "collection put arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let key = self.eval_operand(key, span)?;
                let value = self.eval_operand(value, span)?.copied_register_class();
                match receiver {
                    Value::Map(cell) => {
                        cell.borrow_mut().insert(key.to_key(span)?, value);
                        Ok(Value::Unit)
                    }
                    Value::Ledger(cell) => {
                        cell.borrow_mut().insert(key.to_key(span)?, value);
                        Ok(Value::Unit)
                    }
                    _ => Err(RunnerError::internal(span, "put receiver is not map")),
                }
            }
            MirCollectionOp::Delete => {
                let [receiver, key] = args else {
                    return Err(RunnerError::internal(span, "collection delete arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let key = self.eval_operand(key, span)?;
                match receiver {
                    Value::Map(cell) => {
                        let map_key = key.to_key(span)?;
                        Ok(Value::Bool(cell.borrow_mut().remove(&map_key).is_some()))
                    }
                    Value::Ledger(cell) => {
                        let ledger_key = key.to_key(span)?;
                        Ok(Value::Bool(cell.borrow_mut().remove(&ledger_key).is_some()))
                    }
                    Value::Set(cell) => {
                        let set_key = key.to_key(span)?;
                        Ok(Value::Bool(cell.borrow_mut().remove(&set_key)))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "delete receiver is not map or set",
                    )),
                }
            }
            // The checked byte view is a zero-copy window; the runner has no list window
            // value, so it refuses rather than materializing a copy.
            MirCollectionOp::ByteView | MirCollectionOp::ByteViewChecked => {
                Err(RunnerError::not_yet(span, "collection byte view"))
            }
            MirCollectionOp::Slice => {
                let [receiver, start, end] = args else {
                    return Err(RunnerError::internal(span, "collection slice arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let start = self.eval_operand(start, span)?.as_index(span)?;
                let end = self.eval_operand(end, span)?.as_index(span)?;
                match receiver {
                    Value::Array(cell) => {
                        let borrow = cell.borrow();
                        let end = end.min(borrow.len());
                        let start = start.min(end);
                        Ok(array_value(borrow[start..end].to_vec()))
                    }
                    Value::Str(text) => {
                        let len = text.scalar_len();
                        if start > end || end > len {
                            let (start, end) = (start as i128, end as i128);
                            return Err(window_failure(
                                RunnerError::internal_with_issue(
                                    span,
                                    text_window_outside(start, end, len),
                                    "runner_text_range_out_of_bounds",
                                )
                                .with_fault_identity(
                                    &Trap::TextWindowOutOfBounds { start, end, len },
                                ),
                                start,
                                end,
                                len,
                            ));
                        }
                        Ok(Value::Str(
                            crate::text_slice::slice_text_by_characters(&text, start, end).into(),
                        ))
                    }
                    Value::Ascii(byte) => {
                        if start > end || end > 1 {
                            let (start, end) = (start as i128, end as i128);
                            return Err(window_failure(
                                RunnerError::internal_with_issue(
                                    span,
                                    text_window_outside(start, end, 1),
                                    "runner_text_range_out_of_bounds",
                                )
                                .with_fault_identity(
                                    &Trap::TextWindowOutOfBounds { start, end, len: 1 },
                                ),
                                start,
                                end,
                                1,
                            ));
                        }
                        let window = if start < end {
                            char::from(byte).to_string()
                        } else {
                            String::new()
                        };
                        Ok(Value::Str(window.into()))
                    }
                    Value::ComplexList(cell) => {
                        let borrow = cell.borrow();
                        let end = end.min(borrow.len());
                        let start = start.min(end);
                        let sliced = borrow.slice(start, end).ok_or_else(|| {
                            RunnerError::internal(span, "complex list slice failed")
                        })?;
                        Ok(Value::ComplexList(Rc::new(RefCell::new(sliced))))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "slice receiver is not textus or array",
                    )),
                }
            }
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst => {
                let [receiver, count] = args else {
                    return Err(RunnerError::internal(span, "collection copy/view arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let count = self.eval_operand(count, span)?.as_index(span)?;
                match receiver {
                    Value::Array(cell) => {
                        let borrow = cell.borrow();
                        let len = borrow.len();
                        let (start, end) = match op {
                            MirCollectionOp::Take => (0, count.min(len)),
                            MirCollectionOp::DropFirst => (count.min(len), len),
                            MirCollectionOp::TakeLast => (len.saturating_sub(count), len),
                            _ => {
                                return Err(RunnerError::internal(
                                    span,
                                    "collection copy/view arity",
                                ));
                            }
                        };
                        Ok(array_value(borrow[start..end].to_vec()))
                    }
                    Value::ComplexList(cell) => {
                        let borrow = cell.borrow();
                        let len = borrow.len();
                        let (start, end) = match op {
                            MirCollectionOp::Take => (0, count.min(len)),
                            MirCollectionOp::DropFirst => (count.min(len), len),
                            MirCollectionOp::TakeLast => (len.saturating_sub(count), len),
                            _ => {
                                return Err(RunnerError::internal(
                                    span,
                                    "collection copy/view arity",
                                ));
                            }
                        };
                        let sliced = borrow.slice(start, end).ok_or_else(|| {
                            RunnerError::internal(span, "complex list copy/view failed")
                        })?;
                        Ok(Value::ComplexList(Rc::new(RefCell::new(sliced))))
                    }
                    _ => Err(RunnerError::internal(
                        span,
                        "copy/view receiver is not array",
                    )),
                }
            }
            MirCollectionOp::Union
            | MirCollectionOp::Intersection
            | MirCollectionOp::Difference
            | MirCollectionOp::SymmetricDifference
            | MirCollectionOp::IsSubset
            | MirCollectionOp::IsSuperset
            | MirCollectionOp::IsStrictSubset
            | MirCollectionOp::IsStrictSuperset => self.eval_set_algebra(op, args, span),
        }
    }

    // TENSOR, SPARSE, AND INTERVAL OPS

    /// Invoke MIR using temporary value IDs above the caller's maximum, preserving call limits.
    /// After invocation returns, remove those entries from the current frame.
    ///
    /// # Errors
    ///
    /// Rejects missing caller/exhausted IDs and alternate exits; propagates invocation errors.
    /// ID exhaustion during argument installation can leave previously inserted entries behind.
    pub(crate) fn invoke_runtime_values(
        &mut self,
        function: MirFunctionId,
        arguments: Vec<Value>,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let slots = {
            let frame = self
                .frames
                .last_mut()
                .ok_or_else(|| RunnerError::internal(span, "edge callback has no caller frame"))?;
            let mut next = frame
                .values
                .keys()
                .map(|id| id.0)
                .max()
                .map_or(Some(0), |max| max.checked_add(1))
                .ok_or_else(|| RunnerError::internal(span, "edge callback value id overflow"))?;
            let mut slots = Vec::with_capacity(arguments.len());
            for argument in arguments {
                let id = MirValueId(next);
                next = next.checked_add(1).ok_or_else(|| {
                    RunnerError::internal(span, "edge callback value id overflow")
                })?;
                frame.values.insert(id, argument);
                slots.push(id);
            }
            slots
        };
        let operands = slots
            .iter()
            .copied()
            .map(MirOperand::Value)
            .collect::<Vec<_>>();
        let result = self.invoke_call(&MirCallee::Function(function), &operands, span);
        if let Some(frame) = self.frames.last_mut() {
            for slot in &slots {
                frame.values.remove(slot);
            }
        }
        match result? {
            CallOutcome::Ok(value) => Ok(value),
            CallOutcome::Err(value) => Err(RunnerError::internal(
                span,
                format!("tensor edge callback exited through alternate error: {value:?}"),
            )),
        }
    }

    // PROVIDERS

    /// Dispatch via Host with stable route identity; kernel Processus argv alone is served locally.
    fn eval_provider(&mut self, provider: &MirProvider, span: Span) -> Result<Value, RunnerError> {
        let identity = provider_identity(provider, self.interner);
        if let MirProviderKind::Kernel(module) = provider.kind {
            // No kernel module serves argv; Host already owns the script arguments.
            if module == radix_mir::KernelModule::Process
                && self.interner.resolve(provider.name) == "argv"
            {
                let argv: Vec<Value> = self
                    .host
                    .argumenta()
                    .map_err(|error| error.with_provider_identity(&identity))?
                    .iter()
                    .map(|argument| Value::Str(argument.clone().into()))
                    .collect();
                return Ok(Value::Array(Rc::new(RefCell::new(argv))));
            }
            // ruling: kernel providers were deleted, and no runner kernel serves them
            return Err(RunnerError::impossible(
                span,
                &format!(
                    "kernel {} provider `{}` was deleted; no runner kernel serves it",
                    module.name(),
                    self.interner.resolve(provider.name)
                ),
            )
            .with_provider_identity(&identity));
        }
        // A host provider is a host effect (a write, a spawn, a sleep, a send): deliver pending
        // device faults before it runs, so a faulted program performs no later effect.
        self.flush_dispatcher()?;
        self.host
            .provider(provider)
            .map_err(|error| error.with_provider_identity(&identity))
    }
}

// LOCAL VALUE HELPERS

/// Require a rank-one parameter of the specified extent; use the supplied error message.
fn require_rank1_extent(
    tensor: &TensorValue,
    extent: usize,
    span: Span,
    message: &'static str,
) -> Result<(), RunnerError> {
    if tensor.shape.len() != 1 || tensor.shape[0] as usize != extent {
        return Err(RunnerError::internal(span, message));
    }
    Ok(())
}

/// Test integer carrier tags, not bounded-width ranges. Inf targets accept Int, `UInt`, and Magnus;
/// bounded integer targets accept Int and `UInt` fitting i64, with target widths erased. Noninteger
/// values/targets return false; aliases must already be resolved by the caller.
pub(crate) fn integer_tag_matches(value: &Value, target: &Type) -> bool {
    let unbounded = matches!(
        target,
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
    );
    let family = unbounded
        || matches!(
            target,
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
        );
    family
        && match value {
            Value::Int(_) => true,
            Value::UInt(magnitude) => unbounded || i64::try_from(*magnitude).is_ok(),
            Value::BigInt(_) => unbounded,
            _ => false,
        }
}

/// Require an Int/UInt in `0..=255`; other values fail.
fn byte_from_value(value: &Value, span: Span) -> Result<u8, RunnerError> {
    match value {
        Value::Int(value) => u8::try_from(*value)
            .map_err(|_| RunnerError::internal(span, "list<b8> append byte out of range")),
        // Unsigned byte carriers hold the bit pattern without sign extension.
        Value::UInt(value) => u8::try_from(*value)
            .map_err(|_| RunnerError::internal(span, "list<b8> append byte out of range")),
        _ => Err(RunnerError::internal(
            span,
            "list<b8> append requires numerus byte",
        )),
    }
}

/// Allocate a fresh array cell, retaining nested sharing.
fn array_value(items: Vec<Value>) -> Value {
    Value::Array(Rc::new(RefCell::new(items)))
}

/// Rebuild a contiguous tensor matching `source`'s backing representation (preserving packed
/// complex storage as well as dense scalar kinds).
fn tensor_value_like(
    data: Vec<Value>,
    source: &Rc<RefCell<TensorValue>>,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
    if let Some(layout) = source.borrow().data.complex_layout() {
        let storage =
            DenseStorage::complex_from_values(layout.format(), data).ok_or_else(|| {
                RunnerError::internal(span, "complex tensor backing construction failed")
            })?;
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        return Ok(Value::Tensor(Rc::new(RefCell::new(tensor))));
    }
    tensor_value_kind(data, tensor_kind(source), shape, span)
}

/// Construct boxed storage; callers ensure shape/backing length agreement.
fn tensor_value(data: Vec<Value>, shape: Vec<i64>, span: Span) -> Result<Value, RunnerError> {
    tensor_value_kind(data, None, shape, span)
}

/// Allocate contiguous backing, using the element's dense kind only when lossless. `None` or a
/// nondense type keeps boxed cells. A bare non-native integer element (`tensor<uK|iK, …>`)
/// instead packs sub-word: `DenseStorage::packed_from_values` proves the element count against
/// the shape and K-bit ranges every element store would check, then construction proceeds like
/// the typed path's. IDs belong to `types`; callers apply element store policies. Neither
/// obligation is checked here beyond the packed pack's own range proof.
///
/// # Errors
///
/// Rejects negative dimensions, unrepresentable contiguous strides, and — for a packed element —
/// an element outside its K-bit range or a count that cannot match the shape (fail closed: the
/// value is never silently boxed past the store ruling).
pub(crate) fn tensor_value_typed(
    types: &TypeTable,
    data: Vec<Value>,
    element: Option<TypeId>,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
    // Only a component with a native `{ T re; T im; }` carrier has packed storage. A ruled
    // component without a contiguous boundary (for example `float[4, 7]`) keeps the boxed
    // backing it had before, so ordinary fills and elemental results still construct.
    if let Some(format) = element
        .and_then(|element| types.complex_float_format(element))
        .filter(|format| radix_mir_values::complex_abi::ComplexAbiLayout::new(*format).is_some())
    {
        let storage = DenseStorage::complex_from_values(format, data).ok_or_else(|| {
            RunnerError::internal(
                span,
                format!(
                    "complex tensor element mismatch for `{}`",
                    format.format_spelling("float")
                ),
            )
        })?;
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        return Ok(Value::Tensor(Rc::new(RefCell::new(tensor))));
    }
    if let Some((bits, signed)) = element.and_then(|element| packed_int_of_type(types, element))
        && let Some(dims) = shape
            .iter()
            .map(|dim| u64::try_from(*dim).ok())
            .collect::<Option<Vec<_>>>()
    {
        let marker = format!("{}{bits}", if signed { 'i' } else { 'u' });
        let storage =
            DenseStorage::packed_from_values(bits, signed, &dims, data).ok_or_else(|| {
                RunnerError::internal(
                    span,
                    format!("packed tensor element out of range for `{marker}`"),
                )
            })?;
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        return Ok(Value::Tensor(Rc::new(RefCell::new(tensor))));
    }
    if let Some(format) =
        element.and_then(|element| radix_mir_values::dense::packed_float_of_type(types, element))
        && let Some(dims) = shape
            .iter()
            .map(|dim| u64::try_from(*dim).ok())
            .collect::<Option<Vec<_>>>()
    {
        let storage =
            DenseStorage::packed_float_from_values(format, &dims, data).ok_or_else(|| {
                RunnerError::internal(
                    span,
                    format!(
                        "packed float tensor element mismatch for `{}`",
                        format.format_spelling("float")
                    ),
                )
            })?;
        let tensor = TensorValue::try_contiguous_typed(storage, shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor shape has unrepresentable strides")
        })?;
        return Ok(Value::Tensor(Rc::new(RefCell::new(tensor))));
    }
    let kind = element.and_then(|element| dense_kind_of_type(types, element));
    tensor_value_kind(data, kind, shape, span)
}

/// Get backing kind; boxed/record/vector storage yields `None`.
fn tensor_kind(tensor: &Rc<RefCell<TensorValue>>) -> Option<DenseKind> {
    tensor.borrow().data.kind()
}

/// Require one non-negative Int extent; other values fail.
fn shape_element(
    value: &Value,
    span: Span,
    negative_message: &'static str,
) -> Result<i64, RunnerError> {
    match value {
        Value::Int(dim) if tensor_dim_non_negative(*dim) => Ok(*dim),
        Value::Int(_) => Err(RunnerError::internal(span, negative_message)),
        other => Err(RunnerError::internal(
            span,
            format!("tensor shape element is not integer: {other:?}"),
        )),
    }
}

/// Decode two Int coordinates fitting u8; wrong rank/carrier/range yields `None`.
fn matrix_coordinates(index: &[Value]) -> Option<(u8, u8)> {
    let [Value::Int(row), Value::Int(column)] = index else {
        return None;
    };
    Some((u8::try_from(*row).ok()?, u8::try_from(*column).ok()?))
}

/// Compute checked row-major offsets; rank/bounds/carrier/product failures yield `None`.
fn tensor_flat_offset_cells(shape: &[i64], index: &[Value]) -> Option<usize> {
    if shape.len() != index.len() {
        return None;
    }
    let mut offset = 0_usize;
    let mut stride = 1_usize;
    for (dim, idx) in shape.iter().zip(index.iter()).rev() {
        let Value::Int(idx) = idx else {
            return None;
        };
        let dim = usize::try_from(*dim).ok()?;
        let idx = usize::try_from(*idx).ok()?;
        if idx >= dim {
            return None;
        }
        offset = offset.checked_add(idx.checked_mul(stride)?)?;
        stride = stride.checked_mul(dim)?;
    }
    Some(offset)
}

/// Encode `(start, end, inclusive)`; stepped forms append field four.
fn interval_value(start: Value, end: Value, inclusive: bool) -> Value {
    Value::Tuple(vec![start, end, Value::Bool(inclusive)])
}

/// Compare Int/UInt/Float exactly for integer pairs; NaN yields `None`, nonnumbers fail.
fn interval_numeric_ordering(
    left: &Value,
    right: &Value,
    span: Span,
) -> Result<Option<std::cmp::Ordering>, RunnerError> {
    let is_numeric =
        |value: &Value| matches!(value, Value::Int(_) | Value::UInt(_) | Value::Float(_));
    if !is_numeric(left) || !is_numeric(right) {
        return Err(RunnerError::internal(
            span,
            "tensor numeric element type mismatch",
        ));
    }
    Ok(super::exact_int::cmp_numeric(left, right))
}

/// Stable index order over `values`: ascending by the sort comparison, or the
/// reversed comparison when `descending` is set. Equal elements keep source
/// order in both directions; this is the one stability contract for argsort
/// and topk.
fn stable_order(values: &[Value], descending: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| {
        if descending {
            super::value::compare_sort_values(&values[b], &values[a])
        } else {
            super::value::compare_sort_values(&values[a], &values[b])
        }
    });
    order
}

/// Detect descending same-carrier or Magnus/integer bounds; unhandled pairs return false.
fn interval_bounds_reversed(start: &Value, end: &Value) -> bool {
    match (start, end) {
        (Value::Int(a), Value::Int(b)) => a > b,
        (Value::UInt(a), Value::UInt(b)) => a > b,
        (Value::Float(a), Value::Float(b)) => a > b,
        // Compare large integer bounds without a float round-trip.
        (Value::BigInt(_), Value::Int(_) | Value::UInt(_) | Value::BigInt(_))
        | (Value::Int(_) | Value::UInt(_), Value::BigInt(_)) => {
            super::exact_int::cmp_numeric(start, end).is_some_and(std::cmp::Ordering::is_gt)
        }
        _ => false,
    }
}

/// Require positive signed-range Int/UInt steps; absent means one. Invalid steps use a named issue.
fn interval_step(step: Option<&Value>, span: Span) -> Result<i64, RunnerError> {
    let Some(step) = step else {
        return Ok(1);
    };
    let positive = match step {
        Value::Int(step) => Some(*step).filter(|step| *step > 0),
        Value::UInt(step) => i64::try_from(*step).ok().filter(|step| *step > 0),
        _ => None,
    };
    positive.ok_or_else(|| {
        RunnerError::internal_with_issue(span, INTERVAL_STEP, "runner_interval_step_not_positive")
    })
}

/// Count with positive stride, saturating at `i64::MAX`; zero/negative steps violate caller
/// invariants.
fn interval_member_count(start: i64, end: i64, inclusive: bool, step: i64) -> i64 {
    let span = (i128::from(end) - i128::from(start)).unsigned_abs();
    let stride = u128::try_from(step).unwrap_or(1);
    let count = if inclusive {
        span / stride + 1
    } else {
        span.div_ceil(stride)
    };
    i64::try_from(count).unwrap_or(i64::MAX)
}

/// Test positive-stride alignment: i128 for Int pairs, zero f64 remainder for other numbers.
fn interval_on_step(
    start: &Value,
    item: &Value,
    step: i64,
    ascending: bool,
    span: Span,
) -> Result<bool, RunnerError> {
    if let (Value::Int(start), Value::Int(item)) = (start, item) {
        let offset = i128::from(*item) - i128::from(*start);
        let offset = if ascending { offset } else { -offset };
        return Ok(offset.rem_euclid(i128::from(step)) == 0);
    }
    let start = numeric_as_f64(start, span)?;
    let item = numeric_as_f64(item, span)?;
    let offset = if ascending {
        item - start
    } else {
        start - item
    };
    Ok(offset.rem_euclid(step as f64) == 0.0)
}

/// Materialize directed Int members; callers supply positive steps. Stride overflow fails.
fn interval_members(
    start: i64,
    end: i64,
    inclusive: bool,
    step: i64,
    span: Span,
) -> Result<Vec<Value>, RunnerError> {
    let count = interval_member_count(start, end, inclusive, step);
    let ascending = start <= end;
    let mut members = Vec::new();
    let mut current = start;
    for index in 0..count {
        members.push(Value::Int(current));
        if index + 1 == count {
            break;
        }
        current = if ascending {
            current.checked_add(step)
        } else {
            current.checked_sub(step)
        }
        .ok_or_else(|| RunnerError::internal(span, "interval materialization length overflow"))?;
    }
    Ok(members)
}

/// Require a positive usize step in tuple field four; absent/non-tuple means one.
fn window_step(index: &Value, span: Span) -> Result<usize, RunnerError> {
    let Value::Tuple(parts) = index else {
        return Ok(1);
    };
    let Some(step) = parts.get(3) else {
        return Ok(1);
    };
    let positive = match step {
        Value::Int(step) => usize::try_from(*step).ok().filter(|step| *step > 0),
        Value::UInt(step) => usize::try_from(*step).ok().filter(|step| *step > 0),
        _ => None,
    };
    positive.ok_or_else(|| {
        RunnerError::internal_with_issue(span, RANGE_STEP, "runner_range_step_not_positive")
    })
}

/// Attach window `start`, `end`, `len` facts, preserving diagnostic identity.
fn window_failure(mut error: RunnerError, start: i128, end: i128, len: usize) -> RunnerError {
    error.args.extend([
        ("start".to_owned(), start.to_string()),
        ("end".to_owned(), end.to_string()),
        ("len".to_owned(), len.to_string()),
    ]);
    error
}

/// Attach `index` and `len` facts, preserving identity.
fn index_failure(mut error: RunnerError, index: usize, len: usize) -> RunnerError {
    error.args.extend([
        ("index".to_owned(), index.to_string()),
        ("len".to_owned(), len.to_string()),
    ]);
    error
}

/// Decode interval tuples, cloning bounds/optional step; other carriers/shapes fail.
fn interval_parts(
    value: &Value,
    span: Span,
) -> Result<(Value, Value, bool, Option<Value>), RunnerError> {
    let Value::Tuple(parts) = value else {
        return Err(RunnerError::internal(
            span,
            "interval value carrier mismatch",
        ));
    };
    let ([start, end, Value::Bool(inclusive)] | [start, end, Value::Bool(inclusive), _]) =
        parts.as_slice()
    else {
        return Err(RunnerError::internal(span, "interval value shape mismatch"));
    };
    Ok((
        start.clone(),
        end.clone(),
        *inclusive,
        parts.get(3).cloned(),
    ))
}

/// Intersect numeric bounds; empty or unordered result bounds yield `None`. Ignore steps.
fn interval_intersection(
    left: &Value,
    right: &Value,
    span: Span,
) -> Result<Option<Value>, RunnerError> {
    let (left_start, left_end, left_inclusive, _step) = interval_parts(left, span)?;
    let (right_start, right_end, right_inclusive, _step) = interval_parts(right, span)?;
    let start_order = interval_numeric_ordering(&left_start, &right_start, span)?;
    let end_order = interval_numeric_ordering(&left_end, &right_end, span)?;
    let start = if start_order.is_some_and(std::cmp::Ordering::is_ge) {
        left_start
    } else {
        right_start
    };
    let (end, inclusive) = if end_order == Some(std::cmp::Ordering::Less) {
        (left_end, left_inclusive)
    } else if end_order == Some(std::cmp::Ordering::Greater) {
        (right_end, right_inclusive)
    } else {
        (left_end, left_inclusive && right_inclusive)
    };
    let bounds_order = interval_numeric_ordering(&start, &end, span)?;
    Ok((bounds_order.is_some_and(std::cmp::Ordering::is_lt)
        || (inclusive && bounds_order == Some(std::cmp::Ordering::Equal)))
    .then(|| interval_value(start, end, inclusive)))
}

/// Merge numeric bounds; gaps yield `None`. Combine inclusivity, ignore steps.
fn interval_union_value(
    left: &Value,
    right: &Value,
    span: Span,
) -> Result<Option<Value>, RunnerError> {
    let (left_start, left_end, left_inclusive, _step) = interval_parts(left, span)?;
    let (right_start, right_end, right_inclusive, _step) = interval_parts(right, span)?;
    let start_order = interval_numeric_ordering(&left_start, &right_start, span)?;
    let (start, first_end, first_inclusive, second_start, second_end, second_inclusive) =
        if start_order.is_some_and(std::cmp::Ordering::is_le) {
            (
                left_start,
                left_end,
                left_inclusive,
                right_start,
                right_end,
                right_inclusive,
            )
        } else {
            (
                right_start,
                right_end,
                right_inclusive,
                left_start,
                left_end,
                left_inclusive,
            )
        };
    if interval_numeric_ordering(&second_start, &first_end, span)?
        .is_some_and(std::cmp::Ordering::is_gt)
    {
        return Ok(None);
    }
    let end_order = interval_numeric_ordering(&first_end, &second_end, span)?;
    let (end, inclusive) = if end_order.is_some_and(std::cmp::Ordering::is_lt) {
        (second_end, second_inclusive)
    } else if end_order.is_some_and(std::cmp::Ordering::is_gt) {
        (first_end, first_inclusive)
    } else {
        (first_end, first_inclusive || second_inclusive)
    };
    Ok(Some(interval_value(start, end, inclusive)))
}

/// Require literal scalar/tuple dimensions; symbolic/oversized extents fail.
fn literal_sparse_shape(
    types: &TypeTable,
    shape: IndexId,
    span: Span,
) -> Result<Vec<i64>, RunnerError> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions
            .iter()
            .map(|dimension| match types.get_index(*dimension) {
                IndexExpr::Literal(value) => i64::try_from(*value)
                    .map_err(|_| RunnerError::internal(span, "sparse shape dimension overflow")),
                _ => Err(RunnerError::internal(
                    span,
                    "sparse vacua requires literal shape",
                )),
            })
            .collect(),
        IndexExpr::Literal(value) => i64::try_from(*value)
            .map(|value| vec![value])
            .map_err(|_| RunnerError::internal(span, "sparse shape dimension overflow")),
        _ => Err(RunnerError::internal(
            span,
            "sparse vacua requires literal shape",
        )),
    }
}

/// Peel aliases to choose numeric Int/Float zero; other types fail.
fn sparse_zero_value(
    types: &TypeTable,
    mut element: TypeId,
    span: Span,
) -> Result<Value, RunnerError> {
    loop {
        match types.get(element) {
            Type::Alias(_, inner) => element = *inner,
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
                return Ok(Value::Int(0));
            }
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                return Ok(Value::Float(0.0));
            }
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "sparse element type is not numeric",
                ));
            }
        }
    }
}

/// Require non-negative dimensions and usize product; empty shape has one cell.
fn tensor_element_count(shape: &[i64], span: Span) -> Result<usize, RunnerError> {
    for dim in shape {
        if !tensor_dim_non_negative(*dim) {
            return Err(RunnerError::internal(
                span,
                "tensor shape dimension overflow",
            ));
        }
    }
    tensor_shape_element_count(shape)
        .ok_or_else(|| RunnerError::internal(span, ERR_ELEMENT_COUNT_OVERFLOW))
}

/// Read non-negative list/tensor dimensions matching rank; list cells accept Int/UInt.
fn gradient_shape_dims(
    shape_value: &Value,
    rank: usize,
    span: Span,
) -> Result<Vec<i64>, RunnerError> {
    let dims: Vec<i64> = match shape_value {
        Value::Array(items) => items
            .borrow()
            .iter()
            .map(|dim| match dim {
                Value::Int(v) if *v >= 0 => Ok(*v),
                Value::UInt(v) => i64::try_from(*v)
                    .map_err(|_| RunnerError::internal(span, "gradient shape dim out of range")),
                _ => Err(RunnerError::internal(
                    span,
                    "gradient shape dim is not a non-negative numerus",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Value::Tensor(tensor) => tensor.borrow().shape.clone(),
        _ => {
            return Err(RunnerError::internal(
                span,
                "gradient shape is not a lista or tensor",
            ));
        }
    };
    if dims.len() != rank {
        return Err(RunnerError::internal(span, "gradient shape rank mismatch"));
    }
    if dims.iter().any(|dim| *dim < 0) {
        return Err(RunnerError::internal(
            span,
            "gradient shape has negative dim",
        ));
    }
    Ok(dims)
}

/// Require equal lengths, then add at F64 width; earlier writes survive later errors.
fn accumulate_gradient_data(
    stored: &mut [Value],
    incoming: &[Value],
    span: Span,
) -> Result<(), RunnerError> {
    if incoming.len() != stored.len() {
        return Err(RunnerError::internal(
            span,
            "gradient accumulate backing-length mismatch",
        ));
    }
    for (slot, value) in stored.iter_mut().zip(incoming) {
        *slot = numeric_add(slot, value, NumericWidth::F64, span)?;
    }
    Ok(())
}

/// Extract Float cells without coercion; other carriers yield `None`.
fn extract_f64s(data: &[Value]) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(data.len());
    for value in data {
        match value {
            Value::Float(v) => out.push(*v),
            _ => return None,
        }
    }
    Some(out)
}

/// Extract Int cells without coercion; other carriers yield `None`.
fn extract_i64s(data: &[Value]) -> Option<Vec<i64>> {
    let mut out = Vec::with_capacity(data.len());
    for value in data {
        match value {
            Value::Int(v) => out.push(*v),
            _ => return None,
        }
    }
    Some(out)
}

/// Extract `UInt` cells without coercion; other carriers yield `None`.
fn extract_u64s(data: &[Value]) -> Option<Vec<u64>> {
    let mut out = Vec::with_capacity(data.len());
    for value in data {
        match value {
            Value::UInt(v) => out.push(*v),
            _ => return None,
        }
    }
    Some(out)
}

/// Require usize-representable edge extents.
fn tensor_extents(shape: &[i64], span: Span) -> Result<Vec<usize>, RunnerError> {
    shape
        .iter()
        .map(|dimension| {
            usize::try_from(*dimension)
                .map_err(|_| RunnerError::internal(span, "tensor edge has a negative extent"))
        })
        .collect()
}

/// Widen edge coordinates with checked conversion to i128.
fn coordinates_as_i128(coordinates: &[usize], span: Span) -> Result<Vec<i128>, RunnerError> {
    coordinates
        .iter()
        .map(|coordinate| {
            i128::try_from(*coordinate)
                .map_err(|_| RunnerError::internal(span, "tensor edge coordinate overflow"))
        })
        .collect()
}

/// Build a fresh Int Vector for edge callbacks.
fn vector_of_i64(coordinates: &[i64]) -> Value {
    Value::Vector(Rc::new(RefCell::new(
        coordinates.iter().copied().map(Value::Int).collect(),
    )))
}

/// Require a callback Vector of Int coordinates.
fn vector_to_i64(value: &Value, span: Span) -> Result<Vec<i64>, RunnerError> {
    let Value::Vector(values) = value else {
        return Err(RunnerError::internal(
            span,
            "tensor edge remap did not return a coordinate vector",
        ));
    };
    values
        .borrow()
        .iter()
        .map(|coordinate| match coordinate {
            Value::Int(coordinate) => Ok(*coordinate),
            other => Err(RunnerError::internal(
                span,
                format!("tensor edge remap coordinate is not numerus: {other:?}"),
            )),
        })
        .collect()
}

/// Detect custom-resolved shifts in the lazy edge chain.
fn tensor_has_custom_edge(tensor: &TensorValue) -> bool {
    tensor.edge_ops.iter().any(|operation| {
        matches!(
            operation,
            TensorEdgeOp::Shift {
                descriptor: super::tensor_edge::TensorEdgeDescriptor {
                    resolution: TensorEdgeResolution::Custom(_),
                    ..
                },
                ..
            }
        )
    })
}

/// Find unresolved/custom edges in supported containers; do not traverse closures/environments.
fn value_needs_tensor_escape_preparation(value: &Value) -> bool {
    match value {
        Value::Tensor(tensor) => {
            let tensor = tensor.borrow();
            tensor.has_unresolved_edge_shift() || tensor_has_custom_edge(&tensor)
        }
        Value::Array(items) | Value::Vector(items) => items
            .borrow()
            .iter()
            .any(value_needs_tensor_escape_preparation),
        Value::Tuple(items) => items.iter().any(value_needs_tensor_escape_preparation),
        Value::Complex(_, _) | Value::ComplexList(_) => false,
        Value::Map(items) => items
            .borrow()
            .values()
            .any(value_needs_tensor_escape_preparation),
        Value::Ledger(ledger) => ledger
            .borrow()
            .values()
            .any(value_needs_tensor_escape_preparation),
        Value::Record(fields, _) | Value::Struct(_, fields) | Value::EnumVariant(_, fields) => {
            fields
                .borrow()
                .values()
                .any(value_needs_tensor_escape_preparation)
        }
        Value::SharedCell(cell) => value_needs_tensor_escape_preparation(&cell.borrow()),
        Value::Matrix(matrix) => matrix
            .borrow()
            .data
            .iter()
            .any(value_needs_tensor_escape_preparation),
        Value::Int(_)
        | Value::UInt(_)
        | Value::BigInt(_)
        | Value::Float(_)
        | Value::Dec(..)
        | Value::DecWide(..)
        | Value::Bool(_)
        | Value::Str(_)
        | Value::Ascii(_)
        | Value::Char(_)
        | Value::Nil
        | Value::Unit
        | Value::Bytes(_)
        | Value::Instant(_)
        | Value::Regex(_)
        | Value::Match(_)
        | Value::Conversation(_)
        | Value::Function(_)
        | Value::Closure(_, _, _)
        | Value::ClosureEnvironment(_, _)
        | Value::GradientHandle(_)
        | Value::Cursor(_)
        | Value::Set(_) => false,
    }
}

/// Clamp dimensions at zero and cast to usize; callers validate actual layouts.
fn matmul_dims(m: i64, k: i64, n: i64) -> (usize, usize, usize) {
    (m.max(0) as usize, k.max(0) as usize, n.max(0) as usize)
}

/// Require a non-negative usize matmul dimension.
fn dimension_to_usize(dimension: i64, span: Span) -> Result<usize, RunnerError> {
    usize::try_from(dimension)
        .map_err(|_| RunnerError::internal(span, "matmul shape contains a negative dimension"))
}

/// Check matmul shape product; empty batch axes multiply to one.
fn shape_product(shape: &[i64], span: Span) -> Result<usize, RunnerError> {
    shape
        .iter()
        .try_fold(1_usize, |count, dimension| {
            dimension_to_usize(*dimension, span)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        })
        .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))
}

/// Multiply in i/k/j order; requires m*k and k*n buffers. Short buffers can panic.
fn matmul_f64(left: &[f64], right: &[f64], m: i64, k: i64, n: i64) -> Vec<f64> {
    let (m, k, n) = matmul_dims(m, k, n);
    let mut out = vec![0.0; m.saturating_mul(n)];
    for i in 0..m {
        for kk in 0..k {
            let a = left[i * k + kk];
            let right_row = &right[kk * n..(kk + 1) * n];
            let out_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                out_row[j] += a * right_row[j];
            }
        }
    }
    out
}

/// Accumulate integer dots in i128, checking every partial against `EXACT_MIN..=EXACT_MAX`.
/// Element-width policy is left to the caller. Requires m*k and k*n input cells; short buffers can
/// panic, while arithmetic/range overflow returns a runner error.
fn matmul_exact(
    left: &[i128],
    right: &[i128],
    (m, k, n): (i64, i64, i64),
    span: Span,
) -> Result<Vec<i128>, RunnerError> {
    let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
    let (m, k, n) = matmul_dims(m, k, n);
    let mut out = vec![0_i128; m.saturating_mul(n)];
    for i in 0..m {
        for kk in 0..k {
            let a = left[i * k + kk];
            let right_row = &right[kk * n..(kk + 1) * n];
            let out_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                let prod = a.checked_mul(right_row[j]).ok_or_else(overflow)?;
                let next = out_row[j].checked_add(prod).ok_or_else(overflow)?;
                if !(super::exact_int::EXACT_MIN..=super::exact_int::EXACT_MAX).contains(&next) {
                    return Err(overflow());
                }
                out_row[j] = next;
            }
        }
    }
    Ok(out)
}

/// Compute exact dots then require i64 cells; buffer preconditions match `matmul_exact`.
fn matmul_i64(
    left: &[i64],
    right: &[i64],
    m: i64,
    k: i64,
    n: i64,
    span: Span,
) -> Result<Vec<i64>, RunnerError> {
    let wide = |values: &[i64]| values.iter().map(|v| i128::from(*v)).collect::<Vec<_>>();
    let cells = matmul_exact(&wide(left), &wide(right), (m, k, n), span)?;
    cells
        .into_iter()
        .map(|cell| i64::try_from(cell).map_err(|_| RunnerError::internal(span, NUMERUS_OVERFLOW)))
        .collect()
}

/// Compute exact dots then require u64 cells; buffer preconditions match `matmul_exact`.
fn matmul_u64(
    left: &[u64],
    right: &[u64],
    m: i64,
    k: i64,
    n: i64,
    span: Span,
) -> Result<Vec<u64>, RunnerError> {
    let wide = |values: &[u64]| values.iter().map(|v| i128::from(*v)).collect::<Vec<_>>();
    let cells = matmul_exact(&wide(left), &wide(right), (m, k, n), span)?;
    cells
        .into_iter()
        .map(|cell| u64::try_from(cell).map_err(|_| RunnerError::internal(span, NUMERUS_OVERFLOW)))
        .collect()
}

/// Fallback numeric matmul; requires m*k/k*n buffers and can panic on short input.
fn matmul_values(
    left: &[Value],
    right: &[Value],
    m: i64,
    k: i64,
    n: i64,
    width: NumericWidth,
    span: Span,
) -> Result<Vec<Value>, RunnerError> {
    let (m, k, n) = matmul_dims(m, k, n);
    let mut out = vec![Value::Int(0); m.saturating_mul(n)];
    for i in 0..m {
        for kk in 0..k {
            let a = &left[i * k + kk];
            for j in 0..n {
                let prod = numeric_mul(a, &right[kk * n + j], width, span)?;
                let slot = &mut out[i * n + j];
                *slot = numeric_add(slot, &prod, width, span)?;
            }
        }
    }
    Ok(out)
}

/// Coerce Int/UInt/Float, possibly losing precision; other carriers fail.
fn numeric_as_f64(value: &Value, span: Span) -> Result<f64, RunnerError> {
    match value {
        Value::Int(value) => Ok(*value as f64),
        Value::UInt(value) => Ok(*value as f64),
        Value::Float(value) => Ok(*value),
        _ => Err(RunnerError::internal(
            span,
            "tensor numeric element type mismatch",
        )),
    }
}

/// Require strict improvement: exact integer comparisons, numbers beat NaN, ties keep incumbent.
fn arg_extremum_replaces(
    incumbent: &Value,
    candidate: &Value,
    want_max: bool,
    span: Span,
) -> Result<bool, RunnerError> {
    // Integer pairs must not lose precision through f64.
    if let (Value::Int(best), Value::Int(value)) = (incumbent, candidate) {
        return Ok(if want_max { value > best } else { value < best });
    }
    if let (Value::UInt(best), Value::UInt(value)) = (incumbent, candidate) {
        return Ok(if want_max { value > best } else { value < best });
    }
    // Mixed integer carriers, including Magnus, still compare exactly.
    if let (Some(best), Some(value)) = (
        crate::inf::to_magnus(incumbent),
        crate::inf::to_magnus(candidate),
    ) {
        return Ok(if want_max { value > best } else { value < best });
    }
    let best = numeric_as_f64(incumbent, span)?;
    let value = numeric_as_f64(candidate, span)?;
    if best.is_nan() {
        return Ok(!value.is_nan());
    }
    if value.is_nan() {
        return Ok(false);
    }
    Ok(if want_max { value > best } else { value < best })
}

/// Dispatch same-carrier integers through supplied width-aware callbacks; mixed signed/unsigned or
/// float pairs use f64. This helper itself does not enforce division/domain rules: those belong to
/// the selected callbacks. Magnus/decimal carriers are not admitted.
fn numeric_pair(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
    int_op: fn(i64, i64, NumericWidth, Span) -> Result<i64, RunnerError>,
    uint_op: fn(u64, u64, NumericWidth, Span) -> Result<u64, RunnerError>,
    float_op: impl FnOnce(f64, f64) -> f64,
) -> Result<Value, RunnerError> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => int_op(*a, *b, width, span).map(Value::Int),
        (Value::UInt(a), Value::UInt(b)) => uint_op(*a, *b, width, span).map(Value::UInt),
        // Mixed signed/unsigned pairs take the float path, unlike `numeric_binop` in value.rs.
        (Value::UInt(a), Value::Int(b)) | (Value::Int(b), Value::UInt(a)) => {
            Ok(Value::Float(float_op(*a as f64, *b as f64)))
        }
        _ => Ok(Value::Float(float_op(
            numeric_as_f64(left, span)?,
            numeric_as_f64(right, span)?,
        ))),
    }
}

/// Add checked integers or f64-promoted pairs; mixed Int/UInt becomes Float.
fn numeric_add(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        super::value::width_checked_add,
        super::value::uint_width_checked_add,
        |a, b| a + b,
    )
}

/// Sum one axis result cell. Integer partials use i128 and the exact-carrier range; noninteger
/// cells fold with I64-width numeric addition. Empty input follows the integer path and yields
/// integer zero; the caller applies the final element store.
fn sum_axis_cell(values: &[&Value], width: NumericWidth, span: Span) -> Result<Value, RunnerError> {
    let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
    let ints: Option<Vec<_>> = values
        .iter()
        .map(|value| super::exact_int::int_value(value))
        .collect();
    if let Some(ints) = ints {
        let total = ints.into_iter().try_fold(0_i128, |total, item| {
            let next = total.checked_add(item).ok_or_else(overflow)?;
            if !(super::exact_int::EXACT_MIN..=super::exact_int::EXACT_MAX).contains(&next) {
                return Err(overflow());
            }
            Ok(next)
        })?;
        return super::exact_int::exact_carrier(total, width).ok_or_else(overflow);
    }
    let mut sum = Value::Float(0.0);
    let mut first = true;
    for item in values {
        if first {
            sum = (*item).clone();
            first = false;
        } else {
            sum = numeric_add(&sum, item, NumericWidth::I64, span)?;
        }
    }
    Ok(sum)
}

/// Subtract checked integers or f64-promoted pairs, retaining operand order.
fn numeric_sub(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        super::value::width_checked_sub,
        super::value::uint_width_checked_sub,
        |a, b| a - b,
    )
}

/// Multiply checked integers or f64-promoted pairs.
fn numeric_mul(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        super::value::width_checked_mul,
        super::value::uint_width_checked_mul,
        |a, b| a * b,
    )
}

/// Divide checked integers; float/mixed pairs use IEEE f64, including zero division.
fn numeric_div(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        super::value::width_checked_div,
        super::value::uint_width_checked_div,
        |a, b| a / b,
    )
}

/// Select integer minima or promoted IEEE float minima.
fn numeric_min(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        |a, b, _, _| Ok(a.min(b)),
        |a, b, _, _| Ok(a.min(b)),
        super::value::ieee_minimum,
    )
}

/// Select integer maxima or promoted IEEE float maxima.
fn numeric_max(
    left: &Value,
    right: &Value,
    width: NumericWidth,
    span: Span,
) -> Result<Value, RunnerError> {
    numeric_pair(
        left,
        right,
        width,
        span,
        |a, b, _, _| Ok(a.max(b)),
        |a, b, _, _| Ok(a.max(b)),
        super::value::ieee_maximum,
    )
}

/// Render an admitted scalar via the shared spec renderer without I/O. Width distinguishes stored
/// decimal Ints and controls float display; `None` supplies no static width.
///
/// # Errors
///
/// Rejects unparsable specs/unsupported pairs as internal errors. Callers supply the spec/type
/// pairing validated by semantic analysis.
pub(crate) fn format_value(
    value: &Value,
    spec: &str,
    float_width: Option<radix_types::NumericWidth>,
    span: Span,
) -> Result<String, RunnerError> {
    use radix_types::format_spec::{
        FormatSpec, parse_format_spec, render_decimal, render_float, render_instans_preset,
        render_integer, render_text,
    };
    let parsed = parse_format_spec(spec)
        .map_err(|_| RunnerError::internal(span, "format_value spec did not parse"))?;
    match (value, parsed) {
        // Static width distinguishes a stored scale-8 decimal from an ordinary Int.
        (Value::Int(v), FormatSpec::Layout(layout))
            if float_width.is_some_and(radix_types::NumericWidth::is_decimal) =>
        {
            Ok(render_decimal(
                i128::from(*v),
                crate::decimal::STORED_SCALE,
                &layout,
            ))
        }
        (Value::Dec(carrier, scale), FormatSpec::Layout(layout)) => {
            Ok(render_decimal(*carrier, *scale, &layout))
        }
        (Value::DecWide(carrier, scale), FormatSpec::Layout(layout)) => Ok(render_text(
            &crate::decimal::format_wide(carrier, *scale),
            &layout,
        )),
        (Value::Int(v), FormatSpec::Layout(layout)) => Ok(render_integer(i128::from(*v), &layout)),
        (Value::UInt(v), FormatSpec::Layout(layout)) => Ok(render_integer(i128::from(*v), &layout)),
        // Render arbitrary-precision integer digits without rounding.
        (Value::BigInt(v), FormatSpec::Layout(layout)) => {
            Ok(radix_types::format_spec::render_magnus(v, &layout))
        }
        (Value::Float(v), FormatSpec::Layout(layout)) => {
            Ok(render_float(*v, &layout, |magnitude| {
                crate::value::display_float_at_width(magnitude, float_width)
            }))
        }
        (Value::Str(v), FormatSpec::Layout(layout)) => Ok(render_text(v, &layout)),
        (Value::Instant(v), FormatSpec::Preset(preset)) => {
            Ok(render_instans_preset(&v.to_rfc3339(), preset))
        }
        _ => Err(RunnerError::internal(
            span,
            "value cannot be formatted with ¶",
        )),
    }
}

/// Apply host f64 math; abs clears the sign bit, domain/overflow retains NaN/infinity behavior.
fn apply_math_function(function: MirMathFunction, value: f64) -> f64 {
    match function {
        MirMathFunction::Abs => value.abs(),
        MirMathFunction::Sqrt => value.sqrt(),
        MirMathFunction::Cbrt => value.cbrt(),
        MirMathFunction::Exp => value.exp(),
        MirMathFunction::Ln => value.ln(),
        MirMathFunction::Log10 => value.log10(),
        MirMathFunction::Sin => value.sin(),
        MirMathFunction::Cos => value.cos(),
        MirMathFunction::Tan => value.tan(),
        MirMathFunction::Asin => value.asin(),
        MirMathFunction::Acos => value.acos(),
        MirMathFunction::Atan => value.atan(),
        MirMathFunction::Sinh => value.sinh(),
        MirMathFunction::Cosh => value.cosh(),
        MirMathFunction::Tanh => value.tanh(),
        MirMathFunction::Asinh => value.asinh(),
        MirMathFunction::Acosh => value.acosh(),
        MirMathFunction::Atanh => value.atanh(),
        MirMathFunction::Exp2 => value.exp2(),
        MirMathFunction::Log2 => value.log2(),
        MirMathFunction::Expm1 => value.exp_m1(),
        MirMathFunction::Log1p => value.ln_1p(),
        MirMathFunction::Rsqrt => 1.0 / value.sqrt(),
        MirMathFunction::Sign => value.signum(),
        MirMathFunction::Floor => value.floor(),
        MirMathFunction::Ceiling => value.ceil(),
        MirMathFunction::Round => value.round_ties_even(),
        MirMathFunction::Truncate => value.trunc(),
    }
}

/// Apply host f64 binary math; domain misses yield IEEE values, not an error.
fn apply_binary_math_function(function: MirBinaryMathFunction, y: f64, x: f64) -> f64 {
    match function {
        MirBinaryMathFunction::Atan2 => y.atan2(x),
        MirBinaryMathFunction::Hypot => y.hypot(x),
    }
}

#[cfg(test)]
#[path = "runtime_index_test.rs"]
mod runtime_index_test;
#[cfg(test)]
#[path = "runtime_test.rs"]
mod runtime_test;

/// Choose a list diagnostic label; remaining variants use negation.
fn lista_label(op: MirLiftOp) -> &'static str {
    match op {
        MirLiftOp::Add => "list add",
        MirLiftOp::Sub => "list sub",
        MirLiftOp::Mul => "list mul",
        MirLiftOp::Div => "list div",
        MirLiftOp::Mod => "list mod",
        MirLiftOp::TrueDiv => "list true div",
        MirLiftOp::Lt => "list lt",
        MirLiftOp::Gt => "list gt",
        MirLiftOp::LtEq => "list lt-eq",
        MirLiftOp::GtEq => "list gt-eq",
        MirLiftOp::Eq => "list value-eq",
        MirLiftOp::NotEq => "list value-not-eq",
        MirLiftOp::And => "list and",
        MirLiftOp::Or => "list or",
        MirLiftOp::Not => "list not",
        _ => "list neg",
    }
}
